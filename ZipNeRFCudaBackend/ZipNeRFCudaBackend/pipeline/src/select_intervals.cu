#include "recurrent.h"
#include "ray_ops.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>

namespace zipnerf::pipeline {
namespace {

struct RayRows {
    float3 *origins, *directions;
    float* radii;
    __half* encoded;
};

RayRows rows(const Tensors& rays) {
    return {reinterpret_cast<float3*>(rays[0].data_ptr<float>()), reinterpret_cast<float3*>(rays[1].data_ptr<float>()),
            rays[2].data_ptr<float>(), reinterpret_cast<__half*>(rays[3].data_ptr<torch::Half>())};
}

struct Candidate {
    float score;
    int interval;

    __device__ void offer(float value, int i) {
        if (value > score) {
            score = value;
            interval = i;
        }
    }
};

__device__ float sigmoid(__half value) {
    return 1.0f / (1.0f + expf(-__half2float(value)));
}

template<bool contrast>
__device__ __forceinline__ Candidate choose(const __half* outputs, const float* edges, float3 direction, int n) {
    const float norm = sqrtf(direction.x * direction.x + direction.y * direction.y + direction.z * direction.z);
    Candidate best{0.0f, 0};
    float prefix = 0.0f, a = edges[0];
    float3 previous{};
    float previous_score = 0.0f, left = 0.0f;
    #pragma unroll 3
    for (int i = 0; i < n; ++i) {
        const __half* row = outputs + 8 * i;
        const float b = edges[i + 1], dt = b - a;
        const float x = sampling::activate_density(__half2float(row[0])) * dt * norm;
        const float alpha = -expm1f(-x);
        const float weight = expf(-prefix) * alpha;
        prefix += x;

        // Visible opacity variance, retaining a small signal for opaque surfaces.
        // Relative width favors broad intervals without letting the far tail dominate.
        const float width = dt / fmaxf(fabsf(a) + fabsf(b), sampling::tiny);
        const float score = weight * (1.0625f - alpha) * (1.0f + 2.0f * width);
        if constexpr (contrast) {
            // Delay the decision by one interval to use both neighbors in a single pass.
            const float3 color = make_float3(sigmoid(row[1]), sigmoid(row[2]), sigmoid(row[3]));
            if (i) {
                const float right = fmaxf(fabsf(color.x - previous.x),
                                          fmaxf(fabsf(color.y - previous.y), fabsf(color.z - previous.z)));
                best.offer(previous_score * (1.0f + 4.0f * fmaxf(left, right)), i - 1);
                left = right;
            }
            previous = color;
            previous_score = score;
        } else {
            best.offer(score, i);
        }
        a = b;
    }
    if constexpr (contrast) best.offer(previous_score * (1.0f + 4.0f * left), n - 1);
    return best;
}

__global__ void select_kernel(RayRows src, RayRows dst, const __half* outputs, const float* edges,
                              int2* selected, float* children, int count, int n, int encoded_width, Recurrence config) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    // The uniform control only scores the first ray, not the rest of its group.
    const int group = config.criterion == 2 ? 1 : config.group;
    const int ray = config.criterion == 2 ? index * config.group : index;
    Candidate best{-1.0f, 0};
    if (ray < count) {
        const __half* values = outputs + int64_t(ray) * n * 8;
        const float* t = edges + ray * (n + 1);
        const float3 direction = src.directions[ray];
        best = config.criterion == 1 ? choose<true>(values, t, direction, n) : choose<false>(values, t, direction, n);
    }

    int winner = ray;
    const int lane = index & (group - 1);
    if (group > 1) {
        // Power-of-two groups tile a warp. Invalid lanes participate at -1 so
        // a partial group still elects its first valid ray on an all-zero tie.
        float peak = best.score;
        for (int offset = 1; offset < group; offset *= 2) {
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
        }
        const unsigned tied = __ballot_sync(0xffffffffu, best.score == peak);
        const int start = (threadIdx.x & 31) - lane;
        winner = index - lane + __ffs(tied >> start) - 1;
    }
    if (winner >= count) return;
    const int slot = index >> (__ffs(group) - 1);
    if (ray == winner) {
        selected[slot] = make_int2(ray, best.interval);
        const int parent = ray * (n + 1) + best.interval;
        const float a = edges[parent], b = edges[parent + 1];
        float* t = children + int64_t(slot) * (config.splits + 1);
        t[0] = a;
        if (config.splits == 4) {
            t[1] = fmaf(0.25f, b - a, a);
            t[2] = fmaf(0.5f, b - a, a);
            t[3] = fmaf(0.75f, b - a, a);
        } else {
            t[1] = fmaf(0.5f, b - a, a);
        }
        t[config.splits] = b;
        if (config.group > 1) {
            dst.origins[slot] = src.origins[ray];
            dst.directions[slot] = src.directions[ray];
            dst.radii[slot] = src.radii[ray];
        }
    }
    if (config.group == 1) return;

    // Share the padded direction row across the group, including the inactive
    // source lanes in a tail. Contiguous caller views can have an unaligned offset.
    const __half* from = src.encoded + int64_t(winner) * encoded_width;
    __half* to = dst.encoded + int64_t(slot) * encoded_width;
    if (reinterpret_cast<uintptr_t>(from) % 16 == 0) {
        for (int i = lane; i < encoded_width / 8; i += group)
            reinterpret_cast<uint4*>(to)[i] = reinterpret_cast<const uint4*>(from)[i];
    } else {
        for (int i = lane; i < encoded_width; i += group) to[i] = from[i];
    }
}

} // namespace

Refinement select_intervals(const Tensors& rays, const Predictions& base, Recurrence config) {
    const auto& [outputs, edges] = base;
    const c10::cuda::CUDAGuard guard(edges.device());
    const auto count = edges.size(0), width = rays[3].size(1);
    const auto slots = (count + config.group - 1) / config.group;
    const auto options = edges.options();
    Refinement work;
    work.selected = torch::empty({slots, 2}, options.dtype(torch::kInt32));
    work.edges = torch::empty({slots, config.splits + 1}, options);
    if (config.group == 1) {
        work.rays.assign(rays.begin(), rays.begin() + 4);
    } else {
        work.rays = {torch::empty({slots, 3}, options), torch::empty({slots, 3}, options), torch::empty({slots}, options),
                     torch::empty({slots, width}, rays[3].options())};
    }
    if (!count) return work;

    constexpr int threads = 128;
    const auto jobs = config.criterion == 2 ? slots : count;
    select_kernel<<<(jobs + threads - 1) / threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        rows(rays), rows(work.rays), reinterpret_cast<const __half*>(outputs.data_ptr<torch::Half>()),
        edges.data_ptr<float>(), reinterpret_cast<int2*>(work.selected.data_ptr<int32_t>()), work.edges.data_ptr<float>(),
        static_cast<int>(count), static_cast<int>(edges.size(1) - 1), static_cast<int>(width), config);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return work;
}

} // namespace zipnerf::pipeline
