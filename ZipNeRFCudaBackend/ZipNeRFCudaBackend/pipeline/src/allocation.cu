#include "proposal_tiles.h"
#include "ray_ops.cuh"

#include <climits>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace zipnerf::pipeline {
namespace {

constexpr int group_size = 16, threads = 128;

// Compare quantile depths on a relative scale: a fixed fractional spread has
// the same weight near and far from the camera. Exclude both extrapolated ends.
__device__ __forceinline__ float relative_gap(float a, float b) {
    return __fdiv_rn(fabsf(a - b), fmaxf(a + b, 1e-6f));
}

__device__ float disagreement(const float* depths, int n, int x, int y, int cols, int rows) {
    const int offsets[] = {x > 0 ? -1 : 0, x + 1 < cols ? 1 : 0,
                           y > 0 ? -cols : 0, y + 1 < rows ? cols : 0};
    float sum = 0.0f;
    int neighbors = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!offsets[j]) continue;
        ++neighbors;
        const float* other = depths + offsets[j] * (n + 1);
        #pragma unroll 4
        for (int k = 1; k < n; ++k) sum += relative_gap(depths[k], other[k]);
    }
    return neighbors ? __fdiv_rn(sum, float(neighbors * (n - 1))) : 0.0f;
}

__global__ void score_kernel(const int64_t* __restrict__ pixels, const float* __restrict__ tdist,
                             float* __restrict__ scores, int groups, int width, int stride,
                             int cols, int rows, int n, int metric) {
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= groups) return;
    if (metric == 3) {
        // Scene-independent control with the same grouping and ray budget.
        unsigned h = group + 1u;
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        h *= 0x846ca68bu;
        h ^= h >> 16;
        scores[group] = float(h);
        return;
    }

    // One representative per complete Morton run (normally a 4x4 tile).
    const int pixel = static_cast<int>(pixels[group * group_size]);
    const int x = (pixel % width) / stride, y = (pixel / width) / stride;
    const float* depths = tdist + (y * cols + x) * (n + 1);
    float score = 0.0f;
    if (metric != 1) {
        const int q = (n + 2) / 4;
        score = relative_gap(depths[q], depths[n - q]);
    }
    if (metric != 0) score += disagreement(depths, n, x, y, cols, rows);
    scores[group] = score;
}

__global__ void counts_kernel(const int64_t* __restrict__ ranked, int* __restrict__ counts, int groups, int high) {
    const int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= groups) return;
    // The boundary group contributes a prefix, so no rounding to whole tiles.
    counts[ranked[rank]] = min(group_size, max(0, high - rank * group_size));
}

template<bool checkerboard>
__global__ void partition_kernel(const int64_t* __restrict__ pixels, const int* __restrict__ prefix,
                                 int64_t* __restrict__ output, int rays, int high, int traced) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rays) return;
    const int group = i / group_size, lane = i % group_size;
    // A null scan means the high cohort is already a contiguous prefix.
    int through = high, dst = i;
    bool is_high = i < high;
    if ((!checkerboard || prefix) && group < rays / group_size) {
        const int before = group ? prefix[group - 1] : 0;
        through = prefix[group];
        is_high = lane < through - before;
        dst = is_high ? before + lane : high + (i - through);
    }
    if constexpr (checkerboard) {
        // All high runs start even and only one can have odd length. For a
        // low lane, through includes every preceding high (even in a split
        // group), of which ceil(through/2) are even and floor(through/2) odd.
        if (!is_high) {
            const int pairs = i / 2 - through / 2;
            dst = (i & 1) ? traced + pairs : high + (pairs - (through & 1));
        }
    }
    output[dst] = pixels[i];
}

__device__ __forceinline__ float3 sum_rgb(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 scale_rgb(float3 a, float w) {
    return make_float3(a.x * w, a.y * w, a.z * w);
}

__device__ __forceinline__ float diff_rgb(float3 a, float3 b) {
    const float x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
    return x*x + y*y + z*z;
}

// The parallel lines one pixel away detect thin stripes. Use a slightly
// stronger negative lobe than quadratic interpolation (0.25) to preserve detail.
__device__ __forceinline__ float3 cubic_axis(const float3* center, int step, int cross_step,
                                            float3 near_mean, float3 inner, float3 a, float3 b, float& cost) {
    const float3 al = center[-cross_step - 2 * step], ar = center[-cross_step + 2 * step];
    const float3 bl = center[ cross_step - 2 * step], br = center[ cross_step + 2 * step];
    cost += 0.25f * (diff_rgb(a, al) + diff_rgb(a, ar) + diff_rgb(b, bl) + diff_rgb(b, br));
    const float3 outer = scale_rgb(sum_rgb(sum_rgb(al, ar), sum_rgb(bl, br)), 0.25f);
    return sum_rgb(near_mean, scale_rgb(sum_rgb(inner, scale_rgb(outer, -1.0f)), 0.32f));
}

__global__ void reconstruct_low_kernel(float3* __restrict__ rgb, const int64_t* __restrict__ holes,
                                       int count, int width, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int p = static_cast<int>(holes[i]), x = p % width, y = p / width;
    float3* center = rgb + p;
    // Only odd Manhattan offsets are traced. Never clamp a tap onto a hole.
    if (!x || !y || x + 1 == width || y + 1 == height) {
        float3 s{};
        int n = 0;
        if (x) { s = sum_rgb(s, center[-1]); ++n; }
        if (x + 1 < width) { s = sum_rgb(s, center[1]); ++n; }
        if (y) { s = sum_rgb(s, center[-width]); ++n; }
        if (y + 1 < height) { s = sum_rgb(s, center[width]); ++n; }
        *center = scale_rgb(s, 1.0f / n); // A 1x1 frame has no holes.
        return;
    }
    const float3 l = center[-1], r = center[1], u = center[-width], d = center[width];
    const float3 horizontal = scale_rgb(sum_rgb(l, r), 0.5f), vertical = scale_rgb(sum_rgb(u, d), 0.5f);
    float3 h = horizontal, v = vertical;
    // Regularize nearly equal, low-contrast directions toward their mean.
    constexpr float floor = 3.0f * 0.02f * 0.02f;
    float dx = diff_rgb(l, r) + floor, dy = diff_rgb(u, d) + floor;
    if (x >= 2 && y >= 2 && x < width - 2 && y < height - 2) {
        h = cubic_axis(center, 1, width, horizontal, vertical, u, d, dx);
        v = cubic_axis(center, width, 1, vertical, horizontal, l, r, dy);
        // With both side gradients available, more strongly reject the
        // direction crossing a discontinuity.
        dx *= dx;
        dy *= dy;
    }
    const float w = __fdividef(dx, dx + dy);
    *center = make_float3(h.x + w * (v.x - h.x), h.y + w * (v.y - h.y), h.z + w * (v.z - h.z));
}

} // namespace

Tensor allocate_pixels(const ProposalTiles& tiles, const Tensor& pixels, Allocation config) {
    const int width = tiles.width, height = tiles.height, stride = tiles.stride;
    TORCH_CHECK(width > 0 && height > 0 && int64_t(width) * height <= INT_MAX && stride > 1 && stride <= 8 &&
                !tiles.interpolate && !tiles.phases.defined(), "ZipNeRF: allocation requires nearest proposal tiles");
    const int cols = (width - 1) / stride + 1, rows = (height - 1) / stride + 1;
    const auto& t = tiles.tdist;
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kFloat && t.dim() == 2 &&
                t.size(0) == rows * cols && t.size(1) >= 4 && t.size(1) <= sampling::max_intervals + 1 &&
                t.numel() <= INT_MAX, "ZipNeRF: invalid proposal depths for allocation");
    const int n = static_cast<int>(t.size(1)) - 1;
    TORCH_CHECK(config.low >= 2 && config.low < n && config.percent >= 1 && config.percent <= 99 &&
                config.metric >= 0 && config.metric <= 3, "ZipNeRF: invalid sample allocation");
    const int rays = width * height;
    TORCH_CHECK(pixels.device() == t.device() && pixels.is_contiguous() && pixels.scalar_type() == torch::kLong &&
                pixels.dim() == 1 && pixels.numel() == rays, "ZipNeRF: allocation requires a full frame of pixel indices");
    const c10::cuda::CUDAGuard guard(t.device());
    const int high = static_cast<int>(config.high_rays(rays)), groups = rays / group_size;
    // If all complete groups fit, the remaining high rays are simply the head
    // of the partial tail. In these cases the input is already partitioned.
    const bool identity = groups < 2 || !high || high >= groups * group_size;
    if (identity && (!config.checkerboard || rays - high <= 1)) return pixels.clone();

    const auto stream = c10::cuda::getCurrentCUDAStream();
    Tensor prefix;
    if (!identity) {
        const int blocks = (groups - 1) / threads + 1;
        auto scores = torch::empty({groups}, t.options());
        score_kernel<<<blocks, threads, 0, stream>>>(pixels.data_ptr<int64_t>(), t.data_ptr<float>(),
            scores.data_ptr<float>(), groups, width, stride, cols, rows, n, config.metric);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // Rank only groups, breaking ties in original Morton order. Scan their high
        // counts in that same original order to preserve locality in both cohorts.
        const auto ranked = scores.argsort(/*stable=*/true, /*dim=*/0, /*descending=*/true);
        prefix = torch::empty({groups}, t.options().dtype(torch::kInt32));
        counts_kernel<<<blocks, threads, 0, stream>>>(ranked.data_ptr<int64_t>(), prefix.data_ptr<int>(), groups, high);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        prefix.cumsum_(0, torch::kInt32);
    }
    auto output = torch::empty_like(pixels);
    const int blocks = (rays - 1) / threads + 1;
    const auto* counts = identity ? nullptr : prefix.data_ptr<int>();
    if (config.checkerboard) {
        partition_kernel<true><<<blocks, threads, 0, stream>>>(pixels.data_ptr<int64_t>(), counts,
            output.data_ptr<int64_t>(), rays, high, static_cast<int>(config.traced_rays(rays)));
    } else {
        partition_kernel<false><<<blocks, threads, 0, stream>>>(pixels.data_ptr<int64_t>(), counts,
            output.data_ptr<int64_t>(), rays, high, rays);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

void reconstruct_low(const Tensor& rgb, const Tensor& holes) {
    TORCH_CHECK(rgb.is_cuda() && rgb.is_contiguous() && rgb.scalar_type() == torch::kFloat &&
                rgb.dim() == 3 && rgb.size(2) == 3 && rgb.size(0) > 0 && rgb.size(1) > 0 &&
                rgb.numel() / 3 <= INT_MAX, "ZipNeRF: reconstruction requires a contiguous CUDA HWC RGB frame");
    TORCH_CHECK(holes.device() == rgb.device() && holes.is_contiguous() && holes.scalar_type() == torch::kLong &&
                holes.dim() == 1 && holes.numel() <= rgb.numel() / 6, "ZipNeRF: invalid checkerboard holes");
    const int count = static_cast<int>(holes.numel());
    if (!count) return;
    const c10::cuda::CUDAGuard guard(rgb.device());
    const int blocks = (count - 1) / threads + 1;
    reconstruct_low_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<float3*>(rgb.data_ptr<float>()), holes.data_ptr<int64_t>(), count,
        static_cast<int>(rgb.size(1)), static_cast<int>(rgb.size(0)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace zipnerf::pipeline
