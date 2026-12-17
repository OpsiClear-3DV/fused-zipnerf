#include "proposal_tiles.h"

#include <climits>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace zipnerf::pipeline {
namespace {

// Mean RGB and mean per-channel variance, retaining contrast even at equal luminance.
struct alignas(16) Patch { float x, y, z, v; };

__device__ __forceinline__ float norm2(float x, float y, float z) {
    return x*x + y*y + z*z;
}

__global__ void patch_kernel(const float3* __restrict__ rgb, Patch* __restrict__ patches,
                             int width, int cols, int count) {
    // Four adjacent lanes reduce one complete tile, one column per lane.
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int tile = i / 4;
    if (tile >= count) return;
    const int x = 4 * (tile % cols) + i % 4, y = 4 * (tile / cols);
    Patch s{};
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        const float3 c = rgb[(y + row) * width + x];
        s.x += c.x;
        s.y += c.y;
        s.z += c.z;
        s.v += norm2(c.x, c.y, c.z);
    }
    const unsigned mask = 15u << (threadIdx.x & 28);
    #pragma unroll
    for (int offset = 1; offset <= 2; offset *= 2) {
        s.x += __shfl_down_sync(mask, s.x, offset, 4);
        s.y += __shfl_down_sync(mask, s.y, offset, 4);
        s.z += __shfl_down_sync(mask, s.z, offset, 4);
        s.v += __shfl_down_sync(mask, s.v, offset, 4);
    }
    if (i % 4 == 0) {
        const float r = s.x / 16, g = s.y / 16, b = s.z / 16;
        patches[tile] = {r, g, b, fmaxf(0.0f, s.v / 16 - norm2(r, g, b)) * (1.0f / 3.0f)};
    }
}

__device__ __forceinline__ float distance(Patch a, Patch b) {
    return norm2(a.x - b.x, a.y - b.y, a.z - b.z) * (1.0f / 3.0f);
}

__device__ __forceinline__ float error(Patch p, Patch ref) {
    return distance(p, ref) + p.v;
}

__device__ __forceinline__ float brightness2(Patch p) {
    const float mean = (p.x + p.y + p.z) * (1.0f / 3.0f);
    return mean * mean;
}

// d points along the stem, t across it. Contrast floors are squared RGB
// differences: a dim, flat patch should not outrank a visible interruption.
__device__ __forceinline__ float span(const Patch* q, int d, int t, int back, int ahead, int side) {
    const Patch a = q[min(4, ahead) * d], b = q[min(8, ahead) * d];
    const Patch far_arm = q[min(12, ahead) * d];
    const Patch* mid = q + min(6, ahead) * d;
    const int flank = min(5, side) * t;
    const Patch l = mid[-flank], r = mid[flank];

    // A stem narrower than a tile can have high but repeatable variance.
    // Test changes in both moments, not whether each tile is uniform.
    const float drift = distance(a, b) + fabsf(a.v - b.v)
                      + 0.5f * (distance(far_arm, b) + fabsf(far_arm.v - b.v));
    const float dl = distance(l, b), dr = distance(r, b);
    const float split = fmaxf(dl, dr);
    const float support = __fdividef(0.5f * (dl + dr), split + 32 * drift + l.v + r.v + brightness2(b) + 0.01f);
    const float residual = error(*q, b);
    const float gap = __fdividef(residual, residual + 0.125f * split + 0.0016f);

    // Search for the crossbar beyond the gap. Its far edge, a matching
    // endcap, and a two-sided rail are alternative explanations.
    const int wing = min(2, side) * t;
    float edge = 0.0f, rail = 0.0f;
    #pragma unroll
    for (int j = 1; j <= 3; ++j) {
        const Patch* center = q - min(j, back) * d;
        const Patch bar = *center, top = q[-min(j + 3, back) * d];
        const float ll = error(center[-wing], bar), rr = error(center[wing], bar);
        const float contrast = distance(top, bar), intensity = brightness2(bar);
        const float variance = bar.v + fminf(ll, rr);
        const float ridge = __fdividef(contrast, contrast + 12 * variance + 0.5f * (ll + rr)
                                                  + intensity + 0.01f);
        const float bridge = __fdividef(split, split + distance(b, bar) + 6 * variance + 0.005f);
        edge = fmaxf(edge, fmaxf(ridge, 0.375f) * bridge);
        const float power = fminf(contrast, distance(a, bar));
        rail = fmaxf(rail, __fdividef(power, power + intensity + 0.01f
                                          + 8 * (bar.v + ll + rr) + a.v + top.v));
    }
    const float stem = support * (0.15f + 0.85f * gap);
    return fmaxf(stem * edge, 0.16f * rail);
}

__global__ void seed_kernel(const Patch* __restrict__ patches, float* __restrict__ seeds, int cols, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols * rows) return;
    const int x = i % cols, y = i / cols;
    const int right = cols - 1 - x, bottom = rows - 1 - y;
    const int dx = min(x, right), dy = min(y, bottom);
    const Patch* q = patches + i;
    float best = 0.0f;
    if (dx && dy) {
        best = fmaxf(span(q, cols, 1, y, bottom, dx), span(q, -cols, 1, bottom, y, dx));
        best = fmaxf(best, fmaxf(span(q, 1, cols, x, right, dy), span(q, -1, cols, right, x, dy)));
    }
    seeds[i] = best;
}

// Two separable passes spread each seed by (7/8)^(|dx| + |dy|).
__global__ void spread_kernel(const float* __restrict__ src, float* __restrict__ dst,
                              int count, int stride, int extent) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int pos = stride == 1 ? i % extent : i / stride;
    const int remaining = extent - 1 - pos;
    float best = src[i], weight = 1.0f;
    #pragma unroll
    for (int j = 1; j <= 5; ++j) {
        weight *= 0.875f;
        const float lo = src[i - min(pos, j) * stride];
        const float hi = src[i + min(remaining, j) * stride];
        best = fmaxf(best, weight * fmaxf(lo, hi));
    }
    dst[i] = best;
}

__global__ void expand_kernel(const int64_t* __restrict__ ranked, int64_t* __restrict__ pixels,
                              int width, int cols, int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i / 16 >= groups) return;
    const int tile = static_cast<int>(ranked[i / 16]);
    const int x = 4 * (tile % cols) + i % 4, y = 4 * (tile / cols) + (i / 4) % 4;
    pixels[i] = y * width + x;
}

__global__ void pilot_kernel(const int64_t* __restrict__ ranked, int64_t* __restrict__ pixels,
                             const float* __restrict__ local, float* __restrict__ dirs,
                             int width, int cols, int rays, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rays) return;
    const int tile = static_cast<int>(ranked[i / 8]);
    const int origin = 4 * ((tile / cols) * width + tile % cols);
    // Visit 2x2 squares in raster order, with each even diagonal contiguous.
    const int square = (i / 2) % 4, row = i % 2;
    const int left = origin + (2 * (square / 2) + row) * width + 2 * (square % 2);
    pixels[i] = left + row;
    pixels[rays + i] = left + (1 - row);

    // The first ray of each pilot square is its top-left corner.
    const int rays_per_pilot = stride * stride / 2;
    if (i & (rays_per_pilot - 1)) return;
    const int pilot = i / rays_per_pilot, span = stride - 1;
    const float* top = local + 3LL * left;
    const float* bottom = top + 3LL * span * width;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        dirs[3 * pilot + c] = ((top[c] + top[3 * span + c])
                              + (bottom[c] + bottom[3 * span + c])) * 0.25f;
    }
}

} // namespace

std::pair<Tensor, Tensor> junction_pixels(const Tensor& rgb, const Tensor& local, int groups, int stride) {
    TORCH_CHECK(rgb.is_cuda() && rgb.is_contiguous() && rgb.scalar_type() == torch::kFloat &&
                rgb.dim() == 3 && rgb.size(2) == 3 && rgb.size(0) > 0 && rgb.size(1) > 0 &&
                rgb.numel() / 3 <= INT_MAX, "ZipNeRF: refinement requires a contiguous CUDA HWC RGB frame");
    TORCH_CHECK(stride == 1 || stride == 2 || stride == 4, "ZipNeRF: refinement stride must be 1, 2 or 4");
    if (stride > 1) {
        TORCH_CHECK(local.defined() && local.device() == rgb.device() && local.is_contiguous() &&
                    local.scalar_type() == torch::kFloat && local.dim() == 2 &&
                    local.size(0) == rgb.numel() / 3 && local.size(1) == 3,
                    "ZipNeRF: refinement pilots require matching contiguous CUDA float directions [H*W, 3]");
    }
    const int width = static_cast<int>(rgb.size(1));
    const int cols = width / 4, rows = static_cast<int>(rgb.size(0)) / 4, count = cols * rows;
    TORCH_CHECK(groups >= 0 && groups <= count, "ZipNeRF: invalid number of complete 4x4 refinement tiles");
    const c10::cuda::CUDAGuard guard(rgb.device());
    auto pixels = at::empty({16 * groups}, rgb.options().dtype(torch::kLong));
    Tensor dirs;
    if (stride > 1) dirs = at::empty({16 * groups / (stride * stride), 3}, rgb.options());
    if (!groups) return {pixels, dirs};

    constexpr int threads = 128;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    auto scores = at::empty({count}, rgb.options());
    {
        auto storage = at::empty({count, 4}, rgb.options());
        auto* scratch = storage.data_ptr<float>();
        auto* patches = reinterpret_cast<Patch*>(scratch);
        patch_kernel<<<(4 * count - 1) / threads + 1, threads, 0, stream>>>(
            reinterpret_cast<const float3*>(rgb.data_ptr<float>()), patches, width, cols, count);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        const int blocks = (count - 1) / threads + 1;
        auto* values = scores.data_ptr<float>();
        seed_kernel<<<blocks, threads, 0, stream>>>(patches, values, cols, rows);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        // The seed pass is the last reader of the patch storage on this stream.
        spread_kernel<<<blocks, threads, 0, stream>>>(values, scratch, count, 1, cols);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        spread_kernel<<<blocks, threads, 0, stream>>>(scratch, values, count, cols, rows);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    // Stable ties preserve tile raster order, including on a uniform frame.
    const auto ranked = scores.argsort(/*stable=*/true, /*dim=*/0, /*descending=*/true);
    if (stride == 1) {
        expand_kernel<<<(16 * groups - 1) / threads + 1, threads, 0, stream>>>(
            ranked.data_ptr<int64_t>(), pixels.data_ptr<int64_t>(), width, cols, groups);
    } else {
        const int rays = 8 * groups;
        pilot_kernel<<<(rays - 1) / threads + 1, threads, 0, stream>>>(
            ranked.data_ptr<int64_t>(), pixels.data_ptr<int64_t>(), local.data_ptr<float>(),
            dirs.data_ptr<float>(), width, cols, rays, stride);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {pixels, dirs};
}

} // namespace zipnerf::pipeline
