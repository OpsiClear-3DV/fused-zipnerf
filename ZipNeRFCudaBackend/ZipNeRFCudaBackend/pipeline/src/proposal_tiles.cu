#include "proposal_tiles.h"
#include "ray_ops.cuh"

#include <climits>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace zipnerf::pipeline {
namespace {

constexpr int threads = 128;

struct TileGrid {
    int width, height, stride, cols, rows;
};

TileGrid tile_grid(int width, int height, int stride) {
    TORCH_CHECK(width > 0 && height > 0 && int64_t(width) * height <= INT_MAX && stride >= 1 && stride <= 8,
                "ZipNeRF: invalid image dimensions or proposal tile stride");
    return {width, height, stride, (width - 1) / stride + 1, (height - 1) / stride + 1};
}

__global__ void directions_kernel(const float* __restrict__ local, float* __restrict__ directions, TileGrid grid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= grid.cols * grid.rows * 3) return;
    const int tile = i / 3;
    const int x = (tile % grid.cols) * grid.stride, y = (tile / grid.cols) * grid.stride;
    const int dx = 3 * min(grid.stride - 1, grid.width - 1 - x);
    const int dy = min(grid.stride - 1, grid.height - 1 - y);
    const float* top = local + 3LL * (y * grid.width + x) + i % 3;
    const float* bottom = top + 3LL * dy * grid.width;
    directions[i] = ((top[0] + top[dx]) + (bottom[0] + bottom[dx])) * 0.25f;
}

struct Blend {
    int lo;
    float weight;
};

__device__ __forceinline__ Blend neighbors(int p, int extent, int stride, int count) {
    if (count == 1) return {0, 0.0f};
    // All but the last center are at i*stride + (stride-1)/2. Use doubled
    // coordinates to preserve half pixels, including at the shortened last tile.
    const int lo = min(max(p - stride / 2, 0) / stride, count - 2);
    const int delta = 2 * (p - lo * stride) - (stride - 1);
    const int span = stride + min(stride, extent - (lo + 1) * stride);
    return {lo, __saturatef(__fdiv_rn(float(delta), float(span)))};
}

__device__ __forceinline__ float blend(float a, float b, float w) {
    // Exact at both clamped ends, monotone in each input knot.
    return fmaf(w, b, fmaf(-w, a, a));
}

template<bool interpolate, bool scatter = false>
__global__ void distances_kernel(const int64_t* __restrict__ pixels, const float* __restrict__ source,
                                 float* __restrict__ output, TileGrid grid, int rays, int knots,
                                 unsigned reciprocal, sampling::RayWarp warp, const float* __restrict__ phases) {
    // Each lane computes the lookup once for one pixel in the supplied order.
    // Keep all lanes active for the shuffles, even in the last partial warp.
    const int ray = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31, first = ray - lane;
    if (first >= rays) return;
    const int pixel = ray < rays ? static_cast<int>(pixels[ray]) : 0;
    float phase;
    if constexpr (scatter) phase = ray < rays ? phases[ray] : 0.0f;
    const int x = pixel % grid.width, y = pixel / grid.width;
    int tile;
    float wx, wy;
    if constexpr (interpolate) {
        const Blend bx = neighbors(x, grid.width, grid.stride, grid.cols);
        const Blend by = neighbors(y, grid.height, grid.stride, grid.rows);
        tile = by.lo * grid.cols + bx.lo;
        wx = bx.weight;
        wy = by.weight;
    } else {
        tile = (y / grid.stride) * grid.cols + x / grid.stride;
    }

    // Write 32 consecutive knots per pass regardless of row length. For i <
    // 32*65, mulhi(i, ceil(2^32/knots)) gives exactly floor(i/knots).
    const int offset = (tile - lane) * knots;
    const int dx = grid.cols > 1 ? knots : 0;
    const int dy = grid.rows > 1 ? grid.cols * knots : 0;
    const int length = min(32, rays - first) * knots;
    #pragma unroll 4
    for (int start = 0; start < length; start += 32) {
        const int i = start + lane;
        const int owner = __umulhi(i, reciprocal);
        const int j = i + __shfl_sync(0xffffffffu, offset, owner);
        float value;
        if constexpr (interpolate) {
            const float u = __shfl_sync(0xffffffffu, wx, owner);
            const float v = __shfl_sync(0xffffffffu, wy, owner);
            const float top = blend(source[j], source[j + dx], u);
            const float bottom = blend(source[j + dy], source[j + dy + dx], u);
            value = sampling::s_to_t(blend(top, bottom, v), warp);
        } else if constexpr (scatter) {
            const float p = __shfl_sync(0xffffffffu, phase, owner);
            const int step = p < 0.0f ? -1 : 1;
            const int adjacent = lane + step;
            value = i < length ? source[j] : 0.0f;
            // Reuse this pass's loads except where a ray crosses a 32-knot boundary.
            float neighbor = __shfl_sync(0xffffffffu, value, adjacent & 31);
            const int knot = i - owner * knots;
            if (i < length && knot > 0 && knot < knots - 1) {
                if (static_cast<unsigned>(adjacent) >= 32u) neighbor = source[j + step];
                value = blend(value, neighbor, fabsf(p));
            }
        } else {
            value = source[j];
        }
        if (i < length) output[first * knots + i] = value;
    }
}

} // namespace

Tensor tile_directions(const Tensor& local, int width, int height, int stride) {
    const auto grid = tile_grid(width, height, stride);
    const int count = grid.cols * grid.rows;
    TORCH_CHECK(local.is_cuda() && local.is_contiguous() && local.scalar_type() == torch::kFloat &&
                local.dim() == 2 && local.size(0) == width * height && local.size(1) == 3 && count <= INT_MAX / 3,
                "ZipNeRF: expected contiguous CUDA float32 image directions [width*height, 3] for proposal tiles");
    const c10::cuda::CUDAGuard guard(local.device());
    auto directions = torch::empty({count, 3}, local.options());
    directions_kernel<<<(3 * count - 1) / threads + 1, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        local.data_ptr<float>(), directions.data_ptr<float>(), grid);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return directions;
}

Tensor tile_distances(const ProposalTiles& tiles, const Tensor& pixels, const Warp& warp) {
    const auto grid = tile_grid(tiles.width, tiles.height, tiles.stride);
    const auto& source = tiles.interpolate ? tiles.sdist : tiles.tdist;
    TORCH_CHECK(source.is_cuda() && source.is_contiguous() && source.scalar_type() == torch::kFloat &&
                source.dim() == 2 && source.size(0) == grid.rows * grid.cols && source.size(1) >= 3 &&
                source.size(1) <= sampling::max_intervals + 1 && source.numel() <= INT_MAX,
                "ZipNeRF: invalid proposal tile distances");
    const int knots = static_cast<int>(source.size(1));
    TORCH_CHECK(pixels.device() == source.device() && pixels.is_contiguous() && pixels.scalar_type() == torch::kLong &&
                pixels.dim() == 1 && pixels.numel() <= INT_MAX / knots, "ZipNeRF: invalid proposal tile pixel batch");
    const auto& phases = tiles.phases;
    if (phases.defined()) {
        TORCH_CHECK(!tiles.interpolate, "ZipNeRF: scatter requires nearest proposal tiles");
        TORCH_CHECK(phases.device() == source.device() && phases.is_contiguous() &&
                    phases.scalar_type() == torch::kFloat && phases.dim() == 1 && phases.numel() == pixels.numel(),
                    "ZipNeRF: expected one contiguous CUDA float32 scatter phase per batch ray");
    }
    TORCH_CHECK(warp.size() == 7, "ZipNeRF: invalid ray warp");
    const c10::cuda::CUDAGuard guard(source.device());
    const int rays = static_cast<int>(pixels.numel());
    auto output = torch::empty({rays, knots}, source.options());
    if (!rays) return output;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const int blocks = (rays - 1) / threads + 1;
    const unsigned reciprocal = UINT_MAX / knots + 1u;
    if (tiles.interpolate) {
        const sampling::RayWarp params{float(warp[0]), float(warp[1]), float(warp[2]), float(warp[3]),
                                       float(warp[4]), float(warp[5]), float(warp[6])};
        distances_kernel<true><<<blocks, threads, 0, stream>>>(pixels.data_ptr<int64_t>(), source.data_ptr<float>(),
            output.data_ptr<float>(), grid, rays, knots, reciprocal, params, nullptr);
    } else if (phases.defined()) {
        distances_kernel<false, true><<<blocks, threads, 0, stream>>>(pixels.data_ptr<int64_t>(), source.data_ptr<float>(),
            output.data_ptr<float>(), grid, rays, knots, reciprocal, sampling::RayWarp{}, phases.data_ptr<float>());
    } else {
        distances_kernel<false><<<blocks, threads, 0, stream>>>(pixels.data_ptr<int64_t>(), source.data_ptr<float>(),
            output.data_ptr<float>(), grid, rays, knots, reciprocal, sampling::RayWarp{}, nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

} // namespace zipnerf::pipeline
