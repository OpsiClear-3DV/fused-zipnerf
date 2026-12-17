#include "field.h"
#include "ray_ops.cuh"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <climits>
#include <cmath>
#include <type_traits>
#include <utility>

namespace zipnerf::pipeline {
namespace {

constexpr unsigned full = 0xffffffffu;
constexpr int warps = 4;
constexpr int bins = sampling::max_intervals;
static_assert(bins == 64);

struct Row {
    float s[bins + 1], t[bins + 1], prefix[bins + 1], centers[bins];
};

// Keep the actual bin thickness for the metric inverse, rather than recovering
// a small thickness by subtracting two rounded, potentially opaque prefixes.
struct OpticalRow : Row {
    float tau[bins];
};

__device__ __forceinline__ float last(float x) {
    return __shfl_sync(full, x, 31);
}

// At each merge, add the same left total to every prefix of the right child.
// Unlike a sliding-window scan this preserves order and exact zero plateaus
// even when the inputs differ by many orders of magnitude.
__device__ __forceinline__ float inclusive(float x, int lane) {
    #pragma unroll
    for (int half = 1; half < 32; half *= 2) {
        const int left_end = (lane & - (2 * half)) + half - 1;
        const float left = __shfl_sync(full, x, left_end);
        if (lane & half) x += left;
    }
    return x;
}

struct Prefix {
    float lo, hi, total;
};

__device__ __forceinline__ Prefix scan(float lo, float hi, int lane, bool wide) {
    lo = fminf(inclusive(lo, lane), FLT_MAX);
    float total = last(lo);
    if (wide) {
        hi = fminf(total + inclusive(hi, lane), FLT_MAX);
        total = last(hi);
    }
    return {lo, hi, total};
}

// Fast transcendental functions can reverse nearly coincident knots by an
// ulp. Only run a prefix maximum when a reversal actually occurred.
template<int width = 32>
__device__ __forceinline__ float ordered(float x, float carry, int lane) {
    const unsigned mask = width == 32 ? full : 0xffffu << (threadIdx.x & 16);
    const float prev = __shfl_up_sync(mask, x, 1, width);
    if (__any_sync(mask, x < (lane ? prev : carry))) {
        x = fmaxf(carry, x);
        #pragma unroll
        for (int step = 1; step < width; step *= 2) x = fmaxf(x, __shfl_up_sync(mask, x, step, width));
    }
    return x;
}

__device__ __forceinline__ float thickness(const Row& row, const float* raw, int i, int n, float norm) {
    if (i >= n || row.s[i + 1] <= row.s[i] || row.t[i + 1] <= row.t[i] || norm == 0.0f) return 0.0f;
    return fminf(sampling::activate_density(raw[i]) * (row.t[i + 1] - row.t[i]) * norm, FLT_MAX);
}

// Only for vanishing total opacity: match the step sampler's FLT_MIN mass
// floor and rescale before forming quantiles so fast-math FTZ cannot erase them.
constexpr float small_depth = 0x1p-96f;
__device__ __forceinline__ float floor_mass(const Row& row, float tau, int i, int n) {
    return i < n && row.s[i + 1] > row.s[i] ? fmaxf(tau, sampling::tiny) * 0x1p96f : 0.0f;
}

template<bool optical, class Storage>
__device__ __forceinline__ float sample_center(const Storage& row, bool wide, float target, bool floored,
                                               float blend, const sampling::RayWarp& warp) {
    const float q = optical && !floored ? -log1pf(-target) : target;
    // Unused lanes have zero thickness, so the table is padded with its final
    // value. Upper bound skips an entire plateau when q is exactly on a knot.
    int i = wide && row.prefix[32] <= q ? 32 : 0;
    #pragma unroll
    for (int step = 16; step; step >>= 1) {
        if (row.prefix[i + step] <= q) i += step;
    }
    const float a = row.s[i], b = row.s[i + 1];
    const float local = q - row.prefix[i];
    if constexpr (optical) {
        if (!floored) {
            const float tau = row.tau[i];
            const float t = fmaf(__saturatef(local / tau), row.t[i + 1] - row.t[i], row.t[i]);
            const float y = sampling::power_ladder(t, warp.power, warp.premult);
            const float exact = fminf(b, fmaxf(a, (y - warp.fn_near) / (warp.fn_far - warp.fn_near)));
            if (blend == 1.0f) return exact;
            // (target - C_i) / (C_{i+1} - C_i), cancelling the common
            // transmittance before subtraction for thin or distant bins.
            const float fraction = __saturatef(expm1f(-local) / expm1f(-tau));
            const float linear = fmaf(fraction, b - a, a);
            return fmaf(blend, exact, fmaf(-blend, linear, linear));
        }
    }
    return fmaf(__saturatef(local / (row.prefix[i + 1] - row.prefix[i])), b - a, a);
}

enum class Schedule { Single, Packed, Serial };

template<bool optical, int width, class Storage>
__device__ __forceinline__ void emit_schedule(Storage& row, bool wide, float total, bool floored, int ray,
                                              int samples, const sampling::RayWarp& warp, float blend, float pad,
                                              float* next_s, float* next_t) {
    // Packed schedules fit all centers and the trailing edge in a half warp.
    // Keep each half's centers in registers and order its knots independently.
    constexpr bool packed = width == 16;
    const int lane = threadIdx.x % width;
    float carry = 0.0f;
    float center;
    int start = 0;
    do {
        const int j = start + lane;
        center = 1.0f;
        if (j < samples) {
            const float u = __fdiv_rn(j + pad, samples - 1 + 2.0f * pad);
            center = total > 0.0f ? sample_center<optical>(row, wide, u * total, floored, blend, warp) : row.s[0];
        }
        center = ordered<width>(__saturatef(center), carry, lane);
        if constexpr (!packed) {
            row.centers[j] = center;
            carry = last(center);
        }
        start += width;
    } while (!packed && start < samples);
    if constexpr (!packed) __syncwarp();

    const int out = ray * (samples + 1);
    carry = warp.near;
    start = 0;
    do {
        const int j = start + lane;
        const int k = min(max(j, 1), samples - 1);
        float a, b;
        if constexpr (packed) {
            a = __shfl_sync(full, center, k - 1, width);
            b = __shfl_sync(full, center, k, width);
        }
        float t = warp.far;
        if (j <= samples) {
            if constexpr (!packed) {
                a = row.centers[k - 1];
                b = row.centers[k];
            }
            const float mid = 0.5f * (a + b);
            const float s = __saturatef(j == 0 ? 2.0f * a - mid : j == samples ? 2.0f * b - mid : mid);
            if (next_s) next_s[out + j] = s;
            t = sampling::s_to_t(s, warp);
        }
        t = ordered<width>(t, carry, lane);
        if (j <= samples) next_t[out + j] = t;
        if constexpr (!packed) carry = last(t);
        start += width;
    } while (!packed && start <= samples);
}

template<bool optical, Schedule schedule>
__global__ void optical_kernel(const float* raw, const float* sdist, const float* tdist, const float3* directions,
                               float* next_s, float* next_t, int rays, int n, int samples, sampling::RayWarp warp,
                               float blend, float pad, int low_samples, float* low_t) {
    __shared__ std::conditional_t<optical, OpticalRow, Row> rows[warps];
    const int lane = threadIdx.x, ray = blockIdx.x * warps + threadIdx.y;
    if (ray >= rays) return;
    auto& row = rows[threadIdx.y];
    const int base = ray * (n + 1);
    for (int i = lane; i <= n; i += 32) {
        row.s[i] = sdist[base + i];
        row.t[i] = tdist[base + i];
    }
    const float3 d = directions[ray];
    const float norm = norm3df(d.x, d.y, d.z);
    __syncwarp();

    raw += ray * n;
    const bool wide = n > 32;
    const float lo = thickness(row, raw, lane, n, norm);
    const float hi = wide ? thickness(row, raw, lane + 32, n, norm) : 0.0f;
    if constexpr (optical) {
        row.tau[lane] = lo;
        if (wide) row.tau[lane + 32] = hi;
    }
    Prefix p = scan(lo, hi, lane, wide);
    const bool floored = p.total < small_depth;
    if (floored) {
        p = scan(floor_mass(row, lo, lane, n), floor_mass(row, hi, lane + 32, n), lane, wide);
    } else if constexpr (optical) {
        // Invert in optical depth; only the total needs conversion to opacity.
        p.total = -expm1f(-p.total);
    } else {
        // Sum of termination weights telescopes to C_i = 1 - exp(-prefix_i).
        p.lo = ordered(-expm1f(-p.lo), 0.0f, lane);
        p.total = last(p.lo);
        if (wide) {
            p.hi = ordered(-expm1f(-p.hi), p.total, lane);
            p.total = last(p.hi);
        }
    }
    if (!lane) row.prefix[0] = 0.0f;
    row.prefix[lane + 1] = p.lo;
    if (wide) row.prefix[lane + 33] = p.hi;
    __syncwarp();

    constexpr bool packed = schedule == Schedule::Packed;
    constexpr int passes = schedule == Schedule::Serial ? 2 : 1;
    #pragma unroll 1
    for (int pass = 0; pass < passes; ++pass) {
        // Wide outputs reuse center storage after all edge reads finish.
        if (pass) __syncwarp();
        const bool low = packed ? lane >= 16 : pass != 0;
        emit_schedule<optical, packed ? 16 : 32>(row, wide, p.total, floored, ray, low ? low_samples : samples,
                                                warp, blend, pad, low ? nullptr : next_s, low ? low_t : next_t);
    }
}

} // namespace

std::pair<Tensor, Tensor> resample_optical(const Tensor& raw, const Tensor& sdist, const Tensor& tdist,
                                           const Tensor& directions, int samples, const Warp& warp,
                                           double blend, double pad, SecondarySchedule low) {
    TORCH_CHECK(!low.metric || (low.intervals >= 2 && low.intervals < samples),
                "ZipNeRF: expected 2 <= low < high optical intervals");
    TORCH_CHECK(raw.is_cuda() && raw.dim() == 2 && raw.size(1) >= 2 && raw.size(1) <= bins &&
                samples >= 2 && samples <= bins, "ZipNeRF: expected CUDA proposal rows and 2..64 input and output intervals");
    for (const auto* input : {&raw, &sdist, &tdist, &directions}) {
        TORCH_CHECK(input->device() == raw.device() && input->is_contiguous() && input->scalar_type() == torch::kFloat,
                    "ZipNeRF: optical inputs must be contiguous float32 tensors on the same CUDA device");
    }
    TORCH_CHECK(sdist.dim() == 2 && sdist.size(0) == raw.size(0) && sdist.size(1) == raw.size(1) + 1 &&
                tdist.sizes() == sdist.sizes() && directions.dim() == 2 && directions.size(0) == raw.size(0) &&
                directions.size(1) == 3 && sdist.numel() <= INT_MAX && raw.size(0) <= INT_MAX / (samples + 1),
                "ZipNeRF: inconsistent or oversized optical interval and ray shapes");
    TORCH_CHECK(blend >= 0.0 && blend <= 1.0 && pad >= 0.05 && pad <= 1.5,
                "ZipNeRF: optical blend must be in [0,1] and quantile pad in [0.05,1.5]");
    TORCH_CHECK(warp.size() == 7, "ZipNeRF: invalid ray warp");
    const sampling::RayWarp params{float(warp[0]), float(warp[1]), float(warp[2]), float(warp[3]),
                                   float(warp[4]), float(warp[5]), float(warp[6])};
    TORCH_CHECK(std::isfinite(params.near) && std::isfinite(params.far) && params.near < params.far &&
                std::isfinite(params.fn_far - params.fn_near) && params.fn_near < params.fn_far &&
                std::isfinite(params.power) && params.power != 0.0f && params.power != 1.0f &&
                std::isfinite(params.premult) && params.premult > 0.0f &&
                (params.power > 0.0f || (params.y_max > 0.0f && std::isfinite(params.y_max))),
                "ZipNeRF: invalid optical power ladder");

    const c10::cuda::CUDAGuard guard(raw.device());
    const int rays = static_cast<int>(raw.size(0));
    auto next_s = torch::empty({rays, samples + 1}, raw.options());
    auto next_t = torch::empty_like(next_s);
    if (low.metric) *low.metric = torch::empty({rays, low.intervals + 1}, raw.options());
    if (rays) {
        const auto run = [&](auto optical, auto schedule) {
            optical_kernel<decltype(optical)::value, decltype(schedule)::value>
                <<<(rays + warps - 1) / warps, dim3(32, warps), 0, c10::cuda::getCurrentCUDAStream()>>>(
                raw.data_ptr<float>(), sdist.data_ptr<float>(), tdist.data_ptr<float>(),
                reinterpret_cast<const float3*>(directions.data_ptr<float>()), next_s.data_ptr<float>(),
                next_t.data_ptr<float>(), rays, static_cast<int>(raw.size(1)), samples, params, float(blend), float(pad),
                low.intervals, low.metric ? low.metric->data_ptr<float>() : nullptr);
        };
        const auto launch = [&](auto optical) {
            if (!low.metric) run(optical, std::integral_constant<Schedule, Schedule::Single>{});
            else if (samples < 16) run(optical, std::integral_constant<Schedule, Schedule::Packed>{});
            else run(optical, std::integral_constant<Schedule, Schedule::Serial>{});
        };
        if (float(blend) == 0.0f) launch(std::false_type{});
        else launch(std::true_type{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {std::move(next_s), std::move(next_t)};
}

} // namespace zipnerf::pipeline
