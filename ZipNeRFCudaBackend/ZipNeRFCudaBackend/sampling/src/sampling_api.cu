#include "sampling_api.h"
#include "ray_ops.cuh"
#include "random.cuh"
#include "recurrent.h"
#include "zipnerf_config.h"

#include <climits>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>

#include <stdexcept>
#include <type_traits>

namespace zipnerf::sampling {

    constexpr int block_size = 128;
    constexpr float rgb_padding = 0.001f;
    constexpr int n_nerf_outputs = 8;  // raw density, rgb logits, zero padding

    struct ProposalLevels {
        int n_levels;
        int n_intervals[max_proposal_levels];
        const float* raw_density[max_proposal_levels];
        const float* sdist[max_proposal_levels];
        const float* tdist[max_proposal_levels];
        const float* weights[max_proposal_levels];
        float* raw_density_grad[max_proposal_levels];
        float interlevel_weight[max_proposal_levels];
        float interlevel_blur[max_proposal_levels];
    };

    __device__ inline float warp_sum(float value) {
        for (int offset = 16; offset > 0; offset /= 2) value += __shfl_down_sync(0xffffffffu, value, offset);
        return value;
    }

    __device__ inline float3 load_float3(const float* data, const int64_t idx) {
        return make_float3(data[3 * idx], data[3 * idx + 1], data[3 * idx + 2]);
    }

    __device__ inline float norm3(const float3 v) { return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z); }

    // Identity, sines by degree and axis, cosines, then zero padding.
    __device__ __forceinline__ void encode_direction(const float3 d, const int direction_degree, __half* encoded)
    {
        const float inv_norm = 1.0f / norm3(d);
        const float v[3] = {d.x * inv_norm, d.y * inv_norm, d.z * inv_norm};
        for (int i = 0; i < config::direction_block_width(direction_degree); i++) encoded[i] = __float2half(0.0f);
        for (int c = 0; c < 3; c++) {
            encoded[c] = __float2half(v[c]);
            for (int k = 0; k < direction_degree; k++) {
                float sin_value, cos_value;
                sincosf(scalbnf(v[c], k), &sin_value, &cos_value);
                encoded[3 + 3 * k + c] = __float2half(sin_value);
                encoded[3 + 3 * (direction_degree + k) + c] = __float2half(cos_value);
            }
        }
    }

    // First level samples a single unit interval (jitter < 0: centered samples).
    __device__ inline void initialize_ray(
        const float3 d, const float jitter, const int direction_degree, const int n_samples, const RayWarp& warp,
        __half* encoded, float* sdist, float* tdist)
    {
        encode_direction(d, direction_degree, encoded);
        const float t_init[2] = {0.0f, 1.0f};
        const float w_init[1] = {1.0f};
        sample_intervals(t_init, w_init, 1, 1.0f, n_samples, jitter, sdist);
        for (int i = 0; i <= n_samples; i++) tdist[i] = s_to_t(sdist[i], warp);
    }

    // world-space ray direction of a local camera direction (c2w: row-major 3x4)
    __device__ inline float3 world_direction(const float* m, const float3 local) {
        return make_float3(m[0] * local.x + m[1] * local.y + m[2] * local.z, m[4] * local.x + m[5] * local.y + m[6] * local.z, m[8] * local.x + m[9] * local.y + m[10] * local.z);
    }

    // Centered fitting shares the pixel and camera transform with the tile ray and supplies cached knots.
    template <bool Fit>
    __global__ void generate_rays_kernel(
        const uint64_t seed,
        const int64_t n_pixels,
        const int64_t* __restrict__ view_offsets,
        const int n_views,
        const int* __restrict__ view_cameras,
        const int64_t* __restrict__ camera_offsets,
        const float* __restrict__ local_directions,
        const float* __restrict__ c2w,
        const float* __restrict__ camera_radii,
        const uint8_t* __restrict__ pool_rgb,
        float* __restrict__ origins,
        float* __restrict__ directions,
        float* __restrict__ radii,
        float* __restrict__ rgb,
        __half* __restrict__ encoded_directions,
        float* __restrict__ sdist,
        float* __restrict__ tdist,
        const int direction_degree,
        const int n_samples,
        const RayWarp warp,
        const int n_rays,
        const float* __restrict__ tile_local,
        float* __restrict__ tile_directions)
    {
        const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (ray_idx >= n_rays) return;
        const int64_t pixel_idx = static_cast<int64_t>(random::uniform_int(seed, random::pixel, ray_idx, n_pixels));
        // last view whose offset is <= pixel_idx
        int lo = 0, hi = n_views;
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (view_offsets[mid] <= pixel_idx) lo = mid; else hi = mid;
        }
        const int camera = view_cameras[lo];
        const int64_t local_idx = camera_offsets[camera] + pixel_idx - view_offsets[lo];
        const float3 local = load_float3(local_directions, local_idx);
        const float* m = c2w + 12 * lo;
        const float3 d = world_direction(m, local);
        origins[3 * ray_idx] = m[3];
        origins[3 * ray_idx + 1] = m[7];
        origins[3 * ray_idx + 2] = m[11];
        directions[3 * ray_idx] = d.x;
        directions[3 * ray_idx + 1] = d.y;
        directions[3 * ray_idx + 2] = d.z;
        radii[ray_idx] = camera_radii[camera];
        if (!Fit || rgb) {
            for (int c = 0; c < 3; c++) rgb[3 * ray_idx + c] = pool_rgb[3 * pixel_idx + c] / 255.0f;
        }
        auto* encoded = encoded_directions + ray_idx * config::direction_block_width(direction_degree);
        if constexpr (Fit) {
            if (tile_local) {
                const float3 tile = world_direction(m, load_float3(tile_local, local_idx));
                tile_directions[3 * ray_idx] = tile.x;
                tile_directions[3 * ray_idx + 1] = tile.y;
                tile_directions[3 * ray_idx + 2] = tile.z;
            }
            encode_direction(d, direction_degree, encoded);
        } else {
            initialize_ray(d, random::uniform(seed, random::jitter, ray_idx), direction_degree, n_samples, warp,
                encoded, sdist + ray_idx * (n_samples + 1), tdist + ray_idx * (n_samples + 1));
        }
    }

    // inference: rays of the given pixels of a view (centered samples)
    __global__ void view_rays_kernel(
        const int64_t* __restrict__ pixel_indices,
        const float* __restrict__ local_directions,
        const float* __restrict__ c2w,
        const float radius,
        float* __restrict__ origins,
        float* __restrict__ directions,
        float* __restrict__ radii,
        __half* __restrict__ encoded_directions,
        float* __restrict__ sdist,
        float* __restrict__ tdist,
        const int direction_degree,
        const int n_samples,
        const RayWarp warp,
        const int n_rays)
    {
        const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (ray_idx >= n_rays) return;
        const float3 d = world_direction(c2w, load_float3(local_directions, pixel_indices[ray_idx]));
        origins[3 * ray_idx] = c2w[3];
        origins[3 * ray_idx + 1] = c2w[7];
        origins[3 * ray_idx + 2] = c2w[11];
        directions[3 * ray_idx] = d.x;
        directions[3 * ray_idx + 1] = d.y;
        directions[3 * ray_idx + 2] = d.z;
        radii[ray_idx] = radius;
        initialize_ray(d, -1.0f, direction_degree, n_samples, warp,
            encoded_directions + ray_idx * config::direction_block_width(direction_degree), sdist + ray_idx * (n_samples + 1), tdist + ray_idx * (n_samples + 1));
    }

    // inference: encode camera directions once per ray, with packed stores for degree four
    template <bool Packed>
    __global__ void view_rays_cached_kernel(
        const int64_t* pixel_indices, const float* local_directions, const float* c2w,
        const float radius, float* origins, float* directions, float* radii,
        __half* encoded_directions, const int degree, const int n_rays)
    {
        const int direction_degree = Packed ? 4 : degree;
        const int ray = blockIdx.x * blockDim.x + threadIdx.x;
        if (ray >= n_rays) return;
        const float3 d = world_direction(c2w, load_float3(local_directions, pixel_indices[ray]));
        origins[3 * ray] = c2w[3];
        origins[3 * ray + 1] = c2w[7];
        origins[3 * ray + 2] = c2w[11];
        directions[3 * ray] = d.x;
        directions[3 * ray + 1] = d.y;
        directions[3 * ray + 2] = d.z;
        radii[ray] = radius;
        if constexpr (Packed) {
            static_assert(config::direction_block_width(4) == 32);
            union DirectionBits { __half values[32]; uint4 vectors[4]; } bits;
            encode_direction(d, 4, bits.values);
            #pragma unroll
            for (int i = 0; i < 4; i++) reinterpret_cast<uint4*>(encoded_directions + ray * 32)[i] = bits.vectors[i];
        } else {
            encode_direction(d, direction_degree, encoded_directions + ray * config::direction_block_width(direction_degree));
        }
    }

    // centered first-level intervals are identical for every ray
    __global__ void broadcast_distances_kernel(const float* source_s, const float* source_t,
        float* sdist, float* tdist, const int64_t count, const int columns)
    {
        const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < count) {
            sdist[i] = source_s[i % columns];
            tdist[i] = source_t[i % columns];
        }
    }

    // initialization of given rays, with random jitter for seed >= 0 (as generate_rays) and centered samples otherwise
    __global__ void initialize_rays_kernel(
        const int64_t seed,
        const float* __restrict__ directions,
        __half* __restrict__ encoded_directions,
        float* __restrict__ sdist,
        float* __restrict__ tdist,
        const int direction_degree,
        const int n_samples,
        const RayWarp warp,
        const int n_rays)
    {
        const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (ray_idx >= n_rays) return;
        const float jitter = seed >= 0 ? random::uniform(seed, random::jitter, ray_idx) : -1.0f;
        initialize_ray(load_float3(directions, ray_idx), jitter, direction_degree, n_samples, warp,
            encoded_directions + ray_idx * config::direction_block_width(direction_degree), sdist + ray_idx * (n_samples + 1), tdist + ray_idx * (n_samples + 1));
    }

    // uniform random numbers of the training kernels, materialized for the reference implementation
    __global__ void sample_uniforms_kernel(const uint64_t seed, float* __restrict__ values, const uint64_t stream, const int64_t n) {
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx < n) values[idx] = random::uniform(seed, stream, idx);
    }

    __global__ void composite_and_resample_kernel(
        const float* __restrict__ raw_density,
        const float* __restrict__ sdist,
        const float* __restrict__ tdist,
        const float* __restrict__ directions,
        float* __restrict__ weights,
        float* __restrict__ sdist_next,
        float* __restrict__ tdist_next,
        const int n_intervals,
        const float exponent,
        const int refinement,
        const int n_samples,
        const int64_t seed,
        const int next_level,
        const RayWarp warp,
        const int n_rays)
    {
        const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (ray_idx >= n_rays) return;
        const float* t = tdist + ray_idx * (n_intervals + 1);
        float density[max_intervals];
        for (int i = 0; i < n_intervals; i++) density[i] = activate_density(raw_density[ray_idx * n_intervals + i]);
        float* w = weights + ray_idx * n_intervals;
        composite(density, t, n_intervals, norm3(load_float3(directions, ray_idx)), w, nullptr);
        float* s_next = sdist_next + ray_idx * (n_samples + 1);
        const float jitter = seed >= 0 ? random::uniform(seed, random::jitter + next_level, ray_idx) : -1.0f;
        const float* s = sdist + ray_idx * (n_intervals + 1);
        // Keep the composited weights for training losses; density is now scratch.
        if (refinement) refine_weights(s, w, n_intervals, refinement, density);
        sample_intervals(s, refinement ? density : w, n_intervals, exponent, n_samples, jitter, s_next);
        for (int i = 0; i <= n_samples; i++) tdist_next[ray_idx * (n_samples + 1) + i] = s_to_t(s_next[i], warp);
    }

    // one warp cooperatively stages the intervals of 32 neighboring rays
    __global__ void resample_coalesced_kernel(
        const float* raw, const float* sdist, const float* tdist, const float* directions,
        float* next_s, float* next_t, const int intervals, const int samples, const RayWarp warp, const int rays)
    {
        constexpr int stride = max_intervals + 1;
        __shared__ float shared[32 * stride];
        const int lane = threadIdx.x;
        const int first = blockIdx.x * 32, ray = first + lane;
        float density[max_intervals], weights[max_intervals];

        for (int i = lane; i < 32 * intervals; i += 32) {
            const int row = i / intervals, column = i % intervals;
            shared[row * stride + column] = first + row < rays ? raw[first * intervals + i] : 0.0f;
        }
        __syncwarp();
        if (ray < rays) {
            for (int i = 0; i < intervals; i++) density[i] = activate_density(shared[lane * stride + i]);
        }
        __syncwarp();
        for (int i = lane; i < 32 * stride; i += 32) {
            shared[i] = first + i / stride < rays ? tdist[first * stride + i] : 0.0f;
        }
        __syncwarp();
        if (ray < rays) {
            composite(density, shared + lane * stride, intervals, norm3(load_float3(directions, ray)), weights, nullptr);
        }
        __syncwarp();
        for (int i = lane; i < 32 * stride; i += 32) {
            shared[i] = first + i / stride < rays ? sdist[first * stride + i] : 0.0f;
        }
        __syncwarp();
        // sample_intervals computes all centers before writing any endpoints,
        // so its input/output may share this ray's disjoint shared-memory row.
        if (ray < rays) sample_intervals(shared + lane * stride, weights,
            intervals, 1.0f, samples, -1.0f, shared + lane * stride);
        __syncwarp();
        for (int i = lane; i < 32 * (samples + 1); i += 32) {
            const int row = i / (samples + 1), column = i % (samples + 1);
            if (first + row < rays) {
                const float value = shared[row * stride + column];
                next_s[first * (samples + 1) + i] = value;
                next_t[first * (samples + 1) + i] = s_to_t(value, warp);
            }
        }
    }

    // One lane per ray for the ordered sums, then one lane per center for inverse CDF.
    template <bool Adaptive>
    __global__ void resample_16_kernel(
        const float* raw, const float* sdist, const float* tdist, const float* directions,
        float* next_s, float* next_t, const int samples, const RayWarp warp, const int rays,
        const float power, const int refinement)
    {
        constexpr int bins = 16, stride = bins + 1;
        __shared__ float s_rows[block_size * stride], cdf_rows[block_size * stride];
        const int lane = threadIdx.x % 32, tile = threadIdx.x - lane;
        const int first = blockIdx.x * block_size + tile, ray = first + lane;
        if (first >= rays) return;
        float* s = s_rows + tile * stride;
        float* cdf = cdf_rows + tile * stride;
        const int base = lane * stride;

        // Pad the raw rows to the same bank-friendly pitch as the endpoints.
        #pragma unroll
        for (int i = lane; i < 32 * bins; i += 32)
            s[i + i / bins] = first + i / bins < rays ? raw[first * bins + i] : 0.0f;
        __syncwarp();
        float density[bins];
        #pragma unroll
        for (int i = 0; i < bins; i++) density[i] = activate_density(s[base + i]);
        __syncwarp();
        #pragma unroll
        for (int i = lane; i < 32 * stride; i += 32) {
            s[i] = first + i / stride < rays ? sdist[first * stride + i] : 0.0f;
            cdf[i] = first + i / stride < rays ? tdist[first * stride + i] : 0.0f;
        }
        __syncwarp();

        // Preserve composite and sample_intervals' FP32 accumulation order.
        float p[bins], max_logit = -INFINITY;
        const float norm = ray < rays ? norm3(load_float3(directions, ray)) : 0.0f;
        composite(density, cdf + base, bins, norm, p, nullptr);
        if constexpr (Adaptive) {
            if (refinement) refine_weights(s + base, p, bins, refinement, p);
        }
        const float exponent = Adaptive ? power : 1.0f;
        #pragma unroll
        for (int i = 0; i < bins; i++) {
            p[i] = s[base + i + 1] > s[base + i] ? exponent * logf(fmaxf(p[i], tiny)) : -INFINITY;
            max_logit = fmaxf(max_logit, p[i]);
        }
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < bins; i++) {
            p[i] = p[i] == -INFINITY ? 0.0f : expf(p[i] - max_logit);
            sum += p[i];
        }
        float acc = 0.0f;
        cdf[base] = 0.0f;
        #pragma unroll
        for (int i = 1; i < bins; i++) {
            acc += p[i - 1] / sum;
            cdf[base + i] = fminf(acc, 1.0f);
        }
        cdf[base + bins] = 1.0f;
        __syncwarp();

        const int shift = samples <= 8 ? 3 : 4;
        const int rows = 32 >> shift, j = lane & ((1 << shift) - 1);
        const float pad = 1.0f / (2 * samples);
        const float u = pad + j * ((1.0f - 2.0f * pad - eps) / (samples - 1));
        // Four independent upper bounds per lane; ties skip the entire plateau.
        for (int start = lane >> shift; start < 32; start += 4 * rows) {
            float centers[4];
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int row = (start + k * rows) * stride;
                int i = row;
                #pragma unroll
                for (int step = bins / 2; step; step /= 2)
                    if (cdf[i + step] <= u) i += step;
                const float offset = fminf(fmaxf((u - cdf[i]) / fmaxf(eps * eps, cdf[i + 1] - cdf[i]), 0.0f), 1.0f);
                centers[k] = s[i] + offset * (s[i + 1] - s[i]);
            }
            // Compact these rows in place, never overwriting a later row's CDF.
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int out = (start + k * rows) * (samples + 1) + j;
                const float center = centers[k];
                const float neighbor = __shfl_sync(0xffffffffu, center, j ? lane - 1 : lane + 1);
                const float mid = 0.5f * (neighbor + center);
                if (j < samples) cdf[out] = j ? mid : 2.0f * center - mid;
                if (j == samples - 1) cdf[out + 1] = 2.0f * center - mid;
            }
        }
        __syncwarp();
        const int count = min(32, rays - first) * (samples + 1);
        for (int i = lane; i < count; i += 32) {
            const float value = fminf(fmaxf(cdf[i], 0.0f), 1.0f);
            next_s[first * (samples + 1) + i] = value;
            next_t[first * (samples + 1) + i] = s_to_t(value, warp);
        }
    }

    // inference retains proposal weights locally; only the next intervals are written
    __global__ void resample_inference_kernel(
        const float* raw_density, const float* sdist, const float* tdist, const float* directions,
        float* sdist_next, float* tdist_next, const int n_intervals, const int n_samples,
        const RayWarp warp, const int n_rays, const float power, const int refinement)
    {
        const int ray = blockIdx.x * blockDim.x + threadIdx.x;
        if (ray >= n_rays) return;
        float density[max_intervals], weights[max_intervals];
        for (int i = 0; i < n_intervals; i++) density[i] = activate_density(raw_density[ray * n_intervals + i]);
        composite(density, tdist + ray * (n_intervals + 1), n_intervals, norm3(load_float3(directions, ray)), weights, nullptr);
        float* next = sdist_next + ray * (n_samples + 1);
        const float* s = sdist + ray * (n_intervals + 1);
        if (refinement) refine_weights(s, weights, n_intervals, refinement, weights);
        sample_intervals(s, weights, n_intervals, power, n_samples, -1.0f, next);
        for (int i = 0; i <= n_samples; i++) tdist_next[ray * (n_samples + 1) + i] = s_to_t(next[i], warp);
    }

    __device__ inline void activate_final(const __half* logits, float& density, float3& color, float3& s) {
        density = activate_density(__half2float(logits[0]));
        s = make_float3(
            1.0f / (1.0f + expf(-__half2float(logits[1]))),
            1.0f / (1.0f + expf(-__half2float(logits[2]))),
            1.0f / (1.0f + expf(-__half2float(logits[3]))));
        color = make_float3(s.x * (1.0f + 2.0f * rgb_padding) - rgb_padding,
                            s.y * (1.0f + 2.0f * rgb_padding) - rgb_padding,
                            s.z * (1.0f + 2.0f * rgb_padding) - rgb_padding);
    }

    // densities, colors (and their sigmoids), optical depths, and weights of the final level from the NeRF MLP outputs
    __device__ inline void evaluate_final(
        const __half* nerf_outputs, const float* t,
        const int n, const float direction_norm, const int ray_idx,
        float* density, float* x, float* w, float3* colors, float3* sigmoids)
    {
        for (int i = 0; i < n; i++) {
            const int64_t sample_idx = static_cast<int64_t>(ray_idx) * n + i;
            activate_final(nerf_outputs + n_nerf_outputs * sample_idx, density[i], colors[i], sigmoids[i]);
        }
        composite(density, t, n, direction_norm, w, x);
    }

    // backpropagates gradients of the weights of n intervals to the raw densities (activation with bias -1)
    __device__ inline void weights_backward_to_raw(float* grad, const float* x, const float* w, const float* density, const float* raw, const float* t, const int n, const float direction_norm) {
        composite_backward(grad, x, w, n);
        for (int i = 0; i < n; i++) {
            const bool clipped = raw[i] - 1.0f > max_density_exponent;
            grad[i] = clipped ? 0.0f : grad[i] * (t[i + 1] - t[i]) * direction_norm * density[i];
        }
    }

    __global__ void train_final_kernel(
        const __half* __restrict__ nerf_outputs,
        const float* __restrict__ sdist,
        const float* __restrict__ tdist,
        const ProposalLevels proposals,
        const float* __restrict__ directions,
        const uint64_t seed,
        const float* __restrict__ rgb_target,
        __half* __restrict__ nerf_outputs_grad,
        float* __restrict__ loss_sums,
        const int n_intervals,
        const float charbonnier_padding,
        const float distortion_weight,
        const float distortion_power,
        const float distortion_premult,
        const float grad_scale,
        const int n_rays)
    {
        const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
        // inactive threads take part in the warp reductions with zero contributions
        const bool active = ray_idx < n_rays;
        const int n = active ? n_intervals : 0;
        const float inv_n_rays = 1.0f / n_rays;
        float loss_data = 0.0f, loss_mse = 0.0f, loss_interlevel = 0.0f, loss_distortion = 0.0f;

        const float* t = tdist + static_cast<int64_t>(ray_idx) * (n_intervals + 1);
        const float* s = sdist + static_cast<int64_t>(ray_idx) * (n_intervals + 1);
        const float direction_norm = active ? norm3(load_float3(directions, ray_idx)) : 0.0f;
        float density[max_intervals], x[max_intervals], w[max_intervals], grad_w[max_intervals];
        float3 colors[max_intervals], sigmoids[max_intervals];
        evaluate_final(nerf_outputs, t, n, direction_norm, ray_idx, density, x, w, colors, sigmoids);

        // charbonnier data loss of the composited color
        float3 rgb = make_float3(0.0f, 0.0f, 0.0f);
        float acc = 0.0f;
        for (int i = 0; i < n; i++) {
            rgb.x += w[i] * colors[i].x;
            rgb.y += w[i] * colors[i].y;
            rgb.z += w[i] * colors[i].z;
            acc += w[i];
        }
        float3 grad_rgb = make_float3(0.0f, 0.0f, 0.0f);
        float3 bg = make_float3(0.0f, 0.0f, 0.0f);
        if (active) {
            bg = make_float3(random::uniform(seed, random::background, 3 * ray_idx), random::uniform(seed, random::background, 3 * ray_idx + 1), random::uniform(seed, random::background, 3 * ray_idx + 2));
            const float background_weight = fmaxf(1.0f - acc, 0.0f);
            const float3 target = load_float3(rgb_target, ray_idx);
            const float r[3] = {rgb.x + background_weight * bg.x - target.x, rgb.y + background_weight * bg.y - target.y, rgb.z + background_weight * bg.z - target.z};
            float g[3];
            for (int c = 0; c < 3; c++) {
                const float q = sqrtf(r[c] * r[c] + charbonnier_padding * charbonnier_padding);
                loss_data += q * inv_n_rays / 3.0f;
                loss_mse += r[c] * r[c] * inv_n_rays / 3.0f;
                g[c] = r[c] / q * inv_n_rays / 3.0f;
            }
            grad_rgb = make_float3(g[0], g[1], g[2]);
        }
        const float grad_background = 1.0f - acc >= 0.0f ? grad_rgb.x * bg.x + grad_rgb.y * bg.y + grad_rgb.z * bg.z : 0.0f;
        for (int i = 0; i < n; i++) {
            grad_w[i] = grad_rgb.x * colors[i].x + grad_rgb.y * colors[i].y + grad_rgb.z * colors[i].z - grad_background;
        }

        // distortion loss on the curved metric distances
        if (n > 0) {
            float u[max_intervals], ds[max_intervals];
            float previous = power_ladder(t[0], distortion_power, distortion_premult);
            float w_total = 0.0f, wu_total = 0.0f;
            for (int i = 0; i < n; i++) {
                const float next = power_ladder(t[i + 1], distortion_power, distortion_premult);
                u[i] = 0.5f * (previous + next);
                ds[i] = next - previous;
                previous = next;
                w_total += w[i];
                wu_total += w[i] * u[i];
            }
            const float scale = distortion_weight * inv_n_rays;
            float w_before = 0.0f, wu_before = 0.0f, loss = 0.0f;
            for (int i = 0; i < n; i++) {
                const float w_after = w_total - w_before - w[i], wu_after = wu_total - wu_before - w[i] * u[i];
                const float inter = u[i] * w_before - wu_before + wu_after - u[i] * w_after;  // sum_j w_j |u_i - u_j|
                loss += w[i] * (u[i] * w_before - wu_before) * 2.0f + w[i] * w[i] * ds[i] / 3.0f;
                grad_w[i] += scale * (2.0f * inter + 2.0f / 3.0f * w[i] * ds[i]);
                w_before += w[i];
                wu_before += w[i] * u[i];
            }
            loss_distortion += scale * loss;
        }

        // gradients of the final level's raw outputs (raw density and rgb logits, zero padding)
        float raw[max_intervals];
        for (int i = 0; i < n; i++) raw[i] = __half2float(nerf_outputs[n_nerf_outputs * (static_cast<int64_t>(ray_idx) * n_intervals + i)]);
        weights_backward_to_raw(grad_w, x, w, density, raw, t, n, direction_norm);
        for (int i = 0; i < n; i++) {
            __half* grad = nerf_outputs_grad + n_nerf_outputs * (static_cast<int64_t>(ray_idx) * n_intervals + i);
            const float3 sg = sigmoids[i];
            const float color_scale = w[i] * grad_scale * (1.0f + 2.0f * rgb_padding);
            grad[0] = __float2half(grad_scale * grad_w[i]);
            grad[1] = __float2half(color_scale * grad_rgb.x * sg.x * (1.0f - sg.x));
            grad[2] = __float2half(color_scale * grad_rgb.y * sg.y * (1.0f - sg.y));
            grad[3] = __float2half(color_scale * grad_rgb.z * sg.z * (1.0f - sg.z));
            for (int c = 4; c < n_nerf_outputs; c++) grad[c] = __float2half(0.0f);
        }

        // interlevel losses of the proposal levels against the blurred final weights
        for (int level = 0; level < proposals.n_levels; level++) {
            const int n_p = active ? proposals.n_intervals[level] : 0;
            const int64_t offset = static_cast<int64_t>(ray_idx) * proposals.n_intervals[level];
            const float* s_p = proposals.sdist[level] + offset + ray_idx;
            const float* t_p = proposals.tdist[level] + offset + ray_idx;
            const float* w_p = proposals.weights[level] + offset;
            float grad_p[max_intervals], raw_p[max_intervals], density_p[max_intervals], x_p[max_intervals];
            if (n_p > 0) blur_and_resample(s_p, n_p + 1, s, w, n, proposals.interlevel_blur[level], grad_p);
            const float scale = proposals.interlevel_weight[level] * inv_n_rays / max(n_p, 1);
            for (int i = 0; i < n_p; i++) {
                const float r = fmaxf(grad_p[i] - w_p[i], 0.0f);
                const float denominator = w_p[i] + eps;
                loss_interlevel += scale * r * r / denominator;
                grad_p[i] = scale * (-2.0f * r / denominator - r * r / (denominator * denominator));
                raw_p[i] = proposals.raw_density[level][offset + i];
                density_p[i] = activate_density(raw_p[i]);
                x_p[i] = density_p[i] * (t_p[i + 1] - t_p[i]) * direction_norm;
            }
            weights_backward_to_raw(grad_p, x_p, w_p, density_p, raw_p, t_p, n_p, direction_norm);
            for (int i = 0; i < n_p; i++) proposals.raw_density_grad[level][offset + i] = grad_p[i];
        }

        loss_data = warp_sum(loss_data);
        loss_mse = warp_sum(loss_mse);
        loss_interlevel = warp_sum(loss_interlevel);
        loss_distortion = warp_sum(loss_distortion);
        if (loss_sums != nullptr && threadIdx.x % 32 == 0) {
            atomicAdd(loss_sums, loss_data);
            atomicAdd(loss_sums + 1, loss_mse);
            atomicAdd(loss_sums + 2, loss_interlevel);
            atomicAdd(loss_sums + 3, loss_distortion);
        }
    }

    struct FinalSamples {
        const __half* outputs;
        const float* edges;

        __device__ FinalSamples row(const int64_t ray, const int n) const {
            return {outputs + ray * n * n_nerf_outputs, edges + ray * (n + 1)};
        }

        __device__ FinalSamples at(const int i) const {
            return {outputs + i * n_nerf_outputs, edges + i};
        }
    };

    struct SplitBatch {
        const int* selected;
        FinalSamples children;
        int group, splits;
    };

    // Both rendering and diagnostic expansion use this virtual splice. On an
    // unselected ray parent == n, so only the original samples are addressed.
    struct FinalRay {
        FinalSamples base, children;
        int parent, extra;

        __device__ FinalSamples at(const int i) const {
            if (i < parent) return base.at(i);
            if (i <= parent + extra) return children.at(i - parent);
            return base.at(i - extra);
        }
    };

    template <bool Recurrent>
    __device__ inline FinalRay final_ray(FinalSamples base, SplitBatch work, const int ray, const int n) {
        FinalRay result{base.row(ray, n), {}, n, 0};
        if constexpr (Recurrent) {
            const int64_t slot = ray / work.group;
            if (work.selected[2 * slot] == ray) {
                result.parent = work.selected[2 * slot + 1];
                result.extra = work.splits - 1;
                result.children = work.children.row(slot, work.splits);
            }
        }
        return result;
    }

    __global__ void expand_intervals_kernel(FinalSamples base, SplitBatch work, const int n, const int rays,
                                            __half* outputs, float* edges) {
        const int width = n + work.splits - 1;
        const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (index >= static_cast<int64_t>(rays) * width) return;
        const int ray_idx = static_cast<int>(index / width), i = index % width;
        const FinalRay ray = final_ray<true>(base, work, ray_idx, n);
        const bool padding = i >= n + ray.extra;
        const FinalSamples sample = padding ? FinalSamples{} : ray.at(i);
        #pragma unroll
        for (int c = 0; c < n_nerf_outputs; ++c)
            outputs[index * n_nerf_outputs + c] = padding ? __float2half(0.0f) : sample.outputs[c];
        edges[index + ray_idx] = padding ? ray.base.edges[n] : sample.edges[0];
        if (i == width - 1) edges[index + ray_idx + 1] = ray.base.edges[n];
    }

    // Stream intervals in depth order. Only the median needs a second pass;
    // neither path materializes a merged prediction tensor.
    template <bool Recurrent, bool Median>
    __global__ void composite_final_kernel(
        FinalSamples base,
        SplitBatch work,
        const float* __restrict__ directions,
        const float* __restrict__ background,
        const int64_t* __restrict__ pixel_indices,
        float* __restrict__ rgb,
        float* __restrict__ alpha,
        float* __restrict__ depth,
        const int n_intervals,
        const int n_rays)
    {
        const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (ray_idx >= n_rays) return;
        const FinalRay ray = final_ray<Recurrent>(base, work, ray_idx, n_intervals);
        const int n = n_intervals + ray.extra;
        const float direction_norm = norm3(load_float3(directions, ray_idx));
        float3 color = make_float3(0.0f, 0.0f, 0.0f);
        float acc = 0.0f, optical_depth = 0.0f, weighted_log_t = 0.0f;
        float weights[max_intervals];
        for (int i = 0; i < n; ++i) {
            const FinalSamples sample = ray.at(i);
            float density;
            float3 rgb_i, sigmoid;
            activate_final(sample.outputs, density, rgb_i, sigmoid);
            const float lo = sample.edges[0], hi = sample.edges[1];
            // Same ordered recurrence as composite(), consuming each weight immediately.
            const float x = density * (hi - lo) * direction_norm;
            const float w = -expm1f(-x) * expf(-optical_depth);
            optical_depth += x;
            color.x += w * rgb_i.x;
            color.y += w * rgb_i.y;
            color.z += w * rgb_i.z;
            acc += w;
            if constexpr (Median) weights[i] = w;
            else if (depth && w != 0.0f) weighted_log_t += w * logf(0.5f * (lo + hi));
        }
        const float background_weight = fmaxf(1.0f - acc, 0.0f);
        const int64_t pixel = pixel_indices[ray_idx];
        rgb[3 * pixel] = color.x + background_weight * background[0];
        rgb[3 * pixel + 1] = color.y + background_weight * background[1];
        rgb[3 * pixel + 2] = color.z + background_weight * background[2];
        if (alpha != nullptr) alpha[pixel] = acc;
        if constexpr (Median) {
            // Use the start of the first positive interval reaching half the mass.
            const float target = 0.5f * acc;
            float cw = 0.0f, median = ray.base.edges[n_intervals];
            for (int i = 0; i < n; ++i) {
                cw += weights[i];
                if (weights[i] > 0.0f && cw >= target) {
                    median = ray.at(i).edges[0];
                    break;
                }
            }
            depth[pixel] = median;
        } else if (depth) {
            // Expected log distance prevents small weights far out from dominating.
            const float expected = expf(weighted_log_t / fmaxf(acc, eps));
            depth[pixel] = fminf(fmaxf(expected, ray.base.edges[0]), ray.base.edges[n_intervals]);
        }
    }

    static void check_input(const torch::Tensor& tensor, const char* name, const torch::ScalarType dtype) {
        if (!tensor.is_cuda() || !tensor.is_contiguous() || tensor.scalar_type() != dtype) {
            throw std::runtime_error(std::string("ZipNeRF: ") + name + " must be a contiguous cuda tensor of the expected type");
        }
    }

    static RayWarp make_ray_warp(const std::vector<double>& values) {
        if (values.size() != 7) throw std::runtime_error("ZipNeRF: invalid ray warp");
        return {
            static_cast<float>(values[0]), static_cast<float>(values[1]), static_cast<float>(values[2]), static_cast<float>(values[3]),
            static_cast<float>(values[4]), static_cast<float>(values[5]), static_cast<float>(values[6])
        };
    }

    static int n_blocks(const int64_t n) { return static_cast<int>((n + block_size - 1) / block_size); }

    static void check_n_intervals(const int64_t n) {
        if (n < 2 || n > max_intervals) throw std::runtime_error("ZipNeRF: unsupported number of samples per level");
    }

    void check_resampling(const double power, const int refinement) {
        if (!(power >= 0.25 && power <= 4.0))
            throw std::runtime_error("ZipNeRF: sampling power must be in [0.25, 4]");
        if (refinement < 0 || refinement > 2)
            throw std::runtime_error("ZipNeRF: refinement must be in [0, 2]");
    }

    template <bool Fit>
    static std::vector<torch::Tensor> generate_rays_impl(
        const int64_t seed,
        const int n_rays,
        const torch::Tensor& view_offsets,
        const torch::Tensor& view_cameras,
        const torch::Tensor& camera_offsets,
        const torch::Tensor& local_directions,
        const torch::Tensor& c2w,
        const torch::Tensor& camera_radii,
        const torch::Tensor& pool_rgb,
        const int direction_degree,
        const int n_samples,
        const std::vector<double>& ray_warp,
        const torch::Tensor& tile_local,
        const bool include_rgb)
    {
        check_input(view_offsets, "view_offsets", torch::kLong);
        check_input(view_cameras, "view_cameras", torch::kInt);
        check_input(camera_offsets, "camera_offsets", torch::kLong);
        check_input(local_directions, "local_directions", torch::kFloat);
        check_input(c2w, "c2w", torch::kFloat);
        check_input(camera_radii, "camera_radii", torch::kFloat);
        check_input(pool_rgb, "pool_rgb", torch::kByte);
        c10::cuda::OptionalCUDAGuard guard;
        if constexpr (Fit) {
            const auto device = local_directions.device();
            const auto views = view_cameras.numel();
            const auto width = config::direction_block_width(direction_degree);
            if (direction_degree < 0 || width > INT_MAX || n_rays < 0 || n_rays > INT_MAX / width)
                throw std::runtime_error("ZipNeRF: invalid direction degree or fit ray count");
            if (view_offsets.device() != device || view_cameras.device() != device || camera_offsets.device() != device
                || c2w.device() != device || camera_radii.device() != device || pool_rgb.device() != device
                || view_cameras.dim() != 1 || !views || views > INT_MAX / 12
                || view_offsets.dim() != 1 || view_offsets.numel() != views + 1
                || c2w.dim() != 3 || c2w.size(0) != views || c2w.size(1) != 3 || c2w.size(2) != 4
                || camera_radii.dim() != 1 || !camera_radii.numel()
                || camera_offsets.dim() != 1 || camera_offsets.numel() != camera_radii.numel() + 1
                || local_directions.dim() != 2 || local_directions.size(1) != 3 || !local_directions.size(0)
                || pool_rgb.dim() != 2 || pool_rgb.size(1) != 3 || !pool_rgb.size(0))
                throw std::runtime_error("ZipNeRF: invalid fit ray pool");
            if (tile_local.defined()) {
                check_input(tile_local, "tile_local", torch::kFloat);
                if (tile_local.device() != device || tile_local.sizes() != local_directions.sizes())
                    throw std::runtime_error("ZipNeRF: tile directions must match local directions");
            }
            guard.set_device(device);
        } else {
            check_n_intervals(n_samples);
        }
        const torch::TensorOptions options = local_directions.options();
        torch::Tensor origins = torch::empty({n_rays, 3}, options);
        torch::Tensor directions = torch::empty({n_rays, 3}, options);
        torch::Tensor radii = torch::empty({n_rays}, options);
        torch::Tensor rgb, tile_directions, sdist, tdist;
        if (include_rgb) rgb = torch::empty_like(origins);
        torch::Tensor encoded_directions = torch::empty({n_rays, config::direction_block_width(direction_degree)}, options.dtype(torch::kHalf));
        if constexpr (Fit) {
            if (tile_local.defined()) tile_directions = torch::empty_like(origins);
        } else {
            sdist = torch::empty({n_rays, n_samples + 1}, options);
            tdist = torch::empty({n_rays, n_samples + 1}, options);
        }
        if (n_rays > 0) {
            generate_rays_kernel<Fit><<<n_blocks(n_rays), block_size, 0, c10::cuda::getCurrentCUDAStream()>>>(
                static_cast<uint64_t>(seed), pool_rgb.size(0), view_offsets.data_ptr<int64_t>(), static_cast<int>(view_cameras.size(0)),
                view_cameras.data_ptr<int>(), camera_offsets.data_ptr<int64_t>(), local_directions.data_ptr<float>(),
                c2w.data_ptr<float>(), camera_radii.data_ptr<float>(), pool_rgb.data_ptr<uint8_t>(),
                origins.data_ptr<float>(), directions.data_ptr<float>(), radii.data_ptr<float>(), include_rgb ? rgb.data_ptr<float>() : nullptr,
                reinterpret_cast<__half*>(encoded_directions.data_ptr<torch::Half>()),
                Fit ? nullptr : sdist.data_ptr<float>(), Fit ? nullptr : tdist.data_ptr<float>(),
                direction_degree, n_samples, Fit ? RayWarp{} : make_ray_warp(ray_warp), n_rays,
                tile_local.defined() ? tile_local.data_ptr<float>() : nullptr,
                tile_directions.defined() ? tile_directions.data_ptr<float>() : nullptr);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        if constexpr (Fit) return {origins, directions, radii, encoded_directions, rgb, tile_directions};
        return {origins, directions, radii, rgb, encoded_directions, sdist, tdist};
    }

    std::vector<torch::Tensor> generate_rays_wrapper(
        const int64_t seed, const int n_rays, const torch::Tensor& view_offsets, const torch::Tensor& view_cameras,
        const torch::Tensor& camera_offsets, const torch::Tensor& local_directions, const torch::Tensor& c2w,
        const torch::Tensor& camera_radii, const torch::Tensor& pool_rgb, const int direction_degree,
        const int n_samples, const std::vector<double>& ray_warp)
    {
        return generate_rays_impl<false>(seed, n_rays, view_offsets, view_cameras, camera_offsets, local_directions,
            c2w, camera_radii, pool_rgb, direction_degree, n_samples, ray_warp, {}, true);
    }

    std::vector<torch::Tensor> generate_fit_rays_wrapper(
        const int64_t seed, const int n_rays, const torch::Tensor& view_offsets, const torch::Tensor& view_cameras,
        const torch::Tensor& camera_offsets, const torch::Tensor& local_directions, const torch::Tensor& c2w,
        const torch::Tensor& camera_radii, const torch::Tensor& pool_rgb, const int direction_degree,
        const torch::Tensor& tile_local, const bool include_rgb)
    {
        return generate_rays_impl<true>(seed, n_rays, view_offsets, view_cameras, camera_offsets, local_directions,
            c2w, camera_radii, pool_rgb, direction_degree, 0, {}, tile_local, include_rgb);
    }

    std::vector<torch::Tensor> view_rays_wrapper(
        const torch::Tensor& pixel_indices,
        const torch::Tensor& local_directions,
        const torch::Tensor& c2w,
        const double radius,
        const int direction_degree,
        const int n_samples,
        const std::vector<double>& ray_warp)
    {
        check_input(pixel_indices, "pixel_indices", torch::kLong);
        check_input(local_directions, "local_directions", torch::kFloat);
        check_input(c2w, "c2w", torch::kFloat);
        if (c2w.numel() != 12) throw std::runtime_error("ZipNeRF: c2w must be a 3x4 matrix");
        check_n_intervals(n_samples);
        const int n_rays = static_cast<int>(pixel_indices.numel());
        const torch::TensorOptions options = local_directions.options();
        torch::Tensor origins = torch::empty({n_rays, 3}, options);
        torch::Tensor directions = torch::empty({n_rays, 3}, options);
        torch::Tensor radii = torch::empty({n_rays}, options);
        torch::Tensor encoded_directions = torch::empty({n_rays, config::direction_block_width(direction_degree)}, options.dtype(torch::kHalf));
        torch::Tensor sdist = torch::empty({n_rays, n_samples + 1}, options);
        torch::Tensor tdist = torch::empty({n_rays, n_samples + 1}, options);
        if (n_rays > 0) {
            view_rays_kernel<<<n_blocks(n_rays), block_size, 0, c10::cuda::getCurrentCUDAStream()>>>(
                pixel_indices.data_ptr<int64_t>(), local_directions.data_ptr<float>(), c2w.data_ptr<float>(), static_cast<float>(radius),
                origins.data_ptr<float>(), directions.data_ptr<float>(), radii.data_ptr<float>(),
                reinterpret_cast<__half*>(encoded_directions.data_ptr<torch::Half>()), sdist.data_ptr<float>(), tdist.data_ptr<float>(),
                direction_degree, n_samples, make_ray_warp(ray_warp), n_rays);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return {origins, directions, radii, encoded_directions, sdist, tdist};
    }

    static std::vector<torch::Tensor> view_rays_impl(
        const torch::Tensor& pixels, const torch::Tensor& local_directions, const torch::Tensor& c2w,
        const double radius, const int degree, const torch::Tensor* source_s, const torch::Tensor* source_t)
    {
        check_input(pixels, "pixels", torch::kLong);
        check_input(local_directions, "local_directions", torch::kFloat);
        check_input(c2w, "c2w", torch::kFloat);
        if (source_s) {
            check_input(*source_s, "source_s", torch::kFloat);
            check_input(*source_t, "source_t", torch::kFloat);
            check_n_intervals(source_s->numel() - 1);
            if (source_s->sizes() != source_t->sizes() || source_s->dim() != 2 || source_s->size(0) != 1
                || source_s->device() != local_directions.device() || source_t->device() != local_directions.device()) {
                throw std::runtime_error("ZipNeRF: invalid initial intervals");
            }
        }
        if (degree < 0 || config::direction_block_width(degree) > INT_MAX || pixels.numel() > INT_MAX / config::direction_block_width(degree))
            throw std::runtime_error("ZipNeRF: invalid direction degree or too many rays");
        const int rays = static_cast<int>(pixels.numel());
        if (c2w.numel() != 12 || local_directions.dim() != 2 || local_directions.size(1) != 3
            || pixels.device() != local_directions.device() || c2w.device() != local_directions.device()) {
            throw std::runtime_error("ZipNeRF: invalid view ray inputs");
        }
        const c10::cuda::CUDAGuard guard(local_directions.device());
        auto origins = torch::empty({rays, 3}, local_directions.options());
        auto directions = torch::empty_like(origins);
        auto radii = torch::empty({rays}, local_directions.options());
        auto encoded = torch::empty({rays, config::direction_block_width(degree)}, local_directions.options().dtype(torch::kHalf));
        const auto stream = c10::cuda::getCurrentCUDAStream();
        if (rays) {
            if (degree == 4) {
                view_rays_cached_kernel<true><<<n_blocks(rays), block_size, 0, stream>>>(pixels.data_ptr<int64_t>(), local_directions.data_ptr<float>(),
                c2w.data_ptr<float>(), static_cast<float>(radius), origins.data_ptr<float>(), directions.data_ptr<float>(), radii.data_ptr<float>(),
                reinterpret_cast<__half*>(encoded.data_ptr<torch::Half>()), degree, rays);
            } else {
                view_rays_cached_kernel<false><<<n_blocks(rays), block_size, 0, stream>>>(pixels.data_ptr<int64_t>(), local_directions.data_ptr<float>(),
                c2w.data_ptr<float>(), static_cast<float>(radius), origins.data_ptr<float>(), directions.data_ptr<float>(), radii.data_ptr<float>(),
                reinterpret_cast<__half*>(encoded.data_ptr<torch::Half>()), degree, rays);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        if (!source_s) return {origins, directions, radii, encoded};

        const int columns = static_cast<int>(source_s->numel());
        auto sdist = torch::empty({rays, columns}, local_directions.options());
        auto tdist = torch::empty_like(sdist);
        if (rays) {
            broadcast_distances_kernel<<<n_blocks(sdist.numel()), block_size, 0, stream>>>(source_s->data_ptr<float>(), source_t->data_ptr<float>(),
                sdist.data_ptr<float>(), tdist.data_ptr<float>(), sdist.numel(), columns);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return {origins, directions, radii, encoded, sdist, tdist};
    }

    std::vector<torch::Tensor> view_rays_geometry_wrapper(
        const torch::Tensor& pixels, const torch::Tensor& local_directions, const torch::Tensor& c2w,
        const double radius, const int degree)
    {
        return view_rays_impl(pixels, local_directions, c2w, radius, degree, nullptr, nullptr);
    }

    std::vector<torch::Tensor> view_rays_cached_wrapper(
        const torch::Tensor& pixels, const torch::Tensor& local_directions, const torch::Tensor& c2w,
        const double radius, const int degree, const torch::Tensor& source_s, const torch::Tensor& source_t)
    {
        return view_rays_impl(pixels, local_directions, c2w, radius, degree, &source_s, &source_t);
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> initialize_rays_wrapper(
        const int64_t seed,
        const torch::Tensor& directions,
        const int direction_degree,
        const int n_samples,
        const std::vector<double>& ray_warp)
    {
        check_input(directions, "directions", torch::kFloat);
        check_n_intervals(n_samples);
        const int n_rays = static_cast<int>(directions.size(0));
        torch::Tensor encoded_directions = torch::empty({n_rays, config::direction_block_width(direction_degree)}, directions.options().dtype(torch::kHalf));
        torch::Tensor sdist = torch::empty({n_rays, n_samples + 1}, directions.options());
        torch::Tensor tdist = torch::empty({n_rays, n_samples + 1}, directions.options());
        if (n_rays == 0) return {encoded_directions, sdist, tdist};
        initialize_rays_kernel<<<n_blocks(n_rays), block_size, 0, c10::cuda::getCurrentCUDAStream()>>>(
            seed, directions.data_ptr<float>(), reinterpret_cast<__half*>(encoded_directions.data_ptr<torch::Half>()), sdist.data_ptr<float>(), tdist.data_ptr<float>(),
            direction_degree, n_samples, make_ray_warp(ray_warp), n_rays);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {encoded_directions, sdist, tdist};
    }

    torch::Tensor sample_uniforms_wrapper(const int64_t seed, const int64_t stream, const int64_t n) {
        torch::Tensor values = torch::empty({n}, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA));
        if (n == 0) return values;
        sample_uniforms_kernel<<<n_blocks(n), block_size, 0, c10::cuda::getCurrentCUDAStream()>>>(
            static_cast<uint64_t>(seed), values.data_ptr<float>(), static_cast<uint64_t>(stream), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return values;
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> composite_and_resample_wrapper(
        const torch::Tensor& raw_density,
        const torch::Tensor& sdist,
        const torch::Tensor& tdist,
        const torch::Tensor& directions,
        const double anneal,
        const int n_samples,
        const int64_t seed,
        const int next_level,
        const std::vector<double>& ray_warp,
        const double power,
        const int refinement)
    {
        check_resampling(power, refinement);
        check_input(raw_density, "raw_density", torch::kFloat);
        check_input(sdist, "sdist", torch::kFloat);
        check_input(tdist, "tdist", torch::kFloat);
        check_input(directions, "directions", torch::kFloat);
        check_n_intervals(n_samples);
        const int n_rays = static_cast<int>(raw_density.size(0));
        const int n_intervals = static_cast<int>(raw_density.size(1));
        check_n_intervals(n_intervals);
        torch::Tensor weights = torch::empty_like(raw_density);
        torch::Tensor sdist_next = torch::empty({n_rays, n_samples + 1}, raw_density.options());
        torch::Tensor tdist_next = torch::empty({n_rays, n_samples + 1}, raw_density.options());
        if (n_rays == 0) return {weights, sdist_next, tdist_next};
        composite_and_resample_kernel<<<n_blocks(n_rays), block_size, 0, c10::cuda::getCurrentCUDAStream()>>>(
            raw_density.data_ptr<float>(), sdist.data_ptr<float>(), tdist.data_ptr<float>(), directions.data_ptr<float>(),
            weights.data_ptr<float>(), sdist_next.data_ptr<float>(), tdist_next.data_ptr<float>(),
            n_intervals, static_cast<float>(anneal * power), refinement, n_samples, seed, next_level, make_ray_warp(ray_warp), n_rays);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {weights, sdist_next, tdist_next};
    }

    std::tuple<torch::Tensor, torch::Tensor> resample_inference_wrapper(
        const torch::Tensor& raw_density, const torch::Tensor& sdist, const torch::Tensor& tdist,
        const torch::Tensor& directions, const int n_samples, const std::vector<double>& ray_warp,
        const double power, const int refinement)
    {
        check_resampling(power, refinement);
        check_input(raw_density, "raw_density", torch::kFloat);
        check_input(sdist, "sdist", torch::kFloat);
        check_input(tdist, "tdist", torch::kFloat);
        check_input(directions, "directions", torch::kFloat);
        check_n_intervals(n_samples);
        if (raw_density.dim() != 2 || sdist.dim() != 2 || directions.dim() != 2)
            throw std::runtime_error("ZipNeRF: invalid inference interval dimensions");
        check_n_intervals(raw_density.size(1));
        if (raw_density.size(0) > INT_MAX / (max_intervals + 1))
            throw std::runtime_error("ZipNeRF: too many rays for inference resampling");
        const int n_rays = static_cast<int>(raw_density.size(0)), n_intervals = static_cast<int>(raw_density.size(1));
        if (sdist.sizes() != tdist.sizes() || sdist.size(0) != n_rays || sdist.size(1) != n_intervals + 1
            || directions.size(0) != n_rays || directions.size(1) != 3 || sdist.device() != raw_density.device()
            || tdist.device() != raw_density.device() || directions.device() != raw_density.device())
            throw std::runtime_error("ZipNeRF: invalid inference interval shape or device");
        const c10::cuda::CUDAGuard guard(raw_density.device());
        torch::Tensor next_s = torch::empty({n_rays, n_samples + 1}, raw_density.options());
        torch::Tensor next_t = torch::empty_like(next_s);
        if (n_rays > 0) {
            const auto stream = c10::cuda::getCurrentCUDAStream();
            const bool adaptive = power != 1.0 || refinement != 0;
            if (n_intervals == 16 && n_samples >= 8 && n_samples <= 16) {
                if (adaptive) {
                    resample_16_kernel<true><<<n_blocks(n_rays), block_size, 0, stream>>>(
                        raw_density.data_ptr<float>(), sdist.data_ptr<float>(), tdist.data_ptr<float>(), directions.data_ptr<float>(),
                        next_s.data_ptr<float>(), next_t.data_ptr<float>(), n_samples, make_ray_warp(ray_warp), n_rays,
                        static_cast<float>(power), refinement);
                } else {
                    resample_16_kernel<false><<<n_blocks(n_rays), block_size, 0, stream>>>(
                        raw_density.data_ptr<float>(), sdist.data_ptr<float>(), tdist.data_ptr<float>(), directions.data_ptr<float>(),
                        next_s.data_ptr<float>(), next_t.data_ptr<float>(), n_samples, make_ray_warp(ray_warp), n_rays, 1.0f, 0);
                }
            } else if (!adaptive && n_intervals == max_intervals && (n_samples == 32 || n_samples == 64)) {
                resample_coalesced_kernel<<<(n_rays + 31) / 32, 32, 0, stream>>>(
                    raw_density.data_ptr<float>(), sdist.data_ptr<float>(), tdist.data_ptr<float>(), directions.data_ptr<float>(),
                    next_s.data_ptr<float>(), next_t.data_ptr<float>(), n_intervals, n_samples, make_ray_warp(ray_warp), n_rays);
            } else {
                resample_inference_kernel<<<n_blocks(n_rays), block_size, 0, stream>>>(
                    raw_density.data_ptr<float>(), sdist.data_ptr<float>(), tdist.data_ptr<float>(), directions.data_ptr<float>(),
                    next_s.data_ptr<float>(), next_t.data_ptr<float>(), n_intervals, n_samples, make_ray_warp(ray_warp), n_rays,
                    static_cast<float>(power), refinement);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return {next_s, next_t};
    }

    std::tuple<torch::Tensor, std::vector<torch::Tensor>, torch::Tensor> train_final_wrapper(
        const torch::Tensor& nerf_outputs,
        const torch::Tensor& sdist,
        const torch::Tensor& tdist,
        const std::vector<torch::Tensor>& proposal_raw_densities,
        const std::vector<torch::Tensor>& proposal_sdists,
        const std::vector<torch::Tensor>& proposal_tdists,
        const std::vector<torch::Tensor>& proposal_weights,
        const torch::Tensor& directions,
        const int64_t seed,
        const torch::Tensor& rgb_target,
        const double charbonnier_padding,
        const std::vector<double>& interlevel_weights,
        const std::vector<double>& interlevel_blurs,
        const double distortion_weight,
        const double distortion_power,
        const double distortion_premult,
        const bool compute_loss_sums)
    {
        check_input(nerf_outputs, "nerf_outputs", torch::kHalf);
        check_input(sdist, "sdist", torch::kFloat);
        check_input(tdist, "tdist", torch::kFloat);
        check_input(directions, "directions", torch::kFloat);
        check_input(rgb_target, "rgb_target", torch::kFloat);
        const int n_rays = static_cast<int>(tdist.size(0));
        const int n_intervals = static_cast<int>(tdist.size(1)) - 1;
        check_n_intervals(n_intervals);
        if (nerf_outputs.numel() != static_cast<int64_t>(n_rays) * n_intervals * n_nerf_outputs) throw std::runtime_error("ZipNeRF: invalid nerf_outputs");
        const size_t n_levels = proposal_raw_densities.size();
        if (n_levels > max_proposal_levels || proposal_sdists.size() != n_levels
            || proposal_tdists.size() != n_levels || proposal_weights.size() != n_levels
            || interlevel_weights.size() != n_levels || interlevel_blurs.size() != n_levels) {
            throw std::runtime_error("ZipNeRF: inconsistent proposal levels");
        }
        ProposalLevels proposals{};
        proposals.n_levels = static_cast<int>(n_levels);
        std::vector<torch::Tensor> proposal_raw_density_grads;
        for (size_t level = 0; level < n_levels; level++) {
            check_input(proposal_raw_densities[level], "proposal_raw_density", torch::kFloat);
            check_input(proposal_sdists[level], "proposal_sdist", torch::kFloat);
            check_input(proposal_tdists[level], "proposal_tdist", torch::kFloat);
            check_input(proposal_weights[level], "proposal_weights", torch::kFloat);
            check_n_intervals(proposal_raw_densities[level].size(1));
            proposal_raw_density_grads.push_back(torch::empty_like(proposal_raw_densities[level]));
            proposals.n_intervals[level] = static_cast<int>(proposal_raw_densities[level].size(1));
            proposals.raw_density[level] = proposal_raw_densities[level].data_ptr<float>();
            proposals.sdist[level] = proposal_sdists[level].data_ptr<float>();
            proposals.tdist[level] = proposal_tdists[level].data_ptr<float>();
            proposals.weights[level] = proposal_weights[level].data_ptr<float>();
            proposals.raw_density_grad[level] = proposal_raw_density_grads[level].data_ptr<float>();
            proposals.interlevel_weight[level] = static_cast<float>(interlevel_weights[level]);
            proposals.interlevel_blur[level] = static_cast<float>(interlevel_blurs[level]);
        }
        torch::Tensor nerf_outputs_grad = torch::empty_like(nerf_outputs);
        torch::Tensor loss_sums = compute_loss_sums ? torch::zeros({4}, tdist.options()) : torch::Tensor();
        if (n_rays == 0) return {nerf_outputs_grad, proposal_raw_density_grads, loss_sums};
        train_final_kernel<<<n_blocks(n_rays), block_size, 0, c10::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __half*>(nerf_outputs.data_ptr<torch::Half>()), sdist.data_ptr<float>(), tdist.data_ptr<float>(),
            proposals, directions.data_ptr<float>(), static_cast<uint64_t>(seed), rgb_target.data_ptr<float>(),
            reinterpret_cast<__half*>(nerf_outputs_grad.data_ptr<torch::Half>()),
            compute_loss_sums ? loss_sums.data_ptr<float>() : nullptr, n_intervals, static_cast<float>(charbonnier_padding), static_cast<float>(distortion_weight),
            static_cast<float>(distortion_power), static_cast<float>(distortion_premult), static_cast<float>(config::nerf_mlp_grad_scale), n_rays);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {nerf_outputs_grad, proposal_raw_density_grads, loss_sums};
    }

    static FinalSamples final_samples(const torch::Tensor& outputs, const torch::Tensor& edges) {
        check_input(outputs, "nerf_outputs", torch::kHalf);
        check_input(edges, "tdist", torch::kFloat);
        if (edges.dim() != 2 || edges.size(0) > INT_MAX || outputs.device() != edges.device())
            throw std::runtime_error("ZipNeRF: invalid final interval dimensions or device");
        check_n_intervals(edges.size(1) - 1);
        if (outputs.numel() != edges.size(0) * (edges.size(1) - 1) * n_nerf_outputs)
            throw std::runtime_error("ZipNeRF: invalid nerf_outputs");
        return {reinterpret_cast<const __half*>(outputs.data_ptr<torch::Half>()), edges.data_ptr<float>()};
    }

    static SplitBatch split_batch(const torch::Tensor& tdist, const pipeline::Refinement& work, pipeline::Recurrence config) {
        check_input(work.selected, "selected", torch::kInt);
        const auto children = final_samples(work.outputs, work.edges);
        if (config.group <= 0 || config.splits != work.edges.size(1) - 1
            || work.edges.size(0) != (tdist.size(0) + config.group - 1) / config.group
            || work.selected.numel() != 2 * work.edges.size(0)
            || work.selected.device() != tdist.device() || work.edges.device() != tdist.device())
            throw std::runtime_error("ZipNeRF: invalid recurrent interval batch");
        check_n_intervals(tdist.size(1) + config.splits - 2);
        return {work.selected.data_ptr<int>(), children, config.group, config.splits};
    }

    template <bool Recurrent>
    static void launch_composite(
        FinalSamples base,
        SplitBatch work,
        const torch::Tensor& tdist,
        const torch::Tensor& directions,
        const torch::Tensor& background,
        const torch::Tensor& pixel_indices,
        torch::Tensor& rgb,
        torch::Tensor& alpha,
        torch::Tensor& depth,
        const bool use_median_depth)
    {
        check_input(directions, "directions", torch::kFloat);
        check_input(background, "background", torch::kFloat);
        check_input(pixel_indices, "pixel_indices", torch::kLong);
        check_input(rgb, "rgb", torch::kFloat);
        if (alpha.numel() > 0) check_input(alpha, "alpha", torch::kFloat);
        if (depth.numel() > 0) check_input(depth, "depth", torch::kFloat);
        const int n_rays = static_cast<int>(tdist.size(0));
        const int n_intervals = static_cast<int>(tdist.size(1)) - 1;
        if (pixel_indices.numel() != n_rays || directions.numel() != 3LL * n_rays || background.numel() < 3
            || directions.device() != tdist.device() || background.device() != tdist.device()
            || pixel_indices.device() != tdist.device() || rgb.device() != tdist.device()
            || (alpha.numel() && alpha.device() != tdist.device()) || (depth.numel() && depth.device() != tdist.device()))
            throw std::runtime_error("ZipNeRF: invalid composite_final inputs");
        if (n_rays == 0) return;
        const c10::cuda::CUDAGuard guard(tdist.device());
        const auto stream = c10::cuda::getCurrentCUDAStream();
        auto launch = [&](auto median) {
            composite_final_kernel<Recurrent, decltype(median)::value><<<n_blocks(n_rays), block_size, 0, stream>>>(
                base, work, directions.data_ptr<float>(), background.data_ptr<float>(), pixel_indices.data_ptr<int64_t>(),
                rgb.data_ptr<float>(), alpha.numel() ? alpha.data_ptr<float>() : nullptr,
                depth.numel() ? depth.data_ptr<float>() : nullptr, n_intervals, n_rays);
        };
        if (depth.numel() && use_median_depth) launch(std::true_type{});
        else launch(std::false_type{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    void composite_final_wrapper(
        const torch::Tensor& nerf_outputs, const torch::Tensor& tdist, const torch::Tensor& directions,
        const torch::Tensor& background, const torch::Tensor& pixel_indices, torch::Tensor& rgb,
        torch::Tensor& alpha, torch::Tensor& depth, const bool use_median_depth)
    {
        launch_composite<false>(final_samples(nerf_outputs, tdist), {}, tdist, directions, background, pixel_indices,
                                rgb, alpha, depth, use_median_depth);
    }

} // namespace zipnerf::sampling

namespace zipnerf::pipeline {

void composite_recurrent(const Predictions& base, const Refinement& work, Recurrence config,
                         const Tensor& directions, const Tensor& background, const Tensor& pixels,
                         Tensor& rgb, Tensor& alpha, Tensor& depth, bool median) {
    const auto samples = sampling::final_samples(base.first, base.second);
    const auto split = sampling::split_batch(base.second, work, config);
    sampling::launch_composite<true>(samples, split, base.second, directions, background, pixels, rgb, alpha, depth, median);
}

Predictions expand_intervals(const Predictions& base, const Refinement& work, Recurrence config) {
    const auto samples = sampling::final_samples(base.first, base.second);
    const auto split = sampling::split_batch(base.second, work, config);
    const c10::cuda::CUDAGuard guard(base.second.device());
    const int64_t rays = base.second.size(0), n = base.second.size(1) - 1;
    const int64_t width = n + config.splits - 1;
    auto outputs = torch::empty({rays * width, sampling::n_nerf_outputs}, base.first.options());
    auto edges = torch::empty({rays, width + 1}, base.second.options());
    if (rays) {
        sampling::expand_intervals_kernel<<<sampling::n_blocks(rays * width), sampling::block_size, 0,
                                             c10::cuda::getCurrentCUDAStream()>>>(
            samples, split, static_cast<int>(n), static_cast<int>(rays),
            reinterpret_cast<__half*>(outputs.data_ptr<torch::Half>()), edges.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {std::move(outputs), std::move(edges)};
}

} // namespace zipnerf::pipeline
