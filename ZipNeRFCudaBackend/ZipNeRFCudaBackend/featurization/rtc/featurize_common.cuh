// helpers of the runtime-compiled featurization kernels, inlined into their source (no includes, only nvrtc built-ins)
//
// tokens defined by the preamble generated in featurizer.cu:
//   JIT_N_LEVELS, JIT_N_FEATURES: grid levels and features per level (each level adds one scale feature)
//   JIT_QUADRATURE: one or two axial nodes, or the original six-point pattern
//   JIT_COARSE_CENTROIDS: number of coarse levels using a single weighted lookup for two axial nodes
//   JIT_MLP_WIDTH: hidden width of the fused density mlp (0 without)
//   JIT_PRECONDITION_SCALING: scale of the grid features (see zipnerf_config.h)
//   JIT_PATTERN_STREAM: random stream of the level's multisampling patterns (see random.cuh, prepended by featurizer.cu)
//   zipnerf::config::level_size/level_entries/level_offset/level_hashed: per-level grid layout

// Standalone RTC generators predating the per-grid choice use the six-point pattern.
#ifndef JIT_QUADRATURE
#define JIT_QUADRATURE 6u
#endif
#ifndef JIT_COARSE_CENTROIDS
#define JIT_COARSE_CENTROIDS 0u
#endif

// Older NVRTC versions may target an earlier virtual architecture even on SM120.
#define ZIPNERF_SM120_PROPOSAL (__CUDA_ARCH__ == 1200 && JIT_N_FEATURES == 1 && JIT_MLP_WIDTH == 64 && (JIT_N_LEVELS == 6 || JIT_N_LEVELS == 8))
#if defined(JIT_TENSOR_PROPOSALS) && ZIPNERF_SM120_PROPOSAL && JIT_QUADRATURE == 2 && JIT_BLOCK_SIZE % 32 == 0
#define ZIPNERF_TC_PROPOSAL 1
#else
#define ZIPNERF_TC_PROPOSAL 0
#endif

namespace zipnerf {

    constexpr uint32_t n_multisamples = JIT_QUADRATURE;
    constexpr uint32_t n_level_features = JIT_N_FEATURES + 1;
    constexpr uint32_t n_output_features = JIT_N_LEVELS * n_level_features;
    constexpr float grid_bbox_size = 4.0f;  // grids cover the contracted space [-2, 2]^3
    constexpr float multisample_scale = 0.5f;
    constexpr uint32_t hash_prime_y = 19349663u;
    constexpr uint32_t hash_prime_z = 83492791u;
    constexpr float tiny = 1.17549435e-38f;
    constexpr float feature_scale = JIT_PRECONDITION_SCALING / n_multisamples;

    // fp16 conversions without cuda_fp16.h
    __device__ inline uint16_t float_to_half(const float value) {
        uint16_t result;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
        return result;
    }

    __device__ inline float half_to_float(const uint16_t value) {
        float result;
        asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(value));
        return result;
    }

    __device__ inline float3 operator+(const float3& a, const float3& b) { return ::make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
    __device__ inline float3 operator*(const float a, const float3& b) { return ::make_float3(a * b.x, a * b.y, a * b.z); }
    __device__ inline float dot(const float3& a, const float3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    __device__ inline float3 cross(const float3& a, const float3& b) { return ::make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }

    __device__ inline float3 normalize(const float3& a) { return rsqrtf(dot(a, a)) * a; }

    __device__ inline float approx_erf(const float x) {
        return copysignf(sqrtf(-expm1f(-(4.0f / 3.14159265358979f) * x * x)), x);
    }

    struct RayInterval {
        float3 origin, direction;
#if JIT_QUADRATURE == 6
        float3 perp_axis1, perp_axis2;
        float radius, t0, ratio, base, root, rotation;
        bool flip;
#else
        float radius, mean, variance;
#endif
    };

    __device__ inline RayInterval setup_interval_for_ray(
        const float3* __restrict__ origins,
        const float3* __restrict__ directions,
        const float* __restrict__ radii,
        const float* __restrict__ tdist,
        const long long pattern_seed,
        const uint32_t sample_idx,
        const uint32_t n_intervals,
        const uint32_t ray_idx)
    {
        RayInterval interval;
        interval.origin = origins[ray_idx];
        interval.direction = directions[ray_idx];
        interval.radius = radii[ray_idx];
#if JIT_QUADRATURE == 6
        // perpendicular basis
        const float3 d = interval.direction;
        float3 cross1 = cross(d, ::make_float3(0.0f, 0.0f, 1.0f));
        constexpr float eps = 1.1920929e-07f;
        if (fabsf(cross1.x) < eps && fabsf(cross1.y) < eps && fabsf(cross1.z) < eps) cross1 = cross(d, ::make_float3(1.0f, 1.0f, 1.0f));
        interval.perp_axis1 = normalize(cross1);
        interval.perp_axis2 = normalize(cross(d, cross1));
#endif
        // conical frustum moments
#if ZIPNERF_TC_PROPOSAL
        // The packet already supplies the ray index. Each preceding ray adds one boundary.
        const float* t = tdist + sample_idx + ray_idx;
#else
        const float* t = tdist + ray_idx * (n_intervals + 1) + sample_idx % n_intervals;
#endif
        const float t0 = t[0], t1 = t[1];
        const float s = 0.5f * (t0 + t1);
        const float h = 0.5f * (t1 - t0);
        const float denominator = h * h + 3.0f * s * s;
        const float ratio = fabsf(denominator) < tiny ? 0.0f : h / denominator;
        const float base = t1 * t1 + 2.0f * s * s;
        const float q = h * h - s * s;
        const float root_sq = fmaxf(q * q + 4.0f * s * s * s * s, 0.0f);
#if JIT_QUADRATURE == 6
        interval.t0 = t0;
        interval.ratio = ratio;
        interval.base = base;
        interval.root = sqrtf(root_sq);
        // random pattern flip and rotation (pattern_seed >= 0), alternating flips with a pi/6 rotation otherwise
        if (pattern_seed >= 0) {
            interval.flip = random::uniform(pattern_seed, JIT_PATTERN_STREAM, 2ull * sample_idx) < 0.5f;
            interval.rotation = 2.0f * 3.14159265358979f * random::uniform(pattern_seed, JIT_PATTERN_STREAM, 2ull * sample_idx + 1);
        }
        else {
            interval.flip = (sample_idx % n_intervals) % 2 == 1;
            interval.rotation = interval.flip ? 3.14159265358979f / 6.0f : 0.0f;
        }
#else
        // The six axial offsets have mean zero and mean square (9/7)*(7/15) = 3/5 in units of ratio*root.
        interval.mean = t0 + ratio * base;
        interval.variance = (3.0f / 5.0f) * ratio * (ratio * root_sq);
#endif
        return interval;
    }

    __device__ inline RayInterval setup_interval(
        const float3* __restrict__ origins,
        const float3* __restrict__ directions,
        const float* __restrict__ radii,
        const float* __restrict__ tdist,
        const long long pattern_seed,
        const uint32_t sample_idx,
        const uint32_t n_intervals)
    {
        return setup_interval_for_ray(origins, directions, radii, tdist, pattern_seed,
            sample_idx, n_intervals, sample_idx / n_intervals);
    }

    // contracted multisample position mapped to [0, 1]^3 and its radius in the same units
    __device__ inline void multisample(const RayInterval& interval, const uint32_t j, float3& x, float& scale) {
#if JIT_QUADRATURE == 6
        // pattern angles (pi / 3) * (0, 2, 4, 3, 5, 1), reversed when flipped
        constexpr float pattern[n_multisamples] = {0.0f, 2.0f, 4.0f, 3.0f, 5.0f, 1.0f};
        const float theta = (3.14159265358979f / 3.0f) * pattern[interval.flip ? n_multisamples - 1 - j : j] + interval.rotation;
        const float cz = interval.t0 + interval.ratio * (interval.base + (3.0f / sqrtf(7.0f)) * (j * 0.4f - 1.0f) * interval.root);
        const float perp_mag = sqrtf(0.5f) * interval.radius * cz;
        float sin_theta, cos_theta;
        sincosf(theta, &sin_theta, &cos_theta);
        const float3 p = interval.origin + (perp_mag * cos_theta) * interval.perp_axis1 + (perp_mag * sin_theta) * interval.perp_axis2 + cz * interval.direction;
#else
        // Match the centroid or both axial moments. Use disk RMS per axis (r*z/2)
        // for level filtering instead of lateral taps, approximating high-frequency interpolation.
        const float cz = n_multisamples == 1 ? interval.mean : interval.mean + (j == 0 ? -1.0f : 1.0f) * sqrtf(interval.variance);
        const float rms_z = n_multisamples == 1 ? sqrtf(interval.mean * interval.mean + interval.variance) : cz;
        const float perp_mag = interval.radius * rms_z;
        const float3 p = interval.origin + cz * interval.direction;
#endif
        // contraction and isotropic scaling of its jacobian
        const float norm_sq = fmaxf(dot(p, p), 1.0f);
        const float norm = sqrtf(norm_sq);
        const float isoscale = expf((2.0f / 3.0f) * logf(2.0f * norm - 1.0f) - logf(norm_sq));
        const float contraction = (2.0f * norm - 1.0f) / norm_sq;
        x = (1.0f / grid_bbox_size) * (contraction * p) + ::make_float3(0.5f, 0.5f, 0.5f);
        scale = multisample_scale * perp_mag * isoscale * (1.0f / grid_bbox_size);
    }

    __device__ __forceinline__ float corner_coefficient(const float* fractions, const uint32_t corner, const float weight = 1.0f) {
        const float wx = corner & 4u ? fractions[0] : 1.0f - fractions[0];
        const float wy = corner & 2u ? fractions[1] : 1.0f - fractions[1];
        const float wz = corner & 1u ? fractions[2] : 1.0f - fractions[2];
        return weight * wx * wy * wz;
    }

    __device__ __forceinline__ uint32_t hashed_index(const uint32_t level, const uint32_t x, const uint32_t y, const uint32_t z) {
        return (x ^ (y * hash_prime_y) ^ (z * hash_prime_z)) % config::level_entries(level);
    }

    // Merge multisamples in the same cell, retaining the original order of lookups and atomics.
    template <uint32_t taps, bool reuse_coefficients, typename Visitor>
    __device__ __forceinline__ void visit_node_corners(const uint32_t level, const float3* x, const float* weighting, Visitor& visitor) {
        const uint32_t size = config::level_size(level);
        int cells[taps][3];
        float fractions[taps][3];
        #pragma unroll
        for (uint32_t j = 0; j < taps; j++) {
            const float p[3] = {x[j].x * size - 0.5f, x[j].y * size - 0.5f, x[j].z * size - 0.5f};
            #pragma unroll
            for (uint32_t d = 0; d < 3; d++) {
                const float floored = floorf(p[d]);
                cells[j][d] = static_cast<int>(floored);
                fractions[j][d] = p[d] - floored;
            }
        }
        // Divergent cell matches can evaluate the same coefficient in several unrolled branches.
        // Hoist only the geometric product, keeping each weighted FMA in its original place.
        float coefficients[taps][8];
        if constexpr (reuse_coefficients && taps > 1) {
            #pragma unroll
            for (uint32_t k = 0; k < taps; k++) {
                #pragma unroll
                for (uint32_t corner = 0; corner < 8; corner++) coefficients[k][corner] = corner_coefficient(fractions[k], corner);
            }
        }
        uint32_t merged = 0;
        #pragma unroll
        for (uint32_t j = 0; j < taps; j++) {
            if (taps > 1 && (merged & (1u << j))) continue;
            float corner_weights[8] = {};
            if constexpr (taps == 1) {
                // Fold the level weight into the two x factors shared by all eight corners.
                #pragma unroll
                for (uint32_t corner = 0; corner < 8; corner++) corner_weights[corner] = corner_coefficient(fractions[0], corner, weighting[0]);
            }
            else {
                #pragma unroll
                for (uint32_t k = j; k < taps; k++) {
                    if (cells[k][0] != cells[j][0] || cells[k][1] != cells[j][1] || cells[k][2] != cells[j][2]) continue;
                    merged |= 1u << k;
                    #pragma unroll
                    for (uint32_t corner = 0; corner < 8; corner++) {
                        const float coefficient = reuse_coefficients ? coefficients[k][corner] : corner_coefficient(fractions[k], corner);
                        corner_weights[corner] += weighting[k] * coefficient;
                    }
                }
            }
#if ZIPNERF_TC_PROPOSAL
            if constexpr (reuse_coefficients && taps == 2) {
                if (config::level_hashed(level)) {
                    visitor.gather_by_parity(level, cells[j], corner_weights);
                    continue;
                }
            }
#endif
            #pragma unroll
            for (uint32_t corner = 0; corner < 8; corner++) {
                const int ix = cells[j][0] + static_cast<int>((corner >> 2) & 1u);
                const int iy = cells[j][1] + static_cast<int>((corner >> 1) & 1u);
                const int iz = cells[j][2] + static_cast<int>(corner & 1u);
                uint32_t index;
                float weight = corner_weights[corner];
                if (config::level_hashed(level)) {
                    index = hashed_index(level, ix, iy, iz);
                }
                else {
                    const int n = static_cast<int>(size);
                    const bool valid = ix >= 0 && ix < n && iy >= 0 && iy < n && iz >= 0 && iz < n;
                    if (!valid) {
                        // A single lookup can skip invalid dense corners outright.
                        if constexpr (taps == 1) continue;
                        weight = 0.0f;
                    }
                    index = valid ? static_cast<uint32_t>(ix + n * (iy + n * iz)) : 0u;
                }
                visitor(config::level_offset(level) + index, weight);
            }
        }
    }

    template <bool reuse_coefficients = false, typename Visitor>
    __device__ __forceinline__ void visit_level_corners(const uint32_t level, const float3* x, const float* weighting, Visitor& visitor) {
#if JIT_COARSE_CENTROIDS > 0
        static_assert(n_multisamples == 2 && JIT_COARSE_CENTROIDS <= JIT_N_LEVELS, "Invalid coarse centroid configuration");
        if (level < JIT_COARSE_CENTROIDS) {
            // Preserve the two-node normalization and scale feature; merge only the table lookup.
            const float total = weighting[0] + weighting[1];
            if (total == 0.0f) return;
            const float t = weighting[0] == weighting[1] ? 0.5f : weighting[1] / total;
            const float3 centroid = (1.0f - t) * x[0] + t * x[1];
            visit_node_corners<1, false>(level, &centroid, &total, visitor);
            return;
        }
#endif
        visit_node_corners<n_multisamples, reuse_coefficients>(level, x, weighting, visitor);
    }

    template <bool scalar_proposal = false>
    struct GatherFeatures {
        const float* table;
        float values[JIT_N_FEATURES];

#if ZIPNERF_TC_PROPOSAL
        __device__ __forceinline__ void gather_by_parity(const uint32_t level, const int* cell, const float* weights) {
            // Adjacent cells load their shared y/z faces in the same instruction,
            // even on opposite sides of a face. X already occupies the low hash bits.
            const uint32_t y = cell[1], z = cell[2];
            float fetched[8], ordered_z[8];
            #pragma unroll
            for (uint32_t c = 0; c < 8; c++) {
                const uint32_t ix = static_cast<uint32_t>(cell[0]) + (c >> 2);
                const uint32_t iy = y + (((c >> 1) ^ y) & 1u);
                const uint32_t iz = z + ((c ^ z) & 1u);
                fetched[c] = table[config::level_offset(level) + hashed_index(level, ix, iy, iz)];
            }
            // Undo both swaps before accumulation to retain the original FMA order.
            #pragma unroll
            for (uint32_t c = 0; c < 8; c++) ordered_z[c] = z & 1u ? fetched[c ^ 1u] : fetched[c];
            #pragma unroll
            for (uint32_t c = 0; c < 8; c++) {
                const float value = y & 1u ? ordered_z[c ^ 2u] : ordered_z[c];
                if (weights[c] != 0.0f) values[0] = fmaf(weights[c], value, values[0]);
            }
        }
#endif

        __device__ __forceinline__ void operator()(const uint32_t row, const float weight) {
            if constexpr (scalar_proposal && n_multisamples > 1) {
                // Even an invalid dense corner has a safe row. Issue its load independently
                // of the weight check, but never accumulate a zero-weight value.
                const float value = table[row];
                values[0] = weight != 0.0f ? fmaf(weight, value, values[0]) : values[0];
                return;
            }
            if (n_multisamples > 1 && weight == 0.0f) return;
            // vector loads for rows of 2 or 4 features (8 / 16 byte aligned)
            if (JIT_N_FEATURES == 4) {
                const float4 value = reinterpret_cast<const float4*>(table)[row];
                values[0] += weight * value.x;
                values[1 % JIT_N_FEATURES] += weight * value.y;
                values[2 % JIT_N_FEATURES] += weight * value.z;
                values[3 % JIT_N_FEATURES] += weight * value.w;
            }
            else if (JIT_N_FEATURES == 2) {
                const float2 value = reinterpret_cast<const float2*>(table)[row];
                values[0] += weight * value.x;
                values[1 % JIT_N_FEATURES] += weight * value.y;
            }
            else {
                #pragma unroll
                for (uint32_t f = 0; f < JIT_N_FEATURES; f++) values[f] += weight * table[row * JIT_N_FEATURES + f];
            }
        }
    };

    struct ScatterGradients {
        const float* gradients;
        float* table;

        __device__ __forceinline__ void operator()(const uint32_t row, const float weight) {
            if (n_multisamples > 1 && weight == 0.0f) return;
            float* grad_row = table + row * JIT_N_FEATURES;
#if __CUDA_ARCH__ >= 900
            // vector atomics for rows of 4 features (16 byte aligned)
            if (JIT_N_FEATURES == 4) {
                asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(grad_row),
                    "f"(weight * gradients[0]), "f"(weight * gradients[1]), "f"(weight * gradients[2]), "f"(weight * gradients[3]) : "memory");
                return;
            }
#endif
            #pragma unroll
            for (uint32_t f = 0; f < JIT_N_FEATURES; f++) {
                if (gradients[f] != 0.0f) atomicAdd(grad_row + f, weight * gradients[f]);
            }
        }
    };

    // downweighting of a level's features by the multisample's radius
    __device__ inline float level_weighting(const uint32_t level, const float scale) {
        return approx_erf(1.0f / (sqrtf(8.0f) * scale * config::level_size(level)));
    }

    // Unsigned ordering gives the maximum of nonnegative scales, while any sign bit
    // (including -0), infinity or NaN forces the normal path below.
    __device__ inline uint32_t max_scale_bits(const float* scale) {
        uint32_t bits = 0;
        #pragma unroll
        for (uint32_t j = 0; j < n_multisamples; j++) bits = max(bits, __float_as_uint(scale[j]));
        return bits;
    }

    __device__ inline float level_weights(const uint32_t level, const float* scale, const uint32_t max_bits, float* weighting) {
#if ZIPNERF_TC_PROPOSAL
        // Below 3/32 cell, 4*x*x/pi > 18 even with FP32 rounding.
        // exp(-18) < 2^-25, so expm1f rounds to -1 and the weight to +1.
        constexpr float saturated_radius = 0.09375f;
#else
        // Below 1/32 cell the exponential itself rounds to zero, even with subnormals.
        constexpr float saturated_radius = 0.03125f;
#endif
        if (max_bits < __float_as_uint(saturated_radius / config::level_size(level))) {
            #pragma unroll
            for (uint32_t j = 0; j < n_multisamples; j++) weighting[j] = 1.0f;
            return static_cast<float>(n_multisamples);
        }
        float scale_feature = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < n_multisamples; j++) {
            weighting[j] = level_weighting(level, scale[j]);
            scale_feature += 2.0f * weighting[j] - 1.0f;
        }
        return scale_feature;
    }

    // downweighted grid features of an interval, averaged over the multisamples and preconditioned
    template <bool scalar_proposal>
    __device__ inline void featurize(const float3* x, const float* scale, const float* __restrict__ table, const float* __restrict__ scale_magnitudes, float* features) {
        const uint32_t max_bits = n_multisamples < 6 || scalar_proposal ? max_scale_bits(scale) : ~0u;
        #pragma unroll
        for (uint32_t level = 0; level < JIT_N_LEVELS; level++) {
            float weighting[n_multisamples];
            const float scale_feature = level_weights(level, scale, max_bits, weighting);
            GatherFeatures<scalar_proposal> gather = {table, {0.0f}};
            visit_level_corners<scalar_proposal>(level, x, weighting, gather);
            #pragma unroll
            for (uint32_t f = 0; f < JIT_N_FEATURES; f++) features[level * n_level_features + f] = feature_scale * gather.values[f];
            features[level * n_level_features + JIT_N_FEATURES] = feature_scale * scale_feature * scale_magnitudes[level];
        }
    }

    // accumulates the grid gradient of an interval's feature gradient (scale features carry no gradient)
    __device__ inline void scatter_feature_gradients(const RayInterval& interval, const float* grad_features, float* __restrict__ grad_table) {
        float3 x[n_multisamples];
        float scale[n_multisamples];
        #pragma unroll
        for (uint32_t j = 0; j < n_multisamples; j++) multisample(interval, j, x[j], scale[j]);
        const uint32_t max_bits = n_multisamples < 6 ? max_scale_bits(scale) : ~0u;
        #pragma unroll
        for (uint32_t level = 0; level < JIT_N_LEVELS; level++) {
            float weighting[n_multisamples];
            level_weights(level, scale, max_bits, weighting);
            ScatterGradients scatter = {grad_features + level * n_level_features, grad_table};
            visit_level_corners(level, x, weighting, scatter);
        }
    }

}
