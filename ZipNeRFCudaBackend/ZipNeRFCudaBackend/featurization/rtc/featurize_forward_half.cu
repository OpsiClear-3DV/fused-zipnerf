// Final-grid FP16 output path: retain features as packed halves and write aligned 16-byte vectors.

#define ZIPNERF_PARITY_Q2 (__CUDA_ARCH__ == 1200 && JIT_TABLE_HALF && !JIT_TABLE_INT8 && !JIT_TABLE_FP4 \
    && !JIT_PACKED_GRID_MATH && JIT_N_FEATURES == 4 && JIT_QUADRATURE == 2 && !JIT_COARSE_CENTROIDS)

namespace zipnerf {
#if JIT_TABLE_HALF || JIT_TABLE_INT8 || JIT_TABLE_FP4
#define ZIPNERF_SM120_FINAL 0
#if JIT_TABLE_INT8
    using PackedTableValue = uint32_t;
#else
    using PackedTableValue = uint16_t;
#endif

#if JIT_PACKED_GRID_MATH || JIT_TABLE_INT8 || JIT_TABLE_FP4
    static_assert(JIT_N_FEATURES == 4, "Packed math and low-bit grids require four features per row");
#endif

    __device__ __forceinline__ uint32_t pack_half2(const float lo, const float hi) {
        uint32_t pair;
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(pair) : "f"(lo), "f"(hi));
        return pair;
    }

    __device__ __forceinline__ float4 unpack_half4(const uint2 value) {
        return make_float4(half_to_float(static_cast<uint16_t>(value.x)), half_to_float(static_cast<uint16_t>(value.x >> 16)),
                           half_to_float(static_cast<uint16_t>(value.y)), half_to_float(static_cast<uint16_t>(value.y >> 16)));
    }

#if JIT_TABLE_INT8 && JIT_PACKED_GRID_MATH
    __device__ __forceinline__ uint2 int8_to_half4(const uint32_t codes) {
        // 0x64xx is exactly 1024 + xx. Flipping the sign bit adds another 128.
        const uint32_t biased = codes ^ 0x80808080u;
        uint2 value;
        asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(value.x) : "r"(__byte_perm(biased, 0x64u, 0x4140u)), "r"(0x64806480u));
        asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(value.y) : "r"(__byte_perm(biased, 0x64u, 0x4342u)), "r"(0x64806480u));
        return value;
    }
#elif JIT_TABLE_FP4
    __device__ __forceinline__ uint2 fp4_to_half4(const uint16_t codes) {
        uint2 value;
        asm("{ .reg .b8 ab, cd;\n"
            "  mov.b16 {ab, cd}, %2;\n"
            "  cvt.rn.f16x2.e2m1x2 %0, ab;\n"
            "  cvt.rn.f16x2.e2m1x2 %1, cd; }"
            : "=r"(value.x), "=r"(value.y) : "h"(codes));
        return value;
    }
#endif

    struct GatherPackedFeatures {
        const PackedTableValue* table;
#if JIT_PACKED_GRID_MATH
        uint2 values;
#else
        float values[JIT_N_FEATURES];
#endif

        __device__ __forceinline__ void operator()(const uint32_t row, float weight) {
            if (n_multisamples > 1 && weight == 0.0f) return;
#if JIT_TABLE_INT8
            const uint32_t codes = table[4 * JIT_N_LEVELS + row];
#endif
#if JIT_TABLE_INT8 && !JIT_PACKED_GRID_MATH
            #pragma unroll
            for (uint32_t f = 0; f < 4; f++) values[f] += weight * static_cast<signed char>(codes >> (8 * f));
#elif JIT_N_FEATURES == 4
#if JIT_TABLE_INT8
            const uint2 value = int8_to_half4(codes);
#elif JIT_TABLE_FP4
            const uint2 value = fp4_to_half4(table[row]);
            weight *= half_to_float(table[JIT_GRID_ROWS + (row >> 2)]);
#else
            const uint2 value = reinterpret_cast<const uint2*>(table)[row];
#endif
#if JIT_PACKED_GRID_MATH
            const uint32_t w = pack_half2(weight, weight);
            asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(values.x) : "r"(value.x), "r"(w));
            asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(values.y) : "r"(value.y), "r"(w));
#else
            const float4 v = unpack_half4(value);
            values[0] += weight * v.x;
            values[1] += weight * v.y;
            values[2] += weight * v.z;
            values[3] += weight * v.w;
#endif
#elif JIT_N_FEATURES == 2
            const uint32_t value = reinterpret_cast<const uint32_t*>(table)[row];
            values[0] += weight * half_to_float(static_cast<uint16_t>(value));
            values[1] += weight * half_to_float(static_cast<uint16_t>(value >> 16));
#else
            #pragma unroll
            for (uint32_t f = 0; f < JIT_N_FEATURES; f++) values[f] += weight * half_to_float(table[row * JIT_N_FEATURES + f]);
#endif
        }
    };
#else
#define ZIPNERF_SM120_FINAL (__CUDA_ARCH__ == 1200 && JIT_N_LEVELS == 10 && JIT_N_FEATURES == 4)
    using PackedTableValue = float;
    using GatherPackedFeatures = GatherFeatures<>;
#endif

#if ZIPNERF_PARITY_Q2
    // Each axis exchanges four disjoint pairs. Keep the indices constant after
    // unrolling so the eight packed rows stay in registers.
    template <uint32_t bit>
    __device__ __forceinline__ void restore_axis(uint2* rows, const bool flip) {
        #pragma unroll
        for (uint32_t c = 0; c < 8; c++) {
            if (c & bit) continue;
            const uint2 a = rows[c], b = rows[c + bit];
            rows[c] = flip ? b : a;
            rows[c + bit] = flip ? a : b;
        }
    }

    __device__ __forceinline__ void gather_parity_q2(
        const uint32_t level, const float3* x, const float* weighting, GatherPackedFeatures& gather)
    {
        const uint32_t size = config::level_size(level);
        const uint2* table = reinterpret_cast<const uint2*>(gather.table) + config::level_offset(level);
        uint32_t cells[2][3];
        float fractions[2][3];
        #pragma unroll
        for (uint32_t j = 0; j < 2; j++) {
            const float p[3] = {x[j].x * size - 0.5f, x[j].y * size - 0.5f, x[j].z * size - 0.5f};
            #pragma unroll
            for (uint32_t d = 0; d < 3; d++) {
                const float base = floorf(p[d]);
                // Cell -1 wraps to zero at its upper vertex, matching the signed stencil.
                cells[j][d] = static_cast<uint32_t>(static_cast<int>(base));
                fractions[j][d] = p[d] - base;
            }
        }

        const bool same = cells[0][0] == cells[1][0] && cells[0][1] == cells[1][1] && cells[0][2] == cells[1][2];
        #pragma unroll
        for (uint32_t j = 0; j < 2; j++) {
            if (j == 1 && same) continue;
            const uint32_t bx = cells[j][0], by = cells[j][1], bz = cells[j][2];
            // Load by absolute vertex parity so neighboring lanes request their
            // shared vertices in the same instruction, even across cell boundaries.
            const bool flip_x = bx & 1u, flip_y = by & 1u, flip_z = bz & 1u;
            uint2 rows[8];
            #pragma unroll
            for (uint32_t c = 0; c < 8; c++) {
                const uint32_t ix = bx + ((c >> 2) ^ flip_x);
                const uint32_t iy = by + (((c >> 1) & 1u) ^ flip_y);
                const uint32_t iz = bz + ((c & 1u) ^ flip_z);
                uint32_t index;
                if (config::level_hashed(level)) {
                    index = (ix ^ (iy * hash_prime_y) ^ (iz * hash_prime_z)) % config::level_entries(level);
                }
                else {
                    index = ix < size && iy < size && iz < size ? ix + size * (iy + size * iz) : 0u;
                }
                rows[c] = table[index];
            }
            restore_axis<4>(rows, flip_x);
            restore_axis<2>(rows, flip_y);
            restore_axis<1>(rows, flip_z);

            // Merge taps and accumulate in stencil order. Even a safe dense
            // fallback row may contain NaNs, so skip every zero-weight update.
            #pragma unroll
            for (uint32_t c = 0; c < 8; c++) {
                float weight = weighting[j] * corner_coefficient(fractions[j], c);
                if (j == 0 && same) weight = fmaf(weighting[1], corner_coefficient(fractions[1], c), weight);
                if (!config::level_hashed(level)) {
                    const bool valid = bx + (c >> 2) < size && by + ((c >> 1) & 1u) < size && bz + (c & 1u) < size;
                    if (!valid) weight = 0.0f;
                }
                const float4 v = unpack_half4(rows[c]);
                const bool active = weight != 0.0f;
                gather.values[0] = active ? fmaf(weight, v.x, gather.values[0]) : gather.values[0];
                gather.values[1] = active ? fmaf(weight, v.y, gather.values[1]) : gather.values[1];
                gather.values[2] = active ? fmaf(weight, v.z, gather.values[2]) : gather.values[2];
                gather.values[3] = active ? fmaf(weight, v.w, gather.values[3]) : gather.values[3];
            }
        }
    }
#endif

    __device__ inline void featurize_packed(
        const RayInterval& interval, const PackedTableValue* __restrict__ table,
        const float* __restrict__ scale_magnitudes, uint32_t* features, const bool deterministic)
    {
        float3 x[n_multisamples];
        float scale[n_multisamples];
        #pragma unroll
        for (uint32_t j = 0; j < n_multisamples; j++) multisample(interval, j, x[j], scale[j]);
        const uint32_t max_bits = n_multisamples < 6 || (ZIPNERF_SM120_FINAL && deterministic) ? max_scale_bits(scale) : ~0u;
        #pragma unroll
        for (uint32_t level = 0; level < JIT_N_LEVELS; level++) {
            float weighting[n_multisamples];
            const float scale_feature = level_weights(level, scale, max_bits, weighting);
            GatherPackedFeatures gather = {table, {}};
#if ZIPNERF_PARITY_Q2
            gather_parity_q2(level, x, weighting, gather);
#else
            visit_level_corners(level, x, weighting, gather);
#endif
#if JIT_PACKED_GRID_MATH || JIT_TABLE_INT8
#if JIT_TABLE_INT8
            // Each channel's FP32 scale is shared by all corners of this level.
            const float4 scales = reinterpret_cast<const float4*>(table)[level];
#if JIT_PACKED_GRID_MATH
            const float4 sum = unpack_half4(gather.values);
#else
            const float4 sum = make_float4(gather.values[0], gather.values[1], gather.values[2], gather.values[3]);
#endif
            const uint32_t ab = pack_half2(feature_scale * sum.x * scales.x, feature_scale * sum.y * scales.y);
            const uint32_t cd = pack_half2(feature_scale * sum.z * scales.z, feature_scale * sum.w * scales.w);
#else
            const uint32_t norm = pack_half2(feature_scale, feature_scale);
            uint32_t ab, cd;
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(ab) : "r"(gather.values.x), "r"(norm));
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(cd) : "r"(gather.values.y), "r"(norm));
#endif
            const uint32_t s = float_to_half(feature_scale * scale_feature * scale_magnitudes[level]);
            // Five halves per level: odd levels share their first word with the preceding scale.
            const uint32_t i = level * n_level_features / 2;
            if (level % 2 == 0) {
                features[i] = ab;
                features[i + 1] = cd;
                features[i + 2] = s;
            }
            else {
                features[i] |= ab << 16;
                features[i + 1] = (ab >> 16) | (cd << 16);
                features[i + 2] = (cd >> 16) | (s << 16);
            }
#else
            #pragma unroll
            for (uint32_t f = 0; f < n_level_features; f++) {
                const uint32_t i = level * n_level_features + f;
                const float value = f < JIT_N_FEATURES ? feature_scale * gather.values[f % JIT_N_FEATURES]
                    : feature_scale * scale_feature * scale_magnitudes[level];
                const uint32_t half = float_to_half(value);
                if (i % 2 == 0) features[i / 2] = half;
                else features[i / 2] |= half << 16;
            }
#endif
        }
    }
}

extern "C" __global__
#if ZIPNERF_SM120_FINAL
__launch_bounds__(JIT_BLOCK_SIZE, 4)
#endif
void featurize_forward_half(
    const float3* __restrict__ origins,
    const float3* __restrict__ directions,
    const float* __restrict__ radii,
    const float* __restrict__ tdist,
    const long long pattern_seed,
    const bool interleave,
    const zipnerf::PackedTableValue* __restrict__ table,
    const float* __restrict__ scale_magnitudes,
    const float* __restrict__ w0,
    const float* __restrict__ b0,
    const float* __restrict__ w1,
    const float* __restrict__ b1,
    float* __restrict__ raw_density,
    float* __restrict__ features_float,
    uint16_t* __restrict__ features_half,
    const int features_half_width,
    const uint16_t* __restrict__ encoded_directions,
    uint16_t* __restrict__ nerf_inputs,
    const int nerf_inputs_width,
    const int encoded_width,
    const uint32_t n_samples,
    const uint32_t n_intervals)
{
    using namespace zipnerf;
    const uint32_t thread_sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_sample >= n_samples) return;
    uint32_t sample_idx = thread_sample;
    if (interleave) {
        const uint32_t group = thread_sample / (32u * n_intervals), offset = thread_sample % (32u * n_intervals);
        const uint32_t group_rays = min(32u, n_samples / n_intervals - 32u * group);
        sample_idx = (32u * group + offset % group_rays) * n_intervals + offset / group_rays;
    }
    const RayInterval interval = setup_interval(origins, directions, radii, tdist, pattern_seed, sample_idx, n_intervals);
    constexpr uint32_t n_packed = (n_output_features + 1) / 2;
    constexpr uint32_t n_vectors = (n_output_features + 7) / 8;
    uint32_t features[n_packed];
    featurize_packed(interval, table, scale_magnitudes, features, pattern_seed < 0);
    uint4* out = reinterpret_cast<uint4*>(features_half + static_cast<uint64_t>(sample_idx) * features_half_width);
    #pragma unroll
    for (uint32_t i = 0; i < n_vectors; i++) {
        out[i] = make_uint4(
            4 * i < n_packed ? features[4 * i] : 0u,
            4 * i + 1 < n_packed ? features[4 * i + 1] : 0u,
            4 * i + 2 < n_packed ? features[4 * i + 2] : 0u,
            4 * i + 3 < n_packed ? features[4 * i + 3] : 0u);
    }
    for (uint32_t i = n_vectors; i < static_cast<uint32_t>(features_half_width / 8); i++) out[i] = make_uint4(0, 0, 0, 0);
    if (nerf_inputs != nullptr) {
        const uint4* encoded = reinterpret_cast<const uint4*>(encoded_directions + static_cast<uint64_t>(sample_idx / n_intervals) * encoded_width);
        uint16_t* inputs = nerf_inputs + static_cast<uint64_t>(sample_idx + 1) * nerf_inputs_width - encoded_width;
        uint4* encoded_out = reinterpret_cast<uint4*>(inputs);
        for (int i = 0; i < encoded_width / 8; i++) encoded_out[i] = encoded[i];
        inputs[encoded_width - 1] = 0x3c00;
    }
}
