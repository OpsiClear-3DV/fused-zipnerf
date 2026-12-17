// forward featurization: one thread per interval computes the multisampled grid features and the given outputs
// (raw density of the fused mlp, fp32 features, fp16 features, and the last columns of the NeRF MLP inputs); with
// interleave, a warp processes the same interval of 32 consecutive rays, so the grid lookups of coherent rays mostly
// hit the same cache sectors.

#if ZIPNERF_TC_PROPOSAL
namespace zipnerf {
    __device__ __forceinline__ uint32_t proposal_pair(float lo, float hi) {
        uint32_t pair;
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(pair) : "f"(lo), "f"(hi));
        return pair;
    }

    // Each warp reuses the same eight B fragments. Store the two K halves
    // together for each lane, padding the six-level network's K=12 to 16.
    __device__ __forceinline__ void pack_proposal_weights(const float* w0, uint2 packed[8][32]) {
        for (uint32_t i = threadIdx.x; i < 64 * 4; i += blockDim.x) {
            const uint32_t k = (i % 4) * 2;
            const float* w = w0 + (i / 4) * n_output_features + k;
            packed[i / 32][i % 32] = make_uint2(proposal_pair(w[0], w[1]),
                k + 8 < n_output_features ? proposal_pair(w[8], w[9]) : 0u);
        }
    }

    __device__ __forceinline__ float proposal_density(
        const float* features, uint4 tile[2][32], const uint2 packed[8][32],
        const float* b0, const float* w1, float bias)
    {
        const uint32_t lane = threadIdx.x % 32;
        // One 16-byte row per sample in each K half. ldmatrix regroups
        // the warp's independent samples into two 16x16 A fragments.
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            uint32_t p[4] = {};
            #pragma unroll
            for (uint32_t j = 0; j < 4; j++) {
                const uint32_t k = h * 8 + j * 2;
                if (k < n_output_features) p[j] = proposal_pair(features[k], features[k + 1]);
            }
            tile[h][lane] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        __syncwarp();
        uint32_t a[2][4];
        #pragma unroll
        for (uint32_t m = 0; m < 2; m++) {
            const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&tile[lane / 16][16 * m + lane % 16]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a[m][0]), "=r"(a[m][1]), "=r"(a[m][2]), "=r"(a[m][3]) : "r"(addr) : "memory");
        }

        // Each four-lane group owns four samples. Consume each pair of
        // hidden activations immediately; only four partial densities persist.
        float sum[4] = {};
        #pragma unroll
        for (uint32_t n = 0; n < 8; n++) {
            const uint2 b = packed[n][lane];
            const uint32_t col = n * 8 + (lane % 4) * 2;
            const float b_lo = b0[col], b_hi = b0[col + 1];
            const float w_lo = w1[col], w_hi = w1[col + 1];
            #pragma unroll
            for (uint32_t m = 0; m < 2; m++) {
                float c0 = b_lo, c1 = b_hi, c2 = b_lo, c3 = b_hi;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]), "r"(b.x), "r"(b.y));
                sum[2 * m] += w_lo * fmaxf(c0, 0.0f);
                sum[2 * m] += w_hi * fmaxf(c1, 0.0f);
                sum[2 * m + 1] += w_lo * fmaxf(c2, 0.0f);
                sum[2 * m + 1] += w_hi * fmaxf(c3, 0.0f);
            }
        }

        // Group g computes samples g + 8*r. Reduce its disjoint hidden
        // columns, then transpose (g,r) back to the original lane order.
        #pragma unroll
        for (uint32_t r = 0; r < 4; r++) {
            sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 1);
            sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
        }
        const float lo = lane & 1 ? sum[1] : sum[0];
        const float hi = lane & 1 ? sum[3] : sum[2];
        return bias + __shfl_sync(0xffffffffu, lane & 2 ? hi : lo, (lane % 8) * 4 + lane / 8);
    }
}
#endif

extern "C" __global__
#if ZIPNERF_SM120_PROPOSAL
// Keep four blocks resident despite the additional live trilinear coefficients.
__launch_bounds__(JIT_BLOCK_SIZE, 4)
#endif
void featurize_forward(
    const float3* __restrict__ origins,
    const float3* __restrict__ directions,
    const float* __restrict__ radii,
    const float* __restrict__ tdist,
    const long long pattern_seed,
    const bool interleave,
    const float* __restrict__ table,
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
#if JIT_MLP_WIDTH > 0
#if ZIPNERF_TC_PROPOSAL
    __shared__ uint2 packed[8][32];
    __shared__ uint4 tiles[JIT_BLOCK_SIZE / 32][2][32];
#else
    __shared__ float shared_w0[JIT_MLP_WIDTH * n_output_features];
#endif
    __shared__ float shared_b0[JIT_MLP_WIDTH];
    __shared__ float shared_w1[JIT_MLP_WIDTH];
    const bool with_mlp = raw_density != nullptr;
    if (with_mlp) {
#if ZIPNERF_TC_PROPOSAL
        pack_proposal_weights(w0, packed);
#else
        for (uint32_t i = threadIdx.x; i < JIT_MLP_WIDTH * n_output_features; i += blockDim.x) shared_w0[i] = w0[i];
#endif
        for (uint32_t i = threadIdx.x; i < JIT_MLP_WIDTH; i += blockDim.x) {
            shared_b0[i] = b0[i];
            shared_w1[i] = w1[i];
        }
        __syncthreads();
    }
#endif
#if ZIPNERF_TC_PROPOSAL
    const uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    // Only whole warps may exit. Duplicate the last valid input before
    // interleaving and suppress the extra stores after all warp collectives.
    if ((slot & ~31u) >= n_samples) return;
    const uint32_t thread_sample = min(slot, n_samples - 1u);
    uint32_t sample_idx = thread_sample;
    uint32_t ray_idx = thread_sample / n_intervals;
    if (interleave) {
        // Transpose a packet of 32 rays so each warp visits one interval.
        // Only a short final packet needs another variable divisor.
        constexpr uint32_t rays = 32u;
        const uint32_t base = ray_idx & ~(rays - 1u);
        const uint32_t first = base * n_intervals;
        const uint32_t offset = thread_sample - first;
        const uint32_t remaining = n_samples - first;
        if (remaining / rays >= n_intervals) {
            ray_idx = base + offset % rays;
            sample_idx = ray_idx * n_intervals + offset / rays;
        } else {
            const uint32_t tail = remaining / n_intervals;
            ray_idx = base + offset % tail;
            sample_idx = ray_idx * n_intervals + offset / tail;
        }
    }
    const RayInterval interval = setup_interval_for_ray(origins, directions, radii, tdist, pattern_seed,
        sample_idx, n_intervals, ray_idx);
#else
    const uint32_t thread_sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_sample >= n_samples) return;
    uint32_t sample_idx = thread_sample;
    if (interleave) {
        // Scheduling only: keep every interval's arithmetic and output position unchanged.
        // Coarse/fine proposal groups were verified on the trained six/eight-level grids.
#if __CUDA_ARCH__ == 1200 && JIT_MLP_WIDTH > 0
        constexpr uint32_t interleave_rays = JIT_N_LEVELS <= 6 ? 128u : 64u;
#else
        constexpr uint32_t interleave_rays = 32u;
#endif
        const uint32_t group = thread_sample / (interleave_rays * n_intervals), offset = thread_sample % (interleave_rays * n_intervals);
        const uint32_t group_rays = min(interleave_rays, n_samples / n_intervals - interleave_rays * group);
        sample_idx = (interleave_rays * group + offset % group_rays) * n_intervals + offset / group_rays;
    }

    const RayInterval interval = setup_interval(origins, directions, radii, tdist, pattern_seed, sample_idx, n_intervals);
#endif
    // Form the positions before dispatch so both paths retain the same FP32 contractions.
    float3 x[n_multisamples];
    float scale[n_multisamples];
    #pragma unroll
    for (uint32_t j = 0; j < n_multisamples; j++) multisample(interval, j, x[j], scale[j]);
    float features[n_output_features];
    if (ZIPNERF_SM120_PROPOSAL && (n_multisamples < 6 || pattern_seed < 0)) featurize<true>(x, scale, table, scale_magnitudes, features);
    else featurize<false>(x, scale, table, scale_magnitudes, features);

#if ZIPNERF_TC_PROPOSAL
    const float raw = proposal_density(features, tiles[threadIdx.x / 32], packed, shared_b0, shared_w1, b1[0]);
    if (slot < n_samples) raw_density[sample_idx] = raw;
#else
#if JIT_MLP_WIDTH > 0
    if (with_mlp) {
        float raw = b1[0];
        for (uint32_t j = 0; j < JIT_MLP_WIDTH; j++) {
            float pre = shared_b0[j];
            #pragma unroll
            for (uint32_t i = 0; i < n_output_features; i++) pre += shared_w0[j * n_output_features + i] * features[i];
            raw += shared_w1[j] * fmaxf(pre, 0.0f);
        }
        raw_density[sample_idx] = raw;
    }
#endif
    if (features_float != nullptr) {
        #pragma unroll
        for (uint32_t i = 0; i < n_output_features; i++) features_float[static_cast<uint64_t>(sample_idx) * n_output_features + i] = features[i];
    }
    if (features_half != nullptr) {
        uint16_t* out = features_half + static_cast<uint64_t>(sample_idx) * features_half_width;
        #pragma unroll
        for (uint32_t i = 0; i < n_output_features; i++) out[i] = float_to_half(features[i]);
        for (uint32_t i = n_output_features; i < static_cast<uint32_t>(features_half_width); i++) out[i] = 0;
    }
    if (nerf_inputs != nullptr) {
        // the first columns are the hidden features (written by the first GEMM), the last one is the bias lane
        const uint16_t* encoded = encoded_directions + static_cast<uint64_t>(sample_idx / n_intervals) * encoded_width;
        uint16_t* out = nerf_inputs + static_cast<uint64_t>(sample_idx + 1) * nerf_inputs_width - encoded_width;
        for (int i = 0; i < encoded_width - 1; i++) out[i] = encoded[i];
        out[encoded_width - 1] = 0x3c00;  // fp16 1.0
    }
#endif
}
