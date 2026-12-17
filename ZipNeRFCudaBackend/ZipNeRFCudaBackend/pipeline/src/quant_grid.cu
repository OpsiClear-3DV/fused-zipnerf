#include "quant_grid.h"

#include <ATen/ops/linalg_vector_norm.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <limits>

namespace zipnerf::pipeline {
namespace {

constexpr int threads = 128;

// Keep gradual underflow for small INT8 scales even with --use_fast_math.
__device__ __forceinline__ float divide(float value, float scale) {
    float result;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(value), "f"(scale));
    return result;
}

__global__ void int8_scales(float* maxima, int64_t count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float peak = maxima[i];
    const float scale = divide(peak, 127.0f);
    maxima[i] = __float_as_uint(peak) == 0 ? 1.0f : __uint_as_float(max(1u, __float_as_uint(scale)));
}

__device__ __forceinline__ unsigned int8_code(float value, float scale) {
    const int code = __float2int_rn(divide(value, scale));
    return static_cast<unsigned>(min(127, max(-127, code))) & 0xffu;
}

__global__ void pack_int8(const float4* __restrict__ table, const float4* __restrict__ scale,
                          uint32_t* __restrict__ output, unsigned rows) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const float4 v = table[i], s = *scale;
    output[i] = int8_code(v.x, s.x) | (int8_code(v.y, s.y) << 8) |
                (int8_code(v.z, s.z) << 16) | (int8_code(v.w, s.w) << 24);
}

__device__ __forceinline__ unsigned fp4_pair(float lo, float hi, float scale) {
    const float2 values = make_float2(__fdiv_rn(lo, scale), __fdiv_rn(hi, scale));
    return __nv_cvt_float2_to_fp4x2(values, __NV_E2M1, cudaRoundNearest);
}

__global__ void pack_fp4(const float4* __restrict__ table, uint16_t* __restrict__ output, unsigned rows) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    // Four neighboring lanes share one scale. Keep padding lanes in the reduction only.
    const float4 v = i < rows ? table[i] : float4{};
    // Positive float bits sort as unsigned, including subnormals under --use_fast_math.
    unsigned peak = max(max(__float_as_uint(v.x) & 0x7fffffffu, __float_as_uint(v.y) & 0x7fffffffu),
                        max(__float_as_uint(v.z) & 0x7fffffffu, __float_as_uint(v.w) & 0x7fffffffu));
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 1, 4));
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 2, 4));
    if (i >= rows) return;

    const __half stored = __float2half_rn(peak == 0 ? 1.0f :
        fminf(65504.0f, fmaxf(0x1p-24f, __fdiv_rn(__uint_as_float(peak), 6.0f))));
    if ((i & 3u) == 0) output[int64_t(rows) + i / 4] = __half_as_ushort(stored);
    const float scale = __half2float(stored);
    output[i] = fp4_pair(v.x, v.y, scale) | (fp4_pair(v.z, v.w, scale) << 8);
}

} // namespace

Tensor pack_quant_grid(const Tensor& table, const std::vector<int64_t>& offsets, GridFormat format) {
    TORCH_CHECK(table.defined() && table.is_cuda() && table.is_contiguous() && table.scalar_type() == torch::kFloat &&
                table.dim() == 2 && table.size(1) == 4 && table.size(0) <= std::numeric_limits<unsigned>::max() &&
                reinterpret_cast<uintptr_t>(table.data_ptr()) % alignof(float4) == 0,
                "ZipNeRF: expected an aligned contiguous CUDA float32 grid [rows, 4]");
    TORCH_CHECK(offsets.size() >= 2 && offsets.front() == 0 && offsets.back() == table.numel(),
                "ZipNeRF: grid offsets must span the table in scalar elements");
    const int64_t levels = offsets.size() - 1, rows = table.size(0);
    for (int64_t l = 0; l < levels; ++l) {
        TORCH_CHECK(offsets[l + 1] > offsets[l] && offsets[l + 1] % 4 == 0,
                    "ZipNeRF: grid levels must contain whole, nonempty rows");
    }
    const int64_t bytes = quant_grid_bytes(rows, levels, format);
    const c10::cuda::CUDAGuard guard(table.device());
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const auto* input = reinterpret_cast<const float4*>(table.data_ptr<float>());
    const auto dtype = format == GridFormat::Int8 ? torch::kChar : torch::kByte;
    auto packed = torch::empty({bytes}, table.options().dtype(dtype));
    if (format == GridFormat::Fp4) {
        pack_fp4<<<(rows - 1) / threads + 1, threads, 0, stream>>>(
            input, reinterpret_cast<uint16_t*>(packed.data_ptr()), static_cast<unsigned>(rows));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return packed;
    }

    // Reduce absolute maxima straight into the header without materializing abs(table).
    auto scales = packed.narrow(0, 0, levels * 16).view(torch::kFloat).view({levels, 4});
    const auto source = table.detach();
    for (int64_t l = 0; l < levels; ++l) {
        const auto level = source.narrow(0, offsets[l] / 4, (offsets[l + 1] - offsets[l]) / 4);
        auto maxima = scales.select(0, l);
        at::linalg_vector_norm_out(maxima, level, std::numeric_limits<double>::infinity(), {0});
    }
    int8_scales<<<(levels * 4 - 1) / threads + 1, threads, 0, stream>>>(scales.data_ptr<float>(), levels * 4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto* header = reinterpret_cast<const float4*>(scales.data_ptr<float>());
    auto* output = reinterpret_cast<uint32_t*>(packed.data_ptr()) + levels * 4;
    for (int64_t l = 0; l < levels; ++l) {
        const int64_t start = offsets[l] / 4, count = offsets[l + 1] / 4 - start;
        pack_int8<<<(count - 1) / threads + 1, threads, 0, stream>>>(
            input + start, header + l, output + start, static_cast<unsigned>(count));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return packed;
}

} // namespace zipnerf::pipeline
