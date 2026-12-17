#include "nerf_mlp.h"
#include "zipnerf_config.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <cuda_fp16.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>

namespace zipnerf::mlp {

    constexpr int64_t workspace_bytes = 32 * 1024 * 1024;

    static void check_cublas(const cublasStatus_t status, const char* call) {
        if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("ZipNeRF: ") + call + " failed with status " + std::to_string(static_cast<int>(status)));
    }

    // a column-major operand: data with rows x cols and leading dimension ld (row-major tensors are their transposes)
    struct Operand {
        const void* data;
        int64_t rows, cols, ld;
        cudaDataType_t type;
    };

    struct Epilogue {
        cublasLtEpilogue_t type = CUBLASLT_EPILOGUE_DEFAULT;
        const void* bias = nullptr;  // fp16 bias, or fp16 bias gradient output for bgrad epilogues (cuBLASLt requires the output type)
        void* aux = nullptr;  // relu bitmask
        int64_t aux_ld = 0;
    };

    // D = op(A) op(B) + beta * D with an epilogue (fp32 compute and scale type)
    static void matmul(const Operand& a, const bool transpose_a, const Operand& b, const bool transpose_b, void* d, const int64_t ldd, const cudaDataType_t d_type, const float beta, const Epilogue& epilogue = {}) {
        const int64_t m = transpose_a ? a.cols : a.rows;
        const int64_t k = transpose_a ? a.rows : a.cols;
        const int64_t n = transpose_b ? b.rows : b.cols;
        if ((transpose_b ? b.cols : b.rows) != k) throw std::runtime_error("ZipNeRF: matmul shape mismatch");
        if (m == 0 || n == 0) return;
        cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
        cublasLtMatmulDesc_t description;
        check_cublas(cublasLtMatmulDescCreate(&description, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate");
        const cublasOperation_t op_a = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N, op_b = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(description, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
        cublasLtMatmulDescSetAttribute(description, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
        if (epilogue.type != CUBLASLT_EPILOGUE_DEFAULT) {
            check_cublas(cublasLtMatmulDescSetAttribute(description, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue.type, sizeof(epilogue.type)), "set epilogue");
            if (epilogue.bias != nullptr) {
                check_cublas(cublasLtMatmulDescSetAttribute(description, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &epilogue.bias, sizeof(epilogue.bias)), "set bias");
            }
            if (epilogue.aux != nullptr) {
                check_cublas(cublasLtMatmulDescSetAttribute(description, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &epilogue.aux, sizeof(epilogue.aux)), "set aux");
                check_cublas(cublasLtMatmulDescSetAttribute(description, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &epilogue.aux_ld, sizeof(epilogue.aux_ld)), "set aux ld");
            }
        }
        cublasLtMatrixLayout_t layout_a, layout_b, layout_d;
        cublasLtMatrixLayoutCreate(&layout_a, a.type, a.rows, a.cols, a.ld);
        cublasLtMatrixLayoutCreate(&layout_b, b.type, b.rows, b.cols, b.ld);
        cublasLtMatrixLayoutCreate(&layout_d, d_type, m, n, ldd);
        // the fastest of the heuristic candidates is chosen by timing them once per problem (not for accumulating GEMMs,
        // whose output the timing runs would change) and cached
        static std::unordered_map<std::string, cublasLtMatmulAlgo_t> algorithms;
        const std::string key = std::to_string(m) + "," + std::to_string(n) + "," + std::to_string(k) + "," + std::to_string(a.ld) + "," + std::to_string(b.ld) + ","
            + std::to_string(ldd) + "," + std::to_string(transpose_a) + std::to_string(transpose_b) + "," + std::to_string(epilogue.type) + "," + std::to_string(d_type) + ","
            + std::to_string(beta != 0.0f) + "," + std::to_string(epilogue.aux_ld);
        const torch::Tensor workspace = torch::empty({workspace_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
        const float alpha = 1.0f;
        const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
        auto entry = algorithms.find(key);
        if (entry == algorithms.end()) {
            cublasLtMatmulPreference_t preference;
            cublasLtMatmulPreferenceCreate(&preference);
            const uint64_t max_workspace = workspace_bytes;
            cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace, sizeof(max_workspace));
            constexpr int max_candidates = 8;
            cublasLtMatmulHeuristicResult_t results[max_candidates];
            int n_results = 0;
            const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(handle, description, layout_a, layout_b, layout_d, layout_d, preference, beta != 0.0f ? 1 : max_candidates, results, &n_results);
            cublasLtMatmulPreferenceDestroy(preference);
            if (status != CUBLAS_STATUS_SUCCESS || n_results == 0) throw std::runtime_error("ZipNeRF: no cublasLt algorithm for " + key);
            int best = 0;
            if (n_results > 1) {
                cudaEvent_t start, stop;
                cudaEventCreate(&start);
                cudaEventCreate(&stop);
                float best_time = INFINITY;
                for (int i = 0; i < n_results; i++) {
                    if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(start, stream);
                    for (int repeat = 0; repeat < 3; repeat++) {
                        cublasLtMatmul(handle, description, &alpha, a.data, layout_a, b.data, layout_b, &beta, d, layout_d, d, layout_d,
                            &results[i].algo, workspace.data_ptr(), workspace_bytes, stream);
                    }
                    cudaEventRecord(stop, stream);
                    cudaEventSynchronize(stop);
                    float time;
                    cudaEventElapsedTime(&time, start, stop);
                    if (time < best_time) {
                        best_time = time;
                        best = i;
                    }
                }
                cudaEventDestroy(start);
                cudaEventDestroy(stop);
            }
            if (algorithms.size() > 4096) algorithms.clear();
            entry = algorithms.emplace(key, results[best].algo).first;
        }
        check_cublas(cublasLtMatmul(handle, description, &alpha, a.data, layout_a, b.data, layout_b, &beta, d, layout_d, d, layout_d,
            &entry->second, workspace.data_ptr(), workspace_bytes, stream), "cublasLtMatmul");
        cublasLtMatrixLayoutDestroy(layout_a);
        cublasLtMatrixLayoutDestroy(layout_b);
        cublasLtMatrixLayoutDestroy(layout_d);
        cublasLtMatmulDescDestroy(description);
    }

    constexpr int block_size = 256;
    constexpr int n_outputs = 8;  // raw density, rgb logits, zero padding
    constexpr int64_t segment_alignment = 128;  // elements, so that all GEMM operands start at 256-byte boundaries

    static int64_t round_up(const int64_t value, const int64_t multiple) { return (value + multiple - 1) / multiple * multiple; }

    // output and input sizes of the packed weights (biases have a single input)
    __host__ __device__ inline int64_t weight_rows(const int weight, const Layout& layout) {
        switch (weight) {
            case w_density: case b_density: return layout.density_width;
            case w_combined: case b_1: case w_1: case w_2: case b_2: return layout.view_width;
            case w_skip: case w_rgb: return n_outputs;
            default: return 0;
        }
    }

    __host__ __device__ inline int64_t weight_cols(const int weight, const Layout& layout) {
        switch (weight) {
            case w_density: return layout.n_features;
            case w_combined: case w_skip: return layout.n_inputs;
            case w_1: case w_2: case w_rgb: return layout.view_width;
            default: return 1;
        }
    }

    // segment of a flat index in an offset table (segments are visited in order by consecutive threads)
    __device__ inline int find_segment(const int64_t* offsets, const int n_segments, const int64_t idx) {
        int segment = 0;
        while (segment < n_segments - 1 && idx >= offsets[segment + 1]) segment++;
        return segment;
    }

    // a column of the bottleneck folded into a row of weights over the bottleneck outputs (the bias column folds the
    // bottleneck bias)
    __device__ inline float fold_bottleneck(
        const float* __restrict__ row, const float* __restrict__ bottleneck, const float* __restrict__ bottleneck_bias, const int64_t column,
        const Layout& layout)
    {
        const bool bias = column == layout.n_inputs - 1;
        float sum = 0.0f;
        for (int64_t k = 0; k < layout.bottleneck_width; k++) sum += row[k] * (bias ? bottleneck_bias[k] : bottleneck[k * layout.density_width + column]);
        return sum;
    }

    // gradient of a bottleneck input weight (or of the bias for the bias column) from the gradients of the folded
    // weights of the first view layer and the rgb skip rows (rows 1-3 of w_skip)
    __device__ inline float unfold_bottleneck(
        const float* __restrict__ view_0, const float* __restrict__ rgb, const float* __restrict__ grad_combined, const float* __restrict__ grad_skip,
        const int64_t k, const int64_t column, const Layout& layout)
    {
        float sum = 0.0f;
        for (int64_t o = 0; o < layout.view_width; o++) sum += view_0[o * layout.n_view_inputs + k] * grad_combined[o * layout.n_inputs + column];
        for (int r = 0; r < 3; r++) sum += rgb[r * layout.n_rgb_inputs + layout.view_width + k] * grad_skip[(r + 1) * layout.n_inputs + column];
        return sum;
    }

    // gradient of a weight over the bottleneck outputs from the gradient row of its folded weights
    __device__ inline float unfold_row(
        const float* __restrict__ grad_row, const float* __restrict__ bottleneck, const float* __restrict__ bottleneck_bias, const int64_t k,
        const Layout& layout)
    {
        float sum = grad_row[layout.n_inputs - 1] * bottleneck_bias[k];
        for (int64_t j = 0; j < layout.density_width; j++) sum += grad_row[j] * bottleneck[k * layout.density_width + j];
        return sum;
    }

    __global__ void pack_kernel(const float* __restrict__ params, const Layout layout, __half* __restrict__ packed) {
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= layout.weights[n_weights]) return;
        const int weight = find_segment(layout.weights, n_weights, idx);
        const int64_t element = idx - layout.weights[weight], cols = weight_cols(weight, layout);
        // alignment padding between the segments
        if (element >= weight_rows(weight, layout) * cols) {
            packed[idx] = __float2half(0.0f);
            return;
        }
        const int64_t row = element / cols, column = element % cols;
        const float* bottleneck = params + layout.params[bottleneck_weight];
        const float* bottleneck_b = params + layout.params[bottleneck_bias];
        const bool bias = column == layout.n_inputs - 1;
        const bool direction = column >= layout.density_width && column < layout.density_width + layout.n_direction_features;
        const int64_t direction_column = layout.bottleneck_width + column - layout.density_width;
        float value = 0.0f;
        switch (weight) {
            case w_density: value = params[layout.params[density_0_weight] + element]; break;
            case b_density: value = params[layout.params[density_0_bias] + element]; break;
            case w_combined: {
                const float* view_0 = params + layout.params[view_0_weight] + row * layout.n_view_inputs;
                if (column < layout.density_width || bias) value = fold_bottleneck(view_0, bottleneck, bottleneck_b, column, layout);
                if (bias) value += params[layout.params[view_0_bias] + row];
                if (direction) value = view_0[direction_column];
                break;
            }
            case w_skip: {
                if (row == 0) {
                    if (column < layout.density_width) value = params[layout.params[density_1_weight] + column];
                    if (bias) value = params[layout.params[density_1_bias]];
                }
                else if (row < 4) {
                    const float* rgb = params + layout.params[rgb_weight] + (row - 1) * layout.n_rgb_inputs + layout.view_width;
                    if (column < layout.density_width || bias) value = fold_bottleneck(rgb, bottleneck, bottleneck_b, column, layout);
                    if (bias) value += params[layout.params[rgb_bias] + row - 1];
                    if (direction) value = rgb[direction_column];
                }
                break;
            }
            case w_1: value = params[layout.params[view_1_weight] + element]; break;
            case b_1: value = params[layout.params[view_1_bias] + element]; break;
            case w_2: value = params[layout.params[view_2_weight] + element]; break;
            case b_2: value = params[layout.params[view_2_bias] + element]; break;
            case w_rgb: if (row >= 1 && row < 4) value = params[layout.params[rgb_weight] + (row - 1) * layout.n_rgb_inputs + column]; break;
            default: __trap();
        }
        packed[idx] = __float2half(value);
    }

    __global__ void unpack_kernel(
        const float* __restrict__ params,
        const float* __restrict__ weight_grads,
        const __half* __restrict__ bias_grads,
        const Layout layout,
        float* __restrict__ grad_params)
    {
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= layout.params[n_parameters]) return;
        const int parameter = find_segment(layout.params, n_parameters, idx);
        const int64_t element = idx - layout.params[parameter];
        const int64_t bias_column = layout.n_inputs - 1;
        const float* bottleneck = params + layout.params[bottleneck_weight];
        const float* bottleneck_b = params + layout.params[bottleneck_bias];
        const float* view_0 = params + layout.params[view_0_weight];
        const float* rgb = params + layout.params[rgb_weight];
        const float* grad_combined = weight_grads + layout.weights[w_combined];
        const float* grad_skip = weight_grads + layout.weights[w_skip];
        float grad = 0.0f;
        switch (parameter) {
            case density_0_weight: grad = weight_grads[layout.weights[w_density] + element]; break;
            case density_0_bias: grad = __half2float(bias_grads[layout.bias_grads[b_density] + element]); break;
            case density_1_weight: grad = grad_skip[element]; break;
            case density_1_bias: grad = grad_skip[bias_column]; break;
            case bottleneck_weight: grad = unfold_bottleneck(view_0, rgb, grad_combined, grad_skip, element / layout.density_width, element % layout.density_width, layout); break;
            case bottleneck_bias: grad = unfold_bottleneck(view_0, rgb, grad_combined, grad_skip, element, bias_column, layout); break;
            case view_0_weight: {
                const int64_t row = element / layout.n_view_inputs, column = element % layout.n_view_inputs;
                if (column < layout.bottleneck_width) grad = unfold_row(grad_combined + row * layout.n_inputs, bottleneck, bottleneck_b, column, layout);
                else if (column < layout.bottleneck_width + layout.n_direction_features) grad = grad_combined[row * layout.n_inputs + layout.density_width + column - layout.bottleneck_width];
                break;
            }
            case view_0_bias: grad = grad_combined[element * layout.n_inputs + bias_column]; break;
            case view_1_weight: grad = weight_grads[layout.weights[w_1] + element]; break;
            case view_1_bias: grad = __half2float(bias_grads[layout.bias_grads[b_1] + element]); break;
            case view_2_weight: grad = weight_grads[layout.weights[w_2] + element]; break;
            case view_2_bias: grad = __half2float(bias_grads[layout.bias_grads[b_2] + element]); break;
            case rgb_weight: {
                const int64_t row = element / layout.n_rgb_inputs, column = element % layout.n_rgb_inputs;
                const float* grad_skip_row = grad_skip + (row + 1) * layout.n_inputs;
                if (column < layout.view_width) grad = weight_grads[layout.weights[w_rgb] + (row + 1) * layout.view_width + column];
                else if (column < layout.view_width + layout.bottleneck_width) grad = unfold_row(grad_skip_row, bottleneck, bottleneck_b, column - layout.view_width, layout);
                else if (column < layout.view_width + layout.bottleneck_width + layout.n_direction_features) grad = grad_skip_row[layout.density_width + column - layout.view_width - layout.bottleneck_width];
                break;
            }
            case rgb_bias: grad = grad_skip[(element + 1) * layout.n_inputs + bias_column]; break;
            default: __trap();
        }
        grad_params[idx] += grad;
    }
    static void check_input(const torch::Tensor& tensor, const char* name, const torch::ScalarType dtype) {
        if (!tensor.is_cuda() || !tensor.is_contiguous() || tensor.scalar_type() != dtype) {
            throw std::runtime_error(std::string("ZipNeRF: ") + name + " must be a contiguous cuda tensor of the expected type");
        }
    }

    // a row-major (rows x cols, row stride) tensor seen as its column-major transpose
    static Operand operand(const torch::Tensor& tensor) {
        if (tensor.dim() != 2 || tensor.stride(1) != 1) throw std::runtime_error("ZipNeRF: matmul operands must be row-major 2D tensors");
        return {tensor.data_ptr(), tensor.size(1), tensor.size(0), tensor.stride(0), tensor.scalar_type() == torch::kHalf ? CUDA_R_16F : CUDA_R_32F};
    }

    // relu bitmask for rows x n (column-major), leading dimension rounded up to 128 bits
    static torch::Tensor relu_mask(const int64_t rows, const int64_t n) {
        return torch::empty({n, (rows + 127) / 128 * 16}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    }

    static int64_t mask_ld(const int64_t rows) { return (rows + 127) / 128 * 128; }

    static unsigned int n_blocks(const int64_t n) { return static_cast<unsigned int>((n + block_size - 1) / block_size); }

    constexpr int fused_view_width = 256;
    constexpr int fused_view_stride = fused_view_width + 8;
    constexpr int fused_view_samples = 64;
    constexpr int fused_view_threads = 256;
    constexpr int fused_shared_bytes = fused_view_samples * fused_view_stride * sizeof(__half);

    // PTX defines the lane-to-matrix layout, so layer outputs can be activated and stored as packed halves directly.
    // https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float
    // The 64- and 48-row kernels share the density layer, sized to their respective shared-memory tiles.
    template <int fused_view_samples>
    struct DirectTile {
        template <int Inputs, int Outputs = 256>
        static __device__ __forceinline__ void dense(
            const __half* input, const __half* weights, const __half* bias, __half* hidden)
        {
#if __CUDA_ARCH__ >= 800
            const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
            const int row = lane / 4, k_lane = (lane % 4) * 2;
            constexpr int nt = Outputs == 64 ? 2 : 4;
            float c[fused_view_samples / 16][nt][4] = {};
            if (warp < Outputs / (nt * 8)) {
                #pragma unroll
                for (int k = 0; k < Inputs; k += 16) {
                    uint32_t b[nt][2];
                    #pragma unroll
                    for (int n = 0; n < nt; n++) {
                        const __half* wp = weights + (warp * nt * 8 + n * 8 + row) * Inputs + k + k_lane;
                        b[n][0] = k + k_lane < Inputs ? *reinterpret_cast<const uint32_t*>(wp) : 0;
                        b[n][1] = k + k_lane + 8 < Inputs ? *reinterpret_cast<const uint32_t*>(wp + 8) : 0;
                    }
                    #pragma unroll
                    for (int m = 0; m < fused_view_samples / 16; m++) {
                        const __half* ap = input + (m * 16 + row) * fused_view_stride + k + k_lane;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(ap);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(ap + 8 * fused_view_stride);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(ap + 8);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(ap + 8 * fused_view_stride + 8);
                        #pragma unroll
                        for (int n = 0; n < nt; n++) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(c[m][n][0]), "+f"(c[m][n][1]), "+f"(c[m][n][2]), "+f"(c[m][n][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[n][0]), "r"(b[n][1]));
                        }
                    }
                }
            }
            __syncthreads();
            if (warp < Outputs / (nt * 8)) {
                #pragma unroll
                for (int n = 0; n < nt; n++) {
                    const int col = warp * nt * 8 + n * 8 + k_lane;
                    const float bias0 = bias != nullptr ? __half2float(bias[col]) : 0.0f;
                    const float bias1 = bias != nullptr ? __half2float(bias[col + 1]) : 0.0f;
                    #pragma unroll
                    for (int m = 0; m < fused_view_samples / 16; m++) {
                        #pragma unroll
                        for (int r = 0; r < 2; r++) {
                            *reinterpret_cast<__half2*>(hidden + (m * 16 + row + r * 8) * fused_view_stride + col) = __floats2half2_rn(
                                fmaxf(c[m][n][r * 2] + bias0, 0.0f),
                                fmaxf(c[m][n][r * 2 + 1] + bias1, 0.0f));
                        }
                    }
                }
            }
            __syncthreads();
#endif
        }
    };

    // The extracted experimental kernels specialize both the layer shape and its arguments.
    template <auto... Shape, typename... Args>
    __device__ __forceinline__ void direct_dense_layer(Args... args) {
        DirectTile<fused_view_samples>::dense<Shape...>(args...);
    }

    template <int Inputs, bool AddRgb>
    __device__ __forceinline__ void direct_projection(
        const __half* input, const __half* weights, __half* outputs)
    {
#if __CUDA_ARCH__ >= 800
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        if (warp >= fused_view_samples / 16) return;
        const int row = lane / 4, col = (lane % 4) * 2;
        float c[4] = {};
        #pragma unroll
        for (int k = 0; k < Inputs; k += 16) {
            const __half* ap = input + (warp * 16 + row) * fused_view_stride + k + col;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(ap);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(ap + 8 * fused_view_stride);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(ap + 8);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(ap + 8 * fused_view_stride + 8);
            const __half* wp = weights + row * Inputs + k + col;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(wp);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(wp + 8);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        if constexpr (AddRgb) { if (col >= 4) return; }
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            __half2* out = reinterpret_cast<__half2*>(outputs + (warp * 16 + row + r * 8) * n_outputs + col);
            float value0 = c[r * 2], value1 = c[r * 2 + 1];
            if constexpr (AddRgb) {
                const float2 skip = __half22float2(*out);
                value0 = col == 0 ? skip.x : value0 + skip.x;
                value1 += skip.y;
            }
            *out = __floats2half2_rn(value0, value1);
        }
#endif
    }

    template <bool Full, bool RayInputs = false>
    __global__ void __launch_bounds__(fused_view_threads, 2) complete_mlp_kernel(
        const __half* __restrict__ features, const __half* __restrict__ inputs,
        const __half* __restrict__ packed, const Layout layout, __half* __restrict__ outputs,
        const uint32_t n_intervals)
    {
#if __CUDA_ARCH__ >= 800
        extern __shared__ __align__(32) __half hidden[];
        const int64_t first = static_cast<int64_t>(blockIdx.x) * fused_view_samples;
        if constexpr (Full) {
            for (int i = threadIdx.x; i < fused_view_samples * 8; i += fused_view_threads) {
                reinterpret_cast<uint4*>(hidden + (i / 8) * fused_view_stride)[i % 8] = i % 8 < 7
                    ? reinterpret_cast<const uint4*>(features + (first + i / 8) * 56)[i % 8] : make_uint4(0, 0, 0, 0);
            }
            for (int i = threadIdx.x; i < fused_view_samples * 4; i += fused_view_threads) {
                const int64_t sample = first + i / 4;
                const __half* encoded = RayInputs ? inputs + (sample / n_intervals) * 32 : inputs + sample * 96 + 64;
                uint4 value = reinterpret_cast<const uint4*>(encoded)[i % 4];
                // The featurizer normally supplies this bias lane; encoded directions need not contain it.
                if constexpr (RayInputs) { if (i % 4 == 3) value.w = (value.w & 0xffffu) | 0x3c000000u; }
                reinterpret_cast<uint4*>(hidden + (i / 4) * fused_view_stride + 64)[i % 4] = value;
            }
        } else {
            for (int i = threadIdx.x; i < fused_view_samples * 12; i += fused_view_threads) {
                reinterpret_cast<uint4*>(hidden + (i / 12) * fused_view_stride)[i % 12] =
                    reinterpret_cast<const uint4*>(inputs + first * 96)[i];
            }
        }
        __syncthreads();
        if constexpr (Full) {
            direct_dense_layer<56, 64>(hidden, packed + layout.weights[w_density], packed + layout.weights[b_density], hidden);
            direct_projection<96, false>(hidden, packed + layout.weights[w_skip], outputs + first * n_outputs);
            __syncthreads();
        }
        direct_dense_layer<96>(hidden, packed + layout.weights[w_combined], nullptr, hidden);
        direct_dense_layer<256>(hidden, packed + layout.weights[w_1], packed + layout.weights[b_1], hidden);
        direct_dense_layer<256>(hidden, packed + layout.weights[w_2], packed + layout.weights[b_2], hidden);
        direct_projection<256, true>(hidden, packed + layout.weights[w_rgb], outputs + first * n_outputs);
#endif
    }

    std::vector<std::tuple<std::string, std::vector<int64_t>, int64_t>> nerf_mlp_parameters(
        const int64_t n_features, const int64_t density_width, const int64_t bottleneck_width, const int64_t view_width, const int64_t direction_degree)
    {
        // input columns are zero-padded to multiples of 8; the padding columns come last and never receive gradients
        const int64_t n_direction_features = 3 + 6 * direction_degree;
        const int64_t n_view_inputs = bottleneck_width + config::direction_block_width(direction_degree);
        return {
            {"density_0.weight", {density_width, round_up(n_features, 8)}, n_features}, {"density_0.bias", {density_width}, 0},
            {"density_1.weight", {1, density_width}, density_width}, {"density_1.bias", {1}, 0},
            {"bottleneck.weight", {bottleneck_width, density_width}, density_width}, {"bottleneck.bias", {bottleneck_width}, 0},
            {"view_0.weight", {view_width, n_view_inputs}, bottleneck_width + n_direction_features}, {"view_0.bias", {view_width}, 0},
            {"view_1.weight", {view_width, view_width}, view_width}, {"view_1.bias", {view_width}, 0},
            {"view_2.weight", {view_width, view_width}, view_width}, {"view_2.bias", {view_width}, 0},
            {"rgb.weight", {3, view_width + n_view_inputs}, view_width + bottleneck_width + n_direction_features}, {"rgb.bias", {3}, 0},
        };
    }

    // The 128-wide head keeps activations and two K32 weight slabs in shared memory.
    // Larger batches amortize the weight copies across twice as many samples.
    constexpr int staged_view_width = 128;
    constexpr int staged_large_samples = 128;
    constexpr int staged_weight_tile = 32;
    template <int Samples>
    constexpr int staged_shared_bytes = (Samples + 2 * staged_weight_tile) * staged_view_width * sizeof(__half);

#if __CUDA_ARCH__ >= 800
    // XOR 16-byte chunks across rows to avoid ldmatrix bank conflicts without padding.
    __device__ __forceinline__ int activation_offset(const int sample, const int column) {
        return sample * staged_view_width + (column ^ ((sample & 7) * 8));
    }

    __device__ __forceinline__ int weight_offset(const int output, const int chunk) {
        return output * staged_weight_tile + (chunk ^ ((output >> 1) & 3)) * 8;
    }

    template <int Inputs, int Outputs>
    __device__ __forceinline__ void load_weight_slab(__half* staged, const __half* weights, const int base) {
        constexpr int chunks = staged_weight_tile / 8;
        for (int i = threadIdx.x; i < Outputs * chunks; i += fused_view_threads) {
            const int output = i / chunks, chunk = i % chunks, column = base + chunk * 8;
            // Zero-fill the last eight lanes of the 56-wide density layer.
            const int valid = column < Inputs ? 16 : 0;
            const __half* source = column < Inputs ? weights + output * Inputs + column : weights;
            const uint32_t destination = static_cast<uint32_t>(__cvta_generic_to_shared(staged + weight_offset(output, chunk)));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(destination), "l"(source), "r"(valid) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    __device__ __forceinline__ void load_matrix_x4(const __half* ap, uint32_t (&a)[4]) {
        const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(ap));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(address));
    }

    __device__ __forceinline__ void load_activation(const __half* input, const int first, const int k, uint32_t (&a)[4]) {
        const int lane = threadIdx.x % 32;
        load_matrix_x4(input + activation_offset(first + lane % 16, k + (lane / 16) * 8), a);
    }

    __device__ __forceinline__ void mma_k16(float (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }

    template <int Inputs, int Outputs, int Samples>
    __device__ __forceinline__ void staged_dense_layer(__half* hidden, const __half* weights, const __half* bias) {
        __half* staged = hidden + Samples * staged_view_width;
        load_weight_slab<Inputs, Outputs>(staged, weights, 0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int row = lane / 4, k_lane = (lane % 4) * 2;
        constexpr int nt = 2;
        float c[Samples / 16][nt][4] = {};
        #pragma unroll
        for (int base = 0; base < Inputs; base += staged_weight_tile) {
            const int slot = (base / staged_weight_tile) % 2;
            if (base + staged_weight_tile < Inputs) {
                load_weight_slab<Inputs, Outputs>(staged + (1 - slot) * Outputs * staged_weight_tile, weights, base + staged_weight_tile);
            }
            if (warp < Outputs / (nt * 8)) {
                #pragma unroll
                for (int offset = 0; offset < staged_weight_tile; offset += 16) {
                    uint32_t b[nt][2];
                    #pragma unroll
                    for (int n = 0; n < nt; n++) {
                        const int output = warp * nt * 8 + n * 8 + lane % 8;
                        const int chunk = offset / 8 + (lane / 8) % 2;
                        const __half* wp = staged + slot * Outputs * staged_weight_tile + weight_offset(output, chunk);
                        const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(wp));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                            : "=r"(b[n][0]), "=r"(b[n][1]) : "r"(address));
                    }
                    #pragma unroll
                    for (int m = 0; m < Samples / 16; m++) {
                        uint32_t a[4];
                        load_activation(hidden, m * 16, base + offset, a);
                        #pragma unroll
                        for (int n = 0; n < nt; n++) {
                            mma_k16(c[m][n], a, b[n][0], b[n][1]);
                        }
                    }
                }
            }
            // All warps must finish reading this slab before it can be reused.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        if (warp < Outputs / (nt * 8)) {
            #pragma unroll
            for (int n = 0; n < nt; n++) {
                const int col = warp * nt * 8 + n * 8 + k_lane;
                const float bias0 = bias != nullptr ? __half2float(bias[col]) : 0.0f;
                const float bias1 = bias != nullptr ? __half2float(bias[col + 1]) : 0.0f;
                #pragma unroll
                for (int m = 0; m < Samples / 16; m++) {
                    #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        *reinterpret_cast<__half2*>(hidden + activation_offset(m * 16 + row + r * 8, col)) = __floats2half2_rn(
                            fmaxf(c[m][n][r * 2] + bias0, 0.0f),
                            fmaxf(c[m][n][r * 2 + 1] + bias1, 0.0f));
                    }
                }
            }
        }
        __syncthreads();
    }

    template <int Inputs, bool AddRgb, int Samples>
    __device__ __forceinline__ void staged_projection(const __half* hidden, const __half* weights, __half* outputs) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        if (warp >= Samples / 16) return;
        const int row = lane / 4, col = (lane % 4) * 2;
        float c[4] = {};
        #pragma unroll
        for (int k = 0; k < Inputs; k += 16) {
            uint32_t a[4];
            load_activation(hidden, warp * 16, k, a);
            const __half* wp = weights + row * Inputs + k + col;
            mma_k16(c, a, *reinterpret_cast<const uint32_t*>(wp), *reinterpret_cast<const uint32_t*>(wp + 8));
        }
        if constexpr (AddRgb) { if (col >= 4) return; }
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            __half2* out = reinterpret_cast<__half2*>(outputs + (warp * 16 + row + r * 8) * n_outputs + col);
            float value0 = c[r * 2], value1 = c[r * 2 + 1];
            if constexpr (AddRgb) {
                const float2 skip = __half22float2(*out);
                value0 = col == 0 ? skip.x : value0 + skip.x;
                value1 += skip.y;
            }
            *out = __floats2half2_rn(value0, value1);
        }
    }
#endif

    template <int Samples>
    __global__ void __launch_bounds__(fused_view_threads, 2) complete_mlp_rays_kernel(
        const __half* __restrict__ features, const __half* __restrict__ encoded,
        const __half* __restrict__ packed, const Layout layout, __half* __restrict__ outputs,
        const uint32_t n_intervals)
    {
#if __CUDA_ARCH__ >= 800
        extern __shared__ __align__(32) __half hidden[];
        const int64_t first = static_cast<int64_t>(blockIdx.x) * Samples;
        for (int i = threadIdx.x; i < Samples * 8; i += fused_view_threads) {
            *reinterpret_cast<uint4*>(hidden + activation_offset(i / 8, (i % 8) * 8)) = i % 8 < 7
                ? reinterpret_cast<const uint4*>(features + (first + i / 8) * 56)[i % 8] : make_uint4(0, 0, 0, 0);
        }
        for (int i = threadIdx.x; i < Samples * 4; i += fused_view_threads) {
            const int64_t ray = (first + i / 4) / n_intervals;
            uint4 value = reinterpret_cast<const uint4*>(encoded + ray * 32)[i % 4];
            // Per-ray encodings need not supply the exact FP16 1.0 bias lane.
            if (i % 4 == 3) value.w = (value.w & 0xffffu) | 0x3c000000u;
            *reinterpret_cast<uint4*>(hidden + activation_offset(i / 4, 64 + (i % 4) * 8)) = value;
        }
        __syncthreads();
        staged_dense_layer<56, 64, Samples>(hidden, packed + layout.weights[w_density], packed + layout.weights[b_density]);
        staged_projection<96, false, Samples>(hidden, packed + layout.weights[w_skip], outputs + first * n_outputs);
        __syncthreads();
        staged_dense_layer<96, staged_view_width, Samples>(hidden, packed + layout.weights[w_combined], nullptr);
        staged_dense_layer<staged_view_width, staged_view_width, Samples>(hidden, packed + layout.weights[w_1], packed + layout.weights[b_1]);
        staged_dense_layer<staged_view_width, staged_view_width, Samples>(hidden, packed + layout.weights[w_2], packed + layout.weights[b_2]);
        staged_projection<staged_view_width, true, Samples>(hidden, packed + layout.weights[w_rgb], outputs + first * n_outputs);
#endif
    }

    // The 64-wide head fits a complete 16-sample tile in each warp's registers. One
    // persistent CTA per SM shares the weights; each warp prefetches its own next tile.
    constexpr int compact_view_width = 64;
    constexpr int compact_threads = 512;
    constexpr int compact_samples = compact_threads / 32 * 16;

    struct CompactInputs {
        __half features[16 * 64], directions[16 * 32];
    };

    struct alignas(16) CompactStorage {
        __half density[64 * 64], combined[64 * 96], skip[8 * 96], view1[64 * 64], view2[64 * 64], rgb[8 * 64];
        __half density_bias[64], bias1[64], bias2[64];
        CompactInputs tiles[compact_threads / 32];
    };

#if __CUDA_ARCH__ >= 800
    // A row advances by zero (64 columns) or four (32/96 columns) 16-byte
    // banks modulo eight. XOR the remaining row bits into the chunk index.
    template <int Columns>
    __device__ __forceinline__ int compact_offset(const int row, const int chunk) {
        const int mask = Columns == 64 ? row & 7 : (row >> 1) & 3;
        return row * Columns + (chunk ^ mask) * 8;
    }

    __device__ __forceinline__ void compact_copy(__half* dst, const __half* src, const int bytes = 16) {
        const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(address), "l"(src), "r"(bytes) : "memory");
    }

    template <int Inputs, int Rows, int Threads = compact_threads>
    __device__ __forceinline__ void compact_stage(__half* dst, const __half* src) {
        constexpr int columns = Inputs == 56 ? 64 : Inputs;
        constexpr int chunks = columns / 8;
        #pragma unroll
        for (int i = threadIdx.x % Threads; i < Rows * chunks; i += Threads) {
            const int row = i / chunks, chunk = i % chunks;
            const bool valid = chunk < Inputs / 8;
            compact_copy(dst + compact_offset<columns>(row, chunk),
                valid ? src + row * Inputs + chunk * 8 : src, valid ? 16 : 0);
        }
    }

    template <bool GroupedDirections>
    __device__ __forceinline__ void compact_prefetch(
        CompactInputs& tile, const __half* features, const __half* encoded, const int64_t first,
        const uint32_t intervals, const uint32_t reciprocal)
    {
        compact_stage<56, 16, 32>(tile.features, features + first * 56);
        const int lane = threadIdx.x % 32;
        if constexpr (GroupedDirections) {
            // Each aligned group of eight samples shares a ray. If intervals
            // is a multiple of 16 the whole warp shares one direction row.
            if (lane < (intervals % 16 == 0 ? 4 : 8)) {
                const uint32_t sample = static_cast<uint32_t>(first) + (lane / 4) * 8;
                const int64_t ray = __umulhi(sample, reciprocal);
                compact_copy(tile.directions + lane * 8, encoded + ray * 32 + (lane % 4) * 8);
            }
        } else {
            #pragma unroll
            for (int i = lane; i < 16 * 4; i += 32) {
                const int row = i / 4, chunk = i % 4;
                const int64_t ray = reciprocal ? __umulhi(static_cast<uint32_t>(first) + row, reciprocal)
                                               : (first + row) / intervals;
                compact_copy(tile.directions + compact_offset<32>(row, chunk), encoded + ray * 32 + chunk * 8);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    template <int Columns>
    __device__ __forceinline__ void compact_load(const __half* tile, uint32_t (*a)[4]) {
        const int lane = threadIdx.x % 32;
        #pragma unroll
        for (int k = 0; k < Columns; k += 16) {
            load_matrix_x4(tile + compact_offset<Columns>(lane % 16, k / 8 + lane / 16), a[k / 16]);
        }
    }

    template <int Inputs>
    __device__ __forceinline__ void compact_dense(uint32_t (&a)[6][4], const __half* weights, const __half* bias) {
        const int lane = threadIdx.x % 32;
        float c[8][4] = {};
        #pragma unroll
        for (int k = 0; k < Inputs; k += 16) {
            #pragma unroll
            for (int n = 0; n < 8; n += 2) {
                const int row = n * 8 + lane % 8 + (lane / 16) * 8;
                uint32_t b[4];
                load_matrix_x4(weights + compact_offset<Inputs>(row, k / 8 + (lane / 8) % 2), b);
                mma_k16(c[n], a[k / 16], b[0], b[1]);
                mma_k16(c[n + 1], a[k / 16], b[2], b[3]);
            }
        }
        // Two N8 accumulators round directly into one K16 operand for the
        // next layer. The density pass leaves the direction fragments intact.
        #pragma unroll
        for (int n = 0; n < 8; n++) {
            const int col = n * 8 + (lane % 4) * 2;
            const float2 b = bias ? __half22float2(*reinterpret_cast<const __half2*>(bias + col)) : make_float2(0, 0);
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                // PTX packs the first source into the high half.
                asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;"
                    : "=r"(a[n / 2][(n % 2) * 2 + r])
                    : "f"(c[n][2 * r + 1] + b.y), "f"(c[n][2 * r] + b.x));
            }
        }
    }

    template <int Inputs>
    __device__ __forceinline__ void compact_project(const uint32_t (&a)[6][4], const __half* weights, float (&c)[4]) {
        const int lane = threadIdx.x % 32;
        #pragma unroll
        for (int k = 0; k < Inputs; k += 16) {
            const __half* wp = weights + compact_offset<Inputs>(lane % 8, k / 8 + (lane / 8) % 2);
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                : "=r"(b0), "=r"(b1) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(wp))));
            mma_k16(c, a[k / 16], b0, b1);
        }
    }
#endif

    template <bool GroupedDirections>
    __global__ void __launch_bounds__(compact_threads, 1) compact_mlp_rays_kernel(
        const __half* __restrict__ features, const __half* __restrict__ encoded, const __half* __restrict__ packed,
        const Layout layout, __half* __restrict__ outputs, const uint32_t intervals, const int64_t count,
        const uint32_t reciprocal)
    {
#if __CUDA_ARCH__ >= 800
        extern __shared__ CompactStorage storage[];
        CompactStorage& w = storage[0];
        compact_stage<56, 64>(w.density, packed + layout.weights[w_density]);
        compact_stage<96, 64>(w.combined, packed + layout.weights[w_combined]);
        compact_stage<96, 8>(w.skip, packed + layout.weights[w_skip]);
        compact_stage<64, 64>(w.view1, packed + layout.weights[w_1]);
        compact_stage<64, 64>(w.view2, packed + layout.weights[w_2]);
        compact_stage<64, 8>(w.rgb, packed + layout.weights[w_rgb]);
        compact_stage<64, 1>(w.density_bias, packed + layout.weights[b_density]);
        compact_stage<64, 1>(w.bias1, packed + layout.weights[b_1]);
        compact_stage<64, 1>(w.bias2, packed + layout.weights[b_2]);
        asm volatile("cp.async.commit_group;" ::: "memory");

        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        CompactInputs& tile = w.tiles[warp];
        int64_t first = static_cast<int64_t>(blockIdx.x) * compact_samples + warp * 16;
        const int64_t step = gridDim.x * compact_samples;
        if (first < count) compact_prefetch<GroupedDirections>(tile, features, encoded, first, intervals, reciprocal);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        // Eligible batches end on whole warps. No CTA barrier after the first load.
        #pragma unroll 1
        for (; first < count; first += step) {
            uint32_t a[6][4];
            compact_load<64>(tile.features, a);
            if constexpr (GroupedDirections) {
                // ldmatrix.x4 takes eight row addresses per quadrant. Repeat
                // one address in each octet; bit 3 selects M8, bit 4 selects K8.
                const int row = (lane & intervals & 8) / 8;
                const __half* direction = tile.directions + row * 32 + (lane / 16) * 8;
                load_matrix_x4(direction, a[4]);
                load_matrix_x4(direction + 16, a[5]);
            } else {
                compact_load<32>(tile.directions, a + 4);
            }
            if (first + step < count) {
                __syncwarp();
                compact_prefetch<GroupedDirections>(tile, features, encoded, first + step, intervals, reciprocal);
            }
            if (lane % 4 == 3) {
                a[5][2] = (a[5][2] & 0xffffu) | 0x3c000000u;
                a[5][3] = (a[5][3] & 0xffffu) | 0x3c000000u;
            }
            compact_dense<64>(a, w.density, w.density_bias);
            float s[4] = {};
            compact_project<96>(a, w.skip, s);
            const __half2 skip[2] = {__floats2half2_rn(s[0], s[1]), __floats2half2_rn(s[2], s[3])};
            compact_dense<96>(a, w.combined, nullptr);
            compact_dense<64>(a, w.view1, w.bias1);
            compact_dense<64>(a, w.view2, w.bias2);
            float rgb[4] = {};
            compact_project<64>(a, w.rgb, rgb);
            const int col = (lane % 4) * 2;
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                __half2 result = skip[r];
                if (col < 4) {
                    const float2 v = __half22float2(skip[r]);
                    result = __floats2half2_rn(col == 0 ? v.x : v.x + rgb[2 * r], v.y + rgb[2 * r + 1]);
                }
                *reinterpret_cast<__half2*>(outputs + (first + lane / 4 + r * 8) * n_outputs + col) = result;
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
        }
#endif
    }

    // Three 16-row tiles keep the 256-wide head small enough for three resident CTAs on SM120.
    constexpr int vector_view_samples = 48;
    constexpr int vector_shared_bytes = vector_view_samples * fused_view_stride * sizeof(__half);
    constexpr int view_1_offset = 96 * fused_view_width;
    constexpr int view_2_offset = view_1_offset + fused_view_width * fused_view_width;
    constexpr int view_weight_count = view_2_offset + fused_view_width * fused_view_width;

    // One uint4 per lane holds two adjacent N8 fragments. Consecutive warps pack the two
    // pairs for a 32-output, K16 tile. The three matrices have no gaps or bias segments.
    __global__ void pack_view_weights_kernel(
        const __half* __restrict__ combined, const __half* __restrict__ w1, const __half* __restrict__ w2,
        uint4* __restrict__ view_weights)
    {
        static_assert(view_weight_count % (8 * block_size) == 0);
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        const bool first = index < view_1_offset / 8, last = index >= view_2_offset / 8;
        const __half* weights = first ? combined : (last ? w2 : w1);
        const int inputs = first ? 96 : fused_view_width;
        const int tile = (index - (first ? 0 : (last ? view_2_offset / 8 : view_1_offset / 8))) / 64;
        const int lane = index % 32;
        const int row = tile / (inputs / 16) * 32 + (index / 32 % 2) * 16 + lane / 4;
        const int k = tile % (inputs / 16) * 16 + (lane % 4) * 2;
        const auto* x = reinterpret_cast<const uint32_t*>(weights + row * inputs + k);
        view_weights[index] = make_uint4(x[0], x[4], x[4 * inputs], x[4 * inputs + 4]);
    }

#if __CUDA_ARCH__ == 1200
    template <int Inputs>
    __device__ __forceinline__ void vector_dense_layer(__half* hidden, const uint4* weights, const __half* bias) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        float c[vector_view_samples / 16][4][4] = {};
        #pragma unroll
        for (int k = 0; k < Inputs; k += 16) {
            const uint4* groups = weights + (warp * (Inputs / 16) + k / 16) * 64 + lane;
            const uint4 b[2] = {groups[0], groups[32]};
            #pragma unroll
            for (int m = 0; m < vector_view_samples / 16; m++) {
                uint32_t a[4];
                load_matrix_x4(hidden + (m * 16 + lane % 16) * fused_view_stride + k + (lane / 16) * 8, a);
                #pragma unroll
                for (int p = 0; p < 2; p++) {
                    mma_k16(c[m][2 * p], a, b[p].x, b[p].y);
                    mma_k16(c[m][2 * p + 1], a, b[p].z, b[p].w);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < 4; n += 2) {
            #pragma unroll
            for (int m = 0; m < vector_view_samples / 16; m++) {
                uint32_t q[4];
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int col = warp * 32 + (n + j) * 8 + (lane % 4) * 2;
                    const float bias0 = bias != nullptr ? __half2float(bias[col]) : 0.0f;
                    const float bias1 = bias != nullptr ? __half2float(bias[col + 1]) : 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const __half2 pair = __floats2half2_rn(
                            fmaxf(c[m][n + j][2 * r] + bias0, 0.0f),
                            fmaxf(c[m][n + j][2 * r + 1] + bias1, 0.0f));
                        q[2 * j + r] = *reinterpret_cast<const uint32_t*>(&pair);
                    }
                }
                __half* out = hidden + (m * 16 + lane % 16) * fused_view_stride + warp * 32 + n * 8 + (lane / 16) * 8;
                asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::
                    "r"(static_cast<uint32_t>(__cvta_generic_to_shared(out))), "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]) : "memory");
            }
        }
        __syncthreads();
    }
#endif

    __global__ void __launch_bounds__(fused_view_threads, 3) vector_mlp_rays_kernel(
        const __half* __restrict__ features, const __half* __restrict__ encoded, const __half* __restrict__ packed,
        const uint4* __restrict__ view_weights, const Layout layout, __half* __restrict__ outputs,
        const uint32_t n_intervals, const int last_valid)
    {
#if __CUDA_ARCH__ == 1200
        extern __shared__ __align__(32) __half hidden[];
        const int64_t first = static_cast<int64_t>(blockIdx.x) * vector_view_samples;
        const int valid = blockIdx.x + 1 == gridDim.x ? last_valid : vector_view_samples;
        for (int i = threadIdx.x; i < vector_view_samples * 8; i += fused_view_threads) {
            reinterpret_cast<uint4*>(hidden + (i / 8) * fused_view_stride)[i % 8] = i % 8 < 7 && i / 8 < valid
                ? reinterpret_cast<const uint4*>(features + (first + i / 8) * 56)[i % 8] : make_uint4(0, 0, 0, 0);
        }
        for (int i = threadIdx.x; i < vector_view_samples * 4; i += fused_view_threads) {
            const int64_t sample = first + (i / 4 < valid ? i / 4 : 0);
            uint4 value = reinterpret_cast<const uint4*>(encoded + (sample / n_intervals) * 32)[i % 4];
            if (i % 4 == 3) value.w = (value.w & 0xffffu) | 0x3c000000u;
            reinterpret_cast<uint4*>(hidden + (i / 4) * fused_view_stride + 64)[i % 4] = value;
        }
        __syncthreads();
        DirectTile<vector_view_samples>::dense<56, 64>(hidden, packed + layout.weights[w_density], packed + layout.weights[b_density], hidden);
        // Eligible batches are multiples of 64: the last CTA has exactly 1, 2 or 3 entire projection warps.
        const bool project = threadIdx.x / 32 * 16 < valid;
        if (project) direct_projection<96, false>(hidden, packed + layout.weights[w_skip], outputs + first * n_outputs);
        __syncthreads();
        vector_dense_layer<96>(hidden, view_weights, nullptr);
        vector_dense_layer<256>(hidden, view_weights + view_1_offset / 8, packed + layout.weights[b_1]);
        vector_dense_layer<256>(hidden, view_weights + view_2_offset / 8, packed + layout.weights[b_2]);
        if (project) direct_projection<256, true>(hidden, packed + layout.weights[w_rgb], outputs + first * n_outputs);
#endif
    }

    NerfMlp::NerfMlp(const int64_t n_features, const int64_t density_width, const int64_t bottleneck_width, const int64_t view_width, const int64_t direction_degree) {
        if (density_width % 8 != 0 || bottleneck_width % 8 != 0 || view_width % 8 != 0) throw std::runtime_error("ZipNeRF: nerf mlp widths must be multiples of 8");
        int major, minor, max_shared;
        C10_CUDA_CHECK(cudaGetDevice(&m_device));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, m_device));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, m_device));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, m_device));
        const int required_shared = view_width == compact_view_width ? sizeof(CompactStorage)
            : view_width == staged_view_width ? staged_shared_bytes<staged_large_samples> : fused_shared_bytes;
        m_supports_fused = major >= 8 && max_shared >= required_shared;
        m_fused_inference = m_supports_fused && major == 12 && minor == 0;
        if (m_supports_fused && view_width == compact_view_width) {
            C10_CUDA_CHECK(cudaDeviceGetAttribute(&m_compact_blocks, cudaDevAttrMultiProcessorCount, m_device));
            C10_CUDA_CHECK(cudaFuncSetAttribute(compact_mlp_rays_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, required_shared));
            C10_CUDA_CHECK(cudaFuncSetAttribute(compact_mlp_rays_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, required_shared));
        }
        if (m_supports_fused && view_width == staged_view_width) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(complete_mlp_rays_kernel<staged_large_samples>, cudaFuncAttributeMaxDynamicSharedMemorySize, staged_shared_bytes<staged_large_samples>));
            C10_CUDA_CHECK(cudaFuncSetAttribute(complete_mlp_rays_kernel<fused_view_samples>, cudaFuncAttributeMaxDynamicSharedMemorySize, staged_shared_bytes<fused_view_samples>));
        }
        if (m_supports_fused && view_width == fused_view_width) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(complete_mlp_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, fused_shared_bytes));
            C10_CUDA_CHECK(cudaFuncSetAttribute(complete_mlp_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, fused_shared_bytes));
            C10_CUDA_CHECK(cudaFuncSetAttribute(complete_mlp_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, fused_shared_bytes));
            if (m_fused_inference) {
                // A lower-architecture PTX build can JIT on SM120 without containing the SM120 kernel body.
                cudaFuncAttributes attributes{};
                C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, vector_mlp_rays_kernel));
                m_supports_view_weights = attributes.ptxVersion == 120;
            }
        }
        const auto parameters = nerf_mlp_parameters(n_features, density_width, bottleneck_width, view_width, direction_degree);
        m_layout.n_features = std::get<1>(parameters[density_0_weight])[1];
        m_layout.density_width = density_width;
        m_layout.bottleneck_width = bottleneck_width;
        m_layout.view_width = view_width;
        m_layout.n_direction_features = 3 + 6 * direction_degree;
        m_layout.n_inputs = density_width + config::direction_block_width(direction_degree);
        m_layout.n_view_inputs = std::get<1>(parameters[view_0_weight])[1];
        m_layout.n_rgb_inputs = view_width + m_layout.n_view_inputs;
        m_layout.weights[0] = 0;
        for (int weight = 0; weight < n_weights; weight++) {
            m_layout.weights[weight + 1] = round_up(m_layout.weights[weight] + weight_rows(weight, m_layout) * weight_cols(weight, m_layout), segment_alignment);
        }
        int64_t n_bias_grads = 0;
        for (int weight = 0; weight <= n_weights; weight++) {
            m_layout.bias_grads[weight] = n_bias_grads;
            if (weight == b_density || weight == b_1 || weight == b_2) n_bias_grads += round_up(weight_rows(weight, m_layout), segment_alignment);
        }
        m_layout.params[0] = 0;
        for (int parameter = 0; parameter < n_parameters; parameter++) {
            int64_t size = 1;
            for (const int64_t dim : std::get<1>(parameters[parameter])) size *= dim;
            m_layout.params[parameter + 1] = m_layout.params[parameter] + size;
        }
    }

    // the column-major (in x out) view of a packed row-major (out x in) weight, so that op T yields the weight
    static Operand weight(const torch::Tensor& packed, const Layout& layout, const int w) {
        const int64_t cols = weight_cols(w, layout);
        return {static_cast<const __half*>(packed.data_ptr()) + layout.weights[w], cols, weight_rows(w, layout), cols, CUDA_R_16F};
    }
    torch::Tensor NerfMlp::pack(const torch::Tensor& params) const {
        check_input(params, "params", torch::kFloat);
        if (params.numel() < m_layout.params[n_parameters]) throw std::runtime_error("ZipNeRF: invalid nerf mlp parameters");
        torch::Tensor packed = torch::empty({m_layout.weights[n_weights]}, params.options().dtype(torch::kHalf));
        pack_kernel<<<n_blocks(m_layout.weights[n_weights]), block_size, 0, c10::cuda::getCurrentCUDAStream()>>>(
            params.data_ptr<float>(), m_layout, reinterpret_cast<__half*>(packed.data_ptr<torch::Half>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return packed;
    }

    bool NerfMlp::ray_inputs_enabled() const {
        return m_ray_input_inference && m_fused_inference && m_supports_fused
            && m_layout.n_features == 56 && m_layout.density_width == 64
            && m_layout.n_inputs == 96 && (m_layout.view_width == compact_view_width
                || m_layout.view_width == staged_view_width || m_layout.view_width == fused_view_width);
    }

    bool NerfMlp::can_forward_rays(const int64_t n_samples) const {
        // Compact inference stages weights once per CTA, then each warp
        // independently consumes 16 rows. Wider heads share a 64-row tile.
        const int rows = m_layout.view_width == compact_view_width ? 16 : fused_view_samples;
        return ray_inputs_enabled() && n_samples > 0 && n_samples % rows == 0;
    }

    static void check_weight_vector(const torch::Tensor& tensor, const char* name, const int64_t size, const int device) {
        check_input(tensor, name, torch::kHalf);
        if (tensor.dim() != 1 || tensor.numel() != size || tensor.get_device() != device
            || reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 != 0) {
            throw std::runtime_error(std::string("ZipNeRF: invalid nerf mlp ") + name);
        }
    }

    std::optional<torch::Tensor> NerfMlp::pack_view_weights(const torch::Tensor& packed) const {
        if (!m_supports_view_weights || !ray_inputs_enabled()) return std::nullopt;
        check_weight_vector(packed, "packed", m_layout.weights[n_weights], m_device);
        const auto stream = c10::cuda::getCurrentCUDAStream();
        if (stream.device_index() != m_device) throw std::runtime_error("ZipNeRF: MLP device must be active when packing view weights");
        const auto* weights = static_cast<const __half*>(packed.data_ptr());
        torch::Tensor view_weights = torch::empty({view_weight_count}, packed.options());
        pack_view_weights_kernel<<<n_blocks(view_weight_count / 8), block_size, 0, stream>>>(
            weights + m_layout.weights[w_combined], weights + m_layout.weights[w_1], weights + m_layout.weights[w_2],
            static_cast<uint4*>(view_weights.data_ptr()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return view_weights;
    }

    std::tuple<torch::Tensor, std::vector<torch::Tensor>> NerfMlp::forward(
        const torch::Tensor& features,
        torch::Tensor& inputs,
        const torch::Tensor& packed,
        const bool training,
        const int64_t n_intervals,
        const std::optional<torch::Tensor>& view_weights) const
    {
        if (n_intervals != 0) {
            check_input(features, "features", torch::kHalf);
            check_input(inputs, "encoded_directions", torch::kHalf);
            check_input(packed, "packed", torch::kHalf);
            const auto stream = c10::cuda::getCurrentCUDAStream();
            if (features.dim() != 2 || inputs.dim() != 2 || features.device() != inputs.device() || features.device() != packed.device()
                || features.get_device() != m_device || stream.device_index() != m_device) {
                throw std::runtime_error("ZipNeRF: per-ray nerf mlp inputs must be matrices on the active MLP device");
            }
            const int64_t n = features.size(0);
            if (training || n_intervals < 1 || n_intervals > UINT32_MAX || !can_forward_rays(n)
                || features.size(1) != m_layout.n_features || inputs.size(1) != 32 || n % n_intervals != 0
                || inputs.size(0) != n / n_intervals || packed.numel() != m_layout.weights[n_weights]
                || reinterpret_cast<uintptr_t>(features.data_ptr()) % 16 != 0
                || reinterpret_cast<uintptr_t>(inputs.data_ptr()) % 16 != 0
                || reinterpret_cast<uintptr_t>(packed.data_ptr()) % 16 != 0) {
                throw std::runtime_error("ZipNeRF: invalid per-ray nerf mlp inputs");
            }
            const bool use_view_weights = m_supports_view_weights && view_weights.has_value();
            if (use_view_weights) {
                if (packed.dim() != 1) throw std::runtime_error("ZipNeRF: invalid nerf mlp packed weights");
                check_weight_vector(*view_weights, "view_weights", view_weight_count, m_device);
            }
            torch::Tensor outputs = torch::empty({n, n_outputs}, features.options());
            const auto* feature_data = static_cast<const __half*>(features.data_ptr());
            const auto* encoded = static_cast<const __half*>(inputs.data_ptr());
            const auto* packed_data = static_cast<const __half*>(packed.data_ptr());
            auto* output_data = static_cast<__half*>(outputs.data_ptr());
            const auto intervals = static_cast<uint32_t>(n_intervals);
            if (use_view_weights) {
                const int64_t tiles = (n + vector_view_samples - 1) / vector_view_samples;
                const int last_valid = static_cast<int>(n - (tiles - 1) * vector_view_samples);
                vector_mlp_rays_kernel<<<static_cast<unsigned int>(tiles), fused_view_threads, vector_shared_bytes, stream>>>(
                    feature_data, encoded, packed_data, static_cast<const uint4*>(view_weights->data_ptr()), m_layout, output_data, intervals, last_valid);
            } else if (m_layout.view_width == fused_view_width) {
                complete_mlp_kernel<true, true><<<static_cast<unsigned int>(n / fused_view_samples), fused_view_threads, fused_shared_bytes, stream>>>(
                    feature_data, encoded, packed_data, m_layout, output_data, intervals);
            } else if (m_layout.view_width == compact_view_width) {
                const int64_t tiles = (n + compact_samples - 1) / compact_samples;
                const auto blocks = static_cast<unsigned int>(tiles < m_compact_blocks ? tiles : m_compact_blocks);
                // For i < ceil(2^32 / d), rounding the reciprocal up adds < 1/d
                // to i/d, so mulhi gives its exact floor. Zero selects full division
                // for larger batches and for d == 1 (the reciprocal wraps).
                const uint32_t reciprocal = UINT32_MAX / intervals + 1u;
                const auto launch = [&](auto grouped) {
                    compact_mlp_rays_kernel<decltype(grouped)::value><<<blocks, compact_threads, sizeof(CompactStorage), stream>>>(
                        feature_data, encoded, packed_data, m_layout, output_data, intervals, n, n <= reciprocal ? reciprocal : 0u);
                };
                if (intervals % 8 == 0 && n <= reciprocal) launch(std::true_type{});
                else launch(std::false_type{});
            } else if (n % staged_large_samples == 0) {
                complete_mlp_rays_kernel<staged_large_samples><<<static_cast<unsigned int>(n / staged_large_samples), fused_view_threads, staged_shared_bytes<staged_large_samples>, stream>>>(
                    feature_data, encoded, packed_data, m_layout, output_data, intervals);
            } else {
                complete_mlp_rays_kernel<fused_view_samples><<<static_cast<unsigned int>(n / fused_view_samples), fused_view_threads, staged_shared_bytes<fused_view_samples>, stream>>>(
                    feature_data, encoded, packed_data, m_layout, output_data, intervals);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return {outputs, {}};
        }
        if (features.size(1) != m_layout.n_features || inputs.size(1) != m_layout.n_inputs || packed.numel() != m_layout.weights[n_weights]) {
            throw std::runtime_error("ZipNeRF: invalid nerf mlp inputs");
        }
        const int64_t n = features.size(0);
        const torch::TensorOptions half = features.options();
        const __half* packed_data = static_cast<const __half*>(packed.data_ptr());
        const bool aligned = reinterpret_cast<uintptr_t>(features.data_ptr()) % 16 == 0
            && reinterpret_cast<uintptr_t>(inputs.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(packed.data_ptr()) % 16 == 0;
        if (!training && m_fused_inference && m_supports_fused && aligned && m_layout.n_inputs == 96 && m_layout.view_width == fused_view_width && n > 0 && n % fused_view_samples == 0) {
            torch::Tensor outputs = torch::empty({n, n_outputs}, half);
            const auto launch = [&](auto full) {
                complete_mlp_kernel<decltype(full)::value><<<static_cast<unsigned int>(n / fused_view_samples), fused_view_threads, fused_shared_bytes, c10::cuda::getCurrentCUDAStream()>>>(
                    static_cast<const __half*>(features.data_ptr()), static_cast<const __half*>(inputs.data_ptr()), packed_data, m_layout, static_cast<__half*>(outputs.data_ptr()), 0);
            };
            if (m_layout.n_features == 56 && m_layout.density_width == 64) {
                launch(std::true_type{});
            } else {
                const Epilogue density_relu = {CUBLASLT_EPILOGUE_RELU_BIAS, packed_data + m_layout.weights[b_density]};
                matmul(weight(packed, m_layout, w_density), true, operand(features), false, inputs.data_ptr(), m_layout.n_inputs, CUDA_R_16F, 0.0f, density_relu);
                matmul(weight(packed, m_layout, w_skip), true, operand(inputs), false, outputs.data_ptr(), n_outputs, CUDA_R_16F, 0.0f);
                launch(std::false_type{});
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return {outputs, {}};
        }
        torch::Tensor v0 = torch::empty({n, m_layout.view_width}, half), v1 = torch::empty({n, m_layout.view_width}, half), v2 = torch::empty({n, m_layout.view_width}, half);
        torch::Tensor outputs = torch::empty({n, n_outputs}, half);
        std::vector<torch::Tensor> masks;
        for (const int64_t rows : {m_layout.density_width, m_layout.view_width, m_layout.view_width, m_layout.view_width}) masks.push_back(training ? relu_mask(rows, n) : torch::Tensor());
        const auto relu = [&](const int bias, const int mask) {
            Epilogue epilogue;
            epilogue.type = bias >= 0 ? (training ? CUBLASLT_EPILOGUE_RELU_AUX_BIAS : CUBLASLT_EPILOGUE_RELU_BIAS) : (training ? CUBLASLT_EPILOGUE_RELU_AUX : CUBLASLT_EPILOGUE_RELU);
            if (bias >= 0) epilogue.bias = packed_data + m_layout.weights[bias];
            if (training) {
                epilogue.aux = masks[mask].data_ptr();
                epilogue.aux_ld = mask_ld(mask == 0 ? m_layout.density_width : m_layout.view_width);
            }
            return epilogue;
        };
        matmul(weight(packed, m_layout, w_density), true, operand(features), false, inputs.data_ptr(), m_layout.n_inputs, CUDA_R_16F, 0.0f, relu(b_density, 0));
        matmul(weight(packed, m_layout, w_combined), true, operand(inputs), false, v0.data_ptr(), m_layout.view_width, CUDA_R_16F, 0.0f, relu(-1, 1));
        matmul(weight(packed, m_layout, w_skip), true, operand(inputs), false, outputs.data_ptr(), n_outputs, CUDA_R_16F, 0.0f);
        matmul(weight(packed, m_layout, w_1), true, operand(v0), false, v1.data_ptr(), m_layout.view_width, CUDA_R_16F, 0.0f, relu(b_1, 2));
        matmul(weight(packed, m_layout, w_2), true, operand(v1), false, v2.data_ptr(), m_layout.view_width, CUDA_R_16F, 0.0f, relu(b_2, 3));
        matmul(weight(packed, m_layout, w_rgb), true, operand(v2), false, outputs.data_ptr(), n_outputs, CUDA_R_16F, 1.0f);
        std::vector<torch::Tensor> context = {inputs, v0, v1, v2};
        context.insert(context.end(), masks.begin(), masks.end());
        return {outputs, context};
    }

    torch::Tensor NerfMlp::backward(
        const torch::Tensor& grad_outputs,
        const torch::Tensor& features,
        const torch::Tensor& packed,
        const std::vector<torch::Tensor>& context,
        const torch::Tensor& params,
        torch::Tensor& grad_params) const
    {
        if (context.size() != 8 || packed.numel() != m_layout.weights[n_weights]) throw std::runtime_error("ZipNeRF: invalid nerf mlp backward inputs");
        check_input(params, "params", torch::kFloat);
        check_input(grad_params, "grad_params", torch::kFloat);
        const torch::Tensor& inputs = context[0];
        const torch::Tensor& v0 = context[1];
        const torch::Tensor& v1 = context[2];
        const torch::Tensor& v2 = context[3];
        const int64_t n = features.size(0);
        const torch::TensorOptions half = features.options();
        // weight gradients in fp32 (in the packed layout), bias gradients (reduced in fp32 by the epilogues) in fp16
        torch::Tensor weight_grads = torch::empty({m_layout.weights[n_weights]}, half.dtype(torch::kFloat));
        torch::Tensor bias_grads = torch::empty({m_layout.bias_grads[n_weights]}, half);
        float* weight_grads_data = weight_grads.data_ptr<float>();
        __half* bias_grads_data = reinterpret_cast<__half*>(bias_grads.data_ptr<torch::Half>());
        const auto drelu = [&](const int mask, const int64_t rows, const int bias) {
            Epilogue epilogue;
            epilogue.type = bias >= 0 ? CUBLASLT_EPILOGUE_DRELU_BGRAD : CUBLASLT_EPILOGUE_DRELU;
            if (bias >= 0) epilogue.bias = bias_grads_data + m_layout.bias_grads[bias];
            epilogue.aux = context[4 + mask].data_ptr();
            epilogue.aux_ld = mask_ld(rows);
            return epilogue;
        };
        // weight gradients (out x in, row-major) = grad_out^T @ in, i.e., column-major (in x out) = in^T-op chain below
        const auto weight_grad = [&](const torch::Tensor& grad_out, const torch::Tensor& in, const int w) {
            matmul(operand(in), false, operand(grad_out), true, weight_grads_data + m_layout.weights[w], weight_cols(w, m_layout), CUDA_R_32F, 0.0f);
        };
        torch::Tensor grad_v2 = torch::empty({n, m_layout.view_width}, half), grad_v1 = torch::empty({n, m_layout.view_width}, half), grad_v0 = torch::empty({n, m_layout.view_width}, half);
        torch::Tensor grad_hidden = torch::empty({n, m_layout.density_width}, half), grad_features = torch::empty({n, features.size(1)}, half);
        // a weight operand with op N is w^T, which maps output to input gradients
        matmul(weight(packed, m_layout, w_rgb), false, operand(grad_outputs), false, grad_v2.data_ptr(), m_layout.view_width, CUDA_R_16F, 0.0f, drelu(3, m_layout.view_width, b_2));
        weight_grad(grad_outputs, v2, w_rgb);
        matmul(weight(packed, m_layout, w_2), false, operand(grad_v2), false, grad_v1.data_ptr(), m_layout.view_width, CUDA_R_16F, 0.0f, drelu(2, m_layout.view_width, b_1));
        weight_grad(grad_v2, v1, w_2);
        matmul(weight(packed, m_layout, w_1), false, operand(grad_v1), false, grad_v0.data_ptr(), m_layout.view_width, CUDA_R_16F, 0.0f, drelu(1, m_layout.view_width, -1));
        weight_grad(grad_v1, v0, w_1);
        weight_grad(grad_v0, inputs, w_combined);
        weight_grad(grad_outputs, inputs, w_skip);
        // hidden gradient from both layers reading inputs (only the first density_width input columns are hidden features)
        const Operand combined = weight(packed, m_layout, w_combined), skip = weight(packed, m_layout, w_skip);
        matmul({combined.data, m_layout.density_width, combined.cols, combined.ld, combined.type}, false, operand(grad_v0), false, grad_hidden.data_ptr(), m_layout.density_width, CUDA_R_16F, 0.0f);
        matmul({skip.data, m_layout.density_width, skip.cols, skip.ld, skip.type}, false, operand(grad_outputs), false, grad_hidden.data_ptr(), m_layout.density_width, CUDA_R_16F, 1.0f, drelu(0, m_layout.density_width, b_density));
        weight_grad(grad_hidden, features, w_density);
        matmul(weight(packed, m_layout, w_density), false, operand(grad_hidden), false, grad_features.data_ptr(), features.size(1), CUDA_R_16F, 0.0f);
        unpack_kernel<<<n_blocks(m_layout.params[n_parameters]), block_size, 0, c10::cuda::getCurrentCUDAStream()>>>(
            params.data_ptr<float>(), weight_grads_data, bias_grads_data, m_layout, grad_params.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return grad_features;
    }

}
