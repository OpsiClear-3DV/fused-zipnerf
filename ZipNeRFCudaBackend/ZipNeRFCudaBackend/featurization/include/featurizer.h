#pragma once

#include "rtc_kernel.h"

#include <torch/types.h>

#include <memory>
#include <string>
#include <vector>

namespace zipnerf::featurization {

    namespace config {
        inline constexpr int block_size = 128;
        inline constexpr int backward_mlp_blocks_per_sm = 8;
    }

    void set_rtc_dirs(const std::string& cache_dir, const std::string& kernel_dir);

    // multisampled hash grid featurization of one sampling level with an optional fused fp32 density mlp (in -> mlp_width
    // -> 1, none for mlp_width 0), compiled at runtime with the grid layout as constants
    class Featurizer {
    public:
        // level selects the random stream for six-point patterns; one- and two-point rules are deterministic.
        Featurizer(int level, const std::vector<int64_t>& level_sizes, const std::vector<int64_t>& level_entries,
            int n_features, int mlp_width, int quadrature = 6);

        int n_output_features() const { return m_n_levels * (m_n_features + 1); }
        bool vectorized_forward() const { return m_vectorized_forward; }
        void set_vectorized_forward(bool enabled) { m_vectorized_forward = enabled; }
        void set_packed_grid_math(bool enabled) { m_packed_grid_math = enabled; }
        // Replace the two axial lookups by their attenuation-weighted centroid on the first n levels.
        void set_coarse_centroids(int n);

        // featurizes all intervals of tdist (random six-point patterns for pattern_seed >= 0) and writes the given outputs (empty
        // tensors are skipped): raw_density (requires the mlp weights), features_float, features_half (zero-padded), and
        // the encoded directions and bias lane in the last columns of nerf_inputs; interleave maps one interval of 32 rays to a warp
        // FP16, signed INT8 and unsigned FP4 tables require deterministic packed final-grid output.
        // tensor_proposals opts into FP16 first-layer operands only for supported density-only inference.
        void forward(
            const torch::Tensor& origins,
            const torch::Tensor& directions,
            const torch::Tensor& radii,
            const torch::Tensor& tdist,
            int64_t pattern_seed,
            bool interleave,
            const torch::Tensor& table,
            const torch::Tensor& scale_magnitudes,
            const torch::Tensor& w0,
            const torch::Tensor& b0,
            const torch::Tensor& w1,
            const torch::Tensor& b1,
            torch::Tensor& raw_density,
            torch::Tensor& features_float,
            torch::Tensor& features_half,
            const torch::Tensor& encoded_directions,
            torch::Tensor& nerf_inputs,
            bool tensor_proposals = false);

        // accumulates the grid gradient from fp16 feature gradients (scaled by the NeRF MLP gradient scale)
        void backward(
            const torch::Tensor& origins,
            const torch::Tensor& directions,
            const torch::Tensor& radii,
            const torch::Tensor& tdist,
            int64_t pattern_seed,
            const torch::Tensor& grad_features,
            torch::Tensor& grad_table);

        // accumulates the grid and mlp parameter gradients from the stored fp32 features and the raw density gradient
        void backward_mlp(
            const torch::Tensor& origins,
            const torch::Tensor& directions,
            const torch::Tensor& radii,
            const torch::Tensor& tdist,
            int64_t pattern_seed,
            const torch::Tensor& features,
            const torch::Tensor& grad_raw_density,
            const torch::Tensor& w0,
            const torch::Tensor& b0,
            const torch::Tensor& w1,
            torch::Tensor& grad_table,
            torch::Tensor& grad_w0,
            torch::Tensor& grad_b0,
            torch::Tensor& grad_w1,
            torch::Tensor& grad_b1);

    private:
        enum class Variant { Default, HalfTable, PackedHalf, Int8Table, PackedInt8, Fp4Table, PackedFp4, TensorProposals };
        runtime::RtcKernel& kernel(std::unique_ptr<runtime::RtcKernel>& kernel, const std::string& name, Variant variant = Variant::Default);

        int m_level;
        int m_n_levels;
        int m_n_features;
        int m_mlp_width;
        int m_quadrature;
        int m_n_sms;
        int m_device;
        bool m_supports_fp4;
        bool m_vectorized_forward = true;
        bool m_packed_grid_math = false;
        bool m_supports_tensor_proposals;
        std::vector<int64_t> m_level_sizes, m_level_entries, m_level_offsets;
        struct Kernels {
            std::unique_ptr<runtime::RtcKernel> forward, forward_half, backward, backward_mlp;
            std::unique_ptr<runtime::RtcKernel> forward_half_table, forward_packed_half, forward_tensor;
            std::unique_ptr<runtime::RtcKernel> forward_int8, forward_packed_int8, forward_fp4, forward_packed_fp4;
        };
        int m_coarse_centroids = 0;
        Kernels m_kernels;
        std::vector<Kernels> m_inactive_kernels;
    };

}
