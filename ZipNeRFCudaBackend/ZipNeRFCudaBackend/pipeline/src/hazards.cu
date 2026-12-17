#include "field.h"
#include "ray_ops.cuh"
#include "zipnerf_config.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <climits>

namespace zipnerf::pipeline {
namespace {

constexpr int channels = 8;  // raw density, RGB logits, padding

struct Samples {
    const torch::Half* outputs;
    const float* edges;
    int bins;
};

Samples samples(const Predictions& prediction, const Tensor& directions) {
    const auto& [outputs, edges] = prediction;
    const auto rays = directions.size(0);
    TORCH_CHECK(edges.device() == directions.device() && edges.is_contiguous() && edges.dim() == 2 &&
                edges.size(0) == rays && edges.size(1) > 1 && edges.size(1) <= sampling::max_intervals + 1,
                "ZipNeRF: invalid hazard interval edges");
    const int bins = static_cast<int>(edges.size(1) - 1);
    TORCH_CHECK(outputs.device() == directions.device() && outputs.is_contiguous() && outputs.dim() == 2 &&
                outputs.size(0) == rays * bins && outputs.size(1) == channels, "ZipNeRF: invalid hazard outputs");
    return {outputs.data_ptr<torch::Half>(), edges.data_ptr<float>(), bins};
}

__global__ void hazards(Samples student, Samples teacher, const float* directions, torch::Half* output_grad,
                        float scale, int64_t rays) {
    const int64_t ray = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ray >= rays) return;
    const float* d = directions + 3 * ray;
    const float norm = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (norm == 0) return;

    const float* s = student.edges + ray * (student.bins + 1);
    const float* t = teacher.edges + ray * (teacher.bins + 1);
    const auto* raw = teacher.outputs + ray * teacher.bins * channels;
    int k = 0;
    float sigma = sampling::activate_density(raw[0]);
    float cursor = t[0], prefix = 0;
    // Merge sorted metric knots, treating space outside the teacher as vacuum.
    // The first query accounts for occlusion before the student starts. Accumulate
    // each slab directly so thin slabs aren't lost by subtracting prefix sums.
    for (int i = 0; i <= student.bins; ++i) {
        const float q = fminf(fmaxf(s[i], t[0]), t[teacher.bins]);
        float slab = 0;
        while (k + 1 < teacher.bins && t[k + 1] <= q) {
            ++k;
            slab += sigma * (t[k] - cursor);
            cursor = t[k];
            sigma = sampling::activate_density(raw[k * channels]);
        }
        slab += sigma * (q - cursor);
        cursor = q;
        // exp(-104) rounds to zero in FP32. Keep the depth difference finite.
        const float tau_t = fminf(slab * norm, 104.0f);
        if (i && s[i] > s[i - 1]) {
            const int64_t index = (ray * student.bins + i - 1) * channels;
            const float density = sampling::activate_density(student.outputs[index]);
            const float tau_s = fminf(density * (s[i] - s[i - 1]) * norm, 104.0f);
            // For z = log density, use dL/dz = T_left * (alpha_s - alpha_t)
            // = T_right - T_left * exp(-tau_s), with both T from the teacher.
            // Its slope T_left * tau_s * exp(-tau_s) >= 0 gives a convex loss.
            // Factor out the larger survival probability to avoid cancellation.
            const float delta = tau_s - tau_t;
            const float g = expf(-prefix - fminf(tau_s, tau_t)) * copysignf(-expm1f(-fabsf(delta)), delta);
            output_grad[index] = float(output_grad[index]) + scale * g;
        }
        prefix += tau_t;
    }
}

} // namespace

void supervise_hazards(const Predictions& student, const Predictions& teacher, const Tensor& directions,
                       Tensor& output_grad, double strength) {
    if (strength == 0) return;
    TORCH_CHECK(strength > 0 && strength <= 1, "ZipNeRF: hazard weight must be in [0, 1]");
    TORCH_CHECK(directions.is_cuda() && directions.is_contiguous() && directions.dim() == 2 &&
                directions.size(0) <= INT_MAX && directions.size(1) == 3, "ZipNeRF: expected CUDA directions [N, 3]");
    const auto s = samples(student, directions), t = samples(teacher, directions);
    TORCH_CHECK(output_grad.device() == directions.device() && output_grad.is_contiguous() &&
                output_grad.sizes() == student.first.sizes(), "ZipNeRF: invalid hazard output gradients");
    const auto rays = directions.size(0);
    if (!rays) return;
    const c10::cuda::CUDAGuard guard(directions.device());
    constexpr int threads = 64;
    const float scale = static_cast<float>(strength * config::nerf_mlp_grad_scale / rays);
    hazards<<<(rays + threads - 1) / threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        s, t, directions.data_ptr<float>(), output_grad.data_ptr<torch::Half>(), scale, rays);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace zipnerf::pipeline
