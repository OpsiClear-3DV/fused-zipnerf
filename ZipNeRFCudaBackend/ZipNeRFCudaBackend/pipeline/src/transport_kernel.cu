#include "field.h"
#include "ray_ops.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace zipnerf::pipeline {
namespace {

// Accept strided proposal views without copying the per-ray grids.
template<class T = float>
struct Matrix {
    T* data;
    int64_t row_stride, col_stride;

    Matrix(const Tensor& t, c10::Device device, int64_t rows, int64_t cols) {
        TORCH_CHECK(t.device() == device && t.dim() == 2 && t.size(0) == rows && t.size(1) == cols,
                    "ZipNeRF: expected transport tensor [", rows, ", ", cols, "] on ", device);
        data = t.data_ptr<T>();
        row_stride = t.stride(0);
        col_stride = t.stride(1);
    }

    __host__ __device__ T& operator()(int64_t ray, int i) const {
        return data[ray * row_stride + i * col_stride];
    }
};

__host__ __device__ float density(float raw) {
    return expf(fminf(raw - 1.0f, sampling::max_density_exponent));
}

__host__ __device__ float depth(float sigma, float delta, float norm) {
    // exp(-104) rounds to zero in FP32; keep even saturated prefix sums finite.
    return fminf(sigma * (delta * norm), 104.0f);
}

struct Teacher {
    int64_t bins;
    Matrix<torch::Half> outputs;
    Matrix<> edges;

    Teacher(const Tensor& values, const Tensor& t)
        : bins(t.size(1) - 1), outputs(values, t.device(), t.size(0) * bins, values.size(1)),
          edges(t, t.device(), t.size(0), t.size(1)) {
        TORCH_CHECK(bins > 0 && bins <= sampling::max_intervals && values.size(1) > 0,
                    "ZipNeRF: invalid teacher intervals or outputs");
    }

    // Merge the two ordered grids in one pass. Integrate from the current
    // teacher knot to the exact query, keeping the CDF flat outside support.
    __host__ __device__ float integrate(int64_t ray, float norm, const Matrix<>& t, int n, float* mass) const {
        const int64_t base = ray * bins;
        int k = 0;
        float sigma = density(outputs(base, 0));
        float prefix = 0, previous = 0, captured = 0;
        for (int i = 0; i <= n; ++i) {
            const float q = fminf(fmaxf(t(ray, i), edges(ray, 0)), edges(ray, bins));
            while (k + 1 < bins && edges(ray, k + 1) <= q) {
                prefix += depth(sigma, edges(ray, k + 1) - edges(ray, k), norm);
                sigma = density(outputs(base + ++k, 0));
            }
            const float tau = prefix + depth(sigma, q - edges(ray, k), norm);
            if (i) {
                mass[i - 1] = expf(-previous) * -expm1f(-fmaxf(tau - previous, 0.0f));
                captured += mass[i - 1];
            }
            previous = tau;
        }
        return captured;
    }
};

struct Rebin {
    Teacher teacher;
    Matrix<> norms, queries;
    int n;
    float* result;

    __host__ __device__ void operator()(int64_t ray) const {
        teacher.integrate(ray, norms(ray, 0), queries, n, result + ray * n);
    }
};

struct Transport {
    Teacher teacher;
    Matrix<> directions, raw, sdist, tdist, weights, grads;
    int n;
    float scale;

    __host__ __device__ void operator()(int64_t ray) const {
        const float dx = directions(ray, 0), dy = directions(ray, 1), dz = directions(ray, 2);
        const float norm = sqrtf(dx * dx + dy * dy + dz * dz);
        float target[sampling::max_intervals], p[sampling::max_intervals];
        const float captured = teacher.integrate(ray, norm, tdist, n, target);
        if (captured == 0) return;

        // At anneal=1 the sampler normalizes floored weights on nonempty bins.
        float total = 0;
        for (int i = 0; i < n; ++i) {
            p[i] = sdist(ray, i + 1) > sdist(ray, i) ? fmaxf(weights(ray, i), sampling::tiny) : 0.0f;
            total += p[i];
        }
        if (total == 0) return;

        // Differentiate twice the squared Hellinger distance in log space to
        // avoid dividing gradients by the opacity of nearly transparent rays.
        constexpr float guard = 1e-12f;
        float sum = 0;
        for (int i = 0; i < n; ++i) {
            const float q = target[i] / fmaxf(captured, sampling::tiny);
            p[i] /= total;
            target[i] = p[i] * (1.0f - sqrtf((q + guard) / (p[i] + guard))); // d log p_i
            sum += target[i];
        }
        float suffix = 0;
        for (int i = n - 1; i >= 0; --i) {
            const float g = weights(ray, i) < sampling::tiny ? 0.0f : target[i] - p[i] * sum;
            const float r = raw(ray, i);
            if (r <= 1.0f + sampling::max_density_exponent) {
                const float x = depth(density(r), tdist(ray, i + 1) - tdist(ray, i), norm);
                // d log(w_j) / d raw_i is x/expm1(x) for j=i, -x for j>i.
                const float response = x * expf(-x) / fmaxf(-expm1f(-x), sampling::tiny);
                grads(ray, i) += scale * captured * (response * g - x * suffix);
            }
            suffix += g;
        }
    }
};

template<class Op>
__global__ void per_ray(Op op, int64_t count) {
    const int64_t ray = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ray < count) op(ray);
}

template<class Op>
void run(const Tensor& edges, const Op& op) {
    const int64_t count = edges.size(0);
    if (count == 0) return;
    if (edges.is_cuda()) {
        const c10::cuda::CUDAGuard guard(edges.device());
        constexpr int threads = 64;
        per_ray<<<(count + threads - 1) / threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(op, count);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        TORCH_CHECK(edges.is_cpu(), "ZipNeRF: transport requires CPU or CUDA tensors");
        for (int64_t ray = 0; ray < count; ++ray) op(ray);
    }
}

} // namespace

Tensor rebin_termination(const Tensor& outputs, const Tensor& edges, const Tensor& norms, const Tensor& queries) {
    const auto rows = edges.size(0), n = queries.size(1) - 1;
    TORCH_CHECK(n > 0 && n <= sampling::max_intervals, "ZipNeRF: invalid query intervals");
    auto result = torch::empty({rows, n}, edges.options());
    run(edges, Rebin{Teacher(outputs, edges), {norms, edges.device(), rows, 1}, {queries, edges.device(), rows, n + 1},
                     static_cast<int>(n), result.data_ptr<float>()});
    return result;
}

void transport(const Tensors& raw, const Tensors& sdist, const Tensors& tdist, const Tensors& weights,
               const Tensor& directions, Tensors& grads, const Tensor& outputs, const Tensor& edges, double strength) {
    if (strength == 0 || outputs.numel() == 0) return;
    const auto levels = raw.size();
    // TrainingState also holds the final field's edges, but no proposal there.
    TORCH_CHECK(weights.size() == levels && grads.size() == levels && sdist.size() == tdist.size() &&
                (tdist.size() == levels || tdist.size() == levels + 1), "ZipNeRF: inconsistent transport levels");
    const Teacher teacher(outputs, edges);
    const auto device = edges.device();
    const auto rows = edges.size(0);
    const Matrix<> dirs(directions, device, rows, 3);
    for (size_t l = 0; l < levels; ++l) {
        const auto n = raw[l].size(1);
        TORCH_CHECK(n > 0 && n <= sampling::max_intervals, "ZipNeRF: invalid proposal intervals");
        run(edges, Transport{teacher, dirs, {raw[l], device, rows, n}, {sdist[l], device, rows, n + 1},
                             {tdist[l], device, rows, n + 1}, {weights[l], device, rows, n}, {grads[l], device, rows, n},
                             static_cast<int>(n), static_cast<float>(0.5 * strength / rows)});
    }
}

} // namespace zipnerf::pipeline
