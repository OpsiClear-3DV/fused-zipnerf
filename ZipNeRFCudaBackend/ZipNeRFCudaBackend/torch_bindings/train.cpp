#include "bridge.h"
#include "sampling_api.h"
#include "stages.h"
#include "zipnerf_config.h"

#include <ATen/core/grad_mode.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace zipnerf::pipeline {
namespace {

// Same delayed log-linear schedule as the framework's LRDecayPolicy. The
// framework may replace the policy (e.g. a frozen model in throughput sweeps).
struct LRDecayPolicy {
    double initial, final_rate, delay_mult;
    int64_t delay_steps, max_steps;

    LRDecayPolicy(double initial, double final_rate, int64_t delay_steps, double delay_mult, int64_t max_steps)
        : initial(initial), final_rate(final_rate), delay_mult(delay_mult), delay_steps(delay_steps), max_steps(max_steps) {}

    double operator()(int64_t iteration) const {
        if (iteration < 0 || (initial == 0 && final_rate == 0)) return 0;
        double delay = 1;
        if (iteration < delay_steps) {
            const double phase = static_cast<double>(iteration) / delay_steps;
            delay = delay_mult + (1 - delay_mult) * std::sin(1.5707963267948966 * phase);
        }
        const double t = std::min(static_cast<double>(iteration) / max_steps, 1.0);
        return delay * std::exp(std::log(initial) * (1 - t) + std::log(final_rate) * t);
    }
};

optimizer::Adam training_optimizer(nb::handle model, double regularization) {
    at::NoGradGuard guard;
    Tensors params, grads;
    std::vector<std::vector<int64_t>> offsets;
    nb::object grids = model.attr("grids");
    const size_t buffers = nb::len(grids) + 2;
    params.reserve(buffers);
    grads.reserve(buffers);
    offsets.reserve(buffers);
    for (nb::handle grid : grids) {
        params.push_back(nb::cast<Tensor>(grid.attr("table")));
        auto entries = nb::cast<std::vector<int64_t>>(grid.attr("offsets"));
        const auto features = nb::cast<int64_t>(grid.attr("n_features_per_level"));
        for (auto& offset : entries) offset *= features;
        offsets.push_back(std::move(entries));
    }
    params.push_back(nb::cast<Tensor>(model.attr("proposal_mlp_params")));
    params.push_back(nb::cast<Tensor>(model.attr("nerf_mlp_params")));
    offsets.resize(params.size());
    std::vector<double> scales(params.size(), 1.0);
    scales.back() = config::nerf_mlp_grad_scale;
    for (auto& param : params) {
        param.mutable_grad() = at::zeros_like(param);
        grads.push_back(param.grad());
    }
    return optimizer::Adam(params, grads, scales, offsets, regularization, nb::cast<double>(grids[0].attr("max_value")),
                           0.9, 0.99, 1e-15, nb::cast<Tensor>(model.attr("scale_magnitudes")));
}

auto ray_pool(const nb::list& views) {
    at::NoGradGuard guard;
    TORCH_CHECK(nb::len(views) > 0, "Cannot sample an empty training split");
    std::unordered_map<PyObject*, int> cameras;
    std::vector<int64_t> view_offsets{0}, camera_offsets{0};
    std::vector<int> indices;
    std::vector<float> radii;
    Tensors directions, poses;
    for (nb::handle view : views) {
        nb::object camera = view.attr("camera");
        auto [it, inserted] = cameras.emplace(camera.ptr(), static_cast<int>(cameras.size()));
        if (inserted) {
            auto local = nb::cast<Tensor>(camera.attr("compute_local_ray_directions")());
            TORCH_CHECK(local.dim() == 2 && local.size(1) == 3 && local.size(0) > 0, "Expected [pixels, 3] local directions");
            camera_offsets.push_back(camera_offsets.back() + local.size(0));
            directions.push_back(std::move(local));
            radii.push_back(static_cast<float>(pixel_radius(nb::cast<double>(camera.attr("focal_x")),
                                                          nb::cast<double>(camera.attr("focal_y")))));
        }
        indices.push_back(it->second);
        view_offsets.push_back(view_offsets.back() + directions[it->second].size(0));
        auto pose = nb::cast<Tensor>(view.attr("c2w")).narrow(0, 0, 3);
        TORCH_CHECK(pose.dim() == 2 && pose.size(1) == 4, "Expected a 3x4 camera pose");
        poses.push_back(std::move(pose));
    }
    // View.rgb may upload a full float image on access. Quantize directly into
    // its final pool slice instead of retaining every image until a final cat.
    auto options = directions.front().options();
    Tensor colors = at::empty({view_offsets.back(), 3}, options.dtype(at::kByte));
    size_t i = 0;
    for (nb::handle view : views) {
        auto image = nb::cast<Tensor>(view.attr("rgb"));
        const int64_t pixels = view_offsets[i + 1] - view_offsets[i];
        TORCH_CHECK(image.dim() == 3 && image.size(0) == 3 && image.size(1) * image.size(2) == pixels,
                    "Training RGB shape does not match camera directions");
        colors.narrow(0, view_offsets[i], pixels).view({image.size(1), image.size(2), 3})
            .copy_(image.permute({1, 2, 0}).mul(255).round_());
        ++i;
    }
    return std::make_tuple(
        at::tensor(view_offsets, options.dtype(at::kLong)), at::tensor(indices, options.dtype(at::kInt)),
        at::tensor(camera_offsets, options.dtype(at::kLong)),
        directions.size() == 1 ? directions.front().contiguous() : at::cat(directions),
        at::stack(poses), at::tensor(radii, options.dtype(at::kFloat)), std::move(colors));
}

Tensor parameter_grad(nb::handle parameter) {
    auto param = nb::cast<Tensor>(parameter);
    auto grad = nb::cast<Tensor>(parameter.attr("grad"));
    TORCH_CHECK(grad.defined() && grad.is_cuda() && grad.device() == param.device() && grad.is_contiguous() &&
                grad.scalar_type() == at::kFloat && grad.sizes() == param.sizes() && !grad.is_alias_of(param),
                "Expected a separate contiguous CUDA gradient matching the parameter");
    return grad;
}

Training training_view(nb::handle trainer) {
    nb::object model = trainer.attr("model"), grids = model.attr("grids"), loss = trainer.attr("LOSS");
    TORCH_CHECK(model.is(trainer.attr("renderer").attr("model")), "Trainer and renderer must share the same model");
    Training train;
    train.table_grads.reserve(nb::len(grids));
    for (nb::handle grid : grids) train.table_grads.push_back(parameter_grad(grid.attr("table")));
    const auto proposal = parameter_grad(model.attr("proposal_mlp_params"));
    for (size_t level = 0; level + 1 < train.table_grads.size(); ++level) {
        train.proposal_grads.push_back(proposal_mlp(model, static_cast<int>(level), proposal));
    }
    train.params_grad = parameter_grad(model.attr("nerf_mlp_params"));
    train.padding = nb::cast<double>(loss.attr("CHARBONNIER_PADDING"));
    train.interlevel = nb::cast<double>(loss.attr("LAMBDA_INTERLEVEL"));
    train.blurs = nb::cast<std::vector<double>>(loss.attr("INTERLEVEL_BLURS"));
    train.distortion = nb::cast<double>(loss.attr("LAMBDA_DISTORTION"));
    train.distortion_power = nb::cast<double>(loss.attr("DISTORTION_POWER"));
    train.distortion_premult = nb::cast<double>(loss.attr("DISTORTION_PREMULT"));
    return train;
}

struct Batch {
    Field field;
    Training train;
    Tensors pool;
    optimizer::Adam& adam;
    const Warp& warp;
    int count;

    Batch(nb::handle trainer, const Warp& warp, int count)
        : field(field_view(trainer.attr("renderer"), false)), train(training_view(trainer)),
          pool(nb::cast<Tensors>(trainer.attr("ray_pool"))), adam(nb::cast<optimizer::Adam&>(trainer.attr("optimizer"))),
          warp(warp), count(count) {
        TORCH_CHECK(count > 0 && pool.size() == 7 && pool.back().numel() > 0, "Expected a positive batch and a training ray pool");
    }

    Tensor accumulate(int64_t seed, double anneal, bool sums) {
        Tensors rays;
        {
            Stage stage("generate_rays");
            rays = sampling::generate_rays_wrapper(seed, count, pool[0], pool[1], pool[2], pool[3], pool[4], pool[5],
                                                   pool[6], field.degree, field.samples.front(), warp);
        }
        auto target = std::move(rays[3]);
        rays.erase(rays.begin() + 3);
        return gradients(field, train, rays, warp, target, seed, anneal, sums);
    }

    void step(double lr, int64_t grid_period = 1, bool last = false) {
        Stage stage("optimizer.step");
        // Count actual contributions, independent of checkpoint iteration or seed stride.
        adam.step(lr, last || adam.pending_grid_steps() >= grid_period - 1);
    }
};

Tensor compute_gradients(nb::handle trainer, const Tensors& rays, const Tensor& rgb, int64_t seed, const Warp& warp,
                         double anneal, bool sums) {
    at::NoGradGuard guard;
    auto field = field_view(trainer.attr("renderer"), false);
    c10::cuda::CUDAGuard device(field.params.device());
    return gradients(field, training_view(trainer), rays, warp, rgb, seed, anneal, sums);
}

Tensor train_step(nb::handle trainer, int64_t iteration, const Warp& warp, double lr, bool sums) {
    at::NoGradGuard guard;
    const auto grid_period = nb::cast<int64_t>(trainer.attr("GRID_UPDATE_PERIOD"));
    TORCH_CHECK(grid_period > 0, "GRID_UPDATE_PERIOD must be positive");
    const auto iterations = nb::cast<int64_t>(trainer.attr("NUM_ITERATIONS"));
    Batch batch(trainer, warp, nb::cast<int>(trainer.attr("BATCH_SIZE")));
    c10::cuda::CUDAGuard device(batch.field.params.device());
    const auto seed = nb::cast<int64_t>(trainer.attr("seed_offset")) + iteration;
    const auto progress = static_cast<double>(iteration) / iterations;
    auto losses = batch.accumulate(seed, schlick_bias(progress, nb::cast<double>(trainer.attr("ANNEAL_SLOPE"))), sums);
    batch.step(lr, grid_period, iteration == iterations - 1);
    return losses;
}

} // namespace

void bind_train(nb::module_& m) {
    nb::class_<LRDecayPolicy>(m, "LRDecayPolicy")
        .def(nb::init<double, double, int64_t, double, int64_t>())
        .def("__call__", &LRDecayPolicy::operator());
    m.def("training_optimizer", &training_optimizer);
    m.def("ray_pool", &ray_pool);
    m.def("compute_gradients", &compute_gradients);
    m.def("train_step", &train_step);
}
} // namespace zipnerf::pipeline
