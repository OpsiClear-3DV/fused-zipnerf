#include "app.h"
#include "sampling_api.h"
#include "zipnerf_config.h"

#include <ATen/ops/arange.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/full.h>
#include <ATen/ops/stack.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace zipnerf::app {
namespace {

Tensor novel_poses(const Tensor& train) {
    constexpr int64_t banks = 12;
    const auto count = train.size(0);
    const auto* poses = train.data_ptr<float>();
    auto result = at::empty({banks, count, 3, 4}, train.options());
    auto* output = result.data_ptr<float>();
    std::vector<std::pair<double, int64_t>> neighbors;
    neighbors.reserve(count);
    int64_t used = 0;
    for (int64_t i = 0; i < count; ++i) {
        const auto* a = poses + 12 * i;
        neighbors.clear();
        for (int64_t j = 0; j < count; ++j) {
            if (i == j) continue;
            const auto* b = poses + 12 * j;
            double distance2 = 0, forward = 0;
            for (int row = 0; row < 12; row += 4) {
                const double delta = double(b[row + 3]) - a[row + 3];
                distance2 += delta * delta;
                forward += double(a[row + 2]) * b[row + 2];
            }
            // Centers are normalized to the unit cube. Don't bridge distant or opposing views.
            if (distance2 > 0 && distance2 <= 0.3 * 0.3 && forward >= 0.9 && std::isfinite(forward))
                neighbors.emplace_back(distance2, j);
        }
        const auto n = std::min<int64_t>(3, neighbors.size());
        if (!n) continue;
        std::partial_sort(neighbors.begin(), neighbors.begin() + n, neighbors.end());
        for (int64_t k = 0; k < banks; ++k) {
            // Coprime stride visits every neighbor/fraction pair; stagger the cycle across views.
            const auto slot = (5 * k + i) % banks;
            const auto* b = poses + 12 * neighbors[slot % n].second;
            const double t = double(1 + slot / n) / (1 + banks / n);
            auto* pose = output + 12 * (k * count + used);
            std::copy_n(a, 12, pose);
            for (int c = 3; c < 12; c += 4)
                pose[c] = static_cast<float>((1 - t) * a[c] + t * b[c]);
        }
        ++used;
    }
    if (!used) throw std::invalid_argument("novel batches require nearby, similarly oriented training views");
    return result.narrow(1, 0, used);
}

struct RayViews {
    Tensor offsets, cameras, poses, colors;
};

struct RayPool {
    RayViews real;
    std::vector<RayViews> novel;
    Tensor radius;

    RayPool(const Scene& scene, bool augment) {
        const int64_t count = scene.train.size();
        if (!count) throw std::invalid_argument("empty training split");
        const auto pixels = scene.local.size(0);
        const auto opts = scene.local.options();
        // All views share one intrinsic camera (index zero) and its local rays.
        real.offsets = at::arange(count + 1, opts.dtype(at::kLong)).mul_(pixels);
        real.cameras = at::zeros({count}, opts.dtype(at::kInt));
        radius = at::full({1}, scene.radius, opts);
        real.colors = at::empty({count * pixels, 3}, opts.dtype(at::kByte));
        Tensors host_poses;
        host_poses.reserve(count);
        for (const auto& view : scene.train) host_poses.push_back(view.pose);
        const auto train = at::stack(host_poses);
        real.poses = train.to(scene.local.device());
        if (augment) {
            const auto banks = novel_poses(train).to(scene.local.device());
            const auto views = banks.size(1);
            // The sampler uses the color pool length as its pixel domain. Discard its RGB on novel rays.
            const auto offsets = real.offsets.narrow(0, 0, views + 1);
            const auto cameras = real.cameras.narrow(0, 0, views);
            const auto colors = real.colors.narrow(0, 0, views * pixels);
            novel.reserve(banks.size(0));
            for (auto& poses : banks.unbind(0))
                novel.push_back({offsets, cameras, std::move(poses), colors});
        }
        for (int64_t i = 0; i < count; ++i)
            real.colors.narrow(0, i * pixels, pixels).copy_(read_photo(scene.train[i], scene).view({pixels, 3}));
    }
};

Tensor tile_map(const Scene& scene, int tile) {
    const auto centers = pipeline::tile_directions(scene.local, scene.width, scene.height, tile);
    const auto opts = scene.local.options().dtype(at::kLong);
    const auto cols = (scene.width - 1) / tile + 1;
    auto row = at::arange(scene.height, opts).floor_divide_(tile).mul_(cols);
    auto col = at::arange(scene.width, opts).floor_divide_(tile);
    auto indices = row.unsqueeze(1).add(col);
    return centers.index_select(0, indices.view({-1}));
}

optimizer::Adam make_optimizer(const Model& model, const Field& field, pipeline::Training& loss, Tensors& grads) {
    const auto grids = field.tables.size();
    const bool proposals = !field.proposal.empty();
    Tensors params;
    params.reserve(grids + 1 + proposals);
    params.insert(params.end(), field.tables.begin(), field.tables.end());
    if (proposals) params.push_back(model.proposal_params);
    params.push_back(field.params);
    grads.reserve(params.size());
    for (const auto& param : params) grads.push_back(at::zeros_like(param));
    loss.table_grads.assign(grads.begin(), grads.begin() + grids);
    if (proposals) {
        loss.proposal_grads = proposal_views(grads[grids]);
        loss.interlevel = 0.01;
        loss.blurs = {0.03, 0.003};
    }
    loss.params_grad = grads.back();
    loss.padding = 0.001;
    loss.distortion = 0.01;
    loss.distortion_power = -0.25;
    loss.distortion_premult = 10000.0;

    // A final-only field uses the last grid's local offsets and matching scale slice.
    std::vector<std::vector<int64_t>> offsets(model.offsets.end() - grids, model.offsets.end());
    offsets.resize(params.size()); // no regularization or delay for MLP buffers
    const auto& magnitudes = proposals ? model.magnitudes : field.scales.back();
    std::vector<double> scales(params.size(), 1.0);
    scales.back() = config::nerf_mlp_grad_scale;
    constexpr double max_value = config::hash_init_range / config::precondition_scaling;
    return optimizer::Adam(params, grads, scales, offsets, 0.1, max_value, 0.9, 0.99, 1e-15, magnitudes);
}

void center(Tensors& rays, const Field& field, const Warp& warp) {
    std::tie(rays[3], rays[4], rays[5]) = sampling::initialize_rays_wrapper(
        -1, rays[1], field.degree, field.samples.front(), warp);
}

struct TeacherBlend {
    Tensor black, pixels, rgb, alpha, no_depth;

    TeacherBlend(int batch, const at::TensorOptions& opts)
        : black(at::zeros({3}, opts)), pixels(at::arange(batch, opts.dtype(at::kLong))),
          rgb(at::empty({batch, 3}, opts)), alpha(at::empty({batch, 1}, opts)), no_depth(at::empty({0}, opts)) {}

    void render(const pipeline::Predictions& prediction, const Tensor& directions, int64_t seed) {
        sampling::composite_final_wrapper(prediction.first, prediction.second, directions, black, pixels,
                                          rgb, alpha, no_depth, false);
        // Match train_final's three random::background draws per ray, even for centered quadrature.
        constexpr int64_t background_stream = 1;
        auto background = sampling::sample_uniforms_wrapper(seed, background_stream, rgb.numel()).view_as(rgb);
        rgb.addcmul_(background, alpha.neg_().add_(1).clamp_min_(0));
    }
};

} // namespace

double train(Model& model, const Scene& scene, const TrainOptions& options, Model* teacher) {
    if (options.batch <= 0 || options.period <= 0 || options.phases.empty())
        throw std::invalid_argument("training requires a positive batch, grid period and at least one phase");
    if (!(options.fraction >= 0 && options.fraction <= 1) || !std::isfinite(options.strength) || options.strength < 0)
        throw std::invalid_argument("invalid teacher fraction or transport strength");
    if (options.novel_every < 0)
        throw std::invalid_argument("novel batch interval must be nonnegative");
    const bool fit = options.fit_tile != 0;
    if (options.fit_tile < 0 || options.fit_tile > 8 || (fit && options.strength != 0))
        throw std::invalid_argument("tile fitting requires a tile size in [1, 8] and zero transport strength");
    if (!(options.hazard_weight >= 0 && options.hazard_weight <= 1) ||
        (options.hazard_weight > 0 && (!fit || options.fraction == 0)))
        throw std::invalid_argument("--hazard-weight must be in [0, 1] and requires --fit-tile and positive --teacher-fraction");
    const int high_samples = model.field.samples.back();
    if (options.alternate_samples && (!fit || options.alternate_samples < 2 || options.alternate_samples >= high_samples))
        throw std::invalid_argument("--alternate-samples requires --fit-tile and a count in [2, final samples)");
    const bool teacher_rgb = options.fraction > 0 || options.novel_every > 0;
    const bool need_reference = options.strength > 0 || options.hazard_weight > 0;
    if ((teacher_rgb || need_reference) && (!teacher || teacher == &model))
        throw std::invalid_argument("teacher RGB, novel batches and transport require a separate teacher");
    if (model.step < 0) throw std::invalid_argument("negative training step");
    const bool from_scratch = model.step == 0;
    int64_t end_step = model.step;
    for (const auto& [steps, lr] : options.phases) {
        if (steps <= 0 || !std::isfinite(lr) || lr <= 0 || end_step > (std::numeric_limits<int64_t>::max)() - steps)
            throw std::invalid_argument("invalid training phase");
        end_step += steps;
    }

    std::optional<TeacherBlend> blend;
    if (!teacher_rgb && !need_reference) teacher = nullptr;
    if (teacher) {
        teacher->pack();
        if (teacher_rgb) blend.emplace(options.batch, scene.local.options());
    }
    auto& field = model.field;
    field.packed = Tensor{};
    field.view_weights.reset();
    field.packed_grid.reset();
    const RayPool pool(scene, options.novel_every > 0);
    const auto camera_offsets = pool.real.offsets.narrow(0, 0, 2);
    Field radiance{};
    Tensor tile_local, initial_s, initial_t, teacher_s, teacher_t;
    if (fit) {
        radiance.grids = {field.grids.back()};
        radiance.mlp = field.mlp;
        radiance.samples = {field.samples.back()};
        radiance.degree = field.degree;
        radiance.tables = {field.tables.back()};
        radiance.scales = {field.scales.back()};
        radiance.params = field.params;
        // proposal_distances validates the packed dtype and device but never runs the final MLP.
        field.packed = at::empty({0}, scene.local.options().dtype(at::kHalf));
        if (options.fit_tile > 1) tile_local = tile_map(scene, options.fit_tile);
        // Centered initial knots are direction-independent. Keep the per-ray encoding from generation.
        auto initial_knots = [&](int samples, Tensor& s, Tensor& t) {
            std::tie(std::ignore, s, t) = sampling::initialize_rays_wrapper(
                -1, scene.local.narrow(0, 0, 1), field.degree, samples, scene.warp);
            s = s.expand({options.batch, -1}).contiguous();
            t = t.expand({options.batch, -1}).contiguous();
        };
        initial_knots(field.samples.front(), initial_s, initial_t);
        if (teacher && teacher->field.degree == field.degree && teacher->field.samples.front() != field.samples.front())
            initial_knots(teacher->field.samples.front(), teacher_s, teacher_t);
    }
    pipeline::Training loss{};
    loss.hazard_weight = options.hazard_weight;
    Tensors grads;
    auto adam = make_optimizer(model, fit ? radiance : field, loss, grads);
    auto accumulate = [&](int64_t seed) {
        const auto interval = options.novel_every;
        const bool novel = interval && seed % interval == interval - 1;
        if (options.alternate_samples) {
            // Balance real and novel batches separately. Flip parity each tour of the
            // even-sized novel pool so every camera bank sees both sample counts.
            const auto prior_novel = interval ? seed / interval : 0;
            const auto ordinal = novel ? prior_novel : seed - prior_novel;
            const auto tour = novel ? prior_novel / pool.novel.size() : 0;
            const int samples = ((ordinal ^ tour) & 1) ? options.alternate_samples : high_samples;
            field.samples.back() = radiance.samples.back() = samples;
        }
        // Advance by novel-batch ordinal, even when the interval divides the bank count.
        const auto& views = novel ? pool.novel[(seed / interval) % pool.novel.size()] : pool.real;
        Tensor target, tile_directions;
        Tensors rays;
        if (fit) {
            rays = sampling::generate_fit_rays_wrapper(seed, options.batch, views.offsets, views.cameras, camera_offsets,
                scene.local, views.poses, pool.radius, views.colors, field.degree, tile_local, !novel);
            target = std::move(rays[4]);
            tile_directions = std::move(rays[5]);
            rays[4] = teacher_s.defined() ? teacher_s : initial_s;
            rays[5] = teacher_t.defined() ? teacher_t : initial_t;
        } else {
            rays = sampling::generate_rays_wrapper(seed, options.batch, views.offsets, views.cameras, camera_offsets,
                scene.local, views.poses, pool.radius, views.colors, field.degree, field.samples.front(), scene.warp);
            if (!novel) target = std::move(rays[3]);
            rays.erase(rays.begin() + 3);
            if (options.centered) center(rays, field, scene.warp);
        }
        std::optional<pipeline::Predictions> supervision;
        const bool need_rgb = novel || options.fraction > 0;
        if (need_rgb || need_reference) {
            auto& guide = teacher->field;
            const bool shared = guide.degree == field.degree &&
                                (fit || (options.centered && guide.samples.front() == field.samples.front()));
            Tensors centered;
            if (!shared) {
                centered = {rays[0], rays[1], rays[2], Tensor{}, Tensor{}, Tensor{}};
                center(centered, guide, scene.warp);
            }
            auto prediction = pipeline::evaluate(guide, shared ? rays : centered, scene.warp);
            if (need_rgb) {
                blend->render(prediction, rays[1], seed);
                if (novel) target = blend->rgb;
                else target.lerp_(blend->rgb, options.fraction);
            }
            if (need_reference) supervision.emplace(std::move(prediction));
        }
        const auto* reference = supervision ? &*supervision : nullptr;
        if (fit) {
            if (teacher_s.defined()) {
                rays[4] = initial_s;
                rays[5] = initial_t;
            }
            // Frozen proposals use direction geometry only; keep the real encoding for the final MLP.
            if (tile_directions.defined()) std::swap(rays[1], tile_directions);
            std::tie(rays[4], rays[5]) = pipeline::proposal_distances(field, rays, scene.warp);
            if (tile_directions.defined()) rays[1] = std::move(tile_directions);
            pipeline::gradients(radiance, loss, rays, scene.warp, target, seed, 1.0, false, reference, 0.0, true);
            return;
        }
        // Schlick bias over the entire fresh run; fine-tuning starts fully annealed.
        const double progress = from_scratch ? static_cast<double>(seed) / end_step : 1.0;
        const double anneal = 10.0 * progress / (9.0 * progress + 1.0);
        pipeline::gradients(field, loss, rays, scene.warp, target, seed, anneal, false,
                            reference, options.strength, options.centered);
    };

    // Compile lazy grid kernels and initialize GEMMs without advancing Adam or the checkpoint seed.
    // Warm teacher RGB on the last scheduled novel batch, if this run has one.
    auto warmup_step = end_step;
    if (options.novel_every && options.fraction == 0)
        warmup_step = (std::max)(model.step, end_step - end_step % options.novel_every - 1);
    accumulate(warmup_step);
    for (auto& grad : grads) grad.zero_();
    const auto stream = c10::cuda::getCurrentCUDAStream();
    stream.synchronize();
    const auto start = std::chrono::steady_clock::now();
    for (const auto& [steps, lr] : options.phases) {
        for (int i = 0; i < steps; ++i) {
            accumulate(model.step);
            // Flush partial windows at the rate that produced their gradients.
            adam.step(lr, i + 1 == steps || adam.pending_grid_steps() >= options.period - 1);
            ++model.step;
        }
    }
    stream.synchronize();
    if (options.alternate_samples) field.samples.back() = high_samples;
    if (fit) field.packed = Tensor{};
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
} // namespace zipnerf::app
