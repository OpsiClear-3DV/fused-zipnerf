#include "bridge.h"
#include "proposal_tiles.h"
#include "recurrent.h"
#include "sampling_api.h"
#include "stages.h"

#include <algorithm>
#include <climits>
#include <ATen/ops/arange.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace zipnerf::pipeline {
namespace {

nb::tuple renderer_operators(nb::handle model) {
    const auto grids = nb::getattr(model, "grids");
    const auto quadrature = nb::cast<std::vector<int>>(model.attr("GRID_QUADRATURE"));
    const auto density = nb::cast<int>(model.attr("MLP_DENSITY_WIDTH"));
    const size_t count = nb::len(grids);
    TORCH_CHECK(count && count == quadrature.size(), "Expected one quadrature rule per grid");
    nb::list operators;
    for (size_t i = 0; i < count; ++i) {
        const auto grid = grids[i];
        // The final density network belongs to the NeRF MLP, not the grid kernel.
        operators.append(featurization::Featurizer(static_cast<int>(i),
            nb::cast<std::vector<int64_t>>(grid.attr("sizes")), nb::cast<std::vector<int64_t>>(grid.attr("level_entries")),
            nb::cast<int>(grid.attr("n_features_per_level")), i + 1 < count ? density : 0, quadrature[i]));
    }
    const auto features = nb::cast<featurization::Featurizer*>(operators[count - 1])->n_output_features();
    return nb::make_tuple(operators, mlp::NerfMlp(features, density, nb::cast<int>(model.attr("MLP_BOTTLENECK_WIDTH")),
        nb::cast<int>(model.attr("MLP_VIEW_WIDTH")), nb::cast<int>(model.attr("DIRECTION_ENCODING_DEGREE"))));
}

Tensor pixel_order(int64_t width, int64_t height, const Tensor& params) {
    // Interleave each axis separately; only materialize the full image for the sort.
    auto spread = [&](int64_t length) {
        auto v = at::arange(length, params.options().dtype(at::kLong));
        auto shift = [&](int bits, int mask) { v.bitwise_or_(v.bitwise_left_shift(bits)).bitwise_and_(mask); };
        shift(8, 0x00ff00ff);
        shift(4, 0x0f0f0f0f);
        shift(2, 0x33333333);
        shift(1, 0x55555555);
        return v;
    };
    auto x = spread(width), y = spread(height);
    return y.bitwise_left_shift_(1).unsqueeze(1).bitwise_or(x).flatten().argsort();
}

auto pack_inference(nb::handle renderer) {
    auto model = nb::getattr(renderer, "model");
    auto* network = nb::cast<mlp::NerfMlp*>(renderer.attr("nerf_mlp"));
    const auto params = nb::cast<Tensor>(model.attr("nerf_mlp_params"));
    const c10::cuda::CUDAGuard guard(params.device());
    Stage stage("nerf.mlp.pack");
    auto packed = network->pack(params);
    auto view = network->pack_view_weights(packed);
    std::optional<Tensor> grid;
    if (nb::cast<bool>(model.attr("FP16_FINAL_GRID"))) {
        grid = nb::cast<Tensor>(model.attr("grids")[-1].attr("table")).detach().to(at::kHalf);
    }
    return std::make_tuple(std::move(packed), std::move(view), std::move(grid));
}

nb::dict render_rays_training(nb::handle renderer, const Tensors& rays, const Warp& warp, const Tensors& scales,
                              int64_t seed, double anneal) {
    auto field = field_view(renderer, false, {}, scales);
    auto state = forward_train(field, rays, warp, seed, anneal);
    nb::list proposals;
    for (size_t i = 0; i < state.raw.size(); ++i) {
        nb::dict proposal;
        proposal["sdist"] = state.sdist[i];
        proposal["tdist"] = state.tdist[i];
        proposal["raw_density"] = state.raw[i];
        proposal["features"] = state.proposal_features[i];
        proposal["weights"] = state.weights[i];
        proposals.append(proposal);
    }
    nb::dict result;
    result["proposals"] = proposals;
    result["sdist"] = state.sdist.back();
    result["tdist"] = state.tdist.back();
    result["features"] = state.features;
    result["nerf_weights"] = state.packed;
    result["nerf_outputs"] = state.outputs;
    result["nerf_context"] = state.context;
    return result;
}

Recurrence recurrence(nb::handle renderer, const Field& field) {
    const Recurrence config{nb::cast<int>(renderer.attr("RECURRENT_GROUP")),
                            nb::cast<int>(renderer.attr("RECURRENT_SPLITS")),
                            nb::cast<int>(renderer.attr("RECURRENT_CRITERION"))};
    const int group = config.group;
    TORCH_CHECK(group >= 0 && group <= 32 && (group & (group - 1)) == 0,
                "ZipNeRF: RECURRENT_GROUP must be 0, 1, 2, 4, 8, 16 or 32");
    TORCH_CHECK(config.splits == 2 || config.splits == 4, "ZipNeRF: RECURRENT_SPLITS must be 2 or 4");
    TORCH_CHECK(config.criterion >= 0 && config.criterion <= 2, "ZipNeRF: RECURRENT_CRITERION must be 0, 1 or 2");
    TORCH_CHECK(!group || static_cast<int64_t>(field.samples.back()) + config.splits - 1 <= 64,
                "ZipNeRF: final intervals + RECURRENT_SPLITS - 1 must not exceed 64");
    return config;
}

Refinement refine(Field& field, const Tensors& rays, const Predictions& base, Recurrence config) {
    Refinement work;
    {
        const Stage stage("recurrent.select");
        work = select_intervals(rays, base, config);
    }
    work.outputs = evaluate_final(field, work.rays, work.edges, true);
    return work;
}

// Only raw predictions and external compositors need a rectangular interval
// array. Regular rendering consumes the compact replacements directly.
Predictions diagnostic_intervals(Field& field, const Tensors& rays, Predictions base, Recurrence config) {
    if (!config.group) return base;
    const auto work = refine(field, rays, base, config);
    const Stage stage("recurrent.expand");
    return expand_intervals(base, work, config);
}

void render_batch(Field& field, const Tensors& rays, const Warp& warp, const Tensor& background, const Tensor& pixels,
                  Tensor& rgb, Tensor& alpha, Tensor& depth, bool median, Recurrence config,
                  const std::optional<ProposalTiles>& tiles = std::nullopt) {
    Predictions base;
    if (tiles) {
        {
            const Stage stage("proposal_tiles.distances");
            base.second = tile_distances(*tiles, pixels, warp);
        }
        base.first = evaluate_final(field, rays, base.second);
    } else {
        base = evaluate(field, rays, warp);
    }
    if (config.group) {
        const auto work = refine(field, rays, base, config);
        const Stage stage("composite_final");
        composite_recurrent(base, work, config, rays[1], background, pixels, rgb, alpha, depth, median);
    } else {
        const Stage stage("composite_final");
        sampling::composite_final_wrapper(base.first, base.second, rays[1], background, pixels, rgb, alpha, depth, median);
    }
}

// The renderer replaces this immutable entry rather than modifying it: a captured
// graph may still read its tensors after a camera or stream change.
struct InitialIntervals {
    c10::cuda::CUDAStream stream;
    int samples;
    Warp warp;
    std::pair<Tensor, Tensor> edges;
};

std::pair<Tensor, Tensor> initial_intervals(nb::handle renderer, const Field& field, const Tensor& pose,
                                            c10::cuda::CUDAStream stream, const Warp& warp) {
    const int samples = field.samples.front();
    auto cached = nb::getattr(renderer, "initial_interval_cache");
    if (!cached.is_none()) {
        const auto& entry = nb::cast<const InitialIntervals&>(cached);
        if (entry.stream == stream && entry.samples == samples && entry.warp == warp) return entry.edges;
    }
    // Only the discarded encoding depends on direction; use a row already on the GPU.
    auto [encoded, s, t] = sampling::initialize_rays_wrapper(
        -1, pose.narrow(0, 0, 1).narrow(1, 0, 3), field.degree, samples, warp);
    cudaStreamCaptureStatus status;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &status));
    // A cold capture records initialization but doesn't execute it until replay.
    if (status == cudaStreamCaptureStatusNone) {
        renderer.attr("initial_interval_cache") = InitialIntervals{stream, samples, warp, {s, t}};
    }
    return {std::move(s), std::move(t)};
}

nb::dict render_image(nb::handle renderer, const Tensor& order, const Tensor& local, const Tensor& pose, double radius,
                      const Warp& warp, const Tensor& background, int64_t width, int64_t height, int64_t batch_size,
                      bool extras, bool median, bool chw) {
    const int64_t count = order.numel();
    TORCH_CHECK(batch_size > 0 && count == width * height && local.size(0) == count, "Invalid image or ray batch size");
    const c10::cuda::CUDAGuard guard(local.device());
    auto field = field_view(renderer, true);
    const auto config = recurrence(renderer, field);
    const int stride = nb::cast<int>(renderer.attr("PROPOSAL_TILE"));
    TORCH_CHECK(stride >= 1 && stride <= 8, "ZipNeRF: PROPOSAL_TILE must be in [1, 8]");
    const auto stream = c10::cuda::getCurrentCUDAStream();
    // Cached inputs can originate on another stream. Do not recycle them while
    // in-flight kernels still read them, even when retiring a camera or graph.
    order.record_stream(stream);
    local.record_stream(stream);
    background.record_stream(stream);
    field.packed.record_stream(stream);
    if (field.view_weights) field.view_weights->record_stream(stream);
    if (field.packed_grid) field.packed_grid->record_stream(stream);
    auto [s, t] = initial_intervals(renderer, field, pose, stream, warp);
    std::optional<ProposalTiles> tiles;
    if (stride > 1) {
        TORCH_CHECK(width > 0 && height > 0 && width <= INT_MAX && height <= INT_MAX,
                    "ZipNeRF: invalid proposal tile dimensions");
        const int w = static_cast<int>(width), h = static_cast<int>(height);
        const bool interpolate = nb::cast<bool>(renderer.attr("INTERPOLATE_PROPOSALS"));
        // These distributions depend on the live pose, even on graph replay.
        Tensors centers;
        {
            const Stage stage("proposal_tiles.rays");
            const auto directions = tile_directions(local, w, h, stride);
            const auto ids = at::arange(directions.size(0), local.options().dtype(at::kLong));
            centers = sampling::view_rays_cached_wrapper(ids, directions, pose, radius, field.degree, s, t);
        }
        auto [sdist, tdist] = proposal_distances(field, centers, warp);
        tiles = ProposalTiles{std::move(sdist), std::move(tdist), w, h, stride, interpolate};
    }
    auto rgb = at::empty({count, 3}, local.options());
    auto alpha = extras ? at::empty({count, 1}, local.options()) : at::empty({0}, local.options());
    auto depth = extras ? at::empty_like(alpha) : alpha;

    for (int64_t start = 0; start < count; start += batch_size) {
        auto pixels = order.narrow(0, start, std::min(batch_size, count - start));
        Tensors rays;
        {
            Stage stage("view_rays");
            rays = tiles ? sampling::view_rays_geometry_wrapper(pixels, local, pose, radius, field.degree)
                         : sampling::view_rays_cached_wrapper(pixels, local, pose, radius, field.degree, s, t);
        }
        render_batch(field, rays, warp, background, pixels, rgb, alpha, depth, median, config, tiles);
    }
    auto image = [&](const Tensor& flat) {
        auto view = flat.view({height, width, flat.size(1)});
        return chw ? view.permute({2, 0, 1}) : view;
    };
    nb::dict outputs;
    outputs["rgb"] = image(rgb);
    if (extras) {
        outputs["alpha"] = image(alpha);
        outputs["depth"] = image(depth);
    }
    return outputs;
}

nb::dict render_colors(const nb::dict& outputs) {
    const auto rgb = nb::cast<Tensor>(outputs["rgb"]);
    nb::dict colors;
    colors["rgb"] = rgb.clamp(0.0, 1.0);
    if (outputs.contains("alpha")) colors["alpha"] = nb::cast<Tensor>(outputs["alpha"]).expand_as(rgb);
    return colors;
}

} // namespace

Field field_view(nb::handle renderer, bool inference, const Tensor& packed, const Tensors& scales) {
    Field f{};
    auto model = nb::getattr(renderer, "model");
    auto grids = nb::getattr(model, "grids");
    auto ops = nb::getattr(renderer, "featurizers");
    f.samples = nb::cast<std::vector<int>>(model.attr("N_SAMPLES"));
    f.powers = nb::cast<std::vector<double>>(model.attr("PROPOSAL_POWERS"));
    f.refinement = nb::cast<int>(model.attr("SPARSE_REFINEMENT"));
    f.degree = nb::cast<int>(model.attr("DIRECTION_ENCODING_DEGREE"));
    const size_t n = f.samples.size();
    TORCH_CHECK(n > 0 && nb::len(grids) == n && nb::len(ops) == n && f.powers.size() == n - 1,
                "Each grid requires a sample count and each proposal requires a power");
    TORCH_CHECK(scales.empty() || scales.size() == n, "Wrong number of grid scale tensors");
    f.params = nb::cast<Tensor>(model.attr("nerf_mlp_params"));
    f.mlp = nb::cast<mlp::NerfMlp*>(renderer.attr("nerf_mlp"));
    const auto proposal = nb::cast<Tensor>(model.attr("proposal_mlp_params"));
    const auto magnitudes = nb::cast<Tensor>(model.attr("scale_magnitudes"));
    int64_t offset = 0;
    f.grids.reserve(n);
    f.tables.reserve(n);
    f.scales.reserve(n);
    f.proposal.reserve(n - 1);
    for (size_t i = 0; i < n; ++i) {
        const auto grid = grids[i];
        f.grids.push_back(nb::cast<featurization::Featurizer*>(ops[i]));
        const auto levels = nb::cast<int64_t>(grid.attr("n_levels"));
        const auto features = nb::cast<int64_t>(grid.attr("n_features_per_level"));
        const auto entries = nb::cast<int64_t>(grid.attr("offsets")[levels]);
        auto table = nb::cast<Tensor>(grid.attr("table"));
        auto scale = scales.empty() ? magnitudes.narrow(0, offset, levels) : scales[i];
        TORCH_CHECK(table.dim() == 2 && table.size(0) == entries && table.size(1) == features &&
                    scale.numel() == levels && f.grids.back()->n_output_features() == levels * (features + 1),
                    "Grid parameters disagree with level layout at stage ", i);
        f.tables.emplace_back(std::move(table));
        f.scales.emplace_back(std::move(scale));
        offset += levels;
        if (i + 1 < n) f.proposal.emplace_back(proposal_mlp(model, static_cast<int>(i), proposal));
    }
    if (inference) {
        f.tensor_proposals = nb::cast<bool>(nb::getattr(renderer, "TENSOR_PROPOSALS", nb::bool_(false)));
        auto cached = nb::cast<std::optional<Tensor>>(renderer.attr("packed_weights"));
        TORCH_CHECK(packed.defined() || cached, "Pack the renderer before inference");
        f.packed = packed.defined() ? packed : *cached;
        if (cached && f.packed.is_same(*cached))
            f.view_weights = nb::cast<std::optional<Tensor>>(renderer.attr("packed_view_weights"));
        f.packed_grid = nb::cast<std::optional<Tensor>>(renderer.attr("packed_final_grid"));
    }
    return f;
}

void bind_render(nb::module_& m) {
    nb::class_<InitialIntervals>(m, "_InitialIntervals");
    m.def("renderer_operators", &renderer_operators);
    m.def("pixel_order", &pixel_order);
    m.def("pack_inference", &pack_inference);
    m.def("render_rays_training", &render_rays_training);
    m.def("evaluate_rays_inference", [](nb::handle renderer, const Tensors& rays, const Warp& warp,
                                        const Tensors& scales, const Tensor& packed) {
        auto field = field_view(renderer, true, packed, scales);
        const c10::cuda::CUDAGuard guard(field.packed.device());
        const auto config = recurrence(renderer, field);
        return diagnostic_intervals(field, rays, evaluate(field, rays, warp), config);
    });
    m.def("render_rays_inference", [](nb::handle renderer, const Tensors& rays, const Warp& warp, const Tensor& background,
                                      const Tensors& scales, const Tensor& packed, const Tensor& pixels, Tensor rgb,
                                      Tensor alpha, Tensor depth, bool median) {
        auto field = field_view(renderer, true, packed, scales);
        const c10::cuda::CUDAGuard guard(field.packed.device());
        render_batch(field, rays, warp, background, pixels, rgb, alpha, depth, median, recurrence(renderer, field));
    });
    m.def("render_image", &render_image);
    m.def("render_colors", &render_colors);
}
} // namespace zipnerf::pipeline
