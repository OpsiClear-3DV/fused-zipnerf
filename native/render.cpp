#include "app.h"
#include "sampling_api.h"

#include <ATen/ops/arange.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/full.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <climits>
#include <optional>
#include <tuple>
#include <utility>

namespace zipnerf::app {
namespace {

Tensor morton_order(const Scene& scene, bool checkerboard) {
    // Interleave each axis separately before broadcasting the full image keys.
    auto spread = [&](int length) {
        auto v = at::arange(length, scene.local.options().dtype(at::kLong));
        auto shift = [&](int bits, int64_t mask) {
            v.bitwise_or_(v.bitwise_left_shift(bits)).bitwise_and_(mask);
        };
        if (length > 65536) shift(16, 0x0000ffff0000ffffLL);
        shift(8, 0x00ff00ff00ff00ffLL);
        shift(4, 0x0f0f0f0f0f0f0f0fLL);
        shift(2, 0x3333333333333333LL);
        shift(1, 0x5555555555555555LL);
        return v;
    };
    auto x = spread(scene.width), y = spread(scene.height);
    if (checkerboard) {
        // Use (x+y) parity as the low bit. Each 2x2 visits TL, TR, BR, BL;
        // clipped pairs still start even, and only the last pixel can be unpaired.
        const auto flip = y.bitwise_and(1);
        return y.bitwise_left_shift_(1).bitwise_or_(flip).unsqueeze(1).bitwise_xor(x).flatten().argsort();
    }
    return y.bitwise_left_shift_(1).unsqueeze(1).bitwise_or(x).flatten().argsort();
}

} // namespace

Renderer::Renderer(Model& source, const Scene& camera, RenderOptions settings)
    : model(source), scene(camera), options(std::move(settings)) {
    const auto& local = scene.local;
    const int64_t count = int64_t(scene.width) * scene.height;
    TORCH_CHECK(scene.width > 0 && scene.height > 0 && count <= INT_MAX / 3 && local.is_cuda() &&
                local.scalar_type() == at::kFloat && local.is_contiguous() && local.dim() == 2 &&
                local.size(0) == count && local.size(1) == 3, "Expected CUDA float32 directions [width*height, 3]");
    TORCH_CHECK(options.batch > 0, "Ray batch size must be positive");
    TORCH_CHECK(options.tile >= 1 && options.tile <= 8, "Proposal tile size must be in [1, 8]");
    TORCH_CHECK(!options.interpolate || options.tile > 1, "Proposal interpolation requires a tile size greater than 1");
    TORCH_CHECK(options.scatter >= 0 && options.scatter <= 1 &&
                (!options.scatter || (options.tile > 1 && !options.interpolate)),
                "Blue noise requires nearest tiled proposals and strength in [0, 1]");
    const auto& field = model.field;
    TORCH_CHECK(!field.samples.empty(), "Expected a nonempty field");
    for (const int n : field.samples) {
        TORCH_CHECK(n >= 2 && n <= 64, "Expected 2 to 64 intervals per level");
    }
    const auto [group, splits, criterion] = options.recurrence;
    TORCH_CHECK(group >= 0 && group <= 32 && (group & (group - 1)) == 0,
                "Recurrent group must be 0, 1, 2, 4, 8, 16 or 32");
    TORCH_CHECK(splits == 2 || splits == 4, "Recurrent splits must be 2 or 4");
    TORCH_CHECK(criterion >= 0 && criterion <= 2, "Recurrent criterion must be 0, 1 or 2");
    TORCH_CHECK(!group || field.samples.back() + splits - 1 <= 64,
                "Recurrent subdivision would exceed 64 final intervals per ray");

    const auto& allocation = options.allocation;
    TORCH_CHECK(!allocation.checkerboard || allocation.low, "--checkerboard requires --allocate");
    TORCH_CHECK(options.refine_stride == 1 || options.refine_stride == 2 || options.refine_stride == 4,
                "Refinement stride must be 1, 2 or 4");
    TORCH_CHECK(options.refine_stride == 1 || options.refine_tiles, "--refine-stride requires --refine-tiles");
    if (options.refine_tiles) {
        TORCH_CHECK(options.refine_tiles > 0 && options.refine_tiles <= (scene.width / 4) * (scene.height / 4),
                    "--refine-tiles must be positive and cannot exceed the number of complete 4x4 patches");
        TORCH_CHECK(allocation.checkerboard && options.teacher, "--refine-tiles requires --checkerboard and --teacher");
        const auto& teacher = options.teacher->field;
        TORCH_CHECK(!teacher.samples.empty(), "Expected a nonempty teacher field");
        for (const int n : teacher.samples) {
            TORCH_CHECK(n >= 2 && n <= 64, "Expected 2 to 64 intervals per teacher level");
        }
    }
    if (allocation.low) {
        TORCH_CHECK(options.tile > 1 && !options.interpolate && !options.scatter && !group,
                    "Sample allocation requires nearest tiled proposals without scatter or recurrence");
        TORCH_CHECK(field.optical.enabled && field.samples.size() > 1,
                    "Sample allocation requires --warp-resample and a proposal level");
        TORCH_CHECK(allocation.low >= 2 && allocation.low < field.samples.back(),
                    "Low sample count must be at least 2 and less than the final sample count");
        TORCH_CHECK(allocation.percent >= 1 && allocation.percent <= 99, "High ray percentage must be in [1, 99]");
        TORCH_CHECK(allocation.metric >= 0 && allocation.metric <= 3, "Allocation metric must be in [0, 3]");
    }
    const auto& edge = options.edge_proposals;
    if (!edge.empty()) {
        TORCH_CHECK(allocation.low, "--edge-proposals requires --allocate");
        TORCH_CHECK(edge.size() == 2 && field.samples.size() == 3, "--edge-proposals requires two proposal levels");
        for (const int n : edge) {
            TORCH_CHECK(n >= 2 && n <= 64, "Expected 2 to 64 intervals per edge proposal level");
        }
    }

    const c10::cuda::CUDAGuard guard(local.device());
    model.pack();
    pixels = morton_order(scene, allocation.checkerboard);
    if (options.scatter > 0) phases = blue_noise_phases(scene, pixels, options.scatter);
    background = at::full({3}, 0.5, local.options());
    // Centered initial intervals are independent of the discarded direction encoding.
    std::tie(std::ignore, initial_s, initial_t) = sampling::initialize_rays_wrapper(
        -1, local.narrow(0, 0, 1), field.degree, field.samples.front(), scene.warp);
    if (!edge.empty()) {
        edge_field.emplace(field);
        edge_field->samples[0] = edge[0];
        edge_field->samples[1] = edge[1];
        if (edge[0] == field.samples.front()) {
            edge_s = initial_s;
            edge_t = initial_t;
        } else {
            std::tie(std::ignore, edge_s, edge_t) = sampling::initialize_rays_wrapper(
                -1, local.narrow(0, 0, 1), field.degree, edge[0], scene.warp);
        }
    }
    if (options.refine_tiles) {
        const auto& teacher = options.teacher->field;
        if (teacher.samples.front() == field.samples.front()) {
            teacher_s = initial_s;
            teacher_t = initial_t;
        } else {
            std::tie(std::ignore, teacher_s, teacher_t) = sampling::initialize_rays_wrapper(
                -1, local.narrow(0, 0, 1), teacher.degree, teacher.samples.front(), scene.warp);
        }
    }
    if (options.tile > 1) {
        tile_local = pipeline::tile_directions(local, scene.width, scene.height, options.tile);
        tile_pixels = at::arange(tile_local.size(0), pixels.options());
        // Expand once per renderer. Any shared edge schedule retains its original single row.
        initial_s = initial_s.expand({tile_pixels.numel(), -1}).contiguous();
        initial_t = initial_t.expand({tile_pixels.numel(), -1}).contiguous();
    }
}

Tensor Renderer::render(const Tensor& cuda_pose) {
    const auto& local = scene.local;
    TORCH_CHECK(cuda_pose.device() == local.device() && cuda_pose.scalar_type() == at::kFloat &&
                cuda_pose.is_contiguous() && cuda_pose.dim() == 2 && cuda_pose.size(0) == 3 && cuda_pose.size(1) == 4,
                "Expected a contiguous CUDA float32 camera pose [3, 4] on the ray device");
    const c10::cuda::CUDAGuard guard(local.device());
    const auto stream = c10::cuda::getCurrentCUDAStream();
    auto& field = model.field;
    cuda_pose.record_stream(stream);
    local.record_stream(stream);
    pixels.record_stream(stream);
    background.record_stream(stream);
    initial_s.record_stream(stream);
    initial_t.record_stream(stream);
    field.packed.record_stream(stream);
    if (field.view_weights) field.view_weights->record_stream(stream);
    if (field.packed_grid) field.packed_grid->record_stream(stream);
    if (edge_field) {
        edge_s.record_stream(stream);
        edge_t.record_stream(stream);
    }

    const auto& allocation = options.allocation;
    std::optional<pipeline::ProposalTiles> tiles, low_tiles;
    if (options.tile > 1) {
        tile_local.record_stream(stream);
        tile_pixels.record_stream(stream);
        if (phases.defined()) phases.record_stream(stream);
        // The centered schedule is fixed; geometry and proposals still depend on the live pose.
        auto centers = sampling::view_rays_geometry_wrapper(tile_pixels, tile_local, cuda_pose, scene.radius, field.degree);
        centers.push_back(initial_s);
        centers.push_back(initial_t);
        if (allocation.low) {
            auto [s, t, low_t] = pipeline::budget_distances(field, centers, scene.warp, allocation.low);
            tiles = pipeline::ProposalTiles{std::move(s), std::move(t), scene.width, scene.height, options.tile, false};
            low_tiles = pipeline::ProposalTiles{{}, std::move(low_t), scene.width, scene.height, options.tile, false};
        } else {
            auto [s, t] = pipeline::proposal_distances(field, centers, scene.warp);
            tiles = pipeline::ProposalTiles{std::move(s), std::move(t), scene.width, scene.height,
                                            options.tile, options.interpolate};
        }
    }

    auto rgb = at::empty({scene.height, scene.width, 3}, local.options());
    auto unused = at::empty({0}, local.options());
    const auto config = options.recurrence;
    auto render_cohort = [&](const Tensor& order, int64_t begin, int64_t end,
                             std::optional<pipeline::ProposalTiles>& proposals) {
        auto& per_ray = edge_field ? *edge_field : field;
        const int64_t intervals = proposals ? proposals->tdist.size(1) - 1 : per_ray.samples.back();
        for (int64_t start = begin; start < end;) {
            auto size = std::min<int64_t>(options.batch, end - start);
            // The split can leave a large cohort one ray short of a fused MLP tile.
            // Run its aligned prefix first, without padding or dropping any rays.
            if (allocation.low && size >= 64 && !field.mlp->can_forward_rays(size * intervals)) {
                const auto prefix = size - size % 64;
                if (field.mlp->can_forward_rays(prefix * intervals)) size = prefix;
            }
            const auto batch = order.narrow(0, start, size);
            Tensors rays;
            pipeline::Predictions base;
            if (proposals) {
                rays = sampling::view_rays_geometry_wrapper(batch, local, cuda_pose, scene.radius, field.degree);
                if (phases.defined()) proposals->phases = phases.narrow(0, start, batch.numel());
                base.second = pipeline::tile_distances(*proposals, batch, scene.warp);
                base.first = pipeline::evaluate_final(field, rays, base.second);
            } else {
                rays = sampling::view_rays_cached_wrapper(batch, local, cuda_pose, scene.radius, per_ray.degree,
                                                          edge_field ? edge_s : initial_s, edge_field ? edge_t : initial_t);
                base = pipeline::evaluate(per_ray, rays, scene.warp);
            }
            if (config.group) {
                auto work = pipeline::select_intervals(rays, base, config);
                work.outputs = pipeline::evaluate_final(field, work.rays, work.edges, true);
                pipeline::composite_recurrent(base, work, config, rays[1], background, batch, rgb, unused, unused, false);
            } else {
                sampling::composite_final_wrapper(base.first, base.second, rays[1], background, batch, rgb, unused, unused, false);
            }
            start += size;
        }
    };
    if (low_tiles) {
        const auto order = pipeline::allocate_pixels(*tiles, pixels, allocation);
        const auto total = order.numel();
        const auto split = allocation.high_rays(total);
        const auto traced = allocation.traced_rays(total);
        // Edge rays use the tile knots only for routing, then resample at the original pixels.
        if (edge_field) tiles.reset();
        render_cohort(order, 0, split, tiles);
        render_cohort(order, split, traced, low_tiles);
        if (traced < total) pipeline::reconstruct_low(rgb, order.narrow(0, traced, total - traced));
    } else {
        render_cohort(pixels, 0, pixels.numel(), tiles);
    }
    if (options.refine_tiles) {
        auto& teacher = options.teacher->field;
        teacher_s.record_stream(stream);
        teacher_t.record_stream(stream);
        teacher.packed.record_stream(stream);
        if (teacher.view_weights) teacher.view_weights->record_stream(stream);
        if (teacher.packed_grid) teacher.packed_grid->record_stream(stream);

        const int stride = options.refine_stride;
        const auto [selected, pilots] = pipeline::junction_pixels(rgb, local, options.refine_tiles, stride);
        const auto total = selected.numel();
        // The resampler uses 32-bit indices for up to 65 edges per ray.
        const auto limit = std::min<int64_t>(options.batch, INT_MAX / 65);
        if (stride == 1) {
            for (int64_t start = 0; start < total; start += limit) {
                const auto batch = selected.narrow(0, start, std::min(limit, total - start));
                auto rays = sampling::view_rays_cached_wrapper(batch, local, cuda_pose, scene.radius, teacher.degree,
                                                              teacher_s, teacher_t);
                auto prediction = pipeline::evaluate(teacher, rays, scene.warp);
                sampling::composite_final_wrapper(prediction.first, prediction.second, rays[1], background,
                                                  batch, rgb, unused, unused, false);
            }
            return rgb;
        }

        // Even pixels are grouped by pilot. Reuse the cached identity indices for each slice.
        const int64_t rays_per_pilot = stride * stride / 2;
        const auto pilot_limit = std::min(tile_pixels.numel(), std::max<int64_t>(1, limit / rays_per_pilot));
        for (int64_t first = 0; first < pilots.size(0); first += pilot_limit) {
            const auto count = std::min(pilot_limit, pilots.size(0) - first);
            auto centers = sampling::view_rays_cached_wrapper(
                tile_pixels.narrow(0, 0, count), pilots.narrow(0, first, count), cuda_pose,
                scene.radius, teacher.degree, teacher_s, teacher_t);
            const auto knots = pipeline::proposal_distances(teacher, centers, scene.warp).second;
            const auto traced = count * rays_per_pilot;
            const auto edges = knots.view({count, 1, -1}).expand({count, rays_per_pilot, -1})
                                    .contiguous().view({traced, -1});
            // A single pilot can cover more rays than the requested batch.
            for (int64_t offset = 0; offset < traced; offset += limit) {
                const auto size = std::min(limit, traced - offset);
                const auto batch = selected.narrow(0, first * rays_per_pilot + offset, size);
                auto rays = sampling::view_rays_geometry_wrapper(batch, local, cuda_pose, scene.radius, teacher.degree);
                const auto depths = edges.narrow(0, offset, size);
                const auto output = pipeline::evaluate_final(teacher, rays, depths);
                sampling::composite_final_wrapper(output, depths, rays[1], background, batch, rgb, unused, unused, false);
            }
        }
        // Odd pixels can depend on even neighbors from another pilot or batch.
        pipeline::reconstruct_low(rgb, selected.narrow(0, total / 2, total / 2));
    }
    return rgb;
}

} // namespace zipnerf::app
