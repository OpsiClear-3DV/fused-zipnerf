#include "proposal_tiles.h"
#include "sampling_api.h"
#include "stages.h"
#include "zipnerf_config.h"

#include <c10/cuda/CUDAGuard.h>

#include <climits>
#include <string>
#include <utility>

namespace zipnerf::pipeline {
namespace {

std::string proposal_stage(size_t level, const char* suffix) {
    if (!Stage::active()) return {};
    return "proposal" + std::to_string(level) + suffix;
}

void check_inputs(const Field& field, const Tensors& rays, const Warp& warp, bool training) {
    const auto levels = field.samples.size();
    TORCH_CHECK(levels && field.grids.size() == levels && field.tables.size() == levels && field.scales.size() == levels
                && field.proposal.size() == levels - 1 && field.powers.size() == levels - 1 && field.mlp,
                "ZipNeRF: inconsistent field levels");
    TORCH_CHECK(rays.size() == 6 && rays[0].is_cuda() && rays[0].dim() == 2 && rays[0].size(1) == 3,
                "ZipNeRF: expected six CUDA ray tensors with [N, 3] origins");
    const auto device = rays[0].device();
    const auto count = rays[0].size(0);
    for (size_t i = 0; i < rays.size(); ++i) {
        TORCH_CHECK(rays[i].device() == device && rays[i].is_contiguous()
                    && rays[i].scalar_type() == (i == 3 ? torch::kHalf : torch::kFloat),
                    "ZipNeRF: invalid ray tensor layout or device at index ", i);
    }
    TORCH_CHECK(rays[1].sizes() == rays[0].sizes() && rays[2].numel() == count && field.degree >= 0
                && rays[3].dim() == 2 && rays[3].size(0) == count && rays[3].size(1) == config::direction_block_width(field.degree)
                && rays[4].dim() == 2 && rays[4].size(0) == count && rays[4].size(1) - 1 == field.samples.front()
                && rays[5].sizes() == rays[4].sizes() && warp.size() == 7,
                "ZipNeRF: inconsistent rays, direction encoding, intervals or ray warp");
    for (size_t level = 0; level < levels; ++level) {
        const int64_t intervals = field.samples[level];
        TORCH_CHECK(intervals >= 2 && count <= INT_MAX / (intervals + 1), "ZipNeRF: invalid sample count or ray batch size");
        TORCH_CHECK(field.grids[level] && field.tables[level].device() == device && field.scales[level].device() == device,
                    "ZipNeRF: grid and rays must be on the same device");
        if (level + 1 == levels) break;
        const auto& p = field.proposal[level];
        TORCH_CHECK(p.size() == 4 && p[0].dim() == 2 && p[0].size(0) > 0 && p[0].size(1) == field.grids[level]->n_output_features()
                    && p[1].numel() == p[0].size(0) && p[2].numel() == p[0].size(0) && p[3].numel() == 1,
                    "ZipNeRF: invalid proposal MLP shapes at level ", level);
        for (const auto& param : p) {
            TORCH_CHECK(param.device() == device, "ZipNeRF: proposal and rays must be on the same device");
        }
    }
    if (training) {
        TORCH_CHECK(field.params.device() == device, "ZipNeRF: MLP parameters and rays must be on the same device");
    } else {
        TORCH_CHECK(field.packed.device() == device && field.packed.scalar_type() == torch::kHalf && field.packed.is_contiguous(),
                    "ZipNeRF: expected contiguous packed FP16 weights on the ray device");
    }
}

// Both inference passes use the same packed field. Decide the MLP layout for
// this batch's sample count, which may differ from the original ray batch.
Tensor forward_intervals(Field& field, const Tensors& rays, const Tensor& tdist, Tensor& empty,
                         int64_t seed, TrainingState* state, bool recurrent) {
    const auto intervals = tdist.size(1) - 1;
    const auto n_final = tdist.size(0) * intervals;
    const auto half = tdist.options().dtype(torch::kHalf);
    if (!state && n_final == 0) return torch::empty({0, 8}, half);

    auto features = torch::empty({n_final, field.mlp->n_features()}, half);
    const bool per_ray_inputs = !state && field.mlp->can_forward_rays(n_final);
    const auto& encoded = rays[3];
    Tensor inputs = per_ray_inputs ? encoded : torch::empty({n_final, field.mlp->n_inputs()}, half);
    const auto& table = !state && field.packed_grid ? *field.packed_grid : field.tables.back();
    {
        const Stage stage(recurrent ? "recurrent.grid.forward" : "nerf.grid.forward");
        field.grid_forward(field.samples.size() - 1, rays[0], rays[1], rays[2], tdist, seed, !state, table, field.scales.back(),
                           empty, empty, empty, empty, empty, empty, features,
                           per_ray_inputs ? empty : encoded, per_ray_inputs ? empty : inputs);
    }
    if (state) {
        const Stage stage("nerf.mlp.pack");
        state->packed = field.mlp->pack(field.params);
    }
    Tensor outputs;
    {
        const Stage stage(recurrent ? "recurrent.mlp.forward" : "nerf.mlp.forward");
        if (state) {
            std::tie(outputs, state->context) = field.mlp_forward(features, inputs, state->packed, true);
            state->features = std::move(features);
        } else if (per_ray_inputs) {
            std::tie(outputs, std::ignore) = field.mlp_forward(features, inputs, field.packed, false, intervals, field.view_weights);
        } else {
            std::tie(outputs, std::ignore) = field.mlp_forward(features, inputs, field.packed, false);
        }
    }
    return outputs;
}

// Only training retains proposal activations and interval history for backward.
std::pair<Tensor, Tensor> forward_proposals(Field& field, const Tensors& rays, const Warp& warp, Tensor& empty,
                                            int64_t seed, double anneal, TrainingState* state, SecondarySchedule low = {}) {
    const auto& origins = rays[0];
    const auto& directions = rays[1];
    const auto& radii = rays[2];
    const auto options = origins.options();
    const auto count = origins.size(0);
    const auto last = field.samples.size() - 1;
    if (state) {
        state->sdist.reserve(last + 1);
        state->tdist.reserve(last + 1);
        state->raw.reserve(last);
        state->weights.reserve(last);
        state->proposal_features.reserve(last);
    }

    Tensor sdist = rays[4], tdist = rays[5];
    for (size_t level = 0; level < last; ++level) {
        const auto& p = field.proposal[level];
        const auto samples = field.samples[level];
        auto raw = torch::empty({count, samples}, options);
        auto& features = state ? state->proposal_features.emplace_back(
            torch::empty({count * samples, field.grids[level]->n_output_features()}, options)) : empty;
        {
            const Stage stage(proposal_stage(level, ".forward"));
            field.grid_forward(level, origins, directions, radii, tdist, seed, !state, field.tables[level], field.scales[level],
                               p[0], p[1], p[2], p[3], raw, features, empty, empty, empty);
        }
        const int next = field.samples[level + 1];
        const double power = field.powers[level];
        const int refinement = level + 1 == last ? field.refinement : 0;
        if (state) {
            state->raw.emplace_back(std::move(raw));
            state->sdist.emplace_back(std::move(sdist));
            state->tdist.emplace_back(std::move(tdist));
            const Stage stage(proposal_stage(level, ".resample"));
            std::tie(state->weights.emplace_back(), sdist, tdist) = sampling::composite_and_resample_wrapper(
                state->raw.back(), state->sdist.back(), state->tdist.back(), directions, anneal, next, seed,
                static_cast<int>(level + 1), warp, power, refinement);
        } else {
            const Stage stage(proposal_stage(level, ".resample"));
            if (field.optical.enabled) {
                TORCH_CHECK(power == 1.0 && refinement == 0, "Optical sampling requires unmodified termination weights");
                // Both stages can use the warp scan. Only change quantile placement at the sparse final transition.
                const bool final = level + 1 == last;
                std::tie(sdist, tdist) = resample_optical(raw, sdist, tdist, directions, next, warp,
                    final ? field.optical.blend : 0.0, final ? field.optical.pad : 0.5, final ? low : SecondarySchedule{});
            } else {
                std::tie(sdist, tdist) = sampling::resample_inference_wrapper(raw, sdist, tdist, directions, next, warp, power, refinement);
            }
        }
    }

    return {std::move(sdist), std::move(tdist)};
}

Predictions render(Field& field, const Tensors& rays, const Warp& warp, int64_t seed, double anneal, TrainingState* state) {
    check_inputs(field, rays, warp, state != nullptr);
    const c10::cuda::CUDAGuard guard(rays[0].device());
    auto empty = torch::empty({0}, rays[0].options());
    auto [sdist, tdist] = forward_proposals(field, rays, warp, empty, seed, anneal, state);
    if (state) state->sdist.emplace_back(std::move(sdist));
    auto outputs = forward_intervals(field, rays, tdist, empty, seed, state, false);
    return {std::move(outputs), std::move(tdist)};
}

} // namespace

std::pair<Tensor, Tensor> proposal_distances(Field& field, const Tensors& rays, const Warp& warp) {
    check_inputs(field, rays, warp, false);
    const c10::cuda::CUDAGuard guard(rays[0].device());
    auto empty = torch::empty({0}, rays[0].options());
    return forward_proposals(field, rays, warp, empty, -1, 1.0, nullptr);
}

BudgetTiles budget_distances(Field& field, const Tensors& rays, const Warp& warp, int low) {
    check_inputs(field, rays, warp, false);
    TORCH_CHECK(field.optical.enabled && !field.proposal.empty(), "Budget sampling requires optical proposal resampling");
    const auto high = field.samples.back();
    TORCH_CHECK(low >= 2 && low < high && high <= 64, "Budget sampling requires 2 <= low < high <= 64 intervals");
    const c10::cuda::CUDAGuard guard(rays[0].device());
    auto empty = torch::empty({0}, rays[0].options());
    BudgetTiles result;
    std::tie(result.s, result.t) = forward_proposals(field, rays, warp, empty, -1, 1.0, nullptr, {low, &result.low_t});
    return result;
}

Tensor evaluate_final(Field& field, const Tensors& rays, const Tensor& edges, bool recurrent) {
    auto empty = torch::empty({0}, edges.options());
    return forward_intervals(field, rays, edges, empty, -1, nullptr, recurrent);
}

Predictions evaluate(Field& field, const Tensors& rays, const Warp& warp) {
    return render(field, rays, warp, -1, 1.0, nullptr);
}

TrainingState forward_train(Field& field, const Tensors& rays, const Warp& warp, int64_t seed, double anneal) {
    TrainingState state;
    auto [outputs, tdist] = render(field, rays, warp, seed, anneal, &state);
    state.outputs = std::move(outputs);
    state.tdist.emplace_back(std::move(tdist));
    return state;
}

} // namespace zipnerf::pipeline
