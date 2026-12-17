#include "field.h"
#include "sampling_api.h"
#include "stages.h"

namespace zipnerf::pipeline {

Tensor gradients(Field& field, const Training& train, const Tensors& rays, const Warp& warp, const Tensor& target,
                 int64_t seed, double anneal, bool sums, const Predictions* teacher, double strength, bool centered) {
    TORCH_CHECK(rays.size() == 6 && target.dim() == 2 && target.size(0) == rays[0].size(0) && target.size(1) == 3 &&
                target.device() == field.params.device(), "Expected one RGB target per training ray");
    TORCH_CHECK(train.table_grads.size() == field.grids.size() && train.proposal_grads.size() == field.proposal.size(),
                "Training gradients do not match the field");
    // Only the integration pattern is centered; the background still shares the teacher's seed.
    const int64_t pattern_seed = centered ? -1 : seed;
    auto state = forward_train(field, rays, warp, pattern_seed, anneal);
    // Split off the final intervals. The remaining vectors describe precisely
    // the proposal levels used by both the regular loss and teacher transport.
    auto sdist = std::move(state.sdist.back()), tdist = std::move(state.tdist.back());
    state.sdist.pop_back();
    state.tdist.pop_back();
    Tensor output_grad, loss_sums, features_grad;
    Tensors raw_grads;
    {
        Stage stage("train_final");
        std::tie(output_grad, raw_grads, loss_sums) = sampling::train_final_wrapper(
            state.outputs, sdist, tdist, state.raw, state.sdist, state.tdist, state.weights, rays[1], seed, target,
            train.padding, std::vector<double>(state.raw.size(), train.interlevel), train.blurs, train.distortion,
            train.distortion_power, train.distortion_premult, sums);
    }
    if (teacher && train.hazard_weight > 0) {
        StagePrefix role("teacher.");
        Stage stage("hazards");
        supervise_hazards({state.outputs, tdist}, *teacher, rays[1], output_grad, train.hazard_weight);
    }
    if (teacher && strength != 0) {
        StagePrefix role("teacher.");
        Stage stage("transport");
        transport(state.raw, state.sdist, state.tdist, state.weights, rays[1], raw_grads,
                  teacher->first, teacher->second, strength);
    }
    {
        Stage stage("nerf.mlp.backward");
        Tensor params_grad = train.params_grad;
        features_grad = field.mlp->backward(output_grad, state.features, state.packed, state.context, field.params, params_grad);
    }
    {
        Stage stage("nerf.grid.backward");
        Tensor table_grad = train.table_grads.back();
        field.grids.back()->backward(rays[0], rays[1], rays[2], tdist, pattern_seed, features_grad, table_grad);
    }
    for (size_t i = 0; i < state.raw.size(); ++i) {
        Stage stage(Stage::active() ? "proposal" + std::to_string(i) + ".backward_mlp" : std::string{});
        const auto& p = field.proposal[i];
        const auto& g = train.proposal_grads[i];
        Tensor table_grad = train.table_grads[i], dw0 = g[0], db0 = g[1], dw1 = g[2], db1 = g[3];
        field.grids[i]->backward_mlp(rays[0], rays[1], rays[2], state.tdist[i], pattern_seed, state.proposal_features[i],
                                     raw_grads[i], p[0], p[1], p[2], table_grad, dw0, db0, dw1, db1);
    }
    return loss_sums;
}

} // namespace zipnerf::pipeline
