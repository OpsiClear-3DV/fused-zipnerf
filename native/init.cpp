#include "app.h"
#include "zipnerf_config.h"

#include <ATen/ops/dot.h>
#include <c10/util/accumulate.h>
#include <cmath>

namespace zipnerf::app {
namespace {

void he_uniform(const Tensor& weight, int64_t fan_in) {
    const double bound = std::sqrt(6.0 / fan_in);
    weight.narrow(-1, 0, fan_in).uniform_(-bound, bound);
}

} // namespace

Model initialize_model(int width) {
    Model model;
    model.width = width;
    model.quadrature = {6, 6, 6};
    auto& field = model.field;
    field.samples = {64, 64, 32};
    field.powers = {1.0, 1.0};
    field.refinement = 0;
    // With no checkpoint tensors, prepare_model allocates the grids and zeroed MLP buffers.
    prepare_model(model);

    constexpr double grid_max = config::hash_init_range / config::precondition_scaling;
    int64_t scale_index = 0;
    for (size_t grid = 0; grid < field.tables.size(); ++grid) {
        auto& table = field.tables[grid];
        table.uniform_(-grid_max, grid_max);
        const auto flat = table.view({-1});
        const auto& offsets = model.offsets[grid];
        for (size_t i = 1; i < offsets.size(); ++i) {
            const auto values = flat.slice(0, offsets[i - 1], offsets[i]);
            auto scale = model.magnitudes.select(0, scale_index++);
            at::dot_out(scale, values, values).div_(values.numel());
        }
    }
    model.magnitudes.add_(grid_max * grid_max).sqrt_();

    // Draw in layout order, leaving biases, padded columns and optimizer lanes zero.
    for (const auto& proposal : field.proposal) {
        he_uniform(proposal[0], proposal[0].size(1));
        he_uniform(proposal[2], proposal[2].numel());
    }
    const auto features = field.grids.back()->n_output_features();
    int64_t offset = 0;
    for (const auto& [name, shape, fan_in] : mlp::nerf_mlp_parameters(features, 64, 256, width, field.degree)) {
        const auto count = c10::multiply_integers(shape);
        if (fan_in) he_uniform(field.params.narrow(0, offset, count).view(shape), fan_in);
        offset += count;
    }
    return model;
}

} // namespace zipnerf::app
