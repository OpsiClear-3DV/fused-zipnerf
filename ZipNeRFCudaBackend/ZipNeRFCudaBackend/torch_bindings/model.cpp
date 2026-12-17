#include "bridge.h"
#include "sampling_api.h"
#include "zipnerf_config.h"

#include <ATen/core/grad_mode.h>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>

namespace zipnerf::pipeline {
namespace {
using Shape = std::vector<int64_t>;
constexpr double grid_max = config::hash_init_range / config::precondition_scaling;

// Keep the ladder in float32, including the power and the step below the asymptote.
// Coefficients are rounded only after evaluating their ratios in double precision.
auto ray_warp(double near_plane, double far_plane, double p, double premult) {
    const auto fn = [=](double distance) {
        const float x = static_cast<float>(distance) * static_cast<float>(premult);
        const float base = std::abs(x) / static_cast<float>(std::abs(p - 1.0)) + 1.0f;
        const float y = static_cast<float>(std::abs(p - 1.0) / p) * (std::pow(base, static_cast<float>(p)) - 1.0f);
        return std::copysign(y, x);
    };
    const float y_max = p < 0.0 ? std::nextafter(static_cast<float>((p - 1.0) / p), 0.0f)
                                : std::numeric_limits<float>::infinity();
    return std::make_tuple(near_plane, far_plane, fn(near_plane), fn(far_plane), p, premult, y_max);
}

int64_t next_multiple(int64_t value, int64_t multiple) {
    if (multiple <= 0) throw nb::value_error("multiple must be positive");
    return (value + multiple - 1) / multiple * multiple;
}

// Python supplies an empty table to inherit the framework's default device and dtype.
auto initialize_grid(Tensor table, int levels, int features, int log2_size, int base_resolution, double scale) {
    if (levels <= 0 || features <= 0 || log2_size < 0 || log2_size >= 63)
        throw nb::value_error("Invalid ZipNeRF hash grid dimensions");
    const int64_t capacity = int64_t{1} << log2_size;
    Shape sizes(levels), entries(levels), offsets(levels + 1);
    for (int level = 0; level < levels; ++level) {
        // Python round() uses ties to even. Cap before cubing very fine resolutions.
        const double resolution = std::nearbyint(base_resolution * std::pow(scale, static_cast<double>(level)));
        if (!(resolution >= 1 && resolution <= std::numeric_limits<int>::max()))
            throw nb::value_error("Invalid ZipNeRF hash grid resolution");
        const int64_t side = sizes[level] = static_cast<int64_t>(resolution);
        entries[level] = side > capacity / side / side ? capacity : side * side * side;
        offsets[level + 1] = offsets[level] + entries[level];
    }
    table.resize_({offsets.back(), features}).uniform_(-grid_max, grid_max);
    return std::make_tuple(std::move(sizes), std::move(entries), std::move(offsets), levels * (features + 1));
}

void append_magnitudes(Tensors& values, const Tensor& table, const Shape& entries) {
    int64_t offset = 0;
    for (const auto count : entries) {
        values.push_back(table.narrow(0, offset, count).square().mean().add_(grid_max * grid_max).sqrt_());
        offset += count;
    }
}

Tensor scale_feature_magnitudes(const Tensor& table, const Shape& entries) {
    at::NoGradGuard guard;
    Tensors values;
    values.reserve(entries.size());
    append_magnitudes(values, table, entries);
    return torch::stack(values);
}

void he_uniform(Tensor weight, int64_t fan_in) {
    const double bound = std::sqrt(6.0 / fan_in);
    weight.narrow(1, 0, fan_in).uniform_(-bound, bound);
}

struct Parameter {
    std::string name;
    Shape shape;
    int64_t offset, count, fan_in;

    Tensor view(const Tensor& buffer) const {
        return buffer.narrow(0, offset, count).view(shape);
    }
};

struct FlatParameterLayout {
    std::vector<Parameter> parameters;
    int64_t size = 0;

    void add(std::string name, Shape shape, int64_t fan_in = 0) {
        const auto count = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>());
        parameters.push_back({std::move(name), std::move(shape), size, count, fan_in});
        size += count;
    }

    // Expose the original ordered name -> (offset, shape) API for checkpoint tools.
    nb::dict entries() const {
        nb::dict result;
        for (const auto& param : parameters)
            result[param.name.c_str()] = nb::make_tuple(param.offset, nb::tuple(nb::cast(param.shape)));
        return result;
    }

    Tensor view(const Tensor& buffer, const std::string& name) const {
        for (const auto& param : parameters)
            if (param.name == name) return param.view(buffer);
        throw nb::key_error(name.c_str());
    }

    Tensor initialize(const torch::TensorOptions& options) const {
        // Optimizer lanes, biases and unused input columns all start at zero.
        auto buffer = torch::zeros({next_multiple(size, 4)}, options);
        for (const auto& param : parameters) {
            if (!param.fan_in) continue;
            auto weight = param.view(buffer);
            if (weight.dim() == 1) weight = weight.unsqueeze(0);  // proposal output row
            he_uniform(weight, param.fan_in);
        }
        return buffer;
    }
};

void configure_sampling(nb::handle model, nb::handle defaults, size_t n_grids) {
    // Older configurations can change the number of grids without specifying these options.
    auto quadrature = nb::cast<std::vector<int>>(model.attr("GRID_QUADRATURE"));
    if (quadrature == nb::cast<std::vector<int>>(defaults.attr("GRID_QUADRATURE"))) {
        quadrature.assign(n_grids, 6);
        model.attr("GRID_QUADRATURE") = nb::cast(quadrature);
    }
    auto powers = nb::cast<std::vector<double>>(model.attr("PROPOSAL_POWERS"));
    if (powers == nb::cast<std::vector<double>>(defaults.attr("PROPOSAL_POWERS"))) {
        powers.assign(n_grids - 1, 1.0);
        model.attr("PROPOSAL_POWERS") = nb::cast(powers);
    }
    if (powers.size() != n_grids - 1)
        throw nb::value_error("PROPOSAL_POWERS must have one value per proposal grid");
    const nb::object refinement = model.attr("SPARSE_REFINEMENT");
    if (!PyLong_CheckExact(refinement.ptr()))
        throw nb::value_error("SPARSE_REFINEMENT must be an integer in [0, 2]");
    const int passes = nb::cast<int>(refinement);
    if (powers.empty()) sampling::check_resampling(1.0, passes);
    for (double power : powers) sampling::check_resampling(power, passes);
}

auto initialize_model(nb::handle model, nb::handle defaults) {
    at::NoGradGuard guard;
    const nb::object grids = model.attr("grids");
    const auto n_grids = nb::len(grids);
    if (!n_grids) throw nb::value_error("ZipNeRF requires a final grid");
    configure_sampling(model, defaults, n_grids);
    const auto width = nb::cast<int64_t>(model.attr("MLP_DENSITY_WIDTH"));
    FlatParameterLayout proposal, nerf;
    Tensors magnitudes;
    size_t level = 0;
    for (nb::handle grid : grids) {
        append_magnitudes(magnitudes, nb::cast<Tensor>(grid.attr("table")), nb::cast<Shape>(grid.attr("level_entries")));
        const auto inputs = nb::cast<int64_t>(grid.attr("n_output_features"));
        if (level + 1 < n_grids) {
            const auto prefix = std::to_string(level) + ".";
            proposal.add(prefix + "w0", {width, inputs}, inputs);
            proposal.add(prefix + "b0", {width});
            proposal.add(prefix + "w1", {width}, width);
            proposal.add(prefix + "b1", {1});
        } else {
            auto params = mlp::nerf_mlp_parameters(inputs, width, nb::cast<int64_t>(model.attr("MLP_BOTTLENECK_WIDTH")),
                nb::cast<int64_t>(model.attr("MLP_VIEW_WIDTH")), nb::cast<int64_t>(model.attr("DIRECTION_ENCODING_DEGREE")));
            for (auto& [name, shape, fan_in] : params) nerf.add(std::move(name), std::move(shape), fan_in);
        }
        ++level;
    }
    auto scales = torch::stack(magnitudes);
    // Draw after all grids, in proposal order then NeRF layout order, including strided padded rows.
    auto proposal_buffer = proposal.initialize(scales.options());
    auto nerf_buffer = nerf.initialize(scales.options());
    return std::make_tuple(std::move(proposal), std::move(nerf), std::move(proposal_buffer), std::move(nerf_buffer), std::move(scales));
}
} // namespace

Tensors proposal_mlp(nb::handle model, int level, const Tensor& buffer) {
    const auto& layout = nb::cast<const FlatParameterLayout&>(model.attr("proposal_layout"));
    const size_t start = static_cast<size_t>(level) * 4;
    if (start >= layout.parameters.size()) throw nb::index_error("Invalid proposal level");
    Tensors views;
    views.reserve(4);
    for (size_t i = start; i < start + 4; ++i) views.push_back(layout.parameters[i].view(buffer));
    return views;
}

double pixel_radius(double focal_x, double focal_y) {
    return (1.0 / focal_x + 1.0 / focal_y) / std::sqrt(12.0);
}

double schlick_bias(double x, double s) {
    return s * x / ((s - 1.0) * x + 1.0);
}

void bind_model(nb::module_& m) {
    nb::class_<FlatParameterLayout>(m, "FlatParameterLayout")
        .def_prop_ro("entries", &FlatParameterLayout::entries)
        .def_ro("size", &FlatParameterLayout::size)
        .def("view", &FlatParameterLayout::view, nb::arg("buffer"), nb::arg("name"));
    m.def("initialize_grid", &initialize_grid);
    m.def("initialize_model", &initialize_model);
    m.def("level_views", [](const Tensor& buffer, const Shape& sizes) { return buffer.split_with_sizes(sizes); });
    m.def("scale_feature_magnitudes", &scale_feature_magnitudes);
    m.def("proposal_mlp", [](nb::handle model, int level, const Tensor& buffer) {
        auto views = proposal_mlp(model, level, buffer);
        return nb::make_tuple(std::move(views[0]), std::move(views[1]), std::move(views[2]), std::move(views[3]));
    });
    m.def("ray_warp", &ray_warp, nb::arg("near"), nb::arg("far"), nb::arg("p"), nb::arg("premult"));
    m.def("pixel_radius", &pixel_radius, nb::arg("focal_x"), nb::arg("focal_y"));
    m.def("schlick_bias", &schlick_bias, nb::arg("x"), nb::arg("s"));
    m.def("next_multiple", &next_multiple, nb::arg("value"), nb::arg("multiple"));
}
} // namespace zipnerf::pipeline
