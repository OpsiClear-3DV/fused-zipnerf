#include "bridge.h"
#include "sampling_api.h"
#include "stages.h"
#include "zipnerf_config.h"

namespace zipnerf::pipeline {

NB_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace nb::literals;
    using featurization::Featurizer;
    using mlp::NerfMlp;
    using optimizer::Adam;

    // Preserve Torch's Python exception types (including CUDA OOM). Other
    // exceptions continue through nanobind's standard translators.
    nb::register_exception_translator([](const std::exception_ptr& error, void*) {
        try {
            std::rethrow_exception(error);
        } catch (const c10::Error&) {
            torch::translate_exception_to_python(error);
        }
    });

    m.attr("grid_max_value") = config::hash_init_range / config::precondition_scaling;
    m.attr("nerf_mlp_grad_scale") = config::nerf_mlp_grad_scale;
    m.def("set_rtc_dirs", &featurization::set_rtc_dirs);
    nb::class_<Featurizer>(m, "Featurizer")
        .def(nb::init<int, const std::vector<int64_t>&, const std::vector<int64_t>&, int, int, int>(),
             "level"_a, "level_sizes"_a, "level_entries"_a, "n_features"_a, "mlp_width"_a, "quadrature"_a = 6)
        .def_prop_rw("vectorized_forward", &Featurizer::vectorized_forward, &Featurizer::set_vectorized_forward)
        .def("forward", &Featurizer::forward, "origins"_a, "directions"_a, "radii"_a, "tdist"_a,
             "pattern_seed"_a, "interleave"_a, "table"_a, "scale_magnitudes"_a, "w0"_a, "b0"_a, "w1"_a, "b1"_a,
             "raw_density"_a, "features_float"_a, "features_half"_a, "encoded_directions"_a, "nerf_inputs"_a,
             "tensor_proposals"_a = false)
        .def("backward", &Featurizer::backward)
        .def("backward_mlp", &Featurizer::backward_mlp);
    m.def("nerf_mlp_parameters", &mlp::nerf_mlp_parameters);
    nb::class_<NerfMlp>(m, "NerfMlp")
        .def(nb::init<int64_t, int64_t, int64_t, int64_t, int64_t>())
        .def_prop_ro("n_features", &NerfMlp::n_features)
        .def_prop_ro("n_inputs", &NerfMlp::n_inputs)
        .def_prop_rw("fused_inference", &NerfMlp::fused_inference, &NerfMlp::set_fused_inference)
        .def_prop_rw("ray_input_inference", &NerfMlp::ray_input_inference, &NerfMlp::set_ray_input_inference)
        .def("can_forward_rays", &NerfMlp::can_forward_rays)
        .def("pack", &NerfMlp::pack)
        .def("pack_view_weights", &NerfMlp::pack_view_weights, "packed"_a)
        .def("forward", &NerfMlp::forward, "features"_a, "inputs"_a, "packed"_a, "training"_a,
             "n_intervals"_a = 0, "view_weights"_a.none() = nb::none())
        .def("backward", &NerfMlp::backward);
    nb::class_<Adam>(m, "Adam")
        .def(nb::init<const Tensors&, const Tensors&, const std::vector<double>&,
                      const std::vector<std::vector<int64_t>>&, double, double, double, double, double, Tensor>())
        .def("step", &Adam::step, "lr"_a, "update_grid"_a = true)
        .def("regularization", &Adam::regularization);

    m.def("generate_rays", &sampling::generate_rays_wrapper);
    m.def("view_rays", &sampling::view_rays_wrapper);
    m.def("view_rays_cached", &sampling::view_rays_cached_wrapper);
    m.def("resample_inference", &sampling::resample_inference_wrapper,
          "raw_density"_a, "sdist"_a, "tdist"_a, "directions"_a, "n_samples"_a, "ray_warp"_a,
          "power"_a = 1.0, "refinement"_a = 0);
    m.def("initialize_rays", &sampling::initialize_rays_wrapper);
    m.def("sample_uniforms", &sampling::sample_uniforms_wrapper);
    m.def("composite_and_resample", &sampling::composite_and_resample_wrapper,
          "raw_density"_a, "sdist"_a, "tdist"_a, "directions"_a, "anneal"_a, "n_samples"_a,
          "seed"_a, "next_level"_a, "ray_warp"_a, "power"_a = 1.0, "refinement"_a = 0);
    m.def("train_final", &sampling::train_final_wrapper);
    m.def("composite_final", &sampling::composite_final_wrapper);

    bind_model(m);
    bind_render(m);
    bind_train(m);
    m.def("stage_recording", [](bool enabled, bool annotate, bool record_functions) {
        detail::recording = {enabled, annotate, record_functions};
    }, "enabled"_a, "annotate"_a, "record_functions"_a);
    m.def("stage_results", []() {
        nb::list result;
        for (const auto& entry : consume_stage_results()) {
            result.append(nb::make_tuple(entry.name, entry.gpu_ms, entry.host_ms));
        }
        return result;
    });
}

} // namespace zipnerf::pipeline
