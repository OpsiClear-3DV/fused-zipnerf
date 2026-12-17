#pragma once

#include "field.h"
#include "tensor_caster.h"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace zipnerf::pipeline {
Field field_view(nb::handle renderer, bool inference, const Tensor& packed = {}, const Tensors& scales = {});
Tensors proposal_mlp(nb::handle model, int level, const Tensor& buffer);
double pixel_radius(double focal_x, double focal_y);
double schlick_bias(double x, double s);

void bind_model(nb::module_& m);
void bind_render(nb::module_& m);
void bind_train(nb::module_& m);
} // namespace zipnerf::pipeline
