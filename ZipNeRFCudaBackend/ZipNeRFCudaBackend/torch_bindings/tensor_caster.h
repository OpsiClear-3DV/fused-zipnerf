#pragma once

#include <nanobind/nanobind.h>
#include <torch/csrc/autograd/python_variable.h>

namespace nanobind::detail {

// torch::Tensor aliases at::Tensor. Keep the original TensorImpl (and its
// storage, device and autograd metadata) across the Python boundary.
template <> struct type_caster<at::Tensor> {
    NB_TYPE_CASTER(at::Tensor, const_name("torch.Tensor"))

    bool from_python(handle src, uint8_t, cleanup_list*) noexcept {
        try {
            if (!THPVariable_Check(src.ptr())) return false;
        } catch (const ::python_error&) {
            // A failed isinstance check must not escape a noexcept STL caster.
            PyErr_Clear();
            return false;
        }
        value = THPVariable_Unpack(src.ptr());
        return true;
    }

    static handle from_cpp(at::Tensor src, rv_policy, cleanup_list*) noexcept {
        return THPVariable_Wrap(std::move(src));
    }
};

} // namespace nanobind::detail
