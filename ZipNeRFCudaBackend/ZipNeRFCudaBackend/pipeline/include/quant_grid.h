#pragma once

#include "field.h"
#include "grid_layout.h"

namespace zipnerf::pipeline {
enum class GridFormat { Default, Int8, Fp4 };

inline int64_t quant_grid_bytes(int64_t rows, int64_t levels, GridFormat format) {
    TORCH_CHECK(format == GridFormat::Int8 || format == GridFormat::Fp4, "Expected a low-bit grid format");
    return format == GridFormat::Int8 ? featurization::int8_bytes(rows, levels) : featurization::fp4_bytes(rows);
}
Tensor pack_quant_grid(const Tensor& table, const std::vector<int64_t>& offsets, GridFormat format);
} // namespace zipnerf::pipeline
