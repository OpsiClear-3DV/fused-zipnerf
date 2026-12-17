#pragma once

#include <cstdint>

namespace zipnerf::featurization {
// Four signed bytes per row, prefixed by one float4 scale per level.
constexpr int64_t int8_bytes(int64_t rows, int64_t levels) { return levels * 16 + rows * 4; }
// Four E2M1 nibbles per row, followed by a half scale per four rows.
constexpr int64_t fp4_bytes(int64_t rows) { return rows * 2 + ((rows + 3) / 4) * 2; }
} // namespace zipnerf::featurization
