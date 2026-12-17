#pragma once

#include "field.h"

namespace zipnerf::pipeline {

// Select one ray per contiguous Morton group and subdivide one of its
// intervals. Group zero disables feedback; group one is the dense control.
struct Recurrence {
    int group, splits, criterion;
};

struct Refinement {
    Tensor selected;  // int32 [ceil(rays/group), 2]: source ray and interval
    Tensors rays;     // compact origins, directions, radii and encoded directions
    Tensor edges;     // [selected, splits + 1] metric distance
    Tensor outputs;   // [selected * splits, 8], populated by the shared field
};

Refinement select_intervals(const Tensors& rays, const Predictions& base, Recurrence config);
Predictions expand_intervals(const Predictions& base, const Refinement& work, Recurrence config);
void composite_recurrent(const Predictions& base, const Refinement& work, Recurrence config,
                         const Tensor& directions, const Tensor& background, const Tensor& pixels,
                         Tensor& rgb, Tensor& alpha, Tensor& depth, bool median);
} // namespace zipnerf::pipeline
