#pragma once

#include "field.h"

namespace zipnerf::pipeline {

// Live per-frame depth proposals. Only the sampling distribution is shared;
// the radiance field and the volume integral remain per camera ray.
struct ProposalTiles {
    Tensor sdist, tdist;  // [ceil(H/stride)*ceil(W/stride), final_intervals+1]
    int width, height, stride;
    bool interpolate;
    Tensor phases; // Optional per-ray depth offsets in batch order, within [-0.5, 0.5].
};

struct Allocation {
    int low = 0, percent = 0, metric = 0;
    bool checkerboard = false;
    int64_t high_rays(int64_t rays) const { return (rays * percent + 50) / 100; }
    int64_t traced_rays(int64_t total) const {
        if (!checkerboard) return total;
        const auto high = high_rays(total);
        return high + ((total + 1) / 2 - (high + 1) / 2);
    }
};

// Both schedules reuse the same final proposal histogram. Only high needs
// normalized quantiles for routing; nearest-tile rendering consumes metric knots.
struct BudgetTiles { Tensor s, t, low_t; };
BudgetTiles budget_distances(Field& field, const Tensors& rays, const Warp& warp, int low);
// Checkerboard requires a full-frame permutation alternating even/odd x+y,
// starting even. Output order: high, traced low, then untraced low (holes).
Tensor allocate_pixels(const ProposalTiles& tiles, const Tensor& pixels, Allocation config);
// Fill the holes suffix of that permutation in-place in contiguous HWC RGB.
void reconstruct_low(const Tensor& rgb, const Tensor& holes);
// Rank complete 4x4 tiles by junction uncertainty in the reconstructed frame.
// Returns [16 * groups] CUDA int64 pixels and optional pilot directions.
// Stride 1: row-major within each tile, no pilots. Stride 2 or 4: even x+y
// rays grouped by pilot, then odd holes. Pilot directions have shape
// [16 * groups / (stride * stride), 3] and average corners of local [H*W, 3].
std::pair<Tensor, Tensor> junction_pixels(const Tensor& rgb, const Tensor& local, int groups, int stride);

Tensor tile_directions(const Tensor& local, int width, int height, int stride);
Tensor tile_distances(const ProposalTiles& tiles, const Tensor& pixels, const Warp& warp);
std::pair<Tensor, Tensor> proposal_distances(Field& field, const Tensors& rays, const Warp& warp);
Tensor evaluate_final(Field& field, const Tensors& rays, const Tensor& edges, bool recurrent = false);

} // namespace zipnerf::pipeline
