#pragma once

#include "featurizer.h"
#include "nerf_mlp.h"
#include "optimizer_api.h"

namespace zipnerf::pipeline {
using Tensor = torch::Tensor;
using Tensors = std::vector<Tensor>;
using Warp = std::vector<double>;

struct OpticalSampling {
    bool enabled = false;
    double blend = 0.0; // Mix histogram quantiles with metric Beer–Lambert quantiles.
    double pad = 0.5;   // Final quantile centers' margin, in units of their spacing.
};

// Optionally sample a second set of metric edges from the same optical prefix.
struct SecondarySchedule {
    int intervals = 0;
    Tensor* metric = nullptr;
};

std::pair<Tensor, Tensor> resample_optical(const Tensor& raw, const Tensor& sdist, const Tensor& tdist,
                                          const Tensor& directions, int samples, const Warp& warp,
                                          double blend, double pad, SecondarySchedule low = {});

// Borrowed for the duration of one API call. Tensors own their storage; the
// renderer holds the compiled operators and graph inputs across calls.
struct Field {
    std::vector<featurization::Featurizer*> grids;
    mlp::NerfMlp* mlp;
    std::vector<int> samples;
    int degree;
    Tensors tables, scales;
    std::vector<Tensors> proposal;  // w0, b0, w1, b1 views
    Tensor params, packed;
    std::optional<Tensor> view_weights, packed_grid;
    std::vector<double> powers;  // one termination weight exponent per proposal
    int refinement;             // sparse final proposal correction passes
    bool tensor_proposals = false;
    OpticalSampling optical;

    void grid_forward(size_t level, const Tensor& origins, const Tensor& directions, const Tensor& radii,
                      const Tensor& tdist, int64_t seed, bool interleave, const Tensor& table, const Tensor& scale,
                      const Tensor& w0, const Tensor& b0, const Tensor& w1, const Tensor& b1, Tensor& raw,
                      Tensor& features, Tensor& half, const Tensor& encoded, Tensor& inputs) {
        grids[level]->forward(origins, directions, radii, tdist, seed, interleave, table, scale, w0, b0, w1, b1,
                              raw, features, half, encoded, inputs, tensor_proposals);
    }
    std::tuple<Tensor, Tensors> mlp_forward(const Tensor& features, Tensor& inputs, const Tensor& weights,
                                           bool training, int64_t intervals = 0,
                                           const std::optional<Tensor>& views = std::nullopt) {
        return mlp->forward(features, inputs, weights, training, intervals, views);
    }
};

struct TrainingState {
    Tensors sdist, tdist;  // all levels, final last
    Tensors raw, weights, proposal_features, context;
    Tensor features, packed, outputs;
};

struct Training {
    Tensors table_grads;
    std::vector<Tensors> proposal_grads;
    Tensor params_grad;
    double padding, interlevel, distortion, distortion_power, distortion_premult;
    std::vector<double> blurs;
    double hazard_weight = 0;
};

using Predictions = std::pair<Tensor, Tensor>;  // outputs and tdist
void supervise_hazards(const Predictions& student, const Predictions& teacher, const Tensor& directions,
                       Tensor& output_grad, double strength);
Predictions evaluate(Field& field, const Tensors& rays, const Warp& warp);
TrainingState forward_train(Field& field, const Tensors& rays, const Warp& warp, int64_t seed, double anneal);
// For centered training, supply centered first-level intervals in rays and the original pixel seed.
Tensor gradients(Field& field, const Training& train, const Tensors& rays, const Warp& warp, const Tensor& target,
                 int64_t seed, double anneal, bool sums, const Predictions* teacher = nullptr, double strength = 0.0,
                 bool centered = false);
void transport(const Tensors& raw, const Tensors& sdist, const Tensors& tdist, const Tensors& weights,
               const Tensor& directions, Tensors& grads, const Tensor& outputs, const Tensor& edges, double strength);
} // namespace zipnerf::pipeline
