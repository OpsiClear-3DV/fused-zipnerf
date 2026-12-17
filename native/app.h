#pragma once

#include "proposal_tiles.h"
#include "quant_grid.h"
#include "recurrent.h"
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace zipnerf::app {
namespace fs = std::filesystem;
using pipeline::Tensor;
using pipeline::Tensors;
using pipeline::Warp;
using pipeline::Field;

struct Model {
    Field field{};
    Tensor proposal_params, magnitudes;
    std::vector<std::vector<int64_t>> offsets; // scalar grid offsets, including terminal entry
    std::vector<std::unique_ptr<featurization::Featurizer>> grids;
    std::unique_ptr<mlp::NerfMlp> network;
    int width = 0;
    int64_t step = 0;
    std::vector<int> quadrature;
    bool fp16 = false;
    pipeline::GridFormat grid_format = pipeline::GridFormat::Default;
    void set_quadrature(const std::vector<int>& rules);
    void pack();
};
Model initialize_model(int width);
void prepare_model(Model& model);
Model load_model(const fs::path& path);
void save_model(const Model& model, const fs::path& path);
std::vector<Tensors> proposal_views(const Tensor& flat);

struct View {
    fs::path image;
    Tensor pose; // CPU [3,4] float, camera to world
};
struct Scene {
    int width, height;
    double radius;
    Tensor local; // CUDA [H*W,3] unnormalized local rays
    std::vector<View> train, test;
    Warp warp;
};
Scene load_scene(const fs::path& root);
std::pair<int, int> photo_size(const fs::path& path);
Tensor read_photo(const View& view, const Scene& scene); // CPU contiguous HWC uint8
void save_image(const fs::path& path, const Tensor& hwc); // float RGB
Tensor blue_noise_phases(const Scene& scene, const Tensor& pixels, double strength);

struct RenderOptions {
    int batch = 135936;
    int tile = 1;
    bool interpolate = false;
    pipeline::Recurrence recurrence{0, 2, 0};
    double scatter = 0;
    pipeline::Allocation allocation;
    std::vector<int> edge_proposals;
    int refine_tiles = 0;
    int refine_stride = 1;
    Model* teacher = nullptr;
};
class Renderer {
public:
    Renderer(Model& model, const Scene& scene, RenderOptions options);
    Tensor render(const Tensor& cuda_pose);
private:
    Model& model;
    const Scene& scene;
    RenderOptions options;
    Tensor pixels, background, initial_s, initial_t, tile_local, tile_pixels;
    Tensor phases;
    std::optional<Field> edge_field;
    Tensor edge_s, edge_t;
    Tensor teacher_s, teacher_t;
};
struct TrainOptions {
    int batch = 8192;
    int period = 1;
    int fit_tile = 0; // Zero trains all levels. Otherwise freeze the proposal grids and sample at tile centers.
    bool centered = false;
    double fraction = 0.5;
    double strength = 0.001;
    int novel_every = 0; // If nonzero, supervise every Kth batch only from a live teacher at interpolated camera origins.
    int alternate_samples = 0;
    double hazard_weight = 0;
    std::vector<std::pair<int, double>> phases; // steps, learning rate
};
double train(Model& model, const Scene& scene, const TrainOptions& options, Model* teacher);
void view_model(Renderer& renderer, const Scene& scene, int start);
struct Evaluation {
    std::vector<double> psnr, wall_ms, stream_ms;
};
Evaluation evaluate_model(Renderer& renderer, const Scene& scene, const std::vector<int>& views,
                          const std::vector<int>& timing_views, int rounds, const fs::path& output);
} // namespace zipnerf::app
