#include "app.h"
#include "viewer.h"

#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/mse_loss.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <stdexcept>

namespace zipnerf::app {
namespace {
constexpr auto pose_elements = CameraPose{}.size();
constexpr auto pose_bytes = pose_elements * sizeof(float);

struct CapturedRender {
    const c10::cuda::CUDAStream stream = c10::cuda::getCurrentCUDAStream();
    Tensor host_poses, pose;
    float* const uploads = host_poses.data_ptr<float>();
    float* const device_pose = pose.data_ptr<float>();
    at::cuda::CUDAGraph graph;
    Tensor pixels;

    CapturedRender(Renderer& renderer, const Scene& scene, int start, int slots)
        : host_poses(at::empty({slots, 3, 4}, at::TensorOptions().dtype(at::kFloat).device(at::kCPU).pinned_memory(true))),
          pose(at::empty({3, 4}, scene.local.options())) {
        pose.copy_(scene.test.at(start).pose);
        for (int i = 0; i < 2; ++i) renderer.render(pose);
        stream.synchronize();
        graph.capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
        pixels = renderer.render(pose);
        graph.capture_end();
    }

    ~CapturedRender() {
        // A failed replay may leave a raw DMA read outstanding on the pinned tensor.
        if (std::uncaught_exceptions()) cudaStreamSynchronize(stream);
    }

    // The caller retires the host slot before reuse. Stream order protects the
    // shared device pose and pixels across all slots.
    void replay(const float* camera, int slot) {
        float* upload = uploads + slot * pose_elements;
        std::memcpy(upload, camera, pose_bytes);
        C10_CUDA_CHECK(cudaMemcpyAsync(device_pose, upload, pose_bytes, cudaMemcpyHostToDevice, stream));
        graph.replay();
    }
};
} // namespace

void view_model(Renderer& renderer, const Scene& scene, int start) {
    CapturedRender frame(renderer, scene, start, frame_slots);
    std::vector<CameraPose> views(scene.test.size());
    for (size_t i = 0; i < views.size(); ++i) {
        const auto camera = scene.test[i].pose.contiguous();
        std::memcpy(views[i].data(), camera.data_ptr<float>(), pose_bytes);
    }
    const float* const rgb = frame.pixels.data_ptr<float>();
    auto render = [&](const CameraPose& camera, int slot, unsigned char* bgra, const FrameStats& stats) {
        frame.replay(camera.data(), slot);
        pack_display(rgb, bgra, scene.width, scene.height, stats, frame.stream);
    };
    view_window(scene.width, scene.height, views, start, frame.stream, render);
}

Evaluation evaluate_model(Renderer& renderer, const Scene& scene, const std::vector<int>& views,
                          const std::vector<int>& timing_views, int rounds, const fs::path& output) {
    if (views.empty()) throw std::invalid_argument("expected at least one evaluation view");
    if (!timing_views.empty() && rounds < 1) throw std::invalid_argument("rounds must be positive");

    CapturedRender frame(renderer, scene, views.front(), 1);
    const auto stream = frame.stream;
    // Keep the snapshot copy inside the benchmark. Equality, warmup sync or the
    // end event completes each replay before we reuse the snapshot and host slot.
    auto rgb = at::empty_like(frame.pixels);
    auto replay = [&](const float* camera) {
        frame.replay(camera, 0);
        rgb.copy_(frame.pixels);
    };
    auto exact_frame = [&](int index, const Tensor& camera) {
        replay(camera.data_ptr<float>());
        frame.pose.copy_(camera); // Check the staged upload against an independent eager input.
        if (!rgb.equal(renderer.render(frame.pose)))
            throw std::runtime_error("CUDA graph differs from eager render at view " + std::to_string(index));
    };

    Evaluation result;
    result.psnr.reserve(views.size());
    for (int index : views) {
        const auto& view = scene.test.at(index);
        exact_frame(index, view.pose.contiguous());
        rgb.clamp_(0, 1);
        auto target = read_photo(view, scene).to(rgb.options()).div_(255);
        auto mse = at::mse_loss(rgb, target);
        result.psnr.push_back(mse.log10().mul_(-10).item<double>());
        if (result.psnr.size() == 1 && !output.empty()) {
            fs::create_directories(output);
            const auto name = std::string(index < 10 ? "view0" : "view") + std::to_string(index) + ".png";
            save_image(output / name, rgb);
        }
    }
    if (timing_views.empty()) return result;

    using Clock = std::chrono::steady_clock;
    result.wall_ms.reserve(timing_views.size() * rounds);
    result.stream_ms.reserve(timing_views.size() * rounds);
    at::cuda::CUDAEvent start(cudaEventDefault), end(cudaEventDefault);
    start.record(stream);
    end.record(stream);
    for (int index : timing_views) {
        const auto pose = scene.test.at(index).pose.contiguous();
        if (std::find(views.begin(), views.end(), index) == views.end()) exact_frame(index, pose);
        const float* const camera = pose.data_ptr<float>();
        for (int i = 0; i < 3; ++i) {
            replay(camera);
            stream.synchronize();
        }
        for (int round = 0; round < rounds; ++round) {
            C10_CUDA_CHECK(cudaDeviceSynchronize());
            const auto begin = Clock::now();
            start.record(stream);
            replay(camera);
            end.record(stream);
            end.synchronize();
            const double wall = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            const double elapsed = start.elapsed_time(end);
            if (wall <= 0 || elapsed <= 0) throw std::runtime_error("non-positive frame duration");
            result.wall_ms.push_back(wall);
            result.stream_ms.push_back(elapsed);
        }
    }
    return result;
}
} // namespace zipnerf::app
