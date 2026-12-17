#pragma once

#include <cuda_runtime_api.h>
#include <array>
#include <functional>
#include <vector>

namespace zipnerf::app {
using CameraPose = std::array<float, 12>; // Row-major camera-to-world [3,4].
inline constexpr int frame_slots = 3;
struct FrameStats {
    float fps = 0, presents = 0, render_ms = 0;
    bool visible = true, paused = false;
};

// Enqueue one render into a shared, tightly packed BGRA8 device buffer. The
// presenter owns the buffer and waits before recycling the slot and its pose.
using RenderFrame = std::function<void(const CameraPose&, int slot, unsigned char* bgra, const FrameStats&)>;
void view_window(int width, int height, const std::vector<CameraPose>& views, int start,
                 cudaStream_t stream, const RenderFrame& render);
void pack_display(const float* rgb, unsigned char* bgra, int width, int height,
                  const FrameStats& stats, cudaStream_t stream);
} // namespace zipnerf::app
