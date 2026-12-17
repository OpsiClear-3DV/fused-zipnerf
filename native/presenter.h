#pragma once

#include "viewer.h"
#include <windows.h>
#include <memory>

namespace zipnerf::app {
struct CompletedFrame {
    float render_ms;
    bool presented; // Accepted by DXGI, not a guarantee of physical scanout.
};

class Presenter {
    struct State;
    std::unique_ptr<State> state;
public:
    Presenter(HWND window, int width, int height, cudaStream_t stream);
    ~Presenter();
    void resize(int client_width, int client_height);
    void submit(const CameraPose& pose, const FrameStats& stats, const RenderFrame& render);
    CompletedFrame present();
};
} // namespace zipnerf::app
