#ifndef UNICODE
#define UNICODE
#endif
#include "viewer.h"
#include "presenter.h"
#include <windows.h>
#include <windowsx.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cwchar>
#include <iostream>
#include <optional>
#include <system_error>

namespace zipnerf::app {
namespace {
constexpr wchar_t window_class[] = L"ZipNeRFLiveView";
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

// Keep the last two quarter-second buckets, advancing by one at a time.
struct Samples {
    struct Bucket {
        Clock::time_point start;
        int frames = 0, presents = 0;
        double render_ms = 0;
    };
    Bucket previous{Clock::now()}, current{previous.start};
    Clock::time_point last_completion = current.start;

    bool record(CompletedFrame frame, FrameStats& stats) {
        ++current.frames;
        current.presents += frame.presented;
        current.render_ms += frame.render_ms;
        last_completion = Clock::now();
        if (last_completion - current.start < 250ms) return false;

        const auto span = last_completion - previous.start;
        if (span >= 500ms) {
            const double seconds = std::chrono::duration<double>(span).count();
            const int frames = previous.frames + current.frames;
            stats.fps = float(frames / seconds);
            stats.presents = float((previous.presents + current.presents) / seconds);
            stats.render_ms = float((previous.render_ms + current.render_ms) / frames);
        }
        previous = current;
        current = {last_completion};
        return span >= 500ms;
    }
};

[[noreturn]] void window_error(const char* operation) {
    throw std::system_error(GetLastError(), std::system_category(), operation);
}

void wait_for_input(DWORD timeout = INFINITE) {
    // The bounded pump can leave messages that the thread has already seen.
    if (MsgWaitForMultipleObjectsEx(0, nullptr, timeout, QS_ALLINPUT, MWMO_INPUTAVAILABLE) == WAIT_FAILED)
        window_error("Wait for viewer input");
}

SIZE fit(int width, int height, int available_width, int available_height) {
    const double scale = std::min(double(available_width) / width, double(available_height) / height);
    return {std::lround(width * scale), std::lround(height * scale)};
}

struct Viewer {
    const std::vector<CameraPose>& views;
    int width, height;
    HINSTANCE instance;
    int index;
    CameraPose pose, drag_start;
    float radius;
    POINT anchor;
    bool orbit;
    SIZE client{};
    FrameStats stats;
    std::optional<CameraPose> paused_pose;
    bool retitle = true, moved = false;
    HWND window = nullptr;
    DPI_AWARENESS_CONTEXT previous_dpi = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    ~Viewer() {
        if (window) DestroyWindow(window);
        UnregisterClassW(window_class, instance);
        if (previous_dpi) SetThreadDpiAwarenessContext(previous_dpi);
    }

    bool pump() {
        // Coalesce input without letting a busy queue starve the renderer.
        MSG msg;
        for (int i = 0; i < 64 && window && PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE); ++i) {
            if (msg.message == WM_QUIT) return false;
            DispatchMessageW(&msg);
        }
        return window != nullptr;
    }

    void select(int next) {
        retitle = true;
        index = next;
        pose = views[index];
        // The scene is centered near the origin. Put the pivot on the optical axis.
        radius = std::max(0.1f, std::hypot(pose[3], pose[7], pose[11]));
    }

    void key(WPARAM key, LPARAM flags) {
        if (key == VK_ESCAPE) {
            DestroyWindow(window);
            return;
        }
        if (key == 'F' || key == VK_SPACE) {
            if (flags & (1L << 30)) return; // Ignore auto-repeat for toggles.
            if (key == 'F') stats.visible = !stats.visible;
            else stats.paused = !stats.paused;
            paused_pose.reset();
            retitle = true;
            return;
        }
        const int count = static_cast<int>(views.size());
        int next = index;
        if (key == VK_LEFT || key == VK_UP) next = (index + count - 1) % count;
        else if (key == VK_RIGHT || key == VK_DOWN) next = (index + 1) % count;
        else if (key >= '0' && key <= '9' && key - '0' < views.size()) next = int(key - '0');
        else if (key != 'R') return;
        if (GetCapture() == window) ReleaseCapture();
        select(next);
    }

    void drag(POINT point) {
        const auto size = fit(width, height, client.cx, client.cy);
        if (!size.cy) return;
        const float dx = float(point.x - anchor.x) / size.cy;
        const float dy = float(point.y - anchor.y) / size.cy;
        pose = drag_start;
        if (!orbit) {
            for (int i : {0, 4, 8}) pose[i + 3] -= radius * (dx * pose[i] + dy * pose[i + 1]);
            return;
        }
        // Pitch about camera right, yaw about world down. Rotate from the original
        // drag pose, keeping the pivot fixed regardless of mouse event coalescing.
        const float cp = std::cos(3 * dy), sp = std::sin(3 * dy);
        const float cy = std::cos(3 * dx), sy = std::sin(3 * dx);
        for (int i : {0, 4, 8}) {
            pose[i + 1] = cp * drag_start[i + 1] - sp * drag_start[i + 2];
            pose[i + 2] = sp * drag_start[i + 1] + cp * drag_start[i + 2];
        }
        for (int j = 0; j < 3; ++j) {
            const float x = pose[j], z = pose[8 + j];
            pose[j] = cy * x + sy * z;
            pose[8 + j] = cy * z - sy * x;
        }
        for (int i : {0, 4, 8}) pose[i + 3] += radius * (drag_start[i + 2] - pose[i + 2]);
    }

    void dolly(int delta) {
        if (GetCapture() == window) ReleaseCapture();
        const float next = std::clamp(radius * std::exp(-0.12f * delta / WHEEL_DELTA), 0.01f, 10.0f);
        for (int i : {0, 4, 8}) pose[i + 3] += (radius - next) * pose[i + 2];
        radius = next;
    }

    void update_title() {
        const bool is_moved = pose != views[index];
        if (!retitle && moved == is_moved) return;
        moved = is_moved;
        retitle = false;
        wchar_t text[320], rate[96]{};
        if (stats.visible)
            swprintf_s(rate, L" | %.1f FPS | DX %.1f/s | Render %.2f ms", stats.fps, stats.presents, stats.render_ms);
        swprintf_s(text, L"Zip-NeRF | Garden | Test %d%s%s%s     Left drag: orbit    Right drag: pan    Wheel: dolly"
                         L"    Arrows / 0-9: view    R: reset    F: FPS    Space: %s    Esc: close",
                   index, moved ? L" (moved)" : L"", stats.paused ? L" | Paused" : L"", rate,
                   stats.paused ? L"resume" : L"pause");
        SetWindowTextW(window, text);
    }
};

LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM w, LPARAM l) noexcept {
    auto* viewer = reinterpret_cast<Viewer*>(GetWindowLongPtrW(window, GWLP_USERDATA));
    if (message == WM_NCCREATE) {
        viewer = static_cast<Viewer*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);
        viewer->window = window;
        SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(viewer));
    }
    if (!viewer) return DefWindowProcW(window, message, w, l);
    switch (message) {
    case WM_SIZE:
        viewer->client = w == SIZE_MINIMIZED ? SIZE{} : SIZE{LOWORD(l), HIWORD(l)};
        viewer->paused_pose.reset();
        return 0;
    case WM_SHOWWINDOW:
        viewer->paused_pose.reset();
        break;
    case WM_DPICHANGED: {
        const auto& rect = *reinterpret_cast<RECT*>(l);
        SetWindowPos(window, nullptr, rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top,
                     SWP_NOACTIVATE | SWP_NOZORDER);
        return 0;
    }
    case WM_KEYDOWN:
        viewer->key(w, l);
        return 0;
    case WM_LBUTTONDOWN:
    case WM_RBUTTONDOWN:
        viewer->orbit = message == WM_LBUTTONDOWN;
        viewer->anchor = {GET_X_LPARAM(l), GET_Y_LPARAM(l)};
        viewer->drag_start = viewer->pose;
        SetCapture(window);
        return 0;
    case WM_MOUSEMOVE:
        if (GetCapture() == window) viewer->drag({GET_X_LPARAM(l), GET_Y_LPARAM(l)});
        return 0;
    case WM_LBUTTONUP:
    case WM_RBUTTONUP:
        if (GetCapture() == window && viewer->orbit == (message == WM_LBUTTONUP)) {
            viewer->drag({GET_X_LPARAM(l), GET_Y_LPARAM(l)});
            ReleaseCapture();
        }
        return 0;
    case WM_MOUSEWHEEL:
        viewer->dolly(GET_WHEEL_DELTA_WPARAM(w));
        return 0;
    case WM_DESTROY:
        viewer->window = nullptr;
        return 0;
    }
    return DefWindowProcW(window, message, w, l);
}
} // namespace

void view_window(int width, int height, const std::vector<CameraPose>& views, int start,
                 cudaStream_t stream, const RenderFrame& render) {
    WNDCLASSW wc{};
    wc.lpfnWndProc = window_proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = window_class;
    if (!RegisterClassW(&wc)) window_error("Register viewer");

    Viewer viewer{views, width, height, wc.hInstance};
    viewer.select(start);
    RECT work, border{};
    if (!SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0) ||
        !AdjustWindowRectExForDpi(&border, WS_OVERLAPPEDWINDOW, FALSE, 0, GetDpiForSystem()))
        window_error("Size viewer");
    const int available_width = work.right - work.left - (border.right - border.left);
    const int available_height = work.bottom - work.top - (border.bottom - border.top);
    const auto size = fit(width, height, std::min(width, available_width), std::min(height, available_height));
    HWND window = CreateWindowExW(0, window_class, L"", WS_OVERLAPPEDWINDOW,
                                  work.left + (available_width - size.cx) / 2, work.top + (available_height - size.cy) / 2,
                                  size.cx + border.right - border.left, size.cy + border.bottom - border.top,
                                  nullptr, nullptr, viewer.instance, &viewer);
    if (!window) window_error("Create viewer");
    viewer.update_title();
    ShowWindow(window, SW_SHOW);

    Presenter presenter(window, width, height, stream);
    auto& stats = viewer.stats;
    std::optional<Samples> samples;
    bool ready = false;
    int pending = 0;
    auto complete = [&] {
        const auto frame = presenter.present();
        --pending;
        if (!ready && frame.presented) {
            ready = true;
            std::cout << "Live viewer ready" << std::endl;
        }
        return frame;
    };

    while (viewer.pump()) {
        const SIZE client = viewer.client;
        if (!client.cx || !client.cy || !IsWindowVisible(window)) {
            samples.reset();
            wait_for_input();
            continue;
        }

        // A native move/resize or menu loop may hold DispatchMessage for seconds.
        // Check before submitting, so a slow GPU frame still counts in full.
        const bool paused = stats.paused;
        if (paused || !samples || Clock::now() - samples->last_completion >= 500ms) {
            // At most one frame carries over. Drain it outside the next sample.
            if (pending) complete();
            stats.fps = stats.presents = 0;
            if (paused) samples.reset();
            else {
                samples.emplace();
                stats.render_ms = 0;
                viewer.retitle = true;
            }
        }
        viewer.update_title();
        if (paused && viewer.paused_pose == viewer.pose) {
            wait_for_input();
            continue;
        }

        presenter.resize(client.cx, client.cy);
        if (paused) viewer.paused_pose = viewer.pose;
        // Keep one successor in flight only during continuous playback.
        while (pending < (paused ? 1 : 2)) {
            presenter.submit(viewer.pose, stats, render);
            ++pending;
        }
        const auto frame = complete();
        if (!paused) {
            if (samples->record(frame, stats) && stats.visible) viewer.retitle = true;
        } else if (!frame.presented) {
            // A rejected paused frame has no successor to replace it.
            viewer.paused_pose.reset();
            wait_for_input(100);
        }
    }
}
} // namespace zipnerf::app
