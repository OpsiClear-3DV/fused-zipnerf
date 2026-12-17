#include "stages.h"

#include <ATen/cuda/CUDAEvent.h>
#include <ATen/record_function.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <nvtx3/nvToolsExt.h>

#include <chrono>
#include <deque>
#include <memory>

namespace zipnerf::pipeline {
namespace detail {
using Clock = std::chrono::steady_clock;

struct StageSpan {
    std::string name;
    bool annotate;
    std::unique_ptr<at::RecordFunction> function;
    at::cuda::CUDAEvent start{cudaEventDefault}, end{cudaEventDefault};
    cudaStream_t stream = nullptr;
    cudaError_t end_status = cudaSuccess;
    Clock::time_point host_start;
    double host_ms;

    StageSpan(const char* label, StageRecording flags) : name(StagePrefix::current), annotate(flags.annotate) {
        name += label;
        if (flags.enabled) {
            const auto current = c10::cuda::getCurrentCUDAStream();
            stream = current.stream();
            end.create(current.device_index());
            start.record(current);
        }
        if (flags.record_functions) {
            function = std::make_unique<at::RecordFunction>(at::RecordScope::USER_SCOPE);
            if (function->isActive()) function->before(name.c_str());
        }
        if (annotate) nvtxRangePushA(name.c_str());
        if (flags.enabled) host_start = Clock::now();
    }
};

// Nested stages must not invalidate an outer span or its profiler's name.
static std::deque<StageSpan>& spans() {
    static thread_local std::deque<StageSpan> buffer;
    return buffer;
}
} // namespace detail

void Stage::begin(const char* name) {
    auto flags = detail::recording;
    // Event timestamps cannot measure the work captured for later replay.
    if (flags.enabled && c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None) {
        flags.enabled = false;
        if (!flags.annotate && !flags.record_functions) return;
    }
    span_ = &detail::spans().emplace_back(name, flags);
}

void Stage::finish() noexcept {
    auto& span = *span_;
    if (span.start.isCreated()) {
        span.host_ms = std::chrono::duration<double, std::milli>(detail::Clock::now() - span.host_start).count();
    }
    if (span.annotate) nvtxRangePop();
    span.function.reset();
    if (span.start.isCreated()) {
        // Don't throw from a destructor, including while unwinding a failed stage.
        span.end_status = cudaEventRecord(span.end.event(), span.stream);
    } else {
        detail::spans().pop_back();
    }
}

std::vector<StageResult> consume_stage_results() {
    std::vector<StageResult> results;
    auto& spans = detail::spans();
    results.reserve(spans.size());
    for (const auto& span : spans) {
        C10_CUDA_CHECK(span.end_status);
        span.end.synchronize();
        results.push_back({span.name, span.start.elapsed_time(span.end), span.host_ms});
    }
    spans.clear();
    return results;
}
} // namespace zipnerf::pipeline
