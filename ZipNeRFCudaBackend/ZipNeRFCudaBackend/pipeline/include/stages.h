#pragma once

#include <string>
#include <vector>

namespace zipnerf::pipeline {
struct StageResult {
    std::string name;
    float gpu_ms;
    double host_ms;
};

std::vector<StageResult> consume_stage_results();

namespace detail {
struct StageSpan;
struct StageRecording {
    bool enabled, annotate, record_functions;
};
inline thread_local StageRecording recording{};
} // namespace detail

// A role changes the labels of existing spans without timing an overlapping
// parent interval. Nested calls (e.g. a live teacher) restore their caller.
class StagePrefix {
public:
    explicit StagePrefix(const char* role) : previous_(current) { current = role; }
    ~StagePrefix() { current = previous_; }
    StagePrefix(const StagePrefix&) = delete;
    StagePrefix& operator=(const StagePrefix&) = delete;

private:
    friend struct detail::StageSpan;
    inline static thread_local const char* current = "";
    const char* previous_;
};

class Stage {
public:
    explicit Stage(const std::string& name) : Stage(name.c_str()) {}
    explicit Stage(const char* name) {
        if (active()) begin(name);
    }
    ~Stage() {
        if (span_) finish();
    }
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;

    static bool active() noexcept {
        const auto& flags = detail::recording;
        return flags.enabled || flags.annotate || flags.record_functions;
    }

private:
    void begin(const char* name);
    void finish() noexcept;
    detail::StageSpan* span_ = nullptr;
};
} // namespace zipnerf::pipeline
