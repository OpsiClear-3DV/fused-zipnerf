#include "app.h"
#include "sampling_api.h"

#include <ATen/Context.h>
#include <ATen/core/grad_mode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string_view>

namespace zipnerf::app {
namespace {
using pipeline::GridFormat;

constexpr char usage[] = R"(Usage: zipnerf (--checkpoint FILE | --init-width WIDTH) --data ROOT --output DIR [options]
       zipnerf --viewer --checkpoint FILE --data ROOT [render options]
Run from the repository root. WIDTH = 64, 128 or 256 (seed 42, requires training).

Field (defaults from checkpoint or initialization):
  --samples P0 P1 N           Intervals per ray at each level (2..64)
  --proposal-powers P0 P1     Resampling weight exponents (each 0.25..4)
  --quadrature Q0 Q1 Q2       Grid integration rules (each 1, 2 or 6)
  --coarse-centroids N        Merge two axial taps on the N coarsest final grid levels
                              (0 off, 1..10 requires Q2 = 2; training requires --fit-tile)

Evaluation (choose at most one final-grid format to override the checkpoint):
  --fp16-final-grid           Pack the final table as FP16
  --int8-final-grid           Pack as INT8 with per-level, per-channel scales
  --fp4-final-grid            Pack as FP4 E2M1 with one FP16 scale per 16 values
  --batch RAYS                Render batch size (135936)
  --tensor-proposals          Use Tensor Cores for eligible proposals (also in --fit-tile)
  --warp-resample             Warp-based proposal resampling (requires powers 1 1 and
                              zero sparse refinement; training requires --fit-tile)
  --optical-blend B           Final within-bin absorption blend (0..1, default 0;
                              requires --warp-resample)
  --quantile-pad P            Final quantile padding (0.05..1.5, default 0.5;
                              requires --warp-resample)
  --packed-grid-math          Use packed half arithmetic on an FP16, INT8 or FP4 final grid
  --tile TILE                 Share proposals across TILE x TILE pixels (1..8, default 1)
  --interpolate               Interpolate proposals between tiles (requires TILE > 1)
  --blue-noise STRENGTH       Jitter final interval boundaries per pixel (0..1, default 0).
                              Render only; positive values require TILE > 1 and no
                              interpolation in every variant.
  --allocate LOW PERCENT METRIC
                              Give PERCENT (1..99) of rays N final samples, others LOW
                              (2..N-1). Rank by spread (0), neighbor disagreement (1),
                              both (2) or a hash (3). Requires --warp-resample, TILE > 1
                              in every variant, no interpolation, recurrence or blue noise.
  --checkerboard              Trace alternate low-budget pixels and reconstruct the rest
                              from neighboring rays (requires --allocate).
  --refine-tiles K            Replace K complete 4x4 blocks ranked by junction uncertainty
                              using a live teacher (K >= 1; requires --checkerboard and --teacher).
                              By default trace all 16 teacher rays independently per block.
  --refine-stride 2|4         Share teacher proposals per 2x2 or 4x4 region (requires --refine-tiles).
                              Trace 8 even pixels per block and reconstruct the other 8.
  --edge-proposals P0 P1      Recompute both proposals per high-budget ray (2..64 each;
                              requires --allocate). Final sample counts stay unchanged.
  --variant NAME TILE LINEAR P0 P1 N
                              Repeat to compare schedules; LINEAR = 0 or 1. Replaces
                              --tile and --interpolate; --samples then sets training only.
  --recurrent GROUP SPLITS CRITERION
                              GROUP = 0 (off), 1, 2, 4, 8, 16 or 32; SPLITS = 2 or 4;
                              CRITERION = 0, 1 or 2; N + SPLITS - 1 must not exceed 64.
  --viewer                    Continuous CUDA/Direct3D 12 viewer (Space: pause, F: FPS).
                              No training, benchmark or output files.
  --views INDEX ...           Zero-based test views for PSNR (all); viewer starts at first index (0)
  --timing-views INDEX ...    Test views for timings (0 8 16 where available)
  --rounds COUNT              Timed frames per timing view (10)

Optional training before evaluation:
  --train STEPS LR            Repeat for consecutive phases (positive steps and rate)
  --train-batch RAYS          Training batch size (8192)
  --grid-period N             Steps per grid update (1)
  --centered                  Use centered samples
  --fit-tile N                Fit only the final field to centered N x N tile proposals
                              (1..8, requires --checkpoint and --train; --strength must be 0)
  --alternate-samples LOW     Mix LOW (2..N-1) and N final samples across --fit-tile batches
  --teacher FILE              Teacher checkpoint for training or --refine-tiles
  --teacher-samples P0 P1 N   Live teacher intervals per ray (each 2..64)
  --teacher-quadrature Q0 Q1 Q2
                              Live teacher grid integration rules (each 1, 2 or 6)
  --teacher-fp16-final-grid   Pack only the teacher's final table as FP16
  --teacher-tensor-proposals  Use Tensor Cores for eligible teacher proposals
                              (SM120 and at least one two-point proposal grid)
  --teacher-fraction F        Teacher RGB weight for photos in [0,1] (0.5 with teacher, else 0)
  --novel-every K             Use interpolated training cameras every K steps (K >= 1;
                              requires --teacher, always uses full teacher RGB on these steps)
  --strength S                Transport strength >= 0 (0.001 with teacher unless fitting tiles, else 0)
  --hazard-weight W           Match teacher absorption along each ray (0..1, default 0;
                              requires --fit-tile, --teacher and positive --teacher-fraction)

Evaluation writes results.json and the first evaluation image (in NAME/ for named variants).
Training also writes field.pt and reloads it before evaluation.
)";

struct Variant {
    std::string name;
    int tile;
    bool interpolate;
    std::vector<int> samples;
};

struct Options {
    fs::path checkpoint, data, output, teacher;
    int init_width = 0, rounds = 10, coarse_centroids = 0;
    bool viewer = false;
    bool fp16 = false, tensor_proposals = false, packed_grid_math = false;
    GridFormat grid_format = GridFormat::Default;
    std::vector<int> samples, quadrature, views, timing_views;
    std::vector<int> teacher_samples, teacher_quadrature;
    bool teacher_fp16 = false, teacher_tensor_proposals = false;
    std::vector<double> powers;
    pipeline::OpticalSampling optical;
    RenderOptions render;
    TrainOptions training;
    std::vector<Variant> variants;
};

void require(bool valid, const std::string& message) {
    if (!valid) throw std::invalid_argument(message);
}

template<class T>
T number(const std::string& text, const std::string& option) {
    T value{};
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value))
        throw std::invalid_argument(option + ": invalid number '" + text + "'");
    return value;
}

// Names are both JSON keys and Windows directory components.
std::string name_key(std::string name) {
    require(!name.empty() && name.size() <= 255, "invalid variant name length");
    for (char& c : name) {
        if ('a' <= c && c <= 'z') c -= 'a' - 'A';
        require(('A' <= c && c <= 'Z') || ('0' <= c && c <= '9') || c == '-' || c == '_',
                "variant names may only contain ASCII letters, digits, '-' and '_'");
    }
    const bool device = name.size() == 4 && (name.compare(0, 3, "COM") == 0 || name.compare(0, 3, "LPT") == 0)
                        && name[3] >= '0' && name[3] <= '9';
    require(!device && name != "CON" && name != "PRN" && name != "AUX" && name != "NUL",
            "reserved Windows variant name: " + name);
    return name;
}

void check_warp_powers(const std::vector<double>& powers) {
    require(powers.at(0) == 1 && powers.at(1) == 1, "--warp-resample requires --proposal-powers 1 1");
}

void check_eval_count(const RenderOptions& render, int high, const std::string& name) {
    const auto r = render.recurrence;
    require(!r.group || high + r.splits - 1 <= 64, name + ": recurrence exceeds 64 intervals");
    require(render.allocation.low < high, name + ": --allocate LOW must be less than final sample count N");
}

// Named variants override the field's sample count for evaluation, not training.
void check_field_count(const Options& opt, int high) {
    require(opt.training.alternate_samples < high,
            "--alternate-samples LOW must be less than training final sample count N");
    if (opt.variants.empty()) check_eval_count(opt.render, high, "default");
}

void check_centroid_rule(const std::vector<int>& quadrature) {
    require(quadrature.back() == 2, "--coarse-centroids requires final grid quadrature 2");
}

void check_tensor_proposals(const cudaDeviceProp& gpu, const std::vector<int>& rules, const std::string& flag) {
    require(gpu.major == 12 && gpu.minor == 0 && (rules.at(0) == 2 || rules.at(1) == 2),
            flag + " requires SM120 and a two-point proposal grid");
}

Options parse(int argc, wchar_t** argv) {
    Options opt;
    auto& train = opt.training;
    auto& render = opt.render;
    std::set<std::string> seen, names;
    int i = 1;
    const auto has_value = [&] { return i < argc && std::wstring_view(argv[i]).substr(0, 2) != L"--"; };
    while (i < argc) {
        const auto flag = fs::path(argv[i++]).u8string();
        if (flag != "--train" && flag != "--variant")
            require(seen.insert(flag).second, "repeated option: " + flag);
        const auto take = [&] {
            require(has_value() && *argv[i], "missing value for " + flag);
            return fs::path(argv[i++]).u8string();
        };
        const auto integer = [&](int low, int high = INT_MAX) {
            const int n = number<int>(take(), flag);
            require(n >= low && n <= high, flag + ": out of range: " + std::to_string(n));
            return n;
        };
        const auto real = [&] { return number<double>(take(), flag); };
        const auto samples = [&] { return std::vector<int>{integer(2, 64), integer(2, 64), integer(2, 64)}; };
        const auto quadrature = [&] {
            std::vector<int> rules{integer(1, 6), integer(1, 6), integer(1, 6)};
            for (int q : rules) require(q == 1 || q == 2 || q == 6, flag + " requires 1, 2 or 6");
            return rules;
        };
        if (flag == "--checkpoint") opt.checkpoint = fs::u8path(take());
        else if (flag == "--init-width") {
            opt.init_width = integer(64, 256);
            require(opt.init_width == 64 || opt.init_width == 128 || opt.init_width == 256,
                    "--init-width must be 64, 128 or 256");
        } else if (flag == "--data") opt.data = fs::u8path(take());
        else if (flag == "--output") opt.output = fs::u8path(take());
        else if (flag == "--viewer") opt.viewer = true;
        else if (flag == "--batch") render.batch = integer(1);
        else if (flag == "--tile") render.tile = integer(1, 8);
        else if (flag == "--interpolate") render.interpolate = true;
        else if (flag == "--blue-noise") render.scatter = real();
        else if (flag == "--allocate") {
            render.allocation.low = integer(2, 63);
            render.allocation.percent = integer(1, 99);
            render.allocation.metric = integer(0, 3);
        } else if (flag == "--checkerboard") render.allocation.checkerboard = true;
        else if (flag == "--refine-tiles") render.refine_tiles = integer(1);
        else if (flag == "--refine-stride") {
            render.refine_stride = integer(2, 4);
            require(render.refine_stride == 2 || render.refine_stride == 4, "--refine-stride must be 2 or 4");
        } else if (flag == "--edge-proposals") render.edge_proposals = {integer(2, 64), integer(2, 64)};
        else if (flag == "--coarse-centroids") opt.coarse_centroids = integer(0, 10);
        else if (flag == "--tensor-proposals") opt.tensor_proposals = true;
        else if (flag == "--warp-resample") opt.optical.enabled = true;
        else if (flag == "--optical-blend") opt.optical.blend = real();
        else if (flag == "--quantile-pad") opt.optical.pad = real();
        else if (flag == "--fp16-final-grid") opt.fp16 = true;
        else if (flag == "--int8-final-grid") opt.grid_format = GridFormat::Int8;
        else if (flag == "--fp4-final-grid") opt.grid_format = GridFormat::Fp4;
        else if (flag == "--packed-grid-math") opt.packed_grid_math = true;
        else if (flag == "--samples") opt.samples = samples();
        else if (flag == "--quadrature") opt.quadrature = quadrature();
        else if (flag == "--proposal-powers") {
            opt.powers = {real(), real()};
            for (double power : opt.powers) sampling::check_resampling(power, 0);
        } else if (flag == "--recurrent") {
            render.recurrence = {integer(0, 32), integer(2, 4), integer(0, 2)};
            const auto r = render.recurrence;
            require(!(r.group & (r.group - 1)) && r.splits != 3, "invalid recurrent group or splits");
            require(r.group || (r.splits == 2 && r.criterion == 0), "use --recurrent 0 2 0 to disable recurrence");
        } else if (flag == "--variant") {
            auto name = take();
            require(names.insert(name_key(name)).second, "duplicate variant name: " + name);
            opt.variants.push_back({std::move(name), integer(1, 8), integer(0, 1) != 0, samples()});
        } else if (flag == "--views" || flag == "--timing-views") {
            auto& views = flag == "--views" ? opt.views : opt.timing_views;
            std::set<int> indices;
            do {
                const int view = integer(0);
                require(indices.insert(view).second, "duplicate index in " + flag);
                views.push_back(view);
            } while (has_value());
        } else if (flag == "--rounds") opt.rounds = integer(1);
        else if (flag == "--train") {
            const int steps = integer(1);
            const double rate = real();
            require(rate > 0, "--train requires a positive learning rate");
            train.phases.emplace_back(steps, rate);
        } else if (flag == "--train-batch") train.batch = integer(1);
        else if (flag == "--grid-period") train.period = integer(1);
        else if (flag == "--centered") train.centered = true;
        else if (flag == "--fit-tile") train.fit_tile = integer(1, 8);
        else if (flag == "--alternate-samples") train.alternate_samples = integer(2, 63);
        else if (flag == "--teacher") opt.teacher = fs::u8path(take());
        else if (flag == "--teacher-samples") opt.teacher_samples = samples();
        else if (flag == "--teacher-quadrature") opt.teacher_quadrature = quadrature();
        else if (flag == "--teacher-fp16-final-grid") opt.teacher_fp16 = true;
        else if (flag == "--teacher-tensor-proposals") opt.teacher_tensor_proposals = true;
        else if (flag == "--teacher-fraction") train.fraction = real();
        else if (flag == "--novel-every") train.novel_every = integer(1);
        else if (flag == "--strength") train.strength = real();
        else if (flag == "--hazard-weight") train.hazard_weight = real();
        else throw std::invalid_argument("unknown option: " + flag);
    }
    require(opt.checkpoint.empty() == (opt.init_width != 0), "specify exactly one of --checkpoint and --init-width");
    if (opt.viewer) {
        require(!opt.data.empty() && !opt.checkpoint.empty(), "--viewer requires --data and --checkpoint");
        require(train.phases.empty(), "--viewer cannot be used with --train");
        require(opt.variants.empty(), "--viewer cannot be used with --variant");
        require(opt.timing_views.empty() && !seen.count("--rounds"),
                "--viewer cannot be used with --timing-views or --rounds");
    } else {
        require(!opt.data.empty() && !opt.output.empty(), "--data and --output are required");
    }
    require(seen.count("--fp16-final-grid") + seen.count("--int8-final-grid") + seen.count("--fp4-final-grid") <= 1,
            "--fp16-final-grid, --int8-final-grid and --fp4-final-grid are mutually exclusive");
    require(render.refine_stride == 1 || render.refine_tiles, "--refine-stride requires --refine-tiles");
    if (render.refine_tiles) {
        require(!opt.teacher.empty(), "--refine-tiles requires --teacher");
        require(render.allocation.checkerboard, "--refine-tiles requires --checkerboard");
    }
    if (opt.teacher.empty()) {
        for (const auto flag : {"--teacher-samples", "--teacher-quadrature", "--teacher-fp16-final-grid",
                                "--teacher-tensor-proposals"})
            require(!seen.count(flag), std::string(flag) + " requires --teacher and --train");
    }
    if (train.phases.empty()) {
        if (!render.refine_tiles) require(opt.teacher.empty(), "--teacher requires --train");
        for (const auto flag : {"--init-width", "--train-batch", "--grid-period", "--centered",
                                "--teacher-fraction", "--novel-every", "--strength", "--hazard-weight"})
            require(!seen.count(flag), std::string(flag) + " requires --train");
    }
    if (opt.optical.enabled) {
        require(train.phases.empty() || train.fit_tile, "--warp-resample with --train requires --fit-tile");
        if (!opt.powers.empty()) check_warp_powers(opt.powers);
        require(opt.optical.blend >= 0 && opt.optical.blend <= 1, "--optical-blend must be in [0,1]");
        require(opt.optical.pad >= 0.05 && opt.optical.pad <= 1.5, "--quantile-pad must be in [0.05,1.5]");
    } else {
        require(!seen.count("--optical-blend") && !seen.count("--quantile-pad"),
                "--optical-blend and --quantile-pad require --warp-resample");
    }
    if (opt.coarse_centroids) {
        require(train.phases.empty() || train.fit_tile, "--coarse-centroids with --train requires --fit-tile");
        if (!opt.quadrature.empty()) check_centroid_rule(opt.quadrature);
    }
    require(!train.alternate_samples || train.fit_tile, "--alternate-samples requires --fit-tile");
    if (!opt.samples.empty()) check_field_count(opt, opt.samples.back());
    if (train.novel_every) require(!opt.teacher.empty(), "--novel-every requires --teacher");
    if (seen.count("--hazard-weight")) {
        require(train.hazard_weight >= 0 && train.hazard_weight <= 1, "--hazard-weight must be in [0,1]");
        require(train.fit_tile && !opt.teacher.empty() && train.fraction > 0,
                "--hazard-weight requires --fit-tile, --teacher and a positive --teacher-fraction");
    }
    if ((train.fit_tile || opt.teacher.empty()) && !seen.count("--strength")) train.strength = 0;
    if (train.fit_tile) {
        require(!opt.checkpoint.empty() && !train.phases.empty(), "--fit-tile requires --checkpoint and --train");
        require(train.strength == 0, "--fit-tile requires zero transport strength");
        train.centered = true;
    }
    if (opt.teacher.empty()) {
        if (!seen.count("--teacher-fraction")) train.fraction = 0;
        require(train.fraction == 0 && train.strength == 0,
                "nonzero --teacher-fraction or --strength requires --teacher");
    } else {
        require(train.fraction >= 0 && train.fraction <= 1, "--teacher-fraction must be in [0,1]");
        require(train.strength >= 0, "--strength must be nonnegative");
        require(render.refine_tiles || train.fraction || train.strength || train.novel_every,
                "--teacher requires --novel-every, a nonzero RGB fraction or transport strength");
    }
    require(render.scatter >= 0 && render.scatter <= 1, "--blue-noise must be in [0,1]");
    require(!render.allocation.checkerboard || render.allocation.low, "--checkerboard requires --allocate");
    require(render.edge_proposals.empty() || render.allocation.low, "--edge-proposals requires --allocate");
    if (render.allocation.low) {
        require(opt.optical.enabled, "--allocate requires --warp-resample");
        require(!render.recurrence.group && render.scatter == 0, "--allocate requires recurrence and blue noise off");
    }
    const auto check_tile = [&](const auto& v) {
        require(render.scatter == 0 || (v.tile > 1 && !v.interpolate),
                "positive --blue-noise requires tile > 1 and no interpolation in every variant");
        require(!render.allocation.low || (v.tile > 1 && !v.interpolate),
                "--allocate requires tile > 1 and no interpolation in every variant");
    };
    if (!opt.variants.empty()) {
        require(!seen.count("--tile") && !render.interpolate, "--variant replaces --tile and --interpolate");
        require(opt.samples.empty() || !train.phases.empty(), "--samples with --variant requires --train");
        for (const auto& v : opt.variants) {
            require(v.tile > 1 || !v.interpolate, v.name + ": interpolation requires tile > 1");
            check_tile(v);
            check_eval_count(render, v.samples.back(), v.name);
        }
    } else {
        require(render.tile > 1 || !render.interpolate, "--interpolate requires --tile > 1");
        check_tile(render);
    }
    return opt;
}

void check_views(Options& opt, size_t count) {
    require(count > 0, "no test views");
    if (opt.views.empty()) {
        opt.views.resize(opt.viewer ? 1 : count);
        std::iota(opt.views.begin(), opt.views.end(), 0);
    }
    if (!opt.viewer && opt.timing_views.empty()) {
        for (int index : {0, 8, 16}) if (size_t(index) < count) opt.timing_views.push_back(index);
    }
    for (const auto* list : {&opt.views, &opt.timing_views}) {
        for (int index : *list)
            require(size_t(index) < count, "test view " + std::to_string(index) + " outside dataset of "
                                          + std::to_string(count) + " test views");
    }
}

void verify_reload(const Model& before, const Model& after) {
    const auto& a = before.field;
    const auto& b = after.field;
    if (before.step != after.step || before.width != after.width || before.fp16 != after.fp16
        || before.quadrature != after.quadrature || before.offsets != after.offsets || a.samples != b.samples
        || a.degree != b.degree || a.powers != b.powers || a.refinement != b.refinement
        || !before.proposal_params.equal(after.proposal_params) || !before.magnitudes.equal(after.magnitudes)
        || !a.params.equal(b.params) || !std::equal(a.tables.begin(), a.tables.end(), b.tables.begin(), b.tables.end(),
                                                   [](const Tensor& x, const Tensor& y) { return x.equal(y); }))
        throw std::runtime_error("field.pt reload does not match the trained field");
}

// JSON strings are UTF-8. Escaping all controls also covers tabs and line breaks in paths.
void quote(std::ostream& out, const std::string& s) {
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (unsigned char c : s) {
        if (c < 32) out << "\\u00" << hex[c >> 4] << hex[c & 15];
        else {
            if (c == '"' || c == '\\') out << '\\';
            out << c;
        }
    }
    out << '"';
}

template<class T>
void array(std::ostream& out, const std::vector<T>& values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) throw std::runtime_error("non-finite value in evaluation results");
        if (i) out << ',';
        out << values[i];
    }
    out << ']';
}

void metadata(std::ostream& out, const Options& o, const Scene& scene, const Model& model, int64_t start_step,
              double seconds, const char* gpu) {
    out << std::boolalpha << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "{\n  \"gpu\": "; quote(out, gpu);
    out << ",\n  \"data\": "; quote(out, o.data.u8string());
    if (o.init_width) out << ",\n  \"init_width\": " << o.init_width << ", \"seed\": 42";
    else { out << ",\n  \"checkpoint\": "; quote(out, o.checkpoint.u8string()); }
    out << ",\n  \"width\": " << scene.width << ", \"height\": " << scene.height << ", \"mlp_width\": " << model.width
        << ",\n  \"start_step\": " << start_step << ", \"step\": " << model.step
        << ",\n  \"quadrature\": "; array(out, model.quadrature);
    out << ", \"coarse_centroids\": " << o.coarse_centroids;
    out << ", \"proposal_powers\": "; array(out, model.field.powers);
    out << ", \"sparse_refinement\": " << model.field.refinement;
    out << ",\n  \"warp_resample\": " << model.field.optical.enabled
        << ", \"optical_blend\": " << model.field.optical.blend
        << ", \"quantile_pad\": " << model.field.optical.pad;
    const auto& table = model.field.tables.back();
    const bool quantized = model.grid_format != GridFormat::Default;
    const bool fp16 = !quantized && model.fp16;
    const char* format = model.grid_format == GridFormat::Int8 ? "int8" :
                         model.grid_format == GridFormat::Fp4 ? "fp4" : fp16 ? "fp16" : "fp32";
    const int64_t bytes = quantized
        ? pipeline::quant_grid_bytes(table.size(0), model.offsets.back().size() - 1, model.grid_format)
        : table.numel() * (fp16 ? 2 : 4);
    out << ",\n  \"fp16_final_grid\": " << fp16 << ", \"final_grid_format\": \"" << format << '"'
        << ", \"final_grid_bytes\": " << bytes << ", \"packed_grid_math\": " << o.packed_grid_math
        << ", \"tensor_proposals\": " << model.field.tensor_proposals
        << ", \"blue_noise\": " << o.render.scatter;
    out << ", \"edge_proposals\": "; array(out, o.render.edge_proposals);
    const auto allocation = o.render.allocation;
    out << ", \"checkerboard\": " << allocation.checkerboard;
    const auto teacher_settings = [&] {
        out << ", \"teacher\": "; quote(out, o.teacher.u8string());
        out << ", \"teacher_samples\": "; array(out, o.teacher_samples);
        out << ", \"teacher_quadrature\": "; array(out, o.teacher_quadrature);
        out << ", \"teacher_fp16_final_grid\": " << o.teacher_fp16
            << ", \"teacher_tensor_proposals\": " << o.teacher_tensor_proposals;
    };
    if (o.render.refine_tiles) {
        out << ",\n  \"refine_tiles\": " << o.render.refine_tiles << ", \"refine_stride\": " << o.render.refine_stride;
        out << ", \"refinement_warp_resample\": " << o.render.teacher->field.optical.enabled;
        teacher_settings();
    }
    if (allocation.low) {
        constexpr const char* metrics[] = {"relative_spread", "neighbor_disagreement", "combined", "hash_control"};
        out << ",\n  \"allocation\": {\"low\": " << allocation.low << ", \"percent\": " << allocation.percent
            << ", \"metric\": " << allocation.metric << ", \"metric_name\": \"" << metrics[allocation.metric] << "\"}";
    }
    out << ",\n  \"batch\": " << o.render.batch << ", \"recurrent\": [" << o.render.recurrence.group << ','
        << o.render.recurrence.splits << ',' << o.render.recurrence.criterion << ']'
        << ",\n  \"views\": "; array(out, o.views);
    out << ",\n  \"timing_views\": "; array(out, o.timing_views);
    out << ", \"rounds\": " << o.rounds;
    const auto& t = o.training;
    if (!t.phases.empty()) {
        const double steps_per_second = seconds > 0 ? (model.step - start_step) / seconds : 0;
        out << ",\n  \"training\": {\"seconds\": " << seconds << ", \"batch\": " << t.batch
            << ", \"steps_per_second\": " << steps_per_second << ", \"rays_per_second\": " << steps_per_second * t.batch
            << ", \"grid_period\": " << t.period << ", \"centered\": " << t.centered
            << ", \"fit_tile\": " << t.fit_tile << ", \"novel_every\": " << t.novel_every
            << ", \"alternate_samples\": " << t.alternate_samples
            << ", \"teacher_fraction\": " << t.fraction << ", \"strength\": " << t.strength
            << ", \"hazard_weight\": " << t.hazard_weight;
        if (!o.teacher.empty()) {
            const auto novel_batches = t.novel_every ? model.step / t.novel_every - start_step / t.novel_every : 0;
            const auto teacher_batches = t.fraction || t.strength ? model.step - start_step : novel_batches;
            out << ", \"novel_batches\": " << novel_batches << ", \"teacher_batches\": " << teacher_batches;
            teacher_settings();
        }
        out << ", \"samples\": "; array(out, model.field.samples);
        out << ", \"phases\": [";
        for (size_t i = 0; i < t.phases.size(); ++i) {
            if (i) out << ',';
            out << "{\"steps\":" << t.phases[i].first << ",\"lr\":" << t.phases[i].second << '}';
        }
        out << "]}";
    }
    out << ",\n  \"variants\": {\n";
}

void result(std::ostream& out, const Variant& v, const RenderOptions& render, int64_t rays, Evaluation eval) {
    const auto allocation = render.allocation;
    out << "    "; quote(out, v.name);
    out << ": {\"tile\": " << v.tile << ", \"interpolate\": " << v.interpolate << ", \"samples\": ";
    array(out, v.samples);
    if (allocation.low) {
        const int64_t high = allocation.high_rays(rays);
        const int64_t low = rays - high;
        const int64_t traced = allocation.traced_rays(rays);
        int64_t evaluations = high * v.samples.back() + (traced - high) * allocation.low;
        out << ",\n      \"high_rays\": " << high << ", \"low_rays\": " << low
            << ", \"traced_rays\": " << traced << ", \"reconstructed_pixels\": " << rays - traced;
        if (render.refine_tiles) {
            const int stride = render.refine_stride;
            const int64_t pixels = 16LL * render.refine_tiles;
            const int64_t teacher_rays = stride == 1 ? pixels : pixels / 2;
            const int64_t teacher_evaluations = teacher_rays * render.teacher->field.samples.back();
            evaluations += teacher_evaluations;
            out << ", \"ray_counts_scope\": \"base_pass\", \"refinement_proposal_rays\": " << pixels / (stride * stride)
                << ", \"refinement_rays\": " << teacher_rays
                << ", \"refinement_reconstructed_pixels\": " << pixels - teacher_rays
                << ", \"teacher_field_evaluations\": " << teacher_evaluations;
        }
        out << ", \"final_field_evaluations\": " << evaluations << ", \"mean_samples\": " << double(evaluations) / rays;
    }
    out << ",\n      \"psnr\": "; array(out, eval.psnr);
    out << ",\n      \"wall_ms\": "; array(out, eval.wall_ms);
    out << ",\n      \"stream_ms\": "; array(out, eval.stream_ms);
    const double psnr = std::accumulate(eval.psnr.begin(), eval.psnr.end(), 0.0) / eval.psnr.size();
    // Only reorder timings after serializing them in view-major, round-minor order.
    auto& wall = eval.wall_ms;
    std::sort(wall.begin(), wall.end());
    const double median = (wall[(wall.size() - 1) / 2] + wall[wall.size() / 2]) / 2;
    const double fps = 1000 / median;
    out << ",\n      \"mean_psnr\": " << psnr << ", \"median_wall_ms\": " << median << ", \"fps\": " << fps << '}';
    std::cout << v.name << ": " << std::fixed << std::setprecision(6) << psnr << " dB, "
              << std::setprecision(4) << median << " ms median wall, " << fps << " FPS" << std::endl;
}

void run(Options opt) {
    constexpr char source[] = "ZipNeRFCudaBackend/ZipNeRFCudaBackend/featurization/rtc";
    constexpr char cache[] = "build/native/rtc";
    require(fs::is_directory(source), "missing RTC sources; run zipnerf from the repository root");
    require(fs::is_directory(opt.data), "invalid --data directory: " + opt.data.u8string());
    if (!opt.init_width) require(fs::is_regular_file(opt.checkpoint), "invalid --checkpoint: " + opt.checkpoint.u8string());
    if (!opt.teacher.empty()) require(fs::is_regular_file(opt.teacher), "invalid --teacher: " + opt.teacher.u8string());
    fs::path saved;
    if (!opt.training.phases.empty()) {
        saved = opt.output / "field.pt";
        require(!fs::exists(saved), "refusing to overwrite " + saved.u8string());
    }
    if (!opt.viewer) fs::create_directories(opt.output);
    at::NoGradGuard no_grad;
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, 0));
    cudaDeviceProp gpu{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));
    fs::create_directories(cache);
    featurization::set_rtc_dirs(cache, source);
    const auto scene = load_scene(opt.data);
    require(opt.render.refine_tiles <= int64_t(scene.width / 4) * (scene.height / 4),
            "--refine-tiles exceeds the number of complete 4x4 blocks");
    check_views(opt, scene.test.size());
    if (opt.init_width) at::manual_seed(42);
    auto model = opt.init_width ? initialize_model(opt.init_width) : load_model(opt.checkpoint);
    const auto start_step = model.step;
    if (!opt.samples.empty()) model.field.samples = std::move(opt.samples);
    else check_field_count(opt, model.field.samples.back());
    if (!opt.powers.empty()) model.field.powers = std::move(opt.powers);
    else if (opt.optical.enabled) check_warp_powers(model.field.powers);
    if (opt.optical.enabled)
        require(model.field.refinement == 0, "--warp-resample requires a checkpoint with zero sparse refinement");
    if (!opt.quadrature.empty()) model.set_quadrature(opt.quadrature);
    else if (opt.coarse_centroids) check_centroid_rule(model.quadrature);
    require(!opt.packed_grid_math || model.fp16 || opt.fp16 || opt.grid_format != GridFormat::Default,
            "--packed-grid-math requires an FP16, INT8 or FP4 final grid");
    if (opt.tensor_proposals) check_tensor_proposals(gpu, model.quadrature, "--tensor-proposals");
    const bool named = !opt.variants.empty();
    if (!named && !opt.viewer)
        opt.variants.push_back({"default", opt.render.tile, opt.render.interpolate, model.field.samples});
    std::cout << gpu.name << ": " << scene.width << 'x' << scene.height << ", width " << model.width
              << ", step " << start_step << ", " << (opt.viewer ? scene.test.size() : opt.views.size())
              << " test views" << std::endl;
    std::optional<Model> teacher;
    if (!opt.teacher.empty()) {
        teacher.emplace(load_model(opt.teacher));
        if (!opt.teacher_samples.empty()) teacher->field.samples = opt.teacher_samples;
        else opt.teacher_samples = teacher->field.samples;
        if (!opt.teacher_quadrature.empty()) teacher->set_quadrature(opt.teacher_quadrature);
        else opt.teacher_quadrature = teacher->quadrature;
        if (opt.teacher_fp16) teacher->fp16 = true;
        else opt.teacher_fp16 = teacher->fp16;
        if (opt.teacher_tensor_proposals)
            check_tensor_proposals(gpu, teacher->quadrature, "--teacher-tensor-proposals");
        teacher->field.tensor_proposals = opt.teacher_tensor_proposals;
    }
    double seconds = 0;
    if (!opt.training.phases.empty()) {
        std::cout << "Training " << opt.training.phases.size() << " phase(s)..." << std::endl;
        if (opt.training.fit_tile) {
            model.field.tensor_proposals = opt.tensor_proposals;
            model.field.optical = opt.optical;
            if (opt.coarse_centroids) model.field.grids.back()->set_coarse_centroids(opt.coarse_centroids);
        }
        seconds = train(model, scene, opt.training, teacher ? &*teacher : nullptr);
        if (!opt.render.refine_tiles) teacher.reset();
        require(std::isfinite(seconds) && seconds >= 0, "invalid training duration");
        save_model(model, saved);
        auto reloaded = load_model(saved);
        verify_reload(model, reloaded);
        model = std::move(reloaded);
        std::cout << "Trained to step " << model.step << " in " << seconds << " s; verified " << saved.u8string() << std::endl;
    }
    if (opt.render.refine_tiles) {
        // Training already packs the frozen teacher when it uses supervision.
        if (!teacher->field.packed.defined()) teacher->pack();
        // Sparse pilots use the warp scan with the teacher's own centered histogram
        // quantiles. Keep the general sampler for learned schedules it cannot express.
        auto& field = teacher->field;
        if (opt.render.refine_stride > 1 && !field.refinement &&
            std::all_of(field.powers.begin(), field.powers.end(), [](double p) { return p == 1.0; }))
            field.optical.enabled = true;
        opt.render.teacher = &*teacher;
    }
    if (opt.fp16) model.fp16 = true;
    model.grid_format = opt.grid_format;
    model.field.tensor_proposals = opt.tensor_proposals;
    model.field.optical = opt.optical;
    if (opt.coarse_centroids) model.field.grids.back()->set_coarse_centroids(opt.coarse_centroids);
    if (opt.packed_grid_math) model.field.grids.back()->set_packed_grid_math(true);
    if (opt.viewer) {
        Renderer renderer(model, scene, std::move(opt.render));
        view_model(renderer, scene, opt.views.front());
        return;
    }
    const auto results = opt.output / "results.json";
    const auto pending = opt.output / "results.json.tmp";
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(pending, std::ios::binary);
    metadata(out, opt, scene, model, start_step, seconds, gpu.name);
    for (size_t i = 0; i < opt.variants.size(); ++i) {
        const auto& v = opt.variants[i];
        std::cout << '[' << i + 1 << '/' << opt.variants.size() << "] " << v.name << ": samples ";
        array(std::cout, v.samples);
        std::cout << ", tile " << v.tile << (v.interpolate ? " linear" : "") << std::endl;
        if (i) out << ",\n";
        // evaluate_model releases its graph before the renderer and field schedule change.
        model.field.samples = v.samples;
        opt.render.tile = v.tile;
        opt.render.interpolate = v.interpolate;
        Renderer renderer(model, scene, opt.render);
        result(out, v, opt.render, scene.local.size(0),
               evaluate_model(renderer, scene, opt.views, opt.timing_views, opt.rounds,
                              named ? opt.output / v.name : opt.output));
    }
    out << "\n  }\n}\n";
    out.close();
    fs::rename(pending, results);
    std::cout << "Wrote " << results.u8string() << std::endl;
}
} // namespace
} // namespace zipnerf::app

int wmain(int argc, wchar_t** argv) {
    using namespace zipnerf::app;
    try {
        if (argc == 2 && std::wstring_view(argv[1]) == L"--help") {
            std::cout << usage;
            return 0;
        }
        run(parse(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "zipnerf: " << e.what() << "\nSee zipnerf --help for usage.\n";
        return 1;
    }
}
