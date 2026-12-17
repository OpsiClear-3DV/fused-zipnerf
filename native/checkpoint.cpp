#include "app.h"

#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <c10/util/ScopeExit.h>
#include <c10/util/accumulate.h>
#include <caffe2/serialize/inline_container.h>
#include <torch/csrc/jit/serialization/import_read.h>
#include <torch/csrc/jit/serialization/pickler.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <system_error>
#include <type_traits>
#include <utility>

namespace zipnerf::app {
namespace {
using Dict = c10::impl::GenericDict;
using c10::IValue;

// Standalone fields vary the view width, not the hash ladder or density network.
constexpr int density = 64, bottleneck = 256, degree = 4;
struct Grid {
    int levels, channels;
    constexpr int inputs() const { return levels * (channels + 1); }
};
constexpr std::array<Grid, 3> layout{{{6, 1}, {8, 1}, {10, 4}}};
constexpr int64_t padded(int64_t count) { return (count + 3) / 4 * 4; }
constexpr int64_t proposal_size() {
    int64_t count = 0;
    for (size_t i = 0; i + 1 < layout.size(); ++i) count += density * (layout[i].inputs() + 2) + 1;
    return padded(count);
}

int64_t nerf_size(int width) {
    int64_t count = 0;
    for (const auto& param : mlp::nerf_mlp_parameters(layout.back().inputs(), density, bottleneck, width, degree))
        count += c10::multiply_integers(std::get<1>(param));
    return padded(count);
}

IValue required(const Dict& dict, const std::string& key) {
    const auto it = dict.find(key);
    TORCH_CHECK(it != dict.end(), "Checkpoint is missing ", key);
    return it->value();
}

int64_t integer(const IValue& value, const char* name) {
    TORCH_CHECK(value.isInt(), "Expected integer checkpoint value for ", name);
    return value.toInt();
}

template<class T>
std::vector<T> settings(const Dict& dict, const char* key, std::vector<T> values, T low, T high) {
    const auto it = dict.find(key);
    if (it == dict.end()) return values;
    const auto& value = it->value();
    TORCH_CHECK(value.isList() || value.isTuple(), "Expected a sequence for ", key);
    auto items = value.isList() ? value.toListRef() : value.toTupleRef().elements().asArrayRef();
    TORCH_CHECK(items.size() == values.size(), "Wrong number of values for ", key);
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        const double number = std::is_same_v<T, double> && item.isDouble()
            ? item.toDouble() : static_cast<double>(integer(item, key));
        TORCH_CHECK(number >= low && number <= high, "Invalid checkpoint ", key, " at index ", i);
        values[i] = static_cast<T>(number);
    }
    return values;
}

Tensor parameter(const Dict& state, const std::string& key) {
    auto value = required(state, key);
    TORCH_CHECK(value.isTensor(), "Expected tensor for ", key);
    return std::move(value).toTensor();
}

std::string table_key(size_t i) { return "grids." + std::to_string(i) + ".table"; }

template<class T>
c10::impl::GenericList plain_list(const std::vector<T>& values) {
    c10::impl::GenericList list(c10::AnyType::get());
    list.reserve(values.size());
    for (auto v : values) list.push_back(v);
    return list;
}
} // namespace

std::vector<Tensors> proposal_views(const Tensor& flat) {
    TORCH_CHECK(flat.is_cuda() && flat.scalar_type() == at::kFloat && flat.is_contiguous() && flat.dim() == 1 &&
                flat.numel() == proposal_size(), "Invalid flat proposal MLP buffer");
    int64_t offset = 0;
    auto take = [&](int64_t count) {
        auto part = flat.narrow(0, offset, count);
        offset += count;
        return part;
    };
    std::vector<Tensors> views(layout.size() - 1);
    for (size_t i = 0; i < views.size(); ++i) {
        const int inputs = layout[i].inputs();
        auto& layers = views[i];
        layers.reserve(4);
        layers.push_back(take(density * inputs).view({density, inputs}));
        layers.push_back(take(density));
        layers.push_back(take(density));
        layers.push_back(take(1));
    }
    return views;
}

void Model::set_quadrature(const std::vector<int>& rules) {
    TORCH_CHECK(rules.size() == layout.size(), "Expected one quadrature rule per grid");
    for (int n : rules) TORCH_CHECK(n == 1 || n == 2 || n == 6, "Grid quadrature must be 1, 2 or 6");
    grids.resize(layout.size());
    field.grids.resize(layout.size());
    quadrature.resize(layout.size());
    for (size_t i = 0; i < layout.size(); ++i) {
        if (grids[i] && quadrature[i] == rules[i]) continue;
        const auto [levels, channels] = layout[i];
        std::vector<int64_t> sizes(levels), entries(levels);
        for (int j = 0; j < levels; ++j) {
            sizes[j] = 16LL << j;
            entries[j] = (offsets[i][j + 1] - offsets[i][j]) / channels;
        }
        grids[i] = std::make_unique<featurization::Featurizer>(static_cast<int>(i), sizes, entries, channels,
                                                              i + 1 < layout.size() ? density : 0, rules[i]);
        field.grids[i] = grids[i].get();
        quadrature[i] = rules[i];
    }
}

void Model::pack() {
    field.packed_grid.reset();
    field.packed = network->pack(field.params);
    field.view_weights = network->pack_view_weights(field.packed);
    if (grid_format != pipeline::GridFormat::Default)
        field.packed_grid = pipeline::pack_quant_grid(field.tables.back(), offsets.back(), grid_format);
    else if (fp16)
        field.packed_grid = field.tables.back().to(at::kHalf);
}

void prepare_model(Model& model) {
    auto& field = model.field;
    TORCH_CHECK(model.width == 64 || model.width == 128 || model.width == 256, "Unsupported view width: ", model.width);
    // A new field gets uninitialized grids and scales, but zeroed optimizer lanes, biases and padded columns.
    const bool fresh = field.tables.empty();
    if (fresh) field.tables.resize(layout.size());
    TORCH_CHECK(field.tables.size() == layout.size(), "Expected three grid tables");
    const auto options = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA);
    auto storage = [&](Tensor& t, const std::string& key, at::IntArrayRef shape, bool zero = false) {
        if (fresh) {
            t = zero ? at::zeros(shape, options) : at::empty(shape, options);
            return;
        }
        TORCH_CHECK(t.scalar_type() == at::kFloat && t.sizes() == shape && t.is_contiguous(),
                    "Expected contiguous float32 ", key, " of shape ", shape, ", got ", t.scalar_type(), " ", t.sizes());
    };

    field.degree = degree;
    storage(model.proposal_params, "proposal_mlp_params", {proposal_size()}, true);
    storage(field.params, "nerf_mlp_params", {nerf_size(model.width)}, true);
    int64_t total_levels = 0;
    model.offsets.resize(layout.size());
    for (size_t i = 0; i < layout.size(); ++i) {
        const auto [levels, channels] = layout[i];
        auto& offsets = model.offsets[i];
        offsets.resize(levels + 1);
        for (int j = 0; j < levels; ++j) {
            const int64_t side = 16LL << j;
            const auto entries = std::min<int64_t>(side * side * side, 1LL << 21);
            offsets[j + 1] = offsets[j] + entries * channels;
        }
        storage(field.tables[i], table_key(i), {offsets.back() / channels, channels});
        total_levels += levels;
    }
    storage(model.magnitudes, "scale_magnitudes", {total_levels});
    if (model.magnitudes.is_cpu()) {
        const auto* scale = model.magnitudes.data_ptr<float>();
        for (int64_t i = 0; i < total_levels; ++i)
            TORCH_CHECK(std::isfinite(scale[i]) && scale[i] > 0, "Invalid scale magnitude at level ", i);
    }
    if (!fresh) {
        model.proposal_params = model.proposal_params.cuda();
        field.params = field.params.cuda();
        model.magnitudes = model.magnitudes.cuda();
        for (auto& table : field.tables) table = table.cuda();
    }
    field.proposal = proposal_views(model.proposal_params);
    field.scales.resize(layout.size());
    int64_t first = 0;
    for (size_t i = 0; i < layout.size(); ++i) {
        field.scales[i] = model.magnitudes.narrow(0, first, layout[i].levels);
        first += layout[i].levels;
    }
    model.set_quadrature(model.quadrature);
    model.network = std::make_unique<mlp::NerfMlp>(layout.back().inputs(), density, bottleneck, model.width, degree);
    field.mlp = model.network.get();
}

Model load_model(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    TORCH_CHECK(file, "Cannot open checkpoint: ", path.string());
    caffe2::serialize::PyTorchStreamReader reader(&file);
    auto root = torch::jit::readArchiveAndTensors("data", "", "", std::nullopt, std::nullopt,
                                                at::Device(at::kCPU), reader);
    TORCH_CHECK(root.isGenericDict(), "Expected checkpoint dictionary");
    const auto dict = root.toGenericDict();
    const auto state_value = required(dict, "model_state_dict");
    TORCH_CHECK(state_value.isGenericDict(), "Expected model_state_dict dictionary");
    const auto state = state_value.toGenericDict();
    TORCH_CHECK(state.size() == layout.size() + 3, "Expected three grids, two MLPs and scale magnitudes");

    Model model;
    auto& field = model.field;
    const auto width = dict.contains("view_width") ? integer(dict.at("view_width"), "view_width") : 256;
    TORCH_CHECK(width == 64 || width == 128 || width == 256, "Unsupported view width: ", width);
    model.width = static_cast<int>(width);
    model.step = integer(required(dict, "num_iterations_trained"), "num_iterations_trained");
    TORCH_CHECK(model.step >= 0, "Negative checkpoint training step");
    if (dict.contains("fp16_final_grid")) {
        auto flag = dict.at("fp16_final_grid");
        TORCH_CHECK(flag.isBool(), "Expected boolean fp16_final_grid");
        model.fp16 = flag.toBool();
    }
    model.quadrature = settings(dict, "grid_quadrature", {6, 6, 6}, 1, 6);
    field.samples = settings(dict, "n_samples", {64, 64, 32}, 2, 64);
    field.powers = settings(dict, "proposal_powers", {1.0, 1.0}, 0.25, 4.0);
    const auto refinement = dict.contains("sparse_refinement") ? integer(dict.at("sparse_refinement"), "sparse_refinement") : 0;
    TORCH_CHECK(refinement >= 0 && refinement <= 2, "Invalid sparse_refinement");
    field.refinement = static_cast<int>(refinement);

    model.proposal_params = parameter(state, "proposal_mlp_params");
    field.params = parameter(state, "nerf_mlp_params");
    model.magnitudes = parameter(state, "scale_magnitudes");
    field.tables.reserve(layout.size());
    for (size_t i = 0; i < layout.size(); ++i) field.tables.push_back(parameter(state, table_key(i)));
    prepare_model(model);
    return model;
}

void save_model(const Model& model, const fs::path& path) {
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    FILE* file = nullptr;
    const auto error = _wfopen_s(&file, path.c_str(), L"wbx");
    TORCH_CHECK(!error, "Cannot create new checkpoint: ", path.string(), " (", std::generic_category().message(error), ")");
    auto cleanup = c10::make_scope_exit([&] {
        if (file) std::fclose(file);
        std::error_code ec;
        fs::remove(path, ec);
    });
    {
        const auto& field = model.field;
        Dict state(c10::StringType::get(), c10::TensorType::get());
        state.insert("proposal_mlp_params", model.proposal_params.cpu());
        state.insert("nerf_mlp_params", field.params.cpu());
        state.insert("scale_magnitudes", model.magnitudes.cpu());
        for (size_t i = 0; i < layout.size(); ++i) state.insert(table_key(i), field.tables[i].cpu());
        Dict root(c10::StringType::get(), c10::AnyType::get());
        root.insert("model_state_dict", std::move(state));
        root.insert("view_width", model.width);
        root.insert("num_iterations_trained", model.step);
        root.insert("n_samples", plain_list(field.samples));
        root.insert("proposal_powers", plain_list(field.powers));
        root.insert("sparse_refinement", field.refinement);
        root.insert("grid_quadrature", plain_list(model.quadrature));
        root.insert("fp16_final_grid", model.fp16);

        // Plain lists and untagged dictionaries avoid TorchScript globals in a weights-only archive.
        std::string metadata;
        torch::jit::Pickler pickle([&](const char* p, size_t n) { metadata.append(p, n); },
                                   nullptr, nullptr, nullptr, nullptr, false);
        pickle.protocol();
        pickle.pushIValue(root);
        pickle.stop();
        caffe2::serialize::PyTorchStreamWriter archive([&](const void* p, size_t n) {
            return std::fwrite(p, 1, n, file);
        });
        archive.writeRecord("data.pkl", metadata.data(), metadata.size());
        size_t index = 0;
        for (const auto& tensor : pickle.tensorData()) {
            const auto& storage = tensor.storage();
            archive.writeRecord("data/" + std::to_string(index++), storage.data(), storage.nbytes());
        }
        archive.writeEndOfFile();
    }
    TORCH_CHECK(std::fclose(std::exchange(file, nullptr)) == 0, "Failed to close checkpoint: ", path.string());
    cleanup.release();
}
} // namespace zipnerf::app
