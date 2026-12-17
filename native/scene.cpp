#include "app.h"

#include <ATen/ATen.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>

namespace zipnerf::app {
namespace {
// COLMAP binary models use little-endian scalars and no record padding.
template<class T>
T read(std::ifstream& in) {
    T value;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    TORCH_CHECK(in, "Truncated COLMAP record");
    return value;
}

struct Camera {
    uint64_t width, height;
    double fx, fy, cx, cy;
};

Camera read_camera(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    TORCH_CHECK(in, "Cannot open ", path.string());
    TORCH_CHECK(read<uint64_t>(in) == 1 && read<uint32_t>(in) == 1 && read<int32_t>(in) == 1,
                "Expected a single COLMAP PINHOLE camera with ID 1 in ", path.string());
    Camera c{read<uint64_t>(in), read<uint64_t>(in), read<double>(in), read<double>(in),
             read<double>(in), read<double>(in)};
    TORCH_CHECK(c.width && c.height && c.fx > 0 && c.fy > 0 && c.cx == c.width * 0.5 && c.cy == c.height * 0.5,
                "Expected centered PINHOLE intrinsics in ", path.string());
    return c;
}

struct Image {
    std::array<double, 4> q;
    std::array<double, 3> t;
    std::string name;
};

std::vector<Image> read_images(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    TORCH_CHECK(in, "Cannot open ", path.string());
    const auto bytes = fs::file_size(path);
    const auto count = read<uint64_t>(in);
    // Two IDs, seven doubles, a NUL-terminated name and a uint64 point count.
    TORCH_CHECK(count > 0 && count <= (bytes - 8) / 73, "Invalid image count in ", path.string());
    std::vector<Image> images(count);
    for (auto& image : images) {
        read<uint32_t>(in); // image ID
        image.q = read<decltype(image.q)>(in);
        image.t = read<decltype(image.t)>(in);
        TORCH_CHECK(read<uint32_t>(in) == 1, "Unknown camera in ", path.string());
        std::getline(in, image.name, '\0');
        const auto points = read<uint64_t>(in);
        // Skip the (x, y, point3D_id) tuples without loading the reconstruction.
        TORCH_CHECK(points <= (bytes - static_cast<uint64_t>(in.tellg())) / 24,
                    "Truncated image observations in ", path.string());
        in.seekg(static_cast<std::streamoff>(points * 24), std::ios::cur);
    }
    std::sort(images.begin(), images.end(), [](const Image& a, const Image& b) { return a.name < b.name; });
    return images;
}

void camera_to_world(const Image& image, double* pose) {
    // COLMAP stores world-to-camera (qw, qx, qy, qz), t. Invert as [R^T | -R^T t].
    const auto [w, x, y, z] = image.q;
    const double norm2 = w*w + x*x + y*y + z*z;
    TORCH_CHECK(norm2 > 0, "Invalid quaternion for ", image.name);
    const double s = 2.0 / norm2;
    pose[0] = 1 - s*(y*y + z*z);
    pose[1] = s*(x*y + w*z);
    pose[2] = s*(x*z - w*y);
    pose[4] = s*(x*y - w*z);
    pose[5] = 1 - s*(x*x + z*z);
    pose[6] = s*(y*z + w*x);
    pose[8] = s*(x*z + w*y);
    pose[9] = s*(y*z - w*x);
    pose[10] = 1 - s*(x*x + y*y);
    for (int i = 0; i < 12; i += 4)
        pose[i+3] = -(pose[i]*image.t[0] + pose[i+1]*image.t[1] + pose[i+2]*image.t[2]);
}

Tensor aligned_poses(const std::vector<Image>& images) {
    auto poses = at::empty({static_cast<int64_t>(images.size()), 3, 4}, at::kDouble);
    for (size_t i = 0; i < images.size(); ++i)
        camera_to_world(images[i], poses.data_ptr<double>() + 12*i);

    auto centers = poses.select(2, 3);
    centers.sub_(centers.mean(0));
    // Match the reference's general LAPACK eigensolver (eigh can choose different signs).
    auto [values, vectors] = at::linalg_eig(centers.t().mm(centers));
    auto basis = at::real(vectors).t().index_select(0, at::real(values).argsort(-1, true));
    if (at::linalg_det(basis).item<double>() < 0) basis[2].neg_();

    // The two OpenGL camera-column flips cancel except in the up test: OpenGL
    // up is minus COLMAP column 1. A negative mean up-Z flips both world rows.
    if (basis[2].dot(poses.select(2, 1).mean(0)).item<double>() > 0) basis.slice(0, 1).neg_();
    // Map aligned (X,Y,Z) to (X,-Z,Y), then fit translations alone to the unit cube.
    const auto rotation = at::stack({basis[0], basis[2].neg(), basis[1]});
    auto aligned = at::matmul(rotation, poses);
    auto positions = aligned.select(2, 3);
    const double extent = positions.abs().max().item<double>();
    TORCH_CHECK(extent > 0 && std::isfinite(extent), "Degenerate COLMAP camera positions");
    positions.mul_(1.0 / extent);
    return aligned.to(at::kFloat);
}

Tensor local_directions(int width, int height, double fx, double fy) {
    const auto options = at::TensorOptions().device(at::kCUDA).dtype(at::kFloat);
    const auto axis = [options](int size, double focal) {
        const double edge = (size * 0.5 - 0.5) / focal;
        return at::linspace(-edge, edge, size, options);
    };
    auto rays = at::empty({height, width, 3}, options);
    rays.select(2, 0).copy_(axis(width, fx));
    rays.select(2, 1).copy_(axis(height, fy).unsqueeze(1));
    rays.select(2, 2).fill_(1.0);
    return rays.view({-1, 3});
}

Warp garden_warp() {
    constexpr double near_plane = 1e-6, far_plane = 1e6, p = -1.5, premult = 2.0;
    // Evaluate the power ladder in float32, including the step below its asymptote.
    const auto warp = [=](double distance) {
        const float x = static_cast<float>(distance) * static_cast<float>(premult);
        const float base = x / static_cast<float>(1.0 - p) + 1.0f;
        return static_cast<float>((1.0 - p) / p) * (std::pow(base, static_cast<float>(p)) - 1.0f);
    };
    const float limit = std::nextafter(static_cast<float>((p - 1.0) / p), 0.0f);
    return {near_plane, far_plane, warp(near_plane), warp(far_plane), p, premult, limit};
}
} // namespace

Scene load_scene(const fs::path& root) {
    const auto sparse = root / "sparse" / "0";
    const auto camera = read_camera(sparse / "cameras.bin");
    const auto images = read_images(sparse / "images.bin");
    const auto poses = aligned_poses(images);

    Scene scene{};
    const size_t holdout = (images.size() + 7) / 8;
    scene.test.reserve(holdout);
    scene.train.reserve(images.size() - holdout);
    for (size_t i = 0; i < images.size(); ++i) {
        auto path = root / "images_4" / fs::u8path(images[i].name);
        if (!fs::is_regular_file(path)) {
            path.replace_extension(".png");
            TORCH_CHECK(fs::is_regular_file(path), "Missing images_4 photo for ", images[i].name);
        }
        auto& split = i % 8 == 0 ? scene.test : scene.train;
        split.push_back({std::move(path), poses[static_cast<int64_t>(i)]});
    }

    // The two pre-downscaled dimensions round independently; neither focal
    // length can be inferred by simply dividing the original by four.
    std::tie(scene.width, scene.height) = photo_size(scene.test.front().image);
    const double fx = camera.fx * (static_cast<double>(scene.width) / camera.width);
    const double fy = camera.fy * (static_cast<double>(scene.height) / camera.height);
    scene.local = local_directions(scene.width, scene.height, fx, fy);
    scene.radius = (1.0 / fx + 1.0 / fy) / std::sqrt(12.0);
    scene.warp = garden_warp();
    return scene;
}
} // namespace zipnerf::app
