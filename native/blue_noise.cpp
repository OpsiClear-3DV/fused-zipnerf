#include "app.h"

#include <ATen/ops/empty.h>
#include <array>
#include <cmath>
#include <random>

namespace zipnerf::app {
namespace {

constexpr int side = 32;
constexpr int area = side * side;
constexpr int radius = 9;
constexpr double sigma = 1.5;

// Fixed-point weights make every insertion exactly reversible. Beyond the
// stencil the Gaussian rounds to zero, and the full stencil sum fits in int.
struct Gaussian {
    int weight[2 * radius + 1][2 * radius + 1];
    int sum = 0;

    Gaussian() {
        for (int y = -radius; y <= radius; ++y) {
            for (int x = -radius; x <= radius; ++x) {
                const double g = std::exp(-(x * x + y * y) / (2 * sigma * sigma));
                const int w = static_cast<int>(g * (1 << 24) + 0.5);
                weight[y + radius][x + radius] = w;
                sum += w;
            }
        }
    }
};

struct Pattern {
    const Gaussian& kernel;
    std::array<bool, area> occupied{};
    std::array<int, area> energy{};

    void set(int p, bool value) {
        occupied[p] = value;
        const int sign = value ? 1 : -1;
        for (int y = -radius; y <= radius; ++y) {
            const int row = ((p / side + y + side) % side) * side;
            for (int x = -radius; x <= radius; ++x) {
                const int col = (p + x + side) % side;
                energy[row + col] += sign * kernel.weight[y + radius][x + radius];
            }
        }
    }

    int extremum(bool cluster) const {
        int best = -1;
        for (int i = 0; i < area; ++i) {
            if (occupied[i] != cluster) continue;
            if (best < 0 || (cluster ? energy[i] > energy[best] : energy[i] < energy[best])) best = i;
        }
        return best;
    }
};

std::array<int, area> make_ranks() {
    const Gaussian kernel;
    Pattern pattern{kernel};
    constexpr int seeds = area / 10;
    std::mt19937 rng(0x5eed);
    for (int n = 0; n < seeds;) {
        const int p = rng() % area;
        if (pattern.occupied[p]) continue;
        pattern.set(p, true);
        ++n;
    }

    // Require a strict decrease in pair energy so equal-energy swaps cannot cycle.
    for (;;) {
        const int from = pattern.extremum(true);
        pattern.set(from, false);
        const int to = pattern.extremum(false);
        if (pattern.energy[to] >= pattern.energy[from]) {
            pattern.set(from, true);
            break;
        }
        pattern.set(to, true);
    }

    std::array<int, area> ranks;
    auto sparse = pattern;
    for (int r = seeds - 1; r >= 0; --r) {
        const int p = sparse.extremum(true);
        ranks[p] = r;
        sparse.set(p, false);
    }
    for (int r = seeds; r < area / 2; ++r) {
        const int p = pattern.extremum(false);
        ranks[p] = r;
        pattern.set(p, true);
    }
    // Above half coverage, distribute the remaining holes as blue noise.
    for (int i = 0; i < area; ++i) {
        pattern.occupied[i] = !pattern.occupied[i];
        pattern.energy[i] = kernel.sum - pattern.energy[i];
    }
    for (int r = area / 2; r < area; ++r) {
        const int p = pattern.extremum(true);
        ranks[p] = r;
        pattern.set(p, false);
    }
    return ranks;
}

} // namespace

Tensor blue_noise_phases(const Scene& scene, const Tensor& pixels, double strength) {
    static const auto ranks = make_ranks();
    auto tile = at::empty({area}, at::device(at::kCPU).dtype(at::kFloat));
    auto* phases = tile.data_ptr<float>();
    const double scale = strength / area;
    for (int i = 0; i < area; ++i) {
        phases[i] = static_cast<float>((ranks[i] - 0.5 * (area - 1)) * scale);
    }

    // pixels contains row-major image indices listed in Morton order.
    auto y = pixels.floor_divide(scene.width).bitwise_and_(side - 1);
    auto x = pixels.remainder(scene.width).bitwise_and_(side - 1);
    return tile.to(pixels.device()).index_select(0, y.mul_(side).add_(x));
}

} // namespace zipnerf::app
