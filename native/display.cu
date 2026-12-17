#include "viewer.h"

#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>

namespace zipnerf::app {
namespace {
__device__ unsigned char channel(float value) {
    return __float2uint_rn(fminf(255.f, fmaxf(0.f, value * 255.f)));
}

__global__ void pack_pixels(const float3* rgb, uchar4* bgra, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float3 pixel = rgb[i];
    bgra[i] = make_uchar4(channel(pixel.z), channel(pixel.y), channel(pixel.x), 255);
}

// Numeric glyph IDs 0-9 are the digits themselves. Each row is five bits,
// most significant bit on the left, followed by one blank column.
enum Glyph : unsigned char { Dot = 10, F, P, S, D, X, Slash, LowerS, Greater, LowerM, A, U, E, Space };
__device__ __constant__ unsigned char font[][7] = {
    {14, 17, 19, 21, 25, 17, 14}, // 0
    { 4, 12,  4,  4,  4,  4, 14}, // 1
    {14, 17,  1,  2,  4,  8, 31}, // 2
    {30,  1,  1, 14,  1,  1, 30}, // 3
    { 2,  6, 10, 18, 31,  2,  2}, // 4
    {31, 16, 16, 30,  1,  1, 30}, // 5
    {14, 16, 16, 30, 17, 17, 14}, // 6
    {31,  1,  2,  4,  8,  8,  8}, // 7
    {14, 17, 17, 14, 17, 17, 14}, // 8
    {14, 17, 17, 15,  1,  1, 14}, // 9
    { 0,  0,  0,  0,  0,  6,  6}, // .
    {31, 16, 16, 30, 16, 16, 16}, // F
    {30, 17, 17, 30, 16, 16, 16}, // P
    {15, 16, 16, 14,  1,  1, 30}, // S
    {30, 17, 17, 17, 17, 17, 30}, // D
    {17, 17, 10,  4, 10, 17, 17}, // X
    { 1,  1,  2,  4,  8, 16, 16}, // /
    { 0,  0, 15, 16, 14,  1, 30}, // s
    {16,  8,  4,  2,  4,  8, 16}, // >
    { 0,  0, 26, 21, 21, 17, 17}, // m
    {14, 17, 17, 31, 17, 17, 17}, // A
    {17, 17, 17, 17, 17, 17, 14}, // U
    {31, 16, 16, 30, 16, 16, 31}, // E
    {}
};

constexpr int columns = 11, lines = 3, line_height = 11;
constexpr int panel_width = columns * 6 + 6, panel_height = lines * line_height, inset = 4;

// Up to four integer digits followed by tenths (rates) or hundredths (ms).
__device__ int write_value(unsigned char* text, float value, unsigned scale) {
    const unsigned n = min(__float2uint_rn(value * scale), 10000u * scale - 1);
    int length = 0;
    for (unsigned place = 1000 * scale; place; place /= 10) {
        if (place <= scale || n >= place) text[length++] = n / place % 10;
        if (place == scale) text[length++] = Dot;
    }
    return length;
}

__device__ void format_line(unsigned char* text, int line, const FrameStats& stats) {
    for (int i = 0; i < columns; ++i) text[i] = Space;
    if (line == 0 && stats.paused) {
        text[0] = P; text[1] = A; text[2] = U; text[3] = S; text[4] = E; text[5] = D;
    } else if (line == 0) {
        const int end = write_value(text, stats.fps, 10);
        text[end + 1] = F; text[end + 2] = P; text[end + 3] = S;
    } else if (line == 1) {
        text[0] = D; text[1] = X;
        const int end = 3 + write_value(text + 3, stats.presents, 10);
        text[end] = Slash; text[end + 1] = LowerS;
    } else {
        text[0] = Greater;
        const int end = 1 + write_value(text + 1, stats.render_ms, 100);
        text[end + 1] = LowerM; text[end + 2] = LowerS;
    }
}

// One block formats a line once; each thread expands one logical pixel.
__global__ void draw_hud(uchar4* bgra, int width, FrameStats stats, int scale) {
    const int line = blockIdx.x;
    __shared__ unsigned char text[columns];
    if (threadIdx.x == 0 && threadIdx.y == 0) format_line(text, line, stats);
    __syncthreads();

    const int x = int(threadIdx.x) - 3, y = int(threadIdx.y) - 2;
    uchar4 color = make_uchar4(26, 19, 14, 255);
    if (y >= 0 && y < 7 && x >= 0 && x < columns * 6 && (font[text[x / 6]][y] & (16u >> (x % 6)))) {
        color = make_uchar4(255, 248, 245, 255);
        if (line == 0) color = stats.paused ? make_uchar4(96, 201, 255, 255) : make_uchar4(195, 255, 114, 255);
    }
    const int offset = ((inset + line * line_height + threadIdx.y) * width + inset + threadIdx.x) * scale;
    for (int i = 0; i < scale; ++i)
        for (int j = 0; j < scale; ++j) bgra[offset + i * width + j] = color;
}
} // namespace

void pack_display(const float* rgb, unsigned char* bgra, int width, int height,
                  const FrameStats& stats, cudaStream_t stream) {
    constexpr int threads = 256;
    const int count = width * height;
    auto* output = reinterpret_cast<uchar4*>(bgra);
    pack_pixels<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        reinterpret_cast<const float3*>(rgb), output, count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int scale = width >= 1280 && height >= 720 ? 3 : 2;
    if (!stats.visible || width < (panel_width + 2 * inset) * scale ||
        height < (panel_height + 2 * inset) * scale) return;
    draw_hud<<<lines, dim3(panel_width, line_height), 0, stream>>>(output, width, stats, scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace zipnerf::app
