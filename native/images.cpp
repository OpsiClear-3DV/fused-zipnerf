#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "app.h"
#include <ATen/ops/empty.h>
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <climits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace zipnerf::app {
namespace {
using Microsoft::WRL::ComPtr;

struct Apartment {
    HRESULT status = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    ~Apartment() {
        if (SUCCEEDED(status)) CoUninitialize();
    }
};

void check(HRESULT hr, const char* operation, const fs::path& path) {
    if (SUCCEEDED(hr)) return;
    std::ostringstream message;
    message << operation << " failed for " << path.u8string() << " (HRESULT 0x"
            << std::hex << static_cast<unsigned long>(hr) << ')';
    throw std::runtime_error(message.str());
}

IWICImagingFactory* imaging_factory(const fs::path& path) {
    // Release the thread's factory before uninitializing its COM apartment.
    thread_local Apartment apartment;
    if (apartment.status != RPC_E_CHANGED_MODE) check(apartment.status, "Initialize COM", path);
    thread_local ComPtr<IWICImagingFactory> factory;
    if (!factory) {
        check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                               IID_PPV_ARGS(factory.GetAddressOf())), "Create WIC factory", path);
    }
    return factory.Get();
}

UINT rgb_stride(int64_t width, int64_t height, const fs::path& path) {
    if (width <= 0 || height <= 0 || width > UINT_MAX / 3 / height)
        throw std::runtime_error("Invalid WIC RGB buffer dimensions for " + path.u8string());
    return static_cast<UINT>(width * 3);
}

struct Photo {
    ComPtr<IWICStream> stream;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    UINT width, height, stride;

    explicit Photo(const fs::path& path) {
        auto* factory = imaging_factory(path);
        // Choose the codec from the stream signature, not the file extension.
        check(factory->CreateStream(&stream), "Create input stream", path);
        check(stream->InitializeFromFilename(path.c_str(), GENERIC_READ), "Open photo", path);
        check(factory->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand,
                                               &decoder), "Decode photo", path);
        check(decoder->GetFrame(0, &frame), "Read photo frame", path);
        check(frame->GetSize(&width, &height), "Read photo dimensions", path);
        stride = rgb_stride(width, height, path);
    }
};
} // namespace

std::pair<int, int> photo_size(const fs::path& path) {
    const Photo photo(path);
    return {static_cast<int>(photo.width), static_cast<int>(photo.height)};
}

Tensor read_photo(const View& view, const Scene& scene) {
    const auto& path = view.image;
    const Photo photo(path);
    if (int64_t(photo.width) != scene.width || int64_t(photo.height) != scene.height) {
        std::ostringstream message;
        message << path.u8string() << " is " << photo.width << 'x' << photo.height << ", expected "
                << scene.width << 'x' << scene.height;
        throw std::runtime_error(message.str());
    }
    ComPtr<IWICBitmapSource> rgb;
    check(WICConvertBitmapSource(GUID_WICPixelFormat24bppRGB, photo.frame.Get(), &rgb),
          "Convert photo to RGB", path);
    auto pixels = at::empty({scene.height, scene.width, 3}, at::device(at::kCPU).dtype(at::kByte));
    check(rgb->CopyPixels(nullptr, photo.stride, photo.stride * photo.height, pixels.data_ptr<uint8_t>()),
          "Read RGB pixels", path);
    return pixels;
}

void save_image(const fs::path& path, const Tensor& hwc) {
    if (hwc.dim() != 3 || hwc.size(2) != 3 || !hwc.is_floating_point())
        throw std::invalid_argument("Expected floating-point HWC RGB for " + path.u8string());
    const UINT stride = rgb_stride(hwc.size(1), hwc.size(0), path);
    const UINT width = static_cast<UINT>(hwc.size(1)), height = static_cast<UINT>(hwc.size(0));
    auto* factory = imaging_factory(path);
    ComPtr<IWICStream> stream;
    check(factory->CreateStream(&stream), "Create output stream", path);
    check(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE), "Open PNG", path);
    ComPtr<IWICBitmapEncoder> encoder;
    check(factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder), "Create PNG encoder", path);
    check(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache), "Initialize PNG encoder", path);
    ComPtr<IWICBitmapFrameEncode> frame;
    check(encoder->CreateNewFrame(&frame, nullptr), "Create PNG frame", path);
    check(frame->Initialize(nullptr), "Initialize PNG frame", path);
    check(frame->SetSize(width, height), "Set PNG dimensions", path);
    WICPixelFormatGUID format = GUID_WICPixelFormat24bppRGB;
    check(frame->SetPixelFormat(&format), "Set PNG pixel format", path);
    if (format != GUID_WICPixelFormat24bppRGB && format != GUID_WICPixelFormat24bppBGR)
        throw std::runtime_error("PNG encoder requires an unsupported pixel format for " + path.u8string());

    // Quantize on the source device so only the packed bytes cross to the host.
    auto pixels = hwc.detach().mul(255).clamp_(0, 255).round_().to(at::kByte).cpu().contiguous();
    auto* data = pixels.data_ptr<uint8_t>();
    if (format == GUID_WICPixelFormat24bppBGR) {
        for (UINT i = 0; i < stride * height; i += 3) std::swap(data[i], data[i + 2]);
    }
    check(frame->WritePixels(height, stride, stride * height, data), "Write PNG pixels", path);
    check(frame->Commit(), "Commit PNG frame", path);
    check(encoder->Commit(), "Commit PNG", path);
}
} // namespace zipnerf::app
