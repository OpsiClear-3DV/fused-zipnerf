#include "presenter.h"
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace zipnerf::app {
namespace {
using Microsoft::WRL::ComPtr;
constexpr DXGI_FORMAT target_format = DXGI_FORMAT_B8G8R8A8_UNORM;

void check(HRESULT hr, const char* operation, ID3DBlob* errors = nullptr) {
    if (SUCCEEDED(hr)) return;
    char code[32];
    std::snprintf(code, sizeof(code), " (HRESULT 0x%08lX)", static_cast<unsigned long>(hr));
    std::string message(operation);
    message += code;
    if (errors) {
        message += ": ";
        message += static_cast<const char*>(errors->GetBufferPointer());
    }
    throw std::system_error(hr, std::system_category(), message);
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

ComPtr<ID3D12Device> cuda_adapter_device(IDXGIFactory4* factory) {
    int ordinal;
    cudaDeviceProp props{};
    check(cudaGetDevice(&ordinal), "cudaGetDevice");
    check(cudaGetDeviceProperties(&props, ordinal), "cudaGetDeviceProperties");
    static_assert(sizeof(props.luid) == sizeof(LUID));
    for (UINT i = 0; ; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        const auto hr = factory->EnumAdapters1(i, &adapter);
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        check(hr, "EnumAdapters1");
        DXGI_ADAPTER_DESC1 desc;
        check(adapter->GetDesc1(&desc), "GetDesc1");
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ||
            std::memcmp(&desc.AdapterLuid, props.luid, sizeof(LUID)) != 0) continue;
        ComPtr<ID3D12Device> device;
        check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)),
              "D3D12CreateDevice on CUDA adapter");
        if (device->GetNodeCount() != 1)
            throw std::runtime_error("CUDA/D3D12 interop requires an unlinked adapter");
        std::cout << "Viewer: D3D12 adapter " << i << " = CUDA " << ordinal << " (" << props.name << ")\n";
        return device;
    }
    throw std::runtime_error(std::string("No DXGI hardware adapter matches the CUDA LUID for ") + props.name);
}

// CUDA takes its own reference, but not ownership of the exported NT handle.
auto shared_handle(ID3D12Device* device, ID3D12DeviceChild* object) {
    HANDLE handle;
    check(device->CreateSharedHandle(object, nullptr, GENERIC_ALL, nullptr, &handle), "CreateSharedHandle");
    return std::unique_ptr<void, decltype(&CloseHandle)>(handle, CloseHandle);
}

struct Slot {
    ComPtr<ID3D12Resource> buffer;
    ComPtr<ID3D12CommandAllocator> allocator;
    D3D12_GPU_VIRTUAL_ADDRESS address = 0;
    cudaExternalMemory_t memory = nullptr;
    void* pixels = nullptr;
    cudaEvent_t begin = nullptr, ready = nullptr;
    UINT64 graphics_done = 0;

    ~Slot() {
        if (ready) cudaEventDestroy(ready);
        if (begin) cudaEventDestroy(begin);
        if (pixels) cudaFree(pixels);
        if (memory) cudaDestroyExternalMemory(memory);
    }

    void initialize(ID3D12Device* device, UINT64 bytes) {
        check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)),
              "CreateCommandAllocator");
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        heap.CreationNodeMask = heap.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc, D3D12_RESOURCE_STATE_COMMON,
                                              nullptr, IID_PPV_ARGS(&buffer)), "CreateCommittedResource (shared BGRA)");
        address = buffer->GetGPUVirtualAddress();
        const auto handle = shared_handle(device, buffer.Get());
        cudaExternalMemoryHandleDesc imported{};
        imported.type = cudaExternalMemoryHandleTypeD3D12Resource;
        imported.handle.win32.handle = handle.get();
        imported.flags = cudaExternalMemoryDedicated;
        imported.size = device->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
        check(cudaImportExternalMemory(&memory, &imported), "cudaImportExternalMemory (D3D12 buffer)");
        cudaExternalMemoryBufferDesc mapping{};
        mapping.size = bytes;
        check(cudaExternalMemoryGetMappedBuffer(&pixels, memory, &mapping), "cudaExternalMemoryGetMappedBuffer");
        check(cudaEventCreate(&begin), "cudaEventCreate (begin)");
        check(cudaEventCreateWithFlags(&ready, cudaEventBlockingSync), "cudaEventCreate (ready)");
    }
};

struct BackBuffer {
    ComPtr<ID3D12Resource> image;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv{};
};

constexpr char shader[] = R"hlsl(
ByteAddressBuffer pixels : register(t0);
cbuffer Image : register(b0) {
    uint2 imageSize;
    float2 origin;
    float2 scale;
};

float4 VSMain(uint id : SV_VertexID) : SV_Position {
    return float4(id == 1 ? 3.0 : -1.0, id == 2 ? -3.0 : 1.0, 0.0, 1.0);
}

float3 loadRGB(uint2 p) {
    uint bgra = pixels.Load(4u * (p.y * imageSize.x + p.x));
    return float3(uint3(bgra >> 16, bgra >> 8, bgra) & 255u);
}

float4 PSMain(float4 position : SV_Position) : SV_Target {
    float2 local = position.xy - origin;
    [branch] if (all(scale == 1.0))
        return float4(loadRGB(uint2(local)) / 255.0, 1.0);

    // SV_Position is at pixel centers. Clamp both taps at the image edges.
    float2 p = clamp(local * scale - 0.5, 0.0, float2(imageSize - 1u));
    uint2 lo = uint2(p);
    uint2 hi = min(lo + 1u, imageSize - 1u);
    float2 f = frac(p);
    float3 upper = lerp(loadRGB(lo), loadRGB(uint2(hi.x, lo.y)), f.x);
    float3 lower = lerp(loadRGB(uint2(lo.x, hi.y)), loadRGB(hi), f.x);
    return float4(lerp(upper, lower, f.y) / 255.0, 1.0);
}
)hlsl";

ComPtr<ID3DBlob> compile(const char* entry, const char* target) {
    ComPtr<ID3DBlob> code, errors;
    const HRESULT hr = D3DCompile(shader, sizeof(shader) - 1, "blit.hlsl", nullptr, nullptr, entry, target,
                                  D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errors);
    check(hr, entry, errors.Get());
    return code;
}

struct Blit {
    struct Image {
        UINT width, height;
        float left, top, scale_x, scale_y;
    };
    static constexpr UINT image_words = sizeof(Image) / sizeof(UINT);

    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pipeline;
    Image image{};
    D3D12_VIEWPORT viewport{};
    D3D12_RECT bounds{}, bars[2]{};
    UINT bar_count = 0;

    void initialize(ID3D12Device* device, int width, int height) {
        image.width = width;
        image.height = height;
        D3D12_ROOT_PARAMETER params[2]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[1].Constants = {0, 0, image_words};
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        D3D12_ROOT_SIGNATURE_DESC desc{2, params};
        ComPtr<ID3DBlob> signature, errors;
        const HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &signature, &errors);
        check(hr, "Serialize blit root signature", errors.Get());
        check(device->CreateRootSignature(0, signature->GetBufferPointer(), signature->GetBufferSize(),
                                          IID_PPV_ARGS(&root)), "Create blit root signature");

        const auto vs = compile("VSMain", "vs_5_1");
        const auto ps = compile("PSMain", "ps_5_1");
        D3D12_GRAPHICS_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = root.Get();
        pso.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
        pso.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
        pso.BlendState.RenderTarget[0] = {
            FALSE, FALSE, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_BLEND_OP_ADD,
            D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_BLEND_OP_ADD, D3D12_LOGIC_OP_NOOP, D3D12_COLOR_WRITE_ENABLE_ALL};
        pso.SampleMask = UINT_MAX;
        pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pso.RasterizerState.DepthClipEnable = TRUE;
        pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pso.NumRenderTargets = 1;
        pso.RTVFormats[0] = target_format;
        pso.SampleDesc.Count = 1;
        check(device->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(&pipeline)), "Create blit graphics pipeline");
    }

    void resize(int client_width, int client_height) {
        const double fit = std::min(double(client_width) / image.width, double(client_height) / image.height);
        const LONG w = std::max(1L, std::lround(image.width * fit));
        const LONG h = std::max(1L, std::lround(image.height * fit));
        const LONG x = (client_width - w) / 2, y = (client_height - h) / 2;
        bounds = {x, y, x + w, y + h};
        viewport = {float(x), float(y), float(w), float(h), 0.f, 1.f};
        image.left = float(x);
        image.top = float(y);
        image.scale_x = float(image.width) / w;
        image.scale_y = float(image.height) / h;

        // Aspect fitting fills one axis. An odd single spare pixel creates only one bar.
        bar_count = 0;
        if (w < client_width) {
            if (x) bars[bar_count++] = {0, 0, x, client_height};
            bars[bar_count++] = {bounds.right, 0, client_width, client_height};
        } else if (h < client_height) {
            if (y) bars[bar_count++] = {0, 0, client_width, y};
            bars[bar_count++] = {0, bounds.bottom, client_width, client_height};
        }
    }

    void record(ID3D12GraphicsCommandList* list, const Slot& slot, const BackBuffer& target) const {
        check(slot.allocator->Reset(), "Reset command allocator");
        check(list->Reset(slot.allocator.Get(), pipeline.Get()), "Reset command list");
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = target.image.Get();
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
        list->ResourceBarrier(1, &barrier);
        list->OMSetRenderTargets(1, &target.rtv, FALSE, nullptr);
        if (bar_count) {
            constexpr float black[] = {0.f, 0.f, 0.f, 1.f};
            list->ClearRenderTargetView(target.rtv, black, bar_count, bars);
        }

        // The read-only input buffer promotes from COMMON and decays at the end of Execute.
        list->SetGraphicsRootSignature(root.Get());
        list->SetGraphicsRootShaderResourceView(0, slot.address);
        list->SetGraphicsRoot32BitConstants(1, image_words, &image, 0);
        list->RSSetViewports(1, &viewport);
        list->RSSetScissorRects(1, &bounds);
        list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list->DrawInstanced(3, 1, 0, 0);
        std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
        list->ResourceBarrier(1, &barrier);
        check(list->Close(), "Close blit command list");
    }
};
} // namespace

struct Presenter::State {
    cudaStream_t stream;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    cudaExternalSemaphore_t released = nullptr;
    UINT64 serial = 0;
    ComPtr<IDXGISwapChain3> chain;
    UINT chain_flags = 0, present_flags = DXGI_PRESENT_DO_NOT_WAIT;
    int client_width, client_height;
    ComPtr<ID3D12DescriptorHeap> targets;
    BackBuffer back[frame_slots];
    Blit blit;
    Slot slots[frame_slots];
    ComPtr<ID3D12GraphicsCommandList> list;
    int head = 0, pending = 0;

    explicit State(cudaStream_t stream) : stream(stream) {}

    void initialize(HWND window, int width, int height) {
        ComPtr<IDXGIFactory4> factory;
        check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");
        device = cuda_adapter_device(factory.Get());
        D3D12_COMMAND_QUEUE_DESC direct{};
        direct.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check(device->CreateCommandQueue(&direct, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence)), "CreateFence");
        const auto handle = shared_handle(device.Get(), fence.Get());
        cudaExternalSemaphoreHandleDesc imported{};
        imported.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
        imported.handle.win32.handle = handle.get();
        check(cudaImportExternalSemaphore(&released, &imported), "cudaImportExternalSemaphore (D3D12 fence)");

        BOOL tearing = FALSE;
        ComPtr<IDXGIFactory5> factory5;
        if (SUCCEEDED(factory.As(&factory5)) && SUCCEEDED(factory5->CheckFeatureSupport(
                DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing))) && tearing) {
            chain_flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
            present_flags |= DXGI_PRESENT_ALLOW_TEARING;
        }
        RECT rect;
        if (!GetClientRect(window, &rect))
            throw std::system_error(GetLastError(), std::system_category(), "GetClientRect");
        client_width = std::max(1L, rect.right - rect.left);
        client_height = std::max(1L, rect.bottom - rect.top);
        DXGI_SWAP_CHAIN_DESC1 desc{};
        desc.Width = client_width;
        desc.Height = client_height;
        desc.Format = target_format;
        desc.SampleDesc.Count = 1;
        desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        desc.BufferCount = frame_slots;
        desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        desc.Flags = chain_flags;
        ComPtr<IDXGISwapChain1> swap;
        check(factory->CreateSwapChainForHwnd(queue.Get(), window, &desc, nullptr, nullptr, &swap),
              "CreateSwapChainForHwnd");
        check(factory->MakeWindowAssociation(window, DXGI_MWA_NO_ALT_ENTER), "MakeWindowAssociation");
        check(swap.As(&chain), "Query IDXGISwapChain3");
        D3D12_DESCRIPTOR_HEAP_DESC heap{};
        heap.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        heap.NumDescriptors = frame_slots;
        check(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&targets)), "CreateDescriptorHeap (RTV)");
        blit.initialize(device.Get(), width, height);
        acquire_targets();
        for (auto& slot : slots) slot.initialize(device.Get(), UINT64(width) * height * 4);
        check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, slots[0].allocator.Get(), nullptr,
                                        IID_PPV_ARGS(&list)), "CreateCommandList");
        check(list->Close(), "Close initial command list");
    }

    void acquire_targets() {
        blit.resize(client_width, client_height);
        auto rtv = targets->GetCPUDescriptorHandleForHeapStart();
        const auto step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        for (UINT i = 0; i < frame_slots; ++i) {
            check(chain->GetBuffer(i, IID_PPV_ARGS(&back[i].image)), "GetBuffer (swap chain)");
            back[i].rtv = rtv;
            device->CreateRenderTargetView(back[i].image.Get(), nullptr, rtv);
            rtv.ptr += step;
        }
    }

    HRESULT flush() {
        const auto hr = queue->Signal(fence.Get(), ++serial);
        if (FAILED(hr)) return hr;
        // A null event blocks the caller; only resize and shutdown need this drain.
        return fence->SetEventOnCompletion(serial, nullptr);
    }

    ~State() {
        // Also covers exceptions partway through enqueueing a frame.
        cudaStreamSynchronize(stream);
        if (fence) flush();
        if (released) cudaDestroyExternalSemaphore(released);
    }
};

Presenter::Presenter(HWND window, int width, int height, cudaStream_t stream)
    : state(std::make_unique<State>(stream)) {
    state->initialize(window, width, height);
}

Presenter::~Presenter() = default;

void Presenter::resize(int client_width, int client_height) {
    auto& s = *state;
    if (client_width == s.client_width && client_height == s.client_height) return;
    check(s.flush(), "Drain graphics queue for resize");
    for (auto& target : s.back) target.image.Reset();
    check(s.chain->ResizeBuffers(frame_slots, client_width, client_height, target_format, s.chain_flags),
          "ResizeBuffers");
    s.client_width = client_width;
    s.client_height = client_height;
    s.acquire_targets();
}

void Presenter::submit(const CameraPose& pose, const FrameStats& stats, const RenderFrame& render) {
    auto& s = *state;
    assert(s.pending < frame_slots - 1);
    const int index = (s.head + s.pending) % frame_slots;
    auto& slot = s.slots[index];
    // If the blit still owns this slot, wait on the render stream, not the UI thread.
    // Its ready event will then cover both buffer and command allocator reuse.
    if (slot.graphics_done && s.fence->GetCompletedValue() < slot.graphics_done) {
        cudaExternalSemaphoreWaitParams wait{};
        wait.params.fence.value = slot.graphics_done;
        check(cudaWaitExternalSemaphoresAsync(&s.released, &wait, 1, s.stream), "Wait for D3D12 blit");
    }
    check(cudaEventRecord(slot.begin, s.stream), "Record render start");
    render(pose, index, static_cast<unsigned char*>(slot.pixels), stats);
    check(cudaEventRecord(slot.ready, s.stream), "Record render completion");
    ++s.pending;
}

CompletedFrame Presenter::present() {
    auto& s = *state;
    assert(s.pending > 0);
    auto& slot = s.slots[s.head];
    // Observe CUDA completion before issuing graphics work. Later renders keep running.
    check(cudaEventSynchronize(slot.ready), "Wait for rendered frame");
    float ms;
    check(cudaEventElapsedTime(&ms, slot.begin, slot.ready), "Measure CUDA render time");
    s.blit.record(s.list.Get(), slot, s.back[s.chain->GetCurrentBackBufferIndex()]);
    ID3D12CommandList* lists[] = {s.list.Get()};
    s.queue->ExecuteCommandLists(1, lists);
    check(s.queue->Signal(s.fence.Get(), ++s.serial), "Signal blit completion");
    slot.graphics_done = s.serial;
    s.head = (s.head + 1) % frame_slots;
    --s.pending;
    const auto hr = s.chain->Present(0, s.present_flags);
    if (hr != DXGI_ERROR_WAS_STILL_DRAWING) check(hr, "DXGI Present");
    return {ms, hr == S_OK};
}
} // namespace zipnerf::app
