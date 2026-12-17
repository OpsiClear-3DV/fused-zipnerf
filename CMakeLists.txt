cmake_minimum_required(VERSION 3.24)
# E2M1 conversion requires Blackwell's architecture-specific instructions.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120a-real CACHE STRING "CUDA target architecture")
endif()
project(zipnerf LANGUAGES CXX CUDA)

if(NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    message(FATAL_ERROR "ZipNeRF requires x64 MSVC and NVCC")
endif()
find_package(CUDAToolkit 12.8 REQUIRED)

set(TORCH_ROOT "$ENV{TORCH_ROOT}" CACHE PATH "Root of the CUDA-enabled LibTorch distribution")
set(torch_api "${TORCH_ROOT}/include/torch/csrc/api/include")
if(NOT EXISTS "${torch_api}/torch/types.h")
    message(FATAL_ERROR "Set TORCH_ROOT to the LibTorch directory containing include and lib")
endif()

set(backend "${CMAKE_CURRENT_SOURCE_DIR}/ZipNeRFCudaBackend/ZipNeRFCudaBackend")
file(GLOB app_sources CONFIGURE_DEPENDS native/*.cpp native/*.cu)
add_executable(zipnerf ${app_sources})
target_include_directories(zipnerf PRIVATE "${backend}/common/include")
foreach(module IN ITEMS featurization mlp optimizer pipeline sampling runtime)
    set(root "${backend}/${module}")
    # Only src is compiled ahead of time; the featurization/rtc kernels use NVRTC.
    file(GLOB_RECURSE sources CONFIGURE_DEPENDS "${root}/src/*.cu" "${root}/src/*.cpp")
    target_sources(zipnerf PRIVATE ${sources})
    target_include_directories(zipnerf PRIVATE "${root}/include")
endforeach()

target_compile_features(zipnerf PRIVATE cxx_std_17 cuda_std_17)
set_target_properties(zipnerf PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL CUDA_RUNTIME_LIBRARY Shared)
target_compile_definitions(zipnerf PRIVATE NOMINMAX
    "$<$<COMPILE_LANGUAGE:CUDA>:__CUDA_NO_HALF_OPERATORS__;__CUDA_NO_HALF_CONVERSIONS__;__CUDA_NO_BFLOAT16_CONVERSIONS__;__CUDA_NO_HALF2_OPERATORS__>")
target_compile_options(zipnerf PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj;-O3;--use_fast_math;--expt-relaxed-constexpr>")
foreach(diagnostic IN ITEMS dll_interface_conflict_dllexport_assumed dll_interface_conflict_none_assumed
                            field_without_dll_interface base_class_has_different_dll_interface)
    target_compile_options(zipnerf PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_suppress=${diagnostic}>)
endforeach()

target_include_directories(zipnerf SYSTEM PRIVATE "${TORCH_ROOT}/include" "${torch_api}")
foreach(lib IN ITEMS c10 c10_cuda torch_cpu torch_cuda torch)
    if(NOT EXISTS "${TORCH_ROOT}/lib/${lib}.lib")
        message(FATAL_ERROR "Missing ${TORCH_ROOT}/lib/${lib}.lib; use CUDA-enabled x64 LibTorch")
    endif()
    target_link_libraries(zipnerf PRIVATE "${TORCH_ROOT}/lib/${lib}.lib")
endforeach()
# Keep the CUDA operator registrations even when calls go through ATen dispatch.
target_link_options(zipnerf PRIVATE "/INCLUDE:?warp_size@cuda@at@@YAHXZ")
target_link_libraries(zipnerf PRIVATE CUDA::cuda_driver CUDA::nvrtc CUDA::cublasLt
    windowscodecs ole32 user32 d3d12 dxgi d3dcompiler)
