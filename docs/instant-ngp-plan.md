# Instant-NGP Implementation Plan

This document specifies how to add a native C++17 and CUDA Instant-NGP mode to Fused Zip-NeRF.

## Goal and scope

- Add an Instant-NGP training and rendering mode inside the standalone C++17/CUDA engine (`zipnerf.exe`).
- Keep zero external runtime dependencies (`tiny-cuda-nn` or Python are not required at runtime).
- Target fast training (under 1–2 minutes on Mip-NeRF 360 Garden) and **250–500+ FPS** live Direct3D 12 rendering via empty-space skipping and early ray termination.
- Keep all existing Zip-NeRF proposal, distillation, and selective-refinement paths unchanged.

## Component reuse map

| Module / path | Role in Zip-NeRF | Action for Instant-NGP |
| --- | --- | --- |
| `ZipNeRFCudaBackend/.../runtime/` (`RtcKernel`) | Compiles and caches NVRTC kernels | Reuse without changes |
| `ZipNeRFCudaBackend/.../optimizer/` (`Adam`) | Single-launch Adam over grid and MLP buffers | Reuse; make scale-feature magnitude update optional |
| `ZipNeRFCudaBackend/.../featurization/` (`Featurizer`, `rtc/`) | 6-tap / 2-tap / 1-tap hash grids with fused proposal MLP | Add single-point trilinear lookup kernel (no cone attenuation or scale feature) |
| `ZipNeRFCudaBackend/.../pipeline/src/quant_grid.cu` | Packs inference grids to INT8 or FP4 | Reuse for quantized Instant-NGP inference tables |
| `ZipNeRFCudaBackend/.../mlp/` (`NerfMlp`) | Fused SM120 FP16 inference and cuBLASLt training | Add compact `IngpMlp` (`32 -> 64 -> 16` + `32 -> 64 -> 64 -> 3`) |
| `ZipNeRFCudaBackend/.../sampling/` | GPU ray generation, proposal resampling, losses | Reuse GPU ray pool and RNG; replace resampling with ray marching |
| `ZipNeRFCudaBackend/.../occupancy/` *(new)* | — | Add `OccupancyGrid` (Morton bitfield, decay/update, DDA step skip) |
| `native/` (`scene.cpp`, `images.cpp`, `viewer.cpp`, `presenter.cpp`, `display.cu`) | COLMAP loading and Direct3D 12 presentation | Reuse without changes; wire Instant-NGP flags in `main.cpp` and `checkpoint.cpp` |

## Architecture and data layout

### Coordinate mapping

- Keep the current `[-2, 2]^3` scene contraction from `featurize_common.cuh` as the default for unbounded 360° COLMAP scenes.
- Add optional axis-aligned bounding-box (AABB) cascades (`2^k` nested cubes) for bounded or object-centric captures.

### Hash grid (`featurization/`)

- Store **16** resolution levels with **2** FP32 features per entry (`32` output features total, no scale feature).
- Set `log2_hashmap_size = 19` (`524,288` entries per fine level), `base_resolution = 16`, and `per_level_scale` around `1.38–1.45`.
- Compile point trilinear forward and backward kernels with NVRTC (`rtc/`) using the same grid-constant preamble pattern as `Featurizer`.
- Support FP16, INT8, and FP4 (`__nv_cvt_float2_to_fp4x2`) table packing for inference.

### Compact MLP (`IngpMlp`)

- **Density MLP**: `32 -> 64 (ReLU) -> 16` (first scalar is log-density; remaining `15` channels pass to color).
- **Direction encoding**: Degree-4 real spherical harmonics (`16` components) replacing Zip-NeRF's integrated direction encoding.
- **Color MLP**: `32 (16 geometry + 16 SH) -> 64 (ReLU) -> 64 (ReLU) -> 3 (sigmoid RGB)`.
- Keep all layer input and output widths as multiples of `16` so SM120 inference uses `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` and training uses FP16 cuBLASLt GEMMs.

### Occupancy grid and ray marching (`occupancy/`)

- Maintain `K` cascade grids (`K = 1` for unit cube, `K = 4–5` for unbounded scenes) of `128^3` cells indexed in 3D Morton order.
- Store `[K, 128^3]` FP32 density estimates alongside a packed `[K, 128^3 / 8]` `uint8_t` occupancy bitfield.
- Update occupancy every `16` training steps: decay existing densities by `0.95`, evaluate random cells, and set bit `i` when density exceeds `min(mean_density, 0.01 * 1024 / diagonal)`.
- During ray marching, step along rays with a 3D DDA over the bitfield to skip empty voxels and use exponential step sizes (`dt = max(dt_min, t * cone_angle)`).
- Stop each ray early when accumulated transmittance drops below `T = 1e-4`.

### Training and inference loops

- **Training**: Generate rays from the existing GPU ray pool, march active samples up to a dynamic target of `262,144` samples per step, evaluate grid + `IngpMlp`, compute Huber or L2 RGB loss, backpropagate through the active sample mask, and step the single-launch `Adam` optimizer.
- **Live viewer**: March rays in Morton pixel order with warp-level compaction, write RGB directly to the shared CUDA/Direct3D 12 surface (`presenter.cpp`), and run without proposal networks or checkerboard reconstruction.

## Phased implementation roadmap

### Phase 1: Point hash-grid NVRTC kernels

- **Targets**: `ZipNeRFCudaBackend/ZipNeRFCudaBackend/featurization/rtc/`, `featurizer.cu`.
- Add single-point trilinear forward, backward, and quantized-table lookup NVRTC kernels without cone multisampling or scale features.
- **Gate**: Forward and backward outputs match a float32 PyTorch reference on random 3D coordinates and table sizes within `1e-5` (forward) and `1e-4` (atomic gradients).

### Phase 2: Compact `IngpMlp` and spherical harmonics

- **Targets**: `ZipNeRFCudaBackend/ZipNeRFCudaBackend/mlp/`.
- Implement `IngpMlp` (`32 -> 64 -> 16` + `16 + SH(16) -> 64 -> 64 -> 3`) with degree-4 SH encoding, cuBLASLt training backward pass, and fused SM120 `mma.sync` inference.
- **Gate**: Training gradients pass finite-difference checks; SM120 FP16 inference matches cuBLASLt FP16 output within `1e-3`.

### Phase 3: Occupancy grid and ray marcher

- **Targets**: `ZipNeRFCudaBackend/ZipNeRFCudaBackend/occupancy/` *(new)*, `sampling/`.
- Implement `OccupancyGrid` allocation, Morton indexing, 16-step decay/update kernels, and forward/backward DDA ray marching with early termination.
- **Gate**: Reconstruct a synthetic sphere/cube scene from multi-view renders above `38 dB` PSNR in under 1,000 steps.

### Phase 4: Native CLI, checkpoints, and Direct3D 12 integration

- **Targets**: `CMakeLists.txt`, `native/app.h`, `native/checkpoint.cpp`, `native/main.cpp`, `native/render.cpp`, `native/training.cpp`.
- Add `--model ingp` (plus `--ingp-levels`, `--ingp-log2-size`, `--ingp-cascades`, `--ingp-cone-angle`) to `zipnerf.exe`.
- Save and reload `OccupancyGrid` + `IngpMlp` tensors in a versioned `field.pt` checkpoint while keeping Zip-NeRF checkpoints compatible.
- **Gate**: Train Garden end-to-end with `zipnerf.exe`, reload `field.pt` with exact tensor equality, render all 24 held-out views, and open the Direct3D 12 viewer with zero CUDA errors.

### Phase 5: Inference fusion and table quantization

- **Targets**: `ZipNeRFCudaBackend/ZipNeRFCudaBackend/occupancy/`, `mlp/`, `featurization/`.
- Skip color MLP evaluation on samples with low opacity contribution (`alpha < 1e-4`), fuse wave-compacted ray marching with grid lookup, and enable `--fp16-final-grid`, `--int8-final-grid`, and `--fp4-final-grid`.
- **Gate**: Verify frame-time reduction on Garden and compare PSNR deltas across FP32, FP16, INT8, and FP4 tables.

## Verification and benchmark plan

Evaluate on the Mip-NeRF 360 Garden scene (`images_4`, 1297×840, every 8th view held out) on an NVIDIA RTX 5090 against existing Zip-NeRF numbers:

| Mode | Expected training time | Target PSNR | Target render throughput |
| --- | --- | --- | --- |
| Zip-NeRF 256-wide baseline (this repo) | ~25–36 min | 28.71 dB | ~8.0 FPS (~125.6 ms) |
| Zip-NeRF fast Garden preset (this repo) | Distilled | 27.54 dB | 262–314 FPS (3.18–3.81 ms) |
| Instant-NGP (`ingp`, target) | ~1–2 min | ~25.5–26.8 dB | **250–500+ FPS** (1.5–4.0 ms) |

Measure both headless evaluation (`--views`, `--timing-views`, `--rounds`) and continuous Direct3D 12 viewer FPS across all 24 held-out poses.

## Tradeoffs and risks

- **Fine-detail aliasing**: Single-point lookups alias on distant grass and thin foliage compared to Zip-NeRF's cone multisampling. *Mitigation*: Keep scene contraction and allow an optional 2-tap axial lookup mode at inference.
- **False-negative occupancy pruning**: Aggressive density thresholding can carve holes in thin surfaces or background foliage. *Mitigation*: Convolve the binary occupancy mask with a 3×3×3 dilation pass (or conservative step margin) and match contraction thresholds to `scene.radius`.
- **Dynamic sample-count batching**: Ray marching produces a variable number of samples per frame, which complicates fixed-size CUDA graph capture. *Mitigation*: Cap per-step active samples with a preallocated workspace and run persistent wave-compacted kernels without graph recapture.
