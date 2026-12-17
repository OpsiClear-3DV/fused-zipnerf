# Fused Zip-NeRF

![PyTorch](https://img.shields.io/badge/-PyTorch-EE4C2C?logo=PyTorch&logoColor=white)&nbsp;
![CUDA](https://img.shields.io/badge/-CUDA-76B900?logo=NVIDIA&logoColor=white)&nbsp;
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

Fused Zip-NeRF trains and renders [Zip-NeRF](https://jonbarron.info/zipnerf/) with custom CUDA kernels and C++17.

It gives you two ways to run:
- **Standalone Windows app**: Train, evaluate, and view scenes in Direct3D 12 without Python.
- **NeRFICG Python extension**: Build the nanobind module for [NeRFICG](https://github.com/nerficg-project/nerficg) training and evaluation scripts.

On an RTX 5090 at 1297×840 (Mip-NeRF 360 Garden), the fast preset renders at **262–314 FPS** in the live Direct3D 12 viewer.

## Performance

All measurements below use the Mip-NeRF 360 Garden scene (`images_4`, 1297×840, every 8th image held out) on an NVIDIA RTX 5090.

| Configuration | Mean PSNR | Frame time | Throughput | Notes |
| --- | ---: | ---: | ---: | --- |
| Default Zip-NeRF (256-wide, 64/64/32, 6-tap) | 28.22 dB | ~300 ms | ~3.3 FPS | Original PyTorch/CUDA baseline |
| Fused 256-wide (SM120 MLP, 25k steps) | 28.71 dB | ~125.6 ms | ~8.0 FPS | Native evaluation |
| Balanced refinement (768 full-stride tiles) | 27.57 dB | 4.18 ms | 239.3 FPS | 64-wide student + 128-wide teacher |
| Fast Garden preset (`teacher_samples` 64/64/16) | 27.54 dB | 3.27 ms | 305.8 FPS | 24 views × 20 rounds (`refine-tiles 640`, stride 4) |
| Live Direct3D 12 viewer (`launch_garden.cmd`) | — | 3.18–3.81 ms | 262–314 FPS | Render FPS and DX swap-chain FPS across 24 views |
| Distilled 64-wide student (no teacher tiles) | 27.52 dB | 3.13 ms | 319.6 FPS | Standalone student only (`36/36/16`, tile 4) |

## Repository layout

| Path | Purpose |
| --- | --- |
| `native/` | Standalone C++17 trainer, evaluator, Direct3D 12 viewer, and Windows `.cmd` scripts |
| `ZipNeRFCudaBackend/` | Pure C++/CUDA kernels (`featurization`, `mlp`, `optimizer`, `pipeline`, `runtime`, `sampling`) and `torch_bindings/` |
| `Model.py`, `Renderer.py`, `Trainer.py`, `Loss.py`, `utils.py` | NeRFICG Python method wrapper |
| `zipnerf_garden.yaml` | Default NeRFICG training config for Garden |
| `CMakeLists.txt` | CMake build file for `zipnerf.exe` |
| [`docs/native-cli.md`](docs/native-cli.md) | Complete CLI option reference for `zipnerf.exe` |
| [`docs/instant-ngp-plan.md`](docs/instant-ngp-plan.md) | Implementation plan for an Instant-NGP mode on this backend |

## Standalone Windows app

### Requirements

- Windows 10 or 11 (x64)
- Visual Studio 2022 with x64 C++ tools, CMake, and Ninja
- CUDA Toolkit 12.8 or newer (CUDA 13.0 recommended for RTX 5090 / SM120)
- CUDA-enabled x64 LibTorch SDK
- NVIDIA GPU (SM120 / Blackwell is required for FP4 grids, Tensor Core proposals, and fused SM120 MLP inference)

### Build the app

Open an x64 Native Tools Command Prompt at the repository root. Set `TORCH_ROOT` to your LibTorch folder, then run the build script:

```bat
set "TORCH_ROOT=C:\sdk\libtorch"
native\build.cmd
native\run.cmd --help
```

The build places `zipnerf.exe` in `build\native\`. Always run `native\run.cmd` from the repository root so it can find the NVRTC kernel sources.

### Run the live Direct3D 12 viewer

Point `--data` at a Mip-NeRF 360 Garden folder that contains `images_4` and `sparse\0`. Every 8th image is held out for testing.

```bat
native\run.cmd --viewer --data C:\data\garden --checkpoint C:\models\field.pt --views 0
```

The viewer requires Direct3D 12 on the same GPU as CUDA. It passes rendered frames directly from CUDA to Direct3D 12 without host readback.

| Input | Action |
| --- | --- |
| Left drag | Orbit camera |
| Right drag | Pan camera |
| Mouse wheel | Zoom camera |
| Arrow keys or `0`–`9` | Select a held-out test view |
| `R` | Reset to the current test view |
| `Space` | Pause or resume continuous rendering |
| `F` | Show or hide the FPS overlay |
| `Esc` | Close the viewer |

When the FPS overlay is visible:
- **FPS** shows completed neural frames per second.
- **DX** shows frames per second accepted by the swap chain (your display or Remote Desktop can show fewer).
- **Render** shows GPU render time in milliseconds up to color packing.

Pause the viewer (`Space`) or close it before you run a speed benchmark.

### Run the fast Garden preset

Checkpoints and datasets are not included in this repository. To launch the fast Garden preset with selective refinement, set three environment variables and run `native\launch_garden.cmd`:

```bat
set "TORCH_ROOT=C:\sdk\libtorch"
set "GARDEN_DATA=C:\data\garden"
set "GARDEN_FIELD=C:\models\garden_width64.pt"
set "GARDEN_TEACHER=C:\models\garden_width128.pt"
native\launch_garden.cmd
```

This preset uses a width-64 student (`--tile 4`, `--warp-resample`, `--allocate 8 1 2`, `--checkerboard`, `--tensor-proposals`) and refines 640 4×4 blocks per frame with a width-128 teacher at stride 4.

### Evaluate a checkpoint

Use `--output` to evaluate PSNR and render speed on held-out views:

```bat
native\run.cmd --data C:\data\garden --checkpoint C:\models\field.pt --output runs\eval --views 0 8 16 --timing-views 0 8 16 --rounds 10
```

`--views` selects test views for image quality (default: all). `--timing-views` and `--rounds` control speed tests separately. Results are written to `results.json` inside `--output`.

### Train and distill a model

To train a model from photos, set `--init-width` (`64`, `128`, or `256`) and repeat `--train STEPS LR` for each learning-rate phase:

```bat
native\run.cmd --data C:\data\garden --init-width 256 --output runs\full --train 20000 0.01 --train 5000 0.001
```

Training saves `field.pt` in `--output`. To distill a smaller student from a frozen teacher checkpoint, pass `--teacher`:

```bat
native\run.cmd --data C:\data\garden --init-width 128 --teacher runs\full\field.pt --output runs\student --samples 32 32 32 --train 25000 0.001
```

To train a fast width-64 student for tiled evaluation, use `--fit-tile` with an existing checkpoint. See [`docs/native-cli.md`](docs/native-cli.md) for all training, quantization, resampling, and refinement flags.

## Optional Python integration (NeRFICG)

You can also use the CUDA backend as a PyTorch extension inside [NeRFICG](https://github.com/nerficg-project/nerficg).

### Requirements

- An NVIDIA GPU
- CUDA Toolkit (12.8 or newer recommended) and a C++17 compiler
- A working [NeRFICG](https://github.com/nerficg-project/nerficg) Conda/Python environment with PyTorch

### Install

Clone this repository into `src/Methods/ZipNeRF` inside your NeRFICG checkout:

```shell
git clone https://github.com/OpsiClear-3DV/fused-zipnerf.git src/Methods/ZipNeRF
```

Install `nanobind` into the same environment as PyTorch, then build the extension:

```shell
python -m pip install "nanobind>=2.5"
python ./scripts/install.py -m ZipNeRF
```

If the NeRFICG installer stops while resolving dependencies, run `python ./scripts/install.py -m ZipNeRF` again.

If you modify C++ or CUDA source files under `ZipNeRFCudaBackend/`, run `install.py` again to rebuild the extension. Changes to NVRTC files under `ZipNeRFCudaBackend/ZipNeRFCudaBackend/featurization/rtc/` recompile automatically at runtime and cache under `ZipNeRFCudaBackend/rtc/cache`.

### Train with NeRFICG

Run training with the included [`zipnerf_garden.yaml`](zipnerf_garden.yaml) config:

```shell
python ./scripts/train.py -c src/Methods/ZipNeRF/zipnerf_garden.yaml
```

This config uses the paper batch size of 65,536 rays for 25,000 steps. After training, use NeRFICG `inference.py` to compute metrics or measure FPS.

## How the CUDA pipeline works

The backend replaces PyTorch autograd and `tiny-cuda-nn` with five fused stages:

- **Ray generation (`sampling/`)**: Keeps all training images on the GPU and builds ray batches on the fly using counter-based hashes.
- **Hash-grid featurization (`featurization/`)**: Compiles multisampled grid lookups with NVRTC (`rtc/`) and fuses the small proposal MLPs into the grid kernels in FP32.
- **Final NeRF MLP (`mlp/`)**: Runs fused FP16 inference with FP32 accumulation on SM120 for 64-, 128-, and 256-wide models, reading direction encodings once per ray. Training uses FP16 cuBLASLt GEMMs.
- **Compositing and losses (`sampling/`)**: Evaluates volume rendering, resampling, Charbonnier color loss, interlevel loss, and distortion loss in fused per-ray kernels.
- **Optimizer (`optimizer/`)**: Updates all parameter buffers, grid regularization, and scale feature magnitudes in a single Adam kernel launch.

## Citation and license

This repository builds on [fhahlbohm/fused-zipnerf](https://github.com/fhahlbohm/fused-zipnerf) and implements the ICCV 2023 Zip-NeRF paper ([camp_zipnerf](https://github.com/jonbarron/camp_zipnerf)).

```bibtex
@inproceedings{barron2023zipnerf,
  title     = {{Zip-NeRF}: Anti-Aliased Grid-Based Neural Radiance Fields},
  author    = {Barron, Jonathan T. and Mildenhall, Ben and Verbin, Dor and Srinivasan, Pratul P. and Hedman, Peter},
  booktitle = {IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2023},
  pages     = {19640--19648},
  doi       = {10.1109/ICCV51070.2023.01804},
  url       = {https://jonbarron.info/zipnerf/}
}
```

Released under the [MIT License](LICENSE).
