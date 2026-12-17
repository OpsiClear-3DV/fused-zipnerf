# Native CLI Reference

Run `native\run.cmd` from the repository root. Use `native\run.cmd --help` to print the built-in summary.

```bat
native\run.cmd (--checkpoint FILE | --init-width WIDTH) --data ROOT --output DIR [options]
native\run.cmd --viewer --checkpoint FILE --data ROOT [render options]
```

## Required inputs and mode

| Flag | Description |
| --- | --- |
| `--data ROOT` | Scene directory containing `images_4` and `sparse\0`. Required. |
| `--checkpoint FILE` | Load an existing `.pt` checkpoint. Specify either `--checkpoint` or `--init-width`. |
| `--init-width WIDTH` | Initialize a new model (`64`, `128`, or `256`, seed `42`). Requires `--train`. |
| `--output DIR` | Directory for `results.json`, first rendered test image, and trained `field.pt`. Required unless `--viewer` is set. |
| `--viewer` | Open the live CUDA/Direct3D 12 window. Cannot be used with `--train`, `--variant`, `--timing-views`, or `--rounds`. |

## Field configuration

| Flag | Description |
| --- | --- |
| `--samples P0 P1 N` | Intervals per ray at the two proposals and final field (each `2`–`64`). Default comes from checkpoint or init (`64 64 32`). |
| `--proposal-powers P0 P1` | Resampling weight exponents (each `0.25`–`4`). Saved in `field.pt` during training. |
| `--quadrature Q0 Q1 Q2` | Grid evaluation taps per interval at each level (each `1`, `2`, or `6`). |
| `--coarse-centroids N` | Merge two axial taps on the `N` coarsest final grid levels (`0` off, `1`–`10`). Requires `Q2 = 2`; training requires `--fit-tile`. |

## Final-grid quantization

Choose at most one format flag to override the checkpoint default:

| Flag | Description |
| --- | --- |
| `--fp16-final-grid` | Store the final hash grid as FP16. |
| `--int8-final-grid` | Store the final hash grid as INT8 with per-level, per-channel FP32 scales. |
| `--fp4-final-grid` | Store the final hash grid as FP4 E2M1 with one FP16 scale per 16 values (Blackwell / SM120). |
| `--packed-grid-math` | Use packed half math on an FP16, INT8, or FP4 final grid. |

`results.json` records `final_grid_format` and `final_grid_bytes` for the final grid table and its scales.

## Rendering and fast sampling

| Flag | Description |
| --- | --- |
| `--batch RAYS` | Rays per render batch (default `135936`). |
| `--tensor-proposals` | Use Tensor Cores for eligible proposal networks (SM120 with a 2-tap proposal grid). Also works with `--fit-tile`. |
| `--warp-resample` | Run both proposal resampling stages in CUDA warps. Requires `--proposal-powers 1 1` and zero sparse refinement. Training requires `--fit-tile`. |
| `--optical-blend B` | Mix normalized-depth (`0`, default) and metric absorption (`1`) final bin sampling. Requires `--warp-resample`. |
| `--quantile-pad P` | Final quantile padding (`0.05`–`1.5`, default `0.5`). Requires `--warp-resample`. |
| `--tile TILE` | Share proposal evaluations across `TILE × TILE` pixels (`1`–`8`, default `1`). |
| `--interpolate` | Linearly interpolate neighbor tile quantiles. Requires `--tile > 1`. |
| `--blue-noise STRENGTH` | Jitter final interval boundaries per pixel (`0`–`1`, default `0`). Render only; positive values require `--tile > 1` without `--interpolate`. |
| `--allocate LOW PERCENT METRIC` | Give `PERCENT` (`1`–`99`) of pixels `N` final samples and the rest `LOW` (`2`–`N-1`). Metric: `0` spread, `1` neighbor disagreement, `2` both, `3` hash control. Requires `--warp-resample`, `--tile > 1`, and no interpolation, recurrence, or blue noise. |
| `--edge-proposals P0 P1` | Rerun both proposal networks per pixel on high-budget rays (`2`–`64` each). Requires `--allocate`. |
| `--checkerboard` | Trace all high-budget rays, but trace low-budget rays only where `x + y` is even and reconstruct the rest. Requires `--allocate`. |
| `--recurrent GROUP SPLITS CRITERION` | Subdivide one interval on one ray per group (`GROUP`: `0` off, `1`, `2`, `4`, `8`, `16`, or `32`; `SPLITS`: `2` or `4`; `CRITERION`: `0` opacity uncertainty, `1` color contrast, `2` control). Total `N + SPLITS - 1` must not exceed `64`. |
| `--variant NAME TILE LINEAR P0 P1 N` | Evaluate multiple schedules in one run (`LINEAR` is `0` or `1`). Replaces `--tile` and `--interpolate`. |

## Selective teacher refinement

Use these flags with `--checkerboard` to repair thin geometry in real time with a live teacher:

| Flag | Description |
| --- | --- |
| `--refine-tiles K` | Replace the `K` highest-ranked `4×4` blocks using live teacher rays (`K >= 1`). Requires `--checkerboard` and `--teacher`. |
| `--refine-stride 2\|4` | Share teacher proposals across `2×2` or `4×4` regions, trace 8 even pixels per block, and reconstruct the other 8. |
| `--teacher FILE` | Path to the teacher checkpoint `.pt` file. |
| `--teacher-samples P0 P1 N` | Teacher intervals per ray (each `2`–`64`). |
| `--teacher-quadrature Q0 Q1 Q2` | Teacher grid taps per interval (each `1`, `2`, or `6`). |
| `--teacher-fp16-final-grid` | Store the teacher final hash grid as FP16. |
| `--teacher-tensor-proposals` | Use Tensor Cores for eligible teacher proposals (SM120 with a 2-tap proposal grid). |

## Training and distillation

| Flag | Description |
| --- | --- |
| `--train STEPS LR` | Run a training phase of `STEPS` iterations at learning rate `LR`. Repeat for multiple phases. |
| `--train-batch RAYS` | Rays per training step (default `8192`). |
| `--grid-period N` | Steps between hash-grid Adam updates (default `1`). |
| `--centered` | Disable stochastic jitter during training. |
| `--fit-tile N` | Freeze proposals and fine-tune only the final field for `N × N` centered tile proposals (`1`–`8`). Requires `--checkpoint`, `--train`, and `--strength 0`. |
| `--alternate-samples LOW` | Mix `LOW` (`2`–`N-1`) and `N` final samples across `--fit-tile` batches. |
| `--teacher-fraction F` | Teacher RGB blend weight on photo batches in `[0, 1]` (default `0.5` with `--teacher`, else `0`). |
| `--novel-every K` | Train every `K`th step on interpolated camera rays using full teacher RGB (`K >= 1`). Requires `--teacher`. |
| `--strength S` | Proposal termination transport weight `>= 0` (default `0.001` with `--teacher` unless `--fit-tile` is set, else `0`). |
| `--hazard-weight W` | Absorption matching weight in `[0, 1]` (default `0`). Requires `--fit-tile`, `--teacher`, and positive `--teacher-fraction`. |

When `--train` finishes, `zipnerf.exe` saves `field.pt` in `--output`, reloads it, verifies exact equality, and then runs evaluation. Training refuses to overwrite an existing `field.pt`.

## Evaluation options

| Flag | Description |
| --- | --- |
| `--views INDEX ...` | Zero-based held-out view indices for PSNR (default: all). In `--viewer` mode, starts at the first index (default `0`). |
| `--timing-views INDEX ...` | Zero-based held-out view indices for timing (default: `0 8 16` where available). |
| `--rounds COUNT` | Timed frames per timing view (default `10`). |

Evaluation writes `results.json` and the first rendered test image into `--output` (or `--output\NAME\` for each `--variant`).
