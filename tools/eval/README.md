# Evaluation Scripts (`tools/eval/`)

Standalone evaluation scripts for external-developer fidelity, canonical JPEG Huffman table
overhead, and camera-signer constant-time auditing. Each script writes a CSV under `results/`
(one row per image or measurement) and prints a one-line summary.

## Python Environment (Python 3.12)

Create a virtual environment with the pinned dependencies in `tools/eval/requirements.txt`:

```bash
python3.12 -m venv .venv-eval
.venv-eval/bin/pip install -r tools/eval/requirements.txt
```

For exact lossless coefficient-level JPEG Huffman re-encoding in `jpeg_huffman_overhead.py`,
install `jpegtran` (for example `sudo apt-get install libjpeg-turbo-progs` on Debian/Ubuntu).
If `jpegtran` is absent, `jpeg_huffman_overhead.py` automatically falls back to Pillow
`optimize=True` with `qtables="keep", subsampling="keep"` and records `pillow_optimize` in the
CSV `optimizer` column.

## 1. External RAW Developer Fidelity (`fidelity_libraw.py`)

Compares zkDarkroom's deterministic integer RAW developer (`eval_develop`, using the same
per-camera descriptor as the real-data chain runs) against:
- zkDarkroom's float64 reference (`develop_f64`), for numerical-precision context;
- LibRaw (`rawpy`) standard 8-bit sRGB output (`libraw_srgb8`); and
- LibRaw linear 16-bit sRGB output mapped through zkDarkroom's exact integer tone table
  (`libraw_tone_matched`), isolating demosaic and color-matrix differences from tone-curve
  differences.

```bash
.venv-eval/bin/python tools/eval/fidelity_libraw.py \
  --out results/fidelity_libraw.csv
```

Useful options:
- `--images pentax_k1_ii ricoh_gr_iii`: subset of manifest IDs from `corpus/manifest.toml`
  (missing DNGs are fetched and SHA-256 verified via `tools/corpus/fetch.py` unless `--no-fetch`
  is given).
- `--crop-key crop_4000x3000|crop_6000x5000|all`: select which manifest crop(s) to evaluate.
- `--crop X Y W H`: override crop rectangle on the visible Bayer plane for quick smoke runs.
- `--demosaic linear|ahd`: selects `rawpy.DemosaicAlgorithm.LINEAR` (bilinear, default) or `AHD`.

### Documented Setting Mismatches (zkDarkroom vs LibRaw)

1. **Demosaic algorithm**: zkDarkroom uses 5x5 Malvar-He-Cutler (MHC) gradient-corrected linear
   filters with reflect-101 borders. LibRaw does not implement MHC; we select `LINEAR`
   (3x3 bilinear, the closest non-adaptive linear class; fallback `AHD` if unavailable).
2. **Tone curve and exposure (`libraw_srgb8` only)**: zkDarkroom's real-data descriptor applies
   `+0.35 EV` exposure gain and a 5-point Fritsch-Butland cubic Hermite S-curve before the
   IEC 61966-2-1 sRGB OETF. LibRaw's 8-bit sRGB output applies `0 EV` and the sRGB OETF
   (`gamma=(2.4, 12.92)`) with no S-curve. The `libraw_tone_matched` comparison eliminates this
   difference by applying zkDarkroom's exact compiled integer `Table` to LibRaw's linear 16-bit
   output (`output_bps=16, gamma=(1, 1)`).
3. **Color matrix and chromatic adaptation**: `tools/corpus/dng2zkdb.py` composes LibRaw's
   `rgb_xyz_matrix` (falling back to DNG `ColorMatrix2` at D65 when absent) with the standard
   D65 sRGB matrix, normalizes the rows so that white-balanced camera white maps to sRGB white
   (as LibRaw does), and quantizes entries to Q10 (`matrix_shift=10`). There is no dual-illuminant
   interpolation; LibRaw computes the same matrix in floating point.
4. **White-balance quantization and normalization**: zkDarkroom quantizes as-shot WB gains to Q8
   (`wb_shift=8`) and normalizes all four CFA sites by `white - max(black)`; LibRaw applies
   floating-point WB gains and per-channel black-level scaling.
5. **Border padding**: zkDarkroom crops the Bayer mosaic first and applies reflect-101 padding on
   the cropped boundary; LibRaw demosaics the full visible sensor plane before slicing the crop
   rectangle (affects only a 2-pixel border).

## 2. Canonical Annex K vs Optimized Huffman Overhead (`jpeg_huffman_overhead.py`)

Runs `eval_jpeg_emit` (Hop 1 development + Hop 2 crop + Hop 3 requantization and canonical
baseline 4:2:0 JPEG serialization using ITU-T T.81 Annex K Huffman tables, without ZK proving)
on all real corpus crops and synthetic 12 MP (`4000x3000`) and 30 MP (`6000x5000`) frames, then
compares canonical file size against `jpegtran -optimize -copy none` (or Pillow `optimize=True`
if `jpegtran` is absent).

```bash
.venv-eval/bin/python tools/eval/jpeg_huffman_overhead.py \
  --out results/jpeg_huffman_overhead.csv
```

Useful options:
- `--mode chain|full`: `chain` (default) emits the exact published Hop 3 JPEG matching the
  headline 3-hop chain edits; `full` emits the full developed frame without Hop 2 cropping.
- `--quality 75`: target Hop 3 JPEG quality (default `75`).
- `--no-corpus` / `--no-synth` / `--synth-sizes 64x48`: narrow scope for fast smoke checks.

## 3. Camera Commitment Constant-Time Audit (`ct_camera.sh`)

Runs two complementary checks on the camera commitment kernels (limb split, 2-prime CRT-NTT
inner commitment on chunk-major and slot-major paths, outer `B_0` fold, outer blinding expansion
`sample_cam_blinding`, and full `BayerStreamSigner` commit):

1. **AArch64 object-code scan (`tools/ct_scan.py`)**: compiles `bayer_camera_bench` and
   `eval_ct_camera` for `aarch64-unknown-linux-gnu` and disassembles the camera commitment kernel
   symbols to report instruction counts, multiplies, divisions (`udiv`/`sdiv`), indirect branches,
   calls, conditional branches, and register-offset loads/stores.
2. **Dudect statistical timing test (`eval_ct_camera`)**: executes a fixed-vs-random interleaved
   Welch t-test (`>= 10^5` measurements per kernel by default, cropped across 100 exponential
   upper percentiles plus uncropped) on a small frame (`16x16`, `kappa=12`, `kappa2=5`),
   reporting `max |t|` (`|t| < 4.5` means no timing leak detected).

```bash
bash tools/eval/ct_camera.sh --samples 100000 --out results/ct_camera.csv
```

Useful options:
- `--scan-only`: run only the AArch64 `ct_scan.py` disassembly audit.
- `--dudect-only`: run only the native dudect timing test.
- `--samples N`: measurements per kernel (default `100000`).

### ML-DSA-65 Scope Note

The ML-DSA-65 signing step (`BayerSignedMsg::sign`) executes standard FIPS 204 Fiat-Shamir with
aborts (rejection sampling) over the **public** commitment `u_0` and capture metadata. Rejection
iteration counts depend only on public signature transcripts and are therefore intentionally out
of scope of this camera commitment constant-time audit; the vendored ML-DSA-65 implementation's
own constant-time guarantees apply to secret-key arithmetic.
