#!/usr/bin/env python3
"""Compare zkDarkroom deterministic RAW development against LibRaw (rawpy).

For each real DNG in `corpus/manifest.toml` (fetched and verified by SHA-256 via
`tools/corpus/fetch.py`), this script develops the image with:
  1. zkDarkroom's deterministic integer pipeline (`eval_develop`, using the same
     descriptor as the real-data chain runs: per-camera as-shot WB gains at Q8,
     camera-to-sRGB matrix at Q10, kernel_shift=10, +0.35 EV, 5-point Fritsch-Butland
     cubic Hermite S-curve, IEC 61966-2-1 sRGB OETF, cropped to multiples of 16).
  2. zkDarkroom's float64 reference (`develop_f64`) for numerical-precision context.
  3. LibRaw via `rawpy` in two modes:
     - `libraw_srgb8`: closest matching 8-bit sRGB output (same as-shot camera WB,
       linear/bilinear demosaicing if available else AHD, no auto-brightness, sRGB
       primaries, sRGB OETF gamma=(2.4, 12.92), clip highlights, user_flip=0, same crop).
     - `libraw_tone_matched`: LibRaw linear 16-bit sRGB output (`output_bps=16`,
       `gamma=(1, 1)`) mapped through zkDarkroom's exact integer `Table`
       (exposure + Hermite S-curve + sRGB OETF) to isolate demosaic + color-matrix
       differences from tone-curve differences.

Remaining setting mismatches that cannot be aligned between zkDarkroom and LibRaw:
  - Demosaic filter: zkDarkroom uses 5x5 Malvar-He-Cutler (MHC) gradient-corrected
    linear filters; LibRaw has no MHC option, so `DemosaicAlgorithm.LINEAR` (3x3
    bilinear) is selected when available (falling back to `AHD` otherwise).
  - Tone curve & exposure (in `libraw_srgb8` only): zkDarkroom's real-data descriptor
    applies +0.35 EV and a 5-point Hermite S-curve before the sRGB OETF; LibRaw's
    8-bit sRGB path applies 0 EV and no S-curve. `libraw_tone_matched` removes this
    difference.
  - Color matrix & chromatic adaptation: `dng2zkdb.py` inverts `raw.rgb_xyz_matrix`
    (or DNG `ColorMatrix2` at D65 when absent) without Bradford chromatic adaptation
    or dual-illuminant interpolation, quantized to Q10; LibRaw applies its internal
    floating-point color matrix pipeline.
  - Quantized WB & shared white range: zkDarkroom quantizes WB gains to Q8 and divides
    by `white - max(black)`; LibRaw uses floating-point WB and per-channel scaling.
  - Border handling: zkDarkroom crops the Bayer mosaic first and applies reflect-101
    padding at the cropped border; LibRaw demosaics the full visible plane before
    slicing the crop rectangle (affecting only a 2-pixel border).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np
from PIL import Image
import rawpy
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "corpus" / "manifest.toml"
RAW_DIR = ROOT / "corpus" / "raw"
FETCH_SCRIPT = ROOT / "tools" / "corpus" / "fetch.py"
DNG2ZKDB_SCRIPT = ROOT / "tools" / "corpus" / "dng2zkdb.py"

CSV_COLUMNS = [
    "image_id",
    "camera_manifest",
    "exif_make",
    "exif_model",
    "crop_label",
    "width",
    "height",
    "cfa",
    "bits",
    "demosaic_algo",
    "comparison",
    "psnr_db",
    "ssim",
    "ciede2000_mean",
    "ciede2000_p99",
    "mad",
    "max_abs_diff",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_eval_binary(bin_path: Path | None) -> Path:
    if bin_path is not None:
        if not bin_path.is_file():
            raise FileNotFoundError(f"eval_develop binary not found: {bin_path}")
        return bin_path
    cmd = [
        "cargo",
        "build",
        "--release",
        "--locked",
        "-p",
        "zkd-engine",
        "--bin",
        "eval_develop",
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", str(ROOT / "target")))
    built = target_dir / "release" / "eval_develop"
    if not built.is_file():
        raise FileNotFoundError(f"built binary missing at {built}")
    return built


def read_exif_make_model(dng_path: Path, fallback_camera: str) -> tuple[str, str]:
    Image.MAX_IMAGE_PIXELS = None
    make = ""
    model = ""
    try:
        with Image.open(dng_path) as img:
            tags = getattr(img, "tag_v2", {})
            raw_make = tags.get(271, "")
            raw_model = tags.get(272, "")
            if isinstance(raw_make, bytes):
                raw_make = raw_make.decode("utf-8", errors="replace")
            if isinstance(raw_model, bytes):
                raw_model = raw_model.decode("utf-8", errors="replace")
            make = str(raw_make).replace("\x00", "").strip()
            model = str(raw_model).replace("\x00", "").strip()
    except Exception:
        pass
    if not model:
        model = fallback_camera
    if not make and " " in fallback_camera:
        make = fallback_camera.split()[0]
    return make, model


def select_demosaic(choice: str) -> tuple[rawpy.DemosaicAlgorithm, str]:
    if choice == "linear":
        if hasattr(rawpy.DemosaicAlgorithm, "LINEAR"):
            return rawpy.DemosaicAlgorithm.LINEAR, "LINEAR"
        return rawpy.DemosaicAlgorithm.AHD, "AHD_FALLBACK"
    if choice == "ahd":
        return rawpy.DemosaicAlgorithm.AHD, "AHD"
    raise ValueError(f"unsupported demosaic choice: {choice}")


def compute_metrics(
    a: np.ndarray, b: np.ndarray, stripe_rows: int = 256
) -> dict[str, float | int]:
    if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError(f"expected matching uint8 RGB arrays, got {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")

    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    psnr_db = math.inf if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    mad = float(np.mean(diff))
    max_abs_diff = int(np.max(diff))

    h, w, _ = a.shape
    win_size = min(7, h, w)
    if win_size % 2 == 0:
        win_size -= 1
    ssim = float(
        structural_similarity(
            a,
            b,
            channel_axis=2,
            data_range=255,
            win_size=win_size,
        )
    )

    # Compute CIEDE2000 in horizontal stripes to bound peak memory on 30 MP frames.
    de_all = np.empty(h * w, dtype=np.float32)
    de_sum = 0.0
    offset = 0
    for y0 in range(0, h, stripe_rows):
        y1 = min(y0 + stripe_rows, h)
        lab_a = rgb2lab(a[y0:y1])
        lab_b = rgb2lab(b[y0:y1])
        de = deltaE_ciede2000(lab_a, lab_b)
        flat = de.ravel()
        n = flat.size
        de_sum += float(np.sum(flat, dtype=np.float64))
        de_all[offset : offset + n] = flat.astype(np.float32)
        offset += n

    de_mean = de_sum / (h * w)
    de_p99 = float(np.percentile(de_all, 99.0))
    return {
        "psnr_db": psnr_db,
        "ssim": ssim,
        "ciede2000_mean": de_mean,
        "ciede2000_p99": de_p99,
        "mad": mad,
        "max_abs_diff": max_abs_diff,
    }


def develop_with_libraw(
    dng_path: Path,
    crop: tuple[int, int, int, int],
    out_w: int,
    out_h: int,
    demosaic_alg: rawpy.DemosaicAlgorithm,
    tone_lut16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x, y, _w, _h = crop
    with rawpy.imread(str(dng_path)) as raw:
        vis_h, vis_w = raw.raw_image_visible.shape
        desc = raw.color_desc.decode("ascii")
        channels = [desc.index(c) for c in "RGB"]
        wb = np.array(raw.camera_whitebalance, dtype=np.float64)
        gains = wb[channels]
        # LibRaw user_wb order is always [R, G1, B, G2].
        user_wb = [float(gains[0]), float(gains[1]), float(gains[2]), float(gains[1])]

        common_kwargs = {
            "demosaic_algorithm": demosaic_alg,
            "user_wb": user_wb,
            "no_auto_bright": True,
            "adjust_maximum_thr": 0.0,
            "output_color": rawpy.ColorSpace.sRGB,
            "user_flip": 0,
            "highlight_mode": rawpy.HighlightMode.Clip,
            "half_size": False,
        }

        srgb8_full = raw.postprocess(
            output_bps=8,
            gamma=(2.4, 12.92),
            **common_kwargs,
        )
        if srgb8_full.shape[:2] != (vis_h, vis_w):
            raise RuntimeError(
                f"{dng_path.name}: LibRaw output shape {srgb8_full.shape[:2]} "
                f"does not match raw_image_visible {(vis_h, vis_w)}"
            )
        libraw_srgb8 = np.ascontiguousarray(srgb8_full[y : y + out_h, x : x + out_w, :])
        del srgb8_full

        lin16_full = raw.postprocess(
            output_bps=16,
            gamma=(1, 1),
            **common_kwargs,
        )
        lin16_crop = lin16_full[y : y + out_h, x : x + out_w, :]
        libraw_tone_matched = np.ascontiguousarray(tone_lut16[lin16_crop])
        del lin16_full, lin16_crop

    return libraw_srgb8, libraw_tone_matched


def run_eval_develop(
    eval_bin: Path, zkdb_path: Path, work_dir: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    int_path = work_dir / "ours_int.rgb"
    f64_path = work_dir / "ours_f64.rgb"
    lut_path = work_dir / "tone_lut16.bin"
    proc = subprocess.run(
        [
            str(eval_bin),
            "--zkdb",
            str(zkdb_path),
            "--int-rgb",
            str(int_path),
            "--f64-rgb",
            str(f64_path),
            "--tone-lut16",
            str(lut_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line and not line.startswith("input "):
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    out_w = int(meta["width"])
    out_h = int(meta["height"])
    ours_int = np.frombuffer(int_path.read_bytes(), dtype=np.uint8).reshape((out_h, out_w, 3))
    ours_f64 = np.frombuffer(f64_path.read_bytes(), dtype=np.uint8).reshape((out_h, out_w, 3))
    tone_lut16 = np.frombuffer(lut_path.read_bytes(), dtype=np.uint8)
    if tone_lut16.size != 65536:
        raise RuntimeError(f"unexpected tone LUT size: {tone_lut16.size}")
    return ours_int, ours_f64, tone_lut16, meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--images",
        nargs="*",
        default=None,
        help="Manifest image IDs to evaluate (default: all in corpus/manifest.toml).",
    )
    p.add_argument(
        "--crop-key",
        choices=("crop_4000x3000", "crop_6000x5000", "all"),
        default="crop_4000x3000",
        help="Manifest crop entry to evaluate per image (default: crop_4000x3000).",
    )
    p.add_argument(
        "--crop",
        type=int,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Override crop rectangle [x y w h] on the visible Bayer plane (for smoke tests).",
    )
    p.add_argument(
        "--demosaic",
        choices=("linear", "ahd"),
        default="linear",
        help="LibRaw demosaic algorithm (default: linear/bilinear, fallback AHD).",
    )
    p.add_argument(
        "--no-fetch",
        action="store_true",
        help="Do not download missing DNGs via tools/corpus/fetch.py.",
    )
    p.add_argument(
        "--eval-bin",
        type=Path,
        default=None,
        help="Path to prebuilt eval_develop binary (builds release binary if omitted).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "fidelity_libraw.csv",
        help="Output CSV path (default: results/fidelity_libraw.csv).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with MANIFEST_PATH.open("rb") as f:
        manifest = tomllib.load(f)["images"]

    image_ids = args.images if args.images else list(manifest.keys())
    unknown = set(image_ids) - set(manifest.keys())
    if unknown:
        raise SystemExit(f"unknown manifest image IDs: {', '.join(sorted(unknown))}")

    demosaic_alg, demosaic_name = select_demosaic(args.demosaic)
    eval_bin = ensure_eval_binary(args.eval_bin)

    rows: list[dict[str, object]] = []
    for image_id in image_ids:
        entry = manifest[image_id]
        dng_path = RAW_DIR / f"{image_id}.dng"
        if not dng_path.is_file() or sha256_file(dng_path) != entry["sha256"]:
            if args.no_fetch:
                raise FileNotFoundError(
                    f"missing or unverified DNG {dng_path} (--no-fetch set); run tools/corpus/fetch.py {image_id}"
                )
            subprocess.run([sys.executable, str(FETCH_SCRIPT), image_id], check=True)
        if sha256_file(dng_path) != entry["sha256"]:
            raise RuntimeError(f"SHA-256 verification failed for {dng_path}")

        exif_make, exif_model = read_exif_make_model(dng_path, entry["camera"])

        if args.crop is not None:
            crops = [(f"custom_{args.crop[2]}x{args.crop[3]}", tuple(args.crop))]
        elif args.crop_key == "all":
            crops = [
                (k, tuple(entry[k]))
                for k in ("crop_4000x3000", "crop_6000x5000")
                if k in entry
            ]
        else:
            if args.crop_key not in entry:
                continue
            crops = [(args.crop_key, tuple(entry[args.crop_key]))]

        for crop_label, crop in crops:
            x, y, cw, ch = crop
            with tempfile.TemporaryDirectory(prefix="zkd_fidelity_") as tmp:
                tmp_dir = Path(tmp)
                zkdb_path = tmp_dir / f"{image_id}_{crop_label}.zkdb"
                subprocess.run(
                    [
                        sys.executable,
                        str(DNG2ZKDB_SCRIPT),
                        str(dng_path),
                        str(zkdb_path),
                        "--crop",
                        str(x),
                        str(y),
                        str(cw),
                        str(ch),
                        "--bits",
                        str(entry["bits"]),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                ours_int, ours_f64, tone_lut16, meta = run_eval_develop(
                    eval_bin, zkdb_path, tmp_dir
                )
                out_w = int(meta["width"])
                out_h = int(meta["height"])
                libraw_srgb8, libraw_tone_matched = develop_with_libraw(
                    dng_path, crop, out_w, out_h, demosaic_alg, tone_lut16
                )

                comparisons = [
                    ("ours_vs_f64", ours_f64),
                    ("ours_vs_libraw_srgb8", libraw_srgb8),
                    ("ours_vs_libraw_tone_matched", libraw_tone_matched),
                ]
                for comp_name, other in comparisons:
                    m = compute_metrics(ours_int, other)
                    rows.append(
                        {
                            "image_id": image_id,
                            "camera_manifest": entry["camera"],
                            "exif_make": exif_make,
                            "exif_model": exif_model,
                            "crop_label": crop_label,
                            "width": out_w,
                            "height": out_h,
                            "cfa": meta["cfa"],
                            "bits": int(meta["bits"]),
                            "demosaic_algo": demosaic_name,
                            "comparison": comp_name,
                            "psnr_db": f"{m['psnr_db']:.4f}",
                            "ssim": f"{m['ssim']:.6f}",
                            "ciede2000_mean": f"{m['ciede2000_mean']:.4f}",
                            "ciede2000_p99": f"{m['ciede2000_p99']:.4f}",
                            "mad": f"{m['mad']:.4f}",
                            "max_abs_diff": m["max_abs_diff"],
                        }
                    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    def mean_of(comp: str, field: str) -> float:
        vals = [float(r[field]) for r in rows if r["comparison"] == comp]
        return sum(vals) / len(vals) if vals else float("nan")

    n_cases = sum(1 for r in rows if r["comparison"] == "ours_vs_f64")
    print(
        f"SUMMARY fidelity_libraw: cases={n_cases} demosaic={demosaic_name} "
        f"ours_vs_f64_psnr={mean_of('ours_vs_f64', 'psnr_db'):.2f}dB "
        f"libraw_srgb8_psnr={mean_of('ours_vs_libraw_srgb8', 'psnr_db'):.2f}dB/"
        f"ssim={mean_of('ours_vs_libraw_srgb8', 'ssim'):.4f}/"
        f"dE00={mean_of('ours_vs_libraw_srgb8', 'ciede2000_mean'):.2f} "
        f"tone_matched_psnr={mean_of('ours_vs_libraw_tone_matched', 'psnr_db'):.2f}dB/"
        f"ssim={mean_of('ours_vs_libraw_tone_matched', 'ssim'):.4f}/"
        f"dE00={mean_of('ours_vs_libraw_tone_matched', 'ciede2000_mean'):.2f} "
        f"out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
