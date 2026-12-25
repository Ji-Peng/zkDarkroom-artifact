#!/usr/bin/env python3
"""Measure JPEG file-size overhead of canonical Annex K Huffman tables vs optimized Huffman.

For each real DNG in `corpus/manifest.toml` (all documented 12 MP and 30 MP crops) and for
synthetic 12 MP (`4000x3000`) and 30 MP (`6000x5000`) frames, this script:
  1. Runs `eval_jpeg_emit` to produce the exact canonical baseline 4:2:0 JPEG that Hop 3
     publishes (ITU-T T.81 Annex K default Huffman tables, JFIF APP0, DQT, SOF0, DHT, SOS).
  2. Re-encodes the JPEG with optimized Huffman tables using `jpegtran -optimize -copy none`
     (exact lossless coefficient-level re-encoding when `jpegtran` is on PATH). If `jpegtran`
     is unavailable, falls back to Pillow `Image.save(..., format="JPEG", qtables="keep",
     subsampling="keep", optimize=True)` on the decoded image and states this explicitly in
     the CSV `optimizer` column and stderr notice.
  3. Writes one CSV row per image/measurement under `results/` and prints a one-line summary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "corpus" / "manifest.toml"
RAW_DIR = ROOT / "corpus" / "raw"
FETCH_SCRIPT = ROOT / "tools" / "corpus" / "fetch.py"
DNG2ZKDB_SCRIPT = ROOT / "tools" / "corpus" / "dng2zkdb.py"

CSV_COLUMNS = [
    "scene_id",
    "source",
    "mode",
    "in_width",
    "in_height",
    "out_width",
    "out_height",
    "quality",
    "optimizer",
    "canonical_bytes",
    "optimized_bytes",
    "delta_bytes",
    "overhead_pct",
    "savings_pct",
    "canonical_dht_bytes",
    "canonical_ecs_bytes",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_emit_binary(bin_path: Path | None) -> Path:
    if bin_path is not None:
        if not bin_path.is_file():
            raise FileNotFoundError(f"eval_jpeg_emit binary not found: {bin_path}")
        return bin_path
    cmd = [
        "cargo",
        "build",
        "--release",
        "--locked",
        "-p",
        "zkd-engine",
        "--bin",
        "eval_jpeg_emit",
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", str(ROOT / "target")))
    built = target_dir / "release" / "eval_jpeg_emit"
    if not built.is_file():
        raise FileNotFoundError(f"built binary missing at {built}")
    return built


def parse_jpeg_sections(data: bytes) -> tuple[int, int]:
    """Return (total_dht_segment_bytes, ecs_payload_bytes) for a baseline JPEG."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG bitstream")
    pos = 2
    dht_bytes = 0
    ecs_bytes = 0
    n = len(data)
    while pos + 2 <= n:
        if data[pos] != 0xFF:
            raise ValueError(f"expected marker at offset {pos}")
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker == 0xD9:  # EOI
            break
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue
        if pos + 2 > n:
            break
        seg_len = int.from_bytes(data[pos : pos + 2], "big")
        if marker == 0xC4:  # DHT
            dht_bytes += 2 + seg_len
        pos += seg_len
        if marker == 0xDA:  # SOS -> scan until EOI (0xFF 0xD9)
            ecs_start = pos
            while pos + 1 < n:
                if data[pos] == 0xFF:
                    nxt = data[pos + 1]
                    if nxt == 0x00 or (0xD0 <= nxt <= 0xD7):
                        pos += 2
                        continue
                    if nxt == 0xFF:
                        pos += 1
                        continue
                    break
                pos += 1
            ecs_bytes = pos - ecs_start
    return dht_bytes, ecs_bytes


def optimize_jpeg(src_jpg: Path, dst_jpg: Path, jpegtran_bin: str | None) -> str:
    if jpegtran_bin is not None:
        subprocess.run(
            [jpegtran_bin, "-optimize", "-copy", "none", "-outfile", str(dst_jpg), str(src_jpg)],
            check=True,
            capture_output=True,
        )
        return "jpegtran"
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(src_jpg) as img:
        img.save(
            dst_jpg,
            format="JPEG",
            qtables="keep",
            subsampling="keep",
            optimize=True,
        )
    return "pillow_optimize"


def run_emit(emit_bin: Path, extra_args: list[str], out_jpg: Path) -> dict[str, str]:
    proc = subprocess.run(
        [str(emit_bin), *extra_args, "--out", str(out_jpg)],
        check=True,
        capture_output=True,
        text=True,
    )
    meta: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line and not line.startswith("input "):
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    return meta


def parse_wh(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"expected WxH, got {spec!r}")
    return int(parts[0]), int(parts[1])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--images",
        nargs="*",
        default=None,
        help="Manifest image IDs to evaluate (default: all in corpus/manifest.toml).",
    )
    p.add_argument(
        "--no-corpus",
        action="store_true",
        help="Skip real corpus DNGs and evaluate only synthetic frames.",
    )
    p.add_argument(
        "--no-synth",
        action="store_true",
        help="Skip synthetic frames and evaluate only real corpus DNGs.",
    )
    p.add_argument(
        "--synth-sizes",
        nargs="+",
        type=parse_wh,
        default=[(4000, 3000), (6000, 5000)],
        help="Synthetic frame sizes WxH (default: 4000x3000 6000x5000).",
    )
    p.add_argument(
        "--mode",
        choices=("chain", "full"),
        default="chain",
        help="JPEG emission mode: 'chain' (Hop 1->2->3 published JPEG) or 'full' (default: chain).",
    )
    p.add_argument(
        "--quality",
        type=int,
        default=75,
        help="Target Hop 3 JPEG quality in 1..=100 (default: 75).",
    )
    p.add_argument(
        "--no-fetch",
        action="store_true",
        help="Do not download missing DNGs via tools/corpus/fetch.py.",
    )
    p.add_argument(
        "--emit-bin",
        type=Path,
        default=None,
        help="Path to prebuilt eval_jpeg_emit binary (builds release binary if omitted).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "jpeg_huffman_overhead.csv",
        help="Output CSV path (default: results/jpeg_huffman_overhead.csv).",
    )
    return p.parse_args()


def measure_case(
    emit_bin: Path,
    jpegtran_bin: str | None,
    scene_id: str,
    source_kind: str,
    emit_args: list[str],
    mode: str,
    quality: int,
    tmp_dir: Path,
) -> dict[str, object]:
    canon_jpg = tmp_dir / f"{scene_id}_canon.jpg"
    opt_jpg = tmp_dir / f"{scene_id}_opt.jpg"
    meta = run_emit(
        emit_bin,
        [*emit_args, "--mode", mode, "--quality", str(quality)],
        canon_jpg,
    )
    canon_data = canon_jpg.read_bytes()
    dht_bytes, ecs_bytes = parse_jpeg_sections(canon_data)
    optimizer = optimize_jpeg(canon_jpg, opt_jpg, jpegtran_bin)
    canon_size = len(canon_data)
    opt_size = opt_jpg.stat().st_size
    delta = canon_size - opt_size
    overhead_pct = (100.0 * delta / opt_size) if opt_size > 0 else 0.0
    savings_pct = (100.0 * delta / canon_size) if canon_size > 0 else 0.0
    return {
        "scene_id": scene_id,
        "source": source_kind,
        "mode": meta["mode"],
        "in_width": int(meta["in_width"]),
        "in_height": int(meta["in_height"]),
        "out_width": int(meta["out_width"]),
        "out_height": int(meta["out_height"]),
        "quality": int(meta["quality"]),
        "optimizer": optimizer,
        "canonical_bytes": canon_size,
        "optimized_bytes": opt_size,
        "delta_bytes": delta,
        "overhead_pct": f"{overhead_pct:.4f}",
        "savings_pct": f"{savings_pct:.4f}",
        "canonical_dht_bytes": dht_bytes,
        "canonical_ecs_bytes": ecs_bytes,
    }


def main() -> int:
    args = parse_args()
    emit_bin = ensure_emit_binary(args.emit_bin)
    jpegtran_bin = shutil.which("jpegtran")
    if jpegtran_bin is None:
        print(
            "NOTE: `jpegtran` not found on PATH; falling back to Pillow "
            "`optimize=True` with `qtables='keep', subsampling='keep'` on decoded pixels "
            "(install libjpeg-turbo-progs for exact coefficient-level lossless re-encoding).",
            file=sys.stderr,
        )

    rows: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="zkd_huff_") as tmp:
        tmp_dir = Path(tmp)

        if not args.no_corpus:
            with MANIFEST_PATH.open("rb") as f:
                manifest = tomllib.load(f)["images"]
            image_ids = args.images if args.images is not None else list(manifest.keys())
            unknown = set(image_ids) - set(manifest.keys())
            if unknown:
                raise SystemExit(f"unknown manifest image IDs: {', '.join(sorted(unknown))}")

            for image_id in image_ids:
                entry = manifest[image_id]
                dng_path = RAW_DIR / f"{image_id}.dng"
                if not dng_path.is_file() or sha256_file(dng_path) != entry["sha256"]:
                    if args.no_fetch:
                        raise FileNotFoundError(
                            f"missing or unverified DNG {dng_path} (--no-fetch set)"
                        )
                    subprocess.run([sys.executable, str(FETCH_SCRIPT), image_id], check=True)
                if sha256_file(dng_path) != entry["sha256"]:
                    raise RuntimeError(f"SHA-256 verification failed for {dng_path}")

                for crop_key in ("crop_4000x3000", "crop_6000x5000"):
                    if crop_key not in entry:
                        continue
                    x, y, cw, ch = entry[crop_key]
                    zkdb_path = tmp_dir / f"{image_id}_{cw}x{ch}.zkdb"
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
                    rows.append(
                        measure_case(
                            emit_bin,
                            jpegtran_bin,
                            f"{image_id}_{cw}x{ch}",
                            "corpus_dng",
                            ["--zkdb", str(zkdb_path)],
                            args.mode,
                            args.quality,
                            tmp_dir,
                        )
                    )
                    zkdb_path.unlink(missing_ok=True)

        if not args.no_synth:
            for w, h in args.synth_sizes:
                rows.append(
                    measure_case(
                        emit_bin,
                        jpegtran_bin,
                        f"synth_scene_{w}x{h}",
                        "synth_scene",
                        ["--synth-scene", str(w), str(h)],
                        args.mode,
                        args.quality,
                        tmp_dir,
                    )
                )
                rows.append(
                    measure_case(
                        emit_bin,
                        jpegtran_bin,
                        f"synth_bayer_{w}x{h}",
                        "synth_bayer",
                        ["--synth-bayer", str(w), str(h)],
                        args.mode,
                        args.quality,
                        tmp_dir,
                    )
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    overheads = [float(r["overhead_pct"]) for r in rows]
    opt_used = rows[0]["optimizer"] if rows else ("jpegtran" if jpegtran_bin else "pillow_optimize")
    med = statistics.median(overheads) if overheads else float("nan")
    lo = min(overheads) if overheads else float("nan")
    hi = max(overheads) if overheads else float("nan")
    print(
        f"SUMMARY jpeg_huffman_overhead: count={len(rows)} mode={args.mode} q={args.quality} "
        f"optimizer={opt_used} median_overhead={med:.2f}% range=[{lo:.2f}%,{hi:.2f}%] "
        f"out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
