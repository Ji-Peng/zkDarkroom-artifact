#!/usr/bin/env python3
"""Convert a board camera log into unified-schema rows (Hop 0, constrained device).

The log is a sequence of blocks, each opened by a line `## config: <label>` and followed by the
output of `bayer_camera_bench` (header, memory lines, stage table). Labels either carry the
mode in words (`mp=30 ce=1 cores=4 AFTER r2`: AFTER = frame-buffer mode, ROWS = row streaming,
BEFORE = the previous slot-major path; `ce=0` = no AES crypto extensions; a trailing `r1`/`r2`
marks the repetition of the whole sweep) or list environment settings
(`CAM_MP=12 ... CAM_LOWMEM=1` / `lowmem`, or legacy `ZKD_CAM_SLOTMAJOR=0`: the low-memory path).

Usage: import_camera.py LOG CSV --src-version V [--mode-map frame|auto]
Variants written: ce, noce (frame-buffer mode), rows-ce, rows-noce (row streaming),
prev-ce, prev-noce (previous slot-major path), lowmem-ce, lowmem-noce (low-memory path).
`cores` and `threads` are the worker counts; `rep` is r1, r2 or a plain median.
Python 3 standard library only.
"""
import argparse, re, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parse_bench as pb

ap = argparse.ArgumentParser()
ap.add_argument("log"); ap.add_argument("csv")
ap.add_argument("--src-version", required=True)
ap.add_argument("--labels", choices=["modes", "env"], default="modes",
                help="modes: AFTER/ROWS/BEFORE labels; env: environment-setting labels (headline = default path)")
a = ap.parse_args()
text = Path(a.log).read_text(errors="replace")
blocks = re.split(r"(?m)^## config: ", text)[1:]
n = 0
for b in blocks:
    label, body = b.split("\n", 1)
    ce = "noce" if ("ce=0" in label or "NO_AES_CE=1" in label) else "ce"
    rep = "median"
    if a.labels == "modes":
        mode = re.search(r"\b(BEFORE|AFTER|ROWS)\b", label)
        if not mode:
            continue
        prefix = {"AFTER": "", "ROWS": "rows-", "BEFORE": "prev-"}[mode.group(1)]
        r = re.search(r"\b(r\d)\b", label)
        rep = r.group(1) if r else "median"
    else:
        if "ZKD_CAM_PROF" in label:
            continue
        is_lowmem = (
            "ZKD_CAM_SLOTMAJOR=0" in label
            or "CAM_LOWMEM=1" in label
            or bool(re.search(r"\blowmem\b", label))
            or bool(re.search(r"\bpath=lowmem\b", body))
        )
        prefix = "lowmem-" if is_lowmem else ""
        if prefix == "":
            continue  # keep only the low-memory rows from this kind of log
    hdr = re.search(r"threads=(\d+)", body)
    if not hdr:
        continue
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "b.log"
        log.write_text(body)
        ns = argparse.Namespace(log=str(log), csv=a.csv, system="zkdarkroom", variant=prefix + ce, size_mp="",
                                isa="a35", cores=hdr.group(1), threads=hdr.group(1),
                                src_version=a.src_version, rep=rep)
        pb.cmd_camera(ns)
        n += 1
print(n, "blocks")
