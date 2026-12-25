#!/usr/bin/env python3
"""Convert a wasm verifier timing log into unified-schema rows (one median row per configuration).

Usage: import_wasm.py LOG CSV --width W --height H --src-version V
The log holds the Node single-thread runs (`== wasm WxH [flags]`), the Node worker run
(`== parallel WxH workers=...`) and the headless browser run (`== browser WxH workers=...`),
each followed by `/usr/bin/time -v` output. Rows use isa `wasm-simd128`, phase `verify`,
`cores`/`threads` set to the worker count, and the medians in seconds.
"""
import argparse, csv, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import parse_bench as pb

ap = argparse.ArgumentParser()
ap.add_argument("log"); ap.add_argument("csv")
ap.add_argument("--width", type=int, required=True); ap.add_argument("--height", type=int, required=True)
ap.add_argument("--src-version", required=True)
ap.add_argument("--variant-prefix", default="", help="prefix for every variant name, e.g. real:<id>:")
ap.add_argument("--size-mp", default="", help="size label overriding the geometry")
a = ap.parse_args()
text = Path(a.log).read_text(errors="replace")
blocks = re.split(r"(?m)^== ", text)[1:]
rows = []
def row(variant, workers, ms, rss=""):
    rows.append({"system": "zkdarkroom", "variant": a.variant_prefix + variant, "hop": "e2e", "statement": "chain-3hop",
                 "size_mp": pb.format_size_mp(a.width, a.height, a.size_mp), "width": a.width, "height": a.height,
                 "isa": "wasm-simd128", "cores": workers, "threads": workers, "phase": "verify",
                 "rep": "median", "seconds": f"{ms / 1000:.4f}", "peak_rss_kib": rss, "proof_bytes": "",
                 "comm_bytes": "", "digest": "", "src_version": a.src_version})
for b in blocks:
    head = b.splitlines()[0]
    rss = pb.parse_max_rss_kib(b)
    if head.startswith("wasm "):
        m = re.search(r"median_ms=([\d.]+).*host_aes=(\d)", b)
        row("node-host-aes" if m.group(2) == "1" else "node-portable", 1, float(m.group(1)), rss)
    elif head.startswith("parallel "):
        matches = list(re.finditer(r"workers=(\d+) parts=\S+ result=accept median_ms=([\d.]+)", b))
        max_w = max((int(m.group(1)) for m in matches), default=0)
        for m in matches:
            w = int(m.group(1))
            row("node-workers", w, float(m.group(2)), rss if w == max_w else "")
    elif head.startswith("browser "):
        j = json.loads(re.search(r"browser=\S+ (\{.*\})", b).group(1))
        for r in j["runs"]:
            if r["accept"]:
                row("chromium-workers", r["workers"], r["ms"])
        if j["single"]["accept"]:
            row("chromium-single", 1, j["single"]["ms"])
pb.append_rows(Path(a.csv), rows)
print(len(rows), "rows")
