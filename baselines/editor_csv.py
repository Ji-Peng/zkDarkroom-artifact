#!/usr/bin/env python3
"""Convert RESULT and SKIP lines of one baseline run log into unified-schema CSV rows."""
import argparse
import csv
import os

COLUMNS = ["system", "variant", "hop", "statement", "size_mp", "width", "height", "isa", "cores",
           "threads", "phase", "rep", "seconds", "peak_rss_kib", "proof_bytes", "comm_bytes",
           "digest", "src_version"]

VERSION = {
    "vimz": "9505c178cd7767bdbd74857617a6968df699d8de",
    "hyperveritas": "915c48a29252067121832ea9c51fdaff5ec9a961",
    "tilesproof": "da4d23d70475b48ad134b0cfa40b70d643f65e81",
    "veritas-mode1": "9947301146297c883e3c515c367e264eaee24178",
    "veritas-mode2": "9947301146297c883e3c515c367e264eaee24178",
}
VARIANT = {
    "vimz": "nova-circom",
    "hyperveritas": "brakedown",
    "tilesproof": "poseidon-groth16-tiles",
    "veritas-mode1": "ajtai-plonky2-fri",
    "veritas-mode2": "plonky2-fri",
}
# (system, size label) -> (size_mp, width, height, note appended to the variant)
GEOM = {
    ("vimz", "1MP"): (0.92, 1280, 720, "hd"), ("vimz", "HD"): (0.92, 1280, 720, "hd"),
    ("vimz", "4K"): (8.29, 3840, 2160, "4k"),
    ("vimz", "12MP"): (12.0, 4000, 3000, ""), ("vimz", "30MP"): (30.0, 6000, 5000, ""),
    ("hyperveritas", "8.4MP"): (8.39, 4096, 2048, "2^23"),
    ("hyperveritas", "16.8MP"): (16.78, 4096, 4096, "2^24"),
    ("hyperveritas", "30MP"): (30.0, 4000, 7500, "padded-2^25"),
    ("hyperveritas", "12MP"): (12.0, 4000, 3000, ""),
    ("tilesproof", "12MP"): (12.04, 1025, 11748, "356-tiles-33x1025"),
    ("tilesproof", "30MP"): (30.43, 2049, 14850, "450-tiles-33x2049"),
    ("veritas-mode1", "12MP"): (12.0, 4000, 3000, "1-channel"),
    ("veritas-mode1", "30MP"): (30.0, 6000, 5000, "1-channel"),
    ("veritas-mode2", "12MP"): (12.0, 4000, 3000, ""),
    ("veritas-mode2", "30MP"): (33.0, 4976, 6632, ""),
}


def row(system, size, edit, phase, rep, sec, rss, nbytes, isa, cores, threads):
    mp, w, h, note = GEOM.get((system, size), ("NA", "NA", "NA", ""))
    variant = VARIANT[system] + (":" + note if note else "")
    return [system, variant, "edit", edit, mp, w, h, isa, cores, threads, phase, rep, sec, rss,
            nbytes, "NA", "NA", VERSION[system]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--system", required=True)
    ap.add_argument("--isa", required=True)
    ap.add_argument("--cores", type=int, required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    last_rss = {}
    for line in open(a.log, errors="replace"):
        f = line.rstrip("\n").split(",")
        if f[0] == "RESULT" and len(f) >= 8 and f[4] in ("prove", "verify"):
            _, system, edit, size, phase, sec, nbytes, rss = f[:8]
            if phase == "prove":
                last_rss[(edit, size)] = rss
            if phase == "verify":
                rss = last_rss.get((edit, size), rss)  # one process per edit: report its peak
            if system != a.system:
                continue
            rows.append(row(system, size, edit, phase, a.rep, sec, rss, nbytes, a.isa, a.cores, a.threads))
        elif f[0] == "SKIP" and len(f) >= 5:
            _, system, edit, size = f[:4]
            reason = ",".join(f[4:])
            r = row(system, size, edit, "SKIP", a.rep, "NA", "NA", "NA", a.isa, a.cores, a.threads)
            r[16] = reason  # digest column carries the reason for SKIP rows
            rows.append(r)
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(COLUMNS)
        w.writerows(rows)


if __name__ == "__main__":
    main()
