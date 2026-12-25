#!/usr/bin/env python3
"""Summarize CAMRUN logs into the camera baseline CSV."""

import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from project_camera import project
R_CYC = {"scalar": (2.5, 2.0, 3.0, 1.2), "neon": (4.0, 3.0, 4.5, 0.5)}  # point, lo, hi, A35 IPC cap
CAMERA_DRAM_KIB = 512 * 1024

# (system, edit) -> (R_cyc kind, justification)
KIND = {
    ("veritas-mode1", "hash"): ("scalar", "Goldilocks mul-add and u128 LCG per matrix entry; upstream sequential loop (1 thread)"),
    ("veritas-mode1", "hash-4t"): ("scalar", "same loop split over 4 threads with LCG jump-ahead (same digest)"),
    ("veritas-mode2", "commit"): ("scalar", "Plonky2 Goldilocks IFFT/LDE and Poseidon Merkle tree; 64x64-bit scalar multiplies dominate; rayon on 4 cores"),
    ("hyperveritas", "commit"): ("scalar", "Brakedown over Mersenne-127 (u128 arithmetic) and Blake2s column hashing; rayon on 4 cores"),
    ("tilesproof", "hash"): ("scalar", "upstream camera code: circomlibjs Poseidon in Node.js (WASM field arithmetic), 1 thread"),
    ("tilesproof", "hash-native"): ("scalar", "native Rust port (arkworks BN254 Montgomery arithmetic), tiles on 4 threads"),
    ("vimz", "hash-native"): ("scalar", "native Rust row-hash chain (arkworks Montgomery arithmetic over the vesta prime), rows on 4 threads"),
    ("c2pa-stock", "sha256"): ("neon", "OpenSSL SHA-256 with ARMv8 SHA-2 crypto extensions (SIMD unit), 1 thread"),
    ("c2pa-stock", "sha256-noce"): ("scalar", "OpenSSL portable SHA-256 (OPENSSL_armcap=0), 1 thread"),
    ("c2pa-stock", "ecdsa-p256-sign"): ("scalar", "OpenSSL nistp256 scalar assembly, 1 thread; mean of 200 signatures"),
}

# Upstream geometry behind each size label (for the note column).
GEOMETRY = {
    ("veritas-mode1", "12MP"): "4000x3000 px",
    ("veritas-mode1", "30MP"): "30,000,000 px",
    ("veritas-mode2", "12MP"): "4000x3000 px padded to 2^24",
    ("veritas-mode2", "30MP"): "4976x6632 px (33.0 MP) padded to 2^25",
    ("hyperveritas", "8.4MP"): "2^23 px",
    ("hyperveritas", "16.8MP"): "2^24 px",
    ("hyperveritas", "30MP"): "4000x7500 px (30 MP) zero-padded to 2^25 px",
    ("tilesproof", "12MP"): "356 tiles of 33x1025 (12.04 MP)",
    ("tilesproof", "30MP"): "450 tiles of 33x2049 (30.43 MP)",
    ("vimz", "4K"): "3840x2160",
    ("vimz", "12MP"): "4000x3000",
    ("vimz", "30MP"): "6000x5000",
    ("c2pa-stock", "12MP"): "5,483,319 B JPEG (q90 of the 4000x3000 frame)",
    ("c2pa-stock", "30MP"): "13,701,097 B JPEG (q90 of the 6000x5000 frame)",
}

SYS_ORDER = ["c2pa-stock", "veritas-mode1", "veritas-mode2", "hyperveritas", "tilesproof", "vimz"]
SIZE_ORDER = ["4K", "8.4MP", "12MP", "16.8MP", "30MP"]

COLUMNS = ["system", "phase", "size", "n1_seconds", "n1_rss_kb", "ipc", "rcyc_kind",
           "a35_seconds_point", "a35_seconds_lo", "a35_seconds_hi", "fits_512mb", "note"]


def sig(x, n=5):
    """Fixed-point text with n significant digits (no exponent)."""
    import math
    d = max(0, n - 1 - math.floor(math.log10(abs(x)))) if x else 0
    return f"{x:.{d}f}"


def proj(t, kind, which):
    return project(t, kind)[which]


def num(x):
    try:
        return int(x)
    except ValueError:
        return None


def parse_logs(paths):
    runs = {}  # key -> (mtime-ordered log index, list of runs)
    for idx, path in enumerate(sorted(paths, key=lambda p: Path(p).stat().st_mtime)):
        per_log = {}
        for line in Path(path).read_text(errors="replace").splitlines():
            if not line.startswith("CAMRUN,"):
                continue
            f = line.strip().split(",")
            if len(f) != 10:
                continue
            _, system, edit, size, run, sec, rss, cyc, ins, tclk = f
            per_log.setdefault((system, edit, size), []).append(
                {"run": run, "sec": sec, "rss": num(rss), "cyc": num(cyc), "ins": num(ins), "log": str(path)})
        for key, rs in per_log.items():
            runs[key] = rs  # newest log wins
    return runs


def summarize(key, rs):
    system, edit, size = key
    measured = [r for r in rs if not r["run"].startswith("w")]
    failed = [r for r in rs if r["sec"].startswith("FAILED") or r["sec"] == "NA"]
    kind, why = KIND.get((system, edit), ("scalar", "unclassified; scalar model"))
    geom = GEOMETRY.get((system, size), "")
    if failed or not measured:
        note = f"did not run: {failed[0]['sec'] if failed else 'no measured runs'}"
        rss = max((r["rss"] for r in rs if r["rss"]), default=None)
        return dict(system=system, phase=edit, size=size, n1_seconds="", n1_rss_kb=rss or "",
                    ipc="", rcyc_kind=kind, a35_seconds_point="", a35_seconds_lo="", a35_seconds_hi="",
                    fits_512mb="no" if rss and rss > CAMERA_DRAM_KIB else "", note=f"{geom}; {note}")
    t = statistics.median(float(r["sec"]) for r in measured)
    rss = max((r["rss"] for r in rs if r["rss"] is not None), default=0)
    cyc = sum(r["cyc"] or 0 for r in measured)
    ins = sum(r["ins"] or 0 for r in measured)
    ipc = ins / cyc if cyc and ins else None
    fits = rss <= CAMERA_DRAM_KIB
    notes = [geom, why, f"median of {len(measured)}"]
    if system == "c2pa-stock":
        ipc = None  # the Python interpreter dominates the process counters
        notes.append("RSS is the Python process")
    if ipc is not None:
        ipc_a35 = ipc / R_CYC[kind][0]
        cap = R_CYC[kind][3]
        notes.append(f"IPC_A35={ipc_a35:.2f} {'<=' if ipc_a35 <= cap else '>'} {cap} cap")
    if not fits:
        notes.append(f"peak RSS {rss / 1024:.0f} MiB > 512 MiB: not runnable on the camera (time projected anyway)")
    return dict(system=system, phase=edit, size=size, n1_seconds=sig(t), n1_rss_kb=rss,
                ipc=f"{ipc:.2f}" if ipc is not None else "NA", rcyc_kind=kind,
                a35_seconds_point=sig(proj(t, kind, 0)), a35_seconds_lo=sig(proj(t, kind, 1)),
                a35_seconds_hi=sig(proj(t, kind, 2)), fits_512mb="yes" if fits else "no",
                note="; ".join(n for n in notes if n))


def c2pa_totals(rows):
    """Stock C2PA camera: SHA-256 over the file plus one signature (CE and no-CE variants)."""
    out = []
    by = {(r["phase"], r["size"]): r for r in rows if r["system"] == "c2pa-stock" and r["n1_seconds"]}
    for size in SIZE_ORDER:
        sign = by.get(("ecdsa-p256-sign", size))
        for sha_phase, label in (("sha256", "total"), ("sha256-noce", "total-noce")):
            sha = by.get((sha_phase, size))
            if not (sha and sign):
                continue
            vals = {c: float(sha[c]) + float(sign[c]) for c in
                    ("n1_seconds", "a35_seconds_point", "a35_seconds_lo", "a35_seconds_hi")}
            rss = max(int(sha["n1_rss_kb"]), int(sign["n1_rss_kb"]))
            out.append(dict(system="c2pa-stock", phase=label, size=size, n1_seconds=sig(vals['n1_seconds']),
                            n1_rss_kb=rss, ipc="NA", rcyc_kind="scalar" if sha["rcyc_kind"] == "scalar" else f"{sha['rcyc_kind']}+scalar",
                            a35_seconds_point=sig(vals['a35_seconds_point']),
                            a35_seconds_lo=sig(vals['a35_seconds_lo']),
                            a35_seconds_hi=sig(vals['a35_seconds_hi']), fits_512mb="yes" if rss <= CAMERA_DRAM_KIB else "no",
                            note=f"{sha_phase} + ecdsa-p256-sign, each projected with its own R_cyc; RSS is the Python process"))
    return out


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=here.parents[1] / "results" / "csv" / "camera-baselines-arm.csv")
    a = ap.parse_args()
    logs = a.logs or sorted((here.parents[1] / "results" / "raw" / "camera-baselines").glob("*.log"))
    if not logs:
        sys.exit("camera_arm_csv.py: no logs")
    rows = [summarize(k, rs) for k, rs in parse_logs(logs).items()]
    rows += c2pa_totals(rows)

    def order(r):
        s = SYS_ORDER.index(r["system"]) if r["system"] in SYS_ORDER else 99
        z = SIZE_ORDER.index(r["size"]) if r["size"] in SIZE_ORDER else 99
        return (s, r["phase"], z)

    rows.sort(key=order)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)")
    fmt = "{:<14} {:<16} {:<7} {:>10} {:>9} {:>5} {:<12} {:>9} {:>17} {:>4}"
    print(fmt.format("system", "phase", "size", "N1 (s)", "RSS MiB", "IPC", "R_cyc", "A35 (s)", "A35 range (s)", "fits"))
    for r in rows:
        rss = f"{int(r['n1_rss_kb']) / 1024:.1f}" if r["n1_rss_kb"] != "" else ""
        rng = f"{r['a35_seconds_lo']}-{r['a35_seconds_hi']}" if r["a35_seconds_lo"] else ""
        print(fmt.format(r["system"], r["phase"], r["size"], r["n1_seconds"], rss, r["ipc"], r["rcyc_kind"],
                         r["a35_seconds_point"], rng, r["fits_512mb"]))


if __name__ == "__main__":
    main()
