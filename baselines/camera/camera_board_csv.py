#!/usr/bin/env python3
"""Summarize camera-step CAMRUN logs measured on the 4x Cortex-A35 board into a CSV.

Usage: camera_board_csv.py [--n1 camera-baselines-arm.csv] [--out camera-baselines-board.csv] LOG...

Each log holds the CAMRUN lines of one (system, size) configuration, written by
camera_lib.sh on the board (run 'wN' = warm-up, '1'..'N' = measured). The CSV has one row per
measured configuration (median over the measured runs, maximum process RSS) and one row per
system that does not fit the camera DRAM (taken from the Neoverse-N1 peak RSS in the reference
CSV; those systems are not run on the board). Stock C2PA also gets total rows (SHA-256 plus one
ECDSA P-256 signature, with and without the crypto extensions).
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera_arm_csv import GEOMETRY, KIND, SIZE_ORDER, SYS_ORDER  # noqa: E402

CAMERA_DRAM_KIB = 512 * 1024
BOARD = "RK3308B 4x A35 @ 1.104 GHz"
COLUMNS = ["system", "phase", "size", "measured", "board_seconds", "board_rss_kb", "ipc",
           "fits_512mb", "n1_rss_kb", "note"]
NOT_RUN = {("veritas-mode2", "commit"), ("hyperveritas", "commit")}


def sig(x, n=5):
    import math
    d = max(0, n - 1 - math.floor(math.log10(abs(x)))) if x else 0
    return f"{x:.{d}f}"


def num(x):
    try:
        return int(x)
    except ValueError:
        return None


def read_n1(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(ln for ln in f if not ln.startswith("#"))]


def parse(logs):
    runs = {}
    for path in sorted(logs, key=lambda p: Path(p).stat().st_mtime):
        per = {}
        for line in Path(path).read_text(errors="replace").splitlines():
            f = line.strip().split(",")
            if f[0] != "CAMRUN" or len(f) != 10:
                continue
            _, system, edit, size, run, sec, rss, cyc, ins, _tclk = f
            per.setdefault((system, edit, size), []).append(
                dict(run=run, sec=sec, rss=num(rss), cyc=num(cyc), ins=num(ins)))
        runs.update(per)  # the newest log wins
    return runs


def n1_rss(n1, system, edit, size):
    for r in n1:
        if (r["system"], r["phase"], r["size"]) == (system, edit, size) and r["n1_rss_kb"]:
            return int(r["n1_rss_kb"])
    return ""


def summarize(key, rs, n1):
    system, edit, size = key
    measured = [r for r in rs if not r["run"].startswith("w")]
    warm = len(rs) - len(measured)
    geom = GEOMETRY.get((system, size), "")
    why = KIND.get((system, edit), ("", ""))[1]
    if any(r["sec"].startswith("FAILED") or r["sec"] == "NA" for r in rs) or not measured:
        return dict(system=system, phase=edit, size=size, measured="no", board_seconds="", board_rss_kb="",
                    ipc="", fits_512mb="", n1_rss_kb=n1_rss(n1, *key), note=f"{geom}; run failed on the board")
    t = statistics.median(float(r["sec"]) for r in measured)
    rss = max(r["rss"] for r in rs if r["rss"] is not None)
    cyc = sum(r["cyc"] or 0 for r in measured)
    ins = sum(r["ins"] or 0 for r in measured)
    ipc = "NA" if system == "c2pa-stock" or not (cyc and ins) else f"{ins / cyc:.2f}"
    notes = [geom, why, f"{BOARD}", f"median of {len(measured)} after {warm} warm-up" + ("" if warm == 1 else "s")]
    if system == "c2pa-stock":
        notes.append("RSS is the Python process")
    return dict(system=system, phase=edit, size=size, measured="yes", board_seconds=sig(t),
                board_rss_kb=rss, ipc=ipc, fits_512mb="yes" if rss <= CAMERA_DRAM_KIB else "no",
                n1_rss_kb=n1_rss(n1, *key), note="; ".join(n for n in notes if n))


def c2pa_totals(rows):
    out = []
    by = {(r["phase"], r["size"]): r for r in rows if r["system"] == "c2pa-stock" and r["measured"] == "yes"}
    for size in SIZE_ORDER:
        sign = by.get(("ecdsa-p256-sign", size))
        for sha, label in (("sha256", "total"), ("sha256-noce", "total-noce")):
            s = by.get((sha, size))
            if not (s and sign):
                continue
            rss = max(int(s["board_rss_kb"]), int(sign["board_rss_kb"]))
            out.append(dict(system="c2pa-stock", phase=label, size=size, measured="yes",
                            board_seconds=sig(float(s["board_seconds"]) + float(sign["board_seconds"])),
                            board_rss_kb=rss, ipc="NA", fits_512mb="yes" if rss <= CAMERA_DRAM_KIB else "no",
                            n1_rss_kb=s["n1_rss_kb"],
                            note=f"{sha} + ecdsa-p256-sign on {BOARD}; RSS is the Python process"))
    return out


def not_run(n1):
    out = []
    for r in n1:
        if (r["system"], r["phase"]) not in NOT_RUN:
            continue
        mib = int(r["n1_rss_kb"]) / 1024
        geom = GEOMETRY.get((r["system"], r["size"]), "")
        why = KIND.get((r["system"], r["phase"]), ("", ""))[1]
        out.append(dict(system=r["system"], phase=r["phase"], size=r["size"], measured="no", board_seconds="",
                        board_rss_kb="", ipc="", fits_512mb="no", n1_rss_kb=r["n1_rss_kb"],
                        note=f"{geom}; {why}; not run on the board: Neoverse-N1 peak RSS {mib:.0f} MiB "
                             f"exceeds the 512 MiB camera DRAM (487 MiB board, no swap)"))
    return out


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--n1", type=Path, default=here.parents[1] / "results" / "reference" / "camera-baselines-arm.csv")
    ap.add_argument("--out", type=Path, default=here.parents[1] / "results" / "csv" / "camera-baselines-board.csv")
    a = ap.parse_args()
    n1 = read_n1(a.n1)
    rows = [summarize(k, rs, n1) for k, rs in parse(a.logs).items()]
    rows += c2pa_totals(rows) + not_run(n1)
    rows.sort(key=lambda r: (SYS_ORDER.index(r["system"]) if r["system"] in SYS_ORDER else 99, r["phase"],
                             SIZE_ORDER.index(r["size"]) if r["size"] in SIZE_ORDER else 99))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)")
    for r in rows:
        rss = f"{int(r['board_rss_kb']) / 1024:.1f}" if r["board_rss_kb"] != "" else ""
        print(f"{r['system']:<14} {r['phase']:<16} {r['size']:<7} {r['board_seconds']:>10} {rss:>8} {r['fits_512mb']:>4}")


if __name__ == "__main__":
    main()
