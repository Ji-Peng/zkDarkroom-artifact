#!/usr/bin/env python3
"""Project Bayer camera timings measured on Neoverse-N1 cores to a 4-core Cortex-A35.

Usage: project_camera.py [CSV] [--f-n1 GHz] [--f-a35 GHz]

T_A35 = T_N1 * (f_N1 / f_A35) * R_cyc, with R_cyc = 4.0 (range 3.0-4.5) for NEON-dominated code
and f_A35 = 1.3 GHz (band 1.0-1.5 GHz). The signer's time is dominated by the NEON `crt2`
kernel, so the NEON ratio is applied to the whole capture; the no-AES-CE rows run their AES in
scalar code, for which the NEON ratio is an upper bound. Prints one row per configuration: the
measured N1 time, the point estimate, the range over R_cyc, and the range over R_cyc and f_A35.
"""
import csv
import sys

R_POINT, R_LO, R_HI = 4.0, 3.0, 4.5
F_A35_BAND = (1.0, 1.5)
RATIOS = {"scalar": (2.5, 2.0, 3.0), "neon": (R_POINT, R_LO, R_HI)}


def project(t, kind="neon", f_n1=3.0, f_a35=1.3):
    """Return the point estimate and ratio range for a measured time."""
    return tuple(t * f_n1 / f_a35 * ratio for ratio in RATIOS[kind])


def main() -> int:
    args = sys.argv[1:]
    f_n1, f_a35 = 3.0, 1.3
    for flag in ("--f-n1", "--f-a35"):
        if flag in args:
            i = args.index(flag)
            val = float(args[i + 1])
            del args[i : i + 2]
            if flag == "--f-n1":
                f_n1 = val
            else:
                f_a35 = val
    path = args[0] if args else "results/bayer_camera_n1.csv"
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    print("signer,mp,aes,threads,t_n1_s,t_a35_s,t_a35_lo_s,t_a35_hi_s,t_a35_band_lo_s,t_a35_band_hi_s")
    for r in rows:
        if r["metric"] not in ("total", "frame_resident_ref"):
            continue
        t = float(r["median"])
        point, lo, hi = project(t, "neon", f_n1, f_a35)
        band_lo = t * f_n1 / F_A35_BAND[1] * R_LO
        band_hi = t * f_n1 / F_A35_BAND[0] * R_HI
        print(
            f"{r['signer']},{r['mp']},{r['aes']},{r['threads']},{t:.4f},"
            f"{point:.3f},{lo:.3f},{hi:.3f},{band_lo:.3f},{band_hi:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
