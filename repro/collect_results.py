#!/usr/bin/env python3
"""Aggregate unified-schema benchmark CSVs into medians, min/max, and peak RSS max.

Reads one or more unified-schema CSV files (or all CSVs under --csv-dir except the
summary output) and writes a reduced summary CSV grouped by:
  (system, variant, hop, statement, size_mp, width, height, isa, cores, threads, phase)

For each group:
  - seconds: median, min, max across repetitions
  - peak_rss_kib: maximum across repetitions
  - proof_bytes, comm_bytes, digest: exact value (verified identical across repetitions)
  - SKIP rows (phase == "SKIP") are preserved with their reason.

Usage:
  python3 -I repro/collect_results.py --csv-dir results/csv --out results/csv/summary.csv
  python3 -I repro/collect_results.py --out results/csv/summary.csv results/csv/hops.csv ...

Python 3 standard library only.
"""

import argparse
import csv
import sys
from pathlib import Path

GROUP_KEY = (
    "system",
    "variant",
    "hop",
    "statement",
    "size_mp",
    "width",
    "height",
    "isa",
    "cores",
    "threads",
    "phase",
)

SUMMARY_FIELDS = [
    "system",
    "variant",
    "hop",
    "statement",
    "size_mp",
    "width",
    "height",
    "isa",
    "cores",
    "threads",
    "phase",
    "reps",
    "seconds_median",
    "seconds_min",
    "seconds_max",
    "peak_rss_kib_max",
    "proof_bytes",
    "comm_bytes",
    "digest",
    "src_version",
    "skip_reason",
]


def median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def fmt_float(val: float) -> str:
    return f"{val:.5f}".rstrip("0").rstrip(".") if val != 0 else "0"


def check_exact(values: list[str], col: str, key: tuple[str, ...], strict: bool) -> str:
    uniq = sorted({v for v in values if v != ""})
    if not uniq:
        return ""
    if len(uniq) > 1:
        msg = f"collect_results.py: {col} mismatch in group {key}: {uniq}"
        if strict:
            sys.exit(msg)
        print(f"WARN: {msg}", file=sys.stderr)
    return uniq[0]


def sort_key(row: dict[str, str]) -> tuple:
    try:
        mp = float(row["size_mp"]) if row["size_mp"] else -1.0
    except ValueError:
        mp = -1.0
    try:
        cores = int(row["cores"]) if row["cores"] else 0
    except ValueError:
        cores = 0
    try:
        threads = int(row["threads"]) if row["threads"] else 0
    except ValueError:
        threads = 0
    return (
        row["system"],
        row["isa"],
        row["hop"],
        row["statement"],
        row["variant"],
        mp,
        cores,
        threads,
        row["phase"],
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Aggregate unified CSV files into summary statistics.")
    ap.add_argument("--csv-dir", default="results/csv", help="Directory containing input CSV files")
    ap.add_argument("--out", default="results/csv/summary.csv", help="Output summary CSV path")
    ap.add_argument("--allow-mismatch", action="store_true", help="Warn instead of failing on exact-field mismatches")
    ap.add_argument("inputs", nargs="*", help="Explicit input CSV files (overrides --csv-dir glob)")
    args = ap.parse_args()

    out_path = Path(args.out).resolve()
    if args.inputs:
        input_paths = [Path(p) for p in args.inputs]
    else:
        csv_dir = Path(args.csv_dir)
        input_paths = sorted(
            p for p in csv_dir.glob("*.csv") if p.resolve() != out_path
        )

    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    skip_rows: list[dict[str, str]] = []
    total_in = 0

    for path in input_paths:
        if not path.is_file():
            print(f"WARN: skipping missing input {path}", file=sys.stderr)
            continue
        with path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or "system" not in reader.fieldnames or "phase" not in reader.fieldnames:
                continue
            for row in reader:
                total_in += 1
                if row.get("phase") == "SKIP":
                    skip_rows.append(row)
                    continue
                key = tuple(row.get(k, "") for k in GROUP_KEY)
                groups.setdefault(key, []).append(row)

    strict = not args.allow_mismatch
    out_rows: list[dict[str, str]] = []

    for key, rows in groups.items():
        base = dict(zip(GROUP_KEY, key))
        secs: list[float] = []
        rss: list[int] = []
        for r in rows:
            if r.get("seconds", "") != "":
                secs.append(float(r["seconds"]))
            if r.get("peak_rss_kib", "") != "":
                rss.append(int(round(float(r["peak_rss_kib"]))))

        src_versions = sorted({r.get("src_version", "") for r in rows if r.get("src_version", "")})
        out_rows.append(
            {
                **base,
                "reps": str(len(rows)),
                "seconds_median": fmt_float(median(secs)) if secs else "",
                "seconds_min": fmt_float(min(secs)) if secs else "",
                "seconds_max": fmt_float(max(secs)) if secs else "",
                "peak_rss_kib_max": str(max(rss)) if rss else "",
                "proof_bytes": check_exact([r.get("proof_bytes", "") for r in rows], "proof_bytes", key, strict),
                "comm_bytes": check_exact([r.get("comm_bytes", "") for r in rows], "comm_bytes", key, strict),
                "digest": check_exact([r.get("digest", "") for r in rows], "digest", key, strict),
                "src_version": ";".join(src_versions),
                "skip_reason": "",
            }
        )

    for r in skip_rows:
        reason = r.get("digest", "")
        if reason.startswith("reason:"):
            reason = reason[len("reason:") :]
        out_rows.append(
            {
                **{k: r.get(k, "") for k in GROUP_KEY},
                "reps": "0",
                "seconds_median": "",
                "seconds_min": "",
                "seconds_max": "",
                "peak_rss_kib_max": "",
                "proof_bytes": "",
                "comm_bytes": "",
                "digest": "",
                "src_version": r.get("src_version", ""),
                "skip_reason": reason,
            }
        )

    out_rows.sort(key=sort_key)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"wrote {len(out_rows)} summary rows (from {total_in} input rows across {len(input_paths)} files) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
