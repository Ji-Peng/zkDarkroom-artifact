#!/usr/bin/env python3
"""Convert per-repetition chain_bench runs into unified-schema CSV rows.

Input is a run directory with one `item-NNN-rep-RRR.stdout` file per timed invocation and the
matching `.time` file (the output of `/usr/bin/time -v` on Linux or `/usr/bin/time -l` on macOS)
beside it, plus `summary.csv` whose `item` column lists the invocation arguments in item order.
Warm-up runs are not read.

For macOS runs produced by `repro/mac/run_m4pro.sh`, pass `--platform apple-m4pro` (which sets
`isa=apple-m4pro`, `variant=measured`, and `cores=threads` per item, analogous to
`results/reference/m4pro-projected.csv` so `make_paper_numbers.py` can select `measured` vs
`projected`). If RUNDIR is a Mac stamp directory containing `chain/` (and optionally `scaling/`),
both subdirectories are imported (`variant=measured` for `chain/`, `variant=measured-scaling` for
`scaling/` unless `--variant` is explicitly provided).

Usage:
  import_runs.py RUNDIR CSV --isa TIER --cores N --src-version V [--variant star]
  import_runs.py RUNDIR CSV --platform apple-m4pro --src-version V [--variant measured]

Every invocation yields prove, per-hop, per-phase, Hop 1 sub-phase, verify and size rows through
`parse_bench.py chain`. An item that verifies with more than one thread keeps only its verify
rows, so the prover medians come from the items with a single-thread verifier.
Python 3 standard library only.
"""

import argparse
import csv
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parse_bench  # noqa: E402


def import_one_dir(
    rundir: Path,
    out: Path,
    *,
    isa: str,
    cores_spec: str,
    src_version: str,
    default_variant: str,
    item_variants: str,
    item_size_mp: str,
) -> int:
    with (rundir / "summary.csv").open(newline="", encoding="utf-8") as fh:
        items = list(dict.fromkeys(row["item"] for row in csv.DictReader(fh)))
    added = 0
    for stdout in sorted(rundir.glob("item-*-rep-*.stdout")):
        m = re.fullmatch(r"item-(\d+)-rep-(\d+)\.stdout", stdout.name)
        if not m:
            continue
        idx, rep = int(m.group(1)), int(m.group(2))
        kv = dict(t.split("=", 1) for t in items[idx - 1].split() if "=" in t)
        threads = kv.get("threads", "1")
        cores = threads if cores_spec == "auto" else cores_spec
        vthreads = int(kv.get("vthreads", "1"))
        variant = item_variants.split(",")[idx - 1] if item_variants else default_variant
        size_mp = item_size_mp.split(",")[idx - 1] if item_size_mp else ""
        timing = stdout.with_suffix(".time")
        text = stdout.read_text(encoding="utf-8", errors="replace") + "\n" + (
            timing.read_text(encoding="utf-8", errors="replace") if timing.exists() else ""
        )
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text(text, encoding="utf-8")
            tmp_csv = Path(tmp) / "rows.csv"
            ns = argparse.Namespace(
                log=str(log),
                csv=str(tmp_csv),
                proofsize_csv=str(tmp_csv),
                system="zkdarkroom",
                variant=variant,
                size_mp=size_mp,
                isa=isa,
                cores=cores,
                threads=threads,
                src_version=src_version,
                rep=str(rep),
            )
            parse_bench.cmd_chain(ns)
            with tmp_csv.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
        if vthreads > 1:
            rows = [r for r in rows if r["phase"] == "verify"]
        parse_bench.append_rows(out, rows)
        added += len(rows)
    return added


def has_item_summary(d: Path) -> bool:
    p = d / "summary.csv"
    if not p.is_file():
        return False
    with p.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return bool(reader.fieldnames and "item" in reader.fieldnames)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("csv")
    ap.add_argument("--isa", default="")
    ap.add_argument("--platform", default="", help="platform label (e.g. apple-m4pro); sets isa and defaults variant=measured, cores=auto")
    ap.add_argument("--cores", default="", help="physical cores per item, or 'auto' to match each item's threads")
    ap.add_argument("--src-version", required=True)
    ap.add_argument("--variant", default="")
    ap.add_argument("--item-variants", default="", help="comma-separated variant per item (overrides --variant)")
    ap.add_argument("--item-size-mp", default="", help="comma-separated size label per item (overrides the geometry)")
    args = ap.parse_args()

    isa = args.isa or args.platform
    if not isa:
        ap.error("either --isa or --platform is required")
    cores_spec = args.cores or ("auto" if args.platform else "")
    if not cores_spec:
        ap.error("--cores is required unless --platform is set")
    default_variant = args.variant or ("measured" if args.platform else "star")

    rundir = Path(args.rundir)
    out = Path(args.csv)
    added = 0

    if has_item_summary(rundir):
        added += import_one_dir(
            rundir,
            out,
            isa=isa,
            cores_spec=cores_spec,
            src_version=args.src_version,
            default_variant=default_variant,
            item_variants=args.item_variants,
            item_size_mp=args.item_size_mp,
        )
    else:
        # Mac stamp directory layout: chain/ and optional scaling/.
        chain_dir = rundir / "chain"
        scaling_dir = rundir / "scaling"
        found = False
        if has_item_summary(chain_dir):
            found = True
            added += import_one_dir(
                chain_dir,
                out,
                isa=isa,
                cores_spec=cores_spec,
                src_version=args.src_version,
                default_variant=default_variant,
                item_variants=args.item_variants,
                item_size_mp=args.item_size_mp,
            )
        if has_item_summary(scaling_dir):
            found = True
            scale_variant = args.variant if args.variant else (
                f"{default_variant}-scaling" if args.platform else "scaling"
            )
            added += import_one_dir(
                scaling_dir,
                out,
                isa=isa,
                cores_spec="auto",
                src_version=args.src_version,
                default_variant=scale_variant,
                item_variants="",
                item_size_mp="",
            )
        if not found:
            sys.exit(f"import_runs.py: no summary.csv with 'item' column in {rundir} (or {chain_dir})")

    print(f"{out}: {added} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
