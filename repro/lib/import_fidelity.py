#!/usr/bin/env python3
"""Import fidelity CSV into results/reference/fidelity.csv.

Usage: python3 repro/lib/import_fidelity.py INPUT [OUTPUT]
"""
import argparse
import csv
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=Path("results/reference/fidelity.csv"))
    args = parser.parse_args()
    fields = ["section", "scene", "width", "height", "param", "value_name", "value"]
    with args.input.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != fields:
            parser.error("unexpected CSV header")
        rows = list(reader)
    seen = set()
    for row in rows:
        if None in row or any(row[f] is None or not row[f] for f in fields):
            parser.error("malformed CSV row")
        key = tuple(row[f] for f in fields[:-1])
        if key in seen:
            parser.error(f"duplicate row: {key}")
        seen.add(key)
        try:
            value = float(row["value"])
            if math.isnan(value):
                raise ValueError()
        except ValueError:
            parser.error(f"non-finite or invalid value: {row['value']}")
        row["corpus"] = "1" if row["scene"].startswith("corpus:") else "0"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields + ["corpus"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
