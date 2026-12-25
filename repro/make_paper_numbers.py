#!/usr/bin/env python3
"""Generate results/generated/numbers.tex from unified CSVs and repro/paper_numbers.toml.

Each entry in paper_numbers.toml emits one LaTeX definition:
  \\expandafter\\def\\csname gen@<key>\\endcsname{<value>}

Prints any active keys missing CSV data and any commented `# TODO: <key>` entries
to stderr so missing numbers are always visible.

Usage:
  python3 -I repro/make_paper_numbers.py [--map repro/paper_numbers.toml] \
      [--csv-dir results/csv] [--out results/generated/numbers.tex] \
      [--isa avx512] [--strict]

Python 3.10+ standard library only (uses tomllib on 3.11+, pure-stdlib parser on 3.10).
"""

import argparse
import csv
import decimal
import re
import sys
from pathlib import Path

try:
    import tomllib  # type: ignore[attr-defined]
except ModuleNotFoundError:
    tomllib = None


# ---------------------------------------------------------------------------
# Minimal pure-stdlib TOML parser fallback for Python 3.10
# Supports: comments, [a."b-c"] table headers, strings, ints, floats, bools,
# and single-line inline tables { k = "v", ... }.
# ---------------------------------------------------------------------------


def _strip_comment(line: str) -> str:
    in_str = False
    esc = False
    for i, ch in enumerate(line):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
        elif ch == "#" and not in_str:
            return line[:i]
    return line


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    in_str = False
    esc = False
    depth = 0
    for ch in text:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if ch == "\\" and in_str:
            cur.append(ch)
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            cur.append(ch)
        elif not in_str and ch in "{[":
            depth += 1
            cur.append(ch)
        elif not in_str and ch in "}]":
            depth -= 1
            cur.append(ch)
        elif not in_str and depth == 0 and ch == sep:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_key_segment(seg: str) -> str:
    seg = seg.strip()
    if len(seg) >= 2 and seg[0] == '"' and seg[-1] == '"':
        return seg[1:-1]
    return seg


def _split_dotted_key(expr: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    in_str = False
    for ch in expr:
        if ch == '"':
            in_str = not in_str
            cur.append(ch)
        elif ch == "." and not in_str:
            parts.append(_parse_key_segment("".join(cur)))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append(_parse_key_segment("".join(cur)))
    return parts


def _parse_value(raw: str):
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        return bytes(raw[1:-1], "utf-8").decode("unicode_escape")
    if raw.startswith("{") and raw.endswith("}"):
        inner = raw[1:-1].strip()
        tbl = {}
        if inner:
            for item in _split_top_level(inner, ","):
                k, _, v = item.partition("=")
                tbl[_parse_key_segment(k)] = _parse_value(v)
        return tbl
    if raw == "true":
        return True
    if raw == "false":
        return False
    if re.fullmatch(r"[+-]?\d+", raw):
        return int(raw)
    if re.fullmatch(r"[+-]?\d+\.\d+(?:[eE][+-]?\d+)?", raw):
        return float(raw)
    raise ValueError(f"unsupported TOML value: {raw!r}")


def load_toml(path: Path) -> dict:
    raw_bytes = path.read_bytes()
    if tomllib is not None:
        return tomllib.loads(raw_bytes.decode("utf-8"))
    root: dict = {}
    cur = root
    for lineno, orig in enumerate(raw_bytes.decode("utf-8").splitlines(), 1):
        line = _strip_comment(orig).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            keys = _split_dotted_key(line[1:-1].strip())
            cur = root
            for k in keys:
                cur = cur.setdefault(k, {})
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{lineno}: expected key = value")
        k_raw, _, v_raw = line.partition("=")
        keys = _split_dotted_key(k_raw.strip())
        target = cur
        for k in keys[:-1]:
            target = target.setdefault(k, {})
        target[keys[-1]] = _parse_value(v_raw)
    return root


def scan_todo_keys(path: Path) -> list[tuple[str, str]]:
    todos: list[tuple[str, str]] = []
    pat = re.compile(r"^\s*#\s*TODO:\s*([a-z0-9-]+)(?:\s*[—:-]\s*(.*))?$")
    for line in path.read_text(encoding="utf-8").splitlines():
        m = pat.match(line)
        if m:
            todos.append((m.group(1), (m.group(2) or "").strip()))
    return todos


# ---------------------------------------------------------------------------
# Statistics, unit conversion, and deterministic half-up formatting
# ---------------------------------------------------------------------------

UNIT_DIVISORS = {
    ("value", ""): 1.0,
    ("seconds", "s"): 1.0,
    ("seconds", "ms"): 1e-3,
    ("peak_rss_kib", "kib"): 1.0,
    ("peak_rss_kib", "mib"): 1024.0,
    ("peak_rss_kib", "gib"): 1024.0 * 1024.0,
    ("proof_bytes", "bytes"): 1.0,
    ("proof_bytes", "kb"): 1000.0,
    ("proof_bytes", "kib"): 1024.0,
    ("proof_bytes", "mb"): 1_000_000.0,
    ("proof_bytes", "mib"): 1024.0 * 1024.0,
    ("comm_bytes", "bytes"): 1.0,
    ("comm_bytes", "kb"): 1000.0,
    ("comm_bytes", "kib"): 1024.0,
    ("comm_bytes", "mb"): 1_000_000.0,
    ("comm_bytes", "mib"): 1024.0 * 1024.0,
    ("comm_bytes", "gb"): 1_000_000_000.0,
    # Camera-baseline CSV (camera-baselines-arm.csv) columns.
    ("a35_seconds_point", "s"): 1.0,
    ("n1_rss_kb", "mib"): 1024.0,
    ("n1_rss_kb", "gib"): 1024.0 * 1024.0,
    ("board_seconds", "s"): 1.0,
    ("board_rss_kb", "mib"): 1024.0,
    ("board_rss_kb", "gib"): 1024.0 * 1024.0,
    # Pseudo-field: megapixels = width * height / 1e6 (exact pixel count of the row).
    ("megapixels", ""): 1.0,
    # LibRaw fidelity evaluation (fidelity-libraw.csv) columns.
    ("psnr_db", ""): 1.0,
    ("ssim", ""): 1.0,
    ("ciede2000_mean", ""): 1.0,
    ("ciede2000_p99", ""): 1.0,
    ("mad", ""): 1.0,
    ("max_abs_diff", ""): 1.0,
    # JPEG Huffman overhead evaluation (jpeg-huffman.csv) columns.
    ("overhead_pct", ""): 1.0,
    ("savings_pct", ""): 1.0,
    ("canonical_bytes", "kb"): 1000.0,
    ("optimized_bytes", "kb"): 1000.0,
    # Constant-time camera audit (ct-camera.csv) columns.
    ("max_abs_t", ""): 1.0,
    ("n_samples", ""): 1.0,
    ("threshold", ""): 1.0,
    ("divisions", ""): 1.0,
    ("indirect_branches", ""): 1.0,
    ("instructions", ""): 1.0,
}


def quantile_linear(sorted_vals: list[float], p: float) -> float:
    n = len(sorted_vals)
    idx = p * (n - 1)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def compute_stat(values: list[float], stat: str, key: str) -> float:
    if stat == "median":
        s = sorted(values)
        n = len(s)
        return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    if stat == "iqr":
        s = sorted(values)
        return quantile_linear(s, 0.75) - quantile_linear(s, 0.25)
    if stat == "min":
        return min(values)
    if stat == "max":
        return max(values)
    if stat == "mean":
        return sum(values) / len(values)
    if stat == "first":
        return values[0]
    if stat == "exact":
        uniq = sorted(set(values))
        if len(uniq) > 1:
            raise ValueError(f"key '{key}': stat=exact got distinct values {uniq}")
        return uniq[0]
    raise ValueError(f"key '{key}': unsupported stat '{stat}'")


def format_number(val: float, fmt: str) -> str:
    # Conservative directional rounding for security bounds: ceil.<N>f / floor.<N>f.
    m_dir = re.fullmatch(r"(ceil|floor)\.(\d+)f", fmt)
    if m_dir:
        mode = decimal.ROUND_CEILING if m_dir.group(1) == "ceil" else decimal.ROUND_FLOOR
        dec = int(m_dir.group(2))
        q = decimal.Decimal("1") if dec == 0 else decimal.Decimal("1." + "0" * dec)
        d = decimal.Decimal(str(val)).quantize(q, rounding=mode)
        return f"{d:.{dec}f}"
    # LaTeX scientific notation: tex_sci<N> (e.g. 4.67\mathrm{e}5).
    m_sci = re.fullmatch(r"tex_sci(\d+)", fmt)
    if m_sci:
        dec = int(m_sci.group(1))
        q = decimal.Decimal("1") if dec == 0 else decimal.Decimal("1." + "0" * dec)
        d = decimal.Decimal(str(val))
        if d <= 0:
            raise ValueError(f"tex_sci requires positive value, got {val!r}")
        exp = d.adjusted()
        mant = d.scaleb(-exp).quantize(q, rounding=decimal.ROUND_HALF_UP)
        if mant >= decimal.Decimal("10"):
            mant = (mant / decimal.Decimal("10")).quantize(q, rounding=decimal.ROUND_HALF_UP)
            exp += 1
        return f"{mant:.{dec}f}\\mathrm{{e}}{exp}"
    # Deterministic ROUND_HALF_UP formatting for paper numbers.
    m = re.fullmatch(r"(,?)\.(\d+)f", fmt)
    if m:
        sep, dec = m.group(1), int(m.group(2))
        q = decimal.Decimal("1") if dec == 0 else decimal.Decimal("1." + "0" * dec)
        d = decimal.Decimal(str(val)).quantize(q, rounding=decimal.ROUND_HALF_UP)
        return f"{d:{sep}.{dec}f}"
    if fmt in ("d", ",d"):
        d = int(decimal.Decimal(str(val)).quantize(decimal.Decimal("1"), rounding=decimal.ROUND_HALF_UP))
        return f"{d:{fmt}}"
    return format(val, fmt)


def read_csv_cached(cache: dict[Path, list[dict[str, str]]], path: Path) -> list[dict[str, str]]:
    # Lines starting with '#' (provenance comments) are skipped.
    if path not in cache:
        if not path.is_file():
            cache[path] = []
        else:
            with path.open("r", newline="", encoding="utf-8") as fh:
                data = (ln for ln in fh if not ln.lstrip().startswith("#"))
                cache[path] = list(csv.DictReader(data))
    return cache[path]


def row_value(row: dict[str, str], field: str) -> float | None:
    """Numeric value of `field` in a row, or None if the row has no value for it."""
    if field == "megapixels":
        try:
            return float(row["width"]) * float(row["height"]) / 1e6
        except (KeyError, ValueError):
            return None
    v = row.get(field, "")
    return float(v) if v not in ("", "NA") else None


def row_matches(row: dict[str, str], flt: dict[str, str], isa_override: str) -> bool:
    if row.get("phase") == "SKIP":
        return False
    for k, want in flt.items():
        if str(row.get(k, "")) != str(want):
            return False
    if isa_override and "isa" not in flt:
        if row.get("isa", "") != isa_override:
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate LaTeX gen@* macros from unified CSVs.")
    ap.add_argument("--map", default="repro/paper_numbers.toml", help="TOML mapping file")
    ap.add_argument("--csv-dir", default="results/csv", help="Directory containing unified CSVs")
    ap.add_argument("--out", default="results/generated/numbers.tex", help="Output TeX file")
    ap.add_argument("--isa", default="", help="Optional ISA tier filter (e.g. avx512, avx2, arm)")
    ap.add_argument("--omit-missing", action="store_true", help="Omit macros without data instead of emitting ??")
    ap.add_argument("--strict", "--check", dest="strict", action="store_true", help="Exit non-zero if any active key is missing")
    args = ap.parse_args()

    map_path = Path(args.map)
    csv_dir = Path(args.csv_dir)
    out_path = Path(args.out)

    cfg = load_toml(map_path)
    entries: dict = cfg.get("entries", {})
    todos = scan_todo_keys(map_path)

    csv_cache: dict[Path, list[dict[str, str]]] = {}
    lines: list[str] = [
        "% Generated by repro/make_paper_numbers.py from repro/paper_numbers.toml.",
        "% Do not edit by hand.",
        "",
    ]

    ok_keys: list[str] = []
    missing_keys: list[tuple[str, str]] = []
    errors: list[str] = []

    computed: dict[str, float] = {}
    deferred = [k for k in sorted(entries) if "derive" in entries[k]]
    for key in [k for k in sorted(entries) if "derive" not in entries[k]]:
        spec = entries[key]
        csv_name = spec["csv"]
        flt = spec.get("filter", {})
        field = spec["field"]
        stat = spec.get("stat", "median")
        unit = spec.get("unit", "")
        fmt = spec.get("fmt", ".2f")

        csv_path = csv_dir / csv_name
        rows = read_csv_cached(csv_cache, csv_path)

        if stat in ("count", "count_unique", "join_unique"):
            matched_rows = [r for r in rows if row_matches(r, flt, args.isa)]
            raw_vals = [str(r.get(field, "")).strip() for r in matched_rows if str(r.get(field, "")).strip() not in ("", "NA")]
            if not raw_vals:
                reason = f"no matching rows in {csv_name}" if csv_path.is_file() else f"{csv_name} not found"
                missing_keys.append((key, reason))
                if not args.omit_missing:
                    lines.append(f"\\expandafter\\def\\csname gen@{key}\\endcsname{{\\textbf{{??}}}}% missing: {reason}")
                continue
            if stat == "join_unique":
                uniq_ordered = list(dict.fromkeys(raw_vals))
                sep = spec.get("sep", ", ")
                rendered = sep.join(uniq_ordered)
                lines.append(f"\\expandafter\\def\\csname gen@{key}\\endcsname{{{rendered}}}")
                ok_keys.append(key)
                continue
            count_val = float(len(raw_vals) if stat == "count" else len(dict.fromkeys(raw_vals)))
            rendered = format_number(count_val, fmt if fmt != ".2f" else "d")
            lines.append(f"\\expandafter\\def\\csname gen@{key}\\endcsname{{{rendered}}}")
            ok_keys.append(key)
            computed[key] = count_val
            continue

        if (field, unit) not in UNIT_DIVISORS:
            errors.append(f"key '{key}': unsupported (field={field}, unit={unit})")
            continue

        matched = [r for r in rows if row_matches(r, flt, args.isa) and row_value(r, field) is not None]

        if not matched:
            reason = f"no matching rows in {csv_name}" if csv_path.is_file() else f"{csv_name} not found"
            missing_keys.append((key, reason))
            if not args.omit_missing:
                lines.append(f"\\expandafter\\def\\csname gen@{key}\\endcsname{{\\textbf{{??}}}}% missing: {reason}")
            continue

        try:
            vals = [row_value(r, field) for r in matched]
            agg = compute_stat(vals, stat, key)
            scaled = agg / UNIT_DIVISORS[(field, unit)]
            rendered = format_number(scaled, fmt)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        lines.append(f"\\expandafter\\def\\csname gen@{key}\\endcsname{{{rendered}}}")
        ok_keys.append(key)
        computed[key] = scaled

    # Derived entries over keys computed above (unrounded values):
    #   derive = { op = "ratio", num = K1, den = K2, scale = 1.0 }  -> scale * K1 / K2
    #   derive = { op = "saving_pct", num = K1, den = K2 }          -> 100 * (1 - K1 / K2)
    #   derive = { op = "sum", a = K1, b = K2, c = K3 }             -> K1 + K2 (+ K3)
    #   derive = { op = "diff", a = K1, b = K2 }                    -> K1 - K2
    #   derive = { op = "scale", a = K1, factor = 0.5 }             -> factor * K1
    #   derive = { op = "linear_extrap", x1 = KX1, y1 = KY1, x2 = KX2, y2 = KY2, x = 12.0 }
    #       -> two-point affine extrapolation y1 + (y2 - y1) * (x - x1) / (x2 - x1)
    #          (x1, x2, y1, y2 are keys computed from CSV rows; x is the target abscissa)
    # A derived entry may use other derived entries; evaluation repeats until no entry changes.
    def derived_value(d: dict):
        op = d.get("op")
        refs = [d[k] for k in ("num", "den", "a", "b", "c", "x1", "y1", "x2", "y2") if k in d]
        if any(r not in computed for r in refs):
            return None
        if op == "ratio":
            return float(d.get("scale", 1.0)) * computed[d["num"]] / computed[d["den"]]
        if op == "saving_pct":
            return 100.0 * (1.0 - computed[d["num"]] / computed[d["den"]])
        if op == "sum":
            return sum(computed[d[k]] for k in ("a", "b", "c") if k in d)
        if op == "diff":
            return computed[d["a"]] - computed[d["b"]]
        if op == "scale":
            return float(d["factor"]) * computed[d["a"]]
        if op == "linear_extrap":
            x1, y1, x2, y2 = (computed[d[k]] for k in ("x1", "y1", "x2", "y2"))
            return y1 + (y2 - y1) * (float(d["x"]) - x1) / (x2 - x1)
        raise ValueError(f"unsupported derive op {op!r}")

    pending = list(deferred)
    while pending:
        progressed = False
        for key in list(pending):
            spec = entries[key]
            d = spec["derive"]
            if d.get("op") == "pair":
                a_key, b_key = d["a"], d["b"]
                if a_key not in computed or b_key not in computed:
                    continue
                fmt = spec.get("fmt", ".1f")
                sep = d.get("sep", " / ")
                wrap = d.get("wrap", "")
                rendered = f"{wrap}{format_number(computed[a_key], fmt)}{sep}{format_number(computed[b_key], fmt)}{wrap}"
                lines.append(f"\\expandafter\\def\\csname gen@{key}\\endcsname{{{rendered}}}")
                ok_keys.append(key)
                pending.remove(key)
                progressed = True
                continue
            value = derived_value(d)
            if value is None:
                continue
            computed[key] = value
            lines.append(f"\\expandafter\\def\\csname gen@{key}\\endcsname{{{format_number(value, spec.get('fmt', '.1f'))}}}")
            ok_keys.append(key)
            pending.remove(key)
            progressed = True
        if not progressed:
            break
    for key in pending:
        missing_keys.append((key, "derived from keys without data"))
        if not args.omit_missing:
            lines.append(f"\\expandafter\\def\\csname gen@{key}\\endcsname{{\\textbf{{??}}}}% missing: derived input")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"wrote {len(ok_keys)}/{len(entries)} active keys to {args.out} "
        f"({len(missing_keys)} missing data, {len(todos)} TODO in mapping)"
    )

    if missing_keys:
        print("MISSING active keys (no matching CSV rows):", file=sys.stderr)
        for key, reason in missing_keys:
            print(f"  - {key}: {reason}", file=sys.stderr)

    if todos:
        print(f"TODO keys in {args.map} (not yet wired to CSV):", file=sys.stderr)
        for key, note in todos:
            suffix = f" ({note})" if note else ""
            print(f"  - {key}{suffix}", file=sys.stderr)

    if args.strict and missing_keys:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
