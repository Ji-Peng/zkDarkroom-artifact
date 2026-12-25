#!/usr/bin/env python3
"""Compare fresh benchmark CSVs against results/reference/ using documented tolerances.

Reads unified 18-column CSVs (and optional camera-baselines-arm.csv) from --csv-dir
and --ref-dir, compares every row group present in both directories, prints a
PASS/FAIL table, and exits non-zero if any check fails (or if no groups overlap).

Tolerances are loaded from results/expected/tolerances.toml:
  - time: +-15% default (camera N1 +-15%, Wasm +-20%)
  - peak RSS: +-10%
  - proof_bytes, comm_bytes, digest: exact

Usage:
  python3 -I repro/check_expected.py [--csv-dir results/csv] \
      [--ref-dir results/reference] [--tolerances results/expected/tolerances.toml] \
      [--ref-file NAME] [--verbose] [--allow-empty] [--exact-only]

With --exact-only, rows are matched on system, hop, statement, size, frame geometry and phase
only (variant, ISA tier, core and thread counts are ignored), and only the byte-exact columns
(proof_bytes, comm_bytes, digest) are compared. Times and peak RSS are not checked. This is the
mode for runs on other hardware or at reduced size, where only the size-like invariants carry
over. Allocator high-water rows (statements ending in -heap) are not invariants and are skipped.

Python 3.10+ standard library only.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

try:
    import tomllib  # type: ignore[attr-defined]
except ModuleNotFoundError:
    tomllib = None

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

CAMERA_BASE_KEY = ("system", "phase", "size")

PARAMS_KEY = ("category", "msis_class", "size_mp", "hop", "instance", "metric")
PARAMS_EXACT_COLS = ("rank", "width", "value")


# ---------------------------------------------------------------------------
# Pure-stdlib TOML parser fallback for Python 3.10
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


def _parse_value(raw: str):
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        return bytes(raw[1:-1], "utf-8").decode("unicode_escape")
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        return [_parse_value(x) for x in _split_top_level(inner, ",")] if inner else []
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
    raw = path.read_text(encoding="utf-8")
    if tomllib is not None:
        return tomllib.loads(raw)
    root: dict = {}
    cur = root
    for lineno, orig in enumerate(raw.splitlines(), 1):
        line = _strip_comment(orig).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = root
            for seg in line[1:-1].strip().split("."):
                seg = seg.strip().strip('"')
                cur = cur.setdefault(seg, {})
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{lineno}: expected key = value")
        k, _, v = line.partition("=")
        cur[k.strip().strip('"')] = _parse_value(v)
    return root


# ---------------------------------------------------------------------------
# CSV loading and aggregation (matches collect_results.py semantics)
# ---------------------------------------------------------------------------


def is_present(val: str | None) -> bool:
    return val is not None and val.strip() not in ("", "NA", "na", "N/A")


def median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def load_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        lines = [ln for ln in fh if not ln.lstrip().startswith("#")]
    if not lines:
        return [], []
    reader = csv.DictReader(lines)
    return list(reader.fieldnames or []), list(reader)


def aggregate_unified_file(path: Path) -> dict[tuple[str, ...], dict]:
    fields, rows = load_csv_rows(path)
    if not {"system", "variant", "hop", "statement", "phase"}.issubset(fields):
        return {}
    buckets: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        if row.get("phase") == "SKIP":
            continue
        key = tuple(row.get(k, "") for k in GROUP_KEY)
        buckets.setdefault(key, []).append(row)

    out: dict[tuple[str, ...], dict] = {}
    for key, group_rows in buckets.items():
        secs: list[float] = []
        rss: list[int] = []
        exact_vals: dict[str, list[str]] = {"proof_bytes": [], "comm_bytes": [], "digest": []}
        for r in group_rows:
            if is_present(r.get("seconds")):
                secs.append(float(r["seconds"]))
            if is_present(r.get("peak_rss_kib")):
                rss.append(int(round(float(r["peak_rss_kib"]))))
            for col in exact_vals:
                if is_present(r.get(col)):
                    exact_vals[col].append(r[col].strip())

        exact_agg: dict[str, tuple[str | None, list[str]]] = {}
        for col, vals in exact_vals.items():
            uniq = sorted(set(vals))
            if not uniq:
                exact_agg[col] = (None, [])
            elif len(uniq) == 1:
                exact_agg[col] = (uniq[0], [])
            else:
                exact_agg[col] = (uniq[0], uniq)

        proof_nums = [float(v) for v in exact_vals["proof_bytes"] if re.fullmatch(r"\d+(?:\.\d+)?", v)]
        comm_nums = [float(v) for v in exact_vals["comm_bytes"] if re.fullmatch(r"\d+(?:\.\d+)?", v)]

        out[key] = {
            "file": path.name,
            "reps": len(group_rows),
            "seconds": median(secs) if secs else None,
            "peak_rss_kib": max(rss) if rss else None,
            "proof_bytes": exact_agg["proof_bytes"][0],
            "proof_bytes_median": median(proof_nums) if proof_nums else None,
            "proof_bytes_conflict": exact_agg["proof_bytes"][1],
            "comm_bytes": exact_agg["comm_bytes"][0],
            "comm_bytes_median": median(comm_nums) if comm_nums else None,
            "comm_bytes_conflict": exact_agg["comm_bytes"][1],
            "digest": exact_agg["digest"][0],
            "digest_conflict": exact_agg["digest"][1],
        }
    return out


def load_camera_baselines_file(path: Path) -> dict[tuple[str, ...], dict]:
    fields, rows = load_csv_rows(path)
    if not {"system", "phase", "size", "n1_seconds", "n1_rss_kb"}.issubset(fields):
        return {}
    out: dict[tuple[str, ...], dict] = {}
    for r in rows:
        key = tuple(r.get(k, "") for k in CAMERA_BASE_KEY)
        sec = float(r["n1_seconds"]) if is_present(r.get("n1_seconds")) else None
        rss = int(round(float(r["n1_rss_kb"]))) if is_present(r.get("n1_rss_kb")) else None
        out[key] = {
            "file": path.name,
            "seconds": sec,
            "peak_rss_kib": rss,
        }
    return out


def load_params_file(path: Path) -> dict[tuple[str, ...], dict]:
    """Load long-format security-parameter CSV (params.csv); all fields are exact invariants."""
    fields, rows = load_csv_rows(path)
    if not (set(PARAMS_KEY) | set(PARAMS_EXACT_COLS)).issubset(fields):
        return {}
    buckets: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for r in rows:
        key = tuple(r.get(k, "").strip() for k in PARAMS_KEY)
        buckets.setdefault(key, []).append(r)
    out: dict[tuple[str, ...], dict] = {}
    for key, group_rows in buckets.items():
        entry: dict = {"file": path.name}
        for col in PARAMS_EXACT_COLS:
            vals = sorted({r.get(col, "").strip() for r in group_rows})
            entry[col] = vals[0] if vals else ""
            entry[f"{col}_conflict"] = vals if len(vals) > 1 else []
        out[key] = entry
    return out


def compare_params_group(label: str, obs: dict, ref: dict) -> tuple[bool, list[dict]]:
    """Compare one params.csv key as an exact invariant (zero tolerance)."""
    checks: list[dict] = []
    all_ok = True
    for col in PARAMS_EXACT_COLS:
        conflict = obs.get(f"{col}_conflict") or []
        if conflict:
            all_ok = False
            checks.append(
                {
                    "group": label,
                    "metric": col,
                    "ref": str(ref.get(col, "")),
                    "obs": f"conflict:{conflict}",
                    "delta": "mismatch",
                    "tol": "exact",
                    "ok": False,
                }
            )
            continue
        ov = obs.get(col, "")
        rv = ref.get(col, "")
        if ov == "" and rv == "":
            continue
        ok = ov == rv
        all_ok = all_ok and ok
        checks.append(
            {
                "group": label,
                "metric": col,
                "ref": rv,
                "obs": ov,
                "delta": "exact" if ok else "DIFF",
                "tol": "exact",
                "ok": ok,
            }
        )
    return all_ok, checks


# ---------------------------------------------------------------------------
# Comparison engine
# ---------------------------------------------------------------------------


def select_time_tolerance(key: tuple[str, ...], tol: dict) -> float:
    base = dict(zip(GROUP_KEY, key))
    time_cfg = tol.get("time", {})
    match_cfg = tol.get("matching", {})
    wasm_isas = set(match_cfg.get("wasm_isas", ["wasm-simd128", "wasm-scalar", "wasm"]))
    cam_hops = set(match_cfg.get("camera_hops", ["hop0"]))
    cam_isas = set(match_cfg.get("camera_isas", ["a35", "neoverse-n1"]))

    isa = base["isa"]
    hop = base["hop"]
    if isa in wasm_isas or "wasm" in isa:
        return float(time_cfg.get("wasm_rel", 0.20))
    if hop in cam_hops or isa in cam_isas:
        if isa == "a35":
            return float(time_cfg.get("camera_a35_rel", time_cfg.get("camera_n1_rel", 0.15)))
        return float(time_cfg.get("camera_n1_rel", 0.15))
    return float(time_cfg.get("default_rel", 0.15))


def rel_diff(actual: float, ref: float) -> float:
    if ref == 0.0:
        return 0.0 if actual == 0.0 else float("inf")
    return (actual - ref) / abs(ref)


def fmt_pct(delta: float) -> str:
    if delta == float("inf"):
        return "+inf%"
    return f"{delta * 100:+.1f}%"


def format_group_label(key: tuple[str, ...]) -> str:
    d = dict(zip(GROUP_KEY, key))
    return (
        f"{d['system']}/{d['variant']}/{d['hop']}/{d['statement']}"
        f"/{d['size_mp']}mp/{d['isa']}/{d['cores']}c{d['threads']}t/{d['phase']}"
    )


def compare_group(
    label: str,
    system: str,
    obs: dict,
    ref: dict,
    time_tol: float,
    rss_tol: float,
    exact_cfg: dict,
) -> tuple[bool, list[dict]]:
    checks: list[dict] = []
    all_ok = True

    # Time check
    if obs.get("seconds") is not None and ref.get("seconds") is not None:
        rd = rel_diff(obs["seconds"], ref["seconds"])
        ok = abs(rd) <= time_tol
        all_ok = all_ok and ok
        checks.append(
            {
                "group": label,
                "metric": "time",
                "ref": f"{ref['seconds']:.4f}s",
                "obs": f"{obs['seconds']:.4f}s",
                "delta": fmt_pct(rd),
                "tol": f"+-{time_tol * 100:.0f}%",
                "ok": ok,
            }
        )

    # RSS check
    if obs.get("peak_rss_kib") is not None and ref.get("peak_rss_kib") is not None:
        rd = rel_diff(float(obs["peak_rss_kib"]), float(ref["peak_rss_kib"]))
        ok = abs(rd) <= rss_tol
        all_ok = all_ok and ok
        checks.append(
            {
                "group": label,
                "metric": "rss",
                "ref": f"{ref['peak_rss_kib']} KiB",
                "obs": f"{obs['peak_rss_kib']} KiB",
                "delta": fmt_pct(rd),
                "tol": f"+-{rss_tol * 100:.0f}%",
                "ok": ok,
            }
        )

    wide_systems = set(exact_cfg.get("variable_proof_wide_systems", []))
    var_proof_systems = set(exact_cfg.get("variable_proof_systems", [])) | wide_systems
    var_comm_systems = set(exact_cfg.get("variable_comm_systems", []))
    var_digest_systems = set(exact_cfg.get("variable_digest_systems", []))
    var_proof_rel = float(
        exact_cfg.get("variable_proof_wide_rel", 0.05)
        if system in wide_systems
        else exact_cfg.get("variable_proof_rel", 0.01)
    )

    # Exact metrics (proof_bytes, comm_bytes, digest)
    for col in ("proof_bytes", "comm_bytes", "digest"):
        if not exact_cfg.get(col, True):
            continue
        if col == "digest" and system in var_digest_systems:
            continue
        if (col == "proof_bytes" and system in var_proof_systems) or (
            col == "comm_bytes" and system in var_comm_systems
        ):
            om = obs.get(f"{col}_median")
            rm = ref.get(f"{col}_median")
            if om is not None and rm is not None:
                rd = rel_diff(om, rm)
                ok = abs(rd) <= var_proof_rel
                all_ok = all_ok and ok
                checks.append(
                    {
                        "group": label,
                        "metric": col,
                        "ref": f"{rm:.0f}",
                        "obs": f"{om:.0f}",
                        "delta": fmt_pct(rd),
                        "tol": f"+-{var_proof_rel * 100:.0f}%",
                        "ok": ok,
                    }
                )
            continue
        conflict = obs.get(f"{col}_conflict") or []
        if conflict:
            all_ok = False
            checks.append(
                {
                    "group": label,
                    "metric": col,
                    "ref": str(ref.get(col) or "-"),
                    "obs": f"conflict:{conflict}",
                    "delta": "mismatch",
                    "tol": "exact",
                    "ok": False,
                }
            )
            continue
        ov = obs.get(col)
        rv = ref.get(col)
        if ov is not None and rv is not None:
            ok = ov == rv
            all_ok = all_ok and ok
            checks.append(
                {
                    "group": label,
                    "metric": col,
                    "ref": rv,
                    "obs": ov,
                    "delta": "exact" if ok else "DIFF",
                    "tol": "exact",
                    "ok": ok,
                }
            )

    return all_ok, checks


EXACT_ONLY_KEY = ("system", "hop", "statement", "size_mp", "width", "height", "phase")
EXACT_ONLY_COLS = ("proof_bytes", "comm_bytes", "digest")


def exact_only_check(csv_dir: Path, ref_files: list[Path], exact_cfg: dict, verbose: bool) -> tuple[int, int, list[str]]:
    """Compare byte-exact columns of fresh rows against any reference row with the same key.

    Returns (compared, failed, report lines). A fresh value passes when it equals one of the
    values the reference files record for the same key. Also compares params.csv rows as exact
    invariants when present in both directories.
    """
    ref: dict[tuple[str, ...], dict[str, set[str]]] = {}
    ref_params: dict[tuple[str, ...], dict] = {}
    for p in ref_files:
        params = load_params_file(p)
        if params:
            ref_params.update(params)
            continue
        fields, rows = load_csv_rows(p)
        if not set(EXACT_ONLY_KEY).issubset(fields):
            continue
        for r in rows:
            if r["statement"].endswith("-heap"):
                continue
            slot = ref.setdefault(tuple(r[k] for k in EXACT_ONLY_KEY), {})
            for col in EXACT_ONLY_COLS:
                if is_present(r.get(col)):
                    slot.setdefault(col, set()).add(r[col].strip())
    compared = failed = 0
    lines: list[str] = []
    seen: set[tuple] = set()
    var_proof_systems = set(exact_cfg.get("variable_proof_systems", [])) | set(
        exact_cfg.get("variable_proof_wide_systems", [])
    )
    var_comm_systems = set(exact_cfg.get("variable_comm_systems", []))
    var_digest_systems = set(exact_cfg.get("variable_digest_systems", []))

    for p in sorted(csv_dir.glob("*.csv")):
        if p.name == "summary.csv":
            continue
        params = load_params_file(p)
        if params and ref_params:
            for key in sorted(set(params.keys()) | set(ref_params.keys())):
                label = "/".join(x for x in key if x)
                if key not in params or key not in ref_params:
                    compared += 1
                    failed += 1
                    lines.append(
                        f"FAIL {'row':<11} obs={'present' if key in params else 'MISSING':>10} "
                        f"ref={'present' if key in ref_params else 'MISSING':>10}  params/{label}"
                    )
                    continue
                _ok, checks = compare_params_group(f"params/{label}", params[key], ref_params[key])
                for c in checks:
                    compared += 1
                    failed += 0 if c["ok"] else 1
                    if verbose or not c["ok"]:
                        lines.append(
                            f"{'PASS' if c['ok'] else 'FAIL'} {c['metric']:<11} obs={c['obs']:>10} "
                            f"ref={c['ref']:>10}  {c['group']}"
                        )
            continue
        fields, rows = load_csv_rows(p)
        if not set(EXACT_ONLY_KEY).issubset(fields):
            continue
        for r in rows:
            if r["statement"].endswith("-heap"):
                continue
            sys_name = r["system"]
            key = tuple(r[k] for k in EXACT_ONLY_KEY)
            for col in EXACT_ONLY_COLS:
                if not exact_cfg.get(col, True) or not is_present(r.get(col)):
                    continue
                if col == "proof_bytes" and sys_name in var_proof_systems:
                    continue
                if col == "comm_bytes" and sys_name in var_comm_systems:
                    continue
                if col == "digest" and sys_name in var_digest_systems:
                    continue
                if key not in ref or col not in ref[key]:
                    continue
                if (key, col, r[col].strip()) in seen:
                    continue
                seen.add((key, col, r[col].strip()))
                ok = r[col].strip() in ref[key][col]
                compared += 1
                failed += 0 if ok else 1
                if verbose or not ok:
                    want = "|".join(sorted(ref[key][col]))
                    lines.append(
                        f"{'PASS' if ok else 'FAIL'} {col:<11} obs={r[col].strip():>10} ref={want:>10}  "
                        f"{r['hop']}/{r['statement']}/{r['size_mp']}mp/{r['phase']}"
                    )
    return compared, failed, lines


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate fresh CSV results against reference CSVs.")
    ap.add_argument("--csv-dir", default="results/csv", help="Directory containing fresh CSV outputs")
    ap.add_argument("--ref-dir", default="results/reference", help="Directory containing reference CSVs")
    ap.add_argument(
        "--tolerances",
        default="results/expected/tolerances.toml",
        help="Path to tolerances TOML file",
    )
    ap.add_argument(
        "--ref-file",
        default="",
        help="Restrict reference lookup to one filename (e.g. hops-zen3-avx2.csv)",
    )
    ap.add_argument("--verbose", action="store_true", help="Print every individual metric row")
    ap.add_argument(
        "--exact-only",
        action="store_true",
        help="Compare only proof_bytes, comm_bytes and digest, ignoring variant, ISA, cores and threads",
    )
    ap.add_argument(
        "--allow-empty",
        action="store_true",
        help="Exit 0 even when no rows overlap between --csv-dir and --ref-dir",
    )
    args = ap.parse_args()

    csv_dir = Path(args.csv_dir)
    ref_dir = Path(args.ref_dir)
    tol_path = Path(args.tolerances)

    if not tol_path.is_file():
        print(f"ERROR: tolerances file not found: {tol_path}", file=sys.stderr)
        return 2
    if not csv_dir.is_dir():
        print(f"ERROR: CSV directory not found: {csv_dir}", file=sys.stderr)
        return 2
    if not ref_dir.is_dir():
        print(f"ERROR: reference directory not found: {ref_dir}", file=sys.stderr)
        return 2

    tol = load_toml(tol_path)
    rss_tol = float(tol.get("rss", {}).get("default_rel", 0.10))
    cam_n1_tol = float(tol.get("time", {}).get("camera_n1_rel", 0.15))
    exact_cfg = tol.get("exact", {"proof_bytes": True, "comm_bytes": True, "digest": True})

    if args.exact_only:
        exact_files = sorted(
            p for p in ref_dir.glob("*.csv")
            if p.name != "summary.csv" and (not args.ref_file or p.name == args.ref_file)
        )
        compared, failed, lines = exact_only_check(csv_dir, exact_files, exact_cfg, args.verbose)
        print(f"=== zkDarkroom Exact-Invariant Check ({csv_dir} vs {ref_dir}) ===")
        for ln in lines:
            print(ln)
        if compared == 0:
            print("No byte-exact values overlap between CSV directory and reference directory.")
            if args.allow_empty:
                print("OVERALL: PASS (0 values compared, --allow-empty)")
                return 0
            print("OVERALL: FAIL (0 values compared)")
            return 1
        if failed:
            print(f"OVERALL: FAIL ({failed}/{compared} exact values differ)")
            return 1
        print(f"OVERALL: PASS ({compared}/{compared} exact values equal the reference)")
        return 0

    # Load reference CSVs (skipping summary.csv).
    ref_files = sorted(
        p for p in ref_dir.glob("*.csv")
        if p.name != "summary.csv" and (not args.ref_file or p.name == args.ref_file)
    )
    ref_by_file: dict[str, dict[tuple[str, ...], dict]] = {}
    ref_index: dict[tuple[str, ...], list[tuple[str, dict]]] = {}
    ref_cam_base: dict[tuple[str, ...], dict] = {}
    ref_params: dict[tuple[str, ...], dict] = {}

    for p in ref_files:
        unified = aggregate_unified_file(p)
        if unified:
            ref_by_file[p.name] = unified
            for k, agg in unified.items():
                ref_index.setdefault(k, []).append((p.name, agg))
        else:
            params = load_params_file(p)
            if params:
                ref_params.update(params)
                continue
            cam_b = load_camera_baselines_file(p)
            if cam_b:
                ref_cam_base.update(cam_b)

    # Load fresh CSVs (skipping summary.csv).
    fresh_files = sorted(p for p in csv_dir.glob("*.csv") if p.name != "summary.csv")

    group_results: list[tuple[str, str, bool, list[dict]]] = []
    metric_totals: dict[str, list[int]] = {}  # metric -> [pass, fail]

    for p in fresh_files:
        unified = aggregate_unified_file(p)
        if unified:
            for key in sorted(unified.keys()):
                obs = unified[key]
                ref_match = None
                ref_name = ""

                if p.name in ref_by_file and key in ref_by_file[p.name]:
                    ref_name = p.name
                    ref_match = ref_by_file[p.name][key]
                elif key in ref_index:
                    candidates = ref_index[key]
                    if len(candidates) == 1:
                        ref_name, ref_match = candidates[0]
                    else:
                        # Multiple reference files share the same key (e.g. two AVX2 hosts);
                        # choose the closest timing profile when no --ref-file filter is set.
                        def _dist(cand):
                            _, r = cand
                            if obs["seconds"] is not None and r["seconds"] is not None:
                                return abs(rel_diff(obs["seconds"], r["seconds"]))
                            return 0.0

                        ref_name, ref_match = min(candidates, key=_dist)

                if ref_match is None:
                    continue

                label = format_group_label(key)
                t_tol = select_time_tolerance(key, tol)
                ok, checks = compare_group(label, key[0], obs, ref_match, t_tol, rss_tol, exact_cfg)
                if not checks:
                    continue
                for c in checks:
                    slot = metric_totals.setdefault(c["metric"], [0, 0])
                    slot[0 if c["ok"] else 1] += 1
                group_results.append((ref_name, label, ok, checks))
            continue

        params = load_params_file(p)
        if params and ref_params:
            for key in sorted(set(params.keys()) | set(ref_params.keys())):
                label = "params/" + "/".join(x for x in key if x)
                if key not in params or key not in ref_params:
                    c = {
                        "group": label,
                        "metric": "value",
                        "ref": "present" if key in ref_params else "MISSING",
                        "obs": "present" if key in params else "MISSING",
                        "delta": "DIFF",
                        "tol": "exact",
                        "ok": False,
                    }
                    slot = metric_totals.setdefault("value", [0, 0])
                    slot[1] += 1
                    group_results.append((p.name, label, False, [c]))
                    continue
                ok, checks = compare_params_group(label, params[key], ref_params[key])
                if not checks:
                    continue
                for c in checks:
                    slot = metric_totals.setdefault(c["metric"], [0, 0])
                    slot[0 if c["ok"] else 1] += 1
                group_results.append((p.name, label, ok, checks))
            continue

        cam_b = load_camera_baselines_file(p)
        if cam_b and ref_cam_base:
            for key in sorted(cam_b.keys()):
                if key not in ref_cam_base:
                    continue
                label = f"camera-baseline/{key[0]}/{key[1]}/{key[2]}"
                ok, checks = compare_group(
                    label, key[0], cam_b[key], ref_cam_base[key], cam_n1_tol, rss_tol, {}
                )
                if not checks:
                    continue
                for c in checks:
                    slot = metric_totals.setdefault(c["metric"], [0, 0])
                    slot[0 if c["ok"] else 1] += 1
                group_results.append((p.name, label, ok, checks))

    total_groups = len(group_results)
    failed_groups = [g for g in group_results if not g[2]]

    print(f"=== zkDarkroom Expected-Result Check ({csv_dir} vs {ref_dir}) ===")
    if total_groups == 0:
        print("No overlapping row groups found between CSV directory and reference directory.")
        if args.allow_empty:
            print("OVERALL: PASS (0 groups checked, --allow-empty)")
            return 0
        print("OVERALL: FAIL (0 overlapping groups)")
        return 1

    # Per-file summary table
    per_file: dict[str, list[int]] = {}
    for ref_name, _label, ok, checks in group_results:
        entry = per_file.setdefault(ref_name, [0, 0, 0, 0])  # g_pass, g_fail, m_pass, m_fail
        entry[0 if ok else 1] += 1
        for c in checks:
            entry[2 if c["ok"] else 3] += 1

    print(f"{'REFERENCE FILE':<28} {'GROUPS':>10} {'METRICS':>12} {'STATUS':>8}")
    print(f"{'-' * 28} {'-' * 10} {'-' * 12} {'-' * 8}")
    for fname in sorted(per_file):
        gp, gf, mp, mf = per_file[fname]
        st = "PASS" if gf == 0 else "FAIL"
        print(f"{fname:<28} {gp:>4}/{gp + gf:<5} {mp:>5}/{mp + mf:<6} {st:>8}")

    if args.verbose or failed_groups:
        print("")
        hdr = "DETAILED METRIC CHECKS" if args.verbose else "FAILING CHECKS"
        print(f"--- {hdr} ---")
        print(f"{'STATUS':<6} {'METRIC':<12} {'REF':>14} {'OBS':>14} {'DELTA':>10} {'TOL':>8}  GROUP")
        print(f"{'-' * 6} {'-' * 12} {'-' * 14} {'-' * 14} {'-' * 10} {'-' * 8}  {'-' * 40}")
        for _ref_name, _label, ok, checks in group_results:
            if not args.verbose and ok:
                continue
            for c in checks:
                if not args.verbose and c["ok"]:
                    continue
                st = "PASS" if c["ok"] else "FAIL"
                print(
                    f"{st:<6} {c['metric']:<12} {c['ref']:>14} {c['obs']:>14} "
                    f"{c['delta']:>10} {c['tol']:>8}  {c['group']}"
                )

    print("")
    print("Metric summary:")
    total_m_pass = 0
    total_m_fail = 0
    for m in sorted(metric_totals):
        mp, mf = metric_totals[m]
        total_m_pass += mp
        total_m_fail += mf
        st = "PASS" if mf == 0 else "FAIL"
        print(f"  {m:<12}: {mp} pass, {mf} fail [{st}]")

    if failed_groups:
        print(
            f"OVERALL: FAIL ({len(failed_groups)}/{total_groups} groups failed, "
            f"{total_m_fail}/{total_m_pass + total_m_fail} metric checks failed)"
        )
        return 1

    print(
        f"OVERALL: PASS ({total_groups}/{total_groups} groups passed, "
        f"{total_m_pass}/{total_m_pass} metric checks passed)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
