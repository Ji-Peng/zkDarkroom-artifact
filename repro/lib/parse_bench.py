#!/usr/bin/env python3
"""Parse zkDarkroom benchmark logs and append rows in the unified CSV schema.

Unified schema (18 columns):
  system,variant,hop,statement,size_mp,width,height,isa,cores,threads,phase,rep,
  seconds,peak_rss_kib,proof_bytes,comm_bytes,digest,src_version

Subcommands:
  init   CSV
  skip   CSV --system ... --variant ... --hop ... --statement ... --reason ...
  camera LOG CSV --variant ... --isa ... --cores ... --src-version ... [--rep ...]
  develop LOG CSV --variant ... --isa ... --cores ... --src-version ...
  chain  LOG CSV [--proofsize-csv CSV] --variant ... --isa ... --cores ... --rep ... --src-version ...

Python 3 standard library only (`python3 -I`).
"""

import argparse
import csv
import re
import sys
from pathlib import Path

SCHEMA = [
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
    "rep",
    "seconds",
    "peak_rss_kib",
    "proof_bytes",
    "comm_bytes",
    "digest",
    "src_version",
]

KNOWN_SIZE_MP = {
    (4000, 3000): "12",
    (6000, 5000): "30",
    (2048, 1536): "3",
    (1280, 800): "1",
    (1024, 1024): "1",
    (512, 512): "0.25",
    (256, 256): "0.07",
}

DEVELOP_PROVE_PHASES = (
    ("witness_s", "develop-witness"),
    ("rem_commit_s", "develop-rem-commit"),
    ("alg_commit_s", "develop-alg-commit"),
    ("gkr_s", "develop-gkr"),
    ("sc2_s", "develop-sc2"),
    ("q_table_s", "develop-q-table"),
    ("sc1_s", "develop-sc1"),
    ("stage1_s", "develop-stage1"),
    ("root_s", "develop-root"),
    ("folds_s", "develop-folds"),
    ("terminal_s", "develop-terminal"),
    ("dct_commit_s", "develop-dct-commit"),
    ("dct_sumcheck_s", "develop-dct-sumcheck"),
)

DEVELOP_VERIFY_PHASES = (
    ("v_compile_s", "develop-v-compile"),
    ("v_gkr_s", "develop-v-gkr"),
    ("v_sc2_s", "develop-v-sc2"),
    ("v_sc1_s", "develop-v-sc1"),
    ("v_eval_q_s", "develop-v-eval-q"),
    ("v_root_s", "develop-v-root"),
    ("v_folds_s", "develop-v-folds"),
    ("v_dct_s", "develop-v-dct"),
)

CHAIN_SIZE_COMPONENTS = (
    "camera",
    "hop1",
    "hop1_develop",
    "hop1_dct",
    "hop1_commitments",
    "hop2",
    "u_2",
    "hop3_root",
    "hop3_folds_1_5",
    "tail_folds_6_7",
    "terminal",
    "total",
    "handoff_hop1",
    "handoff_hop2",
    "handoff",
)


def format_size_mp(w: int, h: int, override: str = "") -> str:
    if override:
        return override
    if (w, h) in KNOWN_SIZE_MP:
        return KNOWN_SIZE_MP[(w, h)]
    mp = (w * h) / 1_000_000.0
    if mp >= 1.0 and abs(mp - round(mp)) < 0.05:
        return str(int(round(mp)))
    return f"{mp:.2f}"


def parse_kv_tokens(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def mib_to_kib_str(mib_str: str) -> str:
    if not mib_str:
        return ""
    try:
        return str(int(round(float(mib_str) * 1024.0)))
    except ValueError:
        return ""


def parse_max_rss_kib(text: str) -> str:
    # GNU `/usr/bin/time -v` (Linux, KiB).
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
    if m:
        return m.group(1)
    # macOS `/usr/bin/time -l` (bytes): prefer peak memory footprint (matches
    # `ledger_phys_footprint_peak`), else maximum resident set size.
    m = re.search(r"^\s*(\d+)\s+peak memory footprint\s*$", text, re.M)
    if m:
        return str(int(round(int(m.group(1)) / 1024.0)))
    m = re.search(r"^\s*(\d+)\s+maximum resident set size\s*$", text, re.M)
    if m:
        return str(int(round(int(m.group(1)) / 1024.0)))
    # Fallback to in-binary high-water mark if `/usr/bin/time` was unavailable.
    m = re.search(r"\bvm_hwm_kib=(\d+)", text)
    if m:
        return m.group(1)
    m = re.search(r"# VmHWM at the end:\s*(\d+)\s*KiB", text)
    if m:
        return m.group(1)
    m = re.search(r"\bvm_hwm_mib=([0-9.]+)", text)
    if m:
        return str(int(round(float(m.group(1)) * 1024.0)))
    return ""


def ensure_header(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=SCHEMA, lineterminator="\n")
            writer.writeheader()


def append_rows(csv_path: Path, rows: list[dict[str, str]]) -> None:
    ensure_header(csv_path)
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCHEMA, lineterminator="\n")
        for row in rows:
            clean = {k: str(row.get(k, "")) for k in SCHEMA}
            writer.writerow(clean)


def base_row(args: argparse.Namespace) -> dict[str, str]:
    return {
        "system": args.system,
        "variant": args.variant,
        "isa": args.isa,
        "cores": str(args.cores),
        "threads": str(getattr(args, "threads", "")),
        "digest": "",
        "src_version": args.src_version,
    }


def cmd_init(args: argparse.Namespace) -> int:
    ensure_header(Path(args.csv))
    return 0


def cmd_skip(args: argparse.Namespace) -> int:
    row = {
        "system": args.system,
        "variant": args.variant,
        "hop": args.hop,
        "statement": args.statement,
        "size_mp": args.size_mp,
        "width": args.width,
        "height": args.height,
        "isa": args.isa,
        "cores": args.cores,
        "threads": args.threads,
        "phase": "SKIP",
        "rep": "",
        "seconds": "",
        "peak_rss_kib": "",
        "proof_bytes": "",
        "comm_bytes": "",
        "digest": f"reason:{args.reason}",
        "src_version": args.src_version,
    }
    append_rows(Path(args.csv), [row])
    return 0


def cmd_camera(args: argparse.Namespace) -> int:
    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    hdr = re.search(
        r"# bayer_camera_bench\s+mp=(\d+)\s+(\d+)x(\d+).*?threads=(\d+).*?col_block=(\d+).*?reps=(\d+).*?aes_ce=(\S+)",
        text,
    )
    if not hdr:
        sys.exit(f"parse_bench.py: missing bayer_camera_bench header in {args.log}")
    mp_str, w_str, h_str, threads_str, _col_block, _reps, aes_ce = hdr.groups()
    w, h = int(w_str), int(h_str)

    sizes = re.search(r"# u0 bytes=(\d+)\s+msg bytes=(\d+)\s+sig bytes=(\d+)", text)
    u0_bytes = int(sizes.group(1)) if sizes else 0
    cap_bytes = (int(sizes.group(2)) + int(sizes.group(3))) if sizes else 0

    heap_m = re.search(r"# heap high-water per capture \(frame excluded\):\s*(\d+)\s*bytes", text)
    heap_bytes = int(heap_m.group(1)) if heap_m else 0

    analytic_m = re.search(r"analytic signer memory:\s*(\d+)\s*bytes", text)
    analytic_bytes = int(analytic_m.group(1)) if analytic_m else 0

    rss_kib = parse_max_rss_kib(text)

    stages: dict[str, str] = {}
    in_table = False
    for line in text.splitlines():
        if line.startswith("stage,threads,median_s"):
            in_table = True
            continue
        if in_table:
            parts = line.split(",")
            if len(parts) >= 5 and re.match(r"^[a-z0-9_]+$", parts[0]):
                stages[parts[0]] = parts[2]
            elif line.strip() == "" or line.startswith("\t"):
                in_table = False

    if "total" not in stages:
        sys.exit(f"parse_bench.py: missing total stage row in {args.log}")

    variant = args.variant or ("noce" if aes_ce == "off" else "ce")
    size_mp = args.size_mp or mp_str
    rep_val = args.rep or "median"

    rows: list[dict[str, str]] = []
    common = base_row(args)
    common.update(
        {
            "variant": variant,
            "hop": "hop0",
            "size_mp": size_mp,
            "width": str(w),
            "height": str(h),
            "threads": threads_str,
            "phase": "camera",
            "rep": rep_val,
        }
    )

    row_total = dict(common)
    row_total.update(
        {
            "statement": "bayer-stream",
            "seconds": stages["total"],
            "peak_rss_kib": rss_kib,
            "proof_bytes": str(cap_bytes) if cap_bytes else "",
            "comm_bytes": str(u0_bytes) if u0_bytes else "",
        }
    )
    rows.append(row_total)

    if heap_bytes > 0:
        row_heap = dict(common)
        row_heap.update(
            {
                "statement": "bayer-stream-heap",
                "seconds": stages.get("commit", stages["total"]),
                "peak_rss_kib": str(int(round(heap_bytes / 1024.0))),
                "proof_bytes": str(heap_bytes),
                "comm_bytes": str(analytic_bytes) if analytic_bytes else "",
            }
        )
        rows.append(row_heap)

    if "mldsa_sign" in stages:
        row_sig = dict(common)
        row_sig.update(
            {
                "statement": "bayer-mldsa-sign",
                "seconds": stages["mldsa_sign"],
                "peak_rss_kib": "",
                "proof_bytes": str(int(sizes.group(3))) if sizes else "",
                "comm_bytes": "",
            }
        )
        rows.append(row_sig)

    append_rows(Path(args.csv), rows)
    return 0


def cmd_develop(args: argparse.Namespace) -> int:
    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    rss_kib = parse_max_rss_kib(text)

    w = h = threads = 0
    runs: dict[str, dict[str, str]] = {}

    for line in text.splitlines():
        kv = parse_kv_tokens(line)
        if not w and "w" in kv and "h" in kv and "threads" in kv and "m_v" in kv:
            w = int(kv["w"])
            h = int(kv["h"])
            threads = int(kv["threads"])
        elif line.startswith("run ") and "rep" in kv:
            rep = kv["rep"]
            bucket = runs.setdefault(rep, {})
            bucket.update(kv)

    if not w or not h:
        sys.exit(f"parse_bench.py: missing geometry line in {args.log}")
    if not runs:
        sys.exit(f"parse_bench.py: missing `run rep=...` lines in {args.log}")

    size_mp = format_size_mp(w, h, args.size_mp)
    common = base_row(args)
    common.update(
        {
            "hop": "hop1",
            "size_mp": size_mp,
            "width": str(w),
            "height": str(h),
            "threads": str(threads),
        }
    )

    rows: list[dict[str, str]] = []
    for rep in sorted(runs.keys(), key=lambda x: int(x)):
        d = runs[rep]
        pbytes = d.get("proof_bytes", "")
        if "prove_s" in d:
            r_prove = dict(common)
            r_prove.update(
                {
                    "statement": "develop",
                    "phase": "prove",
                    "rep": rep,
                    "seconds": d["prove_s"],
                    "peak_rss_kib": rss_kib,
                    "proof_bytes": pbytes,
                }
            )
            rows.append(r_prove)
        if "verify_s" in d:
            r_ver = dict(common)
            r_ver.update(
                {
                    "statement": "develop",
                    "phase": "verify",
                    "rep": rep,
                    "seconds": d["verify_s"],
                    "peak_rss_kib": rss_kib,
                    "proof_bytes": pbytes,
                }
            )
            rows.append(r_ver)
        for src_key, stmt in DEVELOP_PROVE_PHASES:
            if src_key in d:
                r_sub = dict(common)
                r_sub.update(
                    {
                        "statement": stmt,
                        "phase": "prove",
                        "rep": rep,
                        "seconds": d[src_key],
                        "peak_rss_kib": "",
                        "proof_bytes": "",
                    }
                )
                rows.append(r_sub)
        for src_key, stmt in DEVELOP_VERIFY_PHASES:
            if src_key in d:
                r_sub = dict(common)
                r_sub.update(
                    {
                        "statement": stmt,
                        "phase": "verify",
                        "rep": rep,
                        "seconds": d[src_key],
                        "peak_rss_kib": "",
                        "proof_bytes": "",
                    }
                )
                rows.append(r_sub)

    append_rows(Path(args.csv), rows)
    return 0


def cmd_chain(args: argparse.Namespace) -> int:
    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    rss_kib = parse_max_rss_kib(text)

    w = h = 0
    prove_s = ""
    prove_threads = ""
    verify_threads = "1"
    verify_kv: dict[str, str] = {}
    size_kv: dict[str, str] = {}
    prove_hops: dict[str, dict[str, str]] = {}
    prove_phases: list[dict[str, str]] = []
    subphases: list[tuple[str, str]] = []

    for line in text.splitlines():
        kv = parse_kv_tokens(line)
        if line.startswith("geometry ") and "bayer" in kv:
            bw, bh = kv["bayer"].split("x", 1)
            w, h = int(bw), int(bh)
        elif line.startswith("prove_chain_s="):
            prove_s = kv.get("prove_chain_s", "")
            prove_threads = kv.get("prove_threads", "")
        elif line.startswith("prove_hop ") and "name" in kv and "s" in kv:
            prove_hops[kv["name"]] = kv
        elif line.startswith("prove_phase ") and "name" in kv and "s" in kv:
            prove_phases.append(kv)
        elif line.startswith("chain-subphase "):
            parts = line.split()
            if len(parts) == 3 and parts[1].startswith("hop1-"):
                subphases.append((parts[1], parts[2]))
        elif line.startswith("verify_threads="):
            if "verify_median_s" in kv:
                verify_threads = kv.get("verify_threads", verify_threads)
        elif line.startswith("RESULT ") and "verify_s" in kv:
            # Default (no verifier key) RESULT line carries unprefixed `verify_s=`.
            verify_kv = kv
        elif line.startswith("size ") and "total" in kv:
            size_kv = kv

    if not w or not h:
        sys.exit(f"parse_bench.py: missing geometry line in {args.log}")
    if not prove_s:
        sys.exit(f"parse_bench.py: missing prove_chain_s in {args.log}")
    if not verify_kv:
        sys.exit(f"parse_bench.py: missing RESULT verify_s in {args.log}")

    size_mp = format_size_mp(w, h, args.size_mp)
    total_bytes = size_kv.get("total", "")
    pth = prove_threads or str(args.threads)
    common = base_row(args)
    common.update(
        {
            "hop": "e2e",
            "size_mp": size_mp,
            "width": str(w),
            "height": str(h),
            "rep": str(args.rep),
        }
    )

    # The benchmark resets the kernel's resident-set high-water mark at every phase, so the
    # process-level figure from `time -v` only covers the last phase. The prover's peak is the
    # largest per-phase peak.
    phase_peaks = [int(mib_to_kib_str(p.get("peak_mib", "")) or 0) for p in prove_phases]
    prove_peak = str(max(phase_peaks + [int(rss_kib or 0)]))

    rows: list[dict[str, str]] = []
    r_prove = dict(common)
    r_prove.update(
        {
            "statement": "chain-3hop",
            "threads": pth,
            "phase": "prove",
            "seconds": prove_s,
            "peak_rss_kib": prove_peak,
            "proof_bytes": total_bytes,
        }
    )
    rows.append(r_prove)

    # Per-hop prover timers and phase-reset peak RSS reported by chain_bench.
    for hop_name in ("camera", "hop1", "hop2", "hop3"):
        if hop_name not in prove_hops:
            continue
        hp = prove_hops[hop_name]
        r_hop = dict(common)
        r_hop.update(
            {
                "statement": f"chain-prove-{hop_name}",
                "threads": pth,
                "phase": "prove",
                "seconds": hp["s"],
                "peak_rss_kib": mib_to_kib_str(hp.get("peak_mib", "")),
                "proof_bytes": "",
            }
        )
        rows.append(r_hop)

    if "hop2" in prove_hops and "hop3" in prove_hops:
        h2, h3 = prove_hops["hop2"], prove_hops["hop3"]
        h23_s = f"{float(h2['s']) + float(h3['s']):.3f}"
        k2 = mib_to_kib_str(h2.get("peak_mib", ""))
        k3 = mib_to_kib_str(h3.get("peak_mib", ""))
        peak23 = str(max(int(k2), int(k3))) if (k2 and k3) else (k2 or k3)
        r_h23 = dict(common)
        r_h23.update(
            {
                "statement": "chain-prove-hop23",
                "threads": pth,
                "phase": "prove",
                "seconds": h23_s,
                "peak_rss_kib": peak23,
                "proof_bytes": "",
            }
        )
        rows.append(r_h23)

    for ph in prove_phases:
        stmt = "chain-phase-" + ph["name"].replace("_", "-")
        r_ph = dict(common)
        r_ph.update(
            {
                "statement": stmt,
                "threads": pth,
                "phase": "prove",
                "seconds": ph["s"],
                "peak_rss_kib": mib_to_kib_str(ph.get("peak_mib", "")),
                "proof_bytes": "",
            }
        )
        rows.append(r_ph)

    for name, seconds in subphases:
        r_sub = dict(common)
        r_sub.update({"statement": f"chain-subphase-{name}", "threads": pth,
                      "phase": "prove", "seconds": seconds, "peak_rss_kib": "", "proof_bytes": ""})
        rows.append(r_sub)

    r_ver = dict(common)
    r_ver.update(
        {
            "statement": "chain-3hop",
            "cores": "1" if verify_threads == "1" else str(args.cores),
            "threads": verify_threads,
            "phase": "verify",
            "seconds": verify_kv["verify_s"],
            "peak_rss_kib": rss_kib,
            "proof_bytes": total_bytes,
        }
    )
    rows.append(r_ver)

    for src_key, stmt in (
        ("upstream_s", "chain-3hop-upstream"),
        ("hop3_s", "chain-3hop-hop3"),
        ("v_chain_camera", "chain-3hop-camera"),
    ):
        if src_key in verify_kv:
            sub = dict(r_ver)
            sub.update({"statement": stmt, "seconds": verify_kv[src_key], "peak_rss_kib": "", "proof_bytes": ""})
            rows.append(sub)

    req_v_keys = (
        "v_hop1_total",
        "v_hop2_total",
        "v_hop3_total",
        "v_hop1_l0",
        "v_hop2_l0",
        "v_hop3_l0",
        "v_hop1_l0_jl_lifts",
        "v_hop2_l0_jl_lifts",
        "v_hop3_l0_jl_lifts",
        "v_hop1_tower_map",
        "v_hop2_tower_map",
        "v_hop3_tower_map",
    )
    if all(k in verify_kv for k in req_v_keys):
        vf = lambda k: float(verify_kv.get(k, "0"))
        fold_suffixes = ("l1", "l2", "l3", "l4", "l5", "l6", "merge", "terminal")
        h1_folds = sum(vf(f"v_hop1_{s}") for s in fold_suffixes if f"v_hop1_{s}" in verify_kv)
        h2_folds = sum(vf(f"v_hop2_{s}") for s in fold_suffixes if f"v_hop2_{s}" in verify_kv)
        h3_folds = sum(vf(f"v_hop3_{s}") for s in fold_suffixes if f"v_hop3_{s}" in verify_kv)
        tmap_l0 = vf("v_hop1_l0_jl_lifts") + vf("v_hop2_l0_jl_lifts") + vf("v_hop3_l0_jl_lifts")
        tmap_all = vf("v_hop1_tower_map") + vf("v_hop2_tower_map") + vf("v_hop3_tower_map")
        tmap_l1 = tmap_all - tmap_l0

        v_jpeg = vf("v_hop3_total") - vf("v_hop3_l0") - h3_folds
        v_l0_agg = vf("v_hop1_l0") + vf("v_hop2_l0") + vf("v_hop3_l0") - tmap_l0
        v_folds = h1_folds + h2_folds + h3_folds - tmap_l1
        v_gkr_tower = vf("verify_s") - v_jpeg - v_l0_agg - v_folds

        for stmt, sec_val in (
            ("chain-verify-jpeg", v_jpeg),
            ("chain-verify-l0-agg", v_l0_agg),
            ("chain-verify-folds", v_folds),
            ("chain-verify-gkr-tower", v_gkr_tower),
        ):
            sub = dict(r_ver)
            sub.update({"statement": stmt, "seconds": f"{sec_val:.5f}", "peak_rss_kib": "", "proof_bytes": ""})
            rows.append(sub)

    append_rows(Path(args.csv), rows)

    if args.proofsize_csv and size_kv:
        ps_rows: list[dict[str, str]] = []
        for comp in CHAIN_SIZE_COMPONENTS:
            if comp not in size_kv:
                continue
            r_sz = dict(common)
            r_sz.update(
                {
                    "statement": "size-" + comp.replace("_", "-"),
                    "threads": pth,
                    "phase": "prove",
                    "seconds": "",
                    "peak_rss_kib": "",
                    "proof_bytes": size_kv[comp],
                }
            )
            ps_rows.append(r_sz)
        append_rows(Path(args.proofsize_csv), ps_rows)

    return 0


def add_common_meta(p: argparse.ArgumentParser) -> None:
    p.add_argument("--system", default="zkdarkroom")
    p.add_argument("--variant", default="default")
    p.add_argument("--size-mp", default="")
    p.add_argument("--isa", default="native")
    p.add_argument("--cores", default="1")
    p.add_argument("--threads", default="1")
    p.add_argument("--src-version", default="")


def main() -> int:
    ap = argparse.ArgumentParser(description="Parse zkDarkroom bench logs into unified CSV rows.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("csv")

    p_skip = sub.add_parser("skip")
    p_skip.add_argument("csv")
    add_common_meta(p_skip)
    p_skip.add_argument("--hop", required=True)
    p_skip.add_argument("--statement", required=True)
    p_skip.add_argument("--width", default="")
    p_skip.add_argument("--height", default="")
    p_skip.add_argument("--reason", required=True)

    p_cam = sub.add_parser("camera")
    p_cam.add_argument("log")
    p_cam.add_argument("csv")
    add_common_meta(p_cam)
    p_cam.add_argument("--rep", default="median")

    p_dev = sub.add_parser("develop")
    p_dev.add_argument("log")
    p_dev.add_argument("csv")
    add_common_meta(p_dev)

    p_ch = sub.add_parser("chain")
    p_ch.add_argument("log")
    p_ch.add_argument("csv")
    p_ch.add_argument("--proofsize-csv", default="")
    add_common_meta(p_ch)
    p_ch.add_argument("--rep", default="1")

    args = ap.parse_args()
    dispatch = {
        "init": cmd_init,
        "skip": cmd_skip,
        "camera": cmd_camera,
        "develop": cmd_develop,
        "chain": cmd_chain,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
