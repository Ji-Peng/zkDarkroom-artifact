#!/usr/bin/env bash
# Constant-time audit of the zkDarkroom camera commitment pipeline:
#   (a) Cross-compile (or native-build on AArch64) the camera signer for
#       `aarch64-unknown-linux-gnu` and run `tools/ct_scan.py` over the camera
#       commitment kernel symbols (limb split, CRT-NTT kernels, inner/outer
#       commit, and outer blinding mask expansion).
#   (b) Run `eval_ct_camera`, a dudect-style fixed-vs-random interleaved Welch
#       t-test (>= 10^5 measurements per kernel, 100 cropped upper percentiles +
#       uncropped), reporting max |t| (|t| < 4.5 => no timing leak detected).
#
# Scope note: ML-DSA-65 signing (`BayerSignedMsg::sign`) performs standard FIPS 204
# Fiat-Shamir rejection sampling on a PUBLIC commitment message (`u_0` + capture
# metadata) and is out of scope of this audit; the vendored ML-DSA-65 implementation's
# own constant-time guarantees apply to secret-key arithmetic.
#
# Usage:
#   bash tools/eval/ct_camera.sh [options]
#
# Options:
#   --scan-only          Run only part (a): AArch64 ct_scan.py audit
#   --dudect-only        Run only part (b): native dudect Welch t-test
#   --samples N          Dudect measurements per kernel (default: 100000)
#   --width W            Small frame width for dudect (default: 16)
#   --height H           Small frame height for dudect (default: 16)
#   --kernels LIST       Kernel subset for eval_ct_camera (default: all)
#   --out PATH           Output CSV path (default: results/ct_camera.csv)
#   --scan-log PATH      Raw ct_scan.py output log (default: results/ct_camera_scan.log)
#   --skip-build         Reuse already-built release binaries
#   -h, --help           Show this help
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

RUN_SCAN=1
RUN_DUDECT=1
SAMPLES=100000
FRAME_W=16
FRAME_H=16
KERNELS="all"
OUT_CSV="results/ct_camera.csv"
SCAN_LOG="results/ct_camera_scan.log"
DUDECT_BIN_OVERRIDE=""
SKIP_BUILD=0

usage() {
  sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --scan-only) RUN_DUDECT=0; shift ;;
    --dudect-only) RUN_SCAN=0; shift ;;
    --samples) SAMPLES="$2"; shift 2 ;;
    --width) FRAME_W="$2"; shift 2 ;;
    --height) FRAME_H="$2"; shift 2 ;;
    --kernels) KERNELS="$2"; shift 2 ;;
    --out) OUT_CSV="$2"; shift 2 ;;
    --scan-log) SCAN_LOG="$2"; shift 2 ;;
    --dudect-bin) DUDECT_BIN_OVERRIDE="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "ct_camera.sh: unknown argument: $1" >&2; usage 2 ;;
  esac
done

TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
HOST_ARCH="$(uname -m)"
mkdir -p "$(dirname "$OUT_CSV")" "$(dirname "$SCAN_LOG")"

# Select AArch64 objdump.
detect_aarch64_objdump() {
  if [ "$HOST_ARCH" = "aarch64" ] || [ "$HOST_ARCH" = "arm64" ]; then
    if command -v objdump >/dev/null 2>&1; then
      echo "objdump"
      return 0
    fi
  fi
  for cand in aarch64-linux-gnu-objdump llvm-objdump; do
    if command -v "$cand" >/dev/null 2>&1; then
      echo "$cand"
      return 0
    fi
  done
  echo "ct_camera.sh: ERROR: no AArch64 objdump found (install binutils-aarch64-linux-gnu or llvm)" >&2
  exit 1
}

# Exact camera commitment kernel symbols in aarch64 release `bayer_camera_bench`:
# Format: "category|regex|scope_note"
SCAN_SPECS=(
  "limb_split|^zkd_engine::bayer_signer::split_block$|straight-line NEON 32-sample limb split"
  "limb_split|^zkd_engine::bayer_signer::split_samples$|public-length chunk loop calling split_block"
  "crt_kernel|^zkd_engine::mac16::crt2::forward_4x_u8_into_crt2$|dispatch to fixed-count AArch64 4x u8 NTT"
  "crt_kernel|^zkd_engine::mac16::crt2::forward_4x_u8_raw_a35$|4x u8 radix-8 NTT (fixed-count loops)"
  "crt_kernel|^zkd_engine::mac16::crt2::forward_i16_into_crt2$|i16 blinding NTT into CRT2 buffer"
  "crt_kernel|^zkd_engine::mac16::crt2::dot24_crt2_acc_neon$|NEON 24-lane CRT2 MAC (public n_cols loop)"
  "crt_kernel|^zkd_engine::mac16::crt2::dot24_crt2_acc_hybrid$|hybrid NEON+scalar CRT2 MAC (public n_cols loop)"
  "crt_kernel|^zkd_engine::mac16::crt2::mac_block_crt2_acc$|CRT2 block MAC over public slots and panels"
  "crt_kernel|^<zkd_engine::mac16::crt2::Crt2Acc>::flush_into$|CRT2 inverse NTT + Garner flush over public kappa"
  "crt_kernel|^<zkd_engine::mac16::crt2::Crt2AccGroup>::flush_chunk_into$|slot-major CRT2 accumulator flush over public kappa"
  "crt_kernel|^zkd_engine::mac16::crt2::flush_row_strided::<false>$|single-row inverse NTT + Garner reconstruction"
  "crt_kernel|^zkd_engine::mac16::crt2::ntt_fwd_64$|64-point forward NTT (public fixed-count loops)"
  "crt_kernel|^zkd_engine::mac16::crt2::ntt_inv_64$|64-point inverse NTT (public fixed-count loop)"
  "inner_commit|^<zkd_engine::bayer_signer::BayerStreamSigner>::process_block_chunk_major$|block orchestrator (udiv/blr only for public thread-pool partition)"
  "inner_commit|^<zkd_engine::bayer_signer::BayerStreamSigner>::process_block_slot_major$|block orchestrator (udiv/blr only for public thread-pool partition)"
  "outer_commit|^zkd_engine::signer::fold_inner_into_outer_crt2$|base-256 inner-to-outer CRT2 fold over public kappa/kappa2"
  "outer_commit|^zkd_engine::signer::fold_blinding_into_outer_crt2$|branchless A4 check + CRT2 outer blinding fold"
  "mask_expand|^zkd_engine::zk::sample_cam_blinding$|SHAKE256 -> branchless 2-bit A4 blinding expansion"
)

TMP_DUDECT_CSV="$(mktemp /tmp/zkd_ct_dudect.XXXXXX.csv)"
trap 'rm -f "$TMP_DUDECT_CSV"' EXIT

# Part (a): AArch64 build + tools/ct_scan.py
SCAN_RAN=0
if [ "$RUN_SCAN" = 1 ]; then
  OBJDUMP="$(detect_aarch64_objdump)"
  AARCH64_BIN="$TARGET_DIR/aarch64-unknown-linux-gnu/release/bayer_camera_bench"
  if [ "$SKIP_BUILD" = 0 ] || [ ! -x "$AARCH64_BIN" ]; then
    if [ "$HOST_ARCH" = "aarch64" ] || [ "$HOST_ARCH" = "arm64" ]; then
      cargo build --release --locked --target aarch64-unknown-linux-gnu \
        -p zkd-engine --bin bayer_camera_bench
    else
      CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="${CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER:-aarch64-linux-gnu-gcc}" \
        cargo build --release --locked --target aarch64-unknown-linux-gnu \
        -p zkd-engine --bin bayer_camera_bench
    fi
  fi

  PATTERNS=()
  for spec in "${SCAN_SPECS[@]}"; do
    IFS='|' read -r _cat pat _note <<<"$spec"
    PATTERNS+=("$pat")
  done

  {
    echo "# AArch64 object-code constant-time scan (tools/ct_scan.py)"
    echo "# Binary: $AARCH64_BIN"
    echo "# Objdump: $OBJDUMP"
    echo "# Note: ML-DSA-65 signing uses rejection sampling on a public message and is out of scope."
  } >"$SCAN_LOG"

  # ct_scan.py returns 1 whenever any loop-level function has findings; capture output and validate below.
  python3 "$REPO_ROOT/tools/ct_scan.py" "$AARCH64_BIN" --objdump "$OBJDUMP" "${PATTERNS[@]}" \
    >>"$SCAN_LOG" || true
  SCAN_RAN=1
fi

# Part (b): Native dudect Welch t-test
DUDECT_RAN=0
if [ "$RUN_DUDECT" = 1 ]; then
  if [ -n "$DUDECT_BIN_OVERRIDE" ]; then
    DUDECT_BIN="$DUDECT_BIN_OVERRIDE"
  else
    DUDECT_BIN="$TARGET_DIR/release/eval_ct_camera"
    if [ "$SKIP_BUILD" = 0 ] || [ ! -x "$DUDECT_BIN" ]; then
      cargo build --release --locked -p zkd-engine --bin eval_ct_camera
    fi
  fi
  "$DUDECT_BIN" \
    --samples "$SAMPLES" \
    --width "$FRAME_W" \
    --height "$FRAME_H" \
    --kernels "$KERNELS" \
    --csv "$TMP_DUDECT_CSV"
  DUDECT_RAN=1
fi

# Combine scan and dudect results into one CSV and print a one-line summary.
python3 - "$OUT_CSV" "$SCAN_LOG" "$TMP_DUDECT_CSV" "$SCAN_RAN" "$DUDECT_RAN" "${SCAN_SPECS[@]}" <<'PY'
import csv
import re
import sys
from pathlib import Path

out_csv = Path(sys.argv[1])
scan_log = Path(sys.argv[2])
dudect_csv = Path(sys.argv[3])
scan_ran = sys.argv[4] == "1"
dudect_ran = sys.argv[5] == "1"
specs = [s.split("|", 2) for s in sys.argv[6:]]

columns = [
    "phase",
    "category",
    "target",
    "instructions",
    "multiplies",
    "findings_total",
    "cond_branches",
    "indirect_branches",
    "calls",
    "divisions",
    "reg_offset_addrs",
    "n_samples",
    "t_uncropped",
    "max_abs_t",
    "threshold",
    "verdict",
    "notes",
]

rows = []
failed = False

scan_symbols = 0
kernel_divs = 0
kernel_indirects = 0
no_matches = 0
straight_line = 0

if scan_ran:
    header_re = re.compile(r"^(.+): (\d+) instructions, (\d+) multiplies, (\d+) findings$")
    parsed = {}
    cur = None
    for line in scan_log.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith("NO MATCH "):
            no_matches += 1
            failed = True
            continue
        m = header_re.match(line)
        if m:
            sym = m.group(1)
            cur = {
                "symbol": sym,
                "instructions": int(m.group(2)),
                "multiplies": int(m.group(3)),
                "findings_total": int(m.group(4)),
                "cond_branches": 0,
                "indirect_branches": 0,
                "calls": 0,
                "divisions": 0,
                "reg_offset_addrs": 0,
            }
            parsed[sym] = cur
        elif cur is not None and line.startswith("    "):
            body = line.strip()
            if body.startswith("conditional branch:"):
                cur["cond_branches"] += 1
            elif body.startswith("indirect branch:"):
                cur["indirect_branches"] += 1
            elif body.startswith("call:"):
                cur["calls"] += 1
            elif body.startswith("division:"):
                cur["divisions"] += 1
            elif body.startswith("register-offset address:"):
                cur["reg_offset_addrs"] += 1

    for cat, pat, note in specs:
        rx = re.compile(pat)
        matched = [v for k, v in parsed.items() if rx.search(k)]
        if not matched:
            no_matches += 1
            failed = True
            rows.append({
                "phase": "ct_scan",
                "category": cat,
                "target": pat,
                "verdict": "NO_MATCH",
                "notes": note,
            })
            continue
        for item in matched:
            scan_symbols += 1
            is_orchestrator = cat == "inner_commit"
            if not is_orchestrator:
                kernel_divs += item["divisions"]
                kernel_indirects += item["indirect_branches"]
            if item["findings_total"] == 0:
                straight_line += 1
                verdict = "STRAIGHT_LINE"
            elif is_orchestrator:
                verdict = "PUBLIC_ORCHESTRATOR"
            elif item["divisions"] == 0 and item["indirect_branches"] == 0:
                verdict = "NO_DIV_NO_INDIRECT"
            else:
                verdict = "HAZARD"
                failed = True
            rows.append({
                "phase": "ct_scan",
                "category": cat,
                "target": item["symbol"],
                "instructions": item["instructions"],
                "multiplies": item["multiplies"],
                "findings_total": item["findings_total"],
                "cond_branches": item["cond_branches"],
                "indirect_branches": item["indirect_branches"],
                "calls": item["calls"],
                "divisions": item["divisions"],
                "reg_offset_addrs": item["reg_offset_addrs"],
                "verdict": verdict,
                "notes": note,
            })

dudect_count = 0
dudect_max_t = 0.0
dudect_verdict = "SKIP"
if dudect_ran and dudect_csv.is_file() and dudect_csv.stat().st_size > 0:
    dudect_verdict = "PASS"
    with dudect_csv.open() as f:
        for rec in csv.DictReader(f):
            dudect_count += 1
            mt = float(rec["max_abs_t"])
            if mt > dudect_max_t:
                dudect_max_t = mt
            if rec["verdict"] != "PASS":
                dudect_verdict = "FAIL"
                failed = True
            rows.append({
                "phase": "dudect",
                "category": rec["arch"],
                "target": rec["kernel"],
                "n_samples": rec["n_samples"],
                "t_uncropped": rec["t_uncropped"],
                "max_abs_t": rec["max_abs_t"],
                "threshold": rec["threshold"],
                "verdict": rec["verdict"],
                "notes": f"frame={rec['frame_w']}x{rec['frame_h']} mean0={rec['mean0_ticks']} mean1={rec['mean1_ticks']}",
            })

with out_csv.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=columns)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in columns})

print(
    f"SUMMARY ct_camera: scan_symbols={scan_symbols} straight_line={straight_line} "
    f"kernel_divs={kernel_divs} kernel_indirects={kernel_indirects} no_matches={no_matches} "
    f"dudect_kernels={dudect_count} max_abs_t={dudect_max_t:.3f} dudect={dudect_verdict} "
    f"mldsa=out_of_scope out={out_csv}"
)
sys.exit(1 if failed else 0)
PY
