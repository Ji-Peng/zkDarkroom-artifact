#!/usr/bin/env bash
# Reproduce the same-statement Plonky3 zero-knowledge Hop 1 baseline (RAW development + uplink DCT).
#
# Usage:
#   bash baselines/plonky3/reproduce.sh [size ...]
#   # Examples:
#   bash baselines/plonky3/reproduce.sh                      # default sizes: 0.25mp 1mp 3mp
#   ALLOW_LARGE=1 bash baselines/plonky3/reproduce.sh 0.25mp 1mp 3mp 12mp 30mp
#   ALLOW_LARGE=1 NO_CROP=1 REDACT_DEFAULT=1 bash baselines/plonky3/reproduce.sh 12mp 30mp
#   STMT=dng bash baselines/plonky3/reproduce.sh 0.25mp 1mp
#
# Environment variables (all optional):
#   STMT           "hop1" (default, RAW development + uplink DCT) or "dng" (RAW development only)
#   OUTPUT_HASH    0 (default, hidden committed output) or 1 (ablation with OutputHashAir)
#   SIZES          Space-separated sizes if none passed on CLI (default: "0.25mp 1mp 3mp")
#   SEED           Synthetic Bayer frame seed (default: 1)
#   ZKDB           Optional path to a .zkdb file (overrides synthetic generation)
#   QUALITY        JPEG uplink quality for Hop 1 DCT (default: 75)
#   SCALE_SHIFT    JPEG MCU operator scale shift k (default: 16)
#   NO_CROP        0 (default, preset quarter-crop matching Jolt) or 1 (full frame, MCU-aligned)
#   REDACT         Optional redaction box(es) passed through as --redact (x,y,w,h[,r,g,b];
#                  multiple boxes may be separated by spaces or semicolons)
#   REDACT_DEFAULT 0 (default) or 1: when NO_CROP=1 and REDACT is unset, apply headline full-frame
#                  redaction boxes (12mp: 1360,1024,1264,944; 30mp: 2048,1712,1904,1584; fill 128)
#   CORES          Physical cores for CCD pinning (default: 8)
#   THREADS        Worker threads (RAYON_NUM_THREADS, default: 2 * CORES)
#   PIN            "ccd" (default, uses tools/ccd_pin.sh) or "none"
#   WARM           Warm-up runs discarded from CSV (default: 1)
#   REPS           Timed repetitions per size (default: 5)
#   ISA            ISA label recorded in CSV (default: detected from lscpu or "native")
#   RUSTFLAGS      Host compiler flags (default: "-C target-cpu=native")
#   WORK           Scratch directory for build cache and logs (default: baseline-work/plonky3)
#   OUT_DIR        CSV output directory (default: results/baselines)
#   ALLOW_LARGE    1 to allow 12mp and 30mp runs (high RAM requirement)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

PLONKY3_COMMIT="62b250308b405e4a03181f0884d55b504d1657f3"

STMT="${STMT:-hop1}"
OUTPUT_HASH="${OUTPUT_HASH:-0}"
SEED="${SEED:-1}"
ZKDB="${ZKDB:-}"
QUALITY="${QUALITY:-75}"
SCALE_SHIFT="${SCALE_SHIFT:-16}"
NO_CROP="${NO_CROP:-0}"
REDACT="${REDACT:-}"
REDACT_DEFAULT="${REDACT_DEFAULT:-0}"
CORES="${CORES:-8}"
THREADS="${THREADS:-$((2 * CORES))}"
PIN="${PIN:-ccd}"
WARM="${WARM:-1}"
REPS="${REPS:-5}"
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"
WORK="${WORK:-$REPO_ROOT/baseline-work/plonky3}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/baselines}"
ALLOW_LARGE="${ALLOW_LARGE:-0}"

if [ $# -gt 0 ]; then
  SIZES="$*"
else
  SIZES="${SIZES:-0.25mp 1mp 3mp}"
fi

case "$STMT" in
  hop1|dng) ;;
  *) echo "ERROR: unknown STMT '$STMT' (expected hop1 or dng)" >&2; exit 2 ;;
esac

detect_isa() {
  if [ -n "${ISA:-}" ]; then
    echo "$ISA"
    return
  fi
  if command -v lscpu >/dev/null 2>&1; then
    local flags
    flags=$(lscpu 2>/dev/null | awk -F: '/Flags|Features/{print $2; exit}')
    if echo "$flags" | grep -qw avx512ifma; then
      echo "avx512"
      return
    elif echo "$flags" | grep -qw avx2; then
      echo "avx2"
      return
    elif echo "$flags" | grep -qw asimd; then
      echo "arm64"
      return
    fi
  fi
  echo "native"
}

ISA_LABEL=$(detect_isa)
PIN_SCRIPT="$REPO_ROOT/tools/ccd_pin.sh"
LOG_DIR="$WORK/logs"
TARGET_DIR="${CARGO_TARGET_DIR:-$WORK/target}"
mkdir -p "$WORK" "$LOG_DIR" "$OUT_DIR"

echo "== building zkd-p3-host (stmt=$STMT, output_hash=$OUTPUT_HASH, RUSTFLAGS='$RUSTFLAGS') =="
(
  cd "$SCRIPT_DIR"
  RUSTFLAGS="$RUSTFLAGS" CARGO_TARGET_DIR="$TARGET_DIR" \
    cargo build --release --locked --bin zkd-p3-host
)
HOST_BIN="$TARGET_DIR/release/zkd-p3-host"

CSV_HEADER="system,variant,hop,statement,size_mp,width,height,isa,cores,threads,phase,rep,seconds,peak_rss_kib,proof_bytes,comm_bytes,digest,src_version"

csv_file="$OUT_DIR/plonky3-${STMT}.csv"
if [ ! -s "$csv_file" ]; then
  echo "$CSV_HEADER" > "$csv_file"
fi

is_large() {
  case "${1,,}" in
    12mp|12|30mp|30) return 0 ;;
    *) return 1 ;;
  esac
}

default_full_redaction() {
  case "${1,,}" in
    12mp|12) echo "1360,1024,1264,944,128,128,128" ;;
    30mp|30) echo "2048,1712,1904,1584,128,128,128" ;;
    *) echo "" ;;
  esac
}

run_pinned() {
  if [ "$PIN" = "ccd" ] && [ -x "$PIN_SCRIPT" ]; then
    bash "$PIN_SCRIPT" "$CORES" -- "$@"
  else
    "$@"
  fi
}

export RAYON_NUM_THREADS="$THREADS"
export MALLOC_CONF="${MALLOC_CONF:-retain:true}"

for sz in $SIZES; do
  if is_large "$sz" && [ "$ALLOW_LARGE" != "1" ]; then
    echo "plonky3,zk,hop1,SKIP_${sz},0,0,0,$ISA_LABEL,$CORES,$THREADS,SKIP,0,0,0,0,0,requires_ALLOW_LARGE_1_for_${sz},$PLONKY3_COMMIT" >> "$csv_file"
    echo "SKIP stmt=$STMT size=$sz (set ALLOW_LARGE=1 on high-RAM node to enable)"
    continue
  fi

  run_list=""
  for w in $(seq 1 "$WARM"); do run_list="$run_list w$w"; done
  for r in $(seq 1 "$REPS"); do run_list="$run_list $r"; done

  for tag in $run_list; do
    is_warm=0
    rep_num="$tag"
    case "$tag" in
      w*) is_warm=1; rep_num=0 ;;
    esac

    log_base="$LOG_DIR/plonky3_${STMT}_${sz}_h${OUTPUT_HASH}_${tag}"
    extra_args=(
      --stmt "$STMT"
      --seed "$SEED"
      --quality "$QUALITY"
      --scale-shift "$SCALE_SHIFT"
      --isa "$ISA_LABEL"
      --cores "$CORES"
      --threads "$THREADS"
      --rep "$rep_num"
      --src-version "$PLONKY3_COMMIT"
    )
    if [ "$OUTPUT_HASH" = "1" ]; then
      extra_args+=(--output-hash)
    fi
    if [ "$NO_CROP" = "1" ]; then
      extra_args+=(--no-crop)
    fi
    if [ -n "$REDACT" ]; then
      for box in ${REDACT//;/ }; do
        [ -n "$box" ] && extra_args+=(--redact "$box")
      done
    elif [ "$REDACT_DEFAULT" = "1" ] && [ "$NO_CROP" = "1" ]; then
      def_box=$(default_full_redaction "$sz")
      if [ -n "$def_box" ]; then
        extra_args+=(--redact "$def_box")
      else
        extra_args+=(--redact-default)
      fi
    fi
    if [ -n "$ZKDB" ]; then
      extra_args+=(--zkdb "$ZKDB")
    else
      extra_args+=(--size "$sz")
    fi

    set +e
    (
      cd "$SCRIPT_DIR"
      run_pinned /usr/bin/time -v -o "${log_base}.time" \
        "$HOST_BIN" "${extra_args[@]}"
    ) > "${log_base}.log" 2> "${log_base}.err"
    rc=$?
    set -e

    if [ "$is_warm" = "1" ]; then
      echo "warmup stmt=$STMT size=$sz rc=$rc"
      continue
    fi

    rss_kib=$(awk -F: '/Maximum resident set size/{gsub(/ /,"",$2); print $2}' "${log_base}.time" 2>/dev/null || echo 0)
    [ -n "$rss_kib" ] || rss_kib=0

    if [ "$rc" != "0" ]; then
      echo "plonky3,zk,hop1,FAIL_${sz},0,0,0,$ISA_LABEL,$CORES,$THREADS,SKIP,$rep_num,0,$rss_kib,0,0,rc_${rc},$PLONKY3_COMMIT" >> "$csv_file"
      echo "FAIL stmt=$STMT size=$sz rep=$rep_num rc=$rc rss_kib=$rss_kib (see ${log_base}.err)"
      continue
    fi

    csv_line=$(grep -m1 '^CSV,' "${log_base}.log" || true)
    if [ -z "$csv_line" ]; then
      echo "ERROR: missing CSV line in ${log_base}.log" >&2
      exit 1
    fi
    # Parse host CSV line:
    # CSV,system,variant,hop,statement,size_mp,w,h,isa,cores,threads,rep,setup_s,prove_s,verify_s,proof_bytes,vmhwm_kib,digest,src_version
    IFS=',' read -r _ c_sys c_var c_hop c_stmt c_mp c_w c_h c_isa c_cores c_thr c_rep c_setup c_prove c_verify c_pbytes c_vmhwm c_digest c_ver <<< "$csv_line"
    if [ "$rss_kib" = "0" ] && [ -n "${c_vmhwm:-}" ]; then
      rss_kib="$c_vmhwm"
    fi

    echo "$c_sys,$c_var,$c_hop,$c_stmt,$c_mp,$c_w,$c_h,$c_isa,$c_cores,$c_thr,prove,$c_rep,$c_prove,$rss_kib,$c_pbytes,$c_pbytes,$c_digest,$c_ver" >> "$csv_file"
    echo "$c_sys,$c_var,$c_hop,$c_stmt,$c_mp,$c_w,$c_h,$c_isa,$c_cores,$c_thr,verify,$c_rep,$c_verify,$rss_kib,$c_pbytes,$c_pbytes,$c_digest,$c_ver" >> "$csv_file"
    echo "ok stmt=$STMT size=$sz rep=$rep_num setup_s=$c_setup prove_s=$c_prove verify_s=$c_verify proof_bytes=$c_pbytes peak_rss_kib=$rss_kib"
  done
done

echo "Wrote Plonky3 baseline CSV to $csv_file"
