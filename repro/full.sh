#!/usr/bin/env bash
# Portable full benchmark runner for zkDarkroom (any Linux x86-64 or ARM64 host).
#
# Runs bayer_camera_bench (Hop 0), develop_bench (Hop 1), and chain_bench (3-hop e2e),
# measures peak RSS via /usr/bin/time -v, and appends unified-schema CSV rows to
# results/csv/*.csv. Post-processes logs into results/csv/summary.csv and
# results/generated/numbers.tex.
#
# Usage:
#   repro/full.sh [options]
#
# Options (or matching environment variables):
#   --exp LIST            all | comma/space list of: camera, hop1, e2e, scaling (default: all)
#   --tier TIER           avx512 | avx2 | avx2-isa | portable | arm | arm-generic | native (default: auto)
#   --sizes LIST          editor/chain sizes: tiny, 0.25mp, 1mp, 3mp, 12mp, 30mp, WxH
#                         (default: "12mp 30mp")
#   --camera-sizes LIST   camera sizes: 12mp, 30mp (default: "12mp 30mp")
#   --threads N           prover worker threads (default: pinned CPU count, else nproc)
#   --vthreads N          verifier threads for chain_bench (default: 1)
#   --pin-cores N         physical cores pinned in one L3 domain (0 = unpinned, default: 8)
#   --smt on|off          use SMT siblings of pinned cores (default: on on x86, off on ARM)
#   --reps N              timed repetitions after warm-up (default: 5)
#   --warmup 0|1          warm-up invocation for chain_bench (default: 1 if reps>1 else 0)
#   --crop 0|1            enable benchmark crop/redaction in develop_bench (default: 0)
#   --clean               remove existing results/csv/*.csv before appending
#   --out-dir DIR         raw log directory (default: results/raw/full-<tier>)
#   --csv-dir DIR         CSV output directory (default: results/csv)
#   --gen-dir DIR         generated TeX directory (default: results/generated)
#   --skip-build          reuse already-built release binaries
#   --no-postprocess      skip collect_results.py and make_paper_numbers.py
#   --dry-run             print planned commands without building or executing benchmarks
#   -h, --help            show this help
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ARCH="$(uname -m)"
NCPU="$(nproc 2>/dev/null || echo 4)"

if [ -z "${TIER:-}" ]; then
  TIER="$(bash repro/lib/detect_tier.sh)" || exit 2
fi

EXPS="${EXPS:-all}"
SIZES="${SIZES:-12mp 30mp}"
CAMERA_SIZES="${CAMERA_SIZES:-12mp 30mp}"
PIN_CORES="${PIN_CORES:-8}"
SMT="${SMT:-}"
THREADS="${THREADS:-}"
VTHREADS="${VTHREADS:-1}"
BENCH_REPS="${BENCH_REPS:-5}"
CHAIN_WARMUP="${CHAIN_WARMUP:-}"
DEV_CROP="${DEV_CROP:-0}"
CLEAN_CSV="${CLEAN_CSV:-0}"
OUT_DIR="${OUT_DIR:-}"
CSV_DIR="${CSV_DIR:-results/csv}"
GEN_DIR="${GEN_DIR:-results/generated}"
SKIP_BUILD="${SKIP_BUILD:-0}"
POSTPROCESS="${POSTPROCESS:-1}"
DRY_RUN="${DRY_RUN:-0}"

usage() {
  sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --exp) EXPS="$2"; shift 2 ;;
    --tier) TIER="$2"; shift 2 ;;
    --sizes) SIZES="$2"; shift 2 ;;
    --camera-sizes) CAMERA_SIZES="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --vthreads) VTHREADS="$2"; shift 2 ;;
    --pin-cores) PIN_CORES="$2"; shift 2 ;;
    --smt) SMT="$2"; shift 2 ;;
    --reps) BENCH_REPS="$2"; shift 2 ;;
    --warmup) CHAIN_WARMUP="$2"; shift 2 ;;
    --crop) DEV_CROP="$2"; shift 2 ;;
    --clean) CLEAN_CSV=1; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --csv-dir) CSV_DIR="$2"; shift 2 ;;
    --gen-dir) GEN_DIR="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --no-postprocess) POSTPROCESS=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "full.sh: unknown argument: $1" >&2; usage 2 ;;
  esac
done

EXPS="${EXPS//,/ }"
SIZES="${SIZES//,/ }"
CAMERA_SIZES="${CAMERA_SIZES//,/ }"
OUT_DIR="${OUT_DIR:-results/raw/full-${TIER}}"

if [ -z "$CHAIN_WARMUP" ]; then
  if [ "$BENCH_REPS" -gt 1 ]; then CHAIN_WARMUP=1; else CHAIN_WARMUP=0; fi
fi

# Resolve experiment selection.
RUN_CAMERA=0
RUN_HOP1=0
RUN_E2E=0
RUN_SCALING=0
for e in $EXPS; do
  case "$e" in
    all) RUN_CAMERA=1; RUN_HOP1=1; RUN_E2E=1 ;;
    camera|hop0) RUN_CAMERA=1 ;;
    hop1|develop) RUN_HOP1=1 ;;
    e2e|chain) RUN_E2E=1 ;;
    scaling) RUN_SCALING=1 ;;
    *) echo "full.sh: unknown experiment '$e' (expected all|camera|hop1|e2e|scaling)" >&2; exit 2 ;;
  esac
done

# Configure ISA build flags and runtime dispatch guards.
TIER_ENV=()
CARGO_EXTRA=()
case "$TIER" in
  avx2|avx2-isa)
    TIER_RUSTFLAGS="${AVX2_RUSTFLAGS:--C target-cpu=x86-64-v3 -C target-feature=+aes,+pclmulqdq,+vpclmulqdq,+vaes,+bmi1,+bmi2,+adx}"
    TIER_ENV=(ZKD_NO_AVX512=1)
    CARGO_EXTRA=(--features no-avx512)
    ;;
  avx512)
    TIER_RUSTFLAGS="${AVX512_RUSTFLAGS:--C target-cpu=x86-64-v4 -C target-feature=+avx512ifma,+avx512vbmi,+avx512vbmi2,+vaes,+vpclmulqdq,+gfni,+avx512vnni,+avx512bitalg,+avx512vpopcntdq,+adx,+aes,+sha,+bmi1,+bmi2}"
    grep -qw avx512f /proc/cpuinfo 2>/dev/null || echo "full.sh: WARN: TIER=avx512 but cpuinfo reports no avx512f" >&2
    ;;
  portable)
    TIER_RUSTFLAGS="${PORTABLE_RUSTFLAGS:--C target-cpu=x86-64-v3 -C target-feature=+aes,+pclmulqdq,+bmi1,+bmi2,+adx}"
    TIER_ENV=(ZKD_NO_AVX512=1)
    CARGO_EXTRA=(--features no-avx512)
    ;;
  native)
    TIER_RUSTFLAGS="-C target-cpu=native"
    ;;
  arm)
    TIER_RUSTFLAGS="${ARM_RUSTFLAGS:--C target-cpu=neoverse-n1}"
    ;;
  arm-generic)
    TIER_RUSTFLAGS=""
    ;;
  *)
    echo "full.sh: unsupported TIER='$TIER' (expected avx512|avx2|avx2-isa|portable|arm|arm-generic|native)" >&2
    exit 2
    ;;
esac

if [ -z "$SMT" ]; then
  if [ "$TIER" = arm ] || [ "$TIER" = arm-generic ]; then SMT=off; else SMT=on; fi
fi

# Determine physical cores available in current affinity mask.
CORES_AVAIL=$(python3 -I -c 'import os
cores = set()
for c in os.sched_getaffinity(0):
    try:
        cid = open(f"/sys/devices/system/cpu/cpu{c}/topology/core_id").read().strip()
        pid = open(f"/sys/devices/system/cpu/cpu{c}/topology/physical_package_id").read().strip()
        cores.add((pid, cid))
    except OSError:
        cores.add((str(c), str(c)))
print(len(cores))')

PIN_PREFIX=()
PIN_CPUS=""
ACTUAL_CORES="$CORES_AVAIL"
if [ "$PIN_CORES" != 0 ]; then
  if [ "$CORES_AVAIL" -lt "$PIN_CORES" ]; then
    echo "full.sh: only $CORES_AVAIL physical cores available; clamping --pin-cores to $CORES_AVAIL" >&2
    PIN_CORES="$CORES_AVAIL"
  fi
  ACTUAL_CORES="$PIN_CORES"
  if PIN_CPUS=$(bash repro/lib/ccd_pin.sh --smt "$SMT" --print "$PIN_CORES" 2>/dev/null) && \
     [ -n "$PIN_CPUS" ] && command -v taskset >/dev/null 2>&1; then
    PIN_PREFIX=(taskset -c "$PIN_CPUS")
    N_PIN=$(python3 -I -c 'import sys
n = 0
for p in sys.argv[1].split(","):
    a, _, b = p.partition("-")
    n += int(b or a) - int(a) + 1
print(n)' "$PIN_CPUS")
    THREADS="${THREADS:-$N_PIN}"
  else
    echo "full.sh: WARN: could not pin CPUs via ccd_pin.sh/taskset; running unpinned" >&2
  fi
fi
THREADS="${THREADS:-$NCPU}"

CAM_CORES=$(( CORES_AVAIL < 4 ? CORES_AVAIL : 4 ))
CAM_PIN_PREFIX=()
CAM_CPUS=""
if [ "$PIN_CORES" != 0 ] && command -v taskset >/dev/null 2>&1; then
  if CAM_CPUS=$(bash repro/lib/ccd_pin.sh --smt off --print "$CAM_CORES" 2>/dev/null) && [ -n "$CAM_CPUS" ]; then
    CAM_PIN_PREFIX=(taskset -c "$CAM_CPUS")
  fi
fi

# Respect an exported CARGO_TARGET_DIR; otherwise isolate per tier under target/.
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target/repro-${TIER}}"
BIN_DIR="$TARGET_DIR/release"

# Resolve size spec into "W H MP_LABEL".
resolve_size() {
  case "$1" in
    tiny)   echo "256 256 0.07" ;;
    0.25mp) echo "512 512 0.25" ;;
    1mp)    echo "1280 800 1" ;;
    3mp)    echo "2048 1536 3" ;;
    12mp)   echo "4000 3000 12" ;;
    30mp)   echo "6000 5000 30" ;;
    *x*)
      local w="${1%x*}" h="${1#*x}"
      local mp
      mp=$(python3 -I -c "w,h=int('$w'),int('$h'); m=w*h/1e6; print(int(round(m)) if m>=1 and abs(m-round(m))<0.05 else f'{m:.2f}')")
      echo "$w $h $mp"
      ;;
    *)
      echo "full.sh: unknown size '$1' (expected tiny|0.25mp|1mp|3mp|12mp|30mp|WxH)" >&2
      exit 2
      ;;
  esac
}

run_with_time() {
  local log="$1"
  shift
  if [ "$DRY_RUN" = 1 ]; then
    echo "  [dry-run] $*"
    return 0
  fi
  if [ -x /usr/bin/time ]; then
    /usr/bin/time -v "$@" >"$log" 2>"${log}.time"
    local rc=$?
    cat "${log}.time" >>"$log"
    rm -f "${log}.time"
    return $rc
  else
    echo "full.sh: WARN: /usr/bin/time not found; peak RSS falls back to VmHWM" >&2
    "$@" >"$log" 2>&1
  fi
}

SRC_VERSION="$(bash repro/lib/sysinfo.sh --src-version)"
T_START=$(date +%s)
FAILS=0

echo "=== zkDarkroom full benchmark runner ==="
echo "tier=$TIER cores=$ACTUAL_CORES threads=$THREADS vthreads=$VTHREADS smt=$SMT reps=$BENCH_REPS"
echo "exp=\"$EXPS\" sizes=\"$SIZES\" camera_sizes=\"$CAMERA_SIZES\" src_version=$SRC_VERSION"
[ "$DRY_RUN" = 1 ] && echo "mode=DRY-RUN"

if [ "$DRY_RUN" = 0 ]; then
  mkdir -p "$OUT_DIR" "$CSV_DIR" "$GEN_DIR"
  if [ "$CLEAN_CSV" = 1 ]; then
    rm -f "$CSV_DIR"/camera.csv "$CSV_DIR"/hops.csv "$CSV_DIR"/e2e.csv \
          "$CSV_DIR"/proofsize.csv "$CSV_DIR"/scaling.csv "$CSV_DIR"/summary.csv
  fi
  bash repro/lib/sysinfo.sh --tier "$TIER" --rustflags "$TIER_RUSTFLAGS" --out "$OUT_DIR/sysinfo.txt"
fi

# 1. Build release binaries
if [ "$SKIP_BUILD" = 0 ]; then
  BINS=()
  [ "$RUN_CAMERA" = 1 ] && BINS+=(--bin bayer_camera_bench)
  if [ "$RUN_HOP1" = 1 ] || [ "$RUN_SCALING" = 1 ]; then BINS+=(--bin develop_bench); fi
  [ "$RUN_E2E" = 1 ] && BINS+=(--bin chain_bench)
  echo "[build] cargo build --release --locked -p zkd-engine ${CARGO_EXTRA[*]} ${BINS[*]}"
  if [ "$DRY_RUN" = 0 ]; then
    if ! CARGO_TARGET_DIR="$TARGET_DIR" RUSTFLAGS="$TIER_RUSTFLAGS" \
        cargo build --release --locked -p zkd-engine "${CARGO_EXTRA[@]}" "${BINS[@]}" \
        >"$OUT_DIR/build.log" 2>&1; then
      echo "full.sh: build failed (see $OUT_DIR/build.log)" >&2
      tail -n 30 "$OUT_DIR/build.log" >&2 || true
      exit 1
    fi
  fi
fi

# 2. Hop 0: Bayer camera signer (bayer_camera_bench)
if [ "$RUN_CAMERA" = 1 ]; then
  echo "[camera] bayer_camera_bench (sizes: $CAMERA_SIZES, cores: $CAM_CORES, reps: $BENCH_REPS)"
  [ "$DRY_RUN" = 0 ] && bash repro/lib/sysinfo.sh --freq "camera-before" --out "$OUT_DIR/sysinfo.txt"
  for sz in $CAMERA_SIZES; do
    read -r W H MP <<<"$(resolve_size "$sz")"
    if [ "$MP" != "12" ] && [ "$MP" != "30" ]; then
      echo "  skip camera size=$sz (bayer_camera_bench supports registered 12mp and 30mp profiles)"
      if [ "$DRY_RUN" = 0 ]; then
        python3 -I repro/lib/parse_bench.py skip "$CSV_DIR/camera.csv" \
          --variant ce --hop hop0 --statement bayer-stream \
          --size-mp "$MP" --width "$W" --height "$H" \
          --isa "$TIER" --cores "$CAM_CORES" --threads "$CAM_CORES" \
          --reason "bayer_camera_bench supports only 12mp and 30mp" \
          --src-version "$SRC_VERSION"
      fi
      continue
    fi
    for aes in ce noce; do
      noce=$([ "$aes" = noce ] && echo 1 || echo 0)
      LOG="$OUT_DIR/camera_${MP}mp_${aes}_${TIER}.log"
      t0=$(date +%s)
      if run_with_time "$LOG" env "${TIER_ENV[@]}" \
          CAM_MP="$MP" CAM_THREADS="$CAM_CORES" BENCH_REPS="$BENCH_REPS" ZKD_NO_AES_CE="$noce" \
          "${CAM_PIN_PREFIX[@]}" "$BIN_DIR/bayer_camera_bench"; then
        if [ "$DRY_RUN" = 0 ]; then
          python3 -I repro/lib/parse_bench.py camera "$LOG" "$CSV_DIR/camera.csv" \
            --variant "$aes" --size-mp "$MP" --isa "$TIER" \
            --cores "$CAM_CORES" --threads "$CAM_CORES" --src-version "$SRC_VERSION" \
            || FAILS=$((FAILS + 1))
        fi
        printf '  camera %-5s %-4s ok (%d s)\n' "${MP}mp" "$aes" $(( $(date +%s) - t0 ))
      else
        echo "  camera ${MP}mp ${aes} FAILED (see $LOG)" >&2
        FAILS=$((FAILS + 1))
      fi
    done
  done
  [ "$DRY_RUN" = 0 ] && bash repro/lib/sysinfo.sh --freq "camera-after" --out "$OUT_DIR/sysinfo.txt"
fi

# 3. Hop 1: RAW development prover/verifier (develop_bench)
if [ "$RUN_HOP1" = 1 ]; then
  echo "[hop1] develop_bench (sizes: $SIZES, threads: $THREADS, reps: $BENCH_REPS, crop: $DEV_CROP)"
  [ "$DRY_RUN" = 0 ] && bash repro/lib/sysinfo.sh --freq "hop1-before" --out "$OUT_DIR/sysinfo.txt"
  DEV_VAR=$([ "$DEV_CROP" = 1 ] && echo crop || echo full)
  for sz in $SIZES; do
    read -r W H MP <<<"$(resolve_size "$sz")"
    LOG="$OUT_DIR/develop_${MP}mp_${DEV_VAR}_${TIER}.log"
    t0=$(date +%s)
    if run_with_time "$LOG" env "${TIER_ENV[@]}" BENCH_REPS="$BENCH_REPS" \
        "${PIN_PREFIX[@]}" "$BIN_DIR/develop_bench" \
        "w=${W}" "h=${H}" "threads=${THREADS}" "crop=${DEV_CROP}"; then
      if [ "$DRY_RUN" = 0 ]; then
        python3 -I repro/lib/parse_bench.py develop "$LOG" "$CSV_DIR/hops.csv" \
          --variant "$DEV_VAR" --size-mp "$MP" --isa "$TIER" \
          --cores "$ACTUAL_CORES" --threads "$THREADS" --src-version "$SRC_VERSION" \
          || FAILS=$((FAILS + 1))
      fi
      printf '  develop %-6s %-4s ok (%d s)\n' "${MP}mp" "$DEV_VAR" $(( $(date +%s) - t0 ))
    else
      echo "  develop ${MP}mp FAILED (see $LOG)" >&2
      FAILS=$((FAILS + 1))
    fi
  done
  [ "$DRY_RUN" = 0 ] && bash repro/lib/sysinfo.sh --freq "hop1-after" --out "$OUT_DIR/sysinfo.txt"
fi

# 4. End-to-end 3-hop chain (chain_bench)
if [ "$RUN_E2E" = 1 ]; then
  echo "[e2e] chain_bench (sizes: $SIZES, threads: $THREADS, vthreads: $VTHREADS, reps: $BENCH_REPS, warmup: $CHAIN_WARMUP)"
  [ "$DRY_RUN" = 0 ] && bash repro/lib/sysinfo.sh --freq "e2e-before" --out "$OUT_DIR/sysinfo.txt"
  for sz in $SIZES; do
    read -r W H MP <<<"$(resolve_size "$sz")"
    # Headline chain: redaction box at Hop 1 (shared geometry at 12 and 30 MP), crop at Hop 2,
    # requantization to quality 75 at Hop 3. The frozen reference rows use this configuration.
    CHAIN_EDITS=(hop3=requant q=75)
    case "$MP" in
      12) CHAIN_EDITS+=(hop1_box=1360,1024,1264,944) ;;
      30) CHAIN_EDITS+=(hop1_box=2048,1712,1904,1584) ;;
    esac
    if [ "$CHAIN_WARMUP" = 1 ]; then
      WLOG="$OUT_DIR/chain_${MP}mp_${TIER}_warmup.log"
      run_with_time "$WLOG" env "${TIER_ENV[@]}" \
        "${PIN_PREFIX[@]}" "$BIN_DIR/chain_bench" \
        "w=${W}" "h=${H}" "threads=${THREADS}" "vthreads=${VTHREADS}" "reps=1" "${CHAIN_EDITS[@]}" \
        || echo "  chain ${MP}mp warmup failed (continuing)" >&2
    fi
    # One invocation per timed repetition: each proves once and verifies once after its own
    # verifier warm-up, so BENCH_REPS invocations give BENCH_REPS prover and verifier timings.
    for rep in $(seq 1 "$BENCH_REPS"); do
      LOG="$OUT_DIR/chain_${MP}mp_${TIER}_rep${rep}.log"
      t0=$(date +%s)
      if run_with_time "$LOG" env "${TIER_ENV[@]}" \
          "${PIN_PREFIX[@]}" "$BIN_DIR/chain_bench" \
          "w=${W}" "h=${H}" "threads=${THREADS}" "vthreads=${VTHREADS}" "reps=1" \
          "${CHAIN_EDITS[@]}"; then
        if [ "$DRY_RUN" = 0 ]; then
          python3 -I repro/lib/parse_bench.py chain "$LOG" "$CSV_DIR/e2e.csv" \
            --proofsize-csv "$CSV_DIR/proofsize.csv" \
            --variant star --size-mp "$MP" --isa "$TIER" \
            --cores "$ACTUAL_CORES" --threads "$THREADS" --rep "$rep" \
            --src-version "$SRC_VERSION" \
            || FAILS=$((FAILS + 1))
        fi
        printf '  chain   %-6s rep=%d ok (%d s)\n' "${MP}mp" "$rep" $(( $(date +%s) - t0 ))
      else
        echo "  chain ${MP}mp rep=${rep} FAILED (see $LOG)" >&2
        FAILS=$((FAILS + 1))
      fi
    done
  done
  [ "$DRY_RUN" = 0 ] && bash repro/lib/sysinfo.sh --freq "e2e-after" --out "$OUT_DIR/sysinfo.txt"
fi

# 5. Core & size scaling sweep (develop_bench)
if [ "$RUN_SCALING" = 1 ]; then
  SCALE_CORES="${SCALE_CORES:-1 2 4 8}"
  echo "[scaling] develop_bench (sizes: $SIZES, cores: $SCALE_CORES, reps: $BENCH_REPS)"
  for sz in $SIZES; do
    read -r W H MP <<<"$(resolve_size "$sz")"
    for nc in $SCALE_CORES; do
      if [ "$nc" -gt "$CORES_AVAIL" ]; then
        if [ "$DRY_RUN" = 0 ]; then
          python3 -I repro/lib/parse_bench.py skip "$CSV_DIR/scaling.csv" \
            --variant full --hop hop1 --statement develop \
            --size-mp "$MP" --width "$W" --height "$H" \
            --isa "$TIER" --cores "$nc" --threads "$nc" \
            --reason "requested $nc physical cores > $CORES_AVAIL available" \
            --src-version "$SRC_VERSION"
        fi
        continue
      fi
      SPREFIX=()
      STH="$nc"
      if [ "$PIN_CORES" != 0 ] && command -v taskset >/dev/null 2>&1; then
        if SCPUS=$(bash repro/lib/ccd_pin.sh --smt "$SMT" --print "$nc" 2>/dev/null) && [ -n "$SCPUS" ]; then
          SPREFIX=(taskset -c "$SCPUS")
          STH=$(python3 -I -c 'import sys
n = 0
for p in sys.argv[1].split(","):
    a, _, b = p.partition("-")
    n += int(b or a) - int(a) + 1
print(n)' "$SCPUS")
        fi
      fi
      LOG="$OUT_DIR/scaling_${MP}mp_${nc}c_${TIER}.log"
      t0=$(date +%s)
      if run_with_time "$LOG" env "${TIER_ENV[@]}" BENCH_REPS="$BENCH_REPS" \
          "${SPREFIX[@]}" "$BIN_DIR/develop_bench" \
          "w=${W}" "h=${H}" "threads=${STH}" "crop=0"; then
        if [ "$DRY_RUN" = 0 ]; then
          python3 -I repro/lib/parse_bench.py develop "$LOG" "$CSV_DIR/scaling.csv" \
            --variant full --size-mp "$MP" --isa "$TIER" \
            --cores "$nc" --threads "$STH" --src-version "$SRC_VERSION" \
            || FAILS=$((FAILS + 1))
        fi
        printf '  scaling %-6s %2dc/%2dt ok (%d s)\n' "${MP}mp" "$nc" "$STH" $(( $(date +%s) - t0 ))
      else
        echo "  scaling ${MP}mp ${nc}c FAILED (see $LOG)" >&2
        FAILS=$((FAILS + 1))
      fi
    done
  done
fi

# 6. Post-processing
if [ "$POSTPROCESS" = 1 ] && [ "$DRY_RUN" = 0 ]; then
  echo "[post] collect_results.py -> $CSV_DIR/summary.csv"
  python3 -I repro/collect_results.py --csv-dir "$CSV_DIR" --out "$CSV_DIR/summary.csv" \
    || FAILS=$((FAILS + 1))
  echo "[post] make_paper_numbers.py -> $GEN_DIR/numbers.tex"
  python3 -I repro/make_paper_numbers.py --csv-dir "$CSV_DIR" --out "$GEN_DIR/numbers.tex" \
    || FAILS=$((FAILS + 1))
fi

echo "Done in $(( $(date +%s) - T_START )) s."
if [ "$FAILS" -ne 0 ]; then
  echo "OVERALL: FAIL ($FAILS failed steps)"
  exit 1
fi
echo "OVERALL: PASS"
