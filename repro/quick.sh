#!/usr/bin/env bash
# Kick-the-tires artifact verification script for zkDarkroom.
#
# Runs a --locked release build and exercises all three benchmark binaries at small
# sizes (<= 1 MP for develop_bench and chain_bench; 12 MP for bayer_camera_bench,
# which completes in under a second), appends rows in the unified CSV schema to
# results/csv/*.csv, runs collect_results.py and make_paper_numbers.py, and prints
# a PASS/FAIL summary table. The exit status is 0 if and only if every check passes.
# The last check compares proof, commitment and digest bytes with results/reference.
#
# Usage:
#   repro/quick.sh [options]
#
# Options:
#   --size SIZE       1mp (1280x800, default) | 0.25mp (512x512) | tiny (256x256)
#   --threads N       prover worker threads (default: min(8, nproc))
#   --vthreads N      verifier threads for chain_bench (default: 1)
#   --reps N          timed repetitions after warm-up (default: 1)
#   --tier TIER       avx512 | avx2 | portable | arm | arm-generic | native (default: auto)
#   --out-dir DIR     raw log directory (default: results/raw/quick)
#   --csv-dir DIR     CSV output directory (default: results/csv)
#   --gen-dir DIR     generated TeX directory (default: results/generated)
#   --clean           clear results/csv/*.csv before running (default; keeps repeated runs comparable)
#   --keep-csv        append to existing results/csv/*.csv instead
#   --skip-build      reuse existing release binaries
#   --skip-tests      skip the rejection and zero-knowledge unit tests (steps 5 and 6; they need a second build)
#   --skip-wasm       skip the WebAssembly verifier step (step 7)
#   --dry-run         print planned steps without executing benchmarks
#   -h, --help        show this help
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ARCH="$(uname -m)"
NCPU="$(nproc 2>/dev/null || echo 4)"
DEFAULT_THREADS=$(( NCPU < 8 ? NCPU : 8 ))

if [ -z "${TIER:-}" ]; then
  TIER="$(bash repro/lib/detect_tier.sh)" || exit 2
fi

QUICK_SIZE="${QUICK_SIZE:-1mp}"
THREADS="${THREADS:-$DEFAULT_THREADS}"
VTHREADS="${VTHREADS:-1}"
BENCH_REPS="${BENCH_REPS:-1}"
OUT_DIR="${OUT_DIR:-results/raw/quick}"
CSV_DIR="${CSV_DIR:-results/csv}"
GEN_DIR="${GEN_DIR:-results/generated}"
CLEAN_CSV="${CLEAN_CSV:-1}"
SKIP_BUILD="${SKIP_BUILD:-0}"
SKIP_TESTS="${SKIP_TESTS:-0}"
SKIP_WASM="${SKIP_WASM:-0}"
DRY_RUN="${DRY_RUN:-0}"

usage() {
  sed -n '2,/^set -/{/^set -/!p;}' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --size) QUICK_SIZE="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --vthreads) VTHREADS="$2"; shift 2 ;;
    --reps) BENCH_REPS="$2"; shift 2 ;;
    --tier) TIER="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --csv-dir) CSV_DIR="$2"; shift 2 ;;
    --gen-dir) GEN_DIR="$2"; shift 2 ;;
    --clean) CLEAN_CSV=1; shift ;;
    --keep-csv) CLEAN_CSV=0; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --skip-wasm) SKIP_WASM=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "quick.sh: unknown argument: $1" >&2; usage 2 ;;
  esac
done

case "$QUICK_SIZE" in
  tiny)   W=256;  H=256; MP=0.07 ;;
  0.25mp) W=512;  H=512; MP=0.25 ;;
  1mp)    W=1280; H=800; MP=1 ;;
  *) echo "quick.sh: --size must be tiny, 0.25mp, or 1mp (got '$QUICK_SIZE')" >&2; exit 2 ;;
esac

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
    ;;
  portable)
    TIER_RUSTFLAGS="${PORTABLE_RUSTFLAGS:--C target-cpu=x86-64-v3 -C target-feature=+aes,+pclmulqdq,+bmi1,+bmi2,+adx}"
    TIER_ENV=(ZKD_NO_AVX512=1)
    CARGO_EXTRA=(--features no-avx512)
    ;;
  native) TIER_RUSTFLAGS="-C target-cpu=native" ;;
  arm)    TIER_RUSTFLAGS="${ARM_RUSTFLAGS:--C target-cpu=neoverse-n1}" ;;
  arm-generic) TIER_RUSTFLAGS="" ;;
  *) echo "quick.sh: unsupported --tier '$TIER'" >&2; exit 2 ;;
esac

# Respect an exported CARGO_TARGET_DIR.
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
BIN_DIR="$TARGET_DIR/release"
CAM_THREADS=$(( THREADS < 4 ? THREADS : 4 ))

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
CORES_USED=$(( THREADS < CORES_AVAIL ? THREADS : CORES_AVAIL ))
SRC_VERSION="$(bash repro/lib/sysinfo.sh --src-version)"

declare -a CHECK_NAMES=()
declare -a CHECK_STATUS=()
declare -a CHECK_NOTES=()
FAILS=0
SKIPS=0
T_START=$(date +%s)

record() {
  CHECK_NAMES+=("$1")
  CHECK_STATUS+=("$2")
  CHECK_NOTES+=("$3")
  case "$2" in
    PASS) ;;
    SKIP) SKIPS=$((SKIPS + 1)) ;;
    *) FAILS=$((FAILS + 1)) ;;
  esac
}

run_timed() {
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
    "$@" >"$log" 2>&1
  fi
}

echo "=== zkDarkroom quick verification (size=${QUICK_SIZE} ${W}x${H}, tier=${TIER}, threads=${THREADS}, reps=${BENCH_REPS}) ==="
[ "$DRY_RUN" = 1 ] && echo "mode=DRY-RUN"

if [ "$DRY_RUN" = 0 ]; then
  mkdir -p "$OUT_DIR" "$CSV_DIR" "$GEN_DIR"
  if [ "$CLEAN_CSV" = 1 ]; then
    rm -f "$CSV_DIR"/camera.csv "$CSV_DIR"/hops.csv "$CSV_DIR"/e2e.csv \
          "$CSV_DIR"/proofsize.csv "$CSV_DIR"/summary.csv
  fi
  bash repro/lib/sysinfo.sh --tier "$TIER" --rustflags "$TIER_RUSTFLAGS" --out "$OUT_DIR/sysinfo.txt"
fi

# 1. Build release binaries (--locked)
if [ "$SKIP_BUILD" = 0 ]; then
  echo "[1/10] Building release binaries (--locked)..."
  BUILD_T0=$(date +%s)
  if [ "$DRY_RUN" = 1 ]; then
    echo "  [dry-run] cargo build --release --locked -p zkd-engine ${CARGO_EXTRA[*]} --bin bayer_camera_bench --bin develop_bench --bin chain_bench --bin bundle_gen"
    record "build_release_locked" "PASS" "dry-run"
  elif CARGO_TARGET_DIR="$TARGET_DIR" RUSTFLAGS="$TIER_RUSTFLAGS" \
      cargo build --release --locked -p zkd-engine "${CARGO_EXTRA[@]}" \
      --bin bayer_camera_bench --bin develop_bench --bin chain_bench --bin bundle_gen \
      >"$OUT_DIR/build.log" 2>&1; then
    record "build_release_locked" "PASS" "4 binaries ($(( $(date +%s) - BUILD_T0 ))s)"
  else
    record "build_release_locked" "FAIL" "see $OUT_DIR/build.log"
    tail -n 30 "$OUT_DIR/build.log" >&2 || true
  fi
else
  record "build_release_locked" "PASS" "skipped (--skip-build)"
fi

# 2. Hop 0 camera signer (12 MP registered profile, CE and portable AES)
echo "[2/10] Running Bayer camera signer (bayer_camera_bench, 12 MP, CE + no-CE)..."
for aes in ce noce; do
  noce=$([ "$aes" = noce ] && echo 1 || echo 0)
  LOG="$OUT_DIR/camera_12mp_${aes}.log"
  t0=$(date +%s)
  if run_timed "$LOG" env "${TIER_ENV[@]}" \
      CAM_MP=12 CAM_THREADS="$CAM_THREADS" BENCH_REPS="$BENCH_REPS" ZKD_NO_AES_CE="$noce" \
      "$BIN_DIR/bayer_camera_bench"; then
    if [ "$DRY_RUN" = 0 ]; then
      if python3 -I repro/lib/parse_bench.py camera "$LOG" "$CSV_DIR/camera.csv" \
          --variant "$aes" --size-mp 12 --isa "$TIER" \
          --cores "$CAM_THREADS" --threads "$CAM_THREADS" --src-version "$SRC_VERSION"; then
        tot=$(awk -F, '/^total,/{print $3; exit}' "$LOG")
        record "hop0_camera_12mp_${aes}" "PASS" "total=${tot:-?}s ($(( $(date +%s) - t0 ))s)"
      else
        record "hop0_camera_12mp_${aes}" "FAIL" "CSV parse failed ($LOG)"
      fi
    else
      record "hop0_camera_12mp_${aes}" "PASS" "dry-run"
    fi
  else
    record "hop0_camera_12mp_${aes}" "FAIL" "non-zero exit (see $LOG)"
  fi
done

# 3. Hop 1 RAW development (develop_bench)
echo "[3/10] Running Hop 1 RAW development (develop_bench, ${W}x${H})..."
DEV_LOG="$OUT_DIR/develop_${QUICK_SIZE}.log"
t0=$(date +%s)
if run_timed "$DEV_LOG" env "${TIER_ENV[@]}" BENCH_REPS="$BENCH_REPS" \
    "$BIN_DIR/develop_bench" "w=${W}" "h=${H}" "threads=${THREADS}" "crop=0"; then
  if [ "$DRY_RUN" = 0 ]; then
    if python3 -I repro/lib/parse_bench.py develop "$DEV_LOG" "$CSV_DIR/hops.csv" \
        --variant full --size-mp "$MP" --isa "$TIER" \
        --cores "$CORES_USED" --threads "$THREADS" --src-version "$SRC_VERSION"; then
      ps=$(awk '/^run rep=1 /{for(i=1;i<=NF;i++) if($i~/^prove_s=/){print $i; exit}}' "$DEV_LOG")
      vs=$(awk '/^run rep=1 /{for(i=1;i<=NF;i++) if($i~/^verify_s=/){print $i; exit}}' "$DEV_LOG")
      record "hop1_develop_${QUICK_SIZE}" "PASS" "${ps:-prove_s=?} ${vs:-verify_s=?} ($(( $(date +%s) - t0 ))s)"
    else
      record "hop1_develop_${QUICK_SIZE}" "FAIL" "CSV parse failed ($DEV_LOG)"
    fi
  else
    record "hop1_develop_${QUICK_SIZE}" "PASS" "dry-run"
  fi
else
  record "hop1_develop_${QUICK_SIZE}" "FAIL" "non-zero exit (see $DEV_LOG)"
fi

# 4. End-to-end 3-hop chain (chain_bench)
echo "[4/10] Running 3-hop chain (chain_bench, ${W}x${H}, Hop 3 requantizes to q=75)..."
CH_LOG="$OUT_DIR/chain_${QUICK_SIZE}.log"
t0=$(date +%s)
if run_timed "$CH_LOG" env "${TIER_ENV[@]}" \
    "$BIN_DIR/chain_bench" "w=${W}" "h=${H}" "threads=${THREADS}" "vthreads=${VTHREADS}" "reps=${BENCH_REPS}" \
    "hop3=requant" "q=75"; then
  if [ "$DRY_RUN" = 0 ]; then
    if python3 -I repro/lib/parse_bench.py chain "$CH_LOG" "$CSV_DIR/e2e.csv" \
        --proofsize-csv "$CSV_DIR/proofsize.csv" \
        --variant star --size-mp "$MP" --isa "$TIER" \
        --cores "$CORES_USED" --threads "$THREADS" --rep 1 --src-version "$SRC_VERSION"; then
      ps=$(awk '/^prove_chain_s=/{print $1; exit}' "$CH_LOG")
      vs=$(awk '/^RESULT /{for(i=1;i<=NF;i++) if($i~/^verify_s=/){print $i; exit}}' "$CH_LOG")
      pb=$(awk '/^size /{for(i=1;i<=NF;i++) if($i~/^total=/) print $i; exit}' "$CH_LOG")
      record "e2e_chain_${QUICK_SIZE}" "PASS" "${ps:-?} ${vs:-?} proof_${pb:-?} ($(( $(date +%s) - t0 ))s)"
    else
      record "e2e_chain_${QUICK_SIZE}" "FAIL" "CSV parse failed ($CH_LOG)"
    fi
  else
    record "e2e_chain_${QUICK_SIZE}" "PASS" "dry-run"
  fi
else
  record "e2e_chain_${QUICK_SIZE}" "FAIL" "non-zero exit (see $CH_LOG)"
fi

# 5-6. Rejection and zero-knowledge tests. Both groups are single unit tests of the engine
# library, selected by exact name: tampered or forged inputs must be rejected (one Bayer limb or
# signature bit, a hop header, a swapped hand-off witness, a dropped hop, a shifted quantized
# coefficient, a remainder outside its interval, a non-canonical JPEG entropy segment, ...), and
# the transcripts of masked proofs must not depend on the witness (statistical tests).
NEG_TESTS=(
  mldsa::tests::mldsa65_flipped_bit_in_msg_ctx_sig_or_pk_rejected
  bayer_signer::tests::bayer_msg_canonical_encoding_and_rejections
  multihop::tests::three_hop_chain_64x48_star_tail
  hop2_proof::tests::hop2_rejects_inadmissible_inputs
  hop2_div::tests::downscale_rejects_out_of_range_output
  hop2_div::tests::hop2_div_admissibility_remainder_tamper_and_profile_sizes
  hop3_proof::tests::hop3_rejects_noncanonical_jpeg_encodings
  dct_proof::tests::dct_negative_tests_coeff_rem_top_plane_and_quality
  develop_proof::tests::develop_rejects_inadmissible_descriptors
  fold::tests::tampering_every_proof_field_fails_verify_or_next_witness
  fold::tests::zk_terminal_tamper_rejection
  scq::tests::delegated_q_matches_direct_and_rejects_tampering
  e2e::tests::rejects_single_changed_output_pixel
  e2e::tests::rejects_tampered_sumcheck_opening_and_claimed_values
  gkr_logup::tests::gkr_zk_rejects_tampered_masks_and_wire
)
ZK_TESTS=(
  fold::tests::zk_terminal_ks_chi2_witness_invariance
  fold::tests::zk_level2_transcript_ks_chi2_witness_invariance
  signer::fast_tests::camera_blinding_statistical_indistinguishability_black_vs_one_pixel
  gkr_logup::tests::gkr_zk_transcript_distribution_is_witness_independent
)
run_cargo_tests() {
  # run_cargo_tests LOG NAME... : run the named engine unit tests under the quick-mode build flags.
  local log="$1"; shift
  CARGO_TARGET_DIR="$TARGET_DIR" RUSTFLAGS="$TIER_RUSTFLAGS" \
    cargo test --profile ci --locked -p zkd-engine "${CARGO_EXTRA[@]}" --lib \
    -- --exact --test-threads="$CAM_THREADS" "$@" >"$log" 2>&1
}
echo "[5/10] Building unit tests and running the rejection tests (${#NEG_TESTS[@]} tests)..."
t0=$(date +%s)
if [ "$SKIP_TESTS" = 1 ]; then
  record "negative_tests" "SKIP" "disabled by --skip-tests"
elif [ "$DRY_RUN" = 1 ]; then
  echo "  [dry-run] cargo test --profile ci --locked -p zkd-engine --lib -- --exact ${NEG_TESTS[*]}"
  record "negative_tests" "PASS" "dry-run"
elif run_cargo_tests "$OUT_DIR/negative_tests.log" "${NEG_TESTS[@]}"; then
  record "negative_tests" "PASS" "$(grep -E '^test result' "$OUT_DIR/negative_tests.log" | sed 's/test result: ok. //; s/; 0 failed.*//') ($(( $(date +%s) - t0 ))s)"
else
  record "negative_tests" "FAIL" "see $OUT_DIR/negative_tests.log"
  grep -E '^test .*FAILED|^error' "$OUT_DIR/negative_tests.log" >&2 || true
fi
echo "[6/10] Running the zero-knowledge statistical tests (${#ZK_TESTS[@]} tests)..."
t0=$(date +%s)
if [ "$SKIP_TESTS" = 1 ]; then
  record "zk_smoke_tests" "SKIP" "disabled by --skip-tests"
elif [ "$DRY_RUN" = 1 ]; then
  echo "  [dry-run] cargo test --profile ci --locked -p zkd-engine --lib -- --exact ${ZK_TESTS[*]}"
  record "zk_smoke_tests" "PASS" "dry-run"
elif run_cargo_tests "$OUT_DIR/zk_tests.log" "${ZK_TESTS[@]}"; then
  record "zk_smoke_tests" "PASS" "$(grep -E '^test result' "$OUT_DIR/zk_tests.log" | sed 's/test result: ok. //; s/; 0 failed.*//') ($(( $(date +%s) - t0 ))s)"
else
  record "zk_smoke_tests" "FAIL" "see $OUT_DIR/zk_tests.log"
  grep -E '^test .*FAILED|^error' "$OUT_DIR/zk_tests.log" >&2 || true
fi

# 7. WebAssembly verifier in Node: build verifier-wasm (SIMD128), prove a 1 MP chain bundle with
# the native tools, verify it in one thread and in a worker pool, and check that a bundle with one
# flipped byte is rejected. The step is skipped, with the reason, when a tool is missing.
echo "[7/10] WebAssembly verifier in Node (verifier-wasm, ${W}x${H} bundle)..."
WASM_SKIP=""
if [ "$SKIP_WASM" = 1 ]; then
  WASM_SKIP="disabled by --skip-wasm"
elif ! command -v node >/dev/null 2>&1; then
  WASM_SKIP="node not found"
elif [ "$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)" -lt 18 ]; then
  WASM_SKIP="node >= 18 required (found $(node --version 2>/dev/null))"
elif ! command -v "${CC_wasm32_unknown_unknown:-clang}" >/dev/null 2>&1; then
  WASM_SKIP="${CC_wasm32_unknown_unknown:-clang} not found (needed to compile the vendored C for wasm32)"
elif ! command -v "${AR_wasm32_unknown_unknown:-ar}" >/dev/null 2>&1; then
  WASM_SKIP="${AR_wasm32_unknown_unknown:-ar} not found"
elif ! echo 'int x;' | "${CC_wasm32_unknown_unknown:-clang}" --target=wasm32-unknown-unknown -x c -c -o /dev/null - >/dev/null 2>&1; then
  WASM_SKIP="${CC_wasm32_unknown_unknown:-clang} cannot target wasm32"
elif ! command -v rustup >/dev/null 2>&1 && [ ! -d "$(rustc --print sysroot 2>/dev/null)/lib/rustlib/wasm32-unknown-unknown" ]; then
  WASM_SKIP="Rust target wasm32-unknown-unknown is not installed"
fi
WASM_FILE="$TARGET_DIR/wasm32-unknown-unknown/release/verifier_wasm.wasm"
BUNDLE="$OUT_DIR/bundle.bin"
if [ "$DRY_RUN" = 1 ] && [ "$SKIP_WASM" != 1 ]; then
  echo "  [dry-run] cargo build --release --locked --target wasm32-unknown-unknown -p verifier-wasm; bundle_gen; node repro/wasm/verify.mjs; node repro/wasm/verify_parallel.mjs"
  for n in wasm_build wasm_verify_1thread wasm_verify_workers wasm_rejects_tampered; do record "$n" "PASS" "dry-run"; done
elif [ -n "$WASM_SKIP" ]; then
  for n in wasm_build wasm_verify_1thread wasm_verify_workers wasm_rejects_tampered; do
    record "$n" "SKIP" "$WASM_SKIP"
  done
else
  t0=$(date +%s)
  if CARGO_TARGET_DIR="$TARGET_DIR" RUSTFLAGS="-C target-feature=+simd128" \
      cargo build --release --locked --target wasm32-unknown-unknown -p verifier-wasm \
      >"$OUT_DIR/wasm_build.log" 2>&1 && [ -f "$WASM_FILE" ] \
    && env "${TIER_ENV[@]}" "$BIN_DIR/bundle_gen" "$BUNDLE" "$W" "$H" hop3=requant q=75 \
      >"$OUT_DIR/bundle_gen.log" 2>&1; then
    record "wasm_build" "PASS" "verifier_wasm.wasm + $(wc -c <"$BUNDLE") B bundle ($(( $(date +%s) - t0 ))s)"
    t0=$(date +%s)
    if node repro/wasm/verify.mjs "$WASM_FILE" "$BUNDLE" 1 >"$OUT_DIR/wasm_verify.log" 2>&1 \
        && grep -q '^result=accept' "$OUT_DIR/wasm_verify.log"; then
      record "wasm_verify_1thread" "PASS" "$(grep -o 'median_ms=[0-9.]*' "$OUT_DIR/wasm_verify.log" | head -1) ($(( $(date +%s) - t0 ))s)"
    else
      record "wasm_verify_1thread" "FAIL" "see $OUT_DIR/wasm_verify.log"
    fi
    t0=$(date +%s)
    if node repro/wasm/verify_parallel.mjs "$WASM_FILE" "$BUNDLE" 1 --workers=1,"$CAM_THREADS" \
        >"$OUT_DIR/wasm_parallel.log" 2>&1 && ! grep -q 'result=reject' "$OUT_DIR/wasm_parallel.log" \
        && grep -q "workers=$CAM_THREADS .*result=accept" "$OUT_DIR/wasm_parallel.log"; then
      record "wasm_verify_workers" "PASS" "workers 1,$CAM_THREADS accept, same decision as 1 thread ($(( $(date +%s) - t0 ))s)"
    else
      record "wasm_verify_workers" "FAIL" "see $OUT_DIR/wasm_parallel.log"
    fi
    # Flip one byte in the middle of the bundle; the verifier must not accept it.
    python3 -I -c 'import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[len(b) // 2] ^= 1
open(sys.argv[2], "wb").write(b)' "$BUNDLE" "$OUT_DIR/bundle_tampered.bin"
    if node repro/wasm/verify.mjs "$WASM_FILE" "$OUT_DIR/bundle_tampered.bin" 1 >"$OUT_DIR/wasm_tampered.log" 2>&1; then
      record "wasm_rejects_tampered" "FAIL" "tampered bundle was accepted"
    elif grep -q '^result=reject' "$OUT_DIR/wasm_tampered.log"; then
      record "wasm_rejects_tampered" "PASS" "flipped byte rejected"
    else
      record "wasm_rejects_tampered" "FAIL" "no rejection decision (see $OUT_DIR/wasm_tampered.log)"
    fi
  else
    record "wasm_build" "FAIL" "see $OUT_DIR/wasm_build.log and $OUT_DIR/bundle_gen.log"
    for n in wasm_verify_1thread wasm_verify_workers wasm_rejects_tampered; do record "$n" "SKIP" "wasm build failed"; done
    tail -n 15 "$OUT_DIR/wasm_build.log" >&2 || true
  fi
fi

# 8. Aggregate CSVs
echo "[8/10] Aggregating CSV results (collect_results.py)..."
if [ "$DRY_RUN" = 1 ]; then
  echo "  [dry-run] python3 -I repro/collect_results.py --csv-dir $CSV_DIR --out $CSV_DIR/summary.csv"
  record "collect_results" "PASS" "dry-run"
elif python3 -I repro/collect_results.py --csv-dir "$CSV_DIR" --out "$CSV_DIR/summary.csv" \
    >"$OUT_DIR/collect.log" 2>&1; then
  record "collect_results" "PASS" "$(tail -n 1 "$OUT_DIR/collect.log")"
else
  record "collect_results" "FAIL" "see $OUT_DIR/collect.log"
fi

# 9. Generate paper numbers (non-strict: quick run does not cover 12/30 MP editor rows)
echo "[9/10] Generating paper numbers (make_paper_numbers.py)..."
if [ "$DRY_RUN" = 1 ]; then
  echo "  [dry-run] python3 -I repro/make_paper_numbers.py --csv-dir $CSV_DIR --out $GEN_DIR/numbers.tex"
  record "make_paper_numbers" "PASS" "dry-run"
elif python3 -I repro/make_paper_numbers.py --csv-dir "$CSV_DIR" --out "$GEN_DIR/numbers.tex" \
    >"$OUT_DIR/numbers.log" 2>&1; then
  record "make_paper_numbers" "PASS" "$(grep -E '^wrote ' "$OUT_DIR/numbers.log" | tail -n 1 || echo "$GEN_DIR/numbers.tex")"
else
  record "make_paper_numbers" "FAIL" "see $OUT_DIR/numbers.log"
fi

# 10. Byte-exact invariants against the frozen reference. Quick mode runs at reduced size on
# arbitrary hardware, so only proof, commitment and digest bytes are compared (no timings,
# no memory); statements that exist only at 12/30 MP in the reference are not compared.
echo "[10/10] Checking byte-exact sizes against results/reference (check_expected.py --exact-only)..."
if [ "$DRY_RUN" = 1 ]; then
  echo "  [dry-run] python3 -I repro/check_expected.py --exact-only --csv-dir $CSV_DIR --ref-dir results/reference"
  record "check_expected_exact" "PASS" "dry-run"
elif python3 -I repro/check_expected.py --exact-only --verbose --csv-dir "$CSV_DIR" \
    --ref-dir results/reference --tolerances results/expected/tolerances.toml \
    >"$OUT_DIR/check_expected.log" 2>&1; then
  record "check_expected_exact" "PASS" "$(tail -n 1 "$OUT_DIR/check_expected.log" | sed 's/^OVERALL: PASS //')"
else
  record "check_expected_exact" "FAIL" "see $OUT_DIR/check_expected.log"
  grep -E '^FAIL|^OVERALL' "$OUT_DIR/check_expected.log" >&2 || true
fi

echo ""
echo "================ zkDarkroom QUICK SUMMARY ================"
printf "%-28s %-6s %s\n" "CHECK" "STATUS" "DETAILS"
printf "%-28s %-6s %s\n" "----------------------------" "------" "----------------------------------------"
for i in "${!CHECK_NAMES[@]}"; do
  printf "%-28s %-6s %s\n" "${CHECK_NAMES[$i]}" "${CHECK_STATUS[$i]}" "${CHECK_NOTES[$i]}"
done
echo "=========================================================="
echo "wall time: $(( $(date +%s) - T_START )) s"
if [ "$FAILS" -eq 0 ]; then
  echo "OVERALL: PASS ($(( ${#CHECK_NAMES[@]} - SKIPS )) checks passed, $SKIPS skipped)"
  exit 0
else
  echo "OVERALL: FAIL ($FAILS of ${#CHECK_NAMES[@]} checks failed)"
  exit 1
fi
