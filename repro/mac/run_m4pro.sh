#!/usr/bin/env bash
# Headless Apple Silicon (M4 Pro, macOS) benchmark runner for zkDarkroom.
#
# Written for macOS's stock bash 3.2 (no bash 4+ syntax, no GNU-only utilities).
# Runs:
#   1. Provenance capture into results/mac/<stamp>/env.txt
#   2. Release build (--locked) with target-cpu=apple-m4 (fallback: apple-m3, native)
#   3. Correctness gate: golden-digest tests (--profile ci --locked); aborts on failure
#   4. Headline 3-hop chain at 12 MP and 30 MP with 8 threads and 10 threads (P-cores),
#      medians of 5 after 1 warm-up, with peak memory via /usr/bin/time -l and Mach task_info,
#      including native 1-thread verification of every produced bundle
#   5. Core scaling at 12 MP with 1, 2, 4, 8 threads (3 timed reps after 1 warm-up)
#   6. WebAssembly SIMD128 verification in Node (if node >= 18 is on PATH; skipped otherwise)
#   7. CSV import (platform=apple-m4pro, variant=measured), summary.csv, and DONE marker
#
# Resumable: by default resumes the latest incomplete results/mac/<stamp> directory and skips
# any run whose stdout log is already complete. Pass --fresh (or MAC_FRESH=1) to start a new
# timestamped directory, or --stamp <stamp> to target a specific directory.
#
# Usage:
#   bash repro/mac/run_m4pro.sh [--stamp STAMP] [--fresh] [--reps N] [--scale-reps N]
#                               [--skip-wasm] [--dry-run]
set -euo pipefail

# Ensure cargo/rustup and Homebrew tools are visible under non-interactive SSH.
export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

STAMP="${MAC_STAMP:-}"
FRESH="${MAC_FRESH:-0}"
HEADLINE_REPS="${HEADLINE_REPS:-5}"
SCALE_REPS="${SCALE_REPS:-3}"
WASM_REPS="${WASM_REPS:-3}"
SKIP_WASM="${SKIP_WASM:-0}"
DRY_RUN="${DRY_RUN:-0}"

while [ $# -gt 0 ]; do
  case "$1" in
    --stamp) STAMP="$2"; shift 2 ;;
    --fresh) FRESH=1; shift ;;
    --reps) HEADLINE_REPS="$2"; shift 2 ;;
    --scale-reps) SCALE_REPS="$2"; shift 2 ;;
    --wasm-reps) WASM_REPS="$2"; shift 2 ;;
    --skip-wasm) SKIP_WASM=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "run_m4pro.sh: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

# Auto-resume latest incomplete stamp directory unless --fresh or --stamp was given.
if [ -z "$STAMP" ] && [ "$FRESH" = "0" ] && [ -d results/mac ]; then
  latest_incomplete=""
  for d in results/mac/*; do
    if [ -d "$d" ] && [ ! -f "$d/DONE" ]; then
      latest_incomplete="$(basename "$d")"
    fi
  done
  if [ -n "$latest_incomplete" ]; then
    STAMP="$latest_incomplete"
    echo "[resume] resuming incomplete run results/mac/$STAMP"
  fi
fi

if [ -z "$STAMP" ]; then
  STAMP="$(date -u +%Y%m%d-%H%M%S)"
fi

OUT_DIR="results/mac/$STAMP"
CHAIN_DIR="$OUT_DIR/chain"
SCALE_DIR="$OUT_DIR/scaling"
WASM_DIR="$OUT_DIR/wasm"
CSV_DIR="$OUT_DIR/csv"

# Detect P-core count (8 or 10 on M4 Pro; fall back cleanly if another Mac runs this).
P_CORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu 2>/dev/null || echo 10)"
E_CORES="$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo 0)"
if [ "$P_CORES" -lt 8 ]; then
  TH_HIGH="$P_CORES"
else
  TH_HIGH="$P_CORES"
fi
# Headline thread counts: 8 (matching Linux 8-core comparisons) and 10 (M4 Pro P-cores, or P_CORES).
if [ "$TH_HIGH" = "8" ]; then
  HEADLINE_THREADS="8"
else
  HEADLINE_THREADS="8 $TH_HIGH"
fi

TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
BIN_DIR="$TARGET_DIR/release"

# Pick the best RUSTFLAGS accepted by rustc: apple-m4 -> apple-m3 -> native.
pick_rustflags() {
  local tmp_dir tmp_bin tmp_err cpu known
  tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/zkd-cpu.XXXXXX")"
  tmp_bin="$tmp_dir/probe"
  tmp_err="$tmp_dir/err"
  known="$(rustc --print target-cpus 2>/dev/null || true)"
  for cpu in apple-m4 apple-m3 native; do
    if [ "$cpu" != "native" ] && ! printf '%s\n' "$known" | grep -qw "$cpu"; then
      continue
    fi
    if printf 'fn main() {}\n' | rustc -C "target-cpu=$cpu" --crate-type bin -o "$tmp_bin" - >/dev/null 2>"$tmp_err"; then
      if ! grep -qi 'not a recognized processor' "$tmp_err"; then
        rm -rf "$tmp_dir"
        printf '%s' "-C target-cpu=$cpu"
        return 0
      fi
    fi
  done
  rm -rf "$tmp_dir"
  printf '%s' ""
}

CAFFEINATE_CMD=""
if command -v caffeinate >/dev/null 2>&1; then
  CAFFEINATE_CMD="caffeinate -dimsu"
fi

run_timed_cmd() {
  # Usage: run_timed_cmd STDOUT_FILE TIME_FILE cmd args...
  local out_file="$1"
  local time_file="$2"
  shift 2
  if [ "$DRY_RUN" = "1" ]; then
    echo "  [dry-run] $CAFFEINATE_CMD /usr/bin/time -l $* >$out_file 2>$time_file"
    return 0
  fi
  local tmp_out="${out_file}.tmp"
  local tmp_time="${time_file}.tmp"
  rm -f "$tmp_out" "$tmp_time"
  local rc=0
  # The machine may have other users: record the load and thermal state around every run.
  { echo "before $(date -u +%Y-%m-%dT%H:%M:%SZ) loadavg=$(sysctl -n vm.loadavg)"; pmset -g therm 2>/dev/null | tr '\n' ' '; echo; } >"${out_file}.load" 2>/dev/null || true
  if [ -n "$CAFFEINATE_CMD" ]; then
    caffeinate -dimsu /usr/bin/time -l "$@" >"$tmp_out" 2>"$tmp_time" || rc=$?
  else
    /usr/bin/time -l "$@" >"$tmp_out" 2>"$tmp_time" || rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    mv -f "$tmp_out" "${out_file}.failed" 2>/dev/null || true
    mv -f "$tmp_time" "${time_file}.failed" 2>/dev/null || true
    return "$rc"
  fi
  echo "after $(date -u +%Y-%m-%dT%H:%M:%SZ) loadavg=$(sysctl -n vm.loadavg)" >>"${out_file}.load" 2>/dev/null || true
  mv -f "$tmp_out" "$out_file"
  mv -f "$tmp_time" "$time_file"
  return 0
}

chain_log_complete() {
  local f="$1"
  [ -f "$f" ] && grep -q '^RESULT .*verify_s=' "$f" && grep -q '^vm_hwm_kib=' "$f"
}

print_estimate() {
  echo "=== zkDarkroom Apple Silicon Benchmark Matrix ==="
  echo "Output directory : $OUT_DIR"
  echo "Detected cores   : P-cores=$P_CORES E-cores=$E_CORES (headline threads: $HEADLINE_THREADS)"
  echo "Repetitions      : headline=$HEADLINE_REPS (+1 warm-up), scaling=$SCALE_REPS (+1 warm-up), wasm=$WASM_REPS"
  echo "Estimated wall time on Apple M4 Pro (10 P-cores, 14-core CPU):"
  echo "  1. Release build (--locked)                         : ~2 min"
  echo "  2. Correctness gate (golden-digest + memtrace tests): ~2 min"
  echo "  3. Headline 12 MP (8T + ${TH_HIGH}T, ${HEADLINE_REPS}+1 reps, 1T verify) : ~2 min"
  echo "  4. Headline 30 MP (8T + ${TH_HIGH}T, ${HEADLINE_REPS}+1 reps, 1T verify) : ~5 min"
  echo "  5. Core scaling 12 MP (1/2/4/8T, ${SCALE_REPS}+1 reps)          : ~8 min"
  if [ "$SKIP_WASM" = "0" ] && command -v node >/dev/null 2>&1; then
    echo "  6. Wasm SIMD128 Node verify (12 MP + 30 MP)         : ~5 min"
    echo "  Total estimated time                                : ~24 min"
  else
    echo "  6. Wasm SIMD128 Node verify                         : skipped (node not found or --skip-wasm)"
    echo "  Total estimated time                                : ~19 min"
  fi
  echo "================================================="
}

T_START="$(date +%s)"
print_estimate

if [ "$DRY_RUN" = "0" ]; then
  mkdir -p "$OUT_DIR" "$CHAIN_DIR" "$SCALE_DIR" "$WASM_DIR" "$CSV_DIR"
fi

MAC_RUSTFLAGS="$(pick_rustflags)"
SRC_VERSION="$(bash repro/lib/sysinfo.sh --src-version)"

# 1. Provenance
echo "[1/6] Recording provenance -> $OUT_DIR/env.txt"
if [ "$DRY_RUN" = "0" ]; then
  {
    echo "# zkDarkroom macOS benchmark provenance"
    echo "timestamp_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "src_version: $SRC_VERSION"
    echo "rustflags: ${MAC_RUSTFLAGS:-<default>}"
    echo "uname: $(uname -s) $(uname -r) $(uname -m)"
    echo "sw_vers:"
    sw_vers 2>/dev/null | sed 's/^/  /' || echo "  unavailable"
    echo "sysctl:"
    for k in machdep.cpu.brand_string hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu hw.physicalcpu hw.logicalcpu hw.memsize; do
      val="$(sysctl -n "$k" 2>/dev/null || echo unavailable)"
      echo "  $k: $val"
    done
    echo "rustc_Vv:"
    rustc -Vv 2>/dev/null | sed 's/^/  /' || echo "  unavailable"
    echo "clang_version:"
    clang --version 2>/dev/null | head -n 2 | sed 's/^/  /' || echo "  unavailable"
    if command -v node >/dev/null 2>&1; then
      echo "node_version: $(node --version 2>/dev/null || echo unavailable)"
    else
      echo "node_version: unavailable"
    fi
    echo "pmset_g:"
    pmset -g 2>/dev/null | sed 's/^/  /' || echo "  unavailable"
    echo "pmset_therm_start:"
    pmset -g therm 2>/dev/null | sed 's/^/  /' || echo "  unavailable"
  } >"$OUT_DIR/env.txt"
fi
echo "  selected RUSTFLAGS: ${MAC_RUSTFLAGS:-<default>}"

# 2. Build release binaries
echo "[2/6] Building release workspace (--locked)..."
t0="$(date +%s)"
if [ "$DRY_RUN" = "1" ]; then
  echo "  [dry-run] RUSTFLAGS=\"$MAC_RUSTFLAGS\" cargo build --release --locked"
else
  if ! RUSTFLAGS="$MAC_RUSTFLAGS" cargo build --release --locked >"$OUT_DIR/build.log" 2>&1; then
    echo "run_m4pro.sh: release build failed (see $OUT_DIR/build.log)" >&2
    tail -n 40 "$OUT_DIR/build.log" >&2 || true
    exit 1
  fi
fi
echo "  build ok ($(( $(date +%s) - t0 )) s)"

# 3. Correctness gate: golden-digest tests + Mach procmem sanity check
echo "[3/6] Running golden-digest correctness gate (--profile ci --locked)..."
t0="$(date +%s)"
if [ "$DRY_RUN" = "1" ]; then
  echo "  [dry-run] RUSTFLAGS=\"$MAC_RUSTFLAGS\" cargo test --profile ci --locked -p zkd-engine --lib -- --exact <golden tests>"
elif [ -f "$OUT_DIR/gate.ok" ]; then
  echo "  [resume] gate already passed ($OUT_DIR/gate.ok)"
else
  GATE_TESTS="multihop::tests::chain_golden_digest develop_proof::hop1_tests::hop1_proof_256x192_golden_digest develop_proof::tests::develop_proof_256x192_golden_digest compress::tests::golden_compressed_crop_proof_digests fold::tests::non_zk_fold_golden_digests_unchanged profile::tests::registered_profile_digests_golden memtrace::tests::allocator_view_and_procmem_report_memory"
  if [ "$(uname -m)" = "arm64" ] || [ "$(uname -m)" = "aarch64" ]; then
    if [ "${ZKD_MLDSA_REF:-0}" != "1" ]; then
      GATE_TESTS="$GATE_TESTS mldsa::tests::mldsa65_neon_matches_ref_differential"
    fi
  fi
  # shellcheck disable=SC2086
  if ! RUSTFLAGS="$MAC_RUSTFLAGS" cargo test --profile ci --locked -p zkd-engine --lib -- --exact $GATE_TESTS \
      >"$OUT_DIR/gate.log" 2>&1; then
    echo "run_m4pro.sh: CORRECTNESS GATE FAILED (see $OUT_DIR/gate.log)" >&2
    tail -n 40 "$OUT_DIR/gate.log" >&2 || true
    exit 1
  fi
  date -u +%Y-%m-%dT%H:%M:%SZ >"$OUT_DIR/gate.ok"
fi
echo "  gate ok ($(( $(date +%s) - t0 )) s)"

# Helper to run a list of chain_bench items in a run directory with summary.csv compatible with
# repro/lib/import_runs.py (item-NNN-rep-RRR.stdout + .time, plus item-NNN-warmup.stdout).
run_chain_item() {
  # Usage: run_chain_item RUN_DIR ITEM_IDX REPS ITEM_ARGS_STR
  local rdir="$1"
  local idx="$2"
  local reps="$3"
  local item_str="$4"
  local idx3
  idx3="$(printf '%03d' "$idx")"

  # Warm-up (skipped if all timed reps are already complete).
  local all_done=1
  local r=1
  while [ "$r" -le "$reps" ]; do
    local r3
    r3="$(printf '%03d' "$r")"
    if ! chain_log_complete "$rdir/item-${idx3}-rep-${r3}.stdout"; then
      all_done=0
      break
    fi
    r=$((r + 1))
  done

  if [ "$all_done" = "1" ] && [ "$DRY_RUN" = "0" ]; then
    echo "  [resume] item-$idx3 ($item_str): all $reps reps complete, skipping"
    return 0
  fi

  local wout="$rdir/item-${idx3}-warmup.stdout"
  local wtime="$rdir/item-${idx3}-warmup.time"
  if [ "$DRY_RUN" = "1" ] || ! chain_log_complete "$wout"; then
    local wt0
    wt0="$(date +%s)"
    # shellcheck disable=SC2086
    if ! run_timed_cmd "$wout" "$wtime" "$BIN_DIR/chain_bench" $item_str; then
      echo "run_m4pro.sh: warm-up failed for item-$idx3 ($item_str)" >&2
      exit 1
    fi
    echo "  item-$idx3 warmup ok ($(( $(date +%s) - wt0 )) s) [$item_str]"
  fi

  r=1
  while [ "$r" -le "$reps" ]; do
    local r3
    r3="$(printf '%03d' "$r")"
    local sout="$rdir/item-${idx3}-rep-${r3}.stdout"
    local stime="$rdir/item-${idx3}-rep-${r3}.time"
    if [ "$DRY_RUN" = "0" ] && chain_log_complete "$sout"; then
      echo "  [resume] item-$idx3 rep $r/$reps already complete"
    else
      local rt0
      rt0="$(date +%s)"
      # shellcheck disable=SC2086
      if ! run_timed_cmd "$sout" "$stime" "$BIN_DIR/chain_bench" $item_str; then
        echo "run_m4pro.sh: FAILED item-$idx3 rep $r ($item_str)" >&2
        exit 1
      fi
      local ps vs
      ps="$(awk -F= '/^prove_chain_s=/{split($2,a," "); print a[1]; exit}' "$sout" 2>/dev/null || echo "?")"
      vs="$(awk '/^RESULT /{for(i=1;i<=NF;i++) if($i~/^verify_s=/){sub(/^verify_s=/,"",$i); print $i; exit}}' "$sout" 2>/dev/null || echo "?")"
      printf '  item-%s rep %d/%d ok (%d s) prove=%ss verify=%ss [%s]\n' \
        "$idx3" "$r" "$reps" "$(( $(date +%s) - rt0 ))" "$ps" "$vs" "$item_str"
    fi
    r=$((r + 1))
  done
}

# 4. Headline 3-hop chain (12 MP and 30 MP, 8 threads and P_CORES threads, 1T verify)
echo "[4/6] Running headline 3-hop chain matrix..."
if [ "$DRY_RUN" = "0" ]; then
  printf 'item\n' >"$CHAIN_DIR/summary.csv"
fi
item_idx=0
for sz in 12 30; do
  if [ "$sz" = "12" ]; then
    W=4000; H=3000; BOX="hop1_box=1360,1024,1264,944"
  else
    W=6000; H=5000; BOX="hop1_box=2048,1712,1904,1584"
  fi
  for th in $HEADLINE_THREADS; do
    item_idx=$((item_idx + 1))
    ITEM_ARGS="w=${W} h=${H} threads=${th} vthreads=1 reps=1 hop3=requant q=75 ${BOX}"
    if [ "$DRY_RUN" = "0" ]; then
      printf '%s\n' "$ITEM_ARGS" >>"$CHAIN_DIR/summary.csv"
    fi
    run_chain_item "$CHAIN_DIR" "$item_idx" "$HEADLINE_REPS" "$ITEM_ARGS"
  done
done

# 5. Core scaling at 12 MP (1, 2, 4, 8 threads, 3 reps)
echo "[5/6] Running 12 MP core-scaling sweep (1/2/4/8 threads, $SCALE_REPS reps)..."
if [ "$DRY_RUN" = "0" ]; then
  printf 'item\n' >"$SCALE_DIR/summary.csv"
fi
scale_idx=0
for th in 1 2 4 8; do
  scale_idx=$((scale_idx + 1))
  ITEM_ARGS="w=4000 h=3000 threads=${th} vthreads=1 reps=1 hop3=requant q=75 hop1_box=1360,1024,1264,944"
  if [ "$DRY_RUN" = "0" ]; then
    printf '%s\n' "$ITEM_ARGS" >>"$SCALE_DIR/summary.csv"
  fi
  run_chain_item "$SCALE_DIR" "$scale_idx" "$SCALE_REPS" "$ITEM_ARGS"
done

# 6. WebAssembly SIMD128 verification in Node (optional: skipped cleanly if node/clang/wasm32 absent)
echo "[6/6] WebAssembly SIMD128 Node verification..."
# Apple Clang lacks the wasm32 target; auto-discover Homebrew LLVM if installed.
if [ -z "${CC_wasm32_unknown_unknown:-}" ]; then
  if ! echo 'int x;' | clang --target=wasm32-unknown-unknown -x c -c -o /dev/null - >/dev/null 2>&1; then
    for cand in /opt/homebrew/opt/llvm/bin/clang /usr/local/opt/llvm/bin/clang; do
      if [ -x "$cand" ] && echo 'int x;' | "$cand" --target=wasm32-unknown-unknown -x c -c -o /dev/null - >/dev/null 2>&1; then
        export CC_wasm32_unknown_unknown="$cand"
        if [ -z "${AR_wasm32_unknown_unknown:-}" ] && [ -x "$(dirname "$cand")/llvm-ar" ]; then
          export AR_wasm32_unknown_unknown="$(dirname "$cand")/llvm-ar"
        fi
        break
      fi
    done
  fi
fi
WASM_SKIP_REASON=""
if [ "$SKIP_WASM" = "1" ]; then
  WASM_SKIP_REASON="disabled by --skip-wasm"
elif ! command -v node >/dev/null 2>&1; then
  WASM_SKIP_REASON="node not found on PATH"
elif [ "$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)" -lt 18 ]; then
  WASM_SKIP_REASON="node >= 18 required (found $(node --version 2>/dev/null || echo unknown))"
elif ! command -v "${CC_wasm32_unknown_unknown:-clang}" >/dev/null 2>&1; then
  WASM_SKIP_REASON="${CC_wasm32_unknown_unknown:-clang} not found"
elif ! echo 'int x;' | "${CC_wasm32_unknown_unknown:-clang}" --target=wasm32-unknown-unknown -x c -c -o /dev/null - >/dev/null 2>&1; then
  WASM_SKIP_REASON="${CC_wasm32_unknown_unknown:-clang} cannot target wasm32-unknown-unknown (Apple Clang lacks wasm32 backend; install Homebrew llvm and export CC_wasm32_unknown_unknown)"
elif [ ! -d "$(rustc --print sysroot 2>/dev/null)/lib/rustlib/wasm32-unknown-unknown" ]; then
  WASM_SKIP_REASON="Rust target wasm32-unknown-unknown is not installed"
fi

WASM_FILE="$TARGET_DIR/wasm32-unknown-unknown/release/verifier_wasm.wasm"
if [ -n "$WASM_SKIP_REASON" ]; then
  echo "  [skip] Wasm verification skipped: $WASM_SKIP_REASON"
  if [ "$DRY_RUN" = "0" ]; then
    printf '%s\n' "$WASM_SKIP_REASON" >"$WASM_DIR/SKIPPED.txt"
  fi
elif [ "$DRY_RUN" = "1" ]; then
  echo "  [dry-run] RUSTFLAGS=\"-C target-feature=+simd128\" cargo build --release --locked --target wasm32-unknown-unknown -p verifier-wasm"
  echo "  [dry-run] bundle_gen + node repro/wasm/verify.mjs + node repro/wasm/verify_parallel.mjs (12 MP and 30 MP)"
else
  if [ ! -f "$WASM_FILE" ]; then
    echo "  building verifier-wasm (simd128)..."
    if ! RUSTFLAGS="-C target-feature=+simd128" \
        cargo build --release --locked --target wasm32-unknown-unknown -p verifier-wasm \
        >"$WASM_DIR/wasm_build.log" 2>&1; then
      echo "  [warn] verifier-wasm build failed (see $WASM_DIR/wasm_build.log); skipping Wasm runs" >&2
      echo "verifier-wasm build failed" >"$WASM_DIR/SKIPPED.txt"
    fi
  fi
  if [ -f "$WASM_FILE" ]; then
    for sz in 12 30; do
      if [ "$sz" = "12" ]; then
        W=4000; H=3000; BOX="hop1_box=1360,1024,1264,944"
      else
        W=6000; H=5000; BOX="hop1_box=2048,1712,1904,1584"
      fi
      BUNDLE="$WASM_DIR/bundle_${sz}mp.bin"
      WLOG="$WASM_DIR/wasm_${sz}mp.log"
      if [ -f "$WLOG" ] && grep -q '^== parallel ' "$WLOG" && grep -q 'workers=8 .*result=accept' "$WLOG"; then
        echo "  [resume] wasm ${sz} MP already complete"
        continue
      fi
      if [ ! -f "$BUNDLE" ]; then
        echo "  generating ${sz} MP bundle for Wasm verification..."
        "$BIN_DIR/bundle_gen" "$BUNDLE" "$W" "$H" "threads=8" "hop3=requant" "q=75" "$BOX" \
          >"$WASM_DIR/bundle_gen_${sz}mp.log" 2>&1
      fi
      {
        echo "== wasm ${W}x${H} portable"
      } >"${WLOG}.tmp"
      run_timed_cmd "$WASM_DIR/w_${sz}_port.out" "$WASM_DIR/w_${sz}_port.time" \
        node repro/wasm/verify.mjs "$WASM_FILE" "$BUNDLE" "$WASM_REPS"
      cat "$WASM_DIR/w_${sz}_port.out" "$WASM_DIR/w_${sz}_port.time" >>"${WLOG}.tmp"

      echo "== wasm ${W}x${H} --host-aes" >>"${WLOG}.tmp"
      run_timed_cmd "$WASM_DIR/w_${sz}_host.out" "$WASM_DIR/w_${sz}_host.time" \
        node repro/wasm/verify.mjs "$WASM_FILE" "$BUNDLE" "$WASM_REPS" --host-aes
      cat "$WASM_DIR/w_${sz}_host.out" "$WASM_DIR/w_${sz}_host.time" >>"${WLOG}.tmp"

      echo "== parallel ${W}x${H} workers=1,2,4,8" >>"${WLOG}.tmp"
      run_timed_cmd "$WASM_DIR/w_${sz}_par.out" "$WASM_DIR/w_${sz}_par.time" \
        node repro/wasm/verify_parallel.mjs "$WASM_FILE" "$BUNDLE" "$WASM_REPS" --workers=1,2,4,8
      cat "$WASM_DIR/w_${sz}_par.out" "$WASM_DIR/w_${sz}_par.time" >>"${WLOG}.tmp"

      mv -f "${WLOG}.tmp" "$WLOG"
      echo "  wasm ${sz} MP ok"
    done
  fi
fi

# Post-process into unified CSVs and summary.csv
echo "[post] Importing logs into unified CSVs and summary.csv..."
if [ "$DRY_RUN" = "0" ]; then
  {
    echo "pmset_therm_end:"
    pmset -g therm 2>/dev/null | sed 's/^/  /' || echo "  unavailable"
  } >>"$OUT_DIR/env.txt"

  rm -f "$CSV_DIR/m4pro-measured.csv" "$CSV_DIR/m4pro-scaling.csv" "$CSV_DIR/m4pro-wasm.csv"
  python3 -I repro/lib/import_runs.py "$CHAIN_DIR" "$CSV_DIR/m4pro-measured.csv" \
    --platform apple-m4pro --variant measured --src-version "$SRC_VERSION"
  python3 -I repro/lib/import_runs.py "$SCALE_DIR" "$CSV_DIR/m4pro-scaling.csv" \
    --platform apple-m4pro --variant measured-scaling --src-version "$SRC_VERSION"
  if [ -f "$WASM_DIR/wasm_12mp.log" ]; then
    python3 -I repro/lib/import_wasm.py "$WASM_DIR/wasm_12mp.log" "$CSV_DIR/m4pro-wasm.csv" \
      --width 4000 --height 3000 --src-version "$SRC_VERSION"
  fi
  if [ -f "$WASM_DIR/wasm_30mp.log" ]; then
    python3 -I repro/lib/import_wasm.py "$WASM_DIR/wasm_30mp.log" "$CSV_DIR/m4pro-wasm.csv" \
      --width 6000 --height 5000 --src-version "$SRC_VERSION"
  fi
  python3 -I repro/collect_results.py --csv-dir "$CSV_DIR" --out "$OUT_DIR/summary.csv"
  date -u +%Y-%m-%dT%H:%M:%SZ >"$OUT_DIR/DONE"
fi

ELAPSED="$(( $(date +%s) - T_START ))"
echo "Done in ${ELAPSED} s ($((ELAPSED / 60)) min $((ELAPSED % 60)) s)."
echo "Results: $OUT_DIR (marker: $OUT_DIR/DONE)"
