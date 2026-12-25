#!/usr/bin/env bash
# Reproduce the same-statement Jolt zero-knowledge baseline (Hop 1 DNG + Hop 3 JPEG DCT).
#
# Usage:
#   bash baselines/jolt/reproduce.sh [size ...]
#   # Examples:
#   bash baselines/jolt/reproduce.sh                 # default sizes: 0.25mp 1mp
#   bash baselines/jolt/reproduce.sh 0.25mp 1mp 12mp # include optional 12 MP (needs ALLOW_LARGE=1)
#   MODE=analyze bash baselines/jolt/reproduce.sh 0.25mp 1mp
#
# Environment variables (all optional):
#   HOPS              Space-separated hops to run: "dng dct" (default)
#   SIZES             Space-separated sizes if none passed on CLI (default: "0.25mp 1mp")
#   MODE              "prove" (default, BlindFold ZK) or "analyze" (cycle count only)
#   ZK                1 (default, --features zk) or 0 (plain non-ZK)
#   SEED              Synthetic Bayer frame seed (default: 1)
#   ZKDB              Optional path to a .zkdb file (overrides synthetic generation)
#   QUALITY           JPEG quality for Hop 3 (default: 75)
#   SCALE_SHIFT       JPEG MCU operator scale shift k (default: 16)
#   CORES             Physical cores for CCD pinning (default: 8)
#   THREADS           Worker threads (RAYON_NUM_THREADS, default: 2 * CORES)
#   PIN               "ccd" (default, uses tools/ccd_pin.sh) or "none"
#   WARM              Warm-up runs discarded from CSV (default: 1; 0 in analyze mode)
#   REPS              Timed repetitions per (hop, size) (default: 5; 1 in analyze mode)
#   ISA               ISA label recorded in CSV (default: detected from lscpu or "native")
#   RUSTFLAGS         Host compiler flags (default: "-C target-cpu=native")
#   WORK              Scratch directory for Jolt clone, build cache, logs (default: baseline-work/jolt)
#   SRC_DIR           Existing checkout of pinned a16z/jolt (default: $WORK/src/jolt)
#   OUT_DIR           CSV output directory (default: results/baselines)
#   SKIP_JOLT_INSTALL 1 to reuse an already installed `jolt` CLI
#   ALLOW_LARGE       1 to stage a large-limit build (40 MiB advice, 256 MiB heap, 2^33 trace)
#                     for 3mp / 12mp runs (requires >= 1 TB RAM for 12mp prove)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

JOLT_REPO="https://github.com/a16z/jolt.git"
JOLT_COMMIT="fe1cc674aa40a6036ff7310ee2344644bb45093a"

HOPS="${HOPS:-dng dct}"
MODE="${MODE:-prove}"
ZK="${ZK:-1}"
SEED="${SEED:-1}"
ZKDB="${ZKDB:-}"
QUALITY="${QUALITY:-75}"
SCALE_SHIFT="${SCALE_SHIFT:-16}"
CORES="${CORES:-8}"
THREADS="${THREADS:-$((2 * CORES))}"
PIN="${PIN:-ccd}"
WARM="${WARM:-1}"
REPS="${REPS:-5}"
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"
WORK="${WORK:-$REPO_ROOT/baseline-work/jolt}"
SRC_DIR="${SRC_DIR:-$WORK/src/jolt}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/baselines}"
SKIP_JOLT_INSTALL="${SKIP_JOLT_INSTALL:-0}"
ALLOW_LARGE="${ALLOW_LARGE:-0}"

if [ $# -gt 0 ]; then
  SIZES="$*"
else
  SIZES="${SIZES:-0.25mp 1mp}"
fi

if [ "$MODE" = "analyze" ]; then
  WARM=0
  REPS=1
fi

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
TARGET_BASE="${CARGO_TARGET_DIR:-$WORK/target}"
GUEST_TARGET_DIR="$WORK/guest-targets"
mkdir -p "$WORK" "$LOG_DIR" "$OUT_DIR" "$GUEST_TARGET_DIR"

# 1. Fetch pinned Jolt checkout at exact 40-char commit.
if [ ! -d "$SRC_DIR/.git" ]; then
  mkdir -p "$(dirname "$SRC_DIR")"
  git init "$SRC_DIR" >/dev/null
  git -C "$SRC_DIR" remote add origin "$JOLT_REPO"
fi
if [ "$(git -C "$SRC_DIR" rev-parse HEAD 2>/dev/null || true)" != "$JOLT_COMMIT" ]; then
  git -C "$SRC_DIR" fetch --depth 1 origin "$JOLT_COMMIT"
  git -C "$SRC_DIR" checkout --detach "$JOLT_COMMIT"
fi
ACTUAL_COMMIT=$(git -C "$SRC_DIR" rev-parse HEAD)
if [ "$ACTUAL_COMMIT" != "$JOLT_COMMIT" ]; then
  echo "ERROR: expected Jolt commit $JOLT_COMMIT, got $ACTUAL_COMMIT" >&2
  exit 1
fi

# 2. Ensure pinned Rust toolchain and `jolt` CLI are installed.
if [ "$SKIP_JOLT_INSTALL" != "1" ] || ! command -v jolt >/dev/null 2>&1; then
  (cd "$SCRIPT_DIR" && cargo install --locked --path "$SRC_DIR" --bins jolt)
fi

# 3. Build host binary (default 1 MP limits).
VARIANT="zk"
CARGO_FEAT_ARGS=(--features zk)
BIN_SUBDIR="jolt-zk"
if [ "$ZK" = "0" ]; then
  VARIANT="plain"
  CARGO_FEAT_ARGS=(--no-default-features)
  BIN_SUBDIR="jolt-plain"
fi

build_host() {
  local ws_dir="$1"
  local tdir="$2"
  echo "== building zkd-jolt-host (variant=$VARIANT, RUSTFLAGS='$RUSTFLAGS') =="
  (
    cd "$ws_dir"
    RUSTFLAGS="$RUSTFLAGS" CARGO_TARGET_DIR="$tdir" \
      cargo build --release -p zkd-jolt-host "${CARGO_FEAT_ARGS[@]}"
  )
}

HOST_TARGET="$TARGET_BASE/$BIN_SUBDIR"
build_host "$SCRIPT_DIR" "$HOST_TARGET"
HOST_BIN="$HOST_TARGET/release/zkd-jolt-host"

# Optional large-limit staging workspace for 3mp / 12mp runs without editing tracked files.
LARGE_WS=""
LARGE_BIN=""
ensure_large_build() {
  if [ -n "$LARGE_BIN" ]; then
    return
  fi
  LARGE_WS="$WORK/large-ws"
  rm -rf "$LARGE_WS"
  mkdir -p "$LARGE_WS"
  cp -a "$SCRIPT_DIR/Cargo.toml" "$SCRIPT_DIR/rust-toolchain.toml" \
        "$SCRIPT_DIR/guest-dng" "$SCRIPT_DIR/guest-dct" "$SCRIPT_DIR/host" "$LARGE_WS/"
  # Re-point relative paths to stmt and workspace crates from $LARGE_WS.
  python3 -I - "$LARGE_WS" "$SCRIPT_DIR" "$REPO_ROOT" <<'PY'
import pathlib, sys
large_ws = pathlib.Path(sys.argv[1])
script_dir = pathlib.Path(sys.argv[2])
repo_root = pathlib.Path(sys.argv[3])
for rel in ["guest-dng/Cargo.toml", "guest-dct/Cargo.toml", "host/Cargo.toml"]:
    p = large_ws / rel
    txt = p.read_text()
    txt = txt.replace('path = "../stmt"', f'path = "{script_dir / "stmt"}"')
    txt = txt.replace('path = "../../../crates/', f'path = "{repo_root / "crates"}/')
    p.write_text(txt)
for rel in ["guest-dng/src/lib.rs", "guest-dct/src/lib.rs"]:
    p = large_ws / rel
    txt = p.read_text()
    txt = txt.replace("max_untrusted_advice_size = 4194304", "max_untrusted_advice_size = 41943040")
    txt = txt.replace("heap_size = 67108864", "heap_size = 268435456")
    txt = txt.replace("max_trace_length = 1073741824", "max_trace_length = 8589934592")
    p.write_text(txt)
PY
  local ltdir="$TARGET_BASE/${BIN_SUBDIR}-large"
  build_host "$LARGE_WS" "$ltdir"
  LARGE_BIN="$ltdir/release/zkd-jolt-host"
}

CSV_HEADER="system,variant,hop,statement,size_mp,width,height,isa,cores,threads,phase,rep,seconds,peak_rss_kib,proof_bytes,comm_bytes,digest,src_version"

init_csv() {
  local f="$1"
  if [ ! -s "$f" ]; then
    echo "$CSV_HEADER" > "$f"
  fi
}

needs_large() {
  case "${1,,}" in
    3mp|3|12mp|12) return 0 ;;
    *) return 1 ;;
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

for hop in $HOPS; do
  case "$hop" in
    dng) hop_label="hop1" ;;
    dct) hop_label="hop3" ;;
    *) echo "ERROR: unknown hop '$hop' (expected dng or dct)" >&2; exit 2 ;;
  esac

  csv_file="$OUT_DIR/jolt-${hop}.csv"
  init_csv "$csv_file"

  for sz in $SIZES; do
    run_ws="$SCRIPT_DIR"
    run_bin="$HOST_BIN"
    if needs_large "$sz"; then
      if [ "$ALLOW_LARGE" != "1" ]; then
        echo "jolt,$VARIANT,$hop_label,SKIP_${sz},0,0,0,$ISA_LABEL,$CORES,$THREADS,SKIP,0,0,0,0,0,requires_ALLOW_LARGE_1_for_${sz},$JOLT_COMMIT" >> "$csv_file"
        echo "SKIP hop=$hop size=$sz (set ALLOW_LARGE=1 on >=256GB/1TB node to enable)"
        continue
      fi
      ensure_large_build
      run_ws="$LARGE_WS"
      run_bin="$LARGE_BIN"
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

      log_base="$LOG_DIR/jolt_${hop}_${sz}_${VARIANT}_${tag}"
      proof_file="$WORK/tmp_${hop}_${sz}_${tag}.proof"
      extra_args=(
        --hop "$hop"
        --seed "$SEED"
        --quality "$QUALITY"
        --scale-shift "$SCALE_SHIFT"
        --target-dir "$GUEST_TARGET_DIR"
        --proof-out "$proof_file"
        --isa "$ISA_LABEL"
        --cores "$CORES"
        --threads "$THREADS"
        --rep "$rep_num"
        --src-version "$JOLT_COMMIT"
      )
      if [ -n "$ZKDB" ]; then
        extra_args+=(--zkdb "$ZKDB")
      else
        extra_args+=(--size "$sz")
      fi
      if [ "$MODE" = "analyze" ]; then
        extra_args+=(--analyze)
      fi

      set +e
      (
        cd "$run_ws"
        run_pinned /usr/bin/time -v -o "${log_base}.time" \
          "$run_bin" "${extra_args[@]}"
      ) > "${log_base}.log" 2> "${log_base}.err"
      rc=$?
      set -e
      rm -f "$proof_file"

      if [ "$is_warm" = "1" ]; then
        echo "warmup hop=$hop size=$sz rc=$rc"
        continue
      fi

      rss_kib=$(awk -F: '/Maximum resident set size/{gsub(/ /,"",$2); print $2}' "${log_base}.time" 2>/dev/null || echo 0)
      [ -n "$rss_kib" ] || rss_kib=0

      if [ "$rc" != "0" ]; then
        echo "jolt,$VARIANT,$hop_label,FAIL_${sz},0,0,0,$ISA_LABEL,$CORES,$THREADS,SKIP,$rep_num,0,$rss_kib,0,0,rc_${rc},$JOLT_COMMIT" >> "$csv_file"
        echo "FAIL hop=$hop size=$sz rep=$rep_num rc=$rc rss_kib=$rss_kib (see ${log_base}.err)"
        continue
      fi

      if [ "$MODE" = "analyze" ]; then
        exec_line=$(grep -m1 '^RESULT execute ' "${log_base}.log" || true)
        echo "analyze hop=$hop size=$sz $exec_line rss_kib=$rss_kib"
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
      echo "ok hop=$hop size=$sz rep=$rep_num setup_s=$c_setup prove_s=$c_prove verify_s=$c_verify proof_bytes=$c_pbytes peak_rss_kib=$rss_kib"
    done
  done
done

echo "Wrote Jolt baseline CSVs under $OUT_DIR"
