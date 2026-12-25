#!/usr/bin/env bash
# Reproduce the lattice polynomial-commitment microbenchmark comparing
# zkDarkroom (plain and ZK), Greyhound (lattice-dogs/labrador), and
# Akita (LayerZero-Labs/akita via LayerZero-Labs/pcs-benchmarks) on one
# shared relation: commit to a polynomial of N = 2^log2_n coefficients and
# prove/verify one evaluation claim.
#
# Usage:
#   bash baselines/lattice-pcs/reproduce.sh [log2_n ...]
#   # Examples:
#   bash baselines/lattice-pcs/reproduce.sh 20 24 26
#   SYSTEMS="zkdarkroom-pcs greyhound" THREADS=1 CORES=1 WARM=0 REPS=1 \
#     bash baselines/lattice-pcs/reproduce.sh 14
#
# Environment variables (all optional):
#   SYSTEMS          Space-separated systems: "greyhound akita zkdarkroom-pcs" (default)
#   SIZES            Space-separated log2(N) values if none passed on CLI (default: "20 24 26")
#   ZK_MODES         Space-separated zk modes for zkdarkroom-pcs: "0 1" (default)
#   AKITA_FIELD      Akita base field: "fp32" (default), "fp64", or "fp128"
#   AKITA_OFFLOAD    1 to pass --offload to Akita worker (default: 0)
#   AKITA_TOOLCHAIN  Rustup toolchain for pcs-benchmarks/Akita (default: "1.95")
#   SEED             Deterministic witness/point seed (default: 1)
#   CORES            Physical cores for CCD pinning (default: 8)
#   THREADS          Worker threads for multithreaded systems (default: 2 * CORES)
#   VTHREADS         Verifier threads for zkdarkroom-pcs (default: 1)
#   SMT              SMT setting for tools/ccd_pin.sh: "on" (default) or "off"
#   PIN              "ccd" (default, uses tools/ccd_pin.sh) or "none"
#   WARM             Warm-up runs discarded from CSV (default: 1)
#   REPS             Timed repetitions per configuration (default: 5)
#   ISA              ISA label recorded in CSV (default: detected from lscpu or "native")
#   CC               C compiler for Greyhound (default: cc)
#   GREYHOUND_CFLAGS Compiler flags for Greyhound (default matches upstream Makefile)
#   RUSTFLAGS        Rust compiler flags (default: "-C target-cpu=native")
#   CARGO_PROFILE    Cargo profile for zkdarkroom-pcs: "release" (default) or "ci"
#   WORK             Scratch directory for external clones, builds, logs
#                    (default: baseline-work/lattice-pcs)
#   OUT_DIR          CSV output directory (default: results/baselines)
#   OUT_CSV          Combined CSV output path (default: $OUT_DIR/lattice-pcs.csv)
#   SKIP_BUILD       1 to reuse already built binaries under $WORK
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

# Pinned external sources (40-char commit SHAs and verified SPDX licenses).
GREYHOUND_REPO="https://github.com/lattice-dogs/labrador.git"
GREYHOUND_COMMIT="8b6626b26afd4c0162ddd089759d21d3d51bfbdf"
GREYHOUND_LICENSE="Apache-2.0"

PCS_BENCH_REPO="https://github.com/LayerZero-Labs/pcs-benchmarks.git"
PCS_BENCH_COMMIT="42d290093e8102148e6ef9d1624c4ce011d2f210"
PCS_BENCH_LICENSE="Apache-2.0"

AKITA_REPO="https://github.com/LayerZero-Labs/akita.git"
AKITA_COMMIT="c0cb822f28b7b9efe85b1924b029d36e13cdf516"
AKITA_LICENSE="MIT OR Apache-2.0"

SYSTEMS="${SYSTEMS:-greyhound akita zkdarkroom-pcs}"
ZK_MODES="${ZK_MODES:-0 1}"
AKITA_FIELD="${AKITA_FIELD:-fp32}"
AKITA_OFFLOAD="${AKITA_OFFLOAD:-0}"
AKITA_TOOLCHAIN="${AKITA_TOOLCHAIN:-1.95}"
SEED="${SEED:-1}"
CORES="${CORES:-8}"
THREADS="${THREADS:-$((2 * CORES))}"
VTHREADS="${VTHREADS:-1}"
SMT="${SMT:-on}"
PIN="${PIN:-ccd}"
WARM="${WARM:-1}"
REPS="${REPS:-5}"
CC="${CC:-cc}"
GREYHOUND_CFLAGS="${GREYHOUND_CFLAGS:--std=c2x -Wall -Wextra -Wmissing-prototypes -Wredundant-decls -Wshadow -Wpointer-arith -Wno-unused-function -flto=auto -fwrapv -march=native -mtune=native -O3}"
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"
CARGO_PROFILE="${CARGO_PROFILE:-release}"
WORK="${WORK:-$REPO_ROOT/baseline-work/lattice-pcs}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/baselines}"
OUT_CSV="${OUT_CSV:-$OUT_DIR/lattice-pcs.csv}"
SKIP_BUILD="${SKIP_BUILD:-0}"

if [ $# -gt 0 ]; then
  SIZES="$*"
else
  SIZES="${SIZES:-20 24 26}"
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
    elif echo "$flags" | grep -qw avx512f; then
      echo "avx512f"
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
SRC_BASE="$WORK/src"
EXT_TARGET_BASE="$WORK/target"
ZKD_COMMIT=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")

mkdir -p "$WORK" "$LOG_DIR" "$SRC_BASE" "$EXT_TARGET_BASE" "$OUT_DIR"

CSV_HEADER="system,variant,hop,statement,size_mp,width,height,isa,cores,threads,phase,rep,seconds,peak_rss_kib,proof_bytes,comm_bytes,digest,src_version"

init_csv() {
  local f="$1"
  mkdir -p "$(dirname "$f")"
  if [ ! -s "$f" ]; then
    echo "$CSV_HEADER" > "$f"
  fi
}

init_csv "$OUT_CSV"

has_system() {
  local want="$1"
  for s in $SYSTEMS; do
    if [ "$s" = "$want" ]; then
      return 0
    fi
  done
  return 1
}

fetch_pinned_git() {
  local repo="$1"
  local commit="$2"
  local dest="$3"
  local label="$4"

  if [ ! -d "$dest/.git" ]; then
    mkdir -p "$(dirname "$dest")"
    git init "$dest" >/dev/null
    git -C "$dest" remote add origin "$repo"
  fi
  if [ "$(git -C "$dest" rev-parse HEAD 2>/dev/null || true)" != "$commit" ]; then
    git -C "$dest" fetch --depth 1 origin "$commit"
    git -C "$dest" checkout --detach "$commit"
  fi
  local actual
  actual=$(git -C "$dest" rev-parse HEAD)
  if [ "$actual" != "$commit" ]; then
    echo "ERROR: expected $label commit $commit, got $actual" >&2
    exit 1
  fi
}

run_pinned() {
  local run_cores="$1"
  local run_smt="$2"
  shift 2
  if [ "$PIN" = "ccd" ] && [ -x "$PIN_SCRIPT" ]; then
    bash "$PIN_SCRIPT" --smt "$run_smt" "$run_cores" -- "$@"
  else
    "$@"
  fi
}

extract_rss_kib() {
  local time_file="$1"
  local fallback="${2:-0}"
  local rss
  rss=$(awk -F: '/Maximum resident set size/{gsub(/ /,"",$2); print $2}' "$time_file" 2>/dev/null || echo 0)
  if [ -z "$rss" ] || [ "$rss" = "0" ]; then
    rss="$fallback"
  fi
  echo "${rss:-0}"
}

record_provenance() {
  local prov="$WORK/provenance.txt"
  {
    echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "zkdarkroom_commit=$ZKD_COMMIT"
    echo "greyhound_repo=$GREYHOUND_REPO"
    echo "greyhound_commit=$GREYHOUND_COMMIT"
    echo "greyhound_license=$GREYHOUND_LICENSE"
    echo "greyhound_cc=$CC"
    echo "greyhound_cflags=$GREYHOUND_CFLAGS"
    echo "pcs_benchmarks_repo=$PCS_BENCH_REPO"
    echo "pcs_benchmarks_commit=$PCS_BENCH_COMMIT"
    echo "pcs_benchmarks_license=$PCS_BENCH_LICENSE"
    echo "akita_repo=$AKITA_REPO"
    echo "akita_commit=$AKITA_COMMIT"
    echo "akita_license=$AKITA_LICENSE"
    echo "akita_toolchain=$AKITA_TOOLCHAIN"
    echo "akita_field=$AKITA_FIELD"
    echo "akita_offload=$AKITA_OFFLOAD"
    echo "rustflags=$RUSTFLAGS"
    echo "isa=$ISA_LABEL"
    echo "cores=$CORES"
    echo "threads=$THREADS"
    echo "vthreads=$VTHREADS"
    echo "smt=$SMT"
    echo "pin=$PIN"
    echo "sizes=$SIZES"
  } > "$prov"
}

record_provenance

# =============================================================================
# 1. Build selected systems
# =============================================================================

GREYHOUND_DIR="$SRC_BASE/labrador"
GREYHOUND_BIN="$GREYHOUND_DIR/test_greyhound"
if has_system "greyhound"; then
  echo "== fetching greyhound ($GREYHOUND_COMMIT, license=$GREYHOUND_LICENSE) =="
  fetch_pinned_git "$GREYHOUND_REPO" "$GREYHOUND_COMMIT" "$GREYHOUND_DIR" "greyhound"
  if ! grep -q "Apache License" "$GREYHOUND_DIR/LICENSE" || ! grep -q "Version 2.0" "$GREYHOUND_DIR/LICENSE"; then
    echo "ERROR: unexpected license in $GREYHOUND_DIR/LICENSE" >&2
    exit 1
  fi
  # Re-apply local CLI/timing patch cleanly on top of the pinned checkout.
  git -C "$GREYHOUND_DIR" checkout -- test_greyhound.c
  git -C "$GREYHOUND_DIR" apply "$SCRIPT_DIR/patches/greyhound-cli.patch"
  if [ "$SKIP_BUILD" != "1" ] || [ ! -x "$GREYHOUND_BIN" ]; then
    echo "== building greyhound (CC='$CC', CFLAGS='$GREYHOUND_CFLAGS') =="
    (
      cd "$GREYHOUND_DIR"
      make clean >/dev/null 2>&1 || true
      make CC="$CC" CFLAGS="$GREYHOUND_CFLAGS" test_greyhound
    )
  fi
fi

PCS_BENCH_DIR="$SRC_BASE/pcs-benchmarks"
AKITA_DIR="$PCS_BENCH_DIR/third_party/akita"
AKITA_TARGET="$EXT_TARGET_BASE/akita"
AKITA_BIN="$AKITA_TARGET/release/lattice-eval"
if has_system "akita"; then
  echo "== fetching pcs-benchmarks ($PCS_BENCH_COMMIT, license=$PCS_BENCH_LICENSE) =="
  fetch_pinned_git "$PCS_BENCH_REPO" "$PCS_BENCH_COMMIT" "$PCS_BENCH_DIR" "pcs-benchmarks"
  if ! grep -q "Apache License" "$PCS_BENCH_DIR/LICENSE" || ! grep -q "Version 2.0" "$PCS_BENCH_DIR/LICENSE"; then
    echo "ERROR: unexpected license in $PCS_BENCH_DIR/LICENSE" >&2
    exit 1
  fi
  echo "== fetching akita ($AKITA_COMMIT, license=$AKITA_LICENSE) =="
  fetch_pinned_git "$AKITA_REPO" "$AKITA_COMMIT" "$AKITA_DIR" "akita"
  if [ ! -f "$AKITA_DIR/LICENSE-APACHE" ] || [ ! -f "$AKITA_DIR/LICENSE-MIT" ]; then
    echo "ERROR: expected LICENSE-APACHE and LICENSE-MIT in $AKITA_DIR" >&2
    exit 1
  fi
  if [ "$SKIP_BUILD" != "1" ] || [ ! -x "$AKITA_BIN" ]; then
    echo "== building akita lattice-eval (toolchain=$AKITA_TOOLCHAIN, RUSTFLAGS='$RUSTFLAGS') =="
    akita_cargo=(cargo)
    if rustup toolchain list 2>/dev/null | grep -q "^${AKITA_TOOLCHAIN}"; then
      akita_cargo=(cargo "+${AKITA_TOOLCHAIN}")
    fi
    (
      cd "$PCS_BENCH_DIR"
      CARGO_NET_GIT_FETCH_WITH_CLI=true \
      RUSTFLAGS="$RUSTFLAGS" \
      CARGO_TARGET_DIR="$AKITA_TARGET" \
        "${akita_cargo[@]}" build --release \
          --manifest-path "$PCS_BENCH_DIR/benchmarks/akita/Cargo.toml" \
          --bin lattice-eval
    )
  fi
fi

ZKD_TARGET="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
ZKD_BIN="$ZKD_TARGET/$CARGO_PROFILE/pcs_bench"
if has_system "zkdarkroom-pcs"; then
  if [ "$SKIP_BUILD" != "1" ] || [ ! -x "$ZKD_BIN" ]; then
    echo "== building zkdarkroom-pcs (profile=$CARGO_PROFILE, RUSTFLAGS='$RUSTFLAGS') =="
    zkd_profile_args=(--profile "$CARGO_PROFILE")
    if [ "$CARGO_PROFILE" = "release" ]; then
      zkd_profile_args=(--release)
    fi
    (
      cd "$REPO_ROOT"
      RUSTFLAGS="$RUSTFLAGS" \
        cargo build "${zkd_profile_args[@]}" -p zkd-engine --bin pcs_bench
    )
  fi
fi

# =============================================================================
# 2. Run benchmarks
# =============================================================================

build_run_list() {
  local list=""
  local w r
  for w in $(seq 1 "$WARM"); do list="$list w$w"; done
  for r in $(seq 1 "$REPS"); do list="$list $r"; done
  echo "$list"
}

RUN_LIST=$(build_run_list)

# 2a. Greyhound (single-threaded C reference with AVX-512 NTT)
if has_system "greyhound"; then
  for log2_n in $SIZES; do
    n_coeffs=$((1 << log2_n))
    payload_bytes=$((n_coeffs * 4))
    for tag in $RUN_LIST; do
      is_warm=0; rep_num="$tag"
      case "$tag" in w*) is_warm=1; rep_num=0 ;; esac
      log_base="$LOG_DIR/greyhound_n${log2_n}_${tag}"
      run_seed=$((SEED + rep_num))

      set +e
      run_pinned 1 off /usr/bin/time -v -o "${log_base}.time" \
        "$GREYHOUND_BIN" --log2-n "$log2_n" --seed "$run_seed" \
        > "${log_base}.log" 2> "${log_base}.err"
      rc=$?
      set -e

      if [ "$is_warm" = "1" ]; then
        echo "warmup system=greyhound log2_n=$log2_n rc=$rc"
        continue
      fi

      rss_kib=$(extract_rss_kib "${log_base}.time" 0)
      if [ "$rc" != "0" ]; then
        echo "greyhound,plain-q32,pcs,pcs-eval,$log2_n,$n_coeffs,$payload_bytes,$ISA_LABEL,1,1,SKIP,$rep_num,0,$rss_kib,0,0,rc_${rc},$GREYHOUND_COMMIT" >> "$OUT_CSV"
        echo "FAIL system=greyhound log2_n=$log2_n rep=$rep_num rc=$rc rss_kib=$rss_kib"
        continue
      fi

      res_line=$(grep -m1 '^RESULT ' "${log_base}.log" || true)
      if [ -z "$res_line" ]; then
        echo "ERROR: missing RESULT line in ${log_base}.log" >&2
        exit 1
      fi
      eval_vars=$(python3 -I - "$res_line" <<'PY'
import sys
kv = {}
for tok in sys.argv[1].split()[1:]:
    if "=" in tok:
        k, v = tok.split("=", 1)
        kv[k] = v
print(kv["commit_s"], kv["prove_s"], kv["verify_s"], kv["proof_bytes"], kv["comm_bytes"], kv["kappa"], kv["kappa1"], kv["verify_ok"])
PY
      )
      read -r c_s p_s v_s p_bytes comm_bytes kappa kappa1 v_ok <<< "$eval_vars"
      if [ "$v_ok" != "1" ]; then
        echo "ERROR: greyhound verification failed at log2_n=$log2_n" >&2
        exit 1
      fi
      dig="kappa=${kappa}_kappa1=${kappa1}"
      echo "greyhound,plain-q32,pcs,pcs-eval,$log2_n,$n_coeffs,$payload_bytes,$ISA_LABEL,1,1,commit,$rep_num,$c_s,$rss_kib,0,$comm_bytes,$dig,$GREYHOUND_COMMIT" >> "$OUT_CSV"
      echo "greyhound,plain-q32,pcs,pcs-eval,$log2_n,$n_coeffs,$payload_bytes,$ISA_LABEL,1,1,prove,$rep_num,$p_s,$rss_kib,$p_bytes,$comm_bytes,$dig,$GREYHOUND_COMMIT" >> "$OUT_CSV"
      echo "greyhound,plain-q32,pcs,pcs-eval,$log2_n,$n_coeffs,$payload_bytes,$ISA_LABEL,1,1,verify,$rep_num,$v_s,$rss_kib,$p_bytes,$comm_bytes,$dig,$GREYHOUND_COMMIT" >> "$OUT_CSV"
      echo "ok system=greyhound log2_n=$log2_n rep=$rep_num commit_s=$c_s prove_s=$p_s verify_s=$v_s proof_bytes=$p_bytes peak_rss_kib=$rss_kib"
    done
  done
fi

# 2b. Akita (LayerZero-Labs/akita via LayerZero-Labs/pcs-benchmarks)
if has_system "akita"; then
  akita_variant="plain-${AKITA_FIELD}"
  akita_extra=()
  if [ "$AKITA_OFFLOAD" = "1" ]; then
    akita_variant="${akita_variant}-offload"
    akita_extra+=(--offload)
  fi
  case "$AKITA_FIELD" in
    fp32) akita_bpc=4 ;;
    fp64) akita_bpc=8 ;;
    fp128) akita_bpc=16 ;;
    *) echo "ERROR: unknown AKITA_FIELD='$AKITA_FIELD'" >&2; exit 2 ;;
  esac

  for log2_n in $SIZES; do
    n_coeffs=$((1 << log2_n))
    payload_bytes=$((n_coeffs * akita_bpc))
    for tag in $RUN_LIST; do
      is_warm=0; rep_num="$tag"
      case "$tag" in w*) is_warm=1; rep_num=0 ;; esac
      log_base="$LOG_DIR/akita_${akita_variant}_n${log2_n}_t${THREADS}_${tag}"
      run_seed=$((SEED + rep_num))

      set +e
      PCS_BENCH_SEED="$run_seed" \
      RAYON_NUM_THREADS="$THREADS" \
        run_pinned "$CORES" "$SMT" /usr/bin/time -v -o "${log_base}.time" \
          "$AKITA_BIN" --log2-n "$log2_n" --threads "$THREADS" --field "$AKITA_FIELD" "${akita_extra[@]}" \
          > "${log_base}.log" 2> "${log_base}.err"
      rc=$?
      set -e

      if [ "$is_warm" = "1" ]; then
        echo "warmup system=akita variant=$akita_variant log2_n=$log2_n rc=$rc"
        continue
      fi

      rss_kib=$(extract_rss_kib "${log_base}.time" 0)
      parsed=$(python3 -I - "${log_base}.log" <<'PY'
import json, sys
try:
    with open(sys.argv[1]) as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    obj = json.loads(lines[-1])
except Exception as e:
    print(f"PARSE_ERR 0 0 0 0 0 0 {e}")
    sys.exit(0)
status = obj.get("status", "error")
t = obj.get("timings_ns") or {}
c_s = f"{t.get('commit', 0) / 1e9:.6f}"
p_s = f"{t.get('open', 0) / 1e9:.6f}"
v_s = f"{t.get('verify', 0) / 1e9:.6f}"
p_b = int(obj.get("proof_bytes") or 0)
c_b = int(obj.get("commitment_bytes") or 0)
vm_kib = int((obj.get("peak_rss_bytes") or 0) // 1024)
detail = (obj.get("status_detail") or "").replace(",", ";").replace(" ", "_")
print(status, c_s, p_s, v_s, p_b, c_b, vm_kib, detail or "ok")
PY
      )
      read -r st c_s p_s v_s p_bytes comm_bytes vm_kib detail <<< "$parsed"
      if [ "$rss_kib" = "0" ] && [ "$vm_kib" != "0" ]; then
        rss_kib="$vm_kib"
      fi

      if [ "$rc" != "0" ] || [ "$st" != "ok" ]; then
        echo "akita,$akita_variant,pcs,pcs-eval,$log2_n,$n_coeffs,$payload_bytes,$ISA_LABEL,$CORES,$THREADS,SKIP,$rep_num,0,$rss_kib,0,0,${st}:${detail},$AKITA_COMMIT" >> "$OUT_CSV"
        echo "SKIP system=akita variant=$akita_variant log2_n=$log2_n rep=$rep_num status=$st detail=$detail"
        continue
      fi

      echo "akita,$akita_variant,pcs,pcs-eval,$log2_n,$n_coeffs,$payload_bytes,$ISA_LABEL,$CORES,$THREADS,commit,$rep_num,$c_s,$rss_kib,0,$comm_bytes,$detail,$AKITA_COMMIT" >> "$OUT_CSV"
      echo "akita,$akita_variant,pcs,pcs-eval,$log2_n,$n_coeffs,$payload_bytes,$ISA_LABEL,$CORES,$THREADS,prove,$rep_num,$p_s,$rss_kib,$p_bytes,$comm_bytes,$detail,$AKITA_COMMIT" >> "$OUT_CSV"
      echo "akita,$akita_variant,pcs,pcs-eval,$log2_n,$n_coeffs,$payload_bytes,$ISA_LABEL,$CORES,$THREADS,verify,$rep_num,$v_s,$rss_kib,$p_bytes,$comm_bytes,$detail,$AKITA_COMMIT" >> "$OUT_CSV"
      echo "ok system=akita variant=$akita_variant log2_n=$log2_n rep=$rep_num commit_s=$c_s prove_s=$p_s verify_s=$v_s proof_bytes=$p_bytes peak_rss_kib=$rss_kib"
    done
  done
fi

# 2c. zkDarkroom engine (zk=0 plain and zk=1 production ZK)
if has_system "zkdarkroom-pcs"; then
  for zk_mode in $ZK_MODES; do
    zk_variant="plain"
    if [ "$zk_mode" = "1" ]; then
      zk_variant="zk"
    fi
    for log2_n in $SIZES; do
      n_coeffs=$((1 << log2_n))
      for tag in $RUN_LIST; do
        is_warm=0; rep_num="$tag"
        case "$tag" in w*) is_warm=1; rep_num=0 ;; esac
        log_base="$LOG_DIR/zkdarkroom_${zk_variant}_n${log2_n}_t${THREADS}_${tag}"
        run_seed=$((SEED + rep_num))

        set +e
        run_pinned "$CORES" "$SMT" /usr/bin/time -v -o "${log_base}.time" \
          "$ZKD_BIN" \
            --log2-n "$log2_n" \
            --zk "$zk_mode" \
            --threads "$THREADS" \
            --vthreads "$VTHREADS" \
            --seed "$run_seed" \
            --isa "$ISA_LABEL" \
            --cores "$CORES" \
            --rep "$rep_num" \
            --src-version "$ZKD_COMMIT" \
          > "${log_base}.log" 2> "${log_base}.err"
        rc=$?
        set -e

        if [ "$is_warm" = "1" ]; then
          echo "warmup system=zkdarkroom-pcs variant=$zk_variant log2_n=$log2_n rc=$rc"
          continue
        fi

        rss_kib=$(extract_rss_kib "${log_base}.time" 0)
        if [ "$rc" != "0" ]; then
          echo "zkdarkroom-pcs,$zk_variant,pcs,pcs-eval,$log2_n,$n_coeffs,$n_coeffs,$ISA_LABEL,$CORES,$THREADS,SKIP,$rep_num,0,$rss_kib,0,0,rc_${rc},$ZKD_COMMIT" >> "$OUT_CSV"
          echo "FAIL system=zkdarkroom-pcs variant=$zk_variant log2_n=$log2_n rep=$rep_num rc=$rc rss_kib=$rss_kib"
          continue
        fi

        csv_line=$(grep -m1 '^CSV,' "${log_base}.log" || true)
        if [ -z "$csv_line" ]; then
          echo "ERROR: missing CSV line in ${log_base}.log" >&2
          exit 1
        fi
        IFS=',' read -r _ c_sys c_var c_hop c_stmt c_sz c_w c_h c_isa c_cores c_thr c_rep c_comm_s c_prove_s c_ver_s c_pbytes c_cbytes c_vmhwm c_digest c_ver <<< "$csv_line"
        if [ "$rss_kib" = "0" ] && [ -n "${c_vmhwm:-}" ]; then
          rss_kib="$c_vmhwm"
        fi

        echo "$c_sys,$c_var,$c_hop,$c_stmt,$c_sz,$c_w,$c_h,$c_isa,$c_cores,$c_thr,commit,$c_rep,$c_comm_s,$rss_kib,0,$c_cbytes,$c_digest,$c_ver" >> "$OUT_CSV"
        echo "$c_sys,$c_var,$c_hop,$c_stmt,$c_sz,$c_w,$c_h,$c_isa,$c_cores,$c_thr,prove,$c_rep,$c_prove_s,$rss_kib,$c_pbytes,$c_cbytes,$c_digest,$c_ver" >> "$OUT_CSV"
        echo "$c_sys,$c_var,$c_hop,$c_stmt,$c_sz,$c_w,$c_h,$c_isa,$c_cores,$c_thr,verify,$c_rep,$c_ver_s,$rss_kib,$c_pbytes,$c_cbytes,$c_digest,$c_ver" >> "$OUT_CSV"
        echo "ok system=zkdarkroom-pcs variant=$zk_variant log2_n=$log2_n rep=$rep_num commit_s=$c_comm_s prove_s=$c_prove_s verify_s=$c_ver_s proof_bytes=$c_pbytes peak_rss_kib=$rss_kib"
      done
    done
  done
fi

echo "Wrote lattice PCS microbenchmark CSV to $OUT_CSV"
