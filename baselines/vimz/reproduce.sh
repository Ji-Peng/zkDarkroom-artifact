#!/usr/bin/env bash
# Idempotent reproduction script for VIMz (PoPETs 2025, Dziembowski-Ebrahimi-Hassanizadeh).
# Upstream: https://github.com/zero-savvy/vimz (branch: pets-2025-artifact).
#
# Measures:
#   - hash (IVC row-hash commitment circuit: hash_step_<RES>.circom, -f hash)
#   - crop (optimized_crop_step_<RES>.circom, -f fixedcrop — paper's Table 4 default)
#   - grayscale (grayscale_step_<RES>.circom, -f grayscale)
#   - blur (blur_step_<RES>.circom, -f blur)
#   - resize (resize_step_<RES>.circom, -f resize)
#
# Image sizes:
#   - 1MP (or HD): runs shipped HD circuits (1280x720 = 0.92 MP, 720 steps; resize 240 steps)
#   - 4K:          runs shipped 4K circuits (3840x2160 = 8.29 MP, 2160 steps; resize 1080 steps)
#   - 4MP:         SKIP (no 4MP circom circuit; pass SIZES="1MP 4K" to include 4K)
#   - 30MP:        SKIP (pets-2025-artifact ships no 8K/30MP circom circuits)
#
# Environment knobs:
#   BASE_WORK    Workspace root (default: ${TMPDIR:-/tmp}/camera-baselines)
#   SIZES        Space-separated sizes (default: "12MP 30MP")
#   CPUS         CPU list for taskset (default: 0-31)
#   TCPU         Optional -C target-cpu value
#   VIMZ_EDITS   Space-separated edits (default: "hash crop grayscale blur resize")
#   CAMERA_ONLY  "1" to time only the camera's native image hash (no circom, no Nova): the
#                VIMz camera signs H_phi, the Poseidon row-hash chain of hash_step.circom,
#                computed natively by baselines/native-poseidon over circom's vesta prime.
#                Sizes: 1MP|HD (1280x720), 4K (3840x2160), 12MP (4000x3000), 30MP (6000x5000).
#   CAM_REPS, CAM_WARMUP, CAM_PERF   Camera repetitions, see baselines/camera/camera_lib.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/camera/camera_lib.sh"

SYSTEM="vimz"
REPO_URL="https://github.com/zero-savvy/vimz"
PINNED_BRANCH="pets-2025-artifact"
PINNED_COMMIT="9505c178cd7767bdbd74857617a6968df699d8de"
CIRCOM_TAG="v2.2.1"
NODE_VER="v16.20.2"

BASE_WORK="${BASE_WORK:-${TMPDIR:-/tmp}/camera-baselines}"
WORK="$BASE_WORK/$SYSTEM"
TOOLS="$BASE_WORK/_tools"
SIZES="${SIZES:-12MP 30MP}"
CPUS="${CPUS:-0-3}"
VIMZ_EDITS="${VIMZ_EDITS:-hash crop grayscale blur resize}"
RUST_STABLE="${RUST_STABLE:-stable}"

export CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
export PATH="$TOOLS/bin:$TOOLS/node/bin:$CARGO_HOME/bin:$PATH"
if [ -n "${TCPU:-}" ]; then
  export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=${TCPU}"
fi

ensure_rust_stable() {
  if ! command -v rustup >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --no-modify-path --default-toolchain none
    export PATH="$CARGO_HOME/bin:$PATH"
  fi
  if ! rustup toolchain list | grep -q "^${RUST_STABLE}"; then
    rustup toolchain install "${RUST_STABLE}" --profile minimal
  fi
}

ensure_node() {
  if command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1; then
    local major
    major="$(node -v | sed -E 's/^v([0-9]+).*/\1/')"
    if [ "${major:-0}" -ge 16 ]; then
      return 0
    fi
  fi
  if [ -x "$TOOLS/node/bin/node" ] && [ -x "$TOOLS/node/bin/npm" ]; then
    return 0
  fi
  mkdir -p "$TOOLS"
  local arch_tag
  case "$(uname -m)" in
    x86_64)  arch_tag="x64" ;;
    aarch64) arch_tag="arm64" ;;
    *) echo "[$SYSTEM] unsupported arch for node tarball: $(uname -m)" >&2; exit 1 ;;
  esac
  local url="https://nodejs.org/dist/${NODE_VER}/node-${NODE_VER}-linux-${arch_tag}.tar.xz"
  echo "[$SYSTEM] installing user-local Node.js ${NODE_VER} (${arch_tag}) into $TOOLS/node"
  local tmp_tar="$TOOLS/node-${NODE_VER}.tar.xz"
  curl -fL --retry 3 -o "$tmp_tar" "$url"
  rm -rf "$TOOLS/node"
  mkdir -p "$TOOLS/node"
  tar -xJf "$tmp_tar" -C "$TOOLS/node" --strip-components=1
  rm -f "$tmp_tar"
}

ensure_circom() {
  if [ -x "$TOOLS/bin/circom" ]; then
    return 0
  fi
  mkdir -p "$TOOLS/src" "$TOOLS/bin"
  local cdir="$TOOLS/src/circom-${CIRCOM_TAG}"
  if [ ! -d "$cdir/.git" ]; then
    git clone --depth 1 --branch "$CIRCOM_TAG" https://github.com/iden3/circom.git "$cdir"
  fi
  echo "[$SYSTEM] building circom ${CIRCOM_TAG} (user-local)"
  (
    cd "$cdir"
    RUSTUP_TOOLCHAIN="$RUST_STABLE" cargo build --release
    cp "$cdir/target/release/circom" "$TOOLS/bin/circom"
  )
}

# The C++ witness generators need nasm, GMP headers and nlohmann/json.hpp. Without them circom
# falls back to the much slower WASM generator, so install nasm and the header user-locally.
ensure_cpp_witness_deps() {
  mkdir -p "$TOOLS/bin" "$TOOLS/include/nlohmann" "$TOOLS/src"
  if ! command -v nasm >/dev/null 2>&1; then
    echo "[$SYSTEM] building user-local nasm"
    curl -fsSL -o "$TOOLS/src/nasm.tar.xz" https://www.nasm.us/pub/nasm/releasebuilds/2.16.03/nasm-2.16.03.tar.xz
    (cd "$TOOLS/src" && tar xf nasm.tar.xz && cd nasm-2.16.03 \
      && ./configure --prefix="$TOOLS" >/dev/null && make -j"$(nproc)" >/dev/null 2>&1 && make install >/dev/null 2>&1)
  fi
  if [ ! -s "$TOOLS/include/nlohmann/json.hpp" ]; then
    curl -fsSL -o "$TOOLS/include/nlohmann/json.hpp" https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp
  fi
  export CPLUS_INCLUDE_PATH="$TOOLS/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
}

ensure_repo() {
  mkdir -p "$BASE_WORK"
  if [ ! -d "$WORK/.git" ]; then
    git clone --branch "$PINNED_BRANCH" "$REPO_URL" "$WORK"
  fi
  git -C "$WORK" fetch origin "$PINNED_BRANCH" --quiet || true
  git -C "$WORK" checkout -f "$PINNED_COMMIT"
}

ensure_circuit_deps() {
  if [ ! -d "$WORK/circuits/node_modules/circomlib" ]; then
    echo "[$SYSTEM] installing circomlib in $WORK/circuits"
    (cd "$WORK/circuits" && npm install --no-audit --no-fund)
  fi
}

build_circuit() {
  local prefix="$1"
  local cfile="$WORK/circuits/${prefix}.circom"
  local r1cs="$WORK/circuits/${prefix}.r1cs"
  local cpp_bin="$WORK/circuits/${prefix}_cpp/${prefix}"
  local wasm_bin="$WORK/circuits/${prefix}_js/${prefix}.wasm"

  if [ -d "$WORK/circuits/${prefix}_cpp" ] && [ ! -x "$cpp_bin" ]; then
    # A previous run could not build the C++ generator (missing tools); retry it.
    (cd "$WORK/circuits/${prefix}_cpp" && make -j"$(nproc)" >/dev/null 2>&1) || true
  fi
  if [ ! -f "$r1cs" ] || { [ ! -x "$cpp_bin" ] && [ ! -f "$wasm_bin" ]; }; then
    echo "[$SYSTEM] compiling circuit ${prefix}.circom (first-time build; cached on reruns)"
    (
      cd "$WORK/circuits"
      circom "${prefix}.circom" --r1cs --wasm --sym --c --prime vesta
      if [ -d "${prefix}_cpp" ]; then
        set +e
        (cd "${prefix}_cpp" && make -j"$(nproc)")
        rc=$?
        set -e
        if [ "$rc" -ne 0 ]; then
          echo "[$SYSTEM] WARN: C++ witness generator failed for ${prefix} (missing nlohmann-json/gmp/nasm or non-x86); will fall back to WASM" >&2
        fi
      fi
    )
  fi
  [ -f "$r1cs" ] || { echo "[$SYSTEM] ERROR: missing $r1cs" >&2; return 1; }
}

ensure_sample_json() {
  local res="$1" edit="$2"
  local dir="$WORK/samples/JSON/$res"
  local target=""
  case "$edit" in
    hash)      target="$dir/transformation_crop_op.json"
               [ "$res" = "4K" ] && target="$dir/transformation_crop.json" ;;
    crop)      target="$dir/transformation_crop_op.json"
               [ "$res" = "4K" ] && target="$dir/transformation_crop.json" ;;
    grayscale) target="$dir/transformation_grayscale.json" ;;
    blur)      target="$dir/transformation_blur.json" ;;
    resize)    target="$dir/transformation_resize.json" ;;
  esac

  if [ ! -f "$target" ] && [ -f "${target%.json}.tar.xz" ]; then
    echo "[$SYSTEM] decompressing ${target%.json}.tar.xz" >&2
    tar -xJf "${target%.json}.tar.xz" -C "$dir"
  fi

  # Upstream pets-2025-artifact omits 4K/transformation_grayscale.json; synthesize if needed.
  if [ ! -f "$target" ] && [ "$res" = "4K" ] && [ "$edit" = "grayscale" ]; then
    echo "[$SYSTEM] synthesizing random 4K grayscale JSON -> $target" >&2
    python3 - "$target" <<'PY_EOF'
import json, os, sys
out = sys.argv[1]
H, W = 2160, 3840
orig_rows, tran_rows = [], []
for _ in range(H):
    raw = os.urandom(W * 3)
    o_row, t_row = [], []
    o_hex, t_hex = "", ""
    for j in range(W):
        r, g, b = raw[3*j], raw[3*j+1], raw[3*j+2]
        y = (30 * r + 59 * g + 11 * b) // 100
        o_hex = f"{r:02x}{g:02x}{b:02x}" + o_hex
        t_hex = f"{y:06x}" + t_hex
        if j % 10 == 9:
            o_row.append("0x" + o_hex)
            t_row.append("0x" + t_hex)
            o_hex, t_hex = "", ""
    orig_rows.append(o_row)
    tran_rows.append(t_row)
with open(out, "w") as f:
    json.dump({"original": orig_rows, "transformed": tran_rows}, f)
PY_EOF
  fi

  echo "$target"
}

seconds_from_rust_duration() {
  local raw="$1"
  if [[ "$raw" =~ ^([0-9.]+)(ns|us|µs|ms|s)$ ]]; then
    local val="${BASH_REMATCH[1]}" unit="${BASH_REMATCH[2]}"
    case "$unit" in
      s)     awk "BEGIN { printf \"%.6f\", $val }" ;;
      ms)    awk "BEGIN { printf \"%.6f\", $val / 1000.0 }" ;;
      us|µs) awk "BEGIN { printf \"%.6f\", $val / 1000000.0 }" ;;
      ns)    awk "BEGIN { printf \"%.6f\", $val / 1000000000.0 }" ;;
    esac
  else
    echo "NA"
  fi
}

parse_rss_kb() {
  awk -F': *' '/Maximum resident set size/ {print $2; exit}' "$1"
}

ensure_rust_stable
ensure_node

if [ "${CAMERA_ONLY:-1}" = "1" ]; then
  ensure_repo
  ensure_native_poseidon
  TMPDIR_LOG="$BASE_WORK/$SYSTEM-camera/.run_logs"
  mkdir -p "$TMPDIR_LOG"
  for sz in $SIZES; do
    case "$sz" in
      1MP|HD) W=1280; H=720 ;;
      4K)     W=3840; H=2160 ;;
      12MP)   W=4000; H=3000 ;;
      30MP)   W=6000; H=5000 ;;
      *) echo "SKIP,$SYSTEM,hash-native,$sz,unsupported size (use 1MP/HD, 4K, 12MP, 30MP)"; continue ;;
    esac
    camera_measure "$SYSTEM" hash-native "$sz" bench "$TMPDIR_LOG/camnat_${sz}.out" "$TMPDIR_LOG/camnat_${sz}.err" -- \
      "$NATIVE_POSEIDON_BIN" vimz "$NATIVE_POSEIDON_CONSTS" "$W" "$H"
    if [ "$CAM_RC" -ne 0 ]; then
      echo "SKIP,$SYSTEM,hash-native,$sz,native camera hashing failed (rc=$CAM_RC)"
    else
      echo "RESULT,$SYSTEM,hash-native,$sz,camera,${CAM_SEC:-NA},${CAM_BYTES:-32},${CAM_RSS:-NA}"
    fi
  done
  exit 0
fi

ensure_circom
ensure_cpp_witness_deps
ensure_repo
ensure_circuit_deps

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORK/nova/target}"
# Build the CPU prover even on hosts that have a CUDA toolkit: pasta-msm's build script enables
# its GPU kernels whenever it finds nvcc, which fails with newer host compilers.
export NVCC="${NVCC:-/nonexistent/nvcc}"
echo "[$SYSTEM] building vimz Nova prover binary"
(cd "$WORK/nova" && RUSTUP_TOOLCHAIN="$RUST_STABLE" cargo build --release)
VIMZ_BIN="$CARGO_TARGET_DIR/release/vimz"

TMPDIR_LOG="$WORK/.run_logs"
mkdir -p "$TMPDIR_LOG"

for sz in $SIZES; do
  case "$sz" in
    1MP|HD) RES="HD" ;;
    4K)     RES="4K" ;;
    4MP|12MP)
      for edit in $VIMZ_EDITS; do
        echo "SKIP,$SYSTEM,$edit,$sz,VIMz pets-2025-artifact ships only HD (0.92MP) and 4K (8.29MP) circuits; no ${sz} circuit exists upstream (pass SIZES=\"1MP 4K\" to run 4K)"
      done
      continue
      ;;
    30MP|8K)
      for edit in $VIMZ_EDITS; do
        echo "SKIP,$SYSTEM,$edit,$sz,VIMz pets-2025-artifact ships no 8K/30MP circom circuits (only HD and 4K)"
      done
      continue
      ;;
    *)
      echo "SKIP,$SYSTEM,all,$sz,unsupported size (use 1MP/HD or 4K)"
      continue
      ;;
  esac

  echo "[$SYSTEM] === size=$sz (VIMz resolution=$RES) ==="

  for edit in $VIMZ_EDITS; do
    case "$edit" in
      hash)      prefix="hash_step_${RES}";           func="hash" ;;
      crop)      prefix="optimized_crop_step_${RES}"; func="fixedcrop" ;;
      grayscale) prefix="grayscale_step_${RES}";      func="grayscale" ;;
      blur)      prefix="blur_step_${RES}";           func="blur" ;;
      resize)    prefix="resize_step_${RES}";         func="resize" ;;
      *)         echo "SKIP,$SYSTEM,$edit,$sz,unknown edit"; continue ;;
    esac

    if [ ! -f "$WORK/circuits/${prefix}.circom" ]; then
      echo "SKIP,$SYSTEM,$edit,$sz,missing circuit ${prefix}.circom"
      continue
    fi

    build_circuit "$prefix"
    input_json="$(ensure_sample_json "$RES" "$edit")"
    if [ ! -f "$input_json" ]; then
      echo "SKIP,$SYSTEM,$edit,$sz,missing input JSON $input_json"
      continue
    fi

    r1cs="$WORK/circuits/${prefix}.r1cs"
    wgen="$WORK/circuits/${prefix}_cpp/${prefix}"
    if [ ! -x "$wgen" ]; then
      wgen="$WORK/circuits/${prefix}_js/${prefix}.wasm"
    fi
    proof_out="$TMPDIR_LOG/proof_${edit}_${RES}.json"
    out_log="$TMPDIR_LOG/run_${edit}_${RES}.out"
    err_log="$TMPDIR_LOG/run_${edit}_${RES}.err"

    echo "[$SYSTEM] running $edit ($func) @ $RES with witnessgen=$(basename "$wgen")"
    set +e
    (
      cd "$WORK"
      taskset -c "$CPUS" /usr/bin/time -v "$VIMZ_BIN" \
        -f "$func" -r "$RES" -i "$input_json" -c "$r1cs" -w "$wgen" -o "$proof_out" \
        >"$out_log" 2>"$err_log"
    )
    rc=$?
    set -e

    if [ "$rc" -ne 0 ]; then
      echo "SKIP,$SYSTEM,$edit,$sz,vimz failed or OOM (rc=$rc)"
      continue
    fi

    rec_raw="$(grep -oE 'RecursiveSNARK creation took [0-9.]+(ns|us|µs|ms|s)' "$out_log" | awk '{print $NF}' | tail -1 || true)"
    cmp_raw="$(grep -oE 'CompressedSNARK::prove: true, took [0-9.]+(ns|us|µs|ms|s)' "$out_log" | awk '{print $NF}' | tail -1 || true)"
    ver_raw="$(grep -oE 'CompressedSNARK::verify: true, took [0-9.]+(ns|us|µs|ms|s)' "$out_log" | awk '{print $NF}' | tail -1 || true)"

    rec_s="$(seconds_from_rust_duration "$rec_raw")"
    cmp_s="$(seconds_from_rust_duration "$cmp_raw")"
    ver_s="$(seconds_from_rust_duration "$ver_raw")"
    prove_s="NA"
    if [ "$rec_s" != "NA" ] && [ "$cmp_s" != "NA" ]; then
      prove_s="$(awk "BEGIN { printf \"%.6f\", $rec_s + $cmp_s }")"
    fi
    p_bytes="$(stat -c%s "$proof_out" 2>/dev/null || echo NA)"
    rss="$(parse_rss_kb "$err_log")"

    if [ "$edit" = "hash" ]; then
      # VIMz's hash_step proves the image row-hash commitment in Nova
      echo "RESULT,$SYSTEM,hash,$sz,camera,${prove_s},${p_bytes},${rss:-NA}"
      echo "RESULT,$SYSTEM,hash,$sz,verify,${ver_s},0,NA"
    else
      echo "RESULT,$SYSTEM,$edit,$sz,prove,${prove_s},${p_bytes},${rss:-NA}"
      echo "RESULT,$SYSTEM,$edit,$sz,verify,${ver_s},0,NA"
    fi
  done
done
