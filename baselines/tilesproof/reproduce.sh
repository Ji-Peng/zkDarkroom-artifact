#!/usr/bin/env bash
# Idempotent reproduction script for Trust Nobody / TilesProof (IEEE S&P 2025,
# Della Monica, Visconti, Vitaletti, Zecchini).
# Upstream: https://github.com/pierpaolodm/Privacy-PreservingProofs4EditedPhotos
#
# Measures (TilesProof-MT Poseidon mode by default):
#   - camera: Poseidon tile hashing across all N tiles (using circomlibjs Poseidon)
#   - crop, grayscale, resize: per-tile Groth16 proving (setup once per tile shape, then
#     witness + prove + verify across tiles; proof size = sum of tile proof.json bytes)
#   - blur: SKIP (unsupported; tile partitioning breaks cross-tile convolution filters)
#
# Upstream caveats patched locally in $WORK:
#   - Fixes hardcoded absolute circom/node_modules includes in crop.circom & grayscale.circom
#   - Fixes i*height+j indexing bug in grayscale.circom -> i*width+j
#   - Composes crop_and_hash.circom & grayscale_and_hash.circom from upstream templates
#   - Replaces TensorFlow resize with exact integer subsampling matching resize.circom
#   - Builds user-local circom, Node 16, snarkjs, and optional rapidsnark (no sudo)
#
# Environment knobs:
#   BASE_WORK              Workspace root (default: ${TMPDIR:-/tmp}/camera-baselines)
#   SIZES                  Space-separated sizes (default: "12MP 30MP")
#   CPUS                   CPU list for taskset (default: 0-31)
#   TCPU                   Optional -C target-cpu value (passed to circom build)
#   TILES_BUILD_RAPIDSNARK "1" (default) to try building native rapidsnark prover user-locally
#   TILES_FULL             "1" to prove all N tiles even when falling back to slow snarkjs
#   SKIP_CAMERA            "1" to skip the camera hashing and time only the edit proofs (needs CAMERA_ONLY=0)
#   TILES_EDITS            Space-separated edits to prove (default: "crop grayscale resize")
#   CAMERA_ONLY            "1" to run only the camera hashing (no circom, ptau, or proofs);
#                          implies CAM_NATIVE=1
#   CAM_NATIVE             "1" to also time a native Rust port of the camera hashing
#                          (baselines/native-poseidon, circomlib Poseidon, all CPUs in $CPUS)
#   CAM_REPS, CAM_WARMUP, CAM_PERF   Camera repetitions, see baselines/camera/camera_lib.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/camera/camera_lib.sh"
CAMERA_ONLY="${CAMERA_ONLY:-1}"
CAM_NATIVE="${CAM_NATIVE:-$CAMERA_ONLY}"

SYSTEM="tilesproof"
REPO_URL="https://github.com/pierpaolodm/Privacy-PreservingProofs4EditedPhotos"
PINNED_COMMIT="da4d23d70475b48ad134b0cfa40b70d643f65e81"
CIRCOM_TAG="v2.2.3"
RAPIDSNARK_COMMIT="81eddf1a536d26497b237c0b8a04fe90baf7e439"
NODE_VER="v16.20.2"
PTAU_URL="https://pse-trusted-setup-ppot.s3.eu-central-1.amazonaws.com/pot28_0080/ppot_0080_21.ptau"

BASE_WORK="${BASE_WORK:-${TMPDIR:-/tmp}/camera-baselines}"
WORK="$BASE_WORK/$SYSTEM"
TOOLS="$BASE_WORK/_tools"
CACHE="$BASE_WORK/_cache"
SIZES="${SIZES:-12MP 30MP}"
CPUS="${CPUS:-0-3}"
TILES_BUILD_RAPIDSNARK="${TILES_BUILD_RAPIDSNARK:-1}"
TILES_FULL="${TILES_FULL:-0}"
RUST_STABLE="${RUST_STABLE:-stable}"

export NODE_OPTIONS="${NODE_OPTIONS:---max-old-space-size=65536}"

export CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
export PATH="$TOOLS/bin:$TOOLS/npm/bin:$TOOLS/node/bin:$CARGO_HOME/bin:$PATH"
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

ensure_node_and_snarkjs() {
  if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1 || [ "$(node -v | sed -E 's/^v([0-9]+).*/\1/')" -lt 16 ]; then
    if [ ! -x "$TOOLS/node/bin/node" ] || [ ! -x "$TOOLS/node/bin/npm" ]; then
      mkdir -p "$TOOLS"
      local arch_tag
      case "$(uname -m)" in
        x86_64)  arch_tag="x64" ;;
        aarch64) arch_tag="arm64" ;;
        *) echo "[$SYSTEM] unsupported arch: $(uname -m)" >&2; exit 1 ;;
      esac
      local tmp_tar="$TOOLS/node-${NODE_VER}.tar.xz"
      curl -fL --retry 3 -o "$tmp_tar" "https://nodejs.org/dist/${NODE_VER}/node-${NODE_VER}-linux-${arch_tag}.tar.xz"
      rm -rf "$TOOLS/node" && mkdir -p "$TOOLS/node"
      tar -xJf "$tmp_tar" -C "$TOOLS/node" --strip-components=1
      rm -f "$tmp_tar"
    fi
  fi
  if [ ! -x "$TOOLS/npm/bin/snarkjs" ]; then
    mkdir -p "$TOOLS/npm"
    npm install --prefix "$TOOLS/npm" -g snarkjs@0.7.6 --no-audit --no-fund
  fi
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

try_build_rapidsnark() {
  RAPIDSNARK_BIN="$TOOLS/rapidsnark/package/bin/prover"
  if [ -x "$RAPIDSNARK_BIN" ]; then
    echo "$RAPIDSNARK_BIN"
    return 0
  fi
  if [ "$TILES_BUILD_RAPIDSNARK" != "1" ] || [ "$(uname -m)" != "x86_64" ]; then
    echo ""
    return 0
  fi
  if ! command -v cmake >/dev/null 2>&1 || ! command -v nasm >/dev/null 2>&1 || ! command -v m4 >/dev/null 2>&1; then
    echo "[$SYSTEM] WARN: cmake/nasm/m4 missing; skipping rapidsnark build (will use snarkjs)" >&2
    echo ""
    return 0
  fi
  echo "[$SYSTEM] attempting user-local rapidsnark build in $TOOLS/rapidsnark" >&2
  mkdir -p "$TOOLS"
  set +e
  (
    if [ ! -d "$TOOLS/rapidsnark/.git" ]; then
      git clone https://github.com/iden3/rapidsnark.git "$TOOLS/rapidsnark"
    fi
    cd "$TOOLS/rapidsnark"
    git checkout -q "$RAPIDSNARK_COMMIT"
    git submodule update --init --recursive
    ./build_gmp.sh host
    # Newer GCC releases no longer include <cstdint> transitively.
    CXXFLAGS="${CXXFLAGS:-} -include cstdint" make host
  ) >&2
  rc=$?
  set -e
  # The final install step copies a libgmp.a that is absent when the system GMP is used; the
  # prover binary is installed before that step, so its presence decides.
  if [ -x "$RAPIDSNARK_BIN" ]; then
    echo "$RAPIDSNARK_BIN"
  else
    echo "[$SYSTEM] WARN: rapidsnark build failed (rc=$rc); falling back to snarkjs" >&2
    echo ""
  fi
}

ensure_repo_and_patch() {
  mkdir -p "$BASE_WORK" "$CACHE"
  if [ ! -d "$WORK/.git" ]; then
    git clone "$REPO_URL" "$WORK"
  fi
  git -C "$WORK" fetch --all --tags --quiet || true
  git -C "$WORK" checkout -f "$PINNED_COMMIT"

  # Install circomlib@2.0.5 and circomlibjs (for camera Poseidon hashing) locally
  if [ ! -d "$WORK/circuits/node_modules/circomlib" ] || [ ! -d "$WORK/circuits/node_modules/circomlibjs" ]; then
    (cd "$WORK/circuits" && npm install --no-audit --no-fund circomlib@2.0.5 circomlibjs@0.1.7)
  fi

  # Fix hardcoded absolute circom/node_modules paths and grayscale indexing bug
  sed -i -E 's|"[^"]*/node_modules/circomlib/|"../node_modules/circomlib/|g' \
    "$WORK/circuits/base/crop.circom" "$WORK/circuits/base/grayscale.circom"
  sed -i 's/lessthens\[i\*height+j\]/lessthens[i*width+j]/g' \
    "$WORK/circuits/base/grayscale.circom"

  # Compose crop_and_hash.circom and grayscale_and_hash.circom from upstream base templates
  cat > "$WORK/circuits/base/crop_and_hash.circom" <<'CIR_EOF'
pragma circom 2.0.0;
include "./crop.circom";
include "./image_hash.circom";

template Crop_Hash(height, width, cropped_height, cropped_width, cropped_height_start, cropped_width_start) {
    signal input image[height][width][3];
    signal input cropped_image[cropped_height][cropped_width][3];
    signal output out;

    component crop_checker = Crop(height, width, cropped_height, cropped_width, cropped_height_start, cropped_width_start);
    component hash = ImageHash(height, width);

    for (var i = 0; i < height; i++)
        for (var j = 0; j < width; j++)
            for (var k = 0; k < 3; k++) {
                crop_checker.image[i][j][k] <== image[i][j][k];
                hash.in[i][j][k] <== image[i][j][k];
            }

    for (var i = 0; i < cropped_height; i++)
        for (var j = 0; j < cropped_width; j++)
            for (var k = 0; k < 3; k++)
                crop_checker.cropped_image[i][j][k] <== cropped_image[i][j][k];

    out <== hash.hash;
}
//MAIN component main{public [cropped_image]} = Crop_Hash(HFULL,WFULL,HRESIZE,WRESIZE,0,0);
CIR_EOF

  cat > "$WORK/circuits/base/grayscale_and_hash.circom" <<'CIR_EOF'
pragma circom 2.0.0;
include "./grayscale.circom";
include "./image_hash.circom";

template Grayscale_Hash(height, width) {
    signal input image[height][width][3];
    signal input gs_image[height][width];
    signal output out;

    component gs_checker = Grayscale(height, width);
    component hash = ImageHash(height, width);

    for (var i = 0; i < height; i++)
        for (var j = 0; j < width; j++) {
            for (var k = 0; k < 3; k++) {
                gs_checker.image[i][j][k] <== image[i][j][k];
                hash.in[i][j][k] <== image[i][j][k];
            }
            gs_checker.gs_image[i][j] <== gs_image[i][j];
        }

    out <== hash.hash;
}
//MAIN component main{public [gs_image]} = Grayscale_Hash(HFULL,WFULL);
CIR_EOF
}

ensure_ptau() {
  PTAU="$CACHE/pot21_final.ptau"
  if [ ! -f "$PTAU" ]; then
    echo "[$SYSTEM] downloading bn128 pot21 Powers of Tau (~2.4 GB) -> $PTAU"
    curl -fL --retry 3 -o "$PTAU.part" "$PTAU_URL" && mv "$PTAU.part" "$PTAU"
  fi
}

ensure_venv() {
  local venv="$WORK/.venv"
  if [ ! -x "$venv/bin/python" ]; then
    python3 -m venv "$venv"
    TMPDIR=/tmp PIP_CACHE_DIR=/tmp/pipcache "$venv/bin/pip" install --no-cache-dir -q numpy Pillow
  fi
}

write_camera_poseidon_js() {
  cat > "$WORK/camera_poseidon.mjs" <<'JS_EOF'
import { createRequire } from "module";
import crypto from "crypto";
import { performance } from "perf_hooks";

const require = createRequire(import.meta.url);
const { buildPoseidon } = require("./circuits/node_modules/circomlibjs");

const nTiles = parseInt(process.argv[2], 10);
const tileH = parseInt(process.argv[3], 10);
const tileW = parseInt(process.argv[4], 10);
const poseidon = await buildPoseidon();
const F = poseidon.F;

// Synthetic random RGB image bytes across nTiles
const tileBytes = tileH * tileW * 3;
const tiles = Array.from({ length: nTiles }, () => crypto.randomBytes(tileBytes));

const t0 = performance.now();
const tileHashes = [];
for (let t = 0; t < nTiles; t++) {
  const buf = tiles[t];
  const pad = (buf.length % 28) ? (28 - (buf.length % 28)) : 0;
  const total = buf.length + pad;
  const nChunks = Math.floor(total / 28);
  const chunks = new Array(nChunks);
  for (let c = 0; c < nChunks; c++) {
    let val = 0n;
    for (let b = 0; b < 28; b++) {
      const idx = c * 28 + b;
      const byte = idx < buf.length ? buf[idx] : (idx === buf.length ? 7 : 0);
      val = (val << 8n) + BigInt(byte);
    }
    chunks[c] = val;
  }
  // Poseidon(16) sponge matching poseidon_sponge.circom
  let state = 0n;
  for (let i = 0; i < nChunks; i += 15) {
    const frame = [state];
    for (let j = 0; j < 15; j++) {
      frame.push(i + j < nChunks ? chunks[i + j] : 0n);
    }
    state = F.toObject(poseidon(frame));
  }
  tileHashes.push(state);
}
// Merkle root over tile hashes (BN254 32-byte digest)
let level = tileHashes;
while (level.length > 1) {
  const next = [];
  for (let i = 0; i < level.length; i += 2) {
    const right = i + 1 < level.length ? level[i + 1] : 0n;
    next.push(F.toObject(poseidon([level[i], right])));
  }
  level = next;
}
const sec = (performance.now() - t0) / 1000.0;
console.log(`MERKLE_ROOT=${level[0]}`);
console.log(`BENCH_CAMERA_SEC=${sec.toFixed(6)}`);
console.log(`BENCH_COMMIT_BYTES=32`);
JS_EOF
}

parse_rss_kb() {
  awk -F': *' '/Maximum resident set size/ {print $2; exit}' "$1"
}

parse_wall_sec() {
  local raw
  raw="$(awk -F': ' '/Elapsed \(wall clock\) time/ {print $2; exit}' "$1")"
  awk -v s="$raw" 'BEGIN {
    n = split(s, a, ":");
    if (n == 3) printf "%.6f", a[1]*3600 + a[2]*60 + a[3];
    else if (n == 2) printf "%.6f", a[1]*60 + a[2];
    else printf "%.6f", s + 0;
  }'
}

# The C++ witness generators need nasm, GMP headers and nlohmann/json.hpp; without them only the
# much slower WASM generator is built. Install nasm and the header user-locally.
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

compile_and_setup_tile_circuit() {
  local cname="$1" tpl="$2" th="$3" tw="$4" rh="$5" rw="$6"
  local cdir="$WORK/output/compiled_${cname}"
  local sdir="$WORK/output/snarkjs_${cname}"
  mkdir -p "$WORK/circuits/tiles" "$cdir" "$sdir"

  if [ -d "$cdir/${cname}_cpp" ] && [ ! -x "$cdir/${cname}_cpp/${cname}" ]; then
    # An earlier run could not build the C++ generator (missing tools); retry it.
    (cd "$cdir/${cname}_cpp" && make -j"$(nproc)" >/dev/null 2>&1) || true
  fi
  if [ -f "$sdir/circuit_final.zkey" ] && [ -f "$sdir/verification_key.json" ] && \
     { [ -x "$cdir/${cname}_cpp/${cname}" ] || [ -f "$cdir/${cname}_js/${cname}.wasm" ]; }; then
    return 0
  fi

  local csrc="$WORK/circuits/tiles/${cname}.circom"
  sed -e "s/HFULL/${th}/g" -e "s/WFULL/${tw}/g" \
      -e "s/HRESIZE/${rh}/g" -e "s/WRESIZE/${rw}/g" \
      -e "s|//MAIN ||g" \
      "$WORK/circuits/base/${tpl}" > "$csrc"

  echo "[$SYSTEM] compiling tile circuit ${cname} (${th}x${tw} -> ${rh}x${rw})"
  (
    cd "$WORK"
    circom "$csrc" --r1cs --wasm --c --output "$cdir" -l "$WORK/circuits/node_modules" -l "$WORK/circuits/base"
    if [ -d "$cdir/${cname}_cpp" ]; then
      set +e
      (cd "$cdir/${cname}_cpp" && make -j"$(nproc)")
      set -e
    fi
    snarkjs groth16 setup "$cdir/${cname}.r1cs" "$PTAU" "$sdir/circuit_final.zkey"
    snarkjs zkey export verificationkey "$sdir/circuit_final.zkey" "$sdir/verification_key.json"
  )
}

ensure_rust_stable
ensure_node_and_snarkjs
[ "$CAMERA_ONLY" = "1" ] || ensure_circom
[ "$CAMERA_ONLY" = "1" ] || ensure_cpp_witness_deps
ensure_repo_and_patch
if [ "$CAMERA_ONLY" != "1" ]; then
  ensure_ptau
  ensure_venv
fi
write_camera_poseidon_js
[ "$CAM_NATIVE" = "1" ] && ensure_native_poseidon

RAPIDSNARK_BIN=""
[ "$CAMERA_ONLY" = "1" ] || RAPIDSNARK_BIN="$(try_build_rapidsnark)"
if [ -n "$RAPIDSNARK_BIN" ]; then
  echo "[$SYSTEM] using native rapidsnark prover: $RAPIDSNARK_BIN"
else
  echo "[$SYSTEM] using snarkjs fallback prover (set TILES_FULL=1 to run all tiles at 4MP/30MP)"
fi

TMPDIR_LOG="$WORK/.run_logs"
mkdir -p "$TMPDIR_LOG"

for sz in $SIZES; do
  # Tile dimensions satisfy (th-1)%(rh-1)==0 and (tw-1)%(rw-1)==0, and fit comfortably in pot20:
  #   1MP:  32 tiles of 33x1025 =  1,082,400 px (~1.03 MP), 2x resize/crop -> 17x513
  #   4MP:  64 tiles of 33x2049 =  4,327,488 px (~4.13 MP), 2x resize/crop -> 17x1025
  #   30MP: 450 tiles of 33x2049 = 30,427,650 px (~30.4 MP), 2x resize/crop -> 17x1025
  case "$sz" in
    1MP)  NTILES=32;  TH=33; TW=1025; RH=17; RW=513  ;;
    4MP)  NTILES=64;  TH=33; TW=2049; RH=17; RW=1025 ;;
    12MP) NTILES=356; TH=33; TW=1025; RH=17; RW=513  ;;
    30MP) NTILES=450; TH=33; TW=2049; RH=17; RW=1025 ;;
    *)
      echo "SKIP,$SYSTEM,all,$sz,unsupported size (expected 1MP 4MP 12MP 30MP)"
      continue
      ;;
  esac

  echo "[$SYSTEM] === size=$sz (${NTILES} tiles x ${TH}x${TW}) ==="

  # 1. Camera Poseidon tile hashing (skipped with SKIP_CAMERA=1)
  if [ "${SKIP_CAMERA:-0}" != "1" ]; then
  c_out="$TMPDIR_LOG/cam_${sz}.out"
  c_err="$TMPDIR_LOG/cam_${sz}.err"
  cd "$WORK"
  camera_measure "$SYSTEM" hash "$sz" bench "$c_out" "$c_err" -- node camera_poseidon.mjs "$NTILES" "$TH" "$TW"
  cd - >/dev/null
  if [ "$CAM_RC" -ne 0 ]; then
    echo "SKIP,$SYSTEM,hash,$sz,camera Poseidon hashing failed (rc=$CAM_RC)"
  else
    echo "RESULT,$SYSTEM,hash,$sz,camera,${CAM_SEC:-NA},${CAM_BYTES:-32},${CAM_RSS:-NA}"
  fi
  if [ "$CAM_NATIVE" = "1" ]; then
    camera_measure "$SYSTEM" hash-native "$sz" bench "$TMPDIR_LOG/camnat_${sz}.out" "$TMPDIR_LOG/camnat_${sz}.err" -- \
      "$NATIVE_POSEIDON_BIN" tiles "$NATIVE_POSEIDON_CONSTS" "$NTILES" "$TH" "$TW"
    if [ "$CAM_RC" -ne 0 ]; then
      echo "SKIP,$SYSTEM,hash-native,$sz,native camera hashing failed (rc=$CAM_RC)"
    else
      echo "RESULT,$SYSTEM,hash-native,$sz,camera,${CAM_SEC:-NA},${CAM_BYTES:-32},${CAM_RSS:-NA}"
    fi
  fi
  fi
  [ "$CAMERA_ONLY" = "1" ] && continue

  # 2. Unsupported blur
  echo "SKIP,$SYSTEM,blur,$sz,Trust Nobody does not implement blur (tile partitioning breaks cross-tile convolutions)"

  # 3. Guard against 3h timeout when running snarkjs fallback across 64/450 tiles
  if [ -z "$RAPIDSNARK_BIN" ] && [ "$TILES_FULL" != "1" ] && [ "$NTILES" -gt 32 ]; then
    for edit in crop grayscale resize; do
      echo "SKIP,$SYSTEM,$edit,$sz,snarkjs fallback without rapidsnark exceeds 3h walltime for ${NTILES} tiles (build rapidsnark or set TILES_FULL=1)"
    done
    continue
  fi

  # 4. Crop, Grayscale, Resize across all NTILES tiles (setup once per tile shape)
  for edit in ${TILES_EDITS:-crop grayscale resize}; do
    case "$edit" in
      crop)      tpl="crop_and_hash.circom" ;;
      grayscale) tpl="grayscale_and_hash.circom" ;;
      resize)    tpl="resize_and_hash.circom" ;;
    esac
    cname="${edit}_${TH}x${TW}"

    set +e
    compile_and_setup_tile_circuit "$cname" "$tpl" "$TH" "$TW" "$RH" "$RW"
    rc=$?
    set -e
    if [ "$rc" -ne 0 ]; then
      echo "SKIP,$SYSTEM,$edit,$sz,circuit compile/setup failed (rc=$rc; may exceed pot20)"
      continue
    fi

    cdir="$WORK/output/compiled_${cname}"
    sdir="$WORK/output/snarkjs_${cname}"
    cpp_bin="$cdir/${cname}_cpp/${cname}"
    wasm_js="$cdir/${cname}_js/generate_witness.js"
    wasm_bin="$cdir/${cname}_js/${cname}.wasm"

    total_prove=0
    total_verify=0
    total_bytes=0
    max_prove_rss=0
    max_verify_rss=0
    failed=0

    for ((t = 0; t < NTILES; t++)); do
      in_json="$TMPDIR_LOG/in_${cname}_${t}.json"
      wtns="$TMPDIR_LOG/wtns_${cname}_${t}.wtns"
      proof_json="$TMPDIR_LOG/proof_${cname}_${t}.json"
      pub_json="$TMPDIR_LOG/pub_${cname}_${t}.json"

      # Synthesize exact tile input matching the circom template
      "$WORK/.venv/bin/python" - "$edit" "$TH" "$TW" "$RH" "$RW" "$t" "$in_json" <<'PY_EOF'
import json, sys, numpy as np
edit, th, tw, rh, rw, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
rng = np.random.default_rng(1000 + seed)
img = rng.integers(0, 256, size=(th, tw, 3), dtype=np.uint8)
if edit == "resize":
    yr = (th - 1) // (rh - 1)
    xr = (tw - 1) // (rw - 1)
    rsz = img[::yr, ::xr, :]
    data = {"full_image": img.astype(str).tolist(), "resize_image": rsz.astype(str).tolist()}
elif edit == "crop":
    crp = img[:rh, :rw, :]
    data = {"image": img.astype(str).tolist(), "cropped_image": crp.astype(str).tolist()}
elif edit == "grayscale":
    gs = ((img[:, :, 0].astype(np.uint32) * 298 + img[:, :, 1].astype(np.uint32) * 587 + img[:, :, 2].astype(np.uint32) * 114) // 1000).astype(np.uint8)
    data = {"image": img.astype(str).tolist(), "gs_image": gs.astype(str).tolist()}
with open(out, "w") as f:
    json.dump(data, f)
PY_EOF

      p_err="$TMPDIR_LOG/prove_${cname}_${t}.err"
      v_err="$TMPDIR_LOG/verify_${cname}_${t}.err"

      set +e
      if [ -x "$cpp_bin" ]; then
        if [ -n "$RAPIDSNARK_BIN" ]; then
          taskset -c "$CPUS" /usr/bin/time -v bash -c \
            "\"$cpp_bin\" \"$in_json\" \"$wtns\" && \"$RAPIDSNARK_BIN\" \"$sdir/circuit_final.zkey\" \"$wtns\" \"$proof_json\" \"$pub_json\"" \
            >/dev/null 2>"$p_err"
        else
          taskset -c "$CPUS" /usr/bin/time -v bash -c \
            "\"$cpp_bin\" \"$in_json\" \"$wtns\" && snarkjs groth16 prove \"$sdir/circuit_final.zkey\" \"$wtns\" \"$proof_json\" \"$pub_json\"" \
            >/dev/null 2>"$p_err"
        fi
      else
        if [ -n "$RAPIDSNARK_BIN" ]; then
          taskset -c "$CPUS" /usr/bin/time -v bash -c \
            "node \"$wasm_js\" \"$wasm_bin\" \"$in_json\" \"$wtns\" && \"$RAPIDSNARK_BIN\" \"$sdir/circuit_final.zkey\" \"$wtns\" \"$proof_json\" \"$pub_json\"" \
            >/dev/null 2>"$p_err"
        else
          taskset -c "$CPUS" /usr/bin/time -v bash -c \
            "node \"$wasm_js\" \"$wasm_bin\" \"$in_json\" \"$wtns\" && snarkjs groth16 prove \"$sdir/circuit_final.zkey\" \"$wtns\" \"$proof_json\" \"$pub_json\"" \
            >/dev/null 2>"$p_err"
        fi
      fi
      prc=$?
      set -e
      if [ "$prc" -ne 0 ]; then
        echo "SKIP,$SYSTEM,$edit,$sz,tile $t prove failed (rc=$prc)"
        failed=1
        break
      fi

      p_s="$(parse_wall_sec "$p_err")"
      p_rss="$(parse_rss_kb "$p_err")"
      p_b="$(stat -c%s "$proof_json")"
      total_prove="$(awk "BEGIN { printf \"%.6f\", $total_prove + $p_s }")"
      total_bytes=$((total_bytes + p_b))
      [ "${p_rss:-0}" -gt "$max_prove_rss" ] && max_prove_rss="${p_rss:-0}"

      set +e
      taskset -c "$CPUS" /usr/bin/time -v \
        snarkjs groth16 verify "$sdir/verification_key.json" "$pub_json" "$proof_json" \
        >/dev/null 2>"$v_err"
      vrc=$?
      set -e
      if [ "$vrc" -ne 0 ]; then
        echo "SKIP,$SYSTEM,$edit,$sz,tile $t verify failed (rc=$vrc)"
        failed=1
        break
      fi
      v_s="$(parse_wall_sec "$v_err")"
      v_rss="$(parse_rss_kb "$v_err")"
      total_verify="$(awk "BEGIN { printf \"%.6f\", $total_verify + $v_s }")"
      [ "${v_rss:-0}" -gt "$max_verify_rss" ] && max_verify_rss="${v_rss:-0}"

      rm -f "$in_json" "$wtns" "$proof_json" "$pub_json"
    done

    if [ "$failed" -eq 0 ]; then
      echo "RESULT,$SYSTEM,$edit,$sz,prove,${total_prove},${total_bytes},${max_prove_rss}"
      echo "RESULT,$SYSTEM,$edit,$sz,verify,${total_verify},0,${max_verify_rss}"
    fi
  done
done
