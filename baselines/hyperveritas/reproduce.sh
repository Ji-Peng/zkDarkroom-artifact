#!/usr/bin/env bash
# Idempotent reproduction script for HyperVerITAS (PoPETs 2026, Greiner-Mowery-Soni).
# Upstream: https://github.com/glgreiner/HyperVerITAS
#
# Measures:
#   - camera: multilinear PCS commit time & peak RSS (com_hash_<pcs>)
#   - prove / verify: full-system crop (50%) and grayscale proofs (hv_crop_<pcs>, hv_gray_<pcs>)
#   - blur / resize: SKIP (not implemented in HyperVerITAS)
#
# Sizes map to nearest power-of-two pixel counts required by HyperVerITAS (2^19..2^25):
#   1MP  -> 2^20 =  1,048,576 px (1024x1024)
#   4MP  -> 2^22 =  4,194,304 px (2048x2048)
#   30MP -> a 4000x7500 image (exactly 30 MP) zero-padded into the 2^25 = 4096x8192 frame,
#           which is how HyperVerITAS proves a 30 MP photo (its PIOP needs a power-of-two domain)
#   33.6MP -> 2^25 = 33,554,432 px of image content (4096x8192)
#
# Environment knobs:
#   BASE_WORK       Workspace root (default: ${TMPDIR:-/tmp}/camera-baselines)
#   SIZES           Space-separated sizes (default: "12MP 30MP")
#   CPUS            CPU list for taskset (default: 0-31)
#   TCPU            Optional -C target-cpu value
#   HV_PCS          Space-separated PCS backends: brakedown, pst, basefold, basefold_fri, zeromorph
#                   (default: "brakedown" — Mersenne-127 Brakedown, headline PQ config)
#   RUST_NIGHTLY    Nightly toolchain pin (default: nightly-2026-05-22)
#   CAMERA_ONLY     "1" to build and run only the camera commitment (com_hash_<pcs>)
#   CAM_REPS, CAM_WARMUP, CAM_PERF   Camera repetitions, see baselines/camera/camera_lib.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/camera/camera_lib.sh"

SYSTEM="hyperveritas"
REPO_URL="https://github.com/glgreiner/HyperVerITAS"
PINNED_COMMIT="915c48a29252067121832ea9c51fdaff5ec9a961"
BASE_WORK="${BASE_WORK:-${TMPDIR:-/tmp}/camera-baselines}"
WORK="$BASE_WORK/$SYSTEM"
IMPL="$WORK/hyperveritas_impl"
SIZES="${SIZES:-12MP 30MP}"
CPUS="${CPUS:-0-3}"
HV_PCS="${HV_PCS:-brakedown}"
HV_EDITS="${HV_EDITS:-crop grayscale}"
HV_SKIP_CAMERA="${HV_SKIP_CAMERA:-0}"
RUST_NIGHTLY="${RUST_NIGHTLY:-nightly-2026-05-22}"

export CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
export PATH="$CARGO_HOME/bin:$PATH"
if [ -n "${TCPU:-}" ]; then
  export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=${TCPU}"
fi

ensure_rust_nightly() {
  if ! command -v rustup >/dev/null 2>&1; then
    echo "[$SYSTEM] installing rustup into $CARGO_HOME / $RUSTUP_HOME"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --no-modify-path --default-toolchain none
    export PATH="$CARGO_HOME/bin:$PATH"
  fi
  if ! rustup toolchain list | grep -q "^${RUST_NIGHTLY}"; then
    echo "[$SYSTEM] installing Rust toolchain ${RUST_NIGHTLY}"
    rustup toolchain install "${RUST_NIGHTLY}" --profile minimal
  fi
}

ensure_repo() {
  mkdir -p "$BASE_WORK"
  if [ ! -d "$WORK/.git" ]; then
    git clone "$REPO_URL" "$WORK"
  fi
  git -C "$WORK" fetch --all --tags --quiet || true
  git -C "$WORK" checkout -f "$PINNED_COMMIT"
  git -C "$WORK" submodule update --init --recursive
}

ensure_venv() {
  local venv="$WORK/.venv"
  if [ ! -x "$venv/bin/python" ]; then
    echo "[$SYSTEM] creating Python venv for synthetic image generation"
    python3 -m venv "$venv"
    # The upstream pin numpy==1.26.1 has no wheel for Python 3.12 and later; accept newer releases.
    sed -E 's/^numpy==/numpy>=/' "$IMPL/images/requirements.txt" > "$WORK/.requirements-relaxed.txt"
    TMPDIR=/tmp PIP_CACHE_DIR=/tmp/pipcache "$venv/bin/pip" install --no-cache-dir -q \
      -r "$WORK/.requirements-relaxed.txt"
  fi
}

ensure_image_size() {
  local k="$1" content="${2:-full}"
  local img_dir="$IMPL/images"
  # The binaries read images/<kind><k>.json, so a size's content variant is recorded next to
  # them and the JSONs are regenerated when another variant is requested.
  if [ -f "$img_dir/Timings${k}.json" ] && [ -f "$img_dir/Crop${k}.json" ] && [ -f "$img_dir/Gray${k}.json" ] \
     && [ "$(cat "$img_dir/Content${k}.txt" 2>/dev/null || echo full)" = "$content" ]; then
    return 0
  fi
  echo "[$SYSTEM] generating synthetic RGB image JSONs for size 2^$k (vectorized NumPy, matching helper.py schema)"
  (
    cd "$img_dir"
    "$WORK/.venv/bin/python" - "$k" "$content" <<'PY_EOF'
import json, sys, numpy as np
size = int(sys.argv[1])
content = sys.argv[2]
parity = size % 2
dim1 = size // 2
dim2 = size // 2 + parity
rng = np.random.default_rng(100 + size)
img = rng.integers(0, 255, size=(1 << dim1, 1 << dim2, 3), dtype=np.uint8)
if content != "full":
    # A (rows x cols) photo zero-padded into the power-of-two frame.
    rows, cols = (int(v) for v in content.split("x"))
    assert rows <= img.shape[0] and cols <= img.shape[1], "content exceeds the 2^k frame"
    img[rows:, :, :] = 0
    img[:, cols:, :] = 0

def write_json(path, arr):
    h, w, _ = arr.shape
    obj = {
        "rows": w,
        "cols": h,
        "R": arr[:, :, 0].ravel().tolist(),
        "G": arr[:, :, 1].ravel().tolist(),
        "B": arr[:, :, 2].ravel().tolist(),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)

write_json(f"Timings{size}.json", img)
gray_val = np.rint(0.3 * img[:, :, 0] + 0.59 * img[:, :, 1] + 0.11 * img[:, :, 2]).astype(np.uint8)
gray = np.stack([gray_val, gray_val, gray_val], axis=-1)
write_json(f"Gray{size}.json", gray)
if size % 2 == 0:
    crop = img[0:(1 << dim1), 0:(1 << (dim1 - 1)), :]
else:
    crop = img[0:(1 << dim1), 0:(1 << dim1), :]
write_json(f"Crop{size}.json", crop)
open(f"Content{size}.txt", "w").write(content)
print(f"generation complete for size 2^{size} ({content})!")
PY_EOF
  )
}

parse_rss_kb() {
  awk -F': *' '/Maximum resident set size/ {print $2; exit}' "$1"
}

ensure_rust_nightly
ensure_repo
ensure_venv

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$IMPL/target}"
TMPDIR_LOG="$WORK/.run_logs"
mkdir -p "$TMPDIR_LOG"

for pcs in $HV_PCS; do
  sys_tag="$SYSTEM"
  [ "$pcs" != "brakedown" ] && sys_tag="${SYSTEM}-${pcs}"

  if [ "${CAMERA_ONLY:-1}" = "1" ]; then
    echo "[$sys_tag] building com_hash_${pcs} (CAMERA_ONLY)"
    (cd "$IMPL" && RUSTUP_TOOLCHAIN="$RUST_NIGHTLY" cargo build --release --example "com_hash_${pcs}")
  else
  echo "[$sys_tag] building com_hash_${pcs}, hv_crop_${pcs}, hv_gray_${pcs}"
  (
    cd "$IMPL"
    RUSTUP_TOOLCHAIN="$RUST_NIGHTLY" cargo build --release \
      --example "com_hash_${pcs}" \
      --example "hv_crop_${pcs}" \
      --example "hv_gray_${pcs}"
  )
  fi

  CAM_BIN="$CARGO_TARGET_DIR/release/examples/com_hash_${pcs}"
  CROP_BIN="$CARGO_TARGET_DIR/release/examples/hv_crop_${pcs}"
  GRAY_BIN="$CARGO_TARGET_DIR/release/examples/hv_gray_${pcs}"

  for requested in $SIZES; do
    if [ "$requested" = 12MP ]; then expanded="8.4MP 16.8MP"; else expanded="$requested"; fi
    for sz in $expanded; do
    CONTENT=full
    case "$sz" in
      1MP)        K=20 ;; # 1,048,576 px
      4MP)        K=22 ;; # 4,194,304 px
      8.4MP|2^23) K=23 ;; # 8,388,608 px (brackets 12 MP from below)
      16.8MP|2^24) K=24 ;; # 16,777,216 px (brackets 12 MP from above)
      30MP)       K=25; CONTENT=4000x7500 ;; # 30,000,000 px zero-padded to 2^25
      33.6MP)     K=25 ;; # 33,554,432 px (33.55 MP)
      19|20|21|22|23|24|25) K="$sz" ;;
      *)
        echo "SKIP,$sys_tag,all,$sz,unsupported size (HyperVerITAS supports 2^19..2^25)"
        continue
        ;;
    esac

    ensure_image_size "$K" "$CONTENT"
    echo "[$sys_tag] === size=$sz (2^$K pixels, content $CONTENT) ==="

    # 1. Camera PCS commitment
    if [ "$HV_SKIP_CAMERA" != "1" ]; then
      c_out="$TMPDIR_LOG/cam_${pcs}_${sz}.out"
      c_err="$TMPDIR_LOG/cam_${pcs}_${sz}.err"
      cd "$IMPL"
      camera_measure "$sys_tag" commit "$sz" hv "$c_out" "$c_err" -- "$CAM_BIN" "$K"
      cd - >/dev/null
      if [ "$CAM_RC" -ne 0 ]; then
        echo "SKIP,$sys_tag,commit,$sz,com_hash_${pcs} failed or OOM (rc=$CAM_RC)"
      else
        echo "RESULT,$sys_tag,commit,$sz,camera,${CAM_SEC:-NA},NA,${CAM_RSS:-NA}"
      fi
    fi
    [ "${CAMERA_ONLY:-1}" = "1" ] && continue

    # 2. Crop (50%) and Grayscale
    for edit in $HV_EDITS; do
      bin="$CROP_BIN"
      [ "$edit" = "grayscale" ] && bin="$GRAY_BIN"

      e_out="$TMPDIR_LOG/${edit}_${pcs}_${sz}.out"
      e_err="$TMPDIR_LOG/${edit}_${pcs}_${sz}.err"
      set +e
      (cd "$IMPL" && taskset -c "$CPUS" /usr/bin/time -v "$bin" "$K" >"$e_out" 2>"$e_err")
      rc=$?
      set -e
      if [ "$rc" -ne 0 ]; then
        echo "SKIP,$sys_tag,$edit,$sz,hv_${edit}_${pcs} failed or OOM (rc=$rc)"
      else
        passed="$(grep -m1 'Verifier passed!:' "$e_out" | awk '{print $NF}' || true)"
        p_sec="$(grep -m1 'PROVER TIME:' "$e_out" | sed -E 's/.*PROVER TIME:[[:space:]]*([0-9.]+).*/\1/' || true)"
        v_sec="$(grep -m1 'VERIFIER TIME:' "$e_out" | sed -E 's/.*VERIFIER TIME:[[:space:]]*([0-9.]+).*/\1/' || true)"
        p_bytes="$(grep -m1 'PROOF SIZE:' "$e_out" | sed -E 's/.*PROOF SIZE:[[:space:]]*([0-9]+).*/\1/' || true)"
        rss="$(parse_rss_kb "$e_err")"
        if [ "$passed" != "true" ]; then
          echo "[$sys_tag] WARN: Verifier passed!=${passed:-missing} for $edit $sz" >&2
        fi
        echo "RESULT,$sys_tag,$edit,$sz,prove,${p_sec:-NA},${p_bytes:-NA},${rss:-NA}"
        echo "RESULT,$sys_tag,$edit,$sz,verify,${v_sec:-NA},0,NA"
      fi
    done

    # 3. Unsupported edits
    echo "SKIP,$sys_tag,blur,$sz,HyperVerITAS only implements affine crop and grayscale IOPs"
    echo "SKIP,$sys_tag,resize,$sz,HyperVerITAS only implements affine crop and grayscale IOPs"
    done
  done
done
