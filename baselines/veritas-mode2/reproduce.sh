#!/usr/bin/env bash
# Idempotent reproduction script for VerITAS Mode 2 (FRI polynomial commitment at camera
# + Plonky2 edit circuits for crop, grayscale, blur, resize).
# Upstream: https://github.com/zk-VerITAS/VerITAS (S&P 2025, Datta-Chen-Boneh).
#
# Caveats (from inspecting upstream code):
#   - Upstream has no standalone Mode 2 FRI camera binary; we add examples/camera_fri_commit.rs
#     invoking Plonky2's PolynomialBatch::from_coeffs on 3 random 8-bit RGB channels.
#   - Upstream examples/{crop,blur,resize}.rs are single-channel circuits (gray.rs is 3-channel
#     RGB) and omit cross-polynomial copy-constraint binding to the camera FRI commitment.
#   - At 30MP, gray.rs and blur.rs allocate full-image Plonky2 circuits and may OOM; OOMs are
#     caught and emitted as SKIP lines.
#
# Environment knobs:
#   BASE_WORK       Workspace root (default: ${TMPDIR:-/tmp}/camera-baselines)
#   SIZES           Space-separated sizes (default: "12MP 30MP")
#   CPUS            CPU list for taskset (default: 0-31)
#   TCPU            Optional -C target-cpu value
#   RUST_NIGHTLY    Nightly toolchain pin (default: nightly-2026-05-22)
#   VERITAS_ZK      "true" (default) or "false"
#   SKIP_CAMERA     "1" to skip the camera commitment and time only the edit circuits (needs CAMERA_ONLY=0)
#   VERITAS_EDITS  Space-separated edit circuits (default: "crop resize grayscale blur")
#   CAMERA_ONLY     "1" to run only the camera FRI commitment (skip the edit circuits)
#   CAM_REPS, CAM_WARMUP, CAM_PERF   Camera repetitions, see baselines/camera/camera_lib.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/camera/camera_lib.sh"

SYSTEM="veritas-mode2"
REPO_URL="https://github.com/zk-VerITAS/VerITAS"
PINNED_COMMIT="9947301146297c883e3c515c367e264eaee24178"
BASE_WORK="${BASE_WORK:-${TMPDIR:-/tmp}/camera-baselines}"
WORK="$BASE_WORK/$SYSTEM"
SIZES="${SIZES:-12MP 30MP}"
CPUS="${CPUS:-0-3}"
RUST_NIGHTLY="${RUST_NIGHTLY:-nightly-2026-05-22}"
VERITAS_ZK="${VERITAS_ZK:-true}"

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
}

parse_rss_kb() {
  awk -F': *' '/Maximum resident set size/ {print $2; exit}' "$1"
}

write_camera_fri_example() {
  cat > "$WORK/examples/camera_fri_commit.rs" <<'RS_EOF'
use core::cmp::max;
use plonky2::field::fft::fft_root_table;
use plonky2::field::goldilocks_field::GoldilocksField;
use plonky2::field::polynomial::PolynomialValues;
use plonky2::field::types::Field;
use plonky2::fri::oracle::PolynomialBatch;
use plonky2::plonk::config::{GenericConfig, PoseidonGoldilocksConfig};
use plonky2::util::timing::TimingTree;
use plonky2::util::{log2_ceil, log2_strict};
use rand::rngs::OsRng;
use rand::Rng;
use std::env;
use std::time::Instant;

fn main() {
    const D: usize = 2;
    type C = PoseidonGoldilocksConfig;
    type F = <C as GenericConfig<D>>::F;

    let args: Vec<String> = env::args().collect();
    let pixels: usize = args.get(1).expect("usage: camera_fri_commit <pixels> <use_zk>").parse().unwrap();
    let use_zk: bool = args.get(2).map(|s| s == "true").unwrap_or(true);

    let degree = pixels.next_power_of_two();
    let degree_bits = log2_strict(degree);
    let rate_bits = 2;
    let cap_height = 4;
    let max_quotient_degree_factor = 4;
    let max_fft_points = 1 << (degree_bits + max(rate_bits, log2_ceil(max_quotient_degree_factor)));

    let mut rng = OsRng;
    let mut r_vals = vec![F::ZERO; degree];
    let mut g_vals = vec![F::ZERO; degree];
    let mut b_vals = vec![F::ZERO; degree];
    for i in 0..pixels {
        r_vals[i] = GoldilocksField(rng.gen_range(0..256u64));
        g_vals[i] = GoldilocksField(rng.gen_range(0..256u64));
        b_vals[i] = GoldilocksField(rng.gen_range(0..256u64));
    }

    let fft_table = fft_root_table(max_fft_points);
    let t0 = Instant::now();
    let polys = vec![
        PolynomialValues::new(r_vals).ifft(),
        PolynomialValues::new(g_vals).ifft(),
        PolynomialValues::new(b_vals).ifft(),
    ];
    let commit = PolynomialBatch::<F, C, D>::from_coeffs(
        polys,
        rate_bits,
        use_zk,
        cap_height,
        &mut TimingTree::default(),
        Some(&fft_table),
    );
    let sec = t0.elapsed().as_secs_f64();
    let cap_bytes = commit.merkle_tree.cap.0.len() * 4 * 8;
    println!("BENCH_CAMERA_SEC={:.6}", sec);
    println!("BENCH_COMMIT_BYTES={}", cap_bytes);
}
RS_EOF
}

patch_edit_example() {
  local edit="$1"
  local w="$2" h="$3" ow="$4" oh="$5" bw="$6" bh="$7"
  local pixels=$((w * h))
  local out_pixels=$((ow * oh))

  case "$edit" in
    crop)
      git -C "$WORK" checkout -f -- examples/crop.rs
      python3 - "$WORK/examples/crop.rs" "$pixels" "$out_pixels" "$VERITAS_ZK" <<'PY_EOF'
import sys, re
path, old_sz, new_sz, zk = sys.argv[1:]
src = open(path).read()
src = re.sub(r'^static OLD_SIZE\s*:\s*usize\s*=.*', f'static OLD_SIZE : usize = {old_sz};', src, flags=re.M)
src = re.sub(r'^static NEW_SIZE\s*:\s*usize\s*=.*', f'static NEW_SIZE : usize = {new_sz};', src, flags=re.M)
src = src.replace('config.zero_knowledge = true;', f'config.zero_knowledge = {zk};')
src = src.replace(
    '    let proof = data.prove(pw)?;\n    let compressed_proof = data.compress(proof)?;',
    '    let t_prove = std::time::Instant::now();\n    let proof = data.prove(pw)?;\n    let compressed_proof = data.compress(proof)?;\n    let prove_sec = t_prove.elapsed().as_secs_f64();\n    let proof_bytes = compressed_proof.to_bytes().len().saturating_sub(compressed_proof.public_inputs.len() * 8);\n    println!("BENCH_PROVE_SEC={:.6}", prove_sec);\n    println!("BENCH_PROOF_BYTES={}", proof_bytes);\n    let t_verify = std::time::Instant::now();'
)
src = src.replace(
    '    _ = print_time_since(last, "verify done");',
    '    println!("BENCH_VERIFY_SEC={:.6}", t_verify.elapsed().as_secs_f64());\n    _ = print_time_since(last, "verify done");'
)
open(path, "w").write(src)
PY_EOF
      ;;
    grayscale)
      git -C "$WORK" checkout -f -- examples/gray.rs
      python3 - "$WORK/examples/gray.rs" "$pixels" "$VERITAS_ZK" <<'PY_EOF'
import sys, re
path, pixels, zk = sys.argv[1:]
src = open(path).read()
src = re.sub(r'^static PIXELS\s*:\s*usize\s*=.*', f'static PIXELS : usize = {pixels};', src, flags=re.M)
src = src.replace('config.zero_knowledge = true;', f'config.zero_knowledge = {zk};')
src = src.replace(
    '    let proof = data.prove(pw)?;',
    '    let t_prove = std::time::Instant::now();\n    let proof = data.prove(pw)?;\n    let prove_sec = t_prove.elapsed().as_secs_f64();\n    let proof_bytes = proof.to_bytes().len().saturating_sub(proof.public_inputs.len() * 8);\n    println!("BENCH_PROVE_SEC={:.6}", prove_sec);\n    println!("BENCH_PROOF_BYTES={}", proof_bytes);\n    let t_verify = std::time::Instant::now();'
)
src = src.replace(
    '    _ = print_time_since(last, "verify done");',
    '    println!("BENCH_VERIFY_SEC={:.6}", t_verify.elapsed().as_secs_f64());\n    _ = print_time_since(last, "verify done");'
)
open(path, "w").write(src)
PY_EOF
      ;;
    blur)
      git -C "$WORK" checkout -f -- examples/blur.rs
      python3 - "$WORK/examples/blur.rs" "$h" "$w" "$bh" "$bw" "$VERITAS_ZK" <<'PY_EOF'
import sys, re
path, h, w, bh, bw, zk = sys.argv[1:]
src = open(path).read()
src = re.sub(r'^static H\s*:\s*usize\s*=.*', f'static H : usize = {h};', src, flags=re.M)
src = re.sub(r'^static W\s*:\s*usize\s*=.*', f'static W : usize = {w};', src, flags=re.M)
src = re.sub(r'^static BLUR_H\s*:\s*usize\s*=.*', f'static BLUR_H : usize = {bh};', src, flags=re.M)
src = re.sub(r'^static BLUR_W\s*:\s*usize\s*=.*', f'static BLUR_W : usize = {bw};', src, flags=re.M)
src = src.replace(
    '    let config = CircuitConfig::standard_recursion_config();',
    f'    let mut config = CircuitConfig::standard_recursion_config();\n    config.zero_knowledge = {zk};'
)
src = src.replace(
    '    let proof = data.prove(pw)?;',
    '    let t_prove = std::time::Instant::now();\n    let proof = data.prove(pw)?;\n    let prove_sec = t_prove.elapsed().as_secs_f64();\n    let proof_bytes = proof.to_bytes().len().saturating_sub(proof.public_inputs.len() * 8);\n    println!("BENCH_PROVE_SEC={:.6}", prove_sec);\n    println!("BENCH_PROOF_BYTES={}", proof_bytes);\n    let t_verify = std::time::Instant::now();'
)
src = src.replace(
    '    _ = print_time_since(last, "verify done");',
    '    println!("BENCH_VERIFY_SEC={:.6}", t_verify.elapsed().as_secs_f64());\n    _ = print_time_since(last, "verify done");'
)
open(path, "w").write(src)
PY_EOF
      ;;
    resize)
      git -C "$WORK" checkout -f -- examples/resize.rs
      python3 - "$WORK/examples/resize.rs" "$h" "$w" "$oh" "$ow" "$VERITAS_ZK" <<'PY_EOF'
import sys, re
path, h, w, oh, ow, zk = sys.argv[1:]
src = open(path).read()
src = re.sub(r'^static H_ORIG\s*:\s*usize\s*=.*', f'static H_ORIG : usize = {h};', src, count=1, flags=re.M)
src = re.sub(r'^static W_ORIG\s*:\s*usize\s*=.*', f'static W_ORIG : usize = {w};', src, count=1, flags=re.M)
src = re.sub(r'^static H_NEW\s*:\s*usize\s*=.*', f'static H_NEW : usize = {oh};', src, count=1, flags=re.M)
src = re.sub(r'^static W_NEW\s*:\s*usize\s*=.*', f'static W_NEW : usize = {ow};', src, count=1, flags=re.M)
src = src.replace('config.zero_knowledge = true;', f'config.zero_knowledge = {zk};')
src = src.replace(
    '    let proof = data.prove(pw)?;',
    '    let t_prove = std::time::Instant::now();\n    let proof = data.prove(pw)?;\n    let prove_sec = t_prove.elapsed().as_secs_f64();\n    let proof_bytes = proof.to_bytes().len().saturating_sub(proof.public_inputs.len() * 8);\n    println!("BENCH_PROVE_SEC={:.6}", prove_sec);\n    println!("BENCH_PROOF_BYTES={}", proof_bytes);\n    let t_verify = std::time::Instant::now();'
)
src = src.replace(
    '    _ = print_time_since(last, "verify done");',
    '    println!("BENCH_VERIFY_SEC={:.6}", t_verify.elapsed().as_secs_f64());\n    _ = print_time_since(last, "verify done");'
)
open(path, "w").write(src)
PY_EOF
      ;;
  esac
}

ensure_rust_nightly
ensure_repo
write_camera_fri_example

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORK/target}"
(cd "$WORK" && RUSTUP_TOOLCHAIN="$RUST_NIGHTLY" cargo build --release --example camera_fri_commit)
CAM_BIN="$CARGO_TARGET_DIR/release/examples/camera_fri_commit"

TMPDIR_LOG="$WORK/.run_logs"
mkdir -p "$TMPDIR_LOG"

for sz in $SIZES; do
  case "$sz" in
    1MP)  W=1000; H=1000; OW=500;  OH=500;  BW=250;  BH=250  ;;
    4MP)  W=2000; H=2000; OW=1000; OH=1000; BW=500;  BH=500  ;;
    12MP) W=4000; H=3000; OW=2000; OH=1500; BW=1000; BH=750  ;;
    30MP) W=4976; H=6632; OW=1365; OH=2048; BW=1000; BH=1000 ;;
    *)
      echo "SKIP,$SYSTEM,all,$sz,unsupported size label (expected 1MP 4MP 12MP 30MP)"
      continue
      ;;
  esac
  PIXELS=$((W * H))
  echo "[$SYSTEM] === size=$sz (${W}x${H}=${PIXELS} px, out=${OW}x${OH}, blur=${BW}x${BH}) ==="

  # 1. Mode 2 camera-side FRI polynomial commitment (3 RGB channels)
  cam_out="$TMPDIR_LOG/cam_${sz}.out"
  cam_err="$TMPDIR_LOG/cam_${sz}.err"
  if [ "${SKIP_CAMERA:-0}" != "1" ]; then
    cd "$WORK"
    camera_measure "$SYSTEM" commit "$sz" bench "$cam_out" "$cam_err" -- "$CAM_BIN" "$PIXELS" "$VERITAS_ZK"
    cd - >/dev/null
    if [ "$CAM_RC" -ne 0 ]; then
      echo "SKIP,$SYSTEM,commit,$sz,camera FRI commit failed or OOM (rc=$CAM_RC)"
    else
      echo "RESULT,$SYSTEM,commit,$sz,camera,${CAM_SEC:-NA},${CAM_BYTES:-NA},${CAM_RSS:-NA}"
    fi
  fi
  [ "${CAMERA_ONLY:-1}" = "1" ] && continue

  # 2. Plonky2 edit circuits (run lighter crop/resize before memory-heavy grayscale/blur)
  for edit in ${VERITAS_EDITS:-crop resize grayscale blur}; do
    ex_name="$edit"
    [ "$edit" = "grayscale" ] && ex_name="gray"
    patch_edit_example "$edit" "$W" "$H" "$OW" "$OH" "$BW" "$BH"
    (cd "$WORK" && RUSTUP_TOOLCHAIN="$RUST_NIGHTLY" cargo build --release --example "$ex_name")
    EBIN="$CARGO_TARGET_DIR/release/examples/$ex_name"

    e_out="$TMPDIR_LOG/${edit}_${sz}.out"
    e_err="$TMPDIR_LOG/${edit}_${sz}.err"
    set +e
    (cd "$WORK" && taskset -c "$CPUS" /usr/bin/time -v "$EBIN" >"$e_out" 2>"$e_err")
    rc=$?
    set -e
    if [ "$rc" -ne 0 ]; then
      echo "SKIP,$SYSTEM,$edit,$sz,edit circuit failed or OOM (rc=$rc)"
    else
      p_sec="$(awk -F= '/^BENCH_PROVE_SEC=/ {print $2; exit}' "$e_out")"
      v_sec="$(awk -F= '/^BENCH_VERIFY_SEC=/ {print $2; exit}' "$e_out")"
      p_bytes="$(awk -F= '/^BENCH_PROOF_BYTES=/ {print $2; exit}' "$e_out")"
      rss="$(parse_rss_kb "$e_err")"
      echo "RESULT,$SYSTEM,$edit,$sz,prove,${p_sec:-NA},${p_bytes:-NA},${rss:-NA}"
      echo "RESULT,$SYSTEM,$edit,$sz,verify,${v_sec:-NA},0,NA"
    fi
  done
done
