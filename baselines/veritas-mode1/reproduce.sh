#!/usr/bin/env bash
# Idempotent reproduction script for VerITAS Mode 1 (Ajtai lattice hash + Plonky2 FRI).
# Upstream: https://github.com/zk-VerITAS/VerITAS (S&P 2025, Datta-Chen-Boneh).
#
# Measures:
#   - camera: 3-channel streaming LCG Ajtai lattice hash + Poseidon digest (128xP)
#   - prove / verify: Plonky2 FRI range + sumcheck preimage proof (examples/veritas.rs)
#
# Note: Mode 1 edit circuits (crop, grayscale, blur, resize) are identical to Mode 2's
# Plonky2 edit circuits and are measured in baselines/veritas-mode2/reproduce.sh to avoid
#
# Environment knobs:
#   BASE_WORK       Workspace root (default: ${TMPDIR:-/tmp}/camera-baselines)
#   SIZES           Space-separated sizes (default: "12MP 30MP")
#   CPUS            CPU list for taskset (default: 0-31)
#   TCPU            Optional -C target-cpu value (e.g. znver5, neoverse-n1)
#   RUST_NIGHTLY    Nightly toolchain pin (default: nightly-2026-05-22)
#   VERITAS_ZK      "true" (default, blinding FRI) or "false" (non-ZK FRI)
#   CAMERA_ONLY     "1" to run only the camera hash (skip the Mode 1 proof)
#   SKIP_CAMERA     "1" to skip the camera hash and time only the edit-time proof (needs CAMERA_ONLY=0)
#   CAM_THREADS     Camera hash threads (default 1, the upstream sequential loop; >1 splits
#                   the pixels across threads with LCG jump-ahead, same digest)
#   CAM_REPS, CAM_WARMUP, CAM_PERF   Camera repetitions, see baselines/camera/camera_lib.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/camera/camera_lib.sh"

SYSTEM="veritas-mode1"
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

write_camera_example() {
  cat > "$WORK/examples/camera_ajtai.rs" <<'RS_EOF'
use plonky2::field::goldilocks_field::GoldilocksField;
use plonky2::field::types::{Field, Field64, PrimeField64};
use plonky2::hash::poseidon::PoseidonHash;
use plonky2::plonk::config::Hasher;
use rand::rngs::OsRng;
use rand::Rng;
use std::env;
use std::time::Instant;

const HASH_LENGTH: usize = 128;
const X_INIT: u128 = 3091352403337663489;
const A_CONSTANT: u128 = 3935559000370003845;
const C_CONSTANT: u128 = 2691343689449507681;

type F = GoldilocksField;
type Acc = ([F; HASH_LENGTH], [F; HASH_LENGTH], [F; HASH_LENGTH]);

/// Upstream's streaming Ajtai hash loop over pixels [p0, p1) starting from LCG state x.
fn hash_range(rgb: &[u8], p0: usize, p1: usize, mut x: u128) -> Acc {
    let mut h_r = [F::ZERO; HASH_LENGTH];
    let mut h_g = [F::ZERO; HASH_LENGTH];
    let mut h_b = [F::ZERO; HASH_LENGTH];
    for p in p0..p1 {
        let vr = F::from_canonical_u64(rgb[3 * p] as u64);
        let vg = F::from_canonical_u64(rgb[3 * p + 1] as u64);
        let vb = F::from_canonical_u64(rgb[3 * p + 2] as u64);
        for j in 0..HASH_LENGTH {
            x = (A_CONSTANT.wrapping_mul(x).wrapping_add(C_CONSTANT)) & 0xffffffffffffffff;
            let x1 = x >> 32;
            x = (A_CONSTANT.wrapping_mul(x).wrapping_add(C_CONSTANT)) & 0xffffffffffffffff;
            let x2 = ((x & 0xffffffff00000000) + x1) & 0xffffffffffffffff;
            let a = F::from_canonical_u64((x2 as u64) % F::ORDER);
            h_r[j] += a * vr;
            h_g[j] += a * vg;
            h_b[j] += a * vb;
        }
    }
    (h_r, h_g, h_b)
}

/// Advance the LCG x -> (A x + C) mod 2^64 by n steps.
fn lcg_jump(x: u128, mut n: u64) -> u128 {
    let (mut a, mut c, mut x) = (A_CONSTANT as u64, C_CONSTANT as u64, x as u64);
    while n > 0 {
        if n & 1 == 1 {
            x = a.wrapping_mul(x).wrapping_add(c);
        }
        c = a.wrapping_mul(c).wrapping_add(c);
        a = a.wrapping_mul(a);
        n >>= 1;
    }
    x as u128
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let pixels: usize = args.get(1).expect("usage: camera_ajtai <pixels>").parse().unwrap();

    // Generate synthetic 8-bit RGB image outside timed camera streaming loop,
    // then stream pixel-by-pixel with O(HASH_LENGTH) working state as on a camera.
    let threads: usize = env::var("CAM_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
    let mut rng = OsRng;
    let mut rgb = vec![0u8; pixels * 3];
    rng.fill(&mut rgb[..]);

    let t0 = Instant::now();
    let (h_r, h_g, h_b) = if threads == 1 {
        hash_range(&rgb, 0, pixels, X_INIT)
    } else {
        // Each pixel consumes 2 * HASH_LENGTH LCG steps, so a pixel range starts from the
        // initial state advanced by 2 * HASH_LENGTH * first_pixel steps; the partial Ajtai
        // sums add up to the sequential result.
        let per = pixels.div_ceil(threads);
        let parts: Vec<_> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|k| {
                    let (p0, p1) = ((k * per).min(pixels), ((k + 1) * per).min(pixels));
                    let rgb = &rgb;
                    sc.spawn(move || hash_range(rgb, p0, p1, lcg_jump(X_INIT, (2 * HASH_LENGTH * p0) as u64)))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut acc = ([F::ZERO; HASH_LENGTH], [F::ZERO; HASH_LENGTH], [F::ZERO; HASH_LENGTH]);
        for (r, g, b) in parts {
            for j in 0..HASH_LENGTH {
                acc.0[j] += r[j];
                acc.1[j] += g[j];
                acc.2[j] += b[j];
            }
        }
        acc
    };
    let mut digest_in = Vec::with_capacity(HASH_LENGTH * 3);
    digest_in.extend_from_slice(&h_r);
    digest_in.extend_from_slice(&h_g);
    digest_in.extend_from_slice(&h_b);
    let poseidon_out = PoseidonHash::hash_no_pad(&digest_in);
    let sec = t0.elapsed().as_secs_f64();

    // Prevent dead-code elimination; 32-byte Poseidon digest over 3x1024 B Ajtai hash.
    println!("POSEIDON_DIGEST={:?}", poseidon_out.elements[0].to_canonical_u64());
    println!("BENCH_THREADS={}", threads);
    println!("BENCH_CAMERA_SEC={:.6}", sec);
    println!("BENCH_COMMIT_BYTES=32");
}
RS_EOF
}

patch_veritas_example() {
  local pixels="$1"
  local degree="$2"
  local zk_flag="$3"

  git -C "$WORK" checkout -f -- examples/veritas.rs
  python3 - "$WORK/examples/veritas.rs" "$pixels" "$degree" "$zk_flag" <<'PY_EOF'
import sys, re

path, pixels, degree, zk_flag = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
src = open(path, "r").read()

src = re.sub(r'^static PIXELS\s*:\s*usize\s*=.*', f'static PIXELS : usize = {pixels};', src, flags=re.M)
src = re.sub(r'^static EXPONENT\s*:\s*u32\s*=.*', 'static EXPONENT : u32 = 8;', src, flags=re.M)
src = re.sub(r'^const DEGREE\s*:\s*usize\s*=.*', f'const DEGREE : usize = {degree};', src, flags=re.M)
src = re.sub(r'^const USE_ZK\s*:\s*bool\s*=.*', f'const USE_ZK : bool = {zk_flag};', src, flags=re.M)

# Inject exact Instant timings and FRI proof-size accounting into main()
old_prove = '    // Prover\n    let (fri_openings, merkle_caps, opening_proof, mut last) = prove(start, start, rate_bits, cap_height, omega, &fft_root_table);\n    last = print_time_since(start, last, "proving done");'
new_prove = '''    // Prover
    let t_prove = std::time::Instant::now();
    let (fri_openings, merkle_caps, opening_proof, mut last) = prove(start, start, rate_bits, cap_height, omega, &fft_root_table);
    let prove_sec = t_prove.elapsed().as_secs_f64();
    last = print_time_since(start, last, "proving done");

    // Exact FRI proof size accounting (Goldilocks=8B, QuadraticExtension=16B)
    let mut n_gold: usize = 0;
    let mut n_quad: usize = 0;
    for b in &fri_openings.batches {
        n_quad += b.values.len();
    }
    for cap in &merkle_caps {
        n_gold += cap.0.len() * 4;
    }
    for cap in &opening_proof.commit_phase_merkle_caps {
        n_gold += cap.0.len() * 4;
    }
    n_quad += opening_proof.final_poly.coeffs.len();
    n_gold += 1; // pow_witness
    for qr in &opening_proof.query_round_proofs {
        for (vals, mp) in &qr.initial_trees_proof.evals_proofs {
            n_gold += vals.len();
            n_gold += mp.siblings.len() * 4;
        }
        for step in &qr.steps {
            n_quad += step.evals.len();
            n_gold += step.merkle_proof.siblings.len() * 4;
        }
    }
    let proof_bytes = n_gold * 8 + n_quad * 16;
    println!("BENCH_PROVE_SEC={:.6}", prove_sec);
    println!("BENCH_PROOF_BYTES={}", proof_bytes);
    let t_verify = std::time::Instant::now();'''

assert old_prove in src, "expected Prover block not found in examples/veritas.rs"
src = src.replace(old_prove, new_prove, 1)

old_end = '_ = print_time_since(start, last, "verification done");'
new_end = '''let verify_sec = t_verify.elapsed().as_secs_f64();
    println!("BENCH_VERIFY_SEC={:.6}", verify_sec);
    _ = print_time_since(start, last, "verification done");'''
assert old_end in src, "expected verification done line not found in examples/veritas.rs"
src = src.replace(old_end, new_end, 1)

open(path, "w").write(src)
PY_EOF
}

generate_input_txt() {
  local pixels="$1"
  local out="$WORK/orig_image_${pixels}_8.txt"
  if [ -f "$out" ] && [ "$(wc -l < "$out")" -eq "$pixels" ]; then
    return 0
  fi
  echo "[$SYSTEM] generating synthetic 8-bit pixel input ($pixels entries) -> $out"
  python3 - "$out" "$pixels" <<'PY_EOF'
import os, sys
out, n = sys.argv[1], int(sys.argv[2])
chunk = 1_000_000
with open(out, "w", buffering=1 << 22) as f:
    rem = n
    while rem > 0:
        k = min(rem, chunk)
        raw = os.urandom(k)
        f.write("\n".join(map(str, raw)) + "\n")
        rem -= k
PY_EOF
}

ensure_rust_nightly
ensure_repo
write_camera_example

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORK/target}"
echo "[$SYSTEM] building camera_ajtai with $RUST_NIGHTLY (RUSTFLAGS=${RUSTFLAGS:-})"
(cd "$WORK" && RUSTUP_TOOLCHAIN="$RUST_NIGHTLY" cargo build --release --example camera_ajtai)
CAM_BIN="$CARGO_TARGET_DIR/release/examples/camera_ajtai"

TMPDIR_LOG="$WORK/.run_logs"
mkdir -p "$TMPDIR_LOG"

for sz in $SIZES; do
  case "$sz" in
    1MP)  PIXELS=1000000;  DEGREE=1048576  ;; # 2^20
    4MP)  PIXELS=4000000;  DEGREE=4194304  ;; # 2^22
    12MP) PIXELS=12000000; DEGREE=16777216 ;; # 4000x3000, 2^24
    30MP) PIXELS=30000000; DEGREE=33554432 ;; # 2^25
    *)
      echo "SKIP,$SYSTEM,hash,$sz,unsupported size label (expected 1MP 4MP 12MP 30MP)"
      continue
      ;;
  esac

  echo "[$SYSTEM] === size=$sz (PIXELS=$PIXELS, DEGREE=$DEGREE, USE_ZK=$VERITAS_ZK) ==="

  # 1. Camera-side Ajtai + Poseidon hash
  cam_out="$TMPDIR_LOG/cam_${sz}.out"
  cam_err="$TMPDIR_LOG/cam_${sz}.err"
  cam_edit=hash
  [ "${CAM_THREADS:-1}" != "1" ] && cam_edit="hash-${CAM_THREADS}t"
  if [ "${SKIP_CAMERA:-0}" != "1" ]; then
    cd "$WORK"
    camera_measure "$SYSTEM" "$cam_edit" "$sz" bench "$cam_out" "$cam_err" -- "$CAM_BIN" "$PIXELS"
    cd - >/dev/null
    if [ "$CAM_RC" -ne 0 ]; then
      echo "SKIP,$SYSTEM,$cam_edit,$sz,camera_ajtai failed (rc=$CAM_RC)"
    else
      echo "RESULT,$SYSTEM,$cam_edit,$sz,camera,${CAM_SEC:-NA},${CAM_BYTES:-32},${CAM_RSS:-NA}"
    fi
  fi
  [ "${CAMERA_ONLY:-1}" = "1" ] && continue

  # 2. Mode 1 FRI hash-preimage proof (1 channel; VerITAS paper runs 3 RGB channels in parallel)
  generate_input_txt "$PIXELS"
  patch_veritas_example "$PIXELS" "$DEGREE" "$VERITAS_ZK"
  echo "[$SYSTEM] building examples/veritas.rs for $sz"
  (cd "$WORK" && RUSTUP_TOOLCHAIN="$RUST_NIGHTLY" cargo build --release --example veritas)
  VER_BIN="$CARGO_TARGET_DIR/release/examples/veritas"

  v_out="$TMPDIR_LOG/veritas_${sz}.out"
  v_err="$TMPDIR_LOG/veritas_${sz}.err"
  set +e
  (cd "$WORK" && taskset -c "$CPUS" /usr/bin/time -v "$VER_BIN" >"$v_out" 2>"$v_err")
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    echo "SKIP,$SYSTEM,hash,$sz,veritas Mode 1 failed or OOM (rc=$rc)"
  else
    p_sec="$(awk -F= '/^BENCH_PROVE_SEC=/ {print $2; exit}' "$v_out")"
    v_sec="$(awk -F= '/^BENCH_VERIFY_SEC=/ {print $2; exit}' "$v_out")"
    p_bytes="$(awk -F= '/^BENCH_PROOF_BYTES=/ {print $2; exit}' "$v_out")"
    rss="$(parse_rss_kb "$v_err")"
    echo "RESULT,$SYSTEM,hash,$sz,prove,${p_sec:-NA},${p_bytes:-NA},${rss:-NA}"
    echo "RESULT,$SYSTEM,hash,$sz,verify,${v_sec:-NA},0,NA"
  fi
done
