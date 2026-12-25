//! Micro-benchmark harness for FIPS 204 ML-DSA-65 camera signatures.
//! Prints a machine-readable CSV row.

use std::time::Instant;
use zkd_engine::mldsa;

fn prng_pixels(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u8
        })
        .collect()
}

fn main() {
    // ---- ML-DSA-65 (FIPS 204) camera signature benchmark: median of 1000 iterations ----
    let iters: usize = std::env::var("MLDSA_BENCH_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1000);
    let median_us = |samples: &mut [f64]| -> f64 {
        samples.sort_by(|a, b| a.total_cmp(b));
        let n = samples.len();
        if n % 2 == 1 {
            samples[n / 2]
        } else {
            0.5 * (samples[n / 2 - 1] + samples[n / 2])
        }
    };

    let seed = [0xA5u8; mldsa::SEED_BYTES];
    let msg = prng_pixels(2624, 0xD111_7410);
    // Warm-up
    let (pk, sk) = mldsa::keypair_from_seed(&seed);
    let warm_sig = mldsa::sign(&sk, &msg, mldsa::CAMERA_SIG_CTX);
    assert!(mldsa::verify(&pk, &msg, mldsa::CAMERA_SIG_CTX, &warm_sig));

    let mut kg_us = Vec::with_capacity(iters);
    let mut sign_us = Vec::with_capacity(iters);
    let mut ver_us = Vec::with_capacity(iters);
    for i in 0..iters {
        let mut s = seed;
        s[0..4].copy_from_slice(&(i as u32).to_le_bytes());
        let t0 = Instant::now();
        let (_pk_i, _sk_i) = mldsa::keypair_from_seed(&s);
        kg_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t0 = Instant::now();
        let sig = mldsa::sign(&sk, &msg, mldsa::CAMERA_SIG_CTX);
        sign_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t0 = Instant::now();
        let ok = mldsa::verify(&pk, &msg, mldsa::CAMERA_SIG_CTX, &sig);
        ver_us.push(t0.elapsed().as_secs_f64() * 1e6);
        assert!(ok, "ML-DSA-65 verification failed");
    }
    println!(
        "stage,backend,iters,keygen_med_us,sign_med_us,verify_med_us,pk_bytes,sk_bytes,sig_bytes"
    );
    println!(
        "mldsa65,{},{iters},{:.1},{:.1},{:.1},{},{},{}",
        mldsa::backend_name(),
        median_us(&mut kg_us),
        median_us(&mut sign_us),
        median_us(&mut ver_us),
        mldsa::PUBLIC_KEY_BYTES,
        mldsa::SECRET_KEY_BYTES,
        mldsa::SIGNATURE_BYTES,
    );
}
