//! Camera-side signer benchmark under the camera-processor envelope (4 cores).
//!
//! Commits a 30 MP RGB frame with the two-level streaming Ajtai signer, once on a single
//! core (`StreamSigner`) and once with `CAM_THREADS` threads (default 4), and prints the
//! median over `BENCH_REPS` runs after one warm-up. Run it pinned to four cores
//! (`taskset -c 0-3`) on the ARM node and project to the camera CPU from the result.
//!
//! Env: `CAM_MP` (megapixels, default 30), `CAM_THREADS` (default 4), `BENCH_REPS` (default 5),
//! `GH_KAPPA`/`GH_KAPPA2` (default 12/5, honest-camera profile), `CAM_SKIP_SLOW` (skip the
//! streaming signer rows and time only `commit_frame_fast`).

use std::time::Instant;
use zkd_engine::greyhound;
use zkd_engine::ring::D;
use zkd_engine::signer;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).filter(|&n| n > 0).unwrap_or(d)
}

fn prng_pixels(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u8
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let mp: f64 = std::env::var("CAM_MP").ok().and_then(|s| s.parse().ok()).unwrap_or(30.0);
    let threads = env_usize("CAM_THREADS", 4);
    let reps = env_usize("BENCH_REPS", 5);
    let kappa = env_usize("GH_KAPPA", 12);
    let kappa2 = env_usize("GH_KAPPA2", 5);

    let m_pix = (mp * 1_000_000.0) as usize;
    let values = (3 * m_pix).div_ceil(D) * D;
    let n_ring = values / D;
    // Registered camera geometries: 30 MP (6000x5000x3) and 12 MP (4000x3000x3).
    let (m_chunk, r_chunks) = if (mp - 30.0).abs() < 1e-9 {
        (8192usize, 172usize)
    } else if (mp - 12.0).abs() < 1e-9 {
        (4096usize, 138usize)
    } else {
        let r = (((n_ring as f64) / 51.2).sqrt().ceil() as usize).max(1);
        (n_ring.div_ceil(r), r)
    };
    let p = greyhound::Params {
        kappa,
        kappa2,
        m: m_chunk,
        r: r_chunks,
        seed_a: 0xC0FFEE,
        seed_b: 0x0C0F_FEEB,
        beta_sq: 0,
        linf_cap: 0,
    };
    let n_px = if (mp - 12.0).abs() < 1e-9 { 36_000_000 } else { m_chunk * r_chunks * D };
    let px = prng_pixels(n_px, 0xABCDEF);
    println!(
        "# camera_bench mp={mp} values={} m={m_chunk} r={r_chunks} kappa={kappa} kappa2={kappa2} reps={reps}",
        px.len()
    );
    println!("# signer working memory: {} bytes", signer::StreamSigner::working_memory_bytes(&p));
    println!("stage,threads,median_s,min_s,max_s");

    let skip_slow = std::env::var_os("CAM_SKIP_SLOW").is_some();
    for &th in &[1usize, threads] {
        if skip_slow {
            break;
        }
        let mut ts = Vec::with_capacity(reps);
        for rep in 0..=reps {
            let t = Instant::now();
            let u = if th == 1 {
                let mut s = signer::StreamSigner::new(&p);
                s.absorb(&px);
                s.finish()
            } else {
                signer::commit_two_level_parallel(&px, &p, th)
            };
            let secs = t.elapsed().as_secs_f64();
            std::hint::black_box(&u);
            if rep > 0 {
                ts.push(secs);
            }
        }
        let (mn, mx) = ts.iter().fold((f64::MAX, 0.0f64), |(a, b), &x| (a.min(x), b.max(x)));
        println!("signer2,{th},{:.4},{mn:.4},{mx:.4}", median(ts));
    }

    for &th in &[1usize, threads] {
        let mut ts = Vec::with_capacity(reps);
        for rep in 0..=reps {
            let t = Instant::now();
            let u = signer::commit_frame_fast(&px, &p, th);
            let secs = t.elapsed().as_secs_f64();
            std::hint::black_box(&u);
            if rep > 0 {
                ts.push(secs);
            }
        }
        let (mn, mx) = ts.iter().fold((f64::MAX, 0.0f64), |(a, b), &x| (a.min(x), b.max(x)));
        println!("fast,{th},{:.4},{mn:.4},{mx:.4}", median(ts));
    }

    // ZK camera path: same commitment plus the outer blinding B_v,blind * r_cam.
    let seed_b_blind = [0x5Au8; 32];
    let cam_blind_seed = [0xA5u8; zkd_engine::zk::SECRET_SEED_BYTES];
    for &th in &[1usize, threads] {
        let mut ts = Vec::with_capacity(reps);
        for rep in 0..=reps {
            let t = Instant::now();
            let u = signer::commit_frame_fast_zk_with_seed(&px, &p, &seed_b_blind, &cam_blind_seed, th);
            let secs = t.elapsed().as_secs_f64();
            std::hint::black_box(&u);
            if rep > 0 {
                ts.push(secs);
            }
        }
        let (mn, mx) = ts.iter().fold((f64::MAX, 0.0f64), |(a, b), &x| (a.min(x), b.max(x)));
        println!("fastzk,{th},{:.4},{mn:.4},{mx:.4}", median(ts));
    }
}
