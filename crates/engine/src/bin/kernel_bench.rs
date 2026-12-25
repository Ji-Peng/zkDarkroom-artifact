//! Micro-benchmarks of the editor's hot kernels: the NTT-domain multiply-accumulate at several
//! working-set sizes (cache-resident and streamed), the forward transforms, the SHAKE256
//! randomness stream, and the constant-time discrete Gaussian sampler.
//!
//! Each line reports the best of `KB_REPS` (default 7) repetitions in nanoseconds per
//! operation. `KB_SIGMA` sets the Gaussian width (default 1_000_003).

use std::hint::black_box;
use std::time::Instant;

use zkd_engine::field::F;
use zkd_engine::mac16::{RqNtt, RqNttAcc};
use zkd_engine::ring::D;
use zkd_engine::zk::{DiscreteGaussian, Shake256Rng, ZkRng};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn best_ns(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t0 = Instant::now();
        f();
        best = best.min(t0.elapsed().as_nanos() as f64);
    }
    best
}

fn lcg_ntt(n: usize, seed: u64) -> Vec<RqNtt> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let mut e = [F::ZERO; D];
            for c in e.iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *c = F::from_u64(s ^ (s >> 29));
            }
            RqNtt(e)
        })
        .collect()
}


/// Instruction-rate probes: each loop body holds eight copies of one instruction (or pair)
/// with independent destinations (throughput) or one dependent chain (latency).
#[cfg(target_arch = "aarch64")]
mod probes {
    use core::arch::asm;
    use std::time::Instant;

    const ITERS: u64 = 2_000_000;

    macro_rules! gpr_tput {
        ($name:ident, $($ins:literal),+) => {
            #[inline(never)]
            pub fn $name() -> f64 {
                let t0 = Instant::now();
                // SAFETY: the loop only writes the declared scratch registers.
                unsafe {
                    asm!(
                        "2:",
                        $($ins,)+
                        "subs {n}, {n}, #1",
                        "b.ne 2b",
                        n = inout(reg) ITERS => _,
                        in("x0") 0x9E37_79B9_7F4A_7C15u64, in("x1") 0xC2B2_AE3D_27D4_EB4Fu64,
                        in("x10") 3u64, in("x11") 5u64,
                        out("x2") _, out("x3") _, out("x4") _, out("x5") _,
                        out("x6") _, out("x7") _, out("x8") _, out("x9") _,
                        options(nostack),
                    );
                }
                t0.elapsed().as_nanos() as f64 / (ITERS as f64 * 8.0)
            }
        };
    }

    gpr_tput!(mul64, "mul x2, x0, x1", "mul x3, x0, x1", "mul x4, x0, x1", "mul x5, x0, x1",
        "mul x6, x0, x1", "mul x7, x0, x1", "mul x8, x0, x1", "mul x9, x0, x1");
    gpr_tput!(umulh64, "umulh x2, x0, x1", "umulh x3, x0, x1", "umulh x4, x0, x1", "umulh x5, x0, x1",
        "umulh x6, x0, x1", "umulh x7, x0, x1", "umulh x8, x0, x1", "umulh x9, x0, x1");
    gpr_tput!(umull32, "umull x2, w0, w1", "umull x3, w0, w1", "umull x4, w0, w1", "umull x5, w0, w1",
        "umull x6, w0, w1", "umull x7, w0, w1", "umull x8, w0, w1", "umull x9, w0, w1");
    gpr_tput!(mul_umulh_pair, "mul x2, x0, x1", "umulh x3, x0, x1", "mul x4, x0, x1", "umulh x5, x0, x1",
        "mul x6, x0, x1", "umulh x7, x0, x1", "mul x8, x0, x1", "umulh x9, x0, x1");
    gpr_tput!(add64, "add x2, x0, x1", "add x3, x0, x1", "add x4, x0, x1", "add x5, x0, x1",
        "add x6, x0, x1", "add x7, x0, x1", "add x8, x0, x1", "add x9, x0, x1");

    gpr_tput!(add_lsl32, "add x2, x0, x1, lsl #32", "add x3, x0, x1, lsl #32", "add x4, x0, x1, lsl #32",
        "add x5, x0, x1, lsl #32", "add x6, x0, x1, lsl #32", "add x7, x0, x1, lsl #32",
        "add x8, x0, x1, lsl #32", "add x9, x0, x1, lsl #32");
    gpr_tput!(add_lsl2, "add x2, x0, x1, lsl #2", "add x3, x0, x1, lsl #2", "add x4, x0, x1, lsl #2",
        "add x5, x0, x1, lsl #2", "add x6, x0, x1, lsl #2", "add x7, x0, x1, lsl #2",
        "add x8, x0, x1, lsl #2", "add x9, x0, x1, lsl #2");
    gpr_tput!(eor_ror, "eor x2, x0, x1, ror #32", "eor x3, x0, x1, ror #32", "eor x4, x0, x1, ror #32",
        "eor x5, x0, x1, ror #32", "eor x6, x0, x1, ror #32", "eor x7, x0, x1, ror #32",
        "eor x8, x0, x1, ror #32", "eor x9, x0, x1, ror #32");
    gpr_tput!(umull_add_lsl32, "umull x2, w0, w1", "add x3, x0, x1, lsl #32", "umull x4, w0, w1",
        "add x5, x0, x1, lsl #32", "umull x6, w0, w1", "add x7, x0, x1, lsl #32",
        "umull x8, w0, w1", "add x9, x0, x1, lsl #32");
    gpr_tput!(mul64_small, "mul x2, x10, x11", "mul x3, x10, x11", "mul x4, x10, x11", "mul x5, x10, x11",
        "mul x6, x10, x11", "mul x7, x10, x11", "mul x8, x10, x11", "mul x9, x10, x11");
    gpr_tput!(umulh64_small, "umulh x2, x10, x11", "umulh x3, x10, x11", "umulh x4, x10, x11",
        "umulh x5, x10, x11", "umulh x6, x10, x11", "umulh x7, x10, x11", "umulh x8, x10, x11",
        "umulh x9, x10, x11");

    macro_rules! gpr_lat {
        ($name:ident, $ins:literal) => {
            #[inline(never)]
            pub fn $name() -> f64 {
                let t0 = Instant::now();
                // SAFETY: the loop only writes the declared scratch registers.
                unsafe {
                    asm!(
                        "2:",
                        $ins, $ins, $ins, $ins, $ins, $ins, $ins, $ins,
                        "subs {n}, {n}, #1",
                        "b.ne 2b",
                        n = inout(reg) ITERS => _,
                        inout("x0") 0x9E37_79B9_7F4A_7C15u64 => _, in("x1") 0xC2B2_AE3D_27D4_EB4Fu64,
                        options(nostack),
                    );
                }
                t0.elapsed().as_nanos() as f64 / (ITERS as f64 * 8.0)
            }
        };
    }
    gpr_lat!(mul64_lat, "mul x0, x0, x1");
    gpr_lat!(umulh64_lat, "umulh x0, x0, x1");
    gpr_lat!(umull32_lat, "umull x0, w0, w1");

    macro_rules! neon_tput {
        ($name:ident, $($ins:literal),+) => {
            #[inline(never)]
            pub fn $name() -> f64 {
                let t0 = Instant::now();
                // SAFETY: NEON is mandatory on AArch64; the loop only writes scratch registers.
                unsafe {
                    asm!(
                        "movi v0.16b, #0x35",
                        "movi v1.16b, #0x5b",
                        "2:",
                        $($ins,)+
                        "subs {n}, {n}, #1",
                        "b.ne 2b",
                        n = inout(reg) ITERS => _,
                        out("v0") _, out("v1") _,
                        out("v2") _, out("v3") _, out("v4") _, out("v5") _,
                        out("v6") _, out("v7") _, out("v16") _, out("v17") _,
                        options(nostack),
                    );
                }
                t0.elapsed().as_nanos() as f64 / (ITERS as f64 * 8.0)
            }
        };
    }
    neon_tput!(neon_umull, "umull v2.2d, v0.2s, v1.2s", "umull v3.2d, v0.2s, v1.2s",
        "umull v4.2d, v0.2s, v1.2s", "umull v5.2d, v0.2s, v1.2s", "umull v6.2d, v0.2s, v1.2s",
        "umull v7.2d, v0.2s, v1.2s", "umull v16.2d, v0.2s, v1.2s", "umull v17.2d, v0.2s, v1.2s");
    neon_tput!(neon_umlal, "umlal v2.2d, v0.2s, v1.2s", "umlal v3.2d, v0.2s, v1.2s",
        "umlal v4.2d, v0.2s, v1.2s", "umlal v5.2d, v0.2s, v1.2s", "umlal v6.2d, v0.2s, v1.2s",
        "umlal v7.2d, v0.2s, v1.2s", "umlal v16.2d, v0.2s, v1.2s", "umlal v17.2d, v0.2s, v1.2s");
    neon_tput!(neon_usra, "usra v2.2d, v0.2d, #32", "usra v3.2d, v0.2d, #32",
        "usra v4.2d, v0.2d, #32", "usra v5.2d, v0.2d, #32", "usra v6.2d, v0.2d, #32",
        "usra v7.2d, v0.2d, #32", "usra v16.2d, v0.2d, #32", "usra v17.2d, v0.2d, #32");
    neon_tput!(neon_add, "add v2.2d, v0.2d, v1.2d", "add v3.2d, v0.2d, v1.2d",
        "add v4.2d, v0.2d, v1.2d", "add v5.2d, v0.2d, v1.2d", "add v6.2d, v0.2d, v1.2d",
        "add v7.2d, v0.2d, v1.2d", "add v16.2d, v0.2d, v1.2d", "add v17.2d, v0.2d, v1.2d");
    neon_tput!(neon_tbl4, "tbl v2.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v0.16b",
        "tbl v3.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v0.16b",
        "tbl v16.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v0.16b",
        "tbl v17.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v0.16b",
        "tbl v2.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v1.16b",
        "tbl v3.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v1.16b",
        "tbl v16.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v1.16b",
        "tbl v17.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v1.16b");

    pub fn run() {
        for (name, f) in [
            ("mul64", mul64 as fn() -> f64),
            ("umulh64", umulh64),
            ("mul+umulh", mul_umulh_pair),
            ("umull32", umull32),
            ("add64", add64),
            ("add_lsl32", add_lsl32),
            ("add_lsl2", add_lsl2),
            ("eor_ror32", eor_ror),
            ("umull32+add_lsl32", umull_add_lsl32),
            ("mul64_operands_3x5", mul64_small),
            ("umulh64_operands_3x5", umulh64_small),
            ("mul64_latency", mul64_lat),
            ("umulh64_latency", umulh64_lat),
            ("umull32_latency", umull32_lat),
            ("neon_umull", neon_umull),
            ("neon_umlal", neon_umlal),
            ("neon_usra", neon_usra),
            ("neon_add", neon_add),
            ("neon_tbl4", neon_tbl4),
        ] {
            let best = (0..5).map(|_| f()).fold(f64::INFINITY, f64::min);
            println!("KB probe {name} ns_per_insn={best:.3}");
        }
    }
}

fn main() {
    let sections = std::env::var("KB_SECTIONS")
        .unwrap_or_else(|_| "probe+mac+ntt+fq4+gkr+shake+gauss+l0+sc".into());
    let on = |name: &str| sections.split('+').any(|s| s == name);
    #[cfg(target_arch = "aarch64")]
    if on("probe") {
        probes::run();
    }
    #[cfg(target_arch = "aarch64")]
    println!("KB ntt_mac_kernel={:?}", zkd_engine::mac16::a64_ntt_mac());
    let reps = env_usize("KB_REPS", 7);
    let sigma = env_usize("KB_SIGMA", 1_000_003) as u64;

    // NTT-domain multiply-accumulate: one accumulator over `n` element pairs (`n = 1` is one
    // product followed by the final reduction).
    let mac_sizes: &[usize] = if on("mac") { &[1, 2, 16, 1500, 40_000] } else { &[] };
    for &n in mac_sizes {
        let a = lcg_ntt(n, 1);
        let b = lcg_ntt(n, 2);
        let passes = (200_000 / n).max(1);
        let ns = best_ns(reps, || {
            for _ in 0..passes {
                let mut acc = RqNttAcc::new();
                acc.mac_slice(&a, &b);
                black_box(acc.finish_ntt());
            }
        });
        println!(
            "KB mac_slice n={n} bytes_per_operand={} ns_per_mac={:.1}",
            n * 512,
            ns / (passes * n) as f64
        );
        let ns = best_ns(reps, || {
            for _ in 0..passes {
                let mut acc = RqNttAcc::new();
                for (x, y) in a.iter().zip(b.iter()) {
                    acc.mac(x, y);
                }
                black_box(acc.finish_ntt());
            }
        });
        println!("KB mac n={n} ns_per_mac={:.1}", ns / (passes * n) as f64);
    }

    // Row-major matrix times vector with one accumulator per row (the terminal trial shape).
    let matvec_shapes: &[(usize, usize)] = if on("mac") { &[(26, 299)] } else { &[] };
    for &(rows, cols) in matvec_shapes {
        let a = lcg_ntt(rows * cols, 3);
        let x = lcg_ntt(cols, 4);
        let ns = best_ns(reps, || {
            for row in 0..rows {
                let mut acc = RqNttAcc::new();
                acc.mac_slice(&a[row * cols..(row + 1) * cols], &x);
                black_box(acc.finish_ntt());
            }
        });
        println!("KB matvec rows={rows} cols={cols} ns_per_mac={:.1}", ns / (rows * cols) as f64);
    }

    // Forward and inverse transforms.
    if on("ntt") {
        let n = 4096usize;
        let src: Vec<[i16; D]> =
            (0..n).map(|i| std::array::from_fn(|k| ((i * 31 + k * 7) % 2048) as i16 - 1024)).collect();
        let src64: Vec<[i64; D]> = src.iter().map(|p| std::array::from_fn(|k| (p[k] as i64) << 20)).collect();
        let mut dst = vec![RqNtt([F::ZERO; D]); n];
        let ns = best_ns(reps, || {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d = RqNtt::forward_i16(s);
            }
            black_box(&dst);
        });
        println!("KB forward_i16 ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            for (d, s) in dst.iter_mut().zip(src64.iter()) {
                *d = RqNtt::forward_i64(s);
            }
            black_box(&dst);
        });
        println!("KB forward_i64 ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            for d in dst.iter() {
                black_box(d.inverse());
            }
        });
        println!("KB inverse ns={:.1}", ns / n as f64);
    }

    // F_{q^4}: product, square, and the delayed-reduction product accumulators.
    if on("fq4") {
        use zkd_engine::fext::{ExtProdAcc, Fq4};
        let n = 4096usize;
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            F::from_u64(s ^ (s >> 31))
        };
        let xs: Vec<Fq4> = (0..n).map(|_| Fq4::from_base_coeffs(next(), next(), next(), next())).collect();
        let ys: Vec<Fq4> = (0..n).map(|_| Fq4::from_base_coeffs(next(), next(), next(), next())).collect();
        let ns = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for (x, y) in xs.iter().zip(ys.iter()) {
                acc = acc.add(black_box(*x).mul_karatsuba(*y));
            }
            black_box(acc);
        });
        println!("KB fq4_mul_karatsuba ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for (x, y) in xs.iter().zip(ys.iter()) {
                acc = acc.add(black_box(*x).mul_lazy(*y));
            }
            black_box(acc);
        });
        println!("KB fq4_mul_lazy ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for (x, y) in xs.iter().zip(ys.iter()) {
                acc = acc.add(black_box(*x).mul_kara_lazy(*y));
            }
            black_box(acc);
        });
        println!("KB fq4_mul_kara_lazy ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for x in xs.iter() {
                acc = acc.add(black_box(*x).square_karatsuba());
            }
            black_box(acc);
        });
        println!("KB fq4_square_karatsuba ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for x in xs.iter() {
                acc = acc.add(black_box(*x).square_lazy());
            }
            black_box(acc);
        });
        println!("KB fq4_square_lazy ns={:.1}", ns / n as f64);
        {
            let ns = best_ns(reps, || {
                let mut acc = zkd_engine::fext::Fq4ProdAcc::default();
                for (x, y) in xs.iter().zip(ys.iter()) {
                    acc.mac(*x, *y);
                }
                black_box(acc.reduce());
            });
            println!("KB fq4_prod_acc_schoolbook ns_per_mac={:.1}", ns / n as f64);
            let ns = best_ns(reps, || {
                let mut acc = zkd_engine::fext::Fq4KaraProdAcc::default();
                for (x, y) in xs.iter().zip(ys.iter()) {
                    acc.mac(*x, *y);
                }
                black_box(acc.reduce());
            });
            println!("KB fq4_prod_acc_karatsuba ns_per_mac={:.1}", ns / n as f64);
            // Segments of eight terms, as in the sum-check inner loops.
            for (name, kara) in [("schoolbook", false), ("karatsuba", true)] {
                let ns = best_ns(reps, || {
                    let mut total = Fq4::ZERO;
                    for (xc, yc) in xs.as_chunks::<8>().0.iter().zip(ys.as_chunks::<8>().0.iter()) {
                        if kara {
                            let mut acc = zkd_engine::fext::Fq4KaraProdAcc::default();
                            for (x, y) in xc.iter().zip(yc.iter()) {
                                acc.mac(*x, *y);
                            }
                            total = total.add(acc.reduce());
                        } else {
                            let mut acc = zkd_engine::fext::Fq4ProdAcc::default();
                            for (x, y) in xc.iter().zip(yc.iter()) {
                                acc.mac(*x, *y);
                            }
                            total = total.add(acc.reduce());
                        }
                    }
                    black_box(total);
                });
                println!("KB fq4_prod_acc_{name}_segments_of_8 ns_per_mac={:.1}", ns / n as f64);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::vdupq_n_u64;
            use zkd_engine::fext::neon::{
                fq2x2_mul, fq4x2_add, fq4x2_mul_const_raw, fq4x2_mul_kara_raw,
                fq4x2_mul_school_raw, fqx2_mul_raw, load_fq2x2, load_fq4x2_ptr, load_fqx2,
                store_fq2x2, store_fq4x2, store_fqx2, Fq4ConstNeon, NeonFq4KaraProdAcc2,
                NeonFq4ProdAcc2,
            };
            let ns_fq_scalar = best_ns(reps, || {
                let mut acc = F::ZERO;
                for (x, y) in xs.iter().zip(ys.iter()) {
                    acc = acc.add(black_box(x.c0.c0).mul(y.c0.c0));
                }
                black_box(acc);
            });
            println!("KB fq_mul_scalar ns={:.2}", ns_fq_scalar / n as f64);
            let ns_fq_neon = best_ns(reps, || unsafe {
                let mask32 = vdupq_n_u64(0xFFFF_FFFF);
                let eps = vdupq_n_u64((1u64 << 32) + 31);
                let mut acc = load_fqx2(F::ZERO, F::ZERO);
                for (xc, yc) in xs.as_chunks::<2>().0.iter().zip(ys.as_chunks::<2>().0.iter()) {
                    let a = load_fqx2(xc[0].c0.c0, xc[1].c0.c0);
                    let b = load_fqx2(yc[0].c0.c0, yc[1].c0.c0);
                    let p = fqx2_mul_raw(black_box(a), b, mask32, eps);
                    acc = zkd_engine::fext::neon::add_fqx2(acc, p, eps);
                }
                black_box(store_fqx2(acc));
            });
            println!("KB fq_mul_neon2 ns_per_mul={:.2}", ns_fq_neon / n as f64);

            let ns_fq2_scalar = best_ns(reps, || {
                let mut acc = zkd_engine::fext::Fq2::ZERO;
                for (x, y) in xs.iter().zip(ys.iter()) {
                    acc = acc.add(black_box(x.c0).mul(y.c0));
                }
                black_box(acc);
            });
            println!("KB fq2_mul_scalar ns={:.2}", ns_fq2_scalar / n as f64);
            let ns_fq2_neon = best_ns(reps, || unsafe {
                let eps = vdupq_n_u64((1u64 << 32) + 31);
                let mut acc = [vdupq_n_u64(0); 2];
                for (xc, yc) in xs.as_chunks::<2>().0.iter().zip(ys.as_chunks::<2>().0.iter()) {
                    let a = load_fq2x2(&[xc[0].c0, xc[1].c0]);
                    let b = load_fq2x2(&[yc[0].c0, yc[1].c0]);
                    let p = fq2x2_mul(black_box(a), b);
                    acc = zkd_engine::fext::neon::fq2x2_add(acc, p, eps);
                }
                black_box(store_fq2x2(acc));
            });
            println!("KB fq2_mul_neon2 ns_per_mul={:.2}", ns_fq2_neon / n as f64);

            let ns_kara2 = best_ns(reps, || unsafe {
                let mask32 = vdupq_n_u64(0xFFFF_FFFF);
                let eps = vdupq_n_u64((1u64 << 32) + 31);
                let mut acc = [vdupq_n_u64(0); 4];
                for i in (0..n).step_by(2) {
                    let a = load_fq4x2_ptr(xs.as_ptr().add(i));
                    let b = load_fq4x2_ptr(ys.as_ptr().add(i));
                    acc = fq4x2_add(acc, fq4x2_mul_kara_raw(black_box(a), b, mask32, eps), eps);
                }
                black_box(store_fq4x2(acc));
            });
            println!("KB fq4_mul_neon2_karatsuba ns_per_mul={:.1}", ns_kara2 / n as f64);

            let ns_school2 = best_ns(reps, || unsafe {
                let mask32 = vdupq_n_u64(0xFFFF_FFFF);
                let eps = vdupq_n_u64((1u64 << 32) + 31);
                let mut acc = [vdupq_n_u64(0); 4];
                for i in (0..n).step_by(2) {
                    let a = load_fq4x2_ptr(xs.as_ptr().add(i));
                    let b = load_fq4x2_ptr(ys.as_ptr().add(i));
                    acc = fq4x2_add(acc, fq4x2_mul_school_raw(black_box(a), b, mask32, eps), eps);
                }
                black_box(store_fq4x2(acc));
            });
            println!("KB fq4_mul_neon2_schoolbook ns_per_mul={:.1}", ns_school2 / n as f64);

            let c_const = Fq4ConstNeon::new(ys[0]);
            let ns_const2 = best_ns(reps, || unsafe {
                let mask32 = vdupq_n_u64(0xFFFF_FFFF);
                let eps = vdupq_n_u64((1u64 << 32) + 31);
                let mut acc = [vdupq_n_u64(0); 4];
                for i in (0..n).step_by(2) {
                    let a = load_fq4x2_ptr(xs.as_ptr().add(i));
                    acc = fq4x2_add(acc, fq4x2_mul_const_raw(black_box(a), &c_const, mask32, eps), eps);
                }
                black_box(store_fq4x2(acc));
            });
            println!("KB fq4_mul_const_neon2 ns_per_mul={:.1}", ns_const2 / n as f64);

            let ns_acc_kara2 = best_ns(reps, || {
                black_box(NeonFq4KaraProdAcc2::dot_slices(&xs, &ys));
            });
            println!("KB fq4_prod_acc_neon2_karatsuba ns_per_mac={:.1}", ns_acc_kara2 / n as f64);

            let ns_acc_school2 = best_ns(reps, || {
                black_box(NeonFq4ProdAcc2::dot_slices(&xs, &ys));
            });
            println!("KB fq4_prod_acc_neon2_schoolbook ns_per_mac={:.1}", ns_acc_school2 / n as f64);
        }
    }

    // SHAKE256 randomness stream.
    if on("shake") {
        let seed = [7u8; 64];
        let mut buf = vec![0u8; 1 << 20];
        let ns = best_ns(reps, || {
            let mut rng = Shake256Rng::from_seed(b"kernel-bench", &seed);
            rng.fill_bytes(&mut buf);
            black_box(&buf);
        });
        println!("KB shake256_stream ns_per_byte={:.3}", ns / buf.len() as f64);
    }

    // Centered discrete Gaussian, 64 coefficients per call as in the proof system.
    if on("gauss") {
        let seed = [9u8; 64];
        let gauss = DiscreteGaussian::new_centered(sigma);
        let polys = 2048usize;
        let mut out = vec![[0i64; D]; polys];
        let mut digest = 0u64;
        let ns = best_ns(reps, || {
            let mut rng = Shake256Rng::from_seed(b"kernel-bench", &seed);
            for poly in out.iter_mut() {
                gauss.sample_into(&mut rng, poly);
            }
            digest = out.iter().flatten().fold(rng.next_u64(), |h, &v| {
                (h ^ v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23)
            });
        });
        println!(
            "KB gauss sigma={sigma} ns_per_sample={:.1} digest={digest:016x}",
            ns / (polys * D) as f64
        );
        // One attempt on fixed randomness (keeps the out-of-line attempt in the binary).
        let (accept, value) = gauss.centered_attempt_outlined(&[1, 2, 3], 1, sigma / 3, &[4, 5, 6]);
        println!("KB gauss_attempt accept={accept} value={value}");
    }

    // GKR-LogUp streaming and sum-check kernels on real 12 MP / 30 MP shapes.
    if on("gkr") {
        zkd_engine::gkr_logup::gkr_bench::run(reps);
    }
    if on("sc") {
        zkd_engine::sumcheck_ext::kernel_bench_sc(reps);
    }
    if on("commit") {
        run_commit_bench(reps);
    }
    // Level-0 aggregation kernels: short-column NTT slot-MAC, CollapsedPoly4, NTT, and PRG AES.
    if on("l0") {
        zkd_engine::rel::l0_bench::run(reps);
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn format_spans(spans: &[(String, f64)]) -> String {
    let mut parts = Vec::with_capacity(spans.len());
    for (k, v) in spans {
        parts.push(format!("{k}={:.2}ms", v * 1e3));
    }
    parts.join(" ")
}

fn bench_commit_spans(reps: usize, mut f: impl FnMut()) -> (f64, Vec<(String, f64)>) {
    // One untimed warm-up pass to initialize thread pools and lazy tables.
    f();
    let mut best_s = f64::INFINITY;
    let mut best_spans = Vec::new();
    for _ in 0..reps.max(1) {
        zkd_engine::vtime::start();
        let t0 = Instant::now();
        f();
        let dt = t0.elapsed().as_secs_f64();
        let spans = zkd_engine::vtime::take();
        if dt < best_s {
            best_s = dt;
            best_spans = spans;
        }
    }
    (best_s, best_spans)
}

fn make_synth_coeffs(width: usize, height: usize, seed: u64) -> zkd_jpeg_core::Coeffs {
    let mcu_cols = width / 16;
    let mcu_rows = height / 16;
    let n_blocks = mcu_cols * mcu_rows * zkd_jpeg_core::MCU_BLOCKS;
    let mut st = seed;
    let mut blocks = vec![[0i16; D]; n_blocks];
    for blk in &mut blocks {
        let r0 = splitmix64(&mut st);
        blk[0] = ((r0 & 0x1ff) as i16) - 256;
        let nz = ((r0 >> 12) & 0xf) as usize + 4;
        for k in 1..nz.min(D) {
            let rk = splitmix64(&mut st);
            blk[k] = ((rk & 0x3f) as i16) - 32;
        }
    }
    zkd_jpeg_core::Coeffs { width, height, mcu_cols, mcu_rows, blocks }
}

fn run_commit_bench(reps: usize) {
    use zkd_engine::greyhound::{self, Params};
    use zkd_engine::hop2::HopCommitProfile;
    use zkd_engine::rangeproof::build_col_masks_from_packed_planes;

    let default_threads = std::thread::available_parallelism().map_or(8, |n| n.get().min(16));
    let threads = env_usize("KB_THREADS", default_threads).max(1);
    println!("KB commit_cfg threads={threads} reps={reps}");

    // 1. `t_v`: 12 MP camera opening byte commitment (`Coeff`, kappa=12, m=2048, r=184).
    let p_tv = Params {
        kappa: 12,
        kappa2: 6,
        m: 2048,
        r: 184,
        seed_a: 0x1111_2222_3333_4444,
        seed_b: 0x5555_6666_7777_8888,
        beta_sq: 0,
        linf_cap: 0,
    };
    let mut st = 0xA001u64;
    let f_tv: Vec<[u8; D]> = (0..p_tv.m * p_tv.r)
        .map(|_| {
            let mut b = [0u8; D];
            for chunk in b.as_chunks_mut::<8>().0 {
                chunk.copy_from_slice(&splitmix64(&mut st).to_le_bytes());
            }
            b
        })
        .collect();

    // 2. `u_{w_1}`: 12 MP developed RGB byte commitment (`Ntt`, kappa=17, kappa2=6, m=8192, r=68).
    let p_uw1 = Params {
        kappa: 17,
        kappa2: 6,
        m: 8192,
        r: 68,
        seed_a: 0x2222_3333_4444_5555,
        seed_b: 0x6666_7777_8888_9999,
        beta_sq: 0,
        linf_cap: 0,
    };
    let f_uw1: Vec<[u8; D]> = (0..p_uw1.m * p_uw1.r)
        .map(|_| {
            let mut b = [0u8; D];
            for chunk in b.as_chunks_mut::<8>().0 {
                chunk.copy_from_slice(&splitmix64(&mut st).to_le_bytes());
            }
            b
        })
        .collect();

    // 3. `u_rem`: 12 MP development remainder bit-planes (10 planes, kappa=15, kappa2=6, m=16384, r=350).
    let p_urem = Params {
        kappa: 15,
        kappa2: 6,
        m: 16384,
        r: 350,
        seed_a: 0x3333_4444_5555_6666,
        seed_b: 0x7777_8888_9999_AAAA,
        beta_sq: 0,
        linf_cap: 0,
    };
    let urem_words = (3 * 4000 * 2992usize).div_ceil(64);
    let urem_planes: Vec<Vec<u64>> = (0..10)
        .map(|_| (0..urem_words).map(|_| splitmix64(&mut st)).collect())
        .collect();
    let masks_urem = build_col_masks_from_packed_planes(&urem_planes, p_urem.m, 35, threads);
    drop(urem_planes);

    // 4. `dct_rem`: 12 MP DCT remainder bit-planes (22 planes, kappa=15, kappa2=6, m=16384, r=396).
    let p_dct = Params {
        kappa: 15,
        kappa2: 6,
        m: 16384,
        r: 396,
        seed_a: 0x4444_5555_6666_7777,
        seed_b: 0x8888_9999_AAAA_BBBB,
        beta_sq: 0,
        linf_cap: 0,
    };
    let dct_blocks = (4000 / 16) * (2992 / 16) * zkd_jpeg_core::MCU_BLOCKS;
    let dct_planes: Vec<Vec<u64>> = (0..22)
        .map(|pl| {
            (0..dct_blocks)
                .map(|_| {
                    let w = splitmix64(&mut st);
                    if pl < 14 {
                        w
                    } else if pl < 18 {
                        w & splitmix64(&mut st)
                    } else {
                        // Highest weighted planes are active only on coarse high-frequency steps.
                        w & splitmix64(&mut st) & 0xFFFF_FFFF_0000_0000
                    }
                })
                .collect()
        })
        .collect();
    let masks_dct = build_col_masks_from_packed_planes(&dct_planes, p_dct.m, 18, threads);
    drop(dct_planes);

    // 5. `u_1`: 12 MP Hop 1 output DCT commitment (`4000 x 2992`, 11 planes, kappa=12, m=16384, r=198).
    let prof_u1 = HopCommitProfile::derive(4000, 2992, true).expect("u_1 profile");
    let coeffs_u1 = make_synth_coeffs(4000, 2992, 0xB001);
    let blind_seed = [0x42u8; 64];

    // 6. `hop2_bits`: 12 MP Hop 2 cropped output commitment (`1024 x 768`, 11 planes).
    let prof_hop2 = HopCommitProfile::derive(1024, 768, true).expect("hop2 profile");
    let coeffs_hop2 = make_synth_coeffs(1024, 768, 0xB002);

    let (s_tv, sp_tv) = bench_commit_spans(reps, || {
        black_box(greyhound::inner_commits_crt2(&p_tv, &f_tv, threads));
    });
    println!("KB commit shape=t_v ms={:.2} {}", s_tv * 1e3, format_spans(&sp_tv));

    let (s_uw1, sp_uw1) = bench_commit_spans(reps, || {
        black_box(greyhound::commit_u8_crt2_ntt(&p_uw1, &f_uw1, threads));
    });
    println!("KB commit shape=u_w1 ms={:.2} {}", s_uw1 * 1e3, format_spans(&sp_uw1));

    let (s_urem, sp_urem) = bench_commit_spans(reps, || {
        black_box(greyhound::commit_bits_col_masks_ntt_with_timings(&p_urem, &masks_urem, threads));
    });
    println!("KB commit shape=u_rem ms={:.2} {}", s_urem * 1e3, format_spans(&sp_urem));

    let (s_dct, sp_dct) = bench_commit_spans(reps, || {
        black_box(greyhound::commit_bits_col_masks_ntt_with_timings(&p_dct, &masks_dct, threads));
    });
    println!("KB commit shape=dct_rem ms={:.2} {}", s_dct * 1e3, format_spans(&sp_dct));

    let (s_u1, sp_u1) = bench_commit_spans(reps, || {
        black_box(prof_u1.commit(&coeffs_u1, Some(&blind_seed), threads).unwrap());
    });
    println!(
        "KB commit shape=u_1 m={} r={} ms={:.2} {}",
        prof_u1.params.m,
        prof_u1.params.r,
        s_u1 * 1e3,
        format_spans(&sp_u1)
    );

    let (s_h2, sp_h2) = bench_commit_spans(reps, || {
        black_box(prof_hop2.commit(&coeffs_hop2, Some(&blind_seed), threads).unwrap());
    });
    println!(
        "KB commit shape=hop2_bits m={} r={} ms={:.2} {}",
        prof_hop2.params.m,
        prof_hop2.params.r,
        s_h2 * 1e3,
        format_spans(&sp_h2)
    );

    let sum5_ms = (s_tv + s_uw1 + s_urem + s_dct + s_u1) * 1e3;
    println!("KB commit sum5_12mp_ms={sum5_ms:.2}");

    #[cfg(target_arch = "aarch64")]
    {
        use zkd_engine::greyhound::{
            a64_commit_kernels_mask, set_a64_commit_kernels_mask, A64_K_ALL, A64_K_BITS_NEON,
            A64_K_BYTE_PANEL, A64_K_RQ_NTT, A64_K_TRANSPOSE,
        };
        use zkd_engine::rangeproof::pack_value_bit_planes_par;

        let saved_mask = a64_commit_kernels_mask();
        println!("KB a64_commit_default_mask=0x{saved_mask:02x}");

        // 1. Standalone kernel micro-comparisons (`old` vs single NEON kernel).
        {
            let n = 4096usize;
            let src_u8: Vec<[u8; D]> =
                (0..n).map(|i| std::array::from_fn(|k| ((i * 29 + k * 13) & 0xff) as u8)).collect();
            let src_i16: Vec<[i16; D]> = (0..n)
                .map(|i| std::array::from_fn(|k| ((i * 31 + k * 7) % 2048) as i16 - 1024))
                .collect();
            let mut dst = vec![RqNtt([F::ZERO; D]); n];
            for (tag, mask) in [("old", 0u8), ("rq_ntt", A64_K_RQ_NTT)] {
                set_a64_commit_kernels_mask(mask);
                let ns_u8 = best_ns(reps, || {
                    for (d, s) in dst.iter_mut().zip(src_u8.iter()) {
                        *d = RqNtt::forward_u8(s);
                    }
                    black_box(&dst);
                }) / n as f64;
                let ns_i16 = best_ns(reps, || {
                    for (d, s) in dst.iter_mut().zip(src_i16.iter()) {
                        *d = RqNtt::forward_i16(s);
                    }
                    black_box(&dst);
                }) / n as f64;
                let ns_inv = best_ns(reps, || {
                    for d in dst.iter() {
                        black_box(d.inverse());
                    }
                }) / n as f64;
                println!(
                    "KB a64_micro kernel={tag} forward_u8_ns={ns_u8:.1} forward_i16_ns={ns_i16:.1} inverse_ns={ns_inv:.1}"
                );
            }

            for (tag, mask) in [("old", 0u8), ("transpose", A64_K_TRANSPOSE)] {
                set_a64_commit_kernels_mask(mask);
                let hop_pack_ms = best_ns(reps, || {
                    black_box(prof_u1.pack_coeffs(&coeffs_u1, threads).unwrap());
                }) * 1e-6;
                let val_pack_ms = best_ns(reps, || {
                    black_box(pack_value_bit_planes_par(
                        3 * 4000 * 2992,
                        10,
                        |idx| ((idx * 2654435761) & 0x3ff) as u32,
                        16384,
                        threads,
                    ));
                }) * 1e-6;
                println!(
                    "KB a64_micro kernel={tag} u1_pack_coeffs_ms={hop_pack_ms:.2} value_planes_10b_ms={val_pack_ms:.2}"
                );
            }
        }

        // 2. Per-kernel A/B on the real 12 MP commitment shapes (`old` vs each selectable kernel).
        let run_cfg = |tag: &str, mask: u8| {
            set_a64_commit_kernels_mask(mask);
            let (tv, sp_tv) = bench_commit_spans(reps, || {
                black_box(greyhound::inner_commits_crt2(&p_tv, &f_tv, threads));
            });
            let (uw1, sp_uw1) = bench_commit_spans(reps, || {
                black_box(greyhound::commit_u8_crt2_ntt(&p_uw1, &f_uw1, threads));
            });
            let (urem, sp_urem) = bench_commit_spans(reps, || {
                black_box(greyhound::commit_bits_col_masks_ntt_with_timings(
                    &p_urem,
                    &masks_urem,
                    threads,
                ));
            });
            let (dct, sp_dct) = bench_commit_spans(reps, || {
                black_box(greyhound::commit_bits_col_masks_ntt_with_timings(
                    &p_dct,
                    &masks_dct,
                    threads,
                ));
            });
            let (u1, sp_u1) = bench_commit_spans(reps, || {
                black_box(prof_u1.commit(&coeffs_u1, Some(&blind_seed), threads).unwrap());
            });
            let (h2, sp_h2) = bench_commit_spans(reps, || {
                black_box(prof_hop2.commit(&coeffs_hop2, Some(&blind_seed), threads).unwrap());
            });
            for (shape, s, sp) in [
                ("t_v", tv, sp_tv),
                ("u_w1", uw1, sp_uw1),
                ("u_rem", urem, sp_urem),
                ("dct_rem", dct, sp_dct),
                ("u_1", u1, sp_u1),
                ("hop2_bits", h2, sp_h2),
            ] {
                println!(
                    "KB a64_commit kernel={tag} shape={shape} ms={:.2} {}",
                    s * 1e3,
                    format_spans(&sp)
                );
            }
            println!(
                "KB a64_commit kernel={tag} sum5_12mp_ms={:.2}",
                (tv + uw1 + urem + dct + u1) * 1e3
            );
        };

        for (tag, mask) in [
            ("old", 0u8),
            ("rq_ntt", A64_K_RQ_NTT),
            ("byte_panel", A64_K_BYTE_PANEL),
            ("bits_neon", A64_K_BITS_NEON),
            ("transpose", A64_K_TRANSPOSE),
            (
                "byte_panel+bits_neon+transpose",
                A64_K_BYTE_PANEL | A64_K_BITS_NEON | A64_K_TRANSPOSE,
            ),
            ("all", A64_K_ALL),
        ] {
            run_cfg(tag, mask);
        }

        set_a64_commit_kernels_mask(saved_mask);
    }
}
