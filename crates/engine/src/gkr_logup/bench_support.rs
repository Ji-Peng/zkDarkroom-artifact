//! Micro-benchmarks of the GKR-LogUp hot kernels (`KB_SECTIONS=gkr` in `kernel_bench`) on real
//! 12 MP / 30 MP streaming shapes (`cap_log = 22`, `SplitEq` block size `2048`).
//!
//! Compares the baseline scalar kernels against the 4-way ILP lazy-schoolbook kernels, the
//! two-lane AArch64 NEON kernels, and the 8-lane x86-64 AVX-512 IFMA kernels.

use std::hint::black_box;
use std::time::Instant;

use super::stream::{self, ilp, BaseMac, GammaPowers, ImageLeaves, PolyWeights};
use super::{lerp, Fraction, PACKED_VALUE_SHIFT};
use crate::fext::Fq4;
use crate::field::F;

fn best_ns(reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..reps.max(1) {
        let t0 = Instant::now();
        f();
        best = best.min(t0.elapsed().as_nanos() as f64);
    }
    best
}

fn gen_fq4(n: usize, mut s: u64) -> Vec<Fq4> {
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        F::from_u64(s ^ (s >> 31))
    };
    (0..n).map(|_| Fq4::from_base_coeffs(next(), next(), next(), next())).collect()
}

fn gen_keys(n: usize, mut s: u64) -> Vec<u32> {
    let mask = (1u32 << PACKED_VALUE_SHIFT) - 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let x = (s as u32) & mask;
            let w = ((s >> 32) as u32) & 0xFF;
            x | (w << PACKED_VALUE_SHIFT)
        })
        .collect()
}

/// Run the `gkr` section of `kernel_bench` with `reps` timed repetitions per kernel.
pub fn run(reps: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        let [leaf, poly, node, summand, fold, r0] = stream::a64_active_modes();
        println!(
            "KB gkr_a64_modes leaf={leaf:?} poly={poly:?} node={node:?} summand={summand:?} fold={fold:?} r0={r0:?}"
        );
    }

    let fq = gen_fq4(8192, 0x517C_C1B7_2722_0A95);
    let gamma = fq[0];
    let alpha = fq[1];
    let r_fold = fq[2];
    let gp = GammaPowers::new(gamma);
    let keys = gen_keys(1 << 16, 0x9E37_79B9_7F4A_7C15);
    let leaves = ImageLeaves { keys: &keys, overrides: &[], gamma };

    // 1. Leaf (`level = 0`, `eqr.len() = 8`) and level-1 (`level = 1`, `eqr.len() = 4`) blocks.
    for (name, level, nb) in [("leaf_block_nb8", 0usize, 8usize), ("level1_block_nb4", 1, 4)] {
        let blocks = 512usize;
        let eqr = &fq[16..16 + nb];
        let span = (2 * nb) << level;
        let ns_scalar = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for b in 0..blocks {
                let v = leaves.fast_block(level, b * 2 * nb, eqr);
                acc = acc.add(v[2]).add(v[3]);
            }
            black_box(acc);
        });
        println!("KB gkr_{name}_scalar ns_per_block={:.1}", ns_scalar / blocks as f64);

        let ns_ilp = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for b in 0..blocks {
                let v = ilp::fast_block_ilp2(&keys[b * span..(b + 1) * span], level, eqr, gamma);
                acc = acc.add(v[2]).add(v[3]);
            }
            black_box(acc);
        });
        println!("KB gkr_{name}_ilp ns_per_block={:.1}", ns_ilp / blocks as f64);

        #[cfg(target_arch = "aarch64")]
        {
            let lw = stream::neon::LeafWeightsNeon::new(eqr, gamma);
            let ns_neon = best_ns(reps, || {
                let mut acc = Fq4::ZERO;
                for b in 0..blocks {
                    let ks = &keys[b * span..(b + 1) * span];
                    let v = if level == 0 {
                        stream::neon::leaf_block_neon(ks, &lw)
                    } else {
                        stream::neon::level1_block_neon(ks, &lw)
                    };
                    acc = acc.add(v[2]).add(v[3]);
                }
                black_box(acc);
            });
            println!("KB gkr_{name}_neon ns_per_block={:.1}", ns_neon / blocks as f64);
        }
    }

    // 2. Poly blocks at levels 2 (`nb = 2`) and 3 (`nb = 1`).
    for (level, nb) in [(2usize, 2usize), (3, 1)] {
        let blocks = 256usize;
        let eqr = &fq[32..32 + nb];
        let pw = PolyWeights::new(level, eqr, &gp);
        let ns_scalar = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for b in 0..blocks {
                let v = leaves.poly_block(b * 2 * nb, &pw);
                acc = acc.add(v[0]).add(v[2]);
            }
            black_box(acc);
        });
        println!("KB gkr_poly_block_l{level}_scalar ns_per_block={:.1}", ns_scalar / blocks as f64);

        let ns_ilp = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for b in 0..blocks {
                let v = ilp::poly_block_ilp2(&keys, b * 2 * nb, &pw);
                acc = acc.add(v[0]).add(v[2]);
            }
            black_box(acc);
        });
        println!("KB gkr_poly_block_l{level}_ilp ns_per_block={:.1}", ns_ilp / blocks as f64);

        #[cfg(target_arch = "aarch64")]
        if let Some(pwn) = stream::neon::PolyWeightsNeon::from_poly_weights(&pw) {
            let ns_neon = best_ns(reps, || {
                let mut acc = Fq4::ZERO;
                for b in 0..blocks {
                    let v = stream::neon::poly_block_neon(&keys, b * 2 * nb, &pwn);
                    acc = acc.add(v[0]).add(v[2]);
                }
                black_box(acc);
            });
            println!("KB gkr_poly_block_l{level}_neon ns_per_block={:.1}", ns_neon / blocks as f64);
        }
    }

    // 2b. Level-4 folded block (`eqr.len() = 2`): scalar degree-16 `poly_block` vs node-cache + `block_sums`.
    {
        let level = 4usize;
        let nb = 2usize;
        let blocks = 128usize;
        let eqr = &fq[32..32 + nb];
        let pw = PolyWeights::new(level, eqr, &gp);
        let ks = &keys[..(blocks * 2 * nb) << level];
        let ns_poly_scalar = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for b in 0..blocks {
                let v = leaves.poly_block(b * 2 * nb, &pw);
                acc = acc.add(v[0]).add(v[2]);
            }
            black_box(acc);
        });
        println!("KB gkr_l4_block_nb2_scalar ns_per_block={:.1}", ns_poly_scalar / blocks as f64);

        let ns_node_ilp = best_ns(reps, || {
            let vals = ilp::node_values_ilp4(ks, level, &gp);
            let mut acc = Fq4::ZERO;
            for b in 0..blocks {
                let v = ilp::block_sums_ilp(&vals[b * 2 * nb..(b + 1) * 2 * nb], eqr);
                acc = acc.add(v[0]).add(v[2]);
            }
            black_box(acc);
        });
        println!("KB gkr_l4_block_nb2_ilp ns_per_block={:.1}", ns_node_ilp / blocks as f64);

        #[cfg(target_arch = "aarch64")]
        {
            let gl = stream::neon::GkrGammaLimbsNeon::new(&gp.pw, &gp.dpw);
            let ns_node_neon = best_ns(reps, || {
                let vals = stream::neon::node_values_neon(ks, level, &gl);
                let mut acc = Fq4::ZERO;
                for b in 0..blocks {
                    let v = stream::neon::block_sums_neon(&vals[b * 2 * nb..(b + 1) * 2 * nb], eqr);
                    acc = acc.add(v[0]).add(v[2]);
                }
                black_box(acc);
            });
            println!("KB gkr_l4_block_nb2_neon ns_per_block={:.1}", ns_node_neon / blocks as f64);
        }
    }

    // 3. Node values at levels 3, 4 (materialization shape at cap_log=22), and 5 (tree base build).
    for (level, nodes) in [(3usize, 512usize), (4, 256), (5, 128)] {
        let ks = &keys[..nodes << level];
        let ns_scalar = best_ns(reps, || {
            let base = level.min(3);
            let cnt = nodes << (level - base);
            let mut buf: Vec<Fraction> = (0..cnt)
                .map(|i| ImageLeaves::poly_node(&ks[i << base..(i + 1) << base], &gp))
                .collect();
            stream::reduce_in_place_scalar(&mut buf, level - base);
            buf.truncate(nodes);
            black_box(buf);
        });
        println!("KB gkr_node_values_l{level}_scalar ns_per_node={:.1}", ns_scalar / nodes as f64);

        let ns_ilp = best_ns(reps, || {
            black_box(ilp::node_values_ilp4(ks, level, &gp));
        });
        println!("KB gkr_node_values_l{level}_ilp ns_per_node={:.1}", ns_ilp / nodes as f64);

        #[cfg(target_arch = "aarch64")]
        {
            let gl = stream::neon::GkrGammaLimbsNeon::new(&gp.pw, &gp.dpw);
            let ns_neon = best_ns(reps, || {
                black_box(stream::neon::node_values_neon(ks, level, &gl));
            });
            println!("KB gkr_node_values_l{level}_neon ns_per_node={:.1}", ns_neon / nodes as f64);
        }
    }

    // 4. Fraction pair combination (`2048` pairs -> `1024` fractions).
    let fracs: Vec<Fraction> = (0..4096)
        .map(|i| Fraction { numerator: fq[i], denominator: fq[4096 + i] })
        .collect();
    let pairs = 2048usize;
    let mut work = vec![Fraction::ZERO; 2 * pairs];
    let ns_comb_scalar = best_ns(reps, || {
        work.copy_from_slice(&fracs);
        stream::reduce_in_place_scalar(&mut work, 1);
        black_box(work[0]);
    });
    println!("KB gkr_combine_scalar ns_per_pair={:.1}", ns_comb_scalar / pairs as f64);

    let ns_comb_ilp = best_ns(reps, || {
        work.copy_from_slice(&fracs);
        ilp::reduce_in_place_ilp4(&mut work, 1);
        black_box(work[0]);
    });
    println!("KB gkr_combine_ilp ns_per_pair={:.1}", ns_comb_ilp / pairs as f64);

    #[cfg(target_arch = "aarch64")]
    {
        let ns_comb_neon = best_ns(reps, || {
            work.copy_from_slice(&fracs);
            stream::neon::reduce_in_place_neon(&mut work, 1);
            black_box(work[0]);
        });
        println!("KB gkr_combine_neon ns_per_pair={:.1}", ns_comb_neon / pairs as f64);
    }

    // 5. Cubic round-polynomial summand accumulation (`2048` pairs, `skip1 = true`).
    let v0_arr: Vec<[Fq4; 4]> = (0..pairs).map(|i| [fq[i], fq[i + 1], fq[i + 2], fq[i + 3]]).collect();
    let v1_arr: Vec<[Fq4; 4]> = (0..pairs)
        .map(|i| [fq[2048 + i], fq[2049 + i], fq[2050 + i], fq[2051 + i]])
        .collect();
    let eq_lo = &fq[4096..4096 + pairs];

    let ns_sum_scalar = best_ns(reps, || {
        let mut g = [Fq4::ZERO; 3];
        for u in 0..pairs {
            let e = eq_lo[u];
            let (v0, v1) = (v0_arr[u], v1_arr[u]);
            let v2: [Fq4; 4] = core::array::from_fn(|j| v1[j] + v1[j] - v0[j]);
            g[0] = g[0] + stream::summand(alpha, e, v0);
            g[2] = g[2] + stream::summand(alpha, e, v2);
        }
        black_box(g);
    });
    println!("KB gkr_summand_scalar ns_per_pair={:.1}", ns_sum_scalar / pairs as f64);

    let ns_sum_ilp = best_ns(reps, || {
        let mut k = ilp::GkrSummandIlp4::new(alpha);
        for u in (0..pairs).step_by(4) {
            let e4 = [eq_lo[u], eq_lo[u + 1], eq_lo[u + 2], eq_lo[u + 3]];
            let a4 = [v0_arr[u], v0_arr[u + 1], v0_arr[u + 2], v0_arr[u + 3]];
            let b4 = [v1_arr[u], v1_arr[u + 1], v1_arr[u + 2], v1_arr[u + 3]];
            k.add4(&e4, &a4, &b4, true);
        }
        black_box(k.take());
    });
    println!("KB gkr_summand_ilp ns_per_pair={:.1}", ns_sum_ilp / pairs as f64);

    #[cfg(target_arch = "aarch64")]
    {
        let ns_sum_neon = best_ns(reps, || {
            let mut k = stream::neon::GkrSummand2::new(alpha);
            for u in (0..pairs).step_by(2) {
                let e2 = [eq_lo[u], eq_lo[u + 1]];
                let a2: [[Fq4; 2]; 4] = core::array::from_fn(|j| [v0_arr[u][j], v0_arr[u + 1][j]]);
                let b2: [[Fq4; 2]; 4] = core::array::from_fn(|j| [v1_arr[u][j], v1_arr[u + 1][j]]);
                k.add2(&e2, &a2, &b2, true);
            }
            black_box(k.take());
        });
        println!("KB gkr_summand_neon ns_per_pair={:.1}", ns_sum_neon / pairs as f64);
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let ns_sum_ifma_ref = best_ns(reps, || {
            let mut k = unsafe { crate::sc2_avx512::GkrSummand8::new(alpha) };
            for u in (0..pairs).step_by(8) {
                let e8: [Fq4; 8] = core::array::from_fn(|l| eq_lo[u + l]);
                let a8: [[Fq4; 8]; 4] = core::array::from_fn(|j| core::array::from_fn(|l| v0_arr[u + l][j]));
                let b8: [[Fq4; 8]; 4] = core::array::from_fn(|j| core::array::from_fn(|l| v1_arr[u + l][j]));
                unsafe { k.add8(&e8, &a8, &b8, true) };
            }
            black_box(k.take());
        });
        println!("KB gkr_summand_ifma_ref ns_per_pair={:.1}", ns_sum_ifma_ref / pairs as f64);

        let ns_sum_ifma = best_ns(reps, || {
            let mut k = unsafe { stream::ifma::GkrSummandIfma8::new(alpha) };
            for u in (0..pairs).step_by(8) {
                let e8: [Fq4; 8] = core::array::from_fn(|l| eq_lo[u + l]);
                let a8: [[Fq4; 8]; 4] = core::array::from_fn(|j| core::array::from_fn(|l| v0_arr[u + l][j]));
                let b8: [[Fq4; 8]; 4] = core::array::from_fn(|j| core::array::from_fn(|l| v1_arr[u + l][j]));
                unsafe { k.add8(&e8, &a8, &b8, true) };
            }
            black_box(k.take());
        });
        println!("KB gkr_summand_ifma ns_per_pair={:.1}", ns_sum_ifma / pairs as f64);
    }

    // 6. Block sums (`eqr.len() = 4`, `512` blocks).
    let eqr4 = &fq[64..68];
    let bs_blocks = 512usize;
    let ns_bs_scalar = best_ns(reps, || {
        let mut acc = Fq4::ZERO;
        for b in 0..bs_blocks {
            let v = stream::block_sums_scalar(&fracs[8 * b..8 * (b + 1)], eqr4);
            acc = acc.add(v[0]).add(v[2]);
        }
        black_box(acc);
    });
    println!("KB gkr_block_sums_scalar ns_per_block={:.1}", ns_bs_scalar / bs_blocks as f64);

    let ns_bs_ilp = best_ns(reps, || {
        let mut acc = Fq4::ZERO;
        for b in 0..bs_blocks {
            let v = ilp::block_sums_ilp(&fracs[8 * b..8 * (b + 1)], eqr4);
            acc = acc.add(v[0]).add(v[2]);
        }
        black_box(acc);
    });
    println!("KB gkr_block_sums_ilp ns_per_block={:.1}", ns_bs_ilp / bs_blocks as f64);

    #[cfg(target_arch = "aarch64")]
    {
        let ns_bs_neon = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for b in 0..bs_blocks {
                let v = stream::neon::block_sums_neon(&fracs[8 * b..8 * (b + 1)], eqr4);
                acc = acc.add(v[0]).add(v[2]);
            }
            black_box(acc);
        });
        println!("KB gkr_block_sums_neon ns_per_block={:.1}", ns_bs_neon / bs_blocks as f64);
    }

    // 7. Multilinear pair folding (`2048` pairs).
    let fold_src: Vec<[Fq4; 4]> = v0_arr.iter().zip(&v1_arr).flat_map(|(&a, &b)| [a, b]).collect();
    let mut fold_out = vec![[Fq4::ZERO; 4]; pairs];
    let ns_fold_scalar = best_ns(reps, || {
        for (k, o) in fold_out.iter_mut().enumerate() {
            *o = core::array::from_fn(|j| lerp(fold_src[2 * k][j], fold_src[2 * k + 1][j], r_fold));
        }
        black_box(fold_out[0]);
    });
    println!("KB gkr_fold_pairs_scalar ns_per_pair={:.1}", ns_fold_scalar / pairs as f64);

    let ns_fold_ilp = best_ns(reps, || {
        ilp::gkr_fold_pairs_ilp4(&fold_src, r_fold, &mut fold_out);
        black_box(fold_out[0]);
    });
    println!("KB gkr_fold_pairs_ilp ns_per_pair={:.1}", ns_fold_ilp / pairs as f64);

    #[cfg(target_arch = "aarch64")]
    {
        let ns_fold_neon = best_ns(reps, || {
            stream::neon::gkr_fold_pairs_neon(&fold_src, r_fold, &mut fold_out);
            black_box(fold_out[0]);
        });
        println!("KB gkr_fold_pairs_neon ns_per_pair={:.1}", ns_fold_neon / pairs as f64);

        let next_pairs = pairs / 2;
        let ns_fused_neon = best_ns(reps, || {
            let res = stream::neon::gkr_bind_and_eval_block_neon(
                &fold_src,
                fold_src.len(),
                r_fold,
                &mut fold_out,
                0,
                &eq_lo[..next_pairs],
                alpha,
                true,
            );
            black_box((fold_out[0], res));
        });
        println!("KB gkr_bind_and_eval_neon ns_per_next_pair={:.1}", ns_fused_neon / next_pairs as f64);
    }

    {
        let next_pairs = pairs / 2;
        let ns_fused_ilp = best_ns(reps, || {
            let res = ilp::gkr_bind_and_eval_block_ilp4(
                &fold_src,
                fold_src.len(),
                r_fold,
                &mut fold_out,
                0,
                &eq_lo[..next_pairs],
                alpha,
                true,
            );
            black_box((fold_out[0], res));
        });
        println!("KB gkr_bind_and_eval_ilp ns_per_next_pair={:.1}", ns_fused_ilp / next_pairs as f64);
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let next_pairs = pairs / 2;
        let ns_fused_ifma = best_ns(reps, || {
            let res = unsafe {
                stream::ifma::gkr_bind_and_eval_block_ifma(
                    &fold_src,
                    fold_src.len(),
                    r_fold,
                    &mut fold_out,
                    0,
                    &eq_lo[..next_pairs],
                    alpha,
                    true,
                )
            };
            black_box((fold_out[0], res));
        });
        println!("KB gkr_bind_and_eval_ifma ns_per_next_pair={:.1}", ns_fused_ifma / next_pairs as f64);
    }

    // 8. Round-0 polynomial accumulation (`2048` `u`s, `skip1 = true`, levels 0 and 1).
    for level in 0..=1usize {
        let n = 1usize << level;
        let m = 2 * n;
        let ns_r0_scalar = best_ns(reps, || {
            let mut acc = [[[BaseMac::default(); 2]; 4]; 3];
            let lin2 = |c1: [[i64; 2]; 2], c0: [[i64; 2]; 2]| -> [[i64; 2]; 2] {
                core::array::from_fn(|j| core::array::from_fn(|p| 2 * c1[j][p] - c0[j][p]))
            };
            for u in 0..pairs {
                let e = eq_lo[u];
                let k0 = 4 * u * n;
                let c: [[[i64; 2]; 2]; 4] =
                    core::array::from_fn(|q| stream::child_small(&keys[k0 + q * n..k0 + (q + 1) * n]));
                for t in [0usize, 2] {
                    let (l, r) = if t == 0 {
                        (c[0], c[1])
                    } else {
                        (lin2(c[2], c[0]), lin2(c[3], c[1]))
                    };
                    let prod = stream::monic_mul_small(&l[..n], &r[..n]);
                    for j in 0..m {
                        acc[t][j][0].mac(stream::i128_to_f(prod[j][0]), e);
                        acc[t][j][1].mac(stream::i128_to_f(prod[j][1]), e);
                    }
                }
            }
            black_box(acc[0][0][0].reduce());
        });
        println!("KB gkr_round0_l{level}_scalar ns_per_u={:.1}", ns_r0_scalar / pairs as f64);

        let ns_r0_ilp = best_ns(reps, || {
            let mut k = ilp::GkrRound0Ilp2::new(level);
            for u in (0..pairs).step_by(2) {
                k.add2(&keys[4 * u * n..4 * (u + 2) * n], &eq_lo[u..u + 2], false);
            }
            black_box(k.take());
        });
        println!("KB gkr_round0_l{level}_ilp ns_per_u={:.1}", ns_r0_ilp / pairs as f64);

        #[cfg(target_arch = "aarch64")]
        {
            let ns_r0_neon = best_ns(reps, || {
                let mut k = stream::neon::GkrRound0Sums2::new(level);
                for u in (0..pairs).step_by(2) {
                    k.add2(&keys[4 * u * n..4 * (u + 2) * n], &eq_lo[u..u + 2], false);
                }
                black_box(k.take());
            });
            println!("KB gkr_round0_l{level}_neon ns_per_u={:.1}", ns_r0_neon / pairs as f64);
        }
    }
}
