//! Explicit instruction-level-parallel (ILP) GKR-LogUp kernels using 16-product lazy `F_{q^4}`
//! schoolbook accumulators (`Fq4ProdAcc`, `Fq4PreMul`, `Fq4::mul2_sum_lazy`).
//!
//! Designed for wide out-of-order cores with fast pipelined 64-bit integer multipliers: exposes
//! 2-to-4 independent dependency chains per loop body, hoists `3 * q_i` pre-scaling out of inner
//! loops, halves modular reductions in numerator and sum-check dual products, and evaluates
//! `level >= 4` implicit nodes by combining 4-way `level = 3` node polynomials rather than
//! quadratic degree-16 schoolbook convolution.

#![forbid(unsafe_code)]
#![cfg_attr(target_arch = "wasm32", allow(dead_code))]

use super::{
    child_small, i128_to_f, kxw, monic_mul_small, mul_u, node_poly, reduce_wide, BaseMac,
    Fraction, GammaPowers, PolyWeights, PAD,
};
use crate::fext::{ExtProdAcc, Fq2, Fq4, Fq4PreMul, Fq4ProdAcc};
use crate::field::F;

/// Single-coordinate 192-bit delayed-reduction accumulator (`3` 64-bit GPRs).
#[derive(Clone, Copy, Default)]
struct Wide1 {
    lo: u128,
    hi: u64,
}

impl Wide1 {
    #[inline(always)]
    fn mac(&mut self, a: u64, b: u64) {
        let (s, o) = self.lo.overflowing_add(crate::field::mul_wide(a, b));
        self.lo = s;
        self.hi += u64::from(o);
    }

    #[inline(always)]
    fn reduce(self) -> F {
        reduce_wide(self.lo, self.hi)
    }
}

/// Single-pair fraction combination with a single 4-coordinate reduction on the numerator sum
/// `a.num * b.den + b.num * a.den`.
#[inline]
pub(crate) fn combine_ilp1(a: Fraction, b: Fraction) -> Fraction {
    let den = a.denominator.mul_lazy(b.denominator);
    let num = if a.numerator == Fq4::ONE && b.numerator == Fq4::ONE {
        a.denominator.add(b.denominator)
    } else {
        Fq4::mul2_sum_lazy(a.numerator, b.denominator, b.numerator, a.denominator)
    };
    Fraction { numerator: num, denominator: den }
}

/// Four-way interleaved fraction combination: issues four independent denominator products and
/// four single-reduction numerator dual products without cross-lane dependencies.
#[inline]
pub(crate) fn combine4_ilp(a: [Fraction; 4], b: [Fraction; 4]) -> [Fraction; 4] {
    let d0 = a[0].denominator.mul_lazy(b[0].denominator);
    let d1 = a[1].denominator.mul_lazy(b[1].denominator);
    let d2 = a[2].denominator.mul_lazy(b[2].denominator);
    let d3 = a[3].denominator.mul_lazy(b[3].denominator);
    if a[0].numerator == Fq4::ONE
        && b[0].numerator == Fq4::ONE
        && a[1].numerator == Fq4::ONE
        && b[1].numerator == Fq4::ONE
        && a[2].numerator == Fq4::ONE
        && b[2].numerator == Fq4::ONE
        && a[3].numerator == Fq4::ONE
        && b[3].numerator == Fq4::ONE
    {
        return [
            Fraction { numerator: a[0].denominator.add(b[0].denominator), denominator: d0 },
            Fraction { numerator: a[1].denominator.add(b[1].denominator), denominator: d1 },
            Fraction { numerator: a[2].denominator.add(b[2].denominator), denominator: d2 },
            Fraction { numerator: a[3].denominator.add(b[3].denominator), denominator: d3 },
        ];
    }
    let n0 = if a[0].numerator == Fq4::ONE && b[0].numerator == Fq4::ONE {
        a[0].denominator.add(b[0].denominator)
    } else {
        Fq4::mul2_sum_lazy(a[0].numerator, b[0].denominator, b[0].numerator, a[0].denominator)
    };
    let n1 = if a[1].numerator == Fq4::ONE && b[1].numerator == Fq4::ONE {
        a[1].denominator.add(b[1].denominator)
    } else {
        Fq4::mul2_sum_lazy(a[1].numerator, b[1].denominator, b[1].numerator, a[1].denominator)
    };
    let n2 = if a[2].numerator == Fq4::ONE && b[2].numerator == Fq4::ONE {
        a[2].denominator.add(b[2].denominator)
    } else {
        Fq4::mul2_sum_lazy(a[2].numerator, b[2].denominator, b[2].numerator, a[2].denominator)
    };
    let n3 = if a[3].numerator == Fq4::ONE && b[3].numerator == Fq4::ONE {
        a[3].denominator.add(b[3].denominator)
    } else {
        Fq4::mul2_sum_lazy(a[3].numerator, b[3].denominator, b[3].numerator, a[3].denominator)
    };
    [
        Fraction { numerator: n0, denominator: d0 },
        Fraction { numerator: n1, denominator: d1 },
        Fraction { numerator: n2, denominator: d2 },
        Fraction { numerator: n3, denominator: d3 },
    ]
}

/// Combine `buf` in place `levels` times using four-way [`combine4_ilp`].
pub(crate) fn reduce_in_place_ilp4(buf: &mut [Fraction], levels: usize) {
    let mut n = buf.len();
    for _ in 0..levels {
        n /= 2;
        let mut i = 0usize;
        while i + 4 <= n {
            let r = combine4_ilp(
                [buf[2 * i], buf[2 * i + 2], buf[2 * i + 4], buf[2 * i + 6]],
                [buf[2 * i + 1], buf[2 * i + 3], buf[2 * i + 5], buf[2 * i + 7]],
            );
            buf[i] = r[0];
            buf[i + 1] = r[1];
            buf[i + 2] = r[2];
            buf[i + 3] = r[3];
            i += 4;
        }
        while i < n {
            buf[i] = combine_ilp1(buf[2 * i], buf[2 * i + 1]);
            i += 1;
        }
    }
}

/// Evaluate `(Q'(gamma), Q(gamma))` for four independent nodes at `level` (`2` or `3`,
/// `n = 2^level` keys per node), sharing `gamma` power loads across all four accumulators while
/// keeping only four `Wide1` accumulators (`12` GPRs) live per coordinate loop to avoid spills.
#[inline]
pub(crate) fn poly_node4_ilp(keys: &[u32], level: usize, gp: &GammaPowers) -> [Fraction; 4] {
    let n = 1usize << level;
    debug_assert!((2..=3).contains(&level) && keys.len() >= 4 * n);
    let mut c = [[Fq2::ZERO; 16]; 4];
    for l in 0..4 {
        node_poly(&keys[l * n..(l + 1) * n], &mut c[l]);
    }
    let mut p_coords = [[F::ZERO; 4]; 4];
    let mut q_coords = [[F::ZERO; 4]; 4];
    for k in 0..4 {
        let mut qk = [Wide1::default(); 4];
        for j in 0..n {
            let pw = gp.pw[j].to_base_coeffs()[k].0;
            let upw = gp.upw[j].to_base_coeffs()[k].0;
            for l in 0..4 {
                qk[l].mac(c[l][j].c0.0, pw);
                qk[l].mac(c[l][j].c1.0, upw);
            }
        }
        let top_q = gp.pw[n].to_base_coeffs()[k];
        for l in 0..4 {
            q_coords[l][k] = qk[l].reduce().add(top_q);
        }

        let mut pk = [Wide1::default(); 4];
        for j in 1..n {
            let dpw = gp.dpw[j].to_base_coeffs()[k].0;
            let udpw = gp.udpw[j].to_base_coeffs()[k].0;
            for l in 0..4 {
                pk[l].mac(c[l][j].c0.0, dpw);
                pk[l].mac(c[l][j].c1.0, udpw);
            }
        }
        let top_p = gp.dpw[n].to_base_coeffs()[k];
        for l in 0..4 {
            p_coords[l][k] = pk[l].reduce().add(top_p);
        }
    }
    core::array::from_fn(|l| Fraction {
        numerator: Fq4::from_base_coeffs(p_coords[l][0], p_coords[l][1], p_coords[l][2], p_coords[l][3]),
        denominator: Fq4::from_base_coeffs(q_coords[l][0], q_coords[l][1], q_coords[l][2], q_coords[l][3]),
    })
}

/// Nodes at `level >= 2` over `keys` (multiple of `2^level` real keys): writes into caller's
/// `nodes` buffer to avoid per-block heap allocations.
pub(crate) fn node_values_ilp4_into(
    keys: &[u32],
    level: usize,
    gp: &GammaPowers,
    nodes: &mut Vec<Fraction>,
) {
    let base = level.min(3);
    let n_base = 1usize << base;
    let cnt = keys.len() >> base;
    nodes.clear();
    nodes.resize(cnt.next_multiple_of(4), Fraction::ZERO);
    let mut tail = [0u32; 32];
    for (g, dst) in nodes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let k0 = 4 * n_base * g;
        let ks = if k0 + 4 * n_base <= keys.len() {
            &keys[k0..k0 + 4 * n_base]
        } else {
            let rem = keys.len() - k0;
            tail[..rem].copy_from_slice(&keys[k0..]);
            &tail[..4 * n_base]
        };
        *dst = poly_node4_ilp(ks, base, gp);
    }
    nodes.truncate(cnt);
    if level > base {
        reduce_in_place_ilp4(nodes, level - base);
        nodes.truncate(cnt >> (level - base));
    }
}

/// Nodes at `level >= 2` over `keys` (multiple of `2^level` real keys): evaluates `level.min(3)`
/// nodes four at a time via [`poly_node4_ilp`], then reduces pairs with [`reduce_in_place_ilp4`].
pub(crate) fn node_values_ilp4(keys: &[u32], level: usize, gp: &GammaPowers) -> Vec<Fraction> {
    let mut nodes = Vec::new();
    node_values_ilp4_into(keys, level, gp, &mut nodes);
    nodes
}

/// Two-pair-interleaved `u128` accumulation of leaf (`level = 0`) or level-1 `eqr`-weighted sums
/// (`eqr.len() <= 128`, `keys.len() >= (2 * eqr.len()) << level`).
///
/// Each pair contributes `< 2^112.1` per coordinate, so 128 terms stay `< 2^119.1 < 2^128` and
/// two independent `u128` accumulator banks merge without overflow before one modular reduction.
pub(crate) fn fast_block_ilp2(keys: &[u32], level: usize, eqr: &[Fq4], gamma: Fq4) -> [Fq4; 4] {
    let nb = eqr.len();
    debug_assert!(nb <= 128 && level <= 1 && keys.len() >= (2 * nb) << level);
    let mut s_a = Fq4::ZERO;
    let mut s_b = Fq4::ZERO;
    let mut t1_a = [[0u128; 4]; 2];
    let mut t1_b = [[0u128; 4]; 2];
    let mut t2_a = [[0u128; 4]; 2];
    let mut t2_b = [[0u128; 4]; 2];

    let step_one = |b: usize,
                    e: Fq4,
                    t1: &mut [[u128; 4]; 2],
                    t2: &mut [[u128; 4]; 2]| {
        let ec = e.to_base_coeffs().map(|x| u128::from(x.0));
        let uc = mul_u(e).to_base_coeffs().map(|x| u128::from(x.0));
        for side in 0..2 {
            let c = 2 * b + side;
            if level == 0 {
                let (x, w) = kxw(keys[c]);
                let (xu, wu) = (u128::from(x), u128::from(w));
                for i in 0..4 {
                    t1[side][i] += ec[i] * xu + uc[i] * wu;
                }
            } else {
                let ((xa, wa), (xb, wb)) = (kxw(keys[2 * c]), kxw(keys[2 * c + 1]));
                let (s0, s1) = (u128::from(xa + xb), u128::from(wa + wb));
                let (p0, p1) = (
                    u128::from(xa * xb + 3 * wa * wb),
                    u128::from(xa * wb + xb * wa),
                );
                for i in 0..4 {
                    t1[side][i] += ec[i] * s0 + uc[i] * s1;
                    t2[side][i] += ec[i] * p0 + uc[i] * p1;
                }
            }
        }
    };

    let mut b = 0usize;
    while b + 2 <= nb {
        let e0 = eqr[b];
        let e1 = eqr[b + 1];
        s_a = s_a.add(e0);
        s_b = s_b.add(e1);
        step_one(b, e0, &mut t1_a, &mut t2_a);
        step_one(b + 1, e1, &mut t1_b, &mut t2_b);
        b += 2;
    }
    if b < nb {
        let e0 = eqr[b];
        s_a = s_a.add(e0);
        step_one(b, e0, &mut t1_a, &mut t2_a);
    }

    let s = s_a.add(s_b);
    let red = |x: [u128; 4], y: [u128; 4]| -> Fq4 {
        let r: [F; 4] = core::array::from_fn(|i| F(crate::field::reduce128_pub(x[i] + y[i])));
        Fq4::from_base_coeffs(r[0], r[1], r[2], r[3])
    };
    let a0 = red(t1_a[0], t1_b[0]);
    let a1 = red(t1_a[1], t1_b[1]);
    let gp = Fq4PreMul::new(gamma);
    let gs = gp.mul(s);
    if level == 0 {
        [s, s, gs.sub(a0), gs.sub(a1)]
    } else {
        let b0 = red(t2_a[0], t2_b[0]);
        let b1 = red(t2_a[1], t2_b[1]);
        let two_gs = gs.add(gs);
        let g2s = gp.mul(gs);
        [
            two_gs.sub(a0),
            two_gs.sub(a1),
            g2s.sub(gp.mul(a0)).add(b0),
            g2s.sub(gp.mul(a1)).add(b1),
        ]
    }
}

/// Interleaved left/right [`super::ImageLeaves::poly_block`]: stages up to 8 pairs of child
/// polynomials at a time and accumulates per output coordinate (`12` GPRs live per loop) so weight
/// loads `(wq, wqu, wp, wpu)` are shared across left and right children without register spills.
pub(crate) fn poly_block_ilp2(keys: &[u32], first: usize, w: &PolyWeights) -> [Fq4; 4] {
    const PAIR_CHUNK: usize = 8;
    let n = w.n;
    let pairs = w.wq.len() / n;
    let mut out_coords = [[F::ZERO; 4]; 4];
    let mut cl = [[Fq2::ZERO; 16]; PAIR_CHUNK];
    let mut cr = [[Fq2::ZERO; 16]; PAIR_CHUNK];
    let mut b0 = 0usize;
    while b0 < pairs {
        let cnt = (pairs - b0).min(PAIR_CHUNK);
        for s in 0..cnt {
            let ch0 = first + 2 * (b0 + s);
            node_poly(&keys[ch0 * n..(ch0 + 1) * n], &mut cl[s]);
            node_poly(&keys[(ch0 + 1) * n..(ch0 + 2) * n], &mut cr[s]);
        }
        for k in 0..4 {
            let mut acc = [Wide1::default(); 4];
            for s in 0..cnt {
                let base = (b0 + s) * n;
                for j in 0..n {
                    let wq = w.wq[base + j].to_base_coeffs()[k].0;
                    let wqu = w.wqu[base + j].to_base_coeffs()[k].0;
                    acc[2].mac(cl[s][j].c0.0, wq);
                    acc[2].mac(cl[s][j].c1.0, wqu);
                    acc[3].mac(cr[s][j].c0.0, wq);
                    acc[3].mac(cr[s][j].c1.0, wqu);
                    if j > 0 {
                        let wp = w.wp[base + j].to_base_coeffs()[k].0;
                        let wpu = w.wpu[base + j].to_base_coeffs()[k].0;
                        acc[0].mac(cl[s][j].c0.0, wp);
                        acc[0].mac(cl[s][j].c1.0, wpu);
                        acc[1].mac(cr[s][j].c0.0, wp);
                        acc[1].mac(cr[s][j].c1.0, wpu);
                    }
                }
            }
            for m in 0..4 {
                out_coords[m][k] = out_coords[m][k].add(acc[m].reduce());
            }
        }
        b0 += cnt;
    }
    let mk = |c: [F; 4]| Fq4::from_base_coeffs(c[0], c[1], c[2], c[3]);
    [
        mk(out_coords[0]).add(w.sp),
        mk(out_coords[1]).add(w.sp),
        mk(out_coords[2]).add(w.sq),
        mk(out_coords[3]).add(w.sq),
    ]
}

const ILP_ACC_CHUNK: usize = 1 << 20;

/// Delayed-reduction `[sum_b e_b p_L, sum_b e_b p_R, sum_b e_b q_L, sum_b e_b q_R]`: pre-scales
/// small chunks of `e_b` once (`Fq4PreMul`) and runs one register-resident `Fq4ProdAcc` (`12` GPRs)
/// per output component so neither `mul_eta` nor stack spills occur inside the inner loop.
pub(crate) fn block_sums_ilp(ch: &[Fraction], eqr: &[Fq4]) -> [Fq4; 4] {
    const BS_PRE_CHUNK: usize = 16;
    let mut out = [Fq4::ZERO; 4];
    let mut start = 0usize;
    while start < eqr.len() {
        let end = (start + ILP_ACC_CHUNK).min(eqr.len());
        let mut a0 = Fq4ProdAcc::default();
        let mut a1 = Fq4ProdAcc::default();
        let mut a2 = Fq4ProdAcc::default();
        let mut a3 = Fq4ProdAcc::default();
        let mut pre = [Fq4PreMul::new(Fq4::ZERO); BS_PRE_CHUNK];
        let mut b0 = start;
        while b0 < end {
            let cnt = (end - b0).min(BS_PRE_CHUNK);
            for s in 0..cnt {
                pre[s] = Fq4PreMul::new(eqr[b0 + s]);
            }
            for s in 0..cnt {
                pre[s].mac_into(ch[2 * (b0 + s)].numerator, &mut a0);
            }
            for s in 0..cnt {
                pre[s].mac_into(ch[2 * (b0 + s) + 1].numerator, &mut a1);
            }
            for s in 0..cnt {
                pre[s].mac_into(ch[2 * (b0 + s)].denominator, &mut a2);
            }
            for s in 0..cnt {
                pre[s].mac_into(ch[2 * (b0 + s) + 1].denominator, &mut a3);
            }
            b0 += cnt;
        }
        out[0] = out[0].add(a0.reduce());
        out[1] = out[1].add(a1.reduce());
        out[2] = out[2].add(a2.reduce());
        out[3] = out[3].add(a3.reduce());
        start = end;
    }
    out
}

/// Four-pair interleaved GKR sum-check summand accumulator (`e * (p_L q_R + q_L (p_R + alpha q_R))`
/// at `t = 0, [1], 2`) with pre-scaled `alpha`, single-reduction `mul2_sum_lazy`, and dual
/// [`Fq4ProdAcc`] accumulator banks.
pub(crate) struct GkrSummandIlp4 {
    acc_a: [Fq4ProdAcc; 3],
    acc_b: [Fq4ProdAcc; 3],
    flushed: [Fq4; 3],
    pending: usize,
    alpha: Fq4PreMul,
}

impl GkrSummandIlp4 {
    pub(crate) fn new(alpha: Fq4) -> Self {
        Self {
            acc_a: [Fq4ProdAcc::default(); 3],
            acc_b: [Fq4ProdAcc::default(); 3],
            flushed: [Fq4::ZERO; 3],
            pending: 0,
            alpha: Fq4PreMul::new(alpha),
        }
    }

    #[inline]
    pub(crate) fn add4(
        &mut self,
        e: &[Fq4; 4],
        v0: &[[Fq4; 4]; 4],
        v1: &[[Fq4; 4]; 4],
        skip1: bool,
    ) {
        let v2: [[Fq4; 4]; 4] = core::array::from_fn(|l| {
            core::array::from_fn(|j| v1[l][j].add(v1[l][j]).sub(v0[l][j]))
        });
        for t in 0..3 {
            if t == 1 && skip1 {
                continue;
            }
            let vt = match t {
                0 => v0,
                1 => v1,
                _ => &v2,
            };
            let aq0 = self.alpha.mul(vt[0][3]);
            let aq1 = self.alpha.mul(vt[1][3]);
            let aq2 = self.alpha.mul(vt[2][3]);
            let aq3 = self.alpha.mul(vt[3][3]);
            let w0 = vt[0][1].add(aq0);
            let w1 = vt[1][1].add(aq1);
            let w2 = vt[2][1].add(aq2);
            let w3 = vt[3][1].add(aq3);
            let s0 = Fq4::mul2_sum_lazy(vt[0][0], vt[0][3], vt[0][2], w0);
            let s1 = Fq4::mul2_sum_lazy(vt[1][0], vt[1][3], vt[1][2], w1);
            let s2 = Fq4::mul2_sum_lazy(vt[2][0], vt[2][3], vt[2][2], w2);
            let s3 = Fq4::mul2_sum_lazy(vt[3][0], vt[3][3], vt[3][2], w3);
            self.acc_a[t].mac(e[0], s0);
            self.acc_b[t].mac(e[1], s1);
            self.acc_a[t].mac(e[2], s2);
            self.acc_b[t].mac(e[3], s3);
        }
        self.pending += 2;
        if self.pending >= ILP_ACC_CHUNK {
            self.flush();
        }
    }

    #[inline]
    pub(crate) fn add1(&mut self, e: Fq4, v0: [Fq4; 4], v1: [Fq4; 4], skip1: bool) {
        let v2: [Fq4; 4] = core::array::from_fn(|j| v1[j].add(v1[j]).sub(v0[j]));
        for t in 0..3 {
            if t == 1 && skip1 {
                continue;
            }
            let vt = match t {
                0 => v0,
                1 => v1,
                _ => v2,
            };
            let w = vt[1].add(self.alpha.mul(vt[3]));
            let s = Fq4::mul2_sum_lazy(vt[0], vt[3], vt[2], w);
            self.acc_a[t].mac(e, s);
        }
        self.pending += 1;
        if self.pending >= ILP_ACC_CHUNK {
            self.flush();
        }
    }

    #[inline(never)]
    fn flush(&mut self) {
        if self.pending == 0 {
            return;
        }
        for t in 0..3 {
            let sum = core::mem::take(&mut self.acc_a[t])
                .reduce()
                .add(core::mem::take(&mut self.acc_b[t]).reduce());
            self.flushed[t] = self.flushed[t].add(sum);
        }
        self.pending = 0;
    }

    pub(crate) fn take(&mut self) -> [Fq4; 3] {
        self.flush();
        core::mem::replace(&mut self.flushed, [Fq4::ZERO; 3])
    }
}

/// Multilinear pair bind `out[k] = src[2k] + r * (src[2k+1] - src[2k])` with pre-scaled `r` and
/// four-component / two-pair unrolling.
pub(crate) fn gkr_fold_pairs_ilp4(src: &[[Fq4; 4]], r: Fq4, out: &mut [[Fq4; 4]]) {
    let paired = out.len().min(src.len() / 2);
    let rp = Fq4PreMul::new(r);
    let mut k = 0usize;
    while k + 2 <= paired {
        let o0 = rp.lerp4(&src[2 * k], &src[2 * k + 1]);
        let o1 = rp.lerp4(&src[2 * k + 2], &src[2 * k + 3]);
        out[k] = o0;
        out[k + 1] = o1;
        k += 2;
    }
    if k < paired {
        out[k] = rp.lerp4(&src[2 * k], &src[2 * k + 1]);
    }
}

/// In-place multilinear bind over split halves `a[k] = a[k] + r * (b[k] - a[k])`.
pub(crate) fn gkr_fold_two_in_place_ilp4(a: &mut [[Fq4; 4]], b: &[[Fq4; 4]], r: Fq4) {
    let n = a.len().min(b.len());
    let rp = Fq4PreMul::new(r);
    let mut k = 0usize;
    while k + 2 <= n {
        let o0 = rp.lerp4(&a[k], &b[k]);
        let o1 = rp.lerp4(&a[k + 1], &b[k + 1]);
        a[k] = o0;
        a[k + 1] = o1;
        k += 2;
    }
    if k < n {
        a[k] = rp.lerp4(&a[k], &b[k]);
    }
}

/// Evaluate the GKR cubic round summand over `eq_lo.len()` pairs of `elems[..n_elems]` with
/// four-way [`GkrSummandIlp4`].
pub(crate) fn eval_block_ilp4(
    elems: &[[Fq4; 4]],
    n_elems: usize,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    debug_assert!(n_elems <= elems.len());
    let mut kern = GkrSummandIlp4::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut u = 0usize;
    while u + 4 <= pairs_cnt && 2 * (u + 4) <= n_elems {
        let e4 = [eq_lo[u], eq_lo[u + 1], eq_lo[u + 2], eq_lo[u + 3]];
        ei = ei.add(e4[0]).add(e4[1]).add(e4[2]).add(e4[3]);
        let a4 = [elems[2 * u], elems[2 * u + 2], elems[2 * u + 4], elems[2 * u + 6]];
        let b4 = [elems[2 * u + 1], elems[2 * u + 3], elems[2 * u + 5], elems[2 * u + 7]];
        kern.add4(&e4, &a4, &b4, skip1);
        u += 4;
    }
    while u < pairs_cnt {
        let e = eq_lo[u];
        ei = ei.add(e);
        let v0 = if 2 * u < n_elems { elems[2 * u] } else { PAD };
        let v1 = if 2 * u + 1 < n_elems { elems[2 * u + 1] } else { PAD };
        kern.add1(e, v0, v1, skip1);
        u += 1;
    }
    (kern.take(), ei)
}

/// Fused single-pass multilinear bind + next-round summand evaluation with pre-scaled `r` and
/// four-way [`GkrSummandIlp4`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn gkr_bind_and_eval_block_ilp4(
    src: &[[Fq4; 4]],
    n_src: usize,
    r: Fq4,
    dst_block: &mut [[Fq4; 4]],
    u_base: usize,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    let half = n_src.div_ceil(2);
    let dst_elem_lo = 2 * u_base;
    debug_assert!(n_src <= src.len());
    debug_assert_eq!(dst_block.len(), (2 * (u_base + pairs_cnt)).min(half).saturating_sub(dst_elem_lo));

    let rp = Fq4PreMul::new(r);
    let mut kern = GkrSummandIlp4::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut off = 0usize;

    while off + 4 <= pairs_cnt && 4 * (u_base + off + 4) <= n_src {
        let u = u_base + off;
        let mut w0 = [[Fq4::ZERO; 4]; 4];
        let mut w1 = [[Fq4::ZERO; 4]; 4];
        for l in 0..4 {
            let base = 4 * (u + l);
            let f0 = rp.lerp4(&src[base], &src[base + 1]);
            let f1 = rp.lerp4(&src[base + 2], &src[base + 3]);
            dst_block[2 * (off + l)] = f0;
            dst_block[2 * (off + l) + 1] = f1;
            w0[l] = f0;
            w1[l] = f1;
        }
        let e4 = [eq_lo[off], eq_lo[off + 1], eq_lo[off + 2], eq_lo[off + 3]];
        ei = ei.add(e4[0]).add(e4[1]).add(e4[2]).add(e4[3]);
        kern.add4(&e4, &w0, &w1, skip1);
        off += 4;
    }

    let fold_one = |k: usize| -> [Fq4; 4] {
        let a = src[2 * k];
        let b = if 2 * k + 1 < n_src { src[2 * k + 1] } else { PAD };
        rp.lerp4(&a, &b)
    };
    while off < pairs_cnt {
        let u = u_base + off;
        let k0 = 2 * u;
        let w0 = if k0 < half {
            let v = fold_one(k0);
            dst_block[k0 - dst_elem_lo] = v;
            v
        } else {
            PAD
        };
        let w1 = if k0 + 1 < half {
            let v = fold_one(k0 + 1);
            dst_block[k0 + 1 - dst_elem_lo] = v;
            v
        } else {
            PAD
        };
        let e = eq_lo[off];
        ei = ei.add(e);
        kern.add1(e, w0, w1, skip1);
        off += 1;
    }
    (kern.take(), ei)
}

/// Fused in-place split-half fold `a[k] = lerp(a[k], b[k], r)` + round summand evaluation with
/// pre-scaled `r` and four-way [`GkrSummandIlp4`].
pub(crate) fn gkr_fold_two_and_eval_block_ilp4(
    a: &mut [[Fq4; 4]],
    b: &[[Fq4; 4]],
    r: Fq4,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let n = a.len();
    let pairs_cnt = eq_lo.len();
    debug_assert_eq!(n, b.len());

    let rp = Fq4PreMul::new(r);
    let mut kern = GkrSummandIlp4::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut off = 0usize;

    while off + 4 <= pairs_cnt && 2 * (off + 4) <= n {
        let mut w0 = [[Fq4::ZERO; 4]; 4];
        let mut w1 = [[Fq4::ZERO; 4]; 4];
        for l in 0..4 {
            let k0 = 2 * (off + l);
            let f0 = rp.lerp4(&a[k0], &b[k0]);
            let f1 = rp.lerp4(&a[k0 + 1], &b[k0 + 1]);
            a[k0] = f0;
            a[k0 + 1] = f1;
            w0[l] = f0;
            w1[l] = f1;
        }
        let e4 = [eq_lo[off], eq_lo[off + 1], eq_lo[off + 2], eq_lo[off + 3]];
        ei = ei.add(e4[0]).add(e4[1]).add(e4[2]).add(e4[3]);
        kern.add4(&e4, &w0, &w1, skip1);
        off += 4;
    }

    while off < pairs_cnt {
        let k0 = 2 * off;
        let w0 = if k0 < n {
            let v = rp.lerp4(&a[k0], &b[k0]);
            a[k0] = v;
            v
        } else {
            PAD
        };
        let w1 = if k0 + 1 < n {
            let v = rp.lerp4(&a[k0 + 1], &b[k0 + 1]);
            a[k0 + 1] = v;
            v
        } else {
            PAD
        };
        let e = eq_lo[off];
        ei = ei.add(e);
        kern.add1(e, w0, w1, skip1);
        off += 1;
    }
    (kern.take(), ei)
}

/// Two-way interleaved round-0 polynomial accumulator for implicit layers at `level` `0` or `1`.
pub(crate) struct GkrRound0Ilp2 {
    n: usize,
    acc_a: [[[BaseMac; 2]; 4]; 3],
    acc_b: [[[BaseMac; 2]; 4]; 3],
    flushed: [[[Fq4; 2]; 4]; 3],
    pending: usize,
}

impl GkrRound0Ilp2 {
    pub(crate) fn new(level: usize) -> Self {
        debug_assert!(level <= 1);
        Self {
            n: 1 << level,
            acc_a: [[[BaseMac::default(); 2]; 4]; 3],
            acc_b: [[[BaseMac::default(); 2]; 4]; 3],
            flushed: [[[Fq4::ZERO; 2]; 4]; 3],
            pending: 0,
        }
    }

    #[inline]
    pub(crate) fn add2(&mut self, keys: &[u32], e: &[Fq4], with1: bool) {
        let n = self.n;
        let m = 2 * n;
        debug_assert!(keys.len() >= 8 * n && e.len() >= 2);
        let c0: [[[i64; 2]; 2]; 4] =
            core::array::from_fn(|q| child_small(&keys[q * n..(q + 1) * n]));
        let c1: [[[i64; 2]; 2]; 4] =
            core::array::from_fn(|q| child_small(&keys[(4 + q) * n..(4 + q + 1) * n]));
        let lin2 = |a: [[i64; 2]; 2], b: [[i64; 2]; 2]| -> [[i64; 2]; 2] {
            core::array::from_fn(|j| core::array::from_fn(|p| 2 * a[j][p] - b[j][p]))
        };
        let (e0, e1) = (e[0], e[1]);
        for t in 0..3 {
            if t == 1 && !with1 {
                continue;
            }
            let (l0, r0, l1, r1) = match t {
                0 => (c0[0], c0[1], c1[0], c1[1]),
                1 => (c0[2], c0[3], c1[2], c1[3]),
                _ => (
                    lin2(c0[2], c0[0]),
                    lin2(c0[3], c0[1]),
                    lin2(c1[2], c1[0]),
                    lin2(c1[3], c1[1]),
                ),
            };
            let p0 = monic_mul_small(&l0[..n], &r0[..n]);
            let p1 = monic_mul_small(&l1[..n], &r1[..n]);
            for j in 0..m {
                self.acc_a[t][j][0].mac(i128_to_f(p0[j][0]), e0);
                self.acc_a[t][j][1].mac(i128_to_f(p0[j][1]), e0);
                self.acc_b[t][j][0].mac(i128_to_f(p1[j][0]), e1);
                self.acc_b[t][j][1].mac(i128_to_f(p1[j][1]), e1);
            }
        }
        self.pending += 1;
        if self.pending >= ILP_ACC_CHUNK {
            self.flush();
        }
    }

    #[inline(never)]
    fn flush(&mut self) {
        if self.pending == 0 {
            return;
        }
        let m = 2 * self.n;
        for t in 0..3 {
            for j in 0..m {
                for p in 0..2 {
                    let s = core::mem::take(&mut self.acc_a[t][j][p])
                        .reduce()
                        .add(core::mem::take(&mut self.acc_b[t][j][p]).reduce());
                    self.flushed[t][j][p] = self.flushed[t][j][p].add(s);
                }
            }
        }
        self.pending = 0;
    }

    pub(crate) fn take(&mut self) -> [[[Fq4; 2]; 4]; 3] {
        self.flush();
        core::mem::replace(&mut self.flushed, [[[Fq4::ZERO; 2]; 4]; 3])
    }
}

/// Bias for `p01_re` at `t = 2` in [`GkrRound1Level0Acc`] (keeps every slot non-negative `< 2^52`).
const R1L0_BIAS_P01_RE: u64 = (1u64 << 50) + (1u64 << 21);

/// Flush threshold for `u128` accumulation of `< 2^52` values times `< 2^64` coordinates:
/// `2048 * 2^52 * 2^64 = 2^127 < 2^128`.
const R1L0_ACC_FLUSH: usize = 2048;

/// Scalar / ILP accumulator for level-0 round 1 (`rs = [r_0]`) small-integer bilinear expansion:
/// accumulates the 5 `F_{q^2}` terms `[s0, s1, p00, p01, p11]` (10 `F_q` slots) in `u128` without
/// carry limbs or `Fq4 x Fq4` multiplications.
pub(crate) struct GkrRound1Level0Acc {
    acc: [[[[u128; 4]; 10]; 3]; 1],
    flushed: [[[Fq4; 2]; 5]; 3],
    e_sum: Fq4,
    pending: usize,
}

impl GkrRound1Level0Acc {
    pub(crate) fn new() -> Self {
        Self {
            acc: [[[[0u128; 4]; 10]; 3]; 1],
            flushed: [[[Fq4::ZERO; 2]; 5]; 3],
            e_sum: Fq4::ZERO,
            pending: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn add1(&mut self, keys: &[u32], e: Fq4, with1: bool) {
        debug_assert!(keys.len() >= 8);
        let ec = e.to_base_coeffs().map(|c| u128::from(c.0));
        self.e_sum = self.e_sum.add(e);
        let k: [(i64, i64); 8] = core::array::from_fn(|j| {
            let (x, w) = kxw(keys[j]);
            (x as i64, w as i64)
        });
        let accum = |slot_acc: &mut [[u128; 4]; 10], vals: [u64; 10]| {
            for s in 0..10 {
                let v = u128::from(vals[s]);
                for c in 0..4 {
                    slot_acc[s][c] += v * ec[c];
                }
            }
        };

        // t = 0: (k0, k1, k2, k3)
        {
            let ((x0, w0), (x1, w1), (x2, w2), (x3, w3)) = (k[0], k[1], k[2], k[3]);
            let vals: [u64; 10] = [
                (x0 + x1) as u64,
                (w0 + w1) as u64,
                (x2 + x3) as u64,
                (w2 + w3) as u64,
                (x0 * x1 + 3 * w0 * w1) as u64,
                (x0 * w1 + x1 * w0) as u64,
                (x0 * x3 + x2 * x1 + 3 * (w0 * w3 + w2 * w1)) as u64,
                (x0 * w3 + x3 * w0 + x2 * w1 + x1 * w2) as u64,
                (x2 * x3 + 3 * w2 * w3) as u64,
                (x2 * w3 + x3 * w2) as u64,
            ];
            accum(&mut self.acc[0][0], vals);
        }

        // t = 1: (k4, k5, k6, k7)
        if with1 {
            let ((x0, w0), (x1, w1), (x2, w2), (x3, w3)) = (k[4], k[5], k[6], k[7]);
            let vals: [u64; 10] = [
                (x0 + x1) as u64,
                (w0 + w1) as u64,
                (x2 + x3) as u64,
                (w2 + w3) as u64,
                (x0 * x1 + 3 * w0 * w1) as u64,
                (x0 * w1 + x1 * w0) as u64,
                (x0 * x3 + x2 * x1 + 3 * (w0 * w3 + w2 * w1)) as u64,
                (x0 * w3 + x3 * w0 + x2 * w1 + x1 * w2) as u64,
                (x2 * x3 + 3 * w2 * w3) as u64,
                (x2 * w3 + x3 * w2) as u64,
            ];
            accum(&mut self.acc[0][1], vals);
        }

        // t = 2: 2 * k_{j+4} - k_j, biased to non-negative values `< 2^52`.
        {
            let a0x = 2 * k[4].0 - k[0].0;
            let a0w = 2 * k[4].1 - k[0].1;
            let b0x = 2 * k[5].0 - k[1].0;
            let b0w = 2 * k[5].1 - k[1].1;
            let a1x = 2 * k[6].0 - k[2].0;
            let a1w = 2 * k[6].1 - k[2].1;
            let b1x = 2 * k[7].0 - k[3].0;
            let b1w = 2 * k[7].1 - k[3].1;
            let vals: [u64; 10] = [
                (a0x + b0x + (1i64 << 25)) as u64,
                (a0w + b0w + (1i64 << 9)) as u64,
                (a1x + b1x + (1i64 << 25)) as u64,
                (a1w + b1w + (1i64 << 9)) as u64,
                (a0x * b0x + 3 * a0w * b0w + (1i64 << 50)) as u64,
                (a0x * b0w + b0x * a0w + (1i64 << 35)) as u64,
                (a0x * b1x + a1x * b0x + 3 * (a0w * b1w + a1w * b0w) + R1L0_BIAS_P01_RE as i64)
                    as u64,
                (a0x * b1w + b1x * a0w + a1x * b0w + b0x * a1w + (1i64 << 35)) as u64,
                (a1x * b1x + 3 * a1w * b1w + (1i64 << 50)) as u64,
                (a1x * b1w + b1x * a1w + (1i64 << 35)) as u64,
            ];
            accum(&mut self.acc[0][2], vals);
        }

        self.pending += 1;
        if self.pending == R1L0_ACC_FLUSH {
            self.flush();
        }
    }

    #[inline(never)]
    fn flush(&mut self) {
        if self.pending == 0 {
            return;
        }
        for t in 0..3 {
            for s in 0..10 {
                let r: [F; 4] = core::array::from_fn(|c| {
                    let v = self.acc[0][t][s][c];
                    self.acc[0][t][s][c] = 0;
                    F(crate::field::reduce128_pub(v))
                });
                let fq = Fq4::from_base_coeffs(r[0], r[1], r[2], r[3]);
                self.flushed[t][s / 2][s % 2] = self.flushed[t][s / 2][s % 2].add(fq);
            }
        }
        self.pending = 0;
    }

    pub(crate) fn take(&mut self) -> [[[Fq4; 2]; 5]; 3] {
        self.flush();
        const T2_BIASES: [u64; 10] = [
            1u64 << 25,
            1u64 << 9,
            1u64 << 25,
            1u64 << 9,
            1u64 << 50,
            1u64 << 35,
            R1L0_BIAS_P01_RE,
            1u64 << 35,
            1u64 << 50,
            1u64 << 35,
        ];
        let mut out = core::mem::replace(&mut self.flushed, [[[Fq4::ZERO; 2]; 5]; 3]);
        let e_tot = core::mem::replace(&mut self.e_sum, Fq4::ZERO);
        for s in 0..10 {
            out[2][s / 2][s % 2] = out[2][s / 2][s % 2].sub(e_tot.mul_f(F(T2_BIASES[s])));
        }
        out
    }
}

/// Four-pair interleaved GKR summand accumulator specialized for unit numerators (`p_L = p_R = 1`):
/// halves `Fq4 x Fq4` multiplications from 4 to 2 per evaluation point `t`.
pub(crate) struct GkrSummandUnitIlp4 {
    acc_a: [Fq4ProdAcc; 3],
    acc_b: [Fq4ProdAcc; 3],
    flushed: [Fq4; 3],
    pending: usize,
    alpha: Fq4,
    inv_alpha: Fq4,
    e_sum: Fq4,
}

impl GkrSummandUnitIlp4 {
    pub(crate) fn new(alpha: Fq4) -> Self {
        debug_assert!(!alpha.is_zero());
        Self {
            acc_a: [Fq4ProdAcc::default(); 3],
            acc_b: [Fq4ProdAcc::default(); 3],
            flushed: [Fq4::ZERO; 3],
            pending: 0,
            alpha,
            inv_alpha: alpha.inv(),
            e_sum: Fq4::ZERO,
        }
    }

    #[inline]
    pub(crate) fn add4(&mut self, e: &[Fq4; 4], p: &[[Fq4; 4]; 4], skip1: bool) {
        self.e_sum = self.e_sum.add(e[0]).add(e[1]).add(e[2]).add(e[3]);
        let inv = self.inv_alpha;
        let q0: [[Fq4; 2]; 4] = core::array::from_fn(|l| [p[l][0].add(inv), p[l][1].add(inv)]);
        let q1: [[Fq4; 2]; 4] = core::array::from_fn(|l| [p[l][2].add(inv), p[l][3].add(inv)]);
        let q2: [[Fq4; 2]; 4] = core::array::from_fn(|l| {
            [
                q1[l][0].add(q1[l][0]).sub(q0[l][0]),
                q1[l][1].add(q1[l][1]).sub(q0[l][1]),
            ]
        });
        for t in 0..3 {
            if t == 1 && skip1 {
                continue;
            }
            let qt = match t {
                0 => &q0,
                1 => &q1,
                _ => &q2,
            };
            let s0 = qt[0][0].mul_lazy(qt[0][1]);
            let s1 = qt[1][0].mul_lazy(qt[1][1]);
            let s2 = qt[2][0].mul_lazy(qt[2][1]);
            let s3 = qt[3][0].mul_lazy(qt[3][1]);
            self.acc_a[t].mac(e[0], s0);
            self.acc_b[t].mac(e[1], s1);
            self.acc_a[t].mac(e[2], s2);
            self.acc_b[t].mac(e[3], s3);
        }
        self.pending += 2;
        if self.pending >= ILP_ACC_CHUNK {
            self.flush();
        }
    }

    #[inline]
    pub(crate) fn add1(&mut self, e: Fq4, p: [Fq4; 4], skip1: bool) {
        self.e_sum = self.e_sum.add(e);
        let inv = self.inv_alpha;
        let q0 = [p[0].add(inv), p[1].add(inv)];
        let q1 = [p[2].add(inv), p[3].add(inv)];
        let q2 = [q1[0].add(q1[0]).sub(q0[0]), q1[1].add(q1[1]).sub(q0[1])];
        for t in 0..3 {
            if t == 1 && skip1 {
                continue;
            }
            let qt = match t {
                0 => q0,
                1 => q1,
                _ => q2,
            };
            self.acc_a[t].mac(e, qt[0].mul_lazy(qt[1]));
        }
        self.pending += 1;
        if self.pending >= ILP_ACC_CHUNK {
            self.flush();
        }
    }

    #[inline(never)]
    fn flush(&mut self) {
        if self.pending == 0 {
            return;
        }
        for t in 0..3 {
            let sum = core::mem::take(&mut self.acc_a[t])
                .reduce()
                .add(core::mem::take(&mut self.acc_b[t]).reduce());
            self.flushed[t] = self.flushed[t].add(sum);
        }
        self.pending = 0;
    }

    pub(crate) fn take(&mut self, skip1: bool) -> [Fq4; 3] {
        self.flush();
        let e_tot = core::mem::replace(&mut self.e_sum, Fq4::ZERO);
        let corr = self.inv_alpha * e_tot;
        let raw = core::mem::replace(&mut self.flushed, [Fq4::ZERO; 3]);
        core::array::from_fn(|t| {
            if t == 1 && skip1 {
                Fq4::ZERO
            } else {
                self.alpha * raw[t] - corr
            }
        })
    }
}

/// Evaluate unit-numerator pair-packed `[q_L0, q_R0, q_L1, q_R1]` entries with [`GkrSummandUnitIlp4`].
pub(crate) fn eval_unit_pairs_ilp4(
    pairs_buf: &[[Fq4; 4]],
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    debug_assert!(pairs_cnt <= pairs_buf.len() && !alpha.is_zero());
    let mut kern = GkrSummandUnitIlp4::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut u = 0usize;
    while u + 4 <= pairs_cnt {
        let e4 = [eq_lo[u], eq_lo[u + 1], eq_lo[u + 2], eq_lo[u + 3]];
        ei = ei.add(e4[0]).add(e4[1]).add(e4[2]).add(e4[3]);
        let p4 = [pairs_buf[u], pairs_buf[u + 1], pairs_buf[u + 2], pairs_buf[u + 3]];
        kern.add4(&e4, &p4, skip1);
        u += 4;
    }
    while u < pairs_cnt {
        let e = eq_lo[u];
        ei = ei.add(e);
        kern.add1(e, pairs_buf[u], skip1);
        u += 1;
    }
    (kern.take(skip1), ei)
}

/// Fused bind + unit-numerator summand evaluation on pair-packed `[q_L0, q_R0, q_L1, q_R1]` arrays.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gkr_bind_and_eval_unit_pairs_ilp4(
    src: &[[Fq4; 4]],
    r: Fq4,
    dst_block: &mut [[Fq4; 4]],
    u_base: usize,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    debug_assert!(dst_block.len() >= pairs_cnt && 2 * (u_base + pairs_cnt) <= src.len());
    debug_assert!(!alpha.is_zero());
    let rp = Fq4PreMul::new(r);
    let mut kern = GkrSummandUnitIlp4::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut off = 0usize;
    let fold_pair = |idx: usize| -> [Fq4; 4] {
        let s0 = src[2 * idx];
        let s1 = src[2 * idx + 1];
        let d = [s0[2].sub(s0[0]), s0[3].sub(s0[1]), s1[2].sub(s1[0]), s1[3].sub(s1[1])];
        [
            s0[0].add(rp.mul(d[0])),
            s0[1].add(rp.mul(d[1])),
            s1[0].add(rp.mul(d[2])),
            s1[1].add(rp.mul(d[3])),
        ]
    };
    while off + 4 <= pairs_cnt {
        let p4 = core::array::from_fn(|l| {
            let v = fold_pair(u_base + off + l);
            dst_block[off + l] = v;
            v
        });
        let e4 = [eq_lo[off], eq_lo[off + 1], eq_lo[off + 2], eq_lo[off + 3]];
        ei = ei.add(e4[0]).add(e4[1]).add(e4[2]).add(e4[3]);
        kern.add4(&e4, &p4, skip1);
        off += 4;
    }
    while off < pairs_cnt {
        let v = fold_pair(u_base + off);
        dst_block[off] = v;
        let e = eq_lo[off];
        ei = ei.add(e);
        kern.add1(e, v, skip1);
        off += 1;
    }
    (kern.take(skip1), ei)
}

/// Bind pair-packed unit-numerator entries with pre-scaled `r`.
pub(crate) fn gkr_fold_unit_pairs_ilp4(src: &[[Fq4; 4]], r: Fq4, out: &mut [[Fq4; 4]]) {
    let pairs = out.len().min(src.len() / 2);
    let rp = Fq4PreMul::new(r);
    for (u, dst) in out[..pairs].iter_mut().enumerate() {
        let s0 = src[2 * u];
        let s1 = src[2 * u + 1];
        *dst = [
            s0[0].add(rp.mul(s0[2].sub(s0[0]))),
            s0[1].add(rp.mul(s0[3].sub(s0[1]))),
            s1[0].add(rp.mul(s1[2].sub(s1[0]))),
            s1[1].add(rp.mul(s1[3].sub(s1[1]))),
        ];
    }
}
