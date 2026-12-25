//! Exact multilinear sums over structured index maps by finite-state transducers.
//!
//! Each function returns a sum `sum_x eq(point, x) f(x)` over a Boolean hypercube whose weight
//! `f(x)` is computed by a small deterministic automaton reading the bits of `x` (an addition
//! carry, a long-division remainder, comparison flags against public bounds). Writing
//! `f(x) = u (prod_t M_t^{(x_t)}) v` with one transition matrix per bit value, the product of the
//! lines `(1 - r_t) M_t^{(0)} + r_t M_t^{(1)}` is multilinear in `r` and agrees with `f` on the
//! hypercube, so it is the multilinear extension; it costs a few `F_{q^4}` products per state and
//! bit instead of one per hypercube vertex.
//!
//! Points are little-endian: coordinate `t` of a point is the variable of bit `t` of the index,
//! matching [`crate::sumcheck_ext::eq_table_ext`].

use crate::fext::Fq4;

/// `[1 - r, r]`: the two values of `eq(r, b)` for `b in {0, 1}`.
#[inline]
pub fn eq_bit(r: Fq4) -> [Fq4; 2] {
    [Fq4::ONE.sub(r), r]
}

/// `sum_{x < len, x < 2^ell} eq(point, x)` for `ell = point.len()`.
pub fn prefix_sum(point: &[Fq4], len: usize) -> Fq4 {
    if point.len() < usize::BITS as usize && len >= (1usize << point.len()) {
        // The whole hypercube: `eq(point, .)` sums to one.
        return Fq4::ONE;
    }
    prefix_sum_bits(point, len)
}

/// MSB-first comparison `x < len`: the sum over the most significant bit `i` where `x` has `0` and
/// `len` has `1`, with `x` equal to `len` above `i` and free below.
fn prefix_sum_bits(point: &[Fq4], len: usize) -> Fq4 {
    let mut acc = Fq4::ZERO;
    let mut above = Fq4::ONE;
    for i in (0..point.len()).rev() {
        let z = point[i];
        if i < usize::BITS as usize && (len >> i) & 1 == 1 {
            acc = acc.add(above.mul(Fq4::ONE.sub(z)));
            above = above.mul(z);
        } else {
            above = above.mul(Fq4::ONE.sub(z));
        }
    }
    acc
}

/// `sum_{a <= x < b} eq(point, x)` over `x < 2^point.len()`.
pub fn interval_sum(point: &[Fq4], a: usize, b: usize) -> Fq4 {
    if a >= b {
        return Fq4::ZERO;
    }
    prefix_sum(point, b).sub(prefix_sum(point, a))
}

/// Shifted interval sum `sum_{a <= x < b} eq(rho, x) eq(sigma, x + delta)` over `x < 2^rho.len()`
/// with `0 <= x + delta < 2^sigma.len()`.
///
/// The automaton reads `x` from the least significant bit with the ripple carry of `x + delta`
/// (two's complement on `L = max(|rho|, |sigma|) + 1` bits) and the flags `x mod 2^t >= a mod 2^t`
/// and `x mod 2^t < b mod 2^t` (8 states, about `20 L` products).
pub fn shifted_interval_sum(rho: &[Fq4], sigma: &[Fq4], a: usize, b: usize, delta: i64) -> Fq4 {
    let (lr, ls) = (rho.len(), sigma.len());
    let l = lr.max(ls) + 1;
    assert!(l < 63, "index too wide");
    let (a, b) = (a.min(1 << lr), b.min(1 << lr));
    if a >= b || delta >= (1i64 << ls) || delta <= -(1i64 << lr) {
        return Fq4::ZERO;
    }
    let d = (delta as u64) & ((1u64 << l) - 1);
    // State index: carry | ge << 1 | lt << 2.
    let mut w = [Fq4::ZERO; 8];
    w[0b010] = Fq4::ONE; // carry 0, ge (empty suffix: 0 >= 0), not lt.
    for t in 0..l {
        let ex = if t < lr { eq_bit(rho[t]) } else { [Fq4::ONE, Fq4::ZERO] };
        let ey = if t < ls { eq_bit(sigma[t]) } else { [Fq4::ONE, Fq4::ZERO] };
        let p: [[Fq4; 2]; 2] = std::array::from_fn(|xb| std::array::from_fn(|yb| ex[xb].mul(ey[yb])));
        let (dt, at, bt) = ((d >> t) & 1, ((a >> t) & 1) as u64, ((b >> t) & 1) as u64);
        let mut nw = [Fq4::ZERO; 8];
        for (s, &ws) in w.iter().enumerate() {
            if ws.is_zero() {
                continue;
            }
            let (c, ge, lt) = (s & 1, (s >> 1) & 1, (s >> 2) & 1);
            for xb in 0..2usize {
                let sum = xb as u64 + dt + c as u64;
                let (yb, c2) = ((sum & 1) as usize, (sum >> 1) as usize);
                let f = p[xb][yb];
                if f.is_zero() {
                    continue;
                }
                let xb64 = xb as u64;
                let ge2 = usize::from(xb64 > at || (xb64 == at && ge == 1));
                let lt2 = usize::from(xb64 < bt || (xb64 == bt && lt == 1));
                let s2 = c2 | ge2 << 1 | lt2 << 2;
                nw[s2] = nw[s2].add(ws.mul(f));
            }
        }
        w = nw;
    }
    // Accept `x >= a` and `x < b`; the carry out is forced by the range of `x + delta`.
    w[0b110].add(w[0b111])
}

/// Division weights `V[r] = sum_{q < q_bound} w(q) eq(point, q m + r)` for `r in [0, m)`, over
/// indices `q m + r < 2^point.len()`, where `w(q) = prod_j qw[j][q_j]` (quotient bits at
/// `j >= qw.len()` must be zero).
///
/// With `m = 2^a m_odd`, bits `a..` of the index are divided by `m_odd` from the most
/// significant bit (long-division remainder in `[0, m_odd)` and a tight flag for `q < q_bound`,
/// `2 m_odd` states, about `4 m_odd` products per bit); the low `a` bits pass through to `r`.
pub fn div_rem_weights(point: &[Fq4], m: usize, qw: &[[Fq4; 2]], q_bound: usize) -> Vec<Fq4> {
    let bits: Vec<[Fq4; 2]> = point.iter().map(|&r| eq_bit(r)).collect();
    div_rem_weights_bits(&bits, m, qw, q_bound)
}

/// [`div_rem_weights`] with an arbitrary product weight `prod_t bits[t][x_t]` of the index `x`
/// in place of `eq(point, x)` (for example `eq(rho, x) eq(sigma, x)` with
/// `bits[t] = [(1 - rho_t)(1 - sigma_t), rho_t sigma_t]`).
pub fn div_rem_weights_bits(bits: &[[Fq4; 2]], m: usize, qw: &[[Fq4; 2]], q_bound: usize) -> Vec<Fq4> {
    assert!(m > 0);
    let ell = bits.len();
    let mut out = vec![Fq4::ZERO; m];
    if q_bound == 0 {
        return out;
    }
    let a = m.trailing_zeros() as usize;
    let mo = m >> a;
    let a_eff = a.min(ell);
    let nq = ell - a_eff;
    // `tight[rem]`: quotient prefix equal to the prefix of `q_bound`; `less[rem]`: already below.
    let mut tight = vec![Fq4::ZERO; mo];
    let mut less = vec![Fq4::ZERO; mo];
    let bound_above = nq >= usize::BITS as usize - 1 || (q_bound >> nq) != 0;
    // Quotient bits `nq..` are zero for indices below `2^ell`.
    let w0 = qw.iter().skip(nq).fold(Fq4::ONE, |acc, w| acc.mul(w[0]));
    if bound_above {
        less[0] = w0;
    } else {
        tight[0] = w0;
    }
    let one_zero = [Fq4::ONE, Fq4::ZERO];
    let mut nt = vec![Fq4::ZERO; mo];
    let mut nl = vec![Fq4::ZERO; mo];
    for t in (a_eff..ell).rev() {
        let j = t - a_eff;
        let ey = bits[t];
        let wq = qw.get(j).copied().unwrap_or(one_zero);
        let c = [[ey[0].mul(wq[0]), ey[0].mul(wq[1])], [ey[1].mul(wq[0]), ey[1].mul(wq[1])]];
        let qj = (q_bound >> j) & 1;
        nt.fill(Fq4::ZERO);
        nl.fill(Fq4::ZERO);
        for rem in 0..mo {
            let (wt, wl) = (tight[rem], less[rem]);
            let (zt, zl) = (wt.is_zero(), wl.is_zero());
            if zt && zl {
                continue;
            }
            for (yb, cy) in c.iter().enumerate() {
                let v = 2 * rem + yb;
                let qb = usize::from(v >= mo);
                let r2 = v - qb * mo;
                let f = cy[qb];
                if !zl {
                    nl[r2] = nl[r2].add(wl.mul(f));
                }
                if !zt {
                    if qb < qj {
                        nl[r2] = nl[r2].add(wt.mul(f));
                    } else if qb == qj {
                        nt[r2] = nt[r2].add(wt.mul(f));
                    }
                }
            }
        }
        std::mem::swap(&mut tight, &mut nt);
        std::mem::swap(&mut less, &mut nl);
    }
    // Product weights of the low `a` index bits, little-endian.
    let mut lo = vec![Fq4::ONE];
    for &bw in bits[..a_eff].iter().rev() {
        lo = lo.iter().flat_map(|&t| [t.mul(bw[0]), t.mul(bw[1])]).collect();
    }
    for (rem, &wl) in less.iter().enumerate() {
        if wl.is_zero() {
            continue;
        }
        for (k, &e) in lo.iter().enumerate() {
            out[(rem << a) | k] = wl.mul(e);
        }
    }
    out
}

/// Bit weights `[(1 - rho_t)(1 - sigma_t), rho_t sigma_t]` of `eq(rho, x) eq(sigma, x)` over
/// `x < 2^min(|rho|, |sigma|)` (a bit beyond the shorter point must be zero).
pub fn eq_pair_bits(rho: &[Fq4], sigma: &[Fq4]) -> Vec<[Fq4; 2]> {
    let n = rho.len().max(sigma.len());
    (0..n)
        .map(|t| {
            let a = rho.get(t).map_or([Fq4::ONE, Fq4::ZERO], |&r| eq_bit(r));
            let b = sigma.get(t).map_or([Fq4::ONE, Fq4::ZERO], |&r| eq_bit(r));
            [a[0].mul(b[0]), a[1].mul(b[1])]
        })
        .collect()
}

/// Class sums `(sum_{blk < num_blocks, blk mod 6 < 4} w(blk), sum_{blk mod 6 >= 4} w(blk))` of a
/// product weight `w(blk) = prod_t bits[t][blk_t]` (luma and chroma blocks of 4:2:0 MCUs).
pub fn luma_chroma_sums(bits: &[[Fq4; 2]], num_blocks: usize) -> (Fq4, Fq4) {
    let ones = vec![[Fq4::ONE, Fq4::ONE]; bits.len()];
    let v = div_rem_weights_bits(bits, 6, &ones, num_blocks / 6);
    let mut tail = Fq4::ZERO;
    let (mut luma, mut chroma) = (v[0].add(v[1]).add(v[2]).add(v[3]), v[4].add(v[5]));
    // A partial last MCU (not produced by MCU-aligned geometries) is summed directly.
    for blk in num_blocks / 6 * 6..num_blocks {
        let mut w = Fq4::ONE;
        for (t, bw) in bits.iter().enumerate() {
            w = w.mul(bw[(blk >> t) & 1]);
        }
        if blk >> bits.len().min(63) != 0 {
            w = Fq4::ZERO;
        }
        if blk % 6 < 4 {
            luma = luma.add(w);
        } else {
            tail = tail.add(w);
        }
    }
    chroma = chroma.add(tail);
    (luma, chroma)
}

/// Quotient weights `[eq(r_j, 0), eq(r_j, 1)]` of `eq(point, q)` for [`div_rem_weights`].
pub fn eq_quotient_weights(point: &[Fq4]) -> Vec<[Fq4; 2]> {
    point.iter().map(|&r| eq_bit(r)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sumcheck_ext::eq_table_ext;

    fn rand_point(seed: &mut u64, n: usize) -> Vec<Fq4> {
        (0..n)
            .map(|_| {
                let mut c = [0u64; 4];
                for x in &mut c {
                    *seed ^= *seed << 13;
                    *seed ^= *seed >> 7;
                    *seed ^= *seed << 17;
                    *x = *seed;
                }
                Fq4::from_base_coeffs(
                    crate::field::F::from_u64(c[0]),
                    crate::field::F::from_u64(c[1]),
                    crate::field::F::from_u64(c[2]),
                    crate::field::F::from_u64(c[3]),
                )
            })
            .collect()
    }

    fn naive_interval(p: &[Fq4], a: usize, b: usize) -> Fq4 {
        let e = eq_table_ext(p);
        (a..b.min(e.len())).fold(Fq4::ZERO, |acc, x| acc.add(e[x]))
    }

    #[test]
    fn prefix_and_interval_sums_match_tables() {
        let mut s = 0x1234_5678_9abc_def1;
        for ell in 0..8 {
            let p = rand_point(&mut s, ell);
            for a in 0..(1 << ell) + 2 {
                for b in a..(1 << ell) + 3 {
                    assert_eq!(interval_sum(&p, a, b), naive_interval(&p, a, b), "ell {ell} [{a}, {b})");
                }
            }
        }
    }

    #[test]
    fn shifted_interval_sums_match_tables() {
        let mut s = 0x0bad_cafe_dead_beef;
        for (lr, ls) in [(3usize, 3usize), (4, 2), (2, 5), (5, 5), (0, 3), (3, 0)] {
            let rho = rand_point(&mut s, lr);
            let sigma = rand_point(&mut s, ls);
            let (er, es) = (eq_table_ext(&rho), eq_table_ext(&sigma));
            for a in 0..=(1usize << lr) {
                for b in a..=(1usize << lr) + 1 {
                    for delta in -(1i64 << lr) - 1..=(1i64 << ls) + 1 {
                        let mut want = Fq4::ZERO;
                        for x in a..b.min(1 << lr) {
                            let y = x as i64 + delta;
                            if y >= 0 && (y as usize) < (1 << ls) {
                                want = want.add(er[x].mul(es[y as usize]));
                            }
                        }
                        assert_eq!(shifted_interval_sum(&rho, &sigma, a, b, delta), want, "{lr} {ls} [{a},{b}) {delta}");
                    }
                }
            }
        }
    }

    #[test]
    fn pair_class_sums_match_tables() {
        let mut s = 0x7777_1234_0000_9999;
        for (lr, ls) in [(4usize, 4usize), (5, 3), (3, 6), (7, 7)] {
            let rho = rand_point(&mut s, lr);
            let sigma = rand_point(&mut s, ls);
            let (er, es) = (eq_table_ext(&rho), eq_table_ext(&sigma));
            let bits = eq_pair_bits(&rho, &sigma);
            for n in [0usize, 1, 5, 6, 7, 12, 17, 18, 60, 128] {
                let (mut l, mut c) = (Fq4::ZERO, Fq4::ZERO);
                for blk in 0..n.min(er.len()).min(es.len()) {
                    let p = er[blk].mul(es[blk]);
                    if blk % 6 < 4 {
                        l = l.add(p);
                    } else {
                        c = c.add(p);
                    }
                }
                assert_eq!(luma_chroma_sums(&bits, n), (l, c), "{lr} {ls} {n}");
            }
        }
    }

    #[test]
    fn division_weights_match_tables() {
        let mut s = 0x5eed_0000_1111_2222;
        for ell in [0usize, 1, 3, 5, 7, 8] {
            let y = rand_point(&mut s, ell);
            let qp = rand_point(&mut s, 6);
            let ey = eq_table_ext(&y);
            for m in [1usize, 2, 3, 5, 6, 12, 24, 40, 300] {
                for q_bound in [0usize, 1, 2, 3, 7, 50, 1000] {
                    for with_eq in [false, true] {
                        let nq = ell.saturating_sub(m.trailing_zeros() as usize);
                        let qw: Vec<[Fq4; 2]> = if with_eq {
                            eq_quotient_weights(&qp)
                        } else {
                            vec![[Fq4::ONE, Fq4::ONE]; nq]
                        };
                        let got = div_rem_weights(&y, m, &qw, q_bound);
                        let mut want = vec![Fq4::ZERO; m];
                        for (x, &e) in ey.iter().enumerate() {
                            let (q, r) = (x / m, x % m);
                            if q >= q_bound {
                                continue;
                            }
                            let wq = if with_eq {
                                if q >= 1 << qp.len() {
                                    continue;
                                }
                                eq_table_ext(&qp)[q]
                            } else {
                                Fq4::ONE
                            };
                            want[r] = want[r].add(e.mul(wq));
                        }
                        assert_eq!(got, want, "ell {ell} m {m} Q {q_bound} eq {with_eq}");
                    }
                }
            }
        }
    }
}
