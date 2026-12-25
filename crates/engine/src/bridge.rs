//! Field-to-ring evaluation bridge between multilinear claims over `F_{q^4}` and negacyclic
//! inner products over `R_q = Z_q[X] / (X^64 + 1)`.
//!
//! For ring dimension `D = 64 = 2^6`, power-of-two chunk width `m = 2^{ell_m}`, and chunk count
//! `r <= 2^{ell_r}`, every flat pixel index `idx in [0, D*m*r)` decomposes uniquely in
//! little-endian bits as `idx = k + D*j + (D*m)*i` (`k in [0, D)`, `j in [0, m)`, `i in [0, r)`).
//! Partitioning `rho = (rho_coeff, rho_in, rho_out)` factors `eq(rho, idx)` as
//! `bout[i] * e_in[j] * e_coeff[k]`. Applying the negacyclic conjugation map `sigma_{-1}` to
//! `e_coeff` turns the coefficient dot product into the constant term (`coeff 0`) of a ring
//! product, splitting `bin` into four base-ring vectors `[bin0, bin1, bin2, bin3]` while keeping
//! `f` in `R_q`.

use crate::fext::Fq4;
use crate::field::F;
use crate::ring::{Rq, D};
use crate::sumcheck_ext::eq_table_ext;
use core::fmt;

/// Pack a flat byte vector `v` into `m * r` little-endian polynomials of degree `< DIM`,
/// zero-padding any trailing slots beyond `v.len()`.
pub fn pack_pixels_dim<const DIM: usize>(v: &[u8], m: usize, r: usize) -> Vec<[u8; DIM]> {
    let total_polys = m * r;
    assert!(
        v.len() <= total_polys * DIM,
        "pixel length {} exceeds capacity {} * {} * {}",
        v.len(),
        r,
        m,
        DIM
    );
    let mut out = vec![[0u8; DIM]; total_polys];
    for (idx, &byte) in v.iter().enumerate() {
        out[idx / DIM][idx % DIM] = byte;
    }
    out
}

/// Pack a flat byte vector `v` into `m * r` ring elements of degree `< D = 64`.
#[inline]
pub fn pack_pixels(v: &[u8], m: usize, r: usize) -> Vec<[u8; D]> {
    pack_pixels_dim::<D>(v, m, r)
}

/// Quadruple of base-ring elements representing
/// `c[0] + c[1] * u + c[2] * v + c[3] * u * v` in `R_{F_{q^4}} = R_q[u, v] / (u^2 - 3, v^2 - u)`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Rq4 {
    pub c: [Rq; 4],
}

impl fmt::Debug for Rq4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rq4")
            .field("c0", &self.c[0].0)
            .field("c1", &self.c[1].0)
            .field("c2", &self.c[2].0)
            .field("c3", &self.c[3].0)
            .finish()
    }
}

impl Rq4 {
    /// Additive identity in `R_{F_{q^4}}`.
    #[inline]
    pub fn zero() -> Self {
        Self { c: [Rq::zero(); 4] }
    }

    /// Constant term `c[0][0] + c[1][0]*u + c[2][0]*v + c[3][0]*u*v` in `F_{q^4}`.
    #[inline]
    pub fn ct(&self) -> Fq4 {
        Fq4::from_base_coeffs(
            self.c[0].0[0],
            self.c[1].0[0],
            self.c[2].0[0],
            self.c[3].0[0],
        )
    }

    /// Returns `true` iff every coefficient in all four base-ring components lies in `[0, P)`.
    #[inline]
    pub fn is_canonical(&self) -> bool {
        self.c.iter().all(|r| r.0.iter().all(|c| c.is_canonical()))
    }

    /// Component-wise addition in `R_{F_{q^4}}`.
    #[inline]
    pub fn add(&self, o: &Rq4) -> Rq4 {
        Rq4 {
            c: [
                self.c[0].add(&o.c[0]),
                self.c[1].add(&o.c[1]),
                self.c[2].add(&o.c[2]),
                self.c[3].add(&o.c[3]),
            ],
        }
    }

    /// Component-wise subtraction in `R_{F_{q^4}}`.
    #[inline]
    pub fn sub(&self, o: &Rq4) -> Rq4 {
        Rq4 {
            c: [
                self.c[0].sub(&o.c[0]),
                self.c[1].sub(&o.c[1]),
                self.c[2].sub(&o.c[2]),
                self.c[3].sub(&o.c[3]),
            ],
        }
    }

    /// Multiply `Rq4` by a scalar `s in F_{q^4}` coefficient-wise (Karatsuba: `9 * D` base muls).
    #[inline]
    pub fn scale_fq4(&self, s: Fq4) -> Rq4 {
        let mut out = [[F::ZERO; D]; 4];
        for k in 0..D {
            let wk = Fq4::from_base_coeffs(
                self.c[0].0[k],
                self.c[1].0[k],
                self.c[2].0[k],
                self.c[3].0[k],
            );
            let prod = wk.mul(s).to_base_coeffs();
            out[0][k] = prod[0];
            out[1][k] = prod[1];
            out[2][k] = prod[2];
            out[3][k] = prod[3];
        }
        Rq4 { c: [Rq(out[0]), Rq(out[1]), Rq(out[2]), Rq(out[3])] }
    }
}

/// Negacyclic conjugation map `sigma_{-1}` over `F_{q^4}` for ring dimension `DIM`:
/// `g[0] = e[0]` and `g[k] = -e[DIM - k]` for `k = 1..DIM`.
pub fn conjugate_fq4_dim<const DIM: usize>(e_coeff: &[Fq4; DIM]) -> [Fq4; DIM] {
    let mut g = [Fq4::ZERO; DIM];
    if DIM == 0 {
        return g;
    }
    g[0] = e_coeff[0];
    for k in 1..DIM {
        g[k] = e_coeff[DIM - k].neg();
    }
    g
}

/// Negacyclic conjugation map `sigma_{-1}` over `F_{q^4}` for the standard ring dimension `D = 64`.
#[inline]
pub fn conjugate_fq4(e_coeff: &[Fq4; D]) -> [Fq4; D] {
    conjugate_fq4_dim::<D>(e_coeff)
}

/// Generic-dimension builder returning `(bout, [bin0, bin1, bin2, bin3])` from an `F_{q^4}`
/// evaluation point `rho` of length `log2(DIM) + log2(m) + ell_r` (`r <= 2^ell_r`).
///
/// The four base-ring vectors correspond to the four `F_q` coordinates `(1, u, v, u*v)` of
/// `e_in[j] * sigma_{-1}(e_coeff)`.
pub fn build_ring_eval_vectors_fq4_dim<const DIM: usize>(
    rho: &[Fq4],
    m: usize,
    r: usize,
) -> (Vec<Fq4>, [Vec<[F; DIM]>; 4]) {
    assert!(DIM.is_power_of_two(), "ring dimension DIM must be a power of two");
    assert!(m.is_power_of_two(), "chunk width m must be a power of two");
    let ell_d = DIM.trailing_zeros() as usize;
    let ell_m = m.trailing_zeros() as usize;
    let coeff_in_vars = ell_d + ell_m;
    assert!(
        rho.len() >= coeff_in_vars,
        "rho length {} must be at least log2(DIM) + log2(m) = {}",
        rho.len(),
        coeff_in_vars
    );
    let ell_r = rho.len() - coeff_in_vars;
    let max_chunks = 1usize
        .checked_shl(ell_r as u32)
        .expect("chunk variable count exceeds usize bit width");
    assert!(
        r <= max_chunks,
        "chunk count r = {} exceeds 2^{} = {}",
        r,
        ell_r,
        max_chunks
    );

    let rho_coeff = &rho[0..ell_d];
    let rho_in = &rho[ell_d..coeff_in_vars];
    let rho_out = &rho[coeff_in_vars..];

    let e_coeff_vec = eq_table_ext(rho_coeff);
    let mut e_coeff = [Fq4::ZERO; DIM];
    e_coeff.copy_from_slice(&e_coeff_vec);
    let g = conjugate_fq4_dim::<DIM>(&e_coeff);

    let e_in = eq_table_ext(rho_in);
    let mut bin0 = Vec::with_capacity(m);
    let mut bin1 = Vec::with_capacity(m);
    let mut bin2 = Vec::with_capacity(m);
    let mut bin3 = Vec::with_capacity(m);
    for &ej in &e_in {
        let mut p = [[F::ZERO; DIM]; 4];
        for k in 0..DIM {
            let coeffs = ej.mul(g[k]).to_base_coeffs();
            p[0][k] = coeffs[0];
            p[1][k] = coeffs[1];
            p[2][k] = coeffs[2];
            p[3][k] = coeffs[3];
        }
        bin0.push(p[0]);
        bin1.push(p[1]);
        bin2.push(p[2]);
        bin3.push(p[3]);
    }

    let bout = eq_table_ext(rho_out)[0..r].to_vec();
    (bout, [bin0, bin1, bin2, bin3])
}

/// Build `(bout, [bin0, bin1, bin2, bin3])` from an `F_{q^4}` evaluation point `rho` of length
/// `6 + log2(m) + ell_r` (with `r <= 2^ell_r`).
pub fn build_ring_eval_vectors_fq4(
    rho: &[Fq4],
    m: usize,
    r: usize,
) -> (Vec<Fq4>, [Vec<Rq>; 4]) {
    let (bout, [b0, b1, b2, b3]) = build_ring_eval_vectors_fq4_dim::<D>(rho, m, r);
    (
        bout,
        [
            b0.into_iter().map(Rq).collect(),
            b1.into_iter().map(Rq).collect(),
            b2.into_iter().map(Rq).collect(),
            b3.into_iter().map(Rq).collect(),
        ],
    )
}

/// Evaluate `y = sum_i bout[i] * (<f_i, bin0> + u*<f_i, bin1> + v*<f_i, bin2> + uv*<f_i, bin3>)`
/// over `R_{F_{q^4}}` using `Rq::mac_small` for `D = 64`.
pub fn eval_ring_ext_fq4(
    f: &[[u8; D]],
    m: usize,
    r: usize,
    bout: &[Fq4],
    bins: &[Vec<Rq>; 4],
) -> Rq4 {
    assert_eq!(f.len(), m * r);
    assert_eq!(bout.len(), r);
    for b in bins {
        assert_eq!(b.len(), m);
    }

    let mut y = Rq4::zero();
    let mut block = [0u64; D];
    for i in 0..r {
        let f_i = &f[i * m..(i + 1) * m];
        let mut w = [[F::ZERO; D]; 4];
        for j in 0..m {
            for k in 0..D {
                block[k] = f_i[j][k] as u64;
            }
            for c in 0..4 {
                bins[c][j].mac_small(&block, &mut w[c]);
            }
        }
        let w_i = Rq4 { c: [Rq(w[0]), Rq(w[1]), Rq(w[2]), Rq(w[3])] };
        y = y.add(&w_i.scale_fq4(bout[i]));
    }
    y
}

/// Constant-term verification linking a quartic ring evaluation `y_ring in R_{F_{q^4}}` to a
/// field evaluation claim `y_field in F_{q^4}`: checks canonicality and `y_ring.ct() == y_field`.
#[inline]
pub fn check_constant_term_fq4(y_ring: &Rq4, y_field: Fq4) -> bool {
    y_ring.is_canonical() && y_field.is_canonical() && y_ring.ct() == y_field
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::P;
    use crate::xof::Shake256;

    /// Independent brute-force multilinear evaluation over `F_{q^4}` without `eq_table_ext`.
    fn brute_force_mle_u8_fq4(v: &[u8], rho: &[Fq4]) -> Fq4 {
        let ell = rho.len();
        assert!(v.len() <= (1usize << ell));
        let mut acc = Fq4::ZERO;
        for (idx, &val) in v.iter().enumerate() {
            if val == 0 {
                continue;
            }
            let mut basis = Fq4::ONE;
            for b in 0..ell {
                let bit = (idx >> b) & 1;
                let factor = if bit == 1 { rho[b] } else { Fq4::ONE.sub(rho[b]) };
                basis = basis.mul(factor);
            }
            acc = acc.add(basis.mul_f(F(val as u64)));
        }
        acc
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn rejects_non_power_of_two_m() {
        let rho = vec![Fq4::ONE; 10];
        let _ = build_ring_eval_vectors_fq4(&rho, 3, 2);
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn rejects_zero_m() {
        let rho = vec![Fq4::ONE; 10];
        let _ = build_ring_eval_vectors_fq4(&rho, 0, 1);
    }

    #[test]
    #[should_panic(expected = "rho length")]
    fn rejects_short_rho() {
        let rho = vec![Fq4::ONE; 7]; // needs at least 6 + log2(4) = 8
        let _ = build_ring_eval_vectors_fq4(&rho, 4, 1);
    }

    #[test]
    #[should_panic(expected = "exceeds")]
    fn rejects_r_exceeding_outer_capacity() {
        let rho = vec![Fq4::ONE; 9]; // 6 + log2(4) = 8 => ell_r = 1 => max r = 2
        let _ = build_ring_eval_vectors_fq4(&rho, 4, 3);
    }

    #[test]
    fn rq4_bridge_identities_and_mle() {
        let mut xof = Shake256::new();
        xof.absorb(b"bridge-fq4-identities");

        for _ in 0..32 {
            let mut a_bytes = [0u8; D];
            xof.squeeze(&mut a_bytes);
            let mut e_coeff = [Fq4::ZERO; D];
            for ek in &mut e_coeff {
                *ek = Fq4::sample_uniform(&mut xof);
            }
            let g = conjugate_fq4(&e_coeff);
            let mut gs = [[F::ZERO; D]; 4];
            for k in 0..D {
                let c = g[k].to_base_coeffs();
                for idx in 0..4 {
                    gs[idx][k] = c[idx];
                }
            }
            let mut a_u64 = [0u64; D];
            for k in 0..D {
                a_u64[k] = a_bytes[k] as u64;
            }
            let mut prods = [[F::ZERO; D]; 4];
            for idx in 0..4 {
                Rq(gs[idx]).mac_small(&a_u64, &mut prods[idx]);
            }
            let y = Rq4 { c: [Rq(prods[0]), Rq(prods[1]), Rq(prods[2]), Rq(prods[3])] };

            let mut dot = Fq4::ZERO;
            for k in 0..D {
                dot = dot.add(e_coeff[k].mul_f(F(a_bytes[k] as u64)));
            }
            assert!(check_constant_term_fq4(&y, dot));

            let s = Fq4::sample_uniform(&mut xof);
            let scaled = y.scale_fq4(s);
            for k in 0..D {
                let expected = Fq4::from_base_coeffs(
                    y.c[0].0[k],
                    y.c[1].0[k],
                    y.c[2].0[k],
                    y.c[3].0[k],
                )
                .mul(s);
                let got = Fq4::from_base_coeffs(
                    scaled.c[0].0[k],
                    scaled.c[1].0[k],
                    scaled.c[2].0[k],
                    scaled.c[3].0[k],
                );
                assert_eq!(got, expected);
            }
        }

        let configs: &[(usize, usize, usize, usize)] = &[
            (1, 1, 0, 64),
            (2, 2, 1, 256),
            (2, 3, 2, 384),
            (4, 3, 2, 700),
            (4, 5, 3, 1280),
            (2, 3, 3, 350),
        ];
        for &(m, r, ell_r, active_pixels) in configs {
            let ell = 6 + (m.trailing_zeros() as usize) + ell_r;
            for trial in 0..3 {
                let mut v = vec![0u8; active_pixels];
                xof.squeeze(&mut v);
                let rho: Vec<Fq4> = (0..ell).map(|_| Fq4::sample_uniform(&mut xof)).collect();

                let y_mle = brute_force_mle_u8_fq4(&v, &rho);
                let f = pack_pixels(&v, m, r);
                let (bout, bins) = build_ring_eval_vectors_fq4(&rho, m, r);
                let y_ring = eval_ring_ext_fq4(&f, m, r, &bout, &bins);

                assert!(
                    check_constant_term_fq4(&y_ring, y_mle),
                    "m={m} r={r} ell_r={ell_r} trial={trial}: ct={:?} != mle={:?}",
                    y_ring.ct(),
                    y_mle
                );
                let mle_c = y_mle.to_base_coeffs();
                for comp in 0..4 {
                    assert_eq!(y_ring.c[comp].0[0], mle_c[comp], "component {comp} mismatch");
                }
                for delta in [Fq4::ONE, Fq4::U, Fq4::V, Fq4::UV] {
                    assert!(!check_constant_term_fq4(&y_ring, y_mle.add(delta)));
                }
            }
        }

        let mut bad_ring = Rq4::zero();
        bad_ring.c[3].0[0] = F(P);
        assert!(!check_constant_term_fq4(&bad_ring, Fq4::ZERO));
        assert!(!check_constant_term_fq4(
            &Rq4::zero(),
            Fq4::from_base_coeffs(F::ZERO, F::ZERO, F::ZERO, F(P)),
        ));
    }
}
