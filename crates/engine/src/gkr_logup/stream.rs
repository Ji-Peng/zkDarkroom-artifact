//! Streaming, multithreaded prover for the GKR trees.
//!
//! The image tree is never stored in full. Its leaves `1 / (gamma - x_y - u w_y)` are generated
//! from the packed keys `x_y | (w_y << PACKED_VALUE_SHIFT)`; levels from `j0 = vars - cap_log` up are stored (at most `2 * 2^cap_log`
//! fractions), and every node below `j0` is recomputed from its leaves when needed. A layer whose
//! sum-check arrays would exceed `2^cap_log` entries runs its first rounds by streaming over the
//! children (one pass per round, folding the bound variables with an `eq` table of the
//! challenges) and materializes the arrays once they fit. Working memory is therefore
//! `O(2^cap_log)` field elements plus the keys, independent of the image size.
//!
//! The prover produces exactly the transcript of the reference in-memory prover.

use super::*;
use crate::fext::Fq2;
use crate::field::F;
use crate::pool::par_map_range;

#[path = "ilp.rs"]
pub(super) mod ilp;

#[cfg(target_arch = "x86_64")]
#[path = "avx2.rs"]
pub(super) mod avx2;

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[path = "ifma.rs"]
pub(super) mod ifma;

#[cfg(target_arch = "aarch64")]
#[path = "neon.rs"]
pub(super) mod neon;

/// Kernel backend choice for each GKR hot loop on AArch64.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A64GkrMode {
    /// Sequential scalar reference path.
    Scalar,
    /// Interleaved scalar path with 16-product lazy `Fq4ProdAcc` accumulators.
    Ilp,
    /// Two-lane 32-bit-limb NEON path.
    Neon,
}

#[cfg(all(target_arch = "aarch64", test))]
static TEST_A64_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(all(target_arch = "aarch64", test))]
pub(super) fn with_test_a64_mode<R>(mode: A64GkrMode, f: impl FnOnce() -> R) -> R {
    use std::sync::{atomic::Ordering, Mutex};
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct Reset(u8);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_A64_MODE.store(self.0, Ordering::SeqCst);
        }
    }
    let code = match mode {
        A64GkrMode::Scalar => 1,
        A64GkrMode::Ilp => 2,
        A64GkrMode::Neon => 3,
    };
    let prev = TEST_A64_MODE.swap(code, Ordering::SeqCst);
    let _reset = Reset(prev);
    f()
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn test_a64_override() -> Option<A64GkrMode> {
    #[cfg(test)]
    {
        match TEST_A64_MODE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return Some(A64GkrMode::Scalar),
            2 => return Some(A64GkrMode::Ilp),
            3 => return Some(A64GkrMode::Neon),
            _ => {}
        }
    }
    None
}

#[cfg(target_arch = "aarch64")]
fn parse_a64_mode(val: &str) -> Option<A64GkrMode> {
    if val.eq_ignore_ascii_case("scalar") || val == "0" || val.eq_ignore_ascii_case("old") {
        Some(A64GkrMode::Scalar)
    } else if val.eq_ignore_ascii_case("ilp") || val.eq_ignore_ascii_case("ilp4") {
        Some(A64GkrMode::Ilp)
    } else if val.eq_ignore_ascii_case("neon") || val == "1" {
        Some(A64GkrMode::Neon)
    } else {
        None
    }
}

#[cfg(target_arch = "aarch64")]
fn resolve_a64_mode(var: &str) -> A64GkrMode {
    let default_mode = if cfg!(zkd_slow_mul64) || cfg!(zkd_apple_neon_field) {
        A64GkrMode::Neon
    } else {
        A64GkrMode::Scalar
    };
    std::env::var(var)
        .ok()
        .and_then(|v| parse_a64_mode(v.trim()))
        .or_else(|| std::env::var("ZKD_A64_GKR").ok().and_then(|v| parse_a64_mode(v.trim())))
        .unwrap_or(default_mode)
}

#[cfg(target_arch = "aarch64")]
macro_rules! def_a64_selector {
    ($fn_name:ident, $env_name:literal) => {
        #[inline]
        pub(super) fn $fn_name() -> A64GkrMode {
            if let Some(m) = test_a64_override() {
                return m;
            }
            static MODE: std::sync::OnceLock<A64GkrMode> = std::sync::OnceLock::new();
            *MODE.get_or_init(|| resolve_a64_mode($env_name))
        }
    };
}

#[cfg(target_arch = "aarch64")]
def_a64_selector!(a64_leaf_mode, "ZKD_A64_GKR_LEAF");
#[cfg(target_arch = "aarch64")]
def_a64_selector!(a64_poly_mode, "ZKD_A64_GKR_POLY");
#[cfg(target_arch = "aarch64")]
def_a64_selector!(a64_node_mode, "ZKD_A64_GKR_NODE");
#[cfg(target_arch = "aarch64")]
def_a64_selector!(a64_summand_mode, "ZKD_A64_GKR_SUMMAND");
#[cfg(target_arch = "aarch64")]
def_a64_selector!(a64_fold_mode, "ZKD_A64_GKR_FOLD");
#[cfg(target_arch = "aarch64")]
def_a64_selector!(a64_r0_mode, "ZKD_A64_GKR_R0");

#[cfg(target_arch = "aarch64")]
pub(super) fn a64_active_modes() -> [A64GkrMode; 6] {
    [
        a64_leaf_mode(),
        a64_poly_mode(),
        a64_node_mode(),
        a64_summand_mode(),
        a64_fold_mode(),
        a64_r0_mode(),
    ]
}

/// Per-layer timings on stderr when `ZKD_GKR_PROFILE=1`.
fn profile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZKD_GKR_PROFILE").is_ok_and(|v| v == "1"))
}

/// Default memory cap for very large frames (> 96M keys): arrays of at most `2^21` entries.
pub(super) const DEFAULT_CAP_LOG: usize = 21;

/// Minimum key count (`16M`, covering 12 MP and 30 MP frames) above which stored upper levels
/// are released as their layers finish and the full `j0 - 1` level is retained in `sub_half`.
const RELEASE_STORED_MIN_KEYS: usize = 16_000_000;

/// Maximum key count (`96M`, covering 12 MP and 30 MP 3-channel frames) that raises the default
/// cap to `2^22` while keeping Hop 1 RSS within its 1.9 GiB budget.
const CAP22_MAX_KEYS: usize = 96_000_000;

/// Choose the default sum-check/tree cap exponent from `image_len`.
#[inline]
pub(super) fn default_cap_log(image_len: usize) -> usize {
    if image_len > CAP22_MAX_KEYS {
        DEFAULT_CAP_LOG
    } else {
        22
    }
}

/// Mask of the key part of a packed image key.
pub(super) const KEY_MASK: u32 = (1 << PACKED_VALUE_SHIFT) - 1;

/// `(x, w)` of a packed image key.
#[inline(always)]
pub(super) fn kxw(k: u32) -> (u64, u64) {
    (u64::from(k & KEY_MASK), u64::from(k >> PACKED_VALUE_SHIFT))
}

/// The packed key `x + u w` as an element of `F_{q^2}`.
#[inline(always)]
fn key_fq2(k: u32) -> Fq2 {
    let (x, w) = kxw(k);
    Fq2::new(F(x), F(w))
}

/// `u * x`.
#[inline(always)]
pub(super) fn mul_u(x: Fq4) -> Fq4 {
    Fq4::new(x.c0.mul_u(), x.c1.mul_u())
}

/// Leaves of the image tree from packed keys.
#[derive(Clone, Copy)]
pub(super) struct ImageLeaves<'a> {
    pub keys: &'a [u32],
    /// Sorted by position.
    pub overrides: &'a [(usize, Fq4)],
    pub gamma: Fq4,
}

impl ImageLeaves<'_> {
    /// Whether leaves `lo..hi` are all real (below `M`) and free of overrides.
    #[inline]
    fn plain(&self, lo: usize, hi: usize) -> bool {
        hi <= self.keys.len() && {
            let i = self.overrides.partition_point(|&(y, _)| y < lo);
            i == self.overrides.len() || self.overrides[i].0 >= hi
        }
    }

    /// `[sum e_b p_L, sum e_b p_R, sum e_b q_L, sum e_b q_R]` over pairs `b` of the children at
    /// `level` (`0` or `1`) starting at child `first`, for plain blocks of at most `2^7` pairs.
    /// A leaf is `(1, gamma - k)` with `k = x + u w`; a level-1 node over keys `a, b` is
    /// `(2 gamma - (a + b), gamma^2 - gamma (a + b) + a b)` with `a + b = (x_a + x_b) + u (w_a + w_b)`
    /// and `a b = (x_a x_b + 3 w_a w_b) + u (x_a w_b + x_b w_a)`. The integer parts are accumulated
    /// against the base coordinates of `eq` (the `u` parts against those of `u eq`) without
    /// reduction (`u128`, every sum below `2^122`).
    pub(super) fn fast_block(&self, level: usize, first: usize, eqr: &[Fq4]) -> [Fq4; 4] {
        debug_assert!(eqr.len() <= 128 && level <= 1);
        let mut s = Fq4::ZERO;
        let mut t1 = [[0u128; 4]; 2];
        let mut t2 = [[0u128; 4]; 2];
        let k = |y: usize| kxw(self.keys[y]);
        for (b, &e) in eqr.iter().enumerate() {
            s = s + e;
            let ec = e.to_base_coeffs().map(|x| u128::from(x.0));
            let uc = mul_u(e).to_base_coeffs().map(|x| u128::from(x.0));
            for side in 0..2 {
                let c = first + 2 * b + side;
                if level == 0 {
                    let (x, w) = k(c);
                    for i in 0..4 {
                        t1[side][i] += ec[i] * u128::from(x) + uc[i] * u128::from(w);
                    }
                } else {
                    let ((xa, wa), (xb, wb)) = (k(2 * c), k(2 * c + 1));
                    let (s0, s1) = (xa + xb, wa + wb);
                    let (p0, p1) = (xa * xb + 3 * wa * wb, xa * wb + xb * wa);
                    for i in 0..4 {
                        t1[side][i] += ec[i] * u128::from(s0) + uc[i] * u128::from(s1);
                        t2[side][i] += ec[i] * u128::from(p0) + uc[i] * u128::from(p1);
                    }
                }
            }
        }
        let red = |a: [u128; 4]| {
            let r = a.map(|x| F(crate::field::reduce128_pub(x)));
            Fq4::from_base_coeffs(r[0], r[1], r[2], r[3])
        };
        let g = self.gamma;
        let (a0, a1) = (red(t1[0]), red(t1[1]));
        if level == 0 {
            [s, s, g * s - a0, g * s - a1]
        } else {
            let (b0, b1) = (red(t2[0]), red(t2[1]));
            let (g2s, two_gs) = (g * g * s, (g + g) * s);
            [two_gs - a0, two_gs - a1, g2s - g * a0 + b0, g2s - g * a1 + b1]
        }
    }

    /// Leaves `first .. first + out.len()`.
    fn fill_leaves(&self, first: usize, out: &mut [Fraction]) {
        let m = self.keys.len();
        for (i, o) in out.iter_mut().enumerate() {
            let y = first + i;
            *o = if y < m {
                Fraction { numerator: Fq4::ONE, denominator: self.gamma - Fq4::from_fq2(key_fq2(self.keys[y])) }
            } else {
                Fraction::ZERO
            };
        }
        let end = first + out.len();
        let lo = self.overrides.partition_point(|&(y, _)| y < first);
        for &(y, k) in self.overrides[lo..].iter().take_while(|&&(y, _)| y < end) {
            if y < m {
                out[y - first].denominator = self.gamma - k;
            }
        }
    }
}

/// Nodes per worker scratch when a materialization evaluates node values in runs.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const NODE_SCRATCH: usize = 1 << 14;

/// Highest implicit level whose nodes are evaluated through base-field node polynomials.
const POLY_MAX_LEVEL: usize = 4;

/// `pw[j] = gamma^j` and `dpw[j] = j gamma^(j - 1)` for `j <= 2^POLY_MAX_LEVEL`, and their
/// products with `u` (`upw`, `udpw`), the weights of the `u` parts of `F_{q^2}` coefficients.
pub(super) struct GammaPowers {
    pub(super) pw: [Fq4; 17],
    pub(super) dpw: [Fq4; 17],
    pub(super) upw: [Fq4; 17],
    pub(super) udpw: [Fq4; 17],
}

impl GammaPowers {
    pub(super) fn new(gamma: Fq4) -> Self {
        let mut pw = [Fq4::ONE; 17];
        for j in 1..17 {
            pw[j] = pw[j - 1] * gamma;
        }
        let mut dpw = [Fq4::ZERO; 17];
        for j in 1..17 {
            dpw[j] = pw[j - 1].mul_f(F(j as u64));
        }
        Self { pw, dpw, upw: pw.map(mul_u), udpw: dpw.map(mul_u) }
    }
}

/// Weights of [`ImageLeaves::poly_block`] for one `eqr` at one level (`n` leaves per child):
/// `wq[b n + j] = e_b gamma^j`, `wp[b n + j] = e_b j gamma^(j - 1)`, their products with `u`
/// (`wqu`, `wpu`), and the monic parts `sq = gamma^n sum_b e_b`, `sp = n gamma^(n - 1) sum_b e_b`.
pub(super) struct PolyWeights {
    pub(super) n: usize,
    pub(super) wq: Vec<Fq4>,
    pub(super) wp: Vec<Fq4>,
    pub(super) wqu: Vec<Fq4>,
    pub(super) wpu: Vec<Fq4>,
    pub(super) sq: Fq4,
    pub(super) sp: Fq4,
}

impl PolyWeights {
    pub(super) fn new(level: usize, eqr: &[Fq4], gp: &GammaPowers) -> Self {
        let n = 1usize << level;
        let mut wq = Vec::with_capacity(eqr.len() * n);
        let mut wp = Vec::with_capacity(eqr.len() * n);
        let mut sum = Fq4::ZERO;
        for &e in eqr {
            sum = sum + e;
            for j in 0..n {
                wq.push(e * gp.pw[j]);
                wp.push(e * gp.dpw[j]);
            }
        }
        let (wqu, wpu) = (wq.iter().map(|&w| mul_u(w)).collect(), wp.iter().map(|&w| mul_u(w)).collect());
        Self { n, wq, wp, wqu, wpu, sq: gp.pw[n] * sum, sp: gp.dpw[n] * sum }
    }
}

/// Delayed-reduction sum of `F x F_{q^4}` products (per coordinate a 128-bit sum and a carry
/// count; exact for fewer than `2^26` terms).
#[derive(Clone, Copy, Default)]
pub(super) struct BaseMac {
    lo: [u128; 4],
    hi: [u64; 4],
}

impl BaseMac {
    #[inline(always)]
    pub(super) fn mac(&mut self, c: F, w: Fq4) {
        let w = w.to_base_coeffs();
        for k in 0..4 {
            let (s, o) = self.lo[k].overflowing_add(u128::from(c.0) * u128::from(w[k].0));
            self.lo[k] = s;
            self.hi[k] += u64::from(o);
        }
    }

    #[inline(always)]
    pub(super) fn reduce(self) -> Fq4 {
        let r: [F; 4] = std::array::from_fn(|k| reduce_wide(self.lo[k], self.hi[k]));
        Fq4::from_base_coeffs(r[0], r[1], r[2], r[3])
    }
}

/// Canonical residue of `lo + hi * 2^128` for `hi < 2^26`.
#[inline(always)]
fn reduce_wide(lo: u128, hi: u64) -> F {
    /// `2^128 mod P`.
    const TWO128_MOD_P: u128 = 63 * (1u128 << 32) + 992;
    // `hi * 2^128` folds below `2^64`; a wrap leaves a small value plus one more residue.
    let (s, c) = lo.overflowing_add(u128::from(hi) * TWO128_MOD_P);
    F(crate::field::reduce128_pub(if c { s + TWO128_MOD_P } else { s }))
}

/// Coefficients `c[0..n)` of the monic `Q(X) = prod_j (X - k_j)` over `keys` (`n = keys.len()`,
/// a power of two from 2 to 16, keys `k = x + u w` in `F_{q^2}`). A node over these leaves is the
/// fraction `Q'(gamma) / Q(gamma)`.
#[inline]
pub(super) fn node_poly(keys: &[u32], c: &mut [Fq2; 16]) {
    let n = keys.len();
    let to_fq2 = |v: [i128; 2]| Fq2::new(i128_to_f(v[0]), i128_to_f(v[1]));
    if n == 2 {
        let q = child_small(keys);
        c[0] = to_fq2(q[0].map(i128::from));
        c[1] = to_fq2(q[1].map(i128::from));
        return;
    }
    // Products of two key-pair quadratics are exact over the integers (below 2^101).
    for i in (0..n).step_by(4) {
        let r = monic_mul_small(&child_small(&keys[i..i + 2]), &child_small(&keys[i + 2..i + 4]));
        for j in 0..4 {
            c[i + j] = to_fq2(r[j]);
        }
    }
    let mut m = 4;
    while m < n {
        for i in (0..n).step_by(2 * m) {
            let mut r = [Fq2::ZERO; 16];
            monic_mul(&c[i..i + m], &c[i + m..i + 2 * m], &mut r);
            c[i..i + 2 * m].copy_from_slice(&r[..2 * m]);
        }
        m *= 2;
    }
}

/// 128-bit sum with a carry count, reduced once.
#[derive(Clone, Copy, Default)]
struct Wide {
    lo: u128,
    hi: u64,
}

impl Wide {
    #[inline(always)]
    fn mac(&mut self, a: F, b: F) {
        let (s, o) = self.lo.overflowing_add(u128::from(a.0) * u128::from(b.0));
        self.lo = s;
        self.hi += u64::from(o);
    }

    #[inline(always)]
    fn reduce(self) -> F {
        reduce_wide(self.lo, self.hi)
    }
}

/// Adds to `r[0..2m)` the low coefficients of the product of the monic polynomials with low
/// coefficients `a` and `b` over `F_{q^2}` (both of length `m`), one reduction per coordinate:
/// `(a0 + a1 u)(b0 + b1 u) = (a0 b0 + 3 a1 b1) + u (a0 b1 + a1 b0)`.
#[inline(always)]
fn monic_mul(a: &[Fq2], b: &[Fq2], r: &mut [Fq2]) {
    let m = a.len();
    let mut re = [Wide::default(); 16];
    let mut uu = [Wide::default(); 16];
    let mut cr = [Wide::default(); 16];
    for (x, &ax) in a.iter().enumerate() {
        for (y, &by) in b.iter().enumerate() {
            re[x + y].mac(ax.c0, by.c0);
            uu[x + y].mac(ax.c1, by.c1);
            cr[x + y].mac(ax.c0, by.c1);
            cr[x + y].mac(ax.c1, by.c0);
        }
    }
    for k in 0..2 * m - 1 {
        let c0 = re[k].reduce().add(uu[k].reduce().mul_eta());
        r[k] = r[k].add(Fq2::new(c0, cr[k].reduce()));
    }
    for j in 0..m {
        r[j + m] = r[j + m].add(a[j]).add(b[j]);
    }
}

/// Canonical residue of a signed integer.
#[inline(always)]
pub(super) fn i128_to_f(v: i128) -> F {
    let a = v.unsigned_abs();
    let m = if a >> 64 == 0 {
        let a = a as u64;
        F(if a >= crate::field::P { a - crate::field::P } else { a })
    } else {
        F(crate::field::reduce128_pub(a))
    };
    if v < 0 { m.neg() } else { m }
}

/// Low coefficients `[part of 1, part of u]` of the monic polynomial over one or two packed keys
/// as exact signed integers: `X - k`, or `X^2 - (a + b) X + a b` (all below `2^50`).
#[inline(always)]
pub(super) fn child_small(keys: &[u32]) -> [[i64; 2]; 2] {
    if keys.len() == 1 {
        let (x, w) = kxw(keys[0]);
        [[-(x as i64), -(w as i64)], [0, 0]]
    } else {
        let ((xa, wa), (xb, wb)) = (kxw(keys[0]), kxw(keys[1]));
        [
            [(xa * xb + 3 * wa * wb) as i64, (xa * wb + xb * wa) as i64],
            [-((xa + xb) as i64), -((wa + wb) as i64)],
        ]
    }
}

/// Low coefficients of the product of two monic polynomials of degree `n <= 2` with small integer
/// `F_{q^2}` coefficients (below `2^51` in magnitude), exactly over the integers.
#[inline(always)]
pub(super) fn monic_mul_small(a: &[[i64; 2]], b: &[[i64; 2]]) -> [[i128; 2]; 4] {
    let n = a.len();
    let mut r = [[0i128; 2]; 4];
    for (x, ax) in a.iter().enumerate() {
        for (y, by) in b.iter().enumerate() {
            let (a0, a1, b0, b1) = (i128::from(ax[0]), i128::from(ax[1]), i128::from(by[0]), i128::from(by[1]));
            r[x + y][0] += a0 * b0 + 3 * a1 * b1;
            r[x + y][1] += a0 * b1 + a1 * b0;
        }
    }
    for j in 0..n {
        for c in 0..2 {
            r[j + n][c] += i128::from(a[j][c]) + i128::from(b[j][c]);
        }
    }
    r
}

impl ImageLeaves<'_> {
    /// `(P, Q) = (Q'(gamma), Q(gamma))` of the node over `keys` (at most 16, all real).
    #[inline]
    pub(super) fn poly_node(keys: &[u32], gp: &GammaPowers) -> Fraction {
        let n = keys.len();
        let mut c = [Fq2::ZERO; 16];
        node_poly(keys, &mut c);
        let (mut p, mut q) = (BaseMac::default(), BaseMac::default());
        for j in 0..n {
            q.mac(c[j].c0, gp.pw[j]);
            q.mac(c[j].c1, gp.upw[j]);
            p.mac(c[j].c0, gp.dpw[j]);
            p.mac(c[j].c1, gp.udpw[j]);
        }
        Fraction { numerator: p.reduce() + gp.dpw[n], denominator: q.reduce() + gp.pw[n] }
    }

    /// [`Self::fast_block`] for plain children at `level` in `2..=POLY_MAX_LEVEL` through node
    /// polynomials: `sum_b e_b Q_b(gamma) = gamma^n S + sum_{b, j} c_{j,b} (e_b gamma^j)` with
    /// `S = sum_b e_b` (an `F_{q^2}` coefficient `c0 + u c1` weighs `c0` by `e_b gamma^j` and
    /// `c1` by `u e_b gamma^j`), and `P = Q'` likewise, from the weights `w` of this `eqr`.
    pub(super) fn poly_block(&self, first: usize, w: &PolyWeights) -> [Fq4; 4] {
        let n = w.n;
        let mut acc = [BaseMac::default(); 4];
        let mut c = [Fq2::ZERO; 16];
        for b in 0..w.wq.len() / n {
            let r = b * n..(b + 1) * n;
            let (wq, wp, wqu, wpu) = (&w.wq[r.clone()], &w.wp[r.clone()], &w.wqu[r.clone()], &w.wpu[r]);
            for side in 0..2 {
                let ch = first + 2 * b + side;
                node_poly(&self.keys[ch * n..(ch + 1) * n], &mut c);
                for j in 0..n {
                    acc[2 + side].mac(c[j].c0, wq[j]);
                    acc[2 + side].mac(c[j].c1, wqu[j]);
                }
                for j in 1..n {
                    acc[side].mac(c[j].c0, wp[j]);
                    acc[side].mac(c[j].c1, wpu[j]);
                }
            }
        }
        [acc[0].reduce() + w.sp, acc[1].reduce() + w.sp, acc[2].reduce() + w.sq, acc[3].reduce() + w.sq]
    }
}

#[inline]
pub(super) fn combine(a: Fraction, b: Fraction) -> Fraction {
    if a.numerator == Fq4::ONE && b.numerator == Fq4::ONE {
        Fraction { numerator: a.denominator + b.denominator, denominator: a.denominator * b.denominator }
    } else {
        a.combine(b)
    }
}

/// Scalar sequential [`reduce_in_place`].
pub(super) fn reduce_in_place_scalar(buf: &mut [Fraction], levels: usize) {
    let mut n = buf.len();
    for _ in 0..levels {
        n /= 2;
        for i in 0..n {
            buf[i] = combine(buf[2 * i], buf[2 * i + 1]);
        }
    }
}

/// Combine `buf` in place `levels` times; the result occupies the prefix `buf.len() >> levels`.
fn reduce_in_place(buf: &mut [Fraction], levels: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        ilp::reduce_in_place_ilp4(buf, levels);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    match a64_node_mode() {
        A64GkrMode::Neon => {
            neon::reduce_in_place_neon(buf, levels);
            return;
        }
        A64GkrMode::Ilp => {
            ilp::reduce_in_place_ilp4(buf, levels);
            return;
        }
        A64GkrMode::Scalar => {}
    }
    #[allow(unreachable_code)]
    reduce_in_place_scalar(buf, levels);
}

/// A fractional-sum tree with stored upper levels and implicit lower levels.
pub(super) struct StreamTree<'a> {
    vars: usize,
    /// Lowest stored level.
    j0: usize,
    /// `stored[l - j0]` is level `l` (`2^(vars - l)` nodes), for `l in j0..=vars`.
    /// Wrapped in `RwLock` so large frames can drop each stored level immediately after its
    /// materialization pass completes (before `bind` allocates the next buffer).
    stored: Vec<std::sync::RwLock<Vec<Fraction>>>,
    /// Cached first half (`2 * (n0 / 2)` nodes) of implicit level `j0 - 1` when `release_early`
    /// is active and `j0 >= 3 && n0 >= 2`, written during `StreamTree::image` and released right
    /// after level `j0 - 1` materializes.
    sub_half: std::sync::RwLock<Vec<Fraction>>,
    /// Whether consumed stored levels, `sub_half`, and `bufs.b` are released early during proving
    /// (true on `> RELEASE_STORED_MIN_KEYS` frames, where early release keeps `sub_half` within
    /// the existing `3 * S_0` peak RSS budget).
    release_early: bool,
    leaves: Option<ImageLeaves<'a>>,
    /// Leaves before the padding (`M` for the image tree, all for a stored tree).
    real: usize,
    /// Powers of `gamma` for node polynomials.
    gp: GammaPowers,
    /// Whether implicit nodes are evaluated through node polynomials.
    poly: bool,
    /// True when every key in `leaves` has its `x` coordinate `< 2^14` (true for all 14-bit
    /// image tone-curve lookups), unlocking narrow-accumulator SIMD fast paths.
    #[cfg(target_arch = "x86_64")]
    small_x: bool,
    /// Powers of `gamma` for the IFMA node kernel, when it is enabled.
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    glimbs: Option<ifma::GkrGammaLimbsIfma>,
    /// Powers of `gamma` for the AVX2 node kernel, when enabled (and IFMA is not).
    #[cfg(target_arch = "x86_64")]
    glimbs_avx2: Option<avx2::GkrGammaLimbsAvx2>,
    /// Powers of `gamma` for the two-lane NEON node kernel, when enabled.
    #[cfg(target_arch = "aarch64")]
    glimbs_neon: Option<neon::GkrGammaLimbsNeon>,
    /// Whether the 4-way ILP node kernel is enabled on AArch64.
    #[cfg(target_arch = "aarch64")]
    node_ilp: bool,
}

impl<'a> StreamTree<'a> {
    /// Image tree over `2^vars` leaves.
    pub(super) fn image(leaves: ImageLeaves<'a>, vars: usize, cap_log: usize, threads: usize) -> Self {
        let release_early = leaves.keys.len() > RELEASE_STORED_MIN_KEYS;
        Self::image_with_policy(leaves, vars, cap_log, threads, release_early)
    }

    fn image_with_policy(
        leaves: ImageLeaves<'a>,
        vars: usize,
        cap_log: usize,
        threads: usize,
        release_early: bool,
    ) -> Self {
        let j0 = vars.saturating_sub(cap_log);
        let n0 = leaves.keys.len().div_ceil(1usize << j0).max(1);
        // Retain the full level `j0 - 1` when `release_early` is enabled: early release of
        // `stored` and `sub_half` keeps Hop 1 30 MP peak RSS well below the 2 GiB budget while
        // eliminating 100% of level `j0 - 1` recomputation.
        let keep_pairs = if release_early && j0 >= 3 && n0 >= 2 { n0 } else { 0 };
        let keep_nodes = 2 * keep_pairs;
        let gp = GammaPowers::new(leaves.gamma);
        // Plain base nodes reduce from level-`lp` node polynomials instead of from the leaves.
        let lp = j0.min(3);
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        // SAFETY: `simd_summand` checked AVX-512 IFMA.
        let glimbs = simd_summand()
            .then(|| unsafe { ifma::GkrGammaLimbsIfma::new(&gp.pw, &gp.dpw) });
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX (and IFMA is inactive).
        let glimbs_avx2 = avx2_gkr_enabled()
            .then(|| unsafe { avx2::GkrGammaLimbsAvx2::new(&gp.pw, &gp.dpw) });
        #[cfg(target_arch = "aarch64")]
        let node_mode = a64_node_mode();
        #[cfg(target_arch = "aarch64")]
        let glimbs_neon = (node_mode == A64GkrMode::Neon)
            .then(|| neon::GkrGammaLimbsNeon::new(&gp.pw, &gp.dpw));
        #[cfg(target_arch = "aarch64")]
        let node_ilp = node_mode == A64GkrMode::Ilp;

        #[derive(Clone, Copy)]
        struct DisjointSubPtr(*mut std::mem::MaybeUninit<Fraction>);
        // SAFETY: Each chunk `lo .. lo + outs.len()` writes exclusively to its disjoint
        // `2 * lo .. 2 * (lo + keep_in_chunk)` range in `sub_half_uninit`.
        unsafe impl Send for DisjointSubPtr {}
        unsafe impl Sync for DisjointSubPtr {}

        let mut sub_half_uninit = crate::pool::alloc_uninit_vec::<Fraction>(keep_nodes);
        let sub_ptr = DisjointSubPtr(sub_half_uninit.as_mut_ptr());

        let base: Vec<Fraction> = par_collect(threads, n0, |lo, outs| {
            let keep_in_chunk = keep_pairs.saturating_sub(lo).min(outs.len());
            let (outs_keep, outs_rest) = outs.split_at_mut(keep_in_chunk);

            if !outs_keep.is_empty() {
                let sub_level = j0 - 1;
                let lp_sub = sub_level.min(3);
                let sub_p = sub_ptr;
                // SAFETY: `2 * (lo + keep_in_chunk) <= 2 * keep_pairs == keep_nodes`, disjoint across chunks.
                let sub_out = unsafe {
                    std::slice::from_raw_parts_mut(sub_p.0.add(2 * lo), 2 * keep_in_chunk)
                };
                #[allow(unused_variables)]
                let (first, end) = (lo << j0, (lo + keep_in_chunk) << j0);
                #[allow(unused_mut)]
                let mut done = false;
                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if let Some(gl) = glimbs.as_ref() {
                    if leaves.plain(first, end) {
                        // SAFETY: `glimbs` was constructed after checking AVX-512 IFMA.
                        unsafe {
                            ifma::node_values_ifma_with_sub_into(
                                &leaves.keys[first..end],
                                j0,
                                gl,
                                sub_out,
                                outs_keep,
                            );
                        }
                        done = true;
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if !done {
                    if let Some(gl) = glimbs_avx2.as_ref() {
                        if leaves.plain(first, end) {
                            // SAFETY: `glimbs_avx2` was constructed after checking AVX2.
                            unsafe {
                                avx2::node_values_avx2_with_sub_into(
                                    &leaves.keys[first..end],
                                    j0,
                                    gl,
                                    sub_out,
                                    outs_keep,
                                );
                            }
                            done = true;
                        }
                    }
                }
                #[cfg(target_arch = "aarch64")]
                if !done {
                    if let Some(gl) = glimbs_neon.as_ref() {
                        if leaves.plain(first, end) {
                            neon::node_values_neon_with_sub_into(
                                &leaves.keys[first..end],
                                j0,
                                gl,
                                sub_out,
                                outs_keep,
                            );
                            done = true;
                        }
                    }
                }
                #[cfg(target_arch = "aarch64")]
                if !done && node_ilp && leaves.plain(first, end) {
                    let sub_vals = ilp::node_values_ilp4(&leaves.keys[first..end], sub_level, &gp);
                    for (dst, &v) in sub_out.iter_mut().zip(&sub_vals) {
                        dst.write(v);
                    }
                    let mut k = 0usize;
                    while k + 4 <= keep_in_chunk {
                        let a = core::array::from_fn(|l| sub_vals[2 * (k + l)]);
                        let b = core::array::from_fn(|l| sub_vals[2 * (k + l) + 1]);
                        let r = ilp::combine4_ilp(a, b);
                        for l in 0..4 {
                            outs_keep[k + l].write(r[l]);
                        }
                        k += 4;
                    }
                    while k < keep_in_chunk {
                        outs_keep[k].write(ilp::combine_ilp1(sub_vals[2 * k], sub_vals[2 * k + 1]));
                        k += 1;
                    }
                    done = true;
                }
                if !done {
                    let mut buf = vec![Fraction::ZERO; 1 << j0];
                    for (idx, o) in outs_keep.iter_mut().enumerate() {
                        let node = lo + idx;
                        let (nfirst, nend) = (node << j0, (node + 1) << j0);
                        #[cfg(target_arch = "aarch64")]
                        if let Some(gl) = glimbs_neon.as_ref() {
                            if leaves.plain(nfirst, nend) {
                                neon::node_values_neon_with_sub_into(
                                    &leaves.keys[nfirst..nend],
                                    j0,
                                    gl,
                                    &mut sub_out[2 * idx..2 * idx + 2],
                                    core::slice::from_mut(o),
                                );
                                continue;
                            }
                        }
                        #[cfg(target_arch = "aarch64")]
                        if node_ilp && leaves.plain(nfirst, nend) {
                            let sub_vals =
                                ilp::node_values_ilp4(&leaves.keys[nfirst..nend], sub_level, &gp);
                            sub_out[2 * idx].write(sub_vals[0]);
                            sub_out[2 * idx + 1].write(sub_vals[1]);
                            o.write(ilp::combine_ilp1(sub_vals[0], sub_vals[1]));
                            continue;
                        }
                        if leaves.plain(nfirst, nend) {
                            let sub = &mut buf[..1 << (j0 - lp_sub)];
                            for (i, slot) in sub.iter_mut().enumerate() {
                                let k = nfirst + (i << lp_sub);
                                *slot = ImageLeaves::poly_node(&leaves.keys[k..k + (1 << lp_sub)], &gp);
                            }
                            reduce_in_place(sub, sub_level - lp_sub);
                        } else {
                            leaves.fill_leaves(nfirst, &mut buf);
                            reduce_in_place(&mut buf, sub_level);
                        }
                        sub_out[2 * idx].write(buf[0]);
                        sub_out[2 * idx + 1].write(buf[1]);
                        o.write(combine(buf[0], buf[1]));
                    }
                }
            }

            if outs_rest.is_empty() {
                return;
            }
            let lo_rest = lo + keep_in_chunk;
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if let Some(gl) = glimbs.as_ref().filter(|_| lp >= 2) {
                let (first, end) = (lo_rest << j0, (lo_rest + outs_rest.len()) << j0);
                if leaves.plain(first, end) {
                    // SAFETY: `glimbs` was constructed after checking AVX-512 IFMA.
                    unsafe {
                        ifma::node_values_ifma_into(&leaves.keys[first..end], j0, gl, outs_rest)
                    };
                    return;
                }
            }
            #[cfg(target_arch = "x86_64")]
            if let Some(gl) = glimbs_avx2.as_ref().filter(|_| lp >= 2) {
                let (first, end) = (lo_rest << j0, (lo_rest + outs_rest.len()) << j0);
                if leaves.plain(first, end) {
                    // SAFETY: `glimbs_avx2` was constructed after checking AVX2.
                    unsafe {
                        avx2::node_values_avx2_into(&leaves.keys[first..end], j0, gl, outs_rest)
                    };
                    return;
                }
            }
            #[cfg(target_arch = "aarch64")]
            if let Some(gl) = glimbs_neon.as_ref().filter(|_| lp >= 2) {
                let (first, end) = (lo_rest << j0, (lo_rest + outs_rest.len()) << j0);
                if leaves.plain(first, end) {
                    neon::node_values_neon_into(&leaves.keys[first..end], j0, gl, outs_rest);
                    return;
                }
            }
            #[cfg(target_arch = "aarch64")]
            if node_ilp && lp >= 2 {
                let (first, end) = (lo_rest << j0, (lo_rest + outs_rest.len()) << j0);
                if leaves.plain(first, end) {
                    let vals = ilp::node_values_ilp4(&leaves.keys[first..end], j0, &gp);
                    for (o, v) in outs_rest.iter_mut().zip(vals) {
                        o.write(v);
                    }
                    return;
                }
            }
            let mut buf = vec![Fraction::ZERO; 1 << j0];
            for (node, o) in (lo_rest..).zip(outs_rest.iter_mut()) {
                let (first, end) = (node << j0, (node + 1) << j0);
                if first >= leaves.keys.len() {
                    // Every leaf is padding `0 / 1`, and so is the node.
                    o.write(Fraction::ZERO);
                    continue;
                }
                #[cfg(target_arch = "aarch64")]
                if let Some(gl) = glimbs_neon.as_ref().filter(|_| lp >= 2) {
                    if leaves.plain(first, end) {
                        neon::node_values_neon_into(
                            &leaves.keys[first..end],
                            j0,
                            gl,
                            core::slice::from_mut(o),
                        );
                        continue;
                    }
                }
                #[cfg(target_arch = "aarch64")]
                if node_ilp && lp >= 2 && leaves.plain(first, end) {
                    let vals = ilp::node_values_ilp4(&leaves.keys[first..end], j0, &gp);
                    o.write(vals[0]);
                    continue;
                }
                if lp >= 2 && leaves.plain(first, end) {
                    let sub = &mut buf[..1 << (j0 - lp)];
                    for (i, o) in sub.iter_mut().enumerate() {
                        let k = first + (i << lp);
                        *o = ImageLeaves::poly_node(&leaves.keys[k..k + (1 << lp)], &gp);
                    }
                    reduce_in_place(sub, j0 - lp);
                } else {
                    leaves.fill_leaves(first, &mut buf);
                    reduce_in_place(&mut buf, j0);
                }
                o.write(buf[0]);
            }
        });

        // SAFETY: `par_collect` covered `0..n0`, initializing `sub_half_uninit[0..2 * keep_pairs]`.
        let sub_half = unsafe { crate::pool::assume_init_vec(sub_half_uninit) };
        let real = leaves.keys.len();
        #[cfg(target_arch = "x86_64")]
        let small_x = keys_all_small_x(leaves.keys, threads);
        let stored = build_levels(base, vars - j0, threads)
            .into_iter()
            .map(std::sync::RwLock::new)
            .collect();
        Self {
            vars,
            j0,
            stored,
            sub_half: std::sync::RwLock::new(sub_half),
            release_early,
            leaves: Some(leaves),
            real,
            gp,
            poly: true,
            #[cfg(target_arch = "x86_64")]
            small_x,
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            glimbs,
            #[cfg(target_arch = "x86_64")]
            glimbs_avx2,
            #[cfg(target_arch = "aarch64")]
            glimbs_neon,
            #[cfg(target_arch = "aarch64")]
            node_ilp,
        }
    }

    /// Fully stored tree over explicit leaves (a power-of-two count).
    pub(super) fn stored(leaves: Vec<Fraction>, threads: usize) -> Self {
        let vars = leaves.len().trailing_zeros() as usize;
        let real = leaves.len();
        let stored = build_levels(leaves, vars, threads)
            .into_iter()
            .map(std::sync::RwLock::new)
            .collect();
        Self {
            vars,
            j0: 0,
            stored,
            sub_half: std::sync::RwLock::new(Vec::new()),
            release_early: false,
            leaves: None,
            real,
            gp: GammaPowers::new(Fq4::ZERO),
            poly: false,
            #[cfg(target_arch = "x86_64")]
            small_x: false,
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            glimbs: None,
            #[cfg(target_arch = "x86_64")]
            glimbs_avx2: None,
            #[cfg(target_arch = "aarch64")]
            glimbs_neon: None,
            #[cfg(target_arch = "aarch64")]
            node_ilp: false,
        }
    }

    /// [`ImageLeaves::fast_block`] when the children are implicit leaves or level-1 nodes, and
    /// [`ImageLeaves::poly_block`] for implicit levels up to `POLY_MAX_LEVEL`, when the block is
    /// plain.
    #[inline]
    fn fast_block(&self, level: usize, first: usize, eqr: &[Fq4], pw: Option<&PolyWeights>) -> Option<[Fq4; 4]> {
        let leaves = self.leaves.as_ref()?;
        if level >= self.j0 {
            return None;
        }
        let lo = first << level;
        let hi = (first + 2 * eqr.len()) << level;
        if level <= 1 {
            return (eqr.len() <= 128 && leaves.plain(lo, hi)).then(|| leaves.fast_block(level, first, eqr));
        }
        let w = pw?;
        leaves.plain(lo, hi).then(|| leaves.poly_block(first, w))
    }

    /// Weights for [`ImageLeaves::poly_block`] when children at `level` are evaluated through
    /// node polynomials.
    fn poly_weights(&self, level: usize, eqr: &[Fq4]) -> Option<PolyWeights> {
        (self.leaves.is_some()
            && self.poly
            && (2..=POLY_MAX_LEVEL).contains(&level)
            && level < self.j0
            && eqr.len() <= 1 << 16)
            .then(|| PolyWeights::new(level, eqr, &self.gp))
    }

    pub(super) fn root(&self) -> Fraction {
        self.stored[self.vars - self.j0].read().unwrap()[0]
    }

    fn has_sub_half(&self) -> bool {
        !self.sub_half.read().unwrap().is_empty()
    }

    /// Release `stored` at `level` once its materialization pass has finished on >48M-key frames
    /// (e.g. 30 MP, where `stored` is ~343 MiB). Layers walk strictly from `vars - 1` down to `0`,
    /// so no lower layer reads `level` again; large `Vec`s (`>= 32 MiB`) unmap on drop while
    /// smaller arena allocations stay warm without calling `malloc_trim`.
    fn release_stored_level(&self, level: usize) {
        if self.release_early && level >= self.j0 {
            if let Some(slot) = self.stored.get(level - self.j0) {
                *slot.write().unwrap() = Vec::new();
            }
        }
    }

    /// Release the cached first half of level `j0 - 1` immediately after level `j0 - 1` has
    /// materialized on >48M-key frames, before `bind` allocates the next layer buffer.
    fn release_sub_half(&self) {
        if self.release_early {
            *self.sub_half.write().unwrap() = Vec::new();
        }
    }

    fn take_stored_level(&mut self, level: usize) {
        self.release_stored_level(level);
        if level + 1 == self.j0 {
            self.release_sub_half();
        }
    }

    /// Nodes `first .. first + out.len()` of `level`; `scratch` is reused across calls.
    fn nodes(&self, level: usize, first: usize, out: &mut [Fraction], scratch: &mut Vec<Fraction>) {
        if level >= self.j0 {
            let s = self.stored[level - self.j0].read().unwrap();
            let copy = out.len().min(s.len().saturating_sub(first));
            out[..copy].copy_from_slice(&s[first..first + copy]);
            out[copy..].fill(Fraction::ZERO);
            return;
        }
        let mut off = 0usize;
        if level + 1 == self.j0 {
            let sub = self.sub_half.read().unwrap();
            if first < sub.len() {
                let copy = out.len().min(sub.len() - first);
                out[..copy].copy_from_slice(&sub[first..first + copy]);
                off = copy;
            }
        }
        if off == out.len() {
            return;
        }
        let rem_out = &mut out[off..];
        let rem_first = first + off;
        let leaves = self.leaves.as_ref().expect("implicit levels need leaves");
        scratch.resize(rem_out.len() << level, Fraction::ZERO);
        leaves.fill_leaves(rem_first << level, scratch);
        for (i, o) in rem_out.iter_mut().enumerate() {
            let blk = &mut scratch[i << level..(i + 1) << level];
            reduce_in_place(blk, level);
            *o = blk[0];
        }
    }
}

/// A vector of `len` entries whose chunks `[first, first + out.len())` are written in parallel by
/// `fill(first, out)` (each entry exactly once), so the pages are first touched by the writers.
fn par_collect<T: Copy + Send, W: Fn(usize, &mut [std::mem::MaybeUninit<T>]) + Sync>(
    threads: usize,
    len: usize,
    fill: W,
) -> Vec<T> {
    let mut v = crate::pool::alloc_uninit_vec::<T>(len);
    let chunk = len.div_ceil(threads.max(1) * 8).max(256);
    crate::pool::par_chunks_mut(threads, &mut v, chunk, |c, out| fill(c * chunk, out));
    // SAFETY: the chunks cover `0..len` and `fill` writes every entry of its chunk.
    unsafe { crate::pool::assume_init_vec(v) }
}

fn build_levels(base: Vec<Fraction>, up_levels: usize, threads: usize) -> Vec<Vec<Fraction>> {
    let mut levels = Vec::with_capacity(up_levels + 1);
    levels.push(base);
    #[cfg(target_arch = "aarch64")]
    let node_mode = a64_node_mode();
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    let use_ifma = simd_summand();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = avx2_gkr_enabled();
    #[allow(unused_mut)]
    let mut built = 0usize;
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        #[derive(Clone, Copy)]
        struct DisjointFracPtr(*mut std::mem::MaybeUninit<Fraction>);
        // SAFETY: each worker writes strictly disjoint `2 * top_first .. mid_hi` slices.
        unsafe impl Send for DisjointFracPtr {}
        unsafe impl Sync for DisjointFracPtr {}

        #[cfg(target_arch = "aarch64")]
        let two_level_simd = node_mode == A64GkrMode::Neon;
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        let two_level_simd = use_ifma || use_avx2;
        #[cfg(all(
            target_arch = "x86_64",
            not(all(
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))
        ))]
        let two_level_simd = use_avx2;

        if two_level_simd {
            while built + 2 <= up_levels {
                let prev = &levels[levels.len() - 1];
                let mid_len = prev.len().div_ceil(2);
                let top_len = mid_len.div_ceil(2);
                let mut mid = crate::pool::alloc_uninit_vec::<Fraction>(mid_len);
                let mut top = crate::pool::alloc_uninit_vec::<Fraction>(top_len);
                if top_len > 0 {
                    let mid_ptr = DisjointFracPtr(mid.as_mut_ptr());
                    let chunk = top_len.div_ceil(threads.max(1) * 8).max(256).next_multiple_of(8);
                    crate::pool::par_chunks_mut(threads, &mut top, chunk, |c, top_out| {
                        let p = mid_ptr;
                        let top_first = c * chunk;
                        let mid_lo = 2 * top_first;
                        let mid_hi = (2 * (top_first + top_out.len())).min(mid_len);
                        // SAFETY: `[mid_lo .. mid_hi)` is disjoint across chunks `c` and bounded by `mid_len`.
                        let mid_out = unsafe {
                            std::slice::from_raw_parts_mut(p.0.add(mid_lo), mid_hi.saturating_sub(mid_lo))
                        };
                        #[cfg(target_arch = "aarch64")]
                        neon::build_two_levels_chunk_neon(prev, top_first, mid_out, top_out);
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if use_ifma {
                            // SAFETY: `use_ifma` checked AVX-512 IFMA.
                            unsafe { ifma::build_two_levels_chunk_ifma(prev, top_first, mid_out, top_out) };
                            return;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2 {
                            // SAFETY: `use_avx2` checked AVX2.
                            unsafe { avx2::build_two_levels_chunk_avx2(prev, top_first, mid_out, top_out) };
                        }
                    });
                }
                // SAFETY: chunks covered `0..mid_len` and `0..top_len`, initializing every element.
                unsafe {
                    levels.push(crate::pool::assume_init_vec(mid));
                    levels.push(crate::pool::assume_init_vec(top));
                }
                built += 2;
            }
        }
    }
    for _ in built..up_levels {
        let prev = &levels[levels.len() - 1];
        let half = prev.len().div_ceil(2);
        let pair_at = |i: usize| -> (Fraction, Fraction) {
            (prev[2 * i], prev.get(2 * i + 1).copied().unwrap_or(Fraction::ZERO))
        };
        let next = par_collect(threads, half, |first, out| {
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if use_ifma {
                // SAFETY: `use_ifma` checked AVX-512 IFMA.
                unsafe { ifma::combine_slice_ifma(prev, first, out) };
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: `use_avx2` checked AVX2.
                unsafe { avx2::combine_slice_avx2(prev, first, out) };
                return;
            }
            #[cfg(target_arch = "aarch64")]
            match node_mode {
                A64GkrMode::Neon => {
                    let mut k = 0usize;
                    while k + 2 <= out.len() {
                        let (a0, b0) = pair_at(first + k);
                        let (a1, b1) = pair_at(first + k + 1);
                        if a0 == Fraction::ZERO && b0 == Fraction::ZERO && a1 == Fraction::ZERO && b1 == Fraction::ZERO {
                            out[k].write(Fraction::ZERO);
                            out[k + 1].write(Fraction::ZERO);
                        } else {
                            let [r0, r1] = neon::combine2_neon([a0, a1], [b0, b1]);
                            out[k].write(r0);
                            out[k + 1].write(r1);
                        }
                        k += 2;
                    }
                    while k < out.len() {
                        let (a, b) = pair_at(first + k);
                        out[k].write(if a == Fraction::ZERO && b == Fraction::ZERO { Fraction::ZERO } else { combine(a, b) });
                        k += 1;
                    }
                    return;
                }
                A64GkrMode::Ilp => {
                    let mut k = 0usize;
                    while k + 4 <= out.len() {
                        let p: [(Fraction, Fraction); 4] = core::array::from_fn(|l| pair_at(first + k + l));
                        if p.iter().all(|&(a, b)| a == Fraction::ZERO && b == Fraction::ZERO) {
                            for l in 0..4 {
                                out[k + l].write(Fraction::ZERO);
                            }
                        } else {
                            let r = ilp::combine4_ilp(p.map(|x| x.0), p.map(|x| x.1));
                            for l in 0..4 {
                                out[k + l].write(r[l]);
                            }
                        }
                        k += 4;
                    }
                    while k < out.len() {
                        let (a, b) = pair_at(first + k);
                        out[k].write(if a == Fraction::ZERO && b == Fraction::ZERO { Fraction::ZERO } else { ilp::combine_ilp1(a, b) });
                        k += 1;
                    }
                    return;
                }
                A64GkrMode::Scalar => {}
            }
            for (k, o) in out.iter_mut().enumerate() {
                let (a, b) = pair_at(first + k);
                o.write(if a == Fraction::ZERO && b == Fraction::ZERO { Fraction::ZERO } else { combine(a, b) });
            }
        });
        levels.push(next);
    }
    levels
}

#[inline]
fn eq1(z: Fq4, r: Fq4) -> Fq4 {
    (Fq4::ONE - z) * (Fq4::ONE - r) + z * r
}

/// `[a(0), a(1), a(2), a(3)]` of the line through `a0` and `a1`.
#[inline]
fn line(a0: Fq4, a1: Fq4) -> [Fq4; 4] {
    let d = a1 - a0;
    let a2 = a1 + d;
    [a0, a1, a2, a2 + d]
}

#[inline]
pub(super) fn summand(alpha: Fq4, e: Fq4, v: [Fq4; 4]) -> Fq4 {
    e * (v[0] * v[3] + v[2] * (v[1] + alpha * v[3]))
}

/// Whether the GKR sum-check summands run on the 8-lane AVX-512 IFMA kernel.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
fn simd_summand() -> bool {
    crate::simd::ifma_allowed()
}

/// Whether the 4-lane AVX2 GKR kernels are enabled (only when IFMA is not active).
#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_gkr_enabled() -> bool {
    #[cfg(all(
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if simd_summand() {
        return false;
    }
    static ALLOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_ok = *ALLOW.get_or_init(|| {
        std::env::var("ZKD_NO_AVX2_GKR").map_or(true, |v| v != "1")
    });
    env_ok && crate::simd::avx2_bmi2_adx_allowed()
}

#[cfg(target_arch = "x86_64")]
fn keys_all_small_x(keys: &[u32], threads: usize) -> bool {
    let chunk = 65_536usize;
    let n_chunks = keys.len().div_ceil(chunk);
    let or_all = if n_chunks <= 2 || threads <= 1 {
        let mut acc = 0u32;
        for &k in keys {
            acc |= k;
        }
        acc
    } else {
        crate::pool::par_map_range(threads, n_chunks, |lo, hi| {
            let mut a = 0u32;
            let end = (hi * chunk).min(keys.len());
            for &k in &keys[lo * chunk..end] {
                a |= k;
            }
            a
        })
        .into_iter()
        .fold(0u32, |a, b| a | b)
    };
    (or_all & avx2::SMALL_X_FORBID) == 0
}

#[cfg(target_arch = "x86_64")]
fn leaf_sums_avx2_into(
    keys: &[u32],
    level: usize,
    lw: &avx2::LeafWeightsAvx2,
    small_x: bool,
    out: &mut Vec<[Fq4; 4]>,
    tail: &mut Vec<u32>,
) {
    let span = (2 * lw.nb()) << level;
    let halves = keys.len() / span;
    let s = lw.s;
    let gs = lw.gs;
    out.clear();
    out.reserve(halves);
    let mut a = [[Fq4::ZERO; 4]; 2];
    let mut v = [[Fq4::ZERO; 4]; 4];
    for g in 0..halves.div_ceil(4) {
        let k0 = 4 * span * g;
        let ks = if k0 + 4 * span <= keys.len() {
            &keys[k0..k0 + 4 * span]
        } else {
            tail.clear();
            tail.resize(4 * span, 0);
            tail[..keys.len() - k0].copy_from_slice(&keys[k0..]);
            &tail[..]
        };
        if level == 1 {
            // SAFETY: caller verified AVX2 via `avx2_gkr_enabled()`.
            unsafe { avx2::gkr_level1_sums4_avx2_with_weights(ks, lw, small_x, &mut v) };
            for l in 0..4.min(halves - 4 * g) {
                out.push([v[0][l], v[1][l], v[2][l], v[3][l]]);
            }
            continue;
        }
        // SAFETY: caller verified AVX2 via `avx2_gkr_enabled()`.
        unsafe { avx2::gkr_leaf_sums4_avx2_with_weights(ks, lw, &mut a) };
        for l in 0..4.min(halves - 4 * g) {
            out.push([s, s, gs - a[0][l], gs - a[1][l]]);
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
fn leaf_sums_avx2(keys: &[u32], level: usize, eqr: &[Fq4], gamma: Fq4) -> Vec<[Fq4; 4]> {
    let mut out = Vec::new();
    let mut tail = Vec::new();
    let small_x = keys_all_small_x(keys, 1);
    let lw = unsafe { avx2::LeafWeightsAvx2::new(eqr, gamma) };
    leaf_sums_avx2_into(keys, level, &lw, small_x, &mut out, &mut tail);
    out
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
/// `eqr`-weighted sums `[p_L, p_R, q_L, q_R]` of every half-block of `eqr.len()` pairs of
/// children at `level` 0 or 1 over `keys` (all real), eight half-blocks at a time on IFMA. At
/// level 0 they are `[S, S, gamma S - A_L, gamma S - A_R]` with `S = sum eqr` and
/// `A = sum_b e_b k` over the left or right keys.
fn leaf_sums_ifma_into(
    keys: &[u32],
    level: usize,
    lw: &ifma::LeafWeightsIfma,
    small_x: bool,
    out: &mut Vec<[Fq4; 4]>,
    tail: &mut Vec<u32>,
) {
    let span = (2 * lw.nb()) << level;
    let halves = keys.len() / span;
    let s = lw.s;
    let gs = lw.gs;
    out.clear();
    out.reserve(halves);
    let mut a = [[Fq4::ZERO; 8]; 2];
    let mut v = [[Fq4::ZERO; 8]; 4];
    for g in 0..halves.div_ceil(8) {
        let k0 = 8 * span * g;
        let ks = if k0 + 8 * span <= keys.len() {
            &keys[k0..k0 + 8 * span]
        } else {
            tail.clear();
            tail.resize(8 * span, 0);
            tail[..keys.len() - k0].copy_from_slice(&keys[k0..]);
            &tail[..]
        };
        if level == 1 {
            // SAFETY: the caller checked AVX-512 IFMA.
            unsafe { ifma::gkr_level1_sums8_ifma_with_weights(ks, lw, small_x, &mut v) };
            for l in 0..8.min(halves - 8 * g) {
                out.push([v[0][l], v[1][l], v[2][l], v[3][l]]);
            }
            continue;
        }
        // SAFETY: the caller checked AVX-512 IFMA.
        unsafe { ifma::gkr_leaf_sums8_ifma_with_weights(ks, lw, &mut a) };
        for l in 0..8.min(halves - 8 * g) {
            out.push([s, s, gs - a[0][l], gs - a[1][l]]);
        }
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
fn leaf_sums_ifma(keys: &[u32], level: usize, eqr: &[Fq4], gamma: Fq4) -> Vec<[Fq4; 4]> {
    let mut out = Vec::new();
    let mut tail = Vec::new();
    let small_x = keys_all_small_x(keys, 1);
    let lw = unsafe { ifma::LeafWeightsIfma::new(eqr, gamma) };
    leaf_sums_ifma_into(keys, level, &lw, small_x, &mut out, &mut tail);
    out
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
/// Nodes at `level >= 2` over `keys` (all real, a multiple of `2^level` keys): persistent 8-lane
/// IFMA subtree evaluation from `base = 2` quartics.
fn node_values_ifma(keys: &[u32], level: usize, gl: &ifma::GkrGammaLimbsIfma) -> Vec<Fraction> {
    let out_cnt = keys.len() >> level;
    let mut out = crate::pool::alloc_uninit_vec(out_cnt);
    // SAFETY: the caller holds IFMA limbs, so AVX-512 IFMA is available.
    unsafe { ifma::node_values_ifma_into(keys, level, gl, &mut out) };
    // SAFETY: `node_values_ifma_into` initialized all `0..out_cnt` entries.
    unsafe { crate::pool::assume_init_vec(out) }
}

/// Raw base pointer into a pre-allocated `[Fq4; 4]` buffer partitioned into disjoint sub-slices
/// across scoped worker threads.
#[derive(Clone, Copy)]
struct DisjointPtr(*mut [Fq4; 4]);

// SAFETY: Only shared across scoped workers where every worker accesses its own disjoint
// `[lo .. hi)` index range.
unsafe impl Send for DisjointPtr {}
unsafe impl Sync for DisjointPtr {}

impl DisjointPtr {
    /// Exclusive uninitialized slice `[lo .. hi)` for one worker's disjoint range.
    #[inline]
    unsafe fn uninit_slice_mut<'s>(
        self,
        lo: usize,
        hi: usize,
    ) -> &'s mut [std::mem::MaybeUninit<[Fq4; 4]>] {
        core::slice::from_raw_parts_mut(
            self.0.add(lo) as *mut std::mem::MaybeUninit<[Fq4; 4]>,
            hi - lo,
        )
    }

    /// Exclusive initialized slice `[lo .. hi)`, zero-initializing any suffix past `prev_init`.
    #[inline]
    unsafe fn slice_mut<'s>(self, lo: usize, hi: usize, prev_init: usize) -> &'s mut [[Fq4; 4]] {
        let len = hi - lo;
        let p = self.0.add(lo);
        if hi > prev_init {
            let from = prev_init.saturating_sub(lo);
            for i in from..len {
                p.add(i).write([Fq4::ZERO; 4]);
            }
        }
        core::slice::from_raw_parts_mut(p, len)
    }
}

/// Disjoint raw output pointers into the reusable staging buffers `(a, b)` for capped staging.
#[derive(Clone, Copy)]
struct StagePtrs {
    a: *mut [Fq4; 4],
    b: *mut [Fq4; 4],
    s1: usize,
    s2: usize,
}

// SAFETY: Only passed across scoped `par_map_range` workers where each worker writes exclusively
// to its disjoint `[blo * lo_n .. (bhi * lo_n).min(len))` index range, and `[0..s2)` in `a`,
// `[0..s1)` in `b`, and `[s2 .. s2 + (s2 - s1))` in `a` are pairwise disjoint.
unsafe impl Send for StagePtrs {}
unsafe impl Sync for StagePtrs {}

impl StagePtrs {
    #[inline(always)]
    unsafe fn write(self, u: usize, v0: [Fq4; 4], v1: [Fq4; 4]) {
        if u < self.s1 {
            self.a.add(u).write(v0);
            self.b.add(u).write(v1);
        } else if u < self.s2 {
            self.a.add(u).write(v0);
            self.a.add(self.s2 + (u - self.s1)).write(v1);
        }
    }
}

/// Split equality table `eq(z, u) = lo[u & mask] * hi[u >> lo_bits]`.
struct SplitEq {
    lo: Vec<Fq4>,
    hi: Vec<Fq4>,
    lo_bits: usize,
}

impl SplitEq {
    fn new(z: &[Fq4]) -> Self {
        let lo_bits = z.len() / 2;
        Self { lo: eq_table(&z[..lo_bits]), hi: eq_table(&z[lo_bits..]), lo_bits }
    }

    /// `(sum_u eq(u) [g_u(0), g_u(1), g_u(2)], sum_u eq(u))` over `u < len`, where `g_u(t)` is
    /// the summand at the point `t` of the line through the pair `pair(u)`; `g_u(1)` is skipped
    /// when `skip1`. `eq(u) = lo * hi` is applied as `hi * sum lo * g` per `hi` block.
    fn sum_par<P: Fn(usize) -> [[Fq4; 4]; 2] + Sync>(
        &self,
        threads: usize,
        len: usize,
        skip1: bool,
        alpha: Fq4,
        pair: P,
    ) -> ([Fq4; 3], Fq4) {
        self.sum_par_inner::<false, _, _, _>(threads, len, skip1, alpha, None, || (), |_, u| pair(u))
    }

    /// [`Self::sum_par`] with per-worker scratch from `init`; when `STAGE` is true, writes `v0[u]`
    /// and `v1[u]` directly into the disjoint pre-allocated buffers of `stage` so the caller folds
    /// them in place after squeezing `r_{S-1}` without re-evaluating the implicit children.
    #[allow(clippy::too_many_arguments)]
    fn sum_par_inner<const STAGE: bool, S, I, P>(
        &self,
        threads: usize,
        len: usize,
        skip1: bool,
        alpha: Fq4,
        stage: Option<StagePtrs>,
        init: I,
        pair: P,
    ) -> ([Fq4; 3], Fq4)
    where
        I: Fn() -> S + Sync,
        P: Fn(&mut S, usize) -> [[Fq4; 4]; 2] + Sync,
    {
        #[cfg(target_arch = "x86_64")]
        {
            #[cfg(all(
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if simd_summand() {
                return self.sum_par_ifma::<STAGE, _, _, _>(threads, len, skip1, alpha, stage, init, pair);
            }
            if avx2_gkr_enabled() {
                return self.sum_par_avx2::<STAGE, _, _, _>(threads, len, skip1, alpha, stage, init, pair);
            }
            return self.sum_par_ilp::<STAGE, _, _, _>(threads, len, skip1, alpha, stage, init, pair);
        }
        #[cfg(target_arch = "aarch64")]
        match a64_summand_mode() {
            A64GkrMode::Neon => {
                return self.sum_par_neon::<STAGE, _, _, _>(threads, len, skip1, alpha, stage, init, pair);
            }
            A64GkrMode::Ilp => {
                return self.sum_par_ilp::<STAGE, _, _, _>(threads, len, skip1, alpha, stage, init, pair);
            }
            A64GkrMode::Scalar => {}
        }
        #[allow(unreachable_code)]
        let lo_n = 1usize << self.lo_bits;
        let parts = par_map_range(threads, len.div_ceil(lo_n), |blo, bhi| {
            let mut scratch = init();
            let mut g = [Fq4::ZERO; 3];
            let mut es = Fq4::ZERO;
            for h in blo..bhi {
                let first = h * lo_n;
                let mut gi = [Fq4::ZERO; 3];
                let mut ei = Fq4::ZERO;
                for (u, &e) in (first..len.min(first + lo_n)).zip(&self.lo) {
                    let [v0, v1] = pair(&mut scratch, u);
                    if STAGE {
                        if let Some(p) = stage {
                            // SAFETY: `u < len` is unique to block `h`, and `StagePtrs::write` maps
                            // each `u < s2` to disjoint pre-allocated slots in `a` and `b`.
                            unsafe { p.write(u, v0, v1) };
                        }
                    }
                    let v2: [Fq4; 4] = std::array::from_fn(|j| v1[j] + v1[j] - v0[j]);
                    ei = ei + e;
                    gi[0] = gi[0] + summand(alpha, e, v0);
                    if !skip1 {
                        gi[1] = gi[1] + summand(alpha, e, v1);
                    }
                    gi[2] = gi[2] + summand(alpha, e, v2);
                }
                let eh = self.hi[h];
                es = es + eh * ei;
                for t in 0..3 {
                    g[t] = g[t] + eh * gi[t];
                }
            }
            (g, es)
        });
        parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
            (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
        })
    }

    /// [`Self::sum_par_inner`] with the summands of eight pairs at a time on the IFMA kernel.
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    #[allow(clippy::too_many_arguments)]
    fn sum_par_ifma<const STAGE: bool, S, I, P>(
        &self,
        threads: usize,
        len: usize,
        skip1: bool,
        alpha: Fq4,
        stage: Option<StagePtrs>,
        init: I,
        pair: P,
    ) -> ([Fq4; 3], Fq4)
    where
        I: Fn() -> S + Sync,
        P: Fn(&mut S, usize) -> [[Fq4; 4]; 2] + Sync,
    {
        let lo_n = 1usize << self.lo_bits;
        let parts = par_map_range(threads, len.div_ceil(lo_n), |blo, bhi| {
            let mut scratch = init();
            // SAFETY: `simd_summand` checked AVX-512 IFMA.
            let mut k = unsafe { ifma::GkrSummandIfma8::new(alpha) };
            let mut g = [Fq4::ZERO; 3];
            let mut es = Fq4::ZERO;
            let mut e8 = [Fq4::ZERO; 8];
            let mut v0s = [[Fq4::ZERO; 8]; 4];
            let mut v1s = [[Fq4::ZERO; 8]; 4];
            for h in blo..bhi {
                let first = h * lo_n;
                let mut ei = Fq4::ZERO;
                let mut lanes = 0;
                for (u, &e) in (first..len.min(first + lo_n)).zip(&self.lo) {
                    let [v0, v1] = pair(&mut scratch, u);
                    if STAGE {
                        if let Some(p) = stage {
                            // SAFETY: `u < len` is unique to block `h`, and `StagePtrs::write` maps
                            // each `u < s2` to disjoint pre-allocated slots in `a` and `b`.
                            unsafe { p.write(u, v0, v1) };
                        }
                    }
                    ei = ei + e;
                    e8[lanes] = e;
                    for j in 0..4 {
                        v0s[j][lanes] = v0[j];
                        v1s[j][lanes] = v1[j];
                    }
                    lanes += 1;
                    if lanes == 8 {
                        // SAFETY: as above.
                        unsafe { k.add8(&e8, &v0s, &v1s, skip1) };
                        lanes = 0;
                    }
                }
                if lanes > 0 {
                    e8[lanes..].fill(Fq4::ZERO);
                    // SAFETY: as above; zero weights cancel the stale lanes.
                    unsafe { k.add8(&e8, &v0s, &v1s, skip1) };
                }
                let gi = k.take();
                let eh = self.hi[h];
                es = es + eh * ei;
                for t in 0..3 {
                    g[t] = g[t] + eh * gi[t];
                }
            }
            (g, es)
        });
        parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
            (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
        })
    }

    /// [`Self::sum_par_inner`] with the summands of four pairs at a time on the AVX2 kernel.
    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    fn sum_par_avx2<const STAGE: bool, S, I, P>(
        &self,
        threads: usize,
        len: usize,
        skip1: bool,
        alpha: Fq4,
        stage: Option<StagePtrs>,
        init: I,
        pair: P,
    ) -> ([Fq4; 3], Fq4)
    where
        I: Fn() -> S + Sync,
        P: Fn(&mut S, usize) -> [[Fq4; 4]; 2] + Sync,
    {
        let lo_n = 1usize << self.lo_bits;
        let parts = par_map_range(threads, len.div_ceil(lo_n), |blo, bhi| {
            let mut scratch = init();
            // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
            let mut k = unsafe { avx2::GkrSummandAvx2::new(alpha) };
            let mut g = [Fq4::ZERO; 3];
            let mut es = Fq4::ZERO;
            let mut e4 = [Fq4::ZERO; 4];
            let mut v0s = [[Fq4::ZERO; 4]; 4];
            let mut v1s = [[Fq4::ZERO; 4]; 4];
            for h in blo..bhi {
                let first = h * lo_n;
                let mut ei = Fq4::ZERO;
                let mut lanes = 0;
                for (u, &e) in (first..len.min(first + lo_n)).zip(&self.lo) {
                    let [v0, v1] = pair(&mut scratch, u);
                    if STAGE {
                        if let Some(p) = stage {
                            // SAFETY: `u < len` is unique to block `h`, and `StagePtrs::write` maps
                            // each `u < s2` to disjoint pre-allocated slots in `a` and `b`.
                            unsafe { p.write(u, v0, v1) };
                        }
                    }
                    ei = ei + e;
                    e4[lanes] = e;
                    for j in 0..4 {
                        v0s[j][lanes] = v0[j];
                        v1s[j][lanes] = v1[j];
                    }
                    lanes += 1;
                    if lanes == 4 {
                        // SAFETY: as above.
                        unsafe { k.add4(&e4, &v0s, &v1s, skip1) };
                        lanes = 0;
                    }
                }
                if lanes > 0 {
                    e4[lanes..].fill(Fq4::ZERO);
                    // SAFETY: as above; zero weights cancel stale lanes.
                    unsafe { k.add4(&e4, &v0s, &v1s, skip1) };
                }
                let gi = k.take();
                let eh = self.hi[h];
                es = es + eh * ei;
                for t in 0..3 {
                    g[t] = g[t] + eh * gi[t];
                }
            }
            (g, es)
        });
        parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
            (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
        })
    }

    /// [`Self::sum_par_inner`] with two pairs at a time on the NEON kernel.
    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::too_many_arguments)]
    fn sum_par_neon<const STAGE: bool, S, I, P>(
        &self,
        threads: usize,
        len: usize,
        skip1: bool,
        alpha: Fq4,
        stage: Option<StagePtrs>,
        init: I,
        pair: P,
    ) -> ([Fq4; 3], Fq4)
    where
        I: Fn() -> S + Sync,
        P: Fn(&mut S, usize) -> [[Fq4; 4]; 2] + Sync,
    {
        let lo_n = 1usize << self.lo_bits;
        let parts = par_map_range(threads, len.div_ceil(lo_n), |blo, bhi| {
            let mut scratch = init();
            let mut k = neon::GkrSummand2::new(alpha);
            let mut g = [Fq4::ZERO; 3];
            let mut es = Fq4::ZERO;
            let mut e2 = [Fq4::ZERO; 2];
            let mut v0s = [[Fq4::ZERO; 2]; 4];
            let mut v1s = [[Fq4::ZERO; 2]; 4];
            for h in blo..bhi {
                let first = h * lo_n;
                let mut ei = Fq4::ZERO;
                let mut lanes = 0usize;
                for (u, &e) in (first..len.min(first + lo_n)).zip(&self.lo) {
                    let [v0, v1] = pair(&mut scratch, u);
                    if STAGE {
                        if let Some(p) = stage {
                            // SAFETY: `u < len` is unique to block `h`, and `StagePtrs::write` maps
                            // each `u < s2` to disjoint pre-allocated slots in `a` and `b`.
                            unsafe { p.write(u, v0, v1) };
                        }
                    }
                    ei = ei + e;
                    e2[lanes] = e;
                    for j in 0..4 {
                        v0s[j][lanes] = v0[j];
                        v1s[j][lanes] = v1[j];
                    }
                    lanes += 1;
                    if lanes == 2 {
                        k.add2(&e2, &v0s, &v1s, skip1);
                        lanes = 0;
                    }
                }
                if lanes > 0 {
                    e2[lanes..].fill(Fq4::ZERO);
                    k.add2(&e2, &v0s, &v1s, skip1);
                }
                let gi = k.take();
                let eh = self.hi[h];
                es = es + eh * ei;
                for t in 0..3 {
                    g[t] = g[t] + eh * gi[t];
                }
            }
            (g, es)
        });
        parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
            (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
        })
    }

    /// [`Self::sum_par_inner`] with four pairs at a time on the 16-product lazy ILP kernel.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    fn sum_par_ilp<const STAGE: bool, S, I, P>(
        &self,
        threads: usize,
        len: usize,
        skip1: bool,
        alpha: Fq4,
        stage: Option<StagePtrs>,
        init: I,
        pair: P,
    ) -> ([Fq4; 3], Fq4)
    where
        I: Fn() -> S + Sync,
        P: Fn(&mut S, usize) -> [[Fq4; 4]; 2] + Sync,
    {
        let lo_n = 1usize << self.lo_bits;
        let parts = par_map_range(threads, len.div_ceil(lo_n), |blo, bhi| {
            let mut scratch = init();
            let mut k = ilp::GkrSummandIlp4::new(alpha);
            let mut g = [Fq4::ZERO; 3];
            let mut es = Fq4::ZERO;
            let mut e4 = [Fq4::ZERO; 4];
            let mut v0s = [[Fq4::ZERO; 4]; 4];
            let mut v1s = [[Fq4::ZERO; 4]; 4];
            for h in blo..bhi {
                let first = h * lo_n;
                let mut ei = Fq4::ZERO;
                let mut lanes = 0usize;
                for (u, &e) in (first..len.min(first + lo_n)).zip(&self.lo) {
                    let [v0, v1] = pair(&mut scratch, u);
                    if STAGE {
                        if let Some(p) = stage {
                            // SAFETY: `u < len` is unique to block `h`, and `StagePtrs::write` maps
                            // each `u < s2` to disjoint pre-allocated slots in `a` and `b`.
                            unsafe { p.write(u, v0, v1) };
                        }
                    }
                    ei = ei + e;
                    e4[lanes] = e;
                    v0s[lanes] = v0;
                    v1s[lanes] = v1;
                    lanes += 1;
                    if lanes == 4 {
                        k.add4(&e4, &v0s, &v1s, skip1);
                        lanes = 0;
                    }
                }
                for l in 0..lanes {
                    k.add1(e4[l], v0s[l], v1s[l], skip1);
                }
                let gi = k.take();
                let eh = self.hi[h];
                es = es + eh * ei;
                for t in 0..3 {
                    g[t] = g[t] + eh * gi[t];
                }
            }
            (g, es)
        });
        parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
            (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
        })
    }

    /// [`Self::sum_par_inner`] specialized for unit-numerator pairs (`p_L = p_R = 1` for every
    /// `u < full_pairs`, with at most one non-unit trailing pair `u == full_pairs < len`).
    #[allow(clippy::too_many_arguments)]
    fn sum_par_unit<S, I, P>(
        &self,
        threads: usize,
        len: usize,
        full_pairs: usize,
        skip1: bool,
        alpha: Fq4,
        init: I,
        pair: P,
    ) -> ([Fq4; 3], Fq4)
    where
        I: Fn() -> S + Sync,
        P: Fn(&mut S, usize) -> [[Fq4; 4]; 2] + Sync,
    {
        if alpha.is_zero() {
            return self.sum_par_inner::<false, _, _, _>(threads, len, skip1, alpha, None, init, pair);
        }
        let lo_n = 1usize << self.lo_bits;
        let parts = par_map_range(threads, len.div_ceil(lo_n), |blo, bhi| {
            let mut scratch = init();
            let mut g = [Fq4::ZERO; 3];
            let mut es = Fq4::ZERO;
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            let mut k_ifma = simd_summand().then(|| unsafe { ifma::GkrSummandUnitIfma8::new(alpha) });
            #[cfg(target_arch = "x86_64")]
            let mut k_avx2 = avx2_gkr_enabled().then(|| unsafe { avx2::GkrSummandUnitAvx2::new(alpha) });
            #[cfg(target_arch = "aarch64")]
            let summand_mode = a64_summand_mode();
            #[cfg(target_arch = "aarch64")]
            let mut k_neon = (summand_mode == A64GkrMode::Neon).then(|| neon::GkrSummandUnit2::new(alpha));
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let mut k_ilp = ilp::GkrSummandUnitIlp4::new(alpha);

            for h in blo..bhi {
                let first = h * lo_n;
                let end = len.min(first + lo_n);
                let full_end = end.min(full_pairs);
                let mut ei = Fq4::ZERO;
                let mut gi: [Fq4; 3];

                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if let Some(k) = k_ifma.as_mut() {
                    let mut e8 = [Fq4::ZERO; 8];
                    let mut q0s = [[Fq4::ZERO; 8]; 2];
                    let mut q1s = [[Fq4::ZERO; 8]; 2];
                    let mut lanes = 0usize;
                    for (u, &e) in (first..full_end).zip(&self.lo) {
                        let [v0, v1] = pair(&mut scratch, u);
                        ei = ei + e;
                        e8[lanes] = e;
                        q0s[0][lanes] = v0[2];
                        q0s[1][lanes] = v0[3];
                        q1s[0][lanes] = v1[2];
                        q1s[1][lanes] = v1[3];
                        lanes += 1;
                        if lanes == 8 {
                            // SAFETY: `simd_summand` checked AVX-512 IFMA.
                            unsafe { k.add8(&e8, &q0s, &q1s, skip1) };
                            lanes = 0;
                        }
                    }
                    if lanes > 0 {
                        e8[lanes..].fill(Fq4::ZERO);
                        // SAFETY: zero weights cancel stale lanes.
                        unsafe { k.add8(&e8, &q0s, &q1s, skip1) };
                    }
                    gi = k.take(skip1);
                } else if let Some(k) = k_avx2.as_mut() {
                    let mut e4 = [Fq4::ZERO; 4];
                    let mut q0s = [[Fq4::ZERO; 4]; 2];
                    let mut q1s = [[Fq4::ZERO; 4]; 2];
                    let mut lanes = 0usize;
                    for (u, &e) in (first..full_end).zip(&self.lo) {
                        let [v0, v1] = pair(&mut scratch, u);
                        ei = ei + e;
                        e4[lanes] = e;
                        q0s[0][lanes] = v0[2];
                        q0s[1][lanes] = v0[3];
                        q1s[0][lanes] = v1[2];
                        q1s[1][lanes] = v1[3];
                        lanes += 1;
                        if lanes == 4 {
                            // SAFETY: `avx2_gkr_enabled` checked AVX2.
                            unsafe { k.add4(&e4, &q0s, &q1s, skip1) };
                            lanes = 0;
                        }
                    }
                    if lanes > 0 {
                        e4[lanes..].fill(Fq4::ZERO);
                        // SAFETY: zero weights cancel stale lanes.
                        unsafe { k.add4(&e4, &q0s, &q1s, skip1) };
                    }
                    gi = k.take(skip1);
                } else {
                    let mut e4 = [Fq4::ZERO; 4];
                    let mut p4 = [[Fq4::ZERO; 4]; 4];
                    let mut lanes = 0usize;
                    for (u, &e) in (first..full_end).zip(&self.lo) {
                        let [v0, v1] = pair(&mut scratch, u);
                        ei = ei + e;
                        e4[lanes] = e;
                        p4[lanes] = [v0[2], v0[3], v1[2], v1[3]];
                        lanes += 1;
                        if lanes == 4 {
                            k_ilp.add4(&e4, &p4, skip1);
                            lanes = 0;
                        }
                    }
                    for l in 0..lanes {
                        k_ilp.add1(e4[l], p4[l], skip1);
                    }
                    gi = k_ilp.take(skip1);
                }

                #[cfg(all(
                    target_arch = "x86_64",
                    not(all(
                        not(feature = "no-avx512"),
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))
                ))]
                if let Some(k) = k_avx2.as_mut() {
                    let mut e4 = [Fq4::ZERO; 4];
                    let mut q0s = [[Fq4::ZERO; 4]; 2];
                    let mut q1s = [[Fq4::ZERO; 4]; 2];
                    let mut lanes = 0usize;
                    for (u, &e) in (first..full_end).zip(&self.lo) {
                        let [v0, v1] = pair(&mut scratch, u);
                        ei = ei + e;
                        e4[lanes] = e;
                        q0s[0][lanes] = v0[2];
                        q0s[1][lanes] = v0[3];
                        q1s[0][lanes] = v1[2];
                        q1s[1][lanes] = v1[3];
                        lanes += 1;
                        if lanes == 4 {
                            // SAFETY: `avx2_gkr_enabled` checked AVX2.
                            unsafe { k.add4(&e4, &q0s, &q1s, skip1) };
                            lanes = 0;
                        }
                    }
                    if lanes > 0 {
                        e4[lanes..].fill(Fq4::ZERO);
                        // SAFETY: zero weights cancel stale lanes.
                        unsafe { k.add4(&e4, &q0s, &q1s, skip1) };
                    }
                    gi = k.take(skip1);
                } else {
                    let mut e4 = [Fq4::ZERO; 4];
                    let mut p4 = [[Fq4::ZERO; 4]; 4];
                    let mut lanes = 0usize;
                    for (u, &e) in (first..full_end).zip(&self.lo) {
                        let [v0, v1] = pair(&mut scratch, u);
                        ei = ei + e;
                        e4[lanes] = e;
                        p4[lanes] = [v0[2], v0[3], v1[2], v1[3]];
                        lanes += 1;
                        if lanes == 4 {
                            k_ilp.add4(&e4, &p4, skip1);
                            lanes = 0;
                        }
                    }
                    for l in 0..lanes {
                        k_ilp.add1(e4[l], p4[l], skip1);
                    }
                    gi = k_ilp.take(skip1);
                }

                #[cfg(target_arch = "aarch64")]
                if let Some(k) = k_neon.as_mut() {
                    let mut e2 = [Fq4::ZERO; 2];
                    let mut q0s = [[Fq4::ZERO; 2]; 2];
                    let mut q1s = [[Fq4::ZERO; 2]; 2];
                    let mut lanes = 0usize;
                    for (u, &e) in (first..full_end).zip(&self.lo) {
                        let [v0, v1] = pair(&mut scratch, u);
                        ei = ei + e;
                        e2[lanes] = e;
                        q0s[0][lanes] = v0[2];
                        q0s[1][lanes] = v0[3];
                        q1s[0][lanes] = v1[2];
                        q1s[1][lanes] = v1[3];
                        lanes += 1;
                        if lanes == 2 {
                            k.add2(&e2, &q0s, &q1s, skip1);
                            lanes = 0;
                        }
                    }
                    if lanes > 0 {
                        e2[lanes..].fill(Fq4::ZERO);
                        k.add2(&e2, &q0s, &q1s, skip1);
                    }
                    gi = k.take(skip1);
                } else if summand_mode == A64GkrMode::Ilp {
                    let mut e4 = [Fq4::ZERO; 4];
                    let mut p4 = [[Fq4::ZERO; 4]; 4];
                    let mut lanes = 0usize;
                    for (u, &e) in (first..full_end).zip(&self.lo) {
                        let [v0, v1] = pair(&mut scratch, u);
                        ei = ei + e;
                        e4[lanes] = e;
                        p4[lanes] = [v0[2], v0[3], v1[2], v1[3]];
                        lanes += 1;
                        if lanes == 4 {
                            k_ilp.add4(&e4, &p4, skip1);
                            lanes = 0;
                        }
                    }
                    for l in 0..lanes {
                        k_ilp.add1(e4[l], p4[l], skip1);
                    }
                    gi = k_ilp.take(skip1);
                } else {
                    let inv_a = alpha.inv();
                    let mut acc = [Fq4::ZERO; 3];
                    let mut ep = Fq4::ZERO;
                    for (u, &e) in (first..full_end).zip(&self.lo) {
                        let [v0, v1] = pair(&mut scratch, u);
                        ei = ei + e;
                        ep = ep + e;
                        let a0 = v0[2] + inv_a;
                        let a1 = v0[3] + inv_a;
                        let b0 = v1[2] + inv_a;
                        let b1 = v1[3] + inv_a;
                        acc[0] = acc[0] + e * (a0 * a1);
                        if !skip1 {
                            acc[1] = acc[1] + e * (b0 * b1);
                        }
                        acc[2] = acc[2] + e * ((b0 + b0 - a0) * (b1 + b1 - a1));
                    }
                    let corr = inv_a * ep;
                    gi = [
                        alpha * acc[0] - corr,
                        if skip1 { Fq4::ZERO } else { alpha * acc[1] - corr },
                        alpha * acc[2] - corr,
                    ];
                }

                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                {
                    let inv_a = alpha.inv();
                    let mut acc = [Fq4::ZERO; 3];
                    let mut ep = Fq4::ZERO;
                    for (u, &e) in (first..full_end).zip(&self.lo) {
                        let [v0, v1] = pair(&mut scratch, u);
                        ei = ei + e;
                        ep = ep + e;
                        let a0 = v0[2] + inv_a;
                        let a1 = v0[3] + inv_a;
                        let b0 = v1[2] + inv_a;
                        let b1 = v1[3] + inv_a;
                        acc[0] = acc[0] + e * (a0 * a1);
                        if !skip1 {
                            acc[1] = acc[1] + e * (b0 * b1);
                        }
                        acc[2] = acc[2] + e * ((b0 + b0 - a0) * (b1 + b1 - a1));
                    }
                    let corr = inv_a * ep;
                    gi = [
                        alpha * acc[0] - corr,
                        if skip1 { Fq4::ZERO } else { alpha * acc[1] - corr },
                        alpha * acc[2] - corr,
                    ];
                }

                // Trailing non-unit boundary pair (at most one across the entire layer).
                for u in full_end..end {
                    let e = self.lo[u - first];
                    let [v0, v1] = pair(&mut scratch, u);
                    let v2: [Fq4; 4] = std::array::from_fn(|j| v1[j] + v1[j] - v0[j]);
                    ei = ei + e;
                    gi[0] = gi[0] + summand(alpha, e, v0);
                    if !skip1 {
                        gi[1] = gi[1] + summand(alpha, e, v1);
                    }
                    gi[2] = gi[2] + summand(alpha, e, v2);
                }

                let eh = self.hi[h];
                es = es + eh * ei;
                for t in 0..3 {
                    g[t] = g[t] + eh * gi[t];
                }
            }
            (g, es)
        });
        parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
            (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
        })
    }
}

/// Fold split halves `a[k] = lerp(a[k], b[k], r)` in place over `0..a.len()`.
#[inline]
fn fold_two_in_place(a: &mut [[Fq4; 4]], b: &[[Fq4; 4]], r: Fq4) {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if simd_summand() {
            // SAFETY: `simd_summand` checked AVX-512 IFMA.
            unsafe { ifma::gkr_fold_two_in_place_ifma(a, b, r) };
            return;
        }
        if avx2_gkr_enabled() {
            // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
            unsafe { avx2::gkr_fold_two_in_place_avx2(a, b, r) };
            return;
        }
        ilp::gkr_fold_two_in_place_ilp4(a, b, r);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    match a64_fold_mode() {
        A64GkrMode::Neon => {
            neon::gkr_fold_two_in_place_neon(a, b, r);
            return;
        }
        A64GkrMode::Ilp => {
            ilp::gkr_fold_two_in_place_ilp4(a, b, r);
            return;
        }
        A64GkrMode::Scalar => {}
    }
    #[allow(unreachable_code)]
    for (ak, bk) in a.iter_mut().zip(b) {
        *ak = std::array::from_fn(|j| lerp(ak[j], bk[j], r));
    }
}

/// Fold pairs `first .. first + out.len()` of `src[..n_src]` at `r` (padding an odd tail with [`PAD`]).
#[inline]
fn fold_pairs_range(src: &[[Fq4; 4]], n_src: usize, r: Fq4, first: usize, out: &mut [[Fq4; 4]]) {
    let done = {
        #[cfg(target_arch = "x86_64")]
        {
            let paired = out.len().min((n_src / 2).saturating_sub(first));
            #[cfg(all(
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if simd_summand() {
                // SAFETY: `simd_summand` checked AVX-512 IFMA.
                unsafe {
                    ifma::gkr_fold_pairs_ifma(&src[2 * first..], r, &mut out[..paired]);
                }
            } else if avx2_gkr_enabled() {
                // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
                unsafe {
                    avx2::gkr_fold_pairs_avx2(&src[2 * first..], r, &mut out[..paired]);
                }
            } else {
                ilp::gkr_fold_pairs_ilp4(&src[2 * first..], r, &mut out[..paired]);
            }
            #[cfg(not(all(
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            )))]
            if avx2_gkr_enabled() {
                // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
                unsafe {
                    avx2::gkr_fold_pairs_avx2(&src[2 * first..], r, &mut out[..paired]);
                }
            } else {
                ilp::gkr_fold_pairs_ilp4(&src[2 * first..], r, &mut out[..paired]);
            }
            paired
        }
        #[cfg(target_arch = "aarch64")]
        {
            match a64_fold_mode() {
                A64GkrMode::Neon => {
                    let paired = out.len().min((n_src / 2).saturating_sub(first));
                    neon::gkr_fold_pairs_neon(&src[2 * first..], r, &mut out[..paired]);
                    paired
                }
                A64GkrMode::Ilp => {
                    let paired = out.len().min((n_src / 2).saturating_sub(first));
                    ilp::gkr_fold_pairs_ilp4(&src[2 * first..], r, &mut out[..paired]);
                    paired
                }
                A64GkrMode::Scalar => 0,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            0
        }
    };
    for (k, o) in (first + done..).zip(out[done..].iter_mut()) {
        let b = if 2 * k + 1 < n_src { src[2 * k + 1] } else { PAD };
        *o = std::array::from_fn(|j| lerp(src[2 * k][j], b[j], r));
    }
}

/// Evaluate cubic sum-check summands over `eq_lo.len()` pairs in `elems[..n_elems]`.
#[inline]
fn eval_elems_block(
    elems: &[[Fq4; 4]],
    n_elems: usize,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if simd_summand() {
            // SAFETY: `simd_summand` checked AVX-512 IFMA.
            return unsafe { ifma::eval_block_ifma(elems, n_elems, eq_lo, alpha, skip1) };
        }
        if avx2_gkr_enabled() {
            // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
            return unsafe { avx2::eval_block_avx2(elems, n_elems, eq_lo, alpha, skip1) };
        }
        return ilp::eval_block_ilp4(elems, n_elems, eq_lo, alpha, skip1);
    }
    #[cfg(target_arch = "aarch64")]
    match a64_summand_mode() {
        A64GkrMode::Neon => return neon::eval_block_neon(elems, n_elems, eq_lo, alpha, skip1),
        A64GkrMode::Ilp => return ilp::eval_block_ilp4(elems, n_elems, eq_lo, alpha, skip1),
        A64GkrMode::Scalar => {}
    }
    #[allow(unreachable_code)]
    {
        let mut gi = [Fq4::ZERO; 3];
        let mut ei = Fq4::ZERO;
        for (u, &e) in eq_lo.iter().enumerate() {
            ei = ei + e;
            let v0 = if 2 * u < n_elems { elems[2 * u] } else { PAD };
            let v1 = if 2 * u + 1 < n_elems { elems[2 * u + 1] } else { PAD };
            let v2: [Fq4; 4] = std::array::from_fn(|j| v1[j] + v1[j] - v0[j]);
            gi[0] = gi[0] + summand(alpha, e, v0);
            if !skip1 {
                gi[1] = gi[1] + summand(alpha, e, v1);
            }
            gi[2] = gi[2] + summand(alpha, e, v2);
        }
        (gi, ei)
    }
}

/// Fused multilinear bind + next-round cubic summand evaluation for one `SplitEq` `hi`-block.
#[inline]
#[allow(clippy::too_many_arguments)]
fn bind_and_eval_block(
    src: &[[Fq4; 4]],
    n_src: usize,
    r: Fq4,
    dst_block: &mut [[Fq4; 4]],
    u_base: usize,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if simd_summand() {
            // SAFETY: `simd_summand` checked AVX-512 IFMA.
            return unsafe {
                ifma::gkr_bind_and_eval_block_ifma(src, n_src, r, dst_block, u_base, eq_lo, alpha, skip1)
            };
        }
        if avx2_gkr_enabled() {
            // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
            return unsafe {
                avx2::gkr_bind_and_eval_block_avx2(src, n_src, r, dst_block, u_base, eq_lo, alpha, skip1)
            };
        }
        return ilp::gkr_bind_and_eval_block_ilp4(src, n_src, r, dst_block, u_base, eq_lo, alpha, skip1);
    }
    #[cfg(target_arch = "aarch64")]
    match (a64_fold_mode(), a64_summand_mode()) {
        (A64GkrMode::Neon, A64GkrMode::Neon) => {
            return neon::gkr_bind_and_eval_block_neon(
                src, n_src, r, dst_block, u_base, eq_lo, alpha, skip1,
            );
        }
        (A64GkrMode::Ilp, A64GkrMode::Ilp) => {
            return ilp::gkr_bind_and_eval_block_ilp4(
                src, n_src, r, dst_block, u_base, eq_lo, alpha, skip1,
            );
        }
        _ => {}
    }
    #[allow(unreachable_code)]
    {
        fold_pairs_range(src, n_src, r, 2 * u_base, dst_block);
        eval_elems_block(dst_block, dst_block.len(), eq_lo, alpha, skip1)
    }
}

/// Fused in-place split-half fold + round summand evaluation for one `SplitEq` `hi`-block.
#[inline]
fn fold_two_and_eval_block(
    a: &mut [[Fq4; 4]],
    b: &[[Fq4; 4]],
    r: Fq4,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if simd_summand() {
            // SAFETY: `simd_summand` checked AVX-512 IFMA.
            return unsafe {
                ifma::gkr_fold_two_and_eval_block_ifma(a, b, r, eq_lo, alpha, skip1)
            };
        }
        if avx2_gkr_enabled() {
            // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
            return unsafe {
                avx2::gkr_fold_two_and_eval_block_avx2(a, b, r, eq_lo, alpha, skip1)
            };
        }
        return ilp::gkr_fold_two_and_eval_block_ilp4(a, b, r, eq_lo, alpha, skip1);
    }
    #[cfg(target_arch = "aarch64")]
    match (a64_fold_mode(), a64_summand_mode()) {
        (A64GkrMode::Neon, A64GkrMode::Neon) => {
            return neon::gkr_fold_two_and_eval_block_neon(a, b, r, eq_lo, alpha, skip1);
        }
        (A64GkrMode::Ilp, A64GkrMode::Ilp) => {
            return ilp::gkr_fold_two_and_eval_block_ilp4(a, b, r, eq_lo, alpha, skip1);
        }
        _ => {}
    }
    #[allow(unreachable_code)]
    {
        fold_two_in_place(a, b, r);
        eval_elems_block(a, a.len(), eq_lo, alpha, skip1)
    }
}

/// Evaluate unit-numerator pair-packed `[q_L0, q_R0, q_L1, q_R1]` entries weighted by `eq_lo`.
#[inline]
fn eval_unit_pairs(
    pairs_buf: &[[Fq4; 4]],
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    if alpha.is_zero() {
        let mut gi = [Fq4::ZERO; 3];
        let mut ei = Fq4::ZERO;
        for (&p, &e) in pairs_buf.iter().zip(eq_lo) {
            ei = ei + e;
            let s0 = p[0] + p[1];
            let s1 = p[2] + p[3];
            gi[0] = gi[0] + e * s0;
            if !skip1 {
                gi[1] = gi[1] + e * s1;
            }
            gi[2] = gi[2] + e * (s1 + s1 - s0);
        }
        return (gi, ei);
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if simd_summand() {
            // SAFETY: `simd_summand` checked AVX-512 IFMA.
            return unsafe { ifma::eval_unit_pairs_ifma(pairs_buf, eq_lo, alpha, skip1) };
        }
        if avx2_gkr_enabled() {
            // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
            return unsafe { avx2::eval_unit_pairs_avx2(pairs_buf, eq_lo, alpha, skip1) };
        }
        return ilp::eval_unit_pairs_ilp4(pairs_buf, eq_lo, alpha, skip1);
    }
    #[cfg(target_arch = "aarch64")]
    match a64_summand_mode() {
        A64GkrMode::Neon => return neon::eval_unit_pairs_neon(pairs_buf, eq_lo, alpha, skip1),
        A64GkrMode::Ilp => return ilp::eval_unit_pairs_ilp4(pairs_buf, eq_lo, alpha, skip1),
        A64GkrMode::Scalar => {}
    }
    #[allow(unreachable_code)]
    {
        let inv_a = alpha.inv();
        let mut acc = [Fq4::ZERO; 3];
        let mut ei = Fq4::ZERO;
        for (&p, &e) in pairs_buf.iter().zip(eq_lo) {
            ei = ei + e;
            let a0 = p[0] + inv_a;
            let a1 = p[1] + inv_a;
            let b0 = p[2] + inv_a;
            let b1 = p[3] + inv_a;
            acc[0] = acc[0] + e * (a0 * a1);
            if !skip1 {
                acc[1] = acc[1] + e * (b0 * b1);
            }
            acc[2] = acc[2] + e * ((b0 + b0 - a0) * (b1 + b1 - a1));
        }
        let corr = inv_a * ei;
        let gi = [
            alpha * acc[0] - corr,
            if skip1 { Fq4::ZERO } else { alpha * acc[1] - corr },
            alpha * acc[2] - corr,
        ];
        (gi, ei)
    }
}

/// Bind pair-packed unit-numerator entries `src[2*u], src[2*u+1]` into `out[u]`.
#[inline]
fn fold_unit_pairs_range(src: &[[Fq4; 4]], r: Fq4, out: &mut [[Fq4; 4]]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if simd_summand() {
            // SAFETY: `simd_summand` checked AVX-512 IFMA.
            unsafe { ifma::gkr_fold_unit_pairs_ifma(src, r, out) };
            return;
        }
        if avx2_gkr_enabled() {
            // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
            unsafe { avx2::gkr_fold_unit_pairs_avx2(src, r, out) };
            return;
        }
        ilp::gkr_fold_unit_pairs_ilp4(src, r, out);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    match a64_fold_mode() {
        A64GkrMode::Neon => {
            neon::gkr_fold_unit_pairs_neon(src, r, out);
            return;
        }
        A64GkrMode::Ilp => {
            ilp::gkr_fold_unit_pairs_ilp4(src, r, out);
            return;
        }
        A64GkrMode::Scalar => {}
    }
    #[allow(unreachable_code)]
    for (u, dst) in out.iter_mut().enumerate() {
        let s0 = src[2 * u];
        let s1 = src[2 * u + 1];
        *dst = [
            lerp(s0[0], s0[2], r),
            lerp(s0[1], s0[3], r),
            lerp(s1[0], s1[2], r),
            lerp(s1[1], s1[3], r),
        ];
    }
}

/// Fused bind + unit-numerator summand evaluation on pair-packed `[q_L0, q_R0, q_L1, q_R1]` arrays.
#[inline]
#[allow(clippy::too_many_arguments)]
fn bind_and_eval_unit_pairs(
    src: &[[Fq4; 4]],
    r: Fq4,
    dst_block: &mut [[Fq4; 4]],
    u_base: usize,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    if alpha.is_zero() {
        fold_unit_pairs_range(&src[2 * u_base..], r, &mut dst_block[..eq_lo.len()]);
        return eval_unit_pairs(&dst_block[..eq_lo.len()], eq_lo, alpha, skip1);
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if simd_summand() {
            // SAFETY: `simd_summand` checked AVX-512 IFMA.
            return unsafe {
                ifma::gkr_bind_and_eval_unit_pairs_ifma(src, r, dst_block, u_base, eq_lo, alpha, skip1)
            };
        }
        if avx2_gkr_enabled() {
            // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
            return unsafe {
                avx2::gkr_bind_and_eval_unit_pairs_avx2(src, r, dst_block, u_base, eq_lo, alpha, skip1)
            };
        }
        return ilp::gkr_bind_and_eval_unit_pairs_ilp4(src, r, dst_block, u_base, eq_lo, alpha, skip1);
    }
    #[cfg(target_arch = "aarch64")]
    match (a64_fold_mode(), a64_summand_mode()) {
        (A64GkrMode::Neon, A64GkrMode::Neon) => {
            return neon::gkr_bind_and_eval_unit_pairs_neon(
                src, r, dst_block, u_base, eq_lo, alpha, skip1,
            );
        }
        (A64GkrMode::Ilp, A64GkrMode::Ilp) => {
            return ilp::gkr_bind_and_eval_unit_pairs_ilp4(
                src, r, dst_block, u_base, eq_lo, alpha, skip1,
            );
        }
        _ => {}
    }
    #[allow(unreachable_code)]
    {
        fold_unit_pairs_range(&src[2 * u_base..], r, &mut dst_block[..eq_lo.len()]);
        eval_unit_pairs(&dst_block[..eq_lo.len()], eq_lo, alpha, skip1)
    }
}

/// Reusable `[Fq4; 4]` buffer tracking the high-water count `init` (`<= vec.capacity()`) of slots
/// that have already been initialized in `vec`'s backing allocation.
///
/// Because `[Fq4; 4]` is `Copy` (no `Drop`), clearing or shortening `vec` without reallocating
/// leaves `0..init` initialized, allowing subsequent layers and binds to reuse faulted pages
/// directly without `mmap`/`munmap` churn or redundant zero-fills.
#[derive(Default)]
struct ReusableVec {
    vec: Vec<[Fq4; 4]>,
    init: usize,
}

impl ReusableVec {
    fn fill_par<W: Fn(usize, &mut [std::mem::MaybeUninit<[Fq4; 4]>]) + Sync>(
        &mut self,
        threads: usize,
        len: usize,
        fill: W,
    ) {
        if self.vec.capacity() < len {
            self.vec = Vec::new();
            self.init = 0;
            self.vec = par_collect(threads, len, fill);
            self.init = len;
            return;
        }
        self.vec.clear();
        if len > 0 {
            let chunk = len.div_ceil(threads.max(1) * 8).max(256);
            crate::pool::par_chunks_mut(
                threads,
                &mut self.vec.spare_capacity_mut()[..len],
                chunk,
                |c, out| fill(c * chunk, out),
            );
            // SAFETY: `self.vec.capacity() >= len` and `par_chunks_mut` covered `0..len`, where
            // `fill` initialized every element.
            unsafe { self.vec.set_len(len) };
            self.init = self.init.max(len);
        }
    }

    fn prepare_stage_ptr(&mut self, len: usize) -> *mut [Fq4; 4] {
        self.vec.clear();
        if self.vec.capacity() < len {
            self.vec = Vec::new();
            self.init = 0;
            self.vec = Vec::with_capacity(len);
        }
        self.vec.as_mut_ptr()
    }

    fn prepare_disjoint_mut(&mut self, len: usize) -> (DisjointPtr, usize) {
        let ptr = self.prepare_stage_ptr(len);
        (DisjointPtr(ptr), self.init)
    }

    /// Mark `0..len` initialized after every index `u < len` was written via the pointer from
    /// [`Self::prepare_stage_ptr`].
    unsafe fn finish_stage(&mut self, len: usize) {
        debug_assert!(len <= self.vec.capacity());
        self.vec.set_len(len);
        self.init = self.init.max(len);
    }

    fn clear_and_free(&mut self) {
        self.vec = Vec::new();
        self.init = 0;
    }
}

/// Pair of reusable `O(2^cap_log)` buffers shared across the layers of one tree proof.
#[derive(Default)]
pub(super) struct LayerBufs {
    a: ReusableVec,
    b: ReusableVec,
}

impl LayerBufs {
    /// Orient `(a, b)` before a layer whose materialized array needs at most `max_a` entries:
    /// if either buffer already fits `max_a`, place the larger one in `a` so neither reallocates;
    /// otherwise place the smaller one in `a` so `a` grows to `max_a` while `b` retains the
    /// previous layer's `max_a / 2` allocation for `bind_arrays` and capped staging.
    fn prepare_for_layer(&mut self, max_a: usize) {
        let (ca, cb) = (self.a.vec.capacity(), self.b.vec.capacity());
        if ca >= max_a || cb >= max_a {
            if ca < cb {
                core::mem::swap(&mut self.a, &mut self.b);
            }
        } else if ca > cb {
            core::mem::swap(&mut self.a, &mut self.b);
        }
    }

    #[cfg(test)]
    pub(super) fn capacities(&self) -> (usize, usize) {
        (self.a.vec.capacity(), self.b.vec.capacity())
    }
}

/// Partition of `0..len` staged by the last streamed round under the `2^cap_log` buffer ceiling:
/// - `u in 0..s1`: `v0` in `a[u]`, `v1` in `b[u]`
/// - `u in s1..s2`: `v0` in `a[u]`, `v1` in `a[s2 + (u - s1)]`
/// - `u in s2..len`: unstaged tail materialized on the fly once `r_{S-1}` is bound
#[derive(Clone, Copy, Debug)]
struct StagedState {
    len: usize,
    s1: usize,
    s2: usize,
}

/// Reusable per-worker scratch buffers for `MaterializeCtx` calls across `hi`-blocks.
#[allow(dead_code)]
#[derive(Default)]
struct MaterializeScratch {
    vals_buf: Vec<std::mem::MaybeUninit<Fraction>>,
    leaf_vals: Vec<[Fq4; 4]>,
    key_tail: Vec<u32>,
}

/// Prepared weights and dispatch state for materializing `[Fq4; 4]` blocks at `(level, rs)`.
struct MaterializeCtx<'t, 'a> {
    tree: &'t StreamTree<'a>,
    level: usize,
    s: usize,
    block: usize,
    rs: Vec<Fq4>,
    eqr: Vec<Fq4>,
    pw: Option<PolyWeights>,
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    lw_ifma: Option<ifma::LeafWeightsIfma>,
    #[cfg(target_arch = "x86_64")]
    lw_avx2: Option<avx2::LeafWeightsAvx2>,
    #[cfg(target_arch = "aarch64")]
    lw_neon: Option<neon::LeafWeightsNeon>,
    #[cfg(target_arch = "aarch64")]
    leaf_ilp: bool,
    #[cfg(target_arch = "aarch64")]
    pwn_neon: Option<neon::PolyWeightsNeon>,
    #[cfg(target_arch = "aarch64")]
    use_pw_ilp: bool,
}

impl<'t, 'a> MaterializeCtx<'t, 'a> {
    fn new(tree: &'t StreamTree<'a>, level: usize, rs: &[Fq4]) -> Self {
        let s = rs.len();
        let block = 2usize << s;
        let eqr = eq_table(rs);
        let pw = tree.poly_weights(level, &eqr);
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        let lw_ifma = (level <= 1
            && block <= 64
            && level < tree.j0
            && tree.glimbs.is_some()
            && tree.leaves.is_some())
        .then(|| {
            // SAFETY: `glimbs.is_some()` checked AVX-512 IFMA.
            unsafe { ifma::LeafWeightsIfma::new(&eqr, tree.leaves.as_ref().unwrap().gamma) }
        });
        #[cfg(target_arch = "x86_64")]
        let lw_avx2 = (level <= 1
            && block <= 64
            && level < tree.j0
            && tree.glimbs_avx2.is_some()
            && tree.leaves.is_some())
        .then(|| {
            // SAFETY: `glimbs_avx2.is_some()` checked AVX2.
            unsafe { avx2::LeafWeightsAvx2::new(&eqr, tree.leaves.as_ref().unwrap().gamma) }
        });
        #[cfg(target_arch = "aarch64")]
        let leaf_mode = a64_leaf_mode();
        #[cfg(target_arch = "aarch64")]
        let poly_mode = a64_poly_mode();
        #[cfg(target_arch = "aarch64")]
        let lw_neon = (leaf_mode == A64GkrMode::Neon
            && level <= 1
            && (level == 0 || tree.poly)
            && eqr.len() <= 128
            && level < tree.j0
            && tree.leaves.is_some())
        .then(|| neon::LeafWeightsNeon::new(&eqr, tree.leaves.as_ref().unwrap().gamma));
        #[cfg(target_arch = "aarch64")]
        let leaf_ilp = leaf_mode == A64GkrMode::Ilp
            && level <= 1
            && (level == 0 || tree.poly)
            && eqr.len() <= 128
            && level < tree.j0
            && tree.leaves.is_some();
        #[cfg(target_arch = "aarch64")]
        let pwn_neon = (poly_mode == A64GkrMode::Neon)
            .then(|| pw.as_ref().and_then(neon::PolyWeightsNeon::from_poly_weights))
            .flatten();
        #[cfg(target_arch = "aarch64")]
        let use_pw_ilp = poly_mode == A64GkrMode::Ilp && pw.is_some();
        Self {
            tree,
            level,
            s,
            block,
            rs: rs.to_vec(),
            eqr,
            pw,
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            lw_ifma,
            #[cfg(target_arch = "x86_64")]
            lw_avx2,
            #[cfg(target_arch = "aarch64")]
            lw_neon,
            #[cfg(target_arch = "aarch64")]
            leaf_ilp,
            #[cfg(target_arch = "aarch64")]
            pwn_neon,
            #[cfg(target_arch = "aarch64")]
            use_pw_ilp,
        }
    }

    fn fill_range(&self, lo: usize, out: &mut [std::mem::MaybeUninit<[Fq4; 4]>]) {
        let mut sc = MaterializeScratch::default();
        self.fill_range_with_scratch(lo, out, &mut sc);
    }

    fn fill_range_with_scratch(
        &self,
        lo: usize,
        out: &mut [std::mem::MaybeUninit<[Fq4; 4]>],
        sc: &mut MaterializeScratch,
    ) {
        if out.is_empty() {
            return;
        }
        if self.level >= self.tree.j0 {
            let s_guard = self.tree.stored[self.level - self.tree.j0].read().unwrap();
            let slen = s_guard.len();
            if self.s == 0 {
                let first_ch = lo * 2;
                let full_pairs = (slen.saturating_sub(first_ch) / 2).min(out.len());
                for (k, o) in out[..full_pairs].iter_mut().enumerate() {
                    let f0 = s_guard[first_ch + 2 * k];
                    let f1 = s_guard[first_ch + 2 * k + 1];
                    o.write([f0.numerator, f1.numerator, f0.denominator, f1.denominator]);
                }
                for (k, o) in out[full_pairs..].iter_mut().enumerate() {
                    let base = first_ch + 2 * (full_pairs + k);
                    let f0 = if base < slen { s_guard[base] } else { Fraction::ZERO };
                    let f1 = if base + 1 < slen { s_guard[base + 1] } else { Fraction::ZERO };
                    o.write([f0.numerator, f1.numerator, f0.denominator, f1.denominator]);
                }
                return;
            }
            let first_ch = lo * self.block;
            let full_blks = (slen.saturating_sub(first_ch) / self.block).min(out.len());
            if full_blks > 0 {
                fill_block_sums_slice(
                    &s_guard[first_ch..first_ch + full_blks * self.block],
                    self.block,
                    &self.rs,
                    &self.eqr,
                    &mut out[..full_blks],
                );
            }
            if full_blks < out.len() {
                let mut ch = vec![Fraction::ZERO; self.block];
                for (k, o) in out[full_blks..].iter_mut().enumerate() {
                    let base = first_ch + (full_blks + k) * self.block;
                    let copy = self.block.min(slen.saturating_sub(base));
                    ch[..copy].copy_from_slice(&s_guard[base..base + copy]);
                    ch[copy..].fill(Fraction::ZERO);
                    o.write(block_sums(&ch, &self.eqr));
                }
            }
            return;
        }
        if self.level + 1 == self.tree.j0 {
            let sub_guard = self.tree.sub_half.read().unwrap();
            let cached = sub_guard.len();
            let first_ch = lo * self.block;
            if first_ch < cached {
                let full_cached_out = ((cached - first_ch) / self.block).min(out.len());
                if full_cached_out > 0 {
                    if self.s == 0 {
                        for (k, o) in out[..full_cached_out].iter_mut().enumerate() {
                            let ch = &sub_guard[first_ch + k * 2..first_ch + (k + 1) * 2];
                            o.write([ch[0].numerator, ch[1].numerator, ch[0].denominator, ch[1].denominator]);
                        }
                    } else {
                        fill_block_sums_slice(
                            &sub_guard[first_ch..first_ch + full_cached_out * self.block],
                            self.block,
                            &self.rs,
                            &self.eqr,
                            &mut out[..full_cached_out],
                        );
                    }
                }
                drop(sub_guard);
                if full_cached_out == out.len() {
                    return;
                }
                self.fill_range_uncached(lo + full_cached_out, &mut out[full_cached_out..], sc);
                return;
            }
        }
        self.fill_range_uncached(lo, out, sc);
    }

    fn fill_range_uncached(
        &self,
        lo: usize,
        out: &mut [std::mem::MaybeUninit<[Fq4; 4]>],
        #[allow(unused_variables)] sc: &mut MaterializeScratch,
    ) {
        if out.is_empty() {
            return;
        }
        #[allow(unused_variables)]
        let (tree, level, s, block, eqr) = (self.tree, self.level, self.s, self.block, &self.eqr);
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if let Some(lw) = self.lw_ifma.as_ref() {
            let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
            let (first, end) = ((lo * block) << level, ((lo + out.len()) * block) << level);
            if leaves.plain(first, end) {
                leaf_sums_ifma_into(
                    &leaves.keys[first..end],
                    level,
                    lw,
                    tree.small_x,
                    &mut sc.leaf_vals,
                    &mut sc.key_tail,
                );
                for (o, &v) in out.iter_mut().zip(sc.leaf_vals.iter()) {
                    o.write(v);
                }
                return;
            }
        }
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if (2..=5).contains(&level) && s <= if level == 2 { 3 } else { 2 } && level < tree.j0 {
            if let Some(gl) = tree.glimbs.as_ref() {
                let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
                let (first, end) = ((lo * block) << level, ((lo + out.len()) * block) << level);
                if leaves.plain(first, end) {
                    let step = (NODE_SCRATCH / block).max(1);
                    let need = step * block;
                    if sc.vals_buf.len() < need {
                        sc.vals_buf = crate::pool::alloc_uninit_vec::<Fraction>(need);
                    }
                    for (g, outs) in out.chunks_mut(step).enumerate() {
                        let f0 = first + ((g * step * block) << level);
                        let n_vals = outs.len() * block;
                        // SAFETY: `glimbs` was constructed after checking AVX-512 IFMA.
                        unsafe {
                            ifma::node_values_ifma_into(
                                &leaves.keys[f0..f0 + (n_vals << level)],
                                level,
                                gl,
                                &mut sc.vals_buf[..n_vals],
                            );
                        }
                        // SAFETY: `node_values_ifma_into` initialized `sc.vals_buf[..n_vals]`.
                        let vals = unsafe {
                            std::slice::from_raw_parts(
                                sc.vals_buf.as_ptr() as *const Fraction,
                                n_vals,
                            )
                        };
                        if s == 0 {
                            for (k, o) in outs.iter_mut().enumerate() {
                                let ch = &vals[k * 2..k * 2 + 2];
                                o.write([ch[0].numerator, ch[1].numerator, ch[0].denominator, ch[1].denominator]);
                            }
                        } else {
                            fill_block_sums_slice(vals, block, &self.rs, eqr, outs);
                        }
                    }
                    return;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(lw) = self.lw_avx2.as_ref() {
            let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
            let (first, end) = ((lo * block) << level, ((lo + out.len()) * block) << level);
            if leaves.plain(first, end) {
                leaf_sums_avx2_into(
                    &leaves.keys[first..end],
                    level,
                    lw,
                    tree.small_x,
                    &mut sc.leaf_vals,
                    &mut sc.key_tail,
                );
                for (o, &v) in out.iter_mut().zip(sc.leaf_vals.iter()) {
                    o.write(v);
                }
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if (2..=5).contains(&level) && s <= if level == 2 { 3 } else { 2 } && level < tree.j0 {
            if let Some(gl) = tree.glimbs_avx2.as_ref() {
                let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
                let (first, end) = ((lo * block) << level, ((lo + out.len()) * block) << level);
                if leaves.plain(first, end) {
                    let step = (NODE_SCRATCH / block).max(1);
                    let need = step * block;
                    if sc.vals_buf.len() < need {
                        sc.vals_buf = crate::pool::alloc_uninit_vec::<Fraction>(need);
                    }
                    for (g, outs) in out.chunks_mut(step).enumerate() {
                        let f0 = first + ((g * step * block) << level);
                        let n_vals = outs.len() * block;
                        // SAFETY: `glimbs_avx2` was constructed after checking AVX2 + BMI2 + ADX.
                        unsafe {
                            avx2::node_values_avx2_into(
                                &leaves.keys[f0..f0 + (n_vals << level)],
                                level,
                                gl,
                                &mut sc.vals_buf[..n_vals],
                            );
                        }
                        // SAFETY: `node_values_avx2_into` initialized `sc.vals_buf[..n_vals]`.
                        let vals = unsafe {
                            std::slice::from_raw_parts(
                                sc.vals_buf.as_ptr() as *const Fraction,
                                n_vals,
                            )
                        };
                        if s == 0 {
                            for (k, o) in outs.iter_mut().enumerate() {
                                let ch = &vals[k * 2..k * 2 + 2];
                                o.write([ch[0].numerator, ch[1].numerator, ch[0].denominator, ch[1].denominator]);
                            }
                        } else {
                            fill_block_sums_slice(vals, block, &self.rs, eqr, outs);
                        }
                    }
                    return;
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        if (2..=5).contains(&level) && s <= if level == 2 { 3 } else { 2 } && level < tree.j0 {
            if let Some(gl) = tree.glimbs_neon.as_ref() {
                let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
                let (first, end) = ((lo * block) << level, ((lo + out.len()) * block) << level);
                if leaves.plain(first, end) {
                    let step = (NODE_SCRATCH / block).max(1);
                    let mut vals_buf = crate::pool::alloc_uninit_vec::<Fraction>(step * block);
                    for (g, outs) in out.chunks_mut(step).enumerate() {
                        let f0 = first + ((g * step * block) << level);
                        let n_vals = outs.len() * block;
                        neon::node_values_neon_into(
                            &leaves.keys[f0..f0 + (n_vals << level)],
                            level,
                            gl,
                            &mut vals_buf[..n_vals],
                        );
                        // SAFETY: `node_values_neon_into` initialized `vals_buf[..n_vals]`.
                        let vals = unsafe {
                            std::slice::from_raw_parts(
                                vals_buf.as_ptr() as *const Fraction,
                                n_vals,
                            )
                        };
                        for (k, o) in outs.iter_mut().enumerate() {
                            let ch = &vals[k * block..(k + 1) * block];
                            o.write(if s == 0 {
                                [ch[0].numerator, ch[1].numerator, ch[0].denominator, ch[1].denominator]
                            } else {
                                block_sums(ch, eqr)
                            });
                        }
                    }
                    return;
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        if tree.node_ilp && (2..=5).contains(&level) && s <= if level == 2 { 3 } else { 2 } && level < tree.j0 {
            let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
            let (first, end) = ((lo * block) << level, ((lo + out.len()) * block) << level);
            if leaves.plain(first, end) {
                let step = (NODE_SCRATCH / block).max(1);
                for (g, outs) in out.chunks_mut(step).enumerate() {
                    let f0 = first + ((g * step * block) << level);
                    let vals = ilp::node_values_ilp4(
                        &leaves.keys[f0..f0 + ((outs.len() * block) << level)],
                        level,
                        &tree.gp,
                    );
                    for (k, o) in outs.iter_mut().enumerate() {
                        let ch = &vals[k * block..(k + 1) * block];
                        o.write(if s == 0 {
                            [ch[0].numerator, ch[1].numerator, ch[0].denominator, ch[1].denominator]
                        } else {
                            block_sums(ch, eqr)
                        });
                    }
                }
                return;
            }
        }
        let mut ch = vec![Fraction::ZERO; block];
        let mut scratch = Vec::new();
        for (k, o) in (lo..).zip(out.iter_mut()) {
            #[cfg(target_arch = "aarch64")]
            {
                let first_ch = k * block;
                if let Some(leaves) = tree.leaves.as_ref().filter(|_| level < tree.j0) {
                    let (kl, kh) = (first_ch << level, (first_ch + block) << level);
                    if leaves.plain(kl, kh) {
                        if let Some(lw) = self.lw_neon.as_ref() {
                            o.write(if level == 0 {
                                neon::leaf_block_neon(&leaves.keys[kl..kh], lw)
                            } else {
                                neon::level1_block_neon(&leaves.keys[kl..kh], lw)
                            });
                            continue;
                        }
                        if self.leaf_ilp {
                            o.write(ilp::fast_block_ilp2(&leaves.keys[kl..kh], level, eqr, leaves.gamma));
                            continue;
                        }
                        if let Some(pwn) = self.pwn_neon.as_ref() {
                            o.write(neon::poly_block_neon(leaves.keys, first_ch, pwn));
                            continue;
                        }
                        if self.use_pw_ilp {
                            o.write(ilp::poly_block_ilp2(leaves.keys, first_ch, self.pw.as_ref().unwrap()));
                            continue;
                        }
                    }
                }
            }
            o.write(tree.fast_block(level, k * block, eqr, self.pw.as_ref()).unwrap_or_else(|| {
                tree.nodes(level, k * block, &mut ch, &mut scratch);
                block_sums(&ch, eqr)
            }));
        }
    }

    /// Fill pair-packed unit-numerator entries `out[0..]` corresponding to pair indices
    /// `u_lo .. u_lo + out.len()` (covering full entries `2*u` and `2*u + 1 < full` at `level == 0`).
    fn fill_unit_pairs(
        &self,
        u_lo: usize,
        full: usize,
        out: &mut [std::mem::MaybeUninit<[Fq4; 4]>],
    ) {
        let mut sc = MaterializeScratch::default();
        self.fill_unit_pairs_with_scratch(u_lo, full, out, &mut sc);
    }

    fn fill_unit_pairs_with_scratch(
        &self,
        u_lo: usize,
        full: usize,
        out: &mut [std::mem::MaybeUninit<[Fq4; 4]>],
        sc: &mut MaterializeScratch,
    ) {
        if out.is_empty() {
            return;
        }
        debug_assert_eq!(self.level, 0);
        const CHUNK_PAIRS: usize = 128;
        let mut tmp = [std::mem::MaybeUninit::<[Fq4; 4]>::uninit(); 2 * CHUNK_PAIRS];
        let mut off = 0usize;
        while off < out.len() {
            let pairs_cnt = (out.len() - off).min(CHUNK_PAIRS);
            let elem_lo = 2 * (u_lo + off);
            let elem_hi = (2 * (u_lo + off + pairs_cnt)).min(full);
            let n_elems = elem_hi - elem_lo;
            self.fill_range_with_scratch(elem_lo, &mut tmp[..n_elems], sc);
            // SAFETY: `fill_range_with_scratch` initialized `tmp[..n_elems]`.
            let elems = unsafe {
                std::slice::from_raw_parts(tmp.as_ptr() as *const [Fq4; 4], n_elems)
            };
            for idx in 0..pairs_cnt {
                let e0 = elems[2 * idx];
                if 2 * idx + 1 < n_elems {
                    let e1 = elems[2 * idx + 1];
                    out[off + idx].write([e0[2], e0[3], e1[2], e1[3]]);
                } else {
                    out[off + idx].write([e0[2], e0[3], Fq4::ONE, Fq4::ONE]);
                }
            }
            off += pairs_cnt;
        }
    }
}

/// Sum-check state of one layer: parent point `z` (`d` coordinates), children at `level`.
///
/// Only the real prefix of the arrays is kept: a pair whose children all lie past the last real
/// leaf has `p_L = p_R = 0`, `q_L = q_R = 1` at every bound point, so its contribution is
/// `alpha * eq`, and the `eq` mass of the padding region is `1 - sum_{real} eq`.
pub(super) struct LayerProver<'t, 'a> {
    tree: &'t StreamTree<'a>,
    level: usize,
    z: Vec<Fq4>,
    cap_log: usize,
    stream_rounds: usize,
    rs: Vec<Fq4>,
    /// `prod_{l < rs.len()} eq(z_l, r_l)`.
    scale: Fq4,
    bufs: LayerBufs,
    /// Whether `bufs.a` holds the materialized folded prefix for the current `rs`.
    materialized: bool,
    /// Whether this layer is `level == 0` of an image tree (unit leaf numerators `p_L = p_R = 1`
    /// on all full real blocks).
    unit_num: bool,
    /// Whether `bufs.a` currently uses pair-packed `[q_L0, q_R0, q_L1, q_R1]` storage for
    /// `0..unit_full` plus the optional single `unit_boundary` entry.
    unit_packed: bool,
    /// Number of full unit-numerator entries packed into `bufs.a[..unit_full.div_ceil(2)]`.
    unit_full: usize,
    /// Single optional partial boundary entry at index `unit_full` when `unit_packed` is active.
    unit_boundary: Option<[Fq4; 4]>,
    /// Staged `[v0, v1]` layout written into `(bufs.a, bufs.b)` by the last streamed round.
    staged: Option<StagedState>,
    /// Layer combiner `alpha` recorded on the first `round` call so `bind` fuses next-round evaluation.
    alpha: Option<Fq4>,
    /// `(g, e_real)` pre-accumulated during a fused materialization or bind pass for the upcoming round.
    cached_round: Option<([Fq4; 3], Fq4)>,
    /// Whether the last streamed round stages `[v0, v1]` pairs for single-pass materialization.
    pub(super) fuse: bool,
    threads: usize,
    /// Seconds in stream rounds, materialization, materialized rounds and binds (profile only).
    prof: std::cell::Cell<[f64; 4]>,
}

/// Padding entries of `[p_L, p_R, q_L, q_R]`.
pub(super) const PAD: [Fq4; 4] = [Fq4::ZERO, Fq4::ZERO, Fq4::ONE, Fq4::ONE];

impl<'t, 'a> LayerProver<'t, 'a> {
    #[cfg(test)]
    pub(super) fn new(tree: &'t StreamTree<'a>, z: &[Fq4], cap_log: usize, threads: usize) -> Self {
        Self::with_bufs(tree, z, cap_log, threads, LayerBufs::default())
    }

    pub(super) fn with_bufs(
        tree: &'t StreamTree<'a>,
        z: &[Fq4],
        cap_log: usize,
        threads: usize,
        mut bufs: LayerBufs,
    ) -> Self {
        let d = z.len();
        let level = tree.vars - d - 1;
        let unit_num = level == 0 && tree.leaves.is_some();
        // Pair-packed unit-numerator storage halves `[Fq4; 4]` entries per block, so raising the
        // level-0 cap by 1 reuses the exact buffer size already allocated by levels 1..3 (zero
        // added peak RSS) while dropping one full streaming key pass.
        let eff_cap = if unit_num { cap_log + 1 } else { cap_log };
        let stream_rounds = if level >= tree.j0 { 0 } else { d.saturating_sub(eff_cap) };
        let max_a = tree.real.div_ceil(2usize << (level + stream_rounds));
        let prepare_a = if unit_num { max_a.div_ceil(2) } else { max_a };
        bufs.prepare_for_layer(prepare_a);
        let min_fuse_level = {
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            {
                if simd_summand() || avx2_gkr_enabled() { 2 } else { 1 }
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(all(
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))
            ))]
            {
                if avx2_gkr_enabled() { 2 } else { 1 }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                1
            }
        };
        let r0_poly_applies = stream_rounds == 1 && level <= 1 && tree.poly;
        let fuse = stream_rounds > 0 && level >= min_fuse_level && !r0_poly_applies;
        Self {
            tree,
            level,
            z: z.to_vec(),
            cap_log,
            stream_rounds,
            rs: Vec::new(),
            scale: Fq4::ONE,
            bufs,
            materialized: false,
            unit_num,
            unit_packed: false,
            unit_full: 0,
            unit_boundary: None,
            staged: None,
            alpha: None,
            cached_round: None,
            fuse,
            threads,
            prof: Default::default(),
        }
    }

    pub(super) fn into_bufs(self) -> LayerBufs {
        self.bufs
    }

    #[cfg(test)]
    pub(super) fn buf_capacities(&self) -> (usize, usize) {
        self.bufs.capacities()
    }

    /// Number of blocks of `children` children at this layer's level that contain a real leaf.
    fn real_blocks(&self, children: usize) -> usize {
        self.tree.real.div_ceil(children << self.level)
    }

    /// Whether round `rs.len()` takes `g(1)` from the known sum `f(0) + f(1)` instead of
    /// accumulating it: `f(1) = scale * z_i * g(1)` is invertible unless `scale * z_i = 0`.
    fn known_sum(&self) -> bool {
        !(self.scale * self.z[self.rs.len()]).is_zero()
    }

    /// `[f(0), f(1), f(2), f(3)]` from the real part `g = sum_u e_u g_u(t)` at `t = 0, 1, 2`,
    /// the real `eq` mass `e_real` (over `u`), and the padding pairs' constant `alpha`. With
    /// [`Self::known_sum`], `g[1]` is ignored and recovered from `sum01 = f(0) + f(1)`.
    fn finish_round(&self, g: [Fq4; 3], e_real: Fq4, alpha: Fq4, sum01: Fq4) -> [Fq4; 4] {
        let i = self.rs.len();
        let pad = alpha * (Fq4::ONE - e_real);
        let mut g: [Fq4; 3] = std::array::from_fn(|t| g[t] + pad);
        let lin = line(Fq4::ONE - self.z[i], self.z[i]);
        if self.known_sum() {
            let f0 = self.scale * lin[0] * g[0];
            g[1] = (sum01 - f0) * (self.scale * self.z[i]).inv();
        }
        let g3 = g[0] - (g[1] + g[1] + g[1]) + (g[2] + g[2] + g[2]);
        let gg = [g[0], g[1], g[2], g3];
        std::array::from_fn(|t| self.scale * lin[t] * gg[t])
    }

    /// Round polynomial of round `rs.len()` at `0, 1, 2, 3` (without masks), given
    /// `sum01 = f(0) + f(1)`.
    pub(super) fn round(&mut self, alpha: Fq4, sum01: Fq4) -> [Fq4; 4] {
        let t0 = crate::clock::Instant::now();
        let i = self.rs.len();
        if i < self.stream_rounds {
            self.alpha = Some(alpha);
            let f = self.stream_round(alpha, sum01);
            self.add_prof(0, t0);
            if profile_enabled() {
                eprintln!("gkr_stream_round level={} i={i} s={:.4}", self.level, t0.elapsed().as_secs_f64());
            }
            return f;
        }
        if self.alpha == Some(alpha) {
            if let Some((g, es)) = self.cached_round.take() {
                let f = self.finish_round(g, es, alpha, sum01);
                self.add_prof(2, t0);
                return f;
            }
        }
        self.alpha = Some(alpha);
        if !self.materialized {
            let (g, es) = self.materialize_and_eval(alpha);
            self.add_prof(1, t0);
            return self.finish_round(g, es, alpha, sum01);
        }
        let t0 = crate::clock::Instant::now();
        let f = self.array_round(alpha, sum01);
        self.add_prof(2, t0);
        f
    }

    fn add_prof(&self, k: usize, t0: crate::clock::Instant) {
        if profile_enabled() {
            let mut p = self.prof.get();
            p[k] += t0.elapsed().as_secs_f64();
            self.prof.set(p);
        }
    }

    /// Round of the materialized arrays (fallback when no fused sum was cached).
    fn array_round(&self, alpha: Fq4, sum01: Fq4) -> [Fq4; 4] {
        if self.unit_packed {
            return self.array_round_unit(alpha, sum01);
        }
        let i = self.rs.len();
        let a = &self.bufs.a.vec;
        let n = a.len();
        let pairs = n.div_ceil(2);
        let skip1 = self.known_sum();
        let eq = SplitEq::new(&self.z[i + 1..]);
        let (g, es) = eq.sum_par(self.threads, pairs, skip1, alpha, |u| {
            [a[2 * u], if 2 * u + 1 < n { a[2 * u + 1] } else { PAD }]
        });
        self.finish_round(g, es, alpha, sum01)
    }

    /// Fallback materialized round on pair-packed unit-numerator storage.
    fn array_round_unit(&self, alpha: Fq4, sum01: Fq4) -> [Fq4; 4] {
        let i = self.rs.len();
        let full = self.unit_full;
        let boundary = self.unit_boundary;
        let n = full + usize::from(boundary.is_some());
        if n == 0 {
            return self.finish_round([Fq4::ZERO; 3], Fq4::ZERO, alpha, sum01);
        }
        let pairs = n.div_ceil(2);
        let full_pairs_even = full / 2;
        let skip1 = self.known_sum();
        let eq = SplitEq::new(&self.z[i + 1..]);
        let lo_n = 1usize << eq.lo_bits;
        let num_hi = pairs.div_ceil(lo_n);
        let eff_threads = if pairs < 256 { 1 } else { self.threads };
        let a = &self.bufs.a.vec;

        let parts = par_map_range(eff_threads, num_hi, |blo, bhi| {
            let mut g = [Fq4::ZERO; 3];
            let mut es = Fq4::ZERO;
            for h in blo..bhi {
                let u_lo = h * lo_n;
                let u_hi = (u_lo + lo_n).min(pairs);
                let u_full_hi = u_hi.min(full_pairs_even);
                let (mut gi, mut ei) = if u_lo < u_full_hi {
                    eval_unit_pairs(
                        &a[u_lo..u_full_hi],
                        &eq.lo[..u_full_hi - u_lo],
                        alpha,
                        skip1,
                    )
                } else {
                    ([Fq4::ZERO; 3], Fq4::ZERO)
                };
                if u_full_hi < u_hi {
                    let e = eq.lo[u_full_hi - u_lo];
                    ei = ei + e;
                    let (v0, v1) = if full % 2 == 1 {
                        let p = a[full_pairs_even];
                        ([Fq4::ONE, Fq4::ONE, p[0], p[1]], boundary.unwrap_or(PAD))
                    } else {
                        (boundary.expect("unit boundary"), PAD)
                    };
                    let v2: [Fq4; 4] = std::array::from_fn(|j| v1[j] + v1[j] - v0[j]);
                    gi[0] = gi[0] + summand(alpha, e, v0);
                    if !skip1 {
                        gi[1] = gi[1] + summand(alpha, e, v1);
                    }
                    gi[2] = gi[2] + summand(alpha, e, v2);
                }
                let eh = eq.hi[h];
                es = es + eh * ei;
                for t in 0..3 {
                    g[t] = g[t] + eh * gi[t];
                }
            }
            (g, es)
        });
        let (g, es) = parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
            (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
        });
        self.finish_round(g, es, alpha, sum01)
    }

    /// Bind the current variable to `r`, fusing the next materialized round's evaluation into the
    /// same pass whenever another round remains in this layer.
    pub(super) fn bind(&mut self, r: Fq4) {
        let i = self.rs.len();
        self.scale = self.scale * eq1(self.z[i], r);
        self.rs.push(r);
        self.cached_round = None;
        let has_next = self.rs.len() < self.z.len();
        if let Some(st) = self.staged.take() {
            let t0 = crate::clock::Instant::now();
            if has_next {
                if let Some(alpha) = self.alpha {
                    let sum = self.materialize_staged_and_eval(st, r, alpha);
                    self.cached_round = Some(sum);
                    self.add_prof(1, t0);
                    return;
                }
            }
            self.materialize_staged(st, r);
            self.add_prof(1, t0);
            return;
        }
        if !self.materialized {
            return;
        }
        let t0 = crate::clock::Instant::now();
        if has_next {
            if let Some(alpha) = self.alpha {
                let sum = self.bind_arrays_and_eval(r, alpha);
                self.cached_round = Some(sum);
                self.add_prof(3, t0);
                return;
            }
        }
        self.bind_arrays(r);
        self.add_prof(3, t0);
    }

    /// Fold the staged `[0..st.s2)` prefix in place and materialize any unstaged `[st.s2..st.len)`
    /// tail into `bufs.a[..st.len]` at `r`.
    fn materialize_staged(&mut self, st: StagedState, r: Fq4) {
        let StagedState { len, s1, s2 } = st;
        debug_assert_eq!(len, self.real_blocks(2usize << self.rs.len()));
        if len == 0 {
            self.bufs.a.vec.clear();
            self.materialized = true;
            return;
        }
        let a_used = s2 + (s2 - s1);
        if s2 > 0 {
            let (a_staged, a_extra) = self.bufs.a.vec[..a_used].split_at_mut(s2);
            let a_extra: &[[Fq4; 4]] = &*a_extra;
            let b = &self.bufs.b.vec[..s1];
            let chunk = s2.div_ceil(self.threads.max(1) * 8).max(256);
            crate::pool::par_chunks_mut(self.threads, a_staged, chunk, |c, out_a| {
                let lo = c * chunk;
                let hi = lo + out_a.len();
                if hi <= s1 {
                    fold_two_in_place(out_a, &b[lo..hi], r);
                } else if lo >= s1 {
                    fold_two_in_place(out_a, &a_extra[lo - s1..hi - s1], r);
                } else {
                    let mid = s1 - lo;
                    fold_two_in_place(&mut out_a[..mid], &b[lo..s1], r);
                    fold_two_in_place(&mut out_a[mid..], &a_extra[..hi - s1], r);
                }
            });
        }
        if s2 < len {
            let ctx = MaterializeCtx::new(self.tree, self.level, &self.rs);
            let dst_ptr = DisjointPtr(self.bufs.a.vec.as_mut_ptr());
            let tail_len = len - s2;
            let chunk = tail_len.div_ceil(self.threads.max(1) * 8).max(256);
            // SAFETY: `self.bufs.a.vec.capacity() >= len` from `prepare_stage_ptr(len)`, and
            // `[s2 .. len)` is disjoint from `[0 .. s2)`.
            let tail_uninit = unsafe { dst_ptr.uninit_slice_mut(s2, len) };
            crate::pool::par_chunks_mut(self.threads, tail_uninit, chunk, |c, out| {
                ctx.fill_range(s2 + c * chunk, out);
            });
            // SAFETY: `0..s2` was folded in place above and `s2..len` was initialized by `fill_range`.
            unsafe { self.bufs.a.finish_stage(len) };
        } else {
            self.bufs.a.vec.truncate(len);
        }
        self.materialized = true;
    }

    /// Single-pass staged materialization + first materialized round evaluation.
    fn materialize_staged_and_eval(
        &mut self,
        st: StagedState,
        r: Fq4,
        alpha: Fq4,
    ) -> ([Fq4; 3], Fq4) {
        let StagedState { len, s1, s2 } = st;
        debug_assert_eq!(len, self.real_blocks(2usize << self.rs.len()));
        let i_next = self.rs.len();
        let skip1 = self.known_sum();
        let eq = SplitEq::new(&self.z[i_next + 1..]);
        let pairs = len.div_ceil(2);
        let lo_n = 1usize << eq.lo_bits;
        let num_hi = pairs.div_ceil(lo_n);
        let eff_threads = if pairs < 256 { 1 } else { self.threads };
        let res = if len == 0 {
            self.bufs.a.vec.clear();
            ([Fq4::ZERO; 3], Fq4::ZERO)
        } else {
            let unit = 2 * lo_n;
            let h_staged = if s2 == len {
                num_hi
            } else {
                debug_assert_eq!(s2 % unit, 0);
                s2 / unit
            };
            let mut total_g = [Fq4::ZERO; 3];
            let mut total_e = Fq4::ZERO;

            if h_staged > 0 {
                let a_used = s2 + (s2 - s1);
                let (a_staged, a_extra) = self.bufs.a.vec[..a_used].split_at_mut(s2);
                let a_extra: &[[Fq4; 4]] = &*a_extra;
                let a_ptr = DisjointPtr(a_staged.as_mut_ptr());
                let b = &self.bufs.b.vec[..s1];
                let parts = par_map_range(eff_threads, h_staged, |blo, bhi| {
                    let mut g = [Fq4::ZERO; 3];
                    let mut es = Fq4::ZERO;
                    for h in blo..bhi {
                        let u_lo = h * lo_n;
                        let u_hi = (u_lo + lo_n).min(pairs);
                        let elem_lo = 2 * u_lo;
                        let elem_hi = (2 * u_hi).min(len);
                        debug_assert!(elem_hi <= s2);
                        // SAFETY: `[elem_lo .. elem_hi)` is disjoint across `h` and initialized (`<= s2`).
                        let a_blk = unsafe { a_ptr.slice_mut(elem_lo, elem_hi, s2) };
                        let eq_slice = &eq.lo[..u_hi - u_lo];
                        let (gi, ei) = if elem_hi <= s1 {
                            fold_two_and_eval_block(
                                a_blk,
                                &b[elem_lo..elem_hi],
                                r,
                                eq_slice,
                                alpha,
                                skip1,
                            )
                        } else if elem_lo >= s1 {
                            fold_two_and_eval_block(
                                a_blk,
                                &a_extra[elem_lo - s1..elem_hi - s1],
                                r,
                                eq_slice,
                                alpha,
                                skip1,
                            )
                        } else {
                            let mid = s1 - elem_lo;
                            fold_two_in_place(&mut a_blk[..mid], &b[elem_lo..s1], r);
                            fold_two_in_place(&mut a_blk[mid..], &a_extra[..elem_hi - s1], r);
                            eval_elems_block(a_blk, a_blk.len(), eq_slice, alpha, skip1)
                        };
                        let eh = eq.hi[h];
                        es = es + eh * ei;
                        for t in 0..3 {
                            g[t] = g[t] + eh * gi[t];
                        }
                    }
                    (g, es)
                });
                for (pg, pe) in parts {
                    total_e = total_e + pe;
                    for t in 0..3 {
                        total_g[t] = total_g[t] + pg[t];
                    }
                }
            }

            if h_staged < num_hi {
                let ctx = MaterializeCtx::new(self.tree, self.level, &self.rs);
                let dst_ptr = DisjointPtr(self.bufs.a.vec.as_mut_ptr());
                let tail_parts = par_map_range(eff_threads, num_hi - h_staged, |blo, bhi| {
                    let mut g = [Fq4::ZERO; 3];
                    let mut es = Fq4::ZERO;
                    for off in blo..bhi {
                        let h = h_staged + off;
                        let u_lo = h * lo_n;
                        let u_hi = (u_lo + lo_n).min(pairs);
                        let elem_lo = 2 * u_lo;
                        let elem_hi = (2 * u_hi).min(len);
                        // SAFETY: `[elem_lo .. elem_hi)` lies in `[s2 .. len)`, disjoint across `h`,
                        // and `fill_range` initializes every element before `slice_mut`.
                        let blk = unsafe {
                            let out = dst_ptr.uninit_slice_mut(elem_lo, elem_hi);
                            ctx.fill_range(elem_lo, out);
                            dst_ptr.slice_mut(elem_lo, elem_hi, elem_hi)
                        };
                        let (gi, ei) =
                            eval_elems_block(blk, blk.len(), &eq.lo[..u_hi - u_lo], alpha, skip1);
                        let eh = eq.hi[h];
                        es = es + eh * ei;
                        for t in 0..3 {
                            g[t] = g[t] + eh * gi[t];
                        }
                    }
                    (g, es)
                });
                for (pg, pe) in tail_parts {
                    total_e = total_e + pe;
                    for t in 0..3 {
                        total_g[t] = total_g[t] + pg[t];
                    }
                }
                // SAFETY: `0..s2` was folded in place and `s2..len` was initialized above.
                unsafe { self.bufs.a.finish_stage(len) };
            } else {
                self.bufs.a.vec.truncate(len);
            }

            (total_g, total_e)
        };
        self.materialized = true;
        res
    }

    /// Single-pass multilinear bind (`bufs.a -> bufs.b`) + next-round summand evaluation.
    fn bind_arrays_and_eval(&mut self, r: Fq4, alpha: Fq4) -> ([Fq4; 3], Fq4) {
        if self.unit_packed {
            return self.bind_arrays_and_eval_unit(r, alpha);
        }
        let n = self.bufs.a.vec.len();
        if n == 0 {
            return ([Fq4::ZERO; 3], Fq4::ZERO);
        }
        let half = n.div_ceil(2);
        let i_next = self.rs.len();
        let skip1 = self.known_sum();
        let eq = SplitEq::new(&self.z[i_next + 1..]);
        let next_pairs = half.div_ceil(2);
        let lo_n = 1usize << eq.lo_bits;
        let num_hi = next_pairs.div_ceil(lo_n);
        let eff_threads = if next_pairs < 256 { 1 } else { self.threads };

        let src = &self.bufs.a.vec[..n];
        let (dst_ptr, prev_init) = self.bufs.b.prepare_disjoint_mut(half);
        let parts = par_map_range(eff_threads, num_hi, |blo, bhi| {
            let mut g = [Fq4::ZERO; 3];
            let mut es = Fq4::ZERO;
            for h in blo..bhi {
                let u_lo = h * lo_n;
                let u_hi = (u_lo + lo_n).min(next_pairs);
                let dst_lo = 2 * u_lo;
                let dst_hi = (2 * u_hi).min(half);
                // SAFETY: `[dst_lo .. dst_hi)` is disjoint across `h` and bounded by `half`.
                let dst_blk = unsafe { dst_ptr.slice_mut(dst_lo, dst_hi, prev_init) };
                let (gi, ei) = bind_and_eval_block(
                    src,
                    n,
                    r,
                    dst_blk,
                    u_lo,
                    &eq.lo[..u_hi - u_lo],
                    alpha,
                    skip1,
                );
                let eh = eq.hi[h];
                es = es + eh * ei;
                for t in 0..3 {
                    g[t] = g[t] + eh * gi[t];
                }
            }
            (g, es)
        });
        // SAFETY: `0..num_hi` covered every index `0..half` in `bufs.b`.
        unsafe { self.bufs.b.finish_stage(half) };
        core::mem::swap(&mut self.bufs.a, &mut self.bufs.b);
        parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
            (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
        })
    }

    fn bind_arrays(&mut self, r: Fq4) {
        if !self.materialized {
            return;
        }
        if self.unit_packed {
            self.bind_arrays_unit(r);
            return;
        }
        let n = self.bufs.a.vec.len();
        if n <= 2 {
            if n > 0 {
                let a = self.bufs.a.vec[0];
                let b = if n > 1 { self.bufs.a.vec[1] } else { PAD };
                self.bufs.a.vec[0] = std::array::from_fn(|j| lerp(a[j], b[j], r));
                self.bufs.a.vec.truncate(1);
            }
            return;
        }
        let threads = self.threads;
        let half = n.div_ceil(2);
        let src = &self.bufs.a.vec[..n];
        if self.bufs.b.init >= half {
            // SAFETY: `half <= self.bufs.b.init <= self.bufs.b.vec.capacity()`, and `[Fq4; 4]` is
            // `Copy` so previously initialized slots remain valid across non-reallocating clears.
            unsafe { self.bufs.b.vec.set_len(half) };
            if half > 0 {
                let chunk = half.div_ceil(threads.max(1) * 8).max(256);
                crate::pool::par_chunks_mut(threads, &mut self.bufs.b.vec[..half], chunk, |c, out| {
                    fold_pairs_range(src, n, r, c * chunk, out);
                });
            }
        } else {
            self.bufs.b.fill_par(threads, half, |first, out| {
                for o in out.iter_mut() {
                    o.write([Fq4::ZERO; 4]);
                }
                // SAFETY: every entry was just initialized.
                let out = unsafe { &mut *(out as *mut [std::mem::MaybeUninit<[Fq4; 4]>] as *mut [[Fq4; 4]]) };
                fold_pairs_range(src, n, r, first, out);
            });
        }
        core::mem::swap(&mut self.bufs.a, &mut self.bufs.b);
    }

    /// Children values `[p_L, p_R, q_L, q_R]` at the bound point (after all rounds).
    pub(super) fn values(&mut self) -> [Fq4; 4] {
        if !self.materialized {
            self.materialize();
        }
        if self.unit_packed {
            return if self.unit_full == 1 {
                debug_assert!(self.unit_boundary.is_none());
                let p = self.bufs.a.vec[0];
                [Fq4::ONE, Fq4::ONE, p[0], p[1]]
            } else {
                debug_assert_eq!(self.unit_full, 0);
                self.unit_boundary.expect("unit boundary entry")
            };
        }
        let a = &self.bufs.a.vec;
        debug_assert_eq!(a.len(), 1);
        a[0]
    }

    /// Whether dropping `bufs.b` before materializing at `level >= j0 - 1` is required to keep
    /// peak RSS unchanged while `sub_half` is retained on >48M-key frames.
    fn should_trim_peak(&self) -> bool {
        self.tree.release_early && self.tree.has_sub_half()
    }

    /// Real prefixes of the arrays folded by the bound challenges, computed from the children.
    fn materialize(&mut self) {
        if self.unit_num {
            self.materialize_unit();
            return;
        }
        if self.should_trim_peak() && (self.level >= self.tree.j0 || self.level + 1 == self.tree.j0) {
            self.bufs.b.clear_and_free();
        }
        let s = self.rs.len();
        let n = self.real_blocks(2usize << s);
        let ctx = MaterializeCtx::new(self.tree, self.level, &self.rs);
        let threads = self.threads;
        self.bufs.a.fill_par(threads, n, |lo, out| ctx.fill_range(lo, out));
        if self.level >= self.tree.j0 {
            self.tree.release_stored_level(self.level);
        } else if self.level + 1 == self.tree.j0 {
            self.tree.release_sub_half();
        }
        self.materialized = true;
    }

    /// Pair-packed unit-numerator materialization for `level == 0` of an image tree.
    fn materialize_unit(&mut self) {
        let s = self.rs.len();
        let block = 2usize << s;
        let full = self.tree.real / block;
        let n = self.tree.real.div_ceil(block);
        let full_pairs = full.div_ceil(2);
        let ctx = MaterializeCtx::new(self.tree, 0, &self.rs);
        let threads = self.threads;
        self.bufs.a.fill_par(threads, full_pairs, |u_lo, out| {
            ctx.fill_unit_pairs(u_lo, full, out);
        });
        self.unit_boundary = if full < n {
            let mut slot = std::mem::MaybeUninit::<[Fq4; 4]>::uninit();
            ctx.fill_range(full, core::slice::from_mut(&mut slot));
            // SAFETY: `fill_range` initialized `slot`.
            Some(unsafe { slot.assume_init() })
        } else {
            None
        };
        self.unit_full = full;
        self.unit_packed = true;
        self.materialized = true;
    }

    /// Single-pass child materialization + round evaluation for layers entering materialization at
    /// `round` (`stream_rounds == 0` or unfused `i == stream_rounds`).
    fn materialize_and_eval(&mut self, alpha: Fq4) -> ([Fq4; 3], Fq4) {
        if self.unit_num {
            return self.materialize_and_eval_unit(alpha);
        }
        if self.should_trim_peak() && (self.level >= self.tree.j0 || self.level + 1 == self.tree.j0) {
            self.bufs.b.clear_and_free();
        }
        let i = self.rs.len();
        let n = self.real_blocks(2usize << i);
        let ctx = MaterializeCtx::new(self.tree, self.level, &self.rs);
        let skip1 = self.known_sum();
        let eq = SplitEq::new(&self.z[i + 1..]);
        let pairs = n.div_ceil(2);
        let lo_n = 1usize << eq.lo_bits;
        let num_hi = pairs.div_ceil(lo_n);
        let eff_threads = if pairs < 256 { 1 } else { self.threads };

        let res = if n == 0 {
            self.bufs.a.vec.clear();
            ([Fq4::ZERO; 3], Fq4::ZERO)
        } else {
            let dst_ptr = DisjointPtr(self.bufs.a.prepare_stage_ptr(n));
            let parts = par_map_range(eff_threads, num_hi, |blo, bhi| {
                let mut g = [Fq4::ZERO; 3];
                let mut es = Fq4::ZERO;
                let mut sc = MaterializeScratch::default();
                for h in blo..bhi {
                    let u_lo = h * lo_n;
                    let u_hi = (u_lo + lo_n).min(pairs);
                    let elem_lo = 2 * u_lo;
                    let elem_hi = (2 * u_hi).min(n);
                    // SAFETY: `[elem_lo .. elem_hi)` is disjoint across `h` and `fill_range_with_scratch` writes
                    // every element before `slice_mut` forms a reference.
                    let blk = unsafe {
                        let out = dst_ptr.uninit_slice_mut(elem_lo, elem_hi);
                        ctx.fill_range_with_scratch(elem_lo, out, &mut sc);
                        dst_ptr.slice_mut(elem_lo, elem_hi, elem_hi)
                    };
                    let (gi, ei) =
                        eval_elems_block(blk, blk.len(), &eq.lo[..u_hi - u_lo], alpha, skip1);
                    let eh = eq.hi[h];
                    es = es + eh * ei;
                    for t in 0..3 {
                        g[t] = g[t] + eh * gi[t];
                    }
                }
                (g, es)
            });
            // SAFETY: `0..num_hi` initialized all `0..n` slots of `bufs.a`.
            unsafe { self.bufs.a.finish_stage(n) };
            parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
                (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
            })
        };
        if self.level >= self.tree.j0 {
            self.tree.release_stored_level(self.level);
        } else if self.level + 1 == self.tree.j0 {
            self.tree.release_sub_half();
        }
        self.materialized = true;
        res
    }

    /// Single-pass pair-packed unit-numerator materialization + round evaluation at `level == 0`.
    fn materialize_and_eval_unit(&mut self, alpha: Fq4) -> ([Fq4; 3], Fq4) {
        let i = self.rs.len();
        let block = 2usize << i;
        let full = self.tree.real / block;
        let n = self.tree.real.div_ceil(block);
        let full_pairs = full.div_ceil(2);
        let full_pairs_even = full / 2;
        let ctx = MaterializeCtx::new(self.tree, 0, &self.rs);
        let skip1 = self.known_sum();
        let eq = SplitEq::new(&self.z[i + 1..]);
        let pairs = n.div_ceil(2);
        let lo_n = 1usize << eq.lo_bits;
        let num_hi = pairs.div_ceil(lo_n);
        let eff_threads = if pairs < 256 { 1 } else { self.threads };

        let boundary = if full < n {
            let mut slot = std::mem::MaybeUninit::<[Fq4; 4]>::uninit();
            ctx.fill_range(full, core::slice::from_mut(&mut slot));
            // SAFETY: `fill_range` initialized `slot`.
            Some(unsafe { slot.assume_init() })
        } else {
            None
        };

        let res = if n == 0 {
            self.bufs.a.vec.clear();
            ([Fq4::ZERO; 3], Fq4::ZERO)
        } else {
            let dst_ptr = DisjointPtr(self.bufs.a.prepare_stage_ptr(full_pairs));
            let parts = par_map_range(eff_threads, num_hi, |blo, bhi| {
                let mut g = [Fq4::ZERO; 3];
                let mut es = Fq4::ZERO;
                let mut sc = MaterializeScratch::default();
                for h in blo..bhi {
                    let u_lo = h * lo_n;
                    let u_hi = (u_lo + lo_n).min(pairs);
                    let u_full_hi = u_hi.min(full_pairs_even);
                    let fill_hi = u_hi.min(full_pairs);
                    // SAFETY: `[u_lo .. fill_hi)` is disjoint across `h` and `fill_unit_pairs_with_scratch`
                    // initializes every slot before `slice_mut` forms a reference.
                    let blk = unsafe {
                        if u_lo < fill_hi {
                            let out = dst_ptr.uninit_slice_mut(u_lo, fill_hi);
                            ctx.fill_unit_pairs_with_scratch(u_lo, full, out, &mut sc);
                            dst_ptr.slice_mut(u_lo, fill_hi, fill_hi)
                        } else {
                            &mut [][..]
                        }
                    };
                    let (mut gi, mut ei) = if u_lo < u_full_hi {
                        eval_unit_pairs(
                            &blk[..u_full_hi - u_lo],
                            &eq.lo[..u_full_hi - u_lo],
                            alpha,
                            skip1,
                        )
                    } else {
                        ([Fq4::ZERO; 3], Fq4::ZERO)
                    };
                    if u_full_hi < u_hi {
                        let e = eq.lo[u_full_hi - u_lo];
                        ei = ei + e;
                        let (v0, v1) = if full % 2 == 1 {
                            let p = blk[u_full_hi - u_lo];
                            ([Fq4::ONE, Fq4::ONE, p[0], p[1]], boundary.unwrap_or(PAD))
                        } else {
                            (boundary.expect("unit boundary"), PAD)
                        };
                        let v2: [Fq4; 4] = std::array::from_fn(|j| v1[j] + v1[j] - v0[j]);
                        gi[0] = gi[0] + summand(alpha, e, v0);
                        if !skip1 {
                            gi[1] = gi[1] + summand(alpha, e, v1);
                        }
                        gi[2] = gi[2] + summand(alpha, e, v2);
                    }
                    let eh = eq.hi[h];
                    es = es + eh * ei;
                    for t in 0..3 {
                        g[t] = g[t] + eh * gi[t];
                    }
                }
                (g, es)
            });
            // SAFETY: `0..num_hi` initialized all `0..full_pairs` slots of `bufs.a`.
            unsafe { self.bufs.a.finish_stage(full_pairs) };
            parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
                (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
            })
        };
        self.unit_full = full;
        self.unit_boundary = boundary;
        self.unit_packed = true;
        self.materialized = true;
        res
    }

    /// Single-pass pair-packed unit-numerator bind (`bufs.a -> bufs.b`) + next-round summand eval.
    fn bind_arrays_and_eval_unit(&mut self, r: Fq4, alpha: Fq4) -> ([Fq4; 3], Fq4) {
        let full = self.unit_full;
        let boundary = self.unit_boundary;
        let n = full + usize::from(boundary.is_some());
        if n == 0 {
            return ([Fq4::ZERO; 3], Fq4::ZERO);
        }
        let next_full = full / 2;
        let next_boundary = if full % 2 == 1 {
            let p = self.bufs.a.vec[full / 2];
            let left = [Fq4::ONE, Fq4::ONE, p[0], p[1]];
            let right = boundary.unwrap_or(PAD);
            Some(std::array::from_fn(|j| lerp(left[j], right[j], r)))
        } else {
            boundary.map(|b| std::array::from_fn(|j| lerp(b[j], PAD[j], r)))
        };
        let next_n = next_full + usize::from(next_boundary.is_some());
        let next_full_pairs = next_full.div_ceil(2);
        let next_full_even = next_full / 2;
        let next_pairs = next_n.div_ceil(2);

        let i_next = self.rs.len();
        let skip1 = self.known_sum();
        let eq = SplitEq::new(&self.z[i_next + 1..]);
        let lo_n = 1usize << eq.lo_bits;
        let num_hi = next_pairs.div_ceil(lo_n);
        let eff_threads = if next_pairs < 256 { 1 } else { self.threads };

        let src = &self.bufs.a.vec[..full.div_ceil(2)];
        let (dst_ptr, prev_init) = self.bufs.b.prepare_disjoint_mut(next_full_pairs);
        let parts = par_map_range(eff_threads, num_hi, |blo, bhi| {
            let mut g = [Fq4::ZERO; 3];
            let mut es = Fq4::ZERO;
            for h in blo..bhi {
                let u_lo = h * lo_n;
                let u_hi = (u_lo + lo_n).min(next_pairs);
                let u_full_hi = u_hi.min(next_full_even);
                let dst_hi = u_hi.min(next_full_pairs);
                // SAFETY: `[u_lo .. dst_hi)` is disjoint across `h` and bounded by `next_full_pairs`.
                let dst_blk = unsafe {
                    if u_lo < dst_hi {
                        dst_ptr.slice_mut(u_lo, dst_hi, prev_init)
                    } else {
                        &mut [][..]
                    }
                };
                let (mut gi, mut ei) = if u_lo < u_full_hi {
                    bind_and_eval_unit_pairs(
                        src,
                        r,
                        &mut dst_blk[..u_full_hi - u_lo],
                        u_lo,
                        &eq.lo[..u_full_hi - u_lo],
                        alpha,
                        skip1,
                    )
                } else {
                    ([Fq4::ZERO; 3], Fq4::ZERO)
                };
                if u_full_hi < u_hi {
                    let e = eq.lo[u_full_hi - u_lo];
                    ei = ei + e;
                    let (v0, v1) = if next_full % 2 == 1 {
                        let s0 = src[next_full - 1];
                        let q0 = lerp(s0[0], s0[2], r);
                        let q1 = lerp(s0[1], s0[3], r);
                        dst_blk[u_full_hi - u_lo] = [q0, q1, Fq4::ONE, Fq4::ONE];
                        ([Fq4::ONE, Fq4::ONE, q0, q1], next_boundary.unwrap_or(PAD))
                    } else {
                        (next_boundary.expect("unit boundary"), PAD)
                    };
                    let v2: [Fq4; 4] = std::array::from_fn(|j| v1[j] + v1[j] - v0[j]);
                    gi[0] = gi[0] + summand(alpha, e, v0);
                    if !skip1 {
                        gi[1] = gi[1] + summand(alpha, e, v1);
                    }
                    gi[2] = gi[2] + summand(alpha, e, v2);
                }
                let eh = eq.hi[h];
                es = es + eh * ei;
                for t in 0..3 {
                    g[t] = g[t] + eh * gi[t];
                }
            }
            (g, es)
        });
        // SAFETY: `0..num_hi` initialized all `0..next_full_pairs` slots of `bufs.b`.
        unsafe { self.bufs.b.finish_stage(next_full_pairs) };
        core::mem::swap(&mut self.bufs.a, &mut self.bufs.b);
        self.unit_full = next_full;
        self.unit_boundary = next_boundary;
        parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
            (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
        })
    }

    /// Multilinear bind on pair-packed unit-numerator storage (without fused next-round eval).
    fn bind_arrays_unit(&mut self, r: Fq4) {
        let full = self.unit_full;
        let boundary = self.unit_boundary;
        let n = full + usize::from(boundary.is_some());
        if n == 0 {
            return;
        }
        let next_full = full / 2;
        let next_boundary = if full % 2 == 1 {
            let p = self.bufs.a.vec[full / 2];
            let left = [Fq4::ONE, Fq4::ONE, p[0], p[1]];
            let right = boundary.unwrap_or(PAD);
            Some(std::array::from_fn(|j| lerp(left[j], right[j], r)))
        } else {
            boundary.map(|b| std::array::from_fn(|j| lerp(b[j], PAD[j], r)))
        };
        let next_full_pairs = next_full.div_ceil(2);
        let next_full_even = next_full / 2;
        if next_full_pairs == 0 {
            self.bufs.a.vec.clear();
            self.unit_full = 0;
            self.unit_boundary = next_boundary;
            return;
        }
        let threads = self.threads;
        let src = &self.bufs.a.vec[..full.div_ceil(2)];
        let (dst_ptr, prev_init) = self.bufs.b.prepare_disjoint_mut(next_full_pairs);
        if next_full_even > 0 {
            let chunk = next_full_even.div_ceil(threads.max(1) * 8).max(256);
            let n_chunks = next_full_even.div_ceil(chunk);
            let eff_threads = if next_full_even < 256 { 1 } else { threads };
            par_map_range(eff_threads, n_chunks, |clo, chi| {
                for c in clo..chi {
                    let lo = c * chunk;
                    let hi = (lo + chunk).min(next_full_even);
                    // SAFETY: `[lo..hi)` is disjoint across `c` and bounded by `next_full_pairs`.
                    let out = unsafe { dst_ptr.slice_mut(lo, hi, prev_init) };
                    fold_unit_pairs_range(&src[2 * lo..2 * hi], r, out);
                }
            });
        }
        if next_full % 2 == 1 {
            let s0 = src[next_full - 1];
            // SAFETY: slot `next_full_even` is disjoint from `0..next_full_even`.
            let slot = unsafe { dst_ptr.slice_mut(next_full_even, next_full_even + 1, prev_init) };
            slot[0] = [lerp(s0[0], s0[2], r), lerp(s0[1], s0[3], r), Fq4::ONE, Fq4::ONE];
        }
        // SAFETY: `0..next_full_pairs` was initialized above.
        unsafe { self.bufs.b.finish_stage(next_full_pairs) };
        core::mem::swap(&mut self.bufs.a, &mut self.bufs.b);
        self.unit_full = next_full;
        self.unit_boundary = next_boundary;
    }

    /// Round `i < stream_rounds` by one pass over the children; on the last streamed round
    /// (`i + 1 == stream_rounds` when `self.fuse` is active), captures the unbound `[v0, v1]`
    /// pairs so [`Self::bind`] folds them directly into `self.arrays` without a second tree pass.
    fn stream_round(&mut self, alpha: Fq4, sum01: Fq4) -> [Fq4; 4] {
        let i = self.rs.len();
        let stage = self.fuse && i + 1 == self.stream_rounds;
        if i == 0 && !stage && self.level <= 1 && self.tree.poly {
            return self.stream_round0_poly(alpha, sum01);
        }
        if i == 1 && !stage && self.level == 0 && self.tree.poly {
            return self.stream_round1_level0_poly(alpha, sum01);
        }
        let eqr = eq_table(&self.rs);
        let eq = SplitEq::new(&self.z[i + 1..]);
        let (tree, level) = (self.tree, self.level);
        let pw = tree.poly_weights(level, &eqr);
        let block = 4usize << i;
        let half = 2usize << i;
        let skip1 = self.known_sum();
        let len = self.real_blocks(block);
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        let node8 = tree
            .glimbs
            .as_ref()
            .filter(|_| {
                tree.leaves.is_some()
                    && level < tree.j0
                    && (((2..=5).contains(&level) && i <= 2)
                        || (level <= 1 && (i >= 1 || stage) && i <= 5))
            });
        #[cfg(target_arch = "x86_64")]
        let node4 = tree
            .glimbs_avx2
            .as_ref()
            .filter(|_| {
                tree.leaves.is_some()
                    && level < tree.j0
                    && (((2..=5).contains(&level) && i <= 2)
                        || (level <= 1 && (i >= 1 || stage) && i <= 5))
            });
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        let lw_ifma = (node8.is_some() && level <= 1).then(|| {
            // SAFETY: `node8` came from `glimbs`, which checked AVX-512 IFMA.
            unsafe { ifma::LeafWeightsIfma::new(&eqr, tree.leaves.as_ref().unwrap().gamma) }
        });
        #[cfg(target_arch = "x86_64")]
        let lw_avx2 = (node4.is_some() && level <= 1).then(|| {
            // SAFETY: `node4` came from `glimbs_avx2`, which checked AVX2.
            unsafe { avx2::LeafWeightsAvx2::new(&eqr, tree.leaves.as_ref().unwrap().gamma) }
        });
        #[cfg(target_arch = "aarch64")]
        let leaf_mode = a64_leaf_mode();
        #[cfg(target_arch = "aarch64")]
        let poly_mode = a64_poly_mode();
        #[cfg(target_arch = "aarch64")]
        let lw_neon = (leaf_mode == A64GkrMode::Neon
            && level <= 1
            && (level == 0 || tree.poly)
            && eqr.len() <= 128
            && level < tree.j0
            && tree.leaves.is_some())
        .then(|| neon::LeafWeightsNeon::new(&eqr, tree.leaves.as_ref().unwrap().gamma));
        #[cfg(target_arch = "aarch64")]
        let leaf_ilp = leaf_mode == A64GkrMode::Ilp
            && level <= 1
            && (level == 0 || tree.poly)
            && eqr.len() <= 128
            && level < tree.j0
            && tree.leaves.is_some();
        #[cfg(target_arch = "aarch64")]
        let pwn_neon = (poly_mode == A64GkrMode::Neon)
            .then(|| pw.as_ref().and_then(neon::PolyWeightsNeon::from_poly_weights))
            .flatten();
        #[cfg(target_arch = "aarch64")]
        let pw_ilp = (poly_mode == A64GkrMode::Ilp).then_some(pw.as_ref()).flatten();
        #[cfg(target_arch = "aarch64")]
        let node_neon = tree
            .glimbs_neon
            .as_ref()
            .filter(|_| tree.leaves.is_some() && level < tree.j0 && (2..=5).contains(&level) && i <= 2);
        #[cfg(target_arch = "aarch64")]
        let node_ilp = tree.node_ilp && tree.leaves.is_some() && level < tree.j0 && (2..=5).contains(&level) && i <= 2;
        #[allow(dead_code)]
        struct StreamScratch {
            ch: Vec<Fraction>,
            scratch: Vec<Fraction>,
            cstart: usize,
            cache: Vec<[[Fq4; 4]; 2]>,
            leaf_vals: Vec<[Fq4; 4]>,
            key_tail: Vec<u32>,
            node_vals: Vec<Fraction>,
        }
        let init_fn = || StreamScratch {
            ch: vec![Fraction::ZERO; half],
            scratch: Vec::new(),
            cstart: 0,
            cache: Vec::with_capacity(64),
            leaf_vals: Vec::new(),
            key_tail: Vec::new(),
            node_vals: Vec::new(),
        };
        let pair_fn = |st: &mut StreamScratch, u: usize| -> [[Fq4; 4]; 2] {
            let StreamScratch { ch, scratch, cstart, cache, leaf_vals, key_tail, node_vals } = st;
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if let Some(gl) = node8 {
                // Node values of the next 64 `u` on the IFMA node kernel, when plain.
                if u < *cstart || u >= *cstart + cache.len() {
                    cache.clear();
                    *cstart = u;
                    let last = (u + 64).min(len);
                    let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
                    let (first, end) = ((u * block) << level, (last * block) << level);
                    if leaves.plain(first, end) {
                        if let Some(lw) = lw_ifma.as_ref() {
                            leaf_sums_ifma_into(
                                &leaves.keys[first..end],
                                level,
                                lw,
                                tree.small_x,
                                leaf_vals,
                                key_tail,
                            );
                            cache.extend(leaf_vals.as_chunks::<2>().0.iter().copied());
                        } else {
                            let n_vals = (last - u) * block;
                            node_vals.clear();
                            node_vals.reserve(n_vals);
                            // SAFETY: `glimbs` checked AVX-512 IFMA; `node_values_ifma_into` initializes
                            // `spare_capacity_mut()[..n_vals]`.
                            unsafe {
                                ifma::node_values_ifma_into(
                                    &leaves.keys[first..end],
                                    level,
                                    gl,
                                    &mut node_vals.spare_capacity_mut()[..n_vals],
                                );
                                node_vals.set_len(n_vals);
                            }
                            let cnt = last - u;
                            if self.rs.len() == 1 || self.rs.len() == 2 {
                                cache.reserve(cnt);
                                // SAFETY: `[[Fq4; 4]; 2]` has identical layout to 2 contiguous `[Fq4; 4]`.
                                unsafe {
                                    let out_flat = std::slice::from_raw_parts_mut(
                                        cache.spare_capacity_mut().as_mut_ptr()
                                            as *mut std::mem::MaybeUninit<[Fq4; 4]>,
                                        2 * cnt,
                                    );
                                    ifma::block_sums_lerp_ifma(&node_vals[..n_vals], &self.rs, out_flat);
                                    cache.set_len(cnt);
                                }
                            } else {
                                cache.extend((0..cnt).map(|k| -> [[Fq4; 4]; 2] {
                                    std::array::from_fn(|c| block_sums(&node_vals[k * block + c * half..][..half], &eqr))
                                }));
                            }
                        }
                    }
                }
                if let Some(v) = cache.get(u - *cstart) {
                    return *v;
                }
            }
            #[cfg(target_arch = "x86_64")]
            if let Some(gl) = node4 {
                if u < *cstart || u >= *cstart + cache.len() {
                    cache.clear();
                    *cstart = u;
                    let last = (u + 64).min(len);
                    let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
                    let (first, end) = ((u * block) << level, (last * block) << level);
                    if leaves.plain(first, end) {
                        if let Some(lw) = lw_avx2.as_ref() {
                            leaf_sums_avx2_into(
                                &leaves.keys[first..end],
                                level,
                                lw,
                                tree.small_x,
                                leaf_vals,
                                key_tail,
                            );
                            cache.extend(leaf_vals.as_chunks::<2>().0.iter().copied());
                        } else {
                            let n_vals = (last - u) * block;
                            node_vals.clear();
                            node_vals.reserve(n_vals);
                            // SAFETY: `glimbs_avx2` checked AVX2; `node_values_avx2_into` initializes
                            // `spare_capacity_mut()[..n_vals]`.
                            unsafe {
                                avx2::node_values_avx2_into(
                                    &leaves.keys[first..end],
                                    level,
                                    gl,
                                    &mut node_vals.spare_capacity_mut()[..n_vals],
                                );
                                node_vals.set_len(n_vals);
                            }
                            let cnt = last - u;
                            if self.rs.len() == 1 || self.rs.len() == 2 {
                                cache.reserve(cnt);
                                // SAFETY: `[[Fq4; 4]; 2]` has identical layout to 2 contiguous `[Fq4; 4]`.
                                unsafe {
                                    let out_flat = std::slice::from_raw_parts_mut(
                                        cache.spare_capacity_mut().as_mut_ptr()
                                            as *mut std::mem::MaybeUninit<[Fq4; 4]>,
                                        2 * cnt,
                                    );
                                    avx2::block_sums_lerp_avx2(&node_vals[..n_vals], &self.rs, out_flat);
                                    cache.set_len(cnt);
                                }
                            } else {
                                cache.extend((0..cnt).map(|k| -> [[Fq4; 4]; 2] {
                                    std::array::from_fn(|c| block_sums(&node_vals[k * block + c * half..][..half], &eqr))
                                }));
                            }
                        }
                    }
                }
                if let Some(v) = cache.get(u - *cstart) {
                    return *v;
                }
            }
            #[cfg(target_arch = "aarch64")]
            if let Some(gl) = node_neon {
                if u < *cstart || u >= *cstart + cache.len() {
                    cache.clear();
                    *cstart = u;
                    let last = (u + 64).min(len);
                    let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
                    let (first, end) = ((u * block) << level, (last * block) << level);
                    if leaves.plain(first, end) {
                        let n_vals = (last - u) * block;
                        node_vals.clear();
                        node_vals.reserve(n_vals);
                        // SAFETY: `node_values_neon_into` initializes `spare_capacity_mut()[..n_vals]`.
                        unsafe {
                            neon::node_values_neon_into(
                                &leaves.keys[first..end],
                                level,
                                gl,
                                &mut node_vals.spare_capacity_mut()[..n_vals],
                            );
                            node_vals.set_len(n_vals);
                        }
                        cache.extend((0..last - u).map(|k| -> [[Fq4; 4]; 2] {
                            std::array::from_fn(|c| block_sums(&node_vals[k * block + c * half..][..half], &eqr))
                        }));
                    }
                }
                if let Some(v) = cache.get(u - *cstart) {
                    return *v;
                }
            }
            #[cfg(target_arch = "aarch64")]
            if node_ilp {
                if u < *cstart || u >= *cstart + cache.len() {
                    cache.clear();
                    *cstart = u;
                    let last = (u + 64).min(len);
                    let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
                    let (first, end) = ((u * block) << level, (last * block) << level);
                    if leaves.plain(first, end) {
                        ilp::node_values_ilp4_into(&leaves.keys[first..end], level, &tree.gp, node_vals);
                        cache.extend((0..last - u).map(|k| -> [[Fq4; 4]; 2] {
                            std::array::from_fn(|c| block_sums(&node_vals[k * block + c * half..][..half], &eqr))
                        }));
                    }
                }
                if let Some(v) = cache.get(u - *cstart) {
                    return *v;
                }
            }
            let _ = (&cstart, &cache, &leaf_vals, &key_tail, &node_vals);
            std::array::from_fn(|c| {
                let first = u * block + c * half;
                if (first << level) >= tree.real {
                    return PAD;
                }
                #[cfg(target_arch = "aarch64")]
                if let Some(leaves) = tree.leaves.as_ref().filter(|_| level < tree.j0) {
                    let (kl, kh) = (first << level, (first + half) << level);
                    if leaves.plain(kl, kh) {
                        if let Some(lw) = lw_neon.as_ref() {
                            return if level == 0 {
                                neon::leaf_block_neon(&leaves.keys[kl..kh], lw)
                            } else {
                                neon::level1_block_neon(&leaves.keys[kl..kh], lw)
                            };
                        }
                        if leaf_ilp {
                            return ilp::fast_block_ilp2(&leaves.keys[kl..kh], level, &eqr, leaves.gamma);
                        }
                        if let Some(pwn) = pwn_neon.as_ref() {
                            return neon::poly_block_neon(leaves.keys, first, pwn);
                        }
                        if let Some(pw) = pw_ilp {
                            return ilp::poly_block_ilp2(leaves.keys, first, pw);
                        }
                    }
                }
                tree.fast_block(level, first, &eqr, pw.as_ref()).unwrap_or_else(|| {
                    tree.nodes(level, first, ch, scratch);
                    block_sums(ch, &eqr)
                })
            })
        };
        let threads = self.threads;
        let (g, es) = if stage {
            let cap_entries = 1usize.checked_shl(self.cap_log as u32).unwrap_or(usize::MAX);
            let b_cap = cap_entries.saturating_sub(len).max(len.div_ceil(2)).min(len);
            let (s1, s2) = if b_cap >= len {
                (len, len)
            } else {
                let unit = if i + 1 < self.z.len() {
                    let next_lo_bits = (self.z.len() - (i + 1)) / 2;
                    2usize << next_lo_bits
                } else {
                    1
                };
                let max_s2 = (len + b_cap) / 2;
                let s2 = (max_s2 / unit) * unit;
                let s1 = b_cap.min(s2);
                (s1, s2)
            };
            let a_used = s2 + (s2 - s1);
            debug_assert!(a_used <= len && s1 <= b_cap);
            let ptrs = StagePtrs {
                a: self.bufs.a.prepare_stage_ptr(len),
                b: self.bufs.b.prepare_stage_ptr(s1),
                s1,
                s2,
            };
            let res = eq.sum_par_inner::<true, _, _, _>(threads, len, skip1, alpha, Some(ptrs), init_fn, pair_fn);
            // SAFETY: `sum_par_inner::<true>` covered every `u < len` and initialized `0..a_used`
            // in `bufs.a` and `0..s1` in `bufs.b`.
            unsafe {
                self.bufs.a.finish_stage(a_used);
                self.bufs.b.finish_stage(s1);
            }
            self.staged = Some(StagedState { len, s1, s2 });
            res
        } else if self.unit_num {
            let full_pairs = self.tree.real / block;
            eq.sum_par_unit(threads, len, full_pairs, skip1, alpha, init_fn, pair_fn)
        } else {
            eq.sum_par_inner::<false, _, _, _>(threads, len, skip1, alpha, None, init_fn, pair_fn)
        };
        self.finish_round(g, es, alpha, sum01)
    }
}

impl LayerProver<'_, '_> {
    /// Stream round 0 of an implicit layer at `level <= 1`. On a plain `u` the children at the
    /// line point `t` are node polynomials `Q_L(t), Q_R(t)` (monic, `F_{q^2}` coefficients;
    /// `Q(2) = 2 Q(1) - Q(0)`), the numerators are their derivatives, and the summand is
    /// `R'(gamma) + alpha R(gamma)` with `R = Q_L(t) Q_R(t)`. The coefficients of `R` are summed
    /// against `eq` per `hi` block and evaluated at `gamma` once per block.
    fn stream_round0_poly(&self, alpha: Fq4, sum01: Fq4) -> [Fq4; 4] {
        let tree = self.tree;
        let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
        let gp = &tree.gp;
        let eq = SplitEq::new(&self.z[1..]);
        let level = self.level;
        let n = 1usize << level;
        let m = 2 * n;
        let skip1 = self.known_sum();
        let ts: &[usize] = if skip1 { &[0, 2] } else { &[0, 1, 2] };
        let lo_n = 1usize << eq.lo_bits;
        let len = self.real_blocks(4);
        let pw1 = tree.poly_weights(level, &[Fq4::ONE]);
        let finish = |acc: &[[BaseMac; 2]; 4], extra: &[[Fq4; 2]; 4], e: Fq4| {
            let mut q = gp.pw[m] * e;
            let mut p = gp.dpw[m] * e;
            for (j, a) in acc.iter().enumerate().take(m) {
                let a = a[0].reduce() + extra[j][0] + mul_u(a[1].reduce() + extra[j][1]);
                q = q + gp.pw[j] * a;
                if j > 0 {
                    p = p + gp.dpw[j] * a;
                }
            }
            p + alpha * q
        };
        let parts = par_map_range(self.threads, len.div_ceil(lo_n), |blo, bhi| {
            let mut ch = vec![Fraction::ZERO; 2];
            let mut scratch = Vec::new();
            let eq1 = [Fq4::ONE];
            let mut g = [Fq4::ZERO; 3];
            let mut es = Fq4::ZERO;
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            // SAFETY: `simd_summand` checked AVX-512 IFMA.
            let mut kern = simd_summand()
                .then(|| unsafe { ifma::GkrRound0SumsIfma8::new(level) });
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
            let mut kern_avx2 = avx2_gkr_enabled()
                .then(|| unsafe { avx2::GkrRound0SumsAvx2::new_with_small(level, tree.small_x) });
            #[cfg(target_arch = "aarch64")]
            let r0_mode = a64_r0_mode();
            #[cfg(target_arch = "aarch64")]
            let mut kern_neon = (r0_mode == A64GkrMode::Neon).then(|| neon::GkrRound0Sums2::new(level));
            #[cfg(target_arch = "aarch64")]
            let mut kern_ilp = (r0_mode == A64GkrMode::Ilp).then(|| ilp::GkrRound0Ilp2::new(level));
            for h in blo..bhi {
                let first = h * lo_n;
                let end = len.min(first + lo_n);
                let mut gi = [Fq4::ZERO; 3];
                let mut ei = Fq4::ZERO;
                let mut ep = Fq4::ZERO;
                let mut acc = [[[BaseMac::default(); 2]; 4]; 3];
                #[allow(unused_mut)]
                let mut extra = [[[Fq4::ZERO; 2]; 4]; 3];
                let mut u = first;
                while u < end {
                    let e = eq.lo[u - first];
                    let k0 = 4 * u * n;
                    #[cfg(all(
                        target_arch = "x86_64",
                        not(feature = "no-avx512"),
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    if let Some(k) = kern.as_mut() {
                        if u + 8 <= end && leaves.plain(k0, k0 + 32 * n) {
                            let e8 = &eq.lo[u - first..u - first + 8];
                            let s8 = e8.iter().fold(Fq4::ZERO, |a, &x| a + x);
                            ei = ei + s8;
                            ep = ep + s8;
                            // SAFETY: as above.
                            unsafe { k.add8(&leaves.keys[k0..k0 + 32 * n], e8, !skip1) };
                            u += 8;
                            continue;
                        }
                    }
                    #[cfg(target_arch = "x86_64")]
                    if let Some(k) = kern_avx2.as_mut() {
                        if u + 4 <= end && leaves.plain(k0, k0 + 16 * n) {
                            let e4 = &eq.lo[u - first..u - first + 4];
                            let s4 = e4.iter().fold(Fq4::ZERO, |a, &x| a + x);
                            ei = ei + s4;
                            ep = ep + s4;
                            // SAFETY: as above.
                            unsafe { k.add4(&leaves.keys[k0..k0 + 16 * n], e4, !skip1) };
                            u += 4;
                            continue;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    if let Some(k) = kern_neon.as_mut() {
                        if u + 2 <= end && leaves.plain(k0, k0 + 8 * n) {
                            let e2 = &eq.lo[u - first..u - first + 2];
                            let s2 = e2[0] + e2[1];
                            ei = ei + s2;
                            ep = ep + s2;
                            k.add2(&leaves.keys[k0..k0 + 8 * n], e2, !skip1);
                            u += 2;
                            continue;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    if let Some(k) = kern_ilp.as_mut() {
                        if u + 2 <= end && leaves.plain(k0, k0 + 8 * n) {
                            let e2 = &eq.lo[u - first..u - first + 2];
                            let s2 = e2[0] + e2[1];
                            ei = ei + s2;
                            ep = ep + s2;
                            k.add2(&leaves.keys[k0..k0 + 8 * n], e2, !skip1);
                            u += 2;
                            continue;
                        }
                    }
                    let fc0 = 4 * u;
                    u += 1;
                    ei = ei + e;
                    if leaves.plain(k0, k0 + 4 * n) {
                        ep = ep + e;
                        // Children and their line extension `2 c_1 - c_0` have small integer
                        // coefficients, so `R` is exact over the integers.
                        let c: [[[i64; 2]; 2]; 4] =
                            std::array::from_fn(|q| child_small(&leaves.keys[k0 + q * n..k0 + (q + 1) * n]));
                        let lin2 = |c1: [[i64; 2]; 2], c0: [[i64; 2]; 2]| -> [[i64; 2]; 2] {
                            std::array::from_fn(|j| std::array::from_fn(|p| 2 * c1[j][p] - c0[j][p]))
                        };
                        for &t in ts {
                            let (l, r) = match t {
                                0 => (c[0], c[1]),
                                1 => (c[2], c[3]),
                                _ => (lin2(c[2], c[0]), lin2(c[3], c[1])),
                            };
                            let prod = monic_mul_small(&l[..n], &r[..n]);
                            for j in 0..m {
                                acc[t][j][0].mac(i128_to_f(prod[j][0]), e);
                                acc[t][j][1].mac(i128_to_f(prod[j][1]), e);
                            }
                        }
                    } else {
                        let v: [[Fq4; 4]; 2] = std::array::from_fn(|c| {
                            let fc = fc0 + 2 * c;
                            if (fc << level) >= tree.real {
                                return PAD;
                            }
                            tree.fast_block(level, fc, &eq1, pw1.as_ref()).unwrap_or_else(|| {
                                tree.nodes(level, fc, &mut ch, &mut scratch);
                                block_sums(&ch, &eq1)
                            })
                        });
                        let v2: [Fq4; 4] = std::array::from_fn(|j| v[1][j] + v[1][j] - v[0][j]);
                        for &t in ts {
                            let vt = if t == 2 { v2 } else { v[t] };
                            gi[t] = gi[t] + summand(alpha, e, vt);
                        }
                    }
                }
                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if let Some(k) = kern.as_mut() {
                    // SAFETY: as above.
                    extra = unsafe { k.take() };
                }
                #[cfg(target_arch = "x86_64")]
                if let Some(k) = kern_avx2.as_mut() {
                    // SAFETY: as above.
                    extra = unsafe { k.take() };
                }
                #[cfg(target_arch = "aarch64")]
                if let Some(k) = kern_neon.as_mut() {
                    extra = k.take();
                }
                #[cfg(target_arch = "aarch64")]
                if let Some(k) = kern_ilp.as_mut() {
                    extra = k.take();
                }
                let eh = eq.hi[h];
                es = es + eh * ei;
                for &t in ts {
                    g[t] = g[t] + eh * (gi[t] + finish(&acc[t], &extra[t], ep));
                }
            }
            (g, es)
        });
        let (g, es) = parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
            (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
        });
        self.finish_round(g, es, alpha, sum01)
    }

    /// Stream round 1 of an implicit layer at `level == 0` (`rs = [r_0]`, `e_0 = 1 - r_0`,
    /// `e_1 = r_0`). On a plain `u` (8 real keys without overrides), `p_L = p_R = 1` and
    /// `q_L(t) = gamma - (e_0 a_0 + e_1 a_1)`, `q_R(t) = gamma - (e_0 b_0 + e_1 b_1)`, so
    /// `q_L + q_R + alpha q_L q_R` expands in `{1, e_0, e_1, e_0^2, e_0 e_1, e_1^2}` into five
    /// small-integer `F_{q^2}` quantities accumulated against `eq_lo[u]` with zero `Fq4 x Fq4`
    /// multiplications per `u`.
    fn stream_round1_level0_poly(&self, alpha: Fq4, sum01: Fq4) -> [Fq4; 4] {
        let tree = self.tree;
        let leaves = tree.leaves.as_ref().expect("implicit levels need leaves");
        let gamma = leaves.gamma;
        let r0 = self.rs[0];
        let e0 = Fq4::ONE - r0;
        let e1 = r0;
        let eqr = [e0, e1];
        let eq = SplitEq::new(&self.z[2..]);
        let skip1 = self.known_sum();
        let ts: &[usize] = if skip1 { &[0, 2] } else { &[0, 1, 2] };
        let lo_n = 1usize << eq.lo_bits;
        let len = self.real_blocks(8);

        let c_const = (gamma + gamma) + alpha * (gamma * gamma);
        let one_ag = Fq4::ONE + alpha * gamma;
        let coeffs: [Fq4; 5] = [
            Fq4::ZERO - one_ag * e0,
            Fq4::ZERO - one_ag * e1,
            alpha * (e0 * e0),
            alpha * (e0 * e1),
            alpha * (e1 * e1),
        ];
        let finish = |a: &[[Fq4; 2]; 5], b: &[[Fq4; 2]; 5], ep: Fq4| -> Fq4 {
            let mut sum = c_const * ep;
            for j in 0..5 {
                let term = (a[j][0] + b[j][0]) + mul_u(a[j][1] + b[j][1]);
                sum = sum + coeffs[j] * term;
            }
            sum
        };

        let parts = par_map_range(self.threads, len.div_ceil(lo_n), |blo, bhi| {
            let mut ch = vec![Fraction::ZERO; 4];
            let mut scratch = Vec::new();
            let mut g = [Fq4::ZERO; 3];
            let mut es = Fq4::ZERO;
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            // SAFETY: `simd_summand` checked AVX-512 IFMA.
            let mut kern = simd_summand()
                .then(|| unsafe { ifma::GkrRound1Level0Ifma8::new_with_small(tree.small_x) });
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `avx2_gkr_enabled` checked AVX2 + BMI2 + ADX.
            let mut kern_avx2 = avx2_gkr_enabled()
                .then(|| unsafe { avx2::GkrRound1Level0Avx2::new_with_small(tree.small_x) });
            let mut acc = ilp::GkrRound1Level0Acc::new();

            for h in blo..bhi {
                let first = h * lo_n;
                let end = len.min(first + lo_n);
                let mut gi = [Fq4::ZERO; 3];
                let mut ei = Fq4::ZERO;
                let mut ep = Fq4::ZERO;
                let mut u = first;
                while u < end {
                    let e = eq.lo[u - first];
                    let k0 = 8 * u;
                    #[cfg(all(
                        target_arch = "x86_64",
                        not(feature = "no-avx512"),
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    if let Some(k) = kern.as_mut() {
                        if u + 8 <= end && leaves.plain(k0, k0 + 64) {
                            let e8 = &eq.lo[u - first..u - first + 8];
                            let s8 = e8.iter().fold(Fq4::ZERO, |a, &x| a + x);
                            ei = ei + s8;
                            ep = ep + s8;
                            // SAFETY: as above.
                            unsafe { k.add8(&leaves.keys[k0..k0 + 64], e8, !skip1) };
                            u += 8;
                            continue;
                        }
                    }
                    #[cfg(target_arch = "x86_64")]
                    if let Some(k) = kern_avx2.as_mut() {
                        if u + 4 <= end && leaves.plain(k0, k0 + 32) {
                            let e4 = &eq.lo[u - first..u - first + 4];
                            let s4 = e4.iter().fold(Fq4::ZERO, |a, &x| a + x);
                            ei = ei + s4;
                            ep = ep + s4;
                            // SAFETY: as above.
                            unsafe { k.add4(&leaves.keys[k0..k0 + 32], e4, !skip1) };
                            u += 4;
                            continue;
                        }
                    }
                    u += 1;
                    ei = ei + e;
                    if leaves.plain(k0, k0 + 8) {
                        ep = ep + e;
                        acc.add1(&leaves.keys[k0..k0 + 8], e, !skip1);
                    } else {
                        let v: [[Fq4; 4]; 2] = std::array::from_fn(|c| {
                            let fc = k0 + 4 * c;
                            if fc >= tree.real {
                                return PAD;
                            }
                            tree.fast_block(0, fc, &eqr, None).unwrap_or_else(|| {
                                tree.nodes(0, fc, &mut ch, &mut scratch);
                                block_sums(&ch, &eqr)
                            })
                        });
                        let v2: [Fq4; 4] = std::array::from_fn(|j| v[1][j] + v[1][j] - v[0][j]);
                        for &t in ts {
                            let vt = if t == 2 { v2 } else { v[t] };
                            gi[t] = gi[t] + summand(alpha, e, vt);
                        }
                    }
                }
                let a = acc.take();
                #[allow(unused_mut)]
                let mut b = [[[Fq4::ZERO; 2]; 5]; 3];
                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if let Some(k) = kern.as_mut() {
                    // SAFETY: as above.
                    b = unsafe { k.take() };
                }
                #[cfg(target_arch = "x86_64")]
                if let Some(k) = kern_avx2.as_mut() {
                    // SAFETY: as above.
                    b = unsafe { k.take() };
                }
                let eh = eq.hi[h];
                es = es + eh * ei;
                for &t in ts {
                    g[t] = g[t] + eh * (gi[t] + finish(&a[t], &b[t], ep));
                }
            }
            (g, es)
        });
        let (g, es) = parts.into_iter().fold(([Fq4::ZERO; 3], Fq4::ZERO), |(g, e), (pg, pe)| {
            (std::array::from_fn(|t| g[t] + pg[t]), e + pe)
        });
        self.finish_round(g, es, alpha, sum01)
    }
}

/// Scalar sequential [`block_sums`].
pub(super) fn block_sums_scalar(ch: &[Fraction], eqr: &[Fq4]) -> [Fq4; 4] {
    let mut acc = [Fq4::ZERO; 4];
    for (b, &e) in eqr.iter().enumerate() {
        let (l, r) = (ch[2 * b], ch[2 * b + 1]);
        acc[0] = acc[0] + e * l.numerator;
        acc[1] = acc[1] + e * r.numerator;
        acc[2] = acc[2] + e * l.denominator;
        acc[3] = acc[3] + e * r.denominator;
    }
    acc
}

/// Batch `[sum e_b p_L, sum e_b p_R, sum e_b q_L, sum e_b q_R]` over `out.len()` consecutive
/// blocks of `block` fractions, using SIMD multilinear lerp when `rs.len() == 1 || rs.len() == 2`.
fn fill_block_sums_slice(
    vals: &[Fraction],
    block: usize,
    rs: &[Fq4],
    eqr: &[Fq4],
    out: &mut [std::mem::MaybeUninit<[Fq4; 4]>],
) {
    if rs.len() == 1 || rs.len() == 2 {
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if simd_summand() {
            // SAFETY: `simd_summand` checked AVX-512 IFMA.
            unsafe { ifma::block_sums_lerp_ifma(vals, rs, out) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if avx2_gkr_enabled() {
            // SAFETY: `avx2_gkr_enabled` checked AVX2.
            unsafe { avx2::block_sums_lerp_avx2(vals, rs, out) };
            return;
        }
    }
    for (k, o) in out.iter_mut().enumerate() {
        o.write(block_sums(&vals[k * block..(k + 1) * block], eqr));
    }
}

/// `[sum e_b p_L, sum e_b p_R, sum e_b q_L, sum e_b q_R]` over the pairs `b` of `ch`.
fn block_sums(ch: &[Fraction], eqr: &[Fq4]) -> [Fq4; 4] {
    if eqr.len() == 1 {
        // No bound variables: the weight is `eq() = 1`.
        return [ch[0].numerator, ch[1].numerator, ch[0].denominator, ch[1].denominator];
    }
    #[cfg(target_arch = "x86_64")]
    {
        return ilp::block_sums_ilp(ch, eqr);
    }
    #[cfg(target_arch = "aarch64")]
    match a64_summand_mode() {
        A64GkrMode::Neon => return neon::block_sums_neon(ch, eqr),
        A64GkrMode::Ilp => return ilp::block_sums_ilp(ch, eqr),
        A64GkrMode::Scalar => {}
    }
    #[allow(unreachable_code)]
    block_sums_scalar(ch, eqr)
}

/// Streaming counterpart of the reference tree prover (same transcript, same output).
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_tree_stream(
    tree_kind: Tree,
    tree: &mut StreamTree<'_>,
    slots: &[LayerSlots],
    s: &[Fq4],
    mut p: Masked,
    mut q: Masked,
    tr: &mut Transcript,
    challenges: &mut Vec<Fq4>,
    cap_log: usize,
    threads: usize,
) -> TreeOutput {
    let mut shared_bufs = LayerBufs::default();
    let mut point: Vec<Fq4> = Vec::new();
    let mut layers = Vec::with_capacity(slots.len());
    let mut claims = Vec::with_capacity(slots.len());
    for (d, slot) in slots.iter().enumerate().take(tree.vars) {
        debug_assert_eq!(point.len(), d);
        let alpha = tr.challenge_fq4(ALPHA_LABEL);
        challenges.push(alpha);
        let pad = p.pad_value(s) + alpha * q.pad_value(s);
        let layer_t0 = crate::clock::Instant::now();
        let bufs_in = std::mem::take(&mut shared_bufs);
        let mut lp = LayerProver::with_bufs(&*tree, &point, cap_log, threads, bufs_in);
        let (lp_level, lp_stream) = (lp.level, lp.stream_rounds);
        let mut rounds = Vec::with_capacity(d);
        let mut r_point = Vec::with_capacity(d);
        let (mask_sum, rho, running) = if d > 0 {
            let mask = CubicUniSumMask4::from_scalars(&s[slot.mask..slot.mask + 1 + 3 * d]).expect("mask layout");
            let g = mask.total_sum();
            tr.absorb_ext(g);
            let rho = tr.challenge_fq4_nonzero(RHO_LABEL);
            challenges.push(rho);
            let mut prefix = mask.c0;
            let mut suffix = mask.coeffs[1..].iter().fold(Fq4::ZERO, |a, c| a + c[0] + c[1] + c[2]);
            let mut running = p.hat + alpha * q.hat + rho * g;
            let mut half = Fq4::ONE;
            for i in 0..d {
                half = half * pow2(1).inv();
                let c = mask.coeffs[i];
                let g_ev = mask_round(d, i, c, prefix, suffix);
                let ph = pad * half;
                let f = lp.round(alpha, running - (ph + ph) - rho * (g_ev[0] + g_ev[1]));
                let h: [Fq4; 4] = std::array::from_fn(|t| f[t] + pad * half + rho * g_ev[t]);
                debug_assert_eq!(h[0] + h[1], running);
                tr.absorb_cubic_round_poly_ext(&h);
                let r = tr.challenge_fq4(ROUND_LABEL);
                challenges.push(r);
                running = eval_deg3_ext(&h, r);
                rounds.push([h[0], h[2], h[3]]);
                r_point.push(r);
                prefix = prefix + c[0] * r + c[1] * r * r + c[2] * r * r * r;
                if i + 1 < d {
                    let n = mask.coeffs[i + 1];
                    suffix = suffix - n[0] - n[1] - n[2];
                }
                lp.bind(r);
            }
            (Some(g), rho, running)
        } else {
            (None, Fq4::ZERO, p.hat + alpha * q.hat)
        };
        let v = lp.values();
        let prof = lp.prof.get();
        shared_bufs = lp.into_bufs();
        tree.take_stored_level(lp_level);
        if profile_enabled() {
            eprintln!(
                "gkr_layer tree={tree_kind:?} d={d} level={lp_level} stream_rounds={lp_stream} s={:.4} stream={:.4} materialize={:.4} rounds={:.4} bind={:.4}",
                layer_t0.elapsed().as_secs_f64(),
                prof[0],
                prof[1],
                prof[2],
                prof[3]
            );
        }
        let eq = eq_eval(&point, &r_point);
        let delta: [Fq4; 4] = std::array::from_fn(|i| s[slot.delta + i]);
        let products: [[Fq4; 2]; 3] = std::array::from_fn(|j| {
            let (a, b) = TUPLES[j];
            [delta[a] * delta[b] - s[slot.mu + 2 * j], v[a] * delta[b] + v[b] * delta[a] - s[slot.mu + 2 * j + 1]]
        });
        for pr in &products {
            absorb_all(tr, pr);
        }
        let chi = tr.challenge_fq4_nonzero(CHI_LABEL);
        challenges.push(chi);
        let children: [Fq4; 4] = std::array::from_fn(|i| delta[i] + chi * v[i]);
        absorb_all(tr, &children);
        let beta = tr.challenge_fq4(CHILD_LABEL);
        challenges.push(beta);
        let (claim, np, nq) =
            finish_layer(tree_kind, d, slot, alpha, rho, eq, running, &r_point, chi, beta, &products, &children, &p, &q);
        r_point.insert(0, beta);
        point = r_point;
        p = np;
        q = nq;
        claims.push(claim);
        layers.push(ZkGkrLayer { mask_sum, rounds, products, children });
    }
    TreeOutput { layers, claims, point, p, q }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zk::ZkRng;

    /// Packed keys over the whole key and value range, with extreme lanes.
    fn keys(n: usize, tag: u64) -> Vec<u32> {
        let mut x = crate::zk::Shake256Rng::from_seed(b"gkr-stream-kernel-test", &[tag as u8; 64]);
        (0..n)
            .map(|i| match i % 11 {
                0 => KEY_MASK | (255 << PACKED_VALUE_SHIFT),
                1 => 0,
                _ => (x.next_u32() & KEY_MASK) | ((x.next_u32() % 256) << PACKED_VALUE_SHIFT),
            })
            .collect()
    }

    fn gamma(tag: u64) -> Fq4 {
        let mut xof = crate::xof::Shake256::new();
        xof.absorb(b"gkr-stream-kernel-gamma");
        xof.absorb(&tag.to_le_bytes());
        Fq4::sample_uniform(&mut xof)
    }

    /// Nodes of `level` over plain keys by combining leaves.
    fn nodes_direct(k: &[u32], g: Fq4, level: usize) -> Vec<Fraction> {
        let mut leaves: Vec<Fraction> =
            k.iter().map(|&k| Fraction { numerator: Fq4::ONE, denominator: g - Fq4::from_fq2(key_fq2(k)) }).collect();
        for _ in 0..level {
            leaves = leaves.as_chunks::<2>().0.iter().map(|c| c[0].combine(c[1])).collect();
        }
        leaves
    }

    #[test]
    fn gkr_node_polynomials_match_direct_combination() {
        for level in 1..=POLY_MAX_LEVEL {
            let n = 1usize << level;
            let k = keys(16 * n, level as u64);
            let g = gamma(level as u64);
            let gp = GammaPowers::new(g);
            let direct = nodes_direct(&k, g, level);
            for (i, d) in direct.iter().enumerate() {
                assert_eq!(ImageLeaves::poly_node(&k[i * n..(i + 1) * n], &gp), *d, "level {level} node {i}");
            }
        }
    }

    #[test]
    fn gkr_fast_and_poly_blocks_match_direct_sums() {
        for level in 0..=POLY_MAX_LEVEL {
            let n = 1usize << level;
            let pairs = 8usize;
            let k = keys(2 * pairs * n, 10 + level as u64);
            let g = gamma(10 + level as u64);
            let leaves = ImageLeaves { keys: &k, overrides: &[], gamma: g };
            let eqr: Vec<Fq4> = (0..pairs).map(|b| gamma(100 + b as u64)).collect();
            let direct = block_sums(&nodes_direct(&k, g, level), &eqr);
            let got = if level <= 1 {
                leaves.fast_block(level, 0, &eqr)
            } else {
                leaves.poly_block(0, &PolyWeights::new(level, &eqr, &GammaPowers::new(g)))
            };
            assert_eq!(got, direct, "level {level}");
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    #[test]
    fn gkr_ifma_kernels_match_scalar() {
        if !crate::simd::ifma_allowed() {
            return;
        }
        let top = Fq4::from_base_coeffs(
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
        );
        let g = gamma(7);
        let gp = GammaPowers::new(g);
        let gp_top = GammaPowers::new(top);
        // SAFETY: `ifma_allowed()` checked above.
        let gl = unsafe { ifma::GkrGammaLimbsIfma::new(&gp.pw, &gp.dpw) };
        let gl_top = unsafe { ifma::GkrGammaLimbsIfma::new(&gp_top.pw, &gp_top.dpw) };

        // 1. Persistent base=2 + Karatsuba-9 node_values_ifma across levels 2..=6, odd/unaligned/max/zero.
        for level in 2..=6 {
            for cnt in [1usize, 3, 7, 8, 9, 19] {
                let raw = keys(3 + (cnt << level), 20 + (level * 31 + cnt) as u64);
                let ks = &raw[3..3 + (cnt << level)];
                assert_eq!(
                    node_values_ifma(ks, level, &gl),
                    nodes_direct(ks, g, level),
                    "nodes at level {level} cnt {cnt}"
                );
            }
            let max_keys = vec![KEY_MASK | (255 << PACKED_VALUE_SHIFT); 9 << level];
            assert_eq!(
                node_values_ifma(&max_keys, level, &gl_top),
                nodes_direct(&max_keys, top, level),
                "max nodes at level {level}"
            );
            let zero_keys = vec![0u32; 9 << level];
            assert_eq!(
                node_values_ifma(&zero_keys, level, &gl),
                nodes_direct(&zero_keys, g, level),
                "zero nodes at level {level}"
            );
        }

        // 2. Leaf and level-1 sums across nb=1,2,3,8,16,32 including all-max worst case.
        for level in 0..=1 {
            for nb in [1usize, 2, 3, 8, 16, 32] {
                let span = (2 * nb) << level;
                let k = keys(13 * span, 40 + nb as u64);
                let eqr: Vec<Fq4> = (0..nb).map(|b| if b == 0 { top } else { gamma(200 + b as u64) }).collect();
                let leaves = ImageLeaves { keys: &k, overrides: &[], gamma: g };
                let got = leaf_sums_ifma(&k, level, &eqr, g);
                for (h, v) in got.iter().enumerate() {
                    let want = leaves.fast_block(level, h * 2 * nb, &eqr);
                    assert_eq!(*v, want, "level {level} nb {nb} half-block {h}");
                }
                if nb == 2 || nb == 32 {
                    let max_k = vec![KEY_MASK | (255 << PACKED_VALUE_SHIFT); 9 * span];
                    let max_eqr = vec![top; nb];
                    let max_leaves = ImageLeaves { keys: &max_k, overrides: &[], gamma: top };
                    let got_max = leaf_sums_ifma(&max_k, level, &max_eqr, top);
                    for (h, v) in got_max.iter().enumerate() {
                        assert_eq!(*v, max_leaves.fast_block(level, h * 2 * nb, &max_eqr));
                    }
                    let small_k: Vec<u32> = k.iter().map(|&v| v & !avx2::SMALL_X_FORBID).collect();
                    let small_leaves = ImageLeaves { keys: &small_k, overrides: &[], gamma: top };
                    let got_small = leaf_sums_ifma(&small_k, level, &max_eqr, top);
                    for (h, v) in got_small.iter().enumerate() {
                        assert_eq!(*v, small_leaves.fast_block(level, h * 2 * nb, &max_eqr));
                    }
                }
            }
        }

        // 3. Karatsuba-9 fold kernels (random, all-max, zero, odd lengths).
        let src: Vec<[Fq4; 4]> = (0..23)
            .map(|i| core::array::from_fn(|j| match (i + j) % 5 {
                0 => top,
                1 => Fq4::ZERO,
                _ => gamma(500 + (4 * i + j) as u64),
            }))
            .collect();
        for &r in &[gamma(600), top, Fq4::ZERO] {
            for out_len in [1usize, 7, 8, 9, 11] {
                let mut got = vec![[Fq4::ZERO; 4]; out_len];
                unsafe { ifma::gkr_fold_pairs_ifma(&src[1..1 + 2 * out_len], r, &mut got) };
                for (k, o) in got.iter().enumerate() {
                    for j in 0..4 {
                        assert_eq!(o[j], lerp(src[1 + 2 * k][j], src[1 + 2 * k + 1][j], r));
                    }
                }
                let mut two_a: Vec<[Fq4; 4]> = (0..out_len).map(|k| src[1 + 2 * k]).collect();
                let two_b: Vec<[Fq4; 4]> = (0..out_len).map(|k| src[1 + 2 * k + 1]).collect();
                unsafe { ifma::gkr_fold_two_in_place_ifma(&mut two_a, &two_b, r) };
                assert_eq!(two_a, got);
            }
        }

        // 4. Un-negated small-int GkrRound0SumsIfma8 at levels 0 and 1 (with1 false/true, max/zero/random).
        for level in 0..=1 {
            let n = 1usize << level;
            let m = 2 * n;
            for with1 in [false, true] {
                for mode in 0..3 {
                    let count = 24usize;
                    let mut ks = match mode {
                        0 => vec![0u32; 4 * count * n],
                        1 => vec![KEY_MASK | (255 << PACKED_VALUE_SHIFT); 4 * count * n],
                        _ => keys(4 * count * n, 700 + (level * 10 + mode) as u64),
                    };
                    if mode == 2 {
                        // Mix max and zero lanes to stress signed diffs in t = 2.
                        for i in 0..4 * n {
                            ks[i] = KEY_MASK | (255 << PACKED_VALUE_SHIFT);
                            ks[4 * n + i] = 0;
                        }
                    }
                    let eq_lo: Vec<Fq4> = (0..count)
                        .map(|u| if mode == 1 || u % 5 == 0 { top } else { gamma(800 + u as u64) })
                        .collect();
                    let mut r0 = unsafe { ifma::GkrRound0SumsIfma8::new(level) };
                    for u in (0..count).step_by(8) {
                        unsafe { r0.add8(&ks[4 * u * n..4 * (u + 8) * n], &eq_lo[u..u + 8], with1) };
                    }
                    let got_r0 = unsafe { r0.take() };
                    let mut acc = [[[BaseMac::default(); 2]; 4]; 3];
                    for (u, &e) in eq_lo.iter().enumerate() {
                        let k0 = 4 * u * n;
                        let c: [[[i64; 2]; 2]; 4] =
                            core::array::from_fn(|q| child_small(&ks[k0 + q * n..k0 + (q + 1) * n]));
                        let lin2 = |c1: [[i64; 2]; 2], c0: [[i64; 2]; 2]| -> [[i64; 2]; 2] {
                            core::array::from_fn(|j| core::array::from_fn(|p| 2 * c1[j][p] - c0[j][p]))
                        };
                        for t in 0..3 {
                            if t == 1 && !with1 {
                                continue;
                            }
                            let (l, r) = match t {
                                0 => (c[0], c[1]),
                                1 => (c[2], c[3]),
                                _ => (lin2(c[2], c[0]), lin2(c[3], c[1])),
                            };
                            let prod = monic_mul_small(&l[..n], &r[..n]);
                            for j in 0..m {
                                acc[t][j][0].mac(i128_to_f(prod[j][0]), e);
                                acc[t][j][1].mac(i128_to_f(prod[j][1]), e);
                            }
                        }
                    }
                    for t in 0..3 {
                        for j in 0..m {
                            assert_eq!(
                                got_r0[t][j][0],
                                acc[t][j][0].reduce(),
                                "ifma r0 level={level} with1={with1} mode={mode} t={t} j={j} re"
                            );
                            assert_eq!(
                                got_r0[t][j][1],
                                acc[t][j][1].reduce(),
                                "ifma r0 level={level} with1={with1} mode={mode} t={t} j={j} im"
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gkr_avx2_kernels_match_scalar() {
        if !crate::simd::avx2_bmi2_adx_allowed() {
            return;
        }
        let top = Fq4::from_base_coeffs(
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
        );
        let g = gamma(7);
        let gp = GammaPowers::new(g);
        let gp_top = GammaPowers::new(top);
        // SAFETY: `avx2_bmi2_adx_allowed()` checked above.
        let gl = unsafe { avx2::GkrGammaLimbsAvx2::new(&gp.pw, &gp.dpw) };
        let gl_top = unsafe { avx2::GkrGammaLimbsAvx2::new(&gp_top.pw, &gp_top.dpw) };

        let node_values_avx2 = |ks: &[u32], level: usize, gl: &avx2::GkrGammaLimbsAvx2| -> Vec<Fraction> {
            let n_vals = ks.len() >> level;
            let mut buf = crate::pool::alloc_uninit_vec::<Fraction>(n_vals);
            // SAFETY: `avx2_bmi2_adx_allowed()` checked above.
            unsafe { avx2::node_values_avx2_into(ks, level, gl, &mut buf) };
            // SAFETY: `node_values_avx2_into` initialized all `n_vals` slots.
            unsafe { crate::pool::assume_init_vec(buf) }
        };

        // 1. Persistent node_values_avx2 across levels 2..=6, odd/unaligned/max/zero.
        for level in 2..=6 {
            for cnt in [1usize, 3, 4, 5, 7, 9, 17] {
                let raw = keys(3 + (cnt << level), 20 + (level * 31 + cnt) as u64);
                let ks = &raw[3..3 + (cnt << level)];
                assert_eq!(
                    node_values_avx2(ks, level, &gl),
                    nodes_direct(ks, g, level),
                    "avx2 nodes at level {level} cnt {cnt}"
                );
            }
            let max_keys = vec![KEY_MASK | (255 << PACKED_VALUE_SHIFT); 5 << level];
            assert_eq!(
                node_values_avx2(&max_keys, level, &gl_top),
                nodes_direct(&max_keys, top, level),
                "avx2 max nodes at level {level}"
            );
            let zero_keys = vec![0u32; 5 << level];
            assert_eq!(
                node_values_avx2(&zero_keys, level, &gl),
                nodes_direct(&zero_keys, g, level),
                "avx2 zero nodes at level {level}"
            );
        }

        // 2. Leaf and level-1 sums across nb=1,2,3,8,16,32 including all-max worst case.
        for level in 0..=1 {
            for nb in [1usize, 2, 3, 8, 16, 32] {
                let span = (2 * nb) << level;
                let k = keys(9 * span, 40 + nb as u64);
                let eqr: Vec<Fq4> =
                    (0..nb).map(|b| if b == 0 { top } else { gamma(200 + b as u64) }).collect();
                let leaves = ImageLeaves { keys: &k, overrides: &[], gamma: g };
                let got = leaf_sums_avx2(&k, level, &eqr, g);
                for (h, v) in got.iter().enumerate() {
                    let want = leaves.fast_block(level, h * 2 * nb, &eqr);
                    assert_eq!(*v, want, "avx2 leaf level {level} nb {nb} half-block {h}");
                }
                if nb == 2 || nb == 8 || nb == 32 {
                    let max_k = vec![KEY_MASK | (255 << PACKED_VALUE_SHIFT); 5 * span];
                    let max_eqr = vec![top; nb];
                    let max_leaves = ImageLeaves { keys: &max_k, overrides: &[], gamma: top };
                    let got_max = leaf_sums_avx2(&max_k, level, &max_eqr, top);
                    for (h, v) in got_max.iter().enumerate() {
                        assert_eq!(*v, max_leaves.fast_block(level, h * 2 * nb, &max_eqr));
                    }
                    let mut small_k: Vec<u32> = k.iter().map(|&v| v & !avx2::SMALL_X_FORBID).collect();
                    for v in small_k.iter_mut().take(span) {
                        *v = 0x3FFF | (255 << PACKED_VALUE_SHIFT);
                    }
                    let small_leaves = ImageLeaves { keys: &small_k, overrides: &[], gamma: top };
                    let got_small = leaf_sums_avx2(&small_k, level, &max_eqr, top);
                    for (h, v) in got_small.iter().enumerate() {
                        assert_eq!(*v, small_leaves.fast_block(level, h * 2 * nb, &max_eqr));
                    }
                }
            }
        }

        // 3. Fold kernels (random, all-max, zero, odd lengths).
        let src: Vec<[Fq4; 4]> = (0..23)
            .map(|i| {
                core::array::from_fn(|j| match (i + j) % 5 {
                    0 => top,
                    1 => Fq4::ZERO,
                    _ => gamma(500 + (4 * i + j) as u64),
                })
            })
            .collect();
        for &r in &[gamma(600), top, Fq4::ZERO] {
            for out_len in [1usize, 3, 4, 5, 9, 11] {
                let mut got = vec![[Fq4::ZERO; 4]; out_len];
                unsafe { avx2::gkr_fold_pairs_avx2(&src[1..1 + 2 * out_len], r, &mut got) };
                for (k, o) in got.iter().enumerate() {
                    for j in 0..4 {
                        assert_eq!(o[j], lerp(src[1 + 2 * k][j], src[1 + 2 * k + 1][j], r));
                    }
                }
                let mut two_a: Vec<[Fq4; 4]> = (0..out_len).map(|k| src[1 + 2 * k]).collect();
                let two_b: Vec<[Fq4; 4]> = (0..out_len).map(|k| src[1 + 2 * k + 1]).collect();
                unsafe { avx2::gkr_fold_two_in_place_avx2(&mut two_a, &two_b, r) };
                assert_eq!(two_a, got);
            }
        }

        // 4. GkrRound0SumsAvx2 at levels 0 and 1 (with1 false/true, max/zero/random/small_x).
        for level in 0..=1 {
            let n = 1usize << level;
            let m = 2 * n;
            for with1 in [false, true] {
                for mode in 0..4 {
                    let count = 16usize;
                    let mut ks = match mode {
                        0 => vec![0u32; 4 * count * n],
                        1 => vec![KEY_MASK | (255 << PACKED_VALUE_SHIFT); 4 * count * n],
                        3 => keys(4 * count * n, 750 + level as u64)
                            .into_iter()
                            .map(|v| v & !avx2::SMALL_X_FORBID)
                            .collect(),
                        _ => keys(4 * count * n, 700 + (level * 10 + mode) as u64),
                    };
                    if mode == 2 {
                        for i in 0..4 * n {
                            ks[i] = KEY_MASK | (255 << PACKED_VALUE_SHIFT);
                            ks[4 * n + i] = 0;
                        }
                    } else if mode == 3 {
                        for i in 0..4 * n {
                            ks[i] = 0x3FFF | (255 << PACKED_VALUE_SHIFT);
                            ks[4 * n + i] = 0;
                        }
                    }
                    let eq_lo: Vec<Fq4> = (0..count)
                        .map(|u| if mode == 1 || u % 5 == 0 { top } else { gamma(800 + u as u64) })
                        .collect();
                    let small_x = mode == 0 || mode == 3;
                    let mut r0 = unsafe { avx2::GkrRound0SumsAvx2::new_with_small(level, small_x) };
                    for u in (0..count).step_by(4) {
                        unsafe { r0.add4(&ks[4 * u * n..4 * (u + 4) * n], &eq_lo[u..u + 4], with1) };
                    }
                    let got_r0 = unsafe { r0.take() };
                    let mut acc = [[[BaseMac::default(); 2]; 4]; 3];
                    for (u, &e) in eq_lo.iter().enumerate() {
                        let k0 = 4 * u * n;
                        let c: [[[i64; 2]; 2]; 4] =
                            core::array::from_fn(|q| child_small(&ks[k0 + q * n..k0 + (q + 1) * n]));
                        let lin2 = |c1: [[i64; 2]; 2], c0: [[i64; 2]; 2]| -> [[i64; 2]; 2] {
                            core::array::from_fn(|j| core::array::from_fn(|p| 2 * c1[j][p] - c0[j][p]))
                        };
                        for t in 0..3 {
                            if t == 1 && !with1 {
                                continue;
                            }
                            let (l, r) = match t {
                                0 => (c[0], c[1]),
                                1 => (c[2], c[3]),
                                _ => (lin2(c[2], c[0]), lin2(c[3], c[1])),
                            };
                            let prod = monic_mul_small(&l[..n], &r[..n]);
                            for j in 0..m {
                                acc[t][j][0].mac(i128_to_f(prod[j][0]), e);
                                acc[t][j][1].mac(i128_to_f(prod[j][1]), e);
                            }
                        }
                    }
                    for t in 0..3 {
                        for j in 0..m {
                            assert_eq!(
                                got_r0[t][j][0],
                                acc[t][j][0].reduce(),
                                "avx2 r0 level={level} with1={with1} mode={mode} t={t} j={j} re"
                            );
                            assert_eq!(
                                got_r0[t][j][1],
                                acc[t][j][1].reduce(),
                                "avx2 r0 level={level} with1={with1} mode={mode} t={t} j={j} im"
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn gkr_neon_kernels_match_scalar() {
        let top = Fq4::from_base_coeffs(
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
        );
        let g = gamma(7);
        let gp = GammaPowers::new(g);
        let gl = neon::GkrGammaLimbsNeon::new(&gp.pw, &gp.dpw);
        for level in 2..=5 {
            let k = keys(19 << level, 20 + level as u64);
            assert_eq!(neon::node_values_neon(&k, level, &gl), nodes_direct(&k, g, level), "nodes at level {level}");
        }
        // Leaf and level-1 blocks, including worst-case 128-pair accumulations with `P - 1` weights.
        for level in 0..=1 {
            for nb in [1usize, 3, 8, 64, 128] {
                let span = (2 * nb) << level;
                let mut k = keys(5 * span, 40 + nb as u64);
                if nb == 128 {
                    k.fill(KEY_MASK | (255 << PACKED_VALUE_SHIFT));
                }
                let eqr: Vec<Fq4> = (0..nb).map(|b| if b % 3 == 0 { top } else { gamma(200 + b as u64) }).collect();
                let leaves = ImageLeaves { keys: &k, overrides: &[], gamma: if nb == 128 { top } else { g } };
                let lw = neon::LeafWeightsNeon::new(&eqr, leaves.gamma);
                for h in 0..5 {
                    let ks = &k[h * span..(h + 1) * span];
                    let got = if level == 0 {
                        neon::leaf_block_neon(ks, &lw)
                    } else {
                        neon::level1_block_neon(ks, &lw)
                    };
                    let want = leaves.fast_block(level, h * 2 * nb, &eqr);
                    assert_eq!(got, want, "level {level} nb {nb} h {h}");
                }
            }
        }
        // PolyWeightsNeon at levels 2 and 3.
        for level in 2..=3 {
            let n = 1usize << level;
            for nb in [1usize, 4, 9] {
                let k = keys(6 * nb * n, 70 + level as u64 + nb as u64);
                let eqr: Vec<Fq4> = (0..nb).map(|b| if b == 0 { top } else { gamma(300 + b as u64) }).collect();
                let leaves = ImageLeaves { keys: &k, overrides: &[], gamma: g };
                let pw = PolyWeights::new(level, &eqr, &gp);
                let pwn = neon::PolyWeightsNeon::from_poly_weights(&pw).unwrap();
                for h in 0..3 {
                    let first = h * 2 * nb;
                    assert_eq!(neon::poly_block_neon(&k, first, &pwn), leaves.poly_block(first, &pw));
                }
            }
        }
        // `block_sums_neon`, `gkr_fold_pairs_neon`, `GkrSummand2`, and `GkrRound0Sums2`.
        let ch = nodes_direct(&keys(32, 99), g, 1);
        let eqr: Vec<Fq4> = (0..8).map(|b| if b == 1 { top } else { gamma(400 + b) }).collect();
        let mut want_bs = [Fq4::ZERO; 4];
        for (b, &e) in eqr.iter().enumerate() {
            want_bs[0] = want_bs[0] + e * ch[2 * b].numerator;
            want_bs[1] = want_bs[1] + e * ch[2 * b + 1].numerator;
            want_bs[2] = want_bs[2] + e * ch[2 * b].denominator;
            want_bs[3] = want_bs[3] + e * ch[2 * b + 1].denominator;
        }
        assert_eq!(neon::block_sums_neon(&ch, &eqr), want_bs);

        let src: Vec<[Fq4; 4]> = (0..11)
            .map(|i| core::array::from_fn(|j| if (i + j) % 4 == 0 { top } else { gamma(500 + (4 * i + j) as u64) }))
            .collect();
        let r = gamma(600);
        let mut fold_got = vec![[Fq4::ZERO; 4]; 5];
        neon::gkr_fold_pairs_neon(&src, r, &mut fold_got);
        for (k, o) in fold_got.iter().enumerate() {
            for j in 0..4 {
                assert_eq!(o[j], lerp(src[2 * k][j], src[2 * k + 1][j], r));
            }
        }
        let mut two_a: Vec<[Fq4; 4]> = (0..5).map(|k| src[2 * k]).collect();
        let two_b: Vec<[Fq4; 4]> = (0..5).map(|k| src[2 * k + 1]).collect();
        neon::gkr_fold_two_in_place_neon(&mut two_a, &two_b, r);
        assert_eq!(two_a, fold_got);

        let alpha = gamma(601);
        let mut sum2 = neon::GkrSummand2::new(alpha);
        let e2 = [top, gamma(602)];
        let v0: [[Fq4; 2]; 4] = core::array::from_fn(|j| [src[0][j], src[2][j]]);
        let v1: [[Fq4; 2]; 4] = core::array::from_fn(|j| [src[1][j], src[3][j]]);
        sum2.add2(&e2, &v0, &v1, false);
        let got_s = sum2.take();
        let mut want_s = [Fq4::ZERO; 3];
        for l in 0..2 {
            let p0: [Fq4; 4] = core::array::from_fn(|j| v0[j][l]);
            let p1: [Fq4; 4] = core::array::from_fn(|j| v1[j][l]);
            let p2: [Fq4; 4] = core::array::from_fn(|j| p1[j] + p1[j] - p0[j]);
            want_s[0] = want_s[0] + summand(alpha, e2[l], p0);
            want_s[1] = want_s[1] + summand(alpha, e2[l], p1);
            want_s[2] = want_s[2] + summand(alpha, e2[l], p2);
        }
        assert_eq!(got_s, want_s);

        for level in 0..=1 {
            let n = 1usize << level;
            let m = 2 * n;
            let k = keys(40 * n, 700 + level as u64);
            let eq_lo: Vec<Fq4> = (0..10).map(|u| if u == 0 { top } else { gamma(800 + u) }).collect();
            let mut r0 = neon::GkrRound0Sums2::new(level);
            for u in (0..10).step_by(2) {
                r0.add2(&k[4 * u * n..4 * (u + 2) * n], &eq_lo[u..u + 2], true);
            }
            let got_r0 = r0.take();
            let mut acc = [[[BaseMac::default(); 2]; 4]; 3];
            for (u, &e) in eq_lo.iter().enumerate() {
                let k0 = 4 * u * n;
                let c: [[[i64; 2]; 2]; 4] =
                    core::array::from_fn(|q| child_small(&k[k0 + q * n..k0 + (q + 1) * n]));
                let lin2 = |c1: [[i64; 2]; 2], c0: [[i64; 2]; 2]| -> [[i64; 2]; 2] {
                    core::array::from_fn(|j| core::array::from_fn(|p| 2 * c1[j][p] - c0[j][p]))
                };
                for t in 0..3 {
                    let (l, r) = match t {
                        0 => (c[0], c[1]),
                        1 => (c[2], c[3]),
                        _ => (lin2(c[2], c[0]), lin2(c[3], c[1])),
                    };
                    let prod = monic_mul_small(&l[..n], &r[..n]);
                    for j in 0..m {
                        acc[t][j][0].mac(i128_to_f(prod[j][0]), e);
                        acc[t][j][1].mac(i128_to_f(prod[j][1]), e);
                    }
                }
            }
            for t in 0..3 {
                for j in 0..m {
                    assert_eq!(got_r0[t][j][0], acc[t][j][0].reduce(), "r0 level {level} t {t} j {j} re");
                    assert_eq!(got_r0[t][j][1], acc[t][j][1].reduce(), "r0 level {level} t {t} j {j} im");
                }
            }
        }

        // Unaligned slice offsets and odd tail counts across all two-lane NEON kernels.
        for level in 2..=5 {
            for cnt in [1usize, 3, 5] {
                let raw = keys(3 + (cnt << level), 900 + (level * 10 + cnt) as u64);
                let ks = &raw[3..3 + (cnt << level)];
                assert_eq!(
                    neon::node_values_neon(ks, level, &gl),
                    nodes_direct(ks, g, level),
                    "neon odd/unaligned nodes level {level} cnt {cnt}"
                );
            }
        }
        for level in 0..=1 {
            for nb in [1usize, 3, 5] {
                let span = (2 * nb) << level;
                let raw = keys(3 + span, 950 + (level * 10 + nb) as u64);
                let ks = &raw[3..3 + span];
                let eqr: Vec<Fq4> = (0..nb).map(|b| if b == 0 { top } else { gamma(960 + b as u64) }).collect();
                let leaves = ImageLeaves { keys: ks, overrides: &[], gamma: g };
                let lw = neon::LeafWeightsNeon::new(&eqr, g);
                let got = if level == 0 {
                    neon::leaf_block_neon(ks, &lw)
                } else {
                    neon::level1_block_neon(ks, &lw)
                };
                assert_eq!(got, leaves.fast_block(level, 0, &eqr), "neon unaligned leaf level {level} nb {nb}");
            }
        }
        for out_len in [1usize, 2, 3, 4] {
            let mut fold_out = vec![[Fq4::ZERO; 4]; out_len];
            neon::gkr_fold_pairs_neon(&src[1..1 + 2 * out_len + 1], r, &mut fold_out);
            for (k, o) in fold_out.iter().enumerate() {
                for j in 0..4 {
                    assert_eq!(o[j], lerp(src[1 + 2 * k][j], src[1 + 2 * k + 1][j], r));
                }
            }
        }
        // Multi-chunk `poly_block_neon` across the `PAIR_CHUNK = 8` tile boundary.
        for level in 2..=3 {
            let n = 1usize << level;
            for pairs in [1usize, 7, 8, 9, 17] {
                let k = keys(2 * pairs * n, 970 + (level * 31 + pairs) as u64);
                let eqr: Vec<Fq4> =
                    (0..pairs).map(|b| if b == 0 { top } else { gamma(980 + b as u64) }).collect();
                let leaves = ImageLeaves { keys: &k, overrides: &[], gamma: g };
                let pw = PolyWeights::new(level, &eqr, &gp);
                let pwn = neon::PolyWeightsNeon::from_poly_weights(&pw).expect("poly weights neon");
                assert_eq!(
                    neon::poly_block_neon(&k, 0, &pwn),
                    leaves.poly_block(0, &pw),
                    "neon poly_block level {level} pairs {pairs}"
                );
            }
        }
    }

    #[test]
    fn gkr_ilp_kernels_match_scalar_random_and_worst_case() {
        let top = Fq4::from_base_coeffs(
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
        );
        let g = gamma(17);
        let gp = GammaPowers::new(g);
        let gp_top = GammaPowers::new(top);

        // 1. `combine_ilp1`, `combine4_ilp`, and `reduce_in_place_ilp4` (unit, general, worst-case, odd tails).
        let unit_fracs: [Fraction; 8] = core::array::from_fn(|i| Fraction {
            numerator: Fq4::ONE,
            denominator: if i % 2 == 0 { top } else { gamma(30 + i as u64) },
        });
        let gen_fracs: [Fraction; 8] = core::array::from_fn(|i| Fraction {
            numerator: if i < 2 { top } else { gamma(40 + i as u64) },
            denominator: if i % 3 == 0 { top } else { gamma(50 + i as u64) },
        });
        for fr in [&unit_fracs, &gen_fracs] {
            let a4 = [fr[0], fr[2], fr[4], fr[6]];
            let b4 = [fr[1], fr[3], fr[5], fr[7]];
            let got4 = ilp::combine4_ilp(a4, b4);
            for l in 0..4 {
                let want = a4[l].combine(b4[l]);
                assert_eq!(got4[l], want, "combine4 lane {l}");
                assert_eq!(ilp::combine_ilp1(a4[l], b4[l]), want, "combine1 lane {l}");
            }
        }
        for levels in 1..=3 {
            for groups in [1usize, 3, 4, 5, 7] {
                let len = groups << levels;
                let mut a: Vec<Fraction> = (0..len)
                    .map(|i| Fraction {
                        numerator: if i % 5 == 0 { Fq4::ONE } else if i % 7 == 0 { top } else { gamma(100 + i as u64) },
                        denominator: if i % 4 == 0 { top } else { gamma(200 + i as u64) },
                    })
                    .collect();
                let mut b = a.clone();
                ilp::reduce_in_place_ilp4(&mut a, levels);
                reduce_in_place_scalar(&mut b, levels);
                assert_eq!(a[..groups], b[..groups], "reduce_in_place levels {levels} groups {groups}");
            }
        }

        // 2. `poly_node4_ilp` and `node_values_ilp4` across levels 2..=5, odd tails, unaligned slices, worst-case.
        for level in 2..=5 {
            for cnt in [1usize, 3, 4, 5, 7, 19] {
                let raw = keys(3 + (cnt << level), 300 + (level * 31 + cnt) as u64);
                let ks = &raw[3..3 + (cnt << level)];
                assert_eq!(
                    ilp::node_values_ilp4(ks, level, &gp),
                    nodes_direct(ks, g, level),
                    "ilp nodes level {level} cnt {cnt}"
                );
            }
            let max_keys = vec![KEY_MASK | (255 << PACKED_VALUE_SHIFT); 5 << level];
            assert_eq!(
                ilp::node_values_ilp4(&max_keys, level, &gp_top),
                nodes_direct(&max_keys, top, level),
                "ilp worst-case nodes level {level}"
            );
        }

        // 3. `fast_block_ilp2` at levels 0 and 1, odd `nb`, unaligned slices, and 128-pair worst-case.
        for level in 0..=1 {
            for nb in [1usize, 2, 3, 7, 8, 64, 127, 128] {
                let span = (2 * nb) << level;
                let mut raw = keys(3 + 3 * span, 400 + (level * 200 + nb) as u64);
                if nb == 128 {
                    raw.fill(KEY_MASK | (255 << PACKED_VALUE_SHIFT));
                }
                let ks = &raw[3..3 + 3 * span];
                let gm = if nb == 128 { top } else { g };
                let eqr: Vec<Fq4> = (0..nb)
                    .map(|b| if nb == 128 || b % 3 == 0 { top } else { gamma(500 + b as u64) })
                    .collect();
                let leaves = ImageLeaves { keys: ks, overrides: &[], gamma: gm };
                for h in 0..3 {
                    let got = ilp::fast_block_ilp2(&ks[h * span..(h + 1) * span], level, &eqr, gm);
                    let want = leaves.fast_block(level, h * 2 * nb, &eqr);
                    assert_eq!(got, want, "fast_block_ilp2 level {level} nb {nb} h {h}");
                }
            }
        }

        // 4. `poly_block_ilp2` at levels 2..=4, odd `nb`, non-zero `first`, worst-case weights.
        for level in 2..=POLY_MAX_LEVEL {
            let n = 1usize << level;
            for nb in [1usize, 3, 4, 9] {
                let k = keys(6 * nb * n, 600 + (level * 20 + nb) as u64);
                let eqr: Vec<Fq4> = (0..nb)
                    .map(|b| if b % 2 == 0 { top } else { gamma(650 + b as u64) })
                    .collect();
                let leaves = ImageLeaves { keys: &k, overrides: &[], gamma: g };
                let pw = PolyWeights::new(level, &eqr, &gp);
                for h in 0..3 {
                    let first = h * 2 * nb;
                    assert_eq!(
                        ilp::poly_block_ilp2(&k, first, &pw),
                        leaves.poly_block(first, &pw),
                        "poly_block_ilp2 level {level} nb {nb} h {h}"
                    );
                }
            }
        }

        // 5. `block_sums_ilp` on random, unaligned, odd-length, and all-(P - 1) inputs.
        let ch = nodes_direct(&keys(40, 700), g, 1);
        for nb in [1usize, 2, 5, 8, 9] {
            let eqr: Vec<Fq4> = (0..nb)
                .map(|b| if b % 2 == 0 { top } else { gamma(710 + b as u64) })
                .collect();
            assert_eq!(
                ilp::block_sums_ilp(&ch[2..2 + 2 * nb], &eqr),
                block_sums_scalar(&ch[2..2 + 2 * nb], &eqr),
                "block_sums_ilp nb {nb}"
            );
        }
        let ch_top = vec![Fraction { numerator: top, denominator: top }; 10];
        let eqr_top = vec![top; 5];
        assert_eq!(ilp::block_sums_ilp(&ch_top, &eqr_top), block_sums_scalar(&ch_top, &eqr_top));

        // 6. `GkrSummandIlp4` (`add4` + `add1`, `skip1` false/true, odd tails, all-(P - 1) worst-case).
        for skip1 in [false, true] {
            for count in [1usize, 3, 4, 5, 9] {
                for worst in [false, true] {
                    let alpha = if worst { top } else { gamma(750) };
                    let es: Vec<Fq4> = (0..count)
                        .map(|i| if worst || i % 3 == 0 { top } else { gamma(760 + i as u64) })
                        .collect();
                    let v0s: Vec<[Fq4; 4]> = (0..count)
                        .map(|i| {
                            core::array::from_fn(|j| {
                                if worst || (i + j) % 4 == 0 { top } else { gamma(780 + (4 * i + j) as u64) }
                            })
                        })
                        .collect();
                    let v1s: Vec<[Fq4; 4]> = (0..count)
                        .map(|i| {
                            core::array::from_fn(|j| {
                                if worst || (i + j) % 3 == 0 { top } else { gamma(820 + (4 * i + j) as u64) }
                            })
                        })
                        .collect();
                    let mut acc = ilp::GkrSummandIlp4::new(alpha);
                    let mut idx = 0usize;
                    while idx + 4 <= count {
                        let e4: [Fq4; 4] = core::array::from_fn(|l| es[idx + l]);
                        let a4: [[Fq4; 4]; 4] = core::array::from_fn(|l| v0s[idx + l]);
                        let b4: [[Fq4; 4]; 4] = core::array::from_fn(|l| v1s[idx + l]);
                        acc.add4(&e4, &a4, &b4, skip1);
                        idx += 4;
                    }
                    while idx < count {
                        acc.add1(es[idx], v0s[idx], v1s[idx], skip1);
                        idx += 1;
                    }
                    let got = acc.take();
                    let mut want = [Fq4::ZERO; 3];
                    for i in 0..count {
                        let v2: [Fq4; 4] = core::array::from_fn(|j| v1s[i][j] + v1s[i][j] - v0s[i][j]);
                        want[0] = want[0] + summand(alpha, es[i], v0s[i]);
                        if !skip1 {
                            want[1] = want[1] + summand(alpha, es[i], v1s[i]);
                        }
                        want[2] = want[2] + summand(alpha, es[i], v2);
                    }
                    assert_eq!(got, want, "summand_ilp4 skip1={skip1} count={count} worst={worst}");
                }
            }
        }

        // 7. `gkr_fold_pairs_ilp4` on even/odd lengths, unaligned slices, and all-(P - 1) inputs.
        let src: Vec<[Fq4; 4]> = (0..15)
            .map(|i| core::array::from_fn(|j| if i < 4 || (i + j) % 3 == 0 { top } else { gamma(860 + (4 * i + j) as u64) }))
            .collect();
        for &r in &[gamma(900), top] {
            for out_len in [1usize, 2, 3, 5, 6] {
                let mut got = vec![[Fq4::ZERO; 4]; out_len];
                ilp::gkr_fold_pairs_ilp4(&src[1..1 + 2 * out_len + 1], r, &mut got);
                for (k, o) in got.iter().enumerate() {
                    for j in 0..4 {
                        assert_eq!(o[j], lerp(src[1 + 2 * k][j], src[1 + 2 * k + 1][j], r));
                    }
                }
                let mut two_a: Vec<[Fq4; 4]> = (0..out_len).map(|k| src[1 + 2 * k]).collect();
                let two_b: Vec<[Fq4; 4]> = (0..out_len).map(|k| src[1 + 2 * k + 1]).collect();
                ilp::gkr_fold_two_in_place_ilp4(&mut two_a, &two_b, r);
                assert_eq!(two_a, got);
            }
        }

        // 8. `GkrRound0Ilp2` at levels 0 and 1, `with1` true/false, unaligned slices, worst-case keys/weights.
        for level in 0..=1 {
            let n = 1usize << level;
            let m = 2 * n;
            for with1 in [false, true] {
                let mut raw = keys(3 + 40 * n, 920 + level as u64);
                raw[3..3 + 8 * n].fill(KEY_MASK | (255 << PACKED_VALUE_SHIFT));
                let ks = &raw[3..3 + 40 * n];
                let eq_lo: Vec<Fq4> = (0..10).map(|u| if u < 2 { top } else { gamma(940 + u) }).collect();
                let mut r0 = ilp::GkrRound0Ilp2::new(level);
                for u in (0..10).step_by(2) {
                    r0.add2(&ks[4 * u * n..4 * (u + 2) * n], &eq_lo[u..u + 2], with1);
                }
                let got_r0 = r0.take();
                let mut acc = [[[BaseMac::default(); 2]; 4]; 3];
                for (u, &e) in eq_lo.iter().enumerate() {
                    let k0 = 4 * u * n;
                    let c: [[[i64; 2]; 2]; 4] =
                        core::array::from_fn(|q| child_small(&ks[k0 + q * n..k0 + (q + 1) * n]));
                    let lin2 = |c1: [[i64; 2]; 2], c0: [[i64; 2]; 2]| -> [[i64; 2]; 2] {
                        core::array::from_fn(|j| core::array::from_fn(|p| 2 * c1[j][p] - c0[j][p]))
                    };
                    for t in 0..3 {
                        if t == 1 && !with1 {
                            continue;
                        }
                        let (l, r) = match t {
                            0 => (c[0], c[1]),
                            1 => (c[2], c[3]),
                            _ => (lin2(c[2], c[0]), lin2(c[3], c[1])),
                        };
                        let prod = monic_mul_small(&l[..n], &r[..n]);
                        for j in 0..m {
                            acc[t][j][0].mac(i128_to_f(prod[j][0]), e);
                            acc[t][j][1].mac(i128_to_f(prod[j][1]), e);
                        }
                    }
                }
                for t in 0..3 {
                    for j in 0..m {
                        assert_eq!(got_r0[t][j][0], acc[t][j][0].reduce(), "ilp r0 level {level} with1={with1} t {t} j {j} re");
                        assert_eq!(got_r0[t][j][1], acc[t][j][1].reduce(), "ilp r0 level {level} with1={with1} t {t} j {j} im");
                    }
                }
            }
        }
    }

    #[test]
    fn gkr_fused_bind_and_eval_kernels_match_scalar() {
        let top = Fq4::from_base_coeffs(
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
        );
        let zero = Fq4::ZERO;
        let make_elem = |i: usize, mode: usize| -> [Fq4; 4] {
            match mode {
                0 => [zero; 4],
                1 => [top; 4],
                _ => core::array::from_fn(|j| match (i * 4 + j) % 9 {
                    0 => top,
                    1 => zero,
                    _ => gamma(2100 + (4 * i + j) as u64),
                }),
            }
        };

        for mode in 0..3 {
            let alpha = if mode == 1 { top } else { gamma(2001 + mode as u64) };
            let r = if mode == 1 { top } else { gamma(2002 + mode as u64) };
            for skip1 in [false, true] {
                for n_src in [1usize, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 31, 32, 33, 69] {
                    let src: Vec<[Fq4; 4]> = (0..n_src + 4).map(|i| make_elem(i, mode)).collect();
                    let src_sl = &src[1..1 + n_src];
                    let half = n_src.div_ceil(2);
                    let next_pairs = half.div_ceil(2);
                    let eq_lo: Vec<Fq4> = (0..next_pairs)
                        .map(|u| if mode == 1 || u % 5 == 0 { top } else if mode == 0 && u == 0 { zero } else { gamma(2500 + u as u64) })
                        .collect();

                    // Reference: separate scalar bind followed by scalar round evaluation.
                    let mut want_dst = vec![[Fq4::ZERO; 4]; half];
                    for (k, dst_k) in want_dst.iter_mut().enumerate() {
                        let a = src_sl[2 * k];
                        let b = if 2 * k + 1 < n_src { src_sl[2 * k + 1] } else { PAD };
                        *dst_k = core::array::from_fn(|j| lerp(a[j], b[j], r));
                    }
                    let mut want_g = [Fq4::ZERO; 3];
                    let mut want_e = Fq4::ZERO;
                    for (u, &e) in eq_lo.iter().enumerate() {
                        want_e = want_e + e;
                        let v0 = want_dst[2 * u];
                        let v1 = if 2 * u + 1 < half { want_dst[2 * u + 1] } else { PAD };
                        let v2: [Fq4; 4] = core::array::from_fn(|j| v1[j] + v1[j] - v0[j]);
                        want_g[0] = want_g[0] + summand(alpha, e, v0);
                        if !skip1 {
                            want_g[1] = want_g[1] + summand(alpha, e, v1);
                        }
                        want_g[2] = want_g[2] + summand(alpha, e, v2);
                    }

                    // 1. Dispatched fused `bind_and_eval_block` (including non-zero `u_base` split).
                    let split_u = (next_pairs / 2).min(next_pairs);
                    let mut got_dst = vec![[Fq4::ZERO; 4]; half];
                    let mid_dst = (2 * split_u).min(half);
                    let (g0, e0) = bind_and_eval_block(
                        src_sl,
                        n_src,
                        r,
                        &mut got_dst[..mid_dst],
                        0,
                        &eq_lo[..split_u],
                        alpha,
                        skip1,
                    );
                    let (g1, e1) = bind_and_eval_block(
                        src_sl,
                        n_src,
                        r,
                        &mut got_dst[mid_dst..],
                        split_u,
                        &eq_lo[split_u..],
                        alpha,
                        skip1,
                    );
                    let got_g: [Fq4; 3] = core::array::from_fn(|t| g0[t] + g1[t]);
                    assert_eq!(got_dst, want_dst, "disp dst mode={mode} skip1={skip1} n_src={n_src}");
                    assert_eq!(got_g, want_g, "disp g mode={mode} skip1={skip1} n_src={n_src}");
                    assert_eq!(e0 + e1, want_e, "disp e mode={mode} skip1={skip1} n_src={n_src}");

                    // 2. Explicit ILP4 fused kernels.
                    let mut ilp_dst = vec![[Fq4::ZERO; 4]; half];
                    let (ilp_g, ilp_e) = ilp::gkr_bind_and_eval_block_ilp4(
                        src_sl, n_src, r, &mut ilp_dst, 0, &eq_lo, alpha, skip1,
                    );
                    assert_eq!(ilp_dst, want_dst, "ilp dst mode={mode} skip1={skip1} n_src={n_src}");
                    assert_eq!(ilp_g, want_g, "ilp g mode={mode} skip1={skip1} n_src={n_src}");
                    assert_eq!(ilp_e, want_e, "ilp e mode={mode} skip1={skip1} n_src={n_src}");
                    assert_eq!(
                        ilp::eval_block_ilp4(&want_dst, half, &eq_lo, alpha, skip1),
                        (want_g, want_e)
                    );

                    // Split-half `fold_two_and_eval` differential check.
                    let mut two_a: Vec<[Fq4; 4]> = (0..half).map(|k| src_sl[2 * k]).collect();
                    let two_b: Vec<[Fq4; 4]> =
                        (0..half).map(|k| if 2 * k + 1 < n_src { src_sl[2 * k + 1] } else { PAD }).collect();
                    let mut two_a_ilp = two_a.clone();
                    assert_eq!(
                        ilp::gkr_fold_two_and_eval_block_ilp4(&mut two_a_ilp, &two_b, r, &eq_lo, alpha, skip1),
                        (want_g, want_e)
                    );
                    assert_eq!(two_a_ilp, want_dst);

                    // 3. Explicit AVX-512 IFMA fused kernels on x86-64 IFMA hosts.
                    #[cfg(all(
                        target_arch = "x86_64",
                        not(feature = "no-avx512"),
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    if crate::simd::ifma_allowed() {
                        let mut ifma_dst = vec![[Fq4::ZERO; 4]; half];
                        let (ig, ie) = unsafe {
                            ifma::gkr_bind_and_eval_block_ifma(
                                src_sl, n_src, r, &mut ifma_dst, 0, &eq_lo, alpha, skip1,
                            )
                        };
                        assert_eq!(ifma_dst, want_dst, "ifma dst mode={mode} skip1={skip1} n_src={n_src}");
                        assert_eq!(ig, want_g, "ifma g mode={mode} skip1={skip1} n_src={n_src}");
                        assert_eq!(ie, want_e, "ifma e mode={mode} skip1={skip1} n_src={n_src}");
                        assert!(ifma_dst.iter().flatten().all(|x| x.is_canonical()));
                        assert!(ig.iter().all(|x| x.is_canonical()));
                        assert_eq!(
                            unsafe { ifma::eval_block_ifma(&want_dst, half, &eq_lo, alpha, skip1) },
                            (want_g, want_e)
                        );
                        let mut two_a_ifma = two_a.clone();
                        assert_eq!(
                            unsafe {
                                ifma::gkr_fold_two_and_eval_block_ifma(
                                    &mut two_a_ifma, &two_b, r, &eq_lo, alpha, skip1,
                                )
                            },
                            (want_g, want_e)
                        );
                        assert_eq!(two_a_ifma, want_dst);
                    }

                    // 3b. Explicit AVX2 fused kernels on x86-64 AVX2 hosts.
                    #[cfg(target_arch = "x86_64")]
                    if crate::simd::avx2_bmi2_adx_allowed() {
                        let mut avx2_dst = vec![[Fq4::ZERO; 4]; half];
                        let (ag, ae) = unsafe {
                            avx2::gkr_bind_and_eval_block_avx2(
                                src_sl, n_src, r, &mut avx2_dst, 0, &eq_lo, alpha, skip1,
                            )
                        };
                        assert_eq!(avx2_dst, want_dst, "avx2 dst mode={mode} skip1={skip1} n_src={n_src}");
                        assert_eq!(ag, want_g, "avx2 g mode={mode} skip1={skip1} n_src={n_src}");
                        assert_eq!(ae, want_e, "avx2 e mode={mode} skip1={skip1} n_src={n_src}");
                        assert!(avx2_dst.iter().flatten().all(|x| x.is_canonical()));
                        assert!(ag.iter().all(|x| x.is_canonical()));
                        assert_eq!(
                            unsafe { avx2::eval_block_avx2(&want_dst, half, &eq_lo, alpha, skip1) },
                            (want_g, want_e)
                        );
                        let mut two_a_avx2 = two_a.clone();
                        assert_eq!(
                            unsafe {
                                avx2::gkr_fold_two_and_eval_block_avx2(
                                    &mut two_a_avx2, &two_b, r, &eq_lo, alpha, skip1,
                                )
                            },
                            (want_g, want_e)
                        );
                        assert_eq!(two_a_avx2, want_dst);
                    }

                    // 4. Explicit AArch64 NEON fused kernels.
                    #[cfg(target_arch = "aarch64")]
                    {
                        let mut neon_dst = vec![[Fq4::ZERO; 4]; half];
                        let (ng, ne) = neon::gkr_bind_and_eval_block_neon(
                            src_sl, n_src, r, &mut neon_dst, 0, &eq_lo, alpha, skip1,
                        );
                        assert_eq!(neon_dst, want_dst, "neon dst mode={mode} skip1={skip1} n_src={n_src}");
                        assert_eq!(ng, want_g, "neon g mode={mode} skip1={skip1} n_src={n_src}");
                        assert_eq!(ne, want_e, "neon e mode={mode} skip1={skip1} n_src={n_src}");
                        assert!(neon_dst.iter().flatten().all(|x| x.is_canonical()));
                        assert!(ng.iter().all(|x| x.is_canonical()));
                        assert_eq!(
                            neon::eval_block_neon(&want_dst, half, &eq_lo, alpha, skip1),
                            (want_g, want_e)
                        );
                        assert_eq!(
                            neon::gkr_fold_two_and_eval_block_neon(
                                &mut two_a, &two_b, r, &eq_lo, alpha, skip1,
                            ),
                            (want_g, want_e)
                        );
                        assert_eq!(two_a, want_dst);
                    }
                    let _ = &mut two_a;
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn gkr_neon_persistent_tree_reduction_matches_scalar() {
        let p_max = crate::field::P - 1;
        let top = Fq4::from_base_coeffs(F(p_max), F(p_max), F(p_max), F(p_max));

        // 1. `node_values_neon` / `node_values_neon_into` vs scalar `poly_node` + `reduce_in_place_scalar`.
        for mode in 0..3 {
            let g_val = match mode {
                0 => top,
                1 => Fq4::ZERO,
                _ => gamma(3100),
            };
            let gp = GammaPowers::new(g_val);
            let gl = neon::GkrGammaLimbsNeon::new(&gp.pw, &gp.dpw);
            for level in 2..=6 {
                let span = 1usize << level;
                let base = level.min(3);
                let base_span = 1usize << base;
                for out_cnt in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 17] {
                    let n_keys = out_cnt * span;
                    let keys: Vec<u32> = (0..n_keys)
                        .map(|i| match mode {
                            0 => u32::MAX,
                            1 => 0u32,
                            _ => {
                                let x = ((i as u64 * 0x9E37_79B9) as u32) & KEY_MASK;
                                let w = (((i * 73 + 19) % 256) as u32) << PACKED_VALUE_SHIFT;
                                x | w
                            }
                        })
                        .collect();
                    let got = neon::node_values_neon(&keys, level, &gl);
                    assert_eq!(got.len(), out_cnt);

                    let mut want = Vec::with_capacity(out_cnt);
                    for m in 0..out_cnt {
                        let sub_keys = &keys[m * span..(m + 1) * span];
                        let mut sub: Vec<Fraction> = (0..(span >> base))
                            .map(|b| {
                                ImageLeaves::poly_node(
                                    &sub_keys[b * base_span..(b + 1) * base_span],
                                    &gp,
                                )
                            })
                            .collect();
                        reduce_in_place_scalar(&mut sub, level - base);
                        want.push(sub[0]);
                    }
                    assert_eq!(got, want, "node_values_neon mode={mode} level={level} cnt={out_cnt}");
                    assert!(got
                        .iter()
                        .all(|f| f.numerator.is_canonical() && f.denominator.is_canonical()));
                }
            }
        }

        // 2. `reduce_in_place_neon` vs `reduce_in_place_scalar` on unit, worst-case, zero, and odd sizes.
        for mode in 0..4 {
            for levels in 0..=6 {
                for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 12, 16, 24, 32, 48, 64, 96, 101] {
                    let init: Vec<Fraction> = (0..len)
                        .map(|i| match mode {
                            0 => Fraction {
                                numerator: Fq4::ONE,
                                denominator: if i % 5 == 0 { top } else { gamma(3300 + i as u64) },
                            },
                            1 => Fraction { numerator: top, denominator: top },
                            2 => {
                                if i % 3 == 0 {
                                    Fraction::ZERO
                                } else {
                                    Fraction {
                                        numerator: gamma(3500 + i as u64),
                                        denominator: gamma(3700 + i as u64),
                                    }
                                }
                            }
                            _ => Fraction::ZERO,
                        })
                        .collect();
                    let mut got = init.clone();
                    let mut want = init;
                    neon::reduce_in_place_neon(&mut got, levels);
                    reduce_in_place_scalar(&mut want, levels);
                    let out_cnt = len >> levels;
                    assert_eq!(
                        &got[..out_cnt],
                        &want[..out_cnt],
                        "reduce_in_place mode={mode} levels={levels} len={len}"
                    );
                }
            }
        }

        // 3. `build_two_levels_chunk_neon` (split across chunks) vs scalar two-level `combine`.
        for mode in 0..3 {
            for prev_len in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
                let prev: Vec<Fraction> = (0..prev_len)
                    .map(|i| match mode {
                        0 => Fraction { numerator: top, denominator: top },
                        1 => {
                            if i < 8 {
                                Fraction::ZERO
                            } else {
                                Fraction { numerator: Fq4::ONE, denominator: gamma(4000 + i as u64) }
                            }
                        }
                        _ => Fraction {
                            numerator: gamma(4200 + i as u64),
                            denominator: gamma(4400 + i as u64),
                        },
                    })
                    .collect();
                let step1 = |v: &[Fraction]| -> Vec<Fraction> {
                    (0..v.len().div_ceil(2))
                        .map(|i| {
                            let a = v[2 * i];
                            let b = v.get(2 * i + 1).copied().unwrap_or(Fraction::ZERO);
                            if a == Fraction::ZERO && b == Fraction::ZERO {
                                Fraction::ZERO
                            } else {
                                combine(a, b)
                            }
                        })
                        .collect()
                };
                let want_mid = step1(&prev);
                let want_top = step1(&want_mid);

                let mid_len = want_mid.len();
                let top_len = want_top.len();
                let mut got_mid = crate::pool::alloc_uninit_vec::<Fraction>(mid_len);
                let mut got_top = crate::pool::alloc_uninit_vec::<Fraction>(top_len);
                let split = (top_len / 2).next_multiple_of(2).min(top_len);
                let mid_split = (2 * split).min(mid_len);
                neon::build_two_levels_chunk_neon(
                    &prev,
                    0,
                    &mut got_mid[..mid_split],
                    &mut got_top[..split],
                );
                neon::build_two_levels_chunk_neon(
                    &prev,
                    split,
                    &mut got_mid[mid_split..],
                    &mut got_top[split..],
                );
                let got_mid = unsafe { crate::pool::assume_init_vec(got_mid) };
                let got_top = unsafe { crate::pool::assume_init_vec(got_top) };
                assert_eq!(got_mid, want_mid, "mid mode={mode} prev_len={prev_len}");
                assert_eq!(got_top, want_top, "top mode={mode} prev_len={prev_len}");
            }
        }
    }

    #[test]
    fn gkr_round1_level0_bilinear_matches_reference() {
        let top = Fq4::from_base_coeffs(
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
        );
        for mode in 0..4 {
            let count = 24usize;
            let mut ks = match mode {
                0 => vec![0u32; 8 * count],
                1 => vec![KEY_MASK | (255 << PACKED_VALUE_SHIFT); 8 * count],
                3 => keys(8 * count, 5150)
                    .into_iter()
                    .map(|v| v & !avx2::SMALL_X_FORBID)
                    .collect(),
                _ => keys(8 * count, 5100 + mode as u64),
            };
            if mode == 2 {
                // Stress opposite-signed extremes in `t = 2`: `k[0..4] = max, k[4..8] = 0` and reverse.
                for j in 0..4 {
                    ks[j] = KEY_MASK | (255 << PACKED_VALUE_SHIFT);
                    ks[4 + j] = 0;
                    ks[8 + j] = 0;
                    ks[12 + j] = KEY_MASK | (255 << PACKED_VALUE_SHIFT);
                }
            } else if mode == 3 {
                for j in 0..4 {
                    ks[j] = 0x3FFF | (255 << PACKED_VALUE_SHIFT);
                    ks[4 + j] = 0;
                    ks[8 + j] = 0;
                    ks[12 + j] = 0x3FFF | (255 << PACKED_VALUE_SHIFT);
                }
            }
            let small_x = mode == 0 || mode == 3;
            let g = if mode == 1 { top } else { gamma(5200 + mode as u64) };
            let alpha = if mode == 1 { top } else { gamma(5210 + mode as u64) };
            let r0 = if mode == 1 { top } else { gamma(5220 + mode as u64) };
            let e0 = Fq4::ONE - r0;
            let e1 = r0;
            let eqr = [e0, e1];
            let eq_lo: Vec<Fq4> = (0..count)
                .map(|u| if mode == 1 || u % 5 == 0 { top } else { gamma(5300 + u as u64) })
                .collect();
            let leaves = ImageLeaves { keys: &ks, overrides: &[], gamma: g };

            let c_const = (g + g) + alpha * (g * g);
            let one_ag = Fq4::ONE + alpha * g;
            let coeffs: [Fq4; 5] = [
                Fq4::ZERO - one_ag * e0,
                Fq4::ZERO - one_ag * e1,
                alpha * (e0 * e0),
                alpha * (e0 * e1),
                alpha * (e1 * e1),
            ];
            let eval_terms = |terms: &[[Fq4; 2]; 5], ep: Fq4| -> Fq4 {
                let mut sum = c_const * ep;
                for j in 0..5 {
                    sum = sum + coeffs[j] * (terms[j][0] + mul_u(terms[j][1]));
                }
                sum
            };

            for with1 in [false, true] {
                let mut want = [Fq4::ZERO; 3];
                let mut ep = Fq4::ZERO;
                for (u, &e) in eq_lo.iter().enumerate() {
                    ep = ep + e;
                    let v0 = leaves.fast_block(0, 8 * u, &eqr);
                    let v1 = leaves.fast_block(0, 8 * u + 4, &eqr);
                    let v2: [Fq4; 4] = core::array::from_fn(|j| v1[j] + v1[j] - v0[j]);
                    want[0] = want[0] + summand(alpha, e, v0);
                    if with1 {
                        want[1] = want[1] + summand(alpha, e, v1);
                    }
                    want[2] = want[2] + summand(alpha, e, v2);
                }

                // 1. Scalar/ILP `GkrRound1Level0Acc`.
                let mut acc = ilp::GkrRound1Level0Acc::new();
                for (u, &e) in eq_lo.iter().enumerate() {
                    acc.add1(&ks[8 * u..8 * (u + 1)], e, with1);
                }
                let t_ilp = acc.take();
                for t in 0..3 {
                    if t == 1 && !with1 {
                        continue;
                    }
                    assert_eq!(eval_terms(&t_ilp[t], ep), want[t], "ilp r1l0 mode={mode} with1={with1} t={t}");
                }

                // 2. AVX-512 IFMA `GkrRound1Level0Ifma8`.
                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if crate::simd::ifma_allowed() {
                    let mut kern = unsafe { ifma::GkrRound1Level0Ifma8::new_with_small(small_x) };
                    for u in (0..count).step_by(8) {
                        unsafe { kern.add8(&ks[8 * u..8 * (u + 8)], &eq_lo[u..u + 8], with1) };
                    }
                    let t_ifma = unsafe { kern.take() };
                    for t in 0..3 {
                        if t == 1 && !with1 {
                            continue;
                        }
                        assert_eq!(
                            eval_terms(&t_ifma[t], ep),
                            want[t],
                            "ifma r1l0 mode={mode} with1={with1} t={t}"
                        );
                    }
                }

                // 3. AVX2 `GkrRound1Level0Avx2`.
                #[cfg(target_arch = "x86_64")]
                if crate::simd::avx2_bmi2_adx_allowed() {
                    let mut kern = unsafe { avx2::GkrRound1Level0Avx2::new_with_small(small_x) };
                    for u in (0..count).step_by(4) {
                        unsafe { kern.add4(&ks[8 * u..8 * (u + 4)], &eq_lo[u..u + 4], with1) };
                    }
                    let t_avx2 = unsafe { kern.take() };
                    for t in 0..3 {
                        if t == 1 && !with1 {
                            continue;
                        }
                        assert_eq!(
                            eval_terms(&t_avx2[t], ep),
                            want[t],
                            "avx2 r1l0 mode={mode} with1={with1} t={t}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gkr_unit_numerator_kernels_match_scalar() {
        let top = Fq4::from_base_coeffs(
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
        );
        for mode in 0..4 {
            let alpha = match mode {
                0 => Fq4::ZERO,
                1 => top,
                2 => Fq4::ONE,
                _ => gamma(6001),
            };
            let r = if mode == 1 { top } else { gamma(6002 + mode as u64) };
            for skip1 in [false, true] {
                for pairs_cnt in [1usize, 2, 3, 4, 7, 8, 9, 17] {
                    let src_pairs: Vec<[Fq4; 4]> = (0..2 * pairs_cnt + 2)
                        .map(|i| match mode {
                            0 => [Fq4::ZERO; 4],
                            1 => [top; 4],
                            _ => core::array::from_fn(|j| gamma(6100 + (4 * i + j) as u64)),
                        })
                        .collect();
                    let src_sl = &src_pairs[1..1 + 2 * pairs_cnt];
                    let eq_lo: Vec<Fq4> = (0..pairs_cnt)
                        .map(|u| if mode == 1 || u % 5 == 0 { top } else { gamma(6500 + u as u64) })
                        .collect();

                    // Reference: scalar fold + scalar unit summands.
                    let want_dst: Vec<[Fq4; 4]> = (0..pairs_cnt)
                        .map(|u| {
                            let s0 = src_sl[2 * u];
                            let s1 = src_sl[2 * u + 1];
                            [
                                lerp(s0[0], s0[2], r),
                                lerp(s0[1], s0[3], r),
                                lerp(s1[0], s1[2], r),
                                lerp(s1[1], s1[3], r),
                            ]
                        })
                        .collect();
                    let mut want_g = [Fq4::ZERO; 3];
                    let mut want_e = Fq4::ZERO;
                    for (u, &e) in eq_lo.iter().enumerate() {
                        want_e = want_e + e;
                        let p = want_dst[u];
                        let v0 = [Fq4::ONE, Fq4::ONE, p[0], p[1]];
                        let v1 = [Fq4::ONE, Fq4::ONE, p[2], p[3]];
                        let v2 = [Fq4::ONE, Fq4::ONE, p[2] + p[2] - p[0], p[3] + p[3] - p[1]];
                        want_g[0] = want_g[0] + summand(alpha, e, v0);
                        if !skip1 {
                            want_g[1] = want_g[1] + summand(alpha, e, v1);
                        }
                        want_g[2] = want_g[2] + summand(alpha, e, v2);
                    }

                    // 1. Dispatched `eval_unit_pairs`, `fold_unit_pairs_range`, and `bind_and_eval_unit_pairs`.
                    assert_eq!(eval_unit_pairs(&want_dst, &eq_lo, alpha, skip1), (want_g, want_e));
                    let mut fold_got = vec![[Fq4::ZERO; 4]; pairs_cnt];
                    fold_unit_pairs_range(src_sl, r, &mut fold_got);
                    assert_eq!(fold_got, want_dst);
                    let mut got_dst = vec![[Fq4::ZERO; 4]; pairs_cnt];
                    let split = pairs_cnt / 2;
                    let (g0, e0) = bind_and_eval_unit_pairs(
                        src_sl, r, &mut got_dst[..split], 0, &eq_lo[..split], alpha, skip1,
                    );
                    let (g1, e1) = bind_and_eval_unit_pairs(
                        src_sl, r, &mut got_dst[split..], split, &eq_lo[split..], alpha, skip1,
                    );
                    assert_eq!(got_dst, want_dst);
                    assert_eq!(core::array::from_fn::<Fq4, 3, _>(|t| g0[t] + g1[t]), want_g);
                    assert_eq!(e0 + e1, want_e);

                    if !alpha.is_zero() {
                        // 2. Explicit ILP4 unit kernels.
                        assert_eq!(
                            ilp::eval_unit_pairs_ilp4(&want_dst, &eq_lo, alpha, skip1),
                            (want_g, want_e)
                        );
                        let mut ilp_dst = vec![[Fq4::ZERO; 4]; pairs_cnt];
                        assert_eq!(
                            ilp::gkr_bind_and_eval_unit_pairs_ilp4(
                                src_sl, r, &mut ilp_dst, 0, &eq_lo, alpha, skip1,
                            ),
                            (want_g, want_e)
                        );
                        assert_eq!(ilp_dst, want_dst);

                        // 3. Explicit IFMA unit kernels.
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if crate::simd::ifma_allowed() {
                            assert_eq!(
                                unsafe { ifma::eval_unit_pairs_ifma(&want_dst, &eq_lo, alpha, skip1) },
                                (want_g, want_e)
                            );
                            let mut ifma_dst = vec![[Fq4::ZERO; 4]; pairs_cnt];
                            assert_eq!(
                                unsafe {
                                    ifma::gkr_bind_and_eval_unit_pairs_ifma(
                                        src_sl, r, &mut ifma_dst, 0, &eq_lo, alpha, skip1,
                                    )
                                },
                                (want_g, want_e)
                            );
                            assert_eq!(ifma_dst, want_dst);
                        }

                        // 3b. Explicit AVX2 unit kernels.
                        #[cfg(target_arch = "x86_64")]
                        if crate::simd::avx2_bmi2_adx_allowed() {
                            assert_eq!(
                                unsafe { avx2::eval_unit_pairs_avx2(&want_dst, &eq_lo, alpha, skip1) },
                                (want_g, want_e)
                            );
                            let mut avx2_dst = vec![[Fq4::ZERO; 4]; pairs_cnt];
                            assert_eq!(
                                unsafe {
                                    avx2::gkr_bind_and_eval_unit_pairs_avx2(
                                        src_sl, r, &mut avx2_dst, 0, &eq_lo, alpha, skip1,
                                    )
                                },
                                (want_g, want_e)
                            );
                            assert_eq!(avx2_dst, want_dst);
                        }

                        // 4. Explicit NEON unit kernels.
                        #[cfg(target_arch = "aarch64")]
                        {
                            assert_eq!(
                                neon::eval_unit_pairs_neon(&want_dst, &eq_lo, alpha, skip1),
                                (want_g, want_e)
                            );
                            let mut neon_dst = vec![[Fq4::ZERO; 4]; pairs_cnt];
                            assert_eq!(
                                neon::gkr_bind_and_eval_unit_pairs_neon(
                                    src_sl, r, &mut neon_dst, 0, &eq_lo, alpha, skip1,
                                ),
                                (want_g, want_e)
                            );
                            assert_eq!(neon_dst, want_dst);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gkr_sub_half_retention_matches_reference() {
        let g = gamma(7100);
        // Test j0 = 3, 4, 5 across even/odd n0, non-power-of-two real counts, and overrides in
        // both the retained first half and the unretained second half.
        for &(vars, cap_log, real_m, with_overrides) in &[
            (7usize, 4usize, 128usize, false), // j0 = 3, n0 = 16 (even)
            (7, 4, 100, false),                // j0 = 3, n0 = 13 (odd)
            (7, 4, 100, true),                 // j0 = 3, n0 = 13 with overrides in both halves
            (8, 4, 240, false),                // j0 = 4, n0 = 15 (odd)
            (8, 4, 256, true),                 // j0 = 4, n0 = 16 (even) with overrides
            (9, 4, 500, true),                 // j0 = 5, n0 = 16 with overrides
            (9, 4, 417, false),                // j0 = 5, n0 = 14 non-multiple real count
        ] {
            let j0 = vars - cap_log;
            let ks = keys(real_m, 7200 + (vars * 37 + real_m) as u64);
            let overrides: Vec<(usize, Fq4)> = if with_overrides {
                vec![
                    (0, gamma(7301)),
                    (3, gamma(7302)),
                    ((real_m / 2).min(real_m - 1), gamma(7303)),
                    (real_m - 1, gamma(7304)),
                ]
            } else {
                Vec::new()
            };
            let leaves = ImageLeaves { keys: &ks, overrides: &overrides, gamma: g };
            // Default policy (`real <= RELEASE_STORED_MIN_KEYS`) must not retain `sub_half`,
            // avoiding extra peak RSS when `stored` is kept live across all layers.
            let tree_default = StreamTree::image(leaves, vars, cap_log, 2);
            assert!(
                !tree_default.has_sub_half(),
                "default policy retained sub_half below threshold vars={vars} m={real_m}"
            );
            let tree = StreamTree::image_with_policy(leaves, vars, cap_log, 2, true);

            // Build reference fully stored tree over the exact same padded `2^vars` leaves.
            let mut full_leaves = vec![Fraction::ZERO; 1 << vars];
            leaves.fill_leaves(0, &mut full_leaves);
            let ref_tree = StreamTree::stored(full_leaves, 2);
            assert_eq!(tree_default.root(), ref_tree.root());
            assert_eq!(tree.root(), ref_tree.root(), "root mismatch vars={vars} m={real_m}");

            // Check `sub_half` length and contents against `ref_tree` at level `j0 - 1`.
            let n0 = real_m.div_ceil(1 << j0).max(1);
            let expected_keep = 2 * n0;
            let sub_half = tree.sub_half.read().unwrap().clone();
            assert_eq!(sub_half.len(), expected_keep, "sub_half len vars={vars} j0={j0} n0={n0}");
            let mut ref_sub = vec![Fraction::ZERO; 1 << (vars - (j0 - 1))];
            let mut sc = Vec::new();
            ref_tree.nodes(j0 - 1, 0, &mut ref_sub, &mut sc);
            assert_eq!(
                sub_half,
                ref_sub[..expected_keep],
                "sub_half content mismatch vars={vars} j0={j0} m={real_m} ov={with_overrides}"
            );

            // Check `StreamTree::nodes` and `MaterializeCtx::fill_range` straddling `expected_keep`
            // for both `s = 0` (`block = 2`) and `s = 2` (`block = 8`).
            let mut got_nodes = vec![Fraction::ZERO; ref_sub.len()];
            tree.nodes(j0 - 1, 0, &mut got_nodes, &mut sc);
            assert_eq!(got_nodes, ref_sub, "nodes straddling sub_half vars={vars} j0={j0}");

            for rs in [&[][..], &[gamma(7401), gamma(7402)][..]] {
                let block = 2usize << rs.len();
                let n_blocks = real_m.div_ceil(block << (j0 - 1));
                let ctx_stream = MaterializeCtx::new(&tree, j0 - 1, rs);
                let ctx_ref = MaterializeCtx::new(&ref_tree, j0 - 1, rs);
                let mut got_m = crate::pool::alloc_uninit_vec::<[Fq4; 4]>(n_blocks);
                let mut ref_m = crate::pool::alloc_uninit_vec::<[Fq4; 4]>(n_blocks);
                ctx_stream.fill_range(0, &mut got_m);
                ctx_ref.fill_range(0, &mut ref_m);
                // SAFETY: `fill_range` initialized all `n_blocks` entries.
                let got_m = unsafe { crate::pool::assume_init_vec(got_m) };
                let ref_m = unsafe { crate::pool::assume_init_vec(ref_m) };
                assert_eq!(got_m, ref_m, "fill_range vars={vars} j0={j0} s={}", rs.len());
            }

            // Check full `LayerProver` rounds walking from `level = j0` down to `level = j0 - 1`
            // with shared buffers: verifies round equality AND immediate post-materialization
            // release of `bufs.b`, `stored[0]`, and `sub_half`.
            let mut shared_bufs = LayerBufs::default();
            for target_level in [j0, j0 - 1] {
                let d = vars - target_level - 1;
                let z: Vec<Fq4> = (0..d).map(|i| gamma(7500 + i as u64)).collect();
                let alpha = gamma(7600);
                let mut lp_s =
                    LayerProver::with_bufs(&tree, &z, cap_log, 2, std::mem::take(&mut shared_bufs));
                let mut lp_r = LayerProver::new(&ref_tree, &z, vars, 2);
                let mut running = {
                    let mut p_hat = Fq4::ZERO;
                    let mut q_hat = Fq4::ZERO;
                    let eqz = eq_table(&z);
                    let mut parent = vec![Fraction::ZERO; 1 << d];
                    ref_tree.nodes(target_level + 1, 0, &mut parent, &mut sc);
                    for (&e, &f) in eqz.iter().zip(&parent) {
                        p_hat = p_hat + e * f.numerator;
                        q_hat = q_hat + e * f.denominator;
                    }
                    p_hat + alpha * q_hat
                };
                for r_idx in 0..d {
                    let fs = lp_s.round(alpha, running);
                    let fr = lp_r.round(alpha, running);
                    assert_eq!(
                        fs, fr,
                        "layer round mismatch vars={vars} j0={j0} level={target_level} r={r_idx}"
                    );
                    if r_idx == 0 {
                        assert_eq!(
                            lp_s.buf_capacities().1,
                            0,
                            "bufs.b must be dropped before materializing level={target_level}"
                        );
                        if target_level == j0 {
                            assert!(tree.stored[0].read().unwrap().is_empty());
                            assert!(tree.has_sub_half());
                        } else {
                            assert!(!tree.has_sub_half());
                        }
                    }
                    let r_val = gamma(7700 + r_idx as u64);
                    running = eval_deg3_ext(&fr, r_val);
                    lp_s.bind(r_val);
                    lp_r.bind(r_val);
                }
                assert_eq!(lp_s.values(), lp_r.values(), "layer values mismatch level={target_level}");
                shared_bufs = lp_s.into_bufs();
            }
        }

        // Verify direct `with_sub_into` SIMD helpers across odd/unaligned/max/zero inputs.
        #[allow(unused_variables)]
        let top = Fq4::from_base_coeffs(
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
            F(crate::field::P - 1),
        );
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::ifma_allowed() {
            let gp = GammaPowers::new(g);
            let gp_top = GammaPowers::new(top);
            // SAFETY: `ifma_allowed()` checked above.
            let gl = unsafe { ifma::GkrGammaLimbsIfma::new(&gp.pw, &gp.dpw) };
            let gl_top = unsafe { ifma::GkrGammaLimbsIfma::new(&gp_top.pw, &gp_top.dpw) };
            for level in 3..=6 {
                for cnt in [1usize, 3, 7, 8, 9, 17] {
                    let raw = keys(5 + (cnt << level), 7800 + (level * 29 + cnt) as u64);
                    let ks = &raw[5..5 + (cnt << level)];
                    let mut sub_out = crate::pool::alloc_uninit_vec::<Fraction>(2 * cnt);
                    let mut top_out = crate::pool::alloc_uninit_vec::<Fraction>(cnt);
                    // SAFETY: `ifma_allowed()` checked above.
                    unsafe {
                        ifma::node_values_ifma_with_sub_into(ks, level, &gl, &mut sub_out, &mut top_out);
                    }
                    let got_sub = unsafe { crate::pool::assume_init_vec(sub_out) };
                    let got_top = unsafe { crate::pool::assume_init_vec(top_out) };
                    assert_eq!(got_sub, nodes_direct(ks, g, level - 1));
                    assert_eq!(got_top, nodes_direct(ks, g, level));
                }
                let max_k = vec![KEY_MASK | (255 << PACKED_VALUE_SHIFT); 9 << level];
                let mut sub_out = crate::pool::alloc_uninit_vec::<Fraction>(18);
                let mut top_out = crate::pool::alloc_uninit_vec::<Fraction>(9);
                unsafe {
                    ifma::node_values_ifma_with_sub_into(&max_k, level, &gl_top, &mut sub_out, &mut top_out);
                }
                assert_eq!(unsafe { crate::pool::assume_init_vec(sub_out) }, nodes_direct(&max_k, top, level - 1));
                assert_eq!(unsafe { crate::pool::assume_init_vec(top_out) }, nodes_direct(&max_k, top, level));
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_bmi2_adx_allowed() {
            let gp = GammaPowers::new(g);
            let gp_top = GammaPowers::new(top);
            // SAFETY: `avx2_bmi2_adx_allowed()` checked above.
            let gl = unsafe { avx2::GkrGammaLimbsAvx2::new(&gp.pw, &gp.dpw) };
            let gl_top = unsafe { avx2::GkrGammaLimbsAvx2::new(&gp_top.pw, &gp_top.dpw) };
            for level in 3..=6 {
                for cnt in [1usize, 3, 4, 5, 9, 17] {
                    let raw = keys(5 + (cnt << level), 7820 + (level * 29 + cnt) as u64);
                    let ks = &raw[5..5 + (cnt << level)];
                    let mut sub_out = crate::pool::alloc_uninit_vec::<Fraction>(2 * cnt);
                    let mut top_out = crate::pool::alloc_uninit_vec::<Fraction>(cnt);
                    // SAFETY: `avx2_bmi2_adx_allowed()` checked above.
                    unsafe {
                        avx2::node_values_avx2_with_sub_into(ks, level, &gl, &mut sub_out, &mut top_out);
                    }
                    let got_sub = unsafe { crate::pool::assume_init_vec(sub_out) };
                    let got_top = unsafe { crate::pool::assume_init_vec(top_out) };
                    assert_eq!(got_sub, nodes_direct(ks, g, level - 1));
                    assert_eq!(got_top, nodes_direct(ks, g, level));
                }
                let max_k = vec![KEY_MASK | (255 << PACKED_VALUE_SHIFT); 5 << level];
                let mut sub_out = crate::pool::alloc_uninit_vec::<Fraction>(10);
                let mut top_out = crate::pool::alloc_uninit_vec::<Fraction>(5);
                unsafe {
                    avx2::node_values_avx2_with_sub_into(&max_k, level, &gl_top, &mut sub_out, &mut top_out);
                }
                assert_eq!(unsafe { crate::pool::assume_init_vec(sub_out) }, nodes_direct(&max_k, top, level - 1));
                assert_eq!(unsafe { crate::pool::assume_init_vec(top_out) }, nodes_direct(&max_k, top, level));
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let gp = GammaPowers::new(g);
            let gp_top = GammaPowers::new(top);
            let gl = neon::GkrGammaLimbsNeon::new(&gp.pw, &gp.dpw);
            let gl_top = neon::GkrGammaLimbsNeon::new(&gp_top.pw, &gp_top.dpw);
            for level in 3..=6 {
                for cnt in [1usize, 2, 3, 5, 9] {
                    let raw = keys(5 + (cnt << level), 7850 + (level * 29 + cnt) as u64);
                    let ks = &raw[5..5 + (cnt << level)];
                    let mut sub_out = crate::pool::alloc_uninit_vec::<Fraction>(2 * cnt);
                    let mut top_out = crate::pool::alloc_uninit_vec::<Fraction>(cnt);
                    neon::node_values_neon_with_sub_into(ks, level, &gl, &mut sub_out, &mut top_out);
                    assert_eq!(unsafe { crate::pool::assume_init_vec(sub_out) }, nodes_direct(ks, g, level - 1));
                    assert_eq!(unsafe { crate::pool::assume_init_vec(top_out) }, nodes_direct(ks, g, level));
                }
                let max_k = vec![KEY_MASK | (255 << PACKED_VALUE_SHIFT); 5 << level];
                let mut sub_out = crate::pool::alloc_uninit_vec::<Fraction>(10);
                let mut top_out = crate::pool::alloc_uninit_vec::<Fraction>(5);
                neon::node_values_neon_with_sub_into(&max_k, level, &gl_top, &mut sub_out, &mut top_out);
                assert_eq!(unsafe { crate::pool::assume_init_vec(sub_out) }, nodes_direct(&max_k, top, level - 1));
                assert_eq!(unsafe { crate::pool::assume_init_vec(top_out) }, nodes_direct(&max_k, top, level));
            }
        }
    }
}
