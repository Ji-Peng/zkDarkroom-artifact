//! AVX-512F 32-bit-split `Fq4` bucket-accumulation kernels for `sc2` (rounds R0–R5).
//!
//! Each 64-byte aligned [`ZmmBucket`] holds one `F_{q^4}` accumulator as eight `u64` lanes
//! (`[c0.c0_lo, c0.c0_hi, c0.c1_lo, c0.c1_hi, c1.c0_lo, c1.c0_hi, c1.c1_lo, c1.c1_hi]`),
//! widening each 32-byte `Fq4` via `vpmovzxdq` (`_mm512_cvtepu32_epi64`) and accumulating
//! without inter-lane carries (exact for up to `2^32` additions per bucket before a single
//! `reduce128_pub` per coordinate). Zero-index / all-ones dummy bucket slots allow branchless
//! inner loops over random bit patterns.

use crate::fext::{ExtProdAcc, Fq4};
use crate::field::{reduce128_pub, F};
use core::arch::x86_64::*;

/// 64-byte aligned 8x`u64` bucket accumulator for one `F_{q^4}` element in 32-bit-split form.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct ZmmBucket(pub(crate) [u64; 8]);

impl ZmmBucket {
    pub(crate) const ZERO: Self = Self([0u64; 8]);
}

/// Row offsets for `0 <= a <= b <= 15` (`136` total entries; `a == 0` slots are dummy sinks).
const TRI16_OFF: [usize; 16] =
    [0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120];

/// Row offsets for `1 <= a <= b <= 15` (`120` total entries, matching `prod_ll`/`prod_hh`/`prod_diag`).
const NIBBLE_TRI_OFF: [usize; 16] =
    [0, 0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105];

#[inline(always)]
fn tri16_idx(x: usize, y: usize) -> usize {
    let (a, b) = if x <= y { (x, y) } else { (y, x) };
    TRI16_OFF[b] + a
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn zmm_from_fq4(p: *const Fq4) -> __m512i {
    _mm512_cvtepu32_epi64(_mm256_loadu_si256(p as *const __m256i))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn zmm_add_bucket(dst: *mut ZmmBucket, v: __m512i) {
    let cur = _mm512_load_si512(dst as *const __m512i);
    _mm512_store_si512(dst as *mut __m512i, _mm512_add_epi64(cur, v));
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn zmm_is_zero(v: __m512i) -> bool {
    _mm512_test_epi64_mask(v, v) == 0
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn zmm_reduce_fq4(v: __m512i) -> Fq4 {
    let mut lanes = [0u64; 8];
    _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, v);
    let c0 = F(reduce128_pub((lanes[0] as u128) + ((lanes[1] as u128) << 32)));
    let c1 = F(reduce128_pub((lanes[2] as u128) + ((lanes[3] as u128) << 32)));
    let c2 = F(reduce128_pub((lanes[4] as u128) + ((lanes[5] as u128) << 32)));
    let c3 = F(reduce128_pub((lanes[6] as u128) + ((lanes[7] as u128) << 32)));
    Fq4::from_base_coeffs(c0, c1, c2, c3)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn bucket_reduce_if_nonzero(b: &ZmmBucket) -> Option<Fq4> {
    let v = _mm512_load_si512(b as *const ZmmBucket as *const __m512i);
    if zmm_is_zero(v) {
        None
    } else {
        Some(zmm_reduce_fq4(v))
    }
}

/// Branchless AVX-512F Round-0 segment accumulator using native `__mmask8` opmasks.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn r0_seg_avx512(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
) -> (Fq4, Fq4, Fq4) {
    let mut z_r0 = _mm512_setzero_si512();
    let mut z_r1 = _mm512_setzero_si512();
    let mut z_tx = _mm512_setzero_si512();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 5;
        let off = j & 31;
        let take = (seg_end - j).min(32 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (2 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let k0 = 0u8.wrapping_sub((w & 1) as u8);
                let k1 = 0u8.wrapping_sub(((w >> 1) & 1) as u8);
                let kx = k0 ^ k1;
                w >>= 2;
                let vr = zmm_from_fq4(rho_ptr.add(lo_base + t));
                let vt = zmm_from_fq4(tau_ptr.add(lo_base + t));
                z_r0 = _mm512_mask_add_epi64(z_r0, k0, z_r0, vr);
                z_r1 = _mm512_mask_add_epi64(z_r1, k1, z_r1, vr);
                z_tx = _mm512_mask_add_epi64(z_tx, kx, z_tx, vt);
            }
        }
        j += take;
    }

    let r0 = if zmm_is_zero(z_r0) { Fq4::ZERO } else { zmm_reduce_fq4(z_r0) };
    let r1 = if zmm_is_zero(z_r1) { Fq4::ZERO } else { zmm_reduce_fq4(z_r1) };
    let tx = if zmm_is_zero(z_tx) { Fq4::ZERO } else { zmm_reduce_fq4(z_tx) };
    (r0, r1, tx)
}

/// Branchless AVX-512F Round-1 segment accumulator (4-bit nibbles into 4/16 ZMM buckets; `l1` derived).
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r1_seg_avx512(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    hr: Fq4,
    ht: Fq4,
    tot_r0: &mut [Fq4; 4],
    tot_t: &mut [Fq4; 16],
) {
    let mut b_r0 = [ZmmBucket::ZERO; 4];
    let mut b_t = [ZmmBucket::ZERO; 16];
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let br0_ptr = b_r0.as_mut_ptr();
    let bt_ptr = b_t.as_mut_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 4;
        let off = j & 15;
        let take = (seg_end - j).min(16 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (4 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let pat = (w & 0xf) as usize;
                w >>= 4;
                let vr = zmm_from_fq4(rho_ptr.add(lo_base + t));
                let vt = zmm_from_fq4(tau_ptr.add(lo_base + t));
                zmm_add_bucket(br0_ptr.add(pat & 3), vr);
                zmm_add_bucket(bt_ptr.add(pat), vt);
            }
        }
        j += take;
    }

    for p in 1..4 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_r0[p]) {
            tot_r0[p] = tot_r0[p].add(hr.mul(v));
        }
    }
    for pat in 1..15 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_t[pat]) {
            tot_t[pat] = tot_t[pat].add(ht.mul(v));
        }
    }
}

/// Branchless AVX-512F Round-2 segment accumulator (8-bit bytes into 16/256 ZMM buckets; `l1` derived).
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r2_seg_avx512(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    hr: Fq4,
    ht: Fq4,
    tot_r0: &mut [Fq4; 16],
    tot_t: &mut [Fq4],
    b_t: &mut [ZmmBucket; 256],
) {
    let mut b_r0 = [ZmmBucket::ZERO; 16];
    let zero = _mm512_setzero_si512();
    let bt_ptr = b_t.as_mut_ptr();
    for slot in 0..256 {
        _mm512_store_si512(bt_ptr.add(slot) as *mut __m512i, zero);
    }

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let br0_ptr = b_r0.as_mut_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 3;
        let off = j & 7;
        let take = (seg_end - j).min(8 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (8 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let byte = (w & 0xff) as usize;
                w >>= 8;
                let vr = zmm_from_fq4(rho_ptr.add(lo_base + t));
                let vt = zmm_from_fq4(tau_ptr.add(lo_base + t));
                zmm_add_bucket(br0_ptr.add(byte & 0xf), vr);
                zmm_add_bucket(bt_ptr.add(byte), vt);
            }
        }
        j += take;
    }

    for n in 1..16 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_r0[n]) {
            tot_r0[n] = tot_r0[n].add(hr.mul(v));
        }
    }
    for byte in 1..255 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_t[byte]) {
            tot_t[byte] = tot_t[byte].add(ht.mul(v));
        }
    }
}

/// Scratch buffers for AVX-512F Round-3 full-bucketed evaluation (`~50 KB` per worker; `bt1` omitted).
pub(crate) struct R3ZmmScratch {
    bt0: Box<[ZmmBucket; 256]>,
    c_ll: Box<[ZmmBucket; 136]>,
    c_hh: Box<[ZmmBucket; 136]>,
    c_lh: Box<[ZmmBucket; 256]>,
}

impl R3ZmmScratch {
    pub(crate) fn new() -> Self {
        Self {
            bt0: vec![ZmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
            c_ll: vec![ZmmBucket::ZERO; 136].into_boxed_slice().try_into().ok().unwrap(),
            c_hh: vec![ZmmBucket::ZERO; 136].into_boxed_slice().try_into().ok().unwrap(),
            c_lh: vec![ZmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
        }
    }
}

/// Branchless AVX-512F Round-3 segment evaluator returning `(seg_l0, q0, d2 - q1)`.
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r3_seg_avx512<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    v_lo: &[Fq4; 16],
    v_hi: &[Fq4; 16],
    lut8_q: &[Fq4; 256],
    prod_ll: &[Fq4; 120],
    prod_hh: &[Fq4; 120],
    prod_lh: &[Fq4; 256],
    sc: &mut R3ZmmScratch,
) -> (Fq4, Fq4, Fq4) {
    let mut br0_lo = [ZmmBucket::ZERO; 16];
    let mut br0_hi = [ZmmBucket::ZERO; 16];
    let mut t_lo = [ZmmBucket::ZERO; 16];
    let mut t_hi = [ZmmBucket::ZERO; 16];

    let zero = _mm512_setzero_si512();
    let bt0_ptr = sc.bt0.as_mut_ptr();
    let cll_ptr = sc.c_ll.as_mut_ptr();
    let chh_ptr = sc.c_hh.as_mut_ptr();
    let clh_ptr = sc.c_lh.as_mut_ptr();
    for b in 0..256 {
        _mm512_store_si512(bt0_ptr.add(b) as *mut __m512i, zero);
        _mm512_store_si512(clh_ptr.add(b) as *mut __m512i, zero);
    }
    for k in 0..136 {
        _mm512_store_si512(cll_ptr.add(k) as *mut __m512i, zero);
        _mm512_store_si512(chh_ptr.add(k) as *mut __m512i, zero);
    }

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let br0_lo_ptr = br0_lo.as_mut_ptr();
    let br0_hi_ptr = br0_hi.as_mut_ptr();
    let t_lo_ptr = t_lo.as_mut_ptr();
    let t_hi_ptr = t_hi.as_mut_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 2;
        let off = j & 3;
        let take = (seg_end - j).min(4 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (16 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let pair = (w & 0xffff) as usize;
                w >>= 16;
                if pair != 0 {
                    let b0 = pair & 0xff;
                    let b1 = pair >> 8;
                    let vr = zmm_from_fq4(rho_ptr.add(lo_base + t));
                    let vt = zmm_from_fq4(tau_ptr.add(lo_base + t));
                    let lo0 = b0 & 0xf;
                    let hi0 = b0 >> 4;
                    let lo1 = b1 & 0xf;
                    let hi1 = b1 >> 4;
                    zmm_add_bucket(br0_lo_ptr.add(lo0), vr);
                    zmm_add_bucket(br0_hi_ptr.add(hi0), vr);
                    zmm_add_bucket(bt0_ptr.add(b0), vt);
                    zmm_add_bucket(t_lo_ptr.add(lo1), vt);
                    zmm_add_bucket(t_hi_ptr.add(hi1), vt);
                    zmm_add_bucket(cll_ptr.add(tri16_idx(lo0, lo1)), vt);
                    zmm_add_bucket(chh_ptr.add(tri16_idx(hi0, hi1)), vt);
                    zmm_add_bucket(clh_ptr.add((lo0 << 4) | hi1), vt);
                    zmm_add_bucket(clh_ptr.add((lo1 << 4) | hi0), vt);
                }
            }
        }
        j += take;
    }

    let mut seg_l0 = P::default();
    for n in 1..16 {
        if let Some(v) = bucket_reduce_if_nonzero(&br0_lo[n]) {
            seg_l0.mac(v_lo[n], v);
        }
        if let Some(v) = bucket_reduce_if_nonzero(&br0_hi[n]) {
            seg_l0.mac(v_hi[n], v);
        }
    }

    let mut seg_q0 = P::default();
    for b in 1..255 {
        let v0 = _mm512_load_si512(bt0_ptr.add(b) as *const __m512i);
        if !zmm_is_zero(v0) {
            seg_q0.mac(lut8_q[b], zmm_reduce_fq4(v0));
            zmm_add_bucket(t_lo_ptr.add(b & 0xf), v0);
            zmm_add_bucket(t_hi_ptr.add(b >> 4), v0);
        }
    }
    let mut t_sum = Fq4::ZERO;
    if let Some(v) = bucket_reduce_if_nonzero(&sc.bt0[255]) {
        t_sum = t_sum.add(v);
    }
    let mut seg_t = P::default();
    for n in 1..16 {
        if let Some(v) = bucket_reduce_if_nonzero(&t_lo[n]) {
            seg_t.mac(v_lo[n], v);
        }
        if let Some(v) = bucket_reduce_if_nonzero(&t_hi[n]) {
            seg_t.mac(v_hi[n], v);
        }
    }
    t_sum = t_sum.add(seg_t.reduce());

    let mut seg_c01 = P::default();
    for b in 1..16 {
        let t_row = TRI16_OFF[b];
        let p_row = NIBBLE_TRI_OFF[b];
        for a in 1..=b {
            let ti = t_row + a;
            let pi = p_row + a - 1;
            if let Some(v) = bucket_reduce_if_nonzero(&sc.c_ll[ti]) {
                seg_c01.mac(prod_ll[pi], v);
            }
            if let Some(v) = bucket_reduce_if_nonzero(&sc.c_hh[ti]) {
                seg_c01.mac(prod_hh[pi], v);
            }
        }
    }
    for lo_n in 1..16 {
        let base = lo_n << 4;
        for hi_n in 1..16 {
            let idx = base | hi_n;
            if let Some(v) = bucket_reduce_if_nonzero(&sc.c_lh[idx]) {
                seg_c01.mac(prod_lh[idx], v);
            }
        }
    }

    let q0_v = seg_q0.reduce();
    let c01_v = seg_c01.reduce();
    let d2_minus_q1 = q0_v.add(t_sum).sub(c01_v.add(c01_v));
    (seg_l0.reduce(), q0_v, d2_minus_q1)
}

/// AVX-512F Round-5 segment evaluator returning `(seg_l0, q0, d2)` (`l1`/`q1` derived).
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r5_seg_avx512<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    l0r: &[Fq4; 256],
    l1r: &[Fq4; 256],
    l2r: &[Fq4; 256],
    l3r: &[Fq4; 256],
    nib5: &[[Fq4; 16]; 8],
) -> (Fq4, Fq4, Fq4) {
    let mut br0 = [[ZmmBucket::ZERO; 16]; 8];
    let mut seg_q0 = P::default();
    let mut seg_d2 = P::default();
    let rho_ptr = rho_lo.as_ptr();

    for j in j_start..seg_end {
        let w = *plane.get_unchecked(j);
        if w != 0 {
            let u0 = w as u32;
            let u1 = (w >> 32) as u32;
            let lo_idx = j & mask;
            let et_l = *tau_lo.get_unchecked(lo_idx);
            let b0 = if u0 == 0 {
                Fq4::ZERO
            } else {
                let vr = zmm_from_fq4(rho_ptr.add(lo_idx));
                let mut t = u0;
                for k in 0..8 {
                    let n = (t & 0xf) as usize;
                    t >>= 4;
                    zmm_add_bucket(br0[k].as_mut_ptr().add(n), vr);
                }
                l0r[(u0 & 0xff) as usize]
                    .add(l1r[((u0 >> 8) & 0xff) as usize])
                    .add(l2r[((u0 >> 16) & 0xff) as usize])
                    .add(l3r[(u0 >> 24) as usize])
            };
            let b1 = if u1 == 0 {
                Fq4::ZERO
            } else {
                l0r[(u1 & 0xff) as usize]
                    .add(l1r[((u1 >> 8) & 0xff) as usize])
                    .add(l2r[((u1 >> 16) & 0xff) as usize])
                    .add(l3r[(u1 >> 24) as usize])
            };
            if u0 != 0 && u0 != u32::MAX {
                seg_q0.mac(et_l, b0.square().sub(b0));
            }
            if u0 != u1 {
                let d = b1.sub(b0);
                seg_d2.mac(et_l, d.square());
            }
        }
    }

    let mut seg_l0 = P::default();
    for k in 0..8 {
        for n in 1..16 {
            if let Some(v) = bucket_reduce_if_nonzero(&br0[k][n]) {
                seg_l0.mac(nib5[k][n], v);
            }
        }
    }
    (seg_l0.reduce(), seg_q0.reduce(), seg_d2.reduce())
}

// ============================================================================
// AVX-512IFMA 8-wide SoA F_{q^4} arithmetic and segment kernels (R5, R6, R7+)
// ============================================================================

const P: u64 = crate::field::P;
const EPSILON: u64 = (1u64 << 32) + 31;
const MASK52: u64 = (1u64 << 52) - 1;
const K104: u64 = (1u64 << 45) + 7936;
const IFMA_FLUSH_LIMIT: u32 = 512;

/// Eight `F_{q^4}` elements in Structure-of-Arrays power basis of `v` (`v^4 = 3`):
/// `[p0, p1, p2, p3] = [c0.c0, c1.c0, c0.c1, c1.c1]`, each coordinate canonical in `[0, P)`.
type Fq4x8 = [__m512i; 4];

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn add_f8(x: __m512i, y: __m512i, v_eps: __m512i, v_p: __m512i) -> __m512i {
    let s = _mm512_add_epi64(x, y);
    let c = _mm512_cmplt_epu64_mask(s, x);
    let s = _mm512_mask_add_epi64(s, c, s, v_eps);
    let ge = _mm512_cmpge_epu64_mask(s, v_p);
    _mm512_mask_sub_epi64(s, ge, s, v_p)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn add_lazy_f8(u: __m512i, t_canon: __m512i, v_eps: __m512i) -> __m512i {
    let s = _mm512_add_epi64(u, t_canon);
    let c = _mm512_cmplt_epu64_mask(s, u);
    _mm512_mask_add_epi64(s, c, s, v_eps)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn sub_f8(x: __m512i, y: __m512i, v_eps: __m512i) -> __m512i {
    let d = _mm512_sub_epi64(x, y);
    let b = _mm512_cmplt_epu64_mask(x, y);
    _mm512_mask_sub_epi64(d, b, d, v_eps)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn mul_eta_f8(x: __m512i, v_eps: __m512i, v_p: __m512i) -> __m512i {
    let two = add_f8(x, x, v_eps, v_p);
    add_f8(two, x, v_eps, v_p)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fq4x8_add(a: Fq4x8, b: Fq4x8, v_eps: __m512i, v_p: __m512i) -> Fq4x8 {
    [
        add_f8(a[0], b[0], v_eps, v_p),
        add_f8(a[1], b[1], v_eps, v_p),
        add_f8(a[2], b[2], v_eps, v_p),
        add_f8(a[3], b[3], v_eps, v_p),
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fq4x8_sub(a: Fq4x8, b: Fq4x8, v_eps: __m512i) -> Fq4x8 {
    [
        sub_f8(a[0], b[0], v_eps),
        sub_f8(a[1], b[1], v_eps),
        sub_f8(a[2], b[2], v_eps),
        sub_f8(a[3], b[3], v_eps),
    ]
}

/// Load 8 consecutive `Fq4` elements (memory layout `[c0.c0, c0.c1, c1.c0, c1.c1]`) into
/// SoA power basis `[p0, p1, p2, p3] = [c0.c0, c1.c0, c0.c1, c1.c1]`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_fq4x8(ptr: *const Fq4, idx01: __m512i, idx23: __m512i) -> Fq4x8 {
    let p = ptr as *const u64;
    let z0 = _mm512_loadu_si512(p as *const __m512i);
    let z1 = _mm512_loadu_si512(p.add(8) as *const __m512i);
    let z2 = _mm512_loadu_si512(p.add(16) as *const __m512i);
    let z3 = _mm512_loadu_si512(p.add(24) as *const __m512i);

    let t0 = _mm512_permutex2var_epi64(z0, idx01, z1);
    let t1 = _mm512_permutex2var_epi64(z0, idx23, z1);
    let t2 = _mm512_permutex2var_epi64(z2, idx01, z3);
    let t3 = _mm512_permutex2var_epi64(z2, idx23, z3);

    let p0 = _mm512_shuffle_i64x2::<0x44>(t0, t2);
    let p2 = _mm512_shuffle_i64x2::<0xEE>(t0, t2);
    let p1 = _mm512_shuffle_i64x2::<0x44>(t1, t3);
    let p3 = _mm512_shuffle_i64x2::<0xEE>(t1, t3);
    [p0, p1, p2, p3]
}

/// Store 8 `Fq4` elements from SoA power basis `[p0, p1, p2, p3]` into contiguous memory
/// layout `[c0.c0, c0.c1, c1.c0, c1.c1]`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_fq4x8(ptr: *mut Fq4, v: Fq4x8) {
    let p = ptr as *mut u64;
    // Interleave (p0, p2) = (c0.c0, c0.c1) and (p1, p3) = (c1.c0, c1.c1) per 128-bit lane.
    let lo_c0 = _mm512_unpacklo_epi64(v[0], v[2]); // [e0.c0, e2.c0, e4.c0, e6.c0]
    let hi_c0 = _mm512_unpackhi_epi64(v[0], v[2]); // [e1.c0, e3.c0, e5.c0, e7.c0]
    let lo_c1 = _mm512_unpacklo_epi64(v[1], v[3]); // [e0.c1, e2.c1, e4.c1, e6.c1]
    let hi_c1 = _mm512_unpackhi_epi64(v[1], v[3]); // [e1.c1, e3.c1, e5.c1, e7.c1]

    // Combine c0 and c1 into full 256-bit Fq4s in 128-bit pairs.
    let a0 = _mm512_shuffle_i64x2::<0x44>(lo_c0, lo_c1); // [e0.c0, e2.c0, e0.c1, e2.c1]
    let a1 = _mm512_shuffle_i64x2::<0x44>(hi_c0, hi_c1); // [e1.c0, e3.c0, e1.c1, e3.c1]
    let a2 = _mm512_shuffle_i64x2::<0xEE>(lo_c0, lo_c1); // [e4.c0, e6.c0, e4.c1, e6.c1]
    let a3 = _mm512_shuffle_i64x2::<0xEE>(hi_c0, hi_c1); // [e5.c0, e7.c0, e5.c1, e7.c1]

    let e0 = _mm512_shuffle_i64x2::<0x88>(a0, a1); // [e0.c0, e0.c1, e1.c0, e1.c1]
    let e2 = _mm512_shuffle_i64x2::<0xDD>(a0, a1); // [e2.c0, e2.c1, e3.c0, e3.c1]
    let e4 = _mm512_shuffle_i64x2::<0x88>(a2, a3); // [e4.c0, e4.c1, e5.c0, e5.c1]
    let e6 = _mm512_shuffle_i64x2::<0xDD>(a2, a3); // [e6.c0, e6.c1, e7.c0, e7.c1]

    _mm512_storeu_si512(p as *mut __m512i, e0);
    _mm512_storeu_si512(p.add(8) as *mut __m512i, e2);
    _mm512_storeu_si512(p.add(16) as *mut __m512i, e4);
    _mm512_storeu_si512(p.add(24) as *mut __m512i, e6);
}

/// De-interleave two contiguous 8-element SoA batches `(f0, f1)` representing 16 elements
/// `e0..e15` into `(even, odd)` = `([e0,e2,...,e14], [e1,e3,...,e15])`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn deinterleave_fq4x8(
    f0: Fq4x8,
    f1: Fq4x8,
    idx_even: __m512i,
    idx_odd: __m512i,
) -> (Fq4x8, Fq4x8) {
    let ev = [
        _mm512_permutex2var_epi64(f0[0], idx_even, f1[0]),
        _mm512_permutex2var_epi64(f0[1], idx_even, f1[1]),
        _mm512_permutex2var_epi64(f0[2], idx_even, f1[2]),
        _mm512_permutex2var_epi64(f0[3], idx_even, f1[3]),
    ];
    let od = [
        _mm512_permutex2var_epi64(f0[0], idx_odd, f1[0]),
        _mm512_permutex2var_epi64(f0[1], idx_odd, f1[1]),
        _mm512_permutex2var_epi64(f0[2], idx_odd, f1[2]),
        _mm512_permutex2var_epi64(f0[3], idx_odd, f1[3]),
    ];
    (ev, od)
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn ifma_mac_3limb(
    r0: &mut __m512i,
    r1: &mut __m512i,
    r2: &mut __m512i,
    u0: __m512i,
    u1: __m512i,
    v0: __m512i,
    v1: __m512i,
) {
    *r0 = _mm512_madd52lo_epu64(*r0, u0, v0);
    *r1 = _mm512_madd52hi_epu64(*r1, u0, v0);
    *r1 = _mm512_madd52lo_epu64(*r1, u0, v1);
    *r2 = _mm512_madd52hi_epu64(*r2, u0, v1);
    *r1 = _mm512_madd52lo_epu64(*r1, u1, v0);
    *r2 = _mm512_madd52hi_epu64(*r2, u1, v0);
    *r2 = _mm512_madd52lo_epu64(*r2, u1, v1);
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn ifma_sqr_3limb(
    r0: &mut __m512i,
    r1: &mut __m512i,
    r2: &mut __m512i,
    u0: __m512i,
    u1: __m512i,
) {
    let u1_x2 = _mm512_add_epi64(u1, u1);
    *r0 = _mm512_madd52lo_epu64(*r0, u0, u0);
    *r1 = _mm512_madd52hi_epu64(*r1, u0, u0);
    *r1 = _mm512_madd52lo_epu64(*r1, u0, u1_x2);
    *r2 = _mm512_madd52hi_epu64(*r2, u0, u1_x2);
    *r2 = _mm512_madd52lo_epu64(*r2, u1, u1);
}

/// Reduce 8 lanes of `r0 + r1 * 2^52 + r2 * 2^104` modulo `P` into canonical `[0, P)`.
/// Valid for sums of up to 4 products of `< 2^64` operands (`r0, r1 < 2^56`, `r2 < 2^30`).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn reduce3_f8(
    r0: __m512i,
    r1: __m512i,
    r2: __m512i,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> __m512i {
    let zero = _mm512_setzero_si512();
    let t0 = _mm512_madd52lo_epu64(r0, r2, v_k104);
    let t1 = _mm512_madd52hi_epu64(r1, r2, v_k104);
    let t1 = _mm512_add_epi64(t1, _mm512_srli_epi64::<52>(t0));
    let t0 = _mm512_and_si512(t0, v_mask52);

    let lo64 = _mm512_or_si512(t0, _mm512_slli_epi64::<52>(t1));
    let hi = _mm512_srli_epi64::<12>(t1);

    let e0 = _mm512_madd52lo_epu64(zero, hi, v_eps);
    let e1 = _mm512_madd52hi_epu64(zero, hi, v_eps);
    let e_lo64 = _mm512_or_si512(e0, _mm512_slli_epi64::<52>(e1));
    let e_hi = _mm512_srli_epi64::<12>(e1);

    let s1 = _mm512_add_epi64(lo64, e_lo64);
    let c1 = _mm512_cmplt_epu64_mask(s1, lo64);
    let hi2 = _mm512_mask_add_epi64(e_hi, c1, e_hi, v_one);

    let fold2 = _mm512_madd52lo_epu64(zero, hi2, v_eps);
    let s2 = _mm512_add_epi64(s1, fold2);
    let c2 = _mm512_cmplt_epu64_mask(s2, s1);
    let s3 = _mm512_mask_add_epi64(s2, c2, s2, v_eps);
    let ge = _mm512_cmpge_epu64_mask(s3, v_p);
    _mm512_mask_sub_epi64(s3, ge, s3, v_p)
}

/// 8-wide IFMA `Fq4::square` using the 10-product lazy formula (4 modular reductions total).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn fq4x8_square(
    p: Fq4x8,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> Fq4x8 {
    let d0 = add_f8(p[0], p[0], v_eps, v_p);
    let d1 = add_f8(p[1], p[1], v_eps, v_p);
    let d2 = add_f8(p[2], p[2], v_eps, v_p);
    let t2 = mul_eta_f8(p[2], v_eps, v_p);
    let t3 = mul_eta_f8(p[3], v_eps, v_p);

    let p0l = _mm512_and_si512(p[0], v_mask52);
    let p0h = _mm512_srli_epi64::<52>(p[0]);
    let p1l = _mm512_and_si512(p[1], v_mask52);
    let p1h = _mm512_srli_epi64::<52>(p[1]);
    let p2l = _mm512_and_si512(p[2], v_mask52);
    let p2h = _mm512_srli_epi64::<52>(p[2]);
    let p3l = _mm512_and_si512(p[3], v_mask52);
    let p3h = _mm512_srli_epi64::<52>(p[3]);

    let d0l = _mm512_and_si512(d0, v_mask52);
    let d0h = _mm512_srli_epi64::<52>(d0);
    let d1l = _mm512_and_si512(d1, v_mask52);
    let d1h = _mm512_srli_epi64::<52>(d1);
    let d2l = _mm512_and_si512(d2, v_mask52);
    let d2h = _mm512_srli_epi64::<52>(d2);
    let t2l = _mm512_and_si512(t2, v_mask52);
    let t2h = _mm512_srli_epi64::<52>(t2);
    let t3l = _mm512_and_si512(t3, v_mask52);
    let t3h = _mm512_srli_epi64::<52>(t3);

    let z = _mm512_setzero_si512();

    // r0 = p0*p0 + d1*t3 + p2*t2
    let (mut a0, mut a1, mut a2) = (z, z, z);
    ifma_sqr_3limb(&mut a0, &mut a1, &mut a2, p0l, p0h);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, d1l, d1h, t3l, t3h);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p2l, p2h, t2l, t2h);
    let r0 = reduce3_f8(a0, a1, a2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r1 = d0*p1 + d2*t3
    let (mut b0, mut b1, mut b2) = (z, z, z);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, d0l, d0h, p1l, p1h);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, d2l, d2h, t3l, t3h);
    let r1 = reduce3_f8(b0, b1, b2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r2 = d0*p2 + p1*p1 + p3*t3
    let (mut c0, mut c1, mut c2) = (z, z, z);
    ifma_mac_3limb(&mut c0, &mut c1, &mut c2, d0l, d0h, p2l, p2h);
    ifma_sqr_3limb(&mut c0, &mut c1, &mut c2, p1l, p1h);
    ifma_mac_3limb(&mut c0, &mut c1, &mut c2, p3l, p3h, t3l, t3h);
    let r2 = reduce3_f8(c0, c1, c2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r3 = d0*p3 + d1*p2
    let (mut e0, mut e1, mut e2) = (z, z, z);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, d0l, d0h, p3l, p3h);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, d1l, d1h, p2l, p2h);
    let r3 = reduce3_f8(e0, e1, e2, v_mask52, v_k104, v_eps, v_p, v_one);

    [r0, r1, r2, r3]
}

/// Pre-split broadcast of a scalar `Fq4` constant `q` (and `3*q1, 3*q2, 3*q3`) for 8-wide IFMA
/// multiplication `p * q`.
struct Fq4ConstIfma {
    ql: [__m512i; 4],
    qh: [__m512i; 4],
    q3l: [__m512i; 4],
    q3h: [__m512i; 4],
}

impl Fq4ConstIfma {
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn new(q: Fq4) -> Self {
        let vals = [q.c0.c0.0, q.c1.c0.0, q.c0.c1.0, q.c1.c1.0];
        let vals3 = [
            F(vals[0]).mul_eta().0,
            F(vals[1]).mul_eta().0,
            F(vals[2]).mul_eta().0,
            F(vals[3]).mul_eta().0,
        ];
        Self {
            ql: core::array::from_fn(|k| _mm512_set1_epi64((vals[k] & MASK52) as i64)),
            qh: core::array::from_fn(|k| _mm512_set1_epi64((vals[k] >> 52) as i64)),
            q3l: core::array::from_fn(|k| _mm512_set1_epi64((vals3[k] & MASK52) as i64)),
            q3h: core::array::from_fn(|k| _mm512_set1_epi64((vals3[k] >> 52) as i64)),
        }
    }
}

/// 8-wide IFMA multiplication of `p` by a broadcast constant `c` (4 modular reductions total).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn fq4x8_mul_const(
    p: Fq4x8,
    c: &Fq4ConstIfma,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> Fq4x8 {
    let p0l = _mm512_and_si512(p[0], v_mask52);
    let p0h = _mm512_srli_epi64::<52>(p[0]);
    let p1l = _mm512_and_si512(p[1], v_mask52);
    let p1h = _mm512_srli_epi64::<52>(p[1]);
    let p2l = _mm512_and_si512(p[2], v_mask52);
    let p2h = _mm512_srli_epi64::<52>(p[2]);
    let p3l = _mm512_and_si512(p[3], v_mask52);
    let p3h = _mm512_srli_epi64::<52>(p[3]);

    let z = _mm512_setzero_si512();

    // r0 = p0*q0 + p1*3q3 + p2*3q2 + p3*3q1
    let (mut a0, mut a1, mut a2) = (z, z, z);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p0l, p0h, c.ql[0], c.qh[0]);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p1l, p1h, c.q3l[3], c.q3h[3]);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p2l, p2h, c.q3l[2], c.q3h[2]);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p3l, p3h, c.q3l[1], c.q3h[1]);
    let r0 = reduce3_f8(a0, a1, a2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r1 = p0*q1 + p1*q0 + p2*3q3 + p3*3q2
    let (mut b0, mut b1, mut b2) = (z, z, z);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p0l, p0h, c.ql[1], c.qh[1]);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p1l, p1h, c.ql[0], c.qh[0]);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p2l, p2h, c.q3l[3], c.q3h[3]);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p3l, p3h, c.q3l[2], c.q3h[2]);
    let r1 = reduce3_f8(b0, b1, b2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r2 = p0*q2 + p1*q1 + p2*q0 + p3*3q3
    let (mut d0, mut d1, mut d2) = (z, z, z);
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p0l, p0h, c.ql[2], c.qh[2]);
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p1l, p1h, c.ql[1], c.qh[1]);
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p2l, p2h, c.ql[0], c.qh[0]);
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p3l, p3h, c.q3l[3], c.q3h[3]);
    let r2 = reduce3_f8(d0, d1, d2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r3 = p0*q3 + p1*q2 + p2*q1 + p3*q0
    let (mut e0, mut e1, mut e2) = (z, z, z);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p0l, p0h, c.ql[3], c.qh[3]);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p1l, p1h, c.ql[2], c.qh[2]);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p2l, p2h, c.ql[1], c.qh[1]);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p3l, p3h, c.ql[0], c.qh[0]);
    let r3 = reduce3_f8(e0, e1, e2, v_mask52, v_k104, v_eps, v_p, v_one);

    [r0, r1, r2, r3]
}

/// 8-wide AVX-512IFMA Karatsuba-9 product accumulator (`sum_i a_i * b_i` in `F_{q^4}`).
///
/// Each channel accumulates 8 parallel 52-bit radix-3 products via 7 IFMA instructions (63 IFMAs
/// per 8 `Fq4` MACs) and flushes every `512` batches (`4096` terms) into canonical `F` sums.
#[repr(C, align(64))]
struct IfmaFq4ProdAcc {
    a0: [[u64; 8]; 9],
    a1: [[u64; 8]; 9],
    a2: [[u64; 8]; 9],
    flushed: [F; 9],
    count: u32,
}

impl IfmaFq4ProdAcc {
    #[inline]
    fn new() -> Self {
        Self {
            a0: [[0u64; 8]; 9],
            a1: [[0u64; 8]; 9],
            a2: [[0u64; 8]; 9],
            flushed: [F::ZERO; 9],
            count: 0,
        }
    }

    #[inline(never)]
    fn flush(&mut self) {
        for ch in 0..9 {
            let mut sum = 0u128;
            for lane in 0..8 {
                sum += (self.a0[ch][lane] as u128)
                    + ((self.a1[ch][lane] as u128) << 52)
                    + (self.a2[ch][lane] as u128) * (K104 as u128);
            }
            self.flushed[ch] = self.flushed[ch].add(F(reduce128_pub(sum)));
            self.a0[ch] = [0u64; 8];
            self.a1[ch] = [0u64; 8];
            self.a2[ch] = [0u64; 8];
        }
        self.count = 0;
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mac8(&mut self, a: Fq4x8, b: Fq4x8, v_mask52: __m512i, v_eps: __m512i) {
        let p0 = a[0];
        let p1 = a[1];
        let p2 = a[2];
        let p3 = a[3];
        let q0 = b[0];
        let q1 = b[1];
        let q2 = b[2];
        let q3 = b[3];

        let p01 = add_lazy_f8(p0, p1, v_eps);
        let p23 = add_lazy_f8(p2, p3, v_eps);
        let q01 = add_lazy_f8(q0, q1, v_eps);
        let q23 = add_lazy_f8(q2, q3, v_eps);
        let p02 = add_lazy_f8(p0, p2, v_eps);
        let q02 = add_lazy_f8(q0, q2, v_eps);
        let p13 = add_lazy_f8(p1, p3, v_eps);
        let q13 = add_lazy_f8(q1, q3, v_eps);
        let p0123 = add_lazy_f8(add_lazy_f8(p01, p2, v_eps), p3, v_eps);
        let q0123 = add_lazy_f8(add_lazy_f8(q01, q2, v_eps), q3, v_eps);

        let ps = [p0, p1, p01, p2, p3, p23, p02, p13, p0123];
        let qs = [q0, q1, q01, q2, q3, q23, q02, q13, q0123];

        for ch in 0..9 {
            let mut r0 = _mm512_load_si512(self.a0[ch].as_ptr() as *const __m512i);
            let mut r1 = _mm512_load_si512(self.a1[ch].as_ptr() as *const __m512i);
            let mut r2 = _mm512_load_si512(self.a2[ch].as_ptr() as *const __m512i);
            let ul = _mm512_and_si512(ps[ch], v_mask52);
            let uh = _mm512_srli_epi64::<52>(ps[ch]);
            let vl = _mm512_and_si512(qs[ch], v_mask52);
            let vh = _mm512_srli_epi64::<52>(qs[ch]);
            ifma_mac_3limb(&mut r0, &mut r1, &mut r2, ul, uh, vl, vh);
            _mm512_store_si512(self.a0[ch].as_mut_ptr() as *mut __m512i, r0);
            _mm512_store_si512(self.a1[ch].as_mut_ptr() as *mut __m512i, r1);
            _mm512_store_si512(self.a2[ch].as_mut_ptr() as *mut __m512i, r2);
        }

        self.count += 1;
        if self.count == IFMA_FLUSH_LIMIT {
            self.flush();
        }
    }

    #[inline]
    fn reduce(mut self) -> Fq4 {
        if self.count > 0 {
            self.flush();
        }
        let c = self.flushed;
        let d1 = c[2].sub(c[0]).sub(c[1]);
        let d5 = c[5].sub(c[3]).sub(c[4]);
        let d2 = c[1].add(c[6]).sub(c[0]).sub(c[3]);
        let d4 = c[3].add(c[7]).sub(c[1]).sub(c[4]);
        let d3 = c[8].sub(c[6]).sub(c[7]).sub(d1).sub(d5);
        let r0 = c[0].add(d4.mul_eta());
        let r1 = d1.add(d5.mul_eta());
        let r2 = d2.add(c[4].mul_eta());
        let r3 = d3;
        Fq4::from_base_coeffs(r0, r2, r1, r3)
    }
}

/// Fast AVX-512F 8-byte LUT word decoder for Round 6 switchover (7 `vpaddq` + 1 reduction).
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn decode_word_avx512(w: u64, lut6: &[[Fq4; 256]; 8]) -> Fq4 {
    if w == 0 {
        return Fq4::ZERO;
    }
    let mut acc = zmm_from_fq4(&lut6[0][(w & 0xff) as usize]);
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[1][((w >> 8) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[2][((w >> 16) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[3][((w >> 24) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[4][((w >> 32) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[5][((w >> 40) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[6][((w >> 48) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[7][(w >> 56) as usize]));
    zmm_reduce_fq4(acc)
}

/// Decode `(1 - r) * word(w0) + r * word(w1)` from pre-scaled 8-byte LUTs `(dtab0, dtab1)` with
/// a single `zmm_reduce_fq4` reduction and zero field multiplications.
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn decode_word_pair_avx512(
    w0: u64,
    w1: u64,
    dtab0: &[[Fq4; 256]; 8],
    dtab1: &[[Fq4; 256]; 8],
) -> Fq4 {
    if (w0 | w1) == 0 {
        return Fq4::ZERO;
    }
    if w1 == 0 {
        return decode_word_avx512(w0, dtab0);
    }
    if w0 == 0 {
        return decode_word_avx512(w1, dtab1);
    }
    let mut acc = _mm512_add_epi64(
        zmm_from_fq4(&dtab0[0][(w0 & 0xff) as usize]),
        zmm_from_fq4(&dtab1[0][(w1 & 0xff) as usize]),
    );
    for pos in 1..8 {
        acc = _mm512_add_epi64(
            acc,
            zmm_from_fq4(&dtab0[pos][((w0 >> (8 * pos)) & 0xff) as usize]),
        );
        acc = _mm512_add_epi64(
            acc,
            zmm_from_fq4(&dtab1[pos][((w1 >> (8 * pos)) & 0xff) as usize]),
        );
    }
    zmm_reduce_fq4(acc)
}

/// Single-pass AVX-512IFMA Round-4 segment evaluator: decodes 16-bit halfwords `(h0, h1)` from
/// L1D-resident byte LUTs `(lut_lo, lut_hi)` and accumulates `(L0, L1, Q0, Q1, D2)` 8 pairs at a
/// time in registers (`fq4x8_square` + `IfmaFq4ProdAcc`), eliminating multi-pass L2 bucket RMWs.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r4_seg_ifma<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    lut_lo: &[Fq4; 256],
    lut_hi: &[Fq4; 256],
) -> (Fq4, Fq4, Fq4) {
    let mut acc_l0 = IfmaFq4ProdAcc::new();
    let mut acc_q0 = IfmaFq4ProdAcc::new();
    let mut acc_d2 = IfmaFq4ProdAcc::new();
    let mut tail_l0 = P::default();
    let mut tail_q0 = P::default();
    let mut tail_d2 = P::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let mut buf_b0 = [Fq4::ZERO; 8];
    let mut buf_b1 = [Fq4::ZERO; 8];

    let mut j = j_start;
    if (j & 1) != 0 && j < seg_end {
        let pair = ((*plane.get_unchecked(j >> 1) >> 32) & 0xffff_ffff) as u32;
        if pair != 0 {
            let h0 = (pair & 0xffff) as usize;
            let h1 = (pair >> 16) as usize;
            let lo_idx = j & mask;
            let er_l = *rho_ptr.add(lo_idx);
            let et_l = *tau_ptr.add(lo_idx);
            let b0 = if h0 == 0 { Fq4::ZERO } else { lut_lo[h0 & 0xff].add(lut_hi[h0 >> 8]) };
            let b1 = if h1 == 0 { Fq4::ZERO } else { lut_lo[h1 & 0xff].add(lut_hi[h1 >> 8]) };
            if h0 != 0 {
                tail_l0.mac(er_l, b0);
                if h0 != 0xffff {
                    tail_q0.mac(et_l, b0.square().sub(b0));
                }
            }
            if h0 != h1 {
                tail_d2.mac(et_l, b1.sub(b0).square());
            }
        }
        j += 1;
    }

    while j + 8 <= seg_end {
        let wp = plane.as_ptr().add(j >> 1);
        let w0 = *wp;
        let w1 = *wp.add(1);
        let w2 = *wp.add(2);
        let w3 = *wp.add(3);
        if (w0 | w1 | w2 | w3) != 0 {
            let pairs = [
                w0 as u32,
                (w0 >> 32) as u32,
                w1 as u32,
                (w1 >> 32) as u32,
                w2 as u32,
                (w2 >> 32) as u32,
                w3 as u32,
                (w3 >> 32) as u32,
            ];
            for lane in 0..8 {
                let p = pairs[lane];
                if p == 0 {
                    buf_b0[lane] = Fq4::ZERO;
                    buf_b1[lane] = Fq4::ZERO;
                } else {
                    let h0 = (p & 0xffff) as usize;
                    let h1 = (p >> 16) as usize;
                    buf_b0[lane] =
                        if h0 == 0 { Fq4::ZERO } else { lut_lo[h0 & 0xff].add(lut_hi[h0 >> 8]) };
                    buf_b1[lane] =
                        if h1 == 0 { Fq4::ZERO } else { lut_lo[h1 & 0xff].add(lut_hi[h1 >> 8]) };
                }
            }
            let lo_base = j & mask;
            let b0 = load_fq4x8(buf_b0.as_ptr(), idx01, idx23);
            let b1 = load_fq4x8(buf_b1.as_ptr(), idx01, idx23);
            let er = load_fq4x8(rho_ptr.add(lo_base), idx01, idx23);
            let et = load_fq4x8(tau_ptr.add(lo_base), idx01, idx23);

            let b0_sq = fq4x8_square(b0, v_mask52, v_k104, v_eps, v_p, v_one);
            let q0_t = fq4x8_sub(b0_sq, b0, v_eps);
            let diff = fq4x8_sub(b1, b0, v_eps);
            let d_sq = fq4x8_square(diff, v_mask52, v_k104, v_eps, v_p, v_one);

            acc_l0.mac8(er, b0, v_mask52, v_eps);
            acc_q0.mac8(et, q0_t, v_mask52, v_eps);
            acc_d2.mac8(et, d_sq, v_mask52, v_eps);
        }
        j += 8;
    }

    while j < seg_end {
        let pair = ((*plane.get_unchecked(j >> 1) >> (32 * (j & 1))) & 0xffff_ffff) as u32;
        if pair != 0 {
            let h0 = (pair & 0xffff) as usize;
            let h1 = (pair >> 16) as usize;
            let lo_idx = j & mask;
            let er_l = *rho_ptr.add(lo_idx);
            let et_l = *tau_ptr.add(lo_idx);
            let b0 = if h0 == 0 { Fq4::ZERO } else { lut_lo[h0 & 0xff].add(lut_hi[h0 >> 8]) };
            let b1 = if h1 == 0 { Fq4::ZERO } else { lut_lo[h1 & 0xff].add(lut_hi[h1 >> 8]) };
            if h0 != 0 {
                tail_l0.mac(er_l, b0);
                if h0 != 0xffff {
                    tail_q0.mac(et_l, b0.square().sub(b0));
                }
            }
            if h0 != h1 {
                tail_d2.mac(et_l, b1.sub(b0).square());
            }
        }
        j += 1;
    }

    (
        acc_l0.reduce().add(tail_l0.reduce()),
        acc_q0.reduce().add(tail_q0.reduce()),
        acc_d2.reduce().add(tail_d2.reduce()),
    )
}

/// AVX-512IFMA Round-5 segment evaluator: branchless ZMM nibble buckets for `L0` plus
/// 8-wide IFMA `square8` and `IfmaFq4ProdAcc` for `Q0/D2` (`L1/Q1` derived).
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r5_seg_ifma<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    l0r: &[Fq4; 256],
    l1r: &[Fq4; 256],
    l2r: &[Fq4; 256],
    l3r: &[Fq4; 256],
    nib5: &[[Fq4; 16]; 8],
) -> (Fq4, Fq4, Fq4) {
    let mut br0 = [[ZmmBucket::ZERO; 16]; 8];
    let mut acc_q0 = IfmaFq4ProdAcc::new();
    let mut acc_d2 = IfmaFq4ProdAcc::new();
    let mut tail_q0 = P::default();
    let mut tail_d2 = P::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let mut buf_b0 = [Fq4::ZERO; 8];
    let mut buf_b1 = [Fq4::ZERO; 8];

    let mut j = j_start;
    while j + 8 <= seg_end {
        let lo_base = j & mask;
        for lane in 0..8 {
            let w = *plane.get_unchecked(j + lane);
            if w == 0 {
                buf_b0[lane] = Fq4::ZERO;
                buf_b1[lane] = Fq4::ZERO;
            } else {
                let u0 = w as u32;
                let u1 = (w >> 32) as u32;
                buf_b0[lane] = if u0 == 0 {
                    Fq4::ZERO
                } else {
                    let vr = zmm_from_fq4(rho_ptr.add(lo_base + lane));
                    let mut t = u0;
                    for k in 0..8 {
                        let n = (t & 0xf) as usize;
                        t >>= 4;
                        zmm_add_bucket(br0[k].as_mut_ptr().add(n), vr);
                    }
                    l0r[(u0 & 0xff) as usize]
                        .add(l1r[((u0 >> 8) & 0xff) as usize])
                        .add(l2r[((u0 >> 16) & 0xff) as usize])
                        .add(l3r[(u0 >> 24) as usize])
                };
                buf_b1[lane] = if u1 == 0 {
                    Fq4::ZERO
                } else {
                    l0r[(u1 & 0xff) as usize]
                        .add(l1r[((u1 >> 8) & 0xff) as usize])
                        .add(l2r[((u1 >> 16) & 0xff) as usize])
                        .add(l3r[(u1 >> 24) as usize])
                };
            }
        }
        let b0 = load_fq4x8(buf_b0.as_ptr(), idx01, idx23);
        let b1 = load_fq4x8(buf_b1.as_ptr(), idx01, idx23);
        let et = load_fq4x8(tau_ptr.add(lo_base), idx01, idx23);
        let b0_sq = fq4x8_square(b0, v_mask52, v_k104, v_eps, v_p, v_one);
        let q0_t = fq4x8_sub(b0_sq, b0, v_eps);
        let diff = fq4x8_sub(b1, b0, v_eps);
        let d_sq = fq4x8_square(diff, v_mask52, v_k104, v_eps, v_p, v_one);
        acc_q0.mac8(et, q0_t, v_mask52, v_eps);
        acc_d2.mac8(et, d_sq, v_mask52, v_eps);
        j += 8;
    }

    while j < seg_end {
        let w = *plane.get_unchecked(j);
        if w != 0 {
            let u0 = w as u32;
            let u1 = (w >> 32) as u32;
            let lo_idx = j & mask;
            let et_l = *tau_ptr.add(lo_idx);
            let b0 = if u0 == 0 {
                Fq4::ZERO
            } else {
                let vr = zmm_from_fq4(rho_ptr.add(lo_idx));
                let mut t = u0;
                for k in 0..8 {
                    let n = (t & 0xf) as usize;
                    t >>= 4;
                    zmm_add_bucket(br0[k].as_mut_ptr().add(n), vr);
                }
                l0r[(u0 & 0xff) as usize]
                    .add(l1r[((u0 >> 8) & 0xff) as usize])
                    .add(l2r[((u0 >> 16) & 0xff) as usize])
                    .add(l3r[(u0 >> 24) as usize])
            };
            let b1 = if u1 == 0 {
                Fq4::ZERO
            } else {
                l0r[(u1 & 0xff) as usize]
                    .add(l1r[((u1 >> 8) & 0xff) as usize])
                    .add(l2r[((u1 >> 16) & 0xff) as usize])
                    .add(l3r[(u1 >> 24) as usize])
            };
            if u0 != 0 && u0 != u32::MAX {
                tail_q0.mac(et_l, b0.square().sub(b0));
            }
            if u0 != u1 {
                let d = b1.sub(b0);
                tail_d2.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    let mut seg_l0 = P::default();
    for k in 0..8 {
        for n in 1..16 {
            if let Some(v) = bucket_reduce_if_nonzero(&br0[k][n]) {
                seg_l0.mac(nib5[k][n], v);
            }
        }
    }
    (
        seg_l0.reduce(),
        acc_q0.reduce().add(tail_q0.reduce()),
        acc_d2.reduce().add(tail_d2.reduce()),
    )
}

/// AVX-512IFMA Round-6 switchover segment evaluator: decodes `src` words into `dst_sl` and
/// accumulates `(seg_l0, seg_q0, seg_d2)` 8 pairs at a time (`l1`/`q1` derived).
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r6_seg_ifma<P: ExtProdAcc<Fq4>>(
    src: &[u64],
    dst_sl: &mut [core::mem::MaybeUninit<Fq4>],
    j_lo: usize,
    j_start: usize,
    seg_end: usize,
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    lut6: &[[Fq4; 256]; 8],
) -> (Fq4, Fq4, Fq4) {
    let sl_len = dst_sl.len();
    let mut acc_l0 = IfmaFq4ProdAcc::new();
    let mut acc_q0 = IfmaFq4ProdAcc::new();
    let mut acc_d2 = IfmaFq4ProdAcc::new();
    let mut tail_l0 = P::default();
    let mut tail_q0 = P::default();
    let mut tail_d2 = P::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let dst_ptr = dst_sl.as_mut_ptr() as *mut Fq4;

    let z = _mm512_setzero_si512();
    let mut j = j_start;
    while j + 8 <= seg_end && 2 * (j - j_lo) + 16 <= sl_len {
        let off = j - j_lo;
        let i0 = 2 * j;
        let dst_base = dst_ptr.add(2 * off);
        let w_or0 = _mm512_loadu_si512(src.as_ptr().add(i0) as *const __m512i);
        let w_or1 = _mm512_loadu_si512(src.as_ptr().add(i0 + 8) as *const __m512i);
        let any_w = _mm512_or_si512(w_or0, w_or1);
        if _mm512_test_epi64_mask(any_w, any_w) == 0 {
            let z_ptr = dst_base as *mut __m512i;
            for zk in 0..8 {
                _mm512_storeu_si512(z_ptr.add(zk), z);
            }
            j += 8;
            continue;
        }
        for k in 0..16 {
            let v = decode_word_avx512(*src.get_unchecked(i0 + k), lut6);
            dst_base.add(k).write(v);
        }
        let f0 = load_fq4x8(dst_base, idx01, idx23);
        let f1 = load_fq4x8(dst_base.add(8), idx01, idx23);
        let (b0, b1) = deinterleave_fq4x8(f0, f1, idx_even, idx_odd);

        let lo_base = j & mask;
        let er = load_fq4x8(rho_ptr.add(lo_base), idx01, idx23);
        let et = load_fq4x8(tau_ptr.add(lo_base), idx01, idx23);

        let b0_sq = fq4x8_square(b0, v_mask52, v_k104, v_eps, v_p, v_one);
        let q0_t = fq4x8_sub(b0_sq, b0, v_eps);
        let diff = fq4x8_sub(b1, b0, v_eps);
        let d_sq = fq4x8_square(diff, v_mask52, v_k104, v_eps, v_p, v_one);

        acc_l0.mac8(er, b0, v_mask52, v_eps);
        acc_q0.mac8(et, q0_t, v_mask52, v_eps);
        acc_d2.mac8(et, d_sq, v_mask52, v_eps);
        j += 8;
    }

    while j < seg_end {
        let off = j - j_lo;
        let i0 = 2 * j;
        let b0 = decode_word_avx512(*src.get_unchecked(i0), lut6);
        dst_sl[2 * off].write(b0);
        let b1 = if 2 * off + 1 < sl_len {
            let v = decode_word_avx512(*src.get_unchecked(i0 + 1), lut6);
            dst_sl[2 * off + 1].write(v);
            v
        } else {
            Fq4::ZERO
        };
        if !(b0.is_zero() && b1.is_zero()) {
            let lo_idx = j & mask;
            let er_l = *rho_ptr.add(lo_idx);
            let et_l = *tau_ptr.add(lo_idx);
            if !b0.is_zero() {
                tail_l0.mac(er_l, b0);
                tail_q0.mac(et_l, b0.square().sub(b0));
            }
            let d = b1.sub(b0);
            if !d.is_zero() {
                tail_d2.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    (
        acc_l0.reduce().add(tail_l0.reduce()),
        acc_q0.reduce().add(tail_q0.reduce()),
        acc_d2.reduce().add(tail_d2.reduce()),
    )
}

/// AVX-512IFMA dense Round-7+ segment evaluator: folds `src` into `dst_sl` and evaluates
/// `(seg_l0, seg_q0, seg_d2)` 8 pairs (`32` source elements) at a time (`l1`/`q1` derived).
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r7_seg_ifma<P: ExtProdAcc<Fq4>>(
    src: &[Fq4],
    active_len: usize,
    r: Fq4,
    one_minus_r: Fq4,
    dst_sl: &mut [core::mem::MaybeUninit<Fq4>],
    j_lo: usize,
    j_start: usize,
    seg_end: usize,
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
) -> (Fq4, Fq4, Fq4) {
    let sl_len = dst_sl.len();
    let mut acc_l0 = IfmaFq4ProdAcc::new();
    let mut acc_q0 = IfmaFq4ProdAcc::new();
    let mut acc_d2 = IfmaFq4ProdAcc::new();
    let mut tail_l0 = P::default();
    let mut tail_q0 = P::default();
    let mut tail_d2 = P::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let r_const = Fq4ConstIfma::new(r);

    let src_ptr = src.as_ptr();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let dst_ptr = dst_sl.as_mut_ptr() as *mut Fq4;

    let z = _mm512_setzero_si512();
    let mut j = j_start;
    while j + 8 <= seg_end && 2 * (j - j_lo) + 16 <= sl_len && 4 * j + 32 <= active_len {
        let off = j - j_lo;
        let s0 = 4 * j;
        let dst_base = dst_ptr.add(2 * off);
        // Fast path for all-zero 32-element runs (redacted regions and sparse high bit-planes).
        let x0 = load_fq4x8(src_ptr.add(s0), idx01, idx23);
        let x1 = load_fq4x8(src_ptr.add(s0 + 8), idx01, idx23);
        let x2 = load_fq4x8(src_ptr.add(s0 + 16), idx01, idx23);
        let x3 = load_fq4x8(src_ptr.add(s0 + 24), idx01, idx23);
        let any01 = _mm512_or_si512(
            _mm512_or_si512(_mm512_or_si512(x0[0], x0[1]), _mm512_or_si512(x0[2], x0[3])),
            _mm512_or_si512(_mm512_or_si512(x1[0], x1[1]), _mm512_or_si512(x1[2], x1[3])),
        );
        let any23 = _mm512_or_si512(
            _mm512_or_si512(_mm512_or_si512(x2[0], x2[1]), _mm512_or_si512(x2[2], x2[3])),
            _mm512_or_si512(_mm512_or_si512(x3[0], x3[1]), _mm512_or_si512(x3[2], x3[3])),
        );
        let any = _mm512_or_si512(any01, any23);
        if _mm512_test_epi64_mask(any, any) == 0 {
            let z_ptr = dst_base as *mut __m512i;
            for zk in 0..8 {
                _mm512_storeu_si512(z_ptr.add(zk), z);
            }
            j += 8;
            continue;
        }
        // Fold 32 source Fq4s into 16 contiguous dst Fq4s (f0, f1).
        let (ev0, od0) = deinterleave_fq4x8(x0, x1, idx_even, idx_odd);
        let d0 = fq4x8_sub(od0, ev0, v_eps);
        let f0 = fq4x8_add(
            ev0,
            fq4x8_mul_const(d0, &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );

        let (ev1, od1) = deinterleave_fq4x8(x2, x3, idx_even, idx_odd);
        let d1 = fq4x8_sub(od1, ev1, v_eps);
        let f1 = fq4x8_add(
            ev1,
            fq4x8_mul_const(d1, &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );

        store_fq4x8(dst_base, f0);
        store_fq4x8(dst_base.add(8), f1);

        let (b0, b1) = deinterleave_fq4x8(f0, f1, idx_even, idx_odd);
        let lo_base = j & mask;
        let er = load_fq4x8(rho_ptr.add(lo_base), idx01, idx23);
        let et = load_fq4x8(tau_ptr.add(lo_base), idx01, idx23);

        let b0_sq = fq4x8_square(b0, v_mask52, v_k104, v_eps, v_p, v_one);
        let q0_t = fq4x8_sub(b0_sq, b0, v_eps);
        let diff = fq4x8_sub(b1, b0, v_eps);
        let d_sq = fq4x8_square(diff, v_mask52, v_k104, v_eps, v_p, v_one);

        acc_l0.mac8(er, b0, v_mask52, v_eps);
        acc_q0.mac8(et, q0_t, v_mask52, v_eps);
        acc_d2.mac8(et, d_sq, v_mask52, v_eps);
        j += 8;
    }

    while j < seg_end {
        let off = j - j_lo;
        let p0 = 2 * j;
        let s0 = 2 * p0;
        let a0 = *src_ptr.add(s0);
        let b0 = if s0 + 1 < active_len {
            a0.add(r.mul((*src_ptr.add(s0 + 1)).sub(a0)))
        } else {
            a0.mul(one_minus_r)
        };
        dst_sl[2 * off].write(b0);

        let b1 = if 2 * off + 1 < sl_len {
            let s1 = s0 + 2;
            let a1 = *src_ptr.add(s1);
            let v = if s1 + 1 < active_len {
                a1.add(r.mul((*src_ptr.add(s1 + 1)).sub(a1)))
            } else {
                a1.mul(one_minus_r)
            };
            dst_sl[2 * off + 1].write(v);
            v
        } else {
            Fq4::ZERO
        };

        if !(b0.is_zero() && b1.is_zero()) {
            let lo_idx = j & mask;
            let er_l = *rho_ptr.add(lo_idx);
            let et_l = *tau_ptr.add(lo_idx);
            if !b0.is_zero() {
                tail_l0.mac(er_l, b0);
                tail_q0.mac(et_l, b0.square().sub(b0));
            }
            let d = b1.sub(b0);
            if !d.is_zero() {
                tail_d2.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    (
        acc_l0.reduce().add(tail_l0.reduce()),
        acc_q0.reduce().add(tail_q0.reduce()),
        acc_d2.reduce().add(tail_d2.reduce()),
    )
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_pair_zmm(a: *const Fq4, b: *const Fq4) -> __m512i {
    let lo = _mm256_loadu_si256(a as *const __m256i);
    let hi = _mm256_loadu_si256(b as *const __m256i);
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

/// Load 8 strided `Fq4` elements (`ptr[k * stride]` for `k in 0..8`) into SoA power basis.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_fq4x8_strided(
    ptr: *const Fq4,
    stride: usize,
    idx01: __m512i,
    idx23: __m512i,
) -> Fq4x8 {
    let z0 = load_pair_zmm(ptr, ptr.add(stride));
    let z1 = load_pair_zmm(ptr.add(2 * stride), ptr.add(3 * stride));
    let z2 = load_pair_zmm(ptr.add(4 * stride), ptr.add(5 * stride));
    let z3 = load_pair_zmm(ptr.add(6 * stride), ptr.add(7 * stride));

    let t0 = _mm512_permutex2var_epi64(z0, idx01, z1);
    let t1 = _mm512_permutex2var_epi64(z0, idx23, z1);
    let t2 = _mm512_permutex2var_epi64(z2, idx01, z3);
    let t3 = _mm512_permutex2var_epi64(z2, idx23, z3);

    let p0 = _mm512_shuffle_i64x2::<0x44>(t0, t2);
    let p2 = _mm512_shuffle_i64x2::<0xEE>(t0, t2);
    let p1 = _mm512_shuffle_i64x2::<0x44>(t1, t3);
    let p3 = _mm512_shuffle_i64x2::<0xEE>(t1, t3);
    [p0, p1, p2, p3]
}

/// Load the table entries `tab[idx[k]]` (`k < 8`) into SoA power basis.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_fq4x8_idx(tab: *const Fq4, idx: [usize; 8], idx01: __m512i, idx23: __m512i) -> Fq4x8 {
    let z0 = load_pair_zmm(tab.add(idx[0]), tab.add(idx[1]));
    let z1 = load_pair_zmm(tab.add(idx[2]), tab.add(idx[3]));
    let z2 = load_pair_zmm(tab.add(idx[4]), tab.add(idx[5]));
    let z3 = load_pair_zmm(tab.add(idx[6]), tab.add(idx[7]));
    let t0 = _mm512_permutex2var_epi64(z0, idx01, z1);
    let t1 = _mm512_permutex2var_epi64(z0, idx23, z1);
    let t2 = _mm512_permutex2var_epi64(z2, idx01, z3);
    let t3 = _mm512_permutex2var_epi64(z2, idx23, z3);
    [
        _mm512_shuffle_i64x2::<0x44>(t0, t2),
        _mm512_shuffle_i64x2::<0x44>(t1, t3),
        _mm512_shuffle_i64x2::<0xEE>(t0, t2),
        _mm512_shuffle_i64x2::<0xEE>(t1, t3),
    ]
}

/// SoA of `tab[byte pos of word k]` for the eight words at `bytes` (little-endian `u64`s).
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn gather_bytes8(tab: &[Fq4], bytes: *const u8, pos: usize, idx01: __m512i, idx23: __m512i) -> Fq4x8 {
    debug_assert!(tab.len() >= 256);
    let idx: [usize; 8] = core::array::from_fn(|k| *bytes.add(8 * k + pos) as usize);
    load_fq4x8_idx(tab.as_ptr(), idx, idx01, idx23)
}

/// Lane-wise unreduced products of eight `F_{q^4}` pairs: per power-basis coordinate `k` the
/// 52-bit limb sums `(r0, r1, r2)` of `sum_{i <= k} p_i q_{k-i} + sum_{i > k} p_i 3 q_{k+4-i}`.
/// Exact for up to 33 accumulated products per lane (`r0 < 2^60`, `r1 < 2^61`).
type LaneProd8 = [[__m512i; 3]; 4];

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn lane_prod_mac(acc: &mut LaneProd8, p: Fq4x8, q: Fq4x8, v_mask52: __m512i, v_eps: __m512i, v_p: __m512i) {
    let z = _mm512_setzero_si512();
    let mut pp = [(z, z); 4];
    let mut qq = [(z, z); 4];
    let mut qt = [(z, z); 4];
    for k in 0..4 {
        pp[k] = split52(p[k], v_mask52);
        qq[k] = split52(q[k], v_mask52);
        if k > 0 {
            qt[k] = split52(mul_eta_f8(q[k], v_eps, v_p), v_mask52);
        }
    }
    for (k, a) in acc.iter_mut().enumerate() {
        let [mut a0, mut a1, mut a2] = *a;
        for (i, &(pl, ph)) in pp.iter().enumerate() {
            let (ql, qh) = if i <= k { qq[k - i] } else { qt[k + 4 - i] };
            ifma_mac_3limb(&mut a0, &mut a1, &mut a2, pl, ph, ql, qh);
        }
        *a = [a0, a1, a2];
    }
}

/// Canonical lanes of a [`LaneProd8`]: carry-normalize the limbs, then [`reduce3_f8`].
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn lane_prod_reduce(acc: &LaneProd8, v_mask52: __m512i, v_k104: __m512i, v_eps: __m512i, v_p: __m512i, v_one: __m512i) -> Fq4x8 {
    let mut out = [_mm512_setzero_si512(); 4];
    for (o, &[r0, r1, r2]) in out.iter_mut().zip(acc.iter()) {
        let r1 = _mm512_add_epi64(r1, _mm512_srli_epi64::<52>(r0));
        let r0 = _mm512_and_si512(r0, v_mask52);
        let r2 = _mm512_add_epi64(r2, _mm512_srli_epi64::<52>(r1));
        let r1 = _mm512_and_si512(r1, v_mask52);
        *o = reduce3_f8(r0, r1, r2, v_mask52, v_k104, v_eps, v_p, v_one);
    }
    out
}

/// Cross sums of the block-weighted `SC2` frequency rounds, eight blocks per step: for every
/// product `m < M`, `sum_blk et[blk] sum_l X_{l,m}(blk) Y_m(blk)` over `blk in [blk_lo, blk_hi)`
/// (a multiple of 8 blocks), where `X_{l,m} = sum_j xt[(l M + m) NX + j][byte(w_l[blk], xpos[m][j])]`,
/// `Y_m = sum_j yt[m NY + j][byte(w_l[blk], ypos[m][j])]` and every table has 256 canonical
/// entries with entry 0 zero. Tiles plane-outer so each plane's byte LUTs and the unreduced
/// `LaneProd8` tile accumulators stay resident in L1D. At most 33 planes.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc2_cross_sums_ifma<const M: usize, const NX: usize, const NY: usize>(
    planes: &[&[u64]],
    blk_lo: usize,
    blk_hi: usize,
    xpos: &[[usize; NX]; M],
    ypos: &[[usize; NY]; M],
    xt: &[&[Fq4]],
    yt: &[&[Fq4]],
    et: &[Fq4],
) -> [Fq4; M] {
    const MAX_TILE_G8: usize = 16;
    debug_assert!(planes.len() <= 33 && (blk_hi - blk_lo).is_multiple_of(8));
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let z = _mm512_setzero_si512();

    let xmask: [u64; M] =
        core::array::from_fn(|m| (0..NX).fold(0u64, |a, j| a | (0xffu64 << (8 * xpos[m][j]))));
    let ymask: [u64; M] =
        core::array::from_fn(|m| (0..NY).fold(0u64, |a, j| a | (0xffu64 << (8 * ypos[m][j]))));

    let t_cap = (32 / M.max(1)).clamp(8, MAX_TILE_G8);
    let mut acc_tile = [[[[z; 3]; 4]; MAX_TILE_G8]; M];
    let mut active_tile = [[false; MAX_TILE_G8]; M];
    let mut out: [IfmaFq4ProdAcc; M] = core::array::from_fn(|_| IfmaFq4ProdAcc::new());

    let mut tile_base = blk_lo;
    while tile_base < blk_hi {
        let t_groups = ((blk_hi - tile_base) / 8).min(t_cap);
        for m in 0..M {
            for t in 0..t_groups {
                acc_tile[m][t] = [[z; 3]; 4];
                active_tile[m][t] = false;
            }
        }

        for (l, pl) in planes.iter().enumerate() {
            let pl_ptr = pl.as_ptr().add(tile_base);
            for t in 0..t_groups {
                let words = pl_ptr.add(8 * t);
                let w: [u64; 8] = core::array::from_fn(|k| *words.add(k));
                if (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0 {
                    continue;
                }
                let bytes = w.as_ptr() as *const u8;
                for m in 0..M {
                    let xm = xmask[m];
                    let ym = ymask[m];
                    let mut m_any = false;
                    for &wk in &w {
                        if (wk & xm) != 0 && (wk & ym) != 0 {
                            m_any = true;
                            break;
                        }
                    }
                    if !m_any {
                        continue;
                    }
                    let base_xt = (l * M + m) * NX;
                    let mut x = gather_bytes8(xt[base_xt], bytes, xpos[m][0], idx01, idx23);
                    for j in 1..NX {
                        x = fq4x8_add(
                            x,
                            gather_bytes8(xt[base_xt + j], bytes, xpos[m][j], idx01, idx23),
                            v_eps,
                            v_p,
                        );
                    }
                    let base_yt = m * NY;
                    let mut y = gather_bytes8(yt[base_yt], bytes, ypos[m][0], idx01, idx23);
                    for j in 1..NY {
                        y = fq4x8_add(
                            y,
                            gather_bytes8(yt[base_yt + j], bytes, ypos[m][j], idx01, idx23),
                            v_eps,
                            v_p,
                        );
                    }
                    lane_prod_mac(&mut acc_tile[m][t], x, y, v_mask52, v_eps, v_p);
                    active_tile[m][t] = true;
                }
            }
        }

        for t in 0..t_groups {
            let mut any_m = false;
            for m in 0..M {
                if active_tile[m][t] {
                    any_m = true;
                    break;
                }
            }
            if !any_m {
                continue;
            }
            let e = load_fq4x8(et.as_ptr().add(tile_base + 8 * t), idx01, idx23);
            for m in 0..M {
                if active_tile[m][t] {
                    let a =
                        lane_prod_reduce(&acc_tile[m][t], v_mask52, v_k104, v_eps, v_p, v_one);
                    out[m].mac8(e, a, v_mask52, v_eps);
                }
            }
        }
        tile_base += 8 * t_groups;
    }
    out.map(|a| a.reduce())
}

/// Exact `u8` dot product against pre-expanded 32-bit-split `Fq4` weights (`[u64; 8]` per element),
/// avoiding per-element `vpmovzxdq` zero-extension inside hot streaming loops.
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
pub(crate) unsafe fn fq4_dot_u8_preexp_ifma(eq_exp: &[[u64; 8]], bytes: &[u8]) -> Fq4 {
    let n = eq_exp.len().min(bytes.len());
    debug_assert!(n <= (1 << 23));
    let ep = eq_exp.as_ptr() as *const __m512i;
    let bp = bytes.as_ptr();
    let z = _mm512_setzero_si512();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let mut s = 0usize;
    while s + 4 <= n {
        let v0 = _mm512_loadu_si512(ep.add(s));
        let v1 = _mm512_loadu_si512(ep.add(s + 1));
        let v2 = _mm512_loadu_si512(ep.add(s + 2));
        let v3 = _mm512_loadu_si512(ep.add(s + 3));
        a0 = _mm512_madd52lo_epu64(a0, v0, _mm512_set1_epi64(*bp.add(s) as i64));
        a1 = _mm512_madd52lo_epu64(a1, v1, _mm512_set1_epi64(*bp.add(s + 1) as i64));
        a2 = _mm512_madd52lo_epu64(a2, v2, _mm512_set1_epi64(*bp.add(s + 2) as i64));
        a3 = _mm512_madd52lo_epu64(a3, v3, _mm512_set1_epi64(*bp.add(s + 3) as i64));
        s += 4;
    }
    while s < n {
        let v = _mm512_loadu_si512(ep.add(s));
        a0 = _mm512_madd52lo_epu64(a0, v, _mm512_set1_epi64(*bp.add(s) as i64));
        s += 1;
    }
    let sum = _mm512_add_epi64(_mm512_add_epi64(a0, a1), _mm512_add_epi64(a2, a3));
    zmm_reduce_fq4(sum)
}

/// 8-wide AVX-512IFMA box-blur streaming run accumulator over a constant-`split.hi` run of
/// `run` pair-blocks (`bconv[lo0 + t * 2 * span]` paired with 1, 2, or 3 `g_ring` rows).
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_blur_run_prod_ifma(
    bconv: &[Fq4],
    lo0: usize,
    span: usize,
    ga: &[Fq4],
    gb: Option<&[Fq4]>,
    gc: Option<&[Fq4]>,
    h_base: usize,
    run: usize,
) -> [Fq4; 3] {
    let pair_span = span << 1;
    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc1 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);

    let bptr = bconv.as_ptr();
    let gap = ga.as_ptr();
    let gbp = gb.map(|s| s.as_ptr());
    let gcp = gc.map(|s| s.as_ptr());

    let mut t = 0usize;
    while t + 8 <= run {
        let lo = lo0 + t * pair_span;
        let r0 = load_fq4x8_strided(bptr.add(lo), pair_span, idx01, idx23);
        let r1 = load_fq4x8_strided(bptr.add(lo + span), pair_span, idx01, idx23);
        let r2 = fq4x8_sub(fq4x8_add(r1, r1, v_eps, v_p), r0, v_eps);

        let h = h_base + 2 * t;
        let a0 = load_fq4x8(gap.add(h), idx01, idx23);
        let a1 = load_fq4x8(gap.add(h + 8), idx01, idx23);
        let (mut g0, mut g1) = deinterleave_fq4x8(a0, a1, idx_even, idx_odd);
        if let Some(p) = gbp {
            let b0 = load_fq4x8(p.add(h), idx01, idx23);
            let b1 = load_fq4x8(p.add(h + 8), idx01, idx23);
            let (gb0, gb1) = deinterleave_fq4x8(b0, b1, idx_even, idx_odd);
            g0 = fq4x8_add(g0, gb0, v_eps, v_p);
            g1 = fq4x8_add(g1, gb1, v_eps, v_p);
        }
        if let Some(p) = gcp {
            let c0 = load_fq4x8(p.add(h), idx01, idx23);
            let c1 = load_fq4x8(p.add(h + 8), idx01, idx23);
            let (gc0, gc1) = deinterleave_fq4x8(c0, c1, idx_even, idx_odd);
            g0 = fq4x8_add(g0, gc0, v_eps, v_p);
            g1 = fq4x8_add(g1, gc1, v_eps, v_p);
        }
        let g2 = fq4x8_sub(fq4x8_add(g1, g1, v_eps, v_p), g0, v_eps);

        acc0.mac8(r0, g0, v_mask52, v_eps);
        acc1.mac8(r1, g1, v_mask52, v_eps);
        acc2.mac8(r2, g2, v_mask52, v_eps);
        t += 8;
    }

    while t < run {
        let lo = lo0 + t * pair_span;
        let r0 = *bptr.add(lo);
        let r1 = *bptr.add(lo + span);
        let r2 = r1.add(r1).sub(r0);
        let h = h_base + 2 * t;
        let mut g0 = *gap.add(h);
        let mut g1 = *gap.add(h + 1);
        if let Some(p) = gbp {
            g0 = g0.add(*p.add(h));
            g1 = g1.add(*p.add(h + 1));
        }
        if let Some(p) = gcp {
            g0 = g0.add(*p.add(h));
            g1 = g1.add(*p.add(h + 1));
        }
        let g2 = g1.add(g1).sub(g0);
        tail0.mac(r0, g0);
        tail1.mac(r1, g1);
        tail2.mac(r2, g2);
        t += 1;
    }

    [
        acc0.reduce().add(tail0.reduce()),
        acc1.reduce().add(tail1.reduce()),
        acc2.reduce().add(tail2.reduce()),
    ]
}

/// 8-wide AVX-512IFMA interior run kernel for switchover round `b = 5` (or general `eval_pairs`):
/// evaluates `f0, f1` via broadcast `split.hi[hi_yo]` constants, optionally writes `(out0, out1)`,
/// evaluates `g0, g1` with pre-expanded `eq_r`, and accumulates `[e0, e1, e2]` in `IfmaFq4ProdAcc`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_r5_interior_run_ifma(
    bconv: &[Fq4],
    hi_vals: &[Fq4],
    lo_starts: &[usize],
    span: usize,
    g_bytes: &[u8],
    eq_exp: &[[u64; 8]],
    mut out0: Option<&mut [core::mem::MaybeUninit<Fq4>]>,
    mut out1: Option<&mut [core::mem::MaybeUninit<Fq4>]>,
    vec_pairs: usize,
) -> [Fq4; 3] {
    let n_rows = hi_vals.len();
    debug_assert!((1..=3).contains(&n_rows));
    debug_assert_eq!(lo_starts.len(), n_rows);
    debug_assert_eq!(vec_pairs % 8, 0);

    let pair_span = span << 1;
    let c_hi = [
        Fq4ConstIfma::new(hi_vals[0]),
        Fq4ConstIfma::new(hi_vals[1.min(n_rows - 1)]),
        Fq4ConstIfma::new(hi_vals[2.min(n_rows - 1)]),
    ];

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let bptr = bconv.as_ptr();
    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc1 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();

    let mut t = 0usize;
    while t < vec_pairs {
        let lo0 = lo_starts[0] + t * pair_span;
        let mut f0 = fq4x8_mul_const(
            load_fq4x8_strided(bptr.add(lo0), pair_span, idx01, idx23),
            &c_hi[0],
            v_mask52,
            v_k104,
            v_eps,
            v_p,
            v_one,
        );
        let mut f1 = fq4x8_mul_const(
            load_fq4x8_strided(bptr.add(lo0 + span), pair_span, idx01, idx23),
            &c_hi[0],
            v_mask52,
            v_k104,
            v_eps,
            v_p,
            v_one,
        );
        for row_i in 1..n_rows {
            let lo = lo_starts[row_i] + t * pair_span;
            let p0 = fq4x8_mul_const(
                load_fq4x8_strided(bptr.add(lo), pair_span, idx01, idx23),
                &c_hi[row_i],
                v_mask52,
                v_k104,
                v_eps,
                v_p,
                v_one,
            );
            let p1 = fq4x8_mul_const(
                load_fq4x8_strided(bptr.add(lo + span), pair_span, idx01, idx23),
                &c_hi[row_i],
                v_mask52,
                v_k104,
                v_eps,
                v_p,
                v_one,
            );
            f0 = fq4x8_add(f0, p0, v_eps, v_p);
            f1 = fq4x8_add(f1, p1, v_eps, v_p);
        }

        if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
            store_fq4x8((s0.as_mut_ptr() as *mut Fq4).add(t), f0);
            store_fq4x8((s1.as_mut_ptr() as *mut Fq4).add(t), f1);
        }

        let mut g0_arr = [Fq4::ZERO; 8];
        let mut g1_arr = [Fq4::ZERO; 8];
        for lane in 0..8 {
            let base = (t + lane) * pair_span;
            g0_arr[lane] = fq4_dot_u8_preexp_ifma(eq_exp, &g_bytes[base..base + span]);
            g1_arr[lane] = fq4_dot_u8_preexp_ifma(eq_exp, &g_bytes[base + span..base + pair_span]);
        }
        let g0 = load_fq4x8(g0_arr.as_ptr(), idx01, idx23);
        let g1 = load_fq4x8(g1_arr.as_ptr(), idx01, idx23);
        let f2 = fq4x8_sub(fq4x8_add(f1, f1, v_eps, v_p), f0, v_eps);
        let g2 = fq4x8_sub(fq4x8_add(g1, g1, v_eps, v_p), g0, v_eps);

        acc0.mac8(f0, g0, v_mask52, v_eps);
        acc1.mac8(f1, g1, v_mask52, v_eps);
        acc2.mac8(f2, g2, v_mask52, v_eps);
        t += 8;
    }

    [acc0.reduce(), acc1.reduce(), acc2.reduce()]
}

/// Exact AVX-512IFMA Round-0 box-blur pair-dot over `npairs` column-sum pairs `(col[2t], col[2t+1])`:
/// `[sum blur_lo[2t] * col[2t], sum blur_lo[2t+1] * col[2t+1],
///   sum (blur_lo[2t] + blur_lo[2t+1]) * (col[2t] + col[2t+1])]`.
///
/// Uses `v0 + v1 < 2^33` directly in registers (`(v0 + v1) * (c0 + c1) < 2^44 < 2^52`), so each
/// pair takes only 3 `vpmadd52luq` instructions and 2 table loads (2x fewer MACs than `dot_u16x3`).
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_r0_blur_pairs_ifma(blur_lo: &[Fq4], col: &[u16]) -> [Fq4; 3] {
    let npairs = blur_lo.len().min(col.len()) / 2;
    if npairs > (1 << 16) {
        let mid = 2 * (npairs / 2);
        let a = sc1_r0_blur_pairs_ifma(&blur_lo[..mid], &col[..mid]);
        let b = sc1_r0_blur_pairs_ifma(&blur_lo[mid..2 * npairs], &col[mid..2 * npairs]);
        return [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])];
    }
    let bp = blur_lo.as_ptr() as *const __m256i;
    let cp = col.as_ptr();
    let z = _mm512_setzero_si512();
    let (mut a0a, mut a0b) = (z, z);
    let (mut a1a, mut a1b) = (z, z);
    let (mut asa, mut asb) = (z, z);
    let mut t = 0usize;
    while t + 2 <= npairs {
        let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t)));
        let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t + 1)));
        let c0 = *cp.add(2 * t) as i64;
        let c1 = *cp.add(2 * t + 1) as i64;
        let vs = _mm512_add_epi64(v0, v1);
        a0a = _mm512_madd52lo_epu64(a0a, v0, _mm512_set1_epi64(c0));
        a1a = _mm512_madd52lo_epu64(a1a, v1, _mm512_set1_epi64(c1));
        asa = _mm512_madd52lo_epu64(asa, vs, _mm512_set1_epi64(c0 + c1));

        let u0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t + 2)));
        let u1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t + 3)));
        let d0 = *cp.add(2 * t + 2) as i64;
        let d1 = *cp.add(2 * t + 3) as i64;
        let us = _mm512_add_epi64(u0, u1);
        a0b = _mm512_madd52lo_epu64(a0b, u0, _mm512_set1_epi64(d0));
        a1b = _mm512_madd52lo_epu64(a1b, u1, _mm512_set1_epi64(d1));
        asb = _mm512_madd52lo_epu64(asb, us, _mm512_set1_epi64(d0 + d1));
        t += 2;
    }
    if t < npairs {
        let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t)));
        let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t + 1)));
        let c0 = *cp.add(2 * t) as i64;
        let c1 = *cp.add(2 * t + 1) as i64;
        let vs = _mm512_add_epi64(v0, v1);
        a0a = _mm512_madd52lo_epu64(a0a, v0, _mm512_set1_epi64(c0));
        a1a = _mm512_madd52lo_epu64(a1a, v1, _mm512_set1_epi64(c1));
        asa = _mm512_madd52lo_epu64(asa, vs, _mm512_set1_epi64(c0 + c1));
    }
    [
        zmm_reduce_fq4(_mm512_add_epi64(a0a, a0b)),
        zmm_reduce_fq4(_mm512_add_epi64(a1a, a1b)),
        zmm_reduce_fq4(_mm512_add_epi64(asa, asb)),
    ]
}

/// Split canonical lanes into 52-bit low limbs and 12-bit high limbs.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn split52(x: __m512i, v_mask52: __m512i) -> (__m512i, __m512i) {
    (_mm512_and_si512(x, v_mask52), _mm512_srli_epi64::<52>(x))
}

/// 8-wide IFMA multiplication `p * q` of two vectors (4 modular reductions total).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn fq4x8_mul(
    p: Fq4x8,
    q: Fq4x8,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> Fq4x8 {
    let z = _mm512_setzero_si512();
    let mut pp = [(z, z); 4];
    let mut qq = [(z, z); 4];
    let mut qt = [(z, z); 4];
    for k in 0..4 {
        pp[k] = split52(p[k], v_mask52);
        qq[k] = split52(q[k], v_mask52);
        if k > 0 {
            qt[k] = split52(mul_eta_f8(q[k], v_eps, v_p), v_mask52);
        }
    }
    // r_k = sum_{i <= k} p_i q_{k-i} + sum_{i > k} p_i 3 q_{k+4-i}.
    let mut out = [z; 4];
    for (k, o) in out.iter_mut().enumerate() {
        let (mut a0, mut a1, mut a2) = (z, z, z);
        for (i, &(pl, ph)) in pp.iter().enumerate() {
            let (ql, qh) = if i <= k { qq[k - i] } else { qt[k + 4 - i] };
            ifma_mac_3limb(&mut a0, &mut a1, &mut a2, pl, ph, ql, qh);
        }
        *o = reduce3_f8(a0, a1, a2, v_mask52, v_k104, v_eps, v_p, v_one);
    }
    out
}

/// Eight GKR sum-check pairs at a time: accumulates `e * (p_L q_R + q_L (p_R + alpha q_R))` at
/// the line points `t = 0, 1, 2` of each pair `(v0, v1)` (`v(2) = 2 v1 - v0`), with delayed
/// reduction per point.
pub(crate) struct GkrSummand8 {
    acc: [IfmaFq4ProdAcc; 3],
    alpha: Fq4ConstIfma,
}

impl GkrSummand8 {
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn new(alpha: Fq4) -> Self {
        Self { acc: [IfmaFq4ProdAcc::new(), IfmaFq4ProdAcc::new(), IfmaFq4ProdAcc::new()], alpha: Fq4ConstIfma::new(alpha) }
    }

    /// Add eight lanes: weights `e`, and the pair values `v0[j]`, `v1[j]` of the components
    /// `j = [p_L, p_R, q_L, q_R]`. Lanes with weight zero contribute nothing. The point `t = 1`
    /// is skipped when `skip1`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) unsafe fn add8(&mut self, e: &[Fq4; 8], v0: &[[Fq4; 8]; 4], v1: &[[Fq4; 8]; 4], skip1: bool) {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let v_k104 = _mm512_set1_epi64(K104 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let v_one = _mm512_set1_epi64(1);
        let ev = load_fq4x8(e.as_ptr(), idx01, idx23);
        let z = _mm512_setzero_si512();
        let mut a = [[z; 4]; 4];
        let mut b = [[z; 4]; 4];
        let mut c = [[z; 4]; 4];
        for j in 0..4 {
            a[j] = load_fq4x8(v0[j].as_ptr(), idx01, idx23);
            b[j] = load_fq4x8(v1[j].as_ptr(), idx01, idx23);
            c[j] = fq4x8_sub(fq4x8_add(b[j], b[j], v_eps, v_p), a[j], v_eps);
        }
        for t in 0..3 {
            if t == 1 && skip1 {
                continue;
            }
            let v = match t {
                0 => &a,
                1 => &b,
                _ => &c,
            };
            let aq = fq4x8_mul_const(v[3], &self.alpha, v_mask52, v_k104, v_eps, v_p, v_one);
            let w = fq4x8_add(v[1], aq, v_eps, v_p);
            let x0 = fq4x8_mul(v[0], v[3], v_mask52, v_k104, v_eps, v_p, v_one);
            let x1 = fq4x8_mul(v[2], w, v_mask52, v_k104, v_eps, v_p, v_one);
            self.acc[t].mac8(ev, fq4x8_add(x0, x1, v_eps, v_p), v_mask52, v_eps);
        }
    }

    /// The three sums, resetting the accumulators.
    pub(crate) fn take(&mut self) -> [Fq4; 3] {
        core::array::from_fn(|t| core::mem::replace(&mut self.acc[t], IfmaFq4ProdAcc::new()).reduce())
    }
}

/// Simultaneous `u8` dot products `(sum qs[s] * bl[s], sum qs[s] * bh[s])` over `f.len()` rings
/// (`32` samples per ring, `f[ring][2*j] = bl < 128`, `f[ring][2*j+1] = bh < 128`).
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_limb_dots_ifma(qs: &[Fq4], f: &[[u8; 64]]) -> (Fq4, Fq4) {
    const CHUNK_RINGS: usize = 8192;
    let n_rings = f.len().min(qs.len() / 32);
    let mut tot_l = Fq4::ZERO;
    let mut tot_h = Fq4::ZERO;
    let mut r0 = 0usize;
    while r0 < n_rings {
        let r1 = (r0 + CHUNK_RINGS).min(n_rings);
        let z = _mm512_setzero_si512();
        let (mut al0, mut al1, mut ah0, mut ah1) = (z, z, z, z);
        for ring in r0..r1 {
            let qp = qs.as_ptr().add(ring * 32) as *const __m256i;
            let fp = f.get_unchecked(ring).as_ptr();
            let mut j = 0usize;
            while j < 32 {
                let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(qp.add(j)));
                let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(qp.add(j + 1)));
                let bl0 = *fp.add(2 * j) as i64;
                let bh0 = *fp.add(2 * j + 1) as i64;
                let bl1 = *fp.add(2 * j + 2) as i64;
                let bh1 = *fp.add(2 * j + 3) as i64;
                al0 = _mm512_madd52lo_epu64(al0, v0, _mm512_set1_epi64(bl0));
                ah0 = _mm512_madd52lo_epu64(ah0, v0, _mm512_set1_epi64(bh0));
                al1 = _mm512_madd52lo_epu64(al1, v1, _mm512_set1_epi64(bl1));
                ah1 = _mm512_madd52lo_epu64(ah1, v1, _mm512_set1_epi64(bh1));
                j += 2;
            }
        }
        tot_l = tot_l.add(zmm_reduce_fq4(_mm512_add_epi64(al0, al1)));
        tot_h = tot_h.add(zmm_reduce_fq4(_mm512_add_epi64(ah0, ah1)));
        r0 = r1;
    }
    (tot_l, tot_h)
}

/// 8-wide IFMA linear interpolation `dst[k] = src[2*k] + r * (src[2*k + 1] - src[2*k])`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_fold_pairs_ifma(src: &[Fq4], dst: &mut [Fq4], r: Fq4) {
    let n = dst.len().min(src.len() / 2);
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let rc = Fq4ConstIfma::new(r);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut k = 0usize;
    while k + 8 <= n {
        let x0 = load_fq4x8(sp.add(2 * k), idx01, idx23);
        let x1 = load_fq4x8(sp.add(2 * k + 8), idx01, idx23);
        let (ev, od) = deinterleave_fq4x8(x0, x1, idx_even, idx_odd);
        let d = fq4x8_sub(od, ev, v_eps);
        let f = fq4x8_add(
            ev,
            fq4x8_mul_const(d, &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(dp.add(k), f);
        k += 8;
    }
    while k < n {
        let a = *sp.add(2 * k);
        let b = *sp.add(2 * k + 1);
        *dp.add(k) = a.add(r.mul(b.sub(a)));
        k += 1;
    }
}

/// 8-wide IFMA constant scaling `dst[k] = c * src[k]`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_scale_slice_ifma(src: &[Fq4], dst: &mut [Fq4], c: Fq4) {
    let n = dst.len().min(src.len());
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let cc = Fq4ConstIfma::new(c);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut k = 0usize;
    while k + 8 <= n {
        let v = load_fq4x8(sp.add(k), idx01, idx23);
        let p = fq4x8_mul_const(v, &cc, v_mask52, v_k104, v_eps, v_p, v_one);
        store_fq4x8(dp.add(k), p);
        k += 8;
    }
    while k < n {
        *dp.add(k) = c.mul(*sp.add(k));
        k += 1;
    }
}

/// 8-wide IFMA degree-2 round polynomial `[sum q0*b0, sum q1*b1, sum (2*q1-q0)*(2*b1-b0)]`
/// over contiguous pairs `(q[2*u], q[2*u+1])` and `(b[2*u], b[2*u+1])`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_eval_pairs_ifma(q: &[Fq4], b: &[Fq4]) -> [Fq4; 3] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let npairs = q.len().min(b.len()) / 2;
    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc1 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();
    let mut tail0 = Fq4KaraProdAcc::default();
    let mut tail1 = Fq4KaraProdAcc::default();
    let mut tail2 = Fq4KaraProdAcc::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);

    let qp = q.as_ptr();
    let bp = b.as_ptr();
    let mut u = 0usize;
    while u + 8 <= npairs {
        let qa = load_fq4x8(qp.add(2 * u), idx01, idx23);
        let qb = load_fq4x8(qp.add(2 * u + 8), idx01, idx23);
        let (q0, q1) = deinterleave_fq4x8(qa, qb, idx_even, idx_odd);

        let ba = load_fq4x8(bp.add(2 * u), idx01, idx23);
        let bb = load_fq4x8(bp.add(2 * u + 8), idx01, idx23);
        let (b0, b1) = deinterleave_fq4x8(ba, bb, idx_even, idx_odd);

        let q2 = fq4x8_sub(fq4x8_add(q1, q1, v_eps, v_p), q0, v_eps);
        let b2 = fq4x8_sub(fq4x8_add(b1, b1, v_eps, v_p), b0, v_eps);
        acc0.mac8(q0, b0, v_mask52, v_eps);
        acc1.mac8(q1, b1, v_mask52, v_eps);
        acc2.mac8(q2, b2, v_mask52, v_eps);
        u += 8;
    }
    while u < npairs {
        let q0 = *qp.add(2 * u);
        let q1 = *qp.add(2 * u + 1);
        let b0 = *bp.add(2 * u);
        let b1 = *bp.add(2 * u + 1);
        tail0.mac(q0, b0);
        tail1.mac(q1, b1);
        tail2.mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
        u += 1;
    }
    [
        acc0.reduce().add(tail0.reduce()),
        acc1.reduce().add(tail1.reduce()),
        acc2.reduce().add(tail2.reduce()),
    ]
}

/// 8-wide IFMA `[g(0), g(2)]` pair evaluation (skips `g(1)` via the known-sum identity, saving
/// 33% of `Fq4` product MACs).
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_eval_pairs_02_ifma(q: &[Fq4], b: &[Fq4]) -> [Fq4; 2] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let npairs = q.len().min(b.len()) / 2;
    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();
    let mut tail0 = Fq4KaraProdAcc::default();
    let mut tail2 = Fq4KaraProdAcc::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);

    let qp = q.as_ptr();
    let bp = b.as_ptr();
    let mut u = 0usize;
    while u + 8 <= npairs {
        let qa = load_fq4x8(qp.add(2 * u), idx01, idx23);
        let qb = load_fq4x8(qp.add(2 * u + 8), idx01, idx23);
        let (q0, q1) = deinterleave_fq4x8(qa, qb, idx_even, idx_odd);

        let ba = load_fq4x8(bp.add(2 * u), idx01, idx23);
        let bb = load_fq4x8(bp.add(2 * u + 8), idx01, idx23);
        let (b0, b1) = deinterleave_fq4x8(ba, bb, idx_even, idx_odd);

        let q2 = fq4x8_sub(fq4x8_add(q1, q1, v_eps, v_p), q0, v_eps);
        let b2 = fq4x8_sub(fq4x8_add(b1, b1, v_eps, v_p), b0, v_eps);
        acc0.mac8(q0, b0, v_mask52, v_eps);
        acc2.mac8(q2, b2, v_mask52, v_eps);
        u += 8;
    }
    while u < npairs {
        let q0 = *qp.add(2 * u);
        let q1 = *qp.add(2 * u + 1);
        let b0 = *bp.add(2 * u);
        let b1 = *bp.add(2 * u + 1);
        tail0.mac(q0, b0);
        tail2.mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
        u += 1;
    }
    [acc0.reduce().add(tail0.reduce()), acc2.reduce().add(tail2.reduce())]
}

/// Fused 8-wide IFMA dense bind-and-evaluate for `SC1` computing only `[g(0), g(2)]` (skips
/// `g(1)` via the known-sum identity, saving 33% of evaluation product MACs).
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_fold_eval_dense_02_ifma(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 2] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let pairs = active_len.div_ceil(2);
    let dst_len = q_dst.len().min(b_dst.len());
    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();
    let mut tail0 = Fq4KaraProdAcc::default();
    let mut tail2 = Fq4KaraProdAcc::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let rc = Fq4ConstIfma::new(r);

    let qsp = q_src.as_ptr();
    let bsp = b_src.as_ptr();
    let qdp = q_dst.as_mut_ptr();
    let bdp = b_dst.as_mut_ptr();

    let mut j = j_lo;
    while j + 8 <= j_hi && 4 * j + 32 <= active_len && 2 * (j - j_lo) + 16 <= dst_len {
        let off = 2 * (j - j_lo);
        let s0 = 4 * j;

        let qx0 = load_fq4x8(qsp.add(s0), idx01, idx23);
        let qx1 = load_fq4x8(qsp.add(s0 + 8), idx01, idx23);
        let (qev0, qod0) = deinterleave_fq4x8(qx0, qx1, idx_even, idx_odd);
        let qf0 = fq4x8_add(
            qev0,
            fq4x8_mul_const(fq4x8_sub(qod0, qev0, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        let qx2 = load_fq4x8(qsp.add(s0 + 16), idx01, idx23);
        let qx3 = load_fq4x8(qsp.add(s0 + 24), idx01, idx23);
        let (qev1, qod1) = deinterleave_fq4x8(qx2, qx3, idx_even, idx_odd);
        let qf1 = fq4x8_add(
            qev1,
            fq4x8_mul_const(fq4x8_sub(qod1, qev1, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(qdp.add(off), qf0);
        store_fq4x8(qdp.add(off + 8), qf1);

        let bx0 = load_fq4x8(bsp.add(s0), idx01, idx23);
        let bx1 = load_fq4x8(bsp.add(s0 + 8), idx01, idx23);
        let (bev0, bod0) = deinterleave_fq4x8(bx0, bx1, idx_even, idx_odd);
        let bf0 = fq4x8_add(
            bev0,
            fq4x8_mul_const(fq4x8_sub(bod0, bev0, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        let bx2 = load_fq4x8(bsp.add(s0 + 16), idx01, idx23);
        let bx3 = load_fq4x8(bsp.add(s0 + 24), idx01, idx23);
        let (bev1, bod1) = deinterleave_fq4x8(bx2, bx3, idx_even, idx_odd);
        let bf1 = fq4x8_add(
            bev1,
            fq4x8_mul_const(fq4x8_sub(bod1, bev1, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(bdp.add(off), bf0);
        store_fq4x8(bdp.add(off + 8), bf1);

        let (q0, q1) = deinterleave_fq4x8(qf0, qf1, idx_even, idx_odd);
        let (b0, b1) = deinterleave_fq4x8(bf0, bf1, idx_even, idx_odd);
        let q2 = fq4x8_sub(fq4x8_add(q1, q1, v_eps, v_p), q0, v_eps);
        let b2 = fq4x8_sub(fq4x8_add(b1, b1, v_eps, v_p), b0, v_eps);
        acc0.mac8(q0, b0, v_mask52, v_eps);
        acc2.mac8(q2, b2, v_mask52, v_eps);
        j += 8;
    }

    let fold_one = |src: &[Fq4], idx: usize| -> Fq4 {
        let s = 2 * idx;
        if s >= active_len {
            Fq4::ZERO
        } else {
            let a = src[s];
            let b = if s + 1 < active_len { src[s + 1] } else { Fq4::ZERO };
            a.add(r.mul(b.sub(a)))
        }
    };
    while j < j_hi {
        let off = 2 * (j - j_lo);
        let p0 = 2 * j;
        let q0 = fold_one(q_src, p0);
        let b0 = fold_one(b_src, p0);
        if off < dst_len {
            *qdp.add(off) = q0;
            *bdp.add(off) = b0;
        }
        let (q1, b1) = if p0 + 1 < pairs {
            (fold_one(q_src, p0 + 1), fold_one(b_src, p0 + 1))
        } else {
            (Fq4::ZERO, Fq4::ZERO)
        };
        if off + 1 < dst_len {
            *qdp.add(off + 1) = q1;
            *bdp.add(off + 1) = b1;
        }
        tail0.mac(q0, b0);
        tail2.mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
        j += 1;
    }
    [acc0.reduce().add(tail0.reduce()), acc2.reduce().add(tail2.reduce())]
}

/// 8-wide IFMA cubic dense sum-check evaluation for segmented norm at `t in {0, 2, 3}`:
/// `sum_{i in lo..hi} y(t) * (a(t) * y(t) + b(t))`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn segnorm_dense_eval_023_ifma(
    y_tab: &[Fq4],
    a_tab: &[Fq4],
    b_tab: &[Fq4],
    lo: usize,
    hi: usize,
) -> [Fq4; 3] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();
    let mut acc3 = IfmaFq4ProdAcc::new();
    let mut tail = [Fq4KaraProdAcc::default(); 3];

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let yp = y_tab.as_ptr();
    let ap = a_tab.as_ptr();
    let bp = b_tab.as_ptr();
    let mut i = lo;
    while i + 8 <= hi {
        let ya = load_fq4x8(yp.add(2 * i), idx01, idx23);
        let yb = load_fq4x8(yp.add(2 * i + 8), idx01, idx23);
        let (y0, y1) = deinterleave_fq4x8(ya, yb, idx_even, idx_odd);

        let aa = load_fq4x8(ap.add(2 * i), idx01, idx23);
        let ab = load_fq4x8(ap.add(2 * i + 8), idx01, idx23);
        let (a0, a1) = deinterleave_fq4x8(aa, ab, idx_even, idx_odd);

        let ba = load_fq4x8(bp.add(2 * i), idx01, idx23);
        let bb = load_fq4x8(bp.add(2 * i + 8), idx01, idx23);
        let (b0, b1) = deinterleave_fq4x8(ba, bb, idx_even, idx_odd);

        let r0 = fq4x8_add(
            fq4x8_mul(a0, y0, v_mask52, v_k104, v_eps, v_p, v_one),
            b0,
            v_eps,
            v_p,
        );
        acc0.mac8(y0, r0, v_mask52, v_eps);

        let dy = fq4x8_sub(y1, y0, v_eps);
        let da = fq4x8_sub(a1, a0, v_eps);
        let db = fq4x8_sub(b1, b0, v_eps);

        let y2 = fq4x8_add(y1, dy, v_eps, v_p);
        let a2 = fq4x8_add(a1, da, v_eps, v_p);
        let b2 = fq4x8_add(b1, db, v_eps, v_p);
        let r2 = fq4x8_add(
            fq4x8_mul(a2, y2, v_mask52, v_k104, v_eps, v_p, v_one),
            b2,
            v_eps,
            v_p,
        );
        acc2.mac8(y2, r2, v_mask52, v_eps);

        let y3 = fq4x8_add(y2, dy, v_eps, v_p);
        let a3 = fq4x8_add(a2, da, v_eps, v_p);
        let b3 = fq4x8_add(b2, db, v_eps, v_p);
        let r3 = fq4x8_add(
            fq4x8_mul(a3, y3, v_mask52, v_k104, v_eps, v_p, v_one),
            b3,
            v_eps,
            v_p,
        );
        acc3.mac8(y3, r3, v_mask52, v_eps);

        i += 8;
    }
    while i < hi {
        let (y0, y1) = (*yp.add(2 * i), *yp.add(2 * i + 1));
        let (a0, a1) = (*ap.add(2 * i), *ap.add(2 * i + 1));
        let (b0, b1) = (*bp.add(2 * i), *bp.add(2 * i + 1));
        let (dy, da, db) = (y1.sub(y0), a1.sub(a0), b1.sub(b0));
        if !y0.is_zero() {
            tail[0].mac(y0, a0.mul(y0).add(b0));
        }
        let (y2, a2, b2) = (y1.add(dy), a1.add(da), b1.add(db));
        if !y2.is_zero() {
            tail[1].mac(y2, a2.mul(y2).add(b2));
        }
        let (y3, a3, b3) = (y2.add(dy), a2.add(da), b2.add(db));
        if !y3.is_zero() {
            tail[2].mac(y3, a3.mul(y3).add(b3));
        }
        i += 1;
    }
    [
        acc0.reduce().add(tail[0].reduce()),
        acc2.reduce().add(tail[1].reduce()),
        acc3.reduce().add(tail[2].reduce()),
    ]
}

/// Fused 8-wide IFMA fold-and-evaluate for segmented norm dense rounds at `t in {0, 2, 3}`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn segnorm_dense_fold_eval_023_ifma(
    oy: &[Fq4],
    oa: &[Fq4],
    ob: &[Fq4],
    r: Fq4,
    dy_out: &mut [Fq4],
    da_out: &mut [Fq4],
    db_out: &mut [Fq4],
    pair_lo: usize,
) -> [Fq4; 3] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let npairs = dy_out.len() / 2;
    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();
    let mut acc3 = IfmaFq4ProdAcc::new();
    let mut tail = [Fq4KaraProdAcc::default(); 3];

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let rc = Fq4ConstIfma::new(r);

    let ysp = oy.as_ptr();
    let asp = oa.as_ptr();
    let bsp = ob.as_ptr();
    let ydp = dy_out.as_mut_ptr();
    let adp = da_out.as_mut_ptr();
    let bdp = db_out.as_mut_ptr();

    let mut k = 0usize;
    while k + 8 <= npairs {
        let s0 = 4 * (pair_lo + k);
        let off = 2 * k;

        let yx0 = load_fq4x8(ysp.add(s0), idx01, idx23);
        let yx1 = load_fq4x8(ysp.add(s0 + 8), idx01, idx23);
        let (yev0, yod0) = deinterleave_fq4x8(yx0, yx1, idx_even, idx_odd);
        let yf0 = fq4x8_add(
            yev0,
            fq4x8_mul_const(fq4x8_sub(yod0, yev0, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        let yx2 = load_fq4x8(ysp.add(s0 + 16), idx01, idx23);
        let yx3 = load_fq4x8(ysp.add(s0 + 24), idx01, idx23);
        let (yev1, yod1) = deinterleave_fq4x8(yx2, yx3, idx_even, idx_odd);
        let yf1 = fq4x8_add(
            yev1,
            fq4x8_mul_const(fq4x8_sub(yod1, yev1, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(ydp.add(off), yf0);
        store_fq4x8(ydp.add(off + 8), yf1);

        let ax0 = load_fq4x8(asp.add(s0), idx01, idx23);
        let ax1 = load_fq4x8(asp.add(s0 + 8), idx01, idx23);
        let (aev0, aod0) = deinterleave_fq4x8(ax0, ax1, idx_even, idx_odd);
        let af0 = fq4x8_add(
            aev0,
            fq4x8_mul_const(fq4x8_sub(aod0, aev0, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        let ax2 = load_fq4x8(asp.add(s0 + 16), idx01, idx23);
        let ax3 = load_fq4x8(asp.add(s0 + 24), idx01, idx23);
        let (aev1, aod1) = deinterleave_fq4x8(ax2, ax3, idx_even, idx_odd);
        let af1 = fq4x8_add(
            aev1,
            fq4x8_mul_const(fq4x8_sub(aod1, aev1, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(adp.add(off), af0);
        store_fq4x8(adp.add(off + 8), af1);

        let bx0 = load_fq4x8(bsp.add(s0), idx01, idx23);
        let bx1 = load_fq4x8(bsp.add(s0 + 8), idx01, idx23);
        let (bev0, bod0) = deinterleave_fq4x8(bx0, bx1, idx_even, idx_odd);
        let bf0 = fq4x8_add(
            bev0,
            fq4x8_mul_const(fq4x8_sub(bod0, bev0, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        let bx2 = load_fq4x8(bsp.add(s0 + 16), idx01, idx23);
        let bx3 = load_fq4x8(bsp.add(s0 + 24), idx01, idx23);
        let (bev1, bod1) = deinterleave_fq4x8(bx2, bx3, idx_even, idx_odd);
        let bf1 = fq4x8_add(
            bev1,
            fq4x8_mul_const(fq4x8_sub(bod1, bev1, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(bdp.add(off), bf0);
        store_fq4x8(bdp.add(off + 8), bf1);

        let (y0, y1) = deinterleave_fq4x8(yf0, yf1, idx_even, idx_odd);
        let (a0, a1) = deinterleave_fq4x8(af0, af1, idx_even, idx_odd);
        let (b0, b1) = deinterleave_fq4x8(bf0, bf1, idx_even, idx_odd);

        let r0 = fq4x8_add(
            fq4x8_mul(a0, y0, v_mask52, v_k104, v_eps, v_p, v_one),
            b0,
            v_eps,
            v_p,
        );
        acc0.mac8(y0, r0, v_mask52, v_eps);

        let dy = fq4x8_sub(y1, y0, v_eps);
        let da = fq4x8_sub(a1, a0, v_eps);
        let db = fq4x8_sub(b1, b0, v_eps);

        let y2 = fq4x8_add(y1, dy, v_eps, v_p);
        let a2 = fq4x8_add(a1, da, v_eps, v_p);
        let b2 = fq4x8_add(b1, db, v_eps, v_p);
        let r2 = fq4x8_add(
            fq4x8_mul(a2, y2, v_mask52, v_k104, v_eps, v_p, v_one),
            b2,
            v_eps,
            v_p,
        );
        acc2.mac8(y2, r2, v_mask52, v_eps);

        let y3 = fq4x8_add(y2, dy, v_eps, v_p);
        let a3 = fq4x8_add(a2, da, v_eps, v_p);
        let b3 = fq4x8_add(b2, db, v_eps, v_p);
        let r3 = fq4x8_add(
            fq4x8_mul(a3, y3, v_mask52, v_k104, v_eps, v_p, v_one),
            b3,
            v_eps,
            v_p,
        );
        acc3.mac8(y3, r3, v_mask52, v_eps);

        k += 8;
    }
    let fold2 = |v: &[Fq4], j: usize| {
        let (x0, x1) = (v[2 * j], v[2 * j + 1]);
        if x0 == x1 { x0 } else { x0.add(r.mul(x1.sub(x0))) }
    };
    while k < npairs {
        let i = pair_lo + k;
        let y0 = fold2(oy, 2 * i);
        let y1 = fold2(oy, 2 * i + 1);
        let a0 = fold2(oa, 2 * i);
        let a1 = fold2(oa, 2 * i + 1);
        let b0 = fold2(ob, 2 * i);
        let b1 = fold2(ob, 2 * i + 1);
        *ydp.add(2 * k) = y0;
        *ydp.add(2 * k + 1) = y1;
        *adp.add(2 * k) = a0;
        *adp.add(2 * k + 1) = a1;
        *bdp.add(2 * k) = b0;
        *bdp.add(2 * k + 1) = b1;
        let (dy, da, db) = (y1.sub(y0), a1.sub(a0), b1.sub(b0));
        if !y0.is_zero() {
            tail[0].mac(y0, a0.mul(y0).add(b0));
        }
        let (y2, a2, b2) = (y1.add(dy), a1.add(da), b1.add(db));
        if !y2.is_zero() {
            tail[1].mac(y2, a2.mul(y2).add(b2));
        }
        let (y3, a3, b3) = (y2.add(dy), a2.add(da), b2.add(db));
        if !y3.is_zero() {
            tail[2].mac(y3, a3.mul(y3).add(b3));
        }
        k += 1;
    }
    [
        acc0.reduce().add(tail[0].reduce()),
        acc2.reduce().add(tail[1].reduce()),
        acc3.reduce().add(tail[2].reduce()),
    ]
}

/// Fused 8-wide IFMA dense bind-and-evaluate for `SC1`: for `j in j_lo..j_hi`, folds `q_src` and
/// `b_src` (`[4*j .. 4*j + 4]`, zero beyond `active_len`) by `r` into `q_dst` and `b_dst`
/// (`[2*(j - j_lo) .. + 2]`, zero beyond `pairs = active_len.div_ceil(2)`) and accumulates the
/// next round's `[g(0), g(1), g(2)]`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_fold_eval_dense_ifma(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 3] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let pairs = active_len.div_ceil(2);
    let dst_len = q_dst.len().min(b_dst.len());
    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc1 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();
    let mut tail0 = Fq4KaraProdAcc::default();
    let mut tail1 = Fq4KaraProdAcc::default();
    let mut tail2 = Fq4KaraProdAcc::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let rc = Fq4ConstIfma::new(r);

    let qsp = q_src.as_ptr();
    let bsp = b_src.as_ptr();
    let qdp = q_dst.as_mut_ptr();
    let bdp = b_dst.as_mut_ptr();

    let mut j = j_lo;
    while j + 8 <= j_hi && 4 * j + 32 <= active_len && 2 * (j - j_lo) + 16 <= dst_len {
        let off = 2 * (j - j_lo);
        let s0 = 4 * j;

        let qx0 = load_fq4x8(qsp.add(s0), idx01, idx23);
        let qx1 = load_fq4x8(qsp.add(s0 + 8), idx01, idx23);
        let (qev0, qod0) = deinterleave_fq4x8(qx0, qx1, idx_even, idx_odd);
        let qf0 = fq4x8_add(
            qev0,
            fq4x8_mul_const(fq4x8_sub(qod0, qev0, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        let qx2 = load_fq4x8(qsp.add(s0 + 16), idx01, idx23);
        let qx3 = load_fq4x8(qsp.add(s0 + 24), idx01, idx23);
        let (qev1, qod1) = deinterleave_fq4x8(qx2, qx3, idx_even, idx_odd);
        let qf1 = fq4x8_add(
            qev1,
            fq4x8_mul_const(fq4x8_sub(qod1, qev1, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(qdp.add(off), qf0);
        store_fq4x8(qdp.add(off + 8), qf1);

        let bx0 = load_fq4x8(bsp.add(s0), idx01, idx23);
        let bx1 = load_fq4x8(bsp.add(s0 + 8), idx01, idx23);
        let (bev0, bod0) = deinterleave_fq4x8(bx0, bx1, idx_even, idx_odd);
        let bf0 = fq4x8_add(
            bev0,
            fq4x8_mul_const(fq4x8_sub(bod0, bev0, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        let bx2 = load_fq4x8(bsp.add(s0 + 16), idx01, idx23);
        let bx3 = load_fq4x8(bsp.add(s0 + 24), idx01, idx23);
        let (bev1, bod1) = deinterleave_fq4x8(bx2, bx3, idx_even, idx_odd);
        let bf1 = fq4x8_add(
            bev1,
            fq4x8_mul_const(fq4x8_sub(bod1, bev1, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(bdp.add(off), bf0);
        store_fq4x8(bdp.add(off + 8), bf1);

        let (q0, q1) = deinterleave_fq4x8(qf0, qf1, idx_even, idx_odd);
        let (b0, b1) = deinterleave_fq4x8(bf0, bf1, idx_even, idx_odd);
        let q2 = fq4x8_sub(fq4x8_add(q1, q1, v_eps, v_p), q0, v_eps);
        let b2 = fq4x8_sub(fq4x8_add(b1, b1, v_eps, v_p), b0, v_eps);
        acc0.mac8(q0, b0, v_mask52, v_eps);
        acc1.mac8(q1, b1, v_mask52, v_eps);
        acc2.mac8(q2, b2, v_mask52, v_eps);
        j += 8;
    }

    let fold_one = |src: &[Fq4], idx: usize| -> Fq4 {
        let s = 2 * idx;
        if s >= active_len {
            Fq4::ZERO
        } else {
            let a = src[s];
            let b = if s + 1 < active_len { src[s + 1] } else { Fq4::ZERO };
            a.add(r.mul(b.sub(a)))
        }
    };
    while j < j_hi {
        let off = 2 * (j - j_lo);
        let p0 = 2 * j;
        let q0 = fold_one(q_src, p0);
        let b0 = fold_one(b_src, p0);
        if off < dst_len {
            *qdp.add(off) = q0;
            *bdp.add(off) = b0;
        }
        let (q1, b1) = if p0 + 1 < pairs {
            (fold_one(q_src, p0 + 1), fold_one(b_src, p0 + 1))
        } else {
            (Fq4::ZERO, Fq4::ZERO)
        };
        if off + 1 < dst_len {
            *qdp.add(off + 1) = q1;
            *bdp.add(off + 1) = b1;
        }
        tail0.mac(q0, b0);
        tail1.mac(q1, b1);
        tail2.mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
        j += 1;
    }
    [
        acc0.reduce().add(tail0.reduce()),
        acc1.reduce().add(tail1.reduce()),
        acc2.reduce().add(tail2.reduce()),
    ]
}

/// 8-wide IFMA linear interpolation `dst[k] = x0[k] + r * (x1[k] - x0[k])` across two slices.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn fold_two_slices_ifma(x0: &[Fq4], x1: &[Fq4], dst: &mut [Fq4], r: Fq4) {
    let n = dst.len().min(x0.len()).min(x1.len());
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let rc = Fq4ConstIfma::new(r);
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut k = 0usize;
    while k + 8 <= n {
        let a = load_fq4x8(p0.add(k), idx01, idx23);
        let b = load_fq4x8(p1.add(k), idx01, idx23);
        let d = fq4x8_sub(b, a, v_eps);
        let f = fq4x8_add(
            a,
            fq4x8_mul_const(d, &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(dp.add(k), f);
        k += 8;
    }
    while k < n {
        let a = *p0.add(k);
        let b = *p1.add(k);
        *dp.add(k) = if a.is_zero() && b.is_zero() { Fq4::ZERO } else { a.add(r.mul(b.sub(a))) };
        k += 1;
    }
}

/// 8-wide IFMA block-weighted `bool_pair` accumulator over `l_planes` planes:
/// returns `(sum beta^l b0^2, sum beta^l b0 b1, sum beta^l b1^2, sum beta^l b0, sum beta^l b1)`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn blockw_bool_pair_ifma(
    b0: &[Fq4],
    b1: &[Fq4],
    beta_pows: &[Fq4],
) -> (Fq4, Fq4, Fq4, Fq4, Fq4) {
    use crate::fext::Fq4KaraProdAcc;
    let n = beta_pows.len().min(b0.len()).min(b1.len());
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let z = _mm512_setzero_si512();

    let mut acc_q0 = IfmaFq4ProdAcc::new();
    let mut acc_q1 = IfmaFq4ProdAcc::new();
    let mut acc_q2 = IfmaFq4ProdAcc::new();
    let mut vs0 = [z; 4];
    let mut vs1 = [z; 4];

    let p0 = b0.as_ptr();
    let p1 = b1.as_ptr();
    let bp = beta_pows.as_ptr();
    let mut l = 0usize;
    while l + 8 <= n {
        let v0 = load_fq4x8(p0.add(l), idx01, idx23);
        let v1 = load_fq4x8(p1.add(l), idx01, idx23);
        let w = load_fq4x8(bp.add(l), idx01, idx23);
        let c0 = fq4x8_mul(w, v0, v_mask52, v_k104, v_eps, v_p, v_one);
        let c1 = fq4x8_mul(w, v1, v_mask52, v_k104, v_eps, v_p, v_one);
        vs0 = fq4x8_add(vs0, c0, v_eps, v_p);
        vs1 = fq4x8_add(vs1, c1, v_eps, v_p);
        acc_q0.mac8(c0, v0, v_mask52, v_eps);
        acc_q1.mac8(c0, v1, v_mask52, v_eps);
        acc_q2.mac8(c1, v1, v_mask52, v_eps);
        l += 8;
    }

    let mut s0_arr = [Fq4::ZERO; 8];
    let mut s1_arr = [Fq4::ZERO; 8];
    store_fq4x8(s0_arr.as_mut_ptr(), vs0);
    store_fq4x8(s1_arr.as_mut_ptr(), vs1);
    let mut s0 = s0_arr.into_iter().fold(Fq4::ZERO, |a, x| a.add(x));
    let mut s1 = s1_arr.into_iter().fold(Fq4::ZERO, |a, x| a.add(x));
    let mut tq0 = Fq4KaraProdAcc::default();
    let mut tq1 = Fq4KaraProdAcc::default();
    let mut tq2 = Fq4KaraProdAcc::default();
    while l < n {
        let (v0, v1, w) = (*p0.add(l), *p1.add(l), *bp.add(l));
        if !v0.is_zero() {
            let c0 = w.mul(v0);
            tq0.mac(c0, v0);
            s0 = s0.add(c0);
            if !v1.is_zero() {
                tq1.mac(c0, v1);
            }
        }
        if !v1.is_zero() {
            let c1 = w.mul(v1);
            tq2.mac(c1, v1);
            s1 = s1.add(c1);
        }
        l += 1;
    }
    (
        acc_q0.reduce().add(tq0.reduce()),
        acc_q1.reduce().add(tq1.reduce()),
        acc_q2.reduce().add(tq2.reduce()),
        s0,
        s1,
    )
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn lane_const_mac_split(
    acc: &mut LaneProd8,
    pp: &[(__m512i, __m512i); 4],
    c: &Fq4ConstIfma,
) {
    let [(p0l, p0h), (p1l, p1h), (p2l, p2h), (p3l, p3h)] = *pp;
    let [mut a0, mut a1, mut a2] = acc[0];
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p0l, p0h, c.ql[0], c.qh[0]);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p1l, p1h, c.q3l[3], c.q3h[3]);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p2l, p2h, c.q3l[2], c.q3h[2]);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p3l, p3h, c.q3l[1], c.q3h[1]);
    acc[0] = [a0, a1, a2];

    let [mut b0, mut b1, mut b2] = acc[1];
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p0l, p0h, c.ql[1], c.qh[1]);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p1l, p1h, c.ql[0], c.qh[0]);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p2l, p2h, c.q3l[3], c.q3h[3]);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p3l, p3h, c.q3l[2], c.q3h[2]);
    acc[1] = [b0, b1, b2];

    let [mut d0, mut d1, mut d2] = acc[2];
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p0l, p0h, c.ql[2], c.qh[2]);
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p1l, p1h, c.ql[1], c.qh[1]);
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p2l, p2h, c.ql[0], c.qh[0]);
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p3l, p3h, c.q3l[3], c.q3h[3]);
    acc[2] = [d0, d1, d2];

    let [mut e0, mut e1, mut e2] = acc[3];
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p0l, p0h, c.ql[3], c.qh[3]);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p1l, p1h, c.ql[2], c.qh[2]);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p2l, p2h, c.ql[1], c.qh[1]);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p3l, p3h, c.ql[0], c.qh[0]);
    acc[3] = [e0, e1, e2];
}

/// 8-wide linear extrapolation at `x in {0, 2, 3}` (`x = 1` omitted because it is derived from the running sum).
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn line023_x8(a: Fq4x8, b: Fq4x8, v_eps: __m512i, v_p: __m512i) -> [Fq4x8; 3] {
    let d = fq4x8_sub(b, a, v_eps);
    let p2 = fq4x8_add(b, d, v_eps, v_p);
    let p3 = fq4x8_add(p2, d, v_eps, v_p);
    [a, p2, p3]
}

/// True iff all eight `F_{q^4}` lanes of `v` are identically zero.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fq4x8_is_zero(v: Fq4x8) -> bool {
    let o = _mm512_or_si512(_mm512_or_si512(v[0], v[1]), _mm512_or_si512(v[2], v[3]));
    _mm512_test_epi64_mask(o, o) == 0
}

/// 8-pair (`16`-block) single-group Round-6 kernel for block-weighted `SC2`:
/// decodes words from the shared `64 KiB` `dtab`, scales by broadcast `Fq4ConstIfma` plane
/// weights `(beta_pows[l], u0[l], u1[l])` without per-plane LUTs, and accumulates only
/// `(s0, sd)` for booleanity (`s1` derived by caller when `tau_w[6] != 0`) and `x in {0, 2, 3}`
/// for the linear part (`x = 1` derived from the running linear sum).
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn blockw_r6_chunk_ifma(
    packed_planes: &[&[u64]],
    nb: usize,
    pair_lo: usize,
    pair_hi: usize,
    dtab: &[[Fq4; 256]; 8],
    beta_pows: &[Fq4],
    u0: &[Fq4],
    u1: &[Fq4],
    et: &[Fq4],
    er: &[Fq4],
    out: &mut [[Fq4; 2]],
) -> ([Fq4; 2], [Fq4; 3]) {
    debug_assert!(packed_planes.len() <= 33);
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let z = _mm512_setzero_si512();

    let bp_c: Vec<Fq4ConstIfma> = beta_pows.iter().map(|&x| Fq4ConstIfma::new(x)).collect();
    let u0_c: Vec<Fq4ConstIfma> = u0.iter().map(|&x| Fq4ConstIfma::new(x)).collect();
    let u1_c: Vec<Fq4ConstIfma> = u1.iter().map(|&x| Fq4ConstIfma::new(x)).collect();

    let mut at: [IfmaFq4ProdAcc; 2] = core::array::from_fn(|_| IfmaFq4ProdAcc::new());
    let mut al: [IfmaFq4ProdAcc; 3] = core::array::from_fn(|_| IfmaFq4ProdAcc::new());

    let mut dec_buf = [Fq4::ZERO; 16];
    let mut et_buf = [Fq4::ZERO; 16];
    let mut er_buf = [Fq4::ZERO; 16];
    let mut n00_arr = [Fq4::ZERO; 8];
    let mut n10_arr = [Fq4::ZERO; 8];
    let mut n01_arr = [Fq4::ZERO; 8];
    let mut n11_arr = [Fq4::ZERO; 8];

    let mut p0 = pair_lo;
    while p0 < pair_hi {
        let valid = (pair_hi - p0).min(8);
        let mut q0 = [[z; 3]; 4];
        let mut qd = [[z; 3]; 4];
        let mut sz0 = [z; 4];
        let mut nz00 = [[z; 3]; 4];
        let mut nz10 = [[z; 3]; 4];
        let mut nz01 = [[z; 3]; 4];
        let mut nz11 = [[z; 3]; 4];

        for (l, pl) in packed_planes.iter().enumerate() {
            let bpc = &bp_c[l];
            let u0c = &u0_c[l];
            let u1c = &u1_c[l];
            let mut any_ev = 0u64;
            let mut any_od = 0u64;
            let mut w_raw = [0u64; 16];
            for k in 0..valid {
                let a = 2 * (p0 + k);
                let b = a + 1;
                let wa = *pl.get_unchecked(a);
                let wb = if b < nb { *pl.get_unchecked(b) } else { 0 };
                w_raw[2 * k] = wa;
                w_raw[2 * k + 1] = wb;
                any_ev |= wa;
                any_od |= wb;
            }
            if (any_ev | any_od) == 0 {
                continue;
            }
            for k in 0..16 {
                dec_buf[k] = if k < 2 * valid {
                    decode_word_avx512(w_raw[k], dtab)
                } else {
                    Fq4::ZERO
                };
            }
            let f0 = load_fq4x8(dec_buf.as_ptr(), idx01, idx23);
            let f1 = load_fq4x8(dec_buf.as_ptr().add(8), idx01, idx23);
            let (v0, v1) = deinterleave_fq4x8(f0, f1, idx_even, idx_odd);

            if any_ev != 0 {
                let pp0: [(__m512i, __m512i); 4] =
                    core::array::from_fn(|k| split52(v0[k], v_mask52));
                let c0 = fq4x8_mul_const(v0, bpc, v_mask52, v_k104, v_eps, v_p, v_one);
                sz0 = fq4x8_add(sz0, c0, v_eps, v_p);
                lane_const_mac_split(&mut nz00, &pp0, u0c);
                lane_const_mac_split(&mut nz01, &pp0, u1c);
                lane_prod_mac(&mut q0, c0, v0, v_mask52, v_eps, v_p);
                if any_od == 0 {
                    lane_prod_mac(&mut qd, c0, v0, v_mask52, v_eps, v_p);
                }
            }
            if any_od != 0 {
                let pp1: [(__m512i, __m512i); 4] =
                    core::array::from_fn(|k| split52(v1[k], v_mask52));
                lane_const_mac_split(&mut nz10, &pp1, u0c);
                lane_const_mac_split(&mut nz11, &pp1, u1c);
                let dv = if any_ev != 0 { fq4x8_sub(v1, v0, v_eps) } else { v1 };
                let cd = fq4x8_mul_const(dv, bpc, v_mask52, v_k104, v_eps, v_p, v_one);
                lane_prod_mac(&mut qd, cd, dv, v_mask52, v_eps, v_p);
            }
        }

        let q0_v = lane_prod_reduce(&q0, v_mask52, v_k104, v_eps, v_p, v_one);
        let g0 = fq4x8_sub(q0_v, sz0, v_eps);
        let gd = lane_prod_reduce(&qd, v_mask52, v_k104, v_eps, v_p, v_one);

        let n00 = lane_prod_reduce(&nz00, v_mask52, v_k104, v_eps, v_p, v_one);
        let n10 = lane_prod_reduce(&nz10, v_mask52, v_k104, v_eps, v_p, v_one);
        let n01 = lane_prod_reduce(&nz01, v_mask52, v_k104, v_eps, v_p, v_one);
        let n11 = lane_prod_reduce(&nz11, v_mask52, v_k104, v_eps, v_p, v_one);

        store_fq4x8(n00_arr.as_mut_ptr(), n00);
        store_fq4x8(n10_arr.as_mut_ptr(), n10);
        store_fq4x8(n01_arr.as_mut_ptr(), n01);
        store_fq4x8(n11_arr.as_mut_ptr(), n11);

        let mut cls_mask = 0u8;
        for k in 0..8 {
            if k < valid {
                let i = p0 + k;
                let (a, b) = (2 * i, 2 * i + 1);
                et_buf[2 * k] = *et.get_unchecked(a);
                et_buf[2 * k + 1] = *et.get_unchecked(b);
                er_buf[2 * k] = *er.get_unchecked(a);
                er_buf[2 * k + 1] = if b < nb { *er.get_unchecked(b) } else { Fq4::ZERO };
                if a % 6 >= 4 {
                    cls_mask |= 1u8 << k;
                }
                let o_idx = 2 * (i - pair_lo);
                out[o_idx] = [n00_arr[k], n01_arr[k]];
                if b < nb {
                    out[o_idx + 1] = [n10_arr[k], n11_arr[k]];
                }
            } else {
                et_buf[2 * k] = Fq4::ZERO;
                et_buf[2 * k + 1] = Fq4::ZERO;
                er_buf[2 * k] = Fq4::ZERO;
                er_buf[2 * k + 1] = Fq4::ZERO;
            }
        }

        let (et0, et1) = deinterleave_fq4x8(
            load_fq4x8(et_buf.as_ptr(), idx01, idx23),
            load_fq4x8(et_buf.as_ptr().add(8), idx01, idx23),
            idx_even,
            idx_odd,
        );
        let w_pair = fq4x8_add(et0, et1, v_eps, v_p);
        at[0].mac8(w_pair, g0, v_mask52, v_eps);
        at[1].mac8(w_pair, gd, v_mask52, v_eps);

        let (er0, er1) = deinterleave_fq4x8(
            load_fq4x8(er_buf.as_ptr(), idx01, idx23),
            load_fq4x8(er_buf.as_ptr().add(8), idx01, idx23),
            idx_even,
            idx_odd,
        );
        let ew = line023_x8(er0, er1, v_eps, v_p);
        let na: Fq4x8 = core::array::from_fn(|c| _mm512_mask_blend_epi64(cls_mask, n00[c], n01[c]));
        let nb_v: Fq4x8 =
            core::array::from_fn(|c| _mm512_mask_blend_epi64(cls_mask, n10[c], n11[c]));
        let nl = line023_x8(na, nb_v, v_eps, v_p);
        for x in 0..3 {
            al[x].mac8(ew[x], nl[x], v_mask52, v_eps);
        }

        p0 += valid;
    }

    (at.map(|a| a.reduce()), al.map(|a| a.reduce()))
}

/// 8-pair (`32`-block) Round-7 fused decode-fold-and-evaluate kernel for block-weighted `SC2`
/// writing directly into contiguous column-major (`SoA`) output slices `out_cols[0..l_planes+4]`.
/// Accumulates `(s0, sd)` for booleanity (`s1` derived by caller when `tau_w[7] != 0`) and
/// `x in {0, 2, 3}` for the linear part.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn blockw_r7_soa_ifma(
    packed_planes: &[&[u64]],
    nb: usize,
    n_dst: usize,
    pair_lo: usize,
    pair_hi: usize,
    r: Fq4,
    dtab0: &[[Fq4; 256]; 8],
    dtab1: &[[Fq4; 256]; 8],
    n_tab: &[[Fq4; 2]],
    er: &[Fq4],
    beta_pows: &[Fq4],
    et_k: Option<&[Fq4]>,
    out_cols: &mut [&mut [Fq4]],
) -> (usize, [Fq4; 2], [Fq4; 3]) {
    let l_planes = packed_planes.len();
    debug_assert!(l_planes <= 33 && out_cols.len() == l_planes + 4);
    let (c_n0, c_el) = (l_planes, l_planes + 2);

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let z = _mm512_setzero_si512();

    let rc = Fq4ConstIfma::new(r);
    let bp_c: Vec<Fq4ConstIfma> = beta_pows.iter().map(|&x| Fq4ConstIfma::new(x)).collect();
    let mut at: [IfmaFq4ProdAcc; 2] = core::array::from_fn(|_| IfmaFq4ProdAcc::new());
    let mut al: [IfmaFq4ProdAcc; 3] = core::array::from_fn(|_| IfmaFq4ProdAcc::new());

    let mut a_meta = [[Fq4::ZERO; 8]; 3];
    let mut b_meta = [[Fq4::ZERO; 8]; 3];
    let mut f_meta = [[Fq4::ZERO; 8]; 3];
    let mut i = pair_lo;
    while i + 8 <= pair_hi {
        let out_off = 2 * (i - pair_lo);
        let mut q0 = [[z; 3]; 4];
        let mut qd = [[z; 3]; 4];
        let mut sz0 = [z; 4];

        for (l, pl) in packed_planes.iter().enumerate() {
            let dst = out_cols[l].as_mut_ptr().add(out_off);
            let mut any0 = false;
            let mut any1 = false;
            for k in 0..8 {
                let ik = i + k;
                let b00 = 4 * ik;
                let w00 = if b00 < nb { *pl.get_unchecked(b00) } else { 0 };
                let w01 = if b00 + 1 < nb { *pl.get_unchecked(b00 + 1) } else { 0 };
                let d0 = decode_word_pair_avx512(w00, w01, dtab0, dtab1);
                *dst.add(2 * k) = d0;
                any0 |= (w00 | w01) != 0;

                let d1 = if 2 * ik + 1 < n_dst {
                    let b10 = b00 + 2;
                    let w10 = if b10 < nb { *pl.get_unchecked(b10) } else { 0 };
                    let w11 = if b10 + 1 < nb { *pl.get_unchecked(b10 + 1) } else { 0 };
                    any1 |= (w10 | w11) != 0;
                    decode_word_pair_avx512(w10, w11, dtab0, dtab1)
                } else {
                    Fq4::ZERO
                };
                *dst.add(2 * k + 1) = d1;
            }
            if et_k.is_some() && (any0 || any1) {
                let bpc = &bp_c[l];
                let f0 = load_fq4x8(dst, idx01, idx23);
                let f1 = load_fq4x8(dst.add(8), idx01, idx23);
                let (v0, v1) = deinterleave_fq4x8(f0, f1, idx_even, idx_odd);
                if any0 {
                    let c0 = fq4x8_mul_const(v0, bpc, v_mask52, v_k104, v_eps, v_p, v_one);
                    sz0 = fq4x8_add(sz0, c0, v_eps, v_p);
                    lane_prod_mac(&mut q0, c0, v0, v_mask52, v_eps, v_p);
                    if !any1 {
                        lane_prod_mac(&mut qd, c0, v0, v_mask52, v_eps, v_p);
                    }
                }
                if any1 {
                    let dv = if any0 { fq4x8_sub(v1, v0, v_eps) } else { v1 };
                    let cd = fq4x8_mul_const(dv, bpc, v_mask52, v_k104, v_eps, v_p, v_one);
                    lane_prod_mac(&mut qd, cd, dv, v_mask52, v_eps, v_p);
                }
            }
        }

        let n0_dst = out_cols[c_n0].as_mut_ptr().add(out_off);
        let n1_dst = out_cols[c_n0 + 1].as_mut_ptr().add(out_off);
        let el_dst = out_cols[c_el].as_mut_ptr().add(out_off);
        let ec_dst = out_cols[c_el + 1].as_mut_ptr().add(out_off);
        for half in 0..2 {
            let row_base = 8 * half;
            for r_off in 0..8 {
                let row = row_base + r_off;
                let dst_idx = 2 * i + row;
                if dst_idx >= n_dst {
                    a_meta[0][r_off] = Fq4::ZERO;
                    b_meta[0][r_off] = Fq4::ZERO;
                    a_meta[1][r_off] = Fq4::ZERO;
                    b_meta[1][r_off] = Fq4::ZERO;
                    a_meta[2][r_off] = Fq4::ZERO;
                    b_meta[2][r_off] = Fq4::ZERO;
                } else {
                    let a = 2 * dst_idx;
                    let b = a + 1;
                    let na = if a < nb { n_tab[a] } else { [Fq4::ZERO; 2] };
                    let nb_v = if b < nb { n_tab[b] } else { [Fq4::ZERO; 2] };
                    a_meta[0][r_off] = na[0];
                    b_meta[0][r_off] = nb_v[0];
                    a_meta[1][r_off] = na[1];
                    b_meta[1][r_off] = nb_v[1];
                    a_meta[2][r_off] = if a < nb { er[a] } else { Fq4::ZERO };
                    b_meta[2][r_off] = if b < nb { er[b] } else { Fq4::ZERO };
                }
            }
            for col in 0..3 {
                let va = load_fq4x8(a_meta[col].as_ptr(), idx01, idx23);
                let vb = load_fq4x8(b_meta[col].as_ptr(), idx01, idx23);
                let d = fq4x8_mul_const(
                    fq4x8_sub(vb, va, v_eps),
                    &rc,
                    v_mask52,
                    v_k104,
                    v_eps,
                    v_p,
                    v_one,
                );
                let folded = fq4x8_add(va, d, v_eps, v_p);
                match col {
                    0 => store_fq4x8(n0_dst.add(row_base), folded),
                    1 => store_fq4x8(n1_dst.add(row_base), folded),
                    _ => store_fq4x8(f_meta[2].as_mut_ptr(), folded),
                }
            }
            for r_off in 0..8 {
                let row = row_base + r_off;
                let dst_idx = 2 * i + row;
                if (2 * dst_idx) % 6 >= 4 {
                    *el_dst.add(row) = Fq4::ZERO;
                    *ec_dst.add(row) = f_meta[2][r_off];
                } else {
                    *el_dst.add(row) = f_meta[2][r_off];
                    *ec_dst.add(row) = Fq4::ZERO;
                }
            }
        }

        if let Some(et_s) = et_k {
            let q0_v = lane_prod_reduce(&q0, v_mask52, v_k104, v_eps, v_p, v_one);
            let g0 = fq4x8_sub(q0_v, sz0, v_eps);
            let gd = lane_prod_reduce(&qd, v_mask52, v_k104, v_eps, v_p, v_one);

            let ep = et_s.as_ptr().add(2 * i);
            let (et0, et1) = deinterleave_fq4x8(
                load_fq4x8(ep, idx01, idx23),
                load_fq4x8(ep.add(8), idx01, idx23),
                idx_even,
                idx_odd,
            );
            let w_pair = fq4x8_add(et0, et1, v_eps, v_p);
            at[0].mac8(w_pair, g0, v_mask52, v_eps);
            at[1].mac8(w_pair, gd, v_mask52, v_eps);

            let (n0_0, n0_1) = deinterleave_fq4x8(
                load_fq4x8(n0_dst, idx01, idx23),
                load_fq4x8(n0_dst.add(8), idx01, idx23),
                idx_even,
                idx_odd,
            );
            let (n1_0, n1_1) = deinterleave_fq4x8(
                load_fq4x8(n1_dst, idx01, idx23),
                load_fq4x8(n1_dst.add(8), idx01, idx23),
                idx_even,
                idx_odd,
            );
            let (el_0, el_1) = deinterleave_fq4x8(
                load_fq4x8(el_dst, idx01, idx23),
                load_fq4x8(el_dst.add(8), idx01, idx23),
                idx_even,
                idx_odd,
            );
            let (ec_0, ec_1) = deinterleave_fq4x8(
                load_fq4x8(ec_dst, idx01, idx23),
                load_fq4x8(ec_dst.add(8), idx01, idx23),
                idx_even,
                idx_odd,
            );

            let el = line023_x8(el_0, el_1, v_eps, v_p);
            let ec = line023_x8(ec_0, ec_1, v_eps, v_p);
            let n0 = line023_x8(n0_0, n0_1, v_eps, v_p);
            let n1 = line023_x8(n1_0, n1_1, v_eps, v_p);
            for x in 0..3 {
                al[x].mac8(el[x], n0[x], v_mask52, v_eps);
                al[x].mac8(ec[x], n1[x], v_mask52, v_eps);
            }
        }
        i += 8;
    }

    (i, at.map(|a| a.reduce()), al.map(|a| a.reduce()))
}

/// 8-pair (`32`-row) Round-8+ fused SoA column-fold and evaluate kernel for block-weighted `SC2`.
/// Reads contiguous columns from `src_cols`, folds 32 -> 16 rows in IFMA registers, stores
/// contiguously to `out_cols`, and evaluates `(s0, sd)` and `al[0, 2, 3]` without re-reading
/// from memory or strided gathers.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn blockw_rk_soa_ifma(
    src_cols: &[&[Fq4]],
    n_src: usize,
    pair_lo: usize,
    pair_hi: usize,
    l_planes: usize,
    r: Fq4,
    beta_pows: &[Fq4],
    et_k: Option<&[Fq4]>,
    out_cols: &mut [&mut [Fq4]],
) -> (usize, [Fq4; 2], [Fq4; 3]) {
    debug_assert!(l_planes <= 33 && src_cols.len() == l_planes + 4 && out_cols.len() == l_planes + 4);
    let (c_n0, c_el) = (l_planes, l_planes + 2);

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let z = _mm512_setzero_si512();

    let rc = Fq4ConstIfma::new(r);
    let bp_c: Vec<Fq4ConstIfma> = beta_pows.iter().map(|&x| Fq4ConstIfma::new(x)).collect();
    let mut at: [IfmaFq4ProdAcc; 2] = core::array::from_fn(|_| IfmaFq4ProdAcc::new());
    let mut al: [IfmaFq4ProdAcc; 3] = core::array::from_fn(|_| IfmaFq4ProdAcc::new());

    let mut i = pair_lo;
    while i + 8 <= pair_hi && 4 * i + 32 <= n_src {
        let src_off = 4 * i;
        let out_off = 2 * (i - pair_lo);
        let mut q0 = [[z; 3]; 4];
        let mut qd = [[z; 3]; 4];
        let mut sz0 = [z; 4];

        for (l, bpc) in bp_c.iter().enumerate() {
            let sp = src_cols[l].as_ptr().add(src_off);
            let dp = out_cols[l].as_mut_ptr().add(out_off);
            let (s00, s01) = deinterleave_fq4x8(
                load_fq4x8(sp, idx01, idx23),
                load_fq4x8(sp.add(8), idx01, idx23),
                idx_even,
                idx_odd,
            );
            let (s10, s11) = deinterleave_fq4x8(
                load_fq4x8(sp.add(16), idx01, idx23),
                load_fq4x8(sp.add(24), idx01, idx23),
                idx_even,
                idx_odd,
            );
            let z0 = fq4x8_is_zero(s00) && fq4x8_is_zero(s01);
            let z1 = fq4x8_is_zero(s10) && fq4x8_is_zero(s11);
            if z0 && z1 {
                store_fq4x8(dp, [z; 4]);
                store_fq4x8(dp.add(8), [z; 4]);
                continue;
            }
            let f0 = if z0 {
                [z; 4]
            } else {
                let d0 = fq4x8_mul_const(
                    fq4x8_sub(s01, s00, v_eps),
                    &rc,
                    v_mask52,
                    v_k104,
                    v_eps,
                    v_p,
                    v_one,
                );
                fq4x8_add(s00, d0, v_eps, v_p)
            };
            let f1 = if z1 {
                [z; 4]
            } else {
                let d1 = fq4x8_mul_const(
                    fq4x8_sub(s11, s10, v_eps),
                    &rc,
                    v_mask52,
                    v_k104,
                    v_eps,
                    v_p,
                    v_one,
                );
                fq4x8_add(s10, d1, v_eps, v_p)
            };
            store_fq4x8(dp, f0);
            store_fq4x8(dp.add(8), f1);

            if et_k.is_some() {
                let (v0, v1) = deinterleave_fq4x8(f0, f1, idx_even, idx_odd);
                let c0 = fq4x8_mul_const(v0, bpc, v_mask52, v_k104, v_eps, v_p, v_one);
                sz0 = fq4x8_add(sz0, c0, v_eps, v_p);
                lane_prod_mac(&mut q0, c0, v0, v_mask52, v_eps, v_p);
                let dv = fq4x8_sub(v1, v0, v_eps);
                let cd = fq4x8_mul_const(dv, bpc, v_mask52, v_k104, v_eps, v_p, v_one);
                lane_prod_mac(&mut qd, cd, dv, v_mask52, v_eps, v_p);
            }
        }

        let mut meta_pairs: [(Fq4x8, Fq4x8); 4] = [([z; 4], [z; 4]); 4];
        for (mc, col) in [c_n0, c_n0 + 1, c_el, c_el + 1].into_iter().enumerate() {
            let sp = src_cols[col].as_ptr().add(src_off);
            let dp = out_cols[col].as_mut_ptr().add(out_off);
            let (s00, s01) = deinterleave_fq4x8(
                load_fq4x8(sp, idx01, idx23),
                load_fq4x8(sp.add(8), idx01, idx23),
                idx_even,
                idx_odd,
            );
            let (s10, s11) = deinterleave_fq4x8(
                load_fq4x8(sp.add(16), idx01, idx23),
                load_fq4x8(sp.add(24), idx01, idx23),
                idx_even,
                idx_odd,
            );
            let d0 = fq4x8_mul_const(
                fq4x8_sub(s01, s00, v_eps),
                &rc,
                v_mask52,
                v_k104,
                v_eps,
                v_p,
                v_one,
            );
            let f0 = fq4x8_add(s00, d0, v_eps, v_p);
            let d1 = fq4x8_mul_const(
                fq4x8_sub(s11, s10, v_eps),
                &rc,
                v_mask52,
                v_k104,
                v_eps,
                v_p,
                v_one,
            );
            let f1 = fq4x8_add(s10, d1, v_eps, v_p);
            store_fq4x8(dp, f0);
            store_fq4x8(dp.add(8), f1);
            if et_k.is_some() {
                meta_pairs[mc] = deinterleave_fq4x8(f0, f1, idx_even, idx_odd);
            }
        }

        if let Some(et_s) = et_k {
            let q0_v = lane_prod_reduce(&q0, v_mask52, v_k104, v_eps, v_p, v_one);
            let g0 = fq4x8_sub(q0_v, sz0, v_eps);
            let gd = lane_prod_reduce(&qd, v_mask52, v_k104, v_eps, v_p, v_one);

            let ep = et_s.as_ptr().add(2 * i);
            let (et0, et1) = deinterleave_fq4x8(
                load_fq4x8(ep, idx01, idx23),
                load_fq4x8(ep.add(8), idx01, idx23),
                idx_even,
                idx_odd,
            );
            let w_pair = fq4x8_add(et0, et1, v_eps, v_p);
            at[0].mac8(w_pair, g0, v_mask52, v_eps);
            at[1].mac8(w_pair, gd, v_mask52, v_eps);

            let n0 = line023_x8(meta_pairs[0].0, meta_pairs[0].1, v_eps, v_p);
            let n1 = line023_x8(meta_pairs[1].0, meta_pairs[1].1, v_eps, v_p);
            let el = line023_x8(meta_pairs[2].0, meta_pairs[2].1, v_eps, v_p);
            let ec = line023_x8(meta_pairs[3].0, meta_pairs[3].1, v_eps, v_p);
            for x in 0..3 {
                al[x].mac8(el[x], n0[x], v_mask52, v_eps);
                al[x].mac8(ec[x], n1[x], v_mask52, v_eps);
            }
        }
        i += 8;
    }

    (i, at.map(|a| a.reduce()), al.map(|a| a.reduce()))
}

#[cfg(test)]
mod sc1_ifma_tests {
    use super::*;
    use crate::xof::Shake256;

    #[test]
    fn sc1_ifma_kernels_match_scalar_random_and_worst_case() {
        if !crate::simd::ifma_allowed() {
            return;
        }
        let mut xof = Shake256::new();
        xof.absorb(b"sc1-ifma-diff");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        for n_rings in [1usize, 3, 9] {
            let qs: Vec<Fq4> = (0..n_rings * 32)
                .map(|i| if i % 7 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
                .collect();
            let f: Vec<[u8; 64]> = (0..n_rings)
                .map(|i| {
                    let mut r = [0u8; 64];
                    xof.squeeze(&mut r);
                    for (k, v) in r.iter_mut().enumerate() {
                        *v = if (i + k) % 5 == 0 { 127 } else { *v & 127 };
                    }
                    r
                })
                .collect();
            let (gl, gh) = unsafe { sc1_limb_dots_ifma(&qs, &f) };
            let (mut wl, mut wh) = (Fq4::ZERO, Fq4::ZERO);
            for ring in 0..n_rings {
                for j in 0..32 {
                    wl = wl.add(qs[ring * 32 + j].mul_f(F::from_u64(f[ring][2 * j] as u64)));
                    wh = wh.add(qs[ring * 32 + j].mul_f(F::from_u64(f[ring][2 * j + 1] as u64)));
                }
            }
            assert_eq!((gl, gh), (wl, wh), "limb_dots n_rings={n_rings}");
        }

        for active_len in [1usize, 2, 3, 15, 32, 35, 67] {
            let cap = active_len.next_power_of_two().max(4);
            let mut q_src = vec![Fq4::ZERO; cap];
            let mut b_src = vec![Fq4::ZERO; cap];
            for i in 0..active_len {
                q_src[i] = if i % 5 == 0 { top } else { Fq4::sample_uniform(&mut xof) };
                b_src[i] = if i % 6 == 0 { top } else { Fq4::sample_uniform(&mut xof) };
            }
            let r = Fq4::sample_uniform(&mut xof);
            let pairs = active_len.div_ceil(2);
            let next_pairs = pairs.div_ceil(2);
            let mut q_dst = vec![Fq4::ZERO; 2 * next_pairs];
            let mut b_dst = vec![Fq4::ZERO; 2 * next_pairs];
            let got = unsafe {
                sc1_fold_eval_dense_ifma(&q_src, &b_src, active_len, r, &mut q_dst, &mut b_dst, 0, next_pairs)
            };
            let mut wq = vec![Fq4::ZERO; 2 * next_pairs];
            let mut wb = vec![Fq4::ZERO; 2 * next_pairs];
            for k in 0..pairs {
                let qa = q_src[2 * k];
                let qb = if 2 * k + 1 < active_len { q_src[2 * k + 1] } else { Fq4::ZERO };
                wq[k] = qa.add(r.mul(qb.sub(qa)));
                let ba = b_src[2 * k];
                let bb = if 2 * k + 1 < active_len { b_src[2 * k + 1] } else { Fq4::ZERO };
                wb[k] = ba.add(r.mul(bb.sub(ba)));
            }
            assert_eq!(q_dst, wq, "fold_eval q active={active_len}");
            assert_eq!(b_dst, wb, "fold_eval b active={active_len}");
            let mut want = [Fq4::ZERO; 3];
            for j in 0..next_pairs {
                let (q0, q1) = (wq[2 * j], wq[2 * j + 1]);
                let (b0, b1) = (wb[2 * j], wb[2 * j + 1]);
                want[0] = want[0].add(q0.mul(b0));
                want[1] = want[1].add(q1.mul(b1));
                want[2] = want[2].add(q1.add(q1).sub(q0).mul(b1.add(b1).sub(b0)));
            }
            assert_eq!(got, want, "fold_eval poly active={active_len}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xof::Shake256;

    #[test]
    fn gkr_summand8_matches_scalar() {
        if !crate::simd::ifma_allowed() {
            return;
        }
        let mut xof = Shake256::new();
        xof.absorb(b"gkr-summand8-test");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        let alpha = Fq4::sample_uniform(&mut xof);
        for batch in 0..64usize {
            let mut pick = |k: usize| if batch == 0 && k.is_multiple_of(3) { top } else { Fq4::sample_uniform(&mut xof) };
            let e: [Fq4; 8] = core::array::from_fn(|l| if l == 7 { Fq4::ZERO } else { pick(l) });
            let v0: [[Fq4; 8]; 4] = core::array::from_fn(|j| core::array::from_fn(|l| pick(j + l)));
            let v1: [[Fq4; 8]; 4] = core::array::from_fn(|j| core::array::from_fn(|l| pick(j * l)));
            // SAFETY: `ifma_allowed()` checked above.
            let got = unsafe {
                let mut k = GkrSummand8::new(alpha);
                k.add8(&e, &v0, &v1, false);
                k.add8(&e, &v1, &v0, batch.is_multiple_of(2));
                k.take()
            };
            let mut want = [Fq4::ZERO; 3];
            for (round, (x0, x1)) in [(&v0, &v1), (&v1, &v0)].into_iter().enumerate() {
                for l in 0..8 {
                    let p0: [Fq4; 4] = core::array::from_fn(|j| x0[j][l]);
                    let p1: [Fq4; 4] = core::array::from_fn(|j| x1[j][l]);
                    let p2: [Fq4; 4] = core::array::from_fn(|j| p1[j] + p1[j] - p0[j]);
                    for (t, v) in [p0, p1, p2].iter().enumerate() {
                        if t == 1 && round == 1 && batch.is_multiple_of(2) {
                            continue;
                        }
                        want[t] = want[t] + e[l] * (v[0] * v[3] + v[2] * (v[1] + alpha * v[3]));
                    }
                }
            }
            assert_eq!(got, want, "batch {batch}");
        }
    }

    #[test]
    fn ifma_fq4x8_ops_and_prod_acc_match_scalar_exact() {
        if !crate::simd::ifma_allowed() {
            return;
        }
        let mut xof = Shake256::new();
        xof.absorb(b"sc2-ifma-fq4x8-test");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        let edge = [
            Fq4::ZERO,
            Fq4::ONE,
            Fq4::U,
            Fq4::V,
            Fq4::UV,
            top,
            Fq4::from_base_coeffs(F(P - 1), F(0), F(1 << 32), F(P - 2)),
            Fq4::sample_uniform(&mut xof),
        ];
        // SAFETY: `ifma_allowed()` checked above.
        unsafe {
            verify_ifma_ops(&edge, &mut xof);
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn verify_ifma_ops(edge: &[Fq4; 8], xof: &mut Shake256) {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let v_k104 = _mm512_set1_epi64(K104 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let v_one = _mm512_set1_epi64(1);

        // 1. Load/store roundtrip + square + mul_const on edge + random batches.
        for batch in 0..32usize {
            let xs: [Fq4; 8] = if batch == 0 {
                *edge
            } else {
                core::array::from_fn(|_| Fq4::sample_uniform(xof))
            };
            let r = if batch == 0 {
                edge[5]
            } else {
                Fq4::sample_uniform(xof)
            };
            let v = load_fq4x8(xs.as_ptr(), idx01, idx23);
            let mut rt = [Fq4::ZERO; 8];
            store_fq4x8(rt.as_mut_ptr(), v);
            assert_eq!(rt, xs, "load/store roundtrip batch={batch}");

            let sq = fq4x8_square(v, v_mask52, v_k104, v_eps, v_p, v_one);
            let mut sq_out = [Fq4::ZERO; 8];
            store_fq4x8(sq_out.as_mut_ptr(), sq);
            for k in 0..8 {
                assert_eq!(sq_out[k], xs[k].square(), "square batch={batch} lane={k}");
            }

            let rc = Fq4ConstIfma::new(r);
            let prod = fq4x8_mul_const(v, &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            let mut prod_out = [Fq4::ZERO; 8];
            store_fq4x8(prod_out.as_mut_ptr(), prod);
            for k in 0..8 {
                assert_eq!(prod_out[k], xs[k].mul(r), "mul_const batch={batch} lane={k}");
            }
        }

        // 2. IfmaFq4ProdAcc crossing IFMA_FLUSH_LIMIT=512 (600 batches = 4800 terms, including all P-1).
        let mut acc = IfmaFq4ProdAcc::new();
        let mut want = Fq4::ZERO;
        let top = edge[5];
        let top8 = [top; 8];
        let v_top = load_fq4x8(top8.as_ptr(), idx01, idx23);
        for b in 0..600usize {
            if b % 5 == 0 {
                acc.mac8(v_top, v_top, v_mask52, v_eps);
                for _ in 0..8 {
                    want = want.add(top.mul(top));
                }
            } else {
                let xs: [Fq4; 8] = core::array::from_fn(|_| Fq4::sample_uniform(xof));
                let ys: [Fq4; 8] = core::array::from_fn(|_| Fq4::sample_uniform(xof));
                let vx = load_fq4x8(xs.as_ptr(), idx01, idx23);
                let vy = load_fq4x8(ys.as_ptr(), idx01, idx23);
                acc.mac8(vx, vy, v_mask52, v_eps);
                for k in 0..8 {
                    want = want.add(xs[k].mul(ys[k]));
                }
            }
        }
        assert_eq!(acc.reduce(), want, "IfmaFq4ProdAcc 4800-term flush stress mismatch");
    }
}
