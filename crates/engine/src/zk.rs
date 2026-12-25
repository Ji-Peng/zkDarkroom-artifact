//! Zero-knowledge randomness sources, exact high-precision discrete Gaussian and Bernoulli
//! samplers, rejection-sampling acceptance tests, and statistical-hiding blinding samplers.
//!
//! # Precision Guarantees
//!
//! All sampling and rejection-sampling acceptance decisions operate strictly in integer and
//! 192-bit fractional fixed-point arithmetic (`UFix192`, unsigned `Q64.192`). No IEEE-754
//! floating-point (`f32`/`f64`) arithmetic is used anywhere in production sampling or
//! rejection decisions:
//! - `UFix192::exp_neg(x)` computes `exp(-x)` for any `x >= 0` with absolute error `< 2^-186`
//!   (26 bits beyond the 160-bit target) via a 12-term alternating Horner Taylor series on the
//!   low 176 fractional bits combined with a 24-entry `exp(-2^i)` table (`i in -16..=7`).
//! - `bernoulli_exp_160b` samples `B_{exp(-x)}` with probability error `< 2^-186`.
//! - `bernoulli_cosh_160b` samples `B_{1/cosh(x)}` with probability error `< 2^-184`.
//! - `DiscreteGaussian` samples `D_{Z, sigma, c}` for arbitrary positive rational `sigma`
//!   (covering `sigma ~ 1` up to `sigma ~ 2.2e9` and beyond) and rational center `c` using
//!   Karney's exact decomposition paired with a 16-threshold 192-bit CDT over `k in 0..=16`
//!   (tail mass for `|y - c| >= 17 * sigma` is `< 2^-207.5`) and 256-bit precomputed `1/sigma`,
//!   achieving total variation distance `< 2^-184` per sample.
//!
//! # Constant-Time Guarantees and Limitations
//!
//! **Constant-time with respect to secret data (branchless, no secret-indexed memory access,
//! fixed RNG byte consumption per call/attempt):**
//! - [`bernoulli_exp_160b`]: fixed 24-byte RNG draw, fixed 12-step Horner polynomial and
//!   24-entry conditional multiply scan, branchless 192-bit comparison. Independent of `x`.
//! - [`bernoulli_cosh_160b`]: fixed 24-byte RNG draw, computes `q = exp(-x)` via
//!   `UFix192::exp_neg`, and evaluates `u * (1 + q^2) < 2 * q * 2^192` in fixed time using
//!   exact 7-limb multiplication and borrow comparison. Unlike loop-based `1/cosh(x)` samplers,
//!   it has no `x`-dependent iteration count.
//! - [`rej1_accept`], [`rej1_accept_joint2`], [`rej1_accept_terms`]: branchless 130-bit signed
//!   arithmetic, constant-time 322-step binary long division by public `2 * sigma^2`, branchless
//!   384-bit signed accumulation (`Q191.192`), and unconditional `bernoulli_exp_160b`. Execution
//!   trace is independent of secret `(<z, v>, ||v||^2)`.
//! - [`rej0_accept`]: constant-time binary long divisions by public `2 * sigma^2` and `sigma^2`,
//!   branchless precondition check `||v||^2 / (2 * sigma^2) <= ln(M)`, and unconditional
//!   evaluation of both `bernoulli_exp_160b` and `bernoulli_cosh_160b` combined via bitwise `&`
//!   (no short-circuit `&&`). Execution trace is independent of secret `(<z, v>, ||v||^2)`.
//! - [`sample_a4_ring`], [`sample_a4_vec`], [`sample_cam_blinding`],
//!   [`sample_crt_blinding_ring_i16`], [`sample_crt_blinding_i16`],
//!   [`sample_crt_blinding_ring_i32`], [`sample_crt_blinding_i32`]: rejection-free, fixed-length
//!   byte expansion with branchless bit extraction and bias subtraction.
//! - [`DiscreteGaussian::sample`] **when `(sigma, c)` are public** (including all centered
//!   protocol calls `c = 0`): every outer Karney attempt executes a constant-time 16-threshold
//!   CDT scan for `k`, a constant-time 34-entry table select for `(sign, k)`, fixed-cost
//!   `x`/`t` arithmetic, unconditional `bernoulli_exp_160b`, and branchless sign application.
//!   Because independent i.i.d. rejection attempts terminate at a geometric stopping time
//!   `T ~ Geom(p_acc(sigma, c))` that is statistically independent of the accepted output `y`,
//!   timing and memory traces leak no information about the secret sample `y`.
//!
//! **Not constant-time (assumes public parameters or outer geometric retry visibility):**
//! - Constructors [`DiscreteGaussian::new`], [`DiscreteGaussian::new_centered`],
//!   [`UFix192::ln_ratio`], and [`RejBound`] constructors operate on public parameters
//!   `(sigma, c, M)` and use standard variable-time integer branches.
//! - [`DiscreteGaussian::sample`] if given a **secret** fractional center `c` or secret `sigma`:
//!   the expected outer retry count `1 / p_acc(sigma, c)` depends on `sigma` and slightly on
//!   `c mod 1`, and the uniform `j in 0..ceil(sigma)` draw retries with probability depending
//!   on `ceil(sigma)`. In the ZK protocol, `sigma` and `c = 0` are always public.
//! - Pure Rust constant-time masks (`0u64.wrapping_sub(bit)`) do not use inline assembly;
//!   compiler optimizations are assumed not to convert masked bitwise selects back into secret
//!   branches.

use crate::ring::D;
use crate::xof::Shake256;
use std::cell::RefCell;
use std::fs::File;
use std::io::Read;

/// Byte length of every secret randomness seed (512 bits).
pub const SECRET_SEED_BYTES: usize = 64;

/// Domain tag for camera `A_4` blinding expansion (`SHAKE256("zkdrk-cam-blind-v2" || seed)`).
pub const CAM_BLIND_DOMAIN: &[u8] = b"zkdrk-cam-blind-v2";

/// Domain prefix for `Shake256Rng::from_seed`.
const ZK_RNG_DOMAIN_PREFIX: &[u8] = b"zkdrk-zk-rng-v2";

/// Domain prefix for `Shake256Rng::from_seed_with_counter`.
const ZK_RNG_CTR_DOMAIN_PREFIX: &[u8] = b"zkdrk-zk-rng-ctr-v2";

/// SHAKE256 rate in bytes (1088 bits).
const SHAKE256_RATE: usize = 136;

/// Maximum `k` in the base half-Gaussian `D_{Z>=0, 1}` CDT (`k in 0..=16`).
/// Tail mass for `k >= 17` is `< 2^-209.2` (for full symmetric `|y - c| >= 17*sigma`, `< 2^-207.5`).
const HALF_GAUSS_MAX_K: usize = 16;
const HALF_GAUSS_LEN: usize = HALF_GAUSS_MAX_K + 1;

// ============================================================================
// Precomputed 192-bit fixed-point tables (rounded to nearest ULP of 2^-192).
// ============================================================================

/// `round(exp(-2^i) * 2^192)` for `i = 7, 6, ..., 0, -1, ..., -16` (24 entries, all in `(0, 1)`).
/// For `i >= 8`, `exp(-2^i) <= exp(-256) < 2^-369 << 2^-192`.
const EXP_NEG_POW2_U192: [[u64; 3]; 24] = [
    [0x0000_0000_0000_00a1, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000], // exp(-2^7)
    [0xf265_d5f9_6940_384b, 0x0000_000c_b4ea_3990, 0x0000_0000_0000_0000], // exp(-2^6)
    [0x2489_0f10_9ac9_23ae, 0x9eec_2c8d_03c5_3340, 0x0000_0000_0003_908c], // exp(-2^5)
    [0xfb3c_c629_b709_109f, 0x5cad_a65f_73f3_2e88, 0x0000_01e3_55bb_aee8], // exp(-2^4)
    [0xad23_fbcb_7f4a_81e6, 0xbbfc_d467_80fe_e71e, 0x0015_fc21_0410_27ac], // exp(-2^3)
    [0x28f9_4353_87c7_dd33, 0xfa2b_c04c_b0ab_88f5, 0x04b0_556e_084f_3d1d], // exp(-2^2)
    [0xf0dd_961d_a28a_c996, 0xb6ed_d5c2_5a05_2ae3, 0x22a5_5547_7f03_973f], // exp(-2^1)
    [0xda98_05aa_b56c_7733, 0xbade_c782_9054_f90d, 0x5e2d_58d8_b3bc_df1a], // exp(-2^0)
    [0xe347_bf8a_d0e8_0abc, 0xd675_a355_30cd_d767, 0x9b45_97e3_7cb0_4ff3], // exp(-2^-1)
    [0x6071_095a_beaf_430e, 0x415c_bc9d_6368_f3b9, 0xc75f_7cf5_6410_5743], // exp(-2^-2)
    [0xbd80_29f1_b773_28da, 0x3eb1_269f_2f5d_4afa, 0xe1eb_5127_6c11_0c3c], // exp(-2^-3)
    [0xa18e_8167_3270_e30b, 0xf18f_f030_49ac_5d7e, 0xf07d_5fde_3815_1e72], // exp(-2^-4)
    [0xe068_6ad0_022e_a30b, 0x5805_5fcb_bb13_9ae8, 0xf81f_ab54_45ae_bc8a], // exp(-2^-5)
    [0x1355_69ad_22bf_c4c0, 0xe885_eeaa_756a_d523, 0xfc07_f55f_f77d_2493], // exp(-2^-6)
    [0x70d4_017a_ec23_4b20, 0xfe5f_8999_4c44_216f, 0xfe01_feab_5511_27cb], // exp(-2^-7)
    [0x39cd_6424_4ca9_510b, 0xd68f_08c2_57e0_ce3f, 0xff00_7fd5_5ffd_de38], // exp(-2^-8)
    [0x37cd_6eb4_4b09_7ac7, 0xb041_05b0_43e8_f48d, 0xff80_1ffa_ab55_4445], // exp(-2^-9)
    [0xdd60_a6a1_f224_0f28, 0x7d27_9e7b_87ac_ecdf, 0xffc0_07ff_555f_ff77], // exp(-2^-10)
    [0x8bc3_e72b_df83_dfc6, 0x1127_d215_22f2_295b, 0xffe0_01ff_eaab_5551], // exp(-2^-11)
    [0x49cb_030f_de47_80c9, 0xddde_38e2_be2d_82d5, 0xfff0_007f_fd55_5fff], // exp(-2^-12)
    [0x7e26_1c6d_26b1_524d, 0x5444_45b0_5965_97f9, 0xfff8_001f_ffaa_ab55], // exp(-2^-13)
    [0x6f56_3c80_83c3_dd15, 0xfff7_777d_27cf_3cf5, 0xfffc_0007_fff5_555f], // exp(-2^-14)
    [0x6c16_c10f_9f45_5508, 0x5555_1111_27d2_76a7, 0xfffe_0001_fffe_aaab], // exp(-2^-15)
    [0x3815_2151_e6e5_8f6a, 0x5fff_fddd_de38_e381, 0xffff_0000_7fff_d555], // exp(-2^-16)
];

/// Compile-time exact unit multiplication of two `Q64.192` values in `[0, 1]`.
const fn mul_unit_const(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut p = [0u64; 6];
    let mut i = 0;
    while i < 3 {
        let ai = a[i] as u128;
        let mut carry = 0u128;
        let mut j = 0;
        while j < 3 {
            let prod = ai * (b[j] as u128) + (p[i + j] as u128) + carry;
            p[i + j] = prod as u64;
            carry = prod >> 64;
            j += 1;
        }
        p[i + 3] = carry as u64;
        i += 1;
    }
    let round_bit = p[2] >> 63;
    let (q0, c0) = p[3].overflowing_add(round_bit);
    let (q1, c1) = p[4].overflowing_add(c0 as u64);
    let q2 = p[5].wrapping_add(c1 as u64);
    let a_one = 0u64.wrapping_sub(a[3]);
    let b_one = 0u64.wrapping_sub(b[3]);
    [
        q0 | (a_one & b[0]) | (b_one & a[0]),
        q1 | (a_one & b[1]) | (b_one & a[1]),
        q2 | (a_one & b[2]) | (b_one & a[2]),
        a[3] & b[3],
    ]
}

/// 64-byte-aligned 16-entry SoA lookup table for 4-bit nibbles of `exp(-x)` (`entry 0 = 1.0`,
/// stored as `[0, 0, 0]` with `limbs[3] = ct_is_zero_u64(idx)`).
#[repr(C, align(64))]
struct ExpTable16 {
    l0: [u64; 16],
    l1: [u64; 16],
    l2: [u64; 16],
}

/// Build a 16-entry 4-bit `exp(-x)` table from its 4 power-of-2 bit factors `[bit0..bit3]`
/// (LSB first: `bit0` is weight `1`, `bit3` is weight `8`).
const fn build_exp_table_16(bits: [[u64; 3]; 4]) -> ExpTable16 {
    let mut l0 = [0u64; 16];
    let mut l1 = [0u64; 16];
    let mut l2 = [0u64; 16];
    let mut idx = 1usize;
    while idx < 16 {
        let mut acc = [0u64, 0, 0, 1];
        let mut b = 0usize;
        while b < 4 {
            if ((idx >> b) & 1) != 0 {
                let f = [bits[b][0], bits[b][1], bits[b][2], 0];
                acc = mul_unit_const(acc, f);
            }
            b += 1;
        }
        l0[idx] = acc[0];
        l1[idx] = acc[1];
        l2[idx] = acc[2];
        idx += 1;
    }
    ExpTable16 { l0, l1, l2 }
}

/// 64-byte-aligned 32-entry SoA lookup table for 5-bit integer chunks of `exp(-x)` (`entry 0 = 1.0`,
/// stored as `[0, 0, 0]` with `limbs[3] = ct_is_zero_u64(idx)`).
#[repr(C, align(64))]
struct ExpTable32 {
    l0: [u64; 32],
    l1: [u64; 32],
    l2: [u64; 32],
}

/// Build a 32-entry 5-bit `exp(-x)` table from its 5 power-of-2 bit factors `[bit0..bit4]`
/// (LSB first: `bit0` is weight `1`, `bit4` is weight `16`).
const fn build_exp_table_32(bits: [[u64; 3]; 5]) -> ExpTable32 {
    let mut l0 = [0u64; 32];
    let mut l1 = [0u64; 32];
    let mut l2 = [0u64; 32];
    let mut idx = 1usize;
    while idx < 32 {
        let mut acc = [0u64, 0, 0, 1];
        let mut b = 0usize;
        while b < 5 {
            if ((idx >> b) & 1) != 0 {
                let f = [bits[b][0], bits[b][1], bits[b][2], 0];
                acc = mul_unit_const(acc, f);
            }
            b += 1;
        }
        l0[idx] = acc[0];
        l1[idx] = acc[1];
        l2[idx] = acc[2];
        idx += 1;
    }
    ExpTable32 { l0, l1, l2 }
}

/// Precomputed constant-time `exp(-x)` tables (2.3 KiB total, L1D-resident):
/// one 5-bit integer table (`0..31`) and four 4-bit fractional nibble tables (`2^-1..2^-16`).
const EXP_TAB_INT5: ExpTable32 = build_exp_table_32([
    EXP_NEG_POW2_U192[7], // 2^0
    EXP_NEG_POW2_U192[6], // 2^1
    EXP_NEG_POW2_U192[5], // 2^2
    EXP_NEG_POW2_U192[4], // 2^3
    EXP_NEG_POW2_U192[3], // 2^4
]);
const EXP_TAB_FRAC_N0: ExpTable16 = build_exp_table_16([
    EXP_NEG_POW2_U192[11], // 2^-4
    EXP_NEG_POW2_U192[10], // 2^-3
    EXP_NEG_POW2_U192[9],  // 2^-2
    EXP_NEG_POW2_U192[8],  // 2^-1
]);
const EXP_TAB_FRAC_N1: ExpTable16 = build_exp_table_16([
    EXP_NEG_POW2_U192[15], // 2^-8
    EXP_NEG_POW2_U192[14], // 2^-7
    EXP_NEG_POW2_U192[13], // 2^-6
    EXP_NEG_POW2_U192[12], // 2^-5
]);
const EXP_TAB_FRAC_N2: ExpTable16 = build_exp_table_16([
    EXP_NEG_POW2_U192[19], // 2^-12
    EXP_NEG_POW2_U192[18], // 2^-11
    EXP_NEG_POW2_U192[17], // 2^-10
    EXP_NEG_POW2_U192[16], // 2^-9
]);
const EXP_TAB_FRAC_N3: ExpTable16 = build_exp_table_16([
    EXP_NEG_POW2_U192[23], // 2^-16
    EXP_NEG_POW2_U192[22], // 2^-15
    EXP_NEG_POW2_U192[21], // 2^-14
    EXP_NEG_POW2_U192[20], // 2^-13
]);

/// Constant-time 16-entry table selection using AVX-512 `vpermt2q` (loads all 16 entries
/// unconditionally into 2 ZMM registers per limb; zero secret-dependent addressing or branches).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn ct_lookup_exp16_avx512(tab: &ExpTable16, idx: u64) -> UFix192 {
    use core::arch::x86_64::*;

    let v_idx = _mm512_set1_epi64((idx & 15) as i64);
    let pick = |arr: &[u64; 16]| -> u64 {
        let p = arr.as_ptr() as *const __m512i;
        let v0 = _mm512_load_si512(p);
        let v1 = _mm512_load_si512(p.add(1));
        _mm_cvtsi128_si64(_mm512_castsi512_si128(_mm512_permutex2var_epi64(v0, v_idx, v1))) as u64
    };
    UFix192([pick(&tab.l0), pick(&tab.l1), pick(&tab.l2), ct_is_zero_u64(idx)])
}

/// Constant-time 32-entry table selection using AVX-512 `vpermt2q` (loads all 32 entries
/// unconditionally into ZMM registers; zero secret-dependent memory addressing or branches).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn ct_lookup_exp32_avx512(tab: &ExpTable32, idx: u64) -> UFix192 {
    use core::arch::x86_64::*;

    let lo_idx = _mm512_set1_epi64((idx & 15) as i64);
    let hi_mask: u8 = ((idx >> 4) & 1) as u8;
    let pick = |arr: &[u64; 32]| -> u64 {
        let p = arr.as_ptr() as *const __m512i;
        let v0 = _mm512_load_si512(p);
        let v1 = _mm512_load_si512(p.add(1));
        let v2 = _mm512_load_si512(p.add(2));
        let v3 = _mm512_load_si512(p.add(3));
        let lo = _mm512_permutex2var_epi64(v0, lo_idx, v1);
        let hi = _mm512_permutex2var_epi64(v2, lo_idx, v3);
        let sel = _mm512_mask_mov_epi64(lo, hi_mask, hi);
        _mm_cvtsi128_si64(_mm512_castsi512_si128(sel)) as u64
    };
    UFix192([pick(&tab.l0), pick(&tab.l1), pick(&tab.l2), ct_is_zero_u64(idx)])
}

/// Constant-time 16-entry table selection using AVX2 `vpcmpeqq` + `vpand`/`vpor` (loads all 16
/// entries unconditionally into 4 YMM registers per limb; zero secret-dependent addressing or
/// branches).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ct_lookup_exp16_avx2(tab: &ExpTable16, idx: u64) -> UFix192 {
    use core::arch::x86_64::*;

    let v_idx = _mm256_set1_epi64x((idx & 15) as i64);
    let m0 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(0, 1, 2, 3));
    let m1 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(4, 5, 6, 7));
    let m2 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(8, 9, 10, 11));
    let m3 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(12, 13, 14, 15));
    let pick = |arr: &[u64; 16]| -> u64 {
        let p = arr.as_ptr() as *const __m256i;
        let a0 = _mm256_and_si256(_mm256_load_si256(p), m0);
        let a1 = _mm256_and_si256(_mm256_load_si256(p.add(1)), m1);
        let a2 = _mm256_and_si256(_mm256_load_si256(p.add(2)), m2);
        let a3 = _mm256_and_si256(_mm256_load_si256(p.add(3)), m3);
        let acc = _mm256_or_si256(_mm256_or_si256(a0, a1), _mm256_or_si256(a2, a3));
        let lo128 = _mm_or_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
        let hi64 = _mm_unpackhi_epi64(lo128, lo128);
        _mm_cvtsi128_si64(_mm_or_si128(lo128, hi64)) as u64
    };
    UFix192([pick(&tab.l0), pick(&tab.l1), pick(&tab.l2), ct_is_zero_u64(idx)])
}

/// Constant-time 32-entry table selection using AVX2 `vpcmpeqq` + `vpand`/`vpor` (loads all 32
/// entries unconditionally into 8 YMM registers per limb; zero secret-dependent addressing or
/// branches).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ct_lookup_exp32_avx2(tab: &ExpTable32, idx: u64) -> UFix192 {
    use core::arch::x86_64::*;

    let v_idx = _mm256_set1_epi64x((idx & 31) as i64);
    let m0 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(0, 1, 2, 3));
    let m1 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(4, 5, 6, 7));
    let m2 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(8, 9, 10, 11));
    let m3 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(12, 13, 14, 15));
    let m4 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(16, 17, 18, 19));
    let m5 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(20, 21, 22, 23));
    let m6 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(24, 25, 26, 27));
    let m7 = _mm256_cmpeq_epi64(v_idx, _mm256_setr_epi64x(28, 29, 30, 31));
    let pick = |arr: &[u64; 32]| -> u64 {
        let p = arr.as_ptr() as *const __m256i;
        let s0 = _mm256_or_si256(
            _mm256_and_si256(_mm256_load_si256(p), m0),
            _mm256_and_si256(_mm256_load_si256(p.add(1)), m1),
        );
        let s1 = _mm256_or_si256(
            _mm256_and_si256(_mm256_load_si256(p.add(2)), m2),
            _mm256_and_si256(_mm256_load_si256(p.add(3)), m3),
        );
        let s2 = _mm256_or_si256(
            _mm256_and_si256(_mm256_load_si256(p.add(4)), m4),
            _mm256_and_si256(_mm256_load_si256(p.add(5)), m5),
        );
        let s3 = _mm256_or_si256(
            _mm256_and_si256(_mm256_load_si256(p.add(6)), m6),
            _mm256_and_si256(_mm256_load_si256(p.add(7)), m7),
        );
        let acc = _mm256_or_si256(_mm256_or_si256(s0, s1), _mm256_or_si256(s2, s3));
        let lo128 = _mm_or_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
        let hi64 = _mm_unpackhi_epi64(lo128, lo128);
        _mm_cvtsi128_si64(_mm_or_si128(lo128, hi64)) as u64
    };
    UFix192([pick(&tab.l0), pick(&tab.l1), pick(&tab.l2), ct_is_zero_u64(idx)])
}

/// Constant-time 16-entry scalar table selection fallback.
#[inline]
fn ct_lookup_exp16_scalar(tab: &ExpTable16, idx: u64) -> UFix192 {
    let mut a0 = 0u64;
    let mut a1 = 0u64;
    let mut a2 = 0u64;
    let mut i = 1usize;
    while i < 16 {
        let m = 0u64.wrapping_sub(ct_is_zero_u64((i as u64) ^ idx));
        a0 |= tab.l0[i] & m;
        a1 |= tab.l1[i] & m;
        a2 |= tab.l2[i] & m;
        i += 1;
    }
    UFix192([a0, a1, a2, ct_is_zero_u64(idx)])
}

/// Constant-time 32-entry scalar table selection fallback.
#[inline]
fn ct_lookup_exp32_scalar(tab: &ExpTable32, idx: u64) -> UFix192 {
    let mut a0 = 0u64;
    let mut a1 = 0u64;
    let mut a2 = 0u64;
    let mut i = 1usize;
    while i < 32 {
        let m = 0u64.wrapping_sub(ct_is_zero_u64((i as u64) ^ idx));
        a0 |= tab.l0[i] & m;
        a1 |= tab.l1[i] & m;
        a2 |= tab.l2[i] & m;
        i += 1;
    }
    UFix192([a0, a1, a2, ct_is_zero_u64(idx)])
}

/// Constant-time 16-entry table selection (AVX-512, AVX2, or branchless scalar scan).
#[inline]
fn ct_lookup_exp16(tab: &ExpTable16, idx: u64) -> UFix192 {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx512_allowed() {
        // SAFETY: AVX-512F support was verified above, and `ExpTable16` is 64-byte aligned.
        return unsafe { ct_lookup_exp16_avx512(tab, idx) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: AVX2 support was verified above, and `ExpTable16` is 64-byte aligned.
        return unsafe { ct_lookup_exp16_avx2(tab, idx) };
    }
    ct_lookup_exp16_scalar(tab, idx)
}

/// Constant-time 32-entry table selection (AVX-512, AVX2, or branchless scalar scan).
#[inline]
fn ct_lookup_exp32(tab: &ExpTable32, idx: u64) -> UFix192 {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx512_allowed() {
        // SAFETY: AVX-512F support was verified above, and `ExpTable32` is 64-byte aligned.
        return unsafe { ct_lookup_exp32_avx512(tab, idx) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: AVX2 support was verified above, and `ExpTable32` is 64-byte aligned.
        return unsafe { ct_lookup_exp32_avx2(tab, idx) };
    }
    ct_lookup_exp32_scalar(tab, idx)
}

/// Exact `floor(a * b / 2^128)` for two `Q0.128` unsigned fractions (4 `u64` multiplies).
#[inline(always)]
fn mul_u128_hi(a: u128, b: u128) -> u128 {
    let a0 = a as u64 as u128;
    let a1 = (a >> 64) as u64 as u128;
    let b0 = b as u64 as u128;
    let b1 = (b >> 64) as u64 as u128;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 64) + (p01 as u64 as u128) + (p10 as u64 as u128);
    p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64)
}

/// Exact `floor(a^2 / 2^128)` for a `Q0.128` unsigned fraction (3 `u64` multiplies).
#[inline(always)]
fn sqr_u128_hi(a: u128) -> u128 {
    let a0 = a as u64 as u128;
    let a1 = (a >> 64) as u64 as u128;
    let p00 = a0 * a0;
    let p01 = a0 * a1;
    let p11 = a1 * a1;
    let mid = (p00 >> 64) + ((p01 as u64 as u128) << 1);
    p11 + ((p01 >> 64) << 1) + (mid >> 64)
}

/// SoA layout of `HALF_GAUSS_CDT_U192` for AVX-512 parallel 16-threshold CDT comparison.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct HalfGaussCdtSoA {
    t0: [u64; HALF_GAUSS_MAX_K],
    t1: [u64; HALF_GAUSS_MAX_K],
    t2: [u64; HALF_GAUSS_MAX_K],
}

#[cfg(target_arch = "x86_64")]
const fn build_half_gauss_cdt_soa() -> HalfGaussCdtSoA {
    let mut t0 = [0u64; HALF_GAUSS_MAX_K];
    let mut t1 = [0u64; HALF_GAUSS_MAX_K];
    let mut t2 = [0u64; HALF_GAUSS_MAX_K];
    let mut i = 0;
    while i < HALF_GAUSS_MAX_K {
        t0[i] = HALF_GAUSS_CDT_U192[i][0];
        t1[i] = HALF_GAUSS_CDT_U192[i][1];
        t2[i] = HALF_GAUSS_CDT_U192[i][2];
        i += 1;
    }
    HalfGaussCdtSoA { t0, t1, t2 }
}

#[cfg(target_arch = "x86_64")]
const HALF_GAUSS_CDT_SOA: HalfGaussCdtSoA = build_half_gauss_cdt_soa();

/// `round(2^192 / k)` for `k = 2..=12`, used by the alternating Taylor Horner series for `exp(-r)`.
const INV_K_U192: [[u64; 3]; 11] = [
    [0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x8000_0000_0000_0000], // 1/2
    [0x5555_5555_5555_5555, 0x5555_5555_5555_5555, 0x5555_5555_5555_5555], // 1/3
    [0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x4000_0000_0000_0000], // 1/4
    [0x3333_3333_3333_3333, 0x3333_3333_3333_3333, 0x3333_3333_3333_3333], // 1/5
    [0xaaaa_aaaa_aaaa_aaab, 0xaaaa_aaaa_aaaa_aaaa, 0x2aaa_aaaa_aaaa_aaaa], // 1/6
    [0x9249_2492_4924_9249, 0x4924_9249_2492_4924, 0x2492_4924_9249_2492], // 1/7
    [0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x2000_0000_0000_0000], // 1/8
    [0x71c7_1c71_c71c_71c7, 0xc71c_71c7_1c71_c71c, 0x1c71_c71c_71c7_1c71], // 1/9
    [0x9999_9999_9999_999a, 0x9999_9999_9999_9999, 0x1999_9999_9999_9999], // 1/10
    [0x45d1_745d_1745_d174, 0x745d_1745_d174_5d17, 0x1745_d174_5d17_45d1], // 1/11
    [0x5555_5555_5555_5555, 0x5555_5555_5555_5555, 0x1555_5555_5555_5555], // 1/12
];

/// `round(ln(2) * 2^192)`.
const LN2_FRAC_U192: [u64; 3] = [
    0x40f3_4326_7298_b62e,
    0xc9e3_b398_03f2_f6af,
    0xb172_17f7_d1cf_79ab,
];

/// Cumulative distribution table for the half-Gaussian `Pr[K = k] = exp(-k^2 / 2) / Z`
/// over `k in 0..=16`, storing `round(2^192 * Pr[K <= k])` for `k = 0..16`.
/// For `k >= 17`, `Pr[K >= 17] = 1.001e-63 < 2^-209.2`.
const HALF_GAUSS_CDT_U192: [[u64; 3]; HALF_GAUSS_MAX_K] = [
    [0xa90d_8b16_3a70_13a0, 0xd402_41fe_3d85_03e0, 0x9202_5b19_482c_e72b], // k <= 0
    [0xf683_a406_3782_19ad, 0xd55d_4ff9_ab84_2149, 0xea91_7985_47a0_ef93], // k <= 1
    [0x38e0_3915_98c1_226d, 0xeaba_b39c_56d4_19be, 0xfe54_15c6_e9da_4bae], // k <= 2
    [0x5527_786a_3cee_4bef, 0xd937_bd03_927c_2f09, 0xfff3_5233_1990_8c11], // k <= 3
    [0xd9e2_4cd1_2330_590e, 0x488c_43f4_219a_48e8, 0xffff_dc31_b8ef_5942], // k <= 4
    [0xec37_a2ab_a678_cdd3, 0xf06d_574f_25e2_6ea2, 0xffff_ffda_a2d7_2344], // k <= 5
    [0x7d2e_bf8f_a020_4b66, 0x272e_3924_79b0_e3d6, 0xffff_ffff_f1a2_0da4], // k <= 6
    [0xd18e_ea62_a41c_ce88, 0x4ac9_d6ef_1966_7473, 0xffff_ffff_fffd_f76c], // k <= 7
    [0xe37c_d09a_5f8a_1551, 0xe341_e1b0_f476_4936, 0xffff_ffff_ffff_ffe4], // k <= 8
    [0xa89d_c75e_2c0b_f374, 0xff7b_01de_dd7a_579c, 0xffff_ffff_ffff_ffff], // k <= 9
    [0x64e7_b694_974e_5608, 0xffff_ff10_0072_148c, 0xffff_ffff_ffff_ffff], // k <= 10
    [0xa129_8487_82cf_ed84, 0xffff_ffff_ff60_ab69, 0xffff_ffff_ffff_ffff], // k <= 11
    [0x163a_a7df_b77b_6058, 0xffff_ffff_ffff_ffd9, 0xffff_ffff_ffff_ffff], // k <= 12
    [0xfffc_80f6_bc17_ffff, 0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff], // k <= 13
    [0xffff_ffff_e26a_9bf5, 0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff], // k <= 14
    [0xffff_ffff_ffff_ffa4, 0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff], // k <= 15
];

// ============================================================================
// Secret-material zeroization helpers (dependency-free volatile writes)
// ============================================================================

/// Overwrite a secret byte buffer with zeros using volatile stores and a compiler fence.
#[inline]
pub fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf {
        unsafe {
            core::ptr::write_volatile(b, 0);
        }
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Overwrite a slice of signed `i16` ring polynomials (e.g. `r_cam` or CRT blinding vectors)
/// with zeros using volatile stores and a compiler fence.
#[inline]
pub fn zeroize_i16_polys(polys: &mut [[i16; D]]) {
    for poly in polys {
        for coeff in poly {
            unsafe {
                core::ptr::write_volatile(coeff, 0);
            }
        }
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Overwrite a slice of signed `i32` ring polynomials with zeros using volatile stores and a
/// compiler fence.
#[inline]
pub fn zeroize_i32_polys(polys: &mut [[i32; D]]) {
    for poly in polys {
        for coeff in poly {
            unsafe {
                core::ptr::write_volatile(coeff, 0);
            }
        }
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

// ============================================================================
// Randomness sources: OS randomness (/dev/urandom) and deterministic SHAKE256
// ============================================================================

thread_local! {
    static URANDOM: RefCell<Option<File>> = const { RefCell::new(None) };
}

/// Fill `dst` with cryptographically strong randomness from the OS (`/dev/urandom`).
///
/// Panics if `/dev/urandom` cannot be opened or read.
pub fn os_random_bytes(dst: &mut [u8]) {
    if dst.is_empty() {
        return;
    }
    URANDOM.with(|cell| {
        let mut guard = cell.borrow_mut();
        let file = guard.get_or_insert_with(|| {
            File::open("/dev/urandom").expect("failed to open /dev/urandom")
        });
        file.read_exact(dst)
            .expect("failed to read randomness from /dev/urandom");
    });
}

/// Cryptographic randomness source interface for zero-knowledge sampling.
pub trait ZkRng {
    /// Fill `dst` with uniformly distributed random bytes.
    fn fill_bytes(&mut self, dst: &mut [u8]);

    /// Draw a uniform little-endian `u64`.
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut buf = [0u8; 8];
        self.fill_bytes(&mut buf);
        u64::from_le_bytes(buf)
    }

    /// Draw a uniform little-endian `u32`.
    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut buf = [0u8; 4];
        self.fill_bytes(&mut buf);
        u32::from_le_bytes(buf)
    }

    /// Draw a uniform 192-bit integer as three little-endian `u64` limbs.
    #[inline]
    fn next_u192(&mut self) -> [u64; 3] {
        let mut buf = [0u8; 24];
        self.fill_bytes(&mut buf);
        [
            u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        ]
    }
}

/// Production OS randomness source backed directly by `/dev/urandom`.
///
/// For high-throughput sampling loops in production, prefer seeding [`Shake256Rng::from_os_entropy`]
/// with 64 bytes of OS randomness to avoid per-sample syscall overhead while preserving 512-bit
/// secret-seed entropy.
#[derive(Clone, Copy, Debug, Default)]
pub struct OsRng;

impl OsRng {
    /// Construct an OS randomness handle.
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl ZkRng for OsRng {
    #[inline]
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        os_random_bytes(dst);
    }
}

/// SHAKE256-backed CSPRNG with an internal 136-byte rate buffer.
///
/// Use [`Shake256Rng::from_seed`] with a 64-byte (512-bit) seed for reproducible deterministic
/// tests and [`Shake256Rng::from_os_entropy`] for production zero-knowledge proving.
#[derive(Clone)]
pub struct Shake256Rng {
    xof: Shake256,
    buf: [u8; SHAKE256_RATE],
    pos: usize,
}

impl Shake256Rng {
    /// Create a SHAKE256 randomness stream from a domain tag and a 64-byte (512-bit) secret seed.
    pub fn from_seed(domain: &[u8], seed: &[u8; SECRET_SEED_BYTES]) -> Self {
        let mut xof = Shake256::new();
        xof.absorb(ZK_RNG_DOMAIN_PREFIX);
        xof.absorb(&(domain.len() as u64).to_le_bytes());
        xof.absorb(domain);
        xof.absorb(&(SECRET_SEED_BYTES as u64).to_le_bytes());
        xof.absorb(seed);
        Self::from_shake256(xof)
    }

    /// Create a counter-indexed SHAKE256 randomness stream from a domain tag, a 64-byte (512-bit)
    /// secret seed, and a 64-bit stream counter (for independent parallel rejection attempts).
    pub fn from_seed_with_counter(
        domain: &[u8],
        seed: &[u8; SECRET_SEED_BYTES],
        counter: u64,
    ) -> Self {
        let mut xof = Shake256::new();
        xof.absorb(ZK_RNG_CTR_DOMAIN_PREFIX);
        xof.absorb(&(domain.len() as u64).to_le_bytes());
        xof.absorb(domain);
        xof.absorb(&(SECRET_SEED_BYTES as u64).to_le_bytes());
        xof.absorb(seed);
        xof.absorb(&counter.to_le_bytes());
        Self::from_shake256(xof)
    }

    /// Create a production SHAKE256 CSPRNG freshly seeded with 64 bytes (512 bits) from
    /// `/dev/urandom` under the given domain tag. The temporary OS seed buffer is zeroized
    /// immediately after absorption.
    pub fn from_os_entropy(domain: &[u8]) -> Self {
        let mut seed = [0u8; SECRET_SEED_BYTES];
        os_random_bytes(&mut seed);
        let rng = Self::from_seed(domain, &seed);
        zeroize_bytes(&mut seed);
        rng
    }

    /// Explicitly overwrite the internal Keccak sponge state and 136-byte rate buffer.
    pub fn zeroize(&mut self) {
        self.xof.zeroize();
        zeroize_bytes(&mut self.buf);
        self.pos = SHAKE256_RATE;
    }

    /// Wrap an already-absorbed `Shake256` sponge directly (preserving its exact XOF stream).
    ///
    /// Callers deriving secret randomness must absorb a domain-separated 64-byte secret seed.
    pub fn from_shake256(xof: Shake256) -> Self {
        Self {
            xof,
            buf: [0u8; SHAKE256_RATE],
            pos: SHAKE256_RATE,
        }
    }

    #[inline]
    fn refill(&mut self) {
        self.xof.squeeze(&mut self.buf);
        self.pos = 0;
    }
}

impl Drop for Shake256Rng {
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Deterministically expand a non-empty test seed pattern to a 64-byte secret seed by repeating
/// its bytes cyclically.
#[cfg(test)]
pub(crate) fn test_seed(pattern: &[u8]) -> [u8; SECRET_SEED_BYTES] {
    assert!(!pattern.is_empty(), "test seed pattern must be non-empty");
    let mut out = [0u8; SECRET_SEED_BYTES];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = pattern[i % pattern.len()];
    }
    out
}

impl ZkRng for Shake256Rng {
    #[inline]
    fn fill_bytes(&mut self, mut dst: &mut [u8]) {
        while !dst.is_empty() {
            if self.pos == SHAKE256_RATE {
                if dst.len() >= SHAKE256_RATE {
                    let (chunk, rest) = dst.split_at_mut(SHAKE256_RATE);
                    self.xof.squeeze(chunk);
                    dst = rest;
                    continue;
                }
                self.refill();
            }
            let avail = SHAKE256_RATE - self.pos;
            let take = avail.min(dst.len());
            dst[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            dst = &mut dst[take..];
        }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        if self.pos + 8 <= SHAKE256_RATE {
            let p = self.pos;
            self.pos = p + 8;
            return u64::from_le_bytes(self.buf[p..p + 8].try_into().unwrap());
        }
        let mut buf = [0u8; 8];
        self.fill_bytes(&mut buf);
        u64::from_le_bytes(buf)
    }

    #[inline(always)]
    fn next_u192(&mut self) -> [u64; 3] {
        if self.pos + 24 <= SHAKE256_RATE {
            let p = self.pos;
            self.pos = p + 24;
            return [
                u64::from_le_bytes(self.buf[p..p + 8].try_into().unwrap()),
                u64::from_le_bytes(self.buf[p + 8..p + 16].try_into().unwrap()),
                u64::from_le_bytes(self.buf[p + 16..p + 24].try_into().unwrap()),
            ];
        }
        let mut buf = [0u8; 24];
        self.fill_bytes(&mut buf);
        [
            u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        ]
    }
}

// ============================================================================
// Constant-time multi-limb helpers and Q64.192 fixed-point arithmetic (UFix192)
// ============================================================================

/// Branchless multi-limb `<` comparison returning `1u64` if `a < b` else `0u64`.
#[inline(always)]
fn ct_lt_limbs<const N: usize>(a: &[u64; N], b: &[u64; N]) -> u64 {
    let mut borrow = 0u64;
    let mut i = 0;
    while i < N {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (_, b2) = d1.overflowing_sub(borrow);
        borrow = (b1 as u64) | (b2 as u64);
        i += 1;
    }
    borrow
}

/// Branchless 192-bit `>=` comparison returning `1u64` if `a >= b` else `0u64`.
#[inline(always)]
fn ct_ge_u192(a: &[u64; 3], b: &[u64; 3]) -> u64 {
    1u64 ^ ct_lt_limbs(a, b)
}

/// Branchless check `a == 0` for `u64`, returning `1u64` if zero else `0u64`.
#[inline(always)]
fn ct_is_zero_u64(x: u64) -> u64 {
    let nz = (x | x.wrapping_neg()) >> 63;
    1u64 ^ nz
}

/// Branchless check `a == 0` for `u128`, returning `1u64` if zero else `0u64`.
#[inline(always)]
fn ct_is_zero_u128(x: u128) -> u64 {
    ct_is_zero_u64((x as u64) | ((x >> 64) as u64))
}

/// Branchless check `a < b` for `u128`, returning `1u64` if `a < b` else `0u64`.
#[inline(always)]
fn ct_lt_u128(a: u128, b: u128) -> u64 {
    let (_, borrow) = a.overflowing_sub(b);
    borrow as u64
}

/// Exact unsigned `Q64.192` fixed-point number stored as four little-endian `u64` limbs.
///
/// The represented real value is `(limbs[0] + limbs[1]*2^64 + limbs[2]*2^128 + limbs[3]*2^192) / 2^192`,
/// giving a 64-bit integer part (`limbs[3]`) and 192 fractional bits (`limbs[0..3]`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct UFix192(pub [u64; 4]);

impl UFix192 {
    /// Exact `0`.
    pub const ZERO: Self = Self([0, 0, 0, 0]);
    /// Exact `1`.
    pub const ONE: Self = Self([0, 0, 0, 1]);
    /// `ln(2)` rounded to the nearest `2^-192`.
    pub const LN2: Self = Self([LN2_FRAC_U192[0], LN2_FRAC_U192[1], LN2_FRAC_U192[2], 0]);

    /// Construct an exact integer value `n`.
    #[inline]
    pub const fn from_u64(n: u64) -> Self {
        Self([0, 0, 0, n])
    }

    /// Construct a fractional value in `[0, 1)` from raw 192-bit fractional limbs.
    #[inline]
    pub const fn from_frac_u192(frac: [u64; 3]) -> Self {
        Self([frac[0], frac[1], frac[2], 0])
    }

    /// Construct `floor(num * 2^192 / den)` from an exact non-negative rational `num / den`.
    ///
    /// Panics if `den == 0` or `num / den >= 2^64`.
    pub fn from_ratio(num: u128, den: u128) -> Self {
        assert!(den > 0, "UFix192::from_ratio denominator must be nonzero");
        let (val, overflow) = div_u130_by_u128_to_ufix192(num, 0, den);
        assert!(!overflow, "UFix192::from_ratio integer part exceeds u64::MAX");
        val
    }

    /// Compute `ln(num / den)` to >= 190 fractional bits using pure integer arithmetic
    /// (zero floating-point). Requires `den > 0` and `num >= den`.
    pub fn ln_ratio(num: u128, den: u128) -> Self {
        assert!(den > 0, "UFix192::ln_ratio denominator must be nonzero");
        assert!(num >= den, "UFix192::ln_ratio requires num >= den (ln >= 0)");
        if num == den {
            return Self::ZERO;
        }

        // Find integer e in 0..=127 such that 2^e * den <= num < 2^(e+1) * den.
        // Because bit_len(den) + e <= bit_len(num) <= 128, `den << e` never overflows u128.
        let bits_num = 128 - num.leading_zeros();
        let bits_den = 128 - den.leading_zeros();
        let mut e = bits_num - bits_den;
        if (den << e) > num {
            e -= 1;
        }
        let den_scaled = den << e;
        let (mut m, ov) = div_u130_by_u128_to_ufix192(num, 0, den_scaled);
        debug_assert!(!ov && m.0[3] == 1);

        // Reduce m from [1, 2) into [2/3, 4/3] so |t| = |m - 1| / (m + 1) <= 1/5.
        const FOUR_THIRDS: UFix192 =
            UFix192([0x5555_5555_5555_5555, 0x5555_5555_5555_5555, 0x5555_5555_5555_5555, 1]);
        if ct_lt_limbs(&FOUR_THIRDS.0, &m.0) != 0 {
            m = m.shr1();
            e += 1;
        }

        let m_lt_one = m.0[3] == 0;
        let diff = if m_lt_one {
            Self::ONE.wrapping_sub(m)
        } else {
            m.wrapping_sub(Self::ONE)
        };
        let sum = m.wrapping_add(Self::ONE);
        let t = div_ufix192_lt_one(diff, sum);
        let t2 = t.mul_unit(t);

        // ln(m) = +- 2 * sum_{k=0}^{44} t^(2k+1) / (2k + 1).
        // At |t| <= 1/5, t^91 / 91 < 2^-217 << 2^-192.
        let mut acc = Self::ZERO;
        let mut pow = t;
        for k in 0u64..45 {
            let term = pow.div_small_u64(2 * k + 1);
            acc = acc.wrapping_add(term);
            pow = pow.mul_unit(t2);
        }
        let ln_m_abs = acc.shl1();
        let e_ln2 = Self::LN2.mul_small_u64(e as u64);
        if m_lt_one {
            e_ln2.wrapping_sub(ln_m_abs)
        } else {
            e_ln2.wrapping_add(ln_m_abs)
        }
    }

    /// Branchless selection: returns `if_true` when `choice == 1`, `if_false` when `choice == 0`.
    #[inline(always)]
    pub fn ct_select(if_false: Self, if_true: Self, choice: u64) -> Self {
        let mask = 0u64.wrapping_sub(choice & 1);
        Self([
            (if_false.0[0] & !mask) | (if_true.0[0] & mask),
            (if_false.0[1] & !mask) | (if_true.0[1] & mask),
            (if_false.0[2] & !mask) | (if_true.0[2] & mask),
            (if_false.0[3] & !mask) | (if_true.0[3] & mask),
        ])
    }

    /// Branchless `<` comparison returning `1` if `self < rhs` else `0`.
    #[inline(always)]
    pub fn ct_lt(self, rhs: Self) -> u64 {
        ct_lt_limbs(&self.0, &rhs.0)
    }

    /// Branchless `<=` comparison returning `1` if `self <= rhs` else `0`.
    #[inline(always)]
    pub fn ct_le(self, rhs: Self) -> u64 {
        1u64 ^ ct_lt_limbs(&rhs.0, &self.0)
    }

    /// Wrapping addition modulo `2^256`.
    #[inline(always)]
    pub fn wrapping_add(self, rhs: Self) -> Self {
        let mut out = [0u64; 4];
        let mut carry = 0u64;
        for i in 0..4 {
            let (s1, c1) = self.0[i].overflowing_add(rhs.0[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            out[i] = s2;
            carry = (c1 as u64) | (c2 as u64);
        }
        Self(out)
    }

    /// Wrapping subtraction modulo `2^256`.
    #[inline(always)]
    pub fn wrapping_sub(self, rhs: Self) -> Self {
        let mut out = [0u64; 4];
        let mut borrow = 0u64;
        for i in 0..4 {
            let (d1, b1) = self.0[i].overflowing_sub(rhs.0[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out[i] = d2;
            borrow = (b1 as u64) | (b2 as u64);
        }
        Self(out)
    }

    /// Shift right by 1 bit (divide by 2).
    #[inline(always)]
    fn shr1(self) -> Self {
        Self([
            (self.0[0] >> 1) | (self.0[1] << 63),
            (self.0[1] >> 1) | (self.0[2] << 63),
            (self.0[2] >> 1) | (self.0[3] << 63),
            self.0[3] >> 1,
        ])
    }

    /// Shift left by 1 bit (multiply by 2).
    #[inline(always)]
    fn shl1(self) -> Self {
        Self([
            self.0[0] << 1,
            (self.0[1] << 1) | (self.0[0] >> 63),
            (self.0[2] << 1) | (self.0[1] >> 63),
            (self.0[3] << 1) | (self.0[2] >> 63),
        ])
    }

    /// Multiply by a small integer `k` (`self * k < 2^64`).
    #[inline(always)]
    fn mul_small_u64(self, k: u64) -> Self {
        let ku = k as u128;
        let p0 = (self.0[0] as u128) * ku;
        let p1 = (self.0[1] as u128) * ku + (p0 >> 64);
        let p2 = (self.0[2] as u128) * ku + (p1 >> 64);
        let p3 = (self.0[3] as u128) * ku + (p2 >> 64);
        Self([p0 as u64, p1 as u64, p2 as u64, p3 as u64])
    }

    /// Divide by a nonzero `u64` (used only in non-CT parameter setup `ln_ratio`).
    fn div_small_u64(self, d: u64) -> Self {
        let du = d as u128;
        let mut rem = 0u128;
        let mut out = [0u64; 4];
        for i in (0..4).rev() {
            let cur = (rem << 64) | (self.0[i] as u128);
            out[i] = (cur / du) as u64;
            rem = cur % du;
        }
        Self(out)
    }

    /// Constant-time multiplication of two values in `[0, 1]` (`limbs[3] in {0, 1}` with
    /// `limbs[3] == 1 => limbs[0..3] == 0`), rounded to nearest `2^-192`.
    #[inline(always)]
    pub fn mul_unit(self, rhs: Self) -> Self {
        let a0 = self.0[0] as u128;
        let a1 = self.0[1] as u128;
        let a2 = self.0[2] as u128;
        let b0 = rhs.0[0] as u128;
        let b1 = rhs.0[1] as u128;
        let b2 = rhs.0[2] as u128;

        // Row 0: a0 * (b0, b1, b2)
        let p00 = a0 * b0;
        let p01 = a0 * b1 + (p00 >> 64);
        let p02 = a0 * b2 + (p01 >> 64);
        let r1 = p01 as u64 as u128;
        let r2 = p02 as u64 as u128;
        let r3 = p02 >> 64;

        // Row 1: a1 * (b0, b1, b2)
        let q10 = a1 * b0 + r1;
        let q11 = a1 * b1 + r2 + (q10 >> 64);
        let q12 = a1 * b2 + r3 + (q11 >> 64);
        let s2 = q11 as u64 as u128;
        let s3 = q12 as u64 as u128;
        let s4 = q12 >> 64;

        // Row 2: a2 * (b0, b1, b2)
        let t20 = a2 * b0 + s2;
        let t21 = a2 * b1 + s3 + (t20 >> 64);
        let t22 = a2 * b2 + s4 + (t21 >> 64);

        let p2 = t20 as u64;
        let p3 = t21 as u64;
        let p4 = t22 as u64;
        let p5 = (t22 >> 64) as u64;

        let round_bit = p2 >> 63;
        let (q0, c0) = p3.overflowing_add(round_bit);
        let (q1, c1) = p4.overflowing_add(c0 as u64);
        let q2 = p5.wrapping_add(c1 as u64);

        let a_one = 0u64.wrapping_sub(self.0[3]);
        let b_one = 0u64.wrapping_sub(rhs.0[3]);
        Self([
            q0 | (a_one & rhs.0[0]) | (b_one & self.0[0]),
            q1 | (a_one & rhs.0[1]) | (b_one & self.0[1]),
            q2 | (a_one & rhs.0[2]) | (b_one & self.0[2]),
            self.0[3] & rhs.0[3],
        ])
    }

    /// Constant-time squaring of a strictly fractional value in `[0, 1)` (`limbs[3] == 0`),
    /// rounded to nearest `2^-192` using 6 `u64` multiplies.
    #[inline(always)]
    fn sqr_frac(self) -> Self {
        debug_assert!(self.0[3] == 0);
        let a0 = self.0[0] as u128;
        let a1 = self.0[1] as u128;
        let a2 = self.0[2] as u128;

        let p00 = a0 * a0;
        let p01 = a0 * a1;
        let p02 = a0 * a2;
        let p11 = a1 * a1;
        let p12 = a1 * a2;
        let p22 = a2 * a2;

        let c1_sum = (p00 >> 64) + ((p01 as u64 as u128) << 1);
        let c2 = ((p01 >> 64) << 1) + (c1_sum >> 64);

        let col2_lo = (c2 as u64 as u128) + ((p02 as u64 as u128) << 1) + (p11 as u64 as u128);
        let p2 = col2_lo as u64;
        let c3 = (c2 >> 64) + ((p02 >> 64) << 1) + (p11 >> 64) + (col2_lo >> 64);

        let col3_lo = (c3 as u64 as u128) + ((p12 as u64 as u128) << 1);
        let p3 = col3_lo as u64;
        let c4 = (c3 >> 64) + ((p12 >> 64) << 1) + (col3_lo >> 64);

        let col45 = p22 + c4;
        let p4 = col45 as u64;
        let p5 = (col45 >> 64) as u64;

        let round_bit = p2 >> 63;
        let (q0, k0) = p3.overflowing_add(round_bit);
        let (q1, k1) = p4.overflowing_add(k0 as u64);
        let q2 = p5.wrapping_add(k1 as u64);
        Self([q0, q1, q2, 0])
    }

    /// Constant-time multiplication of two strictly fractional values in `[0, 1)`
    /// (`limbs[3] == 0`), rounded to nearest `2^-192`.
    #[inline(always)]
    fn mul_frac(self, rhs: Self) -> Self {
        debug_assert!(self.0[3] == 0 && rhs.0[3] == 0);
        let a0 = self.0[0] as u128;
        let a1 = self.0[1] as u128;
        let a2 = self.0[2] as u128;
        let b0 = rhs.0[0] as u128;
        let b1 = rhs.0[1] as u128;
        let b2 = rhs.0[2] as u128;

        let p00 = a0 * b0;
        let p01 = a0 * b1 + (p00 >> 64);
        let p02 = a0 * b2 + (p01 >> 64);
        let r1 = p01 as u64 as u128;
        let r2 = p02 as u64 as u128;
        let r3 = p02 >> 64;

        let q10 = a1 * b0 + r1;
        let q11 = a1 * b1 + r2 + (q10 >> 64);
        let q12 = a1 * b2 + r3 + (q11 >> 64);
        let s2 = q11 as u64 as u128;
        let s3 = q12 as u64 as u128;
        let s4 = q12 >> 64;

        let t20 = a2 * b0 + s2;
        let t21 = a2 * b1 + s3 + (t20 >> 64);
        let t22 = a2 * b2 + s4 + (t21 >> 64);

        let p2 = t20 as u64;
        let p3 = t21 as u64;
        let p4 = t22 as u64;
        let p5 = (t22 >> 64) as u64;

        let round_bit = p2 >> 63;
        let (q0, c0) = p3.overflowing_add(round_bit);
        let (q1, c1) = p4.overflowing_add(c0 as u64);
        let q2 = p5.wrapping_add(c1 as u64);
        Self([q0, q1, q2, 0])
    }

    /// Constant-time evaluation of `exp(-r)` for `r in [0, 2^-16)` with error `< 2^-190`.
    ///
    /// Uses Estrin factorization `(1 - r) + (r^2/2 - r^3/6) + (r^4/24)*(1 - d5)` with `r_s = r * 2^16`
    /// in `Q0.128` for the `k = 4..=10` tail, exposing instruction-level parallelism while cutting
    /// full 192-bit multiplications from 5 serial steps to 2 parallel levels.
    #[inline(always)]
    fn exp_neg_small_r16(r: Self) -> Self {
        const INV6_FIX: UFix192 = UFix192::from_frac_u192(INV_K_U192[4]); // 1/6
        const INV5_U128: u128 = u128::MAX / 5;
        const INV24_U128: u128 = u128::MAX / 24 + 1;
        const INV30_U128: u128 = u128::MAX / 30 + 1;
        const INV210_U128: u128 = u128::MAX / 210;
        const INV1680_U64: u64 = u64::MAX / 1680;
        const INV15120_U64: u64 = u64::MAX / 15120;
        const INV151200_U64: u64 = u64::MAX / 151200;

        // Branch A (full 192-bit): r^2 / 2 - r^3 / 6.
        let r2 = r.sqr_frac();
        let r_div6 = r.mul_frac(INV6_FIX);
        let r3_div6 = r2.mul_frac(r_div6);
        let term23 = r2.shr1().wrapping_sub(r3_div6);

        // Branch B (scaled r_s = r * 2^16 in Q0.128): (r^4 / 24) * (1 - d5), shifted by 2^-64
        // into the low 128 fractional bits of UFix192 (LSB = 2^-192).
        let rs_hi = (r.0[2] << 16) | (r.0[1] >> 48);
        let rs_lo = (r.0[1] << 16) | (r.0[0] >> 48);
        let r_s128 = ((rs_hi as u128) << 64) | (rs_lo as u128);
        let r_s2 = sqr_u128_hi(r_s128);
        let r_s4 = sqr_u128_hi(r_s2);
        let rs4_div24 = mul_u128_hi(r_s4, INV24_U128);

        let r_s3 = mul_u128_hi(r_s2, r_s128);
        let r_s4_hi = (r_s4 >> 64) as u64;
        let r_s5_hi = (((r_s4_hi as u128) * (rs_hi as u128)) >> 64) as u64;
        let r_s6_hi = (((r_s5_hi as u128) * (rs_hi as u128)) >> 64) as u64;

        let t5 = mul_u128_hi(r_s128, INV5_U128) >> 16;
        let t6 = mul_u128_hi(r_s2, INV30_U128) >> 32;
        let t7 = mul_u128_hi(r_s3, INV210_U128) >> 48;
        let t8 = ((r_s4_hi as u128) * (INV1680_U64 as u128)) >> 64;
        let t9 = ((r_s5_hi as u128) * (INV15120_U64 as u128)) >> 80;
        let t10 = ((r_s6_hi as u128) * (INV151200_U64 as u128)) >> 96;
        let d5 = (t5.wrapping_sub(t6))
            .wrapping_add(t7.wrapping_sub(t8))
            .wrapping_add(t9.wrapping_sub(t10));
        let term4_10_u128 = rs4_div24.wrapping_sub(mul_u128_hi(rs4_div24, d5));
        let term4_10 = Self([term4_10_u128 as u64, (term4_10_u128 >> 64) as u64, 0, 0]);

        Self::ONE.wrapping_sub(r).wrapping_add(term23).wrapping_add(term4_10)
    }

    /// AVX-512 inlined constant-time evaluation of `exp(-self)` for `self < 32`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn exp_neg_lt32_avx512(self) -> Self {
        debug_assert!(self.0[3] < 32);
        let r = Self([self.0[0], self.0[1], self.0[2] & 0x0000_FFFF_FFFF_FFFF, 0]);
        let w2 = self.0[2];

        let t3 = ct_lookup_exp16_avx512(&EXP_TAB_FRAC_N3, (w2 >> 48) & 15);
        let t2 = ct_lookup_exp16_avx512(&EXP_TAB_FRAC_N2, (w2 >> 52) & 15);
        let t1 = ct_lookup_exp16_avx512(&EXP_TAB_FRAC_N1, (w2 >> 56) & 15);
        let t0 = ct_lookup_exp16_avx512(&EXP_TAB_FRAC_N0, (w2 >> 60) & 15);
        let ti = ct_lookup_exp32_avx512(&EXP_TAB_INT5, self.0[3] & 31);

        let p32 = t3.mul_unit(t2);
        let p10 = t1.mul_unit(t0);
        let exp_r = Self::exp_neg_small_r16(r);
        let p_frac = p32.mul_unit(p10);
        let p_ri = exp_r.mul_unit(ti);
        p_frac.mul_unit(p_ri)
    }

    /// AVX2 implementation of [`Self::exp_neg_lt32`] using constant-time YMM table lookups.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn exp_neg_lt32_avx2(self) -> Self {
        debug_assert!(self.0[3] < 32);
        let r = Self([self.0[0], self.0[1], self.0[2] & 0x0000_FFFF_FFFF_FFFF, 0]);
        let w2 = self.0[2];

        let t3 = ct_lookup_exp16_avx2(&EXP_TAB_FRAC_N3, (w2 >> 48) & 15);
        let t2 = ct_lookup_exp16_avx2(&EXP_TAB_FRAC_N2, (w2 >> 52) & 15);
        let t1 = ct_lookup_exp16_avx2(&EXP_TAB_FRAC_N1, (w2 >> 56) & 15);
        let t0 = ct_lookup_exp16_avx2(&EXP_TAB_FRAC_N0, (w2 >> 60) & 15);
        let ti = ct_lookup_exp32_avx2(&EXP_TAB_INT5, self.0[3] & 31);

        let p32 = t3.mul_unit(t2);
        let p10 = t1.mul_unit(t0);
        let exp_r = Self::exp_neg_small_r16(r);
        let p_frac = p32.mul_unit(p10);
        let p_ri = exp_r.mul_unit(ti);
        p_frac.mul_unit(p_ri)
    }

    /// Constant-time evaluation of `exp(-self)` for inputs guaranteed to satisfy `self < 32`
    /// (such as centered Karney discrete Gaussian exponents `t = k*x + x^2/2 <= 16.5 < 32`).
    #[inline]
    pub(crate) fn exp_neg_lt32(self) -> Self {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx512_allowed() {
            // SAFETY: AVX-512F support was verified above.
            return unsafe { self.exp_neg_lt32_avx512() };
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            // SAFETY: AVX2 support was verified above.
            return unsafe { self.exp_neg_lt32_avx2() };
        }
        debug_assert!(self.0[3] < 32);
        let r = Self([self.0[0], self.0[1], self.0[2] & 0x0000_FFFF_FFFF_FFFF, 0]);
        let w2 = self.0[2];

        let t3 = ct_lookup_exp16_scalar(&EXP_TAB_FRAC_N3, (w2 >> 48) & 15);
        let t2 = ct_lookup_exp16_scalar(&EXP_TAB_FRAC_N2, (w2 >> 52) & 15);
        let t1 = ct_lookup_exp16_scalar(&EXP_TAB_FRAC_N1, (w2 >> 56) & 15);
        let t0 = ct_lookup_exp16_scalar(&EXP_TAB_FRAC_N0, (w2 >> 60) & 15);
        let ti = ct_lookup_exp32_scalar(&EXP_TAB_INT5, self.0[3] & 31);

        let p32 = t3.mul_unit(t2);
        let p10 = t1.mul_unit(t0);
        let exp_r = Self::exp_neg_small_r16(r);
        let p_frac = p32.mul_unit(p10);
        let p_ri = exp_r.mul_unit(ti);
        p_frac.mul_unit(p_ri)
    }

    /// Constant-time evaluation of `exp(-self)` in `[0, 1]` with absolute error `< 2^-186`.
    pub fn exp_neg(self) -> Self {
        let int_part = self.0[3];
        let in_range = ct_is_zero_u64(int_part >> 8); // 1 iff int_part < 256

        let r = Self([self.0[0], self.0[1], self.0[2] & 0x0000_FFFF_FFFF_FFFF, 0]);
        let w2 = self.0[2];

        let t3 = ct_lookup_exp16(&EXP_TAB_FRAC_N3, (w2 >> 48) & 15);
        let t2 = ct_lookup_exp16(&EXP_TAB_FRAC_N2, (w2 >> 52) & 15);
        let t1 = ct_lookup_exp16(&EXP_TAB_FRAC_N1, (w2 >> 56) & 15);
        let t0 = ct_lookup_exp16(&EXP_TAB_FRAC_N0, (w2 >> 60) & 15);
        let ti = ct_lookup_exp32(&EXP_TAB_INT5, int_part & 31);

        let p32 = t3.mul_unit(t2);
        let p10 = t1.mul_unit(t0);
        let exp_r = Self::exp_neg_small_r16(r);
        let p_frac = p32.mul_unit(p10);
        let p_ri = exp_r.mul_unit(ti);
        let mut acc = p_frac.mul_unit(p_ri);

        // High integer bits 2^7, 2^6, 2^5.
        for idx in 0..3 {
            let shift = 7 - idx;
            let bit = (int_part >> shift) & 1;
            let prod = acc.mul_unit(Self::from_frac_u192(EXP_NEG_POW2_U192[idx]));
            acc = Self::ct_select(acc, prod, bit);
        }

        Self::ct_select(Self::ZERO, acc, in_range)
    }
}

/// Constant-time restoring binary long division of a 130-bit unsigned integer
/// `(num_hi << 128) | num_lo` (`num_hi <= 3`) by `den > 0`, returning
/// `(floor(num * 2^192 / den), overflow_ge_2_64)`.
fn div_u130_by_u128_to_ufix192(num_lo: u128, num_hi: u8, den: u128) -> (UFix192, bool) {
    let mut rem_lo = 0u128;
    let mut overflow = 0u64;

    // Helper closure performing one constant-time restoring step for next dividend bit `bit`.
    let step = |rem_lo: &mut u128, bit: u8| -> u64 {
        let rem_hi = (*rem_lo >> 127) as u8;
        *rem_lo = (*rem_lo << 1) | (bit as u128);
        let (sub_lo, borrow) = rem_lo.overflowing_sub(den);
        let ge = rem_hi | (!borrow as u8);
        let mask = 0u128.wrapping_sub(ge as u128);
        *rem_lo = (sub_lo & mask) | (*rem_lo & !mask);
        ge as u64
    };

    // High integer bits 129..=64 (overflow if any quotient bit is 1).
    for b in (0..2).rev() {
        overflow |= step(&mut rem_lo, (num_hi >> b) & 1);
    }
    for b in (64..128).rev() {
        overflow |= step(&mut rem_lo, ((num_lo >> b) & 1) as u8);
    }

    // Integer part q3 (bits 63..=0).
    let mut q3 = 0u64;
    for b in (0..64).rev() {
        q3 = (q3 << 1) | step(&mut rem_lo, ((num_lo >> b) & 1) as u8);
    }

    // 192 fractional bits q2, q1, q0.
    let mut q2 = 0u64;
    for _ in 0..64 {
        q2 = (q2 << 1) | step(&mut rem_lo, 0);
    }
    let mut q1 = 0u64;
    for _ in 0..64 {
        q1 = (q1 << 1) | step(&mut rem_lo, 0);
    }
    let mut q0 = 0u64;
    for _ in 0..64 {
        q0 = (q0 << 1) | step(&mut rem_lo, 0);
    }

    (UFix192([q0, q1, q2, q3]), overflow != 0)
}

/// Constant-time restoring binary long division of a 130-bit unsigned integer
/// `(num_hi << 128) | num_lo` (`num_hi <= 3`) by `den > 0`, returning the exact
/// unsigned `Q192.192` quotient in 6 little-endian `u64` limbs (`limbs[0..3]` fractional,
/// `limbs[3..6]` integer; never overflows because quotient < 2^130).
fn div_u130_by_u128_to_q192_192(num_lo: u128, num_hi: u8, den: u128) -> [u64; 6] {
    let mut rem_lo = 0u128;

    let step = |rem_lo: &mut u128, bit: u8| -> u64 {
        let rem_hi = (*rem_lo >> 127) as u8;
        *rem_lo = (*rem_lo << 1) | (bit as u128);
        let (sub_lo, borrow) = rem_lo.overflowing_sub(den);
        let ge = rem_hi | (!borrow as u8);
        let mask = 0u128.wrapping_sub(ge as u128);
        *rem_lo = (sub_lo & mask) | (*rem_lo & !mask);
        ge as u64
    };

    let mut q5 = 0u64;
    for b in (0..2).rev() {
        q5 = (q5 << 1) | step(&mut rem_lo, (num_hi >> b) & 1);
    }
    let mut q4 = 0u64;
    for b in (64..128).rev() {
        q4 = (q4 << 1) | step(&mut rem_lo, ((num_lo >> b) & 1) as u8);
    }
    let mut q3 = 0u64;
    for b in (0..64).rev() {
        q3 = (q3 << 1) | step(&mut rem_lo, ((num_lo >> b) & 1) as u8);
    }
    let mut q2 = 0u64;
    for _ in 0..64 {
        q2 = (q2 << 1) | step(&mut rem_lo, 0);
    }
    let mut q1 = 0u64;
    for _ in 0..64 {
        q1 = (q1 << 1) | step(&mut rem_lo, 0);
    }
    let mut q0 = 0u64;
    for _ in 0..64 {
        q0 = (q0 << 1) | step(&mut rem_lo, 0);
    }

    [q0, q1, q2, q3, q4, q5]
}

/// Divide `num < den` (both `UFix192`) to obtain `floor((num / den) * 2^192)` in `[0, 1)`.
/// Used only during non-CT parameter setup (`UFix192::ln_ratio`).
fn div_ufix192_lt_one(num: UFix192, den: UFix192) -> UFix192 {
    debug_assert!(ct_lt_limbs(&num.0, &den.0) != 0);
    let mut rem = num.0;
    let mut q = [0u64; 3];
    for limb_idx in (0..3).rev() {
        let mut word = 0u64;
        for _ in 0..64 {
            let rem_hi = rem[3] >> 63;
            rem = [
                rem[0] << 1,
                (rem[1] << 1) | (rem[0] >> 63),
                (rem[2] << 1) | (rem[1] >> 63),
                (rem[3] << 1) | (rem[2] >> 63),
            ];
            let ge = (rem_hi != 0) || (ct_lt_limbs(&rem, &den.0) == 0);
            if ge {
                let mut borrow = 0u64;
                for i in 0..4 {
                    let (d1, b1) = rem[i].overflowing_sub(den.0[i]);
                    let (d2, b2) = d1.overflowing_sub(borrow);
                    rem[i] = d2;
                    borrow = (b1 as u64) | (b2 as u64);
                }
            }
            word = (word << 1) | (ge as u64);
        }
        q[limb_idx] = word;
    }
    UFix192([q[0], q[1], q[2], 0])
}

/// Exact `floor(num * 2^256 / den)` for `0 < num < den` (used in `DiscreteGaussian::new` to
/// precompute `1 / sigma` to 256 fractional bits).
fn div_u128_lt_one_to_u256(num: u128, den: u128) -> [u64; 4] {
    debug_assert!(num < den && den > 0);
    let mut rem_lo = num;
    let mut out = [0u64; 4];
    for limb_idx in (0..4).rev() {
        let mut word = 0u64;
        for _ in 0..64 {
            let rem_hi = (rem_lo >> 127) as u8;
            rem_lo <<= 1;
            let (sub_lo, borrow) = rem_lo.overflowing_sub(den);
            let ge = rem_hi | (!borrow as u8);
            if ge != 0 {
                rem_lo = sub_lo;
            }
            word = (word << 1) | (ge as u64);
        }
        out[limb_idx] = word;
    }
    out
}

/// Exact 3x4 limb unsigned multiplication returning a 7-limb product (`[u64; 7]`).
#[inline]
fn mul_u192_u256(a: [u64; 3], b: [u64; 4]) -> [u64; 7] {
    let mut p = [0u64; 7];
    for i in 0..3 {
        let ai = a[i] as u128;
        let mut carry = 0u128;
        for j in 0..4 {
            let prod = ai * (b[j] as u128) + (p[i + j] as u128) + carry;
            p[i + j] = prod as u64;
            carry = prod >> 64;
        }
        p[i + 4] = carry as u64;
    }
    p
}

/// Constant-time negation of a 6-limb two's-complement integer when `neg == 1`.
#[inline(always)]
fn ct_cond_neg_6(v: [u64; 6], neg: u64) -> [u64; 6] {
    let mask = 0u64.wrapping_sub(neg & 1);
    let mut out = [0u64; 6];
    let mut carry = neg & 1;
    for i in 0..6 {
        let flipped = v[i] ^ mask;
        let (s, c) = flipped.overflowing_add(carry);
        out[i] = s;
        carry = c as u64;
    }
    out
}

/// Wrapping addition of two 6-limb integers.
#[inline(always)]
fn add_6(a: [u64; 6], b: [u64; 6]) -> [u64; 6] {
    let mut out = [0u64; 6];
    let mut carry = 0u64;
    for i in 0..6 {
        let (s1, c1) = a[i].overflowing_add(b[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        out[i] = s2;
        carry = (c1 as u64) | (c2 as u64);
    }
    out
}

// ============================================================================
// Exact Bernoulli samplers: B_{exp(-x)} and B_{1/cosh(x)} (constant-time)
// ============================================================================

/// Sample a Bernoulli random variable with probability `exp(-x)` for `x >= 0`.
///
/// Uses 192-bit fixed-point evaluation of `exp(-x)` (absolute error `< 2^-186`, well beyond the
/// 160-bit requirement) and one 192-bit uniform draw. Strictly constant-time with respect to `x`.
pub fn bernoulli_exp_160b(rng: &mut impl ZkRng, x: UFix192) -> bool {
    let q = x.exp_neg();
    let u = rng.next_u192();
    let u_fix = UFix192([u[0], u[1], u[2], 0]);
    u_fix.ct_lt(q) != 0
}

/// Sample a Bernoulli random variable with probability `1 / cosh(x) = 2 * exp(-x) / (1 + exp(-2x))`
/// for `x >= 0`.
///
/// Computes `q = exp(-x)` to 192 fractional bits and tests `u * (1 + q^2) < 2 * q * 2^192`
/// against a single 192-bit uniform `u`, achieving probability error `< 2^-184` in strictly
/// constant time (eliminating the `x`-dependent retry count of loop-based `1/cosh` samplers).
pub fn bernoulli_cosh_160b(rng: &mut impl ZkRng, x: UFix192) -> bool {
    let q = x.exp_neg();
    let q_sq = q.mul_unit(q);
    let denom = UFix192::ONE.wrapping_add(q_sq); // in [1, 2]
    let two_q = q.shl1(); // in [0, 2]
    let u = rng.next_u192();
    let lhs = mul_u192_u256(u, denom.0);
    let rhs = [0, 0, 0, two_q.0[0], two_q.0[1], two_q.0[2], two_q.0[3]];
    ct_lt_limbs(&lhs, &rhs) != 0
}

// ============================================================================
// Rejection-sampling bounds and acceptance tests: Rej_1 and Rej_0
// ============================================================================

/// Exact repetition bound `M >= 1` for rejection sampling, stored internally as `ln(M)` in
/// 192-bit fixed-point (`UFix192`) so acceptance tests never use floating-point arithmetic.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RejBound {
    ln_m: UFix192,
}

impl RejBound {
    /// Construct from an exact non-negative rational `ln(M) = num / den`.
    pub fn from_ln_m_ratio(num: u128, den: u128) -> Self {
        Self {
            ln_m: UFix192::from_ratio(num, den),
        }
    }

    /// Construct from an exact rational repetition factor `M = m_num / m_den >= 1` by computing
    /// `ln(M)` to >= 190 fractional bits in pure integer arithmetic.
    pub fn from_m_ratio(m_num: u128, m_den: u128) -> Self {
        Self {
            ln_m: UFix192::ln_ratio(m_num, m_den),
        }
    }

    /// Bimodal `Rej_0` bound `M = exp(1 / (2 * gamma^2))` for rational `gamma = gamma_num / gamma_den > 0`.
    pub fn for_rej0_gamma(gamma_num: u64, gamma_den: u64) -> Self {
        assert!(gamma_num > 0 && gamma_den > 0, "gamma must be positive");
        let num = (gamma_den as u128) * (gamma_den as u128);
        let den = 2u128 * (gamma_num as u128) * (gamma_num as u128);
        Self::from_ln_m_ratio(num, den)
    }

    /// Unimodal `Rej_1` bound `M = exp(alpha / gamma + 1 / (2 * gamma^2))` for integer `alpha >= 1`
    /// and rational `gamma = gamma_num / gamma_den > 0`.
    pub fn for_rej1_alpha_gamma(alpha: u64, gamma_num: u64, gamma_den: u64) -> Self {
        assert!(gamma_num > 0 && gamma_den > 0, "gamma must be positive");
        let gn = gamma_num as u128;
        let gd = gamma_den as u128;
        let num = 2u128 * (alpha as u128) * gn * gd + gd * gd;
        let den = 2u128 * gn * gn;
        Self::from_ln_m_ratio(num, den)
    }

    /// Bimodal JL `Rej_0` bound at `gamma = 0.80 = 4/5` (`ln(M) = 25/32`, `M ~= 2.18420`).
    pub fn rej0_level1_bound() -> Self {
        Self::for_rej0_gamma(4, 5)
    }

    /// Bimodal JL `Rej_0` bound at `gamma = 1.25 = 5/4` (`ln(M) = 8/25`, `M ~= 1.37713`).
    pub fn rej0_level2_to_7_bound() -> Self {
        Self::for_rej0_gamma(5, 4)
    }

    /// Unimodal terminal `Rej_1` bound at `alpha = 14, gamma = 3.5 = 7/2`
    /// (`ln(M) = 198/49`, `M ~= 56.87275`).
    pub fn rej1_terminal_bound() -> Self {
        Self::for_rej1_alpha_gamma(14, 7, 2)
    }

    /// Return the stored `ln(M)` in `UFix192`.
    #[inline]
    pub const fn ln_m(self) -> UFix192 {
        self.ln_m
    }
}

/// Unimodal Lyubashevsky rejection-sampling acceptance test (`Rej_1`) over one or more
/// independent Gaussian vectors `terms = &[(<z_i, v_i>, ||v_i||_2^2, sigma_i)]`:
///
/// Accepts with probability
/// `min(1, (1 / M) * exp(sum_i (-2 * <z_i, v_i> + ||v_i||_2^2) / (2 * sigma_i^2)))`.
///
/// Constant-time with respect to all secret inner products and squared norms; `sigma_i` and
/// `terms.len()` are public. Panics if any `sigma_i == 0` or `sigma_i > 2^62`.
pub fn rej1_accept_terms(rng: &mut impl ZkRng, terms: &[(i128, u128, u64)], m: RejBound) -> bool {
    let mut acc = [m.ln_m.0[0], m.ln_m.0[1], m.ln_m.0[2], m.ln_m.0[3], 0, 0];

    for &(inner_zv, norm_v_sq, sigma) in terms {
        assert!(
            (1..=(1u64 << 62)).contains(&sigma),
            "Rej_1 sigma must lie in [1, 2^62]"
        );
        let den = 2u128 * (sigma as u128) * (sigma as u128);

        // Compute signed 130-bit value `2 * inner_zv - norm_v_sq` branchlessly as
        // (is_neg, mag_lo, mag_hi).
        let zv_neg = ((inner_zv >> 127) & 1) as u64;
        let zv_neg_mask128 = 0u128.wrapping_sub(zv_neg as u128);
        let abs_zv = ((inner_zv as u128) ^ zv_neg_mask128).wrapping_sub(zv_neg_mask128);
        let two_zv_lo = abs_zv << 1;
        let two_zv_hi = (abs_zv >> 127) as u8;

        // Case inner_zv < 0: 2*inner_zv - norm_v_sq = -(2*|inner_zv| + norm_v_sq), always negative.
        let (sum_lo, sum_carry) = two_zv_lo.overflowing_add(norm_v_sq);
        let sum_hi = two_zv_hi + (sum_carry as u8);

        // Case inner_zv >= 0: 2*inner_zv - norm_v_sq.
        let (pos_diff_lo, pos_borrow) = two_zv_lo.overflowing_sub(norm_v_sq);
        let pos_ge = (two_zv_hi != 0) as u64 | (!pos_borrow as u64);
        let pos_diff_hi = two_zv_hi.wrapping_sub(pos_borrow as u8);
        let neg_diff_lo = norm_v_sq.wrapping_sub(two_zv_lo); // valid when two_zv_hi == 0 && two_zv_lo < norm_v_sq
        let pos_ge_mask128 = 0u128.wrapping_sub(pos_ge as u128);
        let nonneg_mag_lo = (pos_diff_lo & pos_ge_mask128) | (neg_diff_lo & !pos_ge_mask128);
        let nonneg_mag_hi = pos_diff_hi & (pos_ge_mask128 as u8);
        let nonneg_is_neg = 1u64 ^ pos_ge;

        // Combine inner_zv < 0 and inner_zv >= 0 branchlessly.
        let mag_lo = (sum_lo & zv_neg_mask128) | (nonneg_mag_lo & !zv_neg_mask128);
        let mag_hi = (sum_hi & (zv_neg_mask128 as u8)) | (nonneg_mag_hi & !(zv_neg_mask128 as u8));
        let is_neg = (zv_neg) | ((1u64 ^ zv_neg) & nonneg_is_neg);

        let q_mag = div_u130_by_u128_to_q192_192(mag_lo, mag_hi, den);
        let q_signed = ct_cond_neg_6(q_mag, is_neg);
        acc = add_6(acc, q_signed);
    }

    // If acc <= 0 (sign bit set or identically zero), min(1, exp(-acc)) == 1 -> clamp x to 0.
    // If acc >= 256 (positive and any bit above 2^7 is set), clamp x to 256 so exp(-x) == 0.
    let is_neg = acc[5] >> 63;
    let is_zero = ct_is_zero_u64(acc[0] | acc[1] | acc[2] | acc[3] | acc[4] | acc[5]);
    let is_nonpos = is_neg | is_zero;
    let is_huge_pos = (1u64 ^ is_nonpos) & (1u64 ^ ct_is_zero_u64(acc[5] | acc[4] | (acc[3] >> 8)));

    let raw_x = UFix192([acc[0], acc[1], acc[2], acc[3]]);
    let x_pos = UFix192::ct_select(raw_x, UFix192::ZERO, is_nonpos);
    let x_clamped = UFix192::ct_select(x_pos, UFix192::from_u64(256), is_huge_pos);
    bernoulli_exp_160b(rng, x_clamped)
}

/// Single-vector unimodal Lyubashevsky rejection-sampling acceptance test (`Rej_1`).
///
/// Accepts with probability `min(1, (1 / M) * exp((-2 * <z, v> + ||v||_2^2) / (2 * sigma^2)))`.
#[inline]
pub fn rej1_accept(
    rng: &mut impl ZkRng,
    inner_zv: i128,
    norm_v_sq: u128,
    sigma: u64,
    m: RejBound,
) -> bool {
    rej1_accept_terms(rng, &[(inner_zv, norm_v_sq, sigma)], m)
}

/// Joint 2-vector unimodal Lyubashevsky rejection-sampling acceptance test (`Rej_1`).
///
/// Accepts with probability
/// `min(1, (1 / M) * exp((-2<z_1, v_1> + ||v_1||^2)/(2*sigma_1^2) + (-2<z_2, v_2> + ||v_2||^2)/(2*sigma_2^2)))`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rej1_accept_joint2(
    rng: &mut impl ZkRng,
    inner_zv_1: i128,
    norm_v_sq_1: u128,
    sigma_1: u64,
    inner_zv_2: i128,
    norm_v_sq_2: u128,
    sigma_2: u64,
    m: RejBound,
) -> bool {
    rej1_accept_terms(
        rng,
        &[
            (inner_zv_1, norm_v_sq_1, sigma_1),
            (inner_zv_2, norm_v_sq_2, sigma_2),
        ],
        m,
    )
}

/// Committed-sign bimodal Gaussian rejection-sampling acceptance test (`Rej_0`, DDLL13 / LNP22).
///
/// Given `<z, v>` (the inner product of the candidate output `p = b(y' + v)` with shift `v`),
/// `||v||_2^2`, standard deviation `sigma`, and bound `M` satisfying `||v||_2^2 / (2 * sigma^2) <= ln(M)`:
///
/// Accepts with exact probability
/// `1 / (M * exp(-||v||_2^2 / (2 * sigma^2)) * cosh(<z, v> / sigma^2))`
/// `= exp(-(ln(M) - ||v||_2^2 / (2 * sigma^2))) * (1 / cosh(|<z, v>| / sigma^2))`.
///
/// If the caller violates the precondition `||v||_2^2 / (2 * sigma^2) <= ln(M)`, returns `false`
/// in constant time. Both `bernoulli_exp_160b` and `bernoulli_cosh_160b` execute unconditionally
/// and are combined with bitwise `&` so no timing side channel leaks which factor rejected.
pub fn rej0_accept(
    rng: &mut impl ZkRng,
    inner_zv: i128,
    norm_v_sq: u128,
    sigma: u64,
    m: RejBound,
) -> bool {
    assert!(
        (1..=(1u64 << 62)).contains(&sigma),
        "Rej_0 sigma must lie in [1, 2^62]"
    );
    let den_s2 = (sigma as u128) * (sigma as u128);
    let den_2s2 = 2u128 * den_s2;

    let (v_term, v_overflow) = div_u130_by_u128_to_ufix192(norm_v_sq, 0, den_2s2);
    let valid = (1u64 ^ (v_overflow as u64)) & v_term.ct_le(m.ln_m);
    let a_raw = m.ln_m.wrapping_sub(v_term);
    let a = UFix192::ct_select(UFix192::ZERO, a_raw, valid);

    // Branchless absolute value of inner_zv.
    let neg_mask = 0u128.wrapping_sub(((inner_zv >> 127) & 1) as u128);
    let abs_zv = ((inner_zv as u128) ^ neg_mask).wrapping_sub(neg_mask);
    let (x_raw, x_overflow) = div_u130_by_u128_to_ufix192(abs_zv, 0, den_s2);
    let x = UFix192::ct_select(x_raw, UFix192::from_u64(256), x_overflow as u64);

    let c1 = bernoulli_exp_160b(rng, a);
    let c2 = bernoulli_cosh_160b(rng, x);
    (valid != 0) & c1 & c2
}

// ============================================================================
// Exact discrete Gaussian sampler D_{Z, sigma, c} (>= 160-bit precision)
// ============================================================================

/// Precomputed per-`(sign, k)` row for Karney's exact discrete Gaussian decomposition.
#[derive(Clone, Copy, Debug)]
struct KarneyEntry {
    i0: u64,
    r0: u128,
    x0: UFix192,
}

/// Exact discrete Gaussian sampler for `D_{Z, sigma, c}` with `>= 160`-bit (192-bit internal)
/// precision supporting arbitrary positive rational `sigma` (from `~1` up to `> 2e9`) and
/// arbitrary rational center `c`.
///
/// Construct once per `(sigma, c)` and reuse across draws via [`DiscreteGaussian::sample`],
/// [`DiscreteGaussian::sample_vec`], or [`DiscreteGaussian::sample_into`].
#[derive(Clone, Debug)]
pub struct DiscreteGaussian {
    sigma_num: u64,
    sigma_den: u64,
    center_int: i64,
    /// `G = sigma_den * mu_den`.
    g_den: u128,
    /// `sigma_num * mu_den` (exact denominator of `x = (r0 + j * G) / (sigma_num * mu_den)`).
    unit_den: u128,
    /// `ceil(sigma_num / sigma_den)`.
    ceil_sigma: u64,
    /// Mask for power-of-2 rejection sampling of `j in 0..ceil_sigma`.
    j_mask: u64,
    /// Bit width of `j_mask` (`0` when `ceil_sigma == 1`).
    j_bits: u32,
    /// `floor(2^256 / sigma)` when `sigma > 1`, else `[0; 4]` (since `j == 0` always for `sigma <= 1`).
    inv_sigma_256: [u64; 4],
    /// Precomputed Karney entries for `s = +1` (index 0) and `s = -1` (index 1), `k in 0..=16`.
    table: [[KarneyEntry; HALF_GAUSS_LEN]; 2],
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

impl DiscreteGaussian {
    /// Construct a centered discrete Gaussian sampler `D_{Z, sigma, 0}` for integer `sigma >= 1`.
    pub fn new_centered(sigma: u64) -> Self {
        assert!(sigma >= 1, "DiscreteGaussian sigma must be >= 1");
        Self::new(sigma, 1, 0, 1)
    }

    /// Construct a discrete Gaussian sampler `D_{Z, sigma, c}` for exact rational
    /// `sigma = sigma_num / sigma_den > 0` and exact rational center `c = center_num / center_den`.
    ///
    /// Panics if `sigma_num == 0`, `sigma_den == 0`, `center_den == 0`, or intermediate
    /// rational products exceed 128-bit range.
    pub fn new(sigma_num: u64, sigma_den: u64, center_num: i64, center_den: u64) -> Self {
        assert!(
            sigma_num > 0 && sigma_den > 0,
            "DiscreteGaussian sigma must be strictly positive"
        );
        assert!(center_den > 0, "DiscreteGaussian center_den must be nonzero");

        let g_s = gcd_u64(sigma_num, sigma_den);
        let sn = sigma_num / g_s;
        let sd = sigma_den / g_s;

        // Decompose c = center_int + mu_num / mu_den with 0 <= mu_num < mu_den.
        let c_int_128 = (center_num as i128).div_euclid(center_den as i128);
        let c_int = i64::try_from(c_int_128).expect("DiscreteGaussian center_int out of i64 range");
        let rem_num = (center_num as i128).rem_euclid(center_den as i128) as u64;
        let g_m = gcd_u64(rem_num, center_den);
        let mn = rem_num / g_m;
        let md = center_den / g_m;

        let g_den = (sd as u128)
            .checked_mul(md as u128)
            .expect("sigma_den * mu_den overflow");
        let unit_den = (sn as u128)
            .checked_mul(md as u128)
            .expect("sigma_num * mu_den overflow");
        let mu_cross = (mn as u128)
            .checked_mul(sd as u128)
            .expect("mu_num * sigma_den overflow");

        let ceil_sigma = sn.div_ceil(sd);
        assert!(
            (ceil_sigma as u128)
                .checked_mul(g_den)
                .and_then(|v| v.checked_add(g_den))
                .is_some(),
            "DiscreteGaussian rational product exceeds u128"
        );
        assert!(
            (HALF_GAUSS_MAX_K as u128)
                .checked_mul(unit_den)
                .and_then(|v| v.checked_add(mu_cross))
                .is_some_and(|v| v <= i128::MAX as u128),
            "DiscreteGaussian rational numerator exceeds i128"
        );

        let (j_bits, j_mask) = if ceil_sigma == 1 {
            (0u32, 0u64)
        } else {
            let bits = 64 - (ceil_sigma - 1).leading_zeros();
            let mask = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            (bits, mask)
        };

        let inv_sigma_256 = if sn > sd {
            div_u128_lt_one_to_u256(sd as u128, sn as u128)
        } else {
            [0u64; 4]
        };

        let empty = KarneyEntry {
            i0: 0,
            r0: 0,
            x0: UFix192::ZERO,
        };
        let mut table = [[empty; HALF_GAUSS_LEN]; 2];
        for (s_idx, sign) in [(0usize, 1i128), (1usize, -1i128)] {
            for k in 0..HALF_GAUSS_LEN {
                let a = (k as i128) * (unit_den as i128) + sign * (mu_cross as i128);
                let (i0, r0) = if a <= 0 {
                    // Since mu_num < mu_den, -g_den < a <= 0, so ceil(a / g_den) = 0.
                    (0u64, (-a) as u128)
                } else {
                    let i0_128 = (a - 1) / (g_den as i128) + 1;
                    let i0_u64 = u64::try_from(i0_128).expect("Karney i0 exceeds u64");
                    let r0_u128 = (i0_128 * (g_den as i128) - a) as u128;
                    (i0_u64, r0_u128)
                };
                // x0 = floor(r0 * 2^192 / unit_den).
                let (x0, _) = div_u130_by_u128_to_ufix192(r0, 0, unit_den);
                table[s_idx][k] = KarneyEntry { i0, r0, x0 };
            }
        }

        Self {
            sigma_num: sn,
            sigma_den: sd,
            center_int: c_int,
            g_den,
            unit_den,
            ceil_sigma,
            j_mask,
            j_bits,
            inv_sigma_256,
            table,
        }
    }

    /// Guaranteed upper bound on `|y - center|` enforced by the 192-bit base CDT (`< 17 * sigma`).
    #[inline]
    pub const fn tail_bound(&self) -> u64 {
        ((HALF_GAUSS_LEN as u128) * (self.sigma_num as u128)).div_ceil(self.sigma_den as u128) as u64
    }

    /// Sample `k in 0..=16` from the base half-Gaussian `Pr[k] = exp(-k^2 / 2) / Z` in constant time.
    #[inline]
    fn sample_base_k(rng: &mut impl ZkRng) -> usize {
        Self::base_k_from_uniform(&rng.next_u192()) as usize
    }

    /// Inverse-CDF step of [`Self::sample_base_k`]: the number of the 16 thresholds that the
    /// uniform 192-bit value `u` reaches, by branch-free comparisons.
    #[inline(always)]
    fn base_k_from_uniform(u: &[u64; 3]) -> u64 {
        let mut k = 0u64;
        for thresh in &HALF_GAUSS_CDT_U192 {
            k += ct_ge_u192(u, thresh);
        }
        k
    }

    /// Constant-time lookup of `self.table[s_neg][k]` by scanning all 17 entries of both signs.
    #[inline]
    fn ct_lookup_entry(&self, s_neg: u64, k: usize) -> KarneyEntry {
        let mut i0 = 0u64;
        let mut r0 = 0u128;
        let mut x0 = [0u64; 4];
        let s_mask = 0u64.wrapping_sub(s_neg & 1);
        let s_mask128 = 0u128.wrapping_sub((s_neg & 1) as u128);

        for idx in 0..HALF_GAUSS_LEN {
            let eq = ct_is_zero_u64((idx as u64) ^ (k as u64));
            let m64 = 0u64.wrapping_sub(eq);
            let m128 = 0u128.wrapping_sub(eq as u128);

            let e0 = &self.table[0][idx];
            let e1 = &self.table[1][idx];

            let sel_i0 = (e0.i0 & !s_mask) | (e1.i0 & s_mask);
            let sel_r0 = (e0.r0 & !s_mask128) | (e1.r0 & s_mask128);
            let sel_x0_0 = (e0.x0.0[0] & !s_mask) | (e1.x0.0[0] & s_mask);
            let sel_x0_1 = (e0.x0.0[1] & !s_mask) | (e1.x0.0[1] & s_mask);
            let sel_x0_2 = (e0.x0.0[2] & !s_mask) | (e1.x0.0[2] & s_mask);
            let sel_x0_3 = (e0.x0.0[3] & !s_mask) | (e1.x0.0[3] & s_mask);

            i0 |= sel_i0 & m64;
            r0 |= sel_r0 & m128;
            x0[0] |= sel_x0_0 & m64;
            x0[1] |= sel_x0_1 & m64;
            x0[2] |= sel_x0_2 & m64;
            x0[3] |= sel_x0_3 & m64;
        }
        KarneyEntry {
            i0,
            r0,
            x0: UFix192(x0),
        }
    }

    /// Sample a uniform integer in `0..self.ceil_sigma` using an initial 63-bit word if wide enough.
    #[inline]
    fn sample_j(&self, rng: &mut impl ZkRng, first_word_63: u64) -> u64 {
        if self.ceil_sigma == 1 {
            return 0;
        }
        if self.j_bits <= 63 {
            let cand = first_word_63 & self.j_mask;
            if cand < self.ceil_sigma {
                return cand;
            }
        }
        loop {
            let cand = rng.next_u64() & self.j_mask;
            if cand < self.ceil_sigma {
                return cand;
            }
        }
    }

    /// Compute `floor(j * inv_sigma_256 / 2^64)` as a `UFix192` (`j / sigma` to 192 fractional bits).
    #[inline]
    fn mul_j_inv_sigma(&self, j: u64) -> UFix192 {
        let ju = j as u128;
        let p0 = ju * (self.inv_sigma_256[0] as u128);
        let p1 = ju * (self.inv_sigma_256[1] as u128) + (p0 >> 64);
        let p2 = ju * (self.inv_sigma_256[2] as u128) + (p1 >> 64);
        let p3 = ju * (self.inv_sigma_256[3] as u128) + (p2 >> 64);
        UFix192([p1 as u64, p2 as u64, p3 as u64, (p3 >> 64) as u64])
    }

    /// Draw a single sample from `D_{Z, sigma, c}`.
    pub fn sample(&self, rng: &mut impl ZkRng) -> i64 {
        if self.sigma_den == 1 && self.g_den == 1 && self.center_int == 0 && self.table[0][0].r0 == 0
        {
            return self.sample_centered_int(rng);
        }
        loop {
            let k = Self::sample_base_k(rng);
            let w = rng.next_u64();
            let s_neg = w & 1; // 0 => s = +1, 1 => s = -1
            let j = self.sample_j(rng, w >> 1);

            let entry = self.ct_lookup_entry(s_neg, k);

            // Exact integer checks:
            //   x < 1  <=>  r0 + j * G < sigma_num * mu_den
            //   x == 0 <=>  r0 == 0 && j == 0
            let num_x = entry.r0 + (j as u128) * self.g_den;
            let in_unit = ct_lt_u128(num_x, self.unit_den);
            let is_neg_zero =
                ct_is_zero_u64(k as u64) & ct_is_zero_u128(entry.r0) & ct_is_zero_u64(j) & s_neg;
            let valid_domain = in_unit & (1u64 ^ is_neg_zero);

            // x = x0 + j / sigma; guaranteed strictly < 1 whenever `in_unit == 1`.
            let x_raw = entry.x0.wrapping_add(self.mul_j_inv_sigma(j));
            let x = UFix192::ct_select(UFix192::ZERO, x_raw, valid_domain);

            // t = k * x + x^2 / 2 <= 16.5 < 32.
            let kx = x.mul_small_u64(k as u64);
            let half_x_sq = x.sqr_frac().shr1();
            let t = kx.wrapping_add(half_x_sq);

            // Unconditional Bernoulli coin so every attempt runs in fixed time.
            let q = t.exp_neg_lt32();
            let u = rng.next_u192();
            let bern = UFix192([u[0], u[1], u[2], 0]).ct_lt(q) != 0;
            if (valid_domain != 0) & bern {
                let mag = entry.i0.wrapping_add(j) as i64;
                let neg_mask = 0i64.wrapping_sub(s_neg as i64);
                let signed = (mag ^ neg_mask).wrapping_sub(neg_mask);
                return self.center_int.wrapping_add(signed);
            }
        }
    }

    /// Specialized constant-time fast path for centered integer-sigma Gaussians `D_{Z, sigma, 0}`,
    /// where `i0 = k * sigma`, `r0 = 0`, `x0 = 0`, and `j < sigma` holds unconditionally.
    #[inline]
    fn sample_centered_int(&self, rng: &mut impl ZkRng) -> i64 {
        loop {
            let u_cdt = rng.next_u192();
            let w = rng.next_u64();
            let s_neg = w & 1;
            let j = self.sample_j(rng, w >> 1);
            let u_bern = rng.next_u192();
            let (accept, value) = self.centered_attempt(&u_cdt, s_neg, j, &u_bern);
            if accept != 0 {
                return value;
            }
        }
    }

    /// One attempt of the centered integer-sigma sampler from its randomness: the uniform
    /// 192-bit value `u_cdt` for the base half-Gaussian, the sign bit `s_neg`, the uniform
    /// `j < sigma`, and the uniform 192-bit value `u_bern` of the acceptance coin. Returns
    /// `(accept, candidate)` with `accept` in `{0, 1}`.
    ///
    /// The work is the same for every input: branch-free comparisons, fixed-length
    /// multi-precision products, masked table scans, and no input-dependent memory index.
    #[inline(always)]
    fn centered_attempt(&self, u_cdt: &[u64; 3], s_neg: u64, j: u64, u_bern: &[u64; 3]) -> (u64, i64) {
        let k = Self::base_k_from_uniform(u_cdt);
        let is_neg_zero = ct_is_zero_u64(k) & ct_is_zero_u64(j) & s_neg;
        let valid_domain = 1u64 ^ is_neg_zero;

        // x = j / sigma < 1 (when valid_domain == 0, k == 0 && j == 0 so x == 0 already).
        let x = self.mul_j_inv_sigma(j);
        let kx = x.mul_small_u64(k);
        let half_x_sq = x.sqr_frac().shr1();
        let t = kx.wrapping_add(half_x_sq);

        let q = t.exp_neg_lt32();
        let bern = UFix192([u_bern[0], u_bern[1], u_bern[2], 0]).ct_lt(q);
        let mag = k.wrapping_mul(self.sigma_num).wrapping_add(j) as i64;
        let neg_mask = 0i64.wrapping_sub(s_neg as i64);
        (valid_domain & bern, (mag ^ neg_mask).wrapping_sub(neg_mask))
    }

    /// Out-of-line copy of [`Self::centered_attempt`] with its own symbol, for object-code
    /// inspection (`tools/ct_scan.py`) and timing measurements.
    #[inline(never)]
    pub fn centered_attempt_outlined(
        &self,
        u_cdt: &[u64; 3],
        s_neg: u64,
        j: u64,
        u_bern: &[u64; 3],
    ) -> (u64, i64) {
        self.centered_attempt(u_cdt, s_neg, j, u_bern)
    }

    /// Specialized AVX-512 constant-time batch sampler for centered integer-sigma Gaussians,
    /// keeping the 16-threshold CDT in ZMM registers and fully inlining `exp_neg_lt32_avx512`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn sample_centered_int_into_avx512(&self, rng: &mut impl ZkRng, out: &mut [i64]) {
        use core::arch::x86_64::*;

        let sigma = self.sigma_num;
        let t0_lo = _mm512_load_si512(HALF_GAUSS_CDT_SOA.t0.as_ptr() as *const __m512i);
        let t0_hi = _mm512_load_si512(HALF_GAUSS_CDT_SOA.t0.as_ptr().add(8) as *const __m512i);
        let t1_lo = _mm512_load_si512(HALF_GAUSS_CDT_SOA.t1.as_ptr() as *const __m512i);
        let t1_hi = _mm512_load_si512(HALF_GAUSS_CDT_SOA.t1.as_ptr().add(8) as *const __m512i);
        let t2_lo = _mm512_load_si512(HALF_GAUSS_CDT_SOA.t2.as_ptr() as *const __m512i);
        let t2_hi = _mm512_load_si512(HALF_GAUSS_CDT_SOA.t2.as_ptr().add(8) as *const __m512i);

        for slot in out.iter_mut() {
            loop {
                let u_cdt = rng.next_u192();
                let vu0 = _mm512_set1_epi64(u_cdt[0] as i64);
                let vu1 = _mm512_set1_epi64(u_cdt[1] as i64);
                let vu2 = _mm512_set1_epi64(u_cdt[2] as i64);

                let m_lo = _mm512_cmpgt_epu64_mask(vu2, t2_lo)
                    | (_mm512_cmpeq_epu64_mask(vu2, t2_lo)
                        & (_mm512_cmpgt_epu64_mask(vu1, t1_lo)
                            | (_mm512_cmpeq_epu64_mask(vu1, t1_lo)
                                & _mm512_cmpge_epu64_mask(vu0, t0_lo))));
                let m_hi = _mm512_cmpgt_epu64_mask(vu2, t2_hi)
                    | (_mm512_cmpeq_epu64_mask(vu2, t2_hi)
                        & (_mm512_cmpgt_epu64_mask(vu1, t1_hi)
                            | (_mm512_cmpeq_epu64_mask(vu1, t1_hi)
                                & _mm512_cmpge_epu64_mask(vu0, t0_hi))));
                let k = (m_lo.count_ones() + m_hi.count_ones()) as u64;

                let w = rng.next_u64();
                let s_neg = w & 1;
                let j = self.sample_j(rng, w >> 1);

                let is_neg_zero = ct_is_zero_u64(k) & ct_is_zero_u64(j) & s_neg;
                let valid_domain = 1u64 ^ is_neg_zero;

                let x = self.mul_j_inv_sigma(j);
                let kx = x.mul_small_u64(k);
                let half_x_sq = x.sqr_frac().shr1();
                let t = kx.wrapping_add(half_x_sq);

                let q = t.exp_neg_lt32_avx512();
                let u = rng.next_u192();
                let bern = UFix192([u[0], u[1], u[2], 0]).ct_lt(q) != 0;
                if (valid_domain != 0) & bern {
                    let mag = k.wrapping_mul(sigma).wrapping_add(j) as i64;
                    let neg_mask = 0i64.wrapping_sub(s_neg as i64);
                    *slot = (mag ^ neg_mask).wrapping_sub(neg_mask);
                    break;
                }
            }
        }
    }

    /// Specialized AVX2 constant-time batch sampler for centered integer-sigma Gaussians,
    /// evaluating the 16-threshold CDT in 4-wide YMM comparisons and inlining `exp_neg_lt32_avx2`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn sample_centered_int_into_avx2(&self, rng: &mut impl ZkRng, out: &mut [i64]) {
        use core::arch::x86_64::*;

        let sigma = self.sigma_num;
        let sign = _mm256_set1_epi64x(i64::MIN);
        let all1 = _mm256_set1_epi64x(-1);
        let p0 = HALF_GAUSS_CDT_SOA.t0.as_ptr() as *const __m256i;
        let p1 = HALF_GAUSS_CDT_SOA.t1.as_ptr() as *const __m256i;
        let p2 = HALF_GAUSS_CDT_SOA.t2.as_ptr() as *const __m256i;
        let t0: [__m256i; 4] = core::array::from_fn(|q| _mm256_xor_si256(_mm256_load_si256(p0.add(q)), sign));
        let t1: [__m256i; 4] = core::array::from_fn(|q| _mm256_xor_si256(_mm256_load_si256(p1.add(q)), sign));
        let t2: [__m256i; 4] = core::array::from_fn(|q| _mm256_xor_si256(_mm256_load_si256(p2.add(q)), sign));

        for slot in out.iter_mut() {
            loop {
                let u_cdt = rng.next_u192();
                let vu0 = _mm256_xor_si256(_mm256_set1_epi64x(u_cdt[0] as i64), sign);
                let vu1 = _mm256_xor_si256(_mm256_set1_epi64x(u_cdt[1] as i64), sign);
                let vu2 = _mm256_xor_si256(_mm256_set1_epi64x(u_cdt[2] as i64), sign);

                let mut k = 0u32;
                for q in 0..4 {
                    let gt2 = _mm256_cmpgt_epi64(vu2, t2[q]);
                    let eq2 = _mm256_cmpeq_epi64(vu2, t2[q]);
                    let gt1 = _mm256_cmpgt_epi64(vu1, t1[q]);
                    let eq1 = _mm256_cmpeq_epi64(vu1, t1[q]);
                    let ge0 = _mm256_xor_si256(_mm256_cmpgt_epi64(t0[q], vu0), all1);
                    let m = _mm256_or_si256(
                        gt2,
                        _mm256_and_si256(eq2, _mm256_or_si256(gt1, _mm256_and_si256(eq1, ge0))),
                    );
                    k += (_mm256_movemask_pd(_mm256_castsi256_pd(m)) as u32).count_ones();
                }
                let k = k as u64;

                let w = rng.next_u64();
                let s_neg = w & 1;
                let j = self.sample_j(rng, w >> 1);

                let is_neg_zero = ct_is_zero_u64(k) & ct_is_zero_u64(j) & s_neg;
                let valid_domain = 1u64 ^ is_neg_zero;

                let x = self.mul_j_inv_sigma(j);
                let kx = x.mul_small_u64(k);
                let half_x_sq = x.sqr_frac().shr1();
                let t = kx.wrapping_add(half_x_sq);

                let q = t.exp_neg_lt32_avx2();
                let u = rng.next_u192();
                let bern = UFix192([u[0], u[1], u[2], 0]).ct_lt(q) != 0;
                if (valid_domain != 0) & bern {
                    let mag = k.wrapping_mul(sigma).wrapping_add(j) as i64;
                    let neg_mask = 0i64.wrapping_sub(s_neg as i64);
                    *slot = (mag ^ neg_mask).wrapping_sub(neg_mask);
                    break;
                }
            }
        }
    }

    /// Fill `out` with independent samples from `D_{Z, sigma, c}`.
    pub fn sample_into(&self, rng: &mut impl ZkRng, out: &mut [i64]) {
        if self.sigma_den == 1 && self.g_den == 1 && self.center_int == 0 && self.table[0][0].r0 == 0
        {
            #[cfg(target_arch = "x86_64")]
            if crate::simd::avx512_allowed() {
                // SAFETY: AVX-512F support was verified above.
                unsafe { self.sample_centered_int_into_avx512(rng, out) };
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if crate::simd::avx2_allowed() {
                // SAFETY: AVX2 support was verified above.
                unsafe { self.sample_centered_int_into_avx2(rng, out) };
                return;
            }
            for slot in out.iter_mut() {
                *slot = self.sample_centered_int(rng);
            }
        } else {
            for slot in out.iter_mut() {
                *slot = self.sample(rng);
            }
        }
    }

    /// Draw `len` independent samples from `D_{Z, sigma, c}`.
    pub fn sample_vec(&self, rng: &mut impl ZkRng, len: usize) -> Vec<i64> {
        let mut out = vec![0i64; len];
        self.sample_into(rng, &mut out);
        out
    }
}

/// Convenience one-shot centered discrete Gaussian draw `D_{Z, sigma, 0}` at `>= 160`-bit precision.
///
/// For drawing many coordinates at the same `sigma`, construct [`DiscreteGaussian::new_centered`]
/// once and reuse it to amortize table setup.
#[inline]
pub fn sample_gauss_160b(rng: &mut impl ZkRng, sigma: u64) -> i64 {
    DiscreteGaussian::new_centered(sigma).sample(rng)
}

// ============================================================================
// Statistical-hiding blinding samplers: A_4 and Vandermonde-CRT D_{ell_b}
// ============================================================================

/// Minimum camera outer blinding column count `m_cam_blind(kappa) = 32 * kappa + 5` for `A_4`.
#[inline]
pub const fn cam_blind_cols(kappa: usize) -> usize {
    32 * kappa + 5
}

/// Minimum Vandermonde-CRT higher-radix blinding column count
/// `m_blind(kappa, ell_b) = ceil((64 * kappa + 162) / ell_b)` for `ell_b in 2..=30`.
#[inline]
pub const fn crt_blind_cols(kappa: usize, ell_b: u32) -> usize {
    assert!(ell_b >= 2 && ell_b <= 30, "ell_b must lie in [2, 30]");
    (64 * kappa + 162).div_ceil(ell_b as usize)
}

/// Sample one ring element with i.i.d. uniform coefficients in `A_4 = {-2, -1, 0, 1}^64`.
///
/// Decodes 16 random bytes (2 bits per coefficient) branchlessly with zero rejection.
#[inline]
pub fn sample_a4_ring(rng: &mut impl ZkRng) -> [i16; D] {
    let mut bytes = [0u8; D / 4];
    rng.fill_bytes(&mut bytes);
    let mut out = [0i16; D];
    for (g, &byte) in bytes.iter().enumerate() {
        out[4 * g] = ((byte & 0b11) as i16) - 2;
        out[4 * g + 1] = (((byte >> 2) & 0b11) as i16) - 2;
        out[4 * g + 2] = (((byte >> 4) & 0b11) as i16) - 2;
        out[4 * g + 3] = (((byte >> 6) & 0b11) as i16) - 2;
    }
    zeroize_bytes(&mut bytes);
    out
}

/// Sample `m` ring elements with i.i.d. uniform coefficients in `A_4 = {-2, -1, 0, 1}^64`.
pub fn sample_a4_vec(rng: &mut impl ZkRng, m: usize) -> Vec<[i16; D]> {
    let mut out = Vec::with_capacity(m);
    for _ in 0..m {
        out.push(sample_a4_ring(rng));
    }
    out
}

/// Deterministically expand camera outer blinding `r_cam in (A_4^64)^m` from a 64-byte (512-bit)
/// secret seed via `SHAKE256("zkdrk-cam-blind-v2" || cam_blind_seed)`.
pub fn sample_cam_blinding(cam_blind_seed: &[u8; SECRET_SEED_BYTES], m: usize) -> Vec<[i16; D]> {
    let mut xof = Shake256::new();
    xof.absorb(CAM_BLIND_DOMAIN);
    xof.absorb(cam_blind_seed);
    let mut rng = Shake256Rng::from_shake256(xof);
    sample_a4_vec(&mut rng, m)
}

/// Sample one ring element with i.i.d. uniform coefficients in the `ell_b`-bit balanced alphabet
/// `D_{ell_b} = [-2^(ell_b - 1), 2^(ell_b - 1) - 1]^64` (`2 <= ell_b <= 30`).
///
/// Consumes exactly `8 * ell_b` random bytes (`64 * ell_b` bits) with zero rejection and
/// branchless bit unpacking. At `ell_b = 2`, the byte-to-coefficient mapping coincides identically
/// with [`sample_a4_ring`].
pub fn sample_crt_blinding_ring_i32(rng: &mut impl ZkRng, ell_b: u32) -> [i32; D] {
    assert!(
        (2..=30).contains(&ell_b),
        "sample_crt_blinding_ring_i32 requires ell_b in 2..=30"
    );
    let nbytes = 8 * (ell_b as usize);
    let mut buf = [0u8; 8 * 30 + 8];
    rng.fill_bytes(&mut buf[..nbytes]);

    let mask = (1u64 << ell_b) - 1;
    let half = 1i32 << (ell_b - 1);
    let step = ell_b as usize;
    let mut out = [0i32; D];
    for (i, slot) in out.iter_mut().enumerate() {
        let bit_pos = i * step;
        let byte_idx = bit_pos >> 3;
        let bit_off = bit_pos & 7;
        let word = u64::from_le_bytes(buf[byte_idx..byte_idx + 8].try_into().unwrap());
        let raw = ((word >> bit_off) & mask) as i32;
        *slot = raw - half;
    }
    zeroize_bytes(&mut buf[..nbytes]);
    out
}

/// Sample `m` ring elements from `D_{ell_b} = [-2^(ell_b - 1), 2^(ell_b - 1) - 1]^64` (`2 <= ell_b <= 30`).
pub fn sample_crt_blinding_i32(rng: &mut impl ZkRng, ell_b: u32, m: usize) -> Vec<[i32; D]> {
    assert!(
        (2..=30).contains(&ell_b),
        "sample_crt_blinding_i32 requires ell_b in 2..=30"
    );
    let mut out = Vec::with_capacity(m);
    for _ in 0..m {
        out.push(sample_crt_blinding_ring_i32(rng, ell_b));
    }
    out
}

/// Sample one ring element from `D_{ell_b} = [-2^(ell_b - 1), 2^(ell_b - 1) - 1]^64` as `[i16; 64]`
/// for `2 <= ell_b <= 16`.
#[inline]
pub fn sample_crt_blinding_ring_i16(rng: &mut impl ZkRng, ell_b: u32) -> [i16; D] {
    assert!(
        (2..=16).contains(&ell_b),
        "sample_crt_blinding_ring_i16 requires ell_b in 2..=16"
    );
    let mut wide = sample_crt_blinding_ring_i32(rng, ell_b);
    let mut out = [0i16; D];
    for i in 0..D {
        out[i] = wide[i] as i16;
    }
    zeroize_i32_polys(core::slice::from_mut(&mut wide));
    out
}

/// Sample `m` ring elements from `D_{ell_b} = [-2^(ell_b - 1), 2^(ell_b - 1) - 1]^64` as
/// `Vec<[i16; 64]>` for `2 <= ell_b <= 16`.
pub fn sample_crt_blinding_i16(rng: &mut impl ZkRng, ell_b: u32, m: usize) -> Vec<[i16; D]> {
    assert!(
        (2..=16).contains(&ell_b),
        "sample_crt_blinding_i16 requires ell_b in 2..=16"
    );
    let mut out = Vec::with_capacity(m);
    for _ in 0..m {
        out.push(sample_crt_blinding_ring_i16(rng, ell_b));
    }
    out
}

// ============================================================================
// Targeted statistical & mathematical verification tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Convert `UFix192` to `f64` for test assertions only (never used in production code).
    fn ufix192_to_f64(x: UFix192) -> f64 {
        (x.0[3] as f64)
            + (x.0[2] as f64) * 2f64.powi(-64)
            + (x.0[1] as f64) * 2f64.powi(-128)
            + (x.0[0] as f64) * 2f64.powi(-192)
    }

    /// Absolute ULP distance between two `UFix192` values (saturated to `u128::MAX`).
    fn ulp_diff(a: UFix192, b: UFix192) -> u128 {
        let diff = if a.ct_lt(b) != 0 {
            b.wrapping_sub(a)
        } else {
            a.wrapping_sub(b)
        };
        if diff.0[3] != 0 || diff.0[2] != 0 {
            u128::MAX
        } else {
            (diff.0[0] as u128) | ((diff.0[1] as u128) << 64)
        }
    }

    /// Standard normal CDF `Phi(z)` via Abramowitz-Stegun 7.1.26 (error < 1.5e-7, test-only).
    fn normal_cdf(z: f64) -> f64 {
        let sign = if z < 0.0 { -1.0 } else { 1.0 };
        let x = z.abs() / std::f64::consts::SQRT_2;
        let t = 1.0 / (1.0 + 0.3275911 * x);
        let poly = t
            * (0.254829592
                + t * (-0.284496736
                    + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        let erf_x = 1.0 - poly * (-x * x).exp();
        0.5 * (1.0 + sign * erf_x)
    }

    /// Wilson-Hilferty upper tail critical threshold for chi-square at alpha = 0.001 (z = 3.090).
    fn chi2_crit_001(df: usize) -> f64 {
        let k = df as f64;
        if df == 1 {
            return 10.828;
        }
        let z = 3.09023;
        let term = 1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt();
        k * term * term * term
    }

    /// Welch `t` statistic of two timing samples.
    fn welch_t(a: &[f64], b: &[f64]) -> f64 {
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let var = |v: &[f64], m: f64| v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (v.len() as f64 - 1.0);
        let (ma, mb) = (mean(a), mean(b));
        (ma - mb) / (var(a, ma) / a.len() as f64 + var(b, mb) / b.len() as f64).sqrt()
    }

    /// Fixed-versus-random timing test of one sampler attempt (the method of dudect): batches
    /// of 16 attempts are timed, the class of every batch (one fixed input, or fresh random
    /// inputs) is drawn at random, and Welch's `t` compares the two timing populations, both
    /// in full and after cropping at the pooled 50th, 75th and 90th percentiles. `|t| < 4.5`
    /// means no detectable dependence of the running time on the inputs. A deliberately
    /// leaky variant (it skips the exponential when `k == 0`) checks that the test detects
    /// a real dependence. Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn dudect_centered_sampler_attempt() {
        use std::hint::black_box;
        use std::time::Instant;
        const BATCH: usize = 16;
        const MEASUREMENTS: usize = 400_000;
        type Input = ([u64; 3], u64, u64, [u64; 3]);

        #[inline(never)]
        fn run_batch(g: &DiscreteGaussian, inputs: &[Input; BATCH]) -> u64 {
            let mut acc = 0u64;
            for (u_cdt, s_neg, j, u_bern) in inputs.iter() {
                let (ok, v) = g.centered_attempt(black_box(u_cdt), *s_neg, *j, black_box(u_bern));
                acc = acc.wrapping_add(ok).wrapping_add(v as u64);
            }
            acc
        }
        #[inline(never)]
        fn run_batch_leaky(g: &DiscreteGaussian, inputs: &[Input; BATCH]) -> u64 {
            let mut acc = 0u64;
            for (u_cdt, s_neg, j, u_bern) in inputs.iter() {
                if DiscreteGaussian::base_k_from_uniform(black_box(u_cdt)) == 0 {
                    acc = acc.wrapping_add(*j);
                    continue;
                }
                let (ok, v) = g.centered_attempt(u_cdt, *s_neg, *j, black_box(u_bern));
                acc = acc.wrapping_add(ok).wrapping_add(v as u64);
            }
            acc
        }

        let sigma = 1_000_003u64;
        let gauss = DiscreteGaussian::new_centered(sigma);
        let mut rng = Shake256Rng::from_seed(b"dudect", &test_seed(b"dudect-seed"));
        let random_input = |rng: &mut Shake256Rng| -> Input {
            (rng.next_u192(), rng.next_u64() & 1, rng.next_u64() % sigma, rng.next_u192())
        };
        // Fixed classes: the all-zero input (k = 0, x = 0, exp(0) = 1) and the far tail
        // (k = 16, j = sigma - 1, negative sign, largest coin).
        let fixed_classes: [(&str, Input); 2] = [
            ("zero", ([0; 3], 0, 0, [0; 3])),
            ("tail", ([u64::MAX; 3], 1, sigma - 1, [u64::MAX; 3])),
        ];
        type BatchFn = fn(&DiscreteGaussian, &[Input; BATCH]) -> u64;
        let targets: [(&str, BatchFn, f64); 2] =
            [("constant_time", run_batch, 4.5), ("leaky_control", run_batch_leaky, f64::INFINITY)];

        for (target, f, limit) in targets {
            for (class_name, fixed) in fixed_classes.iter() {
                let mut samples: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
                let mut sink = 0u64;
                for m in 0..MEASUREMENTS + 2000 {
                    let class = (rng.next_u64() & 1) as usize;
                    // The random inputs are drawn for both classes, so the work before the
                    // timed call does not depend on the class.
                    let fresh: [Input; BATCH] = std::array::from_fn(|_| random_input(&mut rng));
                    let inputs: [Input; BATCH] = if class == 0 { [*fixed; BATCH] } else { fresh };
                    let t0 = Instant::now();
                    sink = sink.wrapping_add(f(&gauss, black_box(&inputs)));
                    let dt = t0.elapsed().as_nanos() as f64;
                    if m >= 2000 {
                        samples[class].push(dt);
                    }
                }
                black_box(sink);
                let mut pooled: Vec<f64> = samples[0].iter().chain(samples[1].iter()).copied().collect();
                pooled.sort_by(|a, b| a.total_cmp(b));
                let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
                let mut worst = welch_t(&samples[0], &samples[1]).abs();
                let mut line = format!("full t={:+.2}", welch_t(&samples[0], &samples[1]));
                for pct in [50usize, 75, 90] {
                    let cut = pooled[pooled.len() * pct / 100];
                    let a: Vec<f64> = samples[0].iter().copied().filter(|&x| x <= cut).collect();
                    let b: Vec<f64> = samples[1].iter().copied().filter(|&x| x <= cut).collect();
                    let t = welch_t(&a, &b);
                    // The uncropped statistic is dominated by interrupts; the cropped ones decide.
                    if pct == 50 {
                        worst = t.abs();
                    } else {
                        worst = worst.max(t.abs());
                    }
                    line.push_str(&format!(" p{pct} t={t:+.2}"));
                }
                eprintln!(
                    "DUDECT target={target} fixed={class_name} n={}+{} mean_ns_per_attempt fixed={:.2} random={:.2} {line}",
                    samples[0].len(),
                    samples[1].len(),
                    mean(&samples[0]) / BATCH as f64,
                    mean(&samples[1]) / BATCH as f64,
                );
                if limit.is_finite() {
                    assert!(worst < limit, "timing depends on the input: |t| = {worst:.2}");
                } else {
                    assert!(worst > 10.0, "leaky control not detected: |t| = {worst:.2}");
                }
            }
        }
    }

    #[test]
    fn rng_sources_and_fixed_point_identities() {
        // 1. Deterministic SHAKE256 RNG reproducibility, 64-byte seed sensitivity, and domain separation.
        assert_eq!(SECRET_SEED_BYTES, 64);
        let seed_1 = test_seed(b"seed-1");
        let mut seed_1_hi_flip = seed_1;
        seed_1_hi_flip[63] ^= 1;
        let mut r1 = Shake256Rng::from_seed(b"test-a", &seed_1);
        let mut r2 = Shake256Rng::from_seed(b"test-a", &seed_1);
        let mut r3 = Shake256Rng::from_seed(b"test-b", &seed_1);
        let mut r4 = Shake256Rng::from_seed(b"test-a", &seed_1_hi_flip);
        let mut r_ctr0 = Shake256Rng::from_seed_with_counter(b"test-a", &seed_1, 0);
        let mut r_ctr1 = Shake256Rng::from_seed_with_counter(b"test-a", &seed_1, 1);
        let mut r_ctr0_hi = Shake256Rng::from_seed_with_counter(b"test-a", &seed_1_hi_flip, 0);
        let mut b1 = [0u8; 300];
        let mut b2 = [0u8; 300];
        let mut b3 = [0u8; 300];
        let mut b4 = [0u8; 300];
        let mut bc0 = [0u8; 64];
        let mut bc1 = [0u8; 64];
        let mut bc0_hi = [0u8; 64];
        r1.fill_bytes(&mut b1[..17]);
        r1.fill_bytes(&mut b1[17..]);
        r2.fill_bytes(&mut b2);
        r3.fill_bytes(&mut b3);
        r4.fill_bytes(&mut b4);
        r_ctr0.fill_bytes(&mut bc0);
        r_ctr1.fill_bytes(&mut bc1);
        r_ctr0_hi.fill_bytes(&mut bc0_hi);
        assert_eq!(b1, b2);
        assert_ne!(b1, b3);
        assert_ne!(b1, b4);
        assert_ne!(&b1[..64], &bc0[..]);
        assert_ne!(bc0, bc1);
        assert_ne!(bc0, bc0_hi);

        // 2. Production OS randomness (/dev/urandom) and OS-seeded Shake256Rng.
        let mut os = OsRng::new();
        let mut o1 = [0u8; SECRET_SEED_BYTES];
        let mut o2 = [0u8; SECRET_SEED_BYTES];
        os.fill_bytes(&mut o1);
        os.fill_bytes(&mut o2);
        assert_ne!(o1, [0u8; SECRET_SEED_BYTES]);
        assert_ne!(o1, o2);
        let mut s_os1 = Shake256Rng::from_os_entropy(b"prod-test");
        let mut s_os2 = Shake256Rng::from_os_entropy(b"prod-test");
        assert_ne!(s_os1.next_u192(), s_os2.next_u192());

        // 3. Self-consistency of EXP_NEG_POW2_U192: exp(-2^(i-1))^2 == exp(-2^i) within 2 ULPs.
        for idx in 1..EXP_NEG_POW2_U192.len() {
            let prev = UFix192::from_frac_u192(EXP_NEG_POW2_U192[idx]);
            let sq = prev.mul_unit(prev);
            let target = UFix192::from_frac_u192(EXP_NEG_POW2_U192[idx - 1]);
            assert!(
                ulp_diff(sq, target) <= 2,
                "EXP_NEG_POW2 square mismatch at idx={idx}: diff={}",
                ulp_diff(sq, target)
            );
        }

        // 4. Self-consistency of INV_K_U192: k * (1/k) == 1 within k ULPs.
        for (idx, &limbs) in INV_K_U192.iter().enumerate() {
            let k = (idx + 2) as u64;
            let prod = UFix192::from_frac_u192(limbs).mul_small_u64(k);
            assert!(ulp_diff(prod, UFix192::ONE) <= k as u128);
        }

        // 5. exp_neg(0) == 1, exp_neg(>=256) == 0, exp_neg(k * ln 2) == 2^-k for k = 1..=180.
        assert_eq!(UFix192::ZERO.exp_neg(), UFix192::ONE);
        assert_eq!(UFix192::from_u64(256).exp_neg(), UFix192::ZERO);
        assert_eq!(UFix192::from_u64(10_000).exp_neg(), UFix192::ZERO);
        for k in 1u64..=180 {
            let x = UFix192::LN2.mul_small_u64(k);
            let got = x.exp_neg();
            // Exact 2^-k in Q64.192: bit (192 - k).
            let bit_pos = (192 - k) as usize;
            let mut expected = [0u64; 4];
            expected[bit_pos / 64] = 1u64 << (bit_pos % 64);
            let diff = ulp_diff(got, UFix192(expected));
            assert!(diff <= 64, "exp(-{k}*ln2) ULP error {diff} > 64");
        }

        // 6. ln_ratio and exp_neg inverse check across rational ratios.
        assert!(ulp_diff(UFix192::ln_ratio(2, 1), UFix192::LN2) <= 4);
        for &(num, den) in &[(3u128, 2u128), (10, 3), (5687, 100), (1_000_000, 1), (1u128 << 80, 3)] {
            let ln_val = UFix192::ln_ratio(num, den);
            let inv = ln_val.exp_neg();
            let exact_inv = UFix192::from_ratio(den, num);
            let diff = ulp_diff(inv, exact_inv);
            assert!(
                diff <= 64,
                "exp(-ln({num}/{den})) ULP diff {diff} > 64"
            );
        }

        // 7. HALF_GAUSS_CDT_U192 monotonicity and exponential ratio consistency.
        let p0 = UFix192::from_frac_u192(HALF_GAUSS_CDT_U192[0]);
        for k in 1..HALF_GAUSS_MAX_K {
            let prev = UFix192::from_frac_u192(HALF_GAUSS_CDT_U192[k - 1]);
            let cur = UFix192::from_frac_u192(HALF_GAUSS_CDT_U192[k]);
            assert_eq!(prev.ct_lt(cur), 1, "CDT must be strictly increasing at k={k}");
            let pk = cur.wrapping_sub(prev);
            let expected_pk = p0.mul_unit(UFix192::from_ratio((k * k) as u128, 2).exp_neg());
            assert!(
                ulp_diff(pk, expected_pk) <= 32,
                "CDT mass mismatch at k={k}: diff={}",
                ulp_diff(pk, expected_pk)
            );
        }
    }

    #[test]
    fn bernoulli_exp_and_cosh_chi_square() {
        let mut rng = Shake256Rng::from_seed(b"test-bernoulli", &test_seed(b"chi2-v1"));

        // Exact edge cases.
        for _ in 0..256 {
            assert!(bernoulli_exp_160b(&mut rng, UFix192::ZERO));
            assert!(!bernoulli_exp_160b(&mut rng, UFix192::from_u64(256)));
            assert!(bernoulli_cosh_160b(&mut rng, UFix192::ZERO));
            assert!(!bernoulli_cosh_160b(&mut rng, UFix192::from_u64(256)));
        }

        // 1. B_{exp(-x)} chi-square over 8 distinct points (N = 20,000 each).
        let exp_cases: &[(u128, u128)] = &[
            (1, 10),   // 0.1
            (8, 25),   // 0.32 (Rej_0 gamma=1.25 ln M)
            (1, 2),    // 0.5
            (25, 32),  // 0.78125 (Rej_0 gamma=0.80 ln M)
            (1, 1),    // 1.0
            (3, 2),    // 1.5
            (2, 1),    // 2.0
            (198, 49), // ~4.0408 (Rej_1 terminal ln M, p ~= 1/56.87)
        ];
        let n_draws = 20_000usize;
        let mut total_chi2_exp = 0.0f64;
        for &(num, den) in exp_cases {
            let x = UFix192::from_ratio(num, den);
            let p_true = (-((num as f64) / (den as f64))).exp();
            let mut hits = 0usize;
            for _ in 0..n_draws {
                if bernoulli_exp_160b(&mut rng, x) {
                    hits += 1;
                }
            }
            let expected = (n_draws as f64) * p_true;
            let var = expected * (1.0 - p_true);
            let chi2 = ((hits as f64) - expected).powi(2) / var;
            assert!(
                chi2 < 10.828,
                "B_exp(-{num}/{den}): hits={hits}, expected={expected:.2}, chi2={chi2:.3}"
            );
            total_chi2_exp += chi2;
        }
        assert!(
            total_chi2_exp < chi2_crit_001(exp_cases.len()),
            "B_exp aggregate chi2={total_chi2_exp:.3} exceeded critical value"
        );

        // 2. B_{1/cosh(x)} chi-square over 7 distinct points (N = 20,000 each).
        let cosh_cases: &[(u128, u128)] = &[
            (1, 4), // 0.25
            (1, 2), // 0.5
            (1, 1), // 1.0
            (3, 2), // 1.5
            (2, 1), // 2.0
            (5, 2), // 2.5
            (3, 1), // 3.0
        ];
        let mut total_chi2_cosh = 0.0f64;
        for &(num, den) in cosh_cases {
            let x = UFix192::from_ratio(num, den);
            let p_true = 1.0 / ((num as f64) / (den as f64)).cosh();
            let mut hits = 0usize;
            for _ in 0..n_draws {
                if bernoulli_cosh_160b(&mut rng, x) {
                    hits += 1;
                }
            }
            let expected = (n_draws as f64) * p_true;
            let var = expected * (1.0 - p_true);
            let chi2 = ((hits as f64) - expected).powi(2) / var;
            assert!(
                chi2 < 10.828,
                "B_1/cosh({num}/{den}): hits={hits}, expected={expected:.2}, chi2={chi2:.3}"
            );
            total_chi2_cosh += chi2;
        }
        assert!(
            total_chi2_cosh < chi2_crit_001(cosh_cases.len()),
            "B_1/cosh aggregate chi2={total_chi2_cosh:.3} exceeded critical value"
        );
    }

    /// Run exact discrete-bin chi-square + moment checks for small sigma (exact PMF summation).
    fn check_small_sigma_gaussian(
        rng: &mut Shake256Rng,
        sigma_num: u64,
        sigma_den: u64,
        center_num: i64,
        center_den: u64,
        n_samples: usize,
    ) {
        let sampler = DiscreteGaussian::new(sigma_num, sigma_den, center_num, center_den);
        let sigma = (sigma_num as f64) / (sigma_den as f64);
        let center = (center_num as f64) / (center_den as f64);
        let c_round = center.round() as i64;
        let radius = (12.0 * sigma).ceil() as i64;

        // Exact discrete PMF, mean, and variance over [c_round - radius, c_round + radius].
        let mut z_sum = 0.0f64;
        let mut weights = Vec::with_capacity((2 * radius + 1) as usize);
        for v in (c_round - radius)..=(c_round + radius) {
            let d = (v as f64) - center;
            let w = (-d * d / (2.0 * sigma * sigma)).exp();
            weights.push((v, w));
            z_sum += w;
        }
        let mut true_mean = 0.0f64;
        for &(v, w) in &weights {
            true_mean += (v as f64) * (w / z_sum);
        }
        let mut true_var = 0.0f64;
        for &(v, w) in &weights {
            let d = (v as f64) - true_mean;
            true_var += d * d * (w / z_sum);
        }

        // Choose inner range [lo, hi] where each integer has expected count >= 25; group tails.
        let mut lo = c_round;
        let mut hi = c_round;
        for &(v, w) in &weights {
            if (n_samples as f64) * (w / z_sum) >= 25.0 {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
        }
        let inner_bins = (hi - lo + 1) as usize;
        let num_bins = inner_bins + 2; // bin 0 = (< lo), bins 1..=inner_bins, last = (> hi)
        let mut expected = vec![0.0f64; num_bins];
        for &(v, w) in &weights {
            let p = w / z_sum;
            let bin = if v < lo {
                0
            } else if v > hi {
                num_bins - 1
            } else {
                (v - lo + 1) as usize
            };
            expected[bin] += (n_samples as f64) * p;
        }

        let mut observed = vec![0usize; num_bins];
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let max_tail = sampler.tail_bound() as f64;
        for _ in 0..n_samples {
            let y = sampler.sample(rng);
            let d = (y as f64) - center;
            assert!(
                d.abs() <= max_tail + 1.0,
                "sample {y} violated tail bound {max_tail} for sigma={sigma}, c={center}"
            );
            sum += y as f64;
            sum_sq += d * d;
            let bin = if y < lo {
                0
            } else if y > hi {
                num_bins - 1
            } else {
                (y - lo + 1) as usize
            };
            observed[bin] += 1;
        }

        // Mean and variance tolerances (4.5 standard errors).
        let emp_mean = sum / (n_samples as f64);
        let emp_var = (sum_sq / (n_samples as f64)) - (emp_mean - center).powi(2);
        let se_mean = true_var.sqrt() / (n_samples as f64).sqrt();
        let se_var = true_var * (2.0 / (n_samples as f64)).sqrt();
        assert!(
            (emp_mean - true_mean).abs() < 4.5 * se_mean,
            "sigma={sigma} c={center}: emp_mean={emp_mean:.5}, true_mean={true_mean:.5}, se={se_mean:.5}"
        );
        assert!(
            (emp_var - true_var).abs() < 4.5 * se_var,
            "sigma={sigma} c={center}: emp_var={emp_var:.5}, true_var={true_var:.5}, se={se_var:.5}"
        );

        let mut chi2 = 0.0f64;
        for b in 0..num_bins {
            let diff = (observed[b] as f64) - expected[b];
            chi2 += (diff * diff) / expected[b];
        }
        let df = num_bins - 1;
        let crit = chi2_crit_001(df);
        assert!(
            chi2 < crit,
            "sigma={sigma} c={center}: chi2={chi2:.3} >= crit={crit:.3} (df={df})"
        );
    }

    /// Run binned chi-square + moment checks for large sigma (>= 1e3).
    fn check_large_sigma_gaussian(rng: &mut Shake256Rng, sigma: u64, n_samples: usize) {
        let sampler = DiscreteGaussian::new_centered(sigma);
        let s = sigma as f64;

        // 16 symmetric z-score boundaries covering (-inf, +inf) with expected counts >= ~200.
        const EDGES: [f64; 15] = [
            -2.2, -1.7, -1.35, -1.05, -0.8, -0.55, -0.32, -0.1, 0.1, 0.32, 0.55, 0.8, 1.05, 1.35,
            1.7,
        ];
        // Make symmetric 16-edge (17-bin) partition by adding +2.2.
        let mut full_edges = Vec::with_capacity(16);
        full_edges.extend_from_slice(&EDGES);
        full_edges.push(2.2);
        let num_bins = full_edges.len() + 1;

        let mut expected = vec![0.0f64; num_bins];
        let mut prev_cdf = 0.0f64;
        for (i, &edge) in full_edges.iter().enumerate() {
            let cdf = normal_cdf(edge);
            expected[i] = (n_samples as f64) * (cdf - prev_cdf);
            prev_cdf = cdf;
        }
        expected[num_bins - 1] = (n_samples as f64) * (1.0 - prev_cdf);

        let mut observed = vec![0usize; num_bins];
        let mut sum_z = 0.0f64;
        let mut sum_z2 = 0.0f64;
        let max_tail = sampler.tail_bound() as i64;
        for _ in 0..n_samples {
            let y = sampler.sample(rng);
            assert!(
                y.abs() <= max_tail,
                "sample {y} exceeded tail bound {max_tail} for sigma={sigma}"
            );
            let z = (y as f64) / s;
            sum_z += z;
            sum_z2 += z * z;
            let bin = full_edges.partition_point(|&e| z >= e);
            observed[bin] += 1;
        }

        let emp_mean_z = sum_z / (n_samples as f64);
        let emp_var_z = (sum_z2 / (n_samples as f64)) - emp_mean_z * emp_mean_z;
        let se_mean = 1.0 / (n_samples as f64).sqrt();
        let se_var = (2.0 / (n_samples as f64)).sqrt();
        assert!(
            emp_mean_z.abs() < 4.5 * se_mean,
            "sigma={sigma}: emp_mean/sigma={emp_mean_z:.5}, se={se_mean:.5}"
        );
        assert!(
            (emp_var_z - 1.0).abs() < 4.5 * se_var,
            "sigma={sigma}: emp_var/sigma^2={emp_var_z:.5}, se={se_var:.5}"
        );

        let mut chi2 = 0.0f64;
        for b in 0..num_bins {
            let diff = (observed[b] as f64) - expected[b];
            chi2 += (diff * diff) / expected[b];
        }
        let df = num_bins - 1;
        let crit = chi2_crit_001(df);
        assert!(
            chi2 < crit,
            "sigma={sigma}: chi2={chi2:.3} >= crit={crit:.3} (df={df})"
        );
    }

    #[test]
    fn gaussian_chi_square_and_moments() {
        let mut rng = Shake256Rng::from_seed(b"test-gauss-chi2", &test_seed(b"chi2-v1"));
        let n = 40_000usize;

        // Sigma grid covering 1, 3.2, 1e3, 1e6, and terminal max ~2.184e9, plus fractional centers.
        check_small_sigma_gaussian(&mut rng, 1, 1, 0, 1, n);
        check_small_sigma_gaussian(&mut rng, 1, 1, 1, 2, n); // sigma = 1, c = 0.5
        check_small_sigma_gaussian(&mut rng, 1, 1, -5, 3, n); // sigma = 1, c = -5/3
        check_small_sigma_gaussian(&mut rng, 16, 5, 0, 1, n); // sigma = 3.2, c = 0
        check_small_sigma_gaussian(&mut rng, 16, 5, 38, 7, n); // sigma = 3.2, c = 5 + 3/7
        check_large_sigma_gaussian(&mut rng, 1_000, n);
        check_large_sigma_gaussian(&mut rng, 1_000_000, n);
        check_large_sigma_gaussian(&mut rng, 2_184_000_000, n);

        // One-shot convenience helper matches DiscreteGaussian::new_centered identically.
        let mut r_a = Shake256Rng::from_seed(b"oneshot", &test_seed(b"k"));
        let mut r_b = Shake256Rng::from_seed(b"oneshot", &test_seed(b"k"));
        let g = DiscreteGaussian::new_centered(1_000_000);
        assert_eq!(sample_gauss_160b(&mut r_a, 1_000_000), g.sample(&mut r_b));
    }

    #[test]
    fn gaussian_tail_cut_behaviour() {
        let mut rng = Shake256Rng::from_seed(b"test-gauss-tail", &test_seed(b"tail-v1"));
        let n = 40_000usize;

        // Verify empirical tail probabilities Pr[|y| >= t*sigma] at t = 1, 2, 3 and strict
        // containment within the 17*sigma natural CDT tail bound across sigma = 1e3, 1e6, 2.184e9.
        for &sigma in &[1_000u64, 1_000_000u64, 2_184_000_000u64] {
            let sampler = DiscreteGaussian::new_centered(sigma);
            let s = sigma as f64;
            let hard_bound = sampler.tail_bound() as i64;
            assert_eq!(hard_bound, 17 * (sigma as i64));

            let mut c_ge1 = 0usize;
            let mut c_ge2 = 0usize;
            let mut c_ge3 = 0usize;
            let mut c_ge6 = 0usize;
            for _ in 0..n {
                let y = sampler.sample(&mut rng);
                assert!(y.abs() <= hard_bound);
                let z = (y.unsigned_abs() as f64) / s;
                if z >= 1.0 {
                    c_ge1 += 1;
                }
                if z >= 2.0 {
                    c_ge2 += 1;
                }
                if z >= 3.0 {
                    c_ge3 += 1;
                }
                if z >= 6.0 {
                    c_ge6 += 1;
                }
            }
            for &(t, count) in &[(1.0f64, c_ge1), (2.0, c_ge2), (3.0, c_ge3)] {
                let p_true = 2.0 * (1.0 - normal_cdf(t));
                let p_hat = (count as f64) / (n as f64);
                let se = (p_true * (1.0 - p_true) / (n as f64)).sqrt();
                assert!(
                    (p_hat - p_true).abs() < 4.5 * se,
                    "sigma={sigma} tail t={t}: p_hat={p_hat:.5}, p_true={p_true:.5}, se={se:.5}"
                );
            }
            // Pr[|Z| >= 6] ~= 1.97e-9, so expected count in 40,000 draws is ~8e-5.
            assert_eq!(c_ge6, 0, "unexpected >= 6*sigma outlier at sigma={sigma}");
        }

        // Exact discrete tail check at sigma = 1 (hard bound 17) and sigma = 3.2 (hard bound 55).
        let g1 = DiscreteGaussian::new_centered(1);
        assert_eq!(g1.tail_bound(), 17);
        let mut z_sum = 0.0f64;
        let mut tail2_sum = 0.0f64;
        for k in -16i64..=16 {
            let w = (-((k * k) as f64) / 2.0).exp();
            z_sum += w;
            if k.abs() >= 2 {
                tail2_sum += w;
            }
        }
        let p_ge2_exact = tail2_sum / z_sum;
        let mut obs_ge2 = 0usize;
        for _ in 0..n {
            let y = g1.sample(&mut rng);
            assert!(y.abs() <= 16);
            if y.abs() >= 2 {
                obs_ge2 += 1;
            }
        }
        let se = (p_ge2_exact * (1.0 - p_ge2_exact) / (n as f64)).sqrt();
        let p_hat = (obs_ge2 as f64) / (n as f64);
        assert!(
            (p_hat - p_ge2_exact).abs() < 4.5 * se,
            "sigma=1 tail |y|>=2: p_hat={p_hat:.5}, exact={p_ge2_exact:.5}"
        );
    }

    #[test]
    fn rej0_and_rej1_acceptance_rates_and_formulas() {
        let mut rng = Shake256Rng::from_seed(b"test-rej", &test_seed(b"rej-v1"));

        // --------------------------------------------------------------------
        // 1. Bimodal Rej_0 at the design's exact M values:
        //    - Level 1: gamma = 0.80 -> M = exp(25/32) ~= 2.1842008
        //    - Levels 2..7: gamma = 1.25 -> M = exp(8/25) ~= 1.3771278
        // --------------------------------------------------------------------
        let b_l1 = RejBound::rej0_level1_bound();
        let b_l2 = RejBound::rej0_level2_to_7_bound();
        assert!((ufix192_to_f64(b_l1.ln_m()) - 25.0 / 32.0).abs() < 1e-15);
        assert!((ufix192_to_f64(b_l2.ln_m()) - 8.0 / 25.0).abs() < 1e-15);

        let dim = 16usize;
        let sigma_rej0 = 10_000u64;
        let gauss_rej0 = DiscreteGaussian::new_centered(sigma_rej0);

        for &(label, bound, v_coord) in &[
            // ||v||_2 = sqrt(16) * 3125 = 12,500 = sigma / 0.80 (exact maximal boundary!)
            ("Rej0-L1-max", b_l1, 3125i64),
            // Smaller norm ||v||_2 = 4,000 < sigma / 0.80 (verifies witness-independence!)
            ("Rej0-L1-mid", b_l1, 1000i64),
            // ||v||_2 = sqrt(16) * 2000 = 8,000 = sigma / 1.25 (exact maximal boundary!)
            ("Rej0-L2-max", b_l2, 2000i64),
        ] {
            let v: Vec<i64> = (0..dim)
                .map(|i| if i % 2 == 0 { v_coord } else { -v_coord })
                .collect();
            let norm_v_sq: u128 = v.iter().map(|&x| (x as i128 * x as i128) as u128).sum();
            let p_expected = (-ufix192_to_f64(bound.ln_m())).exp();

            let trials = 6_000usize;
            let mut accepted = 0usize;
            let mut sum_p0 = 0.0f64;
            for _ in 0..trials {
                let sign: i64 = if (rng.next_u64() & 1) == 0 { 1 } else { -1 };
                let mut inner_pv = 0i128;
                let mut p0 = 0i64;
                for j in 0..dim {
                    let y = gauss_rej0.sample(&mut rng);
                    let pj = sign * (y + v[j]);
                    if j == 0 {
                        p0 = pj;
                    }
                    inner_pv += (pj as i128) * (v[j] as i128);
                }
                if rej0_accept(&mut rng, inner_pv, norm_v_sq, sigma_rej0, bound) {
                    accepted += 1;
                    sum_p0 += p0 as f64;
                }
            }
            let p_hat = (accepted as f64) / (trials as f64);
            let se = (p_expected * (1.0 - p_expected) / (trials as f64)).sqrt();
            assert!(
                (p_hat - p_expected).abs() < 5.0 * se,
                "{label}: p_hat={p_hat:.5}, 1/M={p_expected:.5}, 5*se={:.5}",
                5.0 * se
            );
            // Accepted output p must remain centered at 0 despite large shift v.
            let mean_p0 = sum_p0 / (accepted as f64);
            let se_p0 = (sigma_rej0 as f64) / (accepted as f64).sqrt();
            assert!(
                mean_p0.abs() < 5.0 * se_p0,
                "{label}: accepted p[0] mean={mean_p0:.1}, expected ~0 (se={se_p0:.1})"
            );
        }

        // Precondition guard: if ||v||^2 / (2*sigma^2) > ln(M), rej0_accept must return false.
        let too_large_v_sq = 2u128 * (sigma_rej0 as u128) * (sigma_rej0 as u128); // ratio = 1.0 > 25/32
        for _ in 0..64 {
            assert!(!rej0_accept(&mut rng, 0, too_large_v_sq, sigma_rej0, b_l1));
        }

        // --------------------------------------------------------------------
        // 2. Unimodal Rej_1 (single-vector and joint 2-vector) at testable M,
        //    plus formula + scalar verification at terminal M = 56.87275.
        // --------------------------------------------------------------------
        // Single-vector Rej_1 at alpha = 6, gamma = 6 -> ln(M) = 73/72, M ~= 2.7563, tail = e^-18 < 2e-8.
        let b_rej1_single = RejBound::for_rej1_alpha_gamma(6, 6, 1);
        let sigma1 = 6_000u64;
        let gauss1 = DiscreteGaussian::new_centered(sigma1);
        // ||v||_2 = sqrt(16) * 250 = 1,000 = sigma1 / 6.
        let v1: Vec<i64> = vec![250i64; dim];
        let norm_v1_sq: u128 = v1.iter().map(|&x| (x as i128 * x as i128) as u128).sum();
        let p_exp_s = (-ufix192_to_f64(b_rej1_single.ln_m())).exp();
        let trials_s = 6_000usize;
        let mut acc_s = 0usize;
        let mut sum_z0 = 0.0f64;
        for _ in 0..trials_s {
            let mut inner_zv = 0i128;
            let mut z0 = 0i64;
            for j in 0..dim {
                let zj = gauss1.sample(&mut rng) + v1[j];
                if j == 0 {
                    z0 = zj;
                }
                inner_zv += (zj as i128) * (v1[j] as i128);
            }
            if rej1_accept(&mut rng, inner_zv, norm_v1_sq, sigma1, b_rej1_single) {
                acc_s += 1;
                sum_z0 += z0 as f64;
            }
        }
        let p_hat_s = (acc_s as f64) / (trials_s as f64);
        let se_s = (p_exp_s * (1.0 - p_exp_s) / (trials_s as f64)).sqrt();
        assert!(
            (p_hat_s - p_exp_s).abs() < 5.0 * se_s,
            "Rej1-single: p_hat={p_hat_s:.5}, 1/M={p_exp_s:.5}, 5*se={:.5}",
            5.0 * se_s
        );
        let mean_z0 = sum_z0 / (acc_s as f64);
        let se_z0 = (sigma1 as f64) / (acc_s as f64).sqrt();
        assert!(
            mean_z0.abs() < 5.0 * se_z0,
            "Rej1-single: accepted z[0] mean={mean_z0:.1} (se={se_z0:.1})"
        );

        // Joint 2-vector Rej_1 at alpha = 6, gamma = 4 -> ln(M) = 49/32, M ~= 4.6239, tail = e^-18.
        // Use two distinct sigmas (4000 and 12000) with ||v_1||/s1 = ||v_2||/s2 <= 1/(4*sqrt(2)).
        let b_rej1_joint = RejBound::for_rej1_alpha_gamma(6, 4, 1);
        let s_a = 4_000u64;
        let s_b = 12_000u64;
        let g_a = DiscreteGaussian::new_centered(s_a);
        let g_b = DiscreteGaussian::new_centered(s_b);
        let d_j = 8usize;
        // ||v_a|| = sqrt(8) * 250 = 707.1 = s_a / (4*sqrt(2)), ||v_b|| = sqrt(8) * 750 = 2121.3 = s_b / (4*sqrt(2)).
        let va = vec![250i64; d_j];
        let vb = vec![-750i64; d_j];
        let nva_sq: u128 = va.iter().map(|&x| (x as i128 * x as i128) as u128).sum();
        let nvb_sq: u128 = vb.iter().map(|&x| (x as i128 * x as i128) as u128).sum();
        let p_exp_j = (-ufix192_to_f64(b_rej1_joint.ln_m())).exp();
        let trials_j = 8_000usize;
        let mut acc_j = 0usize;
        for _ in 0..trials_j {
            let mut ip_a = 0i128;
            let mut ip_b = 0i128;
            for j in 0..d_j {
                ip_a += ((g_a.sample(&mut rng) + va[j]) as i128) * (va[j] as i128);
                ip_b += ((g_b.sample(&mut rng) + vb[j]) as i128) * (vb[j] as i128);
            }
            if rej1_accept_joint2(&mut rng, ip_a, nva_sq, s_a, ip_b, nvb_sq, s_b, b_rej1_joint) {
                acc_j += 1;
            }
        }
        let p_hat_j = (acc_j as f64) / (trials_j as f64);
        let se_j = (p_exp_j * (1.0 - p_exp_j) / (trials_j as f64)).sqrt();
        assert!(
            (p_hat_j - p_exp_j).abs() < 5.0 * se_j,
            "Rej1-joint2: p_hat={p_hat_j:.5}, 1/M={p_exp_j:.5}, 5*se={:.5}",
            5.0 * se_j
        );

        // Terminal Rej_1 design parameters: alpha = 14, gamma = 3.5 -> ln(M) = 198/49, M = 56.872750596...
        let b_term = RejBound::rej1_terminal_bound();
        let exact_ln_term = UFix192::from_ratio(198, 49);
        assert_eq!(b_term.ln_m(), exact_ln_term);
        let inv_m_term = ufix192_to_f64(b_term.ln_m().exp_neg());
        let expected_inv_m_term = (-(198.0f64 / 49.0)).exp();
        assert!((inv_m_term - expected_inv_m_term).abs() < 1e-15);
        assert!(((1.0 / inv_m_term) - (198.0f64 / 49.0).exp()).abs() < 1e-12);
        assert!(((1.0 / inv_m_term) - 56.872750596117).abs() < 1e-10);

        // Fast scalar test at design terminal sigmas (sigma_s = 1.077e9, sigma_rt = 2.184e9):
        // (a) At v = 0, exact acceptance probability is 1/M_term ~= 0.017583.
        let s_s = 1_077_000_000u64;
        let s_rt = 2_184_000_000u64;
        let n_scalar = 30_000usize;
        let mut acc_t = 0usize;
        for _ in 0..n_scalar {
            if rej1_accept_joint2(&mut rng, 0, 0, s_s, 0, 0, s_rt, b_term) {
                acc_t += 1;
            }
        }
        let p_hat_t = (acc_t as f64) / (n_scalar as f64);
        let se_t = (expected_inv_m_term * (1.0 - expected_inv_m_term) / (n_scalar as f64)).sqrt();
        assert!(
            (p_hat_t - expected_inv_m_term).abs() < 5.0 * se_t,
            "Rej1-terminal scalar v=0: p_hat={p_hat_t:.5}, 1/M={expected_inv_m_term:.5}"
        );

        // (b) When exponent >= 0 (i.e. ln M + sum (2<z,v> - ||v||^2)/(2*sigma^2) <= 0), min(1, ...) == 1.
        let neg_inner = -5i128 * (s_s as i128) * (s_s as i128);
        for _ in 0..128 {
            assert!(rej1_accept_joint2(
                &mut rng,
                neg_inner,
                0,
                s_s,
                0,
                0,
                s_rt,
                b_term
            ));
        }

        // (c) Extreme signed i128 boundary inputs never overflow in Q191.192 accumulation.
        assert!(rej1_accept(&mut rng, i128::MIN, u128::MAX, 1, b_term));
        assert!(!rej1_accept(&mut rng, i128::MAX, 0, 1, b_term));

        // (d) RejBound::from_m_ratio agrees with from_ln_m_ratio.
        let b_m2 = RejBound::from_m_ratio(2, 1);
        assert!(ulp_diff(b_m2.ln_m(), UFix192::LN2) <= 4);
    }

    #[test]
    fn blinding_alphabets_uniformity_and_bounds() {
        // Verify design column counts.
        assert_eq!(cam_blind_cols(5), 165);
        assert_eq!(cam_blind_cols(6), 197);
        assert_eq!(crt_blind_cols(5, 8), 61);
        assert_eq!(crt_blind_cols(6, 8), 69);
        assert_eq!(crt_blind_cols(26, 17), 108);
        assert_eq!(crt_blind_cols(16, 9), 132);

        // 1. A_4 = {-2, -1, 0, 1}^64 range, chi-square uniformity, and equivalence with ell_b = 2.
        let mut rng_a4 = Shake256Rng::from_seed(b"test-a4", &test_seed(b"uniform-v1"));
        let mut rng_d2 = Shake256Rng::from_seed(b"test-a4", &test_seed(b"uniform-v1"));
        let m_rings = 1_000usize; // 64,000 coefficients
        let rings_a4 = sample_a4_vec(&mut rng_a4, m_rings);
        let rings_d2 = sample_crt_blinding_i16(&mut rng_d2, 2, m_rings);
        assert_eq!(rings_a4, rings_d2);

        let mut counts_a4 = [0usize; 4];
        for r in &rings_a4 {
            for &c in r {
                assert!((-2..=1).contains(&c));
                counts_a4[(c + 2) as usize] += 1;
            }
        }
        let expected_a4 = (m_rings * D) as f64 / 4.0;
        let chi2_a4: f64 = counts_a4
            .iter()
            .map(|&cnt| ((cnt as f64) - expected_a4).powi(2) / expected_a4)
            .sum();
        assert!(chi2_a4 < chi2_crit_001(3), "A_4 chi2={chi2_a4:.3}");

        // Camera domain-separated expansion matches direct SHAKE256("zkdrk-cam-blind-v2" || seed)
        // and depends on all 64 bytes of the secret seed.
        let cam_seed = [0x42u8; SECRET_SEED_BYTES];
        let cam_vec = sample_cam_blinding(&cam_seed, 165);
        assert_eq!(cam_vec.len(), 165);
        let mut cam_seed_hi_flip = cam_seed;
        cam_seed_hi_flip[SECRET_SEED_BYTES - 1] ^= 1;
        assert_ne!(cam_vec, sample_cam_blinding(&cam_seed_hi_flip, 165));
        let mut xof = Shake256::new();
        xof.absorb(CAM_BLIND_DOMAIN);
        xof.absorb(&cam_seed);
        let mut raw_bytes = vec![0u8; 165 * 16];
        xof.squeeze(&mut raw_bytes);
        for col in 0..165 {
            for k in 0..D {
                let b = raw_bytes[col * 16 + k / 4];
                let expected_c = (((b >> (2 * (k % 4))) & 3) as i16) - 2;
                assert_eq!(cam_vec[col][k], expected_c);
            }
        }

        // 2. Higher-radix D_{ell_b} = [-2^(ell_b-1), 2^(ell_b-1) - 1]^64 uniformity & i16/i32 parity.
        for &ell_b in &[7u32, 8, 9, 10, 13, 16, 17, 24, 30] {
            let crt_seed = test_seed(&ell_b.to_le_bytes());
            let mut r32 = Shake256Rng::from_seed(b"test-crt", &crt_seed);
            let vec32 = sample_crt_blinding_i32(&mut r32, ell_b, m_rings);
            if ell_b <= 16 {
                let mut r16 = Shake256Rng::from_seed(b"test-crt", &crt_seed);
                let vec16 = sample_crt_blinding_i16(&mut r16, ell_b, m_rings);
                for col in 0..m_rings {
                    for k in 0..D {
                        assert_eq!(vec32[col][k], vec16[col][k] as i32);
                    }
                }
            }
            let lo = -(1i32 << (ell_b - 1));
            let hi = (1i32 << (ell_b - 1)) - 1;
            let shift = ell_b - 4; // 16 uniform quantile bins over [0, 2^ell_b)
            let mut bins = [0usize; 16];
            for r in &vec32 {
                for &c in r {
                    assert!(
                        (lo..=hi).contains(&c),
                        "ell_b={ell_b}: coeff {c} outside [{lo}, {hi}]"
                    );
                    let shifted = (c - lo) as u32;
                    bins[(shifted >> shift) as usize] += 1;
                }
            }
            let exp_bin = (m_rings * D) as f64 / 16.0;
            let chi2: f64 = bins
                .iter()
                .map(|&cnt| ((cnt as f64) - exp_bin).powi(2) / exp_bin)
                .sum();
            assert!(
                chi2 < chi2_crit_001(15),
                "D_{{ell_b={ell_b}}} chi2={chi2:.3} >= crit"
            );
        }
    }

    #[test]
    fn avx512_and_fallback_dispatch_match() {
        let has_avx512 = crate::simd::with_no_avx512_env(None, crate::simd::avx512_allowed);
        if !has_avx512 {
            return;
        }
        for idx in 0..16u64 {
            let v = crate::simd::with_no_avx512_env(None, || ct_lookup_exp16(&EXP_TAB_FRAC_N0, idx));
            let fb =
                crate::simd::with_no_avx512_env(Some("1"), || ct_lookup_exp16(&EXP_TAB_FRAC_N0, idx));
            assert_eq!(v, fb, "ct_lookup_exp16 mismatch at idx={idx}");
        }
        for idx in 0..32u64 {
            let v = crate::simd::with_no_avx512_env(None, || ct_lookup_exp32(&EXP_TAB_INT5, idx));
            let fb =
                crate::simd::with_no_avx512_env(Some("1"), || ct_lookup_exp32(&EXP_TAB_INT5, idx));
            assert_eq!(v, fb, "ct_lookup_exp32 mismatch at idx={idx}");
        }
        for &(num, den) in &[(0u128, 1u128), (1, 1000), (7, 13), (19, 3), (31, 1)] {
            let x = UFix192::from_ratio(num, den);
            let v = crate::simd::with_no_avx512_env(None, || x.exp_neg_lt32());
            let fb = crate::simd::with_no_avx512_env(Some("1"), || x.exp_neg_lt32());
            assert_eq!(v, fb, "exp_neg_lt32 mismatch at {num}/{den}");
        }
        let gauss = DiscreteGaussian::new_centered(10_000);
        let mut rng_v = Shake256Rng::from_seed(b"zk-avx512-parity", &test_seed(b"v1"));
        let mut rng_fb = Shake256Rng::from_seed(b"zk-avx512-parity", &test_seed(b"v1"));
        let mut out_v = [0i64; 256];
        let mut out_fb = [0i64; 256];
        crate::simd::with_no_avx512_env(None, || gauss.sample_into(&mut rng_v, &mut out_v));
        crate::simd::with_no_avx512_env(Some("1"), || gauss.sample_into(&mut rng_fb, &mut out_fb));
        assert_eq!(out_v, out_fb);
        assert_eq!(rng_v.next_u64(), rng_fb.next_u64());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_and_scalar_dispatch_match() {
        if !crate::simd::avx2_allowed() {
            return;
        }
        for idx in 0..16u64 {
            let v = unsafe { ct_lookup_exp16_avx2(&EXP_TAB_FRAC_N0, idx) };
            let fb = ct_lookup_exp16_scalar(&EXP_TAB_FRAC_N0, idx);
            assert_eq!(v, fb, "avx2 ct_lookup_exp16 mismatch at idx={idx}");
        }
        for idx in 0..32u64 {
            let v = unsafe { ct_lookup_exp32_avx2(&EXP_TAB_INT5, idx) };
            let fb = ct_lookup_exp32_scalar(&EXP_TAB_INT5, idx);
            assert_eq!(v, fb, "avx2 ct_lookup_exp32 mismatch at idx={idx}");
        }
        for &(num, den) in &[(0u128, 1u128), (1, 1000), (7, 13), (19, 3), (31, 1)] {
            let x = UFix192::from_ratio(num, den);
            let v = unsafe { x.exp_neg_lt32_avx2() };
            let fb = {
                let r = UFix192([x.0[0], x.0[1], x.0[2] & 0x0000_FFFF_FFFF_FFFF, 0]);
                let w2 = x.0[2];
                let t3 = ct_lookup_exp16_scalar(&EXP_TAB_FRAC_N3, (w2 >> 48) & 15);
                let t2 = ct_lookup_exp16_scalar(&EXP_TAB_FRAC_N2, (w2 >> 52) & 15);
                let t1 = ct_lookup_exp16_scalar(&EXP_TAB_FRAC_N1, (w2 >> 56) & 15);
                let t0 = ct_lookup_exp16_scalar(&EXP_TAB_FRAC_N0, (w2 >> 60) & 15);
                let ti = ct_lookup_exp32_scalar(&EXP_TAB_INT5, x.0[3] & 31);
                t3.mul_unit(t2)
                    .mul_unit(t1.mul_unit(t0))
                    .mul_unit(UFix192::exp_neg_small_r16(r).mul_unit(ti))
            };
            assert_eq!(v, fb, "avx2 exp_neg_lt32 mismatch at {num}/{den}");
        }
        let gauss = DiscreteGaussian::new_centered(10_000);
        let mut rng_v = Shake256Rng::from_seed(b"zk-avx2-parity", &test_seed(b"v2"));
        let mut rng_fb = Shake256Rng::from_seed(b"zk-avx2-parity", &test_seed(b"v2"));
        let mut out_v = [0i64; 256];
        let mut out_fb = [0i64; 256];
        unsafe { gauss.sample_centered_int_into_avx2(&mut rng_v, &mut out_v) };
        for slot in &mut out_fb {
            *slot = gauss.sample_centered_int(&mut rng_fb);
        }
        assert_eq!(out_v, out_fb);
        assert_eq!(rng_v.next_u64(), rng_fb.next_u64());
    }

    #[test]
    fn secret_erasure_helpers_and_rng_zeroize() {
        let mut seed = [0xA5u8; SECRET_SEED_BYTES];
        zeroize_bytes(&mut seed);
        assert_eq!(seed, [0u8; SECRET_SEED_BYTES]);

        let mut r_cam = sample_cam_blinding(&[0x3Cu8; SECRET_SEED_BYTES], 4);
        assert!(r_cam.iter().any(|p| p.iter().any(|&c| c != 0)));
        zeroize_i16_polys(&mut r_cam);
        assert!(r_cam.iter().all(|p| p.iter().all(|&c| c == 0)));

        let mut wide = vec![[123_456i32; D]; 2];
        zeroize_i32_polys(&mut wide);
        assert!(wide.iter().all(|p| p.iter().all(|&c| c == 0)));

        let mut rng = Shake256Rng::from_seed(b"zeroize-check", &[0x7Fu8; SECRET_SEED_BYTES]);
        let _ = rng.next_u64();
        assert!(rng.buf.iter().any(|&b| b != 0));
        rng.zeroize();
        assert_eq!(rng.buf, [0u8; SHAKE256_RATE]);
        assert_eq!(rng.pos, SHAKE256_RATE);
    }
}
