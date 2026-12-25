//! Register-resident degree-4 NTT slot multiply-accumulate and SIMD NTT/INTT kernels for
//! Level-0 relation aggregation, shared-matrix row sums, and verifier column folding.
//!
//! Keeping the 9 Karatsuba-9 channel accumulators inside SIMD vector registers across all terms
//! of a column and performing channel modular reduction, Karatsuba-9 interpolation, and
//! `(X^4 - psi_s)` slot folding directly in vector registers avoids per-column multi-kilobyte
//! accumulator zeroing, scalar 128/192-bit reductions, and wide-store-to-narrow-load forwarding
//! stalls. Every kernel returns the unique canonical residue in `[0, P)^64`.

use crate::field::F;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::field::P;
use crate::mac16::{RqNtt, RqNttAcc};
use crate::ring::{Rq, D};

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const EPSILON: u64 = (1u64 << 32) + 31;

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const MASK32: u64 = 0xFFFF_FFFF;

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
const MASK52: u64 = (1u64 << 52) - 1;

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
const MASK12: u64 = 0xFFF;

/// Exact residue `2^104 mod P = (1 << 45) + 7936` (`< 2^46 < 2^52`) for 52-bit IFMA reduction.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
const K104: u64 = (1u64 << 45) + 7936;

/// Maximum number of pairs accumulated in registers before reducing a chunk (`<= 1024` keeps
/// both 52-bit IFMA limbs and 32-bit 2-limb `(lo, mid)` accumulators well within `u64` bounds).
const REG_CHUNK_LIMIT: usize = 1024;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
pub(crate) const fn neon_u22_chunk_limit() -> usize {
    REG_CHUNK_LIMIT
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
const fn canon_const(x: u64) -> u64 {
    if x >= P {
        x - P
    } else {
        x
    }
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
const fn reduce128_const(x: u128) -> u64 {
    let t = (x as u64 as u128) + (x >> 64) * (EPSILON as u128);
    let t = (t as u64 as u128) + (t >> 64) * (EPSILON as u128);
    let (lo, carry) = (t as u64).overflowing_add((t >> 64) as u64 * EPSILON);
    canon_const(if carry { lo + EPSILON } else { lo })
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
const fn mul_const(a: u64, b: u64) -> u64 {
    reduce128_const(crate::field::mul_wide(a, b))
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
const fn pow_const(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mul_const(acc, base);
        }
        base = mul_const(base, base);
        exp >>= 1;
    }
    acc
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const ZETA: u64 = pow_const(3, (P - 1) / 32);

#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const INV_16: F = F(pow_const(16, P - 2));

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const fn build_zeta_pows() -> [F; 32] {
    let mut out = [F::ZERO; 32];
    let mut cur = 1u64;
    let mut i = 0;
    while i < 32 {
        out[i] = F(cur);
        cur = mul_const(cur, ZETA);
        i += 1;
    }
    out
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const ZETA_POW: [F; 32] = build_zeta_pows();

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const fn bitrev(x: usize, bits: usize) -> usize {
    let mut r = 0usize;
    let mut i = 0;
    while i < bits {
        r = (r << 1) | ((x >> i) & 1);
        i += 1;
    }
    r
}

#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const FWD_L0: F = ZETA_POW[8];
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const FWD_L1: [F; 2] = [ZETA_POW[4], ZETA_POW[12]];
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const FWD_L2: [F; 4] = [ZETA_POW[2], ZETA_POW[10], ZETA_POW[6], ZETA_POW[14]];
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const FWD_L3: [F; 8] = [
    ZETA_POW[1],
    ZETA_POW[9],
    ZETA_POW[5],
    ZETA_POW[13],
    ZETA_POW[3],
    ZETA_POW[11],
    ZETA_POW[7],
    ZETA_POW[15],
];

#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const INV_L3: [F; 8] = [
    ZETA_POW[31],
    ZETA_POW[23],
    ZETA_POW[27],
    ZETA_POW[19],
    ZETA_POW[29],
    ZETA_POW[21],
    ZETA_POW[25],
    ZETA_POW[17],
];
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const INV_L2: [F; 4] = [ZETA_POW[30], ZETA_POW[22], ZETA_POW[26], ZETA_POW[18]];
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const INV_L1: [F; 2] = [ZETA_POW[28], ZETA_POW[20]];
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const INV_L0_SCALED: F = F(mul_const(INV_16.0, ZETA_POW[24].0));

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const fn build_slot_psis_u64() -> [u64; 16] {
    let mut out = [0u64; 16];
    let mut s = 0;
    while s < 16 {
        let exp = (2 * bitrev(s, 4) + 1) & 31;
        out[s] = ZETA_POW[exp].0;
        s += 1;
    }
    out
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SLOT_PSIS_U64: [u64; 16] = build_slot_psis_u64();

#[inline]
fn add_rq_ntt_in_place(dst: &mut RqNtt, src: &RqNtt) {
    for k in 0..D {
        dst.0[k] = dst.0[k].add(src.0[k]);
    }
}

/// Whether any `ZKD_A64_L0_*` environment variable was explicitly provided for this process.
#[cfg(target_arch = "aarch64")]
pub fn a64_l0_has_env_override() -> bool {
    static OVERRIDDEN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OVERRIDDEN.get_or_init(|| {
        [
            "ZKD_A64_L0_MAC",
            "ZKD_A64_L0_POLY4",
            "ZKD_A64_L0_NTT",
            "ZKD_A64_L0_AES",
            "ZKD_A64_L0_LIFT_RED",
            "ZKD_A64_L0_FOLDED_PHIC",
            "ZKD_A64_L0_TOWER_COMB3",
        ]
        .iter()
        .any(|k| std::env::var_os(k).is_some())
    })
}

/// On macOS AArch64 targets (Apple Silicon, built without `cfg(zkd_slow_mul64)`), preserve the
/// baseline Level-0 execution flow unless an explicit `ZKD_A64_L0_*` override was requested.
/// Other AArch64 targets use the folded flow, which avoids a separate pass over the block NTTs.
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn a64_l0_legacy_flow() -> bool {
    cfg!(target_os = "macos") && !cfg!(zkd_slow_mul64) && !a64_l0_has_env_override()
}

/// Selectable AArch64 NTT slot-MAC implementation (`ZKD_A64_L0_MAC`).
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum A64L0Mac {
    /// Hybrid default for `zkd_slow_mul64`: pre-split 22-bit NEON `umlal` where left operands are
    /// prepared once and reused (`k >= 4`), 2-lane 32-bit NEON at `k == 1`, and `kara_reg`
    /// otherwise (`auto`).
    Auto,
    /// Pre-split 22-bit NEON `umlal` where left operands are prepared once, `kara_reg` otherwise
    /// (`prepped_neon_u22`).
    PreppedNeonU22,
    /// 2-slot NEON 22-bit 3-limb Karatsuba using on-the-fly limb splitting (`neon_u22`).
    NeonU22,
    /// Slot-wise register-resident scalar Karatsuba-9 (`kara_reg`).
    KaraReg,
    /// Baseline `RqNttAcc` (`Kara9NttAcc` / `Schoolbook`, `kara_acc`).
    KaraAcc,
    /// 2-slot NEON 32-bit 2-limb `umull` (`neon_u32`).
    NeonU32,
}

#[cfg(target_arch = "aarch64")]
pub fn a64_l0_mac() -> A64L0Mac {
    static KIND: std::sync::OnceLock<A64L0Mac> = std::sync::OnceLock::new();
    *KIND.get_or_init(|| match std::env::var("ZKD_A64_L0_MAC").ok().as_deref() {
        Some("auto") => A64L0Mac::Auto,
        Some("prepped_neon_u22") => A64L0Mac::PreppedNeonU22,
        Some("neon_u22") => A64L0Mac::NeonU22,
        Some("kara_reg") => A64L0Mac::KaraReg,
        Some("kara_acc") => A64L0Mac::KaraAcc,
        Some("neon_u32") => A64L0Mac::NeonU32,
        _ => {
            if cfg!(zkd_slow_mul64)
                && crate::mac16::a64_ntt_mac() == crate::mac16::A64NttMac::Karatsuba
            {
                A64L0Mac::Auto
            } else {
                A64L0Mac::KaraAcc
            }
        }
    })
}

/// Whether reusable left `RqNtt` multipliers should be pre-split into [`neon_u22::PreppedNttU22`].
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn a64_l0_use_prepped_u22() -> bool {
    !a64_l0_legacy_flow()
        && matches!(
            a64_l0_mac(),
            A64L0Mac::Auto | A64L0Mac::PreppedNeonU22 | A64L0Mac::NeonU22
        )
}

/// Selectable AArch64 4-polynomial linear-combination kernel (`ZKD_A64_L0_POLY4`).
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum A64L0Poly4 {
    /// 4-lane NEON 22-bit 3-limb Karatsuba with pre-split polynomial limbs (`neon_u22`).
    NeonU22,
    /// Scalar 192-bit wide multiply-accumulate (`scalar`).
    Scalar,
    /// 2-lane NEON 32-bit 2-limb `umull` (`neon_u32`).
    NeonU32,
}

#[cfg(target_arch = "aarch64")]
pub fn a64_l0_poly4() -> A64L0Poly4 {
    static KIND: std::sync::OnceLock<A64L0Poly4> = std::sync::OnceLock::new();
    *KIND.get_or_init(|| match std::env::var("ZKD_A64_L0_POLY4").ok().as_deref() {
        Some("neon_u22") | Some("prepped_neon_u22") => A64L0Poly4::NeonU22,
        Some("scalar") => A64L0Poly4::Scalar,
        Some("neon_u32") => A64L0Poly4::NeonU32,
        _ => {
            if cfg!(zkd_slow_mul64) {
                A64L0Poly4::NeonU32
            } else {
                A64L0Poly4::Scalar
            }
        }
    })
}

/// Selectable AArch64 forward/inverse/scale NTT kernel (`ZKD_A64_L0_NTT`).
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum A64L0Ntt {
    /// Scalar 3-multiply `tw_mul` butterflies in [`RqNtt`] (`scalar`).
    Scalar,
    /// 2-lane NEON 32-bit 2-limb butterflies (`neon_u32`).
    NeonU32,
}

#[cfg(target_arch = "aarch64")]
pub fn a64_l0_ntt() -> A64L0Ntt {
    static KIND: std::sync::OnceLock<A64L0Ntt> = std::sync::OnceLock::new();
    *KIND.get_or_init(|| match std::env::var("ZKD_A64_L0_NTT").ok().as_deref() {
        Some("neon_u32") => A64L0Ntt::NeonU32,
        _ => A64L0Ntt::Scalar,
    })
}

/// Selectable AArch64 AES-128-CTR batch width (`ZKD_A64_L0_AES`).
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum A64L0Aes {
    /// 8-block register-counter batching + NEON `< P` check (`8way`).
    EightWay,
    /// 4-block fused `AESE`+`AESMC` batching (`4way`).
    FourWay,
}

#[cfg(target_arch = "aarch64")]
pub fn a64_l0_aes() -> A64L0Aes {
    static KIND: std::sync::OnceLock<A64L0Aes> = std::sync::OnceLock::new();
    *KIND.get_or_init(|| match std::env::var("ZKD_A64_L0_AES").ok().as_deref() {
        Some("8way") => A64L0Aes::EightWay,
        _ => A64L0Aes::FourWay,
    })
}

/// Selectable AArch64 packed-lift modular reduction (`ZKD_A64_L0_LIFT_RED`).
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum A64L0LiftRed {
    /// Multiply-free 64-bit shift-add fold (`shift`).
    Shift,
    /// 128-bit `reduce_u128` (`u128`).
    U128,
}

#[cfg(target_arch = "aarch64")]
pub fn a64_l0_lift_red() -> A64L0LiftRed {
    static KIND: std::sync::OnceLock<A64L0LiftRed> = std::sync::OnceLock::new();
    *KIND.get_or_init(|| match std::env::var("ZKD_A64_L0_LIFT_RED").ok().as_deref() {
        Some("shift") => A64L0LiftRed::Shift,
        _ => A64L0LiftRed::U128,
    })
}

/// Whether AArch64 verifier/upstream tower folds fuse `c_ntt` directly into `phi_c`
/// (`ZKD_A64_L0_FOLDED_PHIC=0|1`; default on, except on macOS, where the sequential `block_ntt`
/// pass is kept).
#[cfg(target_arch = "aarch64")]
pub fn a64_l0_folded_phic() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ZKD_A64_L0_FOLDED_PHIC").ok().as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => !cfg!(target_os = "macos"),
    })
}

/// Whether AArch64 sequential tower aggregation pre-multiplies `alpha_lift[k] * block_ntt[k][j]`
/// across the 2048-element block and combines the 3 scalar `gamma` weights via 2-lane NEON
/// (`ZKD_A64_L0_TOWER_COMB3=0|1`).
#[cfg(target_arch = "aarch64")]
pub fn a64_l0_tower_comb3() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ZKD_A64_L0_TOWER_COMB3").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => cfg!(zkd_slow_mul64),
    })
}

/// Forward 4-layer radix-2 negacyclic NTT (`Rq -> RqNtt`), dispatching to AVX-512F/AVX2 on
/// x86-64, selectable scalar `tw_mul` or 2-lane NEON on AArch64, and 2-lane SIMD128 on WebAssembly.
#[inline]
pub(crate) fn rq_forward(a: &Rq) -> RqNtt {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if !a64_l0_legacy_flow() && a64_l0_ntt() == A64L0Ntt::NeonU32 {
            // SAFETY: NEON (`asimd`) is baseline on little-endian `aarch64`.
            return unsafe { neon::forward_neon(a) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if crate::mac16::wasm_simd_enabled() {
            return wasm::forward_wasm(a);
        }
    }
    RqNtt::forward(a)
}

/// Inverse 4-layer Gentleman--Sande negacyclic NTT (`RqNtt -> Rq`), matching [`RqNtt::inverse`]
/// bit-for-bit.
#[inline]
pub(crate) fn rq_inverse(src: &RqNtt) -> Rq {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if !a64_l0_legacy_flow() && a64_l0_ntt() == A64L0Ntt::NeonU32 {
            // SAFETY: NEON (`asimd`) is baseline on little-endian `aarch64`.
            return unsafe { neon::inverse_neon(src) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if crate::mac16::wasm_simd_enabled() {
            return wasm::inverse_wasm(src);
        }
    }
    src.inverse()
}

/// Scale all 64 evaluation-domain coefficients by a base-field scalar `s in F_q`.
#[inline]
pub(crate) fn rq_ntt_scale(src: &RqNtt, s: F) -> RqNtt {
    if s == F::ONE {
        return *src;
    }
    if s == F::ZERO {
        return RqNtt::zero();
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if !a64_l0_legacy_flow() && a64_l0_ntt() == A64L0Ntt::NeonU32 {
            // SAFETY: NEON (`asimd`) is baseline on little-endian `aarch64`.
            return unsafe { neon::scale_neon(src, s) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if crate::mac16::wasm_simd_enabled() {
            return wasm::scale_wasm(src, s);
        }
    }
    src.scale(s)
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx2_l0_opt_enabled() -> bool {
    #[cfg(all(
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() || crate::simd::avx512_allowed() {
        return false;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_ok = *ENABLED
        .get_or_init(|| std::env::var_os("ZKD_NO_AVX2_L0").as_deref() != Some("1".as_ref()));
    env_ok && crate::simd::avx2_allowed()
}

/// `dst = dst + s * src` in evaluation form (canonical coefficients, matching `F::mul` and
/// `F::add`), fused into one pass on AVX-512F and AVX2.
#[inline]
pub(crate) fn add_scaled_rq_ntt(dst: &mut RqNtt, src: &RqNtt, s: F) {
    if s == F::ZERO {
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::avx512_allowed() {
        // SAFETY: AVX-512F support was verified above.
        unsafe { x86_avx512f::add_scaled_avx512f(dst, src, s) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_l0_opt_enabled() {
        // SAFETY: AVX2 support was verified above.
        unsafe { x86_avx2::add_scaled_avx2(dst, src, s) };
        return;
    }
    add_rq_ntt_in_place(dst, &rq_ntt_scale(src, s));
}

/// Whether [`mac4_rq_into`] dispatches to a dedicated SIMD kernel (2-lane NEON on AArch64 when
/// `ZKD_A64_L0_POLY4=neon_u32|neon_u22`, or 2-lane SIMD128 on WebAssembly).
#[inline]
pub(crate) fn has_fast_mac4_rq() -> bool {
    if crate::rel::use_legacy_l0_flow() {
        return false;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        return matches!(a64_l0_poly4(), A64L0Poly4::NeonU22 | A64L0Poly4::NeonU32);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return crate::mac16::wasm_simd_enabled();
    }
    #[allow(unreachable_code)]
    false
}

/// Accumulate `dst[k] = (dst[k] + sum_{c=0..4} w[c] * g_raw[c][k]) mod P` for `k in 0..64`
/// with canonical inputs (`dst[k] < P`, `w[c] < P`, `g_raw[c][k] < P`), matching scalar `F_q`
/// bit-for-bit.
#[inline]
pub(crate) fn mac4_rq_into(dst: &mut [F; D], w: [u64; 4], g_raw: &[[u64; D]; 4]) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if !a64_l0_legacy_flow() {
        match a64_l0_poly4() {
            A64L0Poly4::NeonU22 => {
                // SAFETY: NEON (`asimd`) is baseline on little-endian `aarch64`.
                unsafe { neon_u22::mac4_rq_raw_neon_u22(dst, w, g_raw) };
                return;
            }
            A64L0Poly4::NeonU32 => {
                // SAFETY: NEON (`asimd`) is baseline on little-endian `aarch64`.
                unsafe { neon::mac4_rq_neon(dst, w, g_raw) };
                return;
            }
            A64L0Poly4::Scalar => {}
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if crate::mac16::wasm_simd_enabled() {
        wasm::mac4_rq_wasm(dst, w, g_raw);
        return;
    }
    for (k, d) in dst.iter_mut().enumerate() {
        let mut acc = *d;
        for c in 0..4 {
            acc = acc.add(F(w[c]).mul(F(g_raw[c][k])));
        }
        *d = acc;
    }
}

/// Batch forward-NTT of an `Rq` slice in parallel using [`rq_forward`].
pub(crate) fn forward_rq_slice_par(v: &[Rq], threads: usize) -> Vec<RqNtt> {
    #[cfg(target_arch = "x86_64")]
    {
        crate::mac16::forward_rq_slice_par(v, threads)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        if v.is_empty() {
            return Vec::new();
        }
        #[cfg(target_arch = "aarch64")]
        if a64_l0_legacy_flow() {
            return v.iter().map(RqNtt::forward).collect();
        }
        let workers = threads.max(1).min(v.len());
        let mut out = crate::pool::alloc_uninit_vec::<RqNtt>(v.len());
        if workers <= 1 || v.len() < 512 {
            for (d, src) in out.iter_mut().zip(v.iter()) {
                d.write(rq_forward(src));
            }
        } else {
            let chunk = crate::pool::split_len(v.len(), workers);
            crate::pool::par_chunks_mut(workers, &mut out, chunk, |c, dst| {
                let lo = c * chunk;
                let len = dst.len();
                for (d, src) in dst.iter_mut().zip(v[lo..lo + len].iter()) {
                    d.write(rq_forward(src));
                }
            });
        }
        // SAFETY: Every slot in `out` was initialized above.
        unsafe { crate::pool::assume_init_vec(out) }
    }
}

/// Compute `sum_{(a, b) in refs} a * b + sum_{(a, b) in owned} a * b` in `RqNtt` using
/// register-resident SIMD slot accumulators and vectorized modular finish.
#[inline]
pub(crate) fn mac_refs_and_owned_ntt(
    refs: &[(&RqNtt, &RqNtt)],
    owned: &[(&RqNtt, RqNtt)],
) -> RqNtt {
    let total = refs.len() + owned.len();
    if total == 0 {
        return RqNtt::zero();
    }
    if total > REG_CHUNK_LIMIT {
        return mac_refs_and_owned_ntt_chunked(refs, owned);
    }
    mac_refs_and_owned_ntt_bounded(refs, owned)
}

#[cold]
#[inline(never)]
fn mac_refs_and_owned_ntt_chunked(
    refs: &[(&RqNtt, &RqNtt)],
    owned: &[(&RqNtt, RqNtt)],
) -> RqNtt {
    let mut acc = RqNtt::zero();
    for chunk in refs.chunks(REG_CHUNK_LIMIT) {
        let part = mac_refs_and_owned_ntt_bounded(chunk, &[]);
        add_rq_ntt_in_place(&mut acc, &part);
    }
    for chunk in owned.chunks(REG_CHUNK_LIMIT) {
        let part = mac_refs_and_owned_ntt_bounded(&[], chunk);
        add_rq_ntt_in_place(&mut acc, &part);
    }
    acc
}

#[inline]
fn mac_refs_and_owned_ntt_bounded(
    refs: &[(&RqNtt, &RqNtt)],
    owned: &[(&RqNtt, RqNtt)],
) -> RqNtt {
    debug_assert!(refs.len() + owned.len() <= REG_CHUNK_LIMIT);
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    {
        if crate::simd::ifma_allowed() {
            // SAFETY: AVX-512F + AVX-512IFMA verified above; `total <= REG_CHUNK_LIMIT`.
            return unsafe { x86_ifma::mac_refs_owned_ifma(refs, owned) };
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: AVX-512F verified above; `total <= REG_CHUNK_LIMIT`.
            return unsafe { x86_avx512f::mac_refs_owned_avx512f(refs, owned) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_l0_opt_enabled() {
            // SAFETY: AVX2 verified above.
            return unsafe { x86_avx2::mac_refs_owned_avx2_4limb(refs, owned) };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: AVX2 verified above; `total <= REG_CHUNK_LIMIT`.
            return unsafe { x86_avx2::mac_refs_owned_avx2(refs, owned) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if !a64_l0_legacy_flow() {
        match a64_l0_mac() {
            A64L0Mac::Auto => {
                if refs.len() + owned.len() == 1 {
                    // SAFETY: NEON is baseline on little-endian `aarch64`; `total <= REG_CHUNK_LIMIT`.
                    return unsafe { neon::mac_refs_owned_neon(refs, owned) };
                }
                return kara_reg::mac_refs_owned_kara_reg(refs, owned);
            }
            A64L0Mac::PreppedNeonU22 | A64L0Mac::KaraReg => {
                return kara_reg::mac_refs_owned_kara_reg(refs, owned);
            }
            A64L0Mac::NeonU22 => {
                // SAFETY: NEON is baseline on little-endian `aarch64`; `total <= REG_CHUNK_LIMIT`.
                return unsafe { neon_u22::mac_refs_owned_neon_u22(refs, owned) };
            }
            A64L0Mac::NeonU32 => {
                // SAFETY: NEON is baseline on little-endian `aarch64`; `total <= REG_CHUNK_LIMIT`.
                return unsafe { neon::mac_refs_owned_neon(refs, owned) };
            }
            A64L0Mac::KaraAcc => {}
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if crate::mac16::wasm_simd_enabled() {
            return wasm::mac_refs_owned_wasm(refs, owned);
        }
    }
    let mut acc = RqNttAcc::new();
    for &(a, b) in refs {
        acc.mac(a, b);
    }
    for (a, b) in owned {
        acc.mac(a, b);
    }
    acc.finish_ntt()
}

/// Compute `sum_{(a, b) in pairs} a * b` and apply the inverse NTT (`RqNtt -> Rq`).
#[inline]
pub(crate) fn mac_pairs_rq(pairs: &[(&RqNtt, &RqNtt)]) -> Rq {
    if pairs.is_empty() {
        return Rq::zero();
    }
    rq_inverse(&mac_refs_and_owned_ntt(pairs, &[]))
}

/// Compute `sum_{(a, b) in refs} a * b + sum_{(a, b) in owned} a * b` and apply the inverse NTT.
#[inline]
pub(crate) fn mac_refs_and_owned_rq(
    refs: &[(&RqNtt, &RqNtt)],
    owned: &[(&RqNtt, RqNtt)],
) -> Rq {
    if refs.is_empty() && owned.is_empty() {
        return Rq::zero();
    }
    rq_inverse(&mac_refs_and_owned_ntt(refs, owned))
}

/// Compute `sum_i a[i] * b[i]` in `RqNtt` over two contiguous slices of equal length.
#[inline]
pub(crate) fn mac_slices_ntt(a: &[RqNtt], b: &[RqNtt]) -> RqNtt {
    assert_eq!(a.len(), b.len(), "mac_slices_ntt lengths must match");
    if a.is_empty() {
        return RqNtt::zero();
    }
    if a.len() > REG_CHUNK_LIMIT {
        return mac_slices_ntt_chunked(a, b);
    }
    mac_slices_ntt_bounded(a, b)
}

#[cold]
#[inline(never)]
fn mac_slices_ntt_chunked(a: &[RqNtt], b: &[RqNtt]) -> RqNtt {
    let mut acc = RqNtt::zero();
    for (ac, bc) in a.chunks(REG_CHUNK_LIMIT).zip(b.chunks(REG_CHUNK_LIMIT)) {
        let part = mac_slices_ntt_bounded(ac, bc);
        add_rq_ntt_in_place(&mut acc, &part);
    }
    acc
}

#[inline]
fn mac_slices_ntt_bounded(a: &[RqNtt], b: &[RqNtt]) -> RqNtt {
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(a.len() <= REG_CHUNK_LIMIT);
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    {
        if crate::simd::ifma_allowed() {
            // SAFETY: AVX-512F + AVX-512IFMA verified above; `a.len() <= REG_CHUNK_LIMIT`.
            return unsafe { x86_ifma::mac_slices_ifma(a, b) };
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: AVX-512F verified above; `a.len() <= REG_CHUNK_LIMIT`.
            return unsafe { x86_avx512f::mac_slices_avx512f(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_l0_opt_enabled() {
            // SAFETY: AVX2 verified above.
            return unsafe { x86_avx2::mac_slices_avx2_4limb(a, b) };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: AVX2 verified above; `a.len() <= REG_CHUNK_LIMIT`.
            return unsafe { x86_avx2::mac_slices_avx2(a, b) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if !a64_l0_legacy_flow() {
        match a64_l0_mac() {
            A64L0Mac::Auto => {
                if a.len() == 1 {
                    // SAFETY: NEON is baseline on little-endian `aarch64`; `a.len() <= REG_CHUNK_LIMIT`.
                    return unsafe { neon::mac_slices_neon(a, b) };
                }
                return kara_reg::mac_slices_kara_reg(a, b);
            }
            A64L0Mac::PreppedNeonU22 | A64L0Mac::KaraReg => {
                return kara_reg::mac_slices_kara_reg(a, b);
            }
            A64L0Mac::NeonU22 => {
                // SAFETY: NEON is baseline on little-endian `aarch64`; `a.len() <= REG_CHUNK_LIMIT`.
                return unsafe { neon_u22::mac_slices_neon_u22(a, b) };
            }
            A64L0Mac::NeonU32 => {
                // SAFETY: NEON is baseline on little-endian `aarch64`; `a.len() <= REG_CHUNK_LIMIT`.
                return unsafe { neon::mac_slices_neon(a, b) };
            }
            A64L0Mac::KaraAcc => {}
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if crate::mac16::wasm_simd_enabled() {
            return wasm::mac_slices_wasm(a, b);
        }
    }
    let mut acc = RqNttAcc::new();
    acc.mac_slice(a, b);
    acc.finish_ntt()
}

/// Compute `sum_i a[i] * b[i]` and apply the inverse NTT (`RqNtt -> Rq`).
#[inline]
pub(crate) fn mac_slices_rq(a: &[RqNtt], b: &[RqNtt]) -> Rq {
    if a.is_empty() {
        return Rq::zero();
    }
    rq_inverse(&mac_slices_ntt(a, b))
}

/// Incremental prefix sums `out[i] = sum_{a < k_i} beta_ntt[a] * b_col[a]` for each
/// `(i, &(k_i, len_i))` in `needs` (sorted by `k_i`) with `k_i <= b_col.len()` and `len_i > col_j`.
///
/// Keeps the Karatsuba-9 accumulators live in SIMD registers across successive prefix ranks `k_i`
/// so each matrix entry `(a, col_j)` is multiplied once even when several objects request
/// different prefix ranks of the same shared public matrix.
#[inline]
pub(crate) fn prefix_sums_ntt(
    beta_ntt: &[RqNtt],
    b_col: &[RqNtt],
    needs: &[(usize, usize)],
    col_j: usize,
    out: &mut [RqNtt],
) {
    let kmax = b_col.len();
    debug_assert!(beta_ntt.len() >= kmax);
    debug_assert_eq!(needs.len(), out.len());
    if kmax == 0 {
        return;
    }
    if kmax > REG_CHUNK_LIMIT {
        for (i, &(k, len)) in needs.iter().enumerate() {
            if k > kmax {
                break;
            }
            if len > col_j {
                out[i] = mac_slices_ntt(&beta_ntt[..k], &b_col[..k]);
            }
        }
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    {
        if crate::simd::ifma_allowed() {
            // SAFETY: AVX-512F + AVX-512IFMA verified above; `kmax <= REG_CHUNK_LIMIT`.
            unsafe { x86_ifma::prefix_sums_ifma(beta_ntt, b_col, needs, col_j, out) };
            return;
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: AVX-512F verified above; `kmax <= REG_CHUNK_LIMIT`.
            unsafe { x86_avx512f::prefix_sums_avx512f(beta_ntt, b_col, needs, col_j, out) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_l0_opt_enabled() && needs.len() <= 16 {
            // SAFETY: AVX2 verified above; `needs.len() <= 16`.
            unsafe { x86_avx2::prefix_sums_avx2_4limb(beta_ntt, b_col, needs, col_j, out) };
            return;
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: AVX2 verified above; `kmax <= REG_CHUNK_LIMIT`.
            unsafe { x86_avx2::prefix_sums_avx2(beta_ntt, b_col, needs, col_j, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if !a64_l0_legacy_flow() {
        match a64_l0_mac() {
            A64L0Mac::Auto | A64L0Mac::PreppedNeonU22 | A64L0Mac::KaraReg => {
                if let &[(k, len)] = needs {
                    if k <= kmax && len > col_j {
                        out[0] = mac_slices_ntt(&beta_ntt[..k], &b_col[..k]);
                    }
                    return;
                }
                kara_reg::prefix_sums_kara_reg(beta_ntt, b_col, needs, col_j, out);
                return;
            }
            A64L0Mac::NeonU22 => {
                // SAFETY: NEON is baseline on little-endian `aarch64`; `kmax <= REG_CHUNK_LIMIT`.
                unsafe { neon_u22::prefix_sums_neon_u22(beta_ntt, b_col, needs, col_j, out) };
                return;
            }
            A64L0Mac::NeonU32 => {
                // SAFETY: NEON is baseline on little-endian `aarch64`; `kmax <= REG_CHUNK_LIMIT`.
                unsafe { neon::prefix_sums_neon(beta_ntt, b_col, needs, col_j, out) };
                return;
            }
            A64L0Mac::KaraAcc => {}
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if crate::mac16::wasm_simd_enabled() {
            wasm::prefix_sums_wasm(beta_ntt, b_col, needs, col_j, out);
            return;
        }
    }
    let mut acc = RqNttAcc::new();
    let mut done = 0usize;
    for (i, &(k, len)) in needs.iter().enumerate() {
        if k > kmax {
            break;
        }
        if k > done {
            acc.mac_slice(&beta_ntt[done..k], &b_col[done..k]);
            done = k;
        }
        if len > col_j {
            out[i] = acc.finish_ntt();
        }
    }
}

/// Hybrid AArch64 MAC over `(a_raw, a_prep, b)` triples: uses 2-lane `neon_u32` at `total == 1`,
/// `kara_reg` at `total in 2..=3` (when `Auto`), and pre-split `neon_u22` `umlal` at `total >= 4`
/// (or whenever `PreppedNeonU22` / `NeonU22` was explicitly selected).
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
pub(crate) fn mac_hybrid_ntt(
    refs: &[(&RqNtt, &neon_u22::PreppedNttU22, &RqNtt)],
    owned: &[(&RqNtt, &neon_u22::PreppedNttU22, RqNtt)],
) -> RqNtt {
    let total = refs.len() + owned.len();
    if total == 0 {
        return RqNtt::zero();
    }
    if a64_l0_mac() == A64L0Mac::Auto && total < 4 {
        if total == 1 {
            return match (refs.first(), owned.first()) {
                (Some(&(a, _, b)), _) => unsafe {
                    neon::mac_slices_neon(core::slice::from_ref(a), core::slice::from_ref(b))
                },
                (_, Some((a, _, b))) => unsafe {
                    neon::mac_slices_neon(core::slice::from_ref(*a), core::slice::from_ref(b))
                },
                _ => unreachable!(),
            };
        }
        return kara_reg::mac_triples_kara_reg(refs, owned);
    }
    neon_u22::mac_prepped_triples(refs, owned)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
pub(crate) fn mac_hybrid_rq(
    refs: &[(&RqNtt, &neon_u22::PreppedNttU22, &RqNtt)],
    owned: &[(&RqNtt, &neon_u22::PreppedNttU22, RqNtt)],
) -> Rq {
    if refs.is_empty() && owned.is_empty() {
        return Rq::zero();
    }
    rq_inverse(&mac_hybrid_ntt(refs, owned))
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
pub(crate) fn mac_hybrid_refs_rq(
    refs: &[(&RqNtt, &neon_u22::PreppedNttU22, &RqNtt)],
) -> Rq {
    mac_hybrid_rq(refs, &[])
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
pub(crate) fn mac_hybrid_slice_ntt(
    a_raw: &[RqNtt],
    a_prep: Option<&[neon_u22::PreppedNttU22]>,
    b: &[RqNtt],
) -> RqNtt {
    assert_eq!(a_raw.len(), b.len());
    let len = a_raw.len();
    if len == 0 {
        return RqNtt::zero();
    }
    if let Some(prep) = a_prep {
        assert_eq!(prep.len(), len);
        if !(a64_l0_mac() == A64L0Mac::Auto && len < 4) {
            if len <= REG_CHUNK_LIMIT {
                // SAFETY: NEON is baseline on little-endian `aarch64`; `len <= REG_CHUNK_LIMIT`.
                return unsafe { neon_u22::mac_prepped_slice_neon_u22(prep, b) };
            }
            let mut acc = RqNtt::zero();
            for (pc, bc) in prep.chunks(REG_CHUNK_LIMIT).zip(b.chunks(REG_CHUNK_LIMIT)) {
                let part = unsafe { neon_u22::mac_prepped_slice_neon_u22(pc, bc) };
                add_rq_ntt_in_place(&mut acc, &part);
            }
            return acc;
        }
    }
    mac_slices_ntt(a_raw, b)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
pub(crate) fn mac_hybrid_slice_rq(
    a_raw: &[RqNtt],
    a_prep: Option<&[neon_u22::PreppedNttU22]>,
    b: &[RqNtt],
) -> Rq {
    if a_raw.is_empty() {
        return Rq::zero();
    }
    rq_inverse(&mac_hybrid_slice_ntt(a_raw, a_prep, b))
}

// ============================================================================
// x86-64 AVX-512IFMA 8-slot register-resident Karatsuba-9 MAC + ZMM finish
// ============================================================================

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
mod x86_ifma {
    use super::{EPSILON, K104, MASK12, MASK52, SLOT_PSIS_U64};
    use crate::field::{F, P};
    use crate::mac16::RqNtt;
    use crate::ring::D;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn load_transpose_8slots(
        ptr: *const u64,
        idx01: __m512i,
        idx23: __m512i,
    ) -> (__m512i, __m512i, __m512i, __m512i) {
        let z0 = _mm512_loadu_si512(ptr as *const __m512i);
        let z1 = _mm512_loadu_si512(ptr.add(8) as *const __m512i);
        let z2 = _mm512_loadu_si512(ptr.add(16) as *const __m512i);
        let z3 = _mm512_loadu_si512(ptr.add(24) as *const __m512i);

        let t0 = _mm512_permutex2var_epi64(z0, idx01, z1);
        let t1 = _mm512_permutex2var_epi64(z0, idx23, z1);
        let t2 = _mm512_permutex2var_epi64(z2, idx01, z3);
        let t3 = _mm512_permutex2var_epi64(z2, idx23, z3);

        (
            _mm512_shuffle_i64x2::<0x44>(t0, t2),
            _mm512_shuffle_i64x2::<0xEE>(t0, t2),
            _mm512_shuffle_i64x2::<0x44>(t1, t3),
            _mm512_shuffle_i64x2::<0xEE>(t1, t3),
        )
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn store_transpose_8slots(
        dst: *mut u64,
        o0: __m512i,
        o1: __m512i,
        o2: __m512i,
        o3: __m512i,
    ) {
        let u0 = _mm512_unpacklo_epi64(o0, o1);
        let u1 = _mm512_unpackhi_epi64(o0, o1);
        let u2 = _mm512_unpacklo_epi64(o2, o3);
        let u3 = _mm512_unpackhi_epi64(o2, o3);

        let t_lo = _mm512_shuffle_i64x2::<0x44>(u0, u2);
        let t_hi = _mm512_shuffle_i64x2::<0xEE>(u0, u2);
        let w_lo = _mm512_shuffle_i64x2::<0x44>(u1, u3);
        let w_hi = _mm512_shuffle_i64x2::<0xEE>(u1, u3);

        let even_lo = _mm512_shuffle_i64x2::<0xD8>(t_lo, t_lo);
        let even_hi = _mm512_shuffle_i64x2::<0xD8>(t_hi, t_hi);
        let odd_lo = _mm512_shuffle_i64x2::<0xD8>(w_lo, w_lo);
        let odd_hi = _mm512_shuffle_i64x2::<0xD8>(w_hi, w_hi);

        _mm512_storeu_si512(
            dst as *mut __m512i,
            _mm512_shuffle_i64x2::<0x44>(even_lo, odd_lo),
        );
        _mm512_storeu_si512(
            dst.add(8) as *mut __m512i,
            _mm512_shuffle_i64x2::<0xEE>(even_lo, odd_lo),
        );
        _mm512_storeu_si512(
            dst.add(16) as *mut __m512i,
            _mm512_shuffle_i64x2::<0x44>(even_hi, odd_hi),
        );
        _mm512_storeu_si512(
            dst.add(24) as *mut __m512i,
            _mm512_shuffle_i64x2::<0xEE>(even_hi, odd_hi),
        );
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn sub_mod_p(x: __m512i, y: __m512i, v_p: __m512i) -> __m512i {
        let d = _mm512_sub_epi64(x, y);
        let lt = _mm512_cmplt_epu64_mask(x, y);
        _mm512_mask_add_epi64(d, lt, d, v_p)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn add_mod_p(x: __m512i, y: __m512i, v_p: __m512i) -> __m512i {
        sub_mod_p(x, _mm512_sub_epi64(v_p, y), v_p)
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn add52(
        x_lo: __m512i,
        x_hi: __m512i,
        y_lo: __m512i,
        y_hi: __m512i,
        v_mask52: __m512i,
    ) -> (__m512i, __m512i) {
        let s_lo = _mm512_add_epi64(x_lo, y_lo);
        let lo = _mm512_and_si512(s_lo, v_mask52);
        let hi = _mm512_add_epi64(_mm512_add_epi64(x_hi, y_hi), _mm512_srli_epi64::<52>(s_lo));
        (lo, hi)
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mac_chan(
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
    unsafe fn step_group(
        acc0: &mut [__m512i; 9],
        acc1: &mut [__m512i; 9],
        acc2: &mut [__m512i; 9],
        a_ptr: *const u64,
        b_ptr: *const u64,
        idx01: __m512i,
        idx23: __m512i,
        v_mask52: __m512i,
    ) {
        let (a0, a1, a2, a3) = load_transpose_8slots(a_ptr, idx01, idx23);
        let (b0, b1, b2, b3) = load_transpose_8slots(b_ptr, idx01, idx23);

        let a0l = _mm512_and_si512(a0, v_mask52);
        let a0h = _mm512_srli_epi64::<52>(a0);
        let b0l = _mm512_and_si512(b0, v_mask52);
        let b0h = _mm512_srli_epi64::<52>(b0);
        mac_chan(&mut acc0[0], &mut acc1[0], &mut acc2[0], a0l, a0h, b0l, b0h);

        let a1l = _mm512_and_si512(a1, v_mask52);
        let a1h = _mm512_srli_epi64::<52>(a1);
        let b1l = _mm512_and_si512(b1, v_mask52);
        let b1h = _mm512_srli_epi64::<52>(b1);
        mac_chan(&mut acc0[1], &mut acc1[1], &mut acc2[1], a1l, a1h, b1l, b1h);

        let (a01l, a01h) = add52(a0l, a0h, a1l, a1h, v_mask52);
        let (b01l, b01h) = add52(b0l, b0h, b1l, b1h, v_mask52);
        mac_chan(&mut acc0[2], &mut acc1[2], &mut acc2[2], a01l, a01h, b01l, b01h);

        let a2l = _mm512_and_si512(a2, v_mask52);
        let a2h = _mm512_srli_epi64::<52>(a2);
        let b2l = _mm512_and_si512(b2, v_mask52);
        let b2h = _mm512_srli_epi64::<52>(b2);
        mac_chan(&mut acc0[3], &mut acc1[3], &mut acc2[3], a2l, a2h, b2l, b2h);

        let (a02l, a02h) = add52(a0l, a0h, a2l, a2h, v_mask52);
        let (b02l, b02h) = add52(b0l, b0h, b2l, b2h, v_mask52);
        mac_chan(&mut acc0[6], &mut acc1[6], &mut acc2[6], a02l, a02h, b02l, b02h);

        let a3l = _mm512_and_si512(a3, v_mask52);
        let a3h = _mm512_srli_epi64::<52>(a3);
        let b3l = _mm512_and_si512(b3, v_mask52);
        let b3h = _mm512_srli_epi64::<52>(b3);
        mac_chan(&mut acc0[4], &mut acc1[4], &mut acc2[4], a3l, a3h, b3l, b3h);

        let (a13l, a13h) = add52(a1l, a1h, a3l, a3h, v_mask52);
        let (b13l, b13h) = add52(b1l, b1h, b3l, b3h, v_mask52);
        mac_chan(&mut acc0[7], &mut acc1[7], &mut acc2[7], a13l, a13h, b13l, b13h);

        let (a23l, a23h) = add52(a2l, a2h, a3l, a3h, v_mask52);
        let (b23l, b23h) = add52(b2l, b2h, b3l, b3h, v_mask52);
        mac_chan(&mut acc0[5], &mut acc1[5], &mut acc2[5], a23l, a23h, b23l, b23h);

        let (a4l, a4h) = add52(a01l, a01h, a23l, a23h, v_mask52);
        let (b4l, b4h) = add52(b01l, b01h, b23l, b23h, v_mask52);
        mac_chan(&mut acc0[8], &mut acc1[8], &mut acc2[8], a4l, a4h, b4l, b4h);
    }

    /// Exact canonical residue modulo `P` of `r0 + r1 * 2^52 + r2 * 2^104` for `r0 < 2^62`,
    /// `r1 < 3 * 2^62`, and `r2 < 2^41`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn reduce_chan(
        r0: __m512i,
        r1: __m512i,
        r2: __m512i,
        v_mask52: __m512i,
        v_mask12: __m512i,
        v_k104: __m512i,
        v_eps: __m512i,
        v_p: __m512i,
    ) -> __m512i {
        let r0_lo = _mm512_and_si512(r0, v_mask52);
        let r0_hi = _mm512_srli_epi64::<52>(r0);
        let t0 = _mm512_madd52lo_epu64(r0_lo, r2, v_k104);
        let w0 = _mm512_and_si512(t0, v_mask52);
        let p1 = _mm512_madd52hi_epu64(_mm512_srli_epi64::<52>(t0), r2, v_k104);
        let w1 = _mm512_add_epi64(_mm512_add_epi64(r1, r0_hi), p1);

        let w1_lo12 = _mm512_and_si512(w1, v_mask12);
        let hi64 = _mm512_srli_epi64::<12>(w1);
        let q0 = _mm512_madd52lo_epu64(w0, hi64, v_eps);
        let q1 = _mm512_madd52hi_epu64(w1_lo12, hi64, v_eps);
        let u0 = _mm512_and_si512(q0, v_mask52);
        let u1 = _mm512_add_epi64(q1, _mm512_srli_epi64::<52>(q0));

        let t_lo = _mm512_or_si512(u0, _mm512_slli_epi64::<52>(_mm512_and_si512(u1, v_mask12)));
        let t_hi = _mm512_srli_epi64::<12>(u1);
        let t_hi_eps = _mm512_sub_epi64(
            _mm512_add_epi64(_mm512_slli_epi64::<32>(t_hi), _mm512_slli_epi64::<5>(t_hi)),
            t_hi,
        );

        let s = _mm512_add_epi64(t_lo, t_hi_eps);
        let c = _mm512_cmplt_epu64_mask(s, t_lo);
        let sum = _mm512_mask_add_epi64(s, c, s, v_eps);
        let ge_p = _mm512_cmpge_epu64_mask(sum, v_p);
        _mm512_mask_sub_epi64(sum, ge_p, sum, v_p)
    }

    /// Fused canonical `(d_add + psi * x) mod P` for canonical `d_add, x, psi < P`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mul_add_psi(
        d_add: __m512i,
        x: __m512i,
        psi_l: __m512i,
        psi_h: __m512i,
        v_mask52: __m512i,
        v_mask12: __m512i,
        v_k104: __m512i,
        v_eps: __m512i,
        v_p: __m512i,
    ) -> __m512i {
        let x_l = _mm512_and_si512(x, v_mask52);
        let x_h = _mm512_srli_epi64::<52>(x);
        let d_l = _mm512_and_si512(d_add, v_mask52);
        let d_h = _mm512_srli_epi64::<52>(d_add);

        let r0 = _mm512_madd52lo_epu64(d_l, x_l, psi_l);
        let mut r1 = _mm512_madd52hi_epu64(d_h, x_l, psi_l);
        r1 = _mm512_madd52lo_epu64(r1, x_l, psi_h);
        r1 = _mm512_madd52lo_epu64(r1, x_h, psi_l);
        let mut r2 = _mm512_madd52hi_epu64(_mm512_setzero_si512(), x_l, psi_h);
        r2 = _mm512_madd52hi_epu64(r2, x_h, psi_l);
        r2 = _mm512_madd52lo_epu64(r2, x_h, psi_h);

        reduce_chan(r0, r1, r2, v_mask52, v_mask12, v_k104, v_eps, v_p)
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn finish_group(
        acc0: &[__m512i; 9],
        acc1: &[__m512i; 9],
        acc2: &[__m512i; 9],
        g: usize,
        dst_ptr: *mut u64,
        v_mask52: __m512i,
    ) {
        let v_mask12 = _mm512_set1_epi64(MASK12 as i64);
        let v_k104 = _mm512_set1_epi64(K104 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);

        let c: [__m512i; 9] = std::array::from_fn(|ch| {
            reduce_chan(
                acc0[ch], acc1[ch], acc2[ch], v_mask52, v_mask12, v_k104, v_eps, v_p,
            )
        });

        let pl1 = sub_mod_p(sub_mod_p(c[2], c[0], v_p), c[1], v_p);
        let ph1 = sub_mod_p(sub_mod_p(c[5], c[3], v_p), c[4], v_p);
        let pm1 = sub_mod_p(sub_mod_p(c[8], c[6], v_p), c[7], v_p);
        let d2 = sub_mod_p(sub_mod_p(add_mod_p(c[1], c[6], v_p), c[0], v_p), c[3], v_p);
        let d3 = sub_mod_p(sub_mod_p(pm1, pl1, v_p), ph1, v_p);
        let d4 = sub_mod_p(sub_mod_p(add_mod_p(c[3], c[7], v_p), c[1], v_p), c[4], v_p);

        let psi = _mm512_loadu_si512(SLOT_PSIS_U64.as_ptr().add(g * 8) as *const __m512i);
        let psi_l = _mm512_and_si512(psi, v_mask52);
        let psi_h = _mm512_srli_epi64::<52>(psi);

        let o0 = mul_add_psi(c[0], d4, psi_l, psi_h, v_mask52, v_mask12, v_k104, v_eps, v_p);
        let o1 = mul_add_psi(pl1, ph1, psi_l, psi_h, v_mask52, v_mask12, v_k104, v_eps, v_p);
        let o2 = mul_add_psi(d2, c[4], psi_l, psi_h, v_mask52, v_mask12, v_k104, v_eps, v_p);

        store_transpose_8slots(dst_ptr.add(g * 32), o0, o1, o2, d3);
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(super) unsafe fn mac_refs_owned_ifma(
        refs: &[(&RqNtt, &RqNtt)],
        owned: &[(&RqNtt, RqNtt)],
    ) -> RqNtt {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..2 {
            let coeff_off = g * 32;
            let mut r0 = [_mm512_setzero_si512(); 9];
            let mut r1 = [_mm512_setzero_si512(); 9];
            let mut r2 = [_mm512_setzero_si512(); 9];
            for &(a, b) in refs {
                step_group(
                    &mut r0,
                    &mut r1,
                    &mut r2,
                    (a.0.as_ptr() as *const u64).add(coeff_off),
                    (b.0.as_ptr() as *const u64).add(coeff_off),
                    idx01,
                    idx23,
                    v_mask52,
                );
            }
            for (a, b) in owned {
                step_group(
                    &mut r0,
                    &mut r1,
                    &mut r2,
                    (a.0.as_ptr() as *const u64).add(coeff_off),
                    (b.0.as_ptr() as *const u64).add(coeff_off),
                    idx01,
                    idx23,
                    v_mask52,
                );
            }
            finish_group(&r0, &r1, &r2, g, out_ptr, v_mask52);
        }
        RqNtt(out)
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(super) unsafe fn mac_slices_ifma(a: &[RqNtt], b: &[RqNtt]) -> RqNtt {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let len = a.len();

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..2 {
            let coeff_off = g * 32;
            let mut r0 = [_mm512_setzero_si512(); 9];
            let mut r1 = [_mm512_setzero_si512(); 9];
            let mut r2 = [_mm512_setzero_si512(); 9];
            for idx in 0..len {
                step_group(
                    &mut r0,
                    &mut r1,
                    &mut r2,
                    (a.get_unchecked(idx).0.as_ptr() as *const u64).add(coeff_off),
                    (b.get_unchecked(idx).0.as_ptr() as *const u64).add(coeff_off),
                    idx01,
                    idx23,
                    v_mask52,
                );
            }
            finish_group(&r0, &r1, &r2, g, out_ptr, v_mask52);
        }
        RqNtt(out)
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(super) unsafe fn prefix_sums_ifma(
        beta_ntt: &[RqNtt],
        b_col: &[RqNtt],
        needs: &[(usize, usize)],
        col_j: usize,
        out: &mut [RqNtt],
    ) {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let kmax = b_col.len();

        for g in 0..2 {
            let coeff_off = g * 32;
            let mut r0 = [_mm512_setzero_si512(); 9];
            let mut r1 = [_mm512_setzero_si512(); 9];
            let mut r2 = [_mm512_setzero_si512(); 9];
            let mut done = 0usize;
            for (i, &(k, len)) in needs.iter().enumerate() {
                if k > kmax {
                    break;
                }
                while done < k {
                    step_group(
                        &mut r0,
                        &mut r1,
                        &mut r2,
                        (beta_ntt.get_unchecked(done).0.as_ptr() as *const u64).add(coeff_off),
                        (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(coeff_off),
                        idx01,
                        idx23,
                        v_mask52,
                    );
                    done += 1;
                }
                if len > col_j {
                    finish_group(&r0, &r1, &r2, g, out[i].0.as_mut_ptr() as *mut u64, v_mask52);
                }
            }
        }
    }
}

// ============================================================================
// x86-64 AVX-512F 8-slot register-resident 2-limb Karatsuba-9 MAC + ZMM finish
// ============================================================================

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
mod x86_avx512f {
    use super::x86_ifma::{add_mod_p, load_transpose_8slots, store_transpose_8slots, sub_mod_p};
    use super::{EPSILON, MASK32, SLOT_PSIS_U64};
    use crate::field::{F, P};
    use crate::mac16::RqNtt;
    use crate::ring::D;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn add_lazy(u: __m512i, t: __m512i, v_eps: __m512i) -> __m512i {
        let s = _mm512_add_epi64(u, t);
        let c = _mm512_cmplt_epu64_mask(s, u);
        _mm512_mask_add_epi64(s, c, s, v_eps)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn canon(x: __m512i, v_p: __m512i) -> __m512i {
        let ge = _mm512_cmpge_epu64_mask(x, v_p);
        _mm512_mask_sub_epi64(x, ge, x, v_p)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn step_group(
        lo: &mut [__m512i; 9],
        mid: &mut [__m512i; 9],
        a_ptr: *const u64,
        b_ptr: *const u64,
        idx01: __m512i,
        idx23: __m512i,
        v_mask32: __m512i,
        v_eps: __m512i,
        v_p: __m512i,
    ) {
        let (a0, a1, a2, a3) = load_transpose_8slots(a_ptr, idx01, idx23);
        let (b0, b1, b2, b3) = load_transpose_8slots(b_ptr, idx01, idx23);

        let a01 = add_lazy(a0, a1, v_eps);
        let a23 = add_lazy(a2, a3, v_eps);
        let a02 = add_lazy(a0, a2, v_eps);
        let a13 = add_lazy(a1, a3, v_eps);
        let a0123 = add_lazy(a01, canon(a23, v_p), v_eps);

        let b01 = add_lazy(b0, b1, v_eps);
        let b23 = add_lazy(b2, b3, v_eps);
        let b02 = add_lazy(b0, b2, v_eps);
        let b13 = add_lazy(b1, b3, v_eps);
        let b0123 = add_lazy(b01, canon(b23, v_p), v_eps);

        let xs = [a0, a1, a01, a2, a3, a23, a02, a13, a0123];
        let ys = [b0, b1, b01, b2, b3, b23, b02, b13, b0123];
        for ch in 0..9 {
            let x = xs[ch];
            let y = ys[ch];
            let x_hi = _mm512_srli_epi64::<32>(x);
            let y_hi = _mm512_srli_epi64::<32>(y);
            let p0 = _mm512_mul_epu32(x, y);
            let p1 = _mm512_mul_epu32(x, y_hi);
            let p2 = _mm512_mul_epu32(x_hi, y);
            let p3 = _mm512_mul_epu32(x_hi, y_hi);

            let p0_lo = _mm512_and_si512(p0, v_mask32);
            let p0_hi = _mm512_srli_epi64::<32>(p0);
            let p1_lo = _mm512_and_si512(p1, v_mask32);
            let p1_hi = _mm512_srli_epi64::<32>(p1);
            let p2_lo = _mm512_and_si512(p2, v_mask32);
            let p2_hi = _mm512_srli_epi64::<32>(p2);
            let p3_lo = _mm512_and_si512(p3, v_mask32);
            let p3_hi = _mm512_srli_epi64::<32>(p3);

            let s64 = _mm512_add_epi64(_mm512_add_epi64(p1_hi, p2_hi), p3_lo);
            let s64_96 = _mm512_add_epi64(s64, p3_hi);
            let d_lo = _mm512_add_epi64(
                p0_lo,
                _mm512_sub_epi64(_mm512_slli_epi64::<5>(s64_96), s64_96),
            );
            let s32 = _mm512_add_epi64(_mm512_add_epi64(p0_hi, p1_lo), p2_lo);
            let d_mid = _mm512_add_epi64(_mm512_add_epi64(s32, s64), _mm512_slli_epi64::<5>(p3_hi));

            lo[ch] = _mm512_add_epi64(lo[ch], d_lo);
            mid[ch] = _mm512_add_epi64(mid[ch], d_mid);
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn reduce_limb2(
        lo: __m512i,
        mid: __m512i,
        v_mask32: __m512i,
        v_eps: __m512i,
        v_p: __m512i,
    ) -> __m512i {
        let lo_l = _mm512_and_si512(lo, v_mask32);
        let m = _mm512_add_epi64(mid, _mm512_srli_epi64::<32>(lo));
        let m_l = _mm512_and_si512(m, v_mask32);
        let m_h = _mm512_srli_epi64::<32>(m);
        let m_h31 = _mm512_sub_epi64(_mm512_slli_epi64::<5>(m_h), m_h);
        let u = _mm512_add_epi64(lo_l, m_h31);
        let u_l = _mm512_and_si512(u, v_mask32);
        let v = _mm512_add_epi64(_mm512_add_epi64(m_l, m_h), _mm512_srli_epi64::<32>(u));
        let c_mask = _mm512_cmpneq_epu64_mask(_mm512_srli_epi64::<32>(v), _mm512_setzero_si512());
        let res0 = _mm512_or_si512(u_l, _mm512_slli_epi64::<32>(v));
        let res = _mm512_mask_add_epi64(res0, c_mask, res0, v_eps);
        canon(res, v_p)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn mul_mod_p(
        a: __m512i,
        w_lo: __m512i,
        w_hi: __m512i,
        v_mask32: __m512i,
        v_eps: __m512i,
        v_p: __m512i,
    ) -> __m512i {
        let a_hi = _mm512_srli_epi64::<32>(a);
        let m0 = _mm512_mul_epu32(a, w_lo);
        let m1 = _mm512_mul_epu32(a, w_hi);
        let m2 = _mm512_mul_epu32(a_hi, w_lo);
        let m3 = _mm512_mul_epu32(a_hi, w_hi);

        let m0_lo = _mm512_and_si512(m0, v_mask32);
        let m0_hi = _mm512_srli_epi64::<32>(m0);
        let m1_lo = _mm512_and_si512(m1, v_mask32);
        let m1_hi = _mm512_srli_epi64::<32>(m1);
        let m2_lo = _mm512_and_si512(m2, v_mask32);
        let m2_hi = _mm512_srli_epi64::<32>(m2);
        let m3_lo = _mm512_and_si512(m3, v_mask32);
        let m3_hi = _mm512_srli_epi64::<32>(m3);

        let s64 = _mm512_add_epi64(_mm512_add_epi64(m1_hi, m2_hi), m3_lo);
        let s64_96 = _mm512_add_epi64(s64, m3_hi);
        let d_lo = _mm512_add_epi64(
            m0_lo,
            _mm512_sub_epi64(_mm512_slli_epi64::<5>(s64_96), s64_96),
        );
        let s32 = _mm512_add_epi64(_mm512_add_epi64(m0_hi, m1_lo), m2_lo);
        let d_mid = _mm512_add_epi64(_mm512_add_epi64(s32, s64), _mm512_slli_epi64::<5>(m3_hi));

        reduce_limb2(d_lo, d_mid, v_mask32, v_eps, v_p)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn finish_group(
        lo: &[__m512i; 9],
        mid: &[__m512i; 9],
        g: usize,
        dst_ptr: *mut u64,
        v_mask32: __m512i,
        v_eps: __m512i,
        v_p: __m512i,
    ) {
        let c: [__m512i; 9] =
            std::array::from_fn(|ch| reduce_limb2(lo[ch], mid[ch], v_mask32, v_eps, v_p));

        let pl1 = sub_mod_p(sub_mod_p(c[2], c[0], v_p), c[1], v_p);
        let ph1 = sub_mod_p(sub_mod_p(c[5], c[3], v_p), c[4], v_p);
        let pm1 = sub_mod_p(sub_mod_p(c[8], c[6], v_p), c[7], v_p);
        let d2 = sub_mod_p(sub_mod_p(add_mod_p(c[1], c[6], v_p), c[0], v_p), c[3], v_p);
        let d3 = sub_mod_p(sub_mod_p(pm1, pl1, v_p), ph1, v_p);
        let d4 = sub_mod_p(sub_mod_p(add_mod_p(c[3], c[7], v_p), c[1], v_p), c[4], v_p);

        let psi = _mm512_loadu_si512(SLOT_PSIS_U64.as_ptr().add(g * 8) as *const __m512i);
        let psi_lo = _mm512_and_si512(psi, v_mask32);
        let psi_hi = _mm512_srli_epi64::<32>(psi);

        let o0 = add_mod_p(c[0], mul_mod_p(d4, psi_lo, psi_hi, v_mask32, v_eps, v_p), v_p);
        let o1 = add_mod_p(pl1, mul_mod_p(ph1, psi_lo, psi_hi, v_mask32, v_eps, v_p), v_p);
        let o2 = add_mod_p(d2, mul_mod_p(c[4], psi_lo, psi_hi, v_mask32, v_eps, v_p), v_p);

        store_transpose_8slots(dst_ptr.add(g * 32), o0, o1, o2, d3);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn mac_refs_owned_avx512f(
        refs: &[(&RqNtt, &RqNtt)],
        owned: &[(&RqNtt, RqNtt)],
    ) -> RqNtt {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask32 = _mm512_set1_epi64(MASK32 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..2 {
            let coeff_off = g * 32;
            let mut lo = [_mm512_setzero_si512(); 9];
            let mut mid = [_mm512_setzero_si512(); 9];
            for &(a, b) in refs {
                step_group(
                    &mut lo,
                    &mut mid,
                    (a.0.as_ptr() as *const u64).add(coeff_off),
                    (b.0.as_ptr() as *const u64).add(coeff_off),
                    idx01,
                    idx23,
                    v_mask32,
                    v_eps,
                    v_p,
                );
            }
            for (a, b) in owned {
                step_group(
                    &mut lo,
                    &mut mid,
                    (a.0.as_ptr() as *const u64).add(coeff_off),
                    (b.0.as_ptr() as *const u64).add(coeff_off),
                    idx01,
                    idx23,
                    v_mask32,
                    v_eps,
                    v_p,
                );
            }
            finish_group(&lo, &mid, g, out_ptr, v_mask32, v_eps, v_p);
        }
        RqNtt(out)
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn mac_slices_avx512f(a: &[RqNtt], b: &[RqNtt]) -> RqNtt {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask32 = _mm512_set1_epi64(MASK32 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let len = a.len();

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..2 {
            let coeff_off = g * 32;
            let mut lo = [_mm512_setzero_si512(); 9];
            let mut mid = [_mm512_setzero_si512(); 9];
            for idx in 0..len {
                step_group(
                    &mut lo,
                    &mut mid,
                    (a.get_unchecked(idx).0.as_ptr() as *const u64).add(coeff_off),
                    (b.get_unchecked(idx).0.as_ptr() as *const u64).add(coeff_off),
                    idx01,
                    idx23,
                    v_mask32,
                    v_eps,
                    v_p,
                );
            }
            finish_group(&lo, &mid, g, out_ptr, v_mask32, v_eps, v_p);
        }
        RqNtt(out)
    }

    /// `dst = dst + s * src` coefficient-wise with canonical inputs and outputs.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn add_scaled_avx512f(dst: &mut RqNtt, src: &RqNtt, s: F) {
        let v_mask32 = _mm512_set1_epi64(MASK32 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let w_lo = _mm512_set1_epi64((s.0 & MASK32) as i64);
        let w_hi = _mm512_set1_epi64((s.0 >> 32) as i64);
        let sp = src.0.as_ptr() as *const u64;
        let dp = dst.0.as_mut_ptr() as *mut u64;
        for k in (0..D).step_by(8) {
            let x = _mm512_loadu_si512(sp.add(k) as *const __m512i);
            let y = _mm512_loadu_si512(dp.add(k) as *const __m512i);
            let t = mul_mod_p(x, w_lo, w_hi, v_mask32, v_eps, v_p);
            _mm512_storeu_si512(dp.add(k) as *mut __m512i, add_mod_p(y, t, v_p));
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn prefix_sums_avx512f(
        beta_ntt: &[RqNtt],
        b_col: &[RqNtt],
        needs: &[(usize, usize)],
        col_j: usize,
        out: &mut [RqNtt],
    ) {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask32 = _mm512_set1_epi64(MASK32 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let kmax = b_col.len();

        for g in 0..2 {
            let coeff_off = g * 32;
            let mut lo = [_mm512_setzero_si512(); 9];
            let mut mid = [_mm512_setzero_si512(); 9];
            let mut done = 0usize;
            for (i, &(k, len)) in needs.iter().enumerate() {
                if k > kmax {
                    break;
                }
                while done < k {
                    step_group(
                        &mut lo,
                        &mut mid,
                        (beta_ntt.get_unchecked(done).0.as_ptr() as *const u64).add(coeff_off),
                        (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(coeff_off),
                        idx01,
                        idx23,
                        v_mask32,
                        v_eps,
                        v_p,
                    );
                    done += 1;
                }
                if len > col_j {
                    finish_group(
                        &lo,
                        &mid,
                        g,
                        out[i].0.as_mut_ptr() as *mut u64,
                        v_mask32,
                        v_eps,
                        v_p,
                    );
                }
            }
        }
    }
}

// ============================================================================
// x86-64 AVX2 4-slot 2-limb Karatsuba-9 MAC + YMM vectorized finish
// ============================================================================

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_avx2 {
    use super::{EPSILON, MASK32, SLOT_PSIS_U64};
    use crate::field::{F, P};
    use crate::mac16::RqNtt;
    use crate::ring::D;
    use crate::sc2_avx2::{add_f4, avx2_mac_4limb, reduce4_f4, sub_f4, Fq4x4Consts};
    use core::arch::x86_64::*;

    /// Pre-transposed, Karatsuba-9 expanded left `RqNtt` operand in 22-bit Karatsuba-6 limbs.
    ///
    /// Pre-transposed, Karatsuba-9 expanded left `RqNtt` operand for 4-slot AVX2 MACs.
    ///
    /// Stores canonical `u64` channel values as 32-byte aligned 4-lane vectors (`1,152 B`),
    /// loaded directly via aligned `vmovdqa` without `vpmovzxdq` unpacks.
    #[repr(C, align(32))]
    #[derive(Clone, Copy)]
    pub(crate) struct PreppedNttAvx2 {
        /// `[group 0..4][ch 0..9][lane 0..4]`.
        pub(crate) chs: [[[u64; 4]; 9]; 4],
    }

    const U32_TILE: usize = 32;

    impl PreppedNttAvx2 {
        pub(crate) fn from_ntt(a: &RqNtt) -> Self {
            let mut chs = [[[0u64; 4]; 9]; 4];
            for g in 0..4 {
                let base = g * 16;
                for lane in 0..4 {
                    let s = base + lane * 4;
                    let a0 = a.0[s];
                    let a1 = a.0[s + 1];
                    let a2 = a.0[s + 2];
                    let a3 = a.0[s + 3];
                    let a01 = a0.add(a1);
                    let a23 = a2.add(a3);
                    let a02 = a0.add(a2);
                    let a13 = a1.add(a3);
                    let a0123 = a01.add(a23);
                    let vals = [a0, a1, a01, a2, a3, a23, a02, a13, a0123];
                    for ch in 0..9 {
                        chs[g][ch][lane] = vals[ch].0;
                    }
                }
            }
            Self { chs }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn fill_b_tile_entry(
        bt: *mut [__m256i; U32_TILE],
        t: usize,
        ptr: *const u64,
        v_eps: __m256i,
        v_p: __m256i,
        v_sign: __m256i,
        v_pm1_sign: __m256i,
    ) {
        let (b0, b1, b2, b3) = load_transpose_4slots(ptr);
        let b01 = add_lazy(b0, b1, v_eps, v_sign);
        let b23 = add_lazy(b2, b3, v_eps, v_sign);
        let b02 = add_lazy(b0, b2, v_eps, v_sign);
        let b13 = add_lazy(b1, b3, v_eps, v_sign);
        let b0123 = add_lazy(b02, canon(b13, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
        (*bt.add(0))[t] = b0;
        (*bt.add(1))[t] = b1;
        (*bt.add(2))[t] = b01;
        (*bt.add(3))[t] = b2;
        (*bt.add(4))[t] = b3;
        (*bt.add(5))[t] = b23;
        (*bt.add(6))[t] = b02;
        (*bt.add(7))[t] = b13;
        (*bt.add(8))[t] = b0123;
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_lo2_4slots(ptr: *const u64) -> (__m256i, __m256i) {
        let x0 = _mm_loadu_si128(ptr as *const __m128i);
        let x1 = _mm_loadu_si128(ptr.add(4) as *const __m128i);
        let x2 = _mm_loadu_si128(ptr.add(8) as *const __m128i);
        let x3 = _mm_loadu_si128(ptr.add(12) as *const __m128i);
        let lo02 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(x0), x2);
        let lo13 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(x1), x3);
        (_mm256_unpacklo_epi64(lo02, lo13), _mm256_unpackhi_epi64(lo02, lo13))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_hi2_4slots(ptr: *const u64) -> (__m256i, __m256i) {
        let x0 = _mm_loadu_si128(ptr.add(2) as *const __m128i);
        let x1 = _mm_loadu_si128(ptr.add(6) as *const __m128i);
        let x2 = _mm_loadu_si128(ptr.add(10) as *const __m128i);
        let x3 = _mm_loadu_si128(ptr.add(14) as *const __m128i);
        let hi02 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(x0), x2);
        let hi13 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(x1), x3);
        (_mm256_unpacklo_epi64(hi02, hi13), _mm256_unpackhi_epi64(hi02, hi13))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mul_mod_p_4l(
        a: __m256i,
        psi_lo: __m256i,
        psi_hi: __m256i,
        consts: &Fq4x4Consts,
    ) -> __m256i {
        let z = _mm256_setzero_si256();
        let ah = _mm256_srli_epi64::<32>(a);
        let (mut r0, mut r1, mut r2, mut r3) = (z, z, z, z);
        avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, a, ah, psi_lo, psi_hi, consts.mask32);
        reduce4_f4(r0, r1, r2, r3, consts)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn finish_group_from_c(
        c: &[__m256i; 9],
        g: usize,
        dst_ptr: *mut u64,
        consts: &Fq4x4Consts,
    ) {
        let pl1 = sub_f4(sub_f4(c[2], c[0], consts), c[1], consts);
        let ph1 = sub_f4(sub_f4(c[5], c[3], consts), c[4], consts);
        let pm1 = sub_f4(sub_f4(c[8], c[6], consts), c[7], consts);
        let d2 = sub_f4(sub_f4(add_f4(c[1], c[6], consts), c[0], consts), c[3], consts);
        let d3 = sub_f4(sub_f4(pm1, pl1, consts), ph1, consts);
        let d4 = sub_f4(sub_f4(add_f4(c[3], c[7], consts), c[1], consts), c[4], consts);

        let psi = _mm256_loadu_si256(SLOT_PSIS_U64.as_ptr().add(g * 4) as *const __m256i);
        let psi_lo = _mm256_and_si256(psi, consts.mask32);
        let psi_hi = _mm256_srli_epi64::<32>(psi);

        let o0 = add_f4(c[0], mul_mod_p_4l(d4, psi_lo, psi_hi, consts), consts);
        let o1 = add_f4(pl1, mul_mod_p_4l(ph1, psi_lo, psi_hi, consts), consts);
        let o2 = add_f4(d2, mul_mod_p_4l(c[4], psi_lo, psi_hi, consts), consts);
        store_transpose_4slots(dst_ptr.add(g * 16), o0, o1, o2, d3);
    }

    /// Fused `dst += s * src` in evaluation form using 4-lane AVX2 deferred 4-limb reduction.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn add_scaled_avx2(dst: &mut RqNtt, src: &RqNtt, s: F) {
        let consts = Fq4x4Consts::new();
        let m = consts.mask32;
        let z = _mm256_setzero_si256();
        let sl = _mm256_set1_epi64x((s.0 & MASK32) as i64);
        let sh = _mm256_set1_epi64x((s.0 >> 32) as i64);
        let dp = dst.0.as_mut_ptr() as *mut u64;
        let sp = src.0.as_ptr() as *const u64;
        for off in (0..D).step_by(4) {
            let dv = _mm256_loadu_si256(dp.add(off) as *const __m256i);
            let mut r0 = _mm256_and_si256(dv, m);
            let mut r1 = _mm256_srli_epi64::<32>(dv);
            let mut r2 = z;
            let mut r3 = z;
            let sv = _mm256_loadu_si256(sp.add(off) as *const __m256i);
            let svh = _mm256_srli_epi64::<32>(sv);
            avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, sv, svh, sl, sh, m);
            _mm256_storeu_si256(dp.add(off) as *mut __m256i, reduce4_f4(r0, r1, r2, r3, &consts));
        }
    }

    /// Combine 3 `RqNtt` lifts with base-field scalars: `out[k] = sum_{c=0..3} g[c] * a[c][k]`.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn comb3_rq_ntt_avx2(g: [u64; 3], a: &[RqNtt; 3]) -> RqNtt {
        let consts = Fq4x4Consts::new();
        let m = consts.mask32;
        let z = _mm256_setzero_si256();
        let gl: [__m256i; 3] = core::array::from_fn(|c| _mm256_set1_epi64x((g[c] & MASK32) as i64));
        let gh: [__m256i; 3] = core::array::from_fn(|c| _mm256_set1_epi64x((g[c] >> 32) as i64));
        let aps: [*const u64; 3] = core::array::from_fn(|c| a[c].0.as_ptr() as *const u64);
        let mut out = [F::ZERO; D];
        let op = out.as_mut_ptr() as *mut u64;
        for off in (0..D).step_by(4) {
            let (mut r0, mut r1, mut r2, mut r3) = (z, z, z, z);
            for c in 0..3 {
                let x = _mm256_loadu_si256(aps[c].add(off) as *const __m256i);
                let xh = _mm256_srli_epi64::<32>(x);
                avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, x, xh, gl[c], gh[c], m);
            }
            _mm256_storeu_si256(op.add(off) as *mut __m256i, reduce4_f4(r0, r1, r2, r3, &consts));
        }
        RqNtt(out)
    }

    /// Accumulate `dst[k] = (dst[k] + sum_{c=0..3} g[c] * a[c][k]) mod P` in place.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn mac3_rq_ntt_avx2(dst: &mut [F; D], g: [u64; 3], a: &[RqNtt; 3]) {
        let consts = Fq4x4Consts::new();
        let m = consts.mask32;
        let z = _mm256_setzero_si256();
        let gl: [__m256i; 3] = core::array::from_fn(|c| _mm256_set1_epi64x((g[c] & MASK32) as i64));
        let gh: [__m256i; 3] = core::array::from_fn(|c| _mm256_set1_epi64x((g[c] >> 32) as i64));
        let aps: [*const u64; 3] = core::array::from_fn(|c| a[c].0.as_ptr() as *const u64);
        let dp = dst.as_mut_ptr() as *mut u64;
        for off in (0..D).step_by(4) {
            let dv = _mm256_loadu_si256(dp.add(off) as *const __m256i);
            let mut r0 = _mm256_and_si256(dv, m);
            let mut r1 = _mm256_srli_epi64::<32>(dv);
            let mut r2 = z;
            let mut r3 = z;
            for c in 0..3 {
                let x = _mm256_loadu_si256(aps[c].add(off) as *const __m256i);
                let xh = _mm256_srli_epi64::<32>(x);
                avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, x, xh, gl[c], gh[c], m);
            }
            _mm256_storeu_si256(dp.add(off) as *mut __m256i, reduce4_f4(r0, r1, r2, r3, &consts));
        }
    }

    /// Single-pass L1-tiled, 1-channel-at-a-time (4 acc regs, zero spills) 4-limb AVX2 MAC over `refs` + `owned`.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn mac_prepped_refs_owned_avx2(
        refs: &[(&PreppedNttAvx2, &RqNtt)],
        owned: &[(&PreppedNttAvx2, RqNtt)],
    ) -> RqNtt {
        let total = refs.len() + owned.len();
        if total == 0 {
            return RqNtt::zero();
        }
        let consts = Fq4x4Consts::new();
        let m = consts.mask32;
        let z = _mm256_setzero_si256();
        let v_eps = _mm256_set1_epi64x(EPSILON as i64);
        let v_p = consts.p;
        let v_sign = consts.sign;
        let v_pm1_sign = consts.pm1_s;

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;
        let mut b_tile = core::mem::MaybeUninit::<[[__m256i; U32_TILE]; 9]>::uninit();
        let bt = b_tile.as_mut_ptr() as *mut [__m256i; U32_TILE];
        let mut a_ptrs: [*const [[u64; 4]; 9]; U32_TILE] = [core::ptr::null(); U32_TILE];

        for g in 0..4 {
            let off = g * 16;
            if total <= U32_TILE {
                let mut t = 0usize;
                for &(ap, b) in refs {
                    a_ptrs[t] = &ap.chs[g] as *const [[u64; 4]; 9];
                    fill_b_tile_entry(
                        bt,
                        t,
                        (b.0.as_ptr() as *const u64).add(off),
                        v_eps,
                        v_p,
                        v_sign,
                        v_pm1_sign,
                    );
                    t += 1;
                }
                for (ap, b) in owned {
                    a_ptrs[t] = &ap.chs[g] as *const [[u64; 4]; 9];
                    fill_b_tile_entry(
                        bt,
                        t,
                        (b.0.as_ptr() as *const u64).add(off),
                        v_eps,
                        v_p,
                        v_sign,
                        v_pm1_sign,
                    );
                    t += 1;
                }
                let mut c = [z; 9];
                for ch in 0..9 {
                    let (mut r0, mut r1, mut r2, mut r3) = (z, z, z, z);
                    let row = &*bt.add(ch);
                    for i in 0..total {
                        let bv = row[i];
                        let av = _mm256_load_si256((*a_ptrs[i])[ch].as_ptr() as *const __m256i);
                        let ah = _mm256_srli_epi64::<32>(av);
                        let bh = _mm256_srli_epi64::<32>(bv);
                        avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, av, ah, bv, bh, m);
                    }
                    c[ch] = reduce4_f4(r0, r1, r2, r3, &consts);
                }
                finish_group_from_c(&c, g, out_ptr, &consts);
            } else {
                let mut acc_all = [[z; 4]; 9];
                let rlen = refs.len();
                let mut base = 0usize;
                while base < total {
                    let tlen = (total - base).min(U32_TILE);
                    for t in 0..tlen {
                        let idx = base + t;
                        let (ap, b): (&PreppedNttAvx2, &RqNtt) = if idx < rlen {
                            let &(ap, b) = refs.get_unchecked(idx);
                            (ap, b)
                        } else {
                            let (ap, ref b) = *owned.get_unchecked(idx - rlen);
                            (ap, b)
                        };
                        a_ptrs[t] = &ap.chs[g] as *const [[u64; 4]; 9];
                        fill_b_tile_entry(
                            bt,
                            t,
                            (b.0.as_ptr() as *const u64).add(off),
                            v_eps,
                            v_p,
                            v_sign,
                            v_pm1_sign,
                        );
                    }
                    for ch in 0..9 {
                        let [mut r0, mut r1, mut r2, mut r3] = acc_all[ch];
                        let row = &*bt.add(ch);
                        for t in 0..tlen {
                            let bv = row[t];
                            let av = _mm256_load_si256((*a_ptrs[t])[ch].as_ptr() as *const __m256i);
                            let ah = _mm256_srli_epi64::<32>(av);
                            let bh = _mm256_srli_epi64::<32>(bv);
                            avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, av, ah, bv, bh, m);
                        }
                        acc_all[ch] = [r0, r1, r2, r3];
                    }
                    base += tlen;
                }
                let c: [__m256i; 9] = core::array::from_fn(|ch| {
                    let [r0, r1, r2, r3] = acc_all[ch];
                    reduce4_f4(r0, r1, r2, r3, &consts)
                });
                finish_group_from_c(&c, g, out_ptr, &consts);
            }
        }
        RqNtt(out)
    }

    /// Single-pass L1-tiled, 1-channel-at-a-time (4 acc regs, zero spills) 4-limb AVX2 MAC over slices.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn mac_prepped_slices_avx2(a: &[PreppedNttAvx2], b: &[RqNtt]) -> RqNtt {
        debug_assert_eq!(a.len(), b.len());
        let len = a.len();
        if len == 0 {
            return RqNtt::zero();
        }
        let consts = Fq4x4Consts::new();
        let m = consts.mask32;
        let z = _mm256_setzero_si256();
        let v_eps = _mm256_set1_epi64x(EPSILON as i64);
        let v_p = consts.p;
        let v_sign = consts.sign;
        let v_pm1_sign = consts.pm1_s;

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;
        let mut b_tile = core::mem::MaybeUninit::<[[__m256i; U32_TILE]; 9]>::uninit();
        let bt = b_tile.as_mut_ptr() as *mut [__m256i; U32_TILE];

        for g in 0..4 {
            let off = g * 16;
            if len <= U32_TILE {
                for t in 0..len {
                    fill_b_tile_entry(
                        bt,
                        t,
                        (b.get_unchecked(t).0.as_ptr() as *const u64).add(off),
                        v_eps,
                        v_p,
                        v_sign,
                        v_pm1_sign,
                    );
                }
                let mut c = [z; 9];
                for ch in 0..9 {
                    let (mut r0, mut r1, mut r2, mut r3) = (z, z, z, z);
                    let row = &*bt.add(ch);
                    for t in 0..len {
                        let bv = row[t];
                        let av = _mm256_load_si256(a.get_unchecked(t).chs[g][ch].as_ptr() as *const __m256i);
                        let ah = _mm256_srli_epi64::<32>(av);
                        let bh = _mm256_srli_epi64::<32>(bv);
                        avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, av, ah, bv, bh, m);
                    }
                    c[ch] = reduce4_f4(r0, r1, r2, r3, &consts);
                }
                finish_group_from_c(&c, g, out_ptr, &consts);
            } else {
                let mut acc_all = [[z; 4]; 9];
                let mut base = 0usize;
                while base < len {
                    let tlen = (len - base).min(U32_TILE);
                    for t in 0..tlen {
                        fill_b_tile_entry(
                            bt,
                            t,
                            (b.get_unchecked(base + t).0.as_ptr() as *const u64).add(off),
                            v_eps,
                            v_p,
                            v_sign,
                            v_pm1_sign,
                        );
                    }
                    for ch in 0..9 {
                        let [mut r0, mut r1, mut r2, mut r3] = acc_all[ch];
                        let row = &*bt.add(ch);
                        for t in 0..tlen {
                            let bv = row[t];
                            let av = _mm256_load_si256(
                                a.get_unchecked(base + t).chs[g][ch].as_ptr() as *const __m256i,
                            );
                            let ah = _mm256_srli_epi64::<32>(av);
                            let bh = _mm256_srli_epi64::<32>(bv);
                            avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, av, ah, bv, bh, m);
                        }
                        acc_all[ch] = [r0, r1, r2, r3];
                    }
                    base += tlen;
                }
                let c: [__m256i; 9] = core::array::from_fn(|ch| {
                    let [r0, r1, r2, r3] = acc_all[ch];
                    reduce4_f4(r0, r1, r2, r3, &consts)
                });
                finish_group_from_c(&c, g, out_ptr, &consts);
            }
        }
        RqNtt(out)
    }

    /// Single-pass L1-tiled, 1-channel-at-a-time (4 acc regs, zero spills) 4-limb AVX2 prefix sums (`needs.len() <= 16`).
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn prefix_sums_prepped_avx2(
        beta_prepped: &[PreppedNttAvx2],
        b_col: &[RqNtt],
        needs: &[(usize, usize)],
        col_j: usize,
        out: &mut [RqNtt],
    ) {
        debug_assert!(needs.len() <= 16);
        let kmax = b_col.len();
        let consts = Fq4x4Consts::new();
        let m = consts.mask32;
        let z = _mm256_setzero_si256();
        let v_eps = _mm256_set1_epi64x(EPSILON as i64);
        let v_sign = consts.sign;
        let v_p = consts.p;
        let v_pm1_sign = consts.pm1_s;

        let mut b_tile = core::mem::MaybeUninit::<[[__m256i; U32_TILE]; 9]>::uninit();
        let bt = b_tile.as_mut_ptr() as *mut [__m256i; U32_TILE];

        for g in 0..4 {
            let off = g * 16;
            let mut ckpt = [[z; 9]; 16];

            if kmax <= U32_TILE {
                for t in 0..kmax {
                    fill_b_tile_entry(
                        bt,
                        t,
                        (b_col.get_unchecked(t).0.as_ptr() as *const u64).add(off),
                        v_eps,
                        v_p,
                        v_sign,
                        v_pm1_sign,
                    );
                }
                for ch in 0..9 {
                    let (mut r0, mut r1, mut r2, mut r3) = (z, z, z, z);
                    let row = &*bt.add(ch);
                    let mut done = 0usize;
                    for (i, &(k, len)) in needs.iter().enumerate() {
                        if k > kmax {
                            break;
                        }
                        while done < k {
                            let bv = row[done];
                            let av = _mm256_load_si256(
                                beta_prepped.get_unchecked(done).chs[g][ch].as_ptr() as *const __m256i,
                            );
                            let ah = _mm256_srli_epi64::<32>(av);
                            let bh = _mm256_srli_epi64::<32>(bv);
                            avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, av, ah, bv, bh, m);
                            done += 1;
                        }
                        if len > col_j {
                            ckpt[i][ch] = reduce4_f4(r0, r1, r2, r3, &consts);
                        }
                    }
                }
            } else {
                let mut acc_all = [[z; 4]; 9];
                let mut base = 0usize;
                let mut next_need = 0usize;
                while next_need < needs.len() && needs[next_need].0 == 0 {
                    if needs[next_need].1 > col_j {
                        ckpt[next_need] = [z; 9];
                    }
                    next_need += 1;
                }
                while base < kmax {
                    let tlen = (kmax - base).min(U32_TILE);
                    let tile_end = base + tlen;
                    for t in 0..tlen {
                        fill_b_tile_entry(
                            bt,
                            t,
                            (b_col.get_unchecked(base + t).0.as_ptr() as *const u64).add(off),
                            v_eps,
                            v_p,
                            v_sign,
                            v_pm1_sign,
                        );
                    }
                    let mut end_need = next_need;
                    while end_need < needs.len() && needs[end_need].0 <= tile_end {
                        end_need += 1;
                    }
                    for ch in 0..9 {
                        let [mut r0, mut r1, mut r2, mut r3] = acc_all[ch];
                        let row = &*bt.add(ch);
                        let mut done = base;
                        for (i, &(k, len)) in needs.iter().enumerate().take(end_need).skip(next_need) {
                            while done < k {
                                let bv = row[done - base];
                                let av = _mm256_load_si256(
                                    beta_prepped.get_unchecked(done).chs[g][ch].as_ptr()
                                        as *const __m256i,
                                );
                                let ah = _mm256_srli_epi64::<32>(av);
                                let bh = _mm256_srli_epi64::<32>(bv);
                                avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, av, ah, bv, bh, m);
                                done += 1;
                            }
                            if len > col_j {
                                ckpt[i][ch] = reduce4_f4(r0, r1, r2, r3, &consts);
                            }
                        }
                        while done < tile_end {
                            let bv = row[done - base];
                            let av = _mm256_load_si256(
                                beta_prepped.get_unchecked(done).chs[g][ch].as_ptr() as *const __m256i,
                            );
                            let ah = _mm256_srli_epi64::<32>(av);
                            let bh = _mm256_srli_epi64::<32>(bv);
                            avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, av, ah, bv, bh, m);
                            done += 1;
                        }
                        acc_all[ch] = [r0, r1, r2, r3];
                    }
                    next_need = end_need;
                    base = tile_end;
                }
            }

            for (i, &(k, len)) in needs.iter().enumerate() {
                if k > kmax {
                    break;
                }
                if len > col_j {
                    finish_group_from_c(&ckpt[i], g, out[i].0.as_mut_ptr() as *mut u64, &consts);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac_unprepped_ch(
        r0: &mut __m256i,
        r1: &mut __m256i,
        r2: &mut __m256i,
        r3: &mut __m256i,
        a: __m256i,
        b: __m256i,
        m: __m256i,
    ) {
        let ah = _mm256_srli_epi64::<32>(a);
        let bh = _mm256_srli_epi64::<32>(b);
        avx2_mac_4limb(r0, r1, r2, r3, a, ah, b, bh, m);
    }

    /// 3-pass 4-limb register-resident unprepped AVX2 MAC over `refs` + `owned`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn mac_refs_owned_avx2_4limb(
        refs: &[(&RqNtt, &RqNtt)],
        owned: &[(&RqNtt, RqNtt)],
    ) -> RqNtt {
        if refs.is_empty() && owned.is_empty() {
            return RqNtt::zero();
        }
        let consts = Fq4x4Consts::new();
        let m = consts.mask32;
        let z = _mm256_setzero_si256();
        let v_eps = _mm256_set1_epi64x(EPSILON as i64);
        let v_sign = consts.sign;
        let v_p = consts.p;
        let v_pm1_sign = consts.pm1_s;

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..4 {
            let off = g * 16;
            let mut c = [z; 9];

            {
                let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
                let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
                let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
                for &(a, b) in refs {
                    let (a0, a1) = load_lo2_4slots((a.0.as_ptr() as *const u64).add(off));
                    let (b0, b1) = load_lo2_4slots((b.0.as_ptr() as *const u64).add(off));
                    let s01 = add_lazy(a0, a1, v_eps, v_sign);
                    let b01 = add_lazy(b0, b1, v_eps, v_sign);
                    mac_unprepped_ch(&mut a00, &mut a01, &mut a02, &mut a03, a0, b0, m);
                    mac_unprepped_ch(&mut a10, &mut a11, &mut a12, &mut a13, a1, b1, m);
                    mac_unprepped_ch(&mut a20, &mut a21, &mut a22, &mut a23, s01, b01, m);
                }
                for (a, b) in owned {
                    let (a0, a1) = load_lo2_4slots((a.0.as_ptr() as *const u64).add(off));
                    let (b0, b1) = load_lo2_4slots((b.0.as_ptr() as *const u64).add(off));
                    let s01 = add_lazy(a0, a1, v_eps, v_sign);
                    let b01 = add_lazy(b0, b1, v_eps, v_sign);
                    mac_unprepped_ch(&mut a00, &mut a01, &mut a02, &mut a03, a0, b0, m);
                    mac_unprepped_ch(&mut a10, &mut a11, &mut a12, &mut a13, a1, b1, m);
                    mac_unprepped_ch(&mut a20, &mut a21, &mut a22, &mut a23, s01, b01, m);
                }
                c[0] = reduce4_f4(a00, a01, a02, a03, &consts);
                c[1] = reduce4_f4(a10, a11, a12, a13, &consts);
                c[2] = reduce4_f4(a20, a21, a22, a23, &consts);
            }
            {
                let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);
                let (mut a40, mut a41, mut a42, mut a43) = (z, z, z, z);
                let (mut a50, mut a51, mut a52, mut a53) = (z, z, z, z);
                for &(a, b) in refs {
                    let (a2, a3) = load_hi2_4slots((a.0.as_ptr() as *const u64).add(off));
                    let (b2, b3) = load_hi2_4slots((b.0.as_ptr() as *const u64).add(off));
                    let s23 = add_lazy(a2, a3, v_eps, v_sign);
                    let b23 = add_lazy(b2, b3, v_eps, v_sign);
                    mac_unprepped_ch(&mut a30, &mut a31, &mut a32, &mut a33, a2, b2, m);
                    mac_unprepped_ch(&mut a40, &mut a41, &mut a42, &mut a43, a3, b3, m);
                    mac_unprepped_ch(&mut a50, &mut a51, &mut a52, &mut a53, s23, b23, m);
                }
                for (a, b) in owned {
                    let (a2, a3) = load_hi2_4slots((a.0.as_ptr() as *const u64).add(off));
                    let (b2, b3) = load_hi2_4slots((b.0.as_ptr() as *const u64).add(off));
                    let s23 = add_lazy(a2, a3, v_eps, v_sign);
                    let b23 = add_lazy(b2, b3, v_eps, v_sign);
                    mac_unprepped_ch(&mut a30, &mut a31, &mut a32, &mut a33, a2, b2, m);
                    mac_unprepped_ch(&mut a40, &mut a41, &mut a42, &mut a43, a3, b3, m);
                    mac_unprepped_ch(&mut a50, &mut a51, &mut a52, &mut a53, s23, b23, m);
                }
                c[3] = reduce4_f4(a30, a31, a32, a33, &consts);
                c[4] = reduce4_f4(a40, a41, a42, a43, &consts);
                c[5] = reduce4_f4(a50, a51, a52, a53, &consts);
            }
            {
                let (mut a60, mut a61, mut a62, mut a63) = (z, z, z, z);
                let (mut a70, mut a71, mut a72, mut a73) = (z, z, z, z);
                let (mut a80, mut a81, mut a82, mut a83) = (z, z, z, z);
                for &(a, b) in refs {
                    let (a0, a1, a2, a3) = load_transpose_4slots((a.0.as_ptr() as *const u64).add(off));
                    let (b0, b1, b2, b3) = load_transpose_4slots((b.0.as_ptr() as *const u64).add(off));
                    let s02 = add_lazy(a0, a2, v_eps, v_sign);
                    let s13 = add_lazy(a1, a3, v_eps, v_sign);
                    let s0123 = add_lazy(s02, canon(s13, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
                    let b02 = add_lazy(b0, b2, v_eps, v_sign);
                    let b13 = add_lazy(b1, b3, v_eps, v_sign);
                    let b0123 = add_lazy(b02, canon(b13, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
                    mac_unprepped_ch(&mut a60, &mut a61, &mut a62, &mut a63, s02, b02, m);
                    mac_unprepped_ch(&mut a70, &mut a71, &mut a72, &mut a73, s13, b13, m);
                    mac_unprepped_ch(&mut a80, &mut a81, &mut a82, &mut a83, s0123, b0123, m);
                }
                for (a, b) in owned {
                    let (a0, a1, a2, a3) = load_transpose_4slots((a.0.as_ptr() as *const u64).add(off));
                    let (b0, b1, b2, b3) = load_transpose_4slots((b.0.as_ptr() as *const u64).add(off));
                    let s02 = add_lazy(a0, a2, v_eps, v_sign);
                    let s13 = add_lazy(a1, a3, v_eps, v_sign);
                    let s0123 = add_lazy(s02, canon(s13, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
                    let b02 = add_lazy(b0, b2, v_eps, v_sign);
                    let b13 = add_lazy(b1, b3, v_eps, v_sign);
                    let b0123 = add_lazy(b02, canon(b13, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
                    mac_unprepped_ch(&mut a60, &mut a61, &mut a62, &mut a63, s02, b02, m);
                    mac_unprepped_ch(&mut a70, &mut a71, &mut a72, &mut a73, s13, b13, m);
                    mac_unprepped_ch(&mut a80, &mut a81, &mut a82, &mut a83, s0123, b0123, m);
                }
                c[6] = reduce4_f4(a60, a61, a62, a63, &consts);
                c[7] = reduce4_f4(a70, a71, a72, a73, &consts);
                c[8] = reduce4_f4(a80, a81, a82, a83, &consts);
            }

            finish_group_from_c(&c, g, out_ptr, &consts);
        }
        RqNtt(out)
    }

    /// 3-pass 4-limb register-resident unprepped AVX2 MAC over slices.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn mac_slices_avx2_4limb(a: &[RqNtt], b: &[RqNtt]) -> RqNtt {
        debug_assert_eq!(a.len(), b.len());
        let len = a.len();
        if len == 0 {
            return RqNtt::zero();
        }
        let consts = Fq4x4Consts::new();
        let m = consts.mask32;
        let z = _mm256_setzero_si256();
        let v_eps = _mm256_set1_epi64x(EPSILON as i64);
        let v_sign = consts.sign;
        let v_p = consts.p;
        let v_pm1_sign = consts.pm1_s;

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..4 {
            let off = g * 16;
            let mut c = [z; 9];

            {
                let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
                let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
                let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
                for idx in 0..len {
                    let (a0, a1) = load_lo2_4slots((a.get_unchecked(idx).0.as_ptr() as *const u64).add(off));
                    let (b0, b1) = load_lo2_4slots((b.get_unchecked(idx).0.as_ptr() as *const u64).add(off));
                    let s01 = add_lazy(a0, a1, v_eps, v_sign);
                    let b01 = add_lazy(b0, b1, v_eps, v_sign);
                    mac_unprepped_ch(&mut a00, &mut a01, &mut a02, &mut a03, a0, b0, m);
                    mac_unprepped_ch(&mut a10, &mut a11, &mut a12, &mut a13, a1, b1, m);
                    mac_unprepped_ch(&mut a20, &mut a21, &mut a22, &mut a23, s01, b01, m);
                }
                c[0] = reduce4_f4(a00, a01, a02, a03, &consts);
                c[1] = reduce4_f4(a10, a11, a12, a13, &consts);
                c[2] = reduce4_f4(a20, a21, a22, a23, &consts);
            }
            {
                let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);
                let (mut a40, mut a41, mut a42, mut a43) = (z, z, z, z);
                let (mut a50, mut a51, mut a52, mut a53) = (z, z, z, z);
                for idx in 0..len {
                    let (a2, a3) = load_hi2_4slots((a.get_unchecked(idx).0.as_ptr() as *const u64).add(off));
                    let (b2, b3) = load_hi2_4slots((b.get_unchecked(idx).0.as_ptr() as *const u64).add(off));
                    let s23 = add_lazy(a2, a3, v_eps, v_sign);
                    let b23 = add_lazy(b2, b3, v_eps, v_sign);
                    mac_unprepped_ch(&mut a30, &mut a31, &mut a32, &mut a33, a2, b2, m);
                    mac_unprepped_ch(&mut a40, &mut a41, &mut a42, &mut a43, a3, b3, m);
                    mac_unprepped_ch(&mut a50, &mut a51, &mut a52, &mut a53, s23, b23, m);
                }
                c[3] = reduce4_f4(a30, a31, a32, a33, &consts);
                c[4] = reduce4_f4(a40, a41, a42, a43, &consts);
                c[5] = reduce4_f4(a50, a51, a52, a53, &consts);
            }
            {
                let (mut a60, mut a61, mut a62, mut a63) = (z, z, z, z);
                let (mut a70, mut a71, mut a72, mut a73) = (z, z, z, z);
                let (mut a80, mut a81, mut a82, mut a83) = (z, z, z, z);
                for idx in 0..len {
                    let (a0, a1, a2, a3) =
                        load_transpose_4slots((a.get_unchecked(idx).0.as_ptr() as *const u64).add(off));
                    let (b0, b1, b2, b3) =
                        load_transpose_4slots((b.get_unchecked(idx).0.as_ptr() as *const u64).add(off));
                    let s02 = add_lazy(a0, a2, v_eps, v_sign);
                    let s13 = add_lazy(a1, a3, v_eps, v_sign);
                    let s0123 = add_lazy(s02, canon(s13, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
                    let b02 = add_lazy(b0, b2, v_eps, v_sign);
                    let b13 = add_lazy(b1, b3, v_eps, v_sign);
                    let b0123 = add_lazy(b02, canon(b13, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
                    mac_unprepped_ch(&mut a60, &mut a61, &mut a62, &mut a63, s02, b02, m);
                    mac_unprepped_ch(&mut a70, &mut a71, &mut a72, &mut a73, s13, b13, m);
                    mac_unprepped_ch(&mut a80, &mut a81, &mut a82, &mut a83, s0123, b0123, m);
                }
                c[6] = reduce4_f4(a60, a61, a62, a63, &consts);
                c[7] = reduce4_f4(a70, a71, a72, a73, &consts);
                c[8] = reduce4_f4(a80, a81, a82, a83, &consts);
            }

            finish_group_from_c(&c, g, out_ptr, &consts);
        }
        RqNtt(out)
    }

    /// 3-pass 4-limb register-resident unprepped AVX2 prefix sums (`needs.len() <= 16`).
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn prefix_sums_avx2_4limb(
        beta_ntt: &[RqNtt],
        b_col: &[RqNtt],
        needs: &[(usize, usize)],
        col_j: usize,
        out: &mut [RqNtt],
    ) {
        debug_assert!(needs.len() <= 16);
        let kmax = b_col.len();
        let consts = Fq4x4Consts::new();
        let m = consts.mask32;
        let z = _mm256_setzero_si256();
        let v_eps = _mm256_set1_epi64x(EPSILON as i64);
        let v_sign = consts.sign;
        let v_p = consts.p;
        let v_pm1_sign = consts.pm1_s;

        for g in 0..4 {
            let off = g * 16;
            let mut ckpt = [[z; 9]; 16];

            {
                let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
                let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
                let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
                let mut done = 0usize;
                for (i, &(k, len)) in needs.iter().enumerate() {
                    if k > kmax {
                        break;
                    }
                    while done < k {
                        let (a0, a1) = load_lo2_4slots(
                            (beta_ntt.get_unchecked(done).0.as_ptr() as *const u64).add(off),
                        );
                        let (b0, b1) = load_lo2_4slots(
                            (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(off),
                        );
                        let s01 = add_lazy(a0, a1, v_eps, v_sign);
                        let b01 = add_lazy(b0, b1, v_eps, v_sign);
                        mac_unprepped_ch(&mut a00, &mut a01, &mut a02, &mut a03, a0, b0, m);
                        mac_unprepped_ch(&mut a10, &mut a11, &mut a12, &mut a13, a1, b1, m);
                        mac_unprepped_ch(&mut a20, &mut a21, &mut a22, &mut a23, s01, b01, m);
                        done += 1;
                    }
                    if len > col_j {
                        ckpt[i][0] = reduce4_f4(a00, a01, a02, a03, &consts);
                        ckpt[i][1] = reduce4_f4(a10, a11, a12, a13, &consts);
                        ckpt[i][2] = reduce4_f4(a20, a21, a22, a23, &consts);
                    }
                }
            }
            {
                let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);
                let (mut a40, mut a41, mut a42, mut a43) = (z, z, z, z);
                let (mut a50, mut a51, mut a52, mut a53) = (z, z, z, z);
                let mut done = 0usize;
                for (i, &(k, len)) in needs.iter().enumerate() {
                    if k > kmax {
                        break;
                    }
                    while done < k {
                        let (a2, a3) = load_hi2_4slots(
                            (beta_ntt.get_unchecked(done).0.as_ptr() as *const u64).add(off),
                        );
                        let (b2, b3) = load_hi2_4slots(
                            (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(off),
                        );
                        let s23 = add_lazy(a2, a3, v_eps, v_sign);
                        let b23 = add_lazy(b2, b3, v_eps, v_sign);
                        mac_unprepped_ch(&mut a30, &mut a31, &mut a32, &mut a33, a2, b2, m);
                        mac_unprepped_ch(&mut a40, &mut a41, &mut a42, &mut a43, a3, b3, m);
                        mac_unprepped_ch(&mut a50, &mut a51, &mut a52, &mut a53, s23, b23, m);
                        done += 1;
                    }
                    if len > col_j {
                        ckpt[i][3] = reduce4_f4(a30, a31, a32, a33, &consts);
                        ckpt[i][4] = reduce4_f4(a40, a41, a42, a43, &consts);
                        ckpt[i][5] = reduce4_f4(a50, a51, a52, a53, &consts);
                    }
                }
            }
            {
                let (mut a60, mut a61, mut a62, mut a63) = (z, z, z, z);
                let (mut a70, mut a71, mut a72, mut a73) = (z, z, z, z);
                let (mut a80, mut a81, mut a82, mut a83) = (z, z, z, z);
                let mut done = 0usize;
                for (i, &(k, len)) in needs.iter().enumerate() {
                    if k > kmax {
                        break;
                    }
                    while done < k {
                        let (a0, a1, a2, a3) = load_transpose_4slots(
                            (beta_ntt.get_unchecked(done).0.as_ptr() as *const u64).add(off),
                        );
                        let (b0, b1, b2, b3) = load_transpose_4slots(
                            (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(off),
                        );
                        let s02 = add_lazy(a0, a2, v_eps, v_sign);
                        let s13 = add_lazy(a1, a3, v_eps, v_sign);
                        let s0123 =
                            add_lazy(s02, canon(s13, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
                        let b02 = add_lazy(b0, b2, v_eps, v_sign);
                        let b13 = add_lazy(b1, b3, v_eps, v_sign);
                        let b0123 =
                            add_lazy(b02, canon(b13, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
                        mac_unprepped_ch(&mut a60, &mut a61, &mut a62, &mut a63, s02, b02, m);
                        mac_unprepped_ch(&mut a70, &mut a71, &mut a72, &mut a73, s13, b13, m);
                        mac_unprepped_ch(&mut a80, &mut a81, &mut a82, &mut a83, s0123, b0123, m);
                        done += 1;
                    }
                    if len > col_j {
                        ckpt[i][6] = reduce4_f4(a60, a61, a62, a63, &consts);
                        ckpt[i][7] = reduce4_f4(a70, a71, a72, a73, &consts);
                        ckpt[i][8] = reduce4_f4(a80, a81, a82, a83, &consts);
                    }
                }
            }

            for (i, &(k, len)) in needs.iter().enumerate() {
                if k > kmax {
                    break;
                }
                if len > col_j {
                    finish_group_from_c(&ckpt[i], g, out[i].0.as_mut_ptr() as *mut u64, &consts);
                }
            }
        }
    }

    #[repr(C, align(32))]
    struct GroupAcc {
        lo: [[u64; 4]; 9],
        mid: [[u64; 4]; 9],
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_transpose_4slots(ptr: *const u64) -> (__m256i, __m256i, __m256i, __m256i) {
        let r0 = _mm256_loadu_si256(ptr as *const __m256i);
        let r1 = _mm256_loadu_si256(ptr.add(4) as *const __m256i);
        let r2 = _mm256_loadu_si256(ptr.add(8) as *const __m256i);
        let r3 = _mm256_loadu_si256(ptr.add(12) as *const __m256i);

        let t0 = _mm256_unpacklo_epi64(r0, r1);
        let t1 = _mm256_unpackhi_epi64(r0, r1);
        let t2 = _mm256_unpacklo_epi64(r2, r3);
        let t3 = _mm256_unpackhi_epi64(r2, r3);

        (
            _mm256_permute2x128_si256::<0x20>(t0, t2),
            _mm256_permute2x128_si256::<0x20>(t1, t3),
            _mm256_permute2x128_si256::<0x31>(t0, t2),
            _mm256_permute2x128_si256::<0x31>(t1, t3),
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn store_transpose_4slots(
        dst: *mut u64,
        o0: __m256i,
        o1: __m256i,
        o2: __m256i,
        o3: __m256i,
    ) {
        let u0 = _mm256_unpacklo_epi64(o0, o1);
        let u1 = _mm256_unpackhi_epi64(o0, o1);
        let u2 = _mm256_unpacklo_epi64(o2, o3);
        let u3 = _mm256_unpackhi_epi64(o2, o3);

        _mm256_storeu_si256(
            dst as *mut __m256i,
            _mm256_permute2x128_si256::<0x20>(u0, u2),
        );
        _mm256_storeu_si256(
            dst.add(4) as *mut __m256i,
            _mm256_permute2x128_si256::<0x20>(u1, u3),
        );
        _mm256_storeu_si256(
            dst.add(8) as *mut __m256i,
            _mm256_permute2x128_si256::<0x31>(u0, u2),
        );
        _mm256_storeu_si256(
            dst.add(12) as *mut __m256i,
            _mm256_permute2x128_si256::<0x31>(u1, u3),
        );
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn add_lazy(u: __m256i, t: __m256i, v_eps: __m256i, v_sign: __m256i) -> __m256i {
        let s = _mm256_add_epi64(u, t);
        let c = _mm256_cmpgt_epi64(_mm256_xor_si256(u, v_sign), _mm256_xor_si256(s, v_sign));
        _mm256_add_epi64(s, _mm256_and_si256(c, v_eps))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn canon(
        x: __m256i,
        v_p: __m256i,
        v_sign: __m256i,
        v_pm1_sign: __m256i,
    ) -> __m256i {
        let ge = _mm256_cmpgt_epi64(_mm256_xor_si256(x, v_sign), v_pm1_sign);
        _mm256_sub_epi64(x, _mm256_and_si256(ge, v_p))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn sub_mod_p(x: __m256i, y: __m256i, v_p: __m256i, v_sign: __m256i) -> __m256i {
        let d = _mm256_sub_epi64(x, y);
        let lt = _mm256_cmpgt_epi64(_mm256_xor_si256(y, v_sign), _mm256_xor_si256(x, v_sign));
        _mm256_add_epi64(d, _mm256_and_si256(lt, v_p))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn add_mod_p(x: __m256i, y: __m256i, v_p: __m256i, v_sign: __m256i) -> __m256i {
        sub_mod_p(x, _mm256_sub_epi64(v_p, y), v_p, v_sign)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac_prod(
        x: __m256i,
        y: __m256i,
        v_mask32: __m256i,
        lo_ptr: *mut u64,
        mid_ptr: *mut u64,
    ) {
        let x_hi = _mm256_srli_epi64::<32>(x);
        let y_hi = _mm256_srli_epi64::<32>(y);
        let p0 = _mm256_mul_epu32(x, y);
        let p1 = _mm256_mul_epu32(x, y_hi);
        let p2 = _mm256_mul_epu32(x_hi, y);
        let p3 = _mm256_mul_epu32(x_hi, y_hi);

        let p0_lo = _mm256_and_si256(p0, v_mask32);
        let p0_hi = _mm256_srli_epi64::<32>(p0);
        let p1_lo = _mm256_and_si256(p1, v_mask32);
        let p1_hi = _mm256_srli_epi64::<32>(p1);
        let p2_lo = _mm256_and_si256(p2, v_mask32);
        let p2_hi = _mm256_srli_epi64::<32>(p2);
        let p3_lo = _mm256_and_si256(p3, v_mask32);
        let p3_hi = _mm256_srli_epi64::<32>(p3);

        let s64 = _mm256_add_epi64(_mm256_add_epi64(p1_hi, p2_hi), p3_lo);
        let s64_96 = _mm256_add_epi64(s64, p3_hi);
        let d_lo = _mm256_add_epi64(
            p0_lo,
            _mm256_sub_epi64(_mm256_slli_epi64::<5>(s64_96), s64_96),
        );
        let s32 = _mm256_add_epi64(_mm256_add_epi64(p0_hi, p1_lo), p2_lo);
        let d_mid = _mm256_add_epi64(_mm256_add_epi64(s32, s64), _mm256_slli_epi64::<5>(p3_hi));

        let cur_lo = _mm256_load_si256(lo_ptr as *const __m256i);
        let cur_mid = _mm256_load_si256(mid_ptr as *const __m256i);
        _mm256_store_si256(lo_ptr as *mut __m256i, _mm256_add_epi64(cur_lo, d_lo));
        _mm256_store_si256(mid_ptr as *mut __m256i, _mm256_add_epi64(cur_mid, d_mid));
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn step_group(
        acc: &mut GroupAcc,
        a_ptr: *const u64,
        b_ptr: *const u64,
        v_mask32: __m256i,
        v_eps: __m256i,
        v_p: __m256i,
        v_sign: __m256i,
        v_pm1_sign: __m256i,
    ) {
        let (a0, a1, a2, a3) = load_transpose_4slots(a_ptr);
        let (b0, b1, b2, b3) = load_transpose_4slots(b_ptr);

        mac_prod(a0, b0, v_mask32, acc.lo[0].as_mut_ptr(), acc.mid[0].as_mut_ptr());
        mac_prod(a1, b1, v_mask32, acc.lo[1].as_mut_ptr(), acc.mid[1].as_mut_ptr());
        let a01 = add_lazy(a0, a1, v_eps, v_sign);
        let b01 = add_lazy(b0, b1, v_eps, v_sign);
        mac_prod(a01, b01, v_mask32, acc.lo[2].as_mut_ptr(), acc.mid[2].as_mut_ptr());

        mac_prod(a2, b2, v_mask32, acc.lo[3].as_mut_ptr(), acc.mid[3].as_mut_ptr());
        mac_prod(a3, b3, v_mask32, acc.lo[4].as_mut_ptr(), acc.mid[4].as_mut_ptr());
        let a23 = add_lazy(a2, a3, v_eps, v_sign);
        let b23 = add_lazy(b2, b3, v_eps, v_sign);
        mac_prod(a23, b23, v_mask32, acc.lo[5].as_mut_ptr(), acc.mid[5].as_mut_ptr());

        let a0123 = add_lazy(a01, canon(a23, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
        let b0123 = add_lazy(b01, canon(b23, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
        mac_prod(a0123, b0123, v_mask32, acc.lo[8].as_mut_ptr(), acc.mid[8].as_mut_ptr());

        let a02 = add_lazy(a0, a2, v_eps, v_sign);
        let b02 = add_lazy(b0, b2, v_eps, v_sign);
        mac_prod(a02, b02, v_mask32, acc.lo[6].as_mut_ptr(), acc.mid[6].as_mut_ptr());

        let a13 = add_lazy(a1, a3, v_eps, v_sign);
        let b13 = add_lazy(b1, b3, v_eps, v_sign);
        mac_prod(a13, b13, v_mask32, acc.lo[7].as_mut_ptr(), acc.mid[7].as_mut_ptr());
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn reduce_limb2(
        lo: __m256i,
        mid: __m256i,
        v_mask32: __m256i,
        v_eps: __m256i,
        v_p: __m256i,
        v_sign: __m256i,
        v_pm1_sign: __m256i,
    ) -> __m256i {
        let lo_l = _mm256_and_si256(lo, v_mask32);
        let m = _mm256_add_epi64(mid, _mm256_srli_epi64::<32>(lo));
        let m_l = _mm256_and_si256(m, v_mask32);
        let m_h = _mm256_srli_epi64::<32>(m);
        let m_h31 = _mm256_sub_epi64(_mm256_slli_epi64::<5>(m_h), m_h);
        let u = _mm256_add_epi64(lo_l, m_h31);
        let u_l = _mm256_and_si256(u, v_mask32);
        let v = _mm256_add_epi64(_mm256_add_epi64(m_l, m_h), _mm256_srli_epi64::<32>(u));
        let c = _mm256_srli_epi64::<32>(v);
        let c_mask = _mm256_sub_epi64(_mm256_setzero_si256(), c);
        let res0 = _mm256_or_si256(u_l, _mm256_slli_epi64::<32>(v));
        let res = _mm256_add_epi64(res0, _mm256_and_si256(c_mask, v_eps));
        canon(res, v_p, v_sign, v_pm1_sign)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mul_mod_p(
        a: __m256i,
        w_lo: __m256i,
        w_hi: __m256i,
        v_mask32: __m256i,
        v_eps: __m256i,
        v_p: __m256i,
        v_sign: __m256i,
        v_pm1_sign: __m256i,
    ) -> __m256i {
        let a_hi = _mm256_srli_epi64::<32>(a);
        let m0 = _mm256_mul_epu32(a, w_lo);
        let m1 = _mm256_mul_epu32(a, w_hi);
        let m2 = _mm256_mul_epu32(a_hi, w_lo);
        let m3 = _mm256_mul_epu32(a_hi, w_hi);

        let m0_lo = _mm256_and_si256(m0, v_mask32);
        let m0_hi = _mm256_srli_epi64::<32>(m0);
        let m1_lo = _mm256_and_si256(m1, v_mask32);
        let m1_hi = _mm256_srli_epi64::<32>(m1);
        let m2_lo = _mm256_and_si256(m2, v_mask32);
        let m2_hi = _mm256_srli_epi64::<32>(m2);
        let m3_lo = _mm256_and_si256(m3, v_mask32);
        let m3_hi = _mm256_srli_epi64::<32>(m3);

        let s64 = _mm256_add_epi64(_mm256_add_epi64(m1_hi, m2_hi), m3_lo);
        let s64_96 = _mm256_add_epi64(s64, m3_hi);
        let d_lo = _mm256_add_epi64(
            m0_lo,
            _mm256_sub_epi64(_mm256_slli_epi64::<5>(s64_96), s64_96),
        );
        let s32 = _mm256_add_epi64(_mm256_add_epi64(m0_hi, m1_lo), m2_lo);
        let d_mid = _mm256_add_epi64(_mm256_add_epi64(s32, s64), _mm256_slli_epi64::<5>(p3_hi_fix(m3_hi)));

        reduce_limb2(d_lo, d_mid, v_mask32, v_eps, v_p, v_sign, v_pm1_sign)
    }

    #[inline(always)]
    fn p3_hi_fix(x: __m256i) -> __m256i {
        x
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn finish_group(
        acc: &GroupAcc,
        g: usize,
        dst_ptr: *mut u64,
        v_mask32: __m256i,
        v_eps: __m256i,
        v_p: __m256i,
        v_sign: __m256i,
        v_pm1_sign: __m256i,
    ) {
        let c: [__m256i; 9] = std::array::from_fn(|ch| {
            let lo = _mm256_load_si256(acc.lo[ch].as_ptr() as *const __m256i);
            let mid = _mm256_load_si256(acc.mid[ch].as_ptr() as *const __m256i);
            reduce_limb2(lo, mid, v_mask32, v_eps, v_p, v_sign, v_pm1_sign)
        });

        let pl1 = sub_mod_p(sub_mod_p(c[2], c[0], v_p, v_sign), c[1], v_p, v_sign);
        let ph1 = sub_mod_p(sub_mod_p(c[5], c[3], v_p, v_sign), c[4], v_p, v_sign);
        let pm1 = sub_mod_p(sub_mod_p(c[8], c[6], v_p, v_sign), c[7], v_p, v_sign);
        let d2 = sub_mod_p(
            sub_mod_p(add_mod_p(c[1], c[6], v_p, v_sign), c[0], v_p, v_sign),
            c[3],
            v_p,
            v_sign,
        );
        let d3 = sub_mod_p(sub_mod_p(pm1, pl1, v_p, v_sign), ph1, v_p, v_sign);
        let d4 = sub_mod_p(
            sub_mod_p(add_mod_p(c[3], c[7], v_p, v_sign), c[1], v_p, v_sign),
            c[4],
            v_p,
            v_sign,
        );

        let psi = _mm256_loadu_si256(SLOT_PSIS_U64.as_ptr().add(g * 4) as *const __m256i);
        let psi_lo = _mm256_and_si256(psi, v_mask32);
        let psi_hi = _mm256_srli_epi64::<32>(psi);

        let o0 = add_mod_p(
            c[0],
            mul_mod_p(d4, psi_lo, psi_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign),
            v_p,
            v_sign,
        );
        let o1 = add_mod_p(
            pl1,
            mul_mod_p(ph1, psi_lo, psi_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign),
            v_p,
            v_sign,
        );
        let o2 = add_mod_p(
            d2,
            mul_mod_p(c[4], psi_lo, psi_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign),
            v_p,
            v_sign,
        );

        store_transpose_4slots(dst_ptr.add(g * 16), o0, o1, o2, d3);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn mac_refs_owned_avx2(
        refs: &[(&RqNtt, &RqNtt)],
        owned: &[(&RqNtt, RqNtt)],
    ) -> RqNtt {
        let v_mask32 = _mm256_set1_epi64x(MASK32 as i64);
        let v_eps = _mm256_set1_epi64x(EPSILON as i64);
        let v_p = _mm256_set1_epi64x(P as i64);
        let v_sign = _mm256_set1_epi64x(i64::MIN);
        let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..4 {
            let coeff_off = g * 16;
            let mut acc = GroupAcc { lo: [[0; 4]; 9], mid: [[0; 4]; 9] };
            for &(a, b) in refs {
                step_group(
                    &mut acc,
                    (a.0.as_ptr() as *const u64).add(coeff_off),
                    (b.0.as_ptr() as *const u64).add(coeff_off),
                    v_mask32,
                    v_eps,
                    v_p,
                    v_sign,
                    v_pm1_sign,
                );
            }
            for (a, b) in owned {
                step_group(
                    &mut acc,
                    (a.0.as_ptr() as *const u64).add(coeff_off),
                    (b.0.as_ptr() as *const u64).add(coeff_off),
                    v_mask32,
                    v_eps,
                    v_p,
                    v_sign,
                    v_pm1_sign,
                );
            }
            finish_group(&acc, g, out_ptr, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        }
        RqNtt(out)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn mac_slices_avx2(a: &[RqNtt], b: &[RqNtt]) -> RqNtt {
        let v_mask32 = _mm256_set1_epi64x(MASK32 as i64);
        let v_eps = _mm256_set1_epi64x(EPSILON as i64);
        let v_p = _mm256_set1_epi64x(P as i64);
        let v_sign = _mm256_set1_epi64x(i64::MIN);
        let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);
        let len = a.len();

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..4 {
            let coeff_off = g * 16;
            let mut acc = GroupAcc { lo: [[0; 4]; 9], mid: [[0; 4]; 9] };
            for idx in 0..len {
                step_group(
                    &mut acc,
                    (a.get_unchecked(idx).0.as_ptr() as *const u64).add(coeff_off),
                    (b.get_unchecked(idx).0.as_ptr() as *const u64).add(coeff_off),
                    v_mask32,
                    v_eps,
                    v_p,
                    v_sign,
                    v_pm1_sign,
                );
            }
            finish_group(&acc, g, out_ptr, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        }
        RqNtt(out)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn prefix_sums_avx2(
        beta_ntt: &[RqNtt],
        b_col: &[RqNtt],
        needs: &[(usize, usize)],
        col_j: usize,
        out: &mut [RqNtt],
    ) {
        let v_mask32 = _mm256_set1_epi64x(MASK32 as i64);
        let v_eps = _mm256_set1_epi64x(EPSILON as i64);
        let v_p = _mm256_set1_epi64x(P as i64);
        let v_sign = _mm256_set1_epi64x(i64::MIN);
        let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);
        let kmax = b_col.len();

        for g in 0..4 {
            let coeff_off = g * 16;
            let mut acc = GroupAcc { lo: [[0; 4]; 9], mid: [[0; 4]; 9] };
            let mut done = 0usize;
            for (i, &(k, len)) in needs.iter().enumerate() {
                if k > kmax {
                    break;
                }
                while done < k {
                    step_group(
                        &mut acc,
                        (beta_ntt.get_unchecked(done).0.as_ptr() as *const u64).add(coeff_off),
                        (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(coeff_off),
                        v_mask32,
                        v_eps,
                        v_p,
                        v_sign,
                        v_pm1_sign,
                    );
                    done += 1;
                }
                if len > col_j {
                    finish_group(
                        &acc,
                        g,
                        out[i].0.as_mut_ptr() as *mut u64,
                        v_mask32,
                        v_eps,
                        v_p,
                        v_sign,
                        v_pm1_sign,
                    );
                }
            }
        }
    }
}

// ============================================================================
// AArch64 NEON 2-slot register-resident Karatsuba-9 MAC + SIMD NTT/INTT/scale
// ============================================================================

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) mod neon {
    use super::{
        EPSILON, FWD_L0, FWD_L1, FWD_L2, FWD_L3, INV_16, INV_L0_SCALED, INV_L1, INV_L2, INV_L3,
        MASK32, SLOT_PSIS_U64,
    };
    use crate::field::{F, P};
    use crate::mac16::RqNtt;
    use crate::ring::{Rq, D};
    use core::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn add_lazy(u: uint64x2_t, t: uint64x2_t, v_eps: uint64x2_t) -> uint64x2_t {
        let s = vaddq_u64(u, t);
        let c = vcgtq_u64(u, s);
        vaddq_u64(s, vandq_u64(c, v_eps))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn add_sub_lazy(
        u: uint64x2_t,
        t: uint64x2_t,
        v_eps: uint64x2_t,
    ) -> (uint64x2_t, uint64x2_t) {
        let s = vaddq_u64(u, t);
        let c = vcgtq_u64(u, s);
        let sum = vaddq_u64(s, vandq_u64(c, v_eps));

        let d = vsubq_u64(u, t);
        let b = vcltq_u64(u, t);
        let diff = vsubq_u64(d, vandq_u64(b, v_eps));
        (sum, diff)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn canon(x: uint64x2_t, v_p: uint64x2_t) -> uint64x2_t {
        let ge = vcgeq_u64(x, v_p);
        vsubq_u64(x, vandq_u64(ge, v_p))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn sub_mod_p(x: uint64x2_t, y: uint64x2_t, v_p: uint64x2_t) -> uint64x2_t {
        let d = vsubq_u64(x, y);
        let lt = vcltq_u64(x, y);
        vaddq_u64(d, vandq_u64(lt, v_p))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn add_mod_p(x: uint64x2_t, y: uint64x2_t, v_p: uint64x2_t) -> uint64x2_t {
        sub_mod_p(x, vsubq_u64(v_p, y), v_p)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn load_2slots(ptr: *const u64) -> (uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t) {
        let r0 = vld1q_u64(ptr);
        let r1 = vld1q_u64(ptr.add(2));
        let r2 = vld1q_u64(ptr.add(4));
        let r3 = vld1q_u64(ptr.add(6));
        (
            vzip1q_u64(r0, r2),
            vzip2q_u64(r0, r2),
            vzip1q_u64(r1, r3),
            vzip2q_u64(r1, r3),
        )
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn store_2slots(
        dst: *mut u64,
        o0: uint64x2_t,
        o1: uint64x2_t,
        o2: uint64x2_t,
        o3: uint64x2_t,
    ) {
        vst1q_u64(dst, vzip1q_u64(o0, o1));
        vst1q_u64(dst.add(2), vzip1q_u64(o2, o3));
        vst1q_u64(dst.add(4), vzip2q_u64(o0, o1));
        vst1q_u64(dst.add(6), vzip2q_u64(o2, o3));
    }

    /// Accumulate `x * y` (2 slots) into `(lo, mid)` using 32-bit `umull`, `uzp1/uzp2`,
    /// `uaddl/uaddw`, and `ushll2` without needing a `mask32` register.
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn mac_prod(x: uint64x2_t, y: uint64x2_t, lo: &mut uint64x2_t, mid: &mut uint64x2_t) {
        let x_lo = vmovn_u64(x);
        let x_hi = vshrn_n_u64::<32>(x);
        let y_lo = vmovn_u64(y);
        let y_hi = vshrn_n_u64::<32>(y);

        let p0 = vreinterpretq_u32_u64(vmull_u32(x_lo, y_lo));
        let p1 = vreinterpretq_u32_u64(vmull_u32(x_lo, y_hi));
        let p2 = vreinterpretq_u32_u64(vmull_u32(x_hi, y_lo));
        let p3 = vreinterpretq_u32_u64(vmull_u32(x_hi, y_hi));

        let lo10 = vuzp1q_u32(p1, p0);
        let hi01 = vuzp2q_u32(p0, p1);
        let lo23 = vuzp1q_u32(p2, p3);
        let hi23 = vuzp2q_u32(p2, p3);

        let s32 = vaddw_u32(
            vaddl_u32(vget_low_u32(hi01), vget_low_u32(lo10)),
            vget_low_u32(lo23),
        );
        let s64 = vaddw_u32(vaddl_high_u32(hi01, lo23), vget_low_u32(hi23));
        let s64_96 = vaddw_high_u32(s64, hi23);

        *lo = vaddw_high_u32(*lo, lo10);
        *lo = vaddq_u64(*lo, vsubq_u64(vshlq_n_u64::<5>(s64_96), s64_96));

        let d_mid = vaddq_u64(vaddq_u64(s32, s64), vshll_high_n_u32::<5>(hi23));
        *mid = vaddq_u64(*mid, d_mid);
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn step_group(
        lo: &mut [uint64x2_t; 9],
        mid: &mut [uint64x2_t; 9],
        a_ptr: *const u64,
        b_ptr: *const u64,
        v_eps: uint64x2_t,
        v_p: uint64x2_t,
    ) {
        let (a0, a1, a2, a3) = load_2slots(a_ptr);
        let (b0, b1, b2, b3) = load_2slots(b_ptr);

        mac_prod(a0, b0, &mut lo[0], &mut mid[0]);
        mac_prod(a1, b1, &mut lo[1], &mut mid[1]);
        let a01 = add_lazy(a0, a1, v_eps);
        let b01 = add_lazy(b0, b1, v_eps);
        mac_prod(a01, b01, &mut lo[2], &mut mid[2]);

        mac_prod(a2, b2, &mut lo[3], &mut mid[3]);
        mac_prod(a3, b3, &mut lo[4], &mut mid[4]);
        let a23 = add_lazy(a2, a3, v_eps);
        let b23 = add_lazy(b2, b3, v_eps);
        mac_prod(a23, b23, &mut lo[5], &mut mid[5]);

        let a0123 = add_lazy(a01, canon(a23, v_p), v_eps);
        let b0123 = add_lazy(b01, canon(b23, v_p), v_eps);
        mac_prod(a0123, b0123, &mut lo[8], &mut mid[8]);

        let a02 = add_lazy(a0, a2, v_eps);
        let b02 = add_lazy(b0, b2, v_eps);
        mac_prod(a02, b02, &mut lo[6], &mut mid[6]);

        let a13 = add_lazy(a1, a3, v_eps);
        let b13 = add_lazy(b1, b3, v_eps);
        mac_prod(a13, b13, &mut lo[7], &mut mid[7]);
    }

    /// Multiply-free canonical reduction of `lo + (mid << 32)` modulo `P`.
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn reduce_limb2(
        lo: uint64x2_t,
        mid: uint64x2_t,
        v_bit32: uint64x2_t,
        v_eps: uint64x2_t,
        v_p: uint64x2_t,
    ) -> uint64x2_t {
        let m = vsraq_n_u64::<32>(mid, lo);
        let m_h = vshrq_n_u64::<32>(m);
        let m_h31 = vsubq_u64(vshlq_n_u64::<5>(m_h), m_h);
        let u = vaddw_u32(m_h31, vmovn_u64(lo));
        let v = vaddw_u32(vsraq_n_u64::<32>(m_h, u), vmovn_u64(m));
        let c_mask = vtstq_u64(v, v_bit32);
        let res0 = vsliq_n_u64::<32>(u, v);
        let res = vaddq_u64(res0, vandq_u64(c_mask, v_eps));
        canon(res, v_p)
    }

    /// Canonical `(a * w) mod P` for arbitrary `a in [0, 2^64)` and canonical `w < P`.
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn mul_mod_p(
        a: uint64x2_t,
        w_lo: uint32x2_t,
        w_hi: uint32x2_t,
        v_bit32: uint64x2_t,
        v_eps: uint64x2_t,
        v_p: uint64x2_t,
    ) -> uint64x2_t {
        let a_lo = vmovn_u64(a);
        let a_hi = vshrn_n_u64::<32>(a);
        let p0 = vreinterpretq_u32_u64(vmull_u32(a_lo, w_lo));
        let p1 = vreinterpretq_u32_u64(vmull_u32(a_lo, w_hi));
        let p2 = vreinterpretq_u32_u64(vmull_u32(a_hi, w_lo));
        let p3 = vreinterpretq_u32_u64(vmull_u32(a_hi, w_hi));

        let lo10 = vuzp1q_u32(p1, p0);
        let hi01 = vuzp2q_u32(p0, p1);
        let lo23 = vuzp1q_u32(p2, p3);
        let hi23 = vuzp2q_u32(p2, p3);

        let s32 = vaddw_u32(
            vaddl_u32(vget_low_u32(hi01), vget_low_u32(lo10)),
            vget_low_u32(lo23),
        );
        let s64 = vaddw_u32(vaddl_high_u32(hi01, lo23), vget_low_u32(hi23));
        let mid = vaddq_u64(vaddq_u64(s32, s64), vshll_high_n_u32::<5>(hi23));
        let mid_lo = vmovn_u64(mid);
        let mid_hi = vshrq_n_u64::<32>(mid);

        let k31 = vaddw_high_u32(vaddq_u64(s64, mid_hi), hi23);
        let low2 = vaddw_high_u32(vsubq_u64(vshlq_n_u64::<5>(k31), k31), lo10);
        let hi2 = vaddw_u32(vsraq_n_u64::<32>(mid_hi, low2), mid_lo);

        let c_mask = vtstq_u64(hi2, v_bit32);
        let res0 = vsliq_n_u64::<32>(low2, hi2);
        let res = vaddq_u64(res0, vandq_u64(c_mask, v_eps));
        canon(res, v_p)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn finish_group(
        lo: &[uint64x2_t; 9],
        mid: &[uint64x2_t; 9],
        g: usize,
        dst_ptr: *mut u64,
        v_eps: uint64x2_t,
        v_p: uint64x2_t,
    ) {
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let c: [uint64x2_t; 9] =
            std::array::from_fn(|ch| reduce_limb2(lo[ch], mid[ch], v_bit32, v_eps, v_p));

        let pl1 = sub_mod_p(sub_mod_p(c[2], c[0], v_p), c[1], v_p);
        let ph1 = sub_mod_p(sub_mod_p(c[5], c[3], v_p), c[4], v_p);
        let pm1 = sub_mod_p(sub_mod_p(c[8], c[6], v_p), c[7], v_p);
        let d2 = sub_mod_p(sub_mod_p(add_mod_p(c[1], c[6], v_p), c[0], v_p), c[3], v_p);
        let d3 = sub_mod_p(sub_mod_p(pm1, pl1, v_p), ph1, v_p);
        let d4 = sub_mod_p(sub_mod_p(add_mod_p(c[3], c[7], v_p), c[1], v_p), c[4], v_p);

        let psi = vld1q_u64(SLOT_PSIS_U64.as_ptr().add(g * 2));
        let psi_lo = vmovn_u64(psi);
        let psi_hi = vshrn_n_u64::<32>(psi);

        let o0 = add_mod_p(c[0], mul_mod_p(d4, psi_lo, psi_hi, v_bit32, v_eps, v_p), v_p);
        let o1 = add_mod_p(pl1, mul_mod_p(ph1, psi_lo, psi_hi, v_bit32, v_eps, v_p), v_p);
        let o2 = add_mod_p(d2, mul_mod_p(c[4], psi_lo, psi_hi, v_bit32, v_eps, v_p), v_p);

        store_2slots(dst_ptr.add(g * 8), o0, o1, o2, d3);
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn mac_refs_owned_neon(
        refs: &[(&RqNtt, &RqNtt)],
        owned: &[(&RqNtt, RqNtt)],
    ) -> RqNtt {
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);
        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..8 {
            let coeff_off = g * 8;
            let mut lo = [vdupq_n_u64(0); 9];
            let mut mid = [vdupq_n_u64(0); 9];
            for &(a, b) in refs {
                step_group(
                    &mut lo,
                    &mut mid,
                    (a.0.as_ptr() as *const u64).add(coeff_off),
                    (b.0.as_ptr() as *const u64).add(coeff_off),
                    v_eps,
                    v_p,
                );
            }
            for (a, b) in owned {
                step_group(
                    &mut lo,
                    &mut mid,
                    (a.0.as_ptr() as *const u64).add(coeff_off),
                    (b.0.as_ptr() as *const u64).add(coeff_off),
                    v_eps,
                    v_p,
                );
            }
            finish_group(&lo, &mid, g, out_ptr, v_eps, v_p);
        }
        RqNtt(out)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn mac_slices_neon(a: &[RqNtt], b: &[RqNtt]) -> RqNtt {
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);
        let len = a.len();
        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..8 {
            let coeff_off = g * 8;
            let mut lo = [vdupq_n_u64(0); 9];
            let mut mid = [vdupq_n_u64(0); 9];
            for idx in 0..len {
                step_group(
                    &mut lo,
                    &mut mid,
                    (a.get_unchecked(idx).0.as_ptr() as *const u64).add(coeff_off),
                    (b.get_unchecked(idx).0.as_ptr() as *const u64).add(coeff_off),
                    v_eps,
                    v_p,
                );
            }
            finish_group(&lo, &mid, g, out_ptr, v_eps, v_p);
        }
        RqNtt(out)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn prefix_sums_neon(
        beta_ntt: &[RqNtt],
        b_col: &[RqNtt],
        needs: &[(usize, usize)],
        col_j: usize,
        out: &mut [RqNtt],
    ) {
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);
        let kmax = b_col.len();

        for g in 0..8 {
            let coeff_off = g * 8;
            let mut lo = [vdupq_n_u64(0); 9];
            let mut mid = [vdupq_n_u64(0); 9];
            let mut done = 0usize;
            for (i, &(k, len)) in needs.iter().enumerate() {
                if k > kmax {
                    break;
                }
                while done < k {
                    step_group(
                        &mut lo,
                        &mut mid,
                        (beta_ntt.get_unchecked(done).0.as_ptr() as *const u64).add(coeff_off),
                        (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(coeff_off),
                        v_eps,
                        v_p,
                    );
                    done += 1;
                }
                if len > col_j {
                    finish_group(&lo, &mid, g, out[i].0.as_mut_ptr() as *mut u64, v_eps, v_p);
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn forward_neon(a: &Rq) -> RqNtt {
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);

        let mut x = [0u64; D];
        let ap = a.0.as_ptr() as *const u64;
        let xp = x.as_mut_ptr();

        let w0 = FWD_L0.0;
        let w0_lo = vdup_n_u32((w0 & MASK32) as u32);
        let w0_hi = vdup_n_u32((w0 >> 32) as u32);
        for k in (0..32).step_by(2) {
            let u = vld1q_u64(ap.add(k));
            let v = vld1q_u64(ap.add(k + 32));
            let t = mul_mod_p(v, w0_lo, w0_hi, v_bit32, v_eps, v_p);
            let (s, d) = add_sub_lazy(u, t, v_eps);
            vst1q_u64(xp.add(k), s);
            vst1q_u64(xp.add(k + 32), d);
        }

        for b in 0..2 {
            let start = b * 32;
            let w = FWD_L1[b].0;
            let w_lo = vdup_n_u32((w & MASK32) as u32);
            let w_hi = vdup_n_u32((w >> 32) as u32);
            for k in (0..16).step_by(2) {
                let p_u = xp.add(start + k);
                let p_v = xp.add(start + k + 16);
                let u = vld1q_u64(p_u);
                let v = vld1q_u64(p_v);
                let t = mul_mod_p(v, w_lo, w_hi, v_bit32, v_eps, v_p);
                let (s, d) = add_sub_lazy(u, t, v_eps);
                vst1q_u64(p_u, s);
                vst1q_u64(p_v, d);
            }
        }

        for b in 0..4 {
            let start = b * 16;
            let w = FWD_L2[b].0;
            let w_lo = vdup_n_u32((w & MASK32) as u32);
            let w_hi = vdup_n_u32((w >> 32) as u32);
            for k in (0..8).step_by(2) {
                let p_u = xp.add(start + k);
                let p_v = xp.add(start + k + 8);
                let u = vld1q_u64(p_u);
                let v = vld1q_u64(p_v);
                let t = mul_mod_p(v, w_lo, w_hi, v_bit32, v_eps, v_p);
                let (s, d) = add_sub_lazy(u, t, v_eps);
                vst1q_u64(p_u, s);
                vst1q_u64(p_v, d);
            }
        }

        let mut out = [F::ZERO; D];
        let op = out.as_mut_ptr() as *mut u64;
        for b in 0..8 {
            let start = b * 8;
            let w = FWD_L3[b].0;
            let w_lo = vdup_n_u32((w & MASK32) as u32);
            let w_hi = vdup_n_u32((w >> 32) as u32);
            for k in (0..4).step_by(2) {
                let u = vld1q_u64(xp.add(start + k));
                let v = vld1q_u64(xp.add(start + k + 4));
                let t = mul_mod_p(v, w_lo, w_hi, v_bit32, v_eps, v_p);
                let (s, d) = add_sub_lazy(u, t, v_eps);
                vst1q_u64(op.add(start + k), canon(s, v_p));
                vst1q_u64(op.add(start + k + 4), canon(d, v_p));
            }
        }
        RqNtt(out)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn inverse_neon(src: &RqNtt) -> Rq {
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);

        let mut x = [0u64; D];
        let sp = src.0.as_ptr() as *const u64;
        let xp = x.as_mut_ptr();

        for b in 0..8 {
            let start = b * 8;
            let w = INV_L3[b].0;
            let w_lo = vdup_n_u32((w & MASK32) as u32);
            let w_hi = vdup_n_u32((w >> 32) as u32);
            for k in (0..4).step_by(2) {
                let u = vld1q_u64(sp.add(start + k));
                let v = vld1q_u64(sp.add(start + k + 4));
                let (s, d) = add_sub_lazy(u, v, v_eps);
                vst1q_u64(xp.add(start + k), canon(s, v_p));
                vst1q_u64(
                    xp.add(start + k + 4),
                    mul_mod_p(d, w_lo, w_hi, v_bit32, v_eps, v_p),
                );
            }
        }

        for b in 0..4 {
            let start = b * 16;
            let w = INV_L2[b].0;
            let w_lo = vdup_n_u32((w & MASK32) as u32);
            let w_hi = vdup_n_u32((w >> 32) as u32);
            for k in (0..8).step_by(2) {
                let p_u = xp.add(start + k);
                let p_v = xp.add(start + k + 8);
                let u = vld1q_u64(p_u);
                let v = vld1q_u64(p_v);
                let (s, d) = add_sub_lazy(u, v, v_eps);
                vst1q_u64(p_u, canon(s, v_p));
                vst1q_u64(p_v, mul_mod_p(d, w_lo, w_hi, v_bit32, v_eps, v_p));
            }
        }

        for b in 0..2 {
            let start = b * 32;
            let w = INV_L1[b].0;
            let w_lo = vdup_n_u32((w & MASK32) as u32);
            let w_hi = vdup_n_u32((w >> 32) as u32);
            for k in (0..16).step_by(2) {
                let p_u = xp.add(start + k);
                let p_v = xp.add(start + k + 16);
                let u = vld1q_u64(p_u);
                let v = vld1q_u64(p_v);
                let (s, d) = add_sub_lazy(u, v, v_eps);
                vst1q_u64(p_u, canon(s, v_p));
                vst1q_u64(p_v, mul_mod_p(d, w_lo, w_hi, v_bit32, v_eps, v_p));
            }
        }

        let inv16_lo = vdup_n_u32((INV_16.0 & MASK32) as u32);
        let inv16_hi = vdup_n_u32((INV_16.0 >> 32) as u32);
        let inv0_lo = vdup_n_u32((INV_L0_SCALED.0 & MASK32) as u32);
        let inv0_hi = vdup_n_u32((INV_L0_SCALED.0 >> 32) as u32);
        let mut out = [F::ZERO; D];
        let op = out.as_mut_ptr() as *mut u64;
        for k in (0..32).step_by(2) {
            let u = vld1q_u64(xp.add(k));
            let v = vld1q_u64(xp.add(k + 32));
            let (s, d) = add_sub_lazy(u, v, v_eps);
            vst1q_u64(
                op.add(k),
                mul_mod_p(s, inv16_lo, inv16_hi, v_bit32, v_eps, v_p),
            );
            vst1q_u64(
                op.add(k + 32),
                mul_mod_p(d, inv0_lo, inv0_hi, v_bit32, v_eps, v_p),
            );
        }
        Rq(out)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scale_neon(src: &RqNtt, s: F) -> RqNtt {
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);
        let w_lo = vdup_n_u32((s.0 & MASK32) as u32);
        let w_hi = vdup_n_u32((s.0 >> 32) as u32);

        let mut out = [F::ZERO; D];
        let sp = src.0.as_ptr() as *const u64;
        let op = out.as_mut_ptr() as *mut u64;
        for k in (0..D).step_by(2) {
            let v = vld1q_u64(sp.add(k));
            vst1q_u64(op.add(k), mul_mod_p(v, w_lo, w_hi, v_bit32, v_eps, v_p));
        }
        RqNtt(out)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn mac_prod_prepped(
        x: uint64x2_t,
        y_lo: uint32x2_t,
        y_hi: uint32x2_t,
        lo: &mut uint64x2_t,
        mid: &mut uint64x2_t,
    ) {
        let x_lo = vmovn_u64(x);
        let x_hi = vshrn_n_u64::<32>(x);

        let p0 = vreinterpretq_u32_u64(vmull_u32(x_lo, y_lo));
        let p1 = vreinterpretq_u32_u64(vmull_u32(x_lo, y_hi));
        let p2 = vreinterpretq_u32_u64(vmull_u32(x_hi, y_lo));
        let p3 = vreinterpretq_u32_u64(vmull_u32(x_hi, y_hi));

        let lo10 = vuzp1q_u32(p1, p0);
        let hi01 = vuzp2q_u32(p0, p1);
        let lo23 = vuzp1q_u32(p2, p3);
        let hi23 = vuzp2q_u32(p2, p3);

        let s32 = vaddw_u32(
            vaddl_u32(vget_low_u32(hi01), vget_low_u32(lo10)),
            vget_low_u32(lo23),
        );
        let s64 = vaddw_u32(vaddl_high_u32(hi01, lo23), vget_low_u32(hi23));
        let s64_96 = vaddw_high_u32(s64, hi23);

        *lo = vaddw_high_u32(*lo, lo10);
        *lo = vaddq_u64(*lo, vsubq_u64(vshlq_n_u64::<5>(s64_96), s64_96));

        let d_mid = vaddq_u64(vaddq_u64(s32, s64), vshll_high_n_u32::<5>(hi23));
        *mid = vaddq_u64(*mid, d_mid);
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn mac4_rq_neon(dst: &mut [F; D], w: [u64; 4], g_raw: &[[u64; D]; 4]) {
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);

        let wl: [uint32x2_t; 4] = core::array::from_fn(|c| vdup_n_u32((w[c] & MASK32) as u32));
        let wh: [uint32x2_t; 4] = core::array::from_fn(|c| vdup_n_u32((w[c] >> 32) as u32));
        let gps: [*const u64; 4] = core::array::from_fn(|c| g_raw[c].as_ptr());
        let dp = dst.as_mut_ptr() as *mut u64;

        for off in (0..D).step_by(2) {
            let dv = vld1q_u64(dp.add(off));
            let mut acc_lo = vmovl_u32(vmovn_u64(dv));
            let mut acc_mid = vshrq_n_u64::<32>(dv);
            for c in 0..4 {
                let x = vld1q_u64(gps[c].add(off));
                mac_prod_prepped(x, wl[c], wh[c], &mut acc_lo, &mut acc_mid);
            }
            vst1q_u64(
                dp.add(off),
                reduce_limb2(acc_lo, acc_mid, v_bit32, v_eps, v_p),
            );
        }
    }

    /// Compute `w[0] * a[0] + w[1] * a[1] + w[2] * a[2]` in `RqNtt` using 2-lane 32-bit
    /// `vmull_u32` accumulation and multiply-free `reduce_limb2`.
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn comb3_rq_ntt_neon(w: [u64; 3], a: &[RqNtt; 3]) -> RqNtt {
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);

        let wl: [uint32x2_t; 3] = core::array::from_fn(|c| vdup_n_u32((w[c] & MASK32) as u32));
        let wh: [uint32x2_t; 3] = core::array::from_fn(|c| vdup_n_u32((w[c] >> 32) as u32));
        let aps: [*const u64; 3] = core::array::from_fn(|c| a[c].0.as_ptr() as *const u64);
        let mut out = [F::ZERO; D];
        let op = out.as_mut_ptr() as *mut u64;

        for off in (0..D).step_by(2) {
            let mut acc_lo = vdupq_n_u64(0);
            let mut acc_mid = vdupq_n_u64(0);
            for c in 0..3 {
                let x = vld1q_u64(aps[c].add(off));
                mac_prod_prepped(x, wl[c], wh[c], &mut acc_lo, &mut acc_mid);
            }
            vst1q_u64(
                op.add(off),
                reduce_limb2(acc_lo, acc_mid, v_bit32, v_eps, v_p),
            );
        }
        RqNtt(out)
    }

    /// Accumulate `dst += w[0] * a[0] + w[1] * a[1] + w[2] * a[2]` in `RqNtt` using 2-lane 32-bit
    /// `vmull_u32` accumulation and multiply-free `reduce_limb2`.
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mac3_rq_ntt_neon(dst: &mut [F; D], w: [u64; 3], a: &[RqNtt; 3]) {
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);

        let wl: [uint32x2_t; 3] = core::array::from_fn(|c| vdup_n_u32((w[c] & MASK32) as u32));
        let wh: [uint32x2_t; 3] = core::array::from_fn(|c| vdup_n_u32((w[c] >> 32) as u32));
        let aps: [*const u64; 3] = core::array::from_fn(|c| a[c].0.as_ptr() as *const u64);
        let dp = dst.as_mut_ptr() as *mut u64;

        for off in (0..D).step_by(2) {
            let dv = vld1q_u64(dp.add(off));
            let mut acc_lo = vmovl_u32(vmovn_u64(dv));
            let mut acc_mid = vshrq_n_u64::<32>(dv);
            for c in 0..3 {
                let x = vld1q_u64(aps[c].add(off));
                mac_prod_prepped(x, wl[c], wh[c], &mut acc_lo, &mut acc_mid);
            }
            vst1q_u64(
                dp.add(off),
                reduce_limb2(acc_lo, acc_mid, v_bit32, v_eps, v_p),
            );
        }
    }
}

// ============================================================================
// Slot-wise register-resident scalar Karatsuba-9 MAC (`kara_reg`)
// ============================================================================

#[cfg(any(target_arch = "aarch64", test))]
pub(crate) mod kara_reg {
    use super::{EPSILON, SLOT_PSIS_U64};
    use crate::field::{F, P};
    use crate::mac16::RqNtt;
    use crate::ring::{reduce_u128, D};

    #[inline(always)]
    fn add_lazy_u64(u: u64, t_canon: u64) -> u64 {
        let (s, c) = u.overflowing_add(t_canon);
        if c { s.wrapping_add(EPSILON) } else { s }
    }

    #[inline(always)]
    fn mac1(w: &mut [u64; 3], x: u64, y: u64) {
        let p = crate::field::mul_wide(x, y);
        let (s0, c0) = w[0].overflowing_add(p as u64);
        let (s1, c1a) = w[1].overflowing_add((p >> 64) as u64);
        let (s1, c1b) = s1.overflowing_add(c0 as u64);
        w[0] = s0;
        w[1] = s1;
        w[2] = w[2].wrapping_add(c1a as u64 + c1b as u64);
    }

    #[inline(always)]
    fn step_slot(w: &mut [[u64; 3]; 9], a: &[F], b: &[F]) {
        let (a0, a1, a2, a3) = (a[0].0, a[1].0, a[2].0, a[3].0);
        let (b0, b1, b2, b3) = (b[0].0, b[1].0, b[2].0, b[3].0);
        let a01 = add_lazy_u64(a0, a1);
        let a23 = add_lazy_u64(a2, a3);
        let a02 = add_lazy_u64(a0, a2);
        let a13 = add_lazy_u64(a1, a3);
        let a0123 = add_lazy_u64(add_lazy_u64(a01, a2), a3);
        let b01 = add_lazy_u64(b0, b1);
        let b23 = add_lazy_u64(b2, b3);
        let b02 = add_lazy_u64(b0, b2);
        let b13 = add_lazy_u64(b1, b3);
        let b0123 = add_lazy_u64(add_lazy_u64(b01, b2), b3);

        mac1(&mut w[0], a0, b0);
        mac1(&mut w[1], a1, b1);
        mac1(&mut w[2], a01, b01);
        mac1(&mut w[3], a2, b2);
        mac1(&mut w[4], a3, b3);
        mac1(&mut w[5], a23, b23);
        mac1(&mut w[6], a02, b02);
        mac1(&mut w[7], a13, b13);
        mac1(&mut w[8], a0123, b0123);
    }

    #[inline(always)]
    fn reduce_w192_fast(w: &[u64; 3]) -> F {
        if w[2] == 0 {
            return reduce_u128((w[0] as u128) | ((w[1] as u128) << 64));
        }
        debug_assert!(w[2] < (1 << 20));
        // `2^128 ≡ 63 * 2^32 + 992 (mod P)` with `992 = 1024 - 32`.
        let w2 = w[2];
        let f = (((w2 << 6) - w2) << 32) + ((w2 << 10) - (w2 << 5));
        let (lo0, c0) = w[0].overflowing_add(f);
        let (hi0, c1) = w[1].overflowing_add(c0 as u64);
        if c1 {
            // One extra `2^128`: `lo0 < f < 2^59`, so adding `e2 = 63*2^32 + 992` cannot carry into `w2`.
            const E2: u64 = (63u64 << 32) + 992;
            let (lo1, c2) = lo0.overflowing_add(E2);
            let hi1 = hi0.wrapping_add(c2 as u64);
            reduce_u128((lo1 as u128) | ((hi1 as u128) << 64))
        } else {
            reduce_u128((lo0 as u128) | ((hi0 as u128) << 64))
        }
    }

    #[inline(always)]
    fn finish_slot(w: &[[u64; 3]; 9], s: usize, dst: &mut [F]) {
        let c: [F; 9] = core::array::from_fn(|ch| reduce_w192_fast(&w[ch]));
        let pl1 = c[2].sub(c[0]).sub(c[1]);
        let ph1 = c[5].sub(c[3]).sub(c[4]);
        let pm1 = c[8].sub(c[6]).sub(c[7]);
        let d2 = c[1].add(c[6]).sub(c[0]).sub(c[3]);
        let d3 = pm1.sub(pl1).sub(ph1);
        let d4 = c[3].add(c[7]).sub(c[1]).sub(c[4]);
        let psi = F(SLOT_PSIS_U64[s]);
        let _ = P;
        dst[0] = c[0].add(d4.mul(psi));
        dst[1] = pl1.add(ph1.mul(psi));
        dst[2] = d2.add(c[4].mul(psi));
        dst[3] = d3;
    }

    pub(crate) fn mac_refs_owned_kara_reg(
        refs: &[(&RqNtt, &RqNtt)],
        owned: &[(&RqNtt, RqNtt)],
    ) -> RqNtt {
        let mut out = [F::ZERO; D];
        for s in 0..16 {
            let base = s * 4;
            let mut w = [[0u64; 3]; 9];
            for &(a, b) in refs {
                step_slot(&mut w, &a.0[base..base + 4], &b.0[base..base + 4]);
            }
            for (a, b) in owned {
                step_slot(&mut w, &a.0[base..base + 4], &b.0[base..base + 4]);
            }
            finish_slot(&w, s, &mut out[base..base + 4]);
        }
        RqNtt(out)
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    pub(crate) fn mac_triples_kara_reg<P>(
        refs: &[(&RqNtt, &P, &RqNtt)],
        owned: &[(&RqNtt, &P, RqNtt)],
    ) -> RqNtt {
        let mut out = [F::ZERO; D];
        for s in 0..16 {
            let base = s * 4;
            let mut w = [[0u64; 3]; 9];
            for &(a, _, b) in refs {
                step_slot(&mut w, &a.0[base..base + 4], &b.0[base..base + 4]);
            }
            for (a, _, b) in owned {
                step_slot(&mut w, &a.0[base..base + 4], &b.0[base..base + 4]);
            }
            finish_slot(&w, s, &mut out[base..base + 4]);
        }
        RqNtt(out)
    }

    pub(crate) fn mac_slices_kara_reg(a: &[RqNtt], b: &[RqNtt]) -> RqNtt {
        let mut out = [F::ZERO; D];
        for s in 0..16 {
            let base = s * 4;
            let mut w = [[0u64; 3]; 9];
            for (ai, bi) in a.iter().zip(b.iter()) {
                step_slot(&mut w, &ai.0[base..base + 4], &bi.0[base..base + 4]);
            }
            finish_slot(&w, s, &mut out[base..base + 4]);
        }
        RqNtt(out)
    }

    pub(crate) fn prefix_sums_kara_reg(
        beta_ntt: &[RqNtt],
        b_col: &[RqNtt],
        needs: &[(usize, usize)],
        col_j: usize,
        out: &mut [RqNtt],
    ) {
        let kmax = b_col.len();
        for s in 0..16 {
            let base = s * 4;
            let mut w = [[0u64; 3]; 9];
            let mut done = 0usize;
            for (i, &(k, len)) in needs.iter().enumerate() {
                if k > kmax {
                    break;
                }
                while done < k {
                    step_slot(&mut w, &beta_ntt[done].0[base..base + 4], &b_col[done].0[base..base + 4]);
                    done += 1;
                }
                if len > col_j {
                    finish_slot(&w, s, &mut out[i].0[base..base + 4]);
                }
            }
        }
    }
}

// ============================================================================
// AArch64 NEON 22-bit 3-limb Karatsuba (`umlal .2d`) slot-MAC & CollapsedPoly4
// ============================================================================

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) mod neon_u22 {
    use super::{EPSILON, MASK32, SLOT_PSIS_U64};
    use crate::field::{F, P};
    use crate::mac16::RqNtt;
    use crate::ring::{Rq, D};
    use core::arch::aarch64::*;

    const MASK22_U64: u64 = (1u64 << 22) - 1;
    const MASK20_U64: u64 = (1u64 << 20) - 1;
    const MASK40_U64: u64 = (1u64 << 40) - 1;

    /// Pre-split 4-polynomial table for `dst += w0*P0 + w1*P1 + w2*P2 + w3*P3` on AArch64 NEON.
    ///
    /// Each polynomial coefficient `g < P` is decomposed once into 22-bit unsigned limbs
    /// `(g0, g1, g2)` plus Karatsuba sums `(g01, g02, g12)` in 4-coefficient `u32x4` groups (`6 KiB`
    /// total, L1D-resident), so per-column accumulation executes only `vld1q_u32` and fused
    /// `vmlal_u32`/`vmlal_high_u32` (`umlal .2d`) instructions.
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub(crate) struct GSplitNeonU22 {
        /// `[poly 0..4][group 0..16][limb 0..6 (g0, g1, g2, g01, g02, g12)][lane 0..4]`.
        limbs: [[[[u32; 4]; 6]; 16]; 4],
    }

    impl GSplitNeonU22 {
        pub(crate) fn from_raw(raw: &[[u64; D]; 4]) -> Self {
            let mut limbs = [[[[0u32; 4]; 6]; 16]; 4];
            for c in 0..4 {
                for grp in 0..16 {
                    let base = grp * 4;
                    for lane in 0..4 {
                        let v = raw[c][base + lane];
                        let g0 = (v & MASK22_U64) as u32;
                        let g1 = ((v >> 22) & MASK22_U64) as u32;
                        let g2 = (v >> 44) as u32;
                        limbs[c][grp][0][lane] = g0;
                        limbs[c][grp][1][lane] = g1;
                        limbs[c][grp][2][lane] = g2;
                        limbs[c][grp][3][lane] = g0 + g1;
                        limbs[c][grp][4][lane] = g0 + g2;
                        limbs[c][grp][5][lane] = g1 + g2;
                    }
                }
            }
            Self { limbs }
        }

        pub(crate) fn from_rq_arr(polys: &[Rq; 4]) -> Self {
            let mut raw = [[0u64; D]; 4];
            for c in 0..4 {
                for k in 0..D {
                    raw[c][k] = polys[c].0[k].0;
                }
            }
            Self::from_raw(&raw)
        }

        pub(crate) fn from_ntt_arr(polys: &[RqNtt; 4]) -> Self {
            let mut raw = [[0u64; D]; 4];
            for c in 0..4 {
                for k in 0..D {
                    raw[c][k] = polys[c].0[k].0;
                }
            }
            Self::from_raw(&raw)
        }

        #[inline]
        pub(crate) fn mac_into(&self, dst: &mut [F; D], w: [u64; 4]) {
            // SAFETY: NEON (`asimd`) is baseline on little-endian `aarch64`.
            unsafe { mac4_prepped_neon_u22(dst, w, self) };
        }

        #[inline]
        pub(crate) fn mac_split_into(
            &self,
            other: &Self,
            dst0: &mut [F; D],
            dst1: &mut [F; D],
            w: [u64; 4],
        ) {
            // SAFETY: NEON (`asimd`) is baseline on little-endian `aarch64`.
            unsafe { mac4_split_prepped_neon_u22(dst0, dst1, w, self, other) };
        }
    }

    /// Pre-split `RqNtt` operand for repeated slot-MAC multiplications (`beta_ntt`, `ca_ntt`).
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub(crate) struct PreppedNttU22 {
        /// `[slot_pair 0..8][ch 0..9][limb 0..6 (x0, x1, x2, x01, x02, x12)][lane 0..2]`.
        pub(crate) limbs: [[[[u32; 2]; 6]; 9]; 8],
    }

    impl PreppedNttU22 {
        pub(crate) fn from_ntt(a: &RqNtt) -> Self {
            let mut limbs = [[[[0u32; 2]; 6]; 9]; 8];
            for g in 0..8 {
                let s0 = g * 8;
                let s1 = s0 + 4;
                let split = |v: u64| -> [u32; 3] {
                    [
                        (v & MASK22_U64) as u32,
                        ((v >> 22) & MASK22_U64) as u32,
                        (v >> 44) as u32,
                    ]
                };
                let mut base_l = [[[0u32; 2]; 3]; 4];
                for r in 0..4 {
                    let p0 = split(a.0[s0 + r].0);
                    let p1 = split(a.0[s1 + r].0);
                    for m in 0..3 {
                        base_l[r][m] = [p0[m], p1[m]];
                    }
                }
                let add3 = |x: &[[u32; 2]; 3], y: &[[u32; 2]; 3]| -> [[u32; 2]; 3] {
                    core::array::from_fn(|m| [x[m][0] + y[m][0], x[m][1] + y[m][1]])
                };
                let a01 = add3(&base_l[0], &base_l[1]);
                let a23 = add3(&base_l[2], &base_l[3]);
                let a02 = add3(&base_l[0], &base_l[2]);
                let a13 = add3(&base_l[1], &base_l[3]);
                let a0123 = add3(&a01, &a23);
                let ch_src = [
                    base_l[0], base_l[1], a01, base_l[2], base_l[3], a23, a02, a13, a0123,
                ];
                for ch in 0..9 {
                    let [x0, x1, x2] = ch_src[ch];
                    limbs[g][ch] = [
                        x0,
                        x1,
                        x2,
                        [x0[0] + x1[0], x0[1] + x1[1]],
                        [x0[0] + x2[0], x0[1] + x2[1]],
                        [x1[0] + x2[0], x1[1] + x2[1]],
                    ];
                }
            }
            Self { limbs }
        }
    }

    #[inline(always)]
    unsafe fn canon(x: uint64x2_t, v_p: uint64x2_t) -> uint64x2_t {
        let ge = vcgeq_u64(x, v_p);
        vsubq_u64(x, vandq_u64(ge, v_p))
    }

    #[inline(always)]
    unsafe fn add_lazy(u: uint64x2_t, t: uint64x2_t, v_eps: uint64x2_t) -> uint64x2_t {
        let s = vaddq_u64(u, t);
        let c = vcgtq_u64(u, s);
        vaddq_u64(s, vandq_u64(c, v_eps))
    }

    #[inline(always)]
    unsafe fn sub_mod_p(x: uint64x2_t, y: uint64x2_t, v_p: uint64x2_t) -> uint64x2_t {
        let lt = vcltq_u64(x, y);
        vaddq_u64(vsubq_u64(x, y), vandq_u64(lt, v_p))
    }

    #[inline(always)]
    unsafe fn add_mod_p(x: uint64x2_t, y: uint64x2_t, v_p: uint64x2_t) -> uint64x2_t {
        sub_mod_p(x, vsubq_u64(v_p, y), v_p)
    }

    #[inline(always)]
    unsafe fn reduce_limb2(
        lo: uint64x2_t,
        mid: uint64x2_t,
        v_bit32: uint64x2_t,
        v_eps: uint64x2_t,
        v_p: uint64x2_t,
    ) -> uint64x2_t {
        let m = vsraq_n_u64::<32>(mid, lo);
        let m_h = vshrq_n_u64::<32>(m);
        let m_h31 = vsubq_u64(vshlq_n_u64::<5>(m_h), m_h);
        let u = vaddw_u32(m_h31, vmovn_u64(lo));
        let v = vaddw_u32(vsraq_n_u64::<32>(m_h, u), vmovn_u64(m));
        let c_mask = vtstq_u64(v, v_bit32);
        let res0 = vsliq_n_u64::<32>(u, v);
        let res = vaddq_u64(res0, vandq_u64(c_mask, v_eps));
        canon(res, v_p)
    }

    /// Interpolate Karatsuba-6 accumulators `(u0, u1, u2, u01, u12, u02)` and reduce
    /// `c0 + c1*2^22 + c2*2^44 + c3*2^66 + c4*2^88` modulo `P` without multiplications.
    #[inline(always)]
    unsafe fn reduce_kara6_u22(
        u0: uint64x2_t,
        u1: uint64x2_t,
        u2: uint64x2_t,
        u01: uint64x2_t,
        u12: uint64x2_t,
        u02: uint64x2_t,
        v_m22: uint64x2_t,
        v_m20: uint64x2_t,
        v_m40: uint64x2_t,
        v_bit32: uint64x2_t,
        v_eps: uint64x2_t,
        v_p: uint64x2_t,
    ) -> uint64x2_t {
        let c0 = u0;
        let c1 = vsubq_u64(vsubq_u64(u01, u0), u1);
        let c2 = vaddq_u64(vsubq_u64(vsubq_u64(u02, u0), u2), u1);
        let c3 = vsubq_u64(vsubq_u64(u12, u1), u2);
        let c4 = u2;

        let r0 = vandq_u64(c0, v_m22);
        let t1 = vaddq_u64(c1, vshrq_n_u64::<22>(c0));
        let r1 = vandq_u64(t1, v_m22);
        let t2 = vaddq_u64(c2, vshrq_n_u64::<22>(t1));
        let r2 = vandq_u64(t2, v_m22);
        let t3 = vaddq_u64(c3, vshrq_n_u64::<22>(t2));
        let r3 = vandq_u64(t3, v_m22);
        let t4 = vaddq_u64(c4, vshrq_n_u64::<22>(t3));

        let w0 = vorrq_u64(
            vorrq_u64(r0, vshlq_n_u64::<22>(r1)),
            vshlq_n_u64::<44>(vandq_u64(r2, v_m20)),
        );
        let w1 = vorrq_u64(
            vorrq_u64(vshrq_n_u64::<20>(r2), vshlq_n_u64::<2>(r3)),
            vshlq_n_u64::<24>(vandq_u64(t4, v_m40)),
        );
        let w2 = vshrq_n_u64::<40>(t4);

        let w2_63_hi = vsubq_u64(vshlq_n_u64::<6>(w2), w2);
        let w2_992_lo = vsubq_u64(vshlq_n_u64::<10>(w2), vshlq_n_u64::<5>(w2));

        let w1_lo = vmovl_u32(vmovn_u64(w1));
        let w1_hi = vshrq_n_u64::<32>(w1);
        let w1_sum = vaddq_u64(w1_lo, w1_hi);
        let w1_31 = vsubq_u64(vshlq_n_u64::<5>(w1_sum), w1_sum);

        let lo = vaddq_u64(vaddq_u64(vmovl_u32(vmovn_u64(w0)), w2_992_lo), w1_31);
        let mid = vaddq_u64(
            vaddq_u64(vshrq_n_u64::<32>(w0), w2_63_hi),
            vaddq_u64(w1_lo, vshlq_n_u64::<5>(w1_hi)),
        );
        reduce_limb2(lo, mid, v_bit32, v_eps, v_p)
    }

    #[inline(always)]
    unsafe fn split_u22(v: uint64x2_t, m22: uint32x2_t) -> (uint32x2_t, uint32x2_t, uint32x2_t) {
        let v22 = vshrq_n_u64::<22>(v);
        (
            vand_u32(vmovn_u64(v), m22),
            vand_u32(vmovn_u64(v22), m22),
            vshrn_n_u64::<22>(v22),
        )
    }

    #[inline(always)]
    unsafe fn umlal_kara6(
        acc: &mut [uint64x2_t; 6],
        x0: uint32x2_t,
        x1: uint32x2_t,
        x2: uint32x2_t,
        y0: uint32x2_t,
        y1: uint32x2_t,
        y2: uint32x2_t,
    ) {
        let x01 = vadd_u32(x0, x1);
        let x02 = vadd_u32(x0, x2);
        let x12 = vadd_u32(x1, x2);
        let y01 = vadd_u32(y0, y1);
        let y02 = vadd_u32(y0, y2);
        let y12 = vadd_u32(y1, y2);
        acc[0] = vmlal_u32(acc[0], x0, y0);
        acc[1] = vmlal_u32(acc[1], x1, y1);
        acc[2] = vmlal_u32(acc[2], x2, y2);
        acc[3] = vmlal_u32(acc[3], x01, y01);
        acc[4] = vmlal_u32(acc[4], x12, y12);
        acc[5] = vmlal_u32(acc[5], x02, y02);
    }

    #[inline(always)]
    unsafe fn umlal_kara6_prepped(
        acc: &mut [uint64x2_t; 6],
        xp: &[[u32; 2]; 6],
        y0: uint32x2_t,
        y1: uint32x2_t,
        y2: uint32x2_t,
    ) {
        let p01 = vld1q_u32(xp[0].as_ptr()); // [x0_0, x0_1, x1_0, x1_1]
        let p23 = vld1q_u32(xp[2].as_ptr()); // [x2_0, x2_1, x01_0, x01_1]
        let p45 = vld1q_u32(xp[4].as_ptr()); // [x02_0, x02_1, x12_0, x12_1]
        let y01 = vadd_u32(y0, y1);
        let y02 = vadd_u32(y0, y2);
        let y12 = vadd_u32(y1, y2);
        acc[0] = vmlal_u32(acc[0], vget_low_u32(p01), y0);
        acc[1] = vmlal_u32(acc[1], vget_high_u32(p01), y1);
        acc[2] = vmlal_u32(acc[2], vget_low_u32(p23), y2);
        acc[3] = vmlal_u32(acc[3], vget_high_u32(p23), y01);
        acc[4] = vmlal_u32(acc[4], vget_high_u32(p45), y12);
        acc[5] = vmlal_u32(acc[5], vget_low_u32(p45), y02);
    }

    #[inline(always)]
    unsafe fn finish_2slots_from_channels(
        c: &[uint64x2_t; 9],
        g: usize,
        out_ptr: *mut u64,
        v_bit32: uint64x2_t,
        v_eps: uint64x2_t,
        v_p: uint64x2_t,
    ) {
        let pl1 = sub_mod_p(sub_mod_p(c[2], c[0], v_p), c[1], v_p);
        let ph1 = sub_mod_p(sub_mod_p(c[5], c[3], v_p), c[4], v_p);
        let pm1 = sub_mod_p(sub_mod_p(c[8], c[6], v_p), c[7], v_p);
        let d2 = sub_mod_p(sub_mod_p(add_mod_p(c[1], c[6], v_p), c[0], v_p), c[3], v_p);
        let d3 = sub_mod_p(sub_mod_p(pm1, pl1, v_p), ph1, v_p);
        let d4 = sub_mod_p(sub_mod_p(add_mod_p(c[3], c[7], v_p), c[1], v_p), c[4], v_p);

        let psi = vld1q_u64(SLOT_PSIS_U64.as_ptr().add(g * 2));
        let psi_lo = vmovn_u64(psi);
        let psi_hi = vshrn_n_u64::<32>(psi);

        let mul_psi = |x: uint64x2_t| -> uint64x2_t {
            let x_lo = vmovn_u64(x);
            let x_hi = vshrn_n_u64::<32>(x);
            let p0 = vmull_u32(x_lo, psi_lo);
            let p1 = vmull_u32(x_lo, psi_hi);
            let p2 = vmull_u32(x_hi, psi_lo);
            let p3 = vmull_u32(x_hi, psi_hi);
            let s64 = vsraq_n_u64::<32>(vsraq_n_u64::<32>(vmovl_u32(vmovn_u64(p3)), p1), p2);
            let p3_hi = vshrq_n_u64::<32>(p3);
            let s64_96 = vaddq_u64(s64, p3_hi);
            let lo = vaddq_u64(
                vmovl_u32(vmovn_u64(p0)),
                vsubq_u64(vshlq_n_u64::<5>(s64_96), s64_96),
            );
            let mid = vaddq_u64(
                vaddw_u32(vaddw_u32(vshrq_n_u64::<32>(p0), vmovn_u64(p1)), vmovn_u64(p2)),
                vaddq_u64(s64, vshlq_n_u64::<5>(p3_hi)),
            );
            reduce_limb2(lo, mid, v_bit32, v_eps, v_p)
        };

        let o0 = add_mod_p(c[0], mul_psi(d4), v_p);
        let o1 = add_mod_p(pl1, mul_psi(ph1), v_p);
        let o2 = add_mod_p(d2, mul_psi(c[4]), v_p);
        let o3 = d3;

        let dst = out_ptr.add(g * 8);
        vst1q_u64(dst, vzip1q_u64(o0, o1));
        vst1q_u64(dst.add(2), vzip1q_u64(o2, o3));
        vst1q_u64(dst.add(4), vzip2q_u64(o0, o1));
        vst1q_u64(dst.add(6), vzip2q_u64(o2, o3));
    }

    #[inline(always)]
    unsafe fn step_pair_triplet0(
        acc0: &mut [uint64x2_t; 6],
        acc1: &mut [uint64x2_t; 6],
        acc2: &mut [uint64x2_t; 6],
        ap: *const u64,
        bp: *const u64,
        m22: uint32x2_t,
    ) {
        let ar0 = vld1q_u64(ap);
        let ar2 = vld1q_u64(ap.add(4));
        let br0 = vld1q_u64(bp);
        let br2 = vld1q_u64(bp.add(4));
        let (a0_0, a0_1, a0_2) = split_u22(vzip1q_u64(ar0, ar2), m22);
        let (a1_0, a1_1, a1_2) = split_u22(vzip2q_u64(ar0, ar2), m22);
        let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
        let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);

        umlal_kara6(acc0, a0_0, a0_1, a0_2, b0_0, b0_1, b0_2);
        umlal_kara6(acc1, a1_0, a1_1, a1_2, b1_0, b1_1, b1_2);
        umlal_kara6(
            acc2,
            vadd_u32(a0_0, a1_0),
            vadd_u32(a0_1, a1_1),
            vadd_u32(a0_2, a1_2),
            vadd_u32(b0_0, b1_0),
            vadd_u32(b0_1, b1_1),
            vadd_u32(b0_2, b1_2),
        );
    }

    #[inline(always)]
    unsafe fn step_pair_triplet2(
        acc6: &mut [uint64x2_t; 6],
        acc7: &mut [uint64x2_t; 6],
        acc8: &mut [uint64x2_t; 6],
        ap: *const u64,
        bp: *const u64,
        m22: uint32x2_t,
    ) {
        let ar0 = vld1q_u64(ap);
        let ar1 = vld1q_u64(ap.add(2));
        let ar2 = vld1q_u64(ap.add(4));
        let ar3 = vld1q_u64(ap.add(6));
        let br0 = vld1q_u64(bp);
        let br1 = vld1q_u64(bp.add(2));
        let br2 = vld1q_u64(bp.add(4));
        let br3 = vld1q_u64(bp.add(6));

        let (a0_0, a0_1, a0_2) = split_u22(vzip1q_u64(ar0, ar2), m22);
        let (a1_0, a1_1, a1_2) = split_u22(vzip2q_u64(ar0, ar2), m22);
        let (a2_0, a2_1, a2_2) = split_u22(vzip1q_u64(ar1, ar3), m22);
        let (a3_0, a3_1, a3_2) = split_u22(vzip2q_u64(ar1, ar3), m22);

        let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
        let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
        let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br1, br3), m22);
        let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br1, br3), m22);

        let a02_0 = vadd_u32(a0_0, a2_0);
        let a02_1 = vadd_u32(a0_1, a2_1);
        let a02_2 = vadd_u32(a0_2, a2_2);
        let a13_0 = vadd_u32(a1_0, a3_0);
        let a13_1 = vadd_u32(a1_1, a3_1);
        let a13_2 = vadd_u32(a1_2, a3_2);

        let b02_0 = vadd_u32(b0_0, b2_0);
        let b02_1 = vadd_u32(b0_1, b2_1);
        let b02_2 = vadd_u32(b0_2, b2_2);
        let b13_0 = vadd_u32(b1_0, b3_0);
        let b13_1 = vadd_u32(b1_1, b3_1);
        let b13_2 = vadd_u32(b1_2, b3_2);

        umlal_kara6(acc6, a02_0, a02_1, a02_2, b02_0, b02_1, b02_2);
        umlal_kara6(acc7, a13_0, a13_1, a13_2, b13_0, b13_1, b13_2);
        umlal_kara6(
            acc8,
            vadd_u32(a02_0, a13_0),
            vadd_u32(a02_1, a13_1),
            vadd_u32(a02_2, a13_2),
            vadd_u32(b02_0, b13_0),
            vadd_u32(b02_1, b13_1),
            vadd_u32(b02_2, b13_2),
        );
    }

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mac_refs_owned_neon_u22(
        refs: &[(&RqNtt, &RqNtt)],
        owned: &[(&RqNtt, RqNtt)],
    ) -> RqNtt {
        let m22 = vdup_n_u32(MASK22_U64 as u32);
        let v_m22 = vdupq_n_u64(MASK22_U64);
        let v_m20 = vdupq_n_u64(MASK20_U64);
        let v_m40 = vdupq_n_u64(MASK40_U64);
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..8 {
            let off = g * 8;
            let mut c = [vdupq_n_u64(0); 9];

            // Triplet 0: channels 0, 1, 2 (coefficients 0, 1 of each slot).
            {
                let mut a0 = [vdupq_n_u64(0); 6];
                let mut a1 = [vdupq_n_u64(0); 6];
                let mut a2 = [vdupq_n_u64(0); 6];
                for &(a, b) in refs {
                    step_pair_triplet0(
                        &mut a0,
                        &mut a1,
                        &mut a2,
                        (a.0.as_ptr() as *const u64).add(off),
                        (b.0.as_ptr() as *const u64).add(off),
                        m22,
                    );
                }
                for (a, b) in owned {
                    step_pair_triplet0(
                        &mut a0,
                        &mut a1,
                        &mut a2,
                        (a.0.as_ptr() as *const u64).add(off),
                        (b.0.as_ptr() as *const u64).add(off),
                        m22,
                    );
                }
                c[0] = reduce_kara6_u22(
                    a0[0], a0[1], a0[2], a0[3], a0[4], a0[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[1] = reduce_kara6_u22(
                    a1[0], a1[1], a1[2], a1[3], a1[4], a1[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[2] = reduce_kara6_u22(
                    a2[0], a2[1], a2[2], a2[3], a2[4], a2[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }

            // Triplet 1: channels 3, 4, 5 (coefficients 2, 3 of each slot = `off + 2`).
            {
                let mut a3 = [vdupq_n_u64(0); 6];
                let mut a4 = [vdupq_n_u64(0); 6];
                let mut a5 = [vdupq_n_u64(0); 6];
                for &(a, b) in refs {
                    step_pair_triplet0(
                        &mut a3,
                        &mut a4,
                        &mut a5,
                        (a.0.as_ptr() as *const u64).add(off + 2),
                        (b.0.as_ptr() as *const u64).add(off + 2),
                        m22,
                    );
                }
                for (a, b) in owned {
                    step_pair_triplet0(
                        &mut a3,
                        &mut a4,
                        &mut a5,
                        (a.0.as_ptr() as *const u64).add(off + 2),
                        (b.0.as_ptr() as *const u64).add(off + 2),
                        m22,
                    );
                }
                c[3] = reduce_kara6_u22(
                    a3[0], a3[1], a3[2], a3[3], a3[4], a3[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[4] = reduce_kara6_u22(
                    a4[0], a4[1], a4[2], a4[3], a4[4], a4[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[5] = reduce_kara6_u22(
                    a5[0], a5[1], a5[2], a5[3], a5[4], a5[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }

            // Triplet 2: channels 6, 7, 8.
            {
                let mut a6 = [vdupq_n_u64(0); 6];
                let mut a7 = [vdupq_n_u64(0); 6];
                let mut a8 = [vdupq_n_u64(0); 6];
                for &(a, b) in refs {
                    step_pair_triplet2(
                        &mut a6,
                        &mut a7,
                        &mut a8,
                        (a.0.as_ptr() as *const u64).add(off),
                        (b.0.as_ptr() as *const u64).add(off),
                        m22,
                    );
                }
                for (a, b) in owned {
                    step_pair_triplet2(
                        &mut a6,
                        &mut a7,
                        &mut a8,
                        (a.0.as_ptr() as *const u64).add(off),
                        (b.0.as_ptr() as *const u64).add(off),
                        m22,
                    );
                }
                c[6] = reduce_kara6_u22(
                    a6[0], a6[1], a6[2], a6[3], a6[4], a6[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[7] = reduce_kara6_u22(
                    a7[0], a7[1], a7[2], a7[3], a7[4], a7[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[8] = reduce_kara6_u22(
                    a8[0], a8[1], a8[2], a8[3], a8[4], a8[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }

            finish_2slots_from_channels(&c, g, out_ptr, v_bit32, v_eps, v_p);
        }
        RqNtt(out)
    }

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mac_slices_neon_u22(a: &[RqNtt], b: &[RqNtt]) -> RqNtt {
        let m22 = vdup_n_u32(MASK22_U64 as u32);
        let v_m22 = vdupq_n_u64(MASK22_U64);
        let v_m20 = vdupq_n_u64(MASK20_U64);
        let v_m40 = vdupq_n_u64(MASK40_U64);
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);
        let len = a.len();

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..8 {
            let off = g * 8;
            let mut c = [vdupq_n_u64(0); 9];

            {
                let mut a0 = [vdupq_n_u64(0); 6];
                let mut a1 = [vdupq_n_u64(0); 6];
                let mut a2 = [vdupq_n_u64(0); 6];
                for idx in 0..len {
                    step_pair_triplet0(
                        &mut a0,
                        &mut a1,
                        &mut a2,
                        (a.get_unchecked(idx).0.as_ptr() as *const u64).add(off),
                        (b.get_unchecked(idx).0.as_ptr() as *const u64).add(off),
                        m22,
                    );
                }
                c[0] = reduce_kara6_u22(
                    a0[0], a0[1], a0[2], a0[3], a0[4], a0[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[1] = reduce_kara6_u22(
                    a1[0], a1[1], a1[2], a1[3], a1[4], a1[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[2] = reduce_kara6_u22(
                    a2[0], a2[1], a2[2], a2[3], a2[4], a2[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }
            {
                let mut a3 = [vdupq_n_u64(0); 6];
                let mut a4 = [vdupq_n_u64(0); 6];
                let mut a5 = [vdupq_n_u64(0); 6];
                for idx in 0..len {
                    step_pair_triplet0(
                        &mut a3,
                        &mut a4,
                        &mut a5,
                        (a.get_unchecked(idx).0.as_ptr() as *const u64).add(off + 2),
                        (b.get_unchecked(idx).0.as_ptr() as *const u64).add(off + 2),
                        m22,
                    );
                }
                c[3] = reduce_kara6_u22(
                    a3[0], a3[1], a3[2], a3[3], a3[4], a3[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[4] = reduce_kara6_u22(
                    a4[0], a4[1], a4[2], a4[3], a4[4], a4[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[5] = reduce_kara6_u22(
                    a5[0], a5[1], a5[2], a5[3], a5[4], a5[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }
            {
                let mut a6 = [vdupq_n_u64(0); 6];
                let mut a7 = [vdupq_n_u64(0); 6];
                let mut a8 = [vdupq_n_u64(0); 6];
                for idx in 0..len {
                    step_pair_triplet2(
                        &mut a6,
                        &mut a7,
                        &mut a8,
                        (a.get_unchecked(idx).0.as_ptr() as *const u64).add(off),
                        (b.get_unchecked(idx).0.as_ptr() as *const u64).add(off),
                        m22,
                    );
                }
                c[6] = reduce_kara6_u22(
                    a6[0], a6[1], a6[2], a6[3], a6[4], a6[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[7] = reduce_kara6_u22(
                    a7[0], a7[1], a7[2], a7[3], a7[4], a7[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[8] = reduce_kara6_u22(
                    a8[0], a8[1], a8[2], a8[3], a8[4], a8[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }

            finish_2slots_from_channels(&c, g, out_ptr, v_bit32, v_eps, v_p);
        }
        RqNtt(out)
    }

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mac_prepped_slice_neon_u22(
        a: &[PreppedNttU22],
        b: &[RqNtt],
    ) -> RqNtt {
        debug_assert_eq!(a.len(), b.len());
        let m22 = vdup_n_u32(MASK22_U64 as u32);
        let v_m22 = vdupq_n_u64(MASK22_U64);
        let v_m20 = vdupq_n_u64(MASK20_U64);
        let v_m40 = vdupq_n_u64(MASK40_U64);
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);
        let len = a.len();

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..8 {
            let off = g * 8;
            let mut c = [vdupq_n_u64(0); 9];

            {
                let mut a0 = [vdupq_n_u64(0); 6];
                let mut a1 = [vdupq_n_u64(0); 6];
                let mut a2 = [vdupq_n_u64(0); 6];
                for idx in 0..len {
                    let bp = (b.get_unchecked(idx).0.as_ptr() as *const u64).add(off);
                    let br0 = vld1q_u64(bp);
                    let br2 = vld1q_u64(bp.add(4));
                    let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let al = &a.get_unchecked(idx).limbs[g];
                    umlal_kara6_prepped(&mut a0, &al[0], b0_0, b0_1, b0_2);
                    umlal_kara6_prepped(&mut a1, &al[1], b1_0, b1_1, b1_2);
                    umlal_kara6_prepped(
                        &mut a2,
                        &al[2],
                        vadd_u32(b0_0, b1_0),
                        vadd_u32(b0_1, b1_1),
                        vadd_u32(b0_2, b1_2),
                    );
                }
                c[0] = reduce_kara6_u22(
                    a0[0], a0[1], a0[2], a0[3], a0[4], a0[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[1] = reduce_kara6_u22(
                    a1[0], a1[1], a1[2], a1[3], a1[4], a1[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[2] = reduce_kara6_u22(
                    a2[0], a2[1], a2[2], a2[3], a2[4], a2[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }
            {
                let mut a3 = [vdupq_n_u64(0); 6];
                let mut a4 = [vdupq_n_u64(0); 6];
                let mut a5 = [vdupq_n_u64(0); 6];
                for idx in 0..len {
                    let bp = (b.get_unchecked(idx).0.as_ptr() as *const u64).add(off + 2);
                    let br0 = vld1q_u64(bp);
                    let br2 = vld1q_u64(bp.add(4));
                    let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let al = &a.get_unchecked(idx).limbs[g];
                    umlal_kara6_prepped(&mut a3, &al[3], b2_0, b2_1, b2_2);
                    umlal_kara6_prepped(&mut a4, &al[4], b3_0, b3_1, b3_2);
                    umlal_kara6_prepped(
                        &mut a5,
                        &al[5],
                        vadd_u32(b2_0, b3_0),
                        vadd_u32(b2_1, b3_1),
                        vadd_u32(b2_2, b3_2),
                    );
                }
                c[3] = reduce_kara6_u22(
                    a3[0], a3[1], a3[2], a3[3], a3[4], a3[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[4] = reduce_kara6_u22(
                    a4[0], a4[1], a4[2], a4[3], a4[4], a4[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[5] = reduce_kara6_u22(
                    a5[0], a5[1], a5[2], a5[3], a5[4], a5[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }
            {
                let mut a6 = [vdupq_n_u64(0); 6];
                let mut a7 = [vdupq_n_u64(0); 6];
                let mut a8 = [vdupq_n_u64(0); 6];
                for idx in 0..len {
                    let bp = (b.get_unchecked(idx).0.as_ptr() as *const u64).add(off);
                    let br0 = vld1q_u64(bp);
                    let br1 = vld1q_u64(bp.add(2));
                    let br2 = vld1q_u64(bp.add(4));
                    let br3 = vld1q_u64(bp.add(6));
                    let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br1, br3), m22);
                    let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br1, br3), m22);
                    let b02_0 = vadd_u32(b0_0, b2_0);
                    let b02_1 = vadd_u32(b0_1, b2_1);
                    let b02_2 = vadd_u32(b0_2, b2_2);
                    let b13_0 = vadd_u32(b1_0, b3_0);
                    let b13_1 = vadd_u32(b1_1, b3_1);
                    let b13_2 = vadd_u32(b1_2, b3_2);
                    let al = &a.get_unchecked(idx).limbs[g];
                    umlal_kara6_prepped(&mut a6, &al[6], b02_0, b02_1, b02_2);
                    umlal_kara6_prepped(&mut a7, &al[7], b13_0, b13_1, b13_2);
                    umlal_kara6_prepped(
                        &mut a8,
                        &al[8],
                        vadd_u32(b02_0, b13_0),
                        vadd_u32(b02_1, b13_1),
                        vadd_u32(b02_2, b13_2),
                    );
                }
                c[6] = reduce_kara6_u22(
                    a6[0], a6[1], a6[2], a6[3], a6[4], a6[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[7] = reduce_kara6_u22(
                    a7[0], a7[1], a7[2], a7[3], a7[4], a7[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[8] = reduce_kara6_u22(
                    a8[0], a8[1], a8[2], a8[3], a8[4], a8[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }

            finish_2slots_from_channels(&c, g, out_ptr, v_bit32, v_eps, v_p);
        }
        RqNtt(out)
    }

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn prefix_sums_prepped_neon_u22(
        beta_ntt: &[RqNtt],
        beta_prepped: &[PreppedNttU22],
        b_col: &[RqNtt],
        needs: &[(usize, usize)],
        col_j: usize,
        out: &mut [RqNtt],
    ) {
        let kmax = b_col.len();
        if let &[(k, len)] = needs {
            if k <= kmax && len > col_j {
                out[0] = super::mac_hybrid_slice_ntt(
                    &beta_ntt[..k],
                    Some(&beta_prepped[..k]),
                    &b_col[..k],
                );
            }
            return;
        }
        let m22 = vdup_n_u32(MASK22_U64 as u32);
        let v_m22 = vdupq_n_u64(MASK22_U64);
        let v_m20 = vdupq_n_u64(MASK20_U64);
        let v_m40 = vdupq_n_u64(MASK40_U64);
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);
        let n_needs = needs.len();
        assert!(n_needs <= 16, "prefix_sums_prepped_neon_u22 supports up to 16 prefix ranks");

        let mut ch_by_need: [core::mem::MaybeUninit<[uint64x2_t; 9]>; 16] =
            [core::mem::MaybeUninit::uninit(); 16];

        for g in 0..8 {
            let off = g * 8;

            {
                let mut a0 = [vdupq_n_u64(0); 6];
                let mut a1 = [vdupq_n_u64(0); 6];
                let mut a2 = [vdupq_n_u64(0); 6];
                let mut done = 0usize;
                for (i, &(k, len)) in needs.iter().enumerate() {
                    if k > kmax {
                        break;
                    }
                    while done < k {
                        let bp = (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(off);
                        let br0 = vld1q_u64(bp);
                        let br2 = vld1q_u64(bp.add(4));
                        let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                        let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                        let al = &beta_prepped.get_unchecked(done).limbs[g];
                        umlal_kara6_prepped(&mut a0, &al[0], b0_0, b0_1, b0_2);
                        umlal_kara6_prepped(&mut a1, &al[1], b1_0, b1_1, b1_2);
                        umlal_kara6_prepped(
                            &mut a2,
                            &al[2],
                            vadd_u32(b0_0, b1_0),
                            vadd_u32(b0_1, b1_1),
                            vadd_u32(b0_2, b1_2),
                        );
                        done += 1;
                    }
                    if len > col_j {
                        let slot = ch_by_need[i].as_mut_ptr() as *mut uint64x2_t;
                        slot.write(reduce_kara6_u22(
                            a0[0], a0[1], a0[2], a0[3], a0[4], a0[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(1).write(reduce_kara6_u22(
                            a1[0], a1[1], a1[2], a1[3], a1[4], a1[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(2).write(reduce_kara6_u22(
                            a2[0], a2[1], a2[2], a2[3], a2[4], a2[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                    }
                }
            }
            {
                let mut a3 = [vdupq_n_u64(0); 6];
                let mut a4 = [vdupq_n_u64(0); 6];
                let mut a5 = [vdupq_n_u64(0); 6];
                let mut done = 0usize;
                for (i, &(k, len)) in needs.iter().enumerate() {
                    if k > kmax {
                        break;
                    }
                    while done < k {
                        let bp = (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(off + 2);
                        let br0 = vld1q_u64(bp);
                        let br2 = vld1q_u64(bp.add(4));
                        let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br0, br2), m22);
                        let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br0, br2), m22);
                        let al = &beta_prepped.get_unchecked(done).limbs[g];
                        umlal_kara6_prepped(&mut a3, &al[3], b2_0, b2_1, b2_2);
                        umlal_kara6_prepped(&mut a4, &al[4], b3_0, b3_1, b3_2);
                        umlal_kara6_prepped(
                            &mut a5,
                            &al[5],
                            vadd_u32(b2_0, b3_0),
                            vadd_u32(b2_1, b3_1),
                            vadd_u32(b2_2, b3_2),
                        );
                        done += 1;
                    }
                    if len > col_j {
                        let slot = ch_by_need[i].as_mut_ptr() as *mut uint64x2_t;
                        slot.add(3).write(reduce_kara6_u22(
                            a3[0], a3[1], a3[2], a3[3], a3[4], a3[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(4).write(reduce_kara6_u22(
                            a4[0], a4[1], a4[2], a4[3], a4[4], a4[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(5).write(reduce_kara6_u22(
                            a5[0], a5[1], a5[2], a5[3], a5[4], a5[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                    }
                }
            }
            {
                let mut a6 = [vdupq_n_u64(0); 6];
                let mut a7 = [vdupq_n_u64(0); 6];
                let mut a8 = [vdupq_n_u64(0); 6];
                let mut done = 0usize;
                for (i, &(k, len)) in needs.iter().enumerate() {
                    if k > kmax {
                        break;
                    }
                    while done < k {
                        let bp = (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(off);
                        let br0 = vld1q_u64(bp);
                        let br1 = vld1q_u64(bp.add(2));
                        let br2 = vld1q_u64(bp.add(4));
                        let br3 = vld1q_u64(bp.add(6));
                        let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                        let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                        let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br1, br3), m22);
                        let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br1, br3), m22);
                        let b02_0 = vadd_u32(b0_0, b2_0);
                        let b02_1 = vadd_u32(b0_1, b2_1);
                        let b02_2 = vadd_u32(b0_2, b2_2);
                        let b13_0 = vadd_u32(b1_0, b3_0);
                        let b13_1 = vadd_u32(b1_1, b3_1);
                        let b13_2 = vadd_u32(b1_2, b3_2);
                        let al = &beta_prepped.get_unchecked(done).limbs[g];
                        umlal_kara6_prepped(&mut a6, &al[6], b02_0, b02_1, b02_2);
                        umlal_kara6_prepped(&mut a7, &al[7], b13_0, b13_1, b13_2);
                        umlal_kara6_prepped(
                            &mut a8,
                            &al[8],
                            vadd_u32(b02_0, b13_0),
                            vadd_u32(b02_1, b13_1),
                            vadd_u32(b02_2, b13_2),
                        );
                        done += 1;
                    }
                    if len > col_j {
                        let slot = ch_by_need[i].as_mut_ptr() as *mut uint64x2_t;
                        slot.add(6).write(reduce_kara6_u22(
                            a6[0], a6[1], a6[2], a6[3], a6[4], a6[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(7).write(reduce_kara6_u22(
                            a7[0], a7[1], a7[2], a7[3], a7[4], a7[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(8).write(reduce_kara6_u22(
                            a8[0], a8[1], a8[2], a8[3], a8[4], a8[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        finish_2slots_from_channels(
                            ch_by_need[i].assume_init_ref(),
                            g,
                            out[i].0.as_mut_ptr() as *mut u64,
                            v_bit32,
                            v_eps,
                            v_p,
                        );
                    }
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn prefix_sums_neon_u22(
        beta_ntt: &[RqNtt],
        b_col: &[RqNtt],
        needs: &[(usize, usize)],
        col_j: usize,
        out: &mut [RqNtt],
    ) {
        let kmax = b_col.len();
        if let &[(k, len)] = needs {
            if k <= kmax && len > col_j {
                out[0] = mac_slices_neon_u22(&beta_ntt[..k], &b_col[..k]);
            }
            return;
        }
        if needs.len() > 16 {
            for (i, &(k, len)) in needs.iter().enumerate() {
                if k > kmax {
                    break;
                }
                if len > col_j {
                    out[i] = mac_slices_neon_u22(&beta_ntt[..k], &b_col[..k]);
                }
            }
            return;
        }
        let m22 = vdup_n_u32(MASK22_U64 as u32);
        let v_m22 = vdupq_n_u64(MASK22_U64);
        let v_m20 = vdupq_n_u64(MASK20_U64);
        let v_m40 = vdupq_n_u64(MASK40_U64);
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);

        let mut ch_by_need: [core::mem::MaybeUninit<[uint64x2_t; 9]>; 16] =
            [core::mem::MaybeUninit::uninit(); 16];

        for g in 0..8 {
            let off = g * 8;
            {
                let mut a0 = [vdupq_n_u64(0); 6];
                let mut a1 = [vdupq_n_u64(0); 6];
                let mut a2 = [vdupq_n_u64(0); 6];
                let mut done = 0usize;
                for (i, &(k, len)) in needs.iter().enumerate() {
                    if k > kmax {
                        break;
                    }
                    while done < k {
                        step_pair_triplet0(
                            &mut a0,
                            &mut a1,
                            &mut a2,
                            (beta_ntt.get_unchecked(done).0.as_ptr() as *const u64).add(off),
                            (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(off),
                            m22,
                        );
                        done += 1;
                    }
                    if len > col_j {
                        let slot = ch_by_need[i].as_mut_ptr() as *mut uint64x2_t;
                        slot.write(reduce_kara6_u22(
                            a0[0], a0[1], a0[2], a0[3], a0[4], a0[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(1).write(reduce_kara6_u22(
                            a1[0], a1[1], a1[2], a1[3], a1[4], a1[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(2).write(reduce_kara6_u22(
                            a2[0], a2[1], a2[2], a2[3], a2[4], a2[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                    }
                }
            }
            {
                let mut a3 = [vdupq_n_u64(0); 6];
                let mut a4 = [vdupq_n_u64(0); 6];
                let mut a5 = [vdupq_n_u64(0); 6];
                let mut done = 0usize;
                for (i, &(k, len)) in needs.iter().enumerate() {
                    if k > kmax {
                        break;
                    }
                    while done < k {
                        step_pair_triplet0(
                            &mut a3,
                            &mut a4,
                            &mut a5,
                            (beta_ntt.get_unchecked(done).0.as_ptr() as *const u64).add(off + 2),
                            (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(off + 2),
                            m22,
                        );
                        done += 1;
                    }
                    if len > col_j {
                        let slot = ch_by_need[i].as_mut_ptr() as *mut uint64x2_t;
                        slot.add(3).write(reduce_kara6_u22(
                            a3[0], a3[1], a3[2], a3[3], a3[4], a3[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(4).write(reduce_kara6_u22(
                            a4[0], a4[1], a4[2], a4[3], a4[4], a4[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(5).write(reduce_kara6_u22(
                            a5[0], a5[1], a5[2], a5[3], a5[4], a5[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                    }
                }
            }
            {
                let mut a6 = [vdupq_n_u64(0); 6];
                let mut a7 = [vdupq_n_u64(0); 6];
                let mut a8 = [vdupq_n_u64(0); 6];
                let mut done = 0usize;
                for (i, &(k, len)) in needs.iter().enumerate() {
                    if k > kmax {
                        break;
                    }
                    while done < k {
                        step_pair_triplet2(
                            &mut a6,
                            &mut a7,
                            &mut a8,
                            (beta_ntt.get_unchecked(done).0.as_ptr() as *const u64).add(off),
                            (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(off),
                            m22,
                        );
                        done += 1;
                    }
                    if len > col_j {
                        let slot = ch_by_need[i].as_mut_ptr() as *mut uint64x2_t;
                        slot.add(6).write(reduce_kara6_u22(
                            a6[0], a6[1], a6[2], a6[3], a6[4], a6[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(7).write(reduce_kara6_u22(
                            a7[0], a7[1], a7[2], a7[3], a7[4], a7[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        slot.add(8).write(reduce_kara6_u22(
                            a8[0], a8[1], a8[2], a8[3], a8[4], a8[5], v_m22, v_m20, v_m40, v_bit32,
                            v_eps, v_p,
                        ));
                        finish_2slots_from_channels(
                            ch_by_need[i].assume_init_ref(),
                            g,
                            out[i].0.as_mut_ptr() as *mut u64,
                            v_bit32,
                            v_eps,
                            v_p,
                        );
                    }
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn prep_w_kara6(w: [u64; 4]) -> [[uint32x4_t; 6]; 4] {
        core::array::from_fn(|c| {
            let w0 = (w[c] & MASK22_U64) as u32;
            let w1 = ((w[c] >> 22) & MASK22_U64) as u32;
            let w2 = (w[c] >> 44) as u32;
            [
                vdupq_n_u32(w0),
                vdupq_n_u32(w1),
                vdupq_n_u32(w2),
                vdupq_n_u32(w0 + w1),
                vdupq_n_u32(w0 + w2),
                vdupq_n_u32(w1 + w2),
            ]
        })
    }

    #[inline(always)]
    unsafe fn mac4_group_prepped(
        grp_idx: usize,
        wv: &[[uint32x4_t; 6]; 4],
        g: &GSplitNeonU22,
        v_m22: uint64x2_t,
        v_m20: uint64x2_t,
        v_m40: uint64x2_t,
        v_bit32: uint64x2_t,
        v_eps: uint64x2_t,
        v_p: uint64x2_t,
    ) -> (uint64x2_t, uint64x2_t) {
        let mut lo_acc = [vdupq_n_u64(0); 6];
        let mut hi_acc = [vdupq_n_u64(0); 6];
        for c in 0..4 {
            let gl = &g.limbs[c][grp_idx];
            let g0 = vld1q_u32(gl[0].as_ptr());
            let g1 = vld1q_u32(gl[1].as_ptr());
            let g2 = vld1q_u32(gl[2].as_ptr());
            let g01 = vld1q_u32(gl[3].as_ptr());
            let g02 = vld1q_u32(gl[4].as_ptr());
            let g12 = vld1q_u32(gl[5].as_ptr());
            let wc = &wv[c];

            lo_acc[0] = vmlal_u32(lo_acc[0], vget_low_u32(g0), vget_low_u32(wc[0]));
            hi_acc[0] = vmlal_high_u32(hi_acc[0], g0, wc[0]);
            lo_acc[1] = vmlal_u32(lo_acc[1], vget_low_u32(g1), vget_low_u32(wc[1]));
            hi_acc[1] = vmlal_high_u32(hi_acc[1], g1, wc[1]);
            lo_acc[2] = vmlal_u32(lo_acc[2], vget_low_u32(g2), vget_low_u32(wc[2]));
            hi_acc[2] = vmlal_high_u32(hi_acc[2], g2, wc[2]);
            lo_acc[3] = vmlal_u32(lo_acc[3], vget_low_u32(g01), vget_low_u32(wc[3]));
            hi_acc[3] = vmlal_high_u32(hi_acc[3], g01, wc[3]);
            lo_acc[4] = vmlal_u32(lo_acc[4], vget_low_u32(g12), vget_low_u32(wc[5]));
            hi_acc[4] = vmlal_high_u32(hi_acc[4], g12, wc[5]);
            lo_acc[5] = vmlal_u32(lo_acc[5], vget_low_u32(g02), vget_low_u32(wc[4]));
            hi_acc[5] = vmlal_high_u32(hi_acc[5], g02, wc[4]);
        }
        let r_lo = reduce_kara6_u22(
            lo_acc[0], lo_acc[1], lo_acc[2], lo_acc[3], lo_acc[4], lo_acc[5], v_m22, v_m20, v_m40,
            v_bit32, v_eps, v_p,
        );
        let r_hi = reduce_kara6_u22(
            hi_acc[0], hi_acc[1], hi_acc[2], hi_acc[3], hi_acc[4], hi_acc[5], v_m22, v_m20, v_m40,
            v_bit32, v_eps, v_p,
        );
        (r_lo, r_hi)
    }

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mac4_prepped_neon_u22(
        dst: &mut [F; D],
        w: [u64; 4],
        g: &GSplitNeonU22,
    ) {
        let v_m22 = vdupq_n_u64(MASK22_U64);
        let v_m20 = vdupq_n_u64(MASK20_U64);
        let v_m40 = vdupq_n_u64(MASK40_U64);
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);
        let wv = prep_w_kara6(w);
        let dp = dst.as_mut_ptr() as *mut u64;

        for grp in 0..16 {
            let off = grp * 4;
            let (r_lo, r_hi) = mac4_group_prepped(
                grp, &wv, g, v_m22, v_m20, v_m40, v_bit32, v_eps, v_p,
            );
            let d0 = vld1q_u64(dp.add(off));
            let d1 = vld1q_u64(dp.add(off + 2));
            vst1q_u64(dp.add(off), canon(add_lazy(r_lo, d0, v_eps), v_p));
            vst1q_u64(dp.add(off + 2), canon(add_lazy(r_hi, d1, v_eps), v_p));
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mac4_split_prepped_neon_u22(
        dst0: &mut [F; D],
        dst1: &mut [F; D],
        w: [u64; 4],
        g0: &GSplitNeonU22,
        g1: &GSplitNeonU22,
    ) {
        let v_m22 = vdupq_n_u64(MASK22_U64);
        let v_m20 = vdupq_n_u64(MASK20_U64);
        let v_m40 = vdupq_n_u64(MASK40_U64);
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);
        let wv = prep_w_kara6(w);
        let dp0 = dst0.as_mut_ptr() as *mut u64;
        let dp1 = dst1.as_mut_ptr() as *mut u64;

        for grp in 0..16 {
            let off = grp * 4;
            let (r0_lo, r0_hi) = mac4_group_prepped(
                grp, &wv, g0, v_m22, v_m20, v_m40, v_bit32, v_eps, v_p,
            );
            let (r1_lo, r1_hi) = mac4_group_prepped(
                grp, &wv, g1, v_m22, v_m20, v_m40, v_bit32, v_eps, v_p,
            );
            let d00 = vld1q_u64(dp0.add(off));
            let d01 = vld1q_u64(dp0.add(off + 2));
            let d10 = vld1q_u64(dp1.add(off));
            let d11 = vld1q_u64(dp1.add(off + 2));
            vst1q_u64(dp0.add(off), canon(add_lazy(r0_lo, d00, v_eps), v_p));
            vst1q_u64(dp0.add(off + 2), canon(add_lazy(r0_hi, d01, v_eps), v_p));
            vst1q_u64(dp1.add(off), canon(add_lazy(r1_lo, d10, v_eps), v_p));
            vst1q_u64(dp1.add(off + 2), canon(add_lazy(r1_hi, d11, v_eps), v_p));
        }
    }

    /// Unsplit `mac4_rq` fallback using 22-bit Karatsuba `umlal` (for `fused_three_lifts` where
    /// `g_raw` is not stored inside a [`GSplitNeonU22`]).
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mac4_rq_raw_neon_u22(
        dst: &mut [F; D],
        w: [u64; 4],
        g_raw: &[[u64; D]; 4],
    ) {
        let m22 = vdup_n_u32(MASK22_U64 as u32);
        let v_m22 = vdupq_n_u64(MASK22_U64);
        let v_m20 = vdupq_n_u64(MASK20_U64);
        let v_m40 = vdupq_n_u64(MASK40_U64);
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);
        let _ = MASK32;

        let w_limbs: [[uint32x2_t; 6]; 4] = core::array::from_fn(|c| {
            let w0 = (w[c] & MASK22_U64) as u32;
            let w1 = ((w[c] >> 22) & MASK22_U64) as u32;
            let w2 = (w[c] >> 44) as u32;
            [
                vdup_n_u32(w0),
                vdup_n_u32(w1),
                vdup_n_u32(w2),
                vdup_n_u32(w0 + w1),
                vdup_n_u32(w0 + w2),
                vdup_n_u32(w1 + w2),
            ]
        });
        let gps: [*const u64; 4] = core::array::from_fn(|c| g_raw[c].as_ptr());
        let dp = dst.as_mut_ptr() as *mut u64;

        for off in (0..D).step_by(2) {
            let mut acc = [vdupq_n_u64(0); 6];
            for c in 0..4 {
                let x = vld1q_u64(gps[c].add(off));
                let (x0, x1, x2) = split_u22(x, m22);
                let x01 = vadd_u32(x0, x1);
                let x02 = vadd_u32(x0, x2);
                let x12 = vadd_u32(x1, x2);
                let wc = &w_limbs[c];
                acc[0] = vmlal_u32(acc[0], x0, wc[0]);
                acc[1] = vmlal_u32(acc[1], x1, wc[1]);
                acc[2] = vmlal_u32(acc[2], x2, wc[2]);
                acc[3] = vmlal_u32(acc[3], x01, wc[3]);
                acc[4] = vmlal_u32(acc[4], x12, wc[5]);
                acc[5] = vmlal_u32(acc[5], x02, wc[4]);
            }
            let r = reduce_kara6_u22(
                acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], v_m22, v_m20, v_m40, v_bit32,
                v_eps, v_p,
            );
            let dv = vld1q_u64(dp.add(off));
            vst1q_u64(dp.add(off), canon(add_lazy(r, dv, v_eps), v_p));
        }
    }

    /// Compute `g0 * a[0] + g1 * a[1] + g2 * a[2]` in `RqNtt` using 22-bit 3-limb Karatsuba
    /// `vmlal_u32` (`18` `umlal`s per 2 coefficients).
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn comb3_rq_ntt_neon_u22(
        g: [u64; 3],
        a: &[RqNtt; 3],
    ) -> RqNtt {
        let m22 = vdup_n_u32(MASK22_U64 as u32);
        let v_m22 = vdupq_n_u64(MASK22_U64);
        let v_m20 = vdupq_n_u64(MASK20_U64);
        let v_m40 = vdupq_n_u64(MASK40_U64);
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);

        let w_limbs: [[uint32x2_t; 6]; 3] = core::array::from_fn(|c| {
            let w0 = (g[c] & MASK22_U64) as u32;
            let w1 = ((g[c] >> 22) & MASK22_U64) as u32;
            let w2 = (g[c] >> 44) as u32;
            [
                vdup_n_u32(w0),
                vdup_n_u32(w1),
                vdup_n_u32(w2),
                vdup_n_u32(w0 + w1),
                vdup_n_u32(w0 + w2),
                vdup_n_u32(w1 + w2),
            ]
        });
        let aps: [*const u64; 3] = core::array::from_fn(|c| a[c].0.as_ptr() as *const u64);
        let mut out = [F::ZERO; D];
        let op = out.as_mut_ptr() as *mut u64;

        for off in (0..D).step_by(2) {
            let mut acc = [vdupq_n_u64(0); 6];
            for c in 0..3 {
                let x = vld1q_u64(aps[c].add(off));
                let (x0, x1, x2) = split_u22(x, m22);
                let x01 = vadd_u32(x0, x1);
                let x02 = vadd_u32(x0, x2);
                let x12 = vadd_u32(x1, x2);
                let wc = &w_limbs[c];
                acc[0] = vmlal_u32(acc[0], x0, wc[0]);
                acc[1] = vmlal_u32(acc[1], x1, wc[1]);
                acc[2] = vmlal_u32(acc[2], x2, wc[2]);
                acc[3] = vmlal_u32(acc[3], x01, wc[3]);
                acc[4] = vmlal_u32(acc[4], x12, wc[5]);
                acc[5] = vmlal_u32(acc[5], x02, wc[4]);
            }
            let r = reduce_kara6_u22(
                acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], v_m22, v_m20, v_m40, v_bit32,
                v_eps, v_p,
            );
            vst1q_u64(op.add(off), r);
        }
        RqNtt(out)
    }

    #[target_feature(enable = "neon")]
    unsafe fn mac_prepped_refs_owned_bounded(
        refs: &[(&PreppedNttU22, &RqNtt)],
        owned: &[(&PreppedNttU22, RqNtt)],
    ) -> RqNtt {
        let m22 = vdup_n_u32(MASK22_U64 as u32);
        let v_m22 = vdupq_n_u64(MASK22_U64);
        let v_m20 = vdupq_n_u64(MASK20_U64);
        let v_m40 = vdupq_n_u64(MASK40_U64);
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..8 {
            let off = g * 8;
            let mut c = [vdupq_n_u64(0); 9];

            {
                let mut a0 = [vdupq_n_u64(0); 6];
                let mut a1 = [vdupq_n_u64(0); 6];
                let mut a2 = [vdupq_n_u64(0); 6];
                for &(ap, b) in refs {
                    let bp = (b.0.as_ptr() as *const u64).add(off);
                    let br0 = vld1q_u64(bp);
                    let br2 = vld1q_u64(bp.add(4));
                    let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a0, &al[0], b0_0, b0_1, b0_2);
                    umlal_kara6_prepped(&mut a1, &al[1], b1_0, b1_1, b1_2);
                    umlal_kara6_prepped(
                        &mut a2,
                        &al[2],
                        vadd_u32(b0_0, b1_0),
                        vadd_u32(b0_1, b1_1),
                        vadd_u32(b0_2, b1_2),
                    );
                }
                for (ap, b) in owned {
                    let bp = (b.0.as_ptr() as *const u64).add(off);
                    let br0 = vld1q_u64(bp);
                    let br2 = vld1q_u64(bp.add(4));
                    let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a0, &al[0], b0_0, b0_1, b0_2);
                    umlal_kara6_prepped(&mut a1, &al[1], b1_0, b1_1, b1_2);
                    umlal_kara6_prepped(
                        &mut a2,
                        &al[2],
                        vadd_u32(b0_0, b1_0),
                        vadd_u32(b0_1, b1_1),
                        vadd_u32(b0_2, b1_2),
                    );
                }
                c[0] = reduce_kara6_u22(
                    a0[0], a0[1], a0[2], a0[3], a0[4], a0[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[1] = reduce_kara6_u22(
                    a1[0], a1[1], a1[2], a1[3], a1[4], a1[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[2] = reduce_kara6_u22(
                    a2[0], a2[1], a2[2], a2[3], a2[4], a2[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }
            {
                let mut a3 = [vdupq_n_u64(0); 6];
                let mut a4 = [vdupq_n_u64(0); 6];
                let mut a5 = [vdupq_n_u64(0); 6];
                for &(ap, b) in refs {
                    let bp = (b.0.as_ptr() as *const u64).add(off + 2);
                    let br0 = vld1q_u64(bp);
                    let br2 = vld1q_u64(bp.add(4));
                    let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a3, &al[3], b2_0, b2_1, b2_2);
                    umlal_kara6_prepped(&mut a4, &al[4], b3_0, b3_1, b3_2);
                    umlal_kara6_prepped(
                        &mut a5,
                        &al[5],
                        vadd_u32(b2_0, b3_0),
                        vadd_u32(b2_1, b3_1),
                        vadd_u32(b2_2, b3_2),
                    );
                }
                for (ap, b) in owned {
                    let bp = (b.0.as_ptr() as *const u64).add(off + 2);
                    let br0 = vld1q_u64(bp);
                    let br2 = vld1q_u64(bp.add(4));
                    let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a3, &al[3], b2_0, b2_1, b2_2);
                    umlal_kara6_prepped(&mut a4, &al[4], b3_0, b3_1, b3_2);
                    umlal_kara6_prepped(
                        &mut a5,
                        &al[5],
                        vadd_u32(b2_0, b3_0),
                        vadd_u32(b2_1, b3_1),
                        vadd_u32(b2_2, b3_2),
                    );
                }
                c[3] = reduce_kara6_u22(
                    a3[0], a3[1], a3[2], a3[3], a3[4], a3[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[4] = reduce_kara6_u22(
                    a4[0], a4[1], a4[2], a4[3], a4[4], a4[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[5] = reduce_kara6_u22(
                    a5[0], a5[1], a5[2], a5[3], a5[4], a5[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }
            {
                let mut a6 = [vdupq_n_u64(0); 6];
                let mut a7 = [vdupq_n_u64(0); 6];
                let mut a8 = [vdupq_n_u64(0); 6];
                for &(ap, b) in refs {
                    let bp = (b.0.as_ptr() as *const u64).add(off);
                    let br0 = vld1q_u64(bp);
                    let br1 = vld1q_u64(bp.add(2));
                    let br2 = vld1q_u64(bp.add(4));
                    let br3 = vld1q_u64(bp.add(6));
                    let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br1, br3), m22);
                    let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br1, br3), m22);
                    let b02_0 = vadd_u32(b0_0, b2_0);
                    let b02_1 = vadd_u32(b0_1, b2_1);
                    let b02_2 = vadd_u32(b0_2, b2_2);
                    let b13_0 = vadd_u32(b1_0, b3_0);
                    let b13_1 = vadd_u32(b1_1, b3_1);
                    let b13_2 = vadd_u32(b1_2, b3_2);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a6, &al[6], b02_0, b02_1, b02_2);
                    umlal_kara6_prepped(&mut a7, &al[7], b13_0, b13_1, b13_2);
                    umlal_kara6_prepped(
                        &mut a8,
                        &al[8],
                        vadd_u32(b02_0, b13_0),
                        vadd_u32(b02_1, b13_1),
                        vadd_u32(b02_2, b13_2),
                    );
                }
                for (ap, b) in owned {
                    let bp = (b.0.as_ptr() as *const u64).add(off);
                    let br0 = vld1q_u64(bp);
                    let br1 = vld1q_u64(bp.add(2));
                    let br2 = vld1q_u64(bp.add(4));
                    let br3 = vld1q_u64(bp.add(6));
                    let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br1, br3), m22);
                    let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br1, br3), m22);
                    let b02_0 = vadd_u32(b0_0, b2_0);
                    let b02_1 = vadd_u32(b0_1, b2_1);
                    let b02_2 = vadd_u32(b0_2, b2_2);
                    let b13_0 = vadd_u32(b1_0, b3_0);
                    let b13_1 = vadd_u32(b1_1, b3_1);
                    let b13_2 = vadd_u32(b1_2, b3_2);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a6, &al[6], b02_0, b02_1, b02_2);
                    umlal_kara6_prepped(&mut a7, &al[7], b13_0, b13_1, b13_2);
                    umlal_kara6_prepped(
                        &mut a8,
                        &al[8],
                        vadd_u32(b02_0, b13_0),
                        vadd_u32(b02_1, b13_1),
                        vadd_u32(b02_2, b13_2),
                    );
                }
                c[6] = reduce_kara6_u22(
                    a6[0], a6[1], a6[2], a6[3], a6[4], a6[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[7] = reduce_kara6_u22(
                    a7[0], a7[1], a7[2], a7[3], a7[4], a7[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[8] = reduce_kara6_u22(
                    a8[0], a8[1], a8[2], a8[3], a8[4], a8[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }

            finish_2slots_from_channels(&c, g, out_ptr, v_bit32, v_eps, v_p);
        }
        RqNtt(out)
    }

    #[inline]
    pub(crate) fn mac_prepped_refs_owned(
        refs: &[(&PreppedNttU22, &RqNtt)],
        owned: &[(&PreppedNttU22, RqNtt)],
    ) -> RqNtt {
        let total = refs.len() + owned.len();
        if total == 0 {
            return RqNtt::zero();
        }
        if total <= super::REG_CHUNK_LIMIT {
            // SAFETY: NEON is baseline on little-endian `aarch64`; `total <= REG_CHUNK_LIMIT`.
            return unsafe { mac_prepped_refs_owned_bounded(refs, owned) };
        }
        let mut acc = RqNtt::zero();
        for chunk in refs.chunks(super::REG_CHUNK_LIMIT) {
            let part = unsafe { mac_prepped_refs_owned_bounded(chunk, &[]) };
            super::add_rq_ntt_in_place(&mut acc, &part);
        }
        for chunk in owned.chunks(super::REG_CHUNK_LIMIT) {
            let part = unsafe { mac_prepped_refs_owned_bounded(&[], chunk) };
            super::add_rq_ntt_in_place(&mut acc, &part);
        }
        acc
    }

    #[target_feature(enable = "neon")]
    unsafe fn mac_prepped_triples_bounded(
        refs: &[(&RqNtt, &PreppedNttU22, &RqNtt)],
        owned: &[(&RqNtt, &PreppedNttU22, RqNtt)],
    ) -> RqNtt {
        let m22 = vdup_n_u32(MASK22_U64 as u32);
        let v_m22 = vdupq_n_u64(MASK22_U64);
        let v_m20 = vdupq_n_u64(MASK20_U64);
        let v_m40 = vdupq_n_u64(MASK40_U64);
        let v_bit32 = vdupq_n_u64(1u64 << 32);
        let v_eps = vdupq_n_u64(EPSILON);
        let v_p = vdupq_n_u64(P);

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..8 {
            let off = g * 8;
            let mut c = [vdupq_n_u64(0); 9];

            {
                let mut a0 = [vdupq_n_u64(0); 6];
                let mut a1 = [vdupq_n_u64(0); 6];
                let mut a2 = [vdupq_n_u64(0); 6];
                for &(_, ap, b) in refs {
                    let bp = (b.0.as_ptr() as *const u64).add(off);
                    let br0 = vld1q_u64(bp);
                    let br2 = vld1q_u64(bp.add(4));
                    let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a0, &al[0], b0_0, b0_1, b0_2);
                    umlal_kara6_prepped(&mut a1, &al[1], b1_0, b1_1, b1_2);
                    umlal_kara6_prepped(
                        &mut a2,
                        &al[2],
                        vadd_u32(b0_0, b1_0),
                        vadd_u32(b0_1, b1_1),
                        vadd_u32(b0_2, b1_2),
                    );
                }
                for (_, ap, b) in owned {
                    let bp = (b.0.as_ptr() as *const u64).add(off);
                    let br0 = vld1q_u64(bp);
                    let br2 = vld1q_u64(bp.add(4));
                    let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a0, &al[0], b0_0, b0_1, b0_2);
                    umlal_kara6_prepped(&mut a1, &al[1], b1_0, b1_1, b1_2);
                    umlal_kara6_prepped(
                        &mut a2,
                        &al[2],
                        vadd_u32(b0_0, b1_0),
                        vadd_u32(b0_1, b1_1),
                        vadd_u32(b0_2, b1_2),
                    );
                }
                c[0] = reduce_kara6_u22(
                    a0[0], a0[1], a0[2], a0[3], a0[4], a0[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[1] = reduce_kara6_u22(
                    a1[0], a1[1], a1[2], a1[3], a1[4], a1[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[2] = reduce_kara6_u22(
                    a2[0], a2[1], a2[2], a2[3], a2[4], a2[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }
            {
                let mut a3 = [vdupq_n_u64(0); 6];
                let mut a4 = [vdupq_n_u64(0); 6];
                let mut a5 = [vdupq_n_u64(0); 6];
                for &(_, ap, b) in refs {
                    let bp = (b.0.as_ptr() as *const u64).add(off + 2);
                    let br0 = vld1q_u64(bp);
                    let br2 = vld1q_u64(bp.add(4));
                    let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a3, &al[3], b2_0, b2_1, b2_2);
                    umlal_kara6_prepped(&mut a4, &al[4], b3_0, b3_1, b3_2);
                    umlal_kara6_prepped(
                        &mut a5,
                        &al[5],
                        vadd_u32(b2_0, b3_0),
                        vadd_u32(b2_1, b3_1),
                        vadd_u32(b2_2, b3_2),
                    );
                }
                for (_, ap, b) in owned {
                    let bp = (b.0.as_ptr() as *const u64).add(off + 2);
                    let br0 = vld1q_u64(bp);
                    let br2 = vld1q_u64(bp.add(4));
                    let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a3, &al[3], b2_0, b2_1, b2_2);
                    umlal_kara6_prepped(&mut a4, &al[4], b3_0, b3_1, b3_2);
                    umlal_kara6_prepped(
                        &mut a5,
                        &al[5],
                        vadd_u32(b2_0, b3_0),
                        vadd_u32(b2_1, b3_1),
                        vadd_u32(b2_2, b3_2),
                    );
                }
                c[3] = reduce_kara6_u22(
                    a3[0], a3[1], a3[2], a3[3], a3[4], a3[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[4] = reduce_kara6_u22(
                    a4[0], a4[1], a4[2], a4[3], a4[4], a4[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[5] = reduce_kara6_u22(
                    a5[0], a5[1], a5[2], a5[3], a5[4], a5[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }
            {
                let mut a6 = [vdupq_n_u64(0); 6];
                let mut a7 = [vdupq_n_u64(0); 6];
                let mut a8 = [vdupq_n_u64(0); 6];
                for &(_, ap, b) in refs {
                    let bp = (b.0.as_ptr() as *const u64).add(off);
                    let br0 = vld1q_u64(bp);
                    let br1 = vld1q_u64(bp.add(2));
                    let br2 = vld1q_u64(bp.add(4));
                    let br3 = vld1q_u64(bp.add(6));
                    let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br1, br3), m22);
                    let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br1, br3), m22);
                    let b02_0 = vadd_u32(b0_0, b2_0);
                    let b02_1 = vadd_u32(b0_1, b2_1);
                    let b02_2 = vadd_u32(b0_2, b2_2);
                    let b13_0 = vadd_u32(b1_0, b3_0);
                    let b13_1 = vadd_u32(b1_1, b3_1);
                    let b13_2 = vadd_u32(b1_2, b3_2);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a6, &al[6], b02_0, b02_1, b02_2);
                    umlal_kara6_prepped(&mut a7, &al[7], b13_0, b13_1, b13_2);
                    umlal_kara6_prepped(
                        &mut a8,
                        &al[8],
                        vadd_u32(b02_0, b13_0),
                        vadd_u32(b02_1, b13_1),
                        vadd_u32(b02_2, b13_2),
                    );
                }
                for (_, ap, b) in owned {
                    let bp = (b.0.as_ptr() as *const u64).add(off);
                    let br0 = vld1q_u64(bp);
                    let br1 = vld1q_u64(bp.add(2));
                    let br2 = vld1q_u64(bp.add(4));
                    let br3 = vld1q_u64(bp.add(6));
                    let (b0_0, b0_1, b0_2) = split_u22(vzip1q_u64(br0, br2), m22);
                    let (b1_0, b1_1, b1_2) = split_u22(vzip2q_u64(br0, br2), m22);
                    let (b2_0, b2_1, b2_2) = split_u22(vzip1q_u64(br1, br3), m22);
                    let (b3_0, b3_1, b3_2) = split_u22(vzip2q_u64(br1, br3), m22);
                    let b02_0 = vadd_u32(b0_0, b2_0);
                    let b02_1 = vadd_u32(b0_1, b2_1);
                    let b02_2 = vadd_u32(b0_2, b2_2);
                    let b13_0 = vadd_u32(b1_0, b3_0);
                    let b13_1 = vadd_u32(b1_1, b3_1);
                    let b13_2 = vadd_u32(b1_2, b3_2);
                    let al = &ap.limbs[g];
                    umlal_kara6_prepped(&mut a6, &al[6], b02_0, b02_1, b02_2);
                    umlal_kara6_prepped(&mut a7, &al[7], b13_0, b13_1, b13_2);
                    umlal_kara6_prepped(
                        &mut a8,
                        &al[8],
                        vadd_u32(b02_0, b13_0),
                        vadd_u32(b02_1, b13_1),
                        vadd_u32(b02_2, b13_2),
                    );
                }
                c[6] = reduce_kara6_u22(
                    a6[0], a6[1], a6[2], a6[3], a6[4], a6[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[7] = reduce_kara6_u22(
                    a7[0], a7[1], a7[2], a7[3], a7[4], a7[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
                c[8] = reduce_kara6_u22(
                    a8[0], a8[1], a8[2], a8[3], a8[4], a8[5], v_m22, v_m20, v_m40, v_bit32, v_eps,
                    v_p,
                );
            }

            finish_2slots_from_channels(&c, g, out_ptr, v_bit32, v_eps, v_p);
        }
        RqNtt(out)
    }

    #[inline]
    pub(crate) fn mac_prepped_triples(
        refs: &[(&RqNtt, &PreppedNttU22, &RqNtt)],
        owned: &[(&RqNtt, &PreppedNttU22, RqNtt)],
    ) -> RqNtt {
        let total = refs.len() + owned.len();
        if total == 0 {
            return RqNtt::zero();
        }
        if total <= super::REG_CHUNK_LIMIT {
            // SAFETY: NEON is baseline on little-endian `aarch64`; `total <= REG_CHUNK_LIMIT`.
            return unsafe { mac_prepped_triples_bounded(refs, owned) };
        }
        let mut acc = RqNtt::zero();
        for chunk in refs.chunks(super::REG_CHUNK_LIMIT) {
            let part = unsafe { mac_prepped_triples_bounded(chunk, &[]) };
            super::add_rq_ntt_in_place(&mut acc, &part);
        }
        for chunk in owned.chunks(super::REG_CHUNK_LIMIT) {
            let part = unsafe { mac_prepped_triples_bounded(&[], chunk) };
            super::add_rq_ntt_in_place(&mut acc, &part);
        }
        acc
    }
}

// ============================================================================
// WebAssembly SIMD128 2-slot register-resident Karatsuba-9 MAC + NTT/INTT/scale
// ============================================================================

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use super::{
        EPSILON, FWD_L0, FWD_L1, FWD_L2, FWD_L3, INV_16, INV_L0_SCALED, INV_L1, INV_L2, INV_L3,
        MASK32, SLOT_PSIS_U64,
    };
    use crate::field::{F, P};
    use crate::mac16::RqNtt;
    use crate::ring::{Rq, D};
    use core::arch::wasm32::*;

    #[inline(always)]
    fn add_lazy(u: v128, t: v128, eps: v128, sign: v128) -> v128 {
        let s = i64x2_add(u, t);
        let c = i64x2_gt(v128_xor(u, sign), v128_xor(s, sign));
        i64x2_add(s, v128_and(c, eps))
    }

    #[inline(always)]
    fn add_sub_lazy(u: v128, t: v128, eps: v128, sign: v128) -> (v128, v128) {
        let u_s = v128_xor(u, sign);
        let s = i64x2_add(u, t);
        let c = i64x2_gt(u_s, v128_xor(s, sign));
        let sum = i64x2_add(s, v128_and(c, eps));

        let d = i64x2_sub(u, t);
        let b = i64x2_gt(v128_xor(t, sign), u_s);
        let diff = i64x2_sub(d, v128_and(b, eps));
        (sum, diff)
    }

    #[inline(always)]
    fn canon(x: v128, p: v128, sign: v128, pm1_sign: v128) -> v128 {
        let ge = i64x2_gt(v128_xor(x, sign), pm1_sign);
        i64x2_sub(x, v128_and(ge, p))
    }

    #[inline(always)]
    fn sub_mod_p(x: v128, y: v128, p: v128, sign: v128) -> v128 {
        let d = i64x2_sub(x, y);
        let lt = i64x2_gt(v128_xor(y, sign), v128_xor(x, sign));
        i64x2_add(d, v128_and(lt, p))
    }

    #[inline(always)]
    fn add_mod_p(x: v128, y: v128, p: v128, sign: v128) -> v128 {
        sub_mod_p(x, i64x2_sub(p, y), p, sign)
    }

    #[inline(always)]
    unsafe fn load_2slots(ptr: *const u64) -> (v128, v128, v128, v128) {
        let r0 = v128_load(ptr as *const v128);
        let r1 = v128_load(ptr.add(2) as *const v128);
        let r2 = v128_load(ptr.add(4) as *const v128);
        let r3 = v128_load(ptr.add(6) as *const v128);
        (
            i64x2_shuffle::<0, 2>(r0, r2),
            i64x2_shuffle::<1, 3>(r0, r2),
            i64x2_shuffle::<0, 2>(r1, r3),
            i64x2_shuffle::<1, 3>(r1, r3),
        )
    }

    #[inline(always)]
    unsafe fn store_2slots(dst: *mut u64, o0: v128, o1: v128, o2: v128, o3: v128) {
        v128_store(dst as *mut v128, i64x2_shuffle::<0, 2>(o0, o1));
        v128_store(dst.add(2) as *mut v128, i64x2_shuffle::<0, 2>(o2, o3));
        v128_store(dst.add(4) as *mut v128, i64x2_shuffle::<1, 3>(o0, o1));
        v128_store(dst.add(6) as *mut v128, i64x2_shuffle::<1, 3>(o2, o3));
    }

    #[inline(always)]
    fn mac_prod(x: v128, y: v128, mask: v128, lo: &mut v128, mid: &mut v128) {
        let xs = i32x4_shuffle::<0, 2, 1, 3>(x, x);
        let ys = i32x4_shuffle::<0, 2, 1, 3>(y, y);
        let yw = i32x4_shuffle::<2, 3, 0, 1>(ys, ys);
        let p0 = u64x2_extmul_low_u32x4(xs, ys);
        let p3 = u64x2_extmul_high_u32x4(xs, ys);
        let p1 = u64x2_extmul_low_u32x4(xs, yw);
        let p2 = u64x2_extmul_high_u32x4(xs, yw);

        let p0_lo = v128_and(p0, mask);
        let p0_hi = u64x2_shr(p0, 32);
        let p1_lo = v128_and(p1, mask);
        let p1_hi = u64x2_shr(p1, 32);
        let p2_lo = v128_and(p2, mask);
        let p2_hi = u64x2_shr(p2, 32);
        let p3_lo = v128_and(p3, mask);
        let p3_hi = u64x2_shr(p3, 32);

        let s64 = i64x2_add(i64x2_add(p1_hi, p2_hi), p3_lo);
        let s64_96 = i64x2_add(s64, p3_hi);
        let d_lo = i64x2_add(p0_lo, i64x2_sub(i64x2_shl(s64_96, 5), s64_96));
        let s32 = i64x2_add(i64x2_add(p0_hi, p1_lo), p2_lo);
        let d_mid = i64x2_add(i64x2_add(s32, s64), i64x2_shl(p3_hi, 5));

        *lo = i64x2_add(*lo, d_lo);
        *mid = i64x2_add(*mid, d_mid);
    }

    #[inline(always)]
    unsafe fn step_group(
        lo: &mut [v128; 9],
        mid: &mut [v128; 9],
        a_ptr: *const u64,
        b_ptr: *const u64,
        mask: v128,
        eps: v128,
        p: v128,
        sign: v128,
        pm1_sign: v128,
    ) {
        let (a0, a1, a2, a3) = load_2slots(a_ptr);
        let (b0, b1, b2, b3) = load_2slots(b_ptr);

        mac_prod(a0, b0, mask, &mut lo[0], &mut mid[0]);
        mac_prod(a1, b1, mask, &mut lo[1], &mut mid[1]);
        let a01 = add_lazy(a0, a1, eps, sign);
        let b01 = add_lazy(b0, b1, eps, sign);
        mac_prod(a01, b01, mask, &mut lo[2], &mut mid[2]);

        mac_prod(a2, b2, mask, &mut lo[3], &mut mid[3]);
        mac_prod(a3, b3, mask, &mut lo[4], &mut mid[4]);
        let a23 = add_lazy(a2, a3, eps, sign);
        let b23 = add_lazy(b2, b3, eps, sign);
        mac_prod(a23, b23, mask, &mut lo[5], &mut mid[5]);

        let a0123 = add_lazy(a01, canon(a23, p, sign, pm1_sign), eps, sign);
        let b0123 = add_lazy(b01, canon(b23, p, sign, pm1_sign), eps, sign);
        mac_prod(a0123, b0123, mask, &mut lo[8], &mut mid[8]);

        let a02 = add_lazy(a0, a2, eps, sign);
        let b02 = add_lazy(b0, b2, eps, sign);
        mac_prod(a02, b02, mask, &mut lo[6], &mut mid[6]);

        let a13 = add_lazy(a1, a3, eps, sign);
        let b13 = add_lazy(b1, b3, eps, sign);
        mac_prod(a13, b13, mask, &mut lo[7], &mut mid[7]);
    }

    #[inline(always)]
    fn reduce_limb2(
        lo: v128,
        mid: v128,
        mask: v128,
        eps: v128,
        p: v128,
        sign: v128,
        pm1_sign: v128,
    ) -> v128 {
        let lo_l = v128_and(lo, mask);
        let m = i64x2_add(mid, u64x2_shr(lo, 32));
        let m_l = v128_and(m, mask);
        let m_h = u64x2_shr(m, 32);
        let m_h31 = i64x2_sub(i64x2_shl(m_h, 5), m_h);
        let u = i64x2_add(lo_l, m_h31);
        let u_l = v128_and(u, mask);
        let v = i64x2_add(i64x2_add(m_l, m_h), u64x2_shr(u, 32));
        let c = u64x2_shr(v, 32);
        let c_mask = i64x2_sub(u64x2_splat(0), c);
        let res0 = v128_or(u_l, i64x2_shl(v, 32));
        let res = i64x2_add(res0, v128_and(c_mask, eps));
        canon(res, p, sign, pm1_sign)
    }

    /// Canonical `(a * w) mod P` where `ws` holds `[w0_lo, w1_lo, w0_hi, w1_hi]` as `u32x4` and
    /// `ww` holds `[w0_hi, w1_hi, w0_lo, w1_lo]`.
    #[inline(always)]
    fn mul_mod_p(
        a: v128,
        ws: v128,
        ww: v128,
        mask: v128,
        eps: v128,
        p: v128,
        sign: v128,
        pm1_sign: v128,
    ) -> v128 {
        let xs = i32x4_shuffle::<0, 2, 1, 3>(a, a);
        let p0 = u64x2_extmul_low_u32x4(xs, ws);
        let p3 = u64x2_extmul_high_u32x4(xs, ws);
        let p1 = u64x2_extmul_low_u32x4(xs, ww);
        let p2 = u64x2_extmul_high_u32x4(xs, ww);

        let p0_lo = v128_and(p0, mask);
        let p0_hi = u64x2_shr(p0, 32);
        let p1_lo = v128_and(p1, mask);
        let p1_hi = u64x2_shr(p1, 32);
        let p2_lo = v128_and(p2, mask);
        let p2_hi = u64x2_shr(p2, 32);
        let p3_lo = v128_and(p3, mask);
        let p3_hi = u64x2_shr(p3, 32);

        let s32 = i64x2_add(i64x2_add(p0_hi, p1_lo), p2_lo);
        let s64 = i64x2_add(i64x2_add(p1_hi, p2_hi), p3_lo);
        let mid = i64x2_add(i64x2_add(s32, s64), i64x2_shl(p3_hi, 5));
        let mid_lo = v128_and(mid, mask);
        let mid_hi = u64x2_shr(mid, 32);

        let k31 = i64x2_add(i64x2_add(s64, p3_hi), mid_hi);
        let low2 = i64x2_add(p0_lo, i64x2_sub(i64x2_shl(k31, 5), k31));
        let hi2 = i64x2_add(i64x2_add(mid_lo, mid_hi), u64x2_shr(low2, 32));
        let c = u64x2_shr(hi2, 32);
        let c_mask = i64x2_sub(u64x2_splat(0), c);
        let res0 = v128_or(i64x2_shl(hi2, 32), v128_and(low2, mask));
        let res = i64x2_add(res0, v128_and(c_mask, eps));
        canon(res, p, sign, pm1_sign)
    }

    #[inline(always)]
    fn prep_const_scalar(w: u64) -> (v128, v128) {
        let v = u64x2_splat(w);
        let ws = i32x4_shuffle::<0, 2, 1, 3>(v, v);
        let ww = i32x4_shuffle::<2, 3, 0, 1>(ws, ws);
        (ws, ww)
    }

    #[inline(always)]
    unsafe fn finish_group(
        lo: &[v128; 9],
        mid: &[v128; 9],
        g: usize,
        dst_ptr: *mut u64,
        mask: v128,
        eps: v128,
        p: v128,
        sign: v128,
        pm1_sign: v128,
    ) {
        let c: [v128; 9] =
            std::array::from_fn(|ch| reduce_limb2(lo[ch], mid[ch], mask, eps, p, sign, pm1_sign));

        let pl1 = sub_mod_p(sub_mod_p(c[2], c[0], p, sign), c[1], p, sign);
        let ph1 = sub_mod_p(sub_mod_p(c[5], c[3], p, sign), c[4], p, sign);
        let pm1 = sub_mod_p(sub_mod_p(c[8], c[6], p, sign), c[7], p, sign);
        let d2 = sub_mod_p(
            sub_mod_p(add_mod_p(c[1], c[6], p, sign), c[0], p, sign),
            c[3],
            p,
            sign,
        );
        let d3 = sub_mod_p(sub_mod_p(pm1, pl1, p, sign), ph1, p, sign);
        let d4 = sub_mod_p(
            sub_mod_p(add_mod_p(c[3], c[7], p, sign), c[1], p, sign),
            c[4],
            p,
            sign,
        );

        let psi = v128_load(SLOT_PSIS_U64.as_ptr().add(g * 2) as *const v128);
        let ps = i32x4_shuffle::<0, 2, 1, 3>(psi, psi);
        let pw = i32x4_shuffle::<2, 3, 0, 1>(ps, ps);

        let o0 = add_mod_p(
            c[0],
            mul_mod_p(d4, ps, pw, mask, eps, p, sign, pm1_sign),
            p,
            sign,
        );
        let o1 = add_mod_p(
            pl1,
            mul_mod_p(ph1, ps, pw, mask, eps, p, sign, pm1_sign),
            p,
            sign,
        );
        let o2 = add_mod_p(
            d2,
            mul_mod_p(c[4], ps, pw, mask, eps, p, sign, pm1_sign),
            p,
            sign,
        );

        store_2slots(dst_ptr.add(g * 8), o0, o1, o2, d3);
    }

    pub(super) fn mac_refs_owned_wasm(
        refs: &[(&RqNtt, &RqNtt)],
        owned: &[(&RqNtt, RqNtt)],
    ) -> RqNtt {
        let mask = u64x2_splat(MASK32);
        let eps = u64x2_splat(EPSILON);
        let p = u64x2_splat(P);
        let sign = u64x2_splat(1u64 << 63);
        let pm1_sign = u64x2_splat((P - 1) ^ (1u64 << 63));

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..8 {
            let coeff_off = g * 8;
            let mut lo = [u64x2_splat(0); 9];
            let mut mid = [u64x2_splat(0); 9];
            // SAFETY: `RqNtt` holds 64 consecutive `u64`s (`coeff_off + 8 <= 64`).
            unsafe {
                for &(a, b) in refs {
                    step_group(
                        &mut lo,
                        &mut mid,
                        (a.0.as_ptr() as *const u64).add(coeff_off),
                        (b.0.as_ptr() as *const u64).add(coeff_off),
                        mask,
                        eps,
                        p,
                        sign,
                        pm1_sign,
                    );
                }
                for (a, b) in owned {
                    step_group(
                        &mut lo,
                        &mut mid,
                        (a.0.as_ptr() as *const u64).add(coeff_off),
                        (b.0.as_ptr() as *const u64).add(coeff_off),
                        mask,
                        eps,
                        p,
                        sign,
                        pm1_sign,
                    );
                }
                finish_group(&lo, &mid, g, out_ptr, mask, eps, p, sign, pm1_sign);
            }
        }
        RqNtt(out)
    }

    pub(super) fn mac_slices_wasm(a: &[RqNtt], b: &[RqNtt]) -> RqNtt {
        let mask = u64x2_splat(MASK32);
        let eps = u64x2_splat(EPSILON);
        let p = u64x2_splat(P);
        let sign = u64x2_splat(1u64 << 63);
        let pm1_sign = u64x2_splat((P - 1) ^ (1u64 << 63));
        let len = a.len();

        let mut out = [F::ZERO; D];
        let out_ptr = out.as_mut_ptr() as *mut u64;

        for g in 0..8 {
            let coeff_off = g * 8;
            let mut lo = [u64x2_splat(0); 9];
            let mut mid = [u64x2_splat(0); 9];
            // SAFETY: `a.len() == b.len() == len` and `coeff_off + 8 <= 64`.
            unsafe {
                for idx in 0..len {
                    step_group(
                        &mut lo,
                        &mut mid,
                        (a.get_unchecked(idx).0.as_ptr() as *const u64).add(coeff_off),
                        (b.get_unchecked(idx).0.as_ptr() as *const u64).add(coeff_off),
                        mask,
                        eps,
                        p,
                        sign,
                        pm1_sign,
                    );
                }
                finish_group(&lo, &mid, g, out_ptr, mask, eps, p, sign, pm1_sign);
            }
        }
        RqNtt(out)
    }

    pub(super) fn prefix_sums_wasm(
        beta_ntt: &[RqNtt],
        b_col: &[RqNtt],
        needs: &[(usize, usize)],
        col_j: usize,
        out: &mut [RqNtt],
    ) {
        let mask = u64x2_splat(MASK32);
        let eps = u64x2_splat(EPSILON);
        let p = u64x2_splat(P);
        let sign = u64x2_splat(1u64 << 63);
        let pm1_sign = u64x2_splat((P - 1) ^ (1u64 << 63));
        let kmax = b_col.len();

        for g in 0..8 {
            let coeff_off = g * 8;
            let mut lo = [u64x2_splat(0); 9];
            let mut mid = [u64x2_splat(0); 9];
            let mut done = 0usize;
            // SAFETY: `done < k <= kmax <= beta_ntt.len()` and `coeff_off + 8 <= 64`.
            unsafe {
                for (i, &(k, len)) in needs.iter().enumerate() {
                    if k > kmax {
                        break;
                    }
                    while done < k {
                        step_group(
                            &mut lo,
                            &mut mid,
                            (beta_ntt.get_unchecked(done).0.as_ptr() as *const u64).add(coeff_off),
                            (b_col.get_unchecked(done).0.as_ptr() as *const u64).add(coeff_off),
                            mask,
                            eps,
                            p,
                            sign,
                            pm1_sign,
                        );
                        done += 1;
                    }
                    if len > col_j {
                        finish_group(
                            &lo,
                            &mid,
                            g,
                            out[i].0.as_mut_ptr() as *mut u64,
                            mask,
                            eps,
                            p,
                            sign,
                            pm1_sign,
                        );
                    }
                }
            }
        }
    }

    pub(super) fn forward_wasm(a: &Rq) -> RqNtt {
        let mask = u64x2_splat(MASK32);
        let eps = u64x2_splat(EPSILON);
        let p = u64x2_splat(P);
        let sign = u64x2_splat(1u64 << 63);
        let pm1_sign = u64x2_splat((P - 1) ^ (1u64 << 63));

        let mut x = [0u64; D];
        let ap = a.0.as_ptr() as *const u64;
        let xp = x.as_mut_ptr();

        // SAFETY: All pointer offsets stay within `[0, 64)` of `a`, `x`, and `out`.
        unsafe {
            let (ws, ww) = prep_const_scalar(FWD_L0.0);
            for k in (0..32).step_by(2) {
                let u = v128_load(ap.add(k) as *const v128);
                let v = v128_load(ap.add(k + 32) as *const v128);
                let t = mul_mod_p(v, ws, ww, mask, eps, p, sign, pm1_sign);
                let (s, d) = add_sub_lazy(u, t, eps, sign);
                v128_store(xp.add(k) as *mut v128, s);
                v128_store(xp.add(k + 32) as *mut v128, d);
            }

            for b in 0..2 {
                let start = b * 32;
                let (ws, ww) = prep_const_scalar(FWD_L1[b].0);
                for k in (0..16).step_by(2) {
                    let p_u = xp.add(start + k) as *mut v128;
                    let p_v = xp.add(start + k + 16) as *mut v128;
                    let u = v128_load(p_u);
                    let v = v128_load(p_v);
                    let t = mul_mod_p(v, ws, ww, mask, eps, p, sign, pm1_sign);
                    let (s, d) = add_sub_lazy(u, t, eps, sign);
                    v128_store(p_u, s);
                    v128_store(p_v, d);
                }
            }

            for b in 0..4 {
                let start = b * 16;
                let (ws, ww) = prep_const_scalar(FWD_L2[b].0);
                for k in (0..8).step_by(2) {
                    let p_u = xp.add(start + k) as *mut v128;
                    let p_v = xp.add(start + k + 8) as *mut v128;
                    let u = v128_load(p_u);
                    let v = v128_load(p_v);
                    let t = mul_mod_p(v, ws, ww, mask, eps, p, sign, pm1_sign);
                    let (s, d) = add_sub_lazy(u, t, eps, sign);
                    v128_store(p_u, s);
                    v128_store(p_v, d);
                }
            }

            let mut out = [F::ZERO; D];
            let op = out.as_mut_ptr() as *mut u64;
            for b in 0..8 {
                let start = b * 8;
                let (ws, ww) = prep_const_scalar(FWD_L3[b].0);
                for k in (0..4).step_by(2) {
                    let u = v128_load(xp.add(start + k) as *const v128);
                    let v = v128_load(xp.add(start + k + 4) as *const v128);
                    let t = mul_mod_p(v, ws, ww, mask, eps, p, sign, pm1_sign);
                    let (s, d) = add_sub_lazy(u, t, eps, sign);
                    v128_store(
                        op.add(start + k) as *mut v128,
                        canon(s, p, sign, pm1_sign),
                    );
                    v128_store(
                        op.add(start + k + 4) as *mut v128,
                        canon(d, p, sign, pm1_sign),
                    );
                }
            }
            RqNtt(out)
        }
    }

    pub(super) fn inverse_wasm(src: &RqNtt) -> Rq {
        let mask = u64x2_splat(MASK32);
        let eps = u64x2_splat(EPSILON);
        let p = u64x2_splat(P);
        let sign = u64x2_splat(1u64 << 63);
        let pm1_sign = u64x2_splat((P - 1) ^ (1u64 << 63));

        let mut x = [0u64; D];
        let sp = src.0.as_ptr() as *const u64;
        let xp = x.as_mut_ptr();

        // SAFETY: All pointer offsets stay within `[0, 64)` of `src`, `x`, and `out`.
        unsafe {
            for b in 0..8 {
                let start = b * 8;
                let (ws, ww) = prep_const_scalar(INV_L3[b].0);
                for k in (0..4).step_by(2) {
                    let u = v128_load(sp.add(start + k) as *const v128);
                    let v = v128_load(sp.add(start + k + 4) as *const v128);
                    let (s, d) = add_sub_lazy(u, v, eps, sign);
                    v128_store(
                        xp.add(start + k) as *mut v128,
                        canon(s, p, sign, pm1_sign),
                    );
                    v128_store(
                        xp.add(start + k + 4) as *mut v128,
                        mul_mod_p(d, ws, ww, mask, eps, p, sign, pm1_sign),
                    );
                }
            }

            for b in 0..4 {
                let start = b * 16;
                let (ws, ww) = prep_const_scalar(INV_L2[b].0);
                for k in (0..8).step_by(2) {
                    let p_u = xp.add(start + k) as *mut v128;
                    let p_v = xp.add(start + k + 8) as *mut v128;
                    let u = v128_load(p_u);
                    let v = v128_load(p_v);
                    let (s, d) = add_sub_lazy(u, v, eps, sign);
                    v128_store(p_u, canon(s, p, sign, pm1_sign));
                    v128_store(p_v, mul_mod_p(d, ws, ww, mask, eps, p, sign, pm1_sign));
                }
            }

            for b in 0..2 {
                let start = b * 32;
                let (ws, ww) = prep_const_scalar(INV_L1[b].0);
                for k in (0..16).step_by(2) {
                    let p_u = xp.add(start + k) as *mut v128;
                    let p_v = xp.add(start + k + 16) as *mut v128;
                    let u = v128_load(p_u);
                    let v = v128_load(p_v);
                    let (s, d) = add_sub_lazy(u, v, eps, sign);
                    v128_store(p_u, canon(s, p, sign, pm1_sign));
                    v128_store(p_v, mul_mod_p(d, ws, ww, mask, eps, p, sign, pm1_sign));
                }
            }

            let (inv16_s, inv16_w) = prep_const_scalar(INV_16.0);
            let (inv0_s, inv0_w) = prep_const_scalar(INV_L0_SCALED.0);
            let mut out = [F::ZERO; D];
            let op = out.as_mut_ptr() as *mut u64;
            for k in (0..32).step_by(2) {
                let u = v128_load(xp.add(k) as *const v128);
                let v = v128_load(xp.add(k + 32) as *const v128);
                let (s, d) = add_sub_lazy(u, v, eps, sign);
                v128_store(
                    op.add(k) as *mut v128,
                    mul_mod_p(s, inv16_s, inv16_w, mask, eps, p, sign, pm1_sign),
                );
                v128_store(
                    op.add(k + 32) as *mut v128,
                    mul_mod_p(d, inv0_s, inv0_w, mask, eps, p, sign, pm1_sign),
                );
            }
            Rq(out)
        }
    }

    pub(super) fn scale_wasm(src: &RqNtt, s: F) -> RqNtt {
        let mask = u64x2_splat(MASK32);
        let eps = u64x2_splat(EPSILON);
        let p = u64x2_splat(P);
        let sign = u64x2_splat(1u64 << 63);
        let pm1_sign = u64x2_splat((P - 1) ^ (1u64 << 63));
        let (ws, ww) = prep_const_scalar(s.0);

        let mut out = [F::ZERO; D];
        let sp = src.0.as_ptr() as *const u64;
        let op = out.as_mut_ptr() as *mut u64;
        // SAFETY: `src` and `out` hold 64 consecutive `u64`s.
        unsafe {
            for k in (0..D).step_by(2) {
                let v = v128_load(sp.add(k) as *const v128);
                v128_store(
                    op.add(k) as *mut v128,
                    mul_mod_p(v, ws, ww, mask, eps, p, sign, pm1_sign),
                );
            }
        }
        RqNtt(out)
    }

    pub(super) fn mac4_rq_wasm(dst: &mut [F; D], w: [u64; 4], g_raw: &[[u64; D]; 4]) {
        let mask = u64x2_splat(MASK32);
        let eps = u64x2_splat(EPSILON);
        let p = u64x2_splat(P);
        let sign = u64x2_splat(1u64 << 63);
        let pm1_sign = u64x2_splat((P - 1) ^ (1u64 << 63));

        let mut ys = [u64x2_splat(0); 4];
        let mut yw = [u64x2_splat(0); 4];
        for c in 0..4 {
            let (ws, ww) = prep_const_scalar(w[c]);
            ys[c] = ws;
            yw[c] = ww;
        }
        let gps: [*const u64; 4] = core::array::from_fn(|c| g_raw[c].as_ptr());
        let dp = dst.as_mut_ptr() as *mut u64;

        // SAFETY: `dst` and each `g_raw[c]` hold 64 consecutive `u64`s.
        unsafe {
            for off in (0..D).step_by(2) {
                let dv = v128_load(dp.add(off) as *const v128);
                let mut acc_lo = v128_and(dv, mask);
                let mut acc_mid = u64x2_shr(dv, 32);
                for c in 0..4 {
                    let x = v128_load(gps[c].add(off) as *const v128);
                    let xs = i32x4_shuffle::<0, 2, 1, 3>(x, x);
                    let p0 = u64x2_extmul_low_u32x4(xs, ys[c]);
                    let p3 = u64x2_extmul_high_u32x4(xs, ys[c]);
                    let p1 = u64x2_extmul_low_u32x4(xs, yw[c]);
                    let p2 = u64x2_extmul_high_u32x4(xs, yw[c]);

                    let p0_lo = v128_and(p0, mask);
                    let p0_hi = u64x2_shr(p0, 32);
                    let p1_lo = v128_and(p1, mask);
                    let p1_hi = u64x2_shr(p1, 32);
                    let p2_lo = v128_and(p2, mask);
                    let p2_hi = u64x2_shr(p2, 32);
                    let p3_lo = v128_and(p3, mask);
                    let p3_hi = u64x2_shr(p3, 32);

                    let s64 = i64x2_add(i64x2_add(p1_hi, p2_hi), p3_lo);
                    let s64_96 = i64x2_add(s64, p3_hi);
                    let d_lo = i64x2_add(p0_lo, i64x2_sub(i64x2_shl(s64_96, 5), s64_96));
                    let s32 = i64x2_add(i64x2_add(p0_hi, p1_lo), p2_lo);
                    let d_mid = i64x2_add(i64x2_add(s32, s64), i64x2_shl(p3_hi, 5));

                    acc_lo = i64x2_add(acc_lo, d_lo);
                    acc_mid = i64x2_add(acc_mid, d_mid);
                }
                v128_store(
                    dp.add(off) as *mut v128,
                    reduce_limb2(acc_lo, acc_mid, mask, eps, p, sign, pm1_sign),
                );
            }
        }
    }
}

#[doc(hidden)]
pub mod l0_bench {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn best_ns(reps: usize, mut f: impl FnMut()) -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let t0 = Instant::now();
            f();
            best = best.min(t0.elapsed().as_nanos() as f64);
        }
        best
    }

    fn lcg_rq(n: usize, seed: u64) -> Vec<Rq> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                let mut e = [F::ZERO; D];
                for c in e.iter_mut() {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *c = F::from_u64(s ^ (s >> 29));
                }
                Rq(e)
            })
            .collect()
    }

    fn lcg_ntt(n: usize, seed: u64) -> Vec<RqNtt> {
        lcg_rq(n, seed).iter().map(RqNtt::forward).collect()
    }

    pub fn run(reps: usize) {
        #[cfg(target_arch = "aarch64")]
        println!(
            "KB l0_a64_defaults legacy_flow={} mac={:?} poly4={:?} ntt={:?} aes={:?} lift_red={:?} folded_phic={} tower_comb3={}",
            a64_l0_legacy_flow(),
            a64_l0_mac(),
            a64_l0_poly4(),
            a64_l0_ntt(),
            a64_l0_aes(),
            a64_l0_lift_red(),
            a64_l0_folded_phic(),
            a64_l0_tower_comb3(),
        );

        // 1. Short-column NTT slot-MAC (K = 1, 5, 16, 64), matching verifier & shared-row shapes.
        for &k in &[1usize, 5, 16, 64] {
            let a = lcg_ntt(k, 10 + k as u64);
            let b = lcg_ntt(k, 20 + k as u64);
            let cols = (32_768 / k).max(256);

            let ns_acc = best_ns(reps, || {
                for _ in 0..cols {
                    let mut acc = RqNttAcc::new();
                    acc.mac_slice(black_box(&a), black_box(&b));
                    black_box(acc.finish_ntt());
                }
            });
            println!(
                "KB l0_mac_kara_acc k={k} ns_per_col={:.1} ns_per_mac={:.1}",
                ns_acc / cols as f64,
                ns_acc / (cols * k) as f64
            );

            #[cfg(target_arch = "aarch64")]
            {
                let ns_reg = best_ns(reps, || {
                    for _ in 0..cols {
                        black_box(kara_reg::mac_slices_kara_reg(black_box(&a), black_box(&b)));
                    }
                });
                println!(
                    "KB l0_mac_kara_reg k={k} ns_per_col={:.1} ns_per_mac={:.1}",
                    ns_reg / cols as f64,
                    ns_reg / (cols * k) as f64
                );
            }

            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            {
                let prepped: Vec<neon_u22::PreppedNttU22> =
                    a.iter().map(neon_u22::PreppedNttU22::from_ntt).collect();
                let ns_u22 = best_ns(reps, || {
                    for _ in 0..cols {
                        black_box(unsafe {
                            neon_u22::mac_slices_neon_u22(black_box(&a), black_box(&b))
                        });
                    }
                });
                println!(
                    "KB l0_mac_neon_u22 k={k} ns_per_col={:.1} ns_per_mac={:.1}",
                    ns_u22 / cols as f64,
                    ns_u22 / (cols * k) as f64
                );
                let ns_prep = best_ns(reps, || {
                    for _ in 0..cols {
                        black_box(unsafe {
                            neon_u22::mac_prepped_slice_neon_u22(
                                black_box(&prepped),
                                black_box(&b),
                            )
                        });
                    }
                });
                println!(
                    "KB l0_mac_prepped_neon_u22 k={k} ns_per_col={:.1} ns_per_mac={:.1}",
                    ns_prep / cols as f64,
                    ns_prep / (cols * k) as f64
                );
                let ns_u32 = best_ns(reps, || {
                    for _ in 0..cols {
                        black_box(unsafe { neon::mac_slices_neon(black_box(&a), black_box(&b)) });
                    }
                });
                println!(
                    "KB l0_mac_neon_u32 k={k} ns_per_col={:.1} ns_per_mac={:.1}",
                    ns_u32 / cols as f64,
                    ns_u32 / (cols * k) as f64
                );
            }

            #[cfg(target_arch = "x86_64")]
            if crate::simd::avx2_allowed() {
                let prep: Vec<x86_avx2::PreppedNttAvx2> =
                    a.iter().map(x86_avx2::PreppedNttAvx2::from_ntt).collect();
                let ns_old = best_ns(reps, || {
                    for _ in 0..cols {
                        black_box(unsafe {
                            x86_avx2::mac_slices_avx2(black_box(&a), black_box(&b))
                        });
                    }
                });
                println!(
                    "KB l0_mac_avx2_old k={k} ns_per_col={:.1} ns_per_mac={:.1}",
                    ns_old / cols as f64,
                    ns_old / (cols * k) as f64
                );
                let ns_4l = best_ns(reps, || {
                    for _ in 0..cols {
                        black_box(unsafe {
                            x86_avx2::mac_slices_avx2_4limb(black_box(&a), black_box(&b))
                        });
                    }
                });
                println!(
                    "KB l0_mac_avx2_4limb k={k} ns_per_col={:.1} ns_per_mac={:.1}",
                    ns_4l / cols as f64,
                    ns_4l / (cols * k) as f64
                );
                let ns_prep = best_ns(reps, || {
                    for _ in 0..cols {
                        black_box(unsafe {
                            x86_avx2::mac_prepped_slices_avx2(black_box(&prep), black_box(&b))
                        });
                    }
                });
                println!(
                    "KB l0_mac_avx2_prepped k={k} ns_per_col={:.1} ns_per_mac={:.1}",
                    ns_prep / cols as f64,
                    ns_prep / (cols * k) as f64
                );
            }

            let ns_cur = best_ns(reps, || {
                for _ in 0..cols {
                    black_box(mac_slices_ntt(black_box(&a), black_box(&b)));
                }
            });
            println!(
                "KB l0_mac_default k={k} ns_per_col={:.1} ns_per_mac={:.1}",
                ns_cur / cols as f64,
                ns_cur / (cols * k) as f64
            );
        }

        // 2. CollapsedPoly4 4-term linear combination (`dst += sum_{c=0..4} w[c] * P_c`).
        {
            let polys_ntt = lcg_ntt(4, 99);
            let polys_arr: [RqNtt; 4] = [polys_ntt[0], polys_ntt[1], polys_ntt[2], polys_ntt[3]];
            let mut g_raw = [[0u64; D]; 4];
            for c in 0..4 {
                for k in 0..D {
                    g_raw[c][k] = polys_arr[c].0[k].0;
                }
            }
            let w = [
                polys_arr[0].0[0].0,
                polys_arr[1].0[1].0,
                polys_arr[2].0[2].0,
                polys_arr[3].0[3].0,
            ];
            let n = 8192usize;
            let mut dst = vec![polys_arr[0].0; n];

            let ns_scalar = best_ns(reps, || {
                for d in dst.iter_mut() {
                    let gv = black_box(&g_raw);
                    let wv = black_box(w);
                    for k in 0..D {
                        let mut lo = d[k].0 as u128;
                        let mut hi = 0u64;
                        for c in 0..4 {
                            let (sv, cy) =
                                lo.overflowing_add(crate::field::mul_wide(wv[c], gv[c][k]));
                            lo = sv;
                            hi += cy as u64;
                        }
                        d[k] = crate::rel::reduce_u192_small_hi(lo, hi);
                    }
                }
                black_box(&dst);
            });
            println!("KB l0_poly4_scalar ns_per_col={:.1}", ns_scalar / n as f64);

            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            {
                let g_u22 = neon_u22::GSplitNeonU22::from_ntt_arr(&polys_arr);
                let ns_u22 = best_ns(reps, || {
                    for d in dst.iter_mut() {
                        g_u22.mac_into(d, black_box(w));
                    }
                    black_box(&dst);
                });
                println!("KB l0_poly4_prepped_neon_u22 ns_per_col={:.1}", ns_u22 / n as f64);

                let ns_u22_raw = best_ns(reps, || {
                    for d in dst.iter_mut() {
                        unsafe {
                            neon_u22::mac4_rq_raw_neon_u22(d, black_box(w), black_box(&g_raw));
                        }
                    }
                    black_box(&dst);
                });
                println!("KB l0_poly4_raw_neon_u22 ns_per_col={:.1}", ns_u22_raw / n as f64);

                let ns_u32 = best_ns(reps, || {
                    for d in dst.iter_mut() {
                        unsafe { neon::mac4_rq_neon(d, black_box(w), black_box(&g_raw)) };
                    }
                    black_box(&dst);
                });
                println!("KB l0_poly4_neon_u32 ns_per_col={:.1}", ns_u32 / n as f64);

                let a3 = [polys_arr[0], polys_arr[1], polys_arr[2]];
                let w3 = [w[0], w[1], w[2]];
                let ns_c3_u32 = best_ns(reps, || {
                    for _ in 0..n {
                        black_box(unsafe {
                            neon::comb3_rq_ntt_neon(black_box(w3), black_box(&a3))
                        });
                    }
                });
                let ns_c3_u22 = best_ns(reps, || {
                    for _ in 0..n {
                        black_box(unsafe {
                            neon_u22::comb3_rq_ntt_neon_u22(black_box(w3), black_box(&a3))
                        });
                    }
                });
                println!(
                    "KB l0_comb3 neon_u32_ns={:.1} neon_u22_ns={:.1}",
                    ns_c3_u32 / n as f64,
                    ns_c3_u22 / n as f64
                );
            }
            #[cfg(target_arch = "x86_64")]
            if crate::simd::avx2_allowed() {
                let a3: [RqNtt; 3] = [polys_arr[0], polys_arr[1], polys_arr[2]];
                let w3 = [w[0], w[1], w[2]];
                let ns_c3 = best_ns(reps, || {
                    for _ in 0..n {
                        black_box(unsafe {
                            x86_avx2::comb3_rq_ntt_avx2(black_box(w3), black_box(&a3))
                        });
                    }
                });
                println!("KB l0_comb3 avx2_ns={:.1}", ns_c3 / n as f64);
            }
        }

        // 3. Forward, inverse, and scale NTT (`scalar tw_mul` vs `neon_u32`).
        {
            let n = 4096usize;
            let rqs = lcg_rq(n, 77);
            let ntts = lcg_ntt(n, 88);
            let s = F::from_u64(0x1234_5678_9ABC_DEF1);

            let ns_fwd_sc = best_ns(reps, || {
                for r in &rqs {
                    black_box(RqNtt::forward(black_box(r)));
                }
            });
            let ns_inv_sc = best_ns(reps, || {
                for x in &ntts {
                    black_box(black_box(x).inverse());
                }
            });
            let ns_scl_sc = best_ns(reps, || {
                for x in &ntts {
                    black_box(black_box(x).scale(black_box(s)));
                }
            });
            println!(
                "KB l0_ntt_scalar forward_ns={:.1} inverse_ns={:.1} scale_ns={:.1}",
                ns_fwd_sc / n as f64,
                ns_inv_sc / n as f64,
                ns_scl_sc / n as f64
            );

            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            {
                let ns_fwd_ne = best_ns(reps, || {
                    for r in &rqs {
                        black_box(unsafe { neon::forward_neon(black_box(r)) });
                    }
                });
                let ns_inv_ne = best_ns(reps, || {
                    for x in &ntts {
                        black_box(unsafe { neon::inverse_neon(black_box(x)) });
                    }
                });
                let ns_scl_ne = best_ns(reps, || {
                    for x in &ntts {
                        black_box(unsafe { neon::scale_neon(black_box(x), black_box(s)) });
                    }
                });
                println!(
                    "KB l0_ntt_neon_u32 forward_ns={:.1} inverse_ns={:.1} scale_ns={:.1}",
                    ns_fwd_ne / n as f64,
                    ns_inv_ne / n as f64,
                    ns_scl_ne / n as f64
                );
            }
        }

        // 4. PRG AES-128-CTR ring expansion (`expand_rq_ntt_into` vs legacy `expand_rq_ntt`).
        {
            let key = crate::prg::Aes128Key::new([0x42u8; 16]);
            let n = 8192usize;
            let mut dst = RqNtt::zero();
            let ns_into = best_ns(reps, || {
                for col in 0..n {
                    key.expand_rq_ntt_into(0, col, &mut dst);
                    black_box(&dst);
                }
            });
            println!("KB l0_prg_expand_ntt_into ns_per_elt={:.1}", ns_into / n as f64);
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            crate::prg::bench_a64_aes_ctr(reps, &key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::splitmix64;

    fn sample_edge_or_rand_f(st: &mut u64) -> F {
        match splitmix64(st) % 8 {
            0 => F::ZERO,
            1 => F::ONE,
            2 => F(P - 1),
            3 => F(P - 2),
            4 => F((1u64 << 52) - 1),
            5 => F((1u64 << 32) - 1),
            _ => F(splitmix64(st) % P),
        }
    }

    fn rand_rq(st: &mut u64) -> Rq {
        Rq(std::array::from_fn(|_| sample_edge_or_rand_f(st)))
    }

    fn rand_ntt(st: &mut u64) -> RqNtt {
        RqNtt(std::array::from_fn(|_| sample_edge_or_rand_f(st)))
    }

    #[test]
    fn add_scaled_rq_ntt_matches_scalar() {
        let mut st = 0x5CA1_ED00_0000_0001u64;
        for trial in 0..400 {
            let src = rand_ntt(&mut st);
            let dst0 = rand_ntt(&mut st);
            let s = match trial % 5 {
                0 => F(P - 1),
                1 => F::ONE,
                2 => F::ZERO,
                3 => F(1u64 << 56),
                _ => sample_edge_or_rand_f(&mut st),
            };
            let mut want = dst0;
            for k in 0..D {
                want.0[k] = want.0[k].add(src.0[k].mul(s));
            }
            let mut got = dst0;
            add_scaled_rq_ntt(&mut got, &src, s);
            assert!(got == want, "trial {trial}");
        }
        let full = RqNtt([F(P - 1); D]);
        let mut got = full;
        add_scaled_rq_ntt(&mut got, &full, F(P - 1));
        let mut want = full;
        for k in 0..D {
            want.0[k] = want.0[k].add(full.0[k].mul(F(P - 1)));
        }
        assert!(got == want, "max-magnitude coefficients");
    }

    #[test]
    fn register_resident_mac_matches_rq_ntt_acc() {
        let mut st = 0xC0FF_EE42_1234_5678u64;
        for &len in &[0usize, 1, 2, 5, 16, 63, 1024, 1050] {
            let a_vec: Vec<RqNtt> = (0..len).map(|_| rand_ntt(&mut st)).collect();
            let b_vec: Vec<RqNtt> = (0..len).map(|_| rand_ntt(&mut st)).collect();

            let mut want_acc = RqNttAcc::new();
            want_acc.mac_slice(&a_vec, &b_vec);
            let want_ntt = want_acc.finish_ntt();
            let want_rq = want_acc.finish_rq();

            assert!(mac_slices_ntt(&a_vec, &b_vec) == want_ntt, "slices len={len}");
            assert!(mac_slices_rq(&a_vec, &b_vec) == want_rq, "slices_rq len={len}");

            let split = len / 2;
            let refs: Vec<(&RqNtt, &RqNtt)> =
                a_vec[..split].iter().zip(b_vec[..split].iter()).collect();
            let owned: Vec<(&RqNtt, RqNtt)> = a_vec[split..]
                .iter()
                .zip(b_vec[split..].iter().copied())
                .collect();
            assert!(
                mac_refs_and_owned_ntt(&refs, &owned) == want_ntt,
                "refs+owned len={len}"
            );
            assert!(
                mac_refs_and_owned_rq(&refs, &owned) == want_rq,
                "refs+owned_rq len={len}"
            );
        }

        #[cfg(target_arch = "x86_64")]
        crate::simd::with_no_avx512_env(Some("1"), || {
            let a_vec: Vec<RqNtt> = (0..19).map(|_| rand_ntt(&mut st)).collect();
            let b_vec: Vec<RqNtt> = (0..19).map(|_| rand_ntt(&mut st)).collect();
            let mut want_acc = RqNttAcc::new();
            want_acc.mac_slice(&a_vec, &b_vec);
            assert!(mac_slices_ntt(&a_vec, &b_vec) == want_acc.finish_ntt());
        });
    }

    #[test]
    fn prefix_sums_and_ntt_helpers_match_reference() {
        let mut st = 0x9988_7766_5544_3322u64;
        for _ in 0..32 {
            let r = rand_rq(&mut st);
            let fwd = rq_forward(&r);
            assert!(fwd == RqNtt::forward(&r));
            assert!(rq_inverse(&fwd) == fwd.inverse());
            let s = sample_edge_or_rand_f(&mut st);
            assert!(rq_ntt_scale(&fwd, s) == fwd.scale(s));
        }

        let beta: Vec<RqNtt> = (0..20).map(|_| rand_ntt(&mut st)).collect();
        let b_col: Vec<RqNtt> = (0..15).map(|_| rand_ntt(&mut st)).collect();
        let needs = [(3usize, 10usize), (6, 4), (15, 20), (18, 20)];
        let col_j = 5usize;
        let mut got = [RqNtt::zero(); 4];
        prefix_sums_ntt(&beta, &b_col, &needs, col_j, &mut got);

        let mut want = [RqNtt::zero(); 4];
        let mut acc = RqNttAcc::new();
        let mut done = 0usize;
        for (i, &(k, len)) in needs.iter().enumerate() {
            if k > b_col.len() {
                break;
            }
            acc.mac_slice(&beta[done..k], &b_col[done..k]);
            done = k;
            if len > col_j {
                want[i] = acc.finish_ntt();
            }
        }
        assert!(got == want);
    }

    #[test]
    fn mac4_rq_matches_scalar_reference() {
        let mut st = 0x55AA_1122_3344_7788u64;
        for _ in 0..64 {
            let init = rand_rq(&mut st);
            let w: [u64; 4] = std::array::from_fn(|_| sample_edge_or_rand_f(&mut st).0);
            let g_raw: [[u64; D]; 4] = std::array::from_fn(|_| {
                std::array::from_fn(|_| sample_edge_or_rand_f(&mut st).0)
            });

            let mut got = init.0;
            mac4_rq_into(&mut got, w, &g_raw);

            let mut want = init.0;
            for (k, d) in want.iter_mut().enumerate() {
                let mut acc = *d;
                for c in 0..4 {
                    acc = acc.add(F(w[c]).mul(F(g_raw[c][k])));
                }
                *d = acc;
            }
            assert!(got == want);
        }

        // Also test `kara_reg` across all target architectures.
        for &len in &[1usize, 5, 19, 64] {
            let a_vec: Vec<RqNtt> = (0..len).map(|_| rand_ntt(&mut st)).collect();
            let b_vec: Vec<RqNtt> = (0..len).map(|_| rand_ntt(&mut st)).collect();
            let mut want_acc = RqNttAcc::new();
            want_acc.mac_slice(&a_vec, &b_vec);
            let want = want_acc.finish_ntt();
            assert!(kara_reg::mac_slices_kara_reg(&a_vec, &b_vec) == want);
            let split = len / 2;
            let refs: Vec<(&RqNtt, &RqNtt)> =
                a_vec[..split].iter().zip(b_vec[..split].iter()).collect();
            let owned: Vec<(&RqNtt, RqNtt)> = a_vec[split..]
                .iter()
                .zip(b_vec[split..].iter().copied())
                .collect();
            assert!(kara_reg::mac_refs_owned_kara_reg(&refs, &owned) == want);
            let needs = [(len, 10usize)];
            let mut got_ps = [RqNtt::zero(); 1];
            kara_reg::prefix_sums_kara_reg(&a_vec, &b_vec, &needs, 0, &mut got_ps);
            assert!(got_ps[0] == want);

            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            unsafe {
                assert!(neon_u22::mac_slices_neon_u22(&a_vec, &b_vec) == want);
                let prepped: Vec<neon_u22::PreppedNttU22> =
                    a_vec.iter().map(neon_u22::PreppedNttU22::from_ntt).collect();
                assert!(neon_u22::mac_prepped_slice_neon_u22(&prepped, &b_vec) == want);
                assert!(neon::mac_slices_neon(&a_vec, &b_vec) == want);
            }
        }

        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        for _ in 0..32 {
            let init = rand_rq(&mut st);
            let w: [u64; 4] = std::array::from_fn(|_| sample_edge_or_rand_f(&mut st).0);
            let polys: [RqNtt; 4] = std::array::from_fn(|_| rand_ntt(&mut st));
            let mut g_raw = [[0u64; D]; 4];
            for c in 0..4 {
                for k in 0..D {
                    g_raw[c][k] = polys[c].0[k].0;
                }
            }
            let mut want = init.0;
            for (k, d) in want.iter_mut().enumerate() {
                let mut acc = *d;
                for c in 0..4 {
                    acc = acc.add(F(w[c]).mul(F(g_raw[c][k])));
                }
                *d = acc;
            }
            let g_u22 = neon_u22::GSplitNeonU22::from_ntt_arr(&polys);
            let mut got_prepped = init.0;
            g_u22.mac_into(&mut got_prepped, w);
            assert!(got_prepped == want);

            let mut got_raw = init.0;
            unsafe { neon_u22::mac4_rq_raw_neon_u22(&mut got_raw, w, &g_raw) };
            assert!(got_raw == want);

            let a3 = [polys[0], polys[1], polys[2]];
            let g3 = [w[0], w[1], w[2]];
            let got_c3 = unsafe { neon_u22::comb3_rq_ntt_neon_u22(g3, &a3) };
            let got_c3_u32 = unsafe { neon::comb3_rq_ntt_neon(g3, &a3) };
            let mut want_c3 = a3[0].scale(F(g3[0]));
            for m_idx in 1..3 {
                let sc = a3[m_idx].scale(F(g3[m_idx]));
                add_rq_ntt_in_place(&mut want_c3, &sc);
            }
            assert!(got_c3 == want_c3);
            assert!(got_c3_u32 == want_c3);

            let mut got_m3 = init.0;
            unsafe { neon::mac3_rq_ntt_neon(&mut got_m3, g3, &a3) };
            let mut want_m3 = init.0;
            for (k, d) in want_m3.iter_mut().enumerate() {
                *d = d.add(want_c3.0[k]);
            }
            assert!(got_m3 == want_m3);

            let p0 = neon_u22::PreppedNttU22::from_ntt(&polys[0]);
            let p1 = neon_u22::PreppedNttU22::from_ntt(&polys[1]);
            let got_prep_ro = neon_u22::mac_prepped_refs_owned(
                &[(&p0, &polys[2])],
                &[(&p1, polys[3])],
            );
            let got_hyb_ro = mac_hybrid_ntt(
                &[(&polys[0], &p0, &polys[2])],
                &[(&polys[1], &p1, polys[3])],
            );
            let mut want_ro = RqNttAcc::new();
            want_ro.mac(&polys[0], &polys[2]);
            want_ro.mac(&polys[1], &polys[3]);
            assert!(got_prep_ro == want_ro.finish_ntt());
            assert!(got_hyb_ro == want_ro.finish_ntt());

            let beta_ps = [polys[0], polys[1], polys[2], polys[3]];
            let beta_prep: Vec<neon_u22::PreppedNttU22> =
                beta_ps.iter().map(neon_u22::PreppedNttU22::from_ntt).collect();
            let b_ps = [polys[3], polys[2], polys[1], polys[0]];
            let needs_multi = [(2usize, 10usize), (4usize, 10usize)];
            let mut got_ps2 = [RqNtt::zero(); 2];
            unsafe {
                neon_u22::prefix_sums_prepped_neon_u22(
                    &beta_ps,
                    &beta_prep,
                    &b_ps,
                    &needs_multi,
                    0,
                    &mut got_ps2,
                );
            }
            assert!(got_ps2[0] == kara_reg::mac_slices_kara_reg(&beta_ps[..2], &b_ps[..2]));
            assert!(got_ps2[1] == kara_reg::mac_slices_kara_reg(&beta_ps[..4], &b_ps[..4]));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_prepped_and_comb3_match_scalar() {
        if !crate::simd::avx2_allowed() {
            return;
        }
        let mut st = 0xA200_C01B_3000_0001u64;
        for &len in &[0usize, 1, 2, 5, 16, 48] {
            let a_vec: Vec<RqNtt> = (0..len).map(|_| rand_ntt(&mut st)).collect();
            let b_vec: Vec<RqNtt> = (0..len).map(|_| rand_ntt(&mut st)).collect();
            let prepped: Vec<x86_avx2::PreppedNttAvx2> =
                a_vec.iter().map(x86_avx2::PreppedNttAvx2::from_ntt).collect();

            let mut want_acc = RqNttAcc::new();
            want_acc.mac_slice(&a_vec, &b_vec);
            let want = want_acc.finish_ntt();

            let got_ps = unsafe { x86_avx2::mac_prepped_slices_avx2(&prepped, &b_vec) };
            let got_us = unsafe { x86_avx2::mac_slices_avx2_4limb(&a_vec, &b_vec) };
            assert!(got_ps == want, "prepped slices len={len}");
            assert!(got_us == want, "4limb slices len={len}");

            let split = len / 2;
            let p_refs: Vec<(&x86_avx2::PreppedNttAvx2, &RqNtt)> =
                prepped[..split].iter().zip(b_vec[..split].iter()).collect();
            let p_owned: Vec<(&x86_avx2::PreppedNttAvx2, RqNtt)> = prepped[split..]
                .iter()
                .zip(b_vec[split..].iter().copied())
                .collect();
            let got_pro = unsafe { x86_avx2::mac_prepped_refs_owned_avx2(&p_refs, &p_owned) };
            assert!(got_pro == want, "prepped refs_owned len={len}");

            let u_refs: Vec<(&RqNtt, &RqNtt)> =
                a_vec[..split].iter().zip(b_vec[..split].iter()).collect();
            let u_owned: Vec<(&RqNtt, RqNtt)> = a_vec[split..]
                .iter()
                .zip(b_vec[split..].iter().copied())
                .collect();
            let got_uro = unsafe { x86_avx2::mac_refs_owned_avx2_4limb(&u_refs, &u_owned) };
            assert!(got_uro == want, "4limb refs_owned len={len}");
        }

        // Worst-case `P - 1` coefficients for prepped MAC, prefix sums (single- and multi-tile), comb3, mac3, add_scaled.
        let full = RqNtt([F(P - 1); D]);
        let a_max = vec![full; 40];
        let b_max = vec![full; 40];
        let p_max: Vec<x86_avx2::PreppedNttAvx2> =
            a_max.iter().map(x86_avx2::PreppedNttAvx2::from_ntt).collect();
        let needs = [(1usize, 10usize), (5, 10), (17, 10), (40, 10)];
        let mut out_prep = [RqNtt::zero(); 4];
        let mut out_4l = [RqNtt::zero(); 4];
        unsafe {
            x86_avx2::prefix_sums_prepped_avx2(&p_max, &b_max, &needs, 0, &mut out_prep);
            x86_avx2::prefix_sums_avx2_4limb(&a_max, &b_max, &needs, 0, &mut out_4l);
        }
        for (i, &(k, _)) in needs.iter().enumerate() {
            let mut acc = RqNttAcc::new();
            acc.mac_slice(&a_max[..k], &b_max[..k]);
            let want = acc.finish_ntt();
            assert!(out_prep[i] == want, "prefix prepped k={k}");
            assert!(out_4l[i] == want, "prefix 4limb k={k}");
        }
        // Single-tile prefix sums (`kmax <= 32`) as well.
        let needs_s = [(1usize, 10usize), (5, 10), (17, 10)];
        let mut out_prep_s = [RqNtt::zero(); 3];
        unsafe {
            x86_avx2::prefix_sums_prepped_avx2(&p_max[..17], &b_max[..17], &needs_s, 0, &mut out_prep_s);
        }
        for (i, &(k, _)) in needs_s.iter().enumerate() {
            assert!(out_prep_s[i] == out_prep[i], "prefix prepped single-tile k={k}");
        }

        for trial in 0..50 {
            let a3 = if trial == 0 {
                [full; 3]
            } else {
                [rand_ntt(&mut st), rand_ntt(&mut st), rand_ntt(&mut st)]
            };
            let g3 = if trial == 0 {
                [P - 1; 3]
            } else {
                [
                    sample_edge_or_rand_f(&mut st).0,
                    sample_edge_or_rand_f(&mut st).0,
                    sample_edge_or_rand_f(&mut st).0,
                ]
            };
            let got_c3 = unsafe { x86_avx2::comb3_rq_ntt_avx2(g3, &a3) };
            let mut want_c3 = RqNtt::zero();
            for k in 0..D {
                let mut s = F::ZERO;
                for c in 0..3 {
                    s = s.add(F(g3[c]).mul(a3[c].0[k]));
                }
                want_c3.0[k] = s;
            }
            assert!(got_c3 == want_c3, "comb3 trial={trial}");

            let mut dst = if trial == 0 { full } else { rand_ntt(&mut st) };
            let mut want_m3 = dst;
            for k in 0..D {
                want_m3.0[k] = want_m3.0[k].add(want_c3.0[k]);
            }
            unsafe { x86_avx2::mac3_rq_ntt_avx2(&mut dst.0, g3, &a3) };
            assert!(dst == want_m3, "mac3 trial={trial}");

            let mut dst_s = if trial == 0 { full } else { rand_ntt(&mut st) };
            let mut want_s = dst_s;
            let sf = F(g3[0]);
            for k in 0..D {
                want_s.0[k] = want_s.0[k].add(a3[0].0[k].mul(sf));
            }
            unsafe { x86_avx2::add_scaled_avx2(&mut dst_s, &a3[0], sf) };
            assert!(dst_s == want_s, "add_scaled trial={trial}");
        }
    }
}
