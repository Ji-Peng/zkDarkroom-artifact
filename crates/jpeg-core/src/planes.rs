//! Weighted remainder bit-planes for exact range enforcement `[0, K * Q_f - 1]`.
//!
//! For any positive integer modulus `M = K * Q_f >= 1`:
//! - Let `L_f = ceil(log2(M))` (with `L_f = 0` when `M == 1`).
//! - When `M >= 2`, the low `L_f - 1` bit-planes carry weights `2^0, 2^1, ..., 2^(L_f - 2)`,
//!   and the top bit-plane carries weight `c_f = M - 2^(L_f - 1) in [1, 2^(L_f - 1)]`.
//! - The set of sums `sum_j b_j * w_j` over `b in {0, 1}^{L_f}` is
//!   `[0, 2^(L_f - 1) - 1] U [c_f, M - 1] = [0, M - 1]` with no slack and no extra planes.
//! - All frequencies in a quantization table can be padded to a shared plane count `L = max_f L_f`
//!   by appending zero weights.

use alloc::{vec, vec::Vec};

use crate::types::{JpegCoreError, MCU_COEFFS, QuantTables};

/// Return `L = ceil(log2(bound))` for `bound >= 1` (`0` when `bound == 1`).
pub fn plane_count(bound: u64) -> Result<usize, JpegCoreError> {
    if bound == 0 {
        return Err(JpegCoreError::InvalidModulus {
            k_scale: 0,
            q_val: 0,
        });
    }
    if bound == 1 {
        return Ok(0);
    }
    Ok((64 - (bound - 1).leading_zeros()) as usize)
}

/// Compute the exact modulus `M = k_scale * q_f` with overflow and positivity checks.
#[inline]
fn checked_modulus(k_scale: u64, q_f: u64) -> Result<u64, JpegCoreError> {
    let m = k_scale
        .checked_mul(q_f)
        .ok_or(JpegCoreError::InvalidModulus {
            k_scale,
            q_val: q_f,
        })?;
    if m == 0 {
        return Err(JpegCoreError::InvalidModulus {
            k_scale,
            q_val: q_f,
        });
    }
    Ok(m)
}

/// Return the exact remainder bit-plane weights for modulus `M = k_scale * q_f`:
/// - Length is `L_f = ceil(log2(M))` (`0` when `M == 1`).
/// - Low `L_f - 1` entries are `1, 2, 4, ..., 2^(L_f - 2)`.
/// - Top entry is `M - 2^(L_f - 1)`.
pub fn weighted_planes(k_scale: u64, q_f: u64) -> Result<Vec<u64>, JpegCoreError> {
    let m = checked_modulus(k_scale, q_f)?;
    let l_f = plane_count(m)?;
    if l_f == 0 {
        return Ok(Vec::new());
    }
    let mut weights = Vec::with_capacity(l_f);
    for j in 0..(l_f - 1) {
        weights.push(1u64 << j);
    }
    let top_weight = m - (1u64 << (l_f - 1));
    weights.push(top_weight);
    Ok(weights)
}

/// Return the remainder bit-plane weights for `k_scale * q_f`, padded with trailing zero
/// weights to a common length `total_planes >= L_f`.
pub fn weighted_planes_padded(
    k_scale: u64,
    q_f: u64,
    total_planes: usize,
) -> Result<Vec<u64>, JpegCoreError> {
    let mut weights = weighted_planes(k_scale, q_f)?;
    if total_planes < weights.len() {
        return Err(JpegCoreError::InsufficientPlanes {
            required: weights.len(),
            provided: total_planes,
        });
    }
    weights.resize(total_planes, 0);
    Ok(weights)
}

/// Canonically decompose a remainder `rem in [0, k_scale * q_f)` into `total_planes` bits
/// (`0` or `1`) such that `sum_j bits[j] * weights[j] == rem`.
pub fn decompose_remainder(
    rem: u64,
    k_scale: u64,
    q_f: u64,
    total_planes: usize,
) -> Result<Vec<u8>, JpegCoreError> {
    let m = checked_modulus(k_scale, q_f)?;
    if rem >= m {
        return Err(JpegCoreError::RemainderOutOfRange { rem, bound: m });
    }
    let l_f = plane_count(m)?;
    if total_planes < l_f {
        return Err(JpegCoreError::InsufficientPlanes {
            required: l_f,
            provided: total_planes,
        });
    }
    let mut bits = vec![0u8; total_planes];
    if l_f == 0 {
        return Ok(bits);
    }

    let low_cap = 1u64 << (l_f - 1);
    let top_weight = m - low_cap;
    let low_val = if rem < low_cap {
        bits[l_f - 1] = 0;
        rem
    } else {
        bits[l_f - 1] = 1;
        rem - top_weight
    };
    for j in 0..(l_f - 1) {
        bits[j] = ((low_val >> j) & 1) as u8;
    }
    Ok(bits)
}

/// Recompose a remainder `sum_j bits[j] * weights[j]` from boolean bit-planes and weights.
pub fn recompose_remainder(bits: &[u8], weights: &[u64]) -> Result<u64, JpegCoreError> {
    if bits.len() != weights.len() {
        return Err(JpegCoreError::InvalidBitPlanes {
            detail: "bits and weights slices must have equal length",
        });
    }
    let mut sum = 0u64;
    for (&b, &w) in bits.iter().zip(weights.iter()) {
        if b > 1 {
            return Err(JpegCoreError::InvalidBitPlanes {
                detail: "bit-plane entry must be 0 or 1",
            });
        }
        if b == 1 {
            sum = sum.checked_add(w).ok_or(JpegCoreError::InvalidBitPlanes {
                detail: "weighted sum overflows u64",
            })?;
        }
    }
    Ok(sum)
}

/// Compute the common padded plane count `L = ceil(log2(k_scale * max Q_f))` and all 384
/// padded per-frequency weight vectors for an MCU using `qtables`.
pub fn mcu_plane_weights(
    k_scale: u64,
    qtables: &QuantTables,
) -> Result<(usize, Vec<Vec<u64>>), JpegCoreError> {
    qtables.validate()?;
    let max_m = checked_modulus(k_scale, u64::from(qtables.max_entry()))?;
    let common_l = plane_count(max_m)?;
    let mut all = Vec::with_capacity(MCU_COEFFS);
    for f in 0..MCU_COEFFS {
        let q_f = u64::from(qtables.for_mcu_coeff(f));
        all.push(weighted_planes_padded(k_scale, q_f, common_l)?);
    }
    Ok((common_l, all))
}
