//! Modular Johnson--Lindenstrauss projection over `{-1, 0, 1}^{256 x (64*N)}`.
//!
//! # Stream Layout and Bit-to-Entry Mapping
//!
//! The projection matrix `Pi in {-1, 0, 1}^{256 x (64*N)}` is generated deterministically from a
//! 32-byte public transcript seed and a 1-byte nonce using AES-256-CTR keyed by domain-separated
//! SHAKE256:
//!
//! - **Key derivation**: a 256-bit AES key is derived once per `(seed, nonce)` as the first 32
//!   bytes of `SHAKE256(b"zkdrk-jl-pi-v4" || seed[0..32] || [nonce])`.
//! - **Counter-block layout**: each `(row, col)` block (`row in 0..256`, `col in 0..N`) expands
//!   directly from one 128-bit AES-256 block `AES256_K(counter_block(row as u32, col as u32, 0))`
//!   using `prg::Aes256Key` and `prg::counter_block` (VAES-512 32-way / VAES-256 16-way / AES-NI
//!   8-way on x86_64, ARMv8 AES 4-way on aarch64, or portable T-table honoring `ZKD_NO_AES_CE=1`).
//!   This makes the matrix
//!   prefix-consistent in `N`, supports `O(1)` random row access, and enables embarrassingly
//!   parallel column-range splitting with `O(1)` working memory per thread.
//! - **Row and coefficient order within a column block**: for a fixed `col`, rows `j = 0..256`
//!   produce `256 * 16 = 4096` bytes in ascending row order, with 16 bytes per `(j, col)` block
//!   (`64` entries at `2` bits per entry). Within each 16-byte block, byte `g in 0..16` encodes
//!   the four consecutive polynomial coefficients `4*g + s` (`s in 0..4`) in little-endian 2-bit
//!   slots `(byte >> (2 * s)) & 0b11`.
//! - **Bit-to-entry mapping**:
//!   - `0b00` -> `0`
//!   - `0b01` -> `+1`
//!   - `0b10` -> `0`
//!   - `0b11` -> `-1`
//!
//!   Under uniform random bytes this yields i.i.d. entries with `Pr[0] = 1/2`, `Pr[+1] = 1/4`,
//!   `Pr[-1] = 1/4`, so `E[Pi_{j,t}] = 0`, `E[Pi_{j,t}^2] = 1/2`, and
//!   `E[||Pi * y||_2^2] = 128 * ||y||_2^2`.
//!
//! # Byte-Table Lookup Inner Loop
//!
//! - In `project`, each 64-coefficient ring element `y[col]` is partitioned into 16 four-tuples.
//!   For each four-tuple `g in 0..16`, a 256-entry Four-Russians table `tables[g]: [i32; 256]`
//!   (16 KiB total per column, L1-resident) maps every possible stream byte `b` directly to
//!   `e0 * y[4g] + e1 * y[4g+1] + e2 * y[4g+2] + e3 * y[4g+3]`. The build cost is amortized across
//!   all 256 rows, reducing each row's 64-entry dot product to 16 table lookups and 16 additions
//!   with no branches or multiplications.
//! - In `row_as_ring_vector`, a compile-time `BYTE_ENTRIES: [[i8; 4]; 256]` lookup table decodes
//!   each 16-byte block to its four signed entries per byte in one indexing step.
//!
//! # Conjugation Identity
//!
//! In `R_q = Z_q[X]/(X^64 + 1)`, the constant term of a product `phi * y` is
//! `phi_0 * y_0 - sum_{k=1}^{63} phi_{64-k} * y_k`. Applying the automorphism `X -> X^{-1}`
//! (`phi_0 = pi_0`, `phi_{64-k} = -pi_k` for `k = 1..64`) to every 64-entry block of row `j`
//! produces `phi_j in R_q^N` satisfying `ct(<phi_j, y>) == (Pi * y)[j] mod q` identically.

use crate::decomp;
use crate::field::{F, P};
use crate::mac16::{RqNtt, RqNttAcc};
use crate::prg::{counter_block, Aes128Key, Aes256Key};
use crate::ring::{reduce_u128, Rq, D};
use crate::sumcheck_ext::Transcript;
use crate::xof::Shake256;
use crate::zk::{self, DiscreteGaussian, RejBound, ZkRng};
use std::thread;
use crate::clock::Instant;

/// Number of rows in the Johnson--Lindenstrauss projection matrix `Pi`.
pub const JL_ROWS: usize = 256;

/// Number of independent 256-row projection maps used per folding level.
pub const JL_MAPS: usize = 2;

/// Number of independent base-field constant-term lifts formed from the JL projections.
pub const JL_LIFTS: usize = 3;

/// Expected squared-norm scaling factor (`256 * E[entry^2] = 256 * 1/2 = 128`).
pub const JL_NORM_FACTOR: u128 = 128;

/// Number of streamed bytes per `(row, ring_col)` block: 64 coefficients at 2 bits each.
pub const BYTES_PER_RING: usize = D / 4;

const _: () = assert!(BYTES_PER_RING == 16);

/// Total streamed bytes per ring-element column across all 256 rows.
const BYTES_PER_COL: usize = JL_ROWS * BYTES_PER_RING;

/// Domain separation prefix for the AES-256-CTR projection matrix key derivation.
const JL_DOMAIN: &[u8] = b"zkdrk-jl-pi-v4";

/// Two-bit code to signed matrix entry mapping:
/// `0b00 -> 0`, `0b01 -> +1`, `0b10 -> 0`, `0b11 -> -1`.
pub const ENTRY_MAP: [i8; 4] = [0, 1, 0, -1];

/// Build the compile-time byte-to-four-entries decoding table.
const fn build_byte_entries() -> [[i8; 4]; 256] {
    let mut table = [[0i8; 4]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        table[byte] = [
            ENTRY_MAP[byte & 0b11],
            ENTRY_MAP[(byte >> 2) & 0b11],
            ENTRY_MAP[(byte >> 4) & 0b11],
            ENTRY_MAP[(byte >> 6) & 0b11],
        ];
        byte += 1;
    }
    table
}

/// Compile-time lookup table decoding any byte of the AES-CTR stream into four signed entries
/// in `{-1, 0, 1}` ordered from least-significant to most-significant 2-bit slot.
const BYTE_ENTRIES: [[i8; 4]; 256] = build_byte_entries();

/// Derive the 256-bit AES-CTR key for `(seed, nonce)`:
/// `SHAKE256("zkdrk-jl-pi-v4" || seed[0..32] || [nonce])[..32]`.
#[inline]
fn derive_jl_key(seed: &[u8; 32], nonce: u8) -> Aes256Key {
    let mut xof = Shake256::new();
    xof.absorb(JL_DOMAIN);
    xof.absorb(seed);
    xof.absorb(&[nonce]);
    let mut key_bytes = [0u8; 32];
    xof.squeeze(&mut key_bytes);
    Aes256Key::new(key_bytes)
}

/// Expand all `JL_ROWS = 256` row blocks (`4096` bytes) for ring-element column `col`
/// via AES-256-CTR using `counter_block(row, col, 0)` for `row in 0..256`.
#[inline]
fn fill_col_bytes(key: &Aes256Key, col: usize, buf: &mut [u8; BYTES_PER_COL]) {
    let col_u32 = u32::try_from(col).expect("JL column index exceeds u32::MAX");
    key.ctr_rows_bytes(0, col_u32, buf);
}

/// Expand the single 16-byte block (`64` entries) for `(row, col)` via AES-256-CTR
/// using `counter_block(row, col, 0)`.
#[inline]
fn row_col_bytes(key: &Aes256Key, row: usize, col: usize) -> [u8; BYTES_PER_RING] {
    let row_u32 = u32::try_from(row).expect("JL row index exceeds u32::MAX");
    let col_u32 = u32::try_from(col).expect("JL column index exceeds u32::MAX");
    key.encrypt_block(counter_block(row_u32, col_u32, 0))
}

/// Convert a signed unit `e in {-1, 0, 1}` to its canonical `F` element.
#[inline]
fn unit_to_f(e: i8) -> F {
    match e {
        1 => F::ONE,
        -1 => F(P - 1),
        _ => F::ZERO,
    }
}

/// Build the 256-entry Four-Russians byte lookup table for a four-tuple `(y0, y1, y2, y3)`.
///
/// For any byte `b` encoding entries `(e0, e1, e2, e3)` via `BYTE_ENTRIES[b]`,
/// `tab[b] = e0 * y0 + e1 * y1 + e2 * y2 + e3 * y3`.
/// Since `|y_i| <= 32768`, every entry satisfies `|tab[b]| <= 131_072` and summing 16 bytes
/// per ring element stays within `[-2_097_152, 2_097_152]`, never overflowing `i32`.
#[inline]
fn build_byte_table(y0: i16, y1: i16, y2: i16, y3: i16) -> [i32; 256] {
    let a = y0 as i32;
    let b = y1 as i32;
    let c = y2 as i32;
    let d = y3 as i32;

    // 2-bit mapping: 0b00 -> 0, 0b01 -> +1, 0b10 -> 0, 0b11 -> -1.
    let t0 = [0, a, 0, -a];
    let t1 = [0, b, 0, -b];
    let t2 = [0, c, 0, -c];
    let t3 = [0, d, 0, -d];

    let mut lo = [0i32; 16];
    for s1 in 0..4 {
        for s0 in 0..4 {
            lo[(s1 << 2) | s0] = t0[s0] + t1[s1];
        }
    }

    let mut hi = [0i32; 16];
    for s3 in 0..4 {
        for s2 in 0..4 {
            hi[(s3 << 2) | s2] = t2[s2] + t3[s3];
        }
    }

    let mut tab = [0i32; 256];
    for h in 0..16 {
        let hv = hi[h];
        let base = h << 4;
        for l in 0..16 {
            tab[base | l] = hv + lo[l];
        }
    }
    tab
}

/// Accumulate `Pi[:, col_lo..col_lo + y_slice.len()] * y_slice` into a fresh `[i64; 256]`.
fn project_column_range(key: &Aes256Key, col_lo: usize, y_slice: &[[i16; D]]) -> [i64; JL_ROWS] {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::vnni_allowed() {
        // SAFETY: AVX-512F + AVX-512VNNI support was verified above.
        return unsafe { project_column_range_avx512(key, col_lo, y_slice) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        let mut acc = [0i64; JL_ROWS];
        // SAFETY: AVX2 support was verified above.
        unsafe {
            project_maps_column_range_avx2_biased(
                std::slice::from_ref(key),
                col_lo,
                y_slice,
                &mut acc,
            )
        };
        return acc;
    }
    #[cfg(target_arch = "aarch64")]
    if dotprod_projection_enabled() {
        let mut acc = [0i64; JL_ROWS];
        project_columns_dotprod(key, col_lo, y_slice, &mut acc);
        return acc;
    }
    project_column_range_scalar(key, col_lo, y_slice)
}

fn project_column_range_scalar(key: &Aes256Key, col_lo: usize, y_slice: &[[i16; D]]) -> [i64; JL_ROWS] {
    let mut acc = [0i64; JL_ROWS];
    let mut buf = [0u8; BYTES_PER_COL];
    let mut tables = [[0i32; 256]; BYTES_PER_RING];

    for (offset, y_col) in y_slice.iter().enumerate() {
        for g in 0..BYTES_PER_RING {
            let k = g * 4;
            tables[g] = build_byte_table(y_col[k], y_col[k + 1], y_col[k + 2], y_col[k + 3]);
        }

        fill_col_bytes(key, col_lo + offset, &mut buf);

        for j in 0..JL_ROWS {
            let row_bytes = &buf[j * BYTES_PER_RING..(j + 1) * BYTES_PER_RING];
            let mut sum = 0i32;
            for g in 0..BYTES_PER_RING {
                sum += tables[g][row_bytes[g] as usize];
            }
            acc[j] += sum as i64;
        }
    }
    acc
}

/// Fused two-map column-range projection computing both `Pi_0 * y_slice` and `Pi_1 * y_slice`
/// in one pass over `y_slice` (sharing `y_col` loads / byte tables across both maps).
fn project_two_maps_column_range(
    keys: &[Aes256Key; JL_MAPS],
    col_lo: usize,
    y_slice: &[[i16; D]],
) -> [i64; JL_ZK_ROWS] {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::vnni_allowed() {
        // SAFETY: AVX-512F + AVX-512VNNI support was verified above.
        return unsafe { project_two_maps_column_range_avx512(keys, col_lo, y_slice) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        let mut out = [0i64; JL_ZK_ROWS];
        // SAFETY: AVX2 support was verified above.
        unsafe { project_maps_column_range_avx2_biased(keys, col_lo, y_slice, &mut out) };
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    if dotprod_projection_enabled() {
        let mut out = [0i64; JL_ZK_ROWS];
        let (out0, out1) = out.split_at_mut(JL_ROWS);
        project_columns_dotprod(&keys[0], col_lo, y_slice, out0.try_into().unwrap());
        project_columns_dotprod(&keys[1], col_lo, y_slice, out1.try_into().unwrap());
        return out;
    }
    project_two_maps_column_range_scalar(keys, col_lo, y_slice)
}

/// Whether the aarch64 signed-dot-product projection kernel is used (`dotprod` CPU feature).
#[cfg(target_arch = "aarch64")]
fn dotprod_projection_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

/// Columns projected together by the dot-product kernel (row accumulators stay in registers).
#[cfg(target_arch = "aarch64")]
const DOTPROD_TILE: usize = 8;

/// One witness column split into signed bytes, `y[4g + s] = 256 * hi[s][g] + lo[s][g]`.
#[cfg(target_arch = "aarch64")]
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct SplitColumn {
    hi: [[i8; BYTES_PER_RING]; 4],
    lo: [[i8; BYTES_PER_RING]; 4],
}

/// Split a column for the dot-product kernel, or `None` when a coefficient is too close to
/// `i16::MAX` for its high part to fit a signed byte (`y >= 0x7F80`).
#[cfg(target_arch = "aarch64")]
#[inline]
fn split_column(y: &[i16; D]) -> Option<SplitColumn> {
    let mut out = SplitColumn { hi: [[0i8; BYTES_PER_RING]; 4], lo: [[0i8; BYTES_PER_RING]; 4] };
    let mut too_large = false;
    for g in 0..BYTES_PER_RING {
        for s in 0..4 {
            let v = y[4 * g + s];
            let lo = v as i8;
            let hi = (v as i32 - lo as i32) >> 8;
            too_large |= hi > i8::MAX as i32;
            out.lo[s][g] = lo;
            out.hi[s][g] = hi as i8;
        }
    }
    if too_large {
        None
    } else {
        Some(out)
    }
}

/// Add `Pi[:, cols] * y` for one tile into `acc`: `bufs[t]` is the expanded column stream and
/// `ys[t]` the split witness column. Each row keeps two 4-lane `i32` accumulators (high and low
/// byte parts) over the tile; a lane grows by at most `4 * 128` per column.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn project_tile_dotprod(
    bufs: &[[u8; BYTES_PER_COL]],
    ys: &[SplitColumn],
    acc: &mut [i64; JL_ROWS],
) {
    use core::arch::aarch64::*;
    debug_assert!(bufs.len() == ys.len() && bufs.len() <= DOTPROD_TILE);
    const ENTRY_LUT: [i8; 16] = [0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let lut = vld1q_s8(ENTRY_LUT.as_ptr());
    let m3 = vdupq_n_u8(3);
    for j in 0..JL_ROWS {
        let mut ah = vdupq_n_s32(0);
        let mut al = vdupq_n_s32(0);
        for (buf, y) in bufs.iter().zip(ys.iter()) {
            let b = vld1q_u8(buf.as_ptr().add(j * BYTES_PER_RING));
            let e0 = vqtbl1q_s8(lut, vandq_u8(b, m3));
            let e1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b), m3));
            let e2 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b), m3));
            let e3 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b));
            ah = sdot(ah, e0, vld1q_s8(y.hi[0].as_ptr()));
            al = sdot(al, e0, vld1q_s8(y.lo[0].as_ptr()));
            ah = sdot(ah, e1, vld1q_s8(y.hi[1].as_ptr()));
            al = sdot(al, e1, vld1q_s8(y.lo[1].as_ptr()));
            ah = sdot(ah, e2, vld1q_s8(y.hi[2].as_ptr()));
            al = sdot(al, e2, vld1q_s8(y.lo[2].as_ptr()));
            ah = sdot(ah, e3, vld1q_s8(y.hi[3].as_ptr()));
            al = sdot(al, e3, vld1q_s8(y.lo[3].as_ptr()));
        }
        let v = vaddq_s32(vshlq_n_s32::<8>(ah), al);
        *acc.get_unchecked_mut(j) += vaddlvq_s32(v);
    }
}

/// `acc + sum of four signed byte products per 32-bit lane` (the `SDOT` instruction).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn sdot(
    acc: core::arch::aarch64::int32x4_t,
    a: core::arch::aarch64::int8x16_t,
    b: core::arch::aarch64::int8x16_t,
) -> core::arch::aarch64::int32x4_t {
    let mut r = acc;
    core::arch::asm!(
        "sdot {r:v}.4s, {a:v}.16b, {b:v}.16b",
        r = inout(vreg) r,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack),
    );
    r
}

/// Add `Pi[:, col_lo..col_lo + y_slice.len()] * y_slice` into `acc` with the dot-product kernel.
#[cfg(target_arch = "aarch64")]
fn project_columns_dotprod(
    key: &Aes256Key,
    col_lo: usize,
    y_slice: &[[i16; D]],
    acc: &mut [i64; JL_ROWS],
) {
    let mut bufs = [[0u8; BYTES_PER_COL]; DOTPROD_TILE];
    let mut ys =
        [SplitColumn { hi: [[0i8; BYTES_PER_RING]; 4], lo: [[0i8; BYTES_PER_RING]; 4] }; DOTPROD_TILE];
    let mut filled = 0usize;
    for (offset, y_col) in y_slice.iter().enumerate() {
        let col = col_lo + offset;
        match split_column(y_col) {
            Some(split) => {
                ys[filled] = split;
                fill_col_bytes(key, col, &mut bufs[filled]);
                filled += 1;
                if filled == DOTPROD_TILE {
                    // SAFETY: `dotprod_projection_enabled()` verified the `dotprod` feature.
                    unsafe { project_tile_dotprod(&bufs, &ys, acc) };
                    filled = 0;
                }
            }
            None => {
                let part = project_column_range_scalar(key, col, core::slice::from_ref(y_col));
                for (a, p) in acc.iter_mut().zip(part.iter()) {
                    *a += *p;
                }
            }
        }
    }
    if filled > 0 {
        // SAFETY: as above.
        unsafe { project_tile_dotprod(&bufs[..filled], &ys[..filled], acc) };
    }
}

fn project_two_maps_column_range_scalar(
    keys: &[Aes256Key; JL_MAPS],
    col_lo: usize,
    y_slice: &[[i16; D]],
) -> [i64; JL_ZK_ROWS] {
    let mut out = [0i64; JL_ZK_ROWS];
    let mut buf = [0u8; BYTES_PER_COL];
    let mut tables = [[0i32; 256]; BYTES_PER_RING];

    for (offset, y_col) in y_slice.iter().enumerate() {
        for g in 0..BYTES_PER_RING {
            let k = g * 4;
            tables[g] = build_byte_table(y_col[k], y_col[k + 1], y_col[k + 2], y_col[k + 3]);
        }
        let col = col_lo + offset;
        for iota in 0..JL_MAPS {
            fill_col_bytes(&keys[iota], col, &mut buf);
            let dst = &mut out[iota * JL_ROWS..(iota + 1) * JL_ROWS];
            for j in 0..JL_ROWS {
                let row_bytes = &buf[j * BYTES_PER_RING..(j + 1) * BYTES_PER_RING];
                let mut sum = 0i32;
                for g in 0..BYTES_PER_RING {
                    sum += tables[g][row_bytes[g] as usize];
                }
                dst[j] += sum as i64;
            }
        }
    }
    out
}

/// Compile-time 16-entry LUT mapping each 4-bit nibble `c0 | (c1 << 2)` to packed signed
/// `(ENTRY_MAP[c0] as i16, ENTRY_MAP[c1] as i16)` in a 32-bit word for `vpdpwssd`.
#[cfg(target_arch = "x86_64")]
const fn build_nibble_i16x2_lut() -> [i32; 16] {
    let mut lut = [0i32; 16];
    let mut nib = 0usize;
    while nib < 16 {
        let e0 = ENTRY_MAP[nib & 3] as i16;
        let e1 = ENTRY_MAP[(nib >> 2) & 3] as i16;
        lut[nib] = (((e0 as u16) as u32) | (((e1 as u16) as u32) << 16)) as i32;
        nib += 1;
    }
    lut
}

#[cfg(target_arch = "x86_64")]
const NIBBLE_I16X2_LUT: [i32; 16] = build_nibble_i16x2_lut();

#[cfg(target_arch = "x86_64")]
const TRANSPOSE_W0_W1: [i32; 16] = [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29];

#[cfg(target_arch = "x86_64")]
const TRANSPOSE_W2_W3: [i32; 16] = [2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31];

/// Accumulate all `JL_ROWS = 256` dot products of one expanded column block `buf` with `y_pairs`
/// (`32` packed `(y[2c], y[2c+1])` words) into `acc_i64` using AVX-512 `vpermd` + `vpdpwssd`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni")]
#[inline]
unsafe fn accumulate_col_buf_avx512(
    buf: &[u8; BYTES_PER_COL],
    y_pairs: &[i32; D / 2],
    acc_i64: &mut [i64; JL_ROWS],
) {
    use core::arch::x86_64::*;

    let lut = _mm512_loadu_si512(NIBBLE_I16X2_LUT.as_ptr() as *const __m512i);
    let idx_w01 = _mm512_loadu_si512(TRANSPOSE_W0_W1.as_ptr() as *const __m512i);
    let idx_w23 = _mm512_loadu_si512(TRANSPOSE_W2_W3.as_ptr() as *const __m512i);

    let y_bcast: [__m512i; 32] = std::array::from_fn(|c| _mm512_set1_epi32(y_pairs[c]));

    let ptr = buf.as_ptr();
    let dst_ptr = acc_i64.as_mut_ptr();

    for grp in 0..(JL_ROWS / 16) {
        let base_ptr = ptr.add(grp * 256);
        let z0 = _mm512_loadu_si512(base_ptr as *const __m512i);
        let z1 = _mm512_loadu_si512(base_ptr.add(64) as *const __m512i);
        let z2 = _mm512_loadu_si512(base_ptr.add(128) as *const __m512i);
        let z3 = _mm512_loadu_si512(base_ptr.add(192) as *const __m512i);

        let a0 = _mm512_permutex2var_epi32(z0, idx_w01, z1);
        let a1 = _mm512_permutex2var_epi32(z0, idx_w23, z1);
        let b0 = _mm512_permutex2var_epi32(z2, idx_w01, z3);
        let b1 = _mm512_permutex2var_epi32(z2, idx_w23, z3);

        let col_w = [
            _mm512_shuffle_i32x4::<0x44>(a0, b0),
            _mm512_shuffle_i32x4::<0xEE>(a0, b0),
            _mm512_shuffle_i32x4::<0x44>(a1, b1),
            _mm512_shuffle_i32x4::<0xEE>(a1, b1),
        ];

        let mut s = _mm512_setzero_si512();
        for w_idx in 0..4 {
            let cw = col_w[w_idx];
            let base_c = w_idx * 8;
            // `vpermd` masks each 32-bit index lane to its low 4 bits in hardware.
            s = _mm512_dpwssd_epi32(s, _mm512_permutexvar_epi32(cw, lut), y_bcast[base_c]);
            s = _mm512_dpwssd_epi32(
                s,
                _mm512_permutexvar_epi32(_mm512_srli_epi32::<4>(cw), lut),
                y_bcast[base_c + 1],
            );
            s = _mm512_dpwssd_epi32(
                s,
                _mm512_permutexvar_epi32(_mm512_srli_epi32::<8>(cw), lut),
                y_bcast[base_c + 2],
            );
            s = _mm512_dpwssd_epi32(
                s,
                _mm512_permutexvar_epi32(_mm512_srli_epi32::<12>(cw), lut),
                y_bcast[base_c + 3],
            );
            s = _mm512_dpwssd_epi32(
                s,
                _mm512_permutexvar_epi32(_mm512_srli_epi32::<16>(cw), lut),
                y_bcast[base_c + 4],
            );
            s = _mm512_dpwssd_epi32(
                s,
                _mm512_permutexvar_epi32(_mm512_srli_epi32::<20>(cw), lut),
                y_bcast[base_c + 5],
            );
            s = _mm512_dpwssd_epi32(
                s,
                _mm512_permutexvar_epi32(_mm512_srli_epi32::<24>(cw), lut),
                y_bcast[base_c + 6],
            );
            s = _mm512_dpwssd_epi32(
                s,
                _mm512_permutexvar_epi32(_mm512_srli_epi32::<28>(cw), lut),
                y_bcast[base_c + 7],
            );
        }

        // Sign-extend 16 i32 lanes into two 8xi64 vectors and add into `acc_i64`.
        let lo8 = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(s));
        let hi8 = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(s));
        let d_lo = dst_ptr.add(grp * 16) as *mut __m512i;
        let d_hi = dst_ptr.add(grp * 16 + 8) as *mut __m512i;
        _mm512_storeu_si512(d_lo, _mm512_add_epi64(_mm512_loadu_si512(d_lo), lo8));
        _mm512_storeu_si512(d_hi, _mm512_add_epi64(_mm512_loadu_si512(d_hi), hi8));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn project_column_range_avx512(
    key: &Aes256Key,
    col_lo: usize,
    y_slice: &[[i16; D]],
) -> [i64; JL_ROWS] {
    let mut acc = [0i64; JL_ROWS];
    let mut buf = [0u8; BYTES_PER_COL];
    for (offset, y_col) in y_slice.iter().enumerate() {
        let mut y_pairs = [0i32; D / 2];
        for c in 0..(D / 2) {
            y_pairs[c] =
                (((y_col[2 * c] as u16) as u32) | (((y_col[2 * c + 1] as u16) as u32) << 16)) as i32;
        }
        fill_col_bytes(key, col_lo + offset, &mut buf);
        accumulate_col_buf_avx512(&buf, &y_pairs, &mut acc);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn project_two_maps_column_range_avx512(
    keys: &[Aes256Key; JL_MAPS],
    col_lo: usize,
    y_slice: &[[i16; D]],
) -> [i64; JL_ZK_ROWS] {
    let mut acc0 = [0i64; JL_ROWS];
    let mut acc1 = [0i64; JL_ROWS];
    let mut buf = [0u8; BYTES_PER_COL];
    for (offset, y_col) in y_slice.iter().enumerate() {
        let mut y_pairs = [0i32; D / 2];
        for c in 0..(D / 2) {
            y_pairs[c] =
                (((y_col[2 * c] as u16) as u32) | (((y_col[2 * c + 1] as u16) as u32) << 16)) as i32;
        }
        let col = col_lo + offset;
        fill_col_bytes(&keys[0], col, &mut buf);
        accumulate_col_buf_avx512(&buf, &y_pairs, &mut acc0);
        fill_col_bytes(&keys[1], col, &mut buf);
        accumulate_col_buf_avx512(&buf, &y_pairs, &mut acc1);
    }
    let mut out = [0i64; JL_ZK_ROWS];
    out[..JL_ROWS].copy_from_slice(&acc0);
    out[JL_ROWS..].copy_from_slice(&acc1);
    out
}

/// 16-byte LUT (replicated across both 128-bit lanes) mapping a 4-bit nibble `c0 | (c1 << 2)` to
/// `ENTRY_MAP[c0]` (`i8` in `{-1, 0, 1}`).
#[cfg(target_arch = "x86_64")]
const NIBBLE_E0_I8_LUT: [i8; 32] = [
    0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1,
    0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1,
];

/// 16-byte LUT (replicated across both 128-bit lanes) mapping a 4-bit nibble `c0 | (c1 << 2)` to
/// `ENTRY_MAP[c1]` (`i8` in `{-1, 0, 1}`).
#[cfg(target_arch = "x86_64")]
const NIBBLE_E1_I8_LUT: [i8; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, -1, -1, -1, -1,
    0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, -1, -1, -1, -1,
];

/// Pre-deinterleaved `(lo8: u8, hi8: i8)` representation of one `y_col: [i16; 64]` column for
/// AVX2 `vpmaddubsw` + `vpmaddwd` projection:
/// `y[k] = (lo[k] as i32) + 256 * (hi[k] as i32)` holds identically for all `i16`, including
/// `i16::MIN` and `i16::MAX`.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct Avx2SplitY {
    ylo: [[u8; 32]; 4],
    yhi: [[u8; 32]; 4],
    bias_hi: i32,
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn pack_y_avx2(y_col: &[i16; D]) -> Avx2SplitY {
    let mut ylo = [[0u8; 32]; 4];
    let mut yhi = [[0u8; 32]; 4];
    let mut sum_hi = 0i32;
    for g in 0..BYTES_PER_RING {
        let base = g * 4;
        for s in 0..4 {
            let v = y_col[base + s];
            let lo = (v as u16 & 0xff) as u8;
            let hi = (v >> 8) as i8;
            ylo[s][g] = lo;
            ylo[s][16 + g] = lo;
            yhi[s][g] = hi as u8;
            yhi[s][16 + g] = hi as u8;
            sum_hi += hi as i32;
        }
    }
    Avx2SplitY { ylo, yhi, bias_hi: sum_hi << 8 }
}

/// Accumulate all `JL_ROWS = 256` dot products of one expanded 4 KiB column buffer `buf` with a
/// split `y_col` into `acc_i64` using AVX2 `vpshufb` + `vpmaddubsw` + `vpmaddwd` (no AVX-512).
///
/// Each 256-bit `vpmaddubsw` processes two rows in parallel (one per 128-bit lane) with zero
/// cross-lane shuffles in the inner loop. Per-lane `i16` sums stay within `[-2048, +2040]` and
/// row `i32` sums stay within `[-4_210_624, +4_177_856]`, avoiding saturation or overflow for all
/// `i16` inputs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn accumulate_col_buf_avx2(
    buf: &[u8; BYTES_PER_COL],
    y: &Avx2SplitY,
    acc_i64: &mut [i64; JL_ROWS],
) {
    use core::arch::x86_64::*;

    let lut0 = _mm256_loadu_si256(NIBBLE_E0_I8_LUT.as_ptr() as *const __m256i);
    let lut1 = _mm256_loadu_si256(NIBBLE_E1_I8_LUT.as_ptr() as *const __m256i);
    let m0f = _mm256_set1_epi8(0x0f);
    let one8 = _mm256_set1_epi8(1);
    let one16 = _mm256_set1_epi16(1);
    let c256 = _mm256_set1_epi16(256);
    let v_bias = _mm_set1_epi32(y.bias_hi);

    let ylo0 = _mm256_load_si256(y.ylo[0].as_ptr() as *const __m256i);
    let ylo1 = _mm256_load_si256(y.ylo[1].as_ptr() as *const __m256i);
    let ylo2 = _mm256_load_si256(y.ylo[2].as_ptr() as *const __m256i);
    let ylo3 = _mm256_load_si256(y.ylo[3].as_ptr() as *const __m256i);

    let yhi_ptr0 = y.yhi[0].as_ptr() as *const __m256i;
    let yhi_ptr1 = y.yhi[1].as_ptr() as *const __m256i;
    let yhi_ptr2 = y.yhi[2].as_ptr() as *const __m256i;
    let yhi_ptr3 = y.yhi[3].as_ptr() as *const __m256i;

    let ptr = buf.as_ptr();
    let dst_ptr = acc_i64.as_mut_ptr();

    for grp in 0..(JL_ROWS / 4) {
        let base_ptr = ptr.add(grp * 64);

        // First pair of rows (4*grp, 4*grp + 1).
        let raw0 = _mm256_loadu_si256(base_ptr as *const __m256i);
        let lo0 = _mm256_and_si256(raw0, m0f);
        let e0 = _mm256_shuffle_epi8(lut0, lo0);
        let mut s_lo = _mm256_maddubs_epi16(ylo0, e0);
        let mut s_hi = _mm256_maddubs_epi16(_mm256_add_epi8(e0, one8), _mm256_load_si256(yhi_ptr0));

        let e1 = _mm256_shuffle_epi8(lut1, lo0);
        s_lo = _mm256_add_epi16(s_lo, _mm256_maddubs_epi16(ylo1, e1));
        s_hi = _mm256_add_epi16(
            s_hi,
            _mm256_maddubs_epi16(_mm256_add_epi8(e1, one8), _mm256_load_si256(yhi_ptr1)),
        );

        let hi0 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw0), m0f);
        let e2 = _mm256_shuffle_epi8(lut0, hi0);
        s_lo = _mm256_add_epi16(s_lo, _mm256_maddubs_epi16(ylo2, e2));
        s_hi = _mm256_add_epi16(
            s_hi,
            _mm256_maddubs_epi16(_mm256_add_epi8(e2, one8), _mm256_load_si256(yhi_ptr2)),
        );

        let e3 = _mm256_shuffle_epi8(lut1, hi0);
        s_lo = _mm256_add_epi16(s_lo, _mm256_maddubs_epi16(ylo3, e3));
        s_hi = _mm256_add_epi16(
            s_hi,
            _mm256_maddubs_epi16(_mm256_add_epi8(e3, one8), _mm256_load_si256(yhi_ptr3)),
        );

        let t01 = _mm256_add_epi32(
            _mm256_madd_epi16(s_lo, one16),
            _mm256_madd_epi16(s_hi, c256),
        );

        // Second pair of rows (4*grp + 2, 4*grp + 3).
        let raw1 = _mm256_loadu_si256(base_ptr.add(32) as *const __m256i);
        let lo1 = _mm256_and_si256(raw1, m0f);
        let e0 = _mm256_shuffle_epi8(lut0, lo1);
        let mut s_lo = _mm256_maddubs_epi16(ylo0, e0);
        let mut s_hi = _mm256_maddubs_epi16(_mm256_add_epi8(e0, one8), _mm256_load_si256(yhi_ptr0));

        let e1 = _mm256_shuffle_epi8(lut1, lo1);
        s_lo = _mm256_add_epi16(s_lo, _mm256_maddubs_epi16(ylo1, e1));
        s_hi = _mm256_add_epi16(
            s_hi,
            _mm256_maddubs_epi16(_mm256_add_epi8(e1, one8), _mm256_load_si256(yhi_ptr1)),
        );

        let hi1 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw1), m0f);
        let e2 = _mm256_shuffle_epi8(lut0, hi1);
        s_lo = _mm256_add_epi16(s_lo, _mm256_maddubs_epi16(ylo2, e2));
        s_hi = _mm256_add_epi16(
            s_hi,
            _mm256_maddubs_epi16(_mm256_add_epi8(e2, one8), _mm256_load_si256(yhi_ptr2)),
        );

        let e3 = _mm256_shuffle_epi8(lut1, hi1);
        s_lo = _mm256_add_epi16(s_lo, _mm256_maddubs_epi16(ylo3, e3));
        s_hi = _mm256_add_epi16(
            s_hi,
            _mm256_maddubs_epi16(_mm256_add_epi8(e3, one8), _mm256_load_si256(yhi_ptr3)),
        );

        let t23 = _mm256_add_epi32(
            _mm256_madd_epi16(s_lo, one16),
            _mm256_madd_epi16(s_hi, c256),
        );

        // Horizontal reduction of 4 rows into [r0, r1, r2, r3] (each still shifted by +bias_hi).
        let h0 = _mm256_hadd_epi32(t01, t23);
        let h1 = _mm256_hadd_epi32(h0, h0);
        let lo_pair = _mm256_castsi256_si128(h1);
        let hi_pair = _mm256_extracti128_si256::<1>(h1);
        let sums = _mm_sub_epi32(_mm_unpacklo_epi32(lo_pair, hi_pair), v_bias);

        let d = _mm256_cvtepi32_epi64(sums);
        let dst = dst_ptr.add(grp * 4) as *mut __m256i;
        _mm256_storeu_si256(dst, _mm256_add_epi64(_mm256_loadu_si256(dst), d));
    }
}

/// 16-byte LUT (replicated across both 128-bit lanes) mapping a 4-bit nibble `c0 | (c1 << 2)` to
/// `ENTRY_MAP[c0] + 1` (`u8` in `{0, 1, 2}`).
#[cfg(target_arch = "x86_64")]
const NIBBLE_E0_P1_LUT: [u8; 32] = [
    1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0,
    1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0,
];

/// 16-byte LUT (replicated across both 128-bit lanes) mapping a 4-bit nibble `c0 | (c1 << 2)` to
/// `ENTRY_MAP[c1] + 1` (`u8` in `{0, 1, 2}`).
#[cfg(target_arch = "x86_64")]
const NIBBLE_E1_P1_LUT: [u8; 32] = [
    1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0,
];

/// Signed byte planes of one `y_col: [i16; 64]` for the biased-entry AVX2 kernel:
/// `y[k] = yl[k] + 256 * yh[k]` with `yl[k]` the low byte read as `i8` and `yh[k]` in
/// `[-128, 127]` (the split exists for every `y < 32_640`). With biased entries `e + 1` in
/// `{0, 1, 2}`, `sum_k e_k y_k = sum_k (e_k + 1) y_k - sum_k y_k`.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct Avx2BiasedY {
    yl: [[i8; 32]; 4],
    yh: [[i8; 32]; 4],
    /// `sum_k y_k`, the bias removed from every row sum.
    sum: i64,
    /// Whether some `yh[k]` is non-zero (otherwise the high plane is skipped).
    has_hi: bool,
}

/// Split `y_col` as in [`Avx2BiasedY`], or `None` when a coefficient is `>= 32_640` (its high
/// byte would be `128`).
#[cfg(target_arch = "x86_64")]
#[inline]
fn pack_y_avx2_biased(y_col: &[i16; D]) -> Option<Avx2BiasedY> {
    let mut out = Avx2BiasedY { yl: [[0; 32]; 4], yh: [[0; 32]; 4], sum: 0, has_hi: false };
    for g in 0..BYTES_PER_RING {
        for s in 0..4 {
            let v = y_col[4 * g + s] as i32;
            let lo = v as i8;
            let hi = (v - lo as i32) >> 8;
            if hi > i8::MAX as i32 {
                return None;
            }
            out.yl[s][g] = lo;
            out.yl[s][16 + g] = lo;
            out.yh[s][g] = hi as i8;
            out.yh[s][16 + g] = hi as i8;
            out.sum += v as i64;
            out.has_hi |= hi != 0;
        }
    }
    Some(out)
}

/// Columns accumulated into the `i32` row lanes of [`accumulate_col_buf_avx2_biased`] between two
/// flushes: one column adds at most `16 * 2 * 2^15 = 2^20` to a lane, so `1024` columns stay
/// below `2^30`.
#[cfg(target_arch = "x86_64")]
const JL_ACC32_FLUSH_COLS: usize = 1024;

/// Per-map `i32` row lanes: entry `p` holds four partial sums of row `2p` (lanes `0..4`) and of
/// row `2p + 1` (lanes `4..8`).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct JlAcc32([[i32; 8]; JL_ROWS / 2]);

#[cfg(target_arch = "x86_64")]
impl JlAcc32 {
    const ZERO: Self = Self([[0; 8]; JL_ROWS / 2]);

    /// Add the row sums to `acc_i64` and clear the lanes.
    #[inline]
    fn flush_into(&mut self, acc_i64: &mut [i64]) {
        for (p, lanes) in self.0.iter_mut().enumerate() {
            let a: i64 = lanes[..4].iter().map(|&v| v as i64).sum();
            let b: i64 = lanes[4..].iter().map(|&v| v as i64).sum();
            acc_i64[2 * p] += a;
            acc_i64[2 * p + 1] += b;
            *lanes = [0; 8];
        }
    }
}

/// Add the biased dot products `sum_k (e_{j,k} + 1) y_k` of all `JL_ROWS = 256` rows of one
/// expanded column `buf` to the `i32` lanes `acc`, two rows per 256-bit vector.
///
/// The LUTs give the biased entries directly, so the low and high byte planes share one
/// `vpshufb` per slot and need no bias correction per row; rows are reduced only when `acc` is
/// flushed. Per-lane `i16` sums of one plane stay within `[-2048, 2032]` (`vpmaddubsw` never
/// saturates: each pair is at most `2 * 2 * 128`), and the `i32` lanes follow
/// [`JL_ACC32_FLUSH_COLS`]. `HI = false` skips the high plane when all `yh` are zero.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn accumulate_col_buf_avx2_biased<const HI: bool>(
    buf: &[u8; BYTES_PER_COL],
    y: &Avx2BiasedY,
    acc: &mut JlAcc32,
) {
    accumulate_pairs_avx2_biased::<HI>(buf.as_ptr(), 0, JL_ROWS / 2, y, acc);
}

/// Row pairs `pair_lo..pair_lo + n_pairs` of [`accumulate_col_buf_avx2_biased`], reading the
/// `32 * n_pairs` stream bytes of those rows from `src`.
///
/// # Safety
/// AVX2 must be available and `src` valid for `32 * n_pairs` bytes; `pair_lo + n_pairs` must
/// not exceed `JL_ROWS / 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn accumulate_pairs_avx2_biased<const HI: bool>(
    src: *const u8,
    pair_lo: usize,
    n_pairs: usize,
    y: &Avx2BiasedY,
    acc: &mut JlAcc32,
) {
    use core::arch::x86_64::*;
    debug_assert!(pair_lo + n_pairs <= JL_ROWS / 2);

    let lut0 = _mm256_loadu_si256(NIBBLE_E0_P1_LUT.as_ptr() as *const __m256i);
    let lut1 = _mm256_loadu_si256(NIBBLE_E1_P1_LUT.as_ptr() as *const __m256i);
    let m0f = _mm256_set1_epi8(0x0f);
    let one16 = _mm256_set1_epi16(1);
    let c256 = _mm256_set1_epi16(256);
    let yl: [__m256i; 4] =
        std::array::from_fn(|s| _mm256_load_si256(y.yl[s].as_ptr() as *const __m256i));
    let yh_ptr: [*const __m256i; 4] = std::array::from_fn(|s| y.yh[s].as_ptr() as *const __m256i);

    let dst = acc.0.as_mut_ptr().add(pair_lo) as *mut __m256i;
    for p in 0..n_pairs {
        // Rows 2 (pair_lo + p) (low 128-bit lane) and 2 (pair_lo + p) + 1 (high lane).
        let raw = _mm256_loadu_si256(src.add(32 * p) as *const __m256i);
        let lo = _mm256_and_si256(raw, m0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), m0f);
        let e = [
            _mm256_shuffle_epi8(lut0, lo),
            _mm256_shuffle_epi8(lut1, lo),
            _mm256_shuffle_epi8(lut0, hi),
            _mm256_shuffle_epi8(lut1, hi),
        ];
        let s_lo = _mm256_add_epi16(
            _mm256_add_epi16(_mm256_maddubs_epi16(e[0], yl[0]), _mm256_maddubs_epi16(e[1], yl[1])),
            _mm256_add_epi16(_mm256_maddubs_epi16(e[2], yl[2]), _mm256_maddubs_epi16(e[3], yl[3])),
        );
        let mut t = _mm256_madd_epi16(s_lo, one16);
        if HI {
            let s_hi = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_maddubs_epi16(e[0], _mm256_load_si256(yh_ptr[0])),
                    _mm256_maddubs_epi16(e[1], _mm256_load_si256(yh_ptr[1])),
                ),
                _mm256_add_epi16(
                    _mm256_maddubs_epi16(e[2], _mm256_load_si256(yh_ptr[2])),
                    _mm256_maddubs_epi16(e[3], _mm256_load_si256(yh_ptr[3])),
                ),
            );
            t = _mm256_add_epi32(t, _mm256_madd_epi16(s_hi, c256));
        }
        let d = dst.add(p);
        _mm256_store_si256(d, _mm256_add_epi32(_mm256_load_si256(d), t));
    }
}

/// Rows per interleaved chunk of [`accumulate_col_fused_vaes256`] (eight 256-bit AES states).
#[cfg(target_arch = "x86_64")]
const JL_FUSED_CHUNK_ROWS: usize = 16;

/// Encrypt the 16 counter blocks `(row_base + 0..16, col, 0)` with 256-bit VAES and store the
/// 256 ciphertext bytes at `dst`, with the same state layout as the 16-row VAES-256 CTR kernel
/// of `prg` (state `i` holds rows `row_base + 2i` and `row_base + 2i + 1`).
///
/// # Safety
/// AVX2, VAES and AES-NI must be available; `dst` must be valid for 256 bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes,aes")]
#[inline]
unsafe fn ctr_16_rows_vaes256_inline(rk: &[[u8; 16]; 15], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;
    let c = col as i32;
    let r0 = row_base as i32;
    let r1 = row_base.wrapping_add(1) as i32;
    let c0 = _mm256_set_epi32(0, 0, c, r1, 0, 0, c, r0);
    let step2 = _mm256_set_epi32(0, 0, 0, 2, 0, 0, 0, 2);
    let k0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut st = [_mm256_setzero_si256(); 8];
    let mut ctr = c0;
    for s in st.iter_mut() {
        *s = _mm256_xor_si256(ctr, k0);
        ctr = _mm256_add_epi32(ctr, step2);
    }
    for round_key in &rk[1..14] {
        let kr = _mm256_broadcastsi128_si256(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        for s in st.iter_mut() {
            *s = _mm256_aesenc_epi128(*s, kr);
        }
    }
    let k14 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[14].as_ptr() as *const __m128i));
    for (i, s) in st.iter().enumerate() {
        _mm256_storeu_si256(dst.add(32 * i) as *mut __m256i, _mm256_aesenclast_epi128(*s, k14));
    }
}

/// [`accumulate_col_buf_avx2_biased`] for column `col` of the map with round keys `rk`, with
/// the stream generated chunk by chunk: the AES rounds of chunk `k + 1` are issued before the
/// dot products of chunk `k`, which are independent of them, through a two-chunk L1 buffer.
///
/// # Safety
/// AVX2, VAES and AES-NI must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes,aes")]
unsafe fn accumulate_col_fused_vaes256<const HI: bool>(
    rk: &[[u8; 16]; 15],
    col: u32,
    y: &Avx2BiasedY,
    acc: &mut JlAcc32,
) {
    #[repr(C, align(64))]
    struct ChunkBuf([[u8; JL_FUSED_CHUNK_ROWS * BYTES_PER_RING]; 2]);
    const CHUNKS: usize = JL_ROWS / JL_FUSED_CHUNK_ROWS;
    const PAIRS: usize = JL_FUSED_CHUNK_ROWS / 2;
    let mut cbuf = ChunkBuf([[0u8; JL_FUSED_CHUNK_ROWS * BYTES_PER_RING]; 2]);
    ctr_16_rows_vaes256_inline(rk, 0, col, cbuf.0[0].as_mut_ptr());
    for k in 0..CHUNKS {
        if k + 1 < CHUNKS {
            let row_base = ((k + 1) * JL_FUSED_CHUNK_ROWS) as u32;
            ctr_16_rows_vaes256_inline(rk, row_base, col, cbuf.0[(k + 1) & 1].as_mut_ptr());
        }
        accumulate_pairs_avx2_biased::<HI>(cbuf.0[k & 1].as_ptr(), k * PAIRS, PAIRS, y, acc);
    }
}

/// Add `Pi_i[:, col_lo..col_lo + y_slice.len()] * y_slice` for every key `keys[i]` (at most
/// `JL_MAPS`) to `out[i * JL_ROWS..(i + 1) * JL_ROWS]` through
/// [`accumulate_col_buf_avx2_biased`]; columns without a byte split use
/// [`accumulate_col_buf_avx2`]. The sums are exact, so the result equals every other kernel's.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn project_maps_column_range_avx2_biased(
    keys: &[Aes256Key],
    col_lo: usize,
    y_slice: &[[i16; D]],
    out: &mut [i64],
) {
    project_maps_column_range_avx2_biased_with(
        keys,
        col_lo,
        y_slice,
        out,
        Aes256Key::vaes256_ctr_available(),
    );
}

/// [`project_maps_column_range_avx2_biased`] with an explicit choice of the stream generation
/// (`fused`: [`accumulate_col_fused_vaes256`], which needs 256-bit VAES; otherwise whole-column
/// fills).
///
/// # Safety
/// AVX2 must be available, and 256-bit VAES with AES-NI as well when `fused` is set.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn project_maps_column_range_avx2_biased_with(
    keys: &[Aes256Key],
    col_lo: usize,
    y_slice: &[[i16; D]],
    out: &mut [i64],
    fused: bool,
) {
    let maps = keys.len();
    assert!(maps <= JL_MAPS && out.len() == maps * JL_ROWS);
    let mut acc32 = [JlAcc32::ZERO; JL_MAPS];
    let mut buf = [0u8; BYTES_PER_COL];
    let mut bias = 0i64;
    let mut pending = 0usize;
    for (offset, y_col) in y_slice.iter().enumerate() {
        let col = col_lo + offset;
        match pack_y_avx2_biased(y_col) {
            Some(ys) => {
                bias += ys.sum;
                for (key, acc) in keys.iter().zip(acc32.iter_mut()) {
                    if fused {
                        let col_u32 = u32::try_from(col).expect("JL column index exceeds u32::MAX");
                        // SAFETY: the caller guarantees VAES-256 and AES-NI when `fused` is set.
                        unsafe {
                            if ys.has_hi {
                                accumulate_col_fused_vaes256::<true>(key.round_keys(), col_u32, &ys, acc);
                            } else {
                                accumulate_col_fused_vaes256::<false>(key.round_keys(), col_u32, &ys, acc);
                            }
                        }
                        continue;
                    }
                    fill_col_bytes(key, col, &mut buf);
                    if ys.has_hi {
                        accumulate_col_buf_avx2_biased::<true>(&buf, &ys, acc);
                    } else {
                        accumulate_col_buf_avx2_biased::<false>(&buf, &ys, acc);
                    }
                }
                pending += 1;
                if pending == JL_ACC32_FLUSH_COLS {
                    for (acc, dst) in acc32.iter_mut().zip(out.as_chunks_mut::<JL_ROWS>().0.iter_mut()) {
                        acc.flush_into(dst);
                    }
                    pending = 0;
                }
            }
            None => {
                let ys = pack_y_avx2(y_col);
                for (key, dst) in keys.iter().zip(out.as_chunks_mut::<JL_ROWS>().0.iter_mut()) {
                    fill_col_bytes(key, col, &mut buf);
                    accumulate_col_buf_avx2(&buf, &ys, dst);
                }
            }
        }
    }
    for (acc, dst) in acc32.iter_mut().zip(out.as_chunks_mut::<JL_ROWS>().0.iter_mut()) {
        acc.flush_into(dst);
        for v in dst.iter_mut() {
            *v -= bias;
        }
    }
}

fn default_threads() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Compute the integer Johnson--Lindenstrauss projection `p = Pi * y in Z^256`,
/// parallelized over column ranges using `std::thread::scope`.
pub fn project(seed: &[u8; 32], nonce: u8, y: &[[i16; D]]) -> [i64; JL_ROWS] {
    project_with_threads(seed, nonce, y, default_threads())
}

/// Compute `p = Pi * y in Z^256` using at most `threads` worker threads over disjoint column
/// ranges. Because integer addition over `i64` is associative and exact, the result is
/// bit-identical for every thread count `>= 1`.
pub fn project_with_threads(
    seed: &[u8; 32],
    nonce: u8,
    y: &[[i16; D]],
    threads: usize,
) -> [i64; JL_ROWS] {
    if y.is_empty() {
        return [0i64; JL_ROWS];
    }

    let key = derive_jl_key(seed, nonce);
    let workers = threads.max(1).min(y.len());
    if workers == 1 {
        return project_column_range(&key, 0, y);
    }

    // The persistent pool claims column ranges dynamically on heterogeneous cores; the partial
    // sums are exact integers, so the result does not depend on the split.
    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::needless_return)]
    {
        let mut total = [0i64; JL_ROWS];
        for partial in crate::pool::par_map_range(workers, y.len(), |lo, hi| {
            project_column_range(&key, lo, &y[lo..hi])
        }) {
            for j in 0..JL_ROWS {
                total[j] += partial[j];
            }
        }
        return total;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let chunk_cols = y.len().div_ceil(workers);
        let mut total = [0i64; JL_ROWS];
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for (idx, y_slice) in y.chunks(chunk_cols).enumerate() {
                let col_lo = idx * chunk_cols;
                let key_ref = &key;
                handles.push(scope.spawn(move || project_column_range(key_ref, col_lo, y_slice)));
            }
            for handle in handles {
                let partial = handle.join().unwrap();
                for j in 0..JL_ROWS {
                    total[j] += partial[j];
                }
            }
        });
        total
    }
}

/// Construct the ring vector `phi_j in R_q^n` representing row `j` of `Pi` under the
/// conjugation automorphism `X -> X^{-1}` applied to each 64-coefficient block.
///
/// For any `y: &[[i16; 64]]` of length `n` lifted to `R_q^n`, the constant term of the ring
/// inner product `<phi_j, y>` equals `project(seed, nonce, y)[j] mod q`.
///
/// Panics if `j >= 256`.
pub fn row_as_ring_vector(seed: &[u8; 32], nonce: u8, j: usize, n: usize) -> Vec<Rq> {
    assert!(j < JL_ROWS, "row index {j} out of range (must be < {JL_ROWS})");
    let key = derive_jl_key(seed, nonce);
    let mut out = Vec::with_capacity(n);

    for col in 0..n {
        let row_bytes = row_col_bytes(&key, j, col);

        let mut coeffs = [F::ZERO; D];
        for g in 0..BYTES_PER_RING {
            let entries = BYTE_ENTRIES[row_bytes[g] as usize];
            let base_k = g * 4;
            for s in 0..4 {
                let k = base_k + s;
                let e = entries[s];
                if k == 0 {
                    coeffs[0] = unit_to_f(e);
                } else {
                    coeffs[D - k] = unit_to_f(-e);
                }
            }
        }
        out.push(Rq(coeffs));
    }
    out
}

/// Number of 4-row quads covering all `JL_ROWS = 256` projection rows.
const JL_QUADS: usize = JL_ROWS / 4;

/// Number of columns processed together per L1-resident quad-table tile.
const LIFT_COL_TILE: usize = 8;

/// Map a 2-bit code (`0b00 -> 0`, `0b01 -> +w`, `0b10 -> 0`, `0b11 -> -w`) in `F_q`.
#[inline]
fn signed_weight(code: usize, w: F) -> F {
    match code {
        1 => w,
        3 => w.neg(),
        _ => F::ZERO,
    }
}

/// Build the 256-entry 4-row lookup table for a single map and single lift:
/// for quad `q` (rows `4q..4q+4`) and byte `idx = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)`,
/// `tab[q][idx] = (e0*w0 + e1*w1 + e2*w2 + e3*w3) mod P`.
fn build_single_quad_tables(omega: &[F; JL_ROWS]) -> Vec<[u64; 256]> {
    let mut tabs = vec![[0u64; 256]; JL_QUADS];
    for q in 0..JL_QUADS {
        let j = q * 4;
        let t0 = [F::ZERO, omega[j], F::ZERO, omega[j].neg()];
        let t1 = [F::ZERO, omega[j + 1], F::ZERO, omega[j + 1].neg()];
        let t2 = [F::ZERO, omega[j + 2], F::ZERO, omega[j + 2].neg()];
        let t3 = [F::ZERO, omega[j + 3], F::ZERO, omega[j + 3].neg()];

        let mut lo = [F::ZERO; 16];
        for c1 in 0..4 {
            for c0 in 0..4 {
                lo[(c1 << 2) | c0] = t0[c0].add(t1[c1]);
            }
        }
        let mut hi = [F::ZERO; 16];
        for c3 in 0..4 {
            for c2 in 0..4 {
                hi[(c3 << 2) | c2] = t2[c2].add(t3[c3]);
            }
        }
        let tab = &mut tabs[q];
        for h in 0..16 {
            let hv = hi[h];
            let base = h << 4;
            for l in 0..16 {
                tab[base | l] = hv.add(lo[l]).0;
            }
        }
    }
    tabs
}

/// Build the interleaved 3-lift 4-row quad lookup tables for both projection maps.
///
/// Entry `tabs[iota][q][idx] = [v0, v1, v2]` holds the exact canonical residues mod `P` of
/// `sum_{r=0}^3 e_r * omegas[k][iota][4q + r]` for all three lifts `k in 0..3`.
/// Each active quad table occupies `256 * 24 = 6 KiB` (L1D-resident across the tiled column pass).
fn build_three_lift_quad_tables(
    omegas: &[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS],
) -> [Vec<[[u64; JL_LIFTS]; 256]>; JL_MAPS] {
    let build_one = |iota: usize| -> Vec<[[u64; JL_LIFTS]; 256]> {
        let mut tabs = vec![[[0u64; JL_LIFTS]; 256]; JL_QUADS];
        for q in 0..JL_QUADS {
            let j = q * 4;
            let mut lo = [[F::ZERO; JL_LIFTS]; 16];
            let mut hi = [[F::ZERO; JL_LIFTS]; 16];
            for k in 0..JL_LIFTS {
                let w0 = omegas[k][iota][j];
                let w1 = omegas[k][iota][j + 1];
                let w2 = omegas[k][iota][j + 2];
                let w3 = omegas[k][iota][j + 3];
                for c1 in 0..4 {
                    let s1 = signed_weight(c1, w1);
                    for c0 in 0..4 {
                        lo[(c1 << 2) | c0][k] = signed_weight(c0, w0).add(s1);
                    }
                }
                for c3 in 0..4 {
                    let s3 = signed_weight(c3, w3);
                    for c2 in 0..4 {
                        hi[(c3 << 2) | c2][k] = signed_weight(c2, w2).add(s3);
                    }
                }
            }
            let tab = &mut tabs[q];
            for h in 0..16 {
                let base = h << 4;
                let h0 = hi[h][0];
                let h1 = hi[h][1];
                let h2 = hi[h][2];
                for l in 0..16 {
                    tab[base | l] = [
                        h0.add(lo[l][0]).0,
                        h1.add(lo[l][1]).0,
                        h2.add(lo[l][2]).0,
                    ];
                }
            }
        }
        tabs
    };
    [build_one(0), build_one(1)]
}

/// Compute the aggregated conjugated projection vector `phi = sum_{j=0}^{255} omega[j] * phi_j`
/// in `R_q^n` in one streaming pass over columns `0..n` using `O(n)` memory (never materializing
/// the `256 x 64n` matrix).
///
/// For any `y: &[[i16; 64]]` of length `n` lifted to `R_q^n` and `p = project(seed, nonce, y)`,
/// `ct(<aggregate_rows(seed, nonce, omega, n), y>) == sum_j omega[j] * p[j] mod q`.
///
/// Panics if any entry of `omega` is non-canonical (`>= P`).
pub fn aggregate_rows(seed: &[u8; 32], nonce: u8, omega: &[F; JL_ROWS], n: usize) -> Vec<Rq> {
    for (j, &w) in omega.iter().enumerate() {
        assert!(
            w.0 < P,
            "aggregate_rows: omega[{j}] = {} is not canonical (< P)",
            w.0
        );
    }

    let key = derive_jl_key(seed, nonce);
    let quad_tabs = build_single_quad_tables(omega);
    let mut out = Vec::with_capacity(n);
    let mut buf = [0u8; BYTES_PER_COL];

    for col in 0..n {
        fill_col_bytes(&key, col, &mut buf);

        // Sum 64 quad residues in [0, P) into u128 lanes (< 64 * P < 2^70), then reduce once.
        let mut acc = [0u128; D];
        for q in 0..JL_QUADS {
            let tab = &quad_tabs[q];
            let r0 = &buf[(4 * q) * BYTES_PER_RING..(4 * q + 1) * BYTES_PER_RING];
            let r1 = &buf[(4 * q + 1) * BYTES_PER_RING..(4 * q + 2) * BYTES_PER_RING];
            let r2 = &buf[(4 * q + 2) * BYTES_PER_RING..(4 * q + 3) * BYTES_PER_RING];
            let r3 = &buf[(4 * q + 3) * BYTES_PER_RING..(4 * q + 4) * BYTES_PER_RING];
            for g in 0..BYTES_PER_RING {
                let b0 = r0[g] as usize;
                let b1 = r1[g] as usize;
                let b2 = r2[g] as usize;
                let b3 = r3[g] as usize;
                let k = g * 4;
                let idx0 = (b0 & 3) | ((b1 & 3) << 2) | ((b2 & 3) << 4) | ((b3 & 3) << 6);
                let idx1 = ((b0 >> 2) & 3)
                    | (((b1 >> 2) & 3) << 2)
                    | (((b2 >> 2) & 3) << 4)
                    | (((b3 >> 2) & 3) << 6);
                let idx2 = ((b0 >> 4) & 3)
                    | (((b1 >> 4) & 3) << 2)
                    | (((b2 >> 4) & 3) << 4)
                    | (((b3 >> 4) & 3) << 6);
                let idx3 = (b0 >> 6) | ((b1 >> 6) << 2) | ((b2 >> 6) << 4) | ((b3 >> 6) << 6);
                acc[k] += tab[idx0] as u128;
                acc[k + 1] += tab[idx1] as u128;
                acc[k + 2] += tab[idx2] as u128;
                acc[k + 3] += tab[idx3] as u128;
            }
        }

        // Conjugation X -> X^{-1}: coeff 0 keeps +v_0, coeff (D - k) gets -v_k.
        let mut coeffs = [F::ZERO; D];
        coeffs[0] = reduce_u128(acc[0]);
        for k in 1..D {
            coeffs[D - k] = reduce_u128(acc[k]).neg();
        }
        out.push(Rq(coeffs));
    }
    out
}

/// Exact squared Euclidean norm `||p||_2^2 = sum_j p[j]^2` in `u128`.
pub fn l2_sq(p: &[i64]) -> u128 {
    let mut acc = 0u128;
    for &v in p {
        let a = v.unsigned_abs() as u128;
        acc = acc
            .checked_add(a * a)
            .expect("l2_sq overflowed u128");
    }
    acc
}

/// Exact squared Euclidean norm `||y||_2^2 = sum_{col,k} y[col][k]^2` of an `i16` witness vector.
pub fn witness_l2_sq(y: &[[i16; D]]) -> u128 {
    let mut acc = 0u128;
    for poly in y {
        for &v in poly {
            let a = v.unsigned_abs() as u128;
            acc = acc
                .checked_add(a * a)
                .expect("witness_l2_sq overflowed u128");
        }
    }
    acc
}

/// Checked squared-norm threshold `128 * beta^2` for a single 256-row JL projection.
/// Returns `None` if `128 * beta^2` overflows `u128`.
#[inline]
pub fn checked_jl_l2_sq_bound(beta: u64) -> Option<u128> {
    let b = beta as u128;
    JL_NORM_FACTOR.checked_mul(b)?.checked_mul(b)
}

/// Checked maximum per-coordinate magnitude `floor(sqrt(128) * beta)` implied by
/// `||p||_2^2 <= 128 * beta^2`. Returns `None` on overflow.
#[inline]
pub fn checked_jl_coord_cap(beta: u64) -> Option<u64> {
    let cap = checked_jl_l2_sq_bound(beta)?.isqrt();
    u64::try_from(cap).ok()
}

/// Maximum per-coordinate magnitude `floor(sqrt(128) * beta)` implied by `||p||_2^2 <= 128 * beta^2`.
#[inline]
pub fn jl_coord_cap(beta: u64) -> u64 {
    checked_jl_coord_cap(beta).expect("JL coordinate cap exceeds u64::MAX")
}

/// Check `||p||_2^2 <= 128 * beta^2` without risking overflow or panics on untrusted inputs.
pub fn check_projection_norm(p: &[i64; JL_ROWS], beta: u64) -> bool {
    let Some(bound) = checked_jl_l2_sq_bound(beta) else {
        return false;
    };
    let Some(cap) = checked_jl_coord_cap(beta) else {
        return false;
    };
    let mut acc = 0u128;
    for &v in p {
        let a = v.unsigned_abs();
        if a > cap {
            return false;
        }
        let sq = crate::field::mul_wide(a, a);
        match acc.checked_add(sq) {
            Some(next) if next <= bound => acc = next,
            _ => return false,
        }
    }
    true
}

/// Search `nonce in 0..=255` for the first 256-row projection `p = Pi(seed, nonce) * y`
/// satisfying `||p||_2^2 <= 128 * beta^2`, using at most `threads` worker threads.
pub fn project_with_retry_threads(
    seed: &[u8; 32],
    y: &[[i16; D]],
    beta: u64,
    threads: usize,
) -> Option<(u8, [i64; JL_ROWS])> {
    for nonce in 0u8..=u8::MAX {
        let p = project_with_threads(seed, nonce, y, threads);
        if check_projection_norm(&p, beta) {
            return Some((nonce, p));
        }
    }
    None
}

/// Search `nonce in 0..=255` for the first 256-row projection `p = Pi(seed, nonce) * y`
/// satisfying `||p||_2^2 <= 128 * beta^2`. Returns `None` if all 256 nonces fail.
pub fn project_with_retry(
    seed: &[u8; 32],
    y: &[[i16; D]],
    beta: u64,
) -> Option<(u8, [i64; JL_ROWS])> {
    project_with_retry_threads(seed, y, beta, default_threads())
}

/// Independently run `project_with_retry_threads` for two projection maps seeded by `seeds[0]`
/// and `seeds[1]` using at most `threads` worker threads.
pub fn project_two_maps_with_retry_threads(
    seeds: &[[u8; 32]; JL_MAPS],
    y: &[[i16; D]],
    beta: u64,
    threads: usize,
) -> Option<([u8; JL_MAPS], [[i64; JL_ROWS]; JL_MAPS])> {
    let (n0, p0) = project_with_retry_threads(&seeds[0], y, beta, threads)?;
    let (n1, p1) = project_with_retry_threads(&seeds[1], y, beta, threads)?;
    Some(([n0, n1], [p0, p1]))
}

/// Independently run `project_with_retry` for two projection maps seeded by `seeds[0]` and
/// `seeds[1]`. Returns `None` if either map exhausts all 256 `u8` nonces.
pub fn project_two_maps_with_retry(
    seeds: &[[u8; 32]; JL_MAPS],
    y: &[[i16; D]],
    beta: u64,
) -> Option<([u8; JL_MAPS], [[i64; JL_ROWS]; JL_MAPS])> {
    project_two_maps_with_retry_threads(seeds, y, beta, default_threads())
}

/// Compute `sum_{iota in 0..2} sum_{j in 0..256} omegas[iota][j] * p_jl[iota][j] mod P`,
/// the verifier's expected constant term for one lifted projection polynomial.
pub fn lift_expected_ct(
    omegas: &[[F; JL_ROWS]; JL_MAPS],
    p_jl: &[[i64; JL_ROWS]; JL_MAPS],
) -> F {
    let mut acc = F::ZERO;
    for iota in 0..JL_MAPS {
        for j in 0..JL_ROWS {
            let v = p_jl[iota][j];
            let pf = if v >= 0 {
                F::from_u64(v as u64)
            } else {
                F::from_u64(v.unsigned_abs()).neg()
            };
            acc = acc.add(omegas[iota][j].mul(pf));
        }
    }
    acc
}

/// Stream a column slice `col_lo .. col_lo + len` of both projection maps into three output slices
/// using branch-free 4-row quad lookup tables tiled across `LIFT_COL_TILE` columns for L1 locality.
///
/// Running `iota = 0` over the whole slice before `iota = 1` keeps each map's 384 KiB quad table
/// hot in L2 cache instead of evicting it on every column tile.
fn aggregate_three_lifts_range(
    keys: &[Aes256Key; JL_MAPS],
    quad_tabs: &[Vec<[[u64; JL_LIFTS]; 256]>; JL_MAPS],
    col_lo: usize,
    dst0: &mut [Rq],
    dst1: &mut [Rq],
    dst2: &mut [Rq],
) {
    let len = dst0.len();
    let mut bufs = vec![[0u8; BYTES_PER_COL]; LIFT_COL_TILE];
    let mut acc = [[[0u128; D]; JL_LIFTS]; LIFT_COL_TILE];

    for iota in 0..JL_MAPS {
        let key = &keys[iota];
        let tabs_iota = &quad_tabs[iota];
        let mut tile_off = 0usize;
        while tile_off < len {
            let tile_len = (len - tile_off).min(LIFT_COL_TILE);
            for t in 0..tile_len {
                acc[t] = [[0u128; D]; JL_LIFTS];
                fill_col_bytes(key, col_lo + tile_off + t, &mut bufs[t]);
            }

            for q in 0..JL_QUADS {
                let tab = &tabs_iota[q];
                let off0 = (4 * q) * BYTES_PER_RING;
                let off1 = off0 + BYTES_PER_RING;
                let off2 = off1 + BYTES_PER_RING;
                let off3 = off2 + BYTES_PER_RING;
                for t in 0..tile_len {
                    let b = &bufs[t];
                    let a = &mut acc[t];
                    for g in 0..BYTES_PER_RING {
                        let b0 = b[off0 + g] as usize;
                        let b1 = b[off1 + g] as usize;
                        let b2 = b[off2 + g] as usize;
                        let b3 = b[off3 + g] as usize;
                        let k = g * 4;

                        let idx0 = (b0 & 3) | ((b1 & 3) << 2) | ((b2 & 3) << 4) | ((b3 & 3) << 6);
                        let e0 = tab[idx0];
                        a[0][k] += e0[0] as u128;
                        a[1][k] += e0[1] as u128;
                        a[2][k] += e0[2] as u128;

                        let idx1 = ((b0 >> 2) & 3)
                            | (((b1 >> 2) & 3) << 2)
                            | (((b2 >> 2) & 3) << 4)
                            | (((b3 >> 2) & 3) << 6);
                        let e1 = tab[idx1];
                        a[0][k + 1] += e1[0] as u128;
                        a[1][k + 1] += e1[1] as u128;
                        a[2][k + 1] += e1[2] as u128;

                        let idx2 = ((b0 >> 4) & 3)
                            | (((b1 >> 4) & 3) << 2)
                            | (((b2 >> 4) & 3) << 4)
                            | (((b3 >> 4) & 3) << 6);
                        let e2 = tab[idx2];
                        a[0][k + 2] += e2[0] as u128;
                        a[1][k + 2] += e2[1] as u128;
                        a[2][k + 2] += e2[2] as u128;

                        let idx3 =
                            (b0 >> 6) | ((b1 >> 6) << 2) | ((b2 >> 6) << 4) | ((b3 >> 6) << 6);
                        let e3 = tab[idx3];
                        a[0][k + 3] += e3[0] as u128;
                        a[1][k + 3] += e3[1] as u128;
                        a[2][k + 3] += e3[2] as u128;
                    }
                }
            }

            // Summed 64 canonical residues (< 64 * P < 2^70) per lane; reduce, conjugate, and accumulate.
            for t in 0..tile_len {
                let off = tile_off + t;
                let dsts = [&mut dst0[off], &mut dst1[off], &mut dst2[off]];
                if iota == 0 {
                    for k in 0..JL_LIFTS {
                        let mut coeffs = [F::ZERO; D];
                        coeffs[0] = reduce_u128(acc[t][k][0]);
                        for c in 1..D {
                            coeffs[D - c] = reduce_u128(acc[t][k][c]).neg();
                        }
                        *dsts[k] = Rq(coeffs);
                    }
                } else {
                    for k in 0..JL_LIFTS {
                        let d = &mut dsts[k].0;
                        d[0] = d[0].add(reduce_u128(acc[t][k][0]));
                        for c in 1..D {
                            d[D - c] = d[D - c].sub(reduce_u128(acc[t][k][c]));
                        }
                    }
                }
            }

            tile_off += tile_len;
        }
    }
}

/// Whether the 128-bit packed-table lift kernel is used on this target.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
fn packed_lift_enabled() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        crate::mac16::wasm_simd_enabled()
    }
}

/// Quads of both projection maps, map 0 first.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const PACKED_QUADS: usize = JL_MAPS * JL_QUADS;

/// Columns processed together by the packed lift kernel.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const PACKED_TILE: usize = 8;

/// Quad tables visited per accumulator load/store (`8 * 2.6 KiB` of tables stay in L1D).
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const PACKED_QUAD_BLOCK: usize = 8;

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const _: () = assert!(PACKED_QUADS.is_multiple_of(PACKED_QUAD_BLOCK));

/// Entries of a quad table: one per combination of four signs in `{0, +1, -1}`.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const PACKED_QUAD_ENTRIES: usize = 81;

/// 4-row lookup table of one quad for all three lifts, 32 bytes per entry so that one lookup is
/// two 128-bit loads and two 64-bit lane additions.
///
/// The index is the base-3 number `t_0 + 3 t_1 + 9 t_2 + 27 t_3` of the four rows' signs
/// (`t = 0` for a zero entry, `1` for `+1`, `2` for `-1`), so both 2-bit codes of a zero entry
/// share one table entry and all tables of both maps (`128 * 2.6 KiB`) stay cache resident.
///
/// Entry `[l0, l1, l2, top]` encodes the canonical residues `(v0, v1, v2)`: lane `k` holds the
/// low 56 bits of `v_k`, and `top` holds the three top bytes in 20-bit fields
/// (`top = (v0 >> 56) | (v1 >> 56) << 20 | (v2 >> 56) << 40`). Summing the entries of all
/// `PACKED_QUADS = 128` quads of a column keeps every lane below `2^63` and every 20-bit field
/// below `2^15`, so the per-lift integer sums are recovered exactly without carries.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct PackedQuadTable([[u64; 4]; PACKED_QUAD_ENTRIES]);

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
fn build_three_lift_packed_tables(
    omegas: &[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS],
) -> Vec<PackedQuadTable> {
    const LOW56: u64 = (1u64 << 56) - 1;
    let signed = |t: usize, w: F| -> F {
        match t {
            1 => w,
            2 => w.neg(),
            _ => F::ZERO,
        }
    };
    let mut out = vec![PackedQuadTable([[0u64; 4]; PACKED_QUAD_ENTRIES]); PACKED_QUADS];
    for iota in 0..JL_MAPS {
        for q in 0..JL_QUADS {
            let j = 4 * q;
            // Two-row partial sums, then all 81 four-row sums per lift.
            let mut lo = [[F::ZERO; JL_LIFTS]; 9];
            let mut hi = [[F::ZERO; JL_LIFTS]; 9];
            for k in 0..JL_LIFTS {
                let w = &omegas[k][iota];
                for t1 in 0..3 {
                    for t0 in 0..3 {
                        lo[3 * t1 + t0][k] = signed(t0, w[j]).add(signed(t1, w[j + 1]));
                        hi[3 * t1 + t0][k] = signed(t0, w[j + 2]).add(signed(t1, w[j + 3]));
                    }
                }
            }
            let dst = &mut out[iota * JL_QUADS + q].0;
            for h in 0..9 {
                for l in 0..9 {
                    let v: [u64; JL_LIFTS] = core::array::from_fn(|k| hi[h][k].add(lo[l][k]).0);
                    dst[9 * h + l] = [
                        v[0] & LOW56,
                        v[1] & LOW56,
                        v[2] & LOW56,
                        (v[0] >> 56) | ((v[1] >> 56) << 20) | ((v[2] >> 56) << 40),
                    ];
                }
            }
        }
    }
    out
}

/// Per-worker scratch of the packed lift kernel.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
struct PackedLiftScratch {
    col: [u8; BYTES_PER_COL],
    idx: [[u8; PACKED_QUADS * D]; PACKED_TILE],
    acc: [[[u64; 4]; D]; PACKED_TILE],
}

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
impl PackedLiftScratch {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            col: [0u8; BYTES_PER_COL],
            idx: [[0u8; PACKED_QUADS * D]; PACKED_TILE],
            acc: [[[0u64; 4]; D]; PACKED_TILE],
        })
    }
}

/// Turn one expanded column (`256` rows of 16 bytes) into table indices: for quad `q` and
/// coefficient `c = 4g + s`, `idx[64q + c] = t_0 + 3 t_1 + 9 t_2 + 27 t_3`, where `t_r` is the
/// sign digit of row `4q + r` at coefficient `c` (2-bit code `01 -> 1`, `11 -> 2`, else `0`).
#[cfg(target_arch = "aarch64")]
#[inline]
fn quad_indices(buf: &[u8; BYTES_PER_COL], idx: &mut [u8]) {
    use core::arch::aarch64::*;
    assert_eq!(idx.len(), JL_QUADS * D);
    // Nibble tables: `EVEN[r][n] = 3^r * digit(n & 3)` and `ODD[r][n] = 3^r * digit(n >> 2)`
    // give the scaled digits of the two coefficients packed in a nibble.
    const fn nibble_lut(scale: u8, odd: bool) -> [u8; 16] {
        let mut lut = [0u8; 16];
        let mut n = 0usize;
        while n < 16 {
            let code = if odd { n >> 2 } else { n & 3 };
            lut[n] = match code {
                1 => scale,
                3 => 2 * scale,
                _ => 0,
            };
            n += 1;
        }
        lut
    }
    const EVEN: [[u8; 16]; 4] =
        [nibble_lut(1, false), nibble_lut(3, false), nibble_lut(9, false), nibble_lut(27, false)];
    const ODD: [[u8; 16]; 4] =
        [nibble_lut(1, true), nibble_lut(3, true), nibble_lut(9, true), nibble_lut(27, true)];
    // SAFETY: NEON is a baseline aarch64 feature; every access stays inside `buf` (64 bytes
    // per quad) and `idx` (64 bytes per quad).
    unsafe {
        let even: [uint8x16_t; 4] = core::array::from_fn(|r| vld1q_u8(EVEN[r].as_ptr()));
        let odd: [uint8x16_t; 4] = core::array::from_fn(|r| vld1q_u8(ODD[r].as_ptr()));
        let low = vdupq_n_u8(0x0F);
        for q in 0..JL_QUADS {
            let p = buf.as_ptr().add(q * 4 * BYTES_PER_RING);
            let mut x = [vdupq_n_u8(0); 4];
            for r in 0..4 {
                let row = vld1q_u8(p.add(r * BYTES_PER_RING));
                let lo = vandq_u8(row, low);
                let hi = vshrq_n_u8::<4>(row);
                x[0] = vaddq_u8(x[0], vqtbl1q_u8(even[r], lo));
                x[1] = vaddq_u8(x[1], vqtbl1q_u8(odd[r], lo));
                x[2] = vaddq_u8(x[2], vqtbl1q_u8(even[r], hi));
                x[3] = vaddq_u8(x[3], vqtbl1q_u8(odd[r], hi));
            }
            vst4q_u8(idx.as_mut_ptr().add(q * D), uint8x16x4_t(x[0], x[1], x[2], x[3]));
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn quad_indices(buf: &[u8; BYTES_PER_COL], idx: &mut [u8]) {
    use core::arch::wasm32::*;
    assert_eq!(idx.len(), JL_QUADS * D);
    const fn nibble_lut(scale: u8, odd: bool) -> [u8; 16] {
        let mut lut = [0u8; 16];
        let mut n = 0usize;
        while n < 16 {
            let code = if odd { n >> 2 } else { n & 3 };
            lut[n] = match code {
                1 => scale,
                3 => 2 * scale,
                _ => 0,
            };
            n += 1;
        }
        lut
    }
    const EVEN: [[u8; 16]; 4] =
        [nibble_lut(1, false), nibble_lut(3, false), nibble_lut(9, false), nibble_lut(27, false)];
    const ODD: [[u8; 16]; 4] =
        [nibble_lut(1, true), nibble_lut(3, true), nibble_lut(9, true), nibble_lut(27, true)];
    // SAFETY: `buf` covers `64 * 64 = 4096` bytes and `idx` covers `64 * 64 = 4096` bytes.
    unsafe {
        let even: [v128; 4] = core::array::from_fn(|r| v128_load(EVEN[r].as_ptr() as *const v128));
        let odd: [v128; 4] = core::array::from_fn(|r| v128_load(ODD[r].as_ptr() as *const v128));
        let low = u8x16_splat(0x0F);
        for q in 0..JL_QUADS {
            let p = buf.as_ptr().add(q * 4 * BYTES_PER_RING);
            let mut x = [u8x16_splat(0); 4];
            for r in 0..4 {
                let row = v128_load(p.add(r * BYTES_PER_RING) as *const v128);
                let lo = v128_and(row, low);
                let hi = u8x16_shr(row, 4);
                x[0] = u8x16_add(x[0], u8x16_swizzle(even[r], lo));
                x[1] = u8x16_add(x[1], u8x16_swizzle(odd[r], lo));
                x[2] = u8x16_add(x[2], u8x16_swizzle(even[r], hi));
                x[3] = u8x16_add(x[3], u8x16_swizzle(odd[r], hi));
            }
            let p01_lo = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                x[0], x[1],
            );
            let p23_lo = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                x[2], x[3],
            );
            let p01_hi =
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    x[0], x[1],
                );
            let p23_hi =
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    x[2], x[3],
                );
            let dst = idx.as_mut_ptr().add(q * D);
            v128_store(
                dst as *mut v128,
                i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(p01_lo, p23_lo),
            );
            v128_store(
                dst.add(16) as *mut v128,
                i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(p01_lo, p23_lo),
            );
            v128_store(
                dst.add(32) as *mut v128,
                i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(p01_hi, p23_hi),
            );
            v128_store(
                dst.add(48) as *mut v128,
                i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(p01_hi, p23_hi),
            );
        }
    }
}

/// Add the table entries of `PACKED_QUAD_BLOCK` consecutive quads into the 64 coefficient
/// accumulators of one column. `idx` holds the block's indices (`64` per quad).
///
/// # Safety
/// Every byte of `idx` must be below `PACKED_QUAD_ENTRIES` (true for the output of
/// [`quad_indices`], whose largest value is `2 * (1 + 3 + 9 + 27) = 80`).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn packed_block_accumulate(
    tabs: &[PackedQuadTable],
    idx: &[u8],
    acc: &mut [[u64; 4]; D],
) {
    use core::arch::aarch64::*;
    assert_eq!(tabs.len(), PACKED_QUAD_BLOCK);
    assert_eq!(idx.len(), PACKED_QUAD_BLOCK * D);
    // SAFETY: table indices are in range by the caller's contract; `idx` covers
    // `PACKED_QUAD_BLOCK * 64` bytes and `acc` 64 entries, as asserted above.
    unsafe {
        let ip = idx.as_ptr();
        let tp = tabs.as_ptr();
        for c in 0..D {
            let ap = acc.as_mut_ptr().add(c) as *mut u64;
            let mut a0 = vld1q_u64(ap);
            let mut a1 = vld1q_u64(ap.add(2));
            for j in 0..PACKED_QUAD_BLOCK {
                let i = *ip.add(j * D + c) as usize;
                debug_assert!(i < PACKED_QUAD_ENTRIES);
                let e = (tp.add(j) as *const u64).add(4 * i);
                a0 = vaddq_u64(a0, vld1q_u64(e));
                a1 = vaddq_u64(a1, vld1q_u64(e.add(2)));
            }
            vst1q_u64(ap, a0);
            vst1q_u64(ap.add(2), a1);
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn packed_block_accumulate(
    tabs: &[PackedQuadTable],
    idx: &[u8],
    acc: &mut [[u64; 4]; D],
) {
    use core::arch::wasm32::*;
    assert_eq!(tabs.len(), PACKED_QUAD_BLOCK);
    assert_eq!(idx.len(), PACKED_QUAD_BLOCK * D);
    unsafe {
        let ip = idx.as_ptr();
        let tp = tabs.as_ptr();
        for c in 0..D {
            let ap = acc.as_mut_ptr().add(c) as *mut u64;
            let mut a0 = v128_load(ap as *const v128);
            let mut a1 = v128_load(ap.add(2) as *const v128);
            for j in 0..PACKED_QUAD_BLOCK {
                let i = *ip.add(j * D + c) as usize;
                debug_assert!(i < PACKED_QUAD_ENTRIES);
                let e = (tp.add(j) as *const u64).add(4 * i);
                a0 = i64x2_add(a0, v128_load(e as *const v128));
                a1 = i64x2_add(a1, v128_load(e.add(2) as *const v128));
            }
            v128_store(ap as *mut v128, a0);
            v128_store(ap.add(2) as *mut v128, a1);
        }
    }
}

/// Multiply-free reduction of `acc_lo + (top << 56)` modulo `P = 2^64 - (2^32 + 31)` for
/// `acc_lo <= 128 * (2^56 - 1)` and `top <= 128 * 255 < 2^15` (`hi = (V >> 64) <= 127`).
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
    test
))]
#[inline]
fn reduce_packed_lift_sum(acc_lo: u64, top: u64) -> F {
    const EPSILON: u64 = 0x1_0000_001F;
    let (lo64, carry) = acc_lo.overflowing_add(top << 56);
    let hi = (top >> 8) + (carry as u64);
    let hi_eps = (hi << 32) + (hi << 5) - hi;
    let (sum, c2) = lo64.overflowing_add(hi_eps);
    let sum2 = if c2 { sum.wrapping_add(EPSILON) } else { sum };
    F(if sum2 >= P { sum2 - P } else { sum2 })
}

/// Packed-table variant of [`aggregate_three_lifts_range`]: both maps are accumulated as
/// integers and reduced once per coefficient, which gives the same canonical residues.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
fn aggregate_three_lifts_range_packed(
    keys: &[Aes256Key; JL_MAPS],
    tabs: &[PackedQuadTable],
    col_lo: usize,
    dst0: &mut [Rq],
    dst1: &mut [Rq],
    dst2: &mut [Rq],
    scratch: &mut PackedLiftScratch,
) {
    assert_eq!(tabs.len(), PACKED_QUADS);
    #[cfg(target_arch = "aarch64")]
    let use_u128_red = crate::rel::use_legacy_l0_flow()
        || crate::rel::l0_kernels::a64_l0_lift_red()
            == crate::rel::l0_kernels::A64L0LiftRed::U128;
    #[cfg(not(target_arch = "aarch64"))]
    let use_u128_red = false;
    let len = dst0.len();
    let mut tile_off = 0usize;
    while tile_off < len {
        let tile_len = (len - tile_off).min(PACKED_TILE);
        for t in 0..tile_len {
            for iota in 0..JL_MAPS {
                fill_col_bytes(&keys[iota], col_lo + tile_off + t, &mut scratch.col);
                quad_indices(
                    &scratch.col,
                    &mut scratch.idx[t][iota * JL_QUADS * D..(iota + 1) * JL_QUADS * D],
                );
            }
            scratch.acc[t] = [[0u64; 4]; D];
        }
        for b in (0..PACKED_QUADS).step_by(PACKED_QUAD_BLOCK) {
            let tab_block = &tabs[b..b + PACKED_QUAD_BLOCK];
            for t in 0..tile_len {
                // SAFETY: `scratch.idx[t]` was filled by `quad_indices` for this tile above.
                unsafe {
                    packed_block_accumulate(
                        tab_block,
                        &scratch.idx[t][b * D..(b + PACKED_QUAD_BLOCK) * D],
                        &mut scratch.acc[t],
                    );
                }
            }
        }
        for t in 0..tile_len {
            let off = tile_off + t;
            let acc = &scratch.acc[t];
            let dsts = [&mut dst0[off], &mut dst1[off], &mut dst2[off]];
            if use_u128_red {
                for (k, dst) in dsts.into_iter().enumerate() {
                    let shift = 20 * k;
                    let lane = |c: usize| -> F {
                        let top = (acc[c][3] >> shift) & 0xF_FFFF;
                        reduce_u128(acc[c][k] as u128 + ((top as u128) << 56))
                    };
                    let mut coeffs = [F::ZERO; D];
                    coeffs[0] = lane(0);
                    for c in 1..D {
                        coeffs[D - c] = lane(c).neg();
                    }
                    *dst = Rq(coeffs);
                }
            } else {
                for (k, dst) in dsts.into_iter().enumerate() {
                    let shift = 20 * k;
                    let lane = |c: usize| -> F {
                        let top = (acc[c][3] >> shift) & 0xF_FFFF;
                        reduce_packed_lift_sum(acc[c][k], top)
                    };
                    let mut coeffs = [F::ZERO; D];
                    coeffs[0] = lane(0);
                    for c in 1..D {
                        coeffs[D - c] = lane(c).neg();
                    }
                    *dst = Rq(coeffs);
                }
            }
        }
        tile_off += tile_len;
    }
}

/// Number of 2-row pairs covering all `JL_ROWS = 256` projection rows (used by AVX-512 `vpermd`).
#[cfg(target_arch = "x86_64")]
const JL_PAIRS: usize = JL_ROWS / 2;

/// Number of columns tiled together in the AVX-512 `vpermd` 3-lift kernel (`4 * 4 KiB` buffers +
/// `24 KiB` per-lift pair table = `40 KiB` L1D working set).
#[cfg(target_arch = "x86_64")]
const AVX512_LIFT_TILE: usize = 4;

/// 16-entry 2-row lookup table split into three 22-bit unsigned limbs (`val = d0 + d1*2^22 + d2*2^44`).
/// Summing up to `256` entries (all 512 rows across both maps) keeps every lane strictly `< 2^30`,
/// fitting in `u32` with zero carry tracking.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct PairTable3x22 {
    d0: [u32; 16],
    d1: [u32; 16],
    d2: [u32; 16],
}

#[cfg(target_arch = "x86_64")]
fn build_three_lift_pair_tables_avx512(
    omegas: &[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS],
) -> [[Vec<PairTable3x22>; JL_LIFTS]; JL_MAPS] {
    let build_one = |iota: usize, k: usize| -> Vec<PairTable3x22> {
        let mut tabs = Vec::with_capacity(JL_PAIRS);
        for p in 0..JL_PAIRS {
            let w0 = omegas[k][iota][2 * p];
            let w1 = omegas[k][iota][2 * p + 1];
            let mut d0 = [0u32; 16];
            let mut d1 = [0u32; 16];
            let mut d2 = [0u32; 16];
            for c1 in 0..4 {
                let s1 = signed_weight(c1, w1);
                for c0 in 0..4 {
                    let val = signed_weight(c0, w0).add(s1).0;
                    let idx = (c1 << 2) | c0;
                    d0[idx] = (val & 0x3F_FFFF) as u32;
                    d1[idx] = ((val >> 22) & 0x3F_FFFF) as u32;
                    d2[idx] = (val >> 44) as u32;
                }
            }
            tabs.push(PairTable3x22 { d0, d1, d2 });
        }
        tabs
    };
    [
        [build_one(0, 0), build_one(0, 1), build_one(0, 2)],
        [build_one(1, 0), build_one(1, 1), build_one(1, 2)],
    ]
}

/// Accumulate all 128 row-pairs of one expanded 4 KiB column buffer `buf` into the 12 ZMM
/// accumulators (`4` intra-byte slots x `3` 22-bit limbs) using L1-resident `vpermd` table lookups.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn accum_col_pairs_3x22_avx512(
    buf: &[u8; BYTES_PER_COL],
    tabs: &[PairTable3x22],
    acc: &mut [[[u32; 16]; 3]; 4],
    init_zero: bool,
) {
    use core::arch::x86_64::*;

    let (
        mut a00, mut a01, mut a02,
        mut a10, mut a11, mut a12,
        mut a20, mut a21, mut a22,
        mut a30, mut a31, mut a32,
    ) = if init_zero {
        (
            _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
            _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
            _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
            _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
        )
    } else {
        (
            _mm512_loadu_si512(acc[0][0].as_ptr() as *const __m512i),
            _mm512_loadu_si512(acc[0][1].as_ptr() as *const __m512i),
            _mm512_loadu_si512(acc[0][2].as_ptr() as *const __m512i),
            _mm512_loadu_si512(acc[1][0].as_ptr() as *const __m512i),
            _mm512_loadu_si512(acc[1][1].as_ptr() as *const __m512i),
            _mm512_loadu_si512(acc[1][2].as_ptr() as *const __m512i),
            _mm512_loadu_si512(acc[2][0].as_ptr() as *const __m512i),
            _mm512_loadu_si512(acc[2][1].as_ptr() as *const __m512i),
            _mm512_loadu_si512(acc[2][2].as_ptr() as *const __m512i),
            _mm512_loadu_si512(acc[3][0].as_ptr() as *const __m512i),
            _mm512_loadu_si512(acc[3][1].as_ptr() as *const __m512i),
            _mm512_loadu_si512(acc[3][2].as_ptr() as *const __m512i),
        )
    };

    let m3 = _mm512_set1_epi32(3);
    let m12 = _mm512_set1_epi32(12);
    let bptr = buf.as_ptr();

    for p in 0..JL_PAIRS {
        let off = p * 32;
        let v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(bptr.add(off) as *const __m128i));
        let v1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(bptr.add(off + 16) as *const __m128i));

        let idx0 = _mm512_or_si512(
            _mm512_and_si512(v0, m3),
            _mm512_slli_epi32::<2>(_mm512_and_si512(v1, m3)),
        );
        let idx1 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi32::<2>(v0), m3),
            _mm512_and_si512(v1, m12),
        );
        let idx2 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi32::<4>(v0), m3),
            _mm512_and_si512(_mm512_srli_epi32::<2>(v1), m12),
        );
        let idx3 = _mm512_or_si512(
            _mm512_srli_epi32::<6>(v0),
            _mm512_and_si512(_mm512_srli_epi32::<4>(v1), m12),
        );

        let tab = tabs.get_unchecked(p);
        let t0 = _mm512_load_si512(tab.d0.as_ptr() as *const __m512i);
        let t1 = _mm512_load_si512(tab.d1.as_ptr() as *const __m512i);
        let t2 = _mm512_load_si512(tab.d2.as_ptr() as *const __m512i);

        a00 = _mm512_add_epi32(a00, _mm512_permutexvar_epi32(idx0, t0));
        a01 = _mm512_add_epi32(a01, _mm512_permutexvar_epi32(idx0, t1));
        a02 = _mm512_add_epi32(a02, _mm512_permutexvar_epi32(idx0, t2));

        a10 = _mm512_add_epi32(a10, _mm512_permutexvar_epi32(idx1, t0));
        a11 = _mm512_add_epi32(a11, _mm512_permutexvar_epi32(idx1, t1));
        a12 = _mm512_add_epi32(a12, _mm512_permutexvar_epi32(idx1, t2));

        a20 = _mm512_add_epi32(a20, _mm512_permutexvar_epi32(idx2, t0));
        a21 = _mm512_add_epi32(a21, _mm512_permutexvar_epi32(idx2, t1));
        a22 = _mm512_add_epi32(a22, _mm512_permutexvar_epi32(idx2, t2));

        a30 = _mm512_add_epi32(a30, _mm512_permutexvar_epi32(idx3, t0));
        a31 = _mm512_add_epi32(a31, _mm512_permutexvar_epi32(idx3, t1));
        a32 = _mm512_add_epi32(a32, _mm512_permutexvar_epi32(idx3, t2));
    }

    _mm512_storeu_si512(acc[0][0].as_mut_ptr() as *mut __m512i, a00);
    _mm512_storeu_si512(acc[0][1].as_mut_ptr() as *mut __m512i, a01);
    _mm512_storeu_si512(acc[0][2].as_mut_ptr() as *mut __m512i, a02);
    _mm512_storeu_si512(acc[1][0].as_mut_ptr() as *mut __m512i, a10);
    _mm512_storeu_si512(acc[1][1].as_mut_ptr() as *mut __m512i, a11);
    _mm512_storeu_si512(acc[1][2].as_mut_ptr() as *mut __m512i, a12);
    _mm512_storeu_si512(acc[2][0].as_mut_ptr() as *mut __m512i, a20);
    _mm512_storeu_si512(acc[2][1].as_mut_ptr() as *mut __m512i, a21);
    _mm512_storeu_si512(acc[2][2].as_mut_ptr() as *mut __m512i, a22);
    _mm512_storeu_si512(acc[3][0].as_mut_ptr() as *mut __m512i, a30);
    _mm512_storeu_si512(acc[3][1].as_mut_ptr() as *mut __m512i, a31);
    _mm512_storeu_si512(acc[3][2].as_mut_ptr() as *mut __m512i, a32);
}

/// Vectorized exact reduction modulo `P` of 8 lanes of `d0 + (d1 << 22) + (d2 << 44)` where
/// `d0, d1 < 2^30` and `d2 < 2^28` (holds for sums of up to 256 2-row table entries).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn reduce_3x22_8lanes_avx512(
    d0: core::arch::x86_64::__m256i,
    d1: core::arch::x86_64::__m256i,
    d2: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;

    const EPSILON: u64 = (1u64 << 32) + 31;
    let v_p = _mm512_set1_epi64(P as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_one = _mm512_set1_epi64(1);
    let m20 = _mm512_set1_epi64(0xF_FFFF);

    let x0 = _mm512_cvtepu32_epi64(d0);
    let x1 = _mm512_cvtepu32_epi64(d1);
    let x2 = _mm512_cvtepu32_epi64(d2);

    let base = _mm512_add_epi64(x0, _mm512_slli_epi64::<22>(x1));
    let x2_lo = _mm512_slli_epi64::<44>(_mm512_and_si512(x2, m20));
    let lo64 = _mm512_add_epi64(base, x2_lo);
    let c1 = _mm512_cmplt_epu64_mask(lo64, base);
    let hi0 = _mm512_srli_epi64::<20>(x2);
    let hi = _mm512_mask_add_epi64(hi0, c1, hi0, v_one);

    // hi <= 256 -> hi * (2^32 + 31) = (hi << 32) + (hi << 5) - hi < 2^41.
    let hi_fold = _mm512_sub_epi64(
        _mm512_add_epi64(_mm512_slli_epi64::<32>(hi), _mm512_slli_epi64::<5>(hi)),
        hi,
    );
    let s2 = _mm512_add_epi64(lo64, hi_fold);
    let c2 = _mm512_cmplt_epu64_mask(s2, lo64);
    let s3 = _mm512_mask_add_epi64(s2, c2, s2, v_eps);
    let ge_p = _mm512_cmpge_epu64_mask(s3, v_p);
    _mm512_mask_sub_epi64(s3, ge_p, s3, v_p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn aggregate_three_lifts_range_avx512_with_scratch(
    keys: &[Aes256Key; JL_MAPS],
    pair_tabs: &[[Vec<PairTable3x22>; JL_LIFTS]; JL_MAPS],
    col_lo: usize,
    dst0: &mut [Rq],
    dst1: &mut [Rq],
    dst2: &mut [Rq],
    bufs0: &mut [[u8; BYTES_PER_COL]; AVX512_LIFT_TILE],
    bufs1: &mut [[u8; BYTES_PER_COL]; AVX512_LIFT_TILE],
    acc_tile: &mut [[[[u32; 16]; 3]; 4]; AVX512_LIFT_TILE],
) {
    use core::arch::x86_64::*;

    let len = dst0.len();
    let v_zero = _mm512_setzero_si512();
    let v_p = _mm512_set1_epi64(P as i64);

    let mut tile_off = 0usize;
    while tile_off < len {
        let tile_len = (len - tile_off).min(AVX512_LIFT_TILE);
        for t in 0..tile_len {
            let col = col_lo + tile_off + t;
            fill_col_bytes(&keys[0], col, &mut bufs0[t]);
            fill_col_bytes(&keys[1], col, &mut bufs1[t]);
        }

        for k in 0..JL_LIFTS {
            let tab0 = &pair_tabs[0][k];
            let tab1 = &pair_tabs[1][k];
            for t in 0..tile_len {
                accum_col_pairs_3x22_avx512(&bufs0[t], tab0, &mut acc_tile[t], true);
            }
            for t in 0..tile_len {
                accum_col_pairs_3x22_avx512(&bufs1[t], tab1, &mut acc_tile[t], false);
            }

            let dst_slice: &mut [Rq] = match k {
                0 => &mut dst0[tile_off..tile_off + tile_len],
                1 => &mut dst1[tile_off..tile_off + tile_len],
                _ => &mut dst2[tile_off..tile_off + tile_len],
            };
            for t in 0..tile_len {
                let a = &acc_tile[t];
                let mut coeffs = [F::ZERO; D];
                let mut neg_buf = [0u64; 16];
                for s in 0..4 {
                    let lo_v = reduce_3x22_8lanes_avx512(
                        _mm256_loadu_si256(a[s][0].as_ptr() as *const __m256i),
                        _mm256_loadu_si256(a[s][1].as_ptr() as *const __m256i),
                        _mm256_loadu_si256(a[s][2].as_ptr() as *const __m256i),
                    );
                    let hi_v = reduce_3x22_8lanes_avx512(
                        _mm256_loadu_si256(a[s][0].as_ptr().add(8) as *const __m256i),
                        _mm256_loadu_si256(a[s][1].as_ptr().add(8) as *const __m256i),
                        _mm256_loadu_si256(a[s][2].as_ptr().add(8) as *const __m256i),
                    );
                    if s == 0 {
                        let c0 = _mm_cvtsi128_si64(_mm512_castsi512_si128(lo_v)) as u64;
                        coeffs[0] = F(c0);
                    }
                    let nz_lo = _mm512_cmpneq_epu64_mask(lo_v, v_zero);
                    let nz_hi = _mm512_cmpneq_epu64_mask(hi_v, v_zero);
                    let neg_lo = _mm512_mask_sub_epi64(v_zero, nz_lo, v_p, lo_v);
                    let neg_hi = _mm512_mask_sub_epi64(v_zero, nz_hi, v_p, hi_v);
                    _mm512_storeu_si512(neg_buf.as_mut_ptr() as *mut __m512i, neg_lo);
                    _mm512_storeu_si512(neg_buf.as_mut_ptr().add(8) as *mut __m512i, neg_hi);
                    let g_start = if s == 0 { 1 } else { 0 };
                    for g in g_start..BYTES_PER_RING {
                        coeffs[D - (g * 4 + s)] = F(neg_buf[g]);
                    }
                }
                dst_slice[t] = Rq(coeffs);
            }
        }

        tile_off += tile_len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn aggregate_three_lifts_range_avx512(
    keys: &[Aes256Key; JL_MAPS],
    pair_tabs: &[[Vec<PairTable3x22>; JL_LIFTS]; JL_MAPS],
    col_lo: usize,
    dst0: &mut [Rq],
    dst1: &mut [Rq],
    dst2: &mut [Rq],
) {
    let mut bufs0 = Box::new([[0u8; BYTES_PER_COL]; AVX512_LIFT_TILE]);
    let mut bufs1 = Box::new([[0u8; BYTES_PER_COL]; AVX512_LIFT_TILE]);
    let mut acc_tile = Box::new([[[[0u32; 16]; 3]; 4]; AVX512_LIFT_TILE]);
    aggregate_three_lifts_range_avx512_with_scratch(
        keys,
        pair_tabs,
        col_lo,
        dst0,
        dst1,
        dst2,
        &mut bufs0,
        &mut bufs1,
        &mut acc_tile,
    );
}

/// Number of 6-bit unsigned limbs covering a 64-bit canonical field element (`10 * 6 + 4 = 64`).
#[cfg(target_arch = "x86_64")]
const SHUF_LIMBS: usize = 11;

/// Number of columns tiled together in the AVX2 `vpshufb` 3-lift kernel.
#[cfg(target_arch = "x86_64")]
const SHUF_COL_TILE: usize = AVX512_LIFT_TILE;

/// 16-entry 2-row lookup table for one lift split into 11 unsigned 6-bit limbs (`0..=63`, top
/// limb `0..=15`) so 4-bit pair codes index directly with `vpshufb` (`_mm256_shuffle_epi8`).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct PairTableShuf11x6 {
    limbs: [[u8; 16]; SHUF_LIMBS],
}

/// All three lifts' 11x6-bit `vpshufb` tables for one row pair, stored contiguously (`528 B`).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct PairTable3LiftShufAvx2 {
    t: [PairTableShuf11x6; JL_LIFTS],
}

/// Per-column `u16` accumulators for the 11x6-bit `vpshufb` kernel: `[lift][slot_pair][limb][16]`.
/// `ev` holds even byte indices (`g = 0,2,..,14` for slots `2*sp` and `2*sp+1`), `od` holds odd.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Acc3LiftsShuf {
    ev: [[[[u16; 16]; SHUF_LIMBS]; 2]; JL_LIFTS],
    od: [[[[u16; 16]; SHUF_LIMBS]; 2]; JL_LIFTS],
}

#[cfg(target_arch = "x86_64")]
impl Acc3LiftsShuf {
    const ZERO: Self = Self {
        ev: [[[[0u16; 16]; SHUF_LIMBS]; 2]; JL_LIFTS],
        od: [[[[0u16; 16]; SHUF_LIMBS]; 2]; JL_LIFTS],
    };
}

#[cfg(target_arch = "x86_64")]
fn build_three_lift_shuf_tables_avx2(
    omegas: &[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS],
) -> [Vec<PairTable3LiftShufAvx2>; JL_MAPS] {
    std::array::from_fn(|iota| {
        let mut tabs = Vec::with_capacity(JL_PAIRS);
        for p in 0..JL_PAIRS {
            let t = std::array::from_fn(|k| {
                let w0 = omegas[k][iota][2 * p];
                let w1 = omegas[k][iota][2 * p + 1];
                let mut limbs = [[0u8; 16]; SHUF_LIMBS];
                for c1 in 0..4 {
                    let s1 = signed_weight(c1, w1);
                    for c0 in 0..4 {
                        let val = signed_weight(c0, w0).add(s1).0;
                        let idx = (c1 << 2) | c0;
                        for l in 0..SHUF_LIMBS {
                            limbs[l][idx] = ((val >> (6 * l)) & 0x3F) as u8;
                        }
                    }
                }
                PairTableShuf11x6 { limbs }
            });
            tabs.push(PairTable3LiftShufAvx2 { t });
        }
        tabs
    })
}

/// Accumulate all 128 row pairs of one map across `bufs.len()` columns (`<= SHUF_COL_TILE`) into
/// `accs` using 4-pair `vpshufb` + `vpaddb` batches (`4 * 63 = 252 <= 255`) widened to `u16`
/// (`256 * 63 = 16_128 <= 65_535`). Uses AVX2 only; never executes AVX-512 instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accum_tile_shuf_avx2(
    bufs: &[[u8; BYTES_PER_COL]],
    tabs: &[PairTable3LiftShufAvx2],
    accs: &mut [Acc3LiftsShuf],
    init_zero: bool,
) {
    use core::arch::x86_64::*;

    debug_assert_eq!(bufs.len(), accs.len());
    debug_assert_eq!(tabs.len(), JL_PAIRS);
    let m03 = _mm_set1_epi8(0x03);
    let m0c = _mm_set1_epi8(0x0C);
    let m00ff = _mm256_set1_epi16(0x00FF);
    let tile_len = bufs.len();

    for blk in 0..(JL_PAIRS / 4) {
        let p_base = blk * 4;
        let t0 = tabs.get_unchecked(p_base);
        let t1 = tabs.get_unchecked(p_base + 1);
        let t2 = tabs.get_unchecked(p_base + 2);
        let t3 = tabs.get_unchecked(p_base + 3);
        let first_write = init_zero && blk == 0;

        for col_i in 0..tile_len {
            let bptr = bufs.get_unchecked(col_i).as_ptr();
            let mut idx01 = [_mm256_setzero_si256(); 4];
            let mut idx23 = [_mm256_setzero_si256(); 4];
            for q in 0..4 {
                let off = (p_base + q) * 32;
                let b0 = _mm_loadu_si128(bptr.add(off) as *const __m128i);
                let b1 = _mm_loadu_si128(bptr.add(off + 16) as *const __m128i);
                let i0 = _mm_or_si128(
                    _mm_and_si128(b0, m03),
                    _mm_and_si128(_mm_slli_epi16::<2>(b1), m0c),
                );
                let i1 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<2>(b0), m03),
                    _mm_and_si128(b1, m0c),
                );
                let i2 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(b0), m03),
                    _mm_and_si128(_mm_srli_epi16::<2>(b1), m0c),
                );
                let i3 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(b0), m03),
                    _mm_and_si128(_mm_srli_epi16::<4>(b1), m0c),
                );
                idx01[q] = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(i0), i1);
                idx23[q] = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(i2), i3);
            }

            let acc = accs.get_unchecked_mut(col_i);
            for k in 0..JL_LIFTS {
                let l0 = &t0.t[k].limbs;
                let l1 = &t1.t[k].limbs;
                let l2 = &t2.t[k].limbs;
                let l3 = &t3.t[k].limbs;
                for (sp, idxs) in [&idx01, &idx23].into_iter().enumerate() {
                    let i0 = idxs[0];
                    let i1 = idxs[1];
                    let i2 = idxs[2];
                    let i3 = idxs[3];
                    let ev_dst = &mut acc.ev[k][sp];
                    let od_dst = &mut acc.od[k][sp];
                    for l in 0..SHUF_LIMBS {
                        let mut s = _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(
                                _mm_load_si128(l0[l].as_ptr() as *const __m128i),
                            ),
                            i0,
                        );
                        s = _mm256_add_epi8(
                            s,
                            _mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(
                                    _mm_load_si128(l1[l].as_ptr() as *const __m128i),
                                ),
                                i1,
                            ),
                        );
                        s = _mm256_add_epi8(
                            s,
                            _mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(
                                    _mm_load_si128(l2[l].as_ptr() as *const __m128i),
                                ),
                                i2,
                            ),
                        );
                        s = _mm256_add_epi8(
                            s,
                            _mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(
                                    _mm_load_si128(l3[l].as_ptr() as *const __m128i),
                                ),
                                i3,
                            ),
                        );
                        let ev = _mm256_and_si256(s, m00ff);
                        let od = _mm256_srli_epi16::<8>(s);
                        let ep = ev_dst[l].as_mut_ptr() as *mut __m256i;
                        let op = od_dst[l].as_mut_ptr() as *mut __m256i;
                        if first_write {
                            _mm256_store_si256(ep, ev);
                            _mm256_store_si256(op, od);
                        } else {
                            _mm256_store_si256(ep, _mm256_add_epi16(_mm256_load_si256(ep), ev));
                            _mm256_store_si256(op, _mm256_add_epi16(_mm256_load_si256(op), od));
                        }
                    }
                }
            }
        }
    }
}

/// Vectorized exact reduction modulo `P` of 4 lanes of `sum_{l=0}^{10} limbs[l] * 2^{6l}` where
/// `limbs[0..10] <= 256 * 63 = 16_128` and `limbs[10] <= 256 * 15 = 3_840` (AVX2 only).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce_11x6_4lanes_avx2(
    limbs: &[[u16; 16]; SHUF_LIMBS],
    u16_off: usize,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;

    const EPSILON: u64 = (1u64 << 32) + 31;
    const SIGN_BIT: i64 = i64::MIN;
    let v_p = _mm256_set1_epi64x(P as i64);
    let v_eps = _mm256_set1_epi64x(EPSILON as i64);
    let v_sign = _mm256_set1_epi64x(SIGN_BIT);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);
    let m16 = _mm256_set1_epi64x(0xFFFF);

    macro_rules! load4 {
        ($l:expr) => {
            _mm256_cvtepu16_epi64(_mm_loadl_epi64(
                limbs[$l].as_ptr().add(u16_off) as *const __m128i,
            ))
        };
    }

    let x0 = _mm256_add_epi64(
        _mm256_add_epi64(load4!(0), _mm256_slli_epi64::<6>(load4!(1))),
        _mm256_add_epi64(
            _mm256_slli_epi64::<12>(load4!(2)),
            _mm256_slli_epi64::<18>(load4!(3)),
        ),
    );
    let x1 = _mm256_add_epi64(
        _mm256_add_epi64(load4!(4), _mm256_slli_epi64::<6>(load4!(5))),
        _mm256_add_epi64(
            _mm256_slli_epi64::<12>(load4!(6)),
            _mm256_slli_epi64::<18>(load4!(7)),
        ),
    );
    let x2 = _mm256_add_epi64(
        _mm256_add_epi64(load4!(8), _mm256_slli_epi64::<6>(load4!(9))),
        _mm256_slli_epi64::<12>(load4!(10)),
    );

    // base < 2^56; x2 < 2^24 -> x2 >> 16 <= 255 -> hi <= 256.
    let base = _mm256_add_epi64(x0, _mm256_slli_epi64::<24>(x1));
    let x2_lo = _mm256_slli_epi64::<48>(_mm256_and_si256(x2, m16));
    let lo64 = _mm256_add_epi64(base, x2_lo);
    let c1 = _mm256_cmpgt_epi64(
        _mm256_xor_si256(base, v_sign),
        _mm256_xor_si256(lo64, v_sign),
    );
    let hi = _mm256_sub_epi64(_mm256_srli_epi64::<16>(x2), c1);

    // hi <= 256 -> hi * (2^32 + 31) = (hi << 32) + (hi << 5) - hi < 2^41.
    let hi_fold = _mm256_sub_epi64(
        _mm256_add_epi64(_mm256_slli_epi64::<32>(hi), _mm256_slli_epi64::<5>(hi)),
        hi,
    );
    let s2 = _mm256_add_epi64(lo64, hi_fold);
    let c2 = _mm256_cmpgt_epi64(
        _mm256_xor_si256(lo64, v_sign),
        _mm256_xor_si256(s2, v_sign),
    );
    let s3 = _mm256_add_epi64(s2, _mm256_and_si256(c2, v_eps));
    let ge_p = _mm256_cmpgt_epi64(_mm256_xor_si256(s3, v_sign), v_pm1_sign);
    _mm256_sub_epi64(s3, _mm256_and_si256(ge_p, v_p))
}

/// AVX2 11x6-bit `vpshufb` + `vpaddb` three-lift kernel: bit-identical to the scalar, `vpermd`,
/// and AVX-512 kernels without executing any `vpermd` or AVX-512 instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn aggregate_three_lifts_range_avx2_shuf_with_scratch(
    keys: &[Aes256Key; JL_MAPS],
    tabs: &[Vec<PairTable3LiftShufAvx2>; JL_MAPS],
    col_lo: usize,
    dst0: &mut [Rq],
    dst1: &mut [Rq],
    dst2: &mut [Rq],
    bufs: &mut [[u8; BYTES_PER_COL]; SHUF_COL_TILE],
    accs: &mut [Acc3LiftsShuf; SHUF_COL_TILE],
) {
    use core::arch::x86_64::*;

    let len = dst0.len();
    let v_zero = _mm256_setzero_si256();
    let v_p = _mm256_set1_epi64x(P as i64);

    let mut tile_off = 0usize;
    while tile_off < len {
        let tile_len = (len - tile_off).min(SHUF_COL_TILE);

        for t in 0..tile_len {
            fill_col_bytes(&keys[0], col_lo + tile_off + t, &mut bufs[t]);
        }
        accum_tile_shuf_avx2(&bufs[..tile_len], &tabs[0], &mut accs[..tile_len], true);

        for t in 0..tile_len {
            fill_col_bytes(&keys[1], col_lo + tile_off + t, &mut bufs[t]);
        }
        accum_tile_shuf_avx2(&bufs[..tile_len], &tabs[1], &mut accs[..tile_len], false);

        for t in 0..tile_len {
            let acc = &accs[t];
            let off = tile_off + t;
            let dsts = [&mut dst0[off], &mut dst1[off], &mut dst2[off]];
            for (k, dst) in dsts.into_iter().enumerate() {
                let mut coeffs = [F::ZERO; D];
                let mut neg_tmp = [0u64; 4];
                for sp in 0..2 {
                    for (is_odd, limbs) in [(0usize, &acc.ev[k][sp]), (1usize, &acc.od[k][sp])] {
                        for sub in 0..2 {
                            let s = 2 * sp + sub;
                            for half4 in 0..2 {
                                let u16_off = sub * 8 + half4 * 4;
                                let v = reduce_11x6_4lanes_avx2(limbs, u16_off);
                                if s == 0 && is_odd == 0 && half4 == 0 {
                                    coeffs[0] =
                                        F(_mm_cvtsi128_si64(_mm256_castsi256_si128(v)) as u64);
                                }
                                let is_zero = _mm256_cmpeq_epi64(v, v_zero);
                                let neg_v = _mm256_andnot_si256(is_zero, _mm256_sub_epi64(v_p, v));
                                _mm256_storeu_si256(neg_tmp.as_mut_ptr() as *mut __m256i, neg_v);
                                for lane in 0..4 {
                                    let g = (half4 * 4 + lane) * 2 + is_odd;
                                    let c = g * 4 + s;
                                    if c != 0 {
                                        coeffs[D - c] = F(neg_tmp[lane]);
                                    }
                                }
                            }
                        }
                    }
                }
                *dst = Rq(coeffs);
            }
        }

        tile_off += tile_len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn aggregate_three_lifts_range_avx2_shuf(
    keys: &[Aes256Key; JL_MAPS],
    tabs: &[Vec<PairTable3LiftShufAvx2>; JL_MAPS],
    col_lo: usize,
    dst0: &mut [Rq],
    dst1: &mut [Rq],
    dst2: &mut [Rq],
) {
    let mut bufs = Box::new([[0u8; BYTES_PER_COL]; SHUF_COL_TILE]);
    let mut accs = Box::new([Acc3LiftsShuf::ZERO; SHUF_COL_TILE]);
    aggregate_three_lifts_range_avx2_shuf_with_scratch(
        keys,
        tabs,
        col_lo,
        dst0,
        dst1,
        dst2,
        &mut bufs,
        &mut accs,
    );
}

/// Reusable per-worker scratch workspace for [`ThreeLiftExpander::fill_slice`] (heap-allocated
/// once per worker thread to keep L1D-tiled expansion allocation-free per tile).
pub struct ThreeLiftScratch {
    #[cfg(target_arch = "x86_64")]
    bufs0: [[u8; BYTES_PER_COL]; AVX512_LIFT_TILE],
    #[cfg(target_arch = "x86_64")]
    bufs1: [[u8; BYTES_PER_COL]; AVX512_LIFT_TILE],
    #[cfg(target_arch = "x86_64")]
    acc_avx512: [[[[u32; 16]; 3]; 4]; AVX512_LIFT_TILE],
    #[cfg(target_arch = "x86_64")]
    acc_shuf: [Acc3LiftsShuf; SHUF_COL_TILE],
    bufs_scalar: [[u8; BYTES_PER_COL]; LIFT_COL_TILE],
    acc_scalar: [[[u128; D]; JL_LIFTS]; LIFT_COL_TILE],
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    packed: Box<PackedLiftScratch>,
}

impl ThreeLiftScratch {
    /// Allocate a zero-initialized scratch workspace on the heap (one per worker thread).
    pub fn new_boxed() -> Box<Self> {
        Box::new(Self {
            #[cfg(target_arch = "x86_64")]
            bufs0: [[0u8; BYTES_PER_COL]; AVX512_LIFT_TILE],
            #[cfg(target_arch = "x86_64")]
            bufs1: [[0u8; BYTES_PER_COL]; AVX512_LIFT_TILE],
            #[cfg(target_arch = "x86_64")]
            acc_avx512: [[[[0u32; 16]; 3]; 4]; AVX512_LIFT_TILE],
            #[cfg(target_arch = "x86_64")]
            acc_shuf: [Acc3LiftsShuf::ZERO; SHUF_COL_TILE],
            bufs_scalar: [[0u8; BYTES_PER_COL]; LIFT_COL_TILE],
            acc_scalar: [[[0u128; D]; JL_LIFTS]; LIFT_COL_TILE],
            #[cfg(any(
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            packed: PackedLiftScratch::new_boxed(),
        })
    }
}

/// Precomputed two-map three-lift JL expander supporting streaming L1-tiled expansion into
/// small caller-provided column slices (used to fuse JL expansion with aggregation or NTT/inner
/// products without materializing full `3 * num_vars` lift vectors).
pub struct ThreeLiftExpander {
    keys: [Aes256Key; JL_MAPS],
    #[cfg(target_arch = "x86_64")]
    pair_tabs: Option<[[Vec<PairTable3x22>; JL_LIFTS]; JL_MAPS]>,
    #[cfg(target_arch = "x86_64")]
    pair_tabs_avx2_shuf: Option<[Vec<PairTable3LiftShufAvx2>; JL_MAPS]>,
    quad_tabs: Option<[Vec<[[u64; JL_LIFTS]; 256]>; JL_MAPS]>,
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    packed_tabs: Option<Vec<PackedQuadTable>>,
}

impl ThreeLiftExpander {
    /// Validate canonicality of `omegas` and precompute AES round keys and lookup tables.
    pub fn new(
        seeds: &[[u8; 32]; JL_MAPS],
        nonces: [u8; JL_MAPS],
        omegas: &[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS],
    ) -> Self {
        for k in 0..JL_LIFTS {
            for iota in 0..JL_MAPS {
                for (j, &w) in omegas[k][iota].iter().enumerate() {
                    assert!(
                        w.0 < P,
                        "ThreeLiftExpander::new: omega[{k}][{iota}][{j}] = {} is not canonical (< P)",
                        w.0
                    );
                }
            }
        }
        let keys = [
            derive_jl_key(&seeds[0], nonces[0]),
            derive_jl_key(&seeds[1], nonces[1]),
        ];
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx512_allowed() {
            return Self {
                keys,
                pair_tabs: Some(build_three_lift_pair_tables_avx512(omegas)),
                pair_tabs_avx2_shuf: None,
                quad_tabs: None,
            };
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            return Self {
                keys,
                pair_tabs: None,
                pair_tabs_avx2_shuf: Some(build_three_lift_shuf_tables_avx2(omegas)),
                quad_tabs: None,
            };
        }
        #[cfg(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        if packed_lift_enabled() {
            return Self {
                keys,
                quad_tabs: None,
                packed_tabs: Some(build_three_lift_packed_tables(omegas)),
            };
        }
        Self {
            keys,
            #[cfg(target_arch = "x86_64")]
            pair_tabs: None,
            #[cfg(target_arch = "x86_64")]
            pair_tabs_avx2_shuf: None,
            quad_tabs: Some(build_three_lift_quad_tables(omegas)),
            #[cfg(any(
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            packed_tabs: None,
        }
    }

    /// Expand columns `col_lo .. col_lo + dst0.len()` of all three JL lift vectors into
    /// `(dst0, dst1, dst2)` using caller-provided thread-local `scratch`.
    pub fn fill_slice(
        &self,
        col_lo: usize,
        dst0: &mut [Rq],
        dst1: &mut [Rq],
        dst2: &mut [Rq],
        scratch: &mut ThreeLiftScratch,
    ) {
        debug_assert_eq!(dst0.len(), dst1.len());
        debug_assert_eq!(dst0.len(), dst2.len());
        let len = dst0.len();
        if len == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx512_allowed() {
            if let Some(ref pair_tabs) = self.pair_tabs {
                // SAFETY: `crate::simd::avx512_allowed()` verified AVX-512F support.
                unsafe {
                    aggregate_three_lifts_range_avx512_with_scratch(
                        &self.keys,
                        pair_tabs,
                        col_lo,
                        dst0,
                        dst1,
                        dst2,
                        &mut scratch.bufs0,
                        &mut scratch.bufs1,
                        &mut scratch.acc_avx512,
                    );
                }
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            if let Some(ref shuf_tabs) = self.pair_tabs_avx2_shuf {
                // SAFETY: `crate::simd::avx2_allowed()` verified AVX2 support.
                unsafe {
                    aggregate_three_lifts_range_avx2_shuf_with_scratch(
                        &self.keys,
                        shuf_tabs,
                        col_lo,
                        dst0,
                        dst1,
                        dst2,
                        &mut scratch.bufs0,
                        &mut scratch.acc_shuf,
                    );
                }
                return;
            }
        }

        #[cfg(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        if let Some(ref packed_tabs) = self.packed_tabs {
            aggregate_three_lifts_range_packed(
                &self.keys,
                packed_tabs,
                col_lo,
                dst0,
                dst1,
                dst2,
                &mut scratch.packed,
            );
            return;
        }

        let quad_tabs = self.quad_tabs.as_ref().expect("quad_tabs missing");
        let bufs = &mut scratch.bufs_scalar;
        let acc = &mut scratch.acc_scalar;
        for iota in 0..JL_MAPS {
            let key = &self.keys[iota];
            let tabs_iota = &quad_tabs[iota];
            let mut tile_off = 0usize;
            while tile_off < len {
                let tile_len = (len - tile_off).min(LIFT_COL_TILE);
                for t in 0..tile_len {
                    acc[t] = [[0u128; D]; JL_LIFTS];
                    fill_col_bytes(key, col_lo + tile_off + t, &mut bufs[t]);
                }
                for q in 0..JL_QUADS {
                    let tab = &tabs_iota[q];
                    let off0 = (4 * q) * BYTES_PER_RING;
                    let off1 = off0 + BYTES_PER_RING;
                    let off2 = off1 + BYTES_PER_RING;
                    let off3 = off2 + BYTES_PER_RING;
                    for t in 0..tile_len {
                        let b = &bufs[t];
                        let a = &mut acc[t];
                        for g in 0..BYTES_PER_RING {
                            let b0 = b[off0 + g] as usize;
                            let b1 = b[off1 + g] as usize;
                            let b2 = b[off2 + g] as usize;
                            let b3 = b[off3 + g] as usize;
                            let k = g * 4;

                            let idx0 =
                                (b0 & 3) | ((b1 & 3) << 2) | ((b2 & 3) << 4) | ((b3 & 3) << 6);
                            let e0 = tab[idx0];
                            a[0][k] += e0[0] as u128;
                            a[1][k] += e0[1] as u128;
                            a[2][k] += e0[2] as u128;

                            let idx1 = ((b0 >> 2) & 3)
                                | (((b1 >> 2) & 3) << 2)
                                | (((b2 >> 2) & 3) << 4)
                                | (((b3 >> 2) & 3) << 6);
                            let e1 = tab[idx1];
                            a[0][k + 1] += e1[0] as u128;
                            a[1][k + 1] += e1[1] as u128;
                            a[2][k + 1] += e1[2] as u128;

                            let idx2 = ((b0 >> 4) & 3)
                                | (((b1 >> 4) & 3) << 2)
                                | (((b2 >> 4) & 3) << 4)
                                | (((b3 >> 4) & 3) << 6);
                            let e2 = tab[idx2];
                            a[0][k + 2] += e2[0] as u128;
                            a[1][k + 2] += e2[1] as u128;
                            a[2][k + 2] += e2[2] as u128;

                            let idx3 = (b0 >> 6)
                                | ((b1 >> 6) << 2)
                                | ((b2 >> 6) << 4)
                                | ((b3 >> 6) << 6);
                            let e3 = tab[idx3];
                            a[0][k + 3] += e3[0] as u128;
                            a[1][k + 3] += e3[1] as u128;
                            a[2][k + 3] += e3[2] as u128;
                        }
                    }
                }
                for t in 0..tile_len {
                    let off = tile_off + t;
                    let dsts = [&mut dst0[off], &mut dst1[off], &mut dst2[off]];
                    if iota == 0 {
                        for k in 0..JL_LIFTS {
                            let mut coeffs = [F::ZERO; D];
                            coeffs[0] = reduce_u128(acc[t][k][0]);
                            for c in 1..D {
                                coeffs[D - c] = reduce_u128(acc[t][k][c]).neg();
                            }
                            *dsts[k] = Rq(coeffs);
                        }
                    } else {
                        for k in 0..JL_LIFTS {
                            let d = &mut dsts[k].0;
                            d[0] = d[0].add(reduce_u128(acc[t][k][0]));
                            for c in 1..D {
                                d[D - c] = d[D - c].sub(reduce_u128(acc[t][k][c]));
                            }
                        }
                    }
                }
                tile_off += tile_len;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
thread_local! {
    /// Per-thread scratch of the packed lift kernel (pool workers are persistent).
    static PACKED_SCRATCH: std::cell::RefCell<Box<PackedLiftScratch>> =
        std::cell::RefCell::new(PackedLiftScratch::new_boxed());
}

/// Parallel version of `aggregate_two_maps_three_lifts` over disjoint column slices, producing
/// bit-identical output for every thread count `>= 1` in `O(n)` memory.
pub fn aggregate_two_maps_three_lifts_with_threads(
    seeds: &[[u8; 32]; JL_MAPS],
    nonces: [u8; JL_MAPS],
    omegas: &[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS],
    n: usize,
    threads: usize,
) -> [Vec<Rq>; JL_LIFTS] {
    for k in 0..JL_LIFTS {
        for iota in 0..JL_MAPS {
            for (j, &w) in omegas[k][iota].iter().enumerate() {
                assert!(
                    w.0 < P,
                    "aggregate_two_maps_three_lifts: omega[{k}][{iota}][{j}] = {} is not canonical (< P)",
                    w.0
                );
            }
        }
    }

    if n == 0 {
        return [Vec::new(), Vec::new(), Vec::new()];
    }

    let keys = [
        derive_jl_key(&seeds[0], nonces[0]),
        derive_jl_key(&seeds[1], nonces[1]),
    ];
    let mut out0 = vec![Rq::zero(); n];
    let mut out1 = vec![Rq::zero(); n];
    let mut out2 = vec![Rq::zero(); n];

    let workers = threads.max(1).min(n);

    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx512_allowed() {
        let pair_tabs = build_three_lift_pair_tables_avx512(omegas);
        if workers <= 1 || n < 64 {
            // SAFETY: AVX-512F support was detected above.
            unsafe {
                aggregate_three_lifts_range_avx512(
                    &keys, &pair_tabs, 0, &mut out0, &mut out1, &mut out2,
                );
            }
            return [out0, out1, out2];
        }
        let chunk = n.div_ceil(workers);
        let keys_ref = &keys;
        let tabs_ref = &pair_tabs;
        let items: Vec<(&mut [Rq], &mut [Rq], &mut [Rq])> = out0
            .chunks_mut(chunk)
            .zip(out1.chunks_mut(chunk))
            .zip(out2.chunks_mut(chunk))
            .map(|((s0, s1), s2)| (s0, s1, s2))
            .collect();
        crate::pool::par_for_each(workers, items, |idx, (s0, s1, s2)| {
            let col_lo = idx * chunk;
            // SAFETY: AVX-512F support was detected above.
            unsafe {
                aggregate_three_lifts_range_avx512(keys_ref, tabs_ref, col_lo, s0, s1, s2);
            }
        });
        return [out0, out1, out2];
    }

    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        let shuf_tabs = build_three_lift_shuf_tables_avx2(omegas);
        if workers <= 1 || n < 64 {
            // SAFETY: AVX2 support was verified above.
            unsafe {
                aggregate_three_lifts_range_avx2_shuf(
                    &keys, &shuf_tabs, 0, &mut out0, &mut out1, &mut out2,
                );
            }
            return [out0, out1, out2];
        }
        let chunk = n.div_ceil(workers);
        let keys_ref = &keys;
        let tabs_ref = &shuf_tabs;
        let items: Vec<(&mut [Rq], &mut [Rq], &mut [Rq])> = out0
            .chunks_mut(chunk)
            .zip(out1.chunks_mut(chunk))
            .zip(out2.chunks_mut(chunk))
            .map(|((s0, s1), s2)| (s0, s1, s2))
            .collect();
        crate::pool::par_for_each(workers, items, |idx, (s0, s1, s2)| {
            let col_lo = idx * chunk;
            // SAFETY: AVX2 support was verified above.
            unsafe {
                aggregate_three_lifts_range_avx2_shuf(keys_ref, tabs_ref, col_lo, s0, s1, s2);
            }
        });
        return [out0, out1, out2];
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if packed_lift_enabled() {
        let tabs = build_three_lift_packed_tables(omegas);
        let mut scratch = PackedLiftScratch::new_boxed();
        aggregate_three_lifts_range_packed(
            &keys,
            &tabs,
            0,
            &mut out0,
            &mut out1,
            &mut out2,
            &mut scratch,
        );
        return [out0, out1, out2];
    }

    #[cfg(target_arch = "aarch64")]
    if packed_lift_enabled() {
        let tabs = build_three_lift_packed_tables(omegas);
        // Fixed-size column chunks (a multiple of the kernel tile) claimed through the pool, so
        // slower cores take fewer chunks instead of delaying a fixed share.
        const CHUNK: usize = 32 * PACKED_TILE;
        let items: Vec<_> = out0
            .chunks_mut(CHUNK)
            .zip(out1.chunks_mut(CHUNK))
            .zip(out2.chunks_mut(CHUNK))
            .collect();
        let keys_ref = &keys;
        let tabs_ref = &tabs[..];
        crate::pool::par_for_each(workers, items, |idx, ((s0, s1), s2)| {
            PACKED_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                aggregate_three_lifts_range_packed(
                    keys_ref,
                    tabs_ref,
                    idx * CHUNK,
                    s0,
                    s1,
                    s2,
                    &mut scratch,
                );
            });
        });
        return [out0, out1, out2];
    }

    let quad_tabs = build_three_lift_quad_tables(omegas);
    if workers <= 1 || n < 64 {
        aggregate_three_lifts_range(&keys, &quad_tabs, 0, &mut out0, &mut out1, &mut out2);
        return [out0, out1, out2];
    }

    let chunk = n.div_ceil(workers);
    let keys_ref = &keys;
    let tabs_ref = &quad_tabs;
    thread::scope(|scope| {
        for (idx, ((s0, s1), s2)) in out0
            .chunks_mut(chunk)
            .zip(out1.chunks_mut(chunk))
            .zip(out2.chunks_mut(chunk))
            .enumerate()
        {
            let col_lo = idx * chunk;
            scope.spawn(move || {
                aggregate_three_lifts_range(keys_ref, tabs_ref, col_lo, s0, s1, s2);
            });
        }
    });
    [out0, out1, out2]
}

/// Stream both projection maps once to compute all three conjugated lift vectors
/// `lifts[k] = sum_{j=0}^{255} (omegas[k][0][j] * phi_{0,j} + omegas[k][1][j] * phi_{1,j})`
/// for `k in 0..3`, using `O(n)` memory without materializing either `256 x 64n` matrix.
///
/// Panics if any entry of `omegas` is non-canonical (`>= P`).
pub fn aggregate_two_maps_three_lifts(
    seeds: &[[u8; 32]; JL_MAPS],
    nonces: [u8; JL_MAPS],
    omegas: &[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS],
    n: usize,
) -> [Vec<Rq>; JL_LIFTS] {
    aggregate_two_maps_three_lifts_with_threads(seeds, nonces, omegas, n, default_threads())
}

// ============================================================================
// Signed i32 JL projection and bimodal Rej_0 masked 512-row JL
// ============================================================================

/// Stacked row count of the zero-knowledge bimodal JL map (`2 * 256 = 512`).
pub const JL_ZK_ROWS: usize = JL_MAPS * JL_ROWS;

/// Number of 64-coefficient ring elements packing a 512-entry JL mask vector (`512 / 64 = 8`).
pub const JL_ZK_RINGS: usize = JL_ZK_ROWS / D;

const _: () = assert!(JL_ZK_RINGS * D == JL_ZK_ROWS);

/// Fixed AES-CTR nonce used for zero-knowledge bimodal JL projection maps.
pub const JL_ZK_NONCE: u8 = 0;

/// Default local retry cap `T_max` for committed-sign bimodal `Rej_0` JL projection.
pub const JL_REJ0_MAX_TRIES: usize = 400;

/// Squared scaling factor `551` in the 512-row sub-Gaussian threshold `B_Pi = ceil(sqrt(551) * beta)`.
pub const JL_B_PI_SQ_FACTOR: u128 = 551;

/// Rational `gamma_JL = 0.80 = 4 / 5` for level 1 (`M ~= 2.1842`).
pub const JL_GAMMA_LEVEL1: (u64, u64) = (4, 5);

/// Rational `gamma_JL = 1.25 = 5 / 4` for levels 2..7 (`M ~= 1.3771`).
pub const JL_GAMMA_LEVEL2_TO_7: (u64, u64) = (5, 4);

const ZK_JL_SEED_LABELS: [&[u8]; JL_MAPS] = [b"zk-jl-seed-0", b"zk-jl-seed-1"];
const ZK_JL_COMMIT_LABEL: &[u8] = b"zk-jl-u-commit";
const ZK_JL_PROJ_LABEL: &[u8] = b"zk-jl-proj";

/// Build the 256-entry Four-Russians byte lookup table for a four-tuple of `i32` entries.
///
/// Using `i64` entries avoids overflow even at `i32::MIN` (`|tab[b]| <= 4 * 2^31 = 2^33`),
/// and summing 16 bytes per ring element stays within `2^37`, never overflowing `i64`.
#[inline]
fn build_byte_table_i32(y0: i32, y1: i32, y2: i32, y3: i32) -> [i64; 256] {
    let a = y0 as i64;
    let b = y1 as i64;
    let c = y2 as i64;
    let d = y3 as i64;

    let t0 = [0, a, 0, -a];
    let t1 = [0, b, 0, -b];
    let t2 = [0, c, 0, -c];
    let t3 = [0, d, 0, -d];

    let mut lo = [0i64; 16];
    for s1 in 0..4 {
        for s0 in 0..4 {
            lo[(s1 << 2) | s0] = t0[s0] + t1[s1];
        }
    }

    let mut hi = [0i64; 16];
    for s3 in 0..4 {
        for s2 in 0..4 {
            hi[(s3 << 2) | s2] = t2[s2] + t3[s3];
        }
    }

    let mut tab = [0i64; 256];
    for h in 0..16 {
        let hv = hi[h];
        let base = h << 4;
        for l in 0..16 {
            tab[base | l] = hv + lo[l];
        }
    }
    tab
}

/// Accumulate `Pi[:, col_lo..col_lo + y_slice.len()] * y_slice` for `i32` witnesses into `[i64; 256]`.
fn project_column_range_i32(key: &Aes256Key, col_lo: usize, y_slice: &[[i32; D]]) -> [i64; JL_ROWS] {
    let mut acc = [0i64; JL_ROWS];
    let mut buf = [0u8; BYTES_PER_COL];
    let mut tables = [[0i64; 256]; BYTES_PER_RING];

    for (offset, y_col) in y_slice.iter().enumerate() {
        for g in 0..BYTES_PER_RING {
            let k = g * 4;
            tables[g] = build_byte_table_i32(y_col[k], y_col[k + 1], y_col[k + 2], y_col[k + 3]);
        }

        fill_col_bytes(key, col_lo + offset, &mut buf);

        for j in 0..JL_ROWS {
            let row_bytes = &buf[j * BYTES_PER_RING..(j + 1) * BYTES_PER_RING];
            let mut sum = 0i64;
            for g in 0..BYTES_PER_RING {
                sum += tables[g][row_bytes[g] as usize];
            }
            acc[j] += sum;
        }
    }
    acc
}

/// Compute `p = Pi * y in Z^256` for an `i32` witness vector using at most `threads` worker threads.
///
/// Reuses the same AES-256-CTR key derivation (`derive_jl_key`) and counter layout as
/// [`project_with_threads`], producing bit-identical results for every thread count `>= 1`.
pub fn project_i32_with_threads(
    seed: &[u8; 32],
    nonce: u8,
    y: &[[i32; D]],
    threads: usize,
) -> [i64; JL_ROWS] {
    if y.is_empty() {
        return [0i64; JL_ROWS];
    }

    let key = derive_jl_key(seed, nonce);
    let workers = threads.max(1).min(y.len());
    if workers == 1 {
        return project_column_range_i32(&key, 0, y);
    }

    let chunk_cols = y.len().div_ceil(workers);
    let mut total = [0i64; JL_ROWS];
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (idx, y_slice) in y.chunks(chunk_cols).enumerate() {
            let col_lo = idx * chunk_cols;
            let key_ref = &key;
            handles.push(scope.spawn(move || project_column_range_i32(key_ref, col_lo, y_slice)));
        }
        for handle in handles {
            let partial = handle.join().unwrap();
            for j in 0..JL_ROWS {
                total[j] += partial[j];
            }
        }
    });
    total
}

/// Compute `p = Pi * y in Z^256` for an `i32` witness vector using default thread parallelism.
pub fn project_i32(seed: &[u8; 32], nonce: u8, y: &[[i32; D]]) -> [i64; JL_ROWS] {
    project_i32_with_threads(seed, nonce, y, default_threads())
}

/// Exact squared Euclidean norm `||y||_2^2 = sum_{col,k} y[col][k]^2` of an `i32` witness vector.
pub fn witness_l2_sq_i32(y: &[[i32; D]]) -> u128 {
    let mut acc = 0u128;
    for poly in y {
        for &v in poly {
            let a = v.unsigned_abs() as u128;
            acc = acc
                .checked_add(a * a)
                .expect("witness_l2_sq_i32 overflowed u128");
        }
    }
    acc
}

/// Stack two 256-row AES-CTR JL projections at fixed `nonce = 0` for an `i16` witness into `Z^512`,
/// fusing both maps into a single parallel pass over columns.
pub fn project_512_i16_with_threads(
    seeds: &[[u8; 32]; JL_MAPS],
    y: &[[i16; D]],
    threads: usize,
) -> [i64; JL_ZK_ROWS] {
    if y.is_empty() {
        return [0i64; JL_ZK_ROWS];
    }
    let keys = [
        derive_jl_key(&seeds[0], JL_ZK_NONCE),
        derive_jl_key(&seeds[1], JL_ZK_NONCE),
    ];
    let workers = threads.max(1).min(y.len());
    if workers <= 1 {
        return project_two_maps_column_range(&keys, 0, y);
    }

    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::needless_return)]
    {
        let mut total = [0i64; JL_ZK_ROWS];
        for partial in crate::pool::par_map_range(workers, y.len(), |lo, hi| {
            project_two_maps_column_range(&keys, lo, &y[lo..hi])
        }) {
            for j in 0..JL_ZK_ROWS {
                total[j] += partial[j];
            }
        }
        return total;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let chunk_cols = y.len().div_ceil(workers);
        let mut total = [0i64; JL_ZK_ROWS];
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for (idx, y_slice) in y.chunks(chunk_cols).enumerate() {
                let col_lo = idx * chunk_cols;
                let keys_ref = &keys;
                handles.push(scope.spawn(move || {
                    project_two_maps_column_range(keys_ref, col_lo, y_slice)
                }));
            }
            for handle in handles {
                let partial = handle.join().unwrap();
                for j in 0..JL_ZK_ROWS {
                    total[j] += partial[j];
                }
            }
        });
        total
    }
}

/// Stack two 256-row AES-CTR JL projections at fixed `nonce = 0` for an `i32` witness into `Z^512`,
/// fusing both maps into a single parallel pass sharing per-column byte tables.
pub fn project_512_i32_with_threads(
    seeds: &[[u8; 32]; JL_MAPS],
    y: &[[i32; D]],
    threads: usize,
) -> [i64; JL_ZK_ROWS] {
    if y.is_empty() {
        return [0i64; JL_ZK_ROWS];
    }
    let keys = [
        derive_jl_key(&seeds[0], JL_ZK_NONCE),
        derive_jl_key(&seeds[1], JL_ZK_NONCE),
    ];
    let run_range = |col_lo: usize, y_slice: &[[i32; D]]| -> [i64; JL_ZK_ROWS] {
        let mut out = [0i64; JL_ZK_ROWS];
        let mut buf = [0u8; BYTES_PER_COL];
        let mut tables = [[0i64; 256]; BYTES_PER_RING];
        for (offset, y_col) in y_slice.iter().enumerate() {
            for g in 0..BYTES_PER_RING {
                let k = g * 4;
                tables[g] = build_byte_table_i32(y_col[k], y_col[k + 1], y_col[k + 2], y_col[k + 3]);
            }
            let col = col_lo + offset;
            for iota in 0..JL_MAPS {
                fill_col_bytes(&keys[iota], col, &mut buf);
                let dst = &mut out[iota * JL_ROWS..(iota + 1) * JL_ROWS];
                for j in 0..JL_ROWS {
                    let row_bytes = &buf[j * BYTES_PER_RING..(j + 1) * BYTES_PER_RING];
                    let mut sum = 0i64;
                    for g in 0..BYTES_PER_RING {
                        sum += tables[g][row_bytes[g] as usize];
                    }
                    dst[j] += sum;
                }
            }
        }
        out
    };
    let workers = threads.max(1).min(y.len());
    if workers <= 1 {
        return run_range(0, y);
    }
    let chunk_cols = y.len().div_ceil(workers);
    let mut total = [0i64; JL_ZK_ROWS];
    let run_ref = &run_range;
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (idx, y_slice) in y.chunks(chunk_cols).enumerate() {
            let col_lo = idx * chunk_cols;
            handles.push(scope.spawn(move || run_ref(col_lo, y_slice)));
        }
        for handle in handles {
            let partial = handle.join().unwrap();
            for j in 0..JL_ZK_ROWS {
                total[j] += partial[j];
            }
        }
    });
    total
}

/// Exact integer `ceil(sqrt(x))` for `x: u128`.
#[inline]
fn ceil_isqrt_u128(x: u128) -> u128 {
    let r = x.isqrt();
    if r * r < x {
        r + 1
    } else {
        r
    }
}

/// Convert a signed integer `v` to its canonical residue in `F_P`.
#[inline]
fn i64_to_f_canon(v: i64) -> F {
    if v >= 0 {
        F::from_u64(v as u64)
    } else {
        F::from_u64(v.unsigned_abs()).neg()
    }
}

/// Public parameters governing committed-sign bimodal `Rej_0` 512-row JL projection.
///
/// All derived thresholds are computed strictly in exact integer arithmetic (zero floating-point):
/// - `b_pi = ceil(sqrt(551) * beta)`
/// - `sigma = ceil((gamma_num / gamma_den) * b_pi)`
/// - `rej_bound`: `M = exp(1 / (2 * gamma^2))`
/// - `b_p = floor(1.467 * sqrt(512) * sigma)`
/// - `b_p_inf = floor(14.52 * sigma)`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BimodalJlParams {
    /// Public witness Euclidean norm bound `beta >= 1`.
    pub beta: u64,
    /// Numerator of rational `gamma_JL = gamma_num / gamma_den`.
    pub gamma_num: u64,
    /// Denominator of rational `gamma_JL = gamma_num / gamma_den`.
    pub gamma_den: u64,
    /// Threshold `B_Pi = ceil(sqrt(551) * beta)` on `||Pi * Y||_2`.
    pub b_pi: u64,
    /// Discrete Gaussian width `sigma_JL = ceil(gamma_JL * B_Pi)`.
    pub sigma: u64,
    /// Exact repetition bound `M = exp(1 / (2 * gamma_JL^2))`.
    pub rej_bound: RejBound,
    /// Accepted projection Euclidean norm cap `B_p = floor(1.467 * sqrt(512) * sigma_JL)`.
    pub b_p: u64,
    /// Accepted projection infinity-norm cap `B_{p,inf} = floor(14.52 * sigma_JL)`.
    pub b_p_inf: u64,
    /// Maximum number of local `Rej_0` attempts before returning `None`.
    pub max_tries: usize,
}

impl BimodalJlParams {
    /// Fallible exact-integer constructor for arbitrary positive `beta` and rational
    /// `gamma = gamma_num / gamma_den`. Returns `None` if any parameter is zero or overflows.
    pub fn try_new(beta: u64, gamma_num: u64, gamma_den: u64) -> Option<Self> {
        Self::try_new_with_factor(beta, gamma_num, gamma_den, JL_B_PI_SQ_FACTOR)
    }

    /// [`Self::try_new`] with threshold `B_Pi = ceil(sqrt(b_pi_sq_factor) * beta)`
    /// ([`JL_RING_B_PI_SQ_FACTOR`] for the ring-negacyclic projection).
    pub fn try_new_with_factor(beta: u64, gamma_num: u64, gamma_den: u64, b_pi_sq_factor: u128) -> Option<Self> {
        if beta == 0 || gamma_num == 0 || gamma_den == 0 {
            return None;
        }
        let b_pi_sq_raw = b_pi_sq_factor
            .checked_mul(beta as u128)?
            .checked_mul(beta as u128)?;
        let b_pi_128 = ceil_isqrt_u128(b_pi_sq_raw);
        let b_pi = u64::try_from(b_pi_128).ok()?;

        let sigma_128 = (gamma_num as u128)
            .checked_mul(b_pi_128)?
            .div_ceil(gamma_den as u128);
        if sigma_128 == 0 || sigma_128 > (1u128 << 62) {
            return None;
        }
        let sigma = sigma_128 as u64;

        // Exact floor(1.467 * sqrt(512) * sigma) = floor(sqrt(floor(17216712 * sigma^2 / 15625))),
        // since (1467 / 1000)^2 * 512 = 17_216_712 / 15_625.
        let b_p_num = 17_216_712u128
            .checked_mul(sigma_128)?
            .checked_mul(sigma_128)?;
        let b_p = u64::try_from((b_p_num / 15_625u128).isqrt()).ok()?;

        // Exact floor(14.52 * sigma) = floor(363 * sigma / 25).
        let b_p_inf = u64::try_from(363u128.checked_mul(sigma_128)? / 25u128).ok()?;
        if b_p_inf > i64::MAX as u64 {
            return None;
        }

        let rej_bound = RejBound::for_rej0_gamma(gamma_num, gamma_den);
        Some(Self {
            beta,
            gamma_num,
            gamma_den,
            b_pi,
            sigma,
            rej_bound,
            b_p,
            b_p_inf,
            max_tries: JL_REJ0_MAX_TRIES,
        })
    }

    /// Construct exact-integer bimodal JL parameters for positive `beta` and rational `gamma`.
    ///
    /// Panics if any argument is zero or derived bounds overflow.
    pub fn new(beta: u64, gamma_num: u64, gamma_den: u64) -> Self {
        Self::try_new(beta, gamma_num, gamma_den)
            .expect("invalid or overflowing BimodalJlParams")
    }

    /// Level-1 bimodal JL parameters (`gamma_JL = 0.80 = 4/5`, `M ~= 2.1842`).
    pub fn level1(beta: u64) -> Self {
        Self::new(beta, JL_GAMMA_LEVEL1.0, JL_GAMMA_LEVEL1.1)
    }

    /// Levels 2..7 bimodal JL parameters (`gamma_JL = 1.25 = 5/4`, `M ~= 1.3771`).
    pub fn level2_to_7(beta: u64) -> Self {
        Self::new(beta, JL_GAMMA_LEVEL2_TO_7.0, JL_GAMMA_LEVEL2_TO_7.1)
    }

    /// Override the maximum number of local retry attempts (default [`JL_REJ0_MAX_TRIES`]).
    #[inline]
    pub const fn with_max_tries(mut self, max_tries: usize) -> Self {
        self.max_tries = max_tries;
        self
    }
}

/// Public parameters for a standalone blinded Ajtai JL mask-and-sign commitment
/// `u_JL = B_JL * (y_hat || b_hat) + B_{JL,blind} * r_JL in R_q^kappa`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BimodalJlCommitParams {
    /// Commitment rank `kappa`.
    pub kappa: usize,
    /// Balanced digit decomposition log-base `log_2(b)` in `1..=16`.
    pub digit_log_base: u32,
    /// Balanced digit count per ring element.
    pub digits: usize,
    /// Blinding alphabet bit width `ell_b in 2..=16` (`D_{ell_b} = [-2^(ell_b-1), 2^(ell_b-1)-1]`).
    pub blind_bits: u32,
    /// Number of blinding ring columns `m_blind`.
    pub blind_cols: usize,
    /// 256-bit PRG seed deriving the message matrix `B_JL in R_q^{kappa x (9 * digits)}`.
    pub seed_b_jl: [u8; 32],
    /// 256-bit PRG seed deriving the blinding matrix `B_{JL,blind} in R_q^{kappa x blind_cols}`.
    pub seed_b_jl_blind: [u8; 32],
}

impl BimodalJlCommitParams {
    /// Construct commitment parameters using the statistical-hiding Vandermonde-CRT column count
    /// `zk::crt_blind_cols(kappa, blind_bits)`.
    pub fn with_crt_blinding(
        kappa: usize,
        digit_log_base: u32,
        digits: usize,
        blind_bits: u32,
        seed_b_jl: [u8; 32],
        seed_b_jl_blind: [u8; 32],
    ) -> Self {
        assert!(kappa >= 1, "commitment rank kappa must be >= 1");
        assert!(
            (1..=16).contains(&digit_log_base) && digits >= 1,
            "invalid balanced gadget parameters"
        );
        assert!(
            (2..=16).contains(&blind_bits),
            "blind_bits for i16 blinding must lie in 2..=16"
        );
        Self {
            kappa,
            digit_log_base,
            digits,
            blind_bits,
            blind_cols: zk::crt_blind_cols(kappa, blind_bits),
            seed_b_jl,
            seed_b_jl_blind,
        }
    }

    /// Number of message columns `(8 + 1) * digits` committed by `B_JL`.
    #[inline]
    pub const fn msg_cols(&self) -> usize {
        (JL_ZK_RINGS + 1) * self.digits
    }
}

/// Public commitment and witness-side opening produced by a standalone blinded JL commitment trial.
#[derive(Clone, PartialEq, Eq)]
pub struct BimodalJlCommitment {
    /// Blinded Ajtai commitment `u_JL in R_q^kappa`.
    pub u_jl: Vec<Rq>,
    /// Balanced gadget decomposition of `y_mask` (`8 * digits` ring elements).
    pub y_hat: Vec<[i16; D]>,
    /// Balanced gadget decomposition of scalar sign `b in {-1, +1}` (`digits` ring elements).
    pub b_hat: Vec<[i16; D]>,
    /// Statistical-hiding blinding vector `r_JL in D_{blind_bits}^{blind_cols}`.
    pub r_blind: Vec<[i16; D]>,
}

impl core::fmt::Debug for BimodalJlCommitment {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BimodalJlCommitment")
            .field("u_jl_len", &self.u_jl.len())
            .field("y_hat_len", &self.y_hat.len())
            .field("b_hat_len", &self.b_hat.len())
            .field("r_blind_len", &self.r_blind.len())
            .finish()
    }
}

/// Precomputed NTT-domain committer for repeated local `Rej_0` trials of a standalone
/// blinded Ajtai commitment `u_JL = B_JL * (y_hat || b_hat) + B_{JL,blind} * r_JL`.
///
/// Precomputing `[B_JL | B_{JL,blind}]` in NTT form once amortizes matrix expansion across
/// local rejection retries and executes every trial with branchless NTT MACs.
#[derive(Clone)]
pub struct BimodalJlCommitter {
    params: BimodalJlCommitParams,
    b_jl_ntt: Vec<Vec<RqNtt>>,
    b_blind_ntt: Vec<Vec<RqNtt>>,
}

impl BimodalJlCommitter {
    /// Expand and pre-transform `B_JL` and `B_{JL,blind}` into NTT form once.
    pub fn new(params: BimodalJlCommitParams) -> Self {
        assert!(params.kappa >= 1, "kappa must be >= 1");
        assert!(
            (1..=16).contains(&params.digit_log_base) && params.digits >= 1,
            "invalid gadget parameters"
        );
        assert!(
            (2..=16).contains(&params.blind_bits) && params.blind_cols >= 1,
            "invalid blinding parameters"
        );
        let msg_cols = params.msg_cols();
        let key_msg = Aes128Key::from_seed_256_ntt(&params.seed_b_jl);
        let key_blind = Aes128Key::from_seed_256_ntt(&params.seed_b_jl_blind);

        let mut b_jl_ntt = Vec::with_capacity(params.kappa);
        let mut b_blind_ntt = Vec::with_capacity(params.kappa);
        for row in 0..params.kappa {
            let mut row_msg = Vec::with_capacity(msg_cols);
            for col in 0..msg_cols {
                row_msg.push(key_msg.expand_rq_ntt(row, col));
            }
            b_jl_ntt.push(row_msg);

            let mut row_blind = Vec::with_capacity(params.blind_cols);
            for col in 0..params.blind_cols {
                row_blind.push(key_blind.expand_rq_ntt(row, col));
            }
            b_blind_ntt.push(row_blind);
        }

        Self {
            params,
            b_jl_ntt,
            b_blind_ntt,
        }
    }

    /// Access the commitment parameters.
    #[inline]
    pub fn params(&self) -> &BimodalJlCommitParams {
        &self.params
    }

    /// Decompose `(y_mask, sign)`, draw fresh CRT blinding `r_blind`, compute `u_JL`, and return
    /// the full commitment and witness-side opening.
    pub fn commit(
        &self,
        y_mask: &[i64; JL_ZK_ROWS],
        sign: i8,
        rng: &mut impl ZkRng,
    ) -> BimodalJlCommitment {
        let (y_hat, b_hat) =
            decompose_jl_mask_and_sign(y_mask, sign, self.params.digit_log_base, self.params.digits);
        let r_blind = zk::sample_crt_blinding_i16(rng, self.params.blind_bits, self.params.blind_cols);

        let mut msg_ntt = Vec::with_capacity(self.params.msg_cols());
        for poly in &y_hat {
            msg_ntt.push(RqNtt::forward_i16(poly));
        }
        for poly in &b_hat {
            msg_ntt.push(RqNtt::forward_i16(poly));
        }
        let mut blind_ntt = Vec::with_capacity(self.params.blind_cols);
        for poly in &r_blind {
            blind_ntt.push(RqNtt::forward_i16(poly));
        }

        let mut u_jl = Vec::with_capacity(self.params.kappa);
        for row in 0..self.params.kappa {
            let mut acc = RqNttAcc::new();
            for (a, x) in self.b_jl_ntt[row].iter().zip(msg_ntt.iter()) {
                acc.mac(a, x);
            }
            for (a, x) in self.b_blind_ntt[row].iter().zip(blind_ntt.iter()) {
                acc.mac(a, x);
            }
            u_jl.push(acc.finish_rq());
        }

        BimodalJlCommitment {
            u_jl,
            y_hat,
            b_hat,
            r_blind,
        }
    }

    /// Commit to `(y_mask, sign)` with fresh blinding and absorb `u_JL` into `tr`.
    pub fn commit_and_absorb(
        &self,
        y_mask: &[i64; JL_ZK_ROWS],
        sign: i8,
        tr: &mut Transcript,
        rng: &mut impl ZkRng,
    ) -> BimodalJlCommitment {
        let comm = self.commit(y_mask, sign, rng);
        absorb_bimodal_jl_commitment(tr, &comm.u_jl);
        comm
    }
}

/// Decompose the 512-entry mask `y_mask` (packed as 8 ring elements) and secret sign `sign in {-1, +1}`
/// (as a constant ring element) in balanced base `2^log_base` with `digits` digits each.
///
/// Returns `(y_hat, b_hat)` with `y_hat.len() == 8 * digits` and `b_hat.len() == digits`.
pub fn decompose_jl_mask_and_sign(
    y_mask: &[i64; JL_ZK_ROWS],
    sign: i8,
    log_base: u32,
    digits: usize,
) -> (Vec<[i16; D]>, Vec<[i16; D]>) {
    assert!(
        sign == 1 || sign == -1,
        "JL bimodal sign must be -1 or +1, got {sign}"
    );
    let half_p = (P - 1) / 2;
    let mut y_hat = Vec::with_capacity(JL_ZK_RINGS * digits);
    for r in 0..JL_ZK_RINGS {
        let mut coeffs = [F::ZERO; D];
        for k in 0..D {
            let v = y_mask[r * D + k];
            assert!(
                v.unsigned_abs() <= half_p,
                "y_mask[{}] = {} exceeds centered ring range",
                r * D + k,
                v
            );
            coeffs[k] = i64_to_f_canon(v);
        }
        let decomposed = decomp::dig_balanced(&Rq(coeffs), log_base, digits);
        y_hat.extend_from_slice(&decomposed);
    }

    let mut b_coeffs = [F::ZERO; D];
    b_coeffs[0] = i64_to_f_canon(sign as i64);
    let b_hat = decomp::dig_balanced(&Rq(b_coeffs), log_base, digits);
    (y_hat, b_hat)
}

/// Verify that a standalone [`BimodalJlCommitment`] opens cleanly to `(y_mask, sign)` under `params`.
pub fn verify_bimodal_jl_commitment_opening(
    params: &BimodalJlCommitParams,
    commitment: &BimodalJlCommitment,
    expected_y_mask: &[i64; JL_ZK_ROWS],
    expected_sign: i8,
) -> bool {
    if (expected_sign != 1 && expected_sign != -1)
        || commitment.u_jl.len() != params.kappa
        || commitment.y_hat.len() != JL_ZK_RINGS * params.digits
        || commitment.b_hat.len() != params.digits
        || commitment.r_blind.len() != params.blind_cols
    {
        return false;
    }
    if !commitment
        .u_jl
        .iter()
        .all(|p| p.0.iter().all(|c| c.0 < P))
    {
        return false;
    }
    let lo = -(1i32 << (params.blind_bits - 1)) as i16;
    let hi = ((1i32 << (params.blind_bits - 1)) - 1) as i16;
    for poly in &commitment.r_blind {
        if !poly.iter().all(|&c| (lo..=hi).contains(&c)) {
            return false;
        }
    }

    // Check gadget recomposition of y_mask (8 ring elements) and scalar sign.
    for r in 0..JL_ZK_RINGS {
        let rec = decomp::recompose(
            &commitment.y_hat[r * params.digits..(r + 1) * params.digits],
            params.digit_log_base,
        );
        for k in 0..D {
            if rec.0[k] != i64_to_f_canon(expected_y_mask[r * D + k]) {
                return false;
            }
        }
    }
    let b_rec = decomp::recompose(&commitment.b_hat, params.digit_log_base);
    if b_rec.0[0] != i64_to_f_canon(expected_sign as i64) {
        return false;
    }
    for k in 1..D {
        if b_rec.0[k] != F::ZERO {
            return false;
        }
    }

    // Check Ajtai commitment relation u_JL == B_JL * (y_hat || b_hat) + B_{JL,blind} * r_blind.
    let key_msg = Aes128Key::from_seed_256_ntt(&params.seed_b_jl);
    let key_blind = Aes128Key::from_seed_256_ntt(&params.seed_b_jl_blind);
    let mut msg_ntt = Vec::with_capacity(params.msg_cols());
    for poly in &commitment.y_hat {
        msg_ntt.push(RqNtt::forward_i16(poly));
    }
    for poly in &commitment.b_hat {
        msg_ntt.push(RqNtt::forward_i16(poly));
    }
    let mut blind_ntt = Vec::with_capacity(params.blind_cols);
    for poly in &commitment.r_blind {
        blind_ntt.push(RqNtt::forward_i16(poly));
    }

    for row in 0..params.kappa {
        let mut acc = RqNttAcc::new();
        for (col, x) in msg_ntt.iter().enumerate() {
            let a = key_msg.expand_rq_ntt(row, col);
            acc.mac(&a, x);
        }
        for (col, x) in blind_ntt.iter().enumerate() {
            let a = key_blind.expand_rq_ntt(row, col);
            acc.mac(&a, x);
        }
        if acc.finish_rq().0 != commitment.u_jl[row].0 {
            return false;
        }
    }
    true
}

/// Absorb a commitment slice `u_jl` canonically into the Fiat--Shamir transcript.
pub fn absorb_bimodal_jl_commitment(tr: &mut Transcript, u_jl: &[Rq]) {
    let mut buf = Vec::with_capacity(u_jl.len() * D * 8);
    for poly in u_jl {
        for &c in &poly.0 {
            assert!(c.0 < P, "non-canonical Rq coefficient in u_jl");
            buf.extend_from_slice(&c.0.to_le_bytes());
        }
    }
    tr.absorb_bytes(ZK_JL_COMMIT_LABEL, &buf);
}

/// Squeeze two independent 32-byte AES-CTR JL seeds from `tr` for the stacked 512-row map,
/// absorbing each seed back into `tr` so the sponge remains in absorbing mode.
pub fn squeeze_bimodal_jl_seeds(tr: &mut Transcript) -> [[u8; 32]; JL_MAPS] {
    let mut seeds = [[0u8; 32]; JL_MAPS];
    for iota in 0..JL_MAPS {
        tr.absorb_bytes(b"squeeze-zk-jl-seed", ZK_JL_SEED_LABELS[iota]);
        let mut xof = tr.clone_xof();
        xof.squeeze(&mut seeds[iota]);
        tr.absorb_raw(&seeds[iota]);
    }
    seeds
}

/// Absorb the accepted 512-coordinate masked JL projection `p_jl` into `tr`.
pub fn absorb_bimodal_jl_projection(tr: &mut Transcript, p_jl: &[i64; JL_ZK_ROWS]) {
    let mut buf = Vec::with_capacity(JL_ZK_ROWS * 8);
    for &v in p_jl {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    tr.absorb_bytes(ZK_JL_PROJ_LABEL, &buf);
}

/// Build the 8 conjugated ring lift weights `Omega in R_q^8` corresponding to 512 base-field
/// lift weights `omega: &[[F; 256]; 2]` so that for any `y_mask` packed into 8 ring elements,
/// `ct(<Omega, y_mask_rings>) == sum_{iota,j} omega[iota][j] * y_mask[iota * 256 + j] mod q`.
pub fn jl_mask_lift_weights(omega: &[[F; JL_ROWS]; JL_MAPS]) -> [Rq; JL_ZK_RINGS] {
    let mut out = [Rq::zero(); JL_ZK_RINGS];
    for iota in 0..JL_MAPS {
        for blk in 0..(JL_ROWS / D) {
            let r = iota * (JL_ROWS / D) + blk;
            let base = blk * D;
            let mut coeffs = [F::ZERO; D];
            assert!(omega[iota][base].0 < P, "omega entry is not canonical");
            coeffs[0] = omega[iota][base];
            for k in 1..D {
                let w = omega[iota][base + k];
                assert!(w.0 < P, "omega entry is not canonical");
                coeffs[D - k] = w.neg();
            }
            out[r] = Rq(coeffs);
        }
    }
    out
}

/// Check both accepted-projection caps `||p_jl||_inf <= B_{p,inf}` and `||p_jl||_2 <= B_p`
/// without risking overflow or panics on untrusted inputs.
pub fn check_bimodal_jl_caps(p_jl: &[i64; JL_ZK_ROWS], params: &BimodalJlParams) -> bool {
    let Some(b_p_sq) = (params.b_p as u128).checked_mul(params.b_p as u128) else {
        return false;
    };
    let mut acc = 0u128;
    for &v in p_jl {
        let a = v.unsigned_abs();
        if a > params.b_p_inf {
            return false;
        }
        let sq = crate::field::mul_wide(a, a);
        match acc.checked_add(sq) {
            Some(next) if next <= b_p_sq => acc = next,
            _ => return false,
        }
    }
    true
}

/// Per-phase wall-clock timings (in seconds) accumulated across all attempts of
/// [`prove_bimodal_jl_512_i16_with_threads`] / [`prove_bimodal_jl_512_i32_with_threads`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BimodalJlTimings {
    pub gauss_s: f64,
    pub commit_s: f64,
    pub proj_s: f64,
    pub rej_s: f64,
    pub total_s: f64,
}

/// Accepted output of the committed-sign bimodal `Rej_0` 512-row JL prover.
#[derive(Clone, Debug)]
pub struct BimodalJlOutput<C> {
    /// Accepted masked projection `p_JL = sign * (y_mask + Pi * Y) in Z^512`.
    pub p_jl: [i64; JL_ZK_ROWS],
    /// Witness-side discrete Gaussian mask `y_mask in Z^512` (needed for lifts and folding).
    pub y_mask: [i64; JL_ZK_ROWS],
    /// Witness-side secret sign `sign in {-1, +1}` (needed for sign proof and lifts).
    pub sign: i8,
    /// Two 32-byte AES-CTR JL seeds squeezed after absorbing the accepted trial commitment.
    pub jl_seeds: [[u8; 32]; JL_MAPS],
    /// Caller-returned commitment state from the accepted trial (e.g. `u_JL` and blinding).
    pub commit: C,
    /// Number of local attempts executed until acceptance (`1..=params.max_tries`).
    pub tries: usize,
    /// Per-phase wall-clock breakdown accumulated across all attempts.
    pub timings: BimodalJlTimings,
}

impl<C> BimodalJlOutput<C> {
    /// View `p_jl` split into the two 256-row map projections `[[i64; 256]; 2]`.
    pub fn p_jl_as_maps(&self) -> [[i64; JL_ROWS]; JL_MAPS] {
        let mut out = [[0i64; JL_ROWS]; JL_MAPS];
        out[0].copy_from_slice(&self.p_jl[..JL_ROWS]);
        out[1].copy_from_slice(&self.p_jl[JL_ROWS..]);
        out
    }

    /// View `y_mask` packed into 8 consecutive 64-coefficient integer polynomials.
    pub fn y_mask_as_rings(&self) -> [[i64; D]; JL_ZK_RINGS] {
        let mut out = [[0i64; D]; JL_ZK_RINGS];
        for r in 0..JL_ZK_RINGS {
            out[r].copy_from_slice(&self.y_mask[r * D..(r + 1) * D]);
        }
        out
    }
}

enum JlWitnessSlice<'a> {
    I16(&'a [[i16; D]]),
    I32(&'a [[i32; D]]),
}

fn prove_bimodal_jl_512_inner<R, C, FCommit>(
    y: JlWitnessSlice<'_>,
    ring: bool,
    params: &BimodalJlParams,
    tr: &mut Transcript,
    rng: &mut R,
    threads: usize,
    mut commit_trial: FCommit,
) -> Option<BimodalJlOutput<C>>
where
    R: ZkRng,
    FCommit: FnMut(&[i64; JL_ZK_ROWS], i8, &mut Transcript, &mut R) -> C,
{
    assert!(
        params.sigma >= 1 && params.sigma <= (1u64 << 62),
        "BimodalJlParams sigma must lie in [1, 2^62]"
    );
    assert!(params.max_tries >= 1, "BimodalJlParams max_tries must be >= 1");

    let total_t0 = Instant::now();
    let gauss = DiscreteGaussian::new_centered(params.sigma);
    let b_pi_sq = crate::field::mul_wide(params.b_pi, params.b_pi);
    let b_p_sq = crate::field::mul_wide(params.b_p, params.b_p);
    let b_p_inf_128 = params.b_p_inf as u128;

    let mut gauss_s = 0.0f64;
    let mut commit_s = 0.0f64;
    let mut proj_s = 0.0f64;
    let mut rej_s = 0.0f64;

    for attempt in 0..params.max_tries {
        // 1. Sample fresh secret sign b in {-1, +1} and Gaussian mask y' <- D_sigma^512.
        let t0 = Instant::now();
        let sign: i8 = if (rng.next_u64() & 1) == 0 { 1 } else { -1 };
        let mut y_mask = [0i64; JL_ZK_ROWS];
        gauss.sample_into(rng, &mut y_mask);
        gauss_s += t0.elapsed().as_secs_f64();

        // 2. Clone the base transcript, form and absorb the freshly blinded trial commitment,
        //    then squeeze the two 32-byte JL seeds strictly after commitment absorption.
        let t0 = Instant::now();
        let mut trial_tr = tr.clone();
        let commit = commit_trial(&y_mask, sign, &mut trial_tr, rng);
        let jl_seeds = squeeze_bimodal_jl_seeds(&mut trial_tr);
        commit_s += t0.elapsed().as_secs_f64();

        // 3. Project v_JL = Pi(jl_seeds, nonce = 0) * Y in Z^512.
        let t0 = Instant::now();
        let v_jl = match (&y, ring) {
            (JlWitnessSlice::I16(slice), false) => project_512_i16_with_threads(&jl_seeds, slice, threads),
            (JlWitnessSlice::I32(slice), false) => project_512_i32_with_threads(&jl_seeds, slice, threads),
            (JlWitnessSlice::I16(slice), true) => project_ring_512_i16_with_threads(&jl_seeds, slice, threads),
            (JlWitnessSlice::I32(slice), true) => project_ring_512_i32_with_threads(&jl_seeds, slice, threads),
        };
        proj_s += t0.elapsed().as_secs_f64();

        // 4. Form candidate p_JL = b * (y' + v_JL), checking ||v_JL||_2 <= B_Pi,
        //    ||p_JL||_inf <= B_{p,inf}, ||p_JL||_2 <= B_p, and bimodal Rej_0 acceptance.
        let t0 = Instant::now();
        let sign_128 = sign as i128;
        let mut p_jl = [0i64; JL_ZK_ROWS];
        let mut norm_v_sq = 0u128;
        let mut v_overflow = false;
        let mut norm_p_sq = 0u128;
        let mut p_ok = true;
        let mut inner_pv = 0i128;

        for j in 0..JL_ZK_ROWS {
            let vj = v_jl[j] as i128;
            let yj = y_mask[j] as i128;
            let pj = sign_128 * (yj + vj);

            let abs_v = vj.unsigned_abs();
            match norm_v_sq.checked_add(abs_v * abs_v) {
                Some(next) => norm_v_sq = next,
                None => {
                    v_overflow = true;
                    norm_v_sq = u128::MAX;
                }
            }

            let abs_p = pj.unsigned_abs();
            if abs_p > b_p_inf_128 || pj < (i64::MIN as i128) || pj > (i64::MAX as i128) {
                p_ok = false;
            } else {
                p_jl[j] = pj as i64;
                match norm_p_sq.checked_add(abs_p * abs_p) {
                    Some(next) if next <= b_p_sq => norm_p_sq = next,
                    _ => p_ok = false,
                }
            }

            inner_pv = inner_pv.saturating_add(pj.saturating_mul(vj));
        }

        let v_ok = (!v_overflow) & (norm_v_sq <= b_pi_sq);
        let rej_ok = zk::rej0_accept(rng, inner_pv, norm_v_sq, params.sigma, params.rej_bound);
        rej_s += t0.elapsed().as_secs_f64();

        if v_ok & p_ok & rej_ok {
            debug_assert!(check_bimodal_jl_caps(&p_jl, params));
            absorb_bimodal_jl_projection(&mut trial_tr, &p_jl);
            *tr = trial_tr;
            return Some(BimodalJlOutput {
                p_jl,
                y_mask,
                sign,
                jl_seeds,
                commit,
                tries: attempt + 1,
                timings: BimodalJlTimings {
                    gauss_s,
                    commit_s,
                    proj_s,
                    rej_s,
                    total_s: total_t0.elapsed().as_secs_f64(),
                },
            });
        }
    }

    None
}

/// Run the committed-sign bimodal `Rej_0` 512-row JL prover for an `i16` witness vector,
/// using at most `threads` worker threads for the AES-CTR projection.
///
/// On each trial, samples a fresh secret sign `b in {-1, +1}` and discrete Gaussian mask
/// `y' <- D_sigma^512`, clones `tr`, invokes `commit_trial(&y', b, &mut trial_tr, rng)` to form
/// and absorb the freshly blinded trial commitment (`u_JL`, `u_1`, or `t_0`), squeezes two 32-byte
/// JL seeds, computes `v = Pi(seeds, nonce=0) * y` and `p_JL = b * (y' + v)`, and tests norm caps
/// plus [`zk::rej0_accept`]. On acceptance, absorbs `p_JL`, commits `trial_tr` back into `tr`, and
/// returns `Some(output)`. If `params.max_tries` attempts fail, leaves `tr` unchanged and returns `None`.
/// [`prove_bimodal_jl_512_i16_with_threads`] with the projection chosen by `ring`
/// (ring-negacyclic map when `true`).
pub fn prove_bimodal_jl_512_i16_map<R, C, FCommit>(
    y: &[[i16; D]],
    ring: bool,
    params: &BimodalJlParams,
    tr: &mut Transcript,
    rng: &mut R,
    threads: usize,
    commit_trial: FCommit,
) -> Option<BimodalJlOutput<C>>
where
    R: ZkRng,
    FCommit: FnMut(&[i64; JL_ZK_ROWS], i8, &mut Transcript, &mut R) -> C,
{
    prove_bimodal_jl_512_inner(JlWitnessSlice::I16(y), ring, params, tr, rng, threads, commit_trial)
}

pub fn prove_bimodal_jl_512_i16_with_threads<R, C, FCommit>(
    y: &[[i16; D]],
    params: &BimodalJlParams,
    tr: &mut Transcript,
    rng: &mut R,
    threads: usize,
    commit_trial: FCommit,
) -> Option<BimodalJlOutput<C>>
where
    R: ZkRng,
    FCommit: FnMut(&[i64; JL_ZK_ROWS], i8, &mut Transcript, &mut R) -> C,
{
    prove_bimodal_jl_512_inner(
        JlWitnessSlice::I16(y),
        false,
        params,
        tr,
        rng,
        threads,
        commit_trial,
    )
}

/// Run the committed-sign bimodal `Rej_0` 512-row JL prover for an `i32` witness vector,
/// using at most `threads` worker threads for the AES-CTR projection.
pub fn prove_bimodal_jl_512_i32_with_threads<R, C, FCommit>(
    y: &[[i32; D]],
    params: &BimodalJlParams,
    tr: &mut Transcript,
    rng: &mut R,
    threads: usize,
    commit_trial: FCommit,
) -> Option<BimodalJlOutput<C>>
where
    R: ZkRng,
    FCommit: FnMut(&[i64; JL_ZK_ROWS], i8, &mut Transcript, &mut R) -> C,
{
    prove_bimodal_jl_512_inner(
        JlWitnessSlice::I32(y),
        false,
        params,
        tr,
        rng,
        threads,
        commit_trial,
    )
}

/// Verify the masked 512-row bimodal JL projection `p_jl` after the caller has absorbed the
/// accepted trial commitment into `tr`.
///
/// Checks `||p_jl||_inf <= B_{p,inf}` and `||p_jl||_2 <= B_p`, squeezes the two 32-byte AES-CTR
/// JL seeds (at fixed `nonce = 0`), absorbs `p_jl` into `tr`, and returns `Some(jl_seeds)`.
/// Returns `None` if `p_jl` violates either norm cap.
pub fn verify_bimodal_jl_512(
    tr: &mut Transcript,
    p_jl: &[i64; JL_ZK_ROWS],
    params: &BimodalJlParams,
) -> Option<[[u8; 32]; JL_MAPS]> {
    if !check_bimodal_jl_caps(p_jl, params) {
        return None;
    }
    let jl_seeds = squeeze_bimodal_jl_seeds(tr);
    absorb_bimodal_jl_projection(tr, p_jl);
    Some(jl_seeds)
}

// ============================================================================
// Ring-negacyclic projection of the first fold (profile switch)
// ============================================================================

/// Ternary polynomials per map and column of the ring-negacyclic projection.
pub const JL_RING_BLOCKS: usize = 8;

/// Rows contributed by one polynomial: the first `32` coefficients of its product.
pub const JL_RING_BLOCK_ROWS: usize = JL_ROWS / JL_RING_BLOCKS;

const _: () = assert!(JL_RING_BLOCKS * JL_RING_BLOCK_ROWS == JL_ROWS);

/// Squared factor of the projection threshold of the ring map, `B_Pi = ceil(sqrt(1000) beta)`
/// (the honest upper tail of `||Pi y||^2 / (256 ||y||^2)` when each polynomial carries one
/// complex degree of freedom).
pub const JL_RING_B_PI_SQ_FACTOR: u128 = 1000;

/// Largest incoming norm for which the ring map is used (its no-wrap analysis assumes it).
pub const JL_RING_MAX_BETA: u64 = 1_000_000;

const JL_RING_DOMAIN: &[u8] = b"zkdrk-jl-ring-v1";

/// Per-map AES-256 keys of the ring projection: `SHAKE256("zkdrk-jl-ring-v1" || seed)[..32]`.
pub fn ring_jl_keys(seeds: &[[u8; 32]; JL_MAPS]) -> [Aes256Key; JL_MAPS] {
    std::array::from_fn(|iota| {
        let mut xof = Shake256::new();
        xof.absorb(JL_RING_DOMAIN);
        xof.absorb(&seeds[iota]);
        let mut key = [0u8; 32];
        xof.squeeze(&mut key);
        Aes256Key::new(key)
    })
}

/// The `JL_RING_BLOCKS` ternary polynomials `g_{b,col}` of one map (block `b` from the AES block
/// with counter `(b, col, 0)`, two bits per coefficient as in [`ENTRY_MAP`]).
#[inline]
pub fn ring_col_trits(key: &Aes256Key, col: usize) -> [[i8; D]; JL_RING_BLOCKS] {
    let mut buf = [0u8; JL_RING_BLOCKS * BYTES_PER_RING];
    key.ctr_rows_bytes(0, u32::try_from(col).expect("JL column index exceeds u32::MAX"), &mut buf);
    let mut out = [[0i8; D]; JL_RING_BLOCKS];
    for (b, poly) in out.iter_mut().enumerate() {
        for g in 0..BYTES_PER_RING {
            let e = BYTE_ENTRIES[buf[b * BYTES_PER_RING + g] as usize];
            poly[4 * g..4 * g + 4].copy_from_slice(&e);
        }
    }
    out
}

/// Ring projection `v[256 iota + 32 b + k] = coeff_k(sum_j g_{iota,b,j} y_j)` (negacyclic products
/// over `Z`, `k < 32`) of a witness with coefficients convertible to `i64`.
fn project_ring_generic<T: Copy + Into<i64> + Sync>(
    seeds: &[[u8; 32]; JL_MAPS],
    y: &[[T; D]],
    threads: usize,
) -> [i64; JL_ZK_ROWS] {
    let keys = ring_jl_keys(seeds);
    let parts = crate::pool::par_map_range(threads.max(1), y.len(), |lo, hi| {
        let mut acc = [0i64; JL_ZK_ROWS];
        let mut col = [0i64; D];
        for (j, yj) in y.iter().enumerate().take(hi).skip(lo) {
            for (c, &v) in col.iter_mut().zip(yj.iter()) {
                *c = v.into();
            }
            for (iota, key) in keys.iter().enumerate() {
                let polys = ring_col_trits(key, j);
                for (b, g) in polys.iter().enumerate() {
                    let out = &mut acc[iota * JL_ROWS + b * JL_RING_BLOCK_ROWS..][..JL_RING_BLOCK_ROWS];
                    for (i, &gi) in g.iter().enumerate() {
                        if gi == 0 {
                            continue;
                        }
                        let s = i64::from(gi);
                        // coeff_k(X^i y) = y[k - i] for k >= i, -y[k - i + 64] for k < i.
                        for (k, o) in out.iter_mut().enumerate() {
                            *o += if k >= i { s * col[k - i] } else { -s * col[k + D - i] };
                        }
                    }
                }
            }
        }
        acc
    });
    let mut v = [0i64; JL_ZK_ROWS];
    for p in parts {
        for (a, b) in v.iter_mut().zip(p.iter()) {
            *a += b;
        }
    }
    v
}

/// Ring projection of an `i16` witness.
pub fn project_ring_512_i16_with_threads(seeds: &[[u8; 32]; JL_MAPS], y: &[[i16; D]], threads: usize) -> [i64; JL_ZK_ROWS] {
    project_ring_generic(seeds, y, threads)
}

/// Ring projection of an `i32` witness.
pub fn project_ring_512_i32_with_threads(seeds: &[[u8; 32]; JL_MAPS], y: &[[i32; D]], threads: usize) -> [i64; JL_ZK_ROWS] {
    project_ring_generic(seeds, y, threads)
}

/// Lift weights `Omega_{iota,b} = sum_{k < 32} omega[iota][32 b + k] X^{-k}` (coefficients `0` and
/// `33..63` are nonzero), so that `ct(Omega g y) = sum_k omega_k coeff_k(g y)`.
fn ring_omega_polys(omega: &[[F; JL_ROWS]; JL_MAPS]) -> [[[F; D]; JL_RING_BLOCKS]; JL_MAPS] {
    std::array::from_fn(|iota| {
        std::array::from_fn(|b| {
            let w = &omega[iota][b * JL_RING_BLOCK_ROWS..(b + 1) * JL_RING_BLOCK_ROWS];
            let mut c = [F::ZERO; D];
            c[0] = w[0];
            for (k, &wk) in w.iter().enumerate().skip(1) {
                c[D - k] = wk.neg();
            }
            c
        })
    })
}

/// The three lift vectors of the ring projection:
/// `lifts[l][j] = sum_{iota,b} Omega_{l,iota,b} g_{iota,b,j}` in `R_q`, so that
/// `ct(<lifts[l], y>) = sum_rows omegas[l][row] (Pi y)[row] mod q`.
pub fn ring_three_lifts_with_threads(
    seeds: &[[u8; 32]; JL_MAPS],
    omegas: &[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS],
    n: usize,
    threads: usize,
) -> [Vec<Rq>; JL_LIFTS] {
    const BLOCKS: usize = JL_MAPS * JL_RING_BLOCKS;
    let keys = ring_jl_keys(seeds);
    let om: [[[[F; D]; JL_RING_BLOCKS]; JL_MAPS]; JL_LIFTS] = std::array::from_fn(|l| ring_omega_polys(&omegas[l]));
    // rot[(blk * D + i) * JL_LIFTS + l] = X^i Omega_{l,blk} (canonical coefficients), and the
    // negation `q - X^i Omega` so that every trit adds a vector of values below `q`.
    let mut rot = vec![[0u64; D]; BLOCKS * D * JL_LIFTS];
    let mut nrot = vec![[0u64; D]; BLOCKS * D * JL_LIFTS];
    for blk in 0..BLOCKS {
        let (iota, b) = (blk / JL_RING_BLOCKS, blk % JL_RING_BLOCKS);
        for i in 0..D {
            for l in 0..JL_LIFTS {
                let w = &om[l][iota][b];
                let dst = &mut rot[(blk * D + i) * JL_LIFTS + l];
                for (u, &c) in w.iter().enumerate() {
                    let t = i + u;
                    dst[t % D] = if t >= D { c.neg().0 } else { c.0 };
                }
                let ndst = &mut nrot[(blk * D + i) * JL_LIFTS + l];
                for t in 0..D {
                    ndst[t] = F(dst[t]).neg().0;
                }
            }
        }
    }
    let (rot, nrot) = (&rot, &nrot);
    let parts = crate::pool::par_map_range(threads.max(1), n, |lo, hi| {
        let mut out: [Vec<Rq>; JL_LIFTS] = std::array::from_fn(|_| Vec::with_capacity(hi - lo));
        for j in lo..hi {
            // 32-bit halves summed separately (at most 1024 terms per coefficient).
            let mut acc_lo = [[0u64; D]; JL_LIFTS];
            let mut acc_hi = [[0u64; D]; JL_LIFTS];
            for (iota, key) in keys.iter().enumerate() {
                let polys = ring_col_trits(key, j);
                for (b, g) in polys.iter().enumerate() {
                    let blk = iota * JL_RING_BLOCKS + b;
                    for (i, &gi) in g.iter().enumerate() {
                        if gi == 0 {
                            continue;
                        }
                        let tab = if gi > 0 { rot } else { nrot };
                        let base = (blk * D + i) * JL_LIFTS;
                        for l in 0..JL_LIFTS {
                            let v = &tab[base + l];
                            for t in 0..D {
                                acc_lo[l][t] += v[t] & 0xffff_ffff;
                                acc_hi[l][t] += v[t] >> 32;
                            }
                        }
                    }
                }
            }
            for l in 0..JL_LIFTS {
                out[l].push(Rq(std::array::from_fn(|t| {
                    reduce_u128((u128::from(acc_hi[l][t]) << 32) + u128::from(acc_lo[l][t]))
                })));
            }
        }
        out
    });
    let mut lifts: [Vec<Rq>; JL_LIFTS] = std::array::from_fn(|_| Vec::with_capacity(n));
    for p in parts {
        for (dst, src) in lifts.iter_mut().zip(p) {
            dst.extend(src);
        }
    }
    lifts
}

// ============================================================================
// Block-reused committed projection
// ============================================================================
//
// One stacked 512-row map `J` (the dense map above restricted to its first `JL_TOWER_BLOCK`
// columns) is applied to every block of `JL_TOWER_BLOCK` ring elements of the witness:
// `p = (I_{n_b} (x) J) y in Z^{512 n_b}`. The prover commits `p` in three balanced base-256
// digit planes instead of publishing a masked projection; lift `k` weights block `b` by an
// independent scalar `gamma_{k,b}` and row `r` by `omega_{k,r}`.

/// Ring elements per block of the block-reused projection (`2^17` coefficients).
pub const JL_TOWER_BLOCK: usize = 2048;
/// Balanced base-256 digits per projection coordinate (low, middle, top).
pub const JL_TOWER_DIGITS: usize = 3;
/// Digit base `2^8` of the committed projection.
pub const JL_TOWER_LOG_BASE: u32 = 8;
/// Largest `|p - 65536 top|` of a balanced base-256 decomposition (`128 + 256 * 128`).
pub const JL_TOWER_TOP_RESIDUE: u64 = 32_896;
/// Largest witness length accepted by a block-reused level (`n_b <= 2^14` blocks).
pub const JL_TOWER_MAX_BLOCKS: usize = 1 << 14;

/// Number of projection blocks `n_b = ceil(n / JL_TOWER_BLOCK)` of a witness of `n` rings.
#[inline]
pub fn tower_blocks(n: usize) -> usize {
    n.div_ceil(JL_TOWER_BLOCK).max(1)
}

/// Ring elements of one digit plane of the committed projection (`8 n_b`).
#[inline]
pub fn tower_plane_rings(n_blocks: usize) -> usize {
    n_blocks * JL_ZK_RINGS
}

/// Public digit-plane caps `(beta_top, beta_ml)` for incoming norm bound `beta_in` and `n_b`
/// blocks: whenever `||p||_2^2 <= 551 beta_in^2`, the top plane satisfies
/// `||p_top||_2 <= (||p||_2 + 32896 sqrt(512 n_b)) / 65536 <= beta_top`, and the low and middle
/// planes together satisfy `||(p_mid, p_lo)||_2 <= 128 sqrt(1024 n_b) <= beta_ml` for every
/// projection.
pub fn tower_caps(beta_in: u64, n_blocks: usize) -> Option<(u64, u64)> {
    if n_blocks == 0 || n_blocks > JL_TOWER_MAX_BLOCKS {
        return None;
    }
    let coords = (JL_ZK_ROWS * n_blocks) as u128;
    let p_max = crate::rel::ceil_isqrt(JL_B_PI_SQ_FACTOR.checked_mul((beta_in as u128).checked_mul(beta_in as u128)?)?);
    let resid = crate::rel::ceil_isqrt((JL_TOWER_TOP_RESIDUE as u128).pow(2) * coords);
    let top = (p_max + resid).div_ceil(1 << 16);
    let ml = crate::rel::ceil_isqrt(128u128 * 128 * 2 * coords);
    Some((u64::try_from(top).ok()?.max(1), u64::try_from(ml).ok()?))
}

/// Certified integer bound `65536 beta_top + 257 beta_ml` on `||G p_hat||_2` implied by the two
/// digit-plane caps.
pub fn tower_certified_bound(beta_top: u64, beta_ml: u64) -> u128 {
    65_536u128 * beta_top as u128 + 257u128 * beta_ml as u128
}

/// Block projections `p_b = J y_b in Z^512` of an `i16` witness, one per block of
/// `JL_TOWER_BLOCK` ring elements (the last block zero-padded).
pub fn tower_project_i16(seeds: &[[u8; 32]; JL_MAPS], y: &[[i16; D]], threads: usize) -> Vec<[i64; JL_ZK_ROWS]> {
    let n_blocks = tower_blocks(y.len());
    if n_blocks == 1 {
        return vec![project_512_i16_with_threads(seeds, y, threads)];
    }
    let keys = [derive_jl_key(&seeds[0], JL_ZK_NONCE), derive_jl_key(&seeds[1], JL_ZK_NONCE)];
    let keys = &keys;
    crate::pool::par_map_range(threads.max(1).min(n_blocks), n_blocks, |lo, hi| {
        (lo..hi)
            .map(|b| {
                let start = b * JL_TOWER_BLOCK;
                let end = (start + JL_TOWER_BLOCK).min(y.len());
                project_two_maps_column_range(keys, 0, &y[start..end])
            })
            .collect::<Vec<_>>()
    })
    .into_iter()
    .flatten()
    .collect()
}

/// Balanced base-256 digit planes `(p_top, p_mid, p_lo)` of the block projections, each packed
/// into `8 n_b` ring elements (block `b`, coordinate `i` at ring `8 b + i / 64`, coefficient
/// `i mod 64`). `None` if a top digit does not fit in `i16`.
#[allow(clippy::type_complexity)]
pub fn tower_digit_planes(p: &[[i64; JL_ZK_ROWS]]) -> Option<(Vec<[i16; D]>, Vec<[i16; D]>, Vec<[i16; D]>)> {
    let rings = tower_plane_rings(p.len());
    let mut top = vec![[0i16; D]; rings];
    let mut mid = vec![[0i16; D]; rings];
    let mut lo = vec![[0i16; D]; rings];
    for (b, pb) in p.iter().enumerate() {
        for (i, &v) in pb.iter().enumerate() {
            let (ring, c) = (b * JL_ZK_RINGS + i / D, i % D);
            let d0 = (v + 128).rem_euclid(256) - 128;
            let v1 = (v - d0) >> 8;
            let d1 = (v1 + 128).rem_euclid(256) - 128;
            let v2 = (v1 - d1) >> 8;
            lo[ring][c] = d0 as i16;
            mid[ring][c] = d1 as i16;
            top[ring][c] = i16::try_from(v2).ok()?;
        }
    }
    Some((top, mid, lo))
}

/// Lifts `L_k[j]` of the single block map for columns `j < cols` (`cols <= JL_TOWER_BLOCK`):
/// `ct(<L_k, y_b>) = sum_rows omegas[k][row] (J y_b)[row] mod q`.
pub fn tower_block_lifts(
    seeds: &[[u8; 32]; JL_MAPS],
    omegas: &[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS],
    cols: usize,
    threads: usize,
) -> [Vec<Rq>; JL_LIFTS] {
    let cols = cols.min(JL_TOWER_BLOCK);
    let expander = ThreeLiftExpander::new(seeds, [JL_ZK_NONCE; JL_MAPS], omegas);
    const TILE: usize = 32;
    let parts = crate::pool::par_map_range(threads.max(1).min(cols.div_ceil(TILE).max(1)), cols.div_ceil(TILE), |lo, hi| {
        let mut scratch = ThreeLiftScratch::new_boxed();
        let lo_c = lo * TILE;
        let hi_c = (hi * TILE).min(cols);
        let mut out: [Vec<Rq>; JL_LIFTS] = std::array::from_fn(|_| vec![Rq::zero(); hi_c - lo_c]);
        let mut off = 0;
        while off < hi_c - lo_c {
            let len = (hi_c - lo_c - off).min(TILE);
            let [a, b, c] = &mut out;
            expander.fill_slice(lo_c + off, &mut a[off..off + len], &mut b[off..off + len], &mut c[off..off + len], &mut scratch);
            off += len;
        }
        out
    });
    let mut lifts: [Vec<Rq>; JL_LIFTS] = std::array::from_fn(|_| Vec::with_capacity(cols));
    for part in parts {
        for (k, v) in part.into_iter().enumerate() {
            lifts[k].extend(v);
        }
    }
    lifts
}

/// Full lift vectors of the block-reused projection for a witness of `n` rings:
/// `lifts[k][j] = gamma[k][j / JL_TOWER_BLOCK] L_k[j mod JL_TOWER_BLOCK]`.
pub fn tower_three_lifts_with_threads(
    block_lifts: &[Vec<Rq>; JL_LIFTS],
    gammas: &[Vec<F>; JL_LIFTS],
    n: usize,
    threads: usize,
) -> [Vec<Rq>; JL_LIFTS] {
    std::array::from_fn(|k| {
        crate::pool::par_map_range(threads.max(1), n, |lo, hi| {
            (lo..hi)
                .map(|j| crate::rel::scale_rq(&block_lifts[k][j % JL_TOWER_BLOCK], gammas[k][j / JL_TOWER_BLOCK]))
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    })
}

/// Expected constant term `sum_{b,r} gamma[k][b] omegas[k][r] p_b[r]` of lift `k` on the
/// projection (prover-side and test helper).
pub fn tower_expected_ct(omega: &[[F; JL_ROWS]; JL_MAPS], gamma: &[F], p: &[[i64; JL_ZK_ROWS]]) -> F {
    let mut acc = F::ZERO;
    for (b, pb) in p.iter().enumerate() {
        let mut blk = F::ZERO;
        for iota in 0..JL_MAPS {
            for r in 0..JL_ROWS {
                blk = blk.add(omega[iota][r].mul(crate::rel::i64_to_f(pb[iota * JL_ROWS + r])));
            }
        }
        acc = acc.add(gamma[b].mul(blk));
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::splitmix64;

    fn i64_to_f(v: i64) -> F {
        if v >= 0 {
            F::from_u64(v as u64)
        } else {
            let mag = v.unsigned_abs() % P;
            if mag == 0 {
                F::ZERO
            } else {
                F(P - mag)
            }
        }
    }

    fn lift_i16_poly(poly: &[i16; D]) -> Rq {
        let mut coeffs = [F::ZERO; D];
        for k in 0..D {
            coeffs[k] = i64_to_f(poly[k] as i64);
        }
        Rq(coeffs)
    }

    fn ring_inner_product(a: &[Rq], b: &[Rq]) -> Rq {
        assert_eq!(a.len(), b.len());
        let mut acc = [F::ZERO; D];
        for (ai, bi) in a.iter().zip(b.iter()) {
            ai.mac_into(bi, &mut acc);
        }
        Rq(acc)
    }

    /// Block projections, digit planes, caps and lifts of the block-reused projection.
    #[test]
    fn tower_projection_digits_and_lifts_match_definition() {
        let mut st = 0x7031_u64;
        for &n in &[5usize, 2048, 4500] {
            let y = random_witness(n, &mut st, 2000);
            let seeds: [[u8; 32]; JL_MAPS] = std::array::from_fn(|i| [(n as u8) ^ (29 * i as u8 + 1); 32]);
            let p = tower_project_i16(&seeds, &y, 3);
            assert_eq!(p.len(), tower_blocks(n));
            // Each block is the dense map applied to that block alone.
            for (b, pb) in p.iter().enumerate() {
                let end = ((b + 1) * JL_TOWER_BLOCK).min(n);
                assert_eq!(*pb, project_512_i16_with_threads(&seeds, &y[b * JL_TOWER_BLOCK..end], 1));
            }
            // Balanced digits recompose, with low and middle digits in [-128, 128).
            let (top, mid, lo) = tower_digit_planes(&p).unwrap();
            for (b, pb) in p.iter().enumerate() {
                for (i, &v) in pb.iter().enumerate() {
                    let (r, c) = (b * JL_ZK_RINGS + i / D, i % D);
                    assert!((-128..128).contains(&lo[r][c]) && (-128..128).contains(&mid[r][c]));
                    assert_eq!(i64::from(lo[r][c]) + 256 * i64::from(mid[r][c]) + 65_536 * i64::from(top[r][c]), v);
                }
            }
            // Caps hold whenever ||p||^2 <= 551 ||y||^2.
            let beta = crate::rel::ceil_isqrt(witness_l2_sq(&y)) as u64;
            let (bt, bml) = tower_caps(beta, p.len()).unwrap();
            assert!(witness_l2_sq(&top) <= (bt as u128).pow(2));
            assert!(witness_l2_sq(&mid) + witness_l2_sq(&lo) <= (bml as u128).pow(2));
            // Lift identity: ct(<lift_k, y>) = sum_{b,r} gamma_{k,b} omega_{k,r} p_b[r].
            let omegas: [[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS] = std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| F(splitmix64(&mut st) % P)))
            });
            let gammas: [Vec<F>; JL_LIFTS] =
                std::array::from_fn(|_| (0..p.len()).map(|_| F(splitmix64(&mut st) % P)).collect());
            let bl = tower_block_lifts(&seeds, &omegas, n, 2);
            let lifts = tower_three_lifts_with_threads(&bl, &gammas, n, 3);
            for k in 0..JL_LIFTS {
                let mut acc = RqNttAcc::new();
                for (l, yj) in lifts[k].iter().zip(y.iter()) {
                    acc.mac(&RqNtt::forward(l), &RqNtt::forward_i16(yj));
                }
                assert_eq!(acc.finish_rq().0[0], tower_expected_ct(&omegas[k], &gammas[k], &p), "lift {k}, n {n}");
            }
        }
    }

    #[test]
    fn tower_rejects_inverse_of_one_plus_x_witness() {
        // u = (1 + X)^{-1} mod q has all coefficients +-(q + 1)/2 and squared norm 16 mod q, so an
        // exact norm check modulo q alone accepts it. Its block projection has no short
        // representative: about half of the 512 rows are near q/2.
        let half = F(P.div_ceil(2));
        let u = Rq(std::array::from_fn(|i| if i % 2 == 0 { half } else { half.neg() }));
        let mut one_plus_x = Rq::zero();
        one_plus_x.0[0] = F::ONE;
        one_plus_x.0[1] = F::ONE;
        let prod = RqNtt::forward(&one_plus_x).mul(&RqNtt::forward(&u)).inverse();
        let mut one = Rq::zero();
        one.0[0] = F::ONE;
        assert!(prod == one, "(1 + X) u = 1");
        let norm_mod_q = u.0.iter().fold(F::ZERO, |a, &c| a.add(c.mul(c)));
        assert_eq!(norm_mod_q, F(16));
        let (bt, bml) = tower_caps(1_000_000, 1).unwrap();
        let bound = tower_certified_bound(bt, bml);
        let n = 5;
        for trial in 0..8u8 {
            let seeds: [[u8; 32]; JL_MAPS] = std::array::from_fn(|i| [trial.wrapping_mul(13) ^ (i as u8 + 7); 32]);
            let mut sq = 0u128;
            let mut huge = 0;
            for (iota, seed) in seeds.iter().enumerate() {
                for row in 0..JL_ROWS {
                    let phi = row_as_ring_vector(seed, JL_ZK_NONCE, row, n);
                    // Witness: u in ring 2, zeros elsewhere.
                    let v = RqNtt::forward(&phi[2]).mul(&RqNtt::forward(&u)).inverse().0[0].0;
                    let centered = if v > P / 2 { (P - v) as u128 } else { v as u128 };
                    if centered > (1 << 40) {
                        huge += 1;
                    }
                    sq += centered * centered;
                    let _ = iota;
                }
            }
            assert!(huge > 128, "trial {trial}: only {huge} long rows");
            assert!(sq > bound * bound, "trial {trial}: projection must not be short");
        }
    }

    /// Ring projection equals the negacyclic products computed coefficient by coefficient, and
    /// the ring lifts satisfy `ct(<lift_k, y>) = sum_row omega_k[row] (Pi y)[row]` mod `q`.
    #[test]
    fn ring_projection_and_lifts_match_definition() {
        let mut st = 0x5eed_u64;
        for &n in &[1usize, 3, 37] {
            let y = random_witness(n, &mut st, 900);
            let seeds: [[u8; 32]; JL_MAPS] = std::array::from_fn(|i| [(n as u8) ^ (17 * i as u8); 32]);
            let v = project_ring_512_i16_with_threads(&seeds, &y, 3);
            assert_eq!(v, project_ring_512_i16_with_threads(&seeds, &y, 1), "thread count");
            let y32: Vec<[i32; D]> = y.iter().map(|p| p.map(i32::from)).collect();
            assert_eq!(v, project_ring_512_i32_with_threads(&seeds, &y32, 2));
            // Reference: full negacyclic product per column, first 32 coefficients.
            let keys = ring_jl_keys(&seeds);
            let mut want = [0i64; JL_ZK_ROWS];
            for (j, yj) in y.iter().enumerate() {
                for (iota, key) in keys.iter().enumerate() {
                    for (b, g) in ring_col_trits(key, j).iter().enumerate() {
                        let mut prod = [0i64; D];
                        for i in 0..D {
                            for t in 0..D {
                                let v = i64::from(g[i]) * i64::from(yj[t]);
                                if i + t < D {
                                    prod[i + t] += v;
                                } else {
                                    prod[i + t - D] -= v;
                                }
                            }
                        }
                        for k in 0..JL_RING_BLOCK_ROWS {
                            want[iota * JL_ROWS + b * JL_RING_BLOCK_ROWS + k] += prod[k];
                        }
                    }
                }
            }
            assert_eq!(v, want, "n = {n}");
            // Lift identity.
            let omegas: [[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS] = std::array::from_fn(|k| {
                std::array::from_fn(|iota| {
                    std::array::from_fn(|r| F::from_u64(splitmix64(&mut st) % P).add(F::from_u64((k + iota + r) as u64)))
                })
            });
            let lifts = ring_three_lifts_with_threads(&seeds, &omegas, n, 2);
            let y_rq: Vec<Rq> = y.iter().map(lift_i16_poly).collect();
            let mut v_maps = [[0i64; JL_ROWS]; JL_MAPS];
            v_maps[0].copy_from_slice(&v[..JL_ROWS]);
            v_maps[1].copy_from_slice(&v[JL_ROWS..]);
            for k in 0..JL_LIFTS {
                let ip = ring_inner_product(&lifts[k], &y_rq);
                assert_eq!(ip.0[0], lift_expected_ct(&omegas[k], &v_maps), "lift {k}, n = {n}");
            }
        }
    }

    fn random_witness(n: usize, state: &mut u64, bound: i16) -> Vec<[i16; D]> {
        let span = (2 * (bound as i64) + 1) as u64;
        (0..n)
            .map(|_| {
                let mut poly = [0i16; D];
                for c in &mut poly {
                    *c = ((splitmix64(state) % span) as i64 - (bound as i64)) as i16;
                }
                poly
            })
            .collect()
    }

    /// Independent single-block portable reference projection without Four-Russians tables or
    /// batched SIMD CTR helpers.
    fn project_naive_ref(seed: &[u8; 32], nonce: u8, y: &[[i16; D]]) -> [i64; JL_ROWS] {
        let mut xof = Shake256::new();
        xof.absorb(b"zkdrk-jl-pi-v4");
        xof.absorb(seed);
        xof.absorb(&[nonce]);
        let mut key_bytes = [0u8; 32];
        xof.squeeze(&mut key_bytes);
        let key = Aes256Key::new(key_bytes);

        let mut out = [0i64; JL_ROWS];
        for (col, y_col) in y.iter().enumerate() {
            let col_u32 = u32::try_from(col).unwrap();
            for j in 0..JL_ROWS {
                let row_bytes = key.encrypt_block_portable(counter_block(j as u32, col_u32, 0));
                let mut sum = 0i64;
                for g in 0..BYTES_PER_RING {
                    let byte = row_bytes[g];
                    for s in 0..4 {
                        let bits = (byte >> (2 * s)) & 0b11;
                        let entry: i64 = match bits {
                            0b00 | 0b10 => 0,
                            0b01 => 1,
                            0b11 => -1,
                            _ => unreachable!(),
                        };
                        sum += entry * (y_col[g * 4 + s] as i64);
                    }
                }
                out[j] += sum;
            }
        }
        out
    }

    #[test]
    fn bit_mapping_and_empirical_entry_distribution() {
        // Check all 256 byte entries against the documented 2-bit mapping.
        for byte in 0..256usize {
            let decoded = BYTE_ENTRIES[byte];
            for s in 0..4 {
                let bits = (byte >> (2 * s)) & 0b11;
                let expected = match bits {
                    0b00 | 0b10 => 0i8,
                    0b01 => 1i8,
                    0b11 => -1i8,
                    _ => unreachable!(),
                };
                assert_eq!(decoded[s], expected, "byte={byte:#04x}, slot={s}");
            }
        }

        // Empirical distribution over 128 * 256 * 64 = 2^21 = 2,097,152 (>= 2^20) streamed entries.
        let seed = [0x42u8; 32];
        let key = derive_jl_key(&seed, 7);
        let mut buf = [0u8; BYTES_PER_COL];
        let mut c_zero = 0u64;
        let mut c_pos = 0u64;
        let mut c_neg = 0u64;
        let cols = 128usize;
        for col in 0..cols {
            fill_col_bytes(&key, col, &mut buf);
            for &byte in &buf {
                for &e in &BYTE_ENTRIES[byte as usize] {
                    match e {
                        0 => c_zero += 1,
                        1 => c_pos += 1,
                        -1 => c_neg += 1,
                        _ => panic!("unexpected entry {e}"),
                    }
                }
            }
        }
        let n_samples = (JL_ROWS * D * cols) as u64;
        assert_eq!(c_zero + c_pos + c_neg, n_samples);
        assert!(n_samples >= (1u64 << 20));

        let total = n_samples as f64;
        for (label, count, p) in [
            ("0", c_zero, 0.5f64),
            ("+1", c_pos, 0.25f64),
            ("-1", c_neg, 0.25f64),
        ] {
            let expected = total * p;
            let sigma = (total * p * (1.0 - p)).sqrt();
            let z = ((count as f64) - expected).abs() / sigma;
            assert!(
                z <= 6.0,
                "entry {label} count {count} deviates by {z:.3} sigma (expected {expected:.1} +- {:.1})",
                6.0 * sigma
            );
        }

        // Verify empirical mean (target 0, var = 1/2) and second moment (target 1/2, var = 1/4)
        // are also within 6 sigma.
        let sum = (c_pos as i64 - c_neg as i64) as f64;
        let mean_z = sum.abs() / (total * 0.5).sqrt();
        assert!(mean_z <= 6.0, "empirical mean deviates by {mean_z:.3} sigma");
        let sum_sq = (c_pos + c_neg) as f64;
        let sq_z = (sum_sq - total * 0.5).abs() / (total * 0.25).sqrt();
        assert!(sq_z <= 6.0, "empirical E[e^2] deviates by {sq_z:.3} sigma");
    }

    #[test]
    fn aes_ctr_key_derivation_counter_layout_and_domain_separation() {
        let seed = [0x6Bu8; 32];
        let nonce = 19u8;
        let key = derive_jl_key(&seed, nonce);

        // Key must equal SHAKE256("zkdrk-jl-pi-v4" || seed || [nonce])[..32].
        let mut xof = Shake256::new();
        xof.absorb(b"zkdrk-jl-pi-v4");
        xof.absorb(&seed);
        xof.absorb(&[nonce]);
        let mut expected_key_bytes = [0u8; 32];
        xof.squeeze(&mut expected_key_bytes);
        let expected_key = Aes256Key::new(expected_key_bytes);

        // Distinct domain tags produce distinct keys.
        let mut xof_v3 = Shake256::new();
        xof_v3.absorb(b"zkdrk-jl-pi-v3");
        xof_v3.absorb(&seed);
        xof_v3.absorb(&[nonce]);
        let mut v3_key_bytes = [0u8; 32];
        xof_v3.squeeze(&mut v3_key_bytes);
        assert_ne!(expected_key_bytes, v3_key_bytes);

        // Column expansion must match per-row random access and portable single-block encryption.
        for col in [0usize, 1, 7, 1024] {
            let mut col_buf = [0u8; BYTES_PER_COL];
            fill_col_bytes(&key, col, &mut col_buf);
            let mut port_buf = [0u8; BYTES_PER_COL];
            expected_key.ctr_rows_bytes_portable(0, col as u32, &mut port_buf);
            assert_eq!(col_buf, port_buf, "hardware vs portable mismatch at col={col}");

            for j in 0..JL_ROWS {
                let row_blk = row_col_bytes(&key, j, col);
                let direct_blk =
                    expected_key.encrypt_block_portable(counter_block(j as u32, col as u32, 0));
                assert_eq!(row_blk, direct_blk, "row_col_bytes mismatch at ({j}, {col})");
                assert_eq!(
                    &col_buf[j * BYTES_PER_RING..(j + 1) * BYTES_PER_RING],
                    &row_blk,
                    "column slice mismatch at ({j}, {col})"
                );
            }
        }
    }

    #[test]
    fn prover_and_verifier_derive_identical_jl_matrices() {
        let mut state = 0x51E1_E999_ABCD_1234u64;
        let seeds = [[0x21u8; 32], [0x87u8; 32]];
        let nonces = [3u8, 29u8];
        let n = 12usize;

        // 1. Entry-by-entry matrix equivalence: extract every matrix entry Pi[iota][j, 64*col + k]
        //    via the prover's `project_with_threads` on unit basis vectors, and compare directly
        //    against the verifier's `row_as_ring_vector` (undone from X -> X^{-1} conjugation).
        for iota in 0..JL_MAPS {
            let verifier_rows: Vec<Vec<Rq>> = (0..JL_ROWS)
                .map(|j| row_as_ring_vector(&seeds[iota], nonces[iota], j, n))
                .collect();

            for col in 0..n {
                for k in 0..D {
                    let mut basis = vec![[0i16; D]; n];
                    basis[col][k] = 1;
                    let prover_col = project_with_threads(&seeds[iota], nonces[iota], &basis, 4);
                    for j in 0..JL_ROWS {
                        let expected = i64_to_f(prover_col[j]);
                        let verifier_entry = if k == 0 {
                            verifier_rows[j][col].0[0]
                        } else {
                            verifier_rows[j][col].0[D - k].neg()
                        };
                        assert_eq!(
                            verifier_entry, expected,
                            "matrix mismatch map={iota} row={j} col={col} coeff={k}"
                        );
                    }
                }
            }
        }

        // 2. Full fold-level lift equivalence: multi-threaded prover vs single-threaded verifier
        //    must produce bit-identical lifts and satisfy the exact constant-term lift identity.
        let n_fold = 96usize;
        let y = random_witness(n_fold, &mut state, 2048);
        let y_rq: Vec<Rq> = y.iter().map(lift_i16_poly).collect();
        let p_jl = [
            project_with_threads(&seeds[0], nonces[0], &y, 4),
            project_with_threads(&seeds[1], nonces[1], &y, 4),
        ];
        let mut omegas = [[[F::ZERO; JL_ROWS]; JL_MAPS]; JL_LIFTS];
        for k in 0..JL_LIFTS {
            for iota in 0..JL_MAPS {
                for j in 0..JL_ROWS {
                    omegas[k][iota][j] = F::from_u64(splitmix64(&mut state));
                }
            }
        }

        let prover_lifts =
            aggregate_two_maps_three_lifts_with_threads(&seeds, nonces, &omegas, n_fold, 4);
        let verifier_lifts =
            aggregate_two_maps_three_lifts_with_threads(&seeds, nonces, &omegas, n_fold, 1);

        for k in 0..JL_LIFTS {
            assert_eq!(prover_lifts[k].len(), n_fold);
            assert_eq!(verifier_lifts[k].len(), n_fold);
            for col in 0..n_fold {
                assert_eq!(
                    prover_lifts[k][col].0, verifier_lifts[k][col].0,
                    "prover vs verifier lift mismatch lift={k} col={col}"
                );
            }
            let ct = ring_inner_product(&verifier_lifts[k], &y_rq).0[0];
            assert_eq!(ct, lift_expected_ct(&omegas[k], &p_jl), "lift {k} ct mismatch");
        }
    }

    #[test]
    fn project_matches_reference_extremes_and_threads() {
        let seed = [0xA5u8; 32];
        let mut state = 0x1122_3344_5566_7788u64;

        // Empty witness
        let empty: &[[i16; D]] = &[];
        assert_eq!(project(&seed, 0, empty), [0i64; JL_ROWS]);

        // Random witnesses of varied lengths including non-powers-of-two.
        for &n in &[1usize, 7, 17, 128] {
            let y = random_witness(n, &mut state, 4096);
            let got = project(&seed, (n & 0xff) as u8, &y);
            let expected = project_naive_ref(&seed, (n & 0xff) as u8, &y);
            assert_eq!(got, expected, "mismatch at n={n}");
        }

        // Extreme i16::MIN and i16::MAX coefficients to verify zero i32 table overflow.
        let mut extreme = vec![[i16::MIN; D]; 16];
        for col in (1..16).step_by(2) {
            extreme[col] = [i16::MAX; D];
        }
        assert_eq!(
            project(&seed, 99, &extreme),
            project_naive_ref(&seed, 99, &extreme)
        );

        // Changing seed or nonce changes the projection.
        let y = random_witness(16, &mut state, 500);
        let p0 = project(&seed, 0, &y);
        let p1 = project(&seed, 1, &y);
        let mut seed2 = seed;
        seed2[0] ^= 1;
        let p2 = project(&seed2, 0, &y);
        assert_ne!(p0, p1);
        assert_ne!(p0, p2);

        // Thread-count invariance across varied lengths.
        let th_seed = [0x3Cu8; 32];
        for &n in &[0usize, 1, 5, 37, 256] {
            let y = random_witness(n, &mut state, 2048);
            let seq = project_with_threads(&th_seed, 3, &y, 1);
            for th in [1usize, 2, 3, 5, 8, 16] {
                let par = project_with_threads(&th_seed, 3, &y, th);
                assert_eq!(par, seq, "thread mismatch at n={n}, threads={th}");
            }
        }
    }

    #[test]
    fn row_as_ring_vector_ct_identity() {
        let seed = [0x7Eu8; 32];
        let nonce = 11;

        // 1. Isolate every single polynomial coefficient index k in 0..64 via unit basis vectors.
        for k in 0..D {
            let mut unit = [[0i16; D]; 1];
            unit[0][k] = 1;
            let p = project(&seed, nonce, &unit);
            let y_rq = [lift_i16_poly(&unit[0])];
            for &j in &[0usize, 1, 127, 255] {
                let phi_j = row_as_ring_vector(&seed, nonce, j, 1);
                let ct = ring_inner_product(&phi_j, &y_rq).0[0];
                assert_eq!(ct, i64_to_f(p[j]), "basis k={k}, row j={j}");
            }
        }

        // 2. Check all 256 rows for random y at N = 16.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let y_small = random_witness(16, &mut state, 4096);
        let y_small_rq: Vec<Rq> = y_small.iter().map(lift_i16_poly).collect();
        let p_small = project(&seed, nonce, &y_small);
        for j in 0..JL_ROWS {
            let phi_j = row_as_ring_vector(&seed, nonce, j, y_small.len());
            let ct = ring_inner_product(&phi_j, &y_small_rq).0[0];
            assert_eq!(ct, i64_to_f(p_small[j]), "mismatch on row j={j}");
        }

        // 3. Check larger random y (N = 256) on sampled rows including endpoints.
        let y_med = random_witness(256, &mut state, 8192);
        let y_med_rq: Vec<Rq> = y_med.iter().map(lift_i16_poly).collect();
        let p_med = project(&seed, nonce, &y_med);
        for &j in &[0usize, 1, 17, 63, 127, 128, 200, 254, 255] {
            let phi_j = row_as_ring_vector(&seed, nonce, j, y_med.len());
            let ct = ring_inner_product(&phi_j, &y_med_rq).0[0];
            assert_eq!(ct, i64_to_f(p_med[j]), "mismatch on N=256 row j={j}");
        }
    }

    #[test]
    fn aggregate_rows_matches_direct_sum_and_weighted_projection() {
        let seed = [0x5Au8; 32];
        let nonce = 42;
        let mut state = 0xC001_D00D_F00D_BEEFu64;

        let mut omega = [F::ZERO; JL_ROWS];
        for w in &mut omega {
            *w = F::from_u64(splitmix64(&mut state));
        }

        // 1. Exact polynomial-level equality with sum_j omega[j] * phi_j for N = 8.
        let n_small = 8;
        let agg_small = aggregate_rows(&seed, nonce, &omega, n_small);
        assert_eq!(agg_small.len(), n_small);
        let mut direct = vec![Rq::zero(); n_small];
        for j in 0..JL_ROWS {
            let phi_j = row_as_ring_vector(&seed, nonce, j, n_small);
            let wj = omega[j];
            for col in 0..n_small {
                for k in 0..D {
                    direct[col].0[k] = direct[col].0[k].add(wj.mul(phi_j[col].0[k]));
                }
            }
        }
        for col in 0..n_small {
            assert_eq!(agg_small[col].0, direct[col].0, "direct sum mismatch at col={col}");
        }

        // 2. Constant-term identity ct(<aggregate, y>) == sum_j omega[j] * p[j] mod q
        //    at N = 64 and N = 512, plus edge omegas (all zero, single-hot, all P - 1).
        for &n in &[0usize, 64, 512] {
            let y = random_witness(n, &mut state, 4096);
            let y_rq: Vec<Rq> = y.iter().map(lift_i16_poly).collect();
            let p = project(&seed, nonce, &y);

            let mut single_hot = [F::ZERO; JL_ROWS];
            single_hot[173] = F::from_u64(0x1234_5678_9ABC_DEF0);
            let edge_omegas = [
                omega,
                [F::ZERO; JL_ROWS],
                single_hot,
                [F(P - 1); JL_ROWS],
            ];

            for (case_idx, om) in edge_omegas.iter().enumerate() {
                let agg = aggregate_rows(&seed, nonce, om, n);
                assert_eq!(agg.len(), n);
                let ct = ring_inner_product(&agg, &y_rq).0[0];
                let mut rhs = F::ZERO;
                for j in 0..JL_ROWS {
                    rhs = rhs.add(om[j].mul(i64_to_f(p[j])));
                }
                assert_eq!(ct, rhs, "ct identity failed for n={n}, omega case={case_idx}");
            }
        }
    }

    #[test]
    fn l2_sq_exact_and_jl_expectation_ratio() {
        // Exact unit checks for l2_sq.
        assert_eq!(l2_sq(&[0i64; JL_ROWS]), 0);
        assert_eq!(l2_sq(&[-3i64, 4, 0, -5]), 9 + 16 + 25);
        let big = 1_000_000_000i64;
        assert_eq!(l2_sq(&[big, -big]), 2u128 * (big as u128) * (big as u128));

        // Statistical test: mean of ||Pi * y||_2^2 / ||y||_2^2 over 50 trials within 10% of 128.
        let mut state = 0xCAFE_0123_4567_89ABu64;
        let trials = 50usize;
        let n = 64usize; // 4,096 coordinates per trial
        let mut ratio_sum = 0.0f64;

        for trial in 0..trials {
            let mut seed = [0u8; 32];
            for chunk in seed.as_chunks_mut::<8>().0 {
                chunk.copy_from_slice(&splitmix64(&mut state).to_le_bytes());
            }
            let y = random_witness(n, &mut state, 1024);
            let y_norm_sq = witness_l2_sq(&y);
            assert!(y_norm_sq > 0);

            let p = project(&seed, trial as u8, &y);
            let p_norm_sq = l2_sq(&p);
            ratio_sum += (p_norm_sq as f64) / (y_norm_sq as f64);
        }

        let mean_ratio = ratio_sum / (trials as f64);
        assert!(
            (mean_ratio - 128.0).abs() <= 12.8,
            "mean ||p||^2 / ||y||^2 over {trials} trials was {mean_ratio:.3}, expected within 10% of 128"
        );
    }

    #[test]
    fn two_map_retry_and_norm_check() {
        let mut state = 0x1357_9BDF_2468_ACE0u64;
        let y = random_witness(32, &mut state, 512);
        let y_norm = (witness_l2_sq(&y) as f64).sqrt().ceil() as u64;
        let seeds = [[0x11u8; 32], [0x22u8; 32]];

        // Honest witness with beta >= ||y||_2 succeeds with both maps passing norm check.
        let (nonces, p_jl) = project_two_maps_with_retry(&seeds, &y, y_norm)
            .expect("honest witness must pass two-map JL retry");
        assert!(check_projection_norm(&p_jl[0], y_norm));
        assert!(check_projection_norm(&p_jl[1], y_norm));
        assert_eq!(p_jl[0], project(&seeds[0], nonces[0], &y));
        assert_eq!(p_jl[1], project(&seeds[1], nonces[1], &y));

        // Oversized witness exceeding s_JL * beta fails all 256 nonces.
        let tight_beta = y_norm / 3;
        assert!(project_two_maps_with_retry(&seeds, &y, tight_beta).is_none());

        // Untrusted extreme i64 entries must be rejected cleanly without overflowing u128.
        let mut bad = [0i64; JL_ROWS];
        bad[0] = i64::MAX;
        assert!(!check_projection_norm(&bad, y_norm));
        bad[0] = i64::MIN;
        assert!(!check_projection_norm(&bad, y_norm));
    }

    /// The dot-product projection must equal the portable byte-table projection for random
    /// columns, for all-extreme columns (`i16::MIN`, `i16::MAX`, which takes the per-column
    /// fallback, and the largest value on the fast path), and for lengths around the tile size.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn dotprod_projection_matches_byte_tables() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            eprintln!("dotprod_projection_matches_byte_tables: no dotprod feature, skipped");
            return;
        }
        let mut state = 0x5EED_D07D_0000_0001u64;
        let key = derive_jl_key(&[0x42u8; 32], 7);
        for n in [1usize, DOTPROD_TILE - 1, DOTPROD_TILE, 3 * DOTPROD_TILE + 5] {
            let mut y = random_witness(n, &mut state, i16::MAX);
            for (i, col) in y.iter_mut().enumerate() {
                match i % 5 {
                    1 => *col = [i16::MIN; D],
                    2 => *col = [i16::MAX; D],
                    3 => *col = [0x7F7F; D],
                    4 => col[17] = 0x7F80,
                    _ => {}
                }
            }
            let want = project_column_range_scalar(&key, 11, &y);
            let mut got = [0i64; JL_ROWS];
            project_columns_dotprod(&key, 11, &y, &mut got);
            assert_eq!(got, want, "n = {n}");
        }
    }

    /// The packed-table kernel must reproduce the portable quad-table loop for random weights,
    /// for the largest canonical weight in every row (maximal lane sums), and for column counts
    /// that are not a multiple of the kernel tile, including a nonzero starting column.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn packed_lift_kernel_matches_portable_quad_tables() {
        let mut state = 0x0BAD_5EED_1234_5678u64;
        let seeds = [[0x21u8; 32], [0x7Eu8; 32]];
        let keys = [derive_jl_key(&seeds[0], 3), derive_jl_key(&seeds[1], 9)];
        for case in 0..3 {
            let mut omegas = [[[F::ZERO; JL_ROWS]; JL_MAPS]; JL_LIFTS];
            for k in 0..JL_LIFTS {
                for iota in 0..JL_MAPS {
                    for j in 0..JL_ROWS {
                        omegas[k][iota][j] = match case {
                            0 => F::from_u64(splitmix64(&mut state)),
                            1 => F(P - 1),
                            _ => F((1u64 << 56) - 1 + (j as u64 & 1)),
                        };
                    }
                }
            }
            let quad = build_three_lift_quad_tables(&omegas);
            let packed = build_three_lift_packed_tables(&omegas);
            let mut scratch = PackedLiftScratch::new_boxed();
            for (col_lo, n) in [(0usize, 1usize), (5, 19), (1000, 2 * PACKED_TILE)] {
                let mut want = [vec![Rq::zero(); n], vec![Rq::zero(); n], vec![Rq::zero(); n]];
                let mut got = want.clone();
                {
                    let [w0, w1, w2] = &mut want;
                    aggregate_three_lifts_range(&keys, &quad, col_lo, w0, w1, w2);
                    let [g0, g1, g2] = &mut got;
                    aggregate_three_lifts_range_packed(
                        &keys, &packed, col_lo, g0, g1, g2, &mut scratch,
                    );
                }
                for k in 0..JL_LIFTS {
                    for col in 0..n {
                        assert_eq!(got[k][col].0, want[k][col].0, "case {case} lift {k} col {col}");
                    }
                }
            }
        }
    }

    #[test]
    fn aggregate_two_maps_three_lifts_matches_individual_and_ct() {
        let mut state = 0xFACE_B00C_DEAD_C0DEu64;
        let n = 64usize;
        let y = random_witness(n, &mut state, 1024);
        let y_rq: Vec<Rq> = y.iter().map(lift_i16_poly).collect();
        let seeds = [[0x33u8; 32], [0x44u8; 32]];
        let nonces = [5u8, 17u8];
        let p_jl = [
            project(&seeds[0], nonces[0], &y),
            project(&seeds[1], nonces[1], &y),
        ];

        let mut omegas = [[[F::ZERO; JL_ROWS]; JL_MAPS]; JL_LIFTS];
        for k in 0..JL_LIFTS {
            for iota in 0..JL_MAPS {
                for j in 0..JL_ROWS {
                    omegas[k][iota][j] = F::from_u64(splitmix64(&mut state));
                }
            }
        }

        let lifts = aggregate_two_maps_three_lifts(&seeds, nonces, &omegas, n);
        for k in 0..JL_LIFTS {
            assert_eq!(lifts[k].len(), n);
            let a0 = aggregate_rows(&seeds[0], nonces[0], &omegas[k][0], n);
            let a1 = aggregate_rows(&seeds[1], nonces[1], &omegas[k][1], n);
            for col in 0..n {
                assert_eq!(lifts[k][col].0, a0[col].add(&a1[col]).0, "lift {k} col {col}");
            }
            let ct = ring_inner_product(&lifts[k], &y_rq).0[0];
            let expected = lift_expected_ct(&omegas[k], &p_jl);
            assert_eq!(ct, expected, "ct mismatch on lift {k}");
        }
    }

    // ------------------------------------------------------------------------
    // Tests for i32 projection and committed-sign bimodal Rej_0 512-row JL
    // ------------------------------------------------------------------------

    fn project_naive_ref_i32(seed: &[u8; 32], nonce: u8, y: &[[i32; D]]) -> [i64; JL_ROWS] {
        let key = derive_jl_key(seed, nonce);
        let mut out = [0i64; JL_ROWS];
        for (col, y_col) in y.iter().enumerate() {
            let col_u32 = u32::try_from(col).unwrap();
            for j in 0..JL_ROWS {
                let row_bytes = key.encrypt_block_portable(counter_block(j as u32, col_u32, 0));
                let mut sum = 0i64;
                for g in 0..BYTES_PER_RING {
                    let entries = BYTE_ENTRIES[row_bytes[g] as usize];
                    for s in 0..4 {
                        sum += (entries[s] as i64) * (y_col[g * 4 + s] as i64);
                    }
                }
                out[j] += sum;
            }
        }
        out
    }

    fn lift_i64_poly(poly: &[i64; D]) -> Rq {
        let mut coeffs = [F::ZERO; D];
        for k in 0..D {
            coeffs[k] = i64_to_f(poly[k]);
        }
        Rq(coeffs)
    }

    fn lift_i32_poly(poly: &[i32; D]) -> Rq {
        let mut coeffs = [F::ZERO; D];
        for k in 0..D {
            coeffs[k] = i64_to_f(poly[k] as i64);
        }
        Rq(coeffs)
    }

    /// Standard normal CDF approximation (Abramowitz--Stegun 7.1.26, test-only).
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

    /// Two-sample Kolmogorov--Smirnov statistic `D = sup_x |F_a(x) - F_b(x)|`.
    fn ks_two_sample_f64(a: &[f64], b: &[f64]) -> f64 {
        let mut sa = a.to_vec();
        let mut sb = b.to_vec();
        sa.sort_by(|x, y| x.total_cmp(y));
        sb.sort_by(|x, y| x.total_cmp(y));
        let na = sa.len() as f64;
        let nb = sb.len() as f64;
        let (mut i, mut j) = (0usize, 0usize);
        let mut max_d = 0.0f64;
        while i < sa.len() && j < sb.len() {
            let x = if sa[i] <= sb[j] { sa[i] } else { sb[j] };
            while i < sa.len() && sa[i] <= x {
                i += 1;
            }
            while j < sb.len() && sb[j] <= x {
                j += 1;
            }
            let diff = ((i as f64) / na - (j as f64) / nb).abs();
            if diff > max_d {
                max_d = diff;
            }
        }
        max_d
    }

    /// Two-sample Pearson chi-square homogeneity statistic over pre-binned counts `ca, cb`.
    fn chi2_two_sample(ca: &[usize], cb: &[usize]) -> (f64, usize) {
        assert_eq!(ca.len(), cb.len());
        let na: f64 = ca.iter().sum::<usize>() as f64;
        let nb: f64 = cb.iter().sum::<usize>() as f64;
        let n_tot = na + nb;
        let mut stat = 0.0f64;
        let mut active_bins = 0usize;
        for (&a, &b) in ca.iter().zip(cb.iter()) {
            let col_sum = (a + b) as f64;
            if col_sum == 0.0 {
                continue;
            }
            active_bins += 1;
            let ea = col_sum * na / n_tot;
            let eb = col_sum * nb / n_tot;
            let da = (a as f64) - ea;
            let db = (b as f64) - eb;
            stat += da * da / ea + db * db / eb;
        }
        (stat, active_bins.saturating_sub(1))
    }

    /// Wilson--Hilferty upper-tail chi-square critical threshold at alpha = 0.001 (z = 3.09023).
    fn chi2_crit_001(df: usize) -> f64 {
        if df <= 1 {
            return 10.828;
        }
        let k = df as f64;
        let z = 3.09023;
        let term = 1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt();
        k * term * term * term
    }

    #[test]
    fn project_i32_matches_i16_and_naive_and_threads() {
        let seed = [0x91u8; 32];
        let mut state = 0xBEEF_1234_5678_9ABCu64;

        // Empty witness.
        let empty: &[[i32; D]] = &[];
        assert_eq!(project_i32(&seed, 0, empty), [0i64; JL_ROWS]);

        // Widened i16 witnesses must produce bit-identical results across i16 and i32 projections.
        for &n in &[1usize, 7, 33, 64] {
            let y16 = random_witness(n, &mut state, 8192);
            let y32: Vec<[i32; D]> = y16.iter().map(|p| p.map(|v| v as i32)).collect();
            assert_eq!(witness_l2_sq_i32(&y32), witness_l2_sq(&y16));
            let p16 = project_with_threads(&seed, 0, &y16, 2);
            let p32 = project_i32_with_threads(&seed, 0, &y32, 2);
            assert_eq!(p32, p16, "i32 vs i16 mismatch at n={n}");
        }

        // Large i32 witnesses (including Fold-6 range +-4.8e6 and extreme i32::MIN/MAX).
        let mut y_big = vec![[0i32; D]; 11];
        for col in 0..y_big.len() {
            for k in 0..D {
                let r = (splitmix64(&mut state) % 9_600_001) as i64 - 4_800_000;
                y_big[col][k] = r as i32;
            }
        }
        let ref_big = project_naive_ref_i32(&seed, 0, &y_big);
        for th in [1usize, 2, 3, 5] {
            assert_eq!(
                project_i32_with_threads(&seed, 0, &y_big, th),
                ref_big,
                "i32 large mismatch at threads={th}"
            );
        }

        let mut extreme = vec![[i32::MIN; D]; 4];
        extreme[1] = [i32::MAX; D];
        extreme[3] = [i32::MAX; D];
        assert_eq!(
            project_i32_with_threads(&seed, 0, &extreme, 2),
            project_naive_ref_i32(&seed, 0, &extreme)
        );
    }

    #[test]
    fn bimodal_jl_params_and_roundtrip_i16_and_i32() {
        // 1. Verify exact integer parameters against closed-form formulas at small and large betas.
        assert!(BimodalJlParams::try_new(0, 4, 5).is_none());
        assert!(BimodalJlParams::try_new(100, 0, 5).is_none());
        assert!(BimodalJlParams::try_new(100, 4, 0).is_none());

        for &(beta, is_l1) in &[
            (1u64, true),
            (1u64, false),
            (256u64, true),
            (615_722u64, true),
            (4_645_000u64, false),
        ] {
            let p = if is_l1 {
                BimodalJlParams::level1(beta)
            } else {
                BimodalJlParams::level2_to_7(beta)
            };
            let gamma = (p.gamma_num as f64) / (p.gamma_den as f64);
            let exp_b_pi = (551.0f64.sqrt() * (beta as f64)).ceil() as u64;
            assert_eq!(p.b_pi, exp_b_pi, "b_pi mismatch beta={beta}");
            let exp_sigma = (gamma * (p.b_pi as f64)).ceil() as u64;
            assert_eq!(p.sigma, exp_sigma, "sigma mismatch beta={beta}");
            let exp_b_p = (1.467 * 512.0f64.sqrt() * (p.sigma as f64)).floor() as u64;
            assert_eq!(p.b_p, exp_b_p, "b_p mismatch beta={beta}");
            let exp_b_p_inf = (14.52 * (p.sigma as f64)).floor() as u64;
            assert_eq!(p.b_p_inf, exp_b_p_inf, "b_p_inf mismatch beta={beta}");
            assert_eq!(p.max_tries, JL_REJ0_MAX_TRIES);
        }

        // 2. Full roundtrip with real blinded Ajtai commitment u_JL on i16 (level 1, gamma = 0.80)
        //    and i32 (levels 2..7, gamma = 1.25), checking transcript equality, exact integer
        //    relation Pi * Y + y' == b * p_JL, commitment opening, and 3-lift constant-term identity.
        let mut state = 0xABCD_EF01_2345_6789u64;
        let commit_params = BimodalJlCommitParams::with_crt_blinding(
            2,
            11,
            6,
            8,
            [0x1Au8; 32],
            [0x2Bu8; 32],
        );
        let committer = BimodalJlCommitter::new(commit_params.clone());
        let mut rng = zk::Shake256Rng::from_seed(b"jl-roundtrip", &zk::test_seed(b"seed-1"));

        // --- i16 witness at gamma = 0.80 ---
        let y16 = random_witness(8, &mut state, 128);
        let beta16 = ceil_isqrt_u128(witness_l2_sq(&y16)) as u64;
        let params16 = BimodalJlParams::level1(beta16);

        let mut tr_p = Transcript::new(b"test-bimodal-jl-i16");
        let out16 = prove_bimodal_jl_512_i16_with_threads(&y16, &params16, &mut tr_p, &mut rng, 2, |ym, b, tr, r| {
            committer.commit_and_absorb(ym, b, tr, r)
        })
        .expect("honest i16 bimodal JL must accept");

        assert!(out16.sign == 1 || out16.sign == -1);
        assert!((1..=params16.max_tries).contains(&out16.tries));
        assert!(verify_bimodal_jl_commitment_opening(
            &commit_params,
            &out16.commit,
            &out16.y_mask,
            out16.sign
        ));

        let mut tr_v = Transcript::new(b"test-bimodal-jl-i16");
        absorb_bimodal_jl_commitment(&mut tr_v, &out16.commit.u_jl);
        let v_seeds16 =
            verify_bimodal_jl_512(&mut tr_v, &out16.p_jl, &params16).expect("verifier must accept");
        assert_eq!(v_seeds16, out16.jl_seeds);
        assert_eq!(tr_p.challenge_fq4(b"post"), tr_v.challenge_fq4(b"post"));

        // Exact integer relation Pi * Y + y' == sign * p_JL across all 512 coordinates.
        let v16 = project_512_i16_with_threads(&out16.jl_seeds, &y16, 1);
        for j in 0..JL_ZK_ROWS {
            assert_eq!(
                v16[j] + out16.y_mask[j],
                (out16.sign as i64) * out16.p_jl[j],
                "i16 JL relation mismatch at row {j}"
            );
        }

        // Exact 3-lift constant-term identity:
        // ct(<lifts_phi[k], Y> + <Omega_k, y_mask_rings>) - sign * <omega_k, p_jl> == 0 (mod P).
        let mut omegas = [[[F::ZERO; JL_ROWS]; JL_MAPS]; JL_LIFTS];
        for k in 0..JL_LIFTS {
            for iota in 0..JL_MAPS {
                for j in 0..JL_ROWS {
                    omegas[k][iota][j] = F::from_u64(splitmix64(&mut state));
                }
            }
        }
        let lifts = aggregate_two_maps_three_lifts(
            &out16.jl_seeds,
            [JL_ZK_NONCE; JL_MAPS],
            &omegas,
            y16.len(),
        );
        let y16_rq: Vec<Rq> = y16.iter().map(lift_i16_poly).collect();
        let ym16_rq: Vec<Rq> = out16.y_mask_as_rings().iter().map(lift_i64_poly).collect();
        let p16_maps = out16.p_jl_as_maps();
        let sign16_f = i64_to_f(out16.sign as i64);
        for k in 0..JL_LIFTS {
            let omega_rings = jl_mask_lift_weights(&omegas[k]);
            let ct_y = ring_inner_product(&lifts[k], &y16_rq).0[0];
            let ct_m = ring_inner_product(&omega_rings, &ym16_rq).0[0];
            let expected = sign16_f.mul(lift_expected_ct(&omegas[k], &p16_maps));
            assert_eq!(ct_y.add(ct_m), expected, "i16 lift {k} identity failed");
        }

        // --- i32 witness at gamma = 1.25 ---
        let mut y32 = vec![[0i32; D]; 6];
        for col in 0..y32.len() {
            for k in 0..D {
                y32[col][k] = ((splitmix64(&mut state) % 200_001) as i64 - 100_000) as i32;
            }
        }
        let beta32 = ceil_isqrt_u128(witness_l2_sq_i32(&y32)) as u64;
        let params32 = BimodalJlParams::level2_to_7(beta32);

        let mut tr_p32 = Transcript::new(b"test-bimodal-jl-i32");
        let out32 = prove_bimodal_jl_512_i32_with_threads(&y32, &params32, &mut tr_p32, &mut rng, 2, |ym, b, tr, r| {
            committer.commit_and_absorb(ym, b, tr, r)
        })
        .expect("honest i32 bimodal JL must accept");

        assert!(verify_bimodal_jl_commitment_opening(
            &commit_params,
            &out32.commit,
            &out32.y_mask,
            out32.sign
        ));

        let mut tr_v32 = Transcript::new(b"test-bimodal-jl-i32");
        absorb_bimodal_jl_commitment(&mut tr_v32, &out32.commit.u_jl);
        let v_seeds32 =
            verify_bimodal_jl_512(&mut tr_v32, &out32.p_jl, &params32).expect("verifier must accept");
        assert_eq!(v_seeds32, out32.jl_seeds);
        assert_eq!(tr_p32.challenge_fq4(b"post"), tr_v32.challenge_fq4(b"post"));

        let v32 = project_512_i32_with_threads(&out32.jl_seeds, &y32, 1);
        for j in 0..JL_ZK_ROWS {
            assert_eq!(
                v32[j] + out32.y_mask[j],
                (out32.sign as i64) * out32.p_jl[j],
                "i32 JL relation mismatch at row {j}"
            );
        }

        let lifts32 = aggregate_two_maps_three_lifts(
            &out32.jl_seeds,
            [JL_ZK_NONCE; JL_MAPS],
            &omegas,
            y32.len(),
        );
        let y32_rq: Vec<Rq> = y32.iter().map(lift_i32_poly).collect();
        let ym32_rq: Vec<Rq> = out32.y_mask_as_rings().iter().map(lift_i64_poly).collect();
        let p32_maps = out32.p_jl_as_maps();
        let sign32_f = i64_to_f(out32.sign as i64);
        for k in 0..JL_LIFTS {
            let omega_rings = jl_mask_lift_weights(&omegas[k]);
            let ct_y = ring_inner_product(&lifts32[k], &y32_rq).0[0];
            let ct_m = ring_inner_product(&omega_rings, &ym32_rq).0[0];
            let expected = sign32_f.mul(lift_expected_ct(&omegas[k], &p32_maps));
            assert_eq!(ct_y.add(ct_m), expected, "i32 lift {k} identity failed");
        }

        // 3. Cap rejection and retry exhaustion leave transcript untouched.
        let mut bad_inf = out16.p_jl;
        bad_inf[17] = (params16.b_p_inf as i64) + 1;
        assert!(!check_bimodal_jl_caps(&bad_inf, &params16));
        let mut tr_bad = Transcript::new(b"bad");
        assert!(verify_bimodal_jl_512(&mut tr_bad, &bad_inf, &params16).is_none());

        let mut bad_min = [0i64; JL_ZK_ROWS];
        bad_min[0] = i64::MIN;
        assert!(!check_bimodal_jl_caps(&bad_min, &params16));
        bad_min[0] = i64::MAX;
        assert!(!check_bimodal_jl_caps(&bad_min, &params16));

        // Construct a vector satisfying l_inf <= b_p_inf on every coordinate but exceeding b_p in l2.
        let coord_over_l2 = ((params16.b_p as u128 / 22) + 1).min(params16.b_p_inf as u128) as i64;
        let bad_l2 = [coord_over_l2; JL_ZK_ROWS];
        assert!(l2_sq(&bad_l2) > crate::field::mul_wide(params16.b_p, params16.b_p));
        assert!(!check_bimodal_jl_caps(&bad_l2, &params16));

        // Oversized witness fails B_Pi check on every trial and leaves transcript untouched.
        let tiny_params = BimodalJlParams::level1(1).with_max_tries(5);
        let mut tr_fail = Transcript::new(b"exhaust-test");
        let mut tr_ref = tr_fail.clone();
        assert!(prove_bimodal_jl_512_i16_with_threads(
            &y16,
            &tiny_params,
            &mut tr_fail,
            &mut rng,
            1,
            |ym, b, tr, r| committer.commit_and_absorb(ym, b, tr, r)
        )
        .is_none());
        assert_eq!(tr_fail.challenge_fq4(b"same"), tr_ref.challenge_fq4(b"same"));
    }

    #[test]
    fn bimodal_jl_rej0_empirical_acceptance_rates() {
        // Measure empirical single-trial Rej_0 acceptance rate across N = 2,500 trials at BOTH
        // gamma_JL = 0.80 (level 1, 1/M = exp(-25/32) ~= 0.457833) and
        // gamma_JL = 1.25 (levels 2..7, 1/M = exp(-8/25) ~= 0.726149), verifying each lies
        // within 5 sigma of 1/M with full AES-CTR (nonce=0) projection and re-sampled u_JL blinding.
        let mut rng = zk::Shake256Rng::from_seed(b"jl-rej0-rate", &zk::test_seed(b"v1"));
        let commit_params = BimodalJlCommitParams::with_crt_blinding(
            2,
            11,
            6,
            8,
            [0x3Cu8; 32],
            [0x4Du8; 32],
        );
        let committer = BimodalJlCommitter::new(commit_params);

        let beta = 256u64;
        // i16 witness of exact norm beta = 256 (all 256 coords = +-16).
        let mut y16 = vec![[0i16; D]; 4];
        for col in 0..4 {
            for k in 0..D {
                y16[col][k] = if (col + k) % 2 == 0 { 16 } else { -16 };
            }
        }
        assert_eq!(witness_l2_sq(&y16), crate::field::mul_wide(beta, beta));

        // i32 witness of exact norm beta32 = 65_536 (exceeds i16::MAX on single-hot entry).
        let beta32 = 65_536u64;
        let mut y32 = vec![[0i32; D]; 4];
        for col in 0..4 {
            for k in 0..D {
                y32[col][k] = if (col + k) % 2 == 0 { 4096 } else { -4096 };
            }
        }
        assert_eq!(witness_l2_sq_i32(&y32), crate::field::mul_wide(beta32, beta32));

        let n_trials = 2_500usize;

        // 1. Level 1: gamma = 0.80 (i16 witness).
        let p_l1 = BimodalJlParams::level1(beta).with_max_tries(1);
        let exp_rate_l1 = (-25.0f64 / 32.0).exp();
        let mut acc_l1 = 0usize;
        for t in 0..n_trials {
            let mut tr = Transcript::new(b"rate-l1");
            tr.absorb_u64(b"trial", t as u64);
            if prove_bimodal_jl_512_i16_with_threads(&y16, &p_l1, &mut tr, &mut rng, 1, |ym, b, tr, r| {
                committer.commit_and_absorb(ym, b, tr, r)
            })
            .is_some()
            {
                acc_l1 += 1;
            }
        }
        let hat_l1 = (acc_l1 as f64) / (n_trials as f64);
        let se_l1 = (exp_rate_l1 * (1.0 - exp_rate_l1) / (n_trials as f64)).sqrt();
        let z_l1 = (hat_l1 - exp_rate_l1) / se_l1;
        eprintln!(
            "Rej_0 gamma=0.80 (i16): acc={acc_l1}/{n_trials} p_hat={hat_l1:.5} 1/M={exp_rate_l1:.5} z={z_l1:+.2}"
        );
        assert!(
            z_l1.abs() < 5.0,
            "gamma=0.80 empirical rate {hat_l1:.5} differs from 1/M={exp_rate_l1:.5} by {:.2} sigma",
            z_l1.abs()
        );

        // 2. Levels 2..7: gamma = 1.25 (i32 witness).
        let p_l2 = BimodalJlParams::level2_to_7(beta32).with_max_tries(1);
        let exp_rate_l2 = (-8.0f64 / 25.0).exp();
        let mut acc_l2 = 0usize;
        for t in 0..n_trials {
            let mut tr = Transcript::new(b"rate-l2");
            tr.absorb_u64(b"trial", t as u64);
            if prove_bimodal_jl_512_i32_with_threads(&y32, &p_l2, &mut tr, &mut rng, 1, |ym, b, tr, r| {
                committer.commit_and_absorb(ym, b, tr, r)
            })
            .is_some()
            {
                acc_l2 += 1;
            }
        }
        let hat_l2 = (acc_l2 as f64) / (n_trials as f64);
        let se_l2 = (exp_rate_l2 * (1.0 - exp_rate_l2) / (n_trials as f64)).sqrt();
        let z_l2 = (hat_l2 - exp_rate_l2) / se_l2;
        eprintln!(
            "Rej_0 gamma=1.25 (i32): acc={acc_l2}/{n_trials} p_hat={hat_l2:.5} 1/M={exp_rate_l2:.5} z={z_l2:+.2}"
        );
        assert!(
            z_l2.abs() < 5.0,
            "gamma=1.25 empirical rate {hat_l2:.5} differs from 1/M={exp_rate_l2:.5} by {:.2} sigma",
            z_l2.abs()
        );
    }

    #[test]
    fn bimodal_jl_accepted_distribution_witness_invariance() {
        // Verify witness invariance of the accepted p_JL distribution and retry count for two
        // distinct witnesses of equal norm (sparse vs dense) at both gamma = 0.80 (i16) and
        // gamma = 1.25 (i32), using two-sample KS and 16-bin Pearson chi-square homogeneity tests.
        let mut rng = zk::Shake256Rng::from_seed(b"jl-witness-inv", &zk::test_seed(b"v1"));
        let commit_params = BimodalJlCommitParams::with_crt_blinding(
            2,
            11,
            6,
            8,
            [0x5Eu8; 32],
            [0x6Fu8; 32],
        );
        let committer = BimodalJlCommitter::new(commit_params);

        let n_accepts = 800usize;
        // Two-sample KS critical value at alpha = 0.001: c(0.001) = 1.9495.
        let ks_crit = 1.9495 * (2.0 / (n_accepts as f64)).sqrt();
        let num_bins = 16usize;

        // --- Case 1: i16, gamma = 0.80, two distinct witnesses of equal norm beta = 256 ---
        let beta16 = 256u64;
        let params16 = BimodalJlParams::level1(beta16);
        let mut ya16 = vec![[0i16; D]; 4];
        ya16[0][0] = 256; // sparse single-hot witness
        let mut yb16 = vec![[0i16; D]; 4];
        for col in 0..4 {
            for k in 0..D {
                yb16[col][k] = if (col * D + k).is_multiple_of(3) { -16 } else { 16 }; // dense witness
            }
        }
        assert_eq!(witness_l2_sq(&ya16), crate::field::mul_wide(beta16, beta16));
        assert_eq!(witness_l2_sq(&yb16), crate::field::mul_wide(beta16, beta16));

        let mut run_i16 = |y: &[[i16; D]], tag: &[u8]| {
            let mut p0 = Vec::with_capacity(n_accepts);
            let mut p256 = Vec::with_capacity(n_accepts);
            let mut norms = Vec::with_capacity(n_accepts);
            let mut bins0 = vec![0usize; num_bins];
            let mut bins256 = vec![0usize; num_bins];
            let mut try_bins = [0usize; 4]; // tries == 1, 2, 3, >=4
            let sigma_f = params16.sigma as f64;

            for i in 0..n_accepts {
                let mut tr = Transcript::new(tag);
                tr.absorb_u64(b"idx", i as u64);
                let out = prove_bimodal_jl_512_i16_with_threads(
                    y,
                    &params16,
                    &mut tr,
                    &mut rng,
                    1,
                    |ym, b, tr, r| committer.commit_and_absorb(ym, b, tr, r),
                )
                .expect("honest Rej_0 JL must accept");
                p0.push(out.p_jl[0] as f64);
                p256.push(out.p_jl[JL_ROWS] as f64);
                norms.push(l2_sq(&out.p_jl) as f64);
                let b0 = ((normal_cdf((out.p_jl[0] as f64) / sigma_f) * (num_bins as f64)) as usize)
                    .min(num_bins - 1);
                let b1 = ((normal_cdf((out.p_jl[JL_ROWS] as f64) / sigma_f) * (num_bins as f64))
                    as usize)
                    .min(num_bins - 1);
                bins0[b0] += 1;
                bins256[b1] += 1;
                try_bins[(out.tries - 1).min(3)] += 1;
            }
            (p0, p256, norms, bins0, bins256, try_bins)
        };

        let yz16 = vec![[0i16; D]; 4];
        let (a0, a256, anorms, ab0, ab256, atries) = run_i16(&ya16, b"inv-i16");
        let (b0, b256, bnorms, bb0, bb256, btries) = run_i16(&yb16, b"inv-i16");
        let (z0, _, znorms, zb0, _, ztries) = run_i16(&yz16, b"inv-i16");

        let d0 = ks_two_sample_f64(&a0, &b0);
        let d256 = ks_two_sample_f64(&a256, &b256);
        let dnorm = ks_two_sample_f64(&anorms, &bnorms);
        let d0_z = ks_two_sample_f64(&a0, &z0);
        let dnorm_z = ks_two_sample_f64(&anorms, &znorms);
        let (chi0, df0) = chi2_two_sample(&ab0, &bb0);
        let (chi256, df256) = chi2_two_sample(&ab256, &bb256);
        let (chi_tr, df_tr) = chi2_two_sample(&atries, &btries);
        let (chi0_z, df0_z) = chi2_two_sample(&ab0, &zb0);
        let (chi_tr_z, df_tr_z) = chi2_two_sample(&atries, &ztries);
        eprintln!(
            "JL inv i16 (gamma=0.80, eq-norm): KS(p0)={d0:.4} KS(p256)={d256:.4} KS(norm2)={dnorm:.4} (crit={ks_crit:.4}) chi2(p0)={chi0:.2}/df={df0} chi2(p256)={chi256:.2}/df={df256} chi2(tries)={chi_tr:.2}/df={df_tr}"
        );
        eprintln!(
            "JL inv i16 (gamma=0.80, max-vs-0): KS(p0)={d0_z:.4} KS(norm2)={dnorm_z:.4} chi2(p0)={chi0_z:.2}/df={df0_z} chi2(tries)={chi_tr_z:.2}/df={df_tr_z}"
        );
        assert!(d0 < ks_crit, "i16 p_jl[0] KS D={d0:.4} >= crit={ks_crit:.4}");
        assert!(d256 < ks_crit, "i16 p_jl[256] KS D={d256:.4} >= crit={ks_crit:.4}");
        assert!(dnorm < ks_crit, "i16 ||p_jl||^2 KS D={dnorm:.4} >= crit={ks_crit:.4}");
        assert!(d0_z < ks_crit, "i16 max-vs-0 p_jl[0] KS D={d0_z:.4} >= crit={ks_crit:.4}");
        assert!(dnorm_z < ks_crit, "i16 max-vs-0 ||p_jl||^2 KS D={dnorm_z:.4} >= crit={ks_crit:.4}");

        assert!(chi0 < chi2_crit_001(df0), "i16 p_jl[0] chi2={chi0:.3} (df={df0})");
        assert!(chi256 < chi2_crit_001(df256), "i16 p_jl[256] chi2={chi256:.3} (df={df256})");
        assert!(chi_tr < chi2_crit_001(df_tr), "i16 tries chi2={chi_tr:.3} (df={df_tr})");
        assert!(chi0_z < chi2_crit_001(df0_z), "i16 max-vs-0 p_jl[0] chi2={chi0_z:.3}");
        assert!(chi_tr_z < chi2_crit_001(df_tr_z), "i16 max-vs-0 tries chi2={chi_tr_z:.3}");

        // --- Case 2: i32, gamma = 1.25, two distinct witnesses of equal norm beta = 65,536 ---
        let beta32 = 65_536u64;
        let params32 = BimodalJlParams::level2_to_7(beta32);
        let mut ya32 = vec![[0i32; D]; 4];
        ya32[2][17] = -65_536; // sparse single-hot i32 witness
        let mut yb32 = vec![[0i32; D]; 4];
        for col in 0..4 {
            for k in 0..D {
                yb32[col][k] = if (col ^ k) & 1 == 0 { 4096 } else { -4096 };
            }
        }
        assert_eq!(witness_l2_sq_i32(&ya32), crate::field::mul_wide(beta32, beta32));
        assert_eq!(witness_l2_sq_i32(&yb32), crate::field::mul_wide(beta32, beta32));

        let mut run_i32 = |y: &[[i32; D]], tag: &[u8]| {
            let mut p0 = Vec::with_capacity(n_accepts);
            let mut norms = Vec::with_capacity(n_accepts);
            let mut bins0 = vec![0usize; num_bins];
            let sigma_f = params32.sigma as f64;
            for i in 0..n_accepts {
                let mut tr = Transcript::new(tag);
                tr.absorb_u64(b"idx", i as u64);
                let out = prove_bimodal_jl_512_i32_with_threads(
                    y,
                    &params32,
                    &mut tr,
                    &mut rng,
                    1,
                    |ym, b, tr, r| committer.commit_and_absorb(ym, b, tr, r),
                )
                .expect("honest i32 Rej_0 JL must accept");
                p0.push(out.p_jl[0] as f64);
                norms.push(l2_sq(&out.p_jl) as f64);
                let b0 = ((normal_cdf((out.p_jl[0] as f64) / sigma_f) * (num_bins as f64)) as usize)
                    .min(num_bins - 1);
                bins0[b0] += 1;
            }
            (p0, norms, bins0)
        };

        let (a32_0, a32_n, ab32_0) = run_i32(&ya32, b"inv-i32");
        let (b32_0, b32_n, bb32_0) = run_i32(&yb32, b"inv-i32");
        let d32_0 = ks_two_sample_f64(&a32_0, &b32_0);
        let d32_n = ks_two_sample_f64(&a32_n, &b32_n);
        let (chi32, df32) = chi2_two_sample(&ab32_0, &bb32_0);
        eprintln!(
            "JL inv i32 (gamma=1.25, eq-norm): KS(p0)={d32_0:.4} KS(norm2)={d32_n:.4} (crit={ks_crit:.4}) chi2(p0)={chi32:.2}/df={df32}"
        );
        assert!(d32_0 < ks_crit, "i32 p_jl[0] KS D={d32_0:.4} >= crit={ks_crit:.4}");
        assert!(d32_n < ks_crit, "i32 ||p_jl||^2 KS D={d32_n:.4} >= crit={ks_crit:.4}");
        assert!(chi32 < chi2_crit_001(df32), "i32 p_jl[0] chi2={chi32:.3} (df={df32})");
    }

    #[test]
    fn avx512_and_fallback_dispatch_match() {
        let has_avx512 = crate::simd::with_no_avx512_env(None, crate::simd::avx512_allowed);
        let has_vnni = crate::simd::with_no_avx512_env(None, crate::simd::vnni_allowed);
        if !has_avx512 && !has_vnni {
            return;
        }
        let mut st = 0x51D0_A512_0002u64;
        let seeds = [[0x11u8; 32], [0x22u8; 32]];
        let nonces = [0u8, 1u8];
        let keys = [derive_jl_key(&seeds[0], nonces[0]), derive_jl_key(&seeds[1], nonces[1])];

        if has_vnni {
            let y = random_witness(19, &mut st, 16_000);
            let p1_v = crate::simd::with_no_avx512_env(None, || project_column_range(&keys[0], 5, &y));
            let p1_fb =
                crate::simd::with_no_avx512_env(Some("1"), || project_column_range(&keys[0], 5, &y));
            assert_eq!(p1_v, p1_fb);

            let p2_v =
                crate::simd::with_no_avx512_env(None, || project_two_maps_column_range(&keys, 5, &y));
            let p2_fb = crate::simd::with_no_avx512_env(Some("1"), || {
                project_two_maps_column_range(&keys, 5, &y)
            });
            assert_eq!(p2_v, p2_fb);
        }

        if has_avx512 {
            let omegas: [[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS] = std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    std::array::from_fn(|_| F::from_u64(splitmix64(&mut st)))
                })
            });
            let n = 40usize;
            let lifts_v = crate::simd::with_no_avx512_env(None, || {
                aggregate_two_maps_three_lifts_with_threads(&seeds, nonces, &omegas, n, 1)
            });
            let lifts_fb = crate::simd::with_no_avx512_env(Some("1"), || {
                aggregate_two_maps_three_lifts_with_threads(&seeds, nonces, &omegas, n, 1)
            });
            for k in 0..JL_LIFTS {
                assert!(lifts_v[k] == lifts_fb[k], "aggregate_two_maps_three_lifts mismatch k={k}");
            }

            let exp_v = crate::simd::with_no_avx512_env(None, || {
                ThreeLiftExpander::new(&seeds, nonces, &omegas)
            });
            let exp_fb = crate::simd::with_no_avx512_env(Some("1"), || {
                ThreeLiftExpander::new(&seeds, nonces, &omegas)
            });
            #[cfg(target_arch = "x86_64")]
            {
                assert!(exp_v.pair_tabs.is_some());
                assert!(exp_fb.pair_tabs.is_none());
            }
            let mut scratch = ThreeLiftScratch::new_boxed();
            let (mut v0, mut v1, mut v2) = (vec![Rq::zero(); n], vec![Rq::zero(); n], vec![Rq::zero(); n]);
            let (mut f0, mut f1, mut f2) = (vec![Rq::zero(); n], vec![Rq::zero(); n], vec![Rq::zero(); n]);
            crate::simd::with_no_avx512_env(None, || {
                exp_v.fill_slice(0, &mut v0, &mut v1, &mut v2, &mut scratch);
            });
            crate::simd::with_no_avx512_env(Some("1"), || {
                exp_fb.fill_slice(0, &mut f0, &mut f1, &mut f2, &mut scratch);
            });
            assert!(v0 == f0);
            assert!(v1 == f1);
            assert!(v2 == f2);
            assert!(v0 == lifts_v[0]);
            assert!(v1 == lifts_v[1]);
            assert!(v2 == lifts_v[2]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar_random_and_worst_case() {
        if !crate::simd::avx2_allowed() {
            return;
        }
        let mut st = 0xA2A2_51E1_0001u64;
        let seeds = [[0x33u8; 32], [0x44u8; 32]];
        let nonces = [2u8, 5u8];
        let keys = [derive_jl_key(&seeds[0], nonces[0]), derive_jl_key(&seeds[1], nonces[1])];

        // 1. JL projection (single-map and fused two-map): empty, odd/even lengths, extremes.
        let mut worst_cases: Vec<Vec<[i16; D]>> = vec![
            Vec::new(),
            vec![[0i16; D]; 3],
            vec![[i16::MIN; D]; 7],
            vec![[i16::MAX; D]; 7],
            vec![
                std::array::from_fn(|k| if k % 2 == 0 { i16::MIN } else { i16::MAX });
                11
            ],
            vec![
                std::array::from_fn(|k| if k == 0 { i16::MIN } else if k == 63 { i16::MAX } else { 0 });
                5
            ],
            random_witness(1, &mut st, 32_767),
            random_witness(19, &mut st, 32_767),
            random_witness(64, &mut st, 16_000),
        ];
        // Also cover every coefficient position with a single-hot i16::MIN.
        let mut single_hot = Vec::with_capacity(D);
        for k in 0..D {
            let mut row = [0i16; D];
            row[k] = i16::MIN;
            single_hot.push(row);
        }
        worst_cases.push(single_hot);

        for (idx, y) in worst_cases.iter().enumerate() {
            let p1_ref = project_column_range_scalar(&keys[0], 7, y);
            let p2_ref = project_two_maps_column_range_scalar(&keys, 7, y);

            let p1_no512 =
                crate::simd::with_no_avx512_env(Some("1"), || project_column_range(&keys[0], 7, y));
            assert_eq!(p1_no512, p1_ref, "no-avx512 project_column_range mismatch case={idx}");
            let p2_no512 = crate::simd::with_no_avx512_env(Some("1"), || {
                project_two_maps_column_range(&keys, 7, y)
            });
            assert_eq!(p2_no512, p2_ref, "no-avx512 project_two_maps mismatch case={idx}");

            let mut b1 = [0i64; JL_ROWS];
            unsafe { project_maps_column_range_avx2_biased(&keys[..1], 7, y, &mut b1) };
            assert_eq!(b1, p1_ref, "biased one-map mismatch case={idx}");
            let mut b2 = [0i64; JL_ZK_ROWS];
            unsafe { project_maps_column_range_avx2_biased(&keys, 7, y, &mut b2) };
            assert_eq!(b2, p2_ref, "biased two-map mismatch case={idx}");
        }

        // Biased-entry kernel across more than one `i32` flush interval, with small columns
        // (high plane skipped), columns at the split limit (32_639) and beyond it (per-column
        // fallback), mixed in one range.
        let mut long: Vec<[i16; D]> = random_witness(JL_ACC32_FLUSH_COLS + 77, &mut st, 32_767);
        for (c, col) in long.iter_mut().enumerate() {
            match c % 9 {
                0 => *col = [i16::MAX; D],
                1 => *col = [32_639; D],
                2 => *col = std::array::from_fn(|k| if k % 3 == 0 { -128 } else { 127 }),
                3 => *col = [i16::MIN; D],
                4 => *col = std::array::from_fn(|k| (k as i16) - 32),
                _ => {}
            }
        }
        for (lo, len) in [(0usize, long.len()), (3, JL_ACC32_FLUSH_COLS), (11, 1)] {
            let ys = &long[lo..lo + len];
            let want = project_two_maps_column_range_scalar(&keys, 100 + lo, ys);
            let mut got = [0i64; JL_ZK_ROWS];
            unsafe { project_maps_column_range_avx2_biased(&keys, 100 + lo, ys, &mut got) };
            assert_eq!(got, want, "biased long range lo={lo} len={len}");
            // Whole-column fill and chunk-interleaved VAES generation.
            let mut fill = [0i64; JL_ZK_ROWS];
            unsafe { project_maps_column_range_avx2_biased_with(&keys, 100 + lo, ys, &mut fill, false) };
            assert_eq!(fill, want, "biased whole-column fill lo={lo} len={len}");
            if Aes256Key::vaes256_ctr_available() {
                let mut fused = [0i64; JL_ZK_ROWS];
                unsafe {
                    project_maps_column_range_avx2_biased_with(&keys, 100 + lo, ys, &mut fused, true)
                };
                assert_eq!(fused, want, "biased fused VAES lo={lo} len={len}");
            }
        }
        // The inlined 16-row VAES generator reproduces the CTR stream at every chunk offset.
        if Aes256Key::vaes256_ctr_available() {
            for col in [0usize, 1, 77, 65_535, 1 << 20] {
                let mut want = [0u8; BYTES_PER_COL];
                fill_col_bytes(&keys[1], col, &mut want);
                let mut got = [0u8; BYTES_PER_COL];
                for k in 0..(JL_ROWS / JL_FUSED_CHUNK_ROWS) {
                    unsafe {
                        ctr_16_rows_vaes256_inline(
                            keys[1].round_keys(),
                            (k * JL_FUSED_CHUNK_ROWS) as u32,
                            col as u32,
                            got.as_mut_ptr().add(k * JL_FUSED_CHUNK_ROWS * BYTES_PER_RING),
                        )
                    };
                }
                assert!(got == want, "inlined VAES stream col={col}");
            }
        }

        // 2. Three-lift expansion: random, all-zero, all-one, all-(P-1), mixed extremes, varied n.
        let omega_sets: Vec<[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS]> = vec![
            [[[F::ZERO; JL_ROWS]; JL_MAPS]; JL_LIFTS],
            [[[F::ONE; JL_ROWS]; JL_MAPS]; JL_LIFTS],
            [[[F(P - 1); JL_ROWS]; JL_MAPS]; JL_LIFTS],
            std::array::from_fn(|k| {
                std::array::from_fn(|iota| {
                    std::array::from_fn(|j| {
                        if (k + iota + j) % 2 == 0 { F(P - 1) } else { F::ONE }
                    })
                })
            }),
            std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    std::array::from_fn(|_| F::from_u64(splitmix64(&mut st)))
                })
            }),
        ];

        for (oidx, omegas) in omega_sets.iter().enumerate() {
            let quad_tabs = build_three_lift_quad_tables(omegas);
            let exp_avx2 = crate::simd::with_no_avx512_env(Some("1"), || {
                ThreeLiftExpander::new(&seeds, nonces, omegas)
            });
            assert!(exp_avx2.pair_tabs.is_none());
            assert!(exp_avx2.pair_tabs_avx2_shuf.is_some());
            let shuf_tabs = build_three_lift_shuf_tables_avx2(omegas);
            let mut scratch = ThreeLiftScratch::new_boxed();

            for &n in &[1usize, 2, 3, 4, 5, 7, 8, 9, 17, 40] {
                let (mut r0, mut r1, mut r2) =
                    (vec![Rq::zero(); n], vec![Rq::zero(); n], vec![Rq::zero(); n]);
                aggregate_three_lifts_range(&keys, &quad_tabs, 3, &mut r0, &mut r1, &mut r2);

                let (mut s0, mut s1, mut s2) =
                    (vec![Rq::zero(); n], vec![Rq::zero(); n], vec![Rq::zero(); n]);
                // SAFETY: AVX2 is required by this test.
                unsafe {
                    aggregate_three_lifts_range_avx2_shuf_with_scratch(
                        &keys,
                        &shuf_tabs,
                        3,
                        &mut s0,
                        &mut s1,
                        &mut s2,
                        &mut scratch.bufs0,
                        &mut scratch.acc_shuf,
                    );
                }
                assert!(s0 == r0, "avx2 shuf dst0 mismatch oidx={oidx} n={n}");
                assert!(s1 == r1, "avx2 shuf dst1 mismatch oidx={oidx} n={n}");
                assert!(s2 == r2, "avx2 shuf dst2 mismatch oidx={oidx} n={n}");

                let (mut e0, mut e1, mut e2) =
                    (vec![Rq::zero(); n], vec![Rq::zero(); n], vec![Rq::zero(); n]);
                crate::simd::with_no_avx512_env(Some("1"), || {
                    exp_avx2.fill_slice(3, &mut e0, &mut e1, &mut e2, &mut scratch);
                });
                assert!(e0 == r0, "expander avx2 dst0 mismatch oidx={oidx} n={n}");
                assert!(e1 == r1, "expander avx2 dst1 mismatch oidx={oidx} n={n}");
                assert!(e2 == r2, "expander avx2 dst2 mismatch oidx={oidx} n={n}");
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_jl_local() {
        use std::hint::black_box;
        use crate::clock::Instant;

        let mut st = 0xBEEF_1234_ABCD_5678u64;
        let seeds = [[0x11u8; 32], [0x22u8; 32]];
        let nonces = [0u8, 1u8];
        let keys = [derive_jl_key(&seeds[0], nonces[0]), derive_jl_key(&seeds[1], nonces[1])];
        let y_proj = random_witness(1024, &mut st, 16_000);
        let y_two = random_witness(512, &mut st, 16_000);
        let omegas: [[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS] = std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| F::from_u64(splitmix64(&mut st))))
        });
        let n_lift = 512usize;

        let t0 = Instant::now();
        let p1_s = project_column_range_scalar(&keys[0], 0, &y_proj);
        let dt_p1_s = t0.elapsed().as_secs_f64();
        black_box(p1_s);

        let t0 = Instant::now();
        let p2_s = project_two_maps_column_range_scalar(&keys, 0, &y_two);
        let dt_p2_s = t0.elapsed().as_secs_f64();
        black_box(p2_s);

        let quad_tabs = build_three_lift_quad_tables(&omegas);
        let (mut l0, mut l1, mut l2) = (
            vec![Rq::zero(); n_lift],
            vec![Rq::zero(); n_lift],
            vec![Rq::zero(); n_lift],
        );
        let t0 = Instant::now();
        aggregate_three_lifts_range(&keys, &quad_tabs, 0, &mut l0, &mut l1, &mut l2);
        let dt_l_s = t0.elapsed().as_secs_f64();
        black_box(l0[0].0[0]);

        eprintln!(
            "jl project_1map (1024 cols) scalar: {:.2} ms ({:.2} us/col)",
            dt_p1_s * 1e3,
            dt_p1_s * 1e6 / y_proj.len() as f64
        );
        eprintln!(
            "jl project_2map (512 cols)  scalar: {:.2} ms ({:.2} us/col)",
            dt_p2_s * 1e3,
            dt_p2_s * 1e6 / y_two.len() as f64
        );
        eprintln!(
            "jl three_lifts  (512 cols)  scalar: {:.2} ms ({:.2} us/col)",
            dt_l_s * 1e3,
            dt_l_s * 1e6 / n_lift as f64
        );

        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            let mut p1_a = [0i64; JL_ROWS];
            let t0 = Instant::now();
            unsafe { project_maps_column_range_avx2_biased(&keys[..1], 0, &y_proj, &mut p1_a) };
            let dt_p1_a = t0.elapsed().as_secs_f64();
            assert_eq!(p1_a, p1_s);

            let mut p2_a = [0i64; JL_ZK_ROWS];
            let t0 = Instant::now();
            unsafe { project_maps_column_range_avx2_biased(&keys, 0, &y_two, &mut p2_a) };
            let dt_p2_a = t0.elapsed().as_secs_f64();
            assert_eq!(p2_a, p2_s);

            let shuf_tabs_a = build_three_lift_shuf_tables_avx2(&omegas);
            let (mut a0, mut a1, mut a2) = (
                vec![Rq::zero(); n_lift],
                vec![Rq::zero(); n_lift],
                vec![Rq::zero(); n_lift],
            );
            let t0 = Instant::now();
            unsafe {
                aggregate_three_lifts_range_avx2_shuf(
                    &keys,
                    &shuf_tabs_a,
                    0,
                    &mut a0,
                    &mut a1,
                    &mut a2,
                );
            }
            let dt_l_a = t0.elapsed().as_secs_f64();
            assert!(a0 == l0 && a1 == l1 && a2 == l2);

            eprintln!(
                "jl project_1map (1024 cols) avx2  : {:.2} ms ({:.2} us/col, {:.2}x vs scalar)",
                dt_p1_a * 1e3,
                dt_p1_a * 1e6 / y_proj.len() as f64,
                dt_p1_s / dt_p1_a,
            );
            eprintln!(
                "jl project_2map (512 cols)  avx2  : {:.2} ms ({:.2} us/col, {:.2}x vs scalar)",
                dt_p2_a * 1e3,
                dt_p2_a * 1e6 / y_two.len() as f64,
                dt_p2_s / dt_p2_a,
            );
            eprintln!(
                "jl three_lifts  (512 cols)  avx2  : {:.2} ms ({:.2} us/col, {:.2}x vs scalar)",
                dt_l_a * 1e3,
                dt_l_a * 1e6 / n_lift as f64,
                dt_l_s / dt_l_a,
            );
        }

        #[cfg(target_arch = "x86_64")]
        if crate::simd::vnni_allowed() && crate::simd::avx512_allowed() {
            let t0 = Instant::now();
            let p1_v = unsafe { project_column_range_avx512(&keys[0], 0, &y_proj) };
            let dt_p1_v = t0.elapsed().as_secs_f64();
            assert_eq!(p1_v, p1_s);

            let pair_tabs_v = build_three_lift_pair_tables_avx512(&omegas);
            let (mut v0, mut v1, mut v2) = (
                vec![Rq::zero(); n_lift],
                vec![Rq::zero(); n_lift],
                vec![Rq::zero(); n_lift],
            );
            let t0 = Instant::now();
            unsafe {
                aggregate_three_lifts_range_avx512(
                    &keys,
                    &pair_tabs_v,
                    0,
                    &mut v0,
                    &mut v1,
                    &mut v2,
                );
            }
            let dt_l_v = t0.elapsed().as_secs_f64();
            assert!(v0 == l0 && v1 == l1 && v2 == l2);

            eprintln!(
                "jl project_1map (1024 cols) avx512: {:.2} ms ({:.2} us/col, {:.2}x vs scalar)",
                dt_p1_v * 1e3,
                dt_p1_v * 1e6 / y_proj.len() as f64,
                dt_p1_s / dt_p1_v,
            );
            eprintln!(
                "jl three_lifts  (512 cols)  avx512: {:.2} ms ({:.2} us/col, {:.2}x vs scalar)",
                dt_l_v * 1e3,
                dt_l_v * 1e6 / n_lift as f64,
                dt_l_s / dt_l_v,
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn three_lifts_avx2_shuf_matches_vpermd_and_scalar_exact() {
        if !crate::simd::avx2_allowed() {
            return;
        }
        let seeds = [[0x19u8; 32], [0xA7u8; 32]];
        let nonces = [0u8, 1u8];
        let keys = [
            derive_jl_key(&seeds[0], nonces[0]),
            derive_jl_key(&seeds[1], nonces[1]),
        ];

        // Test both random weights and extreme weights (0, 1, P - 1) across non-multiple tile lengths.
        let mut st = 0x5EED_1106_A8C2_0001u64;
        let omega_sets: [[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS]; 2] = [
            std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    std::array::from_fn(|_| F::from_u64(splitmix64(&mut st)))
                })
            }),
            std::array::from_fn(|k| {
                std::array::from_fn(|iota| {
                    std::array::from_fn(|j| match (k + iota + j) % 4 {
                        0 => F(P - 1),
                        1 => F::ZERO,
                        2 => F::ONE,
                        _ => F(P - 2),
                    })
                })
            }),
        ];

        for omegas in &omega_sets {
            let quad_tabs = build_three_lift_quad_tables(omegas);
            let shuf_tabs = build_three_lift_shuf_tables_avx2(omegas);
            let mut scratch = ThreeLiftScratch::new_boxed();

            for &(col_lo, n) in &[(0usize, 1usize), (3, 4), (7, 5), (11, 17), (0, 33)] {
                let (mut s0, mut s1, mut s2) =
                    (vec![Rq::zero(); n], vec![Rq::zero(); n], vec![Rq::zero(); n]);
                aggregate_three_lifts_range(&keys, &quad_tabs, col_lo, &mut s0, &mut s1, &mut s2);

                let (mut h0, mut h1, mut h2) =
                    (vec![Rq::zero(); n], vec![Rq::zero(); n], vec![Rq::zero(); n]);
                // SAFETY: `avx2_allowed()` verified AVX2 support.
                unsafe {
                    aggregate_three_lifts_range_avx2_shuf_with_scratch(
                        &keys,
                        &shuf_tabs,
                        col_lo,
                        &mut h0,
                        &mut h1,
                        &mut h2,
                        &mut scratch.bufs0,
                        &mut scratch.acc_shuf,
                    );
                }

                assert!(h0 == s0 && h1 == s1 && h2 == s2, "shuf vs scalar mismatch col_lo={col_lo} n={n}");
            }
        }
    }

    #[test]
    fn reduce_packed_lift_sum_matches_reduce_u128() {
        const LOW56: u64 = (1u64 << 56) - 1;
        let mut st = 0xDEAD_BEEF_1234_5678u64;
        let mut cases = vec![
            (0u64, 0u64),
            (128 * LOW56, 128 * 255),
            (P & LOW56, P >> 56),
            ((P - 1) & LOW56, (P - 1) >> 56),
            (u64::MAX >> 1, 32640),
        ];
        for _ in 0..512 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut acc_lo = 0u64;
            let mut top = 0u64;
            for _ in 0..128 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                let v = st % P;
                acc_lo += v & LOW56;
                top += v >> 56;
            }
            cases.push((acc_lo, top));
        }
        for (acc_lo, top) in cases {
            let got = reduce_packed_lift_sum(acc_lo, top);
            let want = reduce_u128(acc_lo as u128 + ((top as u128) << 56));
            assert!(got == want, "acc_lo={acc_lo:#x} top={top:#x}");
        }
    }
}
