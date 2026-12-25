//! Hop 3 (exact integer JPEG forward transform and quantization) public statement, codec,
//! and streaming guest core.

use alloc::vec::Vec;
use zkd_jpeg_core::{Coeffs, MCU_BLOCKS, MCU_INPUT_LEN, McuOperator, QuantTables};

use crate::{Hasher, StmtError, bind_output_digest, hash_bytes};

const MAGIC: &[u8; 4] = b"ZDCT";
const VERSION: u8 = 1;

/// Public statement for Hop 3: committed 8-bit RGB image transformed and quantized with
/// `McuOperator::new(scale_shift)` and `qtables`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DctStatement {
    /// SHA-256 commitment to the interleaved 8-bit RGB input buffer (`width * height * 3` bytes).
    pub input_digest: [u8; 32],
    /// Input image width in pixels (positive multiple of 16).
    pub width: usize,
    /// Input image height in pixels (positive multiple of 16).
    pub height: usize,
    /// Binary scale shift `k` (`K = 2^k`, default `16`).
    pub scale_shift: u32,
    /// Luminance and chrominance quantization tables in natural `(u, v)` order.
    pub qtables: QuantTables,
}

impl DctStatement {
    /// Deterministic little-endian binary encoding of the public statement.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + 1 + 32 + 4 + 4 + 4 + 128 * 2);
        out.extend_from_slice(MAGIC);
        out.push(VERSION);
        out.extend_from_slice(&self.input_digest);
        out.extend_from_slice(&(self.width as u32).to_le_bytes());
        out.extend_from_slice(&(self.height as u32).to_le_bytes());
        out.extend_from_slice(&self.scale_shift.to_le_bytes());
        for &v in &self.qtables.luma {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.qtables.chroma {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Decode a binary-encoded [`DctStatement`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, StmtError> {
        const EXPECTED_LEN: usize = 4 + 1 + 32 + 4 + 4 + 4 + 64 * 2 + 64 * 2;
        if bytes.len() != EXPECTED_LEN {
            return Err(StmtError::MalformedStatement("bad DCT statement length"));
        }
        if &bytes[0..4] != MAGIC {
            return Err(StmtError::MalformedStatement("bad DCT statement magic"));
        }
        if bytes[4] != VERSION {
            return Err(StmtError::MalformedStatement("unsupported DCT statement version"));
        }
        let mut input_digest = [0u8; 32];
        input_digest.copy_from_slice(&bytes[5..37]);
        let width = u32::from_le_bytes(bytes[37..41].try_into().unwrap()) as usize;
        let height = u32::from_le_bytes(bytes[41..45].try_into().unwrap()) as usize;
        let scale_shift = u32::from_le_bytes(bytes[45..49].try_into().unwrap());
        let mut luma = [0u16; 64];
        let mut chroma = [0u16; 64];
        let mut off = 49;
        for slot in &mut luma {
            *slot = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            off += 2;
        }
        for slot in &mut chroma {
            *slot = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            off += 2;
        }
        let qtables = QuantTables::new(luma, chroma)?;
        Ok(Self {
            input_digest,
            width,
            height,
            scale_shift,
            qtables,
        })
    }
}

/// Canonical digest of quantized DCT coefficient blocks (`i16` little-endian in MCU scan order
/// and natural `(u, v)` frequency order).
pub fn hash_coeffs<H: Hasher>(blocks: &[[i16; 64]]) -> [u8; 32] {
    let mut h = H::new();
    let mut buf = [0u8; 128];
    for blk in blocks {
        for (i, &c) in blk.iter().enumerate() {
            let le = c.to_le_bytes();
            buf[i * 2] = le[0];
            buf[i * 2 + 1] = le[1];
        }
        h.update(&buf);
    }
    h.finalize()
}

/// Execute Hop 3 in streaming MCU order (constant working heap regardless of image size):
/// verifies `H(rgb) == input_digest`, runs `McuOperator::encode_mcu` per `16x16` MCU,
/// verifies every remainder `rem < K * Q_f`, hashes quantized coefficients to `out_digest`,
/// and returns `(out_digest, H(stmt_bytes || out_digest))`.
///
/// The coefficient digest is bit-identical to hashing `zkd_jpeg_core::encode_coeffs(...).blocks`.
pub fn execute_dct_streaming<H: Hasher>(
    stmt_bytes: &[u8],
    rgb: &[u8],
) -> Result<([u8; 32], [u8; 32]), StmtError> {
    let st = DctStatement::from_bytes(stmt_bytes)?;
    let (mcu_cols, mcu_rows) = Coeffs::validate_dimensions(st.width, st.height)?;
    st.qtables.validate()?;
    let expected_bytes = st
        .width
        .checked_mul(st.height)
        .and_then(|p| p.checked_mul(3))
        .ok_or(StmtError::MalformedStatement("RGB buffer length overflow"))?;
    if rgb.len() != expected_bytes {
        return Err(StmtError::InvalidWitnessLength {
            expected: expected_bytes,
            actual: rgb.len(),
        });
    }

    let in_digest = hash_bytes::<H>(rgb);
    if in_digest != st.input_digest {
        return Err(StmtError::InputDigestMismatch);
    }

    let op = McuOperator::new(st.scale_shift)?;
    let k_scale = op.scale();
    let mut coeff_hasher = H::new();
    let mut mcu_buf = [0u8; MCU_INPUT_LEN];
    let mut blk_bytes = [0u8; 128];

    for mr in 0..mcu_rows {
        let y0 = mr * 16;
        for mc in 0..mcu_cols {
            let x0 = mc * 16;
            for r in 0..16 {
                let src_start = ((y0 + r) * st.width + x0) * 3;
                let dst_start = r * 48;
                mcu_buf[dst_start..dst_start + 48].copy_from_slice(&rgb[src_start..src_start + 48]);
            }
            let (q_blks, r_blks) = op.encode_mcu(&mcu_buf, &st.qtables)?;
            for blk in 0..MCU_BLOCKS {
                let qtab = st.qtables.for_block(blk);
                for f in 0..64 {
                    let bound = k_scale * u64::from(qtab[f]);
                    if r_blks[blk][f] >= bound {
                        return Err(StmtError::RemainderOutOfRange);
                    }
                    let le = q_blks[blk][f].to_le_bytes();
                    blk_bytes[f * 2] = le[0];
                    blk_bytes[f * 2 + 1] = le[1];
                }
                coeff_hasher.update(&blk_bytes);
            }
        }
    }

    let out_digest = coeff_hasher.finalize();
    let bound = bind_output_digest::<H>(stmt_bytes, &out_digest);
    Ok((out_digest, bound))
}

/// Guest entry point for Hop 3: panics if the committed input or DCT quantization fails,
/// otherwise returns `H(stmt_bytes || H(quantized_coeffs))`.
pub fn run_dct_guest<H: Hasher>(stmt_bytes: &[u8], rgb: &[u8]) -> [u8; 32] {
    let (_out_digest, bound) =
        execute_dct_streaming::<H>(stmt_bytes, rgb).expect("Hop 3 DCT statement failed");
    bound
}
