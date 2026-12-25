//! Hop 1 (RAW Bayer development) public statement, codec, and exact guest core.

use alloc::vec;
use alloc::vec::Vec;
use zkd_dng_core::{
    BayerFrame, CfaPhase, CropRect, DEFAULT_KERNEL_SHIFT, DevDescriptor, OUTPUT_BITS,
    RedactionBox, SiteKind, TONE_POINT_MAX, ToneParams, TonePoint, develop,
};

use crate::{Hasher, StmtError, bind_output_digest, hash_bytes};

const MAGIC: &[u8; 4] = b"ZDNG";
const VERSION: u8 = 1;

/// Public statement for Hop 1: committed 14-bit Bayer frame developed under `desc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DngStatement {
    /// SHA-256 commitment to the packed little-endian `u16` Bayer sample buffer.
    pub input_digest: [u8; 32],
    /// Input Bayer frame width (even, >= 2).
    pub width: usize,
    /// Input Bayer frame height (even, >= 2).
    pub height: usize,
    /// Public RAW development descriptor (kernels, crop, redactions, tone table).
    pub desc: DevDescriptor,
}

impl DngStatement {
    /// Deterministic little-endian binary encoding of the public statement.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(MAGIC);
        out.push(VERSION);
        out.extend_from_slice(&self.input_digest);
        out.extend_from_slice(&(self.width as u32).to_le_bytes());
        out.extend_from_slice(&(self.height as u32).to_le_bytes());
        out.push(self.desc.cfa as u8);
        out.push(self.desc.bits);
        for b in self.desc.black {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out.extend_from_slice(&self.desc.white.to_le_bytes());
        for g in self.desc.wb_gains {
            out.extend_from_slice(&g.to_le_bytes());
        }
        out.push(self.desc.wb_shift);
        for row in self.desc.color_matrix {
            for v in row {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.push(self.desc.matrix_shift);
        out.push(self.desc.kernel_shift);
        out.push(self.desc.output_bits);
        match self.desc.crop {
            None => out.push(0),
            Some(c) => {
                out.push(1);
                out.extend_from_slice(&(c.x as u32).to_le_bytes());
                out.extend_from_slice(&(c.y as u32).to_le_bytes());
                out.extend_from_slice(&(c.width as u32).to_le_bytes());
                out.extend_from_slice(&(c.height as u32).to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.desc.redactions.len() as u16).to_le_bytes());
        for r in &self.desc.redactions {
            out.extend_from_slice(&(r.x as u32).to_le_bytes());
            out.extend_from_slice(&(r.y as u32).to_le_bytes());
            out.extend_from_slice(&(r.width as u32).to_le_bytes());
            out.extend_from_slice(&(r.height as u32).to_le_bytes());
            out.extend_from_slice(&r.fill);
        }
        out.extend_from_slice(&self.desc.tone.exposure_ev_hundredths.to_le_bytes());
        out.extend_from_slice(&(self.desc.tone.curve.len() as u16).to_le_bytes());
        for pt in &self.desc.tone.curve {
            out.extend_from_slice(&pt.x.to_le_bytes());
            out.extend_from_slice(&pt.y.to_le_bytes());
        }
        out
    }

    /// Decode a binary-encoded [`DngStatement`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, StmtError> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.take(4)?;
        if magic != MAGIC {
            return Err(StmtError::MalformedStatement("bad DNG statement magic"));
        }
        if cur.u8()? != VERSION {
            return Err(StmtError::MalformedStatement("unsupported DNG statement version"));
        }
        let mut input_digest = [0u8; 32];
        input_digest.copy_from_slice(cur.take(32)?);
        let width = cur.u32()? as usize;
        let height = cur.u32()? as usize;
        let cfa = CfaPhase::from_u8(cur.u8()?)
            .ok_or(StmtError::MalformedStatement("invalid CFA phase"))?;
        let bits = cur.u8()?;
        let mut black = [0u16; 4];
        for slot in &mut black {
            *slot = cur.u16()?;
        }
        let white = cur.u16()?;
        let mut wb_gains = [0u32; 4];
        for slot in &mut wb_gains {
            *slot = cur.u32()?;
        }
        let wb_shift = cur.u8()?;
        let mut color_matrix = [[0i32; 3]; 3];
        for row in &mut color_matrix {
            for slot in row {
                *slot = cur.i32()?;
            }
        }
        let matrix_shift = cur.u8()?;
        let kernel_shift = cur.u8()?;
        let output_bits = cur.u8()?;
        let has_crop = cur.u8()?;
        let crop = match has_crop {
            0 => None,
            1 => Some(CropRect {
                x: cur.u32()? as usize,
                y: cur.u32()? as usize,
                width: cur.u32()? as usize,
                height: cur.u32()? as usize,
            }),
            _ => return Err(StmtError::MalformedStatement("invalid crop flag")),
        };
        let n_red = cur.u16()? as usize;
        let mut redactions = Vec::with_capacity(n_red);
        for _ in 0..n_red {
            let x = cur.u32()? as usize;
            let y = cur.u32()? as usize;
            let w = cur.u32()? as usize;
            let h = cur.u32()? as usize;
            let fill_slice = cur.take(3)?;
            redactions.push(RedactionBox {
                x,
                y,
                width: w,
                height: h,
                fill: [fill_slice[0], fill_slice[1], fill_slice[2]],
            });
        }
        let exposure_ev_hundredths = cur.i32()?;
        let n_pts = cur.u16()? as usize;
        let mut curve = Vec::with_capacity(n_pts);
        for _ in 0..n_pts {
            let x = cur.u16()?;
            let y = cur.u16()?;
            curve.push(TonePoint { x, y });
        }
        if !cur.is_empty() {
            return Err(StmtError::MalformedStatement("trailing bytes in DNG statement"));
        }
        Ok(Self {
            input_digest,
            width,
            height,
            desc: DevDescriptor {
                cfa,
                bits,
                black,
                white,
                wb_gains,
                wb_shift,
                color_matrix,
                matrix_shift,
                kernel_shift,
                crop,
                redactions,
                tone: ToneParams {
                    exposure_ev_hundredths,
                    curve,
                },
                output_bits,
            },
        })
    }
}

/// Pack 14-bit Bayer samples into canonical little-endian `u16` byte representation.
pub fn pack_bayer_samples(samples: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Unpack little-endian `u16` Bayer samples from raw witness bytes.
pub fn unpack_bayer_samples(bytes: &[u8], expected_samples: usize) -> Result<Vec<u16>, StmtError> {
    let expected_bytes = expected_samples
        .checked_mul(2)
        .ok_or(StmtError::MalformedStatement("sample count overflow"))?;
    if bytes.len() != expected_bytes {
        return Err(StmtError::InvalidWitnessLength {
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }
    let mut samples = Vec::with_capacity(expected_samples);
    let (chunks, _) = bytes.as_chunks::<2>();
    for chunk in chunks {
        samples.push(u16::from_le_bytes(*chunk));
    }
    Ok(samples)
}

/// Canonical daylight DNG descriptor matching `zkd-dng-core` defaults (`kernel_shift = 10`,
/// daylight WB, D65 camera-to-linear-sRGB matrix, +0.35 EV, 5-point monotone S-curve).
pub fn default_daylight_descriptor(
    cfa: CfaPhase,
    bits: u8,
    black: [u16; 4],
    white: u16,
    crop: Option<CropRect>,
    redactions: Vec<RedactionBox>,
) -> DevDescriptor {
    let mut wb_gains = [256u32; 4];
    for pos in 0..4 {
        wb_gains[pos] = match cfa.site_at_pos(pos) {
            SiteKind::R => 525,
            SiteKind::Gr | SiteKind::Gb => 256,
            SiteKind::B => 397,
        };
    }
    let color_matrix = [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]];
    DevDescriptor {
        cfa,
        bits,
        black,
        white,
        wb_gains,
        wb_shift: 8,
        color_matrix,
        matrix_shift: 10,
        kernel_shift: DEFAULT_KERNEL_SHIFT,
        crop,
        redactions,
        tone: ToneParams {
            exposure_ev_hundredths: 35,
            curve: vec![
                TonePoint { x: 0, y: 0 },
                TonePoint { x: 1_500, y: 1_250 },
                TonePoint { x: 5_000, y: 5_000 },
                TonePoint { x: 8_500, y: 8_850 },
                TonePoint {
                    x: TONE_POINT_MAX,
                    y: TONE_POINT_MAX,
                },
            ],
        },
        output_bits: OUTPUT_BITS,
    }
}

/// Execute Hop 1 (verify committed input digest, develop via `zkd_dng_core::develop`,
/// hash the output, and bind to `stmt_bytes`), returning both the developed RGB buffer
/// and the final 32-byte public output digest.
pub fn execute_dng_with_output<H: Hasher>(
    stmt_bytes: &[u8],
    bayer_le: &[u8],
) -> Result<(Vec<u8>, [u8; 32]), StmtError> {
    let st = DngStatement::from_bytes(stmt_bytes)?;
    let in_digest = hash_bytes::<H>(bayer_le);
    if in_digest != st.input_digest {
        return Err(StmtError::InputDigestMismatch);
    }
    let expected_samples = st
        .width
        .checked_mul(st.height)
        .ok_or(StmtError::MalformedStatement("dimension overflow"))?;
    let samples = unpack_bayer_samples(bayer_le, expected_samples)?;
    let frame = BayerFrame {
        samples: &samples,
        width: st.width,
        height: st.height,
        cfa: st.desc.cfa,
        bits: st.desc.bits,
    };
    let rgb = develop(&frame, &st.desc)?;
    let out_digest = hash_bytes::<H>(&rgb);
    let bound = bind_output_digest::<H>(stmt_bytes, &out_digest);
    Ok((rgb, bound))
}

/// Guest entry point for Hop 1: panics if the committed input or development statement fails,
/// otherwise returns `H(stmt_bytes || H(rgb_out))`.
pub fn run_dng_guest<H: Hasher>(stmt_bytes: &[u8], bayer_le: &[u8]) -> [u8; 32] {
    let (_rgb, bound) =
        execute_dng_with_output::<H>(stmt_bytes, bayer_le).expect("Hop 1 DNG statement failed");
    bound
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos == self.data.len()
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], StmtError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(StmtError::MalformedStatement("cursor overflow"))?;
        if end > self.data.len() {
            return Err(StmtError::MalformedStatement("unexpected EOF"));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, StmtError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, StmtError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, StmtError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, StmtError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}
