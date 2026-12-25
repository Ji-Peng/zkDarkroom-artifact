//! Versioned binary encodings for public descriptors.
//!
//! Integers use little-endian byte order. Dimensions are encoded as `u64` so that
//! their representation does not depend on the host pointer width.

use crate::codec::Decoder;
use crate::dct_proof::DctDesc;
use crate::hop2::Hop2Desc;
use zkd_jpeg_core::{McuRect, QuantTables};

const VERSION: u8 = 1;

/// Encode a DCT descriptor: version, width, height, scale shift, then both
/// quantization tables in natural order. Table entries are `u16`.
pub fn encode_dct_desc(desc: &DctDesc, out: &mut Vec<u8>) {
    out.push(VERSION);
    out.extend_from_slice(&(desc.width as u64).to_le_bytes());
    out.extend_from_slice(&(desc.height as u64).to_le_bytes());
    out.extend_from_slice(&desc.scale_shift.to_le_bytes());
    for value in desc.qtables.luma.iter().chain(&desc.qtables.chroma) {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

/// Decode a DCT descriptor from a larger stream, validating its fields.
pub fn decode_dct_desc(d: &mut Decoder<'_>) -> Option<DctDesc> {
    if d.read_u8_slice(1)?[0] != VERSION {
        return None;
    }
    let width = usize::try_from(u64::from_le_bytes(d.read_u8_slice(8)?.try_into().ok()?)).ok()?;
    let height = usize::try_from(u64::from_le_bytes(d.read_u8_slice(8)?.try_into().ok()?)).ok()?;
    let shift = u32::from_le_bytes(d.read_u8_slice(4)?.try_into().ok()?);
    let mut luma = [0u16; 64];
    let mut chroma = [0u16; 64];
    for value in luma.iter_mut().chain(&mut chroma) {
        *value = u16::from_le_bytes(d.read_u8_slice(2)?.try_into().ok()?);
    }
    let tables = QuantTables::new(luma, chroma).ok()?;
    DctDesc::new(width, height, shift, tables).ok()
}

/// Decode exactly one DCT descriptor, rejecting trailing bytes.
pub fn dct_desc_from_bytes(bytes: &[u8]) -> Option<DctDesc> {
    let mut d = Decoder::new(bytes);
    let desc = decode_dct_desc(&mut d)?;
    d.finish().then_some(desc)
}

fn write_usize(out: &mut Vec<u8>, value: usize) {
    out.extend_from_slice(&(value as u64).to_le_bytes());
}

fn read_usize(d: &mut Decoder<'_>) -> Option<usize> {
    usize::try_from(u64::from_le_bytes(d.read_u8_slice(8)?.try_into().ok()?)).ok()
}

fn write_rect(out: &mut Vec<u8>, rect: &McuRect) {
    for value in [rect.mcu_x, rect.mcu_y, rect.mcu_w, rect.mcu_h] {
        write_usize(out, value);
    }
}

fn read_rect(d: &mut Decoder<'_>) -> Option<McuRect> {
    Some(McuRect::new(
        read_usize(d)?,
        read_usize(d)?,
        read_usize(d)?,
        read_usize(d)?,
    ))
}

/// Encode a Hop 2 descriptor with its version, variant tag, dimensions, and
/// variant data. Rectangle lists and masks carry a `u32` element count.
pub fn encode_hop2_desc(desc: &Hop2Desc, out: &mut Vec<u8>) {
    out.push(VERSION);
    out.push(desc.edit_mode_tag());
    let (width, height) = desc.in_dims();
    write_usize(out, width);
    write_usize(out, height);
    match desc {
        Hop2Desc::Crop { rect, .. } => write_rect(out, rect),
        Hop2Desc::Redact { boxes, .. } | Hop2Desc::PixelateMcu { boxes, .. } => {
            let count = u32::try_from(boxes.len()).expect("too many rectangles");
            out.extend_from_slice(&count.to_le_bytes());
            for rect in boxes {
                write_rect(out, rect);
            }
        }
        Hop2Desc::PixelateBlocks { block_mask, .. } => {
            let count = u32::try_from(block_mask.len()).expect("mask too long");
            out.extend_from_slice(&count.to_le_bytes());
            out.extend(block_mask.iter().map(|&bit| u8::from(bit)));
        }
    }
}

/// Decode and validate a Hop 2 descriptor from a larger stream.
pub fn decode_hop2_desc(d: &mut Decoder<'_>) -> Option<Hop2Desc> {
    if d.read_u8_slice(1)?[0] != VERSION {
        return None;
    }
    let tag = d.read_u8_slice(1)?[0];
    let width = read_usize(d)?;
    let height = read_usize(d)?;
    let desc = match tag {
        1 => Hop2Desc::Crop {
            in_width: width,
            in_height: height,
            rect: read_rect(d)?,
        },
        2 | 3 => {
            let count = u32::from_le_bytes(d.read_u8_slice(4)?.try_into().ok()?) as usize;
            if count > d.remaining() / 32 {
                return None;
            }
            let mut boxes = Vec::with_capacity(count);
            for _ in 0..count {
                boxes.push(read_rect(d)?);
            }
            if tag == 2 {
                Hop2Desc::Redact {
                    width,
                    height,
                    boxes,
                }
            } else {
                Hop2Desc::PixelateMcu {
                    width,
                    height,
                    boxes,
                }
            }
        }
        4 => {
            let count = u32::from_le_bytes(d.read_u8_slice(4)?.try_into().ok()?) as usize;
            let block_mask = d
                .read_u8_slice(count)?
                .iter()
                .map(|&b| match b {
                    0 => Some(false),
                    1 => Some(true),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            Hop2Desc::PixelateBlocks {
                width,
                height,
                block_mask,
            }
        }
        _ => return None,
    };
    desc.validate().ok()?;
    Some(desc)
}

/// Decode exactly one Hop 2 descriptor.
pub fn hop2_desc_from_bytes(bytes: &[u8]) -> Option<Hop2Desc> {
    let mut d = Decoder::new(bytes);
    let desc = decode_hop2_desc(&mut d)?;
    d.finish().then_some(desc)
}

/// Division descriptors use version 2 and tags 5 (requantize), 6 (downscale) and 7 (orientation
/// with a linear tone map). Tag 7 follows the dimensions with the orientation tag (`u8`), the
/// luma and chroma gain numerators and the gain denominator (`u32`), and the luma offset (`i32`).
/// Selection descriptors retain their version 1 encoding for compatibility.
pub fn encode_hop_div_desc(desc: &crate::hop2_div::Hop2DivDesc, out: &mut Vec<u8>) {
    out.push(2);
    out.push(desc.edit_mode_tag());
    let (width, height) = desc.in_dims();
    write_usize(out, width);
    write_usize(out, height);
    if let crate::hop2_div::Hop2DivDesc::Downscale2x { scale_shift, .. } = desc {
        out.extend_from_slice(&scale_shift.to_le_bytes());
    }
    if let crate::hop2_div::Hop2DivDesc::OrientTone { orient, tone, .. } = desc {
        out.push(orient.tag());
        for value in [tone.gain_num_luma, tone.gain_num_chroma, tone.gain_den] {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.extend_from_slice(&tone.dc_offset_luma.to_le_bytes());
    }
    for table in [desc.q_in(), desc.q_out()] {
        for value in table.luma.iter().chain(&table.chroma) {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
}

/// Decode a version 2 division descriptor and validate its geometry and tables.
pub fn decode_hop_div_desc(d: &mut Decoder<'_>) -> Option<crate::hop2_div::Hop2DivDesc> {
    use crate::hop2_div::Hop2DivDesc as H;
    if read_byte(d)? != 2 { return None; }
    let tag = read_byte(d)?;
    let width = read_usize(d)?;
    let height = read_usize(d)?;
    zkd_jpeg_core::Coeffs::validate_dimensions(width, height).ok()?;
    let mut orient_tone = None;
    let shift = match tag {
        5 => None,
        6 => {
            if !width.is_multiple_of(32) || !height.is_multiple_of(32) { return None; }
            let shift = read_u32(d)?;
            if !(zkd_jpeg_core::MIN_SCALE_SHIFT..=zkd_jpeg_core::MAX_SCALE_SHIFT).contains(&shift) { return None; }
            Some(shift)
        }
        7 => {
            let orient = zkd_jpeg_core::Orientation::from_tag(read_byte(d)?)?;
            let tone = zkd_jpeg_core::LinearTone {
                gain_num_luma: read_u32(d)?,
                gain_num_chroma: read_u32(d)?,
                gain_den: read_u32(d)?,
                dc_offset_luma: read_i32(d)?,
            };
            tone.validate().ok()?;
            orient_tone = Some((orient, tone));
            None
        }
        _ => return None,
    };
    let mut tables = Vec::with_capacity(2);
    for _ in 0..2 {
        let mut luma = [0; 64];
        let mut chroma = [0; 64];
        for value in luma.iter_mut().chain(&mut chroma) { *value = read_u16(d)?; }
        tables.push(QuantTables::new(luma, chroma).ok()?);
    }
    let q_in = tables.remove(0);
    let q_out = tables.remove(0);
    let desc = match (shift, orient_tone) {
        (_, Some((orient, tone))) => H::OrientTone { in_width: width, in_height: height, orient, tone, q_in, q_out },
        (Some(scale_shift), None) => H::Downscale2x { in_width: width, in_height: height, scale_shift, q_in, q_out },
        (None, None) => H::Requantize { width, height, q_in, q_out },
    };
    desc.rem_planes().ok()?;
    Some(desc)
}

/// Encode a chain Hop 2 descriptor. Selection retains the version 1 wire format.
pub fn encode_chain_hop2_desc(desc: &crate::multihop::ChainHop2Desc, out: &mut Vec<u8>) {
    use crate::multihop::ChainHop2Desc as H;
    match desc { H::Selection(d) => encode_hop2_desc(d, out), H::Division(d) => encode_hop_div_desc(d, out) }
}
/// Decode a version 1 selection descriptor or a version 2 division descriptor.
pub fn decode_chain_hop2_desc(d: &mut Decoder<'_>) -> Option<crate::multihop::ChainHop2Desc> {
    use crate::multihop::ChainHop2Desc as H;
    match d.clone().read_u8_slice(1)?[0] { 1 => Some(H::Selection(decode_hop2_desc(d)?)), 2 => Some(H::Division(decode_hop_div_desc(d)?)), _ => None }
}
/// Encode a chain Hop 3 descriptor. Selection retains the version 1 wire format.
pub fn encode_chain_hop3_desc(desc: &crate::multihop::ChainHop3Desc, out: &mut Vec<u8>) {
    use crate::multihop::ChainHop3Desc as H;
    match desc { H::Selection(d) => encode_hop3_desc(d, out), H::Division(d) => encode_hop_div_desc(d, out) }
}
/// Decode a version 1 selection descriptor or a version 2 division descriptor.
pub fn decode_chain_hop3_desc(d: &mut Decoder<'_>) -> Option<crate::multihop::ChainHop3Desc> {
    use crate::multihop::ChainHop3Desc as H;
    match d.clone().read_u8_slice(1)?[0] { 1 => Some(H::Selection(decode_hop3_desc(d)?)), 2 => Some(H::Division(decode_hop_div_desc(d)?)), _ => None }
}

fn read_u16(d: &mut Decoder<'_>) -> Option<u16> {
    Some(u16::from_le_bytes(d.read_u8_slice(2)?.try_into().ok()?))
}
fn read_u32(d: &mut Decoder<'_>) -> Option<u32> {
    Some(u32::from_le_bytes(d.read_u8_slice(4)?.try_into().ok()?))
}
fn read_i32(d: &mut Decoder<'_>) -> Option<i32> {
    Some(i32::from_le_bytes(d.read_u8_slice(4)?.try_into().ok()?))
}
fn read_byte(d: &mut Decoder<'_>) -> Option<u8> {
    Some(d.read_u8_slice(1)?[0])
}
fn write_crop(out: &mut Vec<u8>, x: usize, y: usize, width: usize, height: usize) {
    for v in [x, y, width, height] {
        write_usize(out, v);
    }
}
fn read_crop(d: &mut Decoder<'_>) -> Option<zkd_dng_core::CropRect> {
    Some(zkd_dng_core::CropRect {
        x: read_usize(d)?,
        y: read_usize(d)?,
        width: read_usize(d)?,
        height: read_usize(d)?,
    })
}
/// Encode a development descriptor in version 1 format.
pub fn encode_dev_desc(desc: &zkd_dng_core::DevDescriptor, out: &mut Vec<u8>) {
    out.extend_from_slice(&[VERSION, desc.cfa as u8, desc.bits]);
    for v in desc.black {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&desc.white.to_le_bytes());
    for v in desc.wb_gains {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.push(desc.wb_shift);
    for v in desc.color_matrix.iter().flatten() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&[desc.matrix_shift, desc.kernel_shift]);
    match desc.crop {
        Some(c) => {
            out.push(1);
            write_crop(out, c.x, c.y, c.width, c.height);
        }
        None => out.push(0),
    }
    out.extend_from_slice(
        &u32::try_from(desc.redactions.len())
            .expect("too many redactions")
            .to_le_bytes(),
    );
    for b in &desc.redactions {
        write_crop(out, b.x, b.y, b.width, b.height);
        out.extend_from_slice(&b.fill);
    }
    out.extend_from_slice(&desc.tone.exposure_ev_hundredths.to_le_bytes());
    out.extend_from_slice(
        &u32::try_from(desc.tone.curve.len())
            .expect("too many tone points")
            .to_le_bytes(),
    );
    for p in &desc.tone.curve {
        out.extend_from_slice(&p.x.to_le_bytes());
        out.extend_from_slice(&p.y.to_le_bytes());
    }
    out.push(desc.output_bits);
}
/// Decode and validate a development descriptor from a stream.
pub fn decode_dev_desc(d: &mut Decoder<'_>) -> Option<zkd_dng_core::DevDescriptor> {
    use zkd_dng_core::{CfaPhase, DevDescriptor, RedactionBox, ToneParams, TonePoint};
    if read_byte(d)? != VERSION {
        return None;
    }
    let cfa = CfaPhase::from_u8(read_byte(d)?)?;
    let bits = read_byte(d)?;
    let mut black = [0; 4];
    for v in &mut black {
        *v = read_u16(d)?;
    }
    let white = read_u16(d)?;
    let mut wb_gains = [0; 4];
    for v in &mut wb_gains {
        *v = read_u32(d)?;
    }
    let wb_shift = read_byte(d)?;
    let mut color_matrix = [[0; 3]; 3];
    for v in color_matrix.iter_mut().flatten() {
        *v = read_i32(d)?;
    }
    let matrix_shift = read_byte(d)?;
    let kernel_shift = read_byte(d)?;
    let crop = match read_byte(d)? {
        0 => None,
        1 => Some(read_crop(d)?),
        _ => return None,
    };
    let n = read_u32(d)? as usize;
    if n > d.remaining() / 35 {
        return None;
    }
    let mut redactions = Vec::with_capacity(n);
    for _ in 0..n {
        let r = read_crop(d)?;
        let fill = d.read_u8_slice(3)?.try_into().ok()?;
        redactions.push(RedactionBox {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
            fill,
        });
    }
    let exposure_ev_hundredths = read_i32(d)?;
    if exposure_ev_hundredths == i32::MIN {
        return None;
    }
    let n = read_u32(d)? as usize;
    if n > d.remaining() / 4 {
        return None;
    }
    let mut curve = Vec::with_capacity(n);
    for _ in 0..n {
        curve.push(TonePoint {
            x: read_u16(d)?,
            y: read_u16(d)?,
        });
    }
    let output_bits = read_byte(d)?;
    let desc = DevDescriptor {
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
    };
    desc.validate().ok()?;
    Some(desc)
}
/// Decode exactly one development descriptor.
pub fn dev_desc_from_bytes(bytes: &[u8]) -> Option<zkd_dng_core::DevDescriptor> {
    let mut d = Decoder::new(bytes);
    let desc = decode_dev_desc(&mut d)?;
    d.finish().then_some(desc)
}

/// Encode a Hop 3 selection descriptor in version 1 format.
pub fn encode_hop3_desc(desc: &crate::hop3_proof::Hop3SelDesc, out: &mut Vec<u8>) {
    use crate::hop3_proof::Hop3SelDesc as H;
    match desc {
        H::Identity { width, height, .. } => {
            out.extend_from_slice(&[VERSION, 0]);
            write_usize(out, *width);
            write_usize(out, *height);
        }
        H::Crop {
            in_width,
            in_height,
            rect,
            ..
        } => encode_hop2_desc(
            &Hop2Desc::Crop {
                in_width: *in_width,
                in_height: *in_height,
                rect: *rect,
            },
            out,
        ),
        H::Redact {
            width,
            height,
            boxes,
            ..
        } => encode_hop2_desc(
            &Hop2Desc::Redact {
                width: *width,
                height: *height,
                boxes: boxes.clone(),
            },
            out,
        ),
        H::PixelateMcu {
            width,
            height,
            boxes,
            ..
        } => encode_hop2_desc(
            &Hop2Desc::PixelateMcu {
                width: *width,
                height: *height,
                boxes: boxes.clone(),
            },
            out,
        ),
        H::PixelateBlocks {
            width,
            height,
            block_mask,
            ..
        } => encode_hop2_desc(
            &Hop2Desc::PixelateBlocks {
                width: *width,
                height: *height,
                block_mask: block_mask.clone(),
            },
            out,
        ),
    }
    for v in desc.qtables().luma.iter().chain(&desc.qtables().chroma) {
        out.extend_from_slice(&v.to_le_bytes());
    }
}
/// Decode and validate a Hop 3 selection descriptor from a stream.
pub fn decode_hop3_desc(d: &mut Decoder<'_>) -> Option<crate::hop3_proof::Hop3SelDesc> {
    use crate::hop3_proof::Hop3SelDesc as H;
    if read_byte(d)? != VERSION {
        return None;
    }
    let tag = read_byte(d)?;
    let width = read_usize(d)?;
    let height = read_usize(d)?;
    let rect = if tag == 1 { Some(read_rect(d)?) } else { None };
    let mut boxes = Vec::new();
    let mut mask = Vec::new();
    if tag == 2 || tag == 3 {
        let n = read_u32(d)? as usize;
        if n > d.remaining() / 32 {
            return None;
        }
        for _ in 0..n {
            boxes.push(read_rect(d)?);
        }
    }
    if tag == 4 {
        let n = read_u32(d)? as usize;
        mask = d
            .read_u8_slice(n)?
            .iter()
            .map(|&b| match b {
                0 => Some(false),
                1 => Some(true),
                _ => None,
            })
            .collect::<Option<_>>()?;
    }
    if tag > 4 {
        return None;
    }
    let mut luma = [0; 64];
    let mut chroma = [0; 64];
    for v in luma.iter_mut().chain(&mut chroma) {
        *v = read_u16(d)?;
    }
    let qtables = QuantTables::new(luma, chroma).ok()?;
    let desc = match tag {
        0 => H::Identity {
            width,
            height,
            qtables,
        },
        1 => H::Crop {
            in_width: width,
            in_height: height,
            rect: rect?,
            qtables,
        },
        2 => H::Redact {
            width,
            height,
            boxes,
            qtables,
        },
        3 => H::PixelateMcu {
            width,
            height,
            boxes,
            qtables,
        },
        4 => H::PixelateBlocks {
            width,
            height,
            block_mask: mask,
            qtables,
        },
        _ => return None,
    };
    desc.validate().ok()?;
    Some(desc)
}
/// Decode exactly one Hop 3 selection descriptor.
pub fn hop3_desc_from_bytes(bytes: &[u8]) -> Option<crate::hop3_proof::Hop3SelDesc> {
    let mut d = Decoder::new(bytes);
    let desc = decode_hop3_desc(&mut d)?;
    d.finish().then_some(desc)
}

/// Encode a canonical edit descriptor with a version and variant tag.
pub fn encode_edit_desc(desc: &crate::edit::EditDesc, out: &mut Vec<u8>) {
    use crate::edit::EditDesc as E;
    out.push(VERSION);
    let (tag, values, color): (u8, Vec<usize>, Option<u8>) = match *desc {
        E::Crop {
            w_in,
            h_in,
            channels,
            x0,
            y0,
            cw,
            ch,
        } => (0, vec![w_in, h_in, channels, x0, y0, cw, ch], None),
        E::Grayscale { w_in, h_in } => (1, vec![w_in, h_in], None),
        E::BoxBlur {
            w_in,
            h_in,
            channels,
        } => (2, vec![w_in, h_in, channels], None),
        E::Resize {
            w_in,
            h_in,
            channels,
            w_out,
            h_out,
        } => (3, vec![w_in, h_in, channels, w_out, h_out], None),
        E::Redact {
            w_in,
            h_in,
            channels,
            x0,
            y0,
            rw,
            rh,
            color,
        } => (4, vec![w_in, h_in, channels, x0, y0, rw, rh], Some(color)),
        E::CropRedact {
            w_in,
            h_in,
            channels,
            crop_x0,
            crop_y0,
            cw,
            ch,
            box_x0,
            box_y0,
            rw,
            rh,
            color,
        } => (
            5,
            vec![
                w_in, h_in, channels, crop_x0, crop_y0, cw, ch, box_x0, box_y0, rw, rh,
            ],
            Some(color),
        ),
        E::Downscale2x {
            w_in,
            h_in,
            channels,
        } => (6, vec![w_in, h_in, channels], None),
    };
    out.push(tag);
    for v in values {
        write_usize(out, v);
    }
    if let Some(c) = color {
        out.push(c);
    }
}
/// Decode and validate an edit descriptor from a stream.
pub fn decode_edit_desc(d: &mut Decoder<'_>) -> Option<crate::edit::EditDesc> {
    use crate::edit::EditDesc as E;
    if read_byte(d)? != VERSION {
        return None;
    }
    let tag = read_byte(d)?;
    let desc = match tag {
        0 => E::Crop {
            w_in: read_usize(d)?,
            h_in: read_usize(d)?,
            channels: read_usize(d)?,
            x0: read_usize(d)?,
            y0: read_usize(d)?,
            cw: read_usize(d)?,
            ch: read_usize(d)?,
        },
        1 => E::Grayscale {
            w_in: read_usize(d)?,
            h_in: read_usize(d)?,
        },
        2 => E::BoxBlur {
            w_in: read_usize(d)?,
            h_in: read_usize(d)?,
            channels: read_usize(d)?,
        },
        3 => E::Resize {
            w_in: read_usize(d)?,
            h_in: read_usize(d)?,
            channels: read_usize(d)?,
            w_out: read_usize(d)?,
            h_out: read_usize(d)?,
        },
        4 => E::Redact {
            w_in: read_usize(d)?,
            h_in: read_usize(d)?,
            channels: read_usize(d)?,
            x0: read_usize(d)?,
            y0: read_usize(d)?,
            rw: read_usize(d)?,
            rh: read_usize(d)?,
            color: read_byte(d)?,
        },
        5 => E::CropRedact {
            w_in: read_usize(d)?,
            h_in: read_usize(d)?,
            channels: read_usize(d)?,
            crop_x0: read_usize(d)?,
            crop_y0: read_usize(d)?,
            cw: read_usize(d)?,
            ch: read_usize(d)?,
            box_x0: read_usize(d)?,
            box_y0: read_usize(d)?,
            rw: read_usize(d)?,
            rh: read_usize(d)?,
            color: read_byte(d)?,
        },
        6 => E::Downscale2x {
            w_in: read_usize(d)?,
            h_in: read_usize(d)?,
            channels: read_usize(d)?,
        },
        _ => return None,
    };
    desc.is_valid().then_some(desc)
}
/// Decode exactly one edit descriptor.
pub fn edit_desc_from_bytes(bytes: &[u8]) -> Option<crate::edit::EditDesc> {
    let mut d = Decoder::new(bytes);
    let desc = decode_edit_desc(&mut d)?;
    d.finish().then_some(desc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_descriptor_codec() {
        use crate::edit::EditDesc as E;
        let variants = [
            E::Crop {
                w_in: 8,
                h_in: 8,
                channels: 3,
                x0: 0,
                y0: 0,
                cw: 4,
                ch: 4,
            },
            E::Grayscale { w_in: 8, h_in: 8 },
            E::BoxBlur {
                w_in: 8,
                h_in: 8,
                channels: 3,
            },
            E::Resize {
                w_in: 8,
                h_in: 8,
                channels: 3,
                w_out: 4,
                h_out: 4,
            },
            E::Redact {
                w_in: 8,
                h_in: 8,
                channels: 3,
                x0: 0,
                y0: 0,
                rw: 4,
                rh: 4,
                color: 3,
            },
            E::CropRedact {
                w_in: 8,
                h_in: 8,
                channels: 3,
                crop_x0: 0,
                crop_y0: 0,
                cw: 4,
                ch: 4,
                box_x0: 0,
                box_y0: 0,
                rw: 2,
                rh: 2,
                color: 3,
            },
            E::Downscale2x {
                w_in: 8,
                h_in: 8,
                channels: 3,
            },
        ];
        for desc in variants {
            let mut bytes = Vec::new();
            encode_edit_desc(&desc, &mut bytes);
            let decoded = edit_desc_from_bytes(&bytes).unwrap();
            let mut again = Vec::new();
            encode_edit_desc(&decoded, &mut again);
            assert_eq!(bytes, again);
            for n in 0..bytes.len() {
                assert!(edit_desc_from_bytes(&bytes[..n]).is_none());
            }
            let mut bad = bytes.clone();
            bad[0] = 2;
            assert!(edit_desc_from_bytes(&bad).is_none());
            bad = bytes.clone();
            bad[1] = 255;
            assert!(edit_desc_from_bytes(&bad).is_none());
            bad = bytes;
            bad.push(0);
            assert!(edit_desc_from_bytes(&bad).is_none());
        }
    }

    #[test]
    fn development_descriptor_codec() {
        use zkd_dng_core::{
            CfaPhase, CropRect, DevDescriptor, RedactionBox, ToneParams, TonePoint,
        };
        for cfa in [
            CfaPhase::Rggb,
            CfaPhase::Grbg,
            CfaPhase::Gbrg,
            CfaPhase::Bggr,
        ] {
            for crop in [
                None,
                Some(CropRect {
                    x: 2,
                    y: 4,
                    width: 16,
                    height: 16,
                }),
            ] {
                let desc = DevDescriptor {
                    cfa,
                    bits: 14,
                    black: [1; 4],
                    white: 16383,
                    wb_gains: [256; 4],
                    wb_shift: 8,
                    color_matrix: [[0; 3]; 3],
                    matrix_shift: 10,
                    kernel_shift: 12,
                    crop,
                    redactions: vec![RedactionBox {
                        x: 1,
                        y: 2,
                        width: 3,
                        height: 4,
                        fill: [5, 6, 7],
                    }],
                    tone: ToneParams {
                        exposure_ev_hundredths: 0,
                        curve: vec![TonePoint { x: 0, y: 0 }, TonePoint { x: 10000, y: 10000 }],
                    },
                    output_bits: 8,
                };
                let mut bytes = Vec::new();
                encode_dev_desc(&desc, &mut bytes);
                assert_eq!(dev_desc_from_bytes(&bytes), Some(desc));
                for end in 0..bytes.len() {
                    assert!(dev_desc_from_bytes(&bytes[..end]).is_none());
                }
                let mut bad = bytes.clone();
                bad[0] = 2;
                assert!(dev_desc_from_bytes(&bad).is_none());
                bad = bytes.clone();
                bad[1] = 4;
                assert!(dev_desc_from_bytes(&bad).is_none());
                bad = bytes;
                bad.push(0);
                assert!(dev_desc_from_bytes(&bad).is_none());
            }
        }
    }

    #[test]
    fn hop3_descriptor_codec() {
        use crate::hop3_proof::Hop3SelDesc as H;
        let qtables = QuantTables::from_quality(75).unwrap();
        let rect = McuRect::new(0, 0, 1, 1);
        let variants = [
            H::Identity {
                width: 16,
                height: 16,
                qtables: qtables.clone(),
            },
            H::Crop {
                in_width: 16,
                in_height: 16,
                rect,
                qtables: qtables.clone(),
            },
            H::Redact {
                width: 16,
                height: 16,
                boxes: vec![rect],
                qtables: qtables.clone(),
            },
            H::PixelateMcu {
                width: 16,
                height: 16,
                boxes: vec![rect],
                qtables: qtables.clone(),
            },
            H::PixelateBlocks {
                width: 16,
                height: 16,
                block_mask: vec![true; 6],
                qtables,
            },
        ];
        for desc in variants {
            let mut bytes = Vec::new();
            encode_hop3_desc(&desc, &mut bytes);
            let decoded = hop3_desc_from_bytes(&bytes).unwrap();
            let mut again = Vec::new();
            encode_hop3_desc(&decoded, &mut again);
            assert_eq!(bytes, again);
            for end in 0..bytes.len() {
                assert!(hop3_desc_from_bytes(&bytes[..end]).is_none());
            }
            let mut bad = bytes.clone();
            bad[0] = 2;
            assert!(hop3_desc_from_bytes(&bad).is_none());
            bad = bytes.clone();
            bad[1] = 255;
            assert!(hop3_desc_from_bytes(&bad).is_none());
            bad = bytes;
            bad.push(0);
            assert!(hop3_desc_from_bytes(&bad).is_none());
        }
    }

    #[test]
    fn division_descriptor_codec() {
        use crate::hop2_div::Hop2DivDesc as H;
        let q_in = QuantTables::from_quality(90).unwrap();
        let q_out = QuantTables::from_quality(75).unwrap();
        let tone = zkd_jpeg_core::LinearTone { gain_num_luma: 9, gain_num_chroma: 5, gain_den: 8, dc_offset_luma: -12 };
        let cases = [
            H::Requantize { width: 64, height: 64, q_in: q_in.clone(), q_out: q_out.clone() },
            H::Downscale2x { in_width: 64, in_height: 64, scale_shift: 16, q_in: q_in.clone(), q_out: q_out.clone() },
            H::OrientTone { in_width: 64, in_height: 48, orient: zkd_jpeg_core::Orientation::Rot90, tone, q_in: q_in.clone(), q_out: q_out.clone() },
        ];
        // Orientation tag at byte 18, luma gain at bytes 19..23 and denominator at bytes 27..31
        // of the tag-7 encoding. A zero luma gain is rejected; a zero chroma gain decodes.
        let mut bytes = Vec::new();
        encode_hop_div_desc(&cases[2], &mut bytes);
        assert_eq!(bytes[1], 7);
        assert_eq!(&bytes[19..23], &9u32.to_le_bytes());
        for (pos, value) in [(18usize, 8u8), (19, 0), (27, 0), (27, 65)] {
            let mut bad = bytes.clone();
            bad[pos] = value;
            if pos == 27 { bad[28..31].fill(0); }
            assert!(decode_hop_div_desc(&mut Decoder::new(&bad)).is_none(), "invalid orientation or tone must not decode");
        }
        let mut gray = bytes.clone();
        gray[23..27].fill(0);
        let H::OrientTone { tone: gray_tone, .. } = decode_hop_div_desc(&mut Decoder::new(&gray)).unwrap() else { panic!() };
        assert_eq!(gray_tone.gain_num_chroma, 0);
        let mut other = bytes.clone();
        other[18] = 4;
        let H::OrientTone { orient, .. } = decode_hop_div_desc(&mut Decoder::new(&other)).unwrap() else { panic!() };
        assert_eq!(orient, zkd_jpeg_core::Orientation::Transpose);
        for desc in cases {
            let mut bytes = Vec::new();
            encode_hop_div_desc(&desc, &mut bytes);
            let mut decoder = Decoder::new(&bytes);
            assert_eq!(decode_hop_div_desc(&mut decoder), Some(desc));
            assert!(decoder.finish());
            for end in [0, 1, bytes.len() - 1] {
                assert!(decode_hop_div_desc(&mut Decoder::new(&bytes[..end])).is_none());
            }
            bytes[0] = 1;
            assert!(decode_hop_div_desc(&mut Decoder::new(&bytes)).is_none());
        }
    }

    #[test]
    fn hop2_descriptor_codec() {
        let rect = McuRect::new(0, 0, 1, 1);
        let variants = [
            Hop2Desc::Crop {
                in_width: 16,
                in_height: 16,
                rect,
            },
            Hop2Desc::Redact {
                width: 16,
                height: 16,
                boxes: vec![rect],
            },
            Hop2Desc::PixelateMcu {
                width: 16,
                height: 16,
                boxes: vec![rect],
            },
            Hop2Desc::PixelateBlocks {
                width: 16,
                height: 16,
                block_mask: vec![true; 6],
            },
        ];
        for desc in variants {
            let mut bytes = Vec::new();
            encode_hop2_desc(&desc, &mut bytes);
            let decoded = hop2_desc_from_bytes(&bytes).unwrap();
            let mut again = Vec::new();
            encode_hop2_desc(&decoded, &mut again);
            assert_eq!(bytes, again);
            for end in 0..bytes.len() {
                assert!(hop2_desc_from_bytes(&bytes[..end]).is_none());
            }
            let mut bad = bytes.clone();
            bad[0] = 2;
            assert!(hop2_desc_from_bytes(&bad).is_none());
            bad = bytes.clone();
            bad[1] = 255;
            assert!(hop2_desc_from_bytes(&bad).is_none());
            bad = bytes;
            bad.push(0);
            assert!(hop2_desc_from_bytes(&bad).is_none());
        }
    }

    #[test]
    fn dct_descriptor_codec() {
        let desc = DctDesc::from_quality(64, 48, 75).unwrap();
        let mut encoded = Vec::new();
        encode_dct_desc(&desc, &mut encoded);
        let decoded = dct_desc_from_bytes(&encoded).unwrap();
        let mut again = Vec::new();
        encode_dct_desc(&decoded, &mut again);
        assert_eq!(encoded, again);
        for end in 0..encoded.len() {
            assert!(dct_desc_from_bytes(&encoded[..end]).is_none());
        }
        let mut bad = encoded.clone();
        bad[0] = 2;
        assert!(dct_desc_from_bytes(&bad).is_none());
        let mut bad = encoded.clone();
        bad.push(0);
        assert!(dct_desc_from_bytes(&bad).is_none());
        let mut bad = encoded;
        bad[21..23].fill(0);
        assert!(dct_desc_from_bytes(&bad).is_none());
    }
}
