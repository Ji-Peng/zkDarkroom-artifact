//! Canonical baseline sequential 4:2:0 JPEG writer (`SOF0`, JFIF `APP0`, `DQT`,
//! Annex K `DHT`, optional `DRI`, `SOS`, restuffed `ECS`, `EOI`).

use jpeg_ref::entropy::{self, EncodeTables};
use jpeg_ref::parse::{
    ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
    ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
    ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, DhtTable, Sampling, SofComponent,
    SofParams, SosComponent, SosParams, TableClass,
};

use crate::types::{Coeffs, JpegCoreError, MCU_BLOCKS, QuantTables};

/// Maximum baseline 8-bit JPEG DC differential magnitude (category 11: `[-2047, 2047]`).
const MAX_BASELINE_DC_DIFF: i32 = 2047;

/// Maximum baseline 8-bit JPEG AC coefficient magnitude (size 10: `[-1023, 1023]`).
const MAX_BASELINE_AC_MAG: i16 = 1023;

/// A public JPEG application segment. `marker` is the APP number (1, 2, or 13).
///
/// Payloads are bound to the public statement byte for byte. Only the display orientation is
/// interpreted (see [`crate::metadata`]); ICC profiles (`APP2`) and other payloads are bound but
/// not interpreted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataSegment {
    pub marker: u8,
    pub payload: Vec<u8>,
}

/// Write a canonical JPEG with ordered public metadata after the JFIF segment.
pub fn write_baseline_jpeg_with_metadata(
    coeffs: &Coeffs, qtables: &QuantTables, metadata: &[MetadataSegment],
) -> Result<Vec<u8>, JpegCoreError> {
    write_baseline_jpeg_inner(coeffs, qtables, 0, metadata)
}

/// Write a canonical baseline sequential 4:2:0 JFIF JPEG directly from zig-zag ordered blocks
/// (`mcu_rows * mcu_cols * 6` blocks) and ordered public metadata after the JFIF segment.
pub fn write_baseline_jpeg_zigzag_with_metadata(
    width: usize,
    height: usize,
    zz_blocks: &[[i16; 64]],
    qtables: &QuantTables,
    metadata: &[MetadataSegment],
) -> Result<Vec<u8>, JpegCoreError> {
    validate_metadata_segments(metadata)?;
    let (mcu_cols, mcu_rows) = Coeffs::validate_dimensions(width, height)?;
    let expected = mcu_cols * mcu_rows * MCU_BLOCKS;
    if zz_blocks.len() != expected {
        return Err(JpegCoreError::BufferLengthMismatch {
            expected,
            actual: zz_blocks.len(),
        });
    }
    qtables.validate()?;
    write_baseline_jpeg_zz_inner(
        width, height, mcu_cols, mcu_rows, zz_blocks, qtables, 0, metadata,
    )
}

/// Write a canonical baseline sequential 4:2:0 JFIF JPEG with standard ITU-T T.81 Annex K
/// Huffman tables and no restart markers.
pub fn write_baseline_jpeg(
    coeffs: &Coeffs,
    qtables: &QuantTables,
) -> Result<Vec<u8>, JpegCoreError> {
    write_baseline_jpeg_with_restart(coeffs, qtables, 0)
}

/// Write a canonical baseline sequential 4:2:0 JFIF JPEG with standard Annex K Huffman tables
/// and an optional restart interval (`restart_interval == 0` omits `DRI` and `RSTn`).
pub fn write_baseline_jpeg_with_restart(
    coeffs: &Coeffs,
    qtables: &QuantTables,
    restart_interval: u16,
) -> Result<Vec<u8>, JpegCoreError> {
    write_baseline_jpeg_inner(coeffs, qtables, restart_interval, &[])
}

/// Check that every segment is `APP1`, `APP2`, or `APP13`, fits one marker segment, and keeps
/// the identity display orientation ([`crate::metadata_orientation_is_identity`]).
pub fn validate_metadata_segments(metadata: &[MetadataSegment]) -> Result<(), JpegCoreError> {
    for segment in metadata {
        if !matches!(segment.marker, 1 | 2 | 13)
            || segment.payload.len() > 65_533
            || !crate::metadata_orientation_is_identity(segment.marker, &segment.payload)
        {
            return Err(JpegCoreError::InvalidMetadata);
        }
    }
    Ok(())
}

fn write_baseline_jpeg_inner(
    coeffs: &Coeffs, qtables: &QuantTables, restart_interval: u16, metadata: &[MetadataSegment],
) -> Result<Vec<u8>, JpegCoreError> {
    validate_metadata_segments(metadata)?;
    coeffs.validate()?;
    qtables.validate()?;

    let zz_blocks = coeffs.to_zigzag_blocks();
    write_baseline_jpeg_zz_inner(
        coeffs.width,
        coeffs.height,
        coeffs.mcu_cols,
        coeffs.mcu_rows,
        &zz_blocks,
        qtables,
        restart_interval,
        metadata,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_baseline_jpeg_zz_inner(
    width: usize,
    height: usize,
    mcu_cols: usize,
    mcu_rows: usize,
    zz_blocks: &[[i16; 64]],
    qtables: &QuantTables,
    restart_interval: u16,
    metadata: &[MetadataSegment],
) -> Result<Vec<u8>, JpegCoreError> {
    let mcu_count = mcu_cols * mcu_rows;
    validate_baseline_coeff_ranges(zz_blocks, mcu_count, restart_interval)?;

    let sof = SofParams {
        precision: 8,
        width: width as u16,
        height: height as u16,
        components: vec![
            SofComponent {
                id: 1,
                h_sampling: 2,
                v_sampling: 2,
                quant_table_id: 0,
            },
            SofComponent {
                id: 2,
                h_sampling: 1,
                v_sampling: 1,
                quant_table_id: 1,
            },
            SofComponent {
                id: 3,
                h_sampling: 1,
                v_sampling: 1,
                quant_table_id: 1,
            },
        ],
        sampling: Sampling::Yuv420,
        max_h_sampling: 2,
        max_v_sampling: 2,
        mcu_cols,
        mcu_rows,
        mcu_count,
        blocks_per_mcu: MCU_BLOCKS,
    };

    let sos = SosParams {
        components: vec![
            SosComponent {
                id: 1,
                sof_index: 0,
                dc_table_id: 0,
                ac_table_id: 0,
            },
            SosComponent {
                id: 2,
                sof_index: 1,
                dc_table_id: 1,
                ac_table_id: 1,
            },
            SosComponent {
                id: 3,
                sof_index: 2,
                dc_table_id: 1,
                ac_table_id: 1,
            },
        ],
        ss: 0,
        se: 63,
        ah: 0,
        al: 0,
    };

    let dc0 = DhtTable {
        class: TableClass::Dc,
        id: 0,
        bits: ANNEX_K_DC_LUMINANCE_BITS,
        huffval: ANNEX_K_DC_LUMINANCE_VALS.to_vec(),
        is_annex_k_default: true,
    };
    let dc1 = DhtTable {
        class: TableClass::Dc,
        id: 1,
        bits: ANNEX_K_DC_CHROMINANCE_BITS,
        huffval: ANNEX_K_DC_CHROMINANCE_VALS.to_vec(),
        is_annex_k_default: true,
    };
    let ac0 = DhtTable {
        class: TableClass::Ac,
        id: 0,
        bits: ANNEX_K_AC_LUMINANCE_BITS,
        huffval: ANNEX_K_AC_LUMINANCE_VALS.to_vec(),
        is_annex_k_default: true,
    };
    let ac1 = DhtTable {
        class: TableClass::Ac,
        id: 1,
        bits: ANNEX_K_AC_CHROMINANCE_BITS,
        huffval: ANNEX_K_AC_CHROMINANCE_VALS.to_vec(),
        is_annex_k_default: true,
    };

    let dht_dc = [Some(dc0.clone()), Some(dc1.clone()), None, None];
    let dht_ac = [Some(ac0.clone()), Some(ac1.clone()), None, None];

    let tables = EncodeTables {
        sof: &sof,
        sos: &sos,
        dht_dc: &dht_dc,
        dht_ac: &dht_ac,
        restart_interval,
    };

    let encoded = entropy::encode_tokens(zz_blocks, &tables)?;
    let ecs = entropy::restuff_ecs(&encoded.bytes, &encoded.restart_byte_offsets);

    let mut out = Vec::with_capacity(640 + ecs.len());

    // 1. SOI
    out.extend_from_slice(&[0xFF, 0xD8]);

    // 2. APP0 (JFIF 1.01)
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);

    for segment in metadata {
        out.extend_from_slice(&[0xff, 0xe0 + segment.marker]);
        out.extend_from_slice(&((segment.payload.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&segment.payload);
    }

    // 3. DQT 0 (luma) and DQT 1 (chroma), 8-bit precision, zig-zag order.
    write_dqt(&mut out, 0, &qtables.luma_zigzag());
    write_dqt(&mut out, 1, &qtables.chroma_zigzag());

    // 4. SOF0 (8-bit baseline DCT, 3 components, 4:2:0).
    let h_be = (height as u16).to_be_bytes();
    let w_be = (width as u16).to_be_bytes();
    out.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 0x11, 0x08, h_be[0], h_be[1], w_be[0], w_be[1], 0x03, 0x01, 0x22, 0x00,
        0x02, 0x11, 0x01, 0x03, 0x11, 0x01,
    ]);

    // 5. Optional DRI.
    if restart_interval > 0 {
        let ri_be = restart_interval.to_be_bytes();
        out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04, ri_be[0], ri_be[1]]);
    }

    // 6. DHT (Annex K default tables: DC0, DC1, AC0, AC1).
    write_dht(&mut out, &dc0);
    write_dht(&mut out, &dc1);
    write_dht(&mut out, &ac0);
    write_dht(&mut out, &ac1);

    // 7. SOS.
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00,
    ]);

    // 8. Restuffed ECS.
    out.extend_from_slice(&ecs);

    // 9. EOI.
    out.extend_from_slice(&[0xFF, 0xD9]);

    Ok(out)
}

fn write_dqt(out: &mut Vec<u8>, id: u8, values_zigzag: &[u16; 64]) {
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, id & 0x0F]);
    for &v in values_zigzag {
        out.push(v as u8);
    }
}

fn write_dht(out: &mut Vec<u8>, table: &DhtTable) {
    let seg_len = (2 + 1 + 16 + table.huffval.len()) as u16;
    let len_be = seg_len.to_be_bytes();
    let tc_th = ((table.class as u8) << 4) | (table.id & 0x0F);
    out.extend_from_slice(&[0xFF, 0xC4, len_be[0], len_be[1], tc_th]);
    out.extend_from_slice(&table.bits);
    out.extend_from_slice(&table.huffval);
}

/// Check that every DC differential fits in baseline category `<= 11` (`[-2047, 2047]`) and
/// every AC coefficient fits in baseline size `<= 10` (`[-1023, 1023]`).
fn validate_baseline_coeff_ranges(
    zz_blocks: &[[i16; 64]],
    mcu_count: usize,
    restart_interval: u16,
) -> Result<(), JpegCoreError> {
    let ri = restart_interval as usize;
    let mut dc_pred = [0i32; 3];
    for mcu in 0..mcu_count {
        let base = mcu * MCU_BLOCKS;
        for b in 0..MCU_BLOCKS {
            let blk = &zz_blocks[base + b];
            let comp = match b {
                0..=3 => 0,
                4 => 1,
                5 => 2,
                _ => unreachable!(),
            };
            let dc = i32::from(blk[0]);
            let diff = dc - dc_pred[comp];
            if diff.abs() > MAX_BASELINE_DC_DIFF {
                return Err(JpegCoreError::CoeffOutOfRange {
                    value: i64::from(diff),
                    detail: "DC differential exceeds 8-bit baseline limit [-2047, 2047]",
                });
            }
            dc_pred[comp] = dc;
            for &ac in &blk[1..64] {
                if ac.unsigned_abs() > MAX_BASELINE_AC_MAG as u16 {
                    return Err(JpegCoreError::CoeffOutOfRange {
                        value: i64::from(ac),
                        detail: "AC coefficient exceeds 8-bit baseline limit [-1023, 1023]",
                    });
                }
            }
        }
        if ri > 0 && (mcu + 1) % ri == 0 && (mcu + 1) < mcu_count {
            dc_pred = [0; 3];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ZIGZAG_TO_NATURAL;

    #[test]
    fn write_zigzag_matches_natural_writer() {
        let qtables = QuantTables::from_quality(82).unwrap();
        let mut blocks = vec![[0i16; 64]; 4 * MCU_BLOCKS];
        for (bi, blk) in blocks.iter_mut().enumerate() {
            blk[0] = ((bi as i16) * 37) - 200;
            for f in 1..64 {
                blk[f] = (((bi * 13 + f * 7) % 41) as i16) - 20;
            }
        }
        let coeffs = Coeffs::new(32, 32, blocks).unwrap();
        let zz = coeffs.to_zigzag_blocks();
        for (b, z) in coeffs.blocks.iter().zip(&zz) {
            for zi in 0..64 {
                assert_eq!(z[zi], b[ZIGZAG_TO_NATURAL[zi]]);
            }
        }
        let roundtrip = Coeffs::from_zigzag_blocks(32, 32, &zz).unwrap();
        assert_eq!(roundtrip, coeffs);

        let meta = [
            MetadataSegment { marker: 1, payload: b"Exif\0\0test".to_vec() },
            MetadataSegment { marker: 13, payload: vec![0x42; 33] },
        ];
        assert_eq!(
            write_baseline_jpeg_zigzag_with_metadata(32, 32, &zz, &qtables, &[]).unwrap(),
            write_baseline_jpeg_with_metadata(&coeffs, &qtables, &[]).unwrap(),
        );
        assert_eq!(
            write_baseline_jpeg_zigzag_with_metadata(32, 32, &zz, &qtables, &meta).unwrap(),
            write_baseline_jpeg_with_metadata(&coeffs, &qtables, &meta).unwrap(),
        );
        assert_eq!(
            write_baseline_jpeg_zigzag_with_metadata(32, 32, &zz[..zz.len() - 1], &qtables, &[]),
            Err(JpegCoreError::BufferLengthMismatch {
                expected: zz.len(),
                actual: zz.len() - 1,
            }),
        );
        let bad_meta = [MetadataSegment { marker: 3, payload: vec![1, 2] }];
        assert_eq!(
            write_baseline_jpeg_zigzag_with_metadata(32, 32, &zz, &qtables, &bad_meta),
            Err(JpegCoreError::InvalidMetadata),
        );
    }
}
