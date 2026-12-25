use zkd_jpeg_core::{
    Coeffs, JpegCoreError, LinearTone, Orientation as O, QuantTables, orient_tone_requantize,
    orient_tone_source_map, requantize,
};

const ORIENTATIONS: [O; 8] = [
    O::Identity,
    O::FlipH,
    O::FlipV,
    O::Rot180,
    O::Transpose,
    O::Rot90,
    O::Rot270,
    O::Transverse,
];
fn tables() -> QuantTables {
    QuantTables::new(
        core::array::from_fn(|i| (i % 13 + 1) as u16),
        core::array::from_fn(|i| (i % 17 + 1) as u16),
    )
    .unwrap()
}
fn sample(w: usize, h: usize) -> Coeffs {
    let mut c = Coeffs::zeroed(w, h).unwrap();
    let mut x = 0x9e3779b9u32;
    for block in &mut c.blocks {
        for v in block {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = (x % 41) as i16 - 20;
        }
    }
    c
}
fn apply(c: &Coeffs, o: O, q: &QuantTables) -> Coeffs {
    orient_tone_requantize(c, o, &LinearTone::identity(), q, &q.oriented(o))
        .unwrap()
        .coeffs
}
fn inverse(o: O) -> O {
    match o {
        O::Rot90 => O::Rot270,
        O::Rot270 => O::Rot90,
        _ => o,
    }
}

// Decode full-resolution component planes using a floating-point orthonormal IDCT.
fn decode(c: &Coeffs, q: &QuantTables) -> Vec<Vec<f64>> {
    let mut planes = vec![vec![0.0; c.width * c.height]; 3];
    for my in 0..c.mcu_rows {
        for mx in 0..c.mcu_cols {
            for b in 0..6 {
                let component = if b < 4 { 0 } else { b - 3 };
                let step = if b < 4 { 1 } else { 2 };
                let bx = mx * 16 + if b < 4 { (b % 2) * 8 } else { 0 };
                let by = my * 16 + if b < 4 { (b / 2) * 8 } else { 0 };
                let block = c.block(my, mx, b);
                for y in 0..8 {
                    for x in 0..8 {
                        let mut sum = 0.0;
                        for u in 0..8 {
                            for v in 0..8 {
                                let scale_u = if u == 0 { 1.0 / 2.0_f64.sqrt() } else { 1.0 };
                                let scale_v = if v == 0 { 1.0 / 2.0_f64.sqrt() } else { 1.0 };
                                let a = ((2 * y + 1) as f64 * u as f64 * core::f64::consts::PI
                                    / 16.0)
                                    .cos();
                                let d = ((2 * x + 1) as f64 * v as f64 * core::f64::consts::PI
                                    / 16.0)
                                    .cos();
                                sum += 0.25
                                    * scale_u
                                    * scale_v
                                    * a
                                    * d
                                    * f64::from(block[u * 8 + v])
                                    * f64::from(q.for_block(b)[u * 8 + v]);
                            }
                        }
                        for dy in 0..step {
                            for dx in 0..step {
                                planes[component]
                                    [(by + y * step + dy) * c.width + bx + x * step + dx] =
                                    sum + 128.0;
                            }
                        }
                    }
                }
            }
        }
    }
    planes
}
fn pixel_source(o: O, x: usize, y: usize, w: usize, h: usize) -> (usize, usize) {
    match o {
        O::Identity => (x, y),
        O::FlipH => (w - 1 - x, y),
        O::FlipV => (x, h - 1 - y),
        O::Rot180 => (w - 1 - x, h - 1 - y),
        O::Transpose => (y, x),
        O::Rot90 => (y, h - 1 - x),
        O::Rot270 => (w - 1 - y, x),
        O::Transverse => (w - 1 - y, h - 1 - x),
    }
}
#[test]
fn orientation_roundtrips_and_pixels() {
    let q = tables();
    for (w, h) in [(32, 16), (48, 32), (64, 64)] {
        let c = sample(w, h);
        let decoded = decode(&c, &q);
        for (tag, o) in ORIENTATIONS.into_iter().enumerate() {
            assert_eq!(o.tag(), tag as u8);
            assert_eq!(O::from_tag(tag as u8), Some(o));
            let oq = q.oriented(o);
            let result = orient_tone_requantize(&c, o, &LinearTone::identity(), &q, &oq).unwrap();
            for (b, rem) in result.remainders.iter().enumerate() {
                for (f, &r) in rem.iter().enumerate() {
                    assert_eq!(r, u64::from(oq.for_block(b % 6)[f] / 2));
                    let (sb, sf, sign) = orient_tone_source_map(&c, o, b, f).unwrap();
                    assert_eq!(
                        result.coeffs.blocks[b][f],
                        c.blocks[sb][sf] * i16::from(sign)
                    );
                }
            }
            assert_eq!(apply(&result.coeffs, inverse(o), &oq), c);
            let out = decode(&result.coeffs, &oq);
            for channel in 0..3 {
                for y in 0..result.coeffs.height {
                    for x in 0..result.coeffs.width {
                        let (sx, sy) = pixel_source(o, x, y, w, h);
                        assert!(
                            (out[channel][y * result.coeffs.width + x]
                                - decoded[channel][sy * w + sx])
                                .abs()
                                < 1e-6
                        );
                    }
                }
            }
        }
    }
    assert_eq!(O::from_tag(8), None);
}
#[test]
fn group_laws() {
    let c = sample(48, 32);
    let q = tables();
    let twice = apply(&apply(&c, O::Rot90, &q), O::Rot90, &q.oriented(O::Rot90));
    assert_eq!(twice, apply(&c, O::Rot180, &q));
    assert_eq!(
        apply(
            &apply(&twice, O::Rot90, &q),
            O::Rot90,
            &q.oriented(O::Rot90)
        ),
        c
    );
    assert_eq!(apply(&apply(&c, O::FlipH, &q), O::FlipV, &q), twice);
    assert_eq!(
        apply(
            &apply(&c, O::Transpose, &q),
            O::FlipH,
            &q.oriented(O::Transpose)
        ),
        apply(&c, O::Rot90, &q)
    );
}
#[test]
fn tone_and_errors() {
    let q = QuantTables::new([1; 64], [1; 64]).unwrap();
    let zero = Coeffs::zeroed(16, 16).unwrap();
    let mut tone = LinearTone::identity();
    tone.dc_offset_luma = 17;
    let out = orient_tone_requantize(&zero, O::Identity, &tone, &q, &q).unwrap();
    for p in &decode(&out.coeffs, &q)[0] {
        assert!((*p - 145.0).abs() < 1e-6);
    }
    tone.dc_offset_luma = 0;
    tone.gain_num_luma = 4;
    tone.gain_num_chroma = 0;
    let mut c = zero.clone();
    c.blocks[4][1] = 12;
    c.blocks[5][2] = -13;
    let out = orient_tone_requantize(&c, O::Identity, &tone, &q, &q).unwrap();
    assert_eq!(out.coeffs, zero);
    for invalid in [
        LinearTone {
            gain_den: 0,
            ..tone
        },
        LinearTone {
            gain_den: 65,
            ..tone
        },
        LinearTone {
            gain_num_luma: 5,
            ..tone
        },
        LinearTone {
            dc_offset_luma: 256,
            ..tone
        },
        LinearTone {
            dc_offset_luma: -256,
            ..tone
        },
        LinearTone {
            gain_num_luma: 0,
            ..tone
        },
    ] {
        assert!(invalid.validate().is_err());
        assert!(orient_tone_requantize(&zero, O::Identity, &invalid, &q, &q).is_err());
    }
    c.blocks[0][0] = 1023;
    assert!(matches!(
        orient_tone_requantize(&c, O::Identity, &tone, &q, &q),
        Err(JpegCoreError::CoeffOutOfRange { .. })
    ));
    // A zero chroma gain (desaturation) is valid; a zero luma gain is not.
    assert!(LinearTone { gain_num_luma: 1, gain_num_chroma: 0, gain_den: 1, dc_offset_luma: 0 }.validate().is_ok());
}

#[test]
fn ac_output_stays_in_baseline_range() {
    // Doubling maps -512 to -1024: valid for DC, outside the baseline AC range [-1023, 1023].
    let q = tables();
    let tone = LinearTone {
        gain_num_luma: 2,
        gain_num_chroma: 2,
        gain_den: 1,
        dc_offset_luma: 0,
    };
    let mut c = Coeffs::zeroed(32, 16).unwrap();
    c.blocks[0][0] = -512;
    c.blocks[7][0] = -512;
    c.blocks[2][63] = 511;
    let out = orient_tone_requantize(&c, O::Identity, &tone, &q, &q).unwrap();
    assert_eq!(out.coeffs.blocks[0][0], -1024);
    assert_eq!(out.coeffs.blocks[7][0], -1024);
    assert_eq!(out.coeffs.blocks[2][63], 1022);
    for (blk, f) in [(0usize, 1usize), (4, 9), (11, 63)] {
        let mut bad = c.clone();
        bad.blocks[blk][f] = -512;
        assert!(matches!(
            orient_tone_requantize(&bad, O::Identity, &tone, &q, &q),
            Err(JpegCoreError::CoeffOutOfRange { value: -1024, .. })
        ));
    }
    // A 180-degree rotation negates frequency 1, so -512 becomes +1024.
    let mut bad = c.clone();
    bad.blocks[0][1] = -512;
    assert!(matches!(
        orient_tone_requantize(&bad, O::Rot180, &tone, &q, &q),
        Err(JpegCoreError::CoeffOutOfRange { .. })
    ));
}
#[test]
fn identity_matches_requantize_and_relation() {
    let c = sample(32, 16);
    let q = tables();
    let q2 = QuantTables::new([3; 64], [5; 64]).unwrap();
    assert_eq!(
        orient_tone_requantize(&c, O::Identity, &LinearTone::identity(), &q, &q2).unwrap(),
        requantize(&c, &q, &q2).unwrap()
    );
    let tone = LinearTone {
        gain_num_luma: 3,
        gain_num_chroma: 1,
        gain_den: 2,
        dc_offset_luma: -11,
    };
    let out = orient_tone_requantize(&c, O::Rot90, &tone, &q, &q2).unwrap();
    for b in 0..c.blocks.len() {
        for f in 0..64 {
            let (sb, sf, sign) = orient_tone_source_map(&c, O::Rot90, b, f).unwrap();
            let step = i64::from(tone.gain_den) * i64::from(q2.for_block(b % 6)[f]);
            let gain = if b % 6 < 4 {
                tone.gain_num_luma
            } else {
                tone.gain_num_chroma
            };
            let offset = if b % 6 < 4 && f == 0 {
                8 * i64::from(tone.gain_den) * i64::from(tone.dc_offset_luma)
            } else {
                0
            };
            let rhs = i64::from(gain)
                * i64::from(sign)
                * i64::from(q.for_block(b % 6)[sf])
                * i64::from(c.blocks[sb][sf])
                + offset;
            let rem = out.remainders[b][f] as i64;
            assert!(rem >= 0 && rem < step);
            assert_eq!(
                step * i64::from(out.coeffs.blocks[b][f]) + rem - step / 2,
                rhs
            );
        }
    }
}
#[test]
fn block_maps_invert_and_match_source_map() {
    for (w, h) in [(32, 16), (48, 32), (80, 48)] {
        let c = sample(w, h);
        let (mc, mr) = (c.mcu_cols, c.mcu_rows);
        for o in ORIENTATIONS {
            assert_eq!(o.inverse(), inverse(o));
            let (oc, or) = o.out_dims(mc, mr);
            let mut seen = vec![false; c.blocks.len()];
            for b in 0..c.blocks.len() {
                let s = o.source_block(mc, mr, b);
                assert_eq!(s % 6 >= 4, b % 6 >= 4, "component class is preserved");
                assert!(!seen[s]);
                seen[s] = true;
                assert_eq!(o.inverse().source_block(oc, or, s), b);
                for f in 0..64 {
                    let (sf, sign) = o.source_freq(f);
                    assert_eq!(orient_tone_source_map(&c, o, b, f).unwrap(), (s, sf, sign));
                    assert_eq!(o.source_freq(sf).0, f, "frequency map is an involution");
                }
            }
        }
    }
}
