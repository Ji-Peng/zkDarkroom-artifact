use zkd_engine::hop2_div::Hop2DivDesc;
use zkd_jpeg_core::{LinearTone, Orientation, QuantTables};

/// Parse an orientation name: `identity`, `fliph`, `flipv`, `rot180`, `transpose`, `rot90`,
/// `rot270` or `transverse`.
pub fn parse_orientation(name: &str) -> Orientation {
    match name {
        "identity" => Orientation::Identity,
        "fliph" => Orientation::FlipH,
        "flipv" => Orientation::FlipV,
        "rot180" => Orientation::Rot180,
        "transpose" => Orientation::Transpose,
        "rot90" => Orientation::Rot90,
        "rot270" => Orientation::Rot270,
        "transverse" => Orientation::Transverse,
        _ => panic!("unsupported orientation: {name}"),
    }
}

/// Parse `num_y,num_c,den,offset` (luma gain numerator, chroma gain numerator, shared
/// denominator, luma offset in pixel levels).
pub fn parse_tone(value: &str) -> LinearTone {
    let v: Vec<i64> = value.split(',').map(|x| x.parse().expect("numeric tone parameter")).collect();
    let [num_y, num_c, den, offset]: [i64; 4] = v.try_into().expect("tone must be num_y,num_c,den,offset");
    let tone = LinearTone {
        gain_num_luma: u32::try_from(num_y).expect("luma gain numerator"),
        gain_num_chroma: u32::try_from(num_c).expect("chroma gain numerator"),
        gain_den: u32::try_from(den).expect("gain denominator"),
        dc_offset_luma: i32::try_from(offset).expect("luma offset"),
    };
    tone.validate().expect("tone parameters out of range");
    tone
}

/// Orientation, tone and requantization of a `w x h` input: the output tables are `target`
/// transposed with the axes, so `target = q_in` with the identity tone is lossless.
pub fn orient_desc(w: usize, h: usize, orient: Option<&str>, tone: Option<&str>, q_in: &QuantTables, target: &QuantTables) -> Hop2DivDesc {
    let orient = parse_orientation(orient.unwrap_or("rot90"));
    let tone = tone.map_or_else(LinearTone::identity, parse_tone);
    Hop2DivDesc::OrientTone { in_width: w, in_height: h, orient, tone, q_in: q_in.clone(), q_out: target.oriented(orient) }
}
