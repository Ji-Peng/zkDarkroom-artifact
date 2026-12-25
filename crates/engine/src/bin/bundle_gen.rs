//! Generate a deterministic serialized chain bundle for verifier measurements.

#[path = "common/zkdb.rs"]
mod zkdb;
#[path = "common/orient_args.rs"]
mod orient_args;

use zkd_dng_core::{CfaPhase, CropRect, DevDescriptor, RedactionBox, SiteKind, ToneParams, TonePoint, TONE_POINT_MAX};
use zkd_engine::bayer_signer::{BayerCaptureMeta, CfaPhase as CameraCfaPhase};
use zkd_engine::dct_proof::DctDesc;
use zkd_engine::hop2::Hop2Desc;
use zkd_engine::hop2_div::Hop2DivDesc;
use zkd_engine::hop3_proof::Hop3SelDesc;
use zkd_engine::multihop::{prove_chain, ChainDescs, ChainHop2Desc, ChainHop3Desc, ChainProfiles, ChainSecrets};
use zkd_jpeg_core::{McuRect, QuantTables};

fn dev_desc(w: usize, h: usize, redactions: Vec<RedactionBox>) -> DevDescriptor {
    let cfa = CfaPhase::Rggb;
    let mut wb_gains = [256u32; 4];
    for (pos, g) in wb_gains.iter_mut().enumerate() {
        *g = match cfa.site_at_pos(pos) {
            SiteKind::R => 525,
            SiteKind::Gr | SiteKind::Gb => 256,
            SiteKind::B => 397,
        };
    }
    let h16 = h / 16 * 16;
    DevDescriptor {
        cfa,
        bits: 14,
        black: [512, 513, 512, 511],
        white: 16_383,
        wb_gains,
        wb_shift: 8,
        color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
        matrix_shift: 10,
        kernel_shift: zkd_dng_core::DEFAULT_KERNEL_SHIFT,
        crop: (h16 != h || !w.is_multiple_of(16)).then_some(CropRect { x: 0, y: 0, width: w / 16 * 16, height: h16 }),
        redactions,
        tone: ToneParams {
            exposure_ev_hundredths: 35,
            curve: vec![
                TonePoint { x: 0, y: 0 },
                TonePoint { x: 1_500, y: 1_250 },
                TonePoint { x: 5_000, y: 5_000 },
                TonePoint { x: 8_500, y: 8_850 },
                TonePoint { x: TONE_POINT_MAX, y: TONE_POINT_MAX },
            ],
        },
        output_bits: 8,
    }
}


fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: bundle_gen OUTPUT [WIDTH HEIGHT] [zkdb=path] [hop1_box=x,y,w,h] [hop2=crop|redact|requant|downscale|orient] [crop=mx,my,mw,mh] [hop3=sel|requant|downscale|orient] [orient=rot90] [tone=num_y,num_c,den,offset] [q=75] [jl=dense|ring] [shared=0] [meta=file]");
        std::process::exit(2);
    }
    let positional: Vec<_> = args.iter().skip(2).filter(|s| !s.contains('=')).collect();
    assert!(positional.is_empty() || positional.len() == 2, "supply both width and height");
    let arg = |key: &str| args.iter().skip(2).find_map(|s| s.split_once('=').filter(|(k, _)| *k == key).map(|(_, v)| v));
    let input = arg("zkdb").map(|path| zkdb::Input::read(path).expect("read zkdb input"));
    let w = input.as_ref().map_or_else(|| positional.first().map_or(64, |s| s.parse().expect("width")), |i| i.frame.width as usize);
    let h = input.as_ref().map_or_else(|| positional.get(1).map_or(48, |s| s.parse().expect("height")), |i| i.frame.height as usize);
    let hop2_edit = arg("hop2").unwrap_or("crop");
    let hop3_edit = arg("hop3").unwrap_or("sel");
    let q: u8 = arg("q").unwrap_or("75").parse().expect("quality");
    let target = QuantTables::from_quality(q).expect("quality must be in 1..=100");
    assert!(w >= 32 && h >= 32 && w.is_multiple_of(2) && h.is_multiple_of(2), "dimensions must be even and at least 32");
    let (w1, h1) = (w / 16 * 16, h / 16 * 16);
    // Hop 2 rectangle in MCUs: the shared crop geometry at 12 and 30 MP, else the frame less one MCU.
    let crop: Vec<usize> = match arg("crop") {
        Some(c) => c.split(',').map(|x| x.parse().expect("numeric crop coordinate")).collect(),
        None if w == 4000 => vec![62, 47, 125, 94],
        None if w == 6000 => vec![93, 78, 188, 157],
        None => vec![0, 0, w1 / 16 - 1, h1 / 16 - 1],
    };
    let redactions = arg("hop1_box").map(|value| {
        let c: Vec<usize> = value.split(',').map(|v| v.parse().expect("numeric hop1_box coordinate")).collect();
        let [x, y, width, height]: [usize; 4] = c.try_into().expect("hop1_box must be x,y,w,h");
        vec![RedactionBox { x, y, width, height, fill: [128; 3] }]
    }).unwrap_or_default();
    let q75 = QuantTables::from_quality(75).unwrap();
    let rect = McuRect::new(crop[0], crop[1], crop[2], crop[3]);
    let hop2 = match hop2_edit {
        "crop" => ChainHop2Desc::Selection(Hop2Desc::Crop { in_width: w1, in_height: h1, rect }),
        "redact" => ChainHop2Desc::Selection(Hop2Desc::Redact { width: w1, height: h1, boxes: vec![rect] }),
        "requant" => ChainHop2Desc::Division(Hop2DivDesc::Requantize { width: w1, height: h1, q_in: q75.clone(), q_out: target.clone() }),
        "downscale" => ChainHop2Desc::Division(Hop2DivDesc::Downscale2x { in_width: w1, in_height: h1, scale_shift: zkd_jpeg_core::DEFAULT_SCALE_SHIFT, q_in: q75.clone(), q_out: q75.clone() }),
        "orient" => ChainHop2Desc::Division(orient_args::orient_desc(w1, h1, arg("orient"), arg("tone"), &q75, &target)),
        _ => panic!("unsupported hop2 edit"),
    };
    if let ChainHop2Desc::Selection(d) = &hop2 { d.validate().expect("Hop 2 edit geometry is incompatible with the input frame"); }
    let (w2, h2) = hop2.out_dims();
    let q2 = match &hop2 { ChainHop2Desc::Selection(_) => q75.clone(), ChainHop2Desc::Division(d) => d.q_out().clone() };
    let hop3 = match hop3_edit {
        "sel" => ChainHop3Desc::Selection(Hop3SelDesc::Identity { width: w2, height: h2, qtables: q2 }),
        "requant" => ChainHop3Desc::Division(Hop2DivDesc::Requantize { width: w2, height: h2, q_in: q2, q_out: target }),
        "downscale" => ChainHop3Desc::Division(Hop2DivDesc::Downscale2x { in_width: w2, in_height: h2, scale_shift: zkd_jpeg_core::DEFAULT_SCALE_SHIFT, q_in: q2.clone(), q_out: q2 }),
        "orient" => ChainHop3Desc::Division(orient_args::orient_desc(w2, h2, arg("orient"), arg("tone"), &q2, &target)),
        _ => panic!("unsupported hop3 edit"),
    };
    let mut develop = dev_desc(w, h, redactions);
    if let Some(input) = &input { input.apply(&mut develop).expect("zkdb descriptor metadata"); }
    let descs = ChainDescs { develop, dct: DctDesc::from_quality(w1, h1, 75).unwrap(), hop2, hop3 };
    println!("edits hop1_box={:?} hop2={hop2_edit} rect={rect:?} hop3={hop3_edit} q={q}", descs.develop.redactions);
    zkd_engine::fold::set_ring_jl_first_fold(arg("jl") == Some("ring"));
    zkd_engine::fold::set_jl_tower(!matches!(arg("jl"), Some("dense") | Some("ring")));
    zkd_engine::rel::set_shared_matrices(arg("shared") != Some("0"));
    let profiles = ChainProfiles::derive(w, h, &descs).expect("chain profiles");
    let mut x = 0x9E37_79B9u64;
    let synthetic: Vec<u16> = input.as_ref().map_or_else(|| (0..w * h).map(|_| {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        (x % 16_384) as u16
    }).collect(), |_| Vec::new());
    let samples = input.as_ref().map_or(synthetic.as_slice(), |i| i.frame.data.as_slice());
    let secrets = ChainSecrets { samples, camera_meta: input.as_ref().map_or_else(|| BayerCaptureMeta { cfa: CameraCfaPhase::from_u8(descs.develop.cfa as u8).unwrap(), bits: descs.develop.bits, black: descs.develop.black, white: descs.develop.white, as_shot_neutral: [1.0; 3], color_matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] }, |i| i.meta.clone()), camera_key_seed: [0x5c; 32], seeds: [[0x11; 64], [0x33; 64], [0x44; 64]] };
    let metadata = arg("meta").map(|path| vec![zkd_jpeg_core::MetadataSegment { marker: 1, payload: std::fs::read(path).expect("read metadata") }]).unwrap_or_default();
    let threads: usize = arg("threads").unwrap_or("1").parse().expect("threads");
    let tweaks = zkd_engine::multihop::ProveTweaks { metadata, ..Default::default() };
    let (bundle, _) = prove_chain(&profiles, &descs, &secrets, &[7; 64], threads, tweaks).expect("chain prover");
    std::fs::write(&args[1], bundle.to_bytes().expect("encode bundle")).expect("write bundle");
    println!("wrote {}x{} bundle to {}", w, h, args[1]);
}
