use super::*;
use crate::develop::DevelopSc1;
use crate::greyhound::Params;
use crate::ring::D as RING_D;
use crate::sumcheck_ext::{mle_eval_field, Sc1Source};
use zkd_dng_core::{
    CfaPhase as Cfa, CropRect, DevDescriptor, RedactionBox, ToneParams, TonePoint, DEFAULT_KERNEL_SHIFT,
    TONE_POINT_MAX,
};

fn descriptor(cfa: Cfa) -> DevDescriptor {
    DevDescriptor {
        cfa,
        bits: 14,
        black: [512, 513, 512, 511],
        white: 16_383,
        wb_gains: [525, 256, 256, 397],
        wb_shift: 8,
        color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
        matrix_shift: 10,
        kernel_shift: DEFAULT_KERNEL_SHIFT,
        crop: None,
        redactions: Vec::new(),
        tone: ToneParams {
            exposure_ev_hundredths: 35,
            curve: vec![
                TonePoint { x: 0, y: 0 },
                TonePoint { x: 5_000, y: 5_000 },
                TonePoint { x: TONE_POINT_MAX, y: TONE_POINT_MAX },
            ],
        },
        output_bits: 8,
    }
}

fn rbox(x: usize, y: usize, width: usize, height: usize) -> RedactionBox {
    RedactionBox { x, y, width, height, fill: [0, 0, 0] }
}

struct Case {
    name: &'static str,
    op: DevelopOp,
    ell_v: usize,
    ell_w: usize,
}

fn case(
    name: &'static str,
    cfa: Cfa,
    (w, h): (usize, usize),
    crop: Option<(usize, usize, usize, usize)>,
    boxes: Vec<RedactionBox>,
    (m, r): (usize, usize),
) -> Case {
    let mut d = descriptor(cfa);
    d.crop = crop.map(|(x, y, width, height)| CropRect { x, y, width, height });
    d.redactions = boxes;
    let params = Params { kappa: 1, kappa2: 1, m, r, seed_a: 0, seed_b: 0, beta_sq: 0, linf_cap: 0 };
    let op = DevelopOp::new(&d, w, h, &params).unwrap();
    let ell_v = bits(RING_D * m * r);
    let ell_w = bits(op.output_len());
    Case { name, op, ell_v, ell_w }
}

fn cases() -> Vec<Case> {
    vec![
        case("64x48", Cfa::Rggb, (64, 48), None, vec![], (32, 3)),
        case(
            "80x64 boxes",
            Cfa::Grbg,
            (80, 64),
            None,
            vec![rbox(16, 16, 32, 16), rbox(5, 7, 30, 20)],
            (16, 23),
        ),
        case(
            "102x70 crop boxes",
            Cfa::Gbrg,
            (102, 70),
            Some((2, 4, 96, 64)),
            vec![rbox(3, 5, 40, 30), rbox(20, 20, 50, 44), rbox(0, 0, 16, 16)],
            (32, 7),
        ),
        case("96x66 border crop", Cfa::Bggr, (96, 66), Some((0, 2, 96, 64)), vec![], (8, 25)),
        case("112x80 interior crop", Cfa::Rggb, (112, 80), Some((16, 16, 80, 48)), vec![rbox(16, 16, 32, 16)], (32, 9)),
        case("112x80 fully redacted", Cfa::Rggb, (112, 80), Some((16, 16, 80, 48)), vec![rbox(0, 0, 80, 48)], (32, 9)),
        case("16x16 one MCU", Cfa::Rggb, (16, 16), None, vec![], (2, 4)),
    ]
}

fn rand_vec(tag: &[u8], n: usize) -> Vec<Fq4> {
    let mut tr = Transcript::new(b"scq-test");
    tr.absorb_bytes(b"tag", tag);
    tr.challenge_vec_fq4(b"r", n)
}

/// `SC1` snapshot through the streaming source (zero limbs; only the weights matter).
fn snapshot(c: &Case, rho: &[Fq4], sigma: &[Fq4], a: usize) -> Vec<Fq4> {
    let f = vec![[0u8; RING_D]; c.op.m_v * c.op.r_v];
    let mut src = DevelopSc1::new(&c.op, &f, rho, c.ell_v, 2).with_snapshot(a);
    for &r in &sigma[..=a] {
        let _ = src.round_poly();
        src.bind(r);
    }
    src.take_snapshot()
}

/// Dense `L sum_y eq(rho, y) sum_taps k eq(r_fy, fy) eq(r_fx, fx)` over unredacted outputs.
fn dense_frame_claim(op: &DevelopOp, rho: &[Fq4], r_fy: &[Fq4], r_fx: &[Fq4], l: Fq4) -> Fq4 {
    let er = eq_table_ext(rho);
    let (ey, ex) = (eq_table_ext(r_fy), eq_table_ext(r_fx));
    let mut acc = Fq4::ZERO;
    for oy in 0..op.out_h {
        for ox in 0..op.out_w {
            if op.box_at(ox, oy).is_some() {
                continue;
            }
            let p = CfaPhase::pos(op.crop_y + oy, op.crop_x + ox);
            for ch in 0..3 {
                let e = er[op.out_index(ox, oy, ch)];
                for tr in 0..5 {
                    for tc in 0..5 {
                        let k = op.kernels.taps[p][ch][5 * tr + tc];
                        if k == 0 {
                            continue;
                        }
                        let fy = reflect_101((op.crop_y + oy + tr) as isize - 2, op.frame_h);
                        let fx = reflect_101((op.crop_x + ox + tc) as isize - 2, op.frame_w);
                        acc = acc.add(e.mul(ey[fy]).mul(ex[fx]).mul_f(i64_to_f(k)));
                    }
                }
            }
        }
    }
    l.mul(acc)
}

#[test]
fn evaluators_match_tables() {
    for c in cases() {
        let op = &c.op;
        let g = ScqGeom::new(op, c.ell_v, c.ell_w).expect(c.name);
        let sigma = rand_vec(c.name.as_bytes(), c.ell_v);
        let rho = rand_vec(b"rho", c.ell_w);
        // SC_s weight.
        let r_x = rand_vec(b"rx", g.ell_x);
        let b = ring_weight_table(op, &g, &sigma);
        assert_eq!(ring_weight_eval(op, &g, &sigma, &r_x), mle_eval_field(&b, &r_x), "{}", c.name);
        // SC_f map.
        let r_f = rand_vec(b"rf", g.ell_fxh + g.ell_fy);
        let i = raster_map_table(op, &g, &r_x);
        let (r_fxh, r_fy) = r_f.split_at(g.ell_fxh);
        assert_eq!(raster_map_eval(op, &g, &r_x, r_fxh, r_fy), mle_eval_field(&i, &r_f), "{}", c.name);
        // SC_m index map and tap tables.
        let r_m = rand_vec(b"rm", g.ell_m);
        let (rho_lo, rho_hi) = rho.split_at(MCU_LO_BITS);
        let ps: Vec<Vec<Fq4>> = (0..3).map(|u| mcu_index_table(&g, rho_hi, u)).collect();
        for (u, p) in ps.iter().enumerate() {
            assert_eq!(mcu_index_eval(&r_m, rho_hi, u), mle_eval_field(p, &r_m), "{} u={u}", c.name);
        }
        let (r_fy, r_fx) = frame_point(&g, &sigma, &r_f);
        let fw = FrameWeights::new(&r_fy, &r_fx);
        let l = limb_factor(sigma[0]);
        let q = mcu_tap_tables(op, &g, rho_lo, &r_fy, &fw, l, 3);
        let phat: [Fq4; 3] = rand_vec(b"phat", 3).try_into().unwrap();
        let want = (0..3).fold(Fq4::ZERO, |s, u| s.add(phat[u].mul(mle_eval_field(&q[u], &r_m))));
        assert_eq!(mcu_tap_eval(op, &g, rho_lo, phat, &r_fy, &r_fx, &r_m, l), want, "{}", c.name);
        // The MCU decomposition sums to the dense frame claim.
        let sum = (0..3).fold(Fq4::ZERO, |s, u| {
            ps[u].iter().zip(&q[u]).fold(s, |s, (a, b)| s.add(a.mul(*b)))
        });
        assert_eq!(sum, dense_frame_claim(op, &rho, &r_fy, &r_fx, l), "{}", c.name);
    }
}

#[test]
fn raster_table_matches_sample_weights() {
    for c in cases() {
        let op = &c.op;
        let g = ScqGeom::new(op, c.ell_v, c.ell_w).unwrap();
        let sigma = rand_vec(c.name.as_bytes(), c.ell_v);
        let rho = rand_vec(b"rho", c.ell_w);
        let snap = snapshot(&c, &rho, &sigma, g.a);
        let a_tab = raster_table(op, &g, &snap);
        // Reference from the per-sample weights in raster order.
        let qs = op.build_q_samples(&rho, 1);
        let l = limb_factor(sigma[0]);
        let ep = eq_table_ext(&sigma[1..1 + g.a]);
        for (x, &v) in a_tab.iter().enumerate() {
            let mut want = Fq4::ZERO;
            for (i, &e) in ep.iter().enumerate() {
                let s = (x << g.a) + i;
                if s < op.frame_w * op.frame_h {
                    let (ring, k) = op.sample_ring_pos(s);
                    want = want.add(e.mul(qs[ring * 32 + k / 2]));
                }
            }
            assert_eq!(v, l.mul(want), "{} x={x}", c.name);
        }
    }
}

#[test]
fn delegated_q_matches_direct_and_rejects_tampering() {
    for c in cases() {
        let op = &c.op;
        let g = ScqGeom::new(op, c.ell_v, c.ell_w).unwrap();
        let sigma = rand_vec(c.name.as_bytes(), c.ell_v);
        let rho = rand_vec(b"rho", c.ell_w);
        let snap = snapshot(&c, &rho, &sigma, g.a);
        let mut tp = Transcript::new(b"scq");
        let proof = prove(op, &g, &rho, &sigma, &snap, &mut tp, 3);
        assert_eq!(proof.serialized_bytes(), g.proof_bytes());
        let direct = op.eval_q_and_offset(&rho, &sigma, 2).0;
        assert_eq!(proof.q_val, direct, "{}", c.name);
        let mut tv = Transcript::new(b"scq");
        assert_eq!(verify(op, &g, &rho, &sigma, &proof, &mut tv), Some(direct), "{}", c.name);
        // Same transcript state afterwards.
        assert_eq!(tp.challenge_fq4(b"next"), tv.challenge_fq4(b"next"));

        let delta = Fq4::ONE;
        let mut tampered = Vec::new();
        let mut p = proof.clone();
        p.q_val = p.q_val.add(delta);
        tampered.push(p);
        let mut p = proof.clone();
        p.a_val = p.a_val.add(delta);
        tampered.push(p);
        let mut p = proof.clone();
        p.f_val = p.f_val.add(delta);
        tampered.push(p);
        for which in 0..3 {
            let mut p = proof.clone();
            let rounds = match which {
                0 => &mut p.rounds_s,
                1 => &mut p.rounds_f,
                _ => &mut p.rounds_m,
            };
            if let Some(r) = rounds.last_mut() {
                r[1] = r[1].add(delta);
                tampered.push(p);
            }
        }
        let mut p = proof.clone();
        p.rounds_s.pop();
        tampered.push(p);
        for p in &tampered {
            let mut tv = Transcript::new(b"scq");
            assert_eq!(verify(op, &g, &rho, &sigma, p, &mut tv), None, "{}", c.name);
        }
        // Another point is another statement (unless every output is redacted and q = 0).
        if direct.is_zero() {
            continue;
        }
        let mut sigma2 = sigma.clone();
        sigma2[3] = sigma2[3].add(delta);
        let mut tv = Transcript::new(b"scq");
        assert_eq!(verify(op, &g, &rho, &sigma2, &proof, &mut tv), None, "{}", c.name);
    }
}

#[test]
fn geometry_requires_whole_mcus() {
    let c = case("72x48", Cfa::Rggb, (72, 48), Some((0, 0, 72, 48)), vec![], (32, 4));
    assert!(ScqGeom::new(&c.op, c.ell_v, c.ell_w).is_none());
}
