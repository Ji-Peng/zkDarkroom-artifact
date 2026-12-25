//! Standalone lattice polynomial-commitment microbenchmark for the zkDarkroom engine.
//!
//! Commits to `N = 2^log2_n` random bytes under the production two-level Ajtai commitment,
//! reduces one multilinear evaluation claim over `F_{q^4}` to the Level-0 structured linear
//! relation, runs the recursive folding schedule and terminal opening, and verifies the proof.
//!
//! Modes:
//! - `--zk 0`: non-ZK unblinded two-level commitment, Level-0 relation, and simultaneous terminal.
//! - `--zk 1`: production ZK blinded commitments, constant-term evaluation check, HVZK folding,
//!   and amortized Rej_1 terminal.
//!
//! Usage:
//!   pcs_bench [--log2-n 20] [--zk 0|1] [--threads 1] [--vthreads 1] [--seed 1]
//!             [--negative-check] [--isa native] [--cores 1] [--rep 1] [--src-version local]

use std::time::Instant;

use zkd_engine::bridge::{check_constant_term_fq4, conjugate_fq4, pack_pixels, Rq4};
use zkd_engine::challenge::Challenge;
use zkd_engine::codec::{pack_fq4, pack_rq_slice};
use zkd_engine::compress::{
    build_root_witness_crop, center_u8_digits, combine_outer_w_evals,
    commit_camera_for_profile_with_seed_and_threads, commit_w_hat_par,
    compile_root_relation_crop_with_threads, compile_root_relation_edit_zk_with_threads,
    decompose_w_evals_balanced, split_z_vec, CropRootConfig, ZkEditRootLayout,
};
use zkd_engine::decomp;
use zkd_engine::e2e::eval_mle_u8_par;
use zkd_engine::fext::Fq4;
use zkd_engine::field::{F, P};
use zkd_engine::fold::{
    prove_folds_with_threads, prove_folds_zk_with_threads, prove_terminal_with_threads,
    set_jl_tower, set_ring_jl_first_fold, set_shared_rows, set_verifier_ntt_agg,
    verify_folds_with_threads, verify_folds_zk_with_threads, verify_terminal_with_threads,
    ZkNormMaskOpening,
};
use zkd_engine::jl::BimodalJlParams;
use zkd_engine::mac16::{forward_i16_slice_par, RqNttAcc};
use zkd_engine::pool::{par_chunks_mut, par_map, split_len};
use zkd_engine::prg::Aes128Key;
use zkd_engine::profile::{estimate_msis_core_svp, msis_modulus_log2, EditKind, EditProfile};
use zkd_engine::profile_builder::{
    build_edit_profile, camera_layout_for_input, derive_design, derived_camera_profile,
    msis_gate_failures,
};
use zkd_engine::rel::{is_canonical_rq, pack_fq4_scalars, set_shared_matrices};
use zkd_engine::ring::{Rq, D};
use zkd_engine::sumcheck_ext::{
    build_norm_slack_ring_i16, eq_table_ext, sample_fq4_from_rng, Transcript,
};
use zkd_engine::xof::Shake256;
use zkd_engine::zk::{self, Shake256Rng, ZkRng};

const PCS_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-pcs-eval-bench-v1";
const BYTE_LOG_BASE: u32 = 8;
const BYTE_DIGITS: usize = 8;

struct Args {
    log2_n: u32,
    zk: bool,
    threads: usize,
    vthreads: usize,
    seed: u64,
    negative_check: bool,
    params_only: bool,
    isa: String,
    cores: usize,
    rep: usize,
    src_version: String,
}

fn parse_args() -> Args {
    let mut a = Args {
        log2_n: 20,
        zk: false,
        threads: 1,
        vthreads: 1,
        seed: 1,
        negative_check: false,
        params_only: false,
        isa: "native".to_string(),
        cores: 1,
        rep: 1,
        src_version: "local".to_string(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let (key, val_opt) = match arg.split_once('=') {
            Some((k, v)) => (k.to_string(), Some(v.to_string())),
            None => (arg, None),
        };
        let next_val = |it: &mut std::iter::Skip<std::env::Args>, flag: &str| -> String {
            val_opt
                .clone()
                .or_else(|| it.next())
                .unwrap_or_else(|| panic!("missing value for {flag}"))
        };
        match key.as_str() {
            "--log2-n" | "log2_n" => a.log2_n = next_val(&mut it, "--log2-n").parse().expect("log2-n"),
            "--zk" | "zk" => {
                let v = next_val(&mut it, "--zk");
                a.zk = match v.as_str() {
                    "0" | "false" => false,
                    "1" | "true" => true,
                    _ => panic!("invalid --zk value: {v} (expected 0 or 1)"),
                };
            }
            "--threads" | "threads" => {
                a.threads = next_val(&mut it, "--threads").parse::<usize>().expect("threads").max(1);
            }
            "--vthreads" | "vthreads" => {
                a.vthreads = next_val(&mut it, "--vthreads").parse::<usize>().expect("vthreads").max(1);
            }
            "--seed" | "seed" => a.seed = next_val(&mut it, "--seed").parse().expect("seed"),
            "--negative-check" | "negative_check" => {
                a.negative_check = val_opt.as_deref() != Some("0");
            }
            "--params-only" | "params_only" => {
                a.params_only = val_opt.as_deref() != Some("0");
            }
            "--isa" | "isa" => a.isa = next_val(&mut it, "--isa"),
            "--cores" | "cores" => a.cores = next_val(&mut it, "--cores").parse().expect("cores"),
            "--rep" | "rep" => a.rep = next_val(&mut it, "--rep").parse().expect("rep"),
            "--src-version" | "src_version" => a.src_version = next_val(&mut it, "--src-version"),
            "--help" | "-h" => {
                eprintln!(
                    "Usage: pcs_bench [--log2-n 20] [--zk 0|1] [--threads 1] [--vthreads 1] [--seed 1] [--negative-check]"
                );
                std::process::exit(0);
            }
            other => panic!("unknown argument: {other}"),
        }
    }
    assert!(
        (12..=30).contains(&a.log2_n),
        "log2-n={} out of supported range [12, 30]",
        a.log2_n
    );
    a
}

fn vm_hwm_kib() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(kb) = tok.parse::<u64>() {
                    return kb;
                }
            }
        }
    }
    0
}

fn absorb_rq_slice_labeled(tr: &mut Transcript, label: &[u8], elts: &[Rq]) {
    let mut buf = Vec::with_capacity(elts.len() * D * 8);
    pack_rq_slice(elts, &mut buf);
    tr.absorb_bytes(label, &buf);
}

fn absorb_rq4_labeled(tr: &mut Transcript, label: &[u8], y: &Rq4) {
    absorb_rq_slice_labeled(tr, label, &y.c);
}

fn init_pcs_transcript(
    zk: bool,
    log2_n: u32,
    camera_digest: &[u8; 32],
    u_v: &[Rq],
    rho: &[Fq4],
    y_claim: Fq4,
) -> Transcript {
    let mut tr = Transcript::new(PCS_TRANSCRIPT_DOMAIN);
    tr.absorb_u64(b"zk", u64::from(zk));
    tr.absorb_u64(b"log2_n", u64::from(log2_n));
    tr.absorb_bytes(b"cam_digest", camera_digest);
    absorb_rq_slice_labeled(&mut tr, b"u_v", u_v);
    let mut rho_bytes = Vec::with_capacity(rho.len() * 32);
    for &r in rho {
        pack_fq4(r, &mut rho_bytes);
    }
    tr.absorb_bytes(b"rho", &rho_bytes);
    let mut y_bytes = Vec::with_capacity(32);
    pack_fq4(y_claim, &mut y_bytes);
    tr.absorb_bytes(b"y_claim", &y_bytes);
    tr
}

fn squeeze_stage1_challenges(tr: &mut Transcript, count: usize) -> Vec<Challenge> {
    tr.absorb_bytes(b"stage1_c_v", b"draw");
    tr.absorb_u64(b"count", count as u64);
    let mut xof = tr.clone_xof();
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let c = Challenge::sample_lane_from_xof(&mut xof);
        let mut bytes = [0u8; D];
        for k in 0..D {
            bytes[k] = c.0[k] as u8;
        }
        tr.absorb_raw(&bytes);
        out.push(c);
    }
    out
}

/// Parallel direct evaluation of the four base-ring chunk inner products
/// `w_evals[s][i] = <f_i, bins[s]>` exploiting `bins[s][j] = comp_s(e_in[j] * g(X))`.
fn stage1_w_evals_par(
    rho: &[Fq4],
    f: &[[u8; D]],
    m: usize,
    r: usize,
    threads: usize,
) -> (Vec<Fq4>, [Vec<Rq>; 4]) {
    let ell_m = m.trailing_zeros() as usize;
    let e_coeff_vec = eq_table_ext(&rho[0..6]);
    let mut e_coeff = [Fq4::ZERO; D];
    e_coeff.copy_from_slice(&e_coeff_vec);
    let g = conjugate_fq4(&e_coeff);
    let e_in = eq_table_ext(&rho[6..6 + ell_m]);
    let bout = eq_table_ext(&rho[6 + ell_m..])[0..r].to_vec();

    // Compute per-chunk `w_i = g(X) * h_i(X)` in `F_{q^4}[X]/(X^D + 1)` where
    // `h_i(X) = sum_{j=0}^{m-1} e_in[j] * f_{i,j}(X)`.
    let per_chunk: Vec<[Rq; 4]> = par_map(threads, r, |i| {
        let f_i = &f[i * m..(i + 1) * m];
        let mut h_acc = [[0u128; 4]; D];
        for (j, poly) in f_i.iter().enumerate() {
            let ec = e_in[j].to_base_coeffs();
            let e0 = ec[0].0 as u128;
            let e1 = ec[1].0 as u128;
            let e2 = ec[2].0 as u128;
            let e3 = ec[3].0 as u128;
            for k in 0..D {
                let b = poly[k] as u128;
                if b != 0 {
                    h_acc[k][0] += b * e0;
                    h_acc[k][1] += b * e1;
                    h_acc[k][2] += b * e2;
                    h_acc[k][3] += b * e3;
                }
            }
        }
        let mut h = [Fq4::ZERO; D];
        for k in 0..D {
            h[k] = Fq4::from_base_coeffs(
                F((h_acc[k][0] % (P as u128)) as u64),
                F((h_acc[k][1] % (P as u128)) as u64),
                F((h_acc[k][2] % (P as u128)) as u64),
                F((h_acc[k][3] % (P as u128)) as u64),
            );
        }
        // Single negacyclic product `g * h` in `F_{q^4}[X]/(X^D + 1)` (`D = 64`).
        let mut prod = [Fq4::ZERO; D];
        for a in 0..D {
            let ga = g[a];
            if ga == Fq4::ZERO {
                continue;
            }
            for b in 0..D {
                let t = ga.mul(h[b]);
                let idx = a + b;
                if idx < D {
                    prod[idx] = prod[idx].add(t);
                } else {
                    prod[idx - D] = prod[idx - D].sub(t);
                }
            }
        }
        let mut out = [[F::ZERO; D]; 4];
        for k in 0..D {
            let c = prod[k].to_base_coeffs();
            out[0][k] = c[0];
            out[1][k] = c[1];
            out[2][k] = c[2];
            out[3][k] = c[3];
        }
        [Rq(out[0]), Rq(out[1]), Rq(out[2]), Rq(out[3])]
    });

    let mut w0 = Vec::with_capacity(r);
    let mut w1 = Vec::with_capacity(r);
    let mut w2 = Vec::with_capacity(r);
    let mut w3 = Vec::with_capacity(r);
    for chunk in per_chunk {
        w0.push(chunk[0]);
        w1.push(chunk[1]);
        w2.push(chunk[2]);
        w3.push(chunk[3]);
    }
    (bout, [w0, w1, w2, w3])
}

/// Parallel Stage-1 response folding `z[j] = sum_{i=0}^{r-1} c_v[i] * (f[i*m + j] - 128*J)`.
fn stage1_fold_z_par(
    f: &[[u8; D]],
    c_v: &[Challenge],
    m: usize,
    r: usize,
    threads: usize,
) -> Vec<[i64; D]> {
    let mut z = vec![[0i64; D]; m];
    let chunk_len = split_len(m, threads).max(1);
    par_chunks_mut(threads, &mut z, chunk_len, |chunk_idx, z_chunk: &mut [[i64; D]]| {
        let j_start = chunk_idx * chunk_len;
        for i in 0..r {
            let f_i = &f[i * m + j_start..i * m + j_start + z_chunk.len()];
            let ci = &c_v[i];
            for (dst, elem) in z_chunk.iter_mut().zip(f_i.iter()) {
                ci.mac_signed_centered_u8_into(elem, dst);
            }
        }
    });
    z
}

/// Parallel NTT-domain matrix-vector commitment `A * v` for a 256-bit seed PRG matrix.
fn commit_i16_256_ntt_par(
    seed: &[u8; 32],
    rows: usize,
    v: &[[i16; D]],
    threads: usize,
) -> Vec<Rq> {
    let v_ntt = forward_i16_slice_par(v, threads);
    let key = Aes128Key::from_seed_256_ntt(seed);
    par_map(threads, rows, |row| {
        let mut acc = RqNttAcc::new();
        for (col, vn) in v_ntt.iter().enumerate() {
            let a_ntt = key.expand_rq_ntt(row, col);
            acc.mac(&a_ntt, vn);
        }
        acc.finish_rq()
    })
}

fn generate_witness_and_point(n_bytes: usize, log2_n: u32, seed: u64) -> (Vec<u8>, Vec<Fq4>) {
    let mut xof = Shake256::new();
    xof.absorb(b"zkdrk-pcs-bench-witness-v1");
    xof.absorb(&seed.to_le_bytes());
    xof.absorb(&log2_n.to_le_bytes());
    let mut f_bytes = vec![0u8; n_bytes];
    xof.squeeze(&mut f_bytes);

    let mut pt_seed = [0u8; zk::SECRET_SEED_BYTES];
    xof.squeeze(&mut pt_seed);
    let mut pt_rng = Shake256Rng::from_seed(b"zkdrk-pcs-bench-point-v1", &pt_seed);
    let rho: Vec<Fq4> = (0..log2_n as usize)
        .map(|_| sample_fq4_from_rng(&mut pt_rng))
        .collect();
    (f_bytes, rho)
}

fn min_core_svp(profile: &EditProfile) -> (usize, f64, f64) {
    let logq = msis_modulus_log2();
    let mut best_b = usize::MAX;
    let mut best_c = f64::INFINITY;
    let mut best_q = f64::INFINITY;
    for inst in profile.msis_instances() {
        let est = estimate_msis_core_svp(
            inst.rank,
            D,
            logq,
            inst.l2_radius.log2(),
            Some(inst.width),
        )
        .expect("MSIS Core-SVP estimate failed");
        if est.b < best_b {
            best_b = est.b;
            best_c = est.classical_bits;
            best_q = est.quantum_bits;
        }
    }
    (best_b, best_c, best_q)
}

fn digest_hex(bytes: &[u8]) -> String {
    let mut xof = Shake256::new();
    xof.absorb(b"zkdrk-pcs-bench-digest-v1");
    xof.absorb(bytes);
    let mut out = [0u8; 16];
    xof.squeeze(&mut out);
    let mut s = String::with_capacity(32);
    for b in out {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn main() {
    let args = parse_args();

    // Match production engine switches.
    set_ring_jl_first_fold(false);
    set_jl_tower(true);
    set_shared_matrices(true);
    set_shared_rows(true);
    set_verifier_ntt_agg(true);

    let n_bytes = 1usize << args.log2_n;
    let (m, r) = camera_layout_for_input(n_bytes)
        .unwrap_or_else(|| panic!("no canonical camera layout for N={n_bytes}"));
    assert_eq!(
        m * r * D,
        n_bytes,
        "layout m={m} r={r} does not match exact power-of-two N={n_bytes}"
    );

    let camera = derived_camera_profile(m, r, args.zk)
        .unwrap_or_else(|| panic!("failed to derive camera profile for m={m} r={r} zk={}", args.zk));
    let design = derive_design(&camera, EditKind::Crop, None)
        .unwrap_or_else(|| panic!("failed to derive profile design for m={m} r={r} zk={}", args.zk));
    let profile = build_edit_profile(&design)
        .unwrap_or_else(|| panic!("failed to build edit profile for m={m} r={r} zk={}", args.zk));

    let failures = msis_gate_failures(&profile);
    assert!(
        failures.is_empty(),
        "derived profile failed MSIS gate on {} instances",
        failures.len()
    );
    let (b_svp, classical_bits, quantum_bits) = min_core_svp(&profile);
    if args.params_only {
        println!(
            "PARAMS zk={} log2_n={} n={n_bytes} m={m} r={r} kappa={} kappa2={} kappa_dw={} split_base={} beta_0={} levels={} b_svp={b_svp} classical_bits={classical_bits:.1} quantum_bits={quantum_bits:.1}",
            u8::from(args.zk),
            args.log2_n,
            profile.camera.params.kappa,
            profile.camera.params.kappa2,
            profile.root_cfg.kappa_dw,
            profile.root_cfg.split_base_v,
            profile.root_cfg.beta_0,
            profile.schedule.levels.len(),
        );
        return;
    }

    let (f_bytes, rho) = generate_witness_and_point(n_bytes, args.log2_n, args.seed);
    let y_claim = eval_mle_u8_par(&f_bytes, &rho, args.threads);
    let f_packed = pack_pixels(&f_bytes, m, r);
    drop(f_bytes);

    let variant = if args.zk { "zk" } else { "plain" };

    // Deterministic RNG seed for ZK blinding and prover masks.
    let mut rng_seed = [0u8; zk::SECRET_SEED_BYTES];
    {
        let mut xof = Shake256::new();
        xof.absorb(b"zkdrk-pcs-bench-rng-v1");
        xof.absorb(&args.seed.to_le_bytes());
        xof.absorb(&args.log2_n.to_le_bytes());
        xof.squeeze(&mut rng_seed);
    }
    let mut prover_rng = Shake256Rng::from_seed(b"zkdrk-pcs-bench-prover-v1", &rng_seed);

    let cam_blind_seed = if args.zk {
        let mut s = [0u8; zk::SECRET_SEED_BYTES];
        prover_rng.fill_bytes(&mut s);
        Some(s)
    } else {
        None
    };

    // -------------------------------------------------------------------------
    // 1. COMMIT
    // -------------------------------------------------------------------------
    let commit_t0 = Instant::now();
    let (u_v, t_v) = commit_camera_for_profile_with_seed_and_threads(
        &profile.camera,
        &f_packed,
        cam_blind_seed.as_ref(),
        args.threads,
    );
    let commit_s = commit_t0.elapsed().as_secs_f64();
    let comm_bytes = u_v.len() * D * 8;

    // -------------------------------------------------------------------------
    // 2. PROVE & 3. VERIFY
    // -------------------------------------------------------------------------
    let (prove_s, verify_s, proof_bytes, digest) = if !args.zk {
        let pv = &profile.camera.params;
        let crop_cfg = CropRootConfig {
            kappa_dw: profile.root_cfg.kappa_dw,
            seed_dw: profile.root_cfg.seed_dw,
            split_base: profile.root_cfg.split_base_v,
            beta_0: profile.root_cfg.beta_0,
        };

        let prove_t0 = Instant::now();
        let mut tr = init_pcs_transcript(
            false,
            args.log2_n,
            &profile.camera.cam_seed,
            &u_v,
            &rho,
            y_claim,
        );
        let (bout, w_evals) = stage1_w_evals_par(&rho, &f_packed, pv.m, pv.r, args.threads);
        let y_v = combine_outer_w_evals(&bout, &w_evals);
        assert!(
            check_constant_term_fq4(&y_v, y_claim),
            "Stage-1 constant term mismatch against MLE evaluation"
        );
        let w_hat = decompose_w_evals_balanced(&w_evals).expect("w_evals decomposition failed");
        let v_w = commit_w_hat_par(crop_cfg.seed_dw, crop_cfg.kappa_dw, &w_hat, args.threads);

        absorb_rq_slice_labeled(&mut tr, b"stage1-v-w", &v_w);
        absorb_rq4_labeled(&mut tr, b"stage1-y-v", &y_v);
        let c_v = squeeze_stage1_challenges(&mut tr, pv.r);

        let z = stage1_fold_z_par(&f_packed, &c_v, pv.m, pv.r, args.threads);
        let witness = build_root_witness_crop(&t_v, &w_evals, &z, crop_cfg.split_base)
            .expect("root witness build failed");
        let rel0 = compile_root_relation_crop_with_threads(
            pv,
            &crop_cfg,
            &u_v,
            &v_w,
            &y_v,
            &rho,
            &c_v,
            args.threads,
        );
        let (fold_proofs, final_rel, final_y, _) =
            prove_folds_with_threads(&profile.schedule, &rel0, witness.y0, &mut tr, args.threads);
        let term_proof = prove_terminal_with_threads(
            &final_rel,
            &final_y,
            &profile.schedule.terminal,
            &mut tr,
            args.threads,
        );
        let prove_s = prove_t0.elapsed().as_secs_f64();

        // Exact proof size: header (v_w, y_v) + fold levels + simultaneous terminal.
        let header_bytes = v_w.len() * D * 8 + 4 * D * 8;
        let mut beta_cur = crop_cfg.beta_0;
        let mut folds_bytes = 0usize;
        for (lvl, fp) in profile.schedule.levels.iter().zip(fold_proofs.iter()) {
            folds_bytes += fp.serialized_bytes(beta_cur);
            beta_cur = lvl.beta_out;
        }
        let terminal_bytes = term_proof.serialized_bytes(&profile.schedule.terminal, beta_cur);
        let proof_bytes = header_bytes + folds_bytes + terminal_bytes;

        let mut dig_bytes = Vec::new();
        pack_rq_slice(&v_w, &mut dig_bytes);
        pack_rq_slice(&y_v.c, &mut dig_bytes);
        let digest = digest_hex(&dig_bytes);

        let verify_one = |claim: Fq4| -> bool {
            if !u_v.iter().all(is_canonical_rq)
                || !v_w.iter().all(is_canonical_rq)
                || !check_constant_term_fq4(&y_v, claim)
            {
                return false;
            }
            let mut tr_v = init_pcs_transcript(
                false,
                args.log2_n,
                &profile.camera.cam_seed,
                &u_v,
                &rho,
                claim,
            );
            absorb_rq_slice_labeled(&mut tr_v, b"stage1-v-w", &v_w);
            absorb_rq4_labeled(&mut tr_v, b"stage1-y-v", &y_v);
            let c_v_ver = squeeze_stage1_challenges(&mut tr_v, pv.r);
            let rel0_v = compile_root_relation_crop_with_threads(
                pv,
                &crop_cfg,
                &u_v,
                &v_w,
                &y_v,
                &rho,
                &c_v_ver,
                args.vthreads,
            );
            let Some((final_rel_v, _)) = verify_folds_with_threads(
                &profile.schedule,
                &rel0_v,
                &fold_proofs,
                &mut tr_v,
                args.vthreads,
            ) else {
                return false;
            };
            verify_terminal_with_threads(
                &final_rel_v,
                &profile.schedule.terminal,
                &term_proof,
                &mut tr_v,
                args.vthreads,
            )
        };

        let verify_t0 = Instant::now();
        let ok = verify_one(y_claim);
        let verify_s = verify_t0.elapsed().as_secs_f64();
        assert!(ok, "non-ZK PCS proof failed verification");

        if args.negative_check {
            assert!(
                !verify_one(y_claim.add(Fq4::ONE)),
                "non-ZK PCS verifier accepted tampered evaluation claim"
            );
        }

        (prove_s, verify_s, proof_bytes, digest)
    } else {
        let pv = &profile.camera.params;
        let zc = profile
            .root_cfg
            .zk_cfg
            .as_ref()
            .expect("ZK profile must define zk_cfg");
        let layout =
            ZkEditRootLayout::from_config(pv, None, 0, 0, &profile.root_cfg).expect("ZK root layout");
        let blind_seed = cam_blind_seed.as_ref().expect("cam_blind_seed");

        let prove_t0 = Instant::now();
        let mut tr = init_pcs_transcript(
            true,
            args.log2_n,
            &profile.camera.cam_seed,
            &u_v,
            &rho,
            y_claim,
        );

        // Sample Level-0 exact-norm mask opening committed in `u_alg`.
        let norm_opening0 = ZkNormMaskOpening::sample_uniform(&mut prover_rng, zc.ell_norm_0);
        let mut alg_scalars = Vec::with_capacity(layout.m_alg_rings * (D / 4));
        alg_scalars.resize(layout.sc1_mask_scalars, Fq4::ZERO);
        alg_scalars.extend_from_slice(&norm_opening0.to_scalars());
        debug_assert_eq!(alg_scalars.len(), layout.k_alg);
        while alg_scalars.len() < layout.m_alg_rings * (D / 4) {
            alg_scalars.push(sample_fq4_from_rng(&mut prover_rng));
        }
        let m_alg_rings = pack_fq4_scalars(&alg_scalars);
        let mut m_alg_hat = Vec::with_capacity(layout.m_alg_hat_len);
        for elem in &m_alg_rings {
            let digits = decomp::dig_balanced(elem, BYTE_LOG_BASE, BYTE_DIGITS);
            m_alg_hat.extend_from_slice(&digits);
        }
        let mut r_alg = zk::sample_crt_blinding_i16(&mut prover_rng, zc.blind_bits_alg, layout.m_alg_blind);
        let mut u_alg =
            commit_i16_256_ntt_par(&zc.seed_dalg_256, zc.kappa_alg, &m_alg_hat, args.threads);
        let u_alg_blind =
            commit_i16_256_ntt_par(&zc.seed_dalg_blind_256, zc.kappa_alg, &r_alg, args.threads);
        for (dst, b) in u_alg.iter_mut().zip(u_alg_blind.iter()) {
            *dst = dst.add(b);
        }
        absorb_rq_slice_labeled(&mut tr, b"zk-stage1-u-alg", &u_alg);

        // Stage-1 bridge partial evaluations & blinded commitment `v_w` (`y_v` omitted for ZK).
        let (_bout, w_evals) = stage1_w_evals_par(&rho, &f_packed, pv.m, pv.r, args.threads);
        let w_hat = decompose_w_evals_balanced(&w_evals).expect("w_evals decomposition failed");
        let mut r_vw = zk::sample_crt_blinding_i16(&mut prover_rng, zc.blind_bits_vw, layout.m_vw_blind);
        let mut v_w =
            commit_i16_256_ntt_par(&zc.seed_dw_256, profile.root_cfg.kappa_dw, &w_hat, args.threads);
        let v_w_blind = commit_i16_256_ntt_par(
            &zc.seed_dw_blind_256,
            profile.root_cfg.kappa_dw,
            &r_vw,
            args.threads,
        );
        for (dst, b) in v_w.iter_mut().zip(v_w_blind.iter()) {
            *dst = dst.add(b);
        }
        absorb_rq_slice_labeled(&mut tr, b"zk-stage1-v-w", &v_w);
        let c_v = squeeze_stage1_challenges(&mut tr, pv.r);

        let z = stage1_fold_z_par(&f_packed, &c_v, pv.m, pv.r, args.threads);
        let t_c = center_u8_digits(&t_v).expect("inner commitment centering failed");
        let (z0, z1) =
            split_z_vec(&z, profile.root_cfg.split_base_v).expect("Stage-1 response split failed");
        let mut r_cam = zk::sample_cam_blinding(blind_seed, layout.m_cam_blind);

        let mut y0 = Vec::with_capacity(layout.num_vars);
        y0.extend_from_slice(&t_c);
        y0.extend_from_slice(&w_hat);
        y0.extend_from_slice(&z0);
        y0.extend_from_slice(&z1);
        y0.extend_from_slice(&r_cam);
        y0.extend_from_slice(&r_vw);
        y0.extend_from_slice(&m_alg_hat);
        y0.extend_from_slice(&r_alg);
        zk::zeroize_i16_polys(&mut r_cam);
        zk::zeroize_i16_polys(&mut r_vw);
        zk::zeroize_i16_polys(&mut r_alg);
        assert_eq!(y0.len(), layout.x_slack_off, "ZK root witness offset mismatch");
        let x_slack_0 = build_norm_slack_ring_i16(&y0, profile.root_cfg.beta_0)
            .expect("ZK root norm slack exceeded beta_0");
        y0.push(x_slack_0);
        assert_eq!(y0.len(), layout.num_vars, "ZK root witness length mismatch");

        let (rel0, incoming_norm0) = compile_root_relation_edit_zk_with_threads(
            &profile.camera,
            &profile.root_cfg,
            &u_v,
            &u_alg,
            &v_w,
            &rho,
            Fq4::ONE,
            Fq4::ZERO,
            y_claim,
            &c_v,
            None,
            args.threads,
        );
        let zk_out = prove_folds_zk_with_threads(
            &profile.schedule,
            &rel0,
            y0,
            &incoming_norm0,
            norm_opening0,
            &mut tr,
            &mut prover_rng,
            args.threads,
        );
        let prove_s = prove_t0.elapsed().as_secs_f64();

        // Exact proof size: header (u_alg, v_w) + HVZK fold levels + amortized Rej_1 terminal.
        let header_bytes = (u_alg.len() + v_w.len()) * D * 8;
        let mut n_cur = layout.num_vars;
        let mut beta_cur = profile.root_cfg.beta_0;
        let mut folds_bytes = 0usize;
        for (lvl, fp) in profile.schedule.levels.iter().zip(zk_out.proofs.iter()) {
            let lcfg = lvl.zk_config.as_ref().expect("ZK level missing zk_config");
            let jl_params = lcfg.jl_params(beta_cur).expect("invalid ZK fold JL params");
            folds_bytes += fp.serialized_bytes(&jl_params);
            n_cur = lvl.next_witness_len(n_cur);
            beta_cur = lvl.beta_out;
        }
        let zk_term = profile
            .schedule
            .zk_terminal
            .as_ref()
            .expect("ZK schedule missing zk_terminal");
        let jl_term =
            BimodalJlParams::try_new(beta_cur, zk_term.jl_gamma_num, zk_term.jl_gamma_den)
                .expect("invalid ZK terminal JL params");
        let term_bounds = zk_term
            .checked_bounds(n_cur, beta_cur)
            .expect("invalid ZK terminal bounds");
        let terminal_bytes = zk_out.terminal_proof.serialized_bytes(&jl_term, &term_bounds);
        let proof_bytes = header_bytes + folds_bytes + terminal_bytes;

        let mut dig_bytes = Vec::new();
        pack_rq_slice(&u_alg, &mut dig_bytes);
        pack_rq_slice(&v_w, &mut dig_bytes);
        let digest = digest_hex(&dig_bytes);

        let verify_one = |claim: Fq4| -> bool {
            if !u_v.iter().all(is_canonical_rq)
                || !u_alg.iter().all(is_canonical_rq)
                || !v_w.iter().all(is_canonical_rq)
                || !claim.is_canonical()
            {
                return false;
            }
            let mut tr_v = init_pcs_transcript(
                true,
                args.log2_n,
                &profile.camera.cam_seed,
                &u_v,
                &rho,
                claim,
            );
            absorb_rq_slice_labeled(&mut tr_v, b"zk-stage1-u-alg", &u_alg);
            absorb_rq_slice_labeled(&mut tr_v, b"zk-stage1-v-w", &v_w);
            let c_v_ver = squeeze_stage1_challenges(&mut tr_v, pv.r);
            let (rel0_v, norm0_v) = compile_root_relation_edit_zk_with_threads(
                &profile.camera,
                &profile.root_cfg,
                &u_v,
                &u_alg,
                &v_w,
                &rho,
                Fq4::ONE,
                Fq4::ZERO,
                claim,
                &c_v_ver,
                None,
                args.vthreads,
            );
            verify_folds_zk_with_threads(
                &profile.schedule,
                &rel0_v,
                &norm0_v,
                &zk_out.proofs,
                &zk_out.terminal_proof,
                &mut tr_v,
                args.vthreads,
            )
            .is_some()
        };

        let verify_t0 = Instant::now();
        let ok = verify_one(y_claim);
        let verify_s = verify_t0.elapsed().as_secs_f64();
        assert!(ok, "ZK PCS proof failed verification");

        if args.negative_check {
            assert!(
                !verify_one(y_claim.add(Fq4::ONE)),
                "ZK PCS verifier accepted tampered evaluation claim"
            );
        }

        (prove_s, verify_s, proof_bytes, digest)
    };

    let rss_kib = vm_hwm_kib();
    println!(
        "PARAMS m={m} r={r} kappa={} kappa2={} kappa_dw={} split_base={} beta_0={} levels={} b_svp={b_svp} classical_bits={classical_bits:.1} quantum_bits={quantum_bits:.1}",
        profile.camera.params.kappa,
        profile.camera.params.kappa2,
        profile.root_cfg.kappa_dw,
        profile.root_cfg.split_base_v,
        profile.root_cfg.beta_0,
        profile.schedule.levels.len(),
    );
    println!(
        "RESULT system=zkdarkroom-pcs variant={variant} log2_n={} n={n_bytes} threads={} vthreads={} commit_s={commit_s:.6} prove_s={prove_s:.6} verify_s={verify_s:.6} proof_bytes={proof_bytes} comm_bytes={comm_bytes} peak_rss_kib={rss_kib} b_svp={b_svp} verify_ok=1",
        args.log2_n,
        args.threads,
        args.vthreads,
    );
    println!(
        "CSV,zkdarkroom-pcs,{variant},pcs,pcs-eval,{},{n_bytes},{n_bytes},{},{},{},{},{commit_s:.6},{prove_s:.6},{verify_s:.6},{proof_bytes},{comm_bytes},{rss_kib},{digest},{}",
        args.log2_n,
        args.isa,
        args.cores,
        args.threads,
        args.rep,
        args.src_version,
    );
}
