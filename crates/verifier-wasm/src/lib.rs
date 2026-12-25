//! WebAssembly entry points for public chain verification.

use zkd_engine::multihop::{verify_chain, ChainBundle};

thread_local! {
    static TIMINGS: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Pointer to newline-separated `phase seconds` rows from the last verification.
#[no_mangle]
pub extern "C" fn timings_ptr() -> *const u8 {
    TIMINGS.with(|rows| rows.borrow().as_ptr())
}

/// Length of the phase timing buffer.
#[no_mangle]
pub extern "C" fn timings_len() -> usize {
    TIMINGS.with(|rows| rows.borrow().len())
}

/// Route AES (public matrices and JL maps) through the host import `env.host_aes_ecb` when
/// `on != 0`; the default is the portable implementation. Both give the same bytes.
#[no_mangle]
pub extern "C" fn set_host_aes(on: i32) {
    #[cfg(target_arch = "wasm32")]
    zkd_engine::prg::host::set_enabled(on != 0);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = on;
}

/// Derive profiles with the ring-negacyclic first-fold JL projection when `on != 0` (the
/// bundle must have been proved under the same setting).
#[no_mangle]
pub extern "C" fn set_ring_jl(on: i32) {
    zkd_engine::fold::set_ring_jl_first_fold(on != 0);
}

/// Derive profiles with the block-reused committed projection on the first two folds when
/// `on != 0` (default) or with the public masked projection on every fold (the bundle must have
/// been proved under the same setting).
#[no_mangle]
pub extern "C" fn set_jl_tower(on: i32) {
    zkd_engine::fold::set_jl_tower(on != 0);
}

/// Derive profiles with shared public matrices and rank-one root aggregation when `on != 0`
/// (default) or with one matrix per object (the bundle must have been proved under the same
/// setting).
#[no_mangle]
pub extern "C" fn set_shared_matrices(on: i32) {
    zkd_engine::rel::set_shared_matrices(on != 0);
}

/// Aggregate rank-one root rows through weighted row sums of the shared matrices (`on != 0`,
/// default) or entry by entry; the decision is the same either way.
#[no_mangle]
pub extern "C" fn set_shared_rows(on: i32) {
    zkd_engine::fold::set_shared_rows(on != 0);
}

/// Keep the aggregated row of a block-reused level in evaluation form (`on != 0`, default) or
/// transform it back per column; the decision is the same either way.
#[no_mangle]
pub extern "C" fn set_ntt_agg(on: i32) {
    zkd_engine::fold::set_verifier_ntt_agg(on != 0);
}

/// Use the SIMD128 slot accumulator (`on != 0`, default) or the scalar one.
#[no_mangle]
pub extern "C" fn set_simd_mac(on: i32) {
    zkd_engine::mac16::set_simd_ntt_mac(on != 0);
}

/// Self-test of the slot accumulator in use against exact slot products (1 = pass).
#[no_mangle]
pub extern "C" fn mac_selftest(seed: u32) -> i32 {
    i32::from(zkd_engine::mac16::ntt_mac_selftest(u64::from(seed), 300))
}

/// Self-test of the active AES-128 and AES-256 CTR PRG paths against FIPS-197 vectors and the
/// portable implementation (1 = pass).
#[no_mangle]
pub extern "C" fn aes_selftest(seed: u32) -> i32 {
    use zkd_engine::prg::{counter_block, Aes128Key, Aes256Key};

    // FIPS-197 Appendix C.1 (AES-128).
    let k128_kat = Aes128Key::new([
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
    ]);
    let pt_kat = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    let ct128_kat = [
        0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30,
        0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a,
    ];
    if k128_kat.encrypt_block(pt_kat) != ct128_kat {
        return 0;
    }

    // FIPS-197 Appendix C.3 (AES-256).
    let k256_kat = Aes256Key::new([
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
        0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
    ]);
    let ct256_kat = [
        0x8e, 0xa2, 0xb7, 0xca, 0x51, 0x67, 0x45, 0xbf,
        0xea, 0xfc, 0x49, 0x90, 0x4b, 0x49, 0x60, 0x89,
    ];
    if k256_kat.encrypt_block(pt_kat) != ct256_kat {
        return 0;
    }

    // Exercise `ctr_32_into` (via `expand_ring_elt`) against portable single-block encryption.
    let key128 = Aes128Key::from_seed(u64::from(seed));
    for &(row, col) in &[(0usize, 0usize), (7, 42), (u32::MAX as usize, 19)] {
        let got = key128.expand_ring_elt(row, col);
        let mut next_blk = 32u64;
        let mut extra = None;
        let mut pull_extra = || loop {
            let v = if let Some(hi) = extra.take() {
                hi
            } else {
                let ct = key128.encrypt_block_portable(counter_block(row as u32, col as u32, next_blk));
                next_blk += 1;
                extra = Some(u64::from_le_bytes(ct[8..16].try_into().unwrap()));
                u64::from_le_bytes(ct[0..8].try_into().unwrap())
            };
            if v < zkd_engine::field::P {
                return v;
            }
        };
        let mut init = [0u64; 64];
        for b in 0..32usize {
            let ct = key128.encrypt_block_portable(counter_block(row as u32, col as u32, b as u64));
            init[2 * b] = u64::from_le_bytes(ct[0..8].try_into().unwrap());
            init[2 * b + 1] = u64::from_le_bytes(ct[8..16].try_into().unwrap());
        }
        for (i, slot) in init.iter_mut().enumerate() {
            if *slot >= zkd_engine::field::P {
                *slot = pull_extra();
            }
            if got.0[i].0 != *slot {
                return 0;
            }
        }
    }

    // Exercise `ctr_rows_bytes` for AES-128 and AES-256 across aligned, unaligned, and wrap cases.
    let mut k256_bytes = [0u8; 32];
    for (i, b) in k256_bytes.iter_mut().enumerate() {
        *b = (seed.wrapping_mul(31).wrapping_add(i as u32 * 17) & 0xFF) as u8;
    }
    let key256 = Aes256Key::new(k256_bytes);
    for &(row_start, col, blocks) in &[
        (0u32, 0u32, 32usize),
        (3, 11, 17),
        (0, 77, 64),
        (250, 13, 16),
        (255, 9, 8),
        (0, 19, 256),
        (u32::MAX - 7, 5, 8),
    ] {
        let len = blocks * 16;
        let mut got128 = vec![0u8; len];
        let mut exp128 = vec![0u8; len];
        key128.ctr_rows_bytes(row_start, col, &mut got128);
        key128.ctr_rows_bytes_portable(row_start, col, &mut exp128);
        if got128 != exp128 {
            return 0;
        }

        let mut got256 = vec![0u8; len];
        let mut exp256 = vec![0u8; len];
        key256.ctr_rows_bytes(row_start, col, &mut got256);
        key256.ctr_rows_bytes_portable(row_start, col, &mut exp256);
        if got256 != exp256 {
            return 0;
        }
    }
    1
}

/// Allocate a buffer for a serialized bundle.
#[no_mangle]
pub extern "C" fn bundle_alloc(len: usize) -> *mut u8 {
    let mut bytes = vec![0; len].into_boxed_slice();
    let ptr = bytes.as_mut_ptr();
    std::mem::forget(bytes);
    ptr
}

/// Release a buffer returned by `bundle_alloc`.
///
/// # Safety
/// `ptr` and `len` must be the exact pair returned by `bundle_alloc`, released only once.
#[no_mangle]
pub unsafe extern "C" fn bundle_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}

/// Decode and verify a bundle. Returns 1 on acceptance and 0 on rejection.
///
/// # Safety
/// `ptr` must point to `len` readable bytes in linear memory.
#[no_mangle]
pub unsafe extern "C" fn verify_bundle(ptr: *const u8, len: usize) -> i32 {
    TIMINGS.with(|rows| rows.borrow_mut().clear());
    if ptr.is_null() || len > isize::MAX as usize {
        return 0;
    }
    let bytes = std::slice::from_raw_parts(ptr, len);
    zkd_engine::vtime::start();
    // Decoding derives the chain profiles (the proof encodings depend on them).
    let sp = zkd_engine::vtime::span("chain_decode");
    let decoded = ChainBundle::decode(bytes);
    sp.stop();
    let accepted = decoded.is_some_and(|(bundle, profiles)| verify_chain(&profiles, &bundle, 1));
    let rows = zkd_engine::vtime::take();
    TIMINGS.with(|output| {
        let mut output = output.borrow_mut();
        for (name, seconds) in rows {
            use std::io::Write;
            let _ = writeln!(output, "{name} {seconds:.9}");
        }
    });
    i32::from(accepted)
}

// ------------------------------------------------------------------------------------------------
// Parallel verification jobs: one instance per worker holds one decoded bundle; jobs read their
// inputs from buffers returned by `bundle_alloc` and leave their result in the output buffer.
// ------------------------------------------------------------------------------------------------

use zkd_engine::hop3_proof::{decode_canonical_baseline_jpeg, DecodedPublicJpeg, Hop3Error};
use zkd_engine::multihop::{
    chain_prelude_bindings, sum_encoded_rqs, ChainJobs, ChainProfiles, FinalPending,
};

struct LoadedBundle {
    bundle: ChainBundle,
    prof: ChainProfiles,
    binds: [[u8; 64]; 3],
    proof_prefix_len: usize,
    decoded_jpeg: Option<Result<DecodedPublicJpeg, Hop3Error>>,
}

thread_local! {
    static LOADED: std::cell::RefCell<Option<LoadedBundle>> = const { std::cell::RefCell::new(None) };
    static PENDING: std::cell::RefCell<Option<FinalPending>> = const { std::cell::RefCell::new(None) };
    static OUTPUT: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Pointer to the output of the last job.
#[no_mangle]
pub extern "C" fn output_ptr() -> *const u8 {
    OUTPUT.with(|o| o.borrow().as_ptr())
}

/// Length of the output of the last job.
#[no_mangle]
pub extern "C" fn output_len() -> usize {
    OUTPUT.with(|o| o.borrow().len())
}

/// # Safety
/// `ptr` must point to `len` readable bytes in linear memory (or `len == 0`).
unsafe fn input<'a>(ptr: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    (!ptr.is_null() && len <= isize::MAX as usize).then(|| std::slice::from_raw_parts(ptr, len))
}

fn finish_job(out: Option<Vec<u8>>) -> i32 {
    record_timings();
    let ok = out.is_some();
    OUTPUT.with(|o| *o.borrow_mut() = out.unwrap_or_default());
    i32::from(ok)
}

fn record_timings() {
    let rows = zkd_engine::vtime::take();
    TIMINGS.with(|output| {
        let mut output = output.borrow_mut();
        output.clear();
        for (name, seconds) in rows {
            use std::io::Write;
            let _ = writeln!(output, "{name} {seconds:.9}");
        }
    });
}

fn with_loaded<T>(f: impl FnOnce(&mut LoadedBundle) -> Option<T>) -> Option<T> {
    LOADED.with(|l| {
        let mut l = l.borrow_mut();
        let loaded = l.as_mut()?;
        f(loaded)
    })
}

/// Decode a full bundle, derive its profiles, and cache its prelude bindings (1 on success).
///
/// # Safety
/// `ptr` must point to `len` readable bytes in linear memory.
#[no_mangle]
pub unsafe extern "C" fn load_bundle(ptr: *const u8, len: usize) -> i32 {
    zkd_engine::vtime::start();
    let loaded = input(ptr, len).and_then(|bytes| {
        let (bundle, prof, proof_prefix_len) = ChainBundle::decode_with_prefix_len(bytes)?;
        let binds = chain_prelude_bindings(&prof, &bundle)?;
        Some(LoadedBundle {
            bundle,
            prof,
            binds,
            proof_prefix_len,
            decoded_jpeg: None,
        })
    });
    let ok = loaded.is_some();
    LOADED.with(|l| *l.borrow_mut() = loaded);
    PENDING.with(|p| *p.borrow_mut() = None);
    record_timings();
    i32::from(ok)
}

/// Decode the proof prefix of a bundle (omitting the trailing `[jpeg_len][jpeg]` payload) for
/// upstream Hop 1/2 workers, avoiding copying or storing the published JPEG (1 on success).
///
/// # Safety
/// `ptr` must point to `len` readable bytes in linear memory.
#[no_mangle]
pub unsafe extern "C" fn load_bundle_prefix(ptr: *const u8, len: usize) -> i32 {
    zkd_engine::vtime::start();
    let loaded = input(ptr, len).and_then(|bytes| {
        let (bundle, prof) = ChainBundle::decode_without_jpeg(bytes)?;
        let binds = chain_prelude_bindings(&prof, &bundle)?;
        Some(LoadedBundle {
            bundle,
            prof,
            binds,
            proof_prefix_len: bytes.len(),
            decoded_jpeg: None,
        })
    });
    let ok = loaded.is_some();
    LOADED.with(|l| *l.borrow_mut() = loaded);
    PENDING.with(|p| *p.borrow_mut() = None);
    record_timings();
    i32::from(ok)
}

/// Exact byte offset of the trailing `[jpeg_len][jpeg]` payload in the loaded bundle (`0` if none).
#[no_mangle]
pub extern "C" fn bundle_proof_prefix_len() -> usize {
    LOADED.with(|l| l.borrow().as_ref().map_or(0, |s| s.proof_prefix_len))
}

/// Relative Level-0 witness column weight for hop `hop` (`1`, `2`, or `3`) of the loaded bundle
/// (`0` if no bundle is loaded or `hop` is out of range). Used by the worker scheduler to balance
/// Level-0 windows across hops.
#[no_mangle]
pub extern "C" fn hop_l0_weight(hop: u32) -> usize {
    LOADED.with(|l| {
        let l = l.borrow();
        let Some(loaded) = l.as_ref() else { return 0 };
        let prof = &loaded.prof;
        match hop {
            1 => {
                // Sum the primary split witness chunks in Hop 1's root relation (scaled by 4/3 to
                // match full root `num_vars`, including auxiliary digit and blinding columns).
                let mut n = 2 * prof.hop1.edit.camera.params.m;
                if let Some(p) = &prof.hop1.edit.params_rem {
                    n += 2 * p.m;
                }
                if let Some(d) = &prof.hop1.dct {
                    n += 2 * d.out_commit.params.m;
                }
                n.saturating_mul(4) / 3
            }
            2 => prof
                .hop2_div
                .as_ref()
                .map(|p| p.layout.num_vars)
                .unwrap_or(prof.hop2.layout.num_vars),
            3 => prof
                .hop3_div
                .as_ref()
                .map(|p| p.layout.num_vars)
                .unwrap_or(prof.hop3.layout.num_vars),
            _ => 0,
        }
    })
}

/// Window `part` of `parts` of the Level-0 aggregation of hop `hop` (1, 2, 3); the output is
/// the encoded partial folded row. Returns 1 on success.
#[no_mangle]
pub extern "C" fn job_window(hop: u32, part: u32, parts: u32) -> i32 {
    zkd_engine::vtime::start();
    let out = with_loaded(|loaded| {
        if hop == 3 && loaded.decoded_jpeg.is_none() {
            let sp = zkd_engine::vtime::span("jpeg_decode");
            loaded.decoded_jpeg = Some(decode_canonical_baseline_jpeg(&loaded.bundle.jpeg));
            sp.stop();
        }
        let jobs = ChainJobs { prof: &loaded.prof, bundle: &loaded.bundle };
        jobs.window_with_binds(
            &loaded.binds,
            if hop == 3 { loaded.decoded_jpeg.as_ref() } else { None },
            hop,
            part as usize,
            parts as usize,
            1,
        )
    })
    .map(|v| zkd_engine::multihop::encode_rqs(&v));
    finish_job(out)
}

/// Upstream hop `hop` (1 or 2) with its Level-0 row summed from the concatenated window
/// outputs at `ptr` (`len == 0`: aggregate here); the output is the encoded statement.
///
/// # Safety
/// `ptr` must point to `len` readable bytes in linear memory (or `len == 0`).
#[no_mangle]
pub unsafe extern "C" fn job_upstream(hop: u32, ptr: *const u8, len: usize) -> i32 {
    zkd_engine::vtime::start();
    let phi_c = match input(ptr, len) {
        Some([]) => None,
        Some(b) => match sum_encoded_rqs(b) {
            Some(v) => Some(v),
            None => return finish_job(None),
        },
        None => return finish_job(None),
    };
    finish_job(with_loaded(|loaded| {
        let jobs = ChainJobs { prof: &loaded.prof, bundle: &loaded.bundle };
        jobs.upstream_with_binds(&loaded.binds, hop, phi_c, 1)
    }))
}

/// Hop 3 up to the tail merge (Level-0 row from window outputs at `ptr`, or aggregated here
/// when `len == 0`); the state stays in this instance for `job_final_finish`.
///
/// # Safety
/// `ptr` must point to `len` readable bytes in linear memory (or `len == 0`).
#[no_mangle]
pub unsafe extern "C" fn job_final_begin(ptr: *const u8, len: usize) -> i32 {
    zkd_engine::vtime::start();
    let phi_c = match input(ptr, len) {
        Some([]) => None,
        Some(b) => match sum_encoded_rqs(b) {
            Some(v) => Some(v),
            None => return finish_job(None),
        },
        None => return finish_job(None),
    };
    let pending = with_loaded(|loaded| {
        if loaded.decoded_jpeg.is_none() {
            let sp = zkd_engine::vtime::span("jpeg_decode");
            loaded.decoded_jpeg = Some(decode_canonical_baseline_jpeg(&loaded.bundle.jpeg));
            sp.stop();
        }
        let jobs = ChainJobs { prof: &loaded.prof, bundle: &loaded.bundle };
        jobs.final_begin_with_binds(&loaded.binds, loaded.decoded_jpeg.as_ref(), phi_c, 1)
    });
    let ok = pending.is_some();
    PENDING.with(|p| *p.borrow_mut() = pending);
    finish_job(ok.then(Vec::new))
}

/// Finish Hop 3 with the two upstream statements, each a little-endian `u64` length followed by
/// the bytes, concatenated at `ptr`. Returns 1 on acceptance.
///
/// # Safety
/// `ptr` must point to `len` readable bytes in linear memory.
#[no_mangle]
pub unsafe extern "C" fn job_final_finish(ptr: *const u8, len: usize) -> i32 {
    zkd_engine::vtime::start();
    let Some(mut b) = input(ptr, len) else { return finish_job(None) };
    let mut sts = Vec::new();
    while b.len() >= 8 {
        let n = u64::from_le_bytes(b[..8].try_into().expect("eight bytes")) as usize;
        if b.len() - 8 < n {
            return finish_job(None);
        }
        sts.push(b[8..8 + n].to_vec());
        b = &b[8 + n..];
    }
    let Some(pending) = PENDING.with(|p| p.borrow_mut().take()) else { return finish_job(None) };
    let ok = with_loaded(|loaded| {
        let jobs = ChainJobs { prof: &loaded.prof, bundle: &loaded.bundle };
        jobs.final_finish_with_binds(&loaded.binds, loaded.decoded_jpeg.as_ref(), pending, &sts, 1)
            .then_some(())
    })
    .is_some();
    finish_job(ok.then(Vec::new))
}
