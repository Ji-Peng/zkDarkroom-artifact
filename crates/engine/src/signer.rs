//! Two-level streaming and frame-resident camera Ajtai commitment signers.
//!
//! Working memory of `StreamSigner` is `O((kappa + kappa2) * D)` regardless of image size:
//! the public matrix columns of `A0` and `B` are regenerated on the fly from AES-128-CTR seeds,
//! and each completed chunk is folded into the outer accumulator before its inner accumulator
//! is reused.
//!
//! In zero-knowledge mode, an additional statistically hiding outer blinding term
//! `B_{v,blind} * r_cam (mod q)` is added with `r_cam in A_4^{64 * (32 * kappa2 + 5)}` expanded
//! from a fresh 64-byte OS-random seed via `crate::zk::sample_cam_blinding` and `B_{v,blind}`
//! expanded from its domain-separated 256-bit PRG seed. Both `StreamSigner` and
//! `commit_frame_fast` execute without pixel-, digit-, or blinding-value branches in both ZK and
//! non-ZK modes.

use crate::field::F;
use crate::greyhound;
use crate::prg::Aes128Key;
use crate::profile::CameraProfile;
use crate::ring::{Rq, D};
use crate::zk;
use std::thread;

pub(crate) const DIGITS_PER_COEFF: usize = 8;
/// Column batch size for CRT2 outer blinding accumulation (`B_{v,blind} * r_cam`).
const BLIND_COL_BLOCK: usize = DIGITS_PER_COEFF;

#[cfg(test)]
pub(crate) mod trace_counter {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    #[derive(Debug, Default, PartialEq, Eq)]
    pub(crate) struct MacSnapshot {
        pub inner_macs: u64,
        pub outer_macs: u64,
        pub blind_macs: u64,
        pub outer_flushes: u64,
    }

    #[derive(Default)]
    pub(crate) struct TraceCounters {
        inner_macs: AtomicU64,
        outer_macs: AtomicU64,
        blind_macs: AtomicU64,
        outer_flushes: AtomicU64,
    }

    impl TraceCounters {
        pub(super) fn snapshot(&self) -> MacSnapshot {
            MacSnapshot {
                inner_macs: self.inner_macs.load(Ordering::Relaxed),
                outer_macs: self.outer_macs.load(Ordering::Relaxed),
                blind_macs: self.blind_macs.load(Ordering::Relaxed),
                outer_flushes: self.outer_flushes.load(Ordering::Relaxed),
            }
        }
    }

    thread_local! {
        static ACTIVE_TRACE: RefCell<Option<Arc<TraceCounters>>> = const { RefCell::new(None) };
    }

    pub(crate) struct TraceGuard(Option<Arc<TraceCounters>>);

    impl Drop for TraceGuard {
        fn drop(&mut self) {
            ACTIVE_TRACE.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }

    pub(crate) fn current() -> Option<Arc<TraceCounters>> {
        ACTIVE_TRACE.with(|cell| cell.borrow().clone())
    }

    pub(crate) fn install(trace: Option<Arc<TraceCounters>>) -> TraceGuard {
        let prev = ACTIVE_TRACE.with(|cell| cell.replace(trace));
        TraceGuard(prev)
    }

    pub(crate) fn with_counters<R>(f: impl FnOnce() -> R) -> (R, MacSnapshot) {
        let counters = Arc::new(TraceCounters::default());
        let _guard = install(Some(Arc::clone(&counters)));
        let res = f();
        let snap = counters.snapshot();
        (res, snap)
    }

    #[inline]
    pub(super) fn record_inner(n: usize) {
        ACTIVE_TRACE.with(|cell| {
            if let Some(c) = cell.borrow().as_ref() {
                c.inner_macs.fetch_add(n as u64, Ordering::Relaxed);
            }
        });
    }

    #[inline]
    pub(super) fn record_outer(n: usize) {
        ACTIVE_TRACE.with(|cell| {
            if let Some(c) = cell.borrow().as_ref() {
                c.outer_macs.fetch_add(n as u64, Ordering::Relaxed);
            }
        });
    }

    #[inline]
    pub(super) fn record_blind(n: usize) {
        ACTIVE_TRACE.with(|cell| {
            if let Some(c) = cell.borrow().as_ref() {
                c.blind_macs.fetch_add(n as u64, Ordering::Relaxed);
            }
        });
    }

    #[inline]
    pub(super) fn record_outer_flush() {
        ACTIVE_TRACE.with(|cell| {
            if let Some(c) = cell.borrow().as_ref() {
                c.outer_flushes.fetch_add(1, Ordering::Relaxed);
            }
        });
    }
}

#[inline(always)]
pub(crate) fn record_inner_macs(_n: usize) {
    #[cfg(test)]
    trace_counter::record_inner(_n);
}

#[inline(always)]
fn record_outer_macs(_n: usize) {
    #[cfg(test)]
    trace_counter::record_outer(_n);
}

#[inline(always)]
fn record_blind_macs(_n: usize) {
    #[cfg(test)]
    trace_counter::record_blind(_n);
}

#[inline(always)]
pub(crate) fn record_outer_flush() {
    #[cfg(test)]
    trace_counter::record_outer_flush();
}

fn add_acc(dst: &mut [[F; D]], src: &[[F; D]]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        for k in 0..D {
            d[k] = d[k].add(s[k]);
        }
    }
}

/// Branchlessly verify that every coefficient of `r_cam` lies in `A_4 = {-2, -1, 0, 1}`.
fn validate_a4_blinding_ct(r_cam: &[[i16; D]]) {
    let mut bad = 0u16;
    for poly in r_cam {
        for &c in poly {
            // `c in {-2, -1, 0, 1}` iff `(c + 2) as u16 <= 3`, i.e., upper 14 bits are all zero.
            bad |= (c.wrapping_add(2) as u16) & !3u16;
        }
    }
    assert!(bad == 0, "camera blinding coefficients must lie in A_4 = {{-2, -1, 0, 1}}");
}

/// Accumulate one 64-byte pixel block at column `col` into `inner_acc` using on-the-fly A0.
///
/// Executes unconditionally without zero-block skips so control flow depends only on public
/// image dimensions.
#[inline]
fn accumulate_inner_block(
    key_a: &Aes128Key,
    kappa: usize,
    col: usize,
    pixels_block: &[u8],
    inner_acc: &mut [[F; D]],
) {
    debug_assert_eq!(pixels_block.len(), D);
    let mut block = [0u64; D];
    for k in 0..D {
        block[k] = pixels_block[k] as u64;
    }
    for row in 0..kappa {
        key_a.expand_ring_elt(row, col).mac_small_ct(&block, &mut inner_acc[row]);
    }
    record_inner_macs(kappa);
}

/// Fold a completed chunk's inner commitment `inner_acc` (length `kappa`) at `chunk_idx`
/// into `outer_acc` (length `kappa2`) via unsigned base-256 decomposition and on-the-fly B.
///
/// Executes unconditionally without zero-digit skips so control flow depends only on public
/// dimensions.
fn fold_inner_into_outer(
    key_b: &Aes128Key,
    kappa: usize,
    kappa2: usize,
    chunk_idx: usize,
    inner_acc: &[[F; D]],
    outer_acc: &mut [[F; D]],
) {
    let mut digit_block = [0u64; D];
    for (j, tj) in inner_acc.iter().enumerate() {
        let col_base = (chunk_idx * kappa + j) * DIGITS_PER_COEFF;
        for d in 0..DIGITS_PER_COEFF {
            let shift = 8 * d;
            for k in 0..D {
                digit_block[k] = (tj[k].0 >> shift) & 0xff;
            }
            let col = col_base + d;
            for row in 0..kappa2 {
                key_b
                    .expand_ring_elt(row, col)
                    .mac_small_ct(&digit_block, &mut outer_acc[row]);
            }
            record_outer_macs(kappa2);
        }
    }
}

/// Accumulate the statistically hiding outer blinding term `B_{v,blind} * r_cam (mod q)` into
/// `outer_acc` without coefficient-dependent branches.
///
/// Uses the shift identity `r_j = (r_j + 2) - 2` with `r_j + 2 in {0, 1, 2, 3}` so every column
/// product runs through the unconditional `Rq::mac_small_ct` kernel, followed by one public
/// bias subtraction `2 * (sum_col B_{v,blind}[row][col]) * J` per row.
fn accumulate_blinding_into_outer(
    key_b_blind: &Aes128Key,
    kappa2: usize,
    r_cam: &[[i16; D]],
    outer_acc: &mut [[F; D]],
) {
    debug_assert_eq!(outer_acc.len(), kappa2);
    validate_a4_blinding_ct(r_cam);
    let mut bias_sum = vec![[F::ZERO; D]; kappa2];
    let mut shifted = [0u64; D];
    for (col, r_poly) in r_cam.iter().enumerate() {
        for k in 0..D {
            shifted[k] = (r_poly[k] + 2) as u64;
        }
        for row in 0..kappa2 {
            let b_elt = key_b_blind.expand_ring_elt(row, col);
            b_elt.mac_small_ct(&shifted, &mut outer_acc[row]);
            for k in 0..D {
                bias_sum[row][k] = bias_sum[row][k].add(b_elt.0[k]);
            }
        }
        record_blind_macs(kappa2);
    }
    let twos = [2u64; D];
    for row in 0..kappa2 {
        let mut bias_prod = [F::ZERO; D];
        Rq(bias_sum[row]).mac_small_ct(&twos, &mut bias_prod);
        for k in 0..D {
            outer_acc[row][k] = outer_acc[row][k].sub(bias_prod[k]);
        }
    }
}

/// Streaming single-threaded camera signer for the two-level commitment `u = B * Dig(A0 * f)`.
///
/// A camera capture pipeline feeds raw unsigned 8-bit pixel bytes in arrival order via `absorb`.
/// Internally it retains at most one partial 64-value ring element, one chunk accumulator of
/// `kappa` ring elements (`t_i`), one outer accumulator of `kappa2` ring elements (`u`), small
/// counters, and the two cached AES-128 round-key schedules. Matrix entries of `A0` and `B` are
/// expanded on the fly and never stored; each completed `m`-element chunk is folded into `u` and
/// its inner accumulator is cleared for reuse.
///
/// A resource-constrained camera uses this single-threaded streaming interface; for multi-core
/// capture pipelines and benchmarking, see `commit_two_level_parallel`.
pub struct StreamSigner {
    kappa: usize,
    kappa2: usize,
    m: usize,
    r: usize,
    key_a: Aes128Key,
    key_b: Aes128Key,
    block_buf: [u8; D],
    block_len: usize,
    col_in_chunk: usize,
    chunk_idx: usize,
    inner_acc: Vec<[F; D]>,
    outer_acc: Vec<[F; D]>,
}

impl StreamSigner {
    /// Initialize a streaming two-level signer for the geometry and seeds in `params`.
    pub fn new(params: &greyhound::Params) -> Self {
        Self {
            kappa: params.kappa,
            kappa2: params.kappa2,
            m: params.m,
            r: params.r,
            key_a: Aes128Key::from_seed(params.seed_a),
            key_b: Aes128Key::from_seed(params.seed_b),
            block_buf: [0u8; D],
            block_len: 0,
            col_in_chunk: 0,
            chunk_idx: 0,
            inner_acc: vec![[F::ZERO; D]; params.kappa],
            outer_acc: vec![[F::ZERO; D]; params.kappa2],
        }
    }

    /// Initialize a streaming two-level signer for `camera.params`.
    #[inline]
    pub fn new_for_profile(camera: &CameraProfile) -> Self {
        Self::new(&camera.params)
    }

    /// Persistent working memory in bytes of a `StreamSigner` instance, computed from
    /// `std::mem::size_of` of the struct (pixel block buffer, counters, cached AES round keys,
    /// and vector headers) plus its `kappa` inner and `kappa2` outer ring accumulators.
    /// Independent of image dimensions `m` and `r`.
    pub fn working_memory_bytes(params: &greyhound::Params) -> usize {
        std::mem::size_of::<Self>()
            + (params.kappa + params.kappa2) * std::mem::size_of::<[F; D]>()
    }

    fn flush_chunk(&mut self) {
        fold_inner_into_outer(
            &self.key_b,
            self.kappa,
            self.kappa2,
            self.chunk_idx,
            &self.inner_acc,
            &mut self.outer_acc,
        );
        self.inner_acc.fill([F::ZERO; D]);
        self.col_in_chunk = 0;
        self.chunk_idx += 1;
    }

    #[inline]
    fn process_block(&mut self, block: &[u8]) {
        assert!(
            self.chunk_idx < self.r,
            "StreamSigner input exceeds capacity of m * r * D pixel values"
        );
        accumulate_inner_block(
            &self.key_a,
            self.kappa,
            self.col_in_chunk,
            block,
            &mut self.inner_acc,
        );
        self.col_in_chunk += 1;
        if self.col_in_chunk == self.m {
            self.flush_chunk();
        }
    }

    /// Absorb an arbitrary-length slice of unsigned pixel bytes in arrival order.
    ///
    /// Panics if the cumulative absorbed length exceeds `m * r * D` bytes.
    pub fn absorb(&mut self, mut pixels: &[u8]) {
        if pixels.is_empty() {
            return;
        }
        assert!(
            self.m > 0 && self.chunk_idx < self.r,
            "StreamSigner input exceeds capacity of m * r * D pixel values"
        );

        // Complete a buffered partial ring element if one is open.
        if self.block_len > 0 {
            let take = (D - self.block_len).min(pixels.len());
            self.block_buf[self.block_len..self.block_len + take]
                .copy_from_slice(&pixels[..take]);
            self.block_len += take;
            pixels = &pixels[take..];
            if self.block_len == D {
                let full = self.block_buf;
                self.block_len = 0;
                self.process_block(&full);
            }
        }

        // Consume full 64-byte ring elements directly from the input slice.
        while pixels.len() >= D {
            let (blk, rest) = pixels.split_at(D);
            self.process_block(blk);
            pixels = rest;
        }

        // Buffer any trailing partial ring element (< D bytes).
        if !pixels.is_empty() {
            assert!(
                self.chunk_idx < self.r,
                "StreamSigner input exceeds capacity of m * r * D pixel values"
            );
            self.block_buf[..pixels.len()].copy_from_slice(pixels);
            self.block_len = pixels.len();
        }
    }

    /// Flush any buffered trailing partial block and partial chunk into `self.outer_acc`.
    fn flush_remaining(&mut self) {
        if self.block_len > 0 {
            self.block_buf[self.block_len..D].fill(0);
            let full = self.block_buf;
            self.block_len = 0;
            self.process_block(&full);
        }
        if self.col_in_chunk > 0 {
            self.flush_chunk();
        }
    }

    /// Finalize the stream and return the non-ZK outer commitment `u` (length `kappa2`).
    ///
    /// Zero-pads any trailing partial 64-value ring element and partial chunk; any missing
    /// chunks beyond the absorbed data are implicitly all-zero chunks (whose inner commitments
    /// and base-256 digits are zero and add zero to `u`).
    pub fn finish(mut self) -> Vec<Rq> {
        self.flush_remaining();
        self.outer_acc.into_iter().map(Rq).collect()
    }

    /// Finalize the stream in zero-knowledge mode using caller-supplied outer blinding `r_cam`
    /// (`r_cam.len() == 32 * kappa2 + 5`, entries in `A_4 = {-2, -1, 0, 1}`), returning
    /// `u_v = B_v * Dig_u8(A_0 * f) + B_{v,blind} * r_cam (mod q)`.
    ///
    /// Bit-identical to [`commit_frame_fast_zk_with_blinding`] for the same inputs.
    pub fn finish_zk_with_blinding(
        mut self,
        seed_b_blind: &[u8; 32],
        r_cam: &[[i16; D]],
    ) -> Vec<Rq> {
        let expected_cols = zk::cam_blind_cols(self.kappa2);
        assert_eq!(
            r_cam.len(),
            expected_cols,
            "camera blinding length {} does not match 32 * kappa2 + 5 ({expected_cols})",
            r_cam.len()
        );
        self.flush_remaining();
        let key_b_blind = Aes128Key::from_seed_256(seed_b_blind);
        accumulate_blinding_into_outer(&key_b_blind, self.kappa2, r_cam, &mut self.outer_acc);
        self.outer_acc.into_iter().map(Rq).collect()
    }

    /// Finalize the stream in zero-knowledge mode from a deterministic 64-byte `cam_blind_seed`,
    /// expanding `r_cam` via [`crate::zk::sample_cam_blinding`] and zeroizing `r_cam` after
    /// accumulation.
    ///
    /// Bit-identical to [`commit_frame_fast_zk_with_seed`] for the same inputs.
    pub fn finish_zk_with_seed(
        self,
        seed_b_blind: &[u8; 32],
        cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    ) -> Vec<Rq> {
        let mut r_cam = zk::sample_cam_blinding(cam_blind_seed, zk::cam_blind_cols(self.kappa2));
        let u_v = self.finish_zk_with_blinding(seed_b_blind, &r_cam);
        zk::zeroize_i16_polys(&mut r_cam);
        u_v
    }

    /// Finalize the non-ZK streaming commitment, construct the canonical [`CameraSignedMsg`], and
    /// sign it with ML-DSA-65 under [`crate::mldsa::CAMERA_SIG_CTX`].
    ///
    /// Panics if `camera.zk` is `true` (use [`Self::finish_and_sign_zk`] instead).
    pub fn finish_and_sign(
        self,
        camera: &CameraProfile,
        width: usize,
        height: usize,
        channels: usize,
        sk: &crate::mldsa::SecretKey,
    ) -> (crate::profile::CameraSignedMsg, crate::mldsa::Signature) {
        assert!(
            !camera.zk,
            "StreamSigner::finish_and_sign requires a non-ZK CameraProfile; use finish_and_sign_zk"
        );
        let u_v = self.finish();
        let msg = crate::profile::CameraSignedMsg::from_camera_profile(
            camera, width, height, channels, u_v,
        );
        let sig = msg.sign(sk);
        (msg, sig)
    }

    /// Finalize the ZK streaming commitment from a deterministic 64-byte `cam_blind_seed`,
    /// construct the canonical [`CameraSignedMsg`], and sign it with ML-DSA-65 under
    /// [`crate::mldsa::CAMERA_SIG_CTX`].
    ///
    /// Panics if `camera.zk` is `false` or `camera.seed_b_blind` is missing.
    pub fn finish_and_sign_zk_with_seed(
        self,
        camera: &CameraProfile,
        width: usize,
        height: usize,
        channels: usize,
        cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
        sk: &crate::mldsa::SecretKey,
    ) -> (crate::profile::CameraSignedMsg, crate::mldsa::Signature) {
        assert!(
            camera.zk,
            "StreamSigner::finish_and_sign_zk_with_seed requires a ZK CameraProfile (zk = true)"
        );
        assert_eq!(self.kappa, camera.params.kappa, "signer kappa does not match camera profile");
        assert_eq!(self.kappa2, camera.params.kappa2, "signer kappa2 does not match camera profile");
        let seed_b_blind = camera
            .seed_b_blind
            .as_ref()
            .expect("ZK CameraProfile must define seed_b_blind");
        let u_v = self.finish_zk_with_seed(seed_b_blind, cam_blind_seed);
        let msg = crate::profile::CameraSignedMsg::from_camera_profile(
            camera, width, height, channels, u_v,
        );
        let sig = msg.sign(sk);
        (msg, sig)
    }

    /// Finalize the ZK streaming commitment using a fresh 64-byte OS-random `cam_blind_seed`,
    /// construct the canonical [`CameraSignedMsg`], and sign it with ML-DSA-65 under
    /// [`crate::mldsa::CAMERA_SIG_CTX`].
    ///
    /// Returns `(msg, sig, cam_blind_seed)`. The camera keeps `cam_blind_seed` secret from
    /// verifiers and transfers it privately to the editor alongside the captured frame.
    pub fn finish_and_sign_zk(
        self,
        camera: &CameraProfile,
        width: usize,
        height: usize,
        channels: usize,
        sk: &crate::mldsa::SecretKey,
    ) -> (
        crate::profile::CameraSignedMsg,
        crate::mldsa::Signature,
        [u8; zk::SECRET_SEED_BYTES],
    ) {
        let mut cam_blind_seed = [0u8; zk::SECRET_SEED_BYTES];
        zk::os_random_bytes(&mut cam_blind_seed);
        let (msg, sig) = self.finish_and_sign_zk_with_seed(
            camera,
            width,
            height,
            channels,
            &cam_blind_seed,
            sk,
        );
        (msg, sig, cam_blind_seed)
    }
}

/// Multi-threaded two-level commitment `u` for benchmarking a multi-core capture pipeline.
///
/// A camera would normally use the single-threaded streaming interface `StreamSigner`; this
/// variant splits active chunks across `threads` worker threads (each with `O((kappa + kappa2)*D)`
/// local accumulators) and sums their outer commitments, producing a result bit-identical to
/// `StreamSigner` and to `greyhound::commit(params, f).0` on the zero-padded witness.
pub fn commit_two_level_parallel(
    pixels: &[u8],
    params: &greyhound::Params,
    threads: usize,
) -> Vec<Rq> {
    let chunk_bytes = params.m.checked_mul(D).expect("chunk byte length overflow");
    let max_bytes = chunk_bytes
        .checked_mul(params.r)
        .expect("image byte capacity overflow");
    assert!(
        pixels.len() <= max_bytes,
        "pixel count {} exceeds m * r * D ({max_bytes})",
        pixels.len()
    );
    if pixels.is_empty() || params.m == 0 || params.r == 0 {
        return vec![Rq::zero(); params.kappa2];
    }

    let active_chunks = pixels.len().div_ceil(chunk_bytes);
    let workers = threads.max(1).min(active_chunks);
    if workers == 1 {
        let mut s = StreamSigner::new(params);
        s.absorb(pixels);
        return s.finish();
    }

    let key_a = Aes128Key::from_seed(params.seed_a);
    let key_b = Aes128Key::from_seed(params.seed_b);
    let chunks_per_worker = active_chunks.div_ceil(workers);
    let mut total_outer = vec![[F::ZERO; D]; params.kappa2];
    #[cfg(test)]
    let trace = trace_counter::current();

    thread::scope(|scope| {
        let mut handles = Vec::new();
        for w in 0..workers {
            let lo = w * chunks_per_worker;
            let hi = ((w + 1) * chunks_per_worker).min(active_chunks);
            if lo >= hi {
                break;
            }
            #[cfg(test)]
            let worker_trace = trace.clone();
            handles.push(scope.spawn(move || {
                #[cfg(test)]
                let _trace_guard = trace_counter::install(worker_trace);
                let mut local_inner = vec![[F::ZERO; D]; params.kappa];
                let mut local_outer = vec![[F::ZERO; D]; params.kappa2];
                for chunk_idx in lo..hi {
                    local_inner.fill([F::ZERO; D]);
                    let start = chunk_idx * chunk_bytes;
                    let end = ((chunk_idx + 1) * chunk_bytes).min(pixels.len());
                    let chunk_px = &pixels[start..end];
                    let full_blocks = chunk_px.len() / D;
                    for col in 0..full_blocks {
                        accumulate_inner_block(
                            &key_a,
                            params.kappa,
                            col,
                            &chunk_px[col * D..(col + 1) * D],
                            &mut local_inner,
                        );
                    }
                    let rem = chunk_px.len() % D;
                    if rem > 0 {
                        let mut tail = [0u8; D];
                        tail[..rem].copy_from_slice(&chunk_px[full_blocks * D..]);
                        accumulate_inner_block(
                            &key_a,
                            params.kappa,
                            full_blocks,
                            &tail,
                            &mut local_inner,
                        );
                    }
                    fold_inner_into_outer(
                        &key_b,
                        params.kappa,
                        params.kappa2,
                        chunk_idx,
                        &local_inner,
                        &mut local_outer,
                    );
                }
                local_outer
            }));
        }
        for h in handles {
            let part = h.join().unwrap();
            add_acc(&mut total_outer, &part);
        }
    });

    total_outer.into_iter().map(Rq).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pad_pixels_to_witness(pixels: &[u8], m: usize, r: usize) -> Vec<[u8; D]> {
        let mut f = vec![[0u8; D]; m * r];
        for (idx, &b) in pixels.iter().enumerate() {
            f[idx / D][idx % D] = b;
        }
        f
    }

    fn make_pixels(len: usize, mut seed: u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as u8
            })
            .collect()
    }

    fn make_gh_params(kappa: usize, kappa2: usize, m: usize, r: usize) -> greyhound::Params {
        let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(m, r);
        greyhound::Params {
            kappa,
            kappa2,
            m,
            r,
            seed_a: 0xA0_517E_0001,
            seed_b: 0xB0_517E_0002,
            beta_sq,
            linf_cap,
        }
    }

    #[test]
    fn stream_signer_matches_greyhound_commit_across_sizes_and_splits() {
        let cases: &[(usize, usize, usize, usize, usize)] = &[
            // (kappa, kappa2, m, r, pixel_len)
            (4, 3, 7, 5, 0),            // empty input (all missing chunks)
            (4, 3, 7, 5, 1),            // single byte (< D)
            (4, 3, 7, 5, 37),           // partial single ring element
            (4, 3, 7, 5, 64),           // exact 1 ring element, partial chunk
            (4, 3, 7, 5, 131),          // non-multiple of D, partial first chunk
            (4, 3, 7, 5, 447),          // 1 byte short of chunk 0 boundary (7*64 = 448)
            (4, 3, 7, 5, 448),          // exact chunk 0 boundary, 4 missing chunks
            (4, 3, 7, 5, 449),          // 1 byte into chunk 1
            (4, 3, 7, 5, 896),          // exact 2 chunks of 5
            (4, 3, 7, 5, 1000),         // mid-block inside chunk 2 of 5
            (4, 3, 7, 5, 2239),         // 1 byte short of full capacity (7*5*64 = 2240)
            (4, 3, 7, 5, 2240),         // exact full capacity
            (3, 2, 1, 1, 17),           // minimal m=1, r=1 partial
            (3, 2, 1, 1, 64),           // minimal m=1, r=1 exact
            (5, 4, 13, 6, 3721),        // non-power-of-two geometry and unaligned length
        ];

        let mut split_rng = 0xDEAD_BEEF_1234_5678u64;
        for &(kappa, kappa2, m, r, len) in cases {
            let params = make_gh_params(kappa, kappa2, m, r);
            let pixels = make_pixels(len, 0xCAFE ^ (len as u64));
            let f = pad_pixels_to_witness(&pixels, m, r);
            let (expected_u, _) = greyhound::commit(&params, &f);

            // One-shot absorb
            let mut s_one = StreamSigner::new(&params);
            s_one.absorb(&pixels);
            let u_one = s_one.finish();
            assert!(
                u_one == expected_u,
                "one-shot mismatch for (k={kappa}, k2={kappa2}, m={m}, r={r}, len={len})"
            );

            // Random-boundary absorb splits (including empty slices and cross-boundary slices)
            for trial in 0..4 {
                let mut s_split = StreamSigner::new(&params);
                let mut pos = 0usize;
                while pos < pixels.len() {
                    split_rng = split_rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let max_step = match trial {
                        0 => 1,   // byte-by-byte
                        1 => 19,  // small unaligned pieces
                        2 => 150, // spans multiple blocks
                        _ => 600, // spans chunk boundaries
                    };
                    let step = ((split_rng >> 32) as usize) % (max_step + 1);
                    let end = (pos + step).min(pixels.len());
                    s_split.absorb(&pixels[pos..end]);
                    pos = end;
                }
                s_split.absorb(&[]); // trailing empty slice must be a no-op
                let u_split = s_split.finish();
                assert!(
                    u_split == expected_u,
                    "split trial={trial} mismatch for (m={m}, r={r}, len={len})"
                );
            }
        }
    }

    #[test]
    fn stream_signer_working_memory_under_32kib_and_size_independent() {
        let small = make_gh_params(15, 5, 16, 8);
        let large_30mp = make_gh_params(15, 5, 8192, 172);
        let wm_small = StreamSigner::working_memory_bytes(&small);
        let wm_large = StreamSigner::working_memory_bytes(&large_30mp);
        assert_eq!(wm_small, wm_large, "working memory must not depend on image size");
        assert!(
            wm_large < 32 * 1024,
            "StreamSigner working memory {wm_large} B must be below 32 KiB"
        );
        // Must cover at least the accumulators, block buffer, and both AES round-key schedules.
        let min_expected = (15 + 5) * std::mem::size_of::<[F; D]>()
            + D
            + 2 * std::mem::size_of::<Aes128Key>();
        assert!(wm_large >= min_expected);
    }

    #[test]
    fn commit_two_level_parallel_matches_stream_and_greyhound() {
        let params = make_gh_params(5, 4, 11, 9);
        for &len in &[0usize, 1, 63, 64, 703, 704, 705, 2500, 11 * 9 * D - 1, 11 * 9 * D] {
            let pixels = make_pixels(len, 0x7777 ^ (len as u64));
            let f = pad_pixels_to_witness(&pixels, params.m, params.r);
            let (expected_u, _) = greyhound::commit(&params, &f);

            let mut s = StreamSigner::new(&params);
            s.absorb(&pixels);
            assert!(s.finish() == expected_u, "stream mismatch len={len}");

            for th in [1usize, 2, 3, 5, 16] {
                let u_par = commit_two_level_parallel(&pixels, &params, th);
                assert!(u_par == expected_u, "parallel mismatch len={len}, threads={th}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "exceeds capacity")]
    fn stream_signer_rejects_excess_pixels() {
        let params = make_gh_params(3, 2, 2, 2);
        let pixels = vec![1u8; 2 * 2 * D + 1];
        let mut s = StreamSigner::new(&params);
        s.absorb(&pixels);
    }
}

/// Fold a completed chunk's inner commitment `inner_acc` into `outer_acc` using the 2-prime
/// 28-bit complete CRT-NTT kernel (batches all 8 base-256 digits per inner row via 4-block NEON NTT).
///
/// Executes unconditionally without zero-digit skips so both MAC counts and flush intervals
/// depend only on public dimensions.
pub(crate) fn fold_inner_into_outer_crt2(
    key_b: &Aes128Key,
    kappa: usize,
    kappa2: usize,
    chunk_idx: usize,
    inner_acc: &[[F; D]],
    b_blk: &mut crate::mac16::crt2::Crt2BlockA,
    z_buf: &mut crate::mac16::crt2::Crt2Z,
    outer_acc: &mut crate::mac16::crt2::Crt2Acc,
    outer_dst: &mut [[F; D]],
    since_flush: &mut usize,
) {
    use crate::mac16::crt2::{forward_4x_u8_into_crt2, mac_block_crt2_acc, CRT2_FLUSH_COLS};
    let mut digits = [[0u8; D]; DIGITS_PER_COEFF];
    for (j, tj) in inner_acc.iter().enumerate() {
        let col_base = (chunk_idx * kappa + j) * DIGITS_PER_COEFF;
        for k in 0..D {
            let bytes = tj[k].0.to_le_bytes();
            for d in 0..DIGITS_PER_COEFF {
                digits[d][k] = bytes[d];
            }
        }
        forward_4x_u8_into_crt2(&digits[0], &digits[1], &digits[2], &digits[3], z_buf, 0);
        forward_4x_u8_into_crt2(&digits[4], &digits[5], &digits[6], &digits[7], z_buf, 4);
        for row in 0..kappa2 {
            for pair in 0..4 {
                let d0 = pair * 2;
                let b0 = key_b.expand_ring_elt(row, col_base + d0);
                let b1 = key_b.expand_ring_elt(row, col_base + d0 + 1);
                b_blk.set_2cols(row, d0, &b0, &b1);
            }
        }
        mac_block_crt2_acc(b_blk, z_buf, DIGITS_PER_COEFF, outer_acc);
        record_outer_macs(DIGITS_PER_COEFF * kappa2);
        *since_flush += DIGITS_PER_COEFF;
        if *since_flush >= CRT2_FLUSH_COLS {
            outer_acc.flush_into(outer_dst);
            record_outer_flush();
            *since_flush = 0;
        }
    }
}

/// Fold the statistically hiding outer blinding term `B_{v,blind} * r_cam (mod q)` into
/// `outer_dst` using the unconditional 2-prime CRT-NTT kernel.
///
/// Produces a result bit-identical to [`accumulate_blinding_into_outer`].
pub(crate) fn fold_blinding_into_outer_crt2(
    key_b_blind: &Aes128Key,
    kappa2: usize,
    r_cam: &[[i16; D]],
    outer_dst: &mut [[F; D]],
) {
    use crate::mac16::crt2::{
        forward_i16_into_crt2, mac_block_crt2_acc, Crt2Acc, Crt2BlockA, Crt2Z, CRT2_FLUSH_COLS,
    };
    debug_assert_eq!(outer_dst.len(), kappa2);
    validate_a4_blinding_ct(r_cam);
    if r_cam.is_empty() {
        return;
    }
    let mut b_blk = Crt2BlockA::new(kappa2, BLIND_COL_BLOCK);
    let mut z_buf = Crt2Z::new(BLIND_COL_BLOCK);
    let mut acc_i64 = Crt2Acc::new(kappa2);
    let mut since_flush = 0usize;

    let mut c0 = 0usize;
    while c0 < r_cam.len() {
        let c1 = (c0 + BLIND_COL_BLOCK).min(r_cam.len());
        let n_cols = c1 - c0;
        for j in 0..n_cols {
            forward_i16_into_crt2(&r_cam[c0 + j], &mut z_buf, j);
        }
        for row in 0..kappa2 {
            let mut j = 0usize;
            while j + 2 <= n_cols {
                let b0 = key_b_blind.expand_ring_elt(row, c0 + j);
                let b1 = key_b_blind.expand_ring_elt(row, c0 + j + 1);
                b_blk.set_2cols(row, j, &b0, &b1);
                j += 2;
            }
            if j < n_cols {
                let b0 = key_b_blind.expand_ring_elt(row, c0 + j);
                b_blk.set(row, j, &b0);
            }
        }
        mac_block_crt2_acc(&b_blk, &z_buf, n_cols, &mut acc_i64);
        record_blind_macs(n_cols * kappa2);
        since_flush += n_cols;
        if since_flush >= CRT2_FLUSH_COLS {
            acc_i64.flush_into(outer_dst);
            since_flush = 0;
        }
        c0 = c1;
    }
    if since_flush > 0 {
        acc_i64.flush_into(outer_dst);
    }
}

/// Number of matrix columns whose 2-prime CRT-NTT entries are held at once by `commit_frame_fast`
/// (`64 * 12 * 1024 B = 768 KB` shared across workers; `z` per chunk is `64 * 512 B = 32 KB`).
const COL_BLOCK: usize = 64;

/// Core frame-resident two-level pixel accumulation returning the outer accumulator `B_v * Dig_u8(A_0 * f)`.
fn commit_frame_fast_acc(
    pixels: &[u8],
    params: &greyhound::Params,
    threads: usize,
) -> Vec<[F; D]> {
    use crate::mac16::crt2::{
        forward_4x_u8_into_crt2, forward_u8_into_crt2, mac_block_crt2_acc, Crt2Acc, Crt2Z,
        SharedCrt2BlockA, CRT2_FLUSH_COLS,
    };
    use std::sync::Barrier;
    let (m, r, kappa, kappa2) = (params.m, params.r, params.kappa, params.kappa2);
    let chunk_bytes = m.checked_mul(D).expect("chunk byte length overflow");
    let max_bytes = chunk_bytes.checked_mul(r).expect("image byte capacity overflow");
    assert!(pixels.len() <= max_bytes, "pixel count {} exceeds m * r * D ({max_bytes})", pixels.len());
    if pixels.is_empty() || m == 0 || r == 0 {
        return vec![[F::ZERO; D]; kappa2];
    }
    let active_chunks = pixels.len().div_ceil(chunk_bytes);
    let workers = threads.max(1).min(active_chunks);
    let key_a = Aes128Key::from_seed(params.seed_a);
    let key_b = Aes128Key::from_seed(params.seed_b);
    let shared_a = SharedCrt2BlockA::new(kappa, COL_BLOCK);
    let barrier = Barrier::new(workers);
    #[cfg(test)]
    let trace = trace_counter::current();

    let px_slice = |idx: usize| -> &[u8] {
        let start = idx * D;
        if start < pixels.len() {
            &pixels[start..(start + D).min(pixels.len())]
        } else {
            &[]
        }
    };

    let mut total = vec![[F::ZERO; D]; kappa2];
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for w in 0..workers {
            // Even partition so every worker in 0..workers participates in every barrier.
            let lo = w * active_chunks / workers;
            let hi = (w + 1) * active_chunks / workers;
            let (key_a, key_b, shared_a, barrier, px_slice) =
                (&key_a, &key_b, &shared_a, &barrier, &px_slice);
            #[cfg(test)]
            let worker_trace = trace.clone();
            handles.push(scope.spawn(move || {
                #[cfg(test)]
                let _trace_guard = trace_counter::install(worker_trace);
                let n_chunks = hi - lo;
                let mut acc = vec![[F::ZERO; D]; n_chunks * kappa];
                let mut acc_i64 = vec![Crt2Acc::new(kappa); n_chunks];
                let mut z_buf = Crt2Z::new(COL_BLOCK);
                let mut c0 = 0;
                let mut since_flush = 0usize;
                while c0 < m {
                    let c1 = (c0 + COL_BLOCK).min(m);
                    let n_cols = c1 - c0;
                    // Workers expand disjoint columns of the shared CRT-NTT matrix block.
                    let col_lo = w * n_cols / workers;
                    let col_hi = (w + 1) * n_cols / workers;
                    let mut col_rel = col_lo;
                    while col_rel + 2 <= col_hi {
                        let col = c0 + col_rel;
                        for row in 0..kappa {
                            let a0 = key_a.expand_ring_elt(row, col);
                            let a1 = key_a.expand_ring_elt(row, col + 1);
                            // SAFETY: `col_rel..col_rel+2` is disjoint across workers and
                            // separated from all readers by the barriers below.
                            unsafe { shared_a.set_disjoint_2cols(row, col_rel, &a0, &a1) };
                        }
                        col_rel += 2;
                    }
                    while col_rel < col_hi {
                        let col = c0 + col_rel;
                        for row in 0..kappa {
                            let a_rq = key_a.expand_ring_elt(row, col);
                            // SAFETY: `col_rel` is disjoint across workers and separated from
                            // all readers by the barriers below.
                            unsafe { shared_a.set_disjoint_col(row, col_rel, &a_rq) };
                        }
                        col_rel += 1;
                    }
                    if workers > 1 {
                        barrier.wait();
                    }
                    // SAFETY: All workers finished populating `shared_a` before the barrier.
                    let a_blk = unsafe { shared_a.as_ref_ro() };
                    let quads = n_cols / 4;
                    for ci in 0..n_chunks {
                        let base = (lo + ci) * m + c0;
                        for q in 0..quads {
                            let j = q * 4;
                            forward_4x_u8_into_crt2(
                                px_slice(base + j),
                                px_slice(base + j + 1),
                                px_slice(base + j + 2),
                                px_slice(base + j + 3),
                                &mut z_buf,
                                j,
                            );
                        }
                        for j in (quads * 4)..n_cols {
                            forward_u8_into_crt2(px_slice(base + j), &mut z_buf, j);
                        }
                        mac_block_crt2_acc(a_blk, &z_buf, n_cols, &mut acc_i64[ci]);
                        record_inner_macs(n_cols * kappa);
                    }
                    since_flush += n_cols;
                    if since_flush >= CRT2_FLUSH_COLS || c1 == m {
                        for ci in 0..n_chunks {
                            acc_i64[ci].flush_into(&mut acc[ci * kappa..(ci + 1) * kappa]);
                        }
                        since_flush = 0;
                    }
                    if workers > 1 && c1 < m {
                        barrier.wait();
                    }
                    c0 = c1;
                }
                let mut outer = vec![[F::ZERO; D]; kappa2];
                let mut outer_acc = Crt2Acc::new(kappa2);
                let mut b_blk = crate::mac16::crt2::Crt2BlockA::new(kappa2, DIGITS_PER_COEFF);
                let mut z_outer = Crt2Z::new(DIGITS_PER_COEFF);
                let mut outer_since_flush = 0usize;
                for ci in 0..n_chunks {
                    fold_inner_into_outer_crt2(
                        key_b,
                        kappa,
                        kappa2,
                        lo + ci,
                        &acc[ci * kappa..(ci + 1) * kappa],
                        &mut b_blk,
                        &mut z_outer,
                        &mut outer_acc,
                        &mut outer,
                        &mut outer_since_flush,
                    );
                }
                if outer_since_flush > 0 {
                    outer_acc.flush_into(&mut outer);
                    record_outer_flush();
                }
                outer
            }));
        }
        for h in handles {
            let o = h.join().expect("signer worker panicked");
            for (t, x) in total.iter_mut().zip(o.iter()) {
                for k in 0..D {
                    t[k] = t[k].add(x[k]);
                }
            }
        }
    });
    total
}

/// Frame-resident fast camera signer, bit-identical to `StreamSigner` and
/// `commit_two_level_parallel`.
///
/// The camera holds the captured frame in DRAM, so the signer walks it column-major: each
/// column entry `A0[row][col]` is expanded with AES-CTR once across all workers (shared via
/// barriers) and reused for every chunk. Because pixel bytes lie in `[0, 255]`, each 64-bit
/// matrix entry splits into two balanced 32-bit signed limbs whose negacyclic products over
/// 512 columns are computed exactly via two 28-bit complete 64-point CRT-NTT primes (`128`
/// `smlal`/`smlal2` per ring product, all `2 * kappa = 24` accumulators live in registers).
pub fn commit_frame_fast(pixels: &[u8], params: &greyhound::Params, threads: usize) -> Vec<Rq> {
    commit_frame_fast_acc(pixels, params, threads).into_iter().map(Rq).collect()
}

/// Frame-resident fast zero-knowledge camera signer with caller-supplied outer blinding `r_cam`
/// (`r_cam.len() == 32 * kappa2 + 5`, coefficients in `A_4 = {-2, -1, 0, 1}`), computing
/// `u_v = B_v * Dig_u8(A_0 * f) + B_{v,blind} * r_cam (mod q)`.
///
/// Bit-identical to [`StreamSigner::finish_zk_with_blinding`] for the same inputs.
pub fn commit_frame_fast_zk_with_blinding(
    pixels: &[u8],
    params: &greyhound::Params,
    seed_b_blind: &[u8; 32],
    r_cam: &[[i16; D]],
    threads: usize,
) -> Vec<Rq> {
    let expected_cols = zk::cam_blind_cols(params.kappa2);
    assert_eq!(
        r_cam.len(),
        expected_cols,
        "camera blinding length {} does not match 32 * kappa2 + 5 ({expected_cols})",
        r_cam.len()
    );
    let mut total = commit_frame_fast_acc(pixels, params, threads);
    let key_b_blind = Aes128Key::from_seed_256(seed_b_blind);
    fold_blinding_into_outer_crt2(&key_b_blind, params.kappa2, r_cam, &mut total);
    total.into_iter().map(Rq).collect()
}

/// Frame-resident fast zero-knowledge camera signer from a deterministic 64-byte `cam_blind_seed`,
/// expanding `r_cam` via [`crate::zk::sample_cam_blinding`] and zeroizing `r_cam` after
/// accumulation.
///
/// Bit-identical to [`StreamSigner::finish_zk_with_seed`] for the same inputs.
pub fn commit_frame_fast_zk_with_seed(
    pixels: &[u8],
    params: &greyhound::Params,
    seed_b_blind: &[u8; 32],
    cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    threads: usize,
) -> Vec<Rq> {
    let mut r_cam = zk::sample_cam_blinding(cam_blind_seed, zk::cam_blind_cols(params.kappa2));
    let u_v = commit_frame_fast_zk_with_blinding(pixels, params, seed_b_blind, &r_cam, threads);
    zk::zeroize_i16_polys(&mut r_cam);
    u_v
}

/// Frame-resident fast zero-knowledge camera signer sampling a fresh 64-byte OS-random
/// `cam_blind_seed`, returning `(u_v, cam_blind_seed)`.
///
/// The camera keeps `cam_blind_seed` secret from verifiers, passes it privately to the editor
/// together with the frame, and should erase its local copy via [`crate::zk::zeroize_bytes`]
/// immediately after transfer.
pub fn commit_frame_fast_zk(
    pixels: &[u8],
    params: &greyhound::Params,
    seed_b_blind: &[u8; 32],
    threads: usize,
) -> (Vec<Rq>, [u8; zk::SECRET_SEED_BYTES]) {
    let mut cam_blind_seed = [0u8; zk::SECRET_SEED_BYTES];
    zk::os_random_bytes(&mut cam_blind_seed);
    let u_v = commit_frame_fast_zk_with_seed(pixels, params, seed_b_blind, &cam_blind_seed, threads);
    (u_v, cam_blind_seed)
}

/// Profile-dispatched frame-resident camera commitment: runs unblinded [`commit_frame_fast`] when
/// `!camera.zk` (returning `(u_v, None)`) and OS-randomized [`commit_frame_fast_zk`] when
/// `camera.zk` (returning `(u_v, Some(cam_blind_seed))`).
pub fn commit_frame_fast_for_profile(
    pixels: &[u8],
    camera: &CameraProfile,
    threads: usize,
) -> (Vec<Rq>, Option<[u8; zk::SECRET_SEED_BYTES]>) {
    if camera.zk {
        let seed_b_blind = camera
            .seed_b_blind
            .as_ref()
            .expect("ZK CameraProfile must define seed_b_blind");
        let (u_v, cam_blind_seed) = commit_frame_fast_zk(pixels, &camera.params, seed_b_blind, threads);
        (u_v, Some(cam_blind_seed))
    } else {
        (commit_frame_fast(pixels, &camera.params, threads), None)
    }
}

/// Profile-dispatched frame-resident camera commitment with an explicit optional 64-byte blinding
/// seed.
///
/// Requires `Some(cam_blind_seed)` when `camera.zk == true` and `None` when `camera.zk == false`.
pub fn commit_frame_fast_for_profile_with_seed(
    pixels: &[u8],
    camera: &CameraProfile,
    cam_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    threads: usize,
) -> Vec<Rq> {
    if camera.zk {
        let seed_b_blind = camera
            .seed_b_blind
            .as_ref()
            .expect("ZK CameraProfile must define seed_b_blind");
        let blind_seed = cam_blind_seed.expect("ZK CameraProfile requires a 64-byte cam_blind_seed");
        commit_frame_fast_zk_with_seed(pixels, &camera.params, seed_b_blind, blind_seed, threads)
    } else {
        assert!(
            cam_blind_seed.is_none(),
            "non-ZK CameraProfile does not accept a camera blinding seed"
        );
        commit_frame_fast(pixels, &camera.params, threads)
    }
}

#[cfg(test)]
mod fast_tests {
    use super::*;

    fn px(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                if i % 97 < 13 { 0 } else { (s >> 33) as u8 }
            })
            .collect()
    }

    #[test]
    fn commit_frame_fast_matches_stream_signer() {
        for &(m, r, kappa, kappa2, frac) in
            &[(5usize, 3usize, 2usize, 2usize, 1.0f64), (37, 7, 3, 2, 0.83), (16, 9, 4, 3, 0.5), (40, 2, 2, 1, 0.01)]
        {
            let p = greyhound::Params {
                kappa, kappa2, m, r, seed_a: 0xA1, seed_b: 0xB2, beta_sq: 0, linf_cap: 0,
            };
            let n = ((m * r * D) as f64 * frac) as usize + 3;
            let n = n.min(m * r * D);
            let pix = px(n, m as u64 * 31 + r as u64);
            let mut s = StreamSigner::new(&p);
            s.absorb(&pix);
            let want = s.finish();
            for th in [1usize, 3, 4] {
                assert!(commit_frame_fast(&pix, &p, th) == want, "m={m} r={r} th={th}");
            }
        }
    }

    #[test]
    fn commit_frame_fast_zk_matches_stream_signer_and_reference() {
        use crate::decomp;
        use crate::profile::CAM_BV_BLIND_ROLE;
        use crate::rel::derive_matrix_seed_256;

        let cases: &[(usize, usize, usize, usize, usize)] = &[
            // (m, r, kappa, kappa2, len)
            (5, 3, 2, 2, 0),            // empty input still accumulates B_{v,blind} * r_cam
            (5, 3, 2, 2, 1),            // single byte (< D)
            (5, 3, 2, 2, 5 * 3 * D),    // full capacity
            (37, 7, 3, 2, 37 * 7 * D * 83 / 100 + 3),
            (16, 9, 4, 3, 16 * 9 * D / 2 + 17),
            (40, 2, 2, 1, 55),
            (8, 4, 12, 5, 8 * 3 * D + 19), // production (12, 5) ranks, m_cam_blind = 165
        ];

        for (case_idx, &(m, r, kappa, kappa2, len)) in cases.iter().enumerate() {
            let cam_seed = [0x30u8.wrapping_add(case_idx as u8); 32];
            let seed_b_blind = derive_matrix_seed_256(&cam_seed, 0, CAM_BV_BLIND_ROLE);
            let cam_blind_seed = [0x90u8.wrapping_add(case_idx as u8); zk::SECRET_SEED_BYTES];
            let p = greyhound::Params {
                kappa,
                kappa2,
                m,
                r,
                seed_a: 0xA100 + case_idx as u64,
                seed_b: 0xB200 + case_idx as u64,
                beta_sq: 0,
                linf_cap: 0,
            };
            let pix = px(len, (m as u64) * 37 + (r as u64) * 13 + case_idx as u64);

            // Reference: greyhound::commit + exact schoolbook B_{v,blind} * r_cam.
            let mut f = vec![[0u8; D]; m * r];
            for (idx, &b) in pix.iter().enumerate() {
                f[idx / D][idx % D] = b;
            }
            let (u_nonzk, _) = greyhound::commit(&p, &f);
            let m_blind = zk::cam_blind_cols(kappa2);
            let r_cam = zk::sample_cam_blinding(&cam_blind_seed, m_blind);
            let key_b_blind = Aes128Key::from_seed_256(&seed_b_blind);
            let mut ref_acc: Vec<[F; D]> = u_nonzk.iter().map(|elt| elt.0).collect();
            for (col, r_poly) in r_cam.iter().enumerate() {
                let r_rq = decomp::i16_poly_to_rq(r_poly);
                for row in 0..kappa2 {
                    key_b_blind.expand_ring_elt(row, col).mac_into(&r_rq, &mut ref_acc[row]);
                }
            }
            let expected: Vec<Rq> = ref_acc.into_iter().map(Rq).collect();
            assert!(expected != u_nonzk, "blinding must alter commitment (case {case_idx})");

            // StreamSigner one-shot and split-absorb ZK paths.
            let mut s_one = StreamSigner::new(&p);
            s_one.absorb(&pix);
            let u_stream_one = s_one.finish_zk_with_seed(&seed_b_blind, &cam_blind_seed);
            assert!(u_stream_one == expected, "stream one-shot ZK mismatch (case {case_idx})");

            let mut s_split = StreamSigner::new(&p);
            let mut pos = 0usize;
            while pos < pix.len() {
                let step = ((pos * 7 + 19) % 131 + 1).min(pix.len() - pos);
                s_split.absorb(&pix[pos..pos + step]);
                pos += step;
            }
            let u_stream_split = s_split.finish_zk_with_blinding(&seed_b_blind, &r_cam);
            assert!(u_stream_split == expected, "stream split ZK mismatch (case {case_idx})");

            // commit_frame_fast ZK path across threads 1, 3, 4.
            for th in [1usize, 3, 4] {
                let u_fast = commit_frame_fast_zk_with_seed(
                    &pix,
                    &p,
                    &seed_b_blind,
                    &cam_blind_seed,
                    th,
                );
                assert!(u_fast == expected, "fast ZK mismatch case={case_idx} th={th}");
            }
        }

        // OS-randomness roundtrip & profile-dispatched wrapper on a small (12, 5) test profile.
        let cam_seed = [0x55u8; 32];
        let p = greyhound::Params {
            kappa: 12,
            kappa2: 5,
            m: 4,
            r: 2,
            seed_a: 0xAA55,
            seed_b: 0xBB66,
            beta_sq: 0,
            linf_cap: 0,
        };
        let cam_zk = CameraProfile::insecure_test_zk(cam_seed, p.clone());
        let cam_plain = CameraProfile::insecure_test(cam_seed, p);
        let pix = px(4 * 2 * D, 0x1234);

        let (u_a, seed_a) = commit_frame_fast_for_profile(&pix, &cam_zk, 3);
        let seed_a = seed_a.expect("ZK profile must return cam_blind_seed");
        let (u_b, seed_b) = commit_frame_fast_for_profile(&pix, &cam_zk, 3);
        let seed_b = seed_b.expect("ZK profile must return cam_blind_seed");
        assert_ne!(seed_a, seed_b, "OS-random blinding seeds must be fresh");
        assert!(u_a != u_b, "fresh OS-random blinding must yield distinct commitments");

        // Replaying seed_a through StreamSigner produces the exact same u_v.
        let mut s = StreamSigner::new_for_profile(&cam_zk);
        s.absorb(&pix);
        let u_replay = s.finish_zk_with_seed(cam_zk.seed_b_blind.as_ref().unwrap(), &seed_a);
        assert!(u_replay == u_a);
        assert!(
            commit_frame_fast_for_profile_with_seed(&pix, &cam_zk, Some(&seed_a), 1) == u_a
        );

        // Non-ZK profile returns None seed and matches unblinded commit_frame_fast.
        let (u_plain, seed_plain) = commit_frame_fast_for_profile(&pix, &cam_plain, 3);
        assert!(seed_plain.is_none());
        assert!(u_plain == commit_frame_fast(&pix, &cam_plain.params, 1));
    }

    #[test]
    fn stream_signer_finish_and_sign_zk_and_cross_mode_rejection() {
        use crate::mldsa;
        use crate::profile::CameraSignedMsg;

        let (pk, sk) = mldsa::keypair_from_seed(&[0x61u8; mldsa::SEED_BYTES]);
        let cam_zk = CameraProfile::hc_cam_3mp_zk();
        let cam_plain = CameraProfile::hc_3mp();
        let (w, h, ch) = (16usize, 12usize, 3usize);
        let pix = px(w * h * ch, 0x7777);

        let mut s = StreamSigner::new_for_profile(&cam_zk);
        s.absorb(&pix);
        let (msg_zk, sig_zk, cam_blind_seed) = s.finish_and_sign_zk(&cam_zk, w, h, ch, &sk);
        assert_eq!(msg_zk.commitment_bytes(), 2_560);
        assert_eq!(msg_zk.camera_profile_id, cam_zk.id);
        assert_eq!(msg_zk.camera_digest, cam_zk.camera_digest);
        assert!(msg_zk.verify(&pk, &sig_zk));

        // Replaying cam_blind_seed via commit_frame_fast produces the exact signed u_v.
        let u_fast = commit_frame_fast_for_profile_with_seed(&pix, &cam_zk, Some(&cam_blind_seed), 3);
        assert!(msg_zk.u_v == u_fast);

        // Attempting to relabel a signed ZK capture as non-ZK fails ML-DSA-65 verification.
        let forged_plain = CameraSignedMsg::from_camera_profile(&cam_plain, w, h, ch, msg_zk.u_v.clone());
        assert_eq!(forged_plain.to_bytes().len(), msg_zk.to_bytes().len());
        assert!(!forged_plain.verify(&pk, &sig_zk));
    }

    #[test]
    fn camera_blinding_statistical_indistinguishability_black_vs_one_pixel() {
        use crate::field::P;
        use crate::profile::CAM_BV_BLIND_ROLE;
        use crate::rel::derive_matrix_seed_256;
        use crate::xof::Shake256;

        // Small parameters: kappa = 2, kappa2 = 1 => m_cam_blind = 32 * 1 + 5 = 37 A_4 cols.
        let p = greyhound::Params {
            kappa: 2,
            kappa2: 1,
            m: 2,
            r: 1,
            seed_a: 0x51A0_0001,
            seed_b: 0x51B0_0002,
            beta_sq: 0,
            linf_cap: 0,
        };
        let cam_seed = [0xC3u8; 32];
        let seed_b_blind = derive_matrix_seed_256(&cam_seed, 0, CAM_BV_BLIND_ROLE);

        let frame_black = vec![0u8; 2 * D];
        let mut frame_one_px = vec![0u8; 2 * D];
        frame_one_px[17] = 1; // Differs from all-black in a single pixel byte.

        // Confirm unblinded commitments strictly distinguish the 1-pixel difference.
        let u_plain_black = commit_frame_fast(&frame_black, &p, 1);
        let u_plain_one = commit_frame_fast(&frame_one_px, &p, 1);
        assert!(u_plain_black != u_plain_one);

        const SAMPLES: usize = 2_000;
        const BINS: usize = 16;
        let test_coeffs = [0usize, 17, 63];
        let mut counts_black = [[0u64; BINS]; 3];
        let mut counts_one = [[0u64; BINS]; 3];
        let mut vals_black: [Vec<u64>; 3] = [
            Vec::with_capacity(SAMPLES),
            Vec::with_capacity(SAMPLES),
            Vec::with_capacity(SAMPLES),
        ];
        let mut vals_one: [Vec<u64>; 3] = [
            Vec::with_capacity(SAMPLES),
            Vec::with_capacity(SAMPLES),
            Vec::with_capacity(SAMPLES),
        ];

        // Deterministic independent 64-byte per-capture seeds from SHAKE256 (zero test flakiness).
        let mut xof = Shake256::new();
        xof.absorb(b"zkdrk-test-cam-indist-seeds-v1");
        let mut seed_buf = [0u8; zk::SECRET_SEED_BYTES];

        for _ in 0..SAMPLES {
            xof.squeeze(&mut seed_buf);
            let u_b = commit_frame_fast_zk_with_seed(&frame_black, &p, &seed_b_blind, &seed_buf, 1);
            xof.squeeze(&mut seed_buf);
            let u_o = commit_frame_fast_zk_with_seed(&frame_one_px, &p, &seed_b_blind, &seed_buf, 1);
            for (ci, &k) in test_coeffs.iter().enumerate() {
                let vb = u_b[0].0[k].0;
                let vo = u_o[0].0[k].0;
                assert!(vb < P && vo < P);
                counts_black[ci][(vb & 0x0f) as usize] += 1;
                counts_one[ci][(vo & 0x0f) as usize] += 1;
                vals_black[ci].push(vb);
                vals_one[ci].push(vo);
            }
        }

        // Critical values at alpha = 0.01 (df = 15: chi2_0.99 = 30.58; KS_0.99 = 1.628).
        // Also check alpha = 0.05 on the primary coefficient k = 0 (chi2_0.95 = 24.996, KS_0.95 = 1.358).
        let expected = (SAMPLES as f64) / (BINS as f64);
        for ci in 0..test_coeffs.len() {
            let mut chi2_b = 0.0f64;
            let mut chi2_o = 0.0f64;
            let mut chi2_two = 0.0f64;
            for b in 0..BINS {
                let nb = counts_black[ci][b] as f64;
                let no = counts_one[ci][b] as f64;
                chi2_b += (nb - expected).powi(2) / expected;
                chi2_o += (no - expected).powi(2) / expected;
                chi2_two += (nb - no).powi(2) / (nb + no);
            }

            // Two-sample Kolmogorov-Smirnov statistic on the full 64-bit residues in [0, P).
            vals_black[ci].sort_unstable();
            vals_one[ci].sort_unstable();
            let (mut ib, mut io) = (0usize, 0usize);
            let mut max_diff = 0usize;
            while ib < SAMPLES && io < SAMPLES {
                if vals_black[ci][ib] <= vals_one[ci][io] {
                    ib += 1;
                } else {
                    io += 1;
                }
                let diff = ib.abs_diff(io);
                if diff > max_diff {
                    max_diff = diff;
                }
            }
            let d_stat = (max_diff as f64) / (SAMPLES as f64);
            let ks_scaled = d_stat * ((SAMPLES as f64) / 2.0).sqrt();

            let chi2_limit = if ci == 0 { 24.996 } else { 30.58 };
            let ks_limit = if ci == 0 { 1.358 } else { 1.628 };
            assert!(
                chi2_b < chi2_limit,
                "black frame mod-16 uniformity chi2={chi2_b:.3} >= {chi2_limit} (coeff {})",
                test_coeffs[ci]
            );
            assert!(
                chi2_o < chi2_limit,
                "one-pixel frame mod-16 uniformity chi2={chi2_o:.3} >= {chi2_limit} (coeff {})",
                test_coeffs[ci]
            );
            assert!(
                chi2_two < chi2_limit,
                "two-sample black vs 1-pixel chi2={chi2_two:.3} >= {chi2_limit} (coeff {})",
                test_coeffs[ci]
            );
            assert!(
                ks_scaled < ks_limit,
                "two-sample KS scaled={ks_scaled:.3} >= {ks_limit} (coeff {})",
                test_coeffs[ci]
            );
        }
    }

    #[test]
    fn camera_path_constant_trace_mac_counts_zero_vs_random() {
        use crate::profile::CAM_BV_BLIND_ROLE;
        use crate::rel::derive_matrix_seed_256;

        let geometries: &[(usize, usize, usize, usize, usize)] = &[
            // (m, r, kappa, kappa2, len)
            (7, 5, 4, 3, 1_000),      // partial block & partial chunk
            (8, 3, 12, 5, 8 * 3 * D), // full production (12, 5) ranks
        ];

        for &(m, r, kappa, kappa2, len) in geometries {
            let p = greyhound::Params {
                kappa,
                kappa2,
                m,
                r,
                seed_a: 0x00C0_01A0,
                seed_b: 0x00C0_01B0,
                beta_sq: 0,
                linf_cap: 0,
            };
            let cam_seed = [0x7Au8; 32];
            let seed_b_blind = derive_matrix_seed_256(&cam_seed, 0, CAM_BV_BLIND_ROLE);
            let m_blind = zk::cam_blind_cols(kappa2);
            let r_zero = vec![[0i16; D]; m_blind];
            let r_rand = zk::sample_cam_blinding(&[0x5Cu8; zk::SECRET_SEED_BYTES], m_blind);

            let frame_zero = vec![0u8; len];
            let mut frame_one = vec![0u8; len];
            frame_one[0] = 1;
            let frame_rand = px(len, 0xFACE_B00C ^ (len as u64));

            let n_blocks = len.div_ceil(D);
            let active_chunks = len.div_ceil(m * D);
            let exp_stream_inner = (n_blocks * kappa) as u64;
            let exp_fast_inner = (active_chunks * m * kappa) as u64;
            let exp_outer = (active_chunks * kappa * DIGITS_PER_COEFF * kappa2) as u64;
            let exp_blind = (m_blind * kappa2) as u64;

            // 1. StreamSigner non-ZK: all-zero vs 1-pixel vs random execute identical MAC counts.
            let (_, s_zero) = trace_counter::with_counters(|| {
                let mut s = StreamSigner::new(&p);
                s.absorb(&frame_zero);
                s.finish()
            });
            let (_, s_one) = trace_counter::with_counters(|| {
                let mut s = StreamSigner::new(&p);
                s.absorb(&frame_one);
                s.finish()
            });
            let (_, s_rand) = trace_counter::with_counters(|| {
                let mut s = StreamSigner::new(&p);
                s.absorb(&frame_rand);
                s.finish()
            });
            assert_eq!(s_zero, s_one);
            assert_eq!(s_zero, s_rand);
            assert_eq!(s_zero.inner_macs, exp_stream_inner);
            assert_eq!(s_zero.outer_macs, exp_outer);
            assert_eq!(s_zero.blind_macs, 0);

            // 2. StreamSigner ZK: all-zero frame + all-zero r_cam vs random frame + random r_cam.
            let (_, szk_zero) = trace_counter::with_counters(|| {
                let mut s = StreamSigner::new(&p);
                s.absorb(&frame_zero);
                s.finish_zk_with_blinding(&seed_b_blind, &r_zero)
            });
            let (_, szk_rand) = trace_counter::with_counters(|| {
                let mut s = StreamSigner::new(&p);
                s.absorb(&frame_rand);
                s.finish_zk_with_blinding(&seed_b_blind, &r_rand)
            });
            assert_eq!(szk_zero, szk_rand);
            assert_eq!(szk_zero.inner_macs, exp_stream_inner);
            assert_eq!(szk_zero.outer_macs, exp_outer);
            assert_eq!(szk_zero.blind_macs, exp_blind);

            // 3. commit_two_level_parallel (threads = 3): all-zero vs random.
            let (_, par_zero) =
                trace_counter::with_counters(|| commit_two_level_parallel(&frame_zero, &p, 3));
            let (_, par_rand) =
                trace_counter::with_counters(|| commit_two_level_parallel(&frame_rand, &p, 3));
            assert_eq!(par_zero, par_rand);
            assert_eq!(par_zero.inner_macs, exp_stream_inner);
            assert_eq!(par_zero.outer_macs, exp_outer);

            // 4. commit_frame_fast non-ZK & ZK across threads 1 and 3:
            //    inner MACs, outer MACs, blinding MACs, and CRT2 outer flush counts all match.
            for th in [1usize, 3] {
                let (_, f_zero) =
                    trace_counter::with_counters(|| commit_frame_fast(&frame_zero, &p, th));
                let (_, f_one) =
                    trace_counter::with_counters(|| commit_frame_fast(&frame_one, &p, th));
                let (_, f_rand) =
                    trace_counter::with_counters(|| commit_frame_fast(&frame_rand, &p, th));
                assert_eq!(f_zero, f_one, "fast non-ZK zero vs 1-px trace mismatch (th={th})");
                assert_eq!(f_zero, f_rand, "fast non-ZK zero vs rand trace mismatch (th={th})");
                assert_eq!(f_zero.inner_macs, exp_fast_inner);
                assert_eq!(f_zero.outer_macs, exp_outer);
                assert_eq!(f_zero.blind_macs, 0);
                assert!(f_zero.outer_flushes > 0);

                let (_, fzk_zero) = trace_counter::with_counters(|| {
                    commit_frame_fast_zk_with_blinding(&frame_zero, &p, &seed_b_blind, &r_zero, th)
                });
                let (_, fzk_rand) = trace_counter::with_counters(|| {
                    commit_frame_fast_zk_with_blinding(&frame_rand, &p, &seed_b_blind, &r_rand, th)
                });
                assert_eq!(fzk_zero, fzk_rand, "fast ZK zero vs rand trace mismatch (th={th})");
                assert_eq!(fzk_zero.inner_macs, exp_fast_inner);
                assert_eq!(fzk_zero.outer_macs, exp_outer);
                assert_eq!(fzk_zero.blind_macs, exp_blind);
                assert_eq!(fzk_zero.outer_flushes, f_zero.outer_flushes);
            }
        }
    }
}
