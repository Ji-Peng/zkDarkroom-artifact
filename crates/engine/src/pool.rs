//! Zero-dependency persistent scoped worker pool built purely on `std`.
//!
//! Replaces repeated `std::thread::scope` OS thread creations across sum-check rounds,
//! folding levels, relation compilation, and commitment passes with a small pool of
//! reusable worker threads. The calling thread always participates as worker `0`, so
//! `threads` total parallelism wakes at most `threads - 1` background workers.
//!
//! Safety & concurrency contract:
//! - Every parallel entry point is strictly synchronous (all workers finish and release
//!   borrowed references before returning), matching `std::thread::scope`'s lifetime contract.
//! - Panics in any worker or on the calling thread are caught, all other workers are joined
//!   before unwinding, the global pool lock is released, and one panic payload is re-thrown
//!   on the calling thread (`tid == 0` takes precedence over workers; among workers the first
//!   recorded panic propagates, and surplus payloads are disposed of safely without poisoning
//!   the pool).
//! - Re-entrant calls from inside any active pool execution (both caller `tid == 0` and
//!   background workers `tid > 0`) execute inline without re-entering the pool, and concurrent
//!   external callers (e.g. parallel test runners) fall back to `std::thread::scope` when the
//!   pool is busy.
//! - Tasks/closures must be independent across `tid`s and must not wait for or synchronize
//!   with another `tid` (e.g. via a `Barrier` or spin-flag), because inline and single-thread
//!   paths execute `tid`s sequentially on one thread.

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, TryLockError};
use std::thread::{self, JoinHandle, Thread};

/// Minimum ceiling on total parallelism (caller + persistent background workers), covering
/// 128-thread servers and oversubscribed invariance tests without clamping.
const MIN_MAX_THREADS: usize = 128;
/// Hard ceiling on total parallelism (caller + persistent background workers).
const HARD_MAX_THREADS: usize = 256;
/// Short spin budget before parking when not oversubscribed (~15-30 us on modern x86/ARM),
/// bridging back-to-back sum-check rounds with zero futex syscalls while keeping idle CPU at 0%.
const WORKER_IDLE_SPINS: u32 = 2_000;
const CALLER_WAIT_SPINS: u32 = 2_000;

thread_local! {
    /// `true` on every persistent pool worker thread and on the calling thread while executing
    /// inside an active pool (or fallback) dispatch so nested parallel calls always run inline.
    static IN_POOL_SCOPE: Cell<bool> = const { Cell::new(false) };
}

struct ScopeFlagGuard(bool);

impl ScopeFlagGuard {
    #[inline]
    fn enter() -> Self {
        let prev = IN_POOL_SCOPE.with(|c| c.replace(true));
        Self(prev)
    }
}

impl Drop for ScopeFlagGuard {
    #[inline]
    fn drop(&mut self) {
        IN_POOL_SCOPE.with(|c| c.set(self.0));
    }
}

/// Maximum total parallelism (`caller + background workers`) supported by the persistent pool:
/// covers at least 128 threads and scales with `available_parallelism()` up to 256.
#[inline]
fn max_pool_threads() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let hw = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        hw.clamp(MIN_MAX_THREADS, HARD_MAX_THREADS)
    })
}

/// Clamp `threads` to `[1, max_pool_threads()]`, logging once to stderr if a caller requests
/// more threads than the pool ceiling.
#[inline]
fn clamp_threads(threads: usize) -> usize {
    #[cfg(target_arch = "wasm32")]
    let threads = { let _ = threads; 1 };
    let cap = max_pool_threads();
    if threads > cap {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!("zkd::pool: clamping requested threads={threads} to pool cap {cap}");
        }
        return cap;
    }
    threads.max(1)
}

/// Drop a panic payload without allowing a panicking `Drop` implementation to unwind out of
/// internal pool cleanup paths.
fn drop_payload_safely(payload: Box<dyn Any + Send + 'static>) {
    if let Err(nested) = catch_unwind(AssertUnwindSafe(move || drop(payload))) {
        core::mem::forget(nested);
    }
}

/// Overflow-free balanced partition of `0..count` across `nw` workers, returning `[lo, hi)`
/// for worker `tid`.
#[inline]
fn split_range(tid: usize, nw: usize, count: usize) -> (usize, usize) {
    let base = count / nw;
    let rem = count % nw;
    let lo = tid * base + tid.min(rem);
    let hi = lo + base + usize::from(tid < rem);
    (lo, hi)
}

/// Dynamic distribution of `0..count`: each worker repeatedly claims the next `batch` indices
/// from `next` and runs `f(idx)` on them. Faster cores (e.g. performance versus efficiency
/// cores) therefore take more indices. Every primitive using it writes results per index, so
/// outputs do not depend on which worker processed which index.
#[inline]
fn claim_indices(next: &AtomicUsize, count: usize, batch: usize, mut f: impl FnMut(usize)) {
    loop {
        let lo = next.fetch_add(batch, Ordering::Relaxed);
        if lo >= count {
            break;
        }
        for idx in lo..(lo + batch).min(count) {
            f(idx);
        }
    }
}

/// Claim granularity for [`claim_indices`]: about 8 claims per worker, at least one index.
#[inline]
fn claim_batch(count: usize, workers: usize) -> usize {
    (count / (workers * 8)).max(1)
}

/// Whether index-based primitives use the static contiguous split (worker `tid` always gets
/// the same index range, which keeps per-core cache contents across successive calls on
/// homogeneous cores) instead of dynamic claiming. `ZKD_POOL_DYNAMIC=1` or `=0` overrides
/// the default (dynamic on macOS for heterogeneous performance/efficiency cores, static
/// elsewhere). Outputs are identical either way.
fn pool_static() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| match std::env::var("ZKD_POOL_DYNAMIC").ok().as_deref() {
        Some("1") => false,
        Some("0") => true,
        _ => !cfg!(target_os = "macos"),
    })
}

/// Run `f(idx)` for the indices assigned to worker `tid` of `nw`: its contiguous static range,
/// or dynamically claimed batches from `next` (see [`pool_static`]).
#[inline]
fn for_assigned(
    tid: usize,
    nw: usize,
    next: &AtomicUsize,
    count: usize,
    batch: usize,
    mut f: impl FnMut(usize),
) {
    if pool_static() {
        let (lo, hi) = split_range(tid, nw, count);
        for idx in lo..hi {
            f(idx);
        }
    } else {
        claim_indices(next, count, batch, f);
    }
}

/// Number of ranges per worker used by [`par_map_range`] (`ZKD_POOL_OVERSPLIT`, default 4 on
/// macOS and 1 elsewhere). Splitting into more ranges than workers lets dynamically scheduled
/// workers absorb speed differences between core types; callers combine partial results with
/// exact (modular or integer) arithmetic, so the output does not depend on the split.
fn range_oversplit() -> usize {
    static K: OnceLock<usize> = OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("ZKD_POOL_OVERSPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&k| k >= 1)
            .unwrap_or(if cfg!(target_os = "macos") { 4 } else { 1 })
            .min(64)
    })
}

/// Minimum dense buffer size (4 MiB) advised with Linux `MADV_HUGEPAGE`.
///
/// Buffers of at least 4 MiB span at least one full 2 MiB-aligned region regardless of allocator
/// header offset, cutting minor page faults on dense buffers without extending the VMA.
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
const THP_MIN_BYTES: usize = 4 << 20;

/// Advise the Linux kernel to back a freshly allocated dense buffer of at least 4 MiB with
/// transparent huge pages (`MADV_HUGEPAGE`). No-op on smaller buffers and non-Linux targets.
#[inline]
fn advise_hugepage_raw(ptr: *mut u8, bytes: usize) {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        if bytes < THP_MIN_BYTES || ptr.is_null() {
            return;
        }
        // `MADV_HUGEPAGE` from Linux `<asm-generic/mman-common.h>` (identical on x86_64 and aarch64).
        const MADV_HUGEPAGE: core::ffi::c_int = 14;
        extern "C" {
            fn getpagesize() -> core::ffi::c_int;
            fn madvise(
                addr: *mut core::ffi::c_void,
                length: usize,
                advice: core::ffi::c_int,
            ) -> core::ffi::c_int;
        }
        static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
        let page = *PAGE_SIZE.get_or_init(|| {
            // SAFETY: `getpagesize` takes no pointers and returns the system page size.
            let p = unsafe { getpagesize() };
            if p > 0 && (p as usize).is_power_of_two() {
                p as usize
            } else {
                4096
            }
        });
        let addr = ptr as usize;
        let aligned_start = addr & !(page - 1);
        let aligned_len = addr.saturating_add(bytes).saturating_sub(aligned_start);
        if aligned_len >= THP_MIN_BYTES {
            // SAFETY: `[aligned_start, aligned_start + aligned_len)` lies within mapped pages of
            // the current allocation; `madvise` is advisory and never mutates memory contents.
            let _ = unsafe {
                madvise(aligned_start as *mut core::ffi::c_void, aligned_len, MADV_HUGEPAGE)
            };
        }
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = (ptr, bytes);
    }
}

/// A vector of `n` values of `T` whose bytes are all zero, obtained from `alloc_zeroed`.
///
/// Large requests are served by fresh zero pages of the operating system, so the caller does
/// not fill the buffer serially: each page is faulted in by the thread that first writes it,
/// which spreads the first-touch cost over the workers of the pass that fills the buffer.
/// On Linux, buffers of at least 4 MiB are advised with `MADV_HUGEPAGE`.
///
/// # Safety
/// The all-zero bit pattern must be a valid value of `T`, and `T` must not be zero-sized.
pub(crate) unsafe fn zeroed_vec<T>(n: usize) -> Vec<T> {
    use std::alloc::{alloc_zeroed, handle_alloc_error, Layout};
    assert!(std::mem::size_of::<T>() > 0, "zeroed_vec does not support zero-sized types");
    if n == 0 {
        return Vec::new();
    }
    let layout = Layout::array::<T>(n).expect("zeroed_vec size overflows isize");
    // SAFETY: `layout` has non-zero size; the pointer is checked for null below.
    let ptr = unsafe { alloc_zeroed(layout) } as *mut T;
    if ptr.is_null() {
        handle_alloc_error(layout);
    }
    advise_hugepage_raw(ptr as *mut u8, layout.size());
    // SAFETY: `ptr` comes from the global allocator with the layout of `[T; n]`, and all `n`
    // elements are initialized to the all-zero pattern, which the caller guarantees is valid.
    unsafe { Vec::from_raw_parts(ptr, n, n) }
}

/// Hint the OS scheduler to keep prover/verifier worker threads on performance cores.
///
/// macOS has no CPU affinity API; setting `QOS_CLASS_USER_INTERACTIVE` via
/// `pthread_set_qos_class_self_np` schedules workers on performance cores rather than efficiency
/// cores. No-op on other operating systems.
#[inline]
fn set_worker_qos() {
    #[cfg(target_os = "macos")]
    {
        // `QOS_CLASS_USER_INTERACTIVE` from `<sys/qos.h>`.
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: updates only the calling thread's scheduling QoS class.
        let _ = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
    }
}

/// Return the allocator's free heap pages to the operating system (glibc `malloc_trim`; no-op
/// elsewhere). Called before the prover's largest allocations, so pages freed by earlier passes
/// (held in per-thread arenas) do not stay resident beside them.
pub fn release_free_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: glibc's `malloc_trim` only releases free heap pages; it takes no pointers.
        unsafe {
            malloc_trim(0);
        }
    }
}

/// Chunk length for callers that pre-split `len` items into slices for the index-based
/// primitives: one chunk per worker times [`range_oversplit`] (so `ceil(len / workers)` unless
/// over-splitting is on). With more chunks than workers, dynamically claiming workers even out
/// speed differences between core types. Callers must not assume at most `workers` chunks.
pub fn split_len(len: usize, workers: usize) -> usize {
    let parts = split_parts(len, workers);
    len.div_ceil(parts)
}

/// Number of parts [`split_len`] aims for: `workers` times [`range_oversplit`], at most `len`
/// and at least one.
pub fn split_parts(len: usize, workers: usize) -> usize {
    workers.max(1).saturating_mul(range_oversplit()).min(len.max(1))
}

#[derive(Clone, Copy)]
struct Job {
    run: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    num_workers: usize,
}

impl Default for Job {
    fn default() -> Self {
        unsafe fn noop(_: *const (), _: usize, _: usize) {}
        Self { run: noop, ctx: core::ptr::null(), num_workers: 1 }
    }
}

#[repr(align(64))]
struct WorkerSlot {
    generation: AtomicU64,
    parked: AtomicBool,
}

impl WorkerSlot {
    fn new() -> Self {
        Self { generation: AtomicU64::new(0), parked: AtomicBool::new(false) }
    }
}

struct SharedState {
    job: UnsafeCell<Job>,
    remaining: AtomicUsize,
    caller_waiting: AtomicBool,
    oversubscribed: AtomicBool,
    done_mu: Mutex<()>,
    done_cv: Condvar,
    panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
}

// SAFETY: `job` is written solely by the thread holding the pool lock while `remaining == 0`
// and read by workers only after observing a new `generation` with Acquire/SeqCst ordering.
unsafe impl Send for SharedState {}
unsafe impl Sync for SharedState {}

/// Drop guard guaranteeing a background worker always decrements `remaining` and wakes a
/// waiting coordinator even if cleanup unwinds.
struct WorkerFinishGuard<'a> {
    shared: &'a SharedState,
}

impl Drop for WorkerFinishGuard<'_> {
    fn drop(&mut self) {
        if self.shared.remaining.fetch_sub(1, Ordering::SeqCst) == 1
            && self.shared.caller_waiting.load(Ordering::SeqCst)
        {
            let _guard =
                self.shared.done_mu.lock().unwrap_or_else(PoisonError::into_inner);
            self.shared.done_cv.notify_one();
        }
    }
}

struct WorkerEntry {
    slot: Arc<WorkerSlot>,
    thread: Thread,
    _handle: JoinHandle<()>,
}

struct PoolInner {
    shared: Arc<SharedState>,
    workers: Vec<WorkerEntry>,
    generation: u64,
    hw_threads: usize,
}

impl PoolInner {
    fn new() -> Self {
        let hw_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let shared = Arc::new(SharedState {
            job: UnsafeCell::new(Job::default()),
            remaining: AtomicUsize::new(0),
            caller_waiting: AtomicBool::new(false),
            oversubscribed: AtomicBool::new(false),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            panic_payload: Mutex::new(None),
        });
        Self { shared, workers: Vec::new(), generation: 0, hw_threads }
    }

    fn ensure_workers(&mut self, needed: usize) {
        let target = needed.min(max_pool_threads() - 1);
        while self.workers.len() < target {
            let worker_id = self.workers.len() + 1;
            let slot = Arc::new(WorkerSlot::new());
            let slot_clone = Arc::clone(&slot);
            let shared = Arc::clone(&self.shared);
            let handle = thread::Builder::new()
                .name(format!("zkdrk-pool-{worker_id}"))
                .spawn(move || worker_loop(worker_id, slot_clone, shared))
                .expect("failed to spawn persistent worker pool thread");
            let thread = handle.thread().clone();
            self.workers.push(WorkerEntry { slot, thread, _handle: handle });
        }
    }

    /// Dispatch `f(tid, num_workers)` across `num_workers` threads and join all workers before
    /// returning. Returns any panic payload to be re-thrown by the caller AFTER releasing the
    /// global pool lock so a user panic never poisons the pool mutex.
    fn run_broadcast<F: Fn(usize, usize) + Sync>(
        &mut self,
        num_workers: usize,
        f: &F,
    ) -> Option<Box<dyn Any + Send + 'static>> {
        let bg = num_workers - 1;
        self.ensure_workers(bg);

        let oversub = num_workers > self.hw_threads;
        self.shared.oversubscribed.store(oversub, Ordering::Relaxed);
        let stale = self
            .shared
            .panic_payload
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(p) = stale {
            drop_payload_safely(p);
        }

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            tid: usize,
            num_workers: usize,
        ) {
            let f = &*(ctx as *const F);
            f(tid, num_workers);
        }

        // SAFETY: Pool lock is held and `remaining == 0`, so no worker is reading `job`.
        unsafe {
            *self.shared.job.get() = Job {
                run: trampoline::<F>,
                ctx: (f as *const F) as *const (),
                num_workers,
            };
        }

        self.generation = self.generation.wrapping_add(1).max(1);
        let gen = self.generation;
        self.shared.remaining.store(bg, Ordering::Release);

        // Publish `gen` to workers `0..bg` and unpark any that went to sleep.
        for w in &self.workers[..bg] {
            w.slot.generation.store(gen, Ordering::SeqCst);
            if w.slot.parked.load(Ordering::SeqCst) {
                w.thread.unpark();
            }
        }

        // Calling thread executes worker 0 with `IN_POOL_SCOPE = true` (so nested calls on tid 0
        // run inline rather than spawning OS threads) and catches panics so we always join first.
        let caller_res = {
            let _scope_guard = ScopeFlagGuard::enter();
            catch_unwind(AssertUnwindSafe(|| f(0, num_workers)))
        };

        // Wait for all `bg` background workers to finish.
        let spin_limit = if oversub { 32 } else { CALLER_WAIT_SPINS };
        let mut spins = 0u32;
        while self.shared.remaining.load(Ordering::Acquire) > 0 {
            if spins < spin_limit {
                core::hint::spin_loop();
                spins += 1;
            } else {
                let mut guard = self
                    .shared
                    .done_mu
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                self.shared.caller_waiting.store(true, Ordering::SeqCst);
                while self.shared.remaining.load(Ordering::SeqCst) > 0 {
                    guard = self
                        .shared
                        .done_cv
                        .wait(guard)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                self.shared.caller_waiting.store(false, Ordering::Relaxed);
                break;
            }
        }

        // Clear the erased context pointer before returning.
        unsafe {
            *self.shared.job.get() = Job::default();
        }

        let worker_panic = self
            .shared
            .panic_payload
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Err(payload) = caller_res {
            if let Some(wp) = worker_panic {
                drop_payload_safely(wp);
            }
            return Some(payload);
        }
        worker_panic
    }
}

fn worker_loop(worker_id: usize, slot: Arc<WorkerSlot>, shared: Arc<SharedState>) {
    set_worker_qos();
    IN_POOL_SCOPE.with(|c| c.set(true));
    let mut seen_gen = 0u64;

    loop {
        let mut g = slot.generation.load(Ordering::Acquire);
        if g == seen_gen {
            let spin_limit =
                if shared.oversubscribed.load(Ordering::Relaxed) { 0 } else { WORKER_IDLE_SPINS };
            for _ in 0..spin_limit {
                core::hint::spin_loop();
                g = slot.generation.load(Ordering::Acquire);
                if g != seen_gen {
                    break;
                }
            }
        }

        while g == seen_gen {
            slot.parked.store(true, Ordering::SeqCst);
            g = slot.generation.load(Ordering::SeqCst);
            if g != seen_gen {
                slot.parked.store(false, Ordering::Relaxed);
                break;
            }
            thread::park();
            slot.parked.store(false, Ordering::Relaxed);
            g = slot.generation.load(Ordering::Acquire);
        }
        seen_gen = g;

        let _finish = WorkerFinishGuard { shared: &shared };

        // SAFETY: `g != seen_gen` synchronizes with the coordinator's write to `shared.job`.
        let job = unsafe { *shared.job.get() };
        let res = catch_unwind(AssertUnwindSafe(|| unsafe {
            (job.run)(job.ctx, worker_id, job.num_workers);
        }));
        if let Err(payload) = res {
            let mut guard = shared
                .panic_payload
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if guard.is_none() {
                *guard = Some(payload);
                drop(guard);
            } else {
                drop(guard);
                drop_payload_safely(payload);
            }
        }
    }
}

fn global_pool() -> &'static Mutex<PoolInner> {
    static POOL: OnceLock<Mutex<PoolInner>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(PoolInner::new()))
}

/// Execute `f(worker_id, num_workers)` across `num_workers = clamp_threads(threads)` threads
/// using the persistent worker pool.
///
/// Closures must be independent across `tid`s: `f(tid, num_workers)` must **not** block or spin
/// waiting for another `tid` (e.g. via a `Barrier`), because nested calls and `threads <= 1`
/// execute all `tid`s sequentially on the calling thread.
pub(crate) fn broadcast<F: Fn(usize, usize) + Sync>(threads: usize, f: F) {
    let num_workers = clamp_threads(threads);
    if num_workers <= 1 {
        f(0, 1);
        return;
    }

    if IN_POOL_SCOPE.with(|c| c.get()) {
        for tid in 0..num_workers {
            f(tid, num_workers);
        }
        return;
    }

    #[cfg(target_os = "macos")]
    {
        thread_local! {
            static CALLER_QOS_SET: Cell<bool> = const { Cell::new(false) };
        }
        CALLER_QOS_SET.with(|set| {
            if !set.replace(true) {
                set_worker_qos();
            }
        });
    }

    let pool_guard = match global_pool().try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    };

    if let Some(mut pool) = pool_guard {
        let panic_payload = pool.run_broadcast(num_workers, &f);
        // Release the global pool lock BEFORE resuming unwind so the mutex is never poisoned.
        drop(pool);
        if let Some(payload) = panic_payload {
            resume_unwind(payload);
        }
    } else {
        // Pool is held by another concurrent caller (e.g. parallel test runner):
        // fall back cleanly to `std::thread::scope` without blocking. Mark all participating
        // threads as inside a pool scope so nested calls execute inline.
        // Worker panics are caught inside each scoped thread so that a payload whose `Drop`
        // panics never reaches the scope's own join logic (which would abort the process);
        // the first payload is re-thrown after all threads have joined.
        let f_ref = &f;
        let mut payloads: Vec<Box<dyn Any + Send + 'static>> = Vec::new();
        let caller_result = thread::scope(|scope| {
            let handles: Vec<_> = (1..num_workers)
                .map(|tid| {
                    scope.spawn(move || {
                        set_worker_qos();
                        let _scope_guard = ScopeFlagGuard::enter();
                        catch_unwind(AssertUnwindSafe(|| f_ref(tid, num_workers))).err()
                    })
                })
                .collect();
            let caller = {
                let _scope_guard = ScopeFlagGuard::enter();
                catch_unwind(AssertUnwindSafe(|| f_ref(0, num_workers)))
            };
            for h in handles {
                if let Ok(Some(p)) = h.join() {
                    payloads.push(p);
                }
            }
            caller
        });
        let mut first = caller_result.err();
        for p in payloads {
            if first.is_none() {
                first = Some(p);
            } else {
                drop_payload_safely(p);
            }
        }
        if let Some(p) = first {
            resume_unwind(p);
        }
    }
}

struct SyncMutPtr<T>(*mut T);
impl<T> Clone for SyncMutPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SyncMutPtr<T> {}
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

/// Execute `f(idx)` for `idx in 0..count` across up to `threads` persistent workers, returning
/// outputs in exact `0..count` order.
pub fn par_map<T: Send, F: Fn(usize) -> T + Sync>(
    threads: usize,
    count: usize,
    f: F,
) -> Vec<T> {
    if count == 0 {
        return Vec::new();
    }
    let workers = clamp_threads(threads).min(count);
    if workers <= 1 {
        return (0..count).map(f).collect();
    }

    let mut slots: Vec<Option<T>> = (0..count).map(|_| None).collect();
    let base = SyncMutPtr(slots.as_mut_ptr());
    let f_ref = &f;
    let next = AtomicUsize::new(0);
    let batch = claim_batch(count, workers);
    broadcast(workers, |tid, nw| {
        let ptr = base;
        for_assigned(tid, nw, &next, count, batch, |idx| {
            let val = f_ref(idx);
            // SAFETY: Each `idx` is claimed by exactly one worker and lies within `0..count`.
            unsafe {
                *ptr.0.add(idx) = Some(val);
            }
        });
    });
    slots.into_iter().map(|opt| opt.expect("worker output missing")).collect()
}

/// Partition `0..len` into contiguous non-empty ranges `[lo, hi)` (one per worker, times
/// [`range_oversplit`]) and run `f(lo, hi)` across persistent workers, returning per-range
/// results in ascending range order.
pub fn par_map_range<T: Send, F: Fn(usize, usize) -> T + Sync>(
    threads: usize,
    len: usize,
    f: F,
) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    let workers = clamp_threads(threads).min(len);
    if workers <= 1 {
        return vec![f(0, len)];
    }
    let ranges = workers.saturating_mul(range_oversplit()).min(len);
    let chunk = len.div_ceil(ranges);
    let tasks = len.div_ceil(chunk);
    par_map(workers, tasks, |w| {
        let lo = w * chunk;
        let hi = (lo + chunk).min(len);
        f(lo, hi)
    })
}

/// Split `slice` into chunks of at most `chunk_len` elements and execute `f(chunk_idx, subslice)`
/// in parallel across up to `threads` persistent workers with zero heap allocation.
pub fn par_chunks_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    threads: usize,
    slice: &mut [T],
    chunk_len: usize,
    f: F,
) {
    assert!(chunk_len > 0, "chunk_len must be positive");
    let len = slice.len();
    if len == 0 {
        return;
    }
    let num_chunks = len.div_ceil(chunk_len);
    let workers = clamp_threads(threads).min(num_chunks);
    if workers <= 1 {
        for (idx, ch) in slice.chunks_mut(chunk_len).enumerate() {
            f(idx, ch);
        }
        return;
    }

    let base = SyncMutPtr(slice.as_mut_ptr());
    let f_ref = &f;
    let next = AtomicUsize::new(0);
    let batch = claim_batch(num_chunks, workers);
    broadcast(workers, |tid, nw| {
        let ptr = base;
        for_assigned(tid, nw, &next, num_chunks, batch, |c| {
            let start = c * chunk_len;
            let n = (len - start).min(chunk_len);
            // SAFETY: Chunk ranges `[start..start+n)` are disjoint across all `c` and in bounds,
            // and each `c` is claimed by exactly one worker.
            let sub = unsafe { core::slice::from_raw_parts_mut(ptr.0.add(start), n) };
            f_ref(c, sub);
        });
    });
}

/// Execute `f(idx, item)` for each `(idx, item)` in `items` across up to `threads` persistent
/// workers. Safe for items containing non-`'static` mutable slice borrows.
pub fn par_for_each<Item: Send, F: Fn(usize, Item) + Sync>(
    threads: usize,
    items: Vec<Item>,
    f: F,
) {
    let count = items.len();
    if count == 0 {
        return;
    }
    let workers = clamp_threads(threads).min(count);
    if workers <= 1 {
        for (idx, item) in items.into_iter().enumerate() {
            f(idx, item);
        }
        return;
    }

    let mut slots: Vec<Option<Item>> = items.into_iter().map(Some).collect();
    let base = SyncMutPtr(slots.as_mut_ptr());
    let f_ref = &f;
    let next = AtomicUsize::new(0);
    let batch = claim_batch(count, workers);
    broadcast(workers, |tid, nw| {
        let ptr = base;
        for_assigned(tid, nw, &next, count, batch, |idx| {
            // SAFETY: Each `idx` is claimed by exactly one worker and lies within `0..count`.
            let item = unsafe { (*ptr.0.add(idx)).take().expect("work item missing") };
            f_ref(idx, item);
        });
    });
}

/// Execute `f(idx, item) -> Out` for each `(idx, item)` in `items` across up to `threads`
/// persistent workers, returning results in exact `0..items.len()` order.
pub fn par_map_items<Item: Send, Out: Send, F: Fn(usize, Item) -> Out + Sync>(
    threads: usize,
    items: Vec<Item>,
    f: F,
) -> Vec<Out> {
    let count = items.len();
    if count == 0 {
        return Vec::new();
    }
    let workers = clamp_threads(threads).min(count);
    if workers <= 1 {
        return items.into_iter().enumerate().map(|(i, it)| f(i, it)).collect();
    }

    let mut in_slots: Vec<Option<Item>> = items.into_iter().map(Some).collect();
    let mut out_slots: Vec<Option<Out>> = (0..count).map(|_| None).collect();
    let in_base = SyncMutPtr(in_slots.as_mut_ptr());
    let out_base = SyncMutPtr(out_slots.as_mut_ptr());
    let f_ref = &f;
    let next = AtomicUsize::new(0);
    let batch = claim_batch(count, workers);
    broadcast(workers, |tid, nw| {
        let ip = in_base;
        let op = out_base;
        for_assigned(tid, nw, &next, count, batch, |idx| {
            // SAFETY: Each `idx` is claimed by exactly one worker and lies within `0..count`.
            let item = unsafe { (*ip.0.add(idx)).take().expect("work item missing") };
            let out = f_ref(idx, item);
            unsafe {
                *op.0.add(idx) = Some(out);
            }
        });
    });
    out_slots.into_iter().map(|opt| opt.expect("worker output missing")).collect()
}

/// Allocate a `Vec<MaybeUninit<T>>` of length `len` without zero-filling its backing pages.
///
/// Parallel writers can then first-touch and initialize disjoint sub-slices concurrently, avoiding
/// single-threaded minor page-fault storms on large buffers. On Linux, buffers of at least 4 MiB
/// are advised with `MADV_HUGEPAGE`.
#[inline]
pub fn alloc_uninit_vec<T>(len: usize) -> Vec<core::mem::MaybeUninit<T>> {
    let mut v = Vec::with_capacity(len);
    advise_hugepage_raw(
        v.as_mut_ptr() as *mut u8,
        len.saturating_mul(std::mem::size_of::<T>()),
    );
    // SAFETY: `MaybeUninit<T>` requires no initialization and `v.capacity() >= len`.
    unsafe { v.set_len(len) };
    v
}

/// Convert a fully initialized `Vec<MaybeUninit<T>>` into `Vec<T>` with zero copies.
///
/// # Safety
/// Every element `0..v.len()` must have been initialized before calling this function.
#[inline]
pub unsafe fn assume_init_vec<T>(v: Vec<core::mem::MaybeUninit<T>>) -> Vec<T> {
    let mut md = core::mem::ManuallyDrop::new(v);
    // SAFETY: Caller guarantees every element is initialized; `MaybeUninit<T>` is
    // `#[repr(transparent)]` with identical layout to `T`.
    unsafe { Vec::from_raw_parts(md.as_mut_ptr() as *mut T, md.len(), md.capacity()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Serialize `pool::tests` that assert pool-thread identity so parallel `cargo test`
    /// execution never collides on `try_lock()` and takes the `thread::scope` fallback.
    fn serial_test_guard() -> std::sync::MutexGuard<'static, ()> {
        static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        TEST_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    #[test]
    fn pool_handles_varying_thread_counts_nested_calls_and_skip_generations() {
        let _guard = serial_test_guard();
        // Alternate small, large, and oversubscribed thread counts to exercise generation skips.
        for &th in &[1usize, 32, 2, 16, 3, 64, 7, 1, 32, 4] {
            let mapped = par_map(th, 137, |i| i * i + 3);
            let expected: Vec<usize> = (0..137).map(|i| i * i + 3).collect();
            assert_eq!(mapped, expected, "par_map mismatch at th={th}");

            let mut buf = vec![0usize; 257];
            par_chunks_mut(th, &mut buf, 17, |cid, sl| {
                for (off, dst) in sl.iter_mut().enumerate() {
                    *dst = cid * 17 + off + 1;
                }
            });
            for (i, &v) in buf.iter().enumerate() {
                assert_eq!(v, i + 1, "par_chunks_mut mismatch at th={th} i={i}");
            }

            // Nested call inside a worker must execute cleanly without deadlocking.
            let nested = par_map(th, 8, |outer| {
                let inner = par_map(th, 5, |k| outer * 10 + k);
                inner.into_iter().sum::<usize>()
            });
            let expected_nested: Vec<usize> =
                (0..8).map(|o| (0..5).map(|k| o * 10 + k).sum()).collect();
            assert_eq!(nested, expected_nested, "nested par_map mismatch at th={th}");
        }
    }

    /// Assert that `par_map(n, n, ...)` dispatches `tid 1..n` onto persistent `zkd-pool-*`
    /// worker threads (tolerating transient contention if another module's test briefly holds the
    /// global pool during full-crate parallel `cargo test`).
    fn assert_pool_workers_active(n: usize, ctx: &str) {
        assert!(!global_pool().is_poisoned(), "global pool mutex must not be poisoned ({ctx})");
        let mut last_names = Vec::new();
        // Other tests may hold the global pool for a while (the call then falls back to scoped
        // threads), especially on small CI machines: retry with short sleeps up to a deadline.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            // `broadcast` pins work to worker ids (the index-based primitives claim indices
            // dynamically, so the caller may legitimately process any index).
            let slots: Vec<Mutex<Option<String>>> = (0..n).map(|_| Mutex::new(None)).collect();
            broadcast(n, |tid, _| {
                *slots[tid].lock().unwrap() = thread::current().name().map(str::to_owned);
            });
            let names: Vec<Option<String>> =
                slots.into_iter().map(|m| m.into_inner().unwrap()).collect();
            if names[1..].iter().all(|nm| nm.as_deref().unwrap_or("").starts_with("zkdrk-pool-")) {
                return;
            }
            last_names = names;
            thread::sleep(Duration::from_millis(2));
        }
        panic!(
            "{ctx}: expected persistent zkd-pool-* workers for tids 1..{n}, got {:?}",
            last_names
        );
    }

    #[test]
    fn pool_not_disabled_after_panic() {
        let _guard = serial_test_guard();

        // Worker panic propagates without poisoning or disabling the global pool.
        let res = catch_unwind(|| {
            let _ = par_map(4, 16, |i| {
                if i == 11 {
                    panic!("intentional worker panic");
                }
                i
            });
        });
        assert!(res.is_err(), "worker panic must propagate to caller");
        assert_pool_workers_active(4, "after worker panic");

        // Caller (tid 0) panic also leaves the persistent pool active and unpoisoned.
        let res_caller = catch_unwind(|| {
            let _ = par_map(4, 4, |i| {
                if i == 0 {
                    panic!("intentional caller panic");
                }
                i
            });
        });
        assert!(res_caller.is_err(), "caller panic must propagate");
        assert_pool_workers_active(4, "after caller panic");
    }

    #[test]
    fn caller_panic_joins_workers_before_unwind() {
        let _guard = serial_test_guard();
        let done = AtomicUsize::new(0);
        let mut buf = vec![0u8; 64];
        let r = catch_unwind(AssertUnwindSafe(|| {
            par_chunks_mut(4, &mut buf, 16, |c, s| {
                if c == 0 {
                    panic!("caller panic while workers active");
                }
                thread::sleep(Duration::from_millis(1));
                s.fill(1);
                done.fetch_add(1, Ordering::SeqCst);
            });
        }));
        assert!(r.is_err());
        assert_eq!(done.load(Ordering::SeqCst), 3);
        assert!(buf[16..].iter().all(|&b| b == 1));
    }

    #[test]
    fn surplus_payload_with_panicking_drop_does_not_hang() {
        let _guard = serial_test_guard();

        struct Bad;
        impl Drop for Bad {
            fn drop(&mut self) {
                panic!("panicking Drop on surplus payload");
            }
        }

        // Two workers panic with `Bad`: the surplus payload is dropped inside worker cleanup
        // and must not kill the worker or leave `remaining` stuck.
        let r1 = catch_unwind(|| {
            broadcast(3, |t, _| {
                if t > 0 {
                    std::panic::panic_any(Bad);
                }
            });
        });
        assert!(r1.is_err());
        // Forget the returned `Box<Bad>` so dropping it on the test thread does not re-panic.
        if let Err(p) = r1 {
            core::mem::forget(p);
        }

        // Caller AND worker both panic with `Bad`: surplus worker payload is disposed safely.
        let r2 = catch_unwind(|| {
            broadcast(3, |t, _| {
                if t < 2 {
                    std::panic::panic_any(Bad);
                }
            });
        });
        assert!(r2.is_err());
        if let Err(p) = r2 {
            core::mem::forget(p);
        }

        // Pool must still execute on persistent workers afterward.
        assert_pool_workers_active(3, "after panicking-Drop payloads");
    }

    #[test]
    fn nested_calls_from_all_tids_run_inline() {
        let _guard = serial_test_guard();
        assert_pool_workers_active(4, "before nested call check");

        let results = par_map(4, 4, |_| {
            let outer_id = thread::current().id();
            let inner_ids = par_map(4, 4, |_| thread::current().id());
            (outer_id, inner_ids)
        });

        for (tid, (outer_id, inner_ids)) in results.iter().enumerate() {
            assert!(
                inner_ids.iter().all(|id| id == outer_id),
                "nested call from outer tid {tid} spawned extra threads: outer={outer_id:?} inner={inner_ids:?}"
            );
        }
    }

    #[test]
    fn cap_covers_at_least_128_threads_and_split_range_is_exact() {
        assert!(max_pool_threads() >= 128);
        assert!(max_pool_threads() <= HARD_MAX_THREADS);
        for &(nw, count) in &[(1usize, 1usize), (3, 10), (7, 100), (128, 128), (128, 1000)] {
            let mut prev = 0usize;
            for tid in 0..nw {
                let (lo, hi) = split_range(tid, nw, count);
                assert_eq!(lo, prev);
                assert!(hi >= lo);
                prev = hi;
            }
            assert_eq!(prev, count);
        }
    }

    #[test]
    fn large_zeroed_and_uninit_vecs_preserve_contents() {
        // 6 MiB (> 4 MiB THP threshold) exercises `advise_hugepage_raw` on Linux.
        const WORDS: usize = (6 << 20) / std::mem::size_of::<u64>();
        // SAFETY: `u64` is valid at the all-zero bit pattern.
        let z: Vec<u64> = unsafe { zeroed_vec(WORDS) };
        assert_eq!(z.len(), WORDS);
        assert_eq!(z[0], 0);
        assert_eq!(z[WORDS / 2], 0);
        assert_eq!(z[WORDS - 1], 0);

        let mut u = alloc_uninit_vec::<u64>(WORDS);
        par_chunks_mut(4, &mut u, 1 << 16, |ci, chunk| {
            let base = (ci * (1 << 16)) as u64;
            for (i, slot) in chunk.iter_mut().enumerate() {
                slot.write(base + i as u64);
            }
        });
        // SAFETY: every element was written above.
        let filled = unsafe { assume_init_vec(u) };
        assert_eq!(filled[0], 0);
        assert_eq!(filled[WORDS / 2], (WORDS / 2) as u64);
        assert_eq!(filled[WORDS - 1], (WORDS - 1) as u64);
    }
}
