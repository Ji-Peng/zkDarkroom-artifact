//! Opt-in heap tracker for memory profiling (feature `mem-trace`).
//!
//! A binary installs [`Tracker`] as its global allocator. Every allocation is counted; each
//! allocation of at least [`BIG`] bytes is also recorded with its call stack. Whenever the live
//! total reaches a new high since the last [`reset`] at a recorded allocation, the list of live
//! recorded allocations is kept, and [`report`] prints it grouped by call site. [`interval`]
//! returns the live total and the peak since the previous call, for step-by-step timelines.
//!
//! Call-site names need debug line tables in the build (for example
//! `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::backtrace::Backtrace;
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Smallest allocation recorded with its call stack (bytes).
pub const BIG: usize = 256 << 10;

static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static IPEAK: AtomicUsize = AtomicUsize::new(0);
static SNAP_AT: AtomicUsize = AtomicUsize::new(0);

type Entry = (usize, usize, Arc<Backtrace>);
static LIVE: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
static SNAP: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

thread_local! {
    static GUARD: Cell<bool> = const { Cell::new(false) };
}

/// Run `f` unless this thread is already inside the tracker (or its TLS is gone).
fn guarded(f: impl FnOnce()) {
    let entered = GUARD.try_with(|g| !g.replace(true)).unwrap_or(false);
    if entered {
        f();
        let _ = GUARD.try_with(|g| g.set(false));
    }
}

fn add(n: usize) -> usize {
    let now = CUR.fetch_add(n, Ordering::Relaxed) + n;
    PEAK.fetch_max(now, Ordering::Relaxed);
    IPEAK.fetch_max(now, Ordering::Relaxed);
    now
}

fn record(ptr: *mut u8, size: usize) {
    guarded(|| {
        let bt = Arc::new(Backtrace::force_capture());
        let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.push((ptr as usize, size, bt));
        let now = CUR.load(Ordering::Relaxed);
        if now > SNAP_AT.load(Ordering::Relaxed) {
            SNAP_AT.store(now, Ordering::Relaxed);
            let mut snap = SNAP.lock().unwrap_or_else(|e| e.into_inner());
            snap.clear();
            snap.extend(live.iter().cloned());
        }
    });
}

fn forget(ptr: *mut u8) {
    guarded(|| {
        let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = live.iter().position(|e| e.0 == ptr as usize) {
            live.swap_remove(i);
        }
    });
}

/// Counting and call-site recording allocator over [`System`].
pub struct Tracker;

unsafe impl GlobalAlloc for Tracker {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            add(layout.size());
            if layout.size() >= BIG {
                record(p, layout.size());
            }
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            add(layout.size());
            if layout.size() >= BIG {
                record(p, layout.size());
            }
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() >= BIG {
            forget(ptr);
        }
        unsafe { System.dealloc(ptr, layout) };
        CUR.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if layout.size() >= BIG {
                forget(ptr);
            }
            CUR.fetch_sub(layout.size(), Ordering::Relaxed);
            add(new_size);
            if new_size >= BIG {
                record(p, new_size);
            }
        }
        p
    }
}

/// Live heap bytes.
pub fn current() -> usize {
    CUR.load(Ordering::Relaxed)
}

/// Peak heap bytes since the last [`reset`].
pub fn peak() -> usize {
    PEAK.load(Ordering::Relaxed)
}

/// Live heap bytes and the peak since the previous call.
pub fn interval() -> (usize, usize) {
    let now = CUR.load(Ordering::Relaxed);
    (now, IPEAK.swap(now, Ordering::Relaxed))
}

/// Restart the peak and the kept peak list at the current live total.
pub fn reset() {
    let now = CUR.load(Ordering::Relaxed);
    PEAK.store(now, Ordering::Relaxed);
    IPEAK.store(now, Ordering::Relaxed);
    guarded(|| {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        let mut snap = SNAP.lock().unwrap_or_else(|e| e.into_inner());
        SNAP_AT.store(now, Ordering::Relaxed);
        *snap = live.clone();
    });
}

/// Call site of a recorded allocation: up to `depth` frames in this workspace's sources.
fn site(bt: &Backtrace, depth: usize) -> String {
    let text = bt.to_string();
    let mut frames: Vec<String> = Vec::new();
    let mut name = "";
    for l in text.lines() {
        let l = l.trim();
        if let Some(loc) = l.strip_prefix("at ") {
            if loc.contains("/crates/") && !loc.contains("memtrace.rs") {
                let file = loc.rsplit_once("/crates/").map_or(loc, |(_, f)| f);
                let short: String = name.chars().take(48).collect();
                frames.push(format!("{short}@{file}"));
                if frames.len() == depth {
                    break;
                }
            }
        } else if let Some((_, n)) = l.split_once(": ") {
            name = n;
        }
    }
    if frames.is_empty() {
        "(outside the workspace)".to_string()
    } else {
        frames.join(" < ")
    }
}

/// Print the live recorded allocations at the peak since the last [`reset`] to stderr, grouped
/// by call site, under `label`.
pub fn report(label: &str) {
    let mut text = String::new();
    guarded(|| {
        let snap: Vec<Entry> = SNAP.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let at = SNAP_AT.load(Ordering::Relaxed);
        let mut groups: Vec<(String, usize, usize)> = Vec::new();
        let mut tracked = 0usize;
        for (_, size, bt) in &snap {
            tracked += size;
            let key = site(bt, 5);
            match groups.iter_mut().find(|g| g.0 == key) {
                Some(g) => {
                    g.1 += size;
                    g.2 += 1;
                }
                None => groups.push((key, *size, 1)),
            }
        }
        groups.sort_by_key(|g| std::cmp::Reverse(g.1));
        let mib = |b: usize| b as f64 / (1 << 20) as f64;
        text.push_str(&format!(
            "memtrace phase={label} peak_mib={:.1} snap_mib={:.1} tracked_mib={:.1} cur_mib={:.1}\n",
            mib(peak()),
            mib(at),
            mib(tracked),
            mib(current())
        ));
        for (key, size, n) in groups.iter().take(40) {
            text.push_str(&format!("memtrace   {:>9.1} MiB  x{n:<5} {key}\n", mib(*size)));
        }
    });
    eprint!("{text}");
}

/// Allocator and kernel view of the process memory (MiB): resident set (or physical footprint on
/// macOS), glibc arena bytes, free arena bytes and mmapped bytes (Linux with glibc; zeros for the
/// allocator fields elsewhere).
pub fn allocator_view() -> [usize; 4] {
    let rss = crate::multihop::procmem::rss_kib() >> 10;
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        #[repr(C)]
        struct MallInfo2 {
            arena: usize,
            ordblks: usize,
            smblks: usize,
            hblks: usize,
            hblkhd: usize,
            usmblks: usize,
            fsmblks: usize,
            uordblks: usize,
            fordblks: usize,
            keepcost: usize,
        }
        extern "C" {
            fn mallinfo2() -> MallInfo2;
        }
        // SAFETY: `mallinfo2` takes no arguments and returns a plain struct.
        let m = unsafe { mallinfo2() };
        let _ = (m.ordblks, m.smblks, m.hblks, m.usmblks, m.fsmblks, m.uordblks, m.keepcost);
        [rss, m.arena >> 20, m.fordblks >> 20, m.hblkhd >> 20]
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    [rss, 0, 0, 0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multihop::procmem;

    #[test]
    fn allocator_view_and_procmem_report_memory() {
        // Touch a small heap buffer so RSS / physical footprint is strictly positive.
        let buf = vec![1u8; 2 << 20];
        std::hint::black_box(&buf);

        let rss_kib = procmem::rss_kib();
        let hwm_kib = procmem::hwm_kib();
        let [rss_mib, _, _, _] = allocator_view();

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            assert!(rss_kib > 0, "expected positive rss_kib");
            assert!(hwm_kib >= rss_kib, "expected hwm_kib ({hwm_kib}) >= rss_kib ({rss_kib})");
            assert!(rss_mib > 0, "expected positive rss_mib in allocator_view");
        }
        #[cfg(target_os = "linux")]
        assert_eq!(procmem::peak_mode(), "phase");
        #[cfg(target_os = "macos")]
        assert_eq!(procmem::peak_mode(), "lifetime");

        procmem::reset_peak();
        let _ = (current(), peak(), interval());
        reset();
        drop(buf);
    }
}
