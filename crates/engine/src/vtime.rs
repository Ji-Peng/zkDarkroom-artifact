//! Opt-in phase timers for verifier profiling.
//!
//! A thread enables collection with [`start`]; every [`Span`] dropped on that thread adds its
//! elapsed time under `prefix_label` (the prefix is set with [`Scope`]), and [`take`] returns the
//! totals in first-seen order and disables collection again. Threads that never call [`start`]
//! pay one thread-local flag check per span. Worker threads spawned inside a span are timed as
//! part of it.

use std::cell::RefCell;
use crate::clock::Instant;

struct State {
    prefix: &'static str,
    rows: Vec<(String, f64)>,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

/// Enable collection on this thread and clear previous totals.
pub fn start() {
    STATE.with(|s| *s.borrow_mut() = Some(State { prefix: "", rows: Vec::new() }));
}

/// Totals collected since [`start`] (seconds per key), disabling collection.
pub fn take() -> Vec<(String, f64)> {
    STATE.with(|s| s.borrow_mut().take().map(|st| st.rows).unwrap_or_default())
}

/// Whether collection is enabled on this thread.
#[inline]
pub fn enabled() -> bool {
    STATE.with(|s| s.borrow().is_some())
}

/// Run `f` with collection paused on this thread; totals and prefix are kept across the call.
pub fn paused<T>(f: impl FnOnce() -> T) -> T {
    let saved = STATE.with(|s| s.borrow_mut().take());
    let out = f();
    STATE.with(|s| *s.borrow_mut() = saved);
    out
}

/// Run `f` with its own totals (inner scopes set their own prefixes) and add them to this
/// thread's totals under `outer_key`, where `key` is the inner key. No-op wrapper when
/// collection is disabled.
pub fn nested<T>(outer: &str, f: impl FnOnce() -> T) -> T {
    let saved = STATE.with(|s| s.borrow_mut().take());
    if saved.is_none() {
        return f();
    }
    start();
    let out = f();
    let rows = take();
    STATE.with(|s| *s.borrow_mut() = saved);
    for (k, v) in rows {
        STATE.with(|s| {
            if let Some(st) = s.borrow_mut().as_mut() {
                let key = format!("{outer}_{k}");
                match st.rows.iter_mut().find(|(n, _)| *n == key) {
                    Some(row) => row.1 += v,
                    None => st.rows.push((key, v)),
                }
            }
        });
    }
    out
}

/// Add `secs` under the key `prefix_label`.
pub fn add(label: &str, secs: f64) {
    STATE.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut() {
            let key = if st.prefix.is_empty() { label.to_string() } else { format!("{}_{label}", st.prefix) };
            match st.rows.iter_mut().find(|(k, _)| *k == key) {
                Some(row) => row.1 += secs,
                None => st.rows.push((key, secs)),
            }
        }
    });
}

/// Timer adding its lifetime to `label` when dropped.
pub struct Span {
    label: &'static str,
    t0: Option<Instant>,
}

/// Start a [`Span`] (inactive when collection is disabled).
#[inline]
pub fn span(label: &'static str) -> Span {
    Span { label, t0: enabled().then(Instant::now) }
}

impl Span {
    /// Stop the timer now.
    pub fn stop(self) {}
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(t0) = self.t0 {
            add(self.label, t0.elapsed().as_secs_f64());
        }
    }
}

/// Key prefix for the spans of one component; the previous prefix returns on drop.
pub struct Scope {
    prev: Option<&'static str>,
}

/// Set the key prefix of this thread until the returned [`Scope`] drops.
pub fn scope(prefix: &'static str) -> Scope {
    let prev = STATE.with(|s| s.borrow_mut().as_mut().map(|st| std::mem::replace(&mut st.prefix, prefix)));
    Scope { prev }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(p) = self.prev {
            STATE.with(|s| {
                if let Some(st) = s.borrow_mut().as_mut() {
                    st.prefix = p;
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_accumulate_under_scopes() {
        assert!(take().is_empty());
        drop(span("ignored"));
        start();
        {
            let _s = scope("a");
            add("x", 1.0);
            add("x", 2.0);
            let _t = scope("b");
            add("y", 0.5);
        }
        add("z", 0.25);
        let rows = take();
        assert_eq!(rows, vec![("a_x".to_string(), 3.0), ("b_y".to_string(), 0.5), ("z".to_string(), 0.25)]);
        assert!(!enabled());
    }
}
