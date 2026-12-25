//! Lightweight `tracing` subscriber that prints per-phase wall durations to stderr.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

struct SpanEntry {
    name: &'static str,
    depth: usize,
    start: Instant,
}

/// Minimal `tracing::Subscriber` recording span wall times and emitting them to stderr on close.
pub struct PhaseTimerSubscriber {
    next_id: AtomicU64,
    min_level: Level,
    spans: Mutex<HashMap<u64, SpanEntry>>,
    depth: Mutex<usize>,
}

impl PhaseTimerSubscriber {
    /// Create a phase timer recording spans at `min_level` or higher priority (e.g., `Level::DEBUG`).
    pub fn new(min_level: Level) -> Self {
        Self {
            next_id: AtomicU64::new(1),
            min_level,
            spans: Mutex::new(HashMap::new()),
            depth: Mutex::new(0),
        }
    }

    /// Install as the global tracing subscriber (ignores error if already set).
    pub fn install(min_level: Level) {
        let _ = tracing::subscriber::set_global_default(Self::new(min_level));
    }
}

impl Subscriber for PhaseTimerSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        *metadata.level() <= self.min_level
    }

    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let raw = self.next_id.fetch_add(1, Ordering::Relaxed);
        let depth = {
            let mut d = self.depth.lock().unwrap();
            let cur = *d;
            *d = cur.saturating_add(1);
            cur
        };
        let entry = SpanEntry {
            name: span.metadata().name(),
            depth,
            start: Instant::now(),
        };
        self.spans.lock().unwrap().insert(raw, entry);
        Id::from_u64(raw)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, _event: &Event<'_>) {}

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}

    fn try_close(&self, id: Id) -> bool {
        if let Some(entry) = self.spans.lock().unwrap().remove(&id.into_u64()) {
            let mut d = self.depth.lock().unwrap();
            *d = d.saturating_sub(1);
            let ms = entry.start.elapsed().as_secs_f64() * 1_000.0;
            if ms >= 1.0 {
                let indent = "  ".repeat(entry.depth.min(8));
                eprintln!("[phase] {indent}{}: {ms:.2} ms", entry.name);
            }
        }
        true
    }
}
