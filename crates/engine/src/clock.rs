//! Monotonic clock used by the verifier and its profiling spans.

#[cfg(not(target_arch = "wasm32"))]
pub use std::time::Instant;

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
pub struct Instant(f64);

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    fn monotonic_now_ms() -> f64;
}

#[cfg(target_arch = "wasm32")]
impl Instant {
    pub fn now() -> Self {
        Self(unsafe { monotonic_now_ms() })
    }

    pub fn elapsed(&self) -> std::time::Duration {
        Self::now().duration_since(*self)
    }

    pub fn duration_since(&self, earlier: Self) -> std::time::Duration {
        let ms = (self.0 - earlier.0).max(0.0);
        std::time::Duration::from_secs_f64(ms / 1000.0)
    }
}

#[cfg(target_arch = "wasm32")]
impl std::ops::Sub for Instant {
    type Output = std::time::Duration;

    fn sub(self, earlier: Self) -> Self::Output {
        self.duration_since(earlier)
    }
}
