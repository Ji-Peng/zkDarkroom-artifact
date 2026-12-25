//! Compile-time and runtime SIMD dispatch policy.
//!
//! Several x86-64 kernels have AVX-512, AVX-512IFMA, AVX-512VNNI, or 512-bit VAES
//! implementations selected at runtime. To guarantee that an AVX2-tier build (such as
//! `-C target-cpu=x86-64-v3`) never executes 512-bit EVEX (`zmm`) instructions even on an
//! AVX-512 host, every AVX-512 runtime dispatch site checks the cached helpers in this module.
//!
//! Each AVX-512 helper returns `true` only when:
//! 1. The build did not opt out (neither `--features no-avx512` nor an x86-64 build targeting
//!    AVX2 without AVX-512F, i.e. `target_feature = "avx2"` without `target_feature = "avx512f"`).
//! 2. `ZKD_NO_AVX512` is not set to `1` (or case-insensitive `true`) in the environment.
//! 3. The host CPU supports the required x86-64 feature(s).
//!
//! Portable baseline x86-64 builds (neither `avx2` nor `avx512f` enabled at compile time) retain
//! runtime AVX-512 detection unless `ZKD_NO_AVX512=1` or `--features no-avx512` is set.
//! AVX2 (`avx2_allowed`) and 256-bit VAES (`vaes256_allowed`) are independent of the AVX-512
//! gate so AVX2-tier CPUs with 256-bit VAES (such as AMD Zen 3) remain enabled.

#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

/// Returns `true` if AVX-512 dispatch is statically disabled by the build configuration.
#[inline(always)]
pub const fn avx512_compiled_out() -> bool {
    cfg!(any(
        not(target_arch = "x86_64"),
        feature = "no-avx512",
        all(target_feature = "avx2", not(target_feature = "avx512f")),
    ))
}

#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    )
))]
#[inline]
fn env_disables_avx512(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

#[cfg(test)]
thread_local! {
    // `None` uses the process environment cache; `Some(val)` overrides `ZKD_NO_AVX512` on the
    // current thread without mutating global environment state.
    static TEST_NO_AVX512_ENV: std::cell::Cell<Option<Option<&'static str>>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` on the current thread with `ZKD_NO_AVX512` overridden to `val`, bypassing the
/// `OnceLock` cache. Intended for deterministic, race-free unit testing of AVX-512 vs fallback
/// dispatch.
#[cfg(test)]
pub(crate) fn with_no_avx512_env<R>(val: Option<&'static str>, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<Option<&'static str>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_NO_AVX512_ENV.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_NO_AVX512_ENV.with(|c| c.replace(Some(val)));
    let _guard = Reset(prev);
    f()
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[inline]
fn cached_avx512_feature(cell: &OnceLock<bool>, detect: fn() -> bool) -> bool {
    #[cfg(test)]
    if let Some(override_val) = TEST_NO_AVX512_ENV.with(|c| c.get()) {
        return !env_disables_avx512(override_val.map(std::ffi::OsStr::new)) && detect();
    }
    *cell.get_or_init(|| {
        !env_disables_avx512(std::env::var_os("ZKD_NO_AVX512").as_deref()) && detect()
    })
}

/// Whether x86-64 AVX2 is available (independent of the AVX-512 gate).
#[inline]
pub fn avx2_allowed() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ALLOWED: OnceLock<bool> = OnceLock::new();
        *ALLOWED.get_or_init(|| std::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether x86-64 AVX2 + BMI2 + ADX is available (independent of the AVX-512 gate).
#[inline]
pub fn avx2_bmi2_adx_allowed() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ALLOWED: OnceLock<bool> = OnceLock::new();
        *ALLOWED.get_or_init(|| {
            std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("bmi2")
                && std::is_x86_feature_detected!("adx")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether 256-bit VAES (YMM, AVX2 + VAES + AES-NI) is available.
///
/// Independent of the AVX-512 gate so AVX2-tier CPUs with 256-bit VAES (e.g., Zen 3) remain
/// allowed even when `ZKD_NO_AVX512=1` or building for the AVX2 tier.
#[inline]
pub fn vaes256_allowed() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ALLOWED: OnceLock<bool> = OnceLock::new();
        *ALLOWED.get_or_init(|| {
            std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("vaes")
                && std::is_x86_feature_detected!("aes")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether x86-64 AVX-512F dispatch is allowed.
#[inline(always)]
pub fn avx512_allowed() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    {
        static ALLOWED: OnceLock<bool> = OnceLock::new();
        cached_avx512_feature(&ALLOWED, || std::is_x86_feature_detected!("avx512f"))
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    )))]
    {
        false
    }
}

/// Whether x86-64 AVX-512F + AVX-512BW dispatch is allowed.
#[inline(always)]
pub fn avx512bw_allowed() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    {
        static ALLOWED: OnceLock<bool> = OnceLock::new();
        cached_avx512_feature(&ALLOWED, || {
            std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
        })
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    )))]
    {
        false
    }
}

/// Whether x86-64 AVX-512F + AVX-512IFMA dispatch is allowed.
#[inline(always)]
pub fn ifma_allowed() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    {
        static ALLOWED: OnceLock<bool> = OnceLock::new();
        cached_avx512_feature(&ALLOWED, || {
            std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512ifma")
        })
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    )))]
    {
        false
    }
}

/// Whether x86-64 AVX-512F + AVX-512VNNI dispatch is allowed.
#[inline(always)]
pub fn vnni_allowed() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    {
        static ALLOWED: OnceLock<bool> = OnceLock::new();
        cached_avx512_feature(&ALLOWED, || {
            std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512vnni")
        })
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    )))]
    {
        false
    }
}

/// Whether 512-bit AVX-512 VAES (ZMM, AVX-512F + VAES + AES-NI) dispatch is allowed.
#[inline(always)]
pub fn vaes512_allowed() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    {
        static ALLOWED: OnceLock<bool> = OnceLock::new();
        cached_avx512_feature(&ALLOWED, || {
            std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("vaes")
                && std::is_x86_feature_detected!("aes")
        })
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    )))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn zkd_no_avx512_env_disables_avx512_helpers_only() {
        assert!(!env_disables_avx512(None));
        assert!(!env_disables_avx512(Some(OsStr::new(""))));
        assert!(!env_disables_avx512(Some(OsStr::new("0"))));
        assert!(!env_disables_avx512(Some(OsStr::new("false"))));
        assert!(env_disables_avx512(Some(OsStr::new("1"))));
        assert!(env_disables_avx512(Some(OsStr::new("true"))));
        assert!(env_disables_avx512(Some(OsStr::new("TRUE"))));

        // Setting ZKD_NO_AVX512=1 or true must disable every 512-bit helper while keeping
        // AVX2 and 256-bit VAES unaffected.
        for val in [Some("1"), Some("true"), Some("TRUE")] {
            with_no_avx512_env(val, || {
                assert!(!avx512_allowed(), "ZKD_NO_AVX512={val:?} must disable avx512_allowed");
                assert!(
                    !avx512bw_allowed(),
                    "ZKD_NO_AVX512={val:?} must disable avx512bw_allowed"
                );
                assert!(!ifma_allowed(), "ZKD_NO_AVX512={val:?} must disable ifma_allowed");
                assert!(!vnni_allowed(), "ZKD_NO_AVX512={val:?} must disable vnni_allowed");
                assert!(!vaes512_allowed(), "ZKD_NO_AVX512={val:?} must disable vaes512_allowed");
                #[cfg(target_arch = "x86_64")]
                {
                    assert_eq!(avx2_allowed(), std::is_x86_feature_detected!("avx2"));
                    assert_eq!(
                        avx2_bmi2_adx_allowed(),
                        std::is_x86_feature_detected!("avx2")
                            && std::is_x86_feature_detected!("bmi2")
                            && std::is_x86_feature_detected!("adx")
                    );
                    assert_eq!(
                        vaes256_allowed(),
                        std::is_x86_feature_detected!("avx2")
                            && std::is_x86_feature_detected!("vaes")
                            && std::is_x86_feature_detected!("aes")
                    );
                }
            });
        }

        // Unset or "0" must honour CPUID unless AVX-512 is compiled out.
        for val in [None, Some("0"), Some("false")] {
            with_no_avx512_env(val, || {
                if avx512_compiled_out() {
                    assert!(!avx512_allowed());
                    assert!(!avx512bw_allowed());
                    assert!(!ifma_allowed());
                    assert!(!vnni_allowed());
                    assert!(!vaes512_allowed());
                } else {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let f = std::is_x86_feature_detected!("avx512f");
                        assert_eq!(avx512_allowed(), f);
                        assert_eq!(
                            avx512bw_allowed(),
                            f && std::is_x86_feature_detected!("avx512bw")
                        );
                        assert_eq!(ifma_allowed(), f && std::is_x86_feature_detected!("avx512ifma"));
                        assert_eq!(vnni_allowed(), f && std::is_x86_feature_detected!("avx512vnni"));
                        assert_eq!(
                            vaes512_allowed(),
                            f && std::is_x86_feature_detected!("vaes")
                                && std::is_x86_feature_detected!("aes")
                        );
                    }
                }
            });
        }

        // Verify the real cached helpers agree with the live process environment and build config.
        let live_disabled =
            avx512_compiled_out() || env_disables_avx512(std::env::var_os("ZKD_NO_AVX512").as_deref());
        if live_disabled {
            assert!(!avx512_allowed());
            assert!(!avx512bw_allowed());
            assert!(!ifma_allowed());
            assert!(!vnni_allowed());
            assert!(!vaes512_allowed());
        } else {
            #[cfg(target_arch = "x86_64")]
            {
                let f = std::is_x86_feature_detected!("avx512f");
                assert_eq!(avx512_allowed(), f);
                assert_eq!(avx512bw_allowed(), f && std::is_x86_feature_detected!("avx512bw"));
                assert_eq!(ifma_allowed(), f && std::is_x86_feature_detected!("avx512ifma"));
                assert_eq!(vnni_allowed(), f && std::is_x86_feature_detected!("avx512vnni"));
                assert_eq!(
                    vaes512_allowed(),
                    f && std::is_x86_feature_detected!("vaes")
                        && std::is_x86_feature_detected!("aes")
                );
            }
        }
    }
}
