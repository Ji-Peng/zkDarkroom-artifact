//! Compressed end-to-end edit proof benchmark binary supporting crop, grayscale, 3x3 box blur,
//! bilinear resize, 2x2 block-average downscale, rectangular redaction, and composed
//! crop-then-redact on registered production profiles only.
//!
//! Environment variables:
//! - `E2E_ZK`: `1` / `true` selects the registered zero-knowledge profile for the requested edit
//!   (`hc_{crop,grayscale,boxblur,resize_1080p,resize,redact,crop_redact,downscale2x}_{3,12,30}mp_zk`).
//! - `E2E_EDIT`: `crop` (default), `gray`, `blur`, `resize`, `redact`, `crop_redact`, or `downscale2x`.
//! - `E2E_PROFILE`: `hc3mp`, `hc12mp`, `hc30mp`, or an explicit registered edit profile name; when omitted,
//!   selects the smallest registered profile admitting the requested geometry.
//! - `E2E_W`, `E2E_H`, `E2E_OUT_W`, `E2E_OUT_H`, `E2E_X0`, `E2E_Y0`: image input/output dimensions and crop origin.
//! - `E2E_BOX_W`, `E2E_BOX_H`, `E2E_BOX_X0`, `E2E_BOX_Y0`, `E2E_COLOR`: optional redaction box geometry
//!   (defaults to canonical MCU-aligned benchmark rectangles) and fill byte (default `128`, mid-grey).
//! - `E2E_THREADS` (fallback `GH_THREADS`): worker thread count for commit/apply/prove and default verifier.
//! - `VERIFY_THREADS`: optional thread count override for unkeyed verification (default = `E2E_THREADS`).
//! - `BENCH_REPS`: number of timed in-process repetitions after 1 warm-up (default `5`).
//! - `E2E_INPUT`: optional input image instead of the pseudo-random frame: a binary PPM (`P6`,
//!   maxval 255, whose header sets `E2E_W` x `E2E_H`) or a raw interleaved RGB file of exactly
//!   `E2E_W * E2E_H * 3` bytes. The pixels are the canonical decoded frame the camera commits to.
//! - `E2E_OUTPUT`: optional path; the verified public edited image `w` is written losslessly as
//!   PPM (`P6`, 3 channels) or PGM (`P5`, 1 channel).
//! - `E2E_PROFILE=derived`: take the profile from the deterministic profile builder for the
//!   statement geometry (registered tier when the capture layout matches one, derived otherwise).
//!
//! Emits `# provenance`, `# vk`, and `# note` lines followed by a CSV header and data row to
//! stdout, plus median Fold-1, keyed-verifier, and (when ZK) retry-count breakdowns to stderr.

use std::time::Instant;
use zkd_engine::compress::{
    commit_camera_for_profile_with_seed_and_threads, edit_root_witness_len,
    prove_edit_compressed_with_blinding_timings, verify_edit_compressed_with_key_timings,
    verify_edit_compressed_with_timings, VerifierKey, ZkEditRootLayout,
};
use zkd_engine::e2e::pack_image;
use zkd_engine::edit::EditDesc;
use zkd_engine::fold::TerminalMode;
use zkd_engine::mldsa;
use zkd_engine::profile::{
    registered_edit_profile, select_registered_edit_profile, select_registered_edit_profile_zk,
    CameraProfileId, CameraSignedMsg, ProfileId,
};
use zkd_engine::ring::D;
use zkd_engine::zk;

fn env_usize_opt(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
}

fn env_usize_allow_zero(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|s| s.parse::<usize>().ok())
}

/// Canonical MCU-aligned crop rectangle `(x0, y0, cw, ch)` for standard benchmark resolutions.
fn canonical_crop_rect(w: usize, h: usize) -> (usize, usize, usize, usize) {
    match (w, h) {
        (4000, 3000) => (992, 752, 2000, 1504),
        (6000, 5000) => (1488, 1248, 3008, 2512),
        (2048, 1536) => (512, 384, 1024, 768),
        _ => {
            let cw = (w / 2).max(1);
            let ch = (h / 2).max(1);
            ((w.saturating_sub(cw)) / 2, (h.saturating_sub(ch)) / 2, cw, ch)
        }
    }
}

/// Canonical MCU-aligned redaction box `(x0, y0, rw, rh)` for standard benchmark resolutions.
fn canonical_redact_box(w: usize, h: usize) -> (usize, usize, usize, usize) {
    match (w, h) {
        (4000, 3000) => (1360, 1024, 1264, 944),
        (6000, 5000) => (2048, 1712, 1904, 1584),
        (2048, 1536) => (704, 528, 640, 480),
        _ => {
            let rw = (w / 2).max(1);
            let rh = (h / 2).max(1);
            ((w.saturating_sub(rw)) / 2, (h.saturating_sub(rh)) / 2, rw, rh)
        }
    }
}

/// Canonical MCU-aligned `(crop_rect, box_in_crop_coords)` pair for composed crop-then-redact.
fn canonical_crop_redact_rects(
    w: usize,
    h: usize,
) -> ((usize, usize, usize, usize), (usize, usize, usize, usize)) {
    match (w, h) {
        (4000, 3000) => ((992, 752, 2000, 1504), (368, 272, 1264, 944)),
        (6000, 5000) => ((1488, 1248, 3008, 2512), (560, 464, 1904, 1584)),
        (2048, 1536) => ((512, 384, 1024, 768), (192, 144, 640, 480)),
        _ => {
            let (cx0, cy0, cw, ch) = canonical_crop_rect(w, h);
            let rw = (cw / 2).max(1);
            let rh = (ch / 2).max(1);
            ((cx0, cy0, cw, ch), ((cw.saturating_sub(rw)) / 2, (ch.saturating_sub(rh)) / 2, rw, rh))
        }
    }
}

fn prng_image(len: usize, mut seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push((seed >> 33) as u8);
    }
    out
}

fn hex32(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn median_min_max(samples: &[f64]) -> (f64, f64, f64) {
    assert!(!samples.is_empty(), "samples must be non-empty");
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let med = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    (med, sorted[0], sorted[n - 1])
}

fn median_of(samples: &[f64]) -> f64 {
    median_min_max(samples).0
}

fn main() {
    let use_zk = matches!(
        std::env::var("E2E_ZK").ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE") | Some("yes") | Some("YES")
    );
    let edit_arg = std::env::var("E2E_EDIT").unwrap_or_else(|_| "crop".to_string());
    let edit_norm = edit_arg.to_ascii_lowercase();
    let env_profile_raw = std::env::var("E2E_PROFILE").ok();
    let use_builder = matches!(env_profile_raw.as_deref(), Some("derived") | Some("auto"));
    let env_profile = if use_builder { None } else { env_profile_raw };
    let input = std::env::var("E2E_INPUT").ok().filter(|s| !s.is_empty()).map(|path| {
        let t0 = Instant::now();
        let img = read_input_image(&path);
        (path, img, t0.elapsed().as_secs_f64())
    });
    let reps = env_usize_opt("BENCH_REPS").unwrap_or(5);
    let default_th = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let threads = env_usize_opt("E2E_THREADS")
        .or_else(|| env_usize_opt("GH_THREADS"))
        .unwrap_or(default_th);
    let verify_threads = env_usize_opt("VERIFY_THREADS").unwrap_or(threads);

    let (edit_str, explicit_id, default_w, default_h, default_out_w, default_out_h) =
        match edit_norm.as_str() {
            "crop" => match env_profile.as_deref() {
                Some("hc_crop_30mp_zk") => (
                    "crop",
                    Some(ProfileId::HonestCameraCrop30MpZk),
                    6000usize,
                    5000usize,
                    3008usize,
                    2512usize,
                ),
                Some("hc_crop_12mp_zk") => (
                    "crop",
                    Some(ProfileId::HonestCameraCrop12MpZk),
                    4000usize,
                    3000usize,
                    2000usize,
                    1504usize,
                ),
                Some("hc_crop_3mp_zk") => (
                    "crop",
                    Some(ProfileId::HonestCameraCrop3MpZk),
                    2048usize,
                    1536usize,
                    1024usize,
                    768usize,
                ),
                Some("hc30mp") | Some("30mp") | Some("frozen30mp") | Some("hc_crop_30mp") => (
                    "crop",
                    Some(if use_zk {
                        ProfileId::HonestCameraCrop30MpZk
                    } else {
                        ProfileId::HonestCameraCrop30Mp
                    }),
                    6000usize,
                    5000usize,
                    3008usize,
                    2512usize,
                ),
                Some("hc12mp") | Some("12mp") | Some("hc_crop_12mp") => (
                    "crop",
                    Some(if use_zk {
                        ProfileId::HonestCameraCrop12MpZk
                    } else {
                        ProfileId::HonestCameraCrop12Mp
                    }),
                    4000usize,
                    3000usize,
                    2000usize,
                    1504usize,
                ),
                Some("hc3mp") | Some("3mp") | Some("hc_crop_3mp") => (
                    "crop",
                    Some(if use_zk {
                        ProfileId::HonestCameraCrop3MpZk
                    } else {
                        ProfileId::HonestCameraCrop3Mp
                    }),
                    2048usize,
                    1536usize,
                    1024usize,
                    768usize,
                ),
                Some(other) => {
                    panic!(
                        "unsupported E2E_PROFILE={other:?} for crop; use 'hc3mp', 'hc12mp', 'hc30mp', or 'hc_crop_{{3,12,30}}mp[_zk]'"
                    )
                }
                None => ("crop", None, 2048usize, 1536usize, 1024usize, 768usize),
            },
            "gray" | "grayscale" => match env_profile.as_deref() {
                Some("hc_grayscale_30mp_zk") => {
                    ("gray", Some(ProfileId::HonestCameraGrayscale30MpZk), 6000, 5000, 6000, 5000)
                }
                Some("hc_grayscale_12mp_zk") => {
                    ("gray", Some(ProfileId::HonestCameraGrayscale12MpZk), 4000, 3000, 4000, 3000)
                }
                Some("hc_grayscale_3mp_zk") => {
                    ("gray", Some(ProfileId::HonestCameraGrayscale3MpZk), 2048, 1536, 2048, 1536)
                }
                Some("hc30mp") | Some("30mp") | Some("frozen30mp") | Some("hc_grayscale_30mp") => (
                    "gray",
                    Some(if use_zk {
                        ProfileId::HonestCameraGrayscale30MpZk
                    } else {
                        ProfileId::HonestCameraGrayscale30Mp
                    }),
                    6000,
                    5000,
                    6000,
                    5000,
                ),
                Some("hc12mp") | Some("12mp") | Some("hc_grayscale_12mp") => (
                    "gray",
                    Some(if use_zk {
                        ProfileId::HonestCameraGrayscale12MpZk
                    } else {
                        ProfileId::HonestCameraGrayscale12Mp
                    }),
                    4000,
                    3000,
                    4000,
                    3000,
                ),
                Some("hc3mp") | Some("3mp") | Some("hc_grayscale_3mp") => (
                    "gray",
                    Some(if use_zk {
                        ProfileId::HonestCameraGrayscale3MpZk
                    } else {
                        ProfileId::HonestCameraGrayscale3Mp
                    }),
                    2048,
                    1536,
                    2048,
                    1536,
                ),
                Some(other) => {
                    panic!(
                        "unsupported E2E_PROFILE={other:?} for gray; use 'hc3mp', 'hc12mp', 'hc30mp', or 'hc_grayscale_{{3,12,30}}mp[_zk]'"
                    )
                }
                None => ("gray", None, 2048, 1536, 2048, 1536),
            },
            "blur" | "boxblur" => match env_profile.as_deref() {
                Some("hc_boxblur_30mp_zk") => {
                    ("blur", Some(ProfileId::HonestCameraBoxBlur30MpZk), 6000, 5000, 5998, 4998)
                }
                Some("hc_boxblur_12mp_zk") => {
                    ("blur", Some(ProfileId::HonestCameraBoxBlur12MpZk), 4000, 3000, 3998, 2998)
                }
                Some("hc_boxblur_3mp_zk") => {
                    ("blur", Some(ProfileId::HonestCameraBoxBlur3MpZk), 2048, 1536, 2046, 1534)
                }
                Some("hc30mp") | Some("30mp") | Some("frozen30mp") | Some("hc_boxblur_30mp") => (
                    "blur",
                    Some(if use_zk {
                        ProfileId::HonestCameraBoxBlur30MpZk
                    } else {
                        ProfileId::HonestCameraBoxBlur30Mp
                    }),
                    6000,
                    5000,
                    5998,
                    4998,
                ),
                Some("hc12mp") | Some("12mp") | Some("hc_boxblur_12mp") => (
                    "blur",
                    Some(if use_zk {
                        ProfileId::HonestCameraBoxBlur12MpZk
                    } else {
                        ProfileId::HonestCameraBoxBlur12Mp
                    }),
                    4000,
                    3000,
                    3998,
                    2998,
                ),
                Some("hc3mp") | Some("3mp") | Some("hc_boxblur_3mp") => (
                    "blur",
                    Some(if use_zk {
                        ProfileId::HonestCameraBoxBlur3MpZk
                    } else {
                        ProfileId::HonestCameraBoxBlur3Mp
                    }),
                    2048,
                    1536,
                    2046,
                    1534,
                ),
                Some(other) => {
                    panic!(
                        "unsupported E2E_PROFILE={other:?} for blur; use 'hc3mp', 'hc12mp', 'hc30mp', or 'hc_boxblur_{{3,12,30}}mp[_zk]'"
                    )
                }
                None => ("blur", None, 2048, 1536, 2046, 1534),
            },
            "resize" => match env_profile.as_deref() {
                Some("hc_resize_1080p_30mp_zk") => (
                    "resize",
                    Some(ProfileId::HonestCameraResize1080p30MpZk),
                    6000,
                    5000,
                    1920,
                    1080,
                ),
                Some("hc_resize_1080p_12mp_zk") | Some("hc_resize_12mp_zk") => (
                    "resize",
                    Some(ProfileId::HonestCameraResize1080p12MpZk),
                    4000,
                    3000,
                    1920,
                    1080,
                ),
                Some("hc_resize_3mp_zk") => (
                    "resize",
                    Some(ProfileId::HonestCameraResize3MpZk),
                    2048,
                    1536,
                    1024,
                    768,
                ),
                Some("hc30mp")
                | Some("30mp")
                | Some("frozen30mp")
                | Some("hc_resize_1080p_30mp") => (
                    "resize",
                    Some(if use_zk {
                        ProfileId::HonestCameraResize1080p30MpZk
                    } else {
                        ProfileId::HonestCameraResize1080p30Mp
                    }),
                    6000,
                    5000,
                    1920,
                    1080,
                ),
                Some("hc12mp")
                | Some("12mp")
                | Some("hc_resize_1080p_12mp")
                | Some("hc_resize_12mp") => (
                    "resize",
                    Some(if use_zk {
                        ProfileId::HonestCameraResize1080p12MpZk
                    } else {
                        ProfileId::HonestCameraResize1080p12Mp
                    }),
                    4000,
                    3000,
                    1920,
                    1080,
                ),
                Some("hc3mp") | Some("3mp") | Some("hc_resize_3mp") => (
                    "resize",
                    Some(if use_zk {
                        ProfileId::HonestCameraResize3MpZk
                    } else {
                        ProfileId::HonestCameraResize3Mp
                    }),
                    2048,
                    1536,
                    1024,
                    768,
                ),
                Some(other) => {
                    panic!(
                        "unsupported E2E_PROFILE={other:?} for resize; use 'hc3mp', 'hc12mp', 'hc30mp', or 'hc_resize[_1080p]_{{3,12,30}}mp[_zk]'"
                    )
                }
                None => ("resize", None, 2048, 1536, 1024, 768),
            },
            "redact" | "redaction" => match env_profile.as_deref() {
                Some("hc_redact_30mp_zk") => {
                    ("redact", Some(ProfileId::HonestCameraRedact30MpZk), 6000, 5000, 6000, 5000)
                }
                Some("hc_redact_12mp_zk") => {
                    ("redact", Some(ProfileId::HonestCameraRedact12MpZk), 4000, 3000, 4000, 3000)
                }
                Some("hc_redact_3mp_zk") => {
                    ("redact", Some(ProfileId::HonestCameraRedact3MpZk), 2048, 1536, 2048, 1536)
                }
                Some("hc30mp") | Some("30mp") | Some("frozen30mp") | Some("hc_redact_30mp") => (
                    "redact",
                    Some(if use_zk {
                        ProfileId::HonestCameraRedact30MpZk
                    } else {
                        ProfileId::HonestCameraRedact30Mp
                    }),
                    6000,
                    5000,
                    6000,
                    5000,
                ),
                Some("hc12mp") | Some("12mp") | Some("hc_redact_12mp") => (
                    "redact",
                    Some(if use_zk {
                        ProfileId::HonestCameraRedact12MpZk
                    } else {
                        ProfileId::HonestCameraRedact12Mp
                    }),
                    4000,
                    3000,
                    4000,
                    3000,
                ),
                Some("hc3mp") | Some("3mp") | Some("hc_redact_3mp") => (
                    "redact",
                    Some(if use_zk {
                        ProfileId::HonestCameraRedact3MpZk
                    } else {
                        ProfileId::HonestCameraRedact3Mp
                    }),
                    2048,
                    1536,
                    2048,
                    1536,
                ),
                Some(other) => {
                    panic!(
                        "unsupported E2E_PROFILE={other:?} for redact; use 'hc3mp', 'hc12mp', 'hc30mp', or 'hc_redact_{{3,12,30}}mp[_zk]'"
                    )
                }
                None => ("redact", None, 2048, 1536, 2048, 1536),
            },
            "crop_redact" | "crop-redact" | "cropredact" => match env_profile.as_deref() {
                Some("hc_crop_redact_30mp_zk") => (
                    "crop_redact",
                    Some(ProfileId::HonestCameraCropRedact30MpZk),
                    6000,
                    5000,
                    3008,
                    2512,
                ),
                Some("hc_crop_redact_12mp_zk") => (
                    "crop_redact",
                    Some(ProfileId::HonestCameraCropRedact12MpZk),
                    4000,
                    3000,
                    2000,
                    1504,
                ),
                Some("hc_crop_redact_3mp_zk") => (
                    "crop_redact",
                    Some(ProfileId::HonestCameraCropRedact3MpZk),
                    2048,
                    1536,
                    1024,
                    768,
                ),
                Some("hc30mp")
                | Some("30mp")
                | Some("frozen30mp")
                | Some("hc_crop_redact_30mp") => (
                    "crop_redact",
                    Some(if use_zk {
                        ProfileId::HonestCameraCropRedact30MpZk
                    } else {
                        ProfileId::HonestCameraCropRedact30Mp
                    }),
                    6000,
                    5000,
                    3008,
                    2512,
                ),
                Some("hc12mp") | Some("12mp") | Some("hc_crop_redact_12mp") => (
                    "crop_redact",
                    Some(if use_zk {
                        ProfileId::HonestCameraCropRedact12MpZk
                    } else {
                        ProfileId::HonestCameraCropRedact12Mp
                    }),
                    4000,
                    3000,
                    2000,
                    1504,
                ),
                Some("hc3mp") | Some("3mp") | Some("hc_crop_redact_3mp") => (
                    "crop_redact",
                    Some(if use_zk {
                        ProfileId::HonestCameraCropRedact3MpZk
                    } else {
                        ProfileId::HonestCameraCropRedact3Mp
                    }),
                    2048,
                    1536,
                    1024,
                    768,
                ),
                Some(other) => {
                    panic!(
                        "unsupported E2E_PROFILE={other:?} for crop_redact; use 'hc3mp', 'hc12mp', 'hc30mp', or 'hc_crop_redact_{{3,12,30}}mp[_zk]'"
                    )
                }
                None => ("crop_redact", None, 2048, 1536, 1024, 768),
            },
            "downscale2x" | "downscale_2x" | "downscale-2x" => match env_profile.as_deref() {
                Some("hc_downscale2x_30mp_zk") => (
                    "downscale2x",
                    Some(ProfileId::HonestCameraDownscale2x30MpZk),
                    6000,
                    5000,
                    3000,
                    2500,
                ),
                Some("hc_downscale2x_12mp_zk") => (
                    "downscale2x",
                    Some(ProfileId::HonestCameraDownscale2x12MpZk),
                    4000,
                    3000,
                    2000,
                    1500,
                ),
                Some("hc_downscale2x_3mp_zk") => (
                    "downscale2x",
                    Some(ProfileId::HonestCameraDownscale2x3MpZk),
                    2048,
                    1536,
                    1024,
                    768,
                ),
                Some("hc30mp")
                | Some("30mp")
                | Some("frozen30mp")
                | Some("hc_downscale2x_30mp") => (
                    "downscale2x",
                    Some(if use_zk {
                        ProfileId::HonestCameraDownscale2x30MpZk
                    } else {
                        ProfileId::HonestCameraDownscale2x30Mp
                    }),
                    6000,
                    5000,
                    3000,
                    2500,
                ),
                Some("hc12mp") | Some("12mp") | Some("hc_downscale2x_12mp") => (
                    "downscale2x",
                    Some(if use_zk {
                        ProfileId::HonestCameraDownscale2x12MpZk
                    } else {
                        ProfileId::HonestCameraDownscale2x12Mp
                    }),
                    4000,
                    3000,
                    2000,
                    1500,
                ),
                Some("hc3mp") | Some("3mp") | Some("hc_downscale2x_3mp") => (
                    "downscale2x",
                    Some(if use_zk {
                        ProfileId::HonestCameraDownscale2x3MpZk
                    } else {
                        ProfileId::HonestCameraDownscale2x3Mp
                    }),
                    2048,
                    1536,
                    1024,
                    768,
                ),
                Some(other) => {
                    panic!(
                        "unsupported E2E_PROFILE={other:?} for downscale2x; use 'hc3mp', 'hc12mp', 'hc30mp', or 'hc_downscale2x_{{3,12,30}}mp[_zk]'"
                    )
                }
                None => ("downscale2x", None, 2048, 1536, 1024, 768),
            },
            other => {
                panic!(
                    "unsupported E2E_EDIT={other:?}; use 'crop', 'gray', 'blur', 'resize', 'redact', 'crop_redact', or 'downscale2x'"
                )
            }
        };

    let ppm_dims = input.as_ref().and_then(|(_, img, _)| img.dims);
    let img_w = ppm_dims.map(|d| d.0).or_else(|| env_usize_opt("E2E_W")).unwrap_or(default_w);
    let img_h = ppm_dims.map(|d| d.1).or_else(|| env_usize_opt("E2E_H")).unwrap_or(default_h);
    let channels = 3usize;

    let desc = match edit_str {
        "crop" => {
            let (def_x0, def_y0, def_cw, def_ch) = canonical_crop_rect(img_w, img_h);
            let out_w_override = env_usize_opt("E2E_OUT_W");
            let out_h_override = env_usize_opt("E2E_OUT_H");
            let cw = out_w_override.unwrap_or(def_cw);
            let ch = out_h_override.unwrap_or(def_ch);
            let x0 = env_usize_allow_zero("E2E_X0").unwrap_or_else(|| {
                if out_w_override.is_none() { def_x0 } else { (img_w.saturating_sub(cw)) / 2 }
            });
            let y0 = env_usize_allow_zero("E2E_Y0").unwrap_or_else(|| {
                if out_h_override.is_none() { def_y0 } else { (img_h.saturating_sub(ch)) / 2 }
            });
            EditDesc::Crop { w_in: img_w, h_in: img_h, channels, x0, y0, cw, ch }
        }
        "gray" => EditDesc::Grayscale { w_in: img_w, h_in: img_h },
        "blur" => EditDesc::BoxBlur { w_in: img_w, h_in: img_h, channels },
        "resize" => {
            let w_out = env_usize_opt("E2E_OUT_W").unwrap_or(default_out_w);
            let h_out = env_usize_opt("E2E_OUT_H").unwrap_or(default_out_h);
            EditDesc::Resize { w_in: img_w, h_in: img_h, channels, w_out, h_out }
        }
        "downscale2x" => EditDesc::Downscale2x { w_in: img_w, h_in: img_h, channels },
        "redact" => {
            // Default: canonical MCU-aligned redaction box with mid-grey (128) fill.
            let (def_x0, def_y0, def_rw, def_rh) = canonical_redact_box(img_w, img_h);
            let box_w_override = env_usize_opt("E2E_BOX_W");
            let box_h_override = env_usize_opt("E2E_BOX_H");
            let rw = box_w_override.unwrap_or(def_rw);
            let rh = box_h_override.unwrap_or(def_rh);
            let x0 = env_usize_allow_zero("E2E_BOX_X0")
                .or_else(|| env_usize_allow_zero("E2E_X0"))
                .unwrap_or_else(|| {
                    if box_w_override.is_none() { def_x0 } else { (img_w.saturating_sub(rw)) / 2 }
                });
            let y0 = env_usize_allow_zero("E2E_BOX_Y0")
                .or_else(|| env_usize_allow_zero("E2E_Y0"))
                .unwrap_or_else(|| {
                    if box_h_override.is_none() { def_y0 } else { (img_h.saturating_sub(rh)) / 2 }
                });
            let color = std::env::var("E2E_COLOR")
                .ok()
                .and_then(|s| s.parse::<u8>().ok())
                .unwrap_or(zkd_engine::edit::REDACT_COLOR_MID_GREY);
            EditDesc::Redact { w_in: img_w, h_in: img_h, channels, x0, y0, rw, rh, color }
        }
        "crop_redact" => {
            // Default: canonical MCU-aligned crop followed by mid-grey (128) redaction box in
            // cropped-output coordinates.
            let ((def_cx0, def_cy0, def_cw, def_ch), (def_bx0, def_by0, def_rw, def_rh)) =
                canonical_crop_redact_rects(img_w, img_h);
            let out_w_override = env_usize_opt("E2E_OUT_W");
            let out_h_override = env_usize_opt("E2E_OUT_H");
            let cw = out_w_override.unwrap_or(def_cw);
            let ch = out_h_override.unwrap_or(def_ch);
            let crop_x0 = env_usize_allow_zero("E2E_X0").unwrap_or_else(|| {
                if out_w_override.is_none() { def_cx0 } else { (img_w.saturating_sub(cw)) / 2 }
            });
            let crop_y0 = env_usize_allow_zero("E2E_Y0").unwrap_or_else(|| {
                if out_h_override.is_none() { def_cy0 } else { (img_h.saturating_sub(ch)) / 2 }
            });
            let box_w_override = env_usize_opt("E2E_BOX_W");
            let box_h_override = env_usize_opt("E2E_BOX_H");
            let rw = box_w_override.unwrap_or_else(|| {
                if out_w_override.is_none() { def_rw } else { (cw / 2).max(1) }
            });
            let rh = box_h_override.unwrap_or_else(|| {
                if out_h_override.is_none() { def_rh } else { (ch / 2).max(1) }
            });
            let box_x0 = env_usize_allow_zero("E2E_BOX_X0").unwrap_or_else(|| {
                if out_w_override.is_none() && box_w_override.is_none() {
                    def_bx0
                } else {
                    (cw.saturating_sub(rw)) / 2
                }
            });
            let box_y0 = env_usize_allow_zero("E2E_BOX_Y0").unwrap_or_else(|| {
                if out_h_override.is_none() && box_h_override.is_none() {
                    def_by0
                } else {
                    (ch.saturating_sub(rh)) / 2
                }
            });
            let color = std::env::var("E2E_COLOR")
                .ok()
                .and_then(|s| s.parse::<u8>().ok())
                .unwrap_or(zkd_engine::edit::REDACT_COLOR_MID_GREY);
            EditDesc::CropRedact {
                w_in: img_w,
                h_in: img_h,
                channels,
                crop_x0,
                crop_y0,
                cw,
                ch,
                box_x0,
                box_y0,
                rw,
                rh,
                color,
            }
        }
        _ => unreachable!(),
    };

    let derive_t0 = Instant::now();
    let profile = match explicit_id {
        None if use_builder => zkd_engine::profile_builder::edit_profile_for_geometry(&desc, use_zk)
            .unwrap_or_else(|| panic!("the profile builder admits no profile for {desc:?}")),
        Some(id) => {
            let p = registered_edit_profile(id).expect("requested profile is not registered");
            assert!(
                p.validate_registered(&desc),
                "edit {desc:?} is not admitted by registered profile {id:?}"
            );
            p
        }
        None if use_zk => select_registered_edit_profile_zk(&desc).unwrap_or_else(|| {
            panic!("edit {desc:?} is not admitted by any registered ZK production profile")
        }),
        None => select_registered_edit_profile(&desc).unwrap_or_else(|| {
            panic!("edit {desc:?} is not admitted by any registered production profile")
        }),
    };
    let profile_derive_s = derive_t0.elapsed().as_secs_f64();
    assert!(profile.validate(&desc), "profile validation failed");

    let pv = profile.params_v();
    let pr = profile.params_rem.as_ref();
    let cfg = &profile.root_cfg;
    let schedule = &profile.schedule;
    let (out_w, out_h, out_c) = desc.output_dims();
    let n_0 = if profile.is_zk() {
        ZkEditRootLayout::from_config(pv, pr, profile.r_plane, profile.l_planes, cfg)
            .expect("valid ZK edit root layout")
            .num_vars
    } else {
        edit_root_witness_len(pv.kappa, pv.r, pv.m, pr.map(|p| (p.kappa, p.r, p.m)))
    };

    let cam_profile_str = match profile.camera.id {
        CameraProfileId::HonestCamera30Mp => "hc_cam_30mp",
        CameraProfileId::HonestCamera12Mp => "hc_cam_12mp",
        CameraProfileId::HonestCamera3Mp => "hc_cam_3mp",
        CameraProfileId::HonestCamera30MpZk => "hc_cam_30mp_zk",
        CameraProfileId::HonestCamera12MpZk => "hc_cam_12mp_zk",
        CameraProfileId::HonestCamera3MpZk => "hc_cam_3mp_zk",
        CameraProfileId::DerivedCamera => "derived_cam",
        CameraProfileId::DerivedCameraZk => "derived_cam_zk",
        CameraProfileId::InsecureTestOnly => unreachable!("only registered profiles are permitted"),
    };
    let edit_profile_str = match profile.id {
        ProfileId::HonestCameraCrop30Mp => "hc_crop_30mp",
        ProfileId::HonestCameraCrop12Mp => "hc_crop_12mp",
        ProfileId::HonestCameraCrop3Mp => "hc_crop_3mp",
        ProfileId::HonestCameraGrayscale30Mp => "hc_grayscale_30mp",
        ProfileId::HonestCameraBoxBlur30Mp => "hc_boxblur_30mp",
        ProfileId::HonestCameraResize1080p30Mp => "hc_resize_1080p_30mp",
        ProfileId::HonestCameraGrayscale12Mp => "hc_grayscale_12mp",
        ProfileId::HonestCameraBoxBlur12Mp => "hc_boxblur_12mp",
        ProfileId::HonestCameraResize1080p12Mp => "hc_resize_1080p_12mp",
        ProfileId::HonestCameraGrayscale3Mp => "hc_grayscale_3mp",
        ProfileId::HonestCameraBoxBlur3Mp => "hc_boxblur_3mp",
        ProfileId::HonestCameraResize3Mp => "hc_resize_3mp",
        ProfileId::HonestCameraRedact30Mp => "hc_redact_30mp",
        ProfileId::HonestCameraRedact12Mp => "hc_redact_12mp",
        ProfileId::HonestCameraRedact3Mp => "hc_redact_3mp",
        ProfileId::HonestCameraCropRedact30Mp => "hc_crop_redact_30mp",
        ProfileId::HonestCameraCropRedact12Mp => "hc_crop_redact_12mp",
        ProfileId::HonestCameraCropRedact3Mp => "hc_crop_redact_3mp",
        ProfileId::HonestCameraCrop30MpZk => "hc_crop_30mp_zk",
        ProfileId::HonestCameraCrop12MpZk => "hc_crop_12mp_zk",
        ProfileId::HonestCameraCrop3MpZk => "hc_crop_3mp_zk",
        ProfileId::HonestCameraGrayscale30MpZk => "hc_grayscale_30mp_zk",
        ProfileId::HonestCameraBoxBlur30MpZk => "hc_boxblur_30mp_zk",
        ProfileId::HonestCameraResize1080p30MpZk => "hc_resize_1080p_30mp_zk",
        ProfileId::HonestCameraGrayscale12MpZk => "hc_grayscale_12mp_zk",
        ProfileId::HonestCameraBoxBlur12MpZk => "hc_boxblur_12mp_zk",
        ProfileId::HonestCameraResize1080p12MpZk => "hc_resize_1080p_12mp_zk",
        ProfileId::HonestCameraGrayscale3MpZk => "hc_grayscale_3mp_zk",
        ProfileId::HonestCameraBoxBlur3MpZk => "hc_boxblur_3mp_zk",
        ProfileId::HonestCameraResize3MpZk => "hc_resize_3mp_zk",
        ProfileId::HonestCameraRedact30MpZk => "hc_redact_30mp_zk",
        ProfileId::HonestCameraRedact12MpZk => "hc_redact_12mp_zk",
        ProfileId::HonestCameraRedact3MpZk => "hc_redact_3mp_zk",
        ProfileId::HonestCameraCropRedact30MpZk => "hc_crop_redact_30mp_zk",
        ProfileId::HonestCameraCropRedact12MpZk => "hc_crop_redact_12mp_zk",
        ProfileId::HonestCameraCropRedact3MpZk => "hc_crop_redact_3mp_zk",
        ProfileId::HonestCameraDownscale2x30Mp => "hc_downscale2x_30mp",
        ProfileId::HonestCameraDownscale2x12Mp => "hc_downscale2x_12mp",
        ProfileId::HonestCameraDownscale2x3Mp => "hc_downscale2x_3mp",
        ProfileId::HonestCameraDownscale2x30MpZk => "hc_downscale2x_30mp_zk",
        ProfileId::HonestCameraDownscale2x12MpZk => "hc_downscale2x_12mp_zk",
        ProfileId::HonestCameraDownscale2x3MpZk => "hc_downscale2x_3mp_zk",
        ProfileId::DerivedEdit => "derived",
        ProfileId::DerivedEditZk => "derived_zk",
        ProfileId::InsecureTestOnly => unreachable!("only registered profiles are permitted"),
    };
    let mode_str = match schedule.terminal_mode {
        TerminalMode::Simultaneous => "simultaneous",
        TerminalMode::ZkAmortized => "zk_amortized",
    };

    let ell_v = 6
        + (pv.m.trailing_zeros() as usize)
        + (pv.r.next_power_of_two().trailing_zeros() as usize);
    let base_ell_w = desc
        .output_len()
        .unwrap()
        .next_power_of_two()
        .trailing_zeros() as usize;
    let ell_w = match pr {
        Some(p) => {
            let min_rem = 6
                + (p.m.trailing_zeros() as usize)
                + (profile.r_plane.next_power_of_two().trailing_zeros() as usize);
            base_ell_w.max(min_rem)
        }
        None => base_ell_w,
    };

    let (v, input_label) = match input {
        Some((path, img, read_s)) => {
            assert_eq!(
                img.pixels.len(),
                desc.input_len().unwrap(),
                "E2E_INPUT {path} does not hold {img_w}x{img_h}x3 bytes"
            );
            eprintln!("INPUT path={path} bytes={} read_s={read_s:.4}", img.pixels.len());
            (img.pixels, "file")
        }
        None => (prng_image(desc.input_len().unwrap(), 0x57E1_EC20_2601), "prng"),
    };
    {
        let mut xof = zkd_engine::xof::Shake256::new();
        xof.absorb(&v);
        let mut d = [0u8; 32];
        xof.squeeze(&mut d);
        let mean = v.iter().map(|&b| b as f64).sum::<f64>() / v.len() as f64;
        eprintln!("INPUT_DIGEST source={input_label} shake256={} mean={mean:.2}", hex32(&d));
    }
    let f = pack_image(&v, pv);
    assert_eq!(f.len() * D, pv.m * pv.r * D);

    let mut cam_blind_seed = if profile.camera.zk {
        let mut s = [0u8; zk::SECRET_SEED_BYTES];
        zk::os_random_bytes(&mut s);
        Some(s)
    } else {
        None
    };

    // 1. Camera-side commitment: 1 warm-up + BENCH_REPS timed repetitions.
    let commit_warm_t0 = Instant::now();
    let (u_v, t_inner) = commit_camera_for_profile_with_seed_and_threads(
        &profile.camera,
        &f,
        cam_blind_seed.as_ref(),
        threads,
    );
    // `BENCH_COMMIT_REPS` (default `BENCH_REPS`) sets the timed camera-commitment repetitions;
    // `0` reports the single warm-up commitment (useful for editor-only development runs).
    let commit_warm_s = commit_warm_t0.elapsed().as_secs_f64();
    let commit_reps = env_usize_allow_zero("BENCH_COMMIT_REPS").unwrap_or(reps);
    let mut commit_samples = Vec::with_capacity(commit_reps.max(1));
    if commit_reps == 0 {
        commit_samples.push(commit_warm_s);
    }
    for _ in 0..commit_reps {
        let t0 = Instant::now();
        let (u_r, _t_r) = commit_camera_for_profile_with_seed_and_threads(
            &profile.camera,
            &f,
            cam_blind_seed.as_ref(),
            threads,
        );
        commit_samples.push(t0.elapsed().as_secs_f64());
        assert!(u_r == u_v, "non-deterministic camera commitment");
    }
    let (commit_s, commit_min_s, commit_max_s) = median_min_max(&commit_samples);

    // 2. Applying the edit in the clear: 1 warm-up + BENCH_REPS timed repetitions.
    let _ = desc.apply_with_threads(&v, threads);
    let mut apply_samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        let (w_clear, _rem_clear) = desc.apply_with_threads(&v, threads);
        apply_samples.push(t0.elapsed().as_secs_f64());
        assert_eq!(w_clear.len(), desc.output_len().unwrap());
    }
    let (apply_s, apply_min_s, apply_max_s) = median_min_max(&apply_samples);

    // 3. Camera ML-DSA-65 signing + Prover & serialization: 1 warm-up + BENCH_REPS timed repetitions.
    let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0xCAu8; mldsa::SEED_BYTES]);
    let cam_msg = CameraSignedMsg::from_edit_profile(&profile, &desc, u_v.clone());
    // `ZKD_BENCH_DIGEST=1` signs deterministically so that non-ZK proof bytes are reproducible
    // across processes and builds, and prints their SHAKE256 digest (a byte-identity oracle).
    let digest_mode = matches!(std::env::var("ZKD_BENCH_DIGEST").ok().as_deref(), Some("1"));
    let sign_t0 = Instant::now();
    let cam_sig = if digest_mode {
        cam_msg.sign_deterministic(&cam_sk)
    } else {
        cam_msg.sign(&cam_sk)
    };
    let sign_s = sign_t0.elapsed().as_secs_f64();
    let camera_commitment_bytes = cam_msg.commitment_bytes();
    let camera_sig_bytes = mldsa::SIGNATURE_BYTES;

    let (w_pub, warmup_proof, _) = prove_edit_compressed_with_blinding_timings(
        &profile,
        &f,
        &u_v,
        &t_inner,
        cam_blind_seed.as_ref(),
        &cam_pk,
        &cam_sig,
        &desc,
        threads,
    )
    .expect("compressed edit prover failed on warm-up");
    let proof_bytes = warmup_proof.to_bytes(&profile);
    if digest_mode && !profile.is_zk() {
        let mut xof = zkd_engine::xof::Shake256::new();
        xof.absorb(b"zkdrk-bench-proof-digest-v1");
        xof.absorb(&proof_bytes);
        let mut d = [0u8; 32];
        xof.squeeze(&mut d);
        eprintln!("PROOF_DIGEST edit={edit_str} bytes={} shake256={}", proof_bytes.len(), hex32(&d));
    }
    let ps = warmup_proof.size_breakdown(&profile);
    assert_eq!(proof_bytes.len(), ps.total_bytes);
    // Per-component sizes from the proof serializer: remainder commitment `u_rem`, SC_2 messages
    // (with the bit-plane claims `nu`), SC_1 messages, the bridge openings (`v_w`, `y_v`, `v_rem`,
    // `y_rem`), the ZK algebraic-mask commitment `u_alg`, every fold level, and the terminal.
    let fold_bytes = warmup_proof.fold_level_bytes(&profile);
    assert_eq!(fold_bytes.iter().sum::<usize>(), ps.folds_bytes);
    eprintln!(
        "PROOF_BREAKDOWN edit={edit_str} zk={} profile={} total={} u_rem={} sc2={} nu_bits={} sc1={} v_w={} y_v={} v_rem={} y_rem={} u_alg={} folds=[{}] terminal={} sc_norm_in_folds_terminal={}",
        profile.is_zk(),
        profile.id.name(),
        ps.total_bytes,
        ps.u_rem_bytes,
        ps.sc2_bytes,
        ps.nu_bits_bytes,
        ps.sc1_bytes,
        ps.v_w_bytes,
        ps.y_v_bytes,
        ps.v_rem_bytes,
        ps.y_rem_bytes,
        ps.u_alg_bytes,
        fold_bytes.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(","),
        ps.terminal_bytes,
        ps.sc_norm_bytes,
    );

    let mut prove_samples = Vec::with_capacity(reps);
    let mut serialize_samples = Vec::with_capacity(reps);
    let mut p_all = Vec::with_capacity(reps);
    for _ in 0..reps {
        let (_w_r, proof_r, pt) = prove_edit_compressed_with_blinding_timings(
            &profile,
            &f,
            &u_v,
            &t_inner,
            cam_blind_seed.as_ref(),
            &cam_pk,
            &cam_sig,
            &desc,
            threads,
        )
        .expect("compressed edit prover failed");
        // Separate proof generation time from clear edit application (`pt.apply_s`).
        prove_samples.push((pt.total_s - pt.apply_s).max(0.0));
        let ser_t0 = Instant::now();
        let bytes_r = proof_r.to_bytes(&profile);
        serialize_samples.push(ser_t0.elapsed().as_secs_f64());
        if profile.is_zk() {
            assert_eq!(bytes_r.len(), ps.total_bytes);
        } else {
            assert_eq!(bytes_r, proof_bytes);
        }
        p_all.push(pt);
    }
    if let Some(ref mut seed) = cam_blind_seed {
        zk::zeroize_bytes(seed);
    }
    let (prove_s, prove_min_s, prove_max_s) = median_min_max(&prove_samples);
    let (serialize_s, serialize_min_s, serialize_max_s) = median_min_max(&serialize_samples);

    // `BENCH_PROVE_ONLY=1`: report prover medians and stop (profiling runs).
    if matches!(std::env::var("BENCH_PROVE_ONLY").ok().as_deref(), Some("1")) {
        let med = |f: fn(&zkd_engine::compress::CompressedEditProveTimings) -> f64| -> f64 {
            median_of(&p_all.iter().map(f).collect::<Vec<_>>())
        };
        let folds: Vec<String> = (0..p_all[0].folds_s.len())
            .map(|i| {
                format!("{:.4}", median_of(&p_all.iter().map(|t| t.folds_s[i]).collect::<Vec<_>>()))
            })
            .collect();
        eprintln!(
            "PROVE_ONLY edit={edit_str} zk={} threads={threads} prove={prove_s:.4} rem_pack={:.4} rem_inner={:.4} rem_outer={:.4} sc2={:.4} sc1={:.4} stage1_v={:.4} stage1_rem={:.4} root_build={:.4} folds=[{}] terminal={:.4}",
            profile.is_zk(),
            med(|t| t.rem_pack_s),
            med(|t| t.rem_inner_s),
            med(|t| t.rem_outer_s),
            med(|t| t.sc2_s),
            med(|t| t.sc1_s),
            med(|t| t.stage1_v_s),
            med(|t| t.stage1_rem_s),
            med(|t| t.root_build_s),
            folds.join(","),
            med(|t| t.terminal_s),
        );
        eprintln!("PEAK_RSS bytes={}", peak_rss_bytes());
        let _ = (prove_min_s, prove_max_s, serialize_s, serialize_min_s, serialize_max_s);
        return;
    }

    // The verifier obtains the profile from the public statement alone.
    let stmt_t0 = Instant::now();
    let stmt_profile = zkd_engine::profile_builder::edit_profile_for_statement(&cam_msg, &desc)
        .expect("no profile for the public statement");
    let stmt_profile_s = stmt_t0.elapsed().as_secs_f64();
    assert!(stmt_profile == profile, "statement-derived profile differs from the prover's");
    if let Ok(out_path) = std::env::var("E2E_OUTPUT") {
        if !out_path.is_empty() {
            let t0 = Instant::now();
            write_output_image(&out_path, &w_pub, out_w, out_h, out_c);
            eprintln!(
                "OUTPUT path={out_path} {out_w}x{out_h}x{out_c} write_s={:.4}",
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // 4. Unkeyed Verifier (at `verify_threads`): 1 warm-up + BENCH_REPS reps.
    let (ok_warm, _) = verify_edit_compressed_with_timings(
        &profile,
        &cam_msg,
        &cam_pk,
        &cam_sig,
        &desc,
        &w_pub,
        &proof_bytes,
        verify_threads,
    );
    assert!(ok_warm, "authenticated compressed edit verification failed on warm-up");

    let mut verify_samples = Vec::with_capacity(reps);
    let mut v_all = Vec::with_capacity(reps);
    let mut all_verified = true;
    for _ in 0..reps {
        let (ok, vt) = verify_edit_compressed_with_timings(
            &profile,
            &cam_msg,
            &cam_pk,
            &cam_sig,
            &desc,
            &w_pub,
            &proof_bytes,
            verify_threads,
        );
        all_verified &= ok;
        verify_samples.push(vt.total_s);
        v_all.push(vt);
    }
    assert!(all_verified, "authenticated compressed edit verification failed");
    let (verify_s, verify_min_s, verify_max_s) = median_min_max(&verify_samples);

    // 5. Build reusable VerifierKey once per profile + benchmark keyed verification at 1T and all threads.
    let vk_t0 = Instant::now();
    let vk = VerifierKey::new_with_threads(&profile, threads);
    let vk_build_s = vk_t0.elapsed().as_secs_f64();
    let vk_bytes = vk.size_bytes();

    let (ok_vk_1t_warm, _) = verify_edit_compressed_with_key_timings(
        &vk,
        &cam_msg,
        &cam_pk,
        &cam_sig,
        &desc,
        &w_pub,
        &proof_bytes,
        1,
    );
    assert!(ok_vk_1t_warm, "keyed compressed edit verification (1T) failed on warm-up");

    let mut verify_vk_1t_samples = Vec::with_capacity(reps);
    let mut v_vk_1t_all = Vec::with_capacity(reps);
    for _ in 0..reps {
        let (ok, vt) = verify_edit_compressed_with_key_timings(
            &vk,
            &cam_msg,
            &cam_pk,
            &cam_sig,
            &desc,
            &w_pub,
            &proof_bytes,
            1,
        );
        all_verified &= ok;
        verify_vk_1t_samples.push(vt.total_s);
        v_vk_1t_all.push(vt);
    }
    assert!(all_verified, "keyed compressed edit verification (1T) failed");
    let (verify_vk_1t_s, verify_vk_1t_min_s, verify_vk_1t_max_s) =
        median_min_max(&verify_vk_1t_samples);

    let (verify_vk_all_s, verify_vk_all_min_s, verify_vk_all_max_s, v_vk_all_runs) = if threads == 1
    {
        (verify_vk_1t_s, verify_vk_1t_min_s, verify_vk_1t_max_s, v_vk_1t_all.clone())
    } else {
        let (ok_vk_all_warm, _) = verify_edit_compressed_with_key_timings(
            &vk,
            &cam_msg,
            &cam_pk,
            &cam_sig,
            &desc,
            &w_pub,
            &proof_bytes,
            threads,
        );
        assert!(ok_vk_all_warm, "keyed compressed edit verification (allT) failed on warm-up");
        let mut samples = Vec::with_capacity(reps);
        let mut runs = Vec::with_capacity(reps);
        for _ in 0..reps {
            let (ok, vt) = verify_edit_compressed_with_key_timings(
                &vk,
                &cam_msg,
                &cam_pk,
                &cam_sig,
                &desc,
                &w_pub,
                &proof_bytes,
                threads,
            );
            all_verified &= ok;
            samples.push(vt.total_s);
            runs.push(vt);
        }
        assert!(all_verified, "keyed compressed edit verification (allT) failed");
        let (med, mn, mx) = median_min_max(&samples);
        (med, mn, mx, runs)
    };

    // Median per-step prover and verifier breakdown columns.
    let rem_pack_s = median_of(&p_all.iter().map(|t| t.rem_pack_s).collect::<Vec<_>>());
    let rem_inner_s = median_of(&p_all.iter().map(|t| t.rem_inner_s).collect::<Vec<_>>());
    let rem_outer_s = median_of(&p_all.iter().map(|t| t.rem_outer_s).collect::<Vec<_>>());
    let sc2_s = median_of(&p_all.iter().map(|t| t.sc2_s).collect::<Vec<_>>());
    let sc1_s = median_of(&p_all.iter().map(|t| t.sc1_s).collect::<Vec<_>>());
    let stage1_v_s = median_of(&p_all.iter().map(|t| t.stage1_v_s).collect::<Vec<_>>());
    let stage1_rem_s = median_of(&p_all.iter().map(|t| t.stage1_rem_s).collect::<Vec<_>>());
    let root_build_s = median_of(&p_all.iter().map(|t| t.root_build_s).collect::<Vec<_>>());
    let terminal_s = median_of(&p_all.iter().map(|t| t.terminal_s).collect::<Vec<_>>());
    let peak_table_bytes = p_all.iter().map(|t| t.peak_table_bytes).max().unwrap_or(0);

    let mut pf = [0.0f64; 5];
    for idx in 0..5 {
        let vals: Vec<f64> =
            p_all.iter().map(|t| t.folds_s.get(idx).copied().unwrap_or(0.0)).collect();
        pf[idx] = median_of(&vals);
    }

    let v_sig_s = median_of(&v_all.iter().map(|t| t.sig_verify_s).collect::<Vec<_>>());
    let v_decode_s = median_of(&v_all.iter().map(|t| t.decode_s).collect::<Vec<_>>());
    let v_pub_image_s = median_of(&v_all.iter().map(|t| t.pub_image_s).collect::<Vec<_>>());
    let v_sc2_s = median_of(&v_all.iter().map(|t| t.sc2_verify_s).collect::<Vec<_>>());
    let v_sc1_s = median_of(&v_all.iter().map(|t| t.sc1_verify_s).collect::<Vec<_>>());
    let v_root_compile_s = median_of(&v_all.iter().map(|t| t.root_compile_s).collect::<Vec<_>>());
    let v_terminal_s = median_of(&v_all.iter().map(|t| t.terminal_s).collect::<Vec<_>>());
    let mut vf = [0.0f64; 5];
    for idx in 0..5 {
        let vals: Vec<f64> =
            v_all.iter().map(|t| t.folds_s.get(idx).copied().unwrap_or(0.0)).collect();
        vf[idx] = median_of(&vals);
    }

    let v_vk_1t_pub_image_s =
        median_of(&v_vk_1t_all.iter().map(|t| t.pub_image_s).collect::<Vec<_>>());
    let v_vk_1t_sc2_s = median_of(&v_vk_1t_all.iter().map(|t| t.sc2_verify_s).collect::<Vec<_>>());
    let v_vk_1t_sc1_s = median_of(&v_vk_1t_all.iter().map(|t| t.sc1_verify_s).collect::<Vec<_>>());
    let v_vk_1t_root_compile_s =
        median_of(&v_vk_1t_all.iter().map(|t| t.root_compile_s).collect::<Vec<_>>());
    let v_vk_1t_terminal_s =
        median_of(&v_vk_1t_all.iter().map(|t| t.terminal_s).collect::<Vec<_>>());
    let mut vf_vk_1t = [0.0f64; 6];
    for idx in 0..6 {
        let vals: Vec<f64> = v_vk_1t_all
            .iter()
            .map(|t| t.folds_s.get(idx).copied().unwrap_or(0.0))
            .collect();
        vf_vk_1t[idx] = median_of(&vals);
    }

    let v_vk_all_root_compile_s =
        median_of(&v_vk_all_runs.iter().map(|t| t.root_compile_s).collect::<Vec<_>>());
    let v_vk_all_terminal_s =
        median_of(&v_vk_all_runs.iter().map(|t| t.terminal_s).collect::<Vec<_>>());
    let mut vf_vk_all = [0.0f64; 6];
    for idx in 0..6 {
        let vals: Vec<f64> = v_vk_all_runs
            .iter()
            .map(|t| t.folds_s.get(idx).copied().unwrap_or(0.0))
            .collect();
        vf_vk_all[idx] = median_of(&vals);
    }

    // Fold-1 and keyed verifier median breakdowns to stderr.
    if !p_all[0].fold_steps.is_empty() {
        let f1p_med = |f: fn(&zkd_engine::fold::FoldProveStepTimings) -> f64| -> f64 {
            median_of(&p_all.iter().map(|t| f(&t.fold_steps[0])).collect::<Vec<_>>())
        };
        eprintln!(
            "FOLD1_PROVE_MEDIAN total={:.4}s t_hat={:.4}s u1={:.4}s jl_proj={:.4}s jl_lifts={:.4}s b_lifts={:.4}s agg={:.4}s h_cross={:.4}s u2={:.4}s z_fold={:.4}s next_rel={:.4}s",
            f1p_med(|s| s.total_s),
            f1p_med(|s| s.t_hat_s),
            f1p_med(|s| s.u1_s),
            f1p_med(|s| s.jl_proj_s),
            f1p_med(|s| s.jl_lifts_s),
            f1p_med(|s| s.b_lifts_s),
            f1p_med(|s| s.agg_s),
            f1p_med(|s| s.h_cross_s),
            f1p_med(|s| s.u2_s),
            f1p_med(|s| s.z_fold_s),
            f1p_med(|s| s.next_rel_s),
        );
    }
    if !v_all[0].fold_steps.is_empty() {
        let f1v_med = |f: fn(&zkd_engine::fold::FoldVerifyStepTimings) -> f64| -> f64 {
            median_of(&v_all.iter().map(|t| f(&t.fold_steps[0])).collect::<Vec<_>>())
        };
        eprintln!(
            "FOLD1_VERIFY_MEDIAN threads={verify_threads} total={:.4}s jl_check={:.4}s jl_lifts={:.4}s agg={:.4}s next_rel={:.4}s",
            f1v_med(|s| s.total_s),
            f1v_med(|s| s.jl_check_s),
            f1v_med(|s| s.jl_lifts_s),
            f1v_med(|s| s.agg_s),
            f1v_med(|s| s.next_rel_s),
        );
    }
    if !v_vk_1t_all[0].fold_steps.is_empty() {
        let f1vk_med = |f: fn(&zkd_engine::fold::FoldVerifyStepTimings) -> f64| -> f64 {
            median_of(&v_vk_1t_all.iter().map(|t| f(&t.fold_steps[0])).collect::<Vec<_>>())
        };
        eprintln!(
            "FOLD1_VK_1T_VERIFY_MEDIAN total={:.4}s jl_check={:.4}s jl_lifts={:.4}s agg={:.4}s next_rel={:.4}s",
            f1vk_med(|s| s.total_s),
            f1vk_med(|s| s.jl_check_s),
            f1vk_med(|s| s.jl_lifts_s),
            f1vk_med(|s| s.agg_s),
            f1vk_med(|s| s.next_rel_s),
        );
    }
    if v_all[0].fold_steps.get(1).is_some() && v_vk_1t_all[0].fold_steps.get(1).is_some() {
        let f2v_med = |f: fn(&zkd_engine::fold::FoldVerifyStepTimings) -> f64| -> f64 {
            median_of(&v_all.iter().map(|t| f(&t.fold_steps[1])).collect::<Vec<_>>())
        };
        let f2vk_med = |f: fn(&zkd_engine::fold::FoldVerifyStepTimings) -> f64| -> f64 {
            median_of(&v_vk_1t_all.iter().map(|t| f(&t.fold_steps[1])).collect::<Vec<_>>())
        };
        eprintln!(
            "FOLD2_VERIFY_MEDIAN threads={verify_threads} total={:.4}s jl_lifts={:.4}s agg={:.4}s | VK_1T total={:.4}s jl_lifts={:.4}s agg={:.4}s",
            f2v_med(|s| s.total_s),
            f2v_med(|s| s.jl_lifts_s),
            f2v_med(|s| s.agg_s),
            f2vk_med(|s| s.total_s),
            f2vk_med(|s| s.jl_lifts_s),
            f2vk_med(|s| s.agg_s),
        );
    }
    if profile.is_zk() {
        eprintln!(
            "VK_VERIFY_1T_MEDIAN vk_build={vk_build_s:.4}s vk_bytes={vk_bytes} total={verify_vk_1t_s:.4}s pub_image={v_vk_1t_pub_image_s:.4}s sc2={v_vk_1t_sc2_s:.4}s sc1={v_vk_1t_sc1_s:.4}s root_compile={v_vk_1t_root_compile_s:.6}s folds=[{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}] term={v_vk_1t_terminal_s:.4}s",
            vf_vk_1t[0], vf_vk_1t[1], vf_vk_1t[2], vf_vk_1t[3], vf_vk_1t[4], vf_vk_1t[5],
        );
        eprintln!(
            "VK_VERIFY_ALL_MEDIAN threads={threads} total={verify_vk_all_s:.4}s root_compile={v_vk_all_root_compile_s:.6}s folds=[{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}] term={v_vk_all_terminal_s:.4}s",
            vf_vk_all[0], vf_vk_all[1], vf_vk_all[2], vf_vk_all[3], vf_vk_all[4], vf_vk_all[5],
        );
    } else {
        eprintln!(
            "VK_VERIFY_1T_MEDIAN vk_build={vk_build_s:.4}s vk_bytes={vk_bytes} total={verify_vk_1t_s:.4}s pub_image={v_vk_1t_pub_image_s:.4}s sc1={v_vk_1t_sc1_s:.4}s root_compile={v_vk_1t_root_compile_s:.6}s folds=[{:.4},{:.4},{:.4},{:.4},{:.4}] term={v_vk_1t_terminal_s:.4}s",
            vf_vk_1t[0], vf_vk_1t[1], vf_vk_1t[2], vf_vk_1t[3], vf_vk_1t[4],
        );
        eprintln!(
            "VK_VERIFY_ALL_MEDIAN threads={threads} total={verify_vk_all_s:.4}s root_compile={v_vk_all_root_compile_s:.6}s folds=[{:.4},{:.4},{:.4},{:.4},{:.4}] term={v_vk_all_terminal_s:.4}s",
            vf_vk_all[0], vf_vk_all[1], vf_vk_all[2], vf_vk_all[3], vf_vk_all[4],
        );
    }

    let mut zk_jl_med = [0.0f64; 6];
    for idx in 0..6 {
        let vals: Vec<f64> = p_all
            .iter()
            .map(|t| t.zk_jl_tries.get(idx).copied().unwrap_or(0) as f64)
            .collect();
        zk_jl_med[idx] = median_of(&vals);
    }
    let zk_term_jl_med =
        median_of(&p_all.iter().map(|t| t.zk_terminal_jl_tries as f64).collect::<Vec<_>>());
    let zk_rej1_s1_med = median_of(
        &p_all
            .iter()
            .map(|t| t.zk_terminal_rej1_tries.0 as f64)
            .collect::<Vec<_>>(),
    );
    let zk_rej1_s2_med = median_of(
        &p_all
            .iter()
            .map(|t| t.zk_terminal_rej1_tries.1 as f64)
            .collect::<Vec<_>>(),
    );
    let pf6 = median_of(
        &p_all
            .iter()
            .map(|t| t.folds_s.get(5).copied().unwrap_or(0.0))
            .collect::<Vec<_>>(),
    );
    let vf6 = median_of(
        &v_all
            .iter()
            .map(|t| t.folds_s.get(5).copied().unwrap_or(0.0))
            .collect::<Vec<_>>(),
    );
    if profile.is_zk() {
        eprintln!(
            "ZK_SUMMARY u_alg_bytes={} sc_norm_bytes={} fold6_s={pf6:.4} v_fold6_s={vf6:.4} v_vk_1t_fold6_s={:.4} vk_build_s={vk_build_s:.4} vk_bytes={vk_bytes} verify_vk_1t_s={verify_vk_1t_s:.4} jl_tries_med=[{:.1},{:.1},{:.1},{:.1},{:.1},{:.1}] term_jl_med={zk_term_jl_med:.1} rej1_med=({zk_rej1_s1_med:.1},{zk_rej1_s2_med:.1})",
            ps.u_alg_bytes,
            ps.sc_norm_bytes,
            vf_vk_1t[5],
            zk_jl_med[0],
            zk_jl_med[1],
            zk_jl_med[2],
            zk_jl_med[3],
            zk_jl_med[4],
            zk_jl_med[5],
        );

        let root_u_alg = median_of(&p_all.iter().map(|t| t.zk_root_u_alg_s).collect::<Vec<_>>());
        let root_v_w = median_of(&p_all.iter().map(|t| t.zk_root_v_w_s).collect::<Vec<_>>());
        let root_blind =
            median_of(&p_all.iter().map(|t| t.zk_root_blind_sample_s).collect::<Vec<_>>());
        let root_compile =
            median_of(&p_all.iter().map(|t| t.zk_root_compile_s).collect::<Vec<_>>());
        eprintln!(
            "ZK_ROOT_PROVE_MEDIAN sc1={sc1_s:.4}s stage1_v={stage1_v_s:.4}s (v_w={root_v_w:.4}s) u_alg={root_u_alg:.4}s root_compile={root_compile:.4}s blind_sample={root_blind:.4}s"
        );

        let n_folds = p_all[0].zk_fold_steps.len();
        for idx in 0..n_folds {
            let fmed = |f: fn(&zkd_engine::fold::ZkFoldProveStepTimings) -> f64| -> f64 {
                median_of(&p_all.iter().map(|t| f(&t.zk_fold_steps[idx])).collect::<Vec<_>>())
            };
            eprintln!(
                "ZK_FOLD{}_PROVE_MEDIAN total={:.4}s header={:.4}s t_hat={:.4}s u1_setup={:.4}s blind_samp={:.4}s jl={:.4}s(g={:.4},c={:.4},p={:.4}) sign_sch={:.4}s sc_norm={:.4}s lifts_prep={:.4}s lifts_alloc={:.4}s lifts_map={:.4}s lifts_ct={:.4}s y_drop={:.4}s b_lifts={:.4}s agg={:.4}s h_cross={:.4}s u2={:.4}s z_fold={:.4}s next_rel={:.4}s",
                idx + 1,
                fmed(|s| s.total_s),
                fmed(|s| s.header_s),
                fmed(|s| s.t_hat_s),
                fmed(|s| s.masks_u1_s),
                fmed(|s| s.blind_sample_s),
                fmed(|s| s.jl_total_s),
                fmed(|s| s.jl_gauss_s),
                fmed(|s| s.jl_commit_s),
                fmed(|s| s.jl_proj_s),
                fmed(|s| s.sign_schnorr_s),
                fmed(|s| s.sc_norm_s),
                fmed(|s| s.lifts_prep_s),
                fmed(|s| s.lifts_alloc_s),
                fmed(|s| s.jl_lifts_map_s),
                fmed(|s| s.jl_lifts_ct_s),
                fmed(|s| s.y_ntt_drop_s),
                fmed(|s| s.b_lifts_s),
                fmed(|s| s.agg_s),
                fmed(|s| s.h_cross_s),
                fmed(|s| s.u2_s),
                fmed(|s| s.z_fold_s),
                fmed(|s| s.next_rel_s),
            );
        }

        let tmed = |f: fn(&zkd_engine::fold::ZkTerminalProveTimings) -> f64| -> f64 {
            median_of(&p_all.iter().map(|t| f(&t.zk_terminal_timings)).collect::<Vec<_>>())
        };
        eprintln!(
            "ZK_TERM_PROVE_MEDIAN total={:.4}s prep_exp={:.4}s t_fixed={:.4}s blind_samp={:.4}s jl={:.4}s(g={:.4},c={:.4},p={:.4}) sign_sch={:.4}s sc_norm={:.4}s lifts_map={:.4}s lifts_ct={:.4}s b_lifts={:.4}s agg={:.4}s h_mu={:.4}s rej1_s1={:.4}s(g={:.4},ntt={:.4},sh={:.4}) rej1_s2={:.4}s(g={:.4},ntt={:.4},sh={:.4})",
            tmed(|s| s.total_s),
            tmed(|s| s.prep_expand_s),
            tmed(|s| s.t_fixed_s),
            tmed(|s| s.blind_sample_s),
            tmed(|s| s.jl_total_s),
            tmed(|s| s.jl_gauss_s),
            tmed(|s| s.jl_commit_s),
            tmed(|s| s.jl_proj_s),
            tmed(|s| s.sign_schnorr_s),
            tmed(|s| s.sc_norm_s),
            tmed(|s| s.jl_lifts_map_s),
            tmed(|s| s.jl_lifts_ct_s),
            tmed(|s| s.b_lifts_s),
            tmed(|s| s.agg_s),
            tmed(|s| s.h_mu_s),
            tmed(|s| s.rej1_s1_wall_s),
            tmed(|s| s.rej1_s1_gauss_s),
            tmed(|s| s.rej1_s1_ntt_matvec_s),
            tmed(|s| s.rej1_s1_shift_rej_s),
            tmed(|s| s.rej1_s2_wall_s),
            tmed(|s| s.rej1_s2_gauss_s),
            tmed(|s| s.rej1_s2_ntt_matvec_s),
            tmed(|s| s.rej1_s2_shift_rej_s),
        );

        // Detailed 1T keyed verifier breakdown across all folds + terminal.
        for idx in 0..v_vk_1t_all[0].fold_steps.len() {
            let vmed = |f: fn(&zkd_engine::fold::FoldVerifyStepTimings) -> f64| -> f64 {
                median_of(&v_vk_1t_all.iter().map(|t| f(&t.fold_steps[idx])).collect::<Vec<_>>())
            };
            eprintln!(
                "ZK_FOLD{}_VK_1T_VERIFY_MEDIAN total={:.4}s jl_check={:.4}s jl_lifts={:.4}s(map={:.4},ct={:.4}) agg={:.4}s next_rel={:.4}s",
                idx + 1,
                vmed(|s| s.total_s),
                vmed(|s| s.jl_check_s),
                vmed(|s| s.jl_lifts_s),
                vmed(|s| s.jl_lifts_map_s),
                vmed(|s| s.jl_lifts_ct_s),
                vmed(|s| s.agg_s),
                vmed(|s| s.next_rel_s),
            );
        }
        let vtmed = |f: fn(&zkd_engine::fold::ZkTerminalVerifyTimings) -> f64| -> f64 {
            median_of(&v_vk_1t_all.iter().map(|t| f(&t.zk_terminal_timings)).collect::<Vec<_>>())
        };
        eprintln!(
            "ZK_TERM_VK_1T_VERIFY_MEDIAN total={:.4}s checks={:.4}s sc_norm={:.4}s lifts_map={:.4}s lifts_ct={:.4}s agg={:.4}s matvec_t={:.4}s matvec_mu={:.4}s",
            vtmed(|s| s.total_s),
            vtmed(|s| s.checks_s),
            vtmed(|s| s.sc_norm_s),
            vtmed(|s| s.jl_lifts_map_s),
            vtmed(|s| s.jl_lifts_ct_s),
            vtmed(|s| s.agg_s),
            vtmed(|s| s.matvec_t_s),
            vtmed(|s| s.matvec_mu_s),
        );
    }

    let (m_rem, r_rem, k_rem, k2_rem) =
        pr.map_or((0, 0, 0, 0), |p| (p.m, p.r, p.kappa, p.kappa2));

    println!(
        "# provenance edit={edit_str} zk={} camera_profile={cam_profile_str} camera_digest={} edit_profile={edit_profile_str} edit_digest={} input={img_w}x{img_h}x{channels} output={out_w}x{out_h}x{out_c} channel_convention={} threads={threads} verify_threads={verify_threads} warmup=1 reps={reps}",
        profile.is_zk(),
        hex32(&profile.camera.camera_digest),
        hex32(&profile.edit_digest),
        profile.camera.pixel_format.as_str(),
    );
    println!(
        "# vk vk_build_s={vk_build_s:.4} vk_bytes={vk_bytes} cached_matrix_bytes={} total_matrix_bytes={} cached_entries={} total_entries={} full_cache={}",
        vk.cached_matrix_bytes(),
        vk.total_matrix_bytes(),
        vk.cached_matrix_entries(),
        vk.total_matrix_entries(),
        vk.is_full_cache(),
    );
    println!(
        "# note signature_scheme=ML-DSA-65 mldsa_backend={} camera_sig_bytes={camera_sig_bytes} (verified in verify_s); proof_bytes excludes camera_commitment_bytes={camera_commitment_bytes}, signed metadata, and camera_sig_bytes={camera_sig_bytes}; prove_s excludes clear edit application (apply_s) and wire serialization (serialize_s)",
        mldsa::backend_name(),
    );
    println!(
        "edit,camera_profile,edit_profile,w,h,channels,out_w,out_h,out_c,m_v,r_v,m_rem,r_rem,ell_v,ell_w,\
kappa_v,kappa2_v,kappa_rem,kappa2_rem,n0,beta0,num_folds,terminal_mode,threads,reps,\
commit_s,commit_min_s,commit_max_s,apply_s,apply_min_s,apply_max_s,\
prove_s,prove_min_s,prove_max_s,serialize_s,serialize_min_s,serialize_max_s,\
verify_s,verify_min_s,verify_max_s,\
rem_pack_s,rem_inner_s,rem_outer_s,sc2_s,sc1_s,stage1_v_s,stage1_rem_s,root_build_s,\
fold1_s,fold2_s,fold3_s,fold4_s,fold5_s,terminal_s,peak_table_bytes,\
v_sig_s,v_decode_s,v_pub_image_s,v_sc2_s,v_sc1_s,v_root_compile_s,v_fold1_s,v_fold2_s,v_fold3_s,v_fold4_s,v_fold5_s,v_terminal_s,\
verify_threads,vk_build_s,vk_bytes,verify_vk_1t_s,verify_vk_1t_min_s,verify_vk_1t_max_s,verify_vk_all_s,verify_vk_all_min_s,verify_vk_all_max_s,\
v_vk_1t_root_compile_s,v_vk_1t_fold1_s,v_vk_1t_fold2_s,v_vk_1t_fold3_s,v_vk_1t_fold4_s,v_vk_1t_fold5_s,v_vk_1t_terminal_s,\
camera_commitment_bytes,camera_sig_bytes,proof_bytes,u_rem_bytes,sc2_bytes,nu_bits_bytes,sc1_bytes,v_w_bytes,y_v_bytes,v_rem_bytes,y_rem_bytes,header_bytes,folds_bytes,terminal_bytes,verified,\
zk_jl1_tries,zk_jl2_tries,zk_jl3_tries,zk_jl4_tries,zk_jl5_tries,zk_jl6_tries,zk_term_jl_tries,zk_term_rej1_s1_tries,zk_term_rej1_s2_tries"
    );
    println!(
        "{edit_str},{cam_profile_str},{edit_profile_str},{img_w},{img_h},{channels},{out_w},{out_h},{out_c},{},{},{m_rem},{r_rem},{ell_v},{ell_w},\
{},{},{k_rem},{k2_rem},{n_0},{},{},{mode_str},{threads},{reps},\
{commit_s:.4},{commit_min_s:.4},{commit_max_s:.4},{apply_s:.4},{apply_min_s:.4},{apply_max_s:.4},\
{prove_s:.4},{prove_min_s:.4},{prove_max_s:.4},{serialize_s:.4},{serialize_min_s:.4},{serialize_max_s:.4},\
{verify_s:.4},{verify_min_s:.4},{verify_max_s:.4},\
{rem_pack_s:.4},{rem_inner_s:.4},{rem_outer_s:.4},{sc2_s:.4},{sc1_s:.4},{stage1_v_s:.4},{stage1_rem_s:.4},{root_build_s:.4},\
{:.4},{:.4},{:.4},{:.4},{:.4},{terminal_s:.4},{peak_table_bytes},\
{v_sig_s:.6},{v_decode_s:.4},{v_pub_image_s:.4},{v_sc2_s:.4},{v_sc1_s:.4},{v_root_compile_s:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{v_terminal_s:.4},\
{verify_threads},{vk_build_s:.4},{vk_bytes},{verify_vk_1t_s:.4},{verify_vk_1t_min_s:.4},{verify_vk_1t_max_s:.4},{verify_vk_all_s:.4},{verify_vk_all_min_s:.4},{verify_vk_all_max_s:.4},\
{v_vk_1t_root_compile_s:.6},{:.4},{:.4},{:.4},{:.4},{:.4},{v_vk_1t_terminal_s:.4},\
{camera_commitment_bytes},{camera_sig_bytes},{},{},{},{},{},{},{},{},{},{},{},{},{all_verified},\
{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{zk_term_jl_med:.1},{zk_rej1_s1_med:.1},{zk_rej1_s2_med:.1}",
        pv.m,
        pv.r,
        pv.kappa,
        pv.kappa2,
        cfg.beta_0,
        schedule.levels.len(),
        pf[0],
        pf[1],
        pf[2],
        pf[3],
        pf[4],
        vf[0],
        vf[1],
        vf[2],
        vf[3],
        vf[4],
        vf_vk_1t[0],
        vf_vk_1t[1],
        vf_vk_1t[2],
        vf_vk_1t[3],
        vf_vk_1t[4],
        ps.total_bytes,
        ps.u_rem_bytes,
        ps.sc2_bytes,
        ps.nu_bits_bytes,
        ps.sc1_bytes,
        ps.v_w_bytes,
        ps.y_v_bytes,
        ps.v_rem_bytes,
        ps.y_rem_bytes,
        ps.header_bytes,
        ps.folds_bytes,
        ps.terminal_bytes,
        zk_jl_med[0],
        zk_jl_med[1],
        zk_jl_med[2],
        zk_jl_med[3],
        zk_jl_med[4],
        zk_jl_med[5],
    );
    eprintln!(
        "PIPELINE_SUMMARY edit={edit_str} zk={} input={input_label} geometry={img_w}x{img_h} profile={edit_profile_str} camera={cam_profile_str} profile_derive_s={profile_derive_s:.4} stmt_profile_s={stmt_profile_s:.4} commit_s={commit_s:.4} sign_s={sign_s:.4} apply_s={apply_s:.4} prove_s={prove_s:.4} prove_min_s={prove_min_s:.4} prove_max_s={prove_max_s:.4} verify_s={verify_s:.4} verify_vk_1t_s={verify_vk_1t_s:.4} vk_bytes={vk_bytes} proof_bytes={} verified={all_verified}",
        profile.is_zk(),
        ps.total_bytes,
    );
    eprintln!("PEAK_RSS bytes={}", peak_rss_bytes());
}

/// Input frame read from `E2E_INPUT`: interleaved 8-bit RGB pixels and, for PPM files, `(W, H)`.
struct InputImage {
    pixels: Vec<u8>,
    dims: Option<(usize, usize)>,
}

/// Read a binary PPM (`P6`, maxval 255) or a raw interleaved RGB file.
fn read_input_image(path: &str) -> InputImage {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read E2E_INPUT {path}: {e}"));
    if !data.starts_with(b"P6") {
        return InputImage { pixels: data, dims: None };
    }
    // Header: magic, width, height, maxval as whitespace-separated tokens (with `#` comments),
    // followed by exactly one whitespace byte before the pixel data.
    let mut pos = 2usize;
    let mut fields = [0usize; 3];
    for field in fields.iter_mut() {
        loop {
            while pos < data.len() && data[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < data.len() && data[pos] == b'#' {
                while pos < data.len() && data[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        let start = pos;
        while pos < data.len() && data[pos].is_ascii_digit() {
            pos += 1;
        }
        *field = std::str::from_utf8(&data[start..pos]).unwrap().parse().expect("PPM header");
    }
    assert_eq!(fields[2], 255, "PPM maxval must be 255");
    pos += 1;
    let (w, h) = (fields[0], fields[1]);
    let pixels = data[pos..].to_vec();
    assert_eq!(pixels.len(), w * h * 3, "PPM pixel payload size mismatch");
    InputImage { pixels, dims: Some((w, h)) }
}

/// Write the public edited image losslessly as PPM (3 channels) or PGM (1 channel).
fn write_output_image(path: &str, w: &[u8], width: usize, height: usize, channels: usize) {
    let magic = match channels {
        3 => "P6",
        1 => "P5",
        c => panic!("unsupported output channel count {c}"),
    };
    assert_eq!(w.len(), width * height * channels);
    let mut out = format!("{magic}\n{width} {height}\n255\n").into_bytes();
    out.extend_from_slice(w);
    std::fs::write(path, out).unwrap_or_else(|e| panic!("cannot write E2E_OUTPUT {path}: {e}"));
}

/// Peak resident set size of this process in bytes from `getrusage(RUSAGE_SELF)`.
///
/// `ru_maxrss` is reported in KiB on Linux and in bytes on macOS.
fn peak_rss_bytes() -> u64 {
    // `struct rusage` on 64-bit Linux and macOS: two `struct timeval` (16 bytes each) followed
    // by fourteen `long` fields, the first of which is `ru_maxrss`.
    #[repr(C)]
    struct RUsage {
        times: [i64; 4],
        fields: [i64; 14],
    }
    extern "C" {
        fn getrusage(who: i32, usage: *mut RUsage) -> i32;
    }
    let mut ru = RUsage { times: [0; 4], fields: [0; 14] };
    // SAFETY: `RUsage` matches the size and layout of `struct rusage` on supported targets.
    if unsafe { getrusage(0, &mut ru) } != 0 {
        return 0;
    }
    let maxrss = ru.fields[0].max(0) as u64;
    if cfg!(target_os = "macos") {
        maxrss
    } else {
        maxrss * 1024
    }
}
