use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const REF_SOURCES: &[&str] = &[
    "sign.c",
    "packing.c",
    "polyvec.c",
    "poly.c",
    "ntt.c",
    "reduce.c",
    "rounding.c",
    "fips202.c",
    "symmetric-shake.c",
];

const AVX2_SOURCES: &[&str] = &[
    "sign.c",
    "packing.c",
    "polyvec.c",
    "poly.c",
    "consts.c",
    "rejsample.c",
    "rounding.c",
    "fips202.c",
    "fips202x4.c",
    "symmetric-shake.c",
    "ntt.S",
    "invntt.S",
    "pointwise.S",
    "shuffle.S",
    "f1600x4.S",
];

const NEON_SOURCES: &[&str] = &[
    "zkd_mldsa65_scu.c",
    "src/native/aarch64/src/mldsa_ntt_aarch64_asm.S",
    "src/native/aarch64/src/mldsa_intt_aarch64_asm.S",
    "src/native/aarch64/src/mldsa_pointwise_montgomery_aarch64_asm.S",
    "src/native/aarch64/src/mldsa_poly_caddq_aarch64_asm.S",
    "src/native/aarch64/src/mldsa_poly_chknorm_aarch64_asm.S",
    "src/native/aarch64/src/mldsa_poly_decompose_32_aarch64_asm.S",
    "src/native/aarch64/src/mldsa_poly_use_hint_32_aarch64_asm.S",
    "src/native/aarch64/src/mldsa_polyvecl_pointwise_acc_montgomery_l5_aarch64_asm.S",
    "src/native/aarch64/src/mldsa_polyz_unpack_19_aarch64_asm.S",
    "src/native/aarch64/src/mldsa_rej_uniform_aarch64_asm.S",
    "src/native/aarch64/src/mldsa_rej_uniform_eta4_aarch64_asm.S",
    "src/fips202/native/aarch64/src/keccak_f1600_x1_scalar_aarch64_asm.S",
    "src/fips202/native/aarch64/src/keccak_f1600_x1_v84a_aarch64_asm.S",
    "src/fips202/native/aarch64/src/keccak_f1600_x2_v84a_aarch64_asm.S",
    "src/fips202/native/aarch64/src/keccak_f1600_x4_v8a_scalar_hybrid_aarch64_asm.S",
    "src/fips202/native/aarch64/src/keccak_f1600_x4_v8a_v84a_scalar_hybrid_aarch64_asm.S",
];

fn run_cmd(cmd: &mut Command, what: &str) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn {what}: {e}"));
    assert!(status.success(), "{what} failed with status {status}");
}

fn resolve_tool(env_base: &str, default_native: &str, target: &str, host: &str) -> String {
    if target != host {
        let target_key = format!("{env_base}_{}", target.replace('-', "_"));
        println!("cargo:rerun-if-env-changed={target_key}");
        if let Ok(val) = env::var(&target_key) {
            if !val.is_empty() {
                return val;
            }
        }
    }
    if let Ok(val) = env::var(env_base) {
        if !val.is_empty() {
            return val;
        }
    }
    if target != host && target == "aarch64-unknown-linux-gnu" {
        return match env_base {
            "CC" => "aarch64-linux-gnu-gcc".to_string(),
            "AR" => "aarch64-linux-gnu-ar".to_string(),
            _ => default_native.to_string(),
        };
    }
    default_native.to_string()
}

fn resolve_cflags(target: &str) -> Vec<String> {
    let mut flags = Vec::new();
    let target_key = format!("CFLAGS_{}", target.replace('-', "_"));
    println!("cargo:rerun-if-env-changed={target_key}");
    println!("cargo:rerun-if-env-changed=CFLAGS");
    let raw = env::var(&target_key)
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| env::var("CFLAGS").ok());
    if let Some(val) = raw {
        flags.extend(val.split_whitespace().map(str::to_string));
    }
    flags
}

fn compile_archive(
    cc: &str,
    ar: &str,
    src_dir: &Path,
    sources: &[&str],
    obj_dir: &Path,
    lib_path: &Path,
    extra_flags: &[&str],
    user_cflags: &[String],
) {
    fs::create_dir_all(obj_dir).expect("failed to create object directory");

    let mut objects: Vec<PathBuf> = Vec::with_capacity(sources.len());
    for &file in sources {
        let src_path = src_dir.join(file);
        let obj_name = format!("{}.o", file.replace(['/', '.'], "_"));
        let obj_path = obj_dir.join(obj_name);

        let mut cmd = Command::new(cc);
        cmd.arg("-c")
            .arg("-O3")
            .arg("-fPIC")
            .args(extra_flags)
            .args(user_cflags)
            .arg("-I")
            .arg(src_dir)
            .arg(&src_path)
            .arg("-o")
            .arg(&obj_path);

        if env::var("TARGET").as_deref() == Ok("wasm32-unknown-unknown") {
            cmd.arg("--target=wasm32-unknown-unknown");
        }

        run_cmd(&mut cmd, &format!("compiling {}", src_path.display()));
        objects.push(obj_path);
    }

    if lib_path.exists() {
        fs::remove_file(lib_path)
            .unwrap_or_else(|e| panic!("failed to remove stale {}: {e}", lib_path.display()));
    }

    let mut ar_cmd = Command::new(ar);
    ar_cmd.arg("rcs").arg(lib_path);
    for obj in &objects {
        ar_cmd.arg(obj);
    }
    run_cmd(&mut ar_cmd, &format!("archiving {}", lib_path.display()));
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(mldsa_avx2)");
    println!("cargo:rustc-check-cfg=cfg(mldsa_neon)");
    // `zkd_slow_mul64`: the target's usual cores have an iterative 64-bit integer multiplier
    // (Neoverse-N1, Cortex-A: one `mul` per 3 cycles and one `umulh` per 4 on N1). Kernels then
    // prefer forms with fewer 64-bit multiplies (nine-product Karatsuba in the NTT slot
    // accumulator and in `F_{q^4}`). Apple cores issue two 64-bit multiplies per cycle, so
    // macOS keeps the sixteen-product forms. `ZKD_A64_FAST_MUL=1` selects those on any
    // AArch64 build and `ZKD_A64_SLOW_MUL=1` selects the Karatsuba forms on macOS (for
    // comparisons on Apple hardware).
    println!("cargo:rustc-check-cfg=cfg(zkd_slow_mul64)");
    println!("cargo:rustc-check-cfg=cfg(zkd_apple_neon_field)");
    println!("cargo:rerun-if-env-changed=ZKD_A64_FAST_MUL");
    println!("cargo:rerun-if-env-changed=ZKD_A64_SLOW_MUL");
    println!("cargo:rerun-if-env-changed=ZKD_APPLE_NEON_FIELD");
    let env_is_one = |name: &str| env::var(name).map(|v| v == "1").unwrap_or(false);
    let is_macos = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
        && !env_is_one("ZKD_A64_FAST_MUL")
        && (!is_macos || env_is_one("ZKD_A64_SLOW_MUL"))
    {
        println!("cargo:rustc-cfg=zkd_slow_mul64");
    }
    if is_macos && env_is_one("ZKD_APPLE_NEON_FIELD") {
        println!("cargo:rustc-cfg=zkd_apple_neon_field");
    }
    println!("cargo:rerun-if-changed=../../vendor/mldsa");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");
    println!("cargo:rerun-if-env-changed=ZKD_MLDSA_REF");

    let target = env::var("TARGET").unwrap_or_default();
    let host = env::var("HOST").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_endian = env::var("CARGO_CFG_TARGET_ENDIAN").unwrap_or_default();
    let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let force_ref = env::var("ZKD_MLDSA_REF")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let use_avx2 =
        target_arch == "x86_64" && target_features.split(',').any(|feat| feat == "avx2");
    let use_neon = target_arch == "aarch64" && target_endian == "little" && !force_ref;

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cc = resolve_tool("CC", if target == "wasm32-unknown-unknown" { "clang" } else { "cc" }, &target, &host);
    let ar = resolve_tool("AR", "ar", &target, &host);
    let user_cflags = resolve_cflags(&target);

    let lib_path = out_dir.join("libmldsa65.a");
    let ref_lib_path = out_dir.join("libmldsa65_ref.a");

    if use_avx2 {
        println!("cargo:rustc-cfg=mldsa_avx2");
        compile_archive(
            &cc,
            &ar,
            &manifest_dir.join("../../vendor/mldsa/avx2"),
            AVX2_SOURCES,
            &out_dir.join("mldsa_obj_avx2"),
            &lib_path,
            &[
                "-DDILITHIUM_MODE=3",
                "-Drandombytes=zkd_mldsa_randombytes",
                "-mavx2",
                "-mpopcnt",
            ],
            &user_cflags,
        );
        if ref_lib_path.exists() {
            let _ = fs::remove_file(&ref_lib_path);
        }
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=mldsa65");
    } else if use_neon {
        println!("cargo:rustc-cfg=mldsa_neon");
        compile_archive(
            &cc,
            &ar,
            &manifest_dir.join("../../vendor/mldsa/aarch64"),
            NEON_SOURCES,
            &out_dir.join("mldsa_obj_neon"),
            &lib_path,
            &["-DMLD_CONFIG_FILE=\"zkd_mldsa65_config.h\""],
            &user_cflags,
        );
        // Also archive the namespaced portable ref backend so aarch64 differential tests
        // can link both implementations side by side without affecting non-test binaries.
        compile_archive(
            &cc,
            &ar,
            &manifest_dir.join("../../vendor/mldsa/ref"),
            REF_SOURCES,
            &out_dir.join("mldsa_obj_ref"),
            &ref_lib_path,
            &["-DDILITHIUM_MODE=3", "-Drandombytes=zkd_mldsa_randombytes"],
            &user_cflags,
        );
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=mldsa65");
        println!("cargo:rustc-link-lib=static=mldsa65_ref");
    } else {
        compile_archive(
            &cc,
            &ar,
            &manifest_dir.join("../../vendor/mldsa/ref"),
            REF_SOURCES,
            &out_dir.join("mldsa_obj_ref"),
            &lib_path,
            &["-DDILITHIUM_MODE=3", "-Drandombytes=zkd_mldsa_randombytes"],
            &user_cflags,
        );
        if ref_lib_path.exists() {
            let _ = fs::remove_file(&ref_lib_path);
        }
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=mldsa65");
    }
}
