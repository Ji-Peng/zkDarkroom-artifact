#[path = "../src/bin/common/zkdb.rs"]
mod zkdb;

use std::process::Command;
use zkd_dng_core::{CfaPhase, DevDescriptor, ToneParams};
use zkd_bayer::{BayerFrame, Cfa};

#[test]
fn zkdb_frame_proves_and_verifies() {
    let dir = std::env::temp_dir().join(format!("zkdb-chain-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("frame.zkdb");
    let mut frame = BayerFrame::synthetic(32, 32, 42).unwrap();
    frame.cfa = Cfa::Bggr;
    frame.black = [30, 31, 32, 33];
    frame.white = 16383;
    frame.as_shot_neutral = [0.5, 1.0, 0.8];
    frame.color_matrix = [1.0, 0.125, 0.0, 0.0, 1.0, -0.125, 0.0, 0.0, 1.0];
    frame.write(std::fs::File::create(&path).unwrap()).unwrap();
    let input = zkdb::Input::read(path.to_str().unwrap()).unwrap();
    let mut desc = DevDescriptor {
        cfa: CfaPhase::Rggb, bits: 14, black: [0; 4], white: 16383,
        wb_gains: [0; 4], wb_shift: 8, color_matrix: [[0; 3]; 3], matrix_shift: 10,
        kernel_shift: zkd_dng_core::DEFAULT_KERNEL_SHIFT, crop: None, redactions: vec![],
        tone: ToneParams::identity(), output_bits: 8,
    };
    input.apply(&mut desc).unwrap();
    assert_eq!(desc.cfa, CfaPhase::Bggr);
    assert_eq!(desc.black, frame.black);
    assert_eq!(desc.white, frame.white);
    assert_eq!(desc.wb_gains, [320, 256, 256, 512]);
    assert_eq!(desc.color_matrix, [[1024, 128, 0], [0, 1024, -128], [0, 0, 1024]]);
    assert_eq!(input.meta.as_shot_neutral, frame.as_shot_neutral);
    assert_eq!(input.meta.color_matrix, frame.color_matrix);
    let output = Command::new(env!("CARGO_BIN_EXE_chain_bench"))
        .args([format!("zkdb={}", path.display()), "w=64".into(), "h=48".into(), "threads=1".into(), "reps=1".into(), "rss_sample_ms=0".into()])
        .output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "stdout: {stdout}\nstderr: {}", String::from_utf8_lossy(&output.stderr));
    assert!(stdout.contains("input zkdb=frame.zkdb shake256="));
    assert!(!stdout.contains(&dir.display().to_string()));
    assert!(stdout.contains("geometry bayer=32x32"));
    assert!(stdout.contains("verify_median_s="));
    std::fs::remove_dir_all(dir).unwrap();
}
