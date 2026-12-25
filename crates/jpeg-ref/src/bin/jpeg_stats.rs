use std::env;
use std::fs;
use std::path::Path;
use std::process;

use jpeg_ref::entropy::{self, TokenKind};
use jpeg_ref::parse;

struct FileStats {
    name: String,
    width: u16,
    height: u16,
    sampling: String,
    mcu_count: usize,
    block_count: usize,
    ecs_bytes: usize,
    destuffed_bits: usize,
    stuffed_bytes: usize,
    dc_tokens: usize,
    ac_tokens: usize,
    tok_len_min: usize,
    tok_len_mean: f64,
    tok_len_max: usize,
    mcu_bits_min: usize,
    mcu_bits_mean: f64,
    mcu_bits_p99: usize,
    mcu_bits_max: usize,
    nonzero_coeffs: usize,
    eob_count: usize,
    zrl_count: usize,
    all_annex_k: bool,
}

fn analyze_file(path: &Path) -> Result<FileStats, String> {
    let data = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let parsed = parse::parse_jpeg(&data)
        .map_err(|e| format!("parse error in {}: {e}", path.display()))?;
    let decoded = entropy::decode_ecs(&data, &parsed)
        .map_err(|e| format!("entropy decode error in {}: {e}", path.display()))?;

    let mcu_count = parsed.sof.mcu_count;
    let block_count = decoded.blocks.len();
    let ecs_bytes = parsed.ecs_range.len();
    let destuffed_bits = decoded.destuffed.bytes.len() * 8;
    let stuffed_bytes = decoded.destuffed.stuffed_bytes;

    let mut dc_tokens = 0usize;
    let mut ac_tokens = 0usize;
    let mut eob_count = 0usize;
    let mut zrl_count = 0usize;
    let mut tok_len_min = usize::MAX;
    let mut tok_len_max = 0usize;
    let mut tok_len_sum: u64 = 0;

    let mut bits_per_mcu = vec![0usize; mcu_count];

    for tok in &decoded.tokens {
        let len = tok.total_bits();
        tok_len_min = tok_len_min.min(len);
        tok_len_max = tok_len_max.max(len);
        tok_len_sum += len as u64;
        bits_per_mcu[tok.mcu_index] += len;

        match tok.kind {
            TokenKind::Dc => dc_tokens += 1,
            TokenKind::Ac => {
                ac_tokens += 1;
                if tok.symbol == 0x00 {
                    eob_count += 1;
                } else if tok.symbol == 0xF0 {
                    zrl_count += 1;
                }
            }
        }
    }

    let total_tokens = dc_tokens + ac_tokens;
    let tok_len_mean = if total_tokens > 0 {
        (tok_len_sum as f64) / (total_tokens as f64)
    } else {
        tok_len_min = 0;
        0.0
    };

    let mut sorted_mcu_bits = bits_per_mcu;
    sorted_mcu_bits.sort_unstable();
    let mcu_bits_min = sorted_mcu_bits.first().copied().unwrap_or(0);
    let mcu_bits_max = sorted_mcu_bits.last().copied().unwrap_or(0);
    let mcu_bits_sum: u64 = sorted_mcu_bits.iter().map(|&b| b as u64).sum();
    let mcu_bits_mean = if mcu_count > 0 {
        (mcu_bits_sum as f64) / (mcu_count as f64)
    } else {
        0.0
    };
    let p99_idx = if mcu_count > 0 {
        ((mcu_count as f64 * 0.99).ceil() as usize)
            .saturating_sub(1)
            .min(mcu_count - 1)
    } else {
        0
    };
    let mcu_bits_p99 = sorted_mcu_bits.get(p99_idx).copied().unwrap_or(0);

    let mut nonzero_coeffs = 0usize;
    for block in &decoded.blocks {
        for &c in block {
            if c != 0 {
                nonzero_coeffs += 1;
            }
        }
    }

    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("<unknown>")
        .to_string();

    Ok(FileStats {
        name,
        width: parsed.sof.width,
        height: parsed.sof.height,
        sampling: parsed.sof.sampling.to_string(),
        mcu_count,
        block_count,
        ecs_bytes,
        destuffed_bits,
        stuffed_bytes,
        dc_tokens,
        ac_tokens,
        tok_len_min,
        tok_len_mean,
        tok_len_max,
        mcu_bits_min,
        mcu_bits_mean,
        mcu_bits_p99,
        mcu_bits_max,
        nonzero_coeffs,
        eob_count,
        zrl_count,
        all_annex_k: parsed.all_dht_annex_k_default(),
    })
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: jpeg-stats <file.jpg>...");
        process::exit(2);
    }

    println!(
        "| File | Dimensions | Sampling | MCUs | Blocks | ECS Bytes | Destuffed Bits | Stuffed Bytes | DC Tokens | AC Tokens | Token Len (min/mean/max) | Bits/MCU (min/mean/p99/max) | Nonzero Coeffs | EOB | ZRL | Annex K DHT |"
    );
    println!(
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |"
    );

    let mut had_error = false;
    for arg in &args {
        match analyze_file(Path::new(arg)) {
            Ok(s) => {
                println!(
                    "| {} | {}x{} | {} | {} | {} | {} | {} | {} | {} | {} | {}/{:.2}/{} | {}/{:.2}/{}/{} | {} | {} | {} | {} |",
                    s.name,
                    s.width,
                    s.height,
                    s.sampling,
                    s.mcu_count,
                    s.block_count,
                    s.ecs_bytes,
                    s.destuffed_bits,
                    s.stuffed_bytes,
                    s.dc_tokens,
                    s.ac_tokens,
                    s.tok_len_min,
                    s.tok_len_mean,
                    s.tok_len_max,
                    s.mcu_bits_min,
                    s.mcu_bits_mean,
                    s.mcu_bits_p99,
                    s.mcu_bits_max,
                    s.nonzero_coeffs,
                    s.eob_count,
                    s.zrl_count,
                    if s.all_annex_k { "yes" } else { "no" },
                );
            }
            Err(e) => {
                eprintln!("ERROR: {e}");
                had_error = true;
            }
        }
    }

    if had_error {
        process::exit(1);
    }
}
