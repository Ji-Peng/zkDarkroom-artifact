//! Measures the zero-knowledge GKR-LogUp prover and the wire-level verifier.
//!
//! Commitments and the discharge of the returned linear claims are not included: the caller
//! absorbs its commitments before the lookup, and a fixed placeholder stands in for them here.
//!
//! Arguments: leaf counts for the in-memory reference prover over a 256-entry table, or
//! `packed=M` for the streaming prover over `M` packed keys `x | (w << 24)` with `x` uniform
//! over a table of `2^table` entries (`table=17` by default) and `w = T[x]`, on `threads=16`
//! threads, `reps=1` proofs after one warm-up. The packed mode prints `RESULT` lines.
use std::time::Instant;
use zkd_engine::fext::Fq4;
use zkd_engine::gkr_logup::{
    prove_zk_lookup, prove_zk_lookup_packed, verify_zk_lookup, verify_zk_lookup_with_eta, LookupWitness,
    PackedLookupWitness, ZkLookupMasks, PACKED_ETA, PACKED_VALUE_SHIFT,
};
use zkd_engine::sumcheck_ext::Transcript;
use zkd_engine::zk::Shake256Rng;

/// Value of a `key=value` argument, else `d`.
fn arg(key: &str, d: usize) -> usize {
    std::env::args()
        .skip(1)
        .find_map(|a| a.strip_prefix(&format!("{key}=")).map(|v| v.parse().expect("numeric argument")))
        .unwrap_or(d)
}

fn packed(len: usize) {
    let tv = arg("table", 17);
    let threads = arg("threads", 16);
    let reps = arg("reps", 1);
    let n = 1usize << tv;
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let tab: Vec<u32> = (0..n).map(|_| (next() % 256) as u32).collect();
    let table: Vec<Fq4> = tab.iter().map(|&v| Fq4::from_u64(u64::from(v))).collect();
    let mut mult = vec![0u64; n];
    let keys: Vec<u32> = (0..len)
        .map(|_| {
            let t = (next() % n as u64) as usize;
            mult[t] += 1;
            t as u32 | (tab[t] << PACKED_VALUE_SHIFT)
        })
        .collect();
    let mut rng = Shake256Rng::from_seed(b"gkr-logup-bench-packed", &[1u8; 64]);
    let masks = ZkLookupMasks::sample(&mut rng, len, n).expect("valid sizes");
    let transcript = || {
        let mut tr = Transcript::new(b"gkr-logup-bench");
        tr.absorb_bytes(b"commitments", &[0; 32]);
        tr
    };
    let witness = PackedLookupWitness { keys: &keys, key_overrides: &[], multiplicities: &mult };
    for rep in 0..=reps {
        let start = Instant::now();
        let (proof, _) =
            prove_zk_lookup_packed(&table, &witness, &masks, &mut transcript(), threads).expect("valid input");
        let proving = start.elapsed().as_secs_f64();
        let start = Instant::now();
        verify_zk_lookup_with_eta(&table, len, &proof, &mut transcript(), Some(PACKED_ETA)).expect("well-formed proof");
        let verifying = start.elapsed().as_secs_f64();
        if rep > 0 {
            println!(
                "RESULT mode=packed leaves={len} table_vars={tv} threads={threads} run={rep} prove_s={proving:.4} verify_s={verifying:.4}"
            );
        }
    }
}

fn main() {
    if let Some(len) = std::env::args().skip(1).find_map(|a| a.strip_prefix("packed=").map(|v| v.parse::<usize>().expect("leaf count"))) {
        packed(len);
        return;
    }
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| {
            s.parse::<usize>()
                .expect("each argument must be a positive leaf count")
        })
        .collect();
    assert!(
        !sizes.is_empty(),
        "provide one or more positive leaf counts"
    );
    let table: Vec<_> = (0..256)
        .map(|i| Fq4::from_u64((i * 17 % 256) as u64))
        .collect();
    let mut rng = Shake256Rng::from_os_entropy(b"gkr-logup-bench");
    for len in sizes {
        assert!(
            (1..=1 << 27).contains(&len),
            "leaf count must be in 1..=2^27"
        );
        let mut multiplicities = vec![Fq4::ZERO; table.len()];
        let mut keys = Vec::with_capacity(len);
        let mut values = Vec::with_capacity(len);
        for i in 0..len {
            let index = i % table.len();
            keys.push(Fq4::from_u64(index as u64));
            values.push(table[index]);
            multiplicities[index] = multiplicities[index] + Fq4::ONE;
        }
        let witness = LookupWitness {
            keys: &keys,
            values: &values,
            multiplicities: &multiplicities,
        };
        let masks = ZkLookupMasks::sample(&mut rng, len, table.len()).expect("valid sizes");
        let transcript = || {
            let mut tr = Transcript::new(b"gkr-logup-bench");
            tr.absorb_bytes(b"commitments", &[0; 32]);
            tr
        };
        let start = Instant::now();
        let (proof, _) =
            prove_zk_lookup(&table, &witness, &masks, &mut transcript()).expect("valid input");
        let proving = start.elapsed();
        let start = Instant::now();
        let claims =
            verify_zk_lookup(&table, len, &proof, &mut transcript()).expect("well-formed proof");
        println!(
            "zk_lookup leaves={len} prove_seconds={:.6} verify_seconds={:.6} proof_bytes={} claims={}",
            proving.as_secs_f64(),
            start.elapsed().as_secs_f64(),
            proof.serialized_bytes(),
            claims.claims.len()
        );
    }
}
