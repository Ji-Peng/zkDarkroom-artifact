//! Native camera-side hashing for two circom-based baselines, using circomlib's optimized
//! Poseidon (the same round structure and constants as `poseidon.circom` and circomlibjs
//! `poseidon_opt.js`: 8 full rounds, sparse partial rounds, x^5 S-box).
//!
//! * `tiles`: TilesProof-MT camera commitment. Each tile's RGB bytes are packed big-endian
//!   into 28-byte field elements (padding byte 7, then zeros), absorbed by a Poseidon(16)
//!   sponge (`state = Poseidon([state, c_0..c_14])`), and the tile digests are combined in a
//!   Poseidon(2) Merkle tree. BN254 scalar field. Mirrors `image_hash.circom`.
//! * `vimz`: VIMz camera commitment. Each row packs 10 RGB pixels (24 bits each, first pixel
//!   in the low bits) per field element; the row hash chains Poseidon(2) over the row's
//!   elements (`RowHasher`), and the image hash chains the row hashes
//!   (`h_i = Poseidon(h_{i-1}, row_hash_i)`). Field: circom's `vesta` prime, which is the
//!   Pallas scalar field. Mirrors `hash_step.circom`.
//! * `selftest`: prints Poseidon(2)([1,2]) and Poseidon(16)([1..16]) over BN254 for comparison
//!   with circomlibjs.
//!
//! Tiles and rows are independent, so they are hashed on `threads` OS threads; the Merkle tree
//! and the row chain are sequential. Input generation is outside the timed region.

use ark_ff::{BigInteger256, PrimeField, Zero};
use std::time::Instant;

type Bn = ark_bn254::Fr;
type Vesta = ark_pallas::Fr;

const RF: usize = 8;

struct Poseidon<F: PrimeField, const T: usize> {
    rp: usize,
    c: Vec<F>,
    s: Vec<F>,
    m: [[F; T]; T],
    p: [[F; T]; T],
}

fn parse_vec<F: PrimeField>(v: &serde_json::Value) -> Vec<F> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| F::from_str(x.as_str().expect("decimal string")).unwrap_or_else(|_| panic!("bad constant")))
        .collect()
}

fn parse_mat<F: PrimeField, const T: usize>(v: &serde_json::Value) -> [[F; T]; T] {
    let rows = v.as_array().expect("matrix");
    assert_eq!(rows.len(), T);
    let mut m = [[F::zero(); T]; T];
    for (i, r) in rows.iter().enumerate() {
        let r = parse_vec::<F>(r);
        assert_eq!(r.len(), T);
        m[i].copy_from_slice(&r);
    }
    m
}

impl<F: PrimeField, const T: usize> Poseidon<F, T> {
    fn load(consts: &serde_json::Value) -> Self {
        // circomlib N_ROUNDS_P indexed by t - 2.
        const N_ROUNDS_P: [usize; 16] = [56, 57, 56, 60, 60, 63, 64, 63, 60, 66, 60, 65, 70, 60, 64, 68];
        let k = &consts[format!("t{T}")];
        let p = Self {
            rp: N_ROUNDS_P[T - 2],
            c: parse_vec(&k["C"]),
            s: parse_vec(&k["S"]),
            m: parse_mat(&k["M"]),
            p: parse_mat(&k["P"]),
        };
        assert_eq!(p.c.len(), RF * T + p.rp, "C length");
        assert_eq!(p.s.len(), (2 * T - 1) * p.rp, "S length");
        p
    }

    #[inline(always)]
    fn pow5(a: F) -> F {
        let a2 = a.square();
        a2.square() * a
    }

    #[inline(always)]
    fn mix(st: &[F; T], m: &[[F; T]; T]) -> [F; T] {
        let mut out = [F::zero(); T];
        for (i, o) in out.iter_mut().enumerate() {
            let mut acc = F::zero();
            for j in 0..T {
                acc += m[j][i] * st[j];
            }
            *o = acc;
        }
        out
    }

    /// Poseidon permutation with initial state `[0, inputs...]`; returns output 0.
    fn hash(&self, inputs: &[F]) -> F {
        debug_assert_eq!(inputs.len(), T - 1);
        let (c, s) = (&self.c, &self.s);
        let mut st = [F::zero(); T];
        st[1..].copy_from_slice(inputs);
        for i in 0..T {
            st[i] += c[i];
        }
        for r in 0..RF / 2 - 1 {
            for i in 0..T {
                st[i] = Self::pow5(st[i]) + c[(r + 1) * T + i];
            }
            st = Self::mix(&st, &self.m);
        }
        for i in 0..T {
            st[i] = Self::pow5(st[i]) + c[(RF / 2) * T + i];
        }
        st = Self::mix(&st, &self.p);
        for r in 0..self.rp {
            st[0] = Self::pow5(st[0]) + c[(RF / 2 + 1) * T + r];
            let row = &s[(2 * T - 1) * r..(2 * T - 1) * (r + 1)];
            let mut s0 = F::zero();
            for j in 0..T {
                s0 += row[j] * st[j];
            }
            let x0 = st[0];
            for k in 1..T {
                st[k] += x0 * row[T + k - 1];
            }
            st[0] = s0;
        }
        for r in 0..RF / 2 - 1 {
            for i in 0..T {
                st[i] = Self::pow5(st[i]) + c[(RF / 2 + 1) * T + self.rp + r * T + i];
            }
            st = Self::mix(&st, &self.m);
        }
        for i in 0..T {
            st[i] = Self::pow5(st[i]);
        }
        let mut out = F::zero();
        for j in 0..T {
            out += self.m[j][0] * st[j];
        }
        out
    }
}

/// Deterministic xorshift byte stream for synthetic frames (untimed).
fn fill_bytes(buf: &mut [u8], seed: u64) {
    let mut x = seed | 1;
    for chunk in buf.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let b = x.to_le_bytes();
        chunk.copy_from_slice(&b[..chunk.len()]);
    }
}

/// Field element from a big-endian byte string of at most 31 bytes.
fn from_be<F: PrimeField<BigInt = BigInteger256>>(be: &[u8]) -> F {
    let mut limbs = [0u64; 4];
    for (k, &b) in be.iter().rev().enumerate() {
        limbs[k / 8] |= (b as u64) << (8 * (k % 8));
    }
    F::from_bigint(BigInteger256::new(limbs)).expect("below modulus")
}

fn threads_arg(a: Option<&String>) -> usize {
    a.map(|s| s.parse().unwrap()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
}

fn tile_hash(p16: &Poseidon<Bn, 17>, tile: &[u8]) -> Bn {
    let pad = if tile.len() % 28 != 0 { 28 - tile.len() % 28 } else { 0 };
    let n_chunks = (tile.len() + pad) / 28;
    let full = tile.len() / 28;
    let mut chunks: Vec<Bn> = Vec::with_capacity(n_chunks);
    for c in 0..full {
        chunks.push(from_be(&tile[28 * c..28 * c + 28]));
    }
    if pad != 0 {
        let mut last = [0u8; 28];
        let rem = &tile[28 * full..];
        last[..rem.len()].copy_from_slice(rem);
        last[rem.len()] = 7;
        chunks.push(from_be(&last));
    }
    let mut state = Bn::zero();
    let mut frame = [Bn::zero(); 16];
    let mut i = 0;
    while i < n_chunks {
        frame[0] = state;
        for j in 0..15 {
            frame[1 + j] = if i + j < n_chunks { chunks[i + j] } else { Bn::zero() };
        }
        state = p16.hash(&frame);
        i += 15;
    }
    state
}

fn run_tiles(consts: &serde_json::Value, args: &[String]) {
    let n_tiles: usize = args[0].parse().unwrap();
    let th: usize = args[1].parse().unwrap();
    let tw: usize = args[2].parse().unwrap();
    let threads = threads_arg(args.get(3));
    let p16 = Poseidon::<Bn, 17>::load(consts);
    let p2 = Poseidon::<Bn, 3>::load(consts);
    let tile_bytes = th * tw * 3;
    let mut frame = vec![0u8; n_tiles * tile_bytes];
    fill_bytes(&mut frame, 0x5eed_0001);

    let t0 = Instant::now();
    let mut hashes = vec![Bn::zero(); n_tiles];
    let per = n_tiles.div_ceil(threads);
    std::thread::scope(|sc| {
        for (k, out) in hashes.chunks_mut(per).enumerate() {
            let (p16, frame) = (&p16, &frame);
            sc.spawn(move || {
                for (i, o) in out.iter_mut().enumerate() {
                    let t = k * per + i;
                    *o = tile_hash(p16, &frame[t * tile_bytes..(t + 1) * tile_bytes]);
                }
            });
        }
    });
    let mut level = hashes;
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|pair| p2.hash(&[pair[0], if pair.len() == 2 { pair[1] } else { Bn::zero() }]))
            .collect();
    }
    let sec = t0.elapsed().as_secs_f64();
    println!("MERKLE_ROOT={}", level[0]);
    println!("BENCH_THREADS={threads}");
    println!("BENCH_CAMERA_SEC={sec:.6}");
    println!("BENCH_COMMIT_BYTES=32");
}

fn run_vimz(consts: &serde_json::Value, args: &[String]) {
    let w: usize = args[0].parse().unwrap();
    let h: usize = args[1].parse().unwrap();
    let threads = threads_arg(args.get(2));
    assert!(w % 10 == 0, "width must be a multiple of 10 (10 pixels per field element)");
    let p2 = Poseidon::<Vesta, 3>::load(consts);
    let row_bytes = w * 3;
    let mut frame = vec![0u8; h * row_bytes];
    fill_bytes(&mut frame, 0x5eed_0002);

    let pack = |row: &[u8], e: usize| -> Vesta {
        // Element e holds pixels 10e..10e+9; pixel 10e+k occupies bits 24k..24k+23 as (r<<16|g<<8|b).
        let mut be = [0u8; 30];
        for k in 0..10 {
            let px = &row[3 * (10 * e + k)..3 * (10 * e + k) + 3];
            let off = 30 - 3 * (k + 1);
            be[off..off + 3].copy_from_slice(px);
        }
        from_be(&be)
    };

    let t0 = Instant::now();
    let mut row_hashes = vec![Vesta::zero(); h];
    let per = h.div_ceil(threads);
    std::thread::scope(|sc| {
        for (k, out) in row_hashes.chunks_mut(per).enumerate() {
            let (p2, frame, pack) = (&p2, &frame, &pack);
            sc.spawn(move || {
                for (i, o) in out.iter_mut().enumerate() {
                    let r = k * per + i;
                    let row = &frame[r * row_bytes..(r + 1) * row_bytes];
                    let mut acc = pack(row, 0);
                    for e in 1..w / 10 {
                        acc = p2.hash(&[acc, pack(row, e)]);
                    }
                    *o = acc;
                }
            });
        }
    });
    let mut img = Vesta::zero();
    for rh in &row_hashes {
        img = p2.hash(&[img, *rh]);
    }
    let sec = t0.elapsed().as_secs_f64();
    println!("IMAGE_HASH={img}");
    println!("BENCH_THREADS={threads}");
    println!("BENCH_CAMERA_SEC={sec:.6}");
    println!("BENCH_COMMIT_BYTES=32");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: native_poseidon <selftest|tiles|vimz> <constants.json> [args...]");
        eprintln!("  tiles <n_tiles> <tile_h> <tile_w> [threads]");
        eprintln!("  vimz <width> <height> [threads]");
        std::process::exit(2);
    }
    let consts: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&args[2]).expect("read constants")).expect("parse constants");
    match args[1].as_str() {
        "selftest" => {
            let p2 = Poseidon::<Bn, 3>::load(&consts);
            let p16 = Poseidon::<Bn, 17>::load(&consts);
            let inp: Vec<Bn> = (1..=16u64).map(Bn::from).collect();
            println!("P2={}", p2.hash(&inp[..2]));
            println!("P16={}", p16.hash(&inp));
            let v2 = Poseidon::<Vesta, 3>::load(&consts);
            println!("P2_VESTA={}", v2.hash(&[Vesta::from(1u64), Vesta::from(2u64)]));
        }
        "tiles" => run_tiles(&consts, &args[3..]),
        "vimz" => run_vimz(&consts, &args[3..]),
        m => panic!("unknown mode {m}"),
    }
}
