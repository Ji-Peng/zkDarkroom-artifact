//! Setup, witness generation, proving, verification, and serialization for the Plonky3
//! zero-knowledge Hop 1 baseline (`dng`: RAW development only; `hop1`: RAW development + uplink DCT).

use p3_batch_stark::config::PcsProverError;
use p3_batch_stark::{
    BatchProof, BatchVerificationError, PcsError, ProverData, ProvingError, StarkGenericConfig,
    StarkInstance, prove_batch, verify_batch,
};
use p3_matrix::dense::RowMajorMatrix;
use p3_util::log2_strict_usize;
use zkd_jpeg_core::DEFAULT_SCALE_SHIFT;

use crate::airs::{
    BayerInputAir, DctChromaAir, DctLumaAir, DevelopAir, Hop1Air, OutputHashAir, RangeTableAir,
    ToneTableAir,
};
use crate::config::{MAX_AIR_HEIGHT, Val, ZkStarkConfig};
use crate::statement::{DEFAULT_UPLINK_QUALITY, DctPublicSpec, DngPublicSpec, hash_rgb_output};

/// Concrete `p3-batch-stark` proof type under the BabyBear hiding FRI configuration.
pub type Hop1BatchProof = BatchProof<ZkStarkConfig>;

/// Statement proved by the Plonky3 baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatementMode {
    /// RAW Bayer development only (12 fused 5x5 kernels + tone table).
    Dng,
    /// Full Hop 1: RAW Bayer development + uplink 4:2:0 8x8 DCT and quantization.
    Hop1,
}

impl StatementMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dng => "dng",
            Self::Hop1 => "hop1",
        }
    }
}

/// Configuration options for the Hop 1 multi-AIR circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hop1Options {
    pub mode: StatementMode,
    /// Include `OutputHashAir` to expose a public Poseidon2-16 digest of the output
    /// (default `false`: output stays hidden inside the hiding FRI main-trace commitment).
    pub output_hash: bool,
    /// JPEG uplink quality for `StatementMode::Hop1` (default `75`).
    pub quality: u8,
    /// Binary scale shift `k` for `McuOperator` (`K = 2^k`, default `16`).
    pub scale_shift: u32,
    /// Maximum trace height per `DevelopAir` strip (default [`MAX_AIR_HEIGHT`] = `2^24`).
    pub max_develop_height: usize,
}

impl Default for Hop1Options {
    fn default() -> Self {
        Self {
            mode: StatementMode::Hop1,
            output_hash: false,
            quality: DEFAULT_UPLINK_QUALITY,
            scale_shift: DEFAULT_SCALE_SHIFT,
            max_develop_height: MAX_AIR_HEIGHT,
        }
    }
}

/// Image-independent preprocessed setup for a given `(frame_width, frame_height, DevDescriptor, Hop1Options)`.
pub struct Hop1Setup {
    pub options: Hop1Options,
    pub dct_spec: Option<DctPublicSpec>,
    pub num_develop_strips: usize,
    pub airs: Vec<Hop1Air>,
    pub prover_data: ProverData<ZkStarkConfig>,
}

impl Hop1Setup {
    /// Construct the Hop 1 AIRs for `options` and commit to all preprocessed columns.
    pub fn new(
        config: &ZkStarkConfig,
        dng_spec: &DngPublicSpec,
        options: Hop1Options,
    ) -> Result<Self, ProvingError<PcsProverError<ZkStarkConfig>>> {
        let dct_spec = match options.mode {
            StatementMode::Dng => None,
            StatementMode::Hop1 => Some(
                DctPublicSpec::compile(
                    dng_spec.crop.width,
                    dng_spec.crop.height,
                    options.quality,
                    options.scale_shift,
                )
                .expect("cropped dimensions must be positive multiples of 16 for Hop 1 DCT"),
            ),
        };
        let (airs, num_develop_strips) = build_airs_with_strips(dng_spec, dct_spec.as_ref(), options);
        for (idx, air) in airs.iter().enumerate() {
            let h = air.trace_height();
            assert!(
                h <= MAX_AIR_HEIGHT,
                "AIR instance {idx} height {h} exceeds BabyBear hiding-FRI cap {MAX_AIR_HEIGHT}"
            );
        }
        let is_zk = config.is_zk();
        let log_ext_degrees: Vec<usize> = airs
            .iter()
            .map(|a| log2_strict_usize(a.trace_height()) + is_zk)
            .collect();
        let prover_data =
            ProverData::<ZkStarkConfig>::from_airs_and_degrees(config, &airs, &log_ext_degrees)?;
        Ok(Self {
            options,
            dct_spec,
            num_develop_strips,
            airs,
            prover_data,
        })
    }

    /// Trace index of `DctLumaAir` when `options.mode == StatementMode::Hop1`.
    pub const fn luma_air_index(&self) -> Option<usize> {
        match self.options.mode {
            StatementMode::Dng => None,
            StatementMode::Hop1 => Some(3 + self.num_develop_strips),
        }
    }

    /// Trace index of `DctChromaAir` when `options.mode == StatementMode::Hop1`.
    pub const fn chroma_air_index(&self) -> Option<usize> {
        match self.options.mode {
            StatementMode::Dng => None,
            StatementMode::Hop1 => Some(4 + self.num_develop_strips),
        }
    }
}

/// Construct the cooperating AIRs for `dng_spec` and `options`.
///
/// Order of AIRs (with `S = num_develop_strips >= 1`):
/// - `0`: `BayerInputAir`
/// - `1..1+S`: `DevelopAir` scanline strips
/// - `1+S`: `ToneTableAir`
/// - `2+S`: `RangeTableAir`
/// - (if `Hop1`) `3+S`: `DctLumaAir`, `4+S`: `DctChromaAir`
/// - (if `output_hash`) last: `OutputHashAir`
pub fn build_airs(
    dng_spec: &DngPublicSpec,
    dct_spec: Option<&DctPublicSpec>,
    options: Hop1Options,
) -> Vec<Hop1Air> {
    build_airs_with_strips(dng_spec, dct_spec, options).0
}

fn build_airs_with_strips(
    dng_spec: &DngPublicSpec,
    dct_spec: Option<&DctPublicSpec>,
    options: Hop1Options,
) -> (Vec<Hop1Air>, usize) {
    let rgb_send_mult = match options.mode {
        StatementMode::Dng => 0,
        StatementMode::Hop1 => 2,
    };
    let dev_emit_hash = options.mode == StatementMode::Dng && options.output_hash;
    let dev_strips = DevelopAir::split_for_max_height(
        dng_spec,
        rgb_send_mult,
        dev_emit_hash,
        options.max_develop_height.min(MAX_AIR_HEIGHT),
    );
    let num_strips = dev_strips.len();

    let mut airs = Vec::with_capacity(6 + num_strips);
    airs.push(Hop1Air::Bayer(BayerInputAir::new(
        dng_spec.frame_width,
        dng_spec.frame_height,
    )));
    for strip in dev_strips {
        airs.push(Hop1Air::Develop(Box::new(strip)));
    }
    airs.push(Hop1Air::Tone(ToneTableAir::new(
        dng_spec.table.entries.clone(),
    )));
    airs.push(Hop1Air::Range(RangeTableAir::new(
        dng_spec.desc.bits,
        dng_spec.kernels.shift,
    )));

    if let Some(dct) = dct_spec {
        airs.push(Hop1Air::DctLuma(Box::new(DctLumaAir::from_spec(
            dct,
            options.output_hash,
        ))));
        airs.push(Hop1Air::DctChroma(Box::new(DctChromaAir::from_spec(
            dct,
            options.output_hash,
        ))));
    }

    if options.output_hash {
        let num_elems = match dct_spec {
            Some(dct) => dct.num_coeffs(),
            None => dng_spec.out_pixels(),
        };
        airs.push(Hop1Air::OutputHash(OutputHashAir::new(num_elems)));
    }

    (airs, num_strips)
}

/// All main execution traces plus the developed RGB buffer, optional quantized DCT blocks and
/// remainders, and optional Poseidon2-16 output digest.
pub struct Hop1Witness {
    pub traces: Vec<RowMajorMatrix<Val>>,
    pub rgb_out: Vec<u8>,
    /// Interleaved MCU-order quantized blocks (`[Y00, Y01, Y10, Y11, Cb, Cr]` per MCU) when `Hop1`.
    pub dct_blocks: Option<Vec<[i16; 64]>>,
    /// Matching exact Euclidean remainders when `Hop1`.
    pub dct_remainders: Option<Vec<[u64; 64]>>,
    /// Present only when `options.output_hash == true`.
    pub output_digest: Option<[Val; 8]>,
}

/// Build all main traces and witness outputs for `samples`.
pub fn build_witness(
    dng_spec: &DngPublicSpec,
    dct_spec: Option<&DctPublicSpec>,
    options: Hop1Options,
    samples: &[u16],
) -> Hop1Witness {
    let rgb_send_mult = match options.mode {
        StatementMode::Dng => 0,
        StatementMode::Hop1 => 2,
    };
    let dev_emit_hash = options.mode == StatementMode::Dng && options.output_hash;

    let bayer_air = BayerInputAir::new(dng_spec.frame_width, dng_spec.frame_height);
    let dev_strips = DevelopAir::split_for_max_height(
        dng_spec,
        rgb_send_mult,
        dev_emit_hash,
        options.max_develop_height.min(MAX_AIR_HEIGHT),
    );
    let tone_air = ToneTableAir::new(dng_spec.table.entries.clone());
    let range_air = RangeTableAir::new(dng_spec.desc.bits, dng_spec.kernels.shift);

    let mut rgb_out = vec![0u8; dng_spec.crop.width * dng_spec.crop.height * 3];
    let mut bayer_read_counts = vec![0u32; dng_spec.frame_width * dng_spec.frame_height];
    let mut tone_mults = vec![0u32; dng_spec.table.size()];
    let mut rem_mults = vec![0u32; 1 << 14];

    let mut dev_traces = Vec::with_capacity(dev_strips.len());
    for strip in &dev_strips {
        dev_traces.push(strip.generate_strip_trace_into(
            samples,
            &dng_spec.kernels,
            &dng_spec.table,
            &mut rgb_out,
            &mut bayer_read_counts,
            &mut tone_mults,
            &mut rem_mults,
        ));
    }

    let mut range14_mults = vec![0u32; 1 << 14];
    for &s in samples {
        range14_mults[usize::from(s)] += 1;
    }

    let (dct_traces, dct_blocks, dct_remainders) = if let Some(dct) = dct_spec {
        let luma_air = DctLumaAir::from_spec(dct, options.output_hash);
        let chroma_air = DctChromaAir::from_spec(dct, options.output_hash);
        let luma_wit = luma_air.generate_witness(
            &rgb_out,
            dct,
            &mut range14_mults,
            &mut rem_mults,
        );
        let chroma_wit = chroma_air.generate_witness(
            &rgb_out,
            dct,
            &mut range14_mults,
            &mut rem_mults,
        );

        let num_mcu = dct.num_mcu();
        let mut all_blocks = Vec::with_capacity(num_mcu * 6);
        let mut all_rems = Vec::with_capacity(num_mcu * 6);
        for mcu in 0..num_mcu {
            for sub in 0..4 {
                all_blocks.push(luma_wit.luma_blocks[mcu * 4 + sub]);
                all_rems.push(luma_wit.luma_remainders[mcu * 4 + sub]);
            }
            all_blocks.push(chroma_wit.cb_blocks[mcu]);
            all_rems.push(chroma_wit.cb_remainders[mcu]);
            all_blocks.push(chroma_wit.cr_blocks[mcu]);
            all_rems.push(chroma_wit.cr_remainders[mcu]);
        }

        (
            Some((luma_wit.trace, chroma_wit.trace)),
            Some(all_blocks),
            Some(all_rems),
        )
    } else {
        (None, None, None)
    };

    let bayer_trace = bayer_air.generate_trace(samples, &bayer_read_counts);
    let tone_trace = tone_air.generate_trace(&tone_mults);
    let range_trace = range_air.generate_trace(&range14_mults, &rem_mults);

    let mut traces = Vec::with_capacity(6 + dev_traces.len());
    traces.push(bayer_trace);
    traces.extend(dev_traces);
    traces.push(tone_trace);
    traces.push(range_trace);
    if let Some((luma_trace, chroma_trace)) = dct_traces {
        traces.push(luma_trace);
        traces.push(chroma_trace);
    }

    let output_digest = if options.output_hash {
        match (dct_spec, dct_blocks.as_ref()) {
            (Some(dct), Some(blocks)) => {
                let hash_air = OutputHashAir::new(dct.num_coeffs());
                let elems = dct.coeffs_to_shifted_vals(blocks);
                let (hash_trace, digest) = hash_air.generate_trace_elems(&elems);
                debug_assert_eq!(digest, dct.hash_dct_output(blocks));
                traces.push(hash_trace);
                Some(digest)
            }
            _ => {
                let hash_air = OutputHashAir::new(dng_spec.out_pixels());
                let (hash_trace, digest) = hash_air.generate_trace(&rgb_out);
                debug_assert_eq!(digest, hash_rgb_output(&rgb_out));
                traces.push(hash_trace);
                Some(digest)
            }
        }
    } else {
        None
    };

    Hop1Witness {
        traces,
        rgb_out,
        dct_blocks,
        dct_remainders,
        output_digest,
    }
}

/// Generate a zero-knowledge `p3-batch-stark` proof for the Hop 1 witness.
pub fn prove_hop1(
    config: &ZkStarkConfig,
    setup: &Hop1Setup,
    witness: &Hop1Witness,
) -> Result<Hop1BatchProof, ProvingError<PcsProverError<ZkStarkConfig>>> {
    let trace_refs: Vec<&RowMajorMatrix<Val>> = witness.traces.iter().collect();
    let mut public_values: Vec<Vec<Val>> = (0..setup.airs.len()).map(|_| Vec::new()).collect();
    if let Some(digest) = witness.output_digest {
        *public_values.last_mut().expect("non-empty AIR list") = digest.to_vec();
    }
    let instances = StarkInstance::new_multiple(&setup.airs, &trace_refs, &public_values);
    prove_batch(config, &instances, &setup.prover_data)
}

/// Verify a committed-output Hop 1 proof (`options.output_hash == false`), where the developed
/// output stays hidden inside the hiding FRI main-trace commitment.
pub fn verify_hop1_committed(
    config: &ZkStarkConfig,
    setup: &Hop1Setup,
    proof: &Hop1BatchProof,
) -> Result<(), BatchVerificationError<PcsError<ZkStarkConfig>>> {
    assert!(
        !setup.options.output_hash,
        "use verify_hop1_with_rgb / verify_hop1_with_dct when output_hash is enabled"
    );
    verify_hop1_with_digest(config, setup, None, proof)
}

/// Verify a Hop 1 proof against a public developed RGB image (`mode == Dng, output_hash == true`).
pub fn verify_hop1_with_rgb(
    config: &ZkStarkConfig,
    setup: &Hop1Setup,
    rgb_out: &[u8],
    proof: &Hop1BatchProof,
) -> Result<(), BatchVerificationError<PcsError<ZkStarkConfig>>> {
    assert!(setup.options.output_hash && setup.options.mode == StatementMode::Dng);
    let digest = hash_rgb_output(rgb_out);
    verify_hop1_with_digest(config, setup, Some(&digest), proof)
}

/// Verify a Hop 1 proof against public quantized DCT blocks (`mode == Hop1, output_hash == true`).
pub fn verify_hop1_with_dct(
    config: &ZkStarkConfig,
    setup: &Hop1Setup,
    dct_blocks: &[[i16; 64]],
    proof: &Hop1BatchProof,
) -> Result<(), BatchVerificationError<PcsError<ZkStarkConfig>>> {
    assert!(setup.options.output_hash && setup.options.mode == StatementMode::Hop1);
    let dct = setup.dct_spec.as_ref().expect("dct_spec present in Hop1");
    let digest = dct.hash_dct_output(dct_blocks);
    verify_hop1_with_digest(config, setup, Some(&digest), proof)
}

/// Verify a Hop 1 proof against an optional precomputed 8-element output digest.
pub fn verify_hop1_with_digest(
    config: &ZkStarkConfig,
    setup: &Hop1Setup,
    output_digest: Option<&[Val; 8]>,
    proof: &Hop1BatchProof,
) -> Result<(), BatchVerificationError<PcsError<ZkStarkConfig>>> {
    let mut public_values: Vec<Vec<Val>> = (0..setup.airs.len()).map(|_| Vec::new()).collect();
    if let Some(digest) = output_digest {
        *public_values.last_mut().expect("non-empty AIR list") = digest.to_vec();
    }
    verify_batch(
        config,
        &setup.airs,
        proof,
        &public_values,
        &setup.prover_data.common,
    )
}

/// Canonical compact serialization of a [`Hop1BatchProof`] using `postcard`.
pub fn serialize_proof(proof: &Hop1BatchProof) -> Result<Vec<u8>, postcard::Error> {
    postcard::to_allocvec(proof)
}

/// Deserialize a [`Hop1BatchProof`] produced by [`serialize_proof`].
pub fn deserialize_proof(bytes: &[u8]) -> Result<Hop1BatchProof, postcard::Error> {
    postcard::from_bytes(bytes)
}
