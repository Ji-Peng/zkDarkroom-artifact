//! Dependency-free SHAKE256 extendable-output function and parallel tree hash (FIPS 202, Keccak-f[1600]).
//!
//! Sponge parameters over the 1600-bit state (25 little-endian 64-bit lanes):
//! - **SHAKE256**: capacity c = 512 bits, rate r = 1088 bits (136 bytes = 17 lanes), domain suffix
//!   0x1F with pad10*1 final bit 0x80 at the end of the rate block.
//! - **SHAKE128** (`#[cfg(test)]` only, retained for FIPS 202 and NIST ACVP ML-DSA KATs):
//!   capacity c = 256 bits, rate r = 1344 bits (168 bytes = 21 lanes), domain suffix 0x1F with
//!   pad10*1 final bit 0x80 at the end of the rate block.

#[cfg(test)]
const SHAKE128_RATE: usize = 168;
const SHAKE256_RATE: usize = 136;

/// Keccak-f[1600] iota round constants for the 24 rounds.
const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Rotation offsets for the rho step, indexed by x + 5 * y.
#[cfg(test)]
const RHO: [u32; 25] = [
    0, 1, 62, 28, 27, // y = 0
    36, 44, 6, 55, 20, // y = 1
    3, 10, 43, 25, 39, // y = 2
    41, 45, 15, 21, 8, // y = 3
    18, 2, 61, 56, 14, // y = 4
];

/// Destination lane index for the pi permutation: (x, y) -> (y, (2*x + 3*y) mod 5).
#[cfg(test)]
const PI: [usize; 25] = [
    0, 10, 20, 5, 15, // y = 0
    16, 1, 11, 21, 6, // y = 1
    7, 17, 2, 12, 22, // y = 2
    23, 8, 18, 3, 13, // y = 3
    14, 24, 9, 19, 4, // y = 4
];

#[cfg(all(target_arch = "aarch64", mldsa_neon, not(target_os = "macos")))]
extern "C" {
    /// Scalar AArch64 Keccak-f[1600] of the vendored mldsa-native FIPS 202 backend (lazy
    /// rotations folded into shifted `eor`/`bic` operands; no data-dependent branches or
    /// memory indices). `rc` points to the 24 round constants.
    fn zkd_mldsa65_neon_keccak_f1600_x1_scalar_aarch64_asm(state: *mut u64, rc: *const u64);
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn x86_bmi2_available() -> bool {
    use std::sync::OnceLock;
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2")
    })
}

/// In-place 24-round Keccak-f[1600] permutation.
///
/// Dispatches to the AArch64 scalar assembly on AArch64 Linux builds that link it, to the
/// 2-round-unrolled BMI1/BMI2 scalar kernel on x86_64 hosts with BMI1+BMI2, and to the
/// 2-round-unrolled lane-complementing portable implementation otherwise.
#[inline]
fn keccak_f1600(a: &mut [u64; 25]) {
    #[cfg(all(target_arch = "aarch64", mldsa_neon, not(target_os = "macos")))]
    {
        // SAFETY: `a` is a valid 25-word state and `RC` holds the 24 round constants.
        unsafe { zkd_mldsa65_neon_keccak_f1600_x1_scalar_aarch64_asm(a.as_mut_ptr(), RC.as_ptr()) };
    }
    #[cfg(not(all(target_arch = "aarch64", mldsa_neon, not(target_os = "macos"))))]
    {
        #[cfg(target_arch = "x86_64")]
        if x86_bmi2_available() {
            // SAFETY: BMI1 and BMI2 support was verified above.
            unsafe { keccak_f1600_x86_bmi2(a) };
            return;
        }
        keccak_f1600_lane_comp(a);
    }
}

/// Single unrolled Keccak-f[1600] round `(from -> to)` with row-by-row Theta+Rho+Pi+Chi+Iota
/// and incremental next-round column parity accumulation.
///
/// With BMI1+BMI2 enabled, constant rotations emit non-destructive `rorx` and `(!x) & y` emits
/// non-destructive `andn`, keeping register pressure minimal across all 25 lanes.
#[cfg(target_arch = "x86_64")]
macro_rules! keccak_round_bmi2 {
    (
        $rc:expr,
        $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident,
        ($a0:ident, $a1:ident, $a2:ident, $a3:ident, $a4:ident,
         $a5:ident, $a6:ident, $a7:ident, $a8:ident, $a9:ident,
         $a10:ident, $a11:ident, $a12:ident, $a13:ident, $a14:ident,
         $a15:ident, $a16:ident, $a17:ident, $a18:ident, $a19:ident,
         $a20:ident, $a21:ident, $a22:ident, $a23:ident, $a24:ident)
        ->
        ($e0:ident, $e1:ident, $e2:ident, $e3:ident, $e4:ident,
         $e5:ident, $e6:ident, $e7:ident, $e8:ident, $e9:ident,
         $e10:ident, $e11:ident, $e12:ident, $e13:ident, $e14:ident,
         $e15:ident, $e16:ident, $e17:ident, $e18:ident, $e19:ident,
         $e20:ident, $e21:ident, $e22:ident, $e23:ident, $e24:ident)
    ) => {{
        let d0 = $c4 ^ $c1.rotate_left(1);
        let d1 = $c0 ^ $c2.rotate_left(1);
        let d2 = $c1 ^ $c3.rotate_left(1);
        let d3 = $c2 ^ $c4.rotate_left(1);
        let d4 = $c3 ^ $c0.rotate_left(1);

        // Row 0
        let b0 = $a0 ^ d0;
        let b1 = ($a6 ^ d1).rotate_left(44);
        let b2 = ($a12 ^ d2).rotate_left(43);
        let b3 = ($a18 ^ d3).rotate_left(21);
        let b4 = ($a24 ^ d4).rotate_left(14);
        $e0 = b0 ^ ((!b1) & b2) ^ $rc;
        $e1 = b1 ^ ((!b2) & b3);
        $e2 = b2 ^ ((!b3) & b4);
        $e3 = b3 ^ ((!b4) & b0);
        $e4 = b4 ^ ((!b0) & b1);
        $c0 = $e0;
        $c1 = $e1;
        $c2 = $e2;
        $c3 = $e3;
        $c4 = $e4;

        // Row 1
        let b0 = ($a3 ^ d3).rotate_left(28);
        let b1 = ($a9 ^ d4).rotate_left(20);
        let b2 = ($a10 ^ d0).rotate_left(3);
        let b3 = ($a16 ^ d1).rotate_left(45);
        let b4 = ($a22 ^ d2).rotate_left(61);
        $e5 = b0 ^ ((!b1) & b2);
        $e6 = b1 ^ ((!b2) & b3);
        $e7 = b2 ^ ((!b3) & b4);
        $e8 = b3 ^ ((!b4) & b0);
        $e9 = b4 ^ ((!b0) & b1);
        $c0 ^= $e5;
        $c1 ^= $e6;
        $c2 ^= $e7;
        $c3 ^= $e8;
        $c4 ^= $e9;

        // Row 2
        let b0 = ($a1 ^ d1).rotate_left(1);
        let b1 = ($a7 ^ d2).rotate_left(6);
        let b2 = ($a13 ^ d3).rotate_left(25);
        let b3 = ($a19 ^ d4).rotate_left(8);
        let b4 = ($a20 ^ d0).rotate_left(18);
        $e10 = b0 ^ ((!b1) & b2);
        $e11 = b1 ^ ((!b2) & b3);
        $e12 = b2 ^ ((!b3) & b4);
        $e13 = b3 ^ ((!b4) & b0);
        $e14 = b4 ^ ((!b0) & b1);
        $c0 ^= $e10;
        $c1 ^= $e11;
        $c2 ^= $e12;
        $c3 ^= $e13;
        $c4 ^= $e14;

        // Row 3
        let b0 = ($a4 ^ d4).rotate_left(27);
        let b1 = ($a5 ^ d0).rotate_left(36);
        let b2 = ($a11 ^ d1).rotate_left(10);
        let b3 = ($a17 ^ d2).rotate_left(15);
        let b4 = ($a23 ^ d3).rotate_left(56);
        $e15 = b0 ^ ((!b1) & b2);
        $e16 = b1 ^ ((!b2) & b3);
        $e17 = b2 ^ ((!b3) & b4);
        $e18 = b3 ^ ((!b4) & b0);
        $e19 = b4 ^ ((!b0) & b1);
        $c0 ^= $e15;
        $c1 ^= $e16;
        $c2 ^= $e17;
        $c3 ^= $e18;
        $c4 ^= $e19;

        // Row 4
        let b0 = ($a2 ^ d2).rotate_left(62);
        let b1 = ($a8 ^ d3).rotate_left(55);
        let b2 = ($a14 ^ d4).rotate_left(39);
        let b3 = ($a15 ^ d0).rotate_left(41);
        let b4 = ($a21 ^ d1).rotate_left(2);
        $e20 = b0 ^ ((!b1) & b2);
        $e21 = b1 ^ ((!b2) & b3);
        $e22 = b2 ^ ((!b3) & b4);
        $e23 = b3 ^ ((!b4) & b0);
        $e24 = b4 ^ ((!b0) & b1);
        $c0 ^= $e20;
        $c1 ^= $e21;
        $c2 ^= $e22;
        $c3 ^= $e23;
        $c4 ^= $e24;
    }};
}

/// Scalar x86_64 BMI1+BMI2 Keccak-f[1600] (2-round unrolled ping-pong using `andn` and `rorx`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2")]
unsafe fn keccak_f1600_x86_bmi2(st: &mut [u64; 25]) {
    let mut a0 = st[0];
    let mut a1 = st[1];
    let mut a2 = st[2];
    let mut a3 = st[3];
    let mut a4 = st[4];
    let mut a5 = st[5];
    let mut a6 = st[6];
    let mut a7 = st[7];
    let mut a8 = st[8];
    let mut a9 = st[9];
    let mut a10 = st[10];
    let mut a11 = st[11];
    let mut a12 = st[12];
    let mut a13 = st[13];
    let mut a14 = st[14];
    let mut a15 = st[15];
    let mut a16 = st[16];
    let mut a17 = st[17];
    let mut a18 = st[18];
    let mut a19 = st[19];
    let mut a20 = st[20];
    let mut a21 = st[21];
    let mut a22 = st[22];
    let mut a23 = st[23];
    let mut a24 = st[24];

    let mut c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
    let mut c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
    let mut c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
    let mut c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
    let mut c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;

    let (
        mut e0, mut e1, mut e2, mut e3, mut e4, mut e5, mut e6, mut e7, mut e8, mut e9, mut e10,
        mut e11, mut e12, mut e13, mut e14, mut e15, mut e16, mut e17, mut e18, mut e19, mut e20,
        mut e21, mut e22, mut e23, mut e24,
    );

    let mut round = 0usize;
    while round < 24 {
        keccak_round_bmi2!(
            RC[round],
            c0, c1, c2, c3, c4,
            (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24)
            ->
            (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, e16, e17, e18, e19, e20, e21, e22, e23, e24)
        );
        keccak_round_bmi2!(
            RC[round + 1],
            c0, c1, c2, c3, c4,
            (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, e16, e17, e18, e19, e20, e21, e22, e23, e24)
            ->
            (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24)
        );
        round += 2;
    }

    st[0] = a0;
    st[1] = a1;
    st[2] = a2;
    st[3] = a3;
    st[4] = a4;
    st[5] = a5;
    st[6] = a6;
    st[7] = a7;
    st[8] = a8;
    st[9] = a9;
    st[10] = a10;
    st[11] = a11;
    st[12] = a12;
    st[13] = a13;
    st[14] = a14;
    st[15] = a15;
    st[16] = a16;
    st[17] = a17;
    st[18] = a18;
    st[19] = a19;
    st[20] = a20;
    st[21] = a21;
    st[22] = a22;
    st[23] = a23;
    st[24] = a24;
}

/// Single unrolled lane-complementing Keccak-f[1600] round (`M = {1, 2, 8, 12, 17, 20}` stored
/// inverted across rounds, reducing 25 bitwise NOTs per round to 5).
#[cfg(any(
    test,
    not(all(target_arch = "aarch64", mldsa_neon, not(target_os = "macos")))
))]
macro_rules! keccak_round_lane_comp {
    (
        $rc:expr,
        $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident,
        ($a0:ident, $a1:ident, $a2:ident, $a3:ident, $a4:ident,
         $a5:ident, $a6:ident, $a7:ident, $a8:ident, $a9:ident,
         $a10:ident, $a11:ident, $a12:ident, $a13:ident, $a14:ident,
         $a15:ident, $a16:ident, $a17:ident, $a18:ident, $a19:ident,
         $a20:ident, $a21:ident, $a22:ident, $a23:ident, $a24:ident)
        ->
        ($e0:ident, $e1:ident, $e2:ident, $e3:ident, $e4:ident,
         $e5:ident, $e6:ident, $e7:ident, $e8:ident, $e9:ident,
         $e10:ident, $e11:ident, $e12:ident, $e13:ident, $e14:ident,
         $e15:ident, $e16:ident, $e17:ident, $e18:ident, $e19:ident,
         $e20:ident, $e21:ident, $e22:ident, $e23:ident, $e24:ident)
    ) => {{
        let d0 = $c4 ^ $c1.rotate_left(1);
        let d1 = $c0 ^ $c2.rotate_left(1);
        let d2 = $c1 ^ $c3.rotate_left(1);
        let d3 = $c2 ^ $c4.rotate_left(1);
        let d4 = $c3 ^ $c0.rotate_left(1);

        // Row 0: complemented lanes in B are (0, 2, 3); output complements are (1, 2).
        let b0 = $a0 ^ d0;
        let b1 = ($a6 ^ d1).rotate_left(44);
        let b2 = ($a12 ^ d2).rotate_left(43);
        let b3 = ($a18 ^ d3).rotate_left(21);
        let b4 = ($a24 ^ d4).rotate_left(14);
        $e0 = b0 ^ (b1 | b2) ^ $rc;
        $e1 = b1 ^ ((!b2) | b3);
        $e2 = b2 ^ (b3 & b4);
        $e3 = b3 ^ (b4 | b0);
        $e4 = b4 ^ (b0 & b1);
        $c0 = $e0;
        $c1 = $e1;
        $c2 = $e2;
        $c3 = $e3;
        $c4 = $e4;

        // Row 1: complemented lanes in B are (0, 2); output complement is (3).
        let b0 = ($a3 ^ d3).rotate_left(28);
        let b1 = ($a9 ^ d4).rotate_left(20);
        let b2 = ($a10 ^ d0).rotate_left(3);
        let b3 = ($a16 ^ d1).rotate_left(45);
        let b4 = ($a22 ^ d2).rotate_left(61);
        $e5 = b0 ^ (b1 | b2);
        $e6 = b1 ^ (b2 & b3);
        $e7 = b2 ^ (b3 | (!b4));
        $e8 = b3 ^ (b4 | b0);
        $e9 = b4 ^ (b0 & b1);
        $c0 ^= $e5;
        $c1 ^= $e6;
        $c2 ^= $e7;
        $c3 ^= $e8;
        $c4 ^= $e9;

        // Row 2: complemented lanes in B are (0, 2); output complement is (2).
        let b0 = ($a1 ^ d1).rotate_left(1);
        let b1 = ($a7 ^ d2).rotate_left(6);
        let b2 = ($a13 ^ d3).rotate_left(25);
        let b3 = ($a19 ^ d4).rotate_left(8);
        let b4 = ($a20 ^ d0).rotate_left(18);
        let nb3 = !b3;
        $e10 = b0 ^ (b1 | b2);
        $e11 = b1 ^ (b2 & b3);
        $e12 = b2 ^ (nb3 & b4);
        $e13 = nb3 ^ (b4 | b0);
        $e14 = b4 ^ (b0 & b1);
        $c0 ^= $e10;
        $c1 ^= $e11;
        $c2 ^= $e12;
        $c3 ^= $e13;
        $c4 ^= $e14;

        // Row 3: complemented lanes in B are (1, 3, 4); output complement is (2).
        let b0 = ($a4 ^ d4).rotate_left(27);
        let b1 = ($a5 ^ d0).rotate_left(36);
        let b2 = ($a11 ^ d1).rotate_left(10);
        let b3 = ($a17 ^ d2).rotate_left(15);
        let b4 = ($a23 ^ d3).rotate_left(56);
        let nb3 = !b3;
        $e15 = b0 ^ (b1 & b2);
        $e16 = b1 ^ (b2 | b3);
        $e17 = b2 ^ (nb3 | b4);
        $e18 = nb3 ^ (b4 & b0);
        $e19 = b4 ^ (b0 | b1);
        $c0 ^= $e15;
        $c1 ^= $e16;
        $c2 ^= $e17;
        $c3 ^= $e18;
        $c4 ^= $e19;

        // Row 4: complemented lanes in B are (0, 3); output complement is (0).
        let b0 = ($a2 ^ d2).rotate_left(62);
        let b1 = ($a8 ^ d3).rotate_left(55);
        let b2 = ($a14 ^ d4).rotate_left(39);
        let b3 = ($a15 ^ d0).rotate_left(41);
        let b4 = ($a21 ^ d1).rotate_left(2);
        let nb1 = !b1;
        $e20 = b0 ^ (nb1 & b2);
        $e21 = nb1 ^ (b2 | b3);
        $e22 = b2 ^ (b3 & b4);
        $e23 = b3 ^ (b4 | b0);
        $e24 = b4 ^ (b0 & b1);
        $c0 ^= $e20;
        $c1 ^= $e21;
        $c2 ^= $e22;
        $c3 ^= $e23;
        $c4 ^= $e24;
    }};
}

/// Portable 2-round-unrolled lane-complementing Keccak-f[1600].
#[cfg(any(
    test,
    not(all(target_arch = "aarch64", mldsa_neon, not(target_os = "macos")))
))]
fn keccak_f1600_lane_comp(st: &mut [u64; 25]) {
    let mut a0 = st[0];
    let mut a1 = !st[1];
    let mut a2 = !st[2];
    let mut a3 = st[3];
    let mut a4 = st[4];
    let mut a5 = st[5];
    let mut a6 = st[6];
    let mut a7 = st[7];
    let mut a8 = !st[8];
    let mut a9 = st[9];
    let mut a10 = st[10];
    let mut a11 = st[11];
    let mut a12 = !st[12];
    let mut a13 = st[13];
    let mut a14 = st[14];
    let mut a15 = st[15];
    let mut a16 = st[16];
    let mut a17 = !st[17];
    let mut a18 = st[18];
    let mut a19 = st[19];
    let mut a20 = !st[20];
    let mut a21 = st[21];
    let mut a22 = st[22];
    let mut a23 = st[23];
    let mut a24 = st[24];

    let mut c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
    let mut c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
    let mut c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
    let mut c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
    let mut c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;

    let (
        mut e0, mut e1, mut e2, mut e3, mut e4, mut e5, mut e6, mut e7, mut e8, mut e9, mut e10,
        mut e11, mut e12, mut e13, mut e14, mut e15, mut e16, mut e17, mut e18, mut e19, mut e20,
        mut e21, mut e22, mut e23, mut e24,
    );

    let mut round = 0usize;
    while round < 24 {
        keccak_round_lane_comp!(
            RC[round],
            c0, c1, c2, c3, c4,
            (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24)
            ->
            (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, e16, e17, e18, e19, e20, e21, e22, e23, e24)
        );
        keccak_round_lane_comp!(
            RC[round + 1],
            c0, c1, c2, c3, c4,
            (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, e16, e17, e18, e19, e20, e21, e22, e23, e24)
            ->
            (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24)
        );
        round += 2;
    }

    st[0] = a0;
    st[1] = !a1;
    st[2] = !a2;
    st[3] = a3;
    st[4] = a4;
    st[5] = a5;
    st[6] = a6;
    st[7] = a7;
    st[8] = !a8;
    st[9] = a9;
    st[10] = a10;
    st[11] = a11;
    st[12] = !a12;
    st[13] = a13;
    st[14] = a14;
    st[15] = a15;
    st[16] = a16;
    st[17] = !a17;
    st[18] = a18;
    st[19] = a19;
    st[20] = !a20;
    st[21] = a21;
    st[22] = a22;
    st[23] = a23;
    st[24] = a24;
}

/// Reference Keccak-f[1600] for differential tests.
#[cfg(test)]
fn keccak_f1600_portable(a: &mut [u64; 25]) {
    let mut b = [0u64; 25];
    for &rc in &RC {
        // Theta
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            a[x] ^= d;
            a[x + 5] ^= d;
            a[x + 10] ^= d;
            a[x + 15] ^= d;
            a[x + 20] ^= d;
        }

        // Rho and Pi
        for i in 0..25 {
            b[PI[i]] = a[i].rotate_left(RHO[i]);
        }

        // Chi
        for y in 0..5 {
            let row = 5 * y;
            let b0 = b[row];
            let b1 = b[row + 1];
            let b2 = b[row + 2];
            let b3 = b[row + 3];
            let b4 = b[row + 4];
            a[row] = b0 ^ (!b1 & b2);
            a[row + 1] = b1 ^ (!b2 & b3);
            a[row + 2] = b2 ^ (!b3 & b4);
            a[row + 3] = b3 ^ (!b4 & b0);
            a[row + 4] = b4 ^ (!b0 & b1);
        }

        // Iota
        a[0] ^= rc;
    }
}

/// Two-way Keccak-f[1600] on AArch64 with the FEAT_SHA3 instructions (EOR3, RAX1, XAR, BCAX).
///
/// The two states are interleaved lane by lane: lane `i` of state `s` lives at `st[2 * i + s]`,
/// so each 128-bit vector register holds the same lane of both states.
#[cfg(target_arch = "aarch64")]
mod keccak_sha3 {
    use super::RC;
    use core::arch::aarch64::*;

    /// Whether the CPU implements FEAT_SHA3 (cached runtime detection).
    #[inline]
    pub(super) fn available() -> bool {
        use std::sync::OnceLock;
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| std::arch::is_aarch64_feature_detected!("sha3"))
    }

    /// Apply Keccak-f[1600] to two interleaved states.
    ///
    /// # Safety
    /// The CPU must implement FEAT_SHA3 (see [`available`]).
    #[target_feature(enable = "neon,sha3")]
    pub(super) unsafe fn f1600_x2(st: &mut [u64; 50]) {
        let p = st.as_mut_ptr();
        let mut a: [uint64x2_t; 25] = [vdupq_n_u64(0); 25];
        for (i, v) in a.iter_mut().enumerate() {
            *v = vld1q_u64(p.add(2 * i));
        }
        for &rc in RC.iter() {
            // Theta: column parities and the D values.
            let c0 = veor3q_u64(veor3q_u64(a[0], a[5], a[10]), a[15], a[20]);
            let c1 = veor3q_u64(veor3q_u64(a[1], a[6], a[11]), a[16], a[21]);
            let c2 = veor3q_u64(veor3q_u64(a[2], a[7], a[12]), a[17], a[22]);
            let c3 = veor3q_u64(veor3q_u64(a[3], a[8], a[13]), a[18], a[23]);
            let c4 = veor3q_u64(veor3q_u64(a[4], a[9], a[14]), a[19], a[24]);
            let d0 = vrax1q_u64(c4, c1);
            let d1 = vrax1q_u64(c0, c2);
            let d2 = vrax1q_u64(c1, c3);
            let d3 = vrax1q_u64(c2, c4);
            let d4 = vrax1q_u64(c3, c0);
            // Theta application fused with rho (XAR rotates right, so the immediate is
            // 64 - rho) and pi (b[PI[i]] = rotl(a[i] ^ d[i % 5], RHO[i])).
            let b0 = veorq_u64(a[0], d0);
            let b10 = vxarq_u64::<63>(a[1], d1);
            let b20 = vxarq_u64::<2>(a[2], d2);
            let b5 = vxarq_u64::<36>(a[3], d3);
            let b15 = vxarq_u64::<37>(a[4], d4);
            let b16 = vxarq_u64::<28>(a[5], d0);
            let b1 = vxarq_u64::<20>(a[6], d1);
            let b11 = vxarq_u64::<58>(a[7], d2);
            let b21 = vxarq_u64::<9>(a[8], d3);
            let b6 = vxarq_u64::<44>(a[9], d4);
            let b7 = vxarq_u64::<61>(a[10], d0);
            let b17 = vxarq_u64::<54>(a[11], d1);
            let b2 = vxarq_u64::<21>(a[12], d2);
            let b12 = vxarq_u64::<39>(a[13], d3);
            let b22 = vxarq_u64::<25>(a[14], d4);
            let b23 = vxarq_u64::<23>(a[15], d0);
            let b8 = vxarq_u64::<19>(a[16], d1);
            let b18 = vxarq_u64::<49>(a[17], d2);
            let b3 = vxarq_u64::<43>(a[18], d3);
            let b13 = vxarq_u64::<56>(a[19], d4);
            let b14 = vxarq_u64::<46>(a[20], d0);
            let b24 = vxarq_u64::<62>(a[21], d1);
            let b9 = vxarq_u64::<3>(a[22], d2);
            let b19 = vxarq_u64::<8>(a[23], d3);
            let b4 = vxarq_u64::<50>(a[24], d4);
            // Chi: a[x] = b[x] ^ (!b[x + 1] & b[x + 2]) = BCAX(b[x], b[x + 2], b[x + 1]).
            a[0] = vbcaxq_u64(b0, b2, b1);
            a[1] = vbcaxq_u64(b1, b3, b2);
            a[2] = vbcaxq_u64(b2, b4, b3);
            a[3] = vbcaxq_u64(b3, b0, b4);
            a[4] = vbcaxq_u64(b4, b1, b0);
            a[5] = vbcaxq_u64(b5, b7, b6);
            a[6] = vbcaxq_u64(b6, b8, b7);
            a[7] = vbcaxq_u64(b7, b9, b8);
            a[8] = vbcaxq_u64(b8, b5, b9);
            a[9] = vbcaxq_u64(b9, b6, b5);
            a[10] = vbcaxq_u64(b10, b12, b11);
            a[11] = vbcaxq_u64(b11, b13, b12);
            a[12] = vbcaxq_u64(b12, b14, b13);
            a[13] = vbcaxq_u64(b13, b10, b14);
            a[14] = vbcaxq_u64(b14, b11, b10);
            a[15] = vbcaxq_u64(b15, b17, b16);
            a[16] = vbcaxq_u64(b16, b18, b17);
            a[17] = vbcaxq_u64(b17, b19, b18);
            a[18] = vbcaxq_u64(b18, b15, b19);
            a[19] = vbcaxq_u64(b19, b16, b15);
            a[20] = vbcaxq_u64(b20, b22, b21);
            a[21] = vbcaxq_u64(b21, b23, b22);
            a[22] = vbcaxq_u64(b22, b24, b23);
            a[23] = vbcaxq_u64(b23, b20, b24);
            a[24] = vbcaxq_u64(b24, b21, b20);
            // Iota.
            a[0] = veorq_u64(a[0], vdupq_n_u64(rc));
        }
        for (i, v) in a.iter().enumerate() {
            vst1q_u64(p.add(2 * i), *v);
        }
    }
}

/// Two SHAKE256 sponges advanced in lockstep over equal-length inputs, using the two-way
/// FEAT_SHA3 permutation. Produces exactly the bytes of two independent [`Shake256`] instances.
#[cfg(target_arch = "aarch64")]
struct Shake256X2 {
    st: [u64; 50],
    pos: usize,
}

#[cfg(target_arch = "aarch64")]
impl Shake256X2 {
    const RATE: usize = SHAKE256_RATE;

    fn new() -> Self {
        Self { st: [0u64; 50], pos: 0 }
    }

    #[inline]
    fn permute(&mut self) {
        // SAFETY: instances are only created after `keccak_sha3::available()` returned true.
        unsafe { keccak_sha3::f1600_x2(&mut self.st) }
    }

    #[inline]
    fn xor_byte(&mut self, s: usize, pos: usize, byte: u8) {
        self.st[2 * (pos / 8) + s] ^= (byte as u64) << ((pos % 8) * 8);
    }

    /// Absorb `d0` into the first sponge and `d1` into the second (equal lengths).
    fn absorb(&mut self, d0: &[u8], d1: &[u8]) {
        assert_eq!(d0.len(), d1.len(), "Shake256X2 inputs must have equal length");
        let mut off = 0usize;
        let n = d0.len();
        while off < n && !self.pos.is_multiple_of(8) {
            self.xor_byte(0, self.pos, d0[off]);
            self.xor_byte(1, self.pos, d1[off]);
            self.pos += 1;
            off += 1;
            if self.pos == Self::RATE {
                self.permute();
                self.pos = 0;
            }
        }
        while n - off >= 8 {
            let lane = self.pos / 8;
            let w0 = u64::from_le_bytes(d0[off..off + 8].try_into().unwrap());
            let w1 = u64::from_le_bytes(d1[off..off + 8].try_into().unwrap());
            self.st[2 * lane] ^= w0;
            self.st[2 * lane + 1] ^= w1;
            self.pos += 8;
            off += 8;
            if self.pos == Self::RATE {
                self.permute();
                self.pos = 0;
            }
        }
        while off < n {
            self.xor_byte(0, self.pos, d0[off]);
            self.xor_byte(1, self.pos, d1[off]);
            self.pos += 1;
            off += 1;
            if self.pos == Self::RATE {
                self.permute();
                self.pos = 0;
            }
        }
    }

    /// Pad, permute, and return the first `N <= RATE` output bytes of both sponges.
    fn finalize<const N: usize>(mut self) -> ([u8; N], [u8; N]) {
        const { assert!(N <= SHAKE256_RATE) };
        let pos = self.pos;
        for s in 0..2 {
            self.xor_byte(s, pos, 0x1f);
            self.xor_byte(s, Self::RATE - 1, 0x80);
        }
        self.permute();
        let mut o0 = [0u8; N];
        let mut o1 = [0u8; N];
        for i in 0..N {
            o0[i] = (self.st[2 * (i / 8)] >> ((i % 8) * 8)) as u8;
            o1[i] = (self.st[2 * (i / 8) + 1] >> ((i % 8) * 8)) as u8;
        }
        (o0, o1)
    }
}

/// Four-way Keccak-f[1600] on x86_64 with AVX2.
///
/// Four states are interleaved lane by lane: lane `i` of state `s` lives at `st[4 * i + s]`, so
/// each 256-bit vector register holds the same 64-bit lane across all four states.
#[cfg(target_arch = "x86_64")]
mod keccak_avx2 {
    use super::RC;
    use core::arch::x86_64::*;

    #[inline]
    pub(super) fn available() -> bool {
        crate::simd::avx2_allowed()
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn rotl<const L: i32, const R: i32>(v: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_slli_epi64::<L>(v), _mm256_srli_epi64::<R>(v))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn xor_rotl<const L: i32, const R: i32>(a: __m256i, d: __m256i) -> __m256i {
        rotl::<L, R>(_mm256_xor_si256(a, d))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn chi(b0: __m256i, b1: __m256i, b2: __m256i) -> __m256i {
        _mm256_xor_si256(b0, _mm256_andnot_si256(b1, b2))
    }

    /// Apply Keccak-f[1600] to four interleaved states.
    ///
    /// # Safety
    /// The CPU must support AVX2 (see [`available`]).
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn f1600_x4(st: &mut [u64; 100]) {
        let p = st.as_mut_ptr() as *mut __m256i;
        let mut a: [__m256i; 25] = core::array::from_fn(|i| _mm256_loadu_si256(p.add(i)));
        for &rc in RC.iter() {
            let c0 = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a[0], a[5]), _mm256_xor_si256(a[10], a[15])),
                a[20],
            );
            let c1 = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a[1], a[6]), _mm256_xor_si256(a[11], a[16])),
                a[21],
            );
            let c2 = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a[2], a[7]), _mm256_xor_si256(a[12], a[17])),
                a[22],
            );
            let c3 = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a[3], a[8]), _mm256_xor_si256(a[13], a[18])),
                a[23],
            );
            let c4 = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a[4], a[9]), _mm256_xor_si256(a[14], a[19])),
                a[24],
            );
            let d0 = _mm256_xor_si256(c4, rotl::<1, 63>(c1));
            let d1 = _mm256_xor_si256(c0, rotl::<1, 63>(c2));
            let d2 = _mm256_xor_si256(c1, rotl::<1, 63>(c3));
            let d3 = _mm256_xor_si256(c2, rotl::<1, 63>(c4));
            let d4 = _mm256_xor_si256(c3, rotl::<1, 63>(c0));

            let b0 = _mm256_xor_si256(a[0], d0);
            let b10 = xor_rotl::<1, 63>(a[1], d1);
            let b20 = xor_rotl::<62, 2>(a[2], d2);
            let b5 = xor_rotl::<28, 36>(a[3], d3);
            let b15 = xor_rotl::<27, 37>(a[4], d4);
            let b16 = xor_rotl::<36, 28>(a[5], d0);
            let b1 = xor_rotl::<44, 20>(a[6], d1);
            let b11 = xor_rotl::<6, 58>(a[7], d2);
            let b21 = xor_rotl::<55, 9>(a[8], d3);
            let b6 = xor_rotl::<20, 44>(a[9], d4);
            let b7 = xor_rotl::<3, 61>(a[10], d0);
            let b17 = xor_rotl::<10, 54>(a[11], d1);
            let b2 = xor_rotl::<43, 21>(a[12], d2);
            let b12 = xor_rotl::<25, 39>(a[13], d3);
            let b22 = xor_rotl::<39, 25>(a[14], d4);
            let b23 = xor_rotl::<41, 23>(a[15], d0);
            let b8 = xor_rotl::<45, 19>(a[16], d1);
            let b18 = xor_rotl::<15, 49>(a[17], d2);
            let b3 = xor_rotl::<21, 43>(a[18], d3);
            let b13 = xor_rotl::<8, 56>(a[19], d4);
            let b14 = xor_rotl::<18, 46>(a[20], d0);
            let b24 = xor_rotl::<2, 62>(a[21], d1);
            let b9 = xor_rotl::<61, 3>(a[22], d2);
            let b19 = xor_rotl::<56, 8>(a[23], d3);
            let b4 = xor_rotl::<14, 50>(a[24], d4);

            a[0] = _mm256_xor_si256(chi(b0, b1, b2), _mm256_set1_epi64x(rc as i64));
            a[1] = chi(b1, b2, b3);
            a[2] = chi(b2, b3, b4);
            a[3] = chi(b3, b4, b0);
            a[4] = chi(b4, b0, b1);
            a[5] = chi(b5, b6, b7);
            a[6] = chi(b6, b7, b8);
            a[7] = chi(b7, b8, b9);
            a[8] = chi(b8, b9, b5);
            a[9] = chi(b9, b5, b6);
            a[10] = chi(b10, b11, b12);
            a[11] = chi(b11, b12, b13);
            a[12] = chi(b12, b13, b14);
            a[13] = chi(b13, b14, b10);
            a[14] = chi(b14, b10, b11);
            a[15] = chi(b15, b16, b17);
            a[16] = chi(b16, b17, b18);
            a[17] = chi(b17, b18, b19);
            a[18] = chi(b18, b19, b15);
            a[19] = chi(b19, b15, b16);
            a[20] = chi(b20, b21, b22);
            a[21] = chi(b21, b22, b23);
            a[22] = chi(b22, b23, b24);
            a[23] = chi(b23, b24, b20);
            a[24] = chi(b24, b20, b21);
        }
        for (i, &v) in a.iter().enumerate() {
            _mm256_storeu_si256(p.add(i), v);
        }
    }
}

/// Eight-way Keccak-f[1600] on x86_64 with AVX-512F (`vpternlogq` + `vprolq`).
///
/// Eight states are interleaved lane by lane: lane `i` of state `s` lives at `st[8 * i + s]`, so
/// all 25 lanes fit in 512-bit vector registers without spills.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
mod keccak_avx512 {
    use super::RC;
    use core::arch::x86_64::*;

    #[inline]
    pub(super) fn available() -> bool {
        crate::simd::avx512_allowed()
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        _mm512_ternarylogic_epi64::<0x96>(a, b, c)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn xor_rotl<const R: i32>(a: __m512i, d: __m512i) -> __m512i {
        _mm512_rol_epi64::<R>(_mm512_xor_si512(a, d))
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn chi(b0: __m512i, b1: __m512i, b2: __m512i) -> __m512i {
        // b0 ^ (~b1 & b2): truth table 0xF0 ^ (0x33 & 0xAA) = 0xD2.
        _mm512_ternarylogic_epi64::<0xD2>(b0, b1, b2)
    }

    /// Apply Keccak-f[1600] to eight interleaved states.
    ///
    /// # Safety
    /// The CPU must support AVX-512F (see [`available`]).
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn f1600_x8(st: &mut [u64; 200]) {
        let p = st.as_mut_ptr() as *mut __m512i;
        let mut a: [__m512i; 25] = core::array::from_fn(|i| _mm512_loadu_si512(p.add(i) as *const _));
        for &rc in RC.iter() {
            let c0 = xor3(xor3(a[0], a[5], a[10]), a[15], a[20]);
            let c1 = xor3(xor3(a[1], a[6], a[11]), a[16], a[21]);
            let c2 = xor3(xor3(a[2], a[7], a[12]), a[17], a[22]);
            let c3 = xor3(xor3(a[3], a[8], a[13]), a[18], a[23]);
            let c4 = xor3(xor3(a[4], a[9], a[14]), a[19], a[24]);
            let d0 = _mm512_xor_si512(c4, _mm512_rol_epi64::<1>(c1));
            let d1 = _mm512_xor_si512(c0, _mm512_rol_epi64::<1>(c2));
            let d2 = _mm512_xor_si512(c1, _mm512_rol_epi64::<1>(c3));
            let d3 = _mm512_xor_si512(c2, _mm512_rol_epi64::<1>(c4));
            let d4 = _mm512_xor_si512(c3, _mm512_rol_epi64::<1>(c0));

            let b0 = _mm512_xor_si512(a[0], d0);
            let b10 = xor_rotl::<1>(a[1], d1);
            let b20 = xor_rotl::<62>(a[2], d2);
            let b5 = xor_rotl::<28>(a[3], d3);
            let b15 = xor_rotl::<27>(a[4], d4);
            let b16 = xor_rotl::<36>(a[5], d0);
            let b1 = xor_rotl::<44>(a[6], d1);
            let b11 = xor_rotl::<6>(a[7], d2);
            let b21 = xor_rotl::<55>(a[8], d3);
            let b6 = xor_rotl::<20>(a[9], d4);
            let b7 = xor_rotl::<3>(a[10], d0);
            let b17 = xor_rotl::<10>(a[11], d1);
            let b2 = xor_rotl::<43>(a[12], d2);
            let b12 = xor_rotl::<25>(a[13], d3);
            let b22 = xor_rotl::<39>(a[14], d4);
            let b23 = xor_rotl::<41>(a[15], d0);
            let b8 = xor_rotl::<45>(a[16], d1);
            let b18 = xor_rotl::<15>(a[17], d2);
            let b3 = xor_rotl::<21>(a[18], d3);
            let b13 = xor_rotl::<8>(a[19], d4);
            let b14 = xor_rotl::<18>(a[20], d0);
            let b24 = xor_rotl::<2>(a[21], d1);
            let b9 = xor_rotl::<61>(a[22], d2);
            let b19 = xor_rotl::<56>(a[23], d3);
            let b4 = xor_rotl::<14>(a[24], d4);

            a[0] = _mm512_xor_si512(chi(b0, b1, b2), _mm512_set1_epi64(rc as i64));
            a[1] = chi(b1, b2, b3);
            a[2] = chi(b2, b3, b4);
            a[3] = chi(b3, b4, b0);
            a[4] = chi(b4, b0, b1);
            a[5] = chi(b5, b6, b7);
            a[6] = chi(b6, b7, b8);
            a[7] = chi(b7, b8, b9);
            a[8] = chi(b8, b9, b5);
            a[9] = chi(b9, b5, b6);
            a[10] = chi(b10, b11, b12);
            a[11] = chi(b11, b12, b13);
            a[12] = chi(b12, b13, b14);
            a[13] = chi(b13, b14, b10);
            a[14] = chi(b14, b10, b11);
            a[15] = chi(b15, b16, b17);
            a[16] = chi(b16, b17, b18);
            a[17] = chi(b17, b18, b19);
            a[18] = chi(b18, b19, b15);
            a[19] = chi(b19, b15, b16);
            a[20] = chi(b20, b21, b22);
            a[21] = chi(b21, b22, b23);
            a[22] = chi(b22, b23, b24);
            a[23] = chi(b23, b24, b20);
            a[24] = chi(b24, b20, b21);
        }
        for (i, &v) in a.iter().enumerate() {
            _mm512_storeu_si512(p.add(i) as *mut _, v);
        }
    }
}

/// Four SHAKE256 sponges advanced in lockstep over equal-length inputs using 4-way AVX2.
#[cfg(target_arch = "x86_64")]
struct Shake256X4 {
    st: [u64; 100],
    pos: usize,
}

#[cfg(target_arch = "x86_64")]
impl Shake256X4 {
    const RATE: usize = SHAKE256_RATE;
    const RATE_LANES: usize = Self::RATE / 8;

    fn new() -> Self {
        Self { st: [0u64; 100], pos: 0 }
    }

    #[inline]
    fn permute(&mut self) {
        // SAFETY: instances are only created after `keccak_avx2::available()` returned true.
        unsafe { keccak_avx2::f1600_x4(&mut self.st) }
    }

    #[inline]
    fn xor_byte(&mut self, s: usize, pos: usize, byte: u8) {
        self.st[4 * (pos / 8) + s] ^= (byte as u64) << ((pos % 8) * 8);
    }

    fn absorb(&mut self, d: [&[u8]; 4]) {
        let n = d[0].len();
        debug_assert!(d.iter().all(|s| s.len() == n));
        let mut off = 0usize;
        while off < n && !self.pos.is_multiple_of(8) {
            for s in 0..4 {
                self.xor_byte(s, self.pos, d[s][off]);
            }
            self.pos += 1;
            off += 1;
            if self.pos == Self::RATE {
                self.permute();
                self.pos = 0;
            }
        }
        if self.pos > 0 && n - off >= 8 {
            while self.pos < Self::RATE && n - off >= 8 {
                let lane = self.pos / 8;
                for s in 0..4 {
                    self.st[4 * lane + s] ^= u64::from_le_bytes(d[s][off..off + 8].try_into().unwrap());
                }
                self.pos += 8;
                off += 8;
            }
            if self.pos == Self::RATE {
                self.permute();
                self.pos = 0;
            }
        }
        while n - off >= Self::RATE {
            for lane in 0..Self::RATE_LANES {
                let lo = off + lane * 8;
                for s in 0..4 {
                    self.st[4 * lane + s] ^= u64::from_le_bytes(d[s][lo..lo + 8].try_into().unwrap());
                }
            }
            self.permute();
            off += Self::RATE;
        }
        while n - off >= 8 {
            let lane = self.pos / 8;
            for s in 0..4 {
                self.st[4 * lane + s] ^= u64::from_le_bytes(d[s][off..off + 8].try_into().unwrap());
            }
            self.pos += 8;
            off += 8;
        }
        while off < n {
            for s in 0..4 {
                self.xor_byte(s, self.pos, d[s][off]);
            }
            self.pos += 1;
            off += 1;
        }
    }

    fn finalize<const N: usize>(mut self) -> [[u8; N]; 4] {
        const { assert!(N <= SHAKE256_RATE) };
        let pos = self.pos;
        for s in 0..4 {
            self.xor_byte(s, pos, 0x1f);
            self.xor_byte(s, Self::RATE - 1, 0x80);
        }
        self.permute();
        core::array::from_fn(|s| {
            let mut out = [0u8; N];
            for (i, b) in out.iter_mut().enumerate() {
                *b = (self.st[4 * (i / 8) + s] >> ((i % 8) * 8)) as u8;
            }
            out
        })
    }
}

/// Eight SHAKE256 sponges advanced in lockstep over equal-length inputs using 8-way AVX-512F.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
struct Shake256X8 {
    st: [u64; 200],
    pos: usize,
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
impl Shake256X8 {
    const RATE: usize = SHAKE256_RATE;
    const RATE_LANES: usize = Self::RATE / 8;

    fn new() -> Self {
        Self { st: [0u64; 200], pos: 0 }
    }

    #[inline]
    fn permute(&mut self) {
        // SAFETY: instances are only created after `keccak_avx512::available()` returned true.
        unsafe { keccak_avx512::f1600_x8(&mut self.st) }
    }

    #[inline]
    fn xor_byte(&mut self, s: usize, pos: usize, byte: u8) {
        self.st[8 * (pos / 8) + s] ^= (byte as u64) << ((pos % 8) * 8);
    }

    fn absorb(&mut self, d: [&[u8]; 8]) {
        let n = d[0].len();
        debug_assert!(d.iter().all(|s| s.len() == n));
        let mut off = 0usize;
        while off < n && !self.pos.is_multiple_of(8) {
            for s in 0..8 {
                self.xor_byte(s, self.pos, d[s][off]);
            }
            self.pos += 1;
            off += 1;
            if self.pos == Self::RATE {
                self.permute();
                self.pos = 0;
            }
        }
        if self.pos > 0 && n - off >= 8 {
            while self.pos < Self::RATE && n - off >= 8 {
                let lane = self.pos / 8;
                for s in 0..8 {
                    self.st[8 * lane + s] ^= u64::from_le_bytes(d[s][off..off + 8].try_into().unwrap());
                }
                self.pos += 8;
                off += 8;
            }
            if self.pos == Self::RATE {
                self.permute();
                self.pos = 0;
            }
        }
        while n - off >= Self::RATE {
            for lane in 0..Self::RATE_LANES {
                let lo = off + lane * 8;
                for s in 0..8 {
                    self.st[8 * lane + s] ^= u64::from_le_bytes(d[s][lo..lo + 8].try_into().unwrap());
                }
            }
            self.permute();
            off += Self::RATE;
        }
        while n - off >= 8 {
            let lane = self.pos / 8;
            for s in 0..8 {
                self.st[8 * lane + s] ^= u64::from_le_bytes(d[s][off..off + 8].try_into().unwrap());
            }
            self.pos += 8;
            off += 8;
        }
        while off < n {
            for s in 0..8 {
                self.xor_byte(s, self.pos, d[s][off]);
            }
            self.pos += 1;
            off += 1;
        }
    }

    fn finalize<const N: usize>(mut self) -> [[u8; N]; 8] {
        const { assert!(N <= SHAKE256_RATE) };
        let pos = self.pos;
        for s in 0..8 {
            self.xor_byte(s, pos, 0x1f);
            self.xor_byte(s, Self::RATE - 1, 0x80);
        }
        self.permute();
        core::array::from_fn(|s| {
            let mut out = [0u8; N];
            for (i, b) in out.iter_mut().enumerate() {
                *b = (self.st[8 * (i / 8) + s] >> ((i % 8) * 8)) as u8;
            }
            out
        })
    }
}

/// Shared Keccak-f[1600] sponge core parameterized by byte rate `RATE` (must be a multiple of 8).
#[derive(Clone)]
struct ShakeSponge<const RATE: usize> {
    state: [u64; 25],
    pos: usize,
    squeezing: bool,
}

impl<const RATE: usize> ShakeSponge<RATE> {
    const RATE_LANES: usize = RATE / 8;

    #[inline]
    fn new() -> Self {
        ShakeSponge { state: [0u64; 25], pos: 0, squeezing: false }
    }

    fn absorb(&mut self, mut data: &[u8], name: &str) {
        assert!(!self.squeezing, "cannot absorb into {name} after squeezing");

        // Align to a block boundary if we already hold partial bytes in the current block.
        if self.pos > 0 {
            let take = (RATE - self.pos).min(data.len());
            for &byte in &data[..take] {
                self.state[self.pos / 8] ^= (byte as u64) << ((self.pos % 8) * 8);
                self.pos += 1;
            }
            data = &data[take..];
            if self.pos == RATE {
                keccak_f1600(&mut self.state);
                self.pos = 0;
            }
        }

        // Absorb full rate blocks directly by 64-bit lanes.
        while data.len() >= RATE {
            let (block, rest) = data.split_at(RATE);
            for lane in 0..Self::RATE_LANES {
                let off = lane * 8;
                let word = u64::from_le_bytes(block[off..off + 8].try_into().unwrap());
                self.state[lane] ^= word;
            }
            keccak_f1600(&mut self.state);
            data = rest;
        }

        // Absorb any trailing bytes (< RATE).
        for &byte in data {
            self.state[self.pos / 8] ^= (byte as u64) << ((self.pos % 8) * 8);
            self.pos += 1;
        }
    }

    /// Transition from absorbing to squeezing by applying SHAKE domain separation and pad10*1.
    fn finalize(&mut self) {
        self.state[self.pos / 8] ^= 0x1fu64 << ((self.pos % 8) * 8);
        self.state[(RATE - 1) / 8] ^= 0x80u64 << (((RATE - 1) % 8) * 8);
        keccak_f1600(&mut self.state);
        self.pos = 0;
        self.squeezing = true;
    }

    fn squeeze(&mut self, mut out: &mut [u8]) {
        if !self.squeezing {
            self.finalize();
        }

        // Drain any remaining bytes in the current rate block.
        if self.pos > 0 {
            let take = (RATE - self.pos).min(out.len());
            for byte in &mut out[..take] {
                *byte = (self.state[self.pos / 8] >> ((self.pos % 8) * 8)) as u8;
                self.pos += 1;
            }
            out = &mut out[take..];
            if self.pos == RATE {
                keccak_f1600(&mut self.state);
                self.pos = 0;
            }
        }

        // Emit full rate blocks directly by 64-bit lanes.
        while out.len() >= RATE {
            let (block, rest) = out.split_at_mut(RATE);
            for lane in 0..Self::RATE_LANES {
                let off = lane * 8;
                block[off..off + 8].copy_from_slice(&self.state[lane].to_le_bytes());
            }
            keccak_f1600(&mut self.state);
            out = rest;
        }

        // Emit any trailing bytes (< RATE).
        for byte in out {
            *byte = (self.state[self.pos / 8] >> ((self.pos % 8) * 8)) as u8;
            self.pos += 1;
        }
    }
}

/// Streaming SHAKE128 sponge instance (rate 168 bytes, capacity 256 bits).
///
/// Compiled only under `#[cfg(test)]` for FIPS 202 and NIST ACVP ML-DSA KAT verification.
#[cfg(test)]
#[derive(Clone)]
pub struct Shake128(ShakeSponge<SHAKE128_RATE>);

#[cfg(test)]
impl Default for Shake128 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
impl Shake128 {
    /// Initialize a fresh SHAKE128 state.
    pub fn new() -> Self {
        Shake128(ShakeSponge::new())
    }

    /// Absorb an arbitrary byte slice into the sponge.
    ///
    /// Panics if called after `squeeze` has started.
    pub fn absorb(&mut self, data: &[u8]) {
        self.0.absorb(data, "Shake128");
    }

    /// Squeeze `out.len()` bytes from the sponge. May be called repeatedly.
    pub fn squeeze(&mut self, out: &mut [u8]) {
        self.0.squeeze(out);
    }

    /// Overwrite the 1600-bit Keccak sponge state and reset indices using volatile writes.
    pub fn zeroize(&mut self) {
        for lane in &mut self.0.state {
            unsafe {
                core::ptr::write_volatile(lane, 0);
            }
        }
        unsafe {
            core::ptr::write_volatile(&mut self.0.pos, 0);
            core::ptr::write_volatile(&mut self.0.squeezing, false);
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Streaming SHAKE256 sponge instance (rate 136 bytes, capacity 512 bits).
#[derive(Clone)]
pub struct Shake256(ShakeSponge<SHAKE256_RATE>);

impl Default for Shake256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Shake256 {
    /// Initialize a fresh SHAKE256 state.
    pub fn new() -> Self {
        Shake256(ShakeSponge::new())
    }

    /// Absorb an arbitrary byte slice into the sponge.
    ///
    /// Panics if called after `squeeze` has started.
    pub fn absorb(&mut self, data: &[u8]) {
        self.0.absorb(data, "Shake256");
    }

    /// Squeeze `out.len()` bytes from the sponge. May be called repeatedly.
    pub fn squeeze(&mut self, out: &mut [u8]) {
        self.0.squeeze(out);
    }

    /// Overwrite the 1600-bit Keccak sponge state and reset indices using volatile writes.
    pub fn zeroize(&mut self) {
        for lane in &mut self.0.state {
            unsafe {
                core::ptr::write_volatile(lane, 0);
            }
        }
        unsafe {
            core::ptr::write_volatile(&mut self.0.pos, 0);
            core::ptr::write_volatile(&mut self.0.squeezing, false);
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Fixed leaf size (1 MiB) for parallel SHAKE256 tree hashing.
pub const TREE_LEAF_BYTES: usize = 1 << 20;

/// Per-leaf SHAKE256 digest length in bytes (512 bits, matching SHAKE256 capacity).
const TREE_LEAF_DIGEST_BYTES: usize = 64;

/// Domain-separation prefix for tree-hash leaf evaluations.
const TREE_LEAF_TAG: &[u8] = b"zkdrk-tree-leaf-v1";

/// Domain-separation prefix for tree-hash root evaluation.
const TREE_ROOT_TAG: &[u8] = b"zkdrk-tree-root-v1";

#[inline]
fn hash_tree_leaf(domain: &[u8], leaf_idx: u64, leaf: &[u8]) -> [u8; TREE_LEAF_DIGEST_BYTES] {
    let mut xof = Shake256::new();
    xof.absorb(TREE_LEAF_TAG);
    xof.absorb(&(domain.len() as u64).to_le_bytes());
    xof.absorb(domain);
    xof.absorb(&(TREE_LEAF_BYTES as u64).to_le_bytes());
    xof.absorb(&leaf_idx.to_le_bytes());
    xof.absorb(&(leaf.len() as u64).to_le_bytes());
    xof.absorb(leaf);
    let mut out = [0u8; TREE_LEAF_DIGEST_BYTES];
    xof.squeeze(&mut out);
    out
}

/// Leaf byte range `[lo, hi)` of leaf `idx` in a tree hash over `len` bytes.
#[inline]
fn tree_leaf_range(idx: usize, len: usize) -> (usize, usize) {
    let lo = idx * TREE_LEAF_BYTES;
    (lo, (lo + TREE_LEAF_BYTES).min(len))
}

/// Hash the consecutive leaves `first .. first + dst.len()` of `data` into `dst`.
///
/// Uses multi-way SIMD Keccak-f[1600] over equal-length leaves (8-way AVX-512F, 4-way AVX2, or
/// 2-way AArch64 FEAT_SHA3) when available; digests are identical to [`hash_tree_leaf`].
fn hash_tree_leaves(domain: &[u8], data: &[u8], first: usize, dst: &mut [[u8; TREE_LEAF_DIGEST_BYTES]]) {
    #[allow(unused_mut)]
    let mut done = 0usize;
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if keccak_avx512::available() {
        while done + 8 <= dst.len() {
            let ranges: [(usize, usize); 8] =
                core::array::from_fn(|k| tree_leaf_range(first + done + k, data.len()));
            let len0 = ranges[0].1 - ranges[0].0;
            if ranges[1..].iter().any(|&(lo, hi)| hi - lo != len0) {
                break;
            }
            let idxs: [u64; 8] = core::array::from_fn(|k| (first + done + k) as u64);
            let slices: [&[u8]; 8] = core::array::from_fn(|k| &data[ranges[k].0..ranges[k].1]);
            let hs = hash_tree_leaf_x8(domain, idxs, slices);
            dst[done..done + 8].copy_from_slice(&hs);
            done += 8;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if keccak_avx2::available() {
        while done + 4 <= dst.len() {
            let ranges: [(usize, usize); 4] =
                core::array::from_fn(|k| tree_leaf_range(first + done + k, data.len()));
            let len0 = ranges[0].1 - ranges[0].0;
            if ranges[1..].iter().any(|&(lo, hi)| hi - lo != len0) {
                break;
            }
            let idxs: [u64; 4] = core::array::from_fn(|k| (first + done + k) as u64);
            let slices: [&[u8]; 4] = core::array::from_fn(|k| &data[ranges[k].0..ranges[k].1]);
            let hs = hash_tree_leaf_x4(domain, idxs, slices);
            dst[done..done + 4].copy_from_slice(&hs);
            done += 4;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if keccak_sha3::available() {
        while done + 2 <= dst.len() {
            let (i0, i1) = (first + done, first + done + 1);
            let (lo0, hi0) = tree_leaf_range(i0, data.len());
            let (lo1, hi1) = tree_leaf_range(i1, data.len());
            if hi0 - lo0 != hi1 - lo1 {
                break;
            }
            let (h0, h1) = hash_tree_leaf_x2(domain, i0 as u64, &data[lo0..hi0], i1 as u64, &data[lo1..hi1]);
            dst[done] = h0;
            dst[done + 1] = h1;
            done += 2;
        }
    }
    for (off, d) in dst.iter_mut().enumerate().skip(done) {
        let idx = first + off;
        let (lo, hi) = tree_leaf_range(idx, data.len());
        *d = hash_tree_leaf(domain, idx as u64, &data[lo..hi]);
    }
}

/// Four leaf digests in lockstep; equals `[hash_tree_leaf(.., idxs[k], leaves[k]); 4]`.
#[cfg(target_arch = "x86_64")]
fn hash_tree_leaf_x4(
    domain: &[u8],
    idxs: [u64; 4],
    leaves: [&[u8]; 4],
) -> [[u8; TREE_LEAF_DIGEST_BYTES]; 4] {
    let mut x = Shake256X4::new();
    x.absorb([TREE_LEAF_TAG; 4]);
    let dl = (domain.len() as u64).to_le_bytes();
    x.absorb([&dl; 4]);
    x.absorb([domain; 4]);
    let lb = (TREE_LEAF_BYTES as u64).to_le_bytes();
    x.absorb([&lb; 4]);
    let ib: [[u8; 8]; 4] = core::array::from_fn(|k| idxs[k].to_le_bytes());
    x.absorb(core::array::from_fn(|k| ib[k].as_slice()));
    let ll = (leaves[0].len() as u64).to_le_bytes();
    x.absorb([&ll; 4]);
    x.absorb(leaves);
    x.finalize::<TREE_LEAF_DIGEST_BYTES>()
}

/// Eight leaf digests in lockstep; equals `[hash_tree_leaf(.., idxs[k], leaves[k]); 8]`.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
fn hash_tree_leaf_x8(
    domain: &[u8],
    idxs: [u64; 8],
    leaves: [&[u8]; 8],
) -> [[u8; TREE_LEAF_DIGEST_BYTES]; 8] {
    let mut x = Shake256X8::new();
    x.absorb([TREE_LEAF_TAG; 8]);
    let dl = (domain.len() as u64).to_le_bytes();
    x.absorb([&dl; 8]);
    x.absorb([domain; 8]);
    let lb = (TREE_LEAF_BYTES as u64).to_le_bytes();
    x.absorb([&lb; 8]);
    let ib: [[u8; 8]; 8] = core::array::from_fn(|k| idxs[k].to_le_bytes());
    x.absorb(core::array::from_fn(|k| ib[k].as_slice()));
    let ll = (leaves[0].len() as u64).to_le_bytes();
    x.absorb([&ll; 8]);
    x.absorb(leaves);
    x.finalize::<TREE_LEAF_DIGEST_BYTES>()
}

/// Two leaf digests in lockstep; equals `(hash_tree_leaf(.., idx0, leaf0), hash_tree_leaf(.., idx1, leaf1))`.
#[cfg(target_arch = "aarch64")]
fn hash_tree_leaf_x2(
    domain: &[u8],
    idx0: u64,
    leaf0: &[u8],
    idx1: u64,
    leaf1: &[u8],
) -> ([u8; TREE_LEAF_DIGEST_BYTES], [u8; TREE_LEAF_DIGEST_BYTES]) {
    let mut x = Shake256X2::new();
    x.absorb(TREE_LEAF_TAG, TREE_LEAF_TAG);
    let dl = (domain.len() as u64).to_le_bytes();
    x.absorb(&dl, &dl);
    x.absorb(domain, domain);
    let lb = (TREE_LEAF_BYTES as u64).to_le_bytes();
    x.absorb(&lb, &lb);
    x.absorb(&idx0.to_le_bytes(), &idx1.to_le_bytes());
    x.absorb(&(leaf0.len() as u64).to_le_bytes(), &(leaf1.len() as u64).to_le_bytes());
    x.absorb(leaf0, leaf1);
    x.finalize::<TREE_LEAF_DIGEST_BYTES>()
}

/// Deterministic parallel SHAKE256 tree hash of `data` into `OUT` bytes.
///
/// Splits `data` into fixed 1 MiB (`TREE_LEAF_BYTES`) leaves, hashes each leaf independently
/// with SHAKE256 under `TREE_LEAF_TAG` binding `domain`, `TREE_LEAF_BYTES`, the 0-based leaf
/// index, and the leaf byte length, then hashes the concatenated 64-byte leaf digests under
/// `TREE_ROOT_TAG` binding `domain`, total byte length, `TREE_LEAF_BYTES`, leaf count, and
/// output digest length `OUT`.
///
/// The output is strictly deterministic and independent of `threads`.
pub fn shake256_tree_hash<const OUT: usize>(
    domain: &[u8],
    data: &[u8],
    threads: usize,
) -> [u8; OUT] {
    let num_leaves = data.len().div_ceil(TREE_LEAF_BYTES);
    let mut leaf_digests = vec![[0u8; TREE_LEAF_DIGEST_BYTES]; num_leaves];

    let workers = threads.max(1).min(num_leaves);
    if workers <= 1 {
        hash_tree_leaves(domain, data, 0, &mut leaf_digests);
    } else {
        let base = num_leaves / workers;
        let rem = num_leaves % workers;
        let mut items = Vec::with_capacity(workers);
        let mut rest = leaf_digests.as_mut_slice();
        let mut start_leaf = 0usize;
        for tid in 0..workers {
            let count = base + usize::from(tid < rem);
            let (dst_slice, tail) = rest.split_at_mut(count);
            rest = tail;
            items.push((start_leaf, dst_slice));
            start_leaf += count;
        }
        debug_assert!(rest.is_empty());
        debug_assert_eq!(start_leaf, num_leaves);
        crate::pool::par_for_each(workers, items, |_, (lo, dst_slice)| {
            hash_tree_leaves(domain, data, lo, dst_slice);
        });
    }

    let mut root = Shake256::new();
    root.absorb(TREE_ROOT_TAG);
    root.absorb(&(domain.len() as u64).to_le_bytes());
    root.absorb(domain);
    root.absorb(&(data.len() as u64).to_le_bytes());
    root.absorb(&(TREE_LEAF_BYTES as u64).to_le_bytes());
    root.absorb(&(num_leaves as u64).to_le_bytes());
    root.absorb(&(OUT as u64).to_le_bytes());
    for d in &leaf_digests {
        root.absorb(d);
    }
    let mut out = [0u8; OUT];
    root.squeeze(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    fn shake128(data: &[u8], out_len: usize) -> Vec<u8> {
        let mut xof = Shake128::new();
        xof.absorb(data);
        let mut out = vec![0u8; out_len];
        xof.squeeze(&mut out);
        out
    }

    fn shake256(data: &[u8], out_len: usize) -> Vec<u8> {
        let mut xof = Shake256::new();
        xof.absorb(data);
        let mut out = vec![0u8; out_len];
        xof.squeeze(&mut out);
        out
    }

    #[test]
    fn shake128_kats_and_streaming() {
        // Official NIST FIPS 202 SHAKE128("") 256-bit and multi-block (200 B > 168 B rate) outputs
        let expected_32 = "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26";
        assert_eq!(to_hex(&shake128(b"", 32)), expected_32);
        let expected_200 = concat!(
            "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26",
            "3cb1eea988004b93103cfb0aeefd2a686e01fa4a58e8a3639ca8a1e3f9ae57e2",
            "35b8cc873c23dc62b8d260169afa2f75ab916a58d974918835d25e6a435085b2",
            "badfd6dfaac359a5efbb7bcc4b59d538df9a04302e10c8bc1cbf1a0b3a5120ea",
            "17cda7cfad765f5623474d368ccca8af0007cd9f5e4c849f167a580b14aabdef",
            "aee7eef47cb0fca9767be1fda69419dfb927e9df07348b196691abaeb580b32d",
            "ef58538b8d23f877"
        );
        assert_eq!(to_hex(&shake128(b"", 200)), expected_200);

        // Official NIST FIPS 202 SHAKE128("abc") 256-bit and 512-bit outputs
        let expected_abc_32 = "5881092dd818bf5cf8a3ddb793fbcba74097d5c526a6d35f97b83351940f2cc8";
        assert_eq!(to_hex(&shake128(b"abc", 32)), expected_abc_32);
        let expected_abc_64 = concat!(
            "5881092dd818bf5cf8a3ddb793fbcba74097d5c526a6d35f97b83351940f2cc8",
            "44c50af32acd3f2cdd066568706f509bc1bdde58295dae3f891a9a0fca578378"
        );
        assert_eq!(to_hex(&shake128(b"abc", 64)), expected_abc_64);

        // Rate-boundary and multi-block KATs
        let cases: &[(usize, &str)] = &[
            (167, "10d74e38fa638413b01be4294d87406e81e520f0df799c984c8b1c2d3caf8a45"),
            (168, "9b14a44a55e8e77e913a7fe24b54d70b42673b92e06487abd1e009a50a96ddf9"),
            (169, "039f02a25fb688999885c0aa908d4e4374e406ecedeb1038ac6c9765eb2dafc7"),
        ];
        for &(len, expected) in cases {
            let input: Vec<u8> = (0..len).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
            assert_eq!(to_hex(&shake128(&input, 32)), expected, "len={len}");
        }
        let long_in: Vec<u8> = (0..200u8).collect();
        let expected_long = concat!(
            "0c4234ca1e31801ae606f8b8d8e0665c66f42a21d601c2681858a92c79ad5d69",
            "e143c3b1393dd894e7abd5621b0d877f3573a34245e6b911f671081664a5fa53",
            "f778886cb56bdba60b2e8d21bd5b68b2f03f7db45fab8bec05d5869227359673",
            "93f6c99991150acb1dcbfe12e54793975742408b347feedeabfeb77f9bbc70f3",
            "b14024309f530cc8919ed69e58b9b8ece0cf40db1b7a33d1329885e9ca4004b1",
            "fba4bad349b3f98d635b9775fc9cb1027c1e431756302e109614ff269d8415f4",
            "3b504fbdff98605f"
        );
        assert_eq!(to_hex(&shake128(&long_in, 200)), expected_long);

        // Streaming absorb/squeeze equivalence
        let input: Vec<u8> = (0..520).map(|i| ((i * 31 + 3) & 0xff) as u8).collect();
        let full = shake128(&input, 400);
        for absorb_step in [1usize, 7, 16, 167, 168, 169] {
            for squeeze_step in [1usize, 5, 16, 167, 168, 169] {
                let mut xof = Shake128::new();
                for chunk in input.chunks(absorb_step) {
                    xof.absorb(chunk);
                }
                let mut out = vec![0u8; 400];
                for chunk in out.chunks_mut(squeeze_step) {
                    xof.squeeze(chunk);
                }
                assert_eq!(out, full, "absorb_step={absorb_step}, squeeze_step={squeeze_step}");
            }
        }
    }

    #[test]
    fn shake256_kats_and_streaming() {
        // Official NIST FIPS 202 SHAKE256("") 256-bit, 512-bit, and multi-block outputs
        let expected_32 = "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f";
        assert_eq!(to_hex(&shake256(b"", 32)), expected_32);
        let expected_64 = concat!(
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f",
            "d75dc4ddd8c0f200cb05019d67b592f6fc821c49479ab48640292eacb3b7c4be"
        );
        assert_eq!(to_hex(&shake256(b"", 64)), expected_64);
        let expected_200 = concat!(
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f",
            "d75dc4ddd8c0f200cb05019d67b592f6fc821c49479ab48640292eacb3b7c4be",
            "141e96616fb13957692cc7edd0b45ae3dc07223c8e92937bef84bc0eab862853",
            "349ec75546f58fb7c2775c38462c5010d846c185c15111e595522a6bcd16cf86",
            "f3d122109e3b1fdd943b6aec468a2d621a7c06c6a957c62b54dafc3be87567d6",
            "77231395f6147293b68ceab7a9e0c58d864e8efde4e1b9a46cbe854713672f5c",
            "aaae314ed9083dab"
        );
        assert_eq!(to_hex(&shake256(b"", 200)), expected_200);

        // Official NIST FIPS 202 SHAKE256("abc") 256-bit and 512-bit outputs
        let expected_abc_32 = "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739";
        assert_eq!(to_hex(&shake256(b"abc", 32)), expected_abc_32);
        let expected_abc_64 = concat!(
            "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739",
            "d5a15bef186a5386c75744c0527e1faa9f8726e462a12a4feb06bd8801e751e4"
        );
        assert_eq!(to_hex(&shake256(b"abc", 64)), expected_abc_64);

        // Rate-boundary and multi-block KATs
        let cases: &[(usize, &str)] = &[
            (135, "704e04707207ff2dcd53b4501db0052406f89d0399e2464808a62376574c56b2"),
            (136, "f3235707d7230cb99d7ba88ff6aeebbff25bfe6e58586f09ea94c316cf86cb09"),
            (137, "b67b79acf69c41dc5fb1e4638a88550ee9c27ab1f2b6dc48e3ca9def6e6fc971"),
        ];
        for &(len, expected) in cases {
            let input: Vec<u8> = (0..len).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
            assert_eq!(to_hex(&shake256(&input, 32)), expected, "len={len}");
        }
        let long_in: Vec<u8> = (0..200u8).collect();
        let expected_long = concat!(
            "4ee1ca03272b05d3bfb1e1c79a967f823b9fc5e4bb3987b1ba9e9cb5afb07a5e",
            "e3a07fbd457a94364964a841e7f466e5a022e21ab7f673c18ba98cdb1d5aecfa",
            "e62268b068f1e4bf9ee9853bcce08dcd491c629aa218b60d3d453e83a554eb17",
            "6cfef9729e99ff3a8127c49e3c3cf19ad26018ed796fedce98c5f867ec2bacbd",
            "b8012cc52b76e6d24a80fa3692d02a03634b34b2fb336232e4c027dca0cc4bd0",
            "3a01f1cec8c35ad0e51687fad4e18ebc23a75851d466979d59db7391b61702a7",
            "fc85a1162bdbaaea"
        );
        assert_eq!(to_hex(&shake256(&long_in, 200)), expected_long);

        // Streaming absorb/squeeze equivalence
        let input: Vec<u8> = (0..520).map(|i| ((i * 31 + 3) & 0xff) as u8).collect();
        let full = shake256(&input, 400);
        for absorb_step in [1usize, 7, 16, 135, 136, 137] {
            for squeeze_step in [1usize, 5, 16, 135, 136, 137] {
                let mut xof = Shake256::new();
                for chunk in input.chunks(absorb_step) {
                    xof.absorb(chunk);
                }
                let mut out = vec![0u8; 400];
                for chunk in out.chunks_mut(squeeze_step) {
                    xof.squeeze(chunk);
                }
                assert_eq!(out, full, "absorb_step={absorb_step}, squeeze_step={squeeze_step}");
            }
        }
    }

    /// The FEAT_SHA3 two-way permutation and sponge must match the portable Keccak bit for bit.
    /// Skipped on CPUs without FEAT_SHA3 (e.g. Neoverse-N1); exercised on Apple Silicon.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn keccak_sha3_x2_matches_portable() {
        if !keccak_sha3::available() {
            eprintln!("keccak_sha3_x2_matches_portable: FEAT_SHA3 not available, skipped");
            return;
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..64 {
            let mut s0 = [0u64; 25];
            let mut s1 = [0u64; 25];
            s0.iter_mut().chain(s1.iter_mut()).for_each(|w| *w = next());
            let mut st = [0u64; 50];
            for i in 0..25 {
                st[2 * i] = s0[i];
                st[2 * i + 1] = s1[i];
            }
            unsafe { keccak_sha3::f1600_x2(&mut st) };
            keccak_f1600(&mut s0);
            keccak_f1600(&mut s1);
            for i in 0..25 {
                assert_eq!(st[2 * i], s0[i], "state 0 lane {i}");
                assert_eq!(st[2 * i + 1], s1[i], "state 1 lane {i}");
            }
        }
        // Leaf hashing at every alignment of the prefix and several leaf lengths.
        for dom_len in 0..20usize {
            let domain: Vec<u8> = (0..dom_len).map(|i| (next() as u8) ^ i as u8).collect();
            for &len in &[0usize, 1, 7, 8, 135, 136, 137, 1000, 4099] {
                let l0: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                let l1: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                let (h0, h1) = hash_tree_leaf_x2(&domain, 5, &l0, 6, &l1);
                assert_eq!(h0, hash_tree_leaf(&domain, 5, &l0), "dom_len={dom_len} len={len}");
                assert_eq!(h1, hash_tree_leaf(&domain, 6, &l1), "dom_len={dom_len} len={len}");
            }
        }
    }

    #[test]
    fn shake256_tree_hash_deterministic_across_threads() {
        let domain = b"zkdrk-tree-test-v1";
        let lengths = [
            0usize,
            1,
            137,
            TREE_LEAF_BYTES - 1,
            TREE_LEAF_BYTES,
            TREE_LEAF_BYTES + 1,
            3 * TREE_LEAF_BYTES + 777,
        ];
        for &len in &lengths {
            let data: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xff) as u8)
                .collect();

            let ref32: [u8; 32] = shake256_tree_hash(domain, &data, 1);
            let ref64: [u8; 64] = shake256_tree_hash(domain, &data, 1);

            for &th in &[0usize, 2, 3, 4, 8, 16] {
                let got32: [u8; 32] = shake256_tree_hash(domain, &data, th);
                let got64: [u8; 64] = shake256_tree_hash(domain, &data, th);
                assert_eq!(got32, ref32, "32B digest mismatch at len={len}, threads={th}");
                assert_eq!(got64, ref64, "64B digest mismatch at len={len}, threads={th}");
            }

            // Output-length binding: 32-byte digest must not be a prefix of the 64-byte digest.
            assert_ne!(&ref32[..], &ref64[..32], "32B and 64B digests must be domain-separated");

            // Manual single-threaded reference check of leaf/root framing.
            let num_leaves = len.div_ceil(TREE_LEAF_BYTES);
            let mut root = Shake256::new();
            root.absorb(TREE_ROOT_TAG);
            root.absorb(&(domain.len() as u64).to_le_bytes());
            root.absorb(domain);
            root.absorb(&(len as u64).to_le_bytes());
            root.absorb(&(TREE_LEAF_BYTES as u64).to_le_bytes());
            root.absorb(&(num_leaves as u64).to_le_bytes());
            root.absorb(&32u64.to_le_bytes());
            for (idx, chunk) in data.chunks(TREE_LEAF_BYTES).enumerate() {
                let mut leaf = Shake256::new();
                leaf.absorb(TREE_LEAF_TAG);
                leaf.absorb(&(domain.len() as u64).to_le_bytes());
                leaf.absorb(domain);
                leaf.absorb(&(TREE_LEAF_BYTES as u64).to_le_bytes());
                leaf.absorb(&(idx as u64).to_le_bytes());
                leaf.absorb(&(chunk.len() as u64).to_le_bytes());
                leaf.absorb(chunk);
                let mut ld = [0u8; TREE_LEAF_DIGEST_BYTES];
                leaf.squeeze(&mut ld);
                root.absorb(&ld);
            }
            let mut expected = [0u8; 32];
            root.squeeze(&mut expected);
            assert_eq!(ref32, expected, "manual framing mismatch at len={len}");
        }

        // Domain separation, bit-flip sensitivity, and leaf-index binding (swapping two 1 MiB leaves).
        let mut two_leaves = vec![0x11u8; 2 * TREE_LEAF_BYTES];
        two_leaves[TREE_LEAF_BYTES..].fill(0x22u8);
        let d_base: [u8; 32] = shake256_tree_hash(domain, &two_leaves, 4);
        let d_other_dom: [u8; 32] = shake256_tree_hash(b"zkdrk-tree-test-v2", &two_leaves, 4);
        assert_ne!(d_base, d_other_dom);

        let mut flipped = two_leaves.clone();
        flipped[TREE_LEAF_BYTES + 42] ^= 1;
        assert_ne!(d_base, shake256_tree_hash::<32>(domain, &flipped, 4));

        let mut swapped = vec![0x22u8; 2 * TREE_LEAF_BYTES];
        swapped[TREE_LEAF_BYTES..].fill(0x11u8);
        assert_ne!(d_base, shake256_tree_hash::<32>(domain, &swapped, 4));
    }

    #[test]
    fn keccak_fast_backends_match_portable_reference() {
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Zero state, all-ones state, single-bit states across all 25 lanes, and 256 random states.
        let mut cases: Vec<[u64; 25]> = Vec::with_capacity(283);
        cases.push([0u64; 25]);
        cases.push([u64::MAX; 25]);
        for lane in 0..25 {
            let mut st = [0u64; 25];
            st[lane] = 1u64 << (lane * 2);
            cases.push(st);
        }
        for _ in 0..256 {
            cases.push(core::array::from_fn(|_| next()));
        }

        for (idx, orig) in cases.iter().enumerate() {
            let mut expected = *orig;
            keccak_f1600_portable(&mut expected);

            let mut got_lc = *orig;
            keccak_f1600_lane_comp(&mut got_lc);
            assert_eq!(got_lc, expected, "lane-complementing mismatch at case {idx}");

            let mut got_disp = *orig;
            keccak_f1600(&mut got_disp);
            assert_eq!(got_disp, expected, "dispatched keccak_f1600 mismatch at case {idx}");

            #[cfg(target_arch = "x86_64")]
            if x86_bmi2_available() {
                let mut got_bmi2 = *orig;
                // SAFETY: BMI1 and BMI2 support was verified above.
                unsafe { keccak_f1600_x86_bmi2(&mut got_bmi2) };
                assert_eq!(got_bmi2, expected, "x86_64 BMI2 mismatch at case {idx}");
            }
        }

        #[cfg(target_arch = "x86_64")]
        if keccak_avx2::available() {
            for base in (0..cases.len() - 3).step_by(4) {
                let mut st = [0u64; 100];
                let mut exp = [[0u64; 25]; 4];
                for s in 0..4 {
                    exp[s] = cases[base + s];
                    for lane in 0..25 {
                        st[4 * lane + s] = exp[s][lane];
                    }
                    keccak_f1600_portable(&mut exp[s]);
                }
                // SAFETY: AVX2 verified above.
                unsafe { keccak_avx2::f1600_x4(&mut st) };
                for s in 0..4 {
                    for lane in 0..25 {
                        assert_eq!(st[4 * lane + s], exp[s][lane], "AVX2 x4 mismatch base={base} s={s} lane={lane}");
                    }
                }
            }
        }

        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if keccak_avx512::available() {
            for base in (0..cases.len() - 7).step_by(8) {
                let mut st = [0u64; 200];
                let mut exp = [[0u64; 25]; 8];
                for s in 0..8 {
                    exp[s] = cases[base + s];
                    for lane in 0..25 {
                        st[8 * lane + s] = exp[s][lane];
                    }
                    keccak_f1600_portable(&mut exp[s]);
                }
                // SAFETY: AVX-512F verified above.
                unsafe { keccak_avx512::f1600_x8(&mut st) };
                for s in 0..8 {
                    for lane in 0..25 {
                        assert_eq!(st[8 * lane + s], exp[s][lane], "AVX-512 x8 mismatch base={base} s={s} lane={lane}");
                    }
                }
            }
        }
    }

    #[test]
    fn tree_hash_multiway_matches_scalar_leaves() {
        // 13 full 1 MiB leaves + partial tail exercises 8-way AVX-512, 4-way AVX2, 2-way SHA3,
        // and scalar tail in a single call across multiple thread counts.
        let total = 13 * TREE_LEAF_BYTES + 12345;
        let mut data = vec![0u8; total];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xff) as u8;
        }
        let domain = b"zkdrk-multiway-test-v1";
        let n_leaves = total.div_ceil(TREE_LEAF_BYTES);
        let mut root = Shake256::new();
        root.absorb(TREE_ROOT_TAG);
        root.absorb(&(domain.len() as u64).to_le_bytes());
        root.absorb(domain);
        root.absorb(&(data.len() as u64).to_le_bytes());
        root.absorb(&(TREE_LEAF_BYTES as u64).to_le_bytes());
        root.absorb(&(n_leaves as u64).to_le_bytes());
        root.absorb(&(64u64).to_le_bytes());
        for idx in 0..n_leaves {
            let (lo, hi) = tree_leaf_range(idx, data.len());
            root.absorb(&hash_tree_leaf(domain, idx as u64, &data[lo..hi]));
        }
        let mut expected = [0u8; 64];
        root.squeeze(&mut expected);
        for threads in [1usize, 2, 4, 8] {
            let got = shake256_tree_hash::<64>(domain, &data, threads);
            assert_eq!(got, expected, "tree hash mismatch at threads={threads}");
        }
    }
}
