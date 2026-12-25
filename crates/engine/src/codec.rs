//! Canonical byte and bit-packing codec for ring elements, field elements, and bounded signed
//! integer vectors.
//!
//! Encoding rules:
//! - Base-field elements (`F`): 8-byte little-endian `u64`; decoding rejects any value `>= P`.
//! - Ring elements (`Rq`): `D * 8 = 512` bytes (64 little-endian canonical `F` limbs); decoding
//!   rejects any limb `>= P` or wrong byte length.
//! - Signed integer arrays with symmetric cap `max_abs`: fixed bit-width
//!   `B = 1 + ceil(log2(max_abs + 1))` (in `1..=64` for `max_abs <= i64::MAX as u64`), encoding
//!   `x in [-max_abs, +max_abs]` as unsigned `u = (x + 2^(B - 1)) in [0, 2^B)` packed LSB-first
//!   into `ceil(count * B / 8)` bytes. Decoding strictly rejects wrong byte lengths (truncated or
//!   trailing bytes), any value with `|x| > max_abs`, and any non-zero unused high bit in the
//!   final byte.

use crate::fext::Fq4;
use crate::field::{F, P};
use crate::ring::{Rq, D};

/// Fixed bit-width `B = 1 + ceil(log2(max_abs + 1))` for symmetric signed integers in
/// `[-max_abs, +max_abs]`.
///
/// Panics if `max_abs > i64::MAX as u64`.
#[inline]
pub fn signed_bit_width(max_abs: u64) -> usize {
    assert!(
        max_abs <= i64::MAX as u64,
        "max_abs ({max_abs}) exceeds i64::MAX"
    );
    // Exact integer identity: ceil(log2(max_abs + 1)) == 64 - max_abs.leading_zeros() for all u64.
    1 + (64 - max_abs.leading_zeros()) as usize
}

/// Exact packed byte length `ceil(count * signed_bit_width(max_abs) / 8)` for `count` signed
/// integers bounded by `max_abs`, returning `None` on overflow or `max_abs > i64::MAX as u64`.
#[inline]
pub fn signed_packed_bytes(count: usize, max_abs: u64) -> Option<usize> {
    if max_abs > i64::MAX as u64 {
        return None;
    }
    let bits = signed_bit_width(max_abs);
    let total_bits = count.checked_mul(bits)?;
    Some(total_bits.checked_add(7)? / 8)
}

/// Pack signed integers `vals` (each satisfying `|v| <= max_abs`) LSB-first at bit-width
/// `signed_bit_width(max_abs)`, appending `ceil(vals.len() * B / 8)` bytes to `out`.
///
/// Panics if `max_abs > i64::MAX as u64` or any entry has `|v| > max_abs`.
pub fn pack_signed(vals: &[i64], max_abs: u64, out: &mut Vec<u8>) {
    let bits = signed_bit_width(max_abs);
    if vals.is_empty() {
        return;
    }
    let offset = 1u128 << (bits - 1);
    let expected = signed_packed_bytes(vals.len(), max_abs).expect("packed byte length overflow");
    out.reserve(expected);

    let mut acc: u128 = 0;
    let mut acc_bits: u32 = 0;
    for &v in vals {
        assert!(
            v.unsigned_abs() <= max_abs,
            "signed value {v} exceeds symmetric cap {max_abs}"
        );
        let u = ((v as i128) + (offset as i128)) as u64;
        acc |= (u as u128) << acc_bits;
        acc_bits += bits as u32;
        while acc_bits >= 8 {
            out.push((acc & 0xff) as u8);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if acc_bits > 0 {
        out.push((acc & 0xff) as u8);
    }
}

/// Unpack exactly `count` signed integers bounded by `max_abs` from `bytes`.
///
/// Returns `None` if `max_abs > i64::MAX as u64`, `bytes.len()` does not match
/// `ceil(count * signed_bit_width(max_abs) / 8)` (truncated or trailing bytes), any decoded
/// value satisfies `|x| > max_abs`, or any unused high bit of the final byte is non-zero.
pub fn unpack_signed(bytes: &[u8], count: usize, max_abs: u64) -> Option<Vec<i64>> {
    let expected = signed_packed_bytes(count, max_abs)?;
    if bytes.len() != expected {
        return None;
    }
    if count == 0 {
        return Some(Vec::new());
    }

    let bits = signed_bit_width(max_abs);
    let offset = 1i128 << (bits - 1);
    let mask: u128 = if bits == 64 {
        u64::MAX as u128
    } else {
        (1u128 << bits) - 1
    };

    let mut out = Vec::with_capacity(count);
    let mut acc: u128 = 0;
    let mut acc_bits: u32 = 0;
    let mut byte_idx = 0usize;

    for _ in 0..count {
        while acc_bits < bits as u32 {
            acc |= (bytes[byte_idx] as u128) << acc_bits;
            acc_bits += 8;
            byte_idx += 1;
        }
        let u = (acc & mask) as u64;
        acc >>= bits;
        acc_bits -= bits as u32;

        let x = (u as i128) - offset;
        if x.unsigned_abs() > max_abs as u128 {
            return None;
        }
        out.push(x as i64);
    }

    if byte_idx != bytes.len() || acc != 0 {
        return None;
    }
    Some(out)
}

/// Pack a single canonical base-field element `F` as 8 little-endian bytes.
///
/// Panics if `val.0 >= P`.
#[inline]
pub fn pack_f(val: F, out: &mut Vec<u8>) {
    assert!(val.0 < P, "non-canonical field element {} >= P", val.0);
    out.extend_from_slice(&val.0.to_le_bytes());
}

/// Unpack a single canonical base-field element from exactly 8 little-endian bytes.
///
/// Returns `None` if `bytes.len() != 8` or the decoded limb is `>= P`.
#[inline]
pub fn unpack_f(bytes: &[u8]) -> Option<F> {
    if bytes.len() != 8 {
        return None;
    }
    let limb = u64::from_le_bytes(bytes.try_into().ok()?);
    if limb >= P {
        return None;
    }
    Some(F(limb))
}

/// Pack a slice of canonical base-field elements (`8` bytes each).
///
/// Panics if any element has `val.0 >= P`.
pub fn pack_f_slice(vals: &[F], out: &mut Vec<u8>) {
    out.reserve(vals.len() * 8);
    for &v in vals {
        pack_f(v, out);
    }
}

/// Unpack exactly `count` canonical base-field elements from `bytes`.
///
/// Returns `None` if `bytes.len() != count * 8` or any limb is `>= P`.
pub fn unpack_f_slice(bytes: &[u8], count: usize) -> Option<Vec<F>> {
    let expected = count.checked_mul(8)?;
    if bytes.len() != expected {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.as_chunks::<8>().0 {
        let limb = u64::from_le_bytes(*chunk);
        if limb >= P {
            return None;
        }
        out.push(F(limb));
    }
    Some(out)
}

/// Pack a slice of canonical ring elements (`D * 8 = 512` bytes per `Rq`).
///
/// Panics if any coefficient has `c.0 >= P`.
pub fn pack_rq_slice(elts: &[Rq], out: &mut Vec<u8>) {
    out.reserve(elts.len() * D * 8);
    for elt in elts {
        for &c in &elt.0 {
            pack_f(c, out);
        }
    }
}

/// Unpack exactly `count` canonical ring elements from `bytes`.
///
/// Returns `None` if `bytes.len() != count * D * 8` or any coefficient is `>= P`.
pub fn unpack_rq_slice(bytes: &[u8], count: usize) -> Option<Vec<Rq>> {
    let elem_bytes = D * 8;
    let expected = count.checked_mul(elem_bytes)?;
    if bytes.len() != expected {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for elem_chunk in bytes.chunks_exact(elem_bytes) {
        let mut coeffs = [F::ZERO; D];
        for (dst, limb_bytes) in coeffs.iter_mut().zip(elem_chunk.as_chunks::<8>().0) {
            let limb = u64::from_le_bytes(*limb_bytes);
            if limb >= P {
                return None;
            }
            *dst = F(limb);
        }
        out.push(Rq(coeffs));
    }
    Some(out)
}

/// Pack a canonical quartic extension element `Fq4` as 32 little-endian bytes.
///
/// Panics if any limb is `>= P`.
#[inline]
pub fn pack_fq4(val: Fq4, out: &mut Vec<u8>) {
    assert!(val.is_canonical(), "non-canonical Fq4 element");
    out.extend_from_slice(&val.to_bytes());
}

/// Unpack a canonical quartic extension element from exactly 32 little-endian bytes.
///
/// Returns `None` if `bytes.len() != 32` or any limb is `>= P`.
#[inline]
pub fn unpack_fq4(bytes: &[u8]) -> Option<Fq4> {
    let arr: &[u8; 32] = bytes.try_into().ok()?;
    Fq4::from_bytes_canonical(arr)
}

/// Sequential strict reader over a canonical encoded byte buffer, enforcing exact EOF via `finish`.
#[derive(Clone)]
pub struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    #[inline]
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    #[inline]
    fn take_exact(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.buf.len() {
            return None;
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Some(slice)
    }

    pub fn read_u8(&mut self) -> Option<u8> {
        Some(self.take_exact(1)?[0])
    }

    pub fn read_u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take_exact(4)?.try_into().ok()?))
    }

    pub fn read_u8_slice(&mut self, count: usize) -> Option<&'a [u8]> {
        self.take_exact(count)
    }

    pub fn read_fq4(&mut self) -> Option<Fq4> {
        unpack_fq4(self.take_exact(32)?)
    }

    pub fn read_f(&mut self) -> Option<F> {
        unpack_f(self.take_exact(8)?)
    }

    pub fn read_rq_slice(&mut self, count: usize) -> Option<Vec<Rq>> {
        let n = count.checked_mul(D * 8)?;
        unpack_rq_slice(self.take_exact(n)?, count)
    }

    pub fn read_signed(&mut self, count: usize, max_abs: u64) -> Option<Vec<i64>> {
        let n = signed_packed_bytes(count, max_abs)?;
        unpack_signed(self.take_exact(n)?, count, max_abs)
    }

    /// Returns `true` iff every byte in the buffer has been consumed (rejects trailing bytes).
    #[inline]
    pub fn finish(self) -> bool {
        self.pos == self.buf.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{public_ring_elt, splitmix64};

    #[test]
    fn signed_bit_width_and_byte_sizes() {
        assert_eq!(signed_bit_width(0), 1);
        assert_eq!(signed_bit_width(1), 2);
        assert_eq!(signed_bit_width(2), 3);
        assert_eq!(signed_bit_width(3), 3);
        assert_eq!(signed_bit_width(4), 4);
        assert_eq!(signed_bit_width(127), 8);
        assert_eq!(signed_bit_width(128), 9);
        assert_eq!(signed_bit_width(491_520), 20);
        assert_eq!(signed_bit_width(1_817_736), 22);
        assert_eq!(signed_bit_width(4_975_402), 24);
        assert_eq!(signed_bit_width(i64::MAX as u64), 64);

        // Exact byte-budget checks: 256 JL coords at 24 bits = 768 B; 241*64 z coords at 20 bits = 38_560 B.
        assert_eq!(signed_packed_bytes(256, 4_975_402), Some(768));
        assert_eq!(signed_packed_bytes(241 * 64, 491_520), Some(38_560));
        assert_eq!(signed_packed_bytes(1, (i64::MAX as u64) + 1), None);
    }

    #[test]
    fn codec_roundtrip_signed_and_ring_elements() {
        let caps: &[u64] = &[
            0,
            1,
            2,
            3,
            4,
            7,
            127,
            128,
            1_024,
            491_520,
            4_975_402,
            (1u64 << 31) - 1,
            (1u64 << 62) - 1,
            i64::MAX as u64,
        ];
        let mut st = 0x1122_3344_5566_7788u64;
        for &cap in caps {
            let cap_i64 = cap as i64;
            for &count in &[0usize, 1, 2, 3, 7, 8, 9, 15, 64, 256, 257] {
                let mut vals = Vec::with_capacity(count);
                for idx in 0..count {
                    let v = match idx {
                        0 => -cap_i64,
                        1 => cap_i64,
                        2 => 0,
                        _ if cap == 0 => 0,
                        _ => {
                            let span = (cap as u128) * 2 + 1;
                            let r = (splitmix64(&mut st) as u128) % span;
                            (r as i128 - cap as i128) as i64
                        }
                    };
                    vals.push(v);
                }
                let mut buf = Vec::new();
                pack_signed(&vals, cap, &mut buf);
                assert_eq!(buf.len(), signed_packed_bytes(count, cap).unwrap());
                let decoded = unpack_signed(&buf, count, cap).expect("valid packing must decode");
                assert_eq!(decoded, vals, "cap={cap} count={count}");
            }
        }

        // Field and Rq round-trips including boundaries 0, 1, P - 1.
        let fs = vec![F::ZERO, F::ONE, F(P - 1), F(123_456_789), F(P - 2)];
        let mut fbuf = Vec::new();
        pack_f_slice(&fs, &mut fbuf);
        assert_eq!(fbuf.len(), fs.len() * 8);
        assert_eq!(unpack_f_slice(&fbuf, fs.len()), Some(fs.clone()));

        let mut rqs: Vec<Rq> = (0..5).map(|i| public_ring_elt(0xABCD, 0, i)).collect();
        rqs[0].0[0] = F::ZERO;
        rqs[0].0[1] = F(P - 1);
        let mut rbuf = Vec::new();
        pack_rq_slice(&rqs, &mut rbuf);
        assert_eq!(rbuf.len(), rqs.len() * D * 8);
        let decoded_rqs = unpack_rq_slice(&rbuf, rqs.len()).expect("valid Rq slice must decode");
        assert!(decoded_rqs == rqs);

        // Combined sequential Decoder round-trip with strict EOF check.
        let mut combined = Vec::new();
        combined.push(0x2A);
        combined.extend_from_slice(&0x1234_5678u32.to_le_bytes());
        pack_f(F(P - 1), &mut combined);
        pack_rq_slice(&rqs, &mut combined);
        pack_signed(&[-491_520, 0, 491_520], 491_520, &mut combined);
        let mut dec = Decoder::new(&combined);
        assert_eq!(dec.read_u8(), Some(0x2A));
        assert_eq!(dec.read_u32(), Some(0x1234_5678));
        assert_eq!(dec.read_f(), Some(F(P - 1)));
        assert!(dec.read_rq_slice(rqs.len()).unwrap() == rqs);
        assert_eq!(dec.read_signed(3, 491_520), Some(vec![-491_520, 0, 491_520]));
        assert!(dec.finish());

        // Trailing byte fails Decoder::finish().
        combined.push(0);
        let mut dec2 = Decoder::new(&combined);
        assert_eq!(dec2.read_u8(), Some(0x2A));
        assert_eq!(dec2.read_u32(), Some(0x1234_5678));
        assert_eq!(dec2.read_f(), Some(F(P - 1)));
        assert!(dec2.read_rq_slice(rqs.len()).unwrap() == rqs);
        assert_eq!(dec2.read_signed(3, 491_520), Some(vec![-491_520, 0, 491_520]));
        assert!(!dec2.finish());
    }

    #[test]
    fn test_codec_canonical_rejection() {
        // 1. Non-canonical field limbs (>= P) rejected in unpack_f, unpack_f_slice, unpack_rq_slice.
        for bad_limb in [P, P + 1, P + 12_345, u64::MAX] {
            let bytes = bad_limb.to_le_bytes();
            assert_eq!(unpack_f(&bytes), None);
            assert_eq!(unpack_f_slice(&bytes, 1), None);

            let mut rq_bytes = vec![0u8; D * 8];
            rq_bytes[17 * 8..18 * 8].copy_from_slice(&bytes);
            assert!(unpack_rq_slice(&rq_bytes, 1).is_none());
        }

        // 2. Trailing bytes and truncated buffers rejected everywhere.
        let mut fbuf = Vec::new();
        pack_f(F(42), &mut fbuf);
        fbuf.push(0);
        assert_eq!(unpack_f(&fbuf), None);
        assert_eq!(unpack_f_slice(&fbuf, 1), None);
        assert_eq!(unpack_f(&fbuf[..7]), None);

        let rqs = vec![public_ring_elt(0x1234, 0, 0)];
        let mut rbuf = Vec::new();
        pack_rq_slice(&rqs, &mut rbuf);
        assert!(unpack_rq_slice(&rbuf[..rbuf.len() - 1], 1).is_none());
        rbuf.push(0);
        assert!(unpack_rq_slice(&rbuf, 1).is_none());

        // 3. Out-of-cap signed encodings rejected:
        //    For cap = 2 (B = 3, offset = 4): valid u are 2..=6; u in {0, 1, 7} map to {-4, -3, +3}.
        for bad_u in [0u8, 1, 7] {
            assert_eq!(unpack_signed(&[bad_u], 1, 2), None, "bad_u={bad_u} should fail");
        }
        //    For cap = 0 (B = 1, offset = 1): valid u is 1 (decodes to 0); u = 0 decodes to -1.
        assert_eq!(unpack_signed(&[1], 1, 0), Some(vec![0]));
        assert_eq!(unpack_signed(&[0], 1, 0), None);
        //    For cap = 491_520 (B = 20, offset = 524_288): u = 524_288 + 491_521 and 524_288 - 491_521 fail.
        for bad_x in [491_521i64, -491_521i64, -524_288i64] {
            let u = (bad_x + (1i64 << 19)) as u64;
            let raw = [(u & 0xff) as u8, ((u >> 8) & 0xff) as u8, ((u >> 16) & 0x0f) as u8];
            assert_eq!(unpack_signed(&raw, 1, 491_520), None, "bad_x={bad_x} should fail");
        }

        // 4. Non-zero unused high bits in the final byte rejected:
        //    3 values at cap = 2 (B = 3) use 9 bits -> 2 bytes, 7 unused high bits in byte 1.
        let mut sbuf = Vec::new();
        pack_signed(&[-2, 0, 2], 2, &mut sbuf);
        assert_eq!(sbuf.len(), 2);
        assert_eq!(unpack_signed(&sbuf, 3, 2), Some(vec![-2, 0, 2]));
        for unused_bit in 1..8 {
            let mut tampered = sbuf.clone();
            tampered[1] |= 1u8 << unused_bit;
            assert_eq!(
                unpack_signed(&tampered, 3, 2),
                None,
                "unused bit {unused_bit} must be rejected"
            );
        }

        // 5. Trailing byte and truncation rejected in unpack_signed (including empty count = 0).
        let mut extra = sbuf.clone();
        extra.push(0);
        assert_eq!(unpack_signed(&extra, 3, 2), None);
        assert_eq!(unpack_signed(&sbuf[..1], 3, 2), None);
        assert_eq!(unpack_signed(&[0], 0, 2), None);
        assert_eq!(unpack_signed(&[], 0, 2), Some(Vec::new()));
    }
}
