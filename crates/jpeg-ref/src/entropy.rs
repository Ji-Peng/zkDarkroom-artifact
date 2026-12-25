use std::sync::OnceLock;

use crate::error::JpegError;
use crate::parse::{
    DhtTable, ParsedJpeg, SofParams, SosParams, TableClass, ANNEX_K_AC_CHROMINANCE_BITS,
    ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS, ANNEX_K_AC_LUMINANCE_VALS,
    ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS, ANNEX_K_DC_LUMINANCE_BITS,
    ANNEX_K_DC_LUMINANCE_VALS,
};

/// Whether an entropy-coded token belongs to the DC or AC part of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Dc,
    Ac,
}

/// Complete record of one Huffman-coded symbol and its optional amplitude bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    /// 0-based MCU index in raster scan order.
    pub mcu_index: usize,
    /// 0-based block index within the MCU (`0..blocks_per_mcu`).
    pub block_index: usize,
    /// DC or AC symbol.
    pub kind: TokenKind,
    /// Right-aligned Huffman prefix code bits (lowest `code_len` bits are valid).
    pub code_bits: u16,
    /// Huffman prefix code length in bits (`1..=16`).
    pub code_len: u8,
    /// Decoded symbol byte: DC category `ssss` or AC `(run << 4) | size`.
    pub symbol: u8,
    /// Right-aligned raw amplitude bits read after the Huffman code.
    pub amplitude_bits: u16,
    /// Number of amplitude bits (`0..=11` for DC, `0..=10` for AC).
    pub amplitude_len: u8,
    /// 0-based absolute bit offset of the first bit of this token in the destuffed bitstream.
    pub bit_offset: usize,
}

impl Token {
    /// Total bit length of this token (`code_len + amplitude_len`).
    #[inline]
    pub fn total_bits(&self) -> usize {
        self.code_len as usize + self.amplitude_len as usize
    }
}

/// Output of ECS destuffing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DestuffedEcs {
    /// Destuffed entropy payload bytes (all restart intervals concatenated; each interval
    /// ends on a byte boundary).
    pub bytes: Vec<u8>,
    /// Number of `0xFF 0x00` stuffed zero bytes removed.
    pub stuffed_bytes: usize,
    /// Byte offsets in `bytes` where a restart marker (`RST0..RST7`) occurred, along with
    /// the marker code byte (`0xD0..=0xD7`).
    pub restart_markers: Vec<(usize, u8)>,
}

/// Decoded entropy-coded scan: destuffed stream metadata, quantized blocks, and tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedEntropy {
    pub destuffed: DestuffedEcs,
    /// Quantized coefficients in zig-zag order with DC prediction resolved,
    /// ordered sequentially by MCU then by block within each MCU.
    pub blocks: Vec<[i16; 64]>,
    /// Every coded DC and AC symbol in decode order.
    pub tokens: Vec<Token>,
}

/// Encoded destuffed bitstream produced by [`encode_tokens`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedBitstream {
    /// Destuffed bytes (with 1-bit padding at each restart boundary and at end of scan).
    pub bytes: Vec<u8>,
    /// Number of active coded bits (excluding byte-alignment padding bits).
    pub active_bits: usize,
    /// Byte offsets in `bytes` where restart markers should be inserted when restuffing.
    pub restart_byte_offsets: Vec<usize>,
}

/// Tables and scan layout needed to encode quantized blocks back into a destuffed bitstream.
#[derive(Debug, Clone)]
pub struct EncodeTables<'a> {
    pub sof: &'a SofParams,
    pub sos: &'a SosParams,
    pub dht_dc: &'a [Option<DhtTable>; 4],
    pub dht_ac: &'a [Option<DhtTable>; 4],
    pub restart_interval: u16,
}

impl<'a> EncodeTables<'a> {
    pub fn from_parsed(parsed: &'a ParsedJpeg) -> Self {
        Self {
            sof: &parsed.sof,
            sos: &parsed.sos,
            dht_dc: &parsed.dht_dc,
            dht_ac: &parsed.dht_ac,
            restart_interval: parsed.restart_interval,
        }
    }
}

/// Canonical Huffman decoding tables following ITU-T T.81 Annex C and Figure F.16.
/// Prefix bits resolved by one table lookup in [`HuffmanDecoder`].
const FAST_BITS: usize = 9;

#[derive(Debug, Clone)]
pub struct HuffmanDecoder {
    /// For each bit length `l` in `1..=16`, minimum code value (stored at index `l`).
    mincode: [i32; 17],
    /// For each bit length `l` in `1..=16`, maximum code value, or `-1` if no codes of length `l`.
    maxcode: [i32; 17],
    /// Starting index into `huffval` for codes of length `l`.
    valptr: [usize; 17],
    huffval: Vec<u8>,
    /// Decode of every 9-bit prefix whose code has at most 9 bits: `len << 8 | symbol`, or `0`
    /// where the bit-serial decode needs more bits.
    fast: Vec<u16>,
}

impl HuffmanDecoder {
    pub fn from_dht(table: &DhtTable) -> Result<Self, JpegError> {
        let mut mincode = [0i32; 17];
        let mut maxcode = [-1i32; 17];
        let mut valptr = [0usize; 17];

        let mut code: u32 = 0;
        let mut idx: usize = 0;
        for len in 1..=16usize {
            let count = table.bits[len - 1] as usize;
            if count > 0 {
                valptr[len] = idx;
                mincode[len] = code as i32;
                code += count as u32;
                if code >= (1u32 << len) {
                    return Err(JpegError::InvalidDht(format!(
                        "oversubscribed or all-ones Huffman tree at length {len}"
                    )));
                }
                maxcode[len] = (code - 1) as i32;
                idx += count;
            } else {
                maxcode[len] = -1;
            }
            code <<= 1;
        }

        if idx != table.huffval.len() {
            return Err(JpegError::InvalidDht(format!(
                "BITS sum {idx} does not match HUFFVAL length {}",
                table.huffval.len()
            )));
        }

        // Replay the bit-serial decode on every 9-bit prefix.
        let mut fast = vec![0u16; 1 << FAST_BITS];
        for (v, slot) in fast.iter_mut().enumerate() {
            for len in 1..=FAST_BITS {
                let code = (v >> (FAST_BITS - len)) as i32;
                if code <= maxcode[len] {
                    let offset = code - mincode[len];
                    if offset >= 0 {
                        if let Some(&sym) = table.huffval.get(valptr[len] + offset as usize) {
                            *slot = ((len as u16) << 8) | u16::from(sym);
                        }
                    }
                    break;
                }
            }
        }

        Ok(Self {
            mincode,
            maxcode,
            valptr,
            huffval: table.huffval.clone(),
            fast,
        })
    }

    /// Decode one symbol from `reader`, returning `(symbol, code_bits, code_len)`.
    #[inline]
    fn decode(&self, reader: &mut BitReader<'_>) -> Result<(u8, u16, u8), JpegError> {
        if let Some(p) = reader.peek16() {
            let e = self.fast[(p >> (16 - FAST_BITS)) as usize];
            if e != 0 {
                let len = (e >> 8) as u8;
                reader.skip(len);
                return Ok((e as u8, (p >> (16 - len)) as u16, len));
            }
        }
        let start_bit = reader.bit_offset();
        let mut code: i32 = 0;
        for len in 1..=16usize {
            let bit = reader.read_bit()?;
            code = (code << 1) | (bit as i32);
            if code <= self.maxcode[len] {
                let offset = (code - self.mincode[len]) as usize;
                let sym = self.huffval[self.valptr[len] + offset];
                return Ok((sym, code as u16, len as u8));
            }
        }
        Err(JpegError::HuffmanDecode {
            bit_offset: start_bit,
            detail: "no valid Huffman code matched within 16 bits".into(),
        })
    }
}

/// Canonical Huffman encoding lookup table: `symbol -> Some((code_bits, code_len))`.
#[derive(Debug, Clone)]
pub struct HuffmanEncoder {
    codes: [Option<(u16, u8)>; 256],
}

impl HuffmanEncoder {
    pub fn from_dht(table: &DhtTable) -> Result<Self, JpegError> {
        let mut codes = [None; 256];
        let mut code: u32 = 0;
        let mut idx: usize = 0;
        for len in 1..=16usize {
            let count = table.bits[len - 1] as usize;
            for _ in 0..count {
                if idx >= table.huffval.len() {
                    return Err(JpegError::InvalidDht("HUFFVAL shorter than BITS sum".into()));
                }
                if code >= (1u32 << len) - 1 {
                    return Err(JpegError::InvalidDht(format!(
                        "oversubscribed or all-ones Huffman tree at length {len}"
                    )));
                }
                let sym = table.huffval[idx];
                codes[sym as usize] = Some((code as u16, len as u8));
                code += 1;
                idx += 1;
            }
            code <<= 1;
        }
        if idx != table.huffval.len() {
            return Err(JpegError::InvalidDht(format!(
                "BITS sum {idx} does not match HUFFVAL length {}",
                table.huffval.len()
            )));
        }
        Ok(Self { codes })
    }

    #[inline]
    pub fn encode(&self, symbol: u8) -> Result<(u16, u8), JpegError> {
        self.codes[symbol as usize].ok_or_else(|| {
            JpegError::EncodeError(format!(
                "symbol 0x{symbol:02X} is not present in Huffman table"
            ))
        })
    }
}

/// Remove `0xFF 0x00` byte stuffing and record any embedded `RST0..RST7` markers from an ECS slice.
pub fn destuff_ecs(ecs: &[u8]) -> Result<DestuffedEcs, JpegError> {
    let mut bytes = Vec::with_capacity(ecs.len());
    let mut stuffed_bytes = 0usize;
    let mut restart_markers = Vec::new();
    let mut i = 0usize;

    while i < ecs.len() {
        let b = ecs[i];
        if b != 0xFF {
            bytes.push(b);
            i += 1;
            continue;
        }

        // Handle 0xFF: either 0xFF 0x00 (stuffed literal 0xFF) or [0xFF]+ 0xD0..0xD7 (RSTn).
        let ff_start = i;
        let mut j = i + 1;
        while j < ecs.len() && ecs[j] == 0xFF {
            j += 1;
        }
        if j >= ecs.len() {
            return Err(JpegError::UnexpectedEof("ECS marker escape"));
        }
        let next = ecs[j];
        if next == 0x00 {
            if j != ff_start + 1 {
                return Err(JpegError::InvalidMarker {
                    offset: ff_start,
                    detail: "multiple 0xFF fill bytes before 0x00 in ECS".into(),
                });
            }
            bytes.push(0xFF);
            stuffed_bytes += 1;
            i = j + 1;
        } else if (0xD0..=0xD7).contains(&next) {
            restart_markers.push((bytes.len(), next));
            i = j + 1;
        } else {
            return Err(JpegError::InvalidMarker {
                offset: ff_start,
                detail: format!("unexpected marker 0xFF{next:02X} inside ECS"),
            });
        }
    }

    Ok(DestuffedEcs {
        bytes,
        stuffed_bytes,
        restart_markers,
    })
}

/// Restuff a destuffed bitstream back into raw ECS bytes, inserting `0x00` after every `0xFF`
/// and inserting `0xFF 0xD0..0xD7` at each byte offset listed in `restart_byte_offsets`.
pub fn restuff_ecs(destuffed: &[u8], restart_byte_offsets: &[usize]) -> Vec<u8> {
    let mut out = Vec::with_capacity(destuffed.len() + destuffed.len() / 64 + restart_byte_offsets.len() * 2);
    let mut rst_idx = 0usize;

    for (pos, &b) in destuffed.iter().enumerate() {
        while rst_idx < restart_byte_offsets.len() && restart_byte_offsets[rst_idx] == pos {
            out.push(0xFF);
            out.push(0xD0 + ((rst_idx % 8) as u8));
            rst_idx += 1;
        }
        out.push(b);
        if b == 0xFF {
            out.push(0x00);
        }
    }

    while rst_idx < restart_byte_offsets.len() && restart_byte_offsets[rst_idx] == destuffed.len() {
        out.push(0xFF);
        out.push(0xD0 + ((rst_idx % 8) as u8));
        rst_idx += 1;
    }

    out
}

/// MSB-first bit reader over a destuffed byte slice with bounded interval end.
struct BitReader<'a> {
    data: &'a [u8],
    /// Current byte index into `data`.
    byte_pos: usize,
    /// Exclusive end byte index for the current restart interval.
    byte_end: usize,
    /// Number of valid bits currently held in the top bits of `buf` (or right-aligned).
    /// We keep `bit_in_byte` in `0..8` for absolute clarity and exact bit offsets.
    bit_in_byte: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], byte_end: usize) -> Self {
        Self {
            data,
            byte_pos: 0,
            byte_end,
            bit_in_byte: 0,
        }
    }

    #[inline]
    fn bit_offset(&self) -> usize {
        self.byte_pos * 8 + self.bit_in_byte as usize
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u8, JpegError> {
        if self.byte_pos >= self.byte_end {
            return Err(JpegError::HuffmanDecode {
                bit_offset: self.bit_offset(),
                detail: "unexpected end of entropy-coded bitstream".into(),
            });
        }
        let b = self.data[self.byte_pos];
        let shift = 7 - self.bit_in_byte;
        let bit = (b >> shift) & 1;
        self.bit_in_byte += 1;
        if self.bit_in_byte == 8 {
            self.bit_in_byte = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    /// The next 16 bits (most significant first) when the interval holds at least 24 more.
    #[inline]
    fn peek16(&self) -> Option<u32> {
        if self.byte_pos + 3 > self.byte_end {
            return None;
        }
        let d = &self.data[self.byte_pos..self.byte_pos + 3];
        let w = (u32::from(d[0]) << 16) | (u32::from(d[1]) << 8) | u32::from(d[2]);
        Some(((w << self.bit_in_byte) >> 8) & 0xFFFF)
    }

    /// Advance by `n <= 16` bits (only after [`Self::peek16`] returned them).
    #[inline]
    fn skip(&mut self, n: u8) {
        let t = self.bit_in_byte as usize + n as usize;
        self.byte_pos += t / 8;
        self.bit_in_byte = (t % 8) as u8;
    }

    #[inline]
    fn read_bits(&mut self, count: u8) -> Result<u16, JpegError> {
        if count == 0 {
            return Ok(0);
        }
        if count <= 16 {
            if let Some(p) = self.peek16() {
                self.skip(count);
                return Ok((p >> (16 - count)) as u16);
            }
        }
        self.read_bits_serial(count)
    }

    /// [`Self::read_bits`] one byte fragment at a time (near the end of an interval).
    #[inline]
    fn read_bits_serial(&mut self, count: u8) -> Result<u16, JpegError> {
        let mut val: u16 = 0;
        let mut remaining = count;
        while remaining > 0 {
            if self.byte_pos >= self.byte_end {
                return Err(JpegError::HuffmanDecode {
                    bit_offset: self.bit_offset(),
                    detail: "unexpected end of bitstream while reading amplitude bits".into(),
                });
            }
            let avail = 8 - self.bit_in_byte;
            let take = remaining.min(avail);
            let byte = self.data[self.byte_pos];
            let shift = avail - take;
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = (byte >> shift) & mask;
            val = (val << take) | (chunk as u16);
            self.bit_in_byte += take;
            if self.bit_in_byte == 8 {
                self.bit_in_byte = 0;
                self.byte_pos += 1;
            }
            remaining -= take;
        }
        Ok(val)
    }

    /// Advance past any remaining padding bits in the current partial byte to reach the
    /// start of the next restart interval.
    fn align_to_interval_end(&mut self, next_byte_end: usize) {
        if self.bit_in_byte != 0 {
            self.bit_in_byte = 0;
            self.byte_pos += 1;
        }
        self.byte_pos = self.byte_end;
        self.byte_end = next_byte_end;
    }
}

/// MSB-first bit writer producing a destuffed byte vector with 1-bit byte-boundary padding.
struct BitWriter {
    bytes: Vec<u8>,
    cur_byte: u8,
    bits_in_cur: u8,
    active_bits: usize,
}

impl BitWriter {
    fn with_capacity(cap_bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap_bytes),
            cur_byte: 0,
            bits_in_cur: 0,
            active_bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, value: u16, count: u8) {
        if count == 0 {
            return;
        }
        self.active_bits += count as usize;
        let mut remaining = count;
        while remaining > 0 {
            let space = 8 - self.bits_in_cur;
            let take = remaining.min(space);
            let shift = remaining - take;
            let mask = ((1u32 << take) - 1) as u16;
            let chunk = ((value >> shift) & mask) as u8;
            self.cur_byte = if take == 8 {
                chunk
            } else {
                (self.cur_byte << take) | chunk
            };
            self.bits_in_cur += take;
            if self.bits_in_cur == 8 {
                self.bytes.push(self.cur_byte);
                self.cur_byte = 0;
                self.bits_in_cur = 0;
            }
            remaining -= take;
        }
    }

    /// Pad any incomplete trailing byte with `1`-bits per ITU-T T.81 Section F.1.2.3.
    fn pad_ones_to_byte(&mut self) {
        if self.bits_in_cur > 0 {
            let pad = 8 - self.bits_in_cur;
            let ones = ((1u16 << pad) - 1) as u8;
            self.cur_byte = (self.cur_byte << pad) | ones;
            self.bytes.push(self.cur_byte);
            self.cur_byte = 0;
            self.bits_in_cur = 0;
        }
    }
}

/// ITU-T T.81 Figure F.12 `EXTEND`: convert `(amplitude_bits, nbits)` to signed coefficient/diff.
///
/// Exact integer semantics:
/// - `nbits == 0` -> `0`
/// - `bits < 2^(nbits - 1)` -> `bits - (2^nbits - 1)` (negative)
/// - `bits >= 2^(nbits - 1)` -> `bits` (positive)
#[inline]
pub fn extend_amplitude(bits: u16, nbits: u8) -> i16 {
    if nbits == 0 {
        return 0;
    }
    let threshold = 1u16 << (nbits - 1);
    if bits < threshold {
        let offset = (1i32 << nbits) - 1;
        (bits as i32 - offset) as i16
    } else {
        bits as i16
    }
}

/// Inverse of [`extend_amplitude`]: returns `(nbits, amplitude_bits)`.
#[inline]
pub fn encode_amplitude(value: i16) -> (u8, u16) {
    if value == 0 {
        return (0, 0);
    }
    let abs_val = value.unsigned_abs();
    let nbits = (16 - abs_val.leading_zeros()) as u8;
    let bits = if value > 0 {
        value as u16
    } else {
        let offset = (1i32 << nbits) - 1;
        (value as i32 + offset) as u16
    };
    (nbits, bits)
}

/// Destuff and Huffman-decode the entropy-coded segment of `parsed` from the raw JPEG bytes.
pub fn decode_ecs(file_bytes: &[u8], parsed: &ParsedJpeg) -> Result<DecodedEntropy, JpegError> {
    decode_ecs_inner(file_bytes, parsed, true)
}

/// [`decode_ecs`] without the token list (`tokens` is empty): the same blocks and the same
/// accept/reject decisions.
pub fn decode_ecs_blocks(file_bytes: &[u8], parsed: &ParsedJpeg) -> Result<DecodedEntropy, JpegError> {
    decode_ecs_inner(file_bytes, parsed, false)
}

/// Cached canonical Annex K Huffman decoders (`dc[0..2]`, `ac[0..2]`).
struct AnnexKDecoders {
    dc: [HuffmanDecoder; 2],
    ac: [HuffmanDecoder; 2],
}

fn annex_k_decoders() -> &'static AnnexKDecoders {
    static DEC: OnceLock<AnnexKDecoders> = OnceLock::new();
    DEC.get_or_init(|| {
        let make = |class: TableClass, id: u8, bits: [u8; 16], vals: &[u8]| {
            let tbl = DhtTable {
                class,
                id,
                bits,
                huffval: vals.to_vec(),
                is_annex_k_default: true,
            };
            HuffmanDecoder::from_dht(&tbl).expect("Annex K DHT table is valid")
        };
        AnnexKDecoders {
            dc: [
                make(TableClass::Dc, 0, ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS),
                make(TableClass::Dc, 1, ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS),
            ],
            ac: [
                make(TableClass::Ac, 0, ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS),
                make(TableClass::Ac, 1, ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS),
            ],
        }
    })
}

/// Streaming MSB-first bit reader over a raw canonical entropy-coded segment.
///
/// Destuffs `0xFF 0x00` escapes on the fly and rejects any embedded marker (including `RSTn`),
/// multiple `0xFF` fill bytes, or trailing `0xFF`.
struct CanonicalBitReader<'a> {
    ecs: &'a [u8],
    pos: usize,
    /// MSB-aligned bit buffer; the top `nbits` bits are valid and the low `64 - nbits` bits are 0.
    buf: u64,
    nbits: u8,
}

impl<'a> CanonicalBitReader<'a> {
    #[inline]
    fn new(ecs: &'a [u8]) -> Self {
        Self { ecs, pos: 0, buf: 0, nbits: 0 }
    }

    #[inline(always)]
    fn refill(&mut self) -> Result<(), JpegError> {
        // Fast path: when >= 8 bytes remain and none is `0xFF`, pull up to `(64 - nbits) / 8`
        // whole bytes in a single unaligned big-endian load.
        if self.nbits <= 56 && self.pos + 8 <= self.ecs.len() {
            let word = u64::from_be_bytes(self.ecs[self.pos..self.pos + 8].try_into().unwrap());
            let inv = !word;
            if (inv.wrapping_sub(0x0101_0101_0101_0101) & !inv & 0x8080_8080_8080_8080) == 0 {
                let add_bytes = usize::from((64 - self.nbits) >> 3);
                let add_bits = (add_bytes as u32) * 8;
                if add_bits == 64 {
                    self.buf = word;
                    self.nbits = 64;
                } else {
                    let masked = word & (!0u64 << (64 - add_bits));
                    self.buf |= masked >> self.nbits;
                    self.nbits += add_bits as u8;
                }
                self.pos += add_bytes;
                return Ok(());
            }
        }
        self.refill_slow()
    }

    #[cold]
    fn refill_slow(&mut self) -> Result<(), JpegError> {
        while self.nbits <= 56 && self.pos < self.ecs.len() {
            let b = self.ecs[self.pos];
            if b == 0xFF {
                if self.pos + 1 >= self.ecs.len() {
                    return Err(JpegError::UnexpectedEof("ECS marker escape"));
                }
                let next = self.ecs[self.pos + 1];
                if next != 0x00 {
                    return Err(JpegError::InvalidMarker {
                        offset: self.pos,
                        detail: format!("unexpected marker 0xFF{next:02X} inside canonical ECS"),
                    });
                }
                self.pos += 2;
            } else {
                self.pos += 1;
            }
            self.buf |= u64::from(b) << (56 - self.nbits);
            self.nbits += 8;
        }
        Ok(())
    }

    #[inline(always)]
    fn decode_symbol(&mut self, dec: &HuffmanDecoder) -> Result<u8, JpegError> {
        if self.nbits < 16 {
            self.refill()?;
        }
        if self.nbits >= FAST_BITS as u8 {
            let e = dec.fast[(self.buf >> (64 - FAST_BITS)) as usize];
            if e != 0 {
                let len = (e >> 8) as u8;
                self.buf <<= len;
                self.nbits -= len;
                return Ok(e as u8);
            }
            if self.nbits >= 16 {
                let top16 = (self.buf >> 48) as u32;
                for len in (FAST_BITS + 1)..=16usize {
                    let code = (top16 >> (16 - len)) as i32;
                    if code <= dec.maxcode[len] {
                        let offset = (code - dec.mincode[len]) as usize;
                        let sym = dec.huffval[dec.valptr[len] + offset];
                        self.buf <<= len;
                        self.nbits -= len as u8;
                        return Ok(sym);
                    }
                }
                return Err(JpegError::HuffmanDecode {
                    bit_offset: self.pos * 8,
                    detail: "no valid Huffman code matched within 16 bits".into(),
                });
            }
        }
        self.decode_symbol_tail(dec)
    }

    #[cold]
    fn decode_symbol_tail(&mut self, dec: &HuffmanDecoder) -> Result<u8, JpegError> {
        let mut code: i32 = 0;
        for len in 1..=16usize {
            if self.nbits == 0 {
                return Err(JpegError::HuffmanDecode {
                    bit_offset: self.pos * 8,
                    detail: "unexpected end of entropy-coded bitstream".into(),
                });
            }
            let bit = (self.buf >> 63) as i32;
            self.buf <<= 1;
            self.nbits -= 1;
            code = (code << 1) | bit;
            if code <= dec.maxcode[len] {
                let offset = (code - dec.mincode[len]) as usize;
                let sym = dec.huffval[dec.valptr[len] + offset];
                return Ok(sym);
            }
        }
        Err(JpegError::HuffmanDecode {
            bit_offset: self.pos * 8,
            detail: "no valid Huffman code matched within 16 bits".into(),
        })
    }

    #[inline(always)]
    fn read_bits(&mut self, count: u8) -> Result<u16, JpegError> {
        debug_assert!((1..=11).contains(&count));
        if self.nbits < count {
            self.refill()?;
            if self.nbits < count {
                return Err(JpegError::HuffmanDecode {
                    bit_offset: self.pos * 8,
                    detail: "unexpected end of bitstream while reading amplitude bits".into(),
                });
            }
        }
        let val = (self.buf >> (64 - count)) as u16;
        self.buf <<= count;
        self.nbits -= count;
        Ok(val)
    }

    fn finish_canonical(&self) -> Result<(), JpegError> {
        if self.pos != self.ecs.len() || self.nbits >= 8 {
            return Err(JpegError::HuffmanDecode {
                bit_offset: self.pos * 8,
                detail: "non-canonical trailing bytes in entropy-coded segment".into(),
            });
        }
        if self.nbits > 0 {
            let expected = (1u64 << self.nbits) - 1;
            if (self.buf >> (64 - self.nbits)) != expected {
                return Err(JpegError::HuffmanDecode {
                    bit_offset: self.pos * 8,
                    detail: "non-canonical zero bit in byte-alignment padding".into(),
                });
            }
        }
        Ok(())
    }
}

/// Compact zig-zag to natural row-major frequency map fitting in a single cache line.
const ZIGZAG_TO_NATURAL_U8: [u8; 64] = {
    let mut out = [0u8; 64];
    let mut z = 0usize;
    while z < 64 {
        out[z] = crate::idct::ZIGZAG_TO_NATURAL[z] as u8;
        z += 1;
    }
    out
};

/// Error returned by [`decode_canonical_annex_k_ecs_natural`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CanonicalNaturalError {
    /// Bitstream, Huffman, or canonical-format violation.
    Jpeg(JpegError),
    /// Resolved DC coefficient fell outside the requested inclusive range.
    DcOutOfRange {
        /// 0-based block index in MCU scan order.
        block_index: usize,
        /// Resolved DC coefficient value.
        value: i16,
    },
}

/// Stream-decode a raw canonical 4:2:0 Annex K entropy-coded segment (no restart markers)
/// directly into natural row-major `8x8` blocks while verifying canonical encoding and DC bounds
/// in a single pass.
///
/// Enforces all canonical rules of [`decode_canonical_annex_k_ecs`] plus `dc_min <= dc <= dc_max`
/// on every resolved DC coefficient. Because baseline AC magnitude size is bounded to `<= 10`,
/// every decoded AC coefficient is guaranteed to lie in `[-1023, 1023]`.
pub fn decode_canonical_annex_k_ecs_natural(
    ecs: &[u8],
    mcu_count: usize,
    dc_min: i16,
    dc_max: i16,
) -> Result<Vec<[i16; 64]>, CanonicalNaturalError> {
    let decoders = annex_k_decoders();
    let total_blocks = mcu_count
        .checked_mul(6)
        .ok_or_else(|| CanonicalNaturalError::Jpeg(JpegError::UnsupportedScan("block count overflow".into())))?;
    let cap_blocks = total_blocks.min(ecs.len().saturating_mul(4));
    let mut blocks = Vec::with_capacity(cap_blocks);

    let mut reader = CanonicalBitReader::new(ecs);
    let mut dc_pred = [0i16; 3];
    // 4:2:0 MCU block schedule: (component index, Huffman table id).
    const PLAN: [(usize, usize); 6] = [(0, 0), (0, 0), (0, 0), (0, 0), (1, 1), (2, 1)];

    for mcu in 0..mcu_count {
        let mcu_base = mcu * 6;
        for (b_in_mcu, &(comp, tbl)) in PLAN.iter().enumerate() {
            let mut coeffs = [0i16; 64];

            // DC coefficient (natural and zig-zag index 0).
            let ssss = reader.decode_symbol(&decoders.dc[tbl]).map_err(CanonicalNaturalError::Jpeg)?;
            if ssss > 11 {
                return Err(CanonicalNaturalError::Jpeg(JpegError::HuffmanDecode {
                    bit_offset: reader.pos * 8,
                    detail: format!("DC category {ssss} exceeds 8-bit baseline maximum 11"),
                }));
            }
            let diff = if ssss == 0 {
                0
            } else {
                extend_amplitude(
                    reader.read_bits(ssss).map_err(CanonicalNaturalError::Jpeg)?,
                    ssss,
                )
            };
            let dc_val = dc_pred[comp].wrapping_add(diff);
            if dc_val < dc_min || dc_val > dc_max {
                return Err(CanonicalNaturalError::DcOutOfRange {
                    block_index: mcu_base + b_in_mcu,
                    value: dc_val,
                });
            }
            dc_pred[comp] = dc_val;
            coeffs[0] = dc_val;

            // AC coefficients (zig-zag indices 1..64 written directly to natural indices).
            let ac_dec = &decoders.ac[tbl];
            let mut k = 1usize;
            let mut pending_zrl = false;
            while k < 64 {
                let rs = reader.decode_symbol(ac_dec).map_err(CanonicalNaturalError::Jpeg)?;
                let size = rs & 0x0F;
                if size == 0 {
                    if rs == 0x00 {
                        if pending_zrl {
                            return Err(CanonicalNaturalError::Jpeg(JpegError::HuffmanDecode {
                                bit_offset: reader.pos * 8,
                                detail: "non-canonical ZRL before EOB".into(),
                            }));
                        }
                        break;
                    } else if rs == 0xF0 {
                        pending_zrl = true;
                        k += 16;
                        if k >= 64 {
                            return Err(CanonicalNaturalError::Jpeg(JpegError::HuffmanDecode {
                                bit_offset: reader.pos * 8,
                                detail: format!("non-canonical trailing ZRL or overflow (k={k})"),
                            }));
                        }
                    } else {
                        return Err(CanonicalNaturalError::Jpeg(JpegError::HuffmanDecode {
                            bit_offset: reader.pos * 8,
                            detail: format!("invalid baseline AC symbol 0x{rs:02X}"),
                        }));
                    }
                } else {
                    if size > 10 {
                        return Err(CanonicalNaturalError::Jpeg(JpegError::HuffmanDecode {
                            bit_offset: reader.pos * 8,
                            detail: format!("AC magnitude size {size} exceeds 8-bit baseline maximum 10"),
                        }));
                    }
                    let ac_amp = reader.read_bits(size).map_err(CanonicalNaturalError::Jpeg)?;
                    k += (rs >> 4) as usize;
                    if k >= 64 {
                        return Err(CanonicalNaturalError::Jpeg(JpegError::HuffmanDecode {
                            bit_offset: reader.pos * 8,
                            detail: format!("AC run overflows 8x8 block (k={k})"),
                        }));
                    }
                    let ac_val = extend_amplitude(ac_amp, size);
                    debug_assert!(ac_val.unsigned_abs() <= 1023);
                    coeffs[usize::from(ZIGZAG_TO_NATURAL_U8[k])] = ac_val;
                    pending_zrl = false;
                    k += 1;
                }
            }

            blocks.push(coeffs);
        }
    }

    reader.finish_canonical().map_err(CanonicalNaturalError::Jpeg)?;
    Ok(blocks)
}

/// Stream-decode a raw canonical 4:2:0 Annex K entropy-coded segment (no restart markers)
/// directly into zig-zag blocks while verifying canonical encoding in a single pass.
///
/// Enforces:
/// - only `0xFF 0x00` byte stuffing inside `ecs` (no restart markers, fill bytes, or trailing `0xFF`);
/// - ITU-T T.81 Annex K Huffman tables (`DC0/AC0` for luma, `DC1/AC1` for chroma);
/// - baseline DC category `<= 11` and AC size `<= 10`;
/// - no non-canonical trailing `ZRL` (`0xF0`) before `EOB` (`0x00`) or at block end `k == 64`;
/// - zero extra trailing bytes and exact `1`-bit padding to the final byte boundary.
pub fn decode_canonical_annex_k_ecs(
    ecs: &[u8],
    mcu_count: usize,
) -> Result<Vec<[i16; 64]>, JpegError> {
    let decoders = annex_k_decoders();
    let total_blocks = mcu_count
        .checked_mul(6)
        .ok_or_else(|| JpegError::UnsupportedScan("block count overflow".into()))?;
    let cap_blocks = total_blocks.min(ecs.len().saturating_mul(4));
    let mut blocks = Vec::with_capacity(cap_blocks);

    let mut reader = CanonicalBitReader::new(ecs);
    let mut dc_pred = [0i16; 3];
    // 4:2:0 MCU block schedule: (component index, Huffman table id).
    const PLAN: [(usize, usize); 6] = [(0, 0), (0, 0), (0, 0), (0, 0), (1, 1), (2, 1)];

    for _ in 0..mcu_count {
        for &(comp, tbl) in &PLAN {
            let mut coeffs = [0i16; 64];

            // DC coefficient (zig-zag index 0).
            let ssss = reader.decode_symbol(&decoders.dc[tbl])?;
            if ssss > 11 {
                return Err(JpegError::HuffmanDecode {
                    bit_offset: reader.pos * 8,
                    detail: format!("DC category {ssss} exceeds 8-bit baseline maximum 11"),
                });
            }
            let diff = if ssss == 0 {
                0
            } else {
                extend_amplitude(reader.read_bits(ssss)?, ssss)
            };
            let dc_val = dc_pred[comp].wrapping_add(diff);
            dc_pred[comp] = dc_val;
            coeffs[0] = dc_val;

            // AC coefficients (zig-zag indices 1..64).
            let ac_dec = &decoders.ac[tbl];
            let mut k = 1usize;
            let mut pending_zrl = false;
            while k < 64 {
                let rs = reader.decode_symbol(ac_dec)?;
                let size = rs & 0x0F;
                if size == 0 {
                    if rs == 0x00 {
                        if pending_zrl {
                            return Err(JpegError::HuffmanDecode {
                                bit_offset: reader.pos * 8,
                                detail: "non-canonical ZRL before EOB".into(),
                            });
                        }
                        break;
                    } else if rs == 0xF0 {
                        pending_zrl = true;
                        k += 16;
                        if k >= 64 {
                            return Err(JpegError::HuffmanDecode {
                                bit_offset: reader.pos * 8,
                                detail: format!("non-canonical trailing ZRL or overflow (k={k})"),
                            });
                        }
                    } else {
                        return Err(JpegError::HuffmanDecode {
                            bit_offset: reader.pos * 8,
                            detail: format!("invalid baseline AC symbol 0x{rs:02X}"),
                        });
                    }
                } else {
                    if size > 10 {
                        return Err(JpegError::HuffmanDecode {
                            bit_offset: reader.pos * 8,
                            detail: format!("AC magnitude size {size} exceeds 8-bit baseline maximum 10"),
                        });
                    }
                    let ac_amp = reader.read_bits(size)?;
                    k += (rs >> 4) as usize;
                    if k >= 64 {
                        return Err(JpegError::HuffmanDecode {
                            bit_offset: reader.pos * 8,
                            detail: format!("AC run overflows 8x8 block (k={k})"),
                        });
                    }
                    coeffs[k] = extend_amplitude(ac_amp, size);
                    pending_zrl = false;
                    k += 1;
                }
            }

            blocks.push(coeffs);
        }
    }

    reader.finish_canonical()?;
    Ok(blocks)
}

fn decode_ecs_inner(file_bytes: &[u8], parsed: &ParsedJpeg, record: bool) -> Result<DecodedEntropy, JpegError> {
    let ecs = &file_bytes[parsed.ecs_range.clone()];
    let destuffed = destuff_ecs(ecs)?;

    // Build canonical decoders for all referenced DC/AC Huffman tables.
    let mut dc_decoders: [Option<HuffmanDecoder>; 4] = [None, None, None, None];
    let mut ac_decoders: [Option<HuffmanDecoder>; 4] = [None, None, None, None];
    for i in 0..4 {
        if let Some(ref t) = parsed.dht_dc[i] {
            dc_decoders[i] = Some(HuffmanDecoder::from_dht(t)?);
        }
        if let Some(ref t) = parsed.dht_ac[i] {
            ac_decoders[i] = Some(HuffmanDecoder::from_dht(t)?);
        }
    }

    let sof = &parsed.sof;
    let sos = &parsed.sos;
    let ri = parsed.restart_interval as usize;

    // Validate expected restart marker count and sequence.
    let expected_restarts = if ri > 0 && sof.mcu_count > ri {
        (sof.mcu_count - 1) / ri
    } else {
        0
    };
    if ri > 0 && destuffed.restart_markers.len() < expected_restarts {
        let idx = destuffed.restart_markers.len();
        return Err(JpegError::RestartMarkerMismatch {
            expected: 0xD0 + ((idx % 8) as u8),
            found: None,
            byte_offset: destuffed.bytes.len(),
        });
    }
    for (idx, &(byte_off, marker)) in destuffed.restart_markers.iter().enumerate() {
        let expected = 0xD0 + ((idx % 8) as u8);
        if marker != expected {
            return Err(JpegError::RestartMarkerMismatch {
                expected,
                found: Some(marker),
                byte_offset: byte_off,
            });
        }
    }

    // Precompute per-block component metadata within one MCU.
    struct McuBlockPlan {
        sos_comp_idx: usize,
        dc_table_id: usize,
        ac_table_id: usize,
    }
    let mut mcu_plan = Vec::with_capacity(sof.blocks_per_mcu);
    for (sos_idx, sc) in sos.components.iter().enumerate() {
        let fc = &sof.components[sc.sof_index];
        let count = (fc.h_sampling as usize) * (fc.v_sampling as usize);
        for _ in 0..count {
            mcu_plan.push(McuBlockPlan {
                sos_comp_idx: sos_idx,
                dc_table_id: sc.dc_table_id as usize,
                ac_table_id: sc.ac_table_id as usize,
            });
        }
    }

    let total_blocks = sof
        .mcu_count
        .checked_mul(sof.blocks_per_mcu)
        .ok_or_else(|| JpegError::UnsupportedScan("block count overflow".into()))?;
    // Every baseline block requires at least 2 bits (DC code + AC EOB), so a valid stream
    // holds at most 4 blocks per destuffed byte; cap upfront capacity accordingly.
    let cap_blocks = total_blocks.min(destuffed.bytes.len().saturating_mul(4));
    let mut blocks = Vec::with_capacity(cap_blocks);
    // Rough heuristic: ~10 tokens per block on average, capped by stream bit count.
    let mut tokens = Vec::with_capacity(if record {
        cap_blocks
            .saturating_mul(10)
            .min(destuffed.bytes.len().saturating_mul(8))
    } else {
        0
    });

    let first_end = if expected_restarts > 0 {
        destuffed.restart_markers[0].0
    } else {
        destuffed.bytes.len()
    };
    let mut reader = BitReader::new(&destuffed.bytes, first_end);
    let mut dc_pred = vec![0i16; sos.components.len()];
    let mut restart_idx = 0usize;

    for mcu_index in 0..sof.mcu_count {
        if ri > 0 && mcu_index > 0 && mcu_index % ri == 0 {
            // Advance across the restart marker boundary and reset DC predictors.
            restart_idx += 1;
            let next_end = if restart_idx < destuffed.restart_markers.len() {
                destuffed.restart_markers[restart_idx].0
            } else {
                destuffed.bytes.len()
            };
            reader.align_to_interval_end(next_end);
            dc_pred.fill(0);
        }

        for (block_index, plan) in mcu_plan.iter().enumerate() {
            let mut coeffs = [0i16; 64];

            // --- DC coefficient (zig-zag index 0) ---
            let dc_dec = dc_decoders[plan.dc_table_id].as_ref().ok_or(JpegError::MissingTable {
                kind: "DC DHT",
                id: plan.dc_table_id as u8,
            })?;
            let dc_bit_offset = reader.bit_offset();
            let (ssss, dc_code, dc_len) = dc_dec.decode(&mut reader)?;
            if ssss > 11 {
                return Err(JpegError::HuffmanDecode {
                    bit_offset: dc_bit_offset,
                    detail: format!("DC category {ssss} exceeds 8-bit baseline maximum 11"),
                });
            }
            let dc_amp_bits = reader.read_bits(ssss)?;
            let diff = extend_amplitude(dc_amp_bits, ssss);
            let dc_val = dc_pred[plan.sos_comp_idx].wrapping_add(diff);
            dc_pred[plan.sos_comp_idx] = dc_val;
            coeffs[0] = dc_val;

            if record {
                tokens.push(Token {
                    mcu_index,
                    block_index,
                    kind: TokenKind::Dc,
                    code_bits: dc_code,
                    code_len: dc_len,
                    symbol: ssss,
                    amplitude_bits: dc_amp_bits,
                    amplitude_len: ssss,
                    bit_offset: dc_bit_offset,
                });
            }

            // --- AC coefficients (zig-zag indices 1..64) ---
            let ac_dec = ac_decoders[plan.ac_table_id].as_ref().ok_or(JpegError::MissingTable {
                kind: "AC DHT",
                id: plan.ac_table_id as u8,
            })?;
            let mut k = 1usize;
            while k < 64 {
                let ac_bit_offset = reader.bit_offset();
                let (rs, ac_code, ac_len) = ac_dec.decode(&mut reader)?;
                let run = rs >> 4;
                let size = rs & 0x0F;

                if size == 0 {
                    if record {
                        tokens.push(Token {
                            mcu_index,
                            block_index,
                            kind: TokenKind::Ac,
                            code_bits: ac_code,
                            code_len: ac_len,
                            symbol: rs,
                            amplitude_bits: 0,
                            amplitude_len: 0,
                            bit_offset: ac_bit_offset,
                        });
                    }
                    if run == 0 {
                        // EOB: remaining AC coefficients in this block are zero.
                        break;
                    } else if run == 15 {
                        // ZRL: 16 consecutive zero coefficients.
                        k += 16;
                        if k > 64 {
                            return Err(JpegError::HuffmanDecode {
                                bit_offset: ac_bit_offset,
                                detail: format!("ZRL overflows 8x8 block (k={k})"),
                            });
                        }
                    } else {
                        return Err(JpegError::HuffmanDecode {
                            bit_offset: ac_bit_offset,
                            detail: format!(
                                "invalid baseline AC symbol 0x{rs:02X} (run={run}, size=0)"
                            ),
                        });
                    }
                } else {
                    if size > 10 {
                        return Err(JpegError::HuffmanDecode {
                            bit_offset: ac_bit_offset,
                            detail: format!("AC magnitude size {size} exceeds 8-bit baseline maximum 10"),
                        });
                    }
                    let ac_amp_bits = reader.read_bits(size)?;
                    if record {
                        tokens.push(Token {
                            mcu_index,
                            block_index,
                            kind: TokenKind::Ac,
                            code_bits: ac_code,
                            code_len: ac_len,
                            symbol: rs,
                            amplitude_bits: ac_amp_bits,
                            amplitude_len: size,
                            bit_offset: ac_bit_offset,
                        });
                    }
                    k += run as usize;
                    if k >= 64 {
                        return Err(JpegError::HuffmanDecode {
                            bit_offset: ac_bit_offset,
                            detail: format!("AC run overflows 8x8 block (k={k})"),
                        });
                    }
                    coeffs[k] = extend_amplitude(ac_amp_bits, size);
                    k += 1;
                }
            }

            blocks.push(coeffs);
        }
    }

    Ok(DecodedEntropy {
        destuffed,
        blocks,
        tokens,
    })
}

/// Inverse of entropy decoding: re-encode quantized zig-zag blocks (with resolved DC values)
/// into a destuffed bitstream with 1-bit byte-boundary padding at each restart interval and end.
pub fn encode_tokens(
    coefficients: &[[i16; 64]],
    tables: &EncodeTables<'_>,
) -> Result<EncodedBitstream, JpegError> {
    let expected_blocks = tables.sof.mcu_count * tables.sof.blocks_per_mcu;
    if coefficients.len() != expected_blocks {
        return Err(JpegError::EncodeError(format!(
            "expected {expected_blocks} blocks, got {}",
            coefficients.len()
        )));
    }

    let mut dc_encoders: [Option<HuffmanEncoder>; 4] = [None, None, None, None];
    let mut ac_encoders: [Option<HuffmanEncoder>; 4] = [None, None, None, None];
    for i in 0..4 {
        if let Some(ref t) = tables.dht_dc[i] {
            dc_encoders[i] = Some(HuffmanEncoder::from_dht(t)?);
        }
        if let Some(ref t) = tables.dht_ac[i] {
            ac_encoders[i] = Some(HuffmanEncoder::from_dht(t)?);
        }
    }

    struct McuBlockPlan {
        sos_comp_idx: usize,
        dc_table_id: usize,
        ac_table_id: usize,
    }
    let mut mcu_plan = Vec::with_capacity(tables.sof.blocks_per_mcu);
    for (sos_idx, sc) in tables.sos.components.iter().enumerate() {
        let fc = &tables.sof.components[sc.sof_index];
        let count = (fc.h_sampling as usize) * (fc.v_sampling as usize);
        for _ in 0..count {
            mcu_plan.push(McuBlockPlan {
                sos_comp_idx: sos_idx,
                dc_table_id: sc.dc_table_id as usize,
                ac_table_id: sc.ac_table_id as usize,
            });
        }
    }

    let ri = tables.restart_interval as usize;
    let mut writer = BitWriter::with_capacity(expected_blocks * 8);
    let mut dc_pred = vec![0i16; tables.sos.components.len()];
    let mut restart_byte_offsets = Vec::new();
    let mut block_cursor = 0usize;

    for mcu_index in 0..tables.sof.mcu_count {
        for plan in &mcu_plan {
            let coeffs = &coefficients[block_cursor];
            block_cursor += 1;

            // --- DC coefficient ---
            let dc_enc = dc_encoders[plan.dc_table_id]
                .as_ref()
                .ok_or(JpegError::MissingTable {
                    kind: "DC DHT",
                    id: plan.dc_table_id as u8,
                })?;
            let diff = coeffs[0].wrapping_sub(dc_pred[plan.sos_comp_idx]);
            dc_pred[plan.sos_comp_idx] = coeffs[0];
            let (ssss, dc_amp_bits) = encode_amplitude(diff);
            let (dc_code, dc_len) = dc_enc.encode(ssss)?;
            writer.write_bits(dc_code, dc_len);
            writer.write_bits(dc_amp_bits, ssss);

            // --- AC coefficients ---
            let ac_enc = ac_encoders[plan.ac_table_id]
                .as_ref()
                .ok_or(JpegError::MissingTable {
                    kind: "AC DHT",
                    id: plan.ac_table_id as u8,
                })?;
            let mut zero_run: u8 = 0;
            for &c in &coeffs[1..64] {
                if c == 0 {
                    zero_run += 1;
                } else {
                    while zero_run >= 16 {
                        let (zrl_code, zrl_len) = ac_enc.encode(0xF0)?;
                        writer.write_bits(zrl_code, zrl_len);
                        zero_run -= 16;
                    }
                    let (size, amp_bits) = encode_amplitude(c);
                    let rs = (zero_run << 4) | size;
                    let (ac_code, ac_len) = ac_enc.encode(rs)?;
                    writer.write_bits(ac_code, ac_len);
                    writer.write_bits(amp_bits, size);
                    zero_run = 0;
                }
            }
            if zero_run > 0 {
                let (eob_code, eob_len) = ac_enc.encode(0x00)?;
                writer.write_bits(eob_code, eob_len);
            }
        }

        // End of a restart interval (when more MCUs remain).
        if ri > 0 && (mcu_index + 1) % ri == 0 && (mcu_index + 1) < tables.sof.mcu_count {
            writer.pad_ones_to_byte();
            restart_byte_offsets.push(writer.bytes.len());
            dc_pred.fill(0);
        }
    }

    writer.pad_ones_to_byte();

    Ok(EncodedBitstream {
        bytes: writer.bytes,
        active_bits: writer.active_bits,
        restart_byte_offsets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::{DhtTable, TableClass};

    /// The table-driven symbol and amplitude reads equal the bit-serial ones (symbols, code bits,
    /// lengths, errors and positions) on random streams, for Annex K and skewed trees.
    #[test]
    fn table_driven_reads_match_bit_serial() {
        use crate::parse::{ANNEX_K_AC_LUMINANCE_BITS, ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS};
        let tables = [
            (ANNEX_K_AC_LUMINANCE_BITS, ANNEX_K_AC_LUMINANCE_VALS.to_vec()),
            (ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS.to_vec()),
            ([1u8; 16], (0..16u8).collect()),
            ([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0], vec![7, 9]),
        ];
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        for (bits, vals) in tables {
            let tbl = DhtTable { class: TableClass::Ac, id: 0, bits, huffval: vals, is_annex_k_default: false };
            let fast = HuffmanDecoder::from_dht(&tbl).unwrap();
            let mut slow = fast.clone();
            slow.fast.fill(0);
            for trial in 0..200 {
                let len = 1 + trial % 40;
                let data: Vec<u8> = (0..len)
                    .map(|_| {
                        st ^= st << 13;
                        st ^= st >> 7;
                        st ^= st << 17;
                        if trial % 3 == 0 { 0xFF } else { st as u8 }
                    })
                    .collect();
                let (mut ra, mut rb) = (BitReader::new(&data, len), BitReader::new(&data, len));
                for step in 0.. {
                    let (a, b) = if step % 2 == 0 {
                        (fast.decode(&mut ra).map(|x| (x, 0)), slow.decode(&mut rb).map(|x| (x, 0)))
                    } else {
                        let n = (step % 17) as u8;
                        (ra.read_bits(n).map(|v| ((0, v, n), 1)), rb.read_bits_serial(n).map(|v| ((0, v, n), 1)))
                    };
                    assert_eq!(format!("{a:?}"), format!("{b:?}"));
                    assert_eq!(ra.bit_offset(), rb.bit_offset());
                    if a.is_err() {
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn huffman_decoder_and_encoder_reject_all_ones_codeword() {
        // Maximum legal Kraft sum (`65,535`: one codeword at each length `1..=16`, highest code `0xFFFE`).
        let ok_tbl = DhtTable {
            class: TableClass::Ac,
            id: 0,
            bits: [1u8; 16],
            huffval: (0..16u8).collect(),
            is_annex_k_default: false,
        };
        assert!(HuffmanDecoder::from_dht(&ok_tbl).is_ok());
        let enc = HuffmanEncoder::from_dht(&ok_tbl).unwrap();
        assert_eq!(enc.encode(15).unwrap(), (0xFFFE, 16));

        // All-ones 16-bit codeword `0xFFFF` (`Kraft == 65,536`: 1 at lengths `1..=15`, 2 at length `16`).
        let mut bits_ffff = [1u8; 16];
        bits_ffff[15] = 2;
        let bad_16 = DhtTable {
            class: TableClass::Ac,
            id: 0,
            bits: bits_ffff,
            huffval: (0..17u8).collect(),
            is_annex_k_default: false,
        };
        assert!(HuffmanDecoder::from_dht(&bad_16).is_err());
        assert!(HuffmanEncoder::from_dht(&bad_16).is_err());

        // All-ones 1-bit codeword `0b1` (`BITS = [2, 0, ...]`).
        let mut bits_one = [0u8; 16];
        bits_one[0] = 2;
        let bad_1 = DhtTable {
            class: TableClass::Dc,
            id: 0,
            bits: bits_one,
            huffval: vec![0, 1],
            is_annex_k_default: false,
        };
        assert!(HuffmanDecoder::from_dht(&bad_1).is_err());
        assert!(HuffmanEncoder::from_dht(&bad_1).is_err());
    }

    #[test]
    fn canonical_natural_matches_zigzag_plus_permute_and_dc_check() {
        use crate::idct::ZIGZAG_TO_NATURAL;
        use crate::parse::{
            Sampling, SofComponent, SofParams, SosComponent, SosParams,
        };

        let make_dht = |class, id, bits, vals: &[u8]| DhtTable {
            class,
            id,
            bits,
            huffval: vals.to_vec(),
            is_annex_k_default: true,
        };
        let dht_dc = [
            Some(make_dht(TableClass::Dc, 0, ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS)),
            Some(make_dht(TableClass::Dc, 1, ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS)),
            None,
            None,
        ];
        let dht_ac = [
            Some(make_dht(TableClass::Ac, 0, ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS)),
            Some(make_dht(TableClass::Ac, 1, ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS)),
            None,
            None,
        ];

        let encode_420 = |mcu_count: usize, zz_blocks: &[[i16; 64]]| -> Vec<u8> {
            let sof = SofParams {
                precision: 8,
                height: 16,
                width: (mcu_count * 16) as u16,
                components: vec![
                    SofComponent { id: 1, h_sampling: 2, v_sampling: 2, quant_table_id: 0 },
                    SofComponent { id: 2, h_sampling: 1, v_sampling: 1, quant_table_id: 1 },
                    SofComponent { id: 3, h_sampling: 1, v_sampling: 1, quant_table_id: 1 },
                ],
                sampling: Sampling::Yuv420,
                max_h_sampling: 2,
                max_v_sampling: 2,
                mcu_cols: mcu_count,
                mcu_rows: 1,
                mcu_count,
                blocks_per_mcu: 6,
            };
            let sos = SosParams {
                components: vec![
                    SosComponent { id: 1, sof_index: 0, dc_table_id: 0, ac_table_id: 0 },
                    SosComponent { id: 2, sof_index: 1, dc_table_id: 1, ac_table_id: 1 },
                    SosComponent { id: 3, sof_index: 2, dc_table_id: 1, ac_table_id: 1 },
                ],
                ss: 0,
                se: 63,
                ah: 0,
                al: 0,
            };
            let tables = EncodeTables {
                sof: &sof,
                sos: &sos,
                dht_dc: &dht_dc,
                dht_ac: &dht_ac,
                restart_interval: 0,
            };
            let enc = encode_tokens(zz_blocks, &tables).unwrap();
            restuff_ecs(&enc.bytes, &enc.restart_byte_offsets)
        };

        let check_ecs = |ecs: &[u8], mcu_count: usize, dc_min: i16, dc_max: i16, label: &str| {
            let got = decode_canonical_annex_k_ecs_natural(ecs, mcu_count, dc_min, dc_max);
            let old = decode_canonical_annex_k_ecs(ecs, mcu_count).map(|zz_blocks| {
                let mut nat_blocks = Vec::with_capacity(zz_blocks.len());
                for (bi, zz) in zz_blocks.iter().enumerate() {
                    if zz[0] < dc_min || zz[0] > dc_max {
                        return Err((bi, zz[0]));
                    }
                    let mut nat = [0i16; 64];
                    for z in 0..64 {
                        nat[ZIGZAG_TO_NATURAL[z]] = zz[z];
                    }
                    nat_blocks.push(nat);
                }
                Ok(nat_blocks)
            });
            match (got, old) {
                (Ok(g), Ok(Ok(e))) => assert_eq!(g, e, "decoded blocks mismatch on {label}"),
                (Err(CanonicalNaturalError::DcOutOfRange { block_index: gb, value: gv }), Ok(Err((eb, ev)))) => {
                    assert_eq!((gb, gv), (eb, ev), "DC OOR mismatch on {label}");
                }
                (Err(_), Err(_)) | (Err(_), Ok(Err(_))) => {}
                (g, e) => panic!("accept/reject mismatch on {label}: got={g:?}, old={e:?}"),
            }
        };

        let mut st = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };

        // 1. Valid canonical streams: all-zero, single-frequency sweep across all 63 AC positions,
        //    sparse, extreme DC/AC, and dense random.
        for f in 1..64usize {
            let mut zz = vec![[0i16; 64]; 6];
            zz[f % 6][0] = if (f & 1) == 0 { -1024 } else { 1023 };
            zz[f % 6][f] = if (f & 2) == 0 { 1023 } else { -1023 };
            let ecs = encode_420(1, &zz);
            check_ecs(&ecs, 1, -1024, 1023, &format!("single-ac-{f}"));
        }

        let mut corpus = Vec::new();
        for mcus in [1usize, 2, 4] {
            for mode in 0..4 {
                let mut zz = vec![[0i16; 64]; mcus * 6];
                for blk in &mut zz {
                    match mode {
                        0 => {}
                        1 => {
                            blk[0] = ((next() % 2048) as i32 - 1024) as i16;
                            for k in 1..64 {
                                if (next() & 7) == 0 {
                                    blk[k] = ((next() % 2047) as i32 - 1023) as i16;
                                }
                            }
                        }
                        2 => {
                            blk[0] = if (next() & 1) == 0 { -1024 } else { 1023 };
                            blk[63] = if (next() & 1) == 0 { 1023 } else { -1023 };
                        }
                        _ => {
                            blk[0] = ((next() % 2048) as i32 - 1024) as i16;
                            for k in 1..64 {
                                blk[k] = ((next() % 2047) as i32 - 1023) as i16;
                            }
                        }
                    }
                }
                let ecs = encode_420(mcus, &zz);
                check_ecs(&ecs, mcus, -1024, 1023, &format!("valid-mcus{mcus}-m{mode}"));
                corpus.push((mcus, ecs));
            }
        }

        // 2. Valid-Huffman out-of-range DC values across luma and chroma blocks.
        for &(blk_idx, prev_dc, bad_dc) in &[
            (0usize, 0i16, 1024i16),
            (0, 0, -1025),
            (1, 500, 1025),
            (3, -800, -1500),
            (4, 0, 1024),
            (5, 0, -1025),
        ] {
            let mut zz = vec![[0i16; 64]; 6];
            if blk_idx > 0 && blk_idx < 4 {
                zz[blk_idx - 1][0] = prev_dc;
            }
            zz[blk_idx][0] = bad_dc;
            let ecs = encode_420(1, &zz);
            let got = decode_canonical_annex_k_ecs_natural(&ecs, 1, -1024, 1023);
            assert_eq!(
                got,
                Err(CanonicalNaturalError::DcOutOfRange {
                    block_index: blk_idx,
                    value: bad_dc,
                }),
                "DC OOR blk={blk_idx} val={bad_dc}"
            );
            check_ecs(&ecs, 1, -1024, 1023, &format!("dc-oor-{blk_idx}-{bad_dc}"));
        }

        // 3. Random mutations (bit flips, truncations, insertions) on the ECS corpus.
        for (ci, (mcus, base)) in corpus.iter().enumerate() {
            for t in 0..30usize {
                let mut m = base.clone();
                let pos = (next() as usize) % m.len();
                m[pos] ^= 1u8 << ((next() as u8) & 7);
                check_ecs(&m, *mcus, -1024, 1023, &format!("mut-{ci}-flip-{t}"));

                let cut = (next() as usize) % base.len();
                check_ecs(&base[..cut], *mcus, -1024, 1023, &format!("mut-{ci}-trunc-{t}"));

                let mut ins = base.clone();
                let ipos = (next() as usize) % (ins.len() + 1);
                ins.insert(ipos, (next() & 0xFF) as u8);
                check_ecs(&ins, *mcus, -1024, 1023, &format!("mut-{ci}-ins-{t}"));
            }
        }
    }
}
