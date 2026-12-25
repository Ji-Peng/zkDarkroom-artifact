//! Display-orientation policy for public JPEG metadata segments.
//!
//! The proved coefficients fix the pixel grid of the published image, and the public edit
//! descriptors state every orientation change. A viewer that honours an Exif or XMP orientation
//! tag would display a mirrored or rotated image that no descriptor states, so a published JPEG
//! may only carry the identity orientation (value 1) in its metadata.
//!
//! Rules, applied to every `APP1` payload (other application segments are not inspected):
//! - **Exif** (payload starts with `Exif`): the TIFF header (`II` or `MM`, magic 42) and IFD0 are
//!   parsed with bounds checks. Every IFD0 entry with tag `0x0112` must be `SHORT`, count 1,
//!   value 1. If the TIFF structure cannot be parsed, the payload is accepted only when it
//!   contains neither byte order of the tag (`01 12` or `12 01`) after the `Exif` signature.
//! - **XMP** (any `APP1` payload): every XML name ending in `:Orientation` (for example
//!   `tiff:Orientation`), other than a closing tag, must carry the value `1`, written either as
//!   an attribute (`tiff:Orientation="1"`) or as element text (`<tiff:Orientation>1<`).
//!   Any other form is rejected. This is a byte-level search, not an XML parse: an unprefixed
//!   name bound by a default namespace, or a value split across extended-XMP segments, is not
//!   recognized.
//!
//! ICC profiles (`APP2`) and IPTC data (`APP13`) are bound to the statement byte for byte but not
//! interpreted.

/// Exif orientation tag number.
const ORIENTATION_TAG: u16 = 0x0112;
/// TIFF field type `SHORT`.
const TIFF_SHORT: u16 = 3;
/// Size of one IFD entry.
const IFD_ENTRY_LEN: usize = 12;

/// Whether an application segment (`marker` is the APP number) leaves the display orientation at
/// the identity. Only `APP1` segments can set an orientation under the rules of this module.
pub fn metadata_orientation_is_identity(marker: u8, payload: &[u8]) -> bool {
    if marker != 1 {
        return true;
    }
    if let Some(tiff) = payload.strip_prefix(b"Exif") {
        let ok = match exif_ifd0_orientations_identity(tiff) {
            Some(ok) => ok,
            None => !contains_tag_bytes(tiff),
        };
        if !ok {
            return false;
        }
    }
    xmp_orientations_identity(payload)
}

/// Parse the TIFF header and IFD0 after the `Exif` signature (and its padding). Returns `None` if
/// the structure is malformed, otherwise whether every orientation entry in IFD0 is the identity.
fn exif_ifd0_orientations_identity(after_sig: &[u8]) -> Option<bool> {
    // The signature is `Exif\0\0`; the TIFF header follows the two padding bytes.
    let tiff = after_sig.strip_prefix(&[0, 0])?;
    let big = match tiff.get(..2)? {
        b"II" => false,
        b"MM" => true,
        _ => return None,
    };
    let rd16 = |off: usize| -> Option<u16> {
        let b: [u8; 2] = tiff.get(off..off.checked_add(2)?)?.try_into().ok()?;
        Some(if big { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
    };
    let rd32 = |off: usize| -> Option<u32> {
        let b: [u8; 4] = tiff.get(off..off.checked_add(4)?)?.try_into().ok()?;
        Some(if big { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
    };
    if rd16(2)? != 42 {
        return None;
    }
    let ifd0 = usize::try_from(rd32(4)?).ok()?;
    if ifd0 < 8 {
        return None;
    }
    let count = usize::from(rd16(ifd0)?);
    let entries_start = ifd0.checked_add(2)?;
    let entries_end = entries_start.checked_add(count.checked_mul(IFD_ENTRY_LEN)?)?;
    if entries_end > tiff.len() {
        return None;
    }
    let mut identity = true;
    for i in 0..count {
        let e = entries_start + i * IFD_ENTRY_LEN;
        if rd16(e)? != ORIENTATION_TAG {
            continue;
        }
        let (ty, n, value) = (rd16(e + 2)?, rd32(e + 4)?, rd16(e + 8)?);
        if ty != TIFF_SHORT || n != 1 || value != 1 {
            identity = false;
        }
    }
    Some(identity)
}

/// Whether `bytes` contains the orientation tag number in either byte order.
fn contains_tag_bytes(bytes: &[u8]) -> bool {
    bytes.windows(2).any(|w| w == [0x01, 0x12] || w == [0x12, 0x01])
}

/// Whether every XMP orientation property in `bytes` has the value 1.
fn xmp_orientations_identity(bytes: &[u8]) -> bool {
    const NAME: &[u8] = b":Orientation";
    let is_name_char = |c: u8| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.');
    let is_space = |c: u8| matches!(c, b' ' | b'\t' | b'\r' | b'\n');
    let mut start = 0;
    while let Some(rel) = find(&bytes[start..], NAME) {
        let pos = start + rel;
        start = pos + 1;
        let mut after = pos + NAME.len();
        // A longer name such as `:OrientationX` is a different property.
        if bytes.get(after).is_some_and(|&c| is_name_char(c)) {
            continue;
        }
        // Skip the namespace prefix; a closing tag `</prefix:Orientation>` carries no value.
        let mut p = pos;
        while p > 0 && is_name_char(bytes[p - 1]) {
            p -= 1;
        }
        if p >= 2 && &bytes[p - 2..p] == b"</" {
            continue;
        }
        while bytes.get(after).is_some_and(|&c| is_space(c)) {
            after += 1;
        }
        let value = match bytes.get(after) {
            Some(b'=') => {
                after += 1;
                while bytes.get(after).is_some_and(|&c| is_space(c)) {
                    after += 1;
                }
                let Some(&quote @ (b'"' | b'\'')) = bytes.get(after) else {
                    return false;
                };
                let rest = &bytes[after + 1..];
                let Some(len) = rest.iter().position(|&c| c == quote) else {
                    return false;
                };
                &rest[..len]
            }
            Some(b'>') => {
                let rest = &bytes[after + 1..];
                let Some(len) = rest.iter().position(|&c| c == b'<') else {
                    return false;
                };
                &rest[..len]
            }
            _ => return false,
        };
        if trim(value, is_space) != b"1" {
            return false;
        }
    }
    true
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn trim(mut s: &[u8], is_space: impl Fn(u8) -> bool) -> &[u8] {
    while let [first, rest @ ..] = s {
        if !is_space(*first) {
            break;
        }
        s = rest;
    }
    while let [rest @ .., last] = s {
        if !is_space(*last) {
            break;
        }
        s = rest;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    /// `Exif\0\0` followed by a TIFF header and an IFD0 holding `entries` (tag, type, count, value).
    fn exif(big: bool, entries: &[(u16, u16, u32, u16)]) -> Vec<u8> {
        let w16 = |v: u16| if big { v.to_be_bytes() } else { v.to_le_bytes() };
        let w32 = |v: u32| if big { v.to_be_bytes() } else { v.to_le_bytes() };
        let mut out = b"Exif\0\0".to_vec();
        out.extend_from_slice(if big { b"MM" } else { b"II" });
        out.extend_from_slice(&w16(42));
        out.extend_from_slice(&w32(8));
        out.extend_from_slice(&w16(entries.len() as u16));
        for &(tag, ty, n, value) in entries {
            out.extend_from_slice(&w16(tag));
            out.extend_from_slice(&w16(ty));
            out.extend_from_slice(&w32(n));
            out.extend_from_slice(&w16(value));
            out.extend_from_slice(&[0, 0]);
        }
        out.extend_from_slice(&w32(0));
        out
    }

    #[test]
    fn exif_orientation_policy() {
        const MAKE: (u16, u16, u32, u16) = (0x010f, 2, 4, 0x4142);
        for big in [false, true] {
            assert!(metadata_orientation_is_identity(1, &exif(big, &[])));
            assert!(metadata_orientation_is_identity(1, &exif(big, &[MAKE])));
            assert!(metadata_orientation_is_identity(1, &exif(big, &[MAKE, (0x0112, 3, 1, 1)])));
            for v in [0u16, 2, 3, 4, 5, 6, 7, 8, 9, 0x0100] {
                assert!(!metadata_orientation_is_identity(1, &exif(big, &[MAKE, (0x0112, 3, 1, v)])), "value {v}");
            }
            // Wrong type, wrong count, or a second entry with another value.
            assert!(!metadata_orientation_is_identity(1, &exif(big, &[(0x0112, 4, 1, 1)])));
            assert!(!metadata_orientation_is_identity(1, &exif(big, &[(0x0112, 3, 2, 1)])));
            assert!(!metadata_orientation_is_identity(1, &exif(big, &[(0x0112, 3, 1, 1), (0x0112, 3, 1, 6)])));
            // Other segments are not inspected.
            assert!(metadata_orientation_is_identity(2, &exif(big, &[(0x0112, 3, 1, 6)])));
            assert!(metadata_orientation_is_identity(13, &exif(big, &[(0x0112, 3, 1, 6)])));
            // Truncation: the orientation tag occupies bytes 16..18. A cut before it leaves an
            // Exif payload without the tag (accepted); any later cut keeps the tag (rejected).
            let full = exif(big, &[(0x0112, 3, 1, 6)]);
            for cut in 0..full.len() {
                assert_eq!(metadata_orientation_is_identity(1, &full[..cut]), cut < 18, "cut {cut}");
            }
            let ok = exif(big, &[MAKE]);
            for cut in 6..ok.len() {
                assert!(metadata_orientation_is_identity(1, &ok[..cut]), "cut {cut}");
            }
        }
        // Malformed headers: accepted without the tag bytes, rejected with them.
        for payload in [&b"Exif\0\0test"[..], b"Exif\0\0hdr", b"Exif", b"Exif\0\0XX\0\x2a\0\0\0\x08"] {
            assert!(metadata_orientation_is_identity(1, payload));
        }
        assert!(!metadata_orientation_is_identity(1, b"Exif\0\0XX\x01\x12\0\x06"));
        let mut bad_offset = exif(false, &[(0x0112, 3, 1, 6)]);
        bad_offset[10..14].copy_from_slice(&0xffff_fff0u32.to_le_bytes());
        assert!(!metadata_orientation_is_identity(1, &bad_offset));
        let mut huge_count = exif(true, &[(0x0112, 3, 1, 6)]);
        huge_count[14..16].copy_from_slice(&0xffffu16.to_be_bytes());
        assert!(!metadata_orientation_is_identity(1, &huge_count));
        // Non-Exif payloads with the tag bytes are not TIFF data.
        assert!(metadata_orientation_is_identity(1, &[0x01, 0x12, 0x00, 0x06]));
    }

    #[test]
    fn xmp_orientation_policy() {
        let head = "http://ns.adobe.com/xap/1.0/\0<x:xmpmeta><rdf:Description ";
        let ok = [
            "tiff:Orientation=\"1\"/>",
            "tiff:Orientation = '1' tiff:Make=\"A\"/>",
            "><tiff:Orientation>1</tiff:Orientation>",
            "><tiff:Orientation> 1 </tiff:Orientation>",
            "tiff:OrientationNote=\"7\"/>",
            "tiff:Make=\"Orientation 6\"/>",
            "/>",
        ];
        for tail in ok {
            let p = [head.as_bytes(), tail.as_bytes()].concat();
            assert!(metadata_orientation_is_identity(1, &p), "{tail}");
        }
        let bad = [
            "tiff:Orientation=\"6\"/>",
            "tiff:Orientation='2'/>",
            "tiff:Orientation=\"01\"/>",
            "tiff:Orientation=\"1\" ns:Orientation=\"8\"/>",
            "><tiff:Orientation>3</tiff:Orientation>",
            "><tiff:Orientation rdf:parseType=\"Literal\">1</tiff:Orientation>",
            "tiff:Orientation=\"1",
            "tiff:Orientation",
        ];
        for tail in bad {
            let p = [head.as_bytes(), tail.as_bytes()].concat();
            assert!(!metadata_orientation_is_identity(1, &p), "{tail}");
            assert!(metadata_orientation_is_identity(2, &p), "{tail}");
        }
        // An Exif payload is also searched for XMP-style properties.
        let mut e = exif(false, &[]);
        e.extend_from_slice(b"tiff:Orientation=\"5\"");
        assert!(!metadata_orientation_is_identity(1, &e));
    }
}
