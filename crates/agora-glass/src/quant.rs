//! Decoding GGUF's number formats into f32.
//!
//! Each decoder follows the block layout and the order of arithmetic in the `gguf` Python package (0.17.1,
//! `gguf/quants.py`), which mirrors ggml's reference code; `tests/vectors/glass/quants.json` holds blocks and the
//! values that package decodes them to.

/// GGML's type numbers for the formats this crate reads.
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q8_0: u32 = 8;
pub const Q2_K: u32 = 10;
pub const Q3_K: u32 = 11;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const BF16: u32 = 30;

const QK_K: usize = 256;

/// (values per block, bytes per block), or None for a format this crate cannot read.
pub fn block_info(kind: u32) -> Option<(usize, usize)> {
    Some(match kind {
        F32 => (1, 4),
        F16 => (1, 2),
        BF16 => (1, 2),
        Q8_0 => (32, 34),
        Q4_0 => (32, 18),
        Q2_K => (QK_K, 84),
        Q3_K => (QK_K, 110),
        Q4_K => (QK_K, 144),
        Q5_K => (QK_K, 176),
        Q6_K => (QK_K, 210),
        _ => return None,
    })
}

pub fn kind_name(kind: u32) -> &'static str {
    match kind {
        F32 => "F32",
        F16 => "F16",
        BF16 => "BF16",
        Q8_0 => "Q8_0",
        Q4_0 => "Q4_0",
        Q2_K => "Q2_K",
        Q3_K => "Q3_K",
        Q4_K => "Q4_K",
        Q5_K => "Q5_K",
        Q6_K => "Q6_K",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        _ => "unknown",
    }
}

/// IEEE half precision to single, including subnormals, infinities, and NaN.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e: i32 = -14;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            (sign << 31) | (((e + 127) as u32) << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

#[derive(Debug, Clone, PartialEq)]
pub enum QuantError {
    Unsupported(u32),
    Length { kind: u32, bytes: usize, values: usize },
}

/// Decodes `bytes` of format `kind` into `out`. `out.len()` must be the number of values the bytes hold.
pub fn dequantize(kind: u32, bytes: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    let (block, size) = block_info(kind).ok_or(QuantError::Unsupported(kind))?;
    if out.len() % block != 0 || bytes.len() != out.len() / block * size {
        return Err(QuantError::Length { kind, bytes: bytes.len(), values: out.len() });
    }
    for (b, o) in bytes.chunks_exact(size).zip(out.chunks_exact_mut(block)) {
        match kind {
            F32 => o[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            F16 => o[0] = half(b, 0),
            BF16 => o[0] = bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
            Q8_0 => q8_0(b, o),
            Q4_0 => q4_0(b, o),
            Q2_K => q2_k(b, o),
            Q3_K => q3_k(b, o),
            Q4_K => q4_k(b, o),
            Q5_K => q5_k(b, o),
            Q6_K => q6_k(b, o),
            _ => unreachable!(),
        }
    }
    Ok(())
}

/// d (f16), then 32 signed bytes.
fn q8_0(b: &[u8], o: &mut [f32]) {
    let d = half(b, 0);
    for i in 0..32 {
        o[i] = (b[2 + i] as i8) as f32 * d;
    }
}

/// d (f16), then 16 bytes: values 0..16 are the low nibbles, 16..32 the high ones, each less 8.
fn q4_0(b: &[u8], o: &mut [f32]) {
    let d = half(b, 0);
    for j in 0..16 {
        let q = b[2 + j];
        o[j] = d * ((q & 0x0f) as i32 - 8) as f32;
        o[16 + j] = d * ((q >> 4) as i32 - 8) as f32;
    }
}

/// 16 scale bytes (low nibble scale, high nibble min), 64 bytes of 2-bit values, d, dmin.
fn q2_k(b: &[u8], o: &mut [f32]) {
    let (scales, qs) = (&b[0..16], &b[16..80]);
    let (d, dmin) = (half(b, 80), half(b, 82));
    for c in 0..2 {
        for k in 0..4 {
            for j in 0..32 {
                let f = c * 128 + k * 32 + j;
                let q = ((qs[c * 32 + j] >> (2 * k)) & 3) as f32;
                let s = scales[f / 16];
                let dl = d * (s & 0x0f) as f32;
                let ml = dmin * (s >> 4) as f32;
                o[f] = dl * q - ml;
            }
        }
    }
}

/// 32 bytes of high bits, 64 bytes of low 2-bit values, 12 bytes of 6-bit scales, d.
fn q3_k(b: &[u8], o: &mut [f32]) {
    let (hmask, qs, sc) = (&b[0..32], &b[32..96], &b[96..108]);
    let d = half(b, 108);
    let mut scale = [0f32; 16];
    for t in 0..16 {
        let low = if t < 8 { sc[t] } else { sc[t - 8] >> 4 };
        let high = sc[8 + t % 4] >> (2 * (t / 4));
        let s = (low & 0x0f) | ((high & 0x03) << 4);
        scale[t] = d * ((s as i8).wrapping_sub(32)) as f32;
    }
    for c in 0..2 {
        for k in 0..4 {
            for j in 0..32 {
                let f = c * 128 + k * 32 + j;
                let ql = ((qs[c * 32 + j] >> (2 * k)) & 3) as i8;
                let bit = (hmask[j] >> (f / 32)) & 1;
                let q = ql - (((bit ^ 1) << 2) as i8);
                o[f] = scale[f / 16] * q as f32;
            }
        }
    }
}

/// The eight 6-bit scales and mins packed into 12 bytes (Q4_K and Q5_K).
fn scale_min(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut mn) = ([0u8; 8], [0u8; 8]);
    for i in 0..4 {
        sc[i] = s[i] & 0x3f;
        sc[4 + i] = (s[8 + i] & 0x0f) | ((s[i] >> 2) & 0x30);
        mn[i] = s[4 + i] & 0x3f;
        mn[4 + i] = (s[8 + i] >> 4) | ((s[4 + i] >> 2) & 0x30);
    }
    (sc, mn)
}

/// d, dmin, 12 scale bytes, 128 bytes of 4-bit values.
fn q4_k(b: &[u8], o: &mut [f32]) {
    let (d, dmin) = (half(b, 0), half(b, 2));
    let (sc, mn) = scale_min(&b[4..16]);
    let qs = &b[16..144];
    for c in 0..4 {
        for h in 0..2 {
            let s = c * 2 + h;
            let (ds, dm) = (d * sc[s] as f32, dmin * mn[s] as f32);
            for j in 0..32 {
                let q = ((qs[c * 32 + j] >> (4 * h)) & 0x0f) as f32;
                o[s * 32 + j] = ds * q - dm;
            }
        }
    }
}

/// d, dmin, 12 scale bytes, 32 bytes of fifth bits, 128 bytes of 4-bit values.
fn q5_k(b: &[u8], o: &mut [f32]) {
    let (d, dmin) = (half(b, 0), half(b, 2));
    let (sc, mn) = scale_min(&b[4..16]);
    let (qh, qs) = (&b[16..48], &b[48..176]);
    for c in 0..4 {
        for h in 0..2 {
            let s = c * 2 + h;
            let (ds, dm) = (d * sc[s] as f32, dmin * mn[s] as f32);
            for j in 0..32 {
                let low = (qs[c * 32 + j] >> (4 * h)) & 0x0f;
                let high = (qh[j] >> s) & 1;
                o[s * 32 + j] = ds * (low | (high << 4)) as f32 - dm;
            }
        }
    }
}

/// 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 signed scales, d.
fn q6_k(b: &[u8], o: &mut [f32]) {
    let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
    let d = half(b, 208);
    for c in 0..2 {
        for h in 0..2 {
            for j in 0..64 {
                let f = c * 128 + h * 64 + j;
                let low = (ql[c * 64 + j] >> (4 * h)) & 0x0f;
                // the high bits are laid out in quarters of 32: f = c*128 + k*32 + j32
                let k = (f % 128) / 32;
                let high = (qh[c * 32 + f % 32] >> (2 * k)) & 3;
                let q = ((low | (high << 4)) as i8) - 32;
                let ds = d * (sc[f / 16] as i8) as f32;
                o[f] = ds * q as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_precision_edges() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
    }

    #[test]
    fn wrong_length_is_an_error() {
        let mut out = [0f32; 32];
        assert!(dequantize(Q8_0, &[0u8; 33], &mut out).is_err());
        assert!(dequantize(99, &[], &mut []).is_err());
    }
}
