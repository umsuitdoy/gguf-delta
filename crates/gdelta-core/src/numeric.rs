//! Bit-exact GDL2 arithmetic. A *numeric* nonfinite half is neutralized;
//! predictors in ordered-key space operate on the original bits instead.
#![forbid(unsafe_code)]

#[inline]
pub fn bad(h: u16) -> bool {
    h & 0x7c00 == 0x7c00
}

/// Widen a finite half exactly, including the sign of zero.
#[inline]
pub fn h2d(h: u16) -> f64 {
    let sign = u64::from(h & 0x8000) << 48;
    let e = (h >> 10) & 31;
    let f = u64::from(h & 1023);
    match e {
        31 => 0.0,
        0 if f == 0 => f64::from_bits(sign),
        0 => {
            let shift = f.leading_zeros() - 53;
            let mantissa = (f << shift) - 1024;
            f64::from_bits(sign | ((1009 - u64::from(shift)) << 52) | (mantissa << 42))
        }
        _ => f64::from_bits(sign | ((1008 + u64::from(e)) << 52) | (f << 42)),
    }
}

#[inline]
pub(crate) fn word(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}

/// Numeric half from an LE field of at least two bytes.
#[inline]
pub fn half(p: &[u8]) -> f64 {
    h2d(word(p))
}

#[inline]
fn shift_even(x: u64, n: u32) -> u16 {
    let hi = x >> n;
    let tail = x - (hi << n);
    let halfway = 1 << (n - 1);
    (hi + u64::from(tail > halfway || (tail == halfway && hi & 1 != 0))) as u16
}

/// Convert directly from binary64. Do not go through f32: double rounding
/// changes midpoints, including at the binary16 subnormal boundary.
#[inline]
pub fn d2h(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) as u16) & 0x8000;
    let e = (bits >> 52) as u32 & 2047;
    let sig = (bits & ((1 << 52) - 1)) | (1 << 52);
    let magnitude = match e {
        2047 => return 0,
        0..998 => 0,
        998..1009 => shift_even(sig, 1051 - e),
        1009..=1038 => (((e as u16 - 1009) << 10) + shift_even(sig, 42)).min(0x7bff),
        _ => 0x7bff,
    };
    sign | magnitude
}

/// Only exact zeros are canonicalized. Negative tiny inputs can round to -0.
#[inline]
pub fn ahalf(x: f64) -> u16 {
    if x == 0.0 {
        0
    } else {
        d2h(x)
    }
}

#[inline]
pub fn rne_small(x: f64) -> i32 {
    x.round_ties_even() as i32
}

#[inline]
pub(crate) fn rnd(x: f64, lo: i32, hi: i32) -> i32 {
    rne_small(x.clamp(f64::from(lo), f64::from(hi)))
}

#[inline]
pub(crate) fn ratio(x: f64, y: f64) -> f64 {
    if y == 0.0 || !y.is_finite() {
        0.0
    } else {
        x / y
    }
}

#[inline]
pub fn key(h: u16) -> u16 {
    h ^ if h & 0x8000 == 0 { 0x8000 } else { 0xffff }
}

#[inline]
pub fn unkey(v: u16) -> u16 {
    v ^ if v & 0x8000 == 0 { 0xffff } else { 0x8000 }
}

/// mask is modulus - 1. At exactly half a cycle use negative displacement.
#[inline]
pub fn encode_zigmod(a: u16, p: u16, mask: u16) -> u16 {
    let diff = a.wrapping_sub(p) & mask;
    let neg = u16::from(diff > mask / 2).wrapping_neg();
    ((diff << 1) ^ neg) & mask
}

#[inline]
pub fn decode_zigmod(z: u16, p: u16, mask: u16) -> u16 {
    p.wrapping_add((z >> 1) ^ (z & 1).wrapping_neg()) & mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_neighbors_and_midpoints() {
        for h in 0..0x7bff {
            let a = h2d(h);
            let b = h2d(h + 1);
            let mid = (a + b) / 2.0;
            for (x, y) in [
                (mid.next_down(), h),
                (mid, h + (h & 1)),
                (mid.next_up(), h + 1),
            ] {
                assert_eq!(d2h(x), y);
                assert_eq!(d2h(-x), y | 0x8000);
            }
        }
    }

    #[test]
    fn modular_zigzag_all_displacements() {
        for mask in [63, 255, 65535] {
            for p in [0, 1, mask / 2, mask] {
                for a in 0..=mask {
                    let z = encode_zigmod(a, p, mask);
                    assert!(z <= mask);
                    assert_eq!(decode_zigmod(z, p, mask), a);
                }
            }
        }
    }
}
