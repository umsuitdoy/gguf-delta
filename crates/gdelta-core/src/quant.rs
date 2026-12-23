//! Physical GGML block packing and the frozen GDL2 analytical predictor.
//! Helpers ending in _block take validated, whole blocks. Numerical work
//! never edits the source header; it may contain arbitrary half bit patterns.
#![forbid(unsafe_code)]

use crate::numeric::{ahalf, bad, half, ratio, rnd, word};
use crate::wire::{is_quant, type_info, TypeInfo};
use crate::{GdeltaError::Format, Result};

#[inline]
pub(crate) fn spec(t: u8) -> Result<TypeInfo> {
    if !is_quant(t) {
        return Err(Format("expected quantized GGML type"));
    }
    type_info(t)
}

/// One entry per 16 codes. 32-code scale groups use two identical entries.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Grid {
    pub step: f64,
    pub bias: f64,
}

#[inline]
pub(crate) fn header(t: u8, block: &[u8], hs: usize) -> &[u8] {
    if t == 14 {
        &block[192..210]
    } else {
        &block[..hs]
    }
}

#[inline]
pub(crate) fn unpack_block(t: u8, p: &[u8], q: &mut [u8]) {
    match t {
        8 => {
            for (v, &byte) in q.iter_mut().zip(&p[2..34]) {
                *v = byte ^ 128;
            }
        }
        14 => {
            for (j, x) in q.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                let lo = &p[64 * j..64 * j + 64];
                let hi = &p[128 + 32 * j..160 + 32 * j];
                for i in 0..32 {
                    let (a, b, c) = (lo[i], lo[32 + i], hi[i]);
                    x[i] = (a & 15) | ((c & 3) << 4);
                    x[32 + i] = (b & 15) | ((c & 12) << 2);
                    x[64 + i] = (a >> 4) | (c & 48);
                    x[96 + i] = (b >> 4) | ((c & 192) >> 2);
                }
            }
        }
        _ => {
            let a = if t >= 12 { 32 } else { 16 };
            let lo = &p[p.len() - q.len() / 2..];
            for (x, d) in q.chunks_exact_mut(2 * a).zip(lo.chunks_exact(a)) {
                let (l, h) = x.split_at_mut(a);
                for ((l, h), &b) in l.iter_mut().zip(h).zip(d) {
                    *l = b & 15;
                    *h = b >> 4;
                }
            }
            if t == 13 {
                for (j, x) in q.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    for (v, &b) in x.iter_mut().zip(&p[16..48]) {
                        *v |= ((b >> j) & 1) << 4;
                    }
                }
            } else if t == 6 || t == 7 {
                let hi = &p[p.len() - 20..];
                let mask = u32::from_le_bytes([hi[0], hi[1], hi[2], hi[3]]);
                for (i, v) in q.iter_mut().enumerate() {
                    *v |= (((mask >> i) & 1) << 4) as u8;
                }
            }
        }
    }
}

#[inline]
pub(crate) fn pack_block(t: u8, h: &[u8], q: &[u8], p: &mut [u8]) {
    let start = if t == 14 { 192 } else { 0 };
    p[start..start + h.len()].copy_from_slice(h);
    match t {
        8 => {
            for (byte, &v) in p[2..34].iter_mut().zip(q) {
                *byte = v ^ 128;
            }
        }
        14 => {
            for (j, x) in q.as_chunks::<128>().0.iter().enumerate() {
                let lo = &mut p[64 * j..64 * j + 64];
                for i in 0..64 {
                    lo[i] = (x[i] & 15) | (x[64 + i] << 4);
                }
                let hi = &mut p[128 + 32 * j..160 + 32 * j];
                for i in 0..32 {
                    hi[i] = (x[i] >> 4)
                        | ((x[32 + i] >> 4) << 2)
                        | (x[64 + i] & 48)
                        | ((x[96 + i] & 48) << 2);
                }
            }
        }
        _ => {
            let a = if t >= 12 { 32 } else { 16 };
            let offset = p.len() - q.len() / 2;
            let (prefix, lo) = p.split_at_mut(offset);
            for (x, d) in q.chunks_exact(2 * a).zip(lo.chunks_exact_mut(a)) {
                let (l, h) = x.split_at(a);
                for ((&l, &h), b) in l.iter().zip(h).zip(d) {
                    *b = (l & 15) | (h << 4);
                }
            }
            if t == 13 {
                let high = &mut prefix[16..48];
                high.fill(0);
                for (j, x) in q.as_chunks::<32>().0.iter().enumerate() {
                    for (b, &v) in high.iter_mut().zip(x) {
                        *b |= (v >> 4) << j;
                    }
                }
            } else if t == 6 || t == 7 {
                let mut mask = 0u32;
                for (i, &v) in q.iter().enumerate() {
                    mask |= u32::from(v >> 4) << i;
                }
                prefix[h.len()..].copy_from_slice(&mask.to_le_bytes());
            }
        }
    }
}

fn check_layout(t: u8, bytes: usize, hs: usize, codes: usize) -> Result<TypeInfo> {
    let z = spec(t)?;
    let n = bytes / z.stride;
    if !bytes.is_multiple_of(z.stride)
        || hs != n * z.hs
        || !codes.is_multiple_of(z.block)
        || codes / z.block != n
    {
        return Err(Format("inconsistent quantized block extents"));
    }
    Ok(z)
}

/// Split contiguous physical blocks into header bytes and unsigned codes.
pub fn split(t: u8, p: &[u8], h: &mut [u8], q: &mut [u8]) -> Result<()> {
    let z = check_layout(t, p.len(), h.len(), q.len())?;
    for ((b, a), x) in p
        .chunks_exact(z.stride)
        .zip(h.chunks_exact_mut(z.hs))
        .zip(q.chunks_exact_mut(z.block))
    {
        a.copy_from_slice(header(t, b, z.hs));
        unpack_block(t, b, x);
    }
    Ok(())
}

/// Join validated codes and physical headers; no re-quantization.
pub fn join(t: u8, h: &[u8], q: &[u8], p: &mut [u8]) -> Result<()> {
    let z = check_layout(t, p.len(), h.len(), q.len())?;
    if q.iter().any(|&v| usize::from(v) >= z.k) {
        return Err(Format("quant code outside alphabet"));
    }
    for ((b, a), x) in p
        .chunks_exact_mut(z.stride)
        .zip(h.chunks_exact(z.hs))
        .zip(q.chunks_exact(z.block))
    {
        pack_block(t, a, x, b);
    }
    Ok(())
}

#[inline]
pub(crate) fn sub_block(t: u8, h: &[u8], q: &mut [u8]) {
    if t == 14 {
        q[..16].copy_from_slice(&h[..16]);
    } else {
        for j in 0..4 {
            let (a, b, c) = (h[4 + j], h[8 + j], h[12 + j]);
            q[j] = a & 63;
            q[4 + j] = (c & 15) | ((a >> 6) << 4);
            q[8 + j] = b & 63;
            q[12 + j] = (c >> 4) | ((b >> 6) << 4);
        }
    }
}

#[inline]
pub(crate) fn store_sub(t: u8, q: &[u8], h: &mut [u8]) {
    if t == 14 {
        h[..16].copy_from_slice(&q[..16]);
    } else {
        for j in 0..4 {
            h[j + 4] = q[j] | ((q[j + 4] >> 4) << 6);
            h[j + 8] = q[j + 8] | ((q[j + 12] >> 4) << 6);
            h[j + 12] = (q[j + 4] & 15) | (q[j + 12] << 4);
        }
    }
}

pub fn unpack_subscales(t: u8, h: &[u8], q: &mut [u8]) -> Result<()> {
    let z = spec(t)?;
    if t < 12 || h.len() < z.hs || q.len() < 16 {
        return Err(Format("missing K subscales"));
    }
    sub_block(t, h, q);
    Ok(())
}

#[inline]
pub(crate) fn grid_block(t: u8, h: &[u8], g: &mut [Grid]) {
    let p = if t == 14 { &h[16..] } else { h };
    let pair = matches!(t, 3 | 7 | 12 | 13);
    let (d, m) = if bad(word(p)) || (pair && bad(word(&p[2..]))) {
        (0.0, 0.0)
    } else {
        (half(p), if pair { half(&p[2..]) } else { 0.0 })
    };
    match t {
        14 => {
            for (entry, &v) in g.iter_mut().zip(&h[..16]) {
                let step = d * f64::from(v as i8);
                *entry = Grid {
                    step,
                    bias: -32.0 * step,
                };
            }
        }
        12 | 13 => {
            let mut q = [0; 16];
            sub_block(t, h, &mut q);
            for (j, pair) in g[..16].as_chunks_mut::<2>().0.iter_mut().enumerate() {
                pair.fill(Grid {
                    step: d * f64::from(q[j]),
                    bias: -m * f64::from(q[8 + j]),
                });
            }
        }
        _ => {
            let bias = match t {
                2 => -d * 8.0,
                6 => -d * 16.0,
                8 => -d * 128.0,
                _ => m,
            };
            g[..2].fill(Grid { step: d, bias });
        }
    }
}

pub fn grid(t: u8, h: &[u8], g: &mut [Grid]) -> Result<()> {
    let z = spec(t)?;
    if h.len() < z.hs || g.len() < z.block / 16 {
        return Err(Format("short grid or quant header"));
    }
    grid_block(t, h, g);
    Ok(())
}

#[inline]
pub(crate) fn dequant_blocks(t: u8, z: &TypeInfo, p: &[u8], g: &mut [Grid], out: &mut [f64]) {
    let mut buf = [0u8; 256];
    let q = &mut buf[..out.len()];
    for ((b, codes), pairs) in p
        .chunks_exact(z.stride)
        .zip(q.chunks_exact_mut(z.block))
        .zip(g.chunks_exact_mut(z.block / 16))
    {
        unpack_block(t, b, codes);
        grid_block(t, header(t, b, z.hs), pairs);
    }
    for ((x, codes), grid) in out
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(q.as_chunks::<16>().0.iter())
        .zip(g)
    {
        for (v, &code) in x.iter_mut().zip(codes) {
            *v = grid.step * f64::from(code) + grid.bias;
        }
    }
}

/// Dequantize any whole number of quant blocks with bounded scratch.
pub fn dequant(t: u8, p: &[u8], out: &mut [f64]) -> Result<()> {
    let z = spec(t)?;
    if !p.len().is_multiple_of(z.stride)
        || !out.len().is_multiple_of(z.block)
        || p.len() / z.stride != out.len() / z.block
    {
        return Err(Format("invalid dequantization length"));
    }
    for (b, x) in p
        .chunks((256 / z.block) * z.stride)
        .zip(out.chunks_mut(256))
    {
        dequant_blocks(t, &z, b, &mut [Grid::default(); 16], x);
    }
    Ok(())
}

// The pairing order is part of the format. Spell out the reduction levels
// so the optimizer can aggregate independent pairs without reassociation.
#[inline]
pub fn sum16(a: &[f64; 16]) -> f64 {
    let mut b = [0.0; 8];
    for (dst, pair) in b.iter_mut().zip(a.as_chunks::<2>().0.iter()) {
        *dst = pair[0] + pair[1];
    }
    ((b[0] + b[1]) + (b[2] + b[3])) + ((b[4] + b[5]) + (b[6] + b[7]))
}

#[inline]
pub fn sum32(a: &[f64; 32]) -> f64 {
    let mut b = [0.0; 16];
    for (dst, pair) in b.iter_mut().zip(a.as_chunks::<2>().0.iter()) {
        *dst = pair[0] + pair[1];
    }
    sum16(&b)
}

/// Preserve the sign of the *first* maximum-magnitude element.
#[inline]
pub fn peak(a: &[f64]) -> f64 {
    let Some((&v, tail)) = a.split_first() else {
        return 0.0;
    };
    tail.iter()
        .fold(v, |p, &x| if x.abs() > p.abs() { x } else { p })
}

fn cells(x: &[f64], levels: i32) -> (f64, f64) {
    let lo = x.iter().copied().fold(0.0, f64::min);
    let hi = x.iter().copied().fold(0.0, f64::max);
    let s0 = (hi - lo) / f64::from(levels);
    let m0 = -lo;
    let floor = (-lo).max(hi) / 16.0;
    let mut w = [0.0; 32];
    let mut wq = [0.0; 32];
    let mut wx = [0.0; 32];
    let mut wqq = [0.0; 32];
    let mut wxq = [0.0; 32];
    for (j, &v) in x.iter().enumerate() {
        let q = f64::from(rnd(ratio(v + m0, s0), 0, levels));
        w[j] = v.abs().max(floor);
        wq[j] = w[j] * q;
        wx[j] = w[j] * v;
        wqq[j] = wq[j] * q;
        wxq[j] = wq[j] * v;
    }
    let sw = sum32(&w);
    let sq = sum32(&wq);
    let sx = sum32(&wx);
    let sqq = sum32(&wqq);
    let sxq = sum32(&wxq);
    let den = sw * sqq - sq * sq;
    let mut s = ratio(sw * sxq - sx * sq, den);
    let mut m = ratio(s * sq - sx, sw);
    if m < 0.0 {
        s = ratio(sxq, sqq);
        m = 0.0;
    }
    if den > (sw * sqq) * (1.0 / (1u64 << 40) as f64) && s >= 0.0 {
        (s, m)
    } else {
        (s0, m0)
    }
}

#[inline(always)]
fn q6_scale(x: &[f64]) -> f64 {
    let p = peak(x);
    let floor = p.abs() / 16.0;
    let mut a = [0.0; 16];
    let mut b = [0.0; 16];
    for (j, &v) in x.iter().enumerate() {
        let q = f64::from(rnd(ratio(v, p / (-32.0)), -32, 31));
        let wq = v.abs().max(floor) * q;
        a[j] = wq * v;
        b[j] = wq * q;
    }
    ratio(sum16(&a), sum16(&b))
}

/// Cache the fit so plain, true-anchored, and F=2 restoration need at
/// most one analytical solve per target block.
pub(crate) struct Fit {
    pub(crate) h: [u8; 18],
    s: [f64; 16],
    m: [f64; 8],
}

impl Fit {
    pub(crate) fn new(t: u8, pred: &[f64]) -> Self {
        #[cfg(target_arch = "x86_64")]
        if t == 14 {
            if let Some(fit) = crate::strict_x86::fit_q6(pred) {
                return fit;
            }
        }
        Self::new_core(t, pred)
    }

    // Use precisely the same f64 operations and pairwise reductions in both
    // versions; the target feature only changes how rounding is lowered.
    #[inline(always)]
    pub(crate) fn new_core(t: u8, pred: &[f64]) -> Self {
        const BOUND: f64 = (1u64 << 60) as f64;
        let mut buf = [0.0; 256];
        let x = &mut buf[..pred.len()];
        for (a, &v) in x.iter_mut().zip(pred) {
            *a = if v == 0.0 || !v.is_finite() {
                0.0
            } else {
                v.clamp(-BOUND, BOUND)
            };
        }
        let mut h = [0; 18];
        let mut s = [0.0; 16];
        let mut m = [0.0; 8];
        if t == 14 {
            for (a, group) in s.iter_mut().zip(x.as_chunks::<16>().0.iter()) {
                *a = q6_scale(group);
            }
            h[16..18].copy_from_slice(&ahalf(peak(&s) / -128.0).to_le_bytes());
        } else {
            let (d, bias) = match t {
                12 | 13 => {
                    for (j, group) in x.as_chunks::<32>().0.iter().enumerate() {
                        (s[j], m[j]) = cells(group, if t == 12 { 15 } else { 31 });
                    }
                    (
                        s.iter().copied().fold(0.0, f64::max) / 63.0,
                        m.iter().copied().fold(0.0, f64::max) / 63.0,
                    )
                }
                3 | 7 => {
                    let lo = x.iter().copied().fold(x[0], f64::min);
                    let hi = x.iter().copied().fold(x[0], f64::max);
                    ((hi - lo) / (if t == 3 { 15.0 } else { 31.0 }), lo)
                }
                8 => (peak(x).abs() / 127.0, 0.0),
                _ => (peak(x) / (if t == 2 { -8.0 } else { -16.0 }), 0.0),
            };
            h[..2].copy_from_slice(&ahalf(d).to_le_bytes());
            h[2..4].copy_from_slice(&ahalf(bias).to_le_bytes());
        }
        Self { h, s, m }
    }

    pub(crate) fn subscales(&self, t: u8, true_h: Option<&[u8]>, q: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        if t == 14 && crate::strict_x86::subscales_q6(self, true_h, q) {
            return;
        }
        self.subscales_core(t, true_h, q);
    }

    #[inline(always)]
    pub(crate) fn subscales_core(&self, t: u8, true_h: Option<&[u8]>, q: &mut [u8]) {
        let a = true_h.unwrap_or(&self.h);
        if t == 14 {
            let d = half(&a[16..]);
            for (v, &s) in q.iter_mut().zip(&self.s) {
                *v = rnd(ratio(s, d), -128, 127) as u8;
            }
        } else {
            let d = half(a);
            let dm = half(&a[2..]);
            for j in 0..8 {
                q[j] = rnd(ratio(self.s[j], d), 0, 63) as u8;
                q[8 + j] = rnd(ratio(self.m[j], dm), 0, 63) as u8;
            }
        }
    }

    pub(crate) fn write(&self, t: u8, true_h: Option<&[u8]>, out: &mut [u8]) {
        out.copy_from_slice(&self.h[..out.len()]);
        if t >= 12 {
            let mut q = [0; 16];
            self.subscales(t, true_h, &mut q);
            store_sub(t, &q, out);
        }
    }
}

/// Generate one physical predictor header. A true anchor changes only the
/// fitted *subscales*, never the predicted global half words.
pub fn analytical(t: u8, pred: &[f64], true_h: Option<&[u8]>, out: &mut [u8]) -> Result<()> {
    let z = spec(t)?;
    if pred.len() != z.block || out.len() < z.hs || true_h.is_some_and(|h| h.len() < z.hs) {
        return Err(Format("invalid analytical predictor dimensions"));
    }
    Fit::new(t, pred).write(t, true_h, &mut out[..z.hs]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_roundtrip_all_types() {
        for t in [2, 3, 6, 7, 8, 12, 13, 14] {
            let z = spec(t).unwrap();
            let mut state = 0x4d475532u32;
            let bytes: Vec<_> = (0..z.stride * 257)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 24) as u8
                })
                .collect();
            let mut h = vec![0; z.hs * 257];
            let mut q = vec![0; z.block * 257];
            split(t, &bytes, &mut h, &mut q).unwrap();
            let mut restored = vec![0; bytes.len()];
            join(t, &h, &q, &mut restored).unwrap();
            assert_eq!(restored, bytes);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sse41_q6_fit_is_scalar_exact() {
        if !std::is_x86_feature_detected!("sse4.1") {
            return;
        }
        let mut seed = 0x1234abcd_baddcafe_u64;
        // Include inputs outside ordinary GGUF weight ranges, signed zero,
        // NaN/Inf, subnormals, exact ties, and endpoints.
        for case in 0..256 {
            let x = std::array::from_fn::<_, 256, _>(|j| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                match case % 8 {
                    0 => [
                        0.0,
                        -0.0,
                        f64::NAN,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        f64::from_bits(1),
                        -f64::from_bits(1),
                        1e100,
                        -1e100,
                    ][j % 9],
                    1 => (j as f64 - 128.0) * 0.5,
                    2 => -(j as f64) / 128.0,
                    3 => f64::from_bits(seed),
                    4 => f64::from((seed >> 32) as i32) * 1e-9,
                    5 => -0.0,
                    6 => f64::from((seed >> 48) as i16) * (1.0 / 4096.0),
                    _ => (if j % 2 == 0 { 1.0 } else { -1.0 }) * 0.03125,
                }
            });
            let scalar = Fit::new_core(14, &x);
            let accelerated = crate::strict_x86::fit_q6(&x).unwrap();
            assert_eq!(scalar.h, accelerated.h);
            assert_eq!(scalar.s.map(f64::to_bits), accelerated.s.map(f64::to_bits));
            assert_eq!(scalar.m.map(f64::to_bits), accelerated.m.map(f64::to_bits));
            for anchor in [
                None,
                Some(0u16),
                Some(0x8000),
                Some(1),
                Some(0x8001),
                Some(0x3c00),
                Some(0xbc00),
                Some(0x7e55),
                Some(0xfc00),
                Some(0x7bff),
            ] {
                let mut head = [0u8; 18];
                if let Some(word) = anchor {
                    head[16..].copy_from_slice(&word.to_le_bytes());
                }
                let a = anchor.map(|_| &head[..]);
                let (mut expected, mut actual) = ([0u8; 16], [0u8; 16]);
                scalar.subscales_core(14, a, &mut expected);
                assert!(crate::strict_x86::subscales_q6(
                    &accelerated,
                    a,
                    &mut actual
                ));
                assert_eq!(expected, actual);
            }
        }
    }

    #[test]
    fn preserve_signed_first_peak_and_pairwise_order() {
        assert_eq!(peak(&[1.0, -4.0, 4.0]), -4.0);
        let mut a = [0.0; 16];
        a[..4].copy_from_slice(&[1e100, 1.0, -1e100, 1.0]);
        assert_eq!(sum16(&a), 0.0);
    }
}
