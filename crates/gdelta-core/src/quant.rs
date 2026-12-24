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
    finish_cells(s0, m0, sw, sq, sx, sqq, sxq)
}

/// Keep the exact scalar weighted-fit solve identical after both
/// implementations have produced the five frozen reduction results.
#[inline]
pub(crate) fn finish_cells(
    s0: f64,
    m0: f64,
    sw: f64,
    sq: f64,
    sx: f64,
    sqq: f64,
    sxq: f64,
) -> (f64, f64) {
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

#[inline]
fn sanitize_fit(x: f64) -> f64 {
    const BOUND: f64 = (1u64 << 60) as f64;
    if x == 0.0 || !x.is_finite() {
        0.0
    } else {
        x.clamp(-BOUND, BOUND)
    }
}

/// The one binary16 scale in a non-K symmetric 32-weight block. Sanitize
/// *before* comparing, so equal clipped magnitudes retain the first sign.
#[inline]
pub(crate) fn symmetric_fit_half(t: u8, pred: &[f64; 32]) -> u16 {
    let p = pred
        .iter()
        .copied()
        .map(sanitize_fit)
        .fold(0.0_f64, |p, x| if x.abs() > p.abs() { x } else { p });
    ahalf(match t {
        2 => p / -8.0,
        6 => p / -16.0,
        8 => p.abs() / 127.0,
        _ => unreachable!("not a symmetric non-K type"),
    })
}

/// Cache the fit so plain, true-anchored, and F=2 restoration need at
/// most one analytical solve per target block.
pub(crate) struct Fit {
    pub(crate) h: [u8; 18],
    s: [f64; 16],
    m: [f64; 8],
}

impl Fit {
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn from_q6_scales(s: [f64; 16]) -> Self {
        let mut h = [0; 18];
        h[16..].copy_from_slice(&ahalf(peak(&s) / -128.0).to_le_bytes());
        Self { h, s, m: [0.0; 8] }
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn from_k_cells(s: [f64; 16], m: [f64; 8]) -> Self {
        let mut h = [0; 18];
        let d = s.iter().copied().fold(0.0, f64::max) / 63.0;
        let bias = m.iter().copied().fold(0.0, f64::max) / 63.0;
        h[..2].copy_from_slice(&ahalf(d).to_le_bytes());
        h[2..4].copy_from_slice(&ahalf(bias).to_le_bytes());
        Self { h, s, m }
    }

    pub(crate) fn new(t: u8, pred: &[f64]) -> Self {
        #[cfg(target_arch = "x86_64")]
        if matches!(t, 12 | 13) {
            if let Some(fit) = crate::strict_x86::fit_k_cells(t, pred) {
                return fit;
            }
        }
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
        let mut buf = [0.0; 256];
        let x = &mut buf[..pred.len()];
        for (a, &v) in x.iter_mut().zip(pred) {
            *a = sanitize_fit(v);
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
    fn assert_fit_identical(expected: &Fit, test: &Fit, what: &str) {
        assert_eq!(expected.h, test.h, "h: {what}");
        assert_eq!(
            expected.s.map(f64::to_bits),
            test.s.map(f64::to_bits),
            "s: {what}"
        );
        assert_eq!(
            expected.m.map(f64::to_bits),
            test.m.map(f64::to_bits),
            "m: {what}"
        );
        for d in [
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
            let mut truth = [0u8; 18];
            if let Some(w) = d {
                truth[16..].copy_from_slice(&w.to_le_bytes());
            }
            let a = d.map(|_| &truth[..]);
            let (mut eh, mut th) = ([0u8; 18], [0u8; 18]);
            expected.write(14, a, &mut eh);
            test.write(14, a, &mut th);
            assert_eq!(eh, th, "header: {what}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn wide_q6_peak_ties_subnormals_and_tile_predictions() {
        if !crate::strict_x86::has_avx512_coords() && !crate::strict_x86::has_avx2_coords() {
            return;
        }
        let check = |x: &[f64; 256], what: &str| {
            let expected = Fit::new_core(14, x);
            if crate::strict_x86::has_avx512_coords() {
                assert_fit_identical(&expected, &crate::strict_x86::fit_q6_wide_test(x), what);
            }
            if crate::strict_x86::has_avx2_coords() {
                assert_fit_identical(&expected, &crate::strict_x86::fit_q6_avx2_test(x), what);
            }
            assert_fit_identical(&expected, &Fit::new(14, x), what);
        };
        for j in 0..16 {
            for k in j + 1..16 {
                for sign in [-1.0, 1.0] {
                    // Earliest tied peak ranges over both ZMM vectors.
                    let x = std::array::from_fn(|i| {
                        let v = i % 16;
                        if v == j {
                            sign
                        } else if v == k {
                            -sign
                        } else {
                            ((v as i32 - 8) as f64) / 64.0
                        }
                    });
                    check(&x, "opposite signed peak tie");
                    // Raw extreme values have unequal magnitude but the
                    // same CLIPPED maximum: retain the first sanitized tie.
                    let mut clipped = x.map(|v| v * ((1u64 << 58) as f64));
                    for group in clipped.as_chunks_mut::<16>().0 {
                        group[j] = sign * f64::MAX / 4.0;
                        group[k] = -sign * f64::MAX / 2.0;
                    }
                    check(&clipped, "opposite clipped magnitude tie");
                }
            }
        }
        for n in 0..128u64 {
            let x = std::array::from_fn(|i| {
                f64::from_bits((n * (i % 16) as u64) / 15) * if i % 3 == 0 { -1.0 } else { 1.0 }
            });
            check(&x, "subnormal divisor rounding");
            check(&x.map(|v| -v), "negative subnormal divisor rounding");
        }
        for q in -32..32 {
            let v = (q as f64 + 0.5) / -32.0;
            let x = std::array::from_fn(|i| match i % 16 {
                0 => 1.0,
                1 => -1.0,
                2..=5 => v.next_down(),
                6..=9 => v,
                10..=13 => v.next_up(),
                14 => 0.0,
                _ => -0.0,
            });
            check(&x, "round ties even near integer threshold");
            check(&x.map(|v| -v), "negative round tie");
        }
        // Exercise finite half-derived W0..W3 on every physical format,
        // including max magnitude W2 factors and arbitrary finite W3 sides.
        let mut seed = 0x7923d55fu32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for bt in [2, 3, 6, 7, 8, 12, 13, 14] {
            let z = spec(bt).unwrap();
            for case in 0..16 {
                let base: Vec<u8> = (0..(1024 / z.block) * z.stride)
                    .map(|_| (next() >> 24) as u8)
                    .collect();
                let p = [0x7bffu16, 0xfbff, 0x8000, 1, 0x3c00][case % 5].to_le_bytes();
                for wm in 0..=3 {
                    let mut side = match wm {
                        0 => vec![],
                        1 => p.to_vec(),
                        2 => p.repeat(4 + 256),
                        _ => [p.as_slice(), &[4], &p.repeat(4 * (4 + 256))].concat(),
                    };
                    if case > 4 {
                        let skip = if wm == 3 { 3 } else { 0 };
                        for b in side[skip..].chunks_exact_mut(2) {
                            let w = [0x7bffu16, 0xfbff, 1, 0x8001, 0, 0x8000, 0x3c00, 0xbc00]
                                [(next() >> 29) as usize];
                            b.copy_from_slice(&w.to_le_bytes());
                        }
                    }
                    let mut out = [0.0; 1024];
                    crate::tile_kernel::predict(bt, wm, 1024, 256, &base, &side, &mut out).unwrap();
                    for x in out.as_chunks::<256>().0 {
                        check(x, "validated W0..W3");
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    #[ignore]
    fn avx512_q6_fit_and_writes_kernel_gate() {
        use std::hint::black_box;
        use std::time::Instant;
        if !crate::strict_x86::has_avx512_coords() {
            return;
        }
        let data =
            std::fs::read(std::env::var_os("WIDER_COORDS_FIXTURE").expect("WIDER_COORDS_FIXTURE"))
                .unwrap();
        let mut input = &data[..];
        let mut fixtures = vec![];
        while let Some((&bt, rest)) = input.split_first() {
            let z = spec(bt).unwrap();
            let mut x = [0.0; 256];
            let gain = half(rest);
            let b = &rest[2..2 + z.stride];
            let t = &rest[2 + z.stride..2 + z.stride + 210];
            dequant_blocks(bt, &z, b, &mut [Grid::default(); 16], &mut x);
            for v in &mut x {
                *v *= gain;
            }
            let truth: [u8; 18] = header(14, t, 18).try_into().unwrap();
            let expected = Fit::new_core(14, &x);
            let sse = crate::strict_x86::fit_q6_sse_test(&x);
            let wide = crate::strict_x86::fit_q6_wide_test(&x);
            assert_fit_identical(&expected, &sse, "real SSE");
            assert_fit_identical(&expected, &wide, "real wide");
            let (mut eh, mut th) = ([0; 18], [0; 18]);
            expected.write(14, Some(&truth), &mut eh);
            wide.write(14, Some(&truth), &mut th);
            assert_eq!(eh, th, "actual target anchor");
            fixtures.push((x, truth));
            input = &rest[2 + z.stride + 210..];
        }
        assert_eq!(fixtures.len(), 168);
        for (name, start, end) in [("mixed", 0, 40), ("embedding", 40, 168)] {
            let items = &fixtures[start..end];
            // Same >=8.38M weighted points per variant as coordinate gate.
            let reps = 32768usize.div_ceil(items.len());
            let run = |wide: bool| {
                let start = Instant::now();
                let cpu = crate::strict_x86::kernel_cpu_time();
                if wide {
                    for _ in 0..reps {
                        for (x, truth) in items {
                            let fit = crate::strict_x86::fit_q6_wide_test(black_box(x));
                            let (mut plain, mut anchored) = ([0u8; 18], [0u8; 18]);
                            fit.write(14, None, &mut plain);
                            fit.write(14, Some(black_box(truth)), &mut anchored);
                            black_box((plain, anchored));
                        }
                    }
                } else {
                    for _ in 0..reps {
                        for (x, truth) in items {
                            let fit = crate::strict_x86::fit_q6_sse_test(black_box(x));
                            let (mut plain, mut anchored) = ([0u8; 18], [0u8; 18]);
                            fit.write(14, None, &mut plain);
                            fit.write(14, Some(black_box(truth)), &mut anchored);
                            black_box((plain, anchored));
                        }
                    }
                }
                (
                    crate::strict_x86::kernel_cpu_time() - cpu,
                    start.elapsed().as_secs_f64(),
                )
            };
            black_box(run(false));
            black_box(run(true));
            for i in 0..7 {
                let (a, b) = if i % 2 == 0 {
                    (run(false), run(true))
                } else {
                    let b = run(true);
                    (run(false), b)
                };
                println!(
                    "WIDE_Q6_FIT,{name},{i},{},a_cpu={:.9},b_cpu={:.9},a_wall={:.9},b_wall={:.9}",
                    items.len() * 256 * reps,
                    a.0,
                    b.0,
                    a.1,
                    b.1
                );
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    #[ignore]
    fn avx2_q6_fit_and_writes_kernel_gate() {
        use std::hint::black_box;
        use std::time::Instant;
        if !crate::strict_x86::has_avx2_coords() {
            return;
        }
        let data =
            std::fs::read(std::env::var_os("WIDER_COORDS_FIXTURE").expect("WIDER_COORDS_FIXTURE"))
                .unwrap();
        let mut input = &data[..];
        let mut fixtures = vec![];
        while let Some((&bt, rest)) = input.split_first() {
            let z = spec(bt).unwrap();
            let mut x = [0.0; 256];
            let gain = half(rest);
            let b = &rest[2..2 + z.stride];
            let t = &rest[2 + z.stride..2 + z.stride + 210];
            dequant_blocks(bt, &z, b, &mut [Grid::default(); 16], &mut x);
            for v in &mut x {
                *v *= gain;
            }
            let truth: [u8; 18] = header(14, t, 18).try_into().unwrap();
            let expected = Fit::new_core(14, &x);
            let sse = crate::strict_x86::fit_q6_sse_test(&x);
            let wide = crate::strict_x86::fit_q6_avx2_test(&x);
            assert_fit_identical(&expected, &sse, "real SSE");
            assert_fit_identical(&expected, &wide, "real wide");
            let (mut eh, mut th) = ([0; 18], [0; 18]);
            expected.write(14, Some(&truth), &mut eh);
            wide.write(14, Some(&truth), &mut th);
            assert_eq!(eh, th, "actual target anchor");
            fixtures.push((x, truth));
            input = &rest[2 + z.stride + 210..];
        }
        assert_eq!(fixtures.len(), 168);
        for (name, start, end) in [("mixed", 0, 40), ("embedding", 40, 168)] {
            let items = &fixtures[start..end];
            // Same >=8.38M weighted points per variant as coordinate gate.
            let reps = 32768usize.div_ceil(items.len());
            let run = |wide: bool| {
                let start = Instant::now();
                let cpu = crate::strict_x86::kernel_cpu_time();
                if wide {
                    for _ in 0..reps {
                        for (x, truth) in items {
                            let fit = crate::strict_x86::fit_q6_avx2_test(black_box(x));
                            let (mut plain, mut anchored) = ([0u8; 18], [0u8; 18]);
                            fit.write(14, None, &mut plain);
                            fit.write(14, Some(black_box(truth)), &mut anchored);
                            black_box((plain, anchored));
                        }
                    }
                } else {
                    for _ in 0..reps {
                        for (x, truth) in items {
                            let fit = crate::strict_x86::fit_q6_sse_test(black_box(x));
                            let (mut plain, mut anchored) = ([0u8; 18], [0u8; 18]);
                            fit.write(14, None, &mut plain);
                            fit.write(14, Some(black_box(truth)), &mut anchored);
                            black_box((plain, anchored));
                        }
                    }
                }
                (
                    crate::strict_x86::kernel_cpu_time() - cpu,
                    start.elapsed().as_secs_f64(),
                )
            };
            black_box(run(false));
            black_box(run(true));
            for i in 0..7 {
                let (a, b) = if i % 2 == 0 {
                    (run(false), run(true))
                } else {
                    let b = run(true);
                    (run(false), b)
                };
                println!(
                    "AVX2_Q6_FIT,{name},{i},{},a_cpu={:.9},b_cpu={:.9},a_wall={:.9},b_wall={:.9}",
                    items.len() * 256 * reps,
                    a.0,
                    b.0,
                    a.1,
                    b.1
                );
            }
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
            let accelerated = crate::strict_x86::fit_q6_sse_test(&x);
            if crate::strict_x86::has_avx512_coords() {
                let wide = crate::strict_x86::fit_q6_wide_test(&x);
                assert_fit_identical(&scalar, &wide, "arbitrary");
            }
            if crate::strict_x86::has_avx2_coords() {
                let wide = crate::strict_x86::fit_q6_avx2_test(&x);
                assert_fit_identical(&scalar, &wide, "AVX2 arbitrary");
            }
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

    #[cfg(target_arch = "x86_64")]
    fn same_k_cell_fit(t: u8, x: &[f64; 256]) {
        let a = Fit::new_core(t, x);
        let b = crate::strict_x86::fit_k_cells_test(t, x);
        let dispatched = Fit::new(t, x);
        for other in [b, dispatched] {
            assert_eq!(a.h, other.h, "half t={t}");
            assert_eq!(
                a.s.map(f64::to_bits),
                other.s.map(f64::to_bits),
                "scale t={t}"
            );
            assert_eq!(
                a.m.map(f64::to_bits),
                other.m.map(f64::to_bits),
                "offset t={t}"
            );
            let anchors = [0, 0x8000, 1, 0x8001, 0x3c00, 0xbc00, 0x7e55, 0xfc00, 0x7bff];
            for d in anchors {
                for dm in anchors {
                    let mut anchor = [0u8; 16];
                    anchor[..2].copy_from_slice(&(d as u16).to_le_bytes());
                    anchor[2..4].copy_from_slice(&(dm as u16).to_le_bytes());
                    for truth in [None, Some(anchor.as_slice())] {
                        let mut h0 = [0u8; 16];
                        let mut h1 = [0u8; 16];
                        a.write(t, truth, &mut h0);
                        other.write(t, truth, &mut h1);
                        assert_eq!(h0, h1, "physical t={t} d={d} dm={dm}");
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn strict_k_cells_hostile_scalar_parity() {
        if !crate::strict_x86::has_avx2_coords() {
            return;
        }
        let mut seed = 0x36bf1a0d4a115a4bu64;
        for t in [12, 13] {
            let levels = if t == 12 { 15.0 } else { 31.0 };
            // Independent proof-review counterexamples: positive, signed-zero,
            // and negative-only extrema retain the +0 seed; tiny spans may
            // underflow the scale or round to one subnormal, requiring clamp.
            let u = f64::from_bits(1);
            let tiny = std::array::from_fn(|i| if i % 32 == 0 { -u } else { 0.0 });
            let scalar = Fit::new_core(t, &tiny);
            assert_eq!(scalar.s[0].to_bits(), 0);
            assert_eq!(scalar.m[0].to_bits(), 1);
            same_k_cell_fit(t, &tiny);
            let top = if t == 12 { 22u64 } else { 46u64 };
            let over = std::array::from_fn(|i| {
                if i % 32 == 0 {
                    f64::from_bits(top)
                } else {
                    f64::from_bits((i % 3) as u64)
                }
            });
            same_k_cell_fit(t, &over);
            for step in 0..3 {
                let halves = std::array::from_fn(|i| {
                    if i % 32 == 0 {
                        2.0 * levels
                    } else if i % 32 == 31 {
                        0.0
                    } else {
                        let v = 2.0 * ((i % 32) as f64 % levels) + 1.0;
                        f64::from_bits((v.to_bits() as i64 + step - 1) as u64)
                    }
                });
                same_k_cell_fit(t, &halves);
            }
            for case in 0..1024 {
                let x = std::array::from_fn(|j| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let z = (seed >> 32) as i32;
                    match case % 16 {
                        0 => f64::from_bits(seed),
                        1 => [
                            f64::NAN,
                            f64::INFINITY,
                            f64::NEG_INFINITY,
                            0.0,
                            -0.0,
                            1e100,
                            -1e100,
                            f64::from_bits(1),
                            -f64::from_bits(1),
                        ][j % 9],
                        2 => -0.0,
                        3 => f64::from_bits((j % 5) as u64),
                        4 => [-f64::from_bits(1), f64::from_bits(1)][j % 2],
                        5 => [-1e100, 1e100, 0.0, (1u64 << 60) as f64][j % 4],
                        6 => 0.5,
                        7 => -0.5,
                        8 | 9 | 10 => {
                            // Exactly unit slope from endpoints; weighted
                            // samples exercise ties and adjacent f64 values.
                            match j % 32 {
                                0 => 0.0,
                                31 => levels,
                                p => {
                                    let v = (p as f64 % levels) + 0.5;
                                    match case % 16 {
                                        8 => v,
                                        9 => f64::from_bits(v.to_bits() - 1),
                                        _ => f64::from_bits(v.to_bits() + 1),
                                    }
                                }
                            }
                        }
                        11 => (z as f64).abs() * 1e-9,
                        12 => -(z as f64).abs() * 1e-9,
                        13 => (z as f64) * 1e-100,
                        14 => (z as f64) * 1e9,
                        _ => (z as f64) * 0.00001,
                    }
                });
                same_k_cell_fit(t, &x);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "local retained real prediction input"]
    fn strict_k_cells_real_gate() {
        assert!(crate::strict_x86::has_avx2_coords());
        let data = std::fs::read(std::env::var_os("GDELTA_KCELLS_INPUT").unwrap()).unwrap();
        let (rows, tail) = data.as_chunks::<2048>();
        assert!(tail.is_empty() && !rows.is_empty());
        let inputs: Vec<[f64; 256]> = rows
            .iter()
            .map(|r| {
                std::array::from_fn(|j| f64::from_le_bytes(r[j * 8..j * 8 + 8].try_into().unwrap()))
            })
            .collect();
        let mode = std::env::var("GDELTA_KCELLS_MODE").unwrap_or("check".into());
        let t = std::env::var("GDELTA_KCELLS_TYPE")
            .ok()
            .map(|s| s.parse().unwrap())
            .unwrap_or(12u8);
        if mode == "check" {
            for x in &inputs {
                same_k_cell_fit(t, x);
            }
            println!("KCELL_CHECK {t} {}", inputs.len());
            return;
        }
        assert!(matches!(mode.as_str(), "A" | "B"));
        let repeats: usize = std::env::var("GDELTA_KCELLS_REPS")
            .unwrap_or("8".into())
            .parse()
            .unwrap();
        let now = std::time::Instant::now();
        let mut sum = 0u64;
        for _ in 0..repeats {
            for x in &inputs {
                let x = std::hint::black_box(x);
                let fit = if mode == "A" {
                    Fit::new_core(t, x)
                } else {
                    crate::strict_x86::fit_k_cells_test(t, x)
                };
                let f = std::hint::black_box(fit);
                sum = sum
                    .wrapping_add(f.s[0].to_bits())
                    .wrapping_add(f.m[7].to_bits());
            }
        }
        std::hint::black_box(sum);
        println!(
            "KCELL_TIMING {mode} {t} {} {} {}",
            inputs.len() * repeats,
            now.elapsed().as_nanos(),
            sum
        );
    }

    #[test]
    fn preserve_signed_first_peak_and_pairwise_order() {
        assert_eq!(peak(&[1.0, -4.0, 4.0]), -4.0);
        let mut a = [0.0; 16];
        a[..4].copy_from_slice(&[1e100, 1.0, -1e100, 1.0]);
        assert_eq!(sum16(&a), 0.0);
    }
}
