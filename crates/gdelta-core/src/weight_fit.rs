//! Deterministic encoder-only weight shortlist. Fits are hints; the encoder
//! compares complete coded sizes including the side. No BLAS, shared random
//! state, cross-tile reductions or allocation in the fitting loop.
#![forbid(unsafe_code)]

use crate::numeric::{ahalf, d2h, h2d, half};
use crate::quant;
use crate::wire::{is_quant, type_info, MAXE};
use crate::{GdeltaError, Result};

const BAD_TILE: GdeltaError = GdeltaError::InvalidArg("invalid weight tile");

fn elements(ty: u8, raw: &[u8]) -> Result<usize> {
    let info = type_info(ty)?;
    if !raw.len().is_multiple_of(info.stride) || raw.len() / info.stride > MAXE / info.block {
        return Err(BAD_TILE);
    }
    Ok(raw.len() / info.stride * info.block)
}

/// Dequantize the eight supported quant types and the encoder's three float
/// types. Nonfinite scalars (or quantizer pairs) contribute zero numerically.
pub fn dequantize(ty: u8, raw: &[u8], out: &mut [f64]) -> Result<()> {
    if elements(ty, raw)? != out.len() {
        return Err(BAD_TILE);
    }
    if is_quant(ty) {
        return quant::dequant(ty, raw, out);
    }
    for (dst, p) in out.iter_mut().zip(raw.chunks_exact(type_info(ty)?.stride)) {
        let x = match ty {
            0 => f32::from_le_bytes(p.try_into().unwrap()) as f64,
            1 => half(p),
            30 => f32::from_le_bytes([0, 0, p[0], p[1]]) as f64,
            _ => return Err(BAD_TILE),
        };
        *dst = if x.is_finite() { x } else { 0. };
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
pub struct WeightPick {
    pub wm: u8,
    /// Uncompressed wire bytes, including alpha and rank for w3.
    pub side: Vec<u8>,
}

/// Worker-owned, <= 27 MiB of payload. One scalar or identity candidate,
/// optional affine and at most two low ranks. Matrix side sizes are strictly
/// below n by construction. The x,y buffers become Q,Z after the ALS trial.
pub struct FitScratch {
    work: Vec<f64>,
    picks: [WeightPick; 4],
}

impl Default for FitScratch {
    fn default() -> Self {
        Self {
            work: vec![0.; 3 * MAXE],
            picks: std::array::from_fn(|i| WeightPick {
                wm: 0,
                side: Vec::with_capacity(if i == 0 { 2 } else { MAXE - 1 }),
            }),
        }
    }
}

fn gain(num: f64, den: f64) -> f64 {
    if den > 0. {
        (num / den).clamp(-65504., 65504.)
    } else {
        1.
    }
}

struct Rate {
    n: usize,
    e0: f64,
    baseline: f64,
}

impl Rate {
    fn saved(&self, energy: f64, side: usize) -> f64 {
        let n = self.n as f64;
        n.min(n / 16. * (self.e0 / energy.max(self.e0 * 1e-12)).log2()) - side as f64
    }
}

// Two exact ALS iterations. Form xy and xx on demand rather than keeping
// additional tile-size matrices. The rate test uses the rounded prediction.
fn affine(
    width: usize,
    x: &[f64],
    y: &[f64],
    scratch: &mut [f64],
    rate: &Rate,
    out: &mut WeightPick,
) -> bool {
    let rows = x.len() / width;
    let (a, rest) = scratch.split_at_mut(rows);
    let (b, rest) = rest.split_at_mut(width);
    let denom = &mut rest[..width];
    b.fill(1.);
    for _ in 0..2 {
        for ((xr, yr), ai) in x
            .chunks_exact(width)
            .zip(y.chunks_exact(width))
            .zip(a.iter_mut())
        {
            let (mut num, mut den) = (0., 0.);
            for j in 0..width {
                num += (xr[j] * yr[j]) * b[j];
                den += (xr[j] * xr[j]) * (b[j] * b[j]);
            }
            *ai = gain(num, den);
        }
        b.fill(0.);
        denom.fill(0.);
        for ((xr, yr), &ai) in x
            .chunks_exact(width)
            .zip(y.chunks_exact(width))
            .zip(a.iter())
        {
            let aa = ai * ai;
            for j in 0..width {
                b[j] += (xr[j] * yr[j]) * ai;
                denom[j] += (xr[j] * xr[j]) * aa;
            }
        }
        for j in 0..width {
            b[j] = gain(b[j], denom[j]);
        }
    }
    for scalar in a.iter_mut().chain(b.iter_mut()) {
        *scalar = h2d(ahalf(*scalar));
    }
    let mut err = 0.;
    for ((xr, yr), &ai) in x
        .chunks_exact(width)
        .zip(y.chunks_exact(width))
        .zip(a.iter())
    {
        for j in 0..width {
            let e = (xr[j] * ai) * b[j] - yr[j];
            err += e * e;
        }
    }
    let bytes = 2 * (rows + width);
    if rate.saved(err, bytes) <= rate.baseline + rate.n as f64 / 16. * (1.0_f64 / 0.985).log2() {
        return false;
    }
    out.wm = 2;
    out.side.clear();
    for &val in a.iter().chain(b.iter()) {
        out.side.extend_from_slice(&d2h(val).to_le_bytes());
    }
    true
}

// SplitMix64 and Box-Muller. Each tile starts at the same seed, independent
// of which worker picked it up. Uniform samples exclude both endpoints.
struct SketchRng(u64);

impl SketchRng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next() >> 12) as f64 + 0.5) / (1_u64 << 52) as f64
    }

    fn gaussian(&mut self, out: &mut [f64]) {
        for pair in out.chunks_mut(2) {
            let radius = (-2. * self.uniform().ln()).sqrt();
            let angle = std::f64::consts::TAU * self.uniform();
            pair[0] = radius * angle.cos();
            if pair.len() == 2 {
                pair[1] = radius * angle.sin();
            }
        }
    }

    // Floyd sampling without replacement, followed by physical row order.
    fn sample(&mut self, dst: &mut [usize], n: usize) {
        for i in 0..dst.len() {
            let end = n - dst.len() + i;
            let j = (self.next() % (end + 1) as u64) as usize;
            dst[i] = if dst[..i].contains(&j) { end } else { j };
        }
        dst.sort_unstable();
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

// Stable-rank screen on a small random submatrix. Reuse the start of Q's
// backing store before Q is formed. Only the lower Gram triangle is needed.
fn promising(rng: &mut SketchRng, delta: &[f64], width: usize, probe: &mut [f64]) -> bool {
    let rows = delta.len() / width;
    let (r, c) = (rows.min(96), width.min(192));
    let (mut ri, mut ci) = ([0; 96], [0; 192]);
    rng.sample(&mut ri[..r], rows);
    rng.sample(&mut ci[..c], width);
    let probe = &mut probe[..r * c];
    for (&i, row) in ri.iter().zip(probe.chunks_exact_mut(c)) {
        for (dst, &j) in row.iter_mut().zip(&ci) {
            *dst = delta[i * width + j];
        }
    }
    let (mut tr, mut energy) = (0., 0.);
    for (i, row) in probe.chunks_exact(c).enumerate() {
        for earlier in probe[..i * c].chunks_exact(c) {
            let v = dot(row, earlier);
            energy += 2. * (v * v);
        }
        let d = dot(row, row);
        tr += d;
        energy += d * d;
    }
    tr > 0. && energy > (1. / r as f64 + 1. / c as f64 + 0.002) * tr * tr
}

const MAX_ELL: usize = 20;
type Matrix = [[f64; MAX_ELL]; MAX_ELL];

// Two passes of modified Gram-Schmidt. A numerically dependent column has
// zero contribution to subsequent products, including in rank-one cases.
fn orthogonalize(q: &mut [f64], ell: usize) {
    for j in 0..ell {
        let length2 = |m: &[f64]| -> f64 { m.chunks_exact(ell).map(|r| r[j] * r[j]).sum() };
        let original = length2(q);
        for _ in 0..2 {
            for k in 0..j {
                let d: f64 = q.chunks_exact(ell).map(|r| r[k] * r[j]).sum();
                for row in q.chunks_exact_mut(ell) {
                    row[j] -= d * row[k];
                }
            }
        }
        let norm2 = length2(q);
        let scale = if norm2 > 1e-26 * original {
            norm2.sqrt().recip()
        } else {
            0.
        };
        for row in q.chunks_exact_mut(ell) {
            row[j] *= scale;
        }
    }
}

// Q = delta*Z or Z = delta^T*Q. A 128-column panel keeps the active part
// of Z <= 20 KiB and each update streams a contiguous segment of delta.
fn project_generic<const TRANSPOSE: bool>(
    delta: &[f64],
    width: usize,
    ell: usize,
    q: &mut [f64],
    z: &mut [f64],
) {
    if TRANSPOSE {
        z.fill(0.);
    } else {
        q.fill(0.);
    }
    for start in (0..width).step_by(128) {
        let end = width.min(start + 128);
        let panel = &mut z[start * ell..end * ell];
        for (row, qi) in delta.chunks_exact(width).zip(q.chunks_exact_mut(ell)) {
            for (&a, zj) in row[start..end].iter().zip(panel.chunks_exact_mut(ell)) {
                for k in 0..ell {
                    if TRANSPOSE {
                        zj[k] += a * qi[k];
                    } else {
                        qi[k] += a * zj[k];
                    }
                }
            }
        }
    }
}

// The full-rank shortlist normally uses ell=20. Expose that fixed lane count
// to LLVM and keep the output vector local for D*Z. Every lane still receives
// the same products in exactly the same ascending source order as the generic
// loop. There is no SIMD reduction, changed panel order, reassociation or FMA.
#[inline(always)]
pub(crate) fn project_fixed<const TRANSPOSE: bool, const E: usize>(
    delta: &[f64],
    width: usize,
    q: &mut [f64],
    z: &mut [f64],
) {
    if TRANSPOSE {
        z.fill(0.);
    } else {
        q.fill(0.);
    }
    let (q, qrest) = q.as_chunks_mut::<E>();
    let (z, zrest) = z.as_chunks_mut::<E>();
    debug_assert!(qrest.is_empty() && zrest.is_empty());
    for start in (0..width).step_by(128) {
        let end = width.min(start + 128);
        let panel = &mut z[start..end];
        for (row, qi) in delta.chunks_exact(width).zip(q.iter_mut()) {
            if TRANSPOSE {
                let input = *qi;
                for (&a, zj) in row[start..end].iter().zip(panel.iter_mut()) {
                    for k in 0..E {
                        zj[k] += a * input[k];
                    }
                }
            } else {
                let mut acc = *qi;
                for (&a, zj) in row[start..end].iter().zip(panel.iter()) {
                    for k in 0..E {
                        acc[k] += a * zj[k];
                    }
                }
                *qi = acc;
            }
        }
    }
}

fn project<const TRANSPOSE: bool>(
    delta: &[f64],
    width: usize,
    ell: usize,
    q: &mut [f64],
    z: &mut [f64],
) {
    if ell == 20 {
        #[cfg(target_arch = "x86_64")]
        if crate::strict_x86::project_ell20::<TRANSPOSE>(delta, width, q, z) {
            return;
        }
        project_fixed::<TRANSPOSE, 20>(delta, width, q, z);
    } else {
        project_generic::<TRANSPOSE>(delta, width, ell, q, z);
    }
}

// Cyclic Jacobi on S = B * B^T with B = Q^T * delta = Z^T. Columns of P
// become the left singular vectors. Keep both triangles explicitly symmetric.
#[allow(clippy::needless_range_loop)] // Coordinate rotations touch rows and columns.
fn diagonalize(z: &[f64], ell: usize) -> (Matrix, Matrix) {
    let mut s = [[0.; MAX_ELL]; MAX_ELL];
    let mut p = [[0.; MAX_ELL]; MAX_ELL];
    for row in z.chunks_exact(ell) {
        for a in 0..ell {
            for b in 0..=a {
                s[a][b] += row[a] * row[b];
            }
        }
    }
    for a in 0..ell {
        p[a][a] = 1.;
        for b in 0..a {
            s[b][a] = s[a][b];
        }
    }
    for _ in 0..50 {
        let mut changed = false;
        for a in 0..ell {
            for b in a + 1..ell {
                let (aa, bb, ab) = (s[a][a], s[b][b], s[a][b]);
                if ab.abs() <= 1e-14 * (aa * bb).abs().sqrt() {
                    continue;
                }
                let tau = (bb - aa) / (2. * ab);
                let t = (tau.abs() + tau.hypot(1.)).recip().copysign(tau);
                let c = (1. + t * t).sqrt().recip();
                let sn = t * c;
                let rotate = |u: f64, v: f64| (c * u - sn * v, sn * u + c * v);
                s[a][a] = aa - t * ab;
                s[b][b] = bb + t * ab;
                s[a][b] = 0.;
                s[b][a] = 0.;
                for k in 0..ell {
                    (p[k][a], p[k][b]) = rotate(p[k][a], p[k][b]);
                    if k != a && k != b {
                        (s[k][a], s[k][b]) = rotate(s[k][a], s[k][b]);
                        s[a][k] = s[k][a];
                        s[b][k] = s[k][b];
                    }
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (s, p)
}

struct Projection<'a> {
    q: &'a mut [f64],
    z: &'a mut [f64],
    ell: usize,
}

impl Projection<'_> {
    fn sketch(&mut self, delta: &[f64], width: usize, rng: &mut SketchRng) {
        rng.gaussian(self.z);
        // Initial projection and one power iteration, each with reduced QR.
        for _ in 0..2 {
            project::<false>(delta, width, self.ell, self.q, self.z);
            orthogonalize(self.q, self.ell);
            project::<true>(delta, width, self.ell, self.q, self.z);
        }
    }

    fn factors(&self, s: &Matrix, p: &Matrix, ids: &[usize], side: &mut Vec<u8>) {
        let leading = s[ids[0]][ids[0]].max(0.);
        // Rank-major U[r,R], then V[r,W]. V^T = P^T * B / sigma.
        for (matrix, right) in [(&*self.q, false), (&*self.z, true)] {
            for &k in ids {
                let sigma = s[k][k].max(0.).sqrt();
                let scale = sigma.sqrt();
                let active = s[k][k] > 1e-28 * leading;
                for row in matrix.chunks_exact(self.ell) {
                    let mut v = 0.;
                    if active {
                        for (h, &x) in row.iter().enumerate() {
                            v += x * p[h][k];
                        }
                        if right {
                            v /= sigma;
                        }
                    }
                    side.extend_from_slice(&ahalf(v * scale).to_le_bytes());
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lowrank(
    delta: &[f64],
    width: usize,
    e1: f64,
    alpha: u16,
    rate: &Rate,
    q: &mut [f64],
    z: &mut [f64],
    out: &mut [WeightPick],
) -> usize {
    let rows = delta.len() / width;
    let side_len = |rank: usize| 3 + 2 * rank * (rows + width);
    let max_dim = rows.min(width);
    let Some(max_rank) = [16, 8, 4, 2, 1]
        .into_iter()
        .find(|&r| r <= max_dim && side_len(r) < rate.n)
    else {
        return 0;
    };
    let mut rng = SketchRng(0x4747_5546);
    if max_dim > 16 && !promising(&mut rng, delta, width, q) {
        return 0;
    }
    // ell <= min(rows, width), so both matrix products fit the old x/y.
    let ell = (max_rank + 4).min(max_dim);
    let mut sketch = Projection {
        q: &mut q[..rows * ell],
        z: &mut z[..width * ell],
        ell,
    };
    sketch.sketch(delta, width, &mut rng);
    let (s, p) = diagonalize(sketch.z, ell);
    let mut ids: [usize; MAX_ELL] = std::array::from_fn(|i| i);
    ids[..ell].sort_unstable_by(|&a, &b| s[b][b].total_cmp(&s[a][a]).then(a.cmp(&b)));

    let mut captured = 0.;
    let mut best = [(rate.baseline, 0); 2];
    for (i, &k) in ids[..max_rank].iter().enumerate() {
        captured += s[k][k].max(0.);
        let r = i + 1;
        if r.is_power_of_two() {
            let score = rate.saved((e1 - captured).max(0.), side_len(r));
            if score > best[1].0 {
                best[1] = (score, r);
                if score > best[0].0 {
                    best.swap(0, 1);
                }
            }
        }
    }
    let mut count = 0;
    for (score, rank) in best {
        if rank == 0 || score < best[0].0 - 0.0025 * rate.n as f64 {
            break;
        }
        let pick = &mut out[count];
        pick.wm = 3;
        pick.side.clear();
        pick.side.extend_from_slice(&alpha.to_le_bytes());
        pick.side.push(rank as u8);
        sketch.factors(&s, &p, &ids[..rank], &mut pick.side);
        debug_assert_eq!(pick.side.len(), side_len(rank));
        count += 1;
    }
    count
}

/// Return candidates borrowing this worker's scratch. Width zero or a partial
/// row suppresses matrix modes. Both inputs must be complete quantized blocks.
#[allow(clippy::too_many_arguments)]
pub fn weight_fit<'a>(
    scratch: &'a mut FitScratch,
    bt: u8,
    t: u8,
    base: &[u8],
    data: &[u8],
    width: u32,
    no_affine: bool,
    no_lowrank: bool,
) -> Result<&'a [WeightPick]> {
    if !is_quant(bt) || !is_quant(t) {
        return Err(BAD_TILE);
    }
    let n = elements(t, data)?;
    if n == 0 || n != elements(bt, base)? {
        return Err(BAD_TILE);
    }
    let (x, rest) = scratch.work[..3 * n].split_at_mut(n);
    let (y, delta) = rest.split_at_mut(n);
    dequantize(bt, base, x)?;
    dequantize(t, data, y)?;
    let out = &mut scratch.picks;
    out[0].wm = 0;
    out[0].side.clear();
    let (mut num, mut den, mut e0) = (0., 0., 0.);
    for i in 0..n {
        num += x[i] * y[i];
        den += x[i] * x[i];
        let d = y[i] - x[i];
        e0 += d * d;
    }
    if e0 == 0. {
        return Ok(&out[..1]);
    }
    let h = ahalf(gain(num, den));
    let alpha = h2d(h);
    let mut e1 = 0.;
    for i in 0..n {
        let d = y[i] - alpha * x[i];
        e1 += d * d;
    }
    let mut rate = Rate {
        n,
        e0,
        baseline: 0.,
    };
    let score = rate.saved(e1, 2);
    if score > 0. {
        out[0].wm = 1;
        out[0].side.extend_from_slice(&h.to_le_bytes());
        rate.baseline = score;
    }
    let width = width as usize;
    if width == 0
        || !n.is_multiple_of(width)
        || e1 == 0.
        || (no_affine && no_lowrank)
        || 2 * (n / width + width) >= n
    {
        return Ok(&out[..1]);
    }
    let mut count = 1;
    if !no_affine && affine(width, x, y, delta, &rate, &mut out[count]) {
        count += 1;
    }
    if !no_lowrank {
        for i in 0..n {
            delta[i] = y[i] - alpha * x[i];
        }
        count += lowrank(delta, width, e1, h, &rate, x, y, &mut out[count..]);
    }
    Ok(&out[..count])
}

#[cfg(test)]
mod tests {
    use super::*;
    fn projection_bits_equal(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "lane {i}: {x} != {y}");
        }
    }

    fn input_matrix(n: usize, rng: &mut SketchRng) -> Vec<f64> {
        (0..n)
            .map(|i| match i % 251 {
                0 => -0.0,
                1 => f64::from_bits(1),
                2 => -f64::from_bits(1),
                _ => (rng.next() as i32) as f64 / 134217728.0,
            })
            .collect()
    }

    #[test]
    fn fixed_projection_is_bit_exact() {
        let mut rng = SketchRng(0x6534_3521_5eab_42d3);
        for (rows, width) in [
            (1, 1),
            (17, 127),
            (33, 128),
            (43, 129),
            (96, 257),
            (128, 1024),
            (256, 4096),
        ] {
            let delta = input_matrix(rows * width, &mut rng);
            let q0 = input_matrix(rows * MAX_ELL, &mut rng);
            let z0 = input_matrix(width * MAX_ELL, &mut rng);
            let (mut q, mut z) = (q0.clone(), z0.clone());
            let (mut qd, mut zd) = (q0.clone(), z0.clone());
            let (mut qr, mut zr) = (q0, z0);
            project_fixed::<false, MAX_ELL>(&delta, width, &mut q, &mut z);
            project_generic::<false>(&delta, width, MAX_ELL, &mut qr, &mut zr);
            projection_bits_equal(&q, &qr);
            projection_bits_equal(&z, &zr);
            project::<false>(&delta, width, MAX_ELL, &mut qd, &mut zd);
            projection_bits_equal(&qd, &qr);
            projection_bits_equal(&zd, &zr);
            project_fixed::<true, MAX_ELL>(&delta, width, &mut q, &mut z);
            project_generic::<true>(&delta, width, MAX_ELL, &mut qr, &mut zr);
            projection_bits_equal(&q, &qr);
            projection_bits_equal(&z, &zr);
            project::<true>(&delta, width, MAX_ELL, &mut qd, &mut zd);
            projection_bits_equal(&qd, &qr);
            projection_bits_equal(&zd, &zr);
        }
    }

    #[test]
    fn fixed_sketch_and_lowrank_side_match_generic() {
        let rows = 96;
        let width = 192;
        let ell = MAX_ELL;
        for rank in [1, 2, 4, 8, 16] {
            let sign = |i: usize, k: usize| {
                if (i & k).count_ones().is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                }
            };
            let delta = (0..rows)
                .flat_map(|i| {
                    (0..width).map(move |j| (0..rank).map(|k| sign(i, k) * sign(j, k)).sum())
                })
                .collect::<Vec<f64>>();
            let (mut q, mut z) = (vec![0.; rows * ell], vec![0.; width * ell]);
            let (mut qr, mut zr) = (q.clone(), z.clone());
            let mut rng = SketchRng(0x4747_5546);
            let mut rng_ref = SketchRng(rng.0);
            let mut p = Projection {
                q: &mut q,
                z: &mut z,
                ell,
            };
            p.sketch(&delta, width, &mut rng);
            rng_ref.gaussian(&mut zr);
            for _ in 0..2 {
                project_generic::<false>(&delta, width, ell, &mut qr, &mut zr);
                orthogonalize(&mut qr, ell);
                project_generic::<true>(&delta, width, ell, &mut qr, &mut zr);
            }
            let pref = Projection {
                q: &mut qr,
                z: &mut zr,
                ell,
            };
            projection_bits_equal(p.q, pref.q);
            projection_bits_equal(p.z, pref.z);
            assert_eq!(rng.0, rng_ref.0);
            let (s, u) = diagonalize(p.z, ell);
            let (sr, ur) = diagonalize(pref.z, ell);
            let mut ids: [usize; MAX_ELL] = std::array::from_fn(|i| i);
            ids.sort_unstable_by(|&a, &b| s[b][b].total_cmp(&s[a][a]).then(a.cmp(&b)));
            for i in 0..ell {
                projection_bits_equal(&s[i], &sr[i]);
                projection_bits_equal(&u[i], &ur[i]);
            }
            let mut side = vec![0, 0x3c, rank as u8];
            let mut reference = side.clone();
            p.factors(&s, &u, &ids[..rank], &mut side);
            pref.factors(&sr, &ur, &ids[..rank], &mut reference);
            assert_eq!(side, reference);
            assert_eq!(side.len(), 3 + 2 * rank * (rows + width));
        }
    }

    #[test]
    #[ignore = "isolated RAM timing only"]
    fn fixed_projection_microbenchmark() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};
        #[cfg(target_arch = "x86_64")]
        eprintln!("AVX={}", std::is_x86_feature_detected!("avx"));
        let mut rng = SketchRng(0x7452_1533_2dce_1142);
        for (rows, width) in [(1024, 1024), (512, 2048), (256, 4096)] {
            let delta = input_matrix(rows * width, &mut rng);
            let q0 = input_matrix(rows * MAX_ELL, &mut rng);
            let z0 = input_matrix(width * MAX_ELL, &mut rng);
            for trans in [false, true] {
                let mut matrices: [(Vec<f64>, Vec<f64>); 3] =
                    std::array::from_fn(|_| (q0.clone(), z0.clone()));
                let mut times = [[Duration::ZERO; 7]; 3];
                for rep in 0..8 {
                    for which in [rep % 3, (rep + 1) % 3, (rep + 2) % 3] {
                        let (q, z) = &mut matrices[which];
                        let then = Instant::now();
                        match (which, trans) {
                            (0, false) => {
                                project_generic::<false>(black_box(&delta), width, MAX_ELL, q, z)
                            }
                            (0, true) => {
                                project_generic::<true>(black_box(&delta), width, MAX_ELL, q, z)
                            }
                            (1, false) => {
                                project_fixed::<false, MAX_ELL>(black_box(&delta), width, q, z)
                            }
                            (1, true) => {
                                project_fixed::<true, MAX_ELL>(black_box(&delta), width, q, z)
                            }
                            (2, false) => project::<false>(black_box(&delta), width, MAX_ELL, q, z),
                            (2, true) => project::<true>(black_box(&delta), width, MAX_ELL, q, z),
                            _ => unreachable!(),
                        }
                        black_box(&*q);
                        black_box(&*z);
                        let t = then.elapsed();
                        if rep > 0 {
                            times[which][rep - 1] = t;
                        }
                    }
                    for i in 1..=2 {
                        projection_bits_equal(&matrices[0].0, &matrices[i].0);
                        projection_bits_equal(&matrices[0].1, &matrices[i].1);
                    }
                }
                for t in &mut times {
                    t.sort();
                }
                let [before, fixed, dispatch] = times.map(|t| t[3].as_secs_f64());
                eprintln!("PROJ rows={rows} width={width} transpose={trans} generic_ms={:.3} fixed_ms={:.3} dispatch_ms={:.3} fixed_reduction_pct={:.2} dispatch_reduction_pct={:.2}",before*1000.,fixed*1000.,dispatch*1000.,(1.-fixed/before)*100.,(1.-dispatch/before)*100.);
            }
        }
    }

    fn q8(rows: usize, width: usize, f: impl Fn(usize, usize) -> i8) -> Vec<u8> {
        let mut data = vec![];
        for i in 0..rows {
            for j in 0..width {
                if j % 32 == 0 {
                    data.extend_from_slice(&0x3c00u16.to_le_bytes());
                }
                data.push(f(i, j) as u8);
            }
        }
        data
    }

    #[test]
    fn scalar_affine_and_partial_rows() {
        let (rows, w) = (64, 128);
        let x = q8(rows, w, |_, _| 1);
        let y = q8(rows, w, |_, _| -2);
        let mut scratch = FitScratch::default();
        let picks = weight_fit(&mut scratch, 8, 8, &x, &x, w as u32, false, false).unwrap();
        assert_eq!(picks.len(), 1);
        assert_eq!(picks[0].wm, 0);
        assert!(picks[0].side.is_empty());
        let picks = weight_fit(&mut scratch, 8, 8, &x, &y, w as u32, false, false).unwrap();
        assert_eq!(picks.len(), 1);
        assert_eq!(picks[0].wm, 1);
        assert_eq!(picks[0].side, [0, 0xc0]);

        let f = |i: usize, j: usize| ((i % 4 + 1) * (j % 3 + 1)) as i8;
        let y = q8(rows, w, f);
        let picks = weight_fit(&mut scratch, 8, 8, &x, &y, w as u32, false, true).unwrap();
        assert_eq!(picks.len(), 2);
        assert_eq!(picks[1].wm, 2);
        let side = &picks[1].side;
        assert_eq!(side.len(), 2 * (rows + w));
        for i in 0..rows {
            for j in 0..w {
                let got = half(&side[2 * i..]) * half(&side[2 * (rows + j)..]);
                assert!((got - f64::from(f(i, j))).abs() < 0.01);
            }
        }
        for (width, off) in [(0, false), (123, false), (128, true)] {
            let picks = weight_fit(&mut scratch, 8, 8, &x, &y, width, off, off).unwrap();
            assert_eq!(picks.len(), 1);
        }
        assert!(weight_fit(&mut scratch, 8, 8, &x, &y[1..], 128, true, true).is_err());
    }

    #[test]
    fn all_low_ranks_reconstruct_and_repeat() {
        let (rows, width) = (96, 192);
        let mut scratch = FitScratch::default();
        let x = q8(rows, width, |_, _| 0);
        let sign = |i: usize, k: usize| {
            if (i & k).count_ones().is_multiple_of(2) {
                1i8
            } else {
                -1
            }
        };
        // Orthogonal +/-1 factors with repeated singular values. Check the
        // actual product, not arbitrary eigenvector signs or basis choices.
        for rank in [1, 2, 4, 8, 16] {
            let f = |i: usize, j: usize| (0..rank).map(|k| sign(i, k) * sign(j, k)).sum();
            let y = q8(rows, width, f);
            let fit = |scratch: &mut FitScratch| {
                let picks = weight_fit(scratch, 8, 8, &x, &y, width as u32, true, false).unwrap();
                let pick = picks.iter().find(|p| p.wm == 3).unwrap();
                pick.side.clone()
            };
            let side = fit(&mut scratch);
            assert_eq!(side, fit(&mut scratch));
            assert_eq!(side.len(), 3 + 2 * rank * (rows + width));
            assert_eq!(side[..3], [0, 0x3c, rank as u8]);
            let mut energy = 0.;
            for i in 0..rows {
                for j in 0..width {
                    let mut value = 0.;
                    for k in 0..rank {
                        let u = half(&side[3 + 2 * (k * rows + i)..]);
                        let v = half(&side[3 + 2 * (rank * rows + k * width + j)..]);
                        value += u * v;
                    }
                    energy += (value - f64::from(f(i, j))).powi(2);
                }
            }
            assert!(
                energy < 1e-6 * (rows * width * rank) as f64,
                "r={rank}, error={energy}"
            );
        }
    }

    #[test]
    fn float_alias_samples_neutralize_nonfinite() {
        let mut v = [0.; 3];
        for (ty, parts) in [
            (0, vec![0, 0, 128, 63, 0, 0, 128, 127, 0, 0, 192, 255]),
            (1, vec![0, 60, 0, 124, 0, 254]),
            (30, vec![128, 63, 128, 127, 192, 255]),
        ] {
            dequantize(ty, &parts, &mut v).unwrap();
            assert_eq!(v, [1., 0., 0.]);
        }
    }
}
