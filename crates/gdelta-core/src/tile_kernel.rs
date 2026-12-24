//! Bounded-memory tile transforms. Row, stripe and 256-element boundaries
//! are all whole blocks of *both* types. Only the tiny current chunk lives
//! in floating-point; all long-lived buffers belong to the caller.
#![forbid(unsafe_code)]
// These slice-oriented entry points deliberately mirror the frozen kernels.
#![allow(clippy::too_many_arguments)]

use crate::{
    numeric::{ahalf, bad, decode_zigmod, half, key, ratio, rnd, unkey, word},
    quant::{self, spec, Fit, Grid},
    rans::{self, StripeDecoder},
    wire::{QuantView, TypeInfo, MAXE},
    GdeltaError::Format,
    Result,
};

struct Tile<'a> {
    bt: u8,
    t: u8,
    b: TypeInfo,
    z: TypeInfo,
    wm: u8,
    width: usize,
    rows: usize,
    rank: usize,
    alpha: f64,
    base: &'a [u8],
    side: &'a [u8],
}

impl<'a> Tile<'a> {
    fn new(
        bt: u8,
        t: u8,
        wm: u8,
        n: usize,
        width: usize,
        base: &'a [u8],
        side: &'a [u8],
    ) -> Result<Self> {
        let (b, z) = (spec(bt)?, spec(t)?);
        if !(1..=MAXE).contains(&n)
            || !(1..=n).contains(&width)
            || !n.is_multiple_of(width)
            || !width.is_multiple_of(b.block)
            || !width.is_multiple_of(z.block)
            || base.len() != n / b.block * b.stride
        {
            return Err(Format("invalid quantized tile dimensions"));
        }
        let rows = n / width;
        let (rank, params) = if wm == 3 {
            let Some((prefix, rest)) = side.split_first_chunk::<3>() else {
                return Err(Format("short low-rank coefficient header"));
            };
            let r = usize::from(prefix[2]);
            if !matches!(r, 1 | 2 | 4 | 8 | 16) || r > rows || r > width || bad(word(prefix)) {
                return Err(Format("invalid rank or low-rank gain"));
            }
            (r, rest)
        } else {
            (0, side)
        };
        let size = match wm {
            0 => 0,
            1 => 2,
            2 => 2 * (rows + width),
            3 => 2 * rank * (rows + width),
            _ => return Err(Format("unknown weight mode")),
        };
        if params.len() != size || params.as_chunks::<2>().0.iter().any(|p| bad(word(p))) {
            return Err(Format("invalid weight parameters"));
        }
        let alpha = if wm == 1 || wm == 3 { half(side) } else { 1.0 };
        Ok(Self {
            bt,
            t,
            b,
            z,
            wm,
            width,
            rows,
            rank,
            alpha,
            base,
            side: params,
        })
    }

    #[inline]
    fn chunk(&self, i: usize, end: usize) -> usize {
        (end - i).min(self.width - i % self.width).min(256)
    }

    #[inline]
    fn predict(&self, i: usize, x: &mut [f64], grid: &mut [Grid]) {
        let p = &self.base[i / self.b.block * self.b.stride..];
        quant::dequant_blocks(
            self.bt,
            &self.b,
            &p[..x.len() / self.b.block * self.b.stride],
            grid,
            x,
        );
        if self.wm == 0 {
            return;
        }
        let row = i / self.width;
        let col = i % self.width;
        if self.wm == 2 {
            let u = half(&self.side[2 * row..]);
            let v = &self.side[2 * (self.rows + col)..];
            for (a, b) in x.iter_mut().zip(v.as_chunks::<2>().0) {
                *a = (*a * u) * half(b);
            }
        } else {
            for a in x.iter_mut() {
                *a *= self.alpha;
            }
            for k in 0..self.rank {
                let u = half(&self.side[2 * (k * self.rows + row)..]);
                let v = &self.side[2 * (self.rank * self.rows + k * self.width + col)..];
                for (a, b) in x.iter_mut().zip(v.as_chunks::<2>().0) {
                    *a += u * half(b);
                }
            }
        }
    }

    fn base_header(&self, row: usize) -> &[u8] {
        if self.bt != self.t {
            return &[];
        }
        quant::header(self.t, &self.base[row * self.b.stride..], self.b.hs)
    }
}

/// The W0..W3 predictor used for conformance and diagnostics. Decode does
/// not materialize an entire prediction array.
pub fn predict(
    bt: u8,
    wm: u8,
    n: usize,
    width: usize,
    base: &[u8],
    side: &[u8],
    out: &mut [f64],
) -> Result<()> {
    let a = Tile::new(bt, bt, wm, n, width, base, side)?;
    if out.len() != n {
        return Err(Format("invalid predictor output length"));
    }
    let mut grid = [Grid::default(); 16];
    let mut i = 0;
    while i < n {
        let count = a.chunk(i, n);
        a.predict(i, &mut out[i..i + count], &mut grid);
        i += count;
    }
    Ok(())
}

/// Stage one: expand the half byte planes, recover *true* half bits and
/// prepare the predictions and contexts for the second entropy stream.
pub fn head_predict(
    bt: u8,
    t: u8,
    wm: u8,
    n: usize,
    width: usize,
    base: &[u8],
    side: &[u8],
    hm: u8,
    v: &[u8],
    h: &mut [u8],
    p: &mut [u8],
    c: &mut [u8],
) -> Result<()> {
    let a = Tile::new(bt, t, wm, n, width, base, side)?;
    let z = a.z;
    let mode = hm & 3;
    let sm = (hm >> 4) & 7;
    let rows = n / z.block;
    let cols = z.half_bytes;
    if hm & 12 == 12
        || sm > 4
        || (t < 12 && hm >= 16)
        || (bt != t && (mode | sm) & 1 != 0)
        || (mode == 3 && wm != 1)
        || h.len() != rows * z.hs
        || v.len() != rows * cols
        || (t >= 12 && (p.len() < rows * 16 || c.len() < rows * 16))
    {
        return Err(Format("invalid header mode or buffer length"));
    }
    let off = if t == 14 { 16 } else { 0 };
    let fitting = mode == 2 || sm == 2 || sm == 4;
    let mut x = [0.0; 256];
    let mut grids = [Grid::default(); 16];
    let mut i = 0;
    while i < n {
        let count = a.chunk(i, n);
        if fitting {
            a.predict(i, &mut x[..count], &mut grids);
        }
        for j in (0..count).step_by(z.block) {
            let row = (i + j) / z.block;
            let b = a.base_header(row);
            let dst = &mut h[row * z.hs..(row + 1) * z.hs];
            let fit = fitting.then(|| Fit::new(t, &x[j..j + z.block]));
            for k in (0..cols).step_by(2) {
                let d = off + k;
                let raw = u16::from_le_bytes([v[k * rows + row], v[(k + 1) * rows + row]]);
                let truth = if mode == 0 {
                    raw
                } else {
                    let predicted = match mode {
                        1 => word(&b[d..]),
                        2 => word(&fit.as_ref().ok_or(Format("missing header fit"))?.h[d..]),
                        _ => ahalf(a.alpha * half(&b[d..])),
                    };
                    unkey(decode_zigmod(raw, key(predicted), u16::MAX))
                };
                dst[d..d + 2].copy_from_slice(&truth.to_le_bytes());
            }
            if t < 12 {
                continue;
            }
            let pred = &mut p[16 * row..16 * (row + 1)];
            let ctx = &mut c[16 * row..16 * (row + 1)];
            match sm {
                0 => pred.fill(0),
                1 | 3 => quant::sub_block(t, b, pred),
                _ => fit
                    .as_ref()
                    .ok_or(Format("missing subscale fit"))?
                    .subscales(t, (sm == 4).then_some(&*dst), pred),
            }
            for (k, (symbol, class)) in pred.iter_mut().zip(ctx).enumerate() {
                let d = if t == 14 { 16 } else { (k / 8) * 2 };
                let mut value = if t == 14 {
                    i32::from(*symbol as i8)
                } else {
                    i32::from(*symbol)
                };
                if sm == 3 {
                    let r = ratio(f64::from(value) * half(&b[d..]), half(&dst[d..]));
                    value = if t == 14 {
                        rnd(r, -128, 127)
                    } else {
                        rnd(r, 0, 63)
                    };
                    *symbol = value as u8;
                }
                *class = if t == 14 {
                    q6_sub_context(value as i8)
                } else if sm == 3 {
                    d as u8 + u8::from(word(&b[d..]) != word(&dst[d..]))
                } else {
                    (k / 8) as u8
                };
            }
        }
        i += count;
    }
    Ok(())
}

#[inline]
fn q6_sub_context(value: i8) -> u8 {
    let m = value.unsigned_abs();
    u8::from(m >= 16) + u8::from(m >= 32) + u8::from(m >= 64)
}

/// Stage two: invert logical subscale deltas, packing only after validation.
pub fn head_restore(t: u8, n: usize, hm: u8, h: &mut [u8], p: &[u8], v: &[u8]) -> Result<()> {
    let z = spec(t)?;
    let sm = (hm >> 4) & 7;
    if t < 12
        || hm & 12 == 12
        || sm > 4
        || !(1..=MAXE).contains(&n)
        || !n.is_multiple_of(256)
        || h.len() != n / 256 * z.hs
        || p.len() != n / 16
        || v.len() != n / 16
    {
        return Err(Format("invalid subscale stream dimensions"));
    }
    for ((dst, pred), delta) in h
        .chunks_exact_mut(z.hs)
        .zip(p.as_chunks::<16>().0)
        .zip(v.as_chunks::<16>().0)
    {
        restore_sub_block(t, sm, dst, pred, delta)?;
    }
    Ok(())
}

#[inline]
fn restore_sub_block(
    t: u8,
    sm: u8,
    dst: &mut [u8],
    pred: &[u8; 16],
    delta: &[u8; 16],
) -> Result<()> {
    let mask = if t == 14 { 255 } else { 63 };
    let mut q = [0; 16];
    for j in 0..16 {
        if pred[j] > mask || delta[j] > mask {
            return Err(Format("subscale outside alphabet"));
        }
        q[j] = if sm == 0 {
            delta[j]
        } else {
            decode_zigmod(u16::from(delta[j]), u16::from(pred[j]), u16::from(mask)) as u8
        };
    }
    quant::store_sub(t, &q, dst);
    Ok(())
}

#[inline]
fn check_rm(rm: u8) -> Result<usize> {
    if rm > 15 || (rm & 4 != 0 && rm & 1 == 0) {
        return Err(Format("invalid rank mode"));
    }
    let phases = if rm & 4 != 0 {
        9
    } else if rm & 1 != 0 {
        5
    } else {
        1
    };
    Ok(phases * if rm & 2 != 0 { 4 } else { 1 })
}

#[inline]
fn scale_bin(rm: u8, sb: f64, st: f64) -> u8 {
    if rm & 2 == 0 {
        return 0;
    }
    let r = (sb / st).abs();
    u8::from(r >= 0.75) + u8::from(r >= 1.5) + u8::from(r >= 3.0)
}

#[inline(always)]
fn from_u(rm: u8, max: u8, u: f64, scale: u8) -> (u8, i8, u8) {
    let v = u.clamp(0.0, f64::from(max));
    let h = v.round_ties_even();
    if rm & 1 == 0 {
        return (h as u8, 1, scale);
    }
    let phi = v - h;
    let sign = if phi < 0.0 { -1 } else { 1 };
    let y = phi.abs() + f64::from(u != v);
    let p = u8::from(y >= 0.20) + u8::from(y >= 0.35) + u8::from(y >= 0.45) + u8::from(y > 0.50);
    let context = if rm & 4 != 0 {
        p + u8::from(y >= 0.10)
            + u8::from(y >= 0.28)
            + u8::from(y >= 0.40)
            + u8::from(y >= 0.48)
            + 9 * scale
    } else {
        p + 5 * scale
    };
    (h as u8, sign, context)
}

/// Return (center, preferred direction, context). max is the largest legal
/// unsigned code, not the alphabet size. The scale ratio excludes gains.
pub fn coordinate(rm: u8, max: u8, pred: f64, sb: f64, st: f64, at: f64) -> (u8, i8, u8) {
    if sb == 0.0 || st == 0.0 {
        return (0, 1, 0);
    }
    from_u(rm, max, (pred - at) / st, scale_bin(rm, sb, st))
}

#[inline]
pub fn forward(q: u8, h: u8, s: i8, max: u8) -> u8 {
    let (q, h, s, max) = (i32::from(q), i32::from(h), i32::from(s), i32::from(max));
    let v = q - h;
    let d = v.abs();
    let opp = if v > 0 { h } else { max - h };
    let near = d - 1 + i32::from(v * s < 0);
    if d == 0 {
        0
    } else {
        (d + near.min(opp)) as u8
    }
}

/// Compute 16 ranks in byte lanes. q, h are already legal codes, s is
/// +/-1. No approximation or extra histogram storage. The public
/// scalar forward function remains the independent reference.
#[inline]
fn forward16(out: &mut [u8; 16], q: &[u8; 16], h: &[u8; 16], s: &[i8; 16], max: u8) {
    for i in 0..16 {
        let (q, h) = (q[i], h[i]);
        let d = q.abs_diff(h);
        let opp = if q > h { h } else { max - h };
        // For nonzero d, the old v*s<0 predicate becomes an XOR.
        // At d=0 the saturated subtract returns zero for either sign.
        let wrong = (q < h) ^ (s[i] < 0);
        let near = d.saturating_sub(u8::from(!wrong));
        // d + opp = q or max-q, hence the final rank never overflows.
        out[i] = d + near.min(opp);
    }
}

#[inline]
pub fn inverse(rank: u8, h: u8, s: i8, max: u8) -> u8 {
    let (r, h, s, max) = (i32::from(rank), i32::from(h), i32::from(s), i32::from(max));
    let m = h.min(max - h);
    let delta = if r & 1 != 0 { (r + 1) / 2 } else { -(r / 2) };
    if r <= 2 * m {
        (h + s * delta) as u8
    } else if h < max - h {
        rank
    } else {
        (max - r) as u8
    }
}

/// Restore one vector-width group using byte arithmetic. All input codes
/// and centers are <= max, the sign is +/-1, and max is a legal alphabet
/// ceiling (15/31/63/255). The public scalar reference stays unchanged.
#[inline]
fn inverse16(q: &mut [u8; 16], h: &[u8; 16], s: &[i8; 16], max: u8) {
    for i in 0..16 {
        let (r, h) = (q[i], h[i]);
        let opp = max - h;
        // z is floor(r/2) for even ranks and -ceil(r/2) for odd ranks.
        // If sign is +1, negate z before adding it to the center.
        let z = (r >> 1) ^ (r & 1).wrapping_neg();
        let negate = !(s[i] >> 7) as u8;
        let near = h.wrapping_add((z ^ negate).wrapping_sub(negate));
        // On the truncated side of the alphabet, the mirrored index is
        // max-r. Since max is an all-ones bitmask, this is also max^r.
        let far = if h < opp { r } else { max ^ r };
        q[i] = if r <= 2 * h.min(opp) { near } else { far };
    }
}

pub(crate) struct Scratch {
    x: [f64; 256],
    gb: [Grid; 16],
    gt: [Grid; 16],
    q: [u8; 256],
    h: [u8; 256],
    sign: [i8; 256],
    ctx: [u8; 256],
}

impl Scratch {
    fn new() -> Self {
        Self {
            x: [0.0; 256],
            gb: [Grid::default(); 16],
            gt: [Grid::default(); 16],
            q: [0; 256],
            h: [0; 256],
            sign: [0; 256],
            ctx: [0; 256],
        }
    }

    #[inline]
    fn coords(&mut self, n: usize, rm: u8, max: u8) {
        #[cfg(target_arch = "x86_64")]
        if crate::strict_x86::coords(self, n, rm, max) {
            return;
        }
        self.coords_core(n, rm, max);
    }

    // AVX512 group traversal reuses the exact scalar scale-bin and zero checks.
    // The callback consumes full, disjoint 16-lane arrays, never arbitrary tails.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn coords_grouped(
        &mut self,
        n: usize,
        rm: u8,
        max: u8,
        mut group: impl FnMut(
            &[f64; 16],
            f64,
            f64,
            u8,
            u8,
            u8,
            &mut [u8; 16],
            &mut [i8; 16],
            &mut [u8; 16],
        ),
    ) {
        let x = self.x.as_chunks::<16>().0;
        let h = self.h.as_chunks_mut::<16>().0;
        let s = self.sign.as_chunks_mut::<16>().0;
        let c = self.ctx.as_chunks_mut::<16>().0;
        for g in 0..n / 16 {
            let sb = self.gb[g].step;
            let Grid { step: st, bias: at } = self.gt[g];
            if sb == 0.0 || st == 0.0 {
                h[g].fill(0);
                s[g].fill(1);
                c[g].fill(0);
                continue;
            }
            group(
                &x[g],
                st,
                at,
                rm,
                max,
                scale_bin(rm, sb, st),
                &mut h[g],
                &mut s[g],
                &mut c[g],
            );
        }
    }

    // Single arithmetic source for the baseline and feature-specific codegen.
    #[inline(always)]
    pub(crate) fn coords_core(&mut self, n: usize, rm: u8, max: u8) {
        let x = self.x.as_chunks::<16>().0;
        let h = self.h.as_chunks_mut::<16>().0;
        let s = self.sign.as_chunks_mut::<16>().0;
        let c = self.ctx.as_chunks_mut::<16>().0;
        for g in 0..n / 16 {
            let sb = self.gb[g].step;
            let Grid { step: st, bias: at } = self.gt[g];
            if sb == 0.0 || st == 0.0 {
                h[g].fill(0);
                s[g].fill(1);
                c[g].fill(0);
                continue;
            }
            let scale = scale_bin(rm, sb, st);
            for j in 0..16 {
                (h[g][j], s[g][j], c[g][j]) = from_u(rm, max, (x[g][j] - at) / st, scale);
            }
        }
    }
}

/// Encoder pass one. Histogram (if requested) uses 36 rows of k counts.
/// A plain and an anchored header can share one analytical fit.
pub fn prepare_ranks(
    bt: u8,
    t: u8,
    wm: u8,
    rm: u8,
    n: usize,
    width: usize,
    base: &[u8],
    side: &[u8],
    target: &[u8],
    ranks: &mut [u8],
    ctx: &mut [u8],
    mut hist: Option<&mut [u32]>,
    mut plain: Option<&mut [u8]>,
    mut anchored: Option<&mut [u8]>,
) -> Result<()> {
    check_rm(rm)?;
    let a = Tile::new(bt, t, wm, n, width, base, side)?;
    let z = a.z;
    let nh = n / z.block * z.hs;
    if target.len() != n / z.block * z.stride
        || ranks.len() != n
        || ctx.len() != n
        || plain.as_ref().is_some_and(|b| b.len() != nh)
        || anchored.as_ref().is_some_and(|b| b.len() != nh)
    {
        return Err(Format("invalid rank preparation dimensions"));
    }
    if let Some(h) = hist.as_deref_mut() {
        h.get_mut(..36 * z.k)
            .ok_or(Format("short rank histogram"))?
            .fill(0);
    }
    let max = (z.k - 1) as u8;
    let mut work = Scratch::new();
    let mut i = 0;
    while i < n {
        let count = a.chunk(i, n);
        a.predict(i, &mut work.x[..count], &mut work.gb);
        for j in (0..count).step_by(z.block) {
            let b = (i + j) / z.block;
            let packed = &target[b * z.stride..(b + 1) * z.stride];
            let truth = quant::header(t, packed, z.hs);
            quant::grid_block(t, truth, &mut work.gt[j / 16..]);
            quant::unpack_block(t, packed, &mut work.q[j..j + z.block]);
            if plain.is_some() || anchored.is_some() {
                let fit = Fit::new(t, &work.x[j..j + z.block]);
                if let Some(out) = plain.as_deref_mut() {
                    fit.write(t, None, &mut out[b * z.hs..(b + 1) * z.hs]);
                }
                if let Some(out) = anchored.as_deref_mut() {
                    fit.write(t, Some(truth), &mut out[b * z.hs..(b + 1) * z.hs]);
                }
            }
        }
        work.coords(count, rm, max);
        ctx[i..i + count].copy_from_slice(&work.ctx[..count]);
        // Every legal quant block and row is a multiple of 16. The
        // checked groups expose SIMD opportunities without new buffers.
        let (rank_groups, tail) = ranks[i..i + count].as_chunks_mut::<16>();
        if !tail.is_empty() {
            return Err(Format("unaligned quant rank group"));
        }
        for (((rank, q), h), s) in rank_groups
            .iter_mut()
            .zip(work.q.as_chunks::<16>().0)
            .zip(work.h.as_chunks::<16>().0)
            .zip(work.sign.as_chunks::<16>().0)
        {
            forward16(rank, q, h, s, max);
        }
        if let Some(h) = hist.as_deref_mut() {
            for (&c, &s) in work.ctx[..count].iter().zip(&ranks[i..i + count]) {
                h[usize::from(c) * z.k + usize::from(s)] += 1;
            }
        }
        i += count;
    }
    Ok(())
}

impl Tile<'_> {
    fn restore(
        &self,
        rm: u8,
        mut i: usize,
        end: usize,
        headers: &[u8],
        raw: &[u8],
        mut ans: Option<&mut StripeDecoder<'_>>,
        target: &mut [u8],
        work: &mut Scratch,
    ) -> Result<()> {
        let z = self.z;
        while i < end {
            let count = self.chunk(i, end);
            self.predict(i, &mut work.x[..count], &mut work.gb);
            let range = i / z.block..(i + count) / z.block;
            let h = &headers[range.start * z.hs..range.end * z.hs];
            self.restore_chunk(rm, i, count, h, raw, ans.as_deref_mut(), target, work)?;
            i += count;
        }
        Ok(())
    }

    #[inline]
    fn restore_chunk(
        &self,
        rm: u8,
        i: usize,
        count: usize,
        h: &[u8],
        raw: &[u8],
        ans: Option<&mut StripeDecoder<'_>>,
        target: &mut [u8],
        work: &mut Scratch,
    ) -> Result<()> {
        let z = self.z;
        let max = (z.k - 1) as u8;
        for (head, g) in h
            .chunks_exact(z.hs)
            .zip(work.gt.chunks_exact_mut(z.block / 16))
        {
            quant::grid_block(self.t, head, g);
        }
        work.coords(count, rm, max);
        let codes = &mut work.q[..count];
        if let Some(d) = ans {
            d.chunk(&work.ctx[..count], codes)?;
        } else {
            let ranks = &raw[i..i + count];
            if ranks.iter().any(|&r| r > max) {
                return Err(Format("rank outside alphabet"));
            }
            codes.copy_from_slice(ranks);
        }
        // All legal GGUF quant blocks and chunk/row boundaries are
        // multiples of 16. Iterate explicit groups so LLVM sees 16
        // independent byte operations instead of scalar i32 branches.
        let (qs, tail) = codes.as_chunks_mut::<16>();
        if !tail.is_empty() {
            return Err(Format("unaligned quant rank group"));
        }
        for ((q, h), s) in qs
            .iter_mut()
            .zip(work.h.as_chunks::<16>().0)
            .zip(work.sign.as_chunks::<16>().0)
        {
            inverse16(q, h, s, max);
        }
        let range = i / z.block..(i + count) / z.block;
        let out = &mut target[range.start * z.stride..range.end * z.stride];
        for ((head, q), dst) in h
            .chunks_exact(z.hs)
            .zip(codes.chunks_exact(z.block))
            .zip(out.chunks_exact_mut(z.stride))
        {
            quant::pack_block(self.t, head, q, dst);
        }
        Ok(())
    }
}

pub(crate) const Q6_FITTING_HEADER_MODE: u8 = 2 | (1 << 2) | (4 << 4) | 128;
pub(crate) const Q6_SUB_LUT_LEN: usize = 4 * 4096;

/// Common Q6_K path: fit each block once, then use the same prediction to
/// reconstruct both its true header and its weights. The half planes are
/// already decoded; the independent subscale stream consumes 16 symbols for
/// every 256 rank symbols. Every block stays inside both current stripes.
pub(crate) fn decode_fitting_q6(
    q: &QuantView<'_>,
    base: &[u8],
    side: &[u8],
    half_planes: &[u8],
    rank_lut: &mut [u32],
    sub_lut: &mut [u32],
    target: &mut [u8],
) -> Result<()> {
    let rows = check_rm(q.rm)?;
    let a = Tile::new(q.bt, q.t, q.wm, q.n, q.width as usize, base, side)?;
    let z = a.z;
    if q.t != 14
        || q.hm != Q6_FITTING_HEADER_MODE
        || q.rm & 8 == 0
        || q.blocks != q.n / z.block
        || half_planes.len() != 2 * q.blocks
        || target.len() != q.blocks * z.stride
    {
        return Err(Format("invalid fitting Q6_K tile"));
    }

    let mut sub = rans::Chunks::new(q.h2, 16 * q.blocks, 256, 4, sub_lut)?;
    let mut work = Scratch::new();
    rans::visit_stripes(q.ranks, q.n, z.k, rows, rank_lut, |start, end, ranks| {
        for i in (start..end).step_by(256) {
            a.predict(i, &mut work.x, &mut work.gb);
            let fit = Fit::new(q.t, &work.x);
            let block = i / 256;
            let raw = u16::from_le_bytes([half_planes[block], half_planes[block + q.blocks]]);
            let truth = unkey(decode_zigmod(raw, key(word(&fit.h[16..])), u16::MAX));
            let mut header = [0; 18];
            header[16..].copy_from_slice(&truth.to_le_bytes());
            let mut pred = [0; 16];
            fit.subscales(q.t, Some(&header), &mut pred);
            let ctx = pred.map(|v| q6_sub_context(v as i8));
            let mut delta = [0; 16];
            sub.read(&ctx, &mut delta)?;
            restore_sub_block(q.t, 4, &mut header, &pred, &delta)?;
            a.restore_chunk(q.rm, i, 256, &header, &[], Some(ranks), target, &mut work)?;
        }
        Ok(())
    })?;
    sub.finish()
}

/// Decode mode-2 Q4_0/Q5_0/Q8_0 in one prediction pass. Half deltas have
/// already been entropy-decoded into two byte planes. No subscale stream is
/// present; the target grid must be built from the restored half (not the fit).
pub(crate) fn decode_fitting_symmetric(
    q: &QuantView<'_>,
    base: &[u8],
    side: &[u8],
    half_planes: &[u8],
    body: &[u8],
    lut: &mut [u32],
    target: &mut [u8],
) -> Result<()> {
    let rows = check_rm(q.rm)?;
    let a = Tile::new(q.bt, q.t, q.wm, q.n, q.width as usize, base, side)?;
    if !matches!(q.t, 2 | 6 | 8)
        || !matches!(q.hm, 2 | 6 | 10)
        || q.blocks != q.n / 32
        || half_planes.len() != 2 * q.blocks
        || !q.h2.is_empty()
        || target.len() != q.blocks * a.z.stride
    {
        return Err(Format("invalid fitting symmetric tile"));
    }
    let (lo, hi) = half_planes.split_at(q.blocks);
    let mut work = Scratch::new();
    let mut restore = |mut i: usize, end: usize, mut ans: Option<&mut StripeDecoder<'_>>| {
        while i < end {
            let count = a.chunk(i, end);
            a.predict(i, &mut work.x[..count], &mut work.gb);
            let mut headers = [0; 16];
            let h = &mut headers[..2 * (count / 32)];
            for (j, (x, head)) in work.x[..count]
                .as_chunks::<32>()
                .0
                .iter()
                .zip(h.as_chunks_mut::<2>().0)
                .enumerate()
            {
                let row = i / 32 + j;
                let raw = u16::from_le_bytes([lo[row], hi[row]]);
                let pred = quant::symmetric_fit_half(q.t, x);
                *head = unkey(decode_zigmod(raw, key(pred), u16::MAX)).to_le_bytes();
            }
            a.restore_chunk(
                q.rm,
                i,
                count,
                h,
                body,
                ans.as_deref_mut(),
                target,
                &mut work,
            )?;
            i += count;
        }
        Ok(())
    };
    if q.rm & 8 != 0 {
        rans::visit_stripes(body, q.n, a.z.k, rows, lut, |i, end, d| {
            restore(i, end, Some(d))
        })
    } else if body.len() == q.n {
        restore(0, q.n, None)
    } else {
        Err(Format("invalid raw rank stream length"))
    }
}

/// Fused decode. Headers must already be physically reconstructed. For
/// rm&8, body includes the complete rANS model; otherwise pass raw ranks.
pub fn decode_tile(
    bt: u8,
    t: u8,
    wm: u8,
    rm: u8,
    n: usize,
    width: usize,
    base: &[u8],
    side: &[u8],
    headers: &[u8],
    body: &[u8],
    lut: &mut [u32],
    target: &mut [u8],
) -> Result<()> {
    let rows = check_rm(rm)?;
    let a = Tile::new(bt, t, wm, n, width, base, side)?;
    let z = a.z;
    if target.len() != n / z.block * z.stride || headers.len() != n / z.block * z.hs {
        return Err(Format("invalid rank decode dimensions"));
    }
    let mut work = Scratch::new();
    if rm & 8 != 0 {
        rans::visit_stripes(body, n, z.k, rows, lut, |i, end, d| {
            a.restore(rm, i, end, headers, &[], Some(d), target, &mut work)
        })
    } else if body.len() == n {
        a.restore(rm, 0, n, headers, body, None, target, &mut work)
    } else {
        Err(Format("invalid raw rank stream length"))
    }
}

#[cfg(test)]
mod forward_byte_tests {
    use super::*;

    #[test]
    fn forward16_matches_scalar_and_inverse_exhaustively() {
        for max in [15_u8, 31, 63, 255] {
            for center in 0..=max {
                for sign in [-1_i8, 1] {
                    for start in (0..=max).step_by(16) {
                        let q = std::array::from_fn(|i| start + i as u8);
                        let want = q.map(|value| forward(value, center, sign, max));
                        let mut got = [0; 16];
                        forward16(&mut got, &q, &[center; 16], &[sign; 16], max);
                        assert_eq!(
                            got, want,
                            "max={max} center={center} sign={sign} start={start}"
                        );
                        for (&value, &rank) in q.iter().zip(&got) {
                            assert!(rank <= max);
                            assert_eq!(inverse(rank, center, sign, max), value);
                        }
                    }
                    // Every possible input rank also maps back through
                    // the new forward path to the exact scalar index.
                    for start in (0..=max).step_by(16) {
                        let r = std::array::from_fn(|i| start + i as u8);
                        let q = r.map(|rank| inverse(rank, center, sign, max));
                        let mut got = [0; 16];
                        forward16(&mut got, &q, &[center; 16], &[sign; 16], max);
                        assert_eq!(r, got);
                    }
                }
            }
            let q = std::array::from_fn(|i| ((13 * i + 5) as u8) & max);
            let h = std::array::from_fn(|i| ((19 * i + 3) as u8) & max);
            let s = std::array::from_fn(|i| if i % 3 == 0 { -1 } else { 1 });
            let want = std::array::from_fn(|i| forward(q[i], h[i], s[i], max));
            let mut got = [0; 16];
            forward16(&mut got, &q, &h, &s, max);
            assert_eq!(got, want);
        }
    }
}

#[cfg(test)]
mod inverse_byte_tests {
    use super::*;
    #[test]
    fn inverse16_matches_scalar_on_every_legal_triple() {
        for max in [15_u8, 31, 63, 255] {
            for center in 0..=max {
                for sign in [-1_i8, 1] {
                    for start in (0..=max).step_by(16) {
                        let mut q = std::array::from_fn(|i| start + i as u8);
                        let want = q.map(|r| inverse(r, center, sign, max));
                        inverse16(&mut q, &[center; 16], &[sign; 16], max);
                        assert_eq!(
                            q, want,
                            "max={max} center={center} sign={sign} start={start}"
                        );
                    }
                }
            }
            // Ensure signs and center indices remain lane-specific.
            let mut q = std::array::from_fn(|i| ((13 * i + 5) as u8) & max);
            let h = std::array::from_fn(|i| ((19 * i + 3) as u8) & max);
            let s = std::array::from_fn(|i| if i % 3 == 0 { -1 } else { 1 });
            let want = std::array::from_fn(|i| inverse(q[i], h[i], s[i], max));
            inverse16(&mut q, &h, &s, max);
            assert_eq!(q, want);
        }
    }

    #[test]
    fn invalid_raw_ranks_rejected_before_packing_each_type() {
        // Q8 has exactly 256 possible codes, so all bytes are legal.
        for t in [2, 3, 6, 7, 12, 13, 14] {
            let z = spec(t).unwrap();
            let base = vec![0; z.stride];
            let head = vec![0; z.hs];
            for idx in [0, 15, 16, z.block - 1] {
                let mut raw = vec![0; z.block];
                raw[idx] = (z.k - 1) as u8 + 1;
                let mut out = vec![0x52; z.stride];
                let err = decode_tile(
                    t,
                    t,
                    0,
                    0,
                    z.block,
                    z.block,
                    &base,
                    &[],
                    &head,
                    &raw,
                    &mut [],
                    &mut out,
                )
                .unwrap_err();
                assert!(matches!(err, Format("rank outside alphabet")));
                assert!(out.iter().all(|&b| b == 0x52));
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod strict_coords_tests {
    use super::*;

    // This opt-in gate is a kernel-only comparison. Input fixture contains
    // physically sampled real blocks and each original W1 side gain.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore]
    fn avx512_real_coords_kernel_gate() {
        use std::hint::black_box;
        use std::time::Instant;
        if !crate::strict_x86::has_avx512_coords() {
            return;
        }
        let data =
            std::fs::read(std::env::var_os("WIDER_COORDS_FIXTURE").expect("WIDER_COORDS_FIXTURE"))
                .unwrap();
        let mut input = &data[..];
        let mut ws = vec![];
        while let Some((&bt, rest)) = input.split_first() {
            let z = spec(bt).unwrap();
            let mut w = Scratch::new();
            let gain = half(rest);
            let b = &rest[2..2 + z.stride];
            let t = &rest[2 + z.stride..2 + z.stride + 210];
            quant::dequant_blocks(bt, &z, b, &mut w.gb, &mut w.x);
            for x in &mut w.x {
                *x *= gain;
            }
            quant::grid_block(14, quant::header(14, t, 18), &mut w.gt);
            input = &rest[2 + z.stride + 210..];
            // Every lane first agrees with baseline, independent scalar.
            for rm in [0, 1, 2, 3, 5, 7, 8, 9, 10, 11, 13, 15] {
                w.coords_core(256, rm, 63);
                let expected = (w.h, w.sign, w.ctx);
                crate::strict_x86::coords_sse_test(&mut w, 256, rm, 63);
                assert_eq!(expected, (w.h, w.sign, w.ctx));
                crate::strict_x86::coords_wide_test(&mut w, 256, rm, 63);
                assert_eq!(expected, (w.h, w.sign, w.ctx));
            }
            ws.push(w);
        }
        assert_eq!(ws.len(), 168);
        // The two subsets remain separate to catch different grid statistics.
        // Elapse no other model or tests during this one test, pinned CPU.
        for (name, start, end) in [("mixed", 0, 40), ("embedding", 40, 168)] {
            let count = end - start;
            let reps = 32768_usize.div_ceil(count);
            // A round consists of >=8.38M lane coordinates, no I/O.
            let run = |wide: bool, works: &mut [Scratch]| {
                let start = Instant::now();
                let cpu = crate::strict_x86::kernel_cpu_time();
                if wide {
                    for _ in 0..reps {
                        for w in &mut *works {
                            crate::strict_x86::coords_wide_test(black_box(w), 256, 15, 63);
                        }
                    }
                } else {
                    for _ in 0..reps {
                        for w in &mut *works {
                            crate::strict_x86::coords_sse_test(black_box(w), 256, 15, 63);
                        }
                    }
                }
                black_box(works);
                (
                    crate::strict_x86::kernel_cpu_time() - cpu,
                    start.elapsed().as_secs_f64(),
                )
            };
            let works = &mut ws[start..end];
            black_box(run(false, works));
            black_box(run(true, works));
            for i in 0..7 {
                let (a, b) = if i % 2 == 0 {
                    (run(false, works), run(true, works))
                } else {
                    let b = run(true, works);
                    (run(false, works), b)
                };
                println!(
                    "WIDER_COORDS,{name},{i},{},a_cpu={:.9},b_cpu={:.9},a_wall={:.9},b_wall={:.9}",
                    count * 256 * reps,
                    a.0,
                    b.0,
                    a.1,
                    b.1
                );
            }
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore]
    fn avx2_real_coords_kernel_gate() {
        use std::hint::black_box;
        use std::time::Instant;
        if !crate::strict_x86::has_avx2_coords() {
            return;
        }
        let data =
            std::fs::read(std::env::var_os("WIDER_COORDS_FIXTURE").expect("WIDER_COORDS_FIXTURE"))
                .unwrap();
        let mut input = &data[..];
        let mut ws = vec![];
        while let Some((&bt, rest)) = input.split_first() {
            let z = spec(bt).unwrap();
            let mut w = Scratch::new();
            let gain = half(rest);
            let b = &rest[2..2 + z.stride];
            let t = &rest[2 + z.stride..2 + z.stride + 210];
            quant::dequant_blocks(bt, &z, b, &mut w.gb, &mut w.x);
            for x in &mut w.x {
                *x *= gain;
            }
            quant::grid_block(14, quant::header(14, t, 18), &mut w.gt);
            input = &rest[2 + z.stride + 210..];
            // Every lane first agrees with baseline, independent scalar.
            for rm in [0, 1, 2, 3, 5, 7, 8, 9, 10, 11, 13, 15] {
                w.coords_core(256, rm, 63);
                let expected = (w.h, w.sign, w.ctx);
                crate::strict_x86::coords_sse_test(&mut w, 256, rm, 63);
                assert_eq!(expected, (w.h, w.sign, w.ctx));
                crate::strict_x86::coords_avx2_test(&mut w, 256, rm, 63);
                assert_eq!(expected, (w.h, w.sign, w.ctx));
            }
            ws.push(w);
        }
        assert_eq!(ws.len(), 168);
        // The two subsets remain separate to catch different grid statistics.
        // Elapse no other model or tests during this one test, pinned CPU.
        for (name, start, end) in [("mixed", 0, 40), ("embedding", 40, 168)] {
            let count = end - start;
            let reps = 32768_usize.div_ceil(count);
            // A round consists of >=8.38M lane coordinates, no I/O.
            let run = |wide: bool, works: &mut [Scratch]| {
                let start = Instant::now();
                let cpu = crate::strict_x86::kernel_cpu_time();
                if wide {
                    for _ in 0..reps {
                        for w in &mut *works {
                            crate::strict_x86::coords_avx2_test(black_box(w), 256, 15, 63);
                        }
                    }
                } else {
                    for _ in 0..reps {
                        for w in &mut *works {
                            crate::strict_x86::coords_sse_test(black_box(w), 256, 15, 63);
                        }
                    }
                }
                black_box(works);
                (
                    crate::strict_x86::kernel_cpu_time() - cpu,
                    start.elapsed().as_secs_f64(),
                )
            };
            let works = &mut ws[start..end];
            black_box(run(false, works));
            black_box(run(true, works));
            for i in 0..7 {
                let (a, b) = if i % 2 == 0 {
                    (run(false, works), run(true, works))
                } else {
                    let b = run(true, works);
                    (run(false, works), b)
                };
                println!(
                    "AVX2_COORDS,{name},{i},{},a_cpu={:.9},b_cpu={:.9},a_wall={:.9},b_wall={:.9}",
                    count * 256 * reps,
                    a.0,
                    b.0,
                    a.1,
                    b.1
                );
            }
        }
    }
    #[test]
    fn wide_coords_irregular_inputs_and_partial_chunks() {
        if !std::is_x86_feature_detected!("sse4.1") {
            return;
        }
        // The real internal quantized input domain is finite and dyadic.
        // Stress the old scalar semantics outside that domain too, without
        // broadening the production codec's input or numerical contract.
        let f = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::MAX,
            -f64::MAX,
            0.35,
            255.5,
        ];
        for n in [0, 16, 32, 48, 64, 96, 128, 240, 255, 256] {
            for rm in [0, 1, 2, 3, 5, 7, 8, 9, 10, 11, 13, 15] {
                for max in [15, 31, 63, 255] {
                    for case in 0..16 {
                        let mut work = Scratch::new();
                        for g in 0..16 {
                            work.gb[g] = Grid {
                                step: f[(g + case) % 16],
                                bias: 0.0,
                            };
                            work.gt[g] = Grid {
                                step: f[(g * 3 + case * 5 + 3) % 16],
                                bias: f[(g * 7 + case + 2) % 16],
                            };
                            for j in 0..16 {
                                work.x[g * 16 + j] = f[(j * 5 + g + case) % 16];
                            }
                        }
                        let reset = |w: &mut Scratch| {
                            w.h.fill(251);
                            w.sign.fill(117);
                            w.ctx.fill(253);
                        };
                        reset(&mut work);
                        work.coords_core(n, rm, max);
                        let expected = (work.h, work.sign, work.ctx);
                        let untouched = (n / 16) * 16;
                        assert!(work.h[untouched..].iter().all(|&v| v == 251));
                        assert!(work.sign[untouched..].iter().all(|&v| v == 117));
                        assert!(work.ctx[untouched..].iter().all(|&v| v == 253));
                        reset(&mut work);
                        crate::strict_x86::coords_sse_test(&mut work, n, rm, max);
                        assert_eq!(
                            expected,
                            (work.h, work.sign, work.ctx),
                            "SSE n={n}, rm={rm}, max={max}, case={case}"
                        );
                        if crate::strict_x86::has_avx512_coords() {
                            reset(&mut work);
                            crate::strict_x86::coords_wide_test(&mut work, n, rm, max);
                            assert_eq!(
                                expected,
                                (work.h, work.sign, work.ctx),
                                "AVX512 n={n}, rm={rm}, max={max}, case={case}"
                            );
                        }
                        if crate::strict_x86::has_avx2_coords() {
                            reset(&mut work);
                            crate::strict_x86::coords_avx2_test(&mut work, n, rm, max);
                            assert_eq!(
                                expected,
                                (work.h, work.sign, work.ctx),
                                "AVX2 n={n}, rm={rm}, max={max}, case={case}"
                            );
                        }
                        reset(&mut work);
                        work.coords(n, rm, max);
                        assert_eq!(
                            expected,
                            (work.h, work.sign, work.ctx),
                            "dispatch n={n}, rm={rm}, max={max}, case={case}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sse41_coords_is_scalar_exact() {
        if !std::is_x86_feature_detected!("sse4.1") {
            return;
        }
        let phases = [
            0.0, -0.0, 0.10, 0.20, 0.28, 0.35, 0.40, 0.45, 0.48, 0.5, 1.0,
        ];
        let mut seed = 0xba12_3eba_u32;
        for rm in [0, 1, 2, 3, 5, 7, 8, 9, 10, 11, 13, 15] {
            for max in [15, 31, 63, 255] {
                for case in 0..64 {
                    let mut work = Scratch::new();
                    for g in 0..16 {
                        let step = [1.0, -1.0, 0.0, 0.00390625, -0.00390625][(g + case) % 5];
                        let ratio = [0.0, 0.75, 1.5, 3.0, -2.0][(3 * g + case) % 5];
                        let bias = if case % 2 == 0 { 0.0 } else { -32.0 * step };
                        work.gt[g] = Grid { step, bias };
                        work.gb[g] = Grid {
                            step: step * ratio,
                            bias: 0.0,
                        };
                        for j in 0..16 {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            let o = phases[(j + case + g) % phases.len()];
                            let center = f64::from(seed % (u32::from(max) + 2)) - 1.0;
                            let v = center + (if j % 2 == 0 { o } else { -o });
                            let bits = v.to_bits().wrapping_add_signed((case % 3) as i64 - 1);
                            work.x[16 * g + j] = f64::from_bits(bits) * step + bias;
                        }
                    }
                    work.coords_core(256, rm, max);
                    let expected = (work.h, work.sign, work.ctx);
                    work.h.fill(255);
                    work.sign.fill(127);
                    work.ctx.fill(255);
                    crate::strict_x86::coords_sse_test(&mut work, 256, rm, max);
                    assert_eq!(expected, (work.h, work.sign, work.ctx));
                    if crate::strict_x86::has_avx512_coords() {
                        work.h.fill(255);
                        work.sign.fill(127);
                        work.ctx.fill(255);
                        crate::strict_x86::coords_wide_test(&mut work, 256, rm, max);
                        assert_eq!(
                            expected,
                            (work.h, work.sign, work.ctx),
                            "wide rm={rm}, max={max}, case={case}"
                        );
                    }
                    if crate::strict_x86::has_avx2_coords() {
                        work.h.fill(255);
                        work.sign.fill(127);
                        work.ctx.fill(255);
                        crate::strict_x86::coords_avx2_test(&mut work, 256, rm, max);
                        assert_eq!(
                            expected,
                            (work.h, work.sign, work.ctx),
                            "AVX2 rm={rm}, max={max}, case={case}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "symmetric_header_tests.rs"]
mod symmetric_header_tests;
