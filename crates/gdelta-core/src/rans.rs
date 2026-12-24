//! GDL2 conditional four-way byte-rANS. Contexts are derived, not stored.
//! The row mask describes exactly the set that the decoder must visit.
#![forbid(unsafe_code)]

use crate::{GdeltaError::Format, Result};
use std::sync::LazyLock;

const F: usize = 4096;
const L: u32 = 1 << 23;
const MAX_ROWS: usize = 36;
const MAX_SIDE: usize = 13504;
const MAX_SYMBOLS: usize = 1 << 22;

fn shape(n: usize, k: usize, rows: usize) -> Result<()> {
    if !(1..=MAX_SYMBOLS).contains(&n)
        || !matches!(k, 16 | 32 | 64 | 256)
        || !(1..=MAX_ROWS).contains(&rows)
    {
        return Err(Format("invalid rANS dimensions"));
    }
    Ok(())
}

fn take<'a>(buf: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, rest) = buf
        .split_at_checked(n)
        .ok_or(Format("truncated rANS row"))?;
    *buf = rest;
    Ok(head)
}

#[inline]
fn le32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

fn row(data: &mut &[u8], k: usize, mut lut: Option<&mut [u32]>) -> Result<()> {
    let last = usize::from(take(data, 1)?[0]);
    if last >= k {
        return Err(Format("rANS symbol outside alphabet"));
    }
    let support = take(data, last.div_ceil(8))?;
    if last % 8 != 0 && support[last / 8] >> (last % 8) != 0 {
        return Err(Format("nonzero rANS support padding"));
    }
    let count = support.iter().map(|b| b.count_ones() as usize).sum();
    let mut low = take(data, count)?.iter();
    let mut b = 0usize;
    for symbol in 0..=last {
        let f = if symbol == last {
            F - b
        } else {
            if support[symbol / 8] & (1 << (symbol % 8)) == 0 {
                continue;
            }
            let byte = *low.next().ok_or(Format("short rANS frequencies"))?;
            let v = if byte != 0 {
                usize::from(byte)
            } else {
                let extra = take(data, 2)?;
                let v = usize::from(u16::from_le_bytes([extra[0], extra[1]]));
                if v < 256 {
                    return Err(Format("invalid rANS frequency escape"));
                }
                v
            };
            if b + v >= F {
                return Err(Format("oversubscribed rANS row"));
            }
            v
        };
        if let Some(table) = lut.as_deref_mut() {
            let entry = (symbol as u32) | ((b as u32) << 8) | (((f - 1) as u32) << 20);
            table[b..b + f].fill(entry);
        }
        b += f;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct Model<'a> {
    pub side_len: usize,
    pub stripe: usize,
    pub mask: u64,
    directory: &'a [u8],
    pub body: &'a [u8],
}

/// Validate the complete model, directory, stripe extents and initial states.
/// Terminal states and exact context set additionally require decoding.
pub fn parse(data: &[u8], n: usize, k: usize, rows: usize) -> Result<Model<'_>> {
    parse_inner(data, n, k, rows, None)
}

fn parse_inner<'a>(
    data: &'a [u8],
    n: usize,
    k: usize,
    rows: usize,
    mut lut: Option<&mut [u32]>,
) -> Result<Model<'a>> {
    shape(n, k, rows)?;
    if data.len() < 8 || !matches!(data[2], 13 | 15) {
        return Err(Format("invalid rANS prefix"));
    }
    let side_len = usize::from(u16::from_le_bytes([data[0], data[1]]));
    let stripe = 1usize << data[2];
    let mask = u64::from(le32(&data[3..])) | (u64::from(data[7]) << 32);
    if mask == 0 || mask >> rows != 0 {
        return Err(Format("invalid rANS context mask"));
    }
    let dir_size = 4 * n.div_ceil(stripe);
    if side_len <= 8 + dir_size || side_len > MAX_SIDE || side_len > data.len() {
        return Err(Format("invalid rANS side length"));
    }
    let mut models = &data[8..side_len - dir_size];
    let directory = &data[side_len - dir_size..side_len];
    for r in 0..rows {
        if mask & (1 << r) != 0 {
            let table = lut.as_deref_mut().map(|a| &mut a[r * F..(r + 1) * F]);
            row(&mut models, k, table)?;
        }
    }
    if !models.is_empty() {
        return Err(Format("excess rANS model bytes"));
    }
    let body = &data[side_len..];
    let mut p = body;
    for (i, d) in directory.as_chunks::<4>().0.iter().enumerate() {
        let m = stripe.min(n - i * stripe);
        let len = le32(d) as usize;
        if !(16..=16 + 2 * m).contains(&len) || len > p.len() {
            return Err(Format("invalid rANS stripe length"));
        }
        if p[..16]
            .as_chunks::<4>()
            .0
            .iter()
            .any(|a| !(L..(L << 8)).contains(&le32(a)))
        {
            return Err(Format("invalid rANS initial state"));
        }
        p = &p[len..];
    }
    if !p.is_empty() {
        return Err(Format("excess rANS stripe bytes"));
    }
    Ok(Model {
        side_len,
        stripe,
        mask,
        directory,
        body,
    })
}

pub(crate) struct StripeDecoder<'a> {
    state: [u32; 4],
    refill: &'a [u8],
    lut: &'a [u32],
    mask: u64,
    seen: u64,
    processed: usize,
}

impl<'a> StripeDecoder<'a> {
    fn new(body: &'a [u8], lut: &'a [u32], mask: u64, seen: u64) -> Self {
        Self {
            state: std::array::from_fn(|j| le32(&body[4 * j..])),
            refill: &body[16..],
            lut,
            mask,
            seen,
            processed: 0,
        }
    }

    fn finish(self, expected: usize) -> Result<u64> {
        if self.processed != expected || !self.refill.is_empty() || self.state != [L; 4] {
            return Err(Format("incomplete rANS stripe"));
        }
        Ok(self.seen)
    }

    #[inline(always)]
    fn pop(&mut self, lane: usize, r: u8) -> Result<u8> {
        let bit = 1u64.wrapping_shl(u32::from(r));
        if r >= 36 || self.mask & bit == 0 {
            return Err(Format("absent rANS context"));
        }
        self.seen |= bit;
        let x = self.state[lane];
        let slot = x & 4095;
        let entry = self.lut[usize::from(r) * F + slot as usize];
        let b = (entry >> 8) & 4095;
        let f = (entry >> 20) + 1;
        // Intervals are filled here by row(), never supplied by the caller.
        // 2^11 <= x>>12 < 2^19, so at most two refills are necessary.
        let mut y = (x >> 12) * f + (slot - b);
        if y < L {
            y = self.pull(y)?;
            if y < L {
                y = self.pull(y)?;
            }
        }
        self.state[lane] = y;
        Ok(entry as u8)
    }

    #[inline(always)]
    fn pull(&mut self, y: u32) -> Result<u32> {
        let (&b, rest) = self
            .refill
            .split_first()
            .ok_or(Format("short rANS refill sequence"))?;
        self.refill = rest;
        Ok((y << 8) | u32::from(b))
    }

    /// Tile chunks start on lane zero. The final header chunk may have
    /// fewer than four trailing symbols. Refill order is always 0,1,2,3.
    #[inline]
    pub(crate) fn chunk(&mut self, ctx: &[u8], out: &mut [u8]) -> Result<()> {
        if ctx.len() != out.len() || !self.processed.is_multiple_of(4) {
            return Err(Format("unaligned rANS chunk"));
        }
        let (c, tail_c) = ctx.as_chunks::<4>();
        let (d, tail_d) = out.as_chunks_mut::<4>();
        for (u, v) in c.iter().zip(d) {
            v[0] = self.pop(0, u[0])?;
            v[1] = self.pop(1, u[1])?;
            v[2] = self.pop(2, u[2])?;
            v[3] = self.pop(3, u[3])?;
        }
        for (i, (&r, b)) in tail_c.iter().zip(tail_d).enumerate() {
            *b = self.pop(i, r)?;
        }
        self.processed += ctx.len();
        Ok(())
    }
}

/// Supply one state machine per stripe. The tile decoder derives each
/// chunk's contexts from the base and true target grids before consuming it.
pub(crate) fn visit_stripes(
    data: &[u8],
    n: usize,
    k: usize,
    rows: usize,
    lut: &mut [u32],
    mut consume: impl FnMut(usize, usize, &mut StripeDecoder<'_>) -> Result<()>,
) -> Result<()> {
    if rows > MAX_ROWS || lut.len() < rows * F {
        return Err(Format("short rANS lookup table"));
    }
    let m = parse_inner(data, n, k, rows, Some(lut))?;
    let mut body = m.body;
    let mut seen = 0;
    for (i, d) in m.directory.as_chunks::<4>().0.iter().enumerate() {
        let (s, rest) = body.split_at(le32(d) as usize);
        body = rest;
        let mut state = StripeDecoder::new(s, lut, m.mask, seen);
        let start = i * m.stripe;
        let end = (start + m.stripe).min(n);
        consume(start, end, &mut state)?;
        seen = state.finish(end - start)?;
    }
    if seen != m.mask {
        return Err(Format("unused rANS context"));
    }
    Ok(())
}

/// Read an interleaved stream in batches that do not cross a stripe boundary.
/// Like the stripe visitor, this requires exact stream consumption and use of
/// the declared context set.
pub(crate) struct Chunks<'a> {
    directory: &'a [u8],
    body: &'a [u8],
    lut: &'a [u32],
    mask: u64,
    seen: u64,
    stripe: usize,
    left: usize,
    current: Option<(usize, StripeDecoder<'a>)>,
}

impl<'a> Chunks<'a> {
    pub(crate) fn new(
        data: &'a [u8],
        n: usize,
        k: usize,
        rows: usize,
        lut: &'a mut [u32],
    ) -> Result<Self> {
        if rows > MAX_ROWS || lut.len() < rows * F {
            return Err(Format("short rANS lookup table"));
        }
        let m = parse_inner(data, n, k, rows, Some(lut))?;
        Ok(Self {
            directory: m.directory,
            body: m.body,
            lut,
            mask: m.mask,
            seen: 0,
            stripe: m.stripe,
            left: n,
            current: None,
        })
    }

    pub(crate) fn read(&mut self, ctx: &[u8], out: &mut [u8]) -> Result<()> {
        if out.is_empty() || out.len() > self.left {
            return Err(Format("rANS chunk outside stream"));
        }
        if self.current.is_none() {
            let (d, rest) = self
                .directory
                .split_first_chunk::<4>()
                .ok_or(Format("missing rANS stripe"))?;
            self.directory = rest;
            // parse_inner has already checked every stripe extent.
            let (body, rest) = self.body.split_at(le32(d) as usize);
            self.body = rest;
            self.current = Some((
                self.left.min(self.stripe),
                StripeDecoder::new(body, self.lut, self.mask, self.seen),
            ));
        }
        let (len, state) = self.current.as_mut().ok_or(Format("missing rANS stripe"))?;
        if out.len() > *len - state.processed {
            return Err(Format("rANS chunk crosses stripe"));
        }
        state.chunk(ctx, out)?;
        self.left -= out.len();
        if state.processed == *len {
            let (len, state) = self.current.take().ok_or(Format("missing rANS stripe"))?;
            self.seen = state.finish(len)?;
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<()> {
        if self.left != 0
            || self.current.is_some()
            || !self.directory.is_empty()
            || !self.body.is_empty()
        {
            return Err(Format("incomplete rANS stream"));
        }
        if self.seen != self.mask {
            return Err(Format("unused rANS context"));
        }
        Ok(())
    }
}

pub fn decode(
    data: &[u8],
    ctx: &[u8],
    k: usize,
    rows: usize,
    lut: &mut [u32],
    out: &mut [u8],
) -> Result<()> {
    if ctx.len() != out.len() {
        return Err(Format("rANS context/output length mismatch"));
    }
    visit_stripes(data, out.len(), k, rows, lut, |i, end, d| {
        d.chunk(&ctx[i..end], &mut out[i..end])
    })
}

// The encoder's mode shortlist is scored in fixed-point bits. Sorting the
// *integer* apportionment remainders makes normalization independent of FP.
static RATES: LazyLock<[u32; F + 1]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        if i == 0 {
            0
        } else {
            ((12.0 - (i as f64).log2()) * 1048576.0).round_ties_even() as u32
        }
    })
});

fn normalize(h: &[u32], total: u64, f: &mut [u16]) -> usize {
    let support = h.iter().filter(|&&v| v != 0).count();
    let mut order = [(0u64, 0usize); 256];
    let mut last = 0;
    let mut sum = 0;
    let mut count = 0;
    for (s, &v) in h.iter().enumerate() {
        if v == 0 {
            continue;
        }
        let scaled = u64::from(v) * (F - support) as u64;
        f[s] = (1 + scaled / total) as u16;
        sum += usize::from(f[s]);
        order[count] = (total - scaled % total, s);
        count += 1;
        last = s;
    }
    if sum < F {
        order[..support].sort_unstable();
        for &(_, s) in &order[..F - sum] {
            f[s] += 1;
        }
    }
    last
}

fn build(
    hist: &[u32],
    n: usize,
    k: usize,
    rows: usize,
    stripe: usize,
    mut output: Option<(&mut [u32], &mut Vec<u8>)>,
) -> Result<u64> {
    shape(n, k, rows)?;
    if !matches!(stripe, 8192 | 32768) || hist.len() < k * rows {
        return Err(Format("invalid rANS histogram or stripe"));
    }
    if let Some((_, meta)) = &mut output {
        meta.clear();
        meta.resize(8, 0);
        meta[2] = stripe.trailing_zeros() as u8;
    }
    let mut size = 8usize;
    let mut score = 0u64;
    let mut seen = 0u64;
    let rates = &*RATES;
    for (r, h) in hist[..rows * k].chunks_exact(k).enumerate() {
        let total: u64 = h.iter().map(|&v| u64::from(v)).sum();
        if total == 0 {
            continue;
        }
        seen += total;
        if seen > n as u64 {
            return Err(Format("excess rANS counts"));
        }
        let mut f = [0; 256];
        let last = normalize(h, total, &mut f);
        let support = size + 1;
        size = support + last.div_ceil(8);
        if let Some((_, meta)) = &mut output {
            meta[3 + r / 8] |= 1 << (r % 8);
            meta.push(last as u8);
            meta.resize(size, 0);
        }
        let mut b = 0u32;
        for (s, &v) in f[..=last].iter().enumerate() {
            if v == 0 {
                continue;
            }
            if let Some((table, meta)) = &mut output {
                table[r * k + s] = u32::from(v) | (b << 16);
                if s != last {
                    meta[support + s / 8] |= 1 << (s % 8);
                    meta.push(if v < 256 { v as u8 } else { 0 });
                }
            } else {
                score += u64::from(rates[usize::from(v)]) * u64::from(h[s]);
            }
            b += u32::from(v);
            if s != last {
                size += if v < 256 { 1 } else { 3 };
            }
        }
        if let Some((_, meta)) = &mut output {
            for &v in &f[..last] {
                if v >= 256 {
                    meta.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    let side = size + 4 * n.div_ceil(stripe);
    if seen != n as u64 || side > MAX_SIDE {
        return Err(Format("invalid rANS model size"));
    }
    if let Some((_, meta)) = output {
        meta[..2].copy_from_slice(&(side as u16).to_le_bytes());
    }
    Ok(score + ((size as u64) << 23))
}

/// Integer estimate in 2^-20 bits, omitting identical per-stripe overhead.
pub fn estimate(hist: &[u32], n: usize, k: usize, rows: usize, stripe: usize) -> Result<u64> {
    build(hist, n, k, rows, stripe, None)
}

/// Use the histogram from the fused rank pass. The caller owns and reuses
/// the model+payload buffer. Up to one 64 KiB scratch buffer serves every stripe.
pub fn encode_hist(
    sym: &[u8],
    ctx: &[u8],
    k: usize,
    rows: usize,
    stripe: usize,
    hist: &[u32],
    out: &mut Vec<u8>,
) -> Result<()> {
    let n = sym.len();
    if n != ctx.len() {
        return Err(Format("rANS context/symbol length mismatch"));
    }
    let mut table = [0; MAX_ROWS * 256];
    build(hist, n, k, rows, stripe, Some((&mut table, out)))?;
    let dir = out.len();
    let stripes = n.div_ceil(stripe);
    out.reserve(20 * stripes + 2 * n);
    out.resize(dir + 4 * stripes, 0);
    let mut back = vec![0u8; 2 * n.min(stripe)];
    let mut seen = 0u64;
    for (i, (a, c)) in sym.chunks(stripe).zip(ctx.chunks(stripe)).enumerate() {
        let offset = out.len();
        let mut x = [L; 4];
        out.resize(offset + 16, 0);
        let mut pos = back.len();
        for (j, (&s, &r)) in a.iter().zip(c).enumerate().rev() {
            let (r, s) = (usize::from(r), usize::from(s));
            if r >= rows || s >= k {
                return Err(Format("rANS symbol or context out of range"));
            }
            seen |= 1 << r;
            let cell = table[r * k + s];
            let f = cell & 0xffff;
            if f == 0 {
                return Err(Format("missing rANS symbol frequency"));
            }
            let v = &mut x[j & 3];
            // L <= state < L*256, 1 <= f <= 4096: at most two
            // bytes are emitted. Every unprocessed symbol still owns space
            // for two bytes, even when the speculative store commits neither.
            let state = *v;
            let limit = f << 19;
            let count = usize::from(state >= limit) + usize::from((state >> 8) >= limit);
            back[pos - 2..pos].copy_from_slice(&(state as u16).to_be_bytes());
            pos -= count;
            *v = state >> (8 * count);
            *v = ((*v / f) << 12) + (*v % f) + (cell >> 16);
        }
        for (dst, v) in out[offset..offset + 16]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(x)
        {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&back[pos..]);
        let len = (out.len() - offset) as u32;
        out[dir + 4 * i..dir + 4 * i + 4].copy_from_slice(&len.to_le_bytes());
    }
    let mask = u64::from(le32(&out[3..])) | (u64::from(out[7]) << 32);
    if seen != mask {
        return Err(Format("inconsistent rANS context histogram"));
    }
    Ok(())
}

pub fn encode(
    sym: &[u8],
    ctx: &[u8],
    k: usize,
    rows: usize,
    stripe: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    shape(sym.len(), k, rows)?;
    if sym.len() != ctx.len() {
        return Err(Format("rANS context/symbol length mismatch"));
    }
    let mut hist = [0u32; MAX_ROWS * 256];
    for (&s, &r) in sym.iter().zip(ctx) {
        let (r, s) = (usize::from(r), usize::from(s));
        if r >= rows || s >= k {
            return Err(Format("rANS symbol or context out of range"));
        }
        hist[r * k + s] += 1;
    }
    encode_hist(sym, ctx, k, rows, stripe, &hist, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Frozen scalar writer from 7fbf264. Compare full literal packets, not just a self roundtrip.
    fn scalar_reference(
        sym: &[u8],
        ctx: &[u8],
        k: usize,
        rows: usize,
        stripe: usize,
        hist: &[u32],
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let n = sym.len();
        if n != ctx.len() {
            return Err(Format("rANS context/symbol length mismatch"));
        }
        let mut table = [0; MAX_ROWS * 256];
        build(hist, n, k, rows, stripe, Some((&mut table, out)))?;
        let dir = out.len();
        let stripes = n.div_ceil(stripe);
        out.reserve(20 * stripes + 2 * n);
        out.resize(dir + 4 * stripes, 0);
        let mut seen = 0u64;
        for (i, (a, c)) in sym.chunks(stripe).zip(ctx.chunks(stripe)).enumerate() {
            let offset = out.len();
            let mut x = [L; 4];
            out.resize(offset + 16, 0);
            for (j, (&s, &r)) in a.iter().zip(c).enumerate().rev() {
                let (r, s) = (usize::from(r), usize::from(s));
                if r >= rows || s >= k {
                    return Err(Format("rANS symbol or context out of range"));
                }
                seen |= 1 << r;
                let cell = table[r * k + s];
                let f = cell & 0xffff;
                if f == 0 {
                    return Err(Format("missing rANS symbol frequency"));
                }
                let v = &mut x[j & 3];
                while *v >= f << 19 {
                    out.push(*v as u8);
                    *v >>= 8;
                }
                *v = ((*v / f) << 12) + (*v % f) + (cell >> 16);
            }
            for (dst, v) in out[offset..offset + 16]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(x)
            {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            out[offset + 16..].reverse();
            let len = (out.len() - offset) as u32;
            out[dir + 4 * i..dir + 4 * i + 4].copy_from_slice(&len.to_le_bytes());
        }
        let mask = u64::from(le32(&out[3..])) | (u64::from(out[7]) << 32);
        if seen != mask {
            return Err(Format("inconsistent rANS context histogram"));
        }
        Ok(())
    }

    #[test]
    fn writer_literal_matches_all_stripe_shapes_and_frequencies() {
        let mut gold = Vec::new();
        let mut actual = Vec::new();
        for k in [16, 32, 64, 256] {
            for n in [1, 2, 3, 4, 5, 8191, 8192, 8193, 32767, 32768, 32769, 65545] {
                for kind in 0..3 {
                    let mut state = 0x69ca10c5u32;
                    let mut s = Vec::new();
                    let mut c = Vec::new();
                    let mut h = vec![0u32; k * 36];
                    for i in 0..n {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        let r = if kind == 2 { (i / 11 + i % 3) % 36 } else { 0 };
                        let sym = match kind {
                            0 => 0,
                            1 if state & 127 != 0 => 4,
                            _ => (state as usize >> 16) % k,
                        };
                        s.push(sym as u8);
                        c.push(r as u8);
                        h[r * k + sym] += 1;
                    }
                    for stripe in [8192, 32768] {
                        scalar_reference(&s, &c, k, 36, stripe, &h, &mut gold).unwrap();
                        encode_hist(&s, &c, k, 36, stripe, &h, &mut actual).unwrap();
                        assert_eq!(actual, gold, "k={k} n={n} kind={kind} stripe={stripe}");
                    }
                }
            }
        }
    }
    #[test]
    fn equal_remainders_go_to_lower_symbol() {
        let mut f = [0u16; 5];
        normalize(&[0, 10, 10, 0, 10], 30, &mut f);
        assert_eq!(f, [0, 1366, 1365, 0, 1365]);
    }

    #[test]
    fn reject_bad_row_encodings() {
        for mut data in [
            &[2, 3, 0, 1, 255, 0][..],
            &[1, 1, 0, 0, 16],
            &[1, 1, 0, 0],
            &[2, 3, 1],
            &[16],
            &[1, 2],
        ] {
            assert!(row(&mut data, 16, None).is_err());
        }
    }

    #[test]
    fn mixed_rows_and_partial_lanes() {
        let mut lut = vec![0; 36 * F];
        let mut out = Vec::new();
        for k in [16, 32, 64, 256] {
            for n in [1, 2, 3, 4, 8193, 32771] {
                let sym: Vec<_> = (0..n).map(|i| ((i * 123 + 17) % k) as u8).collect();
                let ctx: Vec<_> = (0..n).map(|i| ((i * 7 + i / 19) % 36) as u8).collect();
                for stripe in [8192, 32768] {
                    encode(&sym, &ctx, k, 36, stripe, &mut out).unwrap();
                    let mut restored = vec![0; n];
                    decode(&out, &ctx, k, 36, &mut lut, &mut restored).unwrap();
                    assert_eq!(sym, restored);
                }
            }
        }
    }
}
