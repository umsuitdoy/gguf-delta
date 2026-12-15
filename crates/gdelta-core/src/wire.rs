//! GDL2 v2 byte layout, structural checks, and physical byte accounting.
//! Fixed-width headers are serialized explicitly, never as native structs.
//! Frame sizes and offsets are u64; a record fits in at most 4 MiB.
use crate::{Digest, GdeltaError::Format, PatchStats, Result};

pub const MAXB: usize = 1 << 22;
pub const MAXE: usize = 1 << 20;
pub const BARE_LIMIT: u64 = 17_600;
pub const ENV_SIZE: usize = 88;
pub const REC_SIZE: usize = 29;
pub const QUANT_SIZE: usize = 17;

pub const DELTA: u8 = 0;
pub const WRAPPED: u8 = 1;
/// Report-only discriminator; a bare frame has **no** envelope kind field.
pub const BARE: u8 = 2;

pub const ZERO: u8 = 0;
pub const RAW: u8 = 1;
pub const ZSTD: u8 = 2;
pub const COPY: u8 = 3;
pub const XOR_Z: u8 = 4;
pub const QUANT: u8 = 5;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct TypeInfo {
    pub block: usize,
    pub stride: usize,
    pub hs: usize,
    pub k: usize,
    pub half_bytes: usize,
}

#[inline]
pub const fn is_quant(t: u8) -> bool {
    matches!(t, 2 | 3 | 6..=8 | 12..=14)
}

#[inline]
pub const fn known_type(t: u8) -> bool {
    is_quant(t) || matches!(t, 0 | 1 | 30)
}

#[inline]
pub fn type_info(t: u8) -> Result<TypeInfo> {
    let (block, stride, hs, k, half_bytes) = match t {
        0 => (1, 4, 0, 0, 0),        // F32
        1 | 30 => (1, 2, 0, 0, 0),   // F16, BF16
        2 => (32, 18, 2, 16, 2),     // Q4_0
        3 => (32, 20, 4, 16, 4),     // Q4_1
        6 => (32, 22, 2, 32, 2),     // Q5_0
        7 => (32, 24, 4, 32, 4),     // Q5_1
        8 => (32, 34, 2, 256, 2),    // Q8_0
        12 => (256, 144, 16, 16, 4), // Q4_K
        13 => (256, 176, 16, 32, 4), // Q5_K
        14 => (256, 210, 18, 64, 2), // Q6_K, header last
        _ => return Err(Format("unsupported GGML type")),
    };
    Ok(TypeInfo {
        block,
        stride,
        hs,
        k,
        half_bytes,
    })
}

// Advancing the remaining slice avoids unchecked offset arithmetic.
struct Cursor<'a>(&'a [u8]);
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (field, rest) = self
            .0
            .split_at_checked(n)
            .ok_or(Format("truncated field"))?;
        self.0 = rest;
        Ok(field)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (field, rest) = self
            .0
            .split_first_chunk::<N>()
            .ok_or(Format("truncated header"))?;
        self.0 = rest;
        Ok(*field)
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
}

pub fn is_zstd(v: &[u8]) -> bool {
    v.starts_with(&[0x28, 0xb5, 0x2f, 0xfd])
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Envelope {
    pub kind: u8,
    pub nb: u64,
    pub nt: u64,
    pub base_sha: Digest,
    pub target_sha: Digest,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Record {
    pub kind: u8,
    pub nout: u32,
    pub plen: u32,
    pub pos: u64,
    pub off: u64,
    pub bn: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Quant {
    pub bt: u8,
    pub t: u8,
    pub mode: u8,
    pub hm: u8,
    pub rm: u8,
    pub width: u32,
    pub ns: u32,
    pub nh: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantView<'a> {
    pub q: Quant,
    pub wm: u8,
    pub n: usize,
    pub blocks: usize,
    pub rows: usize,
    pub side: &'a [u8],
    pub h1: &'a [u8],
    pub h2: &'a [u8],
    pub ranks: &'a [u8],
}

impl std::ops::Deref for QuantView<'_> {
    type Target = Quant;
    fn deref(&self) -> &Self::Target {
        &self.q
    }
}

pub fn pack_envelope(e: &Envelope) -> [u8; ENV_SIZE] {
    let mut v = [0; ENV_SIZE];
    v[..5].copy_from_slice(b"GDL2\x02");
    v[5] = e.kind;
    v[8..16].copy_from_slice(&e.nb.to_le_bytes());
    v[16..24].copy_from_slice(&e.nt.to_le_bytes());
    v[24..56].copy_from_slice(&e.base_sha);
    v[56..].copy_from_slice(&e.target_sha);
    v
}

pub fn parse_envelope(header: &[u8]) -> Result<Envelope> {
    let mut c = Cursor(header);
    if c.take(5)? != b"GDL2\x02" {
        return Err(Format("GDL2 magic or version"));
    }
    let kind = c.byte()?;
    if kind > WRAPPED || c.array::<2>()? != [0, 0] {
        return Err(Format("envelope kind or reserved bits"));
    }
    Ok(Envelope {
        kind,
        nb: c.u64()?,
        nt: c.u64()?,
        base_sha: c.array()?,
        target_sha: c.array()?,
    })
}

pub fn pack_record(r: &Record) -> [u8; REC_SIZE] {
    let mut v = [0; REC_SIZE];
    v[0] = r.kind;
    v[1..5].copy_from_slice(&r.nout.to_le_bytes());
    v[5..9].copy_from_slice(&r.plen.to_le_bytes());
    v[9..17].copy_from_slice(&r.pos.to_le_bytes());
    v[17..25].copy_from_slice(&r.off.to_le_bytes());
    v[25..].copy_from_slice(&r.bn.to_le_bytes());
    v
}

/// `payload_available` excludes this record's 29-byte header.
pub fn parse_record(
    header: &[u8],
    nb: u64,
    nt: u64,
    next: u64,
    payload_available: u64,
) -> Result<Record> {
    let mut c = Cursor(header);
    let r = Record {
        kind: c.byte()?,
        nout: c.u32()?,
        plen: c.u32()?,
        pos: c.u64()?,
        off: c.u64()?,
        bn: c.u32()?,
    };
    if r.pos != next
        || r.nout == 0
        || r.nout as usize > MAXB
        || r.pos
            .checked_add(u64::from(r.nout))
            .is_none_or(|end| end > nt)
        || r.plen > r.nout
        || u64::from(r.plen) > payload_available
        || r.bn as usize > MAXB
        || r.off
            .checked_add(u64::from(r.bn))
            .is_none_or(|end| end > nb)
    {
        return Err(Format("record bounds"));
    }
    let independent = r.off == 0 && r.bn == 0;
    let valid = match r.kind {
        ZERO => independent && r.plen == 0,
        RAW => independent && r.plen == r.nout,
        ZSTD => independent && r.plen > 0,
        COPY => r.bn == r.nout && r.plen == 0,
        XOR_Z => r.bn == r.nout && r.plen > 0,
        QUANT => r.bn > 0 && r.plen as usize > QUANT_SIZE,
        _ => false,
    };
    if !valid {
        return Err(Format("record kind or field combination"));
    }
    Ok(r)
}

pub fn pack_quant(q: &Quant) -> [u8; QUANT_SIZE] {
    let mut v = [0; QUANT_SIZE];
    v[..5].copy_from_slice(&[q.bt, q.t, q.mode, q.hm, q.rm]);
    v[5..9].copy_from_slice(&q.width.to_le_bytes());
    v[9..13].copy_from_slice(&q.ns.to_le_bytes());
    v[13..].copy_from_slice(&q.nh.to_le_bytes());
    v
}

pub fn parse_quant<'a>(r: &Record, payload: &'a [u8]) -> Result<QuantView<'a>> {
    if r.kind != QUANT
        || payload.len() != r.plen as usize
        || r.plen > r.nout
        || r.nout as usize > MAXB
    {
        return Err(Format("QUANT length"));
    }
    let mut c = Cursor(payload);
    let q = Quant {
        bt: c.byte()?,
        t: c.byte()?,
        mode: c.byte()?,
        hm: c.byte()?,
        rm: c.byte()?,
        width: c.u32()?,
        ns: c.u32()?,
        nh: c.u32()?,
    };
    if !is_quant(q.bt) || !is_quant(q.t) {
        return Err(Format("QUANT types"));
    }
    let b = type_info(q.bt)?;
    let t = type_info(q.t)?;
    let wm = q.mode & 127;
    if wm > 3 || (q.mode >= 128 && (wm < 2 || q.ns == 0)) {
        return Err(Format("weight mode"));
    }
    let out = r.nout as usize;
    let blocks = out / t.stride;
    let n = blocks
        .checked_mul(t.block)
        .ok_or(Format("QUANT element count"))?;
    let width = q.width as usize;
    if !out.is_multiple_of(t.stride)
        || !(1..=MAXE).contains(&n)
        || !n.is_multiple_of(b.block)
        || (n / b.block).checked_mul(b.stride) != Some(r.bn as usize)
        || !(1..=n).contains(&width)
        || !n.is_multiple_of(width)
        || !width.is_multiple_of(b.block)
        || !width.is_multiple_of(t.block)
    {
        return Err(Format("QUANT matrix dimensions"));
    }
    let f = q.hm & 3;
    let coder = (q.hm >> 2) & 3;
    let s = (q.hm >> 4) & 7;
    if coder >= 3
        || s > 4
        || (q.t < 12 && q.hm >= 16)
        || (q.bt != q.t && (f | s) & 1 != 0)
        || (f == 3 && wm != 1)
    {
        return Err(Format("header mode"));
    }
    if q.rm >= 16 || (q.rm & 4 != 0 && q.rm & 1 == 0) {
        return Err(Format("rank mode"));
    }
    if q.ns as usize >= n || q.nh == 0 {
        return Err(Format("side or header length"));
    }
    let side = c.take(q.ns as usize)?;
    let header = c.take(q.nh as usize)?;
    let ranks = c.0;
    if ranks.is_empty() {
        return Err(Format("empty rank stream"));
    }
    let (h1, h2) = if q.t >= 12 {
        let mut h = Cursor(header);
        let len = h.u32()? as usize;
        let first = h.take(len)?;
        if first.is_empty() || h.0.is_empty() {
            return Err(Format("empty header stage"));
        }
        (first, h.0)
    } else {
        (header, &[][..])
    };
    let view = QuantView {
        q,
        wm,
        n,
        blocks,
        rows: n / width,
        side,
        h1,
        h2,
        ranks,
    };
    if q.mode < 128 {
        validate_side(&view, side)?;
    }
    Ok(view)
}

/// Validate decoded weight-side bytes, including the unaligned rank factors.
pub fn validate_side(q: &QuantView<'_>, side: &[u8]) -> Result<()> {
    let len = side.len();
    if len >= q.n
        || (q.mode >= 128 && len <= q.ns as usize)
        || (q.mode < 128 && len != q.ns as usize)
    {
        return Err(Format("weight side expansion"));
    }
    let dims = q
        .rows
        .checked_add(q.width as usize)
        .ok_or(Format("side dimensions"))?;
    let finite = |s: &[u8]| {
        s.as_chunks::<2>()
            .0
            .iter()
            .all(|pair| pair[1] & 0x7c != 0x7c)
    };
    match q.wm {
        0 if len == 0 => Ok(()),
        1 if len == 2 && finite(side) => Ok(()),
        2 if dims.checked_mul(2) == Some(len) && finite(side) => Ok(()),
        3 if len >= 3 => {
            let rank = side[2] as usize;
            if !matches!(rank, 1 | 2 | 4 | 8 | 16)
                || rank > q.rows
                || rank > q.width as usize
                || dims.checked_mul(2 * rank) != Some(len - 3)
                || !finite(&side[..2])
                || !finite(&side[3..])
            {
                return Err(Format("rank or low-rank coefficients"));
            }
            Ok(())
        }
        _ => Err(Format("weight coefficient length or nonfinite value")),
    }
}

fn charge(counter: &mut u64, bytes: u64) -> Result<()> {
    *counter = counter
        .checked_add(bytes)
        .ok_or(Format("statistics overflow"))?;
    Ok(())
}

// Model rows and the stripe directory are validated by rans::parse when
// inspecting/decoding. Accounting itself only needs the bounded prefix length.
fn ans_side(s: &[u8]) -> Result<usize> {
    let len = u16::from_le_bytes(Cursor(s).array()?) as usize;
    if !(9..=13_504).contains(&len) || len > s.len() {
        return Err(Format("rANS side length"));
    }
    Ok(len)
}

pub fn account_record(
    stats: &mut PatchStats,
    r: &Record,
    payload: &[u8],
    metadata: bool,
) -> Result<()> {
    if payload.len() != r.plen as usize || r.kind > QUANT || payload.len() > MAXB {
        return Err(Format("record accounting"));
    }
    let ledger = &mut stats.ledger;
    charge(&mut stats.records[r.kind as usize], 1)?;
    if metadata {
        return charge(&mut ledger.metadata, (REC_SIZE + payload.len()) as u64);
    }
    charge(&mut ledger.side_info, REC_SIZE as u64)?;
    match r.kind {
        QUANT => {
            let v = parse_quant(r, payload)?;
            charge(&mut stats.wm[v.wm as usize], 1)?;
            charge(&mut stats.hm[v.hm as usize], 1)?;
            charge(&mut stats.rm[v.rm as usize], 1)?;
            let a = if v.hm & 12 != 0 { ans_side(v.h1)? } else { 0 };
            let b = if v.hm & 128 != 0 { ans_side(v.h2)? } else { 0 };
            let d = if v.rm & 8 != 0 { ans_side(v.ranks)? } else { 0 };
            let split = if v.h2.is_empty() { 0 } else { 4 };
            charge(
                &mut ledger.side_info,
                (QUANT_SIZE + v.side.len() + split + a + b + d) as u64,
            )?;
            charge(
                &mut ledger.headers,
                (v.h1.len() - a + v.h2.len() - b) as u64,
            )?;
            charge(&mut ledger.residuals, (v.ranks.len() - d) as u64)
        }
        RAW | ZSTD => charge(&mut ledger.fallback_raw, payload.len() as u64),
        _ => charge(&mut ledger.residuals, payload.len() as u64),
    }
}

/// Add framing costs only. The caller supplies hashes, lengths and kind.
pub fn account_envelope(stats: &mut PatchStats, kind: u8, whole_frame_bytes: u64) -> Result<()> {
    if kind > BARE || (kind == BARE && whole_frame_bytes >= BARE_LIMIT) {
        return Err(Format("frame kind or bare length"));
    }
    if kind != BARE {
        charge(&mut stats.ledger.side_info, ENV_SIZE as u64)?;
    }
    if kind != DELTA {
        charge(&mut stats.ledger.fallback_raw, whole_frame_bytes)?;
    }
    Ok(())
}
