//! Encoder-only, bounded GGUF hints. Never reconstruct the prefix from parsed
//! fields: metadata, padding and unsupported tensors are all literal bytes.
//! A malformed index falls back to byte coding, but real I/O errors propagate.
#![forbid(unsafe_code)]

use crate::io::read_at;
use crate::weight_fit::dequantize;
use crate::wire::{is_quant, known_type, type_info, MAXB};
use crate::{GdeltaError, Result};
use std::fs::File;

const WINDOW: usize = 65536;
const INVALID: GdeltaError = GdeltaError::Format("invalid GGUF index");

fn check(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(INVALID)
    }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    // Python matches names as arbitrary byte strings, including non-UTF-8.
    pub name: Vec<u8>,
    pub dims: [u64; 4], // Unused dimensions are zero, never one.
    pub ty: u8,
    pub offset: u64,
    pub count: u64,
    pub bytes: u64,
}

struct KvSpan {
    key: Vec<u8>,
    pos: u64,
    bytes: u64,
}

#[derive(Default)]
pub struct GgufIndex {
    pub data_start: u64,
    pub tensors: Vec<Tensor>, // Supported tensors in physical order
    kv: Vec<KvSpan>,
    by_key: Vec<usize>,
    by_name: Vec<usize>,
    by_shape: Vec<usize>,
    by_suffix: Vec<usize>,
}

impl GgufIndex {
    pub fn has_kv(&self) -> bool {
        !self.kv.is_empty()
    }

    pub fn find(&self, name: &[u8]) -> Option<&Tensor> {
        self.by_name
            .binary_search_by(|&i| self.tensors[i].name.as_slice().cmp(name))
            .ok()
            .map(|i| &self.tensors[self.by_name[i]])
    }
}

// Only the current window and bounded names live in memory. Position and
// lengths stay u64 all the way to read_at, including after multi-GiB skips.
struct Cursor<'a> {
    file: &'a File,
    size: u64,
    pos: u64,
    start: u64,
    used: usize,
    cache: Vec<u8>,
    names_left: u64,
}

impl<'a> Cursor<'a> {
    fn new(file: &'a File, size: u64) -> Self {
        Self {
            file,
            size,
            pos: 0,
            start: 0,
            used: 0,
            cache: vec![0; WINDOW],
            names_left: 8 << 20,
        }
    }

    fn skip(&mut self, n: u64) -> Result<()> {
        check(n <= self.size - self.pos)?;
        self.pos += n;
        Ok(())
    }

    fn take(&mut self, n: usize) -> Result<&[u8]> {
        check(self.pos <= self.size && n <= WINDOW && n as u64 <= self.size - self.pos)?;
        if self.pos < self.start || self.pos + n as u64 > self.start + self.used as u64 {
            self.start = self.pos;
            self.used = (self.size - self.pos).min(WINDOW as u64) as usize;
            read_at(self.file, self.pos, &mut self.cache[..self.used])?;
        }
        let idx = (self.pos - self.start) as usize; // <= WINDOW
        self.pos += n as u64;
        Ok(&self.cache[idx..idx + n])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn name(&mut self) -> Result<Vec<u8>> {
        let n = self.u64()?;
        check(n <= self.names_left && n <= WINDOW as u64)?;
        self.names_left -= n;
        Ok(self.take(n as usize)?.to_vec())
    }

    fn value(&mut self, ty: u32, count: u64, depth: u8) -> Result<()> {
        check(depth <= 8 && count <= self.size)?;
        match ty {
            8 => {
                check(count <= (self.size - self.pos) / 8)?;
                for _ in 0..count {
                    let len = self.u64()?;
                    self.skip(len)?;
                }
            }
            9 => {
                check(count <= (self.size - self.pos) / 12)?;
                for _ in 0..count {
                    let elem = self.u32()?;
                    let len = self.u64()?;
                    self.value(elem, len, depth + 1)?;
                }
            }
            _ => {
                let bytes = match ty {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    10..=12 => 8,
                    _ => return Err(INVALID),
                };
                self.skip(count.checked_mul(bytes).ok_or(INVALID)?)?;
            }
        }
        Ok(())
    }
}

fn suffix(name: &[u8]) -> &[u8] {
    let mut tail = name;
    for _ in 0..3 {
        match tail.iter().rposition(|&b| b == b'.') {
            Some(i) => tail = &tail[..i],
            None => return name,
        }
    }
    &name[tail.len() + 1..]
}

fn parse(file: &File, size: u64) -> Result<GgufIndex> {
    let mut cur = Cursor::new(file, size);
    check(cur.take(4)? == b"GGUF" && matches!(cur.u32()?, 2 | 3))?;
    let nt = cur.u64()?;
    let nk = cur.u64()?;
    let limit = 250_000.min(size / 8);
    check(nt <= limit && nk <= limit - nt)?;
    let mut alignment = 32u64;
    let mut kv = Vec::with_capacity(nk as usize);
    for _ in 0..nk {
        let pos = cur.pos;
        let key = cur.name()?;
        let ty = cur.u32()?;
        if ty == 4 && key == b"general.alignment" {
            alignment = cur.u32()?.into();
        } else {
            cur.value(ty, 1, 0)?;
        }
        kv.push(KvSpan {
            key,
            pos,
            bytes: cur.pos - pos,
        });
    }
    check(alignment.is_power_of_two())?;
    // The dictionary retains the last span of a repeated key. Earlier
    // occurrences are still present in the byte-coded gaps.
    kv.sort_unstable_by(|a, b| a.key.cmp(&b.key).then(b.pos.cmp(&a.pos)));
    kv.dedup_by(|a, b| a.key == b.key);
    kv.sort_unstable_by_key(|x| x.pos);
    let mut by_key: Vec<_> = (0..kv.len()).collect();
    by_key.sort_unstable_by(|&a, &b| kv[a].key.cmp(&kv[b].key));

    let mut tensors = Vec::with_capacity(nt as usize);
    for _ in 0..nt {
        let name = cur.name()?;
        let nd = cur.u32()?;
        check((1..=4).contains(&nd))?;
        let mut dims = [0; 4];
        for d in &mut dims[..nd as usize] {
            *d = cur.u64()?;
            check((1..=1 << 40).contains(d))?;
        }
        // Never let a large unrecognized u32 type wrap into a known u8 ID.
        let ty = u8::try_from(cur.u32()?).unwrap_or(u8::MAX);
        let offset = cur.u64()?;
        tensors.push(Tensor {
            name,
            dims,
            ty,
            offset,
            count: 0,
            bytes: 0,
        });
    }
    let pad = cur.pos.wrapping_neg() & (alignment - 1);
    check(nt == 0 || pad <= size - cur.pos)?;
    let data_start = cur.pos + pad.min(size - cur.pos);

    tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    check(tensors.windows(2).all(|p| p[0].name != p[1].name))?;
    tensors.sort_unstable_by(|a, b| a.offset.cmp(&b.offset).then_with(|| a.name.cmp(&b.name)));
    // Unknown types still bound the previous tensor's physical extent.
    for i in 0..tensors.len() {
        let end = tensors.get(i + 1).map_or(size - data_start, |t| t.offset);
        let x = &mut tensors[i];
        check(x.offset <= end && end <= size - data_start)?;
        let available = end - x.offset;
        x.offset += data_start;
        if !known_type(x.ty) {
            continue;
        }
        let info = type_info(x.ty)?;
        let block = info.block as u64;
        check(x.dims[0].is_multiple_of(block))?;
        x.count = x
            .dims
            .iter()
            .copied()
            .take_while(|&d| d != 0)
            .try_fold(1u64, u64::checked_mul)
            .ok_or(INVALID)?;
        x.bytes = (x.count / block)
            .checked_mul(info.stride as u64)
            .ok_or(INVALID)?;
        check(x.bytes <= available)?;
    }
    tensors.retain(|t| t.bytes != 0);

    // Flat sorted indices avoid retaining a separate group for each shape.
    // Physical order breaks ties, as in Python's insertion-ordered dictionary.
    let mut by_name: Vec<_> = (0..tensors.len()).collect();
    let mut by_shape = by_name.clone();
    let mut by_suffix = by_name.clone();
    by_name.sort_unstable_by(|&a, &b| tensors[a].name.cmp(&tensors[b].name));
    by_shape.sort_unstable_by_key(|&i| (tensors[i].dims, i));
    let tails: Vec<_> = tensors.iter().map(|t| suffix(&t.name)).collect();
    by_suffix.sort_unstable_by_key(|&i| (tensors[i].dims, tails[i], i));
    Ok(GgufIndex {
        data_start,
        tensors,
        kv,
        by_key,
        by_name,
        by_shape,
        by_suffix,
    })
}

pub fn gguf_index(file: &File, size: u64) -> Result<GgufIndex> {
    match parse(file, size) {
        Err(GdeltaError::Format(_)) => Ok(GgufIndex::default()),
        other => other,
    }
}

fn same_bytes(a: &mut Cursor<'_>, b: &mut Cursor<'_>, mut n: usize) -> Result<bool> {
    while n > 0 {
        let step = n.min(WINDOW);
        if a.take(step)? != b.take(step)? {
            return Ok(false);
        }
        n -= step;
    }
    Ok(true)
}

/// Emit coalesced (target position, base offset, byte count) COPY candidates.
/// The encoder codes the gaps and compares complete framed sizes to plain.
pub(crate) fn metadata_matches(
    base: &GgufIndex,
    target: &GgufIndex,
    bread: &File,
    tread: &File,
    mut emit: impl FnMut(u64, u64, u32) -> Result<()>,
) -> Result<()> {
    if !base.has_kv() || !target.has_kv() {
        return Ok(());
    }
    let mut bc = Cursor::new(bread, base.data_start);
    let mut tc = Cursor::new(tread, target.data_start);
    let (mut start, mut prev, mut copy) = (0, 0, 0u64);
    for kv in &target.kv {
        let Ok(idx) = base
            .by_key
            .binary_search_by(|&i| base.kv[i].key.cmp(&kv.key))
        else {
            continue;
        };
        let prior = &base.kv[base.by_key[idx]];
        if prior.bytes != kv.bytes {
            continue;
        }
        let mut i = 0;
        while i < kv.bytes {
            let (pos, off) = (kv.pos + i, prior.pos + i);
            let n = (kv.bytes - i).min(MAXB as u64);
            i += n;
            bc.pos = off;
            tc.pos = pos;
            if !same_bytes(&mut bc, &mut tc, n as usize)? {
                continue;
            }
            if pos == start + copy && off == prev + copy && n + copy <= MAXB as u64 {
                copy += n;
            } else {
                if copy != 0 {
                    emit(start, prev, copy as u32)?;
                }
                (start, prev, copy) = (pos, off, n);
            }
        }
    }
    if copy != 0 {
        emit(start, prev, copy as u32)?;
    }
    Ok(())
}

struct Sample {
    raw: [u8; 3 * 256 * 4],
    values: [f64; 3 * 256],
    bytes: usize,
    count: usize,
}

impl Sample {
    fn new() -> Self {
        Self {
            raw: [0; 3 * 256 * 4],
            values: [0.; 3 * 256],
            bytes: 0,
            count: 0,
        }
    }

    fn probe(&mut self, x: &Tensor, file: &File) -> Result<()> {
        let info = type_info(x.ty)?;
        let k = x.count.min(256);
        let step = k as usize / info.block * info.stride;
        let starts = [0, (x.count - k) / 512 * 256, x.count - k];
        self.bytes = 0;
        self.count = 0;
        for (i, &j) in starts.iter().enumerate() {
            if i > 0 && j == starts[i - 1] {
                continue;
            }
            let off = x.offset + j / info.block as u64 * info.stride as u64;
            read_at(file, off, &mut self.raw[self.bytes..self.bytes + step])?;
            self.bytes += step;
            self.count += k as usize;
        }
        Ok(())
    }

    fn center(&mut self, ty: u8) -> Result<bool> {
        let v = &mut self.values[..self.count];
        dequantize(ty, &self.raw[..self.bytes], v)?;
        let mean = v.iter().sum::<f64>() / self.count as f64;
        let mut sum = 0.;
        for x in v.iter_mut() {
            *x -= mean;
            sum += *x * *x;
        }
        if sum == 0. {
            return Ok(false);
        }
        let norm = sum.sqrt();
        for x in v {
            *x /= norm;
        }
        Ok(true)
    }
}

/// A sample is only a hint. The encoder must compare the full bytes before
/// emitting COPY, and compare the complete alias cost against same-name or
/// standalone encoding.
pub(crate) fn alias_pick<'a>(
    base: &'a GgufIndex,
    tensor: &Tensor,
    bread: &File,
    tread: &File,
) -> Result<Option<&'a Tensor>> {
    let same_shape_prior = base.find(&tensor.name).filter(|b| b.dims == tensor.dims);
    if same_shape_prior.is_some_and(|b| b.ty == tensor.ty) {
        return Ok(None);
    }
    let shape = tensor.dims;
    let idx = &base.tensors;
    let first = base.by_shape.partition_point(|&i| idx[i].dims < shape);
    let group = &base.by_shape[first..];
    if !group.first().is_some_and(|&i| idx[i].dims == shape) {
        return Ok(None);
    }
    let semantic = match tensor.name.as_slice() {
        b"output.weight" => base.find(b"token_embd.weight"),
        b"token_embd.weight" => base.find(b"output.weight"),
        _ => None,
    };
    let key = (shape, suffix(&tensor.name));
    let key_at = |i: usize| (idx[i].dims, suffix(&idx[i].name));
    let p = base.by_suffix.partition_point(|&i| key_at(i) < key);
    let same_tail = base
        .by_suffix
        .get(p)
        .filter(|&&i| key_at(i) == key)
        .map(|&i| &idx[i]);

    let mut data = Sample::new();
    let mut sample = Sample::new();
    data.probe(tensor, tread)?;
    let centered = data.center(tensor.ty)?;
    let mut high = 0.70;
    let mut best = None;
    let group = group
        .iter()
        .take(32)
        .take_while(|&&i| idx[i].dims == shape)
        .map(|&i| &idx[i]);
    let hints = semantic.into_iter().chain(same_tail).chain(group);
    let mut seen = [0; 34];
    let mut used = 0;
    for prior in hints {
        if prior.dims != shape
            || same_shape_prior.is_some_and(|e| e.offset == prior.offset)
            || seen[..used].contains(&prior.offset)
        {
            continue;
        }
        seen[used] = prior.offset;
        used += 1;
        if prior.ty != tensor.ty && (!is_quant(prior.ty) || !is_quant(tensor.ty)) {
            continue;
        }
        sample.probe(prior, bread)?;
        if prior.ty == tensor.ty && sample.raw[..sample.bytes] == data.raw[..data.bytes] {
            return Ok(Some(prior));
        }
        if same_shape_prior.is_none() && semantic.is_some_and(|s| s.offset == prior.offset) {
            best = Some(prior);
        }
        if centered && sample.center(prior.ty)? {
            let score = data.values[..data.count]
                .iter()
                .zip(&sample.values)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .abs();
            if score > high {
                best = Some(prior);
                high = score;
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::StagedFile;
    use std::io::Write;

    fn fixture(bytes: &[u8]) -> (StagedFile, GgufIndex) {
        let mut f = StagedFile::new(&std::env::temp_dir().join("index-test.gguf")).unwrap();
        f.file_mut().write_all(bytes).unwrap();
        let index = gguf_index(f.file_mut(), bytes.len() as u64).unwrap();
        (f, index)
    }

    fn header(version: u32, nt: u64, nk: u64) -> Vec<u8> {
        let mut buf = b"GGUF".to_vec();
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&nt.to_le_bytes());
        buf.extend_from_slice(&nk.to_le_bytes());
        buf
    }

    fn entry(buf: &mut Vec<u8>, name: &[u8], ty: u32) {
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name);
        buf.extend_from_slice(&ty.to_le_bytes());
    }

    fn tensor(buf: &mut Vec<u8>, name: &[u8], dims: &[u64], ty: u32, off: u64) {
        entry(buf, name, dims.len() as u32);
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }

    #[test]
    fn nested_arrays_alignment_and_unknown_tensors() {
        for version in [2, 3] {
            let mut buf = header(version, 3, 2);
            entry(&mut buf, b"general.alignment", 4);
            buf.extend_from_slice(&256u32.to_le_bytes());
            entry(&mut buf, b"nested", 9);
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&12u64.to_le_bytes());
            for (ty, n) in [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8]
                .into_iter()
                .enumerate()
            {
                if ty == 9 {
                    continue;
                }
                buf.extend_from_slice(&(ty as u32).to_le_bytes());
                buf.extend_from_slice(&2u64.to_le_bytes());
                if ty == 8 {
                    for _ in 0..2 {
                        buf.extend_from_slice(&70000u64.to_le_bytes());
                        buf.resize(buf.len() + 70000, 42);
                    }
                } else {
                    buf.resize(buf.len() + 2 * n, 1);
                }
            }
            tensor(&mut buf, b"last", &[32, 2], 8, 48);
            tensor(&mut buf, b"\xff", &[32], 2, 0);
            tensor(&mut buf, b"unknown", &[1 << 40; 4], 256, 32);
            let start = buf.len().next_multiple_of(256);
            buf.resize(start + 116, 0);
            let (mut f, idx) = fixture(&buf);
            assert_eq!(idx.data_start, start as u64);
            assert_eq!(idx.tensors.len(), 2);
            assert_eq!(idx.tensors[0].name, [255]);
            assert_eq!(idx.tensors[0].bytes, 18);
            let t = idx.find(b"last").unwrap();
            assert_eq!(t.dims, [32, 2, 0, 0]);
            assert_eq!((t.offset, t.count, t.bytes), (start as u64 + 48, 64, 68));
            assert_eq!(
                gguf_index(f.file_mut(), buf.len() as u64 - 1)
                    .unwrap()
                    .data_start,
                0
            );
            assert!(matches!(
                gguf_index(f.file_mut(), buf.len() as u64 + 65536),
                Err(GdeltaError::Io(_))
            ));
        }
    }

    #[test]
    fn malformed_tables_fall_back_without_overflow() {
        let invalid = |buf: Vec<u8>| assert_eq!(fixture(&buf).1.data_start, 0);
        invalid(header(1, 0, 0));
        invalid(header(3, u64::MAX, 1));
        for align in [0u32, 3] {
            let mut buf = header(3, 0, 1);
            entry(&mut buf, b"general.alignment", 4);
            buf.extend_from_slice(&align.to_le_bytes());
            invalid(buf);
        }
        for (dims, offset) in [
            (&[32u64][..], u64::MAX),
            (&[33], 0),
            (&[1 << 40; 4], 0),
            (&[0], 0),
        ] {
            let mut buf = header(3, 1, 0);
            tensor(&mut buf, b"x", dims, 8, offset);
            buf.resize(256, 0);
            invalid(buf);
        }
        let mut buf = header(3, 2, 0);
        tensor(&mut buf, b"x", &[32], 2, 0);
        tensor(&mut buf, b"x", &[32], 57, 64);
        buf.resize(256, 0);
        invalid(buf);
        let mut buf = header(3, 0, 1);
        entry(&mut buf, b"nested", 9);
        for _ in 0..9 {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        invalid(buf);
    }

    #[test]
    fn exact_kv_matching_coalesces_and_splits() {
        let mut buf = header(3, 0, 4);
        for key in [b"a", b"a", b"b"] {
            entry(&mut buf, key, 0);
            buf.push(0);
        }
        // A single metadata string crosses the 4 MiB COPY boundary. The
        // changed final byte invalidates its second chunk, not the first.
        let pos = buf.len() as u64;
        entry(&mut buf, b"large", 8);
        buf.extend_from_slice(&(MAXB as u64).to_le_bytes());
        buf.resize(buf.len() + MAXB, 17);
        let (mut a, ia) = fixture(&buf);
        *buf.last_mut().unwrap() = 18;
        let (mut b, ib) = fixture(&buf);
        assert_eq!(ia.kv.len(), 3);
        assert_eq!(ia.data_start, buf.len() as u64);
        let mut copies = Vec::new();
        metadata_matches(&ia, &ib, a.file_mut(), b.file_mut(), |p, q, n| {
            copies.push((p, q, n));
            Ok(())
        })
        .unwrap();
        assert_eq!(copies, [(38, 38, 28), (pos, pos, MAXB as u32)]);
    }

    fn float_file(entries: &[(&[u8], [f32; 4])]) -> (StagedFile, GgufIndex) {
        let mut buf = header(3, entries.len() as u64, 0);
        for (i, (name, _)) in entries.iter().enumerate() {
            tensor(&mut buf, name, &[4], 0, 16 * i as u64);
        }
        buf.resize(buf.len().next_multiple_of(32), 0);
        for (_, values) in entries {
            for x in values {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        fixture(&buf)
    }

    #[test]
    fn semantic_correlation_and_shape_group_limit() {
        let mut base = float_file(&[
            (b"token_embd.weight", [0.; 4]),
            (b"correlated", [1., 2., -1., -2.]),
        ]);
        let mut target = float_file(&[
            (b"output.weight", [7.; 4]),
            (b"renamed", [3., 1., 7., 9.]),
            (b"other", [2., -1., -2., 1.]),
            (b"correlated", [1., 2., -1., -2.]),
        ]);
        let mut pick = |i: usize| {
            alias_pick(
                &base.1,
                &target.1.tensors[i],
                base.0.file_mut(),
                target.0.file_mut(),
            )
            .unwrap()
            .map(|x| x.name.clone())
        };
        assert_eq!(pick(0).unwrap(), b"token_embd.weight");
        assert_eq!(pick(1).unwrap(), b"correlated");
        assert!(pick(2).is_none());
        assert!(pick(3).is_none());

        let names: Vec<_> = (0..33).map(|i| format!("b.{i}.a.weight")).collect();
        let mut data: Vec<_> = names.iter().map(|s| (s.as_bytes(), [0.; 4])).collect();
        data[32].1 = [1.; 4];
        let (mut f, idx) = float_file(&data);
        let (mut g, dst) = float_file(&[(b"new.32.a.weight", [1.; 4]), (b"other", [1.; 4])]);
        let mut pick =
            |i: usize| alias_pick(&idx, &dst.tensors[i], f.file_mut(), g.file_mut()).unwrap();
        assert_eq!(pick(0).unwrap().name, b"b.32.a.weight");
        assert!(pick(1).is_none());
    }

    #[test]
    fn cross_quant_aliases_probe_three_common_boundaries() {
        // Every grid has step 1. Biases differ across quantizers, so the
        // predictor can match via centered cosine but not literal equality.
        let file = |ty: u8, name: &[u8], scale: u16| {
            let info = type_info(ty).unwrap();
            let count = 1024;
            let mut buf = header(3, 1, 0);
            tensor(&mut buf, name, &[count], ty as u32, 0);
            let start = buf.len().next_multiple_of(32);
            let blocks = count as usize / info.block;
            buf.resize(start + blocks * info.stride, 0);
            let mut h = vec![0; info.hs];
            let p = if ty == 14 { 16 } else { 0 };
            h[p..p + 2].copy_from_slice(&scale.to_le_bytes());
            if ty == 14 {
                h[..16].fill(1);
            } else if matches!(ty, 12 | 13) {
                h[4..8].fill(1);
                h[12..16].fill(1);
            }
            let codes: Vec<_> = (0..count).map(|i| (i % 11) as u8).collect();
            crate::quant::join(ty, &h.repeat(blocks), &codes, &mut buf[start..]).unwrap();
            fixture(&buf)
        };
        let types = [2, 3, 6, 7, 8, 12, 13, 14];
        for bt in types {
            let (mut base, bi) = file(bt, b"old", 0x3c00);
            for t in types {
                let (mut target, ti) = file(t, b"new", 0x4000);
                let hit =
                    alias_pick(&bi, &ti.tensors[0], base.file_mut(), target.file_mut()).unwrap();
                assert_eq!(hit.unwrap().ty, bt);
            }
        }
    }

    #[test]
    fn alias_pick_handles_mismatched_type_and_dims() {
        let q_bytes = |ty: u8, codes: &[u8]| {
            let info = type_info(ty).unwrap();
            let blocks = codes.len() / info.block;
            let mut h = vec![0u8; info.hs];
            let p = if ty == 14 { 16 } else { 0 };
            h[p..p + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
            let mut out = vec![0u8; blocks * info.stride];
            crate::quant::join(ty, &h.repeat(blocks), codes, &mut out).unwrap();
            out
        };
        type TensorSpec<'a> = (&'a [u8], &'a [u64], u8, Vec<u8>);
        let pack_gguf = |items: &[TensorSpec<'_>]| {
            let mut buf = header(3, items.len() as u64, 0);
            let mut off = 0u64;
            let mut body = Vec::new();
            for (name, dims, ty, raw) in items {
                tensor(&mut buf, name, dims, u32::from(*ty), off);
                body.extend_from_slice(raw);
                let pad = body.len().next_multiple_of(32) - body.len();
                body.resize(body.len() + pad, 0);
                off = body.len() as u64;
            }
            buf.resize(buf.len().next_multiple_of(32), 0);
            buf.extend_from_slice(&body);
            fixture(&buf)
        };
        let n = 1024usize;
        let q4: Vec<u8> = (0..n).map(|i| (i % 15) as u8).collect();
        let q8_exact: Vec<u8> = (0..n).map(|i| (120 + (i % 15)) as u8).collect();
        // Orthogonal-ish sequence for uncorrelated untied output.weight check.
        let q8_uncorr: Vec<u8> = (0..n)
            .map(|i| {
                let s = ((i * 2654435761) >> 24) & 31;
                (112 + s) as u8
            })
            .collect();

        // 1) Same-name mismatched-type (Q4_0 vs Q8_0) + byte-identical output.weight (Q8_0) -> picks output.weight.
        let (mut base, bi) = pack_gguf(&[
            (b"token_embd.weight", &[256, 4], 2, q_bytes(2, &q4)),
            (b"output.weight", &[256, 4], 8, q_bytes(8, &q8_exact)),
        ]);
        let (mut target, ti) =
            pack_gguf(&[(b"token_embd.weight", &[256, 4], 8, q_bytes(8, &q8_exact))]);
        let hit = alias_pick(&bi, &ti.tensors[0], base.file_mut(), target.file_mut()).unwrap();
        assert_eq!(hit.unwrap().name, b"output.weight");

        // 2) Same-name mismatched-type + uncorrelated semantic output.weight -> returns None.
        let (mut base2, bi2) = pack_gguf(&[
            (b"token_embd.weight", &[256, 4], 2, q_bytes(2, &q4)),
            (b"output.weight", &[256, 4], 8, q_bytes(8, &q8_uncorr)),
        ]);
        let hit2 = alias_pick(&bi2, &ti.tensors[0], base2.file_mut(), target.file_mut()).unwrap();
        assert!(hit2.is_none());

        // 3) Same-name mismatched-dims -> alias search still finds same-shape match.
        let (mut base3, bi3) = pack_gguf(&[
            (b"token_embd.weight", &[512, 2], 8, q_bytes(8, &q8_uncorr)),
            (b"output.weight", &[256, 4], 8, q_bytes(8, &q8_exact)),
        ]);
        let hit3 = alias_pick(&bi3, &ti.tensors[0], base3.file_mut(), target.file_mut()).unwrap();
        assert_eq!(hit3.unwrap().name, b"output.weight");
    }
}
