//! Deterministic GDL2 v2 encoding. Only fixed-size tiles leave the dispatcher.
//! Workers never touch an output stream: all framing, gates and ledger updates
//! happen in target order, independently of how far other workers have got.

use std::{
    fs::File,
    io::{Seek, Write},
    mem,
    path::Path,
    sync::mpsc::{sync_channel, Receiver, SyncSender},
    thread,
};

use crate::{
    gguf::{alias_pick, gguf_index, metadata_matches, GgufIndex, Tensor},
    io::{file_sha256, read_at, reject_alias, reopen, StagedFile, BUF_SIZE},
    numeric::{ahalf, encode_zigmod, h2d, key, word},
    quant::unpack_subscales,
    rans,
    tile_kernel::{head_predict, prepare_ranks},
    weight_fit::{weight_fit, FitScratch, WeightPick},
    wire::{
        account_envelope, account_record, is_quant, pack_envelope, pack_quant, pack_record,
        parse_record, type_info, Envelope, Quant, Record, BARE, BARE_LIMIT, COPY, DELTA, ENV_SIZE,
        MAXB, MAXE, QUANT, QUANT_SIZE, RAW, REC_SIZE, WRAPPED, XOR_Z, ZERO, ZSTD,
    },
    zstd_codec::{standalone_zstd9, ZstdEncoderCtx},
    AblationFlags, DiffOptions, GdeltaError, GuardMode, PatchStats, Result,
};

const ROWS: usize = 36;
const TINY: usize = 4096;
const LEVEL: i32 = 5;
const QUANT_BYTES: usize = MAXE / 32 * 34; // worst case Q8_0
const HEAD_BYTES: usize = MAXE / 32 * 4; // worst case Q4_1 / Q5_1
const OVERFLOW: GdeltaError = GdeltaError::Limit("encoded size overflow");

#[derive(Default)]
struct Packet {
    rec: Record,
    payload: Vec<u8>,
}

impl Packet {
    fn set(&mut self, kind: u8, pos: u64, nout: u32, off: u64, bn: u32) {
        self.rec = Record {
            kind,
            pos,
            nout,
            off,
            bn,
            plen: self.payload.len() as u32,
        };
    }
}

struct ByteCoder {
    z: ZstdEncoderCtx,
    base: Vec<u8>,
    data: Vec<u8>,
    xor: Vec<u8>,
    trial: Vec<u8>,
}

impl ByteCoder {
    fn new(limit: usize) -> Result<Self> {
        Ok(Self {
            z: ZstdEncoderCtx::new()?,
            base: Vec::with_capacity(limit),
            data: Vec::with_capacity(limit),
            xor: Vec::with_capacity(limit),
            trial: Vec::with_capacity(limit + limit / 64),
        })
    }

    fn plain(&mut self, dst: &mut Packet, pos: u64, off: u64) -> Result<()> {
        let n = self.data.len() as u32;
        dst.payload.clear();
        if self.data.iter().all(|&b| b == 0) {
            dst.set(ZERO, pos, n, 0, 0);
        } else if self.base == self.data {
            dst.set(COPY, pos, n, off, n);
        } else {
            self.z.compress(&self.data, &mut dst.payload, LEVEL)?;
            if dst.payload.len() < self.data.len() {
                dst.set(ZSTD, pos, n, 0, 0);
            } else {
                dst.payload.clone_from(&self.data);
                dst.set(RAW, pos, n, 0, 0);
            }
            if self.base.len() == self.data.len() {
                self.xor.resize(self.data.len(), 0);
                for ((x, &a), &b) in self.xor.iter_mut().zip(&self.data).zip(&self.base) {
                    *x = a ^ b;
                }
                self.z.compress(&self.xor, &mut self.trial, LEVEL)?;
                if self.trial.len() < dst.payload.len() {
                    mem::swap(&mut dst.payload, &mut self.trial);
                    dst.set(XOR_Z, pos, n, off, n);
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Tile {
    pos: u64,
    off: u64,
    n: usize,
    width: usize,
    bt: u8,
    t: u8,
    partial: bool,
}

// Three independent packets suffice for the four overlapping histories.
#[derive(Default)]
struct Candidates {
    baseline: Packet,
    affine: Packet,
    rank: Packet,
}

impl Candidates {
    fn winners(&self) -> [&Packet; 4] {
        fn improve<'a>(prior: &'a Packet, other: &'a Packet) -> &'a Packet {
            if other.rec.kind == QUANT && other.rec.plen < prior.rec.plen {
                other
            } else {
                prior
            }
        }
        let a = improve(&self.baseline, &self.affine);
        [
            &self.baseline,
            a,
            improve(&self.baseline, &self.rank),
            improve(a, &self.rank),
        ]
    }
}

struct Choice {
    mode: u8,
    data: Vec<u8>,
}

impl Choice {
    fn new(cap: usize) -> Self {
        Self {
            mode: 0,
            data: Vec::with_capacity(cap),
        }
    }

    // Stable ties: keep the first mode. Swap the losing buffer back for reuse.
    fn trial(&mut self, mode: u8, candidate: &mut Vec<u8>) {
        if self.data.is_empty() || candidate.len() < self.data.len() {
            self.mode = mode;
            mem::swap(&mut self.data, candidate);
        }
    }
}

fn projection(src: u8, dst: u8) -> [u8; ROWS] {
    let bins = if src & 4 != 0 {
        9
    } else if src & 1 != 0 {
        5
    } else {
        1
    };
    let coarser = src & 4 != 0 && dst & 4 == 0;
    std::array::from_fn(|c| {
        let phase = (c % bins) / if coarser { 2 } else { 1 };
        let scale = if dst & 2 != 0 { c / bins } else { 0 };
        (phase + scale * if coarser { 5 } else { bins }) as u8
    })
}

struct Residuals {
    ranks: Vec<u8>,
    contexts: Vec<u8>,
    projected: Vec<u8>,
    hist: [Vec<u32>; 4],
    trial: Vec<u8>,
    winner: Choice,
}

impl Residuals {
    fn new() -> Self {
        let bound = MAXE * 2 + 32768;
        Self {
            ranks: Vec::with_capacity(MAXE),
            contexts: Vec::with_capacity(MAXE),
            projected: Vec::with_capacity(MAXE),
            hist: std::array::from_fn(|_| vec![0; ROWS * 256]),
            trial: Vec::with_capacity(bound),
            winner: Choice::new(bound),
        }
    }

    /// Coarsen the histogram, not the ranks. Only the winning large-tile model
    /// needs an O(n) context projection and actual interleaved entropy pass.
    fn trials(&mut self, rm: u8, k: usize, stripe: usize, z: &mut ZstdEncoderCtx) -> Result<()> {
        let n = self.ranks.len();
        let mut modes = [rm, rm & !4, rm & !2, rm & !6];
        let mut count = if rm & 4 != 0 { 2 } else { 1 };
        if rm & 2 != 0 {
            if count == 1 {
                modes[1] = modes[2];
            }
            count *= 2;
        }
        let modes = &modes[..count];
        let mut best = 0;
        let mut score = u64::MAX;
        for (i, &mode) in modes.iter().enumerate() {
            if i != 0 {
                let (fine, others) = self.hist.split_at_mut(1);
                let folded = &mut others[i - 1][..ROWS * k];
                folded.fill(0);
                for (c, dst) in projection(rm, mode).into_iter().enumerate() {
                    let off = usize::from(dst) * k;
                    for (to, &from) in folded[off..off + k].iter_mut().zip(&fine[0][c * k..]) {
                        *to += from;
                    }
                }
            }
            if n >= TINY && count > 1 {
                let cost = rans::estimate(&self.hist[i][..ROWS * k], n, k, ROWS, stripe)?;
                if cost < score {
                    score = cost;
                    best = i;
                }
            }
        }
        let mut ans_len = n;
        for (i, &mode) in modes.iter().enumerate() {
            if n >= TINY && i != best {
                continue;
            }
            let contexts = if i == 0 {
                &self.contexts
            } else {
                let map = projection(rm, mode);
                self.projected.resize(n, 0);
                for (p, &c) in self.projected.iter_mut().zip(&self.contexts) {
                    *p = map[usize::from(c)];
                }
                &self.projected
            };
            rans::encode_hist(
                &self.ranks,
                contexts,
                k,
                ROWS,
                stripe,
                &self.hist[i][..ROWS * k],
                &mut self.trial,
            )?;
            ans_len = ans_len.min(self.trial.len());
            self.winner.trial(mode | 8, &mut self.trial);
        }
        if n < TINY || ans_len >= n {
            z.compress(&self.ranks, &mut self.trial, LEVEL)?;
            self.winner.trial(rm & 1, &mut self.trial);
        }
        Ok(())
    }
}

struct Headers {
    analysis: Vec<u8>,
    anchored: Vec<u8>,
    halves: Vec<u8>,
    values: Vec<u8>,
    actual: Vec<u8>,
    predicted: Vec<u8>,
    classes: Vec<u8>,
    raw_h: Vec<u8>,
    trial: Vec<u8>,
    first: Choice,
    second: Choice,
}

impl Headers {
    fn new() -> Self {
        let buf = || Vec::with_capacity(HEAD_BYTES);
        let bound = 2 * HEAD_BYTES + 32768;
        Self {
            analysis: buf(),
            anchored: buf(),
            halves: buf(),
            values: buf(),
            actual: buf(),
            predicted: buf(),
            classes: buf(),
            raw_h: buf(),
            trial: Vec::with_capacity(bound),
            first: Choice::new(bound),
            second: Choice::new(bound),
        }
    }

    fn encode(
        &mut self,
        q: Tile,
        w: &WeightPick,
        bytes: &mut ByteCoder,
        flags: AblationFlags,
        stripe: usize,
    ) -> Result<()> {
        let info = type_info(q.t)?;
        let rows = q.n / info.block;
        let cols = info.half_bytes;
        let (off, h_off) = if q.t == 14 { (208, 16) } else { (0, 0) };
        self.first.data.clear();
        self.second.data.clear();
        self.values.resize(rows * cols, 0);
        self.classes.resize(rows * cols, 0);
        // F0..F3: literal, prior, analytical and scalar-rescaled prior halves.
        for f in 0..=if flags.no_hdr_pred { 0 } else { 3 } {
            if (f & 1 != 0 && q.bt != q.t) || (f == 3 && w.wm != 1) {
                continue;
            }
            let alpha = if f == 3 { h2d(word(&w.side)) } else { 0.0 };
            for i in 0..rows {
                for j in (0..cols).step_by(2) {
                    let pos = i * info.stride + off + j;
                    let a = word(&bytes.data[pos..]);
                    let d = if f == 0 {
                        a
                    } else {
                        let p = if f == 2 {
                            word(&self.analysis[i * info.hs + h_off + j..])
                        } else {
                            let b = word(&bytes.base[pos..]);
                            if f == 3 {
                                ahalf(h2d(b) * alpha)
                            } else {
                                b
                            }
                        };
                        encode_zigmod(key(a), key(p), u16::MAX)
                    };
                    self.values[j * rows + i] = d as u8;
                    self.values[(j + 1) * rows + i] = (d >> 8) as u8;
                }
            }
            if f == 0 {
                self.halves.clone_from(&self.values);
            }
            bytes.z.compress(&self.values, &mut self.trial, LEVEL)?;
            self.first.trial(f, &mut self.trial);
            if !flags.no_hdr_rans {
                for (j, plane) in self.classes.chunks_exact_mut(rows).enumerate() {
                    plane.fill(j as u8);
                }
                rans::encode(
                    &self.values,
                    &self.classes,
                    256,
                    ROWS,
                    stripe,
                    &mut self.trial,
                )?;
                self.first.trial(f | 4, &mut self.trial);
                self.classes.fill(0);
                rans::encode(
                    &self.values,
                    &self.classes,
                    256,
                    ROWS,
                    stripe,
                    &mut self.trial,
                )?;
                self.first.trial(f | 8, &mut self.trial);
            }
        }
        if q.t < 12 {
            return Ok(());
        }

        // Stage two is conditioned on the true first-stage bits, independent
        // of the choice of F. Q6_K physically puts the scales before its half.
        let k = if q.t == 14 { 256 } else { 64 };
        self.raw_h.resize(rows * info.hs, 0);
        self.values.resize(rows * 16, 0);
        self.actual.resize(rows * 16, 0);
        self.predicted.resize(rows * 16, 0);
        self.classes.resize(rows * 16, 0);
        for (b, a) in bytes
            .data
            .chunks_exact(info.stride)
            .zip(self.actual.as_chunks_mut::<16>().0)
        {
            let offset = if q.t == 14 { 192 } else { 0 };
            unpack_subscales(q.t, &b[offset..offset + info.hs], a)?;
        }
        for s in 0..=if flags.no_hdr_pred { 0 } else { 4 } {
            if (s & 1 != 0 && q.bt != q.t) || (s >= 3 && flags.no_hdr_anchor) {
                continue;
            }
            if q.n >= TINY && (s == 2 || s == 4) {
                // The hot rank pass cached both analytical predictions.
                let packed = if s == 2 {
                    &self.analysis
                } else {
                    &self.anchored
                };
                for (b, p) in packed
                    .chunks_exact(info.hs)
                    .zip(self.predicted.as_chunks_mut::<16>().0)
                {
                    unpack_subscales(q.t, b, p)?;
                }
                if !flags.no_hdr_rans {
                    for (i, (c, &p)) in self.classes.iter_mut().zip(&self.predicted).enumerate() {
                        *c = if q.t == 14 {
                            let m = p.min(p.wrapping_neg());
                            u8::from(m >= 16) + u8::from(m >= 32) + u8::from(m >= 64)
                        } else {
                            ((i / 8) & 1) as u8
                        };
                    }
                }
            } else {
                head_predict(
                    q.bt,
                    q.t,
                    w.wm,
                    q.n,
                    q.width,
                    &bytes.base,
                    &w.side,
                    s << 4,
                    &self.halves,
                    &mut self.raw_h,
                    &mut self.predicted,
                    &mut self.classes,
                )?;
            }
            if s == 0 {
                self.values.clone_from(&self.actual);
            } else {
                for ((v, &a), &p) in self
                    .values
                    .iter_mut()
                    .zip(&self.actual)
                    .zip(&self.predicted)
                {
                    *v = encode_zigmod(u16::from(a), u16::from(p), (k - 1) as u16) as u8;
                }
            }
            bytes.z.compress(&self.values, &mut self.trial, LEVEL)?;
            self.second.trial(s << 4, &mut self.trial);
            if !flags.no_hdr_rans {
                rans::encode(
                    &self.values,
                    &self.classes,
                    k,
                    ROWS,
                    stripe,
                    &mut self.trial,
                )?;
                self.second.trial((s << 4) | 128, &mut self.trial);
            }
        }
        Ok(())
    }
}

struct EncodeArena {
    bytes: ByteCoder,
    headers: Headers,
    residuals: Residuals,
    side_z: Vec<u8>,
    flags: AblationFlags,
    stripe: usize,
}

impl EncodeArena {
    fn new(flags: AblationFlags) -> Result<Self> {
        Ok(Self {
            bytes: ByteCoder::new(QUANT_BYTES)?,
            headers: Headers::new(),
            residuals: Residuals::new(),
            side_z: Vec::with_capacity(MAXE + MAXE / 64),
            flags,
            stripe: if flags.no_large_stripe { 8192 } else { 32768 },
        })
    }

    fn prepare(&mut self, q: Tile, w: &WeightPick) -> Result<()> {
        let info = type_info(q.t)?;
        let f = self.flags;
        let r = &mut self.residuals;
        let h = &mut self.headers;
        r.winner.data.clear();
        r.ranks.resize(q.n, 0);
        r.contexts.resize(q.n, 0);
        let nh = if f.no_hdr_pred {
            0
        } else {
            q.n / info.block * info.hs
        };
        h.analysis.resize(nh, 0);
        let anchor = q.t >= 12 && q.n >= TINY && !f.no_hdr_anchor;
        h.anchored.resize(if anchor { nh } else { 0 }, 0);
        let phase = if f.no_phase {
            0
        } else if f.no_phase9 {
            1
        } else {
            5
        };
        let rm = phase | if f.no_scale_ctx { 0 } else { 2 };
        // Tiny tiles additionally try an unphased permutation. Do not overwrite
        // the original analysis buffers on that second pass.
        for (pass, mode) in [rm, 0].into_iter().enumerate() {
            if pass == 1 && (q.n >= TINY || rm & 1 == 0) {
                break;
            }
            let analyse = pass == 0 && nh != 0;
            prepare_ranks(
                q.bt,
                q.t,
                w.wm,
                mode,
                q.n,
                q.width,
                &self.bytes.base,
                &w.side,
                &self.bytes.data,
                &mut r.ranks,
                &mut r.contexts,
                Some(&mut r.hist[0][..ROWS * info.k]),
                analyse.then_some(h.analysis.as_mut_slice()),
                (analyse && anchor).then_some(h.anchored.as_mut_slice()),
            )?;
            r.trials(mode, info.k, self.stripe, &mut self.bytes.z)?;
        }
        h.encode(q, w, &mut self.bytes, f, self.stripe)
    }

    fn quant(&mut self, q: Tile, w: &WeightPick, out: &mut Candidates) -> Result<()> {
        if w.side.len() >= q.n {
            return Ok(());
        }
        let mut mode = w.wm;
        let mut ns = w.side.len();
        if mode >= 2 {
            self.bytes.z.compress(&w.side, &mut self.side_z, LEVEL)?;
            if self.side_z.len() < ns {
                ns = self.side_z.len();
                mode |= 128;
            }
        }
        if QUANT_SIZE + ns >= self.bytes.data.len() {
            return Ok(());
        }
        self.prepare(q, w)?;
        let first = &self.headers.first;
        let second = &self.headers.second;
        let body = &self.residuals.winner;
        let two = q.t >= 12;
        let nh = first.data.len() + if two { 4 + second.data.len() } else { 0 };
        let plen = QUANT_SIZE + ns + nh + body.data.len();
        if plen >= out.baseline.payload.len() {
            return Ok(());
        }
        let dst = match w.wm {
            2 => &mut out.affine,
            3 => &mut out.rank,
            _ => &mut out.baseline,
        };
        if dst.rec.kind == QUANT && plen >= dst.payload.len() {
            return Ok(());
        }
        let prefix = pack_quant(&Quant {
            bt: q.bt,
            t: q.t,
            mode,
            hm: first.mode | if two { second.mode } else { 0 },
            rm: body.mode,
            width: q.width as u32,
            ns: ns as u32,
            nh: nh as u32,
        });
        let payload = &mut dst.payload;
        payload.clear();
        payload.reserve_exact(plen);
        payload.extend_from_slice(&prefix);
        payload.extend_from_slice(if mode & 128 != 0 {
            &self.side_z
        } else {
            &w.side
        });
        if two {
            payload.extend_from_slice(&(first.data.len() as u32).to_le_bytes());
        }
        payload.extend_from_slice(&first.data);
        if two {
            payload.extend_from_slice(&second.data);
        }
        payload.extend_from_slice(&body.data);
        dst.set(
            QUANT,
            q.pos,
            self.bytes.data.len() as u32,
            q.off,
            self.bytes.base.len() as u32,
        );
        Ok(())
    }

    fn run(
        &mut self,
        fit: &mut FitScratch,
        base: &File,
        target: &File,
        q: Tile,
        out: &mut Candidates,
    ) -> Result<()> {
        let bi = type_info(q.bt)?;
        let ti = type_info(q.t)?;
        self.bytes.base.resize(q.n / bi.block * bi.stride, 0);
        self.bytes.data.resize(q.n / ti.block * ti.stride, 0);
        read_at(base, q.off, &mut self.bytes.base)?;
        read_at(target, q.pos, &mut self.bytes.data)?;
        self.bytes.plain(&mut out.baseline, q.pos, q.off)?;
        out.affine.rec = Record::default();
        out.rank.rec = Record::default();
        if out.baseline.payload.len() <= QUANT_SIZE {
            return Ok(());
        }
        let fits = weight_fit(
            fit,
            q.bt,
            q.t,
            &self.bytes.base,
            &self.bytes.data,
            if q.partial { 0 } else { q.width as u32 },
            self.flags.no_affine || q.partial,
            self.flags.no_lowrank || q.partial,
        )?;
        for w in fits {
            self.quant(q, w, out)?;
        }
        Ok(())
    }
}

// A slot owns exactly one set of result buffers. The dispatcher sends those
// buffers back only after consuming the previous tile. In particular a slow
// tile 0 can never cause an unbounded completion queue, even on error.
struct Slot {
    submit: Option<SyncSender<(Tile, Candidates)>>,
    ready: Receiver<Result<Candidates>>,
    worker: Option<thread::JoinHandle<()>>,
    spare: Candidates,
}

const WORKER_ERR: GdeltaError = GdeltaError::Limit("encoder worker stopped");

impl Slot {
    fn new(base: File, target: File, flags: AblationFlags) -> Result<Self> {
        let (submit, requests) = sync_channel::<(Tile, Candidates)>(1);
        let (responses, ready) = sync_channel(1);
        let worker = thread::Builder::new().spawn(move || {
            // No fitting/entropy arena for a worker that never receives a tile.
            let mut state = None;
            while let Ok((q, mut packets)) = requests.recv() {
                let (arena, fit) = match state.as_mut() {
                    Some(s) => s,
                    None => match EncodeArena::new(flags) {
                        Ok(a) => state.insert((a, FitScratch::default())),
                        Err(e) => {
                            let _ = responses.send(Err(e));
                            break;
                        }
                    },
                };
                let result = arena
                    .run(fit, &base, &target, q, &mut packets)
                    .map(|()| packets);
                if responses.send(result).is_err() {
                    break;
                }
            }
        })?;
        Ok(Self {
            submit: Some(submit),
            ready,
            worker: Some(worker),
            spare: Candidates::default(),
        })
    }

    fn dispatch(&mut self, q: Tile) -> Result<()> {
        self.submit
            .as_ref()
            .ok_or(WORKER_ERR)?
            .send((q, mem::take(&mut self.spare)))
            .map_err(|_| WORKER_ERR)
    }

    fn take(&mut self) -> Result<&Candidates> {
        self.spare = self.ready.recv().map_err(|_| WORKER_ERR)??;
        Ok(&self.spare)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // A pending response always fits in the one-entry channel.
        drop(self.submit.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn history(c: [u64; 4]) -> usize {
    // Charge a full 1% to affine, independently with and without rank.
    let affine = |i: usize| i + usize::from(100 * u128::from(c[i + 1]) <= 99 * u128::from(c[i]));
    let (a, b) = (affine(0), affine(2));
    if c[b] < c[a] {
        b
    } else {
        a
    }
}

// A stream is written first, then read; no appends after read_at (important
// for Windows seek_read). Only short competitions stay in memory. Spill in
// the destination directory, never in an assumed disk-backed system /tmp.
struct Spool<'a> {
    dest: &'a Path,
    buf: Vec<u8>,
    disk: Option<StagedFile>,
    len: u64,
}

impl<'a> Spool<'a> {
    fn new(dest: &'a Path) -> Self {
        Self {
            dest,
            buf: Vec::new(),
            disk: None,
            len: 0,
        }
    }

    fn write(&mut self, data: &[u8]) -> Result<()> {
        let next = self.len.checked_add(data.len() as u64).ok_or(OVERFLOW)?;
        if self.disk.is_none() && next > MAXB as u64 {
            let mut file = StagedFile::new(self.dest)?;
            file.file_mut().write_all(&self.buf)?;
            self.buf.clear();
            self.disk = Some(file);
        }
        if let Some(f) = &mut self.disk {
            f.file_mut().write_all(data)?;
        } else {
            self.buf.extend_from_slice(data);
        }
        self.len = next;
        Ok(())
    }

    fn read(&mut self, pos: u64, dst: &mut [u8]) -> Result<()> {
        let end = pos.checked_add(dst.len() as u64).ok_or(OVERFLOW)?;
        if end > self.len {
            return Err(GdeltaError::Format("truncated encoder spool"));
        }
        if let Some(f) = &mut self.disk {
            read_at(f.file_mut(), pos, dst)?;
        } else {
            // The in-memory alternative is at most MAXB.
            dst.copy_from_slice(&self.buf[pos as usize..end as usize]);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.len = 0;
        self.buf.clear();
        self.disk = None;
    }
}

struct Writer<'a> {
    frames: Spool<'a>,
    stats: PatchStats,
    final_stream: bool,
}

impl<'a> Writer<'a> {
    fn scratch(path: &'a Path) -> Self {
        Self {
            frames: Spool::new(path),
            stats: PatchStats::default(),
            final_stream: false,
        }
    }

    fn output(path: &'a Path) -> Result<Self> {
        // The delta spool doubles as the staging file. Reserve the envelope
        // now so publishing multi-GB deltas never requires a second copy.
        let mut out = Self::scratch(path);
        out.final_stream = true;
        out.frames.disk = Some(StagedFile::new(path)?);
        out.frames.write(&[0; ENV_SIZE])?;
        Ok(out)
    }

    fn write(&mut self, r: &Record, payload: &[u8], meta: bool) -> Result<()> {
        self.frames.write(&pack_record(r))?;
        self.frames.write(payload)?;
        account_record(&mut self.stats, r, payload, meta)
    }

    fn merge(&mut self, mut other: Self, buf: &mut Vec<u8>) -> Result<()> {
        if other.frames.disk.is_none() {
            self.frames.write(&other.frames.buf)?;
        } else {
            let mut pos = 0;
            while pos < other.frames.len {
                let n = (other.frames.len - pos).min(BUF_SIZE as u64);
                buf.resize(n as usize, 0);
                other.frames.read(pos, buf)?;
                self.frames.write(buf)?;
                pos += n;
            }
        }
        // The checked combined byte count above bounds every counter.
        let (dst, src) = (&mut self.stats, other.stats);
        dst.ledger.metadata += src.ledger.metadata;
        dst.ledger.headers += src.ledger.headers;
        dst.ledger.side_info += src.ledger.side_info;
        dst.ledger.residuals += src.ledger.residuals;
        dst.ledger.fallback_raw += src.ledger.fallback_raw;
        fn add(to: &mut [u64], from: &[u64]) {
            for (d, v) in to.iter_mut().zip(from) {
                *d += v;
            }
        }
        add(&mut dst.records, &src.records);
        add(&mut dst.wm, &src.wm);
        add(&mut dst.hm, &src.hm);
        add(&mut dst.rm, &src.rm);
        Ok(())
    }
}

// Any prefix endorsed by all four histories can be written directly to this
// tensor's ordered writer. This can itself be an alias comparison spool, not
// the final patch. Once the first disputed tile is buffered, even unanimously
// agreed later tiles must wait behind it. The 1% rule still needs all costs.
struct TensorCompetition {
    costs: [u64; 4],
    next: u64,
    end: u64,
    nb: u64,
}

impl TensorCompetition {
    fn new(nb: u64, start: u64, end: u64) -> Self {
        Self {
            costs: [0; 4],
            next: start,
            end,
            nb,
        }
    }

    fn push(
        &mut self,
        winners: [&Packet; 4],
        single: bool,
        out: &mut Writer<'_>,
        scratch: &mut Spool<'_>,
    ) -> Result<()> {
        for (c, w) in self.costs.iter_mut().zip(winners) {
            *c = c
                .checked_add(REC_SIZE as u64 + u64::from(w.rec.plen))
                .ok_or(OVERFLOW)?;
        }
        if single {
            let p = winners[history(self.costs)];
            out.write(&p.rec, &p.payload, false)?;
        } else if scratch.len == 0 && winners[1..].iter().all(|&p| std::ptr::eq(p, winners[0])) {
            let p = winners[0];
            // Keep the ordered record-bound checks previously made in replay.
            if p.payload.len() != p.rec.plen as usize {
                return Err(GdeltaError::Format("record payload length"));
            }
            let r = parse_record(
                &pack_record(&p.rec),
                self.nb,
                self.end,
                self.next,
                p.payload.len() as u64,
            )?;
            out.write(&r, &p.payload, false)?;
            self.next += u64::from(r.nout);
        } else {
            // Store each distinct winner once, tagged by every history
            // selecting it. No per-tile index or list of pending jobs.
            let mut seen = 0u8;
            for (a, p) in winners.iter().copied().enumerate() {
                if seen & (1 << a) != 0 {
                    continue;
                }
                let mut mask = 0u8;
                for (j, w) in winners.iter().copied().enumerate() {
                    if std::ptr::eq(w, p) {
                        mask |= 1 << j;
                    }
                }
                seen |= mask;
                scratch.write(&[mask])?;
                scratch.write(&pack_record(&p.rec))?;
                scratch.write(&p.payload)?;
            }
        }
        Ok(())
    }

    fn finish(
        self,
        out: &mut Writer<'_>,
        scratch: &mut Spool<'_>,
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        let (mask, mut next, end) = (1 << history(self.costs), self.next, self.end);
        let mut header = [0; REC_SIZE + 1];
        let mut i = 0;
        while i < scratch.len {
            scratch.read(i, &mut header)?;
            i += header.len() as u64;
            let plen = u32::from_le_bytes([header[6], header[7], header[8], header[9]]);
            if header[0] & mask != 0 {
                let r = parse_record(&header[1..], self.nb, end, next, scratch.len - i)?;
                buf.resize(r.plen as usize, 0);
                scratch.read(i, buf)?;
                out.write(&r, buf, false)?;
                next += u64::from(r.nout);
            }
            i = i.checked_add(u64::from(plen)).ok_or(OVERFLOW)?;
        }
        if next != end || i != scratch.len {
            return Err(GdeltaError::Format("incomplete tensor history"));
        }
        scratch.reset();
        Ok(())
    }
}

struct Delta<'a, 'i> {
    base: &'i File,
    target: &'i File,
    nb: u64,
    nt: u64,
    options: &'i DiffOptions,
    coder: ByteCoder,
    packet: Packet,
    pool: Vec<Slot>,
    scratch: Spool<'a>,
    buf: Vec<u8>,
}

impl<'a> Delta<'a, '_> {
    fn advance(&self, pos: u64) {
        if pos != 0 && pos < self.nt {
            if let Some(progress) = self.options.progress {
                progress(pos, self.nt);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn span(
        &mut self,
        out: &mut Writer<'a>,
        mut pos: u64,
        end: u64,
        limit: usize,
        prior: Option<&Tensor>,
        meta: bool,
        cutoff: u64,
    ) -> Result<()> {
        let mut off = prior.map_or(0, |b| b.offset);
        while pos < end && out.frames.len <= cutoff {
            let n = (end - pos).min(limit as u64);
            self.coder.data.resize(n as usize, 0);
            read_at(self.target, pos, &mut self.coder.data)?;
            self.coder.base.clear();
            if prior.is_some() {
                self.coder.base.resize(n as usize, 0);
                read_at(self.base, off, &mut self.coder.base)?;
            }
            self.coder.plain(&mut self.packet, pos, off)?;
            out.write(&self.packet.rec, &self.packet.payload, meta)?;
            pos += n;
            off += n;
            if out.final_stream {
                self.advance(pos);
            }
        }
        Ok(())
    }

    fn metadata(&mut self, out: &mut Writer<'a>, bi: &GgufIndex, ti: &GgufIndex) -> Result<()> {
        let end = ti.data_start;
        if self.options.flags.no_kv_diff || !bi.has_kv() || !ti.has_kv() {
            return self.span(out, 0, end, MAXB, None, true, u64::MAX);
        }
        let mut plain = Writer::scratch(out.frames.dest);
        let mut diff = Writer::scratch(out.frames.dest);
        self.span(&mut plain, 0, end, MAXB, None, true, u64::MAX)?;
        let mut next = 0;
        metadata_matches(bi, ti, self.base, self.target, |pos, off, n| {
            self.span(&mut diff, next, pos, MAXB, None, true, u64::MAX)?;
            let rec = Record {
                kind: COPY,
                nout: n,
                plen: 0,
                pos,
                off,
                bn: n,
            };
            diff.write(&rec, &[], true)?;
            next = pos + u64::from(n);
            Ok(())
        })?;
        self.span(&mut diff, next, end, MAXB, None, true, u64::MAX)?;
        let chosen = if diff.frames.len < plain.frames.len {
            diff
        } else {
            plain
        };
        out.merge(chosen, &mut self.buf)?;
        self.advance(end);
        Ok(())
    }

    fn quantized(&mut self, out: &mut Writer<'a>, x: &Tensor, b: &Tensor) -> Result<()> {
        let (bt, tt) = (type_info(b.ty)?, type_info(x.ty)?);
        let width = x.dims[0];
        let partial = width > MAXE as u64;
        let chunk = if partial {
            MAXE as u64
        } else {
            MAXE as u64 / width * width
        };
        let tiles = x.count.div_ceil(chunk);
        // GGUF indexing already checked both extents and whole-block rows.
        // MAXE is divisible by every supported block size, so splitting an
        // oversized row leaves a valid pair even on the last partial tile.
        let tile = |i: u64| {
            let j = i * chunk;
            let n = (x.count - j).min(chunk) as usize;
            Tile {
                pos: x.offset + j / tt.block as u64 * tt.stride as u64,
                off: b.offset + j / bt.block as u64 * bt.stride as u64,
                n,
                width: if partial { n } else { width as usize },
                bt: b.ty,
                t: x.ty,
                partial,
            }
        };
        let jobs = self.pool.len() as u64;
        for i in 0..tiles.min(jobs) {
            self.pool[i as usize].dispatch(tile(i))?;
        }
        let mut competition = TensorCompetition::new(self.nb, x.offset, x.offset + x.bytes);
        for i in 0..tiles {
            let slot = (i % jobs) as usize;
            let winners = self.pool[slot].take()?.winners();
            competition.push(winners, tiles == 1, out, &mut self.scratch)?;
            let pos = winners[0].rec.pos + u64::from(winners[0].rec.nout);
            if out.final_stream {
                self.advance(pos);
            }
            if tiles - i > jobs {
                self.pool[slot].dispatch(tile(i + jobs))?;
            }
        }
        if tiles > 1 {
            competition.finish(out, &mut self.scratch, &mut self.buf)?;
        }
        Ok(())
    }

    fn matched(
        &mut self,
        out: &mut Writer<'a>,
        x: &Tensor,
        b: &Tensor,
        limit: usize,
    ) -> Result<()> {
        if is_quant(x.ty) && is_quant(b.ty) {
            self.quantized(out, x, b)
        } else {
            self.span(
                out,
                x.offset,
                x.offset + x.bytes,
                limit,
                (x.ty == b.ty).then_some(b),
                false,
                u64::MAX,
            )
        }
    }

    fn same_tensor_bytes(&mut self, a: &Tensor, x: &Tensor) -> Result<bool> {
        if a.bytes != x.bytes {
            return Ok(false);
        }
        let mut done = 0u64;
        while done < x.bytes {
            let n = (x.bytes - done).min(BUF_SIZE as u64) as usize;
            self.coder.base.resize(n, 0);
            self.coder.data.resize(n, 0);
            read_at(self.base, a.offset + done, &mut self.coder.base)?;
            read_at(self.target, x.offset + done, &mut self.coder.data)?;
            if self.coder.base != self.coder.data {
                return Ok(false);
            }
            done += n as u64;
        }
        Ok(true)
    }

    fn tensor(&mut self, out: &mut Writer<'a>, x: &Tensor, bi: &GgufIndex) -> Result<()> {
        let info = type_info(x.ty)?;
        let limit = MAXE / info.block * info.stride;
        let end = x.offset + x.bytes;
        let prior = bi.find(&x.name);
        let same = prior.filter(|b| b.dims == x.dims);
        if let Some(b) = same.filter(|b| b.ty == x.ty) {
            return self.matched(out, x, b, limit);
        }
        let alias = if !self.options.flags.no_alias {
            alias_pick(bi, x, self.base, self.target)?
        } else {
            None
        };
        match (same, alias) {
            (Some(b), None) => self.matched(out, x, b, limit),
            (Some(b), Some(a)) => {
                // Fast path: if the cross-name alias is byte-identical to x,
                // COPY/ZERO records are strictly optimal and avoid encoding b.
                if a.ty == x.ty && self.same_tensor_bytes(a, x)? {
                    return self.matched(out, x, a, limit);
                }
                let mut orig = Writer::scratch(out.frames.dest);
                let mut alt = Writer::scratch(out.frames.dest);
                self.matched(&mut orig, x, b, limit)?;
                self.matched(&mut alt, x, a, limit)?;
                let chosen = if alt.frames.len < orig.frames.len {
                    alt
                } else {
                    orig
                };
                out.merge(chosen, &mut self.buf)?;
                self.advance(end);
                Ok(())
            }
            (None, Some(a)) => {
                let mut delta = Writer::scratch(out.frames.dest);
                let mut plain = Writer::scratch(out.frames.dest);
                self.matched(&mut delta, x, a, limit)?;
                // Abort only if the immutable no-base prefix already loses.
                self.span(
                    &mut plain,
                    x.offset,
                    end,
                    limit,
                    None,
                    false,
                    delta.frames.len,
                )?;
                let chosen = if delta.frames.len < plain.frames.len {
                    delta
                } else {
                    plain
                };
                out.merge(chosen, &mut self.buf)?;
                self.advance(end);
                Ok(())
            }
            (None, None) => self.span(out, x.offset, end, limit, None, false, u64::MAX),
        }
    }

    fn run(mut self, out: &mut Writer<'a>) -> Result<()> {
        let bi = gguf_index(self.base, self.nb)?;
        let ti = gguf_index(self.target, self.nt)?;
        self.metadata(out, &bi, &ti)?;
        let mut next = ti.data_start;
        for x in &ti.tensors {
            self.span(out, next, x.offset, MAXB, None, false, u64::MAX)?;
            self.tensor(out, x, &bi)?;
            next = x.offset + x.bytes;
        }
        self.span(out, next, self.nt, MAXB, None, false, u64::MAX)
    }
}

fn admitted(options: &DiffOptions) -> Result<usize> {
    // Three 32 MiB units per encoder worker: fitting, entropy/byte scratch,
    // pending results + Zstd context. Reserve H=256, S=256 and a 1 MiB gap.
    let cap = match options.max_mem_mib {
        0 => 1536,
        n => n.min(1536),
    };
    let slots = cap.saturating_sub(513) / 96;
    if slots == 0 {
        return Err(GdeltaError::Limit("diff requires at least 609 MiB"));
    }
    let requested = if options.threads == 0 {
        8
    } else {
        options.threads
    };
    let cpus = thread::available_parallelism().map_or(1, usize::from);
    Ok(requested.min(cpus).min(20).min(slots))
}

fn guard_needed(guard: GuardMode, nt: u64, delta: u64) -> bool {
    match guard {
        GuardMode::Off => false,
        GuardMode::Strict => true,
        GuardMode::Auto => nt <= (32 << 20) || 100 * u128::from(delta) > 65 * u128::from(nt),
    }
}

fn guard_kind(delta: u64, reference: u64) -> u8 {
    let (p, z) = (u128::from(delta), u128::from(reference));
    if p < z + ENV_SIZE as u128 && p * 200 <= z * 201 {
        DELTA
    } else if reference < BARE_LIMIT {
        BARE
    } else {
        WRAPPED
    }
}

fn guard<'a>(target: &File, nt: u64, delta: Writer<'a>) -> Result<(Writer<'a>, u8, u64)> {
    let mut fallback = Writer::output(delta.frames.dest)?;
    let mut emitted = 0u64;
    let reference = standalone_zstd9(
        |pos, dst| read_at(target, pos, dst),
        nt,
        |part| {
            emitted = emitted.checked_add(part.len() as u64).ok_or(OVERFLOW)?;
            // Still run the exact pledged stream to completion. Once even
            // its prefix loses, there's no need to spool any more of it.
            if guard_kind(delta.frames.len, emitted) != DELTA {
                fallback.frames.write(part)?;
            }
            Ok(())
        },
    )?;
    if reference == 0 || reference != emitted {
        return Err(GdeltaError::Zstd("inconsistent reference length"));
    }
    let kind = guard_kind(delta.frames.len, reference);
    if kind == DELTA {
        return Ok((delta, kind, reference));
    }
    if fallback.frames.len != reference.checked_add(ENV_SIZE as u64).ok_or(OVERFLOW)? {
        return Err(GdeltaError::Zstd("incomplete reference spool"));
    }
    if kind == BARE {
        // Only a short (<17,600 bytes) frame ever needs shifting.
        let mut bare = vec![0; reference as usize];
        fallback.frames.read(ENV_SIZE as u64, &mut bare)?;
        let file = fallback.frames.disk.as_mut().ok_or(WORKER_ERR)?.file_mut();
        file.rewind()?;
        file.write_all(&bare)?;
        file.set_len(reference)?;
        fallback.frames.len = reference;
    }
    Ok((fallback, kind, reference))
}

pub(crate) fn diff(
    base: &Path,
    target: &Path,
    patch: &Path,
    options: &DiffOptions,
) -> Result<PatchStats> {
    if [base, target, patch]
        .iter()
        .any(|p| p.as_os_str().is_empty())
    {
        return Err(GdeltaError::InvalidArg("missing path"));
    }
    let jobs = admitted(options)?;
    let b = File::open(base)?;
    let t = File::open(target)?;
    reject_alias(patch, base)?;
    reject_alias(patch, target)?;
    let (nb, nt) = (b.metadata()?.len(), t.metadata()?.len());
    if let Some(progress) = options.progress {
        progress(0, nt);
    }
    let base_sha = file_sha256(&b, nb)?;
    let target_sha = file_sha256(&t, nt)?;
    let mut delta = Writer::output(patch)?;
    let mut pool = Vec::with_capacity(jobs);
    for _ in 0..jobs {
        pool.push(Slot::new(
            reopen(base, &b)?,
            reopen(target, &t)?,
            options.flags,
        )?);
    }
    Delta {
        base: &b,
        target: &t,
        nb,
        nt,
        options,
        coder: ByteCoder::new(MAXB)?,
        packet: Packet::default(),
        pool,
        scratch: Spool::new(patch),
        buf: Vec::with_capacity(QUANT_BYTES),
    }
    .run(&mut delta)?; // consumes and joins every worker before the guard
    drop(b);
    let (mut out, kind, reference) = if guard_needed(options.guard, nt, delta.frames.len) {
        guard(&t, nt, delta)?
    } else {
        (delta, DELTA, 0)
    };
    drop(t);
    let mut stats = out.stats;
    account_envelope(&mut stats, kind, if kind == DELTA { 0 } else { reference })?;
    let mut staged = out.frames.disk.take().ok_or(WORKER_ERR)?;
    if kind != BARE {
        let env = Envelope {
            kind,
            nb,
            nt,
            base_sha,
            target_sha,
        };
        staged.file_mut().rewind()?;
        staged.file_mut().write_all(&pack_envelope(&env))?;
    }
    stats.kind = kind;
    stats.threads = jobs;
    stats.metadata_known = true;
    stats.base_bytes = nb;
    stats.target_bytes = nt;
    stats.patch_bytes = staged.file_mut().metadata()?.len();
    stats.reference_bytes = reference; // zero signifies no comparison
    stats.base_sha256 = base_sha;
    stats.target_sha256 = target_sha;
    if stats.ledger.total() != stats.patch_bytes || stats.patch_bytes != out.frames.len {
        return Err(GdeltaError::Integrity("encoder ledger mismatch"));
    }
    if reference != 0 && 200 * u128::from(stats.patch_bytes) > 201 * u128::from(reference) {
        return Err(GdeltaError::Integrity("standalone size guard"));
    }
    if let Some(progress) = options.progress {
        progress(nt, nt);
    }
    staged.commit()?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_histories() {
        assert_eq!(history([1000, 990, 990, 985]), 1);
        assert_eq!(history([1000, 991, 999, 990]), 2);
        assert_eq!(history([1000, 990, 900, 891]), 3);
        assert_eq!(history([u64::MAX; 4]), 0);
    }

    // This fixture tests framing, not Zstandard: variable-length ZSTD packet
    // bodies are opaque here just as they are to tensor history selection.
    fn history_packet(pos: u64, nout: u32, len: usize, marker: u8) -> Packet {
        let mut p = Packet {
            payload: vec![marker; len],
            ..Packet::default()
        };
        p.set(ZSTD, pos, nout, 0, 0);
        p
    }

    #[test]
    fn stream_exactly_the_unanimous_prefix() -> Result<()> {
        let path = Path::new("in-memory-history-test");
        let a = history_packet(100, 1000, 840, 1);
        let b = history_packet(1100, 1000, 100, 2);
        let c = history_packet(1100, 1000, 98, 3);
        let d = history_packet(2100, 1000, 20, 4);

        // The disputed two-byte saving clears 1% of that tile alone, but
        // not 1% of the entire tensor. Ignoring the prefix would change bytes.
        let mut stream = TensorCompetition::new(0, 100, 3100);
        let mut out = Writer::scratch(path);
        let mut scratch = Spool::new(path);
        stream.push([&a; 4], false, &mut out, &mut scratch)?;
        assert_eq!(scratch.len, 0);
        assert_eq!(out.frames.len, (REC_SIZE + 840) as u64);
        stream.push([&b, &c, &b, &c], false, &mut out, &mut scratch)?;
        let diverged = scratch.len;
        assert!(diverged > 0);
        stream.push([&d; 4], false, &mut out, &mut scratch)?;
        assert_eq!(scratch.len, diverged + (1 + REC_SIZE + 20) as u64);
        assert_eq!(out.frames.len, (REC_SIZE + 840) as u64);
        stream.finish(&mut out, &mut scratch, &mut Vec::new())?;
        let mut expected = Writer::scratch(path);
        for p in [&a, &b, &d] {
            expected.write(&p.rec, &p.payload, false)?;
        }
        assert_eq!(expected.frames.buf, out.frames.buf);
        assert_eq!(expected.stats.records, out.stats.records);
        assert_eq!(expected.stats.ledger.total(), out.stats.ledger.total());
        assert_eq!(scratch.len, 0);
        Ok(())
    }

    #[test]
    fn first_tile_disputes_exactly_one_percent() -> Result<()> {
        // Full record costs: 100 + 100 vs 98 + 100, so the exact 1%
        // boundary must select affine, updating both frame bytes and counts.
        let path = Path::new("in-memory-history-test");
        let a = history_packet(0, 256, 100 - REC_SIZE, 1);
        let b = history_packet(0, 256, 98 - REC_SIZE, 2);
        let c = history_packet(256, 256, 100 - REC_SIZE, 3);
        let mut stream = TensorCompetition::new(0, 0, 512);
        let mut out = Writer::scratch(path);
        let mut scratch = Spool::new(path);
        stream.push([&a, &b, &a, &b], false, &mut out, &mut scratch)?;
        stream.push([&c; 4], false, &mut out, &mut scratch)?;
        assert_eq!(out.frames.len, 0);
        stream.finish(&mut out, &mut scratch, &mut Vec::new())?;
        let mut expected = Writer::scratch(path);
        for p in [&b, &c] {
            expected.write(&p.rec, &p.payload, false)?;
        }
        assert_eq!(expected.frames.buf, out.frames.buf);
        Ok(())
    }

    #[test]
    fn consensus_keeps_order_bounds_and_avoids_scratch() -> Result<()> {
        let path = Path::new("in-memory-history-test");
        let a = history_packet(17, 256, 11, 1);
        let b = history_packet(273, 256, 13, 2);
        let mut out = Writer::scratch(path);
        let mut scratch = Spool::new(path);
        let mut stream = TensorCompetition::new(0, 17, 529);
        assert!(stream.push([&b; 4], false, &mut out, &mut scratch).is_err());
        assert_eq!(out.frames.len, 0);
        let mut stream = TensorCompetition::new(0, 17, 529);
        for p in [&a, &b] {
            stream.push([p; 4], false, &mut out, &mut scratch)?;
        }
        assert_eq!(scratch.len, 0);
        assert!(scratch.disk.is_none());
        assert_eq!(out.frames.len, (2 * REC_SIZE + 11 + 13) as u64);
        stream.finish(&mut out, &mut scratch, &mut Vec::new())?;
        let (mut bad, mut stream) = (
            history_packet(0, 256, 5, 3),
            TensorCompetition::new(0, 0, 256),
        );
        bad.rec.plen = 3;
        assert!(stream
            .push([&bad; 4], false, &mut out, &mut scratch)
            .is_err());
        Ok(())
    }

    #[test]
    fn guard_boundaries() {
        assert!(!guard_needed(GuardMode::Off, 1, 1));
        assert!(guard_needed(GuardMode::Strict, u64::MAX, 1));
        assert!(guard_needed(GuardMode::Auto, 32 << 20, 1));
        assert!(!guard_needed(GuardMode::Auto, 100 << 20, 65 << 20));
        assert!(guard_needed(GuardMode::Auto, 100 << 20, (65 << 20) + 1));
        assert!(guard_needed(GuardMode::Auto, u64::MAX, u64::MAX));
        assert_eq!(guard_kind(201, 200), DELTA);
        assert_eq!(guard_kind(202, 200), BARE);
        assert_eq!(guard_kind(17687, 17599), BARE);
        assert_eq!(guard_kind(17687, 17600), DELTA);
        assert_eq!(guard_kind(17688, 17600), WRAPPED);
        assert_eq!(guard_kind(u64::MAX, u64::MAX), DELTA);
    }

    #[test]
    fn memory_and_projection() {
        let mut opts = DiffOptions {
            max_mem_mib: 608,
            ..DiffOptions::default()
        };
        assert!(admitted(&opts).is_err());
        opts.max_mem_mib += 1;
        assert_eq!(admitted(&opts).unwrap(), 1);
        assert_eq!(&projection(7, 3)[9..18], &[5, 5, 6, 6, 7, 7, 8, 8, 9]);
        assert_eq!(&projection(7, 1)[27..], &[0, 0, 1, 1, 2, 2, 3, 3, 4]);
        assert_eq!(projection(2, 0), [0; 36]);
    }

    #[test]
    fn scratch_spills_and_resets() -> Result<()> {
        let dest = std::env::temp_dir().join("gdelta-encoder-spool");
        let mut s = Spool::new(&dest);
        s.write(&vec![3; MAXB])?;
        assert!(s.disk.is_none());
        s.write(&[5])?;
        assert!(s.disk.is_some());
        let mut edge = [0; 2];
        s.read(MAXB as u64 - 1, &mut edge)?;
        assert_eq!(edge, [3, 5]);
        assert!(s.read(MAXB as u64, &mut edge).is_err());
        s.reset();
        assert!(s.disk.is_none());
        s.write(&[7, 11])?;
        s.read(0, &mut edge)?;
        assert_eq!(edge, [7, 11]);
        Ok(())
    }

    #[test]
    fn oversized_row_splits_and_disables_matrix_modes() -> Result<()> {
        // One Q4_0 row with a full tile and a short tail. Sign reversal of
        // non-extreme quantized values favors w1 over the byte/XOR trials.
        const N: usize = MAXE + 4096;
        let dest = std::env::temp_dir().join("gdelta-oversized-row");
        let mut base = StagedFile::new(&dest)?;
        let mut target = StagedFile::new(&dest)?;
        let mut a = Vec::with_capacity(N / 32 * 18);
        let mut b = Vec::with_capacity(N / 32 * 18);
        let mut seed = 42u64;
        let mut digit = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) % 15 + 1) as u8
        };
        for _ in 0..N / 32 {
            a.extend_from_slice(&0x3c00u16.to_le_bytes());
            b.extend_from_slice(&0x3c00u16.to_le_bytes());
            for _ in 0..16 {
                let (lo, hi) = (digit(), digit());
                a.push(lo | (hi << 4));
                b.push((16 - lo) | ((16 - hi) << 4));
            }
        }
        base.file_mut().write_all(&a)?;
        target.file_mut().write_all(&b)?;
        let x = Tensor {
            name: b"wide".to_vec(),
            dims: [N as u64, 0, 0, 0],
            ty: 2,
            offset: 0,
            count: N as u64,
            bytes: a.len() as u64,
        };
        let opts = DiffOptions::default();
        // Private staged inputs: hand independent file handles straight to
        // the only worker (no reopening through a public file name).
        let slot = Slot::new(
            base.file_mut().try_clone()?,
            target.file_mut().try_clone()?,
            opts.flags,
        )?;
        let mut d = Delta {
            base: base.file_mut(),
            target: target.file_mut(),
            nb: x.bytes,
            nt: x.bytes,
            options: &opts,
            coder: ByteCoder::new(MAXB)?,
            packet: Packet::default(),
            pool: vec![slot],
            scratch: Spool::new(&dest),
            buf: Vec::new(),
        };
        let mut out = Writer::scratch(&dest);
        d.quantized(&mut out, &x, &x)?;
        assert_eq!(out.stats.wm, [0, 2, 0, 0]);
        assert_eq!(out.frames.len, out.stats.ledger.total());
        let mut pos = 0u64;
        let mut at = 0u64;
        for width in [MAXE, 4096] {
            let mut hdr = [0; REC_SIZE];
            out.frames.read(at, &mut hdr)?;
            at += REC_SIZE as u64;
            let r = parse_record(&hdr, x.bytes, x.bytes, pos, out.frames.len - at)?;
            let mut payload = vec![0; r.plen as usize];
            out.frames.read(at, &mut payload)?;
            let quant = crate::wire::parse_quant(&r, &payload)?;
            assert_eq!(quant.q.width as usize, width);
            assert_eq!(quant.n, width);
            at += u64::from(r.plen);
            pos += u64::from(r.nout);
        }
        assert_eq!(at, out.frames.len);
        assert_eq!(pos, x.bytes);
        Ok(())
    }
}
