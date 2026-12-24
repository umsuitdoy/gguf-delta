//! Streaming GDL2 decoder. A slot follows a complete record from the first
//! payload read until both target hashing and ordered writing are finished.
mod metadata;

use self::metadata::Ledger;
use crate::io::{file_sha256, read_at, reject_alias, reopen, StagedFile, BUF_SIZE};
use crate::rans;
use crate::sha256::Sha256;
use crate::tile_kernel::{
    decode_fitting_q6, decode_fitting_symmetric, decode_tile, head_predict, head_restore,
    Q6_FITTING_HEADER_MODE, Q6_SUB_LUT_LEN,
};
use crate::wire::{
    account_envelope, is_zstd, parse_envelope, parse_quant, parse_record, type_info, validate_side,
    QuantView, Record, BARE, BARE_LIMIT, COPY, DELTA, ENV_SIZE, MAXB, MAXE, QUANT, RAW, REC_SIZE,
    XOR_Z, ZERO, ZSTD,
};
use crate::zstd_codec::{zstd_decode_whole, zstd_preflight, zstd_preflight_at, ZstdDecoderCtx};
use crate::GdeltaError::{Format, Integrity, InvalidArg, Limit};
use crate::{ApplyOptions, Digest, PatchStats, Progress, Result};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread;

// slot6.md §10: all figures are MiB, including one extra MiB of headroom.
fn admission(options: &ApplyOptions, delta: bool) -> Result<usize> {
    let ceiling = match options.max_mem_mib {
        0 => 1536,
        n => n,
    };
    let budget = ceiling.saturating_sub(1 + 256 + 256);
    if !delta {
        return if budget >= 192 {
            Ok(1)
        } else {
            Err(Limit("whole-frame decoding requires at least 705 MiB"))
        };
    }
    let online = thread::available_parallelism().map_or(1, usize::from);
    let requested = if options.threads == 0 {
        online
    } else {
        options.threads
    };
    let slots = requested.min(online).min(20).min(budget / 32);
    if slots == 0 {
        return Err(Limit("delta decoding requires at least 545 MiB"));
    }
    Ok(slots)
}

// Reserve complete fixed arenas at admission, but only touch pages on demand.
// Reuse the high-water mark rather than zeroing them for each shorter job.
fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Limit("decoder arena allocation"))?;
    Ok(v)
}

fn scratch<T: Default + Clone>(buf: &mut Vec<T>, n: usize) -> Result<&mut [T]> {
    if n > buf.capacity() {
        return Err(Format("record exceeds decoder arena"));
    }
    if buf.len() < n {
        buf.resize(n, T::default());
    }
    Ok(&mut buf[..n])
}

// The job is the movable part of a slot. A channel transfer moves only Vec
// descriptors; there is never a second allocated or copied result buffer.
struct Job {
    record: Record,
    patch_buf: Vec<u8>,
    out_buf: Vec<u8>,
}

impl Job {
    fn new() -> Result<Self> {
        Ok(Self {
            record: Record::default(),
            patch_buf: reserve(MAXB)?,
            out_buf: reserve(MAXB)?,
        })
    }

    fn payload(&self) -> &[u8] {
        &self.patch_buf[..self.record.plen as usize]
    }

    fn output(&self) -> &[u8] {
        &self.out_buf[..self.record.nout as usize]
    }
}

// With the associated Job: 12 MiB payload/base/output, 2 MiB side and
// ranks, <1 MiB header planes, 640 KiB entropy LUTs, bounded single-shot
// Zstd context. No per-record or per-stripe allocations.
struct WorkerArena {
    base_buf: Vec<u8>,
    side_buf: Vec<u8>,
    ranks: Vec<u8>,
    hdr_buf: Vec<u8>,
    predictions: Vec<u8>,
    logical: Vec<u8>,
    contexts: Vec<u8>,
    lut_buf: Vec<u32>,
    zstd: ZstdDecoderCtx,
}

fn weight_side<'a>(
    q: &QuantView<'a>,
    side_buf: &'a mut Vec<u8>,
    zstd: &mut ZstdDecoderCtx,
) -> Result<&'a [u8]> {
    if q.mode & 128 == 0 {
        return Ok(q.side); // parse_quant already checked the unpacked side.
    }
    let n = zstd_preflight(q.side, false)?;
    if n <= u64::from(q.ns) || n >= q.n as u64 {
        return Err(Format("compressed weight side size"));
    }
    let side = scratch(side_buf, n as usize)?;
    zstd.decompress(q.side, side)?;
    validate_side(q, side)?;
    Ok(side)
}

fn rank_rows(rm: u8) -> usize {
    let phases = match rm & 5 {
        5 => 9,
        1 => 5,
        _ => 1,
    };
    phases * if rm & 2 != 0 { 4 } else { 1 }
}

fn rank_body<'a, 'b>(
    q: &QuantView<'a>,
    ranks_buf: &'a mut Vec<u8>,
    lut_buf: &'b mut Vec<u32>,
    zstd: &mut ZstdDecoderCtx,
) -> Result<(&'a [u8], &'b mut [u32])> {
    let (body, lut_n) = if q.rm & 8 != 0 {
        (q.ranks, rank_rows(q.rm) * 4096)
    } else {
        let ranks = scratch(ranks_buf, q.n)?;
        zstd.decompress(q.ranks, ranks)?;
        (&*ranks, 0)
    };
    let lut = scratch(lut_buf, lut_n)?;
    Ok((body, lut))
}

fn check_frame(data: &[u8], n: usize) -> Result<()> {
    if zstd_preflight(data, false)? != n as u64 {
        return Err(Format("incorrect decoded frame length"));
    }
    Ok(())
}

impl WorkerArena {
    fn new() -> Result<Self> {
        Ok(Self {
            base_buf: reserve(MAXB)?,
            side_buf: reserve(MAXE)?,
            ranks: reserve(MAXE)?,
            hdr_buf: reserve(MAXE / 8)?,
            predictions: reserve(MAXE / 16)?,
            logical: reserve(MAXE / 8)?,
            contexts: reserve(MAXE / 8)?,
            lut_buf: reserve(36 * 4096 + Q6_SUB_LUT_LEN)?,
            zstd: ZstdDecoderCtx::new()?,
        })
    }

    // Stage 1 contexts depend only on byte-plane number. These streams can
    // therefore be checked in full during inspect, even without the base.
    fn half_planes(&mut self, q: &QuantView<'_>) -> Result<usize> {
        let planes = type_info(q.t)?.half_bytes;
        let n = planes * q.blocks;
        let bytes = scratch(&mut self.logical, n)?;
        let coder = (q.hm >> 2) & 3;
        if coder == 0 {
            self.zstd.decompress(q.h1, bytes)?;
        } else {
            let ctx = scratch(&mut self.contexts, n)?;
            let rows = if coder == 1 { planes } else { 1 };
            for (i, plane) in ctx.chunks_exact_mut(q.blocks).enumerate() {
                plane.fill(if coder == 1 { i as u8 } else { 0 });
            }
            let lut = scratch(&mut self.lut_buf, rows * 4096)?;
            rans::decode(q.h1, ctx, 256, rows, lut, bytes)?;
        }
        Ok(n)
    }

    fn quant(&mut self, r: &Record, payload: &[u8], out: Option<&mut [u8]>) -> Result<()> {
        self.quant_route::<true>(r, payload, out)
    }

    // The unmodified path remains available to the in-memory paired regression test.
    fn quant_route<const FUSE_SYMMETRIC: bool>(
        &mut self,
        r: &Record,
        payload: &[u8],
        out: Option<&mut [u8]>,
    ) -> Result<()> {
        let q = parse_quant(r, payload)?;
        let ty = type_info(q.t)?;
        let half_n = self.half_planes(&q)?;
        let side = weight_side(&q, &mut self.side_buf, &mut self.zstd)?;
        let sub_n = if q.t >= 12 { 16 * q.blocks } else { 0 };
        let sub_k = if q.t == 14 { 256 } else { 64 };
        let sub_rows = if q.t == 14 || (q.hm >> 4) & 7 == 3 {
            4
        } else {
            2
        };
        let Some(out) = out else {
            // Structural scan only: no way to check conditional rank contexts
            // or all predicted subscales without the referenced base bytes.
            if sub_n != 0 {
                if q.hm & 128 != 0 {
                    rans::parse(q.h2, sub_n, sub_k, sub_rows)?;
                } else {
                    check_frame(q.h2, sub_n)?;
                }
            }
            if q.rm & 8 != 0 {
                rans::parse(q.ranks, q.n, ty.k, rank_rows(q.rm))?;
            } else {
                check_frame(q.ranks, q.n)?;
            }
            return Ok(());
        };

        let base = &self.base_buf[..r.bn as usize];
        if q.t == 14 && q.hm == Q6_FITTING_HEADER_MODE && q.rm & 8 != 0 {
            let rank_len = rank_rows(q.rm) * 4096;
            let (rank_lut, sub_lut) =
                scratch(&mut self.lut_buf, rank_len + Q6_SUB_LUT_LEN)?.split_at_mut(rank_len);
            return decode_fitting_q6(
                &q,
                base,
                side,
                &self.logical[..half_n],
                rank_lut,
                sub_lut,
                out,
            );
        }
        if FUSE_SYMMETRIC && matches!(q.t, 2 | 6 | 8) && matches!(q.hm, 2 | 6 | 10) {
            let (body, lut) = rank_body(&q, &mut self.ranks, &mut self.lut_buf, &mut self.zstd)?;
            return decode_fitting_symmetric(
                &q,
                base,
                side,
                &self.logical[..half_n],
                body,
                lut,
                out,
            );
        }
        let width = q.width as usize;
        let headers = scratch(&mut self.hdr_buf, q.blocks * ty.hs)?;
        let pred = scratch(&mut self.predictions, sub_n)?;
        let ctx = scratch(&mut self.contexts, sub_n)?;
        head_predict(
            q.bt,
            q.t,
            q.wm,
            q.n,
            width,
            base,
            side,
            q.hm,
            &self.logical[..half_n],
            headers,
            pred,
            ctx,
        )?;
        if sub_n != 0 {
            // True half bits (not rounded reconstructed floats) anchor stage 2.
            let logical = scratch(&mut self.logical, sub_n)?;
            if q.hm & 128 != 0 {
                let lut = scratch(&mut self.lut_buf, sub_rows * 4096)?;
                rans::decode(q.h2, ctx, sub_k, sub_rows, lut, logical)?;
            } else {
                self.zstd.decompress(q.h2, logical)?;
            }
            head_restore(q.t, q.n, q.hm, headers, pred, logical)?;
        }
        let (body, lut) = rank_body(&q, &mut self.ranks, &mut self.lut_buf, &mut self.zstd)?;
        decode_tile(
            q.bt, q.t, q.wm, q.rm, q.n, width, base, side, headers, body, lut, out,
        )
    }

    fn decode(&mut self, base: &File, job: &mut Job) -> Result<()> {
        let r = &job.record;
        let payload = &job.patch_buf[..r.plen as usize];
        let out = scratch(&mut job.out_buf, r.nout as usize)?;
        match r.kind {
            ZERO => out.fill(0),
            RAW => out.copy_from_slice(payload),
            ZSTD => self.zstd.decompress(payload, out)?,
            COPY => read_at(base, r.off, out)?,
            XOR_Z => {
                let src = scratch(&mut self.base_buf, r.bn as usize)?;
                read_at(base, r.off, src)?;
                self.zstd.decompress(payload, out)?;
                for (byte, x) in out.iter_mut().zip(src) {
                    *byte ^= *x;
                }
            }
            QUANT => {
                read_at(base, r.off, scratch(&mut self.base_buf, r.bn as usize)?)?;
                self.quant(r, payload, Some(out))?;
            }
            _ => return Err(Format("invalid record kind")),
        }
        Ok(())
    }

    fn inspect<'a>(
        &mut self,
        r: &Record,
        payload: &'a [u8],
        buf: &'a mut Vec<u8>,
        need_prefix: bool,
    ) -> Result<&'a [u8]> {
        match r.kind {
            RAW => return Ok(payload),
            ZERO | ZSTD if need_prefix => {
                let out = scratch(buf, r.nout as usize)?;
                if r.kind == ZERO {
                    out.fill(0);
                } else {
                    self.zstd.decompress(payload, out)?;
                }
                return Ok(out);
            }
            ZSTD | XOR_Z => check_frame(payload, r.nout as usize)?,
            QUANT => self.quant(r, payload, None)?,
            ZERO | COPY => {}
            _ => return Err(Format("invalid record kind")),
        }
        Ok(&[])
    }
}

struct Records<'a> {
    reader: BufReader<&'a mut File>,
    remaining: u64,
    nb: u64,
    nt: u64,
    next: u64,
}

impl<'a> Records<'a> {
    fn new(patch: &'a mut File, stats: &PatchStats) -> Result<Self> {
        patch.seek(SeekFrom::Start(ENV_SIZE as u64))?;
        Ok(Self {
            reader: BufReader::with_capacity(BUF_SIZE, patch),
            remaining: stats.patch_bytes - ENV_SIZE as u64,
            nb: stats.base_bytes,
            nt: stats.target_bytes,
            next: 0,
        })
    }

    fn header(&mut self) -> Result<Option<Record>> {
        if self.next == self.nt {
            if self.remaining != 0 || !self.reader.fill_buf()?.is_empty() {
                return Err(Format("trailing patch data"));
            }
            return Ok(None);
        }
        self.remaining = self
            .remaining
            .checked_sub(REC_SIZE as u64)
            .ok_or(Format("truncated record header"))?;
        let mut bytes = [0; REC_SIZE];
        self.reader.read_exact(&mut bytes)?;
        parse_record(&bytes, self.nb, self.nt, self.next, self.remaining).map(Some)
    }

    fn load(&mut self, job: &mut Job, r: Record) -> Result<()> {
        let payload = scratch(&mut job.patch_buf, r.plen as usize)?;
        self.reader.read_exact(payload)?;
        // parse_record checked both advances against their independent bounds.
        self.remaining -= u64::from(r.plen);
        self.next += u64::from(r.nout);
        job.record = r;
        Ok(())
    }
}

struct Sink<'a> {
    output: Option<BufWriter<&'a mut File>>,
    sha: Sha256,
    done: u64,
    total: u64,
    progress: Option<Progress>,
}

impl<'a> Sink<'a> {
    fn new(output: Option<&'a mut StagedFile>, total: u64, progress: Option<Progress>) -> Self {
        if let Some(report) = progress {
            report(0, total);
        }
        Self {
            output: output.map(|s| BufWriter::with_capacity(BUF_SIZE, s.file_mut())),
            sha: Sha256::new(),
            done: 0,
            total,
            progress,
        }
    }

    fn write(&mut self, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if data.len() as u64 > self.total - self.done {
            return Err(Format("output exceeds declared target length"));
        }
        self.sha.update(data);
        if let Some(w) = &mut self.output {
            w.write_all(data)?;
        }
        self.done += data.len() as u64;
        if let Some(report) = self.progress {
            report(self.done, self.total);
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Digest> {
        if self.done != self.total {
            return Err(Integrity("incomplete target"));
        }
        if let Some(w) = &mut self.output {
            w.flush()?;
            if w.get_ref().metadata()?.len() != self.total {
                return Err(Integrity("wrong staging file length"));
            }
        }
        Ok(self.sha.finalize())
    }
}

struct Remote {
    submit: SyncSender<Job>,
    completed: Receiver<Result<Job>>,
}

fn worker(
    path: &Path,
    base: &File,
    inbox: Receiver<Job>,
    reply: &SyncSender<Result<Job>>,
) -> Result<()> {
    let handle = reopen(path, base)?;
    let mut arena = WorkerArena::new()?;
    // The initial free job is also a startup handshake. No payload reads
    // happen until every worker has acquired its handle and arena.
    if reply.send(Ok(Job::new()?)).is_err() {
        return Ok(());
    }
    while let Ok(mut job) = inbox.recv() {
        arena.decode(&handle, &mut job)?;
        if reply.send(Ok(job)).is_err() {
            break;
        }
    }
    Ok(())
}

impl Remote {
    fn start<'scope, 'env: 'scope>(
        scope: &'scope thread::Scope<'scope, 'env>,
        path: &'scope Path,
        base: &'scope File,
        failed: &'scope AtomicBool,
    ) -> Result<Self> {
        let (submit, inbox) = sync_channel(1);
        let (reply, completed) = sync_channel(1);
        thread::Builder::new()
            .stack_size(2 << 20)
            .spawn_scoped(scope, move || {
                if let Err(e) = worker(path, base, inbox, &reply) {
                    failed.store(true, Ordering::Release);
                    let _ = reply.send(Err(e));
                }
            })?;
        Ok(Self { submit, completed })
    }

    fn receive(&self) -> Result<Job> {
        self.completed
            .recv()
            .map_err(|_| Format("worker disconnected"))?
    }
}

struct Slot {
    remote: Option<Remote>,
    job: Option<Job>,
}

impl Slot {
    fn submit(
        &mut self,
        records: &mut Records<'_>,
        r: Record,
        local: &mut WorkerArena,
        base: &File,
    ) -> Result<()> {
        let mut job = self.job.take().ok_or(Format("decoder slot busy"))?;
        records.load(&mut job, r)?;
        if let Some(worker) = &self.remote {
            worker
                .submit
                .send(job)
                .map_err(|_| Format("worker disconnected"))?;
        } else {
            local.decode(base, &mut job)?;
            self.job = Some(job);
        }
        Ok(())
    }

    fn drain(
        &mut self,
        ledger: &mut Ledger,
        stats: &mut PatchStats,
        sink: &mut Sink<'_>,
    ) -> Result<()> {
        if let Some(remote) = &self.remote {
            self.job = Some(remote.receive()?);
        }
        let job = self
            .job
            .as_ref()
            .ok_or(Format("missing completed record"))?;
        ledger.add(stats, &job.record, job.payload(), job.output())?;
        sink.write(job.output())
    }
}

fn decode_delta(
    path: &Path,
    base: &File,
    patch: &mut File,
    stats: &mut PatchStats,
    sink: &mut Sink<'_>,
) -> Result<()> {
    let mut records = Records::new(patch, stats)?;
    let mut ledger = Ledger::new(stats, None)?;
    let slots = stats.threads;
    let failed = AtomicBool::new(false);
    thread::scope(|scope| {
        let mut ring = reserve(slots)?;
        // Last slot runs on the dispatcher, including the single-thread case.
        let mut local = WorkerArena::new()?;
        let handle = reopen(path, base)?;
        for _ in 1..slots {
            let remote = Remote::start(scope, path, base, &failed)?;
            let job = remote.receive()?;
            ring.push(Slot {
                remote: Some(remote),
                job: Some(job),
            });
        }
        ring.push(Slot {
            remote: None,
            job: Some(Job::new()?),
        });

        // Every in-flight worker has its own single-item completion channel.
        // The oldest writer never waits for an unrelated worker to make room.
        // On early return all senders/receivers drop before scope auto-joins.
        let mut oldest = 0;
        let mut queued = 0;
        while !failed.load(Ordering::Acquire) {
            let Some(record) = records.header()? else {
                break;
            };
            if queued == slots {
                ring[oldest].drain(&mut ledger, stats, sink)?;
                oldest = (oldest + 1) % slots;
                queued -= 1;
            }
            let index = (oldest + queued) % slots;
            ring[index].submit(&mut records, record, &mut local, &handle)?;
            queued += 1;
        }
        while queued != 0 {
            ring[oldest].drain(&mut ledger, stats, sink)?;
            oldest = (oldest + 1) % slots;
            queued -= 1;
        }
        Ok(())
    })
}

fn inspect_delta(patch: &mut File, stats: &mut PatchStats, hint: Option<u64>) -> Result<()> {
    let mut ledger = Ledger::new(stats, hint)?;
    let mut arena = WorkerArena::new()?;
    let mut records = Records::new(patch, stats)?;
    let mut job = Job::new()?;
    while let Some(r) = records.header()? {
        records.load(&mut job, r)?;
        let payload = &job.patch_buf[..r.plen as usize];
        let prefix = arena.inspect(&r, payload, &mut job.out_buf, ledger.need_prefix())?;
        ledger.add(stats, &r, payload, prefix)?;
    }
    Ok(())
}

fn open_input(path: &Path) -> Result<(File, u64)> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(InvalidArg("input must be a regular file"));
    }
    Ok((file, meta.len()))
}

fn frame_reader(patch: &File, offset: u64) -> impl FnMut(u64, &mut [u8]) -> Result<()> + '_ {
    move |pos, bytes| {
        let start = offset
            .checked_add(pos)
            .ok_or(Format("frame offset overflow"))?;
        read_at(patch, start, bytes)
    }
}

fn open_patch(path: &Path) -> Result<(File, PatchStats)> {
    let (patch, size) = open_input(path)?;
    let mut header = [0; ENV_SIZE];
    let n = size.min(ENV_SIZE as u64) as usize;
    read_at(&patch, 0, &mut header[..n])?;
    let mut stats = PatchStats {
        patch_bytes: size,
        threads: 1,
        ..PatchStats::default()
    };
    let kind = if is_zstd(&header[..n]) {
        if size >= BARE_LIMIT {
            return Err(Format("oversized bare Zstd frame"));
        }
        stats.target_bytes = zstd_preflight_at(frame_reader(&patch, 0), size, true)?;
        BARE
    } else {
        let env = parse_envelope(&header[..n])?;
        stats.base_bytes = env.nb;
        stats.target_bytes = env.nt;
        stats.base_sha256 = env.base_sha;
        stats.target_sha256 = env.target_sha;
        env.kind
    };
    stats.kind = kind;
    stats.metadata_known = kind != DELTA;
    let frame_bytes = match kind {
        BARE => size,
        DELTA => 0,
        _ => size - ENV_SIZE as u64,
    };
    account_envelope(&mut stats, kind, frame_bytes)?;
    Ok((patch, stats))
}

pub(crate) fn inspect(path: &Path, metadata_bytes: Option<u64>) -> Result<PatchStats> {
    let (mut patch, mut stats) = open_patch(path)?;
    if metadata_bytes.is_some_and(|n| n > stats.target_bytes) {
        return Err(InvalidArg("metadata exceeds target size"));
    }
    if stats.kind == DELTA {
        inspect_delta(&mut patch, &mut stats, metadata_bytes)?;
    } else if stats.kind != BARE {
        let start = ENV_SIZE as u64;
        if zstd_preflight_at(frame_reader(&patch, start), stats.patch_bytes - start, true)?
            != stats.target_bytes
        {
            return Err(Format("whole frame size differs from envelope"));
        }
    }
    Ok(stats)
}

fn process(
    base_path: &Path,
    patch_path: &Path,
    target: Option<&Path>,
    opt: &ApplyOptions,
) -> Result<PatchStats> {
    let (base, base_size) = open_input(base_path)?;
    let (mut patch, mut stats) = open_patch(patch_path)?;
    if let Some(dest) = target {
        reject_alias(dest, base_path)?;
        reject_alias(dest, patch_path)?;
    }
    stats.threads = admission(opt, stats.kind == DELTA)?;
    if stats.target_bytes > i64::MAX as u64
        || (opt.max_output_bytes != 0 && stats.target_bytes > opt.max_output_bytes)
    {
        return Err(Limit("target exceeds output quota"));
    }
    let bare = stats.kind == BARE;
    if bare {
        stats.base_bytes = base_size;
    } else {
        if base_size != stats.base_bytes || file_sha256(&base, base_size)? != stats.base_sha256 {
            return Err(Integrity("base length or SHA-256 mismatch"));
        }
        stats.base_verified = true;
    }

    let mut stage = target.map(StagedFile::new).transpose()?;
    let mut sink = Sink::new(stage.as_mut(), stats.target_bytes, opt.progress);
    if stats.kind == DELTA {
        decode_delta(base_path, &base, &mut patch, &mut stats, &mut sink)?;
    } else {
        let start = if bare { 0 } else { ENV_SIZE as u64 };
        zstd_decode_whole(
            frame_reader(&patch, start),
            stats.patch_bytes - start,
            stats.target_bytes,
            |bytes| sink.write(bytes),
        )?;
    }
    let digest = sink.finish()?;
    if (!bare && digest != stats.target_sha256)
        || opt.expected_target_sha256.is_some_and(|d| d != digest)
    {
        return Err(Integrity("target SHA-256 mismatch"));
    }
    stats.target_sha256 = digest;
    stats.target_verified = !bare || opt.expected_target_sha256.is_some();

    if patch.metadata()?.len() != stats.patch_bytes || base.metadata()?.len() != base_size {
        return Err(Integrity("input length changed during reconstruction"));
    }
    drop(base);
    drop(patch);
    if let Some(file) = stage {
        file.commit()?;
    }
    Ok(stats)
}

pub(crate) fn apply(
    base: &Path,
    patch: &Path,
    target: &Path,
    options: &ApplyOptions,
) -> Result<PatchStats> {
    process(base, patch, Some(target), options)
}

pub(crate) fn verify(base: &Path, patch: &Path, options: &ApplyOptions) -> Result<PatchStats> {
    process(base, patch, None, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_boundaries() {
        let mut opt = ApplyOptions {
            threads: usize::MAX,
            ..ApplyOptions::default()
        };
        for m in [1, 512, 513, 544] {
            opt.max_mem_mib = m;
            assert!(matches!(admission(&opt, true), Err(Limit(_))));
        }
        for m in [545, 576] {
            opt.max_mem_mib = m;
            assert_eq!(admission(&opt, true).unwrap(), 1);
        }
        opt.max_mem_mib = 704;
        assert!(matches!(admission(&opt, false), Err(Limit(_))));
        opt.max_mem_mib = 705;
        assert_eq!(admission(&opt, false).unwrap(), 1);
        opt.max_mem_mib = usize::MAX;
        assert!((1..=20).contains(&admission(&opt, true).unwrap()));
    }

    #[test]
    fn fitting_q6_streams_match_generic_and_check_subscale_termination() {
        use crate::numeric::{encode_zigmod, key, word};
        use crate::quant::{pack_block, store_sub, Fit};
        use crate::sha256::sha256;
        use crate::tile_kernel::{predict, prepare_ranks};
        use crate::wire::{pack_envelope, pack_quant, pack_record, Envelope, Quant};
        use std::fs;

        // 514 Q6_K blocks: 8224 subscales crossing the 8192-symbol
        // boundary, and a separate set of rank stripes with a short tail.
        const WIDTH: usize = 512;
        const WEIGHTS: usize = (1 << 17) + WIDTH;
        const BT: u8 = 12;
        const T: u8 = 14;
        const WM: u8 = 1;
        const RM: u8 = 15;
        let blocks = WEIGHTS / 256;
        let (b, z) = (type_info(BT).unwrap(), type_info(T).unwrap());
        let side = 0x3a00_u16.to_le_bytes();
        let mut base = vec![0; blocks * b.stride];
        let mut base_head = [0; 16];
        base_head[..4].copy_from_slice(&[0, 0x38, 0, 0x34]);
        store_sub(BT, &[2; 16], &mut base_head);
        for (i, dst) in base.chunks_exact_mut(b.stride).enumerate() {
            let codes = std::array::from_fn::<_, 256, _>(|j| ((i + 3 * j) % 16) as u8);
            pack_block(BT, &base_head, &codes, dst);
        }
        let mut x = vec![0.0; WEIGHTS];
        predict(BT, WM, WEIGHTS, WIDTH, &base, &side, &mut x).unwrap();
        let mut half_bytes = vec![0; 2 * blocks];
        let mut target = vec![0; blocks * z.stride];
        for (i, (x, dst)) in x
            .as_chunks::<256>()
            .0
            .iter()
            .zip(target.chunks_exact_mut(z.stride))
            .enumerate()
        {
            let fit = Fit::new(T, x);
            // Include raw nonfinites, signed zero and subnormals.
            let halves = [0x3400, 0x7e55, 0x8000, 0x0001, 0x3c00, 0xfc00];
            let truth: u16 = halves[i % halves.len()];
            let diff = encode_zigmod(key(truth), key(word(&fit.h[16..])), u16::MAX);
            let [lo, hi] = diff.to_le_bytes();
            half_bytes[i] = lo;
            half_bytes[i + blocks] = hi;
            let mut head = [0; 18];
            head[16..].copy_from_slice(&truth.to_le_bytes());
            let subscales = std::array::from_fn::<_, 16, _>(|j| 1 + (j % 3) as u8);
            store_sub(T, &subscales, &mut head);
            let codes = std::array::from_fn::<_, 256, _>(|j| 32 + u8::from(j % 29 == 0));
            pack_block(T, &head, &codes, dst);
        }

        let mut headers = vec![0; blocks * z.hs];
        let mut predicted = vec![0; blocks * 16];
        let mut contexts = vec![0; blocks * 16];
        head_predict(
            BT,
            T,
            WM,
            WEIGHTS,
            WIDTH,
            &base,
            &side,
            Q6_FITTING_HEADER_MODE,
            &half_bytes,
            &mut headers,
            &mut predicted,
            &mut contexts,
        )
        .unwrap();
        let delta: Vec<_> = predicted
            .iter()
            .enumerate()
            .map(|(j, &p)| encode_zigmod(1 + (j % 16 % 3) as u16, u16::from(p), 255) as u8)
            .collect();
        let mut h1 = Vec::new();
        let planes: Vec<_> = (0..2 * blocks).map(|j| (j / blocks) as u8).collect();
        rans::encode(&half_bytes, &planes, 256, 2, 1 << 13, &mut h1).unwrap();
        let mut h2 = Vec::new();
        rans::encode(&delta, &contexts, 256, 4, 1 << 13, &mut h2).unwrap();

        let mut symbols = vec![0; WEIGHTS];
        let mut rank_ctx = vec![0; WEIGHTS];
        prepare_ranks(
            BT,
            T,
            WM,
            RM,
            WEIGHTS,
            WIDTH,
            &base,
            &side,
            &target,
            &mut symbols,
            &mut rank_ctx,
            None,
            None,
            None,
        )
        .unwrap();
        let mut body = Vec::new();
        rans::encode(&symbols, &rank_ctx, z.k, rank_rows(RM), 1 << 13, &mut body).unwrap();

        head_restore(
            T,
            WEIGHTS,
            Q6_FITTING_HEADER_MODE,
            &mut headers,
            &predicted,
            &delta,
        )
        .unwrap();
        let mut generic = vec![0; target.len()];
        let mut lut = vec![0; rank_rows(RM) * 4096];
        decode_tile(
            BT,
            T,
            WM,
            RM,
            WEIGHTS,
            WIDTH,
            &base,
            &side,
            &headers,
            &body,
            &mut lut,
            &mut generic,
        )
        .unwrap();
        assert_eq!(generic, target);

        let make_patch = |h2: &[u8]| {
            let mut payload = pack_quant(&Quant {
                bt: BT,
                t: T,
                mode: WM,
                hm: Q6_FITTING_HEADER_MODE,
                rm: RM,
                width: WIDTH as u32,
                ns: side.len() as u32,
                nh: (4 + h1.len() + h2.len()) as u32,
            })
            .to_vec();
            payload.extend_from_slice(&side);
            payload.extend_from_slice(&(h1.len() as u32).to_le_bytes());
            payload.extend_from_slice(&h1);
            payload.extend_from_slice(h2);
            payload.extend_from_slice(&body);
            assert!(payload.len() <= target.len());
            let full_target = target.repeat(3);
            let mut patch = pack_envelope(&Envelope {
                kind: DELTA,
                nb: base.len() as u64,
                nt: full_target.len() as u64,
                base_sha: sha256(&base),
                target_sha: sha256(&full_target),
            })
            .to_vec();
            for i in 0..3 {
                patch.extend(pack_record(&Record {
                    kind: QUANT,
                    pos: (i * target.len()) as u64,
                    nout: target.len() as u32,
                    off: 0,
                    bn: base.len() as u32,
                    plen: payload.len() as u32,
                }));
                patch.extend_from_slice(&payload);
            }
            (patch, full_target)
        };

        let dir = std::env::temp_dir().join(format!("gdelta-fitting-q6-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let (bp, pp, tp) = (dir.join("base"), dir.join("patch"), dir.join("target"));
        let (patch, full_target) = make_patch(&h2);
        fs::write(&bp, &base).unwrap();
        fs::write(&pp, patch).unwrap();
        for threads in [1, 4] {
            let opt = ApplyOptions {
                threads,
                ..ApplyOptions::default()
            };
            let got = apply(&bp, &pp, &tp, &opt).unwrap();
            assert_eq!(got.hm[usize::from(Q6_FITTING_HEADER_MODE)], 3);
            assert!(got.target_verified && verify(&bp, &pp, &opt).unwrap().target_verified);
            assert_eq!(fs::read(&tp).unwrap(), full_target);
        }

        // A structurally legal extra refill byte in the final subscale
        // stripe must be rejected at decode, not hidden by interleaving.
        let end = usize::from(u16::from_le_bytes([h2[0], h2[1]]));
        let len = u32::from_le_bytes(h2[end - 4..end].try_into().unwrap());
        h2[end - 4..end].copy_from_slice(&(len + 1).to_le_bytes());
        h2.push(0);
        assert!(rans::parse(&h2, blocks * 16, 256, 4).is_ok());
        fs::write(&pp, make_patch(&h2).0).unwrap();
        let opt = ApplyOptions {
            threads: 4,
            ..ApplyOptions::default()
        };
        assert!(matches!(
            apply(&bp, &pp, &tp, &opt),
            Err(Format("incomplete rANS stripe"))
        ));
        assert_eq!(fs::read(&tp).unwrap(), full_target);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 3);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ordered_progress_and_worker_failure_cleanup() {
        use crate::sha256::sha256;
        use crate::wire::{pack_envelope, pack_record, Envelope};
        use std::fs;
        use std::sync::atomic::AtomicU64;

        const COUNT: u64 = 513;
        const WIDTH: u64 = 16;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        fn report(done: u64, total: u64) {
            assert_eq!(total, COUNT * WIDTH);
            assert_eq!(NEXT.fetch_add(WIDTH, Ordering::Relaxed), done);
        }

        let dir = std::env::temp_dir().join(format!("gdelta-ring-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let base = dir.join("base");
        let patch = dir.join("patch");
        let out = dir.join("target");
        let source = [0x51; WIDTH as usize];
        fs::write(&base, source).unwrap();
        let mut records = Vec::new();
        let mut target = Vec::new();
        let mut corrupt_at = 0;
        for i in 0..COUNT {
            let kind = [ZERO, RAW, COPY][(i % 3) as usize];
            let raw = kind == RAW;
            let r = Record {
                kind,
                pos: i * WIDTH,
                nout: WIDTH as u32,
                off: 0,
                bn: if kind == COPY { WIDTH as u32 } else { 0 },
                plen: if raw { WIDTH as u32 } else { 0 },
            };
            if i == 16 {
                assert!(raw);
                corrupt_at = ENV_SIZE + records.len();
            }
            records.extend(pack_record(&r));
            if raw {
                records.extend([i as u8; WIDTH as usize]);
            }
            target.extend(match kind {
                COPY => source,
                RAW => [i as u8; WIDTH as usize],
                _ => [0; WIDTH as usize],
            });
        }
        let mut data = pack_envelope(&Envelope {
            kind: DELTA,
            nb: WIDTH,
            nt: COUNT * WIDTH,
            base_sha: sha256(&source),
            target_sha: sha256(&target),
        })
        .to_vec();
        data.extend(records);
        fs::write(&patch, &data).unwrap();
        let mut opt = ApplyOptions {
            threads: 4,
            progress: Some(report),
            ..ApplyOptions::default()
        };
        let stats = apply(&base, &patch, &out, &opt).unwrap();
        assert_eq!(stats.ledger.total(), stats.patch_bytes);
        assert_eq!(NEXT.load(Ordering::Relaxed), (COUNT + 1) * WIDTH);
        assert_eq!(fs::read(&out).unwrap(), target);

        // A read at 4 GiB in this tiny file must not truncate to offset 0.
        let source_file = File::open(&base).unwrap();
        assert!(read_at(&source_file, 1_u64 << 32, &mut [0]).is_err());
        drop(source_file);

        // A worker now encounters a bad Zstd frame, with other jobs queued.
        // The old destination must survive and no staging name may remain.
        opt.progress = None;
        data[corrupt_at] = ZSTD;
        fs::write(&patch, data).unwrap();
        fs::write(&out, b"preserve").unwrap();
        assert!(matches!(apply(&base, &patch, &out, &opt), Err(Format(_))));
        assert_eq!(fs::read(&out).unwrap(), b"preserve");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 3);
        fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
#[path = "decoder/symmetric_real_gate.rs"]
mod symmetric_real_gate;
