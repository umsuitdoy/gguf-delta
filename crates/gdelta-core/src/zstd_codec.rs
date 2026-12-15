//! Stable libzstd ABI only. System and bundled builds share the same profile,
//! parser and calls. Incoming frames are structurally checked **before** any
//! decompression. Contexts are worker-local and reused for internal records.
use crate::{
    wire::MAXB,
    GdeltaError::{Format, Limit, Zstd},
    Result,
};
use std::ffi::{c_int, c_uint, c_void};
use std::ptr::NonNull;

// Pull in the vendored native archive. With system-zstd only, build.rs instead
// links libzstd, without requiring headers, a C compiler, or generated bindings.
#[cfg(feature = "bundled-zstd")]
use zstd_sys as _;

const MIB: usize = 1 << 20;
const BLOCK_MAX: u64 = 131_072;
const SIZE_ERROR: u64 = u64::MAX - 1; // Also excludes CONTENTSIZE_UNKNOWN.

/// Return the declared length of one structurally valid frame. Entropy and
/// sequence validity still require an actual bounded decode.
pub fn zstd_preflight(frame: &[u8], whole: bool) -> Result<u64> {
    preflight(frame.len() as u64, whole, |pos, n| {
        // pos..pos+n was checked against this slice's length before this call.
        let start = usize::try_from(pos).map_err(|_| Format("Zstd offset"))?;
        Ok(little(&frame[start..start + n]))
    })
}

fn little(src: &[u8]) -> u64 {
    let mut b = [0; 8];
    b[..src.len()].copy_from_slice(src);
    u64::from_le_bytes(b)
}

/// Positioned reads are relative to the first byte of the frame and must
/// fill their entire output slice. Cache adjacent headers for tiny/RLE blocks.
pub fn zstd_preflight_at(
    mut read_at: impl FnMut(u64, &mut [u8]) -> Result<()>,
    encoded_bytes: u64,
    whole: bool,
) -> Result<u64> {
    let mut cache = [0; 8192];
    let (mut start, mut end) = (0, 0);
    preflight(encoded_bytes, whole, |pos, n| {
        if pos + n as u64 > end {
            let len = (encoded_bytes - pos).min(cache.len() as u64) as usize;
            read_at(pos, &mut cache[..len])?;
            start = pos;
            end = pos + len as u64;
        }
        let i = (pos - start) as usize; // monotonically increasing; <= 8192
        Ok(little(&cache[i..i + n]))
    })
}

fn preflight(
    length: u64,
    whole: bool,
    mut read: impl FnMut(u64, usize) -> Result<u64>,
) -> Result<u64> {
    let mut pos = 0;
    let mut take = |pos: &mut u64, n: usize| -> Result<u64> {
        if n as u64 > length - *pos {
            return Err(Format("truncated Zstd header"));
        }
        let x = read(*pos, n)?;
        *pos += n as u64;
        Ok(x)
    };
    if take(&mut pos, 4)? != 0xfd2fb528 {
        return Err(Format("Zstd magic"));
    }
    let d = take(&mut pos, 1)?;
    if d & 31 != 0 {
        return Err(Format("Zstd checksum, dictionary ID or reserved flag"));
    }
    let single = d & 32 != 0;
    if !single && take(&mut pos, 1)? > if whole { 136 } else { 96 } {
        return Err(Format("Zstd window descriptor"));
    }
    let width = match d >> 6 {
        0 if !single => return Err(Format("unknown Zstd content size")),
        x => 1_usize << x,
    };
    let size = take(&mut pos, width)? + if width == 2 { 256 } else { 0 };
    if size >= SIZE_ERROR
        || (!whole && size > MAXB as u64)
        || (whole && single && size > (128 * MIB) as u64)
    {
        return Err(Format("Zstd content size"));
    }
    let (mut lower, mut upper) = (0_u64, 0_u64);
    loop {
        let h = take(&mut pos, 3)?;
        let kind = (h >> 1) & 3;
        let count = h >> 3;
        if kind == 3 || count > BLOCK_MAX {
            return Err(Format("Zstd block header"));
        }
        if kind != 2 {
            lower = lower.checked_add(count).ok_or(Format("Zstd lower bound"))?;
        }
        upper = upper
            .checked_add(if kind == 2 { BLOCK_MAX } else { count })
            .ok_or(Format("Zstd upper bound"))?;
        let stored = if kind == 1 { 1 } else { count };
        if stored > length - pos {
            return Err(Format("truncated Zstd block"));
        }
        pos += stored;
        if h & 1 != 0 {
            break;
        }
    }
    if pos != length || !(lower..=upper).contains(&size) {
        return Err(Format("inconsistent size or trailing Zstd data"));
    }
    Ok(size)
}

// Stable numeric enum values and layout from zstd.h (>= 1.4).
const C_LEVEL: c_int = 100;
const C_CONTENT_SIZE: c_int = 200;
const C_CHECKSUM: c_int = 201;
const D_WINDOW_LOG_MAX: c_int = 100;
const E_CONTINUE: c_int = 0;
const E_END: c_int = 2;

#[repr(C)]
struct InBuffer {
    src: *const c_void,
    size: usize,
    pos: usize,
}
#[repr(C)]
struct OutBuffer {
    dst: *mut c_void,
    size: usize,
    pos: usize,
}

unsafe extern "C" {
    fn ZSTD_isError(code: usize) -> c_uint;
    fn ZSTD_createDCtx() -> *mut c_void;
    fn ZSTD_freeDCtx(ctx: *mut c_void) -> usize;
    fn ZSTD_sizeof_DCtx(ctx: *const c_void) -> usize;
    fn ZSTD_DCtx_setParameter(ctx: *mut c_void, param: c_int, value: c_int) -> usize;
    fn ZSTD_decompressDCtx(
        ctx: *mut c_void,
        dst: *mut c_void,
        cap: usize,
        src: *const c_void,
        len: usize,
    ) -> usize;
    fn ZSTD_decompressStream(ctx: *mut c_void, out: *mut OutBuffer, input: *mut InBuffer) -> usize;
    fn ZSTD_createCCtx() -> *mut c_void;
    fn ZSTD_freeCCtx(ctx: *mut c_void) -> usize;
    fn ZSTD_CCtx_setParameter(ctx: *mut c_void, param: c_int, value: c_int) -> usize;
    fn ZSTD_CCtx_setPledgedSrcSize(ctx: *mut c_void, size: u64) -> usize;
    fn ZSTD_compressBound(len: usize) -> usize;
    fn ZSTD_compressCCtx(
        ctx: *mut c_void,
        dst: *mut c_void,
        cap: usize,
        src: *const c_void,
        len: usize,
        level: c_int,
    ) -> usize;
    fn ZSTD_CStreamOutSize() -> usize;
    fn ZSTD_compressStream2(
        ctx: *mut c_void,
        out: *mut OutBuffer,
        input: *mut InBuffer,
        end: c_int,
    ) -> usize;
}

fn checked(code: usize, what: &'static str) -> Result<usize> {
    // SAFETY: ZSTD_isError accepts any size_t.
    if unsafe { ZSTD_isError(code) } != 0 {
        return Err(Zstd(what));
    }
    Ok(code)
}

/// An exclusive context. Single-pass decompression uses caller-provided
/// output as history; no streaming history window is allocated per record.
pub struct ZstdDecoderCtx(NonNull<c_void>);

impl Drop for ZstdDecoderCtx {
    fn drop(&mut self) {
        // SAFETY: each successful create is owned by one non-Clone wrapper.
        unsafe {
            ZSTD_freeDCtx(self.0.as_ptr());
        }
    }
}

impl ZstdDecoderCtx {
    pub fn new() -> Result<Self> {
        Self::create(false)
    }

    fn create(whole: bool) -> Result<Self> {
        // SAFETY: takes no arguments. Wrap immediately so errors free it.
        let ptr = unsafe { ZSTD_createDCtx() };
        let ctx = Self(NonNull::new(ptr).ok_or(Limit("Zstd decoder allocation"))?);
        // SAFETY: the context is live, unique, and not yet in a session.
        checked(
            unsafe { ZSTD_DCtx_setParameter(ptr, D_WINDOW_LOG_MAX, if whole { 27 } else { 22 }) },
            "decoder window limit",
        )?;
        ctx.check_workspace(whole)?;
        Ok(ctx)
    }

    fn check_workspace(&self, whole: bool) -> Result<()> {
        // SAFETY: immutable size query on our live decoder.
        let bytes = unsafe { ZSTD_sizeof_DCtx(self.0.as_ptr()) };
        if bytes > if whole { 188 * MIB } else { 8 * MIB } {
            return Err(Limit("Zstd decoder workspace"));
        }
        Ok(())
    }

    pub fn decompress(&mut self, frame: &[u8], out: &mut [u8]) -> Result<()> {
        if zstd_preflight(frame, false)? != out.len() as u64 {
            return Err(Format("internal Zstd decoded length"));
        }
        // SAFETY: distinct input and output slices of exactly the supplied
        // lengths; the one-shot API does not retain either buffer.
        let n = checked(
            unsafe {
                ZSTD_decompressDCtx(
                    self.0.as_ptr(),
                    out.as_mut_ptr().cast(),
                    out.len(),
                    frame.as_ptr().cast(),
                    frame.len(),
                )
            },
            "internal decompression",
        )?;
        if n != out.len() {
            return Err(Format("short Zstd decode"));
        }
        self.check_workspace(false)
    }
}

/// Decode exactly one whole-target frame. Output exceeding the agreed
/// quota is rejected before those bytes can reach the emission callback.
pub fn zstd_decode_whole(
    mut read_at: impl FnMut(u64, &mut [u8]) -> Result<()>,
    encoded_bytes: u64,
    expected: u64,
    mut emit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    if zstd_preflight_at(&mut read_at, encoded_bytes, true)? != expected {
        return Err(Format("whole-target Zstd decoded length"));
    }
    let ctx = ZstdDecoderCtx::create(true)?;
    let (mut src, mut dst) = (vec![0_u8; MIB], vec![0_u8; MIB]);
    let (mut pos, mut written) = (0, 0);
    let (mut cursor, mut buffered) = (0, 0);
    loop {
        if cursor == buffered && pos < encoded_bytes {
            buffered = (encoded_bytes - pos).min(MIB as u64) as usize;
            read_at(pos, &mut src[..buffered])?;
            pos += buffered as u64;
            cursor = 0;
        }
        let mut input = InBuffer {
            src: src.as_ptr().cast(),
            size: buffered,
            pos: cursor,
        };
        // One byte of scratch at quota allows a final empty block to drain.
        let cap = (expected - written).clamp(1, MIB as u64) as usize;
        let mut out = OutBuffer {
            dst: dst.as_mut_ptr().cast(),
            size: cap,
            pos: 0,
        };
        // SAFETY: both buffers remain allocated, disjoint, and valid for
        // the duration of this synchronous call. Their cursors are in bounds.
        let left = checked(
            unsafe { ZSTD_decompressStream(ctx.0.as_ptr(), &mut out, &mut input) },
            "whole-target decompression",
        )?;
        ctx.check_workspace(true)?;
        if input.pos > buffered || out.pos > cap || out.pos as u64 > expected - written {
            return Err(Format("Zstd output quota"));
        }
        if out.pos != 0 {
            emit(&dst[..out.pos])?;
            written += out.pos as u64;
        }
        if left == 0 {
            if input.pos != buffered || pos != encoded_bytes || written != expected {
                return Err(Format("Zstd stream length"));
            }
            return Ok(());
        }
        if input.pos == cursor && out.pos == 0 {
            return Err(Format("stalled Zstd stream"));
        }
        cursor = input.pos;
    }
}

/// Reusable, synchronous level-5 internal / level-9 reference encoder.
pub struct ZstdEncoderCtx(NonNull<c_void>);

impl Drop for ZstdEncoderCtx {
    fn drop(&mut self) {
        // SAFETY: unique CCtx from ZSTD_createCCtx, freed exactly once.
        unsafe {
            ZSTD_freeCCtx(self.0.as_ptr());
        }
    }
}

impl ZstdEncoderCtx {
    pub fn new() -> Result<Self> {
        // SAFETY: no arguments. Drop owns the non-null result.
        let ptr = unsafe { ZSTD_createCCtx() };
        Ok(Self(
            NonNull::new(ptr).ok_or(Limit("Zstd encoder allocation"))?,
        ))
    }

    /// Replace output, retaining its allocation across calls. The largest
    /// allowed one-shot input is the reference's 8 MiB comparison cutoff.
    pub fn compress(&mut self, input: &[u8], output: &mut Vec<u8>, level: i32) -> Result<()> {
        if input.len() > 8 * MIB {
            return Err(Limit("one-shot input size"));
        }
        // SAFETY: pure bound calculation for a bounded size.
        let cap = checked(
            unsafe { ZSTD_compressBound(input.len()) },
            "compressed size bound",
        )?;
        output.clear();
        output
            .try_reserve_exact(cap)
            .map_err(|_| Limit("compressed output"))?;
        // SAFETY: the reserved output allocation has at least cap writable
        // bytes. The read-only input cannot alias it. Zstd initializes
        // exactly the returned prefix on success; no bytes are exposed on error.
        let n = checked(
            unsafe {
                ZSTD_compressCCtx(
                    self.0.as_ptr(),
                    output.as_mut_ptr().cast(),
                    cap,
                    input.as_ptr().cast(),
                    input.len(),
                    level,
                )
            },
            "one-shot compression",
        )?;
        if n > cap {
            return Err(Zstd("compressed output exceeded bound"));
        }
        // SAFETY: n initialized bytes, n <= cap <= output.capacity().
        unsafe {
            output.set_len(n);
        }
        Ok(())
    }

    fn pledge(&mut self, size: u64) -> Result<()> {
        self.pledge_level(size, 9)
    }

    fn pledge_level(&mut self, size: u64, level: i32) -> Result<()> {
        if size >= SIZE_ERROR {
            return Err(Limit("Zstd pledged size"));
        }
        let ctx = self.0.as_ptr();
        // SAFETY: called before first input on a fresh exclusive CCtx.
        // Defaults: no dictionary, no worker threads, synchronous operation.
        unsafe {
            checked(ZSTD_CCtx_setParameter(ctx, C_LEVEL, level), "level")?;
            checked(
                ZSTD_CCtx_setParameter(ctx, C_CHECKSUM, 0),
                "disable checksum",
            )?;
            checked(
                ZSTD_CCtx_setParameter(ctx, C_CONTENT_SIZE, 1),
                "content size flag",
            )?;
            checked(ZSTD_CCtx_setPledgedSrcSize(ctx, size), "pledged size")?;
        }
        Ok(())
    }

    /// Return the exact Zstandard compressed byte count for arbitrarily large
    /// inputs (one-shot when <= 8 MiB, pledged streaming otherwise).
    pub fn compress_size(
        &mut self,
        input: &[u8],
        level: i32,
        scratch: &mut Vec<u8>,
    ) -> Result<u64> {
        if input.len() <= 8 * MIB {
            self.compress(input, scratch, level)?;
            return Ok(scratch.len() as u64);
        }
        let mut stream = Self::new()?;
        stream.pledge_level(input.len() as u64, level)?;
        // SAFETY: no arguments; supported library versions use ~128 KiB.
        let out_size = unsafe { ZSTD_CStreamOutSize() };
        if !(1..=MIB).contains(&out_size) {
            return Err(Limit("Zstd output chunk length"));
        }
        scratch.resize(out_size, 0);
        let mut total = 0u64;
        stream.feed(input, scratch, true, &mut |chunk| {
            total = total
                .checked_add(chunk.len() as u64)
                .ok_or(Limit("compressed output"))?;
            Ok(())
        })?;
        Ok(total)
    }

    fn feed(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        end: bool,
        emit: &mut impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let mut input = InBuffer {
            src: src.as_ptr().cast(),
            size: src.len(),
            pos: 0,
        };
        let action = if end { E_END } else { E_CONTINUE };
        loop {
            let before = input.pos;
            let mut out = OutBuffer {
                dst: dst.as_mut_ptr().cast(),
                size: dst.len(),
                pos: 0,
            };
            // SAFETY: slices remain live and disjoint. Zstd only buffers
            // private history; no stable-input/stable-output mode is enabled.
            let left = checked(
                unsafe { ZSTD_compressStream2(self.0.as_ptr(), &mut out, &mut input, action) },
                "stream compression",
            )?;
            if input.pos > src.len() || out.pos > dst.len() {
                return Err(Zstd("stream cursor out of bounds"));
            }
            if out.pos != 0 {
                emit(&dst[..out.pos])?;
            }
            if (end && left == 0) || (!end && input.pos == src.len()) {
                return Ok(());
            }
            if before == input.pos && out.pos == 0 {
                return Err(Zstd("stalled encoder"));
            }
        }
    }
}

/// Exact GDL2 reference: pledged 1 MiB feeds then a final frame flush.
/// For <= 8 MiB targets compare against a true one-shot frame, breaking
/// ties in favor of the pledged stream.
pub fn standalone_zstd9(
    mut read_at: impl FnMut(u64, &mut [u8]) -> Result<()>,
    size: u64,
    mut emit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<u64> {
    let mut encoder = ZstdEncoderCtx::new()?;
    encoder.pledge(size)?;
    let compare = size <= (8 * MIB) as u64;
    let mut src = vec![0; if compare { size as usize } else { MIB }];
    // SAFETY: no arguments; supported library versions use ~128 KiB.
    let out_size = unsafe { ZSTD_CStreamOutSize() };
    if !(1..=MIB).contains(&out_size) {
        return Err(Limit("Zstd output chunk length"));
    }
    let mut dst = vec![0; out_size];
    let mut stream = Vec::new();
    let mut produced = 0_u64;
    {
        let mut accept = |chunk: &[u8]| -> Result<()> {
            produced = produced
                .checked_add(chunk.len() as u64)
                .ok_or(Limit("reference length"))?;
            if compare {
                stream.extend_from_slice(chunk);
                Ok(())
            } else {
                emit(chunk)
            }
        };
        let mut pos = 0;
        while pos < size {
            let n = (size - pos).min(MIB as u64) as usize;
            let start = if compare { pos as usize } else { 0 };
            let part = &mut src[start..start + n];
            read_at(pos, part)?;
            encoder.feed(part, &mut dst, false, &mut accept)?;
            pos += n as u64;
        }
        encoder.feed(&[], &mut dst, true, &mut accept)?;
    }
    if compare {
        drop(encoder);
        let mut one = Vec::new();
        ZstdEncoderCtx::new()?.compress(&src, &mut one, 9)?;
        if one.len() < stream.len() {
            emit(&one)?;
            return Ok(one.len() as u64);
        }
        emit(&stream)?;
    }
    Ok(produced)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positioned_preflight_spans_cache_and_u32() {
        // 128 KiB of headers/RLE bytes describe 4 GiB + 1. Parse only:
        // neither preflight path allocates storage for the declared output.
        let size = (1_u64 << 32) + 1;
        let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0xc0, 96];
        frame.extend_from_slice(&size.to_le_bytes());
        for _ in 0..32768 {
            frame.extend_from_slice(&[2, 0, 16, b'a']); // nonfinal 131072-byte RLE
        }
        frame.extend_from_slice(&[11, 0, 0, b'b']); // final one-byte RLE
        assert_eq!(zstd_preflight(&frame, true).unwrap(), size);
        assert!(zstd_preflight(&frame, false).is_err());
        let mut reads = 0;
        let read = |offset: u64, dst: &mut [u8]| {
            reads += 1;
            let start = offset as usize;
            dst.copy_from_slice(&frame[start..start + dst.len()]);
            Ok(())
        };
        assert_eq!(
            zstd_preflight_at(read, frame.len() as u64, true).unwrap(),
            size
        );
        assert!(reads < 32);
        frame.pop();
        assert!(zstd_preflight(&frame, true).is_err());
    }

    #[test]
    fn pledged_feeds_and_callback_failures() {
        let size = 2 * MIB as u64 + 3;
        let mut reads = 0;
        let mut frame = Vec::new();
        let len = standalone_zstd9(
            |pos, dst| {
                assert_eq!(pos, reads * MIB as u64);
                assert_eq!(dst.len(), (size - pos).min(MIB as u64) as usize);
                reads += 1;
                dst.fill(b'a');
                Ok(())
            },
            size,
            |s| {
                frame.extend_from_slice(s);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(reads, 3);
        assert_eq!(len, frame.len() as u64);
        let read = |offset: u64, dst: &mut [u8]| {
            let start = offset as usize;
            dst.copy_from_slice(&frame[start..start + dst.len()]);
            Ok(())
        };
        let mut total = 0;
        zstd_decode_whole(read, len, size, |s| {
            assert!(s.iter().all(|&b| b == b'a'));
            total += s.len() as u64;
            Ok(())
        })
        .unwrap();
        assert_eq!(total, size);
        assert!(zstd_decode_whole(read, len, size - 1, |_| panic!("must not emit")).is_err());
        assert!(matches!(
            zstd_decode_whole(read, len, size, |_| Err(Limit("cancel"))),
            Err(Limit("cancel"))
        ));
        assert!(matches!(
            standalone_zstd9(|_, _| Err(Limit("cancel")), 1, |_| panic!("must not emit")),
            Err(Limit("cancel"))
        ));
    }
}
