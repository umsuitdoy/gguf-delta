//! Reproducible multithreaded Rust benchmark for BitX / ZipNN-delta XOR and
//! GGML block-plane XOR baselines, including Direction-2 entropy upgrades:
//! Zstd-3, Zstd-5, Zstd-19, per-byte-plane 32 KiB striped rANS (calling
//! `gdelta_core::rans::encode`), hybrid min(Zstd, rANS), and the zero-overhead
//! order-0 Shannon entropy floor per byte plane.
//!
//! Usage:
//!   cargo run --release --locked --example baseline_bench -- <base.gguf> <target.gguf> [OPTIONS]
//!
//! Options:
//!   --allow-alias    Allow cross-name exact byte-identical tensor copies
//!   --zstd19         Also evaluate Zstd-19 on the winning Zstd-5 layout per tensor
//!   --no-rans        Skip per-byte-plane rANS (faster when only Zstd/Shannon needed)
//!   -j, --threads N  Worker threads (default: available parallelism, capped at 16)
#![forbid(unsafe_code)]

use gdelta_core::{
    gguf::{gguf_index, Tensor},
    rans,
    sha256::{sha256, Digest},
    wire::type_info,
    zstd_codec::ZstdEncoderCtx,
};
use std::{
    collections::HashMap,
    env,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::Instant,
};

const STRIPE: usize = 32768;
const MAX_RANS_CHUNK: usize = 1 << 22;

#[derive(Clone, Copy)]
enum LayoutKind {
    Raw,
    Bg2,
    Bg4,
    Block(usize),
}

#[derive(Clone, Copy)]
struct Candidate {
    xor: bool,
    layout: LayoutKind,
}

#[derive(Default)]
struct TensorScore {
    exact: bool,
    same_len: bool,
    exact_bytes: u64,
    bitx_z3: u64,
    blk_z3: u64,
    bitx_z5: u64,
    blk_z5: u64,
    bitx_z19: u64,
    blk_z19: u64,
    blk_rans: u64,
    blk_shannon: u64,
    blk_min_z5_rans: u64,
    blk_min_z19_rans: u64,
}

fn read_span(file: &mut File, offset: u64, len: usize, dst: &mut Vec<u8>) -> std::io::Result<()> {
    dst.resize(len, 0);
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(dst)
}

fn transpose_stride(src: &[u8], stride: usize, dst: &mut Vec<u8>) {
    dst.clear();
    if stride <= 1 || src.len() < stride {
        dst.extend_from_slice(src);
        return;
    }
    let rows = src.len() / stride;
    let main = rows * stride;
    dst.resize(src.len(), 0);
    for r in 0..rows {
        let base = r * stride;
        for c in 0..stride {
            dst[c * rows + r] = src[base + c];
        }
    }
    dst[main..].copy_from_slice(&src[main..]);
}

fn apply_layout(src: &[u8], layout: LayoutKind, dst: &mut Vec<u8>) {
    match layout {
        LayoutKind::Raw => {
            dst.clear();
            dst.extend_from_slice(src);
        }
        LayoutKind::Bg2 => transpose_stride(src, 2, dst),
        LayoutKind::Bg4 => transpose_stride(src, 4, dst),
        LayoutKind::Block(s) => transpose_stride(src, s, dst),
    }
}

fn shannon_plane_bytes(src: &[u8], stride: usize) -> u64 {
    let n = src.len();
    let s = stride.max(1);
    let rows = n / s;
    let main = rows * s;
    let mut bits = 0.0f64;
    if rows > 0 {
        let inv = 1.0 / (rows as f64);
        for c in 0..s {
            let mut hist = [0u32; 256];
            let mut pos = c;
            for _ in 0..rows {
                hist[usize::from(src[pos])] += 1;
                pos += s;
            }
            for &cnt in &hist {
                if cnt > 0 {
                    let f = f64::from(cnt);
                    bits -= f * (f * inv).log2();
                }
            }
        }
    }
    let rem = n - main;
    if rem > 0 {
        let mut hist = [0u32; 256];
        for &b in &src[main..] {
            hist[usize::from(b)] += 1;
        }
        let inv = 1.0 / (rem as f64);
        for &cnt in &hist {
            if cnt > 0 {
                let f = f64::from(cnt);
                bits -= f * (f * inv).log2();
            }
        }
    }
    (bits / 8.0).ceil() as u64
}

fn rans_encode_chunked(data: &[u8], zeros: &mut Vec<u8>, out: &mut Vec<u8>) -> u64 {
    let mut total = 0u64;
    for chunk in data.chunks(MAX_RANS_CHUNK) {
        if zeros.len() < chunk.len() {
            zeros.resize(chunk.len(), 0);
        }
        out.clear();
        match rans::encode(chunk, &zeros[..chunk.len()], 256, 1, STRIPE, out) {
            Ok(()) => total += out.len() as u64,
            Err(_) => total += chunk.len() as u64,
        }
    }
    total
}

fn rans_per_plane_bytes(
    src: &[u8],
    stride: usize,
    plane: &mut Vec<u8>,
    zeros: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> u64 {
    let n = src.len();
    let s = stride.max(1);
    let rows = n / s;
    let main = rows * s;
    let mut total = 0u64;
    if rows > 0 {
        plane.resize(rows, 0);
        for c in 0..s {
            let mut pos = c;
            for dst in plane.iter_mut() {
                *dst = src[pos];
                pos += s;
            }
            total += rans_encode_chunked(plane, zeros, out);
        }
    }
    let rem = n - main;
    if rem > 0 {
        total += rans_encode_chunked(&src[main..], zeros, out);
    }
    total
}

fn header_patch_bytes(base_hdr: &[u8], target_hdr: &[u8], z: &mut ZstdEncoderCtx) -> u64 {
    let tmp = env::temp_dir().join(format!("gdelta_hdr_{}", std::process::id()));
    let bp = tmp.with_extension("base");
    let tp = tmp.with_extension("target");
    let op = tmp.with_extension("zst");
    let ok = fs::write(&bp, base_hdr).is_ok() && fs::write(&tp, target_hdr).is_ok();
    let mut ans = None;
    if ok {
        let mut wlog = 27u32;
        while (1usize << wlog) < base_hdr.len().max(1) && wlog < 30 {
            wlog += 1;
        }
        if let Ok(status) = Command::new("zstd")
            .arg("-9")
            .arg(format!("--long={wlog}"))
            .arg(format!("--patch-from={}", bp.display()))
            .arg("-q")
            .arg("-f")
            .arg(&tp)
            .arg("-o")
            .arg(&op)
            .status()
        {
            if status.success() {
                if let Ok(meta) = fs::metadata(&op) {
                    ans = Some(meta.len());
                }
            }
        }
    }
    let _ = fs::remove_file(&bp);
    let _ = fs::remove_file(&tp);
    let _ = fs::remove_file(&op);
    if let Some(n) = ans {
        return n;
    }
    let mut out = Vec::new();
    z.compress_size(target_hdr, 9, &mut out).unwrap()
}

#[derive(Clone, Copy)]
struct EvalCfg {
    run_z19: bool,
    run_rans: bool,
}

#[allow(clippy::too_many_arguments)]
fn eval_tensor(
    bf: &mut File,
    tf: &mut File,
    t: &Tensor,
    same_base: Option<&Tensor>,
    alias_candidates: Option<&[(Digest, usize)]>,
    base_tensors: &[Tensor],
    z: &mut ZstdEncoderCtx,
    cfg: EvalCfg,
) -> TensorScore {
    let EvalCfg { run_z19, run_rans } = cfg;
    let mut tbuf = Vec::new();
    read_span(tf, t.offset, t.bytes as usize, &mut tbuf).unwrap();

    let mut bbuf = Vec::new();
    let mut same_len = false;
    if let Some(b) = same_base {
        if b.bytes == t.bytes {
            same_len = true;
            read_span(bf, b.offset, b.bytes as usize, &mut bbuf).unwrap();
            if bbuf == tbuf {
                return TensorScore {
                    exact: true,
                    same_len: true,
                    exact_bytes: t.bytes,
                    ..Default::default()
                };
            }
        }
    }

    if let Some(cands) = alias_candidates {
        let th = sha256(&tbuf);
        let mut abuf = Vec::new();
        for &(bh, idx) in cands {
            if bh == th {
                let bt = &base_tensors[idx];
                read_span(bf, bt.offset, bt.bytes as usize, &mut abuf).unwrap();
                if abuf == tbuf {
                    return TensorScore {
                        exact: true,
                        same_len: true,
                        exact_bytes: t.bytes,
                        ..Default::default()
                    };
                }
            }
        }
    }

    let stride = type_info(t.ty).map(|i| i.stride).unwrap_or(1);
    let mut xbuf = Vec::new();
    if same_len {
        xbuf.resize(tbuf.len(), 0);
        for ((x, &a), &b) in xbuf.iter_mut().zip(&tbuf).zip(&bbuf) {
            *x = a ^ b;
        }
    }

    let mut bitx_cands = vec![
        Candidate {
            xor: false,
            layout: LayoutKind::Raw,
        },
        Candidate {
            xor: false,
            layout: LayoutKind::Bg4,
        },
    ];
    if same_len {
        bitx_cands.push(Candidate {
            xor: true,
            layout: LayoutKind::Raw,
        });
        bitx_cands.push(Candidate {
            xor: true,
            layout: LayoutKind::Bg2,
        });
        bitx_cands.push(Candidate {
            xor: true,
            layout: LayoutKind::Bg4,
        });
    }

    let mut blk_extra = Vec::new();
    if stride > 1 && stride != 4 {
        blk_extra.push(Candidate {
            xor: false,
            layout: LayoutKind::Block(stride),
        });
    }
    if same_len && stride > 1 && stride != 2 && stride != 4 {
        blk_extra.push(Candidate {
            xor: true,
            layout: LayoutKind::Block(stride),
        });
    }

    let mut work = Vec::new();
    let mut comp = Vec::new();
    let mut bitx_z3 = u64::MAX;
    let mut bitx_z5 = u64::MAX;
    let mut bitx_win5 = bitx_cands[0];

    for &c in &bitx_cands {
        let src = if c.xor { &xbuf } else { &tbuf };
        apply_layout(src, c.layout, &mut work);
        let l3 = z.compress_size(&work, 3, &mut comp).unwrap();
        bitx_z3 = bitx_z3.min(l3);
        let l5 = z.compress_size(&work, 5, &mut comp).unwrap();
        if l5 < bitx_z5 {
            bitx_z5 = l5;
            bitx_win5 = c;
        }
    }

    let mut blk_z3 = bitx_z3;
    let mut blk_z5 = bitx_z5;
    let mut blk_win5 = bitx_win5;
    for &c in &blk_extra {
        let src = if c.xor { &xbuf } else { &tbuf };
        apply_layout(src, c.layout, &mut work);
        let l3 = z.compress_size(&work, 3, &mut comp).unwrap();
        blk_z3 = blk_z3.min(l3);
        let l5 = z.compress_size(&work, 5, &mut comp).unwrap();
        if l5 < blk_z5 {
            blk_z5 = l5;
            blk_win5 = c;
        }
    }

    let mut bitx_z19 = bitx_z5;
    let mut blk_z19 = blk_z5;
    if run_z19 {
        let s1 = if bitx_win5.xor { &xbuf } else { &tbuf };
        apply_layout(s1, bitx_win5.layout, &mut work);
        let l19 = z.compress_size(&work, 19, &mut comp).unwrap();
        bitx_z19 = bitx_z5.min(l19);

        let s2 = if blk_win5.xor { &xbuf } else { &tbuf };
        apply_layout(s2, blk_win5.layout, &mut work);
        let l19_b = z.compress_size(&work, 19, &mut comp).unwrap();
        blk_z19 = blk_z5.min(l19_b).min(bitx_z19);
    }

    let mut strides = vec![1usize, 2, 4];
    if stride > 1 && !strides.contains(&stride) {
        strides.push(stride);
    }
    let mut blk_shannon = u64::MAX;
    let mut blk_rans = u64::MAX;
    let mut plane = Vec::new();
    let mut zeros = Vec::new();
    let mut rbuf = Vec::new();

    for &s in &strides {
        blk_shannon = blk_shannon.min(shannon_plane_bytes(&tbuf, s));
        if run_rans {
            blk_rans = blk_rans.min(rans_per_plane_bytes(
                &tbuf, s, &mut plane, &mut zeros, &mut rbuf,
            ));
        }
        if same_len {
            blk_shannon = blk_shannon.min(shannon_plane_bytes(&xbuf, s));
            if run_rans {
                blk_rans = blk_rans.min(rans_per_plane_bytes(
                    &xbuf, s, &mut plane, &mut zeros, &mut rbuf,
                ));
            }
        }
    }
    if !run_rans {
        blk_rans = 0;
    }

    let blk_min_z5_rans = if run_rans {
        blk_z5.min(blk_rans)
    } else {
        blk_z5
    };
    let blk_min_z19_rans = if run_rans {
        blk_z19.min(blk_rans)
    } else {
        blk_z19
    };

    TensorScore {
        exact: false,
        same_len,
        exact_bytes: 0,
        bitx_z3,
        blk_z3,
        bitx_z5,
        blk_z5,
        bitx_z19,
        blk_z19,
        blk_rans,
        blk_shannon,
        blk_min_z5_rans,
        blk_min_z19_rans,
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut pos = Vec::new();
    let mut allow_alias = false;
    let mut run_z19 = false;
    let mut run_rans = true;
    let mut threads = thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--allow-alias" => allow_alias = true,
            "--zstd19" => run_z19 = true,
            "--no-rans" => run_rans = false,
            "-j" | "--threads" => {
                i += 1;
                threads = args[i].parse().expect("invalid thread count");
            }
            s if s.starts_with('-') => {
                eprintln!("unknown option: {s}");
                std::process::exit(2);
            }
            _ => pos.push(PathBuf::from(&args[i])),
        }
        i += 1;
    }
    if pos.len() != 2 {
        eprintln!(
            "usage: baseline_bench <base.gguf> <target.gguf> [--allow-alias] [--zstd19] [--no-rans] [-j N]"
        );
        std::process::exit(2);
    }

    let t0 = Instant::now();
    let base_path = &pos[0];
    let target_path = &pos[1];
    let mut bf = File::open(base_path).expect("open base");
    let mut tf = File::open(target_path).expect("open target");
    let nb = bf.metadata().unwrap().len();
    let nt = tf.metadata().unwrap().len();
    let bi = gguf_index(&bf, nb).expect("parse base gguf");
    let ti = gguf_index(&tf, nt).expect("parse target gguf");

    let mut base_hdr = Vec::new();
    let mut target_hdr = Vec::new();
    read_span(&mut bf, 0, bi.data_start as usize, &mut base_hdr).unwrap();
    read_span(&mut tf, 0, ti.data_start as usize, &mut target_hdr).unwrap();
    let mut z0 = ZstdEncoderCtx::new().unwrap();
    let hdr_bytes = header_patch_bytes(&base_hdr, &target_hdr, &mut z0);

    let mut alias_map: HashMap<u64, Vec<(Digest, usize)>> = HashMap::new();
    if allow_alias {
        let mut tmp = Vec::new();
        for (idx, bt) in bi.tensors.iter().enumerate() {
            read_span(&mut bf, bt.offset, bt.bytes as usize, &mut tmp).unwrap();
            alias_map
                .entry(bt.bytes)
                .or_default()
                .push((sha256(&tmp), idx));
        }
    }

    let n_tensors = ti.tensors.len();
    let next = AtomicUsize::new(0);
    let results: Vec<Vec<TensorScore>> = thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..threads.max(1).min(n_tensors.max(1)) {
            let bi_ref = &bi;
            let ti_ref = &ti;
            let alias_ref = &alias_map;
            let next_ref = &next;
            handles.push(scope.spawn(move || {
                let mut bf_w = File::open(base_path).unwrap();
                let mut tf_w = File::open(target_path).unwrap();
                let mut z = ZstdEncoderCtx::new().unwrap();
                let mut local = Vec::new();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_tensors {
                        break;
                    }
                    let t = &ti_ref.tensors[idx];
                    let same = bi_ref.find(&t.name);
                    let cands = if allow_alias {
                        alias_ref.get(&t.bytes).map(Vec::as_slice)
                    } else {
                        None
                    };
                    local.push(eval_tensor(
                        &mut bf_w,
                        &mut tf_w,
                        t,
                        same,
                        cands,
                        &bi_ref.tensors,
                        &mut z,
                        EvalCfg { run_z19, run_rans },
                    ));
                }
                local
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let framing = (n_tensors as u64) * 32;
    let base_ovh = hdr_bytes + framing;
    let (mut exact_t, mut same_len_t, mut exact_b) = (0u64, 0u64, 0u64);
    let (mut bitx_z3, mut blk_z3) = (base_ovh, base_ovh);
    let (mut bitx_z5, mut blk_z5) = (base_ovh, base_ovh);
    let (mut bitx_z19, mut blk_z19) = (base_ovh, base_ovh);
    let (mut blk_rans, mut blk_shannon) = (base_ovh, base_ovh);
    let (mut blk_min_z5_rans, mut blk_min_z19_rans) = (base_ovh, base_ovh);

    for chunk in results {
        for s in chunk {
            if s.exact {
                exact_t += 1;
                exact_b += s.exact_bytes;
            }
            if s.same_len {
                same_len_t += 1;
            }
            bitx_z3 += s.bitx_z3;
            blk_z3 += s.blk_z3;
            bitx_z5 += s.bitx_z5;
            blk_z5 += s.blk_z5;
            bitx_z19 += s.bitx_z19;
            blk_z19 += s.blk_z19;
            blk_rans += s.blk_rans;
            blk_shannon += s.blk_shannon;
            blk_min_z5_rans += s.blk_min_z5_rans;
            blk_min_z19_rans += s.blk_min_z19_rans;
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    println!("{{");
    println!("  \"n_tensors\": {n_tensors},");
    println!("  \"exact_tensors\": {exact_t},");
    println!("  \"exact_bytes\": {exact_b},");
    println!("  \"same_len_tensors\": {same_len_t},");
    println!("  \"target_bytes\": {nt},");
    println!("  \"hdr_bytes\": {hdr_bytes},");
    println!("  \"allow_alias\": {allow_alias},");
    println!("  \"zstd19_ran\": {run_z19},");
    println!("  \"rans_ran\": {run_rans},");
    println!("  \"elapsed_seconds\": {elapsed:.3},");
    println!("  \"bitx_zstd3\": {bitx_z3},");
    println!("  \"blk_zstd3\": {blk_z3},");
    println!("  \"bitx_zstd5\": {bitx_z5},");
    println!("  \"blk_zstd5\": {blk_z5},");
    if run_z19 {
        println!("  \"bitx_zstd19\": {bitx_z19},");
        println!("  \"blk_zstd19\": {blk_z19},");
    }
    if run_rans {
        println!("  \"blk_rans_per_plane\": {blk_rans},");
    }
    println!("  \"blk_shannon_lb\": {blk_shannon},");
    if run_rans {
        println!("  \"blk_min_z5_rans\": {blk_min_z5_rans},");
        if run_z19 {
            println!("  \"blk_min_z19_rans\": {blk_min_z19_rans},");
        }
    }
    println!(
        "  \"blk_zstd3_ratio_pct\": {:.4}",
        100.0 * (blk_z3 as f64) / (nt as f64)
    );
    println!("}}");
}
