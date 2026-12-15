//! Offline GDL2 v2 vectors (Round 2 slot6.md §9), defensive rejection
//! tests and bit-determinism checks. No model files or third-party crates.
#![forbid(unsafe_code)]

use gdelta_core::{
    apply, diff, inspect, inspect_metadata,
    numeric::{ahalf, d2h, decode_zigmod, encode_zigmod, h2d, key, unkey},
    quant::{analytical, grid, split, Grid},
    rans,
    sha256::{sha256, sha_ni_available, Sha256},
    tile_kernel::{
        coordinate, forward, head_predict, head_restore, inverse, predict, prepare_ranks,
    },
    verify, wire, AblationFlags, ApplyOptions, DiffOptions, GdeltaError, GuardMode, PatchStats,
};
use std::{
    collections::BTreeSet,
    fs,
    panic::catch_unwind,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

fn hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// Fixed seed, no OS or platform-dependent random distributions.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }
    fn centered(&mut self, bound: i32) -> i32 {
        (self.next() % (2 * bound + 1) as u32) as i32 - bound
    }
}

#[test]
fn sha_nist_scalar_and_dispatch() {
    let vectors = [
        (
            0,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            3,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            55,
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
        ),
        (
            56,
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a",
        ),
        (
            64,
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
        ),
        (
            1_000_000,
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        ),
    ];
    println!("SHA-NI available: {}", sha_ni_available());
    for (len, digest) in vectors {
        let mut data = vec![b'a'; len];
        if len == 3 {
            data.copy_from_slice(b"abc");
        }
        let expected = hex(digest);
        assert_eq!(sha256(&data).as_slice(), expected);
        for dispatch in [false, true] {
            for step in [1, 7, 4097, 65536, 0] {
                let mut h = if dispatch {
                    Sha256::new()
                } else {
                    Sha256::scalar()
                };
                assert_eq!(h.accelerated(), dispatch && sha_ni_available());
                h.update(&[]);
                let mut rng = Rng(891);
                let mut tail = data.as_slice();
                while !tail.is_empty() {
                    let n = if step == 0 {
                        (rng.next() as usize % 65536) + 1
                    } else {
                        step
                    };
                    let (part, rest) = tail.split_at(n.min(tail.len()));
                    h.update(part);
                    tail = rest;
                }
                assert_eq!(
                    h.finalize().as_slice(),
                    expected,
                    "length {len}, step {step}"
                );
            }
        }
    }
}

#[test]
fn v91_halves_keys_and_zigzags() {
    for (h, bits) in [
        (0, 0),
        (0x8000, 0x8000000000000000),
        (1, 0x3e70000000000000),
        (0x03ff, 0x3f0ff80000000000),
        (0x0400, 0x3f10000000000000),
        (0x3555, 0x3fd5540000000000),
        (0xbc00, 0xbff0000000000000),
        (0x7bff, 0x40effc0000000000),
    ] {
        assert_eq!(h2d(h).to_bits(), bits);
    }
    for (bits, h) in [
        (0x3e60000000000000, 0),
        (0xbe60000000000000, 0x8000),
        (0x3e78000000000000, 2),
        (0x3ff0020000000000, 0x3c00),
        (0x3ff0060000000000, 0x3c02),
        (0x40effe0000000000, 0x7bff),
    ] {
        assert_eq!(d2h(f64::from_bits(bits)), h);
    }
    assert_eq!(ahalf(-0.0), 0);
    assert_eq!(d2h(65520.0), 0x7bff);
    for h in 0..=u16::MAX {
        assert_eq!(d2h(h2d(h)), if h & 0x7c00 == 0x7c00 { 0 } else { h });
        assert_eq!(key(h), h ^ if h < 0x8000 { 0x8000 } else { 0xffff });
        assert_eq!(unkey(key(h)), h);
    }
    for (pred, truth, p, a, z) in [
        (0x8000, 0x0000, 0x7fff, 0x8000, 0x0002),
        (0x0000, 0x8000, 0x8000, 0x7fff, 0x0001),
        (0xbc00, 0x3c00, 0x43ff, 0xbc00, 0xf002),
        (0x3c00, 0xbc00, 0xbc00, 0x43ff, 0xf001),
        (0x7e00, 0x7e01, 0xfe00, 0xfe01, 0x0002),
        (0xffff, 0x7fff, 0x0000, 0xffff, 0x0001),
        (0x8000, 0x7fff, 0x7fff, 0xffff, 0xffff),
    ] {
        assert_eq!((key(pred), key(truth)), (p, a));
        assert_eq!(encode_zigmod(a, p, 0xffff), z);
        assert_eq!(unkey(decode_zigmod(z, p, 0xffff)), truth);
    }
}

#[test]
fn v91_grid_and_weight_modes() {
    let header = [0, 0x3c, 1, 0x7e];
    let mut g = [Grid {
        step: 42.,
        bias: 42.,
    }; 2];
    grid(3, &header, &mut g).unwrap();
    assert!(g.iter().all(|x| (x.step, x.bias) == (0., 0.)));
    assert_eq!(&header[2..], &[1, 0x7e]);
    let mut block = [0x55; 18];
    block[..2].copy_from_slice(&[0, 0x3c]);
    let base = block.repeat(4);
    let mut out = [0.; 128];
    for word in [0x7c00u16, 0xfc00, 0x7e01] {
        assert!(predict(2, 1, 128, 32, &base, &word.to_le_bytes(), &mut out).is_err());
    }
    let u = [0, 0x40].repeat(4);
    let sides = [
        vec![],
        vec![0, 0x38],
        [u.clone(), [0, 0xb8].repeat(32)].concat(),
        [vec![0, 0x38, 1], u, [0, 0x34].repeat(32)].concat(),
    ];
    for (wm, side) in sides.iter().enumerate() {
        predict(2, wm as u8, 128, 32, &base, side, &mut out).unwrap();
        assert_eq!(out, [[-3., -1.5, 3., -1.][wm]; 128], "wm={wm}");
    }
}

const BASE_H: &str = "003e0038004183c50001c2c34750eaff";
const TARGET_H: &str = "003c00383f03c3080001c2c34a60def1";

#[test]
fn v92_rescaled_subscales() {
    let mut block = [0; 144];
    block[..16].copy_from_slice(&hex(BASE_H));
    let mut h = [0; 16];
    let mut p = [0; 16];
    let mut ctx = [0; 16];
    let z = [1, 2, 1, 0, 0, 47, 1, 4, 0, 0, 0, 0, 0, 2, 1, 0];
    head_predict(
        12,
        12,
        0,
        256,
        256,
        &block,
        &[],
        0x31,
        &[0xff, 3, 0, 0],
        &mut h,
        &mut p,
        &mut ctx,
    )
    .unwrap();
    assert_eq!(p, [0, 2, 4, 8, 10, 24, 63, 63, 0, 1, 2, 3, 4, 5, 62, 63]);
    assert_eq!(ctx, [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2]);
    head_restore(12, 256, 0x31, &mut h, &p, &z).unwrap();
    assert_eq!(h.as_slice(), hex(TARGET_H));

    let scales = [
        -128i8, -127, -64, -32, -16, -8, -1, 0, 1, 7, 8, 16, 32, 63, 64, 127,
    ];
    let expected = [
        127i8, 127, 127, 64, 32, 16, 2, 0, -2, -14, -16, -32, -64, -126, -128, -128,
    ];
    let mut block = [0; 210];
    block[192..208].copy_from_slice(&scales.map(|x| x as u8));
    block[208..].copy_from_slice(&[0, 0xbc]);
    for d in [0x3800u16, 0, 0x8000, 0x7e01] {
        let mut h = [0; 18];
        let truth = d.to_le_bytes();
        head_predict(
            14,
            14,
            0,
            256,
            256,
            &block,
            &[],
            0x30,
            &truth,
            &mut h,
            &mut p,
            &mut ctx,
        )
        .unwrap();
        if d == 0x3800 {
            assert_eq!(p.map(|v| v as i8), expected);
            assert_eq!(ctx, [3, 3, 3, 3, 2, 1, 0, 0, 0, 0, 1, 2, 3, 3, 3, 3]);
        } else {
            assert_eq!(p, [0; 16]);
            assert_eq!(ctx, [0; 16]);
        }
        let mut dz = [0; 16];
        dz[0] = 2;
        head_restore(14, 256, 0x30, &mut h, &p, &dz).unwrap();
        assert_eq!(h[0] as i8, if d == 0x3800 { -128 } else { 1 });
        assert_eq!(h[16..], truth);
    }
}

#[test]
fn v92_analytical_anchored_and_unanchored() {
    for (t, plain, anchored) in [
        (
            12,
            "10300c3c8890d8e08890d7df77ff77ff",
            "10300c3c44484c90458b9095b4085cb0",
        ),
        (
            13,
            "cd2b043c8890d8e08890d8df77ff77ff",
            "cd2b043c02040608458b9095aa0c5daf",
        ),
        (
            14,
            "08f018e028d038c048b058a0689078800028",
            "fc08f410ec18e420dc28d430cc38c4400028",
        ),
    ] {
        let mut truth = vec![0; hex(plain).len()];
        let mut pred = [0.; 256];
        if t == 14 {
            truth[16..].copy_from_slice(&[0, 0xac]);
        } else {
            truth[..4].copy_from_slice(&[0, 0x34, 0, 0x3e]);
        }
        let width = if t == 14 { 16 } else { 32 };
        for (i, v) in pred.iter_mut().enumerate() {
            let (g, j) = (i / width, i % width);
            *v = if t == 14 {
                (if g % 2 == 0 { 1. } else { -1. }) * (g + 1) as f64 * (j as f64 - 8.)
            } else {
                ((j % 16) as f64 - 8.) * (g + 1) as f64 + (j % 3) as f64 / 4.
            };
        }
        for (anchor, want) in [(None, plain), (Some(truth.as_slice()), anchored)] {
            let mut actual = vec![0; truth.len()];
            analytical(t, &pred, anchor, &mut actual).unwrap();
            assert_eq!(actual, hex(want), "type {t}, anchor={anchor:?}");
        }
    }
}

#[test]
fn v93_phase_scale_clipping_and_ranks() {
    let values = [
        0., 0.10, 0.20, 0.28, 0.35, 0.40, 0.45, 0.48, 0.50, 15., 15.25, 1.8, 3.8, 1.5, 2.5, 12.75,
    ];
    let contexts = [
        18, 19, 20, 21, 22, 23, 24, 25, 25, 18, 26, 19, 20, 25, 25, 20,
    ];
    for (x, expected) in values.into_iter().zip(contexts) {
        assert_eq!(coordinate(15, 15, x, 1.5, 1., 0.).2, expected, "p={x}");
        for (sb, st) in [(0., 1.), (1., 0.)] {
            let (h, s, c) = coordinate(15, 15, x, sb, st, 0.);
            assert_eq!((h, c), (0, 0));
            for r in 0..16 {
                assert_eq!(inverse(r, h, s, 15), r);
            }
        }
    }
    for (sb, want) in [(0.5, 0), (0.75, 1), (1.5, 2), (3., 3)] {
        assert_eq!(coordinate(10, 15, 0., sb, 1., 0.).2, want);
    }
    let codes = [
        [2, 1, 3, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [2, 3, 1, 4, 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [13, 12, 14, 11, 15, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    ];
    for (rm, x, c, row) in [
        (15, 1.5, 25, 0),
        (15, 2.5, 25, 1),
        (15, 12.75, 20, 2),
        (15, 15.25, 26, 3),
        (11, 1.5, 13, 0),
        (10, 1.5, 2, 1),
    ] {
        let (h, s, ctx) = coordinate(rm, 15, x, 1.5, 1., 0.);
        assert_eq!(ctx, c);
        assert_eq!(h, codes[row][0]);
        for (r, q) in codes[row].into_iter().enumerate() {
            assert_eq!(inverse(r as u8, h, s, 15), q);
            assert_eq!(forward(q, h, s, 15), r as u8);
        }
    }
    for max in [15, 31, 63, 255] {
        for center in 0..=max {
            for sign in [-1, 1] {
                for rank in 0..=max {
                    let q = inverse(rank, center, sign, max);
                    assert!(q <= max);
                    assert_eq!(forward(q, center, sign, max), rank);
                }
            }
        }
    }
}

#[test]
fn v94_exact_ans_bytes_and_four_independent_rejections() {
    let first = hex(concat!(
        "17000f0400000000030700000000040004000420000000",
        "0000800055058000aa0a8000ff0f8000",
        "0055aaff0054a8fc0054a8fc00000000"
    ));
    let boundary = hex(concat!(
        "12000f000000000807001000000010000000",
        "00008000000080000000800000008000",
        "00008000000080000000800000008000"
    ));
    let mut lut = vec![0; 36 * 4096];
    let mut encoded = vec![];
    for (symbols, context, want) in [
        ([0, 1, 2, 3].repeat(16), vec![2; 64], &first),
        (vec![7; 32769], vec![35; 32769], &boundary),
    ] {
        rans::encode(&symbols, &context, 16, 36, 32768, &mut encoded).unwrap();
        assert_eq!(&encoded, want);
        let mut out = vec![0; symbols.len()];
        rans::decode(want, &context, 16, 36, &mut lut, &mut out).unwrap();
        assert_eq!(out, symbols);
    }
    let ctx = vec![35; 32769];
    for (i, byte) in [(9, 0x80), (10, 0x0f), (18, 1), (boundary.len(), 0)] {
        let mut bad = boundary.clone();
        if i == bad.len() {
            bad.push(byte);
        } else {
            bad[i] = byte;
        }
        assert!(
            rans::decode(&bad, &ctx, 16, 36, &mut lut, &mut vec![0; ctx.len()]).is_err(),
            "edit {i}"
        );
    }
}

#[test]
fn rans_property_roundtrips_and_truncations() {
    let mut rng = Rng(0x671018);
    let mut lut = vec![0; 36 * 4096];
    let mut stream = vec![];
    for k in [16, 32, 64, 256] {
        for stripe in [8192, 32768] {
            for n in [1, 2, 3, 4, 5, 8191, 8192, 8193, 32767, 32768, 32771] {
                let symbols: Vec<_> = (0..n).map(|_| (rng.next() as usize % k) as u8).collect();
                let ctx: Vec<_> = (0..n).map(|_| (rng.next() % 36) as u8).collect();
                rans::encode(&symbols, &ctx, k, 36, stripe, &mut stream).unwrap();
                let mut out = vec![0; n];
                rans::decode(&stream, &ctx, k, 36, &mut lut, &mut out).unwrap();
                assert_eq!(out, symbols);
                let cut = rng.next() as usize % stream.len();
                assert!(rans::decode(&stream[..cut], &ctx, k, 36, &mut lut, &mut out).is_err());
            }
        }
    }
}

struct Files {
    dir: PathBuf,
    base: PathBuf,
    patch: PathBuf,
    out: PathBuf,
}

impl Files {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("gdelta-test-{}-{id}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self {
            base: dir.join("base"),
            patch: dir.join("patch"),
            out: dir.join("đích ✓"),
            dir,
        }
    }
    fn names(&self) -> BTreeSet<PathBuf> {
        fs::read_dir(&self.dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect()
    }
    fn stage(&self, b: &[u8], p: &[u8]) {
        fs::write(&self.base, b).unwrap();
        fs::write(&self.patch, p).unwrap();
        fs::write(&self.out, b"unchanged").unwrap();
    }
    fn restore(&self, b: &[u8], p: &[u8], t: &[u8], o: ApplyOptions) -> PatchStats {
        self.stage(b, p);
        let names = self.names();
        let s = apply(&self.base, &self.patch, &self.out, &o).unwrap();
        assert_eq!(fs::read(&self.out).unwrap(), t);
        assert_eq!(self.names(), names);
        assert_eq!(s.patch_bytes, p.len() as u64);
        assert_eq!(s.target_bytes, t.len() as u64);
        assert_eq!(s.target_sha256, sha256(t));
        assert!(s.target_verified);
        assert_eq!(s.ledger.total(), s.patch_bytes);
        s
    }
    #[track_caller]
    fn reject_to(&self, b: &[u8], p: &[u8], out: &Path, o: ApplyOptions) -> GdeltaError {
        self.stage(b, p);
        let names = self.names();
        let result = catch_unwind(|| apply(&self.base, &self.patch, out, &o))
            .expect("decoder panicked on invalid input");
        assert_eq!(fs::read(&self.out).unwrap(), b"unchanged");
        assert_eq!(fs::read(&self.base).unwrap(), b);
        assert_eq!(fs::read(&self.patch).unwrap(), p);
        assert_eq!(self.names(), names, "staging file leaked");
        result.expect_err("accepted malformed or over-budget input")
    }
    #[track_caller]
    fn reject(&self, b: &[u8], p: &[u8]) -> GdeltaError {
        self.reject_to(b, p, &self.out, options(1))
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn options(threads: usize) -> ApplyOptions {
    ApplyOptions {
        threads,
        ..Default::default()
    }
}

fn golden() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let b = [hex(BASE_H), vec![0x33; 128]].concat().repeat(4);
    let mut t = hex(TARGET_H);
    for v in [0x20, 0x34, 0x03, 0xf3] {
        t.extend([v; 32]);
    }
    let p = hex(concat!(
        "47444c32020000004002000000000000400200000000000016a890679d7a7b29",
        "381bdac53b21cd3c9f03ab3a48d0bd6b77a7ff34a7425812236947c167b0c136",
        "5baa80275e7eff1414b279302adab6cd3160611757db88260540020000ba0000",
        "0000000000000000000000000000000000400200000c0c00b50f000100000000",
        "0000870000004100000031000f0f00000000ff00000000000000000000000000",
        "0000000000000000000000000000000000000003000000100000000000800000",
        "008000000080000000800027000f06000000002f170000000000000000000004",
        "ff050102000202030000ff0b01021b000000c0d6fd00e2ea1f194a39fc00c0f1",
        "1a5019ffb4d8226594b7614b5d12000f81060002080000000000001000000000",
        "008000000080000000800000008000"
    ));
    (b, p, t.repeat(4))
}

fn check_golden(s: &PatchStats) {
    assert_eq!(
        (s.kind, s.patch_bytes, s.base_bytes, s.target_bytes),
        (wire::DELTA, 303, 576, 576)
    );
    assert_eq!((s.records[5], s.wm[0], s.hm[0xb5], s.rm[15]), (1, 1, 1, 1));
    let l = &s.ledger;
    assert_eq!(
        (
            l.metadata,
            l.headers,
            l.side_info,
            l.residuals,
            l.fallback_raw
        ),
        (0, 43, 244, 16, 0)
    );
}

#[test]
fn v95_golden_303_bytes_apply_verify_inspect() {
    let f = Files::new();
    let (b, p, t) = golden();
    assert_eq!(p.len(), 303);
    assert_eq!(p[24..56], sha256(&b));
    assert_eq!(p[56..88], sha256(&t));
    let (mut ranks, mut ctx, mut codes) = ([1; 1024], [0; 1024], [0; 1024]);
    prepare_ranks(
        12,
        12,
        0,
        15,
        1024,
        256,
        &b,
        &[],
        &t,
        &mut ranks,
        &mut ctx,
        None,
        None,
        None,
    )
    .unwrap();
    split(12, &t, &mut [0; 64], &mut codes).unwrap();
    // Every rank is zero; the target codes are therefore precisely the centers.
    for i in 0..1024 {
        let group = (i / 32) % 8;
        assert_eq!(ranks[i], 0);
        assert_eq!(ctx[i], [0, 7, 25, 10, 10, 0, 9, 35][group]);
        assert_eq!(codes[i], [0, 2, 4, 3, 3, 0, 3, 15][group]);
    }
    for jobs in [1, 2, 4, 8] {
        let mut opt = options(jobs);
        if jobs == 8 {
            opt.max_mem_mib = 545;
        }
        let s = f.restore(&b, &p, &t, opt);
        check_golden(&s);
        assert!(s.base_verified);
        if jobs == 8 {
            assert_eq!(s.threads, 1);
        }
        let v = verify(&f.base, &f.patch, &opt).unwrap();
        check_golden(&v);
        assert!(v.base_verified && v.target_verified);
        let i = inspect(&f.patch).unwrap();
        check_golden(&i);
        assert!(!i.base_verified && !i.target_verified);
    }
}

/// Independent LE framing for profile and validation tests. Using test-only
/// writers keeps wire-layout changes from silently changing both sides.
fn record(b: &[u8], t: &[u8], payload: &[u8], kind: Option<u8>) -> Vec<u8> {
    let mut p = b"GDL2\x02\x00\x00\x00".to_vec();
    p[5] = u8::from(kind.is_none());
    p.extend((b.len() as u64).to_le_bytes());
    p.extend((t.len() as u64).to_le_bytes());
    p.extend(sha256(b));
    p.extend(sha256(t));
    if let Some(k) = kind {
        p.push(k);
        p.extend((t.len() as u32).to_le_bytes());
        p.extend((payload.len() as u32).to_le_bytes());
        p.extend([0; 16]);
        let bn = if k == wire::QUANT { b.len() as u32 } else { 0 };
        p.extend(bn.to_le_bytes());
    }
    p.extend(payload);
    p
}

/// Single raw or RLE block with a two-byte frame content size.
fn zframe(n: u32, byte: u8, rle: bool, window: Option<u8>) -> Vec<u8> {
    assert!((256..=65791).contains(&n));
    let mut z = hex("28b52ffd");
    match window {
        None => z.push(0x60),
        Some(log) => z.extend([0x40, log]),
    }
    z.extend(((n - 256) as u16).to_le_bytes());
    let block = n * 8 + if rle { 3 } else { 1 };
    z.extend(&block.to_le_bytes()[..3]);
    z.extend(vec![byte; if rle { 1 } else { n as usize }]);
    z
}

#[test]
fn zstd_profile_boundaries_and_transactions() {
    let f = Files::new();
    let (b, _, _) = golden();
    let y = [b'A'; 576];
    for (kind, limit) in [(Some(wire::ZSTD), 96), (None, 136)] {
        let z = zframe(576, b'A', true, Some(limit));
        f.restore(&b, &record(&b, &y, &z, kind), &y, options(1));
        let reject = |frame: &[u8]| {
            f.reject(&b, &record(&b, &y, frame, kind));
        };
        reject(&zframe(576, b'A', true, Some(limit + 1)));
        reject(&z.repeat(2));
        reject(&z[..z.len() - 1]);
        let mut extra = z.clone();
        extra.push(0);
        reject(&extra);
        let mut checksum = z.clone();
        checksum[4] |= 4;
        checksum.extend([0; 4]);
        reject(&checksum);
        for (pos, bad) in [
            (4, 0),
            (4, z[4] | 1),
            (4, z[4] | 8),
            (4, z[4] | 16),
            (8, z[8] | 4),
            (6, z[6] + 1),
        ] {
            let mut bad_frame = z.clone();
            bad_frame[pos] = bad;
            reject(&bad_frame);
        }
    }
    let target = vec![b'A'; 17589];
    let p = zframe(17589, b'A', false, None);
    assert_eq!(p.len(), 17599);
    let mut o = ApplyOptions {
        expected_target_sha256: Some(sha256(&target)),
        ..options(1)
    };
    let s = f.restore(&b, &p, &target, o);
    assert_eq!(s.kind, wire::BARE);
    assert!(!s.base_verified);
    o.max_output_bytes = 17588;
    f.reject_to(&b, &p, &f.out, o);
    o.max_output_bytes = 0;
    o.expected_target_sha256 = Some(sha256(&b));
    assert!(matches!(
        f.reject_to(&b, &p, &f.out, o),
        GdeltaError::Integrity(_)
    ));
    for n in [17590, 17591] {
        f.reject(&b, &zframe(n, b'A', false, None));
    }
}

#[test]
fn matrix_rank_and_finite_factor_validation() {
    // Zero-step grids have identity ranks. The target is independent of
    // the factors: integrity failure cannot mask missing shape validation.
    let f = Files::new();
    let (w, rows) = (128u32, 64u32);
    let n = w * rows;
    let mut b = vec![0x80; (n / 32 * 34) as usize];
    for q in b.as_chunks_mut::<34>().0 {
        q[..2].fill(0);
    }
    let head = zframe(n / 16, 0, true, None);
    let ranks = zframe(n, 0, true, None);
    for rank in 0..=17u8 {
        let ns = 3 + 2 * (w + rows) * u32::from(rank);
        let mut payload = vec![8, 8, 3, 0, 0];
        payload.extend(w.to_le_bytes());
        payload.extend(ns.to_le_bytes());
        payload.extend((head.len() as u32).to_le_bytes());
        payload.extend([0, 0, rank]);
        payload.extend(vec![0; ns as usize - 3]);
        payload.extend(&head);
        payload.extend(&ranks);
        let p = record(&b, &b, &payload, Some(wire::QUANT));
        if rank.is_power_of_two() {
            let s = f.restore(&b, &p, &b, options(1));
            assert_eq!((s.wm[3], s.rm[0]), (1, 1));
            for i in [134, 137] {
                let mut bad = p.clone();
                bad[i..i + 2].copy_from_slice(&0x7e01u16.to_le_bytes());
                assert!(matches!(f.reject(&b, &bad), GdeltaError::Format(_)));
            }
        } else {
            assert!(matches!(f.reject(&b, &p), GdeltaError::Format(_)));
        }
    }
}

#[test]
fn wire_u64_positions_and_rejection_at_bounds() {
    // Exercise large valid positions without generating a large file.
    let pos = (13u64 << 32) + 11;
    let off = (23u64 << 32) + 29;
    let n = wire::MAXB as u32;
    let t = pos + u64::from(n);
    let b = off + u64::from(n);
    let env = wire::Envelope {
        nb: b,
        nt: t,
        ..Default::default()
    };
    assert_eq!(
        wire::parse_envelope(&wire::pack_envelope(&env)).unwrap(),
        env
    );
    let r = wire::Record {
        kind: wire::COPY,
        nout: n,
        plen: 0,
        pos,
        off,
        bn: n,
    };
    let bytes = wire::pack_record(&r);
    assert_eq!(wire::parse_record(&bytes, b, t, pos, 0).unwrap(), r);
    assert!(wire::parse_record(&bytes, b - 1, t, pos, 0).is_err());
    assert!(wire::parse_record(&bytes, b, t - 1, pos, 0).is_err());
    for s in [
        wire::Record { off: u64::MAX, ..r },
        wire::Record { pos: u64::MAX, ..r },
    ] {
        assert!(wire::parse_record(&wire::pack_record(&s), u64::MAX, u64::MAX, s.pos, 0).is_err());
    }
}

#[test]
fn malformed_records_hashes_aliases_and_limits() {
    let f = Files::new();
    let (b, p, t) = golden();
    for n in [
        0, 1, 3, 4, 7, 8, 9, 16, 23, 24, 55, 56, 87, 88, 89, 116, 117, 130, 133, 134, 268, 269, 302,
    ] {
        f.reject(&b, &p[..n]);
    }
    // Envelope magic, version, kind, reserved, lengths, record kind,
    // position, base bounds, quant IDs/modes, entropy model/context masks.
    for (i, v) in [
        (0, 0),
        (4, 3),
        (5, 2),
        (6, 1),
        (7, 1),
        (8, 0),
        (16, 0),
        (88, 6),
        (97, 1),
        (105, 1),
        (113, 0),
        (117, 1),
        (118, 0),
        (119, 128),
        (119, 129),
        (119, 4),
        (120, 0x0c),
        (120, 0x70),
        (120, 3),
        (121, 4),
        (121, 16),
        (138, 0),
        (276, 128),
    ] {
        let mut bad = p.clone();
        assert_ne!(bad[i], v);
        bad[i] = v;
        f.reject(&b, &bad);
    }
    // nout, plen, W, ns, nh, first-header substream size.
    for (i, v) in [
        (89, 0),
        (89, (1 << 22) + 1),
        (93, 577),
        (122, 0),
        (122, 128),
        (122, 257),
        (122, 768),
        (126, u32::MAX),
        (130, 0),
        (130, u32::MAX),
        (134, u32::MAX),
    ] {
        let mut bad = p.clone();
        bad[i..i + 4].copy_from_slice(&v.to_le_bytes());
        f.reject(&b, &bad);
    }
    for field in [8, 16, 97, 105] {
        let mut bad = p.clone();
        bad[field..field + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        f.reject(&b, &bad);
    }
    for field in [24, 56] {
        let mut bad = p.clone();
        bad[field] ^= 1;
        assert!(matches!(f.reject(&b, &bad), GdeltaError::Integrity(_)));
    }
    let mut extra = p.clone();
    extra.push(0);
    f.reject(&b, &extra);
    let mut wrong = b.clone();
    wrong[0] ^= 1;
    assert!(matches!(f.reject(&wrong, &p), GdeltaError::Integrity(_)));
    let opts = [
        ApplyOptions {
            max_mem_mib: 544,
            ..options(8)
        },
        ApplyOptions {
            max_output_bytes: t.len() as u64 - 1,
            ..options(1)
        },
    ];
    for o in opts {
        f.reject_to(&b, &p, &f.out, o);
    }
    for out in [&f.base, &f.patch, &f.dir.join(".").join("base")] {
        assert!(matches!(
            f.reject_to(&b, &p, out, options(1)),
            GdeltaError::Alias
        ));
    }
    let link = f.dir.join("same-file");
    if fs::hard_link(&f.base, &link).is_ok() {
        assert!(matches!(
            f.reject_to(&b, &p, &link, options(1)),
            GdeltaError::Alias
        ));
        assert_eq!(fs::read(link).unwrap(), b);
    } else {
        println!("Hard links unavailable on this filesystem");
    }
}

#[test]
fn seeded_malformed_inputs_never_panic_or_publish() {
    let f = Files::new();
    let (b, p, _) = golden();
    let mut rng = Rng(0x47444c32);
    // The unmodified envelope commits to the exact output length. Random
    // proper prefixes can never be complete. Vary bits only past the envelope.
    for _ in 0..96 {
        let n = 88 + rng.next() as usize % (p.len() - 88);
        let mut bad = p[..n].to_vec();
        for byte in &mut bad[88..] {
            if rng.next().is_multiple_of(8) {
                *byte ^= rng.next() as u8;
            }
        }
        f.reject(&b, &bad);
        assert!(catch_unwind(|| inspect(&f.patch)).is_ok());
        let check = catch_unwind(|| verify(&f.base, &f.patch, &options(1)));
        assert!(check.unwrap().is_err());
    }
}

fn synthetic_matrix(rank: usize) -> (Vec<u8>, Vec<u8>) {
    // Single Q8_0 tensor, unit-scale fp16 d, no metadata; all target
    // weights are exact signed bytes, so no quantizer masks a poor fit.
    const W: usize = 256;
    const ROWS: usize = 128;
    let mut b = hex(concat!(
        "474755460300000001000000000000000000000000000000",
        "01000000000000007802000000"
    ));
    b.extend((W as u64).to_le_bytes());
    b.extend((ROWS as u64).to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.resize(96, 0);
    let mut t = b.clone();
    let mut rng = Rng(0x47475546);
    let mut v = [[0; 8]; W / 2];
    for col in &mut v {
        col.fill_with(|| rng.centered(3));
    }
    let gain = std::array::from_fn::<_, W, _>(|_| 2 + rng.centered(1));
    for _ in 0..ROWS {
        let x = std::array::from_fn::<_, { W / 2 }, _>(|_| rng.centered(40));
        let u = std::array::from_fn::<_, 8, _>(|_| rng.centered(3));
        let g = 2 + rng.centered(1);
        for (j, &column_gain) in gain.iter().enumerate() {
            if j % 32 == 0 {
                b.extend([0, 0x3c]);
                t.extend([0, 0x3c]);
            }
            // Paired columns have equal base weights and opposite shifts,
            // making the planted low-rank residual orthogonal to the base.
            let col = j % (W / 2);
            let raw = if rank == 0 { rng.centered(12) } else { x[col] };
            let d: i32 = (0..rank).map(|k| u[k] * v[col][k]).sum();
            let y = if rank == 0 {
                raw * g * column_gain
            } else if j < W / 2 {
                raw + d
            } else {
                raw - d
            };
            b.push(i8::try_from(raw).unwrap() as u8);
            t.push(i8::try_from(y).unwrap() as u8);
        }
    }
    (b, t)
}

fn check_fit(rank: usize) {
    let f = Files::new();
    let (b, y) = synthetic_matrix(rank);
    let mode = if rank == 0 { 2 } else { 3 };
    fs::write(&f.base, &b).unwrap();
    fs::write(&f.out, &y).unwrap();
    let encode = |opt: DiffOptions| {
        let s = diff(&f.base, &f.out, &f.patch, &opt).unwrap();
        let d = fs::read(&f.patch).unwrap();
        assert_eq!(s.patch_bytes, d.len() as u64);
        assert_eq!(s.base_bytes, b.len() as u64);
        assert_eq!(s.target_bytes, y.len() as u64);
        assert_eq!(s.ledger.total(), s.patch_bytes);
        assert!(200 * s.patch_bytes <= 201 * s.reference_bytes);
        (s, d)
    };
    let baseline = DiffOptions {
        threads: 1,
        flags: AblationFlags {
            no_affine: mode == 2,
            no_lowrank: mode == 3,
            ..Default::default()
        },
        ..Default::default()
    };
    let (off, disabled) = encode(baseline);
    assert_eq!(off.wm[mode], 0);
    let mut master = None;
    for jobs in [1, 2, 4, 8] {
        let opt = DiffOptions {
            threads: jobs,
            guard: if jobs == 2 {
                GuardMode::Strict
            } else {
                GuardMode::Auto
            },
            ..Default::default()
        };
        let (s, d) = encode(opt);
        assert_eq!((s.kind, s.wm[mode], s.records[5]), (wire::DELTA, 1, 1));
        if jobs == 1 {
            println!(
                "Q8_0 rank={rank} w{mode}: {} bytes vs {} disabled",
                d.len(),
                disabled.len()
            );
            assert!(2 * d.len() < disabled.len());
            master = Some((d.clone(), s.ledger));
        }
        let (expected, ledger) = master.as_ref().unwrap();
        assert_eq!(&d, expected);
        assert_eq!(&s.ledger, ledger);
        let o = ApplyOptions {
            max_mem_mib: 545,
            expected_target_sha256: Some(sha256(&y)),
            ..options(jobs)
        };
        let applied = f.restore(&b, &d, &y, o);
        assert_eq!(applied.threads, 1);
        assert!(applied.metadata_known);
        assert_eq!(applied.ledger, s.ledger);
        let verified = verify(&f.base, &f.patch, &options(jobs)).unwrap();
        assert!(verified.metadata_known);
        assert_eq!(verified.ledger, s.ledger);
        let mut report = inspect(&f.patch).unwrap();
        if !report.metadata_known {
            assert_eq!(report.ledger.total(), s.patch_bytes);
            report = inspect_metadata(&f.patch, 96).unwrap();
        }
        assert!(report.metadata_known);
        assert_eq!(report.ledger, s.ledger);
    }
    let names = f.names();
    for out in [&f.base, &f.out] {
        assert!(matches!(
            diff(&f.base, &f.out, out, &DiffOptions::default()),
            Err(GdeltaError::Alias)
        ));
        assert_eq!(fs::read(&f.base).unwrap(), b);
        assert_eq!(fs::read(&f.out).unwrap(), y);
        assert_eq!(f.names(), names);
    }
}

#[test]
fn awq_and_rank4_deterministic_diff_and_tight_apply() {
    for rank in [0, 4, 8] {
        check_fit(rank);
    }
}

type TensorEntry<'a> = (&'a [u8], &'a [u64], u32, Vec<u8>);

fn build_gguf_v3(tensors: &[TensorEntry<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    let mut body = Vec::new();
    for (name, dims, ty, raw) in tensors {
        let off = body.len() as u64;
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        body.extend_from_slice(raw);
        let padded = body.len().next_multiple_of(32);
        body.resize(padded, 0);
    }
    let header_end = out.len().next_multiple_of(32);
    out.resize(header_end, 0);
    out.extend_from_slice(&body);
    out
}

fn encode_q4_0(vals: &[i8]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity(vals.len() / 32 * 18);
    for base in (0..vals.len()).step_by(32) {
        let blk = &vals[base..base + 32];
        out.extend_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
        for i in 0..16 {
            let lo = (blk[i].clamp(-8, 7) + 8) as u8;
            let hi = (blk[i + 16].clamp(-8, 7) + 8) as u8;
            out.push(lo | (hi << 4));
        }
    }
    out
}

fn encode_q8_0(vals: &[i8]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity(vals.len() / 32 * 34);
    for base in (0..vals.len()).step_by(32) {
        out.extend_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
        for &v in &vals[base..base + 32] {
            out.push(v as u8);
        }
    }
    out
}

#[test]
fn cross_name_alias_competes_with_mismatched_same_name_quant() {
    let f = Files::new();
    const N: usize = 256 * 32;
    let mut rng = Rng(0x5157_4150);
    let base_vals: Vec<i8> = (0..N).map(|_| rng.centered(7) as i8).collect();
    // Perturb Q4_0 same-name base slightly vs exact Q8_0 output.weight.
    let q4_vals: Vec<i8> = base_vals
        .iter()
        .map(|&v| (v as i32 + rng.centered(2)).clamp(-8, 7) as i8)
        .collect();
    let q8_exact = encode_q8_0(&base_vals);
    let q4_base = encode_q4_0(&q4_vals);

    // Case 1: Byte-identical cross-name alias (awq_imat untied->tied pattern).
    let base_bytes = build_gguf_v3(&[
        (b"token_embd.weight", &[256, 32], 2, q4_base.clone()),
        (b"output.weight", &[256, 32], 8, q8_exact.clone()),
    ]);
    let target_exact = build_gguf_v3(&[(b"token_embd.weight", &[256, 32], 8, q8_exact.clone())]);
    fs::write(&f.base, &base_bytes).unwrap();
    fs::write(&f.out, &target_exact).unwrap();

    let s1 = diff(
        &f.base,
        &f.out,
        &f.patch,
        &DiffOptions {
            threads: 1,
            guard: GuardMode::Off,
            ..Default::default()
        },
    )
    .unwrap();
    let p1 = fs::read(&f.patch).unwrap();
    let s4 = diff(
        &f.base,
        &f.out,
        &f.patch,
        &DiffOptions {
            threads: 4,
            guard: GuardMode::Off,
            ..Default::default()
        },
    )
    .unwrap();
    let p4 = fs::read(&f.patch).unwrap();
    assert_eq!(p1, p4);
    assert_eq!(s1.records[wire::COPY as usize], 1);
    assert_eq!(s1.records[wire::QUANT as usize], 0);
    f.restore(
        &base_bytes,
        &p1,
        &target_exact,
        ApplyOptions {
            expected_target_sha256: Some(sha256(&target_exact)),
            ..options(4)
        },
    );

    let s_no_alias = diff(
        &f.base,
        &f.out,
        &f.patch,
        &DiffOptions {
            threads: 4,
            guard: GuardMode::Off,
            flags: AblationFlags {
                no_alias: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(s_no_alias.records[wire::QUANT as usize], 1);
    assert!(s1.patch_bytes * 10 < s_no_alias.patch_bytes);
    assert_eq!(s4.patch_bytes, s1.patch_bytes);

    // Case 2: Slightly perturbed target (non-exact alias still beats mismatched same-name).
    let perturbed: Vec<i8> = base_vals
        .iter()
        .enumerate()
        .map(|(i, &v)| if i % 16 == 0 { v.saturating_add(1) } else { v })
        .collect();
    let target_near =
        build_gguf_v3(&[(b"token_embd.weight", &[256, 32], 8, encode_q8_0(&perturbed))]);
    fs::write(&f.out, &target_near).unwrap();
    let near_on = diff(
        &f.base,
        &f.out,
        &f.patch,
        &DiffOptions {
            threads: 4,
            guard: GuardMode::Off,
            ..Default::default()
        },
    )
    .unwrap();
    let near_patch = fs::read(&f.patch).unwrap();
    let near_off = diff(
        &f.base,
        &f.out,
        &f.patch,
        &DiffOptions {
            threads: 4,
            guard: GuardMode::Off,
            flags: AblationFlags {
                no_alias: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(near_on.patch_bytes < near_off.patch_bytes);
    f.restore(
        &base_bytes,
        &near_patch,
        &target_near,
        ApplyOptions {
            expected_target_sha256: Some(sha256(&target_near)),
            ..options(4)
        },
    );

    // Case 3: Correlated alias is noisier than same-name Q4_0 -> never regresses vs same-name.
    let noisy_alias: Vec<i8> = base_vals
        .iter()
        .map(|&v| (v as i32 + rng.centered(2)).clamp(-127, 127) as i8)
        .collect();
    let base_clean_q4 = build_gguf_v3(&[
        (b"token_embd.weight", &[256, 32], 2, encode_q4_0(&base_vals)),
        (b"output.weight", &[256, 32], 8, encode_q8_0(&noisy_alias)),
    ]);
    fs::write(&f.base, &base_clean_q4).unwrap();
    fs::write(&f.out, &target_exact).unwrap();
    let cmp_on = diff(
        &f.base,
        &f.out,
        &f.patch,
        &DiffOptions {
            threads: 4,
            guard: GuardMode::Off,
            ..Default::default()
        },
    )
    .unwrap();
    let cmp_patch = fs::read(&f.patch).unwrap();
    let cmp_off = diff(
        &f.base,
        &f.out,
        &f.patch,
        &DiffOptions {
            threads: 4,
            guard: GuardMode::Off,
            flags: AblationFlags {
                no_alias: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(cmp_on.patch_bytes <= cmp_off.patch_bytes);
    f.restore(
        &base_clean_q4,
        &cmp_patch,
        &target_exact,
        ApplyOptions {
            expected_target_sha256: Some(sha256(&target_exact)),
            ..options(4)
        },
    );
}
