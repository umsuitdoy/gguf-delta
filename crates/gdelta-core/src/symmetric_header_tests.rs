//! Oracle: the original two-pass decoder, plus the independent target bytes.
use super::*;
use crate::{numeric::encode_zigmod, wire::Quant};

#[test]
fn signed_sanitized_peak_matches_full_fit() {
    let bound = (1_u64 << 60) as f64;
    for t in [2, 6, 8] {
        for (a, b) in [
            (3., -3.),
            (-3., 3.),
            (bound * 2., -bound * 4.),
            (-bound * 2., bound * 4.),
            (-0., 0.),
            (f64::NAN, f64::INFINITY),
            (f64::NEG_INFINITY, -0.),
            (f64::from_bits(1), -f64::from_bits(1)),
            (1.00048828125, -1.00048828125),
            (-1.00048828125, 1.00048828125),
        ] {
            for first in 0..31 {
                let mut x = [-0.0; 32];
                x[first] = a;
                x[first + 1] = b;
                assert_eq!(quant::symmetric_fit_half(t, &x), word(&Fit::new(t, &x).h));
            }
        }
    }
}

fn fixture(bt: u8, t: u8, wm: u8, rm: u8, width: usize, n: usize, stripe: usize, rank: usize) {
    let (bs, ts) = (spec(bt).unwrap(), spec(t).unwrap());
    let mut base = vec![0; n / bs.block * bs.stride];
    let mut target = vec![0; n / 32 * ts.stride];
    let mut seed = 11235813_u32;
    for byte in base.iter_mut().chain(target.iter_mut()) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        *byte = seed as u8;
    }
    // Include zero, negative zero, tiny, signed, largest finite, non-finite
    // physical half values. They are data, not predictor coefficients.
    let bits = [
        0x3481u16, 0x9323, 0, 0x8000, 0x03ff, 0x7bff, 0xfbff, 0x7c00, 0x7e67,
    ];
    for (idx, b) in base.chunks_exact_mut(bs.stride).enumerate() {
        let off = if bt == 14 { 208 } else { 0 };
        b[off..off + 2].copy_from_slice(&bits[idx % bits.len()].to_le_bytes());
    }
    for (idx, b) in target.chunks_exact_mut(ts.stride).enumerate() {
        b[..2].copy_from_slice(&bits[(idx * 5 + 1) % bits.len()].to_le_bytes());
    }
    let rows = n / width;
    let params = match wm {
        0 => 0,
        1 => 1,
        2 => rows + width,
        _ => rank * (rows + width),
    };
    let mut side = vec![];
    if wm == 3 {
        side.extend([0, 0x3c, rank as u8]);
    }
    for i in 0..params {
        side.extend([0x3c01u16, 0xb9ef, 0x1981][i % 3].to_le_bytes());
    }
    let blocks = n / 32;
    let mut rank_bytes = vec![0; n];
    let mut ctx = vec![0; n];
    let mut pred = vec![0; blocks * 2];
    prepare_ranks(
        bt,
        t,
        wm,
        rm,
        n,
        width,
        &base,
        &side,
        &target,
        &mut rank_bytes,
        &mut ctx,
        None,
        Some(&mut pred),
        None,
    )
    .unwrap();
    let mut planes = vec![0; blocks * 2];
    for (i, (h, p)) in target
        .chunks_exact(ts.stride)
        .zip(pred.as_chunks::<2>().0)
        .enumerate()
    {
        let d = encode_zigmod(key(word(h)), key(word(p)), u16::MAX).to_le_bytes();
        planes[i] = d[0];
        planes[i + blocks] = d[1];
    }
    let mut headers = vec![0; blocks * 2];
    let hm = [2, 6, 10][(usize::from(rm) + usize::from(bt)) % 3];
    head_predict(
        bt,
        t,
        wm,
        n,
        width,
        &base,
        &side,
        hm,
        &planes,
        &mut headers,
        &mut [],
        &mut [],
    )
    .unwrap();
    let rrows = check_rm(rm).unwrap();
    let mut body = vec![];
    if rm & 8 != 0 {
        rans::encode(&rank_bytes, &ctx, ts.k, rrows, stripe, &mut body).unwrap();
    } else {
        body = rank_bytes;
    }
    let mut lut = vec![0; if rm & 8 != 0 { rrows * 4096 } else { 0 }];
    let q = QuantView {
        q: Quant {
            bt,
            t,
            mode: wm,
            hm,
            rm,
            width: width as u32,
            ns: 0,
            nh: 0,
        },
        wm,
        n,
        blocks,
        rows,
        side: &side,
        h1: &[],
        h2: &[],
        ranks: &body,
    };
    let mut out = vec![0; target.len()];
    decode_tile(
        bt, t, wm, rm, n, width, &base, &side, &headers, &body, &mut lut, &mut out,
    )
    .unwrap();
    assert!(out == target);
    out.fill(127);
    decode_fitting_symmetric(&q, &base, &side, &planes, &body, &mut lut, &mut out).unwrap();
    assert!(
        out == target,
        "bt={bt}, t={t}, wm={wm}, rm={rm}, width={width}, rank={rank}, stripe={stripe}"
    );
    if rm & 8 != 0 || t != 8 {
        let mut invalid = body.clone();
        if rm & 8 != 0 {
            invalid.pop();
        } else {
            invalid[n - 1] = 255;
        }
        assert!(
            decode_fitting_symmetric(&q, &base, &side, &planes, &invalid, &mut lut, &mut out)
                .is_err()
        );
    }
    assert!(
        decode_fitting_symmetric(&q, &base, &side, &planes[1..], &body, &mut lut, &mut out)
            .is_err()
    );
}

#[test]
fn all_base_weight_and_rank_modes_match_two_pass() {
    for bt in [2, 3, 6, 7, 8, 12, 13, 14] {
        for t in [2, 6, 8] {
            for wm in 0..=3 {
                for rm in [0, 1, 2, 3, 5, 7, 8, 9, 10, 11, 13, 15] {
                    fixture(bt, t, wm, rm, 256, 512, 8192, 2);
                }
            }
        }
    }
}

#[test]
fn stripes_that_split_rows_and_all_w3_ranks() {
    // 8192 and 32768 both split a 768-weight row; short 96-weight rows
    // likewise check partial scratch chunks and a non-multiple final stripe.
    for stripe in [8192, 32768] {
        for rank in [1, 2, 4, 8, 16] {
            fixture(14, 6, 3, 15, 768, 768 * 45, stripe, rank);
        }
        fixture(3, 2, 2, 11, 96, 96 * 351, stripe, 1);
        fixture(8, 8, 1, 9, 32, 32 * 1031, stripe, 1);
    }
}
