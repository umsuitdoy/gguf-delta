//! Runtime feature dispatch for strict numerical loops, x86-64 only.
//! No globally raised ISA requirement, no changed floating-point expression,
//! and no unchecked input access. Baseline kernels remain the implementation
//! on unsupported CPUs and all other architectures.

use crate::{quant::Fit, tile_kernel::Scratch};
use std::is_x86_feature_detected;

// rustc may use every feature implied by a target_feature, even when the
// input is a VM that exposes independently masked CPUID feature bits.
// SSE2 and earlier are part of the supported x86_64 baseline.
macro_rules! sse41_chain {
    ($has:ident) => {
        $has!("sse4.1") && $has!("ssse3") && $has!("sse3")
    };
}
macro_rules! avx_chain {
    ($has:ident) => {
        $has!("avx") && $has!("sse4.2") && sse41_chain!($has)
    };
}

#[inline]
pub(crate) fn has_sse41_kernels() -> bool {
    sse41_chain!(is_x86_feature_detected)
}

#[inline]
fn has_avx_kernels() -> bool {
    avx_chain!(is_x86_feature_detected)
}

#[inline]
pub(crate) fn coords(work: &mut Scratch, n: usize, rm: u8, max: u8) -> bool {
    if has_avx512_coords() {
        // SAFETY: all required features have passed OS-aware runtime detection.
        unsafe { coords_avx512(work, n, rm, max) };
        return true;
    }
    if has_avx2_coords() {
        // SAFETY: AVX2 and every compiler-implied extension are checked.
        unsafe { coords_avx2(work, n, rm, max) };
        return true;
    }
    if !has_sse41_kernels() {
        return false;
    }
    // SAFETY: every instruction in this target-feature function is supported
    // by the executing CPU, guarded by the checked runtime feature.
    unsafe { coords_sse41(work, n, rm, max) };
    true
}

#[target_feature(enable = "sse4.1")]
fn coords_sse41(work: &mut Scratch, n: usize, rm: u8, max: u8) {
    work.coords_core(n, rm, max);
}

#[inline]
pub(crate) fn has_avx512_coords() -> bool {
    // rustc implies these lower features from avx512f/dq. Check all
    // features above the normal x86_64 target baseline as well, so even
    // a VM with independently masked CPUID flags takes the old fallback.
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("f16c")
        && std::is_x86_feature_detected!("fma")
        && has_avx2_coords()
}

#[inline]
pub(crate) fn has_avx2_coords() -> bool {
    // rustc +avx2 on stock Linux/MSVC x86_64 implies these extensions.
    // Unlike AVX512, this leaf does not need F16C or FMA.
    std::is_x86_feature_detected!("avx2") && has_avx_kernels()
}

#[cfg(test)]
#[inline]
pub(crate) fn coords_avx2_test(work: &mut Scratch, n: usize, rm: u8, max: u8) {
    assert!(has_avx2_coords());
    unsafe { coords_avx2(work, n, rm, max) };
}

#[inline]
#[target_feature(enable = "avx2")]
fn low_bytes4(x: __m128i) -> [u8; 4] {
    // Four i32 entries -> their low bytes. All legitimate centers/context
    // fit in one u8; signed -1 gives 0xff. A NaN conversion's sentinel
    // INT32_MIN has low byte zero, as does the old Rust NaN-to-u8 cast.
    let order = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    _mm_cvtsi128_si32(_mm_shuffle_epi8(x, order)).to_le_bytes()
}

#[inline]
#[target_feature(enable = "avx2")]
fn duplicated_lane_bytes(x: __m256i) -> [u8; 4] {
    // Each f64 comparison produces a 64-bit mask, i.e. two identical
    // i32 lanes. Count in i32 duplicates, then collect one copy per lane.
    let order = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
    low_bytes4(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
        x, order,
    )))
}

#[target_feature(enable = "avx2")]
fn coords_avx2(work: &mut Scratch, n: usize, rm: u8, max: u8) {
    work.coords_grouped(n, rm, max, |x, st, at, rm, max, scale, h, s, c| {
        // SAFETY: the outer target-feature leaf is runtime-guarded;
        // all inputs are disjoint 16-lane groups, offsets 0,4,8,12
        // permit full unaligned four-double loads within their arrays.
        unsafe {
            let zero = _mm256_setzero_pd();
            let high = _mm256_set1_pd(f64::from(max));
            let bias = _mm256_set1_pd(at);
            let step = _mm256_set1_pd(st);
            let one = _mm256_set1_epi32(1);
            let fone = _mm256_set1_pd(1.0);
            let context_base = if rm & 1 == 0 {
                scale
            } else if rm & 4 != 0 {
                9 * scale
            } else {
                5 * scale
            };
            let init = _mm256_set1_epi32(i32::from(context_base));
            for i in [0, 4, 8, 12] {
                // Preserve order of separate f64 subtraction and division.
                // Clamp order returns the same u on equality / NaN.
                let u = _mm256_div_pd(
                    _mm256_sub_pd(_mm256_loadu_pd(x.as_ptr().add(i)), bias),
                    step,
                );
                let v = _mm256_min_pd(high, _mm256_max_pd(zero, u));
                let center = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT }>(v);
                h[i..i + 4].copy_from_slice(&low_bytes4(_mm256_cvttpd_epi32(center)));
                if rm & 1 == 0 {
                    s[i..i + 4].fill(1);
                    c[i..i + 4].fill(scale);
                    continue;
                }
                let phi = _mm256_sub_pd(v, center);
                let neg = _mm256_castpd_si256(_mm256_cmp_pd::<{ _CMP_LT_OQ }>(phi, zero));
                // OR of comparison mask (-1 or 0) and +1 gives -1 or +1.
                let signs = duplicated_lane_bytes(_mm256_or_si256(neg, one));
                for j in 0..4 {
                    s[i + j] = signs[j] as i8;
                }
                let clip = _mm256_cmp_pd::<{ _CMP_NEQ_UQ }>(u, v);
                let y = _mm256_add_pd(
                    _mm256_andnot_pd(_mm256_set1_pd(-0.0), phi),
                    _mm256_and_pd(clip, fone),
                );
                let mut cnt = init;
                macro_rules! count {
                    ($v:literal,$cmp:ident) => {{
                        let hit =
                            _mm256_castpd_si256(_mm256_cmp_pd::<{ $cmp }>(y, _mm256_set1_pd($v)));
                        // A true comparison is -1 in each duplicated i32
                        // lane. Subtracting it increments the integer count.
                        cnt = _mm256_sub_epi32(cnt, hit);
                    }};
                }
                count!(0.20, _CMP_GE_OQ);
                count!(0.35, _CMP_GE_OQ);
                count!(0.45, _CMP_GE_OQ);
                count!(0.50, _CMP_GT_OQ);
                if rm & 4 != 0 {
                    count!(0.10, _CMP_GE_OQ);
                    count!(0.28, _CMP_GE_OQ);
                    count!(0.40, _CMP_GE_OQ);
                    count!(0.48, _CMP_GE_OQ);
                }
                c[i..i + 4].copy_from_slice(&duplicated_lane_bytes(cnt));
            }
        }
    });
}

// Precise kernel-gate CPU clock, Linux x86_64 test only; no production dependency.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn kernel_cpu_time() -> f64 {
    #[repr(C)]
    struct Timespec {
        sec: i64,
        nsec: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: i32, value: *mut Timespec) -> i32;
    }
    let mut t = Timespec { sec: 0, nsec: 0 };
    assert_eq!(unsafe { clock_gettime(3, &mut t) }, 0);
    t.sec as f64 + t.nsec as f64 * 1e-9
}

#[cfg(test)]
#[inline]
pub(crate) fn coords_sse_test(work: &mut Scratch, n: usize, rm: u8, max: u8) {
    assert!(has_sse41_kernels());
    unsafe { coords_sse41(work, n, rm, max) };
}
#[cfg(test)]
#[inline]
pub(crate) fn coords_wide_test(work: &mut Scratch, n: usize, rm: u8, max: u8) {
    assert!(has_avx512_coords());
    unsafe { coords_avx512(work, n, rm, max) };
}

#[target_feature(enable = "avx512f,avx512dq")]
fn coords_avx512(work: &mut Scratch, n: usize, rm: u8, max: u8) {
    use std::arch::x86_64::*;
    work.coords_grouped(n, rm, max, |x, st, at, rm, max, scale, h, s, c| {
        // SAFETY: feature-checked outer leaf. All references have length 16;
        // i=0,8 and loadu_pd accesses exactly eight in-bounds f64 values.
        unsafe {
            let zero = _mm512_setzero_pd();
            let low = zero;
            let high = _mm512_set1_pd(f64::from(max));
            let bias = _mm512_set1_pd(at);
            let step = _mm512_set1_pd(st);
            let one = _mm512_set1_epi64(1);
            let fone = _mm512_set1_pd(1.0);
            let context = u8::from(rm & 1 != 0) * if rm & 4 != 0 { 9 } else { 5 };
            let base = if rm & 1 == 0 { scale } else { context * scale };
            let init = _mm512_set1_epi64(i64::from(base));
            for i in [0, 8] {
                // Clamp operand order preserves u's sign of zero and NaN.
                // These are the original separate binary64 subtraction/division.
                let u = _mm512_div_pd(
                    _mm512_sub_pd(_mm512_loadu_pd(x.as_ptr().add(i)), bias),
                    step,
                );
                let v = _mm512_min_pd(high, _mm512_max_pd(low, u));
                let center = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT }>(v);
                // The center is an exactly representable byte in-domain.
                // A NaN is only possible for arbitrary test inputs; hardware
                // indefinite integer has low byte zero, like Rust's NaN cast.
                let hh = _mm512_cvtepi64_epi8(_mm512_cvttpd_epi64(center));
                h[i..i + 8].copy_from_slice(&_mm_cvtsi128_si64(hh).to_le_bytes());
                if rm & 1 == 0 {
                    s[i..i + 8].fill(1);
                    c[i..i + 8].fill(scale);
                    continue;
                }
                let phi = _mm512_sub_pd(v, center);
                let neg = _mm512_cmp_pd_mask::<{ _CMP_LT_OQ }>(phi, zero);
                let ss = _mm512_cvtepi64_epi8(_mm512_mask_sub_epi64(
                    one,
                    neg,
                    one,
                    _mm512_set1_epi64(2),
                ));
                let signs = _mm_cvtsi128_si64(ss).to_le_bytes();
                for j in 0..8 {
                    s[i + j] = signs[j] as i8;
                }
                let clip = _mm512_cmp_pd_mask::<{ _CMP_NEQ_UQ }>(u, v);
                let abs_phi = _mm512_andnot_pd(_mm512_set1_pd(-0.0), phi);
                let y = _mm512_add_pd(abs_phi, _mm512_maskz_mov_pd(clip, fone));
                let mut cnt = init;
                macro_rules! count {
                    ($v:literal,$cmp:ident) => {{
                        let hit = _mm512_cmp_pd_mask::<{ $cmp }>(y, _mm512_set1_pd($v));
                        cnt = _mm512_mask_add_epi64(cnt, hit, cnt, one);
                    }};
                }
                count!(0.20, _CMP_GE_OQ);
                count!(0.35, _CMP_GE_OQ);
                count!(0.45, _CMP_GE_OQ);
                count!(0.50, _CMP_GT_OQ);
                if rm & 4 != 0 {
                    count!(0.10, _CMP_GE_OQ);
                    count!(0.28, _CMP_GE_OQ);
                    count!(0.40, _CMP_GE_OQ);
                    count!(0.48, _CMP_GE_OQ);
                }
                let cc = _mm512_cvtepi64_epi8(cnt);
                c[i..i + 8].copy_from_slice(&_mm_cvtsi128_si64(cc).to_le_bytes());
            }
        }
    });
}

#[inline]
pub(crate) fn fit_q6(pred: &[f64]) -> Option<Fit> {
    if pred.len() == 256 && has_avx512_coords() {
        // SAFETY: same complete runtime guard as the rank-coordinate leaf.
        return Some(unsafe { fit_q6_avx512(pred.try_into().unwrap()) });
    }
    if pred.len() == 256 && has_avx2_coords() {
        // SAFETY: same complete guard as the AVX2 rank-coordinate leaf.
        return Some(unsafe { fit_q6_avx2(pred.try_into().unwrap()) });
    }
    if !has_sse41_kernels() {
        return None;
    }
    // SAFETY: the wrapper above checked SSE4.1 before invoking the kernel.
    Some(unsafe { fit_q6_sse41(pred) })
}

#[target_feature(enable = "sse4.1")]
fn fit_q6_sse41(pred: &[f64]) -> Fit {
    Fit::new_core(14, pred)
}

#[cfg(test)]
pub(crate) fn fit_q6_sse_test(pred: &[f64]) -> Fit {
    assert!(has_sse41_kernels());
    unsafe { fit_q6_sse41(pred) }
}
#[cfg(test)]
pub(crate) fn fit_q6_wide_test(pred: &[f64; 256]) -> Fit {
    assert!(has_avx512_coords());
    unsafe { fit_q6_avx512(pred) }
}

use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn sanitize_q6(v: __m512d) -> __m512d {
    let magnitude = _mm512_and_si512(_mm512_castpd_si512(v), _mm512_set1_epi64(i64::MAX));
    let finite = _mm512_cmp_epu64_mask::<{ _MM_CMPINT_LT }>(
        magnitude,
        _mm512_set1_epi64(0x7ff0000000000000),
    );
    let nonzero = _mm512_cmpneq_epi64_mask(magnitude, _mm512_setzero_si512());
    let clean = _mm512_maskz_mov_pd(finite & nonzero, v);
    const BOUND: f64 = (1u64 << 60) as f64;
    _mm512_min_pd(
        _mm512_set1_pd(BOUND),
        _mm512_max_pd(_mm512_set1_pd(-BOUND), clean),
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn peak_q6(v0: __m512d, v1: __m512d) -> f64 {
    // Only sanitized finite input. Absolute +0 is canonical: selecting a
    // maximum magnitude may use any exact max tree. Select the *first*
    // matching original lane in memory order to preserve its sign.
    let a0 = _mm512_andnot_pd(_mm512_set1_pd(-0.0), v0);
    let a1 = _mm512_andnot_pd(_mm512_set1_pd(-0.0), v1);
    let abs_peak = _mm512_set1_pd(_mm512_reduce_max_pd(_mm512_max_pd(a0, a1)));
    let m0 = _mm512_cmp_pd_mask::<{ _CMP_EQ_OQ }>(a0, abs_peak);
    let picked = if m0 != 0 {
        _mm512_maskz_compress_pd(m0, v0)
    } else {
        let m1 = _mm512_cmp_pd_mask::<{ _CMP_EQ_OQ }>(a1, abs_peak);
        _mm512_maskz_compress_pd(m1, v1)
    };
    _mm_cvtsd_f64(_mm512_castpd512_pd128(picked))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn sum8_q6(v: __m512d) -> f64 {
    let lo = _mm512_castpd512_pd256(v);
    let hi = _mm512_extractf64x4_pd::<1>(v);
    // hadd gives [a0+a1,a4+a5,a2+a3,a6+a7] in this order.
    // The next add combines (a0+a1)+(a2+a3) and (a4+a5)+(a6+a7).
    // The final add is the precise adjacent-pair sum8 tree, not a
    // floating horizontal reassociation or a cross-half-first reduction.
    let pairs = _mm256_hadd_pd(lo, hi);
    let four = _mm_add_pd(
        _mm256_castpd256_pd128(pairs),
        _mm256_extractf128_pd::<1>(pairs),
    );
    _mm_cvtsd_f64(_mm_add_sd(four, _mm_unpackhi_pd(four, four)))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn q6_group_products(v: __m512d, d: __m512d, floor: __m512d) -> (__m512d, __m512d) {
    let limit = _mm512_min_pd(
        _mm512_set1_pd(31.0),
        _mm512_max_pd(_mm512_set1_pd(-32.0), _mm512_div_pd(v, d)),
    );
    let rounded = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT }>(limit);
    // Preserve the baseline integer round-trip and its canonical zero.
    let q = _mm512_cvtepi64_pd(_mm512_cvttpd_epi64(rounded));
    let weight = _mm512_max_pd(floor, _mm512_andnot_pd(_mm512_set1_pd(-0.0), v));
    let wq = _mm512_mul_pd(weight, q);
    (_mm512_mul_pd(wq, v), _mm512_mul_pd(wq, q))
}

#[target_feature(enable = "avx512f,avx512dq")]
fn fit_q6_avx512(pred: &[f64; 256]) -> Fit {
    let mut s = [0.0; 16];
    for (entry, group) in s.iter_mut().zip(pred.as_chunks::<16>().0) {
        // SAFETY: 16-element group ensures both 8-double unaligned loads are in bounds.
        let (x0, x1) = unsafe {
            (
                sanitize_q6(_mm512_loadu_pd(group.as_ptr())),
                sanitize_q6(_mm512_loadu_pd(group.as_ptr().add(8))),
            )
        };
        let p = peak_q6(x0, x1);
        let d = p / -32.0;
        if d == 0.0 {
            // Exactly the original zero-denominator ratio, including d
            // underflow for subnormal sanitized inputs: all q=0, final +0.
            continue;
        }
        let floor = _mm512_set1_pd(p.abs() / 16.0);
        let denom = _mm512_set1_pd(d);
        let (a0, b0) = q6_group_products(x0, denom, floor);
        let (a1, b1) = q6_group_products(x1, denom, floor);
        *entry = crate::numeric::ratio(sum8_q6(a0) + sum8_q6(a1), sum8_q6(b0) + sum8_q6(b1));
    }
    Fit::from_q6_scales(s)
}

#[cfg(test)]
pub(crate) fn fit_q6_avx2_test(pred: &[f64; 256]) -> Fit {
    assert!(has_avx2_coords());
    unsafe { fit_q6_avx2(pred) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn sanitize_q6_avx2(v: __m256d) -> __m256d {
    let mag = _mm256_and_si256(_mm256_castpd_si256(v), _mm256_set1_epi64x(i64::MAX));
    // Magnitude bit patterns are all nonnegative signed i64: a signed
    // comparison is the same as unsigned. Classify *all* input lanes.
    let finite = _mm256_cmpgt_epi64(_mm256_set1_epi64x(0x7ff0000000000000), mag);
    let nz = _mm256_cmpgt_epi64(mag, _mm256_setzero_si256());
    let clean = _mm256_and_pd(_mm256_castsi256_pd(_mm256_and_si256(finite, nz)), v);
    const BOUND: f64 = (1u64 << 60) as f64;
    _mm256_min_pd(
        _mm256_set1_pd(BOUND),
        _mm256_max_pd(_mm256_set1_pd(-BOUND), clean),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn peak_q6_avx2(group: &[f64; 16], x0: __m256d, x1: __m256d, x2: __m256d, x3: __m256d) -> f64 {
    let sign = _mm256_set1_pd(-0.0);
    let a0 = _mm256_andnot_pd(sign, x0);
    let a1 = _mm256_andnot_pd(sign, x1);
    let a2 = _mm256_andnot_pd(sign, x2);
    let a3 = _mm256_andnot_pd(sign, x3);
    // Associative selection of nonnegative finite magnitudes, not a
    // floating sum or a signed max with ambiguous tie-breaking.
    let max4 = _mm256_max_pd(_mm256_max_pd(a0, a1), _mm256_max_pd(a2, a3));
    let max2 = _mm_max_pd(
        _mm256_castpd256_pd128(max4),
        _mm256_extractf128_pd::<1>(max4),
    );
    let m = _mm_cvtsd_f64(_mm_max_sd(max2, _mm_unpackhi_pd(max2, max2)));
    if m == 0.0 {
        // Every sanitized value is canonical +0.
        return 0.0;
    }
    let p = _mm256_set1_pd(m);
    let mask = (_mm256_movemask_pd(_mm256_cmp_pd::<{ _CMP_EQ_OQ }>(a0, p)) as u32)
        | ((_mm256_movemask_pd(_mm256_cmp_pd::<{ _CMP_EQ_OQ }>(a1, p)) as u32) << 4)
        | ((_mm256_movemask_pd(_mm256_cmp_pd::<{ _CMP_EQ_OQ }>(a2, p)) as u32) << 8)
        | ((_mm256_movemask_pd(_mm256_cmp_pd::<{ _CMP_EQ_OQ }>(a3, p)) as u32) << 12);
    // At least one match. The earliest matching sanitized nonzero value
    // came from a finite nonzero raw value whose sign sanitation retains,
    // even if its magnitude was clipped. Match *sanitized* magnitudes.
    m.copysign(group[mask.trailing_zeros() as usize])
}

#[inline]
#[target_feature(enable = "avx2")]
fn sum8_q6_avx2(lo: __m256d, hi: __m256d) -> f64 {
    // Exact frozen adjacent-pair sum8 tree for 4 + 4 inputs.
    let pairs = _mm256_hadd_pd(lo, hi);
    let four = _mm_add_pd(
        _mm256_castpd256_pd128(pairs),
        _mm256_extractf128_pd::<1>(pairs),
    );
    _mm_cvtsd_f64(_mm_add_sd(four, _mm_unpackhi_pd(four, four)))
}

#[inline]
#[target_feature(enable = "avx2")]
fn q6_group_products_avx2(v: __m256d, d: __m256d, floor: __m256d) -> (__m256d, __m256d) {
    let limit = _mm256_min_pd(
        _mm256_set1_pd(31.0),
        _mm256_max_pd(_mm256_set1_pd(-32.0), _mm256_div_pd(v, d)),
    );
    let rounded = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT }>(limit);
    let q = _mm256_cvtepi32_pd(_mm256_cvttpd_epi32(rounded));
    let wq = _mm256_mul_pd(
        _mm256_max_pd(floor, _mm256_andnot_pd(_mm256_set1_pd(-0.0), v)),
        q,
    );
    (_mm256_mul_pd(wq, v), _mm256_mul_pd(wq, q))
}

#[target_feature(enable = "avx2")]
fn fit_q6_avx2(pred: &[f64; 256]) -> Fit {
    let mut s = [0.0; 16];
    for (entry, group) in s.iter_mut().zip(pred.as_chunks::<16>().0) {
        // SAFETY: four complete 4-lane unaligned loads within a
        // 16-element array; target feature checked at callers.
        let (x0, x1, x2, x3) = unsafe {
            let p = group.as_ptr();
            (
                sanitize_q6_avx2(_mm256_loadu_pd(p)),
                sanitize_q6_avx2(_mm256_loadu_pd(p.add(4))),
                sanitize_q6_avx2(_mm256_loadu_pd(p.add(8))),
                sanitize_q6_avx2(_mm256_loadu_pd(p.add(12))),
            )
        };
        let p = peak_q6_avx2(group, x0, x1, x2, x3);
        let d = p / -32.0;
        if d == 0.0 {
            // As in the old ratio, all codes/denominator are zero.
            continue;
        }
        let floor = _mm256_set1_pd(p.abs() / 16.0);
        let denom = _mm256_set1_pd(d);
        let (a0, b0) = q6_group_products_avx2(x0, denom, floor);
        let (a1, b1) = q6_group_products_avx2(x1, denom, floor);
        let sa0 = sum8_q6_avx2(a0, a1);
        let sb0 = sum8_q6_avx2(b0, b1);
        let (a2, b2) = q6_group_products_avx2(x2, denom, floor);
        let (a3, b3) = q6_group_products_avx2(x3, denom, floor);
        // sum16 order: low adjacent-pair sum8 plus high adjacent-pair sum8.
        *entry = crate::numeric::ratio(sa0 + sum8_q6_avx2(a2, a3), sb0 + sum8_q6_avx2(b2, b3));
    }
    Fit::from_q6_scales(s)
}

#[inline]
pub(crate) fn subscales_q6(fit: &Fit, true_h: Option<&[u8]>, q: &mut [u8]) -> bool {
    if !has_sse41_kernels() {
        return false;
    }
    // SAFETY: the wrapper above checked SSE4.1 before invoking the kernel.
    unsafe { subscales_q6_sse41(fit, true_h, q) };
    true
}

#[target_feature(enable = "sse4.1")]
fn subscales_q6_sse41(fit: &Fit, true_h: Option<&[u8]>, q: &mut [u8]) {
    fit.subscales_core(14, true_h, q);
}

// Full-rank low-rank sketch projections have 20 independent accumulation
// lanes. Give the existing strict fixed-size loop AVX-width registers only
// on CPUs where OS and hardware support the instruction set.
#[inline]
pub(crate) fn project_ell20<const TRANSPOSE: bool>(
    delta: &[f64],
    width: usize,
    q: &mut [f64],
    z: &mut [f64],
) -> bool {
    if !has_avx_kernels() {
        return false;
    }
    // SAFETY: AVX runtime detection above includes operating-system vector
    // state support. The kernel uses the same checked safe-array operations.
    unsafe { project_ell20_avx::<TRANSPOSE>(delta, width, q, z) };
    true
}

#[target_feature(enable = "avx")]
fn project_ell20_avx<const TRANSPOSE: bool>(
    delta: &[f64],
    width: usize,
    q: &mut [f64],
    z: &mut [f64],
) {
    crate::weight_fit::project_fixed::<TRANSPOSE, 20>(delta, width, q, z);
}

// K-affine groups differ from Q6: finite extrema (not a signed first
// magnitude peak), and five weighted moments, each with its exact sum32 tree.
pub(crate) fn fit_k_cells(t: u8, pred: &[f64]) -> Option<Fit> {
    if !matches!(t, 12 | 13) || !has_avx2_coords() {
        return None;
    }
    let pred: &[f64; 256] = pred.try_into().ok()?;
    // SAFETY: complete runtime feature guard and shape above.
    Some(unsafe { fit_k_cells_avx2(t, pred) })
}

#[cfg(test)]
pub(crate) fn fit_k_cells_test(t: u8, pred: &[f64; 256]) -> Fit {
    assert!(matches!(t, 12 | 13) && has_avx2_coords());
    unsafe { fit_k_cells_avx2(t, pred) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn cell_codes(v: __m256d, m0: __m256d, s0: __m256d, levels: __m256d) -> __m256d {
    let u = _mm256_div_pd(_mm256_add_pd(v, m0), s0);
    let clipped = _mm256_min_pd(levels, _mm256_max_pd(_mm256_setzero_pd(), u));
    let q = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT }>(clipped);
    // Inputs/denominator proved finite and clipped in [0,31].
    // Preserve baseline integer round-trip (including its positive zero).
    _mm256_cvtepi32_pd(_mm256_cvttpd_epi32(q))
}

#[inline]
#[target_feature(enable = "avx2")]
fn sum32_partials(a: &[f64; 4]) -> f64 {
    // Four adjacent 8-weight trees; the exact top two levels of sum32.
    (a[0] + a[1]) + (a[2] + a[3])
}

#[inline]
#[target_feature(enable = "avx2")]
fn cells_group_avx2(group: &[f64; 32], levels: f64) -> (f64, f64) {
    let zero = _mm256_setzero_pd();
    let mut xs = [zero; 8];
    let mut lows = zero;
    let mut highs = zero;
    for (dst, raw) in xs.iter_mut().zip(group.as_chunks::<4>().0) {
        // SAFETY: raw is exactly four f64 values.
        let v = sanitize_q6_avx2(unsafe { _mm256_loadu_pd(raw.as_ptr()) });
        *dst = v;
        lows = _mm256_min_pd(lows, v);
        highs = _mm256_max_pd(highs, v);
    }
    // Sanitization removes NaNs and canonicalizes all zeros. All extrema
    // compare equal bitwise when they tie, regardless of lane/tree order.
    let lo2 = _mm_min_pd(
        _mm256_castpd256_pd128(lows),
        _mm256_extractf128_pd::<1>(lows),
    );
    let hi2 = _mm_max_pd(
        _mm256_castpd256_pd128(highs),
        _mm256_extractf128_pd::<1>(highs),
    );
    let lo = _mm_cvtsd_f64(_mm_min_sd(lo2, _mm_unpackhi_pd(lo2, lo2)));
    let hi = _mm_cvtsd_f64(_mm_max_sd(hi2, _mm_unpackhi_pd(hi2, hi2)));
    let s0 = (hi - lo) / levels;
    let m0 = -lo;
    if s0 == 0.0 {
        // All q, wq and wqq are zero under ratio's zero-denominator rule;
        // den and the strictly compared acceptance threshold are both zero,
        // so the original always returns exactly s0,m0 (including -0).
        return (s0, m0);
    }
    let floor = _mm256_set1_pd((-lo).max(hi) / 16.0);
    let denom = _mm256_set1_pd(s0);
    let offset = _mm256_set1_pd(m0);
    let limit = _mm256_set1_pd(levels);
    let sign = _mm256_set1_pd(-0.0);
    let mut w = [0.0; 4];
    let mut wq = [0.0; 4];
    let mut wx = [0.0; 4];
    let mut wqq = [0.0; 4];
    let mut wxq = [0.0; 4];
    for (i, xy) in xs.as_chunks::<2>().0.iter().enumerate() {
        let [a, b] = *xy;
        let qa = cell_codes(a, offset, denom, limit);
        let qb = cell_codes(b, offset, denom, limit);
        let wa = _mm256_max_pd(floor, _mm256_andnot_pd(sign, a));
        let wb = _mm256_max_pd(floor, _mm256_andnot_pd(sign, b));
        let wqa = _mm256_mul_pd(wa, qa);
        let wqb = _mm256_mul_pd(wb, qb);
        // Preserve w*q before its two products, not algebraically changed
        // w*(q*q) or w*(x*q); preserve all adjacent-pair reduction levels.
        w[i] = sum8_q6_avx2(wa, wb);
        wq[i] = sum8_q6_avx2(wqa, wqb);
        wx[i] = sum8_q6_avx2(_mm256_mul_pd(wa, a), _mm256_mul_pd(wb, b));
        wqq[i] = sum8_q6_avx2(_mm256_mul_pd(wqa, qa), _mm256_mul_pd(wqb, qb));
        wxq[i] = sum8_q6_avx2(_mm256_mul_pd(wqa, a), _mm256_mul_pd(wqb, b));
    }
    crate::quant::finish_cells(
        s0,
        m0,
        sum32_partials(&w),
        sum32_partials(&wq),
        sum32_partials(&wx),
        sum32_partials(&wqq),
        sum32_partials(&wxq),
    )
}

#[target_feature(enable = "avx2")]
fn fit_k_cells_avx2(t: u8, pred: &[f64; 256]) -> Fit {
    let levels = if t == 12 { 15.0 } else { 31.0 };
    let mut s = [0.0; 16];
    let mut m = [0.0; 8];
    for (i, group) in pred.as_chunks::<32>().0.iter().enumerate() {
        (s[i], m[i]) = cells_group_avx2(group, levels);
    }
    Fit::from_k_cells(s, m)
}

#[cfg(test)]
mod dispatch_tests {
    #[test]
    fn independently_masked_low_features_force_fallback() {
        let names = ["sse3", "ssse3", "sse4.1", "sse4.2", "avx"];
        for mask in 0u32..32 {
            macro_rules! present {
                ($feature:literal) => {
                    mask & (1 << names.iter().position(|&n| n == $feature).unwrap()) != 0
                };
            }
            assert_eq!(sse41_chain!(present), mask & 0b00111 == 0b00111);
            assert_eq!(avx_chain!(present), mask == 0b11111);
        }
    }
}
