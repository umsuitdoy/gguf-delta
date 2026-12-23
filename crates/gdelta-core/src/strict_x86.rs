//! Runtime feature dispatch for strict numerical loops, x86-64 only.
//! No globally raised ISA requirement, no changed floating-point expression,
//! and no unchecked input access. Baseline kernels remain the implementation
//! on unsupported CPUs and all other architectures.

use crate::{quant::Fit, tile_kernel::Scratch};

#[inline]
pub(crate) fn coords(work: &mut Scratch, n: usize, rm: u8, max: u8) -> bool {
    if has_avx512_coords() {
        // SAFETY: all required features have passed OS-aware runtime detection.
        unsafe { coords_avx512(work, n, rm, max) };
        return true;
    }
    if !std::is_x86_feature_detected!("sse4.1") {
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
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("avx")
        && std::is_x86_feature_detected!("f16c")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("sse4.2")
        && std::is_x86_feature_detected!("sse4.1")
        && std::is_x86_feature_detected!("ssse3")
        && std::is_x86_feature_detected!("sse3")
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
    assert!(std::is_x86_feature_detected!("sse4.1"));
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
    if !std::is_x86_feature_detected!("sse4.1") {
        return None;
    }
    // SAFETY: the wrapper above checked SSE4.1 before invoking the kernel.
    Some(unsafe { fit_q6_sse41(pred) })
}

#[target_feature(enable = "sse4.1")]
fn fit_q6_sse41(pred: &[f64]) -> Fit {
    Fit::new_core(14, pred)
}

#[inline]
pub(crate) fn subscales_q6(fit: &Fit, true_h: Option<&[u8]>, q: &mut [u8]) -> bool {
    if !std::is_x86_feature_detected!("sse4.1") {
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
