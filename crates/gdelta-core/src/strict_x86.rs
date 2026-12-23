//! Runtime feature dispatch for strict numerical loops, x86-64 only.
//! No globally raised ISA requirement, no changed floating-point expression,
//! and no unchecked input access. Baseline kernels remain the implementation
//! on unsupported CPUs and all other architectures.

use crate::{quant::Fit, tile_kernel::Scratch};

#[inline]
pub(crate) fn coords(work: &mut Scratch, n: usize, rm: u8, max: u8) -> bool {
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
