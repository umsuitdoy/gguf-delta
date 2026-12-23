//! Byte-exact GDL2 v2 file patches. The four entry points use local paths;
//! callers should keep all inputs immutable during a call. An embedded hash is
//! an integrity check, not a publisher signature. Pin a trusted target digest
//! when processing unauthenticated patches (especially bare Zstandard frames).

use std::path::Path;

#[cfg(not(any(feature = "bundled-zstd", feature = "system-zstd")))]
compile_error!("enable bundled-zstd (default) or system-zstd");

mod decoder;
mod encoder;
pub mod error;
pub mod gguf;
pub mod io;
pub mod numeric;
pub mod quant;
pub mod rans;
pub mod sha256;
#[cfg(target_arch = "x86_64")]
mod strict_x86;
pub mod tile_kernel;
pub mod weight_fit;
pub mod wire;
pub mod zstd_codec;

pub use error::{GdeltaError, Result};
pub use sha256::Digest;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GuardMode {
    /// Exact comparison for targets <= 32 MiB or deltas > 65% of target size.
    #[default]
    Auto,
    /// Always enforce the 100.5% standalone Zstd-9 bound.
    Strict,
    /// Disable the guard, for diagnostics.
    Off,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AblationFlags {
    pub no_phase: bool,
    pub no_phase9: bool,
    pub no_scale_ctx: bool,
    pub no_hdr_pred: bool,
    pub no_hdr_anchor: bool,
    pub no_hdr_rans: bool,
    pub no_affine: bool,
    pub no_lowrank: bool,
    pub no_kv_diff: bool,
    pub no_alias: bool,
    pub no_large_stripe: bool,
}

pub type Progress = fn(done: u64, total: u64);

#[derive(Clone, Copy, Debug)]
pub struct DiffOptions {
    /// Zero selects automatic parallelism.
    pub threads: usize,
    pub max_mem_mib: usize,
    pub guard: GuardMode,
    pub flags: AblationFlags,
    pub progress: Option<Progress>,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self {
            threads: 0,
            max_mem_mib: 1536,
            guard: GuardMode::Auto,
            flags: AblationFlags::default(),
            progress: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ApplyOptions {
    /// Zero selects automatic parallelism.
    pub threads: usize,
    pub max_mem_mib: usize,
    pub expected_target_sha256: Option<Digest>,
    /// Zero means no user-specified quota. Frame/record bounds still apply.
    pub max_output_bytes: u64,
    pub progress: Option<Progress>,
}

impl Default for ApplyOptions {
    fn default() -> Self {
        Self {
            threads: 0,
            max_mem_mib: 1536,
            expected_target_sha256: None,
            max_output_bytes: 0,
            progress: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PatchLedger {
    pub metadata: u64,
    pub headers: u64,
    pub side_info: u64,
    pub residuals: u64,
    pub fallback_raw: u64,
}

impl PatchLedger {
    /// Number of encoded bytes across all five disjoint categories.
    pub fn total(&self) -> u64 {
        self.metadata
            .saturating_add(self.headers)
            .saturating_add(self.side_info)
            .saturating_add(self.residuals)
            .saturating_add(self.fallback_raw)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchStats {
    pub base_bytes: u64,
    pub target_bytes: u64,
    pub patch_bytes: u64,
    /// Zero if no standalone comparison was run.
    pub reference_bytes: u64,
    pub ledger: PatchLedger,
    pub base_sha256: Digest,
    pub target_sha256: Digest,
    pub records: [u64; 6],
    pub wm: [u64; 4],
    pub hm: [u64; 256],
    pub rm: [u64; 16],
    /// One of `wire::{DELTA, WRAPPED, BARE}`.
    pub kind: u8,
    pub threads: usize,
    /// Without the base, the GGUF metadata extent may not be recoverable.
    pub metadata_known: bool,
    pub base_verified: bool,
    pub target_verified: bool,
}

impl Default for PatchStats {
    fn default() -> Self {
        Self {
            base_bytes: 0,
            target_bytes: 0,
            patch_bytes: 0,
            reference_bytes: 0,
            ledger: PatchLedger::default(),
            base_sha256: [0; 32],
            target_sha256: [0; 32],
            records: [0; 6],
            wm: [0; 4],
            hm: [0; 256],
            rm: [0; 16],
            kind: wire::DELTA,
            threads: 0,
            metadata_known: false,
            base_verified: false,
            target_verified: false,
        }
    }
}

pub type InspectReport = PatchStats;

/// Encode the ordered byte stream `target` relative to `base`.
pub fn diff(
    base: impl AsRef<Path>,
    target: impl AsRef<Path>,
    patch: impl AsRef<Path>,
    options: &DiffOptions,
) -> Result<PatchStats> {
    encoder::diff(base.as_ref(), target.as_ref(), patch.as_ref(), options)
}

/// Reconstruct to staging and only publish once all integrity checks pass.
pub fn apply(
    base: impl AsRef<Path>,
    patch: impl AsRef<Path>,
    target: impl AsRef<Path>,
    options: &ApplyOptions,
) -> Result<PatchStats> {
    decoder::apply(base.as_ref(), patch.as_ref(), target.as_ref(), options)
}

/// Decode and hash all output without publishing a file.
pub fn verify(
    base: impl AsRef<Path>,
    patch: impl AsRef<Path>,
    options: &ApplyOptions,
) -> Result<PatchStats> {
    decoder::verify(base.as_ref(), patch.as_ref(), options)
}

/// Structural scan without a base. Does not certify decoded data or hashes.
pub fn inspect(patch: impl AsRef<Path>) -> Result<InspectReport> {
    decoder::inspect(patch.as_ref(), None)
}

/// Like [inspect], but provide a trusted metadata extent in *target* bytes
/// when it cannot be inferred from the patch alone (e.g. a leading COPY).
pub fn inspect_metadata(patch: impl AsRef<Path>, metadata_bytes: u64) -> Result<InspectReport> {
    decoder::inspect(patch.as_ref(), Some(metadata_bytes))
}
