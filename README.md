# gguf-delta

A standalone Rust library (`gdelta-core`) and CLI (`gguf-delta`) for **bit-exact, quantization-aware lossless delta compression** of [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) model files, implementing the frozen **GDL2 v2** wire format ([docs/WIRE_FORMAT.md](docs/WIRE_FORMAT.md)).

Given a base GGUF file and a related target GGUF file (fine-tune, abliteration, re-quantization, or cross-quantization such as `Q4_K_M -> Q6_K`), `gguf-delta` produces a compact patch that restores the exact target byte stream—including metadata, padding, gaps, trailers, and nonfinite header bit patterns—verified by SHA-256.

---

## Validated performance improvements

The optimized codec on the main development branch retains the frozen **GDL2 v2** format and the same losslessness and verification rules. It reduces repeated prediction work and intermediate copies, batches rank/rANS processing, and uses strictly ordered, runtime-checked SIMD on eligible x86-64 CPUs. Portable code paths remain available, including on Apple Silicon.

These are **same-host** measurements against the published-code baseline `6634cce`, not comparisons between different machines. Each reported patch matched the corresponding baseline patch byte-for-byte.

| Host and input | Encode wall reduction | Verify wall reduction | Encode / verify CPU reduction |
| :--- | ---: | ---: | ---: |
| Windows x86-64, Llama 3.1 8B Q4_K_M → Q6_K, 8 workers | 25.5% | 37.5% | 27.9% / 46.6% |
| Linux x86-64, Sico 0.8B, both cross-quant directions, 3 workers | 35.2–42.9% | 61.2–63.9% | 37.6–48.7% / 63.4–66.7% |
| macOS Intel x86-64, same Sico pair and worker count | 22.7–26.8% | 24.7–30.0% | 24.7–26.3% / 32.6–35.3% |
| macOS ARM64, same Sico pair and worker count | 4.8–29.6% | 3.7–4.3% | 9.6–28.9% / 6.1–8.1% |

The 8B encode result is a single matched pair; 8B verify and the native encode/verify results use two interleaved pairs per operation. The 8B full apply was independently SHA-256 verified against a 6.60 GB target, but its single execution is a correctness check, not a paired apply speed estimate. Native full-apply and strict-guard checks passed on Linux and both macOS architectures. One ARM64 reverse-verify wall-time pair was 1.1% slower despite lower CPU time. Actual savings depend on model, quantization, CPU capabilities, storage, worker count and workload; they are not a universal speed guarantee.

See [docs/OPTIMIZATION_VALIDATION.md](docs/OPTIMIZATION_VALIDATION.md) for exact workloads, hashes, timings, methods and caveats, and [the successful native CI run](https://github.com/umsuitdoy/gguf-delta/actions/runs/51612319097).

---

## Motivation

<details>
<summary>Why GGUF files need specialized deltas</summary>

Fine-tuned, abliterated, and re-quantized GGUF variants share strong weight-space correlation with their base checkpoint, yet generic byte-level deduplication degrades sharply on quantized tensors—and even layout-aware XOR coders degrade sharply under cross-quantization and full-rank drift while still leaving `2.4×–4.3×` headroom on surgical edits and fine-tunes:

- **Scale/minimum drift invalidates chunks:** Small weight perturbations shift GGML per-block `f16` scales (`d`, `dmin`) and 6-bit/8-bit subscales, changing packed code nibbles across entire blocks so content-defined chunking (CDC) drops toward `0%` hit rates.
- **Cross-quantization breaks raw XOR:** Moving from `Q4_K_M` (`144 B` / `256` weights) to `Q6_K` (`210 B` / `256` weights) changes both block stride and bit layout, leaving byte-level XOR and binary patch tools unable to align weights across formats.
- **Uncompressed or poorly conditioned residuals:** Even after GGML block-plane transposition and byte XOR, weight quantization grids are shifted and scaled relative to each other, leaving high residual entropy unless prediction operates in dequantized weight space with grid-phase conditioning.

`gguf-delta` addresses these failure modes while preserving **100% byte-for-byte losslessness** and zero runtime dependencies beyond Zstandard (`zstd-sys` bundled `1.5.7` by default, or optional `system-zstd`).

</details>

---

## Architecture (`GDL2 v2`)

<details>
<summary>Codec flow and design properties</summary>

```mermaid
flowchart LR
    B["Base GGUF"] --> IDX["GGUF v2/v3 Indexer + KV & Alias Matcher"]
    T["Target GGUF"] --> IDX
    IDX -->|"Metadata / Exact Copy"| RAW["COPY / ZERO / XOR+Z / ZSTD Records"]
    IDX -->|"Quantized Tensor Tiles (<= 2^20 weights)"| FIT["Weight-Space Predictor (w0..w3: id / scalar / row-col affine / low-rank SVD)"]
    FIT --> HDR["Two-Stage Header Codec (true f16 anchor + unpacked subscale rANS/Zstd)"]
    HDR --> RNK["Legal-Code Rank Permutation (phase- & scale-conditioned)"]
    RNK --> ENT["4-Lane Striped Byte-rANS / Zstd-5"]
    RAW --> GRD["Size Guard (strict 100.5% cap vs. Zstd-9)"]
    ENT --> GRD
    GRD --> OUT["GDL2 v2 Patch (embedded base/target SHA-256)"]
```

Key design properties:

- **Supported quantized layouts (`QUANT` records):** `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K` (all 64 cross-type pairs supported). `F32`, `F16`, `BF16`, unsupported tensor types, GGUF metadata, padding, gaps, and trailers are preserved byte-exactly via `COPY`, `ZERO`, `XOR+Z`, `ZSTD`, or `RAW` records.
- **Weight-space prediction (`w0`–`w3`):** Operates on tiles of up to `2^20` weights using deterministic IEEE-754 `binary64` round-to-nearest-even arithmetic with no FMA contraction (`mul_add` forbidden). Candidates include identity (`w0`), scalar rescale (`w1`), row×column affine gains (`w2`, suited to AWQ/imatrix re-quantization), and rank-`r` SVD residuals (`w3`, `r in {1, 2, 4, 8, 16}`).
- **Two-stage header prediction:** Encodes global `f16` scale/minimum words first (key-space modular zigzag with analytical or rescaled base predictors), then uses the reconstructed **exact** target halves as anchors for unpacked 6-bit/8-bit subscales with context-conditioned byte-rANS or Zstd.
- **Phase- and scale-conditioned rank coding:** Maps each target quantized code to a center-outward permutation rank around the predicted grid position `h = round((p - at) / st)`, oriented by fractional phase `phi = v - h` and conditioned on up to 36 `(phase_bin, scale_ratio_bin)` contexts coded by 4-lane striped byte-rANS (`8,192` or `32,768` symbol stripes).
- **Strict non-bloat guard:** `--guard strict` guarantees `200 * patch_bytes <= 201 * zstd9_reference_bytes` (`<= 100.5%`), falling back to a whole-target Zstd-9 frame on uncorrelated inputs.
- **Deterministic & self-contained decode:** Output bytes are deterministic across `-j 1`, `-j 8`, and `-j 16`. Decoding a record depends only on the record itself and its referenced byte span in `base`—no re-fitting, no tensor lookup, and no cross-record state.

</details>

---

## Build & Installation

Prebuilt release binaries for Linux (`x86_64`), Windows (`x86_64`), and macOS (`arm64`)—along with `SHA256SUMS.txt`—are packaged via [.github/workflows/release.yml](.github/workflows/release.yml) on tagged releases (`v*`).

Building from source requires a Rust 2021 toolchain (tested with `rustc 1.99.0` on Windows MSVC and stable Rust on Linux/macOS).

### Default Build (Bundled Zstandard 1.5.7)

Uses the locked `zstd-sys =2.1.3` crate (only runtime dependency; produces a self-contained binary with zero third-party DLLs on Windows MSVC):

```bash
cargo build --workspace --release --locked
cargo test --workspace --release --locked
./target/release/gguf-delta --version
```

On Windows PowerShell (MSVC toolchain + Visual Studio C++ Build Tools):

```powershell
cargo build --workspace --release --locked
cargo test --workspace --release --locked
.\target\release\gguf-delta.exe --version
```

<details>
<summary>Alternative Linux builds: system Zstandard and registry-free</summary>

### Linux Build with System `libzstd`

```bash
cargo build --workspace --release --locked --no-default-features --features system-zstd
cargo test --workspace --release --locked --no-default-features --features system-zstd
```

### Registry-Free Linux Build (Direct `rustc`, No Cargo Network Access)

Requires `rustc`, system linker, and `libzstd-dev`:

```sh
sh tools/build-offline.sh --test
./target/offline/gguf-delta --version
```

</details>

---

## CLI Usage

```bash
# Create a delta patch
gguf-delta diff base.gguf target.gguf -o model.gdelta -j 8 --guard auto --json

# Inspect patch structure and 5-category physical byte ledger without base
gguf-delta inspect model.gdelta --json

# Verify lossless reconstruction and SHA-256 without writing target to disk
gguf-delta verify base.gguf model.gdelta -j 8 --expected-target-sha256 <64-hex-sha256>

# Reconstruct target.gguf (staged atomically, verified before final rename)
gguf-delta apply base.gguf model.gdelta -o restored.gguf -j 8 --expected-target-sha256 <64-hex-sha256>
```

### Key Options

<details>
<summary>Full command-line option reference</summary>

| Option | Commands | Description |
| :--- | :--- | :--- |
| `-j, --threads N` | `diff`, `apply`, `verify` | Worker slot limit (`0` / omitted = automatic). Output is byte-identical across thread counts. |
| `--max-mem-mib N` | `diff`, `apply`, `verify` | Admission memory budget in MiB (default `1536`). |
| `--guard auto\|strict\|off` | `diff` | `strict` enforces the `<= 100.5%` Zstd-9 cap unconditionally; `auto` (default) runs the guard when `target <= 32 MiB` or `patch > 65%` of target; `off` skips the guard (diagnostic only). |
| `--expected-target-sha256 HEX` | `apply`, `verify` | Pin an externally trusted target SHA-256 digest (required for authenticated integrity, especially on bare Zstd frames `< 17,600 B`). |
| `--max-output-bytes N` | `apply`, `verify` | Upper bound on decoded output bytes for untrusted patches. |
| `--metadata-bytes N` | `inspect` | Optional decoded GGUF prefix length when leading `COPY`/`XOR+Z` records prevent inferring the metadata boundary without `base`. |
| `--json` / `--quiet` | All | Machine-readable JSON output (sizes, hashes, verification flags, byte ledger, mode histograms) or silent stdout. |

Exit codes: `0` success, `1` runtime/I/O/format error, `2` CLI usage error, `3` integrity/SHA-256 mismatch.

Encoder ablation flags (for research/reproducibility): `--no-phase`, `--no-phase9`, `--no-scale-ctx`, `--no-hdr-pred`, `--no-hdr-anchor`, `--no-hdr-rans`, `--no-affine`, `--no-lowrank`, `--no-kv-diff`, `--no-alias`, `--no-large-stripe`.

</details>

---

## Rust Library API (`gdelta-core`)

<details>
<summary>Rust library API example</summary>

`gdelta-core` separates codec/I/O logic from CLI formatting so downstream tools (such as hub storage adapters or model managers) can embed `diff`, `apply`, `verify`, and `inspect` directly:

```rust
use gdelta_core::{apply, diff, verify, ApplyOptions, DiffOptions, GdeltaError, GuardMode};

fn round_trip() -> Result<(), GdeltaError> {
    let diff_opts = DiffOptions {
        threads: 8,
        guard: GuardMode::Auto,
        ..DiffOptions::default()
    };
    let stats = diff("base.gguf", "target.gguf", "model.gdelta", &diff_opts)?;
    println!("Patch: {} B ({:.2}%)", stats.patch_bytes, 100.0 * stats.patch_bytes as f64 / stats.target_bytes as f64);

    let apply_opts = ApplyOptions {
        threads: 8,
        expected_target_sha256: Some(stats.target_sha256),
        ..ApplyOptions::default()
    };
    let report = verify("base.gguf", "model.gdelta", &apply_opts)?;
    assert!(report.target_verified);

    apply("base.gguf", "model.gdelta", "restored.gguf", &apply_opts)?;
    Ok(())
}
```

</details>

---

## Historical compression benchmarks

The following compression, throughput and memory measurements are historical and were collected with the unmodified Rust release build (`v0.3.1` with cross-name alias comparison for mismatched-type tensors; `v0.3.0` Phase 3 logs preserved unmodified for provenance and confirmed `0`-byte identical on `11/12` pairs; Windows 11 x64, 20 logical CPUs, bundled Zstd `1.5.7`) and passed 100% SHA-256 round-trip reconstruction against real GGUF checkpoints (`0.5B` to `8B`, up to `6.60 GB`). Full methodology, dataset SHA-256 hashes, two-way entropy ablations, BF16 provenance analysis, and raw JSON logs are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [benchmarks/](benchmarks/).

Historical cross-quantization patch ratios across the 1B, 1.5B and 8B pairs were **26.28%–31.20% of target size**. The newer Windows 8B A/B reproduced the original 31.20% patch byte-for-byte.

### Complete 12-Pair Results Across Regimes

<details>
<summary>Historical 12-pair table, entropy/provenance findings and memory measurements</summary>

*Advantage factor = `baseline_bytes / patch_bytes`. Decimal MB (`10^6` B) / GB (`10^9` B) for file sizes; binary MiB (`2^20` B) for RAM. `base_ggml_block_xor` (BlkXOR) and `base_xet_cdc` are local size-accounting baselines/simulations reproducible via [tools/bench_baselines.py](tools/bench_baselines.py) and `cargo run --release --example baseline_bench` (see [Limitations & Scope Disclosures](#limitations--scope-disclosures)).*

| Pair ID | Regime (Split) | Target Size | `base_xet_cdc` (Local Sim.) | `base_ggml_block_xor` (Zstd-3) | **`gguf-delta` (`GDL2 v2`)** | vs. `BlkXOR` (Default) | Same Pure `Zstd-5` (`rans=0`) | Default vs. `BlkXOR` Per-Plane `rANS` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `05b_R3_awq_imat` | Re-quant untied→tied *(Dev, sym. alias)*† | 397.8 MB | 62.54% | 35.51%* *(33.48% Z19)* | **11.44%** (`45.49 MB`) | **`3.11×`** *(Z3)* / **`2.93×`** *(Z19)* | `2.02×`† | **`2.86×`** |
| `05b_R1_ablit` | Surgical abliteration *(Dev)* | 397.8 MB | 62.53% | 26.47% | **9.55%** (`37.99 MB`) | `2.77×` *(Z3)* / `2.54×` *(Z19)* | `1.72×` | `2.42×` |
| `05b_R1_josie` | SFT + untied head *(Dev, sym. alias)* | 491.4 MB | 69.45% | 39.61%* *(37.70% Z19)* | **8.69%** (`42.70 MB`) | **`4.34×`** *(Z19)* / `4.56×` *(Z3)* | `2.70×` | `4.26×` |
| `05b_R2_base_inst` | Full-rank `Base -> Inst` *(Dev)* | 397.8 MB | 97.06% | 62.51% | **40.50%** (`161.11 MB`) | `1.54×` *(Z3)* | — | — |
| `15b_R1_ablit` | Surgical abliteration *(Dev)* | 986.0 MB | 78.80% | 30.09% | **11.18%** (`110.25 MB`) | `2.69×` *(Z3)* | — | — |
| `15b_R2_base_inst` | `Base -> Inst` *(Dev)* | 986.0 MB | 98.09% | 37.26% | **15.01%** (`147.96 MB`) | `2.48×` *(Z3)* | — | — |
| `15b_R3_q4_to_q6` | Cross-quant `Q4_K_M -> Q6_K` *(Dev)* | 1.273 GB | 71.89% | 69.78% | **28.10%** (`357.63 MB`) | `2.48×` *(Z3)* | — | — |
| `R_neg_uncorr` | Synthetic uncorrelated *(Neg. Control)* | 14.7 MB | 100.05% | 98.92% | **98.84%** (`14.54 MB`) | `1.00×` *(no bloat)* | — | — |
| `holdout_R2_llama1b` | Full-rank `Base -> Inst` *(Holdout 1B)* | 807.7 MB | 98.15% | 68.98% | **48.40%** (`390.96 MB`) | `1.43×` *(Z3)* / `1.40×` *(Z19)* | `1.16×` | `1.37×` |
| `holdout_R3_llama1b_q6` | Cross-quant `Q4_K_M -> Q6_K` *(Holdout 1B)* | 1.022 GB | 83.16% | 66.13% | **26.28%** (`268.54 MB`) | `2.52×` *(Z3)* / `2.50×` *(Z19)* | `2.04×` | `2.51×` |
| **`8b_R1_llama31_ablit`** | **Cross-gen `Llama-3.1 -> 3.0-ablit` *(Scale 8B)*** | **4.921 GB** | **98.43%** | **68.18%** | **48.55%** (`2.389 GB`) | **`1.40×`** *(-966 MB)* | **`1.13×`** | **`1.35×`** *(-845 MB)* |
| **`8b_R3_llama31_q4_to_q6`** | **Cross-quant `Q4_K_M -> Q6_K` *(Scale 8B)*** | **6.596 GB** | **80.95%** | **78.59%** | **31.20%** (`2.058 GB`) | **`2.52×`** *(-3.13 GB)* | **`2.07×`** | **`2.51×`** *(-3.12 GB)* |

*\*Symmetric cross-name exact-copy aliasing enabled on both `gguf-delta` and `BlkXOR` for `05b_R3_awq_imat` (`base.output.weight` `Q8_0` == `target.token_embd.weight`) and `05b_R1_josie` (`base.token_embd.weight` `Q8_0` == `target.output.weight`).*  
*†In `v0.3.0` (and with `--no-alias`), `05b_R3_awq_imat` was `24.81%` (`98.68 MB`) vs. name-first `BlkXOR` `69.34%` (`275.84 MB`, `2.02×` at matched pure `Zstd-5`, `2.69×` vs. `BlkXOR rANS`). In `v0.3.1`, competing cross-name aliasing reduces `05b_R3_awq_imat` to `11.44%` (`45.49 MB`, `-53.19 MB`) and achieves `3.11×` (`Z3`) / `2.86×` (`rANS`) against cross-aliased `BlkXOR` (`141.28 MB` / `129.96 MB`).*

Key empirical takeaways:

1. **Consistent parameter scaling on cross-quantization (`Q4_K_M -> Q6_K`):** Patch ratios stay in `26.28%–31.20%` across `1B`, `1.5B`, and `8B` (`2.48×–2.52×` vs. `BlkXOR`). In a two-way entropy ablation using the same Rust encoder with rANS completely disabled (`rans_calls == 0`), `gguf-delta` retains **`2.00×` / `2.07×`** at matched `Zstd-3` / `Zstd-5` on 8B (matching `1.98×` / `2.04×` at 1B). Upgrading `BlkXOR` to per-byte-plane rANS or the zero-overhead order-0 Shannon floor changes the 8B advantage by `< 0.01×` (`2.51×`, still saving `3.10–3.12 GB`).
2. **Contextual rank rANS drives heavy-drift gains:** On heavy full-rank drift (`holdout_R2_llama1b` and `8b_R1_llama31_ablit`), removing contextual rANS narrows same-Zstd advantage to `1.12×–1.16×`, while upgrading `BlkXOR` to per-byte-plane rANS or the Shannon floor leaves `gguf-delta` ahead by `1.35×–1.37×` (`-845 MB` on 8B). On both 8B pairs, `95.1%–95.7%` of rANS savings come from contextual rank coding and `4.3%–4.9%` from header rANS.
3. **Provenance resolution of `8b_R1_llama31_ablit`:** Direct BF16 safetensors verification (`64/64` RMSNorms and layer-8 `k_proj`/`v_proj` bit-identical to `unsloth/llama-3-8b-Instruct`; rank-2 SVD on `o_proj` vs. Llama 3.0) established that `mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated` was derived from Llama 3.0 rather than Llama 3.1. Consequently, `8b_R1_llama31_ablit` is classified as a cross-generation full-rank transition rather than an abliteration scaling point.
4. **Historical throughput & bounded working memory (`14.7 MB -> 6.60 GB`):**
   - `diff -j 8`: **`29.3–102.3 MB/s`**, Peak Working Set **`182.6–333.1 MiB`** (`381.1–412.0 MiB` Commit).
   - `apply -j 1`: **`16.5–68.3 MB/s`**, Peak Working Set **`12.4–13.8 MiB`**.
   - `apply -j 8` / `-j 16`: **`111.6–244.5 MB/s`** (`33.5–45.7 MiB` WS) / **`125.2–314.8 MB/s`** (`55.7–71.1 MiB` WS, `246.2 MiB` Commit).
   - Controlled 6-run fixed-payload testing (`52.5 MiB` target split into `64`, `8`, or `1` tensor) confirms working memory for quantized tensors is bounded by the tile cap (`MAXE = 2^20` weights) times active worker slots admitted per tensor (`280.34 MiB` at `8` tiles/tensor vs. `281.62 MiB` at `64` tiles/tensor at `-j 8`).

</details>

---

## Security & Integrity Model

- **Memory safety:** The CLI and the numerical, tile, quantization, rANS, weight-fit and GGUF modules use `#![forbid(unsafe_code)]`. The supplementary source scan permits `unsafe` in only four named modules: `zstd_codec.rs` (Zstd FFI), `sha256.rs` (hardware-checked SHA-NI), `io.rs` (platform file I/O), and `strict_x86.rs` (runtime-gated x86-64 numerical kernels with bounded unaligned loads, plus a Linux test-only clock). Unsupported instruction sets use portable codec paths. This source scan supplements native builds and byte-exact interoperability tests; it is not a proof of memory safety.
- **Atomic staging:** `apply` writes reconstructed bytes to a staging file in the destination directory, verifies full size and SHA-256 before committing, and removes staging files on error without touching an existing destination file.
- **Authenticity vs. corruption detection:** Embedded GDL2 hashes detect transport or storage corruption, not malicious publishers. Bare Zstd escapes (`< 17,600 B`) carry no embedded digest. For untrusted patches, always pass both `--expected-target-sha256` (from a separately trusted manifest) and `--max-output-bytes`.

---

## Testing, Conformance & Reproducing Baselines

The optimized workspace passed **46 unit tests** and **16 wire-format conformance tests** on Windows x86-64 (3 optional unit tests ignored; feature-specific counts vary by platform), covering all §9 bit-level vectors in [docs/WIRE_FORMAT.md](docs/WIRE_FORMAT.md), nonfinite `f16` edge cases, cross-name alias competition, strict Zstd profile validation, defensive rejection of corrupted headers/stripes, and CLI exit codes:

<details>
<summary>Test, interoperability and historical baseline reproduction commands</summary>

```bash
cargo test --workspace --release --locked
```

### Reproducing the Comparative Baselines

All size-accounting baselines reported in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) can be reproduced locally on any pair of `.gguf` files using tools bundled in this repository (no external checkouts required):

```bash
# Python suite: base_zstd(-9), base_xet_cdc, base_zstd_patch, base_zstd_tensor_patch,
# base_bitx_zipnn_xor, base_ggml_block_xor, and order-0 Shannon lower bound
python tools/bench_baselines.py base.gguf target.gguf \
  --only zstd9 xet zstd_patch tensor_xor tensor_patch --allow-alias --shannon -j 8

# Zero-dependency multithreaded Rust suite: BitX & GGML Block-XOR (Zstd-3/5/19),
# per-byte-plane 32 KiB striped rANS (calling gdelta-core::rans::encode), and Shannon LB
cargo run --release --locked --example baseline_bench -- base.gguf target.gguf \
  --allow-alias --zstd19 -j 8
```

Optional Python cross-implementation tests in [tests/test_interop.py](tests/test_interop.py) and [tests/test_decoder_modes.py](tests/test_decoder_modes.py) (`1,386` legal `(bt, t, hm)` tuples across all `64` quantization pairs and all `11` CLI ablation flags) require an external checkout of the Round 2 Python/C99 reference (`GDELTA_R2=...`). They are not required to build, test, benchmark baselines, or use the Rust library and CLI.

</details>

---

## Limitations & Scope Disclosures

- **Baseline scope:** `base_xet_cdc` is a local simulation of content-defined chunking with `zstd-1` per novel chunk (not a live `hf-xet` server run). `base_bitx_zipnn_xor` and `base_ggml_block_xor` are local GGUF re-implementations / byte-accounting estimates without standalone decoders; all baseline code is included in [tools/bench_baselines.py](tools/bench_baselines.py) and [crates/gdelta-core/examples/baseline_bench.rs](crates/gdelta-core/examples/baseline_bench.rs). External tools `reminis` and `tenz` have not yet been benchmarked locally; all comparative ratios are scoped strictly to the baselines reported in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **Alias search scope (`v0.3.1`):** `gguf-delta` proposes cross-name aliases when a target tensor name is absent from `base`, differs in shape, or exists in `base` with a different quantization type (selecting the smaller encoding, with a fast `COPY` path for byte-identical matches—improving `05b_R3_awq_imat` from `24.81%` to `11.44%`). Same-name, same-type tensors pair directly without cross-name search, and candidate probing is bounded to semantic pairs (`output.weight` ↔ `token_embd.weight`), matching suffixes, and up to `32` same-shape base tensors.
- **Scale coverage:** Verified up to `8B` (`6.60 GB`, `> 4 GiB` file offsets) on `Qwen2.5` and `Llama-3.x` architectures; `70B`-class checkpoints have not yet been measured.
- **Decode performance scope:** The older release measured `125–315 MB/s` for `apply -j 16`; these are historical numbers, not current ceilings. The implementation now includes portable prediction/rank improvements and runtime-gated exact SIMD. Full apply still includes base SHA-256 validation, numerical reconstruction, output I/O and destination `sync_all()`; benchmark gains vary by workload and hardware.

---

## Documentation

- [docs/WIRE_FORMAT.md](docs/WIRE_FORMAT.md) — Frozen **GDL2 v2** specification and bit-level conformance vectors.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Historical 12-pair benchmark tables, two-way entropy decomposition, memory scaling experiment, BF16 provenance analysis, and 83-run ablation matrix.
- [docs/OPTIMIZATION_VALIDATION.md](docs/OPTIMIZATION_VALIDATION.md) — Current optimization validation and same-host native timing comparisons.
- [benchmarks/](benchmarks/) — Unmodified JSON measurement logs and dataset SHA-256 manifest.

---

## License

Dual-licensed under either:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
