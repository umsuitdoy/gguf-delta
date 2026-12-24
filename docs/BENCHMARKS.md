# Benchmarks & Verification Report (`gguf-delta` v0.3.1 / `GDL2 v2`)

This is the historical release benchmark archive. See [OPTIMIZATION_VALIDATION.md](OPTIMIZATION_VALIDATION.md) for the later same-host optimization comparisons. This document consolidates the full empirical evaluation of `gguf-delta` (`v0.3.1`, frozen wire format [GDL2 v2](WIRE_FORMAT.md)) across 12 GGUF pairs (`14.7 MB` to `6.60 GB`), including strong baselines, two-way entropy ablations, controlled memory scaling, BF16 provenance verification, and the 83-run orthogonal feature ablation matrix.

- **Test Environment:** Windows 11 x64, 20 logical CPUs, Rust `1.99.0` (`x86_64-pc-windows-msvc`, MSVC Build Tools `14.52`), bundled Zstandard `1.5.7` (`zstd-sys =2.1.3`), standalone `zstd.exe` `1.5.7` (MSYS2 UCRT64), Python `3.14.7`, NumPy `2.5.4`.
- **Audited Release Binaries:**
  - **`v0.3.1` (Published Release Baseline, cross-name alias fix):** `gguf-delta.exe` (`1,151,488` B; SHA-256 `c25e333309601f7caa451a98490e1f97beeab8884e262e50c8e56c88bc58319d`; [benchmarks/v0_3_1_alias_update.json](../benchmarks/v0_3_1_alias_update.json)). Verified `0`-byte identical to `v0.3.0` on `11/12` pairs (empirically on all 9 other smaller pairs + `8b_R3_llama31_q4_to_q6`, and structurally `0` mismatched-type tensors on `8b_R1_llama31_ablit`) while reducing `05b_R3_awq_imat` from `98.68 MB` (`24.81%`) to `45.49 MB` (`11.44%`).
  - **`v0.3.0` (Phase 3 Baseline Audit, Round-2 exact parity):** `gguf-delta.exe` (`1,148,928` B; SHA-256 `8bcf69159636deedf8d62699635a43ee447895c4574bbbeafb856bd123b3ebda`; zero third-party DLL dependencies verified via `dumpbin /dependents`). All 10 original Phase 3 JSON logs remain committed byte-for-byte unmodified to preserve the SHA-256 provenance chain in `pilot_results.json`.
- **Raw Measurement Logs & Reproducible Baselines:** [benchmarks/README.md](../benchmarks/README.md) indexes all committed JSON logs under [benchmarks/](../benchmarks/). All comparative baselines can be reproduced locally via [tools/bench_baselines.py](../tools/bench_baselines.py) and `cargo run --release --locked --example baseline_bench` ([crates/gdelta-core/examples/baseline_bench.rs](../crates/gdelta-core/examples/baseline_bench.rs)).

---

## 1. Evaluation Methodology & Scope Disclosures

### 1.1 Generalization Splits
- **Development / Tuning Set (`Qwen2.5-0.5B`, `Qwen2.5-1.5B`, synthetic negative control):** 7 real GGUF pairs and 1 synthetic uncorrelated pair used during algorithm design and 65 Dev ablation runs.
- **Cross-Architecture Holdout (`Llama-3.2-1B`, 2 pairs):** Held locked until after the `GDL2 v2` algorithm and wire format were frozen; evaluated once (plus 18 ablations) to test transfer across architectures (`Qwen2.5 -> Llama`).
- **Out-of-Scale Evaluation (`8B`, 2 pairs, `4.92 GB` and `6.60 GB`):** Untouched during tuning and exceeding `4 GiB` (`> 2^32` byte file offsets), belonging to the same Llama architecture family as the 1B holdout. These pairs provide **out-of-scale evidence** rather than independent cross-architecture generalization.
- **Conventions:** Patch ratio = `patch_bytes / target_bytes`. Advantage factor = `baseline_bytes / patch_bytes`. Decimal MB (`10^6` B) / GB (`10^9` B) are used for file sizes; binary MiB (`2^20` B) is used for RAM. All ratios are computed from exact integer byte counts before rounding.

### 1.2 Integrity Checks
1. **Input provenance integrity:** Exact match between the local SHA-256 of each downloaded model and its published Hugging Face Git-LFS SHA-256 OID (Section 2 and [benchmarks/dataset_manifest.json](../benchmarks/dataset_manifest.json)).
2. **Round-trip lossless reconstruction integrity:** Every `gguf-delta` patch is decoded or verified by the unmodified release binary (`verify` / `apply`), with external Python `hashlib.sha256` confirming `SHA-256(apply(base, diff(base, target))) == SHA-256(target)`.

### 1.3 Baseline Definitions & Scope Disclosures
All baseline byte counts below are **size accounting estimates** without independent standalone decoders, except `base_zstd(-9)` and `base_zstd_patch` (which invoke `zstd.exe`) and `gguf-delta` (which produces independently decoded and SHA-256-verified patches). All local baselines below are reproducible from this repository using [tools/bench_baselines.py](../tools/bench_baselines.py) and [crates/gdelta-core/examples/baseline_bench.rs](../crates/gdelta-core/examples/baseline_bench.rs):

- **`base_zstd(-9)` (Standalone):** `zstd -9 -T0` on the target file alone.
- **`base_xet_cdc` (Local Simulation of Hugging Face Xet):** Streaming Content-Defined Chunking (`8–128 KB`, `~64 KB` average), BLAKE2b-128 chunk deduplication against `base`, per-chunk `min(zstd-1(chunk), zstd-1(BG4(chunk)))` on novel chunks, and `24 B/chunk` reference metadata. Not a live `hf-xet` execution; `zstd-1` is mildly favorable to Xet relative to production Xet's `LZ4`.
- **`base_zstd_patch` (Whole-File Binary Delta):** `zstd -3 -T0 --long=30/31 --patch-from=<base>`. On `zstd 1.5.7`, exits with `error 42 : Can't handle files larger than 2 GB` on both 8B pairs (`4.92 GB` base).
- **`base_zstd_tensor_patch` (Tensor-Aligned Binary Delta):** Matches tensors by name; byte-identical tensors incur `32 B` overhead, and modified same-name tensors use `zstd -3 --long=27..30 --patch-from=<base_tensor>` (the largest tensor is `output.weight` `Q6_K` on 8B at `430,940,160 B` = `410.98 MiB`, strictly under `zstd`'s `2 GiB` limit), plus `zstd -9 --patch-from` on the GGUF header.
- **`base_bitx_zipnn_xor` (Algorithmic Re-implementation for BitX / ZipNN-delta):** Local GGUF re-implementation: TensorDedup + bitwise XOR on same-byte-length tensors + `min(raw, BG2, BG4)` + `zstd -3` (capped at standalone `min(raw, BG4)`), plus header delta and `32 B/tensor` framing. Not an execution of upstream `zipnn/zipnn` or `ds2-lab/ZipLLM` (which target floating-point `BF16/FP16/FP32/FP8` `safetensors`/PyTorch tensors).
- **`base_ggml_block_xor` (GGML-Layout-Aware Byte-Plane XOR):** Stronger variant adding byte-plane transpose by GGML block stride (`0..block_bytes-1`, e.g., 144 planes for `Q4_K`, 210 for `Q6_K`) before compression. In Section 5, this baseline is additionally upgraded along **Direction 2** to **Zstd-5**, **Zstd-19**, **per-byte-plane 32 KiB striped rANS** (using `gdelta-core::rans::encode`), hybrid `min(Zstd, rANS)`, and the **zero-overhead order-0 Shannon entropy floor per byte plane**.
- **Not Yet Benchmarked Locally:** `reminis` and `tenz` have not been executed locally. All comparative claims are scoped strictly to the baselines measured here.

---

## 2. Dataset Provenance & Cryptographic Hashes

All 14 smaller files (`dev_0.5b`, `dev_1.5b`, `neg_control`, `holdout_llama1b`) are hashed in [benchmarks/dataset_manifest.json](../benchmarks/dataset_manifest.json). The three `8B` files match their published Hugging Face Git-LFS SHA-256 OIDs byte-for-byte:

| Local File | Source Hugging Face Repository | Exact Size (Bytes) | Local & HF Git-LFS SHA-256 |
| :--- | :--- | :---: | :--- |
| `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` | `4,920,739,232` | `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c` |
| `Meta-Llama-3.1-8B-Instruct-abliterated-Q4_K_M.gguf` | `bartowski/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF` *(from `mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated`)* | `4,920,734,720` | `c6be866583f7bddb437b8ccd988fc499c98f1846934a1f3d48de7777313057cb` |
| `Meta-Llama-3.1-8B-Instruct-Q6_K.gguf` | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` | `6,596,011,424` | `33981adf6bae52c503fb5c24f72539010632f7ed290a56c1315a8cd50adca587` |

---

## 3. Forensic Provenance & Full-Matrix SVD of `8b_R1_llama31_ablit`

Direct BF16 safetensors inspection ([benchmarks/bf16_and_full_svd_8b.json](../benchmarks/bf16_and_full_svd_8b.json)) and exact full-matrix SVD (`eigvalsh(dW @ dW.T)`, zero row sampling) establish that **`mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated` was derived from Llama 3.0 (`Meta-Llama-3-8B-Instruct`), not Llama 3.1 (`Meta-Llama-3.1-8B-Instruct`).**

### 3.1 Bit-Exact BF16 Provenance Verification
All 65 unquantized RMSNorm tensors (`32` `input_layernorm` + `32` `post_attention_layernorm` + `model.norm`) and untouched layer-8 projections were fetched via HTTP Range requests from `mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated` (revisions `30826a4` [2024-07-26] and `main`), `unsloth/Meta-Llama-3.1-8B-Instruct` (Llama 3.1), and `unsloth/llama-3-8b-Instruct` (Llama 3.0), and compared against the unquantized F32 norm tensors inside the local bartowski GGUFs:

| Comparison Pair (BF16 / Unquantized F32) | Exact Norms (`/64`) | Max Abs Diff | `attn_norm` L0 / Med rel. L2 | `ffn_norm` L0 / Med rel. L2 | `output_norm` rel. L2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bartowski_ablit` (GGUF) vs. `mlabonne@30826a4` (BF16) | **`64/64`** | `0.000e+00` | `0.00000` / `0.00000` | `0.00000` / `0.00000` | `0.00000` |
| `bartowski_ablit` (GGUF) vs. `mlabonne@main` (BF16) | **`64/64`** | `0.000e+00` | `0.00000` / `0.00000` | `0.00000` / `0.00000` | `0.00000` |
| `bartowski_inst` (GGUF) vs. `unsloth/Llama-3.1-8B-Inst` (BF16) | **`64/64`** | `0.000e+00` | `0.00000` / `0.00000` | `0.00000` / `0.00000` | `0.00000` |
| **`bartowski_ablit` (GGUF) vs. `unsloth/Llama-3.0-8B-Inst` (BF16)** | **`64/64`** | **`0.000e+00`** | **`0.00000` / `0.00000`** | **`0.00000` / `0.00000`** | **`0.00000`** |
| **`mlabonne@main` (BF16) vs. `unsloth/Llama-3.0-8B-Inst` (BF16)** | **`64/64`** | **`0.000e+00`** | **`0.00000` / `0.00000`** | **`0.00000` / `0.00000`** | **`0.00000`** |
| `unsloth/Llama-3.1-8B-Inst` vs. `mlabonne@main` (BF16) | `0/64` | `1.875e-01` | `0.10140` / `0.01990` | `0.11385` / `0.02987` | `0.07837` |
| `unsloth/Llama-3.1-8B-Inst` vs. `unsloth/Llama-3.0-8B-Inst` (BF16) | `0/64` | `1.875e-01` | `0.10140` / `0.01990` | `0.11385` / `0.02987` | `0.07837` |

Independent layer-8 BF16 projection verification (`mlabonne@main`):
- `model.layers.8.self_attn.k_proj.weight` (`8,388,608 B`): exact SHA-256 match with Llama 3.0 (`49de55eaf27934bb9a7938e67f720a004c05898b3c29a7d1347394f100e515ae`).
- `model.layers.8.self_attn.v_proj.weight` (`8,388,608 B`): exact SHA-256 match with Llama 3.0 (`86d923b589bf6971cddfef9824794de4984e0de7ff995cb73b1c55c1060a6ea9`).
- `model.layers.8.self_attn.o_proj.weight` (`4096 × 4096`, `33,554,432 B` BF16):
  - vs. **Llama 3.0:** `rel_L2 = 0.02856`, `cos = 0.999561`, `top1 = 67.34%`, `top4 = 99.42%`, **`rank_50% = 1`**, **`rank_90% = 2 / 4,096`** (low-rank surgical abliteration of Llama 3.0).
  - vs. **Llama 3.1:** `rel_L2 = 0.17578`, `cos = 0.989905`, `top1 = 1.92%`, `rank_50% = 611`, `rank_90% = 1,933 / 4,096` (indistinguishable from `Llama-3.1 vs. Llama-3.0`: `rel_L2 = 0.17350`, `rank_50% = 636`, `rank_90% = 1,950 / 4,096`).
- **Separate RoPE config artifact:** `mlabonne` rev `30826a4` (2024-07-26) carried Llama-3.1 `rope_scaling` without `rope_theta`; `bartowski`'s GGUF uploaded 2024-07-28 (`llama.cpp b3472`) computed `rope_freqs.weight` with default `theta = 10,000` (max abs error `4.30e-7` over all 64 frequencies) vs. `theta = 500,000` (`6.88e-7`) on Instruct (`rope_theta = 500,000` was patched in `mlabonne` rev `2a23c51` on 2024-08-01).

### 3.2 Exact Full-Matrix GGUF SVD Across Pairs (Zero Row Sampling)

| Pair ID | Matrix (`shape`) | Types | Full-Matrix rel. L2 | `top1` Energy | `top16` Energy | `rank_50%` | `rank_90%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `05b_R1_ablit` | `blk.8.ffn_down` (`896×4864`) | `Q6_K->Q6_K` | `0.04173` | **`67.53%`** | `69.03%` | **`1`** | `403 / 896` |
| `15b_R1_ablit` | `blk.8.ffn_down` (`1536×8960`) | `Q6_K->Q6_K` | `0.04390` | **`71.34%`** | `72.19%` | **`1`** | `678 / 1536` |
| `holdout_R2_llama1b` | `blk.8.ffn_down` (`2048×8192`) | `Q6_K->Q6_K` | `0.18325` | `0.24%` | `2.90%` | `507` | `1,440 / 2,048` |
| `8b_R1_llama31_ablit` | `blk.0.ffn_down` (`4096×14336`) | `Q6_K->Q6_K` | `0.20261` | `0.89%` | `3.21%` | `1,155` | `3,030 / 4,096` |
| `8b_R1_llama31_ablit` | `blk.8.ffn_down` (`4096×14336`) | `Q4_K->Q4_K` | `0.22491` | `0.98%` | `2.73%` | `1,135` | `2,985 / 4,096` |
| `8b_R1_llama31_ablit` | `blk.16.ffn_down` (`4096×14336`) | `Q6_K->Q6_K` | `0.19844` | `1.02%` | `2.56%` | `1,142` | `2,995 / 4,096` |
| `8b_R1_llama31_ablit` | `blk.24.ffn_down` (`4096×14336`) | `Q6_K->Q6_K` | `0.20050` | `0.71%` | `2.16%` | `1,155` | `3,010 / 4,096` |
| `8b_R1_llama31_ablit` | `blk.8.attn_q` (`4096×4096`) | `Q4_K->Q4_K` | `0.20581` | `6.95%` | `10.64%` | `531` | `1,848 / 4,096` |
| `8b_R1_llama31_ablit` | `blk.8.ffn_up` (`14336×4096`) | `Q4_K->Q4_K` | `0.23258` | `0.15%` | `1.17%` | `1,174` | `3,016 / 4,096` |

**Reporting implication:** `8b_R1_llama31_ablit` is a cross-generation full-rank checkpoint transition (`Llama-3.1-8B-Instruct -> Llama-3.0-8B-Instruct-abliterated`), empirically matching `holdout_R2_llama1b` (`rel_L2 = 0.17–0.23`, `rank_90% ≈ 70–74%` of matrix rank). The clean parameter-scaling curve in this suite is cross-quantization `Q4_K_M -> Q6_K` (`26.28%` at 1B, `28.10%` at 1.5B, `31.20%` at 8B; `2.48×–2.52×` vs. `BlkXOR`).

---

## 4. Master 12-Pair Compression Table

All `gguf-delta` patches passed unmodified Rust verification (`100%` SHA-256 bit-exact reconstruction). In `v0.3.1`, `gguf-delta` matches `v0.3.0` and the Round 2 Python reference `cand_r2.py` to `0` bytes (`0.00%`) across `11/12` pairs and intentionally improves `05b_R3_awq_imat` (`98.68 MB` → `45.49 MB`) by allowing cross-name alias competition when a same-name tensor differs in quantization type ([benchmarks/v0_3_1_alias_update.json](../benchmarks/v0_3_1_alias_update.json), [benchmarks/strong_baselines_12pairs.json](../benchmarks/strong_baselines_12pairs.json), [benchmarks/phase3_rust_10pairs.json](../benchmarks/phase3_rust_10pairs.json), [benchmarks/phase3_rust_8b.json](../benchmarks/phase3_rust_8b.json), [benchmarks/pilot_results.json](../benchmarks/pilot_results.json)).

| Pair ID | Empirical Regime | Target Size | `base_zstd(-9)` (Standalone) | `base_xet_cdc` (Local Sim.) | `base_zstd_patch` (Whole File) | `base_zstd_tensor_patch` | `base_bitx_zipnn_xor` (Alg.) | `base_ggml_block_xor` (Alg.) | **`gguf-delta` (`v0.3.1` `GDL2 v2`)** | vs. Strongest Measured Baseline | vs. `base_xet_cdc` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `05b_R3_awq_imat` | Re-quant (untied→tied, *sym. alias*)† | 397.8 MB | 96.76% | 62.54% | 61.96% | 94.26% | 36.88%† | **35.51%†** *(33.48% Z19)* | **11.44%** (`45.49 MB`) | **`3.11×`** *(BlkXOR Z3; `2.93×` Z19; `2.86×` rANS)* | `5.47×` |
| `05b_R1_ablit` | Surgical abliteration | 397.8 MB | 96.76% | 62.53% | 61.80% | 55.19% | 28.31% | 26.47% | **9.55%** (`37.99 MB`) | `2.77×` *(BlkXOR Z3; `2.54×` Z19; `2.42×` rANS)* | `6.55×` |
| `05b_R1_josie` | SFT + untied head *(sym. alias)* | 491.4 MB | 97.05% | 69.45% | 68.77% | 91.41% | 41.81%* | **39.61%*** *(37.70% Z19)* | **8.69%** (`42.70 MB`) | **`4.34×`** *(BlkXOR Z19; `4.56×` Z3; `4.26×` rANS)* | `7.99×` |
| `05b_R2_base_inst` | Base → Instruct | 397.8 MB | 96.76% | 97.06% | 96.41% | 95.39% | 65.30% | 62.51% | **40.50%** (`161.11 MB`) | `1.54×` *(BlkXOR Z3)* | `2.40×` |
| `15b_R1_ablit` | Surgical abliteration | 986.0 MB | 97.69% | 78.80% | 78.43% | 71.55% | 30.35% | 30.09% | **11.18%** (`110.25 MB`) | `2.69×` *(BlkXOR Z3)* | `7.05×` |
| `15b_R2_base_inst` | Base → Instruct | 986.0 MB | 97.73% | 98.09% | 97.63% | 92.93% | 37.99% | 37.26% | **15.01%** (`147.96 MB`) | `2.48×` *(BlkXOR Z3)* | `6.54×` |
| `15b_R3_q4_to_q6` | Cross-quant (`Q4→Q6`) | 1.273 GB | 99.43% | 71.89% | 71.71% | 71.67% | 71.67% | 69.78% | **28.10%** (`357.63 MB`) | `2.48×` *(BlkXOR Z3)* | `2.56×` |
| `R_neg_uncorr` | Negative control | 14.7 MB | 100.00% | 100.05% | 100.00% | 100.00% | 100.00% | 98.92% | **98.84%** (`14.54 MB`) | `1.00×` *(no bloat)* | `1.01×` |
| `holdout_R2_llama1b` | Holdout 1B (Base→Inst) | 807.7 MB | 97.88% | 98.15% | 97.71% | 97.58% | 71.71% | 68.98% | **48.40%** (`390.96 MB`) | `1.43×` *(BlkXOR Z3; `1.40×` Z19; `1.37×` rANS)* | `2.03×` |
| `holdout_R3_llama1b_q6` | Holdout 1B (`Q4→Q6`) | 1.022 GB | 99.37% | 83.16% | 76.25% | 74.93% | 67.90% | 66.13% | **26.28%** (`268.54 MB`) | `2.52×` *(BlkXOR Z3; `2.50×` Z19; `2.51×` rANS)* | `3.16×` |
| `8b_R1_llama31_ablit` | Scale 8B (`Llama-3.1→3.0-ablit`) | 4.921 GB | 98.19% (`4.832G`) | 98.43% (`4.843G`) | *ERR 42 (>2 GiB)* | 98.23% (`4.834G`) | 71.24% (`3.506G`) | 68.18% (`3.355G`) | **48.55%** (`2.389 GB`) | `1.40×` *(BlkXOR Z3; `1.35×` rANS, -845 MB)* | `2.03×` *(-2.454 GB)* |
| `8b_R3_llama31_q4_to_q6` | Scale 8B (`Q4→Q6`) | 6.596 GB | 99.86% (`6.587G`) | 80.95% (`5.339G`) | *ERR 42 (>2 GiB)* | 80.79% (`5.329G`) | 80.79% (`5.329G`) | 78.59% (`5.184G`) | **31.20%** (`2.058 GB`) | **`2.52×`** *(BlkXOR Z3; `2.51×` rANS, -3.117 GB)* | `2.59×` *(-3.282 GB)* |

*\*`05b_R1_josie` uses symmetric cross-name aliasing (`target.output.weight` == `base.token_embd.weight`, `Q8_0`, `144,643,072 B`): `205,475,413 B` BitX Z3; `194,633,019 B` BlkXOR Z3 (`4.56×`); `185,269,105 B` BlkXOR Z19 (`4.34×`). With alias off on both sides, BlkXOR Z3 is `329,199,446 B` vs. Rust `--no-alias` `179,736,809 B` (`1.83×`, saving `149.46 MB`).*  
*†`05b_R3_awq_imat` uses symmetric cross-name aliasing (`base.output.weight` `Q8_0` == `target.token_embd.weight`, `144,643,072 B`) on both sides in `v0.3.1`: `146,704,300 B` BitX Z3 (`36.88%`); `141,278,063 B` BlkXOR Z3 (`35.51%`, `3.11×`); `133,205,855 B` BlkXOR Z19 (`33.48%`, `2.93×`); `129,964,921 B` BlkXOR per-plane rANS (`32.67%`, `2.86×`); `127,534,957 B` Shannon LB (`32.06%`, `2.80×`) vs. `gguf-delta v0.3.1` `45,493,573 B` (`11.44%`). With alias disabled on both sides (matching `v0.3.0` / `--no-alias` name-first policy), `gguf-delta` is `98,684,231 B` (`24.81%`) vs. `275,844,490 B` BlkXOR Z3 (`69.34%`, `2.80×`) and `246,482,359 B` whole-file `zstd-patch` (`61.96%`, `2.50×`).*

---

## 5. Two-Way Entropy Decomposition (Small + 8B Pairs, Unified Rust Encoder)

To isolate how much of `gguf-delta`'s gain comes from its **contextual rANS backend** versus its **weight-space prediction, rank permutation, and tile layout**, we performed a two-way entropy ablation across 7 pairs including both 8B pairs ([benchmarks/entropy_ablation_small.json](../benchmarks/entropy_ablation_small.json), [benchmarks/entropy_ablation_8b.json](../benchmarks/entropy_ablation_8b.json)):

- **Direction 1 (Downgrade `gguf-delta` to pure Zstd):** Using an isolated build of the same Rust encoder (`z5_rans_on` verified `0`-byte identical to unmodified `gguf-delta.exe`), both header rANS and rank rANS are disabled (`rans_calls == 0`) at Zstd levels `3` and `5`. Every patch passes unmodified `gguf-delta.exe verify -j 16 --expected-target-sha256`, and all Zstd-only 8B patches additionally pass full `apply -j 16` + external Python SHA-256 verification.
- **Direction 2 (Upgrade `base_ggml_block_xor`):** Using a multithreaded Rust harness reproducing `strong_baselines_12pairs.json` `BlkXOR Zstd-3` to `0` bytes on all 7 pairs, `BlkXOR` is upgraded to **Zstd-5**, **Zstd-19** (5 smaller pairs), **per-byte-plane 32 KiB striped rANS** (calling `gdelta_core::rans::encode` independently on each byte plane `0..stride-1`), hybrid `min(Zstd, rANS)`, and the **zero-overhead order-0 Shannon entropy lower bound per byte plane**.

### 5.1 Unified Two-Way Comparison Table

| Pair ID | `gguf-delta` Default (`Z5+rANS`) | `gguf-delta` Pure `Zstd-3` (`rans=0`) | `gguf-delta` Pure `Zstd-5` (`rans=0`) | `BlkXOR` `Zstd-3` | `BlkXOR` `Zstd-5` | `BlkXOR` `Zstd-19` | `BlkXOR` Per-Plane `rANS` | `BlkXOR` Shannon LB (0-ovh) | **Dir. 1: Same `Zstd-3`** | **Dir. 1: Same `Zstd-5`** | **Dir. 2: Default vs. `BlkXOR rANS`** | **Dir. 2: Default vs. Shannon LB** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `05b_R1_josie` *(sym. alias)* | `42.70 MB` | `75.11 MB` | `72.25 MB` | `194.63 MB` | `194.81 MB` | `185.30 MB`* | `182.03 MB` | `180.42 MB` | **`2.59×`** | **`2.70×`** | **`4.26×`** | **`4.23×`** |
| `05b_R3_awq_imat` *(name-first)* | `98.68 MB` | `142.71 MB` | `137.02 MB` | `275.84 MB` | `276.44 MB` | `267.35 MB` | `265.34 MB` | `262.83 MB` | **`1.93×`** | **`2.02×`** | **`2.69×`** | **`2.66×`** |
| `05b_R1_ablit` | `37.99 MB` | `64.13 MB` | `61.50 MB` | `105.31 MB` | `105.61 MB` | `96.43 MB` | `91.92 MB` | `90.33 MB` | **`1.64×`** | **`1.72×`** | **`2.42×`** | **`2.38×`** |
| `holdout_R2_llama1b` | `390.96 MB` | `486.03 MB` | `483.04 MB` | `557.14 MB` | `561.37 MB` | `547.53 MB` | `536.16 MB` | `531.31 MB` | **`1.15×`** | **`1.16×`** | **`1.37×`** | **`1.36×`** |
| `holdout_R3_llama1b_q6` | `268.54 MB` | `340.91 MB` | `330.53 MB` | `675.67 MB` | `674.96 MB` | `672.30 MB` | `673.42 MB` | `667.32 MB` | **`1.98×`** | **`2.04×`** | **`2.51×`** | **`2.49×`** |
| **`8b_R1_llama31_ablit`** | **`2.389 GB`** | **`3.000 GB`** | **`2.994 GB`** | `3.355 GB` | `3.392 GB` | — | `3.234 GB` | `3.216 GB` | **`1.12×`** | **`1.13×`** | **`1.35×`** | **`1.35×`** |
| **`8b_R3_llama31_q4_to_q6`** | **`2.058 GB`** | **`2.586 GB`** | **`2.508 GB`** | `5.184 GB` | `5.182 GB` | — | `5.175 GB` | `5.158 GB` | **`2.00×`** | **`2.07×`** | **`2.51×`** | **`2.51×`** |

*\*Full 7-layout Zstd-19 on `05b_R1_josie` (`pilot_results.json`) is `185,269,105 B` (`4.34×`); top-2-layout Zstd-19 (`entropy_ablation_small.json`) is `185,299,541 B` (`4.34×`). Table 5.1 preserves the unmodified `v0.3.0` (`name-first`) entropy ablation for `05b_R3_awq_imat`; in `v0.3.1` with symmetric cross-name aliasing enabled on both sides (`v0_3_1_alias_update.json` + `entropy_ablation_small.json` `alias_on`), `gguf-delta` default drops to `45.49 MB` vs. `141.28 MB` `BlkXOR Z3` (**`3.11×`**), `133.21 MB` `BlkXOR Z19` (**`2.93×`**), `129.96 MB` `BlkXOR Per-Plane rANS` (**`2.86×`**), and `127.53 MB` `BlkXOR Shannon LB` (**`2.80×`**).*

### 5.2 Header-rANS vs. Contextual Rank-rANS Decomposition on 8B (`Zstd-5`)

| Pair ID | Default (`Z5 + hdr + rank rANS`) | `--no-hdr-rans` Only | `--no-rank-rans` Only | Both OFF (`Pure Zstd-5`, `rans=0`) | Header-rANS Share | Rank-rANS Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `8b_R1_llama31_ablit` | `2,389,032,170 B` (`48.55%`) | `2,415,283,779 B` (`+26.25 MB`) | `2,967,487,536 B` (`+578.46 MB`) | `2,993,736,541 B` (`+604.70 MB`) | **`4.3%`** | **`95.7%`** |
| `8b_R3_llama31_q4_to_q6` | `2,057,665,852 B` (`31.20%`) | `2,079,902,945 B` (`+22.24 MB`) | `2,485,926,383 B` (`+428.26 MB`) | `2,508,163,362 B` (`+450.50 MB`) | **`4.9%`** | **`95.1%`** |

Note on Direction 1 interpretation: disabling rANS also removes the phase/scale context model coupled to it; tile splitting, predictor selection, and framing still differ between `gguf-delta` and `BlkXOR`.

---

## 6. Throughput, Peak Memory (`diff` & `apply`), and Determinism

Memory is OS `PeakWorkingSetSize` (`WS`) and `PeakPagefileUsage` (`Commit`) measured via Win32 `GetProcessMemoryInfo` on isolated child processes.

| Pair ID | Target Size | `diff -j1` WS | `diff -j8` (MB/s / WS / Commit) | `diff -j16` (MB/s / WS) | `apply -j1` (MB/s / WS) | `apply -j8` (MB/s / WS) | `apply -j16` (MB/s / WS / Commit) | `verify -j16` (MB/s / WS) | Determinism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R_neg_uncorr` | 14.7 MB | — | `45.5` / `315.9M` / `389.0M` | — | — | `157.8` / `45.7M` | `241.2` / `65.5M` / `246.2M` | `289.6` / `65.1M` | Verified |
| `05b_R3_awq_imat` *(v0.3.1)* | 397.8 MB | `55.9M` | `29.3` / `183.3M` / `381.1M` | `29.3` / `188.5M` | `57.5` / `12.5M` | `160.0` / `34.6M` | `210.9` / `58.7M` / `246.2M` | `259.0` / `57.6M` | `j1 == j8 == j16 == strict` |
| `05b_R1_ablit` | 397.8 MB | `55.0M` | `53.8` / `182.6M` / `383.5M` | — | `68.3` / `12.7M` | `215.6` / `35.3M` | `277.1` / `59.1M` / `246.2M` | `322.0` / `58.9M` | `j1 == j8 == strict` |
| `05b_R1_josie` | 491.4 MB | — | `54.0` / `296.2M` / `398.5M` | — | — | `211.1` / `37.8M` | `285.4` / `64.5M` / `246.2M` | `321.9` / `63.6M` | Verified |
| `05b_R2_base_inst` | 397.8 MB | — | `46.0` / `333.1M` / `412.0M` | — | — | `204.2` / `41.0M` | `270.3` / `71.1M` / `246.2M` | `312.1` / `69.9M` | Verified |
| `15b_R1_ablit` | 986.0 MB | `55.5M` | `49.7` / `305.9M` / `400.2M` | `50.2` / `378.6M` | `59.5` / `12.5M` | `222.7` / `34.2M` | `285.6` / `56.9M` / `246.2M` | `324.8` / `56.1M` | `j1 == j8 == j16 == strict` |
| `15b_R2_base_inst` | 986.0 MB | — | `49.5` / `316.0M` / `404.4M` | — | — | `225.8` / `34.6M` | `286.3` / `57.2M` / `246.2M` | `335.7` / `56.0M` | Verified |
| `15b_R3_q4_to_q6` | 1.273 GB | — | `102.3` / `291.0M` / `399.7M` | `97.9` / `357.7M` | `66.6` / `12.4M` | `244.5` / `33.5M` | `314.8` / `55.7M` / `246.2M` | `364.6` / `54.5M` | `j8 == j16` |
| `holdout_R2_llama1b` | 807.7 MB | — | `49.1` / `318.3M` / `407.3M` | `47.5` / `393.0M` | `24.2` / `13.8M` | `113.9` / `38.0M` | `128.7` / `63.6M` / `246.2M` | `224.3` / `63.1M` | `j8 == j16` |
| `holdout_R3_llama1b_q6` | 1.022 GB | — | `49.1` / `306.7M` / `396.9M` | — | `42.2` / `13.6M` | `224.7` / `36.5M` | `249.2` / `60.7M` / `246.2M` | `363.6` / `59.8M` | Verified |
| `8b_R1_llama31_ablit` | 4.921 GB | — | `37.2` / `317.5M` / `402.7M` | `35.6` / `393.3M` | `16.5` / `13.8M` | `111.6` / `39.0M` | `125.2` / `65.5M` / `246.2M` | `128.2` / `64.8M` | `j8 == j16` |
| `8b_R3_llama31_q4_to_q6` | 6.596 GB | — | `75.4` / `295.4M` / `398.3M` | `73.2` / `365.9M` | `27.9` / `13.4M` | `175.4` / `34.6M` | `186.9` / `56.9M` / `246.2M` | `215.9` / `55.9M` | `j8 == j16` |

### 6.1 Controlled Fixed-Payload Memory Scaling
Repacking `64` identical `Q4_K -> Q6_K` tiles (`1,024 × 1,024` weights each; exact `36 MiB` base, `52.5 MiB` target, `4,096 B` GGUF header) into `64`, `8`, or `1` tensor isolates tensor-size scaling from worker concurrency ([benchmarks/pilot_results.json](../benchmarks/pilot_results.json)):

| Tensor Count | Tiles / Tensor | Largest Target Tensor (MiB) | `diff -j1` WS (MiB) | `diff -j8` WS (MiB) | `diff -j8` Commit (MiB) | `verify -j8` WS (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `1` | `0.82` | `39.53` | `39.95` | `64.46` | `28.39` |
| `8` | `8` | `6.56` | `45.09` | `280.34` | `392.19` | `28.38` |
| `1` | `64` | `52.50` | `48.19` | `281.62` | `392.24` | `28.37` |

Working memory for quantized tensor data is bounded by the tile cap (`MAXE = 2^20` weights in `wire.rs`) multiplied by active worker slots admitted per tensor (`Slot::new` / `admitted` in `encoder.rs`, with spill-to-disk for multi-tile histories), plus GGUF index/metadata and codec contexts. Larger scales (e.g., `70B`) have not been measured.

---

## 7. Orthogonal Feature Ablation Matrix (83 Real-Model Runs)

Measured during Round 2 freeze validation on the identical `GDL2 v2` codec ([benchmarks/r2_ablations.json](../benchmarks/r2_ablations.json), [benchmarks/r2_holdout_results.json](../benchmarks/r2_holdout_results.json); 65 Dev runs + 18 Holdout runs; 100% SHA-256 verified). Values report `patch_bytes(flag_disabled) - patch_bytes(full)`; positive `+MB` indicates net end-to-end byte savings after all side-info and table overhead.

| Ablation Flag (Disabled Mechanism) | `05b_R1_ablit` (`37.99M`) | `05b_R1_josie` (`42.70M`) | `05b_R3_awq_imat` (`98.70M`) | `15b_R1_ablit` (`110.25M`) | `15b_R3_q4_to_q6` (`357.63M`) | Holdout `llama1b` R2 (`390.96M`) | Holdout `llama1b` Q6 (`268.54M`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `--no-phase` *(Phase-conditioned ranks)* | `+8.30M` (+21.9%) | `+10.66M` (+25.0%) | `+11.41M` (+11.6%) | `+33.83M` (+30.7%) | `+9.29M` (+2.6%) | `+13.81M` (+3.5%) | `+8.46M` (+3.2%) |
| `--no-hdr-pred` *(Header prediction)* | `+4.37M` (+11.5%) | `+6.72M` (+15.7%) | `+9.30M` (+9.4%) | `+32.99M` (+29.9%) | `+26.94M` (+7.5%) | `+15.43M` (+4.0%) | `+27.32M` (+10.2%) |
| `--no-hdr-rans` *(Unpacked header rANS)* | `+0.74M` (+1.9%) | `+0.97M` (+2.3%) | `+1.59M` (+1.6%) | `+7.24M` (+6.6%) | `+3.59M` (+1.0%) | `+3.90M` (+1.0%) | `+3.62M` (+1.4%) |
| `--no-hdr-anchor` *(Two-stage true-half anchor)* | `+0.28M` (+0.7%) | `+0.26M` (+0.6%) | `+0.97M` (+1.0%) | `+3.62M` (+3.3%) | `+3.90M` (+1.1%) | `+2.82M` (+0.7%) | `+3.32M` (+1.2%) |
| `--no-large-stripe` *(32 KiB rANS stripe)* | `+0.62M` (+1.6%) | `+0.86M` (+2.0%) | `+0.87M` (+0.9%) | `+2.30M` (+2.1%) | `+1.95M` (+0.5%) | `+2.18M` (+0.6%) | `+1.70M` (+0.6%) |
| `--no-phase9` *(9-bin phase refinement)* | `+0.58M` (+1.5%) | `+0.69M` (+1.6%) | `+0.53M` (+0.5%) | `+1.78M` (+1.6%) | `+0.05M` (+0.01%) | `+0.18M` (+0.05%) | `+0.22M` (+0.08%) |
| `--no-alias` *(Cross-name tensor aliasing)* | `+0.00M` | `+137.04M` (+320.9%) | `+0.00M` | `+0.00M` | `+0.00M` | — | — |
| `--no-lowrank` *(Low-rank SVD `w3`)* | `+2.96M` (+7.8%) | `+11.95M` (+28.0%) | `+0.11M` (+0.1%) | `+16.32M` (+14.8%) | `+0.00M` | `+5.67M` (+1.5%) | `+0.00M` |
| `--no-affine` *(Row×Col affine gains `w2`)* | `+0.00M` | `+0.00M` | `+42.23M` (+42.8%) | `+0.00M` | `+0.00M` | — | — |
| `--no-kv-diff` *(GGUF KV exact reuse)* | `+1.67M` (+4.4%) | `+1.66M` (+3.9%) | `+1.66M` (+1.7%) | `+1.66M` (+1.5%) | `+1.67M` (+0.5%) | *(in `combined_off`: +2.12M)* | *(in `combined_off`: +2.12M)* |
| `--no-scale-ctx` *(Relative grid-scale context)* | `+0.02M` (+0.05%) | `+0.02M` (+0.04%) | `+0.42M` (+0.43%) | `+0.01M` (+0.01%) | `+0.34M` (+0.10%) | — | — |
| `combined_off` *(All 11 disabled)* | `+18.63M` (+49.0%) | `+169.91M` (+397.9%) | `+59.59M` (+60.4%) | `+84.32M` (+76.5%) | `+40.35M` (+11.3%) | `+39.81M` (+10.2%) | `+39.10M` (+14.6%) |

---

## 8. Conformance, Cross-Implementation Interop & Static Checks

- **Build & Static Analysis:** `cargo fmt --all -- --check`, `cargo build --offline --locked --workspace --release`, and `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` pass with zero warnings.
- **Test Suites:** `27/27` unit tests, `16/16` §9 wire conformance & alias-competition tests, `tests/test_interop.py`, and `tests/test_decoder_modes.py` (`1,386` forced `(bt, t, hm)` tuples across all 64 quantization type pairs, all 11 CLI ablation flags, and `j1 == j4 == j8` determinism) pass 100%.
- **Real-Model Bidirectional Interop:** Rust-encoded `15b_R1_ablit` and `holdout_R3_llama1b_q6` decoded bit-exactly via the Python Round 2 reference; Python-encoded `05b_R1_josie` decoded bit-exactly via `gguf-delta apply -j 8`.
