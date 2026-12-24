# Benchmark & Verification Logs

This directory preserves the unmodified JSON logs backing the historical release measurements in [README.md](../README.md) and [docs/BENCHMARKS.md](../docs/BENCHMARKS.md). The later native optimization results and their CI links are documented in [docs/OPTIMIZATION_VALIDATION.md](../docs/OPTIMIZATION_VALIDATION.md). The reproducible POSIX validation harness is [release_validation/ab.py](release_validation/ab.py). No model weight files (`.gguf`) or patches (`.gdelta`) are committed here; input model provenance is pinned via SHA-256 hashes in [dataset_manifest.json](dataset_manifest.json) and [docs/BENCHMARKS.md](../docs/BENCHMARKS.md).

## Included Files

| File | Contents |
| :--- | :--- |
| `dataset_manifest.json` | File sizes, tensor type breakdowns, and SHA-256 digests for the 14 smaller GGUF files (`0.5B`, `1.5B`, `1B` holdout, synthetic negative control) and suite definitions. |
| `strong_baselines_12pairs.json` | Baseline byte-size accounting across all 12 pairs (`base_zstd(-9)`, `base_xet_cdc` local simulation, `base_zstd_patch`, `base_zstd_tensor_patch`, `base_bitx_zipnn_xor`, `base_ggml_block_xor`). |
| `phase3_rust_10pairs.json` | Native Rust `gguf-delta` v0.3.0 measurements across the 10 Dev, Negative Control, and 1B Holdout pairs (sizes, byte ledgers, throughput, Win32 Peak Working Set & Commit, determinism, and external SHA-256 checks). |
| `phase3_rust_8b.json` | Native Rust `gguf-delta` v0.3.0 measurements on both `8B` pairs (`4.92 GB` and `6.60 GB`), including `-j 1`/`-j 8`/`-j 16` throughput, memory, and determinism checks. |
| `pilot_results.json` | Consolidated verification record covering: symmetric aliasing on `05b_R1_josie`, 4-pair Python Zstd-3 control, 6-run controlled fixed-payload memory scaling (`1`, `8`, `64` tiles/tensor), and historical `rope_theta` (`b3472`) diagnostics. Also records SHA-256 hashes of `strong_baselines_12pairs.json`, `phase3_rust_10pairs.json`, `phase3_rust_8b.json`, and `dataset_manifest.json`. |
| `entropy_ablation_small.json` | Two-way entropy decomposition on 5 smaller pairs (`05b_R1_josie`, `05b_R3_awq_imat`, `05b_R1_ablit`, `holdout_R2_llama1b`, `holdout_R3_llama1b_q6`) using the unified Rust encoder (`Zstd-3`/`Zstd-5`, `rans_calls == 0`) and upgraded `BlkXOR` (`Zstd-3`, `Zstd-5`, `Zstd-19`, per-byte-plane 32 KiB striped rANS, hybrid, and zero-overhead order-0 Shannon lower bound). |
| `entropy_ablation_8b.json` | Two-way entropy decomposition on both `8B` pairs (`8b_R1_llama31_ablit`, `8b_R3_llama31_q4_to_q6`), including separate `--no-hdr-rans` and `--no-rank-rans` splits and external SHA-256 verification via unmodified `gguf-delta`. |
| `bf16_and_full_svd_8b.json` | Bit-exact BF16 safetensors RMSNorm comparison (`64/64` norms + `model.norm`), layer-8 `k_proj`/`v_proj` SHA-256 checks, full-matrix BF16 `o_proj` SVD, and full-matrix GGUF SVD (`dW @ dW.T`, zero row sampling) proving `mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated` was derived from Llama 3.0. |
| `v0_3_1_alias_update.json` | Native Rust `gguf-delta` v0.3.1 verification log recording the cross-name alias fix on `05b_R3_awq_imat` (`98.68 MB` → `45.49 MB`, `-j 1`/`-j 8`/`-j 16`/`strict` determinism, Win32 Peak WS/Commit, external SHA-256 check, `--no-alias` parity), `0`-byte parity verification across all 9 other smaller pairs and `8b_R3_llama31_q4_to_q6`, and `8b_R1_llama31_ablit` structural audit. |
| `r2_ablations.json` | Round 2 orthogonal ablation matrix (65 Dev runs across 11 encoder flags on `Qwen2.5-0.5B` and `Qwen2.5-1.5B`). |
| `r2_holdout_results.json` | Round 2 locked cross-architecture holdout evaluation and 18 holdout ablation runs on `Llama-3.2-1B`. |

## Hash Integrity Chain

The three primary Phase 3 (`v0.3.0`) logs and `dataset_manifest.json` are preserved byte-for-byte unmodified so their SHA-256 digests continue to match the `provenance` section recorded in `pilot_results.json`:

- `dataset_manifest.json`: `8c9100a5b712aa65b9bb20e5096f6db321fd9f46f827c6c224e8d21bb87932ea`
- `strong_baselines_12pairs.json`: `0aee7d91e6e80a278a1fbcfea768a5cb1a08da8fa8decac7ae80d235060d3022`
- `phase3_rust_10pairs.json`: `6b260472923b2c08bbf1b04be448a38bd9cd1ba29ff7fda51c0e7bf8f4dbd74c`
- `phase3_rust_8b.json`: `ce7d6672ea427dfe3ea146c00eadbcf582373fa5065b2bc79bd3338eaddd70bf`

## Reproducing the Comparative Baselines

The local baseline numbers in `strong_baselines_12pairs.json` and `entropy_ablation_*.json` can be reproduced on any GGUF pair with:

- [../tools/bench_baselines.py](../tools/bench_baselines.py) — Python suite covering `base_zstd(-9)`, `base_xet_cdc`, `base_zstd_patch`, `base_zstd_tensor_patch`, `base_bitx_zipnn_xor`, `base_ggml_block_xor`, and order-0 Shannon entropy floor per byte plane (`--allow-alias`, `--shannon`).
- [../crates/gdelta-core/examples/baseline_bench.rs](../crates/gdelta-core/examples/baseline_bench.rs) — Zero-dependency multithreaded Rust suite (`cargo run --release --locked --example baseline_bench -- <base> <target> --allow-alias --zstd19`) covering `BitX`, `BlkXOR` (`Zstd-3/5/19`), per-byte-plane 32 KiB striped rANS (`gdelta-core::rans::encode`), hybrid `min(Zstd, rANS)`, and Shannon LB.
