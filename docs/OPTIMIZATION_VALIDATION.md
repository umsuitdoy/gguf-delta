# Optimization validation (2026-12-24)

## Scope and source identity

The comparison baseline throughout is the published-code commit `6634cce4a9304426df1ba94ad3af05ad0c9b0ca2`. The promoted numerical/codec implementation is the accepted cumulative research candidate `260eb9d2e07ce72af0ef0593ee7073a864304bf8` plus runtime CPU-feature guard corrections `cceacf7431dcb0db1e3700e12b98704c05f570c2` and the test-only Rust 1.99 Clippy adjustments from `f6547fd22749e4a8d57e036e5f5d9a79d9124c94`. Production source is unchanged from the independently benchmarked native CI commit `d0f65c80b55d3dd9a8b960623d22943cc553aa79`. The temporary validation workflow is separate from the normal project CI/release workflows.

Changes include reuse of header/rank predictions, elimination of redundant prefix replay, portable fixed-width rank processing and bounded reverse rANS emission, plus guarded SSE4.1, AVX, AVX2 and AVX-512 numerical kernels where the CPU and OS admit the required feature chain. Arithmetic order and rounding are preserved, with no fast-math/FMA contraction; scalar/portable fallbacks remain. The GDL2 v2 wire format, dependencies and compression policy are unchanged. These are cumulative tests, not an attribution of savings to individual changes or proof of speedup on every model or machine.

## Windows (native x64, real local laptop; 8 workers)

Intel Core i7-13650HX (20 logical CPUs), Windows 11, Rust 1.99.0 MSVC, bundled Zstd 1.5.7, identical locked build settings. The pinned Llama 3.1 8B Instruct pair was downloaded/materialized once, with independently verified SHA-256 before measurement. Input files were warmed outside each timing. Both source and the corresponding target validation used the hashes below.

| Workload | Original wall | Optimized wall | Wall saved | Original CPU | Optimized CPU | CPU saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sico 0.8B forward diff (2 pairs) | 8.330 s | 7.038 s | 15.51% | 36.000 s | 30.945 s | 14.04% |
| Sico 0.8B forward verify (2 pairs) | 3.105 s | 2.030 s | 34.63% | 14.141 s | 7.734 s | 45.30% |
| Llama 3.1 8B forward diff (1 pair) | 55.611 s | 41.414 s | 25.53% | 322.734 s | 232.797 s | 27.87% |
| Llama 3.1 8B forward verify (2 pairs) | 25.252 s | 15.789 s | 37.47% | 140.461 s | 74.945 s | 46.64% |

The Sico A/B uses the unguarded cumulative research candidate `260eb9d`; the safety-patched build separately passed exact Sico patch/verify parity. The 8B comparison uses that safety-patched build. Diff and verify used warm ABBA order where two pairs exist. The Sico encoder CPU pair varied from 0.31% slower to 28.27% faster; its two wall pairs improved by 4.45% and 26.51%. The 8B verify pairs both improved wall time (36.96% and 37.99%) and CPU (46.26% and 47.03%). Its encode used only one BA pair to avoid unnecessary large-model writes and is exploratory, not a precision estimate.

For 8B, the two encoded outputs were identical to the 2,057,665,852-byte historical patch. One optimized full apply produced the exact 6,596,011,424-byte Q6 file (32.955 s wall; 144.469 CPU s), independently hashed; there was no baseline full-apply timing in that test. Median verify peak working set decreased from 35.49 to 34.07 MB. One-pair encode peak working set changed from 309.56 to 310.40 MB. Verify is not synonymous with writing a restored model. Windows process I/O counters measure logical traffic, not SSD/NAND wear.

**Pinned inputs and historical patches:**

| Model/pin | File | Bytes | SHA-256 |
| :--- | :--- | ---: | :--- |
| [Sico-GUI-0.8B-GGUF, 67245b61](https://huggingface.co/bartowski/Sico-GUI-0.8B-GGUF/tree/67245b61b8f9eaef23383d9c0bfa7a696e35fa54) | Sico-GUI-0.8B-Q4_K_M.gguf | 505,121,184 | `eb7dd6f74da5ffb056e825131e7eaf7f3a7d225dabfab216a1b540696521dde6` |
| same revision | Sico-GUI-0.8B-Q6_K.gguf | 661,076,384 | `a3364252ceb0152c346c7d8bf33f9d13eb2a71f2550f5747b49c95455adfd3c4` |
| same inputs, forward | historical patch | 197,319,472 | `66439e7607bb62c05d22c1d7e9e21a8a4a2f9596cc0280e796eba2d736a32216` |
| [Meta-Llama-3.1-8B-Instruct-GGUF, bf5b95e9](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/tree/bf5b95e96dac0462e2a09145ec66cae9a3f12067) | Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf | 4,920,739,232 | `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c` |
| same revision | Meta-Llama-3.1-8B-Instruct-Q6_K.gguf | 6,596,011,424 | `33981adf6bae52c503fb5c24f72539010632f7ed290a56c1315a8cd50adca587` |
| same inputs, forward | historical patch | 2,057,665,852 | `701025ea5ca84e3e5c3fdef8c50cfcbb45c0c067f9816657521714411ba4fd96` |

## Linux and macOS native hosted verification (3 workers)

[GitHub Actions run 51612319097](https://github.com/umsuitdoy/gguf-delta/actions/runs/51612319097) completed successfully on exact commit `d0f65c8`. This was the corrected run: distinct baseline and candidate binaries were independently identified, isolated in separate intermediate/target directories and built with stock Rust 1.99.0 and locked bundled Zstd. Timings from the earlier run with a shared build-cache identity problem are excluded.

Sico-GUI-0.8B at the immutable revision/hashes above was tested in both directions. This matrix reports per-operation medians of two interleaved pairs (ABBA) for diff/verify and one AB correctness/timing pair for full apply. CPU means process user+system seconds.

| Native host | Direction / operation | A → B wall s | Wall saved | A → B CPU s | CPU saved |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Linux x86-64 (AVX-512, SHA-NI) | forward diff | 15.172 → 8.668 | 42.87% | 36.225 → 18.573 | 48.73% |
| Linux x86-64 | forward verify | 8.179 → 2.955 | 63.87% | 19.547 → 6.502 | 66.74% |
| Linux x86-64 | reverse diff | 12.343 → 8.002 | 35.17% | 30.454 → 18.991 | 37.64% |
| Linux x86-64 | reverse verify | 7.049 → 2.732 | 61.24% | 16.124 → 5.903 | 63.39% |
| macOS Intel x86-64 (AVX2) | forward diff | 27.871 → 20.402 | 26.80% | 52.031 → 38.335 | 26.32% |
| macOS Intel x86-64 | forward verify | 13.116 → 9.188 | 29.95% | 25.721 → 16.649 | 35.27% |
| macOS Intel x86-64 | reverse diff | 21.317 → 16.480 | 22.69% | 46.248 → 34.823 | 24.70% |
| macOS Intel x86-64 | reverse verify | 11.689 → 8.799 | 24.72% | 22.247 → 14.995 | 32.60% |
| macOS ARM64 (portable) | forward diff | 24.470 → 17.230 | 29.59% | 44.108 → 31.367 | 28.89% |
| macOS ARM64 | forward verify | 10.623 → 10.170 | 4.26% | 17.380 → 16.318 | 6.11% |
| macOS ARM64 | reverse diff | 19.434 → 18.492 | 4.85% | 37.056 → 33.497 | 9.60% |
| macOS ARM64 | reverse verify | 9.480 → 9.127 | 3.72% | 15.147 → 13.925 | 8.07% |

All 24 repeated matched CPU comparisons improved and 23/24 matched wall comparisons improved. The single adverse wall observation was an ARM64 reverse verify (+1.08% wall, −5.42% CPU); the second pair improved both. These are limited same-host results, not an extrapolation to all systems, models or ARM instructions. All six full-apply pairs independently checked exact target bytes and SHA-256; their timing samples were single pairs and are not promoted as stable apply performance estimates.

Jobs: [Linux x86-64](https://github.com/umsuitdoy/gguf-delta/actions/runs/51612319097/job/159527382681), [macOS Intel](https://github.com/umsuitdoy/gguf-delta/actions/runs/51612319097/job/159527382421), [macOS ARM64](https://github.com/umsuitdoy/gguf-delta/actions/runs/51612319097/job/159527382699). Public per-run timing annotations underlie this table; downloadable full test artifacts may require repository access and expire. No claim of independently inspecting those artifact ZIPs is made here.

## Correctness and reproduction

- Guarded Windows x64: 46 Rust unit tests and 16 conformance tests passed (3 optional unit tests ignored). The independent pinned Round-2 Python/C99 interoperability suite passed, including all 64 quantization type pairs, nonfinite input, strict guard/error paths, no partial output and all 11 ablations. See [tests/test_interop.py](../tests/test_interop.py).
- All three native hosted jobs passed Rust unit/conformance tests, formatting, fatal Clippy, supplementary unsafe source checks and real pinned-model assertions. Each direction exercised identical literal auto and strict patches between A and B, target SHA verification, full reconstruction with independent SHA-256, actual strict guard execution satisfying the 100.5% standalone Zstd-9 bound, and old-binary cross-verify of a new candidate strict patch. Across the six host×direction combinations there were 78 successful CLI invocations (60 diff/verify/apply timing observations and 18 strict checks). Strict-guard timing is not included in performance claims. The hosted Sico matrix does not replace the independent wire conformance/interoperability suites.
- The code retains the original wire format and integrity checks. Published exactness here covers these tested workloads and fixtures, not a blanket promise that every possible old/new binary or compression-library build emits identical bytes for every input.

The exact native POSIX benchmark harness is [benchmarks/release_validation/ab.py](../benchmarks/release_validation/ab.py), preserved from the successful CI commit. To reproduce, build the baseline and candidate in **separate** checkouts and separate Cargo intermediate/target directories with `cargo build --workspace --release --locked`, and copy the two executables to an isolated `bins/` directory (names `original`, `candidate`). Verify their SHA-256 digests differ and check the input hashes above. Use a **fresh disposable data directory** containing only the two inputs named `base.gguf`, `target.gguf`: the harness creates and removes temporary patch and reconstructed files inside that directory. Use a new output directory for logs. This harness requires native Linux/macOS, Python 3.11+ and the platform `/usr/bin/time`. It does not download models or publish anything.

```sh
python3 benchmarks/release_validation/ab.py bins data results --threads 3
```

The harness hashes outputs, runs ABBA diff/verify in both directions, one AB full apply per direction, and strict checks. Ensure ample space and avoid unnecessary full-model runs to limit storage writes. Historical compression ratios and throughput measurements elsewhere in this repository remain labeled with the original measured build. New validation is a performance/safety comparison, not a rerun of every legacy compression benchmark.
