# Q6_K predictor fusion: Windows MSVC A/B

Baseline: release commit 6634cce. Candidate: the decoder change in this commit.
Both were built in release mode for x86_64-pc-windows-msvc with Rust 1.99.0 and the locked workspace dependencies.

Pair: bartowski/Sico-GUI-0.8B-GGUF, revision 67245b61b8f9eaef23383d9c0bfa7a696e35fa54, Q4_K_M -> Q6_K. Reference target: 661,076,384 bytes, SHA-256 a3364252ceb0152c346c7d8bf33f9d13eb2a71f2550f5747b49c95455adfd3c4. Both executables applied the same baseline-generated 197,319,472-byte delta (SHA-256 66439e7607bb62c05d22c1d7e9e21a8a4a2f9596cc0280e796eba2d736a32216). The fused route qualifies for 628 of 719 QUANT records, covering 516,096,000 target bytes (78.1% of the complete file).

Three alternating baseline/candidate pairs per worker count, after a verify warm-up for each binary. Wall time includes apply and its internal validation, not the independent post-run file hash. All 12 reconstructed files matched the reference SHA-256 independently.

| Workers | Baseline median | Candidate median | Lower wall time | Median peak working set |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12.57380 s | 12.23035 s | 2.73% | 14.332 -> 14.391 MiB |
| 8 | 3.30830 s | 3.18435 s | 3.75% | 42.043 -> 42.141 MiB |

See [the individual runs](sico_08b_predictor_fusion_msvc.jsonl). One laptop (Core i7-13650HX), one pair, no 8B or other OS timings. The change removes the second weight prediction on the covered path, not the fit. It reserves 64 KiB more arena storage per worker; wire and integrity checks are unchanged. Other modes retain the generic decoder.
