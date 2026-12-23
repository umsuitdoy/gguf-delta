# Round 2 SVD projection candidate — bounded cloud research

Baseline source: Windows optimize branch commit `e69cb289d7a9df1c14444525e9f689c8ae939fc3`, same source tree as integrated cloud `931ded2`. No change to release/main, no push, no new download, no laptop writes. Linux cloud only, Rust 1.100.1. Production CLI comparison built release --offline --locked, system Zstandard 1.5.7, normal RUSTFLAGS, thin LTO and codegen-units=1 on both.

## Method and exactness

The low-rank sketch asks for D·Z and Dᵀ·Q twice each. At a maximum-size 1,048,576-weight tile and ell=20 this is 80 million multiply/add pairs. Expose the fixed 20-lane array and independent per-lane accumulators to the optimizer; keep D·Z output accumulator local across the 128-column panel. Original panel/row/column traversal and each lane's accumulation order are unchanged. No FMA, fast math, changed reduction, sketch approximation, omitted pass, or predictor/patch format change. On x86-64 when AVX (including OS vector state support) is detected, use the same checked safe Rust loop in the existing strict_x86 target-feature wrapper. Else fixed safe fallback; generic path if ell differs from 20. No new unsafe memory access. No extra worker allocation or table, local 160-byte array only (optimized to registers on tested compiler). D, Q and Z derive from earlier validated finite numerical data; no new special-value assumptions or shortcut. Explicit ell==20 guard ensures a future MAX_ELL change won't route mismatched dimensions.

Disassembly of production release: D·Z inner loop holds five 4xf64 YMM accumulators, on each update separate vmulpd then vaddpd instructions. Dᵀ·Q similarly unrolled. No fused multiply/add. Initial portable-only specialization also used 10 XMM accumulation registers.

Functional screening compiled via direct rustc -O system Zstd: **5/5 focused weight_fit tests passed**, one ignored performance test separately performed; tests included signed-zero/subnormal inputs, multiple shapes and partial 128-column panels, exact q/z bits for both projection directions in generic/fixed/dispatched functions, exact two-pass lowrank sketch states and serialized factors for ranks 1,2,4,8,16, and existing actual W3 shortlists. This is not Windows or ARM validation.

## RAM projection screening

Three shapes at 1,048,576 weights each, deterministic signed random f64 matrices (including signed zeros/subnormals). Same test binary, rotate generic/fixed/dispatched every repetition, warmup excluded, 7 timed repetitions per variant, median operation wall time. Check exact q/z bits after each triplet. Runtime AVX detection true. Total screen 2.06 s. Portable fixed gain alone is limited; dispatch passes >30% time-reduction gate on all six cases:

| Shape | D matrix direction | Generic ms | Fixed ms | AVX ms | AVX reduction |
|---|---|---:|---:|---:|---:|
| 1024×1024 | D·Z | 15.919 | 12.851 | 9.494 | 40.36% |
| 1024×1024 | Dᵀ·Q | 16.193 | 14.584 | 9.077 | 43.95% |
| 512×2048 | D·Z | 16.719 | 13.541 | 10.435 | 37.59% |
| 512×2048 | Dᵀ·Q | 15.341 | 14.055 | 10.380 | 32.34% |
| 256×4096 | D·Z | 16.882 | 14.740 | 9.225 | 45.36% |
| 256×4096 | Dᵀ·Q | 16.464 | 15.462 | 11.019 | 33.07% |

This is a kernel result only, not SVD, whole fit or entire codec speed.

## Single bounded CLI screen, exact patch and target

Same authentic pinned Sico-GUI-0.8B-GGUF revision `67245b61b8f9eaef23383d9c0bfa7a696e35fa54`, pre-existing Q4_K_M→Q6_K five tensor subset, 10 tiles. Base 6,156,128 bytes SHA a29c910e47f31040f6019ee7e391154b390b74ec26812a21ca3c30b01eb8fdcb; target 8,595,232 bytes SHA f8dd73e84a8273230804d66e2792d3a2cf5d442b9e4817eb14df33edfd86e96b. -j1, guard auto, same isolated CPU affinity #2 for both processes. Each run creates patch in tmpfs only; independent SHA excluded from timed wall and subprocess CPU. Two pairs AB and BA, no additional repeated full-model measurements. All 4 patches exactly 3,067,555 bytes SHA 99c3c40ae49c3ae7f47cc85ef0466c2cc34b88f641ead1f53d6fac8d39ec9eac, all ten records W1. Candidate CLI verify exact target succeeds with externally pinned expected SHA.

| Pair | Baseline wall s | Candidate wall s | Baseline CPU s | Candidate CPU s | CPU reduction |
|---|---:|---:|---:|---:|---:|
| A/B | 1.161894 | 0.907864 | 1.148486 | 0.905522 | 21.15% |
| B/A | 0.922403 | 0.874437 | 0.918410 | 0.871666 | 5.09% |

Both improve, but baseline first run CPU was ~25% higher than second, so the first pair and average are inflated by variability. Interpret the second pair as a small provisional ~5% CPU-time reduction on this specific warm subset, consistent with independently measured projection headroom; do not claim aggregate 14% reduction. Prior profile had three genuine full SVD calls out of ten fits, none chosen, illustrating utility even when rank shortlist loses. No full-model benchmark or other-pair speed claim; real wider model validation needed before release.

In addition recreated the deterministic true W3 rank-4 Q8_0 fixture from existing conformance synthetic_matrix: both baseline and candidate emitted one WM3 QUANT record and exactly 3,144-byte patch SHA 6031f72d47bc241424af52f66e6354eedafe30696f15d491298cb1be1330c549; candidate verify exact target SHA e55be1aee03b77cf93f4edab06ece602453071bc3b00331fcae013fb84bdd9e9. Timings ~12 ms CPU not used to infer speed. No output persisted on disk.

Recommend keep as isolated researched optimization candidate (strong per-kernel evidence + two paired positive small-encode screens, exact actual W3 and real patches), **not a release or full-model performance claim**. Consider combining with other independently validated exact candidates only after integration/compatibility checks. A cheap sample that does not invoke full SVD is not representative of this optimization; effects depend on ell20 sketches actually run, and CPU architecture/frequency/bandwidth.

