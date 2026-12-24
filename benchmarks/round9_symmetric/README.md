# Single-pass symmetric analytical headers (isolated experiment)

Basis: `7fbf264`, independently of W3 factor widening. Nothing here changes the encoder, wire format, release branch or authentication of data. This is a decoder optimization of native lossless quantized GGUF restoration, not a change to the represented model.

## Exact operation change

For a legal QUANT record with target Q4_0, Q5_0 or Q8_0 and an analytical half (header mode 2, 6 or 10, differing only in half entropy coding), let N be its weight count. In the two-pass implementation, the header pass called `Tile::predict` for N base weights, discarded all its outputs, and the rank pass recomputed those same N predictions. The fused route calls the same predictor on only N weights, not 2N. It computes exactly one 2-byte true target header per 32 weights, as before. Every legal row and rANS-stripe boundary is a multiple of both block sizes. It does not change the number of rank symbols, weaken rank validation or approximate numerical values.

* Each entry is sanitized **before** selecting its signed peak: signed zeros and nonfinites become +0; finite values are clamped to ±2^60. Strict magnitude comparison preserves the earliest maximum in input order, including ties introduced by clamping. The existing binary16 conversion is applied to peak / −8, peak / −16, or abs(peak) / 127 respectively.
* W0..W3 and all legal base types go through the same predictor and preserve its binary64 operation ordering. Row-relative offsets and stripe-relative decoder state are not shifted. The independent half entropy stream is fully decoded as before. The true half bits are recovered from the predicted half and the two byte-plane deltas. The original `restore_chunk` reconstructs the target grid **from that true half**, applies unchanged rANS/raw rank handling, and packs the physical block.
* Header scratch becomes at most 16 live stack bytes per 256 weights instead of filling/rereading 2N/32 bytes of tile header storage. The arena reservation is unchanged (other records still require it); this is not a guaranteed process-RSS reduction. No per-weight or per-worker heap allocation was added.

## Conformance and limits

An exhaustive mode matrix for these targets covers all 8 base types, 4 weight modes and 12 legal rank modes (1,152 combinations). Constructed targets include half sign, tiny, max-finite and exceptional bit patterns. Genuine target bytes and the unchanged two-pass path act as independent output oracles. Additional tests cross rows at both 8,192/32,768-symbol stripes with a short tail, test all W3 ranks 1/2/4/8/16, and reject malformed rank data, lengths and truncations. This is coverage of mode combinations, **not** exhaustive coverage of all possible input bytes. The normal workspace correctness run passed (43 core, 16 conformance; six earlier tests ignored before adding the opt-in real kernel gate).

## First real-host screening gate

Inputs were already present. No models downloaded and no reconstructed target written. For Qwen 0.5B real patch SHA `b7913fd52a536e3d11401833b35345c75fa9a00efe2778f260689c5ed666e101`, 462 eligible records cover 267,717,632 / 491,402,624 output bytes. The separate Qwen 1.5B cross-quant patch has zero eligible records; do not benchmark it to claim a speedup for this path.

The three largest eligible strata comprise 247,317,840 output bytes. Two records per stratum were fixed at the first and third quartiles by archive order. Linux x86-64 cloud, AMD EPYC 9V74, one pinned logical CPU, same release test executable and bundled Zstd on both arms, input bytes in memory; one warm pair, six alternating pairs of three decodes each. All outputs matched literally before and after every timed batch. Measures end-to-end QUANT record decoding, including half, side and rank streams, but not file I/O, queueing or whole-target hashing.

| Base → target, predictor | CPU reduction (paired median) | Wall reduction |
|---|---:|---:|
| Q5_0 → Q5_0, W1 | 27.07% | 27.26% |
| Q8_0 → Q5_0, W3 | 34.25% | 34.25% |
| Q5_0 → Q5_0, W0 | 27.44% | 27.54% |

All six paired differences were positive in all three strata. One large positive W0 outlier does not drive the median. Total harness process peak RSS 8,832 KiB, shared by both arms (not an arm-specific memory delta). `eligible_cpu.json` and `eligible_raw.log` preserve aggregate and raw observations; run `python analyze.py eligible_raw.log --whole-cpu 6.981102` to reproduce the aggregation.

Weighting the three sampled strata by their actual byte totals gives ~30.0% less eligible CPU. Assuming representative cost-per-byte within each sampled stratum and crediting zero savings everywhere else, this projects ~1.29 CPU-s in a historical 6.98 CPU-s single-worker verify (~18.5%). This is a projection with sampling and host noise, not a full-verify result, not a guarantee on Windows, and not cumulative with W3 factor caching. The two candidates overlap on W3 records and must be tested against each other if stacked.
