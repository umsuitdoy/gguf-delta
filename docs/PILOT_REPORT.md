# GGUF sidecars on Windows 11: acquisition pilot

**Two real Hub/Xet controls, two verified GDL2 v2 patches, 15 local acquisition checks, and a live Hub/Xet sidecar replay (B-cold and E-corrupt).** Both patch paths restored the pinned targets byte-for-byte. Missing and wrong bases selected the full download; a verified destination triggered zero transfers; corrupt and interrupted patches were rejected before apply. Sections 2–3 report the original loopback HTTP matrix and analytical projections; Section 5 adds the live Hub/Xet sidecar measurements from a private Hugging Face model repository.

## 1. What crossed the network: cold Hub/Xet controls (A)

Both controls used huggingface_hub 2.7.0 with hf_xet 1.8.2 (observed `xet_get`, not an HTTP/LFS fallback). Each began with a separate empty transfer root on E:. The live target was downloaded even though an exact local copy existed. Each downloaded copy was independently checked against the pinned Git-LFS SHA-256 and byte length, then removed. Status: both passed.

| Target | Xet transfer B | Restored B | Host RX B | Host TX B | Download s | Through SHA s | CPU s | RSS MiB | Commit MiB | Temp B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama 8B | 6,590,309,089 | 6,596,011,424 | 6,845,930,082 | 317,731,309 | 130.765 | 136.480 | 48.031 | 1,954.164 | 1,978.758 | 6,596,239,673 |
| Qwen 0.5B | 485,634,924 | 491,402,624 | 507,642,954 | 24,721,045 | 15.159 | 15.673 | 4.125 | 494.270 | 516.969 | 491,457,117 |

**Counters have different scopes.** The Xet column is the final `group_report.total_transfer_bytes_completed` for the file, not reconstruction progress. Host RX/TX are the busiest receiving adapter’s byte deltas from `psutil.net_io_counters(pernic=True)` across the download. They include unrelated host traffic and protocol overhead; interfaces were not added together. Process I/O counters in the JSON also mix network and disk I/O. There was no packet capture, so application-attributable packet-layer `wire_bytes` is null. These values cannot establish Hub storage savings.

Download includes metadata and client bookkeeping; through-SHA and process CPU include the independent target hash. Windows process peaks are PeakWorkingSetSize and PeakPagefileUsage. Temporary disk reports sampled logical bytes, not physical SSD writes. A is one observation per target; background work, including a separate Qwen preparation during the 8B control, can affect elapsed times. Preparation timings are not treated as isolated codec benchmarks.

## 2. What the client did: local HTTP ledger (B–E)

One request stream at a time, real files, no external traffic from the fixture. Each request used a fresh transfer/staging directory. The server accepted exactly the response-body bytes counted by the client; headers, TCP and TLS are excluded. CPU covers the wrapper process (including its loopback fixture thread) and children. RSS and private commit sum the sampled process tree; short spikes may be missed and shared pages can be counted twice. Temporary disk is wrapper staging occupancy by logical file size, excluding inputs, fixture setup, permanent patch files and the destination after publication.

| Pair / case | Path | GETs / applies | Body B | Wall s | CPU s | RSS MiB | Commit MiB | Temp B | Wasted B | Wasted s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama 8B B-cold | patch | 1/1 | 2,057,665,852 | 69.637 | 230.828 | 77.023 | 149.422 | 8,653,677,276 | 0 | 0.000 |
| Llama 8B B-warm | patch | 1/1 | 2,057,665,852 | 61.035 | 220.672 | 77.301 | 148.688 | 8,653,677,276 | 0 | 0.000 |
| Llama 8B C-missing | full | 1/0 | 6,596,011,424 | 42.651 | 25.750 | 77.840 | 46.121 | 6,596,011,424 | 0 | 0.000 |
| Llama 8B C-wrong | full | 1/0 | 6,596,011,424 | 52.674 | 35.344 | 78.133 | 46.102 | 6,596,011,424 | 0 | 0.000 |
| Llama 8B D | cached | 0/0 | 0 | 10.258 | 9.734 | 41.148 | 24.094 | 0 | 0 | 0.000 |
| Llama 8B E-corrupt | full | 2/0 | 8,653,677,276 | 63.088 | 40.469 | 78.305 | 46.270 | 6,596,011,424 | 2,057,665,852 | 17.848 |
| Llama 8B E-truncate | full | 2/0 | 7,624,844,350 | 61.212 | 37.188 | 77.852 | 45.859 | 6,596,011,424 | 1,028,832,926 | 11.207 |
| Qwen 0.5B B-cold | patch | 1/1 | 42,698,269 | 5.829 | 16.859 | 78.895 | 149.758 | 534,100,893 | 0 | 0.000 |
| Qwen 0.5B B-warm | patch | 1/1 | 42,698,269 | 4.736 | 15.328 | 79.039 | 149.410 | 534,100,893 | 0 | 0.000 |
| Qwen 0.5B C-missing | full | 1/0 | 491,402,624 | 3.824 | 2.312 | 77.621 | 46.176 | 491,402,624 | 0 | 0.000 |
| Qwen 0.5B C-wrong | full | 1/0 | 491,402,624 | 5.043 | 3.125 | 77.672 | 46.438 | 491,402,624 | 0 | 0.000 |
| Qwen 0.5B D | cached | 0/0 | 0 | 0.723 | 0.625 | 40.711 | 24.719 | 0 | 0 | 0.000 |
| Qwen 0.5B E-corrupt | full | 2/0 | 534,100,893 | 4.768 | 3.047 | 77.441 | 46.488 | 491,402,624 | 42,698,269 | 1.050 |
| Qwen 0.5B E-truncate | full | 2/0 | 512,751,758 | 4.941 | 3.094 | 77.402 | 46.504 | 491,402,624 | 21,349,134 | 1.064 |

**Every row passed** an extra independent output check after wrapper timing, and every staged directory was empty or removed. C-wrong changed one bit in a private same-size base copy. D measured a verified existing destination, including its SHA read. E-corrupt flipped one bit in the received patch; E-truncate closed the connection at half its size. E charges the failed attempt through cleanup before the full fallback. A previously good destination would short-circuit as D, not download a bad patch. Separate native tests exercise rollback and preservation.

### Matched-base overhead, seconds

| Pair / B | Lookup + hash | Stage write | Patch SHA | Apply | Output SHA | Publish | Other | A measured | Body read | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama 8B B-cold | 6.910 | 1.041 | 2.943 | 38.828 | 9.468 | 0.003 | 0.702 | 59.895 | 9.742 | 69.637 |
| Llama 8B B-warm | 0.001 | 1.212 | 3.021 | 37.624 | 10.051 | 0.004 | 0.488 | 52.402 | 8.633 | 61.035 |
| Qwen 0.5B B-cold | 0.503 | 0.029 | 0.066 | 3.726 | 0.775 | 0.002 | 0.457 | 5.560 | 0.269 | 5.829 |
| Qwen 0.5B B-warm | 0.001 | 0.020 | 0.067 | 3.474 | 0.672 | 0.001 | 0.309 | 4.545 | 0.191 | 4.736 |

A measured = wrapper total wall minus only time inside HTTP response-body reads. This keeps real staging writes, process launch, validation, full apply, independent output verification, fsync, atomic rename and cleanup. Other is the unrounded residual, including setup, locking, worker startup and teardown. Transfer and disk work can overlap; this is a serial planning estimate, not pure compute. Warm pre-hashed the exact base outside the measured interval and reused its process-local identity; cold did not. Neither flushes the OS page cache. The codec still verifies the base. The wrapper’s reported download time includes process overhead, network setup and staging, not just the body read. These are separate runs, so timing noise outside lookup can dominate the warm/cold difference.

**One rate-limited sanity run only:** Qwen B-cold at a 100 Mbps server cap. The measured 42,698,269 B response took 3.909 s for the download phase and 9.094 s end to end; SHA-256 passed. It is not a measured speedup over a rate-limited full file.

## 3. Sensitivity projections, not observed throttled speedups

With an exact base already local, a serial model gives saved seconds = 8(F − D)/(R × 10⁶) − A, and crossover R* = 8(F − D)/(A × 10⁶) in decimal Mbps. D is the measured loopback patch body. The primary planning scenario uses the observed Xet transfer counter for F. The consistent HTTP scenario uses the measured full HTTP body for F, e.g. C-missing. Both assume identical effective rate on both paths, no overlap, no charge for acquiring the base and no extra cost for the control’s own final hash. Negative values favor the full-file path under those assumptions. No 8B throttling sweep was run.

### Observed Xet F vs local HTTP D (mixed transports, not live-vs-live)

| Pair / B | F bytes | D bytes | A s | R* Mbps | 50 saved s | 100 saved s | 300 saved s | 1000 saved s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama 8B B-cold | 6,590,309,089 | 2,057,665,852 | 59.895 | 605.4 | +665.33 | +302.72 | +60.98 | -23.63 |
| Llama 8B B-warm | 6,590,309,089 | 2,057,665,852 | 52.402 | 692.0 | +672.82 | +310.21 | +68.47 | -16.14 |
| Qwen 0.5B B-cold | 485,634,924 | 42,698,269 | 5.560 | 637.3 | +65.31 | +29.87 | +6.25 | -2.02 |
| Qwen 0.5B B-warm | 485,634,924 | 42,698,269 | 4.545 | 779.7 | +66.32 | +30.89 | +7.27 | -1.00 |

### HTTP body F vs HTTP body D (consistent payload basis)

| Pair / B | F bytes | D bytes | A s | R* Mbps | 50 saved s | 100 saved s | 300 saved s | 1000 saved s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama 8B B-cold | 6,596,011,424 | 2,057,665,852 | 59.895 | 606.2 | +666.24 | +303.17 | +61.13 | -23.59 |
| Llama 8B B-warm | 6,596,011,424 | 2,057,665,852 | 52.402 | 692.9 | +673.73 | +310.67 | +68.62 | -16.09 |
| Qwen 0.5B B-cold | 491,402,624 | 42,698,269 | 5.560 | 645.6 | +66.23 | +30.34 | +6.41 | -1.97 |
| Qwen 0.5B B-warm | 491,402,624 | 42,698,269 | 4.545 | 789.8 | +67.25 | +31.35 | +7.42 | -0.96 |

## 4. Provenance and rerun

Windows 11, Python 3.14.7, prebuilt gguf-delta v0.3.1, 8 threads. Binary SHA-256 `c25e333309601f7caa451a98490e1f97beeab8884e262e50c8e56c88bc58319d`. Each file was matched to public HF API metadata by immutable commit, Git-LFS SHA-256 and size. Xet/CAS identifiers are not substitutes for these hashes. The target-only Qwen control was independent of base choice. The final pair is the local `05b_R1_josie` (Instruct imat → Josiefied); both are Q4_K_M, but it is not a controlled single-weight edit.

### Llama 8B

Base: [bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/blob/bf5b95e96dac0462e2a09145ec66cae9a3f12067/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf), 4,920,739,232 B. Commit `bf5b95e96dac0462e2a09145ec66cae9a3f12067`; SHA-256 `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c`.

Target: [bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q6_K.gguf](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/blob/bf5b95e96dac0462e2a09145ec66cae9a3f12067/Meta-Llama-3.1-8B-Instruct-Q6_K.gguf), 6,596,011,424 B. Commit `bf5b95e96dac0462e2a09145ec66cae9a3f12067`; SHA-256 `33981adf6bae52c503fb5c24f72539010632f7ed290a56c1315a8cd50adca587`.

Patch: `llama.gdelta`, 2,057,665,852 B; SHA-256 `701025ea5ca84e3e5c3fdef8c50cfcbb45c0c067f9816657521714411ba4fd96`. Native verify and independent apply-to-file round trip passed.

### Qwen 0.5B

Base: [bartowski/Qwen2.5-0.5B-Instruct-GGUF/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/blob/41ba88dbac95fed2528c92514c131d73eb5a174b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf), 397,808,192 B. Commit `41ba88dbac95fed2528c92514c131d73eb5a174b`; SHA-256 `6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653`.

Target: [mradermacher/Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1-GGUF/Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1.Q4_K_M.gguf](https://huggingface.co/mradermacher/Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1-GGUF/blob/3e1a68d4d473e90dc1aacdea8ae8920a24fa96cb/Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1.Q4_K_M.gguf), 491,402,624 B. Commit `3e1a68d4d473e90dc1aacdea8ae8920a24fa96cb`; SHA-256 `fe5f53c305323a2e68ad7a2e1f5e593e5ddae3d2d569a0f94662d48e59442dcf`.

Patch: `qwen.gdelta`, 42,698,269 B; SHA-256 `b7913fd52a536e3d11401833b35345c75fa9a00efe2778f260689c5ed666e101`. Native verify and independent apply-to-file round trip passed.

Raw: [live A](../benchmarks/live_xet_case_a.json), [combined data and formulas](../benchmarks/pilot_hf_xet_results.json), [Llama receipt](../benchmarks/pilot_hf_xet_windows_llama.json), [Qwen receipt](../benchmarks/pilot_hf_xet_windows_qwen.json). Per-pair checkpoints record the complete CLI JSON and wrapper measurements. The initial controls and preparation ran in separate resumable steps; the following command performs both and the unthrottled matrix anew from the release copy. It will make new full target downloads.

```powershell
.\.venv-pilot\Scripts\python.exe -B -m pilot.run_pilot_hf_xet --pair all --data-dir "E:\SProject\gguf-delta\data" --gguf-delta-bin .\bin\gguf-delta.exe --cache-dir .work\hf_cache --staging-dir .work\staging --threads 8 --mode all
```

## 5. Live Hub/Xet sidecar replay (B-cold and E-corrupt)

The staged patches (`llama.gdelta`, `qwen.gdelta`) and manifests were uploaded to a private Hugging Face model repository (`umsuitday/gguf-delta-pilot-private`, immutable commit `b04a20faee369190232d286f608c71d7095d06f9`, kept private to avoid publicly redistributing Llama-derived residual weights). Both pairs then ran `B-cold` and `E-corrupt` against the live Hub via `huggingface_hub 2.7.0` and `hf_xet 1.8.2` (`run_id = live_xet`, isolated cold transfer caches on `E:`, read-only local bases from `E:\SProject\gguf-delta\data`, 8 threads, one observation per condition). Raw ledger: [live sidecar merged](../benchmarks/pilot_hf_xet_live_xet_merged.json) ([Llama](../benchmarks/pilot_hf_xet_live_xet_llama.json), [Qwen](../benchmarks/pilot_hf_xet_live_xet_qwen.json)).

| Pair / case | Transport | Xet transfer B | Wall s | Fetch s | Non-fetch s | CPU s | RSS MiB | Commit MiB | Temp B | Wasted B / s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama 8B A (control) | live Xet full | 6,590,309,089 | 136.480 | 130.765 | 5.714 | 48.031 | 1,954.16 | 1,978.76 | 6,596,239,673 | 0 / 0.000 |
| Llama 8B B-cold | live Xet patch | 2,058,147,058 | 78.011 | 41.271 | 36.739 | 159.766 | 1,344.88 | 1,721.56 | 8,653,677,276 | 0 / 0.000 |
| Llama 8B E-corrupt | live Xet patch → full | 8,648,456,147 | 175.850 | 163.918 | 11.932 | 41.734 | 1,929.35 | 1,958.77 | 6,596,231,812 | 2,058,147,058 / 53.696 |
| Qwen 0.5B A (control) | live Xet full | 485,634,924 | 15.673 | 15.159 | 0.514 | 4.125 | 494.27 | 516.97 | 491,457,117 | 0 / 0.000 |
| Qwen 0.5B B-cold | live Xet patch | 42,701,580 | 13.367 | 8.507 | 4.860 | 18.781 | 147.31 | 148.80 | 534,100,893 | 0 / 0.000 |
| Qwen 0.5B E-corrupt | live Xet patch → full | 528,336,504 | 20.905 | 19.880 | 1.025 | 6.547 | 476.02 | 539.95 | 491,455,564 | 42,701,580 / 5.298 |

All four live rows passed independent post-run SHA-256 verification with zero staging leftovers.

* **Llama 8B live Xet vs live Xet:** Xet transfer dropped by **68.77%** (`4,532,162,031 B` saved, `3.20×` smaller transfer; `2,058,147,058 B` vs `2,057,665,852 B` raw patch). End-to-end wall time dropped from **136.480 s** (cold Case A, ~99 minutes earlier at `403.2 Mbps`) to **78.011 s** (**−42.8%**, `58.47 s` saved; `398.9 Mbps` effective patch fetch). Comparing against the immediately adjacent live full fallback inside `E-corrupt` (`116.822 s` fetch + `5.171 s` SHA + `0.156 s` publish = **122.149 s** at `451.3 Mbps`), live `B-cold` was still **44.14 s faster (−36.1%, 1.57×)**. Live `B-cold` non-fetch breakdown: `3.825 s` base lookup/SHA, `1.648 s` patch SHA, `25.705 s` apply, `5.431 s` output SHA, `0.130 s` publish/cleanup/other (`36.739 s` total; lower than Section 2's `59.895 s` loopback overhead because this standalone run had less host contention and `patch_fetch` includes `hf_xet` staging writes). Trade-offs: higher client CPU (`159.77 s` vs `48.03 s`) and peak temp disk (`8.65 GB` vs `6.60 GB`), while peak RSS was lower (`1,344.9 MiB` vs `1,954.2 MiB`) because `hf_xet` dominated memory over `gguf-delta`.
* **Qwen 0.5B live Xet vs live Xet:** Xet transfer dropped by **91.21%** (`442,933,344 B` saved, `11.37×` smaller transfer). End-to-end wall time dropped from **15.673 s** (Case A; adjacent live full fallback in `E-corrupt` was **15.595 s**) to **13.367 s** (**−14.7%**, `2.31 s` saved). Although transfer bytes fell over 11×, cold Xet startup/auth latency on the 42.7 MB patch (`8.507 s` in `B-cold` vs `4.776 s` on the second fetch in `E-corrupt`) plus `4.860 s` local work (`0.310 s` lookup/SHA, `0.098 s` patch SHA, `3.791 s` apply, `0.647 s` output SHA, `0.014 s` other) absorbed most of the wall-time gain.
* **Live E-corrupt scope:** `E-corrupt` downloaded each hosted patch over live Xet, flipped one bit in a private local copy before verification, rejected the patch (`apply_calls = 0`), cleaned staging, and recovered bit-exact targets via live Xet full downloads. It demonstrates live rollback/fallback cost, not a naturally occurring Hub corruption event.
* **Still unmeasured:** backend Hub CAS unique storage `U(P | S ∪ {T})`, packet-layer network attribution, multi-run variance, and population-wide exact-base hit rates. Existing full GGUFs remain unchanged.
