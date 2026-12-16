# Independent Windows pilot audit

**Verdict: the two cold controls, all 15 local trials, 140 native tests, and 4 live Hub/Xet sidecar trials (B-cold and E-corrupt for both pairs) passed.** The data support a client-side acquisition pilot with measured live Xet transfer and end-to-end wall-time savings on the tested Windows link, not a backend Hub storage claim. The sidecars were uploaded to a private HF test repo for live replay; the forum reply draft is kept locally outside this branch.

## Checks and evidence

| Check | Outcome |
|---|---|
| Release integrity | **PASS.** With optional Git locks disabled, `git status --short` returned no entries (exit 0) in `E:\SProject\gguf-delta-release`. HEAD remained `6634cce4a9304426df1ba94ad3af05ad0c9b0ca2`. Every relative path and SHA-256 in both 21-file `crates/` trees matched both initial inventories. |
| Binary and data | **PASS.** The copied executable reports `gguf-delta 0.3.1 (GDL2 v2)`; both binary hashes are `c25e333309601f7caa451a98490e1f97beeab8884e262e50c8e56c88bc58319d`. No rebuild. Independently reread and hashed all four read-only GGUFs and both patches. Sizes, hashes, envelope identities, ordered record coverage, record counts, native verify/apply results and independently hashed outputs agree. No model downloads during audit. |
| Windows gate | **PASS.** 140 passed in 31.62 s, no skips. Both requested pytest modules ran offline in the existing venv with the copied binary. The A–E negative-control matrix ran on the actual local files; both hashes matched before and after. Faults, low disk, malformed inputs, hard timeouts, previous output preservation, concurrent publication and cache immutability were exercised. |
| Cache layout | **PASS with platform qualification.** Added a regression for HF 2.7 shared shards, wrong bytes of the right length and rejected writes to the adjacent shared store. Windows denied symlink creation (error 1314); ordinary copied snapshots and direct shared/legacy blob paths passed. A native two-symlink chain was **not** verified on this Windows account. |
| Workspace | **PASS within inspected scope.** Pilot cache, temp, venv and staging paths are in the E: copy. After cleanup: no `.gguf` in `.work`, zero bytes in staging, 28,673 B of control receipts in `.work/hf_cache`. No model-size payload in scratch. Default C: HF cache held 335,699 B, all predating the pilot. No new ≥1 GB file at the top of the default user temp directory. C: free space was 19,392,462,848 B before and 19,389,378,560 B at this check. This is an artifact/configuration check, not a filesystem trace or a claim that Windows made no unrelated C: writes. |
| Provenance and arithmetic | **PASS.** All four 40-hex model revision pins, paths, sizes and SHA-256s match the recorded API provenance, validated manifests, runner constants and paired receipts. Checked each cell of all five [report](docs/PILOT_REPORT.md) tables against [live A](benchmarks/live_xet_case_a.json), [combined results](benchmarks/pilot_hf_xet_results.json) and both original per-pair receipts. Recomputed the eight crossovers and 32 sensitivity values before rounding. No new Hub request was used for this review. |
| Range example | **PASS.** Checked the [integration notes](docs/HUB_INTEGRATION_NOTES.md) against frozen Rust framing, limits, hash checks and the synthetic reproduction. A 1 MiB request at offset 1,000,000 spans two 860,160-byte outputs with 1,179,648 base bytes in the example. The hypothetical indexed 1,484 patch bytes do not include a trusted index or integrity proof. Stock apply/verify still process the whole file. |
| Interruption policy | **QUALIFIED.** Truncated or corrupt patches are recoverable by default. Nonzero transfer-worker exits also enter the fallback path; absent counters stay unknown. `--no-fallback` disables retry. **Ctrl+C in the parent cancels** after cleanup; it does not start a new full download or promise a completed waste ledger. Automatic retry on an explicit user interrupt is not implemented. |
| Hosted patches | **COMPLETE (private repo live replay).** Uploaded the four staged artifacts to private model repo `umsuitday/gguf-delta-pilot-private` at commit `b04a20faee369190232d286f608c71d7095d06f9` and ran live Hub/Xet `B-cold` and `E-corrupt` for both pairs (`benchmarks/pilot_hf_xet_live_xet_merged.json`, 4/4 rows verified with independent SHA-256 and zero staging leftovers). Packet-layer attribution, backend storage reduction and population-wide exact-base hit rate remain unmeasured. |

Evidence in the working copy: `.work/logs/audit-pytest.log`, `.work/logs/audit-independent-hashes.log`, `.work/logs/audit-independent-checks.log`, the initial inventories and both cleanup receipts. The release checkout and read-only data are outside the copy. The two staged patch files are intentional deliverables, not abandoned staging data.

## What the numbers mean

Case A used `xet_get` with huggingface_hub 2.7.0 and hf_xet 1.8.2. F is the client-reported transfer counter. Host adapter traffic includes other processes and is neither summed across adapters nor treated as attributable wire bytes. All 14 unthrottled B–E trials and the single 100 Mbps Qwen check used loopback HTTP response bodies. The 8B run had no throttled sweep. Client and server body counts agree for every local row, including the half-body drops.

| Pair | F (Xet B) | D (HTTP B) | A cold / warm (s) | Mixed R* cold / warm (Mbps) | HTTP-only R* cold / warm (Mbps) |
|---|---:|---:|---:|---:|---:|
| Llama 8B | 6,590,309,089 | 2,057,665,852 | 59.895 / 52.402 | 605.4 / 692.0 | 606.2 / 692.9 |
| Qwen 0.5B | 485,634,924 | 42,698,269 | 5.560 / 4.545 | 637.3 / 779.7 | 645.6 / 789.8 |

A is measured B wall time minus only the HTTP response-body read intervals. The warm case pre-hashes the base outside timing; native base verification remains. This is a serial approximation and includes staging and verification, not a pure compute benchmark. Both sets of R* values are **analytical projections** using `8(F-D)/(A × 10⁶)` and equal rates. The HTTP-only variant substitutes the observed full body for F. The values do not measure a live threshold.

## Optional publication and live replay (not executed)

Before either command, use PowerShell in `E:\SProject\gguf-delta-release-copy` with the E: environment setup in [UPLOAD_INSTRUCTIONS.md](pilot_upload_bundle/UPLOAD_INSTRUCTIONS.md) already applied: `HF_HOME=.work\hf_home`, `HF_HUB_CACHE=.work\hf_cache`, `HF_XET_CACHE=.work\hf_xet_cache`, `TMP=TEMP=TMPDIR=.work\tmp` (all **absolute**). Authenticate for a pre-existing, authorized model repo; private Hub replay needs an appropriate `HF_TOKEN` in the environment. Check redistribution and gating rights for both derivatives before publishing. Patches can carry model bytes. Never put a credential in either command.

1. Replace `OWNER/REPO` with the approved destination. Upload only the four named artifacts:

```powershell
.\.venv-pilot\Scripts\hf.exe upload OWNER/REPO pilot_upload_bundle . --repo-type model --include "llama.gdelta" --include "llama.manifest.json" --include "qwen.gdelta" --include "qwen.manifest.json"
```

2. Confirm all four files exist at the same final revision. Substitute the same repo and replace `COMMIT40` with its 40 lowercase hex digits:

```powershell
.\.venv-pilot\Scripts\python.exe -B -m pilot.run_pilot_hf_xet --pair all --data-dir "E:\SProject\gguf-delta\data" --gguf-delta-bin .\bin\gguf-delta.exe --cache-dir .work\hf_cache --staging-dir .work\staging --patch-repo OWNER/REPO --patch-rev COMMIT40
```

The staged manifests are not self-pinning. The runner binds the sidecar repo and immutable commit to the trusted local patch identity, not to a mutable branch. It runs B-cold and E-corrupt for both pairs. E intentionally changes a private copy after transport and downloads the full fallback, so this replay consumes additional bandwidth and does not represent a naturally occurring Hub failure.

