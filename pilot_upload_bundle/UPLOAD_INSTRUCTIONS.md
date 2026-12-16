# Optional publication and live B/E replay

**Nothing has been uploaded.** These are offline sidecars, not Hub-native objects. Only publish to an authorized model repo after checking redistribution terms for the exact base, target and derivative data. A patch can contain weights and raw model fragments. No GGUF input, downloaded cache, credentials or telemetry belongs in this upload.

Use PowerShell in the release **copy**. First choose the authorized `OWNER/REPO` and authenticate the HF CLI for it. Keep scratch caches on E: in this session; use your own HF credential flow, not an embedded token.

```powershell
$w = (Resolve-Path .\.work).Path
$env:HF_HOME = "$w\hf_home"
$env:HF_HUB_CACHE = "$w\hf_cache"
$env:HF_XET_CACHE = "$w\hf_xet_cache"
$env:TMPDIR = $env:TMP = $env:TEMP = "$w\tmp"
```

1. **Publish only the four listed files** (substitute your repository; this is an external write).

```powershell
.\.venv-pilot\Scripts\hf.exe upload OWNER/REPO pilot_upload_bundle . --repo-type model --include "llama.gdelta" --include "llama.manifest.json" --include "qwen.gdelta" --include "qwen.manifest.json"
```

2. **Replay live B and E** (both pairs). Substitute the same repo and its final 40-character lowercase commit after confirming all four objects are present. Never pass a moving branch. This command performs **new downloads**, including the complete fallback targets in E.

```powershell
.\.venv-pilot\Scripts\python.exe -B -m pilot.run_pilot_hf_xet --pair all --data-dir "E:\SProject\gguf-delta\data" --gguf-delta-bin .\bin\gguf-delta.exe --cache-dir .work\hf_cache --staging-dir .work\staging --patch-repo OWNER/REPO --patch-rev COMMIT40
```

The trusted local manifests already pin the two GGUF revisions, SHA-256 identities and patch sizes/hashes. A commit cannot contain its own eventual hash. Thus these are *staged* manifests, not proof that either upstream target repo contains a patch. The runner overrides **only the patch location** with the explicitly trusted sidecar repo + commit and validates again. Do not hand an unbound manifest to the generic fetcher as if the patch lived upstream. Do not let a sidecar replace trusted identity pins.

B retrieves a real patch, verifies it, applies, checks and publishes inside disposable storage. E retrieves it again, then flips one bit in a private copy **after transport**, before verification. This controlled local fault triggers full live fallback; it is not evidence of a Hub error or a real dropped connection. The test never mutates a Hub blob. Per-pair reports are written under `benchmarks/pilot_hf_xet_<run>_{qwen,llama}.json`, with one `*_merged.json`. The previous measured baseline is not overwritten.
