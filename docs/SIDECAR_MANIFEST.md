# GGUF sidecars v1 · publisher and consumer contract

**Option A is additive.** Keep the canonical full GGUF available for ordinary Hub
clients. Publish a small manifest and, for each supported *existing* base, one
optional patch. The wrapper (Option B) can always use the full target instead.
No change to GDL2 v2, Hub object storage or Xet is implied.

## Trust and identity

* Obtain the manifest through an independently trusted channel, e.g. a
  publisher-signed release or an authenticated, independently pinned commit.
  Checking hashes supplied by an attacker does **not** establish authenticity.
  A digest is not a license, an access grant or proof that a repo is still live.
  Apply the Hub's access rules separately to each resource. Do not distribute
  gated content via an unauthorized sidecar or mirror.
* Each identity is the **positive byte length and SHA-256 of the complete
  materialized file**. Hash the file, not a pointer, decoded weights, Git blob,
  Xet chunk ID, filename or model card. A verified LFS SHA-256 can identify
  expected bytes, but the acquired bytes must still be checked.
* Each Hub location is a model repo, an immutable 40-hex Git commit and a path
  at that commit. Resolve publisher-selected branches/tags *before* publication.
  Neither mutable names such as `main`, model-card `base_model`, matching quant labels,
  nor common ancestry identifies an exact base. Even a one-byte change is a miss.
* **One hop.** Each choice is a direct mapping from an already available,
  verified full GGUF to the *same* full target. No nested manifests, patch as
  base, base downloading or recursive reconstruction. No match means full
  download, not a hunt for a plausible predecessor.

## Schema

Illustrative only: these repeated digits are placeholders, not Hub measurements
or usable pins. The patch is in a separate repository here.

~~~json
{
  "schema_version": 1,
  "codec": "gguf-delta",
  "wire_format": "GDL2-v2",
  "target": {
    "repo": "publisher/model",
    "commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "path": "quants/model-Q6_K.gguf",
    "size_bytes": 600000,
    "sha256": "1111111111111111111111111111111111111111111111111111111111111111"
  },
  "patches": [
    {
      "base": {
        "repo": "publisher/model",
        "commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "path": "quants/model-Q4_K_M.gguf",
        "size_bytes": 440000,
        "sha256": "2222222222222222222222222222222222222222222222222222222222222222"
      },
      "patch": {
        "repo": "publisher/sidecars",
        "commit": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "path": "edges/q4-to-q6.gdelta",
        "size_bytes": 180000,
        "sha256": "3333333333333333333333333333333333333333333333333333333333333333"
      }
    }
  ]
}
~~~

The pilot uses a deliberately conservative profile:

| Element | Rules |
| --- | --- |
| Document | UTF-8 JSON object; input and normalized pretty JSON each ≤ 1 MiB. Literal header values above. Reject unknown fields, duplicate keys, nulls, type coercion and booleans masquerading as integers. |
| `patches` | Array of 1–256 objects with exactly `base` and `patch`. Base digests must be unique, including across repos. A given repo/commit/path cannot denote conflicting bytes. |
| All three artifacts | `size_bytes` is a JSON integer from 1 through 2⁶³−1. `sha256` has 64 hex digits, `commit` has 40; lowercase on normalization. No prefixes or whitespace. |
| `repo`, `commit` | Both required for target and base. For patch supply both or neither. Omission inherits the **target** repo and commit, never the latest branch or the manifest location. Repo format `owner/name`: each part 1–96 ASCII letters, digits, underscore, dash or dot; no leading/trailing dash or dot, double dash/dot, or final `.git`. |
| `path` | Relative POSIX path, ≤ 1,024 characters. Each component matches `[A-Za-z0-9_][A-Za-z0-9_.+-]{0,254}`, without trailing dot or Windows device name. No absolute paths, empty components, traversal, backslashes, drive letters or percent-encoded escapes. Base and target end in `.gguf`, patch in `.gdelta` (case-insensitive). Never use a remote path as the caller's output path. |
| Direct locators | Optional `target.fallback_url` and `patch.url` select a direct source for those exact bytes. No other URL fields. HTTPS, ≤ 4,096 printable, non-space ASCII characters; no userinfo, fragment or backslashes. Plain HTTP only for **literal loopback test fixtures**. Never put credentials in a manifest, forward Hub tokens to mirrors or follow arbitrary redirects. Vet origins before use: syntax validation is not an SSRF defense. |

## Publish a verified edge

From the working copy, use Python 3.11+ and the existing v0.3.1 binary.
On Windows, the default binary is the copied audited executable
`bin\gguf-delta.exe`; run the module with `.venv-pilot\Scripts\python.exe`
and prefer `--gguf-delta-bin` for a different placement. On Linux the
default binary is `target/release/gguf-delta`. The examples below use Bash
syntax; use literal arguments or PowerShell variables on Windows.

~~~bash
python -m pilot.manifest create \
  --base-file ./model-Q4_K_M.gguf --base-path quants/model-Q4_K_M.gguf \
  --base-repo "$MODEL_REPO" --base-commit "$MODEL_SHA" \
  --target-file ./model-Q6_K.gguf --target-path quants/model-Q6_K.gguf \
  --target-repo "$MODEL_REPO" --target-commit "$MODEL_SHA" \
  --patch-file ./q4-to-q6.gdelta --patch-path edges/q4-to-q6.gdelta \
  --patch-repo "$PATCH_REPO" --patch-commit "$PATCH_SHA" \
  --timeout 1800 -o model.manifest.json
python -m pilot.manifest validate model.manifest.json
~~~

1. Work from stable, read-only inputs. Generate the sidecar locally with
   `gguf-delta diff BASE TARGET -o PATCH -j 1` (invoke your platform's binary path).
   Verify it locally **before** making it public. For a pre-upload check,
   omit the two patch locator flags and `-o` to print a draft. That draft
   assumes co-location; it cannot establish remote availability.
2. Record the actual immutable commits of the model and uploaded patch files.
   Publish the final manifest **after** the referenced files, usually in a
   later commit, to avoid a self-referential commit hash. Run the commands
   above with the real pins. Remote paths default to local basenames; set
   the path flags explicitly for subdirectories or cache blobs. For a
   mutable publisher input, `resolve_hf_commit(repo_id, revision, timeout=30)`
   returns a full pin via Hub metadata; already pinned values are normalized
   offline. Do not substitute a moving name into the manifest.
3. `create` streams local hashes, compares lengths and both embedded digests to
   `inspect PATCH --json`, then runs `verify` with the external target digest and
   length cap. Inspection alone checks structure, **not** reconstructed
   content. The small bare-Zstd escape (CLI kind 2) has no embedded identities:
   local hashes supply them, and bounded verification is mandatory, even
   though the decoded contents do not depend on the base. The library's
   `verify_payload=False` is for callers that already independently checked
   an apply on unchanged inputs, never a substitute for that check. Timeout
   is per native command. `-o` atomically creates a new file via a same-directory
   hard link; an existing destination is never overwritten.
   Use a filesystem that supports hard links (e.g. NTFS on Windows).
4. For multiple exact bases, create one edge per pair, require identical
   target objects, concatenate their `patches` arrays, then run
   `validate_manifest(data)` before signing. `load_manifest(path_or_dict)` and
   `validate` check schema and pin syntax offline; they do not prove repository
   contents, origin trust or access. Test acquisition separately.

## Consumer commit point and rollback

1. Validate trusted pins and local budgets. Lock the output. An already
   verified target wins without network or apply. Treat existing HF blobs and
   snapshots as read-only; filter by length, then hash full candidate bytes.
2. For a verified base, stage outside managed caches on the output filesystem.
   Budget at least patch + target + margin. Verify patch length and hash before
   invoking the native CLI with both resource and identity constraints:

~~~bash
target/release/gguf-delta apply "$BASE" "$PATCH" -o "$STAGED_TARGET" \
  -j 1 --expected-target-sha256 "$TARGET_SHA256" --max-output-bytes "$TARGET_SIZE" --json
~~~

3. Independently check exact staged length and SHA-256. Only then publish
   with same-filesystem atomic replacement. A cache name, HTTP 200 or process
   exit zero alone never authorizes publication.
4. With no matching base, insufficient patch budget, corruption, timeout or
   apply failure, discard the private attempt, record wasted work and try the
   pinned full file if permitted and space allows. Verify it by the same
   criteria. On disabled or failed fallback, report failure without replacing
   a prior file. Release the lock and clean staging on every handled exit.
   An invalid or untrusted manifest must not trigger a download.
