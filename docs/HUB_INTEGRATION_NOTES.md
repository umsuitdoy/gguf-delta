# GGUF sidecars on the Hub: what the server would have to know

**Recommendation: keep the full GGUF.** Ask publishers and Hub maintainers whether
the [one-hop manifest](SIDECAR_MANIFEST.md) and an opt-in downloader are a useful
convention, and which measured hit rates and end-to-end gains would justify
further work. No change to Xet, file URLs, model loaders or GDL2 is requested.
This answers [John6666's architectural questions](https://discuss.huggingface.co/t/gguf-delta-bit-exact-delta-compression-for-gguf-models/193899/2)
for **gguf-delta v0.3.1, frozen GDL2 v2**. Options A/B/C below are designs,
not the A–E test cases in the [pilot report](PILOT_REPORT.md).

## The boundary

* **A, publisher:** retain the canonical target `T`. Offer a separately
  addressable patch `P` and a trusted manifest pinning exact base `B`, `P`
  and `T` by immutable source, byte length and SHA-256. Each candidate is a
  direct edge from a complete base, never a recipe to obtain another patch.
* **B, client:** reuse a verified target first. Only try the patch with a
  verified local base, sufficient staging space and a supported decoder.
  Verify the patch; apply with a pinned output digest and size cap; verify
  the staged result's length and hash before atomic replacement on the same
  filesystem. Do not edit [Hub cache paths](https://huggingface.co/docs/huggingface_hub/guides/download).
  By default, missing or mismatched base, insufficient patch space or a failed
  patch attempt leads to ordinary full retrieval. If that cannot succeed,
  report failure and preserve the prior destination. No on-demand decoding
  during inference. Clients needing ranges can still request **T** directly.
* **C, not implemented:** store a logical target as a dependency on `B + P`
  **instead of** retaining its independent representation. This requires a
  new service contract, even if both inputs are ordinary Hub files.

[Xet reconstruction terms](https://huggingface.co/docs/xet/file-reconstruction)
select half-open chunk intervals in xorbs. The reader decodes chunks, joins
them in file order and trims the boundaries for a subrange. The
[CAS reconstruction API](https://huggingface.co/docs/xet/api) accepts a file
byte range and returns reconstruction information. Requesting a range of
**P** this way reconstructs patch bytes, not the corresponding bytes of **T**.
The published term format has no cross-file GDL2 application step. Adding an
independent chunk compression method would not express that dependency.

## Can I request byte 1,000,000 of T?

Not from the stock decoder without reconstructing the file. **Independent
records are not an index, and an index is not a proof of integrity.**

### What is actually on disk

See [wire format §§1–2, 7–8](WIRE_FORMAT.md) and
[wire.rs](../crates/gdelta-core/src/wire.rs#L153-L344). Integers are little-endian;
there is no implicit padding.

| Structure | Bytes | Fields in order |
|---|---:|---|
| Envelope `<4sBBHQQ32s32s` | 88 | `GDL2`, version 2, kind, zero reserved, base and target lengths, then their full SHA-256 digests |
| Kind-0 stream: each record `<BIIQQI` | 29 + `plen` | `kind, nout, plen, pos, off, bn`, then exactly `plen` payload bytes |
| QUANT prefix `<BBBBBIII`, included in `plen` | 17 | `bt, t, mode, hm, rm, width, ns, nh`; then `ns` side bytes, `nh` header bytes and the remaining ranks |

* Each record covers target `[pos, pos+nout)` and, if needed, base
  `[off, off+bn)`. Target spans tile the entire file in order including
  metadata and padding; base spans can repeat or overlap. Require
  `1 <= nout <= 2^22` bytes, `plen <= nout`, `bn <= 2^22` bytes and
  in-bounds spans. The stream ends at exact target coverage and patch EOF.
  No footer, record-offset table or per-record digest.
* ZERO (0) and RAW (1) need no base; COPY (3) refers directly to the base.
  These admit simple slicing in principle. ZSTD (2) and XOR+Z (4) have a
  compressed frame per record; XOR also needs base bytes. QUANT (5) restores
  headers and ranks using its own payload and base span. The current worker
  decodes complete records. A local rANS stripe directory does not locate
  records in the file. See [decoder.rs:182–279](../crates/gdelta-core/src/decoder.rs#L182-L279).
* The QUANT bound is **`tile_len <= 2^20` weights**, not bytes. For width
  `W <= 2^20`, the [encoder](../crates/gdelta-core/src/encoder.rs#L971-L996)
  takes up to `floor(2^20/W) * W` weights per tile; oversized rows split,
  tails may be short and a byte-mode candidate can win. A model's name
  does not determine the actual sequence of record kinds or sizes.
* The [size guard](../crates/gdelta-core/src/encoder.rs#L1184-L1240) can select
  a whole-target Zstd frame: envelope kind 1, or a bare frame strictly
  smaller than 17,600 encoded bytes. Neither has delta records to index.
  Bare frames carry neither digest and require an external trusted target
  digest for verified recovery. A record index would not make either frame
  seekable; use full materialization or a different framing contract.

**Current CLI.** [Records](../crates/gdelta-core/src/decoder.rs#L308-L353)
starts at patch offset 88 for deltas, reads each header and payload, and
checks the next expected target position. [Worker slots](../crates/gdelta-core/src/decoder.rs#L508-L562)
allow parallel decoding, but results drain in order into a hashing sink.
[Positional I/O](../crates/gdelta-core/src/io.rs#L13-L55) reads base spans;
it is not a target seek API. For both enveloped kinds,
[`apply` and `verify`](../crates/gdelta-core/src/decoder.rs#L649-L721)
first check the **complete** base length and SHA-256, then reconstruct and
hash **all** of T, checking the length, embedded digest and any supplied
expected digest. `verify` skips writing, not decoding. `apply` publishes
[only after verification](../crates/gdelta-core/src/io.rs#L213-L231).
`inspect` walks the delta structure without the base; it does not prove
target bytes.

### A worked 1 MiB read

Assume identity encoding and `Range: bytes=1000000-2048575` on **T**:
zero-based, inclusive, or `[1,000,000, 2,048,576)` internally
([RFC 9110 §14.1.2](https://www.rfc-editor.org/rfc/rfc9110.html#section-14.1.2)).
The following is a **synthetic layout check with the release CLI**, not a
Llama tensor trace, compression benchmark, network measurement or range API.

For a full Q4_K → Q6_K QUANT tile, [block strides](../crates/gdelta-core/src/wire.rs#L45-L56)
give `2^20 / 256 = 4,096` blocks: `4,096 × 144 = 589,824` base bytes and
`4,096 × 210 = 860,160` output bytes. The fixture below has a 96-byte
prefix followed by four such tiles. Its prefix record has a 42-byte payload;
each tile has a 713-byte payload because the fixture is deliberately highly
predictable. The request intersects tiles **1 and 2** (zero-based):
`[860,256, 1,720,416)` and `[1,720,416, 2,580,576)`. Discard 139,744
leading and 532,000 trailing bytes of the two decoded tiles.

| Strategy | Logical patch bytes used | Base spans, excluding hash pass | Output bytes generated |
|---|---:|---:|---:|
| Stock full apply, then slice | 3,127 | 2,359,296 | 3,440,736 |
| Hypothetical sequential decode stopping after tile 2 | 2,385 | 1,769,472 | 2,580,576 |
| Hypothetical header walk, skipping irrelevant payloads | 1,630 | 1,179,648 | 1,720,320 |
| Hypothetical trusted index, selected records only | 1,484 | 1,179,648 | 1,720,320 |

The stock path **also** reads 2,359,392 base bytes for SHA-256. These are
logical counts, not disk I/O or traffic. The header walk uses
`88 + 4 × 29 + 2 × 713`; the indexed row assumes the envelope and index are
already trusted and available, then reads `2 × (29 + 713)`. Neither includes
extra proof traffic or storage. A header walker can skip by `29 + plen` on
seekable input, but still visits every preceding header, potentially many
serial remote requests. Prefix decoding need not retain the discarded bytes.
**None of the three shortcuts alone verifies the full target.**

<details>
<summary>Reproduce the layout and round trip (Linux and Windows)</summary>

Run from the copy root. Printed columns are patch offset, kind, nout, plen,
pos, off and bn. Different encoder builds may change compressed lengths.

```bash
timeout 40s python3 -B - <<'PY'
from hashlib import sha256, shake_128
from pathlib import Path
from struct import pack, unpack_from
from subprocess import run
from tempfile import TemporaryDirectory

with TemporaryDirectory(dir=".") as d:
    base, target, patch, out = [Path(d)/x for x in ("B", "T", "P", "O")]
    def prefix(t):
        return pack("<4sIQQQ1sIQQIQ", b"GGUF", 3, 1, 0, 1, b"x", 2,
                    4096, 1024, t, 0).ljust(96, b"\0")
    with base.open("wb") as b, target.open("wb") as t:
        b.write(prefix(12)); t.write(prefix(14))
        for i in range(16384):
            q = bytes(17*(x & 15) for x in shake_128(pack("<I", i)).digest(32))*4
            b.write(pack("<ee", 1, 1) + (b"\1"*4 + b"\0"*4 + b"\1"*4) + q)
            t.write(q + b"\xaa"*64 + b"\1"*16 + pack("<e", 1))
    def cli(*args):
        run(["target/release/gguf-delta", *args, "-j", "1", "--quiet"],
            check=True, timeout=15)
    cli("diff", base, target, "-o", patch)
    raw, data = target.read_bytes(), patch.read_bytes()
    cli("apply", base, patch, "-o", out, "--max-output-bytes", str(len(raw)),
        "--expected-target-sha256", sha256(raw).hexdigest())
    assert out.read_bytes() == raw and data[:6] == b"GDL2\x02\0"
    p = 88
    while p < len(data):
        k, nout, plen, pos, off, bn = unpack_from("<BIIQQI", data, p)
        print(p, k, nout, plen, pos, off, bn)
        p += 29 + plen
    assert p == len(data)
PY
```



**Windows PowerShell 5.1.** This equivalent fixture uses the existing
`bin\gguf-delta.exe` and `.venv-pilot\Scripts\python.exe`; no rebuild or
installation. `.work\tmp` must already exist on E:. The temporary case files
and native staging output are cleaned on completion or a caught error.

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'E:\SProject\gguf-delta-release-copy'
@'
from os import environ
from hashlib import sha256, shake_128
from pathlib import Path
from struct import pack, unpack_from
from subprocess import run
from tempfile import TemporaryDirectory

root = Path.cwd().resolve(strict=True)
scratch = (root / ".work" / "tmp").resolve(strict=True)
if root.drive.upper() != "E:" or scratch != root / ".work" / "tmp":
    raise SystemExit("Expected non-redirected E: workspace scratch")
exe = (root / "bin" / "gguf-delta.exe").resolve(strict=True)
if exe != root / "bin" / "gguf-delta.exe":
    raise SystemExit("Expected the prebuilt executable inside the copy")

with TemporaryDirectory(dir=scratch) as d:
    env = dict(environ, TMP=d, TEMP=d, TMPDIR=d)
    base, target, patch, out = [Path(d)/x for x in ("B", "T", "P", "O")]
    def prefix(t):
        return pack("<4sIQQQ1sIQQIQ", b"GGUF", 3, 1, 0, 1, b"x", 2,
                    4096, 1024, t, 0).ljust(96, b"\0")
    with base.open("wb") as b, target.open("wb") as t:
        b.write(prefix(12)); t.write(prefix(14))
        for i in range(16384):
            q = bytes(17*(x & 15) for x in shake_128(pack("<I", i)).digest(32))*4
            b.write(pack("<ee", 1, 1) + (b"\1"*4 + b"\0"*4 + b"\1"*4) + q)
            t.write(q + b"\xaa"*64 + b"\1"*16 + pack("<e", 1))
    def cli(*args):
        run([str(exe), *args, "-j", "1", "--quiet"],
            check=True, timeout=15, env=env, cwd=d)
    cli("diff", base, target, "-o", patch)
    raw, data = target.read_bytes(), patch.read_bytes()
    cli("apply", base, patch, "-o", out, "--max-output-bytes", str(len(raw)),
        "--expected-target-sha256", sha256(raw).hexdigest())
    assert out.read_bytes() == raw and data[:6] == b"GDL2\x02\0"
    p = 88
    while p < len(data):
        k, nout, plen, pos, off, bn = unpack_from("<BIIQQI", data, p)
        print(p, k, nout, plen, pos, off, bn)
        p += 29 + plen
    assert p == len(data)
'@ | & .\.venv-pilot\Scripts\python.exe -B -
if ($LASTEXITCODE -ne 0) { throw "Range fixture failed ($LASTEXITCODE)" }
```

</details>

### What a future range service would need

An external index or future version could map sorted target intervals to
patch offsets, lengths, kinds and base extents. Bind it to the exact codec,
B, P and T identities. Validate coverage and bounds; fetch the overlapping
records and needed base ranges; decode and trim. Reuse previously verified,
immutable objects or authenticate selected data independently, for example
with signed per-range commitments or Merkle proofs rooted in a trusted
full-file validation. A whole-file SHA-256 alone cannot authenticate an
isolated slice. Limit amplification from tiny or scattered requests.

For an ordinary file URL, preserve the **target** length, stable validators
and conditional/resume behavior, not those of the patch. For this example,
a successful single-range response would be `206` with
`Content-Range: bytes 1000000-2048575/3440736`. Preserve unsatisfiable-range
handling; do not substitute unverified bytes on a decode failure
([HTTP range semantics](https://www.rfc-editor.org/rfc/rfc9110.html#section-14),
[206](https://www.rfc-editor.org/rfc/rfc9110.html#section-15.3.7)).
These are proposed file-serving obligations, not the response format of a
CAS reconstruction query.

## What option C would have to own

1. **Where to decode.** Server materialization preserves ordinary clients
   but charges the service for first-read latency, CPU, temporary disk, RAM
   and cache retention. Pre-materialize hot files or cache verified ranges
   under the target identity and access policy. Client reconstruction needs
   capability/version negotiation, resource limits and a conventional path
   for older or incompatible readers. Deploy readers before writers.
2. **Retention and garbage collection.** Each live logical target revision
   must pin a fully materialized, immutable anchor and its patch, even across
   deletion, history rewrites or ownership changes. Enforce one hop, no
   cycles. Maintain transactional references and read leases. Before the
   last anchor can be evicted, independently materialize and verify affected
   targets, atomically switch their mappings and drain readers; otherwise
   block eviction or explicitly withdraw dependents when policy requires
   deletion. A commit pin identifies content; it is not a retention promise.
3. **Access.** A digest proves identity against a trusted reference, not
   permission. [`base_model`](https://huggingface.co/docs/hub/model-cards)
   describes lineage, not a particular GGUF or a redistribution grant.
   In A+B each actual Hub fetch (manifest, patch or fallback target) uses
   normal [Hub gating](https://huggingface.co/docs/hub/models-gated) and
   [Xet authorization](https://huggingface.co/docs/xet/auth) for that source.
   The wrapper need not fetch a base. Local reuse does not reauthorize
   anything, and fetching a patch does not check a different target repo.
   Publishers must protect the patch at least as strictly as the content it
   can reveal; do not publish a public bypass for gated bytes. Direct URLs
   have separate origin policy; never forward Hub credentials to them.
   For C, explicitly authorize the actor reading each dependency, account
   for revocation and cache invalidation, and disallow cross-owner edges
   without durable permission to retain and serve the result.

## Three ledgers, not one compression ratio

| Ledger | What to compare |
|---|---|
| Client transfer | Actual full-path bytes `F` versus patch-path bytes `D` at the same pins and cache state. Include retries and failed work. Name the counter boundary: loopback body bytes, Xet-reported bytes and connection-level traffic are not interchangeable. If unobserved, report unknown. |
| Client cost | Time to verified, usable GGUF, CPU, peak memory, temporary disk and extra reads/writes. Compare cold base, already checked base and verified target separately. Include the native hash pass even if discovery was warm. With serialized transfers, comparable effective rates and positive incremental non-transfer time `A`, `(F-D)/A` is a modeled crossover in bytes/s only when `F>D`. Prefer observed wall time when work overlaps. |
| Backend | Incremental unique physical storage under the same corpus, packing, compression and retention policy, plus serving work. Requires maintainer telemetry. |

Let `S` be the preexisting corpus and `U(X | S)` the additional unique
storage for X. A+B keeps `U(T | S)` and **adds** `U(P | S ∪ {T})` plus the
manifest's marginal cost. That buys a chance to save client bytes when B
is already local; it does not replace T. For C compare `U(T | S)` against
`U(P | S)` plus **incremental** anchor retention, indexes, metadata,
replication and materialization caches, counting shared costs once. Model
the retention horizon: an independently durable base and one kept alive
solely for derivatives have different costs. Measure read amplification,
request mix and decode load separately. Neither a patch ratio, a local CDC
simulation nor successful real downloads establish a Hub storage saving.
