# GDL2 v2 wire format

Sections 1–7 are the frozen decoding contract shared by the native library and
the Round 2 reference codec (`cand_r2` 2.0.0). Section 8 covers encoder choices
and byte accounting, **not** additional decoder inputs or wire requirements.
Section 9 gives conformance vectors, including a complete framed patch. GDL1
is outside this specification.

**Invariant:** restore bytes, not numerically equivalent weights. A delta record contains everything needed except its referenced **base bytes**. No decoder fit, tensor lookup, model file other than the base, previous record, global entropy model, encoder option or scratch file is needed. Target file order includes metadata, padding, gaps and trailers.

## 1. Envelope, records and Zstandard

All integers are unsigned little-endian unless explicitly signed. Offsets below are byte offsets within the named structure; fields are unaligned, with no implicit padding. Indices start at zero. Use checked arithmetic, exact reads, bounded output and byte loads (or `memcpy` + endian correction), not C struct casts. All SHA-256 values are 32 raw bytes in digest order.

| Offset | Bytes | Envelope `<4sBBHQQ32s32s` (88 bytes) |
|---:|---:|---|
| 0 | 4 | ASCII `GDL2` = `47 44 4c 32` |
| 4 | 1 | Version = 2 |
| 5 | 1 | Kind: 0 delta records; 1 a single whole-target Zstd frame |
| 6 | 2 | Reserved = 0 |
| 8 | 8 | Base length `nb` |
| 16 | 8 | Target length `nt` |
| 24 | 32 | SHA-256 of the complete base file |
| 56 | 32 | SHA-256 of the complete target file |

For either kind verify base size and digest **before** reconstruction; verify exact output size and digest before replacing the destination. Kind 1 has no record headers. Kind 0 has zero or more records, no index, end marker or footer. Require EOF at the end of the target, including an empty target. Reject unknown versions/kinds/reserved bits.

**Bare escape:** if and only if the first four bytes are `28 b5 2f fd`, consume exactly one whole-target Zstd frame and no envelope. Its **encoded size** must be strictly less than 17,600 bytes. The API still opens the supplied base file, but no base or target digest is present. Decode to staging and compare against a trusted external target SHA-256 before use. Never retry a failed GDL2 decode as bare. Even embedded hashes are integrity checks, not publisher authentication; pin a signed manifest or trusted patch and target hashes for distribution.

| Offset | Bytes | Delta record `<BIIQQI` (29 bytes), followed by exactly `plen` bytes |
|---:|---:|---|
| 0 | 1 | Kind 0–5 below |
| 1 | 4 | Output length `nout` |
| 5 | 4 | Encoded payload length `plen` |
| 9 | 8 | Absolute target file offset `pos` |
| 17 | 8 | Absolute base file offset `off` |
| 25 | 4 | Base span length `bn` |

Maintain `next=0`. Require `pos=next`, `1 ≤ nout ≤ 2²²`, `nout ≤ nt-next`, `plen ≤ nout`, `plen ≤ bytes remaining`, `off ≤ nb`, `bn ≤ min(2²²,nb-off)`. Advance `next += nout` only for a complete record. Referenced base spans may overlap or repeat; target spans must tile exactly.

| Kind | Base condition | Payload → output |
|---|---|---|
| 0 ZERO | `off=bn=0` | Empty → `nout` zero bytes |
| 1 RAW | `off=bn=0` | `plen=nout` literal bytes |
| 2 ZSTD | `off=bn=0` | One Zstd frame expanding to `nout` bytes |
| 3 COPY | `bn=nout` | Empty → exact base interval |
| 4 XOR+Z | `bn=nout` | One Zstd frame expanding to `nout` bytes, XOR bytewise with base |
| 5 QUANT | §2 | Nonempty structured payload, §§2–7 |

**Zstd profile** (every use below): standard magic, exactly one valid frame, known content size, no dictionary ID, no checksum, unused/reserved flags clear. In the descriptor require `(byte & 31)==0`. Bit 5 indicates single segment. Otherwise a window descriptor follows, at most 96 for any internal stream (4 MiB) or 136 for the whole target (128 MiB). The top two bits select content-size widths `[single?1:invalid,2,4,8]`; add 256 for the two-byte form. For a single segment its size is also bounded by the window cap. For each u24 block header, bit 0 marks last, bits 1–2 indicate raw/RLE/compressed/reserved; reject reserved, require `header>>3 ≤ 131072` and consume that many stored bytes (one for RLE). Let L be the sum of raw and RLE decoded counts. Require L ≤ declared size ≤ L + 131072 × compressed block count, no skipped, concatenated, trailing or truncated data, **and** valid Zstd decompression to exactly the expected length. Internal decoded streams are at most 4 MiB. Stream whole files with an output quota; an untrusted size field is not an allocation request.

## 2. QUANT prefix and exact physical layouts

| Offset | Bytes | QUANT `<BBBBBIII` (17 bytes) |
|---:|---:|---|
| 0 | 1 | Base type `bt` |
| 1 | 1 | Target type `t` |
| 2 | 1 | Weight mode byte `mode`, including compression bit (§3) |
| 3 | 1 | Header mode `hm` (§4) |
| 4 | 1 | Residual mode `rm` (§6) |
| 5 | 4 | Matrix width `W` |
| 9 | 4 | Stored weight side length `ns` |
| 13 | 4 | Stored header length `nh` |

Payload order: prefix, `ns` weight-side bytes, `nh` header bytes, **all** remaining bytes for ranks. Require `0 < nh`, `17+ns+nh < plen` using checked sums. Both types must appear below.

| ID | GGML | Block elements b | Stride z | Header H | Alphabet K | Header fields |
|---:|---|---:|---:|---:|---:|---|
| 2 | Q4_0 | 32 | 18 | 2 | 16 | d |
| 3 | Q4_1 | 32 | 20 | 4 | 16 | d,m |
| 6 | Q5_0 | 32 | 22 | 2 | 32 | d |
| 7 | Q5_1 | 32 | 24 | 4 | 32 | d,m |
| 8 | Q8_0 | 32 | 34 | 2 | 256 | d |
| 12 | Q4_K | 256 | 144 | 16 | 16 | d,m,packed scales+minima |
| 13 | Q5_K | 256 | 176 | 16 | 32 | d,m,packed scales+minima |
| 14 | Q6_K | 256 | 210 | 18 | 64 | 16 signed scales,d |

Let `B=nout/z_t`, `n=B*b_t`; require all divisions exact, `1 ≤ n ≤ 2²⁰`, `bn=(n/b_bt)*z_bt`, `1 ≤ W ≤ n`, `W` a multiple of **both** block sizes, `R=n/W` integral and `ns<n`. The two quantizations need not have equal stride or block count. Logical code order is contiguous, matrix index `i*W+j`. All header `d,m` fields are raw little-endian IEEE binary16 words (`m` denotes dmin on K4/K5). Other than Q6_K the header **precedes** the body. Q6_K puts it **last**.

Bit 0 is least significant. These pack rules define both directions; invert them to split the base. Never repack the target from dequantized real values.

* Q4_0/Q4_1: body byte `j=0..15` stores low nibbles of logical codes `j` and `j+16` in the low and high nibble respectively. Q5_0/Q5_1 prepend four bytes: bit `i` of the little-endian u32 is bit 4 of code `i`.
* Q8_0: stored byte = unsigned code XOR 128.
* Q4_K/Q5_K: for each of four successive groups of 64 logical codes, pack the first 32 low nibbles below the next 32 low nibbles. Q5_K prepends 32 bytes: bit `k` of byte `j` is bit 4 of code `j+32k`, `k=0..7`. In either header, after d,m, store twelve bytes A. For `j=0..3` and unsigned 6-bit `sc[8],mn[8]`:
  `A[j] = sc[j] | ((sc[4+j]>>4)<<6)`,
  `A[4+j] = mn[j] | ((mn[4+j]>>4)<<6)`,
  `A[8+j] = (sc[4+j]&15) | ((mn[4+j]&15)<<4)`.
* Q6_K: split logical codes into two halves of 128. Within each half, low array byte `j=0..63` packs the low nibbles at `j,j+64` in that order; high array byte `j=0..31` holds bits 4–5 of code `j+32k` in bits `2k,2k+1`, `k=0..3`. Store both low arrays in order, both high arrays in order, then the 18-byte header. Signed scales use two's complement.

## 3. Numeric contract, grids and weight modes

All predictor arithmetic is **binary64**, round-to-nearest ties-to-even (RNE), with the operation order below. No FMA contraction, fast math, extended accumulators, implicit binary32 intermediates or BLAS reductions on the decode path. Decimal thresholds denote their nearest binary64 values. `round` means integer RNE, not half-away-from-zero. `clip(x,l,h)` saturates to the closed interval. Convert to integer only after bounding the result. A subnormal half is not zero.

For a half word with sign s, exponent e (5 bits), fraction f (10 bits), the magnitude is `f*2^-24` if e=0 or `(1024+f)*2^(e-25)` if 1≤e≤30; apply sign including signed zero. e=31 is nonfinite. Preserve the raw bits for copying, prediction by bit pattern and final output. Arithmetic involving nonfinite values follows the specific neutralization rules below. For a computed half `half(x)` use +0 for nonfinite, otherwise clamp to ±65504 and directly round binary64 to binary16 with RNE, including the subnormal boundary. Analytical `Ahalf(x)` additionally changes an **exact input** ±0 to +0 before conversion. Negative nonzero underflow may still round to −0.

Per logical code q, derive `step,bias` from the block header as follows:

| Types | step | bias |
|---|---|---|
| 2,6,8 | d | `-d*C`, C=8,16,128 respectively |
| 3,7 | d | m |
| 12,13 | `d*sc[g]` | `(-m)*mn[g]`, g=block-local index div 32 |
| 14 | `d*signed_sc[g]` | `-32*step`, g=block-local index div 16 |

If either field is nonfinite, neutralize **both** to +0 for this grid. Use the base grid `sb,ab` and base codes to form `x=sb*q_base+ab` (multiply, then add). Use the reconstructed **true** target header, never an approximate predictor, for `st,at`.

`wm=mode&127` must be 0–3. Bit 7 denotes one Zstd-compressed side stream, legal only for wm=2,3. If set, require `ns < declared decoded size < n` before expanding. Otherwise use those `ns` bytes directly. Raw sizes must match exactly below. All parameters except the single rank byte are **finite** little-endian binary16, widened before use. Do not infer parameters from the base or refit them.

| wm | Raw bytes in wire order | Predictor p at row i, column j |
|---:|---|---|
| 0 | none | x |
| 1 | 2: α | `x*α` |
| 2 | `2(R+W)`: row gains a[R], then column gains b[W] | `(x*a[i])*b[j]` |
| 3 | `3+2r(R+W)`: α, u8 rank r, then U[r,R] and V[r,W], rank-major | Start `x*α`; for k=0..r−1 add `U[k,i]*V[k,j]` one rounded product at a time |

Require r ∈ {1,2,4,8,16} and r≤min(R,W). U starts at byte **3**; read unaligned. Matrix width and coefficients are local to the record.

## 4. Two-stage target headers

Parse `hm` as four fields. Stage predictors are independent. Same-type means **identical type ID**, not just the same header shape.

| Bits | Meaning |
|---|---|
| 0–1 | F, half predictor: 0 literal, 1 same-type base, 2 analytical, 3 same-type scalar-rescaled base (requires wm=1) |
| 2–3 | C, half coder: 0 Zstd, 1 rANS by byte plane, 2 pooled rANS, 3 invalid |
| 4–6 | S, subscale predictor: 0 literal, 1 same-type base, 2 unanchored analytical, 3 same-type true-half rescale, 4 true-half anchored analytical; 5–7 invalid |
| 7 | Subscale coder: 0 Zstd, 1 rANS |

For t outside 12–14 require `hm<16`: all `nh` bytes are stage 1. For t in 12–14 the stored bytes are `u32 length1`, exactly `length1` stage-1 bytes, then `nh−4−length1` stage-2 bytes. Both streams must be nonempty. Each stage is a self-contained compressed stream with its own entropy side information if used.

**Modular zigzag.** Let M denote the modulus here (not a mask). Encoding value a relative to b uses
`v=((a−b+M/2) mod M)−M/2` and `z=2v` if v≥0, else `z=−2v−1`. Decoding uses
`a=(b + (z odd ? −1−floor(z/2) : z/2)) mod M`. Modulo returns a value in [0,M); use widened integers or unsigned masking, never signed overflow. The negative displacement at exactly half a cycle is intentional.

### Stage 1: true global half words first

There are `D=4` half-field **bytes** per block for t=3,7,12,13 and D=2 otherwise. For any coder, expand to exactly `B*D` bytes in **byte-plane** order. Byte j of block i is at `j*B+i`: low d, high d, then low m, high m where applicable. For Q6_K d is physically last but first and only on this logical stream. The rANS alphabet is 256; context is j for C=1, zero for C=2.

For F=0 these are the actual words. Otherwise take each LE u16 z as a modular zigzag relative to the ordered key of the predicted word:

* F=1 uses the original base word, including signed zero and any nonfinite payload.
* F=2 uses the predicted half fields from §5 in target block order.
* F=3 predicts each word independently as `Ahalf(widen(base_word)*α)`. Nonfinite product or exact zero predicts +0.

For raw word h define `key(h) = h XOR ((h & 0x8000) ? 0xffff : 0x8000)`. Undo the zigzag in key space with M=65536; recover the exact target word from key k as `k XOR ((k & 0x8000) ? 0x8000 : 0xffff)`. No numerical conversion is permitted on the recovered bits before storing them.

### Stage 2: unpacked subscales

This stream expands to **16 bytes per block**, block-major, not transposed. For Q4_K/Q5_K use eight sc followed by eight mn, alphabet/modulus 64, all symbols <64. Q6_K uses sixteen signed scale bit patterns, alphabet/modulus 256. No packing into 12 bytes until after decoding.

* S=0: literal symbols. Use zero predictors only for context selection.
* S=1: predict logical fields from the same-type base block.
* S=2: predict logical fields from §5 using its own rounded predicted halves as anchors.
* S=3: for each field use `clip(round((base_sub*base_global)/true_global),lo,hi)`, **multiply before dividing**. Use d for sc, m for mn; read a Q6_K base subscale as signed. If numerator is nonfinite or denominator is nonfinite or ±0, predict zero. Bounds are [0,63] or [−128,127] respectively. No weight gain is applied to this ratio.
* S=4: use §5 with the actual stage-1 target halves as anchors.

For rANS, Q4_K/Q5_K context is `is_min` (0 for scales, 1 for minima) except S=3, where it is `2*is_min + (base_global_bits != true_global_bits)`. Compare corresponding **raw words** including zero signs. Q6_K context counts thresholds in `[16,32,64]` less than or equal to the absolute **signed predicted** scale. Widen before taking abs(−128). Zstd uses the same symbol order without contexts.

When S≠0 undo modular zigzag relative to each predicted field, using the raw low eight bits of a signed Q6_K predictor. Place the result with the true halves into the physical target header (§2). Only now compute the target grid.

## 5. Analytical predictor, including `true_h`

Run independently per target block on p from §3, not on the actual target weights. For this section only replace nonfinite or exactly zero inputs by +0, then clip to [−2⁶⁰,2⁶⁰], yielding x. Define:

* `div(a,b)` = +0 if b is zero or nonfinite, otherwise a/b. `ir(x,l,h)=clip(round(x),l,h)`.
* `peak(x)` is the **signed first** entry whose absolute value is maximal.
* `sum(x)` for 16 or 32 values uses adjacent pairs, then adjacent pairs of those results, repeatedly down to one value. No reassociation.
* `Ahalf` returns a half word (§3); widen each anchor back from its actual half bits. An optional `true_h` changes the **subscales only**; the analytical predictor's own half outputs are unchanged. True anchor words are read from §4, never guessed from an uninitialized subscale array.

**32-code blocks.** Types 2 and 6: d=`Ahalf(peak(x)/−8)` or `Ahalf(peak(x)/−16)` respectively. Type 8: d=`Ahalf(max(abs(x))/127)`. Types 3 and 7: d=`Ahalf((max(x)−min(x))/L)`, m=`Ahalf(min(x))`, L=15 or 31 respectively.

**Types 12,13.** Split into eight successive groups of 32. For each group compute (s,mfit) with L=15 or 31. Vector expressions below operate element by element. All products and subtractions are separate.

```text
lo = min(0,min(x)); hi = max(0,max(x))
s0 = (hi-lo)/L; m0 = -lo
q = ir(div(x+m0,s0),0,L)
w = max(abs(x),max(-lo,hi)/16)
wq = w*q
sw = sum(w); sq = sum(wq); sx = sum(w*x)
sqq = sum(wq*q); sxq = sum(wq*x)
den = (sw*sqq) - (sq*sq)
s = div((sw*sxq) - (sx*sq),den)
mfit = div((s*sq)-sx,sw)
if mfit < 0: s = div(sxq,sqq); mfit = 0
if not (den > (sw*sqq)*2^-40 and s >= 0): s = s0; mfit = m0
```

The block's predicted halves are `Ahalf(max(s)/63)`, `Ahalf(max(mfit)/63)`. With D,M the widened anchors (its predicted halves for S=2, true d,m for S=4), predict each `sc=ir(div(s,D),0,63)`, `mn=ir(div(mfit,M),0,63)`.

**Type 14.** For each of sixteen consecutive groups of 16:
`v=peak(x)`, `q=ir(div(x,v/−32),−32,31)`,
`wq=max(abs(x),abs(v)/16)*q`, `s=div(sum(wq*x),sum(wq*q))`.
The block's predicted d is `Ahalf(peak(s)/−128)`. With D the widened predicted or true d as above, each subscale is `ir(div(s,D),−128,127)`.

## 6. Weight ranks, phase and scale

`rm` is a bit mask: bit 0 enables phase and sign orientation, bit 1 scale context, bit 2 the 9-class phase refinement (requires bit 0), bit 3 rANS. Reject other bits. Legal low triples are 0,1,2,3,5,7. No BOX mode and no context-sorted Zstd stream. With bit 3 clear, expand one Zstd frame to n rank bytes in logical order. With bit 3 set decode n symbols (§7), deriving contexts in exactly the same order. Either way require each rank < target alphabet K.

For each weight set M=K−1. If either sb or st is zero, use `u=ratio=0`; otherwise use `u=(p−at)/st` and `ratio=abs(sb/st)`. Weight transforms affect p, **not** sb in the ratio. Let `v=clip(u,0,M)`, `h=round(v)`, `phi=v−h`.

* Without phase, P=0 and stride A=1. With phase, A=5 or 9. Set P=A−1 if `u!=v` (clipped, not merely at an endpoint). Otherwise count thresholds ≤ `abs(phi)` in `[.20,.35,.45]` or `[.10,.20,.28,.35,.40,.45,.48]` respectively.
* Q=0 without scale; otherwise count thresholds ≤ ratio in `[.75,1.5,3]`. Context `c=P+A*Q`, in [0,35].
* Direction s=−1 only if phase is enabled **and** phi<0, else +1. The 5/9 choice never changes s.

For rank r let `m=min(h,M−h)`. The legal-code inverse is:

```text
if r <= 2*m:
    if r is odd: q = h + s*((r+1) div 2)
    else:        q = h - s*(r div 2)
else:
    q = r if h < M-h else M-r
```

It enumerates center first, then increasing distances, preferred side first, skipping illegal codes. Forward rank for a known q: `d=abs(q−h)`; return 0 if d=0, otherwise `d + min(d−1 + ((q−h)*s < 0), q>h ? h : M−h)`. Even a flat grid or a clipped endpoint retains a full permutation. Pack reconstructed q with the true headers (§2).

## 7. Conditional byte-rANS (all three streams)

Inputs from caller: symbol count N>0, alphabet K ∈ {16,32,64,256}, deterministic context c∈[0,35] for each symbol. A model covers this stream only, shared by its stripes. Header and residual streams may be parsed independently with their own stripe sizes.

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 2 | `side`: prefix + model + directory, including this field |
| 2 | 1 | log₂ stripe length, 13 or 15 (8,192 or 32,768 symbols) |
| 3 | 5 | Nonzero LE 40-bit context mask, bit c for row c; upper four bits zero |
| 8 | variable | One model row per set bit, ascending ID |
| `side−4J` | 4J | J consecutive u32 stripe lengths, **including states** |
| `side` | variable | J stripes in order |

Require `8 < side ≤ min(stream_bytes,13504)`. Let T be stripe length and `J=ceil(N/T)`. Require the mask to equal **exactly** the set of derived contexts, and the row parser to end exactly at `side−4J`. A fused decoder can reject a missing row during consumption and compare its seen mask at end. Do not conflate context mask with symbol support.

**Row syntax** in order, with no padding between fields:

1. Read u8 `last<K`, the highest supported symbol. It is implicitly present.
2. Read `ceil(last/8)` bytes for support of symbols 0..last−1 in ascending order, low bit first. Require any unused high bits to be zero. If last=0 no mask bytes follow.
3. For every supported lower symbol in increasing order read one u8 frequency; a zero is a placeholder. **After all these bytes for this row**, read one LE u16 ≥256 per placeholder in that order. Require the sum of saved frequencies <4096. Frequency of last is 4096 minus the sum. Unlisted frequencies are zero. Singleton rows have no frequency bytes.

Assign contiguous intervals in symbol order: start b is the exclusive prefix sum of frequencies f. A convenient inverse table of 4096 u32 per active row stores `symbol | (b<<8) | ((f−1)<<20)` across its interval. This table is **not** stored on wire. The reference encoder reserves 1 per observed symbol, apportions the remaining `4096−support_count` proportionally to observed counts by integer floor, then awards missing units by descending integer remainder, lower symbol first on ties. Decoders consume the transmitted model; they do not renormalize it.

**Stripe syntax and inversion.** Stripe i has `m=min(T,N−i*T)` symbols. Its directory length must be in `[16,16+2*m]`; all lengths must sum exactly to `stream_bytes−side`. Read four LE u32 initial states in lane order, each in `[L,256L)`, L=2²³. Remaining bytes are one shared renormalization sequence. Process local j=0..m−1 in increasing order:

```text
lane = j mod 4
x = state[lane]; u = x & 4095
symbol,b,f = inverse_table[context[i*T+j]][u]
emit symbol
x = f*(x >> 12) + (u-b)
while x < L:
    require byte available in this stripe
    x = (x << 8) | next_byte()
state[lane] = x
```

All lanes including inactive ones must end at L, and all bytes must be consumed exactly. The pre-refill state is at least 2¹¹; at most two bytes are needed. No speculative read beyond a stripe. Do not reorder competing lane refills. The encoder starts each lane at L, traverses j **backwards**, and while `x ≥ f*2¹⁹` appends the low byte and shifts x right by 8. Then `x=(x div f)*4096+(x mod f)+b`. Emit the four resulting words followed by the **reverse of the entire stripe's** appended byte sequence. Use unsigned arithmetic: the threshold for f=4096 is 2³¹. A 32,768-symbol stripe can require a bound of 65,552 bytes, hence u32 lengths even for the smaller stripe profile.

## 8. Encoder policy and cost accounting (not additional wire syntax)

**Tensor and metadata handling.** The encoder indexes little-endian GGUF v2/v3 using each file's own alignment and data start. Pair by literal tensor name and all dimensions. Unsupported layouts, gaps and trailers remain bytes. F32, F16 and BF16 do not use QUANT. A failed GGUF index can fall back to byte coding. The serialized target directory itself restores the target names and layout.

* The target metadata prefix up to its data start (including tensor directory and padding) competes as ordinary byte records versus a KV-assisted alternative. Match KV key and serialized entry length, compare exact bytes in ≤4 MiB pieces. Coalesce COPY only when both source and target remain contiguous and the bound holds. Encode intervening bytes normally. Require a strict byte saving including record headers; otherwise keep plain. There is no serialized KV dictionary.
* For an absent name, a dimension-mismatched name, or a same-name tensor with a different quantization type, aliases can propose same-shape base tensors including `output.weight` ↔ `token_embd.weight`, suffix and bounded sample matches. A sample or correlation is only a hint. COPY requires equality of the entire referenced interval. A candidate may also use XOR+Z, QUANT or literal fallbacks. Keep an alias only if its complete framed tensor strictly beats the no-base alternative (when absent/dimension-mismatched) or the same-name encoding (when the same-name tensor differs in type, with an exact byte-identical COPY fast path). Aliasing never changes offset semantics or introduces a target-to-target dependency. The same base range may serve multiple targets.
* Quantized pairs use whole rows up to 2²⁰ weights, splitting an oversized row at common block boundaries and disabling matrix modes for that case. The encoder may shortlist weight fits and entropy models by estimates; estimates are **not** charged as actual sizes. Header stages can minimize stored lengths separately because every legal stage 1 restores the same bits. Residual context selection can coarsen phase9 to phase5 and/or drop scale without reordering ranks.
* Per tensor, accumulate actual framed bytes for four candidate sets: ordinary/identity/scalar; that set plus affine; baseline plus rank; all. With and without rank separately, admit affine if `100*with_affine ≤ 99*without_affine`. Admit the gated rank alternative only for a strict improvement over the gated no-rank result. The temporary spool and selection descriptors are not on wire.
* Encoder-only options: `no_phase`, `no_phase9`, `no_scale_ctx`, `no_hdr_pred`, `no_hdr_anchor`, `no_hdr_rans`, `no_affine`, `no_lowrank`, `no_kv_diff`, `no_alias`, `no_large_stripe`. The last selects 8,192 instead of 32,768 symbols. There is no BOX option in v2.

**Strict size guard.** Internal Zstd trials use level 5. For every target the reference pass produces a pledged-size, single-worker, level-9 whole-target stream with 1 MiB input calls, final frame flush, no checksum or dictionary. For `nt ≤ 8 MiB` it **also** compresses the complete target in one level-9 call and substitutes that frame if strictly smaller. Z (returned as `reference_bytes`) is the resulting byte count. Match the reference implementation, chunking and library version when comparing Z; for larger targets the guarantee is relative to the specified stream, not arbitrary one-shot or CLI output. Let P be the framed size including the envelope. If `P ≥ Z+88` or `200*P > 201*Z`, replace the delta with the whole-target stream, wrapped if `Z ≥ 17,600` (exactly when 88 bytes fit the half-percent margin), otherwise bare. Check `200*final_bytes ≤ 201*Z` with overflow-safe arithmetic. A low fraction of uncompressed target size is not proof of this bound. This is an **encoder selection rule**, not a requirement to recompress on decode.

**Native selection policy.** `--guard strict` always runs this pass.
The default `--guard auto` runs it only for `nt ≤ 32 MiB` or
`20*P > 13*nt`; `--guard off` never runs it. When skipped, the encoder
reports `reference_bytes=0` and **does not guarantee** the 100.5% bound.
These decisions do not affect decoding.

**Physical byte ledger.**

| Returned key | Exact selected bytes |
|---|---|
| `metadata` | Entire metadata-prefix records, including record headers |
| `side_info` | Envelope if present; nonmetadata 29-byte records' prefixes, QUANT 17-byte prefixes, stored weight sides, 4-byte stage splits, **all** rANS prefixes/models/directories |
| `headers` | Stored header streams after excluding the side charges above; includes header rANS states and refill bytes |
| `residuals` | XOR+Z payloads and weight-rank streams after excluding rANS side charges; includes their states and refill bytes |
| `fallback_raw` | Nonmetadata RAW/ZSTD payloads or the selected whole-target Zstd stream |

ZERO/COPY have no payload. Whole-target replacement discards all delta costs. The five keys sum to the physical file size; no external digest is silently billed as embedded bytes.

**Attribution caveat.** No record flag marks the end of the GGUF prefix.
Without the base, opaque COPY or XOR+Z records can prevent an inspector from
determining it. If `metadata_known=false`, prefix records are charged as
ordinary records; the physical total is still exact. For exact attribution
provide the trusted decoded prefix length (through directory and alignment
padding) with `inspect --metadata-bytes N`, not the stored length.

## 9. Bit-level conformance vectors

Numeric words below are written most significant hex digit first. Byte strings are in wire or physical memory order, so a half word `3c00` is the byte pair `00 3c`. All fixtures are synthetic. These are **decode** targets, not assertions that a cost-minimizing encoder will choose those modes for tiny inputs.

### 9.1 Half, weight and ordered-key tests

| Half word | Exact binary64 bits | Value |
|---|---|---|
| `0000` | `0000000000000000` | +0 |
| `8000` | `8000000000000000` | −0 |
| `0001` | `3e70000000000000` | 2⁻²⁴ |
| `03ff` | `3f0ff80000000000` | 1023 × 2⁻²⁴ |
| `0400` | `3f10000000000000` | 2⁻¹⁴ |
| `3555` | `3fd5540000000000` | 0.333251953125 |
| `bc00` | `bff0000000000000` | −1 |
| `7bff` | `40effc0000000000` | 65504 |

Direct binary64 → saturated half, at halfway values: `3e60000000000000 → 0000`, `be60000000000000 → 8000`, `3e78000000000000 → 0002`, `3ff0020000000000 → 3c00`, `3ff0060000000000 → 3c02`, `40effe0000000000 → 7bff`. The last is 65520, clipped, not infinity. `Ahalf(−0)=0000`. Raw `7c00`, `fc00`, `7e01` are never legal weight parameters, but are legal physical header bits. A Q4_1 grid d=`3c00`, m=`7e01` yields **both** step and bias zero and retains m verbatim.

For x=−3, w0 gives −3. w1 side `0038` gives −1.5. With R=4, W=32, w2 sides `0040` repeated 4 then `00b8` repeated 32 give +3. With those dimensions, w3 side `0038 01` followed by `0040` repeated 4 and `0034` repeated 32 gives −1.0 (−1.5 + 2×0.25). Its 75 decoded bytes start U at offset 3. Store mode `83` only when the side is actually Zstd-compressed and strictly shorter.

| Predicted h → true h | Predicted key → true key | Zigzag word z |
|---|---|---|
| `8000 → 0000` | `7fff → 8000` | `0002` |
| `0000 → 8000` | `8000 → 7fff` | `0001` |
| `bc00 → 3c00` | `43ff → bc00` | `f002` |
| `3c00 → bc00` | `bc00 → 43ff` | `f001` |
| `7e00 → 7e01` | `fe00 → fe01` | `0002` |
| `ffff → 7fff` | `0000 → ffff` | `0001` |
| `8000 → 7fff` | `7fff → ffff` | `ffff` |

### 9.2 Two-stage rescale and analytical tests

Q4_K, F=1, S=3, one block. Base header `003e0038004183c50001c2c34750eaff`, target `003c00383f03c3080001c2c34a60def1`. Thus d goes 1.5 → 1, m stays 0.5. Stage-1 z words are `03ff,0000`, because d moves −512 ordered units. Stage 2:

```text
base sc     0  1  3  5  7 16 42 63   base mn    0 1 2 3 4 5 62 63
pred sc     0  2  4  8 10 24 63 63   pred mn    0 1 2 3 4 5 62 63
true sc    63  3  3  8 10  0 62  1   true mn    0 1 2 3 4 6 61 63
zigzags     1  2  1  0  0 47  1  4              0 0 0 0 0 2  1  0
contexts    1  1  1  1  1  1  1  1              2 2 2 2 2 2  2  2
```

Q6_K, S=3, base d=−1 and true d=0.5: for base signed scales `[−128,−127,−64,−32,−16,−8,−1,0,1,7,8,16,32,63,64,127]`, predict `[127,127,127,64,32,16,2,0,−2,−14,−16,−32,−64,−126,−128,−128]`. Contexts are `[3,3,3,3,2,1,0,0,0,0,1,2,3,3,3,3]`. A predicted +127 and true −128 give z=2 modulo 256. Changing true d to ±0 or NaN sets every prediction and context to zero.

**Analytical `true_h` tests.** One 256-value block each, row-major groups g then index j. For types 12 and 13 use `p[g,j]=((j mod 16)−8)*(g+1)+(j mod 3)/4` for g=0..7, j=0..31; true d=0.25,m=1.5 (bytes `0034003e`). Type 14 uses `p[g,j]=(−1)^g*(g+1)*(j−8)` for g,j=0..15 and true d=−0.0625 (bytes `00ac`). Other true header bytes may be zero. The following are **predictor outputs**, not final restored headers:

| Type | Unanchored analytical bytes | Analytical bytes with `true_h` |
|---|---|---|
| 12 | `10300c3c8890d8e08890d7df77ff77ff` | `10300c3c44484c90458b9095b4085cb0` |
| 13 | `cd2b043c8890d8e08890d8df77ff77ff` | `cd2b043c02040608458b9095aa0c5daf` |
| 14 | `08f018e028d038c048b058a0689078800028` | `fc08f410ec18e420dc28d430cc38c4400028` |

Observe that `true_h` changes only predicted subscales. For example the last row still ends in predicted `0028`; **write `00ac`** after restoring the target. To feed these p vectors through a native API, use four zero Q4_K base blocks, W=256, wm=3, α=1, r=1, U all ones, V equal to the specified 256 half-representable values. This produces four copies of the test block.

### 9.3 Rank and threshold tests

Set K=16, rm=15, sb=1.5, st=1, at=0, p=u, hence Q=2. For u in `[0,.10,.20,.28,.35,.40,.45,.48,.50,15,15.25]` contexts are `[18,19,20,21,22,23,24,25,25,18,26]`. At u=1.8 binary64 subtraction yields phi≈−0.19999999999999996 (P=1), whereas u=3.8 gives phi≈−0.20000000000000018 (P=2). Never apply a tolerance. Scale ratios `[0.5,0.75,1.5,3]` map to `[0,1,2,3]`.

| u | h | phi | Context | Codes for ranks 0 through 15 |
|---:|---:|---:|---:|---|
| 1.5 | 2 | −0.5 | 25 | 2 1 3 0 4 5 6 7 8 9 10 11 12 13 14 15 |
| 2.5 | 2 | +0.5 | 25 | 2 3 1 4 0 5 6 7 8 9 10 11 12 13 14 15 |
| 12.75 | 13 | −0.25 | 20 | 13 12 14 11 15 10 9 8 7 6 5 4 3 2 1 0 |
| 15.25 | 15 | 0 | 26 | 15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0 |

For u=1.5, rm=11 uses 5 classes, context 13, same code order. With rm=10, context 2, positive orientation and the second row's code order. If sb=0 or st=0 the center and context are zero regardless of p; q=r.

### 9.4 Four-lane entropy bytes

K=16, 64 symbols `[0,1,2,3]` repeated 16 times, context 2 throughout. Frequencies 1024 each, side=23, one stripe length 32. Entire stream below: first line side, second line state words, third line common refill sequence.

```text
17 00 0f 04 00 00 00 00 03 07 00 00 00 00 04 00 04 00 04 20 00 00 00
00 00 80 00 55 05 80 00 aa 0a 80 00 ff 0f 80 00
00 55 aa ff 00 54 a8 fc 00 54 a8 fc 00 00 00 00
```

Boundary case: K=16, 32,769 copies of symbol 7, every context 35. The last stripe has only one active lane. Both stripes have zero refill bytes. Note the zero support-mask byte after `07`.

```text
12 00 0f 00 00 00 00 08 07 00 10 00 00 00 10 00 00 00
00 00 80 00 00 00 80 00 00 00 80 00 00 00 80 00
00 00 80 00 00 00 80 00 00 00 80 00 00 00 80 00
```

For the latter vector, set byte 9 to `80` (nonzero support padding), byte 10 to `0f` (short stripe), byte 18 to `01` (wrong terminal state), or append a byte; each must fail independently.

### 9.5 Complete framed golden patch

Hex below is one **303-byte file**, not a hex string stored inside a patch. No GGUF parser is needed. Construct the 576-byte base by repeating four times: the 16-byte base header of §9.2, then byte `33` repeated 128 times. Expected target repeats four times: the 16-byte target header from §9.2, then 32 copies **each**, in order, of `20`, `34`, `03`, `f3`. The SHA-256 digests are embedded at offsets 24 and 56.

```text
47444c32020000004002000000000000400200000000000016a890679d7a7b29
381bdac53b21cd3c9f03ab3a48d0bd6b77a7ff34a7425812236947c167b0c136
5baa80275e7eff1414b279302adab6cd3160611757db88260540020000ba0000
0000000000000000000000000000000000400200000c0c00b50f000100000000
0000870000004100000031000f0f00000000ff00000000000000000000000000
0000000000000000000000000000000000000003000000100000000000800000
008000000080000000800027000f06000000002f170000000000000000000004
ff050102000202030000ff0b01021b000000c0d6fd00e2ea1f194a39fc00c0f1
1a5019ffb4d8226594b7614b5d12000f81060002080000000000001000000000
008000000080000000800000008000
```

One QUANT record, payload 186, bt=t=12, wm=0, hm=`b5`, rm=`0f`, W=256, n=1024. Header length 135 = 4+65+66. The three rANS side lengths are 49,39,18; weight ranks are all zero. Per 32-code group in each block contexts are `[0,7,25,10,10,0,9,35]` and centers `[0,2,4,3,3,0,3,15]`. The ledger is metadata 0, headers 43, side_info 244, residuals 16, fallback_raw 0. This deliberate decoder fixture bypasses encoder rate selection.
