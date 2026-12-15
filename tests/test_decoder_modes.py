"""Optional offline decoder coverage; same environment as test_interop.py.

Use the pinned Round 2 primitives, but force header/weight/rank combinations
instead of letting the encoder discard expensive trials. This is a wire
conformance test, not a compression comparison. Every patch must be accepted
by Round 2 public decode as well as native apply, verify and inspect.
"""
import hashlib
import os
from pathlib import Path
import random
import struct
import tempfile

from test_interop import c, cli, counts, np  # pinned oracle and CLI assertions


RANK_MODES = [i for i in range(16) if not (i & 4) or i & 1]


def header_modes():
    """All legal (base type, target type, hm), with w1 selected for F=3."""
    for bt in c._QT:
        for t in c._QT:
            for hm in range(256):
                f, coder, s = hm & 3, (hm >> 2) & 3, (hm >> 4) & 7
                if coder == 3 or s > 4 or (t < 12 and hm >= 16):
                    continue
                if bt != t and (f | s) & 1:
                    continue
                yield bt, t, hm


def blocks(t, n, seed):
    block, stride, hs, _ = c._QT[t]
    raw = np.full((n // block, stride), seed, dtype=np.uint8)
    header = raw[:, -hs:] if t == 14 else raw[:, :hs]
    header[:, :] = np.arange(hs, dtype=np.uint8) * 3 + seed
    # Subnormal, two NaN payloads, signed zero, infinities, ordinary normal.
    words = [0x0031, 0x7fdd, 0xfd12, 0x8000, 0, 0x7c00, 0xfc00, 0x3a00]
    col = hs - 2 if t == 14 else 0
    for row in range(len(header)):
        word = words[(row + seed) % len(words)]
        header[row, col] = word & 255
        header[row, col + 1] = word >> 8
    return raw.tobytes()


def forced(bt, t, hm, index, n=4096, rank=1):
    width = 256
    block, _, hs, alphabet = c._QT[t]
    count, dims = n // block, n // width + width
    base, data = blocks(bt, n, 43), blocks(t, n, 84)
    f, coder, s = hm & 3, (hm >> 2) & 3, (hm >> 4) & 7
    wm = 1 if f == 3 else index % 4
    side = (b"", b"\x00\x38", b"\x00\x3c" * dims,
            b"\x00\x38" + bytes([rank]) + b"\x52\x32" * (dims * rank))[wm]
    packed = wm >= 2 and (index % 8 < 4 or n == c._MAXE)
    wire = c._compress(side) if packed else side
    assert not packed or len(wire) < len(side) < n
    rm = RANK_MODES[index % len(RANK_MODES)]
    stripe = (8192, 32768)[index % 2]

    # The oracle's first pass supplies exact logical ranks and analytical
    # header predictors, independent of the entropy modes chosen below.
    plain = np.empty((count, hs), "u1")
    anchored = np.empty_like(plain)
    ranks = np.empty(n, "u1")
    contexts = np.empty_like(ranks)
    rc = c._ans_lib().gd_r2_prepare_ranks(
        bt, t, wm, rm, n, width, base, side, len(side), data,
        c._addr(ranks), c._addr(contexts), None, c._addr(plain), c._addr(anchored))
    assert rc == 0

    def analysis(truth):
        return plain if truth is None else anchored

    bh = c._raw_h(bt, base)
    headers = c._raw_h(t, data)
    words = c._halves(t, headers)
    if f:
        predicted = c._half_pred(t, bh, f, side, analysis)
        words = c._zigmod(c._h_order(words), c._h_order(predicted), 65535)
    symbols = words.astype("<u2").view("u1").T.copy().ravel()
    if coder:
        ctx = c._half_context(count, 2 * words.shape[1], coder)
        first = c._ans_encode(symbols, ctx, 256, stripe)
    else:
        first = c._compress(symbols.tobytes())
    hside = c._ans_side(first) if coder else 0
    head = first
    if t >= 12:
        k = 256 if t == 14 else 64
        logical = c._sub(t, headers)
        pred = c._sub_pred(t, bh, headers, s, analysis)
        if s:
            logical = c._zigmod(logical, pred, k - 1).astype("u1")
        if hm & 128:
            ctx = c._sub_context(t, bh, headers, s, pred)
            second = c._ans_encode(logical.ravel(), ctx, k, stripe)
            hside += c._ans_side(second)
        else:
            second = c._compress(logical.tobytes())
        hside += 4
        head = struct.pack("<I", len(first)) + first + second

    if rm & 8:
        body = c._ans_encode(ranks, contexts, alphabet, stripe)
        rside = c._ans_side(body)
    else:
        body = c._compress(ranks.tobytes())
        rside = 0
    mode = wm | (128 if packed else 0)
    prefix = c._Q.pack(bt, t, mode, hm, rm, width, len(wire), len(head))
    payload = prefix + wire + head + body
    assert len(payload) <= len(data)
    return base, data, payload, len(head) - hside, len(body) - rside


def run_batch(folder, records):
    base, target, patch = bytearray(), bytearray(), bytearray()
    headers = residuals = 0
    for b, t, payload, hbytes, rbytes in records:
        patch += c._FRAME.pack(5, len(t), len(payload), len(target), len(base), len(b))
        patch += payload
        base += b
        target += t
        headers += hbytes
        residuals += rbytes
    patch = c._FILE.pack(c._MAGIC, 2, 0, 0, len(base), len(target),
                         hashlib.sha256(base).digest(), hashlib.sha256(target).digest()) + patch
    assert len(base) + len(target) + len(patch) < 5_000_000
    bpath, ppath, out = (folder / name for name in ("base", "patch", "out"))
    bpath.write_bytes(base)
    ppath.write_bytes(patch)
    c.decode(str(bpath), str(ppath), str(out))
    assert out.read_bytes() == target
    ledger = dict(metadata=0, headers=headers, residuals=residuals, fallback_raw=0,
                  side_info=len(patch) - headers - residuals)
    hist = counts(patch)
    for result in (cli("inspect", ppath),
                   cli("verify", bpath, ppath, "-j", 20)):
        assert result["ledger"] == ledger
        assert all(result[k] == v for k, v in hist.items())
    for j in (1, 8):
        out.unlink()
        stats = cli("apply", bpath, ppath, "-o", out, "-j", j)
        assert out.read_bytes() == target and stats["target_verified"]
        assert stats["ledger"] == ledger and stats["records"][5] == len(records)


def main():
    os.environ["GDL2_DISABLE_NATIVE"] = "0"
    assert c._ans_lib() is not None, "Round 2 C99 oracle unavailable"
    modes = list(header_modes())
    assert len(modes) == 1386
    random.Random(675).shuffle(modes)
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        for start in range(0, len(modes), 250):
            batch = [forced(*spec, i) for i, spec in enumerate(modes[start:start+250], start)]
            run_batch(folder, batch)
        print("PASS 1386 (bt,t,hm) tuples, 64 type pairs; varied all 12 rm and 4 wm, "
              "both stripes and compressed/uncompressed sides")
        # Max physical header size (Q5_1), Q6_K header-last and widest
        # alphabet (Q8_0). Force 128 or 32 rANS stripes where applicable.
        for t, hm, index, rank in ((7, 6, 7, 8), (14, 198, 11, 16), (8, 6, 8, 1)):
            run_batch(folder, [forced(t, t, hm, index, c._MAXE, rank)])
        print("PASS three maximal 1048576-weight tiles; R2 decode, native inspect, "
              "verify -j20, apply -j1/-j8, byte ledgers and histograms")


if __name__ == "__main__":
    main()
