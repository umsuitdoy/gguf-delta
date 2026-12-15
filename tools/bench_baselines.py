#!/usr/bin/env python3
"""Reproducible local baseline suite for gguf-delta comparisons.

Implements all six size-accounting baselines reported in README.md and
docs/BENCHMARKS.md without external repository checkouts:

  1. base_zstd(-9)          Standalone `zstd -9 -T0` on target GGUF.
  2. base_xet_cdc           Local Hugging Face Xet simulation: streaming CDC
                            (8–128 KiB, ~64 KiB avg, marker 0xA55A),
                            BLAKE2b-128 dedup, min(zstd-1(raw), zstd-1(BG4))
                            on novel chunks, + 24 B/chunk metadata.
  3. base_zstd_patch        Whole-file `zstd -3 -T0 --long=30/31 --patch-from`.
  4. base_zstd_tensor_patch Header `zstd -9 --patch-from` + per-tensor
                            `zstd -3 --long=27..30 --patch-from` + 32 B/tensor.
  5. base_bitx_zipnn_xor    GGUF re-implementation of BitX / ZipNN-delta:
                            exact tensor dedup + same-length bitwise XOR +
                            min(raw, BG2, BG4) + Zstd (capped at standalone),
                            plus header delta and 32 B/tensor framing.
  6. base_ggml_block_xor    Layout-aware variant adding GGML block-stride
                            byte-plane transposition (e.g. 144 planes for Q4_K,
                            210 for Q6_K) plus optional order-0 Shannon entropy
                            lower bound per byte plane.

Note: For fast multithreaded Rust evaluation of BitX / GGML Block-XOR with
per-byte-plane 32 KiB striped rANS (`gdelta-core::rans::encode`), run:
    cargo run --release --locked --example baseline_bench -- <base> <target>

Requirements: Python 3.11+, NumPy, and either Python 3.14 stdlib
`compression.zstd` or the `zstandard` package (plus `zstd` CLI on PATH for
`--patch-from` baselines).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import compression.zstd as _zstd_stdlib  # Python 3.14+
except ImportError:
    _zstd_stdlib = None

try:
    import zstandard as _zstd_pkg
except ImportError:
    _zstd_pkg = None


def zstd_compress(data: bytes, level: int = 3) -> bytes:
    if _zstd_stdlib is not None:
        return _zstd_stdlib.compress(data, level=level)
    if _zstd_pkg is not None:
        return _zstd_pkg.ZstdCompressor(level=level).compress(data)
    raise RuntimeError(
        "No Python Zstandard binding found. Use Python 3.14+ (compression.zstd) "
        "or `pip install zstandard`."
    )


# ---------------------------------------------------------------------------
# GGUF v2/v3 parser (tensor table + raw header prefix)
# ---------------------------------------------------------------------------

GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

SCALAR_FMT = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}

# ggml_type -> (name, block_elements, block_bytes)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
}


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _skip_val(f, vtype: int):
    if vtype in SCALAR_FMT:
        fmt = SCALAR_FMT[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_str(f)
    if vtype == GGUF_TYPE_ARRAY:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in SCALAR_FMT:
            f.seek(cnt * struct.calcsize(SCALAR_FMT[et]), os.SEEK_CUR)
        else:
            for _ in range(cnt):
                _skip_val(f, et)
        return None
    raise ValueError(f"Unknown GGUF metadata value type: {vtype}")


def parse_gguf(path: str) -> Dict[str, Any]:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            v = _skip_val(f, vt)
            if k == "general.alignment":
                alignment = int(v)

        tensors: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gtype, offset = struct.unpack("<IQ", f.read(12))
            ne = 1
            for d in dims:
                ne *= d
            if gtype not in GGML_TYPES:
                raise ValueError(f"Unsupported ggml_type {gtype} for {name}")
            tname, bel, bby = GGML_TYPES[gtype]
            if ne % bel != 0:
                raise ValueError(f"Tensor {name} ne={ne} not divisible by {bel}")
            tensors[name] = {
                "name": name,
                "dims": dims,
                "ne": ne,
                "gtype": gtype,
                "tname": tname,
                "bel": bel,
                "bby": bby,
                "offset": offset,
                "nbytes": (ne // bel) * bby,
            }
            order.append(name)

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
        f.seek(0)
        header_bytes = f.read(data_start)

    return {
        "path": path,
        "size": size,
        "version": version,
        "alignment": alignment,
        "data_start": data_start,
        "header_bytes": header_bytes,
        "tensors": tensors,
        "tensor_order": order,
    }


def _read_tensor(info: Dict[str, Any], name: str) -> bytes:
    t = info["tensors"][name]
    with open(info["path"], "rb") as f:
        f.seek(info["data_start"] + t["offset"])
        return f.read(t["nbytes"])


# ---------------------------------------------------------------------------
# Byte-grouping / block-plane transforms & Shannon entropy lower bound
# ---------------------------------------------------------------------------


def _transpose_stride(data: bytes, stride: int) -> bytes:
    n = len(data)
    rem = n % stride
    main_len = n - rem
    if main_len == 0 or stride <= 1:
        return data
    arr = np.frombuffer(data, dtype=np.uint8, count=main_len).reshape(-1, stride)
    out = np.ascontiguousarray(arr.T).tobytes()
    return out + data[main_len:] if rem else out


def _shannon_plane_bytes(arr_u8: np.ndarray, stride: int) -> int:
    """Zero-overhead order-0 Shannon entropy floor summed across `stride` planes."""
    n = arr_u8.size
    rem = n % stride
    main_len = n - rem
    total_bits = 0.0
    if main_len > 0:
        planes = arr_u8[:main_len].reshape(-1, stride)
        rows = planes.shape[0]
        inv = 1.0 / rows
        for col in range(stride):
            counts = np.bincount(planes[:, col], minlength=256)
            nz = counts[counts > 0].astype(np.float64)
            p = nz * inv
            total_bits -= float(np.sum(nz * np.log2(p)))
    if rem > 0:
        counts = np.bincount(arr_u8[main_len:], minlength=256)
        nz = counts[counts > 0].astype(np.float64)
        p = nz / rem
        total_bits -= float(np.sum(nz * np.log2(p)))
    return int(math.ceil(total_bits / 8.0))


# ---------------------------------------------------------------------------
# Baselines 1–3: Standalone Zstd-9, Xet CDC simulation, Whole-file zstd patch
# ---------------------------------------------------------------------------


def _cdc_split_iter(
    path: str,
    min_sz: int = 8192,
    max_sz: int = 131072,
    marker: bytes = b"\xa5\x5a",
):
    buf = bytearray()
    with open(path, "rb") as f:
        while True:
            if len(buf) < max_sz + 65536:
                more = f.read(4 * 1024 * 1024)
                if more:
                    buf.extend(more)
                elif not buf:
                    break
            if not buf:
                break
            n = len(buf)
            if n <= min_sz:
                yield bytes(buf)
                buf.clear()
                continue
            search_end = min(max_sz, n)
            idx = buf.find(marker, min_sz, search_end)
            end = (idx + 2) if idx != -1 else search_end
            yield bytes(buf[:end])
            del buf[:end]


def eval_base_zstd(target_path: str, level: int = 9) -> Dict[str, Any]:
    target_size = os.path.getsize(target_path)
    zstd_bin = shutil.which("zstd")
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="gdelta_zstd_") as td:
        out_p = os.path.join(td, "out.zst")
        if zstd_bin:
            subprocess.run(
                [zstd_bin, f"-{level}", "-T0", "-q", "-f", target_path, "-o", out_p],
                check=True,
                timeout=600,
            )
            c_bytes = os.path.getsize(out_p)
        else:
            with open(target_path, "rb") as fin:
                c_bytes = len(zstd_compress(fin.read(), level=level))
    dt = time.perf_counter() - t0
    return {
        "name": f"base_zstd(-{level})",
        "target_bytes": target_size,
        "patch_bytes": c_bytes,
        "ratio_pct": round(100.0 * c_bytes / target_size, 4),
        "sec": round(dt, 3),
    }


def eval_base_xet_cdc(base_path: str, target_path: str) -> Dict[str, Any]:
    """Local simulation of Hugging Face Xet CDC dedup + BG4 + zstd-1."""
    target_size = os.path.getsize(target_path)
    t0 = time.perf_counter()
    base_hashes = set()
    for ch in _cdc_split_iter(base_path):
        base_hashes.add(hashlib.blake2b(ch, digest_size=16).digest())

    novel_raw = 0
    novel_comp = 0
    n_chunks = 0
    n_hits = 0
    for ch in _cdc_split_iter(target_path):
        n_chunks += 1
        h = hashlib.blake2b(ch, digest_size=16).digest()
        if h in base_hashes:
            n_hits += 1
        else:
            novel_raw += len(ch)
            c_plain = len(zstd_compress(ch, level=1))
            c_bg4 = len(zstd_compress(_transpose_stride(ch, 4), level=1))
            novel_comp += min(c_plain, c_bg4)
    total = novel_comp + n_chunks * 24
    dt = time.perf_counter() - t0
    return {
        "name": "base_xet_cdc",
        "target_bytes": target_size,
        "patch_bytes": total,
        "ratio_pct": round(100.0 * total / target_size, 4),
        "raw_novel_pct": round(100.0 * novel_raw / target_size, 4),
        "chunk_hit_pct": round(100.0 * n_hits / max(n_chunks, 1), 4),
        "sec": round(dt, 3),
    }


def eval_base_zstd_patch(base_path: str, target_path: str, level: int = 3) -> Dict[str, Any]:
    target_size = os.path.getsize(target_path)
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        return {"name": "base_zstd_patch", "error": "zstd CLI not found on PATH"}
    base_sz = os.path.getsize(base_path)
    wlog = 30 if base_sz <= (1 << 30) else 31
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="gdelta_zpatch_") as td:
        out_p = os.path.join(td, "patch.zst")
        proc = subprocess.run(
            [
                zstd_bin,
                f"-{level}",
                "-T0",
                f"--long={wlog}",
                f"--patch-from={base_path}",
                "-q",
                "-f",
                target_path,
                "-o",
                out_p,
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            return {
                "name": "base_zstd_patch",
                "error": proc.stderr.strip() or f"zstd exited with code {proc.returncode}",
                "wlog": wlog,
            }
        c_bytes = os.path.getsize(out_p)
    dt = time.perf_counter() - t0
    return {
        "name": "base_zstd_patch",
        "target_bytes": target_size,
        "patch_bytes": c_bytes,
        "ratio_pct": round(100.0 * c_bytes / target_size, 4),
        "wlog": wlog,
        "sec": round(dt, 3),
    }


# ---------------------------------------------------------------------------
# Baselines 4–6: Tensor-aligned Zstd patch, BitX/ZipNN XOR, GGML Block-XOR
# ---------------------------------------------------------------------------


def _zstd_patch_bytes(base_data: bytes, target_data: bytes, level: int, zstd_bin: Optional[str]) -> int:
    if not zstd_bin:
        return len(zstd_compress(target_data, level=level))
    with tempfile.TemporaryDirectory(prefix="gdelta_tp_") as td:
        bp = os.path.join(td, "b.bin")
        tp = os.path.join(td, "t.bin")
        op = os.path.join(td, "p.zst")
        with open(bp, "wb") as fb:
            fb.write(base_data)
        with open(tp, "wb") as ft:
            ft.write(target_data)
        wlog = 27
        while (1 << wlog) < max(len(base_data), 1) and wlog < 30:
            wlog += 1
        proc = subprocess.run(
            [
                zstd_bin,
                f"-{level}",
                f"--long={wlog}",
                f"--patch-from={bp}",
                "-q",
                "-f",
                tp,
                "-o",
                op,
            ],
            capture_output=True,
            timeout=300,
        )
        if proc.returncode != 0:
            return len(zstd_compress(target_data, level=level))
        return os.path.getsize(op)


def eval_tensor_baselines(
    base_path: str,
    target_path: str,
    zstd_level: int = 3,
    allow_alias: bool = False,
    include_tensor_patch: bool = False,
    include_shannon: bool = False,
    threads: int = 4,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    binfo = parse_gguf(base_path)
    tinfo = parse_gguf(target_path)
    zstd_bin = shutil.which("zstd")

    hdr_patch_bytes = _zstd_patch_bytes(binfo["header_bytes"], tinfo["header_bytes"], 9, zstd_bin)

    # Optional cross-name exact-copy lookup table (by byte length -> [(sha256, name)]).
    base_by_len: Dict[int, List[Tuple[bytes, str]]] = {}
    if allow_alias:
        by_len_names: Dict[int, List[str]] = {}
        for nm, meta in binfo["tensors"].items():
            by_len_names.setdefault(meta["nbytes"], []).append(nm)
        for length, names in by_len_names.items():
            entries = []
            for nm in names:
                raw = _read_tensor(binfo, nm)
                entries.append((hashlib.sha256(raw).digest(), nm))
            base_by_len[length] = entries

    def eval_one(nm: str) -> Tuple[bool, bool, int, int, int, int]:
        tm = tinfo["tensors"][nm]
        tdata = _read_tensor(tinfo, nm)
        bm = binfo["tensors"].get(nm)
        bdata: Optional[bytes] = None
        if bm is not None and bm["nbytes"] == tm["nbytes"]:
            bdata = _read_tensor(binfo, nm)
            if bdata == tdata:
                return True, True, 0, 0, 0, 0

        if allow_alias and tm["nbytes"] in base_by_len:
            th = hashlib.sha256(tdata).digest()
            for bh, bnm in base_by_len[tm["nbytes"]]:
                if bh == th and _read_tensor(binfo, bnm) == tdata:
                    return True, True, 0, 0, 0, 0

        same_len = bdata is not None
        stride = tm["bby"]

        # Standalone candidates (raw, BG4 for BitX; + block transpose for BlkXOR).
        c_s_raw = len(zstd_compress(tdata, level=zstd_level))
        c_s_bg4 = len(zstd_compress(_transpose_stride(tdata, 4), level=zstd_level))
        bitx = min(c_s_raw, c_s_bg4)
        blk = bitx
        if stride > 1 and stride != 4:
            blk = min(blk, len(zstd_compress(_transpose_stride(tdata, stride), level=zstd_level)))

        shannon = 0
        if include_shannon:
            t_arr = np.frombuffer(tdata, dtype=np.uint8)
            shannon = min(
                _shannon_plane_bytes(t_arr, 1),
                _shannon_plane_bytes(t_arr, 2),
                _shannon_plane_bytes(t_arr, 4),
            )
            if stride > 1 and stride not in (2, 4):
                shannon = min(shannon, _shannon_plane_bytes(t_arr, stride))

        if same_len and bdata is not None:
            x_arr = np.bitwise_xor(
                np.frombuffer(tdata, dtype=np.uint8),
                np.frombuffer(bdata, dtype=np.uint8),
            )
            xdata = x_arr.tobytes()
            c_x_raw = len(zstd_compress(xdata, level=zstd_level))
            c_x_bg2 = len(zstd_compress(_transpose_stride(xdata, 2), level=zstd_level))
            c_x_bg4 = len(zstd_compress(_transpose_stride(xdata, 4), level=zstd_level))
            bitx = min(bitx, c_x_raw, c_x_bg2, c_x_bg4)
            blk = min(blk, bitx)
            if stride > 1 and stride not in (2, 4):
                blk = min(blk, len(zstd_compress(_transpose_stride(xdata, stride), level=zstd_level)))
            if include_shannon:
                shannon = min(
                    shannon,
                    _shannon_plane_bytes(x_arr, 1),
                    _shannon_plane_bytes(x_arr, 2),
                    _shannon_plane_bytes(x_arr, 4),
                )
                if stride > 1 and stride not in (2, 4):
                    shannon = min(shannon, _shannon_plane_bytes(x_arr, stride))

        tpatch = 0
        if include_tensor_patch:
            if bm is not None:
                braw = bdata if bdata is not None else _read_tensor(binfo, nm)
                tpatch = min(c_s_raw, _zstd_patch_bytes(braw, tdata, zstd_level, zstd_bin))
            else:
                tpatch = c_s_raw

        return False, same_len, bitx, blk, tpatch, shannon

    order = tinfo["tensor_order"]
    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        rows = list(ex.map(eval_one, order))

    n_tensors = len(order)
    framing = n_tensors * 32
    exact_tensors = sum(1 for r in rows if r[0])
    same_len_tensors = sum(1 for r in rows if r[1])
    bitx_total = hdr_patch_bytes + framing + sum(r[2] for r in rows)
    blk_total = hdr_patch_bytes + framing + sum(r[3] for r in rows)
    target_size = tinfo["size"]

    out: Dict[str, Any] = {
        "base_bytes": binfo["size"],
        "target_bytes": target_size,
        "n_tensors": n_tensors,
        "exact_tensors": exact_tensors,
        "same_len_tensors": same_len_tensors,
        "hdr_patch_bytes": hdr_patch_bytes,
        "zstd_level": zstd_level,
        "allow_alias": allow_alias,
        "base_bitx_zipnn_xor": {
            "patch_bytes": bitx_total,
            "ratio_pct": round(100.0 * bitx_total / target_size, 4),
        },
        "base_ggml_block_xor": {
            "patch_bytes": blk_total,
            "ratio_pct": round(100.0 * blk_total / target_size, 4),
        },
        "sec": round(time.perf_counter() - t0, 3),
    }
    if include_tensor_patch:
        tp_total = hdr_patch_bytes + framing + sum(r[4] for r in rows)
        out["base_zstd_tensor_patch"] = {
            "patch_bytes": tp_total,
            "ratio_pct": round(100.0 * tp_total / target_size, 4),
        }
    if include_shannon:
        sh_total = hdr_patch_bytes + framing + sum(r[5] for r in rows)
        out["base_ggml_block_xor_shannon_lb"] = {
            "patch_bytes": sh_total,
            "ratio_pct": round(100.0 * sh_total / target_size, 4),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", help="Path to base .gguf file")
    ap.add_argument("target", help="Path to target .gguf file")
    ap.add_argument(
        "--only",
        nargs="+",
        choices=["zstd9", "xet", "zstd_patch", "tensor_xor", "tensor_patch"],
        default=["xet", "tensor_xor"],
        help="Which baselines to run (default: xet tensor_xor)",
    )
    ap.add_argument("--zstd-level", type=int, default=3, help="Zstd level for XOR baselines (default: 3)")
    ap.add_argument(
        "--allow-alias",
        action="store_true",
        help="Allow cross-name exact byte-identical tensor copies in BitX / BlkXOR",
    )
    ap.add_argument(
        "--shannon",
        action="store_true",
        help="Also compute zero-overhead order-0 Shannon entropy floor per byte plane",
    )
    ap.add_argument("-j", "--threads", type=int, default=4, help="Worker threads for tensor baselines")
    ap.add_argument("--json", action="store_true", help="Emit JSON to stdout")
    args = ap.parse_args()

    result: Dict[str, Any] = {"base": args.base, "target": args.target}
    only = set(args.only)
    if "zstd9" in only:
        result["base_zstd9"] = eval_base_zstd(args.target, level=9)
    if "xet" in only:
        result["base_xet_cdc"] = eval_base_xet_cdc(args.base, args.target)
    if "zstd_patch" in only:
        result["base_zstd_patch"] = eval_base_zstd_patch(args.base, args.target, level=3)
    if "tensor_xor" in only or "tensor_patch" in only:
        result["tensor_baselines"] = eval_tensor_baselines(
            args.base,
            args.target,
            zstd_level=args.zstd_level,
            allow_alias=args.allow_alias,
            include_tensor_patch=("tensor_patch" in only),
            include_shannon=args.shannon,
            threads=args.threads,
        )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
