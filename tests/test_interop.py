"""Offline GDL2 v2 oracle and CLI tests; no models or network.

Set GDELTA_R2 to the unpacked Round 2 folder containing plugins/, and
optionally GDELTA_BIN to the Rust executable. Use non-optimized Python
3.11+ with NumPy, Zstandard (package or stdlib), and GCC for the C oracle.
"""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import tempfile

if not __debug__:
    raise SystemExit("Run without -O (this suite uses assertions)")
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("GDELTA_BIN", Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "release" /
           ("gguf-delta.exe" if os.name == "nt" else "gguf-delta"))).resolve()
R2 = Path(os.environ.get("GDELTA_R2", ROOT.parent / "gguf_round2")).resolve() / "plugins"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_r2():
    # Pin both files, including the C99 source compiled by the reference.
    for name, digest in (
        ("cand_r2.py", "73c1e2f1a57c2c008595c54efe6330888b145183d17f9b077e841fe0150d5d47"),
        ("_gdelta_kernel.c", "5fc22c81283260c8612024bdff2a5f269bb9f948a73d367d044fd54f90adca64"),
    ):
        src = R2 / name
        if not src.is_file() or sha(src.read_bytes()) != digest:
            raise SystemExit(f"Set GDELTA_R2 to the pristine Round 2 directory. Expected {name}: {digest}")
    spec = importlib.util.spec_from_file_location("cand_r2", R2 / "cand_r2.py")
    mod = importlib.util.module_from_spec(spec)
    # Do not write bytecode into the external reference tree.
    exec(compile((R2 / "cand_r2.py").read_bytes(), str(R2 / "cand_r2.py"), "exec"), mod.__dict__)
    return mod


c = load_r2()
# Adapted from the Round 2 offline fixture generator and wire accounting.
FLAGS = ("no_phase", "no_phase9", "no_scale_ctx", "no_hdr_pred", "no_hdr_anchor",
         "no_hdr_rans", "no_affine", "no_lowrank", "no_kv_diff", "no_alias", "no_large_stripe")
NAMES = {2:"Q4_0", 3:"Q4_1", 6:"Q5_0", 7:"Q5_1", 8:"Q8_0",
         12:"Q4_K", 13:"Q5_K", 14:"Q6_K", 0:"F32", 1:"F16", 30:"BF16"}
EDGE = [0, 0x8000, 1, 0x8001, 0x03ff, 0x0400, 0x7bff, 0x7c00,
        0xfc00, 0x7c01, 0x7e01, 0xfe33, 0x3555, 0x3c00, 0xbc00, 0x7b00]
rng = np.random.default_rng(0x67646c32)


def S(x):
    return struct.pack("<Q",len(x))+x


def gguf(tensors, token, target):
    """v3 integer, string and array KV, tensor table out of physical order,
    nonzero padding, holes and suffix, changed/reordered/moved keys."""
    entries = [S(b"general.alignment")+struct.pack("<II",4,32),
               S(b"synthetic.raw")+struct.pack("<IIQ",9,0,len(token))+token,
               S(b"synthetic.strings")+struct.pack("<IIQ",9,8,2)+S(b"first")+S(b"second"),
               S(b"synthetic.name")+struct.pack("<I",8)+S(b"target" if target else b"b")]
    if target:
        entries.reverse()
    body, idx = bytearray(), []
    for key,t,dims,raw in tensors:
        body.extend(b"\x19"*((-len(body))%32+32))
        idx.append(S(key.encode())+struct.pack("<I",len(dims))
                   +struct.pack("<"+"Q"*len(dims),*dims)+struct.pack("<IQ",t,len(body)))
        body.extend(raw)
    header = (struct.pack("<4sIQQ",b"GGUF",3,len(idx),len(entries))
              + b"".join(entries)+b"".join(reversed(idx)))
    return header + b"\x7e"*((-len(header))%32) + body + b"\x01\x02end"


def quant(t, data, step=1):
    b,z,hs,k = c._QT[t]
    n = data.size//b
    h = np.zeros((n,hs),np.uint8)
    half = np.frombuffer(struct.pack("<e",step),np.uint8)
    if t == 14:
        h[:,:16], h[:,16:] = 1, half
    else:
        h[:,:2] = half
        if t in (3,7):
            h[:,2:4] = np.frombuffer(struct.pack("<e",-step*(k//2)),np.uint8)
        if t in (12,13):
            h[:,2:4] = half
            fields = np.ones((n,16),np.uint8)
            fields[:,8:] = k//2
            h[:,4:] = c._pack6(fields)
    q = np.clip(np.rint(data.ravel()/step)+k//2, 0, k-1).astype("u1")
    return c._join(t,h,q)


def fixtures():
    a,b = [],[]
    dims = (256,8)
    def add(name,t,u,x,y,shape=dims):
        a.append((name,t,shape,x))
        b.append((name,u,shape,y))
    for t,u in ([(t,t) for t in c._QT]+[(12,14),(2,13),(14,12),(6,8),(8,6)]):
        x = rng.integers(-7,8,2048)
        y = x.copy()
        y[::9] += 1
        add(f"{t}-{u}",t,u,quant(t,x),quant(u,y))
    for t in (0,1,30):
        d = bytearray(rng.bytes((4 if t == 0 else 2)*2048))
        d[:32] = np.asarray(EDGE,"<u2").tobytes()
        x = bytes(d)
        d[111:120] = b"changed!!"
        add(NAMES[t],t,t,x,bytes(d))
    for t in (2,3,6,7,8,12,13,14):
        blk,z,hs,k = c._QT[t]
        x = rng.bytes(16*z)
        h,q = c._split(t,x)
        h, q = h.copy(), q.copy()
        words = np.asarray(EDGE,"<u2").view("u1").reshape(16,2)
        if t == 14:
            h[:,16:], h[:,0] = words, 128
        else:
            h[:,:2] = words
            if t in (3,7,12,13):
                h[:,2:4] = words[::-1]
        q[::2], q[1::2] = 0,k-1
        y = c._join(t,h,q)
        add("edge"+str(t),t,t,x,y,(blk,16))
    x = rng.integers(-28,29,(32,128))
    factors = rng.integers(-3,4,(32,1)) * rng.integers(-4,5,(1,128))
    add("rank1",8,8,quant(8,x),quant(8,x+factors),(128,32))
    gains = rng.integers(1,5,(32,1))
    add("awq",8,8,quant(8,x),quant(8,x*gains),(128,32))
    add("R_neg",8,8,quant(8,x),quant(8,rng.integers(-128,128,x.shape)),(128,32))
    fractional = rng.integers(-100,101,4096) * 0.375
    stochastic = np.floor(fractional+rng.uniform(size=4096))
    add("phase",8,8,quant(8,fractional,0.375),quant(8,stochastic),(128,32))
    add("zero",12,12,bytes(144*8),bytes(144*8))
    add("same",12,12,quant(12,x),quant(12,x),(128*2,16))
    add("unknown-i8",24,24,rng.bytes(2048),rng.bytes(2048))
    add("shape-mismatch",8,8,quant(8,x),quant(8,x),(128,32))
    b[-1] = (b[-1][0],8,(256,16),b[-1][-1])
    b.append(("new",0,(64,),rng.bytes(256)))
    tied = quant(8,rng.integers(-120,121,(32,128)))
    add("token_embd.weight",8,8,tied,tied,(128,32))
    b.append(("output.weight",8,(128,32),tied))
    # bias=0, d=20: q/20 yields 0.5,1.5,2.5 and signed fractional
    # offsets +/-{0.20,0.35,0.45} around 0 and 1, before binary64 rounding.
    q = np.resize(np.array([10,30,50,4,16,7,13,9,11,-1,100]),2048)
    hh = np.tile(np.frombuffer(struct.pack("<ee",20,0),"u1"),(64,1))
    phase = c._join(3,hh,np.maximum(np.rint(q/20),0).astype("u1"))
    add("phase-boundaries",8,3,quant(8,q),phase)
    # A true row x column gain model and a planted rank-4 residual
    # orthogonal to the base (the second half has the opposite shift).
    awq = rng.integers(-12,13,(128,256))
    row = rng.integers(1,4,(128,1))
    col = rng.integers(1,4,(1,256))
    add("awq2",8,8,quant(8,awq),quant(8,awq*row*col),(256,128))
    mat = np.tile(rng.integers(-40,41,(128,128)),(1,2))
    shift = rng.integers(-3,4,(128,4)) @ rng.integers(-3,4,(4,128))
    shifted = mat+np.concatenate((shift,-shift),axis=1)
    add("rank4",8,8,quant(8,mat),quant(8,shifted),(256,128))
    tok = rng.bytes(6144)
    return gguf(a,tok,False),gguf(list(reversed(b)),tok,True)


def frames(data):
    assert data[:6] == b"GDL2\x02\x00"
    p = c._FILE.size
    while p < len(data):
        kind,n,plen,pos,off,bn = c._FRAME.unpack_from(data,p)
        p += c._FRAME.size
        yield p,kind,n,pos,off,bn,data[p:p+plen]
        p += plen
    assert p == len(data)


def audit_wire(data,meta,flags,info):
    """Independent accounting from the final bytes, not the encoder's proposals."""
    got = dict.fromkeys(c._KEYS,0)
    got["side_info"] = c._FILE.size
    for _,kind,n,pos,off,bn,body in frames(data):
        if pos < meta:
            assert pos+n <= meta
            assert "no_kv_diff" not in flags or kind != 3
            got["metadata"] += c._FRAME.size+len(body)
            continue
        got["side_info"] += c._FRAME.size
        if kind != 5:
            got["fallback_raw" if kind in (1,2) else "residuals"] += len(body)
            continue
        bt,t,mode,hm,rm,width,ns,nh = c._Q.unpack_from(body)
        wm = mode & 127
        assert "no_affine" not in flags or wm != 2
        assert "no_lowrank" not in flags or wm != 3
        assert "no_phase" not in flags or not (rm & 1)
        assert "no_phase9" not in flags or not (rm & 4)
        assert "no_scale_ctx" not in flags or not (rm & 2)
        assert "no_hdr_pred" not in flags or not (hm & 0x73)
        assert "no_hdr_anchor" not in flags or (hm>>4)&7 < 3
        assert "no_hdr_rans" not in flags or not (hm & 0x8c)
        def overhead(stream):
            assert stream[2] == (13 if "no_large_stripe" in flags else 15)
            return int.from_bytes(stream[:2],"little")
        start = c._Q.size+ns
        head,rank = body[start:start+nh],body[start+nh:]
        hs,rs = 0,overhead(rank) if rm&8 else 0
        if t in (12,13,14):
            cut = 4+int.from_bytes(head[:4],"little")
            hs = 4 + (overhead(head[cut:]) if hm&128 else 0)
            head = head[4:cut]
        if hm&12:
            hs += overhead(head)
        got["side_info"] += start+hs+rs
        got["headers"] += nh-hs
        got["residuals"] += len(rank)-rs
    assert got == info["breakdown"],(got,info)


def reference(y):
    # Independently measure BOTH known-size standalone profiles on tiny data.
    obj = c._z.ZstdCompressor(level=9)
    if c._stdlib:
        one = c._z.compress(y,level=9)
        obj.set_pledged_input_size(len(y))
    else:
        one = obj.compress(y)
        obj = c._z.ZstdCompressor(level=9).compressobj(size=len(y))
    pledged = sum(len(obj.compress(y[i:i+(1<<20)])) for i in range(0,len(y),1<<20))
    pledged += len(obj.flush())
    return min(len(one),pledged)


def multitile():
    # One tensor *past* the physical 1 Mi-weight boundary. The second
    # tile is tiny, forcing ordered emit when it finishes before tile 1.
    x = rng.integers(-6, 7, (4112, 256))
    y = x.copy()
    y.ravel()[::17] += 1
    y[4096:] = -x[4096:]
    def build(a):
        return gguf([("two-tiles", 12, (256, 4112), quant(12, a))], b"", False)
    return build(x), build(y)



def all_pairs():
    # Changing sign while changing representation strongly favors w1,
    # even in an otherwise uncompressible tensor. Different KV bytes
    # avoid any prefix COPY; inspect must not need an external hint.
    base, target = [], []
    for bt in c._QT:
        for t in c._QT:
            key = f"pair.{bt}.{t}"
            x = rng.integers(-7, 8, 4096)
            base.append((key, bt, (256,16), quant(bt,x)))
            target.append((key, t, (256,16), quant(t,-x)))
    return gguf(base,rng.bytes(113),False), gguf(target,rng.bytes(127),True)



def nonfinite_headers():
    # Local seed keeps this independent of the mixed fixture. Small
    # ordered-key steps reward real header prediction, rather than
    # fallback byte coding of constant or random edge-case blocks.
    gen = np.random.default_rng(0x67646c32)
    base, target = [], []
    for t in c._QT:
        key = f"header.{t}"
        x = gen.integers(-7,8,32768)
        hx, qx = c._split(t,quant(t,x))
        hy, qy = c._split(t,quant(t,-x))
        hx, hy = hx.copy(), hy.copy()
        sel = slice(16,18) if t == 14 else slice(0,2)
        d = gen.integers(0x3bf8,0x3c08,len(hx),dtype="<u2")
        de = (d+gen.integers(-1,2,len(d))).astype("<u2")
        de[:4] = [0x7c00,0xfc00,0x7e01,0x8000]
        hx[:,sel] = d.view("u1").reshape(-1,2)
        hy[:,sel] = de.view("u1").reshape(-1,2)
        if t >= 12:
            sel = slice(0,16) if t == 14 else slice(4,16)
            hy[:,sel] += gen.choice([0,1],p=[.97,.03],size=hy[:,sel].shape).astype("u1")
        base.append((key,t,(256,128),c._join(t,hx,qx)))
        target.append((key,t,(256,128),c._join(t,hy,qy)))
    return gguf(base,b"a",False), gguf(target,b"b",True)


def portable_sources():
    """Supplementary source scan. Not a Rust parser or an MSVC build."""
    root = ROOT / "crates"
    files = sorted(root.rglob("*.rs"))
    assert files
    allowed_unsafe = {
        "gdelta-core/src/zstd_codec.rs", "gdelta-core/src/sha256.rs",
        "gdelta-core/src/io.rs", "gdelta-core/src/strict_x86.rs",
    }
    touched = set()
    for path in files:
        rel = path.relative_to(root).as_posix()
        src = path.read_text(encoding="utf-8")
        src = re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.S)
        assert not re.search(r"\bmul_add\s*\(", src), rel
        if re.search(r"\bunsafe\b", src):
            assert rel in allowed_unsafe, rel
            touched.add(rel)
    print("Rust source checks:", len(files), "files; no explicit FMA; unsafe locations:",
          ", ".join(sorted(touched)), "(not an MSVC build)")


def cli(*args, status=0):
    p = subprocess.run([BIN, *map(str, args), "--json"], capture_output=True,
                       text=True, encoding="utf-8", timeout=120)
    assert p.returncode == status, (args, p.returncode, p.stdout, p.stderr)
    result = json.loads(p.stdout)
    assert result["ok"] is (status == 0), result
    if not status:
        assert result["command"] == args[0], result
        assert set(result["ledger"]) == set(c._KEYS)
        assert all(type(v) is int and v >= 0 for v in result["ledger"].values())
        assert sum(result["ledger"].values()) == result["patch_bytes"], result
    return result


def counts(data):
    hist = {name:[0]*n for name, n in (("records", 6), ("wm", 4), ("hm", 256), ("rm", 16))}
    if data.startswith(b"GDL2\x02\x00"):
        for _, kind, _, _, _, _, payload in frames(data):
            hist["records"][kind] += 1
            if kind == 5:
                hist["wm"][payload[2] & 127] += 1
                hist["hm"][payload[3]] += 1
                hist["rm"][payload[4]] += 1
    return hist


def by_tensor(data, idx, flags):
    table = {pos:(kind, body) for _,kind,_,pos,_,_,body in frames(data)}
    def record(name):
        return table[idx[name][0]]
    if b"output.weight" in idx:
        assert (record(b"output.weight")[0] == 3) == ("no_alias" not in flags)
        for key, mode, disable in ((b"awq2",2,"no_affine"), (b"rank4",3,"no_lowrank")):
            if disable not in flags:
                kind, body = record(key)
                assert kind == 5 and body[2] & 127 == mode, (key, kind, body[:5])
    if b"header.2" in idx:
        modes = []
        for t in c._QT:
            kind, body = record(f"header.{t}".encode())
            assert kind == 5 and body[:2] == bytes([t, t]), (t, kind)
            modes.append(body[3])
        assert any(hm & 12 for hm in modes) and any(hm & 128 for hm in modes)
    if b"pair.2.2" in idx:
        for bt in c._QT:
            for t in c._QT:
                kind, body = record(f"pair.{bt}.{t}".encode())
                assert kind == 5 and body[:2] == bytes([bt, t]), (bt, t, kind)
    if b"two-tiles" in idx:
        assert sum(kind == 5 for _, kind, *_ in frames(data)) == 2


def interop(folder, name, x, y, kind):
    a,t,p,o = [folder / n for n in ("base.gguf","target.gguf","delta.gdelta","restored.gguf")]
    a.write_bytes(x)
    t.write_bytes(y)
    bh, th = sha(x), sha(y)
    ref = reference(y)
    meta, _, idx = c._try_index(io.BytesIO(y), len(y))
    if not kind:
        assert meta and idx
    os.environ.update(GDL2_THREADS="1", GDL2_DISABLE_NATIVE="0")
    oracle = c.encode(str(a), str(t), str(p), {})
    pydata = p.read_bytes()
    assert oracle["mode"] == ("framed","wrapped-zstd","bare-zstd")[kind], (name, oracle)
    assert oracle["base_sha256"] == bh and oracle["target_sha256"] == th
    assert oracle["reference_bytes"] == ref and 200*len(pydata) <= 201*ref
    if kind == 0:
        audit_wire(pydata, meta, (), oracle)
        by_tensor(pydata, idx, ())

    def inspect(data, ledger):
        hist = counts(data)
        inp = cli("inspect", p)
        assert inp["kind"] == kind and inp["patch_bytes"] == len(data)
        assert inp["target_bytes"] == len(y) and not inp["target_verified"]
        assert inp["target_sha256"] == (None if kind == 2 else th)
        assert all(inp[k] == v for k, v in hist.items())
        # A COPY/XOR+Z may conceal part of the GGUF directory. The v2
        # wire has no metadata marker; supply its size only in this case.
        opaque = not inp["metadata_known"] and kind == 0
        if name == "64-quant-pairs":
            assert not opaque, name
        if opaque:
            inp = cli("inspect", p, "--metadata-bytes", meta)
            assert inp["metadata_known"]
        assert inp["ledger"] == ledger, (name, inp["ledger"], ledger)
        return opaque

    def decode(ledger, jobs, verify=True):
        for job in jobs:
            for cmd in (("apply", "verify") if verify else ("apply",)):
                out = ["-o",o] if cmd == "apply" else []
                if out:
                    o.write_bytes(b"replace this file")
                inf = cli(cmd, a, p, *out, "-j", job, "--expected-target-sha256", th)
                assert inf["target_sha256"] == th and inf["target_verified"]
                assert inf["target_bytes"] == len(y)
                assert inf["base_verified"] is (kind != 2)
                assert inf["ledger"] == ledger, (name, inf["ledger"], ledger)
                if out:
                    assert o.read_bytes() == y

    py_opaque = inspect(pydata, oracle["breakdown"])
    decode(oracle["breakdown"], (1,4))

    def native(j, flags=(), guard="strict"):
        args = ["--"+flag.replace("_","-") for flag in flags]
        res = cli("diff",a,t,"-o",p,"--guard",guard,"-j",j,*args)
        data = p.read_bytes()
        assert res["base_sha256"] == bh and res["target_sha256"] == th
        assert res["patch_bytes"] == len(data) and res["target_bytes"] == len(y)
        assert res["kind"] == kind
        assert res["reference_bytes"] == (0 if guard == "off" else ref)
        if guard != "off":
            assert 200*len(data) <= 201*ref, (len(data), ref)
        assert all(res[k] == v for k,v in counts(data).items())
        if not kind:
            audit_wire(data, meta, flags, {"breakdown":res["ledger"]})
            by_tensor(data, idx, flags)
        return data, res

    data, res = native(1)
    if not kind:
        # Enforce both no-regression gates vs. the frozen Round 2 oracle.
        # v0.3.1 may beat the oracle via cross-name aliasing on mismatched-type
        # or mismatched-dimension tensors (e.g. `shape-mismatch` in `mixed`),
        # so cap positive growth rather than penalizing improvements.
        assert 500 * (len(data) - len(pydata)) <= len(y), (name, len(data), len(pydata), len(y))
        assert 100 * len(data) <= 102 * len(pydata), (name, len(data), len(pydata))
    for j in (4,8):
        par, _ = native(j,guard="auto")
        assert par == data, (name, j)
    nt_opaque = inspect(data,res["ledger"])
    decode(res["ledger"], (1,4))
    for fallback in ("0","1"):
        os.environ.update(GDL2_DISABLE_NATIVE=fallback,GDL2_THREADS="4")
        assert (c._ans_lib() is None) == (fallback == "1")
        o.write_bytes(b"replace this file")
        c.decode(str(a), str(p), str(o))
        assert o.read_bytes() == y
    os.environ["GDL2_DISABLE_NATIVE"] = "0"
    gap = f"{100 * (len(data)-len(pydata))/len(y):+.5f} pp" if y else "n/a"
    print(f"PASS {name}: py={len(pydata)}, rust={len(data)}, ref={ref}, mode={oracle['mode']}, "
          f"patch vs oracle={(len(data)/len(pydata)-1)*100:+.3f}%, ratio gap={gap}, "
          f"metadata hint py/rust={int(py_opaque)}/{int(nt_opaque)}, SHA-256={th}")
    if name == "mixed":
        assert all(res["wm"]), res["wm"]
        print("  Rust w0/1/2/3:",res["wm"],"ledger:",res["ledger"])
        for flags in [(flag,) for flag in FLAGS] + [FLAGS]:
            d,r = native(4,flags)
            decode(r["ledger"],(4,),verify=False)
            print("  PASS","+".join(flags),len(d))
        assert native(4,guard="off")[0] == data
        # CLI transactions: digest mismatch, quota, and a usage error.
        for code, args in ((3, ("--expected-target-sha256","00"*32)),
                           (1, ("--max-output-bytes",len(y)-1)), (2, ("-j","0"))):
            o.write_bytes(b"keep")
            before = set(folder.iterdir())
            cli("apply",a,p,"-o",o,*args,status=code)
            assert o.read_bytes() == b"keep" and set(folder.iterdir()) == before
        print("  PASS guard off, error exit codes, preserved destination and no staging files")


def main():
    print("Oracle:", c.PLUGIN_NAME, c.PLUGIN_VERSION, "Python", platform.python_version(),
          "NumPy", np.__version__, "Zstd", getattr(c._z, "ZSTD_VERSION", "stdlib"))
    portable_sources()
    os.environ["GDL2_DISABLE_NATIVE"] = "0"
    assert c._ans_lib() is not None, "Could not load the Round 2 C99 oracle"
    cases = [("mixed", *fixtures(), 0), ("multitile", *multitile(), 0),
             ("64-quant-pairs", *all_pairs(), 0),
             ("nonfinite-QUANT-both-header-rANS", *nonfinite_headers(), 0),
             ("uncorrelated", rng.bytes(30000), rng.bytes(30000), 1),
             ("multi-feed", b"", (rng.bytes(20000) * 53)[:(1<<20)+79], 1),
             ("tiny", b"abc", rng.bytes(31), 2), ("empty", b"", b"", 2)]
    total = sum(len(a)+len(t) for _,a,t,_ in cases)
    assert total < 4_000_000
    print("Generated synthetic input bytes total:",total)
    print("R2 -> Rust inspect/apply/verify j1+4; Rust j1=4=8 -> R2 C99 + NumPy, Rust apply/verify")
    print("Mixed GGUF v3:", ", ".join(NAMES.values()), "Q4_K -> Q6_K, Q4_0 -> Q5_K, KV, alias, nonfinite, AWQ, rank-4")
    with tempfile.TemporaryDirectory() as td:
        for case in cases:
            interop(Path(td), *case)
    print("PASS bidirectional interoperability, determinism, byte ledgers, size controls and all 11 ablations")


if __name__ == "__main__":
    main()
