"""Acquisition benchmark for the frozen v0.3.1 binary; never writes to the Hub.

Run from the release-copy root. Public controls use isolated cold HF/Xet
caches. Loopback rows use the same acquisition wrapper as live sidecars.
--mode smoke needs no network or model. See docs/PILOT_REPORT.md.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
BIN = ROOT / "bin" / "gguf-delta.exe" if os.name == "nt" else ROOT / "target" / "release" / "gguf-delta"
BUNDLE = ROOT / "pilot_upload_bundle"
WORK = ROOT / ".work"
CACHE = WORK / "hf_cache"
STAGE = WORK / "staging"
MIB = 1024 * 1024
RATES = (1000, 300, 100, 50)
CASES = ("A", "B-cold", "B-warm", "C-missing", "C-wrong", "D", "E-corrupt", "E-truncate")
# Public HfApi.model_info(..., files_metadata=True) Git-LFS OIDs. Xet hashes
# are *not* SHA-256 identities. Recheck every returned artifact independently.
PINS = {
    "llama": {
        "target": {
            "repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            "revision": "bf5b95e96dac0462e2a09145ec66cae9a3f12067",
            "filename": "Meta-Llama-3.1-8B-Instruct-Q6_K.gguf",
            "size": 6596011424,
            "sha256": "33981adf6bae52c503fb5c24f72539010632f7ed290a56c1315a8cd50adca587"
        },
        "base": {
            "repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            "revision": "bf5b95e96dac0462e2a09145ec66cae9a3f12067",
            "filename": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            "size": 4920739232,
            "sha256": "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c"
        }
    },
    "qwen": {
        "target": {
            "repo": "mradermacher/Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1-GGUF",
            "revision": "3e1a68d4d473e90dc1aacdea8ae8920a24fa96cb",
            "filename": "Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1.Q4_K_M.gguf",
            "size": 491402624,
            "sha256": "fe5f53c305323a2e68ad7a2e1f5e593e5ddae3d2d569a0f94662d48e59442dcf"
        },
        "base": {
            "repo": "bartowski/Qwen2.5-0.5B-Instruct-GGUF",
            "revision": "41ba88dbac95fed2528c92514c131d73eb5a174b",
            "filename": "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            "size": 397808192,
            "sha256": "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653"
        }
    }
}


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def same(path, info):
    return (path.stat().st_size == info.get("size", info.get("size_bytes"))
            and sha(path) == info["sha256"])


def read(path):
    return path.read_text(encoding="utf-8")


def write(path, data):
    """Atomic JSON checkpoint, including failures. Non-shareable caches stay private."""
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with tmp:
            json.dump(data, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def local_path(path):
    p = Path(path).resolve()
    ensure(p.is_relative_to(ROOT), "Outside the release copy")
    return p



def scratch_path(path):
    p = local_path(path)
    ensure(p.is_relative_to(WORK) and p != WORK, "Use a directory under the copy's .work")
    return p


def disk_bytes(root):
    """Logical occupancy, counting a hardlinked file once and ignoring symlinks."""
    seen = set()
    n = 0
    for path in root.rglob("*"):
        try:
            st = path.lstat()
        except FileNotFoundError:
            continue
        key = (st.st_dev, st.st_ino) if st.st_ino else str(path)
        if stat.S_ISREG(st.st_mode) and key not in seen:
            seen.add(key)
            n += st.st_size
    return n


def configure(a):
    global BIN, CACHE, STAGE
    if os.name == "nt":
        ensure(ROOT.drive.upper() == "E:", "Run this Windows pilot from the E: release copy")
    ensure(local_path(WORK) == WORK, "Refusing a redirected .work")
    ensure(local_path(BUNDLE) == BUNDLE, "Refusing a redirected bundle")
    CACHE, STAGE = scratch_path(a.cache_dir), scratch_path(a.staging_dir)
    BIN = Path(a.gguf_delta_bin).expanduser().resolve(strict=True)
    ensure(BIN.is_file(), "Supply the frozen binary via --gguf-delta-bin")
    ensure(not CACHE.is_relative_to(STAGE) and not STAGE.is_relative_to(CACHE),
           "Use separate cache and staging roots")
    temp = scratch_path(WORK / "tmp")
    home = scratch_path(WORK / "hf_home")
    for p in (CACHE, STAGE, temp, home):
        p.mkdir(parents=True, exist_ok=True)
        ensure(p.stat().st_dev == ROOT.stat().st_dev, "Cache/stage must be on the release-copy volume")
    os.environ.update(TMPDIR=str(temp), TMP=str(temp), TEMP=str(temp),
                      HF_HOME=str(home), HF_HUB_CACHE=str(home / "hub"),
                      HUGGINGFACE_HUB_CACHE=str(home / "hub"),
                      HF_ASSETS_CACHE=str(home / "assets"), HF_XET_CACHE=str(home / "xet"),
                      HF_XET_LOG_DEST=str(home / "xet.log"), XDG_CACHE_HOME=str(home / "xdg"),
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      PYTHONDONTWRITEBYTECODE="1")
    tempfile.tempdir = str(temp)


def cold_worker(pair, role, top):
    """One file per process; no inherited user cache and no auth on public models."""
    import psutil
    top = scratch_path(top)
    top.mkdir(parents=True, exist_ok=False)
    proc = psutil.Process()
    if os.name != "nt":
        import resource
    os.environ.update(HF_HOME=str(top), HF_HUB_CACHE=str(top / "hub"),
                      HF_XET_CACHE=str(top / "xet"), HF_XET_LOG_DEST=str(top / "xet.log"),
                      XDG_CACHE_HOME=str(top / "cache"), HF_HUB_DOWNLOAD_TIMEOUT="60",
                      HF_HUB_ETAG_TIMEOUT="30", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DISABLE_TELEMETRY="1")
    from huggingface_hub import hf_hub_download, file_download as fd
    from huggingface_hub.utils._xet_progress_reporting import XetDownloadProgressReporter as Reporter
    row = dict(PINS[pair][role], cold=True, xet_bytes=None, wire_bytes=None,
               client=md.version("huggingface_hub"), hf_xet=md.version("hf_xet"),
               started_at=time.time(), success=False,
               wire_basis="Not packet-captured. xet_bytes = vendor total_transfer_bytes_completed.",
               transport="cold Hub; token=False; isolated HF_HOME, HF_HUB_CACHE, HF_XET_CACHE",
               peak_temp_disk_bytes=0, peak_commit_mib=None)
    start, cpu, last = time.monotonic(), time.process_time(), 0.

    def save():
        row.update(elapsed=time.monotonic() - start, cpu=time.process_time() - cpu)
        if os.name == "nt":
            mem = proc.memory_info()
            row["peak_rss"] = mem.peak_wset
            row["peak_commit_mib"] = mem.peak_pagefile / MIB
        else:
            row["peak_rss"] = resource.getrusage(0).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        row["peak_rss_mib"] = row["peak_rss"] / MIB
        row["peak_temp_disk_bytes"] = max(row["peak_temp_disk_bytes"], disk_bytes(top))
        write(top / "row.json", row)

    original = Reporter.update_progress

    def progress(self, group_report, *a, **kw):
        nonlocal last
        row["xet_bytes"] = int(group_report.total_transfer_bytes_completed)
        if time.monotonic() - last > 1:
            last = time.monotonic()
            save()
        return original(self, group_report, *a, **kw)

    def tracked(fn):
        def call(*a, **kw):
            row["backend"] = fn.__name__
            save()
            return fn(*a, **kw)
        return call

    save()
    before = psutil.net_io_counters(pernic=True)
    io_before = proc.io_counters()
    try:
        with patch.object(Reporter, "update_progress", progress), \
                patch.object(fd, "xet_get", tracked(fd.xet_get)), \
                patch.object(fd, "http_get", tracked(fd.http_get)):
            path = Path(hf_hub_download(repo_id=row["repo"], revision=row["revision"],
                                        filename=row["filename"], token=False, cache_dir=top / "hub",
                                        local_dir=top / "files"))
        row.update(download_s=time.monotonic() - start, file=str(path.relative_to(ROOT)))
        after = psutil.net_io_counters(pernic=True)
        io_after = proc.io_counters()
        row["interfaces"] = [dict(rx_bytes=after[k].bytes_recv - before[k].bytes_recv,
                                  tx_bytes=after[k].bytes_sent - before[k].bytes_sent)
                             for k in sorted(before.keys() & after.keys())]
        row["os_measurement"] = "psutil.net_io_counters(pernic=True) deltas over download only, all host traffic; not process-attributed or aggregated across adapters"
        row["process_io_bytes"] = dict(read=io_after.read_bytes - io_before.read_bytes,
                                       write=io_after.write_bytes - io_before.write_bytes,
                                       scope="Mixed OS process I/O, not network bytes")
        row.update(actual_sha256=sha(path), actual_size=path.stat().st_size)
        row["success"] = row["actual_sha256"] == row["sha256"] and row["actual_size"] == row["size"]
    except Exception as e:
        row["error"] = type(e).__name__
    finally:
        save()
    return 0 if row["success"] else 1


def verify_pins(man, pair):
    """Never use a path or digest supplied only by a remote sidecar."""
    ensure(len(man["patches"]) == 1, "Expected one patch")
    for role, item in [("target", man["target"]), ("base", man["patches"][0]["base"])]:
        expected = PINS[pair][role]
        ensure(item == dict(repo=expected["repo"], commit=expected["revision"],
                            path=expected["filename"], size_bytes=expected["size"],
                            sha256=expected["sha256"]), f"{pair}: {role} identity changed")
    p = man["patches"][0]["patch"]
    ensure(p["path"] == pair + ".gdelta" and not p.get("url"), "Unexpected patch URL/path")


def native(action, *args, timeout):
    command = [str(BIN), action, *map(str, args), "--json"]
    start = time.monotonic()
    p = subprocess.run(command, timeout=timeout, capture_output=True, check=True, text=True)
    return dict(elapsed_s=time.monotonic() - start, result=json.loads(p.stdout))


def generate(pair, base, target, bundle, threads, timeout):
    """Only publish a patch which reconstructed the pinned target exactly."""
    from pilot.manifest import create_manifest
    bundle.mkdir(exist_ok=True, parents=True)
    ident = PINS.get(pair)
    if ident:
        ensure(same(base, ident["base"]) and same(target, ident["target"]), "Input identity mismatch")
    else:
        ensure(pair == "synthetic" and bundle != BUNDLE, "Synthetic fixtures belong in scratch space")
        ident = {role: dict(repo="fixture/" + role, revision=digit * 40, filename=p.name,
                           size=p.stat().st_size, sha256=sha(p))
                 for role, digit, p in [("target", "1", target), ("base", "2", base)]}
    b, t = ident["base"], ident["target"]
    with tempfile.TemporaryDirectory(dir=STAGE) as tmp:
        reconstructed = Path(tmp) / "roundtrip.gguf"
        delta = Path(tmp) / (pair + ".gdelta")
        diff = native("diff", base, target, "-o", delta, "-j", threads, timeout=timeout)
        verify = native("verify", base, delta, "-j", threads, "--max-output-bytes", t["size"],
                        "--expected-target-sha256", t["sha256"], timeout=timeout)
        ensure(verify["result"]["ok"] and verify["result"]["target_verified"]
               and verify["result"]["target_sha256"] == t["sha256"], "gguf-delta verify failed")
        apply = native("apply", base, delta, "-o", reconstructed, "-j", threads,
                       "--max-output-bytes", t["size"], "--expected-target-sha256", t["sha256"],
                       timeout=timeout)
        ensure(same(reconstructed, t), "Independent reconstruction check failed")
        man = create_manifest(target_file=target, base_file=base, patch_file=delta,
                              base_repo=b["repo"], base_commit=b["revision"], base_path=b["filename"],
                              target_repo=t["repo"], target_commit=t["revision"], target_path=t["filename"],
                              gguf_delta_bin=BIN, timeout=timeout, verify_payload=False)
        if pair != "synthetic":
            verify_pins(man, pair)
        dst = bundle / delta.name
        if dst.exists():
            ensure(same(dst, man["patches"][0]["patch"]), "Refusing to replace a different bundle")
        else:
            delta.replace(dst)
        mpath = bundle / (pair + ".manifest.json")
        if mpath.exists():
            ensure(json.loads(read(mpath)) == man, "Different existing manifest")
        else:
            write(mpath, man)
        return dict(pair=pair, threads=threads, diff=diff, verify=verify, apply=apply,
                    roundtrip_sha256=t["sha256"], manifest=man)


def flip(path):
    with path.open("r+b") as fp:
        offset = path.stat().st_size // 2
        fp.seek(offset)
        byte = fp.read(1)[0]
        fp.seek(offset)
        fp.write(bytes([byte ^ 1]))


@contextlib.contextmanager
def bad_live_patch(module):
    """Inject one bad bit in a *new private copy* before wrapper verification.

    A real Hub download followed by a local fault, not an observed HF fault.
    Never mutate an HF cache inode, symlink or the staged upload artifact.
    """
    real = module._download
    injections = []

    def fault(item, destination, kind, *args, **kwargs):
        result = real(item, destination, kind, *args, **kwargs)
        if kind == "patch":
            dest = Path(destination)
            ensure(not dest.is_symlink(), "Fault injection would affect a symlink")
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                copy_path = Path(tmp) / "mutated.gdelta"
                shutil.copyfile(dest, copy_path)
                flip(copy_path)
                copy_path.replace(dest)
                injections.append(True)
        return result

    with patch.object(module, "_download", fault):
        yield
    ensure(injections == [True], "The live E fault was not injected exactly once")


def check_result(out, row, m, observed):
    case, result = row["case"], row["result"]
    first = case[0]
    target = m["target"]
    expected = {"B": "patch", "D": "cached"}.get(first, "full")
    ensure(result["selected_path"] == expected, f"{case}: unexpected path: {result['selected_path']}")
    ensure(result["verified"] and result["target_sha256"] == target["sha256"], "Verification failed")
    ensure(result["apply_calls"] == int(first == "B"), "Unexpected apply count")
    if first == "B":
        ensure(result["base_digest_reused"] == (case == "B-warm"), "Digest reuse mismatch")
    ensure(same(out, target), "Independent final-output verification failed")
    row["independent_sha256"] = target["sha256"]
    if first == "D":
        ensure(not result["transfers"] and result["wire_bytes"] == 0, "Unexpected D network traffic")
    if first == "E":
        ensure(result["wasted_time_s"] > 0 and result["fallback_reason"], "Fault unreported")
    if observed is not None:
        F = target["size_bytes"]
        D = m["patches"][0]["patch"]["size_bytes"]
        full = F if first in "ACE" else 0
        delta = D if first in "BE" else 0
        if case == "E-truncate":
            delta //= 2
        ensure(observed["requests"] == int(full > 0) + int(delta > 0), "Unexpected request count")
        ensure(observed["target_bytes"] == full and observed["patch_bytes"] == delta,
               "Unexpected loopback body length")
        ensure(observed["body_bytes"] == result["wire_bytes"] == full + delta,
               "Server and client body byte counts differ")
        if first == "E":
            ensure(result["wasted_bytes"] == delta, "Incorrect discarded payload")
    row["verified"] = True


def exercise(row, man, base, threads, timeout, *, target=None, delta=None, remote=None):
    from pilot import gguf_delta_fetch as module
    from pilot.hf_cache_probe import DigestCache
    from pilot.manifest import validate_manifest
    from tests.local_http_fixture import LocalHTTPFixture

    case, rate = row["case"], row["mbps"]
    m = copy.deepcopy(man)
    patch_spec = m["patches"][0]["patch"]
    observed = None
    with contextlib.ExitStack() as outer, contextlib.ExitStack() as stack:
        run = Path(outer.enter_context(tempfile.TemporaryDirectory(dir=STAGE)))
        transfer = Path(outer.enter_context(tempfile.TemporaryDirectory(dir=CACHE)))
        dest = run / "output"
        dest.mkdir()
        out = dest / "target.gguf"
        if remote:
            ensure(case in ("B-cold", "E-corrupt"), "Unsupported live case")
            patch_spec.update(repo=remote[0], commit=remote[1])
            if case == "E-corrupt":
                stack.enter_context(bad_live_patch(module))
                row["injection"] = "local bit flip after real transfer; extra private copy included"
        else:
            fault = {"/p.gdelta": case.split("-")[1]} if case.startswith("E-") else {}
            srv = stack.enter_context(LocalHTTPFixture({"/t.gguf": target, "/p.gdelta": delta},
                                                        faults=fault, mbps=rate, timeout_s=timeout))
            m["target"]["fallback_url"] = srv.url("/t.gguf")
            patch_spec["url"] = srv.url("/p.gdelta")
        m = validate_manifest(m)
        roots = (base,)
        cache = DigestCache()
        if case == "C-missing":
            roots = ()
        elif case == "C-wrong":
            bad = run / "wrong.gguf"
            shutil.copyfile(base, bad)
            flip(bad)
            roots = (bad,)
        elif case == "D":
            shutil.copyfile(target, out)
        elif case == "B-warm":
            start = time.monotonic()
            ensure(cache.digest(base) == m["patches"][0]["base"]["sha256"], "Prehash failed")
            row["prehash_outside_timing_s"] = time.monotonic() - start

        config = module.FetchConfig(base_dirs=roots, hf_cache_dirs=(), gguf_delta_bin=BIN,
                                    timeout_s=timeout, threads=threads, base_digest_cache=cache,
                                    force_full=case == "A", hf_download_cache_dir=transfer,
                                    staging_dir=run / "staged")
        row.update(threads=threads, started_at=time.time(), isolated_transfer_cache=True)
        try:
            result = module.fetch_gguf(m, out, config)
        except module.FetchError as exc:
            row["result"] = dataclasses.asdict(exc.result)
            raise
        row["result"] = dataclasses.asdict(result)
        if not remote:
            stack.close()  # join handler before reading server counters
            observed = dict(requests=srv.requests, body_bytes=srv.wire_bytes,
                            target_bytes=srv.bytes_for("/t.gguf"), patch_bytes=srv.bytes_for("/p.gdelta"))
            row["server"] = observed
        else:
            stack.close()  # validate fault injection count
        row["stage_leftovers"] = [p.name for p in dest.iterdir()
                                  if p != out and not p.name.endswith(".lock")]
        for root in (transfer, run / "staged"):
            if root.exists():
                row["stage_leftovers"].extend(p.name for p in root.iterdir())
        ensure(not row["stage_leftovers"], "Unexpected staging remnants")
        check_result(out, row, m, observed)


def economics(rows):
    """Equivalent full-body HTTP scenario only. Never estimate Xet traffic."""
    result = []
    for row in rows:
        if not (row.get("verified") and row["transport"] == "loopback-http"
                and row["mbps"] is None and row["case"] in ("B-cold", "B-warm")):
            continue
        r = row["result"]
        # Subtract only socket-body read calls, keeping measured staging writes,
        # worker launch/teardown, discovery, hash/apply and publication.
        overhead = r["timings_s"]["total"] - r["transfers"][0]["body_read_s"]
        f, d = r["target_bytes"], row["server"]["patch_bytes"]
        ensure(overhead > 0 and f > 0 and d > 0, "Invalid overhead input")
        mbits = (f - d) * 8 / 1e6
        result.append(dict(pair=row["pair"], case=row["case"], F=f, D=d, A_s=overhead,
                           crossover_mbps=mbits / overhead if mbits > 0 else None,
                           modeled_s_saved={str(rate): mbits / rate - overhead for rate in RATES}))
    return result



def get_public(pair, role, run, timeout, ledger, checkpoint, local=None):
    """Fresh isolated control. A supplied target is never a substitute for A."""
    key = pair + ("-A" if role == "target" else "-base")
    pins = PINS[pair][role]
    if key in ledger["hub"]:
        row = ledger["hub"][key]
        ensure(row["success"] and all(row[k] == v for k, v in pins.items()), "Wrong checkpoint")
        ensure(row["actual_sha256"] == pins["sha256"] and row["actual_size"] == pins["size"],
               "Wrong receipt")
        if local is not None:
            return local  # already checked; reuse only on deliberate --resume
        path = scratch_path(row["file"])
        ensure(same(path, pins), "Input changed since checkpoint")
        return path

    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        candidate = Path(tmp) / "c"
        try:
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "_cold",
                            pair, role, str(candidate)], check=True, timeout=timeout, cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            raw = candidate / "row.json"
            ledger["failures"].append(dict(case=key, error=type(exc).__name__,
                                           last_sample=json.loads(read(raw)) if raw.exists() else None))
            checkpoint()
            raise
        row = json.loads(read(candidate / "row.json"))
        downloaded = scratch_path(ROOT / row.pop("file"))
        ensure(downloaded.is_relative_to(candidate) and row["success"] and
               all(row[k] == v for k, v in pins.items()), "Download escaped its cache or failed verification")
        if local is None:
            local = run / (key + ".gguf")
            ensure(not local.exists(), "Unexpected previous input")
            downloaded.replace(local)
            row["file"] = str(local.relative_to(ROOT))
        row["source"] = "hub-cold"
        ledger["hub"][key] = row
        checkpoint()
    return local


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", choices=("llama", "qwen", "all"), default="llama")
    p.add_argument("--mode", choices=("all", "control", "prepare", "local", "smoke", "sidecar"),
                   help="all: cold A + prepare + B-E. control: only cold A. prepare: A + patch. "
                        "local: offline B-E. smoke: synthetic. --patch-repo selects live sidecar.")
    p.add_argument("--data-dir", type=Path, help="Read-only data root (dev_0.5b and scale_8b); use with --pair all")
    p.add_argument("--base-file", type=Path, help="Read-only exact base GGUF (outside the copy is OK)")
    p.add_argument("--target-file", type=Path, help="Read-only exact target, never used as a cold-control shortcut")
    p.add_argument("--fetch-inputs", action="store_true",
                   help="Allow download of missing public inputs instead of pre-existing files")
    p.add_argument("--cache-dir", default=CACHE, type=Path, help="Disposable transfers under .work")
    p.add_argument("--staging-dir", default=STAGE, type=Path, help="Temporary outputs under .work")
    p.add_argument("--gguf-delta-bin", default=BIN, type=Path)
    p.add_argument("--patch-repo", default=os.environ.get("HF_PILOT_PATCH_REPO"))
    p.add_argument("--patch-rev", default=os.environ.get("HF_PILOT_PATCH_REV"))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--timeout-s", type=int, default=3600, help="Deadline per acquisition phase/native call")
    p.add_argument("--run-id", help="Report suffix; new runs never overwrite prior ledgers")
    p.add_argument("--resume", action="store_true", help="Reuse verified inputs and skip finished rows for --run-id")
    p.add_argument("--rates", default="off", help="Loopback: off by default, optionally 100 for a short Qwen sanity run")
    p.add_argument("--cases", default=",".join(CASES[1:]), help="Loopback rows: " + ",".join(CASES))
    a = p.parse_args(argv)
    a.mode = a.mode or ("sidecar" if a.patch_repo or a.patch_rev else "all")
    if a.resume and not a.run_id:
        p.error("--resume requires --run-id")
    a.run_id = a.run_id or uuid.uuid4().hex[:12]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", a.run_id):
        p.error("Invalid run id")
    if not (1 <= a.threads <= 128 and 1 <= a.timeout_s <= 86400):
        p.error("threads must be 1..128 and timeout-s 1..86400")
    if a.mode == "sidecar":
        if not (re.fullmatch(r"[\w.-]+/[\w.-]+", a.patch_repo or "") and
                re.fullmatch(r"[a-f0-9]{40}", a.patch_rev or "")):
            p.error("Pass both --patch-repo OWNER/REPO and --patch-rev <40 lowercase hex commit>")
    elif any(x.startswith(("--patch-repo", "--patch-rev")) for x in argv):
        p.error("Use --mode sidecar (or omit --mode) with --patch-repo and --patch-rev")
    if a.data_dir and (a.base_file or a.target_file):
        p.error("Do not combine --data-dir with --base-file or --target-file")
    if a.pair == "all" and not a.data_dir:
        p.error("--pair all requires --data-dir")
    if a.mode not in ("smoke", "control") and not a.data_dir:
        if not a.base_file and (not a.fetch_inputs or a.mode == "local"):
            p.error("Provide --base-file (or --fetch-inputs for a network run)")
        if a.mode != "sidecar" and not a.target_file and (not a.fetch_inputs or a.mode == "local"):
            p.error("Provide --target-file (or --fetch-inputs for a network run)")
    a.cases = tuple(dict.fromkeys(a.cases.split(",")))
    tokens = tuple(dict.fromkeys(a.rates.split(",")))
    if any(c not in CASES for c in a.cases) or any(t not in ("off", "100") for t in tokens):
        p.error("Unknown case or rate")
    if "100" in tokens and a.cases != ("B-cold",):
        p.error("Only a single short check is supported: --rates 100 --cases B-cold")
    if "100" in tokens and ((a.pair != "qwen" and a.mode != "smoke") or a.mode == "sidecar"):
        p.error("Rate-limited sanity runs are local small-pair only")
    a.rates = tuple(None if t == "off" else int(t) for t in tokens)
    return a


def existing(path, pin):
    if path is None:
        return None
    path = path.resolve(strict=True)
    ensure(path.is_file() and same(path, pin), f"Input size or SHA-256 differs: {path.name}")
    return path


def run_pilot(a):
    configure(a)
    from pilot.manifest import load_manifest, validate_manifest
    from tests.local_http_fixture import make_gguf_pair

    run = scratch_path(CACHE / ("run-" + a.run_id))
    out = local_path(ROOT / "benchmarks" / ("pilot_hf_xet_" + a.run_id + ".json"))
    remote = (a.patch_repo, a.patch_rev) if a.mode == "sidecar" else None
    pair = "synthetic" if a.mode == "smoke" else a.pair
    meta = dict(run_id=a.run_id, threads=a.threads, binary_sha256=sha(BIN),
                remote=list(remote) if remote else None, pair=pair,
                python=platform.python_version(), system=platform.system(), machine=platform.machine(),
                cpu_count=os.cpu_count())
    if a.resume:
        ledger = json.loads(read(out))
        ensure(meta == ledger["environment"], "Resume only with the original binary, environment and parameters")
    else:
        ensure(not out.exists(), "Use --resume or choose another --run-id")
        ensure(not run.exists(), "Run folder already exists")
        ledger = dict(environment=meta, started_at=time.time(),
                      pins={} if pair == "synthetic" else {pair: PINS[pair]}, hub={},
                      artifacts={}, measurements=[], failures=[], economic_model=[])
    run.mkdir(parents=True, exist_ok=True)

    def checkpoint():
        ledger["economic_model"] = economics(ledger["measurements"])
        ledger["updated_at"] = time.time()
        write(out, ledger)

    print("Ledger:", out.relative_to(ROOT), flush=True)
    checkpoint()
    if a.mode == "smoke":
        bundle = run / "mock-bundle"
        source = run / "sources"
        if source.exists():
            base, target = source / "base.gguf", source / "target.gguf"
        else:
            base, target = make_gguf_pair(source, rows=1024)
    else:
        bundle = BUNDLE
        if remote:
            m = load_manifest(bundle / (pair + ".manifest.json"))
            verify_pins(m, pair)
            m["patches"][0]["patch"].update(repo=remote[0], commit=remote[1])
            validate_manifest(m)
        # Validate both existing files independently BEFORE any transfer.
        base = existing(a.base_file, PINS[pair]["base"])
        target = existing(a.target_file, PINS[pair]["target"])
        ledger["local_inputs_verified"] = dict(base=base is not None, target=target is not None)
        checkpoint()
        if a.mode in ("all", "prepare", "control"):
            print("A: reuse control receipt" if pair + "-A" in ledger["hub"]
                  else "A: cold isolated Hub target", flush=True)
            target = get_public(pair, "target", run, a.timeout_s, ledger, checkpoint, target)
            if a.mode == "control":
                return
        if base is None:
            base = get_public(pair, "base", run, a.timeout_s, ledger, checkpoint)
    delta = bundle / (pair + ".gdelta")
    if not remote:
        receipt = run / (pair + ".roundtrip.json")
        if not receipt.exists():
            print("Diff, apply, independent SHA and manifest", flush=True)
            write(receipt, generate(pair, base, target, bundle, a.threads, a.timeout_s))
        artifact = json.loads(read(receipt))
        m = load_manifest(bundle / (pair + ".manifest.json"))
        if a.mode != "smoke":
            verify_pins(m, pair)
        ensure(m == artifact["manifest"] and same(delta, m["patches"][0]["patch"]),
               "Cached patch or manifest changed")
        ledger["artifacts"][pair] = artifact
    else:
        ledger["artifacts"][pair] = {"manifest": m, "hosted_sidecar": True}
    checkpoint()

    if a.mode == "prepare":
        return
    rates = (None,) if remote else a.rates
    cases = ("B-cold", "E-corrupt") if remote else a.cases
    for rate in rates:
        for case in cases:
            if any((r["pair"], r["case"], r["mbps"]) == (pair, case, rate) and r.get("verified")
                   for r in ledger["measurements"]):
                continue
            row = dict(pair=pair, case=case, mbps=rate,
                       transport="hub" if remote else "loopback-http", verified=False)
            ledger["measurements"].append(row)
            print(pair, case, rate or "uncapped", flush=True)
            checkpoint()
            try:
                exercise(row, m, base, a.threads, a.timeout_s, target=target, delta=delta, remote=remote)
            except BaseException as exc:
                row["error"] = type(exc).__name__
                raise
            finally:
                checkpoint()
    print("Verified", sum(r["verified"] for r in ledger["measurements"]), "rows.", flush=True)



def main(a):
    # Never infer a model lineage: these filenames are locators only.
    # Each must independently satisfy its size and Git LFS SHA-256 pin.
    names = {"qwen": ("dev_0.5b/qwen_inst_imat.gguf", "dev_0.5b/qwen_josie.gguf"),
             "llama": tuple("scale_8b/" + PINS["llama"][r]["filename"] for r in ("base", "target"))}
    if a.pair == "all":
        for key in names:
            child = copy.copy(a)
            child.pair, child.run_id = key, a.run_id + "_" + key
            main(child)
        merge(a.run_id)
        return
    if a.data_dir:
        a.base_file, a.target_file = (a.data_dir / p for p in names[a.pair])
        if a.mode == "sidecar":
            a.target_file = None  # E must obtain the full fallback via the Hub
    run_pilot(a)


def merge(run_id):
    """Assemble the two measured ledgers. No artifact-size stand-in for Xet."""
    folder = local_path(ROOT / "benchmarks")
    summary = dict(run_id=run_id, environment={}, pins={}, hub={}, artifacts={}, measurements=[],
                   failures=[], economic_model=[], modeled_xet_full_vs_http_patch=[],
                   scope="Xet counters are client data, not TLS/packet capture. Local HTTP counts are bodies.")
    for pair in ("qwen", "llama"):
        raw = json.loads(read(folder / ("pilot_hf_xet_" + run_id + "_" + pair + ".json")))
        ensure(raw["environment"]["pair"] == pair, "Unexpected input ledger")
        summary["environment"][pair] = raw["environment"]
        for k in ("pins", "hub", "artifacts"):
            summary[k].update(raw[k])
        for k in ("measurements", "failures"):
            summary[k].extend(raw[k])
    summary["economic_model"] = economics(summary["measurements"])
    for econ in summary["economic_model"]:
        live = summary["hub"].get(econ["pair"] + "-A", {})
        if live.get("success") and live.get("backend") == "xet_get" and live.get("xet_bytes"):
            f = live["xet_bytes"]
            mbits = (f - econ["D"]) * 8 / 1e6
            a_s = econ["A_s"]
            summary["modeled_xet_full_vs_http_patch"].append(
                dict(pair=econ["pair"], case=econ["case"], F=f, D=econ["D"], A_s=a_s,
                     crossover_mbps=mbits / a_s if mbits > 0 else None,
                     modeled_s_saved={str(r): mbits/r - a_s for r in RATES}))
    summary["updated_at"] = time.time()
    release = run_id == "windows"
    if release:
        ensure(all(not x["remote"] for x in summary["environment"].values()),
               "Use a new --run-id for live sidecars")
    name = "pilot_hf_xet_results" if release else "pilot_hf_xet_" + run_id + "_merged"
    write(folder / (name + ".json"), summary)
    if release and len(summary["hub"]) == 2:
        live = {k: summary[k] for k in ("run_id", "environment", "pins", "hub", "scope")}
        live.update(provenance="Public HfApi.model_info(files_metadata=True); Each target and matched base checked against f.lfs.sha256, f.lfs.size, immutable repo SHA and Windows read-only golden files. Target controls are independent of base selection. The 05b_R1_josie imat base was independently pinned after its target-only A run. API checks on 2026-12-16.",
                    cache="Separate disposable .work/hf_cache child per control. Source GGUFs not reused as downloads. Temporary control copies removed after SHA-256 verification.",
                    os_scope="Anonymized per-interface host-wide deltas, no per-process network attribution. Peak RSS = Windows PeakWorkingSetSize, peak commit = PeakPagefileUsage. CPU and elapsed include SHA. Download time excludes independent SHA.")
        write(folder / "live_xet_case_a.json", live)
    return summary


if __name__ == "__main__":
    if sys.argv[1:2] == ["_cold"]:
        sys.exit(cold_worker(*sys.argv[2:]))
    main(parse(sys.argv[1:]))
