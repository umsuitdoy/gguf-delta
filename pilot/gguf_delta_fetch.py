"""Verified, one-hop GGUF acquisition, outside the managed Hub cache.

Usage: python -m pilot.gguf_delta_fetch MANIFEST OUTPUT [options]

The manifest must be trusted independently. A verified target always wins.
force_patch requires an eligible patch (no guessed base); no_fallback also
forbids full recovery after a failed transfer/apply. Direct payload URLs never
receive Hub credentials and cannot redirect. Hub transfers use HF_TOKEN if set,
otherwise public access, in a fresh, disposable cache. Neither backend reports
TLS, metadata, TCP or retry overhead as measured wire traffic: wire_bytes means
client payload accounting, with the precise basis in each transfer record.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import psutil

if not __package__:  # Also allow python pilot/gguf_delta_fetch.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot.hf_cache_probe import DigestCache, adjacent_shared_stores, find_match, sha256_file
from pilot.manifest import DEFAULT_BIN, load_manifest, resolve_hf_commit

_NOW = time.monotonic
_MIB = 1024 * 1024


@dataclass
class FetchConfig:
    base_dirs: tuple = ()
    hf_cache_dirs: tuple = ()
    gguf_delta_bin: Path = DEFAULT_BIN
    threads: int = 1
    timeout_s: float = 30
    safety_margin_bytes: int = 128 * _MIB
    force_patch: bool = False
    force_full: bool = False
    no_fallback: bool = False
    max_link_mbps: float | None = None
    hf_download_cache_dir: Path | None = None
    staging_dir: Path | None = None
    base_digest_cache: DigestCache | None = None

    def check(self):
        if self.force_full and self.force_patch:
            raise ValueError("force_full and force_patch are mutually exclusive")
        if type(self.threads) is not int or not 0 <= self.threads < 2**32:
            raise ValueError("threads must be a non-negative integer")
        if type(self.safety_margin_bytes) is not int or self.safety_margin_bytes < 0:
            raise ValueError("safety margin must be a non-negative integer")
        if not 0 < self.timeout_s <= 86400:
            raise ValueError("timeout_s must be positive and at most 86400")
        if self.max_link_mbps is not None and not 0 < self.max_link_mbps < math.inf:
            raise ValueError("max_link_mbps must be positive and finite")


@dataclass
class FetchResult:
    selected_path: str = "failed"
    wire_bytes: int | None = 0
    wasted_bytes: int | None = 0
    patch_bytes: int = 0
    target_bytes: int = 0
    timings_s: dict = field(default_factory=dict)
    cpu_time_s: float = 0.0
    cpu_source: str = "process_time+GetProcessTimes" if os.name == "nt" else "process_time+os.times.children"
    peak_rss_mib: float = 0.0
    peak_commit_mib: float | None = None
    peak_temp_disk_bytes: int = 0
    cache_state: str = "miss"
    target_sha256: str | None = None
    verified: bool = False
    fallback_reason: str | None = None
    wasted_time_s: float = 0.0
    network_s: float = 0.0
    apply_calls: int = 0
    base_digest_reused: bool = False
    wire_source: str = "none"
    transfers: list = field(default_factory=list)
    error: str | None = None


class FetchError(RuntimeError):
    """A failed acquisition. 'result' retains the complete, redacted ledger."""

    def __init__(self, result):
        self.result = result
        super().__init__(result.error)


class _Fault(Exception):
    pass


def _reason(exc):
    if isinstance(exc, _Fault):
        return str(exc)
    if isinstance(exc, TimeoutError):
        return "timeout"
    return type(exc).__name__


@contextlib.contextmanager
def _timed(result, phase):
    start = _NOW()
    try:
        yield
    finally:
        times = result.timings_s
        times[phase] = times.get(phase, 0.) + _NOW() - start


def _cpu():
    t = os.times()
    return time.process_time() + t.children_user + t.children_system


def _record_windows_cpu(proc, result):
    # os.times().children_* is always zero on Windows. Popen retains its
    # process handle until collection, including after a bounded wait.
    import ctypes
    from ctypes import wintypes

    created, exited, kernel, user = (ctypes.c_uint64() for _ in range(4))
    handle = getattr(proc, "_handle", None)
    if handle is None or not ctypes.windll.kernel32.GetProcessTimes(
        wintypes.HANDLE(int(handle)), ctypes.byref(created), ctypes.byref(exited),
        ctypes.byref(kernel), ctypes.byref(user)
    ):
        result.cpu_source = "partial: child CPU unavailable"
        return
    result.cpu_time_s += (kernel.value + user.value) / 10_000_000


def _sample(result, roots=(), pid=None):
    """Sample parent+worker tree RSS and logical staging occupancy, not file I/O."""
    memory = [psutil.Process().memory_info()]
    if pid is not None:
        with contextlib.suppress(psutil.Error):
            child = psutil.Process(pid)
            memory.append(child.memory_info())
            for p in child.children(recursive=True):
                with contextlib.suppress(psutil.Error):
                    memory.append(p.memory_info())
    rss = sum(m.rss for m in memory)
    if os.name == "nt" and all(hasattr(m, "private") for m in memory):
        # PrivateUsage (committed private bytes), not RSS, VMS or machine commit.
        private = sum(m.private for m in memory)
        result.peak_commit_mib = max(result.peak_commit_mib or 0, private / _MIB)
    result.peak_rss_mib = max(result.peak_rss_mib, rss / _MIB)
    used = 0
    for root in roots:
        for here, _, names in os.walk(root):
            for name in names:
                with contextlib.suppress(OSError):
                    s = (Path(here) / name).lstat()
                    if stat.S_ISREG(s.st_mode):
                        used += s.st_size
    result.peak_temp_disk_bytes = max(result.peak_temp_disk_bytes, used)


def _protected(cfg):
    home = Path(os.getenv("HF_HOME", Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "huggingface"))
    roots = [*cfg.hf_cache_dirs, home / "hub", home / "xet", "~/.cache/huggingface/hub"]
    roots += [os.environ[k] for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_XET_CACHE")
              if os.environ.get(k)]
    # A repo-scoped cache probe can also read its adjacent 2.7 shared
    # store, so treat that exact sibling path as protected as well. Do not
    # resolve an implicitly inferred symlink into an unrelated directory.
    return ({Path(d).expanduser().resolve() for d in roots}
            | set(adjacent_shared_stores(cfg.hf_cache_dirs)))


def _writable(path, cfg):
    if (any(path.is_relative_to(root) for root in _protected(cfg))
            or any(part.startswith("models--") for part in path.parts)):
        raise _Fault("read_only_cache_path")


@contextlib.contextmanager
def _locked(out, timeout):
    # Keep the lock inode permanently. Unlinking it lets another caller lock a
    # different inode while an earlier waiter still holds the original one.
    path = out.with_name("." + out.name + ".lock")
    if path.is_symlink():
        raise _Fault("unsafe_lock")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_NONBLOCK", 0), 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise _Fault("unsafe_lock")
        if os.name == "nt":
            import msvcrt
            def attempt():
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            def attempt():
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = _NOW() + timeout
        while True:
            try:
                attempt()
                break
            except (BlockingIOError, PermissionError):
                if _NOW() >= deadline:
                    raise _Fault("lock_timeout")
                time.sleep(min(0.025, max(0, deadline - _NOW())))
        yield
    finally:
        os.close(fd)


def _scratch_root(out, configured, cfg, kind):
    """Reject managed caches and prove cross-directory rename before network I/O."""
    if configured is None:
        return out.parent
    root = Path(configured).expanduser().resolve()
    _writable(root, cfg)
    if root == out or root.is_relative_to(out):
        raise _Fault(f"unsafe_{kind}_path")
    root.mkdir(parents=True, exist_ok=True)
    if root == out.parent:
        return root
    if root.stat().st_dev != out.parent.stat().st_dev:
        raise _Fault(f"{kind}_device_mismatch")
    # st_dev alone can miss mount boundaries, e.g. bind mounts on Linux and
    # junctions/virtual drives on Windows. Exercise an empty file, never out.
    with tempfile.TemporaryDirectory(dir=root, prefix=".mount-") as src, \
         tempfile.TemporaryDirectory(dir=out.parent, prefix=".mount-") as dst:
        probe = Path(src) / "empty"
        probe.touch(exist_ok=False)
        try:
            os.replace(probe, Path(dst) / "empty")
        except OSError as exc:
            raise _Fault(f"{kind}_device_mismatch") from exc
    return root


@contextlib.contextmanager
def _stage(out, cfg, result):
    home = out.parent if cfg.staging_dir is None else Path(cfg.staging_dir).expanduser().resolve()
    _writable(home, cfg)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}.stage-", dir=home))
    try:
        if stage.stat().st_dev != out.parent.stat().st_dev:
            raise _Fault("staging_device_mismatch")
        yield stage
    finally:
        with _timed(result, "cleanup"):
            shutil.rmtree(stage)


def _worker_env(stage):
    # Never inherit a user's Hub cache paths or system temp directory.
    env = dict(os.environ, TMPDIR=str(stage), TMP=str(stage), TEMP=str(stage),
               HF_HOME=str(stage), HF_HUB_CACHE=str(stage / "hub"),
               HF_XET_CACHE=str(stage / "xet"), HF_ASSETS_CACHE=str(stage / "assets"),
               HF_XET_LOG_DEST=str(stage / "xet.log"), XDG_CACHE_HOME=str(stage))
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH",
                "HUGGINGFACE_HUB_CACHE", "HUGGINGFACE_ASSETS_CACHE"):
        env.pop(key, None)
    return env


def _run(argv, cfg, result, roots, *, request=None, env=None):
    """Hard wall deadline even for blocked DNS, stalled native Xet or a hung CLI."""
    limit = _NOW() + cfg.timeout_s
    proc = subprocess.Popen(argv, env=env, start_new_session=os.name == "posix",
                            stdin=subprocess.PIPE if request else subprocess.DEVNULL,
                            stdout=subprocess.PIPE if request else subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        data = json.dumps(request).encode() if request else None
        while True:
            _sample(result, roots, proc.pid)
            remaining = limit - _NOW()
            if remaining <= 0:
                raise TimeoutError("worker timeout")
            try:
                stdout, _ = proc.communicate(data, timeout=min(.025, remaining))
                return proc.returncode, stdout
            except subprocess.TimeoutExpired:
                data = None
    finally:
        if proc.returncode is None:
            if os.name == "posix":
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
            else:
                with contextlib.suppress(psutil.Error):
                    for p in psutil.Process(proc.pid).children(recursive=True):
                        with contextlib.suppress(psutil.Error):
                            p.kill()
                proc.kill()
            proc.wait(timeout=5)
        if os.name == "nt":
            _record_windows_cpu(proc, result)
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                stream.close()
        _sample(result, roots)


def _direct_worker(request, row):
    # No cookies, redirects, netrc, automatic retries or Hub credentials.
    # read1 preserves partial chunks on short Content-Length responses.
    from http.client import HTTPConnection, HTTPSConnection
    from urllib.parse import urlsplit

    url = urlsplit(request["url"])
    cls = HTTPSConnection if url.scheme == "https" else HTTPConnection
    conn = cls(url.hostname, url.port, timeout=request["timeout"])
    limit = request["size_bytes"]
    rate = (request["mbps"] or 0) * 125000
    row.update(wire_bytes=0, wire_source="direct_http_body", backend="http",
               body_read_s=0., stage_write_s=0., throttle_wait_s=0.)
    try:
        path = (url.path or "/") + ("?" + url.query if url.query else "")
        conn.request("GET", path, headers={"Accept-Encoding": "identity"})
        with conn.getresponse() as response:
            row["status"] = response.status
            if response.status != 200:
                raise _Fault(f"http_{response.status}")
            if response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise _Fault("encoded_body")
            if response.length is not None and response.length > limit:
                raise _Fault("oversized")
            start = _NOW()
            with open(request["dest"], "xb", buffering=0) as out:
                while True:
                    # Wall time inside read1, not a claim about wire latency:
                    # socket buffering and prior writes can overlap the link.
                    t = _NOW()
                    try:
                        block = response.read1(min(_MIB, limit + 1 - row["wire_bytes"]))
                    finally:
                        row["body_read_s"] += _NOW() - t
                    if not block:
                        break
                    row["wire_bytes"] += len(block)
                    if row["wire_bytes"] > limit:
                        raise _Fault("oversized")
                    t = _NOW()
                    try:
                        if out.write(block) != len(block):
                            raise _Fault("short_write")
                    finally:
                        row["stage_write_s"] += _NOW() - t
                    if rate:
                        t = _NOW()
                        time.sleep(max(0, start + row["wire_bytes"] / rate - t))
                        row["throttle_wait_s"] += _NOW() - t
            if row["wire_bytes"] != limit:
                raise _Fault("truncated")
    finally:
        conn.close()


def _hub_worker(request, row):
    """Use the vendor's *transfer* counter, never reconstruction progress.

    Instrumentation is confined to this disposable process. The pinned client
    routes group_report.total_transfer_bytes_completed deltas to update_transfer.
    No such callbacks means unknown (null), not the size of the output.
    """
    from importlib import metadata
    from huggingface_hub import file_download as fd, hf_hub_download
    from tqdm import tqdm

    row["huggingface_hub"] = metadata.version("huggingface_hub")
    with contextlib.suppress(metadata.PackageNotFoundError):
        row["hf_xet"] = metadata.version("hf-xet")
    if request["mbps"]:
        row["throttle"] = "unsupported_on_hub"
    root = Path(request["root"])
    local = root / "local"

    class Counter(tqdm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **dict(kwargs, disable=True))

        def update_transfer(self, n):
            row["wire_bytes"] = (row["wire_bytes"] or 0) + int(n)

        def set_transfer_postfix_str(self, *args, **kwargs):
            pass

    def track(func, backend, source):
        def checked(*args, **kwargs):
            row.update(backend=backend, wire_source=source)
            if kwargs.get("expected_size") != request["size_bytes"]:
                raise _Fault("hub_metadata_size_mismatch")
            return func(*args, **kwargs)
        return checked

    fd.xet_get = track(fd.xet_get, "hf_xet", "hf_xet.total_transfer_bytes_completed")
    fd.http_get = track(fd.http_get, "hf_http", "huggingface_hub.http_payload_progress")
    path = hf_hub_download(repo_id=request["repo"], filename=request["path"],
                           revision=request["commit"], cache_dir=root / "hub",
                           local_dir=local, etag_timeout=request["timeout"],
                           token=bool(os.environ.get("HF_TOKEN")), tqdm_class=Counter)
    downloaded = Path(path).resolve(strict=True)
    if not downloaded.is_relative_to(local) or not downloaded.is_file():
        raise _Fault("unexpected_hub_local_path")
    # No extra model-size copy. This is a private local_dir, never a Hub blob.
    os.replace(downloaded, request["dest"])


def _worker():
    request = json.load(sys.stdin)
    row = {"backend": "http" if request["url"] else "hub",
           "wire_bytes": None, "wire_source": "unknown"}
    start = _NOW()
    try:
        (_direct_worker if request["url"] else _hub_worker)(request, row)
    except Exception as exc:
        # Never print signed URLs, auth headers, or vendor exception messages.
        row["error"] = _reason(exc)
    row["worker_s"] = _NOW() - start
    print(json.dumps(row), flush=True)


def _download(item, destination, kind, target, cfg, result):
    url = item.get("url") or item.get("fallback_url")
    row = {"kind": kind, "backend": "http" if url else "hub", "wire_bytes": None,
           "wire_source": "unknown"}
    result.transfers.append(row)
    req = {"url": url, "size_bytes": item["size_bytes"], "dest": str(destination),
           "timeout": cfg.timeout_s, "mbps": cfg.max_link_mbps}
    start = _NOW()
    stage = destination.parent
    roots = [stage]
    env = _worker_env(stage)
    try:
        with contextlib.ExitStack() as stack:
            if not url:
                if os.environ.get("HF_TOKEN"):
                    env["HF_TOKEN"] = os.environ["HF_TOKEN"]
                home = stage
                if cfg.hf_download_cache_dir is not None:
                    home = Path(cfg.hf_download_cache_dir).expanduser().resolve()
                    _writable(home, cfg)
                    home.mkdir(parents=True, exist_ok=True)
                    if home.stat().st_dev != stage.stat().st_dev:
                        raise _Fault("transfer_device_mismatch")
                root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=home, prefix=".transfer-")))
                if not root.is_relative_to(stage):
                    roots.append(root)
                repo = item.get("repo", target["repo"])
                commit = resolve_hf_commit(repo, item.get("commit", target["commit"]), timeout=cfg.timeout_s)
                req.update(repo=repo, commit=commit, path=item["path"], root=str(root))
                row.update(repo=repo, commit=commit, path=item["path"], isolated_cache=True)
                env.update(HF_HOME=str(root), HF_HUB_CACHE=str(root / "hub"),
                           HF_XET_CACHE=str(root / "xet"), HF_ASSETS_CACHE=str(root / "assets"),
                           HF_XET_LOG_DEST=str(root / "xet.log"), XDG_CACHE_HOME=str(root),
                           HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                           HF_HUB_DOWNLOAD_TIMEOUT=str(math.ceil(cfg.timeout_s)),
                           HF_HUB_ETAG_TIMEOUT=str(math.ceil(cfg.timeout_s)))
            # Pass only controlled code on argv; signed URLs stay out of ps.
            code = ("import sys; sys.path.insert(0,sys.argv[1]); "
                    "from pilot.gguf_delta_fetch import _worker; _worker()")
            cmd = [sys.executable, "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[1])]
            rc, raw = _run(cmd, cfg, result, roots, request=req, env=env)
            if rc:
                raise _Fault(f"{kind}_worker_failed")
            row.update(json.loads(raw))
            if "error" in row:
                raise _Fault(f"{kind}_{row['error']}")
    except TimeoutError as exc:
        # The worker may have been killed between read and write: this is
        # a lower bound only. Keep wire_bytes null rather than fabricate it.
        if url and destination.exists():
            row["partial_body_bytes_written"] = destination.stat().st_size
        raise _Fault(f"{kind}_timeout") from exc
    finally:
        row["elapsed_s"] = _NOW() - start
        result.network_s += row["elapsed_s"]
        if row["wire_bytes"] is None or result.wire_bytes is None:
            result.wire_bytes = None
        else:
            result.wire_bytes += row["wire_bytes"]
        sources = {x["wire_source"] for x in result.transfers}
        result.wire_source = next(iter(sources)) if len(sources) == 1 else "mixed"


def _verify(path, item, kind, cfg):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_size != item["size_bytes"]:
        raise _Fault(f"{kind}_size_mismatch")
    digest = sha256_file(path, expected_size=item["size_bytes"], deadline=_NOW() + cfg.timeout_s)
    if digest != item["sha256"]:
        raise _Fault(f"{kind}_hash_mismatch")
    return digest


def _publish(staged, out, target, cfg, result, selected):
    _sample(result, [staged.parent])
    with _timed(result, "output_verify"):
        digest = _verify(staged, target, "target", cfg)
    with _timed(result, "publish"):
        if out.is_symlink() or (out.exists() and out.stat().st_nlink != 1):
            raise _Fault("unsafe_destination")
        with staged.open("r+b") as f:  # FlushFileBuffers requires write access on Windows.
            os.fsync(f.fileno())
        os.replace(staged, out)
        result.selected_path, result.target_sha256, result.verified = selected, digest, True


def _budget(out, required, cfg, result, route):
    with _timed(result, "preflight"):
        roots = {out.parent}
        if cfg.staging_dir is not None:
            roots.add(Path(cfg.staging_dir).expanduser().resolve())
        if min(shutil.disk_usage(root).free for root in roots) < required + cfg.safety_margin_bytes:
            raise _Fault(f"insufficient_{route}_space")


def _patch(base, patch, target, out, cfg, result):
    result.patch_bytes = patch["size_bytes"]
    _budget(out, target["size_bytes"] + result.patch_bytes, cfg, result, "patch")
    with _stage(out, cfg, result) as stage:
        payload, staged = stage / "patch.gdelta", stage / "target.gguf"
        with _timed(result, "patch_fetch"):
            _download(patch, payload, "patch", target, cfg, result)
        with _timed(result, "patch_verify"):
            _verify(payload, patch, "patch", cfg)
        with _timed(result, "apply"):
            cmd = [str(Path(cfg.gguf_delta_bin).resolve()), "apply", str(base), str(payload),
                   "-o", str(staged), "-j", str(cfg.threads),
                   "--expected-target-sha256", target["sha256"],
                   "--max-output-bytes", str(target["size_bytes"]), "--json"]
            result.apply_calls += 1
            env = _worker_env(stage)
            rc, _ = _run(cmd, cfg, result, [stage], env=env)
            if rc:
                raise _Fault(f"apply_exit_{rc}")
        _publish(staged, out, target, cfg, result, "patch")


def _acquire(data, out, cfg, result):
    target = data["target"]
    entries = data["patches"]
    result.target_bytes = target["size_bytes"]
    # A same-size base must not be hashed twice (or silently rehashed in
    # warm runs) just because the target search has higher priority.
    warm = cfg.base_digest_cache or DigestCache()
    search = warm.for_search(target["sha256"])
    lookups = dict(base_dirs=cfg.base_dirs, hf_cache_dirs=cfg.hf_cache_dirs,
                   exclude=(out,), digest_cache=search)
    with _timed(result, "cache_lookup"):
        if out.is_symlink():
            raise _Fault("unsafe_destination")
        if out.exists():
            if not out.is_file():
                raise _Fault("unsafe_destination")
            try:
                digest = _verify(out, target, "target", cfg)
            except _Fault:
                pass  # An invalid old destination remains intact until commit.
            else:
                result.cache_state = "destination"
                result.selected_path, result.target_sha256, result.verified = "cached", digest, True
                return
        match = find_match([target], **lookups, deadline=_NOW() + cfg.timeout_s)
    with _timed(result, "preflight"):
        _scratch_root(out, cfg.staging_dir, cfg, "staging")
        if not match:
            _scratch_root(out, cfg.hf_download_cache_dir, cfg, "transfer")
    if match:
        result.cache_state = match.source + "_target"
        _budget(out, result.target_bytes, cfg, result, "cached")
        with _stage(out, cfg, result) as stage:
            staged = stage / "target.gguf"
            with _timed(result, "cache_copy"):
                shutil.copyfile(match.path, staged)
            _publish(staged, out, target, cfg, result, "cached")
        return

    if not cfg.force_full:
        started = _NOW()
        try:
            with _timed(result, "base_lookup"):
                match = find_match([p["base"] for p in entries], **lookups,
                                   deadline=_NOW() + cfg.timeout_s)
            if not match:
                raise _Fault("base_not_found")
            result.cache_state = match.source + "_base"
            was_warm = warm.remember_base(search, match.path)
            result.base_digest_reused = was_warm and match.reused_digest
            _patch(match.path, entries[match.index]["patch"], target, out, cfg, result)
            return
        except (_Fault, OSError, subprocess.SubprocessError, ValueError) as exc:
            # Never retry after a commit (e.g. if cleanup itself signalled an error).
            if result.verified:
                raise
            reason = result.fallback_reason = _reason(exc)
            if result.transfers:
                result.wasted_bytes = result.wire_bytes
                result.wasted_time_s = _NOW() - started
            if cfg.no_fallback or (cfg.force_patch and not result.transfers):
                raise _Fault(reason) from exc

    _budget(out, result.target_bytes, cfg, result, "full")
    with _stage(out, cfg, result) as stage:
        staged = stage / "target.gguf"
        with _timed(result, "full_fetch"):
            _download(target, staged, "full", target, cfg, result)
        _publish(staged, out, target, cfg, result, "full")


def fetch_gguf(manifest, output_path, config=None) -> FetchResult:
    """Fetch and atomically materialize one target. Never publish a partial.

    Timeouts bound each lock wait, hash/search phase, network worker and
    apply invocation. A successful return includes the SHA-256 independently
    read from destination or same-mount staged output. Raises FetchError for
    acquisition failures and ValueError for invalid config/manifest.
    """
    cfg = config or FetchConfig()
    start, cpu = _NOW(), _cpu()
    result = FetchResult()
    cfg.check()
    with _timed(result, "manifest"):
        data = load_manifest(manifest)
    try:
        path = Path(output_path).expanduser()
        if not path.name or path.name == "..":
            raise _Fault("unsafe_destination")
        out = path.parent.resolve() / path.name
        _writable(out, cfg)
        out.parent.mkdir(parents=True, exist_ok=True)
        _sample(result)
        before = _NOW()
        with _locked(out, cfg.timeout_s):
            result.timings_s["lock"] = _NOW() - before
            _acquire(data, out, cfg, result)
    except (_Fault, OSError, subprocess.SubprocessError, ValueError) as exc:
        result.error = _reason(exc)
        raise FetchError(result) from exc
    finally:
        _sample(result)
        result.cpu_time_s += _cpu() - cpu
        # Public phase aliases are *not additive* with the detailed fields.
        # The priority cache lookup can include a same-size base SHA pass.
        t = result.timings_s
        t["resolve"] = t["manifest"]  # validate immutable pins, no branch GET
        t["base_lookup_hash"] = (t.get("cache_lookup", 0.) + t["base_lookup"]
                                 if "base_lookup" in t else 0.)
        t["download"] = t.get("full_fetch", 0.) + t.get("patch_fetch", 0.)
        for phase in ("patch_verify", "apply", "publish"):
            t.setdefault(phase, 0.)
        t["target_verify"] = t.get("output_verify", 0.)
        if result.cache_state == "destination":
            t["target_verify"] = t["cache_lookup"]
        t["total_wall"] = t["total"] = _NOW() - start
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-dir", dest="base_dirs", action="append", type=Path, default=[],
                        help="local directory or file to search; repeatable")
    parser.add_argument("--hf-cache-dir", dest="hf_cache_dirs", action="append", type=Path, default=[],
                        help="existing read-only cache root; repeatable")
    parser.add_argument("--cache-dir", "--hf-download-cache-dir", dest="hf_download_cache_dir",
                        type=Path, help="disposable transfer cache root on output volume; not --hf-cache-dir")
    parser.add_argument("--staging-dir", type=Path,
                        help="private staging root on output volume (default: output parent)")
    parser.add_argument("--gguf-delta-bin", type=Path, default=DEFAULT_BIN)
    parser.add_argument("-j", "--threads", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=30,
                        help="per-phase deadline, seconds; increase for large models")
    parser.add_argument("--safety-margin-bytes", type=int, default=128 * _MIB)
    parser.add_argument("--max-link-mbps", type=float,
                        help="direct HTTP body throttle only (Hub transfers labelled unsupported)")
    force = parser.add_mutually_exclusive_group()
    force.add_argument("--force-patch", action="store_true", help="require an eligible local base and patch budget")
    force.add_argument("--force-full", action="store_true", help="skip base lookup; verified target still wins")
    parser.add_argument("--no-fallback", action="store_true", help="do not switch from patch to full")
    args = vars(parser.parse_args(argv))
    manifest, output = args.pop("manifest"), args.pop("output")
    try:
        result = fetch_gguf(manifest, output, FetchConfig(**args))
    except FetchError as exc:
        print(json.dumps(asdict(exc.result)), file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(asdict(result)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
