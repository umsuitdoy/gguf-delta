"""Offline integration gate (Linux and Windows). No real Hub, model cache or credentials used.

Run from the sibling copy after cargo build --release --locked:
    python -m pytest -v tests/test_sidecar_fetch.py
"""
from __future__ import annotations

import _thread
import copy
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, ExitStack, suppress

import psutil
import pytest

ROOT = Path(__file__).resolve().parents[1]
# Support both console-script pytest and python -m pytest.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pilot import gguf_delta_fetch as fetch
from pilot import hf_cache_probe
from pilot.manifest import DEFAULT_BIN, create_manifest
from tests.local_http_fixture import LocalHTTPFixture, make_gguf_pair

BINARY = Path(os.environ.get("GGUF_DELTA_BIN", DEFAULT_BIN)).resolve()
TARGET, PATCH = "/target.gguf", "/patch.gdelta"
REPO, COMMIT = "local-qa/synthetic", "a" * 40  # exclusively offline fixture data


@pytest.fixture(autouse=True)
def per_test_deadline():
    """Bound setup + test + teardown, independently of library/client timeouts."""
    if not hasattr(signal, "setitimer"):  # Windows: no SIGALRM.
        # All sockets and subprocesses also have their own shorter deadlines.
        timer = threading.Timer(24, _thread.interrupt_main)
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
            timer.join(timeout=1)
        return

    def expired(*_):
        pytest.fail("sidecar test exceeded 24 seconds", pytrace=False)

    old_handler = signal.signal(signal.SIGALRM, expired)
    start = time.monotonic()
    previous, interval = signal.setitimer(signal.ITIMER_REAL, 24)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        if previous:
            signal.setitimer(signal.ITIMER_REAL, max(.001, previous - (time.monotonic() - start)), interval)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(root):
    """Include symlink topology, directory changes and blob hashes, not atime."""
    snapshot = {}
    for p in (root, *root.rglob("*")):
        st = p.lstat()
        value = os.readlink(p) if p.is_symlink() else sha(p) if p.is_file() else None
        snapshot[str(p.relative_to(root))] = (st.st_mode, st.st_ino, st.st_mtime_ns, value)
    return snapshot


class Lab:
    def __init__(self, root):
        self.root = root
        self.bases = root / "local"
        self.cache = root / "hub"
        self.out = root / "published" / "model.gguf"
        for d in (self.bases, self.cache, self.out.parent):
            d.mkdir()
        self.base, self.target = make_gguf_pair(root / "publisher")
        self.patch = self.target.with_name("patch.gdelta")
        run = subprocess.run(
            [BINARY, "diff", self.base, self.target, "-o", self.patch, "-j", "1", "--json"],
            capture_output=True, check=True, timeout=6,
        )
        assert json.loads(run.stdout)["kind"] == 0  # genuine base-dependent patch
        self.manifest = create_manifest(
            base_file=self.base, target_file=self.target, patch_file=self.patch,
            base_repo=REPO, base_commit=COMMIT, target_repo=REPO, target_commit=COMMIT,
            gguf_delta_bin=BINARY, timeout=5,
        )
        self.F = self.target.stat().st_size
        self.D = self.patch.stat().st_size
        assert 1 < self.D < self.F

    def install_base(self):
        return shutil.copyfile(self.base, self.bases / self.base.name)

    def seed_hub(self, source, *, copy_snapshot=False):
        model = self.cache / ("models--" + REPO.replace("/", "--"))
        blob = model / "blobs" / sha(source)
        snapshot = model / "snapshots" / COMMIT / source.name
        blob.parent.mkdir(parents=True)
        snapshot.parent.mkdir(parents=True)
        shutil.copyfile(source, blob)
        if not copy_snapshot:
            try:
                snapshot.symlink_to(os.path.relpath(blob, snapshot.parent))
            except OSError:
                if os.name != "nt":
                    raise
                copy_snapshot = True  # Windows without symlink privileges
        if copy_snapshot:
            shutil.copyfile(blob, snapshot)
        (blob.parent / "unrelated").write_bytes(b"different size, skip me")
        return blob

    @contextmanager
    def serve(self, *, fault=None, bad_full=False, mbps=None):
        faults = {PATCH: fault} if fault else {}
        if bad_full:
            faults[TARGET] = "corrupt"
        routes = {TARGET: self.target, PATCH: self.patch}
        with LocalHTTPFixture(routes, faults=faults, mbps=mbps, timeout_s=6) as srv:
            self.manifest["target"]["fallback_url"] = srv.url(TARGET)
            self.manifest["patches"][0]["patch"]["url"] = srv.url(PATCH)
            yield srv

    def run(self, *, output=None, timeout_s=7, **kwargs):
        config = fetch.FetchConfig(
            base_dirs=(self.bases,), hf_cache_dirs=(self.cache,), gguf_delta_bin=BINARY,
            threads=1, timeout_s=timeout_s, safety_margin_bytes=0, **kwargs,
        )
        return fetch.fetch_gguf(self.manifest, output or self.out, config)

    def command(self, *flags, binary=BINARY):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        return [
            sys.executable, "-m", "pilot.gguf_delta_fetch", str(path), str(self.out),
            "--base-dir", str(self.bases), "--hf-cache-dir", str(self.cache),
            "--gguf-delta-bin", str(binary), "--threads", "1", "--timeout-s", "7",
            "--safety-margin-bytes", "0", *flags,
        ]

    def check_success(self, result, server, mode, expected_bytes):
        assert result.verified and result.selected_path == mode
        assert result.target_sha256 == sha(self.target) == sha(self.out)
        assert self.out.read_bytes() == self.target.read_bytes()
        assert result.wire_bytes == server.wire_bytes == expected_bytes
        assert result.timings_s["total"] > 0


@pytest.fixture
def lab(monkeypatch):
    # TemporaryDirectory, rather than pytest tmp_path, keeps all inputs inside
    # the working copy even if a developer hasn't exported TMPDIR.
    scratch = ROOT / ".work" / "tmp" if os.name == "nt" else ROOT
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix=".qa-sidecar-") as directory:
        root = Path(directory)
        for secret in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            monkeypatch.delenv(secret, raising=False)
        for key, value in {
            "TMPDIR": directory, "TMP": directory, "TEMP": directory,
            "HF_HOME": str(root / "isolated"),
            "HF_HUB_CACHE": str(root / "isolated" / "hub"), "HF_HUB_OFFLINE": "1",
            "NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1",
        }.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setattr(tempfile, "tempdir", directory)
        rig = Lab(root)
        yield rig
        # Cross-process locks must retain the same inode, unlike staging files.
        names = {p.name for p in rig.out.parent.iterdir()}
        assert names <= {rig.out.name, f".{rig.out.name}.lock"}


@pytest.fixture
def invocations(lab, monkeypatch):
    """Observe the real native command, only after publisher diff/verify."""
    calls = []
    original = subprocess.Popen

    def record(args, *pos, **kw):
        if Path(args[0]) == BINARY:
            calls.append(list(map(os.fspath, args)))
        return original(args, *pos, **kw)

    monkeypatch.setattr(subprocess, "Popen", record)
    return calls


def test_a_forced_full_even_with_exact_base(lab, invocations):
    lab.install_base()
    with lab.serve(mbps=10) as srv:
        start = time.monotonic()
        result = lab.run(force_full=True)
        # Includes pacing of the first and final partial chunk.
        assert time.monotonic() - start >= lab.F * 8 / 10_000_000 - .002
    lab.check_success(result, srv, "full", lab.F)
    assert srv.requests == srv.requests_for(TARGET) == 1
    assert result.wasted_bytes == 0 and not invocations


def test_b_patch_only_real_apply_and_atomic_publish(lab, invocations, monkeypatch):
    base = lab.install_base()
    base.rename(base.with_name("not-the-manifest-name.gguf"))
    published = []
    replace = os.replace

    def observe(src, dst, *args, **kwargs):
        if Path(dst) == lab.out:
            assert Path(src).stat().st_dev == lab.out.parent.stat().st_dev
            assert sha(Path(src)) == sha(lab.target)
            published.append(src)
        return replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", observe)
    with lab.serve() as srv:
        stage = lab.root / "separate staging"
        stage.mkdir()
        result = lab.run(staging_dir=stage)
    lab.check_success(result, srv, "patch", lab.D)
    assert len(published) == 1 and Path(published[0]).is_relative_to(stage)
    assert not any(stage.iterdir())
    assert srv.requests == srv.requests_for(PATCH) == 1
    assert result.wasted_bytes == 0
    [command] = invocations
    assert command[1] == "apply"
    assert command[command.index("--max-output-bytes") + 1] == str(lab.F)
    assert command[command.index("--expected-target-sha256") + 1] == sha(lab.target)
    assert "--json" in command


@pytest.mark.parametrize("case", ["missing", "wrong-sha"])
def test_c_no_lineage_guess(lab, invocations, case):
    if case == "wrong-sha":
        candidate = lab.install_base()
        data = bytearray(candidate.read_bytes())
        data[-1] ^= 1
        candidate.write_bytes(data)
        assert candidate.stat().st_size == lab.F and sha(candidate) != sha(lab.base)
    with lab.serve() as srv:
        result = lab.run()
    lab.check_success(result, srv, "full", lab.F)
    assert result.fallback_reason == "base_not_found"
    assert srv.requests == srv.requests_for(TARGET) == 1
    assert not invocations and result.wasted_bytes == 0


@pytest.mark.parametrize("fault", ["corrupt", "truncate"])
def test_d_verified_destination_preempts_even_faulty_transport(lab, invocations, fault):
    # A good destination makes E unreachable. Prove D's zero-work guarantee
    # separately from E's actual network failures below.
    lab.install_base()
    shutil.copyfile(lab.target, lab.out)
    before = lab.out.stat()
    with lab.serve(fault=fault, bad_full=True) as srv:
        result = lab.run()
    lab.check_success(result, srv, "cached", 0)
    assert srv.requests == 0 and not invocations
    assert os.path.samestat(before, lab.out.stat())
    assert lab.out.stat().st_mtime_ns == before.st_mtime_ns


@pytest.mark.parametrize("fault", ["corrupt", "truncate"])
def test_e_rollback_and_account_before_full(lab, invocations, fault):
    lab.install_base()
    wasted = lab.D if fault == "corrupt" else lab.D // 2
    with lab.serve(fault=fault) as srv:
        result = lab.run()
    lab.check_success(result, srv, "full", lab.F + wasted)
    assert srv.requests_for(PATCH) == srv.requests_for(TARGET) == 1
    assert result.wasted_bytes == srv.bytes_for(PATCH) == wasted > 0
    assert result.wasted_time_s > 0
    assert result.fallback_reason == ("patch_hash_mismatch" if fault == "corrupt" else "patch_truncated")
    assert not invocations  # size/hash failure must precede any decode


def test_e_real_decoder_rejects_invalid_payload_even_with_matching_patch_digest(lab, invocations):
    lab.install_base()
    damaged = bytearray(lab.patch.read_bytes())
    damaged[0] ^= 1  # break magic, but update the outer payload checksum
    lab.patch.write_bytes(damaged)
    lab.manifest["patches"][0]["patch"]["sha256"] = sha(lab.patch)
    with lab.serve() as srv:
        result = lab.run()
    lab.check_success(result, srv, "full", lab.F + lab.D)
    assert result.wasted_bytes == lab.D and result.fallback_reason
    assert len(invocations) == 1 and invocations[0][1] == "apply"


@pytest.mark.parametrize("cached", ["base", "target"])
@pytest.mark.parametrize("copy_snapshot", [True, False], ids=["copy", "link-if-supported"])
def test_read_only_hf_tree(lab, invocations, cached, copy_snapshot):
    lab.seed_hub(lab.base if cached == "base" else lab.target, copy_snapshot=copy_snapshot)
    before = tree(lab.cache)
    with lab.serve() as srv:
        result = lab.run()
    assert tree(lab.cache) == before
    if cached == "base":
        lab.check_success(result, srv, "patch", lab.D)
        assert len(invocations) == 1
    else:
        lab.check_success(result, srv, "cached", 0)
        assert srv.requests == 0 and not invocations


def test_disk_fits_only_full(lab, invocations, monkeypatch):
    lab.install_base()
    usage = shutil.disk_usage(lab.out.parent)
    simulated = usage._replace(free=lab.F + 1, used=usage.total - lab.F - 1)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: simulated)
    with lab.serve() as srv:
        result = lab.run()
    lab.check_success(result, srv, "full", lab.F)
    assert result.fallback_reason == "insufficient_patch_space"
    assert srv.requests == srv.requests_for(TARGET) == 1 and not invocations


@pytest.mark.parametrize("fault", ["corrupt", "truncate"])
def test_no_fallback_cli_nonzero_no_partial(lab, fault):
    lab.install_base()
    with lab.serve(fault=fault) as srv:
        run = subprocess.run(lab.command("--no-fallback"), cwd=ROOT,
                             capture_output=True, timeout=12, text=True)
    assert run.returncode == 1 and run.stderr.strip()
    err = json.loads(run.stderr)
    assert err["error"] == ("patch_hash_mismatch" if fault == "corrupt" else "patch_truncated")
    assert err["wasted_bytes"] == err["wire_bytes"] == srv.wire_bytes
    assert not lab.out.exists()
    assert srv.requests == srv.requests_for(PATCH) == 1
    assert srv.wire_bytes == (lab.D if fault == "corrupt" else lab.D // 2)


def test_both_transfers_fail_keep_prior_file(lab):
    # Valid older GGUF, not this target's digest: unlike D, this can actually
    # reach E and the subsequent full path. Neither may replace the old file.
    lab.install_base()
    shutil.copyfile(lab.base, lab.out)
    before = lab.out.stat()
    with lab.serve(fault="truncate", bad_full=True) as srv:
        run = subprocess.run(lab.command(), cwd=ROOT, capture_output=True, timeout=12)
    assert run.returncode == 1 and json.loads(run.stderr)["error"] == "target_hash_mismatch"
    assert srv.requests_for(PATCH) == srv.requests_for(TARGET) == 1
    assert os.path.samestat(before, lab.out.stat()) and sha(lab.out) == sha(lab.base)


def test_concurrent_processes_one_publication(lab):
    lab.install_base()
    expected = sha(lab.target)
    children = []
    with lab.serve(mbps=.005) as srv, ExitStack() as files:
        # Slow body keeps lock held while siblings start. Use independent CLI
        # processes (no fork / inherited server) and files instead of pipes
        # so even small Win32 pipe buffers cannot block a JSON writer.
        cmd = lab.command()
        try:
            deadline = time.monotonic() + 15
            for _ in range(4):
                log = files.enter_context(tempfile.TemporaryFile(dir=lab.root))
                child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                children.append((child, log))
            while any(p.poll() is None for p, _ in children):
                assert time.monotonic() < deadline, "concurrent CLI deadline"
                if lab.out.exists():  # no visible intermediate or partial state
                    assert sha(lab.out) == expected
                time.sleep(.005)
            modes = []
            for child, log in children:
                log.seek(0)
                raw = log.read()
                assert child.returncode == 0, raw
                modes.append(json.loads(raw)["selected_path"])
        finally:
            # Wrapper workers use separate sessions. On failure, terminate
            # only this test's descendants, on Windows and POSIX alike.
            for child, _ in children:
                if child.poll() is None:
                    with suppress(psutil.NoSuchProcess):
                        for worker in psutil.Process(child.pid).children(recursive=True):
                            with suppress(psutil.NoSuchProcess):
                                worker.kill()
                    with suppress(ProcessLookupError):
                        child.kill()
                child.wait(timeout=1)
    assert sorted(modes) == ["cached", "cached", "cached", "patch"]
    assert srv.requests == srv.requests_for(PATCH) == 1
    assert srv.wire_bytes == lab.D and sha(lab.out) == expected


def test_later_base_match_and_size_prefilter(lab, monkeypatch):
    """A missing first candidate must not prevent using the next exact one."""
    lab.seed_hub(lab.base)
    decoy = copy.deepcopy(lab.manifest["patches"][0])
    decoy["base"].update(path="absent.gguf", sha256="0" * 64)
    decoy["patch"].update(path="absent.gdelta", sha256="1" * 64)
    lab.manifest["patches"].insert(0, decoy)
    original = hf_cache_probe._digest

    def checked(path, *args, **kwargs):
        assert path.name != "unrelated", "wrong-sized blob must not be hashed"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(hf_cache_probe, "_digest", checked)
    with lab.serve() as srv:
        # serve() bound PATCH to the first candidate. The real second
        # candidate alone points to a working URL, both on this loopback.
        decoy["patch"]["url"] = srv.url(PATCH) + ".absent"
        lab.manifest["patches"][1]["patch"]["url"] = srv.url(PATCH)
        result = lab.run()
    lab.check_success(result, srv, "patch", lab.D)
    assert srv.requests == 1


@pytest.mark.parametrize("tamper", ["size", "sha"])
def test_independent_output_check_after_real_apply(lab, monkeypatch, tamper):
    """Change the stage after a successful native apply but before publish."""
    lab.install_base()
    original_run = fetch._run

    def run_then_damage(argv, *args, **kwargs):
        rc, data = original_run(argv, *args, **kwargs)
        if argv[1] == "apply":
            assert rc == 0
            path = Path(argv[argv.index("-o") + 1])
            assert sha(path) == sha(lab.target)
            content = path.read_bytes()
            path.write_bytes(content[:-1] if tamper == "size" else content[:-1] + bytes([content[-1] ^ 1]))
        return rc, data

    monkeypatch.setattr(fetch, "_run", run_then_damage)
    with lab.serve() as srv:
        result = lab.run()
    lab.check_success(result, srv, "full", lab.F + lab.D)
    assert result.fallback_reason == ("target_size_mismatch" if tamper == "size" else "target_hash_mismatch")
    assert result.apply_calls == 1 and result.wasted_bytes == lab.D


def test_reject_publish_into_cache_through_parent_alias(lab, invocations):
    lab.seed_hub(lab.base)
    alias = lab.root / "cache-alias"
    try:
        alias.symlink_to(lab.cache, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        alias = lab.cache  # still exercise refusal without developer mode
    before = tree(lab.cache)
    with lab.serve() as srv, pytest.raises(fetch.FetchError) as exc:
        lab.run(output=alias / "subdir" / "new.gguf")
    assert exc.value.result.error == "read_only_cache_path"
    assert tree(lab.cache) == before
    assert srv.requests == 0 and not invocations


def test_hard_transfer_timeout_no_partial_or_invented_bytes(lab, invocations):
    lab.install_base()
    # A steadily trickling response evades inactivity-only socket timeouts.
    with lab.serve(mbps=.0005) as srv, pytest.raises(fetch.FetchError) as exc:
        lab.run(no_fallback=True, timeout_s=1.5)
    result = exc.value.result
    assert result.error == "patch_timeout" and not lab.out.exists()
    assert srv.requests == 1 and not invocations
    assert result.wire_bytes is None and result.wasted_bytes is None


def test_cli_explicit_scratch_and_binary_with_spaces(lab):
    lab.install_base()
    stage = lab.root / "scratch staging"
    transfer = lab.root / "scratch cache"
    binary = lab.root / "portable CLI" / BINARY.name
    for directory in (stage, transfer, binary.parent):
        directory.mkdir()
    shutil.copy2(BINARY, binary)
    with lab.serve() as srv:
        run = subprocess.run(
            lab.command("--staging-dir", str(stage), "--cache-dir", str(transfer),
                        "--no-fallback", binary=binary),
            cwd=ROOT, capture_output=True, timeout=12,
        )
    assert run.returncode == 0, run.stderr
    info = json.loads(run.stdout)
    assert info["selected_path"] == "patch" and info["apply_calls"] == 1
    assert sha(lab.out) == sha(lab.target) and srv.wire_bytes == lab.D
    assert not any(stage.iterdir()) and not any(transfer.iterdir())


@pytest.mark.parametrize("option", ["staging_dir", "hf_download_cache_dir"])
def test_no_scratch_inside_managed_cache(lab, invocations, option):
    lab.seed_hub(lab.base)
    before = tree(lab.cache)
    with lab.serve() as srv, pytest.raises(fetch.FetchError):
        lab.run(**{option: lab.cache / "bad-scratch"})
    assert tree(lab.cache) == before
    assert srv.requests == 0 and not invocations and not lab.out.exists()


@pytest.mark.parametrize("option", ["staging_dir", "hf_download_cache_dir"])
def test_cross_volume_rename_rejected_before_transfer(lab, invocations, monkeypatch, option):
    """Simulate a volume boundary without touching a second real drive."""
    lab.install_base()
    scratch = lab.root / "other-volume"
    original = os.replace

    def cross_volume(src, dst, *args, **kwargs):
        if Path(src).is_relative_to(scratch) and Path(dst).is_relative_to(lab.out.parent):
            raise OSError(errno.EXDEV, "simulated cross-volume rename")
        return original(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", cross_volume)
    with lab.serve() as srv, pytest.raises(fetch.FetchError) as exc:
        lab.run(**{option: scratch})
    assert exc.value.result.error.endswith("_device_mismatch")
    assert not any(scratch.iterdir())
    assert srv.requests == 0 and not invocations and not lab.out.exists()


@pytest.mark.parametrize("mutation", [None, "new-mtime", "preserved-mtime"])
def test_warm_base_reuse_only_if_unchanged(lab, invocations, mutation):
    local = lab.install_base()
    warm = hf_cache_probe.DigestCache()
    assert warm.digest(local) == sha(lab.base)
    if mutation:
        stat = local.stat()
        data = bytearray(local.read_bytes())
        data[-1] ^= 1
        local.write_bytes(data)
        delta = 0 if mutation == "preserved-mtime" else 2_000_000_000
        os.utime(local, ns=(stat.st_atime_ns, stat.st_mtime_ns + delta))
        assert local.stat().st_mtime_ns == stat.st_mtime_ns + delta
    with lab.serve() as srv:
        result = lab.run(base_digest_cache=warm)
    if mutation:
        lab.check_success(result, srv, "full", lab.F)
        assert not result.base_digest_reused and not invocations
    else:
        lab.check_success(result, srv, "patch", lab.D)
        assert result.base_digest_reused and len(invocations) == 1



def test_neg_control_read_only_native_matrix():
    """Optional Win11 A-E pass on the roadmap's local 14.7 MB assets.

    Set GGUF_DELTA_NEG_CONTROL to the read-only folder containing the two
    neg_*.gguf files and GGUF_DELTA_BIN to the release CLI if not at the
    platform default. These are uncorrelated synthetic weights from the
    frozen benchmark dataset, not a trained model or live Hub benchmark.
    """
    configured = os.getenv("GGUF_DELTA_NEG_CONTROL")
    if not configured:
        pytest.skip("set GGUF_DELTA_NEG_CONTROL to verify the on-disk negative control")
    data_dir = Path(configured).resolve(strict=True)
    base, target = (data_dir / name for name in ("neg_base.gguf", "neg_target.gguf"))
    expected = (
        "eb8e38fba452b023841d7da955699c515e5108f467faab1aae197fa9ff914a44",
        "5d08088744e5a0d3e716fdad7856fb97e90dd9c8ffade4673327cfe187b3b713",
    )
    assert (sha(base), sha(target)) == expected
    scratch = ROOT / ".work" / "tmp" if os.name == "nt" else ROOT
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix=".qa-neg-control-") as td:
        work = Path(td)
        patch = work / "neg.gdelta"
        subprocess.run(
            [BINARY, "diff", base, target, "-o", patch, "-j", "2", "--guard", "strict", "--json"],
            capture_output=True, check=True, timeout=10,
            env=dict(os.environ, TMPDIR=td, TEMP=td, TMP=td),
        )
        m = create_manifest(
            base_file=base, target_file=target, patch_file=patch,
            base_repo=REPO, base_commit=COMMIT, target_repo=REPO, target_commit=COMMIT,
            gguf_delta_bin=BINARY, timeout=5,
        )
        wrong = work / "wrong.gguf"
        shutil.copyfile(base, wrong)
        with wrong.open("r+b") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
            f.seek(-1, os.SEEK_END)
            f.write(bytes([last[0] ^ 1]))
        fsize, dsize = target.stat().st_size, patch.stat().st_size
        routes = {PATCH: patch, TARGET: target}
        cases = (
            ("A", (base,), True, None, "full", fsize, 0),
            ("B", (base,), False, None, "patch", dsize, 0),
            ("C-missing", (), False, None, "full", fsize, 0),
            ("C-wrong", (wrong,), False, None, "full", fsize, 0),
            ("D", (base,), False, "corrupt", "cached", 0, 0),
            ("E-flip", (base,), False, "corrupt", "full", fsize + dsize, dsize),
            ("E-drop", (base,), False, "truncate", "full", fsize + dsize // 2, dsize // 2),
        )
        for name, roots, force_full, fault, mode, body, wasted in cases:
            dest = work / name
            dest.mkdir()
            out = dest / "neg_target.gguf"
            if name == "D":
                shutil.copyfile(target, out)
            before = out.stat() if out.exists() else None
            with LocalHTTPFixture(routes, faults={PATCH: fault} if fault else {}, timeout_s=3) as srv:
                m["target"]["fallback_url"] = srv.url(TARGET)
                m["patches"][0]["patch"]["url"] = srv.url(PATCH)
                result = fetch.fetch_gguf(
                    m, out, fetch.FetchConfig(
                        base_dirs=roots, gguf_delta_bin=BINARY, threads=2, timeout_s=3,
                        safety_margin_bytes=0, force_full=force_full,
                    )
                )
            assert result.selected_path == mode and result.verified, name
            assert result.target_sha256 == sha(out) == expected[1], name
            assert result.wire_bytes == srv.wire_bytes == body, name
            assert result.wasted_bytes == wasted, name
            assert result.apply_calls == (mode == "patch"), name
            assert srv.requests == (0 if name == "D" else 2 if fault else 1), name
            assert {p.name for p in dest.iterdir()} == {out.name, f".{out.name}.lock"}
            if before is not None:
                assert os.path.samestat(before, out.stat()), name
    assert (sha(base), sha(target)) == expected


def test_hub_shared_blob_exact_bytes_and_containment(lab):
    """HF 2.7 shards are discovery hints; hash bytes and protect the sibling store."""
    model = lab.cache / "models--qa--shared"
    snap = model / "snapshots" / COMMIT / "candidate.gguf"
    local = model / "blobs" / sha(lab.base)
    name = "b5" * 32  # Xet locator intentionally not equal to the file's SHA-256.
    shared = lab.cache / "blobs" / name[:2] / name
    for directory in (snap.parent, local.parent, shared.parent):
        directory.mkdir(parents=True)
    record = lab.manifest["patches"][0]["base"]
    shared.write_bytes(b"x" * record["size_bytes"])
    assert hf_cache_probe.find_match([record], hf_cache_dirs=(lab.cache,)) is None
    shutil.copyfile(lab.base, shared)
    for directory in (lab.root, lab.cache, shared.parent.parent):
        hit = hf_cache_probe.find_match([record], hf_cache_dirs=(directory,))
        assert hit and hit.source == "hf" and hit.path == shared
    # On systems permitting symlinks, exercise snapshot -> repo blob -> shard.
    try:
        local.symlink_to(os.path.relpath(shared, local.parent))
        snap.symlink_to(os.path.relpath(local, snap.parent))
    except OSError as exc:
        if os.name != "nt" or getattr(exc, "winerror", None) != 1314:
            raise
        shutil.copyfile(shared, snap)
    hit = hf_cache_probe.find_match([record], hf_cache_dirs=(model / "snapshots",))
    assert hit and hit.path == snap.resolve(strict=True)
    before = tree(lab.cache)
    with lab.serve() as server:
        for root in (model, model / "blobs", model / "snapshots"):
            cfg = fetch.FetchConfig(hf_cache_dirs=(root,), gguf_delta_bin=BINARY, timeout_s=3)
            with pytest.raises(fetch.FetchError) as exc:
                fetch.fetch_gguf(lab.manifest, shared.parent / "unsafe.gguf", cfg)
            assert exc.value.result.error == "read_only_cache_path"
        assert server.requests == 0
    assert tree(lab.cache) == before

