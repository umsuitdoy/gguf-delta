"""Offline schema, identity and publisher tests using the frozen v0.3.1 CLI."""
import _thread
import copy
import hashlib
import json
from pathlib import Path
import random
import signal
import struct
import subprocess
import sys
import tempfile
import threading

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pilot import manifest as m


@pytest.fixture(autouse=True)
def deadline():
    """Guard the full test on Windows and POSIX; child commands also have timeouts."""
    if not hasattr(signal, "setitimer"):
        timer = threading.Timer(20.0, _thread.interrupt_main)
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
            timer.join(timeout=1)
        return

    def expired(*_):
        pytest.fail("manifest test exceeded 20 seconds")

    previous = signal.signal(signal.SIGALRM, expired)
    old_timer = signal.setitimer(signal.ITIMER_REAL, 20.0)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        signal.setitimer(signal.ITIMER_REAL, *old_timer)


@pytest.fixture
def folder():
    # Match the Windows workspace roadmap; never use the system drive for fixtures.
    temp_root = ROOT / ".work" / "tmp" if sys.platform == "win32" else ROOT
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp_root, prefix=".manifest-test-") as temp:
        yield Path(temp)


@pytest.fixture
def manifest():
    return {
        "schema_version": 1, "codec": "gguf-delta", "wire_format": "GDL2-v2",
        "target": {"repo": "publisher/model", "commit": "a" * 40,
                   "path": "quants/Q6_K.gguf", "size_bytes": 500, "sha256": "b" * 64},
        "patches": [{
            "base": {"repo": "publisher/model", "commit": "a" * 40,
                     "path": "Q4_K_M.gguf", "size_bytes": 350, "sha256": "c" * 64},
            "patch": {"path": "delta/4-to-6.gdelta", "size_bytes": 151, "sha256": "d" * 64},
        }],
    }


def test_documented_schema_example_is_valid():
    spec = (ROOT / "docs" / "SIDECAR_MANIFEST.md").read_text(encoding="utf-8")
    example = json.loads(spec.split("~~~json", 1)[1].split("~~~", 1)[0])
    assert m.load_manifest(example) == example


def test_multi_base_snapshot_and_optional_locators(manifest, folder):
    second = copy.deepcopy(manifest["patches"][0])
    second["base"].update(commit="E" * 40, path="Q5.gguf", sha256="F" * 64)
    second["patch"].update(repo="alt/sidecar", commit="3" * 40,
                           url="https://mirror.example/edge?download=1",
                           sha256="8" * 64, path="5-to-6.gdelta")
    manifest["patches"].append(second)
    manifest["target"]["fallback_url"] = "http://127.0.0.1:8888/target"
    path = folder / "model.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    actual = m.load_manifest(path)
    assert actual == m.load_manifest(manifest) == m.validate_manifest(manifest)
    assert actual["patches"][1]["base"]["commit"] == "e" * 40
    assert actual["patches"][1]["base"]["sha256"] == "f" * 64
    assert actual["patches"][0] == manifest["patches"][0]
    assert "repo" not in actual["patches"][0]["patch"]
    actual["target"].clear()
    actual["patches"][0]["base"].clear()
    assert manifest["target"] and manifest["patches"][0]["base"]
    assert second["base"]["sha256"] == "F" * 64


@pytest.mark.parametrize(("key", "value"), [
    ("schema_version", True), ("schema_version", 1.0), ("schema_version", 2),
    ("codec", "llama.cpp"), ("wire_format", "GDL2"), ("patches", []),
    ("patches", {}), ("patches", [None]), ("patches", [{"patch": {}}]),
    ("extra", 0), ("target", None), ("target", "user/model"),
])
def test_strict_object_shape(manifest, key, value):
    manifest[key] = value
    with pytest.raises(m.ManifestError):
        m.validate_manifest(manifest)


@pytest.mark.parametrize(("key", "value"), [
    ("commit", "main"), ("commit", "refs/tags/v1"), ("commit", "A" * 39),
    ("commit", "A" * 41), ("commit", "☃" * 40), ("commit", "f" * 40 + "\n"),
    ("sha256", "a" * 63), ("sha256", "x" * 64), ("sha256", "1" * 65),
    ("sha256", 1234), ("sha256", None), ("sha256", "sha256:" + "a" * 64),
    ("size_bytes", -1), ("size_bytes", 0), ("size_bytes", True),
    ("size_bytes", 400.0), ("size_bytes", "42"), ("size_bytes", 2**63),
    ("repo", "no-owner"), ("repo", "models/name/other"), ("repo", "a/../b"),
    ("repo", "-name/repo"), ("repo", "a\b/c"), ("repo", "org/repo.git"),
    ("repo", "org/bad--id"), ("repo", "org/bad..id"), ("repo", None),
    ("base_model", "user/model"), ("revision", "main"), ("patches", []),
])
def test_all_artifact_identities(manifest, key, value):
    for role in ("base", "target", "patch"):
        data = copy.deepcopy(manifest)
        item = data["target"] if role == "target" else data["patches"][0][role]
        if role == "patch":
            item.update(repo="org/deltas", commit="a" * 40)
        item[key] = value
        with pytest.raises(m.ManifestError):
            m.validate_manifest(data)


@pytest.mark.parametrize("path", [
    "", "/etc/passwd.gguf", "C:/x.gguf", r"C:\x.gguf", r"\\server\share\file.gguf",
    r"dir\..\x.gguf", "..", "../a.gguf", "x/../b.gguf", "./a.gguf", "dir/./file.gguf",
    "a//b.gguf", "x/%2e%2e/file.gguf", "a%2fb.gguf", "file.gguf:ads", "x\0.gguf",
    "a\u202e.gguf", "a/CON.gguf", "LPT1/a.gguf", "x./f.gguf", "a.gguf?token=t",
    "not-a-base.gdelta", "a.gguf/", "-name.gguf", None,
])
def test_path_attacks(manifest, path):
    manifest["patches"][0]["base"]["path"] = path
    with pytest.raises(m.ManifestError):
        m.load_manifest(manifest)


@pytest.mark.parametrize("url", [
    "http://host.example/file", "http://localhost/file", "http://127.0.0.1.example/file",
    "http://127.0.0.1@example.org/p", "https://name:secret@host.example/p",
    "http://[::1]extra/p", "https://bad:70000/p", "https://bad:0/p", "https://[", "https:///p",
    "file:///tmp/patch", "https://x.example/#fragment", "https://h.example/ \np",
    "https://h.example\\evil/p", None,
])
def test_url_policy(manifest, url):
    manifest["patches"][0]["patch"]["url"] = url
    with pytest.raises(m.ManifestError):
        m.validate_manifest(manifest)


@pytest.mark.parametrize("url", ["http://127.0.0.1/f", "http://[::1]:8000/f", "https://h.example/p"])
def test_supported_urls(url):
    assert m.validate_url(url) == url


def test_unpaired_patch_locator_and_chains(manifest):
    edge = manifest["patches"][0]
    for extra in ({"repo": "user/deltas"}, {"commit": "b" * 40},
                  {"path": "x.gguf"}, {"base": edge["base"]}):
        with pytest.raises(m.ManifestError):
            m.validate_manifest({**manifest, "patches": [{**edge, "patch": {**edge["patch"], **extra}}]})


def test_duplicate_base_and_ambiguous_pin(manifest):
    edge = copy.deepcopy(manifest["patches"][0])
    manifest["patches"].append(edge)
    edge["base"]["sha256"] = "C" * 64
    with pytest.raises(m.ManifestError, match="duplicate base"):
        m.validate_manifest(manifest)
    edge["base"]["sha256"] = "f" * 64
    with pytest.raises(m.ManifestError, match="conflicting identities"):
        m.validate_manifest(manifest)


@pytest.mark.parametrize("raw", [
    b'{"a":1,"a":2}', b'{"object":{"a":1,"\\u0061":2}}', b'{"bad":\xff}', b"{",
    b'{"x":NaN}', b" " * (1024 * 1024 + 1), b"[" * 4096 + b"]" * 4096,
])
def test_rejects_ambiguous_oversized_broken_json(folder, raw):
    path = folder / "model.json"
    path.write_bytes(raw)
    with pytest.raises(m.ManifestError):
        m.load_manifest(path)


def test_bad_input_types_or_missing_files(folder):
    for value in (None, True, [], folder, folder / "missing", "x\0y"):
        with pytest.raises(m.ManifestError):
            m.load_manifest(value)


def test_pin_resolution_only_when_needed(monkeypatch):
    class Hub:
        calls = []
        sha = "B" * 40

        def model_info(self, repo, *, revision, timeout):
            self.calls.append((repo, revision, timeout))
            return self

    monkeypatch.setattr("huggingface_hub.HfApi", Hub)
    assert m.resolve_hf_commit("a/b", "A" * 40) == "a" * 40
    assert not Hub.calls
    assert m.resolve_hf_commit("a/b", "refs/pr/42", timeout=2) == "b" * 40
    assert Hub.calls == [("a/b", "refs/pr/42", 2)]
    Hub.sha = "main"
    with pytest.raises(m.ManifestError, match="Hub commit"):
        m.resolve_hf_commit("a/b", "main", timeout=2)
    for timeout in [None, True, -1, 0, float("nan"), float("inf")]:
        with pytest.raises(m.ManifestError):
            m.resolve_hf_commit("a/b", "main", timeout=timeout)
    assert len(Hub.calls) == 2


def _cmd(*args, check=True):
    return subprocess.run(args, check=check, timeout=5, capture_output=True,
                          cwd=ROOT, stdin=subprocess.DEVNULL)


def _gguf(length, seed):
    name = b"test.weight"
    header = (struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + struct.pack("<Q", len(name)) + name
              + struct.pack("<IQIQ", 1, length // 4, 0, 0))
    return header + bytes(-len(header) % 32) + random.Random(seed).randbytes(length)


def _inputs(folder, bare=False):
    base, target, patch = (folder / name for name in ("base.gguf", "target.gguf", "delta.gdelta"))
    raw = _gguf(128 if bare else 20000, 1)
    base.write_bytes(raw)
    target.write_bytes(_gguf(128, 2) if bare else raw[:-1] + bytes([raw[-1] ^ 1]))
    report = json.loads(_cmd(m.DEFAULT_BIN, "diff", base, target, "-o", patch, "-j", "1", "--json").stdout)
    assert report["kind"] == (2 if bare else 0)
    return dict(base_file=base, target_file=target, patch_file=patch, target_repo="a/target",
                target_commit="A" * 40, base_repo="b/base", base_commit="B" * 40, timeout=4)


@pytest.mark.parametrize("bare", [False, True])
def test_create_real_codec(folder, bare):
    inputs = _inputs(folder, bare)
    data = m.create_manifest(**inputs, patch_repo="user/deltas", patch_commit="6" * 40,
                             patch_path="edges/edge.gdelta")
    assert data["patches"][0]["patch"]["path"] == "edges/edge.gdelta"
    for role in ("target", "base", "patch"):
        item = data["target"] if role == "target" else data["patches"][0][role]
        raw = inputs[role + "_file"].read_bytes()
        assert item["size_bytes"] == len(raw)
        assert item["sha256"] == hashlib.sha256(raw).hexdigest()
    path = inputs["target_file"]
    path.write_bytes(b"?" + path.read_bytes()[1:])
    with pytest.raises(m.ManifestError, match="verify failed" if bare else "inspect mismatch: target_sha256"):
        m.create_manifest(**inputs, verify_payload=False)


def test_whole_zstd_enveloped_kind_one(folder):
    inputs = _inputs(folder, bare=True)
    base, target = (inputs[key + "_file"].read_bytes() for key in ("base", "target"))
    envelope = struct.pack("<4sBBHQQ32s32s", b"GDL2", 2, 1, 0, len(base), len(target),
                           hashlib.sha256(base).digest(), hashlib.sha256(target).digest())
    patch = inputs["patch_file"]
    patch.write_bytes(envelope + patch.read_bytes())
    data = m.create_manifest(**inputs)
    assert data["target"]["sha256"] == hashlib.sha256(target).hexdigest()
    assert data["patches"][0]["patch"]["size_bytes"] == patch.stat().st_size


@pytest.mark.parametrize(("role", "message"), [
    ("base", "inspect mismatch: base_sha256"), ("patch", "inspect failed"),
])
def test_invalid_input_rejected(folder, role, message):
    inputs = _inputs(folder)
    file = inputs[role + "_file"]
    file.write_bytes(b"X" + file.read_bytes()[1:])
    with pytest.raises(m.ManifestError, match=message):
        m.create_manifest(**inputs)


def test_real_structurally_valid_but_wrong_payload(folder):
    inputs = _inputs(folder)
    base, target = (inputs[key + "_file"].read_bytes() for key in ("base", "target"))
    # One RAW record, a valid all-file envelope but wrong payload. inspect is
    # structural only; the CLI's separate verify pass must catch this.
    envelope = struct.pack("<4sBBHQQ32s32s", b"GDL2", 2, 0, 0, len(base), len(target),
                           hashlib.sha256(base).digest(), hashlib.sha256(target).digest())
    record = struct.pack("<BIIQQI", 1, len(target), len(target), 0, 0, 0)
    inputs["patch_file"].write_bytes(envelope + record + base)
    with pytest.raises(m.ManifestError, match="verify failed"):
        m.create_manifest(**inputs)


def test_timeout_normalized(folder, monkeypatch):
    inputs = _inputs(folder)

    def timeout(cmd, **kwargs):
        assert kwargs["timeout"] == 4
        raise subprocess.TimeoutExpired(cmd, 4)

    monkeypatch.setattr(m.subprocess, "run", timeout)
    with pytest.raises(m.ManifestError, match="inspect timed out"):
        m.create_manifest(**inputs)


def test_mutation_rejected(folder, monkeypatch):
    inputs = _inputs(folder)
    check = m._check_patch

    def mutate(*args):
        check(*args)
        inputs["patch_file"].write_bytes(b"new")

    monkeypatch.setattr(m, "_check_patch", mutate)
    with pytest.raises(m.ManifestError, match="input changed"):
        m.create_manifest(**inputs)


def test_cli_create_validate_no_clobber(folder):
    inputs = _inputs(folder)
    out = folder / "sidecar.manifest.json"
    cli = [sys.executable, "-m", "pilot.manifest"]
    create = [*cli, "create", "-o", out]
    for key, value in inputs.items():
        create.extend(["--" + key.replace("_", "-"), str(value)])
    _cmd(*create)
    assert m.load_manifest(out) == m.create_manifest(**inputs)
    original = out.read_bytes()
    assert _cmd(*cli, "validate", out).stdout.startswith(b"valid: ")
    before = set(folder.iterdir())
    assert _cmd(*create, check=False).returncode != 0
    assert set(folder.iterdir()) == before and out.read_bytes() == original
    out.write_text("{}", encoding="utf-8")
    invalid = _cmd(*cli, "validate", out, check=False)
    assert invalid.returncode != 0 and b"Traceback" not in invalid.stderr
