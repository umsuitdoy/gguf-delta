"""Option A: validate or create a pinned, one-hop GGUF sidecar manifest.

Only resolve_hf_commit() on an unpinned ref can contact the Hub. See
docs/SIDECAR_MANIFEST.md for trust assumptions and publisher workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN = (
    _ROOT / "bin" / "gguf-delta.exe" if os.name == "nt"
    else _ROOT / "target" / "release" / "gguf-delta"
)
_HEADER = {"schema_version": 1, "codec": "gguf-delta", "wire_format": "GDL2-v2"}
_MAX_JSON = 1024 * 1024
_HEX40 = re.compile(r"[A-Fa-f0-9]{40}")
_HEX64 = re.compile(r"[A-Fa-f0-9]{64}")
_REPO_PART = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,94}[A-Za-z0-9_])?")
_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)", re.I)


class ManifestError(ValueError):
    """An invalid manifest, source identity, revision or codec result."""


def _require(ok, message):
    if not ok:
        raise ManifestError(message)


def _timeout(value):
    _require(type(value) in (int, float) and 0 < value <= 86400 and math.isfinite(value),
             "timeout must be positive and at most 86400 seconds")
    return float(value)


def _hex(value, pattern, field):
    _require(isinstance(value, str) and pattern.fullmatch(value), f"invalid {field}")
    return value.lower()


def _repo(value):
    _require(isinstance(value, str) and value.count("/") == 1
             and all(_REPO_PART.fullmatch(p) for p in value.split("/"))
             and ".." not in value and "--" not in value and not value.endswith(".git"),
             "repo must be an owner/name Hub repository")
    return value


def resolve_hf_commit(repo_id, revision, timeout=30) -> str:
    """Pin a publisher-selected Hub ref; never resolve branches while validating a manifest."""
    _repo(repo_id)
    timeout = _timeout(timeout)
    _require(isinstance(revision, str) and 0 < len(revision) <= 512
             and all(re.fullmatch(r"[A-Za-z0-9_+.-]+", p) for p in revision.split("/"))
             and ".." not in revision and "." not in revision.split("/"), "invalid Hub revision")
    if _HEX40.fullmatch(revision):
        return revision.lower()
    try:
        from huggingface_hub import HfApi

        sha = HfApi().model_info(repo_id, revision=revision, timeout=timeout).sha
    except Exception as exc:
        raise ManifestError(f"Hub revision lookup failed ({type(exc).__name__})") from exc
    return _hex(sha, _HEX40, "Hub commit")


def _path(value, suffix):
    _require(isinstance(value, str) and 0 < len(value) <= 1024
             and value.lower().endswith(suffix), f"expected a relative {suffix} path")
    for p in value.split("/"):
        _require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,254}", p)
                 and not p.endswith(".") and not _DEVICE.match(p), "unsafe repository path")
    return value


def validate_url(url) -> str:
    """Check syntax, not endpoint trust. HTTP is reserved for literal loopback fixtures."""
    _require(isinstance(url, str) and len(url) <= 4096
             and re.fullmatch(r"[!-~]+", url) and not any(c in url for c in "\\#"),
             "invalid direct URL")
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError as exc:
        raise ManifestError("malformed direct URL") from exc
    _require(host and parts.username is None and "%" not in host
             and not parts.netloc.endswith(":") and port != 0, "invalid direct URL authority")
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
        _require(len(host) <= 253 and all(
            re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
            for label in host.split(".")
        ), "invalid direct URL host")
    _require(parts.scheme == "https" or (parts.scheme == "http" and loopback),
             "direct URLs require HTTPS, except for literal loopback HTTP fixtures")
    return url


def _keys(obj, name, required, optional=()):
    _require(type(obj) is dict, f"{name} must be an object")
    missing = set(required).difference(obj)
    _require(not missing, f"{name} missing: {', '.join(sorted(missing))}")
    _require(not obj.keys() - set(required) - set(optional), f"unexpected field in {name}")


def _artifact(item, role):
    required = {"path", "size_bytes", "sha256"}
    optional = set()
    if role == "patch":
        optional = {"repo", "commit", "url"}
    else:
        required.update(("repo", "commit"))
        if role == "target":
            optional.add("fallback_url")
    _keys(item, role, required, optional)
    out = item.copy()
    _require(("repo" in out) == ("commit" in out), "patch repo and commit must occur together")
    if "repo" in out:
        _repo(out["repo"])
        out["commit"] = _hex(out["commit"], _HEX40, f"{role}.commit (expected 40 hex digits)")
    _path(out["path"], ".gdelta" if role == "patch" else ".gguf")
    size = out["size_bytes"]
    _require(type(size) is int and 0 < size < 2**63, f"invalid {role}.size_bytes")
    out["sha256"] = _hex(out["sha256"], _HEX64, f"{role}.sha256 (expected 64 hex digits)")
    for field in ("url", "fallback_url"):
        if field in out:
            validate_url(out[field])
    return out


def validate_manifest(data) -> dict:
    """Return a new, normalized manifest. Does not authenticate or download any file."""
    _keys(data, "manifest", {*_HEADER, "target", "patches"})
    for key, expected in _HEADER.items():
        _require(type(data[key]) is type(expected) and data[key] == expected, f"invalid {key}")
    target = _artifact(data["target"], "target")
    entries = data["patches"]
    _require(type(entries) is list and 1 <= len(entries) <= 256, "expected 1..256 patches")
    seen = set()
    pins = {}

    def pin(obj):
        location = (obj.get("repo", target["repo"]), obj.get("commit", target["commit"]), obj["path"])
        identity = (obj["size_bytes"], obj["sha256"])
        _require(pins.setdefault(location, identity) == identity, "conflicting identities at one pinned path")

    pin(target)
    patches = []
    for entry in entries:
        _keys(entry, "patches[]", {"base", "patch"})
        base = _artifact(entry["base"], "base")
        patch = _artifact(entry["patch"], "patch")
        _require(base["sha256"] not in seen, "duplicate base sha256")
        seen.add(base["sha256"])
        pin(base)
        pin(patch)
        patches.append({"base": base, "patch": patch})
    result = {**_HEADER, "target": target, "patches": patches}
    _require(len(json.dumps(result, indent=2)) + 1 <= _MAX_JSON, "manifest exceeds 1 MiB")
    return result


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        _require(key not in obj, "duplicate JSON member")
        obj[key] = value
    return obj


def _parse(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except ManifestError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ManifestError("invalid UTF-8 JSON") from exc


def load_manifest(path_or_dict) -> dict:
    """Read bounded UTF-8 JSON from a local file, or validate a dictionary directly."""
    if isinstance(path_or_dict, dict):
        return validate_manifest(path_or_dict)
    if not isinstance(path_or_dict, (str, os.PathLike)):
        raise ManifestError("expected a manifest path or dictionary")
    try:
        path = Path(path_or_dict)
        _require(path.is_file(), "manifest must be a regular file")
        with path.open("rb") as f:
            raw = f.read(_MAX_JSON + 1)
    except ManifestError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise ManifestError(f"cannot read manifest: {exc}") from exc
    _require(len(raw) <= _MAX_JSON, "manifest exceeds 1 MiB")
    return validate_manifest(_parse(raw))


def _identity(path):
    _require(path.is_file(), f"expected a regular file: {path}")
    with path.open("rb") as f:
        st = os.fstat(f.fileno())
        _require(stat.S_ISREG(st.st_mode) and st.st_size > 0, f"empty or invalid file: {path}")
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"size_bytes": st.st_size, "sha256": digest}, st


def _codec(binary, command, timeout, *args):
    # The trusted native CLI is a single process (worker threads, no subprocesses).
    try:
        cp = subprocess.run([str(binary), command, *args, "--json"], capture_output=True,
                            check=False, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        raise ManifestError(f"gguf-delta {command} timed out") from exc
    _require(cp.returncode == 0, f"gguf-delta {command} failed (exit {cp.returncode})")
    report = _parse(cp.stdout)
    _require(type(report) is dict and report.get("ok") is True and report.get("command") == command,
             f"invalid gguf-delta {command} result")
    return report


def _check_patch(binary, files, identities, timeout, verify_payload):
    base, target, patch = identities
    info = _codec(binary, "inspect", timeout, files[2])
    kind = info.get("kind")
    _require(type(kind) is int and kind in (0, 1, 2), "unexpected inspect kind")
    expected = {"patch_bytes": patch["size_bytes"], "target_bytes": target["size_bytes"]}
    if kind == 2:  # v2 bare Zstd escape has no embedded base or target digest.
        expected.update(base_bytes=0, base_sha256=None, target_sha256=None)
    else:
        expected.update(base_bytes=base["size_bytes"], base_sha256=base["sha256"],
                        target_sha256=target["sha256"])
    for key, value in expected.items():
        _require(key in info and type(info[key]) is type(value) and info[key] == value,
                 f"inspect mismatch: {key}")
    if verify_payload or kind == 2:
        result = _codec(binary, "verify", timeout, files[0], files[2], "-j", "1",
                        "--expected-target-sha256", target["sha256"],
                        "--max-output-bytes", str(target["size_bytes"]))
        _require(result.get("target_verified") is True and result.get("target_sha256") == target["sha256"]
                 and result.get("target_bytes") == target["size_bytes"]
                 and (kind == 2 or result.get("base_verified") is True), "payload verification failed")


def create_manifest(*, target_file, base_file, patch_file, target_repo, target_commit,
                    base_repo, base_commit, target_path=None, base_path=None, patch_path=None,
                    patch_repo=None, patch_commit=None, fallback_url=None, patch_url=None,
                    gguf_delta_bin=DEFAULT_BIN, timeout=30, verify_payload=True) -> dict:
    """Create one edge from immutable local files. timeout is per native command.

    Skip the extra verify pass only when the caller has already verified a
    reconstruction from those same files. Bare frames always require verify.
    """
    timeout = _timeout(timeout)
    _require(type(verify_payload) is bool, "verify_payload must be a boolean")
    try:
        files = [Path(p).absolute() for p in (base_file, target_file, patch_file)]
        base, target, patch = [
            {"path": file.name if path is None else path}
            for file, path in zip(files, (base_path, target_path, patch_path))
        ]
        base.update(repo=base_repo, commit=base_commit)
        target.update(repo=target_repo, commit=target_commit)
        for obj, key, value in ((target, "fallback_url", fallback_url), (patch, "url", patch_url),
                                (patch, "repo", patch_repo), (patch, "commit", patch_commit)):
            if value is not None:
                obj[key] = value
        snapshots = []
        for obj, file in zip((base, target, patch), files):
            identity, snapshot = _identity(file)
            obj.update(identity)
            snapshots.append(snapshot)
        data = validate_manifest({**_HEADER, "target": target, "patches": [{"base": base, "patch": patch}]})
        _check_patch(Path(gguf_delta_bin).absolute(), files, (base, target, patch), timeout, verify_payload)
        for file, before in zip(files, snapshots):
            # Compare handle stats on both sides. On Windows path.stat() may
            # use birthtime for st_ctime while fstat reports metadata change time.
            _require(file.is_file(), f"input replaced by a non-file: {file}")
            with file.open("rb") as f:
                after = os.fstat(f.fileno())
            _require(os.path.samestat(before, after) and before.st_size == after.st_size
                     and before.st_mtime_ns == after.st_mtime_ns and before.st_ctime_ns == after.st_ctime_ns,
                     f"input changed during manifest creation: {file}")
        return data
    except ManifestError:
        raise
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        raise ManifestError(f"cannot create manifest: {exc}") from exc


def _publish(path, text):
    # Atomically create only a new file; never clobber a model or previous manifest.
    stage = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                        dir=path.parent, delete=False)
    try:
        with stage:
            stage.write(text)
            stage.flush()
            os.fsync(stage.fileno())
        os.link(stage.name, path)
    finally:
        Path(stage.name).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    validate = cmds.add_parser("validate", help="check schema and pins offline")
    validate.add_argument("manifest")
    create = cmds.add_parser("create", help="verify local files, emit one pinned edge")
    for role in ("base", "target", "patch"):
        create.add_argument(f"--{role}-file", f"--{role}", required=True, type=Path)
        create.add_argument(f"--{role}-path", help="relative Hub path (default: local basename)")
        for key in ("repo", "commit"):
            create.add_argument(f"--{role}-{key}", required=role != "patch")
    create.add_argument("--fallback-url")
    create.add_argument("--patch-url")
    create.add_argument("--gguf-delta-bin", type=Path, default=DEFAULT_BIN)
    create.add_argument("--timeout", type=float, default=30, help="seconds per native subprocess")
    create.add_argument("-o", "--output", type=Path, help="new file, default stdout")
    args = vars(parser.parse_args(argv))
    try:
        if args.pop("command") == "validate":
            data = load_manifest(args["manifest"])
            print(f"valid: {data['target']['sha256']} ({len(data['patches'])} candidate(s))")
        else:
            output = args.pop("output")
            text = json.dumps(create_manifest(**args), indent=2) + "\n"
            if output is None:
                sys.stdout.write(text)
            else:
                _publish(output, text)
    except (ManifestError, OSError) as exc:
        print(f"manifest: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
