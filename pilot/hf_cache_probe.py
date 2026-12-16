"""Read-only GGUF discovery. A path, snapshot, blob name or ETag is never an identity.

Only inspect caller-selected locations. Ignore broken links, special files and
snapshot links escaping their model and Hub shared blobs. A warm digest is an opt-in,
in-memory optimisation for immutable local files, never an on-disk sidecar.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from time import monotonic


def _identity(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns


def _path_identity(path, flags):
    if os.name != "nt":
        return _identity(path.lstat())

    # Windows path stat may return creation time as st_ctime, while fstat
    # uses true change time (e.g. CPython 3.14). Reopen the path while the
    # original handle is still open and compare two full handle identities.
    if not stat.S_ISREG(path.lstat().st_mode):
        raise OSError("candidate path no longer refers to a regular file")
    with os.fdopen(os.open(path, flags), "rb") as check:
        return _identity(os.fstat(check.fileno()))


def _check(deadline):
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError("cache probe deadline exceeded")


def _digest(path: Path, deadline=None, expected_size=None, memo=None):
    """Hash an open regular file; reject replacement or mutation during a read."""
    _check(deadline)
    flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(os.open(path, flags), "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or (expected_size is not None and st.st_size != expected_size):
            raise OSError("not a regular file of the expected length")
        identity = _identity(st)
        if os.name == "nt" and not st.st_ino:
            raise OSError("cannot verify Windows file identity on this filesystem")
        cached = memo.get(path) if memo is not None else None
        reused = bool(cached and cached[0] == identity)
        if reused:
            value = cached[1]
        else:
            h = hashlib.sha256()
            while block := f.read(2**20):
                _check(deadline)
                h.update(block)
            value = h.hexdigest()
        if _path_identity(path, flags) != identity or _identity(os.fstat(f.fileno())) != identity:
            raise OSError("candidate changed while being hashed")
        if memo is not None:
            memo[path] = identity, value
        return value, reused


def sha256_file(path, *, deadline=None, expected_size=None):
    return _digest(Path(path), deadline, expected_size)[0]


class DigestCache:
    """Optional, process-local warm *base* cache. Never used to verify outputs."""

    def __init__(self):
        self._memo = {}

    def digest(self, path, *, deadline=None):
        return _digest(Path(path).resolve(strict=True), deadline, memo=self._memo)[0]

    def for_search(self, target_digest):
        """Copy only non-target digests. Target hits must always be freshly verified."""
        search = DigestCache()
        search._memo = {p: item for p, item in self._memo.items() if item[1] != target_digest}
        return search

    def remember_base(self, search, path):
        """Return whether this exact base identity was warm before the whole search."""
        entry = search._memo[path]
        was_warm = self._memo.get(path) == entry
        self._memo[path] = entry
        return was_warm


@dataclass(frozen=True)
class Match:
    path: Path
    index: int
    source: str
    reused_digest: bool


def _real_dir(path):
    """Do not descend into implicit directory links (including NTFS junctions)."""
    try:
        st = path.lstat()
        reparse = (getattr(st, "st_file_attributes", 0)
                   & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))
        return stat.S_ISDIR(st.st_mode) and not reparse
    except OSError:
        return False


def _shared_payload(p, store):
    """Recognize 2.7's shared Xet layout; names do NOT establish identity."""
    if store is None or not p.is_relative_to(store):
        return False
    parts = p.relative_to(store).parts
    return (len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[1]) is not None
            and parts[0] == parts[1][:2])


def adjacent_shared_stores(cache_dirs):
    """Inferred sibling stores for write protection, even before first use."""
    for directory in cache_dirs:
        root = Path(directory).expanduser().resolve()
        if root.name in ("blobs", "snapshots"):
            root = root.parent
        if root.name.startswith("models--"):
            yield root.parent / "blobs"


def _model_locations(model, subtree=None):
    # A per-repo blob may itself link to a shared Xet blob. Narrow the
    # exception to the adjacent Hub store, not the whole parent directory.
    shared = model.parent / "blobs"
    if not _real_dir(shared):
        shared = None
    dirs = tuple(model / name for name in ("blobs", "snapshots") if _real_dir(model / name))
    for start in dirs:
        if subtree is None or start == subtree:
            yield start, dirs, shared, "hf"


def _locations(base_dirs, hf_cache_dirs):
    """Yield (start, trusted roots, optional shared store, source)."""
    for directory in base_dirs:
        try:
            root = Path(directory).resolve(strict=True)
            yield root, (root,), None, "local"
        except (OSError, RuntimeError):
            continue
    for directory in hf_cache_dirs:
        try:
            root = Path(directory).resolve(strict=True)
            if root.name.startswith("models--"):
                yield from _model_locations(root)
            elif root.name in ("blobs", "snapshots") and root.parent.name.startswith("models--"):
                yield from _model_locations(root.parent, subtree=root)
            elif root.name == "blobs":
                yield root, (), root, "hf"
            elif root.name == "snapshots":
                yield root, (root,), None, "hf"
            else:
                # Accept either HF_HOME (with its hub child) or HF_HUB_CACHE.
                for hub in (root, root / "hub"):
                    if not _real_dir(hub):
                        continue
                    shared = hub / "blobs"
                    if _real_dir(shared):
                        yield shared, (), shared, "hf"
                    for model in sorted(hub.glob("models--*")):
                        if _real_dir(model):
                            yield from _model_locations(model)
        except (OSError, RuntimeError):
            continue


def _files(root, deadline, shared_only=False):
    if root.is_file():
        yield root
        return
    if shared_only:
        # Regular blobs only; never examine .refs metadata for identities.
        try:
            for prefix in sorted(root.iterdir()):
                _check(deadline)
                if re.fullmatch(r"[0-9a-f]{2}", prefix.name) and _real_dir(prefix):
                    try:
                        for path in prefix.iterdir():
                            _check(deadline)
                            if _shared_payload(path, root) and not path.is_symlink():
                                yield path
                    except TimeoutError:
                        raise
                    except OSError:
                        continue
        except TimeoutError:
            raise
        except OSError:
            return
        return
    for here, dirs, names in os.walk(root, followlinks=False):
        _check(deadline)
        dirs[:] = sorted(d for d in dirs if not (d.startswith(".") and ".stage-" in d)
                        and _real_dir(Path(here) / d))
        for name in sorted(names):
            if name.endswith((".lock", ".incomplete")):
                continue
            yield Path(here) / name


def find_match(records, *, base_dirs=(), hf_cache_dirs=(), digest_cache=None,
               exclude=(), deadline=None) -> Match | None:
    """Find a verified candidate for any record (with size_bytes and sha256).

    Read each physical file at most once per search, including hardlinks and
    symlinked snapshots. Wrong-size files are never opened for hashing.
    """
    wanted = {}
    for i, record in enumerate(records):
        wanted.setdefault(record["size_bytes"], {})[record["sha256"].lower()] = i
    if not wanted:
        return None
    memo = None if digest_cache is None else digest_cache._memo
    excluded = set(exclude)
    seen = set()
    for root, boundaries, shared, source in _locations(base_dirs, hf_cache_dirs):
        for path in _files(root, deadline, shared_only=(root == shared)):
            _check(deadline)
            try:
                p = path.resolve(strict=True)
                if p in excluded or not (any(p.is_relative_to(b) for b in boundaries)
                                         or _shared_payload(p, shared)):
                    continue
                s = p.stat()
                if not stat.S_ISREG(s.st_mode) or s.st_size not in wanted or _identity(s) in seen:
                    continue
                digest, reused = _digest(p, deadline, s.st_size, memo)
                seen.add(_identity(s))
                index = wanted[s.st_size].get(digest)
                if index is not None:
                    return Match(p, index, source, reused)
            except TimeoutError:
                raise
            except (OSError, RuntimeError):
                continue
    return None
