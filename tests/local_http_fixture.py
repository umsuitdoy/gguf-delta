"""Isolated loopback transport for the sidecar tests and *local* pilot ledger.

The counters are exact server-side HTTP body bytes accepted by the socket,
not HTTP headers, TCP/IP overhead, or an estimate of Hub/Xet usage. The rate
limit is per response in decimal Mbps. Only explicitly mapped objects exist;
the request path is never resolved as a local file name.
"""
from __future__ import annotations

import io
import math
import random
import socket
import struct
import threading
import time
from collections import Counter
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Mapping


def make_gguf_pair(directory: Path, *, rows: int = 256) -> tuple[Path, Path]:
    """Small deterministic GGUF v3 Q4_0 pair with sparse weight changes.

    One tensor, no model metadata. Valid for diff/apply, NOT an inference
    model, trained fine-tune or evidence for a real compression ratio.
    """
    if rows < 1:
        raise ValueError("rows must be positive")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    base, target = directory / "base.gguf", directory / "target.gguf"
    name = b"blk.0.attn_q.weight"
    width = 512
    header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name
    header += struct.pack("<IQQIQ", 2, width, rows, 2, 0)  # GGML_TYPE_Q4_0
    header += bytes(-len(header) % 32)
    rng = random.Random(0x47475546)
    with base.open("xb") as a, target.open("xb") as b:
        a.write(header)
        b.write(header)
        for i in range(rows * width // 32):
            block = struct.pack("<e", 0.125) + rng.randbytes(16)
            a.write(block)
            if i % 7 == 0:
                block = block[:-1] + bytes([block[-1] ^ 1])
            b.write(block)
    return base, target


class LocalHTTPFixture:
    """Serve paths or bytes from 127.0.0.1 on an OS-assigned port.

    faults maps routes to 'corrupt' (flip one bit at the midpoint) or
    'truncate' (close halfway through while advertising the full length).
    Streaming a Path uses bounded memory, even for multi-GB pilot inputs.
    """

    def __init__(
        self,
        routes: Mapping[str, Path | bytes],
        *,
        faults: Mapping[str, str] | None = None,
        mbps: float | None = None,
        timeout_s: float = 30,
    ):
        if not (math.isfinite(timeout_s) and timeout_s > 0):
            raise ValueError("timeout_s must be finite and positive")
        if mbps is not None and not (math.isfinite(mbps) and mbps > 0):
            raise ValueError("mbps must be finite and positive or None")
        self.timeout_s = timeout_s
        self.rate = None if mbps is None else mbps * 1_000_000 / 8
        self.routes = dict(routes)
        self.faults = dict(faults or {})
        if any(not route.startswith("/") for route in routes):
            raise ValueError("routes must start with /")
        for route, fault in self.faults.items():
            if route not in routes or fault not in ("corrupt", "truncate"):
                raise ValueError("unknown route or fault")
        self._requests = Counter()
        self._bytes = Counter()
        self._active = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()

    @property
    def requests(self) -> int:
        with self._lock:
            return sum(self._requests.values())

    @property
    def wire_bytes(self) -> int:
        with self._lock:
            return sum(self._bytes.values())

    def bytes_for(self, route: str) -> int:
        with self._lock:
            return self._bytes[route]

    def requests_for(self, route: str) -> int:
        with self._lock:
            return self._requests[route]

    def url(self, route: str) -> str:
        if route not in self.routes:
            raise KeyError(route)
        return f"http://127.0.0.1:{self._server.server_port}{route}"

    def __enter__(self):
        self._server = _LoopbackServer(("127.0.0.1", 0), _Handler)
        self._server.fixture = self
        self._server.daemon_threads = False  # server_close joins each worker
        self._server.timeout = 0.025
        self._thread = threading.Thread(target=self._serve, name="gguf-loopback")
        try:
            self._thread.start()
        except BaseException:
            self._server.server_close()
            raise
        return self

    def _serve(self):
        while not self._stop.is_set():
            self._server.handle_request()

    def __exit__(self, *exc):
        self._stop.set()
        try:
            self._thread.join(timeout=2)
        finally:
            # A peer could still be partway through its HTTP headers. Wake
            # reads and sends before server_close joins the worker threads.
            with self._lock:
                active = tuple(self._active)
            for sock in active:
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
            self._server.server_close()
        if self._thread.is_alive():
            raise TimeoutError("loopback listener did not stop")


class _LoopbackServer(ThreadingHTTPServer):
    def process_request(self, request, client_address):
        with self.fixture._lock:
            self.fixture._active.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        try:
            super().shutdown_request(request)
        finally:
            with self.fixture._lock:
                self.fixture._active.discard(request)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # no URL / request header logging

    def setup(self):
        self.fixture = self.server.fixture
        self.request.settimeout(min(3, self.fixture.timeout_s))
        super().setup()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        fixture = self.fixture
        with fixture._lock:
            fixture._requests[self.path] += 1
        obj = fixture.routes.get(self.path)
        if obj is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        source = io.BytesIO(obj) if isinstance(obj, bytes) else Path(obj).open("rb")
        with source:
            size = source.seek(0, io.SEEK_END)
            source.seek(0)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command == "HEAD":
                return
            try:
                self._stream(source, size)
            except (ConnectionError, TimeoutError):
                # Client cancelled its request or the response deadline expired.
                self.close_connection = True

    def _stream(self, source, size):
        fixture = self.fixture
        fault = fixture.faults.get(self.path)
        midpoint = size // 2
        limit = midpoint if fault == "truncate" else size
        start = time.monotonic()
        deadline = start + fixture.timeout_s
        chunk_size = 512 * 1024
        if fixture.rate:
            # Pace even a sub-chunk response, with bursts of at most 25 ms.
            chunk_size = min(chunk_size, max(1, int(fixture.rate / 40)))
        sent = 0
        while sent < limit and not fixture._stop.is_set():
            data = source.read(min(limit - sent, chunk_size))
            if not data:
                raise EOFError("local fixture source changed during the request")
            index = midpoint - sent
            if fault == "corrupt" and 0 <= index < len(data):
                data = data[:index] + bytes([data[index] ^ 1]) + data[index + 1:]
            if fixture.rate:
                due = start + (sent + len(data)) / fixture.rate
                if fixture._stop.wait(max(0, min(deadline, due) - time.monotonic())):
                    return
            remaining = memoryview(data)
            while remaining:
                left = deadline - time.monotonic()
                if left <= 0 or fixture._stop.is_set():
                    return
                self.connection.settimeout(min(3, left))
                count = self.connection.send(remaining)
                if not count:
                    return
                with fixture._lock:
                    fixture._bytes[self.path] += count
                sent += count
                remaining = remaining[count:]
        if fault == "truncate":
            self.connection.shutdown(socket.SHUT_WR)
