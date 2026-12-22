"""Write the index to disk in a given layout and time page reads that skip the OS cache.

Cache bypass by platform:
  macOS  F_NOCACHE on the descriptor (fcntl 48). The file is also written with
         F_NOCACHE so writing it does not fill the unified buffer cache.
  Linux  O_DIRECT with a page-aligned buffer.
  other  posix_fadvise(DONTNEED) before each read where available. This is
         best-effort and the result records it as such.

Each fault is one synchronous page read (4 KiB, or 8 KiB for the pgvector
layout), in the order the search asked for it. That matches a single-threaded
search with no I/O queue: hnswlib's, and one Postgres backend's.
"""

from __future__ import annotations

import mmap
import struct
import os
import sys
import time

import numpy as np

from .formula import LABEL
from .layout import (PG_PAGE, PG_PAGE_HEADER, ColocatedLayout, Layout, PgvectorLayout, SplitLayout,
                     pg_vector_varlena)

F_NOCACHE = 48  # <sys/fcntl.h> on Darwin


def _link_block(h, M: int) -> np.ndarray:
    """Layer-0 link lists as hnswlib stores them: [count u32][2M ids u32]."""
    block = np.zeros((h.n, 2 * M + 1), dtype="<u4")
    for i in range(h.n):
        ln = h.links[i][0]
        block[i, 0] = len(ln)
        block[i, 1 : 1 + len(ln)] = ln
    return block


# ---------------------------------------------------------------- pgvector file
HNSW_MAGIC = 0xA953A953
HNSW_ELEMENT_TUPLE_TYPE = 1
HNSW_NEIGHBOR_TUPLE_TYPE = 2
_INVALID_TID = struct.pack("<HHH", 0xFFFF, 0xFFFF, 0)


def _tid(block: int, item: int) -> bytes:
    """ItemPointerData: BlockIdData {bi_hi, bi_lo} then OffsetNumber, each u16."""
    return struct.pack("<HHH", block >> 16, block & 0xFFFF, item)


def _pg_vector(x: np.ndarray) -> bytes:
    """pgvector `vector` varlena: 4-byte header (VARSIZE << 2), int16 dim, int16 unused, floats."""
    d = len(x)
    return struct.pack("<IhH", pg_vector_varlena(d) << 2, d, 0) + np.asarray(x, dtype="<f4").tobytes()


def pgvector_bytes(h, lay: PgvectorLayout) -> np.ndarray:
    """The pgvector layout as a file: TOAST pages, heap pages, then index pages.

    Tuples sit at the offsets PostgreSQL would give them and carry pgvector's
    fields. Page headers and line pointers are left zero: the file exists so
    the timed reads hit the right pages, not for Postgres to open.
    """
    buf = bytearray(lay.total_pages * PG_PAGE)

    def put(page: int, off: int, data: bytes) -> None:
        at = page * PG_PAGE + off
        buf[at : at + len(data)] = data

    # index metapage: HnswMetaPageData after the page header
    ent = int(h.entry)
    eb, _, ei = (int(v) for v in lay.elem_place[ent]) if ent >= 0 else (0xFFFFFFFF, 0, 0)
    put(lay.index_base, PG_PAGE_HEADER, struct.pack("<IIIHHIHhI", HNSW_MAGIC, 1, h.dim, h.M, h.efc, eb, ei,
                                                      int(h.max_level), lay.index_pages - 1))
    for node in range(h.n):
        x = h._vec[node]
        level = int(lay.levels[node])
        eb, eo, _ = (int(v) for v in lay.elem_place[node])
        nb, no, ni = (int(v) for v in lay.nbr_place[node])
        hb, _, hi = (int(v) for v in lay.heap_place[node])
        elem = (struct.pack("<BBBB", HNSW_ELEMENT_TUPLE_TYPE, level, 0, 0) + _tid(hb, hi) + _INVALID_TID * 9
                + _tid(nb, ni) + b"\0\0" + _pg_vector(x))
        put(lay.index_base + eb, eo, elem)
        slots = []
        for lc in range(level, -1, -1):
            lm = 2 * h.M if lc == 0 else h.M
            links = h.links[node][lc]
            for i in range(lm):
                if i < len(links):
                    b, _, it = (int(v) for v in lay.elem_place[links[i]])
                    slots.append(_tid(b, it))
                else:
                    slots.append(_INVALID_TID)
        put(lay.index_base + nb, no, struct.pack("<BBH", HNSW_NEIGHBOR_TUPLE_TYPE, 0, len(slots)) + b"".join(slots))
        hp, ho, _ = (int(v) for v in lay.heap_place[node])
        row = struct.pack("<i", node) + (_pg_vector(x) if not lay.toast_chunks else b"")
        put(lay.heap_base + hp, ho + 24, row)
    if lay.toast_chunks:
        k = 0
        for node in range(h.n):
            payload = _pg_vector(h._vec[node])
            pos = 0
            for seq, c in enumerate(lay.toast_chunks):
                tb, to, _ = (int(v) for v in lay.toast_place[k])
                chunk = payload[pos : pos + c]
                hdr = struct.pack("<I", (c + 4) << 2) if c + 1 > 127 else struct.pack("<B", ((c + 1) << 1) | 1)
                put(tb, to + 24, struct.pack("<Ii", node, seq) + hdr + chunk)
                pos += c
                k += 1
    return np.frombuffer(bytes(buf), dtype=np.uint8)


def index_bytes(h, layout: Layout) -> np.ndarray:
    n, d = h.n, h.dim
    if (n, d, h.M) != (layout.n, layout.d, layout.M):
        raise ValueError("layout does not match the graph")
    if isinstance(layout, PgvectorLayout):
        return pgvector_bytes(h, layout)
    links = _link_block(h, h.M).view(np.uint8).reshape(n, layout.links_bytes)
    vecs = np.ascontiguousarray(h.vectors, dtype="<f4").view(np.uint8).reshape(n, 4 * d)
    buf = np.zeros(layout.total_pages * layout.page, dtype=np.uint8)
    if isinstance(layout, ColocatedLayout):
        rec = layout.record_bytes
        recs = buf[: n * rec].reshape(n, rec)
        lb = layout.links_bytes
        recs[:, :lb] = links
        recs[:, lb : lb + 4 * d] = vecs
        recs[:, lb + 4 * d :] = np.arange(n, dtype="<u8").view(np.uint8).reshape(n, LABEL)
    elif isinstance(layout, SplitLayout):
        buf[: n * 4 * d] = vecs.ravel()
        gb = layout.graph_base
        buf[gb : gb + n * layout.links_bytes] = links.ravel()
    else:
        raise TypeError(type(layout))
    return buf


O_BINARY = getattr(os, "O_BINARY", 0)  # Windows opens in text mode without it


def write_index(h, layout: Layout, path) -> int:
    buf = index_bytes(h, layout)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | O_BINARY, 0o644)
    try:
        if sys.platform == "darwin":
            import fcntl

            fcntl.fcntl(fd, F_NOCACHE, 1)
        view = memoryview(buf)
        done = 0
        while done < len(buf):
            done += os.write(fd, view[done : done + (8 << 20)])
        os.fsync(fd)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return len(buf)


class _WindowsUnbuffered:
    """CreateFileW with FILE_FLAG_NO_BUFFERING; reads go into a page-aligned buffer."""

    def __init__(self, path, page: int):
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wintypes.DWORD]
        k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                 ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, NO_BUFFERING = 0x80000000, 1, 3, 0x20000000
        h = k32.CreateFileW(str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, NO_BUFFERING, None)
        if h in (None, wintypes.HANDLE(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        self.k32, self.h, self.page = k32, h, page
        self.buf = mmap.mmap(-1, page)  # mmap memory is page-aligned
        self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self.buf))
        self.nread = wintypes.DWORD(0)
        self._ctypes = ctypes

    def read(self, off: int) -> bytes:
        ct = self._ctypes
        if not self.k32.SetFilePointerEx(self.h, off, None, 0):
            raise ct.WinError(ct.get_last_error())
        if not self.k32.ReadFile(self.h, self.addr, self.page, ct.byref(self.nread), None):
            raise ct.WinError(ct.get_last_error())
        return bytes(self.buf[: self.nread.value])

    def close(self) -> None:
        self.k32.CloseHandle(self.h)


class UncachedReader:
    def __init__(self, path, page: int = 4096):
        self.page = page
        self._buf = None
        self._win = None
        self.fd = -1
        if sys.platform == "darwin":
            import fcntl

            self.fd = os.open(path, os.O_RDONLY)
            fcntl.fcntl(self.fd, F_NOCACHE, 1)
            self.mode = "F_NOCACHE"
        elif sys.platform.startswith("linux") and hasattr(os, "O_DIRECT"):
            try:
                self.fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
                self._buf = mmap.mmap(-1, page)
                self.mode = "O_DIRECT"
            except OSError:
                # tmpfs and some overlay filesystems refuse O_DIRECT (EINVAL); the Rust reader does the same fallback
                self.fd = os.open(path, os.O_RDONLY)
                self.mode = "fadvise-dontneed (O_DIRECT refused)"
        elif sys.platform == "win32":
            self._win = _WindowsUnbuffered(path, page)
            self.mode = "FILE_FLAG_NO_BUFFERING"
        else:
            self.fd = os.open(path, os.O_RDONLY | O_BINARY)
            self.mode = "fadvise-dontneed (best effort)" if hasattr(os, "posix_fadvise") else "cached (no bypass)"

    def close(self) -> None:
        if self._win is not None:
            self._win.close()
        else:
            os.close(self.fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def read_page(self, pid: int) -> bytes:
        off = int(pid) * self.page
        if self._win is not None:
            return self._win.read(off)
        if self._buf is not None:
            os.preadv(self.fd, [self._buf], off)
            return bytes(self._buf)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(self.fd, off, self.page, os.POSIX_FADV_DONTNEED)
        if hasattr(os, "pread"):
            return os.pread(self.fd, self.page, off)
        os.lseek(self.fd, off, os.SEEK_SET)
        return os.read(self.fd, self.page)

    def time_pages(self, pids) -> float:
        """Wall-clock microseconds to read these pages one after another."""
        t0 = time.perf_counter_ns()
        for p in pids:
            self.read_page(p)
        return (time.perf_counter_ns() - t0) / 1000.0


def calibrate(reader: UncachedReader, total_pages: int, n_reads: int = 2000, seed: int = 0) -> dict:
    """Latency of one random page read, and of re-reading a single page.

    If the bypass works, re-reading one page costs about as much as a random
    read. If re-reads come back far faster, something (the OS or the drive's
    own cache) is serving them, and the I/O numbers are a lower bound.
    """
    rng = np.random.default_rng(seed)
    pids = rng.integers(0, total_pages, size=n_reads)
    rand = np.array([reader.time_pages([p]) for p in pids])
    same = np.array([reader.time_pages([pids[0]]) for _ in range(min(n_reads, 500))])
    return {
        "mode": reader.mode,
        "random_us_p50": float(np.percentile(rand, 50)),
        "random_us_p99": float(np.percentile(rand, 99)),
        "same_page_us_p50": float(np.percentile(same, 50)),
        "n_reads": int(n_reads),
    }


def io_curve(reader: UncachedReader, model, ratios, n_queries: int) -> list[dict]:
    rows = []
    for r in ratios:
        per_query = model.misses(r, n_queries)
        if per_query is None:
            rows.append({"cache_ratio": float(r), "feasible": False})
            continue
        us = np.array([reader.time_pages(p) for p in per_query])
        faults = np.array([len(p) for p in per_query])
        rows.append(
            {
                "cache_ratio": float(r),
                "index_over_cache": 1.0 / float(r),
                "feasible": True,
                "queries": int(len(us)),
                "faults_mean": float(faults.mean()),
                "io_us_mean": float(us.mean()),
                "io_us_p50": float(np.percentile(us, 50)),
                "io_us_p99": float(np.percentile(us, 99)),
            }
        )
    return rows
