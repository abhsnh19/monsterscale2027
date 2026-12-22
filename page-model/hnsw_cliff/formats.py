"""File formats shared with the Rust implementation (rust/src/formats.rs).

All integers and floats are little-endian, whatever the host.

.fvecs   TEXMEX vector format: per vector, i32 d then d x f32. SIFT1M and
         GIST1M ship in it, so either can replace the synthetic data.
.hnswg   graph: b"HNSWCLF1", u32 version=1, u32 M, u32 efc, u32 d, u64 n,
         i64 entry, i32 max_level, u32 metric (0 = l2, 1 = cosine), i32 levels[n],
         then for each layer 0..=max_level: u64 offsets[n+1], u32 ids[offsets[n]].
.npy     numpy array, read only: 2-D little-endian float32, C order. The
         pgvector harness stores its corpus and probes this way.
.pages   page streams: b"HNSWPGS1", u64 queries, then per query u64 len and
         u64 page[len].
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

GRAPH_MAGIC = b"HNSWCLF1"
PAGES_MAGIC = b"HNSWPGS1"
GRAPH_VERSION = 1
_GRAPH_HEADER = struct.Struct("<8sIIIIQqiI")


# ------------------------------------------------------------------ fvecs
def write_fvecs(path, x: np.ndarray) -> None:
    x = np.ascontiguousarray(x, dtype="<f4")
    n, d = x.shape
    rec = np.empty((n, d + 1), dtype="<f4")
    rec[:, 0] = np.frombuffer(np.full(n, d, dtype="<i4").tobytes(), dtype="<f4")
    rec[:, 1:] = x
    Path(path).write_bytes(rec.tobytes())


def read_fvecs(path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<i4")
    if raw.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    d = int(raw[0])
    if d <= 0 or raw.size % (d + 1):
        raise ValueError(f"{path}: not an fvecs file (d={d}, {raw.size} words)")
    rec = raw.reshape(-1, d + 1)
    if (rec[:, 0] != d).any():
        raise ValueError(f"{path}: mixed dimensions")
    return rec[:, 1:].view("<f4").astype(np.float32)


# ------------------------------------------------------------------ graph
def write_graph(path, *, M: int, efc: int, d: int, entry: int, max_level: int,
                levels, layers: list[tuple[np.ndarray, np.ndarray]], metric: int = 0) -> None:
    levels = np.asarray(levels, dtype="<i4")
    n = len(levels)
    with open(path, "wb") as f:
        f.write(_GRAPH_HEADER.pack(GRAPH_MAGIC, GRAPH_VERSION, M, efc, d, n, entry, max_level, metric))
        f.write(levels.tobytes())
        for offsets, ids in layers:
            f.write(np.asarray(offsets, dtype="<u8").tobytes())
            f.write(np.asarray(ids, dtype="<u4").tobytes())


def read_graph(path) -> dict:
    data = Path(path).read_bytes()
    magic, ver, M, efc, d, n, entry, max_level, metric = _GRAPH_HEADER.unpack_from(data, 0)
    if magic != GRAPH_MAGIC or ver != GRAPH_VERSION:
        raise ValueError(f"{path}: not a version-{GRAPH_VERSION} .hnswg file")
    pos = _GRAPH_HEADER.size
    levels = np.frombuffer(data, dtype="<i4", count=n, offset=pos).astype(np.int64)
    pos += 4 * n
    layers = []
    for _ in range(max_level + 1):
        offsets = np.frombuffer(data, dtype="<u8", count=n + 1, offset=pos).astype(np.int64)
        pos += 8 * (n + 1)
        m = int(offsets[-1])
        ids = np.frombuffer(data, dtype="<u4", count=m, offset=pos).astype(np.int64)
        pos += 4 * m
        layers.append((offsets, ids))
    if pos != len(data):
        raise ValueError(f"{path}: {len(data) - pos} trailing bytes")
    return {"M": M, "efc": efc, "d": d, "n": n, "entry": entry, "max_level": max_level,
            "levels": levels, "layers": layers, "metric": metric}


# ------------------------------------------------------------------ pages
def write_pages(path, streams) -> None:
    with open(path, "wb") as f:
        f.write(PAGES_MAGIC)
        f.write(struct.pack("<Q", len(streams)))
        for s in streams:
            s = np.asarray(s, dtype="<u8")
            f.write(struct.pack("<Q", len(s)))
            f.write(s.tobytes())


def read_pages(path) -> list[np.ndarray]:
    data = Path(path).read_bytes()
    if data[:8] != PAGES_MAGIC:
        raise ValueError(f"{path}: not a .pages file")
    (nq,) = struct.unpack_from("<Q", data, 8)
    pos = 16
    out = []
    for _ in range(nq):
        (m,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        out.append(np.frombuffer(data, dtype="<u8", count=m, offset=pos).astype(np.int64))
        pos += 8 * m
    return out


# ------------------------------------------------------------------ npy (read)
def read_npy_f32(path) -> np.ndarray:
    """A 2-D float32 .npy array, as the pgvector harness writes corpus.npy and probes_*.npy."""
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.ndim != 2 or a.dtype != np.dtype("<f4"):
        raise ValueError(f"{path}: need a 2-D little-endian float32 array, got {a.dtype} {a.shape}")
    return np.ascontiguousarray(a)
