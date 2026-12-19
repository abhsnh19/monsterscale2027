"""Dataset preparation, exact ground truth and bulk load."""
from __future__ import annotations

import struct
import time
from pathlib import Path

import numpy as np
import requests

from . import datagen
from .infra import ROOT

HF_REPO = "KShivendu/dbpedia-entities-openai-1M"


def data_dir(profile: str) -> Path:
    d = ROOT / "data" / profile
    d.mkdir(parents=True, exist_ok=True)
    return d


def _unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


# ---------------------------------------------------------------- real embeddings
def _dbpedia_shards() -> list[str]:
    r = requests.get(f"https://huggingface.co/api/datasets/{HF_REPO}", timeout=60)
    r.raise_for_status()
    return sorted(s["rfilename"] for s in r.json()["siblings"] if s["rfilename"].endswith(".parquet"))


def _load_dbpedia(d: Path, rows: int, n_probes: int) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq
    need = rows + n_probes
    got, chunks = 0, []
    for name in _dbpedia_shards():
        local = d / Path(name).name
        if not local.exists():
            print(f"  downloading {name}")
            with requests.get(f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{name}", stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(local, "wb") as f:
                    for blk in r.iter_content(1 << 20):
                        f.write(blk)
        col = pq.read_table(local, columns=["openai"]).column("openai").combine_chunks()
        arr = np.asarray(col.values, dtype=np.float32).reshape(len(col), -1)
        chunks.append(arr)
        got += len(arr)
        if got >= need:
            break
    allv = _unit(np.concatenate(chunks)[:need])
    return allv[:rows], allv[rows:rows + n_probes]       # probes are held-out entities, never indexed


# ---------------------------------------------------------------- prepare
def prepare(profile: str, prof: dict) -> dict:
    """Create (or reuse) corpus.npy, probes_*.npy, recall_queries.npy, gt.npy. Runs the gate."""
    d = data_dir(profile)
    corpus = d / "corpus.npy"
    meta = {"profile": profile, **{k: v for k, v in prof.items()}}
    if not (d / "gt.npy").exists():
        t0 = time.time()
        if prof["dataset"] == "synthetic":
            print(f"generating {prof['rows']:,} x {prof['dim']} clustered vectors")
            X = datagen.gen_synthetic(str(corpus), prof["rows"], prof["dim"], prof["clusters"], prof["sigma"])
            probes = {s: datagen.gen_probes(prof["dim"], prof["clusters"], prof["sigma"], prof["n_probes"], seed=1, skew=s)
                      for s in ("uniform", "zipf1.1")}
        elif prof["dataset"] == "oldstyle":
            print(f"generating {prof['rows']:,} x {prof['dim']} old-geometry vectors (tab B15 attempt 3)")
            X = datagen.gen_oldstyle(str(corpus), prof["rows"], prof["dim"], prof["clusters"])
            probes = {"uniform": datagen.gen_oldstyle_probes(prof["dim"], prof["clusters"], prof["n_probes"])}
        else:
            print("loading real embeddings (dbpedia-entities-openai)")
            X, held = _load_dbpedia(d, prof["rows"], prof["n_probes"])
            np.save(corpus, X)
            probes = {"uniform": held}
        for s, p in probes.items():
            np.save(d / f"probes_{s}.npy", p.astype(np.float32))
        print("validating corpus (gate)")
        if prof["dataset"] == "oldstyle":      # deliberately tight, non-unit data: keep distinctness + contrast checks only
            rep = datagen.validate_corpus(X, min_pair_dist=0.02, require_unit=False)
        else:
            rep = datagen.validate_corpus(X, min_pair_dist=0.85 if prof["dataset"] == "synthetic" else 0.2)
        meta["gate"] = rep
        for k, v in rep["checks"].items():
            print(f"  {k:26s} {v['value']!s:24.24s} {'PASS' if v['pass'] else 'FAIL'}")
        if not rep["ok"]:
            raise SystemExit("corpus failed the validity gate; refusing to build")
        q = np.load(d / "probes_uniform.npy")[:prof["n_recall_queries"]]
        print("computing exact ground truth")
        np.save(d / "gt.npy", exact_topk(corpus, q, 10))
        meta["prepare_s"] = time.time() - t0
        (d / "meta.json").write_text(__import__("json").dumps(meta, indent=2, default=str))
    return meta


def exact_topk(corpus_path: Path, Q: np.ndarray, k: int = 10, chunk: int = 200_000) -> np.ndarray:
    X = np.load(corpus_path, mmap_mode="r")
    n = len(X)
    best_s = np.full((len(Q), k), -np.inf, dtype=np.float32)
    best_i = np.zeros((len(Q), k), dtype=np.int64)
    Qn = _unit(Q.astype(np.float32))
    for lo in range(0, n, chunk):
        blk = _unit(np.asarray(X[lo:lo + chunk], dtype=np.float32))
        S = Qn @ blk.T
        kk = min(k, S.shape[1])
        idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        sc = np.take_along_axis(S, idx, 1)
        cat_s = np.concatenate([best_s, sc], axis=1)
        cat_i = np.concatenate([best_i, idx + lo], axis=1)
        top = np.argpartition(-cat_s, k - 1, axis=1)[:, :k]
        best_s = np.take_along_axis(cat_s, top, 1)
        best_i = np.take_along_axis(cat_i, top, 1)
    order = np.argsort(-best_s, axis=1)
    return np.take_along_axis(best_i, order, 1)


# ---------------------------------------------------------------- bulk load (binary COPY)
_HEADER = b"PGCOPY\n\xff\r\n\x00" + struct.pack(">ii", 0, 0)


def _row_dtype(dim: int, with_id: bool) -> np.dtype:
    fields = [("nf", ">i2")]
    if with_id:
        fields += [("l1", ">i4"), ("id", ">i4")]
    fields += [("l2", ">i4"), ("dim", ">i2"), ("unused", ">i2"), ("v", ">f4", (dim,))]
    return np.dtype(fields)


def copy_vectors(conn, table: str, X, dim: int, start_id: int = 0, with_id: bool = True,
                 chunk: int = 100_000, progress: bool = True) -> None:
    """Vectorised binary COPY of vector(dim) rows (and an int4 id) into `table`."""
    cols = "(id, emb)" if with_id else "(emb)"
    dt = _row_dtype(dim, with_id)
    n = len(X)
    t0 = time.time()
    with conn.cursor().copy(f"COPY {table} {cols} FROM STDIN (FORMAT BINARY)") as cp:
        cp.write(_HEADER)
        for lo in range(0, n, chunk):
            blk = np.asarray(X[lo:lo + chunk], dtype=np.float32)
            a = np.empty(len(blk), dtype=dt)
            a["nf"] = 2 if with_id else 1
            if with_id:
                a["l1"] = 4
                a["id"] = np.arange(start_id + lo, start_id + lo + len(blk), dtype=np.int32)
            a["l2"] = 4 + 4 * dim
            a["dim"] = dim
            a["unused"] = 0
            a["v"] = blk
            cp.write(a.tobytes())
            if progress and (lo // chunk) % 10 == 0:
                print(f"  loaded {lo + len(blk):,}/{n:,} ({(lo + len(blk)) / (time.time() - t0):,.0f} rows/s)", flush=True)
        cp.write(struct.pack(">h", -1))
