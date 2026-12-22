"""Synthetic embeddings, from two generators.

"lowrank" (the original): a low intrinsic dimension, the way text embeddings behave.

Points come from a mixture of Gaussian clusters in `intrinsic` dimensions,
projected linearly to `d` dimensions, plus a little full-rank noise. Pure
isotropic Gaussians in 768 dimensions would defeat any ANN index and say
nothing about real workloads. This is still synthetic, not a production
embedding set; see the README for how to swap in a real one.

Queries come from the same mixture. `query_skew` > 0 draws query clusters
from a Zipf distribution, so some regions of the graph are hot.

"pgvh": the corpus of the pgvector harness (github.com/abhsnh19/monsterscale2027,
harness/datagen.py, MIT licence), copied call for call so both harnesses index
the same vectors from the same seeds. Unit vectors around Gaussian centroids,
noise of norm about sigma; probes are fresh draws around the same centroids, and
"zipfS" makes cluster popularity Zipfian with a random choice of hot clusters.
"""

from __future__ import annotations

import numpy as np


def make_dataset(
    n: int,
    d: int,
    n_queries: int,
    intrinsic: int = 32,
    clusters: int = 64,
    query_skew: float = 0.0,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    k = min(intrinsic, d)
    centers = rng.normal(size=(clusters, k)) * 3.0
    proj = rng.normal(size=(k, d)) / np.sqrt(k)

    def sample(m: int, p=None) -> np.ndarray:
        c = rng.choice(clusters, size=m, p=p)
        z = centers[c] + rng.normal(size=(m, k))
        x = z @ proj + 0.05 * rng.normal(size=(m, d))
        return x.astype(np.float32)

    base = sample(n)
    p = None
    if query_skew > 0:
        w = 1.0 / np.arange(1, clusters + 1) ** query_skew
        p = w / w.sum()
    warm = sample(n_queries, p)
    measured = sample(n_queries, p)
    return base, warm, measured


# ---------------------------------------------------------------- pgvh (pgvector harness corpus)
def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def pgvh_centroids(clusters: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _unit(rng.standard_normal((clusters, dim)).astype(np.float32))


def pgvh_corpus(rows: int, dim: int, clusters: int, sigma: float, seed: int = 1, chunk: int = 250_000) -> np.ndarray:
    """datagen.gen_synthetic, in memory instead of a memmap."""
    cent = pgvh_centroids(clusters, dim, seed)
    rng = np.random.default_rng(seed + 1)
    assign = rng.integers(0, clusters, size=rows)
    X = np.empty((rows, dim), dtype=np.float32)
    for i in range(0, rows, chunk):
        n = min(chunk, rows - i)
        noise = rng.standard_normal((n, dim)).astype(np.float32) * (sigma / np.sqrt(dim))
        X[i:i + n] = _unit(cent[assign[i:i + n]] + noise)
    return X


def pgvh_probes(dim: int, clusters: int, sigma: float, n: int, seed: int = 1, skew: str = "uniform") -> np.ndarray:
    """datagen.gen_probes: queries that are not rows of the corpus.

    The noise is drawn after all n cluster choices, so the first m probes of a
    draw of n differ from a draw of m. To reproduce the pgvector harness's
    probes_<skew>.npy, draw its n_probes (5,000 smoke, 20,000 main) and slice.
    """
    cent = pgvh_centroids(clusters, dim, seed)
    rng = np.random.default_rng(seed + 1000 + (1 if skew != "uniform" else 0))
    if skew == "uniform":
        cl = rng.integers(0, clusters, size=n)
    else:
        s = float(skew.replace("zipf", "") or 1.1)
        perm = rng.permutation(clusters)
        w = 1.0 / np.arange(1, clusters + 1) ** s
        cl = perm[rng.choice(clusters, size=n, p=w / w.sum())]
    noise = rng.standard_normal((n, dim)).astype(np.float32) * (sigma / np.sqrt(dim))
    return _unit(cent[cl] + noise).astype(np.float32)


def skew_name(skew: float) -> str:
    """Our numeric --skew as the pgvector harness names it: 0 -> uniform, 1.1 -> zipf1.1."""
    return "uniform" if skew <= 0 else f"zipf{skew:g}"


# ---------------------------------------------------------------- exact top-k
def brute_force_topk(base: np.ndarray, queries: np.ndarray, k: int = 10, metric: str = "l2") -> np.ndarray:
    # queries per batch: 256, fewer for big corpora so one batch's distance matrix stays near 512 MB
    batch = max(1, min(256, (1 << 27) // max(len(base), 1)))
    if metric == "cosine":
        bn = base / np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-30)
        qn = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-30)
        out = np.empty((len(queries), k), dtype=np.int64)
        for s in range(0, len(queries), batch):
            dist = -(qn[s : s + batch] @ bn.T)
            idx = np.argpartition(dist, k, axis=1)[:, :k]
            order = np.take_along_axis(dist, idx, axis=1).argsort(axis=1)
            out[s : s + batch] = np.take_along_axis(idx, order, axis=1)
        return out
    b2 = np.einsum("ij,ij->i", base, base)
    out = np.empty((len(queries), k), dtype=np.int64)
    for s in range(0, len(queries), batch):
        q = queries[s : s + batch]
        dist = b2[None, :] - 2.0 * q @ base.T
        idx = np.argpartition(dist, k, axis=1)[:, :k]
        order = np.take_along_axis(dist, idx, axis=1).argsort(axis=1)
        out[s : s + batch] = np.take_along_axis(idx, order, axis=1)
    return out
