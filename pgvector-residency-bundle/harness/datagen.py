"""Synthetic corpus generation plus the validity gate.

The gate exists because the first experiment ran on a corpus holding ONE distinct
vector repeated N times (an uncorrelated scalar subquery is evaluated once), and the
next one used random() vectors that all sit in a single orthant. Both produced a
convincing, wrong answer. Nothing is built unless validate_corpus() passes, and
selftest() proves the gate rejects both of those corpora.
"""
from __future__ import annotations

import numpy as np


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def make_centroids(clusters: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _unit(rng.standard_normal((clusters, dim)).astype(np.float32))


def gen_synthetic(path: str, rows: int, dim: int, clusters: int, sigma: float,
                  seed: int = 1, chunk: int = 250_000) -> np.ndarray:
    """Mean-zero clustered unit vectors written to a .npy memmap.

    Centroids are Gaussian, so they spread over every orthant (inter-cluster cosine
    distance ~1.0, like real embeddings). Rows are centroid + isotropic noise of
    norm ~sigma, so intra-cluster cosine similarity ~ 1/(1+sigma^2).
    """
    cent = make_centroids(clusters, dim, seed)
    rng = np.random.default_rng(seed + 1)
    assign = rng.integers(0, clusters, size=rows)
    X = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(rows, dim))
    for i in range(0, rows, chunk):
        n = min(chunk, rows - i)
        noise = rng.standard_normal((n, dim)).astype(np.float32) * (sigma / np.sqrt(dim))
        X[i:i + n] = _unit(cent[assign[i:i + n]] + noise)
    X.flush()
    return X


def gen_probes(dim: int, clusters: int, sigma: float, n: int, seed: int,
               skew: str = "uniform") -> np.ndarray:
    """Fresh query vectors drawn around the same centroids. They are NOT rows of the
    corpus, so there is no exact-match shortcut. skew='zipf' makes cluster popularity
    Zipfian, a hot-spot workload that touches far less of the graph."""
    cent = make_centroids(clusters, dim, seed)
    rng = np.random.default_rng(seed + 1000 + (1 if skew != "uniform" else 0))
    if skew == "uniform":
        cl = rng.integers(0, clusters, size=n)
    else:
        s = float(skew.replace("zipf", "") or 1.1)
        perm = rng.permutation(clusters)               # which clusters are hot
        w = 1.0 / np.arange(1, clusters + 1) ** s
        cl = perm[rng.choice(clusters, size=n, p=w / w.sum())]
    noise = rng.standard_normal((n, dim)).astype(np.float32) * (sigma / np.sqrt(dim))
    return _unit(cent[cl] + noise)


def gen_oldstyle(path: str, rows: int, dim: int, clusters: int, seed: int = 1, chunk: int = 250_000) -> np.ndarray:
    """Re-creation of the first VALID experiment's corpus (sheet tab B15, attempt 3): centroids from
    random() (all in the positive orthant), row = centroid*0.92 + random()*0.08. Angularly very tight
    (mean pairwise cosine distance ~0.1). Used only to test whether that geometry explains the 60x."""
    rng = np.random.default_rng(seed)
    cent = rng.random((clusters, dim), dtype=np.float32)
    assign = rng.integers(0, clusters, size=rows)
    X = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(rows, dim))
    for i in range(0, rows, chunk):
        n = min(chunk, rows - i)
        X[i:i + n] = cent[assign[i:i + n]] * 0.92 + rng.random((n, dim), dtype=np.float32) * 0.08
    X.flush()
    return X


def gen_oldstyle_probes(dim: int, clusters: int, n: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cent = rng.random((clusters, dim), dtype=np.float32)       # same stream as gen_oldstyle's centroids
    r2 = np.random.default_rng(seed + 1000)
    cl = r2.integers(0, clusters, size=n)
    return cent[cl] * 0.92 + r2.random((n, dim), dtype=np.float32) * 0.08


def _cos_dist_pairs(X: np.ndarray, rng, n_pairs: int = 100_000) -> float:
    i = rng.integers(0, len(X), n_pairs)
    j = rng.integers(0, len(X), n_pairs)
    keep = i != j
    return float(np.mean(1.0 - np.einsum("ij,ij->i", X[i[keep]], X[j[keep]])))


def validate_corpus(X: np.ndarray, seed: int = 0, min_pair_dist: float = 0.85, require_unit: bool = True) -> dict:
    """Return the gate report. report['ok'] is False if any check fails.

    min_pair_dist: floor for mean pairwise cosine distance. 0.85 suits the synthetic
    generator (it catches single-orthant data). Real text embeddings are anisotropic
    (OpenAI vectors sit near 0.3), so the real profile lowers it; distinctness and the
    10-NN contrast check still guard against degenerate corpora.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    sample = np.asarray(X[np.sort(rng.choice(n, size=min(n, 50_000), replace=False))],
                        dtype=np.float32)

    distinct = len(np.unique(sample.view(np.dtype((np.void, sample.dtype.itemsize * sample.shape[1]))).ravel()))
    distinct_frac = distinct / len(sample)

    norms = np.linalg.norm(sample, axis=1)
    unitize = (lambda a: a) if require_unit else _unit      # cosine geometry on non-unit corpora
    sample = unitize(sample)
    pair_dist = _cos_dist_pairs(sample, rng)

    # Neighbour structure: distance to the 10th nearest neighbour relative to the mean
    # distance to a random point. Clustered, embedding-like data is well below 1; pure
    # noise in high dimensions is close to 1 (and is a pathological case for HNSW).
    # The 10-NN search must run over the FULL corpus: inside a small sample of a large,
    # many-cluster corpus the true neighbours are simply not present, which would make
    # the check measure sample sparsity instead of structure.
    qi = np.sort(rng.choice(n, size=200, replace=False))
    Q = unitize(np.asarray(X[qi], dtype=np.float32))
    best = np.full((len(Q), 11), np.inf, dtype=np.float32)          # 11 smallest distances (self is one)
    chunk = 200_000
    for lo in range(0, n, chunk):
        blk = unitize(np.asarray(X[lo:lo + chunk], dtype=np.float32))
        d = 1.0 - Q @ blk.T
        k = min(11, d.shape[1])
        best = np.partition(np.concatenate([best, np.partition(d, k - 1, axis=1)[:, :k]], axis=1), 10, axis=1)[:, :11]
    d10 = np.sort(best, axis=1)[:, 10]                              # 10th neighbour other than self
    mean_d = float(np.mean(1.0 - Q @ sample[:20_000].T))
    contrast = float(np.mean(d10) / mean_d)

    checks = {
        "distinct_frac": (distinct_frac, distinct_frac >= 0.999),
        "unit_norm_max_err": (float(np.max(np.abs(norms - 1.0))), (not require_unit) or bool(np.all(np.abs(norms - 1.0) < 1e-3))),
        "finite": (bool(np.isfinite(sample).all()), bool(np.isfinite(sample).all())),
        "mean_pairwise_cos_dist": (pair_dist, pair_dist >= min_pair_dist),
        "nn10_contrast": (contrast, contrast <= 0.6),
    }
    return {"ok": all(ok for _, ok in checks.values()),
            "checks": {k: {"value": v, "pass": ok} for k, (v, ok) in checks.items()}}


def selftest(dim: int = 256) -> bool:
    """The gate must pass a good corpus and reject the two known-bad ones."""
    rng = np.random.default_rng(3)
    cent = make_centroids(400, dim, 1)
    assign = rng.integers(0, 400, 60_000)
    good = _unit(cent[assign] + rng.standard_normal((60_000, dim)).astype(np.float32) * (0.7 / np.sqrt(dim)))
    one_vector = np.repeat(_unit(rng.random((1, dim)).astype(np.float32)), 60_000, axis=0)
    one_orthant = _unit(rng.random((60_000, dim)).astype(np.float32))      # random() in [0,1)
    results = {
        "good_corpus": validate_corpus(good)["ok"],
        "rejects_one_distinct_vector": not validate_corpus(one_vector)["ok"],
        "rejects_single_orthant_random": not validate_corpus(one_orthant)["ok"],
    }
    for k, v in results.items():
        print(f"  selftest {k}: {'PASS' if v else 'FAIL'}")
    return all(results.values())
