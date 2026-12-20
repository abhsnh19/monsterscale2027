"""Faults per query at every page-cache size, from one pass over the page stream.

LRU is a stack algorithm (Mattson et al., 1970): a reference misses in an LRU
cache of C pages exactly when its stack distance is greater than C. So one pass
that computes each reference's stack distance gives the fault count for every
cache size at once. The stream is:

    [every page of the index once]  the index is loaded and resident
    [warm-up queries]               the cache settles into steady state
    [measured queries]              faults are counted only here

Pinned pages (the graph region, for the "pin the graph" variant) always hit
and take their share of the cache budget off the top.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COLD = np.iinfo(np.int64).max


def stack_distances(pages) -> np.ndarray:
    """LRU stack distance of each reference: 1 for the most recent page, COLD for a first touch."""
    seq = np.asarray(pages, dtype=np.int64).tolist()
    n = len(seq)
    tree = [0] * (n + 1)  # Fenwick tree over positions; 1 marks a page's latest access
    last: dict[int, int] = {}
    out = [COLD] * n
    for t, p in enumerate(seq):
        prev = last.get(p)
        if prev is not None:
            s = 0
            i = t
            while i > 0:
                s += tree[i]
                i -= i & -i
            i = prev + 1
            while i > 0:
                s -= tree[i]
                i -= i & -i
            out[t] = s + 1
            i = prev + 1
            while i <= n:
                tree[i] -= 1
                i += i & -i
        i = t + 1
        while i <= n:
            tree[i] += 1
            i += i & -i
        last[p] = t
    return np.asarray(out, dtype=np.int64)


def lru_faults(pages, capacity: int) -> np.ndarray:
    """Reference LRU simulation: True where the reference misses. Used by the tests."""
    from collections import OrderedDict

    cache: OrderedDict[int, None] = OrderedDict()
    miss = np.zeros(len(pages), dtype=bool)
    for t, p in enumerate(np.asarray(pages).tolist()):
        if p in cache:
            cache.move_to_end(p)
        else:
            miss[t] = True
            cache[p] = None
            if len(cache) > capacity:
                cache.popitem(last=False)
    return miss


@dataclass
class FaultModel:
    query_pages: list[np.ndarray]
    n_warm: int
    total_pages: int
    pinned: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    preload: bool = True

    def __post_init__(self):
        segs, qids = [], []
        if self.preload:
            segs.append(np.arange(self.total_pages, dtype=np.int64))
            qids.append(np.full(self.total_pages, -1, dtype=np.int64))
        for qi, pg in enumerate(self.query_pages):
            segs.append(np.asarray(pg, dtype=np.int64))
            qids.append(np.full(len(pg), qi, dtype=np.int64))
        self.stream = np.concatenate(segs) if segs else np.empty(0, dtype=np.int64)
        self.qid = np.concatenate(qids) if qids else np.empty(0, dtype=np.int64)
        self.n_pinned = len(self.pinned)
        self.unpinned = ~np.isin(self.stream, self.pinned) if self.n_pinned else np.ones(len(self.stream), bool)
        self.sd = np.zeros(len(self.stream), dtype=np.int64)  # pinned references: distance 0, always hit
        self.sd[self.unpinned] = stack_distances(self.stream[self.unpinned])
        self.measured = self.qid >= self.n_warm
        self.n_measured = len(self.query_pages) - self.n_warm
        self.accesses = np.bincount(self.qid[self.measured] - self.n_warm, minlength=self.n_measured)

    def _miss_mask(self, ratio: float):
        cap = int(ratio * self.total_pages) - self.n_pinned
        if cap < 1:
            return None
        return self.measured & self.unpinned & (self.sd > cap)

    def curve(self, ratios) -> list[dict]:
        rows = []
        for r in ratios:
            row = {
                "cache_ratio": float(r),
                "index_over_cache": 1.0 / float(r),
                "cache_pages": int(r * self.total_pages),
            }
            miss = self._miss_mask(r)
            if miss is None:
                row["feasible"] = False
                rows.append(row)
                continue
            f = np.bincount(self.qid[miss] - self.n_warm, minlength=self.n_measured)
            row.update(
                feasible=True,
                faults_mean=float(f.mean()),
                faults_p50=float(np.percentile(f, 50)),
                faults_p99=float(np.percentile(f, 99)),
                faults_max=int(f.max()),
                accesses_mean=float(self.accesses.mean()),
                hit_rate=float(1.0 - f.sum() / max(1, self.accesses.sum())),
            )
            rows.append(row)
        return rows

    def misses(self, ratio: float, n_queries: int | None = None) -> list[np.ndarray] | None:
        """Faulting page ids per measured query, in access order."""
        miss = self._miss_mask(ratio)
        if miss is None:
            return None
        q = self.qid[miss] - self.n_warm
        p = self.stream[miss]
        n = self.n_measured if n_queries is None else min(n_queries, self.n_measured)
        order = np.argsort(q, kind="stable")
        q, p = q[order], p[order]
        bounds = np.searchsorted(q, np.arange(n + 1))
        return [p[bounds[i] : bounds[i + 1]] for i in range(n)]
