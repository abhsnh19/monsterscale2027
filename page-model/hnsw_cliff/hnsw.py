"""A small HNSW that records every link list and vector it reads.

It follows hnswlib's construction rules so the access pattern matches:
  * level drawn as floor(-ln(U) * mult_), mult_ = 1/ln(M)
  * M links per node on upper layers, maxM0_ = 2M on layer 0
  * neighbours chosen by getNeighborsByHeuristic2 (keep a candidate only if it
    is closer to the query than to every neighbour already kept)
  * a full neighbour list is re-pruned with the same heuristic
  * greedy descent through upper layers, beam search with ef on layer 0

rust/src/hnsw.rs is the same algorithm, step for step. To let the two build
the same graph from the same data, both draw levels from SplitMix64, compute
distances in f64 over f32 inputs, and break ties by node id the same way.

Two metrics: "l2" (squared Euclidean, hnswlib's L2Space) and "cosine"
(1 - a.b / (|a| |b|), pgvector's vector_cosine_ops). Norms are computed once
per node.

Search can append to a trace. Each entry is (kind, node):
  KIND_LINKS  layer-0 link list of `node` read (one hop; hnswlib's metric_hops)
  KIND_VECTOR vector of `node` read for a distance computation
  KIND_UPPER  upper-layer link list of `node` read
  KIND_HEAP   row of result `node` fetched after the search (pgvector's heap
              fetch for SELECT id; ignored by the hnswlib layouts, whose label
              sits in a record the search already read)
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from . import formats

KIND_LINKS = 0
KIND_VECTOR = 1
KIND_UPPER = 2
KIND_HEAP = 3

METRICS = {"l2": 0, "cosine": 1}
METRIC_NAMES = {v: k for k, v in METRICS.items()}

_MASK = (1 << 64) - 1


class SplitMix64:
    """Steele, Lea and Flood (2014). Same sequence as rust/src/rng.rs."""

    def __init__(self, seed: int):
        self.state = seed & _MASK

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return z ^ (z >> 31)

    def uniform(self) -> float:
        """Uniform on (0, 1], so -ln(u) is finite."""
        return ((self.next_u64() >> 11) + 1) * (1.0 / 9007199254740992.0)


class HNSW:
    def __init__(self, dim: int, M: int = 16, ef_construction: int = 64, seed: int = 0, capacity: int = 1024,
                 metric: str = "l2"):
        if M < 2:
            raise ValueError("M must be at least 2")
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {sorted(METRICS)}")
        self.metric = metric
        self._cos = metric == "cosine"
        self.dim = dim
        self.M = M
        self.M0 = 2 * M
        self.efc = max(ef_construction, M)
        self.mult = 1.0 / math.log(M)
        self.rng = SplitMix64(seed)
        self._vec = np.empty((max(capacity, 16), dim), dtype=np.float32)
        self._norm = np.empty(max(capacity, 16), dtype=np.float64)
        self.n = 0
        self.levels: list[int] = []
        self.links: list[list[list[int]]] = []  # links[node][layer] -> neighbour ids
        self.entry = -1
        self.max_level = -1

    # ------------------------------------------------------------------ basics
    @property
    def vectors(self) -> np.ndarray:
        return self._vec[: self.n]

    @staticmethod
    def norm(x) -> float:
        x = np.asarray(x, dtype=np.float64)
        return math.sqrt(float(np.dot(x, x)))

    def _dist(self, q: np.ndarray, ids, qn: float | None = None) -> np.ndarray:
        if not self._cos:
            diff = self._vec[ids].astype(np.float64) - np.asarray(q, dtype=np.float64)
            return np.einsum("ij,ij->i", diff, diff)
        if qn is None:
            qn = self.norm(q)
        dots = self._vec[ids].astype(np.float64) @ np.asarray(q, dtype=np.float64)
        den = self._norm[ids] * qn
        return 1.0 - np.divide(dots, den, out=np.zeros_like(dots), where=den > 0)

    def _grow(self) -> None:
        bigger = np.empty((2 * len(self._vec), self.dim), dtype=np.float32)
        bigger[: self.n] = self._vec[: self.n]
        self._vec = bigger
        norms = np.empty(len(bigger), dtype=np.float64)
        norms[: self.n] = self._norm[: self.n]
        self._norm = norms

    # ------------------------------------------------------------------ search
    def _greedy(self, q, ep: int, top: int, bottom: int, trace):
        """Greedy descent from layer `top` down to layer `bottom` (inclusive)."""
        d_ep = float(self._dist(q, [ep])[0])
        if trace is not None:
            trace.append((KIND_VECTOR, ep))
        for layer in range(top, bottom - 1, -1):
            changed = True
            while changed:
                changed = False
                if trace is not None:
                    trace.append((KIND_UPPER, ep))
                nb = self.links[ep][layer]
                if not nb:
                    break
                dn = self._dist(q, nb)
                if trace is not None:
                    trace.extend((KIND_VECTOR, n) for n in nb)
                i = int(np.argmin(dn))
                if dn[i] < d_ep:
                    d_ep = float(dn[i])
                    ep = nb[i]
                    changed = True
        return ep, d_ep

    def _search_layer(self, q, eps, ef: int, layer: int, trace=None):
        """Beam search on one layer. Returns [(dist, id)] sorted ascending."""
        visited = set(eps)
        d_eps = self._dist(q, eps).tolist()
        if trace is not None:
            trace.extend((KIND_VECTOR, e) for e in eps)
        cand = list(zip(d_eps, eps))
        heapq.heapify(cand)
        best = [(-d, e) for d, e in zip(d_eps, eps)]
        heapq.heapify(best)
        while len(best) > ef:
            heapq.heappop(best)
        link_kind = KIND_LINKS if layer == 0 else KIND_UPPER
        while cand:
            dc, c = heapq.heappop(cand)
            if dc > -best[0][0]:
                break
            if trace is not None:
                trace.append((link_kind, c))
            nb = [n for n in self.links[c][layer] if n not in visited]
            if not nb:
                continue
            visited.update(nb)
            dn = self._dist(q, nb).tolist()
            if trace is not None:
                trace.extend((KIND_VECTOR, n) for n in nb)
            worst = -best[0][0]
            for d, n in zip(dn, nb):
                if len(best) < ef or d < worst:
                    heapq.heappush(cand, (d, n))
                    heapq.heappush(best, (-d, n))
                    if len(best) > ef:
                        heapq.heappop(best)
                    worst = -best[0][0]
        return sorted((-d, n) for d, n in best)

    def search(self, q, k: int = 10, ef: int = 64, trace=None) -> list[int]:
        if self.n == 0:
            return []
        q = np.asarray(q, dtype=np.float32)
        ep, _ = self._greedy(q, self.entry, self.max_level, 1, trace)
        found = self._search_layer(q, [ep], max(ef, k), 0, trace)
        result = [n for _, n in found[:k]]
        if trace is not None:
            trace.extend((KIND_HEAP, n) for n in result)
        return result

    # ------------------------------------------------------------------ build
    def _select(self, cands, m: int) -> list[int]:
        """getNeighborsByHeuristic2. `cands` is [(dist_to_base, id)] sorted ascending."""
        if len(cands) <= m:
            return [n for _, n in cands]
        kept: list[int] = []
        for d, e in cands:
            if len(kept) >= m:
                break
            if kept and (self._dist(self._vec[e], kept, self._norm[e]) < d).any():
                continue
            kept.append(e)
        return kept

    def add(self, x) -> int:
        x = np.asarray(x, dtype=np.float32)
        if self.n == len(self._vec):
            self._grow()
        i = self.n
        self._vec[i] = x
        self._norm[i] = self.norm(self._vec[i])
        self.n += 1
        level = int(-math.log(self.rng.uniform()) * self.mult)
        self.levels.append(level)
        self.links.append([[] for _ in range(level + 1)])
        if self.entry < 0:
            self.entry, self.max_level = i, level
            return i
        ep = self.entry
        if level < self.max_level:
            ep, _ = self._greedy(x, ep, self.max_level, level + 1, None)
        eps = [ep]
        for layer in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(x, eps, self.efc, layer)
            chosen = self._select(found, self.M)
            self.links[i][layer] = list(chosen)
            cap = self.M0 if layer == 0 else self.M
            for n in chosen:
                ln = self.links[n][layer]
                if len(ln) < cap:
                    ln.append(i)
                    continue
                pool = ln + [i]
                dp = self._dist(self._vec[n], pool, self._norm[n])
                order = np.argsort(dp, kind="stable")
                self.links[n][layer] = self._select([(float(dp[j]), pool[j]) for j in order], cap)
            eps = [n for _, n in found]
        if level > self.max_level:
            self.entry, self.max_level = i, level
        return i

    def add_items(self, xs) -> None:
        xs = np.asarray(xs, dtype=np.float32)
        while len(self._vec) < self.n + len(xs):
            self._grow()
        for x in xs:
            self.add(x)

    # ------------------------------------------------------------------ io
    def save(self, path) -> None:
        """Write the graph (not the vectors) as .hnswg."""
        layers = []
        for layer in range(self.max_level + 1):
            offsets = [0]
            flat: list[int] = []
            for node in range(self.n):
                if self.levels[node] >= layer:
                    flat.extend(self.links[node][layer])
                offsets.append(len(flat))
            layers.append((np.asarray(offsets), np.asarray(flat)))
        formats.write_graph(path, M=self.M, efc=self.efc, d=self.dim, entry=self.entry,
                            max_level=self.max_level, levels=self.levels, layers=layers,
                            metric=METRICS[self.metric])

    @classmethod
    def load(cls, path, vectors: np.ndarray) -> "HNSW":
        """Read a .hnswg graph and attach the vectors it was built from."""
        g = formats.read_graph(path)
        if vectors.shape != (g["n"], g["d"]):
            raise ValueError(f"graph is {g['n']} x {g['d']}, vectors are {vectors.shape}")
        h = cls(g["d"], M=g["M"], ef_construction=g["efc"], capacity=g["n"], metric=METRIC_NAMES[g["metric"]])
        h._vec[: g["n"]] = vectors
        for i in range(g["n"]):
            h._norm[i] = h.norm(h._vec[i])
        h.n = g["n"]
        h.levels = g["levels"].tolist()
        h.links = [[[] for _ in range(lv + 1)] for lv in h.levels]
        for layer, (off, flat) in enumerate(g["layers"]):
            flat = flat.tolist()
            for node in range(h.n):
                if h.levels[node] >= layer:
                    h.links[node][layer] = flat[off[node] : off[node + 1]]
        h.entry, h.max_level = g["entry"], g["max_level"]
        return h
