"""Where do a query's 10 result rows land on the heap, as rows per cluster grow?

usage: python -I crosscheck/heap_locality.py [--n 200000] [--d 256] [--clusters 400,200,80]
                                             [--probes 5000] [--out results]

pgvh corpus and uniform probes, exact cosine top-10. pgvector keeps rows on heap
pages in id order (PgvectorLayout: 7 rows of d=256 per 8 KiB page), so the rows a
query returns are the heap pages it reads. Two numbers per setting:

- how many result slots fall on the 10% most-returned rows (uniform random: 10%);
- heap-only LRU faults per query when the cache holds a share of the heap pages,
  after the first half of the probes warmed it (uniform random rows: about
  10 x (1 - share)). One share is the heap's part of the cache at 1.5x working
  set / cache when the whole index stays resident, from the layout's own sizes
  with the levels the graph build draws (SplitMix64, seed 1).

The pgvector harness's smoke data has 500 rows per cluster; its main profile and
its 10M-row EC2 runs (profile `auto`, clusters = rows // 1000) have 1,000. The
default 80 clusters (2,500 rows each) brackets them from above.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from hnsw_cliff.data import brute_force_topk, pgvh_corpus, pgvh_probes  # noqa: E402
from hnsw_cliff.hnsw import SplitMix64  # noqa: E402
from hnsw_cliff.layout import PgvectorLayout  # noqa: E402

SHARES = (0.1, 0.2, 0.5)


def graph_levels(n: int, M: int, seed: int = 1) -> np.ndarray:
    """The levels HNSW(seed=seed) draws for n inserts; the RNG draws nothing else."""
    rng, mult = SplitMix64(seed), 1.0 / math.log(M)
    return np.array([int(-math.log(rng.uniform()) * mult) for _ in range(n)], dtype=np.int64)


def lru_faults(pages: np.ndarray, per_query: int, capacity: int) -> float:
    """Faults per query over the second half of the stream; the first half warms the cache."""
    cache: OrderedDict[int, None] = OrderedDict()
    half = (len(pages) // per_query // 2) * per_query
    faults = 0
    for i, p in enumerate(pages.tolist()):
        if p in cache:
            cache.move_to_end(p)
        else:
            if i >= half:
                faults += 1
            cache[p] = None
            if len(cache) > capacity:
                cache.popitem(last=False)
    return faults / ((len(pages) - half) / per_query)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--clusters", default="400,200,80")
    ap.add_argument("--probes", type=int, default=5000)
    ap.add_argument("--sigma", type=float, default=0.7)
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args(argv)

    lay = PgvectorLayout(a.n, a.d, 16, graph_levels(a.n, 16))
    heap_pages = lay.heap_pages
    page_of = np.asarray(lay.heap_page)
    b = lay.sizes()["bytes_per_row"]
    share15 = ((b["index"] + b["heap"] + b.get("toast", 0)) / 1.5 - b["index"]) / b["heap"]
    shares = sorted(set(SHARES) | ({round(share15, 3)} if 0 < share15 < 1 else set()))  # <= 0: the index alone overflows
    R = {"config": {k: v for k, v in vars(a).items() if k != "out"}, "heap_pages": int(heap_pages), "rows_per_heap_page": round(a.n / heap_pages, 2),
         "bytes_per_row": {k: round(v, 2) for k, v in b.items()}, "heap_share_at_1.5x": round(share15, 3),
         "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "settings": []}
    out = Path(a.out) / f"heap-locality-n{a.n}-d{a.d}.json"
    for cl in (int(c) for c in a.clusters.split(",")):
        t0 = time.perf_counter()
        X = pgvh_corpus(a.n, a.d, cl, a.sigma)
        Q = pgvh_probes(a.d, cl, a.sigma, a.probes, seed=1, skew="uniform")
        top = brute_force_topk(X, Q, k=10, metric="cosine")
        counts = np.bincount(top.ravel(), minlength=a.n)
        hot = np.sort(counts)[::-1][: a.n // 10].sum() / counts.sum()
        pages = page_of[top.ravel()]
        row = {"clusters": cl, "rows_per_cluster": a.n // cl, "distinct_rows": int((counts > 0).sum()),
               "result_slots": int(counts.sum()), "top10pct_rows_share": round(float(hot), 4),
               "heap_lru": {f"{s:g}": round(lru_faults(pages, 10, max(1, int(s * heap_pages))), 3) for s in shares},
               "seconds": round(time.perf_counter() - t0, 1)}
        R["settings"].append(row)
        out.write_text(json.dumps(R, indent=2))
        print(json.dumps(row), flush=True)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
