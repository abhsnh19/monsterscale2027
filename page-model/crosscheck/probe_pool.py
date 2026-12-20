"""Faults per query when queries repeat, as pgbench repeats them in the pgvector harness.

usage: python -I crosscheck/probe_pool.py DATA GRAPH [--pools 400,5000] [--ratios 1.5,2,3,4]
                                          [--ef 40] [--metric cosine] [--out results]

DATA is the pgvector harness's data/<profile> folder (corpus.npy, probes_uniform.npy);
GRAPH a graph built on it (`bench --data DATA` leaves one in .cache). Pages follow the
pgvector layout; the cache is exact LRU over 8 KiB pages.

`run` and `bench` first load every page in page order (TOAST, heap, index: the order
pg_prewarm reads the table, then the index), then warm the cache with 400 probes and
measure 400 others, so no query repeats. Each arm of the pgvector harness's sweep
  1. drops caches and runs pg_prewarm on the table, then on the index (sweep.prewarm),
  2. runs pgbench for 30 s, then measures for 60 s (config sweep.warmup_s, measure_s),
  3. with `\\set pid random(1, n_probes)`: every query is a draw, with replacement,
     from a fixed pool of n_probes probes (infra.pgbench_script).
So the number of queries in a window is QPS x seconds, and a probe repeats once the
window is longer than the pool. Their EC2 runs: 10M rows, a pool of 20,000.

Scenarios, all on the same graph and page layout:
  empty        400 warm-up + 400 measured probes from an empty cache
  harness      the same probes after the table-then-index load (what `run` does)
  pool-P       the load, then pgbench draws from the first P probes; window lengths
               are their measured QPS x 30 s and x 60 s, scaled by P / 20,000 so a
               probe repeats as often as it did on EC2. Short windows are repeated
               with fresh draws until about 2,000 queries are measured.
P = 400 keeps EC2's pool-to-rows ratio on 200,000 rows (20,000 / 10M); P = 5,000 is
the smoke profile's own pool.

`after_prewarm` shows how the cache settles: mean faults per query over the first
1,000 probes after the load, in blocks of 100, and over the first queries only (as
many as one measured window of the pool of 400 at 3,000 IOPS).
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
from hnsw_cliff.cli import load_dataset  # noqa: E402
from hnsw_cliff.hnsw import HNSW  # noqa: E402
from hnsw_cliff.layout import make_layouts  # noqa: E402

# Their README (r6i.2xlarge, 10M x 256, ef_search 40, 8 clients: QPS at 3,000 and 12,000 IOPS),
# pool size and sweep timings, from crosscheck/peer.py.
from crosscheck.peer import EC2_QPS, MEASURE_S, POOL_PROBES as EC2_POOL, WARMUP_S as WARM_S  # noqa: E402
TARGET_MEASURED = 2000


class LRU:
    def __init__(self, capacity: int, preload=()):
        self.cap = capacity
        self.d: OrderedDict[int, None] = OrderedDict()
        for p in preload:  # oldest first
            self.touch(p)

    def touch(self, p: int) -> bool:
        """True on a fault."""
        if p in self.d:
            self.d.move_to_end(p)
            return False
        self.d[p] = None
        if len(self.d) > self.cap:
            self.d.popitem(last=False)
        return True

    def run(self, pages) -> int:
        return sum(self.touch(p) for p in pages)


def prewarm_order(lay) -> list[int]:
    """pg_prewarm('vec', 'read') then pg_prewarm('vec_emb_idx', 'read'): blocks in order."""
    heap = range(lay.heap_base, lay.heap_base + lay.heap_pages)
    index = range(lay.index_base, lay.index_base + lay.index_pages)
    return [*heap, *index]


def faults_per_query(cache: LRU, qpages, order, measured_from: int) -> float:
    total = 0
    for i, q in enumerate(order):
        f = cache.run(qpages[q])
        if i >= measured_from:
            total += f
    return total / max(1, len(order) - measured_from)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data")
    ap.add_argument("graph")
    ap.add_argument("--pools", default="400,5000")
    ap.add_argument("--ratios", default="1.5,2,3,4", help="working set / cache")
    ap.add_argument("--ef", type=int, default=40)
    ap.add_argument("--metric", default="cosine")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args(argv)
    pools = [int(p) for p in a.pools.split(",")]
    ratios = [float(r) for r in a.ratios.split(",")]

    t0 = time.perf_counter()
    base, warm, meas = load_dataset(Path(a.data), "uniform", max(pools + [800]) // 2)
    probes = np.concatenate([warm, meas])
    h = HNSW.load(Path(a.graph), base)
    if h.metric != a.metric:
        raise SystemExit(f"graph metric {h.metric}, asked for {a.metric}")
    lay = make_layouts(len(base), base.shape[1], a.M, levels=h.levels)["pgvector"]
    qpages = []
    for q in probes:
        tr: list[tuple[int, int]] = []
        h.search(q, k=10, ef=a.ef, trace=tr)
        qpages.append(lay.pages_for_trace(tr).tolist())
    pre = prewarm_order(lay)
    out_path = Path(a.out) / f"probe-pool-n{len(base)}-d{base.shape[1]}-ef{a.ef}.json"
    R = {"config": {"data": Path(a.data).name, "graph": Path(a.graph).name, "n": len(base), "d": base.shape[1],
                    "ef": a.ef, "metric": a.metric, "M": a.M, "seed": a.seed, "pools": pools, "ratios": ratios,
                    "ec2_pool": EC2_POOL, "warmup_s": WARM_S, "measure_s": MEASURE_S,
                    "ec2_qps": {f"{k:g}": v for k, v in EC2_QPS.items()}},
         "pages": {"total": lay.total_pages, "index": lay.index_pages, "heap": lay.heap_pages},
         "trace_s": round(time.perf_counter() - t0, 1), "rows": []}

    def save():
        out_path.write_text(json.dumps(R, indent=2))

    rng = np.random.default_rng(a.seed)
    for x in ratios:
        cap = max(1, int(lay.total_pages / x))
        row = {"ratio": x, "capacity_pages": cap}
        seq = list(range(800))
        row["empty"] = round(faults_per_query(LRU(cap), qpages, seq, 400), 4)
        row["harness"] = round(faults_per_query(LRU(cap, pre), qpages, seq, 400), 4)
        c = LRU(cap, pre)
        f = np.array([c.run(qpages[q]) for q in range(min(1000, len(qpages)))], dtype=float)
        first = max(1, round(EC2_QPS[x][0] * MEASURE_S * pools[0] / EC2_POOL)) if x in EC2_QPS else 28
        row["after_prewarm"] = {"first_queries": first, "first_mean": round(float(f[:first].mean()), 2),
                                "blocks_of_100": [round(float(f[i:i + 100].mean()), 2) for i in range(0, len(f), 100)]}
        for tier, qps in zip((3000, 12000), EC2_QPS.get(x, (None, None))):
            if qps is None:
                continue
            for P in pools:
                scale = P / EC2_POOL
                nw = max(1, round(qps * WARM_S * scale))
                nm = max(1, round(qps * MEASURE_S * scale))
                reps = min(50, math.ceil(TARGET_MEASURED / nm))
                vals = []
                for _ in range(reps):
                    order = rng.integers(0, P, size=nw + nm).tolist()
                    vals.append(faults_per_query(LRU(cap, pre), qpages, order, nw))
                f = float(np.mean(vals))
                row[f"pool{P}_iops{tier}"] = {"warm_queries": nw, "measured_queries": nm, "reps": reps,
                                              "faults_per_query": round(f, 4),
                                              "ceiling_qps": round(tier / f, 2) if f > 0 else None,
                                              "measured_qps": qps,
                                              "measured_share_of_ceiling": round(qps * f / tier, 4)}
        R["rows"].append(row)
        save()
        print(json.dumps(row), flush=True)
    R["seconds"] = round(time.perf_counter() - t0, 1)
    save()
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
