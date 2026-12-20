"""Disk reads per query at the memory limits of the pgvector harness's local runs (deck slide 14).

usage: python -I crosscheck/slide14.py GRAPH PAGES [--ef 40] [--seed 7] [--out results]

GRAPH  the graph `run` built on the pgvector harness's data/main folder, written by its own
       prepare("main"): 4,000,000 x 256, 4,000 clusters, 20,000 uniform probes
PAGES  the pgvector-layout page streams of all 20,000 probes, in probe order:
           hnsw-cliff run --data DATA --graph GRAPH --queries 10000 --dump-pages PAGES

Each arm of their local sweep (harness/sweep.py and config.yaml at 891e31f)
  1. sets the container's memory limit to working set / ratio, in whole MiB (limit_for), where
     the working set is index + heap + TOAST bytes; shared_buffers, 512 MB in every arm,
     comes out of that limit
  2. starts from a fresh copy with empty caches and runs pg_prewarm('vec', 'read'), then
     pg_prewarm('vec_emb_idx', 'read'); 'read' fills the page cache, not shared_buffers
  3. runs pgbench with 8 clients for 30 s, then measures 60 s; every query is a draw, with
     replacement, from the 20,000 probes
  4. reports disk KB per query: sectors read on the data device x 512 / 1024 / transactions.
Here a disk read is one 8 KiB page, so the model's disk KB per query is 8 x its reads.

Two caches, exact LRU over 8 KiB pages, both loaded the way step 2 loads them:
  page cache  (limit - shared_buffers) pages; every page access goes to it
  two tiers   shared_buffers (65,536 pages) in front of that page cache; only its misses
              reach the page cache, so a page can sit in both
Each replays the arm's own draws (its measured QPS x 30 s, then x 60 s) and, to compare,
probes that never repeat (10,000 warm-up, then 10,000 measured). Not modelled: kernel
readahead, other memory charged to the cgroup, Postgres's clock-sweep replacement, and how
pgvector's own graph differs from this one. Results are saved after every arm.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from crosscheck import peer  # noqa: E402
from hnsw_cliff import formats  # noqa: E402
from hnsw_cliff.layout import PG_PAGE, make_layouts  # noqa: E402

MIB = 1024 * 1024
SB_2GB_MIB = 2048  # the footnote's second shared_buffers size, replayed at 2x


def limit_mib(working_set: int, ratio: float) -> int:
    """One arm's container memory limit (their sweep.limit_for)."""
    return max(int(working_set / ratio / MIB), peer.MIN_LIMIT_MIB)


def page_cache_pages(limit: int, sb_mib: int = peer.SHARED_BUFFERS_MIB) -> int:
    """8 KiB pages left for the page cache once shared_buffers is out of the limit."""
    return (limit - sb_mib) * MIB // PG_PAGE


def graph_levels(path) -> tuple[dict, np.ndarray]:
    """A .hnswg graph's header and level draws, without its link lists (1.2 GB at 4M rows)."""
    with open(path, "rb") as f:
        head = formats._GRAPH_HEADER.unpack(f.read(formats._GRAPH_HEADER.size))
        magic, ver, M, efc, d, n = head[:6]
        if magic != formats.GRAPH_MAGIC or ver != formats.GRAPH_VERSION:
            raise ValueError(f"{path}: not a version-{formats.GRAPH_VERSION} .hnswg file")
        levels = np.frombuffer(f.read(4 * n), dtype="<i4").astype(np.int64)
    return {"M": M, "efc": efc, "d": d, "n": n}, levels


def prewarm_order(lay) -> list[int]:
    """pg_prewarm('vec', 'read') then pg_prewarm('vec_emb_idx', 'read'): block order, no TOAST."""
    return [*range(lay.heap_base, lay.heap_base + lay.heap_pages),
            *range(lay.index_base, lay.index_base + lay.index_pages)]


def replay(streams, order, warm: int, pc_pages: int, preload, sb_pages: int = 0, index_base: int = 0) -> dict:
    """Run the probes in `order` through an LRU page cache of pc_pages, loaded with `preload`
    (oldest first), behind an LRU shared_buffers of sb_pages if sb_pages > 0.

    The first `warm` queries are not counted. Per measured query: disk reads (page cache
    misses) and shared_buffers reads (its misses; every access when there is none), and the
    share of index accesses (pages from index_base on) that hit shared_buffers."""
    pc = OrderedDict.fromkeys(preload[-pc_pages:] if pc_pages < len(preload) else preload)
    sb: OrderedDict = OrderedDict()
    pc_move, pc_pop, sb_move, sb_pop = pc.move_to_end, pc.popitem, sb.move_to_end, sb.popitem
    disk = sb_reads = idx_hits = idx_acc = 0
    for i, q in enumerate(order):
        d0 = r0 = h0 = a0 = 0
        for p in streams[q]:
            if sb_pages:
                is_index = p >= index_base
                a0 += is_index
                if p in sb:
                    sb_move(p)
                    h0 += is_index
                    continue
                sb[p] = None
                if len(sb) > sb_pages:
                    sb_pop(last=False)
            r0 += 1
            if p in pc:
                pc_move(p)
            else:
                pc[p] = None
                if len(pc) > pc_pages:
                    pc_pop(last=False)
                d0 += 1
        if i >= warm:
            disk, sb_reads, idx_hits, idx_acc = disk + d0, sb_reads + r0, idx_hits + h0, idx_acc + a0
    n = max(1, len(order) - warm)
    return {"disk_reads": round(disk / n, 3), "sb_reads": round(sb_reads / n, 1),
            "sb_index_hit_ratio": round(idx_hits / idx_acc, 4) if idx_acc else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("graph")
    ap.add_argument("pages")
    ap.add_argument("--ef", type=int, default=peer.EF_SEARCH, help="ef the page streams were traced at")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args(argv)
    t0 = time.perf_counter()

    g, levels = graph_levels(a.graph)
    n, d, M = g["n"], g["d"], g["M"]
    lay = make_layouts(n, d, M, levels=levels)["pgvector"]
    streams = [s.tolist() for s in formats.read_pages(a.pages)]
    P = len(streams)
    if P != peer.POOL_PROBES:
        raise SystemExit(f"{a.pages}: {P} page streams, their pool has {peer.POOL_PROBES:,} probes")
    acc = np.array([len(s) for s in streams], dtype=float)
    heap = np.array([sum(1 for p in s if p < lay.index_base) for s in streams], dtype=float)
    W = lay.total_pages * PG_PAGE
    sb = peer.SHARED_BUFFERS_MIB * MIB // PG_PAGE
    pre = prewarm_order(lay)
    out_path = Path(a.out) / f"slide14-n{n}-d{d}-ef{a.ef}.json"
    R = {"config": {"graph": Path(a.graph).name, "pages": Path(a.pages).name, "n": n, "d": d, "M": M,
                    "ef": a.ef, "seed": a.seed, "probes": P, "peer_commit": peer.COMMIT,
                    "shared_buffers_mib": peer.SHARED_BUFFERS_MIB, "warmup_s": peer.WARMUP_S,
                    "measure_s": peer.MEASURE_S},
         "sizes": lay.sizes(), "working_set_bytes": W,
         "pages": {"total": lay.total_pages, "index": lay.index_pages, "heap": lay.heap_pages,
                   "toast": lay.toast_pages, "shared_buffers": sb},
         "accesses_per_query": {"mean": round(float(acc.mean()), 1), "p50": float(np.percentile(acc, 50)),
                                "p99": float(np.percentile(acc, 99)), "index": round(float((acc - heap).mean()), 1),
                                "heap": round(float(heap.mean()), 2)},
         "rows": []}

    def save():
        R["seconds"] = round(time.perf_counter() - t0, 1)
        out_path.write_text(json.dumps(R, indent=2))

    save()
    rng = np.random.default_rng(a.seed)
    fresh, half = list(range(P)), P // 2
    for ratio, m in peer.SLIDE14.items():
        lim = limit_mib(W, ratio)
        pc = page_cache_pages(lim)
        nw, nm = round(m["qps"] * peer.WARMUP_S), round(m["qps"] * peer.MEASURE_S)
        draws = rng.integers(0, P, size=nw + nm).tolist()
        seen, repeats = set(draws[:nw]), 0
        for q in draws[nw:]:
            repeats += q in seen
            seen.add(q)
        row = {"ratio": ratio, "limit_mib": lim, "page_cache_pages": pc,
               "working_set_over_page_cache": round(lay.total_pages / pc, 4),
               "index_over_page_cache": round(lay.index_pages / pc, 4),
               "measured": m, "measured_disk_reads": round(m["disk_kb"] * 1024 / PG_PAGE, 3),
               "warm_queries": nw, "measured_queries": nm,
               "probes_run_in_warmup": round(len(set(draws[:nw])) / P, 3),
               "measured_queries_repeating": round(repeats / nm, 3),
               "fits": pc >= lay.total_pages}
        if not row["fits"]:
            for name, order, warm in (("pool", draws, nw), ("new_probes", fresh, half)):
                row[name] = {"page_cache": replay(streams, order, warm, pc, pre),
                             "two_tiers": replay(streams, order, warm, pc, pre, sb, lay.index_base)}
                print(f"  {ratio}x {name}: {json.dumps(row[name])}", flush=True)
            if ratio == 2.0:
                sb2 = SB_2GB_MIB * MIB // PG_PAGE
                row["two_tiers_sb2gb"] = replay(streams, draws, nw, page_cache_pages(lim, SB_2GB_MIB), pre, sb2,
                                                lay.index_base)
            row["measured_over_model"] = {k: round(row["measured_disk_reads"] / row["pool"][k]["disk_reads"], 3)
                                          if row["pool"][k]["disk_reads"] else None
                                          for k in ("page_cache", "two_tiers")}
        R["rows"].append(row)
        save()
        print(json.dumps({k: v for k, v in row.items() if k not in ("pool", "new_probes")}), flush=True)
    save()
    print(f"wrote {out_path} in {R['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
