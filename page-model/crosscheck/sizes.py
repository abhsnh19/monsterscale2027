"""Bytes per row of the pgvector page model at the row counts the pgvector harness measured.

    python -I crosscheck/sizes.py [--graph GRAPH.hnswg] [--out results/pgvector-sizes.json]

For each of its two datasets (4M x 256, its `main` profile; 500K x 1536, dbpedia) this writes
the model's index, heap and TOAST bytes per row and relation sizes, its measured bytes per row
(ec2/size.py), how many tuples share a page, and the free-space-map and visibility-map pages
the model leaves out. Levels are drawn as a build draws them: the first draw of the seed-1 rng
for each node in insertion order. With --graph (a 4M x 256 .hnswg), the d=256 draws are checked
against that graph's levels.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from crosscheck import peer  # noqa: E402
from hnsw_cliff.hnsw import HNSW  # noqa: E402
from hnsw_cliff.layout import PG_PAGE, PG_PAGE_HEADER, make_layouts, pg_heap_row  # noqa: E402

# PostgreSQL's free-space map is a three-level tree of pages (root, one level, leaves); a leaf
# covers NodesPerPage - NonLeafNodesPerPage heap pages (fsm_internals.h). The visibility map
# keeps two bits per heap page.
FSM_HEAP_PAGES_PER_LEAF = (PG_PAGE - PG_PAGE_HEADER - 4) - (PG_PAGE // 2 - 1)
VM_HEAP_PAGES_PER_PAGE = (PG_PAGE - PG_PAGE_HEADER) * 4


def levels(n: int, M: int = 16, seed: int = 1) -> np.ndarray:
    h = HNSW(8, M=M, ef_construction=64, seed=seed, metric="cosine")
    return np.array([int(-math.log(h.rng.uniform()) * h.mult) for _ in range(n)], dtype=np.int64)


def fsm_vm_pages(heap_pages: int) -> dict:
    """Pages in the two forks a VACUUM writes for a heap of heap_pages (up to 4,069^2 of them)."""
    leaves = -(-heap_pages // FSM_HEAP_PAGES_PER_LEAF)
    fsm = leaves + -(-leaves // FSM_HEAP_PAGES_PER_LEAF) + 1 if leaves else 0
    vm = -(-heap_pages // VM_HEAP_PAGES_PER_PAGE)
    return {"fsm_pages": fsm, "vm_pages": vm, "bytes": (fsm + vm) * PG_PAGE}


def page_counts(d: int, M: int = 16, n: int = 6_000) -> dict:
    """Most common number of element tuples per index page and rows per heap page."""
    lay = make_layouts(n, d, M, levels=levels(n, M))["pgvector"]

    def mode(a):
        return int(np.bincount(np.bincount(np.asarray(a))).argmax())

    return {"elements_per_index_page": mode(lay.elem_page - lay.index_base),
            "neighbor_tuple_on_element_page": float(np.mean(lay.nbr_page == lay.elem_page)),
            "rows_per_heap_page": mode(lay.heap_page - lay.heap_base),
            "toast_chunks_per_row": len(pg_heap_row(d)[1])}


def dataset(d: int, M: int = 16, lv: np.ndarray | None = None) -> dict:
    label, n, deck_sizes = peer.DATASETS[d]
    lay = make_layouts(n, d, M, levels=levels(n, M) if lv is None else lv)["pgvector"]
    s = lay.sizes()
    bpr = s["bytes_per_row"]
    total = sum(bpr.values())
    heap_pages = int(s["heap_bytes"] // PG_PAGE)
    return {"label": label, "rows": n, "d": d, "M": M,
            "bytes_per_row": bpr, "bytes_per_row_total": total,
            "relation_bytes": {"index": s["index_bytes"], "heap": s["heap_bytes"], "toast": s["toast_bytes"],
                               "total": s["index_bytes"] + s["heap_bytes"] + s["toast_bytes"]},
            "measured_bytes_per_row": peer.MEASURED_BPR[d],
            "gap": (total - peer.MEASURED_BPR[d]) / peer.MEASURED_BPR[d],
            "deck_sizes": deck_sizes,
            "heap_pages": heap_pages,
            "fsm_vm": fsm_vm_pages(heap_pages),
            **page_counts(d, M)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--graph", help="a 4M x 256 .hnswg whose levels the d=256 draws must equal")
    ap.add_argument("--out", default=str(HERE / "results" / "pgvector-sizes.json"))
    a = ap.parse_args(argv)
    lv256 = levels(peer.DATASETS[256][1])
    checked = None
    if a.graph:
        sys.path.insert(0, str(HERE / "crosscheck"))
        from slide14 import graph_levels
        g, glv = graph_levels(a.graph)
        if g["n"] != len(lv256) or not np.array_equal(glv, lv256):
            raise SystemExit(f"{a.graph}: its levels differ from the seed-1 draws")
        checked = Path(a.graph).name
    out = {"levels": "seed-1 draws in insertion order", "levels_checked_against": checked,
           "fsm_heap_pages_per_leaf": FSM_HEAP_PAGES_PER_LEAF, "vm_heap_pages_per_page": VM_HEAP_PAGES_PER_PAGE,
           "datasets": {str(d): dataset(d, lv=lv256 if d == 256 else None) for d in (256, 1536)}}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    for d, r in out["datasets"].items():
        print(d, r["label"], {k: round(v, 3) for k, v in r["bytes_per_row"].items()}, f"gap {r['gap']:+.2%}",
              r["fsm_vm"], r["elements_per_index_page"], r["rows_per_heap_page"], r["toast_chunks_per_row"])
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
