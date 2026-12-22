"""Where each link list and vector sits on disk.

Three layouts. The deck uses the first two without saying so; the third is
the database the pgvector harness (github.com/abhsnh19/monsterscale2027)
measures, so the two harnesses can be compared on the same axis.

colocated  hnswlib's data_level0_memory_: one record per node,
           [link count u32][2M link ids u32][vector][label u64].
           Reading a node's links and reading its vector touch the same record.
split      Lucene-style: every vector in one region (the .vec file), every
           layer-0 link list in another (the .vex file), the graph region
           starting on a page boundary. The graph is a separate 4%.
pgvector   PostgreSQL 8 KiB pages. The HNSW index holds, per node, an element
           tuple (vector plus heap pointers) and a neighbour tuple (all layers'
           links), placed by hnswbuild.c so the two share a page when they fit.
           The table `vec (id int, emb vector(d))` adds the heap, and TOAST when
           the vector is too wide to stay inline. A query reads the metapage,
           element and neighbour tuples (upper layers included: they live in the
           neighbour tuple), and the heap tuple of each of its k results.
           The page total is index + heap + TOAST, the working set the pgvector
           harness divides by the memory limit.

Upper-layer link lists are left out of the page trace in colocated and split. hnswlib
keeps them in a separate malloc (linkLists_) of about 4.5 B per node at M=16,
and Lucene's upper levels are a similarly small part of .vex. They are treated
as always resident.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .formula import LABEL, level0_links_bytes
from .hnsw import KIND_HEAP, KIND_LINKS, KIND_UPPER, KIND_VECTOR

PAGE = 4096


@dataclass(frozen=True)
class Layout:
    name: str
    n: int
    d: int
    M: int
    page: int = PAGE

    @property
    def links_bytes(self) -> int:
        return level0_links_bytes(self.M)

    @property
    def vec_bytes(self) -> int:
        return 4 * self.d

    # subclasses fill these in
    def link_offset(self, nodes: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def vector_offset(self, nodes: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    @property
    def total_bytes(self) -> int:  # pragma: no cover
        raise NotImplementedError

    @property
    def total_pages(self) -> int:
        return -(-self.total_bytes // self.page)

    def graph_pages(self) -> np.ndarray:
        """Pages that hold only link lists (empty for colocated)."""
        return np.empty(0, dtype=np.int64)

    def pages_for_trace(self, trace) -> np.ndarray:
        """Page ids touched by a search trace, in access order."""
        if not trace:
            return np.empty(0, dtype=np.int64)
        arr = np.asarray(trace, dtype=np.int64)
        kinds, nodes = arr[:, 0], arr[:, 1]
        keep = (kinds == KIND_LINKS) | (kinds == KIND_VECTOR)
        kinds, nodes = kinds[keep], nodes[keep]
        is_link = kinds == KIND_LINKS
        off = np.where(is_link, self.link_offset(nodes), self.vector_offset(nodes))
        length = np.where(is_link, self.links_bytes, self.vec_bytes)
        first = off // self.page
        last = (off + length - 1) // self.page
        span = last - first + 1
        if (span == 1).all():
            return first
        rep = np.repeat(first, span)
        step = np.arange(len(rep)) - np.repeat(np.cumsum(span) - span, span)
        return rep + step


class ColocatedLayout(Layout):
    def __init__(self, n: int, d: int, M: int, page: int = PAGE):
        super().__init__("colocated", n, d, M, page)

    @property
    def record_bytes(self) -> int:
        return self.links_bytes + self.vec_bytes + LABEL

    def link_offset(self, nodes):
        return np.asarray(nodes, dtype=np.int64) * self.record_bytes

    def vector_offset(self, nodes):
        return np.asarray(nodes, dtype=np.int64) * self.record_bytes + self.links_bytes

    @property
    def total_bytes(self) -> int:
        return self.n * self.record_bytes


class SplitLayout(Layout):
    def __init__(self, n: int, d: int, M: int, page: int = PAGE, name: str = "split"):
        super().__init__(name, n, d, M, page)

    @property
    def graph_base(self) -> int:
        vec_end = self.n * self.vec_bytes
        return -(-vec_end // self.page) * self.page

    def link_offset(self, nodes):
        return self.graph_base + np.asarray(nodes, dtype=np.int64) * self.links_bytes

    def vector_offset(self, nodes):
        return np.asarray(nodes, dtype=np.int64) * self.vec_bytes

    @property
    def total_bytes(self) -> int:
        return self.graph_base + self.n * self.links_bytes

    def graph_pages(self) -> np.ndarray:
        return np.arange(self.graph_base // self.page, self.total_pages, dtype=np.int64)


# ---------------------------------------------------------------- pgvector
# PostgreSQL 18 storage/bufpage.h, access/htup_details.h, access/heaptoast.h and
# pgvector 0.8 src/hnsw.h. Sizes assume an 8 KiB block and 8-byte MAXALIGN.
PG_PAGE = 8192
PG_PAGE_HEADER = 24          # SizeOfPageHeaderData
PG_ITEMID = 4                # sizeof(ItemIdData)
PG_HNSW_SPECIAL = 8          # MAXALIGN(sizeof(HnswPageOpaqueData)): nextblkno u32, unused u16, page_id u16
PG_HEAP_HEADER = 24          # MAXALIGN(SizeofHeapTupleHeader) with no null bitmap
PG_MAX_HEAP_TUPLES = 291     # MaxHeapTuplesPerPage at 8 KiB
TOAST_TUPLE_THRESHOLD = 2032
TOAST_MAX_CHUNK_SIZE = 1996
TOAST_POINTER = 18           # VARHDRSZ_EXTERNAL + sizeof(varatt_external)
HNSW_ELEMENT_HEADER = 72     # offsetof(HnswElementTupleData, data): 4 flag bytes, 10 heap tids, neighbour tid, u16
HNSW_NEIGHBOR_HEADER = 4     # offsetof(HnswNeighborTupleData, indextids): type, version, u16 count
ITEMPOINTER = 6              # sizeof(ItemPointerData)


def maxalign(x: int) -> int:
    return (x + 7) & ~7


def pg_vector_varlena(d: int) -> int:
    """VARSIZE of a pgvector `vector`: int32 header, int16 dim, int16 unused, d floats."""
    return 8 + 4 * d


def pg_element_tuple_bytes(d: int) -> int:
    return maxalign(HNSW_ELEMENT_HEADER + pg_vector_varlena(d))


def pg_neighbor_tuple_bytes(level: int, M: int) -> int:
    """(level + 2) * M slots: 2M on layer 0 and M on each upper layer."""
    return maxalign(HNSW_NEIGHBOR_HEADER + (level + 2) * M * ITEMPOINTER)


def pg_heap_row(d: int) -> tuple[int, list[int]]:
    """Heap tuple bytes (aligned) and the TOAST chunk lengths for one row of vec (id int, emb vector(d))."""
    raw = PG_HEAP_HEADER + 4 + pg_vector_varlena(d)          # id at 24, vector int-aligned at 28
    if raw <= TOAST_TUPLE_THRESHOLD:
        return maxalign(raw), []
    left, chunks = pg_vector_varlena(d), []                 # pgvector declares STORAGE external: stored uncompressed
    while left > 0:
        chunks.append(min(left, TOAST_MAX_CHUNK_SIZE))
        left -= chunks[-1]
    return maxalign(PG_HEAP_HEADER + 4 + TOAST_POINTER), chunks


def pg_toast_tuple_bytes(chunk: int) -> int:
    hdr = 4 if chunk + 1 > 127 else 1                       # short varlena for small chunks
    return maxalign(PG_HEAP_HEADER + 4 + 4 + hdr + chunk)  # chunk_id oid, chunk_seq int4, chunk_data bytea


class _PageFill:
    """Line pointers grow up from the header, tuples grow down from the special space."""

    def __init__(self, special: int, first_block: int):
        self.special = special
        self.block = first_block
        self.items = 0
        self._reset()

    def _reset(self) -> None:
        self.lower = PG_PAGE_HEADER
        self.upper = PG_PAGE - self.special
        self.items = 0

    def free(self) -> int:
        """PageGetFreeSpace: room left after one more line pointer."""
        return max(self.upper - self.lower - PG_ITEMID, 0)

    def new_page(self) -> None:
        self.block += 1
        self._reset()

    def add(self, size: int) -> tuple[int, int, int]:
        """Place a tuple; returns (block, byte offset in page, 1-based item number)."""
        self.lower += PG_ITEMID
        self.upper -= size
        self.items += 1
        return self.block, self.upper, self.items


def _pack_heap(sizes) -> tuple[list[tuple[int, int, int]], int]:
    """Sequential heap fill at fillfactor 100, as COPY does. Returns placements and page count."""
    pf = _PageFill(0, 0)
    out = []
    for s in sizes:
        if pf.free() < s or pf.items >= PG_MAX_HEAP_TUPLES:
            pf.new_page()
        out.append(pf.add(s))
    return out, (pf.block + 1) if out else 0


class PgvectorLayout(Layout):
    """Page model of a pgvector HNSW index plus its table.

    Global page ids run TOAST, then heap, then index, which is also the order
    the pgvector harness prewarms them in (heap, then index last), so the LRU
    preload leaves the index most recent. Within the index, block 0 is the
    metapage and nodes are written newest first: hnswbuild.c's CreateGraphPages
    walks the in-memory element list, which AddElementInMemory prepends to.
    That order is an assumption for parallel builds, which interleave workers.
    """

    def __init__(self, n: int, d: int, M: int, levels, name: str = "pgvector"):
        super().__init__(name, n, d, M, PG_PAGE)
        levels = np.asarray(levels, dtype=np.int64)
        if len(levels) != n:
            raise ValueError("levels must have one entry per node")
        self.levels = levels
        e_size = pg_element_tuple_bytes(d)
        max_size = PG_PAGE - PG_PAGE_HEADER - PG_HNSW_SPECIAL - PG_ITEMID   # HNSW_MAX_SIZE
        elem = np.zeros((n, 3), dtype=np.int64)    # block, offset, item number within the index relation
        nbr = np.zeros((n, 3), dtype=np.int64)
        pf = _PageFill(PG_HNSW_SPECIAL, 1)
        for node in range(n - 1, -1, -1):
            n_size = pg_neighbor_tuple_bytes(int(levels[node]), M)
            combined = e_size + n_size + PG_ITEMID
            if pf.free() < e_size or (combined <= max_size and pf.free() < combined):
                if pf.items:
                    pf.new_page()
            elem[node] = pf.add(e_size)
            if pf.free() < n_size:
                pf.new_page()
            nbr[node] = pf.add(n_size)
        self.index_pages = pf.block + 1 if n else 1
        heap_size, chunks = pg_heap_row(d)
        self.heap_tuple_bytes = heap_size
        self.toast_chunks = chunks
        heap, self.heap_pages = _pack_heap([heap_size] * n)
        toast, self.toast_pages = _pack_heap([pg_toast_tuple_bytes(c) for _ in range(n) for c in chunks])
        self.toast_place = np.asarray(toast, dtype=np.int64).reshape(-1, 3) if toast else np.zeros((0, 3), np.int64)
        self.heap_place = np.asarray(heap, dtype=np.int64).reshape(-1, 3)
        self.elem_place, self.nbr_place = elem, nbr
        self.heap_base = self.toast_pages
        self.index_base = self.toast_pages + self.heap_pages
        self.elem_page = self.index_base + elem[:, 0]
        self.nbr_page = self.index_base + nbr[:, 0]
        self.heap_page = self.heap_base + self.heap_place[:, 0]

    @property
    def total_pages(self) -> int:
        return self.toast_pages + self.heap_pages + self.index_pages

    @property
    def total_bytes(self) -> int:
        return self.total_pages * self.page

    def sizes(self) -> dict:
        n = max(self.n, 1)
        return {"index_bytes": self.index_pages * PG_PAGE, "heap_bytes": self.heap_pages * PG_PAGE,
                "toast_bytes": self.toast_pages * PG_PAGE,
                "bytes_per_row": {"index": self.index_pages * PG_PAGE / n, "heap": self.heap_pages * PG_PAGE / n,
                                  "toast": self.toast_pages * PG_PAGE / n},
                "element_tuple_bytes": pg_element_tuple_bytes(self.d),
                "neighbor_tuple_bytes_level0": pg_neighbor_tuple_bytes(0, self.M),
                "heap_tuple_bytes": self.heap_tuple_bytes, "toast_chunks_per_row": len(self.toast_chunks)}

    def pages_for_trace(self, trace) -> np.ndarray:
        """Metapage, then one page per tuple read, in access order."""
        meta = np.array([self.index_base], dtype=np.int64)
        if not trace:
            return meta
        arr = np.asarray(trace, dtype=np.int64)
        kinds, nodes = arr[:, 0], arr[:, 1]
        pages = np.where(kinds == KIND_VECTOR, self.elem_page[nodes],
                         np.where(kinds == KIND_HEAP, self.heap_page[nodes], self.nbr_page[nodes]))
        return np.concatenate([meta, pages])


def make_layouts(n: int, d: int, M: int, page: int = PAGE, levels=None) -> dict[str, Layout]:
    out: dict[str, Layout] = {
        "colocated": ColocatedLayout(n, d, M, page),
        "split": SplitLayout(n, d, M, page),
    }
    if levels is not None:
        out["pgvector"] = PgvectorLayout(n, d, M, levels)
    return out


__all__ = [
    "PAGE",
    "Layout",
    "ColocatedLayout",
    "SplitLayout",
    "PgvectorLayout",
    "make_layouts",
    "KIND_LINKS",
    "KIND_VECTOR",
    "KIND_UPPER",
]
