"""Bytes per vector in an hnswlib index, and how many vectors fit in RAM.

Every constant below is read from nmslib/hnswlib, hnswlib/hnswalg.h at commit
ca42672 (master since 14 Sep 2026, checked 18 Dec 2026). The line number is next
to each one. The one figure that is not in the source is the hash-map entry size,
marked ESTIMATE.
"""

from __future__ import annotations

import math

TABLEINT = 4  # tableint = unsigned int
LINKLISTSIZE = 4  # linklistsizeint = unsigned int
LABEL = 8  # labeltype = size_t
POINTER = 8  # linkLists_ = malloc(sizeof(void *) * max_elements_), l.145
INT = 4  # element_levels_ = std::vector<int>(max_elements), l.878
VISITED_SLOT = 2  # VisitedListPool(1, max_elements), vl_type = unsigned short, l.139
# link_list_locks_(max_elements), l.103: one std::mutex per element.
MUTEX = {"linux-glibc": 40, "macos-libc++": 64}
# label_lookup_ is std::unordered_map<labeltype, tableint>, l.66. A libstdc++
# node holds next pointer + key + value (8 + 8 + 4, padded to 24) plus one
# bucket pointer. ESTIMATE: allocator overhead and load factor move this.
HASH_ENTRY_ESTIMATE = 32

ENCODINGS = ("float32", "int8", "binary")


def vector_bytes(d: int, encoding: str = "float32") -> int:
    if encoding == "float32":
        return 4 * d
    if encoding == "int8":
        return d
    if encoding == "binary":
        return math.ceil(d / 8)
    raise ValueError(f"unknown encoding {encoding!r}")


def level0_links_bytes(M: int) -> int:
    """size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint), l.119 and l.126."""
    return 2 * M * TABLEINT + LINKLISTSIZE


def level0_record_bytes(d: int, M: int, encoding: str = "float32") -> int:
    """size_data_per_element_ = size_links_level0_ + data_size_ + sizeof(labeltype), l.127.

    For float32 this is the deck's 4d + 8M + 12.
    """
    return level0_links_bytes(M) + vector_bytes(d, encoding) + LABEL


def faiss_bytes(d: int, M: int, encoding: str = "float32") -> int:
    """The FAISS wiki's (d * 4 + M * 2 * 4), with the vector term swapped for other encodings."""
    return vector_bytes(d, encoding) + 2 * M * 4


def upper_layer_bytes(M: int) -> float:
    """Expected bytes of upper-layer links per element.

    Levels are drawn with mult_ = 1/ln(M) (l.152), so P(level >= l) = M**-l and the
    expected number of upper levels is 1/(M-1). Each costs size_links_per_element_
    = maxM_ * 4 + 4 (l.151).
    """
    return (M * TABLEINT + LINKLISTSIZE) / (M - 1)


def bookkeeping_bytes(platform: str = "linux-glibc", search_threads: int = 1) -> float:
    """Per-element allocations outside the level-0 block."""
    return MUTEX[platform] + POINTER + INT + HASH_ENTRY_ESTIMATE + VISITED_SLOT * search_threads


def full_bytes(d: int, M: int, platform: str = "linux-glibc", search_threads: int = 1) -> float:
    return level0_record_bytes(d, M) + upper_layer_bytes(M) + bookkeeping_bytes(platform, search_threads)


def capacity(ram_bytes: float, per_vector: float) -> int:
    return int(ram_bytes // per_vector)


def quantization_rows(d: int = 768, M: int = 16) -> list[dict]:
    """The slide-16 table under both conventions (hnswlib with +12, FAISS without)."""
    variants = [
        ("float32", d, "float32"),
        ("int8 scalar", d, "int8"),
        ("Matryoshka 256d float32", 256, "float32"),
        ("binary", d, "binary"),
    ]
    base_h = level0_record_bytes(d, M)
    base_f = faiss_bytes(d, M)
    graph = 2 * M * TABLEINT
    rows = []
    for name, dim, enc in variants:
        h = level0_record_bytes(dim, M, enc)
        f = faiss_bytes(dim, M, enc)
        rows.append(
            {
                "variant": name,
                "hnswlib_bytes": h,
                "hnswlib_graph_share": graph / h,
                "hnswlib_ratio": base_h / h,
                "faiss_bytes": f,
                "faiss_graph_share": graph / f,
                "faiss_ratio": base_f / f,
            }
        )
    return rows


def summary(d: int = 768, M: int = 16, ram_gib: float = 128.0, search_threads: int = 1) -> dict:
    ram = ram_gib * 2**30
    rec = level0_record_bytes(d, M)
    out = {
        "d": d,
        "M": M,
        "ram_gib": ram_gib,
        "level0_record_bytes": rec,
        "vector_share": vector_bytes(d) / rec,
        "graph_share": 2 * M * TABLEINT / rec,
        "upper_layer_bytes": upper_layer_bytes(M),
        "capacity_level0_only": capacity(ram, rec),
        "quantization": quantization_rows(d, M),
    }
    for plat in MUTEX:
        full = full_bytes(d, M, plat, search_threads)
        out[f"full_bytes_{plat}"] = full
        out[f"capacity_full_{plat}"] = capacity(ram, full)
    return out
