import struct

import numpy as np
import pytest

from hnsw_cliff import formats, formula
from hnsw_cliff.cli import load_dataset, write_dataset
from hnsw_cliff.data import brute_force_topk, make_dataset, pgvh_corpus, pgvh_probes, skew_name
from hnsw_cliff.hnsw import HNSW, KIND_HEAP, KIND_LINKS, KIND_UPPER, KIND_VECTOR, SplitMix64
from hnsw_cliff.layout import (PG_PAGE, ColocatedLayout, PgvectorLayout, SplitLayout, pg_element_tuple_bytes,
                               pg_heap_row, pg_neighbor_tuple_bytes)
from hnsw_cliff.pageio import UncachedReader, index_bytes, write_index
from hnsw_cliff.replay import COLD, FaultModel, lru_faults, stack_distances


# ------------------------------------------------------------------ formula
def test_deck_formula_numbers():
    assert formula.level0_record_bytes(768, 16) == 3212
    assert formula.faiss_bytes(768, 16) == 3200
    s = formula.summary(768, 16, 128)
    assert round(s["vector_share"] * 100, 1) == 95.6
    assert round(s["graph_share"] * 100, 1) == 4.0
    assert round(s["capacity_level0_only"] / 1e6, 1) == 42.8
    assert round(formula.upper_layer_bytes(16), 1) == 4.5


def test_bookkeeping_lowers_capacity():
    s = formula.summary(768, 16, 128)
    assert round(s["capacity_full_linux-glibc"] / 1e6, 1) == 41.6
    assert s["capacity_full_macos-libc++"] < s["capacity_full_linux-glibc"]


def test_quantization_table_both_conventions():
    rows = {r["variant"]: r for r in formula.quantization_rows(768, 16)}
    assert [rows[v]["faiss_bytes"] for v in rows] == [3200, 896, 1152, 224]
    assert [rows[v]["hnswlib_bytes"] for v in rows] == [3212, 908, 1164, 236]
    b = rows["binary"]
    assert round(b["faiss_ratio"], 1) == 14.3 and round(b["faiss_graph_share"] * 100) == 57
    assert round(b["hnswlib_ratio"], 1) == 13.6 and round(b["hnswlib_graph_share"] * 100) == 54


def test_formula_matches_hnswlib_header(tmp_path):
    hnswlib = pytest.importorskip("hnswlib")
    d, M, n = 96, 16, 200
    idx = hnswlib.Index(space="l2", dim=d)
    idx.init_index(max_elements=n, M=M, ef_construction=50)
    idx.add_items(np.random.default_rng(0).normal(size=(n, d)).astype(np.float32))
    path = tmp_path / "idx.bin"
    idx.save_index(str(path))
    header = path.read_bytes()[:32]
    _, max_elements, count, size_per_element = struct.unpack("<4Q", header)
    assert (max_elements, count) == (n, n)
    assert size_per_element == formula.level0_record_bytes(d, M)


# ------------------------------------------------------------------ hnsw
@pytest.fixture(scope="module")
def small():
    base, warm, meas = make_dataset(1500, 32, 60, seed=1)
    h = HNSW(32, M=8, ef_construction=48, seed=1)
    h.add_items(base)
    return base, warm, meas, h


def test_recall(small):
    base, _, meas, h = small
    truth = brute_force_topk(base, meas, 10)
    got = [h.search(q, k=10, ef=64) for q in meas]
    recall = np.mean([len(set(g) & set(t)) / 10 for g, t in zip(got, truth.tolist())])
    assert recall >= 0.9


def test_degree_caps(small):
    *_, h = small
    for node in range(h.n):
        assert len(h.links[node][0]) <= 2 * h.M
        for layer in range(1, h.levels[node] + 1):
            assert len(h.links[node][layer]) <= h.M
        assert node not in h.links[node][0]


def test_level_distribution(small):
    *_, h = small
    upper = np.mean(np.asarray(h.levels) >= 1)
    assert abs(upper - 1 / h.M) < 0.04  # P(level >= 1) = 1/M


def test_trace_kinds(small):
    _, _, meas, h = small
    tr = []
    h.search(meas[0], k=10, ef=32, trace=tr)
    kinds = {k for k, _ in tr}
    assert KIND_LINKS in kinds and KIND_VECTOR in kinds
    if h.max_level > 0:
        assert KIND_UPPER in kinds


def test_save_load_roundtrip(small, tmp_path):
    base, _, meas, h = small
    path = tmp_path / "g.hnswg"
    h.save(path)
    h2 = HNSW.load(path, base)
    assert h2.links == h.links and h2.levels == h.levels
    for q in meas[:10]:
        assert h.search(q, ef=32) == h2.search(q, ef=32)


def test_load_rejects_wrong_vectors(small, tmp_path):
    base, _, _, h = small
    path = tmp_path / "g.hnswg"
    h.save(path)
    with pytest.raises(ValueError):
        HNSW.load(path, base[:-1])


def test_splitmix64_matches_reference():
    # First outputs for seed 0 from the SplitMix64 reference (Vigna); the Rust twin checks the same values.
    r = SplitMix64(0)
    assert r.next_u64() == 0xE220A8397B1DCDAF
    assert r.next_u64() == 0x6E789E6AA1B965F4
    u = SplitMix64(1)
    assert all(0.0 < u.uniform() <= 1.0 for _ in range(1000))


def test_file_formats_roundtrip(tmp_path):
    x = np.arange(24, dtype=np.float32).reshape(4, 6) / 7
    formats.write_fvecs(tmp_path / "x.fvecs", x)
    assert np.array_equal(formats.read_fvecs(tmp_path / "x.fvecs"), x)
    streams = [np.array([3, 1, 2]), np.array([], dtype=np.int64), np.array([2**40])]
    formats.write_pages(tmp_path / "s.pages", streams)
    got = formats.read_pages(tmp_path / "s.pages")
    assert len(got) == 3 and all(np.array_equal(a, b) for a, b in zip(got, streams))
    with pytest.raises(ValueError):
        formats.read_graph(tmp_path / "x.fvecs")


def test_build_is_deterministic():
    base, _, _ = make_dataset(300, 16, 1, seed=3)
    a, b = HNSW(16, M=6, seed=9), HNSW(16, M=6, seed=9)
    a.add_items(base)
    b.add_items(base)
    assert a.links == b.links and a.levels == b.levels


# ------------------------------------------------------------------ layout
def test_colocated_offsets_match_hnswlib_record():
    lay = ColocatedLayout(n=10, d=768, M=16)
    assert lay.record_bytes == 3212
    assert lay.link_offset([1])[0] == 3212
    assert lay.vector_offset([1])[0] == 3212 + 132
    pages = lay.pages_for_trace([(KIND_LINKS, 1), (KIND_VECTOR, 1)])
    # links at 3212..3343 sit in page 0; the vector 3344..6415 spans pages 0 and 1
    assert pages.tolist() == [0, 0, 1]


def test_split_graph_region_is_page_aligned():
    lay = SplitLayout(n=10, d=768, M=16)
    assert lay.graph_base == 32768  # 10 * 3072 = 30720, rounded up to a page
    assert lay.graph_pages().tolist() == [8]
    assert lay.pages_for_trace([(KIND_LINKS, 9), (KIND_VECTOR, 0), (KIND_UPPER, 3)]).tolist() == [8, 0]


# ------------------------------------------------------------------ replay
def test_stack_distance_agrees_with_lru():
    rng = np.random.default_rng(4)
    pages = rng.zipf(1.3, size=3000) % 200
    sd = stack_distances(pages)
    for cap in (1, 5, 20, 80, 199, 250):
        assert np.array_equal(sd > cap, lru_faults(pages, cap))
    assert (sd[np.unique(pages, return_index=True)[1]] == COLD).all()


def test_fault_curve_shape(small):
    _, warm, meas, h = small
    lay = ColocatedLayout(h.n, h.dim, h.M)
    traces = []
    for q in np.concatenate([warm, meas]):
        tr = []
        h.search(q, ef=32, trace=tr)
        traces.append(lay.pages_for_trace(tr))
    model = FaultModel(traces, len(warm), lay.total_pages)
    rows = model.curve([1.0, 0.8, 0.5, 0.25, 0.1])
    assert rows[0]["faults_mean"] == 0  # whole index resident after preload
    means = [r["faults_mean"] for r in rows]
    assert means == sorted(means)  # smaller cache, more faults
    misses = model.misses(0.25, 5)
    assert sum(len(m) for m in misses) == pytest.approx(
        sum(np.bincount(model.qid[model._miss_mask(0.25)] - model.n_warm, minlength=model.n_measured)[:5])
    )


def test_pinned_graph_never_faults_and_needs_room(small):
    _, warm, meas, h = small
    lay = SplitLayout(h.n, h.dim, h.M)
    traces = []
    for q in np.concatenate([warm, meas]):
        tr = []
        h.search(q, ef=32, trace=tr)
        traces.append(lay.pages_for_trace(tr))
    graph = lay.graph_pages()
    model = FaultModel(traces, len(warm), lay.total_pages, pinned=graph)
    tiny = len(graph) / lay.total_pages / 2
    assert model.curve([tiny])[0]["feasible"] is False
    for m in model.misses(0.5):
        assert not np.isin(m, graph).any()


# ------------------------------------------------------------------ pageio
@pytest.mark.parametrize("cls", [ColocatedLayout, SplitLayout])
def test_index_file_decodes(small, tmp_path, cls):
    *_, h = small
    lay = cls(h.n, h.dim, h.M)
    path = tmp_path / f"{lay.name}.bin"
    size = write_index(h, lay, path)
    assert size == lay.total_pages * lay.page
    raw = index_bytes(h, lay)
    node = 123
    voff = int(lay.vector_offset([node])[0])
    vec = np.frombuffer(raw[voff : voff + 4 * h.dim].tobytes(), dtype="<f4")
    assert np.array_equal(vec, h.vectors[node])
    loff = int(lay.link_offset([node])[0])
    links = np.frombuffer(raw[loff : loff + lay.links_bytes].tobytes(), dtype="<u4")
    assert links[1 : 1 + links[0]].tolist() == h.links[node][0]
    with UncachedReader(path) as rd:
        page = voff // lay.page
        assert rd.read_page(page) == raw[page * lay.page : (page + 1) * lay.page].tobytes()


# ------------------------------------------------------------------ pgvector harness alignment
def test_pgvh_corpus_shape_and_gates():
    """The pgvector harness's corpus: unit vectors, distinct, spread out (its validate_corpus gates)."""
    x = pgvh_corpus(4000, 64, 4, 0.7, seed=1)
    assert x.shape == (4000, 64) and x.dtype == np.float32
    assert np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(x, pgvh_corpus(4000, 64, 4, 0.7, seed=1))
    assert len(np.unique(x, axis=0)) == len(x)
    q = pgvh_probes(64, 4, 0.7, 100, seed=1, skew="zipf1.1")
    assert q.shape == (100, 64) and not np.array_equal(q, pgvh_probes(64, 4, 0.7, 100, seed=1))
    assert skew_name(0) == "uniform" and skew_name(1.1) == "zipf1.1"


def test_cosine_search_and_heap_fetches(tmp_path):
    x = pgvh_corpus(1500, 32, 3, 0.7, seed=1)
    q = pgvh_probes(32, 3, 0.7, 40, seed=1)
    h = HNSW(32, M=8, ef_construction=48, seed=1, metric="cosine")
    h.add_items(x)
    truth = brute_force_topk(x, q, 10, metric="cosine")
    hits = 0
    for qi in range(len(q)):
        tr = []
        got = h.search(q[qi], k=10, ef=200, trace=tr)
        hits += len(set(got) & set(truth[qi].tolist()))
        assert tr[-10:] == [(KIND_HEAP, n) for n in got]
    assert hits / 400 >= 0.97
    h.save(tmp_path / "g.hnswg")
    assert HNSW.load(tmp_path / "g.hnswg", x).metric == "cosine"


def test_pgvector_sizes_match_measured_bytes_per_row():
    """d=256: model within 1% of the 2,536 B/row the pgvector harness measured (index + heap + toast)."""
    assert pg_element_tuple_bytes(256) == 1104 and pg_neighbor_tuple_bytes(0, 16) == 200
    assert pg_heap_row(256) == (1064, [])
    assert pg_heap_row(1536) == (48, [1996, 1996, 1996, 164])
    lay = PgvectorLayout(6000, 256, 16, np.zeros(6000, dtype=int))
    assert lay.index_pages == 1 + 1000 and lay.heap_pages == 858
    per_row = lay.total_bytes / 6000
    assert abs(per_row - 2536) / 2536 < 0.01


def test_pgvector_trace_pages(small):
    *_, h = small
    lay = PgvectorLayout(h.n, h.dim, h.M, h.levels)
    tr = [(KIND_VECTOR, 5), (KIND_LINKS, 5), (KIND_UPPER, 7), (KIND_HEAP, 9)]
    pages = lay.pages_for_trace(tr).tolist()
    assert pages == [lay.index_base, lay.elem_page[5], lay.nbr_page[5], lay.nbr_page[7], lay.heap_page[9]]
    assert lay.heap_base <= lay.heap_page[9] < lay.index_base


def test_pgvector_index_file_decodes(small):
    *_, h = small
    lay = PgvectorLayout(h.n, h.dim, h.M, h.levels)
    raw = index_bytes(h, lay)
    assert len(raw) == lay.total_pages * PG_PAGE
    node = 77
    b, off, _ = (int(v) for v in lay.elem_place[node])
    at = (lay.index_base + b) * PG_PAGE + off + 72 + 8
    assert np.array_equal(np.frombuffer(raw[at : at + 4 * h.dim].tobytes(), dtype="<f4"), h.vectors[node])
    hb, ho, _ = (int(v) for v in lay.heap_place[node])
    at = (lay.heap_base + hb) * PG_PAGE + ho + 24
    assert struct.unpack("<i", raw[at : at + 4].tobytes())[0] == node


def test_loads_pgvector_harness_data_folder(tmp_path):
    x = pgvh_corpus(50, 8, 2, 0.7)
    np.save(tmp_path / "corpus.npy", x)
    np.save(tmp_path / "probes_zipf1.1.npy", pgvh_probes(8, 2, 0.7, 30, skew="zipf1.1"))
    base, warm, meas = load_dataset(tmp_path, "zipf1.1", queries=10)
    assert np.array_equal(base, x) and warm.shape == (10, 8) and meas.shape == (10, 8)
    assert np.array_equal(formats.read_npy_f32(tmp_path / "corpus.npy"), x)


def test_pgvh_queries_are_the_first_rows_of_the_probe_file(tmp_path):
    """--n-probes: draw the pgvector harness's probe count, keep the first 2 x queries."""
    write_dataset(tmp_path, 300, 16, queries=10, skew=0.0, seed=1, generator="pgvh", clusters=3, n_probes=60)
    q = formats.read_fvecs(tmp_path / "queries.fvecs")
    assert np.array_equal(q, pgvh_probes(16, 3, 0.7, 60, seed=1)[:20])
    assert not np.array_equal(q, pgvh_probes(16, 3, 0.7, 20, seed=1))


def _crosscheck(name):
    """A crosscheck/ script as a module (the folder is not a package)."""
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "crosscheck" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"crosscheck_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_probe_pool_replay_matches_fault_model():
    """crosscheck/probe_pool.py's 'harness' scenario counts the faults `run` reports."""
    pp = _crosscheck("probe_pool")
    x = pgvh_corpus(1500, 32, 3, 0.7, seed=1)
    q = pgvh_probes(32, 3, 0.7, 40, seed=1)
    h = HNSW(32, M=8, ef_construction=48, seed=1, metric="cosine")
    h.add_items(x)
    lay = PgvectorLayout(len(x), 32, 8, h.levels)
    qpages = []
    for v in q:
        tr = []
        h.search(v, k=10, ef=40, trace=tr)
        qpages.append(lay.pages_for_trace(tr).tolist())
    assert pp.prewarm_order(lay) == list(range(lay.total_pages))  # no TOAST at d=32: table, then index
    model = FaultModel([np.asarray(p) for p in qpages], 20, lay.total_pages)
    for r in (0.9, 0.6, 0.4):
        cap = int(r * lay.total_pages)
        got = pp.faults_per_query(pp.LRU(cap, pp.prewarm_order(lay)), qpages, list(range(40)), 20)
        assert got == pytest.approx(model.curve([r])[0]["faults_mean"])
