"""Edge cases of formats, formula, data, hnsw, layout and replay that the main tests skip."""

import numpy as np
import pytest

from hnsw_cliff import formats, formula
from hnsw_cliff.data import make_dataset
from hnsw_cliff.hnsw import HNSW
from hnsw_cliff.layout import ColocatedLayout, PgvectorLayout, SplitLayout, make_layouts
from hnsw_cliff.replay import FaultModel


# ------------------------------------------------------------------ formats
def test_read_fvecs_empty(tmp_path):
    p = tmp_path / "e.fvecs"
    p.write_bytes(b"")
    assert formats.read_fvecs(p).shape == (0, 0)


def test_read_fvecs_bad_dimension(tmp_path):
    p = tmp_path / "bad.fvecs"
    np.array([0, 1, 2], dtype="<i4").tofile(p)
    with pytest.raises(ValueError, match="not an fvecs"):
        formats.read_fvecs(p)
    np.array([2, 1, 2, 3], dtype="<i4").tofile(p)  # 4 words, not a multiple of 3
    with pytest.raises(ValueError, match="not an fvecs"):
        formats.read_fvecs(p)


def test_read_fvecs_mixed_dimensions(tmp_path):
    p = tmp_path / "mix.fvecs"
    np.array([2, 0, 0, 3, 0, 0], dtype="<i4").tofile(p)
    with pytest.raises(ValueError, match="mixed"):
        formats.read_fvecs(p)


def test_read_graph_bad_magic(tmp_path):
    p = tmp_path / "g.hnswg"
    p.write_bytes(b"\0" * formats._GRAPH_HEADER.size)
    with pytest.raises(ValueError, match="not a version"):
        formats.read_graph(p)


def test_read_graph_trailing_bytes(tmp_path):
    p = tmp_path / "g.hnswg"
    formats.write_graph(p, M=2, efc=4, d=3, entry=0, max_level=0, levels=[0],
                        layers=[(np.array([0, 0]), np.array([], dtype=np.int64))])
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(ValueError, match="trailing"):
        formats.read_graph(p)


def test_read_pages_bad_magic(tmp_path):
    p = tmp_path / "x.pages"
    p.write_bytes(b"NOTPAGES" + b"\0" * 8)
    with pytest.raises(ValueError, match="not a .pages"):
        formats.read_pages(p)


def test_read_npy_rejects_wrong_dtype(tmp_path):
    p = tmp_path / "a.npy"
    np.save(p, np.zeros((2, 2), dtype=np.float64))
    with pytest.raises(ValueError, match="float32"):
        formats.read_npy_f32(p)


# ------------------------------------------------------------------ formula
def test_vector_bytes_unknown_encoding():
    with pytest.raises(ValueError, match="unknown encoding"):
        formula.vector_bytes(8, "fp16")


# ------------------------------------------------------------------ data
def test_make_dataset_skewed_queries():
    base, warm, meas = make_dataset(50, 8, 10, query_skew=1.1, seed=3)
    assert base.shape == (50, 8) and warm.shape == (10, 8) and meas.shape == (10, 8)


# ------------------------------------------------------------------ hnsw
def test_hnsw_rejects_bad_arguments():
    with pytest.raises(ValueError, match="M must"):
        HNSW(4, M=1)
    with pytest.raises(ValueError, match="metric"):
        HNSW(4, metric="ip")


def test_hnsw_empty_search_and_growth():
    h = HNSW(4, M=2, capacity=1, seed=1)
    assert h.search(np.zeros(4)) == []
    rng = np.random.default_rng(0)
    for x in rng.normal(size=(17, 4)):
        h.add(x)  # past the 16-row minimum capacity, so the arrays grow
    assert h.n == 17
    # more entry points than ef trims the result heap
    got = h._search_layer(np.zeros(4, dtype=np.float32), [0, 1, 2, 3], ef=2, layer=0)
    assert len(got) == 2


# ------------------------------------------------------------------ layout
def test_base_layout_defaults():
    lay = ColocatedLayout(3, 4, 2)
    assert len(lay.graph_pages()) == 0
    assert len(lay.pages_for_trace([])) == 0


def test_pgvector_layout_checks_and_edge_cases():
    with pytest.raises(ValueError, match="one entry per node"):
        PgvectorLayout(2, 4, 2, [0])
    # an element tuple bigger than a page: first placement on a fresh page, neighbours spill
    big = PgvectorLayout(1, 2100, 2, [0])
    assert big.index_pages >= 2
    lay = PgvectorLayout(2, 4, 2, [0, 0])
    assert list(lay.pages_for_trace([])) == [lay.index_base]


def test_make_layouts_without_levels():
    out = make_layouts(4, 4, 2)
    assert set(out) == {"colocated", "split"}
    assert isinstance(out["split"], SplitLayout)


# ------------------------------------------------------------------ replay
def test_fault_model_without_preload_and_infeasible_misses():
    pages = [np.array([0, 1]), np.array([1, 2]), np.array([2, 0])]
    m = FaultModel(pages, 1, 3, preload=False)
    assert len(m.stream) == 6
    pinned = FaultModel(pages, 1, 3, pinned=np.array([0, 1, 2]))
    assert pinned.misses(0.5) is None
