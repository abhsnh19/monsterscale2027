"""The crosscheck/ scripts run end to end on tiny inputs: fake pgvector-harness repos, small graphs and page
streams built here, so no peer checkout or results are needed.

    python -m pytest tests/test_xc_scripts.py
"""
from __future__ import annotations

import copy
import json
import runpy
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from crosscheck import heap_locality, peer, probe_pool, sizes, slide14
from hnsw_cliff import data as hdata, formats
from hnsw_cliff.hnsw import HNSW
from hnsw_cliff.layout import PgvectorLayout, make_layouts

H = Path(__file__).resolve().parent.parent
XC = H / "crosscheck"


@pytest.fixture
def isolated(monkeypatch):
    """Scripts put folders on sys.path and import a package named `harness`; undo both."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = set(sys.modules)
    yield monkeypatch
    for name in set(sys.modules) - before:
        if name == "harness" or name.startswith("harness.") or name in ("slide14",):
            del sys.modules[name]


def _run(monkeypatch, script: Path, *args) -> int:
    monkeypatch.setattr(sys, "argv", [str(script), *map(str, args)])
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        return e.code
    return 0


# ------------------------------------------------------------------ gen_parity.py
DATAGEN = '''
import numpy as np
def gen_synthetic(path, rows, dim, clusters, sigma, seed=1, chunk=250_000):
    return np.zeros((2, 2), dtype=np.float32)
def gen_probes(dim, clusters, sigma, n, seed=1, skew="uniform"):
    return np.zeros((2, 2), dtype=np.float64)
def validate_corpus(x):
    return {"ok": True, "checks": {"norm": {"value": 1.0, "pass": True}}}
def selftest():
    return "ok"
'''


def test_gen_parity_compares_both_generators(tmp_path, isolated):
    peer_repo = tmp_path / "peer"
    (peer_repo / "harness").mkdir(parents=True)
    (peer_repo / "harness" / "datagen.py").write_text(DATAGEN)
    # the real cases are up to 520,000 rows; ours returns the same tiny arrays as the fake peer
    isolated.setattr(hdata, "pgvh_corpus", lambda *a, **k: np.zeros((2, 2), dtype=np.float32))
    isolated.setattr(hdata, "pgvh_probes", lambda *a, **k: np.zeros((2, 2), dtype=np.float32))
    out = tmp_path / "r.json"
    assert _run(isolated, XC / "gen_parity.py", peer_repo, H, tmp_path, out) == 0
    R = json.loads(out.read_text())
    assert R["peer_datagen"].startswith("abhsnh19/monsterscale2027")
    assert len(R["corpus"]) == 4 and all(c["identical"] for c in R["corpus"])
    assert len(R["probes"]) == 5 and all(p["identical"] for p in R["probes"])
    assert all(p["first_800_of_5000_equal_draw_of_800"] for p in R["prefix"])
    assert R["gate"] == {"smoke_corpus_ok": True, "checks": {"norm": {"value": 1.0, "pass": True}}}


# ------------------------------------------------------------------ peer_prepare.py
PROF = {"rows": 60, "dim": 8, "clusters": 4, "sigma": 0.7, "n_probes": 12, "n_recall_queries": 5}
DATA = '''
import json
from pathlib import Path
import numpy as np
from hnsw_cliff.data import brute_force_topk, pgvh_corpus, pgvh_probes
ROOT = Path(__file__).resolve().parent.parent / "data"
def data_dir(profile):
    return ROOT / profile
def prepare(profile, p):
    d = data_dir(profile)
    d.mkdir(parents=True, exist_ok=True)
    X = pgvh_corpus(p["rows"], p["dim"], p["clusters"], p["sigma"])
    np.save(d / "corpus.npy", X)
    for s in ("uniform", "zipf1.1"):
        np.save(d / f"probes_{s}.npy", pgvh_probes(p["dim"], p["clusters"], p["sigma"], p["n_probes"], skew=s))
    q = np.load(d / "probes_uniform.npy")[: p["n_recall_queries"]]
    np.save(d / "gt.npy", brute_force_topk(X, q, k=10, metric="cosine"))
    return META
'''


@pytest.mark.parametrize("meta, gate", [('{"gate": {"ok": True}}', True), ("{}", None)])
def test_peer_prepare_checks_its_folder(tmp_path, isolated, meta, gate):
    repo = tmp_path / "peer"
    (repo / "harness").mkdir(parents=True)
    (repo / "harness" / "__init__.py").write_text("")
    (repo / "harness" / "infra.py").write_text(f"def load_config():\n    return {{'profiles': {{'tiny': {PROF!r}}}}}\n")
    (repo / "harness" / "data.py").write_text(DATA.replace("META", meta))
    for name in [m for m in sys.modules if m == "harness" or m.startswith("harness.")]:
        isolated.delitem(sys.modules, name)
    out = tmp_path / "r.json"
    assert _run(isolated, XC / "peer_prepare.py", repo, H, "tiny", out) == 0
    R = json.loads(out.read_text())
    assert R["gate_ok"] is gate
    assert R["gt_queries"] == 5 and R["gt_rows_identical"] == 5 and R["gt_set_overlap"] == 1.0
    assert R["corpus_equal_ours"] and R["probes_uniform_equal_ours"] and R["probes_zipf1.1_equal_ours"]


# ------------------------------------------------------------------ heap_locality.py
def test_graph_levels_and_lru_faults():
    assert len(heap_locality.graph_levels(50, 16)) == 50
    # 2 pages per query, cache of 1: every access in the second half faults
    assert heap_locality.lru_faults(np.array([1, 2, 1, 2, 1, 2, 1, 2]), 2, 1) == 2.0
    assert heap_locality.lru_faults(np.array([1, 1, 1, 1]), 2, 4) == 0.0


@pytest.mark.parametrize("bpr, share_added", [({"index": 1.0, "heap": 1.0}, True), ({"index": 10.0, "heap": 1.0}, False)])
def test_heap_locality_main(tmp_path, monkeypatch, bpr, share_added):
    class Lay(PgvectorLayout):
        def sizes(self):
            return {"bytes_per_row": bpr}

    monkeypatch.setattr(heap_locality, "PgvectorLayout", Lay)
    assert heap_locality.main(["--n", "400", "--d", "8", "--clusters", "8,4", "--probes", "40", "--out", str(tmp_path)]) == 0
    R = json.loads((tmp_path / "heap-locality-n400-d8.json").read_text())
    assert [s["clusters"] for s in R["settings"]] == [8, 4]
    assert (len(R["settings"][0]["heap_lru"]) == 4) is share_added


def test_heap_locality_as_a_script(tmp_path, isolated):
    assert _run(isolated, XC / "heap_locality.py", "--n", "300", "--d", "8", "--clusters", "6", "--probes", "20",
                "--out", tmp_path) == 0
    assert (tmp_path / "heap-locality-n300-d8.json").exists()


# ------------------------------------------------------------------ probe_pool.py
@pytest.fixture(scope="module")
def pool_inputs(tmp_path_factory):
    d = tmp_path_factory.mktemp("pool")
    rng = np.random.default_rng(3)
    base = rng.standard_normal((150, 8)).astype(np.float32)
    formats.write_fvecs(d / "base.fvecs", base)
    formats.write_fvecs(d / "queries.fvecs", rng.standard_normal((800, 8)).astype(np.float32))
    h = HNSW(8, M=16, ef_construction=32, seed=1, metric="cosine")
    h.add_items(base)
    h.save(d / "g.hnswg")
    return d


def test_probe_pool_main(pool_inputs, tmp_path, isolated):
    args = [pool_inputs, pool_inputs / "g.hnswg", "--pools", "40,100", "--ratios", "0.6,1.25,4", "--out", tmp_path]
    assert _run(isolated, XC / "probe_pool.py", *args) == 0
    R = json.loads((tmp_path / "probe-pool-n150-d8-ef40.json").read_text())
    rows = {r["ratio"]: r for r in R["rows"]}
    assert rows[0.6]["pool40_iops3000"]["ceiling_qps"] is None  # everything fits: no faults
    assert rows[4.0]["pool100_iops12000"]["ceiling_qps"] > 0
    assert rows[1.25]["after_prewarm"]["first_queries"] == 28 and "pool40_iops3000" not in rows[1.25]
    with pytest.raises(SystemExit, match="graph metric cosine"):
        probe_pool.main([str(pool_inputs), str(pool_inputs / "g.hnswg"), "--metric", "l2", "--out", str(tmp_path)])


def test_probe_pool_helpers():
    c = probe_pool.LRU(2, preload=[1, 2, 3])
    assert list(c.d) == [2, 3] and c.run([3, 4, 2]) == 2
    assert probe_pool.faults_per_query(probe_pool.LRU(1), [[1], [2]], [0, 1], 5) == 0.0


# ------------------------------------------------------------------ sizes.py
def _graph(path, levels, n=None, d=256, M=16):
    levels = np.asarray(levels)
    formats.write_graph(path, M=M, efc=64, d=d, entry=0, max_level=0, levels=levels,
                        layers=[(np.zeros(len(levels) + 1), np.zeros(0))])
    return path


def test_sizes_main(tmp_path, isolated):
    isolated.setitem(peer.DATASETS, 256, ("tiny", 300, {}))
    isolated.setitem(peer.DATASETS, 1536, ("tiny2", 40, {}))
    good = _graph(tmp_path / "good.hnswg", sizes.levels(300))
    out = tmp_path / "sizes.json"
    assert _run(isolated, XC / "sizes.py", "--graph", good, "--out", out) == 0
    R = json.loads(out.read_text())
    assert R["levels_checked_against"] == "good.hnswg" and set(R["datasets"]) == {"256", "1536"}
    assert sizes.main(["--out", str(out)]) == 0 and json.loads(out.read_text())["levels_checked_against"] is None
    for bad in (_graph(tmp_path / "short.hnswg", sizes.levels(299)), _graph(tmp_path / "flat.hnswg", np.full(300, 9))):
        with pytest.raises(SystemExit, match="levels differ"):
            sizes.main(["--graph", str(bad), "--out", str(out)])


def test_fsm_vm_pages_of_an_empty_heap():
    assert sizes.fsm_vm_pages(0) == {"fsm_pages": 0, "vm_pages": 0, "bytes": 0}


# ------------------------------------------------------------------ slide14.py
def test_graph_levels_reads_the_header_only(tmp_path):
    g, lv = slide14.graph_levels(_graph(tmp_path / "g.hnswg", [0, 1, 2], d=8))
    assert g == {"M": 16, "efc": 64, "d": 8, "n": 3} and lv.tolist() == [0, 1, 2]
    bad = tmp_path / "bad.hnswg"
    bad.write_bytes(b"\0" * 64)
    with pytest.raises(ValueError, match="not a version-1"):
        slide14.graph_levels(bad)


def test_replay_with_a_cache_bigger_than_the_preload():
    r = slide14.replay([[1, 2], [3]], [0, 1, 0], 1, 10, [1, 2])
    assert r == {"disk_reads": 0.5, "sb_reads": 1.5, "sb_index_hit_ratio": None}


def test_slide14_main(tmp_path, isolated):
    n, P = 2000, 30
    graph = _graph(tmp_path / "g.hnswg", np.zeros(n, dtype=int))
    lay = make_layouts(n, 256, 16, levels=np.zeros(n, dtype=int))["pgvector"]
    rng = np.random.default_rng(5)
    pages = tmp_path / "p.pages"
    formats.write_pages(pages, [rng.integers(0, lay.total_pages, size=40) for _ in range(P)])
    m = {"qps": 10, "p99_ms": 1, "pages": 40, "disk_kb": 80, "cpu": 1}
    isolated.setattr(peer, "SLIDE14", {1.5: m, 2.0: m, 3.0: m})
    isolated.setattr(peer, "POOL_PROBES", P)
    # 513 MiB leaves 128 pages of page cache beside 512 MiB of shared_buffers; 10,000 MiB holds everything
    isolated.setattr(slide14, "limit_mib", lambda W, r: 10_000 if r == 1.5 else 513)
    assert slide14.main([str(graph), str(pages), "--out", str(tmp_path)]) == 0
    R = json.loads((tmp_path / "slide14-n2000-d256-ef40.json").read_text())
    rows = {r["ratio"]: r for r in R["rows"]}
    assert rows[1.5]["fits"] and "pool" not in rows[1.5]
    assert "two_tiers_sb2gb" in rows[2.0] and "two_tiers_sb2gb" not in rows[3.0]
    assert rows[2.0]["measured_over_model"]["page_cache"] > 0
    assert rows[2.0]["measured_over_model"]["two_tiers"] is None  # every measured probe ran in the warm-up
    isolated.setattr(peer, "POOL_PROBES", P + 1)
    with pytest.raises(SystemExit, match="page streams"):
        slide14.main([str(graph), str(pages), "--out", str(tmp_path)])


def test_slide14_as_a_script(tmp_path, isolated):
    isolated.setattr(peer, "POOL_PROBES", 1)
    graph = _graph(tmp_path / "g.hnswg", [0, 0])
    formats.write_pages(tmp_path / "p.pages", [[0], [1]])
    assert "2 page streams" in _run(isolated, XC / "slide14.py", graph, tmp_path / "p.pages", "--out", tmp_path)


def test_slide14_limit_and_shared_buffers_eviction():
    # The container limit never drops below the sweep's floor.
    assert slide14.limit_mib(10**12, 2.0) == int(10**12 / 2.0 / (1024 * 1024))
    assert slide14.limit_mib(1, 4.0) == peer.MIN_LIMIT_MIB
    # A shared_buffers of 2 pages evicts the oldest when a third arrives, so every
    # repeat of the 3-page stream reads all three from the page cache again.
    r = slide14.replay([[10, 11, 1]], [0, 0], warm=1, pc_pages=10, preload=[], sb_pages=2, index_base=10)
    assert r == {"disk_reads": 0.0, "sb_reads": 3.0, "sb_index_hit_ratio": 0.0}
