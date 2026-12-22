"""bench: Python against the Rust twin on tiny data, plus its failure paths."""

import json
import shutil
import types

import numpy as np
import pytest

from hnsw_cliff import bench, cli

pytestmark = pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not installed")


def _args(tmp_path, **kw):
    p = ["bench", "--n", "80", "--d", "8", "--queries", "6", "--M", "4", "--efc", "16", "--ef", "10",
         "--ratios", "1.0,0.5,0.05", "--io-ratios", "1.0", "--io-queries", "2",
         "--out", str(tmp_path / "out"), "--cache", str(tmp_path / "cache")]
    for k, v in kw.items():
        p += [f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)])
    return p


def test_bench_python_builds(tmp_path, capsys):
    assert cli.main(_args(tmp_path, tag="t")) == 0
    rep = json.loads((tmp_path / "out" / "bench-t.json").read_text())
    p = rep["parity"]
    assert p["formula"]["equal"] and p["stack_distances"]["equal"]
    assert p["graphs"]["levels_identical"]
    assert p["traces_same_graph"]["identical_share"] == 1.0
    assert all(v["sha256_equal"] for v in p["index_files"].values())
    assert "graphs built independently" in (tmp_path / "out" / "bench-t.md").read_text()


def test_bench_skip_python_on_npy_data(tmp_path, monkeypatch):
    data = tmp_path / "pgv"
    data.mkdir()
    rng = np.random.default_rng(2)
    np.save(data / "corpus.npy", rng.normal(size=(80, 8)).astype("<f4"))
    np.save(data / "probes_uniform.npy", rng.normal(size=(12, 8)).astype("<f4"))
    real_which = shutil.which
    monkeypatch.setattr(bench.shutil, "which", lambda c: None if c == "rustc" else real_which(c))
    monkeypatch.setattr(bench, "_compare_formula", lambda a, b: {"equal": False, "max_abs_diff": 1.0})
    assert cli.main(_args(tmp_path, tag="s", data=data, skip_python=True)) == 1
    md = (tmp_path / "out" / "bench-s.md").read_text()
    assert "probes_uniform.npy" in md and "graphs built independently" not in md


def test_bench_missing_binary(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "_binary", lambda: tmp_path / "nope")
    for _ in range(2):  # second pass finds the data already written
        with pytest.raises(SystemExit, match="is missing"):
            cli.main(_args(tmp_path, tag="m", cargo="true"))


def test_timed_failure(tmp_path):
    with pytest.raises(SystemExit, match="command failed"):
        bench._timed(["false"], tmp_path / "log")


def test_binary_name_on_windows(monkeypatch):
    monkeypatch.setattr(bench, "os", types.SimpleNamespace(name="nt"))
    assert bench._binary().name == "hnsw-cliff.exe"


def test_markdown_handles_missing_timings():
    r = {"tag": "x", "machine": {"system": "s", "release": "r", "machine": "m", "python": "3", "numpy": "1",
                                 "rustc": None},
         "config": {"n": 1, "d": 1, "M": 2, "efc": 1, "ef": 1, "queries_per_half": 1, "skew": 0.0},
         "stages": {"load_s": {"python": None, "rust": None, "speedup": None}},
         "wall_s": {"python": 1.0, "rust": 0.0}, "cargo_build_s": 0.0,
         "parity": {"formula": {"equal": True, "max_abs_diff": 0.0},
                    "traces_same_graph": {"identical_queries": 1, "queries": 1},
                    "stack_distances": {"references": 1, "equal": True, "python_s": 0.0, "rust_s": 0.0},
                    "index_files": {}, "curves": {}, "recall_at_10": {"python": None, "rust": 0.5}}}
    md = bench._markdown(r)
    assert "n/a" in md and "skew=0.0" in md
