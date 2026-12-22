"""cli: every subcommand driven in-process through main(argv)."""

import json
import runpy
import sys

import numpy as np
import pytest

from hnsw_cliff import cli, formats

RUN = ["--n", "60", "--d", "8", "--queries", "6", "--M", "4", "--efc", "16", "--ef", "10",
       "--ratios", "1.0,0.5,0.05", "--io-ratios", "1.0,0.05"]


def test_formula_writes_json(tmp_path, capsys):
    j = tmp_path / "f.json"
    assert cli.main(["formula", "--d", "64", "--M", "8", "--json", str(j)]) == 0
    assert json.loads(j.read_text())["level0_record_bytes"] > 0
    assert "variant" in capsys.readouterr().out
    assert cli.main(["formula"]) == 0


@pytest.mark.parametrize("gen", ["pgvh", "lowrank"])
def test_data_command(tmp_path, gen):
    out = tmp_path / gen
    assert cli.main(["data", str(out), "--n", "40", "--d", "4", "--queries", "3", "--generator", gen]) == 0
    assert formats.read_fvecs(out / "base.fvecs").shape == (40, 4)


def test_write_dataset_unknown_generator(tmp_path):
    with pytest.raises(ValueError, match="unknown generator"):
        cli.write_dataset(tmp_path, 10, 4, 2, 0.0, 1, generator="nope")


def test_load_dataset_npy_and_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        cli.load_dataset(tmp_path)
    np.save(tmp_path / "corpus.npy", np.zeros((5, 3), dtype="<f4"))
    np.save(tmp_path / "probes_uniform.npy", np.ones((10, 3), dtype="<f4"))
    base, warm, meas = cli.load_dataset(tmp_path, queries=2)
    assert base.shape == (5, 3) and warm.shape == (2, 3) and meas.shape == (2, 3)
    base, warm, meas = cli.load_dataset(tmp_path)
    assert warm.shape == (5, 3)
    np.save(tmp_path / "probes_uniform.npy", np.ones((10, 4), dtype="<f4"))
    with pytest.raises(ValueError, match="at least 2 queries"):
        cli.load_dataset(tmp_path)
    assert cli._data_skew(tmp_path) is None


def test_run_end_to_end(tmp_path, monkeypatch):
    out, cache = tmp_path / "out", tmp_path / "cache"
    pages, saved = tmp_path / "p.pages", tmp_path / "g.hnswg"
    common = RUN + ["--out", str(out), "--cache", str(cache), "--metric", "l2"]
    assert cli.main(["run", *common, "--tag", "a", "--io-queries", "3",
                     "--dump-pages", str(pages), "--save-graph", str(saved)]) == 0
    res = json.loads((out / "run-a.json").read_text())
    assert set(res["layouts"]) == {"colocated", "split", "split-graph-pinned", "pgvector"}
    assert "io" in res["layouts"]["split"] and "calibration" in res
    assert (out / "run-a.png").exists() and (out / "run-a.csv").exists()
    assert len(formats.read_pages(pages)) == 12

    # second run loads the cached graph; plotting without matplotlib is logged, not fatal
    def no_mpl(*a):
        raise ImportError("matplotlib")

    monkeypatch.setattr(cli, "plot_run", no_mpl)
    assert cli.main(["run", *common, "--tag", "b", "--io-queries", "0"]) == 0
    assert json.loads((out / "run-b.json").read_text())["timings"]["build_s"] == 0.0

    # explicit graph and data, with --no-plot
    data = next(cache.glob("data-*"))
    assert cli.main(["run", *common, "--tag", "c", "--io-queries", "0", "--no-plot",
                     "--data", str(data), "--graph", str(saved)]) == 0
    with pytest.raises(ValueError, match="built with metric"):
        cli.main(["run", *common, "--metric", "cosine", "--io-queries", "0", "--no-plot",
                  "--data", str(data), "--graph", str(saved)])
    with pytest.raises(FileNotFoundError):
        cli.main(["run", *common, "--io-queries", "0", "--no-plot", "--data", str(data),
                  "--graph", str(tmp_path / "missing.hnswg")])

    # redraw the figure from JSON, to the default and an explicit path
    monkeypatch.undo()
    assert cli.main(["plot", str(out / "run-a.json")]) == 0
    assert cli.main(["plot", str(out / "run-b.json"), "--png", str(tmp_path / "b.png")]) == 0
    assert (tmp_path / "b.png").exists()


def test_plot_skips_layout_without_io(tmp_path):
    curve = [{"cache_ratio": 1.0, "index_over_cache": 1.0, "feasible": True, "faults_mean": 1.0,
              "faults_p99": 2.0}]
    io = [{"cache_ratio": 1.0, "index_over_cache": 1.0, "feasible": True, "io_us_p50": 10.0, "io_us_p99": 20.0}]
    out = {"config": {"n": 1, "d": 1, "M": 2, "ef": 1, "queries": 1},
           "layouts": {"split": {"curve": curve, "io": io}, "colocated": {"curve": curve}}}
    cli.plot_run(out, tmp_path / "x.png")
    assert (tmp_path / "x.png").exists()


def test_bench_command_dispatches(monkeypatch):
    import hnsw_cliff.bench as bench

    monkeypatch.setattr(bench, "run_bench", lambda a: 7)
    assert cli.main(["bench", "--n", "10"]) == 7


def test_module_entry_points(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["hnsw_cliff", "formula", "--d", "8"])
    with pytest.raises(SystemExit) as e:
        runpy.run_module("hnsw_cliff", run_name="__main__")
    assert e.value.code == 0
    monkeypatch.delitem(sys.modules, "hnsw_cliff.__main__", raising=False)
    with pytest.warns(RuntimeWarning), pytest.raises(SystemExit) as e:
        runpy.run_module("hnsw_cliff.cli", run_name="__main__")
    assert e.value.code == 0
