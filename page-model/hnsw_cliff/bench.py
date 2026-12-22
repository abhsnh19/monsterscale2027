"""`python -m hnsw_cliff bench`: run the Python and Rust implementations on the
same data, time every stage, and check that they compute the same thing.

Steps, all under <cache>/bench-<tag>/:

1. write synthetic data once (base.fvecs, queries.fvecs, meta.json)
2. `cargo build --release` the Rust binary
3. `run` both implementations end to end with identical flags, each building
   its own graph (--rebuild), saving it (.hnswg) and dumping the pgvector page
   stream of every query (.pages), which has one entry per trace event
4. parity checks
   - formula summaries equal
   - graphs: identical level draws, entry point, and share of identical
     layer-0 neighbour lists
   - traces: Rust loads the reference graph and must touch exactly the same
     pages per query as Python did
   - LRU stack distances of the reference page stream: equal element for element
   - index files written from the reference graph: equal SHA-256, all three layouts
   - fault curves from the two end-to-end runs: largest absolute difference
5. results/bench-<tag>.json and .md

The reference graph is Python's, or Rust's with --skip-python, in which case
Python only loads it and traces queries (no build), so the parity checks still run.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import formats, formula
from .hnsw import HNSW
from .layout import make_layouts
from .pageio import index_bytes
from .replay import COLD, stack_distances

HERE = Path(__file__).resolve().parent.parent
RUST_DIR = HERE / "rust"
STAGES = ["load_s", "build_s", "trace_s", "recall_s", "replay_s", "io_s", "total_s"]


def _log(msg: str) -> None:
    print(f"[bench {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _binary() -> Path:
    exe = "hnsw-cliff.exe" if os.name == "nt" else "hnsw-cliff"
    return RUST_DIR / "target" / "release" / exe


def _timed(cmd: list, log_path: Path, cwd: Path = HERE) -> float:
    cmd = [str(c) for c in cmd]
    _log(" ".join(cmd))
    t0 = time.perf_counter()
    with log_path.open("w") as f:
        r = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - t0
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}), see {log_path}:\n{log_path.read_text()[-2000:]}")
    return elapsed


def _run_flags(a, out: Path, cache: Path, tag: str) -> list:
    return ["--M", a.M, "--efc", a.efc, "--ef", a.ef, "--metric", a.metric, "--seed", a.seed,
            "--probes", a.probes, "--queries", a.queries, "--ratios", a.ratios,
            "--io-ratios", a.io_ratios, "--io-queries", a.io_queries, "--out", out, "--cache", cache,
            "--tag", tag, "--no-plot"]


def _sha(b) -> str:
    return hashlib.sha256(memoryview(b)).hexdigest()


def _compare_formula(py: dict, rs: dict) -> dict:
    worst, keys = 0.0, 0
    for k, v in py.items():
        if isinstance(v, (int, float)):
            keys += 1
            worst = max(worst, abs(float(v) - float(rs.get(k, float("nan")))))
    rows_equal = len(py["quantization"]) == len(rs["quantization"]) and all(
        all(abs(float(x[k]) - float(y[k])) < 1e-9 for k in x if isinstance(x[k], (int, float)))
        for x, y in zip(py["quantization"], rs["quantization"]))
    return {"numeric_keys": keys, "max_abs_diff": worst, "quantization_rows_equal": rows_equal,
            "equal": worst < 1e-9 and rows_equal}


def _compare_graphs(a: dict, b: dict) -> dict:
    n = a["n"]
    (oa, ia), (ob, ib) = a["layers"][0], b["layers"][0]
    same0 = sum(1 for i in range(n) if np.array_equal(ia[oa[i]:oa[i + 1]], ib[ob[i]:ob[i + 1]]))
    return {"levels_identical": bool(np.array_equal(a["levels"], b["levels"])),
            "entry_identical": a["entry"] == b["entry"],
            "max_level": [a["max_level"], b["max_level"]],
            "layer0_lists_identical_share": same0 / n}


def _compare_pages(a: list, b: list) -> dict:
    same = sum(1 for x, y in zip(a, b) if np.array_equal(x, y))
    return {"queries": len(a), "identical_queries": same, "identical_share": same / max(1, len(a)),
            "lengths_equal": len(a) == len(b)}


def _curve_diff(py_run: dict, rs_run: dict) -> dict:
    out = {}
    for name, e in py_run["layouts"].items():
        rs = {r["cache_ratio"]: r for r in rs_run["layouts"][name]["curve"]}
        worst = 0.0
        for r in e["curve"]:
            other = rs.get(r["cache_ratio"], {})
            if r.get("feasible") and other.get("feasible"):
                worst = max(worst, abs(r["faults_mean"] - other["faults_mean"]))
        out[name] = {"max_abs_faults_mean_diff": worst}
    return out


def run_bench(a) -> int:
    from .cli import write_dataset  # cli imports this module lazily; import back the same way

    bin_path = _binary()
    tag = a.tag or f"{a.generator}-n{a.n}-d{a.d}-q{a.queries}-skew{a.skew:g}-{a.metric}-M{a.M}-ef{a.ef}"
    work = Path(a.cache) / f"bench-{tag}"
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. data
    if a.data:
        data = Path(a.data)
    else:
        data = work / "data"
        if not (data / "base.fvecs").exists():
            _log(f"writing data n={a.n} d={a.d} queries={a.queries} skew={a.skew}")
            write_dataset(data, a.n, a.d, a.queries, a.skew, a.seed, a.generator, a.clusters, a.sigma,
                          a.n_probes)
    from .cli import load_dataset
    base, _, _ = load_dataset(data, a.probes, a.queries)
    n, d = base.shape

    # 2. build the Rust binary
    cargo = shutil.which(a.cargo) or a.cargo
    t_cargo = _timed([cargo, "build", "--release", "--manifest-path", RUST_DIR / "Cargo.toml"], logs / "cargo.log")
    if not bin_path.exists():
        raise SystemExit(f"cargo finished but {bin_path} is missing")

    # 3. end-to-end runs
    py_graph, rs_graph = work / "py.hnswg", work / "rs.hnswg"
    py_pages, rs_pages = work / "py.pages", work / "rs.pages"
    py_cache, rs_cache = work / "py-cache", work / "rs-cache"
    wall = {}
    wall["rust"] = _timed([bin_path, "run", "--data", data, *_run_flags(a, work / "rs", rs_cache, "rs"),
                           "--save-graph", rs_graph, "--dump-pages", rs_pages, "--rebuild"], logs / "rust-run.log")
    py_cmd = [sys.executable, "-m", "hnsw_cliff", "run", "--data", data,
              *_run_flags(a, work / "py", py_cache, "py"), "--save-graph", py_graph, "--dump-pages", py_pages]
    # with --skip-python, Python only traces on Rust's graph so the parity checks still have two sides
    py_cmd += ["--graph", rs_graph] if a.skip_python else ["--rebuild"]
    wall["python"] = _timed(py_cmd, logs / "python-run.log")
    py_run = json.loads((work / "py" / "run-py.json").read_text())
    rs_run = json.loads((work / "rs" / "run-rs.json").read_text())

    # 4. parity
    ref_graph, ref_pages = (rs_graph, rs_pages) if a.skip_python else (py_graph, py_pages)
    parity: dict = {"reference_graph": ref_graph.name}
    fjson = work / "formula-rs.json"
    _timed([bin_path, "formula", "--d", d, "--M", a.M, "--json", fjson], logs / "formula.log")
    parity["formula"] = _compare_formula(formula.summary(d, a.M), json.loads(fjson.read_text()))

    if a.skip_python:
        parity["traces_same_graph"] = _compare_pages(formats.read_pages(rs_pages), formats.read_pages(py_pages))
    else:
        parity["graphs"] = _compare_graphs(formats.read_graph(py_graph), formats.read_graph(rs_graph))
        other_pages = work / "rs-on-py.pages"
        _timed([bin_path, "run", "--data", data, *_run_flags(a, work / "rs-ref", rs_cache, "rs-on-py"),
                "--graph", py_graph, "--dump-pages", other_pages, "--io-queries", "0"], logs / "rust-on-py.log")
        parity["traces_same_graph"] = _compare_pages(formats.read_pages(py_pages), formats.read_pages(other_pages))

    streams = formats.read_pages(ref_pages)
    flat = np.concatenate(streams) if streams else np.empty(0, dtype=np.int64)
    t0 = time.perf_counter()
    sd_py = stack_distances(flat)
    t_sd_py = time.perf_counter() - t0
    sd_out = work / "rs.stackdist.u64"
    r = subprocess.run([str(bin_path), "stackdist", "--pages", str(ref_pages), "--out", str(sd_out)],
                       capture_output=True, text=True, check=True)
    t_sd_rs = json.loads(r.stdout.strip().splitlines()[-1])["seconds"]
    sd_rs = np.fromfile(sd_out, dtype="<u8")
    sd_py_u = np.asarray(sd_py, dtype=np.int64).astype(np.uint64)
    sd_py_u[np.asarray(sd_py) == COLD] = np.iinfo(np.uint64).max  # Rust marks a first touch with u64::MAX
    parity["stack_distances"] = {"references": int(len(flat)), "equal": bool(np.array_equal(sd_py_u, sd_rs)),
                                 "python_s": t_sd_py, "rust_s": t_sd_rs,
                                 "speedup": t_sd_py / t_sd_rs if t_sd_rs > 0 else None}
    sd_out.unlink()

    g = HNSW.load(ref_graph, base)
    layouts = make_layouts(n, d, a.M, levels=g.levels)
    parity["index_files"] = {}
    for name in ("colocated", "split", "pgvector"):
        rs_bin = work / f"rs-index-{name}.bin"
        _timed([bin_path, "write-index", "--data", data, "--graph", ref_graph, "--layout", name, "--out", rs_bin],
               logs / f"write-index-{name}.log")
        py_sha, rs_sha = _sha(index_bytes(g, layouts[name])), _sha(rs_bin.read_bytes())
        parity["index_files"][name] = {"bytes": rs_bin.stat().st_size, "sha256_equal": py_sha == rs_sha,
                                       "sha256": rs_sha}
        rs_bin.unlink()

    parity["curves"] = _curve_diff(py_run, rs_run)
    parity["recall_at_10"] = {"python": py_run.get("recall_at_10"), "rust": rs_run.get("recall_at_10")}

    # 5. report
    pt, rt = py_run.get("timings", {}), rs_run.get("timings", {})
    stages = {}
    for s in STAGES:
        p, q = pt.get(s), rt.get(s)
        stages[s] = {"python": p, "rust": q, "speedup": (p / q) if p and q else None}
    rustc = shutil.which("rustc")
    report = {
        "tag": tag,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                    "python": platform.python_version(), "numpy": np.__version__,
                    "rustc": subprocess.run([rustc, "--version"], capture_output=True, text=True).stdout.strip()
                    if rustc else None,
                    "cpu_count": os.cpu_count()},
        "config": {"data": str(data), "n": n, "d": d, "queries_per_half": len(streams) // 2, "M": a.M,
                   "efc": a.efc, "ef": a.ef, "metric": a.metric, "seed": a.seed, "skew": py_run["config"].get("skew"),
                   "probes": a.probes if (data / "corpus.npy").exists() else None,
                   "io_queries": a.io_queries, "python_built_graph": not a.skip_python},
        "cargo_build_s": t_cargo,
        "wall_s": wall,
        "stages": stages,
        "parity": parity,
        "calibration": {"python": py_run.get("calibration"), "rust": rs_run.get("calibration")},
    }
    jpath = out_dir / f"bench-{tag}.json"
    jpath.write_text(json.dumps(report, indent=2))
    md = _markdown(report)
    (out_dir / f"bench-{tag}.md").write_text(md)
    print(md)
    _log(f"wrote {jpath}")
    ok = (parity["formula"]["equal"] and parity["stack_distances"]["equal"]
          and parity["traces_same_graph"]["identical_share"] == 1.0
          and all(v["sha256_equal"] for v in parity["index_files"].values()))
    return 0 if ok else 1


def _fmt(x, spec=".2f") -> str:
    return "n/a" if x is None else format(x, spec)


def _markdown(r: dict) -> str:
    c, p, m = r["config"], r["parity"], r["machine"]
    lines = [
        f"# Python vs Rust: {r['tag']}",
        "",
        f"{m['system']} {m['release']} {m['machine']}, Python {m['python']} (numpy {m['numpy']}), {m['rustc']}.",
        f"n={c['n']:,} d={c['d']} M={c['M']} efC={c['efc']} ef={c['ef']} {c.get('metric', 'l2')}, "
        f"{c['queries_per_half']} warm-up + {c['queries_per_half']} measured queries, "
        + (f"probes_{c['probes']}.npy. " if c.get("probes") else f"skew={c['skew']}. ") +
        "Both implementations run on one thread.",
        "",
        "## Time per stage (seconds)",
        "",
        "| stage | Python | Rust | Rust speedup |",
        "|---|---:|---:|---:|",
    ]
    for s, v in r["stages"].items():
        sp = v["speedup"]
        lines.append(f"| {s[:-2]} | {_fmt(v['python'])} | {_fmt(v['rust'], '.3f')} | "
                     f"{_fmt(sp, '.1f')}{'x' if sp else ''} |")
    w = r["wall_s"]
    lines += [
        f"| process wall clock | {_fmt(w['python'])} | {_fmt(w['rust'], '.3f')} | "
        f"{_fmt(w['python'] / w['rust'] if w['rust'] else None, '.1f')}x |",
        "",
        f"`cargo build --release` took {r['cargo_build_s']:.1f} s (incremental). The `io` stage times "
        "uncached page reads (4 KiB, 8 KiB for pgvector), so the device sets its pace in both languages.",
        "",
        "## Do they compute the same thing?",
        "",
        f"- formula summary equal: **{p['formula']['equal']}** (max diff {p['formula']['max_abs_diff']:.2e})",
    ]
    if "graphs" in p:
        g = p["graphs"]
        lines.append(f"- graphs built independently: levels identical **{g['levels_identical']}**, entry "
                     f"identical **{g['entry_identical']}**, layer-0 lists identical for "
                     f"**{g['layer0_lists_identical_share']:.2%}** of nodes")
    t, sd = p["traces_same_graph"], p["stack_distances"]
    lines += [
        f"- same graph, page stream identical for **{t['identical_queries']}/{t['queries']}** queries",
        f"- LRU stack distances over {sd['references']:,} references equal: **{sd['equal']}** "
        f"(Python {sd['python_s']:.2f} s, Rust {sd['rust_s']:.3f} s)",
    ]
    for name, v in p["index_files"].items():
        lines.append(f"- {name} index file ({v['bytes']:,} B) SHA-256 equal: **{v['sha256_equal']}**")
    for name, v in p["curves"].items():
        lines.append(f"- {name}: largest gap in mean faults per query between the two runs "
                     f"{v['max_abs_faults_mean_diff']:.3g}")
    rc = p["recall_at_10"]
    lines += [f"- recall@10: Python {_fmt(rc['python'], '.3f')}, Rust {_fmt(rc['rust'], '.3f')}", ""]
    return "\n".join(lines)
