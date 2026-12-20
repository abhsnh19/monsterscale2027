"""Command line: `python -m hnsw_cliff {formula,data,run,plot,bench}`.

`run` takes the same flags as the Rust binary (`rust/target/release/hnsw-cliff run`)
and writes the same results schema, so either can produce a figure.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import formats, formula
from .data import brute_force_topk, make_dataset, pgvh_corpus, pgvh_probes, skew_name
from .hnsw import HNSW, KIND_HEAP, KIND_LINKS, KIND_UPPER, KIND_VECTOR
from .layout import make_layouts
from .pageio import UncachedReader, calibrate, io_curve, write_index
from .replay import FaultModel

HERE = Path(__file__).resolve().parent.parent
# cache size / working set. Includes 1/x for every x the pgvector harness sweeps
# (0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2, 3, 4), so the two curves share points.
RATIOS = [1.6666666666666667, 1.25, 1.1111111111111112, 1.0, 0.95, 0.9090909090909091, 0.9, 0.85, 0.8, 0.7,
          0.6666666666666666, 0.6, 0.5, 0.4, 0.3333333333333333, 0.3, 0.25, 0.2, 0.1, 0.05]
IO_RATIOS = [1.0, 0.8, 0.6666666666666666, 0.5, 0.3333333333333333, 0.25, 0.1]
RECALL_QUERIES = 200


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


# ---------------------------------------------------------------- formula
def cmd_formula(a) -> int:
    s = formula.summary(a.d, a.M, a.ram_gib, a.threads)
    print(f"d={a.d} M={a.M} RAM={a.ram_gib:g} GiB")
    print(f"  level-0 record (4d + 8M + 12)       {s['level0_record_bytes']:>10,} B")
    print(f"  vector share / graph share         {s['vector_share']:>9.1%} / {s['graph_share']:.1%}")
    print(f"  upper layers (4M+4)/(M-1)           {s['upper_layer_bytes']:>10.2f} B")
    print(f"  capacity, level-0 only              {s['capacity_level0_only']:>13,}")
    for plat in formula.MUTEX:
        print(f"  full per-element bytes, {plat:<12} {s['full_bytes_' + plat]:>9.1f} B"
              f"  -> capacity {s['capacity_full_' + plat]:,}")
    print("\n  variant                    hnswlib B  graph  ratio |  FAISS B  graph  ratio")
    for r in s["quantization"]:
        print(f"  {r['variant']:<25} {r['hnswlib_bytes']:>9,} {r['hnswlib_graph_share']:>6.1%}"
              f" {r['hnswlib_ratio']:>6.2f}x | {r['faiss_bytes']:>7,} {r['faiss_graph_share']:>6.1%}"
              f" {r['faiss_ratio']:>6.2f}x")
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=2))
    return 0


# ---------------------------------------------------------------- data
def default_clusters(n: int) -> int:
    """The pgvector harness keeps about 1,000 rows per cluster (4M rows, 4,000 clusters)."""
    return max(1, n // 1000)


def write_dataset(out: Path, n: int, d: int, queries: int, skew: float, seed: int,
                  generator: str = "pgvh", clusters: int | None = None, sigma: float = 0.7,
                  n_probes: int = 5000) -> Path:
    """Synthetic data as base.fvecs + queries.fvecs (first half warm-up, second half measured)."""
    out.mkdir(parents=True, exist_ok=True)
    meta = {"n": n, "d": d, "queries_per_half": queries, "skew": skew, "seed": seed}
    if generator == "pgvh":
        clusters = clusters or default_clusters(n)
        base = pgvh_corpus(n, d, clusters, sigma, seed=seed)
        # draw what the pgvector harness draws, then slice, so the queries are its probe file's first rows
        drawn = max(n_probes, 2 * queries)
        q = pgvh_probes(d, clusters, sigma, drawn, seed=seed, skew=skew_name(skew))[: 2 * queries]
        meta |= {"generator": "pgvh (abhsnh19/monsterscale2027 datagen.gen_synthetic + gen_probes)",
                 "clusters": clusters, "sigma": sigma, "probes": skew_name(skew), "n_probes": drawn}
    elif generator == "lowrank":
        base, warm, meas = make_dataset(n, d, queries, query_skew=skew, seed=seed)
        q = np.concatenate([warm, meas])
        meta |= {"generator": "lowrank (hnsw_cliff.data.make_dataset)"}
    else:
        raise ValueError(f"unknown generator {generator}")
    formats.write_fvecs(out / "base.fvecs", base)
    formats.write_fvecs(out / "queries.fvecs", q)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def load_dataset(data_dir: Path, probes: str = "uniform", queries: int | None = None):
    """base + (warm-up, measured) queries from either data folder format.

    Ours: base.fvecs + queries.fvecs, all queries used.
    The pgvector harness's data/<profile>: corpus.npy + probes_<probes>.npy,
    the first 2 x `queries` probes used.
    """
    if (data_dir / "base.fvecs").exists():
        base = formats.read_fvecs(data_dir / "base.fvecs")
        q = formats.read_fvecs(data_dir / "queries.fvecs")
    elif (data_dir / "corpus.npy").exists():
        base = formats.read_npy_f32(data_dir / "corpus.npy")
        q = formats.read_npy_f32(data_dir / f"probes_{probes}.npy")
        if queries:
            q = q[: 2 * queries]
    else:
        raise FileNotFoundError(f"{data_dir}: no base.fvecs or corpus.npy")
    if len(q) < 2 or q.shape[1] != base.shape[1]:
        raise ValueError(f"{data_dir}: need at least 2 queries of dimension {base.shape[1]}")
    half = len(q) // 2
    return base, q[:half], q[half : 2 * half]


def cmd_data(a) -> int:
    out = write_dataset(Path(a.out), a.n, a.d, a.queries, a.skew, a.seed, a.generator, a.clusters, a.sigma,
                        a.n_probes)
    _log(f"wrote {out}")
    return 0


# ---------------------------------------------------------------- run
def _save(out: dict, path: Path) -> None:
    out["generated"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    path.write_text(json.dumps(out, indent=2))


def cmd_run(a) -> int:
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    out_dir = Path(a.out)
    cache = Path(a.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if a.data:
        data_dir = Path(a.data)
    else:
        data_dir = cache / (f"data-{a.generator}-n{a.n}-d{a.d}-q{a.queries}-skew{a.skew:g}-seed{a.seed}"
                            f"-c{a.clusters or default_clusters(a.n)}-p{a.n_probes}")
        if not (data_dir / "base.fvecs").exists():
            write_dataset(data_dir, a.n, a.d, a.queries, a.skew, a.seed, a.generator, a.clusters, a.sigma,
                          a.n_probes)
    base, warm, meas = load_dataset(data_dir, a.probes, a.queries)
    n, d = base.shape
    nq = len(warm)
    timings["load_s"] = time.perf_counter() - t0

    tag = a.tag or f"n{n}-d{d}-M{a.M}-ef{a.ef}-{data_dir.name}"
    jpath = out_dir / f"run-{tag}.json"
    out: dict = {
        "implementation": "python",
        "config": {"data": str(data_dir), "n": n, "d": d, "M": a.M, "efc": a.efc, "ef": a.ef,
                   "metric": a.metric, "queries": nq, "seed": a.seed, "ratios": a.ratios,
                   "io_ratios": a.io_ratios, "io_queries": a.io_queries, "skew": _data_skew(data_dir)},
        "formula": formula.summary(d, a.M),
        "platform": {"sys": sys.platform, "page": 4096},
    }

    t0 = time.perf_counter()
    graph_path = Path(a.graph) if a.graph else cache / f"graph-{data_dir.name}-{a.metric}-M{a.M}-efc{a.efc}-seed{a.seed}.py.hnswg"
    if graph_path.exists() and not a.rebuild:
        _log(f"loading graph {graph_path.name}")
        h = HNSW.load(graph_path, base)
        if h.metric != a.metric:
            raise ValueError(f"{graph_path}: graph was built with metric {h.metric}, run asks for {a.metric}")
        timings["build_s"] = 0.0
        timings["graph_load_s"] = time.perf_counter() - t0
    else:
        if a.graph:
            raise FileNotFoundError(a.graph)
        _log(f"building HNSW n={n:,} d={d} M={a.M} efC={a.efc}")
        h = HNSW(d, M=a.M, ef_construction=a.efc, seed=a.seed, capacity=n, metric=a.metric)
        step = max(1, n // 10)
        for i, x in enumerate(base):
            h.add(x)
            if (i + 1) % step == 0:
                _log(f"  {i + 1:,}/{n:,} inserted ({time.perf_counter() - t0:.0f}s)")
        timings["build_s"] = time.perf_counter() - t0
        h.save(graph_path)
    if a.save_graph:
        h.save(a.save_graph)

    _log(f"tracing {2 * nq} queries at ef={a.ef}")
    t0 = time.perf_counter()
    traces, results = [], []
    for q in np.concatenate([warm, meas]):
        tr: list[tuple[int, int]] = []
        results.append(h.search(q, k=10, ef=a.ef, trace=tr))
        traces.append(tr)
    timings["trace_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    n_check = min(RECALL_QUERIES, nq)
    truth = brute_force_topk(base, meas[:n_check], 10, a.metric)
    got = results[nq : nq + n_check]
    out["recall_at_10"] = float(np.mean([len(set(g) & set(t)) / 10 for g, t in zip(got, truth.tolist())]))
    timings["recall_s"] = time.perf_counter() - t0
    _log(f"recall@10 = {out['recall_at_10']:.3f} on {n_check} queries")

    kinds = [np.asarray([k for k, _ in tr]) for tr in traces[nq:]]
    out["trace"] = {
        "hops_mean": float(np.mean([(k == KIND_LINKS).sum() for k in kinds])),
        "vector_reads_mean": float(np.mean([(k == KIND_VECTOR).sum() for k in kinds])),
        "upper_reads_mean": float(np.mean([(k == KIND_UPPER).sum() for k in kinds])),
        "heap_reads_mean": float(np.mean([(k == KIND_HEAP).sum() for k in kinds])),
    }
    _save(out, jpath)

    layouts = make_layouts(n, d, a.M, levels=h.levels)
    variants = {
        "colocated": (layouts["colocated"], False),
        "split": (layouts["split"], False),
        "split-graph-pinned": (layouts["split"], True),
        "pgvector": (layouts["pgvector"], False),
    }
    ratios = _floats(a.ratios)
    io_ratios = _floats(a.io_ratios)
    out["layouts"] = {}
    timings["replay_s"] = 0.0
    timings["io_s"] = 0.0
    for name, (lay, pin) in variants.items():
        _log(f"replaying {name}: {lay.total_pages:,} pages")
        t0 = time.perf_counter()
        qpages = [lay.pages_for_trace(tr) for tr in traces]
        if a.dump_pages and name == "pgvector":
            formats.write_pages(a.dump_pages, qpages)
        pinned = lay.graph_pages() if pin else np.empty(0, dtype=np.int64)
        model = FaultModel(qpages, nq, lay.total_pages, pinned=pinned)
        graph = lay.graph_pages()
        mp = qpages[nq:]
        entry = {
            "total_pages": lay.total_pages,
            "index_bytes": lay.total_bytes,
            "pinned_pages": int(len(pinned)),
            "pages_touched_mean": float(np.mean([len(p) for p in mp])),
            "distinct_pages_mean": float(np.mean([len(np.unique(p)) for p in mp])),
            "graph_touch_share": float(np.mean([np.isin(p, graph).mean() for p in mp])) if len(graph) else None,
            "curve": model.curve(ratios),
        }
        if hasattr(lay, "sizes"):
            entry["sizes"] = lay.sizes()
        timings["replay_s"] += time.perf_counter() - t0
        if a.io_queries > 0:
            t0 = time.perf_counter()
            bin_path = cache / f"index-{lay.name}-{tag}.py.bin"
            write_index(h, lay, bin_path)
            with UncachedReader(bin_path, lay.page) as rd:
                if "calibration" not in out:
                    out["calibration"] = calibrate(rd, lay.total_pages, seed=a.seed)
                    c = out["calibration"]
                    _log(f"device: random 4K p50 {c['random_us_p50']:.0f} us, p99 {c['random_us_p99']:.0f} us,"
                         f" same-page p50 {c['same_page_us_p50']:.0f} us ({c['mode']})")
                entry["io"] = io_curve(rd, model, io_ratios, a.io_queries)
            timings["io_s"] += time.perf_counter() - t0
        out["layouts"][name] = entry
        _save(out, jpath)

    timings["total_s"] = time.perf_counter() - t_start
    out["timings"] = timings
    _save(out, jpath)
    _write_csv(out, out_dir / f"run-{tag}.csv")
    _print_table(out)
    if not a.no_plot:
        try:
            plot_run(out, out_dir / f"run-{tag}.png")
        except ImportError:
            _log("matplotlib not installed; skipped the plot")
    _log(f"wrote {jpath}")
    return 0


def _data_skew(data_dir: Path):
    meta = data_dir / "meta.json"
    if meta.exists():
        return json.loads(meta.read_text()).get("skew")
    return None


def _write_csv(out: dict, path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layout", "cache_ratio", "index_over_cache", "faults_mean", "faults_p50",
                    "faults_p99", "hit_rate", "io_us_p50", "io_us_p99"])
        for name, e in out["layouts"].items():
            io = {r["cache_ratio"]: r for r in e.get("io", []) if r.get("feasible")}
            for r in e["curve"]:
                if not r.get("feasible"):
                    continue
                i = io.get(r["cache_ratio"], {})
                w.writerow([name, r["cache_ratio"], round(r["index_over_cache"], 3),
                            round(r["faults_mean"], 2), r["faults_p50"], r["faults_p99"],
                            round(r["hit_rate"], 4), i.get("io_us_p50", ""), i.get("io_us_p99", "")])


def _print_table(out: dict) -> None:
    print("\nfaults per query (mean / p99) by index size over cache size")
    names = list(out["layouts"])
    print(f"{'index/cache':>12} " + " ".join(f"{n:>22}" for n in names))
    curves = {n: {r["cache_ratio"]: r for r in out["layouts"][n]["curve"]} for n in names}
    for r in _floats(out["config"]["ratios"]):
        cells = []
        for n in names:
            row = curves[n][r]
            cells.append(f"{row['faults_mean']:>12.1f} / {row['faults_p99']:>6.0f}" if row.get("feasible") else f"{'(graph > cache)':>22}")
        print(f"{1 / r:>12.2f} " + " ".join(cells))


# ---------------------------------------------------------------- plot
def plot_run(out: dict, path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache" / "mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"colocated": "#1f5fa8", "split": "#c2571a", "split-graph-pinned": "#2e8540", "pgvector": "#7a3e9d"}
    has_io = any(e.get("io") for e in out["layouts"].values())
    fig, axes = plt.subplots(1, 2 if has_io else 1, figsize=(12 if has_io else 7, 4.5), squeeze=False)
    ax = axes[0][0]
    for name, e in out["layouts"].items():
        rows = [r for r in e["curve"] if r.get("feasible")]
        x = [r["index_over_cache"] for r in rows]
        ax.plot(x, [r["faults_mean"] for r in rows], "-o", ms=3, color=colors.get(name), label=f"{name} mean")
        ax.plot(x, [r["faults_p99"] for r in rows], "--", color=colors.get(name), alpha=0.6, label=f"{name} p99")
    ax.axvline(1.0, color="#888", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("working set / page-cache size")
    ax.set_ylabel("page faults per query")
    ax.set_title("Faults per query (LRU replay of real search traces)")
    ax.legend(fontsize=7)
    if has_io:
        ax = axes[0][1]
        for name, e in out["layouts"].items():
            rows = [r for r in e.get("io", []) if r.get("feasible")]
            if not rows:
                continue
            x = [r["index_over_cache"] for r in rows]
            ax.plot(x, [r["io_us_p50"] / 1000 for r in rows], "-o", ms=3, color=colors.get(name), label=f"{name} p50")
            ax.plot(x, [r["io_us_p99"] / 1000 for r in rows], "--", color=colors.get(name), alpha=0.6, label=f"{name} p99")
        ax.axvline(1.0, color="#888", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("working set / page-cache size")
        ax.set_ylabel("I/O time per query (ms)")
        mode = out.get("calibration", {}).get("mode", "")
        ax.set_title(f"Measured pread time per query ({mode})")
        ax.legend(fontsize=7)
    c = out["config"]
    fig.text(0.01, 0.01, f"{out.get('implementation', '')}: n={c['n']:,} d={c['d']} M={c['M']} ef={c['ef']} "
             f"{c.get('metric', 'l2')} "
             f"queries={c['queries']} skew={c.get('skew')} recall@10={out.get('recall_at_10', float('nan')):.3f}"
             "  synthetic data", fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cmd_plot(a) -> int:
    out = json.loads(Path(a.json).read_text())
    plot_run(out, Path(a.png or Path(a.json).with_suffix(".png")))
    return 0


def cmd_bench(a) -> int:
    from .bench import run_bench

    return run_bench(a)


# ---------------------------------------------------------------- main
def _run_flags(r) -> None:
    """Flags shared by `run` and `bench`; the Rust binary accepts the same ones."""
    r.add_argument("--data", help="base.fvecs + queries.fvecs, or a pgvector-harness data folder "
                                  "(corpus.npy + probes_<probes>.npy); generated if omitted")
    r.add_argument("--probes", default="uniform", help="probe file of a pgvector-harness folder: uniform or zipf1.1")
    _data_flags(r)
    r.add_argument("--M", type=int, default=16)
    r.add_argument("--efc", type=int, default=64, help="efConstruction")
    r.add_argument("--ef", type=int, default=40, help="efSearch (pgvector's hnsw.ef_search default is 40)")
    r.add_argument("--metric", choices=["cosine", "l2"], default="cosine",
                   help="cosine matches pgvector's vector_cosine_ops; l2 matches hnswlib's L2Space")
    r.add_argument("--seed", type=int, default=1, help="level draws, and the data seed when generating (pgvh uses 1)")
    r.add_argument("--ratios", default=",".join(map(str, RATIOS)), help="cache size / working set")
    r.add_argument("--io-ratios", default=",".join(map(str, IO_RATIOS)))
    r.add_argument("--io-queries", type=int, default=100, help="0 skips the pread timing")
    r.add_argument("--out", default=str(HERE / "results"))
    r.add_argument("--cache", default=str(HERE / ".cache"))
    r.add_argument("--tag")


def _data_flags(r) -> None:
    """Data generation flags, shared by `data`, `run` and `bench`."""
    r.add_argument("--n", type=int, default=20000, help="vectors to generate")
    r.add_argument("--d", type=int, default=256, help="dimension (the pgvector harness's main profile uses 256)")
    r.add_argument("--queries", type=int, default=400, help="warm-up queries, and the same number measured")
    r.add_argument("--skew", type=float, default=0.0, help="Zipf exponent over query clusters (pgvh: 1.1 = zipf1.1)")
    r.add_argument("--generator", choices=["pgvh", "lowrank"], default="pgvh",
                   help="pgvh = the pgvector harness's corpus; lowrank = the original low-intrinsic-dimension mixture")
    r.add_argument("--clusters", type=int, help="pgvh clusters (default n/1000, the pgvector harness's density)")
    r.add_argument("--sigma", type=float, default=0.7, help="pgvh noise norm")
    r.add_argument("--n-probes", type=int, default=5000,
                   help="pgvh probes drawn before the first 2 x --queries are kept; the pgvector harness "
                        "draws 5000 (smoke) or 20000 (main), and only the same count gives the same probes")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="hnsw_cliff")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("formula", help="bytes per vector and capacity, checked against hnswlib source")
    f.add_argument("--d", type=int, default=768)
    f.add_argument("--M", type=int, default=16)
    f.add_argument("--ram-gib", type=float, default=128.0)
    f.add_argument("--threads", type=int, default=1, help="concurrent search threads (visited lists)")
    f.add_argument("--json")
    f.set_defaults(func=cmd_formula)

    dd = sub.add_parser("data", help="write synthetic base.fvecs and queries.fvecs")
    dd.add_argument("out")
    _data_flags(dd)
    dd.add_argument("--seed", type=int, default=1, help="pgvh uses seed 1 for corpus and probes")
    dd.set_defaults(func=cmd_data)

    r = sub.add_parser("run", help="build, trace, replay and time one configuration")
    _run_flags(r)
    r.add_argument("--graph", help="load this .hnswg instead of building")
    r.add_argument("--save-graph", help="also write the graph here")
    r.add_argument("--dump-pages", help="write the pgvector page stream of every query (.pages); it has "
                                        "one entry per trace event, so equal streams mean equal traces")
    r.add_argument("--rebuild", action="store_true")
    r.add_argument("--no-plot", action="store_true")
    r.set_defaults(func=cmd_run)

    pl = sub.add_parser("plot", help="redraw the figure from a run JSON (Python or Rust)")
    pl.add_argument("json")
    pl.add_argument("--png")
    pl.set_defaults(func=cmd_plot)

    b = sub.add_parser("bench", help="run Python and Rust on the same data, time both, check they agree")
    _run_flags(b)
    b.add_argument("--cargo", default="cargo")
    b.add_argument("--skip-python", action="store_true", help="time Rust only (parity checks still run)")
    b.set_defaults(func=cmd_bench)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
