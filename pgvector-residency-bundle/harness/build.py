"""Build the golden volume: load data, build HNSW once, freeze, checkpoint, stop."""
from __future__ import annotations

import subprocess
import time

import numpy as np

from . import data
from .infra import ROOT, connect, dump, env_info, fresh_volume, pm_cmd, relation_sizes, start_pg, stop_pg


def build(cfg: dict, profile: str) -> dict:
    prof = cfg["profiles"][profile]
    meta = data.prepare(profile, prof)
    d = data.data_dir(profile)
    X = np.load(d / "corpus.npy", mmap_mode="r")
    dim = prof["dim"]

    fresh_volume(cfg["volumes"]["golden"])
    start_pg(cfg, cfg["volumes"]["golden"], limit_mb=None, build=True)
    report: dict = {"profile": profile, "prof": prof, "gate": meta.get("gate")}
    try:
        with connect(cfg) as c:
            c.execute("CREATE EXTENSION vector")
            c.execute("CREATE EXTENSION pg_prewarm")
            c.execute(f"CREATE TABLE vec (id int NOT NULL, emb vector({dim}))")
            t0 = time.time()
            data.copy_vectors(c, "vec", X, dim)
            report["load_s"] = time.time() - t0
            n = c.execute("SELECT count(*) FROM vec").fetchone()[0]
            assert n == prof["rows"], f"loaded {n} rows, expected {prof['rows']}"
            # prove the table really holds distinct vectors (the original sin)
            # one query, one sample: two separate TABLESAMPLE queries would draw different rows
            d_sample, total_sample = c.execute(
                "SELECT count(DISTINCT emb), count(*) FROM (SELECT emb FROM vec TABLESAMPLE SYSTEM (1) LIMIT 20000) s").fetchone()
            report["db_distinct_sample"] = [d_sample, total_sample]
            assert d_sample >= 0.999 * total_sample, f"table holds duplicates: {d_sample}/{total_sample}"

            # Build inside the container (psql over the unix socket): a multi-hour statement
            # on an idle forwarded TCP connection is an avoidable risk.
            print("building HNSW index ...", flush=True)
            t0 = time.time()
            r = subprocess.run(
                [*pm_cmd("exec", cfg["container"]), "psql", "-U", "postgres", "-d", cfg["db"], "-v", "ON_ERROR_STOP=1",
                 "-c", f"CREATE INDEX vec_emb_idx ON vec USING hnsw (emb vector_cosine_ops) "
                       f"WITH (m = {prof['m']}, ef_construction = {prof['ef_construction']})"],
                capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("index build failed: " + r.stderr[-800:])
            report["build_s"] = time.time() - t0
            report["spilled_maintenance_work_mem"] = "no longer fits into maintenance_work_mem" in (r.stdout + r.stderr)
            print(f"  built in {report['build_s']:.0f}s (spilled maintenance_work_mem: {report['spilled_maintenance_work_mem']})", flush=True)

            for skew in ("uniform", "zipf1.1"):
                f = d / f"probes_{skew}.npy"
                if not f.exists():
                    continue
                tbl = "probes_" + skew.replace(".", "_")
                P = np.load(f)
                c.execute(f"CREATE TABLE {tbl} (pid int PRIMARY KEY, v vector({dim}))")
                with c.cursor().copy(f"COPY {tbl} (pid, v) FROM STDIN") as cp:
                    for i, row in enumerate(P, start=1):
                        cp.write_row((i, "[" + ",".join(f"{x:.7g}" for x in row) + "]"))
                report.setdefault("probe_tables", {})[tbl] = len(P)

            print("vacuum freeze + analyze + checkpoint", flush=True)
            c.execute("VACUUM (FREEZE, ANALYZE) vec")
            c.execute("CHECKPOINT")
        report["sizes"] = relation_sizes(cfg)
        report["bytes_per_row"] = {"index": report["sizes"]["index_bytes"] / prof["rows"],
                                   "heap": report["sizes"]["heap_bytes"] / prof["rows"],
                                   "toast": report["sizes"]["toast_bytes"] / prof["rows"]}
        report["working_set_bytes"] = report["sizes"]["index_bytes"] + report["sizes"]["heap_bytes"] + report["sizes"]["toast_bytes"]
        report["env"] = env_info(cfg)
    finally:
        stop_pg(cfg)
    dump(ROOT / "results" / profile / "build.json", report)
    s = report["sizes"]
    print(f"index {s['index_bytes'] / 1e6:,.0f} MB, heap {s['heap_bytes'] / 1e6:,.0f} MB, toast {s['toast_bytes'] / 1e6:,.0f} MB "
          f"({report['bytes_per_row']['index']:.0f} index bytes/row)")
    return report
