"""Index-size model: measured bytes/row as a function of dimension and m."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import data, datagen
from .infra import ROOT, connect, fresh_volume, podman, start_pg, stop_pg


def run_sizing(cfg: dict) -> pd.DataFrame:
    sz = cfg["sizing"]
    vol = "pgvh-scratch"
    fresh_volume(vol)
    start_pg(cfg, vol, limit_mb=None, build=True)
    rows = []
    points = sorted({(d, m) for d in sz["dims"] for m in sz["ms"]} | {tuple(x) for x in sz.get("extra", [])})
    try:
        with connect(cfg) as c:
            c.execute("CREATE EXTENSION vector")
            for dim in sorted({d for d, _ in points}):
                X = datagen.gen_synthetic(f"/tmp/sizing_{dim}.npy", sz["rows"], dim, 200, 0.7)
                c.execute(f"DROP TABLE IF EXISTS s{dim}")
                c.execute(f"CREATE TABLE s{dim} (emb vector({dim}))")
                data.copy_vectors(c, f"s{dim}", X, dim, with_id=False, progress=False)
                c.execute(f"VACUUM (FREEZE, ANALYZE) s{dim}")
                for d2, m in points:
                    if d2 != dim:
                        continue
                    t0 = time.time()
                    c.execute(f"CREATE INDEX s{dim}_h ON s{dim} USING hnsw (emb vector_cosine_ops) WITH (m={m}, ef_construction={max(64, 2 * m)})")
                    build_s = time.time() - t0
                    idx, heap, total = c.execute(
                        f"SELECT pg_relation_size('s{dim}_h'), pg_relation_size('s{dim}'), pg_total_relation_size('s{dim}')").fetchone()
                    toast = c.execute(f"SELECT pg_total_relation_size('s{dim}') - pg_relation_size('s{dim}') - pg_indexes_size('s{dim}')").fetchone()[0]
                    n = sz["rows"]
                    rows.append({"dim": dim, "m": m, "rows": n, "index_bytes_per_row": idx / n,
                                 "heap_bytes_per_row": heap / n, "toast_bytes_per_row": toast / n,
                                 "vector_payload_bytes": 4 * dim + 8, "build_s": build_s})
                    print(f"  dim={dim:<5} m={m:<3} index={idx / n:7.0f} B/row heap={heap / n:7.0f} toast={toast / n:7.0f} build={build_s:5.1f}s", flush=True)
                    c.execute(f"DROP INDEX s{dim}_h")
                c.execute(f"DROP TABLE s{dim}")
    finally:
        stop_pg(cfg)
        podman("volume", "rm", "-f", vol, check=False)
    df = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "sizing.csv", index=False)
    # simple linear model: index bytes/row ~ a + b*(4*dim) + c*m
    A = np.column_stack([np.ones(len(df)), 4 * df["dim"], df["m"]])
    coef, *_ = np.linalg.lstsq(A, df["index_bytes_per_row"].to_numpy(), rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((df["index_bytes_per_row"] - pred) ** 2))
    ss_tot = float(np.sum((df["index_bytes_per_row"] - df["index_bytes_per_row"].mean()) ** 2))
    model = {"a_const": coef[0], "b_per_payload_byte": coef[1], "c_per_m": coef[2], "r2": 1 - ss_res / ss_tot}
    (out / "sizing_model.json").write_text(json.dumps(model, indent=2))
    print("model: index_bytes/row ~ %.0f + %.3f*(4*dim) + %.1f*m   (R^2 = %.4f)" % (coef[0], coef[1], coef[2], model["r2"]))
    return df
