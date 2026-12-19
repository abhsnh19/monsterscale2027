"""The controlled experiment: restore identical bytes, change ONLY the memory limit."""
from __future__ import annotations

import json
import random
import subprocess
import time
from datetime import datetime, timezone

import numpy as np

from . import data
from .infra import (MB, ROOT, cgroup_stats, connect, delta, drop_caches, pgbench, probe_script, relation_sizes,
                    native, reset_work_volume, row_meta, set_io_cap, snapshot, start_pg, stop_pg, write_script)


def load_build(profile: str) -> dict:
    p = ROOT / "results" / profile / "build.json"
    if not p.exists():
        raise SystemExit(f"{p} missing: run `build --profile {profile}` first")
    return json.loads(p.read_text())


def limit_for(cfg: dict, working_set: int, ratio: float) -> int:
    return max(int(working_set / ratio / MB), cfg["sweep"]["min_limit_mb"])


def host_purge() -> bool:
    """Drop macOS's file cache beneath the VM disk image if passwordless sudo allows it."""
    if native():
        return False                     # no host layer beneath a native Linux box
    r = subprocess.run(["sudo", "-n", "purge"], capture_output=True, text=True)
    return r.returncode == 0


def start_arm(cfg: dict, limit_mb: int) -> dict:
    """Fresh copy of the golden bytes, cold caches, container with a hard memory cap."""
    t0 = time.time()
    reset_work_volume(cfg)
    drop_caches()
    purged = host_purge()
    start_pg(cfg, cfg["volumes"]["work"], limit_mb=limit_mb)
    cg = cgroup_stats(cfg["container"])
    if cg.get("memory_max") != limit_mb * MB:
        stop_pg(cfg)
        raise SystemExit(f"memory limit not enforced: asked {limit_mb * MB}, cgroup says {cg.get('memory_max')}")
    return {"restore_s": time.time() - t0, "host_purged": purged}


def prewarm(cfg: dict) -> float:
    t0 = time.time()
    with connect(cfg) as c:
        c.execute("SELECT pg_prewarm('vec', 'read')")
        c.execute("SELECT pg_prewarm('vec_emb_idx', 'read')")       # index last: freshest in cache
    return time.time() - t0


def explain_probe(cfg: dict, table: str, ef: int) -> dict:
    with connect(cfg) as c:
        c.execute(f"SET hnsw.ef_search = {ef}")
        plan = c.execute(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT id FROM vec ORDER BY emb <=> "
                         f"(SELECT v FROM {table} WHERE pid = 17) LIMIT 10").fetchone()[0][0]
    txt = json.dumps(plan)
    if "vec_emb_idx" not in txt:
        raise SystemExit("planner is NOT using the HNSW index; the experiment would be meaningless:\n" + txt[:600])
    root = plan["Plan"]
    return {"exec_ms": plan["Execution Time"], "shared_hit": root.get("Shared Hit Blocks"),
            "shared_read": root.get("Shared Read Blocks")}


def _done_keys(path) -> set:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        r = json.loads(line)
        keys.add((r["ratio"], r["rep"], r["skew"], r["ef_search"], r["clients"]))
    return keys


def _probe_info(build: dict, skew: str) -> tuple[str, int]:
    tbl = "probes_" + skew.replace(".", "_")
    if tbl not in build.get("probe_tables", {}):
        raise SystemExit(f"skew '{skew}' unavailable for this profile")
    return tbl, build["probe_tables"][tbl]


def _drift(series: list[dict]) -> float | None:
    if len(series) < 4:
        return None
    h = len(series) // 2
    a = np.mean([s["tps"] for s in series[:h]])
    b = np.mean([s["tps"] for s in series[h:]])
    return float(b / a) if a else None


def run_sweep(cfg: dict, profile: str, ratios: list[float] | None = None) -> None:
    sw = cfg["sweep"]
    build = load_build(profile)
    W = build["working_set_bytes"]
    out = ROOT / "results" / profile / "sweep.jsonl"
    done = _done_keys(out)
    ratios = ratios or sw["ratios"]
    combos = [(s, ef, cl) for s in sw["skews"] for ef in sw["ef_search"] for cl in sw["clients"]]
    for rep in range(sw["reps"]):
        order = list(ratios)
        random.Random(sw["shuffle_seed"] + rep).shuffle(order)       # no systematic drift across the ratio axis
        for pos, ratio in enumerate(order):
            pending = [k for k in combos if (ratio, rep, *k) not in done]
            if not pending:
                continue
            limit = limit_for(cfg, W, ratio)
            print(f"[rep {rep} arm {pos + 1}/{len(order)}] ratio {ratio} -> limit {limit} MB "
                  f"(index/limit {build['sizes']['index_bytes'] / MB / limit:.2f}x)", flush=True)
            arm = start_arm(cfg, limit)
            try:
                arm["prewarm_s"] = prewarm(cfg)
                for skew, ef, clients in pending:
                    tbl, n = _probe_info(build, skew)
                    script = write_script(cfg, f"q_{skew.replace('.', '_')}", probe_script(tbl, n))
                    explain = explain_probe(cfg, tbl, ef)
                    pgbench(cfg, script, clients, sw["warmup_s"], ef, progress=10)
                    a = snapshot(cfg)
                    res = pgbench(cfg, script, clients, sw["measure_s"], ef, log=True, progress=5)
                    b = snapshot(cfg)
                    rec = {"ts": datetime.now(timezone.utc).isoformat(), "profile": profile, "rep": rep,
                           "order_pos": pos, **row_meta(), "ratio": ratio, "limit_mb": limit, "working_set_mb": W / MB,
                           "index_mb": build["sizes"]["index_bytes"] / MB, "heap_mb": build["sizes"]["heap_bytes"] / MB,
                           "index_over_limit": build["sizes"]["index_bytes"] / MB / limit,
                           "skew": skew, "ef_search": ef, "clients": clients, "measure_s": sw["measure_s"],
                           "explain_cold_after_prewarm": explain, "steady_drift": _drift(res["series"]),
                           **{k: v for k, v in arm.items()}, **res,
                           **delta(a, b, sw["measure_s"], res["transactions"])}
                    with open(out, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"   ef={ef:<3} c={clients:<2} {skew:7s} tps={res['tps']:>9.1f} p50={res.get('lat_p50_ms', float('nan')):.2f}ms "
                          f"p99={res.get('lat_p99_ms', float('nan')):.2f}ms hit={rec['idx_hit_ratio']} "
                          f"devMB={rec['device_read_mb']:.0f} cpu={rec['cpu_cores']:.1f} oom={rec['oom_kill']}", flush=True)
                    if rec["oom_kill"]:
                        raise SystemExit("container was OOM-killed: arm invalid, raise min_limit_mb")
            finally:
                stop_pg(cfg)


def run_recall(cfg: dict, profile: str, ef_list=(10, 20, 40, 80, 100, 200, 400)) -> None:
    prof = cfg["profiles"][profile]
    build = load_build(profile)
    d = data.data_dir(profile)
    Q = np.load(d / "probes_uniform.npy")[:prof["n_recall_queries"]]
    gt = np.load(d / "gt.npy")
    start_arm(cfg, limit_for(cfg, build["working_set_bytes"], 0.6))
    results = []
    try:
        prewarm(cfg)
        with connect(cfg) as c:
            for ef in ef_list:
                c.execute(f"SET hnsw.ef_search = {ef}")
                lat, rec = [], []
                for i, q in enumerate(Q):
                    vec = "[" + ",".join(f"{x:.7g}" for x in q) + "]"
                    t0 = time.perf_counter()
                    ids = [r[0] for r in c.execute("SELECT id FROM vec ORDER BY emb <=> %s::vector LIMIT 10", (vec,)).fetchall()]
                    lat.append((time.perf_counter() - t0) * 1000)
                    rec.append(len(set(ids) & set(gt[i].tolist())) / 10)
                results.append({"ef_search": ef, "recall_at_10": float(np.mean(rec)),
                                "recall_min": float(np.min(rec)), "client_p50_ms": float(np.percentile(lat, 50)),
                                "client_p99_ms": float(np.percentile(lat, 99)), "queries": len(Q)})
                print(f"   ef={ef:<4} recall@10={results[-1]['recall_at_10']:.4f}  p50={results[-1]['client_p50_ms']:.2f}ms", flush=True)
    finally:
        stop_pg(cfg)
    (ROOT / "results" / profile / "recall.json").write_text(json.dumps(results, indent=2))


def run_coldstart(cfg: dict, profile: str) -> None:
    cs = cfg["coldstart"]
    build = load_build(profile)
    out = ROOT / "results" / profile / "coldstart.jsonl"
    for ratio in cs["ratios"]:
        limit = limit_for(cfg, build["working_set_bytes"], ratio)
        print(f"[coldstart] ratio {ratio} -> limit {limit} MB", flush=True)
        arm = start_arm(cfg, limit)                                    # caches cold, no prewarm
        try:
            tbl, n = _probe_info(build, "uniform")
            script = write_script(cfg, "q_uniform", probe_script(tbl, n))
            first = explain_probe(cfg, tbl, cs["ef_search"])
            a = snapshot(cfg)
            res = pgbench(cfg, script, cs["clients"], cs["duration_s"], cs["ef_search"], log=True, progress=1)
            b = snapshot(cfg)
            rec = {"profile": profile, **row_meta(), "ratio": ratio, "limit_mb": limit, "first_query": first, **arm, **res,
                   **delta(a, b, cs["duration_s"], res["transactions"])}
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        finally:
            stop_pg(cfg)


def run_iopscap(cfg: dict, profile: str) -> None:
    """QPS under emulated storage throughput. One arm per memory ratio; the IOPS cap is
    changed live (cgroup io.max) after an uncapped warm-up, so cache state is identical
    across cap levels. cap=None is the uncapped control within the same arm."""
    ic = cfg["iopscap"]
    build = load_build(profile)
    W = build["working_set_bytes"]
    out = ROOT / "results" / profile / "iopscap.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["ratio"], r["cap_iops"], r["clients"]))
    tbl, n = _probe_info(build, "uniform")
    ef = ic["ef_search"]
    for ratio in ic["ratios"]:
        pending = [(cap, cl) for cap in ic["caps"] for cl in ic["clients"] if (ratio, cap, cl) not in done]
        if not pending:
            continue
        limit = limit_for(cfg, W, ratio)
        print(f"[iopscap] ratio {ratio} -> limit {limit} MB", flush=True)
        arm = start_arm(cfg, limit)
        try:
            arm["prewarm_s"] = prewarm(cfg)
            script = write_script(cfg, "q_uniform", probe_script(tbl, n))
            explain_probe(cfg, tbl, ef)
            set_io_cap(cfg["container"], None)
            pgbench(cfg, script, 8, ic["warmup_s"], ef, progress=10)         # uncapped warm-up
            for cap, clients in pending:
                readback = set_io_cap(cfg["container"], cap)
                a = snapshot(cfg)
                res = pgbench(cfg, script, clients, ic["measure_s"], ef, log=True, progress=10)
                b = snapshot(cfg)
                d = delta(a, b, ic["measure_s"], res["transactions"])
                achieved = d["device_reads"] / ic["measure_s"]
                rec = {"ts": datetime.now(timezone.utc).isoformat(), "profile": profile, **row_meta(), "ratio": ratio,
                       "limit_mb": limit, "index_over_limit": build["sizes"]["index_bytes"] / MB / limit,
                       "ef_search": ef, "clients": clients, "cap_iops": cap, "io_max_readback": readback,
                       "achieved_iops": achieved,
                       "device_reads_per_query": (d["device_reads"] / res["transactions"]) if res["transactions"] else None,
                       "measure_s": ic["measure_s"], **res, **d}
                with open(out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                capstr = "uncapped" if cap is None else f"{cap}"
                print(f"   cap={capstr:>8} c={clients:<2} tps={res['tps']:>8.1f} p50={res.get('lat_p50_ms', float('nan')):.1f}ms "
                      f"p99={res.get('lat_p99_ms', float('nan')):.1f}ms achieved_iops={achieved:,.0f}", flush=True)
                if cap and achieved > cap * 1.2:
                    raise SystemExit(f"IOPS cap NOT enforced: asked {cap}, device saw {achieved:,.0f}/s. "
                                     f"Results from this arm are invalid.")
                if d["oom_kill"]:
                    raise SystemExit("container was OOM-killed: arm invalid")
        finally:
            stop_pg(cfg)
