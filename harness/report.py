"""Aggregate raw JSONL into tables. Charts are produced separately from these CSVs."""
from __future__ import annotations

import json

import pandas as pd

from .infra import ROOT

KEYS = ["ratio", "ef_search", "clients", "skew"]


def load_sweep(profile: str) -> pd.DataFrame:
    p = ROOT / "results" / profile / "sweep.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    df = pd.DataFrame(rows).drop(columns=["series", "explain_cold_after_prewarm"], errors="ignore")
    return df


def summarize(profile: str) -> pd.DataFrame:
    df = load_sweep(profile)
    cols = ["limit_mb", "index_over_limit", "tps", "lat_avg_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms",
            "idx_hit_ratio", "pages_per_query", "page_reads_per_query", "device_kb_per_query", "device_read_mb",
            "pg_avg_read_ms", "cpu_cores", "steady_drift", "oom_kill"]
    g = df.groupby(KEYS)[cols].median(numeric_only=True)
    g["reps"] = df.groupby(KEYS).size()
    g = g.reset_index().sort_values(["skew", "ef_search", "clients", "ratio"])
    out = ROOT / "results" / profile / "summary.csv"
    g.to_csv(out, index=False)
    return g


def headline(profile: str, ef: int = 40, clients: int = 8, skew: str = "uniform") -> pd.DataFrame:
    g = summarize(profile)
    h = g[(g["ef_search"] == ef) & (g["clients"] == clients) & (g["skew"] == skew)].copy()
    base = h.loc[h.ratio.idxmin(), "tps"]
    h["tps_vs_resident"] = h["tps"] / base
    h["slowdown_x"] = base / h["tps"]
    show = ["ratio", "limit_mb", "index_over_limit", "tps", "lat_p50_ms", "lat_p99_ms", "idx_hit_ratio",
            "page_reads_per_query", "device_kb_per_query", "cpu_cores", "slowdown_x"]
    return h[show]
