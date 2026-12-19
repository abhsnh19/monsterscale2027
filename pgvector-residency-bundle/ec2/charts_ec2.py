"""Charts for one EC2 profile -> results/<profile>/charts/*.png (does not touch results/charts).

  uv run python ec2/charts_ec2.py --profile auto [--compare main]   # --compare overlays a local profile's curve
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness import report  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False})


def sel(g, ef=40, c=8, skew="uniform"):
    return g[(g["ef_search"] == ef) & (g["clients"] == c) & (g["skew"] == skew)].sort_values("ratio")


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--compare", help="another profile (e.g. main) to overlay as a grey reference")
    a = ap.parse_args()
    out = ROOT / "results" / a.profile / "charts"
    out.mkdir(parents=True, exist_ok=True)
    g = report.summarize(a.profile)
    label = ""
    p = ROOT / "results" / a.profile / "build.json"
    if p.exists():
        env = json.loads(p.read_text()).get("env", {})
        label = f"{env.get('storage_label', '')} {env.get('host', {}).get('instance_type', '')}".strip()

    # 1. the cliff: throughput as % of resident + disk MB/query
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for prof, col, name in ((a.profile, BLUE, a.profile), (a.compare, "#9a9a95", a.compare)):
        if not prof:
            continue
        d = sel(report.summarize(prof) if prof != a.profile else g)
        if d.empty:
            continue
        pct = d["tps"] / d["tps"].iloc[0] * 100
        ax1.plot(d["ratio"], pct, color=col, lw=2, marker="o", ms=6, mfc=col, mec=SURF, mew=2)
        ax2.plot(d["ratio"], d["device_kb_per_query"] / 1024, color=col, lw=2, marker="o", ms=6, mfc=col, mec=SURF, mew=2)
        ax1.annotate(f"{name}: {pct.iloc[-1]:.0f}% at 4x", (d["ratio"].iloc[-1], pct.iloc[-1]), xytext=(-8, 12),
                     textcoords="offset points", ha="right", color=INK, fontsize=10)
    ax1.set_ylabel("throughput, % of fully-resident")
    ax1.set_ylim(0, 110)
    ax2.set_ylabel("disk read per query, MB")
    ax2.set_xlabel("data size (index + heap) / container memory limit")
    for ax in (ax1, ax2):
        ax.axvline(1.0, color=MUTED, lw=1, ls=":")
        style(ax)
    ax1.set_title(f"HNSW throughput vs. memory pressure ({label}; ef=40, 8 clients)", loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "cliff.png", dpi=200)
    plt.close(fig)

    # 2. latency percentiles vs ratio
    fig, ax = plt.subplots(figsize=(9, 5))
    d = sel(g)
    for col, key, name in ((BLUE, "lat_p50_ms", "p50"), (ORANGE, "lat_p99_ms", "p99")):
        ax.plot(d["ratio"], d[key], color=col, lw=2, marker="o", ms=6, mfc=col, mec=SURF, mew=2)
        ax.annotate(name, (d["ratio"].iloc[-1], d[key].iloc[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=INK)
    ax.set_yscale("log")
    ax.set_ylabel("latency, ms (log)")
    ax.set_xlabel("data size / memory limit")
    ax.set_title("Query latency vs. memory pressure (ef=40, 8 clients)", loc="left", color=INK, fontsize=12)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "latency.png", dpi=200)
    plt.close(fig)

    # 3. zipf vs uniform, if present
    z = sel(g, skew="zipf1.1")
    if not z.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        for sk, col in (("uniform", BLUE), ("zipf1.1", ORANGE)):
            d = sel(g, skew=sk)
            ax.plot(d["ratio"], d["tps"], color=col, lw=2, marker="o", ms=6, mfc=col, mec=SURF, mew=2)
            ax.annotate(sk, (d["ratio"].iloc[3], d["tps"].iloc[3]), xytext=(0, 12 if sk != "uniform" else -20),
                        textcoords="offset points", ha="center", color=INK)
        ax.set_ylabel("QPS")
        ax.set_xlabel("data size / memory limit")
        ax.set_ylim(0)
        ax.set_title("Skewed vs. uniform queries (8 clients, ef=40)", loc="left", color=INK, fontsize=12)
        style(ax)
        fig.tight_layout()
        fig.savefig(out / "zipf.png", dpi=200)
        plt.close(fig)

    # 4. IOPS caps
    ip = ROOT / "results" / a.profile / "iopscap.jsonl"
    if ip.exists():
        df = pd.DataFrame([json.loads(line) for line in ip.read_text().splitlines()])
        df = df[df.clients == 8]
        order = sorted(df.cap_iops.dropna().unique(), reverse=True)
        labels = ["uncapped"] + [f"{int(c) // 1000}K" if c >= 1000 else str(int(c)) for c in order]
        fig, ax = plt.subplots(figsize=(9, 5))
        for r, col in zip(sorted(df.ratio.unique()), (BLUE, ORANGE, AQUA)):
            d = df[df.ratio == r]
            y = [d[d.cap_iops.isna()].tps.iloc[0]] + [d[d.cap_iops == c].tps.iloc[0] for c in order]
            ax.plot(labels, y, color=col, lw=2, marker="o", ms=6, mfc=col, mec=SURF, mew=2)
            ax.annotate(f"{r}x", (len(labels) - 1, y[-1]), xytext=(10, 0), textcoords="offset points", va="center", color=INK)
        ax.set_yscale("log")
        ax.set_ylabel("QPS (log)")
        ax.set_xlabel("read IOPS cap (cgroup io.max)")
        ax.set_title("Same cliff, slower disk (8 clients, ef=40; labels = data/memory ratio)", loc="left", color=INK, fontsize=12)
        style(ax)
        fig.tight_layout()
        fig.savefig(out / "iopscap.png", dpi=200)
        plt.close(fig)
    print("charts in", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
