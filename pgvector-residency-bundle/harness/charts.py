"""Talk charts from the raw results. Palette: blue/orange/aqua (first three validated categorical slots)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .infra import ROOT
from . import report

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})
OUT = ROOT / "results" / "charts"


def _sel(g, ef=40, c=8, skew="uniform"):
    return g[(g["ef_search"] == ef) & (g["clients"] == c) & (g["skew"] == skew)].sort_values("ratio")


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


def cliff():
    syn, real = _sel(report.summarize("main")), _sel(report.summarize("real"))
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for d, col, name in ((syn, BLUE, "synthetic 4M x 256"), (real, ORANGE, "real 500K x 1536")):
        pct = d["tps"] / d["tps"].iloc[0] * 100
        a.plot(d["ratio"], pct, color=col, lw=2, marker="o", ms=6, mfc=col, mec=SURF, mew=2)
        i = list(d["ratio"]).index(2.0)
        dy = 30 if col == ORANGE else -12
        a.annotate(f"{name}: {pct.iloc[i]:.0f}% at 2x, {pct.iloc[-1]:.0f}% at 4x", (2.0, pct.iloc[i]), xytext=(30, dy),
                   textcoords="offset points", ha="left", color=INK, fontsize=10)
        b.plot(d["ratio"], d["device_kb_per_query"] / 1024, color=col, lw=2, marker="o", ms=6, mfc=col, mec=SURF, mew=2)
    a.set_ylabel("throughput, % of fully-resident"); a.set_ylim(0, 110)
    b.set_ylabel("disk read per query, MB"); b.set_xlabel("data size (index + heap) / container memory limit")
    b.axvline(1.0, color=MUTED, lw=1, ls=":"); a.axvline(1.0, color=MUTED, lw=1, ls=":")
    a.set_title("HNSW throughput vs. memory pressure (ef_search=40, 8 clients, uniform queries)", loc="left", color=INK, fontsize=12)
    for ax in (a, b): _style(ax)
    fig.tight_layout(); fig.savefig(OUT / "cliff.png", dpi=200); plt.close(fig)


def cliff_tuned():
    """Synthetic 4M x 256, shared_buffers 512 MB vs 2 GB: absolute QPS and disk read per query."""
    base, tuned = _sel(report.summarize("main")), _sel(report.summarize("main_sb2g"))
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for d, col, name, dy in ((base, BLUE, "shared_buffers 512 MB", -24), (tuned, AQUA, "shared_buffers 2 GB (tuned)", 12)):
        a.plot(d["ratio"], d["tps"], color=col, lw=2, marker="o", ms=6, mfc=col, mec=SURF, mew=2)
        a.annotate(name, (0.6, d["tps"].iloc[0]), xytext=(0, dy), textcoords="offset points", ha="left", color=INK, fontsize=10)
        b.plot(d["ratio"], d["device_kb_per_query"] / 1024, color=col, lw=2, marker="o", ms=6, mfc=col, mec=SURF, mew=2)
    a.set_ylabel("throughput, QPS"); a.set_ylim(0, 3000)
    b.set_ylabel("disk read per query, MB"); b.set_xlabel("data size (index + heap) / container memory limit")
    for ax in (a, b): ax.axvline(1.0, color=MUTED, lw=1, ls=":"); _style(ax)
    a.set_title("A tuned shared_buffers raises the resident baseline and moves the knee earlier\n"
                "(synthetic 4M x 256, ef_search=40, 8 clients)", loc="left", color=INK, fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "cliff_tuned.png", dpi=200); plt.close(fig)


def iopscap():
    rows = [json.loads(l) for l in open(ROOT / "results/main/iopscap.jsonl")]
    df = pd.DataFrame(rows); df = df[df.clients == 8]
    order = [None, 64000, 16000, 3000]; labels = ["uncapped", "64K", "16K", "3K"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for r, col in ((1.0, BLUE), (1.5, ORANGE), (3.0, AQUA)):
        d = df[df.ratio == r].set_index(df[df.ratio == r].cap_iops.where(df[df.ratio == r].cap_iops.notna(), -1))
        y = [d.loc[-1 if c is None else c, "tps"] for c in order]
        ax.plot(labels, y, color=col, lw=2, marker="o", ms=6, mfc=col, mec=SURF, mew=2)
        ax.annotate(f"{r}x", (3, y[-1]), xytext=(10, 0), textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set_yscale("log"); ax.set_ylabel("throughput, QPS (log)"); ax.set_xlabel("read IOPS cap on the container's cgroup")
    ax.set_title("Same cliff, slower disk (8 clients, ef_search=40; labels = data/memory ratio)", loc="left", color=INK, fontsize=12)
    _style(ax); fig.tight_layout(); fig.savefig(OUT / "iopscap.png", dpi=200); plt.close(fig)


def zipf():
    g = report.summarize("main")
    fig, ax = plt.subplots(figsize=(9, 5))
    for sk, col, name in (("uniform", BLUE, "uniform queries"), ("zipf1.1", ORANGE, "zipf 1.1 (hot queries)")):
        d = _sel(g, skew=sk); ax.plot(d["ratio"], d["tps"], color=col, lw=2, marker="o", ms=6, mfc=col, mec=SURF, mew=2)
        ax.annotate(name, (1.0, d["tps"].iloc[3]), xytext=(0, 12 if sk != "uniform" else -20), textcoords="offset points", ha="center", color=INK, fontsize=10)
    ax.set_ylabel("QPS"); ax.set_xlabel("data size / memory limit"); ax.set_ylim(0)
    ax.set_title("Skewed access shifts the curve slightly, does not remove the cliff (8 clients, ef=40)", loc="left", color=INK, fontsize=12)
    _style(ax); fig.tight_layout(); fig.savefig(OUT / "zipf.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    cliff(); cliff_tuned(); iopscap(); zipf()
