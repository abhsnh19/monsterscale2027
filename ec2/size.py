"""Size the experiment to this machine and write the generated config.

  uv run python ec2/size.py                 # print recommendations for this host
  uv run python ec2/size.py --mem-gb 64     # what-if for another instance size
  uv run python ec2/size.py --write ec2/config-ec2.generated.yaml

The ratio sweep sets container limit = (index + heap) / ratio, so the SMALLEST ratio (0.6)
asks for the biggest limit: data / 0.6. That limit, plus headroom for the OS, must fit in RAM.
Everything else (ratios, ef, clients, durations) is copied unchanged from config-ec2.yaml.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
# Measured on the local runs (results/main and results/real build.json), bytes per row of index+heap+toast.
BYTES_PER_ROW = {"synthetic256": 2536, "dbpedia1536": 16530}
MAX_REAL_ROWS = 990_000
MAX_SYN_ROWS = 10_000_000          # keeps build + 10 arms x 18 runs inside a sane wall-clock/cost budget
MIN_RATIO = 0.6


def host_mem_mb() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal"):
            return int(line.split()[1]) // 1024
    raise SystemExit("cannot read /proc/meminfo (run on the Linux target, or pass --mem-gb)")


def plan(mem_mb: int, headroom_mb: int, vcpus: int) -> dict:
    budget = mem_mb - headroom_mb                     # largest allowed container limit
    ws_max_mb = budget * MIN_RATIO                    # data size at which ratio 0.6 just fits
    ws_target = ws_max_mb * 0.97
    out = {"mem_mb": mem_mb, "headroom_mb": headroom_mb, "vcpus": vcpus, "largest_limit_mb": budget}
    rows_syn = int(ws_target * 1024 * 1024 / BYTES_PER_ROW["synthetic256"] // 100_000 * 100_000)
    rows_real = min(MAX_REAL_ROWS, int(ws_target * 1024 * 1024 / BYTES_PER_ROW["dbpedia1536"] // 10_000 * 10_000))
    out["synthetic256"] = {"rows": min(max(rows_syn, 200_000), MAX_SYN_ROWS)}
    out["dbpedia1536"] = {"rows": max(rows_real, 50_000)}
    for k, v in out.items():
        if isinstance(v, dict) and "rows" in v:
            ws = v["rows"] * BYTES_PER_ROW[k] / 1024 / 1024
            v["data_mb"] = int(ws)
            v["largest_limit_mb"] = int(ws / MIN_RATIO)
            v["smallest_limit_mb"] = int(ws / 4.0)
            v["disk_needed_gb"] = round((v["rows"] * (256 if k == "synthetic256" else 1536) * 4 + ws * 1024 * 1024 * 2.5) / 1e9 + 10)
    # maintenance_work_mem: the HNSW graph must fit or the build is crawling; but never more than ~45% of RAM
    mwm_gb = max(2, min(int(mem_mb * 0.45 // 1024), 64))
    out["build"] = {"maintenance_work_mem": f"{mwm_gb}GB", "shm_size": f"{mwm_gb + 2}g",
                    "parallel_workers": max(1, vcpus - 1)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem-gb", type=float, help="override detected RAM (what-if)")
    ap.add_argument("--vcpus", type=int, help="override detected vCPUs (what-if)")
    ap.add_argument("--base", default=str(HERE / "config-ec2.yaml"))
    ap.add_argument("--write", help="write a generated config here (adds profiles auto and auto-real)")
    a = ap.parse_args()
    base = yaml.safe_load(Path(a.base).read_text())
    mem = int(a.mem_gb * 1024) if a.mem_gb else host_mem_mb()
    cpus = a.vcpus or os.cpu_count() or 4
    p = plan(mem, int(base.get("host_headroom_mb", 3072)), cpus)
    print(f"host: {mem} MB RAM, {cpus} vCPU, headroom {p['headroom_mb']} MB -> largest container limit {p['largest_limit_mb']} MB")
    for k, label in (("synthetic256", "profile auto      (synthetic 4M-style, 256-dim)"),
                     ("dbpedia1536", "profile auto-real (real OpenAI 1536-dim)   ")):
        v = p[k]
        print(f"  {label}: rows {v['rows']:>10,}  data {v['data_mb']:>6} MB  limits {v['smallest_limit_mb']}..{v['largest_limit_mb']} MB  "
              f"disk >= {v['disk_needed_gb']} GB")
    print(f"  build: maintenance_work_mem {p['build']['maintenance_work_mem']}, shm {p['build']['shm_size']}, "
          f"parallel_workers {p['build']['parallel_workers']}")
    if mem < 15000:
        print("WARNING: under ~16 GiB the cliff is reachable but sweeps get noisy; use r6i.xlarge (32 GiB) or larger.")
    if a.write:
        cfg = base
        for name, key, tmpl in (("auto", "synthetic256", None), ("auto-real", "dbpedia1536", None)):
            rows = p[key]["rows"]
            if key == "synthetic256":
                cfg["profiles"][name] = {"dataset": "synthetic", "rows": rows, "dim": 256, "clusters": max(rows // 1000, 400),
                                         "sigma": 0.7, "m": 16, "ef_construction": 64, "n_probes": 20000, "n_recall_queries": 1000}
            else:
                cfg["profiles"][name] = {"dataset": "dbpedia1536", "rows": rows, "dim": 1536, "m": 16,
                                         "ef_construction": 64, "n_probes": 5000, "n_recall_queries": 500}
        cfg["build"].update(p["build"])
        Path(a.write).write_text("# GENERATED by ec2/size.py from config-ec2.yaml. Do not edit; edit the base file.\n"
                                 + yaml.safe_dump(cfg, sort_keys=False))
        print(f"wrote {a.write}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
