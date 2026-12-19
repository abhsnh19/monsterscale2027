"""4 KiB random-read baseline of the data volume, O_DIRECT (page cache bypassed).

Records what the disk can really do, which the local podman-VM rig could not (its "disk" is
host RAM). qd1 p50/p99 latency is the cost of ONE cache miss; qd32 IOPS is the ceiling the
cliff runs into. Writes results/<profile>/disk_baseline.json.

  uv run python ec2/disk_baseline.py --profile auto [--dir /data] [--size-gb 8] [--secs 30]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fio(name: str, path: str, size_gb: int, secs: int, **opts) -> dict:
    cmd = ["fio", f"--name={name}", f"--filename={path}", f"--size={size_gb}G", "--direct=1", "--ioengine=libaio",
           "--runtime=%d" % secs, "--time_based", "--group_reporting", "--output-format=json"]
    cmd += [f"--{k}={v}" for k, v in opts.items()]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"fio failed: {r.stderr[-500:] or r.stdout[-500:]}")
    return json.loads(r.stdout)["jobs"][0]


def read_summary(job: dict) -> dict:
    rd = job["read"]
    pct = rd["clat_ns"].get("percentile", {})
    g = lambda k: pct.get(k, 0) / 1000.0                                 # noqa: E731  ns -> us
    return {"iops": rd["iops"], "bw_mb_s": rd["bw"] / 1024.0, "lat_mean_us": rd["clat_ns"]["mean"] / 1000.0,
            "lat_p50_us": g("50.000000"), "lat_p99_us": g("99.000000"), "lat_p999_us": g("99.900000")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--dir", default=os.environ.get("DATA_MOUNT", "/data"))
    ap.add_argument("--size-gb", type=int, default=8)
    ap.add_argument("--secs", type=int, default=30)
    a = ap.parse_args()
    path = f"{a.dir}/.fio_baseline.dat"
    out: dict = {"dir": a.dir, "size_gb": a.size_gb, "secs": a.secs, "storage_label": os.environ.get("STORAGE_LABEL", "")}
    try:
        # fio lays the file out (real blocks, not holes) before the first read job starts
        for name, o in (("randread_4k_qd1", dict(rw="randread", bs="4k", iodepth=1, numjobs=1)),
                        ("randread_4k_qd32", dict(rw="randread", bs="4k", iodepth=32, numjobs=1)),
                        ("randread_4k_qd128_4jobs", dict(rw="randread", bs="4k", iodepth=128, numjobs=4)),
                        ("seqread_1m_qd16", dict(rw="read", bs="1M", iodepth=16, numjobs=1))):
            out[name] = read_summary(fio(name, path, a.size_gb, a.secs, **o))
            print(f"{name:26s} {out[name]['iops']:>10,.0f} IOPS  {out[name]['bw_mb_s']:>8,.0f} MB/s  "
                  f"p50 {out[name]['lat_p50_us']:>8,.0f} us  p99 {out[name]['lat_p99_us']:>8,.0f} us", flush=True)
    finally:
        Path(path).unlink(missing_ok=True)
    dest = ROOT / "results" / a.profile / "disk_baseline.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
