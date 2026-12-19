"""Podman / VM / Postgres plumbing.

Everything container-shaped goes through the macOS `podman` client. Anything the
container cannot see (kernel block counters, cgroup files, drop_caches, volume
snapshots) goes through `podman machine ssh`, because those are the only numbers the
OS page cache cannot mask.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import psycopg
import yaml

ROOT = Path(__file__).resolve().parent.parent
MB = 1024 * 1024


# Runtime mode. "podman-machine" (default, macOS): containers live in a podman VM and anything
# the container cannot see goes through `podman machine ssh`. "native" (Linux, e.g. EC2): rootful
# podman on the host itself, host commands run locally. Set by `runtime:` in the config.
_RT: dict = {"runtime": "podman-machine", "data_dev": None, "storage_label": "local-podman-vm", "headroom_mb": 3072}


def load_config() -> dict:
    cfg = yaml.safe_load(Path(os.environ.get("HARNESS_CONFIG", ROOT / "config.yaml")).read_text())
    _RT["runtime"] = cfg.get("runtime", "podman-machine")
    _RT["data_dev"] = cfg.get("data_dev") or os.environ.get("DATA_DEV_NAME")
    _RT["storage_label"] = os.environ.get("STORAGE_LABEL") or cfg.get("storage_label") or \
        ("unlabelled-native" if _RT["runtime"] == "native" else "local-podman-vm")
    _RT["headroom_mb"] = int(cfg.get("host_headroom_mb", 3072))
    return cfg


def native() -> bool:
    return _RT["runtime"] == "native"


def _sudo() -> list[str]:
    return [] if os.geteuid() == 0 else ["sudo", "-n"]


def pm_cmd(*args: str) -> list[str]:
    """argv for a podman invocation (rootful via sudo in native mode)."""
    return [*(_sudo() if native() else []), "podman", *args]


def row_meta() -> dict:
    """Metadata stamped on every result row so runs on different storage stay distinguishable."""
    return {"storage_label": _RT["storage_label"], "runtime": _RT["runtime"]}


def run(cmd: list[str], check: bool = True, timeout: float | None = None, input: str | None = None) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, input=input)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)[:200]}\n{r.stderr.strip()[:800]}")
    return r.stdout


def podman(*args: str, **kw) -> str:
    return run(pm_cmd(*args), **kw)


def vm(cmd: str, **kw) -> str:
    if native():
        return run(["bash", "-c", cmd], **kw)
    return run(["podman", "machine", "ssh", cmd], **kw)


def data_dev() -> str:
    """Whole-disk device name (no /dev/) that backs the container storage. io.max and
    /proc/diskstats must use the parent disk, not a partition."""
    if _RT["data_dev"]:
        return _RT["data_dev"]
    if not native():
        return "vda"
    root = podman("info", "--format", "{{.Store.GraphRoot}}").strip()
    src = vm(f"findmnt -no SOURCE --target {root}").strip().split("[")[0]
    parent = vm(f"lsblk -no PKNAME {src} | head -1", check=False).strip()
    _RT["data_dev"] = parent or os.path.basename(src)
    return _RT["data_dev"]


def data_mount() -> str:
    """A directory on the data filesystem (for df / reflink probes)."""
    if not native():
        return "/var"
    return podman("info", "--format", "{{.Store.GraphRoot}}").strip()


# ---------------------------------------------------------------- VM level probes
def drop_caches() -> None:
    vm("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null")


def diskstats(dev: str | None = None) -> dict:
    dev = dev or data_dev()
    f = vm(f"grep -E ' {dev} ' /proc/diskstats").split()
    return {"dev_reads": int(f[3]), "dev_sectors_read": int(f[5]), "dev_read_ms": int(f[6]),
            "dev_writes": int(f[7]), "dev_sectors_written": int(f[9])}


def cgroup_dir(container: str) -> str:
    pid = podman("inspect", "-f", "{{.State.Pid}}", container).strip()
    return vm(f"echo /sys/fs/cgroup$(cut -d: -f3 /proc/{pid}/cgroup)").strip()


def cgroup_stats(container: str) -> dict:
    d = cgroup_dir(container)
    out = vm(f"cd {d} && cat memory.stat memory.events cpu.stat; "
             f"echo memory_max $(cat memory.max); echo memory_current $(cat memory.current)")
    stats: dict = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                stats[parts[0]] = int(parts[1])
            except ValueError:
                stats[parts[0]] = parts[1]          # memory_max may be "max"
    return stats


def set_io_cap(container: str, riops: int | None, dev: str | None = None) -> str:
    """Cap (or uncap) read IOPS for the container's cgroup via io.max and return the readback.
    Applied on the whole disk (MAJ:MIN of vda). Writes are never limited."""
    dev = dev or data_dev()
    d = cgroup_dir(container)
    majmin = vm(f"lsblk -dno MAJ:MIN /dev/{dev}").split()[0]
    val = f"riops={riops}" if riops else "riops=max"
    vm(f"echo '{majmin} {val} wiops=max' | sudo tee {d}/io.max >/dev/null")
    got = vm(f"cat {d}/io.max").strip()
    want = str(riops) if riops else "max"
    # The kernel omits devices whose limits are all default, so "uncapped" reads back empty.
    uncapped_ok = riops is None and (got == "" or "riops=max" in got)
    if not uncapped_ok and f"riops={want}" not in got:
        raise RuntimeError(f"io.max readback does not show riops={want}: {got!r}")
    return got


# ---------------------------------------------------------------- volumes
def volume_path(name: str) -> str:
    return podman("volume", "inspect", "-f", "{{.Mountpoint}}", name).strip()


def fresh_volume(name: str) -> None:
    podman("volume", "rm", "-f", name, check=False)
    podman("volume", "create", name)


def reset_work_volume(cfg: dict) -> float:
    """Replace the work volume with a copy of the golden one. XFS reflinks make this
    near-instant; if reflink is unavailable cp silently copies, which is still correct."""
    t0 = time.time()
    fresh_volume(cfg["volumes"]["work"])
    src, dst = volume_path(cfg["volumes"]["golden"]), volume_path(cfg["volumes"]["work"])
    vm(f"sudo cp -a --reflink=auto {src}/. {dst}/", timeout=3600)
    return time.time() - t0


# ---------------------------------------------------------------- postgres container
def start_pg(cfg: dict, volume: str, limit_mb: int | None = None, build: bool = False) -> None:
    name = cfg["container"]
    if native() and limit_mb:
        host_mb = int(vm("awk '/MemTotal/{print int($2/1024)}' /proc/meminfo"))
        if limit_mb > host_mb - _RT["headroom_mb"]:
            raise SystemExit(f"container limit {limit_mb} MB does not fit host RAM {host_mb} MB minus "
                             f"{_RT['headroom_mb']} MB headroom: the dataset is too big for this instance "
                             f"(run `python ec2/size.py` for a profile that fits)")
    podman("rm", "-f", name, check=False)
    pg = cfg["postgres"]
    args = ["run", "-d", "--name", name, "-p", f"127.0.0.1:{cfg['port']}:5432",   # loopback only
            "-v", f"{volume}:/var/lib/postgresql",
            "-e", "POSTGRES_PASSWORD=bench", "-e", f"POSTGRES_DB={cfg['db']}",
            "--shm-size", cfg["build"]["shm_size"] if build else "512m"]
    if limit_mb:
        args += [f"--memory={limit_mb}m", f"--memory-swap={limit_mb}m"]     # no swap: misses must hit the device
    args.append(cfg["image"])
    settings = {"shared_buffers": pg["shared_buffers"], **pg["settings"]}
    if build:
        settings["maintenance_work_mem"] = cfg["build"]["maintenance_work_mem"]
        settings["max_parallel_maintenance_workers"] = cfg["build"]["parallel_workers"]
    for k, v in settings.items():
        args += ["-c", f"{k}={v}"]
    podman(*args)
    wait_ready(cfg)


def wait_ready(cfg: dict, timeout: float = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = subprocess.run(pm_cmd("exec", cfg["container"], "pg_isready", "-U", "postgres", "-d", cfg["db"]),
                           capture_output=True, text=True)
        if r.returncode == 0:
            # the init phase of a fresh volume restarts the server once; require two good probes
            time.sleep(2)
            r2 = subprocess.run(pm_cmd("exec", cfg["container"], "pg_isready", "-U", "postgres", "-d", cfg["db"]),
                                capture_output=True, text=True)
            if r2.returncode == 0:
                return
        time.sleep(1)
    raise RuntimeError("postgres did not become ready: " + podman("logs", "--tail", "30", cfg["container"], check=False))


def stop_pg(cfg: dict) -> None:
    podman("stop", "-t", "300", cfg["container"], check=False)
    podman("rm", "-f", cfg["container"], check=False)


def connect(cfg: dict, autocommit: bool = True) -> psycopg.Connection:
    return psycopg.connect(host="localhost", port=cfg["port"], user="postgres", password="bench",
                           dbname=cfg["db"], autocommit=autocommit, connect_timeout=30)


def sql_one(cfg: dict, q: str):
    with connect(cfg) as c:
        return c.execute(q).fetchone()[0]


# ---------------------------------------------------------------- sizes
def relation_sizes(cfg: dict, table: str = "vec", index: str = "vec_emb_idx") -> dict:
    with connect(cfg) as c:
        row = c.execute(
            "SELECT pg_relation_size(%s), pg_relation_size(%s), "
            "coalesce(pg_total_relation_size(%s) - pg_relation_size(%s) - pg_indexes_size(%s), 0)",
            (index, table, table, table, table)).fetchone()
    return {"index_bytes": row[0], "heap_bytes": row[1], "toast_bytes": row[2]}


# ---------------------------------------------------------------- pgbench
PROGRESS = re.compile(r"progress: ([\d.]+) s, ([\d.]+) tps, lat ([\d.]+) ms stddev ([\d.]+)")


def write_script(cfg: dict, name: str, text: str) -> str:
    local = ROOT / "data" / f"{name}.sql"
    local.write_text(text)
    podman("cp", str(local), f"{cfg['container']}:/tmp/{name}.sql")
    return f"/tmp/{name}.sql"


def probe_script(table: str, n: int) -> str:
    return (f"\\set pid random(1, {n})\n"
            f"SELECT id FROM vec ORDER BY emb <=> (SELECT v FROM {table} WHERE pid = :pid) LIMIT 10;\n")


def pgbench(cfg: dict, script: str, clients: int, seconds: int, ef: int,
            log: bool = False, progress: int = 5) -> dict:
    """Run pgbench inside the container (no network hop, same cgroup, matches the
    methodology of pgvector issue #700). Returns tps, latency percentiles and the
    per-interval series."""
    c = cfg["container"]
    cmd = [*pm_cmd("exec", "-e", f"PGOPTIONS=-c hnsw.ef_search={ef}", c), "pgbench", "-n", "-U", "postgres",
           "-f", script, "-c", str(clients), "-j", str(min(clients, 4)), "-T", str(seconds), "-P", str(progress)]
    if log:
        cmd += ["-l", "--log-prefix=/tmp/pgb"]
    cmd.append(cfg["db"])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + 600)
    out = r.stdout + r.stderr
    if r.returncode != 0:
        raise RuntimeError(f"pgbench failed: {out[-800:]}")
    res: dict = {"series": [{"t": float(m[1]), "tps": float(m[2]), "lat_ms": float(m[3])}
                            for m in PROGRESS.finditer(out)]}
    m = re.search(r"tps = ([\d.]+)", out)
    res["tps"] = float(m[1]) if m else None
    m = re.search(r"number of transactions actually processed: (\d+)", out)
    res["transactions"] = int(m[1]) if m else None
    m = re.search(r"number of failed transactions: (\d+)", out)
    res["failed"] = int(m[1]) if m else 0
    m = re.search(r"latency average = ([\d.]+) ms", out)
    res["lat_avg_ms"] = float(m[1]) if m else None
    if log:
        raw = podman("exec", c, "sh", "-c", "cat /tmp/pgb.* ; rm -f /tmp/pgb.*", timeout=300)
        lat_us = [int(line.split()[2]) for line in raw.splitlines() if line.strip()]
        if lat_us:
            import numpy as np
            a = np.asarray(lat_us) / 1000.0
            res.update({"lat_p50_ms": float(np.percentile(a, 50)), "lat_p95_ms": float(np.percentile(a, 95)),
                        "lat_p99_ms": float(np.percentile(a, 99)), "lat_max_ms": float(a.max())})
    return res


# ---------------------------------------------------------------- metric snapshots
def pg_counters(cfg: dict, index: str = "vec_emb_idx") -> dict:
    with connect(cfg) as c:
        i = c.execute("SELECT idx_blks_read, idx_blks_hit FROM pg_statio_user_indexes WHERE indexrelname=%s",
                      (index,)).fetchone() or (0, 0)
        h = c.execute("SELECT heap_blks_read, heap_blks_hit FROM pg_statio_user_tables WHERE relname='vec'").fetchone() or (0, 0)
        io = c.execute("SELECT coalesce(sum(reads),0), coalesce(sum(read_time),0) FROM pg_stat_io "
                       "WHERE backend_type='client backend' AND object='relation'").fetchone()
    return {"idx_blks_read": int(i[0]), "idx_blks_hit": int(i[1]), "heap_blks_read": int(h[0]),
            "heap_blks_hit": int(h[1]), "pg_io_reads": int(io[0]), "pg_io_read_ms": float(io[1])}


def snapshot(cfg: dict) -> dict:
    t = time.time()
    return {"t": t, **diskstats(), **{f"cg_{k}": v for k, v in cgroup_stats(cfg["container"]).items()},
            **pg_counters(cfg)}


def delta(a: dict, b: dict, seconds: float, transactions: int | None) -> dict:
    d = {k: b[k] - a[k] for k in b if isinstance(b[k], (int, float)) and k in a and k not in ("t", "cg_memory_max")}
    idx_total = d["idx_blks_hit"] + d["idx_blks_read"]
    heap_total = d["heap_blks_hit"] + d["heap_blks_read"]
    out = {
        "idx_hit_ratio": (d["idx_blks_hit"] / idx_total) if idx_total else None,
        "idx_blks_read": d["idx_blks_read"], "heap_blks_read": d["heap_blks_read"],
        "device_read_mb": d["dev_sectors_read"] * 512 / 1e6,
        "device_reads": d["dev_reads"],
        "device_write_mb": d["dev_sectors_written"] * 512 / 1e6,
        "pg_avg_read_ms": (d["pg_io_read_ms"] / d["pg_io_reads"]) if d["pg_io_reads"] else None,
        "cpu_cores": d.get("cg_usage_usec", 0) / (seconds * 1e6),
        "oom_kill": d.get("cg_oom_kill", 0),
        "pgmajfault": d.get("cg_pgmajfault", 0),
        "cg_file_mb": b.get("cg_file", 0) / 1e6, "cg_anon_mb": b.get("cg_anon", 0) / 1e6,
    }
    if transactions:
        out["pages_per_query"] = (idx_total + heap_total) / transactions
        out["page_reads_per_query"] = (d["idx_blks_read"] + d["heap_blks_read"]) / transactions
        out["device_kb_per_query"] = d["dev_sectors_read"] * 512 / 1024 / transactions
    return out


def image_digest(cfg: dict) -> str:
    return podman("image", "inspect", cfg["image"], "--format", "{{.Digest}}", check=False).strip()


def env_info(cfg: dict) -> dict:
    with connect(cfg) as c:
        ver = c.execute("SHOW server_version").fetchone()[0]
        vec = c.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
        io_method = c.execute("SHOW io_method").fetchone()[0]
    return {"postgres": ver, "pgvector": vec, "io_method": io_method, "image": cfg["image"],
            "image_digest": image_digest(cfg), "vm_kernel": vm("uname -r").strip(),
            "vm_mem_mb": int(vm("free -m | awk '/Mem:/{print $2}'")), "vm_swap_mb": int(vm("free -m | awk '/Swap:/{print $2}'")),
            "vm_cpus": int(vm("nproc")), "fs": vm(f"findmnt -no FSTYPE --target {data_mount()}").strip(),
            **row_meta(), "data_dev": data_dev(), "host": host_info()}


def host_info() -> dict:
    """Instance type / AZ via IMDSv2 when on EC2 (empty elsewhere)."""
    if not native():
        return {}
    out = vm("T=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token "
             "-H 'X-aws-ec2-metadata-token-ttl-seconds: 60'); "
             "for k in instance-type placement/availability-zone instance-id; do "
             "echo \"$k=$(curl -s -m 2 -H \"X-aws-ec2-metadata-token: $T\" http://169.254.169.254/latest/meta-data/$k)\"; done",
             check=False)
    info = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    info["cpu_model"] = vm("lscpu | sed -n 's/^Model name: *//p' | head -1", check=False).strip()
    return info


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
