"""Prove the rig can do what the experiment assumes BEFORE spending hours on it."""
from __future__ import annotations

import shutil
import subprocess

from .infra import MB, ROOT, data_dev, data_mount, drop_caches, native, pm_cmd, podman, run, set_io_cap, cgroup_dir, vm
from .sweep import host_purge


def _row(name: str, ok: bool, detail: str) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:34s} {detail}")
    return ok


def preflight(cfg: dict) -> bool:
    ok = True
    try:
        podman("info", "--format", "{{.Host.Arch}}")
    except Exception as e:                                           # noqa: BLE001
        return _row("podman reachable", False, str(e)[:120])
    ok &= _row("podman reachable", True, podman("version", "--format", "{{.Client.Version}}").strip())

    mem = int(vm("free -m | awk '/Mem:/{print $2}'"))
    swap = int(vm("free -m | awk '/Swap:/{print $2}'"))
    min_mem = int(cfg.get("min_host_mem_mb", 20000))
    ok &= _row("host memory >= %d MB" % min_mem, mem >= min_mem, f"{mem} MB")
    ok &= _row("VM swap is off", swap == 0, f"{swap} MB (swap would hide page-cache misses)")

    probe = data_mount() if native() else "/var/tmp"
    fs = vm(f"findmnt -no FSTYPE --target {probe}").strip()
    su = "sudo " if native() else ""   # the podman graphroot is root-owned on native Linux
    r = vm(f"{su}sh -c 'cd {probe} && dd if=/dev/zero of=rl_src bs=1M count=8 status=none && "
           "cp --reflink=always rl_src rl_dst && echo reflink-ok; rm -f rl_src rl_dst'", check=False)
    ok &= _row("volume snapshots via reflink", "reflink-ok" in r, f"fs={fs} dir={probe}")

    free_vm = vm(f"df -BG --output=avail {probe} | tail -1").strip()
    need = int(cfg.get("min_free_gb", 40))
    if native():     # only the data filesystem matters; the repo may live on a small root volume
        ok &= _row("disk headroom", int(free_vm.rstrip('G')) >= need, f"data fs {free_vm} free (need {need}G)")
    else:
        free_host = shutil.disk_usage(str(ROOT)).free // 2**30
        ok &= _row("disk headroom", int(free_vm.rstrip('G')) >= 40 and free_host >= 40, f"VM {free_vm}, host {free_host}G")

    have = subprocess.run(pm_cmd("image", "exists", cfg["image"]), capture_output=True).returncode == 0
    ok &= _row("image present", have, cfg["image"])
    if have:
        out = run([*pm_cmd("run", "--rm"), "--memory=256m", "--memory-swap=256m", cfg["image"], "sh", "-c",
                   "cat /sys/fs/cgroup/memory.max; pgbench --version; ls $(pg_config --sharedir)/extension/pg_prewarm.control"],
                  check=False)
        lines = out.split()
        ok &= _row("memory limit enforced (cgroup)", bool(lines) and lines[0] == str(256 * MB), f"memory.max={lines[0] if lines else '?'}")
        ok &= _row("pgbench + pg_prewarm in image", "pgbench" in out and "pg_prewarm" in out, "")
    if native() and have:                                            # io.max must work, or iopscap is void
        name = "pgvh-probe"
        try:
            podman("rm", "-f", name, check=False)
            podman("run", "-d", "--name", name, "--memory=256m", "--memory-swap=256m", cfg["image"], "sleep", "120")
            got = set_io_cap(name, 12345)
            set_io_cap(name, None)
            ok &= _row("cgroup io.max read cap works", "riops=12345" in got, f"dev={data_dev()} -> {got.strip()}")
        except Exception as e:                                       # noqa: BLE001
            ok &= _row("cgroup io.max read cap works", False, str(e)[:160])
        finally:
            podman("rm", "-f", name, check=False)
    try:
        drop_caches()
        ok &= _row("can drop VM page cache", True, "sudo drop_caches")
    except Exception as e:                                           # noqa: BLE001
        ok &= _row("can drop VM page cache", False, str(e)[:100])
    purged = host_purge()
    _row("host cache purge (optional)", True, "available" if purged else
         "unavailable: macOS may cache the disk image, so misses can be cheaper than real NVMe/EBS")
    print("PREFLIGHT", "OK" if ok else "FAILED")
    return bool(ok)
