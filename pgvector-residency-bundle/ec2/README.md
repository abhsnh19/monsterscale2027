# Running the harness on EC2

Same experiment as the local run (identical code, sweep grid and metrics), on a blank Linux
instance with a real disk. The local rig's "disk" was host RAM (~30 us per miss), so the cliff it
shows is a floor; EBS or NVMe is the number to quote.

Tested here: the shared harness code in default (macOS podman-machine) mode, the sizing helper,
the chart script, `bash -n` on every script. **Not tested: anything that needs a real Linux/EC2
box** (bootstrap, native runtime mode, fio, collect). Treat the first run as a shakedown
(`PROFILE=smoke QUICK=1`, ~15 minutes) before spending hours.

## 1. Launch

| Item | Recommendation |
|---|---|
| AMI | Amazon Linux 2023 (x86_64) or Ubuntu 24.04 / 22.04. Needs cgroup v2 (default on all three). |
| Instance | **r6i.2xlarge** (8 vCPU, 64 GiB): same vCPU count as the local VM, so QPS is comparable. r6i.xlarge (4 vCPU, 32 GiB) is cheaper but CPU-bound at c=8/32, so absolute QPS will be lower. Or an NVMe instance (r6id.2xlarge) for the local-NVMe case. |
| Root volume | 30 GiB gp3 |
| Data volume | **separate** gp3 EBS volume, 200 GiB for r6i.2xlarge (the script prints the need), IOPS 3000 (default) for the first run |
| Security group | **no inbound** except SSH from your IP. The harness binds only 127.0.0.1. |
| Access | SSH key, or SSM Session Manager (no inbound at all). Needs outbound internet (docker.io, astral.sh, huggingface.co, PyPI). |

The data volume is what you are measuring. Keep it separate from root so the OS does not share
IOPS with the experiment.

## 2. Copy the repo and bootstrap

On your laptop:

```
cd ~/dev/pgvector-residency-harness
./ec2/package.sh                      # -> ./pgvh-ec2.tgz (no data/results/venv/logs)
scp pgvh-ec2.tgz ec2-user@<HOST>:~    # ubuntu@ on Ubuntu
ssh ec2-user@<HOST>
```

On the instance:

```
tar xzf pgvh-ec2.tgz && cd pgvector-residency-harness
lsblk                                  # find the empty data disk, e.g. nvme1n1
DATA_DEV=/dev/nvme1n1 ./ec2/bootstrap.sh
```

`bootstrap.sh` is idempotent. It installs podman, fio, xfsprogs, tmux and uv; disables swap;
formats the data disk **only if it is blank** as XFS (`reflink=1`, required for per-arm volume
snapshots) and mounts it at `/data`; moves podman's storage there; turns on systemd IO accounting
so `io.max` works; pulls the pinned image; runs `uv sync`. It refuses to reformat a disk that
already holds another filesystem. With exactly one spare disk you can omit `DATA_DEV`.
`DATA_DEV=root` keeps data on the root volume if that is XFS (not recommended for measuring).
`./ec2/bootstrap.sh --check` verifies without changing anything.

## 3. Size, then run

```
uv run python ec2/size.py              # what fits on this instance, no changes
```

The ratio sweep sets container limit = data / ratio, so the 0.6 arm needs a limit of data / 0.6.
That plus 3 GiB headroom must fit in RAM. `size.py` picks rows so it does (synthetic 256-dim
capped at 10M rows; real 1536-dim capped at 990K).

```
export STORAGE_LABEL=gp3-3000iops      # recorded in every result row and build.json
tmux new -s h
./ec2/run_all_ec2.sh                   # PROFILE=auto (sized to this box)
# detach: Ctrl-b d.   reattach: tmux attach -t h.   Re-run the same command to resume.
```

Variables: `PROFILE` (`auto`, `auto-real`, `ec2-small|large|xlarge`, `ec2-real-small|large`, `smoke`),
`STORAGE_LABEL`, `QUICK=1` (short runs, harness check only), `SKIP_IOPSCAP=1`, `SKIP_SIZING=1`,
`FORCE_RESIZE=1`. Run the real-embedding profile afterwards with `PROFILE=auto-real`.

Order: preflight (reflink, memory limit, `io.max` works) -> fio baseline -> data + gate -> build ->
recall -> uniform sweep (ef 40/100 x clients 1/8/32 x 10 ratios) -> zipf sweep (synthetic only) ->
cold start -> IOPS-cap arms -> sizing model -> report -> charts -> bundle.

## 4. Get the results

The run ends by calling `ec2/collect.sh`. Then:

```
scp ec2-user@<HOST>:~/pgvh-collect/*.tar.gz .
```

Bundle contents: `results-<profile>/` (`build.json`, `sweep.jsonl`, `summary.csv`, `recall.json`,
`coldstart.jsonl`, `iopscap.jsonl`, `disk_baseline.json`, `host_env.json`, `charts/*.png`),
`sizing.csv`, the run log, and the generated config. Compare with the local `results/main`
using `python ec2/charts_ec2.py --profile <p> --compare main`.

## 5. Time and cost (estimates)

| Stage | r6i.2xlarge, `auto` (10M rows) |
|---|---|
| Data generation + ground truth | ~15-25 min |
| Load + HNSW build | ~40-70 min (the local 4M build took 4 min on 8 workers; scales roughly linearly) |
| Uniform sweep | ~90 min (10 arms x 6 runs x 90 s, plus restores and prewarm that grow with data size) |
| Zipf + cold start + IOPS caps | ~100 min |
| Total | **~5 h**; r6i.xlarge with ~7M rows is similar |

On-demand r6i.2xlarge is roughly $0.50/h, r6i.xlarge $0.25/h (us-east-1, check current prices), so
~$2-3 for a full run plus a few dollars a month for a 200 GiB gp3 volume if you keep it.
Smoke shakedown (`PROFILE=smoke QUICK=1`) costs pennies.

## 6. Stop it

```
tmux kill-session -t h                 # stops the run; progress files are kept
sudo podman rm -f pgvh pgvh-probe      # if a container is still up
```

Then stop or terminate the instance from the console. **Stopped instances still bill for the EBS
volume**; terminate and delete the data volume once you have downloaded the bundle. Instance-store
NVMe is wiped on stop.

## 7. Things to check on first contact

- `lsblk` device names differ between instance families; set `DATA_DEV` explicitly.
- `./ec2/bootstrap.sh` prints `data disk is /dev/<x>`; the harness reads `/proc/diskstats` and
  sets `io.max` on that whole disk. If it is a RAID/LVM device, set `data_dev:` in the config to
  the right name.
- Preflight must show `cgroup io.max read cap works`. If not, the IOPS-cap arms are void (the run
  aborts them loudly, the uncapped sweep is unaffected).
- Compare `disk_baseline.json` qd1 p50 latency to what you expect (EBS gp3: roughly 0.5-1 ms,
  local NVMe: ~0.1 ms). The cliff's depth tracks this number.
- For real EBS limits instead of emulated caps, see `ec2/run_ebs_tiers.md`.
