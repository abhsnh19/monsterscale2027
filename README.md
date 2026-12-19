# pgvector HNSW residency harness

Controlled experiment behind the talk *"HNSW Falls Off a Cliff: What Happens When Your
Vector Index Outgrows RAM"*. One index is built once. Every arm restores the **same
bytes**, drops caches, and changes **only the container memory limit**.

## Design

| Decision | Why |
|---|---|
| Build once, snapshot a golden volume, reflink-copy per arm | Identical data and index in every arm; no 75-90 min rebuild per arm |
| `shared_buffers` fixed at 512 MB for all arms | The first experiment changed it together with RAM, so "only RAM varied" was false |
| Memory limit via cgroup (`--memory` = `--memory-swap`), swap off | Page cache is charged to the cgroup, so oversubscription is real and misses must hit the device |
| Ratio = (index + heap) / memory limit, swept 0.6x to 4x | Two points show a drop; a curve shows whether there is a knee |
| Production geometry: 256-dim, `m=16`, `ef_construction=64` | The earlier run used `m=64` as an instrument |
| Corpus gate (distinct, spread, neighbour structure) before any build | The first run indexed one vector repeated N times. `selftest` proves the gate rejects that and the single-orthant `random()` corpus |
| `EXPLAIN` guard in every arm | Aborts if the planner is not using the HNSW index |
| `pgbench` inside the container, unthrottled, `-l` logs | Same method as pgvector issue #700; percentiles come from per-transaction logs |
| `pg_prewarm` then a warm-up run, then a measured run | Steady state, not transient; `steady_drift` records first-half vs second-half QPS |
| Kernel counters (`/proc/diskstats`, cgroup `memory.stat`/`cpu.stat`/`memory.events`) | OS page cache cannot mask device reads; CPU shows CPU-bound vs I/O-bound; OOM kills invalidate an arm |
| Arm order shuffled (seeded) | Thermal / host-cache drift does not line up with the ratio axis |

## Requirements

`uv` (https://docs.astral.sh/uv/), `podman`, Python 3.12+ (uv installs it). Local mode needs a
`podman machine` with an XFS (reflink) data disk; on Linux/EC2 use `ec2/bootstrap.sh`, which sets
everything up (see `ec2/README.md`). Start with `./run_all.sh smoke`.

## Commands

```
uv run python -m harness.cli selftest                 # corpus gate + negative controls
uv run python -m harness.cli preflight                # rig checks
uv run python -m harness.cli build  --profile main    # data, gate, load, HNSW build, freeze, snapshot
uv run python -m harness.cli recall --profile main    # recall@10 vs ef_search (exact ground truth)
uv run python -m harness.cli sweep  --profile main    # the experiment (resumable)
uv run python -m harness.cli coldstart --profile main # QPS per second after a cold restart
uv run python -m harness.cli sizing                   # bytes/row vs dim and m, linear model
uv run python -m harness.cli report --profile main    # headline table
./run_all.sh main                                     # everything above, in order
```

`--quick` shortens runs (harness check only). Profiles: `smoke` (200K), `main` (4M, 256-dim
synthetic clustered), `real` (500K dbpedia OpenAI 1536-dim, held-out entities as queries).

## Output (`results/<profile>/`)

`build.json` (sizes, build time, versions, image digest, gate report) ·
`sweep.jsonl` (one row per ratio/ef/clients/skew/rep) · `summary.csv` · `recall.json` ·
`coldstart.jsonl` · `../sizing.csv`, `../sizing_model.json`.

## Environment notes

- Local rig used for the published numbers: podman machine on an Apple-silicon Mac, VM 8 vCPU /
  24 GiB, swap off, XFS, rootless, cgroup v2. Any machine with the same shape works. The resident arm is **CPU-bound at 8 vCPUs**, so absolute QPS and the
  slowdown ratio depend on vCPU count. Hold it fixed and report it.
- Storage is the VM disk image on local NVMe. macOS may cache that file on the host, which
  makes misses cheaper than real NVMe/EBS. `pg_avg_read_ms` in the output is the storage
  latency Postgres actually saw per block; read it before quoting absolute numbers.
- If you are behind a TLS-intercepting proxy, add its root CA to the podman VM trust store so
  the image pull works with verification on.
- The database is published on `127.0.0.1:55433` only.
- Don't run other heavy work on the Mac during a sweep; it perturbs results.

## Known limits (do not overclaim)

Synthetic clustered vectors (the `real` profile covers real embeddings at 1536-dim). Single
node, reads only, no replication. Local NVMe, not Aurora. Scale is millions of rows, not 1B:
the mechanism is measured, the magnitude at 1B is not.
