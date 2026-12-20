# Alignment with the pgvector harness (abhsnh19/monsterscale2027)

The harness at `github.com/abhsnh19/monsterscale2027` (MIT, read at commit
891e31f on 19 Dec 2026) measures the same talk on a real database: pgvector
0.8.7 on PostgreSQL 18 in a container whose cgroup memory limit shrinks while
everything else stays fixed. This harness models the same experiment from
search traces. This file records where the two now agree and where they still
differ.

## What theirs measures

| | pgvector harness |
|---|---|
| System | pgvector 0.8.7 / PostgreSQL 18, HNSW `vector_cosine_ops`, built once and restored per arm |
| Query | `SELECT id FROM vec ORDER BY emb <=> probe LIMIT 10`, via `pgbench`, 1/8/32 clients |
| Table | `vec (id int NOT NULL, emb vector(d))` |
| Geometry | `main`: 4M rows (10M on EC2), d=256, m=16, efC=64, ef_search 40 and 100 |
| Data | unit-norm clustered: Gaussian centroids, noise `sigma/sqrt(d)`, sigma 0.7, 4,000 clusters (`main`; 10,000 on EC2, one per 1,000 rows); probes are fresh draws around the same centroids; `zipf1.1` skew permutes which clusters are hot |
| x-axis | (index + heap + TOAST bytes) / container memory limit: 0.6, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 2, 3, 4 |
| Result | QPS and latency from `pgbench` logs, plus kernel counters (diskstats, cgroup memory.stat) |
| EC2 r6i.2xlarge, gp3 3,000 IOPS, ef 40, 8 clients | 1,310 QPS at 0.6x, 1,182 at 1.5x, 23.7 at 2x, 5.5 at 4x |

## What changed here to match

1. **Same corpus.** `python -m hnsw_cliff data --generator pgvh` writes the
   same corpus and probe files as their `gen_synthetic` and `gen_probes`, byte
   for byte (run side by side below), so both harnesses index the same vectors
   and search with the same probes. `--data` also reads
   their `data/<profile>` folder directly (`corpus.npy`,
   `probes_<skew>.npy`), in Python and Rust.
2. **Same distance.** `--metric cosine` (both implementations) matches
   `vector_cosine_ops`.
3. **Same on-disk layout.** A third layout, `pgvector`, places pgvector's
   element and neighbour tuples on 8 KiB pages the way `hnswbuild.c` writes
   them, adds the heap (and TOAST when the vector is too large to stay inline),
   and adds the per-query metapage read and the 10 heap fetches for `SELECT id`.
   Its total is the same working set their x-axis divides by.
4. **Same geometry and axis.** The default run is now d=256, M=16, efC=64,
   ef=40, and the default ratios include every point of their sweep.

## Their generator, run beside ours

On 19 Dec 2026 their `harness/datagen.py` and `data.prepare()` ran beside
`hnsw_cliff.data` from a checkout at 891e31f, with numpy 2.5.3.
`crosscheck/gen_parity.py` loads `datagen.py` by file path and compares the
generators; `crosscheck/peer_prepare.py` runs `prepare()` for one profile and
checks its ground truth. Results: `results/peer-datagen-parity.json` and
`results/peer-prepare-smoke.json`.

| Check | Cases | Result |
|---|---|---|
| `gen_synthetic` vs `pgvh_corpus` | 3,000 x 256 (30 clusters); 200,000 x 256 (400 clusters, their smoke profile); 520,000 x 32 (crosses two 250,000-row chunks); 10,000 x 128 (seed 7, sigma 0.5, 3,000-row chunks) | 4 of 4 byte-identical |
| `gen_probes` as `prepare()` saves it vs `pgvh_probes` | smoke uniform and zipf1.1 (5,000 probes); main uniform and zipf1.1 (20,000 probes, 4,000 clusters); zipf1.5 (1,000, seed 7) | 5 of 5 byte-identical |
| their `prepare("smoke")` folder | `corpus.npy`, `probes_uniform.npy`, `probes_zipf1.1.npy` | equal to ours |
| their `gt.npy` vs `brute_force_topk(metric="cosine")` | 200 recall queries, top 10 | 200 of 200 rows identical, same order |
| their validity gate on the smoke corpus | distinct 1.000, mean pairwise cosine distance 0.998, 10-NN contrast 0.278 | passes; `selftest()` passes |

The smoke corpus takes 0.75 s in theirs (written through a memmap) and 0.35 s
here (in memory).

Two things the run turned up:

- `gen_probes` returns float64. `sigma / np.sqrt(dim)` is a NumPy float64
  scalar, and NumPy 2 promotes the float32 noise to float64 when the two are
  multiplied. `prepare()` casts the probes to float32 when it saves them, so
  the files match ours; an in-memory comparison fails on the dtype alone
  (largest difference 1.5e-8). The one-line check this file used to suggest
  compared in memory and would have printed False.
- The probes depend on how many are drawn. `gen_probes` picks the clusters of
  all n probes before it draws any noise, so the first 800 of a 5,000-probe
  draw differ from a draw of 800. Their pgbench script picks probes at random
  from the whole `probes_<skew>` table (`\set pid random(1, n)`). This harness
  used to draw 2 x `--queries`, so its queries were not rows of that table.
  `--n-probes` (default 5,000, the smoke profile; 20,000 for main) now draws
  their count and keeps the first 2 x `--queries`. The 100k results below were
  rerun with it.

## Does the pgvector page model hold?

The pgvector harness measured index + heap + TOAST bytes per row with
`pg_relation_size` after real builds (`BYTES_PER_ROW` in its `ec2/size.py`, whose
comment says they come from the local runs). The model here derives them from
tuple sizes and PostgreSQL's page rules at the same row counts, with the level
draws a build makes (`crosscheck/sizes.py`, `results/pgvector-sizes.json`; the
4M draws equal the levels of the `main` graph built here):

| d | rows | index B/row | heap B/row | TOAST B/row | model total | measured | gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 | 4,000,000 | 1,366 | 1,170 | 0 | 2,536 | 2,536 | 0.0% |
| 1536 | 500,000 | 8,192 | 52 | 8,192 | 16,436 | 16,530 | -0.6% |

At d=256 six element and neighbour tuple pairs fit on an 8 KiB index page and
seven rows on a heap page. At d=1536 the vector no longer fits inline: one
element tuple fills an index page, and the TOAST relation holds the table's copy
of the vector in four chunks. The model's x-axis therefore matches theirs to
within a percent.

What the model leaves out: the free-space map and visibility map that VACUUM
writes beside the heap, one page for about every 3,600 heap pages, 1.3 MB at
4M x 256. Their TOAST column is the total relation size minus table and index,
so it includes these forks, which would account for the deck's 1 MB of TOAST at
d=256. The model also tries no order of index tuples other than newest first.

## The two harnesses put the cliff in the same place

Here: their smoke data as their own `prepare("smoke")` wrote it (200,000 rows,
d=256, 400 clusters), cosine, M=16, efC=64, ef=40, the first 400 rows of
`probes_uniform.npy` to warm the cache and the next 400 measured, `pgvector`
layout, LRU (`results/run-peer-smoke-n200000-d256-cosine-M16-ef40-uniform.json`,
recall@10 0.940; `...-zipf1.1.json` for the skewed probes). There: their EC2
table, 10M rows, ef 40, 8 clients, gp3.

| working set / memory | faults per query, mean / p99 (here) | zipf 1.1 mean (here) | uncached read time per query, p50 (here) | QPS at 3,000 IOPS (there) | QPS at 12,000 IOPS (there) |
|---|---:|---:|---:|---:|---:|
| 0.6x to 1.0x | 0 / 0 | 0 | 0 | 1,310 at 0.6x | 1,316 at 0.6x |
| 1.25x | 4.1 / 7 | 2.6 | 0.43 ms | | |
| 1.5x | 6.9 / 10 | 4.4 | 0.67 ms | 1,182 | 1,201 |
| 2x | 62.2 / 139 | 33.0 | 7.1 ms | 23.7 | 83.1 |
| 3x | 198.2 / 388 | 112.6 | 22.8 ms | 7.7 | 31.4 |
| 4x | 274.1 / 531 | 169.5 | 29.7 ms | 5.5 | 22.9 |

Both stay low to 1.5x and fall off between 1.5x and 2x. The reason is in the
page model: the heap is 46% of the working set (1,170 of 2,536 bytes per row)
and a query reads only its 10 result rows from it. Until the cache shrinks
below the index alone (1.86x), the heap pages are the ones LRU evicts. For
hnswlib's layout, which has no heap, faults start at 1.05x (24.7 per query).
Zipf 1.1 probes halve the faults at 2x and leave the knee where it is.

Our own pgvh corpus at n=100,000 (100 clusters, the first 800 of 5,000 drawn
probes, `results/run-pgvh-n100000-d256-cosine-M16-ef40-skew0.json`, recall@10
0.892) gives the same shape. Faults per query are 3.5 at 1.25x, 6.2 at 1.5x,
71.2 at 2x, 244.7 at 3x and 340.8 at 4x, with p50 uncached read time 0.37,
0.63, 7.5, 26.8 and 36.5 ms. Past the knee these sit 15% to 24% above the
smoke-data run.

### The IOPS ceiling

If every fault costs one read, a disk that does 3,000 IOPS caps throughput at
3,000 / faults per query. With the counts from `run`, that ceiling is 48, 15
and 11 QPS at 2x, 3x and 4x; they measured 23.7, 7.7 and 5.5, between 49% and
51% of it (43% to 52% at 12,000 IOPS). At 1.5x the check fails the other way:
1,182 QPS on 3,000 IOPS allows at most 2.5 disk reads per query, and the model
predicts 6.9. Both comparisons change once the probes repeat the way they do
in their sweep.

### Why 1.5x costs almost nothing on EC2

At 1.5x the cache has room for the whole index and 28% of the heap, so nearly
every fault is the heap read of a result row. Two explanations were tested on
the smoke data.

More rows per cluster put the results on fewer rows, but too few to matter.
Heap-only LRU at 1.5x gives 6.5 faults per query at 500 rows per cluster, 6.3
at 1,000 (the density of their EC2 profile) and 6.0 at 2,500
(`crosscheck/heap_locality.py`, `results/heap-locality-n200000-d256.json`).

Repeated probes account for it. pgbench picks each query with
`random(1, n_probes)` from a fixed pool, 20,000 probes on EC2. At 1,182 QPS the
30 s warm-up runs about 35,000 queries, so about 83% of the probes have run at
least once before measuring starts. Their result rows fill at most 200,000 heap
pages, and the 1.5x cache has room for about 397,000 beside the index.
`crosscheck/probe_pool.py` replays an arm of their sweep on the smoke data. It
loads the table, then the index, as `pg_prewarm` does; draws each query with
replacement from a pool; and sizes the 30 s warm-up and the 60 s measurement
from their measured QPS, scaled to the pool. A pool of 400 keeps EC2's ratio of
probes to rows (20,000 to 10M); 5,000 is the smoke profile's own pool
(`results/probe-pool-n200000-d256-ef40.json`).

| working set / memory | faults per query, new probes (`run`) | pool of 400 | pool of 5,000 | QPS at 3,000 IOPS (there) | that QPS as a share of 3,000 / faults, pool of 400 |
|---|---:|---:|---:|---:|---:|
| 1.5x | 6.9 | 0.34 | 5.3 | 1,182 | 13% |
| 2x | 62.2 | 40.3 | 57.4 | 23.7 | 32% |
| 3x | 198.2 | 175.3 | 189.6 | 7.7 | 45% |
| 4x | 274.1 | 247.0 | 265.5 | 5.5 | 45% |

With EC2's pool the model predicts 0.34 faults per query at 1.5x, under the 2.5
that 1,182 QPS allows. The flat 1.5x result is a property of the pool: queries
that rarely repeat would cost about 6.9 faults each, and 3,000 IOPS would cap
them at about 437 QPS. Their smoke profile is one such case: 5,000 probes on
200,000 rows give 5.3.

From 2x the measured QPS is low, so an arm runs few queries (about 2,100 at 2x
on EC2) and the probes rarely repeat. An arm is also short next to the time the
cache takes to settle. Right after the prewarm, the first 28 queries at 2x
fault 42 pages each on average; after a few hundred queries the average sits
near 60 (`after_prewarm` in the same file). That is why the replay counts
fewer faults at 2x than `run` does.
Against the replayed counts the measured QPS is 32% to 45% of the 3,000 IOPS
ceiling and 26% to 44% of the 12,000 IOPS one: two to four times below what
the IOPS limit would allow if every fault were one read. This replay leaves out
`shared_buffers` (512 MB), the backends' memory, the kernel's active and
inactive lists, and whether 8 clients keep gp3 at its IOPS limit. Their sweep
records cgroup I/O counters and EXPLAIN buffers for every arm (`sweep.py`); the
repository does not include those results. The next section tests
`shared_buffers` against their local runs.

## Their local runs on slide 14

Slide 14 of their deck lists five arms of the `main` profile (4M x 256) run on
a local machine: ef_search 40, 8 clients, 512 MB `shared_buffers`, pages per
query from `pg_statio` and disk KB per query from `/proc/diskstats`.
`crosscheck/slide14.py` replays those arms on a 4M-row graph built here from
their own `data/main` files
(`results/run-peer-main-n4000000-d256-cosine-M16-ef40-uniform.json`, recall@10
0.491). It traces all 20,000 pool probes once, sets each arm's memory the way
their sweep does (limit = working set / ratio, page cache = limit minus
`shared_buffers`), loads the table and then the index, and replays the 30 s
warm-up and the 60 s measurement at the measured QPS with probes drawn from the
pool (`results/slide14-n4000000-d256-ef40.json`).

| working set / memory | index / page cache | pages per query, there / here | disk reads per query there (KB / 8) | LRU misses here, their pool | LRU misses here, new probes | there / here, pool |
|---|---:|---:|---:|---:|---:|---:|
| 0.6x | 0.33 | 782 / 832 | 0 | none, all fits | none, all fits | |
| 1.5x | 0.88 | 783 / 832 | 5.6 | 3.9 | 8.3 | 1.4 |
| 2x | 1.20 | 782 / 832 | 297 | 103 | 114 | 2.9 |
| 3x | 1.92 | 782 / 832 | 659 | 289 | 302 | 2.3 |
| 4x | 2.73 | 786 / 832 | 761 | 401 | 409 | 1.9 |

The model reads 6% more pages per query than `pg_statio` counts. Slide 13's
axis (index / page cache) puts the arms where that slide says QPS falls: 83%
of the 0.6x rate at 0.88, 17% at 1.20. At 1.5x the measured reads sit between
the pool replay and new probes. From 2x the disks read 1.9 to 2.9 times what an
LRU page cache would miss.

`shared_buffers` does not explain the gap. With a 512 MB LRU in front of the
page cache, the replay's disk reads change by under 0.3%, because the pages
`shared_buffers` holds drop out of the page cache. That is the assumption
behind slide 13's axis, which counts only the memory left after
`shared_buffers`. The replay's index hit ratio in `shared_buffers` is 0.27 at
every arm, against their 0.23. With 2 GB of `shared_buffers` at 2x it is 0.55
against their 0.52, and the smaller page cache raises disk reads to 268 per
query, 2.6 times the 512 MB figure.

Three things the replay leaves out could explain the rest, and their counters
can tell them apart:

- Read size. `/proc/diskstats` counts sectors, so a kernel that reads more than
  the 8 KB PostgreSQL asks for raises KB per query without more misses. The
  same line counts reads completed, and sectors read / reads completed gives the
  average read size. At 16 KB per read the 2x, 3x and 4x arms would sit at
  1.45, 1.14 and 0.95 times the replay.
- Replacement. The kernel's page cache keeps an active and an inactive list,
  not one LRU.
- Memory. The container limit also holds the backends and anything else in the
  container, so the page cache is smaller than the limit minus
  `shared_buffers`.

Their slide 14 footnote also gives about 497 pages read per query with 2 GB of
`shared_buffers`. A 0.52 hit ratio on 782 pages per query leaves at most about
380 reads, and the replay gives 377, so the 497 may come from another counter
or another run.

## Both implementations agree

`python -m hnsw_cliff bench` on the pgvh corpus with cosine distance builds
identical graphs in Python and Rust, emits identical pgvector page streams for
all 800 queries, gives identical LRU stack distances and fault curves, and
writes byte-identical index files in all three layouts (SHA-256). That holds at
n=100,000 and on their smoke data read from their `data/smoke` folder (n=200,000; the pgvector index file is 507 MB). Recall@10 is 0.892 at
100k and 0.940 on the smoke data, the same on both sides. Rust builds the 100k
graph in 15 s against Python's 146 s, and the 200k graph in 31 s against 288 s.
Reports: `results/bench-pgvh-n100000-d256-q400-skew0-cosine-M16-ef40.md` and
`results/bench-peer-smoke-n200000-d256-q400-uniform-cosine-M16-ef40.md`.

## What still differs

- Their cache is the kernel's (cgroup-charged page cache plus a fixed 512 MB
  `shared_buffers`); this one is exact LRU, with `shared_buffers` as a second
  LRU in `slide14.py` only. Their limit also has to hold the Postgres
  processes, so their knee sits slightly left of a pure page-cache knee.
- They measure time and throughput with concurrent clients; this harness
  counts faults per query and times single-threaded uncached reads.
- Their pgbench arms draw each query from a fixed probe pool for a fixed time,
  so probes repeat when QPS is high; `run` measures 400 probes that never
  repeat. `crosscheck/probe_pool.py` replays the pgbench way.
- Their EC2 sweep runs 10M rows; the largest graph here is their 4M-row `main`
  profile.
- The pgvector layout here is a model of the tuple placement, not a copy of
  the bytes. Its sizes are checked against their measured bytes per row.
