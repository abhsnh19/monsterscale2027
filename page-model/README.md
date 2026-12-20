# hnsw_cliff

The measurement behind *HNSW Falls Off a Cliff* (Monster Scale Summit 2027).

Slide 12 of the deck draws query cost against index size over RAM and labels
the curve illustrative, because nobody has published it. This harness measures
it. For one HNSW graph it records every link list and vector each query reads,
maps those reads onto pages in three on-disk layouts (hnswlib, Lucene and
pgvector), and reports page faults per query at every page-cache size. For a
few cache sizes it then reads each faulting page from the index file on this
machine's drive with the OS cache bypassed, and times it.

The harness in this repository's [`harness/`](../harness) measures the same
cliff on a real PostgreSQL + pgvector server. This page model is aligned with
it: same corpus generator, same cosine distance, same M, efC and
ef_search, the same x-axis, and a page model of pgvector's index and table.
[ALIGNMENT.md](ALIGNMENT.md) lists what matches, what does not, and how the
two sets of results compare.

There are two implementations of the same pipeline:

- `rust/`: the `hnsw-cliff` binary. Standard library only, no crates, so it
  builds offline with any stable Rust toolchain (1.82 or later).
- `hnsw_cliff/`: the Python package (numpy). It also generates the synthetic
  data, draws the figures and runs the cross-language benchmark.

Both read and write the same files, take the same flags and produce the same
results JSON. On the same data and seed they build byte-identical graphs (see
[Python vs Rust](#python-vs-rust)), so a figure can come from either.

## Run it

Python 3.10+ with numpy (pytest and matplotlib for tests and figures). With
[uv](https://docs.astral.sh/uv/), `uv sync` makes this folder's own `.venv` from
`pyproject.toml`, with hnswlib, pytest-cov and the deck builder's packages, so every
test runs:

    uv sync

or with pip:

    python -m venv .venv && .venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\pip

Rust from <https://rustup.rs> on macOS, Linux or Windows. Then, from this folder:

    cargo build --release --manifest-path rust/Cargo.toml
    cargo test --release --manifest-path rust/Cargo.toml
    python -m pytest -q
    sh coverage.sh          # both test suites; fails below 100% line coverage (Python also branches)

    python -m hnsw_cliff formula                       # slides 5-7 and 16 (d=768)
    python -m hnsw_cliff data .cache/d20k --n 20000    # base.fvecs + queries.fvecs, d=256
    rust/target/release/hnsw-cliff run --data .cache/d20k
    python -m hnsw_cliff run --data .cache/d20k        # same flags, same output schema
    python -m hnsw_cliff plot results/run-<tag>.json   # figure from either run
    python -m hnsw_cliff bench --n 20000               # both, timed, with parity checks

    # the pgvector harness's own data folder (after its `prepare` step)
    rust/target/release/hnsw-cliff run --data ../data/smoke --probes zipf1.1

    # its generator beside ours, its prepare() and gt.npy, and where result rows land
    mkdir -p .cache/peer
    python -I crosscheck/gen_parity.py .. . .cache/peer results/peer-datagen-parity.json
    python -I crosscheck/peer_prepare.py .. . smoke results/peer-prepare-smoke.json
    python -I crosscheck/heap_locality.py

    # its smoke data in both languages, then queries drawn from a probe pool as pgbench draws them
    python -m hnsw_cliff bench --data ../data/smoke --tag peer-smoke
    python -I crosscheck/probe_pool.py ../data/smoke .cache/bench-peer-smoke/rs.hnswg

    # its 4M-row main profile: build once, trace the whole probe pool, replay slide 14's arms
    ln -s "$PWD/../data/main" .cache/peer-main
    rust/target/release/hnsw-cliff run --data .cache/peer-main --queries 400 --io-queries 0 --no-plot \
        --tag peer-main-n4000000-d256-cosine-M16-ef40-uniform
    G=.cache/graph-peer-main-cosine-M16-efc64-seed1.rs.hnswg
    rust/target/release/hnsw-cliff run --data .cache/peer-main --graph $G --queries 10000 --io-queries 0 \
        --no-plot --ratios 1 --dump-pages .cache/peer-main-pool20000.pages --tag peer-main-pool --out .cache/pool-run
    python -I crosscheck/sizes.py --graph $G
    python -I crosscheck/slide14.py $G .cache/peer-main-pool20000.pages


`sizes.py` gives the page model's bytes per row at the pgvector harness's row
counts, and `slide14.py` replays the local runs on slide 14 of its deck;
ALIGNMENT.md has both results. Tests that need a source this folder does not
hold skip without it: a prepared data folder of the pgvector harness
(`PEER_REPO`, or found through `.cache/peer-main`). The checker that recomputes
every number the talk quotes, and the deck builder, stay with the talk in
nil68657/research-content (`data-talk/MonsterScale-2027/hnsw-falls-off-a-cliff`).

`peer_prepare.py` imports the pgvector harness's package, which needs psycopg,
pyyaml and requests installed; it reads `config.yaml` and writes
`data/<profile>/` in that checkout, and contacts no database.

Defaults follow the pgvector harness's `main` profile: d=256, M=16, efC=64,
ef=40, cosine distance, its clustered corpus (`--generator pgvh`, about 1,000
rows per cluster, sigma 0.7, seed 1) and uniform probes (`--skew 1.1` gives its
`zipf1.1` probes). The queries are the first rows of the probe file it writes:
`--n-probes` draws its 5,000 (smoke; 20,000 for main) and keeps the first
2 × `--queries`, because a smaller draw gives different probes. `--generator lowrank --metric l2 --d 768 --ef 64` gives the
earlier configuration the 18 Dec results used.

On Windows the binary is `rust\target\release\hnsw-cliff.exe`. `run` writes
`results/run-<tag>.json` and `.csv` (the Python run also writes a `.png`). It
caches the built graph and the index files in `.cache/` (gitignored);
`--rebuild` throws them away. `--data` takes either our folder (`base.fvecs`,
plus `queries.fvecs` whose first half warms the cache and whose second half is
measured; any TEXMEX pair works) or the pgvector harness's (`corpus.npy` and
`probes_<--probes>.npy`, of which the first 2 × `--queries` probes are used the
same way).

## Files the two sides share

All little-endian.

| File | Layout |
|---|---|
| `.fvecs` | TEXMEX: per vector, `i32 d` then `d` × `f32` |
| `.npy` (read only) | 2-D `<f4` C-order numpy array, format versions 1 to 3 |
| `.hnswg` graph | `b"HNSWCLF1"`, `u32` version=1, `u32 M`, `u32 efc`, `u32 d`, `u64 n`, `i64 entry`, `i32 max_level`, `u32 metric` (0 l2, 1 cosine), `i32 levels[n]`, then per layer `u64 offsets[n+1]` and `u32 ids[offsets[n]]` |
| `.pages` | `b"HNSWPGS1"`, `u64` query count, then per query `u64 len` and `u64 pages[len]` |
| index `.bin` | the on-disk layout itself, padded to whole pages (4 KiB; 8 KiB for pgvector) |

The graphs match because both sides draw levels from the same SplitMix64
stream, compute distances in f64 over f32 inputs, and break ties the same way
(candidates pop the smallest `(distance, id)`, the result set evicts the
largest distance and then the smallest id, re-pruning sorts stably).

## Platforms

| | macOS | Linux | Windows | other Unix |
|---|---|---|---|---|
| Uncached reads | `F_NOCACHE` | `O_DIRECT`, page-aligned buffer | `FILE_FLAG_NO_BUFFERING`, page-aligned buffer | cached, labelled so |
| If refused | error | Python: `posix_fadvise(DONTNEED)`; Rust: cached read. The JSON `calibration.mode` says which | error | |
| Tested here | yes (arm64) | not yet | not yet | no |

The macOS paths ran for every result in `results/`. The Linux and Windows
branches compile and follow each platform's documented API, but no run on
those systems has checked them yet. `calibration.mode` in each results file
records which path ran.

## What is real, what is modelled

| Layer | Status | Detail |
|---|---|---|
| Byte formula | **read from source** | `formula.py` and `formula.rs`: every constant cites its line in hnswlib's `hnswalg.h`. The hash-map entry size is the one estimate, and it is marked. |
| HNSW graph | **real, reimplemented** | Built with hnswlib's rules: level draw `-ln(U)/ln(M)`, M links on upper layers and 2M on layer 0, `getNeighborsByHeuristic2`, re-pruning full lists. Neither side is hnswlib, so each is only as faithful as the rules listed. |
| Access trace | **measured** | Every link-list read (a hop, hnswlib's `metric_hops`), every vector read (a distance computation) and, after the search, the row fetch of each of the k results. |
| On-disk layout | **two layouts byte-exact, one modelled** | `colocated`: hnswlib's `data_level0_memory_` record `[count][2M ids][vector][label]`. `split`: Lucene-style, vectors in one region and layer-0 links in another. In both, upper-layer links count as always resident (about 4.5 B per node at M=16). `pgvector`: 8 KiB PostgreSQL pages holding pgvector's element tuples (vector) and neighbour tuples (all layers' links), placed the way `hnswbuild.c` places them, plus the table's heap and TOAST pages and the metapage. A query reads the metapage, every element and neighbour tuple it visits, and the heap tuple of each result. Page sizes come within 1% of the bytes per row the pgvector harness measured (see ALIGNMENT.md); tuple order within the index is an assumption. |
| Page cache | **simulated, LRU** | One pass of Mattson stack distances gives exact LRU faults for every cache size. The index loads whole first, then the warm-up queries run, then the measured ones. Linux's active/inactive lists and macOS's cache are not LRU; this is the textbook policy. |
| Graph pinning | **simulated** | `split-graph-pinned` keeps every link-list page resident and gives the rest of the cache to vectors: the "budget the page cache as part of the index" takeaway. |
| I/O time | **measured on this machine** | Each fault is a synchronous page read (4 KiB, or 8 KiB for pgvector) of that page from the index file, in search order. The JSON records a calibration: random-read latency and same-page re-read latency. If re-reads are much faster, the drive caches them and the I/O times are a lower bound. |
| CPU time | **not reported as a result** | Distance computations here say nothing about a C++ index, so only the I/O column is reported as query time. Stage timings exist for the Python-vs-Rust benchmark only. |
| Data | **synthetic** | Default `pgvh`: the pgvector harness's generator (`harness/datagen.py`, MIT), copied call for call: unit vectors around Gaussian centroids, with probes drawn fresh around the same centroids, Zipf-weighted with `--skew`. `lowrank`: Gaussian clusters in 32 dimensions projected to `d`. Neither is a real embedding set; the pgvector harness's `real` profile (dbpedia, 1536-d) is, and its data folder loads here. |

## Limits worth saying out loud

- Scale. A 20,000-vector index is 64 MB, and each query touches a few percent
  of it. In a 40-million-vector index a query touches a far smaller fraction,
  so queries share fewer pages. Compare `--n` values before quoting a shape.
  The Rust binary makes larger `--n` practical.
- The cache is simulated. The faults are exact for LRU over these traces; the
  kernel's policy differs. The pgvector harness is the kernel run: Linux,
  cgroup v2 `memory.max`, a real server. Use the two together.
- Both implementations run on one thread. Neither measures concurrent queries.
- `tests/test_harness.py` checks the byte formula against a real hnswlib index
  file. The `uv sync` environment has hnswlib; a plain pip install without it skips
  that test.

## Python vs Rust

`python -m hnsw_cliff bench` builds the Rust binary, runs both sides on the
same data with the same flags, and checks that they agree. On an Apple-silicon
Mac (macOS, Python 3.13 with numpy 2.5, rustc 1.99), d=768, M=16, efC=64,
ef=64, 400 warm-up and 400 measured queries, one thread each:

| Stage, seconds | Python 20k | Rust 20k | Python 100k | Rust 100k |
|---|---:|---:|---:|---:|
| build the graph | 25.0 | 3.0 | 172.9 | 31.4 |
| trace 800 queries | 0.63 | 0.13 | 1.14 | 0.33 |
| LRU replay, 3 layouts | 4.20 | 0.11 | 9.78 | 0.28 |
| exact top-10 for recall | 0.05 | 0.96 | 0.24 | 5.03 |
| uncached reads | 54.9 | 46.5 | 112.7 | 103.2 |
| whole run | 84.8 | 50.7 | 297.0 | 140.4 |

Rust builds the graph 5.5 to 8.4x faster and replays the cache 34 to 38x
faster. The read stage is the drive's time in both languages, so the whole run
gains 1.7 to 2.1x. numpy wins the brute-force recall check because it calls BLAS; the Rust
side is a plain loop over 200 queries.

Every parity check passed at both sizes: identical level draws, entry point and
layer-0 lists for all nodes; identical page streams for all 800 queries on the
same graph; identical LRU stack distances (1.2 million references at 100k);
byte-identical index files in both layouts (SHA-256); zero difference in any
fault curve; recall@10 equal (1.000 at 20k, 0.973 at 100k). Full reports:
`results/bench-n20000-d768-skew0.md` and `results/bench-n100000-d768-skew0.md`.

The aligned defaults (pgvh corpus, d=256, cosine, ef=40, four layouts) at
n=100,000, and the pgvector harness's own smoke data (n=200,000, 400 clusters,
read from its `data/smoke` folder), same machine:

| Stage, seconds | Python 100k | Rust 100k | Python 200k | Rust 200k |
|---|---:|---:|---:|---:|
| build the graph | 145.8 | 14.9 | 287.6 | 30.7 |
| trace 800 queries | 0.61 | 0.12 | 0.66 | 0.10 |
| LRU replay, 4 layouts | 6.74 | 0.18 | 6.04 | 0.19 |
| exact top-10 for recall | 0.21 | 1.45 | 0.38 | 2.91 |
| uncached reads | 89.6 | 70.0 | 74.6 | 60.6 |
| whole run | 243.4 | 86.7 | 369.9 | 94.7 |

Rust builds these graphs 9.4 to 9.8x faster. Every parity check passed at both
sizes, including the pgvector index file (254 MB at 100k, 507 MB at 200k,
SHA-256 equal) and the pgvector page stream of all 800 queries. Reports:
`results/bench-pgvh-n100000-d256-q400-skew0-cosine-M16-ef40.md` and
`results/bench-peer-smoke-n200000-d256-q400-uniform-cosine-M16-ef40.md`.

## Results file

    {
      "implementation": "python" | "rust",
      "config":       {data, n, d, M, efc, ef, metric, queries, skew, seed, ratios, io_ratios, io_queries},
      "formula":      {level0_record_bytes, capacity_level0_only, capacity_full_<platform>, quantization: [...]},
      "platform":     {sys, page},
      "recall_at_10": 0.97,
      "trace":        {hops_mean, vector_reads_mean, upper_reads_mean, heap_reads_mean},
      "calibration":  {mode, random_us_p50, random_us_p99, same_page_us_p50, n_reads},
      "layouts": {
        "<colocated|split|split-graph-pinned|pgvector>": {
          total_pages, index_bytes, pinned_pages, pages_touched_mean,
          distinct_pages_mean, graph_touch_share,
          "sizes": {index_bytes, heap_bytes, toast_bytes, bytes_per_row, ...},   # pgvector only
          "curve": [{cache_ratio, index_over_cache, cache_pages, feasible, faults_mean,
                     faults_p50, faults_p99, faults_max, accesses_mean, hit_rate}],
          "io":    [{cache_ratio, index_over_cache, feasible, queries, faults_mean,
                     io_us_mean, io_us_p50, io_us_p99}]
        }
      },
      "timings":      {load_s, build_s, trace_s, recall_s, replay_s, io_s, total_s},
      "generated":    "2026-12-18T12:00:00Z"
    }

`cache_ratio` is cache size over index size; `index_over_cache` is its inverse
and is the deck's x-axis. `feasible` is false when pinned graph pages alone
exceed the cache.
