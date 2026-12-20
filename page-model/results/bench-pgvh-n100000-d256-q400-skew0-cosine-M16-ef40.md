# Python vs Rust: pgvh-n100000-d256-q400-skew0-cosine-M16-ef40

Darwin 27.2.0 arm64, Python 3.13.7 (numpy 2.5.3), rustc 1.99.1 (58cf8f9c3 2026-10-13) (Homebrew).
n=100,000 d=256 M=16 efC=64 ef=40 cosine, 400 warm-up + 400 measured queries, skew=0.0. Both implementations run on one thread.

## Time per stage (seconds)

| stage | Python | Rust | Rust speedup |
|---|---:|---:|---:|
| load | 0.05 | 0.054 | 0.9x |
| build | 145.82 | 14.858 | 9.8x |
| trace | 0.61 | 0.118 | 5.2x |
| recall | 0.21 | 1.449 | 0.1x |
| replay | 6.74 | 0.183 | 37.0x |
| io | 89.57 | 69.971 | 1.3x |
| total | 243.36 | 86.653 | 2.8x |
| process wall clock | 243.51 | 86.837 | 2.8x |

`cargo build --release` took 0.1 s (incremental). The `io` stage times uncached page reads (4 KiB, 8 KiB for pgvector), so the device sets its pace in both languages.

## Do they compute the same thing?

- formula summary equal: **True** (max diff 0.00e+00)
- graphs built independently: levels identical **True**, entry identical **True**, layer-0 lists identical for **100.00%** of nodes
- same graph, page stream identical for **800/800** queries
- LRU stack distances over 585,991 references equal: **True** (Python 1.45 s, Rust 0.020 s)
- colocated index file (116,400,128 B) SHA-256 equal: **True**
- split index file (115,601,408 B) SHA-256 equal: **True**
- pgvector index file (253,607,936 B) SHA-256 equal: **True**
- colocated: largest gap in mean faults per query between the two runs 0
- split: largest gap in mean faults per query between the two runs 0
- split-graph-pinned: largest gap in mean faults per query between the two runs 0
- pgvector: largest gap in mean faults per query between the two runs 0
- recall@10: Python 0.892, Rust 0.892
