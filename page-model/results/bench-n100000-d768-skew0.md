# Python vs Rust: n100000-d768-skew0

Darwin 27.2.0 arm64, Python 3.13.7 (numpy 2.5.3), rustc 1.99.1 (58cf8f9c3 2026-10-13) (Homebrew).
n=100,000 d=768 M=16 efC=64 ef=64, 400 warm-up + 400 measured queries, skew=0.0. Both implementations run on one thread.

## Time per stage (seconds)

| stage | Python | Rust | Rust speedup |
|---|---:|---:|---:|
| load | 0.11 | 0.163 | 0.7x |
| build | 172.86 | 31.400 | 5.5x |
| trace | 1.14 | 0.327 | 3.5x |
| recall | 0.24 | 5.033 | 0.0x |
| replay | 9.78 | 0.284 | 34.5x |
| io | 112.71 | 103.199 | 1.1x |
| total | 297.04 | 140.437 | 2.1x |
| process wall clock | 297.23 | 140.605 | 2.1x |

`cargo build --release` took 0.1 s (incremental). The `io` stage times uncached 4 KiB reads, so the device sets its pace in both languages.

## Do they compute the same thing?

- formula summary equal: **True** (max diff 0.00e+00)
- graphs built independently: levels identical **True**, entry identical **True**, layer-0 lists identical for **100.00%** of nodes
- same graph, page stream identical for **800/800** queries
- LRU stack distances over 1,203,051 references equal: **True** (Python 3.17 s, Rust 0.054 s)
- colocated index file (321,200,128 B) SHA-256 equal: **True**
- split index file (320,401,408 B) SHA-256 equal: **True**
- colocated: largest gap in mean faults per query between the two runs 0
- split: largest gap in mean faults per query between the two runs 0
- split-graph-pinned: largest gap in mean faults per query between the two runs 0
- recall@10: Python 0.973, Rust 0.973
