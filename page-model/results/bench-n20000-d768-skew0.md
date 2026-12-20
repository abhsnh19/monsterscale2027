# Python vs Rust: n20000-d768-skew0

Darwin 27.2.0 arm64, Python 3.13.7 (numpy 2.5.3), rustc 1.99.1 (58cf8f9c3 2026-10-13) (Homebrew).
n=20,000 d=768 M=16 efC=64 ef=64, 400 warm-up + 400 measured queries, skew=0.0. Both implementations run on one thread.

## Time per stage (seconds)

| stage | Python | Rust | Rust speedup |
|---|---:|---:|---:|
| load | 0.03 | 0.019 | 1.8x |
| build | 24.98 | 2.969 | 8.4x |
| trace | 0.63 | 0.130 | 4.8x |
| recall | 0.05 | 0.962 | 0.1x |
| replay | 4.20 | 0.111 | 37.7x |
| io | 54.86 | 46.457 | 1.2x |
| total | 84.79 | 50.656 | 1.7x |
| process wall clock | 84.93 | 50.775 | 1.7x |

`cargo build --release` took 0.1 s (incremental). The `io` stage times uncached 4 KiB reads, so the device sets its pace in both languages.

## Do they compute the same thing?

- formula summary equal: **True** (max diff 0.00e+00)
- graphs built independently: levels identical **True**, entry identical **True**, layer-0 lists identical for **100.00%** of nodes
- same graph, page stream identical for **800/800** queries
- LRU stack distances over 570,706 references equal: **True** (Python 1.43 s, Rust 0.020 s)
- colocated index file (64,241,664 B) SHA-256 equal: **True**
- split index file (64,081,920 B) SHA-256 equal: **True**
- colocated: largest gap in mean faults per query between the two runs 0
- split: largest gap in mean faults per query between the two runs 0
- split-graph-pinned: largest gap in mean faults per query between the two runs 0
- recall@10: Python 1.000, Rust 1.000
