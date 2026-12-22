# Python vs Rust: peer-smoke-n200000-d256-q400-uniform-cosine-M16-ef40

Darwin 27.2.0 arm64, Python 3.13.7 (numpy 2.5.3), rustc 1.99.1 (58cf8f9c3 2026-10-13) (Homebrew).
n=200,000 d=256 M=16 efC=64 ef=40 cosine, 400 warm-up + 400 measured queries, probes_uniform.npy. Both implementations run on one thread.

## Time per stage (seconds)

| stage | Python | Rust | Rust speedup |
|---|---:|---:|---:|
| load | 0.01 | 0.222 | 0.0x |
| build | 287.56 | 30.701 | 9.4x |
| trace | 0.66 | 0.098 | 6.7x |
| recall | 0.38 | 2.911 | 0.1x |
| replay | 6.04 | 0.194 | 31.2x |
| io | 74.60 | 60.566 | 1.2x |
| total | 369.91 | 94.746 | 3.9x |
| process wall clock | 370.10 | 94.859 | 3.9x |

`cargo build --release` took 8.3 s (incremental). The `io` stage times uncached page reads (4 KiB, 8 KiB for pgvector), so the device sets its pace in both languages.

## Do they compute the same thing?

- formula summary equal: **True** (max diff 0.00e+00)
- graphs built independently: levels identical **True**, entry identical **True**, layer-0 lists identical for **100.00%** of nodes
- same graph, page stream identical for **800/800** queries
- LRU stack distances over 499,816 references equal: **True** (Python 1.19 s, Rust 0.016 s)
- colocated index file (232,800,256 B) SHA-256 equal: **True**
- split index file (231,202,816 B) SHA-256 equal: **True**
- pgvector index file (507,215,872 B) SHA-256 equal: **True**
- colocated: largest gap in mean faults per query between the two runs 0
- split: largest gap in mean faults per query between the two runs 0
- split-graph-pinned: largest gap in mean faults per query between the two runs 0
- pgvector: largest gap in mean faults per query between the two runs 0
- recall@10: Python 0.940, Rust 0.940
