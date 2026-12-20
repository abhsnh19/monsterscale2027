"""What the pgvector harness published, in one place, each number with where it was read.

github.com/abhsnh19/monsterscale2027 at 891e31f (MIT), read on 19 Dec 2026, and its deck
"DRAFT v3 - HNSW Falls Off a Cliff". probe_pool.py and slide14.py take these numbers
from here.
"""
from __future__ import annotations

COMMIT = "891e31f"

# config.yaml: the image, and the sweep every profile runs
PGVECTOR, POSTGRES = "0.8.7", 18   # image: docker.io/pgvector/pgvector:0.8.7-pg18
SHARED_BUFFERS_MIB = 512      # postgres.shared_buffers
MIN_LIMIT_MIB = 768           # sweep.min_limit_mb
WARMUP_S, MEASURE_S = 30, 60  # sweep.warmup_s, sweep.measure_s
SWEEP_RATIOS = (0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0)  # sweep.ratios
EF_SEARCH_VALUES, CLIENT_COUNTS = (40, 100), (1, 8, 32)             # sweep.ef_search, sweep.clients
CLIENTS, EF_SEARCH = 8, 40    # the runs its README and deck quote
M, EF_CONSTRUCTION, SIGMA = 16, 64, 0.7  # every synthetic profile
# profiles.smoke and profiles.main
SMOKE_ROWS, SMOKE_CLUSTERS, SMOKE_PROBES = 200_000, 400, 5_000
MAIN_ROWS, MAIN_DIM, MAIN_CLUSTERS = 4_000_000, 256, 4_000
# profiles.main (local) and ec2/size.py (EC2): pgbench draws every query from this many probes
POOL_PROBES = 20_000

# README.md, "Result we measured": r6i.2xlarge, gp3, 10M x 256, M 16, ef_search 40, 8 clients.
# QPS at 3,000 and at 12,000 IOPS, by working set / memory limit. ec2/size.py sizes the EC2
# profile at one cluster per 1,000 rows.
EC2_INSTANCE, EC2_VOLUME, EC2_IOPS = "r6i.2xlarge", "gp3", (3000, 12000)
EC2_ROWS, EC2_CLUSTERS = 10_000_000, 10_000
EC2_QPS = {0.6: (1310, 1316), 1.5: (1182, 1201), 2.0: (23.7, 83.1), 3.0: (7.7, 31.4), 4.0: (5.5, 22.9)}

# ec2/size.py, BYTES_PER_ROW: measured index + heap + TOAST bytes per row.
MEASURED_BPR = {256: 2536, 1536: 16530}

# The deck's dataset slide: label, rows and measured relation sizes (pg_relation_size; its
# "TOAST" is pg_total_relation_size minus the heap and its indexes, so it also counts the
# heap's free-space and visibility maps).
DATASETS = {256: ("4M x 256", 4_000_000, {"index": "5.5 GB", "heap": "4.7 GB", "toast": "1 MB", "total": "10.1 GB"}),
            1536: ("500K x 1536", 500_000, {"index": "4.1 GB", "heap": "27 MB", "toast": "4.1 GB", "total": "8.3 GB"})}

# Deck slide 14: local runs of the main profile (4M x 256), ef_search 40, 8 clients,
# shared_buffers 512 MB. Per working set / limit: QPS, p99 (ms), pages per query (buffer hits
# plus reads, pg_statio), disk KB per query (/proc/diskstats sectors x 512 / 1024) and CPU cores.
SLIDE14 = {
    0.6: {"qps": 1984, "p99_ms": 8.2, "pages": 782, "disk_kb": 0, "cpu": 7.8},
    1.5: {"qps": 1650, "p99_ms": 9.4, "pages": 783, "disk_kb": 45, "cpu": 6.3},
    2.0: {"qps": 336, "p99_ms": 49, "pages": 782, "disk_kb": 2378, "cpu": 1.9},
    3.0: {"qps": 160, "p99_ms": 106, "pages": 782, "disk_kb": 5274, "cpu": 1.2},
    4.0: {"qps": 125, "p99_ms": 136, "pages": 786, "disk_kb": 6085, "cpu": 1.1},
}
# Its footnote: the index buffer hit ratio (shared_buffers only) by shared_buffers size in MiB,
# and "pages read per query are about 497" with 2 GB.
SLIDE14_INDEX_HIT = {512: 0.23, 2048: 0.52}
SLIDE14_READS_2GB = 497
