"""Run the pgvector harness's datagen beside hnsw_cliff's pgvh generator and compare.

usage: python -I gen_parity.py <peer repo root> <our harness dir> <scratch out dir> <result json>
Loads the peer's datagen.py by file path; writes its memmaps under <scratch out dir>.
Saves the result JSON after every case.
"""
import hashlib, importlib.util, json, sys, time
from pathlib import Path
import numpy as np

peer, ours, out, result = (Path(p) for p in sys.argv[1:5])
sys.path.insert(0, str(ours))
from hnsw_cliff.data import pgvh_corpus, pgvh_probes  # noqa: E402

spec = importlib.util.spec_from_file_location("peer_datagen", peer / "harness" / "datagen.py")
dg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dg)

R = {"peer_datagen": str(peer / "harness" / "datagen.py").replace(str(peer), "abhsnh19/monsterscale2027"),
     "numpy": np.__version__, "corpus": [], "probes": [], "prefix": [], "gate": {}}


def save():
    result.write_text(json.dumps(R, indent=2))


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


corpus_cases = [  # rows, dim, clusters, sigma, seed, chunk
    (3_000, 256, 30, 0.7, 1, 250_000),
    (200_000, 256, 400, 0.7, 1, 250_000),   # the smoke profile
    (520_000, 32, 520, 0.7, 1, 250_000),    # crosses two chunk boundaries
    (10_000, 128, 40, 0.5, 7, 3_000),       # small chunk, other seed and sigma
]
keep = {}
for rows, dim, cl, sg, seed, chunk in corpus_cases:
    p = out / f"peer-corpus-{rows}x{dim}.npy"
    t0 = time.perf_counter(); theirs = dg.gen_synthetic(str(p), rows, dim, cl, sg, seed=seed, chunk=chunk); t1 = time.perf_counter()
    mine = pgvh_corpus(rows, dim, cl, sg, seed=seed, chunk=chunk); t2 = time.perf_counter()
    theirs = np.asarray(theirs)
    R["corpus"].append({"rows": rows, "dim": dim, "clusters": cl, "sigma": sg, "seed": seed, "chunk": chunk,
                        "identical": bool(np.array_equal(theirs, mine)) and theirs.dtype == mine.dtype,
                        "dtype": str(mine.dtype), "sha256_16": [sha(theirs), sha(mine)],
                        "peer_s": round(t1 - t0, 3), "ours_s": round(t2 - t1, 3)})
    if rows == 200_000:
        keep["smoke"] = mine
    save()
    print("corpus", R["corpus"][-1], flush=True)

probe_cases = [  # dim, clusters, sigma, n, seed, skew
    (256, 400, 0.7, 5_000, 1, "uniform"), (256, 400, 0.7, 5_000, 1, "zipf1.1"),      # smoke
    (256, 4_000, 0.7, 20_000, 1, "uniform"), (256, 4_000, 0.7, 20_000, 1, "zipf1.1"),  # main
    (128, 40, 0.5, 1_000, 7, "zipf1.5"),
]
for dim, cl, sg, n, seed, skew in probe_cases:
    raw = dg.gen_probes(dim, cl, sg, n, seed=seed, skew=skew)
    theirs = raw.astype(np.float32)          # data.prepare() saves probes_<skew>.npy this way
    mine = pgvh_probes(dim, cl, sg, n, seed=seed, skew=skew)
    R["probes"].append({"dim": dim, "clusters": cl, "sigma": sg, "n": n, "seed": seed, "skew": skew,
                        "gen_probes_dtype": str(raw.dtype),
                        # what an in-memory comparison of gen_probes with ours sees
                        "in_memory_max_abs_diff": float(np.abs(raw - mine.astype(np.float64)).max()),
                        "identical": bool(np.array_equal(theirs, mine)) and theirs.dtype == mine.dtype,
                        "sha256_16": [sha(theirs), sha(mine)]})
    save()
    print("probes", R["probes"][-1], flush=True)

# drawing fewer probes gives different probes: the reason for --n-probes
for skew in ("uniform", "zipf1.1"):
    big = dg.gen_probes(256, 400, 0.7, 5_000, seed=1, skew=skew).astype(np.float32)
    small = pgvh_probes(256, 400, 0.7, 800, seed=1, skew=skew)
    R["prefix"].append({"skew": skew, "first_800_of_5000_equal_draw_of_800": bool(np.array_equal(big[:800], small))})
save()

rep = dg.validate_corpus(keep["smoke"])
R["gate"] = {"smoke_corpus_ok": rep["ok"],
             "checks": {k: {"value": v["value"], "pass": v["pass"]} for k, v in rep["checks"].items()}}
save()
print("gate", R["gate"], flush=True)
print("selftest", dg.selftest(), flush=True)
