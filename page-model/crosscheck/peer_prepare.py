"""Run the pgvector harness's own data.prepare() for one profile, then check its gt.npy
against hnsw_cliff's brute-force top-10.

usage: python -I peer_prepare.py <peer repo root> <our harness dir> <profile> <result json>
prepare() writes <peer repo root>/data/<profile>/ (corpus.npy, probes_*.npy, gt.npy, meta.json).
"""
import json, sys, time
from pathlib import Path
import numpy as np

peer, ours, profile, result = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
sys.path.insert(0, str(peer))
from harness import data, infra  # noqa: E402  (the peer package)
sys.path.insert(0, str(ours))
from hnsw_cliff.data import brute_force_topk, pgvh_corpus, pgvh_probes  # noqa: E402

prof = infra.load_config()["profiles"][profile]
t0 = time.perf_counter()
meta = data.prepare(profile, prof)
d = data.data_dir(profile)
R = {"profile": profile, "prof": prof, "prepare_s": round(time.perf_counter() - t0, 1),
     "gate_ok": meta["gate"]["ok"] if "gate" in meta else None}
X = np.load(d / "corpus.npy", mmap_mode="r")
gt = np.load(d / "gt.npy")
q = np.load(d / "probes_uniform.npy")[: prof["n_recall_queries"]]
mine = brute_force_topk(np.asarray(X), q, k=10, metric="cosine")
same_rows = int(np.sum(np.all(mine == gt, axis=1)))
overlap = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(mine, gt)]))
R |= {"gt_queries": int(len(gt)), "gt_rows_identical": same_rows, "gt_set_overlap": overlap}
# the folder's files against our generator, so a run on either folder sees the same bytes
R["corpus_equal_ours"] = bool(np.array_equal(np.asarray(X), pgvh_corpus(prof["rows"], prof["dim"], prof["clusters"], prof["sigma"])))
for s in ("uniform", "zipf1.1"):
    R[f"probes_{s}_equal_ours"] = bool(np.array_equal(
        np.load(d / f"probes_{s}.npy"), pgvh_probes(prof["dim"], prof["clusters"], prof["sigma"], prof["n_probes"], seed=1, skew=s)))
result.write_text(json.dumps(R, indent=2, default=str))
print(json.dumps(R, default=str))
