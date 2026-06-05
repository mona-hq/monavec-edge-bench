"""
Build the portable edge-benchmark artifacts on an x86 reference machine.

Produces a small, self-contained kit that runs unchanged on an aarch64
(ARM) machine:

    agnews.mvec        x86-built BruteForce 4-bit index (the SAME file is
                       loaded on ARM -> tests portable determinism)
    queries.npy        float32 [Nq, dim] query vectors
    ground_truth.npy   int [Nq, K] true neighbours (from the dataset)
    ref_topk.npy       int [Nq, K] top-K IDs produced by THIS x86 build
                       (the determinism reference ARM is compared against)
    meta.json          dataset / build provenance

Run once on x86:  python build_artifacts.py /path/to/agnews-50k-1024-angular.hdf5
"""
import sys, json, time
import numpy as np
import h5py
from monavec import MonaVec

DATA = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/thecoderman/Projects/ann-benchmarks/data/agnews-50k-1024-angular.hdf5"
N_QUERIES = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
K = 10
OUT = "."

with h5py.File(DATA) as f:
    train = np.ascontiguousarray(f["train"][:], dtype=np.float32)
    test  = np.ascontiguousarray(f["test"][:N_QUERIES], dtype=np.float32)
    gt    = np.asarray(f["neighbors"][:N_QUERIES, :K], dtype=np.int64)

n, dim = train.shape
print(f"dataset: {DATA}")
print(f"train={train.shape}  queries={test.shape}  gt={gt.shape}")

# Build the canonical index on x86.
t0 = time.time()
idx = MonaVec(dim=dim, metric="cosine", bit_width=4, index_type="brute_force")
idx.add(list(range(n)), train)
build_s = time.time() - t0
idx.save(f"{OUT}/agnews.mvec")
print(f"built + saved agnews.mvec in {build_s:.1f}s")

# Reload from disk (memory-mapped) so the reference top-K is produced from the
# exact same code path ARM will use.
ref = MonaVec.load(f"{OUT}/agnews.mvec")
ref_topk = np.empty((len(test), K), dtype=np.int64)
for i in range(len(test)):
    res = ref.search(test[i], K)
    ref_topk[i] = [r["id"] for r in res]

# x86 recall, as a sanity baseline (should match the paper's 0.960).
hits = sum(len(set(ref_topk[i]) & set(gt[i].tolist())) for i in range(len(test)))
x86_recall = hits / (len(test) * K)
print(f"x86 Recall@{K} = {x86_recall:.4f}  (paper baseline ~0.960)")

np.save(f"{OUT}/queries.npy", test)
np.save(f"{OUT}/ground_truth.npy", gt)
np.save(f"{OUT}/ref_topk.npy", ref_topk)

meta = {
    "dataset": "agnews-50k-1024-angular",
    "n_vectors": int(n),
    "dim": int(dim),
    "n_queries": int(len(test)),
    "k": K,
    "metric": "cosine",
    "bit_width": 4,
    "index_type": "brute_force",
    "x86_recall": round(x86_recall, 4),
    "x86_build_seconds": round(build_s, 2),
}
with open(f"{OUT}/meta.json", "w") as fh:
    json.dump(meta, fh, indent=2)
print("wrote queries.npy ground_truth.npy ref_topk.npy meta.json")
print(json.dumps(meta, indent=2))
