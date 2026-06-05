"""
MonaVec edge benchmark — runs on the target (ARM) machine.

Loads the x86-built agnews.mvec UNCHANGED and reports, into results.json:

  * latency / QPS        real measured search throughput on this CPU
  * peak RSS             resident memory of the process (stdlib, no psutil)
  * Recall@10            vs. dataset ground truth (must match x86 ~0.960)
  * determinism          fraction of queries whose top-K IDs are identical
                         to the x86 reference (portable-determinism claim)
  * machine              arch / platform / CPU model for honest labelling

Run on the target:   python bench_edge.py
Needs only:          monavec, numpy   (see requirements.txt)
"""
import json, time, platform, resource, sys
import numpy as np
from monavec import MonaVec

K = 10
PASSES = 5  # best-of-N to reduce shared-runner timing noise

mvec        = MonaVec.load("agnews.mvec")
queries     = np.load("queries.npy")
ground_truth = np.load("ground_truth.npy")
ref_topk    = np.load("ref_topk.npy")
meta        = json.load(open("meta.json"))

nq = len(queries)
print(f"loaded agnews.mvec  n={mvec.n_vectors}  dim={mvec.dim}  queries={nq}")

# ---- warmup ----
for i in range(min(20, nq)):
    mvec.search(queries[i], K)

# ---- timing: best-of-PASSES over the full query set ----
best_total = float("inf")
arm_topk = np.empty((nq, K), dtype=np.int64)
for p in range(PASSES):
    t0 = time.perf_counter()
    preds = [mvec.search(queries[i], K) for i in range(nq)]
    dt = time.perf_counter() - t0
    if dt < best_total:
        best_total = dt
        for i in range(nq):
            arm_topk[i] = [r["id"] for r in preds[i]]

qps = nq / best_total
latency_ms = best_total / nq * 1000.0

# ---- recall vs ground truth ----
hits = sum(len(set(arm_topk[i].tolist()) & set(ground_truth[i].tolist()))
           for i in range(nq))
recall = hits / (nq * K)

# ---- determinism vs x86 reference ----
exact_order = int(np.sum(np.all(arm_topk == ref_topk, axis=1)))
same_set = sum(set(arm_topk[i].tolist()) == set(ref_topk[i].tolist())
               for i in range(nq))

# ---- peak RSS (Linux: ru_maxrss in KB) ----
peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

results = {
    "machine": {
        "arch": platform.machine(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "python": platform.python_version(),
    },
    "dataset": meta["dataset"],
    "n_vectors": meta["n_vectors"],
    "dim": meta["dim"],
    "n_queries": nq,
    "k": K,
    "index": "BruteForce 4-bit",
    "latency_ms_per_query": round(latency_ms, 3),
    "qps": round(qps, 1),
    "passes": PASSES,
    "recall_at_10": round(recall, 4),
    "x86_recall_at_10": meta["x86_recall"],
    "determinism_exact_order_pct": round(100.0 * exact_order / nq, 2),
    "determinism_same_set_pct": round(100.0 * same_set / nq, 2),
    "peak_rss_mb": round(peak_rss_mb, 1),
}

with open("results.json", "w") as fh:
    json.dump(results, fh, indent=2)

print(json.dumps(results, indent=2))
print("\nwrote results.json")

# Loud determinism verdict.
if exact_order == nq:
    print(f"DETERMINISM: PASS — all {nq} queries bit-identical top-K to x86.")
else:
    print(f"DETERMINISM: top-K order matches x86 on {exact_order}/{nq} "
          f"(set-match {same_set}/{nq}).")
