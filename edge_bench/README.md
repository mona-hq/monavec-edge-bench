# MonaVec edge benchmark kit

Self-contained kit that runs the **same x86-built `.mvec` index** on an
aarch64 (ARM) machine and reports real measured latency/throughput, memory,
recall, and **portable determinism** (ARM top-K vs. x86 reference).

The point: MonaVec is pure Rust with zero C dependencies, so the published
aarch64 wheel installs and runs unchanged on ARM — no BLAS, no build step.

## Files

| File | Made on | Purpose |
|------|---------|---------|
| `agnews.mvec` | x86 | BruteForce 4-bit index of AG News 45K×1024 (BGE-M3, cosine) |
| `queries.npy` | x86 | 1000 query vectors |
| `ground_truth.npy` | x86 | true top-10 neighbours |
| `ref_topk.npy` | x86 | top-10 IDs produced by the x86 build (determinism reference) |
| `meta.json` | x86 | dataset / build provenance |
| `bench_edge.py` | — | runs on the target, writes `results.json` |
| `build_artifacts.py` | — | regenerates the x86 artifacts from the dataset |

## Run on a target machine (Pi / Jetson / cloud ARM)

```bash
pip install -r requirements.txt
python bench_edge.py        # writes results.json
```

Needs only `monavec` + `numpy`. No compiler, no dataset download.

## Run on a free GitHub ARM runner

A workflow at `.github/workflows/edge-bench.yml` runs this on
`ubuntu-24.04-arm`. Trigger it from the **Actions** tab
(*edge-bench (ARM)* → *Run workflow*) and download the `edge-results-arm`
artifact.

> Note: shared CI runners are virtualized, so absolute QPS is indicative.
> The determinism check and the recall match to x86 are timing-independent
> and exact. For clean absolute timings, run `bench_edge.py` on a dedicated
> ARM VM or device.

## Rebuilding the x86 artifacts

```bash
python build_artifacts.py /path/to/agnews-50k-1024-angular.hdf5
```
