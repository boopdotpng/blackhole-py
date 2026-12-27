# Ranking & predicting P150 cycles offline

Use [tinybh.sim](../tinybh/sim/) to predict P150 cycles (`predict_cycles`) or rank equivalent schedules (`simulate` / `rank`) offline from placed IR (`to="place"`), skipping assembly and device setup.

## Learned C++ cycle predictor (`BHGRAPH5`)

```python
from tests.kernels import activate, activation_args
from tinybh.sim import predict_cycles

cycles = predict_cycles(activate.lower(*activation_args(7), to="place"))
print(cycles)
```

- **Zero extra eval cost & zero PyTorch dependency at inference**: takes only the normal placed IR (`to="place"`), encodes it (including explicit `SYNC` nodes/edges, hardware instruction histograms, exact per-worker loop/guard counts, static NoC/bank/alignment geometry, and analytical `boop-docs` isolated per-op cycle priors), and runs a 3-seed geometric-mean ensemble of 267k-parameter 4-layer bidirectional GNNs in C++ ([predict.cpp](../tinybh/sim/predict.cpp)) in **~1.06 ms median** (`~20–29 ms` for a complete 10-kernel transformer layer; `0.4–0.7%` error on unseen 64-layer Qwen 3.8 27B TP=1 & TP=2 Ethernet `tok/s`).
- Weights live in [tinybh/sim/data/p150_bhgraph5.bin](../tinybh/sim/data/p150_bhgraph5.bin) (`_s2.bin`, `_s3.bin`), trained on **16,606 P150 hardware timings** (including 2,571 `VIZ=2` per-unit PMC-supervised runs and 2-card 2×400G Ethernet `exchange` collectives) across both good and pathological/bad schedules covering streaming, NoC routing, GEMM/FPU/BFP8/BFP4, 2D folded slab GEMMs, wide-K GEMV, multi-pass reductions, collectives/control-flow, serial recurrences, chunked online softmax, runtime `param`/`scalar` kernels, and isolated 1-op calibration anchors.
- Re-train, validate, collect hardware sweeps, or benchmark whole-model `tok/s` with `python3 -m tinybh.sim.{train,validate,varied,universal,calibrate,active1,active2,bench_model_tps}`.

These measurements describe the existing model and its training distribution. Validate a new schedule on hardware. The model has not been retrained for the new RV32 loops, shuffles and inter-worker transfers.

## Analytical heuristic ranker (`simulate` / `rank`)

```python
import tinybh as bh
from tinybh.sim import rank, simulate

@bh.kernel
def gamma(g, x, *, net):
  local = x.read() if net is None else x.multicast(noc=net)
  return local.pack()

x = bh.Buffer((4, 16, 16))
options = {"direct": None, "noc0": 0, "noc1": 1}
results = {name: simulate(gamma.specialize(net=net).lower(x, to="place")) for name, net in options.items()}
for tier in rank(results):
  for name in tier:
    r = results[name]
    print(name, round(r.score, 1), r.bytes_read, r.transfers[0].delivered)
```

The direct version issues 138 reads of 4 KiB. Both multicast variants read 4 KiB once and deliver 137 copies to peers. They tie for first place. Keep tied candidates together until a more specific model or a measurement separates them.

## What the score represents

Lower scores are preferable for the same problem, inputs and required precision. The score adds the largest local compute demand to the sum of transfer costs. It has no wall-time interpretation.

- Each worker gets a count of executed compute ops by kind and an estimate of work on each TRISC. The model counts selected instruction bodies including MVMUL fidelity phases and SFPU lane groups. Unpack, math and pack can overlap, so the largest role count determines local demand.
- Each DRAM copy is charged for the largest of aggregate traffic, busiest bank, busiest worker and traffic concentrated on a multicast leader line. A line is a column for NoC0 and a row for NoC1. Repeated starts in one read op incur an extra charge. Broadcast costs include one injection per leader.
- The estimated rates in bytes per cycle are 310 for reads, 345 for writes, 47.3 per bank, 61 per worker interface and 63 per link. These approximate card 1 dense transfer slopes and microbenchmarks. L1 send, gather and broadcast use endpoint volumes only.
- The model does not schedule synchronization, ring backpressure, startup, configuration drains, or contention between successive operations. Changing only ring depth can change scratch usage while leaving the score unchanged. Large loops over distinct transfer addresses can take longer because those indices are enumerated.
- Schedule validity, numerical correctness and precision remain separate checks. The estimator does not need the RISC-V image.

## Reading a result

| Field | Meaning |
|---|---|
| `bytes_read`, `bytes_written` | Total DRAM payload, including repeated reads. Multicast counts only the leader. |
| `scratch` | High-water mark in bytes above the firmware data base for compiler-allocated L1 scratch. |
| `workers[i]` | Logical worker i, with DRAM read/write bytes, op counts and local compute demand. |
| `transfers` | One record per static transfer op, summed over active workers and iterations. Match `op` to the placed op ID. |
| `calls`, `payload`, `delivered` | Logical transfer invocations, source bytes, and peer payload bytes including fan-out. Calls are counted before firmware page splitting. |
| `banks` | DRAM bytes per bank using the default P150 4 KiB XOR swizzle. Empty for L1 collectives. |
| `duplicate_bytes` | Payload for repeated identical starting addresses within that static read, including later iterations. Partial overlaps and reuse across different ops are excluded. |
| `worker_cycles` | Optional fastest, median and slowest worker intervals for the isolated transfer pattern. |

For runtime scalars, pass `simulate(p, params={"length": 128})` with all declared parameter names. Supply DRAM byte addresses by value ID, for example `bases={p.inputs[0].id: 0x20000}`. Omitted bases default to zero for each buffer, which can change bank assignments relative to a live allocation. Runtime L1 values in bounds, guards or transfer addresses and cross-card exchange are unsupported.

## Calibration limits

Worker intervals interpolate card 1 measurements for a single contiguous 4–256 KiB read or write per worker across 138 workers in logical ID order from a 32 KiB aligned base. Other patterns return `None`. These are isolated probe intervals including local overhead. They cannot be added to predict the elapsed time of a mixed kernel.

Calibration data lives in the sibling boop-docs repository under `results/noc/2026-12-26-p150-noc-card1*.jsonl.gz`. To compare the current ranker with the saved RMSNorm, GEMM and dense transfer measurements, run the following from blackhole-py.

```sh
python3 -m unittest discover -s tests -p test_sim.py
TT_GRID=p150 PYTHONPATH=. python3 ../boop-docs/probes/p150_rank.py
```
