# Cycle Simulator (`bh.sim`)

`tinybh.sim` runs a trained GNN over a kernel's Stage-3 (`place`) IR to predict P150 Blackhole device cycles offline. The encoder uses BHGRAPH8 with weights at `tinybh/sim/data/p150_bhgraph8.bin`.

Most users call `kernel.cycles(*specs, params=...)`, `queue.cycles()`, or `model.decode.cycles()` directly.

## Predictor API

::: tinybh.sim.predict.predict_cycles
::: tinybh.sim.predict.default_predictor
::: tinybh.sim.predict.Predictor
::: tinybh.sim.predict.EnsemblePredictor

## IR Graph Encoder

::: tinybh.sim.graph.encode
