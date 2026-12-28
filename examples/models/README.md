# Offline model references

Production inference specs live alongside their kernels:
- `infserver/models/qwen3_8_27b/spec.py` (next to `infserver/models/qwen3_8_27b/kernels.py`)
- `infserver/models/inkling/spec.py` (next to `infserver/models/inkling/kernels.py`)

Example workload specs live here alongside `examples/train_llama3.py` and `examples/gdn.py`:
- `examples/models/llama3.py`
- `examples/models/gdn.py`

From the repository root, run `python -m examples.models llama3`, `qwen`, `inkling`, or `gdn`.
Add `--dump 1` to inspect the first deduplicated `@function` body or `--dump 0` for the outer graph.

Models are written in standard tinygrad `class Model` + `nn` syntax (`nn.Linear`, `nn.Embedding`,
`nn.RMSNorm`, etc.) with `@function` on repeated blocks so an N-layer model traces and lowers
each unique layer body once and keeps the outer model as an `Ops.CALL` DAG.

```python
from tinybh import dtypes
from tinybh.verify import Tensor, function, lower_model, nn, param

class Block:
  def __init__(self, d, f):
    self.norm = nn.RMSNorm(d)
    self.w1 = nn.Linear(d, f, bias=False)
    self.w2 = nn.Linear(f, d, bias=False)

  @function
  def __call__(self, x: Tensor) -> Tensor:
    return x + self.w2(self.w1(self.norm(x)).silu())

class Model:
  def __init__(self, layers=16, d=256, f=512, vocab=1024):
    self.embed = nn.Embedding(vocab, d)
    self.layers = [Block(d, f) for _ in range(layers)]
    self.norm = nn.RMSNorm(d)
    self.head = nn.Linear(d, vocab, bias=False)

  def __call__(self, tokens: Tensor) -> Tensor:
    x = self.embed(tokens)
    for layer in self.layers:
      x = layer(x)
    return self.head(self.norm(x))

tok = param(0, (32,), dtypes.i32)
ref = lower_model(Model(), tok)
ref.check(lower_model(Model(), tok))
```

`SpecGraph.check` verifies whole-model structural equivalence hierarchically: each unique
`@function` body is verified once and reused across every call site, while the outer graph checks
every layer order, residual connection, and weight-slot binding. Precision and quantization are
analyzed separately on the Blackhole DSL IR.
