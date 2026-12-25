# Offline model references

From the repository root, run `python -m examples.models inkling` or
`python -m examples.models gdn`. Add `--dump 1` to inspect the first function
body in Inkling or `--dump 0` for the outer graph. The counts cover unique UOps
within each scope. An outlined call can appear many times and share one body.

Inkling models a single 32-token text prompt from empty history through the
last token's unpadded logits. Its weights are logical input tensors, including
transposed projection matrices and current-tap-first convolution weights.
Packing, cache mutation during incremental decode and sampling are outside this
reference. GDN models one decode step and returns both the updated state and output.

## Checking a standalone computation

Keep a reference as Python source. Lower it once per specialization and reuse
the resulting `SpecGraph`. Both sides must use the same logical input slots.

```python
from tinybh import lower_spec, param

x, w = param(0, (32, 64)), param(1, (48, 64))
ref = lower_spec(x @ w.T)
ref.check((x[:, None, :] * w[None, :, :]).sum(-1))
ref.check((x.reshape(32, 1, 4, 16) * w.reshape(1, 48, 4, 16)).sum((2, 3)))
```

`check` accepts symbolic Tensor outputs or an indexed `SpecGraph`. A successful
return means the normalized expressions matched structurally. An unresolved
difference raises `ValueError` with `UNKNOWN`. This comparison makes no claim
about numerical error, synchronization or emitted machine code.

## Connecting the compiler

A standalone kernel needs one symbolic lift. A captured step needs the same
lift for each launch, with reads bound to the latest writes and observable
state changes included among the outputs. Compare the composed result once
per JIT specialization before compiling the command queue. A packed `Program`
alone lacks the ordered operations needed for this step. Automatic lifting
and JIT verification await that compiler interface.
