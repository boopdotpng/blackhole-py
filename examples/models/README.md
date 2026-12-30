# Offline model references

Production inference specs live alongside their kernels:
- `infserver/models/qwen3_8_27b/spec.py` (next to `infserver/models/qwen3_8_27b/kernels.py`)
- `infserver/models/inkling/spec.py` (next to `infserver/models/inkling/kernels.py`)

Example workload specs live here alongside `examples/train_llama3.py` and `examples/gdn.py`:
- `examples/models/llama3.py`
- `examples/models/gdn.py`

From the repository root, run `python -m examples.models llama3`, `qwen`, `inkling`, or `gdn`.
Add `--dump` to print the traced UOps. These commands inspect the reference graph only.

The references use tinygrad `Tensor`, `nn`, and `@function`. To prove a supported kernel
or captured queue against a reference, use `bh.verify.check` as described in the
[verification guide](../../docs/tools/verify.md). Tracing a full model does not establish
equivalence to its implementation.
