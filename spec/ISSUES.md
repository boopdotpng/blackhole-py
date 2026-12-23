# Blackhole IR review

Working-tree observations from 2026-12-22. All probes stop at offline compilation.
The PDF specifies intended semantics. Treat the following paths as open until the
lowered program or a deliberate rejection has been checked.

## Reproduced discrepancies

| Case | Observation | Proposed change and acceptance test |
|---|---|---|
| Pool | `gmpool` sets `Mvmul.pool`. The emitted matrix word is `MVMUL` in [emit.py](../tinybh/kernel/emit.py). | Split the reduction kind from the phase plan. Emit `GMPOOL` with its full four-row write footprint or reject. With a face of ones, unit scales and empty Dst, require 1 per column. A dot product gives 16. |
| Source bank | `D(B(copy(x)))` emits `MOVA2D` and releases B. The integer-source branch of `_emit_trisc_stmt` assumes A. | Select on both endpoints. Check source, destination, broadcast and release in the decoded stream. Test B alone, distinct A/B contents and the B-to-A path. |
| Row mask | `mask=(1,16)` and `mask=(16,16)` on a full F32 face produce identical program images. `_emit_pack` reads columns but ignores `Pack.rows`. | Honor the row mask or reject it. With input ones and zero fill, require sums of 16 and 256. Reject out-of-domain extents. |

### Offline reproduction

Run in the project Python environment from the repository root. The first two probes inspect the selected words before stream compression. The third compares final images.

```python
from tinybh import A, B, D, BF16, ArgSpec, copy, empty, gmpool, kernel, pack
from tinybh.kernel.emit import TileEmitter
from tinybh.kernel.tensix import TxWord
from unittest.mock import patch

face, row = (1, 16, 16), (1, 1, 16)
bf, vec = ArgSpec(face, BF16), ArgSpec(row, BF16)

@kernel(cores=1)
def pool(a, b, y):
    acc = gmpool(empty(row), A(copy(a)), B(copy(b)))
    copy(pack(acc), y)

@kernel(cores=1)
def move(b, y):
    copy(pack(D(B(copy(b)))), y)

@kernel(cores=1)
def edge(x, y, *, r):
    copy(pack(D(copy(x)), mask=(r, 16)), y)

original = TileEmitter._emit_trisc_stmt
def observe(self, op, *args):
    result = original(self, op, *args)
    if type(op).__name__ in ("Mvmul", "Mov"):
        print(type(op).__name__, [x.word for x in result[1] if isinstance(x, TxWord)])
    return result

with patch.object(TileEmitter, "_emit_trisc_stmt", observe):
    pool.compile(bf, vec, ArgSpec(row))
    move.compile(bf, bf)

def image(rows):
    return edge.compile(ArgSpec(face), ArgSpec(face), r=rows).image

print("identical row masks", image(1) == image(16))
```

## Refinements before the Lean rewrite

| Area | Proposed invariant | Regression |
|---|---|---|
| Effect coverage | Give each legal operation mode a typed payload, a footprint and an explicit lowering status. Missing cases fail before emission. Include `Transpose`, `Release`, matrix broadcast, stochastic rounding and BFP pack. | Enumerate the mode table. Require either a matching decoded operation or a diagnostic. |
| Writes and aliases | Distinguish a preserved prior version from an actual value read. Carry the guard, owner, view traversal, codec and logical live domain. Include aliased parameters in the binding. | A zero-trip loop preserves state but cannot initialize fresh output. A gather into a duplicated slice fails. |
| Lanes and macros | Separate the claimed expression from the observed register, Dst, flag and RNG transitions. Preserve raw words and decode them independently. | Mutate a template, register, delayed store or branch predicate while keeping the claim fixed. |
| Numeric semantics | Keep an ordered record of phase IDs, rounding, accumulator width, hidden state and pack order beside the ideal term. | Reorder the same 16 summands across the two alignment groups. The real sum is invariant. The error proof must be recomputed. |
| Progress | [verify_sync](../tinybh/kernel/sync.py) caps simulated trip counts at `max_lag + 2`. Supply a completeness proof or a parametric invariant for every reachable prefix, including coalesced semaphores and peer waits. | Check zero trips, more than 15 posts, tail groups and a cycle spanning two collectives. |
| Export | [lean/check.py](../lean/check.py) currently stops importing `SRCA` from `tinybh`. Bank projection also needs the new transitions. Existing proofs cover the exported abstraction. | In the later rewrite, mutate a K tile and a prepared row while preserving all output addresses. Require both mutations to fail the value proof. |

## First proof target

Freeze prepared Inkling QKV rows, decoded weights and the output mask. Check the
269- and 271-block variants with the same index witness. Accept a different legal
worker partition. Reject duplicate stores, a wrong row threshold and a dropped K
face. Report the three-phase omission bound separately from lane alignment,
Dst accumulation and conversion. Extend across preparation only after these
obligations compose.
