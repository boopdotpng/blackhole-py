# Reading and writing a trace

UIR is the text form of a [kernel trace](4-compiler.md). You can save a specialization, edit it, and run the compiler again without importing the Python kernel or opening a device.

```python
from tests.kernels import activate, activation_args
from tinybh.compiler.uir import parse_uir, print_uir

trace = activate.lower(*activation_args(7), to="trace")
text = print_uir(trace)
print(text)
restored = parse_uir(text)
assert print_uir(restored) == text
assert restored.lower().binary == trace.lower().binary
```

For a path-independent cache key, hash `print_uir(trace, origins=False).encode()`. This omits the `source` lines and all `@` location suffixes. Parsing the result and lowering it still produces the same binary. Keep the default `origins=True` when you want diagnostics to point back to Python source.

Here is a complete trace that adds the first `$n` faces of an L1 input. Paste the text into `parse_uir` and call `.lower()` on the result.

```text
kernel "sum_faces" grid=p150 cores=1 return_count=1
params ($n[0, 4])
inputs (%in0: L1.f32[4])
scratch ()
outputs (%out6: L1.f32[])
updates ()

%v1: Dst.f32[] = lanes() zero
loop i1 in $n carry (%v2: Dst.f32[] = %v1)
  %v3: Dst.f32[] = unpack(%in0[i1; []])
  %v4: Dst.f32[] = lanes(%v2, %v3) => x0:f32 + x1:f32
  next (%v4) -> (%v5: Dst.f32[])
pack(%v5) to=%out6
```

## Values and control flow

The header fixes the grid, worker count and argument order. A standard grid takes its SKU. A custom grid spells out `grid(cols, rows, banks, reserved, eth_mask, "sku")`. A smaller L1 budget appears as `l1_limit=`. An update pair `(2, 0)` means output 2 writes input 0. Only the first `return_count` outputs go back to Python. A kernel that only mutates inputs can have a return count of zero.

* **Tokens.** The number in `%v4` is the value ID. A declaration gives its store, dtype and tile counts. `[]` is one face. The defaults are 16 rows, a block of one face, a depth of one, unit pitch and tiled layout. `depth=None` lets placement size the ring. `valid=(1, 117)` gives the live extent of a padded buffer. Scratch declarations describe whole allocations, including their scope when allocated inside a region.
* **Views.** `%in0[i1; []]` takes one face at offset `i1`. The shape after the semicolon describes the view. `pitch=` steps between L1 faces and `row_pitch=` between rows of a DRAM transfer. `as %s0` names a view reused later.
* **Scalars.** `core.id`, `core.x`, `core.y`, parameters and loop indices are RV32 integers. Use infix arithmetic, shifts, bitwise operators and comparisons, or `select(p, t, f)`, `clamp(x, lo, hi)` and `load_l1(%ref, idx)`. Bounds are inclusive. `add[0, 6](x, i2)` records a sum whose bounds the tracer knows more precisely than the two operands alone imply. Look for this in the output of `activate` above.
* **Constants.** A lane constant is its dtype and value, `f32(0.1)`. The value is the shortest text that reads back to the same FP32, and a small fraction where that is shorter: `f32(1/127)`. A constant the author named with `bh.const(1 / 127, "inv_scale")` prints as `inv_scale`, and a `consts (inv_scale = f32(1/127))` line after `updates` gives its value.
* **Loops.** Indent the body two spaces. `carry` gives each body argument its initial value. `next` lists the values for the following trip and names the results after the loop. With zero trips the results are the initial values. Optional `scalars (...)` clauses give RV32 initial values on `loop` and simultaneous updates on `next`. For a loop opened at op 2, `state2_0` reads its first register inside the loop and `result2_0` reads it after exit. A trailing `while predicate` runs before every trip, up to the loop bound.
* **Branches.** The taken arm ends with `yield` when there is an `else`. The last arm ends with `next`, which names the joined values. An `if` with no results and no other arm ends with `next () -> ()`.

```text
if core.id < 2
  yield (%v7)
else
  next (%v8) -> (%v10: Dst.f32[])
```

## Reading an operation

| Trace kind | Text |
| --- | --- |
| COPY | `read`, `write`, `mcast`, `send`, `gather`, `exchange`, `store_l1`, `l1_copy`, `remote_read`, `barrier`, `route`, `push`, `pop`. A route names its counter, and both ends of a FIFO name the same scratch allocation. |
| UNPACK | `unpack` or `transpose`. The result store selects A, B or Dst. |
| FPU | `mma(acc, b, a)`, `mul(acc, b, a)`, `add(b, a)`, `sub(a, b)`, `widen(a)`. `b` is the SrcB token and `a` the SrcA token; `sub` is `a - b`. Omit `fidelity=` to let selection choose. |
| SFPU | `lanes(%v) silu`, `lanes(...) => expression`, `splat($n)`, `reduce`, `bcast`, `stack`, `swap_adjacent`, `rotate_pairs`, `shift_cols`, `shift_rows`, `sort_step`. A trailing `eval` pins a lane pass and `pass=` names a fusion group. |
| PACK | `pack(%v) to=%buf2 relu add=i1 != 0`. A fresh result has a declaration on the left, with any `row_major` or `depth=` setting. |

Inside a lane expression, `x0:f32` reads the first operand. Constants carry a dtype. Finite floats use round-tripping decimals, including signed zero. Infinities and NaNs use `bits(...)` to preserve the Python float bits. Calls such as `cast.f32`, `bitcast.i32`, `where.f32` and `sf.lane.i32()` give their result type. A `let` binding keeps a shared subexpression shared, which can affect instruction selection.

`sf.lane_row.i32()` and `sf.lane_col.i32()` give zero-based coordinates within each face. The row runs from 0 through the face height minus one and the column from 0 through 15. The older `sf.lane.i32()` counts elements within each group of four rows. `splat(expr)` fills every element of its declared `Dst.i32` result with one RV32 scalar expression, such as `$n - i1` or `load_l1(%in0, 0)`.

[The parser](../tinybh/compiler/uir.py) reconstructs op order, scopes and roles. An explicit `role=` overrides the usual process for an op. Optional `source` lines number the source paths from zero, so `@0:9` points to line 9 of the first file. A restored trace has its own owner. The compiler adds synchronization and chooses storage when you lower it. Printing a later stage raises `ValueError`.

Syntax errors include the line and column. Parsing assumes the same layout, bounds and worker agreement that the [DSL](3-dsl.md) requires. If you edit a trace, those assumptions are yours to check. See [bounded loops and communication](../tests/test_primitives.py) for complete examples. The [round-trip tests](../tests/test_uir.py) compare trace fields, sharing, canonical text and emitted binaries offline.
