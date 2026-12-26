# On-card L1 roofline tests

Run [test_roofline.py](../tests/test_roofline.py) from the repository root. Use `TT_TEST_DEVICE=1` for one card or `2` to run every case on each of two cards.

```bash
flock /tmp/tt-device.lock env TT_TEST_DEVICE=2 python3 -m unittest discover -s tests -p 'test_roofline.py'
```

Each case uses four workers with distinct L1 shards. The harness checks a single step, compiles one timed kernel, warms it up once and measures nine launches using device timestamps. The median must be within 2% of the target in either direction. An unexpectedly short run can indicate missing work. The timed region includes kernel startup and local synchronization. Input sharding and output readback happen outside it. No kernel in this suite issues NoC transfers.

The harness reads every returned L1 buffer on every worker and compares physical storage order with a NumPy reference. Numerical tolerances are separate from timing. The single-step check catches mistakes that repeated activations can hide by converging to a fixed point. For independent loads and stores the last iteration is emitted separately to expose the result. The round-trip case feeds each packed value back into the next iteration.

## Reading the output

| Label | Target per worker | Coverage |
|---|---|---|
| `peak` | `2 × M × N × K × phases / 4096` cycles per product | MVMUL phases 1–4, full and half height, shared SrcB, contiguous and strided K walks, cycling unpacker contexts, BFP4/BFP8 K walks and overlapping PACR |
| `issue` | Fixed cycles per 32 lanes × 8 groups per face | Full-face SFPU arithmetic, comparisons, casts, fast macros, fused alternatives, row reductions and custom lanes |
| `baseline` | Measured Blackhole cycles per trip for the entire local pipeline | Unpack, ELWADD, tiled and row-major pack, L1 accumulation, short faces, control flow, broadcasts, Dst assembly, masked and multi-axis reductions, saved predicates, standalone exponentials and stochastic rounding |

The low-precision cases check the packed bytes independently in both directions. BFP4 and BFP8 inputs vary the shared exponent per row. The L1 accumulation cases use exactly representable increments, including a conditional reset of a nonzero initial value. A runtime trip count exercises both a skipped fold and an accumulating loop followed by an ordinary pack. The [GDN recurrence](../examples/gdn.py) runs separately in `TestSilicon` because it reads and writes DRAM.

The LoFi K walks require 32 cycles per 64×16 by 16×64 product. The BFP cases supply a separate exponent header per group of four faces on both operands. The overlap case alternates two distinct products and verifies the accumulated output. [Peak matmul](../examples/matmul_peak.py) measures the whole grid with DRAM traffic separately. Run it with `flock /tmp/tt-device.lock python3 -m examples.matmul_peak --device 0`.

The matrix target follows hardware throughput. Vector budgets include loads, stores and dependency stalls. Complex vector budgets and pipeline baselines were established on silicon. They detect regressions for the tested shapes and schedules. They cannot establish that a schedule is optimal or cover arbitrary compositions. Keep the targets independent of the instruction stream under test.

When adding a case, exercise a distinct lowering and supply its input, numerical reference, trip count and cycle target to `TestRoofline.profile`. Use `fold` when iterations depend on each other. Reload the original input for operations such as exponentiation that would overflow under iteration. Keep communication benchmarks separate.
