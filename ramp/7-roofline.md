# L1 roofline tests

[tests/test_roofline.py](../tests/test_roofline.py) holds both the offline compiler checks (`TestRooflineCodegen`) and the silicon timing suite (`TestRoofline`). Run the compiler checks without a card, then add silicon timings under the device lock. Set `TT_TEST_DEVICE=1` for one card or `2` for both.

```bash
python3 -m unittest discover -s tests -p 'test_roofline.py'
flock /tmp/tt-device.lock env TT_TEST_DEVICE=2 python3 -m unittest tests.test_roofline
```

## What a pass establishes

| Label | Cases per card | Target per worker | Interpretation |
|---|---:|---|---|
| `bandwidth` | 103 | Larger of transfer time and instruction issue time | 81 graph schedules and 22 independent raw controls |
| `control` | 35 | Hand-written loops | Isolate accumulator reuse, SrcB, synchronization, Dst and SFPU work |
| `bound` | 284 | Hardware or reference cycles, plus an explicit regression limit | Includes the 256-case matrix sweep and combined pipelines |
| `peak` | 22 | `2 × M × N × K × phases / 4096` cycles per product | Matrix throughput, including overlap where math dominates pack |
| `issue` | 57 | Fixed cycles per 32 lanes × 8 groups per full face, plus matrix work for the epilogue test | SFPU loads, stores, arithmetic and dependency stalls. Some budgets come from silicon. |
| `baseline` | 47 | Measured Blackhole cycles per trip | Regression checks for pipelines without an independent bound |

The suite runs **548 timing comparisons per card**, including 57 raw controls. Each timing uses four workers with distinct L1 shards. The harness checks one DSL step, warms up once per program and takes the median of nine device timestamps. Single-target checks allow 2% in either direction. For `bound`, the lower and upper checks apply that tolerance to different values. The floor comes from the stated hardware model or raw reference. The upper limit includes measured overhead. A passing case can still have substantial room for improvement. A short run can mean missing work. Input sharding and readback happen outside the measured region. Timed kernels issue no NoC transfers.

The harness checks every returned buffer on every worker against NumPy in physical storage order. Checking one step catches mistakes hidden by convergence. Independent loads and stores peel the last iteration for readback. Only the final value is observable, so offline tests also check that the transfer stays in the loop. The round-trip workload feeds each pack back into the next iteration. L1 accumulation checks the sum over all iterations.

## Pack and unpack bandwidth

The nominal datapath is **128 B/cycle per port**. Long FP32 reads and writes on both P150 cards sustain **118.15 B/cycle**, or **92.3% of nominal**, measured in device wall-clock cycles. The reason for that difference is unresolved. The suite fixes the sustained target in source. Hand-written MOP loops bypass DSL selection, allocation and scheduling and must independently pass the same limits. They repeat just the direction under test and perform the opposite transfer once to verify the data.

Bandwidth, control and bound tests subtract the median at one quarter of the trip count from the full median. This removes launch cost, one-time conversion, final readback work and the opposite transfer. Any setup or synchronization repeated in the hot loop still counts. Peak, issue and baseline timings include startup. The printed rate counts useful L1 payload bytes per worker. Narrow packs use output bytes, BFP includes the shared exponent header and L1 accumulation counts the updated payload once.

| Path | Steady-state cycle bound |
|---|---|
| Direct read, BF16 widen, TF32 via SrcA, transpose and pitches 2–4 | Input bytes / 118.15 |
| Paired BF16, FP16 and TF32 ELWADD and ELWSUB | Total input bytes / 236.30. The banks overlap. A separate paired E4M3 MOP measured 17 cycles for two four-face inputs. |
| Paired ELWMUL | The larger of the reload above and 8 cycles per fidelity phase for four faces, plus 5 per trip. One phase hides under the reload. |
| Short direct reads | At least two cycles per UNPACR plus one shared Z reset per trip |
| Tiled pack | At least two cycles per PACR plus two for Last. A PACR reads up to four rows. E4M3 uses the 16-bit intermediate path at one cycle per PACR. |
| Row-major pack | One PACR per aligned four-face group touched per row, with the same issue and Last costs |
| BFP4 and BFP8, 1–4 faces | Raw controls measure about `2 × faces + 1.5` cycles for unpack with MOVA2D and release, `8 × faces + 3` for pack including exponent output |

For example, a one-face FP32 pack has four PACRs and takes about 10.1 cycles. A four-face pack needs at least 34 issue cycles and 4096 / 118.15 = 34.67 transfer cycles. Both raw and DSL streams take about 34.67. Constant FP32 L1 accumulation reaches the same rate at three or more faces.

Moving invariant bases and ADC setup out of the loop reduced the one-face pack from 16 to 10.1 cycles. Last clears Y and source Z. Sliced tiles may still need to restore Z, and rotating halves must select W per trip. Moving the deterministic BF16 round of a captured value before a nonempty loop reduced eight-face pack time from 291 to 66.6 cycles. A value carried by the loop still needs rounding each time. Hardware address stepping reduced a four-face BFP widen from 12 to 9.54 cycles.

## Measurements on two P150s

The numbers below are steady-state wall-clock cycles per worker. Raw controls use independent instruction streams. The timings isolate particular schedules and give a reference for further compiler work.

| Pipeline | Reference cycles | DSL cycles |
|---|---:|---:|
| PACK → UNPACK feedback, 1 FP32 face | 61 | 67 |
| Same, 4 faces | 110.5 | 117 |
| Same, 8 faces | 178 | 186.3 |
| 4×4 FP16 MVMUL + pack, K=1 | 138.7 | 165.6 |
| K=2 | 256 | 269 |
| K=4 | 512 | 525 |
| K=8 | 1024 | 1037 |
| K=16 | 2048 | 2061 |
| 2×4 FP16 product, K=4, live residual add and pack | 512 | 650 |
| Irregular 4×4 LoFi K walk, period 5 / 17 | 32 | 65.3 / 72 |

**Overlap.** A semaphore round trip costs 9 cycles in the empty RV loop. Eight-face direct unpack and pack in opposite Dst halves run concurrently in about 70 cycles. Serializing them costs 178 cycles, including synchronization and draining the engines. Rereading the pack output instead of the original input produced the same timing. This comparison did not isolate an extra L1 visibility cost. The DSL now reloads directly into the loop carry. Removing the extra SFPU copy cut the original eight-face test from 326 to 187 cycles including startup.

**Matrix.** A raw replay holds both source banks valid and touches 1–16 independent eight-row destinations. Each pass takes `max(6, destinations)` cycles. A second control streams SrcB with SrcA held fixed, measuring about 6, 8.67, 13 and 17.33 cycles for 1–4 BF16 faces. One face still hits the six-cycle accumulator limit. The DSL sweep varies both face counts from 1 to 4, heights 1, 2, 8 and 16, and phases 1–4. Four-row MVMUL requires a separate GAPOOL path and is unsupported. The model takes the larger of matrix issue time and nominal input-port time. The regression limit allows for sustained bandwidth, separate short-face UNPACRs and a measured extra cycle on some short walks. One- and two-row decode still issue eight-row products.

**SFPU.** The raw four-face controls read one Dst slice and write another. Copy takes 70 cycles, doubling 102, and broadcasting row 15 takes 74. Pairing independent operations gives 16, 24 and 17 issue slots per face plus a six-cycle loop drain. The reduction trees load eight groups, reduce even and odd groups separately, transpose and replicate the result across the output. Sum takes 154 cycles and max takes 198. The DSL reduction also includes unpack and returns a compact row, so direct comparison needs to account for those differences.

**Composition.** The suite also checks RMSNorm and softmax over 64 elements, SwiGLU, SiLU with a live input, a four-input expression, nested dynamic maps, changing FP32/FP16/BF16 accumulation and one- through three-stage feedback rings. BF16 feedback has two observed timing ranges across runs. The limits use the slower range. The five composition cases still use measured baselines. Independent optima for masked and full reductions, general broadcast and extraction, control flow, competing SFPU templates and configuration changes remain open.

## What to inspect in generated code

`TestRooflineCodegen` checks allocated Dst slots, inline Tensix instructions, RV loops and the nine words written to MOP_CFG. A timing pass alone missed repeated configuration and a missing math MOP in the original suite.

| Path | Evidence | Remaining gaps |
|---|---|---|
| Unpack and ELWADD | Direct FP32/I32/U32, dual banks, DValid release, short faces, pitches, transpose, FP16 exponent correction, BFP and TF32 | FP16 and E4M3 widen include SFPU exponent correction. Alternating BF16 and FP32 loads with FP32 and FP16 stores has a whole-pipeline baseline. |
| MVMUL | Offline and silicon sweep of 1–4 by 1–4 faces at 1, 2, 8 and 16 rows and 1–4 phases. Timings cover six Dst addresses, shared banks, mixed FP16/E4M3 and BF16/TF32 in both orders, and runtime K. | The full sweep uses BF16. Mixed formats have selected shapes. |
| K stepping | Linear Z, cyclic contexts, large cycles, strided Y/Z and BFP exponent headers on both banks | Irregular tails are timed. Switching walks mid-kernel remains open. |
| SFPU | Seven standalone macros, eight fused fast expressions, long bodies, independent maps, branch fallback and live inputs that prevent destructive macros | Competing maps with different setup, strides or dependencies can still reload templates. |
| Dst | Disjoint live accumulators, parallel copies, saved views, predicates, private eight- and sixteen-face rotation, a live-value exclusion and a unary SFPU epilogue | Rotation reserves the whole half. General epilogues with other live Dst values need separate scheduling. |
| Pack | Tiled and row-major, offsets 1–4, short rows, tails, ReLU, narrowing, BFP, PACR MOP, constant and conditional L1 accumulation, reset and reread | One-face accumulation, predicate changes and balanced math/pack still have measured baselines. |

The 4×4 negate epilogue takes 2,457 cycles against a combined 2,432-cycle issue budget. Keeping its short SFPU sequence inline preserves the matrix recording across trips.

A 4×4 LoFi product takes 32 cycles. All phases share a 31-instruction prefix. MOP alternates REPLAY with an MVMUL that increments fidelity or releases the banks. Runtime K and counts above 1023 keep an RV loop around one product MOP. A cached matrix MOP following an inline SFPU store must still wait for the store to finish.

Six eight-row destinations need six cycles per phase. The timed BF16 case uses three phases to keep the unpackers ahead. The phase tests isolate contributions of `1`, `1/32`, `1/128` and `1/4096`. Inputs restricted to zero and ±1 cannot detect a wrong fidelity increment.

Fast reciprocal and tanh use one SFPLOADMACRO directly in the MOP. Sigmoid, SiLU and GELU replay three words. Exponential macros use 19 words per face including 16 macro loads. Their timing includes a fresh unpack each trip to avoid overflow. Fast rsqrt uses ordinary SFPU instructions. Fused cases use one Dst load and store per group, with separate replay and cycle budgets in `FUSED_FAST`. Interleaving two groups lets a fused MAD issue in three cycles per group. Fused SiLU uses six instructions but costs nine cycles. Exact tanh and GELU replay 32 words and issue the last four or eight inline, reducing their images from 19,188 and 21,236 bytes to 1,076 and 1,092 bytes.

## Duplicate audit

Comparing all five assembly streams found two identical pairs in the original 131 timings. Lane truncation lowers to the FP32 → I32 → FP32 cast round trip, so only the cast timing remains. Fused fast exp used the full exp implementation. It now uses the shorter base-two polynomial and has its own budget. The original 186 timed DSL cases had distinct streams. The expanded sweep intentionally overlaps selected cases, with separate data and timing methodology. The raw controls measure matching work with independent code.

When adding a case, give `TestRoofline.profile` a numerical reference and a target independent of the compiler under test. Use `g.loop(n, carry=dict(acc=bh.zeros(shape)))` and `s.next(acc=...)` for dependent iterations. Pair a codegen check with a timing when another engine could hide a regression. Keep whole-grid and communication benchmarks such as [peak matmul](../examples/matmul_peak.py) and [GDN](../examples/gdn.py) separate.
