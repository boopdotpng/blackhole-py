# Inkling 2 Mini kernel profile (p150a, bfp4 experts)

Server config profiled: `python -m engine` defaults: 32 slots, 128k max context, 512-token prefill chunks, bfp4 routed
experts, full-attention KV pool = all free DRAM (164,640 tokens). AICLK 1350 MHz. TP2 = two p150a over TT-Link
(`--tp2`), same grid.

Every kernel was measured two ways:

1. **In place**: the whole step graph replayed with CP timestamps around every launch (`graph(profile=True)`), 5 reps.
   These are the times quoted below.
2. **Alone, with hardware counters**: the same launch list replayed one launch at a time (`tinybh.counters.step_graph`),
   reading after each launch:
   - Tensix perf counters on every participating worker: FPU / SFPU busy, unpacker / packer busy, per-thread stalls and
     wait reasons (semaphore, SrcA/B valid, ...), L1 port activity. The worker firmware starts the counters when a launch
     reaches the core and stops them when the core's five RISCs finish (`TINYBH_PERF_COUNTERS=1` firmware build), so
     the windows are exactly each core's share of the kernel.
   - NoC NIU counters on every worker and on all 24 DRAM NoC ports: bytes the kernel actually pulled from / pushed to
     DRAM, and bytes moved core-to-core.

   Each kernel's isolated time matched its in-graph time to within 1%, so these counters represent the real run.
   (Kernels already run strictly back to back; nothing overlaps across launches.)

Context is real text, not garbage KV: slot 0 prefills 131k tokens of docs/source from the sibling repos, and decode at
batch B × context C uses B slots each holding a *distinct* real document of ≥ C tokens (B × C ≤ the KV pool, like the
server). This matters: with all rows sharing one context, routing collapsed to ~33 experts per layer at B=32 and
decode looked 20% faster than it is. With distinct documents a B=32 step touches 70–89 of 128 experts per layer.

Definitions used in the tables:

- **DRAM GB/s**: measured DRAM bytes (read + write, at the DRAM ports) / in-graph time. p150a peak is 512 GB/s; the best
  any kernel reaches is 493 GB/s (`lm_head`), so **480 GB/s is used as the practical roofline**.
- **ideal MB**: the bytes the kernel must move at minimum: its weights once (MoE: only the experts the batch touches,
  estimated from top-8 of 128), its attention KV once. `dup-fetch ×N` = measured DRAM reads / ideal.
- **FPU / SFPU / unpack**: busy cycles / the cores' own active cycles. **active** = Σ core active cycles /
  (workers × kernel cycles): low means most cores sit idle while a few finish (load imbalance or a serial tail).
- Verdicts: `DRAM-bound` ≥ 70% of 480 GB/s; `FPU-bound` / `SFPU-bound` ≥ 50% busy; `imbalanced` < 60% active;
  `latency/sync-bound` = none of those (little data, little math: the time is grid barriers, all-reduces,
  semaphore ping-pong and pipeline fill/drain).

Raw data: `prof/tp1/*.json` (and `prof/tp2/`), full per-config tables in `prof/tp1_tables.md` and `prof/tp2_tables.md`. Reproduce:

```sh
python examples/inkling_profile.py --out prof/tp1                      # ~35 min, sets TINYBH_PERF_COUNTERS=1 itself
python examples/inkling_profile.py --tp2 1 --max-tokens 164640 --out prof/tp2
python examples/inkling_profile_report.py prof/tp1 > prof/tp1_tables.md   # same for prof/tp2
```

---

## Measured optimization results

The following matched runs compare revision `b79c3bc` with the optimized kernels in `2c94507`. Each entry is the mean of five whole-graph replays in milliseconds, using rank 0 device timestamps. Both versions use BF16 projections and head, the same mixed BFP4/BFP8 experts, real document prefixes and 32 available slots. The single-card run used an 8192-token context allocation and profiled at 512 and 4096. The two-card run used a 2048-token allocation and profiled at 512. Compare each configuration with its own baseline because the two sweeps fill different documents.

| Workload | One card before | One card after | Two cards before | Two cards after |
|---|---:|---:|---:|---:|
| First 512 prefill tokens, without head | 327.47 | 269.87 | 272.30 | 226.28 |
| First 512 prefill tokens, with head | 329.50 | 271.76 | 273.39 | 227.26 |
| 512 prefill tokens starting at 3584, without head | 362.70 | 304.79 | — | — |
| Decode B1 at context 512 | 18.36 | 18.06 | 13.43 | 13.33 |
| Decode B5 at context 512 | 37.53 | 29.60 | 28.45 | 21.56 |
| Decode B8 at context 512 | 44.70 | 35.36 | 34.35 | 25.93 |
| Decode B16 at context 512 | 61.80 | 50.73 | 43.56 | 34.12 |
| Decode B32 at context 512 | 82.77 | 74.69 | 58.19 | 50.23 |
| Decode B32 at context 4096 | 109.94 | 100.99 | — | — |

- **D1, D2 and T4.** Decode specializes 4, 8, 16 and 32 live rows. W13 receives normalized activations in L1. Streamed W2 broadcasts one expert per slot and acknowledges slot reuse once per expert.
- **D3 and D6.** KV, O and W2 batch their convolution-history transfers. At larger decode widths the four workers for each KV head append their own normalized tiles. The single-card B32 KV kernel total fell from 5.70 to 3.76 ms.
- **D5, P2 and P3.** Two-source message mixes evaluate query coefficients together. Prefill Q/K/V/O projections multicast contiguous activation panels and K/V workers fetch the K slice they compute. On the first chunk the four projection kernels together fell from 88.56 to about 52 ms, and message mixing fell from 12.37 to 5.04 ms. DRAM-port counters put K and V reads at about 22 MB per call, down from 35 MB in the original profile. Q and O still read about 148 MB and 64 MB per call respectively.
- **D7, P4 and P5.** The vocabulary projection selects greedy candidates in L1 while making logits available to callers. Prefill top-8 processes four rows per worker, W2 sends compact BF16 outputs to their scatter workers, and expert projections specialize the common two-panel bucket.
- **ELWMUL.** The compiler traverses both BF16 inputs at four fidelity phases and produces FP32 products. On one core, 128 repetitions over a full tile took 14.2 µs with ELWMUL and 24.2 µs with the SFPU, including unpack and pack. All 1024 FP32 values matched. Decode uses this path for BF16 tap products and head scaling.

The one-card and two-card implementations each reproduced their original full softcapped logits exactly on three prefills (including a 550-token multi-chunk prompt) and eight decode widths spanning 1–32. Greedy tokens attained the maximum logit on every checked row. Five independent chat prompts generated coherent continuations on each configuration, with a 128-token generation cap. On card 0 the 256- and 1024-token chunk settings also reproduced the 512-token-chunk reference logits exactly for the 550-token prompt. All 77 hardware-enabled repository tests passed.

In a separate counter sweep with 512 tokens of corpus fill, B1 decode moved 6.14 GB in 18.05 ms (340 GB/s). The fused LM head reached 496 GB/s, about 97% of the 512 GB/s pin bandwidth. B32 moved 26.23 GB in 80.20 ms (327 GB/s), with W13 at 426 GB/s and W2 at 284 GB/s. Expert choices vary with the corpus fill. First-chunk prefill moved 52.05 GB in 269.87 ms (193 GB/s).

### Short-context model FLOP utilization

For these single-card runs, useful matrix throughput was approximately 17.1 TFLOP/s for the first prefill chunk, 4.32 TFLOP/s for B32 decode and 0.56 TFLOP/s for B1 decode. Counting multiply-add as two FLOPs, the estimate includes projections, routed experts, recurrent gates and causal attention. It excludes tile padding, elementwise work and the head on non-final prefill chunks.

At 138 workers and 1.35 GHz the one-phase matrix ceiling is 763 TFLOP/s. Weighting useful matrix FLOPs by their fidelity cost (four phases for BF16, two for BFP8, one for BFP4) gives estimated MFU of **4.5% prefill, 1.26% B32 decode and 0.16% B1 decode**. The 48 layer passes include 44 BFP4 and four BFP8 expert projections per expert matrix. A BF16 head over 200058 vocabulary entries and 2304 channels streams at least 921.9 MB. At 512 GB/s that one operation costs at least 1.80 ms, bounding the entire B1 step at about 5.6 useful TFLOP/s even if all other work were free.

## Headline numbers (single card)

Decode step (ms) / tokens per second, by context (rows) and batch (columns):

| ctx \ batch | 1 | 2 | 4 | 5 | 8 | 16 | 24 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 18.3 / 55 | 21.6 / 92 | 27.4 / 146 | 38.7 / 129 | 45.9 / 174 | 62.3 / 257 | 73.4 / 327 | 83.0 / 386 |
| 2048 | 18.8 / 53 | 22.8 / 88 | 28.5 / 141 | 39.1 / 128 | 48.4 / 165 | 66.5 / 241 | 81.0 / 296 | 94.2 / 340 |
| 4096 | 18.9 / 53 | 23.3 / 86 | 30.7 / 130 | 44.1 / 113 | 52.7 / 152 | 75.5 / 212 | 94.0 / 255 | 109.8 / 291 |
| 8192 | 19.2 / 52 | 23.7 / 84 | 31.5 / 127 | 43.4 / 115 | 55.8 / 143 | 81.2 / 197 | — | — |
| 16384 | 19.8 / 50 | 24.0 / 83 | 33.2 / 120 | 45.6 / 110 | 59.1 / 135 | — | — | — |
| 32768 | 21.0 / 48 | 26.9 / 74 | 38.8 / 103 | 52.6 / 95 | — | — | — | — |
| 65536 | 23.4 / 43 | 31.2 / 64 | — | — | — | — | — | — |
| 131072 | 28.2 / 35 | — | — | — | — | — | — | — |

(— = B × C exceeds the 164k-token KV pool, which the server can't schedule either.)

Prefill, one 512-token chunk (non-final, no LM head; the head adds ~2–3 ms):

| chunk start | 0 | 2k | 8k | 16k | 32k | 64k | 130k |
|---|---:|---:|---:|---:|---:|---:|---:|
| ms / chunk | 327 | 355 | 370 | 401 | 450 | 544 | 740 |
| tok/s | 1564 | 1443 | 1383 | 1276 | 1137 | 941 | 692 |

How far from the DRAM roofline (measured bytes / 480 GB/s):

| config | step | DRAM bytes | roofline | % of roofline achieved |
|---|---:|---:|---:|---:|
| decode B=1, 512 | 18.3 ms | 6.2 GB | 12.8 ms | 70% |
| decode B=1, 131k | 28.2 ms | 10.6 GB | 22.0 ms | 78% |
| decode B=32, 4k | 109.8 ms | 34.4 GB | 71.8 ms | 65% |
| decode B=5, 4k | 44.1 ms | 13.6 GB | 28.3 ms | 64% |
| prefill chunk @0 | 327 ms | 56.6 GB | 118 ms (and only 21 GB of that is needed) | 36% |
| prefill chunk @130k | 740 ms | 85.2 GB | 178 ms | 24% |

Decode is close to bandwidth-bound and the losses are specific kernels. Prefill is far from it: a few kernels re-read
the same weights or KV many times, and several are SFPU-bound or run on half the chip.

---

## Ranked findings

Savings are estimates at the stated config. "→ X" is the kernel at ~480 GB/s on its *ideal* bytes or its
clean-path rate, not a promise.

### Decode

#### D1. `moe_w2_conv_res` streams at half bandwidth on the 32-row path: DRAM-feed/pacing bound (≈12 ms of 110 at B=32)

| | B=4 (4-row graph, `resident_act`) | B=5 (32-row graph) | B=32, 4k |
|---|---:|---:|---:|
| µs / call | 99 | 220 | 583 |
| DRAM MB / call | 43 | 55 | 137 |
| DRAM GB/s | **437** | **247** | **236** |
| math thread waiting for SrcA/SrcB valid | 83% | 85% | 85% |

`k_moe_w13` moves 2× the bytes at 425 GB/s on the same batches, and `moe_w2_conv_res` itself reaches 390–437 GB/s on
the ≤4-row path. The FPU is idle 96% of the time, and the math thread spends 85% of its cycles waiting for the
unpacker, which is waiting for data. On the 32-row path the kernel feeds activations through the 2-leader
multicast ring: every K-step, a leader DMA-reads one `group` of act tiles, multicasts it to 80 (or 58) cores, and
collects a NoC1 credit from each before reusing a slot (`adepth=8`). The weight stream per core is small requests
(~1.5 KB/request vs 2.4 KB for W13), gated by that lockstep. So the kernel is not DRAM-bound and not compute-bound: the
activation ring paces 138 cores in lockstep and the weight prefetch never fills the DRAM pipe.

Fix direction: make 32-row activations resident like the 4-row path (one expert's act is 36 tiles × 2 KiB = 72 KiB;
double-buffer per expert instead of per K-step), or deepen `adepth`/`depth` and batch credits. At W13's rate this
kernel would be ~320 µs instead of 583 µs at B=32: **~12.6 ms/step (11%) at B=32/4k, ~5.8 ms at B=5.**

#### D2. The batch 4 → 5 cliff: +11–13 ms when the 4-row graph switches to the 32-row graph

B=5 is slower in absolute terms than B=4 at every context (27.4 → 38.7 ms at 512; 30.7 → 44.1 ms at 4k), i.e.
throughput *drops* from 146 to 129 tok/s. Per kernel at 4k, the delta is: `moe_w2_conv_res` +5.8 ms (D1),
`k_moe_w13` +3.0 ms (partly real: 28 → 36 experts), the mix/router family +2.5 ms, `attn_fused` +0.6, `kv_conv_hn`
+0.4. The mix kernels do SFPU work per tile row, not per live row: `mix_msg` goes 33 → 106 µs for one extra row,
`mlp_mix_router` 37 → 61 µs.

Fix direction: D1, plus intermediate tile-row variants (8 / 16) or making the 32-row mix/router kernels loop only over
live rows (the table already carries the live-row count). Batches 5–16 are where a busy server spends a lot of
its time.

#### D3. `kv_conv_hn` is badly load-imbalanced and grows with batch on fixed weights (≈4.3 ms at B=32)

Same 10 MB of K/V weights at every batch, but 31 µs at B=1 → 119 µs at B=32. At B=32 the per-core active cycles are
min 30k / mean 69k / max 159k: **43% active**. The row-dependent epilogue (4-tap conv, headnorm, KV-cache append) is
concentrated on a few cores per head while the rest wait. DRAM rate is 94 GB/s. Spreading the per-row epilogue over the idle cores (or doing headnorm
row-parallel) should bring it near its B=1 time: ~4 ms/step at B=32, ~2 ms at B=16.

#### D4. `attn_fused` is DRAM-bound on KV, with no duplicate reads, but its splits are uneven

KV bytes read = 1.0–1.1× the ideal (each KV head's blocks once per row), so GQA sharing works. Long context / big
batch run at 390–417 GB/s (B=1 at 131k: 227 µs/call, 39% of the step; B=32 at 4k: 579 µs/call, 25% of the step).
Remaining loss is balance: at B=32 core active cycles are min 119k / mean 488k / max 780k (62% active). At short
context it's latency: B=1 at 512 is 22 µs/call with 20% active (most cores get one or zero KV blocks and wait on the
binary-tree reduction). Balancing the split work units could take B=32/4k from 390 to ~470 GB/s (~4.5 ms/step) and
the 131k B=1 case ~1.5 ms/step.

#### D5. The 72-core mix / router family is latency-bound: 20% of B=1 decode

`mix_fused`, `attn_mix_gate`, `mlp_mix_router` and `mix_msg` run on an 8×9 = 72-core grid and move ≤ 10 MB each. They
spend their time in grid all-reduces and semaphore waits (unpack thread waiting on semaphores 36–84%, SFPU busy 6–56%).
At B=1 this family is **3.6 ms of 18.3 ms**, more than the 1.9 ms `lm_head`. At B=32 it's 7.2 ms (mostly SFPU work
that scales with tile rows). This is the main reason B=1 sits at 70% of roofline rather than 90%.

These are *the* "could be fused" kernels in decode, in the sense that each has its own fixed barrier latency. The
DRAM round trip itself is cheap (the normalized activations are ≤ 0.6 MB). The pairs are `mix_fused`/`attn_mix_gate` →
`q_headnorm`/`kv_conv_hn` (normed rows written, then re-read by all 138 cores), and `mlp_mix_router` → `k_moe_w13`
(already passes the plan through L1; only `normed` goes through DRAM). Fusing the norm into the projection's
prologue, or running these on all 138 cores to shorten the reduction tree, is worth ~1.5–2.5 ms at B=1.

#### D6. `o_conv_res` uses only 80 of 138 cores

`wo_w` rounds N/32 = 72 output tiles up to 80 workers with no K-split, so 58 cores sit out and per-core DRAM pull
limits it to 385 GB/s at B=1 and **187 GB/s at B=32** (87 µs/call; math thread 71% waiting for SrcA; the conv epilogue
also scales with rows). Using `ksplit=2` across the full grid as `k_mm` does: ~0.4 ms at B=1, ~2.3 ms at B=32.

#### D7. `lm_head` → `k_argmax` is an unfused round trip with a scalar tail (1.3 ms at B=32)

`lm_head` writes 32 × 200k bf16 logits (12.8 MB) to DRAM; `k_argmax` reads them back and scans them with a scalar
RISC loop (32 rows × 32 columns × ~49 tiles per core, `sld16` + compare per element; zero Tensix activity). It scales
with live rows: 0.09 ms at B=1 → 1.30 ms at B=32 (10 GB/s). Doing the per-tile row max in `lm_head`'s epilogue
(SFPU max, or just keeping each core's 32-row best in L1) removes both the 12.8 MB round trip and the scalar scan:
**~1.2 ms/step at B=32.**

#### D8. `lm_head` reads 924 MB of bf16 weights every step (1.9 ms; 10% of B=1 decode)

The kernel itself is at the roofline (493 GB/s). The cost is the format: the unembedding is bf16 while everything
else is bfp8/bfp4. A bfp8 head would save ~0.95 ms/step (5% of B=1 throughput) for a quality check on logits.

#### D9. Already good: `q_headnorm` (409–431 GB/s), `k_moe_w13` (399–450 GB/s), `lm_head` (493 GB/s)

These are DRAM-bound at their ideal bytes. B=1 MoE reads 25.8 MB/layer against 26.0 MB ideal for 8 experts, and the
plan dedups experts across rows correctly at every batch.

### Prefill (512-token chunks)

Where a chunk's time goes:

| chunk start | mix family (72 cores) | MoE routing plumbing | MoE experts | attention | q/k/v/o projections |
|---|---:|---:|---:|---:|---:|
| 0 (327 ms) | 79.6 ms (24%) | 45.3 (14%) | 97.9 (30%) | 15.6 (5%) | 88.5 (27%) |
| 32k (450 ms) | 79.6 (18%) | 45.4 (10%) | 100.2 (22%) | 134.8 (30%) | 89.8 (20%) |
| 130k (740 ms) | 79.6 (11%) | 45.6 (6%) | 97.5 (13%) | 427.1 (58%) | 89.8 (12%) |

#### P1. Long-context full attention is SFPU-bound and re-reads KV 6× (394 ms of a 740 ms chunk at 130k)

`pf:attn_f` (8 full-attention layer-passes) grows linearly with position: 2.6 ms per chunk at start 0, 102 ms at 32k,
**394 ms at 130k (49 ms/call)**. Counters at 130k: SFPU busy 65% of active cycles, FPU 11%, DRAM at only 67 GB/s, and
**3.28 GB read per call against 0.54 GB of KV**. KV is shared by multicast only within a worker column, so each column
that holds query panels of a given KV head streams that head's KV again (~6× overall). It's compute-bound on the SFPU
first: SFPU busy cycles (exp/softmax) are ~6× the FPU's (QK and PV matmuls). Fix order: (1) a cheaper exp on the
SFPU (fewer SFPU instructions per element; exp2 with the log2e scale folded into Q), so the FPU, not the SFPU,
sets the pace; (2) once it stops being SFPU-bound, more query panels per KV pass to cut the 6× re-read. This is the
single biggest lever on long-prompt TTFT: prefill throughput falls from 1564 to 692 tok/s across 0 → 130k almost
entirely because of this kernel. The sliding-window version `pf:attn_s` has the same shape (14× KV re-read, SFPU
52%) at a constant 33 ms/chunk once past the window.

#### P2. Q/K/V/O projections re-read their inputs from DRAM 4.8–7.4× per chunk (88 ms/chunk; 10.9 GB of excess reads)

| kernel | DRAM MB/call | weights MB | measured / weights | µs/call | GB/s | FPU |
|---|---:|---:|---:|---:|---:|---:|
| `pf:q_headnorm` | 155 | 30.2 | 5.1× | 605 | 256 | 19% |
| `pf:k_conv_hn` | 36 | 4.9 | 7.4× | 402 | 89 | 5% |
| `pf:v_conv_hn` | 36 | 4.9 | 7.4× | 391 | 92 | 5% |
| `pf:o_conv_res` | 69 | 14.4 | 4.8× | 447 | 155 | 17% |

From the source of `k_q_headnorm_p`: weights are reused across `pb=8` panels in Dst, so with 16 panels they're streamed
2× (by design). The larger part is the *activations*: the `mcast_ring` makes each of the 14 column leaders read the
chunk's activation tiles from DRAM itself, once per output unit (`max_u`=2 for Q), so the 2.4 MB of activations
comes out of DRAM ~28×: 2 × 30 MB of weights + ~65 MB of activations + outputs ≈ the measured 155 MB. The K/V/O
kernels have the same structure (K/V add `ksplit=3` on 100 workers).

Fix direction: load the chunk's activations from DRAM once and spread them core-to-core over the NoC (one reader,
then a multicast across rows *and* columns, or a column-leader → row multicast tree), and use `pb=16` so weights
stream once. The projections would then be FPU/weight-stream bound: `pf:q_headnorm` ~150–250 µs instead of 605.
Separately, `pf:k_conv_hn` and `pf:v_conv_hn` are two launches where decode uses one fused `kv_conv_hn`; fusing
them halves the fill/drain. **Estimated 45–60 ms per chunk (15–18% of a short-context chunk).**

#### P3. The prefill mix / router family runs SFPU-bound on 72 of 138 cores (80 ms/chunk, 24% at start 0)

`pf:mix_msg` (1.55 ms/call, SFPU 61%), `pf:mix_nq3` (SFPU 56%), `pf:attn_mix_gate` (1.0–1.4 ms/call),
`pf:mlp_router` (0.54–0.78 ms/call) all run on the 8×9 grid. They're compute-bound on the SFPU (block-mix softmax and
RMS statistics per token) with half the chip idle, and their unpack threads wait on semaphores 45–91% of the time,
which looks like the all-reduce across the 72-core grid. Moving them to the full 138-core grid is ~1.9× on the SFPU
part: **~35 ms/chunk**.

#### P4. MoE routing plumbing is four unfused launches with two avoidable DRAM round trips (45 ms/chunk, 14%)

Per layer: `pf:moe_topk` 95 µs → `pf:moe_plan` 103 µs (≤ 8 cores, ~0 bytes: pure latency) → `pf:moe_gather` 273 µs
(copies 49 MB: the routed rows into `x_exp`) → W13 → W2 (writes `out_exp`) → `pf:moe_scatter` 478 µs (72 cores; unpack
waiting on SrcA 90%). `x_exp` exists only so W13 can read rows contiguously, and `out_exp` only so scatter can
re-read them. Gathering rows by index inside W13's activation load (DMA by token list; W13 already multicasts each
expert's panels down a column) and scatter-adding inside W2's epilogue removes both round trips and two launches.
Topk + plan could fold into the router (as decode already does in `mlp_mix_router`). **~30–40 ms/chunk.**

#### P5. Prefill MoE expert kernels are fine on bytes, mixed on time

`pf:moe_w13:bfp4_b` reads 406 MB against 388 MB ideal (all 128 experts are hit; 1.05×, no duplication) at 312 GB/s;
`pf:moe_w2` 337 GB/s. FPU 17–20%, SFPU 21% (SwiGLU), 68% active: 128 experts over 14 columns is 9–10 experts
per column, with uneven token counts per expert, so some columns finish early. Worth ~15 ms/chunk with better expert
→ column balancing (e.g. greedy by token count) and the SwiGLU tail overlapped with the next expert's weight
stream.

---

## How the three questions map onto the kernels

| question | kernels (where) | evidence |
|---|---|---|
| **Not fused: an extra launch / DRAM round trip that could merge with a neighbor** | `lm_head`→`k_argmax` (D7); prefill `moe_topk`→`moe_plan`→`moe_gather`→W13, W2→`moe_scatter` (P4); prefill `k_conv_hn`+`v_conv_hn` (P2); decode mix kernels → projections (D5) | 12.8 MB logits / 49 MB `x_exp` / 42 MB `out_exp` round trips; launches with ~0 DRAM bytes and 100 µs of barrier latency (`moe_plan`); the decode mix family is 20% of B=1 at ≤ 10 MB each |
| **Compute-bound (inefficient compute schedule)** | prefill full/sliding attention (P1, SFPU 52–65%); prefill mix family (P3, SFPU 56–61% on half the grid); decode `mix_msg` at 32 rows (SFPU 56%); `k_argmax` (scalar RISC loop, D7) | SFPU busy counters; FPU never above 20% anywhere: no kernel is FPU(matmul)-bound |
| **DRAM-bound, or not feeding the cores** | *at the roofline* (fine): `q_headnorm`, `k_moe_w13`, `lm_head`, decode attention. *Duplicate fetch*: prefill Q/K/V/O inputs 4.8–7.4× (P2: mostly activations re-read by every column leader), prefill attention KV 6–14× (P1). *NoC/DMA not feeding the cores*: `moe_w2_conv_res` ring path at 236 GB/s with math 85% starved (D1), `o_conv_res` on 80 cores (D6). *Imbalance*: `kv_conv_hn` 43% active (D3), decode attention 62% (D4) | DRAM-port byte counts vs ideal; SrcA/SrcB-valid wait counters; per-core active cycles |

No kernel is FPU-bound: the highest FPU utilization anywhere is 20% (prefill W13). The matrix engine is never the
limiter; data delivery and the SFPU are.

## Estimated upside (single card, not additive with everything)

| change | B=1/512 decode | B=32/4k decode | prefill @0 | prefill @130k |
|---|---:|---:|---:|---:|
| D1 W2 resident act / deeper ring | — | −12.6 ms | | |
| D2 live-row mix + 8/16-row graphs | | (B=5..16: −3…−8 ms) | | |
| D3 balance `kv_conv_hn` | −0.3 | −4.3 | | |
| D4 balance attention splits | −0.5 | −4.5 | | |
| D5 fuse/widen decode mix | −1.5…2.5 | −2…3 | | |
| D6 `o_conv_res` full grid | −0.4 | −2.3 | | |
| D7 argmax in lm_head | −0.1 | −1.2 | | |
| D8 bfp8 lm_head | −0.95 | −0.95 | | |
| P1 attention exp + KV reuse | | | −10 | −300+ |
| P2 read projection inputs once | | | −45…60 | −45…60 |
| P3 mix on 138 cores | | | −35 | −35 |
| P4 fuse MoE gather/scatter/plan | | | −30…40 | −30…40 |
| **≈ total** | **18.3 → ~14.5 ms (55 → ~69 tok/s)** | **110 → ~78 ms (291 → ~410 tok/s)** | **327 → ~190 ms** | **740 → ~300 ms** |

---

## TP2 (two p150a over TT-Link)

Same grid, same distinct-document contexts (B × C capped at the single-card pool so the two runs compare 1:1).
Counters were taken per card by replaying each launch as a single-launch two-card MultiGraph (cross-card kernels keep
their barrier). Rank 0 and rank 1 times agree to within a few percent, and the cross-card barrier waits add
0.5–0.7 ms per decode step and ~3.5 ms per prefill chunk (in-graph minus isolated).

Decode step (ms) / tok/s:

| ctx \ batch | 1 | 2 | 4 | 5 | 8 | 16 | 24 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 13.5 / 74 | 15.1 / 132 | 18.2 / 219 | 26.8 / 187 | 31.1 / 258 | 41.2 / 388 | 48.6 / 494 | 54.5 / 587 |
| 2048 | 13.6 / 73 | 15.9 / 126 | 19.2 / 208 | 27.3 / 183 | 32.9 / 243 | 43.4 / 369 | 52.3 / 459 | 60.0 / 534 |
| 4096 | 13.7 / 73 | 16.0 / 125 | 20.2 / 198 | 29.9 / 167 | 35.1 / 228 | 48.1 / 333 | 59.0 / 407 | 68.1 / 470 |
| 8192 | 13.9 / 72 | 16.4 / 122 | 20.6 / 194 | 29.5 / 170 | 36.6 / 219 | 50.4 / 317 | — | — |
| 16384 | 14.2 / 71 | 16.6 / 121 | 21.9 / 183 | 30.9 / 162 | 38.7 / 207 | — | — | — |
| 32768 | 14.7 / 68 | 18.1 / 110 | 24.5 / 163 | 34.3 / 146 | — | — | — | — |
| 65536 | 15.9 / 63 | 20.5 / 98 | — | — | — | — | — | — |
| 131072 | 18.1 / 55 | — | — | — | — | — | — | — |

Prefill chunk: 272 ms @0 (1880 tok/s), 308 @16k, 331 @32k, 373 @64k, 460 @130k (1113 tok/s).

Speedup over one card:

| config | 1 card | TP2 | speedup |
|---|---:|---:|---:|
| decode B=1, 512 | 18.3 ms | 13.5 ms | 1.36× |
| decode B=1, 131k | 28.2 | 18.1 | 1.56× |
| decode B=4, 4k | 30.7 | 20.2 | 1.52× |
| decode B=32, 4k | 109.8 | 68.1 | 1.61× |
| prefill @0 | 327 | 272 | **1.20×** |
| prefill @130k | 740 | 460 | 1.61× |

Per kernel, TP2 vs one card (in-graph ms/step):

| kernel | B=1/512 | B=32/4k | prefill @0 | what happens |
|---|---|---|---|---|
| `lm_head`, `k_moe_w13`, `pf:moe_w13`, `pf:q_headnorm` | 1.7–2.0× | 1.9–2.0× | 1.75–1.9× | sharded weights, ideal scaling |
| `attn_fused` | **0.76×** (1.07 → 1.42) | 2.07× | | 4 local KV heads → fewer work items; at short context it's pure tree-reduction latency and gets *slower* |
| `pf:attn_f` / `pf:attn_s` | | | 1.45× (`attn_f` 2.2× @130k) | `attn_s` only 1.38× at short context; per-card sync waits |
| `q_headnorm`+`kv_conv_hn` → `qkv_project`+`kv_conv_hn` | 4.93 → 2.76 ms (1.8×) | 9.36 → 7.13 (1.3×) | | QKV fused on TP2; `kv_conv_hn` keeps its 43%-active epilogue (D3) at B=32 |
| `moe_w2_conv_res` | **1.17×** | **1.45×** | 1.6× | each card computes half of K; the output partials are all-reduced across cards before the conv/residual epilogue: 173–240 GB/s per card |
| `o_conv_res` | 1.40× | **1.05×** | **1.05×** | row-parallel with a cross-card all-reduce; at B=32 and in prefill almost all of the time is the reduce + epilogue |
| mix / router family | **1.00×** | **1.00×** | **1.00×** | replicated on both cards: 3.6 ms of 13.5 (26%) at B=1, 7.2 of 68 at B=32, 80 of 272 ms (29%) in prefill |
| `pf:k_conv_hn`, `pf:v_conv_hn`, `pf:moe_gather` | | | **1.00×** | per-card weights halve, but these kernels are dominated by activation re-reads (P2) that TP doesn't shrink; same 34.7 MB/call on each card |
| `pf:moe_scatter` | | | **0.81×** (22.8 → 28.1 ms) | adds the cross-card reduction of expert outputs on 72 cores |

TP2 findings, in order of value:

- **T1. Replicated work caps TP2.** Nothing in the mix/router family is split: both cards run the full 72-core
  kernels. That's 26% of a B=1 step and 29% of a prefill chunk at TP2, against 19% / 24% on one card. It's
  also why TP2 prefill at short context is only 1.2×: 80 ms of mix + 38 ms of `pf:k/v_conv_hn` + 13 ms of gather +
  28 ms of scatter = 159 ms of a 272 ms chunk doesn't scale. Fixing P2/P3/P4 from the single-card list helps TP2 *more*
  than it helps one card.
- **T2. The two row-parallel reductions (`moe_w2_conv_res`, `o_conv_res`) scale 1.05–1.45×.** Their epilogues wait for
  the cross-card partial sums. Overlapping that all-reduce with the next expert group's weight stream (W2), or
  switching O to column-parallel output with the residual add on the owning card, are the two TP-specific fixes.
  At B=32 the two take 23.2 ms/step of the 68; perfect halving would be 16.1, so ~7 ms is lost to the reduction.
- **T3. Short-context decode attention gets slower on TP2** (B=1/512: 22 → 30 µs/call, 0.76×). With 4 KV heads per
  card the split has even fewer work items per core; it's the same imbalance as D4, made worse.
- **T4. The batch 4 → 5 cliff is still there** (18.2 → 26.8 ms at 512, 219 → 187 tok/s), driven by the same
  `moe_w2_conv_res` ring path (D1/D2).


---

## Instrumentation added for this report

- `tinybh/fw/worker.c`, `tinybh/fw/hw.h`: with `TINYBH_PERF_COUNTERS=1` the worker image (built `-Oz`, separate
  firmware cache key) starts all five Tensix perf counter banks when a launch reaches a core and stops them once the
  core's RISCs are done. The default firmware image is byte-identical to before.
- `tinybh/counters.py`: `HwCounters` (configures and reads the Tensix banks on every worker; snapshots NIU counters on
  workers and the 24 DRAM ports, minus the host's own register reads), `step_graph` / `step_multigraph` (replay a
  captured Graph / MultiGraph one launch at a time and sample).
- `tinybh/hcq.py`: `MultiGraph` accepts pre-made shared sync slots (the stepper's 640 single-launch MultiGraphs would
  otherwise each pin a page and exhaust the driver's pin budget).
- `examples/inkling_profile.py`, `examples/inkling_profile_report.py`: the sweep and the tables.

Counter notes found on the way (Blackhole):
- NIU data words are 64 B (calibrated: 104 cores × 4 KiB DRAM reads = 6656 words at the DRAM ports, exactly).
- The INSTRN / UNPACK / PACK bank reference counters stop while the Tensix clock is gated; FPU and L1 banks always
  count, so the L1 bank's reference is the per-core window length.
- `PERF_CNT_ALL` (+0x3C) only starts the INSTRN and FPU banks and its stop doesn't take; drive each bank's control
  word instead.
- Debug registers and NIU counters of workers and DRAM ports (translated (17|18, 12..23)) are readable from the host
  at ~0.7 µs per read.
