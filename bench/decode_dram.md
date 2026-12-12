# Blackhole decode projection reads on card 0

The BS=1 Llama 3.2 1B down projection reads 33,554,432 weight bytes. Each of
128 workers owns 16 output columns and consumes eight 32 KiB slabs. Each
slab crosses all eight banks at the runtime's 4 KiB interleave. The weight
group stride is 256 KiB, so each worker starts on the same bank.

BRISC saw three read circular buffers with the following slot sizes and depths
in the tested tinygrad renderer.

| Input | Slot bytes | Depth | Delivery |
| --- | ---: | ---: | --- |
| Activation | 2048 | 8 | Core 0 reads and multicasts |
| Weights | 32768 | 3 | Private |
| Residual | 128 | 1 | Private, 32 bytes useful |

In `dm_begin`, the smallest slot cap set the whole RISC's default request
window on large grids. The residual reduced it to one. In `issue`, the
window is checked **between slots**. An eight-page weight slot could still
issue all eight requests, but even one outstanding side read could prevent
it from starting. That also matters on core 0, which feeds all workers.

For grids over 64 workers the default window is still the smallest slot
cap, but it now always admits one whole slot of the widest private read
(one request per 4 KiB page, up to the eight-bank stripe). A 32 KiB
weight slot therefore gets eight requests. When a private read slot spans
the whole stripe, the engine also kicks on the first slot and uses dynamic
virtual channels for BRISC reads. Explicit windows, writes and
multicast-only programs keep their previous policy. Slot size is a proxy
because buffer page size and actual transfer length are only known later.

## Window and first-slot experiments with static VC 1

Card 0, median of nine warm runs of 50 back-to-back launches (10 for logits).
Times include dispatch and completion. GB/s counts useful BF16 weight bytes
only. These are isolated calls to `linear`, including the residual or norm
where applicable, with ordinary output placement for QKV.

| Projection | Before µs | After µs | After GB/s |
| --- | ---: | ---: | ---: |
| Down | 85.00 | 71.58 | 468.8 |
| Output | 25.07 | 20.47 | 409.8 |
| QKV | 30.84 | 27.52 | 457.2 |
| Gate + up | 140.81 | 140.94 | 476.2 |
| Logits | 1059.07 | 1058.68 | 496.2 |

Changing only the window gave 72.47 µs on down. Kicking early alone gave
84.10 µs. With the older three-slot activation ring the combined change
gave 74.70 µs. The comparison above uses the same eight-slot renderer on
both sides. Full 114-call decode (60 repetitions, median) went from 5.921
to 5.768 ms. Saved FP32 logits were byte-identical, token 12366, KL against
prefill 1.8e-4.

A separate sweep varied N at fixed K=8192 and 128 workers. Each entry is
weight GB/s. Padding adds 2048 BF16 elements between groups, rotating the
starting bank without changing the reduction order.

| N | Before | Before padded | After | After padded |
| ---: | ---: | ---: | ---: | ---: |
| 2048 | 393.2 | 403.2 | 467.3 | 465.6 |
| 8192 | 469.3 | 483.0 | 476.5 | 485.8 |
| 16384 | 473.8 | 483.3 | 477.7 | 485.7 |

The window recovers mostly short-projection time. Padding helps the longer
streams slightly and gives no clear win on the actual down shape after the
firmware change. At 512 GB/s, the weights alone would take 65.54 µs. The
remaining gap includes other traffic, computation and synchronization.
These timings do not isolate a need for another prefetch processor.

## NoC and placement experiments

Final policy on the same renderer and card, including dynamic read VCs.
The 114-call decode improved from **168.9 to 178.0 tokens/s** (5.921 to
5.618 ms, 440.0 effective GB/s). Saved logits matched the baseline byte
for byte. All 6 fetch and 17 stream tests passed on card 0.

The renderer and model were being edited concurrently. A second paired
run with a newer 82-call model snapshot (40 repetitions) went from
5.827 to 5.450 ms, **171.6 to 183.5 tokens/s** (453.5 effective GB/s).
The two firmware versions produced byte-identical logits on that snapshot
as well, token 12366, KL 7.3e-5. Compare firmware versions within each
snapshot. The model changes are separate.

| Projection | Final µs | Weight GB/s |
| --- | ---: | ---: |
| Down | 69.45 | 483.2 |
| Output | 20.10 | 417.4 |
| QKV | 27.65 | 455.1 |
| Gate + up | 138.96 | 482.9 |
| Logits | 1049.74 | 500.5 |

The down weights would take 65.54 µs at 512 GB/s, leaving 3.91 µs of
excess time. The following are separate 40-launch sweeps, varying one
setting from the window + first-slot version unless noted.

| Read policy | N=2048 GB/s | N=16384 GB/s |
| --- | ---: | ---: |
| Static VC 1, 4 KiB pages | 468.9 | 477.7 |
| Static VC 2 | 466.7 | 477.5 |
| VC 2 or 3 by worker parity | 476.9 | 491.9 |
| VC 0–3 by worker index modulo 4 | 482.2 | 492.0 |
| Dynamic VCs on wide-read launches | 482.3 | 491.7 |
| 2 KiB pages, static VC 1 | 471.0 | 469.7 |
| 8 KiB pages, static VC 1 | 427.1 | 435.7 |
| 16 KiB pages, static VC 1 | 359.9 | 346.9 |
| Rotate ports by core instead of core + (core >> 3), static VC 1 | 452.2 | 451.4 |

The four-VC split cost QKV about 1.3 µs relative to static VC 1. Dynamic
selection recovered that loss. The NIU can choose the initial unicast
class and buddy bit, and routers can change the buddy bit. The response
uses its own class. The ordering guarantee we need comes from waiting
for the transaction ID after the commands leave the FIFO. Multicast data
and arrival words still use the same static VC. See the Blackhole ISA
NoC MemoryMap, NOC_CTRL bit 7, and Counters, NIU request FIFOs.

With the four-VC split, rotating the first page inside each slab per core
gave 481.7 GB/s. Adding physical padding gave 484.9. A synthetic
bank-local layout assigning each group to bank (group % 8), still with
16 workers reading each bank directly, gave 475.7. Assigning adjacent
groups of 16 workers to each bank gave 460.5. These last two were
address-remapping throughput probes with dummy weights, not checked
model runs or a test of dedicated DRISC senders.

For one down launch, the worker NIUs counted 8,328 reads (8,192 weight
pages, eight activation reads and 128 residuals) and 524,672 data flits
of 64 bytes each. DRAM-side snapshots with dynamic VCs showed 65,537 to
65,728 read flits per bank and 21,504 to 22,064 per port. Integrated byte
counts rule out substantial volume imbalance but cannot see transient
queues. A serialized four-VC profile showed about 1.8% math busy and
10% unpack busy. Temporary BRISC timestamps on three isolated launches
showed 69.4–70.3 µs from the earliest weight issue path to last observed
weight completion. Profiling serializes launches, so its timings must
stay separate from the overlapped benchmark.

## What TT-Metal offers

Paths below are relative to the sibling tt-metal checkout at 0ee3fe33.

* The adjacent-reader benchmark in
  `tests/tt_metal/tt_metal/perf_microbenchmark/8_dram_adjacent_core_read/kernels/reader_dram.cpp`
  keeps per-bank read state and rotates transaction IDs. The DRAM-sharded
  matmul reader in `ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in1_sender_dram_sharded.cpp`
  also pipelines blocks by ID. Our mover already has a TID pool, FIFO
  accounting and per-CB retirement. Its admission window was the issue.
* The worker prefetcher in `ttnn/cpp/ttnn/operations/prefetcher/prefetcher/device/`
  dedicates workers to a reader and an L1 writer, uses NoC0 for both, and
  varies the VC to reduce contention. The second hop and reserved workers
  have a cost. A single blackhole-py copy core in tinybh/fw/dma.c cannot
  stage the whole chip's weights at this rate.
* The Blackhole Tensor prefetcher in
  `tt_metal/impl/buffers/kernels/tensor_prefetcher.cpp` uses programmable
  DRISCs on the DRAM tiles. The host manager provisions two sender roles
  per bank on that path. Each sender stages via local GDDR DMA, overlaps
  the next DMA with NoC pushes, and manages receiver ring credits. See
  `tt_metal/hw/inc/experimental/gddr_dma.h` for the two DMA streams and
  `gddr_mc.h` for port arbitration weights. Local DMA ends in DRISC L1.
  Delivery to worker L1 still needs NoC traffic.
* MRISC firmware telemetry affects endpoint selection in
  `tt_metal/soc_descriptors/blackhole_140_arch.yaml`. The prefetcher runs
  on DRISCs. As described in `tt_metal/hw/inc/experimental/drisc_mode.h`,
  initiating traffic requires a stream-mode NIU, which cannot also forward
  ordinary DRAM requests over AXI. Our current reads rotate through all
  three NoC0 endpoints. A port plan, firmware ownership, new weight layout
  and receiver credits would all need to change for a DRISC implementation.
  No DRISC firmware, NIU mode or GDDR arbitration settings were changed.
* To evaluate that larger change, compare the discard consumer in
  `tests/ttnn/unit_tests/operations/transformers/test_prefetcher_BH_bw_bench.py`
  against the matmul consumer in `test_prefetcher_BH_bench.py`. Use the
  128-worker, 16-receivers-per-bank geometry and measure across layer
  boundaries. The main opportunity is staging the next projection while
  other work runs. These TT-Metal paths were reviewed in source only.

## Reproduce the N and padding sweep

Run from the sibling tinygrad checkout with the project virtual environment
active. Set TT_FW to the blackhole-py tree being measured. The synthetic
timing loop uses uninitialized buffers. Use `python -m extra.tt.llama_decode`
with the same environment for the checkpoint correctness check.

```sh
flock /tmp/tt-device.lock env DEV=TT TT_FW="$PWD/../blackhole-py" python3 - <<'PY'
from statistics import median
from time import perf_counter
from extra.tt.llama_uops import Program, linear

for pad in (0, 2048):
  for n in (2048, 8192, 16384):
    p, k = Program(), 8192
    x, w = p.buffer((1,k)), p.buffer((n,k), pad=pad)
    out, skip = p.buffer((1,n)), p.buffer((1,n))
    p.call(linear, out, x, w, skip, residual=True, width=1, block=64, cores=128, name="down")
    p.calls *= 40
    p.compile()
    p.run()
    times = []
    for _ in range(9):
      start = perf_counter()
      p.run()
      times.append((perf_counter()-start)/40)
    sec = median(times)
    print(n, pad, f"{sec*1e6:.2f} us, {2*k*n/sec/1e9:.1f} GB/s")
PY
```
