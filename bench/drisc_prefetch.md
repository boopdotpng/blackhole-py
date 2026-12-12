# Cross-kernel Llama weight prefetch on Blackhole

The experiment uses 16 idle DRISCs on card 0, two per GDDR bank. They
run throughout the 16 transformer layers, independent of the CP and worker
kernel boundaries. Port zero in the firmware table stays available for
ordinary reads and system firmware. Each sender has six 16 KiB staging
slots and keeps two bank-local DMA reads in flight. It pushes each chunk
on NoC0 to one of eight workers, six for QKV. No worker is reserved as a
relay. Workers still read activations and residuals and write outputs.

## Reproduce

From blackhole-py with the project environment active and the sibling
tinygrad checkout containing the 82-call Llama 3.2 1B decode path, run

```sh
flock /tmp/tt-device.lock python3 -m bench.drisc_push
flock /tmp/tt-device.lock env REPS=200 python3 -m bench.drisc_decode
```

The default checkpoint is `../weights/llama3-1b/model.safetensors`.
Set `LLAMA_WEIGHTS` to override it. `DRISC_ROUTE=block` changes sender
placement for the model. The benchmark needs the 140-core P150 layout,
clang, llvm-objcopy and patch. Use exclusive access. This is an
experimental device program. It checks the target DRISCs are held in
reset with the expected NIU configuration, leaves the running system
cores alone, and restores and verifies saved L1, reset PC, reset and NoC0
configuration on normal exit or Python exceptions. An abrupt process
kill can bypass cleanup. The worker patch applies only to a temporary
firmware tree. Do not apply it to the normal runtime.

## What limits throughput

GB/s below are decimal. The synthetic test starts all DRISCs at a common
future wall clock and measures earliest start through last completion at
the measured AI clock, median of five warm launches. DMA-only recycles
DRISC L1. NoC-only replays six preloaded chunks. The combined test streams
distinct source data and drains write acknowledgements. Both push modes
check the entire final worker payload. Numbers above pin bandwidth move
data already in L1.

| 256 KiB per worker, 128 workers | GDDR DMA | NoC alone | DMA + NoC |
| --- | ---: | ---: | ---: |
| 1 sender/bank, striped | 509.8 | 319.5 | 318.6 |
| 1 sender/bank, same half of chip | | 502.3 | 476.2 |
| 2 senders/bank, striped | 507.1 | 586.0 | 497.2 |
| 2 senders/bank, same half | | 815.5 | 500.2 |
| 2 senders/bank, contiguous groups | | 615.2 | 503.5 |

Routing is decisive with one sender. With two, changing routes buys much
less because local GDDR DMA becomes the limiting stage. The raw contiguous
mapping uses eight adjacent workers. The model's block variant instead
groups six adjacent QKV workers and two additional workers so each
worker always gets its generations from one sender.

| Striped, 2 senders/bank | GDDR DMA | NoC alone | DMA + NoC | Time above 512 GB/s |
| --- | ---: | ---: | ---: | ---: |
| 64 KiB/worker | 499.2 | 525.0 | 454.0 | 2.09 µs |
| 256 KiB/worker | 507.1 | 586.0 | 497.2 | 1.95 µs |
| 1024 KiB/worker | 508.9 | 598.2 | 508.1 | 2.01 µs |

A 16-fold change in size left about 2 µs of excess time. This is evidence
for a fill/drain cost, not a constant percentage loss on the links.
Multiplying by the 64 projection boundaries suggests the scale of the
opportunity, but does not measure how much is exposed under overlap.
Real decode adds receiver credits, generation publication, attention,
other DRAM traffic, dispatch, and the final vocabulary projection.

## Integration boundary

The ordinary mover ABI and the Python model math are unchanged. The
benchmark nevertheless needs coordination on the host and device.

* The packing hook interleaves chunks by receiver within each bank-local
  allocation. A projection has a dedicated worker L1 range, totalling
  960 KiB on workers running all four projections. The gate and up
  matrices each include four rounds of output groups per worker.
* The lowering hook places those CBs and adjusts their depths. It is
  process-local and forces single-process compilation. A production path
  could expose an optional CB placement plan in the TT renderer and keep
  packing and the sender table in blackhole-py. The graph and generic
  tinygrad scheduler need no changes.
* Each sender waits for worker completion before recycling a projection's
  buffer in the next layer. Only acknowledged weight data can be published.
  Worker BRISC consumes the generation instead of issuing duplicate reads.
  QKV uses 96 workers, so the other 32 skip that generation.
* The host arms the 16 resident senders once per decode. After the last
  push and acknowledgement they return their NoC0 endpoints to AXI mode.
  The host checks all senders before launching RMS and vocabulary through
  the normal interleaved path. This handoff is included in decode timing.
* A default implementation needs explicit buffer descriptors, topology
  discovery, endpoint ownership and error recovery. The test's fixed L1
  addresses, shape checks and kernel-name matching are specific to this
  replay. The ordinary runtime has no sender plan and rotates through all
  three NoC0 endpoints, so loading this experimental firmware alone would
  be incorrect.

## Decode methodology

Both processes use the same 15-token prefix from prefill, BF16 weights
and fixed position. The worker run uses the original single submission.
The pushed run includes both submissions and all synchronization. Timing
excludes one-time setup, packing, firmware load, two warmups and checking
logits. The byte count follows llama_decode, 2,471,628,800 useful bytes
per token, including the tied vocabulary matrix once. Its ideal times
are 4.827 ms at 512 GB/s and 4.803 ms at the measured 514.6 GB/s pin
rate. Effective GB/s counts model weights, not all DRAM traffic.

With a drain after every projection, 200 warm trials gave 5.434 ms
(184.0 tok/s, 454.8 GB/s) for workers and 5.186 ms (192.8 tok/s,
476.6 GB/s) for DRISCs. The 16-layer body alone took 4.071 ms including
host control. All pushed logits matched the worker result exactly. A
shorter run reached 194.2 tok/s. The grouped placement gave 193.2 tok/s
over 60 trials, within the range of variation seen with striping.

An extra experiment alternated two sets of NoC transaction IDs and
issued six writes of the next projection before publishing the previous
one. It reached 193.6 tok/s over 60 trials, within the observed variation.
The retained implementation drains each projection because it is simpler.
That experiment did not overlap all the work at the boundary. It still
waited on receiver credits and ended each local DMA stream.

The benchmark fixes the down block at 64 faces in both arms, giving the
32 KiB weight slots the sender plan expects. A concurrent change to 128
faces produced a failed worker reference check during development. The
ordinary model subsequently returned to its 64-face default and passed
again. This experiment doesn't establish support for other block sizes.

### A smaller integration

The prototype changes no files in tinygrad. To remove the benchmark's
runtime overrides, use an optional plan in the TT backend. Associate
the weight buffer with its bank-local layout at upload. During lowering
let that input supply its reserved CB base, depth and external producer.
At submission let the device own the sender table, lifecycle, endpoint
assignment and completion fence before the vocabulary kernel. Model
code can keep calling linear and the five worker RISCs can keep their
existing entry points. Unplanned inputs should take the normal path.

The benchmark also keeps unused ordinary weight arguments for lowering,
so a production allocator should avoid reserving duplicate storage.
The generation and L1 reservations are essential. Without them, a faster
producer can overwrite a weight before the previous layer finishes
unpacking it.

### Final verification

On the current checkout with the retained firmware, the paired 200-run
medians were 5.434 ms (184.0 tok/s, 454.9 GB/s) and 5.176 ms (193.2
tok/s, 477.5 GB/s). The DRISC body took 4.066 ms. All 200 timed DRISC
outputs and both warmups matched the baseline logits byte for byte.
The measured gap to 512 GB/s was 349 µs per decode. About 265 µs of
that was in the 16 layers relative to their 1,856 MiB projection weights.
The remaining roughly 84 µs includes RMS, logits and host handoff.
These are differences of medians, not disjoint hardware stall counters.
