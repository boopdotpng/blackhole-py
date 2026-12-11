# Queue DMA on card 0

The queue-only firmware uses generated BRISC/NCRISC movers for all transfers. A seven-launch run of
`python -m bench.fetch stream --reps 7 --mib 96 --sizes 512 4096` measured the following throughput in GB/s.

| Direction | Cores | Slot bytes | Generated mover | Handwritten mover |
|---|---:|---:|---:|---:|
| Read | 1 | 512 | 2.7 | 2.7 |
| Read | 1 | 4096 | 17.4 | 17.3 |
| Read | 138 | 512 | 333.7 | 337.2 |
| Read | 138 | 4096 | 472.5 | 493.3 |
| Write | 1 | 512 | 3.5 | 3.5 |
| Write | 1 | 4096 | 24.1 | 24.2 |
| Write | 138 | 512 | 426.7 | 426.5 |
| Write | 138 | 4096 | 444.8 | 440.1 |

With both operands multicast and C written, `python -m bench.fetch matmul --sizes 4096 --reps 5`
measured 412.1 GB/s of DRAM traffic and 1053.2 GB/s at the CBs on 138 cores. The operand CBs
received 702.1 GB/s. On the rectangular 13×10 grid the corresponding rates were 412.3, 1051.0,
and 700.7 GB/s. The benchmark checked the input checksums and output buffers.

## Historical comparison at 3770cfc

At this revision the engine ran two kinds of stream through one issuer. A **walk** stream follows the table's affine walk, as
before. A **queue** stream's slots come from the kernel's own code: `eng_fetch` (`fw/kapi.h`) stores an entry in a ring in
private RAM and calls into the engine only once a batch is pending. Both use the NIU request FIFO, page splits, port
rotation, merging across slots and multicast. The queue programs are `test/fetch_movers.c`, C standing in for generated
code. Every number includes launch overhead and uses decimal GB. Timings use 9 launches after a warmup and depth 4 unless
noted. Every run checked its output.

`python -m bench.fetch stream|boxes|matmul|projection`. The old firmware (master, walk only) was measured in the same
session from a worktree.

## Streaming, one slot per call vs the walk (GB/s)

| dir | cores | slot B | old fw walk | new fw walk | new fw queue |
|---|---|---|---|---|---|
| read | 138 | 512 | 428 | 421 | 368 |
| read | 138 | 1024 | 491 | 490 | 485 |
| read | 138 | 2048 | 493 | 492 | 492 |
| read | 138 | 4096 | 495 | 494 | 480–492 |
| write | 138 | 512 | 478 | 472 | 380 |
| write | 138 | 1024 | 458 | 458 | 476 |
| write | 138 | 2048 | 445 | 441 | 422 |
| write | 138 | 4096 | 448 | 447 | 443 |
| read | 1 | 512 / 4096 | 3.5 / 21.9 | 3.4 / 21.2 | 3.0 / 19.1 |
| write | 1 | 512 / 4096 | 7.1 / 38.4 | 7.3 / 39.1 | 3.0 / 21.5 |

On one core the queue adds about 50–70 instructions per slot (the program's entry plus the engine's planning). One
core's reads hide most of that behind DRAM latency. Its writes don't: the walk's write path is CPU-bound already.

## Same addresses, walk vs queue (strided slots, `MODE 7`)

| cores | chunk | pitch | walk | queue |
|---|---|---|---|---|
| 138 | 4096 | 13312 | 448 | 452 |
| 138 | 4096 | 266240 | 160 | 156 |
| 138 | 1024 | 66560 | 129 | 132 |
| 1 | 4096 | 13312 | 8.3 | 10.9 |
| 1 | 1024 | 66560 | 2.1 | 2.8 |

Both paths run at the same rate on scattered addresses, so the speed of a gather depends on its address pattern, not on
whether it's a queue.

## Non-affine box gathers (`MODE 1`, 64 boxes per core, 1 KiB tiles)

| cores | box | GB/s | contiguous queue, same slot |
|---|---|---|---|
| 1 | 1x4 | 8.4 | 19.1 |
| 1 | 2x3 | 5.9 | 10.4 |
| 1 | 4x1 | 2.6 | 19.1 |
| 138 | any | 79–88 | 480–492 |

Boxes read short runs (1–4 KiB) at rows 256 KiB apart, and often straddle a 4 KiB DRAM page. They run at a strided
walk's rate for that shape: 1 KiB runs at a large pitch reach 129 GB/s on 138 cores whichever path issues them. At
138 cores they reach about 85 GB/s.

## Matmul operand traffic: A multicast along rows (NoC0), B down columns (NoC1), C written (`bench.fetch matmul`)

DRAM GB/s / CB GB/s. "138" is the whole grid with `members=255`: each row and column multicasts to the workers it has,
and the last column has 8.

| grid | slab B | old fw walk | new fw walk | new fw A walk + B queue | new fw both queues |
|---|---|---|---|---|---|
| 13x10 | 2048 | 289 / 736 | 280–282 / 714–719 | 247 / 630 | 244 / 622 |
| 13x10 | 4096 | 366–370 / 934–942 | 362–363 / 923–925 | 337 / 859 | 335 / 855 |
| 13x10 | 8192 | 407–408 / 1038–1041 | 402–406 / 1025–1034 | 390 / 994 | 389 / 991 |
| 138 | 2048 | n/a | 290 / 740 | 254 / 649 | 253 / 646 |
| 138 | 4096 | n/a | 371 / 948 | 345 / 880 | 342 / 875 |
| 138 | 8192 | n/a | 407 / 1040 | 397 / 1014 | 392 / 1003 |

The old firmware can't multicast over the full 138-core grid: every member count had to be the same. With A and B
arriving at the 138-core walk rate, a 4096^3 bf16 matmul whose cores each receive their (4096/10) x 4096 panel of A and
4096 x (4096/14) panel of B is bounded by operand delivery. That bound is 85 / 109 / 120 TFLOPS at 2 / 4 / 8 KiB slabs.

## projection.ttrv traffic: weight blocks multicast down column groups (`bench.fetch projection`)

The workload: 32 bfp8 tiles (34816 B) per block, 138 cores. Each cell gives weight DRAM GB/s / GB/s delivered to L1.

| group (cores per column group) | walk, depth 2 | queue, depth 2 | walk, depth 4 | queue, depth 4 |
|---|---|---|---|---|
| 10 (the whole column, as projection.ttrv) | 145 / 1426 | 146 / 1443 | 152 / 1501 | 143 / 1414 |
| 5 | 196 / 966 | 196 / 965 | 203 / 1002 | 203 / 999 |
| 2 | 219 / 438 | 219 / 438 | 220 / 439 | 220 / 440 |
| 1 (no multicast) | 228 / 228 | 228 / 228 | 228 / 228 | 228 / 228 |

Whole-column groups deliver the most, about 100 GB/s per column, which is NoC1's link rate down a column. Smaller
groups read more DRAM and deliver less. Prefill's 17.8 MB of bfp8 weights then take about 120 µs, which bounds a
320 x 4096 x 4096 projection at roughly 90 TFLOPS.

## Firmware

The image is 14.8 KiB of 15.9 KiB (it was 10 KiB). The engine allows 12 streams per engine (6 before), 8 of them
queues, at depth up to 8 (4 before). Its state is in each RISC's private RAM: rings at `0xFFB00000`, state at
`0xFFB00800`–`0xFFB01A00`, and the stack keeps 1.5 KiB. Card tests: `test_streams` 14 passed and `test_fetch` 6 passed.
`test_fetch` covers 2-D and chained 3-D boxes, an index gather through an index CB, `cat`, a scatter, and row and
column multicast queues on 138 cores, including groups.
