# Data mover DMA engine on card 1

`fw/engine.c` (the `DM_*` API) against the stream engine it replaces (`fw/streams.c` at f2d0d7f), same card (card 1),
same session, every output checked. GB/s are decimal and include launch overhead. "Old" ran from a worktree of
f2d0d7f with its own benchmarks; "new" ran `python -m bench.fetch ...` and the scripts below.

What changed:

- **Every DRAM read on NoC0.** The old engine read a column-shared CB (B, projection weights) on NCRISC, so over NoC1,
  where DRAM reads top out near 230 GB/s (boop research: responses climb the DRAM columns). With no multicast at all
  (group 1 below) that alone was 227 → 487 GB/s. Column multicasts still go out on NoC1, from NCRISC.
- **One transaction ID per batch**, drawn from a pool of 8, each CB retiring its own batches in order. The old engine
  issued a batch, then waited for all of it to land before publishing anything (one ID for everything).
- **Multicasts don't wait.** The old leader waited for each multicast and its arrival word to leave L1 before the
  next. Now neither waits: a slot is only refilled after every member freed it, so every member has it.
- **Multicast forwards don't wait for earlier slots.** A slot is forwarded as soon as it lands on its leader,
  not when this core has received every earlier slot (which chained the leaders of a line one after another).
- **BRISC is the data path, NCRISC the rest.** BRISC issues reads and sends row and whole-grid multicasts;
  NCRISC sends column multicasts and runs every shared CB's member side (arrival words, publishing, credits).
- **DM_ALL**: one read shared by the whole launch, core 0 leading, one multicast whose exclude quadrant drops a short
  last column (the CP and DMA cores on 138 cores).

## Projection traffic (`bench.fetch projection`): 34816 B bfp8 weight blocks down column groups, 138 cores

| depth | group | old DRAM / delivered GB/s | new DRAM / delivered GB/s |
|---:|---:|---|---|
| 2 | 10 | 143 / 1414 | 223 / 2194 |
| 2 | 5 | 188 / 927 | 364 / 1796 |
| 2 | 2 | 217 / 434 | 454 / 909 |
| 2 | 1 | 226 / 226 | 469 / 469 |
| 4 | 10 | 147 / 1453 | 290 / 2863 |
| 4 | 5 | 199 / 980 | 381 / 1878 |
| 4 | 2 | 217 / 434 | 463 / 926 |
| 4 | 1 | 226 / 226 | 487 / 487 |

The prefill projection (320 x 4096 x 4096, 17.8 MB of bfp8 weights) needs 35 µs at 506 GB/s. Whole-column groups
at depth 4 now deliver it in about 61 µs (old: 121 µs).

## Matmul operands, A along rows and B down columns, no C (`ab_only`: `bench.fetch.operands(..., c=False)`)

A + B GB/s at the CBs.

| grid | slab B | old depth 4 | new depth 4 | old depth 8 | new depth 8 |
|---|---:|---:|---:|---:|---:|
| 13x10 | 2048 | 655 | 634 | 739 | 979 |
| 13x10 | 4096 | 1265 | 1174 | 1388 | 1712 |
| 13x10 | 8192 | 2235 | 1921 | 2505 | 2655 |
| 138 | 2048 | 698 | 687 | 786 | 1047 |
| 138 | 4096 | 1346 | 1250 | 1478 | 1815 |
| 138 | 8192 | 2369 | 2051 | 2636 | 2839 |

One operand at a time on 13x10, depth 4: A 655 → 853 (4 KiB), 1193 → 1219 (8 KiB); B 644 → 908, 1153 → 1440.

A 4096^3 bf16 matmul on 138 cores at 200 TFLOPS needs about 1.16 TB/s of A + B at the CBs (each core its 410-row panel
of A and 293-column panel of B, 5.8 MB, in 0.69 ms). Depth 8 gives 1.8 TB/s with 4 KiB slabs and 2.8 TB/s with 8 KiB:
operand delivery no longer bounds it below the FPU's 381 TFLOPS peak at 8 KiB.

The `bench.fetch matmul` variant also writes one C slot per input slot from NCRISC (C is then 85% of the DRAM bytes,
which a matmul doesn't do). There the new engine is behind at 4 KiB (13x10 depth 4: 409 → 333 DRAM GB/s): NCRISC now
also runs A's and B's member side.

## Plain streams (`bench.fetch stream`, depth 4)

| dir | cores | slot B | old GB/s | new GB/s |
|---|---:|---:|---:|---:|
| read | 1 | 512 | 2.7 | 2.0 |
| read | 1 | 1024 | 5.1 | 4.0 |
| read | 1 | 2048 | 11.2 | 8.9 |
| read | 1 | 4096 | 17.3 | 14.5 |
| read | 138 | 512 | 334.5 | 266.7 |
| read | 138 | 1024 | 482.3 | 355.0 |
| read | 138 | 2048 | 485.5 | 480.3 |
| read | 138 | 4096 | 488.4 | 485.4 |
| write | 1 | 512 | 3.5 | 2.4 |
| write | 1 | 1024 | 6.9 | 4.7 |
| write | 1 | 2048 | 12.8 | 9.1 |
| write | 1 | 4096 | 23.7 | 17.0 |
| write | 138 | 512 | 422.5 | 313.0 |
| write | 138 | 1024 | 466.3 | 472.2 |
| write | 138 | 2048 | 429.1 | 406.5 |
| write | 138 | 4096 | 440.5 | 430.2 |

Small slots at depth 4 are slower: a slot's round trip (land, publish, TRISC frees it, reissue) now goes through one
engine round more. The window doesn't matter (`--windows 0 4 8 16` all the same); depth does: 1 KiB reads on 138
cores reach 476 GB/s at depth 8 (old 482 at depth 4), 512 B 324. The next thing to make cheaper is the engine round
(`DM_PROFILE=1`: about 60 cycles retiring, 120-220 advancing, 170-350 issuing per round with one shared CB; every
private-RAM or L1 access is 6-9 cycles on BRISC).

## Firmware

The worker image is 12.3 KiB of 15.5 KiB (`-O2`; 13.9 KiB before at `-Os`). Card tests: `test_streams` and `test_fetch`
22 passed (including `test_multicast_all` on 138, 25, 12 and 1 workers), and 256 random launches at seed 7.
