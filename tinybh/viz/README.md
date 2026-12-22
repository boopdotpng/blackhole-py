# VIZ

What the compiler did to each kernel and what its launches did on the card.

| | records |
|---|---|
| `VIZ=1` | the timeline, and every rewrite of every kernel |
| `PMC=1` | the timeline, and hardware counters of each launch. Prints a table of them on exit |
| `VIZ=2` | both |

In a terminal `VIZ=1` opens the web page when the program ends, `VIZ=-1` (or `-2`) only saves the files. `VIZ=2 PMC=0` leaves the counters out,
to time kernels without their readout. Scheduling, the host's command queues and compile times aren't recorded.

The sidebar is the list of kernels. Each opens to its steps, in order:

- **kernel UOps**: the graph you wrote, as the DSL or `tinybh.compiler` made it
- **place L1 and Dst**, **tile graph with sync**, **linearize tiles**, **insert sync**: buffers get addresses, the waits and posts between RISCs
  are shown on the original stores, then as a chain per RISC. A `previous epoch` is the credit of a ring that is reused
- **BRISC**, **NCRISC**, **TRISC0 unpack**, **TRISC1 math**, **TRISC2 pack instructions**: a stream each. Open one for its passes: configuration,
  stalls, MOP and REPLAY, SFPU registers, instruction selection, register allocation. Arrow keys go through the single rewrites
- **machine code**: the linked program, disassembled
- **hardware counters**: its launches, the longest first. Expand one for its workers

## In the terminal

```bash
VIZ=2 python3 -m examples.bench_matmul
python3 -m tinybh.viz.cli                                # the kernels that took longest, -t -1 for all
python3 -m tinybh.viz.cli matmul_138                     # the steps of a kernel
python3 -m tinybh.viz.cli matmul_138 "tile graph"        # what a step made, with -v every rewrite as a diff
python3 -m tinybh.viz.cli --asm matmul_138 --tab math    # disassembly, of all RISCs or one
python3 -m tinybh.viz.cli --pmc                          # counters of all kernels
python3 -m tinybh.viz.cli --timeline --interval "step 2" "step 3"  # launches and copies between two profile_marker()s
python3 -m tinybh.viz.cli --memory
```

Kernels, steps and `--tab` are regexes. `--json` prints a line of JSON each. `NO_COLOR=1` turns colors off.

## Without VIZ

`DEBUG=2` prints a line per launch. Each level adds to the one before:

| DEBUG | |
|---:|---|
| 1 | devices opened, JIT capture and replay |
| 2 | each launch and copy on the card: time, total time, GFLOPS, DRAM and L1 bandwidth |
| 3 | L1 and Dst placement, sync between the RISCs, loops that missed a MOP or stream, schedules, submits and host copies |
| 4 | kernel UIR and the size of each RISC's code |
| 5 | the stream of each RISC after every pass |
| 6 | disassembly |
| 7 | buffers allocated and freed |

## Estimates

FLOPS and bandwidths come from the kernel's graph: logical operations (two per multiply-add, independent of fidelity), DRAM bytes capped
at each argument's size per direction, and L1 transfers including unpack and pack. Scalar loop and worker counts bind at launch. Worker-dependent
bounds use their maximum. For raw instructions or Layer 2, pass `estimates=Estimates(ops=..., mem=..., lds=...)` to `kernel` or `kernel_5risc`.

## Counters

Busy percentages are counts over the cycles of the same block, summed over workers and launches. `L1 unpA` and `L1 unpB` are L1 grants per request of the
two unpackers. Start with the spread of worker cycles, FPU and SFPU, unpack and pack, then the waits for SrcA and SrcB. A semaphore wait
measures a thread and can cover several hand-overs, `tile graph with sync` has the buffers it can be.

| Block | Events | |
|---|---:|---|
| FPU | 3 | FPU, SFPU and math activity |
| Unpack | 18 | busy cycles, source readiness and writes |
| Pack | 5 | packer activity, destination port and scoreboard |
| Instruction | 59 | instructions, issue availability, waits and stalls by thread |
| L1 | 84 | requests and grants for unpack, pack, RISC and NoC ports across six groups |

By default 11 events and four reference cycles are captured, in 64 bytes per launched worker. `PMC_COUNTERS=all` takes up to 101 events
plus five cycle counts (448 bytes), or select e.g. `PMC_COUNTERS=FPU,SFPU,PACKER_BUSY`, the reference cycles are added. `TT_PMC_L1=0` to `5`
selects the group of L1 ports. Counters are 32-bit. All names:

```python
from tinybh.hw.pmc import counters
for group in range(6):
  for block, events in counters(group).items():
    if not group or block == "L1": print(block, *events.values())
```

Counting takes 1 KiB of the worker control region. The command processor records the end timestamp when all workers have frozen their
counters, then releases them to read out. That adds time between launches and to end-to-end runs, and the setup and handshake can still show in
very short kernels.
