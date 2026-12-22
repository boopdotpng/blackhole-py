# VIZ

What the compiler did to each kernel and what its launches did on the card.

| | records |
|---|---|
| `VIZ=1` | the timeline, and every rewrite of every kernel |
| `PMC=1` | the timeline, and hardware counters of each launch. Prints a table of them on exit |
| `VIZ=2` | both |

In a terminal `VIZ=1` opens the web page when the program ends, `VIZ=-1` (or `-2`) only saves the files. `VIZ=2 PMC=0` leaves the counters out,
to time kernels without their readout. Scheduling, the host's command queues and compile times aren't recorded.

## In the browser

Run `python3 -m tinybh.viz.serve` to reopen the latest run on `http://127.0.0.1:8000`. Use `PORT=8001` to change the port.
Pass `--paths PROFILE [REWRITES]` to open saved files. Only open trusted pickle files.

The profiler separates **COMPUTE** and **COPY** when a device has copy or link events. Expand **TT Memory** to inspect individual
allocations and the launches that used them. Click a launch for its duration, DRAM and L1 rates, buffers and recorded PMC values.
Double-click to open the kernel. The table below the timeline ranks kernels by total device time. Click a row to jump to the kernel.
**Run %** divides summed launch time by the full timeline span. Concurrent launches can add up to more than 100%.
Rates divide total estimated work by total launch time. Busy percentages pool counts across workers and launches.

Type part of a kernel name in the sidebar to filter the list. Open a kernel to inspect its steps.

- **kernel UOps** shows the graph produced by the DSL or `tinybh.compiler`.
- **place L1 and Dst** maps firmware, CB control, both program arenas, rings and gaps from 0 to 0x180000. End addresses are exclusive.
  L1 usage includes reserved space and counts overlapping regions once. The two Dst maps show logical 32-bit slots 0–31 and 16-bit
  slots 0–63 by half. They share storage. Aliases and usage account for the physical row swizzle and partially filled tiles.
- **tile graph with sync** shows dependencies on the original stores. **linearize tiles** shows their order.
  **insert sync** shows loops and handoffs across the five RISCs in schedule order, independent of elapsed time.
  Follow a colored POST to its WAIT. A dashed arrow with lag N consumes a credit from N iterations earlier.
- **BRISC**, **NCRISC**, **TRISC0 unpack**, **TRISC1 math** and **TRISC2 pack** open annotated instruction streams.
  Select a pass and choose **Diff** to compare with the preceding linear step on that RISC. **Graph / UOps** opens the original graph.
  Older traces without placement and schedule details still use the graph.
- **machine code** shows linked disassembly. PMC-only recordings can also supply buffer, counter and semaphore names.
- **hardware counters** opens on the slowest launch. Enter a launch number or expand one of the 50 longest launches.
  The 14 × 10 grid uses logical worker coordinates, with worker ID `10*x+y`. Blank cells are inactive. Hover for exact values.
  Choose cycles, gap below the maximum, FPU or SFPU activity, unpack or pack activity, waits or L1 grants per request.
  Only metrics with captured counters are available. A dash means the reference count was zero.

## In the terminal

```bash
VIZ=2 python3 -m examples.bench_matmul
python3 -m tinybh.viz.cli                                # the kernels that took longest, -t -1 for all
python3 -m tinybh.viz.cli matmul_138                     # the steps of a kernel
python3 -m tinybh.viz.cli matmul_138 "tile graph"        # what a step made, with -v every rewrite as a diff
python3 -m tinybh.viz.cli matmul_138 "place L1 and Dst"  # memory map
python3 -m tinybh.viz.cli matmul_138 "TRISC2 pack hoist configs" -v  # unified pass diff
python3 -m tinybh.viz.cli --asm matmul_138 --tab math    # disassembly, of all RISCs or one
python3 -m tinybh.viz.cli --pmc                          # counters of all kernels
python3 -m tinybh.viz.cli --pmc matmul --grid            # per-launch worker maps
python3 -m tinybh.viz.cli --compare old.pkl new.pkl      # two profile files, no rewrite files needed
python3 -m tinybh.viz.cli --timeline --interval "step 2" "step 3"  # launches and copies between two profile_marker()s
python3 -m tinybh.viz.cli --memory
```

Kernels, steps and `--tab` are regexes. `--json` prints a line of JSON each. `NO_COLOR=1` turns colors off.

`--pmc` shows average slowest-worker cycles and the corresponding time at 1,350 cycles/µs. `--grid` prints cycles and the first
available utilization metric per launch, usually FPU. Each grid runs from blue (low) to red (high). A dot marks an inactive worker.
Use `--json` for every metric. `--compare` matches kernels by name, reports additions and removals, and shows old, new and
new minus old for total and mean duration, launch count, average cycles and available PMC percentages. The headline percentage
is the change in total time. Counter differences are percentage points. If only counters were recorded, durations use the same
1,350 cycles/µs conversion.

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
