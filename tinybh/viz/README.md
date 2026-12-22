VIZ is a tool for inspecting tinygrad's rewrites and runtime profiling.

to use:
1. Run tinygrad with `VIZ=1` (this saves the pkls and launches the server in interactive shells)
2. That's it!

# VIZ in the command line

Use `python -m tinygrad.viz.cli` (add --json for scripting) to view the full timeline of events.

### Profiling examples

Get kernel times and ASTs

```bash
DEBUG=3 python -m tinygrad.viz.cli --json > /tmp/events.jsonl
```

Search kernels or rewrite passes

```
python -m tinygrad.viz.cli -q 'schedule|linear'
```

Select events between two markers

Markers are set using the `profile_marker` helper in user code. To list them:
```
python -m tinygrad.viz.cli | rg MARKER
```
Then:
```
python -m tinygrad.viz.cli --interval "train @ 2" "train @ 3"
```

Set `-t` to aggregate events.

### Rewrites Debugging example

Query rewrites:

```bash
python -m tinygrad.viz.cli -q 'tensor graph'
python -m tinygrad.viz.cli -q 'devectorize2'
python -m tinygrad.viz.cli -q '^E_'
```

Select specific rewrites:

```bash
python -m tinygrad.viz.cli -s TINY "Schedule 6 Kernels n1"
```

### Environment variables

Combine `DEBUG` with the CLI command to include additional information

| DEBUG | Includes |
|------:|----------|
| 3 | Base AST |
| 4 | Generated source |
| 5 | Rewrite steps and kernel graph |
| 6 | All UOp graphs |
| 7 | All rewrites |

Set `NO_COLOR=1` to disable colors.

# SQTT / PMC profiling (DEV=AMD only)

PMC profiling is included by default, select using:

```bash
python -m tinygrad.viz.cli -s "gemm PMC"
```

SQTT has additional overhead. Set VIZ=2 to include it in pkls.

```bash
python -m tinygrad.viz.cli -s "kernel SQTT SE:0 PKTS" --json
```

# Tenstorrent Blackhole (DEV=TT)

Use `VIZ=1` for timing and named compiler stages. `VIZ=2` adds per-worker hardware counters.
`VIZ=1 PMC=1` also collects counters, and `PROFILE=1 PMC=1` collects them without compiler traces.
Set `PMC=0` to time kernels without the counter readout. All modes use the same resident firmware.

```bash
DEV=TT VIZ=2 python -m extra.tt.bench_matmul
python -m tinygrad.viz.cli -s TT -t
python -m tinygrad.viz.cli -s TT matmul_138_6x5x256 --list
python -m tinygrad.viz.cli -s TT matmul_138_6x5x256 "TT tile graph with sync"
python -m tinygrad.viz.cli -s TT matmul_138_6x5x256 "View Disassembly" --tab math
python -m tinygrad.viz.cli -s "matmul_138_6x5x256 PMC"
python -m tinygrad.viz.cli -s "matmul_138_6x5x256 n2 PMC" -q '^FPU %$' --json
```

**Compiler.** Open a kernel on the timeline. `TT place L1 and Dst` shows allocation.
`TT tile graph with sync` projects scheduled waits and posts onto the original stores before the
linear listing. A previous epoch supplies the credit for ring reuse. `TT insert sync` separates the
five RISC streams and shows hardware SrcA/SrcB dependencies. Follow each stream through configuration,
stalls, MOP and REPLAY formation, instruction selection and register allocation. `View Source` shows
kernel UIR. `View UOp List` and `View Disassembly` have a tab per RISC. All launched workers share
those routines. Branches can select different paths at runtime.

**Estimates.** `DEBUG=2` reports rates, and `GlobalCounters` aggregates across launches without VIZ.
Layer 1 counts logical operations (two per multiply-add, independent of fidelity), DRAM bytes capped
at each argument's size per direction, and L1 transfers including unpack and pack. Scalar loop and
worker counts bind at launch. Worker-dependent bounds use their maximum. For opaque instructions or
Layer 2, pass `estimates=Estimates(ops=..., mem=..., lds=...)` to `kernel` or `kernel_5risc`.

**Hardware.** Each launch has a PMC step. Expand a metric for logical worker coordinates and counts.
In the CLI use `-q` to print matching worker rows or `--json` for all details. Start with worker cycle
spread, FPU/SFPU busy, unpack and pack busy, SrcA/B waits, and L1 grants per request. Busy percentages
divide summed counts by summed block cycles. A semaphore wait measures a thread and can cover multiple
compiler-generated handoffs. The sync graph identifies the possible buffers.

| Block | Events | What to look for |
|---|---:|---|
| FPU | 3 | FPU, SFPU and math activity |
| Unpack | 18 | Busy cycles, source readiness and writes |
| Pack | 5 | Packer activity, destination port and scoreboard |
| Instruction | 59 | Instructions, issue availability, waits and stalls by thread |
| L1 | 84 | Requests and grants for unpack, pack, RISC and NoC ports across six groups |

The default captures 11 events and four reference cycles in 64 bytes per launched worker. Expand
`Raw counters` for the counts. Set `PMC_COUNTERS=all` for up to 101 events plus five cycle counts
(448 bytes), or select e.g. `PMC_COUNTERS=FPU,SFPU,PACKER_BUSY`. The runtime includes the corresponding
reference cycles. `TT_PMC_L1=0` through `5` selects one L1 port group. The compact set uses the first
two ports in that group. Counters are 32-bit.

Counter mode reserves 1 KiB of the worker control region. The command processor records the end
timestamp when all workers have frozen their counters. It then releases workers to read out and
transfer results. This adds time between launches and to end-to-end runs. Counter setup and the
completion handshake can still affect very short kernels.

List all selectable names for each group with

```python
from tinybh.runtime.support.tt.pmc import counters
for group in range(6):
  for block, events in counters(group).items():
    if not group or block == "L1": print(block, *events.values())
```
