# From a Python call to a worker

A [kernel graph](3-dsl.md) describes one worker's program. A [command graph](../tinybh/runtime/graph.py) schedules whole launches, host transfers and card-to-card copies. Lowering a kernel from buffer descriptors works offline. Device setup starts when the host opens a card or allocates a live buffer.

## Boot and submission

`bh.device(i)` opens or reuses a [card](../tinybh/runtime/card.py). Its grid reserves two Tensix tiles for dispatch and DMA, leaving 138 workers on P150 and 118 on P100A. The [firmware images](../fw/README.md) provide the command processor, copy engines, worker runtime and optional Ethernet transport. Python and firmware share an [ABI](../tinybh/runtime/abi.py). Rebuild with `CCACHE_DISABLE=1 make -C fw test` when that ABI changes.

1. The host records the buffers each operation reads and writes. Compilation assigns temporary storage, detects overlapping accesses and inserts waits and signals between the compute and copy queues.
2. Each queue consumes a ring of command buffers. The copy engine handles host, DRAM, worker L1 and link transfers. The command processor dispatches an image containing five position-independent entry points plus the launch arguments.
3. The command processor can stage code in a second 32 KiB slot while the current program runs. The next launch starts after the previous worker columns have completed.
4. Queue consumption and completion are separate events. Use `compiled.run(wait=True)` for synchronous replay, or wait for the card timeline with `card.sync()` before reusing host memory.

## Capture and replay

```python
import tinybh as bh

@bh.kernel(cores=1)
def select_block(g, x):
  i = g.param("i")
  return x[i].read()

@bh.jit(dynamic=("index",))
def step(x, index):
  return select_block(x, i=index)

select_block.explain(bh.Buffer((8, 16, 16)))
```

Call `step(x, 2)` with a live tiled input. The first call captures and compiles the launch. A later `step(x, 3)` patches the scalar and replays the command buffers. The compiler infers the valid index range from the first dimension. Buffer addresses can change between replays with compatible layouts and aliasing. A captured output may be reused on the next call.

For explicit capture, create `graph = bh.CommandGraph()`, record `y = select_block.enqueue(graph, x, i=2)`, then use `compiled = graph.compile(outputs=y)`. Keep the referenced buffers alive until the last run completes. Return persistent outputs from `@bh.jit` or list them in `compile(outputs=...)`.

## Worker memory and communication

Per-worker scratch grows up from `0x16000`. Persistent L1 buffers grow down from `0x180000`. Graph compilation can shrink automatic read rings when persistent allocations reduce the available space. `bh.l1_scope()` releases persistent allocations created within the context. Read a particular worker with `y.numpy(worker=0)`.

The [worker services](../fw/src/worker/services.inc) handle stream retirement, waits, atomics, broadcast, peer sends and Ethernet exchange. The compiler assigns counters in the 3 KiB launch control area. Ready signals follow the data they describe. Channel receivers copy a message before returning its credit. Dynamic routing reserves an inbox slot, drains accepted sends and waits at the group barrier before exposing the count. A paired exchange requires the same worker count, byte count and number of rounds on both cards.

## Diagnostics

Run live tests under `flock /tmp/tt-device.lock`. `make -C fw test-hw` acquires this lock itself. `VIZ=1` records graph placement and device timestamps. `VIZ=2` adds hardware counters. For a timeout, inspect `card.hang_report()` and the [queue diagnostics](../fw/README.md#diagnosing-a-stalled-queue) for the last submission, column completions and decoder faults.
