# Queues & JIT

Every Blackhole card executes a single ordered X280 command ring. `Queue` records kernel launches, host/device/inter-card copies, X280 CPU calls, and L1 sharding; `Queue.compile()` plans temporary DRAM arenas and produces a replayable `CompiledQueue`.

`@bh.jit` wraps a function or model method to capture a `Queue` on first call and patch buffer addresses and bound `bh.Variable` scalars in place on subsequent calls.

## `@bh.jit`

::: tinybh.runtime.graph.jit
    options:
      members:
        - __call__
        - capture
        - precision
        - cycles

## `Queue`

::: tinybh.runtime.graph.Queue
    options:
      members:
        - capture
        - launches
        - exec
        - cpu_call
        - copy
        - shard_l1
        - block
        - compile
        - run
        - precision
        - cycles

## `CompiledQueue`

::: tinybh.runtime.graph.CompiledQueue
    options:
      members:
        - run
        - timings_us
        - stamps
        - precision
        - cycles

## Parameters & Blocks (`Param`, `QueueBlock`)

::: tinybh.runtime.graph.Param
::: tinybh.runtime.graph.QueueBlock
