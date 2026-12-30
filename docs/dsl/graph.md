# Graph & Control Flow

Inside a `@bh.kernel` builder `def fn(g, *inputs):`, `g` is a `Graph` instance. Use it to declare outputs and scratch memory, read worker coordinates (`g.core`), declare runtime scalar parameters (`g.param`), and structure device loops and branches.

## `Graph`

::: tinybh.compiler.dsl.Graph
    options:
      members:
        - param
        - dram
        - l1
        - loop
        - while_loop
        - shard
        - blocks
        - when
        - otherwise
        - barrier
        - rect

## Worker Coordinates & Topology (`Core`, `CoreGroup`)

::: tinybh.compiler.trace.Core
    options:
      members:
        - id
        - x
        - y
        - all
        - row
        - col
        - __getitem__

::: tinybh.compiler.trace.CoreGroup
    options:
      members:
        - size
        - with_root

::: tinybh.compiler.trace.rect

## Loop Helpers (`Span`, `Carry`)

::: tinybh.compiler.dsl.Span

::: tinybh.compiler.dsl.Carry
    options:
      members:
        - result
        - next
