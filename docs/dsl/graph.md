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
        - shard
        - when
        - otherwise
        - barrier
        - rect

## Worker Coordinates & Topology (`Core`, `CoreGroup`)

::: tinybh.compiler.dsl.Core
    options:
      members:
        - id
        - x
        - y
        - all
        - row
        - col
        - __getitem__

::: tinybh.compiler.dsl.CoreGroup
    options:
      members:
        - size
        - with_root

::: tinybh.compiler.dsl.rect

## Loop Carry (`Carry`)

::: tinybh.compiler.dsl.Carry
    options:
      members:
        - result
        - next
