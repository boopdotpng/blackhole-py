# Memory, DMA & Collectives

Memory handles inside a kernel `Graph` are either **`DRAM`** (shared across all workers on the card) or **`L1`** (per-worker ~1.4 MiB SRAM). Both inherit indexing (`x[i]`, `x[blk]`), zero-copy `.view(...)`, metadata properties, and `.mcast(...)`.

## `DRAM` Handles

::: tinybh.compiler.dsl.DRAM
    options:
      members:
        - read
        - write
        - mcast
        - view
        - __getitem__
      inherited_members: true

## `L1` Handles & Collectives

`L1` handles support both math operations (see [Math, Reductions & Shuffles](math.md)) and NoC / Ethernet / scalar transfers. Assign `buf[i] += expr` to accumulate with hardware `Pack_L1_Acc`.

::: tinybh.compiler.dsl.L1
    options:
      members:
        - T
        - mcast
        - send
        - gather
        - exchange
        - l1_copy
        - remote_read
        - route
        - scalar
        - store_l1
        - view
        - __getitem__
      inherited_members: true

## Common Handle Properties (`Value`)

Available on all `DRAM`, `L1`, and `Math` handles inside a `Graph`.

::: tinybh.compiler.dsl.Value
    options:
      members:
        - shape
        - dtype
        - tiles
        - rows
        - face
        - faces
        - nbytes
        - valid
        - row_major
        - space
        - offset
        - pitch
        - row_pitch
        - block
        - signature
