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

`L1` handles support both math operations (see [Math & Reductions](math.md)) and NoC / Ethernet / scalar transfers. Pass `add=True` (or a predicate) to `.pack(to=buf[i], add=...)` to accumulate with hardware `Pack_L1_Acc`.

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
        - scalar
        - store_l1
        - view
        - __getitem__
      inherited_members: true

## Common Handle Properties (`Value`)

Available on all `DRAM`, `L1`, and `Math` handles inside a `Graph` (forwarded from their underlying `MemRef`).

| Property | Description |
|---|---|
| `shape` | Logical element shape `(..., H, W)`. |
| `dtype` | Element `DType`. |
| `tiles` | Tile/face grid dimensions. |
| `rows` | Hardware face height (`1`, `2`, `4`, `8`, or `16`). |
| `face` | Single hardware face shape `(rows, 16)`. |
| `faces` | Total number of faces. |
| `nbytes` | Total byte footprint in storage. |
| `valid` | Optional unpadded valid `(rows, cols)` extent. |
| `row_major` | `True` for row-major layout. |
| `space` | Storage space (`'DRAM'`, `'L1'`, `'Dst'`, or `'Free'`). |
| `offset` | Symbolic face offset relative to the base allocation. |
| `pitch` | Face stride between consecutive sliced elements. |
| `row_pitch` | Row stride in faces for pitched 2D DRAM slices (`0` if contiguous). |
| `block` | Optional logical `(H, W)` block shape. |
| `signature` | Layout/type compatibility signature tuple. |
