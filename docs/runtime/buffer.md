# Buffers & Layouts

Blackhole Tensix math operates on native **`16x16`** faces (or short `{1, 2, 4, 8}x16` faces), not 32x32 tiles.

- **`bh.TILED`** (default): last two dimensions `(H, W)` pack into hardware faces; 1D `(W,)` promotes to `(1, W)` `1x16` faces. `tilize=True` pads `(H, W)` to face multiples, tracks `valid=(H, W)`, and `.numpy()` strips padding back automatically.
- **`bh.ROW_MAJOR`**: contiguous host rows — use for host I/O, row-major output strips (`pack(..., layout=bh.ROW_MAJOR)`), or X280 logits.
- **BFP8 / BFP4**: require full `16x16` faces (`Buffer.from_numpy(w, dtypes.bfp8, tilize=True)` packs natively).

## `Buffer`

::: tinybh.runtime.buffer.Buffer
    options:
      members:
        - empty
        - l1
        - from_numpy
        - from_safetensors
        - shard_l1
        - pack_numpy
        - randn
        - zeros
        - ones
        - full
        - arange
        - zero_
        - numpy
        - unpack
        - view
        - replace
        - to
        - free
        - shape
        - storage_shape
        - numel
        - faces
        - nbytes
        - card
        - key

## Layouts & L1 Sharding

::: tinybh.runtime.buffer.Layout
::: tinybh.runtime.buffer.ShardPlan
::: tinybh.runtime.buffer.split_shape
::: tinybh.runtime.buffer.element_shape
