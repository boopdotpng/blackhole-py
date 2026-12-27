# blackhole-py (`tinybh`)

Write a [worker kernel](ramp/3-dsl.md) in Python, inspect its [editable trace](ramp/5-uir.md) offline and run it on Tenstorrent Blackhole. You choose fusion, sharding, transfers and block sizes. The [compiler](ramp/4-compiler.md) allocates registers and L1, schedules the five RISCs on each worker and emits the worker image. The [runtime](ramp/2-firmware-and-runtime.md) queues transfers and launches across cards.

## Kernels

```python
import tinybh as bh
from tinybh import dtypes

@bh.kernel
def activate(g, x):
  out = g.dram(x)
  for i in g.shard(x.shape[0]):
    out[i] = x[i].read().silu()
  return out

spec = bh.Buffer((256, 16, 16), dtypes.bf16)
trace = activate.lower(spec, to="trace")
print(bh.print_uir(trace))
print(trace.lower().summary())
```

This example runs without a card. Call `activate(x)` with a live tiled buffer to launch. By default all available workers participate. Use `@bh.kernel(cores=4)` for the first four or `cores=bh.device(0).all` to bind a device. `g.l1(shape, dtype)` allocates separate storage on each worker.

Run `python3 -m examples.gdn` to inspect [Gated DeltaNet](examples/gdn.py) or `python3 -m examples.matmul_peak --offline --explain` for [multicast GEMM](examples/matmul_peak.py). The [Llama training example](examples/train_llama3.py) combines kernels into a replayable graph. The previous frontend and schedules are tagged `compiler-v3-baseline`.

## Weights

```python
import numpy as np
import tinybh as bh
from tinybh import dtypes

w = np.arange(12*19*37, dtype=np.float32).reshape(12, 19, 37)
rows = bh.Buffer.from_numpy(w, layout=bh.ROW_MAJOR)
tiles = bh.Buffer.from_numpy(w, dtypes.bf16, tilize=True)
faces = bh.Buffer.from_numpy(tiles.numpy(raw=True), dtypes.bf16, layout=bh.TILED)
```

- `layout=ROW_MAJOR` stores contiguous rows.
- `tilize=True` zero-pads the last two axes and packs 16×16 faces with NumPy. For this example the storage shape is `(12, 2, 3, 16, 16)`. Readback with `.numpy()` restores the logical shape. Use `.numpy(raw=True)` for physical storage.
- `layout=TILED` takes already packed storage. BF16 uploads accept floats, native BF16, or raw uint16 bits. Readback returns BF16 bits as uint16.

`Buffer.from_safetensors("model.safetensors", "w", index=0, tilize=True)` uploads a slice to DRAM. Omit `index` for the whole weight. For offline checks, `raw, spec = Buffer.pack_numpy(w, tilize=True)` and `spec.unpack(raw)` run without a card.

## Sharding across worker SRAMs

```python
from safetensors import safe_open
import tinybh as bh

cards = [bh.device(0), bh.device(1)]
g = bh.CommandGraph()
with safe_open("model.safetensors", framework="np") as f:
  # For weights shaped [2, 12, H, W], replicate each column's matrix across its rows.
  parts = g.shard_l1(f.get_slice("w"), cards, lambda rank,x,y: (rank,x) if x < 12 else None, tilize=True)
g.compile(outputs=parts).run(wait=True)
first = parts[0].numpy(worker=0)
```

The selector receives the card's position in the list and logical worker coordinates. Return leading source indices, `()` for a full replica, or `None` to skip a worker. Each card gets one masked L1 tensor with equal-sized shards, or `None` if skipped. A worker ID is `x * grid.rows + y`. Use grids such as `P150` and `P100A` instead of cards to inspect placement offline.

`Buffer.shard_l1(w, cards, select)` uploads immediately outside `@jit`. Host inputs are snapshotted once per distinct shard per card and copied by DMA to each selected worker. An existing DRAM buffer can be sharded on its own card in its current layout.

In a graph, uploads and kernels share storage versions and last-use tracking. `g.from_numpy` and `g.shard_l1` return temporaries. Pass persistent values to `compile(outputs=...)` or return them from `@jit`. Temporary L1 storage can overlap on disjoint worker masks or after the last reader. Each card has its own capacity and addresses.

## Quick Start

Install the package in a Python 3.11+ environment with `python3 -m pip install -e .`. Run `./smi.py` for live power, temperature, clock, PCIe and Ethernet status. Press `q` to quit. It uses Python's standard library and Linux tt-kmd, so you can monitor a running workload without installing NumPy or building firmware.

```bash
./smi.py -c 1                    # One snapshot of all cards
./smi.py -d 0 --csv -n 2 -c 10   # Ten samples of /dev/tenstorrent/0, two seconds apart
```

The `limit` field shows what constrained the AI clock. `avg power` means the firmware capped the clock based on average board input power, so a single wattage reading can be below the limit. `thermal` and `GDDR thermal` identify temperature limits. CSV includes the decoded `throttle` field (empty when uncapped) and raw `ppm_info` ([firmware tag 69](https://docs.tenstorrent.com/tt-system-firmware/doxygen/group__telemetry__tags.html)). Older firmware without this tag uses an estimate from the clock ceiling.

Device numbers are physical and ignore `TT_DEVICES`. The separate `./smi.py --reset` command resets **all cards** together and refuses to proceed if the driver reports a card in use, unless you pass `--force`.

```bash
# Build and verify resident firmware
CCACHE_DISABLE=1 make -C fw test
make -C fw test-hw  # optional, acquires the device lock

# Unit tests and optional replay tests (set TT_TEST_DEVICE=2 to include two cards)
python3 -m unittest discover -s tests
flock /tmp/tt-device.lock env TT_TEST_DEVICE=1 python3 -m unittest discover -s tests
flock /tmp/tt-device.lock env TT_TEST_DEVICE=2 python3 -m unittest discover -s tests
```

To shortlist P150 schedules without a card, see [offline ranking](ramp/8-ranking.md).

For L1-only compiler timings and per-worker result checks, see the [on-card roofline suite](ramp/7-roofline.md).

See the [firmware guide](fw/README.md) for queue diagnostics and paired performance comparisons.

Set `VIZ=1` during capture, then run `python3 -m tinybh.tools.viz --graph` to inspect graph lifetimes, card-local addresses and worker masks.

## License & Credits

MIT License — Copyright (c) 2026 boop. See [LICENSE](LICENSE).
