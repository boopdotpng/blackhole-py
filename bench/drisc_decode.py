"""Experimental fixed-position Llama 3.2 1B replay on a 140-core Blackhole.
From blackhole-py run flock /tmp/tt-device.lock python3 -m bench.drisc_decode.
The comparison uses two fresh processes and a temporary worker firmware tree.
"""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from bench.drisc_push import CODE, MAIL, PC, PORTS, RESET, TAG, idle
from tinybh import fw

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = {"qkv": (0x40000, 0x50000), "o_proj": (0x60000,), "gate_up": (0x70000, 0xB0000), "down": (0xF0000,)}
SHAPES = [(1536, 2048), (2048, 2048), (8192, 2048), (2048, 8192)]
WEIGHT_BYTES = 2 * (16 * (2048 * (3072 + 2048 + 3 * 8192) + 2 * 2048) + 2048 * (128256 + 1))


def compare():
  if not __debug__:
    raise RuntimeError("This benchmark requires assertions")
  with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    shutil.copytree(ROOT / "tinybh/fw", root / "tinybh/fw")
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p0", "-i", str(ROOT / "bench/drisc_decode.patch")], cwd=root, check=True)
    for mode in ("baseline", "push"):
      env = dict(
        os.environ,
        PYTHONPATH=f"{ROOT.parent / 'tinygrad'}:{ROOT}",
        DEV="TT",
        PARALLEL="0",
        TT_FW=str(ROOT if mode == "baseline" else root),
        CACHEDB=str(root / "cache.db"),
        CACHELEVEL="0",
      )
      subprocess.run([sys.executable, "-m", "bench.drisc_decode", mode, temp], env=env, cwd=ROOT, check=True)


class Card:
  """The tinygrad device owns the KMD lock. Use its existing PCIe mapping."""

  def __init__(self, iface):
    self.iface = iface
    self.read32, self.write32 = iface.read32, iface.write32

  def read(self, core, addr, size):
    return bytes(self.iface.at(core, addr)[:size])

  def write(self, core, addr, data):
    while data:
      n = min(len(data), 0x200000 - addr % 0x200000)
      self.iface.at(core, addr)[:n] = data[:n]
      addr += n
      data = data[n:]


def install_layout():
  # Override lowering only inside the benchmark process. Each weight CB holds
  # all its slabs, so no slot is reused during a projection.
  from tinygrad.renderer.tt import TTRenderer, kernel_roles
  from tinygrad.renderer.tt.isel import launch_dims, select_roles
  from tinygrad.uop.ops import UOp, Ops

  original = TTRenderer.lower_logical_sink
  compiled = set()

  def lower(self, sink):
    name = sink.arg.name
    if name not in LAYOUT:
      return original(self, sink)
    tiles, res = self.allocate_tiles(self.schedule(sink))
    xs = [x for x in res.slot if res.slot[x] == 32768]
    assert sorted(x.src_without_body[0].arg.slot for x in xs) == list(range(2, 2 + len(LAYOUT[name])))
    for x in xs:
      arg = x.src_without_body[0].arg.slot
      res.ring[x] = 8 if name in ("gate_up", "down") else 2
      res.l1[x] = LAYOUT[name][arg - 2]
    assert all(res.l1[x] + res.ring[x] * res.slot[x] <= 0x40000 for x in res.slot if x not in xs)
    progs, ctrl, _ = select_roles(tiles, self, res)
    compiled.add(name)
    return UOp(Ops.SINK, src=kernel_roles(tiles, progs, ctrl, res), arg=sink.arg), (*launch_dims(tiles), 1)

  TTRenderer.lower_logical_sink = lower
  return compiled


def receivers(bank, role, count):
  # QKV occupies the first 96 workers. Keep the same sender for all
  # projections on each worker so its completion generations stay ordered.
  if os.getenv("DRISC_ROUTE", "stripe") == "stripe":
    return list(range(bank + 8 * role, count, 16))
  assert os.environ["DRISC_ROUTE"] == "block"
  j = bank * 2 + role
  group = list(range(6 * j, 6 * j + 6))
  return group if count == 96 else group + [96 + j * 2, 97 + j * 2]


def stage_weights(p, dev, c):
  """Repack weights by bank, sender, 16 KiB chunk and receiving worker.
  Buffer arguments remain in the graph for lowering. The DRISC reads the
  bank-local allocation instead of the ordinary interleaved argument.
  """
  from extra.tt.llama_uops import pack_matrix

  pending = []
  tables = [[] for _ in range(16)]
  original = p.buffer

  def buffer(shape, *args, **kwargs):
    if shape in SHAPES:
      phase = len(tables[0]) // 3 % 4
      assert shape == SHAPES[phase]
      a = pack_matrix(kwargs["data"])
      assert a.dtype == np.uint16
      pending.append(a.reshape(shape[0] // 16, -1, 8192))
      dst = list(LAYOUT.values())[phase]
      if len(pending) == len(dst):
        a = np.concatenate(pending, axis=1)
        pending.clear()
        # Gate/up has four rounds of 128 workers. Group each worker's four
        # rounds together, first for gate and then for up.
        if phase == 2:
          a = a.reshape(4, 128, 2, 4, 8192).transpose(1, 2, 0, 3, 4).reshape(128, 32, 8192)
        base = dev.allocator.dram.alloc(a.nbytes) // 8
        for b in range(8):
          block = np.stack([a[receivers(b, r, len(a))].transpose(1, 0, 2) for r in range(2)])
          c.write(PORTS[b][0], base, block.tobytes())
          for r in range(2):
            tables[b + 8 * r].extend([base + r * block[r].nbytes, block[r].nbytes // 16384, dst[0]])
      kwargs["data"] = None
    return original(shape, *args, **kwargs)

  p.buffer = buffer
  return tables


def launch_senders(stack, c, tables):
  d = c.iface
  image = fw.compile([ROOT / "bench/drisc_push.c"], CODE, 0x2000, ("-O3",))
  boxes = []
  for b in range(8):
    for r in range(2):
      core = PORTS[b][1 + r]
      stack.enter_context(idle(c, core))
      group = [d.workers[i] for i in receivers(b, r, 128)]
      args = [0] * 4 + [0, 0, 8, 1, 16384, 6, 64] + [0] * 5 + [x + 64 * y for x, y in group] + [0] * 24 + tables[b + 8 * r]
      assert len(args) == 240
      c.write(core, MAIL, struct.pack("<240I", *args))
      c.write(core, TAG + CODE, image)
      c.write32(core, PC, CODE)
      c.write32(core, RESET, c.read32(core, RESET) & ~0x800)
      tlb, win = d.window()
      d.configure(tlb, core, TAG)
      boxes.append(win.view(MAIL - TAG, fmt="I"))
  assert all(box[0] == 1 for box in boxes)
  return boxes


def bench(push, temp):
  from tinygrad import Device
  from extra.tt.llama_uops import Program, checkpoint, cache_buffers, forward
  from tinygrad.runtime.support.tt_counters import DRAM_PIN_GBS
  from extra.tt.llama_decode import check

  dev = Device["TT"]
  d = dev.iface
  if d.cols != 14 or len(d.workers) != 138:
    raise RuntimeError("requires a 140-core P150")
  c = Card(d)
  weight = checkpoint(os.getenv("LLAMA_WEIGHTS", "../weights/llama3-1b/model.safetensors"))
  tokens = np.random.default_rng(42).integers(0, 128000, 16)
  tokens[0], tokens[-5:] = 128000, [791, 6864, 315, 9822, 374]
  emb = weight("model.embed_tokens.weight")[tokens]
  if not push:
    p = Program()
    cache = []
    out = forward(p, p.buffer(emb.shape, data=emb), 16, weight, cache=cache)
    p.compile()
    p.run()
    np.savez(
      temp / "prefix.npz",
      k=np.stack([p.numpy(k)[:15, 2048:] for k, v in cache]),
      v=np.stack([p.numpy(v)[:15, 2560:] for k, v in cache]),
      ref=p.numpy(out)[-1],
    )
  prefix = np.load(temp / "prefix.npz")
  p = Program()
  cache = [cache_buffers(p, k, v) for k, v in zip(prefix["k"], prefix["v"])]
  if push:
    compiled = install_layout()
    tables = stage_weights(p, dev, c)
  # Keep both runs on identical 32 KiB weight slots even if the model's
  # default down reduction block changes during tuning.
  call = p.call

  def fixed_block(fn, *args, **kwargs):
    if kwargs.get("name") == "down":
      kwargs["block"] = 64
    return call(fn, *args, **kwargs)

  p.call = fixed_block
  out = forward(p, p.buffer((1, 2048), data=emb[-1:]), 16, weight, cache=cache)
  assert len(p.calls) == 82
  if push:
    # Rejoin the normal interleaved path for RMS and logits once all
    # sixteen senders have restored their NoC0 endpoints.
    tail = Program()
    tail.bufs, tail.layouts = p.bufs, p.layouts
    tail.calls, p.calls = p.calls[-2:], p.calls[:-2]
    tail.compile()
  p.compile()
  if push:
    assert compiled == set(LAYOUT)
  reps = int(os.getenv("REPS", "20"))
  assert reps > 0
  times, body_times = [], []
  with ExitStack() as stack:
    if push:
      boxes = launch_senders(stack, c, tables)
    for rep in range(1, reps + 3):
      start = time.perf_counter()
      if push:
        d.at((1, 2, 15, 11), 0x170000)[:320] = bytes(320)
        for box in boxes:
          box[1] = rep
      p.run()
      if push:
        if any(box[0] != rep + 1 for box in boxes):
          raise RuntimeError(f"sender states {[box[0] for box in boxes]}")
        if rep > 2:
          body_times.append(time.perf_counter() - start)
        tail.run()
      elapsed = time.perf_counter() - start
      if rep > 2:
        times.append(elapsed)
      if push or rep in (1, 2, reps + 2):
        got = (tail if push else p).numpy(out)[-1]
        if not push and rep == 1:
          check(got, prefix["ref"])
          np.save(temp / "reference.npy", got)
        np.testing.assert_array_equal(got, np.load(temp / "reference.npy"))
  if body_times:
    body = np.median(body_times)
    print(f"16 layers: {body * 1e3:.3f} ms, {16 * 116 * 2**20 / body / 1e9:.1f} GB/s")
  sec = np.median(times)
  gb = WEIGHT_BYTES / sec / 1e9
  print(
    f"{'DRISC' if push else 'worker'}: {sec * 1e3:.3f} ms, {1 / sec:.1f} tok/s, {gb:.1f} GB/s, "
    f"{100 * gb / DRAM_PIN_GBS:.1f}% of pin, token {got.argmax()}, median of {reps}",
    flush=True,
  )


if __name__ == "__main__":
  if len(sys.argv) == 1:
    compare()
  else:
    bench(sys.argv[1] == "push", Path(sys.argv[2]))
