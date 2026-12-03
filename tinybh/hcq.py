"""Single-queue HCQ2 command buffer builder, @graph capture/replay (single and multi-device), and PKT_TIMESTAMP Profiler."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json, struct
from typing import TYPE_CHECKING, Any, Sequence
from . import fw
from .pci import Core, CoreRect

if TYPE_CHECKING:
  from .device import Buffer, Device, Event, Loaded, MultiEvent, SharedPinnedMemory

# The capture kernel calls are recorded into while a @graph function runs; None means kernels launch immediately.
ACTIVE_GRAPH: ContextVar[_Capture | None] = ContextVar("tinybh_active_graph", default=None)

def pack_phys_rect(target: Core | CoreRect) -> int:
  """Pack a physical core `(x, y)` or rectangle `((x0, y0), (x1, y1))` for NoC0 CP dispatch."""
  if isinstance(target[0], int):
    c = (target[1] << 6) | target[0]
    return (c << 12) | c
  (x0, y0), (x1, y1) = target
  c0 = (y0 << 6) | x0
  c1 = (y1 << 6) | x1
  return (c0 << 12) | c1

class CommandBuffer:
  """Pre-encoded single-queue HCQ2 command buffer + contiguous kernargs living in pinned host memory."""
  def __init__(self, device: Device, cmd_off: int, cmd_bytes: int, args_off: int = 0, args_bytes: int = 0,
               signal_pkt_off: int | None = None):
    self.device = device
    self.cmd_off, self.cmd_bytes = cmd_off, cmd_bytes
    self.cmd_addr = device.host.noc_addr + cmd_off
    self.args_off, self.args_bytes = args_off, args_bytes
    self.args_addr = device.host.noc_addr + args_off if args_bytes else 0
    self.signal_pkt_off = signal_pkt_off
    self._inflight_seq = 0

  def fence(self, timeout: float = 10.0):
    """Wait until the previous submission of this command buffer has finished before mutating its args or signal."""
    if self._inflight_seq:
      self.device.kernel_signal.wait(self._inflight_seq, timeout)

  def patch_arg_u64(self, rel_byte_off: int, value: int):
    struct.pack_into("<Q", self.device.host.mem, self.args_off + rel_byte_off, value & 0xFFFFFFFFFFFFFFFF)

  def patch_arg_u32(self, rel_byte_off: int, value: int):
    struct.pack_into("<Q", self.device.host.mem, self.args_off + rel_byte_off, value & 0xFFFFFFFF)

  def prepare_submit(self, *, signal_timeline: bool = True) -> int:
    """Patch the timeline PKT_SIGNAL and advance the device sequence without ringing the CP doorbell yet.
    Caller must have called fence() before mutating kernargs or calling prepare_submit()."""
    seq = self.device.kernel_sequence
    if signal_timeline and self.signal_pkt_off is not None:
      seq += 1
      struct.pack_into("<Q", self.device.host.mem, self.cmd_off + self.signal_pkt_off + 16, seq)
      self.device.kernel_sequence = seq
      self._inflight_seq = seq
    return seq

  def kick(self) -> None:
    """Ring the CP doorbell once for this command buffer."""
    self.device.submit_cp(self.cmd_addr, self.cmd_bytes)

  def submit(self, *, signal_timeline: bool = True) -> int:
    """Ring the CP doorbell once for the entire command buffer; returns the new timeline sequence."""
    if signal_timeline and self.signal_pkt_off is not None: self.fence()
    seq = self.prepare_submit(signal_timeline=signal_timeline)
    self.kick()
    return seq

class ComputeQueue:
  """Minimal single-queue HCQ2 HWQueue builder emitting 64-byte packets for fw/cp.c."""
  def __init__(self):
    self.pkts = bytearray()
    self.args = bytearray()
    self.arg_patches: list[tuple[int, int]] = []  # (pkt_byte_off, rel_args_off)
    self.last_signal_off: int | None = None

  def _emit(self, *words: int) -> int:
    off = len(self.pkts)
    if len(words) > 16: raise ValueError("HCQ2 packet exceeds 16 words (64 bytes)")
    self.pkts += struct.pack("<16I", *words, *(0,) * (16 - len(words)))
    return off

  def nop(self) -> ComputeQueue:
    self._emit(fw.PKT_NOP)
    return self

  def wait(self, signal_addr: int, value: int, *, eq: bool = False) -> ComputeQueue:
    self._emit(fw.PKT_WAIT, int(eq), signal_addr & 0xFFFFFFFF, signal_addr >> 32,
               value & 0xFFFFFFFF, value >> 32)
    return self

  def signal(self, signal_addr: int, value: int, *, intermediate: bool = False) -> ComputeQueue:
    flags = fw.SIGNAL_NO_PROF if intermediate else 0
    off = self._emit(fw.PKT_SIGNAL, flags, signal_addr & 0xFFFFFFFF, signal_addr >> 32,
                     value & 0xFFFFFFFF, value >> 32)
    if not intermediate: self.last_signal_off = off
    return self

  def profile_set(self, ts_addr: int) -> ComputeQueue:
    """Enable overlapped per-EXEC profiling into contiguous 16-byte (t_prep, t_go) records at `ts_addr`."""
    self._emit(fw.PKT_PROFILE_SET, 0, ts_addr & 0xFFFFFFFF, ts_addr >> 32)
    return self

  def alloc_args(self, initial: bytes = b"") -> int:
    """Reserve a 64B-aligned 128-byte kernargs block inside this queue's contiguous args buffer."""
    if len(initial) > fw.ARG_BYTES: raise ValueError(f"kernargs ({len(initial)} B) exceeds {fw.ARG_BYTES}-byte ABI limit")
    rel = len(self.args)
    block = bytearray(fw.ARG_BYTES)
    block[:len(initial)] = initial
    self.args += block
    return rel

  def exec(self, prog_addr: int, prog_bytes: int, prog_key: int, rects: list[int], nworkers: int,
           args_rel: int | None = None, *, flags: int = 0, args_bytes: int = fw.ARG_BYTES) -> ComputeQueue:
    if prog_addr % 64 or prog_bytes % 64 or not fw.PROG_HDR_BYTES <= prog_bytes <= fw.PROG_HDR_BYTES + fw.CODE_SLOT_BYTES:
      raise ValueError("unaligned program or program exceeds worker code slot")
    if not 1 <= len(rects) <= 6: raise ValueError(f"PKT_EXEC supports 1..6 rects, got {len(rects)}")
    off = self._emit(
      fw.PKT_EXEC, flags,
      prog_addr & 0xFFFFFFFF, prog_addr >> 32,
      prog_bytes, prog_key & 0xFFFFFFFF,
      0, 0,  # args_addr patched in build()
      nworkers, ((args_bytes if args_rel is not None else 0) << 8) | len(rects),
      *rects,
    )
    if args_rel is not None: self.arg_patches.append((off, args_rel))
    return self

  def build(self, device: Device) -> CommandBuffer:
    """Materialize packets + kernargs into pinned host memory, link-patching args addresses."""
    if not self.pkts: self.nop()
    args_off = device.alloc_host(len(self.args), align=64) if self.args else 0
    if self.args:
      device.host.mem[args_off:args_off + len(self.args)] = self.args
    args_base = device.host.noc_addr + args_off if self.args else 0
    for pkt_off, rel in self.arg_patches:
      struct.pack_into("<Q", self.pkts, pkt_off + 24, args_base + rel)
    cmd_off = device.alloc_host(len(self.pkts), align=64)
    device.host.mem[cmd_off:cmd_off + len(self.pkts)] = self.pkts
    return CommandBuffer(device, cmd_off, len(self.pkts), args_off, len(self.args), self.last_signal_off)

# ---- Profiling ----

@dataclass(frozen=True)
class ProfileEvent:
  name: str
  start_ticks: int
  end_ticks: int
  aiclk_mhz: float
  prep_end_ticks: int = 0
  workers: int = 0
  prog_bytes: int = 0

  @property
  def ticks(self) -> int: return max(0, self.end_ticks - self.start_ticks)
  @property
  def us(self) -> float: return self.ticks / self.aiclk_mhz
  @property
  def ms(self) -> float: return self.us / 1000.0

def format_profile_summary(events: Sequence[ProfileEvent]) -> str:
  """Render a concise per-kernel timing table."""
  if not events: return "(no profiled launches)"
  totals: dict[str, list[ProfileEvent]] = {}
  for e in events: totals.setdefault(e.name, []).append(e)
  total_us = sum(e.us for e in events)
  has_w = any(e.workers for e in events)
  hdr = f"{'kernel':<32} {'calls':>6} {'total (ms)':>11} {'mean (us)':>10} {'min (us)':>10} {'max (us)':>10}"
  if has_w: hdr += f" {'avg_w':>6}"
  hdr += f" {'%':>6}"
  lines = [hdr, "-" * len(hdr)]
  for name, evs in sorted(totals.items(), key=lambda kv: sum(x.us for x in kv[1]), reverse=True):
    vals = [x.us for x in evs]
    tot = sum(vals)
    pct = 100.0 * tot / total_us if total_us > 0 else 0.0
    row = f"{name:<32} {len(vals):>6} {tot / 1000.0:>11.3f} {tot / len(vals):>10.2f} {min(vals):>10.2f} {max(vals):>10.2f}"
    if has_w: row += f" {sum(x.workers for x in evs) / len(evs):>6.1f}"
    row += f" {pct:>5.1f}%"
    lines.append(row)
  lines.append("-" * len(hdr))
  lines.append(f"{'TOTAL':<32} {len(events):>6} {total_us / 1000.0:>11.3f}")
  return "\n".join(lines)

def export_chrome_trace(events: Sequence[ProfileEvent], path: str) -> None:
  """Write Chrome / Perfetto JSON trace events from device WALL_CLOCK timestamps."""
  if not events: return
  origin = min(e.start_ticks for e in events)
  trace = [{
    "name": e.name, "cat": "kernel", "ph": "X", "pid": 0, "tid": 0,
    "ts": (e.start_ticks - origin) / e.aiclk_mhz,
    "dur": e.us,
  } for e in events]
  with open(path, "w") as f: json.dump({"traceEvents": trace}, f)

class Profiler:
  """Eager-mode profiler context (`with dev.profile() as prof:`) backed by CP PKT_TIMESTAMP."""
  def __init__(self, device: Device):
    self.device = device
    self._records: list[tuple[str, int, int]] = []  # (name, ts0_host_off, ts1_host_off)

  def __enter__(self) -> Profiler:
    if self.device._profiler is not None: raise RuntimeError("nested dev.profile() is not supported")
    self.device._profiler = self
    return self

  def __exit__(self, *exc):
    self.device._profiler = None

  def _alloc_pair(self, name: str) -> tuple[int, int]:
    off = self.device.alloc_host(32, align=16)
    struct.pack_into("<4Q", self.device.host.mem, off, 0, 0, 0, 0)
    self._records.append((name, off, off + 16))
    return self.device.host.noc_addr + off, self.device.host.noc_addr + off + 16

  def events(self) -> list[ProfileEvent]:
    self.device.synchronize()
    mhz = self.device.aiclk_mhz
    mem = self.device.host.mem
    return [ProfileEvent(name, struct.unpack_from("<Q", mem, o0 + 8)[0], struct.unpack_from("<Q", mem, o1 + 8)[0], mhz)
            for name, o0, o1 in self._records]

  def summary(self) -> str: return format_profile_summary(self.events())
  def trace_json(self, path: str) -> None: export_chrome_trace(self.events(), path)

# ---- Graphs: capture a function's kernel calls, replay them as one command buffer per device ----

# (arg byte offset in the kernel's arg block, graph input index, byte offset into that input)
Slot = tuple[int, int, int]
# (name, uploaded program, packed arg block, input slots, target cores)
Launch = tuple[str, "Loaded", bytes, list[Slot], "Sequence[Core | CoreRect] | None"]

class Graph:
  """One device's captured kernel launches, replayed as a single HCQ2 command buffer. Made by @graph."""
  def __init__(self, device: Device, *, profile: bool = False):
    self.device, self.profile = device, profile
    self.launches: list[Launch] = []
    self.cb: CommandBuffer | None = None
    self.patches: list[tuple[int, int, int]] = []   # (arg offset in the command buffer, input index, byte offset)
    self.inputs: tuple[Buffer, ...] = ()            # the Buffers the args currently point at
    self._launch_workers: list[int] = []
    self._ts_off: int | None = None
    self._ts_count: int = 0

  def _build(self, sync: tuple[SharedPinnedMemory, int, int] | None = None):
    """Encode the launches. `sync` = (shared slots, rank, ranks) for a MultiGraph: cross-device kernels drain this
    device, publish to its slot and wait for every peer's (HCQ2 barrier) instead of using the ETH sync flag."""
    dev, q = self.device, ComputeQueue()
    self.patches, self._launch_workers = [], []
    if self.profile and self.launches:
      self._ts_count = len(self.launches) + 1
      self._ts_off = dev.alloc_host(self._ts_count * 16, align=64)
      dev.host.mem[self._ts_off:self._ts_off + self._ts_count * 16] = bytes(self._ts_count * 16)
      q.profile_set(dev.host.noc_addr + self._ts_off)
    sync_step = 0
    for _name, kern, block, slots, cores in self.launches:
      workers, targets = dev._launch_layout(cores)
      self._launch_workers.append(len(workers))
      rects = [pack_phys_rect(t) for t in targets]
      args_rel = q.alloc_args(block) if kern.args_bytes else None
      if args_rel is not None: self.patches += [(args_rel + off, i, delta) for off, i, delta in slots]
      flags = 0
      if kern.uses_remote_device:
        if sync is None: flags = fw.EXEC_SYNC_ETH
        else:
          shared, r, n = sync
          sync_step += 1
          base = shared.addr_for(dev)
          q.signal(base + r * 16, sync_step, intermediate=True)
          for p in range(n):
            if p != r: q.wait(base + p * 16, sync_step)
      q.exec(kern.prog_addr, kern.prog_bytes, kern.prog_key, rects, len(workers), args_rel, flags=flags, args_bytes=kern.args_bytes)
    q.signal(dev.kernel_signal.addr, 0)
    self.cb = q.build(dev)

  def _retarget(self, inputs: tuple[Buffer, ...] | None):
    """Point the args at `inputs` (the previous replay must be done; callers fence first)."""
    if inputs is None or (len(inputs) == len(self.inputs) and all(a is b for a, b in zip(inputs, self.inputs))): return
    assert self.cb is not None
    for off, i, delta in self.patches: self.cb.patch_arg_u64(off, inputs[i].addr + delta)
    self.inputs = inputs

  def __call__(self, inputs: tuple[Buffer, ...] | None = None) -> Event:
    """Replay (with `inputs` patched in, or the last ones)."""
    from .device import Event
    if self.cb is None: raise RuntimeError("graph has not been built yet")
    self.cb.fence()
    self._retarget(inputs)
    return Event(self.device, self.cb.submit(signal_timeline=True))

  def timings(self) -> list[ProfileEvent]:
    if self._ts_off is None or self.cb is None: raise RuntimeError("graph was not captured with profile=True")
    self.cb.fence()
    mhz = self.device.aiclk_mhz
    mem = self.device.host.mem
    recs = [struct.unpack_from("<2Q", mem, self._ts_off + i * 16) for i in range(self._ts_count)]
    return [ProfileEvent(self.launches[i][0], recs[i][1], recs[i + 1][1], mhz,
                         prep_end_ticks=recs[i + 1][0], workers=self._launch_workers[i],
                         prog_bytes=self.launches[i][1].prog_bytes)
            for i in range(len(self.launches))]

  def profile_summary(self) -> str: return format_profile_summary(self.timings())
  def trace_json(self, path: str) -> None: export_chrome_trace(self.timings(), path)
  def close(self): pass


class MultiGraph:
  """Captured launches across several devices (mirrors tinygrad's runtime/support/hcq2.py batch model). Made by @graph
  when the function's kernels touch more than one device.

  1. Every device's command buffer is built before anything is submitted.
  2. Cross-device kernels (`uses_remote_device`) synchronize via shared host-pinned 16B signal slots: each device drains
     its previous kernels into its own slot and `PKT_WAIT`s on every peer's slot before running the remote kernel.
  3. On replay: fences ALL devices' previous run first, re-arms the slots to 0, retargets args, then rings every
     device's CP doorbell back-to-back.
  """
  def __init__(self, devices: Sequence[Device], *, profile: bool = False):
    if len(devices) < 2: raise ValueError(f"MultiGraph requires >= 2 devices, got {len(devices)}")
    self.devices = tuple(devices)
    self.profile = profile
    self.graphs = [Graph(d, profile=profile) for d in self.devices]
    self.slots: SharedPinnedMemory | None = None
    self.sync_points: int = 0
    self.inputs: tuple[Buffer, ...] = ()

  @property
  def launches(self) -> list[Launch]: return self.graphs[0].launches

  def _build(self):
    from .device import SharedPinnedMemory
    counts = [sum(1 for _, k, _, _, _ in g.launches if k.uses_remote_device) for g in self.graphs]
    if len(set(counts)) != 1: raise ValueError(f"MultiGraph devices disagree on cross-device sync count: {counts}")
    self.sync_points, n = counts[0], len(self.devices)
    if self.sync_points > 0 and self.slots is None:  # a caller may hand in shared slots (tinybh.counters)
      self.slots = SharedPinnedMemory(self.devices, max(4096, n * 16))
      self.slots.mem[:n * 16] = bytes(n * 16)
    for r, g in enumerate(self.graphs): g._build((self.slots, r, n) if self.slots is not None else None)

  def fence(self, timeout: float = 60.0):
    """Wait for the previous replay to finish on ALL devices."""
    for g in self.graphs:
      if g.cb is not None: g.cb.fence(timeout)

  def _sync_status(self) -> str:
    if self.slots is None: return "no cross-device syncs"
    vals = [struct.unpack_from("<Q", self.slots.mem, r * 16)[0] for r in range(len(self.devices))]
    return f"hcq2_sync={vals}/{self.sync_points}"

  def __call__(self, inputs: tuple[Buffer, ...] | None = None, *, timeout: float = 60.0) -> MultiEvent:
    from .device import Event, MultiEvent
    if any(g.cb is None for g in self.graphs): raise RuntimeError("MultiGraph has not been built yet")
    self.fence(timeout)                       # 1. previous replay done on ALL devices before touching shared state
    if self.slots is not None:                # 2. re-arm the sync slots
      for r in range(len(self.devices)): struct.pack_into("<Q", self.slots.mem, r * 16, 0)
    seqs = []
    for g in self.graphs:                     # 3. retarget args + timeline signals before ringing any doorbell
      g._retarget(inputs)
      assert g.cb is not None
      seqs.append(g.cb.prepare_submit(signal_timeline=True))
    if inputs is not None: self.inputs = inputs
    for g in self.graphs:                     # 4. kick every device back-to-back
      assert g.cb is not None
      g.cb.kick()
    return MultiEvent([Event(d, s) for d, s in zip(self.devices, seqs)], on_timeout=self._sync_status)

  def timings(self, rank: int = 0) -> list[ProfileEvent]: return self.graphs[rank].timings()
  def profile_summary(self, rank: int = 0) -> str: return self.graphs[rank].profile_summary()
  def close(self):
    if self.slots is not None:
      self.slots.close()
      self.slots = None


class _Capture:
  """Active while a @graph function is being captured: kernel calls are recorded here (per device) instead of run."""
  def __init__(self, inputs: tuple[Buffer, ...], profile: bool):
    self.inputs, self.profile = inputs, profile
    self.index = {id(b): i for i, b in enumerate(inputs)}
    self.graphs: dict[Device, Graph] = {}

  def record(self, dev: Device, kern: Loaded, bound: dict[str, Any], block: bytes,
             cores: Sequence[Core | CoreRect] | None, name: str | None):
    slots: list[Slot] = []
    for p in kern.program.params:
      v = bound[p.name]
      root = getattr(v, "base", None) or v       # a page_view of an input follows the input
      if (i := self.index.get(id(root))) is not None: slots.append((p.offset, i, v.addr - self.inputs[i].addr))
    if (g := self.graphs.get(dev)) is None: g = self.graphs[dev] = Graph(dev, profile=self.profile)
    g.launches.append((name or kern.name, kern, block, slots, cores))


class graph:
  """Capture every kernel call in a function into one replayable command buffer per device (like tinygrad's TinyJit).

      @bh.graph                        # or bh.graph(fn, profile=True), @bh.graph(profile=True)
      def step(x, y, *, width): norm(x=x, y=y, width=width); add(a=y, b=x, c=y)
      step(X, Y, width=1024)           # 1st call: captures (nothing runs while capturing), then replays
      step(X2, Y2, width=1024)         # replays with X2/Y2 patched in

  Buffer args (and page_views of them) become inputs, patched in on every call. Every other arg is part of the
  cache key, so each distinct value captures its own graph. Buffers the function reaches any other way (closures,
  attributes) are baked in. A function whose kernels run on several devices becomes a MultiGraph.
  """
  def __init__(self, fn: Any = None, *, profile: bool = False):
    self.fn, self.profile = fn, profile
    self.captures: dict[Any, Graph | MultiGraph] = {}

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    if self.fn is None:                                   # @bh.graph(profile=True)
      self.fn = args[0]
      return self
    g, inputs = self._get(args, kwargs)
    return g(inputs)

  def capture(self, *args: Any, **kwargs: Any) -> Graph | MultiGraph:
    """The graph for these args, capturing it if needed, without running it."""
    return self._get(args, kwargs)[0]

  def _get(self, args: tuple, kwargs: dict) -> tuple[Graph | MultiGraph, tuple[Buffer, ...]]:
    from .device import Buffer
    key: list[Any] = []
    inputs: list[Buffer] = []
    for v in (*args, *(kwargs[k] for k in sorted(kwargs))):
      if isinstance(v, Buffer):
        key.append((Buffer, v.device, v.shape, v.dtype, v.host, v.bank, v.addr >> 48))   # >> 48: DRAM page layout bits
        inputs.append(v)
      else: key.append(v)
    k = (tuple(key), tuple(sorted(kwargs)))
    try: g = self.captures.get(k)
    except TypeError: raise TypeError(f"{self._name}(): graph args must be Buffers or hashable (they key the capture)") from None
    if g is None: g = self.captures[k] = self._capture(args, kwargs, tuple(inputs))
    return g, tuple(inputs)

  @property
  def _name(self) -> str: return getattr(self.fn, "__name__", "graph")

  def _capture(self, args: tuple, kwargs: dict, inputs: tuple[Buffer, ...]) -> Graph | MultiGraph:
    if ACTIVE_GRAPH.get() is not None: raise RuntimeError("graphs cannot be nested")
    cap = _Capture(inputs, self.profile)
    tok = ACTIVE_GRAPH.set(cap)
    try: self.fn(*args, **kwargs)
    finally: ACTIVE_GRAPH.reset(tok)
    if not cap.graphs: raise ValueError(f"{self._name}(): no kernel calls to capture")
    if len(cap.graphs) == 1:
      g: Graph | MultiGraph = next(iter(cap.graphs.values()))
    else:
      g = MultiGraph(list(cap.graphs), profile=self.profile)
      g.graphs = list(cap.graphs.values())
    g._build()
    g.inputs = inputs
    for sub in (g.graphs if isinstance(g, MultiGraph) else [g]): sub.inputs = inputs
    return g

  def close(self):
    for g in self.captures.values(): g.close()
    self.captures.clear()
