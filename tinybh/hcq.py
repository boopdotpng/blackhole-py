"""HCQ2 packets and @graph capture/replay (one command buffer per device)."""
from __future__ import annotations
from contextvars import ContextVar
import struct
from typing import TYPE_CHECKING, Any, Sequence
from . import fw

if TYPE_CHECKING:
  from .device import Buffer, Device, Event, Loaded

# The capture kernel calls are recorded into while a @graph function runs; None means kernels launch immediately.
ACTIVE_GRAPH: ContextVar[_Capture | None] = ContextVar("tinybh_active_graph", default=None)

# Which workers a launch runs on: the first n of the gx x gy block of logical worker columns x rows, column-major.
Grid = tuple[int, int, int]

def packet(*words: int) -> bytes: return struct.pack("<16I", *words, *(0,) * (16 - len(words)))

def exec_packet(kern_addr: int, kern_bytes: int, grid: Grid, args_addr: int, args_bytes: int, flags: int = 0) -> bytes:
  if kern_addr % 64 or kern_bytes % 64 or not fw.CP_KERNELS <= kern_addr <= fw.L1_SIZE - kern_bytes:
    raise ValueError(f"kernel {kern_addr:#x}+{kern_bytes:#x} is not in the CP kernel cache")
  _gx, gy, n = grid
  return packet(fw.PKT_EXEC, flags, kern_addr, kern_bytes, args_addr & 0xFFFFFFFF, args_addr >> 32, n << 8 | gy, args_bytes)

# (arg byte offset in the kernel's arg block, graph input index, byte offset into that input)
Slot = tuple[int, int, int]
# (name, uploaded program, packed arg block, input slots, grid)
Launch = tuple[str, "Loaded", bytes, list[Slot], Grid]

class Graph:
  """One device's captured kernel launches, replayed as one command buffer in pinned host memory. Made by @graph.
  Kernels that talk to another device barrier with its CP over TT-Link first (EXEC_SYNC_ETH), as eager launches do."""
  def __init__(self, device: Device):
    from .device import Event
    self.device = device
    self.launches: list[Launch] = []
    self.patches: list[tuple[int, int, int]] = []   # (host offset of an arg, input index, byte offset into the input)
    self.inputs: tuple[Buffer, ...] = ()            # the Buffers the args currently point at
    self.last = Event()                             # the latest replay
    self.cmd_off = self.cmd_bytes = 0

  def _build(self):
    dev, mem, noc = self.device, self.device.host.mem, self.device.host.noc_addr
    with_args = [ld.args_bytes > 0 for _, ld, _, _, _ in self.launches]
    args_off = dev.alloc_host(sum(with_args) * fw.ARG_BYTES) if any(with_args) else 0
    pkts, at = b"", args_off
    for (_name, ld, block, slots, grid), has in zip(self.launches, with_args):
      if has:
        if len(block) > fw.ARG_BYTES: raise ValueError(f"kernargs ({len(block)} B) exceed the {fw.ARG_BYTES}-byte ABI limit")
        mem[at:at + fw.ARG_BYTES] = block.ljust(fw.ARG_BYTES, b"\0")
        self.patches += [(at + off, i, delta) for off, i, delta in slots]
      flags = fw.EXEC_SYNC_ETH if ld.uses_remote_device else 0
      pkts += exec_packet(ld.prog_addr, ld.prog_bytes, grid, noc + at if has else 0, ld.args_bytes if has else 0, flags)
      at += fw.ARG_BYTES if has else 0
    sig = dev.cp.signal.addr
    pkts += packet(fw.PKT_SIGNAL, 0, sig & 0xFFFFFFFF, sig >> 32)   # the timeline value is written on every replay
    self.cmd_off, self.cmd_bytes = dev.alloc_host(len(pkts)), len(pkts)
    mem[self.cmd_off:self.cmd_off + len(pkts)] = pkts

  def __call__(self, inputs: tuple[Buffer, ...] | None = None) -> Event:
    """Replay (with `inputs` patched in, or the last ones)."""
    dev, mem = self.device, self.device.host.mem
    self.last.wait()   # the command buffer and its args are rewritten below
    if inputs is not None and (len(inputs) != len(self.inputs) or any(a is not b for a, b in zip(inputs, self.inputs))):
      for off, i, delta in self.patches: struct.pack_into("<Q", mem, off, inputs[i].addr + delta)
      self.inputs = inputs
    struct.pack_into("<Q", mem, self.cmd_off + self.cmd_bytes - 64 + 16, dev.cp.timeline + 1)
    self.last = dev.cp.kick(dev.host.noc_addr + self.cmd_off, self.cmd_bytes)
    return self.last

class MultiGraph:
  """Graphs on several devices, replayed together. Made by @graph when the function's kernels run on several devices."""
  def __init__(self, graphs: Sequence[Graph]):
    counts = [sum(ld.uses_remote_device for _, ld, _, _, _ in g.launches) for g in graphs]
    if len(set(counts)) != 1: raise ValueError(f"devices disagree on the number of cross-device kernels: {counts}")
    self.graphs = list(graphs)

  def __call__(self, inputs: tuple[Buffer, ...] | None = None) -> Event:
    from .device import Event
    return Event.join([g(inputs) for g in self.graphs])

class _Capture:
  """Active while a @graph function is being captured: kernel calls are recorded here (per device) instead of run."""
  def __init__(self, inputs: tuple[Buffer, ...]):
    self.inputs = inputs
    self.index = {id(b): i for i, b in enumerate(inputs)}
    self.graphs: dict[Device, Graph] = {}

  def record(self, dev: Device, kern: Loaded, bound: dict[str, Any], block: bytes, grid: Grid, name: str | None):
    slots: list[Slot] = []
    for p in kern.program.params:
      v = bound[p.name]
      root = getattr(v, "base", None) or v       # a page_view of an input follows the input
      if (i := self.index.get(id(root))) is not None: slots.append((p.offset, i, v.addr - self.inputs[i].addr))
    if (g := self.graphs.get(dev)) is None: g = self.graphs[dev] = Graph(dev)
    g.launches.append((name or kern.name, kern, block, slots, grid))

class graph:
  """Capture every kernel call in a function into one replayable command buffer per device (like tinygrad's TinyJit).

      @bh.graph
      def step(x, y, *, width): norm(x=x, y=y, width=width); add(a=y, b=x, c=y)
      step(X, Y, width=1024)           # 1st call: captures (nothing runs while capturing), then replays
      step(X2, Y2, width=1024)         # replays with X2/Y2 patched in

  Buffer args (and page_views of them) become inputs, patched in on every call. Every other arg is part of the
  cache key, so each distinct value captures its own graph. Buffers the function reaches any other way (closures,
  attributes) are baked in. A function whose kernels run on several devices becomes a MultiGraph.
  """
  def __init__(self, fn: Any):
    self.fn = fn
    self.captures: dict[Any, Graph | MultiGraph] = {}

  def __call__(self, *args: Any, **kwargs: Any) -> Event:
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
    cap = _Capture(inputs)
    tok = ACTIVE_GRAPH.set(cap)
    try: self.fn(*args, **kwargs)
    finally: ACTIVE_GRAPH.reset(tok)
    if not cap.graphs: raise ValueError(f"{self._name}(): no kernel calls to capture")
    for g in cap.graphs.values():
      g._build()
      g.inputs = inputs
    return next(iter(cap.graphs.values())) if len(cap.graphs) == 1 else MultiGraph(list(cap.graphs.values()))

  def close(self): self.captures.clear()
