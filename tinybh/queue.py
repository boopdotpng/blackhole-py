"""Standalone Blackhole command queue & replayable graph compiler.

Zero dependency on tinybh.ir or tinygrad: builds 64-byte CP/DMA command buffers once, resolves cross-queue
dependencies, routes multi-card copies over multi-link Ethernet, direct PCIe P2P, or autonomous zero-CPU
shared pinned host rings (for heterogeneous P150 + P100A setups), and replays with O(patches) host overhead."""
from __future__ import annotations
import collections, hashlib, struct
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Any, Sequence
from tinybh.card import (ARG_BYTES, Card, Cluster, EXEC_INDIRECT, EthLink, INLINE_BYTES, LINK_ASYNC, MAX_COPY, Mem,
                         PKT_COPY, PKT_EXEC, PKT_LINK, PKT_SIGNAL, PKT_SIZE, PKT_TIMESTAMP, PKT_WAIT, STAGE_CHUNK,
                         STAGE_SLOTS, SharedRing, WALL_CLOCK_HZ)
from tinybh.hw import pmc
from tinybh.hw.program import DATA_BASE, L1_END, L1Overflow, PROG_EXCHANGE, PROG_HDR_BYTES, PROG_MAX_BYTES
from tinybh.helpers import VIZ, round_up

@dataclass(frozen=True)
class Program:
  """Compiled position-independent Blackhole kernel binary (64-byte header + RV32/Tensix image, <= 32 KiB)."""
  image: bytes
  name: str = ""
  scratch: tuple[int, ...] = ()
  reserved: tuple[int, ...] = ()  # graph temporaries, including live values on idle workers
  entries: tuple[int, int, int, int, int] = field(init=False)
  ctrl: int = field(init=False)
  cores: int = field(init=False)
  flags: int = field(init=False)
  exchange: tuple[int, int] = field(init=False)  # (bytes_per_worker, rounds)
  l1_end: int = field(init=False)
  pid: int = field(init=False)

  @property
  def span(self): return round_up(len(self.image), 64)

  def __post_init__(self):
    if not PROG_HDR_BYTES <= len(self.image) <= PROG_MAX_BYTES:
      raise L1Overflow(f"{self.name or 'program'}: invalid TT program size {len(self.image)} B (limit {PROG_MAX_BYTES} B)")
    e0, e1, e2, e3, e4, ctrl, cores, flags, ex_sz, ex_r = struct.unpack_from("<10I", self.image, 0)
    l1_end = max(self.scratch, default=DATA_BASE)
    if not DATA_BASE <= l1_end <= L1_END:
      raise L1Overflow(f"{self.name}: scratch {l1_end:#x} out of worker L1 range [{DATA_BASE:#x}..{L1_END:#x}]")
    if self.scratch and cores and len(self.scratch) != cores:
      raise ValueError("worker scratch length does not match active cores")
    object.__setattr__(self, "entries", (e0, e1, e2, e3, e4))
    object.__setattr__(self, "ctrl", ctrl)
    object.__setattr__(self, "cores", cores)
    object.__setattr__(self, "flags", flags)
    object.__setattr__(self, "exchange", (ex_sz, ex_r) if (flags & PROG_EXCHANGE) else (0, 0))
    object.__setattr__(self, "l1_end", l1_end)
    object.__setattr__(self, "pid", int.from_bytes(hashlib.sha256(self.image).digest()[:8], "little"))

@dataclass(frozen=True)
class Param:
  """Patchable argument slot for replayable CompiledGraphs."""
  name: str
  fmt: str = "Q"  # "Q" for 64-bit buffer address (Mem or int), "i"/"I"/"f" for scalars
  offset: int = 0

@dataclass(frozen=True)
class TensorVersion:
  storage: int
  version: int

@dataclass(frozen=True)
class GraphLaunch:
  """One traced kernel invocation retained on a CommandGraph (works offline without a Card)."""
  name: str
  kernel: Any
  args: tuple[Any, ...]
  config: tuple[tuple[str, Any], ...] = ()
  prog: Program|None = None
  inputs: tuple[TensorVersion, ...] = ()
  outputs: tuple[TensorVersion, ...] = ()

@dataclass(frozen=True)
class _Op:
  kind: str          # "exec" | "copy" | "link" | "ring_send" | "ring_recv"
  card: Card
  queue: str         # "compute" | "copy"
  timed: bool
  name: str
  payload: Any
  reads: tuple[tuple[str, int, int], ...] = ()
  writes: tuple[tuple[str, int, int], ...] = ()

def _span(m:Mem) -> tuple[str, int, int]: return (m.space, m.addr, m.addr + m.nbytes)

class _Deps:
  """Tracks overlapping byte spans per (card, space) to emit minimal cross-queue PKT_WAIT/PKT_SIGNAL."""
  def __init__(self, queues:Sequence[tuple[Card, str]]):
    self.queues = queues
    self.ranges:dict[tuple[Card, str], list[tuple[int, int, bool, int]]] = collections.defaultdict(list)

  def access(self, card:Card, accesses:Sequence[tuple[str, int, int, bool]], tag:int) -> list[int]:
    waits = []
    for sp, lo, hi, wr in accesses:
      key = (card, sp)
      for a, b, was_wr, t in self.ranges[key]:
        if a < hi and lo < b and (wr or was_wr): waits.append(t)
      if wr:
        self.ranges[key] = [(x, y, w, t) for a, b, w, t in self.ranges[key]
                            for x, y in ((a, min(b, lo)), (max(a, hi), b)) if x < y]
      else:
        self.ranges[key] = [r for r in self.ranges[key] if r[:3] != (lo, hi, False) or self.queues[r[3]] != self.queues[tag]]
      self.ranges[key].append((lo, hi, wr, tag))
    return list(dict.fromkeys(waits))

class _Stream:
  """One 64-byte-packet command buffer for one (Card, queue) stream."""
  def __init__(self, card:Card):
    self.card, self.blob = card, bytearray()
    self.patches:list[tuple[int, str, str, int]] = []  # (byte_off, param_name, fmt, addr_offset)
    self.indirect:list[tuple[int, bytes, list[tuple[int, str, str, int]]]] = []
    self.feeds:list[tuple[bool, memoryview, int, int]] = []
    self.l1_ends = [0]*len(card.workers)
    self.timeline = self.pkt("IIQQ", PKT_WAIT, 0, card.timeline.addr, 0) + 16
    self.signal:int|None = None

  def pkt(self, fmt:str, *words:int, size:int=PKT_SIZE) -> int:
    off = len(self.blob)
    self.blob += struct.pack("<" + fmt, *words).ljust(round_up(size, PKT_SIZE), b"\0")
    return off

  def add_exec(self, prog:Program, args:bytes|Sequence[Mem|int|Param], programs:dict[tuple[Card, int], Mem]):
    active = prog.cores or len(self.card.workers)
    if active > len(self.card.workers): raise ValueError(f"{prog.name} needs {active} cores, {self.card.name} has {len(self.card.workers)}")
    ends = prog.scratch or (prog.l1_end,)*active
    self.card.check_l1(ends, prog.name)
    for i in range(active): self.l1_ends[i] = max(self.l1_ends[i], ends[i])
    for i, end in enumerate(prog.reserved): self.l1_ends[i] = max(end, self.l1_ends[i])
    if (key := (self.card, prog.pid)) not in programs:
      lib = self.card.alloc_host(len(prog.image))
      lib.host[:] = prog.image
      programs[key] = lib
    lib = programs[key]
    arg_bytes, rel_patches = _pack_args(args)
    if len(arg_bytes) > ARG_BYTES: raise ValueError(f"{prog.name} kernargs {len(arg_bytes)} B > {ARG_BYTES} B")
    if len(arg_bytes) <= INLINE_BYTES:
      start = self.pkt("IIQIIQ", PKT_EXEC, len(arg_bytes), lib.addr, len(prog.image), 0, prog.pid, size=32 + len(arg_bytes)) + 32
      self.blob[start:start + len(arg_bytes)] = arg_bytes
      for off, name, fmt, aoff in rel_patches: self.patches.append((start + off, name, fmt, aoff))
    else:
      ptr = self.pkt("IIQIIQQ", PKT_EXEC, len(arg_bytes), lib.addr, len(prog.image), EXEC_INDIRECT, prog.pid, 0) + 32
      self.indirect.append((ptr, arg_bytes, rel_patches))

  def add_copy_local(self, dst_addr:int, src_addr:int, nbytes:int):
    for off in range(0, nbytes, MAX_COPY):
      self.pkt("IIQQI", PKT_COPY, 0, dst_addr + off, src_addr + off, min(MAX_COPY, nbytes - off))

  def add_copy_host(self, cin:bool, dram_addr:int, host_mv:memoryview, nbytes:int):
    ctl = self.card.stagectl.addr
    for off in range(0, nbytes, STAGE_CHUNK):
      n, nb = STAGE_SLOTS + len(self.feeds), min(nbytes - off, STAGE_CHUNK)
      slot = self.card.stage.addr + (n % STAGE_SLOTS) * STAGE_CHUNK
      self.pkt("IIQQ", PKT_WAIT, 0, ctl, n + 1 if cin else n + 1 - STAGE_SLOTS)
      self.pkt("IIQQI", PKT_COPY, 0, dram_addr + off if cin else slot, slot if cin else dram_addr + off, nb)
      self.pkt("IIQQ", PKT_SIGNAL, 0, ctl + 8, n + 1)
      self.feeds.append((cin, host_mv, off, nb))

  def add_link(self, send:bool, dram_addr:int, nbytes:int, eth_coords:Sequence[int]):
    # Stripe evenly across all active Ethernet links using LINK_ASYNC on links 0..k-2 and sync on link k-1.
    k = len(eth_coords)
    if k == 1 or nbytes < 65536:
      for off in range(0, nbytes, MAX_COPY):
        self.pkt("IIQII", PKT_LINK, int(send), dram_addr + off, min(MAX_COPY, nbytes - off), eth_coords[0])
      return
    chunk = round_up(nbytes // k, 4096)
    slices = [(off, min(chunk, nbytes - off), eth_coords[i]) for i, off in enumerate(range(0, nbytes, chunk)) if i < k]
    if slices[-1][0] + slices[-1][1] < nbytes:
      o, sz, ec = slices[-1]
      slices[-1] = (o, nbytes - o, ec)
    waves = max((sz + MAX_COPY - 1) // MAX_COPY for _, sz, _ in slices)
    for w in range(waves):
      wave = [(base_off + w * MAX_COPY, min(MAX_COPY, sz - w * MAX_COPY), ec)
              for base_off, sz, ec in slices if w * MAX_COPY < sz]
      for idx, (off, nb, ec) in enumerate(wave):
        last = (w == waves - 1) and (idx == len(wave) - 1)
        flags = int(send) | (0 if last else LINK_ASYNC)
        self.pkt("IIQII", PKT_LINK, flags, dram_addr + off, nb, ec)

  def add_ring(self, send:bool, dram_addr:int, nbytes:int, ring:SharedRing):
    """Autonomous zero-CPU pipelined transfer through a SharedRing mapped into both cards."""
    chunk, slots = ring.slot_bytes, ring.slots
    n_chunks = (nbytes + chunk - 1) // chunk
    prod, cons = ring.prod_addr(self.card), ring.cons_addr(self.card)
    for i in range(n_chunks):
      off, nb, slot = i * chunk, min(chunk, nbytes - i * chunk), ring.slot_addr(self.card, i)
      if send:
        if i >= slots: self.pkt("IIQQ", PKT_WAIT, 0, cons, i - slots + 1)
        self.pkt("IIQQI", PKT_COPY, 0, slot, dram_addr + off, nb)
        self.pkt("IIQQ", PKT_SIGNAL, 0, prod, i + 1)
      else:
        self.pkt("IIQQ", PKT_WAIT, 0, prod, i + 1)
        self.pkt("IIQQI", PKT_COPY, 0, dram_addr + off, slot, nb)
        if i + slots < n_chunks: self.pkt("IIQQ", PKT_SIGNAL, 0, cons, i + 1)

  def feed(self):
    ctl, stage = self.card.stagectl.host.view(0, 24, fmt="Q").mv, self.card.stage.host.mv
    for n, (cin, host_mv, off, nb) in enumerate(self.feeds, STAGE_SLOTS):
      self.card.wait_signal(ctl, n + 1 - STAGE_SLOTS if cin else n + 1, 1)
      pos = (n % STAGE_SLOTS) * STAGE_CHUNK
      if cin: stage[pos:pos + nb] = host_mv[off:off + nb]
      else: host_mv[off:off + nb] = stage[pos:pos + nb]
      ctl[0] = n + 1
    self.card.wait_signal(ctl, STAGE_SLOTS + len(self.feeds), 1)
    self.card.reset_stage()

  def finish(self):
    self.pkt_bytes = len(self.blob)
    ptrs = []
    for ptr, data, rel in self.indirect:
      start = round_up(len(self.blob), 64)
      self.blob += bytes(start - len(self.blob)) + data
      for off, name, fmt, aoff in rel: self.patches.append((start + off, name, fmt, aoff))
      ptrs.append((ptr, start))
    self.mem = self.card.alloc_host(len(self.blob))
    for ptr, start in ptrs: struct.pack_into("<Q", self.blob, ptr, self.mem.addr + start)
    self.mem.host[:] = self.blob
    self.mv = self.mem.host.mv
    self.blob.clear()

  def patch(self, seq:int, values:dict[str, Any]|None):
    struct.pack_into("<Q", self.mv, self.timeline, seq)
    if self.signal is not None: struct.pack_into("<Q", self.mv, self.signal, seq + 1)
    if not values: return
    for at, name, fmt, aoff in self.patches:
      v = values[name]
      if isinstance(v, Mem): v = v.addr + aoff
      elif fmt == "Q": v = int(v) + aoff
      struct.pack_into("<" + fmt, self.mv, at, v)

def _pack_args(args:bytes|Sequence[Mem|int|Param]) -> tuple[bytes, list[tuple[int, str, str, int]]]:
  if isinstance(args, (bytes, bytearray, memoryview)): return bytes(args).ljust(max(8, round_up(len(args), 8)), b"\0"), []
  buf, patches = bytearray(), []
  for a in args:
    if isinstance(a, Mem):
      buf += bytes(round_up(len(buf), 8) - len(buf)) + struct.pack("<Q", a.addr)
    elif isinstance(a, Param):
      sz = struct.calcsize("<" + a.fmt)
      off = round_up(len(buf), sz)
      buf += bytes(off - len(buf) + sz)
      patches.append((off, a.name, a.fmt, a.offset))
    elif isinstance(a, float):
      buf += bytes(round_up(len(buf), 4) - len(buf)) + struct.pack("<f", a)
    elif isinstance(a, int):
      buf += bytes(round_up(len(buf), 4) - len(buf)) + struct.pack("<i", a)
    else: raise TypeError(f"unsupported kernarg {type(a).__name__}")
  return bytes(buf).ljust(max(8, round_up(len(buf), 8)), b"\0"), patches

class CompiledGraph:
  """Replayable pinned command buffers across one or more cards."""
  def __init__(self, ops:list[_Op], cluster:Cluster|None, refs=()):
    self.ops, self.refs = ops, tuple(refs)
    self.cards = list(dict.fromkeys(op.card for op in ops))
    exchanges = collections.defaultdict(list)
    for op in ops:
      if op.kind == "exec" and (prog := op.payload[0]).flags & PROG_EXCHANGE:
        exchanges[op.card].append((prog.cores, *prog.exchange))
    self.peers = {c:c.exchange_peer for c in exchanges}
    for c,peer in self.peers.items():
      if peer is None or self.peers.get(peer) is not c or exchanges.get(peer) != exchanges[c]:
        raise ValueError("LINK needs a matched pair of cards with identical worker counts, transfer sizes and rounds")
    self.programs:dict[tuple[Card, int], Mem] = {}
    self.rings:list[SharedRing] = []
    keys = [(op.card, op.queue) for op in ops]
    self.streams:dict[tuple[Card, str], _Stream] = {k: _Stream(k[0]) for k in dict.fromkeys(keys)}
    self.last:dict[Card, int] = dict.fromkeys(self.cards, 0)
    # Per-card sync slots (32 B: compute signal + copy signal) + optional 16 B timestamp pairs per timed/VIZ op
    self.viz_level = int(VIZ.value)
    timed_cnt = collections.Counter(op.card for op in ops if op.timed or self.viz_level >= 1)
    self.slots = {c: c.alloc_host(32 + 16 * timed_cnt[c]) for c in self.cards}
    self.stamps:list[tuple[str, Card, int]] = []  # (name, card, qword_index_of_start)
    self.viz_stamps:list[tuple[_Op, Card, int, Mem|None, int, tuple[str, ...]]] = []
    slot_pos = dict.fromkeys(self.cards, 32)
    deps = _Deps(keys)
    waits:list[dict[tuple[Card, str], int]] = []
    for i, op in enumerate(ops):
      acc = [(*s, False) for s in op.reads] + [(*s, True) for s in op.writes]
      ws = deps.access(op.card, acc, i)
      waits.append({keys[t]: t for t in sorted(ws) if keys[t] != keys[i]})
    signals = {t for w in waits for t in w.values()}
    ends = {k: i for i, k in enumerate(keys)}
    signals.update(ends[c, "copy"] for c in self.cards if (c, "compute") in ends and (c, "copy") in ends)
    for i, (op, k) in enumerate(zip(ops, keys)):
      c, qname = k
      q, sl = self.streams[k], self.slots[c]
      for (peer, other), t in waits[i].items():
        assert peer is c
        q.pkt("IIQQ", PKT_WAIT, 0, sl.addr + (16 if other == "compute" else 0), t + 1)
      want_ts = op.timed or self.viz_level >= 1
      pmc_buf: Mem|None = None
      pmc_names: tuple[str, ...] = ()
      pmc_active = 0
      if want_ts:
        off = slot_pos[c]
        slot_pos[c] += 16
        if op.timed: self.stamps.append((op.name, c, off // 8))
        if self.viz_level >= 2 and op.kind == "exec":
          if not (pmc_names := getattr(c, "_pmc_names", ())):
            pmc_names = pmc.configure(c)
            setattr(c, "_pmc_names", pmc_names)
          prog: Program = op.payload[0]
          pmc_active = prog.cores or len(c.workers)
          pmc_buf = c.alloc_host(pmc_active * pmc.row_bytes(pmc_names))
        if self.viz_level >= 1:
          self.viz_stamps.append((op, c, off // 8, pmc_buf, pmc_active, pmc_names))
        q.pkt("IIQQ", PKT_TIMESTAMP, 0, sl.addr + off, pmc_buf.addr if pmc_buf is not None else 0)
      if op.kind == "exec": q.add_exec(*op.payload, self.programs)
      elif op.kind == "copy_local": q.add_copy_local(*op.payload)
      elif op.kind == "copy_host": q.add_copy_host(*op.payload)
      elif op.kind == "link": q.add_link(*op.payload)
      elif op.kind == "ring":
        ring = op.payload[3]
        if ring not in self.rings: self.rings.append(ring)
        q.add_ring(*op.payload)
      if want_ts:
        q.pkt("IIQQ", PKT_TIMESTAMP, 0, sl.addr + off + 8, 0)
      if i in signals:
        q.pkt("IIQQ", PKT_SIGNAL, 0, sl.addr + (16 if qname == "compute" else 0), i + 1)
    for c in self.cards:
      lead = "compute" if (c, "compute") in ends else "copy"
      q = self.streams[c, lead]
      if (c, "compute") in ends and (c, "copy") in ends:
        q.pkt("IIQQ", PKT_WAIT, 0, self.slots[c].addr, ends[c, "copy"] + 1)
      q.signal = q.pkt("IIQQ", PKT_SIGNAL, 0, c.timeline.addr, 0) + 16
    for q in self.streams.values(): q.finish()

  def run(self, patches:dict[str, Any]|None=None, *, wait:bool=False):
    if any(c.exchange_peer is not peer for c,peer in self.peers.items()): raise ValueError("LINK peer changed since compilation")
    for mem in self.refs:
      if mem._freed: raise ValueError("graph replay references freed device memory")
    for c in self.cards:
      c.wait_signal(c.tl, self.last[c], 0)
      self.slots[c].host[:32] = bytes(32)
    for r in self.rings: r.reset()
    for (c, qname), q in self.streams.items():
      if qname == "compute": c.check_l1(q.l1_ends, "graph replay")
    for (c, _), q in self.streams.items(): q.patch(int(c.tl[1]), patches)
    for (c, qname), q in self.streams.items():
      (c.compute if qname == "compute" else c.copy_q).submit(q.mem.addr, q.pkt_bytes)
    for c in self.cards:
      nxt = int(c.tl[1]) + 1
      self.last[c] = c.tl[1] = nxt
    for q in self.streams.values():
      if q.feeds: q.feed()
    if wait or self.viz_level >= 1:
      for c in self.cards: c.sync()
    if self.viz_level >= 1 and self.viz_stamps:
      from tinybh.viz import record_event
      for op, c, qidx, pbuf, n_act, pnames in self.viz_stamps:
        mv = self.slots[c].host.view(fmt="Q").mv
        us = (int(mv[qidx + 1]) - int(mv[qidx])) / WALL_CLOCK_HZ
        prog = op.payload[0] if op.kind == "exec" else None
        pid = prog.pid if prog is not None else 0
        cores = (prog.cores or len(c.workers)) if prog is not None else 0
        prows = bytes(pbuf.host[:n_act * pmc.row_bytes(pnames)]) if pbuf is not None else b""
        record_event(c.name, op.kind, op.name, pid, cores, us, pnames, prows)

  def timings_us(self) -> list[tuple[str, float]]:
    for c in self.cards: c.sync()
    out = []
    for name, c, qidx in self.stamps:
      mv = self.slots[c].host.view(fmt="Q").mv
      out.append((name, (int(mv[qidx + 1]) - int(mv[qidx])) / WALL_CLOCK_HZ))
    return out

@dataclass
class _Temp:
  tensor: Any
  first: int
  last: int
  mem: Mem|None = None
  addr: int = 0

def _tensors(values):
  from tinybh.tensor import Tensor
  if isinstance(values, Tensor): yield values
  elif isinstance(values, (tuple, list, dict)):
    for v in (values.values() if isinstance(values, dict) else values): yield from _tensors(v)

_capture = ContextVar("command_graph", default=None)

def jit(f):
  """Record a step on first use. Reuse its command buffers with the same argument bindings."""
  @wraps(f)
  def call(*args, **kwargs):
    if _capture.get() is not None: return f(*args, **kwargs)
    key = (args, kwargs)
    if call.key != key:
      graph = CommandGraph(temporary=True)
      token = _capture.set(graph)
      try: out = f(*args, **kwargs)
      finally: _capture.reset(token)
      if graph.is_offline and graph._temps: graph._plan(out)
      compiled = None if graph.is_offline else graph.compile(outputs=out)
      call.key, call.graph, call.compiled, call.result = key, graph, compiled, out
    if call.compiled: call.compiled.run(wait=True)
    return call.result
  call.key = call.graph = call.compiled = None
  return call

class CommandGraph:
  """Direct builder for Blackhole compute & heterogeneous multi-device copy graphs (live or offline)."""
  def __init__(self, cluster:Cluster|None=None, *, l1_limit:int=L1_END, compile_kernels:bool=True, temporary:bool=False):
    self.cluster = cluster
    self.l1_limit = l1_limit
    self.compile_kernels = compile_kernels
    self.ops:list[_Op] = []
    self._launches:list[GraphLaunch] = []
    self._planned = 0
    self._versions:dict[int, TensorVersion] = {}
    self._temps:dict[int, _Temp] = {}
    self._refs:dict[int, Mem] = {}
    self._temporary = temporary

  @property
  def is_offline(self) -> bool: return bool(self._launches) and not self.ops

  @property
  def launches(self):
    if self.is_offline and self._temps and self._planned != len(self._launches): self._plan()
    return self._launches

  def __call__(self, fn, *args, **config):
    rec = self.launch(fn, *args, **config)
    outputs = tuple(rec.args[b.slot] for b in rec.kernel.outputs)
    return outputs[0] if len(outputs) == 1 else outputs or None

  def empty_like(self, x, *, shape=None, dtype=None, layout=None, cores=None):
    """An unbound graph-local value, assigned storage after its final use is known."""
    from tinybh.tensor import Tensor
    from tinybh.dtype import AddrSpace
    from tinybh.kernel.view import storage_bytes
    shape, dtype = shape or x.shape, dtype or x.dtype
    mem = None if x.is_abstract else Mem(x.card, 0, storage_bytes(shape,dtype), "pending")
    t = Tensor(mem, shape, dtype, AddrSpace.LOCAL if cores else AddrSpace.GLOBAL, layout=layout or x.layout, cores=cores)
    self._temps[id(t.storage)] = _Temp(t, len(self._launches), len(self._launches))
    return t

  def _output(self, owner, b):
    from tinybh.tensor import Tensor
    result = b.result or b
    if owner is not None and (b.l1 or self._temporary):
      t = self.empty_like(owner, shape=b.public_shape, dtype=b.dtype, layout=result.layout, cores=b.core_mask)
    elif owner is None or owner.is_abstract: t = Tensor.abstract(b.public_shape, b.dtype, space=b.space, layout=result.layout, cores=b.core_mask)
    else: t = Tensor.empty(b.public_shape, b.dtype, owner.card, layout=result.layout)
    t._certify(b.value_range,result.valid)
    return t

  def launch(self, fn:Any, *args:Any, timed:bool=False, name:str="", **config:Any) -> GraphLaunch:
    """Record a @kernel launch with its resolved Kernel IR; compiles & enqueues live if Tensors have Mem, else offline."""
    from tinybh.tensor import Tensor
    if any(not isinstance(x,(Tensor,Param)) and type(x) is not int for x in args):
      raise TypeError("launch expects tensors and integer parameters. Use kernel.compile() for specs")
    tensors = [x for x in args if isinstance(x, Tensor)]
    live = [x for x in tensors if not x.is_abstract]
    if live and len(live) != len(tensors):
      raise ValueError(f"{fn.fxn.__name__}: cannot mix live and abstract Tensors in one launch")
    if self._launches and self.is_offline == bool(live): raise ValueError("cannot mix offline and live graph launches")
    if any(isinstance(x,Param) and (x.fmt != "i" or x.offset) for x in args):
      raise TypeError("kernel parameters require signed 32-bit integer slots")
    specs = tuple(x.arg_spec() if isinstance(x, Tensor) else (0 if isinstance(x, Param) else x) for x in args)
    card = live[0].card if live else None
    for x in live:
      if id(x.storage) not in self._temps: x.mem.check()
    if any(t.card is not card for t in live): raise ValueError("a kernel launch must use a single card")
    if live or self.compile_kernels:
      limit = self.l1_limit if card is None else tuple(min(self.l1_limit, end) for end in card.l1_limits)
      ir, prog = fn.build(*specs, l1_limit=limit, **config)
    else: ir, prog = fn.trace(*specs, **config), None
    n_inputs = len(args)
    if n_inputs != len(ir.params)-len(ir.outputs): raise TypeError(f"{ir.name}: missing kernel arguments")
    for b in ir.params[n_inputs:]:
      args += (self._output(tensors[0] if tensors else None, b),)
    if live:
      self.ops.append(_Op("launch", card, "compute", timed, name or ir.name, len(self._launches)))
    # One graph value per storage, even if multiple argument views refer to it.
    # The launch list keeps the backing objects alive for the whole trace.
    from tinybh.kernel.ir import Copy, iter_stmts
    if live:
      for op in iter_stmts(ir.body):
        if isinstance(op,Copy) and op.device is not None and (card.exchange_peer is None or card.exchange_peer.index != op.device):
          raise ValueError(f"core.remote device {op.device} is not the configured Ethernet peer of {card.name}")
    slots = {i:id(x.storage) for i,x in enumerate(args) if isinstance(x, Tensor)}
    inputs = tuple(self._versions.setdefault(k, TensorVersion(len(self._versions), 0)) for i,k in slots.items() if i < n_inputs)
    writes = dict.fromkeys(slots[v.buf.slot] for s in iter_stmts(ir.body) for v in s.write_views if v.buf.is_param)
    for i,k in slots.items():
      if k in self._temps: self._temps[k].last = len(self._launches)
      if k not in writes: continue
      if live and i < n_inputs and k not in self._temps: args[i].mem.check(write=True)
      for j in range(i):
        if slots.get(j) != k: continue
        a, b = args[i].mem, args[j].mem
        if a is None or (a.addr < b.addr+b.nbytes and b.addr < a.addr+a.nbytes):
          raise ValueError("overlapping writable kernel arguments")
    for k in writes:
      value = self._versions.setdefault(k, TensorVersion(len(self._versions), 0))
      self._versions[k] = TensorVersion(value.storage, value.version + 1)
    rec = GraphLaunch(name or ir.name, ir, tuple(args), tuple(sorted(config.items())), prog, inputs,
                      tuple(self._versions[k] for k in writes))
    self._launches.append(rec)
    return rec

  def exec(self, card:Card, prog:Program, args:bytes|Sequence[Mem|int|Param]=b"", *,
           reads:Sequence[Mem]=(), writes:Sequence[Mem]=(), timed:bool=False, name:str=""):
    for m in writes: m.check(write=True)
    for m in (*reads, *writes, *args):
      if isinstance(m, Mem):
        m.check()
        self._refs[id(m.root)] = m.root
    if not reads and not writes and not isinstance(args, (bytes, bytearray)):
      mems = tuple(_span(m) for m in args if isinstance(m, Mem))
      r_spans, w_spans = mems, mems
    else:
      r_spans, w_spans = tuple(_span(m) for m in reads), tuple(_span(m) for m in writes)
    self.ops.append(_Op("exec", card, "compute", timed, name or prog.name or "exec", (prog, args), r_spans, w_spans))

  def copy(self, dst:Mem|memoryview|bytearray, src:Mem|memoryview|bytearray, *,
           nbytes:int|None=None, via:str|None=None, max_links:int|None=None, timed:bool=False, name:str=""):
    for m in (dst, src):
      if isinstance(m, Mem):
        m.check(write=m is dst)
        if m.space == "l1": raise ValueError("transfer worker L1 using a kernel")
        self._refs[id(m.root)] = m.root
    def size(x): return x.nbytes if isinstance(x, Mem) else memoryview(x).nbytes
    count = nbytes if nbytes is not None else min(size(src), size(dst)) if isinstance(src, Mem) and isinstance(dst, Mem) else size(dst if isinstance(dst, Mem) else src)
    if not 0 < count <= min(size(src), size(dst)): raise ValueError("copy exceeds allocation")
    # Host <-> Card DRAM
    if not isinstance(dst, Mem) or not isinstance(src, Mem):
      cin = isinstance(dst, Mem)
      mem, raw = (dst, src) if cin else (src, dst)
      mv = memoryview(raw).cast("B")
      nb = mem.nbytes if nbytes is None else nbytes
      if mem.space == "host":
        if cin: mem.host[:nb] = mv[:nb]
        else: mv[:nb] = mem.host[:nb]
        return
      self.ops.append(_Op("copy_host", mem.card, "copy", timed, name or f"copy_{'h2d' if cin else 'd2h'}",
                          (cin, mem.addr, mv, nb), () if cin else (_span(mem),), (_span(mem),) if cin else ()))
      return
    nb = min(dst.nbytes, src.nbytes) if nbytes is None else nbytes
    # Same-card copy (DRAM<->DRAM or pinned-host<->DRAM)
    if dst.card is src.card:
      self.ops.append(_Op("copy_local", dst.card, "copy", timed, name or "copy_local",
                          (dst.addr, src.addr, nb), (_span(src),), (_span(dst),)))
      return
    # Cross-card copy: multi-link Ethernet, direct PCIe P2P, or autonomous zero-CPU shared pinned host ring
    if self.cluster is None:
      ring = SharedRing((src.card, dst.card))
      mode, info = "pcie", ring
    else:
      mode, info = self.cluster.transport(src.card, dst.card, via=via)
    if mode == "eth":
      links:list[EthLink] = info[:max_links] if max_links else info  # type: ignore[index]
      self.ops.append(_Op("link", src.card, "copy", timed, name or f"eth_send({len(links)}x)",
                          (True, src.addr, nb, [l.src_coord for l in links]), (_span(src),), ()))
      self.ops.append(_Op("link", dst.card, "copy", timed, name or f"eth_recv({len(links)}x)",
                          (False, dst.addr, nb, [l.dst_coord for l in links]), (), (_span(dst),)))
    elif mode == "p2p":
      peer_dst = int(info) + (dst.addr & ((1 << 56) - 1))  # type: ignore[arg-type]
      self.ops.append(_Op("copy_local", src.card, "copy", timed, name or "p2p_copy",
                          (peer_dst, src.addr, nb), (_span(src),), ()))
    else:
      ring:SharedRing = info  # type: ignore[assignment]
      self.ops.append(_Op("ring", src.card, "copy", timed, name or "pcie_ring_send",
                          (True, src.addr, nb, ring), (_span(src),), ()))
      self.ops.append(_Op("ring", dst.card, "copy", timed, name or "pcie_ring_recv",
                          (False, dst.addr, nb, ring), (), (_span(dst),)))

  def _plan(self, outputs=()):
    """Color inclusive launch intervals. L1 interference also requires a common worker."""
    from tinybh.kernel.emit import compile_tile_kernel
    from tinybh.kernel.trace import grid
    from tinybh.tensor import Tensor
    pinned = {id(x.storage) for x in _tensors(outputs)}
    pool, local = collections.defaultdict(list), []
    # Bind escaping results first. Their persistent L1 reservations reduce
    # the scratch budget of every launch, even those preceding their producer.
    for key,t in self._temps.items():
      x = t.tensor
      if key in pinned and not x.is_abstract:
        t.mem = Tensor.l1(x.shape, x.dtype, x.card, cores=x.core_mask).mem if x.core_mask else x.card.alloc_dram(x.nbytes)
    for key,t in self._temps.items():
      x = t.tensor
      card = None if x.is_abstract else x.card
      if key in pinned and card: continue
      if not x.core_mask:
        if card is None: continue
        available = pool[card, x.nbytes]
        prior = next((u for u in available if u.last < t.first), None)
        if prior: available.remove(prior)
        t.mem = prior.mem if prior else card.alloc_dram(x.nbytes)
        available.append(t)
        continue
      limits = card.l1_limits if card else (L1_END,)*grid().workers
      size = round_up(x.nbytes,64)
      top = min(self.l1_limit, min(v for i,v in enumerate(limits) if x.core_mask >> i & 1))
      for u in local:
        if not (x.core_mask & u.tensor.core_mask) or (card and card is not u.tensor.card): continue
        if u.last < t.first and key not in pinned and id(u.tensor.storage) not in pinned: continue
        if top > u.addr and top-size < u.addr+round_up(u.tensor.nbytes,64): top = u.addr
      t.addr = top - size
      if t.addr < DATA_BASE: raise L1Overflow("graph L1 temporaries do not fit")
      if card: t.mem = Mem(card, t.addr, x.nbytes, "l1")
      local.append(t)
      local.sort(key=lambda u:-u.addr)
    if any(t.tensor.core_mask for t in self._temps.values()):
      for i,rec in enumerate(self._launches):
        if (prog := rec.prog) is None: continue
        x = next(_tensors(rec.args), None)
        card = x.card if x and not x.is_abstract else None
        limits = [min(v,self.l1_limit) for v in (card.l1_limits if card else (L1_END,)*grid().workers)]
        ends = [0]*len(limits)
        for t in local:
          if card and card is not t.tensor.card: continue
          if not t.first <= i <= t.last and id(t.tensor.storage) not in pinned: continue
          for c in range(len(limits)):
            if t.tensor.core_mask >> c & 1:
              limits[c] = min(limits[c], t.addr)
              ends[c] = max(ends[c], t.addr+round_up(t.tensor.nbytes,64))
        if prog.scratch and any(e > l for e, l in zip(prog.scratch, limits)):
          prog = compile_tile_kernel(rec.kernel, l1_limit=tuple(limits))
        prog = replace(prog, reserved=tuple(ends))
        self._launches[i] = replace(rec, prog=prog)
    self._planned = len(self._launches)
    if VIZ:
      from tinybh.viz import record_graph
      record_graph(self)

  def compile(self, *, outputs=()) -> CompiledGraph:
    if self.is_offline: raise RuntimeError("cannot compile an offline CommandGraph for silicon; inspect graph.launches")
    from tinybh.tensor import Tensor
    if self._temps: self._plan(outputs)
    def resolve(x):
      if not isinstance(x, Tensor): return x
      if x.mem.space != "pending": return x.mem
      mem = self._temps[id(x.storage)].mem
      return mem if mem.nbytes == x.nbytes else mem.view(x.mem.addr, x.nbytes)
    built = CommandGraph(self.cluster)
    for op in self.ops:
      if op.kind == "launch":
        rec = self._launches[op.payload]
        built.exec(op.card, rec.prog, list(map(resolve, rec.args)), timed=op.timed, name=op.name)
      else: built.ops.append(op)
    for x in _tensors(outputs):
      if x.mem is not None and x.mem.space == "pending":
        x.mem = resolve(x)
        x.storage = x.mem.root
        x._certify(x.value_range,x.valid)
    compiled = CompiledGraph(built.ops, self.cluster, (*self._refs.values(), *built._refs.values()))
    return compiled

class DMACopier:
  """Zero-recompilation reusable DMA queue channel for fast pinned-host <-> DRAM transfers."""
  def __init__(self, card:Card, *, bounce_bytes:int=64 << 20, max_pkts:int=1024):
    self.card = card
    self.max_pkts = max(16, max_pkts)
    self.cmd = card.alloc_host(self.max_pkts * PKT_SIZE)
    self.bounce = card.alloc_host(round_up(max(4096, bounce_bytes), 4096))
    self._last = 0

  def close(self):
    self.cmd.free()
    self.bounce.free()

  def submit_copies(self, transfers:Sequence[tuple[int, int, int]], *, wait:bool=True):
    """Submit a batch of (dst_addr, src_addr, nbytes) PKT_COPY commands on card.copy_q."""
    ops:list[tuple[int, int, int]] = []
    for dst, src, nbytes in transfers:
      for off in range(0, nbytes, MAX_COPY):
        ops.append((dst + off, src + off, min(MAX_COPY, nbytes - off)))
    if not ops: return
    cap = self.max_pkts - 2
    mv = self.cmd.host.mv
    for start in range(0, len(ops), cap):
      batch = ops[start:start + cap]
      last_batch = (start + cap >= len(ops))
      self.card.wait_signal(self.card.tl, self._last, 0)
      seq = int(self.card.tl[1])
      n_pkts = len(batch) + 2
      mv[:n_pkts * PKT_SIZE] = bytes(n_pkts * PKT_SIZE)
      struct.pack_into("<IIQQ", mv, 0, PKT_WAIT, 0, self.card.timeline.addr, seq)
      for idx, (dst, src, nb) in enumerate(batch, 1):
        struct.pack_into("<IIQQI", mv, idx * PKT_SIZE, PKT_COPY, 0, dst, src, nb)
      struct.pack_into("<IIQQ", mv, (len(batch) + 1) * PKT_SIZE, PKT_SIGNAL, 0, self.card.timeline.addr, seq + 1)
      self.card.copy_q.submit(self.cmd.addr, n_pkts * PKT_SIZE)
      self._last = self.card.tl[1] = seq + 1
      if wait or not last_batch: self.card.sync()

  def _pack_waves(self, slices:Sequence[tuple[Mem, int, int]]):
    """Split (dram_mem, dram_off, nbytes) into 64B-aligned bounce-buffer waves."""
    cap = self.bounce.nbytes
    wave:list[tuple[int, int, int, int]] = []  # (dram_addr, bounce_off, host_off, nbytes)
    boff = hoff = 0
    for mem, doff, nbytes in slices:
      mem.check()
      if doff < 0 or nbytes < 0 or doff + nbytes > mem.nbytes:
        raise ValueError(f"DMA slice [{doff}:{doff+nbytes}] out of {mem.nbytes}")
      rem, cur = nbytes, doff
      while rem > 0:
        if boff >= cap:
          yield wave
          wave, boff = [], 0
        take = min(rem, cap - boff)
        wave.append((mem.addr + cur, boff, hoff, take))
        boff = round_up(boff + take, 64)
        hoff += take
        cur += take
        rem -= take
    if wave: yield wave

  def h2d(self, dst:Mem, src:bytes|bytearray|memoryview, *, offset:int=0, wait:bool=True):
    mv = memoryview(src).cast("B")
    self.scatter_h2d([(dst, offset, mv.nbytes)], mv, wait=wait)

  def d2h(self, src:Mem, dst:bytearray|memoryview, *, offset:int=0, nbytes:int|None=None):
    mv = memoryview(dst).cast("B")
    nb = mv.nbytes if nbytes is None else nbytes
    self.gather_d2h([(src, offset, nb)], mv[:nb])

  def scatter_h2d(self, slices:Sequence[tuple[Mem, int, int]], src:bytes|bytearray|memoryview, *, wait:bool=True):
    """Copy packed host bytes into multiple DRAM slices using batched zero-CPU PKT_COPY waves."""
    src_mv = memoryview(src).cast("B")
    bmv = self.bounce.host.mv
    waves = list(self._pack_waves(slices))
    for i, wave in enumerate(waves):
      self.card.wait_signal(self.card.tl, self._last, 0)
      xfers = []
      for daddr, boff, hoff, nb in wave:
        bmv[boff:boff + nb] = src_mv[hoff:hoff + nb]
        xfers.append((daddr, self.bounce.addr + boff, nb))
      self.submit_copies(xfers, wait=wait or (i + 1 < len(waves)))

  def gather_d2h(self, slices:Sequence[tuple[Mem, int, int]], dst:bytearray|memoryview):
    """Copy multiple DRAM slices into a packed host buffer using batched zero-CPU PKT_COPY waves."""
    dst_mv = memoryview(dst).cast("B")
    bmv = self.bounce.host.mv
    for wave in self._pack_waves(slices):
      xfers = [(self.bounce.addr + boff, daddr, nb) for daddr, boff, _, nb in wave]
      self.submit_copies(xfers, wait=True)
      for _, boff, hoff, nb in wave:
        dst_mv[hoff:hoff + nb] = bmv[boff:boff + nb]

  @staticmethod
  def gather_d2h_multi(copiers:Sequence[DMACopier], per_card_slices:Sequence[Sequence[tuple[Mem, int, int]]],
                       per_card_dst:Sequence[bytearray|memoryview]):
    """Run batched D2H gathers across multiple cards in parallel (e.g. TP=2)."""
    wave_iters = [list(c._pack_waves(sl)) for c, sl in zip(copiers, per_card_slices)]
    max_w = max((len(w) for w in wave_iters), default=0)
    dst_mvs = [memoryview(d).cast("B") for d in per_card_dst]
    for wi in range(max_w):
      active = []
      for idx, (c, waves) in enumerate(zip(copiers, wave_iters)):
        if wi >= len(waves): continue
        wave = waves[wi]
        xfers = [(c.bounce.addr + boff, daddr, nb) for daddr, boff, _, nb in wave]
        c.submit_copies(xfers, wait=False)
        active.append((idx, c, wave))
      for idx, c, wave in active:
        c.card.sync()
        bmv, dmv = c.bounce.host.mv, dst_mvs[idx]
        for _, boff, hoff, nb in wave: dmv[hoff:hoff + nb] = bmv[boff:boff + nb]

  @staticmethod
  def scatter_h2d_multi(copiers:Sequence[DMACopier], per_card_slices:Sequence[Sequence[tuple[Mem, int, int]]],
                        per_card_src:Sequence[bytes|bytearray|memoryview], *, wait:bool=True):
    """Run batched H2D scatters across multiple cards in parallel (e.g. TP=2)."""
    wave_iters = [list(c._pack_waves(sl)) for c, sl in zip(copiers, per_card_slices)]
    max_w = max((len(w) for w in wave_iters), default=0)
    src_mvs = [memoryview(s).cast("B") for s in per_card_src]
    for wi in range(max_w):
      last_w = (wi + 1 == max_w)
      active = []
      for idx, (c, waves) in enumerate(zip(copiers, wave_iters)):
        if wi >= len(waves): continue
        wave = waves[wi]
        c.card.wait_signal(c.card.tl, c._last, 0)
        bmv, smv = c.bounce.host.mv, src_mvs[idx]
        xfers = []
        for daddr, boff, hoff, nb in wave:
          bmv[boff:boff + nb] = smv[hoff:hoff + nb]
          xfers.append((daddr, c.bounce.addr + boff, nb))
        c.submit_copies(xfers, wait=False)
        active.append(c)
      if wait or not last_w:
        for c in active: c.card.sync()
