"""Replayable Blackhole command graphs: 64-byte CP/DMA streams, cross-queue deps, multi-card routing, and @jit."""
from __future__ import annotations
import collections, inspect, struct
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from typing import Any, Sequence
from tinybh.helpers import VIZ, round_up
from tinybh.runtime.abi import (ARG_BYTES, DATA_BASE, EXEC_INDIRECT, INLINE_BYTES, L1_END, L1Overflow, LINK_ASYNC,
                                MAX_COPY, PKT_COPY, PKT_EXEC, PKT_LINK, PKT_SIGNAL, PKT_SIZE, PKT_TIMESTAMP, PKT_WAIT,
                                PROG_EXCHANGE, Program, STAGE_CHUNK, STAGE_SLOTS, WALL_CLOCK_HZ)
from tinybh.runtime.card import Card, Mem
from tinybh.runtime.cluster import Cluster, EthLink, SharedRing, pcie_pair
from tinybh.runtime.grid import Grid, detect_grid

@dataclass(frozen=True, slots=True)
class Param:
  """Patchable argument slot for replayable CompiledGraphs."""
  name: str
  fmt: str = "Q"  # "Q" for 64-bit buffer address (Mem or int), "i"/"I"/"f" for scalars
  offset: int = 0

@dataclass(frozen=True, slots=True)
class TensorVersion:
  storage: int
  version: int

@dataclass(frozen=True, slots=True)
class GraphLaunch:
  """One traced kernel invocation or tensor transfer retained on a CommandGraph."""
  name: str
  kernel: Any
  args: tuple[Any, ...]
  config: tuple[tuple[str, Any], ...] = ()
  prog: Program | None = None
  inputs: tuple[TensorVersion, ...] = ()
  outputs: tuple[TensorVersion, ...] = ()

@dataclass(frozen=True, slots=True)
class _Op:
  kind: str          # exec, launch, shard, copy_local, copy_host, link, ring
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
    self.queues, self.ranges = queues, collections.defaultdict(list)

  def access(self, card:Card, accesses:Sequence[tuple[str, int, int, bool]], tag:int) -> list[int]:
    waits = []
    for sp, lo, hi, wr in accesses:
      key = (card, sp)
      waits.extend(t for a, b, was_wr, t in self.ranges[key] if a < hi and lo < b and (wr or was_wr))
      if wr:
        self.ranges[key] = [(x, y, w, t) for a, b, w, t in self.ranges[key]
                            for x, y in ((a, min(b, lo)), (max(a, hi), b)) if x < y]
      else:
        self.ranges[key] = [r for r in self.ranges[key] if r[:3] != (lo, hi, False) or self.queues[r[3]] != self.queues[tag]]
      self.ranges[key].append((lo, hi, wr, tag))
    return list(dict.fromkeys(waits))

def _pack_args(args:bytes|Sequence[Mem|int|Param]) -> tuple[bytes, list[tuple[int, str, str, int]]]:
  if isinstance(args, (bytes, bytearray, memoryview)): return bytes(args).ljust(max(8, round_up(len(args), 8)), b"\0"), []
  buf, patches = bytearray(), []
  for a in args:
    if isinstance(a, Mem): buf += bytes(round_up(len(buf), 8) - len(buf)) + struct.pack("<Q", a.addr)
    elif isinstance(a, Param):
      sz = struct.calcsize("<" + a.fmt)
      off = round_up(len(buf), sz)
      buf += bytes(off - len(buf) + sz)
      patches.append((off, a.name, a.fmt, a.offset))
    elif isinstance(a, (float, int)):
      buf += bytes(round_up(len(buf), 4) - len(buf)) + struct.pack("<f" if isinstance(a, float) else "<i", a)
    else: raise TypeError(f"unsupported kernarg {type(a).__name__}")
  return bytes(buf).ljust(max(8, round_up(len(buf), 8)), b"\0"), patches

class _Stream:
  """One 64-byte-packet command buffer for one (Card, queue) stream."""
  def __init__(self, card:Card):
    self.card, self.blob = card, bytearray()
    self.patches: list[tuple[int, str, str, int]] = []
    self.indirect: list[tuple[int, bytes, list[tuple[int, str, str, int]]]] = []
    self.ring_pos, self.feeds = collections.Counter(), []
    self.l1_ends = [0] * len(card.workers)
    self.timeline = self.pkt("IIQQ", PKT_WAIT, 0, card.timeline.addr, 0) + 16
    self.signal: int | None = None

  def pkt(self, fmt:str, *words:int, size:int=PKT_SIZE) -> int:
    off = len(self.blob)
    self.blob += struct.pack("<" + fmt, *words).ljust(round_up(size, PKT_SIZE), b"\0")
    return off

  def _addr(self, a:int|Param, off:int, pkt_off:int, field_off:int) -> int:
    if isinstance(a, Param):
      self.patches.append((pkt_off + field_off, a.name, "Q", a.offset + off))
      return 0
    return a + off

  def add_exec(self, prog:Program, args:bytes|Sequence[Mem|int|Param], programs:dict[tuple[Card, int], Mem]):
    active = prog.cores or len(self.card.workers)
    if active > len(self.card.workers): raise ValueError(f"{prog.name} needs {active} cores, {self.card.name} has {len(self.card.workers)}")
    ends = prog.scratch or (prog.l1_end,) * active
    self.card.check_l1(ends, prog.name)
    for i in range(active): self.l1_ends[i] = max(self.l1_ends[i], ends[i])
    for i, end in enumerate(prog.reserved): self.l1_ends[i] = max(end, self.l1_ends[i])
    if (key := (self.card, prog.pid)) not in programs:
      lib = self.card.alloc_host(len(prog.image))
      lib.host[:] = prog.image
      programs[key] = lib
    lib = programs[key]
    arg_bytes, rel = _pack_args(args)
    if len(arg_bytes) > ARG_BYTES: raise ValueError(f"{prog.name} kernargs {len(arg_bytes)} B > {ARG_BYTES} B")
    if len(arg_bytes) <= INLINE_BYTES:
      start = self.pkt("IIQIIQ", PKT_EXEC, len(arg_bytes), lib.addr, len(prog.image), 0, prog.pid, size=32 + len(arg_bytes)) + 32
      self.blob[start:start + len(arg_bytes)] = arg_bytes
      self.patches.extend((start + off, n, fmt, aoff) for off, n, fmt, aoff in rel)
    else:
      ptr = self.pkt("IIQIIQQ", PKT_EXEC, len(arg_bytes), lib.addr, len(prog.image), EXEC_INDIRECT, prog.pid, 0) + 32
      self.indirect.append((ptr, arg_bytes, rel))

  def add_copy_local(self, dst:int|Param, src:int|Param, nbytes:int):
    for off in range(0, nbytes, MAX_COPY):
      p = len(self.blob)
      self.pkt("IIQQI", PKT_COPY, 0, self._addr(dst, off, p, 8), self._addr(src, off, p, 16), min(MAX_COPY, nbytes - off))

  def add_copy_host(self, cin:bool, dram:int|Param, host_mv:memoryview, nbytes:int):
    ctl = self.card.stagectl.addr
    for off in range(0, nbytes, STAGE_CHUNK):
      n, nb = STAGE_SLOTS + len(self.feeds), min(nbytes - off, STAGE_CHUNK)
      slot = self.card.stage.addr + (n % STAGE_SLOTS) * STAGE_CHUNK
      self.pkt("IIQQ", PKT_WAIT, 0, ctl, n + 1 if cin else n + 1 - STAGE_SLOTS)
      p = len(self.blob)
      self.pkt("IIQQI", PKT_COPY, 0, self._addr(dram, off, p, 8) if cin else slot, slot if cin else self._addr(dram, off, p, 16), nb)
      self.pkt("IIQQ", PKT_SIGNAL, 0, ctl + 8, n + 1)
      self.feeds.append((cin, host_mv, off, nb))

  def add_link(self, send:bool, dram:int|Param, nbytes:int, eth_coords:Sequence[int]):
    k = 1 if nbytes < 65536 else len(eth_coords)
    chunk = nbytes if k == 1 else round_up(nbytes // k, 4096)
    slices = [(off, min(chunk, nbytes - off), eth_coords[i]) for i, off in enumerate(range(0, nbytes, chunk)) if i < k]
    if slices[-1][0] + slices[-1][1] < nbytes: slices[-1] = (slices[-1][0], nbytes - slices[-1][0], slices[-1][2])
    waves = max((sz + MAX_COPY - 1) // MAX_COPY for _, sz, _ in slices)
    for w in range(waves):
      wave = [(bo + w * MAX_COPY, min(MAX_COPY, sz - w * MAX_COPY), ec) for bo, sz, ec in slices if w * MAX_COPY < sz]
      for idx, (off, nb, ec) in enumerate(wave):
        flags = int(send) | (0 if k == 1 or (w == waves - 1 and idx == len(wave) - 1) else LINK_ASYNC)
        p = len(self.blob)
        self.pkt("IIQII", PKT_LINK, flags, self._addr(dram, off, p, 8), nb, ec)

  def add_ring(self, send:bool, dram:int|Param, nbytes:int, ring:SharedRing):
    prod, cons = ring.prod_addr(self.card), ring.cons_addr(self.card)
    for off in range(0, nbytes, ring.slot_bytes):
      i = self.ring_pos[ring]; self.ring_pos[ring] += 1
      nb, slot = min(ring.slot_bytes, nbytes - off), ring.slot_addr(self.card, i)
      if send and i >= ring.slots: self.pkt("IIQQ", PKT_WAIT, 0, cons, i - ring.slots + 1)
      elif not send: self.pkt("IIQQ", PKT_WAIT, 0, prod, i + 1)
      p = len(self.blob)
      self.pkt("IIQQI", PKT_COPY, 0, slot if send else self._addr(dram, off, p, 8), self._addr(dram, off, p, 16) if send else slot, nb)
      self.pkt("IIQQ", PKT_SIGNAL, 0, prod if send else cons, i + 1)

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
    self.pkt_bytes, ptrs = len(self.blob), []
    for ptr, data, rel in self.indirect:
      start = round_up(len(self.blob), 64)
      self.blob += bytes(start - len(self.blob)) + data
      self.patches.extend((start + off, n, fmt, aoff) for off, n, fmt, aoff in rel)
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
      if isinstance(v, Mem): v.check(); v = v.addr + aoff
      elif fmt == "Q": v = int(v) + aoff
      struct.pack_into("<" + fmt, self.mv, at, v)

class CompiledGraph:
  """Replayable pinned command buffers across one or more Blackhole cards."""
  def __init__(self, ops:list[_Op], cluster:Cluster|None, refs=()):
    self.ops, self.refs = ops, tuple(refs)
    self.cards = list(dict.fromkeys(op.card for op in ops))
    exchanges = collections.defaultdict(list)
    for op in ops:
      if op.kind == "exec" and (prog := op.payload[0]).flags & PROG_EXCHANGE:
        exchanges[op.card].append((prog.cores, *prog.exchange))
    self.peers = {c: c.exchange_peer for c in exchanges}
    for c, peer in self.peers.items():
      if peer is None or self.peers.get(peer) is not c or exchanges.get(peer) != exchanges[c]:
        raise ValueError("LINK needs a matched pair of cards with identical worker counts, transfer sizes and rounds")
    self.programs: dict[tuple[Card, int], Mem] = {}
    self.rings: list[SharedRing] = []
    keys = [(op.card, op.queue) for op in ops]
    self.streams = {k: _Stream(k[0]) for k in dict.fromkeys(keys)}
    self.last = dict.fromkeys(self.cards, 0)
    self.viz_level = int(VIZ.value)
    timed_cnt = collections.Counter(op.card for op in ops if op.timed or self.viz_level >= 1)
    self.slots = {c: c.alloc_host(32 + 16 * timed_cnt[c]) for c in self.cards}
    self.stamps, self.viz_stamps, slot_pos = [], [], dict.fromkeys(self.cards, 32)
    deps = _Deps(keys)
    waits = [{keys[t]: t for t in sorted(deps.access(op.card, [(*s, False) for s in op.reads] + [(*s, True) for s in op.writes], i))
              if keys[t] != keys[i]} for i, op in enumerate(ops)]
    ends = {k: i for i, k in enumerate(keys)}
    signals = {t for w in waits for t in w.values()} | {ends[c, "copy"] for c in self.cards if (c, "compute") in ends and (c, "copy") in ends}
    for i, (op, k) in enumerate(zip(ops, keys)):
      c, qname = k
      q, sl = self.streams[k], self.slots[c]
      for (_, other), t in waits[i].items(): q.pkt("IIQQ", PKT_WAIT, 0, sl.addr + (16 if other == "compute" else 0), t + 1)
      want_ts = op.timed or self.viz_level >= 1
      if want_ts:
        off, pmc_buf, pmc_names, pmc_active = slot_pos[c], None, (), 0
        slot_pos[c] += 16
        if op.timed: self.stamps.append((op.name, c, off // 8))
        if self.viz_level >= 2 and op.kind == "exec":
          from tinybh.tools import pmc
          if not (pmc_names := getattr(c, "_pmc_names", ())):
            pmc_names = pmc.configure(c); setattr(c, "_pmc_names", pmc_names)
          pmc_active = op.payload[0].cores or len(c.workers)
          pmc_buf = c.alloc_host(pmc_active * pmc.row_bytes(pmc_names))
        if self.viz_level >= 1: self.viz_stamps.append((op, c, off // 8, pmc_buf, pmc_active, pmc_names))
        q.pkt("IIQQ", PKT_TIMESTAMP, 0, sl.addr + off, pmc_buf.addr if pmc_buf is not None else 0)
      if op.kind == "exec": q.add_exec(*op.payload, self.programs)
      elif op.kind == "shard":
        dst, groups = op.payload
        for src, ids in groups:
          for cid in ids:
            if id(dst.root) not in c.l1_allocs: q.l1_ends[cid] = max(q.l1_ends[cid], dst.addr + dst.nbytes)
            q.add_copy_local((1 << 62) | (c.grid.core_noc(cid) << 32) | dst.addr, src, dst.nbytes)
      elif op.kind == "copy_local": q.add_copy_local(*op.payload)
      elif op.kind == "copy_host": q.add_copy_host(*op.payload)
      elif op.kind == "link": q.add_link(*op.payload)
      elif op.kind == "ring":
        if (ring := op.payload[3]) not in self.rings: self.rings.append(ring)
        q.add_ring(*op.payload)
      if want_ts: q.pkt("IIQQ", PKT_TIMESTAMP, 0, sl.addr + off + 8, 0)
      if i in signals: q.pkt("IIQQ", PKT_SIGNAL, 0, sl.addr + (16 if qname == "compute" else 0), i + 1)
    for c in self.cards:
      q = self.streams[c, "compute" if (c, "compute") in ends else "copy"]
      if (c, "compute") in ends and (c, "copy") in ends: q.pkt("IIQQ", PKT_WAIT, 0, self.slots[c].addr, ends[c, "copy"] + 1)
      q.signal = q.pkt("IIQQ", PKT_SIGNAL, 0, c.timeline.addr, 0) + 16
    for q in self.streams.values(): q.finish()

  def run(self, patches:dict[str, Any]|None=None, *, wait:bool=False):
    if any(c.exchange_peer is not peer for c, peer in self.peers.items()): raise ValueError("LINK peer changed since compilation")
    if any(m._freed for m in self.refs): raise ValueError("graph replay references freed device memory")
    for c in self.cards:
      c.wait_signal(c.tl, self.last[c], 0)
      self.slots[c].host[:32] = bytes(32)
    for r in self.rings:
      for c in r.cards: c.sync()
      r.reset()
    for (c, _), q in self.streams.items():
      if any(q.l1_ends): c.check_l1(q.l1_ends, "graph replay")
      q.patch(int(c.tl[1]), patches)
    for (c, qname), q in self.streams.items():
      (c.compute if qname == "compute" else c.copy_q).submit(q.mem.addr, q.pkt_bytes)
    for c in self.cards: self.last[c] = c.tl[1] = int(c.tl[1]) + 1
    for q in self.streams.values():
      if q.feeds: q.feed()
    if wait or self.viz_level >= 1:
      for c in self.cards: c.sync()
    if self.viz_level >= 1 and self.viz_stamps:
      from tinybh.tools import pmc
      from tinybh.tools.viz import record_event
      for op, c, qidx, pbuf, n_act, pnames in self.viz_stamps:
        mv = self.slots[c].host.view(fmt="Q").mv
        us = (int(mv[qidx + 1]) - int(mv[qidx])) / WALL_CLOCK_HZ
        prog = op.payload[0] if op.kind == "exec" else None
        prows = bytes(pbuf.host[:n_act * pmc.row_bytes(pnames)]) if pbuf is not None else b""
        record_event(c.name, op.kind, op.name, prog.pid if prog else 0, (prog.cores or len(c.workers)) if prog else 0, us, pnames, prows)

  def timings_us(self) -> list[tuple[str, float]]:
    for c in self.cards: c.sync()
    return [(n, (int((mv := self.slots[c].host.view(fmt="Q").mv)[q + 1]) - int(mv[q])) / WALL_CLOCK_HZ) for n, c, q in self.stamps]

@dataclass
class _Temp:
  tensor: Any
  device: Card | tuple[int, Grid]
  first: int
  last: int
  mem: Mem | None = None
  addr: int = 0

def _tensors(v):
  from tinybh.runtime.tensor import Tensor
  if isinstance(v, Tensor): yield v
  elif isinstance(v, (tuple, list, dict)):
    for x in (v.values() if isinstance(v, dict) else v): yield from _tensors(x)

def _swap(v, m:dict[int, Any]):
  if id(v) in m: return m[id(v)]
  if isinstance(v, tuple): return tuple(_swap(x, m) for x in v)
  if isinstance(v, list): return [_swap(x, m) for x in v]
  return {k: _swap(x, m) for k, x in v.items()} if isinstance(v, dict) else v

_capture = ContextVar("command_graph", default=None)

def jit(f=None, *, dynamic:Sequence[str|int]=()):
  """Capture a step on first use and replay patched command buffers without recompiling.
  Live Tensor args are auto-patched by address; `dynamic` names/indices bind runtime s32 Params."""
  if f is None: return lambda fn: jit(fn, dynamic=dynamic)
  sig, dyn, cache = inspect.signature(f), set(dynamic), {}

  @wraps(f)
  def call(*args, **kwargs):
    if _capture.get() is not None: return f(*args, **kwargs)
    from tinybh.runtime.tensor import Tensor
    bound = sig.bind(*args, **kwargs); bound.apply_defaults()
    key_parts, patches, seen_roots, mem_slots, root_slots, ret_map = [], {}, {}, {}, {}, {}
    orig_args = dict(bound.arguments)
    for idx, (pname, val) in enumerate(orig_args.items()):
      if isinstance(val, Tensor) and not val.is_abstract:
        val.mem.check()
        rid = id(val.mem.root)
        if rid in seen_roots:
          alias, slot = seen_roots[rid]
          off = val.mem.addr - val.mem.root.addr
          root_slots[rid], patches[slot] = (slot, val.mem.root.addr), val.mem.root
        else:
          alias, slot, off = len(seen_roots), f"__t{len(seen_roots)}", 0
          seen_roots[rid] = (alias, slot)
          mem_slots[id(val.mem)] = root_slots[rid] = (slot, val.mem.addr)
          patches[slot] = val.mem
        key_parts.append((pname, "T", val.shape, val.dtype, val.space, val.layout, val.core_mask, val.valid, val.card, alias, off))
        ret_map[id(val)] = pname
      elif (pname in dyn or idx in dyn) and type(val) is int:
        key_parts.append((pname, "I"))
        patches[pname] = val
        bound.arguments[pname] = Param(pname, "i")
      else: key_parts.append((pname, "V", val))
    if (key := tuple(key_parts)) not in cache:
      graph = CommandGraph(temporary=True)
      token = _capture.set(graph)
      try: out = f(*bound.args, **bound.kwargs)
      finally: _capture.reset(token)
      if graph.is_offline and graph._temps: graph._plan(out)
      compiled = None if graph.is_offline else graph.compile(outputs=out, _inputs=(mem_slots, root_slots))
      cache[key] = (graph, compiled, out, ret_map)
    graph, compiled, out, orig_ret = cache[key]
    call.graph, call.compiled, call.result = graph, compiled, out
    if compiled: compiled.run(patches or None, wait=True)
    return _swap(out, {oid: orig_args[p] for oid, p in orig_ret.items()}) if orig_ret else out
  call.graph = call.compiled = call.result = None
  call.cache = cache
  return call

class CommandGraph:
  """Builder for Blackhole compute & multi-device copy graphs (live or offline)."""
  def __init__(self, cluster:Cluster|None=None, *, l1_limit:int=L1_END, grid:Grid|None=None,
               compile_kernels:bool=True, temporary:bool=False):
    self.cluster, self.l1_limit, self.compile_kernels, self._temporary = cluster, l1_limit, compile_kernels, temporary
    self.grid = grid or (cluster.cards[0].grid if cluster and cluster.cards else detect_grid())
    self.ops: list[_Op] = []
    self._launches: list[GraphLaunch] = []
    self._planned, self._versions, self._temps, self._refs = 0, {}, {}, {}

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

  def _device(self, x):
    return x.card if not x.is_abstract else (t.device if (t := self._temps.get(id(x.storage))) else (0, self.grid))

  def _temp(self, device, shape, dtype, layout, cores):
    from tinybh.dtype import AddrSpace
    from tinybh.runtime.tensor import Tensor, storage_bytes
    grid = device[1] if isinstance(device, tuple) else device.grid
    if cores is not None and not 0 < cores < 1 << grid.workers: raise ValueError("invalid graph worker mask")
    mem = None if isinstance(device, tuple) else Mem(device, 0, storage_bytes(shape, dtype), "pending")
    t = Tensor(mem, shape, dtype, AddrSpace.LOCAL if cores else AddrSpace.GLOBAL, layout=layout, cores=cores)
    self._temps[id(t.storage)] = _Temp(t, device, len(self._launches), len(self._launches))
    return t

  def from_numpy(self, arr, dtype=None, device=0, **kwargs):
    """Snapshot a host upload for graph replay."""
    from tinybh.runtime.cluster import get_card
    from tinybh.runtime.tensor import Tensor
    data, spec = Tensor.pack_numpy(arr, dtype, **kwargs)
    if self.is_offline: raise ValueError("cannot upload into an offline graph")
    card = get_card(device)
    dst = self._temp(card, spec.shape, spec.dtype, spec.layout, None)
    dst.valid = spec.valid
    self._record("upload", None, (data.tobytes(), dst), (), None, 1, (1,), card, False)
    return dst

  def shard_l1(self, src, cards, select, *, dtype=None, layout=None, tilize=False):
    """Record per-card L1 scatter; pass returned temporaries to compile(outputs=...) to keep them persistent."""
    from tinybh.dtype import AddrSpace, dtypes
    from tinybh.runtime.cluster import get_card
    from tinybh.runtime.tensor import ShardPlan, Tensor
    cards = tuple(c if isinstance(c, Grid) else get_card(c) for c in cards)
    offline = all(isinstance(c, Grid) for c in cards)
    if not cards or (not offline and (any(isinstance(c, Grid) for c in cards) or len(set(cards)) != len(cards))):
      raise ValueError("expected grids or distinct cards")
    if (offline and self.ops) or (not offline and self.is_offline): raise ValueError("cannot mix live and offline graphs")
    if isinstance(src, Tensor):
      if tilize or src.space != AddrSpace.GLOBAL or dtype not in (None, src.dtype) or layout not in (None, src.layout):
        raise ValueError("expected a dense DRAM tensor with matching dtype and layout")
      if src.is_abstract != offline or (not offline and cards != (src.card,)): raise ValueError("use a local DRAM source per card")
      if not offline and id(src.storage) not in self._temps: src.mem.check()
      shape, dtype, layout = src.shape, src.dtype, src.layout
    else: shape = tuple(src.get_shape()) if hasattr(src, "get_shape") else src.shape
    if dtype in dtypes.bfps: raise ValueError("shard packed BFP as explicit storage bytes")
    out = []
    for rank, device in enumerate(cards):
      card, plan = (None if offline else device), ShardPlan.build(device if offline else device.grid, rank, select)
      if not plan.groups: out.append(None); continue
      local = plan.local_shape(shape)
      if isinstance(src, Tensor):
        if src.valid and len(local) < len(src.valid.extent) + 2: raise ValueError("cannot split a padded matrix")
        spec, data = replace(src.arg_spec(), shape=local), src
      else:
        data = []
        for key, _ in plan.groups:
          a, spec = Tensor.pack_numpy(src[key], dtype, layout=layout, tilize=tilize)
          if spec.logical_shape != local: raise ValueError("unexpected shard shape")
          if card is not None:
            buf = card.alloc_host(a.nbytes); buf.host[:] = memoryview(a).cast("B"); data.append(buf)
      dst = self._temp((plan.rank, device) if offline else card, spec.shape, spec.dtype, spec.layout, plan.mask)
      dst.valid = spec.valid
      self._record("shard_l1", plan, (data, dst), (), None, 1, (1,), card, False)
      out.append(dst)
    return tuple(out)

  def launch(self, fn:Any, *args:Any, timed:bool=False, name:str="", **config:Any) -> GraphLaunch:
    """Record a @kernel launch; compiles & enqueues live if Tensors have Mem, else offline."""
    from tinybh.runtime.tensor import Tensor
    if any(not isinstance(x, (Tensor, Param)) and type(x) is not int for x in args):
      raise TypeError("launch expects tensors and integer parameters. Use kernel.compile() for specs")
    tensors = [x for x in args if isinstance(x, Tensor)]
    live = [x for x in tensors if not x.is_abstract]
    if live and len(live) != len(tensors): raise ValueError(f"{getattr(fn, 'name', fn)}: cannot mix live and abstract Tensors")
    if (self.ops and not live) or (live and self.is_offline): raise ValueError("cannot mix offline and live graph launches")
    if any(isinstance(x, Param) and (x.fmt != "i" or x.offset) for x in args): raise TypeError("kernel parameters require signed 32-bit integer slots")
    specs = tuple(x.arg_spec() if isinstance(x, Tensor) else (0 if isinstance(x, Param) else x) for x in args)
    card = live[0].card if live else None
    for x in live:
      if id(x.storage) not in self._temps: x.mem.check()
    if len({self._device(t) for t in tensors if live or id(t.storage) in self._temps}) > 1: raise ValueError("a kernel launch must use a single card")
    if live or self.compile_kernels:
      limit = self.l1_limit if card is None else tuple(min(self.l1_limit, end) for end in card.l1_limits)
      ir, prog = fn.build(*specs, l1_limit=limit, **config)
    else: ir, prog = fn.trace(*specs, **config), None
    n_inputs = len(args)
    if n_inputs != len(ir.params) - len(ir.outputs): raise TypeError(f"{ir.name}: missing kernel arguments")
    owner = next((x for x in tensors if id(x.storage) in self._temps), tensors[0] if tensors else None)
    for b in ir.params[n_inputs:]:
      res = getattr(b, "result", None) or b
      if owner is not None and (b.l1 or self._temporary):
        t = self._temp(self._device(owner), b.public_shape, b.dtype, res.layout, b.core_mask)
      elif owner is None or owner.is_abstract: t = Tensor.abstract(b.public_shape, b.dtype, space=b.space, layout=res.layout, cores=b.core_mask)
      else: t = Tensor.empty(b.public_shape, b.dtype, owner.card, layout=res.layout)
      t.valid = getattr(res, "valid", None)
      args += (t,)
    return self._record(name or ir.name, ir, args, tuple(sorted(config.items())), prog, n_inputs,
                        ir.written_param_slots() if hasattr(ir, "written_param_slots") else range(n_inputs, len(args)), card, timed)

  def _record(self, name, ir, args, config, prog, n_inputs, written_slots, card, timed):
    from tinybh.runtime.tensor import Tensor
    slots = {i: id(x.storage) for i, x in enumerate(args) if isinstance(x, Tensor)}
    inputs = tuple(self._versions.setdefault(k, TensorVersion(len(self._versions), 0)) for i, k in slots.items() if i < n_inputs)
    writes = dict.fromkeys(slots[s] for s in written_slots if s in slots)
    for i, k in slots.items():
      if k in self._temps: self._temps[k].last = len(self._launches)
      if k not in writes: continue
      if card is not None and i < n_inputs and k not in self._temps: args[i].mem.check()
      for j in range(i):
        if slots.get(j) != k: continue
        a, b = args[i].mem, args[j].mem
        if a is None or (a.addr < b.addr + b.nbytes and b.addr < a.addr + a.nbytes): raise ValueError("overlapping writable kernel arguments")
    for k in writes:
      v = self._versions.setdefault(k, TensorVersion(len(self._versions), 0))
      self._versions[k] = TensorVersion(v.storage, v.version + 1)
    rec = GraphLaunch(name, ir, tuple(args), config, prog, inputs, tuple(self._versions[k] for k in writes))
    if card is not None: self.ops.append(_Op("launch", card, "compute", timed, name, len(self._launches)))
    self._launches.append(rec)
    return rec

  def exec(self, card:Card, prog:Program, args:bytes|Sequence[Mem|int|Param]=b"", *,
           reads:Sequence[Mem]=(), writes:Sequence[Mem]=(), timed:bool=False, name:str=""):
    for m in (*reads, *writes, *args):
      if isinstance(m, Mem): m.check(); self._refs[id(m.root)] = m.root
    if not reads and not writes and not isinstance(args, (bytes, bytearray)):
      r_spans = w_spans = tuple(_span(m) for m in args if isinstance(m, Mem))
    else: r_spans, w_spans = tuple(_span(m) for m in reads), tuple(_span(m) for m in writes)
    if prog.l1_end > DATA_BASE: w_spans += (("l1", DATA_BASE, prog.l1_end),)
    self.ops.append(_Op("exec", card, "compute", timed, name or prog.name or "exec", (prog, args), r_spans, w_spans))

  def _make_copy(self, dst, src, *, nbytes=None, via=None, max_links=None, timed=False, name="") -> list[_Op]:
    for m in (dst, src):
      if isinstance(m, Mem):
        m.check()
        if m.space == "l1": raise ValueError("use shard_l1 for worker L1 uploads")
        self._refs[id(m.root)] = m.root
    if not isinstance(dst, Mem) and not isinstance(src, Mem): raise TypeError("copy requires a device allocation")
    size = lambda x: x.nbytes if isinstance(x, Mem) else memoryview(x).nbytes
    nb = min(m.nbytes for m in (src, dst) if isinstance(m, Mem)) if nbytes is None else nbytes
    if not 0 < nb <= min(size(src), size(dst)): raise ValueError("copy exceeds allocation")
    if not isinstance(dst, Mem) or not isinstance(src, Mem):
      cin = isinstance(dst, Mem)
      mem, mv = (dst, memoryview(src).cast("B")) if cin else (src, memoryview(dst).cast("B"))
      if mem.space == "host":
        if cin: mem.host[:nb] = mv[:nb]
        else: mv[:nb] = mem.host[:nb]
        return []
      return [_Op("copy_host", mem.card, "copy", timed, name or f"copy_{'h2d' if cin else 'd2h'}",
                  (cin, mem, mv, nb), () if cin else (_span(mem),), (_span(mem),) if cin else ())]
    if dst.card is src.card:
      return [_Op("copy_local", dst.card, "copy", timed, name or "copy_local", (dst, src, nb), (_span(src),), (_span(dst),))]
    mode, info = (self.cluster or pcie_pair(src.card, dst.card)).transport(src.card, dst.card, via=via)
    if mode == "eth":
      links: list[EthLink] = info[:max_links] if max_links else info  # type: ignore[index]
      return [_Op("link", src.card, "copy", timed, name or f"eth_send({len(links)}x)", (True, src, nb, [l.src_coord for l in links]), (_span(src),), ()),
              _Op("link", dst.card, "copy", timed, name or f"eth_recv({len(links)}x)", (False, dst, nb, [l.dst_coord for l in links]), (), (_span(dst),))]
    ring: SharedRing = info  # type: ignore[assignment]
    return [_Op("ring", src.card, "copy", timed, name or "pcie_ring_send", (True, src, nb, ring), (_span(src),), ()),
            _Op("ring", dst.card, "copy", timed, name or "pcie_ring_recv", (False, dst, nb, ring), (), (_span(dst),))]

  def copy(self, dst:Mem|memoryview|bytearray, src:Mem|memoryview|bytearray, *,
           nbytes:int|None=None, via:str|None=None, max_links:int|None=None, timed:bool=False, name:str=""):
    self.ops.extend(self._make_copy(dst, src, nbytes=nbytes, via=via, max_links=max_links, timed=timed, name=name))

  def _plan(self, outputs=()):
    """Color inclusive launch intervals for graph-local DRAM & L1 temporaries."""
    from tinybh.runtime.tensor import Tensor
    pinned, pool, local = {id(x.storage) for x in _tensors(outputs)}, collections.defaultdict(list), []
    for key, t in self._temps.items():
      x = t.tensor
      if key in pinned and not x.is_abstract and x.mem.space == "pending":
        t.mem = Tensor.l1(x.shape, x.dtype, x.card, cores=x.core_mask).mem if x.core_mask else x.card.alloc_dram(x.nbytes)
    for key, t in self._temps.items():
      x, card = t.tensor, None if t.tensor.is_abstract else t.tensor.card
      if card and (key in pinned or x.mem.space != "pending"): continue
      if not x.core_mask:
        if card is None: continue
        avail = pool[card, x.nbytes]
        if (prior := next((u for u in avail if u.last < t.first), None)): avail.remove(prior)
        t.mem = prior.mem if prior else card.alloc_dram(x.nbytes)
        avail.append(t)
        continue
      limits = card.l1_limits if card else (L1_END,) * t.device[1].workers
      size = round_up(x.nbytes, 64)
      top = min(self.l1_limit, min(v for i, v in enumerate(limits) if (x.core_mask >> i) & 1))
      for u in local:
        if not (x.core_mask & u.tensor.core_mask) or t.device != u.device: continue
        if u.last < t.first and key not in pinned and id(u.tensor.storage) not in pinned: continue
        if top > u.addr and top - size < u.addr + round_up(u.tensor.nbytes, 64): top = u.addr
      t.addr = top - size
      if t.addr < DATA_BASE: raise L1Overflow("graph L1 temporaries do not fit")
      if card: t.mem = Mem(card, t.addr, x.nbytes, "l1")
      local.append(t); local.sort(key=lambda u: -u.addr)
    if any(t.tensor.core_mask for t in self._temps.values()):
      for i, rec in enumerate(self._launches):
        if (prog := rec.prog) is None: continue
        device = next((self._device(x) for x in _tensors(rec.args) if not x.is_abstract or id(x.storage) in self._temps), (0, self.grid))
        limits = [self.l1_limit] * device[1].workers if isinstance(device, tuple) else [min(v, self.l1_limit) for v in device.l1_limits]
        if len(prog.scratch) > len(limits): raise ValueError(f"{rec.name}: scratch exceeds worker count")
        ends = [0] * len(limits)
        for t in local:
          if device != t.device or (not t.first <= i <= t.last and id(t.tensor.storage) not in pinned): continue
          for c in range(len(limits)):
            if (t.tensor.core_mask >> c) & 1:
              limits[c], ends[c] = min(limits[c], t.addr), max(ends[c], t.addr + round_up(t.tensor.nbytes, 64))
        if any(e > l for e, l in zip(prog.scratch, limits)) and hasattr(rec.kernel, "recompile"):
          prog = rec.kernel.recompile(l1_limit=tuple(limits))
        if any(e > l for e, l in zip(prog.scratch, limits)): raise L1Overflow(f"{rec.name}: scratch overlaps live graph storage")
        self._launches[i] = replace(rec, prog=replace(prog, reserved=tuple(ends)))
    self._planned = len(self._launches)
    if VIZ:
      from tinybh.tools.viz import record_graph
      record_graph(self)

  def compile(self, *, outputs=(), _inputs=None) -> CompiledGraph:
    if self.is_offline: raise RuntimeError("cannot compile an offline CommandGraph for silicon; inspect graph.launches")
    from tinybh.runtime.tensor import ShardPlan, Tensor
    if self._temps: self._plan(outputs)
    mem_slots, root_slots = _inputs or ({}, {})
    def resolve(x):
      if not isinstance(x, Tensor) or x.mem.space != "pending": return x.mem if isinstance(x, Tensor) else x
      mem = self._temps[id(x.storage)].mem
      return mem if mem.nbytes == x.nbytes else mem.view(x.mem.addr, x.nbytes)
    def patchable(m:Mem):
      return Param(hit[0], "Q", m.addr - hit[1]) if (hit := mem_slots.get(id(m)) or root_slots.get(id(m.root))) else m
    to_addr = lambda x: (p if isinstance(p := patchable(x), Param) else p.addr) if isinstance(x, Mem) else x
    out_ops, pos = [], 0
    for op in self.ops:
      if op.kind == "exec":
        for t in self._temps.values():
          if t.device is op.card and t.addr and t.first < pos <= t.last:
            if any(end > t.addr and t.tensor.core_mask >> i & 1 for i, end in enumerate(op.payload[0].scratch)):
              raise L1Overflow(f"{op.name}: scratch overlaps live graph storage")
        prog, args = op.payload
        out_ops.append(replace(op, payload=(prog, [patchable(a) if isinstance(a, Mem) else a for a in args] if isinstance(args, (list, tuple)) else args)))
      elif op.kind != "launch": out_ops.append(replace(op, payload=tuple(to_addr(x) for x in op.payload)))
      else:
        pos, rec = op.payload + 1, self._launches[op.payload]
        if rec.kernel is None:
          out_ops.extend(replace(c, payload=tuple(to_addr(x) for x in c.payload)) for c in self._make_copy(resolve(rec.args[1]), memoryview(rec.args[0])))
        elif isinstance(rec.kernel, ShardPlan):
          src, dst = rec.args
          mem, groups, r_spans = resolve(dst), [], []
          self._refs[id(mem.root)] = mem.root
          for i, (key, ids) in enumerate(rec.kernel.groups):
            if isinstance(src, Tensor):
              off = 0
              for n, idx in zip(src.shape, key): off = off * n + idx
              buf = resolve(src).view(off * dst.nbytes, dst.nbytes)
            else: buf = src[i]
            buf.check(); r_spans.append(_span(buf))
            if isinstance(pbuf := patchable(buf), Mem): self._refs[id(pbuf.root)] = pbuf.root
            groups.append((pbuf if isinstance(pbuf, Param) else pbuf.addr, ids))
          out_ops.append(_Op("shard", op.card, "copy", False, rec.name, (mem, groups), tuple(r_spans), (_span(mem),)))
        else:
          resolved = [resolve(a) for a in rec.args]
          args = [patchable(m) if isinstance(m, Mem) else m for m in resolved]
          spans = tuple(_span(m) for m in resolved if isinstance(m, Mem))
          for a in args:
            if isinstance(a, Mem): a.check(); self._refs[id(a.root)] = a.root
          w_spans = spans + ((("l1", DATA_BASE, rec.prog.l1_end),) if rec.prog.l1_end > DATA_BASE else ())
          out_ops.append(_Op("exec", op.card, "compute", op.timed, op.name, (rec.prog, args), spans, w_spans))
    for x in _tensors(outputs):
      if x.mem is not None and x.mem.space == "pending":
        x.mem = resolve(x); x.storage = x.mem.root
    return CompiledGraph(out_ops, self.cluster, [m for k, m in self._refs.items() if k not in root_slots])
