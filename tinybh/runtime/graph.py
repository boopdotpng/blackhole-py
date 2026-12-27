"""Replayable command graphs (`CommandGraph`, `CompiledGraph`), runtime-patchable `Param`s, and `@jit` capture."""
from __future__ import annotations
import collections, inspect, struct
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from typing import Any, Sequence
from tinybh.helpers import VIZ, round_up
from tinybh.runtime.abi import (ARG_BYTES, DATA_BASE, EXEC_INDIRECT, INLINE_BYTES, LINK_ASYNC, MAX_COPY, PKT_COPY,
                                PKT_EXEC, PKT_LINK, PKT_SIGNAL, PKT_SIZE, PKT_TIMESTAMP, PKT_WAIT, PROG_EXCHANGE,
                                Program, STAGE_CHUNK, STAGE_SLOTS, WALL_CLOCK_HZ)
from tinybh.runtime.card import Card, Mem
from tinybh.runtime.cluster import Cluster, EthLink, SharedRing, pcie_pair

@dataclass(frozen=True, slots=True)
class Param:
  name: str
  fmt: str = "Q"  # "Q" for 64-bit buffer address (Mem or int), "i"/"I"/"f" for scalars
  offset: int = 0
  bounds: tuple[int, int] | None = None  # optional inclusive host-checked [lo, hi]

@dataclass(frozen=True, slots=True)
class _Op:
  kind: str          # exec, shard, copy_local, copy_host, link, ring
  card: Card
  queue: str         # "compute" | "copy"
  timed: bool
  name: str
  payload: Any
  reads: tuple[Mem, ...] = ()
  writes: tuple[Mem, ...] = ()

def _span(m:Mem) -> tuple[str, int, int]: return (m.space, m.addr, m.addr + m.nbytes)

class _Deps:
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

def _pack_args(args:bytes|Sequence[Mem|int|Param]) -> tuple[bytes, list[tuple[int, str, str, int, tuple[int, int]|None]]]:
  if isinstance(args, (bytes, bytearray, memoryview)): return bytes(args).ljust(max(8, round_up(len(args), 8)), b"\0"), []
  buf, patches = bytearray(), []
  for a in args:
    if isinstance(a, Mem): buf += bytes(round_up(len(buf), 8) - len(buf)) + struct.pack("<Q", a.addr)
    elif isinstance(a, Param):
      sz = struct.calcsize("<" + a.fmt)
      off = round_up(len(buf), sz)
      buf += bytes(off - len(buf) + sz)
      patches.append((off, a.name, a.fmt, a.offset, a.bounds))
    elif isinstance(a, (float, int)):
      buf += bytes(round_up(len(buf), 4) - len(buf)) + struct.pack("<f" if isinstance(a, float) else "<i", a)
    else: raise TypeError(f"unsupported kernarg {type(a).__name__}")
  return bytes(buf).ljust(max(8, round_up(len(buf), 8)), b"\0"), patches

class _Stream:
  def __init__(self, card:Card):
    self.card, self.blob = card, bytearray()
    self.patches: list[tuple[int, str, str, int, tuple[int, int]|None]] = []
    self.indirect: list[tuple[int, bytes, list[tuple[int, str, str, int, tuple[int, int]|None]]]] = []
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
      self.patches.append((pkt_off + field_off, a.name, "Q", a.offset + off, a.bounds))
      return 0
    return a + off

  def add_exec(self, prog:Program, args:bytes|Sequence[Mem|int|Param], programs:dict[tuple[Card, int], Mem]):
    active = prog.cores or len(self.card.workers)
    if active > len(self.card.workers): raise ValueError(f"{prog.name} needs {active} cores, {self.card.name} has {len(self.card.workers)}")
    ends = prog.scratch or (prog.l1_end,) * active
    self.card.check_l1(ends, prog.name)
    for i in range(active): self.l1_ends[i] = max(self.l1_ends[i], ends[i])
    if (key := (self.card, prog.pid)) not in programs:
      lib = self.card.alloc_host(len(prog.image)); lib.host[:] = prog.image; programs[key] = lib
    lib = programs[key]
    arg_bytes, rel = _pack_args(args)
    if len(arg_bytes) > ARG_BYTES: raise ValueError(f"{prog.name} kernargs {len(arg_bytes)} B > {ARG_BYTES} B")
    if len(arg_bytes) <= INLINE_BYTES:
      start = self.pkt("IIQIIQ", PKT_EXEC, len(arg_bytes), lib.addr, len(prog.image), 0, prog.pid, size=32 + len(arg_bytes)) + 32
      self.blob[start:start + len(arg_bytes)] = arg_bytes
      self.patches.extend((start + off, n, fmt, aoff, bnd) for off, n, fmt, aoff, bnd in rel)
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
      self.patches.extend((start + off, n, fmt, aoff, bnd) for off, n, fmt, aoff, bnd in rel)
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
    for at, name, fmt, aoff, bounds in self.patches:
      v = values[name]
      if isinstance(v, Mem): v.check(); v = v.addr + aoff
      elif fmt == "Q": v = int(v) + aoff
      if bounds is not None and not bounds[0] <= v <= bounds[1]:
        raise ValueError(f"param {name}={v} outside [{bounds[0]}, {bounds[1]}]")
      struct.pack_into("<" + fmt, self.mv, at, v)

class CompiledGraph:
  def __init__(self, ops:list[_Op], refs=(), *, arena_bytes:dict[Card, int]|None=None,
               kernels:dict[int, Any]|None=None):
    self.ops, self.refs, self.arena_bytes = ops, tuple(refs), dict(arena_bytes or {})
    self._kernels: dict[int, Any] = dict(kernels or {})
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
    self.last, self.viz_level = dict.fromkeys(self.cards, 0), int(VIZ.value)
    timed_cnt = collections.Counter(op.card for op in ops if op.timed or self.viz_level >= 1)
    self.slots = {c: c.alloc_host(32 + 16 * timed_cnt[c]) for c in self.cards}
    self.stamps, self.viz_stamps, slot_pos = [], [], dict.fromkeys(self.cards, 32)
    deps = _Deps(keys)
    def _accesses(op:_Op):
      r = [(*_span(m), False) for m in op.reads]
      w = [(*_span(m), True) for m in op.writes]
      if op.kind == "exec" and op.payload[0].l1_end > DATA_BASE: w.append(("l1", DATA_BASE, op.payload[0].l1_end, True))
      return r + w
    waits = [{keys[t]: t for t in sorted(deps.access(op.card, _accesses(op), i))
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
          for cid in ids: q.add_copy_local((1 << 62) | (c.grid.core_noc(cid) << 32) | dst.addr, src, dst.nbytes)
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
    if self.viz_level >= 1 and self._kernels:
      from tinybh.tools.viz import record_graph_precision
      record_graph_precision(self)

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
      from tinybh.tools.viz import record_event, record_raw_program
      for op, c, qidx, pbuf, n_act, pnames in self.viz_stamps:
        mv = self.slots[c].host.view(fmt="Q").mv
        t0, t1 = int(mv[qidx]), int(mv[qidx + 1])
        us = (t1 - t0) / WALL_CLOCK_HZ
        prog = op.payload[0] if op.kind == "exec" else None
        if prog is not None:
          record_raw_program(prog, grid=c.grid, if_missing=True)
        prows = bytes(pbuf.host[:n_act * pmc.row_bytes(pnames)]) if pbuf is not None else b""
        record_event(c.name, op.kind, op.name, prog.pid if prog else 0, (prog.cores or len(c.workers)) if prog else 0, us,
                     pnames, prows, start_us=t0 / WALL_CLOCK_HZ, queue=op.queue)

  def timings_us(self) -> list[tuple[str, float]]:
    for c in self.cards: c.sync()
    return [(n, (int((mv := self.slots[c].host.view(fmt="Q").mv)[q + 1]) - int(mv[q])) / WALL_CLOCK_HZ) for n, c, q in self.stamps]

def _buffers(v):
  from tinybh.runtime.buffer import Buffer
  if isinstance(v, Buffer): yield v
  elif isinstance(v, Mem): yield v
  elif isinstance(v, (tuple, list, dict)):
    for x in (v.values() if isinstance(v, dict) else v): yield from _buffers(x)

def _swap(v, m:dict[int, Any]):
  if id(v) in m: return m[id(v)]
  if isinstance(v, tuple): return tuple(_swap(x, m) for x in v)
  if isinstance(v, list): return [_swap(x, m) for x in v]
  return {k: _swap(x, m) for k, x in v.items()} if isinstance(v, dict) else v

_capture = ContextVar("command_graph", default=None)

def jit(f=None, *, dynamic:Sequence[str|int]=()):
  """Capture a step on first use and replay patched command buffers without recompiling.
  Buffer args are auto-patched by address; `dynamic` names/indices bind runtime s32 Params."""
  if f is None: return lambda fn: jit(fn, dynamic=dynamic)
  sig, dyn, cache = inspect.signature(f), set(dynamic), {}

  @wraps(f)
  def call(*args, **kwargs):
    if _capture.get() is not None: return f(*args, **kwargs)
    from tinybh.runtime.buffer import Buffer
    bound = sig.bind(*args, **kwargs); bound.apply_defaults()
    key_parts, patches, seen_roots, mem_slots, root_slots, ret_map = [], {}, {}, {}, {}, {}
    orig_args = dict(bound.arguments)
    for idx, (pname, val) in enumerate(orig_args.items()):
      if isinstance(val, Buffer) and val.mem is not None:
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
        key_parts.append((pname, "T", val.key, val.card, alias, off))
        ret_map[id(val)] = pname
      elif (pname in dyn or idx in dyn) and type(val) is int:
        key_parts.append((pname, "I"))
        patches[pname] = val
        bound.arguments[pname] = Param(pname, "i")
      else: key_parts.append((pname, "V", val))
    if (key := tuple(key_parts)) not in cache:
      graph = CommandGraph()
      token = _capture.set(graph)
      try: out = f(*bound.args, **bound.kwargs)
      finally: _capture.reset(token)
      cache[key] = (graph, graph.compile(outputs=out, _inputs=(mem_slots, root_slots)), out, ret_map)
    graph, compiled, out, orig_ret = cache[key]
    call.graph, call.compiled, call.result = graph, compiled, out
    compiled.run(patches or None, wait=True)
    return _swap(out, {oid: orig_args[p] for oid, p in orig_ret.items()}) if orig_ret else out
  call.graph = call.compiled = call.result = None
  call.cache = cache
  return call

class CommandGraph:
  def __init__(self, cluster:Cluster|None=None):
    self.cluster = cluster
    self.ops: list[_Op] = []
    self._refs: dict[int, Mem] = {}
    self._temps: dict[int, Mem] = {}
    self._kernels: dict[int, Any] = {}

  def alloc_dram(self, card:Card, nbytes:int) -> Mem:
    """Create a pending graph-local DRAM allocation planned by liveness at compile() time."""
    m = Mem(card, 0, nbytes, "pending", _graph=self, _views=[])
    self._temps[id(m)] = m
    return m

  def empty(self, shape, dtype=None, device=0, *, layout=None):
    """Allocate a graph-local temporary DRAM Buffer reused automatically after its last consumer."""
    from tinybh.dtype import AddrSpace
    from tinybh.runtime.buffer import _resolve_spec
    from tinybh.runtime.cluster import get_card
    s = _resolve_spec(shape, dtype, layout, space=AddrSpace.GLOBAL)
    card = get_card(device) if isinstance(device, (int, str)) else device
    return s.replace(mem=self.alloc_dram(card, s.nbytes))

  def from_numpy(self, arr, dtype=None, device=0, *, shape=None, layout=None, face=None, tilize=False, l1=False, cores=None):
    """Upload a NumPy array into this graph as a temporary DRAM Buffer (or worker L1 with `l1=True`)."""
    from tinybh.runtime.buffer import Buffer
    tok = _capture.set(self)
    try: return Buffer.from_numpy(arr, dtype, device, shape=shape, layout=layout, face=face, tilize=tilize, l1=l1, cores=cores)
    finally: _capture.reset(tok)

  def exec(self, card:Card, prog:Program, args:bytes|Sequence[Mem|int|Param]=b"", *,
           reads:Sequence[Mem]=(), writes:Sequence[Mem]=(), timed:bool=False, name:str="", _kernel:Any=None):
    for m in (*reads, *writes, *args):
      if isinstance(m, Mem): m.check(self); self._refs[id(m.root)] = m.root
    if not reads and not writes and not isinstance(args, (bytes, bytearray)):
      r_mems = w_mems = tuple(m for m in args if isinstance(m, Mem))
    else: r_mems, w_mems = tuple(reads), tuple(writes)
    if _kernel is not None: self._kernels[prog.pid] = _kernel
    self.ops.append(_Op("exec", card, "compute", timed, name or prog.name or "exec", (prog, args), r_mems, w_mems))

  def copy(self, dst:Mem|memoryview|bytearray, src:Mem|memoryview|bytearray, *,
           nbytes:int|None=None, via:str|None=None, max_links:int|None=None, timed:bool=False, name:str=""):
    for m in (dst, src):
      if isinstance(m, Mem):
        m.check(self)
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
        return
      self.ops.append(_Op("copy_host", mem.card, "copy", timed, name or f"copy_{'h2d' if cin else 'd2h'}",
                          (cin, mem, mv, nb), () if cin else (mem,), (mem,) if cin else ()))
      return
    if dst.card is src.card:
      self.ops.append(_Op("copy_local", dst.card, "copy", timed, name or "copy_local", (dst, src, nb), (src,), (dst,)))
      return
    mode, info = (self.cluster or pcie_pair(src.card, dst.card)).transport(src.card, dst.card, via=via)
    if mode == "eth":
      links: list[EthLink] = info[:max_links] if max_links else info  # type: ignore[index]
      self.ops.append(_Op("link", src.card, "copy", timed, name or f"eth_send({len(links)}x)", (True, src, nb, [l.src_coord for l in links]), (src,), ()))
      self.ops.append(_Op("link", dst.card, "copy", timed, name or f"eth_recv({len(links)}x)", (False, dst, nb, [l.dst_coord for l in links]), (), (dst,)))
      return
    ring: SharedRing = info  # type: ignore[assignment]
    self.ops.append(_Op("ring", src.card, "copy", timed, name or "pcie_ring_send", (True, src, nb, ring), (src,), ()))
    self.ops.append(_Op("ring", dst.card, "copy", timed, name or "pcie_ring_recv", (False, dst, nb, ring), (), (dst,)))

  def shard_l1(self, src, cards=None, select=None, *, dtype=None, layout=None, face=None, tilize=False):
    """Scatter host array / safetensors slice / DRAM Buffer into persistent worker L1 across one or more cards.

    A single card (`0`, `card`) returns `Buffer | None`; a sequence (`[c0, c1]`) returns `tuple[Buffer | None, ...]`.
    `select=None` shards axis 0 across workers by worker ID; `select="replicate"` copies the full tensor to every worker.
    """
    from tinybh.dtype import AddrSpace, dtypes
    from tinybh.runtime.buffer import Buffer, ShardPlan
    from tinybh.runtime.cluster import get_card
    if cards is None:
      cards = src.card if isinstance(src, Buffer) else 0
    single = isinstance(cards, (int, str, Card))
    cards = (get_card(cards),) if single else tuple(get_card(c) for c in cards)
    if not cards or len(set(cards)) != len(cards): raise ValueError("expected distinct cards")
    if isinstance(src, Buffer):
      if tilize or face is not None or src.space != AddrSpace.GLOBAL or dtype not in (None, src.dtype) or layout not in (None, src.layout):
        raise ValueError("expected a dense DRAM buffer with matching dtype and layout")
      if cards != (src.card,): raise ValueError("use a local DRAM source per card")
      src.mem.check(self)
      shape, dtype, layout = src.shape, src.dtype, src.layout
    else: shape = tuple(src.get_shape()) if hasattr(src, "get_shape") else src.shape
    if dtype in dtypes.bfps: raise ValueError("shard packed BFP as explicit storage bytes")
    if select == "replicate":
      make_select = lambda card: (lambda r, x, y: ())
    elif select is None:
      min_ndim = 3 if (tilize or (isinstance(src, Buffer) and src.face is not None)) else 2
      if len(shape) < min_ndim:
        raise ValueError(f"default axis-0 sharding requires at least {min_ndim} dims for {shape}; use select='replicate' or Buffer.from_numpy(..., l1=True)")
      n0 = shape[0]
      make_select = lambda card, n=n0: (lambda r, x, y, rows=card.grid.rows: (cid,) if (cid := x * rows + y) < n else None)
    elif callable(select):
      make_select = lambda card: select
    else:
      raise TypeError(f"select must be None, 'replicate', or callable, got {select!r}")
    out = []
    for rank, card in enumerate(cards):
      plan = ShardPlan.build(card.grid, rank, make_select(card))
      if not plan.groups: out.append(None); continue
      local = plan.local_shape(shape)
      groups, r_mems = [], []
      if isinstance(src, Buffer):
        if src.face and len(local) < 2: raise ValueError("shard only the leading buffer dimensions")
        dst = Buffer.l1(src.replace(_tiles=src.tiles[len(shape) - len(local):], mem=None), device=card, cores=plan.mask)
        for key, ids in plan.groups:
          off = 0
          for n, idx in zip(src.tiles, key): off = off * n + idx
          buf = src.mem.view(off * dst.nbytes, dst.nbytes)
          self._refs[id(buf.root)] = buf.root; r_mems.append(buf); groups.append((buf, ids))
      else:
        bufs = []
        for key, ids in plan.groups:
          a, spec = Buffer.pack_numpy(src[key], dtype, layout=layout, face=face, tilize=tilize)
          if spec.shape != local: raise ValueError("unexpected shard shape")
          buf = card.alloc_host(a.nbytes); buf.host[:] = memoryview(a).cast("B")
          self._refs[id(buf.root)] = buf.root; r_mems.append(buf); bufs.append((buf, ids))
        dst = Buffer.l1(spec, device=card, cores=plan.mask)
        groups = bufs
      self._refs[id(dst.mem.root)] = dst.mem.root
      self.ops.append(_Op("shard", card, "copy", False, "shard_l1", (dst.mem, groups), tuple(r_mems), (dst.mem,)))
      out.append(dst)
    return out[0] if single else tuple(out)

  def _plan_temps(self, outputs=None) -> tuple[list[Mem], dict[Card, int]]:
    if not self._temps: return [], {}
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    consumed: set[int] = set()
    co_access: dict[int, set[int]] = collections.defaultdict(set)
    for i, op in enumerate(self.ops):
      w_roots = {id(m.root) for m in op.writes}
      touched: set[int] = set()
      for m in (*op.reads, *op.writes):
        rid = id(m.root)
        if rid in self._temps:
          if rid not in first: first[rid] = i
          last[rid] = i
          touched.add(rid)
      for a in touched:
        for b in touched:
          if a != b: co_access[a].add(b)
      for m in op.reads:
        rid = id(m.root)
        if rid in self._temps and rid not in w_roots: consumed.add(rid)
    if outputs is not None:
      pinned = {id(x.mem.root if hasattr(x, "mem") else x.root) for x in _buffers(outputs) if (x.mem if hasattr(x, "mem") else x) is not None}
    else:
      pinned = {rid for rid in self._temps if rid not in consumed}

    def _bind(r:Mem, base:int, *, parent:Mem|None=None, heap=None):
      r.addr, r.space, r._parent, r._heap, r._graph = base, "dram", parent, heap, None
      for v in r._views or ():
        v.addr += base; v.space = "dram"; v._parent = parent or r
      r._views = None

    # Mirror fw/include/hw/topology.hpp dram_page() swizzle so co-accessed large temps
    # land on distinct starting DRAM banks instead of colliding on power-of-2 strides.
    def _dram_bank(off:int, banks:int) -> int:
      page = off >> 12
      if banks == 8: return (page ^ (page >> 5) ^ (page >> 9)) & 7
      q, rem = divmod(page, banks)
      return (rem + (q & 3)) % banks

    stagger_min = 1 << 20  # 1 MiB: avoid bloating small scratch buffers
    stagger_shifts = (0, 64 << 12, 128 << 12, 192 << 12, 32 << 12, 96 << 12, 160 << 12, 224 << 12)

    by_card: dict[Card, list[tuple[int, int, int, Mem]]] = collections.defaultdict(list)
    for rid, r in self._temps.items():
      if rid in pinned:
        backing = r.card.alloc_dram(r.nbytes)
        heap = backing._heap; backing._heap = None
        _bind(r, backing.addr, heap=heap)
      elif rid in first:
        align = getattr(getattr(r.card, "dram_heap", None), "block_size", 4096)
        sz = round_up(max(1, r.nbytes), align)
        by_card[r.card].append((first[rid], last[rid], sz, r))
      else:
        # Unreferenced dead temp when outputs was explicitly provided; give it a minimal harmless marker.
        r._graph = None; r._views = None

    arenas: list[Mem] = []
    arena_bytes: dict[Card, int] = {}
    for card, items in by_card.items():
      banks = getattr(getattr(card, "grid", None), "banks", 8)
      # Descending-size first-fit strip packing minimizes peak DRAM across mixed tensor shapes.
      items.sort(key=lambda x: (-x[2], x[0]))
      placed: list[tuple[int, int, int, int]] = []  # (first, last, off, end)
      placed_bank: dict[int, int] = {}
      offsets: list[tuple[Mem, int]] = []
      peak = 0
      for f, l, sz, r in items:
        busy = sorted((po, pe) for pf, pl, po, pe in placed if pf <= l and f <= pl)
        off, limit = 0, None
        for bo, be in busy:
          if off + sz <= bo:
            limit = bo
            break
          if be > off: off = be
        if sz >= stagger_min and (peers := co_access.get(id(r))):
          used = collections.Counter(placed_bank[p] for p in peers if p in placed_bank)
          if used:
            cands = [(idx, off + s) for idx, s in enumerate(stagger_shifts) if limit is None or off + s + sz <= limit]
            off = min(cands, key=lambda c: (used[_dram_bank(c[1], banks)], c[0]))[1]
        placed.append((f, l, off, off + sz))
        placed_bank[id(r)] = _dram_bank(off, banks)
        offsets.append((r, off))
        if off + sz > peak: peak = off + sz
      arena = card.alloc_dram(peak)
      arenas.append(arena)
      arena_bytes[card] = peak
      for r, off in offsets: _bind(r, arena.addr + off, parent=arena)
    self._temps.clear()
    return arenas, arena_bytes

  def compile(self, *, outputs=None, _inputs=None) -> CompiledGraph:
    arenas, arena_bytes = self._plan_temps(outputs)
    mem_slots, root_slots = _inputs or ({}, {})
    def patchable(m:Mem):
      return Param(hit[0], "Q", m.addr - hit[1]) if (hit := mem_slots.get(id(m)) or root_slots.get(id(m.root))) else m
    to_addr = lambda x: (p if isinstance(p := patchable(x), Param) else p.addr) if isinstance(x, Mem) else x
    out_ops = []
    fitted = {}
    for op in self.ops:
      if op.kind == "exec":
        prog, args = op.payload
        # Later launches may have reserved persistent L1 below this kernel's original scratch limit.
        if (kernel := self._kernels.get(prog.pid)) is not None:
          limit = min(op.card.l1_limits[:kernel.cores])
          key = prog.pid, limit
          if key not in fitted: fitted[key] = kernel.fit_l1(limit)
          kernel = fitted[key]
          prog = kernel.binary
          self._kernels[prog.pid] = kernel
        out_ops.append(replace(op, payload=(prog, [patchable(a) if isinstance(a, Mem) else a for a in args] if isinstance(args, (list, tuple)) else args)))
      elif op.kind == "shard":
        dst, groups = op.payload
        out_ops.append(replace(op, payload=(dst, [(to_addr(b), ids) for b, ids in groups])))
      else: out_ops.append(replace(op, payload=tuple(to_addr(x) for x in op.payload)))
    refs: dict[int, Mem] = {id(a): a for a in arenas}
    for m in self._refs.values():
      r = m.root
      if id(r) not in root_slots and r.space != "pending": refs[id(r)] = r
    return CompiledGraph(out_ops, refs.values(), arena_bytes=arena_bytes, kernels=self._kernels)
