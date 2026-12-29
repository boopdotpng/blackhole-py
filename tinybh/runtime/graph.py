"""Replayable command queues (`Queue`, `CompiledQueue`), runtime-patchable `Param`s, `Variable`s, and `@jit` capture."""
from __future__ import annotations
import collections, inspect, struct, weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Callable, Sequence
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import UOp
Variable = UOp.variable
from tinybh.helpers import DEBUG, VIZ, colored, round_up
from tinybh.runtime import abi
from tinybh.runtime.abi import Program
from tinybh.runtime.card import Card, Mem
from tinybh.runtime.cluster import Cluster, EthLink, SharedRing, ensure_cluster
from tinybh.runtime.grid import Grid, P150

def _var_info(v: Any) -> tuple[str, int, int, int | None] | None:
  if isinstance(v, UOp) and v.is_variable: return v.expr, int(v.vmin), int(v.vmax), v.arg.val
  return None

@dataclass(frozen=True, slots=True)
class Param:
  """Patchable kernarg or address placeholder inside a `Queue` (`fmt='Q'` for 64-bit addresses, `'i'/'I'/'f'` for scalars)."""
  name: str
  fmt: str = "Q"  # "Q" for 64-bit buffer address (Mem or int), "i"/"I"/"f" for scalars
  offset: int = 0
  bounds: tuple[int, int] | None = None

@dataclass(frozen=True, slots=True)
class QueueBlock:
  """Logical grouping of contiguous `Queue` ops (e.g. a transformer layer) with zero device overhead."""
  name: str
  start: int
  stop: int
  inputs: tuple[Any, ...] = ()
  outputs: tuple[Any, ...] = ()
  parent: int | None = None

class _BlockHandle:
  __slots__ = ("name", "inputs", "outputs")
  def __init__(self, name: str, inputs: Sequence[Any], outputs: Sequence[Any]):
    self.name, self.inputs, self.outputs = name, tuple(inputs), tuple(outputs)

@dataclass(frozen=True, slots=True)
class _Op:
  kind: str          # exec, cpu_call, shard, copy_local, copy_host, link, ring
  card: Any
  timed: bool
  name: str
  payload: Any
  reads: tuple[Any, ...] = ()
  writes: tuple[Any, ...] = ()
  buf_reads: tuple[Any, ...] = ()
  buf_writes: tuple[Any, ...] = ()
  meta: Any = None

def _pack_args(args:bytes|Sequence[Any]) -> tuple[bytes, list[tuple[int, str, str, int, tuple[int, int]|None]]]:
  if isinstance(args, (bytes, bytearray, memoryview)): return bytes(args).ljust(max(8, round_up(len(args), 8)), b"\0"), []
  buf, patches = bytearray(), []
  for a in args:
    if isinstance(a, Mem): buf += bytes(round_up(len(buf), 8) - len(buf)) + struct.pack("<Q", a.addr)
    elif isinstance(a, Param):
      sz = struct.calcsize("<" + a.fmt)
      off = round_up(len(buf), sz)
      buf += bytes(off - len(buf) + sz)
      patches.append((off, a.name, a.fmt, a.offset, a.bounds))
    elif isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str):
      fmt, v = a
      sz = struct.calcsize("<" + fmt)
      buf += bytes(round_up(len(buf), sz) - len(buf)) + struct.pack("<" + fmt, v)
    elif isinstance(a, (float, int)):
      buf += bytes(round_up(len(buf), 4) - len(buf)) + struct.pack("<f" if isinstance(a, float) else "<i", a)
    else: raise TypeError(f"unsupported kernarg {type(a).__name__}")
  return bytes(buf).ljust(max(8, round_up(len(buf), 8)), b"\0"), patches

class _Stream:
  def __init__(self, card:Card):
    self.card, self.blob, self.patches = card, bytearray(), []
    self.ring_pos, self.feed_count, self.l1_ends = collections.Counter(), 0, [0] * len(card.workers)

  def pkt(self, fmt:str, *words:int, payload:bytes=b"") -> int:
    off = len(self.blob)
    self.blob += struct.pack("<" + fmt, *words).ljust(abi.PKT_SIZE, b"\0")
    if payload: self.blob += payload.ljust(round_up(len(payload), abi.PKT_SIZE), b"\0")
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
      lib = self.card.alloc_host(len(prog.image))
      assert lib.host is not None
      lib.host[:] = prog.image
      programs[key] = lib
    lib = programs[key]
    arg_bytes, rel = _pack_args(args)
    if len(arg_bytes) > abi.ARG_BYTES: raise ValueError(f"{prog.name} kernargs {len(arg_bytes)} B > {abi.ARG_BYTES} B")
    start = self.pkt("IIQIIQ", abi.PKT_EXEC, len(arg_bytes), lib.addr, len(prog.image), 0, prog.pid, payload=arg_bytes) + abi.PKT_SIZE
    self.patches.extend((start + off, n, fmt, aoff, bnd) for off, n, fmt, aoff, bnd in rel)

  def add_cpu_call(self, op_id:int, args:bytes|Sequence[Any], res_addr:int|Param=0, flags:int=0):
    payload, rel = (bytes(args), []) if isinstance(args, (bytes, bytearray, memoryview)) else _pack_args(args)
    if len(payload) > abi.CMD_STAGE_SIZE - abi.PKT_SIZE: raise ValueError("X280 CPU call exceeds command staging window")
    if op_id == abi.CPU_OP_SAMPLE and len(payload) != abi.SAMPLE_ARG_BYTES: raise ValueError("invalid X280 sample argument size")
    p = len(self.blob)
    res_v = self._addr(res_addr, 0, p, 16)
    start = self.pkt("IIIIQ", abi.PKT_CPU_CALL, op_id, flags, len(payload), res_v, payload=payload) + abi.PKT_SIZE
    self.patches.extend((start + off, n, fmt, aoff, bnd) for off, n, fmt, aoff, bnd in rel)

  def add_copy_local(self, dst:int|Param, src:int|Param, nbytes:int):
    for off in range(0, nbytes, abi.MAX_COPY):
      p = len(self.blob)
      self.pkt("IIQQI", abi.PKT_COPY, 0, self._addr(dst, off, p, 8), self._addr(src, off, p, 16), min(abi.MAX_COPY, nbytes - off))

  def add_copy_host(self, cin:bool, dram:int|Param, host_mv:memoryview, nbytes:int, feeds:list):
    ctl = self.card.stagectl.addr
    for off in range(0, nbytes, abi.STAGE_CHUNK):
      n, nb = abi.STAGE_SLOTS + self.feed_count, min(nbytes - off, abi.STAGE_CHUNK)
      slot = self.card.stage.addr + (n % abi.STAGE_SLOTS) * abi.STAGE_CHUNK
      self.pkt("IIQI", abi.PKT_WAIT, 0, ctl, (n + 1 if cin else n + 1 - abi.STAGE_SLOTS) & 0xffffffff)
      p = len(self.blob)
      self.pkt("IIQQI", abi.PKT_COPY, 0, self._addr(dram, off, p, 8) if cin else slot, slot if cin else self._addr(dram, off, p, 16), nb)
      self.pkt("IIQI", abi.PKT_SIGNAL, 0, ctl + 16, (n + 1) & 0xffffffff)
      feeds.append((self.card, n, cin, host_mv, off, nb))
      self.feed_count += 1

  def add_link(self, send:bool, dram:int|Param, nbytes:int, eth_coords:Sequence[int]):
    k = 1 if nbytes < 65536 else len(eth_coords)
    chunk = nbytes if k == 1 else round_up(nbytes // k, 4096)
    slices = [(off, nbytes - off if i == k - 1 else min(chunk, nbytes - off), eth_coords[i]) for i in range(k) if (off := i * chunk) < nbytes]
    pkts = [(bo + w * abi.MAX_COPY, min(abi.MAX_COPY, sz - w * abi.MAX_COPY), ec)
            for w in range(max((sz + abi.MAX_COPY - 1) // abi.MAX_COPY for _, sz, _ in slices)) for bo, sz, ec in slices if w * abi.MAX_COPY < sz]
    for idx, (off, nb, ec) in enumerate(pkts):
      flags = int(send) | (0 if k == 1 or idx == len(pkts) - 1 else abi.LINK_ASYNC)
      self.pkt("IIQII", abi.PKT_LINK, flags, self._addr(dram, off, len(self.blob), 8), nb, ec)

  def add_ring(self, send:bool, dram:int|Param, nbytes:int, ring:SharedRing):
    prod, cons = ring.prod_addr(self.card), ring.cons_addr(self.card)
    for off in range(0, nbytes, ring.slot_bytes):
      i = self.ring_pos[ring]
      self.ring_pos[ring] += 1
      nb, slot = min(ring.slot_bytes, nbytes - off), ring.slot_addr(self.card, i)
      if send and i >= ring.slots: self.pkt("IIQI", abi.PKT_WAIT, 0, cons, (i - ring.slots + 1) & 0xffffffff)
      elif not send: self.pkt("IIQI", abi.PKT_WAIT, 0, prod, (i + 1) & 0xffffffff)
      p = len(self.blob)
      self.pkt("IIQQI", abi.PKT_COPY, 0, slot if send else self._addr(dram, off, p, 8), self._addr(dram, off, p, 16) if send else slot, nb)
      self.pkt("IIQI", abi.PKT_SIGNAL, 0, prod if send else cons, (i + 1) & 0xffffffff)

  def finish(self):
    # Inline streams are copied to MMIO on submit. Only host-fetched streams need pinning.
    self.mem = None
    if len(self.blob) <= abi.INLINE_BYTES:
      self.mv = memoryview(self.blob)
    else:
      self.mem = self.card.alloc_host(len(self.blob))
      assert self.mem.host is not None
      self.mem.host[:] = self.blob
      self.mv = self.mem.host.mv
      self.blob.clear()

  def patch(self, values:dict[str, Any]|None):
    if not self.patches: return
    values = values or {}
    if any(isinstance(k, UOp) and k.is_variable for k in values):
      values = {(k.expr if isinstance(k, UOp) and k.is_variable else k): v for k, v in values.items()}
    for at, name, fmt, aoff, bounds in self.patches:
      if name not in values: raise KeyError(f"missing runtime patch value for {name!r}")
      v = values[name]
      if isinstance(v, Mem):
        v.check()
        v = v.addr + aoff
      elif fmt == "Q": v = int(v) + aoff
      if bounds is not None and not bounds[0] <= v <= bounds[1]:
        raise ValueError(f"param {name}={v} outside [{bounds[0]}, {bounds[1]}]")
      struct.pack_into("<" + fmt, self.mv, at, v)

class CompiledQueue:
  """Pre-encoded, replayable host command stream across one or more Blackhole cards."""
  def __init__(self, ops:list[_Op], refs=(), *, arena_bytes:dict[Card, int]|None=None, kernels:dict[int, Any]|None=None, blocks:Sequence[QueueBlock]=()):
    # A copy-only stream can borrow workers for large aligned transfers.
    has_exec = {op.card for op in ops if op.kind == "exec"}
    upgraded: list[_Op] = []
    for op in ops:
      if op.kind == "copy_local" and op.card not in has_exec and op.card._fast_dma_ok():
        dst, src, nb = op.payload
        d_addr = dst.addr if isinstance(dst, Mem) else dst
        s_addr = src.addr if isinstance(src, Mem) else src
        if (nb >= 256 * 1024 and (nb & 16383) == 0
            and isinstance(d_addr, int) and isinstance(s_addr, int)
            and ((d_addr >> 62) != 1) and ((s_addr >> 62) != 1)
            and (d_addr & 63) == 0 and (s_addr & 63) == 0):
          prog = op.card._get_fast_dma_prog()
          args = struct.pack("<QQI", d_addr, s_addr, nb // 16384)
          upgraded.append(_Op("exec", op.card, op.timed, op.name, (prog, args), op.reads, op.writes, op.buf_reads, op.buf_writes, op.meta))
          continue
      upgraded.append(op)
    ops = upgraded
    self.ops, self.refs, self.arena_bytes, self._kernels = ops, tuple(refs), dict(arena_bytes or {}), dict(kernels or {})
    self.blocks = tuple(blocks)
    self.cards = list(dict.fromkeys(op.card for op in ops))
    if len(self.cards) > 1 and any(op.kind == "exec" and (op.payload[0].flags & abi.PROG_EXCHANGE) for op in ops):
      if any(c.exchange_peer is None for c in self.cards): ensure_cluster(self.cards)
    exchanges = collections.defaultdict(list)
    for op in ops:
      if op.kind == "exec" and (prog := op.payload[0]).flags & abi.PROG_EXCHANGE:
        exchanges[op.card].append((prog.cores, *prog.exchange))
    self.peers = {c: c.exchange_peer for c in exchanges}
    for c, peer in self.peers.items():
      if peer is None or self.peers.get(peer) is not c or exchanges.get(peer) != exchanges[c]:
        raise ValueError("LINK needs a matched pair of cards with identical worker counts, transfer sizes and rounds")
    self.programs, self.feeds = {}, []
    self.streams = {c: _Stream(c) for c in self.cards}
    self.last, self.viz, self.debug = dict.fromkeys(self.cards, 0), bool(VIZ.value), bool(DEBUG.value)
    self._debug_meta: dict[int, tuple[str, str]] = {}
    timed_cnt = collections.Counter(op.card for op in ops if op.timed or self.viz or self.debug)
    self.slots = {c: c.alloc_host(16 * timed_cnt[c]) for c in self.cards if timed_cnt[c]}
    self._stamps, slot_pos = [], dict.fromkeys(self.cards, 0)
    for op in ops:
      c = op.card
      q = self.streams[c]
      if want_ts := (op.timed or self.viz or self.debug):
        sl, off = self.slots[c], slot_pos[c]
        slot_pos[c] += 16
        self._stamps.append((op, c, off // 8))
        q.pkt("IIQI", abi.PKT_TIMESTAMP, 0, sl.addr + off, 0)
      if op.kind == "exec":
        prog, args = op.payload
        q.add_exec(prog, args, self.programs)
      elif op.kind == "cpu_call": q.add_cpu_call(*op.payload)
      elif op.kind == "copy_host":
        cin, dram, host_mv, nb = op.payload
        q.add_copy_host(cin, dram, host_mv, nb, self.feeds)
      elif op.kind == "shard":
        dst, groups = op.payload
        for src, ids in groups:
          for cid in ids: q.add_copy_local((1 << 62) | (c.grid.core_noc(cid) << 32) | dst.addr, src, dst.nbytes)
      else: getattr(q, f"add_{op.kind}")(*op.payload)
      if want_ts: q.pkt("IIQI", abi.PKT_TIMESTAMP, 0, self.slots[c].addr + off + 8, 0)
    self.rings = list(dict.fromkeys(r for q in self.streams.values() for r in q.ring_pos))
    for q in self.streams.values(): q.finish()
    if self.viz and self._kernels:
      from tinybh.tools.viz import record_graph_precision
      record_graph_precision(self)

  @property
  def stamps(self) -> list[tuple[str, Card, int]]:
    """Timed operation descriptors recorded during compilation (`(name, card, slot_index)`)."""
    return [(op.name, c, q) for op, c, q in self._stamps if op.timed]

  def run(self, patches:dict[str, Any]|None=None, *, wait:bool=False) -> None:
    """Patch any runtime `Param`/`Variable` values, submit command streams to all cards, and optionally wait for completion."""
    if any(c.exchange_peer is not peer for c, peer in self.peers.items()): raise ValueError("LINK peer changed since compilation")
    if any(m._freed for m in self.refs): raise ValueError("graph replay references freed device memory")
    for c in self.cards: c.wait_signal(c.tl, self.last[c], 0)
    for r in self.rings:
      for c in r.cards: c.sync()
      r.reset()
    for c, q in self.streams.items():
      if any(q.l1_ends): c.check_l1(q.l1_ends, "graph replay")
      q.patch(patches)
    oob_profs: dict[Card, Any] = {}
    if self.viz:
      from tinybh.tools.oob import OobProfiler
      for c in self.cards:
        if c._x280_win is not None and any(op.card is c and op.kind == "exec" for op in self.ops):
          if (prof := c._viz_oob) is None:
            c._viz_oob = prof = OobProfiler(c, mode="full", n_harts=3, noc_mode=2, live_pmc=True)
          prof.start()
          oob_profs[c] = prof
    for c, q in self.streams.items(): self.last[c] = c.submit(q.mem.addr if q.mem else 0, q.mv)
    # A readback can depend on a host upload to another card. Preserve capture order.
    for c, *feed in self.feeds: c.feed_stage(*feed)
    for c, q in self.streams.items():
      if q.feed_count: c.finish_stage(q.feed_count)
    if wait or self.viz or self.debug:
      for c in self.cards: c.sync()
    oob_traces = {c: prof.stop() for c, prof in oob_profs.items()}
    if (self.viz or self.debug) and self._stamps:
      from tinybh.tools.viz import record_event, record_raw_program, record_x280
      for op, c, qidx in self._stamps:
        assert (h := self.slots[c].host) is not None
        mv = h.view(fmt="Q").mv
        t0, t1 = int(mv[qidx]), int(mv[qidx + 1])
        us = (t1 - t0) / abi.WALL_CLOCK_HZ
        prog = op.payload[0] if op.kind == "exec" else None
        cores = (prog.cores or len(c.workers)) if prog is not None else 0
        if self.debug:
          is_null = c.name.startswith("NULL")
          tstr = colored("    NULL", "BLACK") if is_null else colored(f"{us / 1000:6.2f} ms" if us >= 1000 else f"{us:6.1f} us", "RED" if us >= 10_000 else "YELLOW" if us >= 1000 else "GREEN")
          if prog is not None:
            if (meta := self._debug_meta.get(prog.pid)) is None:
              from tinybh.compiler.ir import dispatch_label, format_precision
              kp = self._kernels.get(prog.pid)
              meta = (dispatch_label(op.name, cores, kp), format_precision(kp) if kp is not None else "")
              self._debug_meta[prog.pid] = meta
            lbl, prec_s = meta
            nstr = colored(f"{lbl:<22}", "WHITE")
            pcol = f"  {prec_s}" if prec_s else ""
            print(f"{colored('***', 'BLACK')} {colored(f'{c.name:<4}', 'CYAN')}  {nstr}  {tstr}{pcol}")
          else:
            print(f"{colored('***', 'BLACK')} {colored(f'{c.name:<4}', 'CYAN')}  {colored(f'{op.name:<22}', 'BLACK')}  {tstr}")
        if self.viz:
          if prog is not None: record_raw_program(prog, grid=c.grid, if_missing=True)
          oob_dict = None
          if prog is not None and c in oob_traces:
            tr = oob_traces[c]
            sub = tr.slice_time(t0 // 27, t1 // 27)
            if sub.n_samples < 2: sub = tr
            oob_dict = sub.to_dict(prog=prog, per_worker=True)
          record_event(c.name, op.kind, op.name, prog.pid if prog else 0, cores,
                       us, oob=oob_dict, start_us=t0 / abi.WALL_CLOCK_HZ, queue="x280")
      if self.viz:
        for c in self.cards:
          if c._x280_win is not None:
            record_x280(c.name, c.x280_stats(), c.x280_profile(256))

  def timings_us(self) -> list[tuple[str, float]]:
    """Sync all cards and return `(op_name, elapsed_microseconds)` for every `timed=True` operation."""
    for c in self.cards: c.sync()
    out: list[tuple[str, float]] = []
    for n, c, q in self.stamps:
      assert (h := self.slots[c].host) is not None
      mv = h.view(fmt="Q").mv
      out.append((n, (int(mv[q + 1]) - int(mv[q])) / abi.WALL_CLOCK_HZ))
    return out

  def precision(self):
    """Audit precision and hardware quirks across every kernel in this compiled queue."""
    from tinybh.verify.precision import analyze
    return analyze(self)

  def cycles(self, params: dict[str, int] | None = None) -> float:
    """Predict total device cycles across every kernel launch in this compiled queue."""
    return _queue_cycles(self, params=params)

def _queue_cycles(q, *, params: dict[str, int] | None = None) -> float:
  cache: dict[int, float] = {}
  total = 0.0
  for op in q.ops:
    if op.kind != "exec": continue
    p0 = op.payload[0]
    kp = q._kernels.get(p0.pid) if hasattr(p0, "pid") else p0
    if kp is None: raise ValueError(f"cannot predict cycles for raw program {op.name!r}")
    if (key := id(kp)) not in cache: cache[key] = float(kp.cycles(params=params))
    total += cache[key]
  return total

def _buffers(v):
  from tinybh.runtime.buffer import Buffer
  if isinstance(v, (Buffer, Mem)): yield v
  elif isinstance(v, (tuple, list, dict)):
    for x in (v.values() if isinstance(v, dict) else v): yield from _buffers(x)

def _swap(v, m:dict[int, Any]):
  if id(v) in m: return m[id(v)]
  if isinstance(v, (tuple, list)): return type(v)(_swap(x, m) for x in v)
  return {k: _swap(x, m) for k, x in v.items()} if isinstance(v, dict) else v

_capture: ContextVar[Queue | None] = ContextVar("command_queue", default=None)

class jit:
  """Capture a multi-kernel step into a `Queue` on first call and replay patched command streams with zero recompile.

  Works on standalone functions and `class Model` methods. Pass bound `bh.Variable`s (e.g. `pos.bind(i)`) for
  dynamic integer arguments such as KV-cache positions; replay patches buffer addresses and scalar arguments in place.

  ```python exec="true" source="above" result="python"
  import tinybh as bh
  from tinybh import dtypes

  @bh.kernel
  def add_one(g, x):
    out = g.dram(x)
    for i in g.shard(x.shape[0]):
      out[i] = x[i].read() + 1.0
    return out

  @bh.jit
  def step(x):
    return add_one(x)

  with bh.Context(NULL=1):
    x = bh.Buffer.zeros((140, 16, 16), dtypes.bf16)
    y = step(x)
    print("output:", y)
    print(step.precision())
  ```
  """
  def __init__(self, f):
    self.fn, self._sig = f, inspect.signature(f)
    self.cache: dict[Any, tuple[Queue, CompiledQueue, Any, dict[int, str]]] = {}
    self.queue: Queue | None = None
    self.compiled: CompiledQueue | None = None
    self.result: Any = None
    self._instances: weakref.WeakKeyDictionary[Any, jit] = weakref.WeakKeyDictionary()
    self.__name__, self.__doc__, self.__wrapped__ = getattr(f, "__name__", repr(f)), getattr(f, "__doc__", None), f

  def __get__(self, obj, objtype=None):
    if obj is None: return self
    try:
      if (bound := self._instances.get(obj)) is None:
        self._instances[obj] = bound = jit(self.fn.__get__(obj, objtype))
      return bound
    except TypeError:
      return jit(self.fn.__get__(obj, objtype))

  def capture(self, *args, grid: Grid | None = None, stage: str = "select", **kwargs) -> Queue:
    """Capture this step into a `Queue` without running (works online or offline with symbolic Buffers)."""
    return Queue.capture(self.fn, *args, grid=grid, stage=stage, **kwargs)

  def precision(self):
    """Audit precision across the captured `Queue`."""
    from tinybh.verify.precision import analyze
    return analyze(self)

  def cycles(self, params: dict[str, int] | None = None) -> float:
    """Predict total device cycles across the captured `Queue`."""
    if (inner := self.compiled or self.queue) is None: raise ValueError(f"{self.__name__} has not been run or captured yet")
    return inner.cycles(params=params)

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    """Execute this jitted step (capturing and compiling a `Queue` on first call per input/bound signature, then replaying)."""
    if _capture.get() is not None: return self.fn(*args, **kwargs)
    from tinybh.runtime.buffer import Buffer
    bound = self._sig.bind(*args, **kwargs)
    bound.apply_defaults()
    key_parts, patches, seen_roots, mem_slots, root_slots, ret_map = [], {}, {}, {}, {}, {}
    orig_args = dict(bound.arguments)
    for pname, val in orig_args.items():
      if isinstance(val, Buffer) and val.mem is not None:
        val.mem.check()
        rid = id(val.mem.root)
        if rid in seen_roots:
          alias, slot = seen_roots[rid]
          off, root_slots[rid], patches[slot] = val.mem.addr - val.mem.root.addr, (slot, val.mem.root.addr), val.mem.root
        else:
          alias, slot, off = len(seen_roots), f"__t{len(seen_roots)}", 0
          seen_roots[rid], mem_slots[id(val.mem)], patches[slot] = (alias, slot), (slot, val.mem.addr), val.mem
          root_slots[rid] = (slot, val.mem.addr)
        key_parts.append((pname, "T", val.key, val.card, alias, off))
        ret_map[id(val)] = pname
      elif (vi := _var_info(val)) is not None:
        vname, vmin, vmax, uval = vi
        if uval is None: raise ValueError(f"Variable {vname!r} is unbound: call .bind(value)")
        key_parts.append((pname, "Var", vname, vmin, vmax))
        patches[vname], bound.arguments[pname] = uval, Param(vname, "i", bounds=(vmin, vmax))
      else: key_parts.append((pname, "V", val))
    if (key := tuple(key_parts)) not in self.cache:
      q = Queue()
      q._inputs = tuple(v for v in orig_args.values() if isinstance(v, Buffer))
      out = q._with_capture(lambda: self.fn(*bound.args, **bound.kwargs))
      q._result = out
      self.cache[key] = (q, q.compile(outputs=out, _inputs=(mem_slots, root_slots)), out, ret_map)
    q_hit, compiled, result, orig_ret = self.cache[key]
    self.queue, self.compiled, self.result = q_hit, compiled, result
    compiled.run(patches or None, wait=True)
    return _swap(result, {oid: orig_args[p] for oid, p in orig_ret.items()}) if orig_ret else result

class Queue:
  """Ordered command queue recording kernel launches, copies, X280 CPU calls, and L1 sharding before compilation.

  Use `Queue.capture(fn, *args)` to record an entire model step offline with symbolic `Buffer` descriptors
  for `.precision()`, `.cycles()`, or `bh.verify.check()`, or call `.compile()` / `.run()` on live hardware
  (or under `NULL=1`) to plan temporary DRAM arenas and execute on the X280 command ring.
  """
  def __init__(self, cluster: Cluster | None = None, *, grid: Grid | None = None, stage: str = "select", l1_floor: int = 0):
    """Initialize an empty command queue.

    Args:
      cluster: Optional `Cluster` used for inter-card Ethernet/PCIe transport selection.
      grid: Optional `Grid` for offline capture (defaults to `P150`).
      stage: Compiler lowering stage used during offline capture (`'select'`, `'place'`, `'streams'`, or `'emit'`).
      l1_floor: Initial L1 address floor tracked during offline capture.
    """
    self.cluster, self.ops, self._refs, self._temps, self._kernels = cluster, [], {}, {}, {}
    self.blocks: list[QueueBlock] = []
    self._block_stack: list[int] = []
    self._offline = grid is not None and cluster is None
    self._eager = False
    self.grid, self._stage, self.l1_floor = grid or P150, stage, l1_floor
    self._compiled: CompiledQueue | None = None
    self._inputs: tuple[Any, ...] = ()
    self._result: Any = None

  @classmethod
  def capture(cls, fn: Callable[..., Any], *args: Any, grid: Grid | None = None, stage: str = "select", **kwargs: Any) -> Queue:
    """Capture `fn(*args, **kwargs)` into a `Queue` without executing it on hardware.

    Works both online (live `Buffer`s) and completely offline (symbolic `Buffer` descriptors) so you can
    run `.precision()`, `.cycles()`, or `bh.verify.check()` on multi-kernel models before touching a card.

    Args:
      fn: Function, bound method, or `@bh.jit` callable to trace.
      *args: Positional arguments forwarded to `fn`.
      grid: Target `Grid` for offline capture (defaults to `P150`).
      stage: Lowering stage for offline kernels (`'select'`, `'place'`, `'streams'`, or `'emit'`).
      **kwargs: Keyword arguments forwarded to `fn`.

    Returns:
      Populated `Queue` containing all recorded launches and copies.
    """
    from tinybh.runtime.buffer import Buffer
    target = fn.fn if isinstance(fn, jit) else getattr(fn, "__wrapped__", fn)
    buf_args = tuple(a for a in (*args, *kwargs.values()) if isinstance(a, Buffer))
    q = cls(grid=grid, stage=stage)
    q._offline = any(b.mem is None for b in buf_args) or (grid is not None and not any(b.mem is not None for b in buf_args))
    q._inputs = buf_args
    q._result = q._with_capture(lambda: target(*args, **kwargs))
    return q

  @property
  def launches(self) -> list[tuple[str, Any]]:
    """List of `(name, program_or_kernel)` for every kernel launch recorded in this queue."""
    return [(op.name, op.payload[0]) for op in self.ops if op.kind == "exec"]

  def precision(self):
    """Audit precision and hardware quirks across every kernel in this queue."""
    from tinybh.verify.precision import analyze
    return analyze(self)

  def cycles(self, params: dict[str, int] | None = None) -> float:
    """Predict total device cycles across every kernel launch in this queue."""
    return _queue_cycles(self, params=params)

  @contextmanager
  def block(self, name: str, *, inputs: Sequence[Any] = (), outputs: Sequence[Any] = ()):
    """Mark a contiguous range of queued ops as a named logical block (e.g. a layer) with zero device overhead."""
    idx, start = len(self.blocks), len(self.ops)
    parent = self._block_stack[-1] if self._block_stack else None
    handle = _BlockHandle(name, inputs, outputs)
    self.blocks.append(QueueBlock(name, start, start, handle.inputs, handle.outputs, parent))
    self._block_stack.append(idx)
    try: yield handle
    finally:
      self._block_stack.pop()
      out = handle.outputs if isinstance(handle.outputs, tuple) else (tuple(handle.outputs) if isinstance(handle.outputs, list) else (handle.outputs,))
      inp = handle.inputs if isinstance(handle.inputs, tuple) else (tuple(handle.inputs) if isinstance(handle.inputs, list) else (handle.inputs,))
      self.blocks[idx] = QueueBlock(handle.name, start, len(self.ops), inp, out, parent)

  def _exec_offline(self, kp: Any, reads: Sequence[Any], writes: Sequence[Any], *, timed: bool = False):
    self._offline = True
    self._kernels[id(kp)] = kp
    rs, ws = tuple(reads), tuple(writes)
    self.ops.append(_Op("exec", None, timed, kp.name, (kp, rs, ws), rs, ws, rs, ws))

  def _with_capture(self, fn):
    tok = _capture.set(self)
    try: return fn()
    finally: _capture.reset(tok)

  def _alloc_dram(self, card:Card, nbytes:int) -> Mem:
    m = Mem(card, 0, nbytes, "pending", _graph=self, _views=[])
    self._temps[id(m)] = m
    return m

  def _empty(self, shape, dtype=None, device=0, *, layout=None):
    from tinybh.runtime.buffer import Buffer
    return self._with_capture(lambda: Buffer.empty(shape, dtype, device=device, layout=layout))

  def exec(self, card:Card, prog:Program, args:bytes|Sequence[Mem|int|Param]=b"", *,
           reads:Sequence[Mem]=(), writes:Sequence[Mem]=(), timed:bool=False, name:str="", _kernel:Any=None,
           buf_reads:Sequence[Any]=(), buf_writes:Sequence[Any]=()) -> None:
    """Record a kernel `Program` launch on `card` with kernargs `args` and optional explicit `reads`/`writes` dependencies."""
    for m in (*reads, *writes, *args):
      if isinstance(m, Mem):
        m.check(self)
        self._refs[id(m.root)] = m.root
    if not reads and not writes and not isinstance(args, (bytes, bytearray)):
      r_mems = w_mems = tuple(m for m in args if isinstance(m, Mem))
    else: r_mems, w_mems = tuple(reads), tuple(writes)
    if _kernel is not None: self._kernels[prog.pid] = _kernel
    self.ops.append(_Op("exec", card, timed, name or prog.name or "exec", (prog, args), r_mems, w_mems, tuple(buf_reads), tuple(buf_writes)))

  def cpu_call(self, card:Card, op_id:int, args:bytes|Sequence[Any]=b"", *, res_addr:int|Mem|Param=0,
               flags:int=0, reads:Sequence[Mem]=(), writes:Sequence[Mem]=(), timed:bool=False, name:str="x280_call") -> None:
    """Record an inline `PKT_CPU_CALL` in the card's ordered X280 stream."""
    raw = isinstance(args, (bytes, bytearray, memoryview))
    arg_mems = () if raw else tuple(a for a in args if isinstance(a, Mem))
    for m in (*reads, *writes, *([res_addr] if isinstance(res_addr, Mem) else []), *arg_mems):
      if isinstance(m, Mem):
        m.check(self)
        self._refs[id(m.root)] = m.root
    self.ops.append(_Op("cpu_call", card, timed, name, (op_id, bytes(args) if raw else tuple(args), res_addr, flags),
                        tuple(reads), tuple(writes)))

  def copy(self, dst:Any, src:Any, *,
           nbytes:int|None=None, via:str|None=None, max_links:int|None=None, timed:bool=False, name:str="") -> None:
    """Record a host<->DRAM, intra-card DRAM, or inter-card (`via='eth'|'pcie'`) copy of `nbytes` bytes."""
    from tinybh.runtime.buffer import Buffer
    dst_buf, src_buf = (dst if isinstance(dst, Buffer) else None), (src if isinstance(src, Buffer) else None)
    dst_m: Any = dst_buf.mem if dst_buf is not None else dst
    src_m: Any = src_buf.mem if src_buf is not None else src
    if dst_buf is not None and src_buf is not None and (dst_m is None or src_m is None):
      self._offline = True
      nb = min(src_buf.nbytes, dst_buf.nbytes) if nbytes is None else nbytes
      self.ops.append(_Op("copy_local", None, timed, name or "copy_local", (dst_buf, src_buf, nb), (src_buf,), (dst_buf,), (src_buf,), (dst_buf,), {"nbytes": nb, "via": via}))
      return
    for m in (dst_m, src_m):
      if isinstance(m, Mem):
        m.check(self)
        if m.space == "l1": raise ValueError("use shard_l1 for worker L1 uploads")
        self._refs[id(m.root)] = m.root
    if not isinstance(dst_m, Mem) and not isinstance(src_m, Mem): raise TypeError("copy requires a device allocation")
    nb = min(m.nbytes for m in (src_m, dst_m) if isinstance(m, Mem)) if nbytes is None else nbytes
    def _nbytes(x: Any) -> int: return x.nbytes if isinstance(x, Mem) else memoryview(x).nbytes
    if not 0 < nb <= min(_nbytes(src_m), _nbytes(dst_m)): raise ValueError("copy exceeds allocation")
    if not isinstance(dst_m, Mem) or not isinstance(src_m, Mem):
      if isinstance(dst_m, Mem) and not isinstance(src_m, Mem): cin, mem, mv = True, dst_m, memoryview(src_m).cast("B")
      else:
        assert isinstance(src_m, Mem) and not isinstance(dst_m, Mem)
        cin, mem, mv = False, src_m, memoryview(dst_m).cast("B")
      if mem.space == "host":
        assert mem.host is not None
        if cin: mem.host[:nb] = mv[:nb]
        else: mv[:nb] = mem.host[:nb]
        return
      br = () if cin else ((src_buf,) if src_buf is not None else ())
      bw = ((dst_buf,) if dst_buf is not None else ()) if cin else ()
      self.ops.append(_Op("copy_host", mem.card, timed, name or f"copy_{'h2d' if cin else 'd2h'}",
                          (cin, mem, mv, nb), () if cin else (mem,), (mem,) if cin else (), br, bw, {"cin": cin, "nbytes": nb}))
      return
    br = (src_buf,) if src_buf is not None else ()
    bw = (dst_buf,) if dst_buf is not None else ()
    if dst_m.card is src_m.card:
      self.ops.append(_Op("copy_local", dst_m.card, timed, name or "copy_local", (dst_m, src_m, nb), (src_m,), (dst_m,), br, bw, {"nbytes": nb}))
      return
    mode, info = (self.cluster or ensure_cluster((src_m.card, dst_m.card))).transport(src_m.card, dst_m.card, via=via)
    if mode == "eth":
      links: list[EthLink] = info[:max_links] if max_links else info  # type: ignore[index]
      kind, s_tag, r_tag = "link", name or f"eth_send({len(links)}x)", name or f"eth_recv({len(links)}x)"
      s_arg, r_arg = [l.src_coord for l in links], [l.dst_coord for l in links]
    else: kind, s_tag, r_tag, s_arg, r_arg = "ring", name or "pcie_ring_send", name or "pcie_ring_recv", info, info
    meta = {"mode": mode, "nbytes": nb}
    self.ops += [_Op(kind, src_m.card, timed, s_tag, (True, src_m, nb, s_arg), (src_m,), (), br, (), meta),
                 _Op(kind, dst_m.card, timed, r_tag, (False, dst_m, nb, r_arg), (), (dst_m,), (), bw, meta)]

  def shard_l1(self, src:Any, cards:Any=None, select:str|Callable[[int, int, int], int|tuple[int, ...]|None]|None=None, *,
               dtype:Any=None, layout:Any=None, face:int|tuple[int, int]|None=None, tilize:bool=False, group:int|None=None) -> Any:
    """Record direct-to-L1 sharding of a NumPy array, safetensors slice, or DRAM `Buffer` across `cards`."""
    from tinybh.runtime.buffer import Buffer, ShardPlan
    from tinybh.runtime.cluster import get_card
    is_buf = isinstance(src, Buffer)
    if cards is None: cards = src.card if is_buf else 0
    single = isinstance(cards, (int, str, Card))
    cards = (get_card(cards),) if single else tuple(get_card(c) for c in cards)
    if not cards or len(set(cards)) != len(cards): raise ValueError("expected distinct cards")
    if is_buf:
      if tilize or face is not None or src.space != AddrSpace.GLOBAL or dtype not in (None, src.dtype) or layout not in (None, src.layout):
        raise ValueError("expected a dense DRAM buffer with matching dtype and layout")
      if cards != (src.card,): raise ValueError("use a local DRAM source per card")
      assert src.mem is not None
      src.mem.check(self)
      shape, dtype, layout = src.shape, src.dtype, src.layout
    else: shape = tuple(src.get_shape()) if hasattr(src, "get_shape") else src.shape
    if is_buf and dtype in dtypes.bfps: raise ValueError("shard packed BFP as explicit storage bytes")
    if select is None:
      min_ndim = 3 if (tilize or (is_buf and src.face is not None)) else 2
      if len(shape) < min_ndim:
        raise ValueError(f"default axis-0 sharding requires at least {min_ndim} dims for {shape}; use select='replicate'")
    elif select != "replicate" and not callable(select):
      raise TypeError(f"select must be None, 'replicate', or callable, got {select!r}")
    out = []
    for rank, card in enumerate(cards):
      def _sel(r:int, x:int, y:int, rows:int=card.grid.rows) -> tuple[int, ...] | None:
        if select == "replicate": return ()
        return (cid,) if (cid := x * rows + y) < shape[0] else None
      plan = ShardPlan.build(card.grid, rank, select if callable(select) else _sel)
      if not plan.groups:
        out.append(None)
        continue
      local, groups = plan.local_shape(shape), []
      if is_buf:
        assert src.mem is not None
        if src.face and len(local) < 2: raise ValueError("shard only the leading buffer dimensions")
        dst = Buffer.l1(src.replace(_tiles=src.tiles[len(shape) - len(local):], mem=None), device=card, core_mask=plan.mask)
        for key, ids in plan.groups:
          off = 0
          for n, idx in zip(src.tiles, key): off = off * n + idx
          groups.append((src.mem.view(off * dst.nbytes, dst.nbytes), ids))
      else:
        for key, ids in plan.groups:
          a, spec = Buffer.pack_numpy(src[key], dtype, layout=layout, face=face, tilize=tilize, group=group)
          if spec.shape != local: raise ValueError("unexpected shard shape")
          buf = card.alloc_host(a.nbytes)
          assert buf.host is not None
          buf.host[:] = memoryview(a).cast("B")
          groups.append((buf, ids))
        dst = Buffer.l1(spec, device=card, core_mask=plan.mask)
      assert dst.mem is not None
      for buf, _ in groups: self._refs[id(buf.root)] = buf.root
      self._refs[id(dst.mem.root)] = dst.mem.root
      self.ops.append(_Op("shard", card, False, "shard_l1", (dst.mem, groups), tuple(b for b, _ in groups), (dst.mem,),
                          (src,) if is_buf else (), (dst,), {"groups": tuple(plan.groups), "local_shape": local}))
      out.append(dst)
    return out[0] if single else tuple(out)

  def _plan_temps(self, outputs=None) -> tuple[list[Mem], dict[Card, int]]:
    if not self._temps: return [], {}
    first, last, consumed, co_access = {}, {}, set(), collections.defaultdict(set)
    for i, op in enumerate(self.ops):
      w_roots = {id(m.root) for m in op.writes}
      touched = {rid for m in (*op.reads, *op.writes) if (rid := id(m.root)) in self._temps}
      for rid in touched:
        first.setdefault(rid, i)
        last[rid] = i
        co_access[rid].update(touched - {rid})
      consumed.update(rid for m in op.reads if (rid := id(m.root)) in self._temps and rid not in w_roots)
    if outputs is not None:
      pinned = {id(m.root) for x in _buffers(outputs) if (m := (x if isinstance(x, Mem) else x.mem)) is not None}
    else: pinned = self._temps.keys() - consumed

    def _bind(r:Mem, base:int, *, parent:Mem|None=None, heap=None):
      r.addr, r.space, r._parent, r._heap, r._graph = base, "dram", parent, heap, None
      for v in r._views or (): v.addr, v.space, v._parent = v.addr + base, "dram", parent or r
      r._views = None

    def _dram_bank(off:int, banks:int) -> int:
      p = off >> 12
      return (p ^ (p >> 5) ^ (p >> 9)) & 7 if banks == 8 else ((p % banks) + ((p // banks) & 3)) % banks

    stagger_shifts = tuple(s << 17 for s in (0, 2, 4, 6, 1, 3, 5, 7))
    by_card: dict[Card, list[tuple[int, int, int, Mem]]] = collections.defaultdict(list)
    for rid, r in self._temps.items():
      if rid in pinned:
        backing = r.card.alloc_dram(r.nbytes)
        heap, backing._heap = backing._heap, None
        _bind(r, backing.addr, heap=heap)
      elif rid in first:
        blk = getattr(getattr(r.card, "dram_heap", None), "block_size", 4096)
        by_card[r.card].append((first[rid], last[rid], round_up(max(1, r.nbytes), blk), r))
      else: r._graph = r._views = None

    arenas, arena_bytes = [], {}
    for card, items in by_card.items():
      banks = getattr(getattr(card, "grid", None), "banks", 8)
      placed, placed_bank, offsets, peak = [], {}, [], 0
      for f, l, sz, r in sorted(items, key=lambda x: (-x[2], x[0])):
        off, limit = 0, None
        for bo, be in sorted((po, pe) for pf, pl, po, pe in placed if pf <= l and f <= pl):
          if off + sz <= bo:
            limit = bo
            break
          off = max(off, be)
        if sz >= (1 << 20) and (used := collections.Counter(placed_bank[p] for p in co_access.get(id(r), ()) if p in placed_bank)):
          cands = [(idx, off + s) for idx, s in enumerate(stagger_shifts) if limit is None or off + s + sz <= limit]
          off = min(cands, key=lambda c: (used[_dram_bank(c[1], banks)], c[0]))[1]
        placed.append((f, l, off, off + sz))
        placed_bank[id(r)] = _dram_bank(off, banks)
        offsets.append((r, off))
        peak = max(peak, off + sz)
      arenas.append(arena := card.alloc_dram(peak))
      arena_bytes[card] = peak
      for r, off in offsets: _bind(r, arena.addr + off, parent=arena)
    self._temps.clear()
    return arenas, arena_bytes

  def compile(self, *, outputs:Any=None, _inputs:Any=None) -> CompiledQueue:
    """Plan temporary DRAM arenas, build one ordered stream per card, and return a `CompiledQueue`."""
    if self._offline: raise ValueError("cannot compile a Queue with symbolic (no-device) buffers")
    arenas, arena_bytes = self._plan_temps(outputs)
    mem_slots, root_slots = _inputs or ({}, {})
    def patchable(m:Mem):
      return Param(hit[0], "Q", m.addr - hit[1]) if (hit := mem_slots.get(id(m)) or root_slots.get(id(m.root))) else m
    def to_addr(x): return (p if isinstance(p := patchable(x), Param) else p.addr) if isinstance(x, Mem) else x
    out_ops, fitted = [], {}
    for op in self.ops:
      if op.kind == "exec":
        prog, args = op.payload
        if (kernel := self._kernels.get(prog.pid)) is not None:
          key = (prog.pid, limit := min(op.card.l1_limits[:kernel.cores]))
          if key not in fitted: fitted[key] = kernel.fit_l1(limit)
          kernel = fitted[key]
          prog = kernel.binary
          self._kernels[prog.pid] = kernel
        pargs = [patchable(a) if isinstance(a, Mem) else a for a in args] if isinstance(args, (list, tuple)) else args
        out_ops.append(replace(op, payload=(prog, pargs)))
      elif op.kind == "cpu_call":
        op_id, args, res_addr, flags = op.payload
        pargs = [patchable(a) if isinstance(a, Mem) else a for a in args] if isinstance(args, (list, tuple)) else args
        out_ops.append(replace(op, payload=(op_id, pargs, to_addr(res_addr), flags)))
      elif op.kind == "shard":
        out_ops.append(replace(op, payload=(op.payload[0], [(to_addr(b), ids) for b, ids in op.payload[1]])))
      else: out_ops.append(replace(op, payload=tuple(to_addr(x) for x in op.payload)))
    refs = {id(a): a for a in arenas} | {id(r): r for m in self._refs.values() if id(r := m.root) not in root_slots and r.space != "pending"}
    return CompiledQueue(out_ops, refs.values(), arena_bytes=arena_bytes, kernels=self._kernels, blocks=self.blocks)

  def run(self, patches: dict[str, Any] | None = None, *, wait: bool = True) -> None:
    """Compile (on first call) and execute this queue with optional runtime `patches`."""
    if self._compiled is None: self._compiled = self.compile()
    return self._compiled.run(patches, wait=wait)
