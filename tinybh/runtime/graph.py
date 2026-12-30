"""Replayable command queues (`Queue`, `CompiledQueue`), runtime-patchable `Param`s, `Variable`s, and `@jit` capture."""
from __future__ import annotations
import collections, inspect, struct, weakref
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Callable, Sequence
from tinygrad.uop.ops import UOp
Variable = UOp.variable
from tinybh.helpers import DEBUG, VIZ, round_up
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
class _Op:
  kind: str          # exec, cpu_call, copy_local, link, ring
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
    self.ring_pos, self.l1_ends = collections.Counter(), [0] * len(card.workers)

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
    arg_bytes, rel = _pack_args(args)
    if len(arg_bytes) > abi.ARG_BYTES: raise ValueError(f"{prog.name} kernargs {len(arg_bytes)} B > {abi.ARG_BYTES} B")
    start = self.pkt("IIQIIQ", abi.PKT_EXEC, len(arg_bytes), programs[key].addr, len(prog.image), 0, prog.pid, payload=arg_bytes) + abi.PKT_SIZE
    self.patches.extend((start + off, n, fmt, aoff, bnd) for off, n, fmt, aoff, bnd in rel)

  def add_cpu_call(self, op_id:int, args:bytes|Sequence[Any], res_addr:int|Param=0, flags:int=0):
    payload, rel = (bytes(args), []) if isinstance(args, (bytes, bytearray, memoryview)) else _pack_args(args)
    if len(payload) > abi.CMD_STAGE_SIZE - abi.PKT_SIZE: raise ValueError("X280 CPU call exceeds command staging window")
    if op_id == abi.CPU_OP_SAMPLE and len(payload) != abi.SAMPLE_ARG_BYTES: raise ValueError("invalid X280 sample argument size")
    start = self.pkt("IIIIQ", abi.PKT_CPU_CALL, op_id, flags, len(payload), self._addr(res_addr, 0, len(self.blob), 16), payload=payload) + abi.PKT_SIZE
    self.patches.extend((start + off, n, fmt, aoff, bnd) for off, n, fmt, aoff, bnd in rel)

  def add_copy_local(self, dst:int|Param, src:int|Param, nbytes:int):
    for off in range(0, nbytes, abi.MAX_COPY):
      p = len(self.blob)
      self.pkt("IIQQI", abi.PKT_COPY, 0, self._addr(dst, off, p, 8), self._addr(src, off, p, 16), min(abi.MAX_COPY, nbytes - off))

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
    prod, cons = ring.bus[self.card], ring.bus[self.card] + 16
    for off in range(0, nbytes, ring.slot_bytes):
      i = self.ring_pos[ring]
      self.ring_pos[ring] += 1
      nb, slot = min(ring.slot_bytes, nbytes - off), ring.bus[self.card] + 4096 + (i % ring.slots) * ring.slot_bytes
      if send and i >= ring.slots: self.pkt("IIQI", abi.PKT_WAIT, 0, cons, (i - ring.slots + 1) & 0xffffffff)
      elif not send: self.pkt("IIQI", abi.PKT_WAIT, 0, prod, (i + 1) & 0xffffffff)
      p = len(self.blob)
      self.pkt("IIQQI", abi.PKT_COPY, 0, slot if send else self._addr(dram, off, p, 8), self._addr(dram, off, p, 16) if send else slot, nb)
      self.pkt("IIQI", abi.PKT_SIGNAL, 0, prod if send else cons, (i + 1) & 0xffffffff)

  def finish(self):
    self.mem = None
    if len(self.blob) <= abi.INLINE_BYTES: self.mv = memoryview(self.blob)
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
  def __init__(self, ops:list[_Op], refs=(), *, kernels:dict[int, Any]|None=None, host_io:list[tuple[bool, Mem, memoryview, int]]|None=None):
    # A copy-only stream can borrow 16 workers (fw/fast_dma.bin) for large aligned transfers.
    has_exec = {op.card for op in ops if op.kind == "exec"}
    upgraded: list[_Op] = []
    for op in ops:
      if op.kind == "copy_local" and op.card not in has_exec and op.card._fast_dma_ok():
        dst, src, nb = op.payload
        d_addr, s_addr = (dst.addr if isinstance(dst, Mem) else dst), (src.addr if isinstance(src, Mem) else src)
        if (nb >= 256 * 1024 and (nb & 16383) == 0 and isinstance(d_addr, int) and isinstance(s_addr, int)
            and (d_addr >> 62) != 1 and (s_addr >> 62) != 1 and (d_addr & 63) == 0 and (s_addr & 63) == 0):
          args = struct.pack("<QQI", d_addr, s_addr, nb // 16384)
          upgraded.append(_Op("exec", op.card, op.timed, op.name, (op.card._get_fast_dma_prog(), args), op.reads, op.writes, op.buf_reads, op.buf_writes, op.meta))
          continue
      upgraded.append(op)
    ops = upgraded
    self.ops, self.refs, self._kernels, self.host_io = ops, tuple(refs), dict(kernels or {}), list(host_io or [])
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
    self.programs, self.streams = {}, {c: _Stream(c) for c in self.cards}
    self.last, self.viz, self.debug = dict.fromkeys(self.cards, 0), bool(VIZ.value), bool(DEBUG.value)
    self._debug_meta: dict[int, tuple[str, str]] = {}
    timed_cnt = collections.Counter(op.card for op in ops if op.timed or self.viz or self.debug)
    self.slots = {c: c.alloc_host(16 * timed_cnt[c]) for c in self.cards if timed_cnt[c]}
    self._stamps, slot_pos = [], dict.fromkeys(self.cards, 0)
    for op in ops:
      c, q = op.card, self.streams[op.card]
      if want_ts := (op.timed or self.viz or self.debug):
        sl, off = self.slots[c], slot_pos[c]
        slot_pos[c] += 16
        self._stamps.append((op, c, off // 8))
        q.pkt("IIQI", abi.PKT_TIMESTAMP, 0, sl.addr + off, 0)
      if op.kind == "exec": q.add_exec(*op.payload, self.programs)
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
    for cin, h, mv, nb in self.host_io:
      if cin:
        assert h.host is not None
        h.host[:nb] = mv[:nb]
    oob_profs = None
    if self.viz:
      from tinybh.tools.viz import trace_queue_start
      oob_profs = trace_queue_start(self)
    for c, q in self.streams.items(): self.last[c] = c.submit(q.mem.addr if q.mem else 0, q.mv)
    need_d2h = any(not cin for cin, *_ in self.host_io)
    if wait or need_d2h or self.viz or self.debug:
      for c in self.cards: c.sync()
    for cin, h, mv, nb in self.host_io:
      if not cin:
        assert h.host is not None
        mv[:nb] = h.host.mv[:nb]
    if self.viz or self.debug:
      from tinybh.tools.viz import trace_queue_finish
      trace_queue_finish(self, oob_profs or {})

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

def _swap(v, m:dict[int, Any]):
  if id(v) in m: return m[id(v)]
  if isinstance(v, (tuple, list)): return type(v)(_swap(x, m) for x in v)
  return {k: _swap(x, m) for k, x in v.items()} if isinstance(v, dict) else v

_capture: ContextVar[Queue | None] = ContextVar("command_queue", default=None)

class jit:
  """Capture a multi-kernel step into a `Queue` on first call and replay patched command streams with zero recompile.

  Works on standalone functions and `class Model` methods. Pass bound `bh.Variable`s (e.g. `pos.bind(i)`) for
  dynamic integer arguments such as KV-cache positions; replay patches buffer addresses and scalar arguments in place.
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
      self.cache[key] = (q, q.compile(_inputs=(mem_slots, root_slots)), out, ret_map)
    q_hit, compiled, result, orig_ret = self.cache[key]
    self.queue, self.compiled, self.result = q_hit, compiled, result
    compiled.run(patches or None, wait=True)
    return _swap(result, {oid: orig_args[p] for oid, p in orig_ret.items()}) if orig_ret else result

class Queue:
  """Ordered command queue recording kernel launches, copies, and X280 CPU calls before compilation.

  Use `Queue.capture(fn, *args)` to record an entire model step offline with symbolic `Buffer` descriptors
  for `.precision()`, `.cycles()`, or `bh.verify.check()`, or call `.compile()` / `.run()` on live hardware
  (or under `NULL=1`) to execute on the X280 command ring.
  """
  def __init__(self, cluster: Cluster | None = None, *, grid: Grid | None = None, stage: str = "select", l1_floor: int = 0):
    self.cluster, self.ops, self._refs, self._kernels, self._host_io = cluster, [], {}, {}, []
    self._offline = grid is not None and cluster is None
    self._eager = False
    self.grid, self._stage, self.l1_floor = grid or P150, stage, l1_floor
    self._compiled: CompiledQueue | None = None
    self._inputs: tuple[Any, ...] = ()
    self._result: Any = None

  @classmethod
  def capture(cls, fn: Callable[..., Any], *args: Any, grid: Grid | None = None, stage: str = "select", **kwargs: Any) -> Queue:
    """Capture `fn(*args, **kwargs)` into a `Queue` without executing it on hardware."""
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

  def _exec_offline(self, kp: Any, reads: Sequence[Any], writes: Sequence[Any], *, timed: bool = False):
    self._offline = True
    self._kernels[id(kp)] = kp
    rs, ws = tuple(reads), tuple(writes)
    self.ops.append(_Op("exec", None, timed, kp.name, (kp, rs, ws), rs, ws, rs, ws))

  def _with_capture(self, fn):
    tok = _capture.set(self)
    try: return fn()
    finally: _capture.reset(tok)

  def exec(self, card:Card, prog:Program, args:bytes|Sequence[Mem|int|Param]=b"", *,
           reads:Sequence[Mem]=(), writes:Sequence[Mem]=(), timed:bool=False, name:str="", _kernel:Any=None,
           buf_reads:Sequence[Any]=(), buf_writes:Sequence[Any]=()) -> None:
    """Record a kernel `Program` launch on `card` with kernargs `args` and optional explicit `reads`/`writes` dependencies."""
    for m in (*reads, *writes, *args):
      if isinstance(m, Mem):
        m.check()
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
        m.check()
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
        m.check()
        if m.space == "l1": raise ValueError("use shard_l1 for worker L1 uploads")
        self._refs[id(m.root)] = m.root
    if not isinstance(dst_m, Mem) and not isinstance(src_m, Mem): raise TypeError("copy requires a device allocation")
    nb = min(m.nbytes for m in (src_m, dst_m) if isinstance(m, Mem)) if nbytes is None else nbytes
    def _nbytes(x: Any) -> int: return x.nbytes if isinstance(x, Mem) else memoryview(x).nbytes
    if not 0 < nb <= min(_nbytes(src_m), _nbytes(dst_m)): raise ValueError("copy exceeds allocation")
    if not isinstance(dst_m, Mem) or not isinstance(src_m, Mem):
      cin = isinstance(dst_m, Mem)
      mem, mv = (dst_m, memoryview(src_m).cast("B")) if cin else (src_m, memoryview(dst_m).cast("B"))
      if mem.space == "host":
        assert mem.host is not None
        if cin: mem.host[:nb] = mv[:nb]
        else: mv[:nb] = mem.host[:nb]
        return
      h = mem.card.alloc_host(nb)
      self._refs[id(h)] = h
      self._host_io.append((cin, h, mv, nb))
      br = () if cin else ((src_buf,) if src_buf is not None else ())
      bw = ((dst_buf,) if dst_buf is not None else ()) if cin else ()
      self.ops.append(_Op("copy_local", mem.card, timed, name or f"copy_{'h2d' if cin else 'd2h'}",
                          (mem, h, nb) if cin else (h, mem, nb), (h,) if cin else (mem,), (mem,) if cin else (h,), br, bw))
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

  def compile(self, *, _inputs:Any=None) -> CompiledQueue:
    """Build one ordered command stream per card and return a `CompiledQueue`."""
    if self._offline: raise ValueError("cannot compile a Queue with symbolic (no-device) buffers")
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
      else: out_ops.append(replace(op, payload=tuple(to_addr(x) for x in op.payload)))
    refs = {id(r): r for m in self._refs.values() if id(r := m.root) not in root_slots}
    return CompiledQueue(out_ops, refs.values(), kernels=self._kernels, host_io=self._host_io)

  def run(self, patches: dict[str, Any] | None = None, *, wait: bool = True) -> None:
    """Compile (on first call) and execute this queue with optional runtime `patches`."""
    if self._compiled is None: self._compiled = self.compile()
    return self._compiled.run(patches, wait=wait)
