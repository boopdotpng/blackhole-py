"""Replayable command queues (`Queue`), runtime-patchable `Param`s, and `@jit` capture."""
from __future__ import annotations
import collections, inspect, struct, weakref
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Sequence
from tinygrad.uop.ops import UOp
from tinybh.helpers import DEBUG, VIZ, round_up
from tinybh.runtime import abi
from tinybh.runtime.abi import Program
from tinybh.runtime.card import Card, Cluster, Mem, SharedRing, ensure_cluster
from tinybh.runtime.grid import Grid, P150

def _var_info(v: Any) -> tuple[str, int, int, int | None] | None:
  return (v.expr, int(v.vmin), int(v.vmax), v.arg.val) if isinstance(v, UOp) and v.is_variable else None

@dataclass(frozen=True, slots=True)
class Param:
  name: str; fmt: str = "Q"; offset: int = 0; bounds: tuple[int, int] | None = None

@dataclass(frozen=True, slots=True)
class _Op:
  kind: str; card: Any; timed: bool; name: str; payload: Any
  reads: tuple[Any, ...] = (); writes: tuple[Any, ...] = (); buf_reads: tuple[Any, ...] = (); buf_writes: tuple[Any, ...] = ()

def _pack_args(args: bytes | Sequence[Any]) -> tuple[bytes, list[tuple[int, str, str, int, tuple[int, int] | None]]]:
  if isinstance(args, (bytes, bytearray, memoryview)): return bytes(args).ljust(max(8, round_up(len(args), 8)), b"\0"), []
  buf, patches = bytearray(), []
  for a in args:
    if isinstance(a, Param):
      sz = struct.calcsize("<" + a.fmt)
      off = round_up(len(buf), sz)
      buf += bytes(off - len(buf) + sz)
      patches.append((off, a.name, a.fmt, a.offset, a.bounds))
    else:
      if isinstance(a, Mem): fmt, v = "Q", a.addr
      elif isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str): fmt, v = a
      elif isinstance(a, (float, int)): fmt, v = ("f" if isinstance(a, float) else "i"), a
      else: raise TypeError(f"unsupported kernarg {type(a).__name__}")
      buf += bytes(round_up(len(buf), struct.calcsize("<" + fmt)) - len(buf)) + struct.pack("<" + fmt, v)
  return bytes(buf).ljust(max(8, round_up(len(buf), 8)), b"\0"), patches

class _Stream:
  def __init__(self, card: Card):
    self.card, self.blob, self.patches = card, bytearray(), []
    self.ring_pos, self.l1_ends = collections.Counter(), [0] * len(card.workers)
    self.mem: Mem | None = None; self.mv: memoryview | None = None

  def pkt(self, fmt: str, *words: int, payload: bytes = b"") -> int:
    off = len(self.blob)
    self.blob += struct.pack("<" + fmt, *words).ljust(abi.PKT_SIZE, b"\0")
    if payload: self.blob += payload.ljust(round_up(len(payload), abi.PKT_SIZE), b"\0")
    return off

  def _addr(self, a: int | Param, off: int, pkt_off: int, field_off: int) -> int:
    if not isinstance(a, Param): return a + off
    self.patches.append((pkt_off + field_off, a.name, "Q", a.offset + off, a.bounds))
    return 0

  def _reloc(self, start: int, rel): self.patches.extend((start + off, n, fmt, aoff, bnd) for off, n, fmt, aoff, bnd in rel)

  def add_exec(self, prog: Program, args: bytes | Sequence[Mem | int | Param], programs: dict[tuple[Card, int], Mem]):
    if (active := prog.cores or len(self.card.workers)) > len(self.card.workers):
      raise ValueError(f"{prog.name} needs {active} cores, {self.card.name} has {len(self.card.workers)}")
    ends = prog.scratch or (prog.l1_end,) * active
    self.card.check_l1(ends, prog.name)
    for i in range(active): self.l1_ends[i] = max(self.l1_ends[i], ends[i])
    if (key := (self.card, prog.pid)) not in programs:
      programs[key] = lib = self.card.alloc_host(len(prog.image)); assert lib.host is not None; lib.host[:] = prog.image
    arg_bytes, rel = _pack_args(args)
    if len(arg_bytes) > abi.ARG_BYTES: raise ValueError(f"{prog.name} kernargs {len(arg_bytes)} B > {abi.ARG_BYTES} B")
    self._reloc(self.pkt("IIQIIQ", abi.PKT_EXEC, len(arg_bytes), programs[key].addr, len(prog.image), 0, prog.pid, payload=arg_bytes) + abi.PKT_SIZE, rel)

  def add_cpu_call(self, op_id: int, args: bytes | Sequence[Any], res_addr: int | Param = 0, flags: int = 0):
    payload, rel = (bytes(args), []) if isinstance(args, (bytes, bytearray, memoryview)) else _pack_args(args)
    if len(payload) > abi.CMD_STAGE_SIZE - abi.PKT_SIZE: raise ValueError("X280 CPU call exceeds command staging window")
    if op_id == abi.CPU_OP_SAMPLE and len(payload) != abi.SAMPLE_ARG_BYTES: raise ValueError("invalid X280 sample argument size")
    self._reloc(self.pkt("IIIIQ", abi.PKT_CPU_CALL, op_id, flags, len(payload), self._addr(res_addr, 0, len(self.blob), 16), payload=payload) + abi.PKT_SIZE, rel)

  def add_copy_local(self, dst: int | Param, src: int | Param, nbytes: int):
    for off in range(0, nbytes, abi.MAX_COPY):
      p = len(self.blob)
      self.pkt("IIQQI", abi.PKT_COPY, 0, self._addr(dst, off, p, 8), self._addr(src, off, p, 16), min(abi.MAX_COPY, nbytes - off))

  def add_link(self, send: bool, dram: int | Param, nbytes: int, eth_coords: Sequence[int]):
    k = 1 if nbytes < 65536 else len(eth_coords)
    chunk = nbytes if k == 1 else round_up(nbytes // k, 4096)
    slices = [(off, nbytes - off if i == k - 1 else min(chunk, nbytes - off), eth_coords[i]) for i in range(k) if (off := i * chunk) < nbytes]
    pkts = [(bo + w * abi.MAX_COPY, min(abi.MAX_COPY, sz - w * abi.MAX_COPY), ec)
            for w in range(max((sz + abi.MAX_COPY - 1) // abi.MAX_COPY for _, sz, _ in slices)) for bo, sz, ec in slices if w * abi.MAX_COPY < sz]
    for idx, (off, nb, ec) in enumerate(pkts):
      self.pkt("IIQII", abi.PKT_LINK, int(send) | (0 if k == 1 or idx == len(pkts) - 1 else abi.LINK_ASYNC),
               self._addr(dram, off, len(self.blob), 8), nb, ec)

  def add_ring(self, send: bool, dram: int | Param, nbytes: int, ring: SharedRing, programs: dict[tuple[Card, int], Mem]):
    prod, cons = ring.bus[self.card], ring.bus[self.card] + 16
    fast_ok = self.card._fast_dma_ok()
    for off in range(0, nbytes, ring.slot_bytes):
      i = self.ring_pos[ring]; self.ring_pos[ring] += 1
      nb, slot = min(ring.slot_bytes, nbytes - off), ring.bus[self.card] + 4096 + (i % ring.slots) * ring.slot_bytes
      if send and i >= ring.slots: self.pkt("IIQI", abi.PKT_WAIT, 0, cons, (i - ring.slots + 1) & 0xffffffff)
      elif not send: self.pkt("IIQI", abi.PKT_WAIT, 0, prod, (i + 1) & 0xffffffff)
      if fast_ok and nb >= 256 * 1024 and (nb & 16383) == 0 and isinstance(dram, int) and ((dram + off) & 63) == 0:
        d, s = (slot, dram + off) if send else (dram + off, slot)
        self.add_exec(self.card._get_fast_dma_prog(), struct.pack("<QQI", d, s, nb // 16384), programs)
      else:
        p = len(self.blob)
        self.pkt("IIQQI", abi.PKT_COPY, 0, slot if send else self._addr(dram, off, p, 8), self._addr(dram, off, p, 16) if send else slot, nb)
      self.pkt("IIQI", abi.PKT_SIGNAL, 0, prod if send else cons, (i + 1) & 0xffffffff)

  def finish(self):
    self.mem = None if len(self.blob) <= abi.INLINE_BYTES else self.card.alloc_host(len(self.blob))
    if self.mem is None: self.mv = memoryview(self.blob)
    else: assert self.mem.host is not None; self.mem.host[:] = self.blob; self.mv = self.mem.host.mv; self.blob.clear()

  def patch(self, values: dict[str, Any] | None):
    if not self.patches: return
    vals = {(k.expr if isinstance(k, UOp) and k.is_variable else k): v for k, v in (values or {}).items()}
    for at, name, fmt, aoff, bounds in self.patches:
      if name not in vals: raise KeyError(f"missing runtime patch value for {name!r}")
      if isinstance(v := vals[name], Mem): v.check(); v = v.addr + aoff
      elif fmt == "Q": v = int(v) + aoff
      if bounds is not None and not bounds[0] <= v <= bounds[1]: raise ValueError(f"param {name}={v} outside [{bounds[0]}, {bounds[1]}]")
      struct.pack_into("<" + fmt, self.mv, at, v)

def _swap(v, m: dict[int, Any]):
  if id(v) in m: return m[id(v)]
  if isinstance(v, (tuple, list)): return type(v)(_swap(x, m) for x in v)
  return {k: _swap(x, m) for k, x in v.items()} if isinstance(v, dict) else v

_capture: ContextVar[Queue | None] = ContextVar("command_queue", default=None)

class jit:
  """Capture a multi-kernel step into a `Queue` on first call and replay patched command streams with zero recompile."""
  def __init__(self, f):
    self.fn, self._sig, self.cache = f, inspect.signature(f), {}
    self.queue: Queue | None = None; self.compiled: Queue | None = None; self.result: Any = None
    self._instances: weakref.WeakKeyDictionary[Any, jit] = weakref.WeakKeyDictionary()
    self.__name__, self.__doc__, self.__wrapped__ = getattr(f, "__name__", repr(f)), getattr(f, "__doc__", None), f

  def __get__(self, obj, objtype=None):
    if obj is None: return self
    try: return self._instances.setdefault(obj, jit(self.fn.__get__(obj, objtype)))
    except TypeError: return jit(self.fn.__get__(obj, objtype))

  def precision(self):
    from tinybh.verify.precision import analyze
    return analyze(self)

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    if _capture.get() is not None: return self.fn(*args, **kwargs)
    from tinybh.runtime.buffer import Buffer
    bound = self._sig.bind(*args, **kwargs); bound.apply_defaults()
    key_parts, patches, seen_roots, mem_slots, root_slots, ret_map = [], {}, {}, {}, {}, {}
    orig_args = dict(bound.arguments)
    for pname, val in orig_args.items():
      if isinstance(val, Buffer) and val.mem is not None:
        val.mem.check()
        if (rid := id(val.mem.root)) in seen_roots:
          alias, slot = seen_roots[rid]
          off, root_slots[rid], patches[slot] = val.mem.addr - val.mem.root.addr, (slot, val.mem.root.addr), val.mem.root
        else:
          alias, slot, off = len(seen_roots), f"__t{len(seen_roots)}", 0
          seen_roots[rid], mem_slots[id(val.mem)], patches[slot] = (alias, slot), (slot, val.mem.addr), val.mem
          root_slots[rid] = (slot, val.mem.addr)
        key_parts.append((pname, "T", val.key, val.card, alias, off)); ret_map[id(val)] = pname
      elif (vi := _var_info(val)) is not None:
        vname, vmin, vmax, uval = vi
        if uval is None: raise ValueError(f"Variable {vname!r} is unbound: call .bind(value)")
        key_parts.append((pname, "Var", vname, vmin, vmax))
        patches[vname], bound.arguments[pname] = uval, Param(vname, "i", bounds=(vmin, vmax))
      else: key_parts.append((pname, "V", val))
    if (key := tuple(key_parts)) not in self.cache:
      q = Queue()
      q._inputs = tuple(v for v in orig_args.values() if isinstance(v, Buffer))
      q._result = out = q._with_capture(lambda: self.fn(*bound.args, **bound.kwargs))
      self.cache[key] = (q.compile(_inputs=(mem_slots, root_slots)), out, ret_map)
    self.queue, self.result, orig_ret = self.cache[key]
    self.compiled = self.queue
    self.queue.run(patches or None)
    return _swap(self.result, {oid: orig_args[p] for oid, p in orig_ret.items()}) if orig_ret else self.result

class Queue:
  """Ordered, compilable, replayable command queue across one or more Blackhole cards."""
  def __init__(self, cluster: Cluster | None = None, *, grid: Grid | None = None, stage: str = "select", l1_floor: int = 0):
    self.cluster, self.ops, self._refs, self._kernels = cluster, [], {}, {}
    self._offline, self._eager, self._compiled = grid is not None and cluster is None, False, False
    self.grid, self._stage, self.l1_floor = grid or P150, stage, l1_floor
    self._inputs, self._result = (), None
    self.cards: list[Card] = []; self.streams: dict[Card, _Stream] = {}; self.slots: dict[Card, Mem] = {}
    self._stamps: list[tuple[_Op, Card, int]] = []; self.rings: list[SharedRing] = []; self.peers: dict[Card, Any] = {}
    self.programs: dict[tuple[Card, int], Mem] = {}; self.refs: tuple[Mem, ...] = ()
    self.viz = self.debug = False; self._debug_meta: dict[int, tuple[str, str]] = {}

  @classmethod
  def capture(cls, fn: Callable[..., Any], *args: Any, grid: Grid | None = None, stage: str = "select", **kwargs: Any) -> Queue:
    from tinybh.runtime.buffer import Buffer
    target = fn.fn if isinstance(fn, jit) else getattr(fn, "__wrapped__", fn)
    buf_args = tuple(a for a in (*args, *kwargs.values()) if isinstance(a, Buffer))
    q = cls(grid=grid, stage=stage)
    q._offline = any(b.mem is None for b in buf_args) or (grid is not None and not any(b.mem is not None for b in buf_args))
    q._inputs = buf_args
    q._result = q._with_capture(lambda: target(*args, **kwargs))
    return q

  @property
  def launches(self) -> list[tuple[str, Any]]: return [(op.name, op.payload[0]) for op in self.ops if op.kind == "exec"]
  @property
  def stamps(self) -> list[tuple[str, Card, int]]: return [(op.name, c, q) for op, c, q in self._stamps if op.timed]

  def precision(self):
    from tinybh.verify.precision import analyze
    return analyze(self)

  def cycles(self, params: dict[str, int] | None = None) -> float:
    cache, total = {}, 0.0
    for op in self.ops:
      if op.kind != "exec": continue
      p0 = op.payload[0]
      if (kp := self._kernels.get(p0.pid) if hasattr(p0, "pid") else p0) is None:
        raise ValueError(f"cannot predict cycles for raw program {op.name!r}")
      if (key := id(kp)) not in cache: cache[key] = float(kp.cycles(params=params))
      total += cache[key]
    return total

  def _ref(self, *items):
    for m in items:
      if isinstance(m, Mem): m.check(); self._refs[id(m.root)] = m.root

  def _exec_offline(self, kp: Any, reads: Sequence[Any], writes: Sequence[Any], *, timed: bool = False):
    self._offline = True; self._kernels[id(kp)] = kp
    rs, ws = tuple(reads), tuple(writes)
    self.ops.append(_Op("exec", None, timed, kp.name, (kp, rs, ws), rs, ws, rs, ws))

  def _with_capture(self, fn):
    tok = _capture.set(self)
    try: return fn()
    finally: _capture.reset(tok)

  def exec(self, card: Card, prog: Program, args: bytes | Sequence[Mem | int | Param] = b"", *,
           reads: Sequence[Mem] = (), writes: Sequence[Mem] = (), timed: bool = False, name: str = "", _kernel: Any = None,
           buf_reads: Sequence[Any] = (), buf_writes: Sequence[Any] = ()) -> None:
    self._ref(*reads, *writes, *args)
    r_mems, w_mems = (tuple(m for m in args if isinstance(m, Mem)),) * 2 if not reads and not writes and not isinstance(args, (bytes, bytearray)) else (tuple(reads), tuple(writes))
    if _kernel is not None: self._kernels[prog.pid] = _kernel
    self.ops.append(_Op("exec", card, timed, name or prog.name or "exec", (prog, args), r_mems, w_mems, tuple(buf_reads), tuple(buf_writes)))

  def cpu_call(self, card: Card, op_id: int, args: bytes | Sequence[Any] = b"", *, res_addr: int | Mem | Param = 0,
               flags: int = 0, reads: Sequence[Mem] = (), writes: Sequence[Mem] = (), timed: bool = False, name: str = "x280_call") -> None:
    raw = isinstance(args, (bytes, bytearray, memoryview))
    self._ref(*reads, *writes, res_addr, *(() if raw else args))
    self.ops.append(_Op("cpu_call", card, timed, name, (op_id, bytes(args) if raw else tuple(args), res_addr, flags), tuple(reads), tuple(writes)))

  def copy(self, dst: Any, src: Any, *, nbytes: int | None = None, via: str | None = None, max_links: int | None = None,
           timed: bool = False, name: str = "") -> None:
    from tinybh.runtime.buffer import Buffer
    dst_buf, src_buf = (dst if isinstance(dst, Buffer) else None), (src if isinstance(src, Buffer) else None)
    dst_m, src_m = (dst_buf.mem if dst_buf is not None else dst), (src_buf.mem if src_buf is not None else src)
    if dst_buf is not None and src_buf is not None and (dst_m is None or src_m is None):
      self._offline = True
      nb = min(src_buf.nbytes, dst_buf.nbytes) if nbytes is None else nbytes
      self.ops.append(_Op("copy_local", None, timed, name or "copy_local", (dst_buf, src_buf, nb), (src_buf,), (dst_buf,), (src_buf,), (dst_buf,)))
      return
    if not isinstance(dst_m, Mem) or not isinstance(src_m, Mem): raise TypeError("copy requires device/host Mem allocations")
    if dst_m.space == "l1" or src_m.space == "l1": raise ValueError("use shard_l1 for worker L1 uploads")
    self._ref(dst_m, src_m)
    nb = min(src_m.nbytes, dst_m.nbytes) if nbytes is None else nbytes
    if not 0 < nb <= min(src_m.nbytes, dst_m.nbytes): raise ValueError("copy exceeds allocation")
    br, bw = ((src_buf,) if src_buf is not None else ()), ((dst_buf,) if dst_buf is not None else ())
    if dst_m.card is src_m.card:
      self.ops.append(_Op("copy_local", dst_m.card, timed, name or "copy_local", (dst_m, src_m, nb), (src_m,), (dst_m,), br, bw))
      return
    mode, info = (self.cluster or ensure_cluster((src_m.card, dst_m.card))).transport(src_m.card, dst_m.card, via=via)
    if mode == "eth":
      links: list[tuple[int, int]] = info[:max_links] if max_links else info  # type: ignore[index]
      kind, s_tag, r_tag = "link", name or f"eth_send({len(links)}x)", name or f"eth_recv({len(links)}x)"
      s_arg, r_arg = [64 + abi.ETH_X[a] for a, _ in links], [64 + abi.ETH_X[b] for _, b in links]
    else: kind, s_tag, r_tag, s_arg, r_arg = "ring", name or "pcie_ring_send", name or "pcie_ring_recv", info, info
    self.ops += [_Op(kind, src_m.card, timed, s_tag, (True, src_m, nb, s_arg), (src_m,), (), br, ()),
                 _Op(kind, dst_m.card, timed, r_tag, (False, dst_m, nb, r_arg), (), (dst_m,), (), bw)]

  def compile(self, *, _inputs: Any = None) -> Queue:
    """Encode all recorded ops into one replayable command stream per card in-place and return `self`."""
    if self._offline: raise ValueError("cannot compile a Queue with symbolic (no-device) buffers")
    mem_slots, root_slots = _inputs or ({}, {})
    patchable = lambda m: Param(hit[0], "Q", m.addr - hit[1]) if (hit := mem_slots.get(id(m)) or root_slots.get(id(m.root))) else m
    to_addr = lambda x: (p if isinstance(p := patchable(x), Param) else p.addr) if isinstance(x, Mem) else x
    self.cards = list(dict.fromkeys(op.card for op in self.ops))
    has_exec = {op.card for op in self.ops if op.kind == "exec"}
    exchanges = collections.defaultdict(list)
    for op in self.ops:
      if op.kind == "exec" and (prog := op.payload[0]).flags & abi.PROG_EXCHANGE: exchanges[op.card].append((prog.cores, *prog.exchange))
    if exchanges and len(self.cards) > 1 and any(c.exchange_peer is None for c in self.cards): ensure_cluster(self.cards)
    self.peers = {c: c.exchange_peer for c in exchanges}
    for c, peer in self.peers.items():
      if peer is None or self.peers.get(peer) is not c or exchanges.get(peer) != exchanges[c]:
        raise ValueError("LINK needs a matched pair of cards with identical worker counts, transfer sizes and rounds")
    self.programs, self.streams = {}, {c: _Stream(c) for c in self.cards}
    self.viz, self.debug, self._debug_meta = bool(VIZ.value), bool(DEBUG.value), {}
    want_all = self.viz or self.debug
    timed_cnt = collections.Counter(op.card for op in self.ops if op.timed or want_all)
    self.slots = {c: c.alloc_host(16 * timed_cnt[c]) for c in self.cards if timed_cnt[c]}
    self._stamps, slot_pos, fitted = [], dict.fromkeys(self.cards, 0), {}
    for op in self.ops:
      c, q, want_ts = op.card, self.streams[op.card], (op.timed or want_all)
      if want_ts:
        sl, off = self.slots[c], slot_pos[c]; slot_pos[c] += 16
        self._stamps.append((op, c, off // 8))
        q.pkt("IIQI", abi.PKT_TIMESTAMP, 0, sl.addr + off, 0)
      if op.kind == "exec":
        prog, args = op.payload
        if (kernel := self._kernels.get(prog.pid)) is not None:
          if (key := (prog.pid, limit := min(c.l1_limits[:kernel.cores]))) not in fitted: fitted[key] = kernel.fit_l1(limit)
          prog = (kernel := fitted[key]).binary
          self._kernels[prog.pid] = kernel
        pargs = [patchable(a) if isinstance(a, Mem) else a for a in args] if isinstance(args, (list, tuple)) else args
        q.add_exec(prog, pargs, self.programs)
      elif op.kind == "cpu_call":
        op_id, args, res_addr, flags = op.payload
        pargs = [patchable(a) if isinstance(a, Mem) else a for a in args] if isinstance(args, (list, tuple)) else args
        q.add_cpu_call(op_id, pargs, to_addr(res_addr), flags)
      else:
        payload = tuple(to_addr(x) for x in op.payload)
        if op.kind == "copy_local" and c not in has_exec and c._fast_dma_ok():
          d, s, nb = payload
          if nb >= 256 * 1024 and (nb & 16383) == 0 and isinstance(d, int) and isinstance(s, int) and (d >> 62) != 1 and (s >> 62) != 1 and (d & 63) == 0 and (s & 63) == 0:
            q.add_exec(c._get_fast_dma_prog(), struct.pack("<QQI", d, s, nb // 16384), self.programs)
          else: q.add_copy_local(*payload)
        elif op.kind == "ring": q.add_ring(*payload, self.programs)
        elif op.kind == "link": q.add_link(*payload)
        else: q.add_copy_local(*payload)
      if want_ts: q.pkt("IIQI", abi.PKT_TIMESTAMP, 0, self.slots[c].addr + off + 8, 0)
    self.rings = list(dict.fromkeys(r for q in self.streams.values() for r in q.ring_pos))
    for q in self.streams.values(): q.finish()
    self.refs = tuple({id(r): r for m in self._refs.values() if id(r := m.root) not in root_slots}.values())
    self._compiled = True
    if self.viz and self._kernels:
      from tinybh.tools.viz import record_graph_precision
      record_graph_precision(self)
    return self

  def run(self, patches: dict[str, Any] | None = None, *, wait: bool = True) -> None:
    if not self._compiled: self.compile()
    if any(c.exchange_peer is not peer for c, peer in self.peers.items()): raise ValueError("LINK peer changed since compilation")
    if any(m._freed for m in self.refs): raise ValueError("graph replay references freed device memory")
    for r in self.rings:
      for c in r.cards: c.sync()
      r.reset()
    for c, q in self.streams.items():
      if any(q.l1_ends): c.check_l1(q.l1_ends, "graph replay")
      q.patch(patches)
    oob_profs = None
    if self.viz:
      from tinybh.tools.viz import trace_queue_start
      oob_profs = trace_queue_start(self)
    for c, q in self.streams.items():
      assert q.mv is not None
      c.submit(q.mem.addr if q.mem else 0, q.mv)
    for c in self.cards: c.sync()
    if self.viz or self.debug:
      from tinybh.tools.viz import trace_queue_finish
      trace_queue_finish(self, oob_profs or {})

  def timings_us(self) -> list[tuple[str, float]]:
    for c in self.cards: c.sync()
    return [(n, (int(mv[q + 1]) - int(mv[q])) / abi.WALL_CLOCK_HZ) for n, c, q in self.stamps
            if (h := self.slots[c].host) is not None and (mv := h.view(fmt="Q").mv) is not None]

CompiledQueue = Queue
