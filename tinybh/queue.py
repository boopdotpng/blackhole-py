"""Standalone Blackhole command queue & replayable graph compiler.

Zero dependency on tinybh.ir or tinygrad: builds 64-byte CP/DMA command buffers once, resolves cross-queue
dependencies, routes multi-card copies over multi-link Ethernet, direct PCIe P2P, or autonomous zero-CPU
shared pinned host rings (for heterogeneous P150 + P100A setups), and replays with O(patches) host overhead."""
from __future__ import annotations
import collections, hashlib, struct
from dataclasses import dataclass, field
from typing import Any, Sequence
from tinybh.card import (ARG_BYTES, Card, Cluster, EthLink, LINK_ASYNC, MAX_COPY, Mem, PKT_COPY, PKT_EXEC, PKT_LINK,
                         PKT_SIGNAL, PKT_SIZE, PKT_TIMESTAMP, PKT_WAIT, STAGE_CHUNK, STAGE_SLOTS, SharedRing, WALL_CLOCK_HZ)
from tinybh.hw.program import PROG_EXCHANGE, PROG_HDR_BYTES, PROG_SLOT_BYTES
from tinybh.helpers import round_up

@dataclass(frozen=True)
class Program:
  """Compiled position-independent Blackhole kernel binary (64-byte header + RV32/Tensix image)."""
  image: bytes
  name: str = ""
  entries: tuple[int, int, int, int, int] = field(init=False)
  ctrl: int = field(init=False)
  cores: int = field(init=False)
  flags: int = field(init=False)
  exchange: tuple[int, int] = field(init=False)  # (bytes_per_worker, rounds)
  l1_end: int = field(init=False)
  pid: int = field(init=False)

  def __post_init__(self):
    if not PROG_HDR_BYTES <= len(self.image) <= PROG_SLOT_BYTES: raise ValueError(f"invalid TT program size {len(self.image)}")
    e0, e1, e2, e3, e4, ctrl, cores, flags, ex_sz, ex_r, l1_end = struct.unpack_from("<11I", self.image, 0)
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
    self.max_l1_end, self.max_l1_name = 0, ""
    self.timeline = self.pkt("IIQQ", PKT_WAIT, 0, card.timeline.addr, 0) + 16
    self.signal:int|None = None

  def pkt(self, fmt:str, *words:int, size:int=PKT_SIZE) -> int:
    off = len(self.blob)
    self.blob += struct.pack("<" + fmt, *words).ljust(round_up(size, PKT_SIZE), b"\0")
    return off

  def add_exec(self, prog:Program, args:bytes|Sequence[Mem|int|Param], programs:dict[tuple[Card, int], Mem]):
    if prog.l1_end > self.max_l1_end: self.max_l1_end, self.max_l1_name = prog.l1_end, prog.name
    if prog.l1_end: self.card.check_l1(prog.l1_end, prog.name)
    if prog.cores > len(self.card.workers): raise ValueError(f"{prog.name} needs {prog.cores} cores, {self.card.name} has {len(self.card.workers)}")
    if (key := (self.card, prog.pid)) not in programs:
      lib = self.card.alloc_host(len(prog.image))
      lib.host[:] = prog.image
      programs[key] = lib
    lib = programs[key]
    arg_bytes, rel_patches = _pack_args(args)
    if len(arg_bytes) > ARG_BYTES: raise ValueError(f"{prog.name} kernargs {len(arg_bytes)} B > {ARG_BYTES} B")
    if len(arg_bytes) <= self.card.inline_args:
      start = self.pkt("IIQIQ", PKT_EXEC, len(arg_bytes), lib.addr, len(prog.image), prog.pid, size=32 + len(arg_bytes)) + 32
      self.blob[start:start + len(arg_bytes)] = arg_bytes
      for off, name, fmt, aoff in rel_patches: self.patches.append((start + off, name, fmt, aoff))
    else:
      ptr = self.pkt("IIQIQQI", PKT_EXEC, 0, lib.addr, len(prog.image), prog.pid, 0, len(arg_bytes)) + 28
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
  def __init__(self, ops:list[_Op], cluster:Cluster|None):
    self.ops = ops
    self.cards = list(dict.fromkeys(op.card for op in ops))
    self.programs:dict[tuple[Card, int], Mem] = {}
    self.rings:list[SharedRing] = []
    keys = [(op.card, op.queue) for op in ops]
    self.streams:dict[tuple[Card, str], _Stream] = {k: _Stream(k[0]) for k in dict.fromkeys(keys)}
    self.last:dict[Card, int] = dict.fromkeys(self.cards, 0)
    # Per-card sync slots (32 B: compute signal + copy signal) + optional 16 B timestamp pairs per timed op
    timed_cnt = collections.Counter(op.card for op in ops if op.timed)
    self.slots = {c: c.alloc_host(32 + 16 * timed_cnt[c]) for c in self.cards}
    self.stamps:list[tuple[str, Card, int]] = []  # (name, card, qword_index_of_start)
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
      if op.timed:
        off = slot_pos[c]
        slot_pos[c] += 16
        self.stamps.append((op.name, c, off // 8))
        q.pkt("IIQQ", PKT_TIMESTAMP, 0, sl.addr + off, 0)
      if op.kind == "exec": q.add_exec(*op.payload, self.programs)
      elif op.kind == "copy_local": q.add_copy_local(*op.payload)
      elif op.kind == "copy_host": q.add_copy_host(*op.payload)
      elif op.kind == "link": q.add_link(*op.payload)
      elif op.kind == "ring":
        ring = op.payload[3]
        if ring not in self.rings: self.rings.append(ring)
        q.add_ring(*op.payload)
      if op.timed:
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
    for c in self.cards:
      c.wait_signal(c.tl, self.last[c], 0)
      self.slots[c].host[:32] = bytes(32)
    for r in self.rings: r.reset()
    for (c, qname), q in self.streams.items():
      if qname == "compute" and q.max_l1_end: c.check_l1(q.max_l1_end, q.max_l1_name)
    for (c, _), q in self.streams.items(): q.patch(int(c.tl[1]), patches)
    for (c, qname), q in self.streams.items():
      (c.compute if qname == "compute" else c.copy_q).submit(q.mem.addr, q.pkt_bytes)
    for c in self.cards:
      nxt = int(c.tl[1]) + 1
      self.last[c] = c.tl[1] = nxt
    for q in self.streams.values():
      if q.feeds: q.feed()
    if wait:
      for c in self.cards: c.sync()

  def timings_us(self) -> list[tuple[str, float]]:
    for c in self.cards: c.sync()
    out = []
    for name, c, qidx in self.stamps:
      mv = self.slots[c].host.view(fmt="Q").mv
      out.append((name, (int(mv[qidx + 1]) - int(mv[qidx])) / WALL_CLOCK_HZ))
    return out

class CommandGraph:
  """Direct builder for Blackhole compute & heterogeneous multi-device copy graphs."""
  def __init__(self, cluster:Cluster|None=None):
    self.cluster = cluster
    self.ops:list[_Op] = []

  def exec(self, card:Card, prog:Program, args:bytes|Sequence[Mem|int|Param]=b"", *,
           reads:Sequence[Mem]=(), writes:Sequence[Mem]=(), timed:bool=False, name:str=""):
    if not reads and not writes and not isinstance(args, (bytes, bytearray)):
      mems = tuple(_span(m) for m in args if isinstance(m, Mem))
      r_spans, w_spans = mems, mems
    else:
      r_spans, w_spans = tuple(_span(m) for m in reads), tuple(_span(m) for m in writes)
    self.ops.append(_Op("exec", card, "compute", timed, name or prog.name or "exec", (prog, args), r_spans, w_spans))

  def copy(self, dst:Mem|memoryview|bytearray, src:Mem|memoryview|bytearray, *,
           nbytes:int|None=None, via:str|None=None, max_links:int|None=None, timed:bool=False, name:str=""):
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

  def compile(self) -> CompiledGraph: return CompiledGraph(self.ops, self.cluster)
