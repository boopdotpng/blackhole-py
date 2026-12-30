"""Emission: from five scheduled streams to RV32 and Tensix code."""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from math import prod
from tinybh.asm import S0, ZERO, Reg, RInst, RV32Builder, assemble_rv32
from tinybh.autogen import cfg, tensix as tt
from tinygrad.dtype import dtypes
from tinybh.runtime import abi
from .dsl import _core_envs, _core_only
from .ir import MATH, PACK, UNPACK, Barrier, Base, Gather, Multicast, RemoteRead, Send, Store, TX, load_refs, opener_of, val
from .lower import ACCUMULATING, InstPlan, MatrixPlan, PackPlan, SfpuPlan, Step, UnpackPlan, WidenPlan, ZeroAccPlan

W, S, O = tt.Wait, tt.Stall, tt.TensixOp
ENGINES = int(W.UNPACK0 | W.UNPACK1 | W.MATH | W.SFPU | W.PACK0)

def validate(word):
  if not isinstance(word, tt.Tensix) or (cls := tt.TENSIX.get((w := int(word)) >> 24)) is None or (w & ~cls._valid_mask & 0xFFFFFFFF):
    raise ValueError(f"invalid TX {word!r}")
  if error := word.check_hw(): raise ValueError(error)
  if word.sem_mask & ~255: raise ValueError("semaphore index out of range")

def check_words(words):
  prev, busy = None, 0
  for w in words:
    validate(w)
    if w.is_sfpu:
      if prev is not None and tt.needs_sfp_nop(prev, w): raise ValueError(f"missing SFPNOP before {w}")
      prev, busy = w, busy | W.SFPU
      continue
    if w.op is O.STALLWAIT and (int(w.stall) & S.SYNC):
      busy &= ~int(w.wait)
      if int(w.wait) & W.SFPU: prev = None
    if w.op is O.SEMPOST and busy: raise ValueError("SEMPOST before completion")
    busy |= int(w.unit) & ENGINES

def emit_cfg_word(space: cfg.Space, word: int, mask: int, bits: int) -> list[tt.Tensix]:
  if space is cfg.T: return [tt.SETC16(word=word, value=bits)]
  return [rmw(word=word, mask=m, data=(bits >> (byte * 8)) & m) for byte, rmw in enumerate(cfg.RMW_OPS) if (m := mask >> (byte * 8) & 255)]

class Scoreboard:
  def __init__(self, role: int, write):
    self.role, self.write, self.busy, self.prev, self.known = role, write, 0, None, {}

  def stall(self, stall, wait: int):
    if wait: self.write(tt.STALLWAIT(stall=stall, wait=wait))

  def drain(self, wait: int):
    if w := self.busy & wait:
      self.stall(S.THREAD, w); self.busy &= ~w
      if w & W.SFPU: self.prev = None

  def boundary(self, forget=None):
    self.stall(S.THREAD, self.busy)
    if self.prev is not None and (self.prev.sfpu_post_nop or self.prev.lreg_late_writes): self.write(tt.SFPNOP())
    self.busy, self.prev = 0, None
    if forget is None: self.known = {}
    else: self.forget(forget)

  def forget(self, fields):
    for f in fields: self.known.pop(f, None); self.known.pop((f.space, f.word), None)

  def prepare_sfpu(self, w):
    if self.prev is not None and tt.needs_sfp_nop(self.prev, w): self.write(tt.SFPNOP())
    if self.busy & W.MATH: self.drain(self.busy)
    self.prev, self.busy = w, self.busy | W.SFPU

  def tx(self, *words):
    for w in words:
      if (unit := int(w.unit)) == W.SFPU: self.prepare_sfpu(w); self.write(w); continue
      if (unit & W.MATH and self.busy & W.SFPU) or (w.op is O.SETRWC and self.busy & W.SFPU):
        self.drain(self.busy if unit & W.MATH else W.SFPU)
      if w.op is O.SEMPOST: self.stall(S.SYNC, self.busy)
      self.write(w)
      if w.op is O.STALLWAIT and w.stall == S.THREAD:
        self.busy &= ~int(w.wait)
        if int(w.wait) & W.SFPU: self.prev = None
      self.busy |= unit & ENGINES

  def matches(self, f, v):
    if f.volatile: return False
    if f.space is cfg.T:
      word = self.known.get((f.space, f.word))
      return word is not None and word & f.mask == v << f.shift
    return self.known.get(f) == v

  def configure(self, *settings):
    changes, wait = {}, 0
    for f, v in settings:
      if f.space is cfg.C and f.owner not in (-1, self.role - 2): raise ValueError(f"wrong owner for {f.name}")
      key, old, bits = (f.space, f.word), self.known.get((f.space, f.word), 0), v << f.shift
      if self.matches(f, v): continue
      self.known[f], self.known[key], changes[key], wait = v, (old & ~f.mask) | bits, changes.get(key, 0) | f.mask, wait | f.reader
    self.stall(S.CFG, self.busy & wait)
    for (space, word), mask in changes.items():
      for w in emit_cfg_word(space, word, mask, self.known[space, word]): self.write(w)

def _depends(v, index) -> bool: return v is index or any(_depends(s, index) for s in v.src)
_IMM_OPS = {"add": "addi", "and": "andi", "or": "ori", "xor": "xori", "slt": "slti"}

class Emitter(RV32Builder):
  def __init__(self, p, role: int, credit_slots: dict[int | str, int], trips: dict[int, int]):
    super().__init__()
    self.role, self.audit, self.dma_dirty = role, ([] if role >= UNPACK else None), False
    self.score, self.credit_slots, self.p, self.trips = Scoreboard(role, self.word), credit_slots, p, trips
    self.args = {x.id: 8 * i for i, x in enumerate(p.inputs + p.outputs)}
    self.args.update({i: self.args[s.output] for i, s in p.placement.items() if s.output is not None})
    base = 8 * (len(p.inputs) + len(p.outputs))
    self.param_offs = {i: base + 4 * i for i in range(len(p.params))}
    self.mutable = {x.id for x in p.scratch} | {p.inputs[i].id for _, i in p.updates if p.inputs[i].space == "L1"}
    self.indices, self.scalar_stack, self.replay_body, self.mop_cfg = {}, [{}], None, None
    self.resident_bodies, self.stepped, self.hoisted, self.math_loops = {}, {}, set(), {}
    self.branches = {o.id for o in p.ops if o.kind == "IF"}

  def word(self, w: tt.Tensix) -> None:
    if self.audit is None: validate(w)
    else: self.audit.append(w)
    self.words(tt.inline(int(w)))

  def _transfer(self, ptr, offset, local, size: int, *, flag: int = 0, val: Reg | int = 0, rect: Reg = ZERO, rows: int = 1, pitch: int = 0):
    if rows <= 1 or pitch == size: rows, pitch, size = 1, 0, size * max(rows, 1)
    self.fw.dma(ptr, offset, local, size, flag, val, rect, rows, pitch)
    self.dma_dirty = True

  def _wait_addr(self, addr: int, target: Reg | int = 1):
    if self.role < UNPACK: self.fw.wait(addr, target)
    else: self._spin(addr, target)

  def _spin(self, addr: int, target: Reg | int):
    # Only for TRISCs or an already drained DMA queue: no firmware polling here.
    top, tgt = self.label(), self.li(target) if isinstance(target, int) else target
    self.lbl(top); self.fence()
    self.br("blt", self.ld(ZERO, addr), tgt, top)
    self.fence()

  def assemble(self) -> tuple[bytes, list[RInst]]:
    if self.audit is not None: check_words(self.audit)
    return assemble_rv32(self.insts, gp_base=abi.KERNEL_CTRL + 0x800, tp_base=cfg.INSTRN_BUF)

  def finish_tensix(self, off: int = 4) -> None:
    self.score.boundary(forget=())
    pc = self.li(cfg.PC_BUF)
    self.st(pc, ZERO, off)
    self.op("andi", self.ld(pc, off), imm=0)

  def _prepare_replay(self, kind: str, body: tuple, n: int, passes: int = 1):
    match kind:
      case "pack": record, cfg_words = (), tt.mop_cfg_t1(1, n, body[0], l0_last=body[-1], l1_last=body[-1])
      case "widen": record, cfg_words = (), tt.mop_cfg_t1(n, len(body) - 1, body[0], l0_last=body[-2], l1_last=body[-2], ends=(body[-1],))
      case "mma":
        width = len(body) // passes
        record = body[:width - 1]
        cfg_words = tt.mop_cfg_t1(n, passes, tt.replay_exec(len(record)) if record else body[0], loop1=body[width - 1] if record else None, l0_last=body[-1], l1_last=body[-1])
      case _ if len(body) > tt.REPLAY_LEN + 1: record, cfg_words = body[:tt.REPLAY_LEN], self.mop_cfg
      case _ if len(body) == 1:
        last = body[0].replace(addr_mod=2)
        record, cfg_words = (), tt.mop_cfg_t1(passes, n, body[0], l0_last=last, l1_last=last)
      case _ if passes > 1: record, cfg_words = body, tt.mop_cfg_t1(passes, n, tt.replay_exec(len(body)), ends=(tt.SETRWC(mask=4),))
      case _: record, cfg_words = body[:-1], tt.mop_cfg_t1(n, 1, body[-1], start=tt.replay_exec(len(body) - 1))
    rec_key = tuple(map(int, record)) if record else self.replay_body
    if self.replay_body == rec_key and self.mop_cfg == cfg_words: return
    check_words(body); self.finish_tensix(8); self.fence()
    if self.replay_body != rec_key:
      self.words(0x13)
      for w in tt.replay_record(record): self.words(tt.inline(int(w)), 0x13)
      self.replay_body = rec_key
    if cfg_words is not None and self.mop_cfg != cfg_words:
      base = self.li(cfg.MOP_CFG)
      for i, w in enumerate(cfg_words): self.st(base, self.li(w), 4 * i)
      self.fence()
      self.mop_cfg = cfg_words

  def _run_mop(self, spec: tuple[str, tuple, int, int], busy: int, drain: int = 0):
    _, body, n, passes = spec
    self._prepare_replay(*spec)
    if drain == W.SFPU and self.score.busy & W.SFPU: self.score.boundary(forget=())
    elif drain: self.score.drain(drain)
    if busy == W.SFPU and len(body) > tt.REPLAY_LEN + 1:
      with self.countdown(n):
        self.word(tt.replay_exec(tt.REPLAY_LEN))
        for w in body[tt.REPLAY_LEN:]: self.word(w)
    else: self.word(tt.MOP(template=1))
    self.score.busy |= busy
    if busy == W.SFPU and passes == 1: self.score.tx(tt.SETRWC(mask=4))

  def bump(self, off: int, base: Reg = ZERO) -> tuple[Reg, Reg]:
    old = self.ld(base, off)
    new = self.op("addi", old, imm=1)
    self.st(base, new, off)
    return old, new

  def sequence(self, o, flag):
    # Each site owns a counter. In a single enclosing range its visit number is the loop index.
    if len(o.scope) == 1 and o.scope[0] in self.indices:
      i = self.indices[o.scope[0]]
      return i, self.op("addi", i, imm=1)
    return self.bump(flag + 8)

  @contextmanager
  def countdown(self, n: int, step: int = 1):
    cnt, top = self.vreg(), self.label()
    self.emit(RInst("li", cnt, imm=n)); self.lbl(top)
    yield
    self.emit(RInst("addi", cnt, cnt, imm=-step)); self.br("blt", ZERO, cnt, top)

  def run(self, stream):
    if self.role == MATH and any(isinstance(o.arg, InstPlan) for o in stream): self.score.configure(cfg.THREAD.dst_offset(0))
    for o in stream:
      if self.signals(o) and o.arg.via == "sem":
        for _ in range(o.arg.credits): self.score.tx(tt.SEMPOST(sems=1 << o.arg.slot))
    self.stream = stream
    self.ends = {o.arg.opener: idx for idx, o in enumerate(stream) if o.kind == "END"}
    self.elses = {o.arg.opener: idx for idx, o in enumerate(stream) if o.kind == "ELSE"}
    self.staged = {o.scope[-1] for o in stream if o.kind == "SFPU" and self.p.placement[o.dst[0].id].depth == 2}
    self.forwarded = {o.src[0].id for o in stream if o.kind == "DMA" and o.arg == "write"}
    self.l1_written = {o.dst[0].id for o in stream if o.kind == "DMA" and (o.arg == "l1_copy" or isinstance(o.arg, Multicast)) and o.dst}
    for idx, op in enumerate(stream):
      if op.kind == "RANGE" and (trips := self._mop_trips(op, stream[idx + 1:self.ends[op.id]])) is not None:
        self.math_loops[stream[idx + 1].id] = trips
    self.block(0, len(stream))
    if stream and self.role < UNPACK: self._drain_dma()
    return self.assemble()

  def _fused_post(self, o, idx: int):
    nxt = self.stream[idx + 1] if idx + 1 < len(self.stream) else None
    if (o.dst[0].id not in self.forwarded and nxt is not None and self.signals(nxt) and nxt.scope == o.scope
        and nxt.arg.via == "counter" and not nxt.arg.credits):
      return nxt.arg
    return None

  def block(self, lo: int, hi: int):
    idx = lo
    while idx < hi:
      o = self.stream[idx]
      match o.kind:
        case "RANGE" | "IF": self.region(o, idx + 1, self.ends[o.id]); idx = self.ends[o.id]
        case "SYNC": self.channel(o)
        case "SCALAR" if isinstance(o.arg, Step):
          values = [self.scalar(x) for x in o.arg.values]
          regs = [self.indices[o.arg.opener, i] for i in range(len(values))]
          values = [self.op("mv", v) if v in regs[:i] else v for i, v in enumerate(values)]
          for reg, value in zip(regs, values):
            if reg != value: self.emit(RInst("mv", reg, value))
        case "SCALAR" if isinstance(o.arg, Store):
          self._drain_dma(); addr, offset = self.word_addr(o.dst[0], o.arg.index)
          self.st(addr, self.scalar(o.arg.value), offset); self.fence()
        case "DMA" | "COMM" if o.kind == "DMA" or isinstance(o.arg, RemoteRead):
          if o.kind == "DMA" and o.arg in ("l1_copy", "write") and o.src[0].id in self.l1_written: self._drain_dma()
          post = self._fused_post(o, idx)
          if o.kind == "DMA" and o.arg == "l1_copy":
            if post is not None and self.forwarded: self._drain_dma()
            args = (post.slot, self.sequence(o, post.slot)[1]) if post else ()
            self.fw.send(self.ld(ZERO, abi.CORE_NOC), self.address(o.dst[0]), self.address(o.src[0]), o.src[0].nbytes, *args)
            self.dma_dirty = True
          elif o.kind == "DMA": emit_dma(self, o, post=post)
          else:
            ptr, flag = self.credit_slots["pull"], (post.slot if post else 0)
            self.st(ZERO, self.address(o.src[0]), ptr)
            niu = _peer_noc(self.p, o.arg.peer_xy, val(1), read=True)
            self.st(ZERO, self.scalar(o.arg.peer | (1 << 30) | (niu << 24)), ptr + 4)
            self._transfer(self.li(ptr), ZERO, self.address(o.dst[0]), o.src[0].nbytes, flag=flag, val=self.sequence(o, flag)[1] if flag else ZERO)
          if post is not None: idx += 1
        case "COMM" if isinstance(o.arg, Barrier):
          self._drain_dma(); flag = self.credit_slots[o.id]
          _fanin_bcast(self, o.arg, flag, self.sequence(o, flag)[1])
        case "COMM": emit_collective(self, o)
        case _ if isinstance(o.arg, InstPlan): self.emit_plan(o)
        case _: raise ValueError(f"unhandled {o.kind}")
      idx += 1

  def region(self, o, lo: int, hi: int):
    r, body, is_loop = o.arg, self.stream[lo:hi], o.kind == "RANGE"
    if is_loop and r.test is None and not r.scalars and self._map_loop(o, body): return
    optional = is_loop and r.optional
    if optional or not is_loop: self.score.boundary(forget=())
    start, end = self.label(), self.label()
    if is_loop:
      n = self.scalar(r.bound)
      # Physical routes and group membership often depend only on core coordinates.
      for b in body:
        if b.kind not in ("COMM", "DMA"): continue
        match b.arg:
          case Send() as g: topology = (g.peer, g.from_peer | (1 << 24), g.send_pred, g.recv_pred)
          case Gather() as g: topology = (g.root, g.is_root, g.pred, g.at * b.src[0].nbytes)
          case Multicast() | Barrier() as g: topology = (g.leader, g.target, g.rect, g.peers)
          case RemoteRead() as g: topology = (g.peer,)
          case _: continue
        for v in topology:
          if v.op != "const" and _core_only(v): self.scalar(v)
    for slot, x in enumerate(r.scalars): self.indices[r.opener, slot] = self.op("mv", self.scalar(x))
    if not is_loop: self._branch_false(r.bound, end)
    elif optional: self.br("beq", n, ZERO, end)
    hoist, forget, seen = self._config_split(body, is_loop)
    if hoist: self.score.configure(*hoist)
    if is_loop and self.role == PACK:
      def inv(v): return (v.arg in self.indices) if v.op == "index" else (v.op not in ("state", "result", "load_l1") and all(map(inv, v.src)))
      packs = [b for b in body if isinstance(b.arg, PackPlan)]
      if packs and packs[0].id not in self.hoisted and (pred := packs[0].arg.accumulate) is not None and pred.op != "const" and inv(pred) and all(b.arg.accumulate is pred for b in packs):
        self._l1_acc(pred); self.hoisted.update(b.id for b in packs)
    if is_loop and self.role == MATH:
      lanes = [b for b in body if isinstance(b.arg, InstPlan) and b.arg.uses_sfpu]
      if len(lanes) == 1 and lanes[0].arg.setup and lanes[0].id not in self.hoisted:
        self.score.tx(*lanes[0].arg.setup); self.hoisted.add(lanes[0].id)
    replays = [spec for b in body if (spec := self._repeat_spec(b)) is not None] if self.role in (MATH, PACK) and body else []
    if is_loop and len(replays) == 1 and not any(b.kind == "IF" for b in body): self._prepare_replay(*replays[0])
    elif replays: self.replay_body = self.mop_cfg = None
    resident = is_loop and not r.scalars and (self._step_unpack(r, body) or self._resident_moves(body))
    drain = not is_loop or (not resident and (bool(forget) or self.score.prev is not None or self.role != MATH or any(
      (b.kind == "SYNC" and b.arg.via == "counter") or (isinstance(b.arg, InstPlan) and b.arg.uses_sfpu) for b in body)))
    if drain: self.score.boundary(forget=forget)
    if optional: forget.update(seen)
    if is_loop: i = self.indices[r.opener] = self.vreg(); self.emit(RInst("li", i, imm=0))
    self.lbl(start)
    entry_dirty, branch_dirty, bscope = self.dma_dirty, False, o.scope + (o.id,)
    async_ops = [k for k, b in enumerate(body) if b.kind == "DMA" or isinstance(b.arg, RemoteRead)]
    def _uncond_drains(k: int, b) -> bool:
      if b.scope != bscope: return False
      if (b.kind == "SCALAR" and isinstance(b.arg, Store)) or (b.kind == "COMM" and not isinstance(b.arg, RemoteRead)): return True
      if self.signals(b) and b.arg.via != "sem":
        return not (k > 0 and (body[k - 1].kind == "DMA" or isinstance(body[k - 1].arg, RemoteRead))
                    and self._fused_post(body[k - 1], lo + k - 1) is b.arg)
      return False
    if is_loop and r.bound.vmax > 1 and async_ops and not any(_uncond_drains(k, b) for k, b in enumerate(body) if k > async_ops[-1]):
      self.dma_dirty = True
    restore_dst, split = o.id in self.staged, self.elses.get(o.id, hi)
    with self.scoped_scalars():
      if r.test is not None: self._branch_false(r.test, end)
      self.block(lo, split)
    if split != hi:
      if drain: self.score.boundary(forget=forget)
      if replays: self.replay_body = self.mop_cfg = None
      branch_dirty, self.dma_dirty, skipped, end = self.dma_dirty, entry_dirty, end, self.label()
      self.j(end); self.lbl(skipped)
      if restore_dst: self.score.configure(cfg.THREAD.dst_offset(0))
      with self.scoped_scalars(): self.block(split + 1, hi)
    self.score.boundary(forget=forget) if drain else self.score.forget(forget)
    if replays and (not is_loop or optional): self.replay_body = self.mop_cfg = None
    self.dma_dirty = self.dma_dirty or branch_dirty or (entry_dirty and r.optional)
    if is_loop:
      del self.indices[r.opener]
      if r.bound.vmax > 1: self.emit(RInst("addi", i, i, imm=1)); self.br("blt", i, n, start)
    self.lbl(end)
    if restore_dst: self.score.configure(cfg.THREAD.dst_offset(0))

  def _config_split(self, body, is_loop: bool):
    seen, varying = {}, set()
    if self.role >= UNPACK:
      for b in body:
        sets, dyn = self._op_cfg(b)
        varying.update(dyn)
        for w in sets:
          if w.field.volatile or (w.field in seen and seen[w.field] != w.value): varying.add(w.field)
          else: seen[w.field] = w.value
    # Branches can keep loop-hoisted values that neither arm changes.
    if not is_loop: varying.update(f for f, v in seen.items() if not self.score.matches(f, v))
    # SETC16 replaces the entire thread word, not just the field that changed.
    words = {f.word for f in varying if f.space is cfg.T}
    varying.update(f for f in seen if f.space is cfg.T and f.word in words)
    return [f(v) for f, v in seen.items() if is_loop and f not in varying], varying, seen

  def signals(self, o) -> bool: return o.kind == "SYNC" and o.arg.src == self.role

  def channel(self, o):
    c, is_sig = o.arg, self.signals(o)
    if c.via == "sem":
      mask = 1 << c.slot
      return self.score.tx(tt.SEMPOST(sems=mask)) if is_sig else self.score.tx(
        tt.SEMWAIT(stall=S.THREAD, sems=mask, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=mask))
    if is_sig: self.finish_tensix() if self.role >= UNPACK else self._drain_dma()
    _, seq = self.bump(c.slot if is_sig else c.slot + 4)
    self.fence()
    if not is_sig:
      target = seq if not c.credits else (self.op("addi", seq, imm=-c.credits) if c.credits <= 2048 else self.op("sub", seq, self.li(c.credits)))
      self._wait_addr(c.slot, target)

  def _mop_trips(self, loop, body) -> int | None:
    if loop.arg.test is not None or loop.arg.scalars or len(body) != 1 or loop.arg.bound.vmax <= 0: return None
    (b,), n = body, loop.arg.bound
    if not (isinstance(b.arg, MatrixPlan) or (isinstance(b.arg, WidenPlan) and b.arg.kind in ("widen", "widen_b")
                                              and b.dst[0].rows == 16 and len({w.word for w in b.arg.body[:-2]}) <= 1)):
      return None
    if len(b.arg.body) // (b.arg.fidelity if isinstance(b.arg, MatrixPlan) else 1) > tt.REPLAY_LEN + 1: return None
    return n.arg if n.op == "const" and n.arg <= tt.MOP_MAX else 1

  def _map_loop(self, loop, ops) -> bool:
    n = loop.arg.bound
    if len(ops) == 1 and ops[0].id in self.math_loops:
      if n.op != "const" or n.arg > tt.MOP_MAX: return False
      self.emit_plan(ops[0])
      return True
    if loop.scope or not ops or n.op != "const" or n.arg < 2: return False
    if any(not isinstance(o.arg, SfpuPlan) or len(o.src) != 1 or len(o.dst) != 1 for o in ops): return False
    if len(ops) == 1 and (n.arg > tt.MOP_MAX or self.row(ops[0].src[0]) != self.row(ops[0].dst[0])): return False
    op = ops[0]
    if (spec := self._repeat_spec(op, n.arg)) is None: return False
    stride, drain, _ = op.arg.repeat
    if len(ops) > 1:
      # Equal-sized, aligned Dst ranges are disjoint or identical. Run the
      # whole sequence per lane, including parallel copies through temporaries.
      faces = op.dst[0].faces
      if any(o.arg.setup or o.arg.repeat != (stride, 0, None) or o.arg.cfg != op.arg.cfg or
             any(v.rows != 16 or v.faces != faces or self.row(v) % (faces * 16) for v in (*o.src, *o.dst)) for o in ops):
        return False
      words = [w for o in ops for w in self._bind_body(o.arg)]
      if len(words) > tt.REPLAY_LEN: return False
      self._advance_dst(words)
      spec = ("sfpu", tuple(words), spec[2], n.arg)
    self.score.configure(*op.arg.cfg, *cfg.addr_mod_sets(7, dst_incr=stride if op.dst[0].rows == 16 else 16))
    if len(spec[1]) == 1: self.score.configure(*cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_clear=1))
    if op.id not in self.hoisted: self.score.tx(*op.arg.setup)
    if n.arg > tt.MOP_MAX:
      spec = (*spec[:3], 1)
      self._prepare_replay(*spec)
      with self.countdown(n.arg): self._run_mop(spec, W.SFPU, W.MATH)
    else: self._run_mop(spec, W.SFPU, W.MATH)
    self.score.tx(*([tt.SFPNOP()] * drain))
    return True

  def _repeat_spec(self, o, passes: int = 1) -> tuple[str, tuple, int, int] | None:
    if isinstance(o.arg, PackPlan) and not o.dst[0].row_major and o.src[0].faces == 16 and o.src[0].rows == 16:
      return ("pack", o.arg.body[6:], 64, 1)
    if o.id in self.math_loops:
      kind = "widen" if isinstance(o.arg, WidenPlan) else ("mma" if isinstance(o.arg, MatrixPlan) and o.arg.kind in ACCUMULATING else "sfpu")
      return (kind, tuple(self._bind_body(o.arg)), self.math_loops[o.id], o.arg.fidelity if isinstance(o.arg, MatrixPlan) else 1)
    if not isinstance(o.arg, SfpuPlan) or o.arg.repeat is None: return None
    x, (stride, drain, lane) = o.dst[0], o.arg.repeat
    if lane is not None or any(v.faces != x.faces for v in o.src) or (x.rows < 16 and (passes == 1 or drain)): return None
    words = len(o.arg.body) * x.faces * 16 // stride
    if (any(self.p.placement[v.id].depth == 2 for v in o.dst) and words <= 384) or (
        passes == 1 and (words < (128 if any(opener_of(k) in self.branches for k in o.scope) else 48) or len(o.arg.body) == 1)):
      return None
    step, offsets = (stride if x.rows == 16 else 16), ((0,) if x.rows == 16 else range(0, max(x.rows, 4), stride))
    if passes > 1 and len(o.arg.body) * len(offsets) > tt.REPLAY_LEN: return None
    body = [w for off in offsets for w in self._bind_body(o.arg, add_off=off)]
    self._advance_dst(body)
    return ("sfpu", tuple(body), x.faces * 16 // step, passes)

  def _step_unpack(self, r, ops) -> bool:
    if (self.role != UNPACK or r.index is None or r.bound.op != "const" or r.bound.arg < 2
        or len(ops) != 2 or any(not isinstance(o.arg, UnpackPlan) or not o.src for o in ops) or {o.dst[0].space for o in ops} != {"A", "B"}):
      return False
    walks = []
    for o in ops:
      x = o.src[0]
      if x.rows != 16 or x.row_major or load_refs(x.offset): return False
      if x.pitch == 1 and not _depends(x.offset, r.index): walks.append((x, None)); continue
      start, step = x.offset.src if x.offset.op == "add" else (val(0), x.offset)
      stride = x.faces if x.pitch == 1 else 1
      k = step.src[0] if step.op == "mul" and step.src[1] is val(stride) else step
      # Any bounded block index fits the same context selector or W counter.
      n = k.vmax + 1
      if (x.nbytes * n > 1 << 18 or n > 255 or step is not k * stride or _depends(start, r.index)
          or (x.pitch != 1 and x.pitch != n) or k.vmin < 0 or (k is not r.index and x.dtype in dtypes.bfps)):
        return False
      walks.append((replace(x, offset=start), k))
    counters, reads, both = [], [], tt.Adc.UNPACK0 | tt.Adc.UNPACK1
    self.score.tx(tt.SETADCZW(counters=both, mask=15), tt.SETADCXY(counters=both, mask=11))
    for o, (x, k) in zip(ops, walks):
      plan: UnpackPlan = o.arg
      base, _, xx, zw, *u_reads = plan.body
      self.score.configure(*plan.cfg)
      read_w, up, bfp = u_reads[-1], cfg.UNPACK[plan.unit], (k is not None and x.dtype in dtypes.bfps)
      self.base(base.field, x, bias=x.nbytes // 16 if bfp else 0)
      self.score.tx(xx)
      setup: tuple = ()
      if x.pitch != 1:
        counters.extend((zw.replace(mask=5), (tt.SETADC(counters=xx.counters, channel=0, dim=1), k)))
        reads.append(tuple(u_reads)); continue
      if bfp:
        self.score.configure(cfg.SCRATCH[plan.unit](x.nbytes // 16))
        setup = (tt.STALLWAIT(stall=S.CFG, wait=base.field.reader),
                 tt.CFGSHIFTMASK(keep_old=1, operation=3, mask_width=31, scratch=plan.unit, word=base.field.word), tt.NOP())
      elif k is r.index: self.score.configure(up.z_dim(r.bound.arg)); read_w = read_w.replace(steps=1)
      elif k is not None:
        if (n := k.vmax + 1) > len(up.base_addr): counters.append((tt.SETADC(counters=xx.counters, channel=0, dim=3), k))
        else:
          for i in range(1, n):
            self.base(up.base_addr[i], replace(x, offset=x.offset + i * x.faces))
            self.score.configure(up.disable_zero_compress[i](1), up.unpack_to_dst[i](0), up.offset_addr[i % 4](0),
                                 up.context_in_fmt[i](self.score.known[up.context_in_fmt[0]]), up.context_out_fmt[i](self.score.known[up.context_out_fmt[0]]))
            if not plan.unit: self.score.configure(up.tile_x_dim[i % 4](x.faces * 256), up.dst_addr[i % 4](64))
          read_w = (read_w, k << 10)
      reads.append((*setup, read_w))
    self.stepped[ops[0].id], self.stepped[ops[1].id] = (*counters, *reads[0]), reads[1]
    return True

  def _resident_moves(self, ops) -> bool:
    ops = [o for o in ops if o.kind != "SYNC" or o.arg.via != "sem"]
    if self.role == PACK and len(ops) == 1 and isinstance(ops[0].arg, PackPlan):
      o, x, y, plan = ops[0], ops[0].src[0], ops[0].dst[0], ops[0].arg
      if not (self._is_static_l1(y) or (y.id in self.args and y.offset.op == "const")): return False
      l1_base, xx, xy, zw, src_w, dst_w, *packs = plan.body
      self.base(l1_base.field, y); self.score.tx(xx, xy, dst_w)
      z = zw.bind(self.row) if isinstance(zw, TX) else zw
      reset = [z] if z.ch0_z else (self.score.tx(z) or [])
      if self.p.placement[x.id].depth == 2 or y.row_major: reset.append(src_w)
      else: self.score.tx(src_w.bind(self.row))
      self.resident_bodies[o.id] = reset + packs
      return True
    if self.role != UNPACK or not ops: return False
    banks: set[str] = set()
    for o in ops:
      if (not isinstance(o.arg, UnpackPlan) or (o.dst[0].space == "Dst" and len(ops) != 1) or o.dst[0].space in banks
          or (o.src and (o.src[0].id not in self.args or o.src[0].offset.op != "const"))):
        return False
      banks.add(o.dst[0].space)
    for o in ops:
      self.score.configure(*o.arg.cfg)
      for item in o.arg.body[:o.arg.invariant]:
        if isinstance(item, Base): self.base(item.field, item.ref)
        else: self.score.tx(item)
      self.resident_bodies[o.id] = o.arg.body[o.arg.invariant:]
    return True

  # Instruction plans

  def _l1_acc(self, pred):
    field = cfg.PACK.ctx[0].l1_acc
    byte, bit = divmod(field.shift, 8)
    self.score.tx(tt.STALLWAIT(stall=S.CFG, wait=field.reader))
    self._push(cfg.RMW_OPS[byte](word=field.word, mask=1 << bit, data=0), self.op("slli", self.scalar(pred), imm=8 + bit))
    self.score.forget((field,))

  def emit_plan(self, o):
    plan = o.arg
    if o.id in self.stepped:
      for ins in self.stepped[o.id]:
        if isinstance(ins, tuple): self._push(*ins); self.score.busy |= int(ins[0].unit)
        else: self.score.tx(ins)
      return
    if plan.cfg and not (self.role == UNPACK and o.id in self.resident_bodies): self.score.configure(*plan.cfg)
    if o.id in self.math_loops:
      spec = self._repeat_spec(o)
      assert spec is not None
      return self._run_mop(spec, W.MATH, W.SFPU)
    if isinstance(plan, ZeroAccPlan) and (slot := self.p.placement[o.dst[0].id]).depth == 2:
      bank = slot.index % 2
      self.score.stall(S.CFG, self.score.busy & W.MATH)
      self._push(tt.SETC16(word=cfg.THREAD.dst_offset.word), bank << 8)
      self._push(tt.ZEROACC(mode=2, fp32=1), bank)
      self.score.busy |= W.MATH
      return
    if isinstance(plan, PackPlan) and plan.accumulate is not None and plan.accumulate.op != "const" and o.id not in self.hoisted: self._l1_acc(plan.accumulate)
    if plan.setup and o.id not in self.hoisted: self.score.tx(*plan.setup)
    if isinstance(plan, SfpuPlan) and plan.repeat is not None: return self._lanes(o)
    pacr = self._repeat_spec(o) if isinstance(plan, PackPlan) else None
    body = self.resident_bodies.get(o.id, plan.body)
    for item in (body[:-pacr[2]] if pacr else body):
      if isinstance(item, Base): self.base(item.field, item.ref)
      elif isinstance(item, tt.SfpuLoadImm) and isinstance(plan, SfpuPlan) and plan.scalar is not None and plan.scalar.op != "const":
        validate(item); self.score.prepare_sfpu(item)
        self._push(item, (plan.scalar >> 16 if item.mode == tt.LoadImm.UPPER else plan.scalar) & 0xFFFF)
      elif isinstance(item, TX):
        word = item.bind(self.row)
        if isinstance(plan, PackPlan) and isinstance(item.word, tt.SetAdc) and (slot := self.p.placement[o.src[0].id]).depth == 2:
          self._push(word, (slot.index % 2) << 2)
        else: self.score.tx(word)
      else: self.score.tx(item)
    if pacr: self._run_mop(pacr, W.PACK0)

  def _lanes(self, o):
    plan, x, (stride, drain, lane) = o.arg, o.dst[0], o.arg.repeat
    if drain and self.row(o.src[0]) != self.row(x): raise ValueError("macro requires an in-place destination")
    if (spec := self._repeat_spec(o)) is not None: self._run_mop(spec, W.SFPU, W.MATH)
    else:
      broadcast = any(v.faces != x.faces for v in o.src)
      if broadcast: self.score.drain(W.MATH)
      with self.countdown(x.faces) if broadcast else nullcontext():
        for i in range(1 if broadcast else x.faces):
          for j in range(0, max(x.rows, 4), stride):
            if lane is not None:
              self.score.tx(tt.SFPIADD(imm=((j & ~3) * 16 if plan.lane_row else 0) + (j // 2 % 2), src=tt.LReg.LANE_X2, dest=lane, mode=5))
            body = self._bind_body(plan, add_off=16 * i + j)
            if broadcast and j + stride >= max(x.rows, 4): self._advance_dst(body)
            self.score.tx(*body)
      if broadcast: self.score.tx(tt.SETRWC(mask=4))
    if drain: self.score.tx(*([tt.SFPNOP()] * drain))

  def _op_cfg(self, o):
    if not isinstance(o.arg, InstPlan): return (), ()
    sets, dyn = list(o.arg.cfg), [cfg.PACK.ctx[0].l1_acc] if isinstance(o.arg, PackPlan) and o.arg.accumulate is not None and o.arg.accumulate.op != "const" else []
    for item in o.arg.body:
      if isinstance(item, Base):
        if item.ref.space == "Dst": sets.append(item.field(64 + 16 * self.row(item.ref)))
        elif self._is_static_l1(item.ref): sets.append(item.field((self.p.placement[item.ref.id].at + item.ref.stride * item.ref.offset.arg) // 16 - 1))
        else: dyn.append(item.field)
    return tuple(sets), tuple(dyn)

  def _bind_body(self, plan, *, add_off: int = 0) -> list:
    row_of = (lambda ref: self.row(ref) + add_off) if add_off else self.row
    return [it.bind(row_of) if isinstance(it, TX) else it for it in plan.body]

  @staticmethod
  def _advance_dst(body: list):
    last = max(i for i, w in enumerate(body) if isinstance(w, tt.SfpuMem))
    body[last] = body[last].replace(addr_mod=7)

  def _push(self, word, bits_val):
    self.emit(RInst("push_word", rs1=self.op("or", self.li(int(word)), bits_val if isinstance(bits_val, Reg) else self.scalar(bits_val))))

  # Storage: L1 addresses, Dst rows and base registers

  def _is_static_l1(self, x) -> bool:
    return x.id not in self.args and (self.p.placement[x.id].index is None or self.p.placement[x.id].depth == 1) and x.offset.op == "const"

  def _local(self, x, unit: int = 1):
    s = self.p.placement[x.id]
    offset = x.offset * (x.stride // unit) + ((s.index % s.depth) * (s.size // s.depth // unit) if s.depth > 1 else 0)
    return offset + s.at // unit

  def address(self, x):
    if x.id not in self.args: return self.scalar(self._local(x))
    base = self.ld(S0, self.args[x.id])
    return base if x.offset.op == "const" and not x.offset.arg else self.op("add", base, self.scalar(x.offset * x.stride))

  def row(self, x) -> int:
    if x.offset.op != "const": raise ValueError("dynamic Dst indexing")
    return self.p.placement[x.id].at + x.offset.arg * 16

  def base(self, field, x, bias: int = 0):
    if x.space == "Dst": return self.score.configure(field(64 + 16 * self.row(x)))
    if self._is_static_l1(x): return self.score.configure(field((self.p.placement[x.id].at + x.stride * x.offset.arg) // 16 - 1 - bias))
    reg = 4 + field.word // 48
    if x.id not in self.args:
      addr = self._local(x, 16) - (1 + bias)
      for i, b in enumerate((addr if addr.vmax <= 65535 else addr & 65535, addr >> 16)):
        word = tt.SETDMAREG(half_reg=2 * reg + i)
        self.score.tx(word.replace(imm=b.vmin)) if b.vmin == b.vmax else self._push(word, b << 8)
    else:
      v = self.op("addi", self.op("srli", self.address(x), imm=4), imm=-1 - bias)
      for i in range(2):
        self._push(tt.SETDMAREG(half_reg=2 * reg + i), self.op("slli", self.op("srli", self.op("slli", v, imm=16) if not i else v, imm=16), imm=8))
    self.score.tx(tt.STALLWAIT(stall=S.CFG, wait=field.reader | W.THCON), tt.WRCFG(gpr=reg, word=field.word), tt.NOP(), tt.NOP())

  # RV32 scalars

  @contextmanager
  def scoped_scalars(self):
    self.scalar_stack.append({})
    try: yield
    finally: self.scalar_stack.pop()

  @contextmanager
  def when(self, pred_reg):
    if pred_reg is None: yield; return
    skip = self.label()
    self.br("beq", pred_reg, ZERO, skip)
    with self.scoped_scalars(): yield
    self.lbl(skip)

  def _branch_false(self, v, label):
    if op := {"eq": "bne", "ne": "beq", "slt": "bge"}.get(v.op): self.br(op, self.scalar(v.src[0]), self.scalar(v.src[1]), label)
    else: self.br("beq", self.scalar(v), ZERO, label)

  def scalar(self, v):
    if isinstance(v, int): return self.li(v)
    if v.op == "const": return self.li(v.arg)
    if v.op in ("index", "state", "result"): return self.indices[v.arg]
    if self.mutable and any(x.id in self.mutable for x in load_refs(v)): return self._scalar(v)
    key = id(v)
    for scope in reversed(self.scalar_stack):
      if (hit := scope.get(key)) is not None and hit[0] is v: return hit[1]
    self.scalar_stack[-1][key] = (v, res := self._scalar(v))
    return res

  def word_addr(self, x, idx):
    addr = self.address(x)
    return (addr, idx.arg * 4) if idx.op == "const" and -2048 <= idx.arg * 4 <= 2047 else (self.op("add", addr, self.op("slli", self.scalar(idx), imm=2)), 0)

  def _scalar(self, v):
    cmov = lambda cond, t, f: self.op("xor", f, self.op("and", self.op("sub", ZERO, cond), self.op("xor", t, f)))
    pow2 = lambda x: x.arg if x.op == "const" and x.arg > 0 and x.arg.bit_count() == 1 else 0
    match v.op:
      case "special": return self.ld(ZERO, {"id": abi.CORE_ID, "x": abi.CORE_X, "y": abi.CORE_Y}[v.arg])
      case "param": return self.ld(S0, self.param_offs[v.arg[0]])
      case "load_l1":
        self.finish_tensix() if self.role >= UNPACK else self._drain_dma()
        self.fence()
        return self.ld(*self.word_addr(v.arg, v.src[0]))
      case "clamp":
        x, lo, hi = v.src
        xv = self.scalar(x)
        if x.vmin < lo.arg: xv = cmov(self.op("slt", xv, lov := self.scalar(lo)), lov, xv)
        if x.vmax > hi.arg: xv = cmov(self.op("slt", hiv := self.scalar(hi), xv), hiv, xv)
        return xv
      case "mul" if (k := pow2(v.src[1]) or pow2(v.src[0])):
        return self.op("slli", self.scalar(v.src[0] if pow2(v.src[1]) else v.src[1]), imm=k.bit_length() - 1)
      case "rem" if (k := pow2(v.src[1])):
        return self.op("andi", self.scalar(v.src[0]), imm=k - 1) if k <= 2048 else self.op("and", self.scalar(v.src[0]), self.li(k - 1))
      case "div" if (k := pow2(v.src[1])): return self.op("srli", self.scalar(v.src[0]), imm=k.bit_length() - 1)
      case "div" | "rem" if v.src[1].op == "const":
        # IR dividends are nonnegative. Round-up reciprocal is exact if its error is < 1/d.
        x, d = v.src[0], v.src[1].arg
        m = ((1 << 32) + d - 1) // d
        if x.vmax * (m * d - (1 << 32)) < 1 << 32:
          a = self.scalar(x)
          q = self.op("mulhu", a, self.li(m))
          return q if v.op == "div" else self.op("sub", a, self.op("mul", q, self.li(d)))
      case "sll" | "sra" if v.src[1].op == "const": return self.op(v.op + "i", self.scalar(v.src[0]), imm=v.src[1].arg)
      case "add" | "and" | "or" | "xor" | "slt" if v.src[1].op == "const" and -2048 <= v.src[1].arg <= 2047:
        return self.op(_IMM_OPS[v.op], self.scalar(v.src[0]), imm=v.src[1].arg)
      case "add" if v.src[0].op == "const" and -2048 <= v.src[0].arg <= 2047:
        return self.op("addi", self.scalar(v.src[1]), imm=v.src[0].arg)
      case "sub" if v.src[1].op == "const" and -2047 <= v.src[1].arg <= 2048:
        return self.op("addi", self.scalar(v.src[0]), imm=-v.src[1].arg)
    a, b, *rest = map(self.scalar, v.src)
    match v.op:
      case "select": return cmov(self.op("sltu", ZERO, a), b, rest[0])
      case "eq": return self.op("sltiu", self.op("xor", a, b), imm=1)
      case "ne": return self.op("sltu", ZERO, self.op("xor", a, b))
      case _: return self.op(v.op, a, b)

  def _drain_dma(self):
    if self.dma_dirty: self.fw.drain(); self.dma_dirty = False

# **** DMA and collectives ****

def _emit_multicast(e, o, first):
  group, slot = o.arg, e.p.placement[o.dst[0].id]
  depth = slot.depth
  fresh = (depth == 1 or slot.ring == o.scope) and all(
    s is slot or slot.end <= s.at or s.end <= slot.at for s in e.p.placement.values() if s.output is None)
  leader, done = e.scalar(group.leader), e.label()
  e.scalar_stack.append({})
  if not fresh or o.scope != slot.ring or (slot.index is not None and slot.index.vmax >= depth):
    root, issue = e.label(), e.label()
    if fresh: e.br("blt", first, e.li(depth), issue)
    credit = e.li(e.credit_slots[o.id] + 16)
    visit = first
    if depth > 1:
      if depth.bit_count() == 1 and depth <= 2048:
        index, visit = e.op("andi", first, imm=depth - 1), e.op("srli", first, imm=depth.bit_length() - 1)
      else: index, visit = e.op("rem", first, e.li(depth)), e.op("div", first, e.li(depth))
      credit = e.op("add", credit, e.op("slli", index, imm=4))
    target, dest = e.op("mul", visit if fresh else e.op("addi", visit, imm=1), e.scalar(group.peers)), e.scalar(group.target)
    e.br("bne", leader, ZERO, root); e.fw.atomic(credit, dest); e.j(done)
    e.lbl(root); e.fw.wait(credit, target); e.lbl(issue); e.scalar_stack[-1].clear()
  e.br("beq", leader, ZERO, done)
  return done

def emit_dma(e, o, post=None):
  remote, local = (o.src[0], o.dst[0]) if o.src[0].space == "DRAM" else (o.dst[0], o.src[0])
  group = o.arg if isinstance(o.arg, Multicast) else None
  flag = post.slot if post else e.credit_slots[o.id] if group else 0
  first, seq = e.sequence(o, flag) if flag else (ZERO, ZERO)
  if group: done = _emit_multicast(e, o, first)
  rows = remote.tiles[0] if remote.row_pitch else 1
  e._transfer(e.op("addi", S0, imm=e.args[remote.id]), e.scalar(remote.offset * remote.stride), e.address(local), local.nbytes // rows,
              flag=flag, val=seq, rect=e.scalar(group.rect) if group else ZERO, rows=rows, pitch=remote.row_pitch * remote.stride)
  if group:
    e.scalar_stack.pop(); e.lbl(done)
    if not post: e.fw.wait(flag, seq)

def _fanin_bcast(e, group, flag: int, seq, src=None, dst=None):
  root, done = e.label(), e.label()
  e.br("bne", e.scalar(group.leader), ZERO, root)
  with e.scoped_scalars(): e.fw.atomic(flag + 16, e.scalar(group.target)); e._spin(flag, seq)
  e.j(done); e.lbl(root)
  with e.scoped_scalars():
    rect = e.scalar(group.rect)
    e.fw.mcast(e.address(dst) if dst else 0, dst.nbytes if dst else 0, rect, flag, seq, e.address(src) if src else 0, e.scalar(group.peers))
  e.lbl(done)

def _peer_noc(p, xy, pred, *, read=False):
  # Count flows per directed link. Empty rows/columns can be collapsed: no
  # traffic enters or leaves between adjacent workers. NoC0 is +XY, NoC1 -YX.
  # NCRISC owns READ_BUF on NoC1 when it fetches a DRAM multicast.
  if read and any(o.kind == "DMA" and isinstance(o.arg, Multicast) and o.arg.noc for o in p.ops): return 0
  if not xy or not all(map(_core_only, (*xy, pred))): return int(not read)
  routes = [(x, y, xy[0].evaluate(env), xy[1].evaluate(env)) for x, y, env in _core_envs(p) if pred.evaluate(env)]
  def cost(noc):
    loads, step = Counter(), 1 - 2 * noc
    for x, y, tx, ty in routes:
      if read: x, y, tx, ty = tx, ty, x, y  # route the response, not the request
      for i in range((tx - x) * step % p.grid.cols): loads[0, (x + step * i) % p.grid.cols, ty if noc else y] += 1
      for i in range((ty - y) * step % p.grid.rows): loads[1, x if noc else tx, (y + step * i) % p.grid.rows] += 1
    return max(loads.values(), default=0), loads.total()
  return int(cost(1)[0] < cost(0)[0] if read else cost(1) <= cost(0))

def emit_collective(e, o):
  e._drain_dma()
  src, dst = o.src[0], o.dst[0]
  if o.arg == "exchange": return e.fw.exchange(e.address(src), e.address(dst), src.nbytes)
  flag = e.credit_slots[o.id]
  credit, (first, seq) = flag + 16, e.sequence(o, flag)
  def pred_reg(v): return None if v.op == "const" and v.arg else e.scalar(v)
  match o.arg:
    case Multicast() as g: _fanin_bcast(e, g, flag, seq, src, dst)
    case Send() as s:
      sp, rp = pred_reg(s.send_pred), pred_reg(s.recv_pred)
      with e.when(rp): e.fw.atomic(credit, e.scalar(s.from_peer | (1 << 24)))
      with e.when(sp):
        peer = e.scalar(s.peer | (_peer_noc(e.p, s.peer_xy, s.send_pred) << 24))
        e.fw.put(peer, e.address(dst), e.address(src), src.nbytes, flag, seq)
      with e.when(rp): e._spin(flag, seq)
    case Gather() as g:
      pred, is_root = pred_reg(g.pred), pred_reg(g.is_root)
      if any(e.trips.get(k, 1) > 1 for k in o.scope):
        with e.when(first):
          with e.when(is_root):
            if g.single_root:
              rect = abi.RECT_ALL
              if e.p.cores > 1 and (e.p.cores <= e.p.grid.rows or e.p.cores % e.p.grid.rows == 0):
                rect = e.p.grid.core_noc(0) | (e.p.grid.core_noc(e.p.cores - 1) << 12)
              e.fw.mcast(0, 0, rect | (1 << 24), credit, first, 0, 0)
            else: e.fw.bcast(0, 0, abi.RECT_ALL | (1 << 24), credit, first)
          with e.when(pred): e._spin(credit, first)
      with e.when(pred):
        root = e.scalar(g.root | (_peer_noc(e.p, g.root_xy, g.pred) << 24))
        e.fw.put(root, e.op("add", e.address(dst), e.scalar(g.at * src.nbytes)), e.address(src), src.nbytes, flag)
      with e.when(is_root): e._spin(flag, e.op("mul", seq, e.li(g.count)))

# **** Program assembly ****

def emit(p):
  if 8 * (len(p.inputs) + len(p.outputs)) + 4 * len(p.params) > abi.ARG_BYTES: raise ValueError("too many kernel arguments")
  credit_slots, ctrl = p.credit_slots, p.ctrl_end
  assert credit_slots is not None
  if ctrl > abi.KERNEL_CTRL + abi.CTRL_MAX: raise abi.L1Overflow("communication credits exceed control region")
  trips = {o.id: o.arg.bound.vmax for o in p.ops if o.kind == "RANGE"}
  traffic, ex_size, ex_rounds = [0, 0], 0, 0
  for o in p.ops:
    if o.kind not in ("DMA", "COMM") or isinstance(o.arg, (RemoteRead, Barrier)) or o.arg == "l1_copy": continue
    calls = prod(trips.get(i, 1) for i in o.scope)
    if o.kind == "COMM":
      if o.arg == "exchange": ex_size, ex_rounds = o.src[0].nbytes, ex_rounds + calls
    elif isinstance(o.arg, Multicast): traffic[o.role] += (o.src[0].nbytes * calls // (1 + o.arg.peers.vmax)) * 348
    else: traffic[o.role] += o.src[0].nbytes * calls * (428 if o.arg == "write" else 348)
  emitters = [Emitter(p, i, credit_slots, trips) for i in range(len(p.streams))]
  code, asm = zip(*(e.run(s) for e, s in zip(emitters, p.streams)))
  end = max((s.end for s in p.placement.values() if s.output is None), default=abi.DATA_BASE)
  flags = ((abi.PROG_DMA_ONLY if not any(p.streams[2:]) else 0)
           | (abi.PROG_READ_PORTS if traffic[0] > traffic[1] else 0)
           | (abi.PROG_EXCHANGE if ex_rounds else 0))
  binary = abi.Program.pack(code, name=p.name, active=p.cores, ctrl=ctrl - abi.KERNEL_CTRL, flags=flags,
                            exchange=(ex_size, ex_rounds), scratch=(max(abi.DATA_BASE, end),) * p.cores)
  return replace(p, stage="emit", binary=binary, assembly=asm, notes=())
