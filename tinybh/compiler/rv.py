"""Minimal RV32IM + inline Tensix emitter with linear-scan scalar register allocation and label patching."""
from __future__ import annotations
import bisect, dataclasses, struct
from collections.abc import Callable
from .. import fw
from . import ir, isa
from .split import Layout

# Register convention on all 5 cores (worker.c enters with a0=x10 = dispatch slot, falls into RET_STUB):
# GP_L1 (x3/gp) pins hot L1 control base (CTRL_BASE + 0x800); GP_MMIO (x4/tp) pins NIU or INSTRN_BUF base.
# Kernels that call the firmware (fw.KAPI_*) keep the arg block pointer in S1 and never allocate SP (the firmware's stack).
ZERO, RA, SP, GP_L1, GP_MMIO, T0, T1, T2, S1, A0, A1, A2, A3, A4, A5, A6, A7 = 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17
ALLOC_REGS = (1, 2, 8, 9, *range(11, 32))  # 25 allocatable GPRs (the firmware keeps nothing in registers across a kernel)
PIN_REGS = (*range(27, 10, -1), 9, 8)      # base-register candidates (x28..x31 stay free for scratch)

_FENCE = int(isa.fence()) & 0xFFFFFFFF
_INV_BRANCH = {isa.beq: isa.bne, isa.bne: isa.beq, isa.blt: isa.bge, isa.bge: isa.blt, isa.bltu: isa.bgeu, isa.bgeu: isa.bltu}

CORE_ADDR = {
  "x": fw.CORE_X, "y": fw.CORE_Y, "id": fw.CORE_ID,
  "noc": fw.CORE_NOC, "grid_x": fw.GRID_X, "grid_y": fw.GRID_Y,
  "device": fw.DEVICE_ID, "num_devices": fw.NUM_DEVICES,
}

_BIN_R = {
  "add": isa.add, "sub": isa.sub, "mul": isa.mul, "div": isa.div, "rem": isa.rem,
  "and": isa.and_, "or": isa.or_, "xor": isa.xor, "shl": isa.sll, "shr": isa.srl,
  "lt": isa.slt,
}

def alloc_scalars(ops: list, clobbers: Callable[[object], tuple[int, ...]] | None = None,
                  reserved: tuple[int, ...] = ()) -> tuple[dict[int, int], dict[int, int]]:
  pos, first_def, last_use = [0], {}, {}
  clob_at: list[tuple[int, frozenset[int]]] = []
  def scan(seq: list):
    for op in seq:
      p = pos[0]; pos[0] += 1
      if clobbers is not None and (cr := clobbers(op)): clob_at.append((p, frozenset(cr)))
      d = getattr(op, "dst", None)
      if isinstance(d, ir.SVal):
        if d.id not in first_def: first_def[d.id] = p
        elif isinstance(op, ir.SMov): last_use[d.id] = max(last_use.get(d.id, p), p)
      if isinstance(op, ir.Loop):
        first_def[op.iv.id] = p
        for v in (op.start, op.end):
          if isinstance(v, ir.SVal): last_use[v.id] = max(last_use.get(v.id, p), p)
        start_idx = pos[0]
        scan(op.body)
        end_p = pos[0]
        last_use[op.iv.id] = max(last_use.get(op.iv.id, end_p), end_p)
        if isinstance(op.end, ir.SVal): last_use[op.end.id] = max(last_use.get(op.end.id, end_p), end_p)
        # Any value defined before this loop and used inside must stay live until loop exit
        for sid, u in list(last_use.items()):
          if first_def.get(sid, end_p) < start_idx and u >= start_idx:
            last_use[sid] = max(u, end_p)
      elif isinstance(op, ir.If):
        last_use[op.cond.id] = max(last_use.get(op.cond.id, p), p)
        scan(op.then_body)
        scan(op.else_body)
      else:
        for f in getattr(op, "__slots__", ()):
          if f in ("dst", "iv", "body", "then_body", "else_body"): continue
          v = getattr(op, f)
          if isinstance(v, ir.SVal): last_use[v.id] = max(last_use.get(v.id, p), p)
          elif isinstance(v, ir.Rect):
            for x in (v.x0, v.y0, v.x1, v.y1):
              if isinstance(x, ir.SVal): last_use[x.id] = max(last_use.get(x.id, p), p)
          elif isinstance(v, tuple):
            for x in v:
              if isinstance(x, ir.SVal): last_use[x.id] = max(last_use.get(x.id, p), p)
  scan(ops)

  intervals = sorted((s, last_use.get(sid, s), sid) for sid, s in first_def.items())
  all_clob = frozenset().union(*(c for _, c in clob_at))

  def try_alloc(reg_pool: tuple[int, ...], allow_spill: bool) -> tuple[dict[int, int], dict[int, int]] | None:
    active: list[tuple[int, int, int]] = []  # (end, reg, sid)
    free = list(reg_pool)
    reg_of: dict[int, int] = {}
    spill_of: dict[int, int] = {}
    for s, e, sid in intervals:
      active.sort()
      while active and active[0][0] < s:
        _, r, _ = active.pop(0)
        free.insert(0, r)
      banned = frozenset().union(*(c for p, c in clob_at if s <= p <= e))
      cands = [r for r in free if r not in banned]
      if not banned: cands.sort(key=lambda r: r not in all_clob)
      if cands:
        r = cands[0]; free.remove(r)
        reg_of[sid] = r
        active.append((e, r, sid))
        continue
      if not allow_spill:
        return None
      # Spill the active interval with the farthest end whose register is legal for `sid`, else spill `sid` itself.
      victims = [idx for idx, (_, ar, _) in enumerate(active) if ar not in banned]
      best = max(victims, key=lambda idx: active[idx][0]) if victims else -1
      if best >= 0 and active[best][0] > e:
        _, r, vsid = active.pop(best)
        del reg_of[vsid]
        spill_of[vsid] = len(spill_of) * 4
        reg_of[sid] = r
        active.append((e, r, sid))
      else:
        spill_of[sid] = len(spill_of) * 4
    return reg_of, spill_of

  pool = tuple(r for r in ALLOC_REGS if r not in reserved)
  if (res := try_alloc(pool, allow_spill=False)) is not None:
    return res
  res = try_alloc(tuple(r for r in pool if r != SP), allow_spill=True)
  assert res is not None
  return res

class RvAsm:
  """Two-pass RV32IM + inline Tensix assembler with pinned GP_L1 / GP_MMIO fast-base addressing and LDM spills."""
  def __init__(self, regs: dict[int, int] | None = None, spill: dict[int, int] | None = None,
               pins: dict[int, int] | None = None, uses: list | None = None):
    self.words: list[int] = []
    self.labels: dict[str, int] = {}
    self.fixups: list[tuple[int, str, Callable[[int], int]]] = []
    self.relax: list[tuple[int, str, Callable, int, int]] = []   # j_cond sites: 1 word if in branch range, else 2
    self.helpers: dict[str, Callable[[RvAsm], None]] = {}
    self.regs = regs or {}
    self.spill = spill or {}
    self.bases: list[tuple[int, int]] = []   # (value, reg) held in a register for the whole image: gp, tp, pins
    self.pins = pins or {}                   # value -> reg, chosen per image by choose_pins
    self.uses = uses                         # when a list: records (value, kind) of every constant request
    self.args = A0                           # register holding the kernel's arg block (dispatch slot) pointer
    self._lid = 0
    self._last_label = -1

  def pin(self, reg: int, val: int):
    """Load `val` into `reg` once; later constants within +-2 KB of it are built from it."""
    self._li(reg, val); self.bases.append((val & 0xFFFFFFFF, reg))

  def _near(self, val: int) -> tuple[int, int] | None:
    for b, r in self.bases:
      if -2048 <= val - b < 2048: return r, val - b
    return None

  def new_label(self, prefix: str = "L") -> str: self._lid += 1; return f"{prefix}_{self._lid}"
  def emit(self, w: int):
    w = int(w) & 0xFFFFFFFF
    # fence; fence -> fence (unless a label sits between them: a jump may land on the second)
    if w == _FENCE and self.words and self.words[-1] == _FENCE and self._last_label != len(self.words): return
    self.words.append(w)
  def tt(self, w: int): self.words.append(isa.inline(int(w)))
  def label(self, name: str): self.labels[name] = self._last_label = len(self.words)
  def j(self, target: str): self.fixups.append((len(self.words), target, lambda off: isa.jal(rd=0, imm=off))); self.words.append(0)
  def call(self, target: str): self.fixups.append((len(self.words), target, lambda off: isa.jal(rd=RA, imm=off))); self.words.append(0)
  def ret(self): self.emit(isa.jalr(rd=ZERO, rs1=RA, imm=0))
  def require_helper(self, name: str, emit_fn: Callable[[RvAsm], None]) -> str:
    if name not in self.helpers: self.helpers[name] = emit_fn
    return name
  def branch(self, fn, rs1: int, rs2: int, target: str):
    self.fixups.append((len(self.words), target, lambda off, f=fn, a=rs1, b=rs2: f(rs1=a, rs2=b, imm=off))); self.words.append(0)
  def j_cond(self, fn, rs1: int, rs2: int, target: str):
    """Branch to target if fn(rs1, rs2); any distance (finish() shrinks it to one branch when in range)."""
    self.relax.append((len(self.words), target, fn, rs1, rs2)); self.words += [0, 0]

  def li(self, rd: int, val: int):
    if self.uses is not None: self.uses.append((val & 0xFFFFFFFF, "li"))
    self._li(rd, val)

  def _li(self, rd: int, val: int):
    val &= 0xFFFFFFFF
    if (nb := self._near(val)) is not None:
      if nb != (rd, 0): self.emit(isa.addi(rd=rd, rs1=nb[0], imm=nb[1]))
      return
    lo = (val & 0xFFF) - ((val & 0x800) << 1)
    hi = ((val - lo) >> 12) & 0xFFFFF
    if hi: self.emit(isa.lui(rd=rd, imm=hi))
    if lo or not hi: self.emit(isa.addi(rd=rd, rs1=rd if hi else ZERO, imm=lo))

  def base_off(self, addr: int, tmp: int) -> tuple[int, int]:
    addr &= 0xFFFFFFFF
    if 0 <= addr < 2048: return ZERO, addr
    if self.uses is not None: self.uses.append((addr, "base"))
    if (nb := self._near(addr)) is not None: return nb
    lo = (addr & 0xFFF) - ((addr & 0x800) << 1)
    hi = ((addr - lo) >> 12) & 0xFFFFF
    if hi: self.emit(isa.lui(rd=tmp, imm=hi)); return tmp, lo
    return ZERO, lo

  def const(self, val: int, tmp: int) -> int:
    """A register holding `val`: a pinned one when it holds exactly that value, else tmp after li."""
    val &= 0xFFFFFFFF
    if val == 0: return ZERO
    if self.uses is not None: self.uses.append((val, "reg"))
    if (nb := self._near(val)) is not None and nb[1] == 0: return nb[0]
    self._li(tmp, val)
    return tmp

  def lw_abs(self, rd: int, addr: int, tmp: int = T0):
    b, off = self.base_off(addr, tmp); self.emit(isa.lw(rd=rd, rs1=b, imm=off))

  def sw_abs(self, addr: int, rs: int, tmp: int = T0):
    b, off = self.base_off(addr, tmp); self.emit(isa.sw(rs1=b, rs2=rs, imm=off))

  def reg(self, v: ir.Scalar, tmp: int) -> int:
    if isinstance(v, ir.SVal):
      if v.id in self.regs: return self.regs[v.id]
      self.emit(isa.lw(rd=tmp, rs1=SP, imm=self.spill[v.id]))
      return tmp
    return self.const(v, tmp)

  def dst_reg(self, sid: int, tmp: int) -> int:
    return self.regs[sid] if sid in self.regs else tmp

  def commit_dst(self, sid: int, r: int):
    if sid not in self.regs:
      self.emit(isa.sw(rs1=SP, rs2=r, imm=self.spill[sid]))

  def addr_reg(self, base: int, off: ir.Scalar, tmp: int) -> int:
    if isinstance(off, int): self.li(tmp, base + off); return tmp
    r = self.reg(off, T2)
    self.emit(isa.add(rd=tmp, rs1=self.const(base, tmp), rs2=r))
    return tmp

  def finish(self) -> bytes:
    far: set[int] = set()   # relax sites that need the inverted-branch + jal pair
    while True:
      gone = [i + 1 for i, *_ in self.relax if i not in far]   # second word of each short site is dropped
      pos = lambda i: i - bisect.bisect_left(gone, i)
      grow = {i for i, t, *_ in self.relax if i not in far and not -4096 <= (pos(self.labels[t]) - pos(i)) * 4 < 4096}
      if not grow: break
      far |= grow
    words = self.words[:]
    for idx, target, make in self.fixups: words[idx] = int(make((pos(self.labels[target]) - pos(idx)) * 4)) & 0xFFFFFFFF
    for idx, target, fn, rs1, rs2 in self.relax:
      if idx in far: words[idx], words[idx + 1] = _INV_BRANCH[fn](rs1=rs1, rs2=rs2, imm=8), isa.jal(rd=0, imm=(pos(self.labels[target]) - pos(idx) - 1) * 4)
      else: words[idx] = fn(rs1=rs1, rs2=rs2, imm=(pos(self.labels[target]) - pos(idx)) * 4)
    keep = set(gone)
    words = [w & 0xFFFFFFFF for i, w in enumerate(words) if i not in keep]
    return struct.pack(f"<{len(words)}I", *words)

def _li_cost(v: int) -> int:
  lo = (v & 0xFFF) - ((v & 0x800) << 1)
  return 1 + ((((v - lo) >> 12) & 0xFFFFF) != 0 and lo != 0)

def choose_pins(info: dict) -> dict[int, int]:
  """Greedily give the image's free registers to the constants whose requests they shorten most: an exact match makes a
  `reg` request free and an `li` one instruction; a value within +-2 KB makes a `base` request free and others one addi."""
  bases = list(info["bases"])
  def cur(v: int, kind: str) -> int:
    for b in bases:
      if -2048 <= v - b < 2048: return 0 if kind == "base" or (kind == "reg" and v == b) else 1
    c = _li_cost(v)
    return c - 1 if kind == "base" else c   # a base request folds the low 12 bits into the load/store
  cnt: dict[tuple[int, str], int] = {}
  for key in info["uses"]: cnt[key] = cnt.get(key, 0) + 1
  reqs = sorted(cnt.items())
  vals = [v for (v, _), _ in reqs]
  pins: dict[int, int] = {}
  for r in info["free"]:
    def gain(p: int) -> int:
      g = -_li_cost(p)
      for (v, kind), n in reqs[bisect.bisect_left(vals, p - 2048):bisect.bisect_left(vals, p + 2048)]:
        new = 0 if kind == "base" or (kind == "reg" and v == p) else 1
        g += n * max(0, cur(v, kind) - new)
      return g
    best = max(sorted(set(vals) | {(v + 2044) & 0xFFFFFFFC for v in vals}), key=gain, default=None)
    if best is None or gain(best) <= 0: break
    pins[best] = r
    bases.append(best)
  return pins

# compare -> (branch taken when the compare is FALSE, swap operands)
_SKIP_IF = {"eq": (isa.bne, False), "ne": (isa.beq, False), "lt": (isa.bge, False), "ge": (isa.blt, False),
            "gt": (isa.bge, True), "le": (isa.blt, True)}

def _leaf_ops(ops: list):
  for op in ops:
    if isinstance(op, ir.Loop): yield from _leaf_ops(op.body)
    elif isinstance(op, ir.If): yield from _leaf_ops(op.then_body); yield from _leaf_ops(op.else_body)
    else: yield op

def _use_counts(ops: list) -> dict[int, int]:
  cnt: dict[int, int] = {}
  def visit(v):
    if isinstance(v, ir.SVal): cnt[v.id] = cnt.get(v.id, 0) + 1
    elif isinstance(v, (list, tuple)):
      for x in v: visit(x)
    elif dataclasses.is_dataclass(v) and not isinstance(v, type) and not isinstance(v, (ir.L1Buf, ir.DstBuf, ir.SFlag, ir.Param)):
      for f in dataclasses.fields(v):
        if f.name not in ("dst", "iv"): visit(getattr(v, f.name))
  visit(ops)
  return cnt

def _collect_nonneg(ops: list) -> set[int]:
  mutated: set[int] = set()
  def find_mut(seq: list):
    for op in seq:
      if isinstance(op, ir.SMov): mutated.add(op.dst.id)
      elif isinstance(op, ir.Loop): find_mut(op.body)
      elif isinstance(op, ir.If): find_mut(op.then_body); find_mut(op.else_body)
  find_mut(ops)
  nn: set[int] = set()
  def is_nn(v: ir.Scalar) -> bool: return (isinstance(v, int) and v >= 0) or (isinstance(v, ir.SVal) and v.id in nn)
  def scan(seq: list):
    for op in seq:
      if isinstance(op, ir.SImm) and op.val >= 0 and op.dst.id not in mutated: nn.add(op.dst.id)
      elif isinstance(op, ir.SCore): nn.add(op.dst.id)
      elif isinstance(op, ir.SLd) and op.width == 16 and op.dst.id not in mutated: nn.add(op.dst.id)
      elif isinstance(op, ir.SBin) and op.dst.id not in mutated:
        if op.op in ("eq", "ne", "lt", "le", "gt", "ge"): nn.add(op.dst.id)
        elif op.op == "and" and (is_nn(op.a) or is_nn(op.b)): nn.add(op.dst.id)
        elif op.op == "shr" and ((isinstance(op.b, int) and op.b > 0) or is_nn(op.a)): nn.add(op.dst.id)
        elif op.op in ("add", "mul", "div", "rem", "or") and is_nn(op.a) and is_nn(op.b): nn.add(op.dst.id)
      elif isinstance(op, ir.Loop):
        if is_nn(op.start) and op.step > 0: nn.add(op.iv.id)
        scan(op.body)
      elif isinstance(op, ir.If):
        scan(op.then_body); scan(op.else_body)
  scan(ops)
  return nn

def _mod(a: RvAsm, r: int, m: int, tmp: int):
  """r %= m (unsigned; m a power of two when the counter may wrap 2^32)."""
  if m & (m - 1) == 0:
    if m - 1 < 2048: a.emit(isa.andi(rd=r, rs1=r, imm=m - 1))
    else: a.li(tmp, m - 1); a.emit(isa.and_(rd=r, rs1=r, rs2=tmp))
  else: a.li(tmp, m); a.emit(isa.remu(rd=r, rs1=r, rs2=tmp))

def l1_ptr(a: RvAsm, layout: Layout, buf: ir.L1Buf, off: ir.Scalar, rd: int, role: ir.Role | None = None,
           ahead: ir.Scalar = 0) -> int:
  """rd = address of `buf + off`; for a ring buffer (depth > 1) in the current slot: the producer's slot when `role` is
  None, else that consumer's. Clobbers T1, T2 (and T0 unless rd is T0)."""
  a.addr_reg(layout.l1_addr[buf.name], off, rd)
  if buf.depth > 1 and buf.name in layout.cb_addr:
    tmp = T2 if rd == T0 else T0
    a.lw_abs(T1, layout.cb_addr[buf.name] + (0 if role is None else layout.cb_cons_offset(buf.name, role)), tmp)
    if not isinstance(ahead, int) or ahead >= 2048: a.emit(isa.add(rd=T1, rs1=T1, rs2=a.reg(ahead, T2)))
    elif ahead: a.emit(isa.addi(rd=T1, rs1=T1, imm=ahead))
    _mod(a, T1, buf.ring, T2)   # byte counter -> offset in the ring
    a.emit(isa.add(rd=rd, rs1=rd, rs2=T1))
  return rd

def _l1_scalar_addr(a: RvAsm, buf: ir.L1Buf, off: ir.Scalar, layout: Layout, is_prod: bool,
                    role: ir.Role | None = None) -> tuple[int, int]:
  if isinstance(off, int) and not (buf.depth > 1 and buf.name in layout.cb_addr):
    return a.base_off(layout.l1_addr[buf.name] + off, T0)
  return l1_ptr(a, layout, buf, off, T0, None if is_prod else role), 0

def emit_role(ops: list, layout: Layout, lower_op: Callable[[RvAsm, object], None], *,
              prologue: Callable[[RvAsm], None] | None = None,
              clobbers: Callable[[object], tuple[int, ...]] | None = None,
              lower_seq: Callable[[RvAsm, list, int], int] | None = None,
              mmio_base: int | None = None,
              flow=None,
              role: ir.Role,
              calls_fw: bool = False,
              pins: dict[int, int] | None = None,
              info: dict | None = None) -> bytes:
  """One core's image. `info` (a dict) collects every constant request and the registers left free by allocation, for
  choose_pins; `pins` ({value: reg}) are loaded once in the prologue. `calls_fw`: the image calls the firmware."""
  if not ops: return b""
  nonneg = _collect_nonneg(ops)
  reserved = (SP, S1) if calls_fw else ()
  regs, spill = alloc_scalars(ops, clobbers, reserved)
  a = RvAsm(regs, spill=spill, uses=None if info is None else info.setdefault("uses", []))
  if calls_fw:
    a.emit(isa.addi(rd=S1, rs1=A0, imm=0))
    a.args = S1
  if info is not None:
    clobbered = set().union(*(clobbers(op) for op in _leaf_ops(ops))) if clobbers is not None else set()
    info["free"] = [r for r in PIN_REGS if r not in set(regs.values()) | clobbered | set(reserved)]
  frame = ((len(spill) * 4) + 15) & ~15
  if frame:
    assert frame <= 2048, f"LDM spill frame ({frame} B) exceeds 2048 B"
    a.emit(isa.addi(rd=SP, rs1=SP, imm=-frame))
  if layout.ctrl_end > fw.CTRL_BASE: a.pin(GP_L1, fw.CTRL_BASE + 0x800)
  if mmio_base is not None: a.pin(GP_MMIO, mmio_base)
  if info is not None: info["bases"] = [b for b, _ in a.bases]
  for val, r in (pins or {}).items(): a.pin(r, val)
  if prologue is not None: prologue(a)

  uses = _use_counts(ops)
  fused = None   # (branch, rs1, rs2) that skips the next If's then-body, set by a fused compare

  def walk(seq: list):
    nonlocal fused
    i, n = 0, len(seq)
    while i < n:
      if lower_seq is not None and fused is None and (consumed := lower_seq(a, seq, i)):
        i += consumed
        continue
      op = seq[i]; i += 1
      if isinstance(op, ir.SImm):
        rd = a.dst_reg(op.dst.id, T2)
        a.li(rd, op.val)
        a.commit_dst(op.dst.id, rd)
      elif isinstance(op, ir.SMov):
        rd = a.dst_reg(op.dst.id, T2)
        if isinstance(op.val, int): a.li(rd, op.val)
        else:
          rs = a.reg(op.val, T0)
          if rs != rd: a.emit(isa.addi(rd=rd, rs1=rs, imm=0))
        a.commit_dst(op.dst.id, rd)
      elif isinstance(op, ir.SArg):
        rd = a.dst_reg(op.dst.id, T2)
        a.emit(isa.lw(rd=rd, rs1=a.args, imm=op.offset))
        a.commit_dst(op.dst.id, rd)
      elif isinstance(op, ir.SCore):
        rd = a.dst_reg(op.dst.id, T2)
        a.emit(isa.lw(rd=rd, rs1=ZERO, imm=CORE_ADDR[op.field]))
        a.commit_dst(op.dst.id, rd)
      elif isinstance(op, ir.SBin) and op.op in _SKIP_IF and i < n and isinstance(seq[i], ir.If) and seq[i].cond is op.dst \
          and uses[op.dst.id] == 1:
        fn, swap = _SKIP_IF[op.op]
        x, y = (op.b, op.a) if swap else (op.a, op.b)
        fused = (fn, a.reg(x, T0), a.reg(y, T1))
      elif isinstance(op, ir.SBin):
        rd = a.dst_reg(op.dst.id, T2)
        _emit_sbin(a, op, rd, nonneg)
        a.commit_dst(op.dst.id, rd)
      elif isinstance(op, ir.SLd):
        is_prod = layout.cb_prod_role.get(op.buf.name) == role
        b, imm = _l1_scalar_addr(a, op.buf, op.off, layout, is_prod=is_prod, role=role)
        rd = a.dst_reg(op.dst.id, T2)
        a.emit((isa.lhu if op.width == 16 else isa.lw)(rd=rd, rs1=b, imm=imm))
        a.commit_dst(op.dst.id, rd)
      elif isinstance(op, ir.SSt):
        b, imm = _l1_scalar_addr(a, op.buf, op.off, layout, is_prod=True, role=role)
        v = a.reg(op.val, T1)
        a.emit((isa.sh if op.width == 16 else isa.sw)(rs1=b, rs2=v, imm=imm))
      elif isinstance(op, ir.Loop):
        if flow is not None: flow.hoist_loop(a, op)   # emits loop-invariant config, then st.loop_enter()
        iv_d = a.dst_reg(op.iv.id, T1)
        if isinstance(op.start, int): a.li(iv_d, op.start)
        else:
          rs = a.reg(op.start, T0)
          if rs != iv_d: a.emit(isa.addi(rd=iv_d, rs1=rs, imm=0))
        a.commit_dst(op.iv.id, iv_d)
        l_top, l_end = a.new_label("loop"), a.new_label("lend")
        lo, hi = (op.start, op.end) if op.step > 0 else (op.end, op.start)
        if not (isinstance(lo, int) and isinstance(hi, int) and lo < hi):   # trip count may be 0: guard once
          a.j_cond(isa.bge, *((a.reg(op.iv, T1), a.reg(op.end, T0)) if op.step > 0 else (a.reg(op.end, T0), a.reg(op.iv, T1))), l_end)
        a.label(l_top)
        walk(op.body)
        if flow is not None: flow.st.loop_back(a)
        iv = a.reg(op.iv, T1)
        if -2048 <= op.step < 2048: a.emit(isa.addi(rd=iv, rs1=iv, imm=op.step))
        else: a.li(T0, op.step); a.emit(isa.add(rd=iv, rs1=iv, rs2=T0))
        a.commit_dst(op.iv.id, iv)
        end_r = a.reg(op.end, T0)
        a.j_cond(isa.blt, *((iv, end_r) if op.step > 0 else (end_r, iv)), l_top)
        a.label(l_end)
        if flow is not None: flow.st.loop_exit()
      elif isinstance(op, ir.If):
        if not op.cond.mut and not op.else_body:   # merge `if c: A` `if c: B` -> `if c: A; B` (c is immutable)
          while i < n and isinstance(seq[i], ir.If) and seq[i].cond is op.cond and not seq[i].else_body:
            op = ir.If(op.cond, op.then_body + seq[i].then_body); i += 1
        if flow is not None: flow.st.if_enter()
        l_else, l_end = a.new_label("else"), a.new_label("endif")
        a.j_cond(*(fused or (isa.beq, a.reg(op.cond, T0), ZERO)), l_else if op.else_body else l_end)
        fused = None
        walk(op.then_body)
        if op.else_body:
          a.j(l_end)
          a.label(l_else)
          if flow is not None: flow.st.else_enter()
          walk(op.else_body)
        a.label(l_end)
        if flow is not None: flow.st.if_exit()
      elif isinstance(op, ir.SyncSet):
        r = sf_addr(a, layout, op.flag, op.idx, T0, T1)
        v = a.reg(op.val, T1)
        a.emit(isa.fence())
        a.emit(isa.sw(rs1=r, rs2=v, imm=0))
        a.emit(isa.fence())
      elif isinstance(op, ir.Wait):
        _emit_wait(a, op, layout)
      elif isinstance(op, ir.CbOp):
        _emit_cb(a, op, layout)
      else:
        lower_op(a, op)

  walk(ops)
  if frame:
    a.emit(isa.addi(rd=SP, rs1=SP, imm=frame))
  if a.helpers:
    l_ret = a.new_label("ret_stub")
    a.j(l_ret)
    for name, fn in a.helpers.items():
      a.label(name)
      fn(a)
      a.ret()
    a.label(l_ret)
  return a.finish()

def sf_addr(a: RvAsm, layout: Layout, flag: ir.SFlag, idx: ir.Scalar, rd: int, tmp: int) -> int:
  """rd = address of flag[idx] (16 B apart); clobbers tmp."""
  base = layout.sf_addr[flag.name]
  if isinstance(idx, int): a.li(rd, base + idx * 16)
  else:
    a.emit(isa.slli(rd=rd, rs1=a.reg(idx, rd), shamt=4))
    a.emit(isa.add(rd=rd, rs1=rd, rs2=a.const(base, tmp)))
  return rd

def _emit_sbin(a: RvAsm, op: ir.SBin, rd: int, nonneg: set[int]):
  lhs, rhs, kind = op.a, op.b, op.op
  if kind in ("add", "mul", "and", "or", "xor") and isinstance(lhs, int) and isinstance(rhs, ir.SVal):
    lhs, rhs = rhs, lhs
  if isinstance(rhs, int):
    ra = a.reg(lhs, T0)
    if kind == "add" and -2048 <= rhs < 2048: a.emit(isa.addi(rd=rd, rs1=ra, imm=rhs)); return
    if kind == "sub" and -2047 <= rhs <= 2048: a.emit(isa.addi(rd=rd, rs1=ra, imm=-rhs)); return
    if kind == "and" and -2048 <= rhs < 2048: a.emit(isa.andi(rd=rd, rs1=ra, imm=rhs)); return
    if kind == "or" and -2048 <= rhs < 2048: a.emit(isa.ori(rd=rd, rs1=ra, imm=rhs)); return
    if kind == "xor" and -2048 <= rhs < 2048: a.emit(isa.xori(rd=rd, rs1=ra, imm=rhs)); return
    if kind == "shl" and 0 <= rhs < 32: a.emit(isa.slli(rd=rd, rs1=ra, shamt=rhs)); return
    if kind == "shr" and 0 <= rhs < 32: a.emit(isa.srli(rd=rd, rs1=ra, shamt=rhs)); return
    if kind == "lt" and -2048 <= rhs < 2048: a.emit(isa.slti(rd=rd, rs1=ra, imm=rhs)); return
    if kind == "ge" and -2048 <= rhs < 2048: a.emit(isa.slti(rd=rd, rs1=ra, imm=rhs)); a.emit(isa.xori(rd=rd, rs1=rd, imm=1)); return
    if kind == "mul" and rhs > 0 and (rhs & (rhs - 1)) == 0: a.emit(isa.slli(rd=rd, rs1=ra, shamt=rhs.bit_length() - 1)); return
    lhs_nn = (isinstance(lhs, int) and lhs >= 0) or (isinstance(lhs, ir.SVal) and lhs.id in nonneg)
    if lhs_nn and rhs > 0 and (rhs & (rhs - 1)) == 0:
      if kind == "div": a.emit(isa.srli(rd=rd, rs1=ra, shamt=rhs.bit_length() - 1)); return
      if kind == "rem":
        mask = rhs - 1
        if mask < 2048: a.emit(isa.andi(rd=rd, rs1=ra, imm=mask))
        else: a.li(T1, mask); a.emit(isa.and_(rd=rd, rs1=ra, rs2=T1))
        return
  ra, rb = a.reg(lhs, T0), a.reg(rhs, T1)
  if kind in _BIN_R: a.emit(_BIN_R[kind](rd=rd, rs1=ra, rs2=rb))
  elif kind == "eq": a.emit(isa.sub(rd=rd, rs1=ra, rs2=rb)); a.emit(isa.sltiu(rd=rd, rs1=rd, imm=1))
  elif kind == "ne": a.emit(isa.sub(rd=rd, rs1=ra, rs2=rb)); a.emit(isa.sltu(rd=rd, rs1=ZERO, rs2=rd))
  elif kind == "gt": a.emit(isa.slt(rd=rd, rs1=rb, rs2=ra))
  elif kind == "le": a.emit(isa.slt(rd=rd, rs1=rb, rs2=ra)); a.emit(isa.xori(rd=rd, rs1=rd, imm=1))
  elif kind == "ge": a.emit(isa.slt(rd=rd, rs1=ra, rs2=rb)); a.emit(isa.xori(rd=rd, rs1=rd, imm=1))
  else: raise ValueError(f"unknown scalar op {kind}")

def _emit_wait(a: RvAsm, op: ir.Wait, layout: Layout):
  r = sf_addr(a, layout, op.flag, op.idx, T0, T1)
  v = a.reg(op.val, T2)   # loop-invariant: load once, not per spin
  l_spin = a.new_label("wait")
  a.label(l_spin)
  a.emit(isa.fence())
  a.emit(isa.lw(rd=T1, rs1=r, imm=0))
  if op.mode is ir.WaitMode.EQ: a.branch(isa.bne, T1, v, l_spin)
  else: a.branch(isa.blt, T1, v, l_spin)
  a.emit(isa.fence())
  if op.mode is ir.WaitMode.DEC:
    a.emit(isa.sub(rd=T1, rs1=T1, rs2=v))
    a.emit(isa.sw(rs1=r, rs2=T1, imm=0))
    a.emit(isa.fence())

def _emit_cb(a: RvAsm, op: ir.CbOp, layout: Layout):
  """Byte FIFO: prod / cons[i] count bytes. reserve: spin while used > ring - n; wait: spin while used < n."""
  addr, ring = layout.cb_addr[op.buf.name], op.buf.ring
  n = op.buf.unit if op.n is None else op.n
  def n_reg(rd: int) -> int:   # rd = n (T0 is free once the counters are loaded)
    if isinstance(n, int): a.li(rd, n); return rd
    return a.reg(n, rd)
  def bump(off: int):
    a.emit(isa.fence())
    a.lw_abs(T1, addr + off, T0)
    if isinstance(n, int) and n < 2048: a.emit(isa.addi(rd=T1, rs1=T1, imm=n))
    else: a.emit(isa.add(rd=T1, rs1=T1, rs2=n_reg(T2)))
    a.sw_abs(addr + off, T1, T0)
    a.emit(isa.fence())
  if op.kind == "reserve":
    for coff in layout.cb_cons_offsets(op.buf.name):
      l_spin = a.new_label("cb_res")
      a.label(l_spin)
      a.emit(isa.fence())
      a.lw_abs(T1, addr, T0)             # prod
      a.lw_abs(T2, addr + coff, T0)      # cons[i]
      a.emit(isa.sub(rd=T1, rs1=T1, rs2=T2))
      if isinstance(n, int): a.li(T2, ring - n)
      else: a.li(T0, ring); a.emit(isa.sub(rd=T2, rs1=T0, rs2=n_reg(T2)))
      a.branch(isa.bltu, T2, T1, l_spin)                                   # full while used > ring - n
  elif op.kind == "push": bump(0)
  elif op.kind == "wait":
    coff = layout.cb_cons_offset(op.buf.name, op.role)
    l_spin = a.new_label("cb_wait")
    a.label(l_spin)
    a.emit(isa.fence())
    a.lw_abs(T1, addr, T0)             # prod
    a.lw_abs(T2, addr + coff, T0)      # cons[role]
    a.emit(isa.sub(rd=T1, rs1=T1, rs2=T2))
    a.branch(isa.bltu, T1, n_reg(T2), l_spin)                              # empty while used < n
    a.emit(isa.fence())
  elif op.kind == "pop": bump(layout.cb_cons_offset(op.buf.name, op.role))

