"""Minimal RV32IM + inline Tensix emitter with linear-scan scalar register allocation and label patching."""
from __future__ import annotations
import struct
from collections.abc import Callable
from .. import fw
from . import ir, isa
from .split import Layout

# Register convention on all 5 cores (worker.c enters with a0=x10 = dispatch slot, falls into RET_STUB):
# GP_L1 (x3/gp) pins hot L1 control base (CTRL_BASE + 0x800); GP_MMIO (x4/tp) pins NIU or INSTRN_BUF base.
ZERO, RA, SP, GP_L1, GP_MMIO, T0, T1, T2, A0 = 0, 1, 2, 3, 4, 5, 6, 7, 10
ALLOC_REGS = (1, 2, 8, 9, *range(11, 32))  # 25 allocatable GPRs (the firmware keeps nothing in registers across a kernel)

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

def alloc_scalars(ops: list, pool: tuple[int, ...] = ALLOC_REGS,
                  clobbers: Callable[[object], tuple[int, ...]] | None = None) -> tuple[dict[int, int], dict[int, int]]:
  """Linear-scan GPR allocator with automatic LDM stack spilling when register pressure exceeds `pool`.
  Returns (reg_of, spill_of). When everything fits in `pool`, spill_of is empty and SP stays allocatable."""
  pos, first_def, last_use = [0], {}, {}
  clob_at: list[tuple[int, frozenset[int]]] = []
  def scan(seq: list, loop_ends: list[int]):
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
        scan(op.body, loop_ends + [start_idx])
        end_p = pos[0]
        last_use[op.iv.id] = max(last_use.get(op.iv.id, end_p), end_p)
        if isinstance(op.end, ir.SVal): last_use[op.end.id] = max(last_use.get(op.end.id, end_p), end_p)
        # Any value defined before this loop and used inside must stay live until loop exit
        for sid, u in list(last_use.items()):
          if first_def.get(sid, end_p) < start_idx and u >= start_idx:
            last_use[sid] = max(u, end_p)
      elif isinstance(op, ir.If):
        last_use[op.cond.id] = max(last_use.get(op.cond.id, p), p)
        scan(op.then_body, loop_ends)
        scan(op.else_body, loop_ends)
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
  scan(ops, [])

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

  if (res := try_alloc(pool, allow_spill=False)) is not None:
    return res
  res = try_alloc(tuple(r for r in pool if r != SP), allow_spill=True)
  assert res is not None
  return res

class RvAsm:
  """Two-pass RV32IM + inline Tensix assembler with pinned GP_L1 / GP_MMIO fast-base addressing and LDM spills."""
  def __init__(self, regs: dict[int, int] | None = None, gp_l1: int | None = None, gp_mmio: int | None = None,
               spill: dict[int, int] | None = None):
    self.words: list[int] = []
    self.labels: dict[str, int] = {}
    self.fixups: list[tuple[int, str, Callable[[int], int]]] = []
    self.helpers: dict[str, Callable[[RvAsm], None]] = {}
    self.regs = regs or {}
    self.spill = spill or {}
    self.gp_l1, self.gp_mmio = gp_l1, gp_mmio
    self._lid = 0

  def new_label(self, prefix: str = "L") -> str: self._lid += 1; return f"{prefix}_{self._lid}"
  def emit(self, w: int): self.words.append(int(w) & 0xFFFFFFFF)
  def tt(self, w: int): self.words.append(isa.inline(int(w)))
  def label(self, name: str): self.labels[name] = len(self.words)
  def j(self, target: str): self.fixups.append((len(self.words), target, lambda off: isa.jal(rd=0, imm=off))); self.words.append(0)
  def call(self, target: str): self.fixups.append((len(self.words), target, lambda off: isa.jal(rd=RA, imm=off))); self.words.append(0)
  def ret(self): self.emit(isa.jalr(rd=ZERO, rs1=RA, imm=0))
  def require_helper(self, name: str, emit_fn: Callable[[RvAsm], None]) -> str:
    if name not in self.helpers: self.helpers[name] = emit_fn
    return name
  def branch(self, fn, rs1: int, rs2: int, target: str):
    self.fixups.append((len(self.words), target, lambda off, f=fn, a=rs1, b=rs2: f(rs1=a, rs2=b, imm=off))); self.words.append(0)
  def j_cond(self, fn, rs1: int, rs2: int, target: str):
    """Long-range conditional jump (±1 MiB via inverted branch + jal) for structured Loop/If bodies."""
    self.emit(_INV_BRANCH[fn](rs1=rs1, rs2=rs2, imm=8))
    self.j(target)

  def li(self, rd: int, val: int):
    val &= 0xFFFFFFFF
    if self.gp_l1 is not None and -2048 <= val - self.gp_l1 < 2048:
      self.emit(isa.addi(rd=rd, rs1=GP_L1, imm=val - self.gp_l1)); return
    if self.gp_mmio is not None and -2048 <= val - self.gp_mmio < 2048:
      self.emit(isa.addi(rd=rd, rs1=GP_MMIO, imm=val - self.gp_mmio)); return
    lo = (val & 0xFFF) - ((val & 0x800) << 1)
    hi = ((val - lo) >> 12) & 0xFFFFF
    if hi: self.emit(isa.lui(rd=rd, imm=hi))
    if lo or not hi: self.emit(isa.addi(rd=rd, rs1=rd if hi else ZERO, imm=lo))

  def base_off(self, addr: int, tmp: int) -> tuple[int, int]:
    """Resolve constant address to (base_reg, imm12) in 0 extra insns if near 0/GP_L1/GP_MMIO, else 1 lui."""
    addr &= 0xFFFFFFFF
    if 0 <= addr < 2048: return ZERO, addr
    if self.gp_l1 is not None and -2048 <= addr - self.gp_l1 < 2048: return GP_L1, addr - self.gp_l1
    if self.gp_mmio is not None and -2048 <= addr - self.gp_mmio < 2048: return GP_MMIO, addr - self.gp_mmio
    lo = (addr & 0xFFF) - ((addr & 0x800) << 1)
    hi = ((addr - lo) >> 12) & 0xFFFFF
    if hi: self.emit(isa.lui(rd=tmp, imm=hi)); return tmp, lo
    return ZERO, lo

  def lw_abs(self, rd: int, addr: int, tmp: int = T0):
    b, off = self.base_off(addr, tmp); self.emit(isa.lw(rd=rd, rs1=b, imm=off))

  def sw_abs(self, addr: int, rs: int, tmp: int = T0):
    b, off = self.base_off(addr, tmp); self.emit(isa.sw(rs1=b, rs2=rs, imm=off))

  def reg(self, v: ir.Scalar, tmp: int) -> int:
    if isinstance(v, ir.SVal):
      if v.id in self.regs: return self.regs[v.id]
      self.emit(isa.lw(rd=tmp, rs1=SP, imm=self.spill[v.id]))
      return tmp
    if v == 0: return ZERO
    self.li(tmp, v)
    return tmp

  def dst_reg(self, sid: int, tmp: int) -> int:
    return self.regs[sid] if sid in self.regs else tmp

  def commit_dst(self, sid: int, r: int):
    if sid not in self.regs:
      self.emit(isa.sw(rs1=SP, rs2=r, imm=self.spill[sid]))

  def addr_reg(self, base: int, off: ir.Scalar, tmp: int) -> int:
    if isinstance(off, int): self.li(tmp, base + off); return tmp
    r = self.reg(off, T2)
    self.li(tmp, base)
    self.emit(isa.add(rd=tmp, rs1=tmp, rs2=r))
    return tmp

  def finish(self) -> bytes:
    for idx, target, make in self.fixups:
      off = (self.labels[target] - idx) * 4
      self.words[idx] = int(make(off)) & 0xFFFFFFFF
    return struct.pack(f"<{len(self.words)}I", *self.words)

def _collect_nonneg(ops: list) -> set[int]:
  """Provably non-negative 32-bit scalar IDs (safe for unsigned power-of-2 div/rem -> srli/andi)."""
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

def _l1_scalar_addr(a: RvAsm, buf: ir.L1Buf, off: ir.Scalar, layout: Layout, is_prod: bool,
                    role: ir.Role | None = None) -> tuple[int, int]:
  """Resolve L1 scalar load/store address (base_reg, imm12), including CB ring offset when depth > 1."""
  if buf.depth > 1 and buf.name in layout.cb_addr:
    a.addr_reg(layout.l1_addr[buf.name], off, T0)
    a.lw_abs(T1, layout.cb_addr[buf.name] + (0 if is_prod else layout.cb_cons_offset(buf.name, role)), T2)
    if buf.depth & (buf.depth - 1) == 0:
      a.emit(isa.andi(rd=T1, rs1=T1, imm=buf.depth - 1))
    else:
      a.li(T2, buf.depth); a.emit(isa.remu(rd=T1, rs1=T1, rs2=T2))
    stride = (buf.nbytes + 63) & ~63
    if stride & (stride - 1) == 0:
      a.emit(isa.slli(rd=T1, rs1=T1, shamt=stride.bit_length() - 1))
    else:
      a.li(T2, stride); a.emit(isa.mul(rd=T1, rs1=T1, rs2=T2))
    a.emit(isa.add(rd=T0, rs1=T0, rs2=T1))
    return T0, 0
  if isinstance(off, int): return a.base_off(layout.l1_addr[buf.name] + off, T0)
  return a.addr_reg(layout.l1_addr[buf.name], off, T0), 0

def emit_role(ops: list, layout: Layout, lower_op: Callable[[RvAsm, object], None] | None = None, *,
              prologue: Callable[[RvAsm], None] | None = None,
              alloc_regs: tuple[int, ...] = ALLOC_REGS,
              clobbers: Callable[[object], tuple[int, ...]] | None = None,
              lower_seq: Callable[[RvAsm, list, int], int] | None = None,
              mmio_base: int | None = None,
              on_cf: Callable[[], None] | None = None,
              on_loop: Callable[[RvAsm, ir.Loop], None] | None = None,
              role: ir.Role | None = None) -> bytes:
  """Lower one role's structured op list to RV32IM + inline Tensix machine code."""
  if not ops: return b""
  regs, spill = alloc_scalars(ops, alloc_regs, clobbers)
  nonneg = _collect_nonneg(ops)
  gp_l1 = fw.CTRL_BASE + 0x800 if layout.ctrl_end > fw.CTRL_BASE else None
  a = RvAsm(regs, spill=spill)
  frame = ((len(spill) * 4) + 15) & ~15
  if frame:
    assert frame <= 2048, f"LDM spill frame ({frame} B) exceeds 2048 B"
    a.emit(isa.addi(rd=SP, rs1=SP, imm=-frame))
  if gp_l1 is not None:
    a.li(GP_L1, gp_l1)
    a.gp_l1 = gp_l1
  if mmio_base is not None:
    a.li(GP_MMIO, mmio_base)
    a.gp_mmio = mmio_base
  if prologue is not None: prologue(a)

  def walk(seq: list):
    i, n = 0, len(seq)
    while i < n:
      if lower_seq is not None and (consumed := lower_seq(a, seq, i)):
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
        a.emit(isa.lw(rd=rd, rs1=A0, imm=op.offset))
        a.commit_dst(op.dst.id, rd)
      elif isinstance(op, ir.SCore):
        rd = a.dst_reg(op.dst.id, T2)
        a.emit(isa.lw(rd=rd, rs1=ZERO, imm=CORE_ADDR[op.field]))
        a.commit_dst(op.dst.id, rd)
      elif isinstance(op, ir.SBin):
        rd = a.dst_reg(op.dst.id, T2)
        _emit_sbin(a, op, rd, nonneg)
        a.commit_dst(op.dst.id, rd)
      elif isinstance(op, ir.SLd):
        is_prod = role is not None and layout.cb_prod_role.get(op.buf.name) == role
        b, imm = _l1_scalar_addr(a, op.buf, op.off, layout, is_prod=is_prod, role=role)
        rd = a.dst_reg(op.dst.id, T2)
        a.emit((isa.lhu if op.width == 16 else isa.lw)(rd=rd, rs1=b, imm=imm))
        a.commit_dst(op.dst.id, rd)
      elif isinstance(op, ir.SSt):
        b, imm = _l1_scalar_addr(a, op.buf, op.off, layout, is_prod=True, role=role)
        v = a.reg(op.val, T1)
        a.emit((isa.sh if op.width == 16 else isa.sw)(rs1=b, rs2=v, imm=imm))
      elif isinstance(op, ir.Loop):
        if on_loop is not None: on_loop(a, op)
        elif on_cf is not None: on_cf()
        iv_d = a.dst_reg(op.iv.id, T1)
        if isinstance(op.start, int): a.li(iv_d, op.start)
        else:
          rs = a.reg(op.start, T0)
          if rs != iv_d: a.emit(isa.addi(rd=iv_d, rs1=rs, imm=0))
        a.commit_dst(op.iv.id, iv_d)
        l_top, l_end = a.new_label("loop"), a.new_label("lend")
        a.label(l_top)
        iv = a.reg(op.iv, T1)
        end_r = a.reg(op.end, T0)
        if op.step > 0: a.j_cond(isa.bge, iv, end_r, l_end)
        else: a.j_cond(isa.bge, end_r, iv, l_end)
        walk(op.body)
        iv = a.reg(op.iv, T1)
        if -2048 <= op.step < 2048: a.emit(isa.addi(rd=iv, rs1=iv, imm=op.step))
        else: a.li(T0, op.step); a.emit(isa.add(rd=iv, rs1=iv, rs2=T0))
        a.commit_dst(op.iv.id, iv)
        a.j(l_top)
        a.label(l_end)
        if on_cf is not None: on_cf()
      elif isinstance(op, ir.If):
        if on_cf is not None: on_cf()
        l_else, l_end = a.new_label("else"), a.new_label("endif")
        a.j_cond(isa.beq, a.reg(op.cond, T0), ZERO, l_else if op.else_body else l_end)
        walk(op.then_body)
        if op.else_body:
          a.j(l_end)
          a.label(l_else)
          if on_cf is not None: on_cf()
          walk(op.else_body)
        a.label(l_end)
        if on_cf is not None: on_cf()
      elif isinstance(op, ir.SyncSet):
        r = _sf_addr(a, layout, op.flag, op.idx, T0, T1)
        v = a.reg(op.val, T1)
        a.emit(isa.fence())
        a.emit(isa.sw(rs1=r, rs2=v, imm=0))
        a.emit(isa.fence())
      elif isinstance(op, ir.Wait):
        _emit_wait(a, op, layout)
      elif isinstance(op, ir.CbOp):
        _emit_cb(a, op, layout)
      elif lower_op is not None:
        lower_op(a, op)
      else:
        raise NotImplementedError(f"no emitter for {op}")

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

def _sf_addr(a: RvAsm, layout: Layout, flag: ir.SFlag, idx: ir.Scalar, rd: int, tmp: int) -> int:
  base = layout.sf_addr[flag.name]
  if isinstance(idx, int): a.li(rd, base + idx * 16)
  else:
    a.emit(isa.slli(rd=rd, rs1=a.reg(idx, tmp), shamt=4))
    a.li(tmp, base); a.emit(isa.add(rd=rd, rs1=rd, rs2=tmp))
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
  r = _sf_addr(a, layout, op.flag, op.idx, T0, T1)
  l_spin = a.new_label("wait")
  a.label(l_spin)
  a.emit(isa.fence())
  a.emit(isa.lw(rd=T1, rs1=r, imm=0))
  v = a.reg(op.val, T2)
  if op.mode is ir.WaitMode.EQ: a.branch(isa.bne, T1, v, l_spin)
  else: a.branch(isa.blt, T1, v, l_spin)
  a.emit(isa.fence())
  if op.mode is ir.WaitMode.DEC:
    a.emit(isa.sub(rd=T1, rs1=T1, rs2=v))
    a.emit(isa.sw(rs1=r, rs2=T1, imm=0))
    a.emit(isa.fence())

def _emit_cb(a: RvAsm, op: ir.CbOp, layout: Layout):
  """Monotonic L1 ring counter handoff: prod at cb_addr+0, cons[i] at cb_addr+16*(1+i) (1-insn lw/sw via GP_L1)."""
  addr = layout.cb_addr[op.buf.name]
  if op.kind == "reserve":
    for coff in layout.cb_cons_offsets(op.buf.name):
      l_spin = a.new_label("cb_res")
      a.label(l_spin)
      a.emit(isa.fence())
      a.lw_abs(T1, addr, T0)             # prod
      a.lw_abs(T2, addr + coff, T0)      # cons[i]
      a.emit(isa.sub(rd=T1, rs1=T1, rs2=T2))
      a.li(T2, op.buf.depth)
      a.branch(isa.bge, T1, T2, l_spin)
  elif op.kind == "push":
    a.emit(isa.fence())
    a.lw_abs(T1, addr, T0)
    a.emit(isa.addi(rd=T1, rs1=T1, imm=1))
    a.sw_abs(addr, T1, T0)
    a.emit(isa.fence())
  elif op.kind == "wait":
    coff = layout.cb_cons_offset(op.buf.name, op.role)
    l_spin = a.new_label("cb_wait")
    a.label(l_spin)
    a.emit(isa.fence())
    a.lw_abs(T1, addr, T0)             # prod
    a.lw_abs(T2, addr + coff, T0)      # cons[role]
    a.branch(isa.beq, T1, T2, l_spin)
    a.emit(isa.fence())
  elif op.kind == "pop":
    coff = layout.cb_cons_offset(op.buf.name, op.role)
    a.emit(isa.fence())
    a.lw_abs(T1, addr + coff, T0)
    a.emit(isa.addi(rd=T1, rs1=T1, imm=1))
    a.sw_abs(addr + coff, T1, T0)
    a.emit(isa.fence())
