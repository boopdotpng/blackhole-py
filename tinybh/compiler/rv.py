"""Minimal RV32IM + inline Tensix emitter with linear-scan scalar register allocation and label patching."""
from __future__ import annotations
import bisect, struct
from collections.abc import Callable
from tinygrad.uop.ops import Ops, UOp
from .. import fw
from . import isa
from .alloc import Layout
from .ttops import TTOps, Ring, Role, code, is_dst_reg, is_ring, is_tt, operands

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

SCALAR_OPS = {Ops.ADD: "add", Ops.SUB: "sub", Ops.MUL: "mul", Ops.TRUNCDIV: "div", Ops.TRUNCMOD: "rem", Ops.AND: "and",
              Ops.OR: "or", Ops.XOR: "xor", Ops.SHL: "shl", Ops.SHR: "shr", Ops.CMPLT: "lt", Ops.CMPNE: "ne", Ops.CMPEQ: "eq"}
_BIN_R = {
  "add": isa.add, "sub": isa.sub, "mul": isa.mul, "div": isa.div, "rem": isa.rem,
  "and": isa.and_, "or": isa.or_, "xor": isa.xor, "shl": isa.sll, "shr": isa.srl,
  "lt": isa.slt,
}

Scalar = UOp | int

def base(u: UOp) -> Scalar:
  """A scalar operand: the UOp holding it (CASTs and AFTERs are the same register), or its value if constant."""
  while u.op in (Ops.CAST, Ops.AFTER): u = u.src[0]
  return int(u.arg) if u.op is Ops.CONST else u

def defines(u: UOp) -> bool: return u.op in SCALAR_OPS or u.op in (Ops.SPECIAL, Ops.PARAM, Ops.RANGE)

def scalar_uses(u: UOp) -> list[UOp]:
  """The scalar registers u reads."""
  if u.op in SCALAR_OPS: srcs: tuple[UOp, ...] = u.src
  elif u.op in (Ops.RANGE, Ops.IF): srcs = u.src[:1]
  elif is_tt(u): srcs = tuple(o for o in operands(u) if not is_tt(o) and not is_ring(o) and not is_dst_reg(o))
  else: srcs = ()
  return [v for s in srcs if isinstance(v := base(s), UOp)]

def loop_ends(ops: list[UOp]) -> dict[int, int]:
  """Index of each RANGE -> index of its END."""
  out, open_ = {}, []
  for i, u in enumerate(ops):
    if u.op is Ops.RANGE: open_.append(i)
    elif u.op is Ops.END: out[open_.pop()] = i
  return out

def alloc_scalars(ops: list[UOp], clobbers: Callable[[UOp], tuple[int, ...]] | None = None,
                  reserved: tuple[int, ...] = ()) -> tuple[dict[UOp, int], dict[UOp, int]]:
  """Linear scan over one core's linear program: a register (or spill slot) for every scalar and loop counter."""
  first_def: dict[UOp, int] = {}
  last_use: dict[UOp, int] = {}
  clob_at: list[tuple[int, frozenset[int]]] = []
  loops: list[int] = []
  for p, u in enumerate(ops):
    if clobbers is not None and (cr := clobbers(u)): clob_at.append((p, frozenset(cr)))
    for v in scalar_uses(u): last_use[v] = max(last_use.get(v, p), p)
    if u.op is Ops.END:
      start, r = loops.pop(), u.src[1]
      # the counter and the bound are read at the back edge; anything from before the loop read in it lives to here
      for v in (r, b) if isinstance(b := base(r.src[0]), UOp) else (r,): last_use[v] = max(last_use.get(v, p), p)
      for v, e in list(last_use.items()):
        if first_def.get(v, p) < start and e >= start: last_use[v] = max(e, p)
    if defines(u) and u not in first_def: first_def[u] = p
    if u.op is Ops.RANGE: loops.append(p)

  order = {u: i for i, u in enumerate(first_def)}
  intervals = sorted((s, last_use.get(u, s), order[u], u) for u, s in first_def.items())
  all_clob = frozenset().union(*(c for _, c in clob_at))

  def try_alloc(reg_pool: tuple[int, ...], allow_spill: bool) -> tuple[dict[UOp, int], dict[UOp, int]] | None:
    active: list[tuple[int, int, int, UOp]] = []  # (end, reg, order, value)
    free = list(reg_pool)
    reg_of: dict[UOp, int] = {}
    spill_of: dict[UOp, int] = {}
    for s, e, _, v in intervals:
      active.sort(key=lambda x: x[:3])
      while active and active[0][0] < s:
        _, r, _, _ = active.pop(0)
        free.insert(0, r)
      banned = frozenset().union(*(c for p, c in clob_at if s <= p <= e))
      cands = [r for r in free if r not in banned]
      if not banned: cands.sort(key=lambda r: r not in all_clob)
      if cands:
        r = cands[0]; free.remove(r)
        reg_of[v] = r
        active.append((e, r, order[v], v))
        continue
      if not allow_spill: return None
      # Spill the active interval with the farthest end whose register is legal for `v`, else spill `v` itself.
      victims = [idx for idx, (_, ar, _, _) in enumerate(active) if ar not in banned]
      best = max(victims, key=lambda idx: active[idx][0]) if victims else -1
      if best >= 0 and active[best][0] > e:
        _, r, _, vv = active.pop(best)
        del reg_of[vv]
        spill_of[vv] = len(spill_of) * 4
        reg_of[v] = r
        active.append((e, r, order[v], v))
      else:
        spill_of[v] = len(spill_of) * 4
    return reg_of, spill_of

  pool = tuple(r for r in ALLOC_REGS if r not in reserved)
  if (res := try_alloc(pool, allow_spill=False)) is not None: return res
  res = try_alloc(tuple(r for r in pool if r != SP), allow_spill=True)
  assert res is not None
  return res

class RvAsm:
  """Two-pass RV32IM + inline Tensix assembler with pinned GP_L1 / GP_MMIO fast-base addressing and LDM spills."""
  def __init__(self, regs: dict[UOp, int] | None = None, spill: dict[UOp, int] | None = None,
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

  def reg(self, v: Scalar, tmp: int) -> int:
    if isinstance(v, UOp): v = base(v)
    if isinstance(v, UOp):
      if v in self.regs: return self.regs[v]
      self.emit(isa.lw(rd=tmp, rs1=SP, imm=self.spill[v]))
      return tmp
    return self.const(v, tmp)

  def dst_reg(self, u: UOp, tmp: int) -> int:
    return self.regs[u] if u in self.regs else tmp

  def commit_dst(self, u: UOp, r: int):
    if u not in self.regs:
      self.emit(isa.sw(rs1=SP, rs2=r, imm=self.spill[u]))

  def addr_reg(self, base_addr: int, off: Scalar, tmp: int) -> int:
    if isinstance(off, UOp): off = base(off)
    if isinstance(off, int): self.li(tmp, base_addr + off); return tmp
    r = self.reg(off, T2)
    self.emit(isa.add(rd=tmp, rs1=self.const(base_addr, tmp), rs2=r))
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
_SKIP_IF = {"eq": (isa.bne, False), "ne": (isa.beq, False), "lt": (isa.bge, False)}

def _mod(a: RvAsm, r: int, m: int, tmp: int):
  """r %= m (unsigned; m a power of two when the counter may wrap 2^32)."""
  if m & (m - 1) == 0:
    if m - 1 < 2048: a.emit(isa.andi(rd=r, rs1=r, imm=m - 1))
    else: a.li(tmp, m - 1); a.emit(isa.and_(rd=r, rs1=r, rs2=tmp))
  else: a.li(tmp, m); a.emit(isa.remu(rd=r, rs1=r, rs2=tmp))

def l1_ptr(a: RvAsm, layout: Layout, ring: Ring, off: Scalar, rd: int, role: Role | None = None) -> int:
  """rd = address of `ring + off` in its current slot: the producer's when `role` is None, else that consumer's.
  Clobbers T1, T2 (and T0 unless rd is T0)."""
  a.addr_reg(layout.l1_addr[ring.name], off, rd)
  if ring.depth > 1:
    tmp = T2 if rd == T0 else T0
    a.lw_abs(T1, layout.cb_addr[ring.name] + (0 if role is None else layout.cb_cons_offset(ring.name, role)), tmp)
    _mod(a, T1, ring.ring, T2)   # byte counter -> offset in the ring
    a.emit(isa.add(rd=rd, rs1=rd, rs2=T1))
  return rd

def emit_role(ops: list[UOp], layout: Layout, lower_op: Callable[[RvAsm, UOp], None], *,
              prologue: Callable[[RvAsm], None] | None = None,
              clobbers: Callable[[UOp], tuple[int, ...]] | None = None,
              lower_seq: Callable[[RvAsm, list, int], int] | None = None,
              mmio_base: int | None = None,
              flow=None,
              role: Role,
              calls_fw: bool = False,
              pins: dict[int, int] | None = None,
              info: dict | None = None) -> bytes:
  """One core's image from its linear program (scalars, RANGE / END, IF / ENDIF, instructions). `info` (a dict)
  collects every constant request and the registers left free by allocation, for choose_pins; `pins` ({value: reg})
  are loaded once in the prologue. `calls_fw`: the image calls the firmware."""
  if not ops: return b""
  reserved = (SP, S1) if calls_fw else ()
  regs, spill = alloc_scalars(ops, clobbers, reserved)
  a = RvAsm(regs, spill=spill, uses=None if info is None else info.setdefault("uses", []))
  if calls_fw:
    a.emit(isa.addi(rd=S1, rs1=A0, imm=0))
    a.args = S1
  if info is not None:
    clobbered = set().union(*(clobbers(u) for u in ops)) if clobbers is not None else set()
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

  uses: dict[UOp, int] = {}
  for u in ops:
    for v in scalar_uses(u): uses[v] = uses.get(v, 0) + 1
  ends = loop_ends(ops)
  labels: list[tuple[str, str]] = []   # per open loop: (top, end); per open if: (end, "")
  fused = None   # (branch, rs1, rs2) that skips the next IF's body, set by a compare only it reads
  i, n = 0, len(ops)
  while i < n:
    if lower_seq is not None and fused is None and (consumed := lower_seq(a, ops, i)):
      i += consumed
      continue
    u = ops[i]; i += 1
    if u.op is Ops.PARAM:
      rd = a.dst_reg(u, T2)
      a.emit(isa.lw(rd=rd, rs1=a.args, imm=8 * u.arg.slot))
      a.commit_dst(u, rd)
    elif u.op is Ops.SPECIAL:
      rd = a.dst_reg(u, T2)
      a.emit(isa.lw(rd=rd, rs1=ZERO, imm=CORE_ADDR[{"core_id": "id", "core_x": "x", "core_y": "y"}[u.arg]]))
      a.commit_dst(u, rd)
    elif u.op in SCALAR_OPS:
      kind = SCALAR_OPS[u.op]
      if kind in _SKIP_IF and i < n and ops[i].op is Ops.IF and base(ops[i].src[0]) is u and uses.get(u) == 1:
        fn, swap = _SKIP_IF[kind]
        x, y = (u.src[1], u.src[0]) if swap else (u.src[0], u.src[1])
        fused = (fn, a.reg(x, T0), a.reg(y, T1))
      else:
        rd = a.dst_reg(u, T2)
        _emit_sbin(a, kind, base(u.src[0]), base(u.src[1]), rd)
        a.commit_dst(u, rd)
    elif u.op is Ops.RANGE:
      if flow is not None: flow.hoist_loop(a, ops[i:ends[i - 1]])   # emits loop-invariant config, then st.loop_enter()
      iv = a.dst_reg(u, T1)
      a.li(iv, 0)
      a.commit_dst(u, iv)
      top, end = a.new_label("loop"), a.new_label("lend")
      if not (isinstance(b := base(u.src[0]), int) and b > 0):   # trip count may be 0: guard once
        a.j_cond(isa.bge, a.reg(u, T1), a.reg(u.src[0], T0), end)
      a.label(top)
      labels.append((top, end))
    elif u.op is Ops.END:
      top, end = labels.pop()
      r = u.src[1]
      if flow is not None: flow.st.loop_back(a)
      iv = a.reg(r, T1)
      a.emit(isa.addi(rd=iv, rs1=iv, imm=1))
      a.commit_dst(r, iv)
      a.j_cond(isa.blt, iv, a.reg(r.src[0], T0), top)
      a.label(end)
      if flow is not None: flow.st.loop_exit()
    elif u.op is Ops.IF:
      if flow is not None: flow.st.if_enter()
      end = a.new_label("endif")
      a.j_cond(*(fused or (isa.beq, a.reg(u.src[0], T0), ZERO)), end)
      fused = None
      labels.append((end, ""))
    elif u.op is Ops.ENDIF:
      a.label(labels.pop()[0])
      if flow is not None: flow.st.if_exit()
    elif is_tt(u) and code(u) in _RING_KIND: _emit_ring(a, u, layout, role)
    else: lower_op(a, u)

  if frame: a.emit(isa.addi(rd=SP, rs1=SP, imm=frame))
  if a.helpers:
    l_ret = a.new_label("ret_stub")
    a.j(l_ret)
    for name, fn in a.helpers.items():
      a.label(name)
      fn(a)
      a.ret()
    a.label(l_ret)
  return a.finish()

def _emit_sbin(a: RvAsm, kind: str, lhs: Scalar, rhs: Scalar, rd: int):
  if kind in ("add", "mul", "and", "or", "xor") and isinstance(lhs, int) and isinstance(rhs, UOp): lhs, rhs = rhs, lhs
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
    if kind == "mul" and rhs > 0 and (rhs & (rhs - 1)) == 0: a.emit(isa.slli(rd=rd, rs1=ra, shamt=rhs.bit_length() - 1)); return
    lhs_nn = (isinstance(lhs, int) and lhs >= 0) or (isinstance(lhs, UOp) and lhs.vmin >= 0)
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
  else: raise ValueError(f"unknown scalar op {kind}")

_RING_KIND = {TTOps.RING_RESERVE: "reserve", TTOps.RING_PUSH: "push", TTOps.RING_WAIT: "wait", TTOps.RING_POP: "pop"}

def _emit_ring(a: RvAsm, u: UOp, layout: Layout, role: Role):
  """Byte FIFO: prod / cons[i] count bytes, a slot at a time. reserve: spin while used > ring - slot; wait: spin while
  used < slot."""
  kind, ring = _RING_KIND[code(u)], layout.ring(operands(u)[0])
  addr, n = layout.cb_addr[ring.name], ring.unit
  def bump(off: int):
    a.emit(isa.fence())
    a.lw_abs(T1, addr + off, T0)
    if n < 2048: a.emit(isa.addi(rd=T1, rs1=T1, imm=n))
    else: a.li(T2, n); a.emit(isa.add(rd=T1, rs1=T1, rs2=T2))
    a.sw_abs(addr + off, T1, T0)
    a.emit(isa.fence())
  if kind == "reserve":
    for coff in layout.cb_cons_offsets(ring.name):
      l_spin = a.new_label("cb_res")
      a.label(l_spin)
      a.emit(isa.fence())
      a.lw_abs(T1, addr, T0)             # prod
      a.lw_abs(T2, addr + coff, T0)      # cons[i]
      a.emit(isa.sub(rd=T1, rs1=T1, rs2=T2))
      a.li(T2, ring.ring - n)
      a.branch(isa.bltu, T2, T1, l_spin)                                   # full while used > ring - n
  elif kind == "push": bump(0)
  elif kind == "wait":
    coff = layout.cb_cons_offset(ring.name, role)
    l_spin = a.new_label("cb_wait")
    a.label(l_spin)
    a.emit(isa.fence())
    a.lw_abs(T1, addr, T0)             # prod
    a.lw_abs(T2, addr + coff, T0)      # cons[role]
    a.emit(isa.sub(rd=T1, rs1=T1, rs2=T2))
    a.li(T2, n)
    a.branch(isa.bltu, T1, T2, l_spin)                                     # empty while used < n
    a.emit(isa.fence())
  elif kind == "pop": bump(layout.cb_cons_offset(ring.name, role))
