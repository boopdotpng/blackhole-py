"""RV32IM builder, worker firmware calls, linear-scan register allocation, branch relaxation, and encoding."""
from __future__ import annotations
import struct
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from enum import Flag, auto
from itertools import accumulate, count
from tinybh.autogen.rv32 import (BR_TBL as _BR_TBL, I_TBL as _I_TBL, LD_TBL as _LD_TBL, R_TBL as _R_TBL, REG_NAMES,
                                 SH_TBL as _SH_TBL, ST_TBL as _ST_TBL, enc_b as _b, enc_i as _i, enc_r as _r,
                                 enc_s as _s, fence, fits12 as _fits12, jal, jalr, li_words as _li_words,
                                 lui, split_addr as _split_addr)
from tinybh.helpers import round_up
from tinybh.runtime import abi
from tinybh.runtime.abi import CORE_ID, CORE_X, CORE_Y, FW_WAIT

# ---- Worker jump-table services ----

class Effect(Flag):
  """Conservative effects, including work performed when retiring queued transfers."""
  READ_L1 = auto()
  WRITE_L1 = auto()
  NOC = auto()
  LINK = auto()
  POST = auto()
  WAIT = auto()

@dataclass(frozen=True, slots=True)
class Service:
  name: str
  argc: int
  effects: Effect

_L1 = Effect.READ_L1 | Effect.WRITE_L1
_QUEUE = _L1 | Effect.NOC
SERVICES = {
  abi.FW_WAIT:     Service("FW_WAIT", 2, _QUEUE | Effect.WAIT),
  abi.FW_ATOMIC:   Service("FW_ATOMIC", 4, _QUEUE | Effect.POST | Effect.WAIT),
  abi.FW_BCAST:    Service("FW_BCAST", 5, _QUEUE | Effect.POST | Effect.WAIT),
  abi.FW_SEND:     Service("FW_SEND", 6, _QUEUE | Effect.POST),
  abi.FW_STREAM:   Service("FW_STREAM", 2, _QUEUE | Effect.POST | Effect.WAIT),
  abi.FW_EXCHANGE: Service("FW_EXCHANGE", 5, _QUEUE | Effect.LINK | Effect.WAIT),
}

# ---- Registers & instructions ----

@dataclass(frozen=True, slots=True, eq=False)
class PReg:
  idx: int
  def __str__(self) -> str: return REG_NAMES[self.idx]
  def __hash__(self) -> int: return self.idx
  def __eq__(self, o) -> bool: return self is o or (type(o) is PReg and self.idx == o.idx)

@dataclass(frozen=True, slots=True, eq=False)
class VReg:
  idx: int
  def __str__(self) -> str: return f"v{self.idx}"
  def __hash__(self) -> int: return ~self.idx
  def __eq__(self, o) -> bool: return self is o or (type(o) is VReg and self.idx == o.idx)

Reg = PReg | VReg

GPR = tuple(PReg(i) for i in range(32))
ZERO, RA, SP, GP, TP, T0, T1, T2, S0, S1 = GPR[:10]
A0, A1, A2, A3, A4, A5, A6, A7 = GPR[10:18]
SAVED = (S1, *GPR[18:28])
ARGS = (A0, A1, A2, A3, A4, A5, A6, A7)
CALL_CLOBBERS = frozenset((RA, T0, *ARGS))
CALL_SAFE = (T1, T2, *GPR[28:32], *SAVED)
ALLOC_GPR = (T1, T2, *GPR[28:32], *ARGS, *SAVED)

@dataclass(slots=True)
class RInst:
  """One plain RV32IM instruction (or label / inline Tensix words)."""
  op: str
  rd: Reg|None = None
  rs1: Reg|None = None
  rs2: Reg|None = None
  imm: int = 0
  label: str = ""
  words: tuple[int, ...] = ()
  args: tuple[Reg, ...] = ()   # for fw call (clobbers a0..a7)

  @property
  def service(self) -> Service|None:
    return SERVICES.get(self.imm) if self.op in ("call", "tail") else None

  def uses(self) -> tuple[Reg, ...]:
    return tuple(r for r in (self.rs1, self.rs2, *self.args) if r is not None)

  def render(self) -> str:
    if self.op == "label": return f"{self.label}:"
    if self.op == "words": return f".word {', '.join(f'{w:#010x}' for w in self.words)}"
    if self.op == "li": return f"li {self.rd}, {self.imm}"
    if self.op == "mv": return f"mv {self.rd}, {self.rs1}"
    if self.op == "ret" and self.rs1 not in (None, RA): return f"jr {self.rs1}"
    if self.op in ("fence", "ret"): return self.op
    if self.op == "tail": return f"tail {self.imm:#x}"
    if self.op == "push_word": return f"push_word {self.rs1}"
    if self.op == "call": return f"call {self.imm:#x}({', '.join(map(str, self.args))})"
    if self.op == "j": return f"j {self.label}"
    if self.op in _BR_TBL: return f"{self.op} {self.rs1}, {self.rs2}, {self.label}"
    if self.op in _LD_TBL: return f"{self.op} {self.rd}, {self.imm}({self.rs1})"
    if self.op in _ST_TBL: return f"{self.op} {self.rs2}, {self.imm}({self.rs1})"
    if self.op in _I_TBL or self.op in _SH_TBL: return f"{self.op} {self.rd}, {self.rs1}, {self.imm}"
    if self.op in _R_TBL: return f"{self.op} {self.rd}, {self.rs1}, {self.rs2}"
    return f"{self.op} rd={self.rd} rs1={self.rs1} rs2={self.rs2} imm={self.imm}"

def render_asm(insts:list[RInst]) -> str:
  return "\n".join(i.render() if i.op == "label" else "  " + i.render() for i in insts)

class _FirmwareCalls:
  """Worker jump-table intrinsics bound to an RV32Builder (`b.fw.*`)."""
  __slots__ = ("_b",)
  def __init__(self, b:RV32Builder): self._b = b
  def wait(self, addr:Reg|int, target:Reg|int): self._b._fw_call(abi.FW_WAIT, addr, target)
  def drain(self): self.wait(0, 0)
  def atomic(self, addr:Reg|int, coord_niu:Reg|int, delta:Reg|int=1, response:Reg|int=0):
    if isinstance(coord_niu, int) and coord_niu & ~0x01000FFF: raise ValueError("expected a 12-bit coordinate and NIU bit 24")
    if isinstance(addr, int) and addr & 3: raise ValueError("atomic address must be word aligned")
    if isinstance(response, int) and response & 15: raise ValueError("atomic response must be 16-byte aligned")
    self._b._fw_call(abi.FW_ATOMIC, addr, coord_niu, delta, response)
  def bcast(self, addr:Reg|int, size:Reg|int, rect_niu:Reg|int, sent:Reg|int=0, value:Reg|int=0):
    self._b._fw_call(abi.FW_BCAST, addr, size, rect_niu, sent, value)
  def send(self, coord:Reg|int, dst:Reg|int, src:Reg|int, size:Reg|int, flag:Reg|int=0, value:Reg|int=0):
    self._b._fw_call(abi.FW_SEND, coord, dst, src, size, flag, value)
  def stream(self, descriptors:Reg|int, count:Reg|int=1): self._b._fw_call(abi.FW_STREAM, descriptors, count)
  def exchange(self, src:Reg|int, dst:Reg|int, size:Reg|int, workers:Reg|int, desc:Reg|int):
    self._b._fw_call(abi.FW_EXCHANGE, src, dst, size, workers, desc)

class RV32Builder:
  """Flat RV32IM + worker firmware instruction emitter."""
  def __init__(self):
    self.insts: list[RInst] = []
    self._v, self._l = count(), count()

  def vreg(self) -> VReg: return VReg(next(self._v))
  def label(self, prefix:str="L") -> str: return f"{prefix}{next(self._l)}"

  def emit(self, inst:RInst) -> Reg|None:
    self.insts.append(inst)
    return inst.rd

  def op(self, name:str, a:Reg|None=None, b:Reg|None=None, imm:int=0) -> VReg:
    rd = self.vreg()
    self.insts.append(RInst(name, rd, a, b, imm))
    return rd

  def li(self, val:int) -> Reg: return self.op("li", imm=val) if val else ZERO
  def ld(self, base:Reg, off:int, op:str="lw") -> Reg: return self.op(op, base, imm=off)
  def st(self, base:Reg, val:Reg, off:int, op:str="sw"): self.insts.append(RInst(op, rs1=base, rs2=val, imm=off))

  @property
  def fw(self) -> _FirmwareCalls: return _FirmwareCalls(self)

  def _fw_call(self, addr:int, *args:Reg|int):
    if not all(isinstance(a, (int, PReg, VReg)) for a in args): raise TypeError("expected a register or integer")
    self.emit(RInst("call", imm=addr, args=tuple(self.li(a) if isinstance(a, int) else a for a in args)))

  def words(self, *ws:int):
    if ws:
      if self.insts and self.insts[-1].op == "words": self.insts[-1].words += ws
      else: self.insts.append(RInst("words", words=ws))

def _regalloc(insts:list[RInst], gp_base:int|None=None, tp_base:int|None=None) -> list[RInst]:
  defs = Counter(i.rd for i in insts)
  recent, aliases, reused = {}, {}, []
  for i in insts:
    if i.op == "li" and isinstance(i.rd, VReg) and defs[i.rd] == 1:
      if i.imm in recent: aliases[i.rd] = recent[i.imm]; continue
      recent[i.imm] = i.rd
    if i.op in ("label", "call", "j") or i.op in _BR_TBL: recent.clear()
    if any(r in aliases for r in i.uses()):
      i = replace(i, rs1=aliases.get(i.rs1, i.rs1), rs2=aliases.get(i.rs2, i.rs2), args=tuple(aliases.get(r, r) for r in i.args))
    reused.append(i)

  uses = Counter(r for ins in reused for r in ins.uses())
  literals = {i.rd: i.imm for i in reused if i.op == "li" and isinstance(i.rd, VReg) and defs[i.rd] == uses[i.rd] == 1}
  arg_lits = {r for i in reused if i.op == "call" for r in i.args if r in literals}
  expanded, call_spans = [], []
  # Preserve physical sources that argument setup would otherwise overwrite,
  # including swaps such as fw.wait(A1, A0). Virtual arguments are call-safe.
  temps = count(-1, -1)
  for ins in reused:
    if ins.rd in arg_lits: continue
    if ins.op != "call": expanded.append(ins); continue
    service = ins.service
    if service is None: raise ValueError(f"unknown firmware service {ins.imm:#x}")
    if len(ins.args) != service.argc: raise ValueError(f"{service.name} takes {service.argc} arguments, got {len(ins.args)}")
    # FW_WAIT branches straight to the drain path when a0 is zero and never reads a1.
    args = ins.args[:1] if ins.imm == FW_WAIT and ins.args[0] == ZERO else ins.args
    start = len(expanded)
    snapshots = {}
    for j, a in enumerate(args):
      if a in ARGS[:j] and a not in snapshots:
        snapshots[a] = VReg(next(temps))
        expanded.append(RInst("mv", snapshots[a], a))
    for rd, a in zip(ARGS, args):
      a = snapshots.get(a, a)
      expanded.append(RInst("li", rd, imm=literals[a]) if a in arg_lits else RInst("mv", rd, a))
    call_spans.append((start, len(expanded)))
    expanded.append(RInst("call", imm=ins.imm))

  labels, backedges, first_def, last_use = {}, [], {}, {}
  for i, ins in enumerate(expanded):
    if ins.op == "label": labels[ins.label] = i
    elif ins.label in labels and (ins.op == "j" or ins.op in _BR_TBL): backedges.append((labels[ins.label], i))
    if isinstance(ins.rd, VReg): first_def.setdefault(ins.rd, i)
    for r in (ins.rd, *ins.uses()):
      if isinstance(r, VReg): last_use[r] = i
  for lo, hi in backedges:
    for v, d in first_def.items():
      if d < lo and last_use[v] > lo: last_use[v] = max(last_use[v], hi)

  call_starts = [s for s, _ in call_spans]
  def crosses_call(s:int, e:int) -> bool:
    j = bisect_right(call_starts, e)
    return j > 0 and call_spans[j - 1][1] >= s

  remat = {i.rd: i for i in expanded if isinstance(i.rd, VReg) and defs[i.rd] == 1 and
           (i.op == "li" or i.op == "lw" and i.rs1 == ZERO and i.imm in (CORE_ID, CORE_X, CORE_Y))}
  cost = lambda v: (v in remat, last_use[v])

  def run_alloc(exclude:set[PReg]) -> tuple[dict[VReg, PReg], set[VReg]]:
    pool_all = tuple(r for r in ((*CALL_SAFE, *ARGS) if call_spans else ALLOC_GPR) if r not in exclude)
    pool_safe = tuple(r for r in CALL_SAFE if r not in exclude)
    active, assigned = {}, {}
    for v, s in first_def.items():
      active = {u: r for u, r in active.items() if last_use[u] > s}
      pool = pool_safe if crosses_call(s, last_use[v]) else pool_all
      free = set(pool) - set(active.values())
      if free: reg = next(r for r in pool if r in free)
      else:
        victim = max((u for u, r in active.items() if r in pool), key=cost, default=v)
        if cost(victim) <= cost(v): continue
        reg = active.pop(victim)
        del assigned[victim]
      assigned[v] = active[v] = reg
    return assigned, first_def.keys() - assigned.keys()

  fixed = {r for ins in insts for r in (ins.rd, *ins.uses()) if r in ALLOC_GPR}
  assigned, spills = run_alloc(fixed)
  if spills:
    temps_free = [r for r in CALL_SAFE if r not in fixed]
    if len(temps_free) < 2: raise ValueError("need two free registers for spill code")
    tmp1, tmp2 = temps_free[:2]
    assigned, spills = run_alloc(fixed | {tmp1, tmp2})
  else:
    tmp1, tmp2 = T1, T2

  stack = {v: 4 * i for i, v in enumerate(v for v in first_def if v in spills and v not in remat)}
  stack_size, out = 4 * len(stack), []
  def source(r, tmp):
    if r not in spills: return assigned.get(r, r)
    out.append(replace(remat[r], rd=tmp) if r in remat else RInst("lw", tmp, SP, imm=stack[r]))
    return tmp

  for ins in expanded:
    if ins.rd in spills and ins.rd in remat: continue
    rd = tmp1 if ins.rd in spills else assigned.get(ins.rd, ins.rd)
    out.append(RInst(ins.op, rd, source(ins.rs1, tmp1), source(ins.rs2, tmp2), ins.imm, ins.label, ins.words))
    if ins.rd in spills: out.append(RInst("sw", rs1=SP, rs2=rd, imm=stack[ins.rd]))

  known_imm, deduped = {}, []
  for ins in out:
    if ins.op == "li" and isinstance(ins.rd, PReg) and ins.rd != ZERO:
      if known_imm.get(ins.rd) == ins.imm: continue
      known_imm[ins.rd] = ins.imm
    elif ins.op == "call":
      for r in CALL_CLOBBERS: known_imm.pop(r, None)
    elif ins.op in ("label", "j") or ins.op in _BR_TBL: known_imm.clear()
    elif isinstance(ins.rd, PReg): known_imm.pop(ins.rd, None)
    deduped.append(ins)
  return _frame(deduped, stack_size, gp_base, tp_base)

def _frame(out:list[RInst], stack_size:int, gp_base:int|None, tp_base:int|None) -> list[RInst]:
  # The worker jumps here with ra pointing at a stack-reset trampoline.
  if out and out[-1].op == "ret": out.pop()
  tail = None
  if out and out[-1].op == "call": tail = replace(out.pop(), op="tail")
  used_p = {r for ins in out for r in (ins.rd, ins.rs1, ins.rs2) if isinstance(r, PReg)}
  has_call, uses_s0 = any(ins.op == "call" for ins in out), S0 in used_p
  uses_tp = any(ins.op == "push_word" for ins in out) or TP in used_p
  uses_gp = gp_base is not None and any(
    (ins.op in _LD_TBL or ins.op in _ST_TBL) and ins.rs1 is ZERO and gp_base - 0x800 <= ins.imm < gp_base + 0x800 for ins in out)
  # Pick the link register *after* allocation. Reserving it up front could
  # force spills in a kernel with all 17 call-safe registers live.
  link = None
  if has_call and not any(i.op == "words" and any(w & 3 == 3 for w in i.words) for i in out):
    link = next((r for r in (*reversed(SAVED), S0) if r not in used_p), None)
  save_ra = has_call and link is None
  frame = round_up(stack_size + (4 if save_ra else 0), 16)
  pro, epi = [], []
  if frame: pro.append(RInst("addi", rd=SP, rs1=SP, imm=-frame))
  if save_ra: pro.append(RInst("sw", rs1=SP, rs2=RA, imm=stack_size))
  if link: pro.append(RInst("mv", rd=link, rs1=RA))
  if uses_s0: pro.append(RInst("mv", rd=S0, rs1=A0))
  if uses_gp:
    pro.append(RInst("li", rd=GP, imm=gp_base))
    out = [RInst("addi", i.rd, GP, imm=i.imm - gp_base) if i.op == "li" and -2048 <= i.imm - gp_base < 2048 else i for i in out]
  if uses_tp and tp_base is not None: pro.append(RInst("li", rd=TP, imm=tp_base))
  if save_ra: epi.append(RInst("lw", rd=RA, rs1=SP, imm=stack_size))
  if frame: epi.append(RInst("addi", rd=SP, rs1=SP, imm=frame))
  ret = RInst("ret", rs1=link)
  if any(i.op == "ret" for i in out):
    out = [op for i in out for op in ([*epi, ret] if i.op == "ret" else [i])]
  if tail and link: epi.append(RInst("mv", rd=RA, rs1=link))
  return pro + out + epi + [tail or ret]

def _encode_and_relax(insts:list[RInst], *, gp_base:int|None=None) -> bytes:
  labels, fixups, chunks = {}, {}, []
  def encode(i):
    op, imm = i.op, i.imm
    if op == "label": labels[i.label] = len(chunks); return ()
    if op == "words": return i.words
    if op == "call": return (jalr(RA.idx, 0, imm),)
    if op == "j" or op in _BR_TBL: fixups[len(chunks)] = i; return (0,)
    if op == "li": return _li_words(i.rd.idx, imm)
    if op == "mv": return () if i.rd == i.rs1 else (_i(0x13, 0, i.rd.idx, i.rs1.idx),)
    if op == "fence": return (fence(),)
    if op == "ret": return (jalr(0, (i.rs1 or RA).idx),)
    if op == "tail": return (jalr(0, 0, imm),)
    if op == "push_word": return (_s(2, TP.idx, i.rs1.idx),)
    if op in _R_TBL: return (_r(0x33, *_R_TBL[op], i.rd.idx, i.rs1.idx, i.rs2.idx),)
    if op in _SH_TBL: return (_r(0x13, *_SH_TBL[op], i.rd.idx, i.rs1.idx, imm & 31),)
    if op in _I_TBL: return (_i(0x13, _I_TBL[op], i.rd.idx, i.rs1.idx, imm),)
    if op not in _LD_TBL and op not in _ST_TBL: raise NotImplementedError(f"RV32 encode {op}")
    mem = lambda r, off: _i(0x03, _LD_TBL[op], i.rd.idx, r, off) if op in _LD_TBL else _s(_ST_TBL[op], r, i.rs2.idx, off)
    r = i.rs1.idx
    if not r and gp_base is not None and -2048 <= imm - gp_base < 2048: return (mem(GP.idx, imm - gp_base),)
    if _fits12(imm): return (mem(r, imm),)
    hi, lo = _split_addr(imm)
    return (lui(T0.idx, hi), *((_r(0x33, 0, 0, T0.idx, T0.idx, r),) if r else ()), mem(T0.idx, lo))

  for i in insts: chunks.append(encode(i))
  while True:
    pc, grew = list(accumulate((4 * len(c) for c in chunks), initial=0)), False
    for k, i in fixups.items():
      far, rel = len(chunks[k]) == 2, pc[labels[i.label]] - pc[k]
      if i.op == "j": chunks[k] = (jal(0, rel),)
      else:
        f, a, b = _BR_TBL[i.op], i.rs1.idx, i.rs2.idx
        chunks[k] = (_b(f, a, b, rel),) if not far and -4096 <= rel <= 4094 else (_b(f ^ 1, a, b, 8), jal(0, rel - 4))
      grew |= not far and len(chunks[k]) == 2
    if not grew: return struct.pack(f"<{pc[-1] // 4}I", *(w for chunk in chunks for w in chunk))

def assemble_rv32(insts:list[RInst], *, gp_base:int|None=None, tp_base:int|None=None) -> tuple[bytes, list[RInst]]:
  """Assemble a PIC worker entry that returns to its firmware trampoline."""
  alloc = _regalloc(insts, gp_base=gp_base, tp_base=tp_base)
  return _encode_and_relax(alloc, gp_base=gp_base), alloc
