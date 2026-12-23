"""Decode a linked Blackhole program image (program-relative RV32 + Tensix + REPLAY/MOP/SFPLOADMACRO)."""
from __future__ import annotations
import struct
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from types import SimpleNamespace
from tinybh.hw import cfg, tensix
from tinybh.hw.program import CTRL_MAX, KERNEL_CTRL, LINK_BASE, PROG_HDR_BYTES
from tinybh.kernel import asm as _asm

ABI = _asm.REG_NAMES
_RA, _SP, _GP, _TP, _T0, _S0, _A0 = 1, 2, 3, 4, 5, 8, 10
_GP_VAL = KERNEL_CTRL + 0x800
_DATA_FORMATS = {int(e): e.name for e in cfg.DataFormat}
FW_CALLS = {cfg.FW_ATOMIC + 4 * i: "FW_" + name for i, name in enumerate(
  ("ATOMIC", "WAIT", "BCAST", "SEND", "SHARE", "STREAM", "EXCHANGE", "PMC"))}
_LOADS = set(_asm._LD_TBL)
_R = {v: k for k, v in _asm._R_TBL.items()}
_SHIFT = {v: k for k, v in _asm._SH_TBL.items()}
_IMM = {(opcode, v): k for opcode, table in ((0x03, _asm._LD_TBL), (0x13, _asm._I_TBL), (0x23, _asm._ST_TBL), (0x63, _asm._BR_TBL))
        for k, v in table.items()}

def rv_decode(w:int) -> tuple[str, SimpleNamespace]|None:
  op, rd, f, a, b, hi = w & 127, w >> 7 & 31, w >> 12 & 7, w >> 15 & 31, w >> 20 & 31, w >> 25
  def signed(v:int, sign:int): return v - ((v & sign) << 1)
  i = SimpleNamespace(rd=rd, rs1=a, rs2=b, imm=signed(w >> 20, 2048), shamt=b)
  if op == 0x33: name = _R.get((f, hi))
  elif op == 0x13 and f in (1, 5): name = _SHIFT.get((f, hi))
  elif op in (0x17, 0x37): name, i.imm = ("lui" if op == 0x37 else "auipc"), w >> 12
  elif op == 0x6f:
    name, i.imm = "jal", signed((w & 0xff000) | (w >> 20 & 1) << 11 | (w >> 21 & 1023) << 1 | (w >> 31) << 20, 1 << 20)
  elif op == 0x67 and f == 0: name = "jalr"
  elif op == 0xf: name = "fence"
  else:
    name = _IMM.get((op, f))
    if op == 0x23: i.rd, i.imm = 0, signed(hi << 5 | rd, 2048)
    if op == 0x63: i.rd, i.imm = 0, signed((hi & 64) << 6 | (rd & 1) << 11 | (hi & 63) << 5 | (rd & 30), 4096)
  return (name, i) if name else None

_L1_NAMES = {cfg.CORE_X: "CORE_X", cfg.CORE_Y: "CORE_Y", cfg.CORE_ID: "CORE_ID", cfg.CORE_NOC: "CORE_NOC", cfg.GRID_X: "GRID_X",
             cfg.GRID_Y: "GRID_Y", cfg.NUM_WORKERS: "NUM_WORKERS", 0x2C: "CP_NOC", 0x30: "NCRISC_GO", 0x34: "WORK_READY",
             0x38: "STEP_EPOCH", 0x3C: "TRISC_BOOT"}
_NOC_REGS, _NOC_REG_NAMES = 0xFFB20000, {0x40: "CMD_CTRL", 0x64: "CMD_BUF_AVAIL"}

def _cfg_index() -> dict[tuple[cfg.Space, int], list[cfg.Field]]:
  out: dict[tuple[cfg.Space, int], set[cfg.Field]] = {}
  seen: set[int] = set()
  def walk(x):
    if id(x) in seen: return
    seen.add(id(x))
    if isinstance(x, cfg.Field): out.setdefault((x.space, x.word), set()).add(x)
    elif isinstance(x, (tuple, list)):
      for y in x: walk(y)
    elif is_dataclass(x) and not isinstance(x, type):
      for f in fields(x): walk(getattr(x, f.name))
  for v in list(vars(cfg).values()): walk(v)
  return {k: sorted(v, key=lambda f: f.shift) for k, v in out.items()}
CFG_FIELDS = _cfg_index()

def _imm(v:int) -> str: return str(v) if -10 < v < 10 else hex(v)
def _fmt_cfg_val(name:str, v:int) -> str: return _DATA_FORMATS[v] if "fmt" in name and v in _DATA_FORMATS else _imm(v)

def cfg_fields(space:cfg.Space, word:int, value:int|None=None, mask:int=0xFFFFFFFF, nonzero:bool=False) -> str:
  fs = [f for f in CFG_FIELDS.get((space, word), ()) if f.mask & mask]
  if value is None: return " ".join(f.name for f in fs)
  vals = [(f.name, (value & f.mask) >> f.shift) for f in fs]
  if nonzero and any(v for _, v in vals): vals = [(n, v) for n, v in vals if v]
  return " ".join(f"{n}={_fmt_cfg_val(n, v)}" for n, v in vals)

def _sem_note(mask:int) -> str: return ", ".join(f"sem{i}" for i in range(8) if mask & (1 << i))

def addr_name(a:int, value:int|None=None) -> str|None:
  a &= 0xFFFFFFFF
  if a == cfg.INSTRN_BUF: return "INSTRN_BUF"
  if a == cfg.PC_BUF_MOP_SYNC: return "PC_BUF_MOP_SYNC"
  if cfg.PC_BUF_SEM <= a < cfg.PC_BUF_SEM + 32: return _sem_note(1 << ((a - cfg.PC_BUF_SEM) // 4))
  if cfg.PC_BUF <= a < cfg.PC_BUF + 0x20: return "PC_BUF" + (f"+{a - cfg.PC_BUF:#x}" if a != cfg.PC_BUF else "")
  if cfg.MOP_CFG <= a < cfg.MOP_CFG + 4 * tensix.MOP_CFG_WORDS: return f"mop_cfg[{(a - cfg.MOP_CFG) // 4}]"
  if cfg.TENSIX_CFG <= a < cfg.TENSIX_CFG + 0x10000:
    w = (a - cfg.TENSIX_CFG) // 4
    return f"cfg[{w}]" + (f": {fs}" if (fs := cfg_fields(cfg.Space.CONFIG, w, value)) else "")
  if _NOC_REGS <= a < _NOC_REGS + 0x20000:
    noc, off = (a - _NOC_REGS) >> 16, (a - _NOC_REGS) & 0xFFFF
    if off < 0x2000: return f"noc{noc}.cmd{off // 0x800}.{_NOC_REG_NAMES.get(off % 0x800, hex(off % 0x800))}"
    return f"noc{noc}+{off:#x}"
  if a in _L1_NAMES: return _L1_NAMES[a]
  if KERNEL_CTRL <= a < KERNEL_CTRL + CTRL_MAX: return f"cb_ctrl+{a - KERNEL_CTRL:#x}"
  if LINK_BASE <= a < LINK_BASE + 0x10000: return f"prog+{a - LINK_BASE:#x}"
  return None

# ** formatting

def _fmt_val(v) -> str: return v.name if isinstance(v, Enum) and v.name else _imm(int(v))

def fmt_tensix(t:tensix.Tensix) -> tuple[str, str|None]:
  args = ", ".join(f"{k}={_fmt_val(v)}" for k, v in t.fields().items() if k not in t._hidden and (v or t.is_sfpu))
  text, note, op, T, f = f"tt.{t.name}" + (f" {args}" if args else ""), None, t >> 24, tensix.TensixOp, {k: int(v) for k, v in t.fields().items()}
  if op == T.SETC16:
    fs = cfg_fields(cfg.Space.THREAD, f["word"], f["value"], nonzero=True)
    note = f"thread[{f['word']}] = {_imm(f['value'])}" + (f": {fs}" if fs else "")
  elif op == T.WRCFG:
    w, n = f["word"], 4 if f["wide"] else 1
    names = [fs for x in range(w, w + n) if (fs := cfg_fields(cfg.Space.CONFIG, x))]
    note = f"cfg[{w}{f'..{w + 3}' if n == 4 else ''}] = gpr[{f['gpr']}]" + (f": {' '.join(names)}" if names else "")
  elif op == T.RDCFG:
    note = f"gpr[{f['gpr']}] = cfg[{f['word']}]" + (f": {fs}" if (fs := cfg_fields(cfg.Space.CONFIG, f["word"])) else "")
  elif op in (T.SFPMAD, T.SFPADD, T.SFPMUL): note = _mad_note(f)
  elif op in (T.SFPMULI, T.SFPADDI):
    d, k = _lreg(f["dest"]), _f32(f["imm"] << 16)
    note = f"{d} = {'-' if op == T.SFPMULI and f['mode'] & 1 else ''}{d} * {k}" if op == T.SFPMULI else f"{d} = {k} + {d}"
  elif T.RMWCIB0 <= op <= T.RMWCIB3:
    sh = 8 * (op - T.RMWCIB0)
    fs = cfg_fields(cfg.Space.CONFIG, f["word"], f["data"] << sh, f["mask"] << sh)
    note = f"cfg[{f['word']}] byte {sh // 8}" + (f": {fs}" if fs else "")
  elif op in (T.SEMWAIT, T.SEMGET, T.SEMPOST, T.SEMINIT) and (sn := _sem_note(f["sems"])): note = sn
  return text, note

_LREG_CONST = {8: "0.8373", 9: "0", 10: "1", 11: "-1"}
def _lreg(r:int) -> str: return _LREG_CONST.get(r) or (tensix.LReg(r).name if r in tensix.LReg._value2member_map_ else f"L{r}")

def _mad_note(f:dict[str, int]) -> str:
  m = f["mode"]
  a, b, c = "L[L7]" if m & 4 else _lreg(f["a"]), _lreg(f["b"]), _lreg(f["c"])
  prod = b if a == "1" else a if b == "1" else f"{a}*{b}"
  rhs = ("-" if m & 1 else "") + prod + (f" {'-' if m & 2 else '+'} {c}" if (c != "0" or m & 2) else "")
  return f"{'L[L7]' if m & 8 else _lreg(f['dest'])} = {rhs}"

def _f32(bits:int) -> str: return f"{struct.unpack('<f', struct.pack('<I', bits & 0xFFFFFFFF))[0]:.8g}"

def sfploadi_note(t:tensix.Tensix, upper:dict[int, int]) -> str|None:
  f = t.fields()
  lreg, mode, imm, L = int(f["lreg"]), int(f["mode"]), int(f["imm"]), tensix.LoadImm
  name = f["lreg"].name if isinstance(f["lreg"], Enum) else f"L{lreg}"
  if mode == L.UPPER: upper[lreg] = imm; return None
  if mode == L.LOWER:
    return f"{name} = {(b := upper.pop(lreg) << 16 | imm):#010x} ({_f32(b)})" if lreg in upper else f"{name}.lo16 = {imm:#x}"
  if mode == L.FLOATB: return f"{name} = {_f32(imm << 16)}"
  if mode == L.FLOATA: return f"{name} = {struct.unpack('<e', struct.pack('<H', imm))[0]:.6g}"
  if mode == L.SHORT: return f"{name} = {imm - (imm >> 15 << 16)}"
  if mode == L.USHORT: return f"{name} = {imm}"
  return None

# ** replay buffer and MOP templates

def _runs(names:list[str]) -> str:
  out: list[list] = []
  for n in (n[:6] if n.startswith("RMWCIB") else n for n in names):
    if out and out[-1][0] == n: out[-1][1] += 1
    else: out.append([n, 1])
  return ", ".join(n if c == 1 else f"{n}×{c}" for n, c in out)

@dataclass
class _Replay:
  slots: dict[int, tuple[str, int]] = field(default_factory=dict)
  recording: tuple[int, int, bool]|None = None
  def play(self, start:int, length:int) -> str:
    names = [self.slots[s][0] for s in range(start, start + length) if s in self.slots]
    at = sorted({self.slots[s][1] for s in range(start, start + length) if s in self.slots})
    return f"replay[{start}..{start + length - 1}]" + (f": {_runs(names)} (recorded at {at[0]:x})" if names else " (not recorded here)")

def _replay_fields(w:int) -> tuple[int, int, int, int]|None:
  t = tensix.decode(w)
  if t is None or t >> 24 != tensix.TensixOp.REPLAY: return None
  f = {k: int(v) for k, v in t.fields().items()}
  return f["start"], f["length"], f["execute"], f["record"]

def _tt_word(w:int, replay:_Replay|None=None) -> str:
  if (t := tensix.decode(w)) is None: return hex(w)
  if replay is not None and (r := _replay_fields(w)) is not None and not r[3]: return f"tt.REPLAY: play {replay.play(r[0], r[1])}"
  return fmt_tensix(t)[0]

_MOP_NOP = int(tensix.NOP())
def mop_cfg(words:tuple[int, ...], replay:_Replay|None=None) -> tuple[str, list[str]]:
  outer, inner, *ops = words
  st, e0, e1, _, l1, _, _ = ops
  def size(w:int) -> int: return 0 if w == _MOP_NOP else r[1] if (r := _replay_fields(w)) is not None and not r[3] else 1
  n = outer * (size(st) + inner * (1 + (l1 != _MOP_NOP)) + size(e0) + size(e1))
  names = ("start", "end0", "end1", "loop0", "loop1", "loop0_last", "loop1_last")
  body = [f"{k}: {_tt_word(w, replay)}" for k, w in zip(names, ops) if w != _MOP_NOP and not (k.endswith("_last") and w == ops[3])]
  return f"outer={outer} inner={inner}, {n} instructions", body

# ** register tracking & formatting

def _target(pc:int) -> str: return f"L_{pc:x}"

class _Regs:
  def __init__(self):
    self.val: dict[int, int] = {}
    self.tmpl: dict[int, int] = {}
    self.sym: dict[int, str] = {}
    self.sp_sym: dict[int, str] = {}
  def get(self, r:int) -> int|None: return 0 if r == 0 else self.val.get(r)
  def kill(self, rs:set[int]):
    for d in (self.val, self.tmpl, self.sym):
      for r in rs: d.pop(r, None)
  def step(self, name:str, i, pc:int):
    if name == "sw" and i.rs1 == _SP:
      if (spill := self.sym.get(i.rs2)) is not None: self.sp_sym[i.imm] = spill
      else: self.sp_sym.pop(i.imm, None)
      return
    if (rd := getattr(i, "rd", None)) is None or rd == 0: return
    v: int|None = None; t: int|None = None; s: str|None = None
    if name == "lui": v = i.imm << 12
    elif name == "auipc": v = pc + LINK_BASE + (i.imm << 12)
    elif name == "addi":
      if i.imm == 0:
        v, t, s = self.get(i.rs1), self.tmpl.get(i.rs1), self.sym.get(i.rs1)
        if i.rs1 == _S0 and s is None: s = "&kernarg+0x0"
      elif i.rs1 == _S0: s = f"&kernarg+{i.imm:#x}"
      elif (b := self.get(i.rs1)) is not None: v = b + i.imm
      elif i.rs1 == _GP: v = _GP_VAL + i.imm
    elif name in _LOADS:
      if i.rs1 == _SP: s = self.sp_sym.get(i.imm)
      elif i.rs1 == 0 and i.imm in _L1_NAMES: s = _L1_NAMES[i.imm]
      elif i.rs1 == _S0: s = f"kernarg+{i.imm:#x}"
    elif name in ("slti", "sltiu"):
      if (rs := self.sym.get(i.rs1)) in ("CORE_ID", "CORE_X", "CORE_Y"): s = f"{rs} < {i.imm}"
    elif name == "sub":
      s1, s2 = self.sym.get(i.rs1), self.sym.get(i.rs2)
      if s1 in ("CORE_X", "CORE_Y", "CORE_ID") and s2 in ("CORE_X", "CORE_Y", "CORE_ID"): s = f"{s1} - {s2}"
    elif name in ("or", "add", "xor", "and"):
      a, b = self.get(i.rs1), self.get(i.rs2)
      if (a is None) != (b is None) and name != "and": t = a if a is not None else b
      if name == "or": s = self.sym.get(i.rs1) or self.sym.get(i.rs2)
    if v is not None and s is None and KERNEL_CTRL <= (v & 0xFFFFFFFF) < KERNEL_CTRL + CTRL_MAX:
      s = f"cb_ctrl+{(v & 0xFFFFFFFF) - KERNEL_CTRL:#x}"
    for d, x in ((self.val, v), (self.tmpl, t)):
      if x is None: d.pop(rd, None)
      else: d[rd] = x & 0xFFFFFFFF
    if s is None: self.sym.pop(rd, None)
    else: self.sym[rd] = s

def _named(v:int) -> str: return f"= {v & 0xFFFFFFFF:#x}" + (f" ({n})" if (n := addr_name(v)) is not None else "")

def _mem_note(i, regs:_Regs, role:str, store:bool, replay:_Replay) -> str|None:
  if i.rs1 == _S0: return f"kernarg+{i.imm:#x}"
  if i.rs1 == _SP:
    s = regs.sym.get(i.rs2) if store else regs.sp_sym.get(i.imm)
    return f"spill {s}" if (store and s) else f"reload {s}" if (not store and s) else None
  if (addr := regs.get(i.rs1)) is None: addr = _GP_VAL if i.rs1 == _GP else cfg.INSTRN_BUF if i.rs1 == _TP and role.startswith("TRISC") else None
  if addr is None: return None
  if store and (addr + i.imm) & 0xFFFFFFFF == cfg.INSTRN_BUF:
    if (v := regs.get(i.rs2)) is not None: return f"INSTRN_BUF <- {_tt_word(v, replay)}"
    if (t := regs.tmpl.get(i.rs2)) is not None and tensix.TENSIX.get(t >> 24) is not None:
      return f"INSTRN_BUF <- {_tt_word(t) if tensix.decode(t) is not None else 'tt.' + tensix.TensixOp(t >> 24).name} | runtime bits"
    return "INSTRN_BUF <- runtime Tensix word"
  return addr_name(addr + i.imm, regs.get(i.rs2) if store else None)

_CMP = {"beq": "==", "bne": "!=", "blt": "<", "bge": ">=", "bltu": "<u", "bgeu": ">=u"}

def _branch_note(name:str, i, regs:_Regs) -> str|None:
  if i.imm <= 0:
    rhs = _imm(v) if (v := regs.get(i.rs2)) is not None else ABI[i.rs2]
    return f"loop while {ABI[i.rs1]} {_CMP[name]} {rhs}"
  s1, s2 = regs.sym.get(i.rs1), regs.sym.get(i.rs2)
  if i.rs1 == 0 and s2 is not None and name == "bge" and " < " in s2: return f"if !({s2})"
  if i.rs2 == 0 and s1 is not None and " - " in s1 and name in ("beq", "bne"):
    a, b = s1.split(" - ", 1)
    return f"if {a} {'==' if name == 'beq' else '!='} {b}"
  if s1 is not None or s2 is not None:
    lhs = s1 or ("0" if i.rs1 == 0 else ABI[i.rs1])
    rhs = s2 or ("0" if i.rs2 == 0 else _imm(v) if (v := regs.get(i.rs2)) is not None else ABI[i.rs2])
    return f"if {lhs} {_CMP[name]} {rhs}"
  return None

def fmt_rv(name:str, i, pc:int, regs:_Regs, role:str, replay:_Replay) -> tuple[str, str|None]:
  r = ABI.__getitem__
  if name in _R.values():
    note = f"= {s1} - {s2}" if (name == "sub" and (s1 := regs.sym.get(i.rs1)) in ("CORE_X", "CORE_Y", "CORE_ID")
                                and (s2 := regs.sym.get(i.rs2)) in ("CORE_X", "CORE_Y", "CORE_ID")) else None
    return f"{name} {r(i.rd)}, {r(i.rs1)}, {r(i.rs2)}", note
  if name in _SHIFT.values(): return f"{name} {r(i.rd)}, {r(i.rs1)}, {i.shamt}", None
  if name in ("sb", "sh", "sw"): return f"{name} {r(i.rs2)}, {i.imm}({r(i.rs1)})", _mem_note(i, regs, role, True, replay)
  if name in _CMP: return f"{name} {r(i.rs1)}, {r(i.rs2)}, {_target(pc + i.imm)}", _branch_note(name, i, regs)
  if name in ("lui", "auipc"): return f"{name} {r(i.rd)}, {i.imm:#x}", _named((i.imm << 12) + (pc + LINK_BASE if name == "auipc" else 0))
  if name == "jal":
    t = pc + i.imm
    if i.rd == 0: return f"j {_target(t)}", None
    return ("call.tt" if i.rd == _T0 else "call" if i.rd == _RA else f"jal {r(i.rd)},") + f" {_target(t)}", None
  if name in _LOADS: return f"{name} {r(i.rd)}, {i.imm}({r(i.rs1)})", _mem_note(i, regs, role, False, replay)
  if name == "jalr":
    if i.rd == 0 and i.imm == 0 and i.rs1 in (_RA, _T0): return "ret" if i.rs1 == _RA else "ret.tt", None
    if i.rs1 == 0 and i.imm in FW_CALLS: return f"call {FW_CALLS[i.imm]}", None
    t = None if (b := regs.get(i.rs1)) is None else b + i.imm
    return f"jalr {r(i.rd)}, {i.imm}({r(i.rs1)})", None if t is None else hex(t)
  if name == "fence": return "fence", None
  if name == "addi":
    if i.rd == 0 and i.rs1 == 0 and i.imm == 0: return "nop", None
    if i.rs1 == 0: return f"li {r(i.rd)}, {_imm(i.imm)}", None
    if i.imm == 0: return f"mv {r(i.rd)}, {r(i.rs1)}", None
    text = f"addi {r(i.rd)}, {r(i.rs1)}, {_imm(i.imm)}"
    if (b := regs.get(i.rs1)) is not None: return text, _named(b + i.imm)
    if i.rs1 == _GP: return text, _named(_GP_VAL + i.imm)
    if i.rs1 == _S0: return text, f"&kernarg+{i.imm:#x}"
  if name in ("slti", "sltiu") and (s1 := regs.sym.get(i.rs1)) in ("CORE_ID", "CORE_X", "CORE_Y"):
    return f"{name} {r(i.rd)}, {r(i.rs1)}, {_imm(i.imm)}", f"= ({s1} < {i.imm})"
  return f"{name} {r(i.rd)}, {r(i.rs1)}, {_imm(i.imm)}", None

def _noc_note(img:bytes, role:str, call:int, regs:_Regs) -> str|None:
  def arg(n): return regs.get(_A0 + n)
  def sym(n): return regs.sym.get(_A0 + n)
  def value(n): return str(v) if (v := arg(n)) is not None else f"a{n}"
  def ctrl(n): return (addr_name(v) or f"{v:#x}") if (v := arg(n)) else sym(n)
  if call == cfg.FW_WAIT:
    if arg(0) == 0: return "drain NoC"
    return f"wait {c} >= {value(1)}" if (c := ctrl(0)) is not None else None
  if call == cfg.FW_BCAST:
    if arg(1) == 0: return f"multicast credit (atomic increment {c})" if (c := ctrl(0)) else "multicast credit (atomic increment)"
    if arg(1) is not None:
      c = ctrl(3)
      parts = [x for x in (sym(0), f"post {c}={value(4)}" if c else None) if x]
      return f"multicast {value(1)} B from L1" + (f" ({', '.join(parts)})" if parts else "")
  if role not in ("BRISC", "NCRISC"): return None
  direction = "DRAM -> L1" if role == "BRISC" else "L1 -> DRAM or NoC1 multicast read"
  post = f", post {c}={value(5)}" if (c := ctrl(4)) else ""
  if call == cfg.FW_STREAM: return f"NoC stream {direction}, {value(1)} stream(s) @ {ctrl(0) or 'a0'}"
  if call == cfg.FW_SHARE: return f"DRAM -> L1 multicast, {value(3)} B{post}"
  if call == cfg.FW_SEND: return f"NoC send {value(3)} B to tile {value(0)}"
  if call == cfg.FW_EXCHANGE: return f"ERISC exchange {value(2)} B ({value(3)} workers)"

@dataclass
class _Macros:
  templates: dict[int, str] = field(default_factory=dict)
  seqs: dict[int, str] = field(default_factory=dict)
  upper: dict[int, int] = field(default_factory=dict)
  bits: int|None = None

  def update(self, t:tensix.Tensix) -> str|None:
    op, f, T = t.op, t.fields(), tensix.TensixOp
    if op == T.SFPLOADI:
      if not f["lreg"]:
        self.bits = self.upper[0] << 16 | f["imm"] if f["mode"] == tensix.LoadImm.LOWER and 0 in self.upper else None
      return sfploadi_note(t, self.upper)
    if f.get("dest", 0) >= 12:
      idx = f["dest"] - 12
      self.templates[idx] = t.name
      return f"capture SFPMACRO template[{idx}] = {t.name}"
    if op == T.SFPCONFIG:
      idx = f["target"] - 4
      if idx == 4:
        fmt = tensix.SfpuFormat._value2member_map_.get(f["imm"] & 15)
        return f"SFPMACRO store format={fmt.name if fmt is not None else f['imm'] & 15}, use load format mask={f['imm'] >> 4 & 15:#x}"
      if 0 <= idx < 4 and self.bits is not None and not f["mode"]:
        parts = []
        for i, unit in enumerate(("simple", "mad", "round", "store")):
          b = self.bits >> (8 * i) & 255
          if not (sel := b & 7): continue
          name = ("-", "reserved", "SFPNOP", "SFPSTORE")[sel] if sel < 4 else f"T{sel - 4} {self.templates.get(sel - 4, '?')}"
          flags = (" VB" if b & 128 else " VC") if i != 3 else ""
          parts.append(f"{unit} delay={b >> 3 & 7} {name}{flags}" + (" L16" if b & 64 else ""))
        self.seqs[idx] = ", ".join(parts)
        return f"SFPMACRO seq[{idx}] = {self.seqs[idx]}"
    if op == T.SFPLOADMACRO:
      idx = int(f["lreg"]) >> 2
      return f"run SFPMACRO seq[{idx}]  {self.seqs.get(idx, '')}"
    return None

def _listing(img:bytes, role:str, entry:int, end:int) -> tuple[str, int, int]:
  regs, replay, macros = _Regs(), _Replay(), _Macros()
  words: dict[int, int] = {}; preds: dict[int, list[int]] = {}; writes: dict[int, set[int]] = {}
  for pc in range(entry, end - 3, 4):
    words[pc] = w = struct.unpack_from("<I", img, pc)[0]
    if w & 3 != 3 or (d := rv_decode(w)) is None: continue
    name, i = d
    if name in _CMP or name == "jal": preds.setdefault(pc + i.imm, []).append(pc)
    writes[pc] = {1, 5, *range(10, 18)} if name == "jalr" else {i.rd}
    if w == _asm.jalr(0, _RA): break
  loops = [(t, p) for t, ps in preds.items() for p in ps if t <= p]
  lines = [f"# {role}    entry +0x{entry:04x}", "#    pc    encoding  instruction"]
  mop: dict[int, int] = {}
  ntt = 0
  for pc, w in words.items():
    indent = "  " * sum(t <= pc <= p for t, p in loops)
    if pc in preds:
      lines.append(f"{'':20}{indent}{_target(pc)}:")
      lo, hi = min(pc, *preds[pc]), max(pc, *preds[pc])
      regs.kill(set().union(*(v for p, v in writes.items() if lo <= p <= hi)))
    text, note = f".word {w:#010x}", None
    if w & 3 != 3:
      ntt += 1
      word = tensix.outline(w)
      if (t := tensix.decode(word)) is not None:
        text, note = fmt_tensix(t)
        if t.is_sfpu: note = macros.update(t) or note
        if t.op == tensix.TensixOp.MOP and len(mop) == 9:
          summary, body = mop_cfg(tuple(mop[i] for i in range(9)), replay)
          for mw in dict.fromkeys(mop[i] for i in range(2, 9)):
            if (m := tensix.decode(mw)) is not None and m.op == tensix.TensixOp.SFPLOADMACRO: body.append(macros.update(m) or "")
          note = summary + "".join(f"\n{'':22}# {line}" for line in body)
      if replay.recording is not None:
        slot, left, execute = replay.recording
        replay.slots[slot] = (t.name if t else hex(word), pc)
        text = f"  replay[{slot:02d}]  {text}"
        replay.recording = (slot + 1, left - 1, execute) if left > 1 else None
      elif (rec := _replay_fields(word)) is not None:
        start, length, run, record = rec
        if record and length:
          replay.recording = (start, length, bool(run))
          note = f"record replay[{start}..{start + length - 1}]" + (" and execute" if run else "")
        else: note = "play " + replay.play(start, length)
    elif (d := rv_decode(w)) is not None:
      name, i = d
      text, note = fmt_rv(name, i, pc, regs, role, replay)
      if name == "sw" and (base := regs.get(i.rs1)) is not None:
        addr, value = (base + i.imm) & 0xffffffff, regs.get(i.rs2)
        if cfg.MOP_CFG <= addr < cfg.MOP_CFG + 36:
          idx = (addr - cfg.MOP_CFG) // 4
          if value is None: mop.pop(idx, None)
          else:
            mop[idx] = value
            note = f"mop_cfg[{idx}] = " + (str(value) if idx < 2 else _tt_word(value, replay))
      if name == "jalr" and i.rs1 == 0 and i.imm in FW_CALLS: note = _noc_note(img, role, i.imm, regs)
      regs.step(name, i, pc)
      if name in ("jal", "jalr"): regs.kill(writes[pc])
    line = f"  {pc:04x}    {w:08x}  {indent}{text}"
    lines.append(f"{line:<60}  # {note}" if note else line)
  return "\n".join(lines), len(words) - ntt, ntt

def disassemble(img:bytes) -> list[dict]:
  if len(img) < PROG_HDR_BYTES: raise ValueError("truncated TT program")
  *entries, ctrl, active, flags = struct.unpack_from("<8I", img)
  lines = [f"# Blackhole   {active or 'all'} workers   {len(img)} B program   {ctrl} B control   flags={flags:#x}",
           "", "RISC                 Entry    RV32  Tensix"]
  tabs = []
  for role, entry in zip(("BRISC read", "NCRISC write", "TRISC0 unpack", "TRISC1 math", "TRISC2 pack"), entries):
    if not PROG_HDR_BYTES <= entry < len(img): raise ValueError(f"bad {role} entry {entry:#x}")
    src, nrv, ntt = _listing(img, role.split()[0], entry, min((e for e in entries if e > entry), default=len(img)))
    lines.append(f"{role:19}  {entry:04x}   {nrv:5d}   {ntt:5d}")
    tabs.append({"name": role, "src": src, "lang": "tensix", "metadata": [{"label": "RV32", "value": nrv}, {"label": "Tensix", "value": ntt}]})
  return [{"name": "Overview", "src": "\n".join(lines), "lang": "python"}, *tabs]
