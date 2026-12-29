"""Disassembler for compiled 5-RISC Blackhole worker binary images (RV32 + inline Tensix opcodes)."""
from __future__ import annotations
import bisect, functools, itertools, re, struct
from enum import Enum
from pathlib import Path
from tinybh.autogen import cfg, rv32, tensix
from tinybh.asm import CALL_CLOBBERS, SERVICES
from tinybh.helpers import colored, getenv
from tinybh.runtime import abi

ABI, _GP_VAL = rv32.REG_NAMES, abi.KERNEL_CTRL + 0x800
_RA, _SP, _GP, _TP, _T0, _S0, _A0 = 1, 2, 3, 4, 5, 8, 10
FW_CALLS, _CALL_WRITES = {a: s.name for a, s in SERVICES.items()}, {r.idx for r in CALL_CLOBBERS}
_CORE_SYMS = ("CORE_X", "CORE_Y", "CORE_ID")
_L1_NAMES = {getattr(abi, k): k for k in (*_CORE_SYMS, "CORE_NOC",
                                          "NCRISC_GO", "WORK_READY", "STEP_EPOCH", "TRISC_BOOT")}
_NOC_REG_NAMES, _LREG_CONST = {0x40: "CMD_CTRL", 0x64: "CMD_BUF_AVAIL"}, {8: "0.8373", 9: "0", 10: "1", 11: "-1"}
_CMP = {"beq": "==", "bne": "!=", "blt": "<", "bge": ">=", "bltu": "<u", "bgeu": ">=u"}

def _imm(v:int) -> str: return str(v) if -10 < v < 10 else hex(v)
def _sem_note(mask:int) -> str: return ", ".join(f"sem{i}" for i in range(8) if mask & (1 << i))
def _lreg(r:int) -> str: return _LREG_CONST.get(r) or (r.name if isinstance(r, Enum) else f"L{r}")
def _f32(bits:int) -> str: return f"{struct.unpack('<f', struct.pack('<I', bits & 0xFFFFFFFF))[0]:.8g}"

def cfg_fields(space:cfg.Space, word:int, value:int|None=None, mask:int=0xFFFFFFFF, nonzero:bool=False) -> str:
  """Format Tensix config/thread register field names (and decoded values when `value` is given) for `(space, word)`."""
  fs = [f for f in cfg.CFG_FIELDS.get((space, word), ()) if f.mask & mask]
  if value is None: return " ".join(f.name for f in fs)
  vals = [(f.name, (value & f.mask) >> f.shift) for f in fs]
  if nonzero and any(v for _, v in vals): vals = [(n, v) for n, v in vals if v]
  return " ".join(f"{n}={d.name if 'fmt' in n and (d := cfg.DataFormat._value2member_map_.get(v)) else _imm(v)}" for n, v in vals)

def addr_name(a:int, value:int|None=None) -> str|None:
  """Return a symbolic hardware/L1 name for 32-bit worker address `a`, or `None` if unrecognized."""
  a &= 0xFFFFFFFF
  if a in (cfg.INSTRN_BUF, cfg.PC_BUF_MOP_SYNC): return "INSTRN_BUF" if a == cfg.INSTRN_BUF else "PC_BUF_MOP_SYNC"
  if cfg.PC_BUF_SEM <= a < cfg.PC_BUF_SEM + 32: return _sem_note(1 << ((a - cfg.PC_BUF_SEM) // 4))
  if cfg.PC_BUF <= a < cfg.PC_BUF + 0x20: return "PC_BUF" + (f"+{a - cfg.PC_BUF:#x}" if a != cfg.PC_BUF else "")
  if cfg.MOP_CFG <= a < cfg.MOP_CFG + 4 * tensix.MOP_CFG_WORDS: return f"mop_cfg[{(a - cfg.MOP_CFG) // 4}]"
  if cfg.TENSIX_CFG <= a < cfg.TENSIX_CFG + 0x10000:
    return f"cfg[{(w := (a - cfg.TENSIX_CFG) // 4)}]" + (f": {fs}" if (fs := cfg_fields(cfg.Space.CONFIG, w, value)) else "")
  if cfg.NOC0_REGS <= a < cfg.NOC0_REGS + 0x20000:
    noc, off = (a - cfg.NOC0_REGS) >> 16, (a - cfg.NOC0_REGS) & 0xFFFF
    return f"noc{noc}.cmd{off // 0x800}.{_NOC_REG_NAMES.get(off % 0x800, hex(off % 0x800))}" if off < 0x2000 else f"noc{noc}+{off:#x}"
  return _L1_NAMES.get(a) or (f"cb_ctrl+{a - abi.KERNEL_CTRL:#x}" if abi.KERNEL_CTRL <= a < abi.KERNEL_CTRL + abi.CTRL_MAX else None)

def fmt_tensix(t:tensix.Tensix) -> tuple[str, str|None]:
  """Format a decoded `Tensix` instruction as `(mnemonic_text, comment_note)`."""
  args = ", ".join(f"{f.name}={v.name if isinstance(v, Enum) and v.name else _imm(int(v.value) if isinstance(v, Enum) else int(v))}"
                   for f in t._fields if f.name not in t._hidden and ((v := getattr(t, f.name)) or t.is_sfpu))
  text, note, op, T = f"tt.{t.name}" + (f" {args}" if args else ""), None, t >> 24, tensix.TensixOp
  if isinstance(t, tensix.SetC16):
    note = cfg_fields(cfg.Space.THREAD, t.word, t.value, nonzero=True) or f"thread[{t.word}] = {_imm(t.value)}"
  elif isinstance(t, tensix.WrCfg):
    names = " ".join(fs for x in range(t.word, t.word + (4 if t.wide else 1)) if (fs := cfg_fields(cfg.Space.CONFIG, x)))
    note = f"cfg[{t.word}{f'..{t.word + 3}' if t.wide else ''}] = gpr[{t.gpr}]" + (f": {names}" if names else "")
  elif isinstance(t, tensix.RdCfg):
    note = f"gpr[{t.gpr}] = cfg[{t.word}]" + (f": {fs}" if (fs := cfg_fields(cfg.Space.CONFIG, t.word)) else "")
  elif isinstance(t, tensix.SfpuMad) and op in (T.SFPMAD, T.SFPADD, T.SFPMUL):
    m, a, b, c = t.mode, "L[L7]" if t.mode & 4 else _lreg(t.src_a), _lreg(t.src_b), _lreg(t.src_c)
    prod = b if a == "1" else a if b == "1" else f"{a}*{b}"
    note = f"{'L[L7]' if m & 8 else _lreg(t.dest)} = {'-' if m & 1 else ''}{prod}" + (f" {'-' if m & 2 else '+'} {c}" if c != "0" or m & 2 else "")
  elif isinstance(t, tensix.SfpuImm16):
    d, k = _lreg(t.dest), _f32(t.imm << 16)
    note = f"{d} = {'-' if t.mode & 1 else ''}{d} * {k}" if op == T.SFPMULI else f"{d} = {k} + {d}"
  elif isinstance(t, tensix.RmwCib):
    sh = 8 * (op - T.RMWCIB0)
    note = cfg_fields(cfg.Space.CONFIG, t.word, t.data << sh, t.mask << sh) or f"cfg[{t.word}] byte {sh // 8}"
  elif t.sem_mask: note = _sem_note(t.sem_mask)
  return text, note

def sfploadi_note(t:tensix.SfpuLoadImm, upper:dict[int, int]) -> str|None:
  """Decode an `SFPLOADI` immediate (combining `UPPER`/`LOWER` pairs via `upper`) into a human-readable note."""
  lreg, mode, imm, L = int(t.lreg), int(t.mode), t.imm, tensix.LoadImm
  name = t.lreg.name if isinstance(t.lreg, Enum) else f"L{lreg}"
  if mode == L.UPPER:
    upper[lreg] = imm
    return None
  if mode == L.LOWER: return f"{name} = {(b := upper.pop(lreg) << 16 | imm):#010x} ({_f32(b)})" if lreg in upper else f"{name}.lo16 = {imm:#x}"
  v = (_f32(imm << 16) if mode == L.FLOATB else f"{struct.unpack('<e', struct.pack('<H', imm))[0]:.6g}" if mode == L.FLOATA else
       imm - (imm >> 15 << 16) if mode == L.SHORT else imm if mode == L.USHORT else None)
  return f"{name} = {v}" if v is not None else None

class _Replay:
  def __init__(self):
    self.slots: dict[int, tuple[str, int]] = {}
    self.recording: tuple[int, int] | None = None
  def play(self, start:int, length:int) -> str:
    hits = [self.slots[s] for s in range(start, start + length) if s in self.slots]
    if not hits: return f"replay[{start}..{start + length - 1}] (not recorded here)"
    runs = ", ".join(n if (c := sum(1 for _ in g)) == 1 else f"{n}×{c}"
                     for n, g in itertools.groupby(n[:6] if n.startswith("RMWCIB") else n for n, _ in hits))
    return f"replay[{start}..{start + length - 1}]: {runs} (recorded at {min(pc for _, pc in hits):x})"

def _tt_word(w:int, replay:_Replay|None=None) -> str:
  if (t := tensix.decode(w)) is None: return hex(w)
  if replay is not None and isinstance(t, tensix.Replay) and not t.record: return f"tt.REPLAY: play {replay.play(t.start, t.length)}"
  return fmt_tensix(t)[0]

def mop_cfg(words:tuple[int, ...], replay:_Replay|None=None) -> tuple[str, list[str]]:
  """Decode a 9-word MOP Template 1 configuration payload into `(summary, body_lines)`."""
  outer, inner, *ops = words
  st, e0, e1, _, l1, _, _ = ops
  def size(w:int) -> int:
    return 0 if w == tensix._MOP_NOP else t.length if isinstance(t := tensix.decode(w), tensix.Replay) and not t.record else 1
  n = outer * (size(st) + inner * (1 + (l1 != tensix._MOP_NOP)) + size(e0) + size(e1))
  names = ("start", "end0", "end1", "loop0", "loop1", "loop0_last", "loop1_last")
  body = [f"{k}: {_tt_word(w, replay)}" for k, w in zip(names, ops) if w != tensix._MOP_NOP and not (k.endswith("_last") and w == ops[3])]
  return f"outer={outer} inner={inner}, {n} instructions", body

class _Regs:
  def __init__(self): self.val, self.tmpl, self.sym, self.sp_sym = {}, {}, {}, {}
  def get(self, r:int) -> int|None: return 0 if r == 0 else self.val.get(r)
  def kill(self, rs:set[int]):
    for d in (self.val, self.tmpl, self.sym):
      for r in rs: d.pop(r, None)
  def step(self, name:str, i, pc:int):
    if name == "sw" and i.rs1 == _SP:
      if (spill := self.sym.get(i.rs2)) is not None: self.sp_sym[i.imm] = spill
      else: self.sp_sym.pop(i.imm, None)
      return
    if not (rd := getattr(i, "rd", 0)): return
    v = t = s = None
    if name in ("lui", "auipc"): v = (pc if name == "auipc" else 0) + (i.imm << 12)
    elif name == "addi":
      if i.imm == 0: v, t, s = self.get(i.rs1), self.tmpl.get(i.rs1), self.sym.get(i.rs1) or ("&kernarg+0x0" if i.rs1 == _S0 else None)
      elif i.rs1 == _S0: s = f"&kernarg+{i.imm:#x}"
      elif (b := self.get(i.rs1)) is not None or i.rs1 == _GP: v = (_GP_VAL if b is None else b) + i.imm
    elif name in rv32.LD_TBL:
      s = self.sp_sym.get(i.imm) if i.rs1 == _SP else _L1_NAMES.get(i.imm) if i.rs1 == 0 else f"kernarg+{i.imm:#x}" if i.rs1 == _S0 else None
    elif name in ("slti", "sltiu") and (rs := self.sym.get(i.rs1)) in _CORE_SYMS: s = f"{rs} < {i.imm}"
    elif name == "sub" and (s1 := self.sym.get(i.rs1)) in _CORE_SYMS and (s2 := self.sym.get(i.rs2)) in _CORE_SYMS: s = f"{s1} - {s2}"
    elif name in ("or", "add", "xor", "and"):
      a, b = self.get(i.rs1), self.get(i.rs2)
      if (a is None) != (b is None) and name != "and": t = a if a is not None else b
      if name == "or": s = self.sym.get(i.rs1) or self.sym.get(i.rs2)
    if v is not None and s is None and abi.KERNEL_CTRL <= (v & 0xFFFFFFFF) < abi.KERNEL_CTRL + abi.CTRL_MAX:
      s = f"cb_ctrl+{(v & 0xFFFFFFFF) - abi.KERNEL_CTRL:#x}"
    for d, x in ((self.val, None if v is None else v & 0xFFFFFFFF), (self.tmpl, None if t is None else t & 0xFFFFFFFF), (self.sym, s)):
      if x is None: d.pop(rd, None)
      else: d[rd] = x

def _named(v:int) -> str: return f"= {v & 0xFFFFFFFF:#x}" + (f" ({n})" if (n := addr_name(v)) is not None else "")

def _mem_note(i, regs:_Regs, role:str, store:bool, replay:_Replay) -> str|None:
  if i.rs1 == _S0: return f"kernarg+{i.imm:#x}"
  if i.rs1 == _SP: return f"{'spill' if store else 'reload'} {s}" if (s := regs.sym.get(i.rs2) if store else regs.sp_sym.get(i.imm)) else None
  if (addr := regs.get(i.rs1)) is None: addr = _GP_VAL if i.rs1 == _GP else cfg.INSTRN_BUF if i.rs1 == _TP and role.startswith("TRISC") else None
  if addr is None: return None
  if store and (addr + i.imm) & 0xFFFFFFFF == cfg.INSTRN_BUF:
    if (v := regs.get(i.rs2)) is not None: return f"INSTRN_BUF <- {_tt_word(v, replay)}"
    if (t := regs.tmpl.get(i.rs2)) is not None and tensix.TENSIX.get(t >> 24) is not None:
      return f"INSTRN_BUF <- {_tt_word(t) if tensix.decode(t) is not None else 'tt.' + tensix.TensixOp(t >> 24).name} | runtime bits"
    return "INSTRN_BUF <- runtime Tensix word"
  return addr_name(addr + i.imm, regs.get(i.rs2) if store else None)

def _branch_note(name:str, i, regs:_Regs) -> str|None:
  if i.imm <= 0: return f"loop while {ABI[i.rs1]} {_CMP[name]} {_imm(v) if (v := regs.get(i.rs2)) is not None else ABI[i.rs2]}"
  s1, s2 = regs.sym.get(i.rs1), regs.sym.get(i.rs2)
  if i.rs1 == 0 and s2 is not None and name == "bge" and " < " in s2: return f"if !({s2})"
  if i.rs2 == 0 and s1 is not None and " - " in s1 and name in ("beq", "bne"): return f"if {s1.replace(' - ', f' {_CMP[name]} ', 1)}"
  if s1 is None and s2 is None: return None
  lhs = s1 or ("0" if i.rs1 == 0 else ABI[i.rs1])
  rhs = s2 or ("0" if i.rs2 == 0 else _imm(v) if (v := regs.get(i.rs2)) is not None else ABI[i.rs2])
  return f"if {lhs} {_CMP[name]} {rhs}"

def fmt_rv(name:str, i, pc:int, regs:_Regs, role:str, replay:_Replay) -> tuple[str, str|None]:
  """Format a decoded RV32I/M instruction as `(assembly_text, comment_note)` using tracked register state."""
  r = ABI.__getitem__
  if name in rv32.R_TBL:
    note = f"= {s1} - {s2}" if name == "sub" and (s1 := regs.sym.get(i.rs1)) in _CORE_SYMS and (s2 := regs.sym.get(i.rs2)) in _CORE_SYMS else None
    return f"{name} {r(i.rd)}, {r(i.rs1)}, {r(i.rs2)}", note
  if name in rv32.SH_TBL: return f"{name} {r(i.rd)}, {r(i.rs1)}, {i.shamt}", None
  if name in rv32.ST_TBL or name in rv32.LD_TBL:
    st = name in rv32.ST_TBL
    return f"{name} {r(i.rs2 if st else i.rd)}, {i.imm}({r(i.rs1)})", _mem_note(i, regs, role, st, replay)
  if name in _CMP: return f"{name} {r(i.rs1)}, {r(i.rs2)}, L_{pc + i.imm:x}", _branch_note(name, i, regs)
  if name in ("lui", "auipc"): return f"{name} {r(i.rd)}, {i.imm:#x}", _named((i.imm << 12) + (pc if name == "auipc" else 0))
  if name == "jal": return f"{'j' if not i.rd else 'call.tt' if i.rd == _T0 else 'call' if i.rd == _RA else f'jal {r(i.rd)},'} L_{pc + i.imm:x}", None
  if name == "jalr":
    if i.rd == 0 and i.imm == 0: return ("ret" if i.rs1 == _RA else "ret.tt" if i.rs1 == _T0 else f"jr {r(i.rs1)}"), None
    if i.rs1 == 0 and i.imm in FW_CALLS: return f"{'tail' if i.rd == 0 else 'call'} {FW_CALLS[i.imm]}", None
    return f"jalr {r(i.rd)}, {i.imm}({r(i.rs1)})", None if (b := regs.get(i.rs1)) is None else hex(b + i.imm)
  if name == "fence": return "fence", None
  if name == "addi":
    if i.rd == 0 and i.rs1 == 0 and i.imm == 0: return "nop", None
    if i.rs1 == 0 or i.imm == 0: return (f"li {r(i.rd)}, {_imm(i.imm)}" if i.rs1 == 0 else f"mv {r(i.rd)}, {r(i.rs1)}"), None
    text = f"addi {r(i.rd)}, {r(i.rs1)}, {_imm(i.imm)}"
    if (b := regs.get(i.rs1)) is not None or i.rs1 == _GP: return text, _named((_GP_VAL if b is None else b) + i.imm)
    if i.rs1 == _S0: return text, f"&kernarg+{i.imm:#x}"
  note = f"= ({s1} < {i.imm})" if name in ("slti", "sltiu") and (s1 := regs.sym.get(i.rs1)) in _CORE_SYMS else None
  return f"{name} {r(i.rd)}, {r(i.rs1)}, {_imm(i.imm)}", note

def _noc_note(role:str, call:int, regs:_Regs) -> str|None:
  def arg(n): return regs.get(_A0 + n)
  def val(n): return str(v) if (v := arg(n)) is not None else f"a{n}"
  def ctrl(n): return (addr_name(v) or f"{v:#x}") if (v := arg(n)) else regs.sym.get(_A0 + n)
  if call == abi.FW_WAIT:
    return "drain NoC" if arg(0) == 0 else (f"wait {c} >= {val(1)}" if (c := ctrl(0)) is not None else None)
  if call == abi.FW_ATOMIC:
    m = "posted +1" if arg(2) == 0 else "fetch-add +1" if arg(2) is not None else "atomic +1"
    return f"{m} to {ctrl(0) or 'a0'} (coord_niu={val(1)})"
  if call == abi.FW_BCAST and arg(1) is not None:
    c = ctrl(3)
    if arg(1) == 0: return f"barrier release ({c}={val(4)})" if c else "barrier release"
    parts = [x for x in (regs.sym.get(_A0), f"post {c}={val(4)}" if c else None) if x]
    return f"multicast {val(1)} B from L1" + (f" ({', '.join(parts)})" if parts else "")
  if role not in ("BRISC", "NCRISC"): return None
  if call == abi.FW_DMA:
    direction = "DRAM -> L1" if role == "BRISC" else "L1 -> DRAM or NoC1 multicast read"
    sr, pitch = arg(3), arg(7)
    size = f"{sr >> 20}x{sr & 0xFFFFF} B" if sr is not None and pitch else f"{val(3)} B"
    return f"NoC DMA {direction}, {size} @ {ctrl(0) or 'a0'}"
  if call == abi.FW_SEND: return f"NoC send {val(3)} B to tile {val(0)}"
  return f"ERISC exchange {val(2)} B" if call == abi.FW_EXCHANGE else None

class _Macros:
  def __init__(self):
    self.templates: dict[int, str] = {}
    self.seqs: dict[int, str] = {}
    self.upper: dict[int, int] = {}
    self.bits: int | None = None
  def update(self, t:tensix.Tensix) -> str|None:
    op, T = t.op, tensix.TensixOp
    if isinstance(t, tensix.SfpuLoadImm):
      if not t.lreg: self.bits = self.upper[0] << 16 | t.imm if t.mode == tensix.LoadImm.LOWER and 0 in self.upper else None
      return sfploadi_note(t, self.upper)
    if (dest := int(getattr(t, "dest", 0))) >= 12:
      self.templates[dest - 12] = t.name
      return f"capture SFPMACRO template[{dest - 12}] = {t.name}"
    if isinstance(t, tensix.SfpuConfig):
      if (idx := t.target - 4) == 4:
        fmt = tensix.SfpuFormat._value2member_map_.get(t.imm & 15)
        return f"SFPMACRO store format={fmt.name if fmt is not None else t.imm & 15}, use load format mask={t.imm >> 4 & 15:#x}"
      if 0 <= idx < 4 and self.bits is not None and not t.mode:
        self.seqs[idx] = ", ".join(
          f"{u} delay={b >> 3 & 7} {('-', 'reserved', 'SFPNOP', 'SFPSTORE')[sel] if sel < 4 else f'T{sel - 4} ' + self.templates.get(sel - 4, '?')}"
          + ("" if i == 3 else " VB" if b & 128 else " VC") + (" L16" if b & 64 else "")
          for i, u in enumerate(("simple", "mad", "round", "store")) if (sel := (b := self.bits >> (8 * i) & 255) & 7))
        return f"SFPMACRO seq[{idx}] = {self.seqs[idx]}"
    if isinstance(t, tensix.SfpuMem) and op == T.SFPLOADMACRO:
      return f"run SFPMACRO seq[{int(t.lreg) >> 2}]  {self.seqs.get(int(t.lreg) >> 2, '')}"
    return None

PC_CATEGORIES = ("compute", "tensix_sync", "cb_wait", "noc_wait", "noc_issue", "scalar", "fw_sync")
_FW_NOC_WAIT = {"fw_wait", "drain", "q_wait_slot", "wait_stage"}
_FW_NOC_ISSUE = {"fw_dma", "dma_slow", "dram_rows", "q_move", "q_retire", "issue_2d",
                 "fw_bcast", "broadcast", "fw_send", "fw_atomic", "atomic_fetch_add", "fw_exchange", "address"}


def _demangle_fw(name: str) -> str:
  if not name.startswith("_Z"): return name
  # Extract last length-prefixed identifier from Itanium C++ mangling (_ZL5drainv, _ZN12_GLOBAL__N_112reset_tensixEv, etc.)
  s = name[3:] if name.startswith(("_ZL", "_ZN")) else name[2:]
  parts: list[str] = []
  i = 0
  while i < len(s) and s[i].isdigit():
    j = i
    while j < len(s) and s[j].isdigit(): j += 1
    n = int(s[i:j])
    if j + n > len(s): break
    seg = s[j:j + n]
    if seg != "_GLOBAL__N_1": parts.append(seg)
    i = j + n
  return parts[-1] if parts else name


def _fw_sym_cat(sym: str) -> str:
  if sym in _FW_NOC_WAIT: return "noc_wait"
  if sym in _FW_NOC_ISSUE: return "noc_issue"
  return "fw_sync"


@functools.cache
def worker_symbols() -> tuple[tuple[int, ...], tuple[tuple[int, int, str, str], ...]]:
  """Parse `fw/build/worker.elf` 32-bit ELF `.symtab` into sorted `(addrs, entries)` for fast PC lookup."""
  elf_path = Path(getenv("TT_LOCAL_FW", str(Path(__file__).resolve().parents[2] / "fw" / "build"))) / "worker.elf"
  syms: list[tuple[int, int, str]] = []
  if elf_path.is_file():
    data = elf_path.read_bytes()
    if len(data) >= 52 and data[:5] == b"\x7fELF\x01":
      e_shoff, _, _, _, _, e_shentsize, e_shnum, _ = struct.unpack_from("<IIHHHHHH", data, 32)
      shdrs = [struct.unpack_from("<10I", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
      for sh in shdrs:
        if sh[1] != 2: continue  # SHT_SYMTAB
        sym_off, sym_sz, str_idx, ent_sz = sh[4], sh[5], sh[6], sh[9] or 16
        str_off, str_sz = shdrs[str_idx][4], shdrs[str_idx][5]
        strtab = data[str_off:str_off + str_sz]
        for off in range(sym_off, sym_off + sym_sz, ent_sz):
          st_name, st_val, st_size, st_info, _, st_shndx = struct.unpack_from("<IIIBBH", data, off)
          stype = st_info & 0xF
          if st_shndx == 0 or st_val < 0x200 or st_val >= 0x5000 or stype not in (0, 2): continue
          end = strtab.find(b"\x00", st_name)
          raw = strtab[st_name:end if end != -1 else len(strtab)].decode("ascii", "replace")
          if not raw or raw.startswith(("$", ".L")): continue
          syms.append((st_val, st_size, _demangle_fw(raw)))
  if not syms:
    syms = [(a, 4, name) for a, name in FW_CALLS.items()]
  # Deduplicate by start address (prefer larger/non-underscore names)
  by_addr: dict[int, tuple[int, str]] = {}
  for addr, sz, name in syms:
    prev = by_addr.get(addr)
    if prev is None or (prev[1].startswith("_") and not name.startswith("_")) or sz > prev[0]:
      by_addr[addr] = (sz, name)
  ordered = sorted((a, sz, name) for a, (sz, name) in by_addr.items())
  entries: list[tuple[int, int, str, str]] = []
  for idx, (a, sz, name) in enumerate(ordered):
    end = a + sz if sz > 0 else (ordered[idx + 1][0] if idx + 1 < len(ordered) else 0x4800)
    entries.append((a, max(end, a + 4), name, _fw_sym_cat(name)))
  return tuple(e[0] for e in entries), tuple(entries)


def symbolize_fw_pc(pc: int) -> tuple[str, str, str]:
  """Return `(sym_name, formatted_label, category)` for a worker firmware PC (`0x0200..0x4800`)."""
  addrs, entries = worker_symbols()
  idx = bisect.bisect_right(addrs, pc) - 1
  if idx >= 0:
    a, end, name, cat = entries[idx]
    if pc < end or (idx + 1 < len(entries) and pc < entries[idx + 1][0]) or pc < 0x4800:
      off = pc - a
      return name, (f"[fw] {name}+{off:#x}" if off else f"[fw] {name}"), cat
  return "worker", "[fw/worker]", "fw_sync"


def _analyze_role(img:bytes, role:str, entry:int, end:int) -> tuple[str, int, int, dict[int, dict], list[tuple[int, int, str, str]]]:
  regs, replay, macros, mop, ntt, words, preds, writes = _Regs(), _Replay(), _Macros(), {}, 0, {}, {}, {}
  for pc in range(entry, end - 3, 4):
    words[pc] = w = struct.unpack_from("<I", img, pc)[0]
    if w & 3 != 3 or (d := rv32.rv_decode(w)) is None: continue
    name, i = d
    if name in _CMP or name == "jal": preds.setdefault(pc + i.imm, []).append(pc)
    writes[pc] = _CALL_WRITES if name == "jalr" else {i.rd}
    if name == "jalr" and i.rd == 0 and not any(img[pc + 4:end]): break
  loops = [(t, p) for t, ps in preds.items() for p in ps if t <= p]
  lines = [f"# {role}  entry +0x{entry:04x}"]
  insts: dict[int, dict] = {}
  prev_pcbuf_rd: int | None = None
  for pc, w in words.items():
    indent = "  " * sum(t <= pc <= p for t, p in loops)
    if pc in preds:
      lines.append(f"{'':8}{indent}L_{pc:x}:")
      lo, hi = min(pc, *preds[pc]), max(pc, *preds[pc])
      regs.kill(set().union(*(v for p, v in writes.items() if lo <= p <= hi)))
      prev_pcbuf_rd = None
    text, note, direct_cat = f".word {w:#010x}", None, None
    next_pcbuf_rd: int | None = None
    if w & 3 != 3:
      ntt += 1
      if (t := tensix.decode(word := tensix.outline(w))) is not None:
        text, note = fmt_tensix(t)
        direct_cat = "cb_wait" if t.op == tensix.TensixOp.SEMWAIT else "compute"
        if t.is_sfpu: note = macros.update(t) or note
        if t.op == tensix.TensixOp.MOP and len(mop) == 9:
          summary, body = mop_cfg(tuple(mop[i] for i in range(9)), replay)
          body += [macros.update(m) or "" for mw in dict.fromkeys(mop[i] for i in range(2, 9))
                   if (m := tensix.decode(mw)) is not None and m.op == tensix.TensixOp.SFPLOADMACRO]
          note = summary + "".join(f"\n{'':10}# {line}" for line in body)
      if replay.recording is not None:
        slot, left = replay.recording
        replay.slots[slot], text = (t.name if t else hex(word), pc), f"  replay[{slot:02d}]  {text}"
        replay.recording = (slot + 1, left - 1) if left > 1 else None
      elif isinstance(t, tensix.Replay):
        if t.record and t.length:
          replay.recording = (t.start, t.length)
          note = f"record replay[{t.start}..{t.start + t.length - 1}]" + (" and execute" if t.execute else "")
        else: note = "play " + replay.play(t.start, t.length)
    elif (d := rv32.rv_decode(w)) is not None:
      name, i = d
      text, note = fmt_rv(name, i, pc, regs, role, replay)
      if name == "sw" and (base := regs.get(i.rs1)) is not None and cfg.MOP_CFG <= (addr := (base + i.imm) & 0xffffffff) < cfg.MOP_CFG + 36:
        idx, value = (addr - cfg.MOP_CFG) // 4, regs.get(i.rs2)
        if value is None: mop.pop(idx, None)
        else: mop[idx], note = value, f"mop_cfg[{idx}] = " + (str(value) if idx < 2 else _tt_word(value, replay))
      if name == "jalr" and i.rs1 == 0 and i.imm in FW_CALLS:
        note = _noc_note(role, i.imm, regs)
        direct_cat = "noc_wait" if i.imm == abi.FW_WAIT else "noc_issue"
      elif note and note.startswith("INSTRN_BUF <-"):
        direct_cat = "compute"
      elif note and note.startswith("PC_BUF"):
        direct_cat = "tensix_sync"
        if name in rv32.LD_TBL and i.rd: next_pcbuf_rd = i.rd
      elif prev_pcbuf_rd is not None and name == "andi" and i.rs1 == prev_pcbuf_rd and i.imm == 0:
        note = "stall on PC_BUF drain"
        direct_cat = "tensix_sync"
      regs.step(name, i, pc)
      if name in ("jal", "jalr"): regs.kill(writes[pc])
    prev_pcbuf_rd = next_pcbuf_rd
    asm_line = f"{text}  # {note.splitlines()[0]}" if note else text
    insts[pc] = {"text": text, "note": note or "", "asm": asm_line, "cat": direct_cat, "word": w, "indent": indent, "label": pc in preds}
    line = f"  {pc:04x}  {indent}{text}"
    lines.append(f"{line:<48}  # {note}" if note else line)

  # Classify loops (innermost first) and assign loop-context categories to RV32 control instructions
  loop_info: list[tuple[int, int, str, str]] = []
  sorted_loops = sorted(set(loops), key=lambda lp: (lp[1] - lp[0], lp[0]))
  for lo, hi in sorted_loops:
    body = [insts[p] for p in insts if lo <= p <= hi]
    if not body: continue
    cats = {b["cat"] for b in body if b["cat"]}
    cb_refs = [m.group(0) for b in body for m in (re.search(r"cb_ctrl\+0x[0-9a-fA-F]+", b["note"]),) if m]
    if len(body) <= 8 and cb_refs and not (cats & {"compute", "noc_issue"}):
      lcat, ldesc = "cb_wait", f"spin wait {cb_refs[0]}"
    elif "compute" in cats:
      tt_ops = [b["text"].split()[0] for b in body if b["text"].strip().startswith("tt.")]
      tag = next((x for x in tt_ops if x in ("tt.MOP", "tt.MVMUL", "tt.SFPMAD", "tt.SFPLOADMACRO", "tt.UNPACR", "tt.PACR")), tt_ops[0] if tt_ops else "Tensix")
      lcat, ldesc = "compute", f"{tag} loop ({len(body)} insts)"
    elif "noc_wait" in cats and "noc_issue" not in cats:
      lcat, ldesc = "noc_wait", "NoC/CB wait loop"
    elif "noc_issue" in cats:
      lcat, ldesc = "noc_issue", "NoC DMA/mcast loop"
    elif "cb_wait" in cats:
      lcat, ldesc = "cb_wait", "semaphore wait loop"
    else:
      lcat, ldesc = "scalar", f"RV32 loop ({len(body)} insts)"
    loop_info.append((lo, hi, lcat, ldesc))

  for pc, info in insts.items():
    if info["cat"] is not None: continue
    # Pick innermost enclosing loop if any
    for lo, hi, lcat, _ in loop_info:
      if lo <= pc <= hi:
        info["cat"] = lcat
        break
    if info["cat"] is None:
      info["cat"] = "scalar"
  return "\n".join(lines), len(words) - ntt, ntt, insts, loop_info


def _listing(img:bytes, role:str, entry:int, end:int) -> tuple[str, int, int]:
  src, nrv, ntt, _, _ = _analyze_role(img, role, entry, end)
  return src, nrv, ntt


def analyze_image(img: bytes) -> list[dict]:
  """Return per-RISC instruction maps (`rel_pc -> {text, note, asm, cat}`) and loop descriptors."""
  if len(img) < abi.PROG_HDR_BYTES: return [{"insts": {}, "loops": []} for _ in range(5)]
  *entries, _, _, _ = struct.unpack_from("<8I", img)
  out = []
  for role, entry in zip(("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2"), entries):
    if not abi.PROG_HDR_BYTES <= entry < len(img):
      out.append({"insts": {}, "loops": []})
    else:
      end = min((e for e in entries if e > entry), default=len(img))
      _, _, _, insts, loops = _analyze_role(img, role, entry, end)
      out.append({"insts": insts, "loops": loops})
  return out


def annotate_listing(src: str, role_prof: dict | None, *, hot_only: bool = False) -> str:
  """Overlay `% time` and ASCII heat bars onto a single RISC's disassembly listing (like `perf annotate`)."""
  if not role_prof or not role_prof.get("total"): return src
  pcs = role_prof.get("pcs") or {}
  fw = role_prof.get("fw") or []
  lines = src.splitlines()
  out: list[str] = []
  for line in lines:
    s = line.lstrip()
    if len(s) >= 6 and all(c in "0123456789abcdefABCDEF" for c in s[:4]) and s[4:6] == "  ":
      key = s[:4].lower()
      hit = pcs.get(key)
      pct = float(hit["pct"]) if hit else 0.0
      if hot_only and pct <= 0.0: continue
      bar = ("#" * max(1, min(8, int(round(pct / 12.5))))).ljust(8) if pct > 0 else "        "
      prefix = f"{pct:5.1f}% [{bar}] " if pct > 0 else "                 "
      out.append(prefix + line)
    elif not hot_only or line.startswith("#"):
      out.append(("" if line.startswith("#") else "                 ") + line)
  if fw:
    out.append("")
    out.append("# Firmware time (worker.elf):")
    for f in fw[:8]:
      pct = float(f["pct"])
      bar = ("#" * max(1, min(8, int(round(pct / 12.5))))).ljust(8)
      out.append(f"{pct:5.1f}% [{bar}]   [fw] {f['sym']:<20s}  ({f['cat']}, {f['count']} samples)")
  return "\n".join(out)

_ROLE_COLOR = {"BRISC": "CYAN", "NCRISC": "MAGENTA", "TRISC0": "BLUE", "TRISC1": "GREEN", "TRISC2": "YELLOW"}
_SYNC_OPS = {"tt.STALLWAIT", "tt.SEMWAIT", "tt.SEMPOST", "tt.SEMGET", "tt.SEMINIT", "fence"}


def _paint(s: str, col: str | None, color: bool) -> str: return colored(s, col) if color and col else s


def _fold_rmwcib(run: list[tuple[int, dict]], indent: str, color: bool) -> list[str]:
  words: dict[int, list[int]] = {}
  for _, info in run:
    t = tensix.decode(tensix.outline(info["word"]))
    if not isinstance(t, tensix.RmwCib): continue
    sh = 8 * ((t >> 24) - tensix.TensixOp.RMWCIB0)
    entry = words.setdefault(t.word, [0, 0])
    entry[0] |= t.data << sh
    entry[1] |= t.mask << sh
  fields: list[str] = []
  for w, (val, mask) in words.items():
    fs = cfg_fields(cfg.Space.CONFIG, w, val, mask)
    fields.extend(fs.split() if fs else [f"cfg[{w}]={val:#x}"])
  # Drop zero-valued fields if there are many, keeping non-zero settings readable; if all zero keep them.
  nz = [f for f in fields if not f.endswith("=0")]
  shown = nz or fields
  dropped = len(fields) - len(shown)
  pc0, pc1 = run[0][0], run[-1][0]
  tag = f"{pc0:04x}..{pc1:04x}" if len(run) > 1 else f"{pc0:04x}"
  nw = f"{len(run)} {'write' if len(run) == 1 else 'writes'}"
  prefix = f"  {_paint(tag, 'BLACK', color)}  {indent}{_paint(f'cfg ({nw}):', 'BLACK', color)} "
  out, cur = [], []
  for f in shown:
    if cur and sum(len(x) + 2 for x in cur) + len(f) > 84:
      out.append((prefix if not out else f"{'':10}{indent}  ") + _paint(", ".join(cur), "BLACK", color))
      cur = []
    cur.append(f)
  if dropped: cur.append(f"+{dropped} zeroed")
  if cur: out.append((prefix if not out else f"{'':10}{indent}  ") + _paint(", ".join(cur), "BLACK", color))
  return out


def _inst_color(text: str, note: str) -> str | None:
  op = text.lstrip().split()[0] if text.strip() else ""
  if op in _SYNC_OPS or "FW_WAIT" in text or "PC_BUF" in note: return "YELLOW"
  if "FW_DMA" in text or "FW_BCAST" in text or "FW_SEND" in text or "FW_ATOMIC" in text or "FW_EXCHANGE" in text: return "CYAN"
  if op.startswith(("tt.RMWCIB", "tt.SETC16")): return "BLACK"
  if op.startswith("tt.SETADC"): return "green"
  if op.startswith("tt."): return "GREEN"
  if op in _CMP or op in ("j", "jal", "call", "call.tt", "tail", "ret", "ret.tt", "jr"): return "magenta"
  return None


def _format_role_lines(img: bytes, label: str, entry: int, end: int, *, color: bool = True, fold_cfg: bool = True) -> tuple[str, list[str], int, int]:
  role = label.split()[0]
  _, nrv, ntt, insts, _ = _analyze_role(img, role, entry, end)
  if nrv <= 1 and ntt == 0:
    return _paint(f"[{label}]  (idle)", "BLACK", color), [], nrv, ntt
  counts = ", ".join(x for x in (f"{nrv} RV32" if nrv else "", f"{ntt} Tensix" if ntt else "") if x)
  hdr = f"{_paint(f'[{label}]', _ROLE_COLOR[role], color)}  {_paint(counts, 'BLACK', color)}"
  out: list[str] = []
  items = list(insts.items())
  i = 0
  while i < len(items):
    pc, info = items[i]
    indent = info["indent"]
    if info["label"]: out.append(f"{'':8}{indent}{_paint(f'L_{pc:x}:', 'MAGENTA', color)}")
    if fold_cfg and info["text"].startswith("tt.RMWCIB"):
      run = [(pc, info)]
      while i + 1 < len(items) and not items[i + 1][1]["label"] and items[i + 1][1]["text"].startswith("tt.RMWCIB"):
        i += 1
        run.append(items[i])
      out.extend(_fold_rmwcib(run, indent, color))
      i += 1
      continue
    text, note = info["text"], info["note"]
    col = _inst_color(text, note)
    body = f"{indent}{text}"
    pad = max(2, 42 - len(body))
    line = f"  {_paint(f'{pc:04x}', 'BLACK', color)}  {_paint(body, col, color)}"
    if note:
      first, *rest = note.splitlines()
      line += f"{' ' * pad}{_paint('# ' + first, 'BLACK', color)}"
      for r in rest: line += f"\n{'':8}{_paint(r.lstrip(), 'BLACK', color)}"
    out.append(line)
    i += 1
  return hdr, out, nrv, ntt


def format_disasm(img: bytes, *, color: bool = True, fold_cfg: bool = True) -> str:
  """Format a compact, colorized 5-RISC disassembly for terminal display (no encoding column, optional config folding)."""
  if len(img) < abi.PROG_HDR_BYTES: raise ValueError("truncated TT program")
  *entries, _, _, _ = struct.unpack_from("<8I", img)
  out: list[str] = []
  for label, entry in zip(("BRISC read", "NCRISC write", "TRISC0 unpack", "TRISC1 math", "TRISC2 pack"), entries):
    if not abi.PROG_HDR_BYTES <= entry < len(img): continue
    end = min((e for e in entries if e > entry), default=len(img))
    hdr, lines, _, _ = _format_role_lines(img, label, entry, end, color=color, fold_cfg=fold_cfg)
    out.append(hdr)
    out.extend(lines)
  return "\n".join(out)


def disassemble_folded(img: bytes) -> list[dict]:
  """Disassemble each of the 5 RISCs with both raw (`src`) and config-folded (`folded`) listings for VIZ."""
  if len(img) < abi.PROG_HDR_BYTES: raise ValueError("truncated TT program")
  *entries, _, _, _ = struct.unpack_from("<8I", img)
  tabs = []
  for label, entry in zip(("BRISC read", "NCRISC write", "TRISC0 unpack", "TRISC1 math", "TRISC2 pack"), entries):
    if not abi.PROG_HDR_BYTES <= entry < len(img): raise ValueError(f"bad {label} entry {entry:#x}")
    end = min((e for e in entries if e > entry), default=len(img))
    raw_src, nrv, ntt = _listing(img, label.split()[0], entry, end)
    hdr, folded_lines, _, _ = _format_role_lines(img, label, entry, end, color=False, fold_cfg=True)
    tabs.append({
      "name": label, "role": label.split()[0], "rv32": nrv, "tensix": ntt, "idle": nrv <= 1 and ntt == 0,
      "src": raw_src, "folded": "\n".join([hdr, *folded_lines]),
    })
  return tabs


def disassemble(img:bytes) -> list[dict]:
  """Disassemble a packed 5-RISC worker binary `img` into overview and per-RISC listing tabs."""
  if len(img) < abi.PROG_HDR_BYTES: raise ValueError("truncated TT program")
  *entries, ctrl, active, flags = struct.unpack_from("<8I", img)
  lines = [f"# Blackhole   {active or 'all'} workers   {len(img)} B program   {ctrl} B control   flags={flags:#x}",
           "", "RISC                 Entry    RV32  Tensix"]
  tabs = []
  for role, entry in zip(("BRISC read", "NCRISC write", "TRISC0 unpack", "TRISC1 math", "TRISC2 pack"), entries):
    if not abi.PROG_HDR_BYTES <= entry < len(img): raise ValueError(f"bad {role} entry {entry:#x}")
    src, nrv, ntt = _listing(img, role.split()[0], entry, min((e for e in entries if e > entry), default=len(img)))
    lines.append(f"{role:19}  {entry:04x}   {nrv:5d}   {ntt:5d}")
    tabs.append({"name": role, "src": src, "lang": "tensix", "metadata": [{"label": "RV32", "value": nrv}, {"label": "Tensix", "value": ntt}]})
  return [{"name": "Overview", "src": "\n".join(lines), "lang": "python"}, *tabs]
