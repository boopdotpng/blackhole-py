"""Human-readable kernel listings: the traced IR, each core's IR after the split, and each core's RV32IM + inline Tensix
disassembly. Used by DEBUG=N and by print(compiled_kernel)."""
from __future__ import annotations
import struct
from enum import Enum, Flag
from tinygrad.uop.ops import Ops, UOp
from ..helpers import ansilen, colored, ljust
from . import isa
from .ttops import ROLES, TTOps, code, is_ring, is_tt, operands, ring_of, src0, value

# ---- IR ----

ROLE_JOB = {"brisc": "data movement · NoC 0", "ncrisc": "data movement · NoC 1", "trisc0": "unpack · L1 → Src",
            "trisc1": "math · FPU + SFPU", "trisc2": "pack · Dst → L1"}

_SYNC = (TTOps.RING_RESERVE, TTOps.RING_PUSH, TTOps.RING_WAIT, TTOps.RING_POP, TTOps.SEM_POST, TTOps.SEM_GET,
         TTOps.SEM_WAIT_ZERO, TTOps.SEM_WAIT_MAX, TTOps.STALL, TTOps.DRAIN, TTOps.RELEASE_SRCA)   # added by the split
_COLOR = {TTOps.DRAM_TO_L1: "blue", TTOps.L1_TO_DRAM: "blue", TTOps.UNPACK: "cyan", TTOps.UNPACK_SRCA: "cyan",
          TTOps.SRCA_TO_DST: "cyan", TTOps.PACK: "cyan", **{k: "yellow" for k in _SYNC}}
_SCALAR = {Ops.ADD: "+", Ops.SUB: "-", Ops.MUL: "*", Ops.TRUNCDIV: "/", Ops.TRUNCMOD: "%", Ops.AND: "&", Ops.OR: "|",
           Ops.XOR: "^", Ops.SHL: "<<", Ops.SHR: ">>", Ops.CMPLT: "<", Ops.CMPNE: "!=", Ops.CMPEQ: "=="}

def format_ir(ops: list[UOp], *, color: bool | None = None) -> list[str]:
  """One core's linear program: scalars as `s3 = s1 * 10`, loops and ifs indented, then the instructions."""
  kw = lambda s: colored(s, "magenta", bold=True, on=color)  # noqa: E731
  names: dict[UOp, str] = {}
  n = 0
  def v(u: UOp) -> str:
    while u.op in (Ops.CAST, Ops.AFTER): u = u.src[0]
    if u.op is Ops.CONST: return f"{u.arg:g}" if isinstance(u.arg, float) else str(u.arg)
    if u in names: return names[u]
    if is_ring(u): return f"l1@{ring_of(u).addr:#x}"
    if is_tt(u): return code(u).name.lower()
    if u.op is Ops.PARAM: return u.arg.name or f"p{u.arg.slot}"
    return u.op.name.lower()
  lines, depth = [], 0
  for u in ops:
    pad = "  " * depth
    if u.op in (Ops.END, Ops.ENDIF): depth -= 1
    elif u.op is Ops.RANGE:
      names[u] = f"i{u.arg[1]}"
      lines.append(f"{pad}{kw('for')} {names[u]} in 0..{v(u.src[0])}:"); depth += 1
    elif u.op is Ops.IF: lines.append(f"{pad}{kw('if')} {v(u.src[0])}:"); depth += 1
    elif u.op in (Ops.SPECIAL, Ops.PARAM): names[u] = u.arg if u.op is Ops.SPECIAL else (u.arg.name or f"p{u.arg.slot}")
    elif u.op in _SCALAR:
      names[u], n = f"s{n}", n + 1
      lines.append(f"{pad}{colored(names[u], dim=True, on=color)} = {v(u.src[0])} {_SCALAR[u.op]} {v(u.src[1])}")
    elif is_tt(u) and code(u) not in (TTOps.RECV, TTOps.RING):
      k, o, s0 = code(u), operands(u), src0(u)
      if k is TTOps.STALL: args = f"{_flags(o[0], isa.Stall)} until {_flags(o[1], isa.Wait)}"
      elif k.name.startswith("SEM_"): args = f"sem{value(o[0])}" + (f"  stall={_flags(o[1], isa.Stall)}" if "WAIT" in k.name else "")
      else: args = " ".join(v(x) for x in o)
      note = colored(f"  # {s0.op.name.lower()}", dim=True, on=color) if s0 is not None else ""
      name = colored(k.name.lower(), _COLOR.get(k, "green"), on=color)
      lines.append(f"{pad}{ljust(name, 15)} {args}{note}".rstrip())
  return lines

def _flags(u: UOp, kind) -> str: return "|".join(f.name.lower() for f in kind if f.bit_count() == 1 and int(value(u)) & f) or "-"

# ---- RV32IM + inline Tensix disassembly ----

REG = ["zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
       "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"]
_BR = {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}
_LD, _ST = {0: "lb", 1: "lh", 2: "lw", 4: "lbu", 5: "lhu"}, {0: "sb", 1: "sh", 2: "sw"}
_OPI = {0: "addi", 2: "slti", 3: "sltiu", 4: "xori", 6: "ori", 7: "andi"}
_OP = {(0, 0): "add", (0x20, 0): "sub", (0, 1): "sll", (0, 2): "slt", (0, 3): "sltu", (0, 4): "xor", (0, 5): "srl",
       (0x20, 5): "sra", (0, 6): "or", (0, 7): "and", **{(1, f): n for f, n in enumerate(
       ("mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"))}}

def _as(cls, w): return int.__new__(cls, w)

def _rv(w: int, pc: int, labels: dict[int, str], c) -> tuple[str, str]:
  op, f3, rd, rs1, rs2 = w & 0x7F, w >> 12 & 7, REG[w >> 7 & 31], REG[w >> 15 & 31], REG[w >> 20 & 31]
  r, imm = lambda s: c(s, "reg"), lambda v: c(str(v), "imm")
  tgt = lambda off: c(labels.get(pc + off, f"{pc + off:#06x}"), "label")  # noqa: E731
  if op == 0x37: return "lui", f"{r(rd)}, {imm(hex(_as(isa.U, w).imm))}"
  if op == 0x17: return "auipc", f"{r(rd)}, {imm(hex(_as(isa.U, w).imm))}"
  if op == 0x6F:
    off = _as(isa.J, w).imm
    return ("j", tgt(off)) if rd == "zero" else ("call", tgt(off)) if rd == "ra" else ("jal", f"{r(rd)}, {tgt(off)}")
  if op == 0x67:
    i = _as(isa.I, w).imm
    if rd == "zero" and rs1 == "ra" and i == 0: return "ret", ""
    return "jalr", f"{r(rd)}, {imm(i)}({r(rs1)})"
  if op == 0x63 and f3 in _BR:
    off = _as(isa.B, w).imm
    if rs2 == "zero" and f3 in (0, 1): return _BR[f3] + "z", f"{r(rs1)}, {tgt(off)}"
    return _BR[f3], f"{r(rs1)}, {r(rs2)}, {tgt(off)}"
  if op == 0x03 and f3 in _LD: return _LD[f3], f"{r(rd)}, {imm(_as(isa.I, w).imm)}({r(rs1)})"
  if op == 0x23 and f3 in _ST: return _ST[f3], f"{r(rs2)}, {imm(_as(isa.S, w).imm)}({r(rs1)})"
  if op == 0x13:
    if f3 in (1, 5): return {1: "slli", 5: "srai" if w >> 30 & 1 else "srli"}[f3], f"{r(rd)}, {r(rs1)}, {imm(w >> 20 & 31)}"
    i = _as(isa.I, w).imm
    if f3 == 0 and rs1 == "zero": return ("nop", "") if rd == "zero" else ("li", f"{r(rd)}, {imm(i)}")
    if f3 == 0 and i == 0: return "mv", f"{r(rd)}, {r(rs1)}"
    return _OPI[f3], f"{r(rd)}, {r(rs1)}, {imm(i)}"
  if op == 0x33 and (n := _OP.get((w >> 25, f3))): return n, f"{r(rd)}, {r(rs1)}, {r(rs2)}"
  if op == 0x0F: return "fence", ""
  if op == 0x2F and f3 == 2 and (n := {0: "amoadd.w", 1: "amoswap.w"}.get(w >> 27)): return n, f"{r(rd)}, {r(rs2)}, ({r(rs1)})"
  if op == 0x73 and f3: return ("csrr", f"{r(rd)}, {imm(hex(w >> 20))}") if f3 == 2 and rs1 == "zero" else \
    (["", "csrrw", "csrrs", "csrrc", "", "csrrwi", "csrrsi", "csrrci"][f3], f"{r(rd)}, {imm(hex(w >> 20))}, {r(rs1)}")
  return ".word", imm(f"{w:#010x}")

def _tensix(t: int, c) -> tuple[str, str]:
  inst = isa.decode(t)
  if inst is None: return "tt.word", c(f"{t:#010x}", "imm")
  hidden = isa._HIDDEN.get(type(inst), ())
  parts = []
  for f in type(inst)._fields:
    k, v = f.name, getattr(inst, f.name)
    if k in hidden or (not v and f.enum is not isa.LReg): continue   # register operands print even when they're l0
    s = (v.name or str(int(v))).lower() if isinstance(v, (Enum, Flag)) else hex(v) if "imm" in k and v > 9 else str(v)
    parts.append(f"{k}={c(s, 'imm')}")
  return inst.name, " ".join(parts)

def disassemble(code: bytes, *, color: bool | None = None) -> list[str]:
  words = struct.unpack(f"<{len(code) // 4}I", code[:len(code) // 4 * 4])
  # branch/jump targets get labels
  targets = set()
  for i, w in enumerate(words):
    if w & 3 != 3: continue
    if w & 0x7F == 0x6F: targets.add(i * 4 + _as(isa.J, w).imm)
    elif w & 0x7F == 0x63: targets.add(i * 4 + _as(isa.B, w).imm)
  labels = {t: f".L{n}" for n, t in enumerate(sorted(t for t in targets if 0 <= t <= len(code)))}
  if len(code) in labels: labels[len(code)] = ".end"
  kinds = {"reg": ("cyan", False), "imm": ("yellow", False), "label": ("magenta", False)}
  c = lambda s, k: colored(s, kinds[k][0], on=color)  # noqa: E731
  lines, lui = [], {}
  for i, w in enumerate(words):
    pc = i * 4
    if pc in labels: lines.append(colored(labels[pc] + ":", "magenta", on=color))
    note = ""
    if w & 3 != 3:   # an inline Tensix instruction (stored rotated left by 2; RV32 words always end in 0b11)
      mn, ops = _tensix((w >> 2 | w << 30) & 0xFFFFFFFF, c)
      mn = colored(mn, "green", bold=True, on=color)
      lui = {}
    else:
      mn, ops = _rv(w, pc, labels, c)
      rd = w >> 7 & 31
      if mn == "lui": lui = {rd: _as(isa.U, w).imm << 12}; note = f"{lui[rd]:#x}"
      elif mn == "addi" and rd in lui and (w >> 15 & 31) == rd:
        note, lui = f"= {(lui[rd] + _as(isa.I, w).imm) & 0xFFFFFFFF:#x}", {}
      else: lui = {}
    addr = colored(f"{pc:5x}", dim=True, on=color)
    raw = colored(f"{w:08x}", dim=True, on=color)
    line = f"  {addr}  {raw}  {ljust(mn, 10)} {ops}"
    if note: line = ljust(line, 64) + colored(f"# {note}", dim=True, on=color)
    lines.append(line)
  if len(code) in labels: lines.append(colored(".end:", "magenta", on=color))
  lines.append(colored("        (falls into the firmware's return stub)", dim=True, on=color))
  return lines

# ---- whole kernel ----

def _rule(title: str, width: int, ch: str, color: bool | None, **kw) -> str:
  head = f"{ch * 2} {title} "
  return colored(head, **kw, on=color) + colored(ch * max(0, width - ansilen(head)), dim=True, on=color)

def format_kernel(kernel, streams: dict[str, list], images: dict[str, bytes], level: int = 4, *,
                  args_bytes: int = 0, cores: int | None = None, color: bool | None = None) -> str:
  W = 100
  code = sum(len(b) for b in images.values())
  where = f"{cores} cores" if cores is not None else f"grid {kernel.grid}"
  summary = f"{kernel.name}  {where} · {len(kernel.args)} args · {args_bytes} B args · {code} B code"
  if level <= 1:
    sizes = " ".join(f"{r} {len(images[r])}" for r in ROLES if r in images)
    return f"{colored('compiled', 'green', on=color)} {ljust(colored(kernel.name, bold=True, on=color), 28)} " \
           f"{where:>10}  {colored(sizes, dim=True, on=color)}  args {args_bytes} B"
  out = [_rule(summary, W, "━", color, bold=True)]
  for r in ROLES:
    n = len(images.get(r, b""))
    job = ROLE_JOB[r] if n else colored("idle", dim=True, on=color)
    out.append(f"  {ljust(colored(r.upper(), bold=True, on=color), 8)} {ljust(job, 26)} {n:6d} B  {n // 4:5d} insts")
  out += ["", colored("  UIR (the traced UOp graph)", "white", bold=True, on=color)]
  out += ["    " + line for line in kernel.uir().split("\n")]
  if level >= 3:
    for r in ROLES:
      if not streams.get(r): continue
      n = len(images.get(r, b""))
      out += ["", _rule(f"{r.upper()} · {ROLE_JOB[r]} · {n} B", W, "─", color, bold=True)]
      out += ["    " + line for line in format_ir(streams[r], color=color)]
      if level >= 4 and n:
        out += ["", *disassemble(images[r], color=color)]
  return "\n".join(out)
