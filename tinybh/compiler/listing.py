"""Human-readable kernel listings: the traced IR, each core's IR after the split, and each core's RV32IM + inline Tensix
disassembly. Used by DEBUG=N and by print(compiled_kernel)."""
from __future__ import annotations
import dataclasses, struct
from enum import Enum, Flag
from ..dtype import DType
from ..helpers import ansilen, colored, ljust  # noqa: F401 (colored is re-exported for dsl.py)
from . import ir, isa

# ---- IR ----

ROLE_JOB = {"brisc": "data movement · NoC 0", "ncrisc": "data movement · NoC 1", "trisc0": "unpack · L1 → Src",
            "trisc1": "math · FPU + SFPU", "trisc2": "pack · Dst → L1"}

_MOVE = (ir.DmaRd, ir.DmaWr, ir.DmaMcast, ir.DmaPut, ir.L1Copy, ir.L1Zero, ir.SyncSet, ir.SyncAdd, ir.Wait)
_SYNC = (ir.CbOp, ir.SemOp, ir.StallOp, ir.BankOp, ir.DmaWait)   # inserted by the split, never written by hand
_UNPACK_PACK = (ir.Load, ir.Store, ir.Move)
_MATH = (ir.Zero, ir.Matmul, ir.MatmulTile, ir.FpuElw)
_SCALAR = (ir.SImm, ir.SMov, ir.SArg, ir.SCore, ir.SBin, ir.SLd, ir.SSt)

def _color_of(op) -> tuple[str | None, bool]:
  if isinstance(op, _MOVE): return "blue", False
  if isinstance(op, _SYNC): return "yellow", False
  if isinstance(op, _UNPACK_PACK): return "cyan", False
  if isinstance(op, _MATH): return "green", True
  if isinstance(op, _SCALAR): return None, False
  return "green", False   # SFPU vector ops

def _v(x) -> str:
  if isinstance(x, ir.L1Buf): return x.name
  if isinstance(x, (ir.DstBuf, ir.SVal, ir.SFlag)): return x.name
  if isinstance(x, DType): return str(x)
  if isinstance(x, Enum): return str(x.value)
  if isinstance(x, float): return f"{x:g}"
  if isinstance(x, tuple): return "(" + ", ".join(map(_v, x)) + ")"
  return repr(x)

def _name(op) -> str:
  if isinstance(op, ir.DmaRd): return "dma_read"
  if isinstance(op, ir.DmaWr): return "dma_write"
  if isinstance(op, (ir.VBin, ir.VUnary)): return op.op.value
  if isinstance(op, ir.VReduce): return f"reduce_{op.op.value}.{op.axis.value}"
  if isinstance(op, ir.VTileReduce): return f"tile_{op.op.value}{op.width}"
  if isinstance(op, ir.FpuElw): return f"fpu_{op.op.value}"
  if isinstance(op, ir.CbOp): return f"cb.{op.kind}"
  if isinstance(op, ir.SemOp): return f"sem.{op.kind}"
  if isinstance(op, ir.BankOp): return f"bank.{op.kind}"
  if isinstance(op, ir.StallOp): return "stall"
  if isinstance(op, ir.SBin): return f"s.{op.op}"
  n = type(op).__name__
  return "".join("_" + c.lower() if c.isupper() and i else c.lower() for i, c in enumerate(n))

_INFIX = {"add": "+", "sub": "-", "mul": "*"}
_SHOWN = {"op", "kind", "role", "dst"}    # folded into the name or printed as `dst =`
_POSITIONAL = ("a", "b", "c", "src", "lhs", "rhs", "val", "buf", "flag", "cond")

def _args(op) -> str:
  if isinstance(op, ir.DmaRd): return f"{_v(op.l1)} ← {_v(op.ext)}" + _rest(op, {"l1", "ext", "noc"}) + f"  noc{op.noc}"
  if isinstance(op, ir.DmaWr): return f"{_v(op.ext)} ← {_v(op.l1)}" + _rest(op, {"l1", "ext", "noc"}) + f"  noc{op.noc}"
  if isinstance(op, ir.Load): return f"{_v(op.dst)} ← {_v(op.l1)}" + _rest(op, {"l1"})
  if isinstance(op, ir.Store): return f"{_v(op.l1)} ← {_v(op.src)}" + _rest(op, {"l1", "src"})
  if isinstance(op, ir.Move): return f"{_v(op.dst)} ← {_v(op.src)}" + _rest(op, {"src"})
  if isinstance(op, ir.StallOp): return f"{op.stall} until {op.wait}"
  if isinstance(op, ir.CbOp): return _v(op.buf)
  if isinstance(op, ir.SemOp): return f"s{op.sem}  stall={op.stall}"
  if isinstance(op, ir.BankOp): return ""
  if isinstance(op, ir.VBin) and (sym := _INFIX.get(op.op.value)):
    return f"{_v(op.dst)} = {_v(op.a)} {sym} {_v(op.b)}" + _rest(op, {"a", "b"})
  if isinstance(op, (ir.VReduce, ir.VBcast)): return f"{_v(op.dst)} = {_v(op.src)}" + _rest(op, {"src", "axis"})
  pos = [_v(v) for f in _POSITIONAL if hasattr(op, f) and f not in _SHOWN and (v := getattr(op, f)) is not None]
  dst = _v(op.dst) if hasattr(op, "dst") else ""
  head = f"{dst} = {', '.join(pos)}" if dst and pos else dst or ", ".join(pos)
  return (head + _rest(op, set(_POSITIONAL))).strip()

def _rest(op, skip: set[str]) -> str:
  out = []
  for f in dataclasses.fields(op):
    if f.name in skip or f.name in _SHOWN: continue
    v = getattr(op, f.name)
    if f.default is not dataclasses.MISSING and v == f.default: continue
    if isinstance(v, int) and not isinstance(v, bool) and f.name in ("off", "l1_off", "ext_off") and v == 0: continue
    if isinstance(v, DType) and f.name == "fmt": out.append(str(v)); continue
    if f.name == "nbytes" and isinstance(v, int): out.append(f"{v} B"); continue
    if v is True: out.append(f.name); continue
    out.append(f"{f.name}={_v(v)}")
  return ("  " + " ".join(out)) if out else ""

def format_ir(ops: list, indent: int = 0, *, color: bool | None = None) -> list[str]:
  pad, lines = "  " * indent, []
  kw = lambda s: colored(s, "magenta", bold=True, on=color)  # noqa: E731
  for op in ops:
    if isinstance(op, ir.Loop):
      step = f" step {op.step}" if op.step != 1 else ""
      lines.append(f"{pad}{kw('for')} {_v(op.iv)} in {_v(op.start)}..{_v(op.end)}{step}:")
      lines += format_ir(op.body, indent + 1, color=color)
    elif isinstance(op, ir.If):
      lines.append(f"{pad}{kw('if')} {_v(op.cond)}:")
      lines += format_ir(op.then_body, indent + 1, color=color)
      if op.else_body:
        lines.append(f"{pad}{kw('else')}:")
        lines += format_ir(op.else_body, indent + 1, color=color)
    elif isinstance(op, ir.DstScope):
      lines.append(f"{pad}{kw('dst_scope')} {op.mode.value}:")
      lines += format_ir(op.body, indent + 1, color=color)
    else:
      c, bold = _color_of(op)
      lines.append(f"{pad}{ljust(colored(_name(op), c, bold=bold, on=color), 15)} {_args(op)}".rstrip())
  return lines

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
  """(mnemonic, operands) for one RV32IM word; `c` colors an operand kind."""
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

def format_kernel(kernel: ir.Kernel, streams: dict[str, list], images: dict[str, bytes], level: int = 4, *,
                  args_bytes: int = 0, cores: int | None = None, color: bool | None = None) -> str:
  W = 100
  code = sum(len(b) for b in images.values())
  where = f"{cores} cores" if cores is not None else f"grid {kernel.grid}"
  summary = f"{kernel.name}  {where} · {len(kernel.params)} params · {args_bytes} B args · {code} B code"
  if level <= 1:
    sizes = " ".join(f"{r} {len(images[r])}" for r in ir.ROLES if r in images)
    return f"{colored('compiled', 'green', on=color)} {ljust(colored(kernel.name, bold=True, on=color), 28)} " \
           f"{where:>10}  {colored(sizes, dim=True, on=color)}  args {args_bytes} B"
  out = [_rule(summary, W, "━", color, bold=True)]
  for r in ir.ROLES:
    n = len(images.get(r, b""))
    job = ROLE_JOB[r] if n else colored("idle", dim=True, on=color)
    out.append(f"  {ljust(colored(r.upper(), bold=True, on=color), 8)} {ljust(job, 26)} {n:6d} B  {n // 4:5d} insts")
  if kernel.streams is None:
    out += ["", colored("  traced (one stream, as written)", "white", bold=True, on=color)]
    out += ["    " + line for line in format_ir(kernel.body, color=color)]
  else:
    out += ["", colored("  hand-written (5 streams, nothing inserted)", "white", bold=True, on=color)]
  if level >= 3:
    for r in ir.ROLES:
      if not streams.get(r): continue
      n = len(images.get(r, b""))
      out += ["", _rule(f"{r.upper()} · {ROLE_JOB[r]} · {n} B", W, "─", color, bold=True)]
      out += ["    " + line for line in format_ir(streams[r], color=color)]
      if level >= 4 and n:
        out += ["", *disassemble(images[r], color=color)]
  return "\n".join(out)
