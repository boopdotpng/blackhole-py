"""Disassembler for compiled 5-RISC Blackhole worker binary images (RV32 + inline Tensix opcodes)."""
from __future__ import annotations
import bisect, functools, re, struct
from enum import Enum
from pathlib import Path
from tinybh.autogen import cfg, rv32, tensix
from tinybh.asm import CALL_CLOBBERS, SERVICES
from tinybh.helpers import colored, getenv
from tinybh.runtime import abi

ABI, _GP_VAL = rv32.REG_NAMES, abi.KERNEL_CTRL + 0x800
_RA, _GP, _TP, _T0, _S0 = 1, 3, 4, 5, 8
FW_CALLS, _CALL_WRITES = {a: s[0] for a, s in SERVICES.items()}, {r.idx for r in CALL_CLOBBERS}
_L1_NAMES = {getattr(abi, k): k for k in ("CORE_X", "CORE_Y", "CORE_ID", "CORE_NOC", "NCRISC_GO", "WORK_READY", "STEP_EPOCH", "TRISC_BOOT")}
_CMP = {"beq": "==", "bne": "!=", "blt": "<", "bge": ">=", "bltu": "<u", "bgeu": ">=u"}
_ROLE_LABELS = ("BRISC read", "NCRISC write", "TRISC0 unpack", "TRISC1 math", "TRISC2 pack")
_ROLE_COLOR = {"BRISC": "CYAN", "NCRISC": "MAGENTA", "TRISC0": "BLUE", "TRISC1": "GREEN", "TRISC2": "YELLOW"}
_SYNC_OPS = {"tt.STALLWAIT", "tt.SEMWAIT", "tt.SEMPOST", "tt.SEMGET", "tt.SEMINIT", "fence"}
PC_CATEGORIES = ("compute", "tensix_sync", "cb_wait", "noc_wait", "noc_issue", "scalar", "fw_sync")
_FW_NOC_WAIT = {"fw_wait", "drain", "finish_batch", "finish_tickets", "q_wait_slot", "wait_stage"}
_FW_NOC_ISSUE = {"fw_dma", "dma", "dma_slow", "dram_rows", "q_move", "q_retire", "issue_2d",
                 "fw_bcast", "broadcast", "fw_mcast", "fw_put", "fw_send", "send", "fw_atomic", "atomic_fetch_add", "fw_exchange", "address"}

def _imm(v: int) -> str: return str(v) if -10 < v < 10 else hex(v)
def _sem_note(mask: int) -> str: return ", ".join(f"sem{i}" for i in range(8) if mask & (1 << i))
def _paint(s: str, col: str | None, color: bool) -> str: return colored(s, col) if color and col else s

def cfg_fields(space: cfg.Space, word: int, value: int | None = None, mask: int = 0xFFFFFFFF, nonzero: bool = False) -> str:
  fs = [f for f in cfg.CFG_FIELDS.get((space, word), ()) if f.mask & mask]
  if value is None: return " ".join(f.name for f in fs)
  vals = [(f.name, (value & f.mask) >> f.shift) for f in fs]
  if nonzero and any(v for _, v in vals): vals = [(n, v) for n, v in vals if v]
  return " ".join(f"{n}={d.name if 'fmt' in n and (d := cfg.DataFormat._value2member_map_.get(v)) else _imm(v)}" for n, v in vals)

def addr_name(a: int, value: int | None = None) -> str | None:
  a &= 0xFFFFFFFF
  if a in (cfg.INSTRN_BUF, cfg.PC_BUF_MOP_SYNC): return "INSTRN_BUF" if a == cfg.INSTRN_BUF else "PC_BUF_MOP_SYNC"
  if cfg.PC_BUF_SEM <= a < cfg.PC_BUF_SEM + 32: return _sem_note(1 << ((a - cfg.PC_BUF_SEM) // 4))
  if cfg.PC_BUF <= a < cfg.PC_BUF + 0x20: return "PC_BUF" + (f"+{a - cfg.PC_BUF:#x}" if a != cfg.PC_BUF else "")
  if cfg.MOP_CFG <= a < cfg.MOP_CFG + 4 * tensix.MOP_CFG_WORDS: return f"mop_cfg[{(a - cfg.MOP_CFG) // 4}]"
  if cfg.TENSIX_CFG <= a < cfg.TENSIX_CFG + 0x10000:
    return f"cfg[{(w := (a - cfg.TENSIX_CFG) // 4)}]" + (f": {fs}" if (fs := cfg_fields(cfg.Space.CONFIG, w, value)) else "")
  if cfg.NOC0_REGS <= a < cfg.NOC0_REGS + 0x20000:
    return f"noc{(a - cfg.NOC0_REGS) >> 16}+{(a - cfg.NOC0_REGS) & 0xFFFF:#x}"
  return _L1_NAMES.get(a) or (f"cb_ctrl+{a - abi.KERNEL_CTRL:#x}" if abi.KERNEL_CTRL <= a < abi.KERNEL_CTRL + abi.CTRL_MAX else None)

def fmt_tensix(t: tensix.Tensix) -> tuple[str, str | None]:
  args = ", ".join(f"{f.name}={v.name if isinstance(v, Enum) and v.name else _imm(int(v.value) if isinstance(v, Enum) else int(v))}"
                   for f in t._fields if f.name not in t._hidden and ((v := getattr(t, f.name)) or t.is_sfpu))
  text, note, op = f"tt.{t.name}" + (f" {args}" if args else ""), None, t >> 24
  if isinstance(t, tensix.SetC16): note = cfg_fields(cfg.Space.THREAD, t.word, t.value, nonzero=True) or f"thread[{t.word}] = {_imm(t.value)}"
  elif isinstance(t, tensix.RmwCib):
    sh = 8 * (op - tensix.TensixOp.RMWCIB0)
    note = cfg_fields(cfg.Space.CONFIG, t.word, t.data << sh, t.mask << sh) or f"cfg[{t.word}] byte {sh // 8}"
  elif t.sem_mask: note = _sem_note(t.sem_mask)
  return text, note

def fmt_rv(name: str, i, pc: int, regs: dict[int, int], role: str) -> tuple[str, str | None]:
  r, get = ABI.__getitem__, lambda x: 0 if x == 0 else regs.get(x)
  if name in rv32.R_TBL: return f"{name} {r(i.rd)}, {r(i.rs1)}, {r(i.rs2)}", None
  if name in rv32.SH_TBL: return f"{name} {r(i.rd)}, {r(i.rs1)}, {i.shamt}", None
  if name in rv32.ST_TBL or name in rv32.LD_TBL:
    st = name in rv32.ST_TBL
    addr = get(i.rs1) if i.rs1 != _GP else _GP_VAL
    if addr is None and i.rs1 == _TP and role.startswith("TRISC"): addr = cfg.INSTRN_BUF
    note = (f"kernarg+{i.imm:#x}" if i.rs1 == _S0 else None if addr is None else
            "INSTRN_BUF <- Tensix" if st and (addr + i.imm) & 0xFFFFFFFF == cfg.INSTRN_BUF else
            addr_name(addr + i.imm, get(i.rs2) if st else None))
    return f"{name} {r(i.rs2 if st else i.rd)}, {i.imm}({r(i.rs1)})", note
  if name in _CMP: return f"{name} {r(i.rs1)}, {r(i.rs2)}, L_{pc + i.imm:x}", None
  if name in ("lui", "auipc"):
    v = ((i.imm << 12) + (pc if name == "auipc" else 0)) & 0xFFFFFFFF
    return f"{name} {r(i.rd)}, {i.imm:#x}", f"= {v:#x}" + (f" ({n})" if (n := addr_name(v)) else "")
  if name == "jal": return f"{'j' if not i.rd else 'call.tt' if i.rd == _T0 else 'call' if i.rd == _RA else f'jal {r(i.rd)},'} L_{pc + i.imm:x}", None
  if name == "jalr":
    if i.rd == 0 and i.imm == 0: return ("ret" if i.rs1 == _RA else "ret.tt" if i.rs1 == _T0 else f"jr {r(i.rs1)}"), None
    if i.rs1 == 0 and i.imm in FW_CALLS: return f"{'tail' if i.rd == 0 else 'call'} {FW_CALLS[i.imm]}", None
    return f"jalr {r(i.rd)}, {i.imm}({r(i.rs1)})", None if (b := get(i.rs1)) is None else hex(b + i.imm)
  if name == "fence": return "fence", None
  if name == "addi":
    if i.rd == 0 and i.rs1 == 0 and i.imm == 0: return "nop", None
    if i.rs1 == 0 or i.imm == 0: return (f"li {r(i.rd)}, {_imm(i.imm)}" if i.rs1 == 0 else f"mv {r(i.rd)}, {r(i.rs1)}"), None
    text = f"addi {r(i.rd)}, {r(i.rs1)}, {_imm(i.imm)}"
    if (b := get(i.rs1)) is not None or i.rs1 == _GP:
      v = ((_GP_VAL if b is None else b) + i.imm) & 0xFFFFFFFF
      return text, f"= {v:#x}" + (f" ({n})" if (n := addr_name(v)) else "")
    return text, (f"&kernarg+{i.imm:#x}" if i.rs1 == _S0 else None)
  return f"{name} {r(i.rd)}, {r(i.rs1)}, {_imm(i.imm)}", None

def _demangle_fw(name: str) -> str:
  if not name.startswith("_Z"): return name
  s, parts, i = name[3 if name.startswith(("_ZL", "_ZN")) else 2:], [], 0
  while m := re.match(r"(\d+)", s[i:]):
    n, j = int(m.group(1)), i + m.end()
    if j + n > len(s): break
    if (seg := s[j:j + n]) != "_GLOBAL__N_1": parts.append(seg)
    i = j + n
  return parts[-1] if parts else name

@functools.cache
def worker_symbols() -> tuple[tuple[int, ...], tuple[tuple[int, int, str, str], ...]]:
  """Parse `fw/build/worker.elf` 32-bit ELF `.symtab` into sorted `(addrs, entries)` for fast PC lookup."""
  elf_path = Path(getenv("TT_LOCAL_FW", str(Path(__file__).resolve().parents[2] / "fw" / "build"))) / "worker.elf"
  syms: list[tuple[int, int, str]] = []
  if elf_path.is_file() and len(data := elf_path.read_bytes()) >= 52 and data[:5] == b"\x7fELF\x01":
    e_shoff, _, _, _, _, e_shentsize, e_shnum, _ = struct.unpack_from("<IIHHHHHH", data, 32)
    shdrs = [struct.unpack_from("<10I", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    for sh in shdrs:
      if sh[1] != 2: continue
      sym_off, sym_sz, str_idx, ent_sz = sh[4], sh[5], sh[6], sh[9] or 16
      strtab = data[shdrs[str_idx][4]:shdrs[str_idx][4] + shdrs[str_idx][5]]
      for off in range(sym_off, sym_off + sym_sz, ent_sz):
        st_name, st_val, st_size, st_info, _, st_shndx = struct.unpack_from("<IIIBBH", data, off)
        if st_shndx and 0x200 <= st_val < 0x5000 and (st_info & 0xF) in (0, 2):
          raw = strtab[st_name:strtab.find(b"\x00", st_name)].decode("ascii", "replace")
          if raw and not raw.startswith(("$", ".L")): syms.append((st_val, st_size, _demangle_fw(raw)))
  if not syms: syms = [(a, 4, name) for a, name in FW_CALLS.items()]
  by_addr: dict[int, tuple[int, str]] = {}
  for addr, sz, name in syms:
    prev = by_addr.get(addr)
    if prev is None or (prev[1].startswith("_") and not name.startswith("_")) or sz > prev[0]: by_addr[addr] = (sz, name)
  ordered = sorted((a, sz, name) for a, (sz, name) in by_addr.items())
  entries = tuple(
    (a, max(a + sz if sz > 0 else (ordered[idx + 1][0] if idx + 1 < len(ordered) else 0x4800), a + 4),
     name, "noc_wait" if name in _FW_NOC_WAIT else "noc_issue" if name in _FW_NOC_ISSUE else "fw_sync")
    for idx, (a, sz, name) in enumerate(ordered)
  )
  return tuple(e[0] for e in entries), entries

def symbolize_fw_pc(pc: int) -> tuple[str, str, str]:
  addrs, entries = worker_symbols()
  if (idx := bisect.bisect_right(addrs, pc) - 1) >= 0:
    a, end, name, cat = entries[idx]
    if pc < end or (idx + 1 < len(entries) and pc < entries[idx + 1][0]) or pc < 0x4800:
      return name, (f"[fw] {name}+{pc - a:#x}" if pc != a else f"[fw] {name}"), cat
  return "worker", "[fw/worker]", "fw_sync"

def _analyze_role(img: bytes, role: str, entry: int, end: int):
  regs: dict[int, int] = {}
  ntt, words, preds, writes = 0, {}, {}, {}
  for pc in range(entry, end - 3, 4):
    words[pc] = w = struct.unpack_from("<I", img, pc)[0]
    if w & 3 != 3 or (d := rv32.rv_decode(w)) is None: continue
    name, i = d
    if name in _CMP or name == "jal": preds.setdefault(pc + i.imm, []).append(pc)
    writes[pc] = _CALL_WRITES if name == "jalr" else {i.rd}
    if name == "jalr" and i.rd == 0 and not any(img[pc + 4:end]): break
  loops = [(t, p) for t, ps in preds.items() for p in ps if t <= p]
  insts, prev_pcbuf_rd = {}, None
  for pc, w in words.items():
    indent = "  " * sum(t <= pc <= p for t, p in loops)
    if pc in preds:
      lo, hi = min(pc, *preds[pc]), max(pc, *preds[pc])
      for r in set().union(*(v for p, v in writes.items() if lo <= p <= hi)): regs.pop(r, None)
      prev_pcbuf_rd = None
    text, note, direct_cat, next_pcbuf_rd = f".word {w:#010x}", None, None, None
    if w & 3 != 3:
      ntt += 1
      if (t := tensix.decode(tensix.outline(w))) is not None:
        text, note = fmt_tensix(t)
        direct_cat = "cb_wait" if t.op == tensix.TensixOp.SEMWAIT else "compute"
    elif (d := rv32.rv_decode(w)) is not None:
      name, i = d
      text, note = fmt_rv(name, i, pc, regs, role)
      if name == "jalr" and i.rs1 == 0 and i.imm in FW_CALLS: direct_cat = "noc_wait" if i.imm == abi.FW_WAIT else "noc_issue"
      elif note and note.startswith("INSTRN_BUF"): direct_cat = "compute"
      elif note and note.startswith("PC_BUF"):
        direct_cat = "tensix_sync"
        if name in rv32.LD_TBL and i.rd: next_pcbuf_rd = i.rd
      elif prev_pcbuf_rd is not None and name == "andi" and i.rs1 == prev_pcbuf_rd and i.imm == 0:
        note, direct_cat = "stall on PC_BUF drain", "tensix_sync"
      if rd := getattr(i, "rd", 0):
        v = ((pc if name == "auipc" else 0) + (i.imm << 12) if name in ("lui", "auipc") else
             (0 if i.rs1 == 0 else _GP_VAL if i.rs1 == _GP else regs.get(i.rs1)) + i.imm
             if name == "addi" and (i.rs1 in (0, _GP) or i.rs1 in regs) else None)
        if v is None: regs.pop(rd, None)
        else: regs[rd] = v & 0xFFFFFFFF
      if name in ("jal", "jalr"):
        for r in writes[pc]: regs.pop(r, None)
    prev_pcbuf_rd = next_pcbuf_rd
    insts[pc] = {"text": text, "note": note or "", "asm": f"{text}  # {note}" if note else text,
                 "cat": direct_cat, "word": w, "indent": indent, "label": pc in preds}
  loop_info: list[tuple[int, int, str, str]] = []
  for lo, hi in sorted(set(loops), key=lambda lp: (lp[1] - lp[0], lp[0])):
    if not (body := [insts[p] for p in insts if lo <= p <= hi]): continue
    cats = {b["cat"] for b in body if b["cat"]}
    cb_refs = [m.group(0) for b in body if (m := re.search(r"cb_ctrl\+0x[0-9a-fA-F]+", b["note"]))]
    if len(body) <= 8 and cb_refs and not (cats & {"compute", "noc_issue"}): lcat, ldesc = "cb_wait", f"spin wait {cb_refs[0]}"
    elif "compute" in cats:
      tt_ops = [b["text"].split()[0] for b in body if b["text"].strip().startswith("tt.")]
      tag = next((x for x in tt_ops if x in ("tt.MOP", "tt.MVMUL", "tt.SFPMAD", "tt.SFPLOADMACRO", "tt.UNPACR", "tt.PACR")), tt_ops[0] if tt_ops else "Tensix")
      lcat, ldesc = "compute", f"{tag} loop ({len(body)} insts)"
    elif "noc_wait" in cats and "noc_issue" not in cats: lcat, ldesc = "noc_wait", "NoC/CB wait loop"
    elif "noc_issue" in cats: lcat, ldesc = "noc_issue", "NoC DMA/mcast loop"
    elif "cb_wait" in cats: lcat, ldesc = "cb_wait", "semaphore wait loop"
    else: lcat, ldesc = "scalar", f"RV32 loop ({len(body)} insts)"
    loop_info.append((lo, hi, lcat, ldesc))
  for info in insts.values():
    if info["cat"] is None:
      info["cat"] = next((lcat for lo, hi, lcat, _ in loop_info if lo <= info.get("_pc", -1) <= hi), "scalar")
  # Fill loop-inherited categories using actual pc keys
  for pc, info in insts.items():
    if info["cat"] == "scalar":
      info["cat"] = next((lcat for lo, hi, lcat, _ in loop_info if lo <= pc <= hi), "scalar")
  return len(words) - ntt, ntt, insts, loop_info

def _iter_roles(img: bytes, *, strict: bool = True):
  if len(img) < abi.PROG_HDR_BYTES:
    if strict: raise ValueError("truncated TT program")
    return
  *entries, _, _, _ = struct.unpack_from("<8I", img)
  for label, entry in zip(_ROLE_LABELS, entries):
    valid = abi.PROG_HDR_BYTES <= entry < len(img)
    if not valid and strict: raise ValueError(f"bad {label} entry {entry:#x}")
    yield label, label.split()[0], entry, (min((e for e in entries if e > entry), default=len(img)) if valid else -1)

def analyze_image(img: bytes) -> list[dict]:
  """Return per-RISC instruction maps (`rel_pc -> {text, note, asm, cat}`) and loop descriptors."""
  if len(img) < abi.PROG_HDR_BYTES: return [{"insts": {}, "loops": []} for _ in range(5)]
  out = []
  for _, role, entry, end in _iter_roles(img, strict=False):
    if end < 0: out.append({"insts": {}, "loops": []})
    else:
      _, _, insts, loops = _analyze_role(img, role, entry, end)
      out.append({"insts": insts, "loops": loops})
  return out

def _fold_rmwcib(run: list[tuple[int, dict]], indent: str, color: bool) -> str:
  words: dict[int, list[int]] = {}
  for _, info in run:
    if isinstance(t := tensix.decode(tensix.outline(info["word"])), tensix.RmwCib):
      sh, e = 8 * ((t >> 24) - tensix.TensixOp.RMWCIB0), words.setdefault(t.word, [0, 0])
      e[0] |= t.data << sh; e[1] |= t.mask << sh
  fields = [x for w, (val, mask) in words.items() for x in (cfg_fields(cfg.Space.CONFIG, w, val, mask).split() or [f"cfg[{w}]={val:#x}"])]
  shown = [f for f in fields if not f.endswith("=0")] or fields
  dropped = len(fields) - len(shown)
  tag = f"{run[0][0]:04x}..{run[-1][0]:04x}" if len(run) > 1 else f"{run[0][0]:04x}"
  tail = f", +{dropped} zeroed" if dropped else ""
  return f"  {_paint(tag, 'BLACK', color)}  {indent}{_paint(f'cfg ({len(run)}): ' + ', '.join(shown) + tail, 'BLACK', color)}"

def _inst_color(text: str, note: str) -> str | None:
  op = text.lstrip().split()[0] if text.strip() else ""
  if op in _SYNC_OPS or "FW_WAIT" in text or "PC_BUF" in note: return "YELLOW"
  if any(k in text for k in ("FW_DMA", "FW_BCAST", "FW_MCAST", "FW_PUT", "FW_SEND", "FW_ATOMIC", "FW_EXCHANGE")): return "CYAN"
  if op.startswith(("tt.RMWCIB", "tt.SETC16")): return "BLACK"
  if op.startswith("tt.SETADC"): return "green"
  if op.startswith("tt."): return "GREEN"
  return "magenta" if (op in _CMP or op in ("j", "jal", "call", "call.tt", "tail", "ret", "ret.tt", "jr")) else None

def _render_role(label: str, role: str, nrv: int, ntt: int, insts: dict, *, color: bool = True, fold_cfg: bool = True) -> tuple[str, list[str]]:
  if nrv <= 1 and ntt == 0: return _paint(f"[{label}]  (idle)", "BLACK", color), []
  counts = ", ".join(x for x in (f"{nrv} RV32" if nrv else "", f"{ntt} Tensix" if ntt else "") if x)
  hdr = f"{_paint(f'[{label}]', _ROLE_COLOR[role], color)}  {_paint(counts, 'BLACK', color)}"
  out, items, i = [], list(insts.items()), 0
  while i < len(items):
    pc, info = items[i]
    indent = info["indent"]
    if info["label"]: out.append(f"{'':8}{indent}{_paint(f'L_{pc:x}:', 'MAGENTA', color)}")
    if fold_cfg and info["text"].startswith("tt.RMWCIB"):
      run = [(pc, info)]
      while i + 1 < len(items) and not items[i + 1][1]["label"] and items[i + 1][1]["text"].startswith("tt.RMWCIB"):
        i += 1; run.append(items[i])
      out.append(_fold_rmwcib(run, indent, color)); i += 1; continue
    text, note, body = info["text"], info["note"], f"{indent}{info['text']}"
    line = f"  {_paint(f'{pc:04x}', 'BLACK', color)}  {_paint(body, _inst_color(text, note), color)}"
    if note: line += f"{' ' * max(2, 42 - len(body))}{_paint('# ' + note, 'BLACK', color)}"
    out.append(line); i += 1
  return hdr, out

def format_disasm(img: bytes, *, color: bool = True, fold_cfg: bool = True) -> str:
  """Format a compact, colorized 5-RISC disassembly for terminal display."""
  out: list[str] = []
  for label, role, entry, end in _iter_roles(img, strict=False):
    if end < 0: continue
    nrv, ntt, insts, _ = _analyze_role(img, role, entry, end)
    hdr, lines = _render_role(label, role, nrv, ntt, insts, color=color, fold_cfg=fold_cfg)
    out.extend((hdr, *lines))
  return "\n".join(out)

def disassemble(img: bytes) -> list[dict]:
  """Disassemble each of the 5 RISCs with both raw (`src`) and config-folded (`folded`) listings."""
  tabs = []
  for label, role, entry, end in _iter_roles(img, strict=True):
    nrv, ntt, insts, _ = _analyze_role(img, role, entry, end)
    hdr, raw_lines = _render_role(label, role, nrv, ntt, insts, color=False, fold_cfg=False)
    _, folded_lines = _render_role(label, role, nrv, ntt, insts, color=False, fold_cfg=True)
    tabs.append({"name": label, "role": role, "rv32": nrv, "tensix": ntt, "idle": nrv <= 1 and ntt == 0,
                 "src": "\n".join([hdr, *raw_lines]), "folded": "\n".join([hdr, *folded_lines])})
  return tabs
