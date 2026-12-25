"""Post-Codegen Assembly & Sync Auditor (Layer 4 + Layer 3.1) for blackhole-py (tinybh).

Inspects the final lowered Tensix instruction streams (TRISC0..2) and final
register-allocated RV32IM instruction streams (BRISC, NCRISC, TRISC0..2) for:
  - severity="hazard": potential hardware hang or silent corruption bugs
  - severity="perf":   codegen inefficiencies (unhoisted configs, RV32 LICM,
                       redundant stalls/SFPNOPs/fences/moves/li/DMA stores,
                       REPLAY/MOP reloads in loops, MOP fallbacks)

Pure CPU / offline compilation only — never touches /dev/tenstorrent.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

# Ensure repo root is importable when invoked directly as a script
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from tinybh.hw import cfg, tensix as tt
from tinybh.hw.program import (
  CTRL_MAX, KERNEL_CTRL, LINK_BASE, PROG_EXCHANGE, PROG_MAX_BYTES,
  PROG_READ_PORTS, Image,
)
from tinybh.kernel.asm import (
  ARGS, GP, PReg, RA, RInst, RV32Builder, S0, SAVED, SP, T0, TP, ZERO,
  _BR_TBL, _I_TBL, _LD_TBL, _R_TBL, _SH_TBL, _ST_TBL, _encode_and_relax,
  _fits12, assemble_rv32,
)
from tinybh.kernel.emit import ProgramEmitter
from tinybh.kernel.ir import BRISC, MATH, NCRISC, PACK, UNPACK, Kernel
from tinybh.kernel.noc import emit_noc
from tinybh.kernel.streams import StreamProgram, lower_kernel
from tinybh.kernel.sym import Const, Sym, Var, sym
from tinybh.kernel.tensix import (
  UNITS, TxConfig, TxConfigDyn, TxDrain, TxItem, TxLoop, TxMopLoad, TxRecord,
  TxSettle, TxSfpuDrain, TxSfpuSetup, TxStoreCtr, TxWaitCtr, TxWhen, TxWord,
  _MSP, _STALL_FOR, _config_want, _iter_items, _loads_mem, _may_skip,
  lower_trisc,
)

W, S, O = tt.Wait, tt.Stall, tt.TensixOp

RISC_LABELS = {
  UNPACK: "TRISC0",
  MATH: "TRISC1",
  PACK: "TRISC2",
  BRISC: "BRISC",
  NCRISC: "NCRISC",
}

_ALL_BUSY_UNITS = int(UNITS | W.THCON)
_CALL_CLOBBERED: frozenset[PReg] = frozenset({RA, T0, *ARGS})
_IMMUTABLE_L1_ADDRS: frozenset[int] = frozenset({
  cfg.CORE_ID, cfg.CORE_X, cfg.CORE_Y, cfg.CORE_NOC,
  cfg.GRID_X, cfg.GRID_Y, cfg.NUM_WORKERS,
})
_IMMUTABLE_BASE_REGS: frozenset[PReg] = frozenset({ZERO, S0, GP, TP})
_RMW_OPS = (O.RMWCIB0, O.RMWCIB1, O.RMWCIB2, O.RMWCIB3)
_CFG_WRITE_OPS = frozenset({O.SETC16, *_RMW_OPS, O.WRCFG, O.CFGSHIFTMASK})
_PURE_ARITH_OPS = frozenset({*_R_TBL, *_I_TBL, *_SH_TBL})
_BRANCH_OPS = frozenset(_BR_TBL)
_LOAD_OPS = frozenset(_LD_TBL)
_STORE_OPS = frozenset(_ST_TBL)

# Volatile hardware strobe config words that trigger side effects on write
_STROBE_THREAD_WORDS = frozenset({41})  # unpack_ctx_reset / unpack_ctx_inc
_STROBE_CFG_WORDS = frozenset({4})      # math.state_reset

WARN_CODE_BYTES = 28 * 1024
MAX_CODE_BYTES = PROG_MAX_BYTES  # 32 KiB


# **** Structured Findings & Result Types ****

@dataclass(frozen=True, slots=True)
class Finding:
  severity: Literal["hazard", "perf"]
  category: str
  risc: str
  kernel: str
  message: str
  location: str = ""

  def fmt(self) -> str:
    loc = f" @{self.location}" if self.location else ""
    return f"[{self.severity.upper():6s}] {self.kernel} ({self.risc}{loc}) {self.category}: {self.message}"


@dataclass
class AuditResult:
  name: str
  hazards: list[Finding] = field(default_factory=list)
  perfs: list[Finding] = field(default_factory=list)
  metrics: dict[str, Any] = field(default_factory=dict)

  @property
  def ok(self) -> bool:
    return not self.hazards


# **** Tensix Post-Codegen Auditor (TRISC0..2) ****

def _loop_bounds(x: TxLoop) -> tuple[int, int]:
  if isinstance(x.n, int):
    return x.n, x.n
  s = sym(x.n)
  return int(s.vmin), int(s.vmax)


def _is_multi_loop(x: TxItem) -> bool:
  return isinstance(x, TxLoop) and _loop_bounds(x)[1] > 1


def _has_nested_multi_loop(items: list[TxItem]) -> bool:
  for x in items:
    if _is_multi_loop(x):
      return True
    if isinstance(x, (TxLoop, TxWhen)) and _has_nested_multi_loop(x.body):
      return True
  return False


def _fixed_words(items: list[TxItem]) -> list[tt.Tensix]:
  ws = [x.word for x in items if isinstance(x, TxWord) and x.dyn is None]
  return ws if len(ws) == len(items) else []


def _expand_mop_template(
  tmpl: tuple[int, ...],
  replay_slots: dict[int, tt.Tensix],
) -> tuple[list[tt.Tensix], list[tt.Tensix], bool]:
  """Return (first_iter_words, last_iter_words, repeats) for a 9-word MOP Template 1."""
  outer, inner, start_w, e0_w, e1_w, l0_w, l1_w, l0_last_w, l1_last_w = tmpl
  mop_nop = int(tt.NOP())

  def decode_slot(raw: int) -> list[tt.Tensix]:
    if raw == mop_nop:
      return []
    dec = tt.decode(raw)
    if dec is None:
      return []
    if dec.op is O.REPLAY and dec.record == 0:
      return [replay_slots[s] for s in range(dec.start, dec.start + dec.length) if s in replay_slots]
    return [dec]

  st_ws = decode_slot(start_w)
  e0_ws = decode_slot(e0_w)
  e1_ws = decode_slot(e1_w)
  l0_ws = decode_slot(l0_w)
  l1_ws = decode_slot(l1_w)
  l0_last_ws = decode_slot(l0_last_w)
  l1_last_ws = decode_slot(l1_last_w)

  # Build representative first iteration and last iteration
  if outer == 1 and inner == 1:
    body = [*st_ws, *l0_last_ws, *l1_last_ws, *e0_ws, *e1_ws]
    return body, body, False
  if outer == 1:
    first = [*st_ws, *l0_ws, *l1_ws]
    last = [*l0_last_ws, *l1_last_ws, *e0_ws, *e1_ws]
    return first, last, True
  if inner == 1:
    first = [*st_ws, *l0_ws, *e0_ws, *e1_ws]
    last = [*st_ws, *l0_last_ws, *e0_ws, *e1_ws]
    return first, last, True
  first = [*st_ws, *l0_ws, *l1_ws, *e0_ws, *e1_ws]
  last = [*st_ws, *l0_last_ws, *l1_last_ws, *e0_ws, *e1_ws]
  return first, last, True


def _first_sfpu(
  items: Sequence[TxItem],
  after: set[tt.Tensix | None],
  mop_tmpl: tuple[int, ...] | None = None,
  replay_slots: dict[int, tt.Tensix] | None = None,
) -> set[tt.Tensix | None]:
  """Compute the set of first SFPU instructions reachable from `items` (None = drain/end)."""
  cur_after = set(after)
  for idx in range(len(items) - 1, -1, -1):
    x = items[idx]
    if isinstance(x, TxWord):
      w = x.word
      if w.is_sfpu:
        cur_after = {w}
      elif w.op is O.STALLWAIT and (int(w.wait) & int(W.SFPU)):
        cur_after = {None}
      elif w.op is O.MOP and mop_tmpl is not None and replay_slots is not None:
        first_ws, _, _ = _expand_mop_template(mop_tmpl, replay_slots)
        for mw in first_ws:
          if mw.is_sfpu:
            cur_after = {mw}
            break
          if mw.op is O.STALLWAIT and (int(mw.wait) & int(W.SFPU)):
            cur_after = {None}
            break
    elif isinstance(x, TxSfpuSetup) and x.words:
      for sw in x.words:
        if sw.is_sfpu:
          cur_after = {sw}
          break
    elif isinstance(x, TxWhen):
      body_first = _first_sfpu(x.body, cur_after, mop_tmpl, replay_slots)
      cur_after = (cur_after | body_first) if _may_skip(x) else body_first
    elif isinstance(x, TxLoop):
      lo, hi = _loop_bounds(x)
      if hi == 0:
        continue
      # On multi-trip loop, body can fall through to next iteration OR exit
      body_after = cur_after
      if hi > 1:
        body_first0 = _first_sfpu(x.body, cur_after, mop_tmpl, replay_slots)
        body_after = cur_after | body_first0
      body_first = _first_sfpu(x.body, body_after, mop_tmpl, replay_slots)
      cur_after = (cur_after | body_first) if lo == 0 else body_first
  return cur_after


@dataclass
class _TxState:
  busy: int = 0
  all_busy: int = 0
  busy_tiles: dict[int, int] = field(default_factory=lambda: dict.fromkeys(_STALL_FOR, 0))
  sfpu_prev: set[tt.Tensix | None] = field(default_factory=lambda: {None})
  mopped: bool = False
  mop_tmpl: tuple[int, ...] | None = None
  replay_slots: dict[int, tt.Tensix] = field(default_factory=dict)
  cfg_known: dict[int, int] = field(default_factory=dict)
  cfg_val: dict[int, int] = field(default_factory=dict)
  thread_known: dict[int, int] = field(default_factory=dict)
  thread_val: dict[int, int] = field(default_factory=dict)
  held_fields: dict[cfg.Field, Any] = field(default_factory=dict)
  macro_drain: int = 0
  last_was_stallwait: bool = False
  last_stallwait: tt.StallWait | None = None

  def copy(self) -> _TxState:
    return _TxState(
      busy=self.busy,
      all_busy=self.all_busy,
      busy_tiles=dict(self.busy_tiles),
      sfpu_prev=set(self.sfpu_prev),
      mopped=self.mopped,
      mop_tmpl=self.mop_tmpl,
      replay_slots=dict(self.replay_slots),
      cfg_known=dict(self.cfg_known),
      cfg_val=dict(self.cfg_val),
      thread_known=dict(self.thread_known),
      thread_val=dict(self.thread_val),
      held_fields=dict(self.held_fields),
      macro_drain=self.macro_drain,
      last_was_stallwait=self.last_was_stallwait,
      last_stallwait=self.last_stallwait,
    )

  def join(self, other: _TxState) -> None:
    self.busy |= other.busy
    self.all_busy |= other.all_busy
    for u in self.busy_tiles:
      self.busy_tiles[u] |= other.busy_tiles[u]
    self.sfpu_prev |= other.sfpu_prev
    self.mopped |= other.mopped
    self.macro_drain = max(self.macro_drain, other.macro_drain)
    if self.mop_tmpl != other.mop_tmpl:
      self.mop_tmpl = None
    self.replay_slots = {k: v for k, v in self.replay_slots.items() if other.replay_slots.get(k) == v}
    for val, known, oval, oknown in (
      (self.cfg_val, self.cfg_known, other.cfg_val, other.cfg_known),
      (self.thread_val, self.thread_known, other.thread_val, other.thread_known),
    ):
      for w in list(known):
        both = known[w] & oknown.get(w, 0)
        same = both & ~(val.get(w, 0) ^ oval.get(w, 0))
        if same:
          known[w] = same
        else:
          known.pop(w, None)
    self.held_fields = {k: v for k, v in self.held_fields.items() if other.held_fields.get(k) == v}
    if not other.last_was_stallwait or self.last_stallwait != other.last_stallwait:
      self.last_was_stallwait = False
      self.last_stallwait = None

  def key(self) -> tuple:
    return (
      self.busy,
      self.all_busy,
      tuple(sorted(self.busy_tiles.items())),
      frozenset(int(w) if w is not None else -1 for w in self.sfpu_prev),
      self.mopped,
      self.mop_tmpl,
      tuple(sorted((k, int(v)) for k, v in self.replay_slots.items())),
      tuple(sorted(self.cfg_known.items())),
      tuple(sorted((k, self.cfg_val.get(k, 0) & m) for k, m in self.cfg_known.items())),
      tuple(sorted(self.thread_known.items())),
      tuple(sorted((k, self.thread_val.get(k, 0) & m) for k, m in self.thread_known.items())),
      tuple(sorted((f.name, v) for f, v in self.held_fields.items())),
      self.macro_drain,
    )

  def clear_units(self, mask: int) -> None:
    self.busy &= ~mask
    self.all_busy &= ~mask
    for u in self.busy_tiles:
      if mask & u:
        self.busy_tiles[u] = 0
    if mask & int(W.SFPU):
      self.sfpu_prev = {None}
      self.macro_drain = 0


def _collect_sem_ops(items: list[TxItem]) -> dict[str, list[tuple[tt.Tensix, str]]]:
  """Collect all SEMINIT/SEMWAIT/SEMGET/SEMPOST instructions across a TxItem tree."""
  found: dict[str, list[tuple[tt.Tensix, str]]] = {
    "SEMINIT": [], "SEMWAIT": [], "SEMGET": [], "SEMPOST": [],
  }

  def inspect_word(w: tt.Tensix, loc: str) -> None:
    if w.op is O.SEMINIT:
      found["SEMINIT"].append((w, loc))
    elif w.op is O.SEMWAIT:
      found["SEMWAIT"].append((w, loc))
    elif w.op is O.SEMGET:
      found["SEMGET"].append((w, loc))
    elif w.op is O.SEMPOST:
      found["SEMPOST"].append((w, loc))

  def walk(seq: list[TxItem], path: str) -> None:
    for idx, x in enumerate(seq):
      loc = f"{path}[{idx}]"
      if isinstance(x, TxWord):
        inspect_word(x.word, loc)
      elif isinstance(x, TxRecord):
        for j, raw in enumerate(x.words):
          if (dec := tt.decode(raw)) is not None:
            inspect_word(dec, f"{loc}.replay[{x.at + j}]")
      elif isinstance(x, TxMopLoad):
        for j, raw in enumerate(x.words[2:], 2):
          if (dec := tt.decode(raw)) is not None:
            inspect_word(dec, f"{loc}.mop[{j}]")
      elif isinstance(x, TxLoop):
        walk(x.body, f"{loc}.loop({x.var.name})")
      elif isinstance(x, TxWhen):
        walk(x.body, f"{loc}.when")

  walk(items, "tx")
  return found


def _check_unhoisted_configs_in_loops(
  items: list[TxItem],
  risc_label: str,
  kernel_name: str,
  findings: list[Finding],
) -> None:
  """Detect loop-invariant TxConfig/TxConfigDyn and lowered SETC16/RMWCIB/WRCFG inside TxLoops."""
  reported_keys: set[tuple[str, Any]] = set()

  def analyze_loop(loop: TxLoop, path: str, enclosing_vars: set[Var]) -> None:
    lo, hi = _loop_bounds(loop)
    my_vars = enclosing_vars | {loop.var}
    if hi > 1:
      all_inner_vars = my_vars | {it.var for it in _iter_items(loop.body) if isinstance(it, TxLoop)}
      mutated_cfg_words = {
        it.word.word for it in _iter_items(loop.body)
        if isinstance(it, TxWord) and it.word.op is O.CFGSHIFTMASK
      }

      # 1. Unlowered TxConfig / TxConfigDyn
      field_vals: dict[cfg.Field, set[Any]] = {}
      for it in _iter_items(loop.body):
        if isinstance(it, (TxConfig, TxConfigDyn)):
          for f, v in _config_want(it).items():
            field_vals.setdefault(f, set()).add(v)
      for f, vs in field_vals.items():
        if len(vs) != 1:
          continue
        v = next(iter(vs))
        if f.space is cfg.Space.CONFIG and f.word in mutated_cfg_words:
          continue
        if isinstance(v, Sym) and ((v.vars() & all_inner_vars) or _loads_mem(v)):
          continue
        key = ("field", f)
        if key not in reported_keys:
          reported_keys.add(key)
          findings.append(Finding(
            "perf", "unhoisted_cfg", risc_label, kernel_name,
            f"loop-invariant config {f.name}={v} inside loop {loop.var.name} (n={loop.n})",
            path,
          ))

      # 2. Lowered SETC16 / RMWCIB0..3 / WRCFG
      thread_writes: dict[int, set[Any]] = {}
      # Track shared config writes per (word, byte): list of (mask, value_key)
      cfg_byte_writes: dict[tuple[int, int], list[tuple[int, Any]]] = {}
      wrcfg_words: dict[int, list[Any]] = {}
      # Track SETDMAREG half-register values for WRCFG invariance
      dmareg_vals: dict[int, Any] = {}

      for it in _iter_items(loop.body):
        if not isinstance(it, TxWord):
          continue
        w = it.word
        if w.op is O.SETDMAREG:
          if it.dyn is None:
            dmareg_vals[w.half_reg] = ("const", w.imm)
          elif not (it.dyn.vars() & all_inner_vars) and not _loads_mem(it.dyn):
            dmareg_vals[w.half_reg] = ("sym", it.dyn)
          else:
            dmareg_vals[w.half_reg] = ("variant", id(it))
        elif w.op is O.SETC16:
          if w.word in _STROBE_THREAD_WORDS:
            continue
          if it.dyn is None:
            val_key: Any = ("const", w.value)
          elif not (it.dyn.vars() & all_inner_vars) and not _loads_mem(it.dyn):
            val_key = ("sym", w.value, it.dyn)
          else:
            val_key = ("variant", id(it))
          thread_writes.setdefault(w.word, set()).add(val_key)
        elif w.op in _RMW_OPS:
          if w.word in _STROBE_CFG_WORDS or w.word in mutated_cfg_words:
            continue
          byte = int(w.op) - int(O.RMWCIB0)
          if it.dyn is None:
            val_key = ("const", w.data & w.mask)
          elif not (it.dyn.vars() & all_inner_vars) and not _loads_mem(it.dyn):
            val_key = ("sym", w.data, it.dyn)
          else:
            val_key = ("variant", id(it))
          cfg_byte_writes.setdefault((w.word, byte), []).append((w.mask, val_key))
        elif w.op is O.WRCFG:
          if w.word in mutated_cfg_words:
            continue
          lo_v = dmareg_vals.get(2 * w.gpr)
          hi_v = dmareg_vals.get(2 * w.gpr + 1)
          if lo_v and hi_v and lo_v[0] != "variant" and hi_v[0] != "variant":
            wrcfg_words.setdefault(w.word, []).append((lo_v, hi_v))
          else:
            wrcfg_words.setdefault(w.word, []).append(("variant", id(it)))

      for tw, vals in sorted(thread_writes.items()):
        if len(vals) == 1:
          vk = next(iter(vals))
          if vk[0] != "variant":
            key = ("thread_word", tw)
            if key not in reported_keys:
              reported_keys.add(key)
              findings.append(Finding(
                "perf", "unhoisted_cfg", risc_label, kernel_name,
                f"loop-invariant SETC16(word={tw}) inside loop {loop.var.name} (n={loop.n})",
                path,
              ))

      for (cw, byte), entries in sorted(cfg_byte_writes.items()):
        # Check if any masked write to this (word, byte) is invariant and non-conflicting
        if any(vk[0] == "variant" for _, vk in entries):
          # Still check disjoint bit masks that are invariant
          variant_mask = 0
          for m, vk in entries:
            if vk[0] == "variant":
              variant_mask |= m
        else:
          variant_mask = 0
        # Group non-variant entries by mask
        inv_by_mask: dict[int, set[Any]] = {}
        for m, vk in entries:
          if vk[0] == "variant" or (m & variant_mask):
            continue
          inv_by_mask.setdefault(m, set()).add(vk)
        for m, vks in inv_by_mask.items():
          if len(vks) != 1:
            continue
          # Ensure no other mask overlapping `m` wrote a conflicting value
          conflict = False
          for m2, vk2 in entries:
            if (m2 & m) and (m2 != m or vk2 != next(iter(vks))):
              conflict = True
              break
          if not conflict:
            key = ("cfg_byte", cw, byte, m)
            if key not in reported_keys:
              reported_keys.add(key)
              findings.append(Finding(
                "perf", "unhoisted_cfg", risc_label, kernel_name,
                f"loop-invariant RMWCIB{byte}(word={cw}, mask={m:#x}) inside loop {loop.var.name} (n={loop.n})",
                path,
              ))

      for cw, entries in sorted(wrcfg_words.items()):
        if len(entries) >= 1 and all(e[0] != "variant" for e in entries) and len(set(entries)) == 1:
          key = ("wrcfg", cw)
          if key not in reported_keys:
            reported_keys.add(key)
            findings.append(Finding(
              "perf", "unhoisted_cfg", risc_label, kernel_name,
              f"loop-invariant WRCFG(word={cw}) inside loop {loop.var.name} (n={loop.n})",
              path,
            ))

    for idx, child in enumerate(loop.body):
      if isinstance(child, TxLoop):
        analyze_loop(child, f"{path}[{idx}].loop({child.var.name})", my_vars)
      elif isinstance(child, TxWhen):
        walk_seq(child.body, f"{path}[{idx}].when", my_vars)

  def walk_seq(seq: list[TxItem], path: str, enclosing_vars: set[Var]) -> None:
    for idx, x in enumerate(seq):
      if isinstance(x, TxLoop):
        analyze_loop(x, f"{path}[{idx}].loop({x.var.name})", enclosing_vars)
      elif isinstance(x, TxWhen):
        walk_seq(x.body, f"{path}[{idx}].when", enclosing_vars)

  walk_seq(items, "tx", set())


def audit_semaphores(
  trisc_streams: dict[int, list[TxItem]],
  kernel_name: str,
) -> list[Finding]:
  """Cross-TRISC static semaphore check (SEMINIT/SEMWAIT/SEMGET/SEMPOST)."""
  findings: list[Finding] = []
  inits: dict[int, list[tuple[int, int, str, str]]] = {}   # bit -> [(init, max, risc, loc)]
  waits_zero: dict[int, list[tuple[str, str]]] = {}
  waits_max: dict[int, list[tuple[str, str]]] = {}
  gets: dict[int, list[tuple[str, str]]] = {}
  posts: dict[int, list[tuple[str, str]]] = {}

  for t, items in sorted(trisc_streams.items()):
    rl = RISC_LABELS.get(t, f"TRISC{t}")
    ops = _collect_sem_ops(items)
    for w, loc in ops["SEMINIT"]:
      if w.sems == 0:
        findings.append(Finding("hazard", "sem_mismatch", rl, kernel_name, f"SEMINIT with empty sems mask: {w}", loc))
      if w.init > w.max:
        findings.append(Finding("hazard", "sem_mismatch", rl, kernel_name, f"SEMINIT init={w.init} > max={w.max}: {w}", loc))
      for bit in range(8):
        if w.sems & (1 << bit):
          inits.setdefault(bit, []).append((int(w.init), int(w.max), rl, loc))
    for w, loc in ops["SEMWAIT"]:
      if w.sems == 0 or w.stall == 0 or int(w.cond) not in (int(tt.SemWait.STALL_ON_ZERO), int(tt.SemWait.STALL_ON_MAX)):
        findings.append(Finding("hazard", "sem_mismatch", rl, kernel_name, f"malformed SEMWAIT: {w}", loc))
      for bit in range(8):
        if w.sems & (1 << bit):
          if int(w.cond) == int(tt.SemWait.STALL_ON_ZERO):
            waits_zero.setdefault(bit, []).append((rl, loc))
          elif int(w.cond) == int(tt.SemWait.STALL_ON_MAX):
            waits_max.setdefault(bit, []).append((rl, loc))
    for w, loc in ops["SEMGET"]:
      if w.sems == 0:
        findings.append(Finding("hazard", "sem_mismatch", rl, kernel_name, f"SEMGET with empty sems mask: {w}", loc))
      for bit in range(8):
        if w.sems & (1 << bit):
          gets.setdefault(bit, []).append((rl, loc))
    for w, loc in ops["SEMPOST"]:
      if w.sems == 0:
        findings.append(Finding("hazard", "sem_mismatch", rl, kernel_name, f"SEMPOST with empty sems mask: {w}", loc))
      for bit in range(8):
        if w.sems & (1 << bit):
          posts.setdefault(bit, []).append((rl, loc))

  all_bits = set(inits) | set(waits_zero) | set(waits_max) | set(gets) | set(posts)
  for bit in sorted(all_bits):
    bit_inits = inits.get(bit, [])
    bit_waits_z = waits_zero.get(bit, [])
    bit_waits_m = waits_max.get(bit, [])
    bit_gets = gets.get(bit, [])
    bit_posts = posts.get(bit, [])
    has_nonzero_init = any(init_v > 0 for init_v, _, _, _ in bit_inits)

    if bit_waits_z and not has_nonzero_init and not bit_posts:
      who = bit_waits_z[0]
      findings.append(Finding(
        "hazard", "sem_mismatch", who[0], kernel_name,
        f"SEMWAIT(STALL_ON_ZERO, sem{bit}) has no producer SEMPOST and no non-zero SEMINIT (guaranteed hang)",
        who[1],
      ))
    if bit_gets and not has_nonzero_init and not bit_posts:
      who = bit_gets[0]
      findings.append(Finding(
        "hazard", "sem_mismatch", who[0], kernel_name,
        f"SEMGET(sem{bit}) has no producer SEMPOST and no non-zero SEMINIT",
        who[1],
      ))
    if bit_waits_m and not bit_gets:
      who = bit_waits_m[0]
      findings.append(Finding(
        "hazard", "sem_mismatch", who[0], kernel_name,
        f"SEMWAIT(STALL_ON_MAX, sem{bit}) has no consumer SEMGET", who[1],
      ))
    if bit_posts and not bit_waits_z and not bit_gets:
      who = bit_posts[0]
      findings.append(Finding(
        "hazard", "sem_mismatch", who[0], kernel_name,
        f"SEMPOST(sem{bit}) has no consumer SEMWAIT/SEMGET", who[1],
      ))
  return findings


def audit_trisc(
  tx_items: list[TxItem],
  risc: int | str,
  kernel_name: str,
  *,
  check_local_sems: bool = True,
) -> tuple[list[Finding], dict[str, int]]:
  """Audit one TRISC's post-codegen TxItem stream.

  Returns `(findings, metrics)` where `findings` contains both `"hazard"` and `"perf"` items.
  """
  risc_label = RISC_LABELS.get(risc, f"TRISC{risc}") if isinstance(risc, int) else risc
  findings: list[Finding] = []
  metrics = {
    "inner_loop_tx_words": 0,
    "inner_loop_cfg_writes": 0,
    "inner_loop_stalls": 0,
    "inner_loop_sfpnops": 0,
    "replay_reloads_in_loops": 0,
    "mop_loads_in_loops": 0,
    "mop_fallbacks": 0,
  }

  # Static unhoisted config check across loops
  _check_unhoisted_configs_in_loops(tx_items, risc_label, kernel_name, findings)

  # Single-TRISC semaphore checks when invoked standalone
  if check_local_sems:
    ops = _collect_sem_ops(tx_items)
    init_bits = set()
    nonzero_init_bits = set()
    post_bits = set()
    get_bits = set()
    for w, loc in ops["SEMINIT"]:
      if w.sems == 0:
        findings.append(Finding("hazard", "sem_mismatch", risc_label, kernel_name, f"SEMINIT with empty sems mask: {w}", loc))
      if w.init > w.max:
        findings.append(Finding("hazard", "sem_mismatch", risc_label, kernel_name, f"SEMINIT init={w.init} > max={w.max}: {w}", loc))
      for b in range(8):
        if w.sems & (1 << b):
          init_bits.add(b)
          if w.init > 0:
            nonzero_init_bits.add(b)
    for w, loc in ops["SEMPOST"]:
      if w.sems == 0:
        findings.append(Finding("hazard", "sem_mismatch", risc_label, kernel_name, f"SEMPOST with empty sems mask: {w}", loc))
      for b in range(8):
        if w.sems & (1 << b):
          post_bits.add(b)
    for w, loc in ops["SEMGET"]:
      if w.sems == 0:
        findings.append(Finding("hazard", "sem_mismatch", risc_label, kernel_name, f"SEMGET with empty sems mask: {w}", loc))
      for b in range(8):
        if w.sems & (1 << b):
          get_bits.add(b)
    for w, loc in ops["SEMWAIT"]:
      if w.sems == 0 or w.stall == 0 or int(w.cond) not in (int(tt.SemWait.STALL_ON_ZERO), int(tt.SemWait.STALL_ON_MAX)):
        findings.append(Finding("hazard", "sem_mismatch", risc_label, kernel_name, f"malformed SEMWAIT: {w}", loc))
      for b in range(8):
        if w.sems & (1 << b):
          if int(w.cond) == int(tt.SemWait.STALL_ON_ZERO) and b not in nonzero_init_bits and b not in post_bits:
            findings.append(Finding(
              "hazard", "sem_mismatch", risc_label, kernel_name,
              f"SEMWAIT(STALL_ON_ZERO, sem{b}) with no SEMINIT(>0) and no SEMPOST in stream", loc,
            ))
          elif int(w.cond) == int(tt.SemWait.STALL_ON_MAX) and b not in get_bits:
            findings.append(Finding(
              "hazard", "sem_mismatch", risc_label, kernel_name,
              f"SEMWAIT(STALL_ON_MAX, sem{b}) with no SEMGET in stream", loc,
            ))

  def _hw_error(w: tt.Tensix, st: _TxState | None = None) -> str | None:
    """Validate Blackhole hardware legality via w.check_hw() plus mode-aware FP32 Dst bounds."""
    if w.op in (O.MVMUL, O.ELWADD, O.ELWSUB, O.ELWMUL, O.GMPOOL, O.GAPOOL, O.MOVA2D, O.MOVB2D):
      fp32_known = st is not None and bool((st.cfg_known.get(1, 0) >> 29) & 1)
      fp32_on = fp32_known and bool((st.cfg_val.get(1, 0) >> 29) & 1)
      max_rows = 512 if fp32_on else 1024
      if w.dst >= max_rows:
        return f"{w.name} dst={w.dst} out of [0, {max_rows})"
    return w.check_hw()

  def check_hw_word(w: tt.Tensix, dyn: Sym | None, loc: str, emit: bool, st: _TxState | None = None) -> None:
    if not emit:
      return
    if (err := _hw_error(w, st)) is not None:
      findings.append(Finding("hazard", "illegal_hw_encoding", risc_label, kernel_name, err, loc))
    if dyn is not None and w.op is O.SETC16 and w.word == 1:
      if dyn.vmin < 0 or dyn.vmax >= 1024:
        findings.append(Finding(
          "hazard", "illegal_hw_encoding", risc_label, kernel_name,
          f"dynamic SETC16 dst_offset bounds [{dyn.vmin}, {dyn.vmax}] escape [0, 1024)", loc,
        ))

  def step_word(
    w: tt.Tensix,
    dyn: Sym | None,
    dst_mask: int,
    st: _TxState,
    next_sfpu: set[tt.Tensix | None],
    loc: str,
    emit: bool,
    *,
    from_mop: bool = False,
  ) -> None:
    check_hw_word(w, dyn, loc, emit, st)

    # 1. STALLWAIT checks
    if w.op is O.STALLWAIT:
      wait_mask = int(w.wait)
      if emit:
        prev_sw = st.last_stallwait
        unit_bits = wait_mask & _ALL_BUSY_UNITS
        if st.last_was_stallwait and prev_sw is not None and (
          int(w.stall) == int(prev_sw.stall)
          or (wait_mask & int(prev_sw.wait)) != 0
          or (unit_bits and not (unit_bits & st.all_busy))
        ):
          findings.append(Finding(
            "perf", "redundant_stallwait", risc_label, kernel_name,
            f"consecutive redundant STALLWAIT ({prev_sw} followed by {w}) with no intervening op", loc,
          ))
        elif unit_bits and not (unit_bits & st.all_busy):
          findings.append(Finding(
            "perf", "redundant_stallwait", risc_label, kernel_name,
            f"STALLWAIT waits on idle unit(s) {W(unit_bits)} (busy={W(st.all_busy) if st.all_busy else 0})", loc,
          ))
      st.clear_units(wait_mask)
      st.last_was_stallwait = True
      st.last_stallwait = w
      return

    st.last_was_stallwait = False
    st.last_stallwait = None

    # 2. SEMPOST / ZEROACC / overlapping Dst unit hazard checks
    if w.op is O.SEMPOST:
      if emit and st.busy:
        findings.append(Finding(
          "hazard", "missing_stallwait", risc_label, kernel_name,
          f"SEMPOST issued while units {W(st.busy)} are busy without STALLWAIT", loc,
        ))
    elif w.op is O.ZEROACC:
      bad = st.busy & int(W.SFPU | W.PACK0)
      if emit and bad:
        findings.append(Finding(
          "hazard", "missing_stallwait", risc_label, kernel_name,
          f"ZEROACC issued while {W(bad)} busy without STALLWAIT (drops DstRowValid)", loc,
        ))
    else:
      unit = int(w.unit)
      if unit & _MSP:
        for other_u in _STALL_FOR:
          if other_u == unit:
            continue
          if (st.busy & other_u) and (st.busy_tiles.get(other_u, 0) & dst_mask):
            if emit:
              findings.append(Finding(
                "hazard", "missing_stallwait", risc_label, kernel_name,
                f"{w.name} ({W(unit).name}) touches Dst overlapping busy {W(other_u).name} without STALLWAIT",
                loc,
              ))

    # 3. SFPU hazard & redundant SFPNOP checks
    if w.is_sfpu:
      if w.op is O.SFPNOP:
        if emit:
          if st.macro_drain > 0:
            pass
          else:
            needed = False
            for prev in st.sfpu_prev:
              if prev is None:
                continue
              if prev.sfpu_post_nop or prev.op is O.SFPCONFIG:
                needed = True
                break
              for nxt in next_sfpu:
                if nxt is not None and tt.needs_sfp_nop(prev, nxt):
                  needed = True
                  break
              if needed:
                break
            if not needed:
              prev_desc = ", ".join(p.name if p is not None else "None" for p in st.sfpu_prev)
              findings.append(Finding(
                "perf", "redundant_sfpnop", risc_label, kernel_name,
                f"redundant SFPNOP (prev={{{prev_desc}}}, no SFPU hazard or active macro drain)", loc,
              ))
        if st.macro_drain > 0:
          st.macro_drain -= 1
        st.sfpu_prev = {w}
      else:
        if emit:
          for prev in st.sfpu_prev:
            if prev is not None and tt.needs_sfp_nop(prev, w):
              findings.append(Finding(
                "hazard", "missing_sfpnop", risc_label, kernel_name,
                f"missing SFPNOP between {prev} and {w}", loc,
              ))
        st.sfpu_prev = {w}
        if w.op is O.SFPLOADMACRO:
          # SFPLOADMACRO schedules asynchronous pipeline stages (up to delay 4+2..8 cycles)
          st.macro_drain = max(st.macro_drain, 9)
    else:
      if st.macro_drain > 0 and not (int(w.unit) & _MSP):
        st.macro_drain -= 1

    # 4. Redundant lowered config write checks
    if w.op is O.SETC16:
      tw = int(w.word)
      if dyn is None and tw not in _STROBE_THREAD_WORDS:
        if (st.thread_known.get(tw, 0) & 0xFFFF) == 0xFFFF and (st.thread_val.get(tw, 0) & 0xFFFF) == int(w.value):
          if emit:
            findings.append(Finding(
              "perf", "redundant_cfg", risc_label, kernel_name,
              f"redundant SETC16(word={tw}, value={w.value:#x}) already live", loc,
            ))
        st.thread_val[tw] = int(w.value) & 0xFFFF
        st.thread_known[tw] = 0xFFFF
      else:
        st.thread_known.pop(tw, None)
    elif w.op in _RMW_OPS:
      cw = int(w.word)
      byte = int(w.op) - int(O.RMWCIB0)
      sh = 8 * byte
      bm = int(w.mask)
      bd = int(w.data) & bm
      if dyn is None and cw not in _STROBE_CFG_WORDS and bm != 0:
        live_m = (st.cfg_known.get(cw, 0) >> sh) & bm
        live_v = (st.cfg_val.get(cw, 0) >> sh) & bm
        if live_m == bm and live_v == bd:
          if emit:
            findings.append(Finding(
              "perf", "redundant_cfg", risc_label, kernel_name,
              f"redundant RMWCIB{byte}(word={cw}, mask={bm:#x}, data={bd:#x}) already live", loc,
            ))
        st.cfg_val[cw] = (st.cfg_val.get(cw, 0) & ~(bm << sh)) | (bd << sh)
        st.cfg_known[cw] = st.cfg_known.get(cw, 0) | (bm << sh)
      else:
        st.cfg_known[cw] = st.cfg_known.get(cw, 0) & ~(bm << sh)
    elif w.op in (O.WRCFG, O.CFGSHIFTMASK):
      cw = int(w.word)
      st.cfg_known.pop(cw, None)
      if w.op is O.WRCFG and getattr(w, "wide", 0):
        for k in range(1, 4):
          st.cfg_known.pop(cw + k, None)

    # 5. Update busy unit state
    u = int(w.unit)
    st.busy |= u & UNITS
    st.all_busy |= u & _ALL_BUSY_UNITS
    if (u & UNITS) in st.busy_tiles and not from_mop:
      st.busy_tiles[u & UNITS] |= dst_mask

  def step_mop(st: _TxState, next_sfpu: set[tt.Tensix | None], loc: str, emit: bool) -> None:
    st.last_was_stallwait = False
    st.last_stallwait = None
    if st.mop_tmpl is not None:
      if emit:
        for j, raw in enumerate(st.mop_tmpl[2:], 2):
          dec = tt.decode(raw)
          if dec is not None and dec.op is O.REPLAY and dec.record == 0:
            missing = [s for s in range(dec.start, dec.start + dec.length) if s not in st.replay_slots]
            if missing:
              findings.append(Finding(
                "hazard", "illegal_hw_encoding", risc_label, kernel_name,
                f"MOP executes unrecorded REPLAY slot(s) {missing} (template[{j}])", loc,
              ))
      first_ws, last_ws, repeats = _expand_mop_template(st.mop_tmpl, st.replay_slots)
      # Check first iteration against incoming state (SFPU / ZEROACC / SEMPOST)
      mop_inner_first = _first_sfpu([TxWord(mw) for mw in first_ws], next_sfpu) if repeats else next_sfpu
      for j, mw in enumerate(first_ws):
        nxt_s = _first_sfpu([TxWord(x) for x in first_ws[j + 1:]], mop_inner_first)
        step_word(mw, None, 0, st, nxt_s, f"{loc}.mop[{j}]", emit, from_mop=True)
      if repeats and last_ws:
        # Check back-edge (last -> first)
        for j, mw in enumerate(last_ws):
          nxt_s = _first_sfpu([TxWord(x) for x in last_ws[j + 1:]], mop_inner_first)
          # Avoid double-reporting perf findings on the repeated iteration
          step_word(mw, None, 0, st, nxt_s, f"{loc}.mop_back[{j}]", False, from_mop=True)
        # Check last -> first SFPU back-edge hazard explicitly
        if emit:
          last_sf = [mw for mw in first_ws if mw.is_sfpu]
          first_sf = [mw for mw in first_ws if mw.is_sfpu]
          if last_sf and first_sf and tt.needs_sfp_nop(last_sf[-1], first_sf[0]):
            findings.append(Finding(
              "hazard", "missing_sfpnop", risc_label, kernel_name,
              f"missing SFPNOP across MOP back-edge between {last_sf[-1]} and {first_sf[0]}", loc,
            ))
    st.mopped = True

  def walk(
    seq: list[TxItem],
    st: _TxState,
    after_sfpu: set[tt.Tensix | None],
    loop_depth: int,
    in_innermost: bool,
    path: str,
    emit: bool,
  ) -> _TxState:
    for idx, x in enumerate(seq):
      loc = f"{path}[{idx}]"
      next_sfpu = _first_sfpu(seq[idx + 1:], after_sfpu, st.mop_tmpl, st.replay_slots)

      if isinstance(x, TxWord):
        if emit and in_innermost:
          metrics["inner_loop_tx_words"] += 1
          if x.word.op in _CFG_WRITE_OPS:
            metrics["inner_loop_cfg_writes"] += 1
          elif x.word.op is O.STALLWAIT:
            metrics["inner_loop_stalls"] += 1
          elif x.word.op is O.SFPNOP:
            metrics["inner_loop_sfpnops"] += 1
        if x.word.op is O.MOP:
          check_hw_word(x.word, x.dyn, loc, emit, st)
          step_mop(st, next_sfpu, loc, emit)
        else:
          step_word(x.word, x.dyn, x.dst_mask, st, next_sfpu, loc, emit)

      elif isinstance(x, (TxConfig, TxConfigDyn)):
        if emit and in_innermost:
          metrics["inner_loop_cfg_writes"] += 1
        for f, v in _config_want(x).items():
          if emit and not _loads_mem(v) and f.word not in (_STROBE_THREAD_WORDS if f.space is cfg.Space.THREAD else _STROBE_CFG_WORDS):
            if f in st.held_fields and st.held_fields[f] == v:
              findings.append(Finding(
                "perf", "redundant_cfg", risc_label, kernel_name,
                f"redundant config write {f.name}={v} (already known live)", loc,
              ))
          if _loads_mem(v):
            st.held_fields.pop(f, None)
          else:
            st.held_fields[f] = v
        st.last_was_stallwait = False

      elif isinstance(x, TxSfpuDrain):
        st.macro_drain = max(st.macro_drain, x.cycles)

      elif isinstance(x, TxSfpuSetup):
        for j, sw in enumerate(x.words):
          nxt_s = _first_sfpu([TxWord(u) for u in x.words[j + 1:]], next_sfpu)
          step_word(sw, None, 0, st, nxt_s, f"{loc}.setup[{j}]", emit)

      elif isinstance(x, TxSettle):
        st.clear_units(st.all_busy)
        st.mopped = False
        st.last_was_stallwait = False

      elif isinstance(x, TxDrain):
        st.mopped = False
        st.last_was_stallwait = False

      elif isinstance(x, TxRecord):
        if emit:
          if st.mopped:
            findings.append(Finding(
              "hazard", "missing_mop_drain", risc_label, kernel_name,
              f"TxRecord(at={x.at}, len={len(x.words)}) without intervening TxDrain after prior MOP", loc,
            ))
          if loop_depth > 0:
            metrics["replay_reloads_in_loops"] += 1
            findings.append(Finding(
              "perf", "replay_reload_in_loop", risc_label, kernel_name,
              f"REPLAY TxRecord(at={x.at}, len={len(x.words)}) lands inside a TxLoop", loc,
            ))
          if not (1 <= len(x.words) and 0 <= x.at and x.at + len(x.words) <= tt.REPLAY_LEN):
            findings.append(Finding(
              "hazard", "illegal_hw_encoding", risc_label, kernel_name,
              f"TxRecord(at={x.at}, len={len(x.words)}) exceeds 32-slot REPLAY buffer", loc,
            ))
        for j, raw in enumerate(x.words):
          dec = tt.decode(raw)
          if dec is None:
            if emit:
              findings.append(Finding(
                "hazard", "illegal_hw_encoding", risc_label, kernel_name,
                f"undecodable word {raw:#010x} in TxRecord slot {x.at + j}", loc,
              ))
          else:
            if emit:
              if (err := _hw_error(dec, st)) is not None:
                findings.append(Finding("hazard", "illegal_hw_encoding", risc_label, kernel_name, f"TxRecord[{x.at + j}]: {err}", loc))
              if dec.op in tt.BAD_MOP_OPS:
                findings.append(Finding("hazard", "illegal_hw_encoding", risc_label, kernel_name, f"illegal {dec.name} inside TxRecord", loc))
            st.replay_slots[x.at + j] = dec
        st.last_was_stallwait = False

      elif isinstance(x, TxMopLoad):
        if emit:
          if st.mopped:
            findings.append(Finding(
              "hazard", "missing_mop_drain", risc_label, kernel_name,
              "TxMopLoad without intervening TxDrain after prior MOP", loc,
            ))
          if loop_depth > 0:
            metrics["mop_loads_in_loops"] += 1
            findings.append(Finding(
              "perf", "mop_load_in_loop", risc_label, kernel_name,
              "TxMopLoad lands inside a TxLoop", loc,
            ))
          if len(x.words) != tt.MOP_CFG_WORDS:
            findings.append(Finding(
              "hazard", "illegal_hw_encoding", risc_label, kernel_name,
              f"TxMopLoad has {len(x.words)} words (expected {tt.MOP_CFG_WORDS})", loc,
            ))
          else:
            outer, inner = x.words[0], x.words[1]
            if not (1 <= outer <= tt.MOP_MAX and 1 <= inner <= tt.MOP_MAX):
              findings.append(Finding(
                "hazard", "illegal_hw_encoding", risc_label, kernel_name,
                f"TxMopLoad counts ({outer}, {inner}) out of [1, {tt.MOP_MAX}]", loc,
              ))
            for j, raw in enumerate(x.words[2:], 2):
              dec = tt.decode(raw)
              if dec is None:
                findings.append(Finding(
                  "hazard", "illegal_hw_encoding", risc_label, kernel_name,
                  f"undecodable word {raw:#010x} in TxMopLoad[{j}]", loc,
                ))
              else:
                if (err := _hw_error(dec, st)) is not None:
                  findings.append(Finding("hazard", "illegal_hw_encoding", risc_label, kernel_name, f"TxMopLoad[{j}]: {err}", loc))
                if dec.op is O.REPLAY and dec.record != 0:
                  findings.append(Finding("hazard", "illegal_hw_encoding", risc_label, kernel_name, f"TxMopLoad[{j}] has REPLAY with record=1", loc))
        st.mop_tmpl = x.words if len(x.words) == tt.MOP_CFG_WORDS else None
        st.last_was_stallwait = False

      elif isinstance(x, TxWhen):
        entry = st.copy()
        body_out = walk(x.body, st.copy(), next_sfpu, loop_depth, in_innermost, f"{loc}.when", emit)
        if _may_skip(x):
          body_out.join(entry)
        st = body_out

      elif isinstance(x, TxLoop):
        lo, hi = _loop_bounds(x)
        if hi == 0:
          continue
        is_multi = hi > 1
        child_depth = loop_depth + (1 if is_multi else 0)
        child_innermost = is_multi and not _has_nested_multi_loop(x.body)

        # Check MOP fallback on fixed-word static loops with >= 4 total words
        if emit and is_multi:
          n_static = x.n if isinstance(x.n, int) else (int(x.n.val) if isinstance(x.n, Const) else 0)
          fws = _fixed_words(x.body)
          if n_static > 1 and fws and len(fws) * n_static >= 4 and not any(w.op in tt.BAD_MOP_OPS for w in fws):
            metrics["mop_fallbacks"] += 1
            reason = (
              f"n={n_static} > MOP_MAX({tt.MOP_MAX})" if n_static > tt.MOP_MAX
              else f"body={len(fws)} words > 32+1 REPLAY slots" if len(fws) - 1 > tt.REPLAY_LEN
              else "missed MOP/REPLAY compression"
            )
            findings.append(Finding(
              "perf", "mop_fallback", risc_label, kernel_name,
              f"fixed-word TxLoop {n_static}x{len(fws)} ({n_static * len(fws)} words) fell back to RV32 push loop ({reason})",
              loc,
            ))

        entry = st.copy()
        body_after = next_sfpu
        if is_multi:
          body_after = next_sfpu | _first_sfpu(x.body, next_sfpu, st.mop_tmpl, st.replay_slots)
          # Converge loop-header abstract state silently before single checking pass
          loop_st = st.copy()
          for _ in range(5):
            trial = walk(x.body, loop_st.copy(), body_after, child_depth, False, f"{loc}.loop({x.var.name})", False)
            merged = entry.copy()
            merged.join(trial)
            if merged.key() == loop_st.key():
              loop_st = merged
              break
            loop_st = merged
          after_body = walk(x.body, loop_st, body_after, child_depth, child_innermost, f"{loc}.loop({x.var.name})", emit)
        else:
          after_body = walk(x.body, st.copy(), next_sfpu, child_depth, in_innermost, f"{loc}.loop({x.var.name})", emit)

        if lo == 0:
          after_body.join(entry)
        st = after_body

      elif isinstance(x, (TxWaitCtr, TxStoreCtr)):
        st.last_was_stallwait = False

    return st

  walk(tx_items, _TxState(), {None}, 0, False, "tx", True)
  return findings, metrics


# **** RV32 Codegen Auditor (BRISC, NCRISC, TRISC0..2) ****

def _estimate_rv32_bytes(insts: list[RInst], gp_base: int | None = None) -> int:
  """Exact encoded RV32 byte size for a register-allocated RInst list."""
  try:
    blob = _encode_and_relax(insts, base=0, gp_base=gp_base, put_rodata=lambda _: 0)
    return len(blob)
  except Exception:
    # Fallback conservative estimate if synthetic instructions lack rodata/labels
    words = 0
    for i in insts:
      if i.op == "label":
        continue
      if i.op == "words":
        words += len(i.words)
      elif i.op == "li":
        words += 0 if i.rd == ZERO else (1 if _fits12(i.imm) else 2)
      elif i.op == "mv":
        words += 0 if i.rd == i.rs1 else 1
      elif i.op == "rodata":
        words += 2
      else:
        words += 1
    return 4 * words


_CALLEE_SAVED: frozenset[PReg] = frozenset({RA, S0, *SAVED})


def _find_prologue_epilogue_sp_indices(insts: list[RInst]) -> set[int]:
  """Identify prologue/epilogue SP save/restore instruction indices."""
  pro_epi: set[int] = set()
  n = len(insts)
  # Prologue: optional `addi sp, sp, -frame`, then contiguous callee-saved `sw r, off(sp)`
  idx = 0
  if idx < n and insts[idx].op == "addi" and insts[idx].rd == SP and insts[idx].rs1 == SP and insts[idx].imm < 0:
    pro_epi.add(idx)
    idx += 1
    while idx < n and insts[idx].op == "sw" and insts[idx].rs1 == SP and insts[idx].rs2 in _CALLEE_SAVED:
      pro_epi.add(idx)
      idx += 1
  # Epilogue: ends with `ret`, optional `addi sp, sp, +frame`, preceded by contiguous callee-saved `lw r, off(sp)`
  idx = n - 1
  if idx >= 0 and insts[idx].op == "ret":
    idx -= 1
    if idx >= 0 and insts[idx].op == "addi" and insts[idx].rd == SP and insts[idx].rs1 == SP and insts[idx].imm > 0:
      pro_epi.add(idx)
      idx -= 1
      while idx >= 0 and insts[idx].op == "lw" and insts[idx].rs1 == SP and insts[idx].rd in _CALLEE_SAVED:
        pro_epi.add(idx)
        idx -= 1
  return pro_epi


def _is_immediate_call_arg_setup(insts: list[RInst], idx: int) -> bool:
  """True if `insts[idx]` writes an A0..A7 register strictly for a following `call` in the same basic block."""
  ins = insts[idx]
  if ins.rd not in ARGS:
    return False
  for j in range(idx + 1, len(insts)):
    nxt = insts[j]
    if nxt.op == "call":
      return True
    if nxt.op in ("label", "j", "ret") or nxt.op in _BRANCH_OPS:
      return False
    if ins.rd in nxt.uses() or nxt.rd == ins.rd:
      return False
  return False


def audit_rv32(
  insts: list[RInst],
  risc: int | str,
  kernel_name: str,
  *,
  code_bytes: int | None = None,
  gp_base: int | None = None,
  dma_desc_range: tuple[int, int] | None = None,
) -> tuple[list[Finding], dict[str, int]]:
  """Audit one RISC's final register-allocated RV32IM instruction stream.

  Returns `(findings, metrics)`.
  """
  risc_label = RISC_LABELS.get(risc, f"RISC{risc}") if isinstance(risc, int) else risc
  findings: list[Finding] = []

  size_b = code_bytes if code_bytes is not None else _estimate_rv32_bytes(insts, gp_base=gp_base)
  total_rv32 = sum(1 for i in insts if i.op not in ("label", "words"))

  if size_b > MAX_CODE_BYTES:
    findings.append(Finding(
      "hazard", "code_size_overflow", risc_label, kernel_name,
      f"code size {size_b} B exceeds 32 KiB slot ({MAX_CODE_BYTES} B)",
    ))
  elif size_b > WARN_CODE_BYTES:
    findings.append(Finding(
      "perf", "code_size_warning", risc_label, kernel_name,
      f"code size {size_b} B exceeds 28 KiB threshold ({WARN_CODE_BYTES} B)",
    ))

  # ---- 1. Natural loop detection (back-edges to earlier labels) ----
  label_idx: dict[str, int] = {}
  for i, ins in enumerate(insts):
    if ins.op == "label":
      label_idx[ins.label] = i

  header_hi: dict[int, int] = {}
  for i, ins in enumerate(insts):
    if (ins.op == "j" or ins.op in _BRANCH_OPS) and ins.label in label_idx:
      h = label_idx[ins.label]
      if h <= i:
        header_hi[h] = max(header_hi.get(h, i), i)

  loops: list[tuple[int, int, str]] = sorted(
    ((h, hi, insts[h].label) for h, hi in header_hi.items()),
    key=lambda x: (x[0], -x[1]),
  )

  # Identify innermost loops (no other loop strictly contained within [lo, hi])
  innermost_loops: list[tuple[int, int, str]] = []
  for lo, hi, lbl in loops:
    if not any(lo2 >= lo and hi2 <= hi and (lo2, hi2) != (lo, hi) for lo2, hi2, _ in loops):
      innermost_loops.append((lo, hi, lbl))

  # Inner-loop RV32 instruction count (excluding spin-wait `wait_*` loops if compute loops exist,
  # or sum over all innermost loops)
  compute_inner = [lp for lp in innermost_loops if not lp[2].startswith("wait_")]
  inner_rv32_insts = sum(
    1 for lo, hi, _ in compute_inner for ins in insts[lo:hi + 1] if ins.op not in ("label", "words")
  )

  # ---- 2. Stack spill count ----
  pro_epi_sp = _find_prologue_epilogue_sp_indices(insts)
  spills = 0
  in_any_loop = [any(lo <= i <= hi for lo, hi, _ in loops) for i in range(len(insts))]
  for i, ins in enumerate(insts):
    if i in pro_epi_sp:
      continue
    if (ins.op in _LOAD_OPS or ins.op in _STORE_OPS) and ins.rs1 == SP:
      spills += 1
      if in_any_loop[i]:
        findings.append(Finding(
          "perf", "rv32_spill_in_loop", risc_label, kernel_name,
          f"stack spill/reload inside loop: {ins.render()}", f"rv32[{i}]",
        ))

  # ---- 3. Missing RV32 LICM inside natural loops ----
  loop_invariant_li = 0
  loop_invariant_lw = 0
  reported_licm: set[int] = set()

  # Precompute which registers are defined before each index
  defined_before: list[set[PReg]] = []
  seen_defs: set[PReg] = set(_IMMUTABLE_BASE_REGS) | {SP, RA, *ARGS}
  for ins in insts:
    defined_before.append(set(seen_defs))
    if isinstance(ins.rd, PReg) and ins.rd != ZERO:
      seen_defs.add(ins.rd)

  # Process innermost loops first so each instruction is attributed to its tightest enclosing loop
  for lo, hi, lbl in sorted(loops, key=lambda x: (x[1] - x[0])):
    body = insts[lo:hi + 1]
    def_counts: Counter[PReg] = Counter()
    has_call = False
    for ins in body:
      if ins.op == "call":
        has_call = True
      if isinstance(ins.rd, PReg) and ins.rd != ZERO:
        def_counts[ins.rd] += 1

    loop_writes: set[PReg] = set(def_counts.keys())
    if has_call:
      loop_writes |= _CALL_CLOBBERED

    for off, ins in enumerate(body):
      idx = lo + off
      if idx in reported_licm:
        continue

      # (a) Loop-invariant `li`
      if ins.op == "li" and isinstance(ins.rd, PReg) and ins.rd != ZERO:
        rd_modified_elsewhere = def_counts[ins.rd] > 1 or (has_call and ins.rd in _CALL_CLOBBERED)
        is_small_call_arg = _fits12(ins.imm) and _is_immediate_call_arg_setup(insts, idx)
        # Flag if destination is not modified across the loop, OR if it's a multi-word / MMIO constant
        # (PC_BUF, MOP_CFG, large addr) reloaded every iteration (except single-insn small-imm call arg)
        if not rd_modified_elsewhere and not is_small_call_arg:
          reported_licm.add(idx)
          loop_invariant_li += 1
          findings.append(Finding(
            "perf", "rv32_licm_li", risc_label, kernel_name,
            f"loop-invariant `{ins.render()}` inside loop {lbl} (dest {ins.rd} not modified in loop)",
            f"{lbl}+{off}",
          ))
        elif not _fits12(ins.imm) and not is_small_call_arg:
          # Multi-instruction constant (lui+addi, e.g. PC_BUF/MOP_CFG/base addr) inside loop
          reported_licm.add(idx)
          loop_invariant_li += 1
          findings.append(Finding(
            "perf", "rv32_licm_li", risc_label, kernel_name,
            f"loop-invariant 2-insn constant `{ins.render()}` inside loop {lbl}",
            f"{lbl}+{off}",
          ))

      # (b) Loop-invariant `lw` of kernargs (S0) or immutable hardware coords (CORE_ID/X/Y)
      elif ins.op in _LOAD_OPS and isinstance(ins.rd, PReg) and ins.rd != ZERO:
        is_kernarg = ins.rs1 == S0
        is_hw_coord = ins.rs1 == ZERO and ins.imm in _IMMUTABLE_L1_ADDRS
        if is_kernarg or is_hw_coord:
          reported_licm.add(idx)
          loop_invariant_lw += 1
          what = f"kernarg+{ins.imm:#x}" if is_kernarg else f"hw_coord({ins.imm:#x})"
          findings.append(Finding(
            "perf", "rv32_licm_lw", risc_label, kernel_name,
            f"loop-invariant load `{ins.render()}` ({what}) inside loop {lbl}",
            f"{lbl}+{off}",
          ))

      # (c) Pure arithmetic with all operands loop-invariant
      elif ins.op in _PURE_ARITH_OPS and isinstance(ins.rd, PReg) and ins.rd not in (ZERO, SP):
        uses = [r for r in ins.uses() if isinstance(r, PReg)]
        # Exclude `addi rd, zero, 0` inner-loop induction-var init (rd modified in loop)
        if ins.op == "addi" and ins.rs1 == ZERO and ins.imm == 0 and def_counts[ins.rd] > 1:
          continue
        # Exclude 1-insn call arg setup like `addi a0, s0, off` right before a call
        if _is_immediate_call_arg_setup(insts, idx):
          continue
        if uses and all(
          (u in _IMMUTABLE_BASE_REGS) or (u in defined_before[lo] and u not in loop_writes)
          for u in uses
        ):
          # Don't flag if destination is itself modified multiple times as a scratch/accumulator
          if def_counts[ins.rd] == 1 and not (has_call and ins.rd in _CALL_CLOBBERED):
            reported_licm.add(idx)
            findings.append(Finding(
              "perf", "rv32_licm_arith", risc_label, kernel_name,
              f"loop-invariant arithmetic `{ins.render()}` inside loop {lbl}",
              f"{lbl}+{off}",
            ))

  # ---- 4. Duplicate / dead instructions (same basic block & DMA descriptor tracking) ----
  redundant_fences = 0
  reg_imm: dict[PReg, int] = {}
  reg_ver: dict[PReg, int] = {}
  ver_ctr = itertools.count(1)
  # Track DMA descriptor memory: addr -> ("const", val) | ("reg", PReg, ver)
  dma_mem: dict[int, tuple] = {}
  prev_op: str | None = None

  def is_dma_desc_addr(addr: int) -> bool:
    if dma_desc_range is not None:
      return dma_desc_range[0] <= addr < dma_desc_range[1]
    return KERNEL_CTRL <= addr < KERNEL_CTRL + CTRL_MAX

  for i, ins in enumerate(insts):
    op = ins.op
    loc = f"rv32[{i}]"

    # (a) Consecutive identical `fence`
    if op == "fence" and prev_op == "fence":
      redundant_fences += 1
      findings.append(Finding(
        "perf", "redundant_fence", risc_label, kernel_name,
        "consecutive duplicate `fence` instruction", loc,
      ))

    # (b) Redundant self-move `mv r, r` (or `addi r, r, 0` for non-zero r)
    if (op == "mv" and ins.rd == ins.rs1) or (op == "addi" and ins.rd == ins.rs1 and ins.imm == 0 and ins.rd != ZERO):
      findings.append(Finding(
        "perf", "redundant_mv", risc_label, kernel_name,
        f"redundant self-move `{ins.render()}`", loc,
      ))

    # (c) Redundant `li` in the same basic block
    if op == "li" and isinstance(ins.rd, PReg) and ins.rd != ZERO:
      if reg_imm.get(ins.rd) == ins.imm:
        findings.append(Finding(
          "perf", "redundant_li", risc_label, kernel_name,
          f"redundant reload `{ins.render()}` ({ins.rd} already holds {ins.imm})", loc,
        ))
      else:
        holder = next((r for r, v in reg_imm.items() if v == ins.imm and r != ins.rd), None)
        if holder is not None:
          # Small-imm call-arg `li aK, imm` is 1 insn (same cost as `mv aK, holder`), only flag if
          # not a small-imm immediate call-arg setup
          if not (_fits12(ins.imm) and _is_immediate_call_arg_setup(insts, i)):
            findings.append(Finding(
              "perf", "redundant_li", risc_label, kernel_name,
              f"redundant `{ins.render()}` ({holder} already holds {ins.imm} in same basic block)", loc,
            ))

    # (d) Redundant `sw` to the same DMA descriptor word with unchanged value
    if op == "sw" and ins.rs1 == ZERO and is_dma_desc_addr(ins.imm):
      rs2 = ins.rs2
      if rs2 == ZERO:
        val_tok: tuple = ("const", 0)
      elif isinstance(rs2, PReg) and rs2 in reg_imm:
        val_tok = ("const", reg_imm[rs2])
      elif isinstance(rs2, PReg):
        val_tok = ("reg", rs2, reg_ver.get(rs2, 0))
      else:
        val_tok = ("unknown", i)
      if val_tok[0] != "unknown" and dma_mem.get(ins.imm) == val_tok:
        findings.append(Finding(
          "perf", "redundant_dma_sw", risc_label, kernel_name,
          f"redundant DMA descriptor store `{ins.render()}` (unchanged value {val_tok[1]})", loc,
        ))
      dma_mem[ins.imm] = val_tok
    elif op in _STORE_OPS and ins.rs1 != SP:
      # Store through a non-ZERO, non-SP base could alias DMA memory
      if not (ins.rs1 == ZERO and not is_dma_desc_addr(ins.imm)):
        dma_mem.clear()

    # Update basic-block & register value tracking
    if op in ("label", "j", "ret") or op in _BRANCH_OPS:
      reg_imm.clear()
      dma_mem.clear()
      if op == "label":
        # Unknown incoming register versions across control-flow join
        reg_ver.clear()
    elif op == "call":
      for r in _CALL_CLOBBERED:
        reg_imm.pop(r, None)
        reg_ver[r] = next(ver_ctr)
      # Firmware only reads DMA descriptors; non-descriptor ctrl words may be mutated
      if dma_desc_range is None and ins.imm != cfg.FW_STREAM:
        dma_mem.clear()
    else:
      if isinstance(ins.rd, PReg) and ins.rd != ZERO:
        if op == "li":
          reg_imm[ins.rd] = ins.imm
        elif op == "mv" and isinstance(ins.rs1, PReg):
          if ins.rs1 == ZERO:
            reg_imm[ins.rd] = 0
          elif ins.rs1 in reg_imm:
            reg_imm[ins.rd] = reg_imm[ins.rs1]
          else:
            reg_imm.pop(ins.rd, None)
        else:
          reg_imm.pop(ins.rd, None)
        reg_ver[ins.rd] = next(ver_ctr)

    prev_op = op

  metrics = {
    "code_bytes": size_b,
    "total_rv32_insts": total_rv32,
    "inner_loop_rv32_insts": inner_rv32_insts,
    "loop_invariant_li": loop_invariant_li,
    "loop_invariant_lw": loop_invariant_lw,
    "redundant_fences": redundant_fences,
    "spills": spills,
  }
  return findings, metrics


# **** Whole-Kernel Driver ****

def audit_kernel(
  kernel_or_stream_program: Kernel | StreamProgram,
  *,
  name: str | None = None,
) -> AuditResult:
  """Compile offline through ProgramEmitter + lower_trisc + assemble_rv32 and audit all 5 RISCs."""
  sp = (
    kernel_or_stream_program
    if isinstance(kernel_or_stream_program, StreamProgram)
    else lower_kernel(kernel_or_stream_program)
  )
  kname = name or sp.name

  em = ProgramEmitter(sp)
  em._lid = itertools.count(1 << 20)
  special = {"core_id": cfg.CORE_ID, "core_x": cfg.CORE_X, "core_y": cfg.CORE_Y}
  img = Image()
  img.active = sp.cores
  img.flags = PROG_READ_PORTS if em._reads_more() else 0
  if sp.exchange_bytes:
    img.flags |= PROG_EXCHANGE
    img.exchange = (sp.exchange_bytes, sp.rounds)
  img.bss = (KERNEL_CTRL, KERNEL_CTRL + sp.ctrl)

  trisc_tx: dict[int, list[TxItem]] = {}
  rv32_insts: dict[int, list[RInst]] = {}
  risc_bytes: dict[int, int] = {}
  compiler_warnings: list[str] = []

  for t in (BRISC, NCRISC, UNPACK, MATH, PACK):
    b = RV32Builder(special=special, kernargs=sp.kernargs, var_resolver=em._var_resolver(t))
    if t < BRISC:
      stream = em._build_trisc(t)
      if stream:
        trisc_tx[t] = lower_trisc(stream, t, b, name=kname, warnings=compiler_warnings)
      else:
        trisc_tx[t] = []
    else:
      emit_noc(sp, t, b)
    code, alloc = assemble_rv32(
      b.insts, base=img.location, gp_base=img.gp_base(),
      tp_base=cfg.INSTRN_BUF, put_rodata=img.put_rodata,
    )
    img.put(code)
    rv32_insts[t] = alloc
    risc_bytes[t] = len(code)

  total_image_bytes = img.low - LINK_BASE

  all_findings: list[Finding] = []

  # Image-level size check (all 5 RISCs + header + rodata share 32 KiB slot)
  if total_image_bytes > MAX_CODE_BYTES:
    all_findings.append(Finding(
      "hazard", "image_size_overflow", "ALL", kname,
      f"total image size {total_image_bytes} B exceeds 32 KiB slot ({MAX_CODE_BYTES} B)",
    ))
  elif total_image_bytes > WARN_CODE_BYTES:
    all_findings.append(Finding(
      "perf", "image_size_warning", "ALL", kname,
      f"total image size {total_image_bytes} B exceeds 28 KiB threshold ({WARN_CODE_BYTES} B)",
    ))

  # Tensix audits (TRISC0..2) + cross-TRISC semaphore audit
  tx_agg = {
    "inner_loop_tx_words": 0,
    "inner_loop_cfg_writes": 0,
    "inner_loop_stalls": 0,
    "inner_loop_sfpnops": 0,
    "replay_reloads_in_loops": 0,
    "mop_loads_in_loops": 0,
    "mop_fallbacks": 0,
  }
  per_risc_metrics: dict[str, dict[str, int]] = {}
  for t in (UNPACK, MATH, PACK):
    fnds, m = audit_trisc(trisc_tx[t], t, kname, check_local_sems=False)
    all_findings.extend(fnds)
    per_risc_metrics.setdefault(RISC_LABELS[t], {}).update(m)
    for k, v in m.items():
      tx_agg[k] += v
  all_findings.extend(audit_semaphores(trisc_tx, kname))

  # RV32 audits (all 5 RISCs)
  rv_agg = {
    "code_bytes": total_image_bytes,
    "risc_code_bytes_sum": sum(risc_bytes.values()),
    "total_rv32_insts": 0,
    "inner_loop_rv32_insts": 0,
    "loop_invariant_li": 0,
    "loop_invariant_lw": 0,
    "redundant_fences": 0,
    "spills": 0,
  }
  for t in (BRISC, NCRISC, UNPACK, MATH, PACK):
    dma_range = None
    if t in sp.stream_args:
      dma_range = (sp.stream_args[t], sp.exchange_ctrl)
    fnds, m = audit_rv32(
      rv32_insts[t], t, kname,
      code_bytes=risc_bytes[t], gp_base=img.gp_base(), dma_desc_range=dma_range,
    )
    all_findings.extend(fnds)
    per_risc_metrics.setdefault(RISC_LABELS[t], {}).update(m)
    for k in ("total_rv32_insts", "inner_loop_rv32_insts", "loop_invariant_li",
              "loop_invariant_lw", "redundant_fences", "spills"):
      rv_agg[k] += m[k]

  hazards = [f for f in all_findings if f.severity == "hazard"]
  perfs = [f for f in all_findings if f.severity == "perf"]
  metrics: dict[str, Any] = {
    **tx_agg,
    **rv_agg,
    "per_risc": per_risc_metrics,
    "compiler_warnings": compiler_warnings,
  }
  return AuditResult(kname, hazards, perfs, metrics)


# **** Canonical Example Suite Collector (Pure Offline) ****

def _unique_graph_kernels(graphs: Sequence[Any], prefix: str) -> list[tuple[str, Kernel]]:
  """Deduplicate kernels traced in one or more offline CommandGraphs."""
  seen: set[tuple[str, tuple, tuple]] = set()
  name_counts: Counter[str] = Counter()
  out: list[tuple[str, Kernel]] = []
  for g in graphs:
    for launch in g.launches:
      ir = launch.kernel
      sig = (
        ir.name,
        tuple((p.slot, getattr(p, "shape", None), getattr(p, "dtype", None)) for p in ir.params),
        launch.config,
      )
      if sig in seen:
        continue
      seen.add(sig)
      base = f"{prefix}:{launch.name}"
      idx = name_counts[base]
      name_counts[base] += 1
      label = base if idx == 0 else f"{base}#{idx}"
      out.append((label, ir))
  return out


def collect_example_kernels(suites: Sequence[str] | None = None) -> list[tuple[str, Kernel]]:
  """Trace canonical offline kernels across examples/ without touching /dev/tenstorrent."""
  wanted = set(suites) if suites else {
    "gdn", "matmul_peak", "d4drc", "train_llama3",
    "inkling", "inkling_prefill", "inkling_serve", "qwen38",
  }
  collected: list[tuple[str, Kernel]] = []

  if "gdn" in wanted:
    from examples.gdn import gdn_step_sfpu
    collected.append(("gdn:gdn_step_sfpu", gdn_step_sfpu.trace()))

  if "matmul_peak" in wanted:
    from examples import matmul_peak as mp
    from tinybh import Tile
    for c in mp.CONFIGS:
      sa = Tile[c.in_dtype, mp.ROWS, mp.RM, mp.KT, 4]
      sb = Tile[c.in_dtype, mp.COLS, mp.RN, mp.KT, 4]
      sc = Tile[c.out_dtype, mp.WORKERS, mp.RM, mp.RN, 4, 4]
      ir = mp.matmul_peak.trace(
        sa, sb, sc, slab=c.slab, slab_last=c.slab_last,
        b_stages=c.b_stages, a_stages=c.a_stages, fidelity=c.fidelity, write_c=True,
      )
      collected.append((f"matmul_peak:{c.name}", ir))

  if "d4drc" in wanted:
    from examples.d4drc import D4DRCBlackhole
    g = D4DRCBlackhole.trace_offline(H=10, W=10, phases=2, fast_sfpu=False)
    collected.extend(_unique_graph_kernels([g], "d4drc"))
    g_fast = D4DRCBlackhole.trace_offline(H=10, W=10, phases=2, fast_sfpu=True)
    for nm, ir in _unique_graph_kernels([g_fast], "d4drc_fast"):
      if "lstm" in nm:
        collected.append((nm, ir))

  if "train_llama3" in wanted:
    from examples.train_llama3 import LLAMA3_TINY, Llama3Trainer
    m = Llama3Trainer(cfg=LLAMA3_TINY, bs=2, seq_len=64, wd=0.01, chunk_tiles=4, fused_opt=True, offline=True)
    g = m.trace_offline()
    collected.extend(_unique_graph_kernels([g], "train_llama3"))

  if "inkling" in wanted:
    from examples.inkling import Inkling2Mini
    body_g, head_g, _ = Inkling2Mini.trace_offline(max_ctx=1024, compile_kernels=False, tp=1)
    collected.extend(_unique_graph_kernels([body_g, head_g], "inkling"))

  if "inkling_prefill" in wanted:
    from examples.inkling import Inkling2Mini
    from examples.inkling_prefill import Prefill
    from tinybh import CommandGraph, Param
    m = Inkling2Mini(max_ctx=1024, offline=True, tp=1)
    pre = Prefill(m, 64)
    pg = CommandGraph(l1_limit=m.l1_floor, compile_kernels=False)
    pre.body(pg, Param("pos", "i"), Param("live", "i"))
    collected.extend(_unique_graph_kernels([pg], "inkling_prefill"))

  if "inkling_serve" in wanted:
    from examples.inkling_serve import InklingServer
    from tinybh import CommandGraph, Param
    srv = InklingServer(max_ctx=1024, slots=16, tp=1, offline=True)
    dg = CommandGraph(l1_limit=srv.model.l1_floor, compile_kernels=False)
    srv.build_decode(dg, Param("max_pos", "i"), Param("live", "i"))
    pg = CommandGraph(l1_limit=srv.model.l1_floor, compile_kernels=False)
    srv.build_prefill_chunk(pg, 64, Param("base", "i"), Param("live", "i"), Param("slot", "i"))
    collected.extend(_unique_graph_kernels([dg, pg], "inkling_serve"))

  if "qwen38" in wanted:
    from examples.qwen38 import Qwen38
    dec_g, pre_gs, _ = Qwen38.trace_offline(tp=1, slots=1, max_ctx=4096, prefill_buckets=(64,))
    collected.extend(_unique_graph_kernels([dec_g, *pre_gs.values()], "qwen38"))

  return collected


def format_summary_table(results: Sequence[AuditResult]) -> str:
  """Format a ranked summary table across audited kernels."""
  ranked = sorted(
    results,
    key=lambda r: (-len(r.hazards), -len(r.perfs), -r.metrics.get("code_bytes", 0), r.name),
  )
  hdr = (
    f"{'Kernel':<46s} {'Haz':>3s} {'Perf':>4s} {'Bytes':>6s} "
    f"{'RV32':>5s} {'InRV':>4s} {'LICM':>4s} {'Spil':>4s} "
    f"{'InTx':>4s} {'InCfg':>5s} {'MOPfb':>5s} {'RepLp':>5s}"
  )
  lines = [hdr, "-" * len(hdr)]
  for r in ranked:
    m = r.metrics
    licm = m.get("loop_invariant_li", 0) + m.get("loop_invariant_lw", 0)
    lines.append(
      f"{r.name[:46]:<46s} {len(r.hazards):3d} {len(r.perfs):4d} {m.get('code_bytes', 0):6d} "
      f"{m.get('total_rv32_insts', 0):5d} {m.get('inner_loop_rv32_insts', 0):4d} {licm:4d} {m.get('spills', 0):4d} "
      f"{m.get('inner_loop_tx_words', 0):4d} {m.get('inner_loop_cfg_writes', 0):5d} "
      f"{m.get('mop_fallbacks', 0):5d} {m.get('replay_reloads_in_loops', 0):5d}"
    )
  total_h = sum(len(r.hazards) for r in results)
  total_p = sum(len(r.perfs) for r in results)
  lines.append("-" * len(hdr))
  lines.append(f"Total: {len(results)} kernels audited | {total_h} hazards | {total_p} perf findings")
  return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
  p = argparse.ArgumentParser(description="Post-Codegen Assembly & Sync Auditor for tinybh")
  p.add_argument(
    "--suite", action="append",
    help="Filter example suites (gdn, matmul_peak, d4drc, train_llama3, inkling, inkling_prefill, inkling_serve, qwen38)",
  )
  p.add_argument("--verbose", "-v", action="store_true", help="Print individual findings")
  p.add_argument("--hazards-only", action="store_true", help="Print only hazard findings in verbose mode")
  args = p.parse_args(argv)

  kernels = collect_example_kernels(args.suite)
  results: list[AuditResult] = []
  for label, ir in kernels:
    results.append(audit_kernel(ir, name=label))

  print(format_summary_table(results))
  if args.verbose:
    print()
    for r in results:
      items = r.hazards if args.hazards_only else [*r.hazards, *r.perfs]
      for f in items:
        print(f.fmt())
  return 1 if any(r.hazards for r in results) else 0


if __name__ == "__main__":
  raise SystemExit(main())
