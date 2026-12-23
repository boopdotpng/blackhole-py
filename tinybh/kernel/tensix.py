"""Lower TRISC streams to configuration changes, stalls, MOP/REPLAY and RV32IM.

In order:
  hoist: a TxConfig/TxConfigDyn with one loop-invariant value moves before its enclosing loop
  finish: writes only registers that change, inserts STALLWAITs between units and SFPNOPs between SFPU ops
  form_mops: fixed-word loops become MOPs (with 32-slot REPLAY for >2 words), loading templates once outside
  emit_to_rv32: encodes inline Tensix words (with RV32 NOP padding around REPLAY records per PushTensixInstruction.md),
                dynamic word pushes, and RV32 control flow into an RV32Builder."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Iterable, cast
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.cfg import Field, Set
from tinybh.kernel.asm import RInst, RV32Builder, ZERO, _fits12, _i, _s32
from tinybh.kernel.sym import Const, Sym, Var, sym

W, S, O = tt.Wait, tt.Stall, tt.TensixOp
UNITS = int(W.UNPACK0 | W.UNPACK1 | W.MATH | W.PACK0 | W.SFPU)
_MSP = int(W.MATH | W.SFPU | W.PACK0)
_STALL_FOR = {int(W.MATH): int(S.MATH), int(W.SFPU): int(S.SFPU), int(W.PACK0): int(S.PACK)}
_SYNC_STALL = int(S.SYNC)

# **** Plain TRISC stream nodes ****

@dataclass(slots=True)
class TxWord:
  word: tt.Tensix
  dyn: Sym|None = None
  dst_mask: int = -1   # bitmask of physical Dst rows touched (-1 = conservative all slots)

@dataclass(slots=True)
class TxConfig:
  sets: tuple[Set, ...]

@dataclass(slots=True)
class TxConfigDyn:
  field: Field
  val: Sym

@dataclass(slots=True)
class TxSfpuSetup:
  """Hoistable SFPU setup (LoadMacroConfig, L12..L14 consts, read-only LUT/resident LRegs)."""
  words: tuple[tt.Tensix, ...]
  keeps: frozenset[int] = frozenset()

@dataclass(slots=True)
class TxSfpuDrain:
  """Minimum cycles needed to drain an active SFPLOADMACRO pipeline before a subsequent SFPU op."""
  cycles: int

@dataclass(slots=True)
class TxSettle:
  pass

@dataclass(slots=True)
class TxRecord:
  at: int
  words: tuple[int, ...]

@dataclass(slots=True)
class TxDrain:
  reg: int = 4

@dataclass(slots=True)
class TxMopLoad:
  words: tuple[int, ...]

@dataclass(slots=True)
class TxWaitCtr:
  addr: int
  target: Sym

@dataclass(slots=True)
class TxStoreCtr:
  addr: int
  val: Sym

@dataclass(slots=True)
class TxLoop:
  var: Var
  n: int|Sym
  body: list[TxItem] = field(default_factory=list)

@dataclass(slots=True)
class TxWhen:
  cond: Sym
  body: list[TxItem] = field(default_factory=list)

TxItem = (TxWord | TxConfig | TxConfigDyn | TxSfpuSetup | TxSfpuDrain | TxSettle | TxRecord | TxDrain | TxMopLoad |
          TxWaitCtr | TxStoreCtr | TxLoop | TxWhen)

def tx(*ws:tt.Tensix, dst_mask:int=-1) -> list[TxItem]: return [TxWord(w, dst_mask=dst_mask) for w in ws]
def tx_dyn(w:tt.Tensix, val:Sym|int, *, dst_mask:int=-1) -> TxItem:
  v = sym(val)
  if isinstance(v, Const): return TxWord(cast(tt.Tensix, tt.decode(int(w) | int(v.val))), dst_mask=dst_mask)
  return TxWord(w, v, dst_mask=dst_mask)
def tx_config(*sets:Set) -> TxItem: return TxConfig(sets)
def tx_config_dyn(f:Field, val:Sym|int) -> TxItem:
  v = sym(val)
  if isinstance(v, Const): return TxConfig((f(int(v.val)),))
  return TxConfigDyn(f, v)
def tx_configs(want:dict[Field, Sym|int]) -> list[TxItem]:
  static = [f(v) for f, v in want.items() if isinstance(v, int)]
  return [*(tx_config_dyn(f, v) for f, v in want.items() if isinstance(v, Sym)), *([TxConfig(tuple(static))] if static else [])]

def _config_want(x:TxItem) -> dict[Field, Sym|int]:
  if isinstance(x, TxConfigDyn): return {x.field: x.val}
  if isinstance(x, TxConfig): return {s.field: s.value for s in x.sets}
  return {}

def _loads_mem(v:Sym|int) -> bool:
  return isinstance(v, Sym) and any(vr.kind == "scalar" for vr in v.vars())

def _may_skip(x:TxLoop|TxWhen) -> bool:
  if isinstance(x, TxWhen): return not (isinstance(x.cond, Const) and bool(x.cond.val))
  return (x.n if isinstance(x.n, int) else x.n.vmin) < 1

def _iter_items(b:list[TxItem]) -> Iterable[TxItem]:
  for x in b:
    if isinstance(x, (TxLoop, TxWhen)): yield from _iter_items(x.body)
    else: yield x

def _inner_vars(b:list[TxItem]) -> set[Var]:
  out: set[Var] = set()
  for x in b:
    if isinstance(x, TxLoop):
      out.add(x.var)
      out |= _inner_vars(x.body)
    elif isinstance(x, TxWhen):
      out |= _inner_vars(x.body)
  return out

def _wants(b:list[TxItem]) -> list[dict[Field, Sym|int]]:
  out: list[dict[Field, Sym|int]] = []
  for x in b:
    if isinstance(x, (TxLoop, TxWhen)): out.extend(_wants(x.body))
    elif w := _config_want(x): out.append(w)
  return out

def _sfpu_word_writes(w:tt.Tensix) -> tuple[int, bool]:
  """Return (bitmask of LReg 0..7 written by `w`, True if `w` mutates SFPCONFIG / LoadMacroConfig / L12..L14)."""
  if not w.is_sfpu: return 0, False
  if w.op is O.SFPCONFIG: return 0, True
  if w.op is O.SFPLOADMACRO:
    vd = (int(cast(tt.SfpuMem, w).lreg) & 3) | ((cast(tt.SfpuMem, w).addr & 1) << 2)
    return 1 << vd, False
  if hasattr(w, "dest") and int(cast(Any, w).dest) >= 12: return 0, True
  return w.lreg_writes & 0xFF, False

def _sfpu_setups(b:list[TxItem]) -> list[TxSfpuSetup]:
  out: list[TxSfpuSetup] = []
  for x in b:
    if isinstance(x, (TxLoop, TxWhen)): out.extend(_sfpu_setups(x.body))
    elif isinstance(x, TxSfpuSetup): out.append(x)
  return out

def _sfpu_body_clobbers(b:list[TxItem]) -> tuple[int, bool]:
  mask, cfg_w = 0, False
  for x in _iter_items(b):
    if isinstance(x, TxWord):
      if x.dyn is not None and x.word.is_sfpu: cfg_w = True
      m, c = _sfpu_word_writes(x.word)
      mask |= m; cfg_w |= c
  return mask, cfg_w

def _strip_sfpu_setup(b:list[TxItem], key:tuple[int, ...]) -> list[TxItem]:
  out: list[TxItem] = []
  for x in b:
    if isinstance(x, TxLoop): out.append(TxLoop(x.var, x.n, _strip_sfpu_setup(x.body, key)))
    elif isinstance(x, TxWhen): out.append(TxWhen(x.cond, _strip_sfpu_setup(x.body, key)))
    elif isinstance(x, TxSfpuSetup) and tuple(map(int, x.words)) == key: continue
    else: out.append(x)
  return out

# **** Pass 1: hoist loop-invariant configs & SFPU macro/LUT setups ****

def hoist(b:list[TxItem]) -> list[TxItem]:
  out: list[TxItem] = []
  for x in b:
    if isinstance(x, (TxLoop, TxWhen)):
      body = hoist(x.body)
      inside = _inner_vars(body)
      if isinstance(x, TxLoop): inside.add(x.var)
      vals: dict[Field, dict[Any, Sym|int]] = {}
      for d in _wants(body):
        for f, v in d.items(): vals.setdefault(f, {})[v] = v
      up = {f: v for f, vs in vals.items() if len(vs) == 1 for v in vs.values()
            if not (isinstance(v, Sym) and (v.vars() & inside or _loads_mem(v)))}
      if up:
        out.extend(tx_configs(up))
        body = _strip(body, up)
      # Hoist unique loop-invariant SFPU setup (LoadMacroConfig, LUT tables, L12..L14 consts) out of loops
      if isinstance(x, TxLoop):
        setups = _sfpu_setups(body)
        keys = {tuple(map(int, s.words)): s for s in setups}
        if len(keys) == 1:
          key, su = next(iter(keys.items()))
          wmask, cfg_w = _sfpu_body_clobbers(body)
          if not cfg_w and not any((wmask >> r) & 1 for r in su.keeps):
            out.append(su)
            body = _strip_sfpu_setup(body, key)
      out.append(TxLoop(x.var, x.n, body) if isinstance(x, TxLoop) else TxWhen(x.cond, body))
    else:
      out.append(x)
  return out

def _strip(b:list[TxItem], up:dict[Field, Sym|int]) -> list[TxItem]:
  out: list[TxItem] = []
  for x in b:
    if isinstance(x, TxLoop): out.append(TxLoop(x.var, x.n, _strip(x.body, up)))
    elif isinstance(x, TxWhen): out.append(TxWhen(x.cond, _strip(x.body, up)))
    elif want := _config_want(x): out.extend(tx_configs({f: v for f, v in want.items() if f not in up}))
    else: out.append(x)
  return out

# **** Pass 2: config diffs, STALLWAITs, SFPNOPs ****

@dataclass
class State:
  cfg: cfg.ConfigState
  held: dict[Field, Sym|int] = field(default_factory=dict)
  busy: int = 0
  busy_tiles: dict[int, int] = field(default_factory=lambda: {int(W.MATH): 0, int(W.SFPU): 0, int(W.PACK0): 0})
  sfpu: tt.Tensix|None = None
  sfpu_setup: tuple[int, ...]|None = None
  sfpu_keeps: frozenset[int] = frozenset()
  sfpu_drain: int = 0
  def merge(self, other:State):
    self.busy |= other.busy
    for u in self.busy_tiles: self.busy_tiles[u] |= other.busy_tiles[u]
    self.cfg.dirty_readers |= other.cfg.dirty_readers
    self.sfpu_drain = max(self.sfpu_drain, other.sfpu_drain)
    if self.sfpu_setup != other.sfpu_setup: self.sfpu_setup, self.sfpu_keeps = None, frozenset()
  def copy(self) -> State:
    return State(self.cfg.copy(), dict(self.held), self.busy, dict(self.busy_tiles), self.sfpu, self.sfpu_setup, self.sfpu_keeps, self.sfpu_drain)

def stall_for(w:tt.Tensix, busy:int, busy_tiles:dict[int, int], dst_mask:int=-1) -> tuple[int, int]:
  """Units `w` must wait for, and the STALLWAIT stall class (physical Dst row tracking allows disjoint FPU+SFPU overlap!)."""
  if w.op is O.SEMPOST: return busy, _SYNC_STALL
  if w.op is O.ZEROACC:
    # Dst.md: ZEROACC in the same cycle as SFPSTORE drops DstRowValid even on the other half
    wait = busy & int(W.SFPU | W.PACK0)
    return wait, int(S.MATH) if wait else 0
  unit = int(w.unit)
  if not (unit & _MSP): return 0, 0
  wait = 0
  for other in (int(W.MATH), int(W.SFPU), int(W.PACK0)):
    if other != unit and (busy & other) and (busy_tiles.get(other, -1) & dst_mask):
      wait |= other
  return wait, _STALL_FOR[unit] if wait else 0

def finish(b:list[TxItem], st:State) -> list[TxItem]:
  out: list[TxItem] = []
  def write_dyn(f:Field, v:Sym) -> list[TxItem]:
    wait = f.reader & st.cfg.dirty_readers
    stall = tx(tt.STALLWAIT(stall=S.CFG, wait=wait)) if wait else []
    st.cfg.dirty_readers &= ~wait
    if f.space is cfg.Space.THREAD: return [*stall, tx_dyn(tt.SETC16(word=f.word), v)]
    if f.width == 32:
      gpr = 4 + f.word // 48
      return [tx_dyn(tt.SETDMAREG(half_reg=2 * gpr), (v & 0xffff) << 8),
              tx_dyn(tt.SETDMAREG(half_reg=2 * gpr + 1), ((v >> 16) & 0xffff) << 8),
              *tx(tt.STALLWAIT(stall=S.CFG, wait=wait | W.THCON), tt.WRCFG(gpr=gpr, word=f.word), tt.NOP(), tt.NOP())]
    byte, sh = f.shift // 8, f.shift % 8
    assert sh + f.width <= 8, f"{f.name} spans bytes"
    w = (tt.RMWCIB0, tt.RMWCIB1, tt.RMWCIB2, tt.RMWCIB3)[byte](mask=((1 << f.width) - 1) << sh, word=f.word)
    return [*stall, tx_dyn(w, v << (8 + sh))]

  def write(want:dict[Field, Sym|int]):
    static: list[Set] = []
    for f, v in want.items():
      held = st.held.pop(f, None)
      if isinstance(v, int):
        if not (isinstance(held, int) and held == v): static.append(f(v))
        if f.volatile: st.held[f] = v
        continue
      if held != v or _loads_mem(v):
        out.extend(write_dyn(f, v))
        st.cfg.invalidate([f])
      st.held[f] = v
    if static: out.extend(tx(*st.cfg.diff(static)))

  def flush_drain():
    if st.sfpu_drain > 0:
      for _ in range(st.sfpu_drain):
        out.append(TxWord(tt.SFPNOP()))
        st.sfpu = tt.SFPNOP()
      st.sfpu_drain = 0

  def ran(w:tt.Tensix, dst_mask:int=-1):
    if w.op is O.STALLWAIT:
      wait_m = int(cast(tt.StallWait, w).wait)
      st.busy &= ~wait_m
      for u in (int(W.MATH), int(W.SFPU), int(W.PACK0)):
        if wait_m & u: st.busy_tiles[u] = 0
      if wait_m & int(W.SFPU): st.sfpu_drain = 0  # hardware STALLWAIT(wait=SFPU) drains SFPLOADMACRO!
    u = int(w.unit) & UNITS
    st.busy |= u
    if u in st.busy_tiles: st.busy_tiles[u] |= dst_mask
    st.cfg.mark_ran(int(w.unit))
    if w.is_sfpu:
      st.sfpu = w
      wm, wc = _sfpu_word_writes(w)
      if wc or any((wm >> r) & 1 for r in st.sfpu_keeps): st.sfpu_setup = None; st.sfpu_keeps = frozenset()
      if w.op is O.SFPNOP and st.sfpu_drain > 0: st.sfpu_drain -= 1
    elif st.sfpu_drain > 0 and not (int(w.unit) & _MSP):
      st.sfpu_drain -= 1

  def before(ws:Iterable[tt.Tensix], dst_mask:int=-1):
    for w in ws:
      units, cls = stall_for(w, st.busy, st.busy_tiles, dst_mask)
      if units:
        out.extend(tx(tt.STALLWAIT(stall=cls, wait=units)))
        st.busy &= ~units
        for u in (int(W.MATH), int(W.SFPU), int(W.PACK0)):
          if units & u: st.busy_tiles[u] = 0
        if units & int(W.SFPU): st.sfpu_drain = 0

  for x in b:
    if isinstance(x, (TxLoop, TxWhen)):
      # Conditional siblings can overlap. Merge both incoming states at
      # each exit, including busy rows that a skipped body did not drain.
      inner = {f for d in _wants(x.body) for f in d}
      loop = isinstance(x, TxLoop)
      multi = loop and sym(x.n).vmax > 1
      if any(isinstance(it, TxWord) and it.word.is_sfpu for it in _iter_items(x.body)): flush_drain()
      entry = st.copy() if _may_skip(x) else None
      if multi:
        st.cfg.invalidate(inner)
        st.held = {f:v for f,v in st.held.items() if f not in inner}
        trial = st.copy()
        finish(x.body, trial)
        st.merge(trial)
      body = finish(x.body, st)
      sf = [it.word for it in _iter_items(body) if isinstance(it, TxWord) and it.word.is_sfpu]
      if multi and sf and tt.needs_sfp_nop(sf[-1], sf[0]): body.extend(tx(tt.SFPNOP()))
      if multi and sf and st.sfpu_drain:
        body.extend(tx(*([tt.SFPNOP()]*st.sfpu_drain)))
        st.sfpu_drain = 0
      if entry:
        st.cfg.invalidate(inner)
        st.merge(entry)
        if st.sfpu != entry.sfpu:
          if st.sfpu and (st.sfpu.sfpu_post_nop or st.sfpu.lreg_late_writes): body.extend(tx(tt.SFPNOP()))
          st.sfpu = entry.sfpu
      st.held = {f:v for f,v in st.held.items() if not (entry and f in inner or loop and isinstance(v, Sym) and x.var in v.vars())}
      out.append(TxLoop(x.var, x.n, body) if loop else TxWhen(x.cond, body))
      continue
    if isinstance(x, (TxConfig, TxConfigDyn)): write(_config_want(x))
    elif isinstance(x, TxSfpuDrain):
      st.sfpu_drain = max(st.sfpu_drain, x.cycles)
    elif isinstance(x, TxSfpuSetup):
      key = tuple(map(int, x.words))
      if key and st.sfpu_setup != key:
        flush_drain()
        for w in x.words:
          before([w], 0)
          if w.is_sfpu and st.sfpu is not None and tt.needs_sfp_nop(st.sfpu, w): out.extend(tx(tt.SFPNOP(), dst_mask=0))
          ran(w, 0)
          out.append(TxWord(w, dst_mask=0))
        st.sfpu_setup, st.sfpu_keeps = key, x.keeps
    elif isinstance(x, TxSettle):
      if st.busy:
        out.extend(tx(tt.STALLWAIT(stall=S.SYNC, wait=st.busy)))
        if st.busy & int(W.SFPU): st.sfpu_drain = 0
      out.append(TxDrain(4))
      st.busy = 0
      for u in st.busy_tiles: st.busy_tiles[u] = 0
    elif isinstance(x, TxWord):
      if x.word.is_sfpu and x.word.op is not O.SFPNOP: flush_drain()
      before([x.word], x.dst_mask)
      if x.word.is_sfpu and st.sfpu is not None and tt.needs_sfp_nop(st.sfpu, x.word): out.extend(tx(tt.SFPNOP()))
      ran(x.word, x.dst_mask)
      out.append(x)
    else:
      out.append(x)
  return out

# **** Pass 3: MOP & 32-slot REPLAY compression ****

class Replay:
  def __init__(self, reserved:int):
    self.size, self.at, self.held = tt.REPLAY_LEN - reserved, 0, dict[tuple[int, ...], int]()
  def place(self, ws:tuple[tt.Tensix, ...]) -> int|None:
    key = tuple(map(int, ws))
    if key in self.held: return self.held[key]
    if self.at + len(key) > self.size: return None
    self.held[key], self.at = self.at, self.at + len(key)
    return self.held[key]

def _fixed(b:list[TxItem]) -> list[tt.Tensix]:
  ws = [x.word for x in b if isinstance(x, TxWord) and x.dyn is None]
  return ws if len(ws) == len(b) else []

def form_mops(b:list[TxItem], rep:Replay, risc:int, name:str|None=None, warnings:list[str]|None=None) -> list[TxItem]:
  # mops[id(loop)] = (mop_template, skip_tail_words, dynamic_record_or_None)
  mops: dict[int, tuple[tuple[int, ...], int, tuple[int, tuple[int, ...]]|None]] = {}
  def match(items:list[TxItem]):
    for i, x in enumerate(items):
      if isinstance(x, TxWhen): match(x.body); continue
      if not isinstance(x, TxLoop): continue
      ws = _fixed(x.body)
      n = x.n if isinstance(x.n, int) else (int(x.n.val) if isinstance(x.n, Const) else 0)
      tail = _fixed(items[i + 1:i + 1 + len(ws)])
      last = tail[-1] if n and ws and len(tail) == len(ws) and tail[:-1] == ws[:-1] and tail[-1].op is ws[-1].op else None
      if last is not None: n += 1
      if n > 1 and len(ws) * n >= 4 and not any(w.op in tt.BAD_MOP_OPS for w in ws):
        t = None
        dyn_rec: tuple[int, tuple[int, ...]]|None = None
        if n <= tt.MOP_MAX:
          if len(ws) == 1: t = tt.mop_cfg_t1(1, n, ws[0], l0_last=last)
          elif len(ws) == 2 and last is None: t = tt.mop_cfg_t1(1, n, ws[0], loop1=ws[1])
          elif (at := rep.place(tuple(ws[:-1]))) is not None:
            t = tt.mop_cfg_t1(n, 1, ws[-1], start=tt.replay_exec(len(ws) - 1, at), l0_last=last)
          elif len(ws) - 1 <= rep.size:
            # Reuse the 32-slot REPLAY buffer by re-recording at slot 0 before this sequential loop!
            key = tuple(map(int, ws[:-1]))
            t = tt.mop_cfg_t1(n, 1, ws[-1], start=tt.replay_exec(len(ws) - 1, 0), l0_last=last)
            dyn_rec = (0, key)
        if t is not None:
          mops[id(x)] = (t, 0 if last is None else len(ws), dyn_rec)
          continue
        msg = f"WARN {name or 'kernel'}: TRISC{risc} loop of {n}x{len(ws)} words missed 32-slot REPLAY/MOP (RV32 push fallback)"
        if warnings is not None: warnings.append(msg)
      match(x.body)
  match(b)

  has_dyn = any(rec is not None for _, _, rec in mops.values())
  live_rec: dict[int, tuple[int, ...]] = {at: ws for ws, at in rep.held.items()}
  loaded: tuple[int, ...]|None = None
  mopped = False
  def templates(items:list[TxItem]) -> set[tuple[int, ...]]:
    out: set[tuple[int, ...]] = set()
    for x in items:
      if isinstance(x, TxLoop):
        if id(x) in mops: out.add(mops[id(x)][0])
        else: out |= templates(x.body)
      elif isinstance(x, TxWhen): out |= templates(x.body)
    return out
  def is_mop(x:TxItem) -> bool: return isinstance(x, TxWord) and x.word.op is O.MOP
  def load(ts:set[tuple[int, ...]]) -> list[TxItem]:
    nonlocal loaded, mopped
    if not ts or ts == {loaded}: return []
    loaded = next(iter(ts)) if len(ts) == 1 else None
    if loaded is None: return []
    pre = [TxDrain(8)] if mopped else []
    mopped = False
    return [*pre, TxMopLoad(loaded)]
  def ensure_replay(at:int, ws:tuple[int, ...]) -> list[TxItem]:
    nonlocal mopped
    if live_rec.get(at) == ws: return []
    hi = at + len(ws)
    for k in [k for k, v in live_rec.items() if k < hi and at < k + len(v)]: del live_rec[k]
    live_rec[at] = ws
    pre = [TxDrain(8)] if mopped else []
    mopped = False
    return [*pre, TxRecord(at, ws)]
  def has_inner_dyn(items:list[TxItem]) -> bool:
    for x in items:
      if isinstance(x, TxLoop):
        if id(x) in mops and mops[id(x)][2] is not None: return True
        if has_inner_dyn(x.body): return True
      elif isinstance(x, TxWhen) and has_inner_dyn(x.body): return True
    return False
  def form(items:list[TxItem]) -> list[TxItem]:
    nonlocal mopped, loaded
    out: list[TxItem] = []
    skip = 0
    for x in items:
      if skip: skip -= 1; continue
      if isinstance(x, (TxLoop, TxWhen)):
        out += load(ts := templates([x]))
        if isinstance(x, TxLoop) and id(x) in mops:
          tmpl, skip, dyn_rec = mops[id(x)]
          if dyn_rec is not None:
            out += ensure_replay(*dyn_rec)
          elif has_dyn:
            ws = _fixed(x.body)
            if len(ws) >= 3 and (key := tuple(map(int, ws[:-1]))) in rep.held:
              out += ensure_replay(rep.held[key], key)
          out += tx(tt.MOP(template=1))
          mopped = True
        else:
          was = loaded
          if isinstance(x, TxLoop) and (bool(ts) or any(is_mop(u) for u in _iter_items(x.body))):
            mopped = True  # back-edge of an outer loop enters body after a prior iteration's MOP
          if has_dyn and isinstance(x, TxLoop) and has_inner_dyn(x.body):
            # Inside an outer loop that dynamically re-records REPLAY, clear live cache so each iter re-records safely
            live_rec.clear()
          was_live = dict(live_rec) if has_dyn else None
          nb = form(x.body)
          out.append(TxLoop(x.var, x.n, nb) if isinstance(x, TxLoop) else TxWhen(x.cond, nb))
          if _may_skip(x) and loaded != was: loaded = None
          if has_dyn and was_live is not None and live_rec != was_live:
            for k in list(live_rec):
              if was_live.get(k) != live_rec.get(k): del live_rec[k]
          mopped |= bool(ts) or any(is_mop(u) for u in _iter_items(x.body))
      else:
        mopped |= is_mop(x)
        out.append(x)
    return out
  return [*load(templates(b)), *form(b)]

# **** Pass 4: encode into RV32Builder ****

def emit_to_rv32(items:list[TxItem], b:RV32Builder):
  nop = _i(0x13, 0)
  run: list[int] = []
  def flush():
    if run:
      b.words(*run)
      run.clear()
  def go(seq:list[TxItem]):
    for x in seq:
      if isinstance(x, TxRecord):
        # Fused inline pushes corrupt sync unit's in-flight instruction count (PushTensixInstruction.md): pad with RV32 NOPs.
        run.append(nop)
        for w in tt.replay_record([cast(tt.Tensix, tt.decode(v)) for v in x.words], x.at):
          run.extend((tt.inline(int(w)), nop))
      elif isinstance(x, TxWord):
        if x.dyn is None:
          run.append(tt.inline(int(x.word)))
        else:
          flush()
          v = b.eval_sym(x.dyn)
          cw = _s32(int(x.word))
          if _fits12(cw):
            rd = b.vreg(); b.emit(RInst("ori", rd=rd, rs1=v, imm=cw))
          else:
            cr = b.li(cw)
            rd = b.vreg(); b.emit(RInst("or", rd=rd, rs1=v, rs2=cr))
          b.emit(RInst("push_word", rs1=rd))
      elif isinstance(x, TxDrain):
        flush()
        base = b.li(cfg.PC_BUF)
        b.st(base, ZERO, x.reg)
        v = b.ld(base, x.reg)
        b.emit(RInst("andi", rd=b.vreg(), rs1=v, imm=0))
        b.emit(RInst("fence"))
      elif isinstance(x, TxMopLoad):
        flush()
        base, regs = b.li(cfg.MOP_CFG), {}
        for i, w in enumerate(x.words):
          if w not in regs: regs[w] = b.li(_s32(w))
          b.st(base, regs[w], 4*i)
        b.emit(RInst("fence"))
      elif isinstance(x, TxWaitCtr):
        flush()
        treg = b.eval_sym(x.target)
        l_top = b.label("wait_")
        b.emit(RInst("label", label=l_top))
        b.emit(RInst("fence"))
        v = b.ld(ZERO, x.addr)
        b.emit(RInst("blt", rs1=v, rs2=treg, label=l_top))
        b.emit(RInst("fence"))
      elif isinstance(x, TxStoreCtr):
        flush()
        b.st(ZERO, b.eval_sym(x.val), x.addr)
        b.emit(RInst("fence"))
      elif isinstance(x, TxLoop):
        flush()
        def body(_=None):
          go(x.body)
          flush()
        b.loop(x.var, x.n, body)
      elif isinstance(x, TxWhen):
        flush()
        b.gate(x.cond, lambda: (go(x.body), flush()))
      else:
        raise TypeError(f"unlowered TRISC item {type(x).__name__}")
  go(items)
  flush()

def lower_trisc(stream:list[TxItem], risc:int, b:RV32Builder, reserved:int=0, *, name:str|None=None,
                warnings:list[str]|None=None) -> list[TxItem]:
  """Run hoist -> finish -> form_mops -> emit_to_rv32, returning final machine TxItems."""
  once = Var("__root__", 0, 0, "loop")
  root = hoist([TxLoop(once, 1, stream)])
  tree = [*root[:-1], *cast(TxLoop, root[-1]).body]
  rep = Replay(reserved)
  tree = finish(tree, State(cfg.ConfigState()))
  body = form_mops(tree, rep, risc, name, warnings)
  final = [*(TxRecord(at, ws) for ws, at in rep.held.items()), *body]
  emit_to_rv32(final, b)
  return final
