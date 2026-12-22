"""Stage B for the TRISCs (zero UOp): Tensix instruction streams -> config diffs, stalls, MOP/REPLAY, RV32IM.

In order:
  hoist: a TxConfig/TxConfigDyn with one loop-invariant value moves before its enclosing loop
  finish: writes only registers that change, inserts STALLWAITs between units and SFPNOPs between SFPU ops
  form_mops: fixed-word loops become MOPs (with 32-slot REPLAY for >2 words), loading templates once outside
  emit_to_rv32: encodes inline Tensix words (with RV32 NOP padding around REPLAY records per PushTensixInstruction.md),
                dynamic word pushes, and RV32 control flow into an RV32Builder."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, cast
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.cfg import Field, Set
from tinybh.hw.debug import debug_enabled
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

@dataclass(slots=True)
class TxConfig:
  sets: tuple[Set, ...]

@dataclass(slots=True)
class TxConfigDyn:
  field: Field
  val: Sym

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
class TxRawRV32:
  fn: Callable[[RV32Builder], None]

@dataclass(slots=True)
class TxLoop:
  var: Var
  n: int|Sym
  body: list[TxItem] = field(default_factory=list)

@dataclass(slots=True)
class TxWhen:
  cond: Sym
  body: list[TxItem] = field(default_factory=list)

TxItem = (TxWord | TxConfig | TxConfigDyn | TxSettle | TxRecord | TxDrain | TxMopLoad |
          TxWaitCtr | TxStoreCtr | TxRawRV32 | TxLoop | TxWhen)

def tx(*ws:tt.Tensix) -> list[TxItem]: return [TxWord(w) for w in ws]
def tx_dyn(w:tt.Tensix, val:Sym|int) -> TxItem:
  v = sym(val)
  if isinstance(v, Const): return TxWord(cast(tt.Tensix, tt.decode(int(w) | int(v.val))))
  return TxWord(w, v)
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

# **** Pass 1: hoist loop-invariant configs ****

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
  sfpu: tt.Tensix|None = None
  def copy(self) -> State: return State(self.cfg.copy(), dict(self.held), self.busy, self.sfpu)

def stall_for(w:tt.Tensix, busy:int) -> tuple[int, int]:
  """Units `w` must wait for, and the STALLWAIT stall class (Dst has no order between units)."""
  if w.op is O.SEMPOST: return busy, _SYNC_STALL
  unit = int(w.unit)
  if not (unit & _MSP): return 0, 0
  return busy & _MSP & ~unit, _STALL_FOR[unit]

def finish(b:list[TxItem], st:State) -> list[TxItem]:
  out: list[TxItem] = []
  def write_dyn(f:Field, v:Sym) -> list[TxItem]:
    if f.space is cfg.Space.THREAD: return [tx_dyn(tt.SETC16(word=f.word), v)]
    wait = f.reader & st.cfg.dirty_readers
    stall = tx(tt.STALLWAIT(stall=S.CFG, wait=wait)) if wait else []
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

  def ran(w:tt.Tensix):
    if w.op is O.STALLWAIT: st.busy &= ~int(cast(tt.StallWait, w).wait)
    st.busy |= int(w.unit) & UNITS
    st.cfg.mark_ran(int(w.unit))
    if w.is_sfpu: st.sfpu = w

  def before(ws:Iterable[tt.Tensix]):
    for w in ws:
      units, cls = stall_for(w, st.busy)
      if units:
        out.extend(tx(tt.STALLWAIT(stall=cls, wait=units)))
        st.busy &= ~units

  for x in b:
    if isinstance(x, (TxLoop, TxWhen)):
      inner = {f for d in _wants(x.body) for f in d}
      before(it.word for it in _iter_items(x.body) if isinstance(it, TxWord))
      st.cfg.invalidate(inner)
      lv = x.var if isinstance(x, TxLoop) else None
      st.held = {f: v for f, v in st.held.items() if f not in inner and not (lv is not None and isinstance(v, Sym) and lv in v.vars())}
      trial = st.copy()
      finish(x.body, trial)
      st.busy |= trial.busy
      st.cfg.dirty_readers |= trial.cfg.dirty_readers
      body = finish(x.body, st)
      sf = [it.word for it in _iter_items(body) if isinstance(it, TxWord) and it.word.is_sfpu]
      if sf and tt.needs_sfp_nop(sf[-1], sf[0]): body.extend(tx(tt.SFPNOP()))
      out.append(TxLoop(x.var, x.n, body) if isinstance(x, TxLoop) else TxWhen(x.cond, body))
      skip = _may_skip(x)
      if skip: st.cfg.invalidate(inner)
      st.held = {f: v for f, v in st.held.items()
                 if not (lv is not None and isinstance(v, Sym) and lv in v.vars()) and not (skip and f in inner)}
      continue
    if isinstance(x, (TxConfig, TxConfigDyn)): write(_config_want(x))
    elif isinstance(x, TxSettle):
      if st.busy: out.extend(tx(tt.STALLWAIT(stall=S.SYNC, wait=st.busy)))
      out.append(TxDrain(4))
      st.busy = 0
    elif isinstance(x, TxWord):
      before([x.word])
      if x.word.is_sfpu and st.sfpu is not None and tt.needs_sfp_nop(st.sfpu, x.word): out.extend(tx(tt.SFPNOP()))
      ran(x.word)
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

def form_mops(b:list[TxItem], rep:Replay, risc:int, name:str|None=None) -> list[TxItem]:
  mops: dict[int, tuple[tuple[int, ...], int]] = {}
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
        if n <= tt.MOP_MAX:
          if len(ws) == 1: t = tt.mop_cfg_t1(1, n, ws[0], l0_last=last)
          elif len(ws) == 2 and last is None: t = tt.mop_cfg_t1(1, n, ws[0], loop1=ws[1])
          elif (at := rep.place(tuple(ws[:-1]))) is not None:
            t = tt.mop_cfg_t1(n, 1, ws[-1], start=tt.replay_exec(len(ws) - 1, at), l0_last=last)
        if t is not None:
          mops[id(x)] = (t, 0 if last is None else len(ws))
          continue
        if debug_enabled("warn", name): print(f"TT: {name or 'kernel'} RISC {risc} runs a loop of {n} x {len(ws)} words without a MOP")
      match(x.body)
  match(b)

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
    nonlocal loaded
    if not ts or ts == {loaded}: return []
    loaded = next(iter(ts)) if len(ts) == 1 else None
    if loaded is None: return []
    return [*( [TxDrain(8)] if mopped else [] ), TxMopLoad(loaded)]
  def form(items:list[TxItem]) -> list[TxItem]:
    nonlocal mopped, loaded
    out: list[TxItem] = []
    skip = 0
    for x in items:
      if skip: skip -= 1; continue
      if isinstance(x, (TxLoop, TxWhen)):
        out += load(ts := templates([x]))
        mopped |= bool(ts) or any(is_mop(u) for u in _iter_items(x.body))
        if isinstance(x, TxLoop) and id(x) in mops:
          out += tx(tt.MOP(template=1))
          skip = mops[id(x)][1]
        else:
          was = loaded
          nb = form(x.body)
          out.append(TxLoop(x.var, x.n, nb) if isinstance(x, TxLoop) else TxWhen(x.cond, nb))
          if _may_skip(x) and loaded != was: loaded = None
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
        if x.reg == 4: b.st(ZERO, ZERO, cfg.PC_BUF)
        v = b.ld(ZERO, cfg.PC_BUF + x.reg)
        b.emit(RInst("andi", rd=b.vreg(), rs1=v, imm=0))
        b.emit(RInst("fence"))
      elif isinstance(x, TxMopLoad):
        flush()
        for i, w in enumerate(x.words): b.st(ZERO, b.li(_s32(w)), cfg.MOP_CFG + 4 * i)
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
      elif isinstance(x, TxRawRV32):
        flush()
        x.fn(b)
      elif isinstance(x, TxLoop):
        flush()
        n = x.n.val if isinstance(x.n, Const) else x.n
        if isinstance(n, int) and n <= 0: continue
        if isinstance(n, int) and n == 1:
          prev = dict(b._var_reg)
          b._var_reg[x.var] = ZERO
          go(x.body)
          flush()
          b._var_reg = prev
        else:
          def _body(_iv, body=x.body):
            go(body); flush()
          b.loop(x.var, x.n, _body)
      elif isinstance(x, TxWhen):
        flush()
        if isinstance(x.cond, Const):
          if x.cond.val: go(x.body); flush()
        else:
          def _gbody(body=x.body):
            go(body); flush()
          b.gate(x.cond, _gbody)
      else:
        raise TypeError(f"unlowered TRISC item {type(x).__name__}")
  go(items)
  flush()

def lower_trisc(stream:list[TxItem], risc:int, b:RV32Builder, reserved:int=0, *, name:str|None=None) -> list[TxItem]:
  """Run hoist -> finish -> form_mops -> emit_to_rv32, returning final machine TxItems."""
  once = Var("__root__", 0, 0, "loop")
  root = hoist([TxLoop(once, 1, stream)])
  tree = [*root[:-1], *cast(TxLoop, root[-1]).body]
  rep = Replay(reserved)
  tree = finish(tree, State(cfg.ConfigState()))
  body = form_mops(tree, rep, risc, name)
  final = [*(TxRecord(at, ws) for ws, at in rep.held.items()), *body]
  emit_to_rv32(final, b)
  return final
