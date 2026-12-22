"""Stage B for the TRISCs: a stream of Tensix instruction UOps to the words that run.

A stream is a list of UOps in order: Tensix instructions (a CALL of a NATIVE whose code is the word, an operand is or'ed into it), RV32 ones,
RANGE and END, and these pseudo instructions: Config and ConfigDyn, what the registers must hold from here on; Settle, wait until all the
thread did is visible to the RISC. In order:
  hoist: a Config goes in front of every loop in which nothing disagrees with it
  finish: writes only the registers that change, and puts STALLWAITs between units and NOPs between SFPU instructions that need them
  form_mops: a loop of fixed words becomes a MOP, of a REPLAY if it's more than two, its template loaded in front of the loops that share it
  encode: words and what the RISC computes, as rv32.py takes them"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, cast
from tinybh.dtype import dtypes
from tinybh.hw.debug import debug_enabled
from tinybh.compiler import rv32
from tinybh.compiler.rv32 import FENCE, RVOps, inline_words, mem_ld, mem_st, push_word
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.cfg import Field, Set, Space  # noqa: F401  # for UIR eval of Config
from tinybh.ir.ops import Ops, UOp

W, S, O = tt.Wait, tt.Stall, tt.TensixOp
UNITS = W.UNPACK0|W.UNPACK1|W.MATH|W.PACK0|W.SFPU

@dataclass(frozen=True)
class Config:
  """Register fields and the values they must hold"""
  sets: tuple[Set, ...]
  def __str__(self) -> str: return "Config " + " ".join(f"{s.field.name}={s.value}" for s in self.sets)
@dataclass(frozen=True)
class ConfigDyn:
  """A register field that must hold the operand, which the RISC computes"""
  field: Field
  def __str__(self) -> str: return f"Config {self.field.name}="
@dataclass(frozen=True)
class Record:
  """Words into the replay buffer from slot `at`"""
  at: int
  words: tuple[int, ...]
@dataclass(frozen=True)
class Settle: pass

def tx(*ws:tt.Tensix) -> list[UOp]: return [UOp.ins(w, (), dtypes.void) for w in ws]
def dyn(w:tt.Tensix, val:UOp) -> UOp: return UOp.ins(w, (val.cast(dtypes.int),), dtypes.void)
def config(*sets:Set) -> UOp: return UOp.ins(Config(sets), (), dtypes.void)
def config_dyn(f:Field, val:UOp|int) -> UOp:
  if isinstance(val, UOp) and val.vmin != val.vmax: return UOp.ins(ConfigDyn(f), (val,), dtypes.void)
  return config(f(val.vmin if isinstance(val, UOp) else val))
def configs(want:dict[Field, UOp|int]) -> list[UOp]:
  static = [f(v) for f,v in want.items() if not isinstance(v, UOp)]
  return [*(config_dyn(f, v) for f,v in want.items() if isinstance(v, UOp)), *([config(*static)] if static else [])]
def config_want(u:UOp) -> dict[Field, UOp|int]:
  """What a Config or ConfigDyn asks for, nothing if u is neither"""
  if isinstance(c:=code(u), ConfigDyn): return {c.field: u.src_without_body[0]}
  return {s.field:s.value for s in c.sets} if isinstance(c, Config) else {}
def loads(v:UOp|int) -> bool:
  """Whether the RISC reads memory for v, which may hold something else the next time"""
  return isinstance(v, UOp) and any(code(u) is RVOps.LW and u.src_without_body[0] is not rv32.S0 for u in v.toposort())
SETTLE = UOp.ins(Settle(), (), dtypes.void)
def code(u:UOp) -> Any: return u.body.arg.code if u.op is Ops.CALL and u.body.op is Ops.NATIVE else None

# ***** the stream as a tree *****

@dataclass(eq=False)
class Nest:
  head: UOp
  body: list
  tail: UOp
def parse(stream:list[UOp]) -> list:
  stack:list[list] = [[]]
  heads:list[UOp] = []
  for u in stream:
    if u.op is Ops.RANGE:
      heads.append(u)
      stack.append([])
    elif u.op in (Ops.END, Ops.BACKEDGE):
      body = stack.pop()
      stack[-1].append(Nest(heads.pop(), body, u))
    else: stack[-1].append(u)
  return stack[0]
def may_skip(x:Nest) -> bool:
  """Whether a core can go past it without running what's inside: a when(), or a loop that may have no trips"""
  return x.head.dtype is not dtypes.void and bool(x.head.src) and x.head.src[0].vmin < 1
def flatten(b:list) -> list[UOp]: return [y for x in b for y in ([x.head, *flatten(x.body), x.tail] if isinstance(x, Nest) else [x])]

# ***** config *****

def key(v) -> Any: return id(v) if isinstance(v, UOp) else v
def wants(b:list) -> list[dict]:
  return [d for x in b for d in (wants(x.body) if isinstance(x, Nest) else [config_want(x)])]

def hoist(b:list) -> list:
  """Registers with one value in a whole loop are set in front of it, if that value doesn't depend on it or a loop in it"""
  out:list = []
  for x in b:
    if isinstance(x, Nest):
      x = Nest(x.head, hoist(x.body), x.tail)
      vals:dict[Any, dict] = {}
      inside = [x.head, *(u for u in flatten(x.body) if u.op is Ops.RANGE)]
      for d in wants(x.body):
        for f,v in d.items(): vals.setdefault(f, {})[key(v)] = v
      up = {f:v for f,vs in vals.items() if len(vs) == 1 for v in vs.values()
            if not (isinstance(v, UOp) and any(r in v.ranges for r in inside) or loads(v))}
      if up:
        out.extend(configs(up))
        x.body = strip(x.body, up)
    out.append(x)
  return out
def strip(b:list, up:dict) -> list:
  out:list = []
  for x in b:
    if isinstance(x, Nest): out.append(Nest(x.head, strip(x.body, up), x.tail))
    elif want:=config_want(x): out.extend(configs({f:v for f,v in want.items() if f not in up}))
    else: out.append(x)
  return out

def consumed(v:UOp) -> list[UOp]:
  """The RISC goes on only once a load has its value"""
  return [UOp.ins(RVOps.ANDI, (v, UOp.cconst(0, dtypes.int32)), dtypes.uint32), FENCE]
def drained(reg:int=4) -> list[UOp]:
  """The RISC waits until this thread's instructions are done (or, at 8, its MOPs are expanded)"""
  return [*([mem_st(cfg.PC_BUF, 0, 4)] if reg == 4 else []), *consumed(mem_ld(cfg.PC_BUF + reg))]

# ***** state along the stream *****

@dataclass
class State:
  cfg: cfg.ConfigState
  held: dict[Field, UOp|int] = field(default_factory=dict)  # fields that hold a value the RISC computed, or volatile ones, which cfg doesn't track
  busy: int = 0           # units that may still be running what this thread issued
  sfpu: tt.Tensix|None = None  # the last SFPU instruction, if nothing else came since
  def copy(self) -> State: return State(self.cfg.copy(), dict(self.held), self.busy, self.sfpu)

def stall_for(w:tt.Tensix, busy:int) -> tuple[int, int]:
  """The units `w` has to wait for, and the instruction class that waits. Dst has no order between units (Dst.md)"""
  if w.op is O.SEMPOST: return busy, int(S.SYNC)
  unit = int(w.unit)
  if not unit & int(W.MATH|W.SFPU|W.PACK0): return 0, 0
  return busy & int(W.MATH|W.SFPU|W.PACK0) & ~unit, int({int(W.MATH):S.MATH, int(W.SFPU):S.SFPU, int(W.PACK0):S.PACK}[unit])

def finish(b:list, st:State) -> list:
  out:list = []
  def write(want:dict):
    static = []
    for f,v in want.items():
      held = st.held.pop(f, None)
      if not isinstance(v, UOp):
        if not (isinstance(held, int) and held == v): static.append(f(v))
        if f.volatile: st.held[f] = v
        continue
      if held is not v or loads(v):
        out.extend(write_dyn(f, v))
        st.cfg.invalidate([f])
      st.held[f] = v
    if static: out.extend(tx(*st.cfg.diff(static)))
  def write_dyn(f:cfg.Field, v:UOp) -> list[UOp]:
    if f.space is cfg.Space.THREAD: return [dyn(tt.SETC16(word=f.word), v)]
    wait = f.reader & st.cfg.dirty_readers
    stall = tx(tt.STALLWAIT(stall=S.CFG, wait=wait)) if wait else []
    if f.width == 32:
      gpr = 4 + f.word // 48  # a register a field
      return [dyn(tt.SETDMAREG(half_reg=2*gpr), (v & 0xffff) << 8), dyn(tt.SETDMAREG(half_reg=2*gpr+1), (v >> 16) << 8),
              *tx(tt.STALLWAIT(stall=S.CFG, wait=wait|W.THCON), tt.WRCFG(gpr=gpr, word=f.word), tt.NOP(), tt.NOP())]
    byte, sh = f.shift // 8, f.shift % 8
    assert sh + f.width <= 8, f"{f.name} spans bytes"
    w = (tt.RMWCIB0, tt.RMWCIB1, tt.RMWCIB2, tt.RMWCIB3)[byte](mask=((1 << f.width) - 1) << sh, word=f.word)
    return [*stall, dyn(w, v.cast(dtypes.int) << (8 + sh))]
  def ran(w:tt.Tensix):
    if w.op is O.STALLWAIT: st.busy &= ~int(cast(tt.StallWait, w).wait)
    st.busy |= int(w.unit) & int(UNITS)
    st.cfg.mark_ran(int(w.unit))
    if w.is_sfpu: st.sfpu = w
  def before(ws:Iterable[tt.Tensix]):
    for w in ws:
      units, cls = stall_for(w, st.busy)
      if units:
        out.extend(tx(tt.STALLWAIT(stall=cls, wait=units)))
        st.busy &= ~units
  for x in b:
    if isinstance(x, Nest):
      # what differs inside, or depends on the loop, is unknown at its top
      inner = {f for d in wants(x.body) for f in d}
      before([c for u in flatten(x.body) if isinstance(c:=code(u), tt.Tensix)])
      st.cfg.invalidate(inner)
      st.held = {f:v for f,v in st.held.items() if f not in inner and not (isinstance(v, UOp) and x.head in v.ranges)}
      trial = st.copy()
      finish(x.body, trial)
      st.busy |= trial.busy
      st.cfg.dirty_readers |= trial.cfg.dirty_readers
      body = finish(x.body, st)
      sf = [c for u in flatten(body) if isinstance(c:=code(u), tt.Tensix) and c.is_sfpu]
      if sf and tt.needs_sfp_nop(sf[-1], sf[0]): body.extend(tx(tt.SFPNOP()))
      out.append(Nest(x.head, body, x.tail))
      # who skipped it has what was there before
      if may_skip(x): st.cfg.invalidate(inner)
      st.held = {f:v for f,v in st.held.items() if not (isinstance(v, UOp) and x.head in v.ranges) and not (may_skip(x) and f in inner)}
      continue
    c = code(x)
    if isinstance(c, (Config, ConfigDyn)): write(config_want(x))
    elif isinstance(c, Settle):
      if st.busy: out.extend(tx(tt.STALLWAIT(stall=S.SYNC, wait=st.busy)))
      out.extend(drained())
      st.busy = 0
    elif isinstance(c, tt.Tensix):
      before([c])
      if c.is_sfpu and st.sfpu is not None and tt.needs_sfp_nop(st.sfpu, c): out.extend(tx(tt.SFPNOP()))
      ran(c)
      out.append(x)
    else: out.append(x)
  return out

# ***** MOP and REPLAY *****

class Replay:
  """The thread's 32 slots. A body gets its own for the whole kernel, or runs from the RISC's loop"""
  def __init__(self, reserved:int): self.size, self.at, self.held = tt.REPLAY_LEN - reserved, 0, dict[tuple[int, ...], int]()
  def place(self, ws:tuple[tt.Tensix, ...]) -> int|None:
    key = tuple(map(int, ws))
    if key in self.held: return self.held[key]
    if self.at + len(key) > self.size: return None
    self.held[key], self.at = self.at, self.at + len(key)
    return self.held[key]

def fixed(b:list) -> list[tt.Tensix]:
  """The words of b if it's only Tensix words without operands, else none"""
  ws = [c for u in b if not isinstance(u, Nest) and isinstance(c:=code(u), tt.Tensix) and not u.src_without_body]
  return ws if len(ws) == len(b) else []

def form_mops(b:list, rep:Replay, risc:int, name:str|None=None) -> list:
  mops:dict[Nest, tuple[tuple[int, ...], int]] = {}  # the template of a loop, and how many words after the loop it takes in
  def match(b:list):
    for i,x in enumerate(b):
      if not isinstance(x, Nest): continue
      ws, bound = fixed(x.body), x.head.src[0] if x.head.dtype is not dtypes.void and x.head.src else None
      n = int(bound.vmin) if bound is not None and bound.vmin == bound.vmax else 0
      # a last time around right after the loop may end in another word of the same kind
      tail = fixed(b[i+1:i+1+len(ws)])
      last = tail[-1] if n and ws and len(tail) == len(ws) and tail[:-1] == ws[:-1] and tail[-1].op is ws[-1].op else None
      if last is not None: n += 1
      if n > 1 and len(ws)*n >= 4 and not any(w.op in tt.BAD_MOP_OPS for w in ws):
        t = None
        if n <= tt.MOP_MAX:
          if len(ws) == 1: t = tt.mop_cfg_t1(1, n, ws[0], l0_last=last)
          elif len(ws) == 2 and last is None: t = tt.mop_cfg_t1(1, n, ws[0], loop1=ws[1])
          elif (at:=rep.place(tuple(ws[:-1]))) is not None:
            t = tt.mop_cfg_t1(n, 1, ws[-1], start=tt.replay_exec(len(ws)-1, at), l0_last=last)
        if t is not None:
          mops[x] = (t, 0 if last is None else len(ws))
          continue
        if debug_enabled("warn", name): print(f"TT: {name or 'kernel'} RISC {risc} runs a loop of {n} x {len(ws)} words without a MOP")
      match(x.body)
  match(b)
  loaded:tuple[int, ...]|None = None
  mopped = False  # a MOP may be expanding
  def templates(b:list) -> set[tuple[int, ...]]:
    return {t for x in b if isinstance(x, Nest) for t in ([mops[x][0]] if x in mops else templates(x.body))}
  def is_mop(u:UOp) -> bool: return isinstance(c:=code(u), tt.Tensix) and c.op is O.MOP
  def load(ts:set[tuple[int, ...]]) -> list[UOp]:
    """In front of what needs only one template. With more, which one is loaded at the top of a loop is unknown"""
    nonlocal loaded
    if not ts or ts == {loaded}: return []
    loaded = next(iter(ts)) if len(ts) == 1 else None
    if loaded is None: return []
    return [*(drained(8) if mopped else []), *(mem_st(cfg.MOP_CFG + 4*i, w - (1 << 32 if w >> 31 else 0)) for i,w in enumerate(loaded)), FENCE]
  def form(b:list) -> list:
    nonlocal mopped, loaded
    out, skip = list[Any](), 0
    for x in b:
      if skip: skip -= 1
      elif isinstance(x, Nest):
        out += load(ts:=templates([x]))
        mopped |= bool(ts) or any(is_mop(u) for u in flatten(x.body))
        if x in mops:
          out += tx(tt.MOP(template=1))
          skip = mops[x][1]
        else:
          was = loaded
          out.append(Nest(x.head, form(x.body), x.tail))
          if may_skip(x) and loaded != was: loaded = None  # which one is depends on whether it ran
      else:
        mopped |= is_mop(x)
        out.append(x)
    return out
  return [*load(templates(b)), *form(b)]

def encode(stream:list[UOp]) -> list[UOp]:
  out:list[UOp] = []
  run:list[int] = []
  nop = rv32._i(0x13, 0)
  def flush():
    if run: out.append(inline_words(tuple(run)))
    run.clear()
  for u in stream:
    c = code(u)
    if isinstance(c, Record):
      # The RISC fuses adjacent inline words into one push, and a fused push here corrupts the sync unit's count of in-flight
      # instructions: the thread may never go idle again (PushTensixInstruction.md). So a RISC NOP goes around each word
      run.append(nop)
      for w in tt.replay_record([cast(tt.Tensix, tt.decode(x)) for x in c.words], c.at): run.extend((tt.inline(int(w)), nop))
    elif isinstance(c, tt.Tensix):
      if (a:=u.src_without_body):
        flush()
        out.append(push_word(a[0] | UOp.const(int(c) - (1 << 32 if int(c) >> 31 else 0), dtypes.int)))
      else: run.append(tt.inline(int(c)))
    else:
      flush()
      out.append(u)
  flush()
  return out

def lower_trisc(stream:list[UOp], risc:int, reserved:int=0, show:Callable[[str, list[UOp]], None]=lambda *_: None,
                *, trace:bool=False, name:str|None=None) -> list[UOp]:
  # the whole kernel is a loop of one: what never changes is set once, at its start
  root = hoist([Nest(once:=UOp.range(1, -1, dtype=dtypes.int), parse(stream), UOp(Ops.NOOP).end(once))])
  tree, rep = [*root[:-1], *root[-1].body], Replay(reserved)
  if trace: show("hoist configs", flatten(tree))
  tree = finish(tree, State(cfg.ConfigState()))
  if trace: show("config writes and stalls", flatten(tree))
  body = flatten(form_mops(tree, rep, risc, name))
  if trace: show("form MOP and REPLAY", body)
  ret = [*(UOp.ins(Record(at, ws), (), dtypes.void) for ws,at in rep.held.items()), *body]
  show("machine", ret)
  return encode(ret)
