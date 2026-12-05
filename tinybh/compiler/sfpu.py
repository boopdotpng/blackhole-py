"""TRISC1 SFPU codegen: fuses contiguous vector runs into 32-lane footprint loops with liveness LReg alloc & NOP insertion."""
from __future__ import annotations
import struct
from .. import fw
from ..dtype import dtypes
from . import mops, isa, sfpu_lat
from .rv import RvAsm, T0, T1, T2, ZERO
from .alloc import Layout

L0, L1, L2, L3, L4, L5, L6, L7 = range(8)
L_ZERO, L_ONE, L_NEG1, L_C0, L_C1, L_C2 = (
  isa.LReg.ZERO, isa.LReg.ONE, isa.LReg.NEG_ONE, isa.LReg.CONFIG0, isa.LReg.CONFIG1, isa.LReg.CONFIG2,
)

FUSABLE_SFPU = (mops.VImm, mops.VUnary, mops.VBin, mops.VSel)

def _op_sval(op) -> mops.SVal | None:
  if isinstance(op, mops.VImm) and isinstance(op.val, mops.SVal): return op.val
  if isinstance(op, mops.VBin) and isinstance(op.b, mops.SVal): return op.b
  return None

def _emit_sval_to_c2(a: RvAsm, sval: mops.SVal, known: dict | None):
  _clobber(known, 1 << L0)
  rs = a.reg(sval, T0)
  a.emit(isa.srli(rd=T0, rs1=rs, shamt=16))
  a.emit(isa.or_(rd=T0, rs1=T0, rs2=a.const(int(isa.SFPLOADI(lreg=L0, mode=isa.LoadImm.UPPER, imm=0)), T1)))
  a.sw_abs(fw.INSTRN_BUF, T0, T2)
  rs = a.reg(sval, T0)
  a.emit(isa.slli(rd=T0, rs1=rs, shamt=16)); a.emit(isa.srli(rd=T0, rs1=T0, shamt=16))
  a.emit(isa.or_(rd=T0, rs1=T0, rs2=a.const(int(isa.SFPLOADI(lreg=L0, mode=isa.LoadImm.LOWER, imm=0)), T1)))
  a.sw_abs(fw.INSTRN_BUF, T0, T2)
  a.tt(isa.SFPCONFIG(imm=0, target=L_C2, mode=0))

def _f32_bits(v: float | int) -> int:
  return struct.unpack("<I", struct.pack("<f", float(v)))[0]

# Read-only LReg[9] = 0 and LReg[10] = 1.0 (LReg.md); LReg[11] = -1.0, set by the worker firmware on every launch
_CONST_LREG = {0x00000000: L_ZERO, 0x3F800000: L_ONE, 0xBF800000: L_NEG1}

def _const_lreg(val: float | int, is_int: bool = False) -> int | None:
  return _CONST_LREG.get((int(val) & 0xFFFFFFFF) if is_int else _f32_bits(val))

def _li_f32(out: list[int], rd: int, val: float | int, is_int: bool = False):
  bits = (int(val) & 0xFFFFFFFF) if is_int else _f32_bits(val)
  if is_int and bits <= 0xFFFF:
    out.append(int(isa.SFPLOADI(lreg=rd, mode=isa.LoadImm.USHORT, imm=bits)))
  elif not is_int and (bits & 0xFFFF) == 0:
    out.append(int(isa.SFPLOADI(lreg=rd, mode=isa.LoadImm.FLOATB, imm=bits >> 16)))
  else:
    out.append(int(isa.SFPLOADI(lreg=rd, mode=isa.LoadImm.UPPER, imm=bits >> 16)))
    out.append(int(isa.SFPLOADI(lreg=rd, mode=isa.LoadImm.LOWER, imm=bits & 0xFFFF)))

def _config_f32(a: RvAsm, target: int, val: float):
  w: list[int] = []
  _li_f32(w, L0, val)
  w.append(int(isa.SFPCONFIG(imm=0, target=target, mode=0)))
  for ins in sfpu_lat.fix_sfpu_hazards(w): a.tt(ins)

def _emit_recip(w: list[int], x: int, t0: int, t1: int, t2: int):
  w.append(int(isa.SFPARECIP(src=x, dest=t0)))
  w.append(int(isa.SFPMAD(a=x, b=t0, c=L_ONE, dest=t1, mode=1)))
  w.append(int(isa.SFPMAD(a=t1, b=t1, c=t1, dest=t2)))
  w.append(int(isa.SFPMAD(a=t2, b=t1, c=t1, dest=t2)))
  w.append(int(isa.SFPSWAP(src=L_ONE, dest=t2, mode=1)))
  w.append(int(isa.SFPMAD(a=t2, b=t0, c=t0, dest=x)))

def _emit_rsqrt(w: list[int], x: int, v: int, y: int, t: int, c1: int, c2: int, half: int):
  w.append(int(isa.SFPMOV(src=x, dest=v)))
  w.append(int(isa.SFPMOV(src=v, dest=y)))
  w.append(int(isa.SFPSHFT(imm=(-1) & 0xFFF, src=y, dest=y, mode=5)))
  _li_f32(w, t, 0x5F1110A0, is_int=True)
  w.append(int(isa.SFPIADD(src=t, dest=y, mode=6)))  # y = 0x5F1110A0 - (x >> 1)
  w.append(int(isa.SFPMUL(a=v, b=y, c=L_ZERO, dest=t)))
  w.append(int(isa.SFPMUL(a=y, b=t, c=L_ZERO, dest=t, mode=1)))
  _li_f32(w, c1, 2.2825186); _li_f32(w, c2, 2.2533049)
  w.append(int(isa.SFPADD(a=L_ONE, b=c2, c=t, dest=x)))   # x is dead between the first MOV and the last MAD
  w.append(int(isa.SFPMAD(a=t, b=x, c=c1, dest=t)))
  w.append(int(isa.SFPMUL(a=y, b=t, c=L_ZERO, dest=y)))
  w.append(int(isa.SFPMUL(a=v, b=y, c=L_ZERO, dest=t)))
  w.append(int(isa.SFPMUL(a=y, b=t, c=L_ZERO, dest=t, mode=1)))
  w.append(int(isa.SFPADD(a=L_ONE, b=L_ONE, c=t, dest=t)))
  _li_f32(w, half, 0.5)
  w.append(int(isa.SFPMUL(a=y, b=half, c=L_ZERO, dest=v)))   # v is dead after its last use above
  w.append(int(isa.SFPMAD(a=t, b=v, c=y, dest=x)))

_EXP_A = (8.261738240896859e-08, 3.4287990201185546e-15, 8.850191950872462e-23, 2.7115176572861316e-30)

def _emit_exp(w: list[int], x: int, t0: int, t1: int, t2: int, c4: int, c5: int, c6: int, c7: int):
  # c4..c7 only hold constants, so a footprint loop loads them once (_hoist_consts)
  _li_f32(w, c4, 127.0); _li_f32(w, c5, _EXP_A[2]); _li_f32(w, c6, _EXP_A[1]); _li_f32(w, c7, _EXP_A[0])
  w.append(int(isa.SFPMAD(a=x, b=L_C0, c=c4, dest=t2)))
  _li_f32(w, t0, 255.0)
  w.append(int(isa.SFPSWAP(src=t0, dest=t2, mode=1)))
  w.append(int(isa.SFPEXEXP(src=t2, dest=t0)))
  w.append(int(isa.SFPEXMAN(src=t2, dest=x, mode=0)))
  w.append(int(isa.SFPSHFT(src=t0, dest=x, mode=0)))
  w.append(int(isa.SFPEXMAN(src=x, dest=t0, mode=1)))
  w.append(int(isa.SFPCAST(src=t0, dest=t0)))
  w.append(int(isa.SFPMAD(a=t0, b=L_C1, c=c5, dest=t1)))
  w.append(int(isa.SFPMAD(a=t1, b=t0, c=c6, dest=t1)))
  w.append(int(isa.SFPMAD(a=t1, b=t0, c=c7, dest=t1)))
  w.append(int(isa.SFPMAD(a=t1, b=t0, c=L_ONE, dest=t0)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=t2, mode=0)))
  w.append(int(isa.SFPMOV(src=L_ZERO, dest=x)))
  w.append(int(isa.SFPENCC(imm=0, mode=2)))
  w.append(int(isa.SFPSETEXP(src=t0, dest=x, mode=2)))

def _fold_loadmacro(words: list[int], start_tmpl: int = 0) -> tuple[list[int], dict[int, int], dict[int, int], int, int]:
  out: list[int] = []
  tmpls: dict[int, int] = {}
  macros: dict[int, int] = {}
  uses_load, max_delay, slot = 0, 0, 0
  i, n = 0, len(words)
  while i < n:
    d0 = isa.decode(words[i])
    d1 = isa.decode(words[i + 1]) if i + 1 < n else None
    folded = False
    if (isinstance(d0, isa.SfpuMem) and d0.op is isa.TensixOp.SFPLOAD and d0.lreg < 4 and (d0.addr & 1) == 0
        and isinstance(d1, isa.SfpuMad) and d1.op in (isa.TensixOp.SFPADD, isa.TensixOp.SFPMUL, isa.TensixOp.SFPMAD)
        and d1.dest == d0.lreg and d1.mode == 0 and slot < 4):
      x, va, vb, vc = int(d0.lreg), int(d1.a), int(d1.b), int(d1.c)
      if d1.op is isa.TensixOp.SFPMUL and va == x and vb != x: va, vb = vb, va
      if va != x and (vb == x) != (vc == x):
        d2 = isa.decode(words[i + 2]) if i + 2 < n else None
        has_st = (isinstance(d2, isa.SfpuMem) and d2.op is isa.TensixOp.SFPSTORE
                  and d2.lreg == x and d2.addr == d0.addr and d2.format == d0.format)
        prev = sfpu_lat.sfpu_decode(words[i - 1]) if i > 0 else None
        other_mask = (1 << va) | (1 << (vc if vb == x else vb))
        prev_haz = prev is not None and prev.lat == 2 and bool(prev.writes & other_mask)
        x_in_vb = int(vb == x)
        tw = int(type(d1)(d1.op, a=va, b=0 if x_in_vb else vb, c=0 if not x_in_vb else vc, dest=0, mode=0))
        if has_st and not prev_haz and (tw in tmpls or start_tmpl + len(tmpls) < 4):
          tidx = tmpls.setdefault(tw, start_tmpl + len(tmpls))
          mad_byte = (4 + tidx) | (1 << 6) | (x_in_vb << 7)
          seq = (mad_byte << 8) | ((3 | (2 << 3) | (1 << 6)) << 24)
          uses_load |= 1 << slot
          max_delay = max(max_delay, 2)
          macros[slot] = seq
          out.append(int(isa.SFPLOADMACRO(lreg=(slot << 2) | x, format=d0.format, addr_mod=0, addr=d0.addr)))
          slot += 1
          i += 3
          folded = True
    if not folded:
      out.append(words[i]); i += 1
  return out, {tidx: tw for tw, tidx in tmpls.items()}, macros, uses_load, max_delay

def _macro_setup(tmpls: dict[int, int], macros: dict[int, int], uses_load: int, known: dict | None) -> list[int]:
  """LoadMacro config words for a fused loop, skipping the parts `known` (StateTracker.misc) says are already set."""
  if not macros: return []
  known = {} if known is None else known
  setup: list[int] = []
  for tidx, tw in tmpls.items():   # an instruction with VD = 12 + i writes InstructionTemplate[i] (backdoor load)
    if known.get(("sfpm_t", tidx)) != tw: setup.append(tw | ((12 + tidx) << 4)); known[("sfpm_t", tidx)] = tw
  for slot, seq in macros.items():
    if known.get(("sfpm_s", slot)) == seq: continue
    known[("sfpm_s", slot)] = seq
    if seq >> 16:
      setup += [int(isa.SFPLOADI(lreg=0, mode=isa.LoadImm.UPPER, imm=seq >> 16)),
                int(isa.SFPLOADI(lreg=0, mode=isa.LoadImm.LOWER, imm=seq & 0xFFFF)),
                int(isa.SFPCONFIG(imm=0, target=4 + slot, mode=0))]
    else: setup.append(int(isa.SFPCONFIG(imm=seq, target=4 + slot, mode=1)))
  if known.get("sfpm_misc") != uses_load:
    known["sfpm_misc"] = uses_load
    setup.append(int(isa.SFPCONFIG(imm=uses_load << 4, target=8, mode=1)))
  if setup: setup.append(int(isa.SFPNOP()))   # SFPLOADMACRO.md: SFPNOP after an SFPCONFIG of LoadMacroConfig
  return setup

_LOADI, _ENCC = int(isa.TensixOp.SFPLOADI), int(isa.TensixOp.SFPENCC)

def _hoist_consts(words: list[int]) -> tuple[dict[int, tuple[int, ...]], list[int]]:
  """Split a repeated SFPU body into ({lreg: load words}, body): constant loads (SFPLOADI, or an UPPER+LOWER pair) into
  an LReg the body never writes otherwise, never reads before the load, and always loads with the same value can run
  once in front of the loop. Loads under a lane predicate stay put (they only write the enabled lanes)."""
  loads: dict[int, tuple[int, ...]] = {}
  keep, pinned, pred, i = [], 0, False, 0
  while i < len(words):
    w = words[i]
    d = sfpu_lat.sfpu_decode(w)
    if d is None or d.op in ("SFPPUSHC", "SFPPOPC", "SFPCOMPC", "SFPLOADMACRO"): return {}, words
    if w >> 24 == _ENCC:   # mode=2 (EI) sets UseLaneFlagsForLaneEnable from imm bit 0; other modes: give up
      if w & 15 != 2: return {}, words
      pred = bool(w >> 12 & 1)
    if w >> 24 == _LOADI and not pred:
      reg, mode = w >> 20 & 15, w >> 16 & 15
      nxt = words[i + 1] if i + 1 < len(words) else 0
      if mode == isa.LoadImm.UPPER and nxt >> 24 == _LOADI and (nxt >> 20 & 15) == reg and (nxt >> 16 & 15) == isa.LoadImm.LOWER:
        grp = (w, nxt)
      elif mode in (isa.LoadImm.UPPER, isa.LoadImm.LOWER): grp = ()
      else: grp = (w,)
      if grp and not pinned >> reg & 1 and loads.get(reg, grp) == grp:
        loads[reg] = grp; keep.append((reg, grp)); i += len(grp); continue
    pinned |= (d.reads & ~sum(1 << r for r in loads)) | d.writes
    keep.append((None, (w,))); i += 1
  ok = {r: g for r, g in loads.items() if not pinned >> r & 1}
  return ok, [x for r, grp in keep if r not in ok for x in grp]

def _writes(words: list[int]) -> int:
  m = 0
  for w in words:
    d = sfpu_lat.sfpu_decode(w)
    m |= 0xFF if d is None else d.writes
  return m & 0xFF

def _load_consts(loads: dict[int, tuple[int, ...]], known: dict | None) -> list[int]:
  """The hoisted loads, minus those whose LReg `known` says already holds the value; records the new contents."""
  out = [x for r, g in sorted(loads.items()) if known is None or known.get(("lreg", r)) != g for x in g]
  if known is not None:
    for r, g in loads.items(): known[("lreg", r)] = g
  return out

def _clobber(known: dict | None, mask: int = 0xFF):
  if known is None: return
  for r in range(8):
    if mask >> r & 1: known.pop(("lreg", r), None)

def _emit_footprint_loop(a: RvAsm, words: list[int], n_faces: int, *, start_tmpl: int = 0, rows: int = 32,
                         known: dict | None = None):
  loads, words = _hoist_consts(words)
  folded, tmpls, macros, uses_load, max_delay = _fold_loadmacro(words, start_tmpl)
  try:
    body = sfpu_lat.fix_sfpu_hazards(folded, macros=macros or None, is_loop=True)
  except sfpu_lat.SfpuError:
    tmpls, macros, max_delay = {}, {}, 0
    body = sfpu_lat.fix_sfpu_hazards(words, is_loop=True)
  setup = _macro_setup(tmpls, macros, uses_load, known)
  _clobber(known, _writes(setup) | _writes(words))   # the setup goes through L0, so constants load after it
  setup += _load_consts(loads, known)
  if setup:
    for w in sfpu_lat.fix_sfpu_hazards(setup): a.tt(w)
  n_fp = rows if n_faces == 8 else 4 * n_faces
  face_gap = 16 - rows if n_faces == 8 and rows < 16 else 0
  a.tt(isa.SETRWC(mask=0xF))
  if len(body) <= 31:
    a.tt(isa.REPLAY(start=0, length=len(body) + 1, execute=0, record=1))
    for w in body: a.tt(w)
    a.tt(isa.INCRWC(dst=2))
    if face_gap:
      # Skip the unused rows between the two horizontal faces.
      replay = isa.REPLAY(start=0, length=len(body) + 1, execute=0, record=0)
      for _ in range(rows // 2): a.tt(replay)
      a.tt(isa.INCRWC(dst=face_gap))
      for _ in range(rows // 2): a.tt(replay)
    else:
      a.li(T0, n_fp)
      l_top = a.new_label("sfp")
      a.label(l_top)
      a.tt(isa.REPLAY(start=0, length=len(body) + 1, execute=0, record=0))
      a.emit(isa.addi(rd=T0, rs1=T0, imm=-1))
      a.branch(isa.bne, T0, ZERO, l_top)
  else:
    a.li(T0, n_fp)
    l_top = a.new_label("sfp")
    a.label(l_top)
    for w in body: a.tt(w)
    a.tt(isa.STALLWAIT(stall=isa.Stall.MATH, wait=isa.Wait.SFPU))
    a.tt(isa.INCRWC(dst=2))
    a.emit(isa.addi(rd=T0, rs1=T0, imm=-1))
    if face_gap:
      skip = a.new_label("same_face")
      a.li(T1, rows // 2)
      a.branch(isa.bne, T0, T1, skip)
      a.tt(isa.INCRWC(dst=face_gap))
      a.label(skip)
    a.branch(isa.bne, T0, ZERO, l_top)
  if macros:
    for _ in range(4 + max_delay): a.tt(isa.SFPNOP())
  a.tt(isa.STALLWAIT(stall=isa.Stall.MATH | isa.Stall.SYNC, wait=isa.Wait.SFPU))
  a.tt(isa.SETRWC(mask=0xF))

class SfpuEmitter:
  """Lowers contiguous runs of FUSABLE_SFPU ops, row reductions and expands into TRISC1 SFPU streams."""
  def __init__(self, layout: Layout, rows: int = 32, st=None):
    self.rows, self.layout, self.st = rows, layout, st   # st: TRISC1's StateTracker (its misc follows control flow)
    self.rem_reads: dict[str, int] = dict(layout.dst_reads)
    self.exp_cfg_ready = False

  def _known(self) -> dict | None: return None if self.st is None else self.st.misc

  def init_exp(self, a: RvAsm):
    _clobber(self._known(), 1 << L0)
    _config_f32(a, L_C0, 1.4426950216293335)
    _config_f32(a, L_C1, _EXP_A[3])
    self.exp_cfg_ready = True

  def _consume(self, *bufs: mops.DstBuf) -> list[str]:
    dead: list[str] = []
    for d in bufs:
      r = self.rem_reads.get(d.name, 1) - 1
      self.rem_reads[d.name] = r
      if r == 0: dead.append(d.name)
    return dead

  def emit_run(self, a: RvAsm, run: list):
    n_faces = run[0].n
    svals = {sv.id: sv for op in run if (sv := _op_sval(op)) is not None}
    assert len(svals) <= 1, "at most one runtime SVal per fused SFPU run"
    has_sval = bool(svals)
    if has_sval:
      _emit_sval_to_c2(a, next(iter(svals.values())), self._known())

    w: list[int] = []
    cache: dict[str, int] = {}   # dst_buf.name -> lreg (0..7)
    dirty: set[str] = set()
    buf_obj: dict[str, mops.DstBuf] = {}
    lru: list[str] = []

    def dst_row(d: mops.DstBuf) -> int: return self.layout.dst_base[d.name] * 8
    def fmt_of(d: mops.DstBuf) -> int: return int(isa.SfpuFormat.INT32 if d.fmt is dtypes.i32 else isa.SfpuFormat.FP32)

    def drop_dead(names: list[str], keep: str | None = None) -> int | None:
      freed = None
      for nm in names:
        if nm == keep: continue
        if (r := cache.pop(nm, None)) is not None and freed is None: freed = r
        if nm in lru: lru.remove(nm)
        dirty.discard(nm)
      return freed

    def flush_one(name: str):
      r = cache.pop(name)
      if name in lru: lru.remove(name)
      if name in dirty:
        dirty.discard(name)
        if self.rem_reads.get(name, 1) > 0:
          d = buf_obj[name]
          w.append(int(isa.SFPSTORE(lreg=r, format=fmt_of(d), addr=dst_row(d))))

    def flush_all():
      for name in list(cache): flush_one(name)

    def bind_reg(d: mops.DstBuf, r: int) -> int:
      buf_obj[d.name] = d
      if d.name in cache:
        if cache[d.name] == r:
          lru.remove(d.name); lru.append(d.name)
          return r
        flush_one(d.name)
      cache[d.name] = r; lru.append(d.name)
      return r

    def ensure_reg(d: mops.DstBuf, load: bool, forbid: frozenset[int] | set[int] = frozenset()) -> int:
      buf_obj[d.name] = d
      if d.name in cache and cache[d.name] not in forbid:
        lru.remove(d.name); lru.append(d.name)
        return cache[d.name]
      if d.name in cache: flush_one(d.name)
      used = set(cache.values()) | set(forbid)
      free = [r for r in range(8) if r not in used]
      if not free:
        victim = next(nm for nm in lru if cache[nm] not in forbid)
        flush_one(victim)
        free = [r for r in range(8) if r not in set(cache.values()) | set(forbid)]
      r = free[0]
      cache[d.name] = r; lru.append(d.name)
      if load: w.append(int(isa.SFPLOAD(lreg=r, format=fmt_of(d), addr=dst_row(d))))
      return r

    def temp_reg(forbid: set[int]) -> int:
      used = set(cache.values()) | set(forbid)
      free = [r for r in range(8) if r not in used]
      if not free:
        victim = next(nm for nm in lru if cache[nm] not in forbid)
        flush_one(victim)
        free = [r for r in range(8) if r not in set(cache.values()) | set(forbid)]
      return free[0]

    for op in run:
      if isinstance(op, mops.VImm):
        rd = ensure_reg(op.dst, load=False)
        if isinstance(op.val, mops.SVal): w.append(int(isa.SFPMOV(src=L_C2, dest=rd)))
        else: _li_f32(w, rd, op.val, is_int=(op.fmt is not dtypes.fp32))
        dirty.add(op.dst.name)
      elif isinstance(op, mops.VUnary):
        dead = self._consume(op.src)
        if op.op in (mops.VecUnary.EXP, mops.VecUnary.RSQRT, mops.VecUnary.RCP, mops.VecUnary.SQRT):
          src_reg = cache.get(op.src.name)
          if src_reg is not None and (op.dst.name == op.src.name or op.src.name in dead): dirty.discard(op.src.name)
          elif src_reg is not None and op.src.name in dirty:
            # The source leaves the cache below (moved into L0 and clobbered); write it back if it is read again later.
            dirty.discard(op.src.name)
            if self.rem_reads.get(op.src.name, 1) > 0:
              w.append(int(isa.SFPSTORE(lreg=src_reg, format=fmt_of(op.src), addr=dst_row(op.src))))
          if src_reg is not None and src_reg != L0:
            if L0 in cache.values():
              l0_name = next(nm for nm, r in cache.items() if r == L0)
              flush_one(l0_name)
            w.append(int(isa.SFPMOV(src=src_reg, dest=L0)))
            cache.pop(op.src.name, None)
            if op.src.name in lru: lru.remove(op.src.name)
          elif src_reg == L0:
            cache.pop(op.src.name, None)
            if op.src.name in lru: lru.remove(op.src.name)
          flush_all()
          buf_obj[op.dst.name] = op.dst
          if src_reg is None:
            w.append(int(isa.SFPLOAD(lreg=L0, format=fmt_of(op.src), addr=dst_row(op.src))))
          if op.op is mops.VecUnary.RCP: _emit_recip(w, L0, L1, L2, L3)
          elif op.op is mops.VecUnary.EXP: _emit_exp(w, L0, L1, L2, L3, L4, L5, L6, L7)
          elif op.op is mops.VecUnary.RSQRT: _emit_rsqrt(w, L0, L6, L1, L2, L3, L4, L5)
          elif op.op is mops.VecUnary.SQRT:
            w.append(int(isa.SFPMOV(src=L0, dest=L7)))
            _emit_rsqrt(w, L0, L6, L1, L2, L3, L4, L5)
            w.append(int(isa.SFPMUL(a=L0, b=L7, c=L_ZERO, dest=L0)))
          cache[op.dst.name] = L0; lru.append(op.dst.name); dirty.add(op.dst.name)
        else:
          rs = ensure_reg(op.src, load=True)
          freed = drop_dead(dead, keep=op.dst.name)
          if op.dst.name == op.src.name: rd = rs
          elif freed is not None: rd = bind_reg(op.dst, freed)
          else: rd = ensure_reg(op.dst, load=False, forbid={rs})
          if op.op is mops.VecUnary.NEG: w.append(int(isa.SFPMUL(a=rs, b=L_NEG1, c=L_ZERO, dest=rd)))
          elif op.op is mops.VecUnary.NOT: w.append(int(isa.SFPNOT(src=rs, dest=rd)))
          elif op.op is mops.VecUnary.RND_BF16: w.append(int(isa.SFP_STOCH_RND(src=rs, dest=rd, mode=1)))
          else: raise ValueError(f"unknown VUnary op {op.op}")
          dirty.add(op.dst.name)
      elif isinstance(op, mops.VBin):
        if isinstance(op.b, mops.DstBuf):
          if op.a.name == op.b.name:
            ra = rb = ensure_reg(op.a, load=True)
          else:
            rb = ensure_reg(op.b, load=True)
            ra = ensure_reg(op.a, load=True, forbid={rb})
          dead = self._consume(op.a, op.b)
        elif isinstance(op.b, (int, float)):
          is_int = op.a.fmt is dtypes.i32
          if (rb := _const_lreg(op.b, is_int)) is None:
            forbid_a = {cache[op.a.name]} if op.a.name in cache else set()
            rb = temp_reg(forbid_a); _li_f32(w, rb, op.b, is_int=is_int)
          ra = ensure_reg(op.a, load=True, forbid={rb})
          dead = self._consume(op.a)
        else:
          rb = L_C2
          ra = ensure_reg(op.a, load=True)
          dead = self._consume(op.a)
        freed = drop_dead(dead, keep=op.dst.name)
        if op.dst.name == op.a.name: rd = ra
        elif freed is not None: rd = bind_reg(op.dst, freed)
        else: rd = ensure_reg(op.dst, load=False, forbid={ra, rb})
        if op.op is mops.VecBin.ADD: w.append(int(isa.SFPADD(a=L_ONE, b=ra, c=rb, dest=rd)))
        elif op.op is mops.VecBin.SUB: w.append(int(isa.SFPMAD(a=L_ONE, b=ra, c=rb, dest=rd, mode=2)))
        elif op.op is mops.VecBin.MUL: w.append(int(isa.SFPMUL(a=ra, b=rb, c=L_ZERO, dest=rd)))
        elif op.op in (mops.VecBin.MIN, mops.VecBin.MAX):
          t = temp_reg({ra, rb, rd})
          w.append(int(isa.SFPMOV(src=rb, dest=t)))   # copy b first: rd may reuse b's register when b dies here
          w.append(int(isa.SFPMOV(src=ra, dest=rd)))
          w.append(int(isa.SFPSWAP(src=t, dest=rd, mode=1)))
          if op.op is mops.VecBin.MAX: w.append(int(isa.SFPMOV(src=t, dest=rd)))
        elif op.op is mops.VecBin.AND: w.append(int(isa.SFPAND(imm=ra, src=rb, dest=rd, mode=1)))
        elif op.op is mops.VecBin.OR: w.append(int(isa.SFPOR(imm=ra, src=rb, dest=rd, mode=1)))
        elif op.op is mops.VecBin.IADD:
          if rd != ra: w.append(int(isa.SFPMOV(src=ra, dest=rd)))
          w.append(int(isa.SFPIADD(src=rb, dest=rd, mode=4)))
        elif op.op is mops.VecBin.ISUB:
          # SFPIADD(mode=6) computes dest = src - dest, so to compute ra - rb into rd:
          t = temp_reg({ra, rb, rd})
          w.append(int(isa.SFPMOV(src=rb, dest=t)))
          w.append(int(isa.SFPIADD(src=ra, dest=t, mode=6)))
          w.append(int(isa.SFPMOV(src=t, dest=rd)))
        else: raise ValueError(f"unknown VBin op {op.op}")
        dirty.add(op.dst.name)
      elif isinstance(op, mops.VSel):
        flush_all()
        self._consume(*(x for x in (op.lhs, op.rhs, op.t, op.f) if isinstance(x, mops.DstBuf)))
        buf_obj[op.dst.name] = op.dst
        w.append(int(isa.SFPLOAD(lreg=L0, format=fmt_of(op.lhs), addr=dst_row(op.lhs))))
        rhs = L1
        if isinstance(op.rhs, mops.DstBuf): w.append(int(isa.SFPLOAD(lreg=L1, format=fmt_of(op.rhs), addr=dst_row(op.rhs))))
        elif (rhs := _const_lreg(op.rhs)) is None: rhs = L1; _li_f32(w, L1, op.rhs)
        w.append(int(isa.SFPMAD(a=L_ONE, b=L0, c=rhs, dest=L0, mode=2)))
        t = L2
        if isinstance(op.t, mops.DstBuf): w.append(int(isa.SFPLOAD(lreg=L2, format=fmt_of(op.t), addr=dst_row(op.t))))
        elif (t := _const_lreg(op.t)) is None: t = L2; _li_f32(w, L2, op.t)
        if isinstance(op.f, mops.DstBuf): w.append(int(isa.SFPLOAD(lreg=L3, format=fmt_of(op.f), addr=dst_row(op.f))))
        else: _li_f32(w, L3, op.f)
        cmp_mode = {mops.Cmp.LT: 0, mops.Cmp.NE: 2, mops.Cmp.GE: 4, mops.Cmp.EQ: 6}.get(op.cmp)
        if cmp_mode is None:
          w.append(int(isa.SFPMUL(a=L0, b=L_NEG1, c=L_ZERO, dest=L0)))
          cmp_mode = 0 if op.cmp is mops.Cmp.GT else 4
        w.append(int(isa.SFPENCC(imm=1, mode=2)))
        w.append(int(isa.SFPSETCC(src=L0, mode=cmp_mode)))
        w.append(int(isa.SFPMOV(src=t, dest=L3)))
        w.append(int(isa.SFPENCC(imm=0, mode=2)))
        cache[op.dst.name] = L3; lru.append(op.dst.name); dirty.add(op.dst.name)

    flush_all()
    start_tmpl = 4 if has_sval else (2 if self.exp_cfg_ready else 0)
    _emit_footprint_loop(a, w, n_faces, start_tmpl=start_tmpl, rows=self.rows, known=self._known())

  def _emit_words(self, a: RvAsm, w: list[int]):
    """One straight-line SFPU block at absolute Dst rows (RWC zeroed), drained before the next math op."""
    a.tt(isa.SETRWC(mask=0xF))
    for ins in sfpu_lat.fix_sfpu_hazards(w): a.tt(ins)
    a.tt(isa.STALLWAIT(stall=isa.Stall.MATH | isa.Stall.SYNC, wait=isa.Wait.SFPU))

  def emit_row_reduce(self, a: RvAsm, op: mops.VRowReduce):
    """n 8x16 faces -> one face holding each row's sum (or max) over all n*16 columns, in every column.
    SFPLOAD at row g (+2) takes the even (odd) columns of rows g..g+3 as 4 rows x 8 lanes."""
    _clobber(self._known())
    self._consume(op.src)
    srow, drow = self.layout.dst_base[op.src.name] * 8, self.layout.dst_base[op.dst.name] * 8
    def combine(d: int, r: int, out: list[int]):
      if op.op is mops.Reduce.ADD: out.append(int(isa.SFPADD(a=L_ONE, b=d, c=r, dest=d)))
      else: out.append(int(isa.SFPSWAP(src=d, dest=r, mode=1)))
    ld = lambda r, row: int(isa.SFPLOAD(lreg=r, format=isa.SfpuFormat.FP32, addr=row))
    w: list[int] = []
    for g in (0, 4):
      w += [ld(L0, srow + g), ld(L1, srow + g + 2)]
      for f in range(1, op.n):
        w.append(ld(L2, srow + 8 * f + g)); combine(L0, L2, w)
        w.append(ld(L3, srow + 8 * f + g + 2)); combine(L1, L3, w)
      combine(L0, L1, w)
      for shift in (4, 2, 1):   # across the 8 lanes of each row
        w.append(int(isa.SFPSHFT2(src=L0, dest=L1, mode=3)))
        for _ in range(1, shift): w.append(int(isa.SFPSHFT2(src=L1, dest=L1, mode=3)))
        combine(L0, L1, w)
      w += [int(isa.SFPSTORE(lreg=L0, format=isa.SfpuFormat.FP32, addr=drow + g)),
            int(isa.SFPSTORE(lreg=L0, format=isa.SfpuFormat.FP32, addr=drow + g + 2))]
    self._emit_words(a, w)

  def emit_expand(self, a: RvAsm, op: mops.VExpand):
    _clobber(self._known())
    self._consume(op.src)
    srow, drow = self.layout.dst_base[op.src.name] * 8, self.layout.dst_base[op.dst.name] * 8
    w: list[int] = []
    for g in (0, 2, 4, 6):
      w.append(int(isa.SFPLOAD(lreg=L0, format=isa.SfpuFormat.FP32, addr=srow + g)))
      w += [int(isa.SFPSTORE(lreg=L0, format=isa.SfpuFormat.FP32, addr=drow + 8 * f + g)) for f in range(op.n)]
    self._emit_words(a, w)
