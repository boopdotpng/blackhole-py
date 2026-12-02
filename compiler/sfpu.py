"""TRISC1 SFPU codegen: fuses contiguous vector runs into 32-lane footprint loops with automatic LReg alloc & NOP insertion."""
from __future__ import annotations
import struct
from . import ir, isa, sfpu_lat
from .rv import RvAsm, T0, T1, ZERO
from .split import Layout

L0, L1, L2, L3, L4, L5, L6, L7 = range(8)
L_ZERO, L_ONE, L_NEG1, L_C0, L_C1 = isa.LReg.ZERO, isa.LReg.ONE, isa.LReg.NEG_ONE, isa.LReg.CONFIG0, isa.LReg.CONFIG1

FUSABLE_SFPU = (ir.VImm, ir.VUnary, ir.VBin, ir.VMad, ir.VSel)

def _f32_bits(v: float | int) -> int:
  return struct.unpack("<I", struct.pack("<f", float(v)))[0]

def _li_f32(out: list[int], rd: int, val: float | int, is_int: bool = False):
  bits = (int(val) & 0xFFFFFFFF) if is_int else _f32_bits(val)
  if not is_int and (bits & 0xFFFF) == 0:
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
  """x = 1 / x (SFPARECIP + 2-term error polynomial, matching vector_math.ttrv:74-84)."""
  w.append(int(isa.SFPARECIP(src=x, dest=t0)))
  w.append(int(isa.SFPMAD(a=x, b=t0, c=L_ONE, dest=t1, mode=1)))        # err = 1 - x * y
  w.append(int(isa.SFPMAD(a=t1, b=t1, c=t1, dest=t2)))                   # corr = err^2 + err
  w.append(int(isa.SFPMAD(a=t2, b=t1, c=t1, dest=t2)))
  w.append(int(isa.SFPSWAP(src=L_ONE, dest=t2, mode=1)))                 # min(corr, 1)
  w.append(int(isa.SFPMAD(a=t2, b=t0, c=t0, dest=x)))                    # x = corr * y + y

def _emit_rsqrt(w: list[int], x: int, v: int, y: int, t: int, c1: int, c2: int, half: int):
  """x = 1 / sqrt(x) (fast inv-sqrt + polynomial + Newton step, matching rsqrt.ttrv)."""
  w.append(int(isa.SFPMOV(src=x, dest=v)))
  w.append(int(isa.SFPMOV(src=v, dest=y)))
  w.append(int(isa.SFPSHFT(imm=(-1) & 0xFFF, src=y, dest=y, mode=5)))
  _li_f32(w, t, 0x5F1110A0, is_int=True)
  w.append(int(isa.SFPIADD(src=y, dest=t, mode=6)))                      # t = magic - (bits >> 1)
  w.append(int(isa.SFPMOV(src=t, dest=y)))
  w.append(int(isa.SFPMUL(a=v, b=y, c=L_ZERO, dest=t)))
  w.append(int(isa.SFPMUL(a=y, b=t, c=L_ZERO, dest=t, mode=1)))
  _li_f32(w, c1, 2.2825186); _li_f32(w, c2, 2.2533049)
  w.append(int(isa.SFPADD(a=L_ONE, b=c2, c=t, dest=c2)))
  w.append(int(isa.SFPMAD(a=t, b=c2, c=c1, dest=t)))
  w.append(int(isa.SFPMUL(a=y, b=t, c=L_ZERO, dest=y)))
  w.append(int(isa.SFPMUL(a=v, b=y, c=L_ZERO, dest=t)))
  w.append(int(isa.SFPMUL(a=y, b=t, c=L_ZERO, dest=t, mode=1)))
  w.append(int(isa.SFPADD(a=L_ONE, b=L_ONE, c=t, dest=t)))               # 1 - v*y*y
  _li_f32(w, half, 0.5)
  w.append(int(isa.SFPMUL(a=y, b=half, c=L_ZERO, dest=half)))
  w.append(int(isa.SFPMAD(a=t, b=half, c=y, dest=x)))

def _emit_exp(w: list[int], x: int, t0: int, t1: int, t2: int, c4: int, c5: int, c6: int):
  """x = exp(x) (uses hoisted L_C0=log2(e), L_C1=c2; matching vector_math.ttrv:54-71)."""
  _li_f32(w, c4, 127.0); _li_f32(w, c5, 7.839635491371155e-08); _li_f32(w, c6, 1.0017248)
  w.append(int(isa.SFPMAD(a=x, b=L_C0, c=c4, dest=t2)))                  # xlog2 = x*log2(e) + 127
  _li_f32(w, t0, 255.0)
  w.append(int(isa.SFPSWAP(src=t0, dest=t2, mode=1)))                    # xlog2 = min(xlog2, 255)
  w.append(int(isa.SFPEXEXP(src=t2, dest=t0)))
  w.append(int(isa.SFPEXMAN(src=t2, dest=x, mode=0)))
  w.append(int(isa.SFPSHFT(src=t0, dest=x, mode=0)))
  w.append(int(isa.SFPEXMAN(src=x, dest=t0, mode=1)))
  w.append(int(isa.SFPCAST(src=t0, dest=t0)))
  w.append(int(isa.SFPMAD(a=t0, b=L_C1, c=c5, dest=t1)))
  w.append(int(isa.SFPMAD(a=t1, b=t0, c=c6, dest=t0)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=t2, mode=0)))                            # xlog2 < 0
  w.append(int(isa.SFPMOV(src=L_ZERO, dest=x)))
  w.append(int(isa.SFPENCC(imm=0, mode=2)))
  w.append(int(isa.SFPSETEXP(src=t0, dest=x, mode=2)))

def _fold_loadmacro(words: list[int], start_tmpl: int = 0) -> tuple[list[int], list[int], dict[int, int], int]:
  """Peephole pass: fold SFPLOAD(l0..l3, even row) + MAD(SFPADD/SFPMUL/SFPMAD) [+ in-place SFPSTORE] into SFPLOADMACRO.
  Uses bonus register l16 for load+mad+store so back-to-back REPLAY iterations never clobber l0..l3.
  `start_tmpl` skips L12..L13 when hoisted SFPCONFIG constants (e.g. exp log2(e), c2) occupy them."""
  out: list[int] = []
  tmpls: dict[int, int] = {}         # template_word -> tmpl_idx (start_tmpl..3)
  setup: list[int] = []              # template install + SFPCONFIG words emitted once before loop
  macros: dict[int, int] = {}        # slot -> 32-bit sequence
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
      # Commute SFPMUL if x is in va so x sits in vb (HW rule: x must appear once in vb or vc)
      if d1.op is isa.TensixOp.SFPMUL and va == x and vb != x: va, vb = vb, va
      if va != x and (vb == x) != (vc == x):
        d2 = isa.decode(words[i + 2]) if i + 2 < n else None
        has_st = (isinstance(d2, isa.SfpuMem) and d2.op is isa.TensixOp.SFPSTORE
                  and d2.lreg == x and d2.addr == d0.addr and d2.format == d0.format)
        # Check previous instruction isn't a MAD writing our non-x operand (macro schedules bypass MAD interlock)
        prev = sfpu_lat.sfpu_decode(words[i - 1]) if i > 0 else None
        other_mask = (1 << va) | (1 << (vc if vb == x else vb))
        prev_haz = prev is not None and prev.lat == 2 and bool(prev.writes & other_mask)
        x_in_vb = int(vb == x)
        tw = int(type(d1)(d1.op, a=va, b=0 if x_in_vb else vb, c=0 if not x_in_vb else vc, dest=0, mode=0))
        if has_st and not prev_haz and (tw in tmpls or start_tmpl + len(tmpls) < 4):
          tidx = tmpls.setdefault(tw, start_tmpl + len(tmpls))
          if (tw | ((12 + tidx) << 4)) not in setup:
            setup.append(tw | ((12 + tidx) << 4))
          # Route mad->store through l16 so next footprint can load into x while store drains!
          mad_byte = (4 + tidx) | (1 << 6) | (x_in_vb << 7)            # delay=0 -> l16
          seq = (mad_byte << 8) | ((3 | (2 << 3) | (1 << 6)) << 24)    # store l16 at delay=2
          uses_load |= 1 << slot
          max_delay = max(max_delay, 2)
          macros[slot] = seq
          if seq >> 16:
            setup.extend([int(isa.SFPLOADI(lreg=0, mode=isa.LoadImm.UPPER, imm=seq >> 16)),
                          int(isa.SFPLOADI(lreg=0, mode=isa.LoadImm.LOWER, imm=seq & 0xFFFF)),
                          int(isa.SFPCONFIG(imm=0, target=4 + slot, mode=0))])
          else:
            setup.append(int(isa.SFPCONFIG(imm=seq, target=4 + slot, mode=1)))
          out.append(int(isa.SFPLOADMACRO(lreg=(slot << 2) | x, format=d0.format, addr_mod=0, addr=d0.addr)))
          slot += 1
          i += 3
          folded = True
    if not folded:
      out.append(words[i]); i += 1
  if macros:
    setup.append(int(isa.SFPCONFIG(imm=uses_load << 4, target=8, mode=1)))
    setup.append(int(isa.SFPNOP()))
  return out, setup, macros, max_delay

def _emit_footprint_loop(a: RvAsm, words: list[int], n_faces: int, *, start_tmpl: int = 0):
  """Run a hazard-fixed 32-lane SFPU footprint body over 4 * n_faces footprints (SFPLOADMACRO + REPLAY)."""
  folded, setup, macros, max_delay = _fold_loadmacro(words, start_tmpl)
  try:
    body = sfpu_lat.fix_sfpu_hazards(folded, macros=macros or None, is_loop=True)
  except sfpu_lat.SfpuError:
    # Monotonic fallback: if a scheduled macro sub-unit collides with an adjacent op, emit plain SFPU
    setup, macros, max_delay = [], {}, 0
    body = sfpu_lat.fix_sfpu_hazards(words, is_loop=True)
  if setup:
    for w in sfpu_lat.fix_sfpu_hazards(setup): a.tt(w)
  n_fp = 4 * n_faces
  a.tt(isa.SETRWC(mask=0xF))
  if len(body) <= 31:
    # Record body + INCRWC(dst=2) into REPLAY[0..len(body)]
    a.tt(isa.REPLAY(start=0, length=len(body) + 1, execute=0, record=1))
    for w in body: a.tt(w)
    a.tt(isa.INCRWC(dst=2))
    # Tight RV32 loop executing REPLAY n_fp times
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
    a.branch(isa.bne, T0, ZERO, l_top)
  if macros:
    for _ in range(4 + max_delay): a.tt(isa.SFPNOP())
  # Drain last SFPSTORE before resetting dst RWC (otherwise SETRWC resets dst_rwc=0 while final SFPSTORE is in flight!)
  a.tt(isa.STALLWAIT(stall=isa.Stall.MATH | isa.Stall.SYNC, wait=isa.Wait.SFPU))
  a.tt(isa.SETRWC(mask=0xF))

class SfpuEmitter:
  """Lowers contiguous runs of FUSABLE_SFPU ops + VReduce/VBcast into TRISC1 SFPU streams."""
  def __init__(self, layout: Layout):
    self.layout = layout
    self.exp_cfg_ready = False

  def emit_run(self, a: RvAsm, run: list):
    """Fuse a contiguous list of same-n elementwise SFPU ops into one 32-lane footprint body."""
    n_faces = run[0].n
    if any(isinstance(op, ir.VUnary) and op.op == "exp" for op in run) and not self.exp_cfg_ready:
      _config_f32(a, L_C0, 1.4426950216293335)    # log2(e)
      _config_f32(a, L_C1, 4.791750143340323e-15) # c2
      self.exp_cfg_ready = True

    # Simple LReg cache for DstBufs inside this fused footprint (flushed on heavy EUP ops or run end)
    w: list[int] = []
    cache: dict[str, int] = {}   # dst_buf.name -> lreg (0..7)
    dirty: set[str] = set()
    buf_obj: dict[str, ir.DstBuf] = {}
    lru: list[str] = []

    def dst_row(d: ir.DstBuf) -> int: return self.layout.dst_base[d.name] * 8
    def fmt_of(d: ir.DstBuf) -> int: return int(isa.SfpuFormat.INT32 if d.fmt == "i32" else isa.SfpuFormat.FP32)

    def flush_one(name: str):
      r = cache.pop(name)
      if name in lru: lru.remove(name)
      if name in dirty:
        dirty.discard(name)
        d = buf_obj[name]
        w.append(int(isa.SFPSTORE(lreg=r, format=fmt_of(d), addr=dst_row(d))))

    def flush_all():
      for name in list(cache): flush_one(name)

    def ensure_reg(d: ir.DstBuf, load: bool, forbid: set[int] = frozenset()) -> int:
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
      if isinstance(op, ir.VImm):
        rd = ensure_reg(op.dst, load=False)
        _li_f32(w, rd, op.val, is_int=(op.fmt != "fp32"))
        dirty.add(op.dst.name)
      elif isinstance(op, ir.VUnary):
        if op.op in ("exp", "rsqrt", "rcp", "sqrt"):
          # Heavy EUP routines use l0..l6; keep src in-register (avoiding SFPSTORE->SFPLOAD hazard on same Dst row!)
          src_reg = cache.get(op.src.name)
          if src_reg is not None and op.dst.name == op.src.name: dirty.discard(op.src.name)
          if src_reg is not None and src_reg != L0:
            # Flush L0 if occupied, move src -> L0, then flush remaining cached regs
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
          if op.op == "rcp": _emit_recip(w, L0, L1, L2, L3)
          elif op.op == "exp": _emit_exp(w, L0, L1, L2, L3, L4, L5, L6)
          elif op.op == "rsqrt": _emit_rsqrt(w, L0, L6, L1, L2, L3, L4, L5)
          elif op.op == "sqrt":
            w.append(int(isa.SFPMOV(src=L0, dest=L7)))
            _emit_rsqrt(w, L0, L6, L1, L2, L3, L4, L5)
            w.append(int(isa.SFPMUL(a=L0, b=L7, c=L_ZERO, dest=L0)))
          cache[op.dst.name] = L0; lru.append(op.dst.name); dirty.add(op.dst.name)
        else:
          rs = ensure_reg(op.src, load=True)
          rd = rs if op.dst.name == op.src.name else ensure_reg(op.dst, load=False, forbid={rs})
          if op.op == "neg": w.append(int(isa.SFPMUL(a=rs, b=L_NEG1, c=L_ZERO, dest=rd)))
          elif op.op == "abs": w.append(int(isa.SFPABS(src=rs, dest=rd, mode=1)))
          elif op.op == "not": w.append(int(isa.SFPNOT(src=rs, dest=rd)))
          elif op.op == "rnd_bf16": w.append(int(isa.SFP_STOCH_RND(src=rs, dest=rd, mode=1)))
          elif op.op == "cast_f32": w.append(int(isa.SFPCAST(src=rs, dest=rd)))
          else: raise ValueError(f"unknown VUnary op {op.op}")
          dirty.add(op.dst.name)
      elif isinstance(op, ir.VBin):
        # Load `b` before `a` when updating `a` in place so SFPLOAD(a)+MAD+SFPSTORE sit adjacent for SFPLOADMACRO folding!
        if isinstance(op.b, ir.DstBuf):
          rb = ensure_reg(op.b, load=True)
          ra = ensure_reg(op.a, load=True, forbid={rb})
        elif isinstance(op.b, (int, float)):
          forbid_a = {cache[op.a.name]} if op.a.name in cache else set()
          rb = temp_reg(forbid_a); _li_f32(w, rb, op.b, is_int=(op.a.fmt == "i32"))
          ra = ensure_reg(op.a, load=True, forbid={rb})
        else: raise NotImplementedError("scalar SVal broadcast in VBin")
        rd = ra if op.dst.name == op.a.name else ensure_reg(op.dst, load=False, forbid={ra, rb})
        if op.op == "add": w.append(int(isa.SFPADD(a=L_ONE, b=ra, c=rb, dest=rd)))
        elif op.op == "sub": w.append(int(isa.SFPMAD(a=L_ONE, b=ra, c=rb, dest=rd, mode=2)))
        elif op.op == "mul": w.append(int(isa.SFPMUL(a=ra, b=rb, c=L_ZERO, dest=rd)))
        elif op.op in ("min", "max"):
          t = temp_reg({ra, rb, rd})
          w.append(int(isa.SFPMOV(src=ra, dest=rd)))
          w.append(int(isa.SFPMOV(src=rb, dest=t)))
          w.append(int(isa.SFPSWAP(src=t, dest=rd, mode=1)))  # min -> rd, max -> t
          if op.op == "max": w.append(int(isa.SFPMOV(src=t, dest=rd)))
        elif op.op == "and": w.append(int(isa.SFPAND(imm=ra, src=rb, dest=rd, mode=1)))
        elif op.op == "or": w.append(int(isa.SFPOR(imm=ra, src=rb, dest=rd, mode=1)))
        elif op.op == "iadd":
          if rd != ra: w.append(int(isa.SFPMOV(src=ra, dest=rd)))
          w.append(int(isa.SFPIADD(src=rb, dest=rd, mode=4)))
        elif op.op == "isub":
          if rd != ra: w.append(int(isa.SFPMOV(src=ra, dest=rd)))
          w.append(int(isa.SFPIADD(src=rb, dest=rd, mode=6)))
        else: raise ValueError(f"unknown VBin op {op.op}")
        dirty.add(op.dst.name)
      elif isinstance(op, ir.VMad):
        ra = ensure_reg(op.a, load=True)
        rb = ensure_reg(op.b, load=True, forbid={ra})
        rc = ensure_reg(op.c, load=True, forbid={ra, rb})
        rd = ra if op.dst.name == op.a.name else ensure_reg(op.dst, load=False, forbid={ra, rb, rc})
        w.append(int(isa.SFPMAD(a=ra, b=rb, c=rc, dest=rd)))
        dirty.add(op.dst.name)
      elif isinstance(op, ir.VSel):
        flush_all()
        buf_obj[op.dst.name] = op.dst
        w.append(int(isa.SFPLOAD(lreg=L0, format=fmt_of(op.lhs), addr=dst_row(op.lhs))))
        if isinstance(op.rhs, ir.DstBuf): w.append(int(isa.SFPLOAD(lreg=L1, format=fmt_of(op.rhs), addr=dst_row(op.rhs))))
        else: _li_f32(w, L1, op.rhs)
        w.append(int(isa.SFPMAD(a=L_ONE, b=L0, c=L1, dest=L0, mode=2)))  # diff = lhs - rhs
        if isinstance(op.t, ir.DstBuf): w.append(int(isa.SFPLOAD(lreg=L2, format=fmt_of(op.t), addr=dst_row(op.t))))
        else: _li_f32(w, L2, op.t)
        if isinstance(op.f, ir.DstBuf): w.append(int(isa.SFPLOAD(lreg=L3, format=fmt_of(op.f), addr=dst_row(op.f))))
        else: _li_f32(w, L3, op.f)
        cmp_mode = {"lt": 0, "ne": 2, "ge": 4, "eq": 6}.get(op.cmp)
        if cmp_mode is None:
          w.append(int(isa.SFPMUL(a=L0, b=L_NEG1, c=L_ZERO, dest=L0)))  # flip gt->lt, le->ge
          cmp_mode = 0 if op.cmp == "gt" else 4
        w.append(int(isa.SFPENCC(imm=1, mode=2)))
        w.append(int(isa.SFPSETCC(src=L0, mode=cmp_mode)))
        w.append(int(isa.SFPMOV(src=L2, dest=L3)))
        w.append(int(isa.SFPENCC(imm=0, mode=2)))
        cache[op.dst.name] = L3; lru.append(op.dst.name); dirty.add(op.dst.name)

    flush_all()
    _emit_footprint_loop(a, w, n_faces, start_tmpl=2 if self.exp_cfg_ready else 0)

  def emit_collective(self, a: RvAsm, op: ir.VReduce | ir.VBcast):
    """Row/col reduce (SFPTRANSP + SFPSHFT2) or broadcast over `op.n` consecutive 8x16 faces."""
    srow, drow = self.layout.dst_base[op.src.name] * 8, self.layout.dst_base[op.dst.name] * 8
    w: list[int] = [int(isa.SFPLOAD(lreg=L0, format=isa.SfpuFormat.FP32, addr=srow))]
    if isinstance(op, ir.VReduce):
      # Cross-lane butterfly across 8-lane subvector (rotate 4, 2, 1) + 4-row transpose (reduce_lanes.ttrv)
      for shift in (4, 2, 1):
        w.append(int(isa.SFPMOV(src=L0, dest=L1)))
        for _ in range(shift): w.append(int(isa.SFPSHFT2(src=L1, dest=L1, mode=3)))
        if op.op == "add": w.append(int(isa.SFPADD(a=L_ONE, b=L0, c=L1, dest=L0)))
        else: w.append(int(isa.SFPSWAP(src=L0, dest=L1, mode=1)))  # max -> L0
      if op.axis == "col":
        w.extend([int(isa.SFPMOV(src=L0, dest=L1)), int(isa.SFPMOV(src=L0, dest=L2)), int(isa.SFPMOV(src=L0, dest=L3)), int(isa.SFPTRANSP())])
        for r in (L1, L2, L3):
          if op.op == "add": w.append(int(isa.SFPADD(a=L_ONE, b=L0, c=r, dest=L0)))
          else: w.append(int(isa.SFPSWAP(src=L0, dest=r, mode=1)))
      w.append(int(isa.SFPSTORE(lreg=L0, format=isa.SfpuFormat.FP32, addr=drow)))
      _emit_footprint_loop(a, w, op.n)
    else:
      # Broadcast row 0 (fixed addr) or col 0 across all lanes of each 8x16 face
      w = [int(isa.SFPLOAD(lreg=L0, format=isa.SfpuFormat.FP32, addr=srow)),
           int(isa.SFPSTORE(lreg=L0, format=isa.SfpuFormat.FP32, addr=drow))]
      if op.axis == "row":
        # Read fixed row 0..1 of each face and store to all 4 footprints
        a.tt(isa.SETRWC(mask=0xF))
        for f in range(op.n):
          bw = [int(isa.SFPLOAD(lreg=L0, format=isa.SfpuFormat.FP32, addr=srow + f * 8))]
          for fp in range(4):
            bw.append(int(isa.SFPSTORE(lreg=L0, format=isa.SfpuFormat.FP32, addr=drow + f * 8 + fp * 2)))
          for ins in sfpu_lat.fix_sfpu_hazards(bw): a.tt(ins)
      else:
        _emit_footprint_loop(a, w, op.n)
