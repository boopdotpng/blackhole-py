"""TRISC0 (Unpacker), TRISC1 (FPU), and TRISC2 (Packer) Tensix codegen with symbolic config caching."""
from __future__ import annotations
from typing import NamedTuple
from tinygrad.uop.ops import UOp
from .. import fw
from ..dtype import DType, dtypes
from . import cfg, isa
from .alloc import Layout
from .rv import RvAsm, Scalar, T0, T1, T2, base, l1_ptr
from .ttops import Ring, TTOps, code, dst_base, is_imm, is_tt, operands, ring_of, value

FMT_MAP = {
  dtypes.fp32: cfg.DataFormat.FLOAT32, dtypes.fp16: cfg.DataFormat.FLOAT16, dtypes.bf16: cfg.DataFormat.FLOAT16_B,
  dtypes.bfp8: cfg.DataFormat.BFP8_B, dtypes.bfp4: cfg.DataFormat.BFP4_B, dtypes.e4m3: cfg.DataFormat.LF8,
  dtypes.i32: cfg.DataFormat.INT32, dtypes.u32: cfg.DataFormat.FLOAT32,
}
EDGE_GPR = 7   # TRISC2 GPR holding a runtime pack edge mask (6 is the pack L1 address)
RMW_OPS = (isa.RMWCIB0, isa.RMWCIB1, isa.RMWCIB2, isa.RMWCIB3)

def rmw(a: RvAsm, *sets: cfg.Set):
  by_byte: dict[tuple[int, int], list[int]] = {}
  for s in sets:
    f = s.field
    mask, data = f.mask, s.bits
    for b in range(4):
      bm = (mask >> (8 * b)) & 0xFF
      if bm:
        entry = by_byte.setdefault((f.word, b), [0, 0])
        entry[0] |= bm
        entry[1] |= (data >> (8 * b)) & 0xFF
  for (word, b), (mask, data) in sorted(by_byte.items()):
    a.tt(RMW_OPS[b](mask=mask, data=data, word=word))

class StateTracker:
  """Field-level hardware state cache that only emits fields whose value may differ. Nothing is assumed at kernel
  start (the firmware's reset races the previous kernel's threads), so every field is written at least once.
  It follows control flow: both arms of an `if` start from the state before it and meet after it; a loop body starts
  from the state before the loop. Each known value remembers the loop depth that wrote it, so a write the body skipped
  because the value came from before the loop is re-established before the back edge if the body changed it."""
  def __init__(self, fix_stall: tuple[int, int] | None = None):
    self.cfg: dict[cfg.Field, tuple[int, int]] = {}   # field -> (value, loop depth that wrote it)
    self.thd: dict[cfg.Field, tuple[int, int]] = {}
    self.misc: dict[str, object] = {}
    self.fix_stall = fix_stall
    self._ifs: list[list] = []
    self._loops: list[tuple[tuple, dict[str, set]]] = []

  def _dirty(self, kind: str, sets) -> list[cfg.Set]:
    d, out = getattr(self, kind), []
    for s in sets:
      if (cur := d.get(s.field)) is not None and cur[0] == s.value:   # skipped: relies on the value it had on loop entry
        for depth, (_, relied) in enumerate(self._loops, 1):
          if cur[1] < depth: relied[kind].add(s.field)
      else: out.append(s)
    return out

  def set_cfg(self, a: RvAsm, *sets: cfg.Set, pre_stall: tuple[int, int] | None = None) -> bool:
    if not (dirty := self._dirty("cfg", sets)): return False
    if pre_stall is not None: a.tt(isa.STALLWAIT(stall=pre_stall[0], wait=pre_stall[1]))
    rmw(a, *dirty)
    for s in dirty: self.cfg[s.field] = (s.value, len(self._loops))
    return True

  def set_thd(self, a: RvAsm, *sets: cfg.Set) -> bool:
    if not (dirty := self._dirty("thd", sets)): return False
    for s in dirty: self.thd[s.field] = (s.value, len(self._loops))
    touched = {s.field.word for s in dirty}
    by_word: dict[int, int] = {}
    for f, (v, _) in list(self.thd.items()):   # SETC16 writes whole words: known fields keep their value, others become 0
      if f.word not in touched: continue
      self.thd[f] = (v, len(self._loops))
      by_word[f.word] = by_word.get(f.word, 0) | (v << f.shift)
    for w, val in sorted(by_word.items()): a.tt(isa.SETC16(word=w, value=val))
    return True

  # ---- control flow ----
  def _snap(self) -> tuple: return dict(self.cfg), dict(self.thd), dict(self.misc)
  def _meet(self, other: tuple):
    def meet(mine: dict, theirs: dict) -> dict:
      return {f: (x[0], min(x[1], y[1])) for f, x in mine.items() if (y := theirs.get(f)) is not None and x[0] == y[0]}
    self.cfg, self.thd = meet(self.cfg, other[0]), meet(self.thd, other[1])
    self.misc = {k: v for k, v in self.misc.items() if k in other[2] and other[2][k] == v}

  def if_enter(self): self._ifs.append([self._snap(), None])
  def else_enter(self):
    top = self._ifs[-1]; top[1] = self._snap()
    self.cfg, self.thd, self.misc = (dict(x) for x in top[0])
  def if_exit(self):
    before, then_end = self._ifs.pop()
    self._meet(then_end if then_end is not None else before)

  def loop_enter(self, keep_misc: dict | None = None):
    """Call after hoisting the loop's invariant writes."""
    self.misc = dict(keep_misc or {})
    self._loops.append((self._snap(), {"cfg": set(), "thd": set()}))
  def loop_back(self, a: RvAsm):
    """At the end of the body: restore any entry value the body relied on but changed."""
    entry, relied = self._loops[-1]
    def fixes(cur: dict, ent: dict, fields: set) -> list[cfg.Set]:
      return [f(ent[f][0]) for f in sorted(fields, key=lambda f: (f.word, f.shift))
              if f in ent and (f not in cur or cur[f][0] != ent[f][0])]
    if (fc := fixes(self.cfg, entry[0], relied["cfg"])): self.set_cfg(a, *fc, pre_stall=self.fix_stall)
    if (ft := fixes(self.thd, entry[1], relied["thd"])): self.set_thd(a, *ft)
  def loop_exit(self):
    entry, _ = self._loops.pop()
    self._meet(entry)   # the loop may run 0 times

def _push_runtime_tt(a: RvAsm, reg: int):
  a.sw_abs(fw.INSTRN_BUF, reg, T2)

def _runtime_dma_addr(a: RvAsm, gpr: int):
  a.emit(isa.srli(rd=T0, rs1=T0, shamt=4))
  a.emit(isa.addi(rd=T0, rs1=T0, imm=-1))
  # Low 16 bits -> SETDMAREG(half_reg=2*gpr)
  a.emit(isa.slli(rd=T1, rs1=T0, shamt=16))
  a.emit(isa.srli(rd=T1, rs1=T1, shamt=8))
  a.emit(isa.or_(rd=T1, rs1=T1, rs2=a.const(int(isa.SETDMAREG(half_reg=2 * gpr)), T2)))
  _push_runtime_tt(a, T1)
  # High 16 bits -> SETDMAREG(half_reg=2*gpr+1)
  a.emit(isa.srli(rd=T1, rs1=T0, shamt=16))
  a.emit(isa.slli(rd=T1, rs1=T1, shamt=8))
  a.emit(isa.or_(rd=T1, rs1=T1, rs2=a.const(int(isa.SETDMAREG(half_reg=2 * gpr + 1)), T2)))
  _push_runtime_tt(a, T1)

def _transfer(a: RvAsm, ring: Ring, off: int, *, is_prod: bool, cfg_word: int, gpr: int, wait_cond: isa.Wait,
              name: str, issue):
  """Point the unpacker / packer at `off` in this core's slot of `ring` (a runtime address: written through a Tensix
  GPR) and run `issue`, as a shared helper."""
  l1_ptr(a, ring, off, T0, consumer=not is_prod)
  def transfer(asm):
    _runtime_dma_addr(asm, gpr)
    asm.tt(isa.STALLWAIT(stall=isa.Stall.CFG, wait=isa.Wait.THCON | wait_cond))
    asm.tt(isa.WRCFG(gpr=gpr, wide=0, word=cfg_word))
    asm.tt(isa.NOP()); asm.tt(isa.NOP())
    issue(asm)
  a.call(a.require_helper(f"{name}_0", transfer))

SYNC = (TTOps.SEM_POST, TTOps.SEM_GET, TTOps.SEM_WAIT_ZERO, TTOps.SEM_WAIT_MAX, TTOps.STALL, TTOps.DRAIN, TTOps.RELEASE_SRCA,
        TTOps.RELEASE_SRCB)

def emit_sync_op(a: RvAsm, u: UOp):
  k, o = code(u), operands(u)
  def n(i: int) -> int: return int(value(o[i]))
  if k is TTOps.STALL: a.tt(isa.STALLWAIT(stall=n(0), wait=n(1)))
  elif k is TTOps.SEM_POST: a.tt(isa.SEMPOST(sems=1 << n(0)))
  elif k is TTOps.SEM_GET: a.tt(isa.SEMGET(sems=1 << n(0)))
  elif k is TTOps.SEM_WAIT_ZERO: a.tt(isa.SEMWAIT(stall=n(1), sems=1 << n(0), cond=isa.SemWait.STALL_ON_ZERO))
  elif k is TTOps.SEM_WAIT_MAX: a.tt(isa.SEMWAIT(stall=n(1), sems=1 << n(0), cond=isa.SemWait.STALL_ON_MAX))
  elif k is TTOps.RELEASE_SRCA: a.tt(isa.SETRWC(release=1, mask=0))
  elif k is TTOps.RELEASE_SRCB: a.tt(isa.SETRWC(release=2, mask=0))
  elif k is TTOps.DRAIN:
    # ManualTTSync.md: read PC_BUF+4 (COPROCESSOR_DONE_CHECK) and consume value so RISC waits for Tensix idle!
    a.lw_abs(T0, fw.PC_BUF + 4); a.emit(isa.andi(rd=T0, rs1=T0, imm=0))
  else: raise NotImplementedError(f"sync {k}")

# ---- TRISC0: Unpacker ----

UNPACKS = (TTOps.UNPACK, TTOps.UNPACK_SRCA, TTOps.UNPACK_SRCB)

class UnpackEmitter:
  """UNPACK (L1 -> Dst, 32-bit formats) and UNPACK_SRCA (L1 -> SrcA, converted to bf16 / kept 16-bit or block) on
  unpacker 0; UNPACK_SRCB (L1 -> SrcB, likewise) on unpacker 1."""
  def __init__(self, layout: Layout):
    self.layout = layout
    self.st = StateTracker(fix_stall=(isa.Stall.SYNC, isa.Wait.UNPACK0 | isa.Wait.UNPACK1))

  def _sig(self, u: UOp) -> tuple:
    """(unpacker, to Dst, format, datums, Dst face, transpose, SrcA row, sets SrcA valid)"""
    to_dst, srcb, o = code(u) is TTOps.UNPACK, code(u) is TTOps.UNPACK_SRCB, operands(u)
    n = int(value(o[1]))
    tr, row, dvalid = ((int(value(o[i])) if len(o) > i and is_imm(o[i]) else d) for i, d in ((2, 0), (3, 0), (4, 1))) \
      if code(u) is TTOps.UNPACK_SRCA else (0, 0, 1)
    return int(srcb), to_dst, self.layout.fmt(u), n if srcb else n * 128, dst_base(u) if to_dst else -1, tr, row, dvalid

  def _load_cfg(self, u: UOp):
    unit, to_dst, fmt, total_datums, dst_base, transpose, row, dvalid = self._sig(u)
    up = cfg.UNPACK[unit]
    fmt_in = FMT_MAP[fmt]
    # to Dst: FP32; to SrcA / SrcB: an FP32 source as TF32 (Src registers hold 19 bits), else as stored
    fmt_out = FMT_MAP[dtypes.fp32] if to_dst else cfg.DataFormat.TF32 if fmt is dtypes.fp32 else FMT_MAP[fmt]
    bfp = fmt in (dtypes.bfp8, dtypes.bfp4)
    elem_sz = 4 if to_dst or fmt is dtypes.fp32 else (1 if fmt in (dtypes.bfp8, dtypes.bfp4, dtypes.e4m3) else 2)
    # BFP: one UNPACR per 16x16 face (each has its exponent row group); fp32 -> Dst: 256-datum pieces, or 128 for an odd count
    piece = 256 if bfp or (to_dst and total_datums % 256 == 0) else 128 if to_dst else total_datums
    faces = total_datums // piece
    x = piece
    dst_addr_val = (64 + dst_base * 8 * 16) if to_dst else 64 + row * 16   # SrcA row r: (address / 16) - 4
    cfg_sets = [
      up.in_fmt(fmt_in), up.out_fmt(fmt_out), up.y_dim(1), up.z_dim(faces), up.x_dim(x),
      up.transpose(transpose), up.lf8_e4m3(int(fmt is dtypes.e4m3)), up.override_fmt(1),
      up.row_stride(16 * elem_sz), up.face_stride(x * elem_sz),
      up.context_in_fmt[0](fmt_in), up.context_out_fmt[0](fmt_out),
      *(f(1) for f in up.disable_zero_compress),
      up.unpack_to_dst[0](int(to_dst)),
    ]
    if unit == 0:
      cfg_sets += [up.add_dst_addr_cntr(1), up.tile_x_dim[0](x), up.dst_addr[0](dst_addr_val)]
      if not to_dst: cfg_sets.append(cfg.MATH.srca_fmt(fmt_out))
    else: cfg_sets.append(cfg.MATH.srcb_fmt(fmt_out))
    return unit, to_dst, bfp, faces, x, cfg_sets, dvalid

  @staticmethod
  def _wait(unit: int) -> isa.Wait: return isa.Wait.UNPACK1 if unit else isa.Wait.UNPACK0

  def hoist_loop(self, a: RvAsm, body: list[UOp]):
    for unit in (0, 1):
      loads = [u for u in body if is_tt(u) and code(u) in UNPACKS and self._sig(u)[0] == unit]
      if loads and len({self._sig(u) for u in loads}) == 1:
        _, to_dst, _, _, _, cfg_sets, _ = self._load_cfg(loads[0])
        self.st.set_cfg(a, *cfg_sets, pre_stall=(isa.Stall.SYNC, self._wait(unit)))
        if unit == 0: self.st.set_thd(a, cfg.THREAD.srca_override_addr(int(not to_dst)))
    self.st.loop_enter()

  def emit(self, a: RvAsm, u: UOp):
    if code(u) in SYNC: emit_sync_op(a, u); return
    assert code(u) in UNPACKS, f"TRISC0 cannot emit {code(u)}"
    unit, to_dst, bfp, faces, x, cfg_sets, dvalid = self._load_cfg(u)
    self.st.set_cfg(a, *cfg_sets, pre_stall=(isa.Stall.SYNC, self._wait(unit)))
    if unit == 0: self.st.set_thd(a, cfg.THREAD.srca_override_addr(int(not to_dst)))
    step = 0x11 if (bfp or to_dst) else 0
    def unpack(asm):
      asm.tt(isa.SETADCXX(counters=1 << unit, x_end=x - 1, x_start=0))
      asm.tt(isa.SETADCZW(counters=1 << unit, mask=0xF))
      asm.tt(isa.STALLWAIT(stall=isa.Stall.UNPACK, wait=isa.Wait.TRISC_CFG))
      for j in range(faces):
        asm.tt(isa.UNPACR(unpacker=unit, steps=step, per_ctx=1, set_dvalid=int(dvalid and not to_dst and j + 1 == faces), last=1))
    off = base(operands(u)[2]) if unit else 0
    _transfer(a, ring_of(operands(u)[0]), off, is_prod=False, cfg_word=cfg.UNPACK[unit].base_addr[0].word, gpr=4 + unit,
              wait_cond=self._wait(unit), name=f"unpack_{unit}_{x}_{faces}_{step}_{int(to_dst)}_{dvalid}", issue=unpack)

# ---- TRISC1: FPU ----

class FpuEmitter:
  """SRCA_TO_DST (MOVA2D), SRCB_TO_DST (MOVB2D) and the TRISC1 sync ops; the SFPU ops are sfpu.py's."""
  def __init__(self, layout: Layout):
    self.layout = layout
    self.st = StateTracker()

  def emit_prologue(self, a: RvAsm):
    self.st.set_cfg(a, cfg.MATH.fp32_dst_acc(1), cfg.MATH.sfpu_fp32_acc(1), cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32))
    self.st.set_thd(a, cfg.THREAD.dst_offset(0))
    if not self.st.misc.get("rwc_init"):
      a.tt(isa.SETRWC(mask=0xF))
      self.st.misc["rwc_init"] = True

  def hoist_loop(self, a: RvAsm, body: list[UOp]):
    self.emit_prologue(a)
    self.st.loop_enter({"rwc_init": True})

  def emit(self, a: RvAsm, u: UOp):
    self.emit_prologue(a)
    if code(u) in SYNC: emit_sync_op(a, u); return
    a.tt(isa.SETRWC(mask=0xF))   # Src / Dst row counters and the fidelity phase to 0
    if code(u) is TTOps.MVMUL:
      # Dst[8 rows of acc] += SrcB[rows 0..7] @ SrcA[rows 0..15], once per fidelity phase. Phase p multiplies a different
      # slice of the operands' mantissa bits; ADDR_MOD 1 steps the phase after every MVMUL but the last.
      acc, phases = operands(u)[0], int(value(operands(u)[3]))
      am = cfg.ADDR_MOD[1]
      self.st.set_thd(a, am.srca_incr(0), am.srca_cr(0), am.srca_clear(0), am.srcb_incr(0), am.srcb_cr(0), am.srcb_clear(0),
                      am.dst_incr(0), am.dst_cr(0), am.dst_clear(0), am.dst_c_to_cr(0), am.fidelity_incr(1), am.fidelity_clear(0))
      for p in range(phases): a.tt(isa.MVMUL(addr_mod=1 if p + 1 < phases else 0, dst=dst_base(acc) * 8))
      return
    base_row = dst_base(u) * 8
    if code(u) is TTOps.SRCA_TO_DST:
      for f in range(int(value(operands(u)[1]))): a.tt(isa.MOVA2D(src=f * 8, addr_mod=0, rows=2, dst=base_row + f * 8))
    elif code(u) is TTOps.SRCB_TO_DST:
      # MOVB2D's mode: Move4Rows (4), Broadcast1RowTo8 (2), BroadcastCol0 (1). A row is SrcB row 0 into 8 Dst rows at a
      # time; otherwise 4 SrcB rows at a time into the same Dst rows, column 0 of each across it.
      bc, n = isa.Broadcast(int(value(operands(u)[1]))), int(value(operands(u)[2]))
      if bc & isa.Broadcast.ROW:
        for f in range(n): a.tt(isa.MOVB2D(src=0, addr_mod=0, mode=int(bc), dst=base_row + 8 * f))
      else:
        for g in range(2 * n): a.tt(isa.MOVB2D(src=4 * g, addr_mod=0, mode=4 | int(bc), dst=base_row + 4 * g))
    else: raise NotImplementedError(f"FpuEmitter cannot emit {code(u)}")

# ---- TRISC2: Packer ----

MOP_CFG_BASE = 0xFFB80000

class _Pack(NamedTuple):
  """One PACK, or the part of one packed with the same edge mask."""
  ring: Ring; off: int; dst_base: int; fmt: DType; n: int

class PackEmitter:
  def __init__(self, layout: Layout):
    self.layout = layout
    self.st = StateTracker(fix_stall=(isa.Stall.CFG, isa.Wait.PACK0))
    # Only the pack emitter writes TRISC2 MOP configuration.
    self.fixed_mop: int | None = None

  def job(self, u: UOp) -> _Pack:
    o = operands(u)   # Dst, faces, edge, nbytes, slot
    return _Pack(ring_of(o[4]), 0, dst_base(o[0]), self.layout.fmt(u), int(value(o[1])))
  @staticmethod
  def pacr_count(p: _Pack) -> int: return max(1, (p.n * 128 + 63) // 64)

  def _ensure_pacr_mop(self, a: RvAsm, n_pacr: int):
    if self.st.misc.get("mop_n") == n_pacr: return
    self.st.misc["mop_n"] = n_pacr
    nop = int(isa.NOP())
    p_step, p_last = int(isa.PACR(addr_mod=0, last=0)), int(isa.PACR(addr_mod=1, last=1))
    words = (1, n_pacr, nop, nop, nop, p_step, nop, p_last, p_last)
    a.lw_abs(T0, fw.PC_BUF + 8); a.emit(isa.andi(rd=T0, rs1=T0, imm=0))
    a.li(T0, MOP_CFG_BASE)
    for i, w in enumerate(words):
      a.emit(isa.sw(rs1=T0, rs2=a.const(w, T1), imm=4 * i))
    a.emit(isa.fence())

  def init_mop(self, a: RvAsm):
    if self.fixed_mop is not None: self._ensure_pacr_mop(a, self.fixed_mop)

  @staticmethod
  def _store_cfg(p: _Pack):
    pk, c = cfg.PACK, cfg.PACK.ctx[0]
    bfp = p.fmt in (dtypes.bfp8, dtypes.bfp4)
    exp_sz = (p.n * 128 + 255) // 256 if bfp else 0
    inv_cfg = [
      c.disable_zero_compress(1), c.in_fmt(cfg.DataFormat.FLOAT32),
      pk.read_32b(1), pk.y_stride(16 * 4), pk.z_stride(256 * 4), pk.w_stride(1024 * 4),
      c.pack_per_xy_plane(0), c.pack_reads_per_xy_plane(16), pk.edge_mask[0](0xFFFF), pk.edge_mode(0),
      pk.row_set_select(0), pk.row_set_mapping[0](0),
    ]
    var_cfg = [
      c.out_fmt(FMT_MAP[p.fmt]), pk.lf8_e4m3(int(p.fmt is dtypes.e4m3)),
      c.exp_section_size(exp_sz), c.l1_acc(0), c.disable_pack_zero_flags(0),
    ]
    m = cfg.PACK_ADDR_MOD
    thd = [m[0].ysrc_incr(4), m[0].ydst_incr(4), m[1].ysrc_clear(1), m[1].ydst_clear(1), m[1].zsrc_clear(1)]
    return inv_cfg, var_cfg, thd, (p.fmt, exp_sz)

  def hoist_loop(self, a: RvAsm, body: list[UOp]):
    stores = [self.job(u) for u in body if is_tt(u) and code(u) is TTOps.PACK]
    keep_mop = self.fixed_mop
    if stores:
      inv_cfg, var_cfg, thd, sig0 = self._store_cfg(stores[0])
      all_same = all(self._store_cfg(st)[3] == sig0 for st in stores[1:])
      self.st.set_cfg(a, *(inv_cfg + var_cfg if all_same else inv_cfg), pre_stall=(isa.Stall.CFG, isa.Wait.PACK0))
      self.st.set_thd(a, *thd)
      if keep_mop is None:
        counts = {self.pacr_count(st) for st in stores} - {1}
        if len(counts) == 1:
          keep_mop = next(iter(counts))
          self._ensure_pacr_mop(a, keep_mop)
    self.st.loop_enter({"mop_n": keep_mop} if keep_mop is not None else None)

  def emit(self, a: RvAsm, u: UOp):
    if code(u) in SYNC: emit_sync_op(a, u); return
    assert code(u) is TTOps.PACK, f"TRISC2 cannot emit {code(u)}"
    p, edge = self.job(u), base(operands(u)[2])
    if edge == -1: self._pack(a, p); return
    # Edge store: the last face is packed on its own with column mask `edge` (masked columns are written as zeros).
    assert p.fmt not in (dtypes.bfp8, dtypes.bfp4, dtypes.e4m3), f"edge mask on a {p.fmt} pack"
    if p.n > 1: self._pack(a, p._replace(n=p.n - 1))
    self._pack(a, p._replace(n=1, off=p.off + (p.n - 1) * 128 * p.fmt.itemsize), p.n - 1, edge)

  def _pack(self, a: RvAsm, p: _Pack, face0: int = 0, edge: Scalar | None = None):
    c, pk = cfg.PACK.ctx[0], cfg.PACK
    inv_cfg, var_cfg, thd, _ = self._store_cfg(p)
    if isinstance(edge, int): inv_cfg = [s if s.field is not pk.edge_mask[0] else pk.edge_mask[0](edge) for s in inv_cfg]
    self.st.set_cfg(a, *inv_cfg, *var_cfg, pre_stall=(isa.Stall.CFG, isa.Wait.PACK0))
    self.st.set_thd(a, *thd)
    if edge is not None and not isinstance(edge, int):
      # Whole-word write of PCK_EDGE_OFFSET_SEC0: mask in bits 0..15, edge_mode / row_set_select (kept 0) above.
      a.addr_reg(0, edge, T0)
      for half, sh in ((0, 0), (1, 16)):
        if sh: a.emit(isa.srli(rd=T1, rs1=T0, shamt=16)); a.emit(isa.slli(rd=T1, rs1=T1, shamt=8))
        else: a.emit(isa.slli(rd=T1, rs1=T0, shamt=16)); a.emit(isa.srli(rd=T1, rs1=T1, shamt=8))
        a.emit(isa.or_(rd=T1, rs1=T1, rs2=a.const(int(isa.SETDMAREG(half_reg=2 * EDGE_GPR + half)), T2)))
        _push_runtime_tt(a, T1)
      a.tt(isa.STALLWAIT(stall=isa.Stall.CFG, wait=isa.Wait.THCON | isa.Wait.PACK0))
      a.tt(isa.WRCFG(gpr=EDGE_GPR, wide=0, word=pk.edge_mask[0].word))
      a.tt(isa.NOP()); a.tt(isa.NOP())
      self.st.cfg.pop(pk.edge_mask[0], None)   # value unknown from here on

    dst_row = (p.dst_base + face0) * 8
    a.tt(isa.SETADC(counters=isa.Adc.PACK, channel=0, dim=3, value=dst_row // 64))
    a.tt(isa.SETADC(counters=isa.Adc.PACK, channel=0, dim=1, value=dst_row % 64))
    n_pacr = self.pacr_count(p)
    if n_pacr >= 2 and self.fixed_mop != n_pacr: self._ensure_pacr_mop(a, n_pacr)
    def pack(asm):
      asm.tt(isa.SETADCXX(counters=isa.Adc.PACK, x_end=15, x_start=0))
      asm.tt(isa.SETADCXY(counters=isa.Adc.PACK, mask=0x9))
      asm.tt(isa.SETADCZW(counters=isa.Adc.PACK, mask=0x5))
      asm.tt(isa.STALLWAIT(stall=isa.Stall.CFG, wait=isa.Wait.PACK0))
      asm.tt(isa.MOP(template=1) if n_pacr >= 2 else isa.PACR(addr_mod=1, last=1))
    _transfer(a, p.ring, p.off, is_prod=True, cfg_word=c.l1_dest_addr.word, gpr=6, wait_cond=isa.Wait.PACK0,
              name=f"pack_{int(n_pacr >= 2)}", issue=pack)
