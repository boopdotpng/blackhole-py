"""TRISC0 (Unpacker), TRISC1 (FPU), and TRISC2 (Packer) Tensix codegen with symbolic config caching."""
from __future__ import annotations
import dataclasses
from .. import fw
from ..dtype import dtypes
from . import cfg, ir, isa
from .rv import RvAsm, T0, T1, T2, l1_ptr
from .split import Layout

FMT_MAP = {
  dtypes.fp32: cfg.DataFormat.FLOAT32, dtypes.fp16: cfg.DataFormat.FLOAT16, dtypes.bf16: cfg.DataFormat.FLOAT16_B,
  dtypes.bfp8: cfg.DataFormat.BFP8_B, dtypes.bfp4: cfg.DataFormat.BFP4_B, dtypes.e4m3: cfg.DataFormat.LF8,
  dtypes.i32: cfg.DataFormat.INT32, dtypes.u32: cfg.DataFormat.FLOAT32,
}
EDGE_GPR = 7   # TRISC2 GPR holding a runtime pack edge mask (6 is the pack L1 address)
RMW_OPS = (isa.RMWCIB0, isa.RMWCIB1, isa.RMWCIB2, isa.RMWCIB3)
STALL_MAP = {s.name.lower(): s for s in isa.Stall}
WAIT_MAP = {w.name.lower(): w for w in isa.Wait}

def _flags(spec: str, tbl: dict) -> int:
  val = 0
  for p in spec.split("|"):
    if p: val |= int(tbl[p.strip().lower()])
  return val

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

def _transfer(a: RvAsm, l1: ir.L1Buf, off: ir.Scalar, layout: Layout, *, is_prod: bool,
              cfg_word: int, gpr: int, wait_cond: isa.Wait, name: str, issue):
  static = isinstance(off, int) and (l1.depth == 1 or l1.name not in layout.cb_addr)
  if static:
    addr = ((layout.l1_addr[l1.name] + off) >> 4) - 1
    a.tt(isa.SETDMAREG(half_reg=2 * gpr, imm=addr & 0xFFFF))
    a.tt(isa.SETDMAREG(half_reg=2 * gpr + 1, imm=(addr >> 16) & 0xFFFF))
  else:
    l1_ptr(a, layout, l1, off, T0, None if is_prod else "trisc0")

  def transfer(asm):
    if not static: _runtime_dma_addr(asm, gpr)
    asm.tt(isa.STALLWAIT(stall=isa.Stall.CFG, wait=isa.Wait.THCON | wait_cond))
    asm.tt(isa.WRCFG(gpr=gpr, wide=0, word=cfg_word))
    asm.tt(isa.NOP()); asm.tt(isa.NOP())
    issue(asm)
  a.call(a.require_helper(f"{name}_{int(static)}", transfer))

def emit_sync_op(a: RvAsm, op):
  if isinstance(op, ir.StallOp):
    a.tt(isa.STALLWAIT(stall=_flags(op.stall, STALL_MAP), wait=_flags(op.wait, WAIT_MAP)))
  elif isinstance(op, ir.SemOp):
    mask = 1 << op.sem
    if op.kind == "post": a.tt(isa.SEMPOST(sems=mask))
    elif op.kind == "get": a.tt(isa.SEMGET(sems=mask))
    elif op.kind == "wait_zero": a.tt(isa.SEMWAIT(stall=_flags(op.stall, STALL_MAP), sems=mask, cond=isa.SemWait.STALL_ON_ZERO))
    elif op.kind == "wait_max": a.tt(isa.SEMWAIT(stall=_flags(op.stall, STALL_MAP), sems=mask, cond=isa.SemWait.STALL_ON_MAX))
  elif isinstance(op, ir.BankOp):
    if op.kind == "dvalid_a": a.tt(isa.UNPACR_NOP(unpacker=0, set_dvalid=1, mode=1))
    elif op.kind == "dvalid_b": a.tt(isa.UNPACR_NOP(unpacker=1, set_dvalid=1, mode=1))
    elif op.kind == "rel_a": a.tt(isa.SETRWC(release=1, mask=0))
    elif op.kind == "rel_b": a.tt(isa.SETRWC(release=2, mask=0))
    elif op.kind == "drain":
      # ManualTTSync.md: read PC_BUF+4 (COPROCESSOR_DONE_CHECK) and consume value so RISC waits for Tensix idle!
      a.lw_abs(T0, fw.PC_BUF + 4); a.emit(isa.andi(rd=T0, rs1=T0, imm=0))

# ---- TRISC0: Unpacker ----

class UnpackEmitter:
  def __init__(self, layout: Layout):
    self.layout = layout
    self.st = StateTracker(fix_stall=(isa.Stall.SYNC, isa.Wait.UNPACK0 | isa.Wait.UNPACK1))

  def _load_cfg(self, op: ir.Load):
    to_dst = isinstance(op.dst, ir.DstBuf)
    unit = 1 if op.dst is ir.SrcReg.B else 0
    u = cfg.UNPACK[unit]
    fmt_in = FMT_MAP[op.fmt]
    fmt_out = FMT_MAP[dtypes.fp32 if to_dst else (dtypes.bf16 if op.fmt is dtypes.fp32 else op.fmt)]
    bfp = op.fmt in (dtypes.bfp8, dtypes.bfp4)
    total_datums = op.n * 128   # n 8x16 faces
    elem_sz = 4 if to_dst else (1 if op.fmt in (dtypes.bfp8, dtypes.bfp4, dtypes.e4m3) else 2)
    # BFP: one UNPACR per 16x16 face (each has its exponent row group); fp32 -> Dst: 256-datum pieces, or 128 for an odd count
    piece = 256 if bfp or (to_dst and op.n % 2 == 0) else 128 if to_dst else total_datums
    faces = total_datums // piece
    x = piece
    dst_addr_val = (64 + self.layout.dst_base[op.dst.name] * 8 * 16) if to_dst else 64
    cfg_sets = [
      u.in_fmt(fmt_in), u.out_fmt(fmt_out), u.y_dim(1), u.z_dim(faces), u.x_dim(x),
      u.transpose(int(op.xpose)), u.lf8_e4m3(int(op.fmt is dtypes.e4m3)), u.override_fmt(1),
      u.row_stride(16 * elem_sz), u.face_stride(x * elem_sz),
      u.context_in_fmt[0](fmt_in), u.context_out_fmt[0](fmt_out),
      *(f(1) for f in u.disable_zero_compress),
      u.unpack_to_dst[0](int(to_dst)),
    ]
    if unit == 0:
      cfg_sets += [u.add_dst_addr_cntr(1), u.tile_x_dim[0](x), u.dst_addr[0](dst_addr_val)]
      if not to_dst: cfg_sets.append(cfg.MATH.srca_fmt(fmt_out))
    else:
      cfg_sets.append(cfg.MATH.srcb_fmt(fmt_out))
    return unit, to_dst, bfp, faces, x, cfg_sets

  def hoist_loop(self, a: RvAsm, loop: ir.Loop):
    by_unit: dict[int, list[ir.Load]] = {0: [], 1: []}
    def scan(seq: list):
      for op in seq:
        if isinstance(op, ir.Load): by_unit[1 if op.dst is ir.SrcReg.B else 0].append(op)
        elif isinstance(op, ir.Loop): scan(op.body)
        elif isinstance(op, ir.If): scan(op.then_body); scan(op.else_body)
    scan(loop.body)
    for unit, loads in by_unit.items():
      if not loads: continue
      sigs = {
        (isinstance(op.dst, ir.DstBuf), op.fmt, op.n, op.xpose,
         self.layout.dst_base[op.dst.name] if isinstance(op.dst, ir.DstBuf) else -1)
        for op in loads
      }
      if len(sigs) == 1:
        _, to_dst, _, _, _, cfg_sets = self._load_cfg(loads[0])
        self.st.set_cfg(a, *cfg_sets, pre_stall=(isa.Stall.SYNC, isa.Wait.UNPACK1 if unit else isa.Wait.UNPACK0))
        if unit == 0: self.st.set_thd(a, cfg.THREAD.srca_override_addr(int(not to_dst)))
    self.st.loop_enter()

  def emit(self, a: RvAsm, op):
    if isinstance(op, (ir.StallOp, ir.SemOp, ir.BankOp)): emit_sync_op(a, op); return
    assert isinstance(op, ir.Load), f"TRISC0 cannot emit {op}"
    unit, to_dst, bfp, faces, x, cfg_sets = self._load_cfg(op)
    u = cfg.UNPACK[unit]

    self.st.set_cfg(a, *cfg_sets, pre_stall=(isa.Stall.SYNC, isa.Wait.UNPACK1 if unit else isa.Wait.UNPACK0))
    if unit == 0:
      self.st.set_thd(a, cfg.THREAD.srca_override_addr(int(not to_dst)))

    step = 0x11 if (bfp or to_dst) else 0
    def unpack(asm):
      sel = 1 << unit
      asm.tt(isa.SETADCXX(counters=sel, x_end=x - 1, x_start=0))
      asm.tt(isa.SETADCZW(counters=sel, mask=0xF))
      asm.tt(isa.STALLWAIT(stall=isa.Stall.UNPACK, wait=isa.Wait.TRISC_CFG))
      for j in range(faces):
        asm.tt(isa.UNPACR(unpacker=unit, steps=step, per_ctx=1, set_dvalid=int(not to_dst and j + 1 == faces), last=1))
    _transfer(a, op.l1, op.off, self.layout, is_prod=False, cfg_word=u.base_addr[0].word, gpr=4 + unit,
              wait_cond=isa.Wait.UNPACK1 if unit else isa.Wait.UNPACK0,
              name=f"unpack_{unit}_{x}_{faces}_{step}_{int(to_dst)}", issue=unpack)

# ---- TRISC1: FPU ----

class FpuEmitter:
  def __init__(self, layout: Layout, rows: int = 32):
    self.rows = rows
    self.layout = layout
    self.st = StateTracker()

  @staticmethod
  def _am(slot: int, *, srca_incr: int = 0, srca_cr: int = 0, srca_clear: int = 0,
          srcb_incr: int = 0, srcb_cr: int = 0, srcb_clear: int = 0,
          dst_incr: int = 0, dst_cr: int = 0, dst_clear: int = 0, dst_c_to_cr: int = 0,
          fidelity_incr: int = 0, fidelity_clear: int = 0) -> tuple[cfg.Set, ...]:
    am = cfg.ADDR_MOD[slot]
    return (
      am.srca_incr(srca_incr), am.srca_cr(srca_cr), am.srca_clear(srca_clear),
      am.srcb_incr(srcb_incr), am.srcb_cr(srcb_cr), am.srcb_clear(srcb_clear),
      am.dst_incr(dst_incr), am.dst_cr(dst_cr), am.dst_clear(dst_clear), am.dst_c_to_cr(dst_c_to_cr),
      am.fidelity_incr(fidelity_incr), am.fidelity_clear(fidelity_clear),
    )

  def _set_tile32_addrmods(self, a: RvAsm, xpose_a: bool):
    k_step, col_step = (32, 16) if xpose_a else (16, 32)
    if self.rows <= 16:
      # Visit the two column faces of the top half for each K half.
      self.st.set_thd(a, cfg.THREAD.dst_offset(0),
        *self._am(1, srca_incr=k_step, srcb_cr=1, dst_incr=8 if self.rows == 16 else 16),
        *self._am(2, srca_cr=1, srca_incr=col_step, srcb_cr=1, srcb_incr=16, dst_clear=1),
        *self._am(3, srcb_incr=8, dst_incr=8),
        *self._am(5, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_incr=1))
      return
    self.st.set_thd(a,
      cfg.THREAD.dst_offset(0),
      *self._am(1, srca_incr=k_step, srcb_cr=1, dst_incr=8),
      *self._am(2, srca_cr=1, srcb_incr=32, srcb_cr=1, dst_incr=8),
      *self._am(3, srcb_incr=8, dst_incr=8),
      *self._am(4, srca_incr=col_step, srca_cr=1, srcb_incr=48, srcb_cr=1, dst_cr=1),
      *self._am(5, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_incr=1),
    )

  def emit_prologue(self, a: RvAsm):
    self.st.set_cfg(a, cfg.MATH.fp32_dst_acc(1), cfg.MATH.sfpu_fp32_acc(1), cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32))
    self.st.set_thd(a, cfg.THREAD.dst_offset(0))
    if not self.st.misc.get("rwc_init"):
      a.tt(isa.SETRWC(mask=0xF))
      self.st.misc["rwc_init"] = True

  def hoist_loop(self, a: RvAsm, loop: ir.Loop):
    self.emit_prologue(a)
    mm_xposes: set[bool] = set()
    def scan(seq: list):
      for op in seq:
        if isinstance(op, ir.MatmulTile): mm_xposes.add(op.xpose_a)
        elif isinstance(op, ir.Loop): scan(op.body)
        elif isinstance(op, ir.If): scan(op.then_body); scan(op.else_body)
    scan(loop.body)
    if len(mm_xposes) == 1: self._set_tile32_addrmods(a, next(iter(mm_xposes)))
    self.st.loop_enter({"rwc_init": True})

  def emit(self, a: RvAsm, op):
    self.emit_prologue(a)
    if isinstance(op, (ir.StallOp, ir.SemOp, ir.BankOp)): emit_sync_op(a, op); return
    if isinstance(op, ir.Zero):
      a.tt(isa.SETRWC(mask=0xF))  # keep RWCs.Dst == 0 so Blackhole ZEROACC(mode=1) never crosses row 256 half-Dst
      base_face = self.layout.dst_base[op.dst.name]
      if base_face % 2 == 0 and op.n % 2 == 0:
        # mode=1 clears 16-row faces (= two 8x16 faces per instruction); addr_mod=0 keeps RWCs.Dst == 0
        for f16 in range(base_face // 2, (base_face + op.n) // 2):
          a.tt(isa.ZEROACC(mode=1, fp32=1, addr_mod=0, where=f16))
      else:
        for r in range(base_face * 8, (base_face + op.n) * 8):
          a.tt(isa.ZEROACC(mode=0, fp32=1, addr_mod=0, where=r))
    elif isinstance(op, ir.Move):
      a.tt(isa.SETRWC(mask=0xF))
      if isinstance(op.dst, ir.DstBuf) and op.src is ir.SrcReg.A:
        base_row = (self.layout.dst_base[op.dst.name] + op.face0) * 8
        for f in range(op.n):
          a.tt(isa.MOVA2D(src=f * 8, addr_mod=0, rows=2, dst=base_row + f * 8))
      elif isinstance(op.dst, ir.DstBuf) and op.src is ir.SrcReg.B:
        base_row = self.layout.dst_base[op.dst.name] * 8
        for f in range(op.n):
          a.tt(isa.MOVB2D(src=f * 8, addr_mod=0, mode=4, dst=base_row + f * 8))
      elif op.dst is ir.SrcReg.A and isinstance(op.src, ir.DstBuf):
        base_row = self.layout.dst_base[op.src.name] * 8
        for f in range(op.n):
          a.tt(isa.MOVD2A(src=f * 8, addr_mod=0, rows=2, dst=base_row + f * 8))
      elif op.dst is ir.SrcReg.B and isinstance(op.src, ir.DstBuf):
        base_row = self.layout.dst_base[op.src.name] * 8
        for f in range(op.n):
          a.tt(isa.MOVD2B(src=f * 8, addr_mod=0, rows=2, dst=base_row + f * 8))
    elif isinstance(op, ir.MatmulTile):
      # Native 32x32 tile matmul: 16 MVMULs/phase (4 output faces x 2 K halves x 2 8-row halves).
      self._set_tile32_addrmods(a, op.xpose_a)
      base_row = self.layout.dst_base[op.dst.name] * 8
      a.tt(isa.SETRWC(mask=0xF))
      if self.rows <= 8: sequence = (1, 2, 1, 5)
      elif self.rows == 16: sequence = (3, 1, 3, 2, 3, 1, 3, 5)
      else: sequence = (3, 1, 3, 2, 3, 1, 3, 4, 3, 1, 3, 2, 3, 1, 3, 5)
      if self.st.misc.get("mm_replay") == (base_row, op.xpose_a):
        for _ in range(op.fid):
          a.tt(isa.REPLAY(start=0, length=len(sequence), execute=0, record=0))
      else:
        a.tt(isa.REPLAY(start=0, length=len(sequence), execute=1, record=1))
        for am in sequence:
          a.tt(isa.MVMUL(addr_mod=am, dst=base_row))
        for _ in range(op.fid - 1):
          a.tt(isa.REPLAY(start=0, length=len(sequence), execute=0, record=0))
        self.st.misc["mm_replay"] = (base_row, op.xpose_a)
      a.tt(isa.SETRWC(mask=0xF))
    elif isinstance(op, ir.Mvmul):
      # One MVMUL per K tile: SrcB advances 8 rows, SrcA 16; the last of a phase clears both and steps the fidelity
      # phase. SETRWC resets every counter (fidelity included) at the end.
      base_row = self.layout.dst_base[op.dst.name] * 8
      self.st.set_thd(a, *self._am(1, srca_incr=16, srcb_incr=8), *self._am(2, srca_clear=1, srcb_clear=1, fidelity_incr=1))
      self.st.misc.pop("mm_replay", None)
      a.tt(isa.SETRWC(mask=0xF))
      for _ in range(op.fid):
        for t in range(op.n): a.tt(isa.MVMUL(addr_mod=2 if t + 1 == op.n else 1, dst=base_row))
      a.tt(isa.SETRWC(mask=0xF))
    elif isinstance(op, ir.FpuElw):
      fn = {ir.FpuOp.ADD: isa.ELWADD, ir.FpuOp.SUB: isa.ELWSUB, ir.FpuOp.MUL: isa.ELWMUL}[op.op]
      bc = {ir.Broadcast.NONE: isa.Broadcast.NONE, ir.Broadcast.ROW: isa.Broadcast.ROW,
            ir.Broadcast.COL: isa.Broadcast.COLUMN, ir.Broadcast.SCALAR: isa.Broadcast.SCALAR}[op.bcast]
      base_row = self.layout.dst_base[op.dst.name] * 8
      if op.op is ir.FpuOp.MUL:
        # ELWMUL always accumulates. Traverse the source rows once per fidelity phase.
        if not op.acc: self.emit(a, ir.Zero(op.dst, op.n))
        self.st.set_thd(a, *self._am(6, srca_incr=8, srcb_incr=8),
                        *self._am(7, srca_clear=1, srcb_clear=1, fidelity_incr=1))
        a.tt(isa.SETRWC(mask=0xF))
        self.st.misc.pop("mm_replay", None)
        a.tt(isa.REPLAY(start=0, length=op.n, execute=1, record=1))
        for f in range(op.n):
          a.tt(fn(broadcast=bc, addr_mod=7 if f + 1 == op.n else 6, dst=base_row + f * 8))
        for _ in range(3): a.tt(isa.REPLAY(start=0, length=op.n, execute=0, record=0))
        a.tt(isa.SETRWC(mask=0xF))
        return
      # ELWADD/ELWSUB: one pass, stepping SrcA/SrcB 8 rows per 8x16 face, clearing them after the last face.
      self.st.set_thd(a, *self._am(6, srca_incr=8, srcb_incr=8), *self._am(7, srca_clear=1, srcb_clear=1))
      a.tt(isa.SETRWC(mask=0xF))
      for f in range(op.n):
        a.tt(fn(accumulate=int(op.acc), broadcast=bc, addr_mod=7 if f + 1 == op.n else 6, dst=base_row + f * 8))
      a.tt(isa.SETRWC(mask=0xF))
    else:
      raise NotImplementedError(f"FpuEmitter cannot emit {op}")

# ---- TRISC2: Packer ----

MOP_CFG_BASE = 0xFFB80000

class PackEmitter:
  def __init__(self, layout: Layout):
    self.layout = layout
    self.st = StateTracker(fix_stall=(isa.Stall.CFG, isa.Wait.PACK0))
    # Only the pack emitter writes TRISC2 MOP configuration.
    self.fixed_mop: int | None = None

  @staticmethod
  def pacr_count(op: ir.Store) -> int:
    datums = op.datums if isinstance(op.datums, int) else op.n * 128
    return max(1, (datums + 63) // 64)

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
  def _store_cfg(op: ir.Store):
    p, c = cfg.PACK, cfg.PACK.ctx[0]
    n_datums = op.datums if isinstance(op.datums, int) else op.n * 128
    bfp = op.fmt in (dtypes.bfp8, dtypes.bfp4)
    exp_sz = (n_datums + 255) // 256 if bfp else 0
    inv_cfg = [
      c.disable_zero_compress(1), c.in_fmt(cfg.DataFormat.FLOAT32),
      p.read_32b(1), p.y_stride(16 * 4), p.z_stride(256 * 4), p.w_stride(1024 * 4),
      c.pack_per_xy_plane(0), c.pack_reads_per_xy_plane(16), p.edge_mask[0](0xFFFF), p.edge_mode(0),
      p.row_set_select(0), p.row_set_mapping[0](0),
    ]
    var_cfg = [
      c.out_fmt(FMT_MAP[op.fmt]), p.lf8_e4m3(int(op.fmt is dtypes.e4m3)),
      c.exp_section_size(exp_sz), c.l1_acc(int(op.acc)), c.disable_pack_zero_flags(int(op.acc)),
    ]
    m = cfg.PACK_ADDR_MOD
    thd = [m[0].ysrc_incr(4), m[0].ydst_incr(4), m[1].ysrc_clear(1), m[1].ydst_clear(1), m[1].zsrc_clear(1)]
    return inv_cfg, var_cfg, thd, (op.fmt, op.acc, exp_sz)

  def hoist_loop(self, a: RvAsm, loop: ir.Loop):
    stores: list[ir.Store] = []
    def scan(seq: list):
      for op in seq:
        if isinstance(op, ir.Store): stores.append(op)
        elif isinstance(op, ir.Loop): scan(op.body)
        elif isinstance(op, ir.If): scan(op.then_body); scan(op.else_body)
    scan(loop.body)
    keep_mop = self.fixed_mop
    if stores:
      inv_cfg, var_cfg, thd, sig0 = self._store_cfg(stores[0])
      all_same = all(self._store_cfg(st)[3] == sig0 for st in stores[1:])
      hoist_cfg = inv_cfg + var_cfg if all_same else inv_cfg
      self.st.set_cfg(a, *hoist_cfg, pre_stall=(isa.Stall.CFG, isa.Wait.PACK0))
      self.st.set_thd(a, *thd)
      if keep_mop is None:
        mops = {self.pacr_count(st) for st in stores} - {1}
        if len(mops) == 1:
          keep_mop = next(iter(mops))
          self._ensure_pacr_mop(a, keep_mop)
    self.st.loop_enter({"mop_n": keep_mop} if keep_mop is not None else None)

  def emit(self, a: RvAsm, op):
    if isinstance(op, (ir.StallOp, ir.SemOp, ir.BankOp)): emit_sync_op(a, op); return
    assert isinstance(op, ir.Store), f"TRISC2 cannot emit {op}"
    if op.edge is None: self._pack(a, op); return
    # Edge store: the last face is packed on its own with column mask `edge` (masked columns are written as zeros).
    assert op.datums is None and op.fmt not in (dtypes.bfp8, dtypes.bfp4, dtypes.e4m3), f"edge mask on {op}"
    if op.n > 1: self._pack(a, dataclasses.replace(op, n=op.n - 1, edge=None))
    self._pack(a, dataclasses.replace(op, n=1, off=op.off + (op.n - 1) * 128 * op.fmt.itemsize, edge=None), op.n - 1, op.edge)

  def _pack(self, a: RvAsm, op: ir.Store, face0: int = 0, edge: ir.Scalar | None = None):
    c, p = cfg.PACK.ctx[0], cfg.PACK
    inv_cfg, var_cfg, thd, _ = self._store_cfg(op)
    if isinstance(edge, int): inv_cfg = [s if s.field is not p.edge_mask[0] else p.edge_mask[0](edge) for s in inv_cfg]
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
      a.tt(isa.WRCFG(gpr=EDGE_GPR, wide=0, word=p.edge_mask[0].word))
      a.tt(isa.NOP()); a.tt(isa.NOP())
      self.st.cfg.pop(p.edge_mask[0], None)   # value unknown from here on

    dst_row = (self.layout.dst_base[op.src.name] + face0) * 8
    a.tt(isa.SETADC(counters=isa.Adc.PACK, channel=0, dim=3, value=dst_row // 64))
    a.tt(isa.SETADC(counters=isa.Adc.PACK, channel=0, dim=1, value=dst_row % 64))
    n_pacr = self.pacr_count(op)
    if n_pacr >= 2 and self.fixed_mop != n_pacr: self._ensure_pacr_mop(a, n_pacr)
    def pack(asm):
      asm.tt(isa.SETADCXX(counters=isa.Adc.PACK, x_end=15, x_start=0))
      asm.tt(isa.SETADCXY(counters=isa.Adc.PACK, mask=0x9))
      asm.tt(isa.SETADCZW(counters=isa.Adc.PACK, mask=0x5))
      asm.tt(isa.STALLWAIT(stall=isa.Stall.CFG, wait=isa.Wait.PACK0))
      asm.tt(isa.MOP(template=1) if n_pacr >= 2 else isa.PACR(addr_mod=1, last=1))
    _transfer(a, op.l1, op.off, self.layout, is_prod=True, cfg_word=c.l1_dest_addr.word, gpr=6,
              wait_cond=isa.Wait.PACK0, name=f"pack_{int(n_pacr >= 2)}", issue=pack)
