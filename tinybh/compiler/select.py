import itertools
from dataclasses import dataclass, replace

from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt
from tinybh.dtype import DType, dtypes

from . import lregs as lr
from .uop import MATH, TX, Base, DstCoord, Row, Val


def fmt(dt):
  return {dtypes.f32: "float", dtypes.tf32: "float", dtypes.bf16: "bfloat16", dtypes.f16: "half", dtypes.i32: "int", dtypes.u32: "uint"}.get(dt, dt.name)


@dataclass(frozen=True)
class InstPlan:
  kind: str
  cfg: tuple = ()
  setup: tuple = ()
  body: tuple = ()
  release: int = 0
  inplace: bool = False
  uses_sfpu: bool = False
  # Semantic metadata preserved for VIZ and Stage 2 formal lifting:
  fidelity: int | None = None
  source: DType | None = None
  target: DType | None = None
  expr: lr.LaneExpr | None = None
  origins: tuple = ()
  approx: tuple = ()
  relu: bool = False
  accumulate: Val | None = None
  # Optional SFPU vector loop parameters: (stride, drain, lane_lreg)
  repeat: tuple[int, int, int | None] | None = None

  def __repr__(self):
    if self.fidelity is not None:
      return f"{self.kind} fidelity={self.fidelity} release={('-', 'A', 'B', 'AB')[self.release]}"
    if self.source is not None and self.target is not None:
      return f"{self.kind} {self.source.name}->{self.target.name}"
    if self.repeat is not None:
      return f"{self.kind} ({len(self.body)} SFPU instructions)"
    return self.kind


def _dst_format(x):
  return tt.SfpuFormat.INT32 if x.dtype in (dtypes.i32, dtypes.u32, dtypes.bool) else tt.SfpuFormat.FP32


def _load_format(x, dst):
  # INT32_ALL loads the same 32 bits but ignores whole-face Dst increments.
  return tt.SfpuFormat.INT32_ALL if x.faces != dst.faces else _dst_format(x)


def _mem(op, reg, x, off):
  return TX(op(lreg=reg, format=_dst_format(x)), tt.SfpuMem.addr, Row(x, off))


def _vector_plan(kind, body):
  return InstPlan(kind, cfg=(cfg.MATH.fp32_dst_acc(1),), body=tuple(body), uses_sfpu=True)


def copy_plan(src, dst):
  return _stack_plan((src,), dst)


def _stack_plan(xs, out):
  body = []
  for k, x in enumerate(xs):
    for i in range(x.faces):
      for j in range(0, max(x.rows, 4), 2):
        off = i * 16 + j
        body.append(_mem(tt.SFPLOAD, 0, x, off))
        body.append(_mem(tt.SFPSTORE, 0, out, k * x.faces * 16 + off))
  return _vector_plan("copy" if len(xs) == 1 else "stack", body)


def _fold_lanes(combine):
  # Fold eight lanes at a time into LReg 0, rotating through LReg 1.
  for n in (1, 2, 4):
    for i in range(n):
      yield tt.SFPSHFT2(src=int(i != 0), dest=1, mode=3)
    yield combine


def _broadcast_plan(op):
  (x,), (out,), (row, col) = op.src, op.dst, op.arg
  body = []
  for i in range(x.faces):
    start = 16 * i
    if col is not None:
      # Only load the even or odd half containing the requested column.
      # Zero other lanes, then duplicate its bits within each eight-lane row.
      # L15 holds twice the lane number. Match modulo 16 for each row.
      body += [
        tt.SFPIADD(src=15, imm=-(col & 14) & 15, dest=2, mode=5),
        tt.SFPLOADI(lreg=3, mode=tt.LoadImm.USHORT, imm=14),
        tt.SFPAND(src=3, dest=2),
      ]
      groups = range(0, x.rows, 4) if row is None else (row & ~3,)
      for j in groups:
        body += [
          _mem(tt.SFPLOAD, 0, x, start + j + 2 * (col % 2)),
          tt.SFPENCC(imm=1, mode=2),
          tt.SFPSETCC(src=2, mode=2),
          tt.SFPMOV(src=9, dest=0),
          tt.SFPENCC(imm=0, mode=2),
        ]
        body.extend(_fold_lanes(tt.SFPOR(src=1, dest=0)))
        if row is None:
          body.extend(_mem(tt.SFPSTORE, 0, out, start + j + h) for h in (0, 2))
      if row is None:
        continue
    # Transposing four copies of each half duplicates the chosen row.
    for base in ((0, 4) if col is None else (0,)):
      if col is None:
        body.append(_mem(tt.SFPLOAD, base, x, start + (row & ~3) + base // 2))
      body.extend(tt.SFPMOV(src=base, dest=base + k) for k in (1, 2, 3))
    body.append(tt.SFPTRANSP())
    for j in range(0, 16, 2):
      reg = row % 4 + (2 * (j % 4) if col is None else 0)
      body.append(_mem(tt.SFPSTORE, reg, out, start + j))
  return _vector_plan(f"broadcast row={row} col={col}", body)


def _zeroacc_plan(out):
  zero = tt.ZEROACC(mode=1, fp32=1)
  body = tuple(TX(zero, tt.ZeroAcc.where, DstCoord(out, "face", i)) for i in range(out.faces))
  return InstPlan("zeroacc", cfg=(cfg.MATH.fp32_dst_acc(1),), body=body)


def _widen_plan(op, source_dt):
  x, y = op.src[0], op.dst[0]
  sets = (cfg.MATH.fp32_dst_acc(1),)
  if op.scope and x.rows == 16:
    # Step both operands in hardware. The last move resets the counters
    # before releasing SrcA, so a full tile fits in one MOP template.
    sets += cfg.addr_mod_sets(1, srca_incr=8, dst_incr=8)
    sets += cfg.addr_mod_sets(2, srca_clear=1, dst_clear=1)
    body = [TX(tt.MOVA2D(rows=2, addr_mod=1), tt.MovSrcDst.dst, Row(y))] * (2 * x.faces - 1)
    body.append(TX(tt.MOVA2D(rows=2, addr_mod=2), tt.MovSrcDst.dst, Row(y)))
  else:
    sets += cfg.addr_mod_sets(0)
    body = [
      TX(tt.MOVA2D(src=16 * i + j, rows=2), tt.MovSrcDst.dst, Row(y, 16 * i + j))
      for i in range(x.faces)
      for j in range(0, x.rows, 8)
    ]
  body.append(tt.SETRWC(release=1))
  return InstPlan(
    "widen",
    cfg=sets,
    body=tuple(body),
    release=1,
    source=source_dt,
    target=dtypes.f32,
  )


def _unpack_plan(op):
  x, y = op.src[0], op.dst[0]
  if fmt(x.dtype) not in cfg.DTYPE_FMT:
    raise TypeError(f"unsupported unpack format {x.dtype}")
  target_dt = dtypes.tf32 if y.space != "Dst" and x.dtype is dtypes.f32 else x.dtype
  unit, direct = int(y.space == "B"), y.space == "Dst"
  up, adc = cfg.UNPACK[unit], (tt.Adc.UNPACK0, tt.Adc.UNPACK1)[unit]
  f = cfg.DTYPE_FMT[fmt(x.dtype)]
  count = max(i for i in range(1, 5) if x.faces % i == 0) if x.rows == 16 else 1
  if x.pitch != 1:
    if direct or f.bfp_face_bytes or x.rows != 16 or x.pitch > 255:
      raise ValueError("unsupported unpack stride")
    count = 1
  n, pieces = count * x.rows * 16, x.faces // count
  if f.bfp_face_bytes and pieces > 1:
    raise ValueError("BFP unpack requires one group")
  target = cfg.DF.TF32 if target_dt is dtypes.tf32 else cfg.DTYPE_FMT[fmt(target_dt)].l1_fmt
  size = 2 if target in (cfg.DF.FLOAT16, cfg.DF.FLOAT16_B) else f.itemsize
  sets = [
    up.in_fmt(f.l1_fmt),
    up.out_fmt(target),
    up.context_in_fmt[0](f.l1_fmt),
    up.context_out_fmt[0](target),
    up.lf8_e4m3(f.lf8_e4m3),
    up.x_dim(n),
    up.y_dim(x.pitch),
    up.z_dim(pieces),
    up.w_dim(0),
    up.transpose(int(op.arg == "transpose")),
    up.row_stride(16 * size),
    up.face_stride((n if pieces == 1 else count * 256) * size),
    up.unpack_to_dst[0](direct),
  ]
  body = []
  if unit == 0:
    sets += [
      up.tile_x_dim[0](n),
      up.tileize_mode(0),
      up.tileize_row_pitch(0),
      cfg.THREAD.srca_override_addr(not direct),
    ]
    if direct:
      sets.append(up.w_stride(16 * 256 * size))
      body.append(Base(up.dst_addr[0], y))
    else:
      sets.append(up.dst_addr[0](64))
  body.append(Base(up.base_addr[0], x))
  body += [
    tt.SETADCZW(counters=adc, mask=15),
    tt.SETADCXY(counters=adc, mask=11),
    tt.SETADCXX(counters=adc, x_end=n - 1),
  ]
  for i in range(pieces):
    last = i == pieces - 1
    body.append(tt.UNPACR(unpacker=unit, steps=0 if last else 0x11, per_ctx=1, set_dvalid=int(last and not direct), last=1))
  return InstPlan(op.arg, cfg=tuple(sets), body=tuple(body), source=x.dtype, target=target_dt)


def pack_plan(x, y, relu, accumulate=None, *, start=0):
  if y.dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16, dtypes.fp8e4m3, dtypes.i32, dtypes.u32, *dtypes.bfps):
    raise TypeError("unsupported pack format")
  is_int = y.dtype in (dtypes.i32, dtypes.u32)
  if is_int and (x.dtype not in (dtypes.i32, dtypes.u32) or relu or accumulate is not None):
    raise TypeError("integer pack requires i32/u32 Dst without relu or L1 accumulation")
  if y.dtype in dtypes.bfps and (y.row_major or x.rows != 16 or x.faces > 4):
    raise ValueError("BFP pack needs one group of up to four full tiled faces")
  if cfg.pack_write_bytes(x.faces * x.rows * 16, fmt(x.dtype), fmt(y.dtype), accumulates=accumulate is not None) > y.nbytes:
    raise ValueError("pack overrun")
  pk, pc, adc = cfg.PACK, cfg.PACK.ctx[0], tt.Adc.PACK
  of = cfg.DTYPE_FMT[fmt(y.dtype)]
  # E4M3 is a late conversion from FP16. Narrow the FP32 exponent
  # in the packer and index Dst in units of the intermediate format.
  width = 2 if of.lf8_e4m3 else 4
  sets = (
    pk.row_set_select(0),
    pk.face_set_en(0),
    pc.in_fmt(cfg.DF.INT32 if is_int else cfg.DF.FLOAT16 if of.lf8_e4m3 else cfg.DF.FLOAT32),
    pc.out_fmt(of.l1_fmt),
    pk.lf8_e4m3(of.lf8_e4m3),
    pk.round_10b(int(y.dtype in (dtypes.f16, dtypes.fp8e4m3))),
    pk.read_unsigned(0),
    pc.exp_section_size(x.faces if of.bfp_face_bytes else 0),
    pc.disable_pack_zero_flags(int(accumulate is not None)),
    pk.read_32b(1),
    pk.y_stride(16 * width),
    # For a strip, W selects its first face and Z steps by groups of four.
    pk.z_stride(width * (1024 if y.row_major else 256)),
    pk.w_stride(width * (256 if y.row_major else 1024)),
    cfg.MATH.relu_mode(relu),
    cfg.MATH.relu_threshold(0),
    pk.l1_z_stride(0),
    cfg.PACK_ADDR_MOD[0].ysrc_incr(0 if y.row_major else 4),
    cfg.PACK_ADDR_MOD[0].ydst_incr(0 if y.row_major else 4),
    cfg.PACK_ADDR_MOD[2].ysrc_clear(int(not y.row_major)),
    cfg.PACK_ADDR_MOD[2].ysrc_incr(int(y.row_major)),
    cfg.PACK_ADDR_MOD[2].zsrc_incr(int(not y.row_major)),
    cfg.PACK_ADDR_MOD[2].zsrc_clear(int(y.row_major and x.faces > 4)),
  )
  if accumulate is None or accumulate.op == "const":
    sets += (pc.l1_acc(0 if accumulate is None else accumulate.arg),)
  w_start = TX(tt.SETADC(counters=adc, dim=3), tt.SetAdc.value, DstCoord(x, "face" if y.row_major else "w"))
  body = [
    Base(pc.l1_dest_addr, y),
    tt.SETADCXX(counters=adc, x_end=15),
    tt.SETADCXY(counters=adc, mask=11),
    tt.SETADCZW(counters=adc, mask=5) if y.row_major else TX(tt.SETADCZW(counters=adc, mask=5), tt.AdcZW.ch0_z, DstCoord(x, "z")),
    w_start,
    tt.SETADC(counters=adc, channel=1, dim=3),
  ]
  if y.row_major:
    # A strided PACR cannot cross an aligned group of four Dst faces.
    # Peel the first partial group, then let Z walk the full groups.
    first = 4 - start
    if x.faces > first:
      sets += (cfg.PACK_ADDR_MOD[3].zsrc_incr(1),)
    for row in range(x.rows):
      if start and x.faces > first:
        body.append(tt.PACR(strided=1, rows=(1 << first) - 1, addr_mod=0))
        body.append(TX(tt.SETADC(counters=adc, dim=3), tt.SetAdc.value, DstCoord(x, "face", first)))
      for i in range(first if start and x.faces > first else 0, x.faces, 4):
        end = i + 4 >= x.faces
        last = end and row + 1 == x.rows
        body.append(tt.PACR(strided=1, rows=(1 << min(4, x.faces - i)) - 1, addr_mod=1 if last else 2 if end else 3, last=int(last)))
      if start and x.faces > first and row + 1 < x.rows:
        body.append(w_start)
    return InstPlan("pack", cfg=sets, body=tuple(body), source=x.dtype, target=y.dtype, relu=relu, accumulate=accumulate)
  for i in range(x.faces):
    for j in range(0, x.rows, 4):
      last = i == x.faces - 1 and j + 4 >= x.rows
      body.append(
        tt.PACR(rows=(1 << min(x.rows, 4)) - 1, addr_mod=1 if last else 2 if x.rows < 16 and j + 4 >= x.rows else 0, last=int(last))
      )
  return InstPlan("pack", cfg=sets, body=tuple(body), source=x.dtype, target=y.dtype, relu=relu, accumulate=accumulate)


def _matrix_plan(op, release):
  b, a = op.src[-2:]
  (out,) = op.dst
  half = 2 if out.rows > 8 else 1
  af, bf = fmt(a.dtype), fmt(b.dtype)
  if cfg.DTYPE_FMT[af].exp_bits != cfg.DTYPE_FMT[bf].exp_bits:
    raise ValueError("incompatible source exponents")
  best, incr = cfg.fidelity_plan(af, bf)
  phases = best if op.arg.fidelity is None else op.arg.fidelity
  if type(phases) != int or not 1 <= phases <= 4:
    raise ValueError("fidelity must be 1..4")
  sets = (cfg.MATH.fp32_dst_acc(1),)
  if op.arg.kind == "add":
    sets += cfg.addr_mod_sets(1, srca_incr=8, srcb_incr=8, dst_incr=8)
    sets += cfg.addr_mod_sets(2, srca_clear=1, srcb_clear=1, dst_clear=1, fidelity_clear=1)
    body = [TX(tt.ELWADD(addr_mod=1), tt.Elw.dst, Row(out))] * (2 * out.faces)
  else:
    if out.rows == 4:
      raise NotImplementedError("4-row matrix multiply requires GAPOOL")
    sets += cfg.mvmul_addr_sets(max(phases, 2), half, incr)
    # Advance by one half, SrcA face, SrcB face or fidelity phase.
    step = {i: TX(tt.MVMUL(addr_mod=i), tt.MvMul.dst, Row(out)) for i in (3, 4, 5, 6)}
    row = ([step[4], step[5]] if half == 2 else [step[5]]) * a.faces
    row[-1] = step[3]
    body = row * b.faces
    body[-1] = step[6]
    body *= phases
  last = body[-1]
  body[-1] = replace(last, word=last.word.replace(addr_mod=2, release=release))
  return InstPlan(op.arg.kind, cfg=sets, body=tuple(body), release=release, inplace=op.arg.kind == "mma", fidelity=phases)


def _hoist_pack_rounding(ops):
  # BF16 stores insert an explicit deterministic SFPU round. When the
  # packed value is captured, round it once before the first store. Only
  # move a leading conversion, so its live range crosses no other work.
  ops = list(ops)
  for i, loop in enumerate(ops):
    if loop.kind != "RANGE" or loop.arg.bound.vmin == 0 or i + 2 >= len(ops):
      continue
    op, pack = ops[i + 1:i + 3]
    if (op.kind != "MAP" or not isinstance(op.arg, str) or op.arg != "round_bf16" or pack.kind != "PACK"
        or pack.src[0] is not op.dst[0] or op.src[0].scope == op.scope or op.src[0].offset.op != "const"):
      continue
    rounded = replace(op.dst[0], scope=loop.scope)
    ops[i] = replace(op, scope=loop.scope, dst=(rounded,))
    ops[i + 1] = loop
    ops[i + 2] = replace(pack, src=(rounded, *pack.src[1:]))
  return ops


def select(p):
  ops_in = _hoist_pack_rounding(p.ops)
  selected = {}
  users = {}
  for o in ops_in:
    for x in o.src:
      users.setdefault(x.id, []).append(o)

  def virtual_zero(x):
    # ZEROACC clears validity bits. SFPU loads bypass those bits and would read stale data.
    if len(users.get(x.id, ())) != 1:
      return False
    (user,) = users[x.id]
    if user.scope != x.scope or not any(a is x for a in user.src):
      return False
    if user.kind == "FPU":
      return user.arg.kind == "mma" and user.src[0] is x
    if user.kind == "RANGE" and user.arg.bound.vmin > 0:
      a = next(a for v, a in zip(user.src, user.dst) if v is x)
      if len(users.get(a.id, ())) != 1:
        return False
      (body,) = users[a.id]
      return body.kind == "FPU" and body.arg.kind == "mma" and body.src[0] is a and body.scope == user.scope + (user.id,)
    return False

  following = {(op.id, key): nxt for key, uses in users.items() for op, nxt in itertools.pairwise(uses)}
  banks, ops = {}, []

  for op in ops_in:
    if op.kind == "MOVE" and op.arg == "widen":
      src = banks.pop("A", None)
      if src is None or src.dst[0] is not op.src[0]:
        raise ValueError("expected current SrcA")
      selected[op.id] = _widen_plan(op, selected[src.id].target or src.dst[0].dtype)
    elif op.kind == "MOVE":
      (x,) = op.dst
      if x.space in ("A", "B"):
        if x.space in banks:
          raise ValueError(f"{op.origin}: overwriting live Src{x.space}")
        if x.id not in users:
          raise ValueError(f"{op.origin}: unused Src{x.space} would leave DValid set")
        banks[x.space] = op
      selected[op.id] = _unpack_plan(op)
    elif op.kind == "PACK":
      selected[op.id] = pack_plan(op.src[0], op.dst[0], *op.arg)
    elif op.kind == "MAP":
      if isinstance(op.arg, str) and op.arg == "zero" and virtual_zero(op.dst[0]):
        selected[op.id] = _zeroacc_plan(op.dst[0])
    elif op.kind == "BCAST":
      selected[op.id] = _broadcast_plan(op)
    elif op.kind == "STACK":
      selected[op.id] = _stack_plan(op.src, op.dst[0])
    elif op.kind == "REDUCE":
      selected[op.id] = _reduce_plan(op)
    elif op.kind == "FPU":
      release = 0
      for x, bit in zip(op.src[-2:], (2, 1)):
        if x.space not in banks or banks[x.space].dst[0] is not x:
          raise ValueError(f"{op.origin}: expected current Src{x.space} handle")
        if (op.id, x.id) not in following:
          release |= bit
          del banks[x.space]
      selected[op.id] = _matrix_plan(op, release)
    elif banks and op.kind in ("RANGE", "IF", "END", "ELSE"):
      raise ValueError(f"{op.origin}: bank lifetime crosses control boundary")
    if op.role == MATH or op.kind in ("MOVE", "PACK"):
      for x in (*op.src, *op.dst):
        if x.space == "Dst" and x.dtype is not dtypes.f32:
          if op.kind in ("MOVE", "PACK") and x.dtype in (dtypes.i32, dtypes.u32):
            continue
          if op.kind not in ("MAP", "STACK"):
            raise TypeError("current Dst path requires f32")
        if x.valid and op.kind in ("FPU", "PACK"):
          raise NotImplementedError("mask padded faces before FPU or PACK")
    ops.append(replace(op, arg=selected[op.id]) if op.id in selected else op)
  return replace(p, stage="select", ops=tuple(_fuse(ops, users)))


def _expr(kind, args):
  if isinstance(kind, lr.LaneExpr):
    return lr.map_lane(kind, lambda u, _: args[u.slot] if isinstance(u, lr.LParam) else u)
  if kind == "zero":
    return lr.LConst(0.0)
  return lr.LUnary(kind, args[0], dtypes.f32)


def _to_symbolic_sfpu(words, sources, dst):
  out = []
  for w in words:
    if isinstance(w, tt.SfpuMem):
      slot, delta = divmod(w.addr, 16)
      ref = sources[slot] if w.op == tt.TensixOp.SFPLOAD else dst
      out.append(TX(w, tt.SfpuMem.addr, Row(ref, delta)))
    else:
      out.append(w)
  return tuple(out)


def _simple_map(expr, sources, dst):
  if isinstance(expr, lr.LConst) and expr.dtype is dtypes.f32 and lr.bits(expr.val, expr.dtype) == 0:
    return (_mem(tt.SFPSTORE, tt.LReg.ZERO, dst, 0),), 2
  if not dtypes.is_float(expr.dtype):
    return None
  match expr:
    case lr.LBinary("mul", a, b):
      args = a, b, tt.LReg.ZERO
    case lr.LBinary("add", lr.LBinary("mul", a, b), c) | lr.LBinary("add", c, lr.LBinary("mul", a, b)):
      args = a, b, c
    case lr.LBinary("add", a, b):
      args = tt.LReg.ONE, a, b
    case _:
      return None
  regs = {}
  for x in args:
    if isinstance(x, lr.LParam):
      regs.setdefault(x, len(regs))
    elif not isinstance(x, tt.LReg):
      return None
  # One LReg per distinct input, in first-use order. Overwrite the first
  # input with the result, then store it after the second MAD issues.
  body = []
  for x, r in regs.items():
    src = sources[x.slot]
    fmt = _load_format(src, dst)
    for base, off in ((0, 0), (len(regs), 2)):
      body.append(TX(tt.SFPLOAD(lreg=base + r, format=fmt), tt.SfpuMem.addr, Row(src, off)))
  for base in (0, len(regs)):
    a, b, c = (base + regs[x] if isinstance(x, lr.LParam) else x for x in args)
    body.append(tt.SFPMAD(a=a, b=b, c=c, dest=base))
  body.extend((_mem(tt.SFPSTORE, 0, dst, 0), _mem(tt.SFPSTORE, len(regs), dst, 2)))
  return tuple(body), 4


def _lane_group(group, inplace):
  sources, env = [], {}
  for o in group:
    for x in o.src:
      if id(x) not in env:
        # Materialized predicates are stored as zero/one words between maps.
        env[id(x)] = lr.LParam(len(sources), dtypes.i32) != 0 if x.dtype is dtypes.bool else lr.LParam(len(sources), x.dtype)
        sources.append(x)
    expr = env[id(o.dst[0])] = _expr(o.arg, [env[id(x)] for x in o.src])
  names = tuple(o.arg if isinstance(o.arg, str) else "custom" for o in group)
  name = " -> ".join(names)
  dst = o.dst[0]
  if simple := _simple_map(expr, sources, dst):
    body, stride = simple
    setup, approx, drain, lane = (), (), 0, None
  else:
    approx = tuple(u.op for u in lr.iter_lane(expr) if isinstance(u, lr.LUnary) and u.op.endswith("_fast"))
    if inplace and len(group) == 1 and (macro := lr.sfpu_macro_for(name, dst.rows)):
      setup, raw_words, drain = lr.macro_words(macro)
      stride, lane = 2 * macro.span, None
    else:
      stored = lr.where(expr, 1, 0) if expr.dtype is dtypes.bool else expr
      formats = [_load_format(x, dst) for x in sources]
      compiled = lr.compile_sfpu(stored, [i * 16 for i in range(len(sources))], formats, [0], _dst_format(dst))
      pair = lr.interleave2(compiled) if len(sources) < 64 and compiled.lane is None else None
      raw_words = tuple(tt.insert_sfp_nops(pair or compiled.body, cyclic=True))
      setup = tuple(tt.insert_sfp_nops(compiled.setup))
      stride, drain, lane = (4 if pair else 2), 0, compiled.lane
    body = _to_symbolic_sfpu(raw_words, sources, dst)
  sets = [cfg.MATH.fp32_dst_acc(1)]
  if any(x.faces != dst.faces for x in sources):
    sets.extend(cfg.addr_mod_sets(7, dst_incr=16))
  elif dst.rows == 16 and lane is None and len(body) * dst.faces * 16 // stride >= 48 and len(body) > 1:
    sets.extend(cfg.addr_mod_sets(7, dst_incr=stride))
  plan = InstPlan(
    name,
    cfg=tuple(sets),
    setup=setup,
    body=body,
    uses_sfpu=True,
    expr=expr,
    origins=tuple(x.origin for x in group),
    approx=approx,
    repeat=(stride, drain, lane),
  )
  return replace(o, src=tuple(sources), arg=plan)


def _fuse(ops, users):
  def compile_group(group):
    first = group[0]
    x = first.src[0] if len(first.src) == 1 else None
    inplace = (
      x is not None and x.offset.op == "const" and not x.offset.arg and x.scope == first.scope and users[x.id][-1].id == first.id
    )
    try:
      yield _lane_group(group, inplace)
    except lr.SFPUError:
      if len(group) == 1:
        raise
      mid = len(group) // 2
      yield from compile_group(group[:mid])
      yield from compile_group(group[mid:])

  group = []
  for o in ops:
    candidate = o.kind == "MAP" and not isinstance(o.arg, InstPlan)
    if group:
      prev = group[-1].dst[0]
      # Compute a shared face once, outside the loop that broadcasts it.
      if not candidate or prev.faces != o.dst[0].faces or len(users.get(prev.id, ())) != 1 or not any(x is prev for x in o.src):
        yield from compile_group(group)
        group = []
    if candidate:
      group.append(o)
    else:
      yield o
  if group:
    yield from compile_group(group)


def _mad(d, a, b, c, mode=0):
  return tt.SFPMAD(a=a, b=b, c=c, dest=d, mode=mode)


def _col_plan(x, out, maximum):
  # Reduce equal lanes across four-row groups. Transposing four copies of
  # that vector then puts the remaining rows in separate registers.
  def combine(reg):
    return tt.SFPSWAP(src=reg, dest=0, mode=9) if maximum else _mad(0, 10, 0, reg)

  body = []
  for i in range(x.faces):
    for h in (0, 2):
      off = 16 * i + h
      body.append(_mem(tt.SFPLOAD, 0, x, off))
      for row in range(4, x.rows, 4):
        body.extend((_mem(tt.SFPLOAD, 1, x, off + row), combine(1)))
      body.extend(tt.SFPMOV(src=0, dest=k) for k in (1, 2, 3))
      body.append(tt.SFPTRANSP())
      body.extend(combine(k) for k in range(1, min(x.rows, 4)))
      body.append(_mem(tt.SFPSTORE, 0, out, off))
  return _vector_plan("col_max" if maximum else "col_sum", body)


def _reduce_plan(op):
  (x,), (out,), kind = op.src, op.dst, op.arg
  if kind in ("col_sum", "col_max"):
    return _col_plan(x, out, kind == "col_max")
  full = kind in ("sum_all", "max_all")
  if full and x.rows != 1:
    raise ValueError("sum(over=all) expects row faces")
  if x.valid and (not full or len(x.shape) != 2 or x.valid[0] != 1):
    raise ValueError("partial reduction requires a single logical row")

  def combine():
    return tt.SFPSWAP(src=1, dest=0, mode=9) if kind in ("row_max", "max_all") else _mad(0, 10, 0, 1)

  raw = []
  for i in range(x.faces if full else 1):
    live = min(16, x.valid[1] - 16 * i) if x.valid else 16
    if live <= 0:
      break
    for h in range(2):
      reg = int(i > 0 or h > 0)
      raw.append(tt.SFPLOAD(lreg=reg, format=tt.SfpuFormat.FP32, addr=16 * i + 2 * h))
      if live < 16:
        raw += [
          tt.SFPIADD(src=15, imm=h, dest=2, mode=5),
          tt.SFPLOADI(lreg=3, mode=tt.LoadImm.USHORT, imm=15),
          tt.SFPAND(src=3, dest=2),
          tt.SFPLOADI(lreg=3, mode=tt.LoadImm.USHORT, imm=live),
          tt.SFPENCC(imm=1, mode=2),
          tt.SFPLE(src=2, dest=3, mode=1),
          tt.SFPLOADI(lreg=reg, mode=tt.LoadImm.FLOATB, imm=0xFF80) if kind == "max_all" else tt.SFPMOV(src=9, dest=reg),
          tt.SFPENCC(imm=0, mode=2),
        ]
      if reg:
        raw.append(combine())
  raw.extend(_fold_lanes(combine()))
  per_chunk = tt.insert_sfp_nops(raw, cyclic=True)
  body = []
  for i in range(out.faces):
    for j in range(0, out.rows, 4):
      off = 16 * i + j
      for w in per_chunk:
        if isinstance(w, tt.SfpuMem):
          body.append(TX(w, tt.SfpuMem.addr, Row(x, off + w.addr)))
        else:
          body.append(w)
      for h in (0, 2):
        body.append(TX(tt.SFPSTORE(format=tt.SfpuFormat.FP32), tt.SfpuMem.addr, Row(out, off + h)))
  return _vector_plan(kind, body)
