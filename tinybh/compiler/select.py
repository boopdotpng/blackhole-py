"""Select bank lifetimes, fidelity, SFPU fusion, and unified relocatable CFG/TX instruction plans."""

import itertools
from dataclasses import dataclass, replace

from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt
from tinybh.dtype import DType, dtypes

from . import lregs as lr
from .hazard import validate
from .uop import CFG, MATH, PACK, RELEASE, TX, UNPACK, Base, DstCoord, Row


def fmt(dt):
  return {dtypes.f32: "float", dtypes.tf32: "float", dtypes.bf16: "bfloat16", dtypes.f16: "half"}.get(dt, dt.name)


@dataclass(frozen=True)
class InstPlan:
  """Unified TRISC instruction plan produced by select (both compiler-generated and inline tx.*)."""

  kind: str
  cfg: tuple = ()
  dyn_cfg: tuple = ()
  setup: tuple = ()
  body: tuple = ()
  release: int = 0
  inplace: bool = False
  custom: bool = False
  uses_sfpu: bool = False
  # Semantic metadata preserved for VIZ and Stage 2 formal lifting:
  fidelity: int | None = None
  source: DType | None = None
  target: DType | None = None
  expr: lr.LaneExpr | None = None
  origins: tuple = ()
  approx: tuple = ()
  # Optional SFPU vector loop parameters: (stride, drain, lane_lreg)
  repeat: tuple[int, int, int | None] | None = None

  def __repr__(self):
    if self.custom:
      rel = f" release={('-', 'A', 'B', 'AB')[self.release]}" if self.release else ""
      return f"tx.{self.kind}{rel} ({len(self.body)} items)"
    if self.fidelity is not None:
      return f"{self.kind} fidelity={self.fidelity} release={('-', 'A', 'B', 'AB')[self.release]}"
    if self.source is not None and self.target is not None:
      return f"{self.kind} {self.source.name}->{self.target.name}"
    if self.repeat is not None:
      return f"{self.kind} ({len(self.body)} SFPU instructions)"
    return self.kind


def copy_plan(src, dst):
  """Dst-to-Dst copy plan inserted by place._coalesce for live inputs or parallel yields."""
  body = []
  for i in range(dst.faces):
    for j in range(0, max(dst.rows, 4), 2):
      off = i * 16 + j
      body.append(TX(tt.SFPLOAD, (("lreg", 0), ("format", tt.SfpuFormat.FP32), ("addr", Row(src, off)))))
      body.append(TX(tt.SFPSTORE, (("lreg", 0), ("format", tt.SfpuFormat.FP32), ("addr", Row(dst, off)))))
  return InstPlan("copy", cfg=(cfg.MATH.fp32_dst_acc(1),), body=tuple(body), uses_sfpu=True)


def _zeroacc_plan(out):
  body = tuple(TX(tt.ZEROACC, (("mode", 1), ("fp32", 1), ("where", DstCoord(out, "face", i)))) for i in range(out.faces))
  return InstPlan("zeroacc", cfg=(cfg.MATH.fp32_dst_acc(1),), body=body)


def _widen_plan(op, source_dt):
  x, y = op.src[0], op.dst[0]
  body = [
    TX(tt.MOVA2D, (("src", 16 * i + j), ("rows", 2), ("dst", Row(y, 16 * i + j))))
    for i in range(x.faces)
    for j in range(0, x.rows, 8)
  ]
  body.append(tt.SETRWC(release=1))
  return InstPlan(
    "widen",
    cfg=(cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(0)),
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


def _pack_plan(op):
  x, y = op.src[0], op.dst[0]
  if y.dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16):
    raise TypeError("unsupported pack format")
  if cfg.pack_write_bytes(x.faces * x.rows * 16, fmt(x.dtype), fmt(y.dtype)) > y.nbytes:
    raise ValueError("pack overrun")
  pk, pc, adc = cfg.PACK, cfg.PACK.ctx[0], tt.Adc.PACK
  of = cfg.DTYPE_FMT[fmt(y.dtype)]
  sets = (
    pk.row_set_select(0),
    pk.face_set_en(0),
    pc.in_fmt(cfg.DF.FLOAT32),
    pc.out_fmt(of.l1_fmt),
    pk.lf8_e4m3(0),
    pk.round_10b(0),
    pk.read_unsigned(0),
    pc.exp_section_size(0),
    pc.disable_pack_zero_flags(0),
    pk.read_32b(1),
    pk.y_stride(64),
    pk.z_stride(1024),
    pk.w_stride(4096),
    cfg.MATH.relu_mode(op.arg),
    cfg.MATH.relu_threshold(0),
    pk.l1_z_stride(0),
    pc.l1_acc(0),
    cfg.PACK_ADDR_MOD[0].ysrc_incr(4),
    cfg.PACK_ADDR_MOD[0].ydst_incr(4),
    cfg.PACK_ADDR_MOD[2].ysrc_clear(1),
    cfg.PACK_ADDR_MOD[2].zsrc_incr(1),
  )
  body = [
    Base(pc.l1_dest_addr, y),
    tt.SETADCXX(counters=adc, x_end=15),
    tt.SETADCXY(counters=adc, mask=11),
    TX(tt.SETADCZW, (("counters", adc), ("mask", 5), ("ch0_z", DstCoord(x, "z")))),
    TX(tt.SETADC, (("counters", adc), ("channel", 0), ("dim", 3), ("value", DstCoord(x, "w")))),
    tt.SETADC(counters=adc, channel=1, dim=3),
  ]
  for i in range(x.faces):
    for j in range(0, x.rows, 4):
      last = i == x.faces - 1 and j + 4 >= x.rows
      body.append(
        tt.PACR(rows=(1 << min(x.rows, 4)) - 1, addr_mod=1 if last else 2 if x.rows < 16 and j + 4 >= x.rows else 0, last=int(last))
      )
  return InstPlan("pack", cfg=sets, body=tuple(body), source=x.dtype, target=y.dtype)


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
  sets = (cfg.MATH.fp32_dst_acc(1), *cfg.mvmul_addr_sets(max(phases, 2), half, incr))
  if op.arg.kind == "add":
    sets += cfg.addr_mod_sets(1, srca_incr=8, srcb_incr=8, dst_incr=8)
    body = [TX(tt.ELWADD, (("addr_mod", 1), ("dst", Row(out)))) for _ in range(2 * out.faces)]
  else:
    if out.rows == 4:
      raise NotImplementedError("4-row matrix multiply requires GAPOOL")
    blocks = out.faces * half
    body = [
      TX(
        tt.MVMUL,
        (("addr_mod", 4 if i % half else 5 if i % (half * a.faces) else 3 if i < blocks else 6), ("dst", Row(out))),
      )
      for i in range(1, blocks + 1)
    ] * phases
  last = body[-1]
  body[-1] = TX(last.ctor, (*((k, v) for k, v in last.kw if k not in ("addr_mod", "release")), ("addr_mod", 2), ("release", release)))
  return InstPlan(op.arg.kind, cfg=sets, body=tuple(body), release=release, inplace=op.arg.kind == "mma", fidelity=phases)


def _validate_tx(op, release, following):
  """Validate an inline with tx.* block ONCE at Stage 2; Scoreboard handles missing hazards at Stage 5."""
  block = op.arg
  (out,) = op.dst
  role = op.role
  resolved, dyn_cfg, released, non_nops, sets_dvalid, uses_sfpu = [], [], 0, 0, False, False
  # Extract leading CFG items as hoistable static cfg when there's only one CFG per field.
  for item in block.body:
    if isinstance(item, CFG):
      for f, _ in item.settings:
        if f.space is cfg.C and f.owner not in (-1, role - 2):
          raise ValueError(f"{op.origin}: wrong owner for {f.name}")
        dyn_cfg.append(f)
      resolved.append(item)
    elif isinstance(item, Base):
      f = item.field
      if f.space is cfg.C and f.owner not in (-1, role - 2):
        raise ValueError(f"{op.origin}: wrong owner for {f.name}")
      dyn_cfg.append(f)
      resolved.append(item)
    elif isinstance(item, TX):
      # Validate symbolic Row offsets against each operand's allocated face count!
      new_kw = []
      for k, v in item.kw:
        if v is RELEASE:
          v = release
        elif isinstance(v, Row):
          max_off = v.ref.faces * 16
          if not 0 <= v.off < max_off:
            raise ValueError(f"{op.origin}: dst offset {v.off} outside [0, {max_off}) for {v.ref}")
        new_kw.append((k, v))
      item = TX(item.ctor, tuple(new_kw))
      word = item.bind(lambda _ref: 0, release)
      validate(word)
      if word.is_sfpu:
        uses_sfpu = True
      if word != tt.NOP():
        non_nops += 1
        if getattr(word, "set_dvalid", 0):
          sets_dvalid = True
        w_rel = getattr(word, "release", 0)
        if role == MATH:
          if extra := w_rel & ~release:
            nxt = following["B" if extra & 2 else "A"]
            raise ValueError(f"{op.origin}: early release before #{nxt.id} at {nxt.origin}")
          if released & w_rel:
            raise ValueError(f"{op.origin}: duplicate bank release in tx block")
          released |= w_rel
      resolved.append(item)
    else:
      raise TypeError(f"{op.origin}: unexpected item {item!r} in tx block")
  if not non_nops:
    raise ValueError(f"{op.origin}: empty tx block")
  if role == MATH and released != release:
    raise ValueError(f"{op.origin}: bank release mismatch (got {released}, expected {release})")
  if role == UNPACK and out.space in ("A", "B") and not sets_dvalid:
    raise ValueError(f"{op.origin}: raw unpack into Src{out.space} must set DValid")
  # If a block starts with CFG items and no later CFG overwrites them, hoist them cleanly.
  static_cfg, rest = [], list(resolved)
  while rest and isinstance(rest[0], CFG):
    static_cfg.extend(rest.pop(0).settings)
  later = {f for it in rest if isinstance(it, CFG) for f, _ in it.settings} | {it.field for it in rest if isinstance(it, Base)}
  hoistable = tuple(s for s in static_cfg if s.field not in later)
  if len(hoistable) < len(static_cfg):
    rest = [CFG(tuple(s for s in static_cfg if s.field in later)), *rest]
  dyn = tuple(dict.fromkeys(later))
  return InstPlan(
    block.kind,
    cfg=hoistable,
    dyn_cfg=dyn,
    body=tuple(rest),
    release=release,
    inplace=block.inplace,
    custom=True,
    uses_sfpu=uses_sfpu,
  )


def _block_uses_sfpu(block):
  for it in block.body:
    if isinstance(it, TX):
      w = it.bind(lambda _r: 0, 0)
      if w.is_sfpu:
        return True
  return False


def select(p):
  selected = {}
  users = {}
  for o in p.ops:
    for x in o.src:
      users.setdefault(x.id, []).append(o)

  def _is_fpu_accum(op, acc):
    if op.kind == "FPU":
      return op.arg.kind == "mma" and op.src[0] is acc
    if op.kind == "TX":
      return op.arg.inplace and op.src[0] is acc and not _block_uses_sfpu(op.arg)
    return False

  def virtual_zero(x):
    # ZEROACC clears validity bits. SFPU loads bypass those bits and would read stale data.
    if len(users.get(x.id, ())) != 1:
      return False
    (user,) = users[x.id]
    if user.scope != x.scope or x not in user.src:
      return False
    if _is_fpu_accum(user, x):
      return True
    if user.kind == "RANGE" and user.arg.bound.vmin > 0:
      a = user.dst[user.src.index(x)]
      if len(users.get(a.id, ())) != 1:
        return False
      (body,) = users[a.id]
      return _is_fpu_accum(body, a) and body.scope == user.scope + (user.id,)
    return False

  following = {(op.id, key): nxt for key, uses in users.items() for op, nxt in itertools.pairwise(uses)}
  banks, ops = {}, []

  def consume_banks(op):
    release, borrowed = 0, {}
    for x in op.src:
      if x.space in ("A", "B"):
        bit = 2 if x.space == "B" else 1
        if x.space not in banks or banks[x.space].dst[0] is not x:
          raise ValueError(f"{op.origin}: expected current Src{x.space} handle")
        if (op.id, x.id) in following:
          borrowed[x.space] = following[op.id, x.id]
        else:
          release |= bit
          del banks[x.space]
    return release, borrowed

  def produce_bank(op, x):
    if x.space in ("A", "B"):
      if x.space in banks:
        raise ValueError(f"{op.origin}: overwriting live Src{x.space}")
      if x.id not in users:
        raise ValueError(f"{op.origin}: unused Src{x.space} would leave DValid set")
      banks[x.space] = op

  for op in p.ops:
    if op.kind == "MOVE" and op.arg == "widen":
      src = banks.pop("A", None)
      if src is None or src.dst[0] is not op.src[0]:
        raise ValueError("expected current SrcA")
      selected[op.id] = _widen_plan(op, selected[src.id].target or src.dst[0].dtype)
    elif op.kind == "MOVE":
      produce_bank(op, op.dst[0])
      selected[op.id] = _unpack_plan(op)
    elif op.kind == "PACK":
      selected[op.id] = _pack_plan(op)
    elif op.kind == "MAP":
      if isinstance(op.arg, str) and op.arg == "zero" and virtual_zero(op.dst[0]):
        selected[op.id] = _zeroacc_plan(op.dst[0])
    elif op.kind == "REDUCE":
      selected[op.id] = _reduce_plan(op)
    elif op.kind == "FPU":
      release, _ = consume_banks(op)
      selected[op.id] = _matrix_plan(op, release)
    elif op.kind == "TX":
      release, borrowed = consume_banks(op) if op.role == MATH else (0, {})
      produce_bank(op, op.dst[0])
      selected[op.id] = _validate_tx(op, release, borrowed)
    elif banks and op.kind in ("RANGE", "IF", "END", "ELSE"):
      raise ValueError(f"{op.origin}: bank lifetime crosses control boundary")
    if op.role == MATH or op.kind in ("MOVE", "PACK"):
      is_custom = op.kind == "TX"
      for x in (*op.src, *op.dst):
        if not is_custom and x.space == "Dst" and x.dtype is not dtypes.f32:
          raise TypeError("current Dst path requires f32")
        if not is_custom and x.valid and op.kind in ("FPU", "PACK"):
          raise NotImplementedError("mask padded faces before FPU or PACK")
    ops.append(replace(op, arg=selected[op.id]) if op.id in selected else op)
  return replace(p, stage="select", ops=tuple(_fuse(ops, users)))


def _expr(kind, args):
  if isinstance(kind, lr.LaneExpr):
    return lr.map_lane(kind, lambda u, _: args[u.slot] if isinstance(u, lr.LParam) else u)
  if kind == "zero":
    return lr.LConst(0.0)
  if kind == "maximum":
    return lr.maximum(*args)
  if len(args) == 2:
    return lr.LBinary(kind, *args, dtypes.f32)
  return lr.LUnary(kind, args[0], dtypes.f32)


def _to_symbolic_sfpu(words, sources, dst):
  """Convert lregs SfpuMem placeholders into real symbolic Row(ref, delta) TX ops."""
  out = []
  for w in words:
    if isinstance(w, tt.SfpuMem):
      slot, delta = divmod(w.addr, 16)
      ref = sources[slot] if w.op == tt.TensixOp.SFPLOAD else dst
      kw = tuple((k, Row(ref, delta) if k == "addr" else v) for k, v in w.fields().items())
      out.append(TX(type(w), kw))
    else:
      out.append(w)
  return tuple(out)


def _lane_group(group, inplace):
  sources, env = [], {}
  for o in group:
    for x in o.src:
      if x not in env:
        env[x] = lr.LParam(len(sources), x.dtype)
        sources.append(x)
    expr = env[o.dst[0]] = _expr(o.arg, [env[x] for x in o.src])
  names = tuple(o.arg if isinstance(o.arg, str) else "custom" for o in group)
  name = " -> ".join(names)
  approx = tuple(u.op for u in lr.iter_lane(expr) if isinstance(u, lr.LUnary) and u.op.endswith("_fast"))
  dst = o.dst[0]
  if inplace and len(group) == 1 and (macro := lr.sfpu_macro_for(name, dst.rows)):
    setup, raw_words, drain = lr.macro_words(macro)
    stride, lane = 2 * macro.span, None
  else:
    fmt_fp = tt.SfpuFormat.FP32
    compiled = lr.compile_sfpu(expr, [i * 16 for i in range(len(sources))], [fmt_fp] * len(sources), [0], fmt_fp)
    pair = lr.interleave2(compiled) if len(sources) < 64 and compiled.lane is None else None
    raw_words = tuple(tt.insert_sfp_nops(pair or compiled.body, cyclic=True))
    setup = tuple(tt.insert_sfp_nops(compiled.setup))
    stride, drain, lane = (4 if pair else 2), 0, compiled.lane
  body = _to_symbolic_sfpu(raw_words, sources, dst)
  sets = [cfg.MATH.fp32_dst_acc(1)]
  if dst.rows == 16 and lane is None and len(body) * dst.faces * 16 // stride >= 48 and len(body) > 1:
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
    if group and (not candidate or len(users[group[-1].dst[0].id]) != 1 or group[-1].dst[0] not in o.src):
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


def _reduce_plan(op):
  """Reduce each 16-column row, or an entire vector of 1x16 faces."""
  (x,), (out,), kind = op.src, op.dst, op.arg
  full = kind == "sum_all"
  if full and x.rows != 1:
    raise ValueError("sum(over=all) expects row faces")
  if x.valid and (not full or len(x.shape) != 2 or x.valid[0] != 1):
    raise ValueError("partial reduction requires a single logical row")

  def combine():
    return tt.SFPSWAP(src=1, dest=0, mode=9) if kind == "row_max" else _mad(0, 10, 0, 1)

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
          tt.SFPMOV(src=9, dest=reg),
          tt.SFPENCC(imm=0, mode=2),
        ]
      if reg:
        raw.append(combine())
  for n in (1, 2, 4):
    raw.extend(tt.SFPSHFT2(src=int(i != 0), dest=1, mode=3) for i in range(n))
    raw.append(combine())
  per_chunk = tt.insert_sfp_nops(raw, cyclic=True)
  body = []
  for i in range(out.faces):
    for j in range(0, out.rows, 4):
      off = 16 * i + j
      for w in per_chunk:
        if isinstance(w, tt.SfpuMem):
          kw = tuple((k, Row(x, off + w.addr) if k == "addr" else v) for k, v in w.fields().items())
          body.append(TX(type(w), kw))
        else:
          body.append(w)
      for h in (0, 2):
        body.append(TX(tt.SFPSTORE, (("lreg", 0), ("format", tt.SfpuFormat.FP32), ("addr", Row(out, off + h)))))
  return InstPlan(kind, cfg=(cfg.MATH.fp32_dst_acc(1),), body=tuple(body), uses_sfpu=True)
