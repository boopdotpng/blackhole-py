"""Bind physical addresses and instruction fields, then link five PIC entries."""

from dataclasses import replace

from tinybh.asm import S0, ZERO, RInst, RV32Builder, assemble_rv32
from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt
from tinybh.dtype import dtypes
from tinybh.runtime import abi

from .hazard import Scoreboard, check_words
from .select import RawPlan, TxBuilder, fmt
from .split import COUNTERS, check_streams, semaphore
from .uop import BRISC, MATH, UNPACK


class Stream(RV32Builder):
  """One physical entry. RV32Builder supplies RV and firmware operations."""

  def __init__(self, role):
    super().__init__()
    self.role = role
    self.score = Scoreboard(role, self.word)
    self.audit = []

  def word(self, w):
    if self.role < UNPACK:
      raise ValueError("only TRISCs can issue TX")
    self.audit.append(w)
    self.words(tt.inline(int(w)))

  def tx(self, *words):
    self.score.tx(*words)

  def cfg(self, *settings):
    self.score.configure(*settings)

  def assemble(self):
    check_words(self.audit)
    return assemble_rv32(self.insts, gp_base=abi.KERNEL_CTRL + 0x800, tp_base=cfg.INSTRN_BUF)


class FiveStreams:
  """Manual physical programs have local instruction checks only. The author owns protocols."""

  def __init__(self):
    self.brisc, self.ncrisc, self.unpack, self.math, self.pack = (Stream(i) for i in range(5))

  def compile(self, *, cores, name="", ctrl=0, scratch=()):
    from tinybh.helpers import VIZ

    streams = self.brisc, self.ncrisc, self.unpack, self.math, self.pack
    if not 1 <= cores <= 140 or not 0 <= ctrl <= abi.CTRL_MAX:
      raise ValueError("invalid cores or control size")
    built = tuple(s.assemble() for s in streams)
    prog = abi.Program.pack(tuple(b[0] for b in built), active=cores, name=name, ctrl=ctrl, scratch=scratch)
    if VIZ:
      from tinybh.tools.viz import record_raw_program

      record_raw_program(prog, assembly=tuple(b[1] for b in built))
    return prog


class Emitter(Stream):
  def __init__(self, p, role):
    super().__init__(role)
    self.p = p
    self.args = {x.id: 8 * i for i, x in enumerate(p.inputs + p.outputs)}
    base = 8 * (len(p.inputs) + len(p.outputs))
    self.param_offs = {i: base + 4 * i for i in range(len(p.params))}
    self.indices, self.control = {}, []
    self.scalar_stack = [{}]
    self.dma_dirty, self.region_dirty, self.region_forget = False, [], []
    self.replay_body, self.mop_cfg = None, None

  def _drain_dma(self):
    if self.dma_dirty:
      self.fw.drain()
      self.dma_dirty = False

  def scalar(self, v):
    if isinstance(v, int):
      return self.li(v)
    if v.op == "const":
      return self.li(v.arg)
    if v.op == "index":
      return self.indices[v.arg]
    key = id(v)
    for scope in reversed(self.scalar_stack):
      if (hit := scope.get(key)) is not None and hit[0] is v:
        return hit[1]
    res = self._scalar(v)
    self.scalar_stack[-1][key] = (v, res)
    return res

  def _scalar(self, v):
    if v.op == "special":
      return self.ld(ZERO, {"id": abi.CORE_ID, "x": abi.CORE_X, "y": abi.CORE_Y}[v.arg])
    if v.op == "param":
      return self.ld(S0, self.param_offs[v.arg[0]])
    if v.op == "clamp":
      x, lo, hi = v.src
      xv = self.scalar(x)
      if x.vmin < lo.arg:
        lov = self.scalar(lo)
        m = self.op("sub", ZERO, self.op("slt", xv, lov))
        xv = self.op("xor", xv, self.op("and", m, self.op("xor", lov, xv)))
      if x.vmax > hi.arg:
        hiv = self.scalar(hi)
        m = self.op("sub", ZERO, self.op("slt", hiv, xv))
        xv = self.op("xor", xv, self.op("and", m, self.op("xor", hiv, xv)))
      return xv
    if v.op == "mul":
      a, b = v.src
      if b.op == "const" and b.arg > 0 and (b.arg & (b.arg - 1)) == 0:
        return self.op("slli", self.scalar(a), imm=b.arg.bit_length() - 1)
      if a.op == "const" and a.arg > 0 and (a.arg & (a.arg - 1)) == 0:
        return self.op("slli", self.scalar(b), imm=a.arg.bit_length() - 1)
    elif v.op == "rem":
      a, b = v.src
      if b.op == "const" and b.arg > 0 and (b.arg & (b.arg - 1)) == 0:
        return self.op("andi", self.scalar(a), imm=b.arg - 1) if b.arg <= 2048 else self.op("and", self.scalar(a), self.li(b.arg - 1))
    elif v.op == "div":
      a, b = v.src
      if b.op == "const" and b.arg > 0 and (b.arg & (b.arg - 1)) == 0:
        return self.op("srli", self.scalar(a), imm=b.arg.bit_length() - 1)
    elif v.op in ("sll", "sra") and v.src[1].op == "const":
      return self.op(v.op + "i", self.scalar(v.src[0]), imm=v.src[1].arg)
    elif v.op in ("add", "and", "or", "xor", "slt") and v.src[1].op == "const" and -2048 <= v.src[1].arg <= 2047:
      return self.op({"add": "addi", "and": "andi", "or": "ori", "xor": "xori", "slt": "slti"}[v.op], self.scalar(v.src[0]), imm=v.src[1].arg)
    elif v.op == "add" and v.src[0].op == "const" and -2048 <= v.src[0].arg <= 2047:
      return self.op("addi", self.scalar(v.src[1]), imm=v.src[0].arg)
    elif v.op == "sub" and v.src[1].op == "const" and -2047 <= v.src[1].arg <= 2048:
      return self.op("addi", self.scalar(v.src[0]), imm=-v.src[1].arg)
    a, b, *rest = map(self.scalar, v.src)
    if v.op == "select":
      (c,) = rest
      return self.op("xor", c, self.op("and", self.op("sub", ZERO, self.op("sltu", ZERO, a)), self.op("xor", b, c)))
    if v.op == "eq":
      return self.op("sltiu", self.op("xor", a, b), imm=1)
    if v.op == "ne":
      return self.op("sltu", ZERO, self.op("xor", a, b))
    return self.op(v.op, a, b)

  def _op_cfg(self, o):
    """Static CFG sets and dynamically-WRCFG'd fields for a TRISC op (for loop-invariant CFG hoisting)."""
    if o.exact is not None:
      return (), ()
    if isinstance(o.arg, RawPlan):
      return o.arg.config, o.arg.cfg_fields
    if o.kind == "MOVE":
      x, y = o.src[0], o.dst[0]
      if o.arg.transform == "widen":
        return (cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(0)), ()
      unit, direct = int(y.space == "B"), y.space == "Dst"
      up = cfg.UNPACK[unit]
      f = cfg.DTYPE_FMT[fmt(o.arg.source)]
      count = 1 if (x.pitch != 1 or x.rows != 16) else max(i for i in range(1, 5) if x.faces % i == 0)
      n, pieces = count * x.rows * 16, x.faces // count
      target = cfg.DF.TF32 if o.arg.target is dtypes.tf32 else cfg.DTYPE_FMT[fmt(o.arg.target)].l1_fmt
      size = 2 if target in (cfg.DF.FLOAT16, cfg.DF.FLOAT16_B) else f.itemsize
      sets = [
        up.in_fmt(f.l1_fmt), up.out_fmt(target), up.context_in_fmt[0](f.l1_fmt), up.context_out_fmt[0](target),
        up.lf8_e4m3(f.lf8_e4m3), up.x_dim(n), up.y_dim(x.pitch), up.z_dim(pieces), up.w_dim(0),
        up.transpose(int(o.arg.transform == "transpose")), up.row_stride(16 * size),
        up.face_stride((n if pieces == 1 else count * 256) * size), up.unpack_to_dst[0](direct),
      ]
      if unit == 0:
        sets += [
          up.tile_x_dim[0](n), up.tileize_mode(0), up.tileize_row_pitch(0),
          up.dst_addr[0](64 + (16 * self.row(y) if direct else 0)), cfg.THREAD.srca_override_addr(not direct),
        ]
        if direct:
          sets.append(up.w_stride(16 * 256 * size))
      dyn = () if (x.id not in self.args and (self.p.placement[x.id].index is None or self.p.placement[x.id].depth == 1) and x.offset.op == "const") else (up.base_addr[0],)
      if not dyn:
        sets.append(up.base_addr[0]((self.p.placement[x.id].at + x.stride * x.offset.arg) // 16 - 1))
      return tuple(sets), dyn
    if o.kind == "PACK":
      x, y = o.src[0], o.dst[0]
      if y.dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16):
        return (), ()
      pk, pc = cfg.PACK, cfg.PACK.ctx[0]
      of = cfg.DTYPE_FMT[fmt(y.dtype)]
      sets = (
        pk.row_set_select(0), pk.face_set_en(0), pc.in_fmt(cfg.DF.FLOAT32), pc.out_fmt(of.l1_fmt),
        pk.lf8_e4m3(0), pk.round_10b(0), pk.read_unsigned(0), pc.exp_section_size(0), pc.disable_pack_zero_flags(0),
        pk.read_32b(1), pk.y_stride(64), pk.z_stride(1024), pk.w_stride(4096), cfg.MATH.relu_mode(o.arg),
        cfg.MATH.relu_threshold(0), pk.l1_z_stride(0), pc.l1_acc(0), cfg.PACK_ADDR_MOD[0].ysrc_incr(4),
        cfg.PACK_ADDR_MOD[0].ydst_incr(4), cfg.PACK_ADDR_MOD[2].ysrc_clear(1), cfg.PACK_ADDR_MOD[2].zsrc_incr(1),
      )
      dyn = () if (y.id not in self.args and (self.p.placement[y.id].index is None or self.p.placement[y.id].depth == 1) and y.offset.op == "const") else (pc.l1_dest_addr,)
      if not dyn:
        sets = (*sets, pc.l1_dest_addr((self.p.placement[y.id].at + y.stride * y.offset.arg) // 16 - 1))
      return sets, dyn
    if o.kind == "FPU":
      return (cfg.MATH.fp32_dst_acc(1), *o.arg.config), ()
    if o.kind in ("MAP", "REDUCE"):
      sets = [cfg.MATH.fp32_dst_acc(1)]
      if o.kind == "MAP" and not isinstance(o.arg, str):
        (x,) = o.dst
        if x.rows == 16 and o.arg.lane is None and len(o.arg.words) * x.faces * 16 // o.arg.stride >= 48 and len(o.arg.words) > 1:
          sets.extend(cfg.addr_mod_sets(7, dst_incr=o.arg.stride))
      return tuple(sets), ()
    return (), ()

  def _loop_needs_drain(self, body_ops, forget):
    if forget or self.score.prev is not None:
      return True
    # Pure single-engine FPU/UNPACK/PACK loops with no CFG writes or counter signals need no boundary drain.
    if self.role == MATH:
      return any(
        (b.kind in ("MAP", "REDUCE") and b.arg != "zeroacc") or b.kind == "RAW_TX" for b in body_ops
      ) or any(b.kind in ("SIGNAL", "WAIT") and b.arg.kind == "counter" for b in body_ops)
    return True

  def region(self, o, body_ops=()):
    r = o.arg
    if o.kind in ("RANGE", "IF"):
      hoist, forget = [], set()
      if self.role >= UNPACK and body_ops:
        seen, varying = {}, set()
        for b in body_ops:
          sets, dyn = self._op_cfg(b)
          varying.update(dyn)
          for s in sets:
            f = s.field
            if f.volatile or (f in seen and seen[f] != s.value):
              varying.add(f)
            else:
              seen[f] = s.value
        if o.kind == "RANGE":
          hoist = [f(v) for f, v in seen.items() if f not in varying]
          forget = varying
        else:
          forget = set(seen) | varying
      if hoist:
        self.score.configure(*hoist)
      # Hoist single-body REPLAY/MOP recording before RANGE; invalidate across multi-body loops or branches.
      if self.role == MATH and body_ops:
        rep_specs = [s for b in body_ops if (s := self._repeat_spec(b)) is not None]
        if o.kind == "RANGE" and len(rep_specs) == 1 and not any(b.kind == "IF" for b in body_ops):
          self._prepare_replay(*rep_specs[0])
        elif rep_specs:
          self.replay_body = self.mop_cfg = None
      drain = o.kind == "IF" or self._loop_needs_drain(body_ops, forget)
      if drain:
        self.score.boundary(forget=forget)
      self.region_forget.append((forget, drain, bool(self.role == MATH and body_ops and any(self._repeat_spec(b) for b in body_ops))))
      n, start, end = self.scalar(r.bound), self.label(), self.label()
      if r.index is not None:
        i = self.indices[r.opener] = self.vreg()
        self.emit(RInst("li", i, imm=0))
      self.emit(RInst("beq", rs1=n, rs2=ZERO, label=end))
      self.emit(RInst("label", label=start))
      self.scalar_stack.append({})
      self.control.append((n, start, end))
      self.region_dirty.append([self.dma_dirty, False])
      if o.kind == "RANGE" and r.bound.vmax > 1 and any(b.kind == "COPY" for b in body_ops):
        # Conservative on loop backedge if any COPY is not followed by a SIGNAL in the body.
        last_dma = max(i for i, b in enumerate(body_ops) if b.kind == "COPY")
        if not any(b.kind == "SIGNAL" for b in body_ops[last_dma + 1 :]):
          self.dma_dirty = True
    elif o.kind == "ELSE":
      forget, drain, has_rep = self.region_forget[-1]
      if drain:
        self.score.boundary(forget=forget)
      if has_rep:
        self.replay_body = self.mop_cfg = None
      self.scalar_stack[-1] = {}
      entry_dirty, _ = self.region_dirty[-1]
      self.region_dirty[-1][1] |= self.dma_dirty
      self.dma_dirty = entry_dirty
      n, start, end = self.control.pop()
      done = self.label()
      self.emit(RInst("j", label=done))
      self.emit(RInst("label", label=end))
      self.control.append((n, start, done))
    else:
      forget, drain, has_rep = self.region_forget.pop()
      if drain:
        self.score.boundary(forget=forget)
      if has_rep and r.index is None:
        self.replay_body = self.mop_cfg = None
      self.scalar_stack.pop()
      entry_dirty, branch_dirty = self.region_dirty.pop()
      self.dma_dirty = self.dma_dirty or branch_dirty or (entry_dirty and r.bound.vmin == 0)
      n, start, end = self.control.pop()
      if r.index is not None:
        i = self.indices.pop(r.opener)
        self.emit(RInst("addi", i, i, imm=1))
        self.emit(RInst("blt", rs1=i, rs2=n, label=start))
      self.emit(RInst("label", label=end))

  def channel(self, o):
    c, signal = o.arg, o.kind == "SIGNAL"
    if c.kind == "sem":
      self.score.tx(*(semaphore(o) if o.exact is None else o.exact))
      return
    if signal:
      if self.role >= UNPACK:
        self.score.boundary(forget=())
        pc = self.li(cfg.PC_BUF)
        self.st(pc, ZERO, 4)
        self.op("andi", self.ld(pc, 4), imm=0)
      else:
        self._drain_dma()
    addr = c.slot if signal else c.slot + 4
    seq = self.op("addi", self.ld(ZERO, addr), imm=1)
    self.st(ZERO, seq, addr)
    self.emit(RInst("fence"))
    if not signal:
      target = self.op("addi", seq, imm=-c.credits) if c.credits else seq
      if self.role < UNPACK:
        # FW_WAIT pumps q_poll() so in-flight async FW_STREAM posts retire while waiting.
        self.fw.wait(c.slot, target)
      else:
        top = self.label()
        self.emit(RInst("label", label=top))
        self.emit(RInst("fence"))
        self.emit(RInst("blt", rs1=self.ld(ZERO, c.slot), rs2=target, label=top))
        self.emit(RInst("fence"))

  def address(self, x):
    offset = x.offset * x.stride
    if x.id in self.args:
      return self.op("add", self.ld(S0, self.args[x.id]), self.scalar(offset))
    s = self.p.placement[x.id]
    if s.index is not None:
      offset += (s.index % s.depth) * (s.size // s.depth)
    return self.scalar(offset + s.at)

  def row(self, x):
    if x.offset.op != "const":
      raise ValueError("dynamic Dst indexing")
    return self.p.placement[x.id].at + x.offset.arg * 16

  def dma(self, o, post=None):
    src, dst = o.src[0], o.dst[0]
    remote, local = (src, dst) if self.role == BRISC else (dst, src)
    desc = abi.KERNEL_CTRL + 80 * self.role
    if post is not None:
      # Let FW_STREAM post *post.slot = seq + 1 asynchronously on retirement (no blocking FW_WAIT!).
      seq = self.ld(ZERO, post.slot + 8)
      self.st(ZERO, self.op("addi", seq, imm=1), post.slot + 8)
      out_addr, first_val = self.li(post.slot), seq
    else:
      out_addr, first_val = ZERO, ZERO
    # Firmware snapshots StreamDesc before returning. Words 0..9 cover buf..first.
    for i, v in enumerate(
      (
        self.op("addi", S0, imm=self.args[remote.id]),
        self.scalar(remote.offset * remote.stride),
        ZERO,
        self.address(local),
        self.li(local.nbytes),
        self.li(1),
        self.li(1),
        ZERO,
        out_addr,
        first_val,
      )
    ):
      self.st(ZERO, v, desc + i * 4)
    self.emit(RInst("fence"))
    self.fw.stream(desc)
    self.dma_dirty = True

  def base(self, field, x):
    # UNPACR and PACR address 16-byte units, biased by one unit.
    if x.id not in self.args and (self.p.placement[x.id].index is None or self.p.placement[x.id].depth == 1) and x.offset.op == "const":
      self.score.configure(field((self.p.placement[x.id].at + x.stride * x.offset.arg) // 16 - 1))
      return
    v = self.op("addi", self.op("srli", self.address(x), imm=4), imm=-1)
    reg = 4 + field.word // 48
    for i in range(2):
      half = self.op("slli", v, imm=16) if not i else v
      bits = self.op("slli", self.op("srli", half, imm=16), imm=8)
      self.emit(RInst("push_word", rs1=self.op("or", bits, self.li(int(tt.SETDMAREG(half_reg=2 * reg + i))))))
    self.score.tx(
      tt.STALLWAIT(stall=tt.Stall.CFG, wait=field.reader | tt.Wait.THCON), tt.WRCFG(gpr=reg, word=field.word), tt.NOP(), tt.NOP()
    )

  def _emit_raw(self, o, plan):
    if plan.config:
      self.score.configure(*plan.config)
    (out,) = o.dst
    row = self.row(out) if out.space == "Dst" else 0
    src_rows = tuple(self.row(x) for x in o.src if x.space == "Dst")
    b = TxBuilder(self.role, row=row, src_rows=src_rows, release=plan.release, faces=out.faces, rows=out.rows, unit=int(out.space == "B"))
    plan.fn(b)
    for act in b.actions:
      if act[0] == "cfg":
        self.score.configure(*act[1])
      elif act[0] == "base":
        target = o.src[act[2]] if self.role == UNPACK else out
        self.base(act[1], target)
      else:
        self.score.tx(*act[1])

  def unpack(self, o):
    if o.exact is not None:
      self.score.tx(*o.exact)
      return
    if isinstance(o.arg, RawPlan):
      self._emit_raw(o, o.arg)
      return
    x, y = o.src[0], o.dst[0]
    if o.arg.transform == "widen":
      self.score.configure(cfg.MATH.fp32_dst_acc(1), *cfg.addr_mod_sets(0))
      for i in range(x.faces):
        for j in range(0, x.rows, 8):
          self.score.tx(tt.MOVA2D(src=16 * i + j, rows=2, dst=self.row(y) + 16 * i + j))
      self.score.tx(tt.SETRWC(release=1))
      return
    unit, direct = int(y.space == "B"), y.space == "Dst"
    up, adc = cfg.UNPACK[unit], (tt.Adc.UNPACK0, tt.Adc.UNPACK1)[unit]
    f = cfg.DTYPE_FMT[fmt(o.arg.source)]
    count = max(i for i in range(1, 5) if x.faces % i == 0) if x.rows == 16 else 1
    if x.pitch != 1:
      if direct or f.bfp_face_bytes or x.rows != 16 or x.pitch > 255:
        raise ValueError("unsupported unpack stride")
      count = 1
    n, pieces = count * x.rows * 16, x.faces // count
    if f.bfp_face_bytes and pieces > 1:
      raise ValueError("BFP unpack requires one group")
    target = cfg.DF.TF32 if o.arg.target is dtypes.tf32 else cfg.DTYPE_FMT[fmt(o.arg.target)].l1_fmt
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
      up.transpose(int(o.arg.transform == "transpose")),
      up.row_stride(16 * size),
      up.face_stride((n if pieces == 1 else count * 256) * size),
      up.unpack_to_dst[0](direct),
    ]
    if unit == 0:
      sets += [
        up.tile_x_dim[0](n),
        up.tileize_mode(0),
        up.tileize_row_pitch(0),
        up.dst_addr[0](64 + (16 * self.row(y) if direct else 0)),
        cfg.THREAD.srca_override_addr(not direct),
      ]
      if direct:
        sets.append(up.w_stride(16 * 256 * size))
    self.score.configure(*sets)
    self.base(up.base_addr[0], x)
    self.score.tx(tt.SETADCZW(counters=adc, mask=15), tt.SETADCXY(counters=adc, mask=11), tt.SETADCXX(counters=adc, x_end=n - 1))
    for i in range(pieces):
      last = i == pieces - 1
      self.score.tx(tt.UNPACR(unpacker=unit, steps=0 if last else 0x11, per_ctx=1, set_dvalid=int(last and not direct), last=1))

  def pack(self, o):
    if o.exact is not None:
      self.score.tx(*o.exact)
      return
    if isinstance(o.arg, RawPlan):
      self._emit_raw(o, o.arg)
      return
    x, y = o.src[0], o.dst[0]
    pk, pc, adc = cfg.PACK, cfg.PACK.ctx[0], tt.Adc.PACK
    row, n, r = self.row(x), x.faces, x.rows
    if y.dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16):
      raise TypeError("unsupported pack format")
    if cfg.pack_write_bytes(n * r * 16, fmt(x.dtype), fmt(y.dtype)) > y.nbytes:
      raise ValueError("pack overrun")
    of = cfg.DTYPE_FMT[fmt(y.dtype)]
    self.score.configure(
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
      cfg.MATH.relu_mode(o.arg),
      cfg.MATH.relu_threshold(0),
      pk.l1_z_stride(0),
      pc.l1_acc(0),
      cfg.PACK_ADDR_MOD[0].ysrc_incr(4),
      cfg.PACK_ADDR_MOD[0].ydst_incr(4),
      cfg.PACK_ADDR_MOD[2].ysrc_clear(1),
      cfg.PACK_ADDR_MOD[2].zsrc_incr(1),
    )
    self.base(pc.l1_dest_addr, y)
    self.score.tx(
      tt.SETADCXX(counters=adc, x_end=15),
      tt.SETADCXY(counters=adc, mask=11),
      tt.SETADCZW(counters=adc, mask=5, ch0_z=row // 16 % 4),
      tt.SETADC(counters=adc, channel=0, dim=3, value=row // 64),
      tt.SETADC(counters=adc, channel=1, dim=3),
    )
    for i in range(n):
      for j in range(0, r, 4):
        last = i == n - 1 and j + 4 >= r
        self.score.tx(
          tt.PACR(rows=(1 << min(r, 4)) - 1, addr_mod=1 if last else 2 if r < 16 and j + 4 >= r else 0, last=int(last))
        )

  def _repeat_spec(self, o):
    if o.kind != "MAP" or isinstance(o.arg, str) or o.exact is not None:
      return None
    (x,) = o.dst
    plan = o.arg
    if not (x.rows == 16 and plan.lane is None and len(plan.words) * x.faces * 16 // plan.stride >= 48 and len(plan.words) > 1):
      return None
    if len(plan.words) > tt.REPLAY_LEN + 1:
      return None
    row = self.row(x)
    body = []
    for w in plan.words:
      if isinstance(w, tt.SfpuMem):
        slot, delta = divmod(w.addr, 16)
        base = self.row(o.src[slot]) if w.op == tt.TensixOp.SFPLOAD else row
        w = w.replace(addr=base + delta)
      body.append(w)
    last = max(i for i, w in enumerate(body) if isinstance(w, tt.SfpuMem))
    body[last] = body[last].replace(addr_mod=7)
    return tuple(body), x.faces * 16 // plan.stride

  def _prepare_replay(self, body, n):
    """Record slots 0..len-1 and MOP_CFG only when the body/config changed (safe re-recording)."""
    rec_key = tuple(int(w) for w in body[:-1])
    cfg_words = tt.mop_cfg_t1(n, 1, body[-1], start=tt.replay_exec(len(body) - 1))
    if self.replay_body == rec_key and self.mop_cfg == cfg_words:
      return
    check_words(body)
    self.score.boundary(forget=())
    # Wait for any previous MOP expansion before overwriting replay slots or MOP_CFG.
    pc = self.li(cfg.PC_BUF)
    self.st(pc, ZERO, 8)
    self.op("andi", self.ld(pc, 8), imm=0)
    self.emit(RInst("fence"))
    if self.replay_body != rec_key:
      self.words(0x13)
      for w in tt.replay_record(body[:-1]):
        self.words(tt.inline(int(w)), 0x13)
      self.replay_body = rec_key
    if self.mop_cfg != cfg_words:
      base = self.li(cfg.MOP_CFG)
      for i, w in enumerate(cfg_words):
        self.st(base, self.li(w), 4 * i)
      self.emit(RInst("fence"))
      self.mop_cfg = cfg_words

  def repeat(self, body, n):
    """Use a fixed SFPU address step and replay a checked vector body."""
    if len(body) <= tt.REPLAY_LEN + 1:
      self._prepare_replay(body, n)
      if self.score.busy & int(tt.Wait.MATH):
        self.score.stall(tt.Stall.THREAD, int(tt.Wait.MATH))
        self.score.busy &= ~int(tt.Wait.MATH)
      self.word(tt.MOP(template=1))
    else:
      check_words(body)
      self.score.boundary(forget=())
      left, top = self.li(n), self.label()
      self.emit(RInst("label", label=top))
      self.score.tx(*body)
      self.emit(RInst("addi", left, left, imm=-1))
      self.emit(RInst("bne", rs1=left, rs2=ZERO, label=top))
    self.score.busy |= int(tt.Wait.SFPU)
    self.score.tx(tt.SETRWC(mask=4))

  def compute(self, o):
    if o.exact is not None:
      self.score.tx(*o.exact)
      return
    if isinstance(o.arg, RawPlan):
      self._emit_raw(o, o.arg)
      return
    (x,) = o.dst
    row = self.row(x)
    self.score.configure(cfg.MATH.fp32_dst_acc(1))
    if o.kind == "FPU":
      self.score.configure(*o.arg.config)
      self.score.tx(*(w.replace(dst=row + w.dst) if hasattr(w, "dst") else w for w in o.arg.words))
    elif o.arg == "zeroacc":
      self.score.tx(*(tt.ZEROACC(mode=1, fp32=1, where=row // 16 + i) for i in range(x.faces)))
    elif o.kind == "REDUCE":
      for i in range(x.faces):
        for j in range(0, x.rows, 4):
          off = 16 * i + j
          self.score.tx(
            *(w.replace(addr=self.row(o.src[0]) + off + w.addr) if isinstance(w, tt.SfpuMem) else w for w in o.arg.words)
          )
          for h in (0, 2):
            self.score.tx(tt.SFPSTORE(lreg=0, format=tt.SfpuFormat.FP32, addr=row + off + h))
    elif o.arg == "copy":
      for i in range(x.faces):
        for j in range(0, max(x.rows, 4), 2):
          off = i * 16 + j
          self.score.tx(
            tt.SFPLOAD(lreg=0, format=tt.SfpuFormat.FP32, addr=self.row(o.src[0]) + off),
            tt.SFPSTORE(lreg=0, format=tt.SfpuFormat.FP32, addr=row + off),
          )
    else:
      plan = o.arg
      if o.id not in self.hoisted:
        self.score.tx(*plan.setup)
      body = []
      for w in plan.words:
        if isinstance(w, tt.SfpuMem):
          slot, delta = divmod(w.addr, 16)
          base = self.row(o.src[slot]) if w.op == tt.TensixOp.SFPLOAD else row
          w = w.replace(addr=base + delta)
        body.append(w)
      if plan.drain and self.row(o.src[0]) != row:
        raise ValueError("macro requires an in-place destination")
      if x.rows == 16 and plan.lane is None and len(body) * x.faces * 16 // plan.stride >= 48 and len(body) > 1:
        self.score.configure(*cfg.addr_mod_sets(7, dst_incr=plan.stride))
        last = max(i for i, w in enumerate(body) if isinstance(w, tt.SfpuMem))
        body[last] = body[last].replace(addr_mod=7)
        self.repeat(body, x.faces * 16 // plan.stride)
      else:
        for i in range(x.faces):
          for j in range(0, max(x.rows, 4), plan.stride):
            if plan.lane is not None:
              self.score.tx(tt.SFPIADD(imm=j // 2 % 2, src=15, dest=plan.lane, mode=5))
            self.score.tx(*(w.replace(addr=w.addr + 16 * i + j) if isinstance(w, tt.SfpuMem) else w for w in body))
      self.score.tx(*([tt.SFPNOP()] * plan.drain))

  def run(self, stream):
    # Initialize MATH dst_offset once (never mutated by current single-half Dst lowering).
    if self.role == MATH and any(o.kind in ("FPU", "MAP", "REDUCE", "RAW_TX") or (o.kind == "MOVE" and o.arg.transform == "widen") for o in stream):
      self.score.configure(cfg.THREAD.dst_offset(0))
    # A single SFPU body owns all LRegs. Its constants and macro templates
    # survive every trip, including skipped branches and intervening FPU work.
    self.hoisted = set()
    lanes = [o for o in stream if o.kind in ("MAP", "REDUCE") and o.arg != "zeroacc"]
    if len(lanes) == 1 and lanes[0].scope and getattr(lanes[0].arg, "setup", ()):
      self.score.tx(*lanes[0].arg.setup)
      self.hoisted.add(lanes[0].id)
    ends = {o.arg.opener: idx for idx, o in enumerate(stream) if o.kind == "END"}
    skip = set()
    for idx, o in enumerate(stream):
      if idx in skip:
        continue
      if o.kind in ("RANGE", "IF"):
        self.region(o, stream[idx + 1 : ends[o.id]])
      elif o.kind in ("ELSE", "END"):
        self.region(o)
      elif o.kind in ("SIGNAL", "WAIT"):
        self.channel(o)
      elif o.kind == "COPY":
        nxt = stream[idx + 1] if idx + 1 < len(stream) else None
        if nxt is not None and nxt.kind == "SIGNAL" and nxt.scope == o.scope and nxt.arg.kind == "counter" and not nxt.arg.credits:
          self.dma(o, post=nxt.arg)
          skip.add(idx + 1)
        else:
          self.dma(o)
      elif o.kind == "MOVE":
        self.unpack(o)
      elif o.kind == "PACK":
        self.pack(o)
      elif o.kind in ("MAP", "FPU", "REDUCE", "RAW_TX"):
        self.compute(o)
      else:
        raise ValueError(f"unhandled {o.kind}")
    if stream and self.role < UNPACK:
      self._drain_dma()
    return self.assemble()


def emit(p):
  check_streams(p)
  if 8 * (len(p.inputs) + len(p.outputs)) + 4 * len(p.params) > abi.ARG_BYTES:
    raise ValueError("too many kernel arguments")
  code, asm = zip(*(Emitter(p, i).run(s) for i, s in enumerate(p.streams)))
  ctrl = max((o.arg.slot + 16 for s in p.streams for o in s if o.kind == "WAIT" and o.arg.kind == "counter"), default=COUNTERS)
  end = max((s.end for s in p.placement.values()), default=abi.DATA_BASE)
  binary = abi.Program.pack(
    code, name=p.name, active=p.cores, ctrl=ctrl - abi.KERNEL_CTRL, scratch=(max(abi.DATA_BASE, end),) * p.cores
  )
  return replace(p, stage="emit", binary=binary, assembly=asm)
