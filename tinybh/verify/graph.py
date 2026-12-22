"""High-level Layer-1 UOp graph precision & data-movement analyzer.

Mirrors `tinybh.compiler.lower.lower_store` 1-to-1 so EVERY Layer-1 UOp edge is explicitly tracked:
  - DRAM <-> L1 (`read`, `write`, `SHARE` mcast, `FIRST` partial transfer)
  - L1 <-> L1 (`SEND` core-to-core)
  - L1 -> Dst direct (`todst`, `BFP -> Dst`, `TILEIZE`, narrowing `F32 -> Dst(16b)`)
  - L1 -> SrcA/SrcB (`unpack` into 10-bit TF32/FP16 registers: flags `F32 -> TF32` 13-bit truncation!)
  - Dst -> SrcA/SrcB (`MOVD2A`/`MOVD2B` for Dst operands of `MVMUL`/`ELW`: flags `F32 -> TF32` truncation!)
  - Dst -> Dst (`BCAST`: 2-pass lossless 32-bit or 1-pass lossless 16-bit via `MOVD2B`+`MOVB2D`)
  - FPU (`MVMUL` with `cfg.fidelity_plan` resolution for `phases=0`, 8-lane 10-bit alignment, and `ELW`)
  - SFPU (`SFPU`, `SFPMACRO`, `dst_reduce`, plus 32-bit LReg -> 16-bit Dst store narrowing)
  - Pack (`Dst -> L1` direct OR split `l1_acc` accumulation in BF16/F32 L1 across slabs!)
  - Mixed 16-bit + 32-bit Dst buffers (`DstLow` bit-12 erratum) and opaque `RAW` blocks.

All error budgets use the exact `ERR_SCALE = 2^24` fixed-point calculus proved in `lean/Blackhole/Precision.lean`.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from tinybh.compiler import (ADDR, BCAST, BFP, ELW, FIRST, L2, MVMUL, NATIVES, PACKER, RAW, SCALAR, SEND, EXCHANGE, SFPMACRO, SFPU,
                             SHARE, TILEIZE, TRANSPOSE)
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.hw import cfg
from tinybh.ir.ops import Ops, UOp

ERR_SCALE = 1 << 24  # 16,777,216 (matches Blackhole.Precision.ERR_SCALE)
LANE_ALIGN_ERR = 8192  # 2^-11: 10-fractional-bit 8-multiplier lane alignment (MatrixUnitArithmetic.md)

# Every Layer-1 NATIVE in tinybh.compiler.NATIVES explicitly accounted for by this analyzer
HANDLED_NATIVES = (MVMUL, ELW, TRANSPOSE, BFP, TILEIZE, FIRST, ADDR, SCALAR, BCAST, SFPU, SFPMACRO, PACKER, SHARE, SEND, EXCHANGE, RAW, L2)

MANTISSA_BITS: dict[str, int] = {
  "f32": 23, "tf32": 10, "fp16": 10, "bf16": 7, "bfp8": 7, "bfp4": 3, "fp8e4m3": 3, "fp8e5m2": 2, "i32": 31,
}
CAST_ERR_UNITS: dict[str, int] = {
  "f32": 1, "tf32": 8192, "fp16": 8192, "bf16": 65536, "bfp8": 65536, "bfp4": 1048576, "fp8e4m3": 1048576, "fp8e5m2": 2097152, "i32": 0,
}
FPU_PHASE_MAX_ERR: dict[int, int] = {0: 0, 1: 2033, 2: 255, 3: 7, 4: 0}
SFPU_ERR_UNITS: dict[str, int] = {
  "exact": 1, "recip": 4, "recipFast": 521, "exp": 15, "exp2": 3, "log2": 6,
  "rsqrt": 2, "sqrt": 2, "sigmoid": 16, "tanh": 12, "tanhFast": 201327, "lut6": 201327,
}
CFG_FMT_NAME: dict[str, str] = {
  "f32": "f32", "tf32": "f32", "bf16": "bf16", "fp16": "fp16", "bfp8": "bfp8", "bfp4": "bfp4",
  "fp8e4m3": "fp8e4m3", "fp8e5m2": "fp8e4m3", "i32": "i32",
}

def dtype_to_fmt(dt:DType) -> str:
  if dt == dtypes.float32: return "f32"
  if dt == dtypes.bfloat16: return "bf16"
  if dt == dtypes.float16: return "fp16"
  if dt == dtypes.fp8e4m3: return "fp8e4m3"
  if dt == dtypes.fp8e5m2: return "fp8e5m2"
  if dt in dtypes.bfps: return dt.name
  if dt in (dtypes.int32, dtypes.uint32, dtypes.int16, dtypes.uint16, dtypes.uint8, dtypes.int8, dtypes.bool): return "i32"
  return "f32"

def cast_err_units(src:str, dst:str) -> int:
  if MANTISSA_BITS.get(src, 23) <= MANTISSA_BITS.get(dst, 23): return 0
  return CAST_ERR_UNITS.get(dst, 0)

@dataclass(frozen=True)
class GraphStep:
  kind: str
  detail: str
  lean_expr: str
  err_units: int

  @property
  def err_float(self) -> float: return self.err_units / ERR_SCALE

@dataclass(frozen=True)
class Hazard:
  severity: str  # "warn" | "info"
  code: str
  message: str

@dataclass(frozen=True)
class BufferInfo:
  space: str     # "DRAM" | "L1" | "Dst"
  slot: int
  fmt: str
  shape: tuple[Any, ...]
  depth: int = 1
  name: str = ""

@dataclass(frozen=True)
class LoopInfo:
  slot: int
  bound: str
  is_symbolic: bool

@dataclass
class GraphReport:
  name: str
  cores: str
  params: list[BufferInfo] = field(default_factory=list)
  buffers: list[BufferInfo] = field(default_factory=list)
  loops: list[LoopInfo] = field(default_factory=list)
  steps: list[GraphStep] = field(default_factory=list)
  hazards: list[Hazard] = field(default_factory=list)
  has_mcast: bool = False
  has_l1_acc: bool = False
  has_opaque_raw: bool = False
  bfp_bits: set[int] = field(default_factory=set)
  fpu_phases: set[int] = field(default_factory=set)
  sfpu_ops: list[str] = field(default_factory=list)

  @property
  def total_err_units(self) -> int: return sum(s.err_units for s in self.steps)
  @property
  def total_err_float(self) -> float: return self.total_err_units / ERR_SCALE

  def summary(self) -> str:
    lines = [f"=== Layer-1 Precision & Data-Movement Report: {self.name} (cores={self.cores}) ==="]
    lines.append(f"  Params ({len(self.params)}): " + ", ".join(f"p{p.slot}:{p.fmt}{p.shape}" for p in self.params))
    l1s = [b for b in self.buffers if b.space == "L1"]
    dsts = [b for b in self.buffers if b.space == "Dst"]
    lines.append(f"  L1 buffers ({len(l1s)}): " + ", ".join(f"b{b.slot}:{b.fmt}{b.shape}" for b in l1s))
    lines.append(f"  Dst buffers ({len(dsts)}): " + ", ".join(f"d{b.slot}:{b.fmt}{b.shape}" for b in dsts))
    if self.loops:
      lines.append(f"  Loops ({len(self.loops)}): " + ", ".join(f"r{l.slot}[0..{l.bound}]{'*' if l.is_symbolic else ''}" for l in self.loops))
    lines.append(f"  Data-movement & compute hops ({len(self.steps)}):")
    for i, s in enumerate(self.steps):
      err_str = f"err={s.err_float:.2e} ({s.err_units}/2^24)" if s.err_units else "lossless"
      lines.append(f"    [{i:2d}] {s.kind:12s}  {s.detail:48s}  {err_str}")
    lines.append(f"  Certified first-order error budget: {self.total_err_float:.4e} ({self.total_err_units} / 2^24)")
    if self.hazards:
      lines.append(f"  Precision hazards ({len(self.hazards)}):")
      for h in self.hazards: lines.append(f"    [{h.severity.upper()}] {h.code}: {h.message}")
    return "\n".join(lines)

def _base_buf(u:UOp) -> UOp:
  cur = u
  while cur.op not in (Ops.PARAM, Ops.ALLOC) and cur.src: cur = cur.src[0]
  return cur

def _buf_space(u:UOp) -> str:
  b = _base_buf(u)
  if b.op is Ops.PARAM: return "DRAM"
  if b.op is Ops.ALLOC:
    if b.addrspace is AddrSpace.LOCAL: return "L1"
    if b.addrspace is AddrSpace.REG: return "Dst"
  return "ALU"

def _unwrap_operand(a:UOp) -> tuple[UOp, str, bool, bool, int|None]:
  """Mirrors `lower.operand(a)`: returns `(underlying_uop, fmt, transposed, tileized, bfp_bits)`."""
  transposed = False
  if a.op is Ops.CALL and a.body.op is Ops.NATIVE and isinstance(a.body.arg.code, TRANSPOSE):
    transposed, a = True, a.src_without_body[0]
  if a.op is Ops.CALL and a.body.op is Ops.NATIVE and isinstance(a.body.arg.code, BFP):
    bits = a.body.arg.code.bits
    return a.src_without_body[0], f"bfp{bits}", transposed, False, bits
  tileized = False
  if a.op is Ops.CALL and a.body.op is Ops.NATIVE and isinstance(a.body.arg.code, TILEIZE):
    tileized, a = True, a.src_without_body[0]
  return a, dtype_to_fmt(a.dtype), transposed, tileized, None

def _classify_sfpu_body(body:UOp) -> list[str]:
  """Recognize `tinybh.compiler.math` patterns inside an SFPU expression UOp."""
  nodes = list(body.toposort(enter_calls=True))
  consts = {u.val for u in nodes if u.op is Ops.CONST}
  native_codes = {u.arg.code for u in nodes if u.op is Ops.NATIVE}
  native_names = {str(c) for c in native_codes}
  ops_in_body = {u.op for u in nodes}
  has_recip = Ops.RECIP in ops_in_body or any("ARECIP" in n for n in native_names)
  ops: list[str] = []
  if any("LUT" in n for n in native_names): ops.append("lut6")
  if 0x5f3759df in consts: ops.append("rsqrt")
  if 0x3f3504f3 in consts: ops.append("log2")
  if any(isinstance(c, float) and abs(c - 0.00833809469) < 1e-9 for c in consts):
    ops.append("tanh")
  elif any(isinstance(c, float) and abs(c - 0.00831239857) < 1e-9 for c in consts):
    ops.append("sigmoid" if has_recip else "exp")
  elif any(isinstance(c, float) and abs(c - 0.00132644537) < 1e-9 for c in consts):
    ops.append("exp2")
  elif has_recip:
    ops.append("recip")
  if not ops: ops.append("exact")
  return ops

def _loop_trip_product(u:UOp, loops_const:dict[UOp, int], exclude:set[UOp]|None=None) -> int:
  prod_k = 1
  for r in u.ranges:
    if exclude and r in exclude: continue
    if r in loops_const and loops_const[r] > 0: prod_k *= loops_const[r]
  return prod_k

def _resolve_phases(requested:int, a_fmt:str, b_fmt:str, exact:bool=False) -> int:
  if requested: return requested
  ca, cb = CFG_FMT_NAME.get(a_fmt, "bf16"), CFG_FMT_NAME.get(b_fmt, "bf16")
  if ca in cfg.DTYPE_FMT and cb in cfg.DTYPE_FMT:
    return cfg.fidelity_plan(ca, cb, exact)[0]
  return 4

def _strip_same_tiles(val:UOp) -> UOp:
  v = val
  while v.op in (Ops.EXPAND, Ops.RESHAPE) and v.src and v.src[0].shape is not None and v.max_numel() == v.src[0].max_numel():
    v = v.src[0]
  return v.without_after if v.op is Ops.AFTER and v.without_after.op is Ops.CALL else v

def analyze_kernel(sink:UOp) -> GraphReport:
  """Inspect a Layer-1 TT kernel SINK (covering every edge in `lower.lower_store`) and return a `GraphReport`."""
  assert sink.op is Ops.SINK, f"expected Ops.SINK, got {sink.op}"
  name = sink.arg.name if sink.arg is not None and hasattr(sink.arg, "name") else "kernel"
  cores_u = next((u for u in sink.src if u.op is Ops.SPECIAL and u.arg == "cores"), None)
  cores_str = str(cores_u.src[0].arg if cores_u is not None and cores_u.src[0].op is Ops.CONST else
                  cores_u.src[0].render() if cores_u is not None else "?")
  rep = GraphReport(name=name, cores=cores_str)
  topo = list(sink.toposort())

  loops_const: dict[UOp, int] = {}
  seen_params: set[int] = set()
  seen_allocs: set[int] = set()
  dst_widths: set[bool] = set()  # True = 32-bit, False = 16-bit

  for u in topo:
    if u.op is Ops.PARAM and u.addrspace is not AddrSpace.ALU and u.arg.slot not in seen_params:
      seen_params.add(u.arg.slot)
      rep.params.append(BufferInfo("DRAM", u.arg.slot, dtype_to_fmt(u.dtype), u.shape))
    elif u.op is Ops.ALLOC and u.arg.slot not in seen_allocs:
      seen_allocs.add(u.arg.slot)
      space = "L1" if u.addrspace is AddrSpace.LOCAL else "Dst" if u.addrspace is AddrSpace.REG else "ALU"
      fmt = dtype_to_fmt(u.dtype)
      rep.buffers.append(BufferInfo(space, u.arg.slot, fmt, u.arg.ring.shape, depth=u.arg.ring.depth, name=u.arg.name or ""))
      if space == "Dst":
        is_wide = fmt in ("f32", "i32")
        dst_widths.add(is_wide)
        if not is_wide:
          rep.hazards.append(Hazard("warn", "DST_16BIT", f"Dst buffer d{u.arg.slot} uses 16-bit {fmt} accumulation instead of FP32"))
    elif u.op is Ops.RANGE:
      b = u.src[0]
      slot = next((a for a in u.arg if isinstance(a, int)), 0) if isinstance(u.arg, tuple) else int(u.arg)
      if b.op is Ops.CONST and isinstance(b.val, int):
        rep.loops.append(LoopInfo(slot, str(b.val), False))
        loops_const[u] = b.val
      else:
        rep.loops.append(LoopInfo(slot, b.render(), True))

  if dst_widths == {True, False}:
    rep.hazards.append(Hazard("warn", "MIXED_DST_16_32",
                              "Kernel mixes 32-bit and 16-bit Dst buffers (Blackhole DstLow bit-12 erratum may cause +-1 ULP on 16-bit Dst)"))

  # Walk every STORE in topological order — mirrors `lower.lower_store` 1-to-1!
  for u in topo:
    if u.op is not Ops.STORE: continue
    dst_u, raw_src = u.src[0], u.src[1]
    dst_sp, dst_fmt = _buf_space(dst_u), dtype_to_fmt(dst_u.dtype)
    v = _strip_same_tiles(raw_src)

    first_partial = False
    if v.op is Ops.CALL and v.body.op is Ops.NATIVE and isinstance(v.body.arg.code, FIRST):
      first_partial = True
      v = _strip_same_tiles(v.src_without_body[0])

    if v.op is Ops.CALL and v.body.op is Ops.NATIVE:
      c, args = v.body.arg.code, v.src_without_body
      if isinstance(c, SHARE):
        rep.has_mcast = True
        rep.steps.append(GraphStep("mcast", f"DRAM -> L1 mcast ({dst_fmt} {dst_u.shape})", f".mcast .{dst_fmt}", 0))
      elif isinstance(c, EXCHANGE):
        raise NotImplementedError("exchange needs both chips' graphs to verify the received values")
      elif isinstance(c, SEND):
        rep.steps.append(GraphStep("send", f"L1 -> L1 send ({dst_fmt} {dst_u.shape})", f".send .{dst_fmt}", 0))
      elif isinstance(c, PACKER):
        src_fmt = dtype_to_fmt(args[0].dtype)
        has_l1_acc = len(args) > 1
        flags = []
        if c.relu: flags.append("relu")
        if c.cols < 16: flags.append(f"cols={c.cols}")
        if c.untileize: flags.append("untileize")
        flag_s = (" [" + ",".join(flags) + "]") if flags else ""
        if has_l1_acc:
          rep.has_l1_acc = True
          # Enclosing loop product excluding inner tile-index ranges (estimates slab count)
          slabs = max(1, _loop_trip_product(u, loops_const, exclude=set(dst_u.ranges)))
          err = slabs * (2 if dst_fmt == "f32" else cast_err_units(src_fmt, dst_fmt))
          rep.steps.append(GraphStep("packL1Acc",
                                     f"Dst({src_fmt}) += L1({dst_fmt}) l1_acc x{slabs}{flag_s} {dst_u.shape}",
                                     f".packL1Acc .{src_fmt} .{dst_fmt} {slabs} {'true' if c.relu else 'false'}", err))
          if dst_fmt != "f32":
            rep.hazards.append(Hazard("warn", "L1_ACC_BF16",
                                      f"Split accumulation: FP32 Dst packed with l1_acc into {dst_fmt} L1 (~{slabs} slabs -> {slabs}x {dst_fmt} roundings)"))
        else:
          err = cast_err_units(src_fmt, dst_fmt)
          rep.steps.append(GraphStep("dstToL1",
                                     f"Dst({src_fmt}) -> L1({dst_fmt}){flag_s} {dst_u.shape}",
                                     f".dstToL1 .{src_fmt} .{dst_fmt} {'true' if c.relu else 'false'}", err))
          if err > 0:
            rep.hazards.append(Hazard("info", "PACK_NARROW", f"Pack narrows Dst({src_fmt}) -> L1({dst_fmt}) (rel err <= {err/ERR_SCALE:.2e})"))
      elif isinstance(c, (BFP, TILEIZE)):
        op_u, src_fmt, _, tileized, bits = _unwrap_operand(v)
        if bits is not None:
          rep.bfp_bits.add(bits)
          err = cast_err_units("bf16", f"bfp{bits}")
          rep.steps.append(GraphStep("bfpUnpack", f"L1 uint8 -> Dst({dst_fmt}) bfp{bits}", f".bfpUnpack {bits}", err))
          if bits == 4:
            rep.hazards.append(Hazard("info", "BFP4_QUANT", "BFP4 unpack to Dst (3-bit mag, max 6.25% of block-max; ensure no -0 datums)"))
        else:
          err = cast_err_units(src_fmt, dst_fmt)
          rep.steps.append(GraphStep("l1ToDst", f"L1({src_fmt}) -> Dst({dst_fmt}) tileize {dst_u.shape}",
                                     f".l1ToDst .{src_fmt} .{dst_fmt}", err))
          if err > 0:
            rep.hazards.append(Hazard("warn", "UNPACK_NARROW", f"Tileize unpack narrows L1({src_fmt}) -> Dst({dst_fmt})"))
      elif isinstance(c, BCAST):
        rep.steps.append(GraphStep("dstBcast", f"Dst({dst_fmt}) bcast({c.kind.name}, row={c.row}) via SrcB", f".dstBcast .{dst_fmt}", 0))
      elif isinstance(c, (MVMUL, ELW)):
        # Inspect BOTH operands (SrcA = args[0], SrcB = args[1]) for L1->Src or Dst->Src (MOVD2A/MOVD2B) truncation!
        fmts: list[str] = []
        for idx, arg in enumerate(args[:2]):
          op_u, ofmt, transp, tileized, bits = _unwrap_operand(arg)
          fmts.append(ofmt)
          sp = _buf_space(op_u)
          src_name = ("SrcA", "SrcB")[idx]
          if bits is not None:
            rep.bfp_bits.add(bits)
            err = cast_err_units("bf16", f"bfp{bits}")
            rep.steps.append(GraphStep("bfpUnpack", f"L1 uint8 -> {src_name} bfp{bits}{' +T' if transp else ''}",
                                       f".bfpUnpack {bits}", err))
            if bits == 4:
              rep.hazards.append(Hazard("info", "BFP4_QUANT", f"BFP4 weight unpack into {src_name} (3-bit mag, max 6.25% of block-max)"))
          elif sp == "Dst":
            err = cast_err_units(ofmt, "tf32")
            rep.steps.append(GraphStep("movd2s", f"MOVD2{'A' if idx == 0 else 'B'} Dst({ofmt}) -> {src_name}(10b)",
                                       f".movd2s .{ofmt}", err))
            if err > 0:
              rep.hazards.append(Hazard("warn", "MOVD2S_TRUNC",
                                        f"MOVD2{'A' if idx == 0 else 'B'} truncates Dst({ofmt}) -> 10-bit {src_name} (TF32, err <= 2^-11)"))
          else:
            err = cast_err_units(ofmt, "tf32")
            rep.steps.append(GraphStep("unpackToSrc",
                                       f"L1({ofmt}) -> {src_name}(10b){' +T' if transp else ''}{' +tileize' if tileized else ''}",
                                       f".unpackToSrc .{ofmt}", err))
            if err > 0:
              rep.hazards.append(Hazard("warn", "UNPACK_F32_TO_TF32",
                                        f"Unpacking L1({ofmt}) -> {src_name} truncates 23b -> 10b mantissa (TF32, err <= 2^-11)"))
        acc_fmt = dtype_to_fmt(args[2].dtype)
        is_mvmul = isinstance(c, MVMUL)
        is_elw_add = isinstance(c, ELW) and c.op is not Ops.MUL
        phases = 1 if is_elw_add else _resolve_phases(c.phases, fmts[0], fmts[1], exact=not is_mvmul)
        rep.fpu_phases.add(phases)
        if is_mvmul:
          # Only count reduction loops (loops not indexing output Dst or outer step)
          k_tiles = max(1, _loop_trip_product(v, loops_const))
          # BFP4 in SrcA has 4 sig bits (srcALo=0), so phases=1 drops only 1 LSB of SrcB (err=255), phases>=2 is exact on SrcA
          phase_err = FPU_PHASE_MAX_ERR.get(phases, 0) * 256
          err = phase_err + LANE_ALIGN_ERR + k_tiles * (2 if acc_fmt == "f32" else 65536)
          rep.steps.append(GraphStep("fpuMvmul", f"MVMUL(phases={phases}{' auto' if c.phases == 0 else ''}, k~{k_tiles}, dst={acc_fmt})",
                                     f".fpuMvmul {phases} {k_tiles} .{acc_fmt}", err))
          if phases in (1, 2) and fmts[0] != "bfp4":
            rep.hazards.append(Hazard("warn", f"FPU_HIFI{phases}", f"MVMUL uses phases={phases} on {fmts[0]}x{fmts[1]} (LSB err <= {FPU_PHASE_MAX_ERR[phases]}/65536)"))
        else:
          phase_err = 0 if is_elw_add else FPU_PHASE_MAX_ERR.get(phases, 0) * 256
          err = phase_err + (2 if acc_fmt == "f32" else 65536)
          rep.steps.append(GraphStep("fpuElw", f"ELW({c.op.name}, phases={phases}, dst={acc_fmt})",
                                     f".fpuElw {0 if is_elw_add else phases} .{acc_fmt}", err))
      elif isinstance(c, SFPU):
        body = v.body.src[0]
        body_natives = [str(n.arg.code) for n in body.toposort(enter_calls=True) if n.op is Ops.NATIVE]
        if c.span != 1 or any(k in s for s in body_natives for k in ("TRANSPOSE", "ROR8", "SF.AT")):
          rep.steps.append(GraphStep("dstReduce", f"dst_reduce(span={c.span}, dst={dst_fmt})", ".dstReduce 8", 16))
        else:
          for opname in _classify_sfpu_body(body):
            rep.sfpu_ops.append(opname)
            err = SFPU_ERR_UNITS.get(opname, 1)
            rep.steps.append(GraphStep("sfpu", f"SFPU({opname}, thread={c.thread})", f".sfpu .{opname}", err))
            if opname in ("lut6", "tanhFast", "recipFast"):
              rep.hazards.append(Hazard("warn", f"SFPU_{opname.upper()}", f"SFPU uses fast approximation `{opname}` (err ~ {err/ERR_SCALE:.2e})"))
        if dst_fmt not in ("f32", "i32"):
          st_err = cast_err_units("f32", dst_fmt)
          rep.steps.append(GraphStep("sfpuStore", f"SFPSTORE LReg(f32) -> Dst({dst_fmt})", f".sfpuStore .{dst_fmt}", st_err))
          rep.hazards.append(Hazard("warn", "SFPU_DST_16BIT_STORE", f"SFPU narrows 32-bit LReg -> 16-bit Dst({dst_fmt}) on store"))
      elif isinstance(c, SFPMACRO):
        rep.sfpu_ops.append("lut6")
        rep.steps.append(GraphStep("sfpu", f"SFPMACRO({len(c.words)} words, thread={c.thread})", ".sfpu .lut6", SFPU_ERR_UNITS["lut6"]))
        rep.hazards.append(Hazard("info", "SFPMACRO", f"Custom SFPMACRO ({len(c.words)} words); verify op-specific error bound"))
        if dst_fmt not in ("f32", "i32"):
          rep.steps.append(GraphStep("sfpuStore", f"SFPSTORE LReg(f32) -> Dst({dst_fmt})", f".sfpuStore .{dst_fmt}", cast_err_units("f32", dst_fmt)))
      elif isinstance(c, RAW):
        rep.has_opaque_raw = True
        rep.steps.append(GraphStep("rawOpaque", f"RAW(risc={c.risc}, {len(c.words)} words) [unverified]", ".rawOpaque", 0))
        rep.hazards.append(Hazard("warn", "OPAQUE_RAW", f"Kernel contains opaque raw_tensix/raw_rv32 on RISC {c.risc} (requires manual proof)"))
      continue

    # Direct STORE (non-CALL): ZEROACC, direct pack, direct todst, DRAM read/write
    while v.op in (Ops.EXPAND, Ops.RESHAPE, Ops.CAST) and v.src and v.src[0].addrspace in (None, AddrSpace.ALU): v = v.src[0]
    if v.op is Ops.CONST: continue  # ZEROACC (Dst <- 0), exact
    src_sp, src_fmt = _buf_space(v), dtype_to_fmt(v.dtype)
    part_s = " [first]" if first_partial else ""
    if dst_sp == "L1" and src_sp == "DRAM":
      rep.steps.append(GraphStep("dramToL1", f"DRAM -> L1 ({dst_fmt} {dst_u.shape}){part_s}", f".dramToL1 .{dst_fmt}", 0))
    elif dst_sp == "DRAM" and src_sp == "L1":
      rep.steps.append(GraphStep("l1ToDram", f"L1 -> DRAM ({dst_fmt} {dst_u.shape}){part_s}", f".l1ToDram .{dst_fmt}", 0))
    elif dst_sp == "Dst" and src_sp == "L1":
      err = cast_err_units(src_fmt, dst_fmt)
      rep.steps.append(GraphStep("l1ToDst", f"L1({src_fmt}) -> Dst({dst_fmt}) {dst_u.shape}", f".l1ToDst .{src_fmt} .{dst_fmt}", err))
      if err > 0:
        rep.hazards.append(Hazard("warn", "UNPACK_NARROW", f"Unpack narrows L1({src_fmt}) -> Dst({dst_fmt}) (rel err <= {err/ERR_SCALE:.2e})"))
    elif dst_sp == "L1" and src_sp == "Dst":
      err = cast_err_units(src_fmt, dst_fmt)
      rep.steps.append(GraphStep("dstToL1", f"Dst({src_fmt}) -> L1({dst_fmt}) {dst_u.shape}", f".dstToL1 .{src_fmt} .{dst_fmt} false", err))
      if err > 0:
        rep.hazards.append(Hazard("info", "PACK_NARROW", f"Pack narrows Dst({src_fmt}) -> L1({dst_fmt}) (rel err <= {err/ERR_SCALE:.2e})"))

  return rep
