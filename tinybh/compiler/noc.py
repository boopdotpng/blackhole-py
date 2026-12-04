"""BRISC (NoC0) and NCRISC (NoC1) lowering. The NoC work itself (DRAM/host DMA, multicast, puts, remote atomics, the
cross-device ERISC bridge, L1 copies) is in the resident worker firmware (fw/kernel_noc.c); a kernel puts the arguments
in a0..a7 and calls the firmware's entry through its fixed jump table (fw.KAPI_*)."""
from __future__ import annotations
from .. import fw
from . import ir, isa
from .rv import A0, A1, A2, A3, A4, A5, A6, A7, RA, RvAsm, T0, T1, T2, ZERO, l1_ptr, sf_addr
from .split import Layout

# What a firmware call may overwrite: the RISC-V calling convention's caller-saved registers, minus t3..t6, which the
# worker firmware is built never to touch (fw.WORKER_FIXED_REGS). The allocator keeps live values elsewhere.
CALL_CLOBBERS = (RA, T0, T1, T2, A0, A1, A2, A3, A4, A5, A6, A7)
ROLE: tuple[ir.Role, ir.Role] = ("brisc", "ncrisc")

def call(a: RvAsm, entry: int):
  assert 0 <= entry < 2048, f"firmware entry {entry:#x} is not reachable from x0"
  a.emit(isa.jalr(rd=RA, rs1=ZERO, imm=entry))

def _mov(a: RvAsm, rd: int, v: ir.Scalar):
  if isinstance(v, int): a.li(rd, v); return
  if (r := a.reg(v, rd)) != rd: a.emit(isa.addi(rd=rd, rs1=r, imm=0))

def emit_noc_init(a: RvAsm, niu: int):
  a.li(A0, niu); call(a, fw.KAPI_NOC_INIT)

def _coord(x: int, y: int) -> int: return (x + (1 if x < 7 else 3)) | ((y + 2) << 6)   # skip the DRAM column at x = 7

def _emit_worker_coord(a: RvAsm, x_val: ir.Scalar, y_val: ir.Scalar, dst_r: int):
  """dst_r = translated NoC coord of logical worker (x, y). Clobbers T0..T2."""
  assert dst_r not in (T0, T1, T2), "coordinate destination aliases its scratch registers"
  if isinstance(x_val, int) and isinstance(y_val, int): a.li(dst_r, _coord(x_val, y_val)); return
  rx = a.reg(x_val, T0)
  a.emit(isa.sltiu(rd=T2, rs1=rx, imm=7))
  a.emit(isa.addi(rd=dst_r, rs1=rx, imm=3))
  a.emit(isa.slli(rd=T2, rs1=T2, shamt=1))
  a.emit(isa.sub(rd=dst_r, rs1=dst_r, rs2=T2))
  ry = a.reg(y_val, T1)
  a.emit(isa.addi(rd=T1, rs1=ry, imm=2))
  a.emit(isa.slli(rd=T1, rs1=T1, shamt=6))
  a.emit(isa.or_(rd=dst_r, rs1=dst_r, rs2=T1))

def _emit_rect(a: RvAsm, lo: tuple[ir.Scalar, ir.Scalar], hi: tuple[ir.Scalar, ir.Scalar], dst_r: int):
  """dst_r = packed multicast rectangle start << 12 | end. A7 holds the far corner."""
  assert dst_r != A7
  x0, y0 = lo
  x1, y1 = hi
  if isinstance(x0, int) and isinstance(y0, int) and isinstance(x1, int) and isinstance(y1, int):
    a.li(dst_r, _coord(x0, y0) << 12 | _coord(x1, y1)); return
  _emit_worker_coord(a, *lo, dst_r)
  _emit_worker_coord(a, *hi, A7)
  a.emit(isa.slli(rd=dst_r, rs1=dst_r, shamt=12)); a.emit(isa.or_(rd=dst_r, rs1=dst_r, rs2=A7))

def _dst_off(op: ir.DmaMcast | ir.DmaPut) -> ir.Scalar: return op.off if op.dst_off is None else op.dst_off

# ---- DRAM / host DMA ----

def emit_dma(a: RvAsm, op: ir.DmaRd | ir.DmaWr, layout: Layout, niu: int):
  is_wr = isinstance(op, ir.DmaWr)
  l1_ptr(a, layout, op.l1, op.l1_off, A2, ROLE[niu] if is_wr else None, op.ahead)
  _mov(a, A0, op.ext_off)
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=op.ext.offset))
  _mov(a, A3, op.nbytes)
  _mov(a, A4, 0 if op.tid is None else op.tid)   # tid == 0: synchronous
  a.li(A5, int(is_wr)); a.li(A6, niu)
  call(a, fw.KAPI_DMA)

def emit_stream_fill(a: RvAsm, op: ir.StreamFill, layout: Layout, niu: int):
  """k_stream_fill(&ext, off, slot, size | rows << 24, state, rect, leader, members << 24 | slots << 16 | stride / 64)."""
  assert niu == 0, "stream fills run on BRISC"
  _emit_rect(a, (op.rect.x0, op.rect.y0), (op.rect.x1, op.rect.y1), A5)   # (uses A7 as scratch: first)
  _emit_worker_coord(a, *op.leader, A6)
  low = op.l1.depth << 16 | op.stride // 64
  if isinstance(op.members, int): a.li(A7, op.members << 24 | low)
  else:
    r = a.reg(op.members, T0)
    a.emit(isa.slli(rd=A7, rs1=r, shamt=24))
    a.emit(isa.or_(rd=A7, rs1=A7, rs2=a.const(low, T1)))
  l1_ptr(a, layout, op.l1, 0, A2, None)   # the producer's slot (the CB reserve before this made it free)
  _mov(a, A1, op.ext_off)
  a.emit(isa.addi(rd=A0, rs1=a.args, imm=op.ext.offset))
  a.li(A3, op.nbytes | op.rows << 24)
  sf_addr(a, layout, op.flag, 0, A4, T1)
  call(a, fw.KAPI_STREAM_FILL)

def emit_dma_wait(a: RvAsm, op: ir.DmaWait, niu: int):
  _mov(a, A0, op.tid); a.li(A1, 0 if not op.wait_wr else 1 if op.sent_only else 2); a.li(A2, niu)
  call(a, fw.KAPI_DMA_WAIT)

# ---- Multicast, unicast puts and remote atomics (on this device, or another one through the ERISC bridge) ----

def _mcast_rects(rect: ir.Rect) -> list[ir.Rect]:
  """A rectangle may span the DRAM columns: their routers forward the broadcast and their tiles opt out of it
  (tt-isa-documentation NoC README, broadcast receivers). One multicast is never slower than splitting at the gap
  (bench/mcast.py: 130 cores, 768 KB, NoC0 44 vs 57 us)."""
  return [rect]

def _on_device(a: RvAsm, device: ir.Scalar | None, remote, local):
  """local() when `device` is None or this device, else remote() (a send through the ERISC bridge)."""
  if device is None: local(); return
  l_local, l_done = a.new_label("loc"), a.new_label("rdone")
  a.emit(isa.lw(rd=T1, rs1=ZERO, imm=fw.DEVICE_ID))
  a.branch(isa.beq, a.reg(device, T0), T1, l_local)
  remote()
  a.j(l_done)
  a.label(l_local)
  local()
  a.label(l_done)

def _eth_send(a: RvAsm, kind: int, niu: int):
  """A0 = ETH_OP_*, A1..A6 set by the caller."""
  a.li(A0, kind); a.li(A7, niu); call(a, fw.KAPI_ETH_SEND)

def emit_mcast(a: RvAsm, op: ir.DmaMcast, layout: Layout, niu: int):
  rects = _mcast_rects(op.rect)
  def args():   # A2 = dst, A3 = bytes, A4 = src (eth order), A5 = flag, A6 = value
    a.addr_reg(layout.l1_addr[op.l1_dst.name], _dst_off(op), A2)
    _mov(a, A3, op.nbytes)
    a.addr_reg(layout.l1_addr[op.l1_src.name], op.off, A4)
    if op.flag is None: a.li(A5, 0)   # payload only
    else: sf_addr(a, layout, op.flag, op.idx, A5, T1)
    _mov(a, A6, op.val)
  def local():
    for r in rects:
      # NoC1 runs the opposite direction, so its multicast starts at the far corner
      lo, hi = ((r.x0, r.y0), (r.x1, r.y1))[::(-1 if niu == 1 else 1)]
      args()
      _emit_rect(a, lo, hi, A0)   # firmware order: rect, src, dst, size, val, flag, include_self, niu
      a.emit(isa.addi(rd=A1, rs1=A4, imm=0))
      a.emit(isa.addi(rd=A4, rs1=A6, imm=0))
      a.li(A6, int(op.include_self)); a.li(A7, niu)
      call(a, fw.KAPI_MCAST)
  def remote():   # always NoC0 rect order; ERISC1 adapts for NoC1
    for r in rects:
      args()
      _emit_rect(a, (r.x0, r.y0), (r.x1, r.y1), A1)
      _eth_send(a, fw.ETH_OP_MCAST, niu)
  _on_device(a, op.device, remote, local)

def emit_dma_put(a: RvAsm, op: ir.DmaPut, layout: Layout, niu: int):
  def local():
    l1_ptr(a, layout, op.l1_src, op.off, A0, ROLE[niu])
    a.addr_reg(layout.l1_addr[op.l1_dst.name], _dst_off(op), A1)
    _mov(a, A2, op.nbytes)
    _emit_worker_coord(a, *op.remote, A3)
    a.li(A4, niu)
    call(a, fw.KAPI_PUT)
    if op.flag is not None: _emit_atomic(a, layout, op.flag, op.idx, op.remote, op.delta, niu)
  def remote():   # the completion flag travels in the same packet
    _emit_worker_coord(a, *op.remote, A1)
    a.addr_reg(layout.l1_addr[op.l1_dst.name], _dst_off(op), A2)
    _mov(a, A3, op.nbytes)
    l1_ptr(a, layout, op.l1_src, op.off, A4, ROLE[niu])
    if op.flag is None: a.li(A5, 0); a.li(A6, 0)
    else: sf_addr(a, layout, op.flag, op.idx, A5, T1); _mov(a, A6, op.delta)
    _eth_send(a, fw.ETH_OP_PUT, niu)
  _on_device(a, op.device, remote, local)

def _emit_atomic(a: RvAsm, layout: Layout, flag: ir.SFlag, idx: ir.Scalar, remote: tuple[ir.Scalar, ir.Scalar],
                 delta: ir.Scalar, niu: int):
  _emit_worker_coord(a, *remote, A1)
  sf_addr(a, layout, flag, idx, A0, T1)
  _mov(a, A2, delta)
  a.li(A3, niu)
  call(a, fw.KAPI_ATOMIC)

def emit_sync_add(a: RvAsm, op: ir.SyncAdd, layout: Layout, niu: int):
  target = op.remote
  if target is None:   # this core's own flag: an AMO, no NoC
    r = sf_addr(a, layout, op.flag, op.idx, T2, T1)
    a.emit(isa.amoadd(rd=ZERO, rs1=r, rs2=a.reg(op.delta, T1)))
    a.emit(isa.fence())
    return
  def remote():
    _emit_worker_coord(a, *target, A1)
    a.li(A2, 0); a.li(A3, 0); a.li(A4, 0)
    sf_addr(a, layout, op.flag, op.idx, A5, T1)
    _mov(a, A6, op.delta)
    _eth_send(a, fw.ETH_OP_ATOMIC, niu)
  _on_device(a, op.device, remote, lambda: _emit_atomic(a, layout, op.flag, op.idx, target, op.delta, niu))

# ---- L1 -> L1 copy / zero fill ----

def emit_l1_copy(a: RvAsm, op: ir.L1Copy, layout: Layout):
  l1_ptr(a, layout, op.dst, op.dst_off, A0)
  if op.src is None:
    a.li(A1, op.nbytes); a.li(A2, op.count); a.li(A3, op.stride)
    call(a, fw.KAPI_L1_ZERO)
    return
  l1_ptr(a, layout, op.src, op.src_off, A1, op.role)
  a.li(A2, op.nbytes); a.li(A3, op.count); a.li(A4, op.stride)
  call(a, fw.KAPI_L1_COPY)
