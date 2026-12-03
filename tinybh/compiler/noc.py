"""BRISC (NoC0) and NCRISC (NoC1) lowering: DRAM/host DMA, multicast (VC4), remote atomics (VC1), cross-device puts
through the ERISC bridge, and L1 copies. Each is one helper per core, emitted once and called with its arguments in
N0..N7; call sites only set up arguments."""
from __future__ import annotations
from .. import fw
from . import ir, isa
from .rv import A0, RvAsm, T0, T1, T2, ZERO, l1_ptr, sf_addr
from .split import ETH_STAGE_BYTES, Layout

# Register offsets inside a NoC command buffer (matching fw/noc.h)
TARG_LO, TARG_MID, TARG_COORD = 0x00, 0x04, 0x08
RET_LO, RET_MID, RET_COORD = 0x0C, 0x10, 0x14
PACKET_TAG, CTRL, AT_LEN_BE, AT_LEN_BE_1, AT_DATA, BRCST_EXCLUDE, CMD_CTRL = 0x18, 0x1C, 0x20, 0x24, 0x28, 0x2C, 0x40
MCAST_BUF, READ_BUF, WRITE_BUF, ATOMIC_BUF = 0, 1, 2, 3
MCAST_STAGES = 8

CTRL_BRCST_SRC_INCLUDE = 1 << 17          # ttrv/hw.py:237 (bit 17, NOT bit 6!)
PCIE_COORD = (1 << 24) | (24 << 6) | 19   # fw/hw.h PCIE_COORD
ROLE: tuple[ir.Role, ir.Role] = ("brisc", "ncrisc")
def _static_vc(vc: int) -> int: return fw.CTRL_VC_STATIC | (vc << 13)
def _noc_base(niu: int) -> int: return fw.NOC0_REGS + niu * fw.NOC_INSTANCE_OFFSET
def _cbuf(niu: int, buf: int) -> int: return _noc_base(niu) + buf * fw.CMD_BUF_STRIDE

# Helper argument / scratch registers (x24..x31): every NoC op clobbers them, so the allocator keeps values elsewhere
N0, N1, N2, N3, N4, N5, N6, N7 = 24, 25, 26, 27, 28, 29, 30, 31
NOC_SCRATCH = (N0, N1, N2, N3, N4, N5, N6, N7)
# DMA helper N4 = command buffer | tid | flags (command buffers are 0x800-aligned, so the low 11 bits are free)
DMA_WR, DMA_SYNC = 1 << 8, 1 << 9
assert fw.CMD_BUF_STRIDE == 0x800

def emit_noc_init(a: RvAsm, niu: int):
  base = _noc_base(niu)
  a.li(T0, base)
  a.li(T1, 0xFFFF); a.emit(isa.sw(rs1=T0, rs2=T1, imm=fw.NOC_CLEAR_OUTSTANDING))
  a.emit(isa.lw(rd=T2, rs1=T0, imm=fw.NOC_ID_LOGICAL))  # self coord
  for buf, is_wr, ctrl in (
    (READ_BUF, False, fw.CTRL_RESP_MARKED | _static_vc(1)),
    (WRITE_BUF, True, fw.CTRL_WRITE | fw.CTRL_RESP_MARKED | _static_vc(1)),
    (MCAST_BUF, True, fw.CTRL_WRITE | fw.CTRL_BRCST_PACKET | _static_vc(4)),
    (ATOMIC_BUF, False, 1 | _static_vc(1)),
  ):
    a.li(T0, _cbuf(niu, buf))
    a.emit(isa.sw(rs1=T0, rs2=ZERO, imm=TARG_MID if is_wr else RET_MID))
    a.emit(isa.sw(rs1=T0, rs2=T2, imm=TARG_COORD if is_wr else RET_COORD))
    a.li(T1, ctrl); a.emit(isa.sw(rs1=T0, rs2=T1, imm=CTRL))
    for off in (AT_LEN_BE_1, AT_DATA, BRCST_EXCLUDE):
      a.emit(isa.sw(rs1=T0, rs2=ZERO, imm=off))
  a.emit(isa.fence())

def _wait_idle(a: RvAsm, cbuf_reg: int):
  l = a.new_label("nid")
  a.label(l)
  a.emit(isa.lw(rd=T0, rs1=cbuf_reg, imm=CMD_CTRL))
  a.branch(isa.bne, T0, ZERO, l)

def _wait_zero(a: RvAsm, reg_addr: int):
  l = a.new_label("nwz")
  a.label(l)
  a.lw_abs(T0, reg_addr, T1)
  a.branch(isa.bne, T0, ZERO, l)

def _kick(a: RvAsm, cb: int, tmp: int = T0):
  """Issue the command programmed into the command buffer at `cb`."""
  a.emit(isa.fence()); a.li(tmp, 1); a.emit(isa.sw(rs1=cb, rs2=tmp, imm=CMD_CTRL)); a.emit(isa.fence())

def _sw(a: RvAsm, cb: int, *pairs: tuple[int, int]):
  for r, off in pairs: a.emit(isa.sw(rs1=cb, rs2=r, imm=off))

def _mov(a: RvAsm, rd: int, v: ir.Scalar):
  if isinstance(v, int): a.li(rd, v); return
  if (r := a.reg(v, rd)) != rd: a.emit(isa.addi(rd=rd, rs1=r, imm=0))

def _call(a: RvAsm, name: str, emit):
  a.call(a.require_helper(name, emit))

def _emit_dram_coord(a: RvAsm, bank_r: int, port_r: int, dst_r: int):
  a.emit(isa.slli(rd=T0, rs1=bank_r, shamt=1))
  a.emit(isa.add(rd=T0, rs1=T0, rs2=bank_r))         # 3 * bank
  a.emit(isa.add(rd=T0, rs1=T0, rs2=port_r))         # 3 * bank + port
  a.emit(isa.slli(rd=T0, rs1=T0, shamt=1))           # u16 byte offset
  a.emit(isa.lhu(rd=dst_r, rs1=T0, imm=fw.DRAM_PORTS))

def _coord(x: int, y: int) -> int: return (x + (1 if x < 7 else 3)) | ((y + 2) << 6)   # skip the DRAM column at x = 7

def _emit_worker_coord(a: RvAsm, x_val: ir.Scalar, y_val: ir.Scalar, dst_r: int):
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

def _emit_rect(a: RvAsm, lo: tuple[ir.Scalar, ir.Scalar], hi: tuple[ir.Scalar, ir.Scalar], dst_r: int, tmp: int):
  """dst_r = packed multicast rectangle start << 12 | end."""
  if all(isinstance(v, int) for v in (*lo, *hi)): a.li(dst_r, _coord(*lo) << 12 | _coord(*hi)); return
  _emit_worker_coord(a, *lo, dst_r)
  _emit_worker_coord(a, *hi, tmp)
  a.emit(isa.slli(rd=dst_r, rs1=dst_r, shamt=12)); a.emit(isa.or_(rd=dst_r, rs1=dst_r, rs2=tmp))

# ---- DRAM / host DMA ----

def _emit_dma_helper(a: RvAsm, niu: int):
  # N0 = offset into the external buffer, N1 = its u64 arg slot, N2 = L1 address, N3 = bytes, N4 = tid | DMA_WR | DMA_SYNC.
  # Chunks along DRAM pages (interleaved, bank-local) or NOC_MAX_BURST (host PCIe), at most 16 in flight per tid.
  a.emit(isa.add(rd=T0, rs1=A0, rs2=N1)); a.emit(isa.lw(rd=N1, rs1=T0, imm=4)); a.emit(isa.lw(rd=T0, rs1=T0, imm=0))
  a.emit(isa.add(rd=N0, rs1=N0, rs2=T0)); a.emit(isa.sltu(rd=T1, rs1=N0, rs2=T0)); a.emit(isa.add(rd=N1, rs1=N1, rs2=T1))
  assert (WRITE_BUF - READ_BUF) * fw.CMD_BUF_STRIDE == DMA_WR << 3   # N4 |= the read or write command buffer
  a.emit(isa.andi(rd=T0, rs1=N4, imm=DMA_WR)); a.emit(isa.slli(rd=T0, rs1=T0, shamt=3))
  a.li(T1, _cbuf(niu, READ_BUF)); a.emit(isa.add(rd=T0, rs1=T0, rs2=T1)); a.emit(isa.or_(rd=N4, rs1=N4, rs2=T0))
  a.emit(isa.andi(rd=T2, rs1=N4, imm=-2048))
  _wait_idle(a, T2)
  a.emit(isa.andi(rd=T0, rs1=N4, imm=15)); a.emit(isa.slli(rd=T0, rs1=T0, shamt=10)); a.emit(isa.sw(rs1=T2, rs2=T0, imm=PACKET_TAG))
  l_loop, l_bank, l_pcie, l_send, l_done = (a.new_label(p) for p in ("dmal", "dmab", "dmap", "dmas", "dmad"))
  a.label(l_loop)
  a.branch(isa.beq, N3, ZERO, l_done)

  # Dispatch on hi[31] (dram) and hi[30] (bank_local)
  a.emit(isa.srli(rd=T0, rs1=N1, shamt=31))
  a.branch(isa.beq, T0, ZERO, l_pcie)
  a.emit(isa.srli(rd=T0, rs1=N1, shamt=30))
  a.emit(isa.andi(rd=T0, rs1=T0, imm=1))
  a.branch(isa.bne, T0, ZERO, l_bank)

  # Interleaved DRAM (power-of-2 page, shift = (hi >> 24) & 63): index = lo>>shift | (hi&0xFFFFFF)<<(32-shift)
  a.emit(isa.srli(rd=T0, rs1=N1, shamt=24)); a.emit(isa.andi(rd=T0, rs1=T0, imm=63))   # T0 = shift
  a.li(T1, 1); a.emit(isa.sll(rd=T1, rs1=T1, rs2=T0))                                   # T1 = page
  a.emit(isa.addi(rd=T2, rs1=T1, imm=-1)); a.emit(isa.and_(rd=N6, rs1=N0, rs2=T2))      # N6 = within
  a.emit(isa.sub(rd=N5, rs1=T1, rs2=N6))                                                # page - within
  l_min1 = a.new_label("min1")
  a.branch(isa.bltu, N5, N3, l_min1); a.emit(isa.addi(rd=N5, rs1=N3, imm=0)); a.label(l_min1)
  a.emit(isa.srl(rd=T2, rs1=N0, rs2=T0))                                                # lo >> shift
  a.li(N7, 0xFFFFFF); a.emit(isa.and_(rd=N7, rs1=N1, rs2=N7))
  a.li(T1, 32); a.emit(isa.sub(rd=T1, rs1=T1, rs2=T0))
  a.emit(isa.sll(rd=N7, rs1=N7, rs2=T1)); a.emit(isa.or_(rd=T2, rs1=T2, rs2=N7))        # T2 = page index
  a.emit(isa.lw(rd=T1, rs1=ZERO, imm=fw.NUM_DRAM_BANKS))                                # banks (7 or 8)
  l_div7, l_adiv = a.new_label("div7"), a.new_label("adiv")
  a.emit(isa.addi(rd=N7, rs1=T1, imm=-8))
  a.branch(isa.bne, N7, ZERO, l_div7)
  a.emit(isa.andi(rd=N7, rs1=T2, imm=7))                                                # fast path: 8 banks
  a.emit(isa.srli(rd=T2, rs1=T2, shamt=3))
  a.j(l_adiv)
  a.label(l_div7)
  a.emit(isa.remu(rd=N7, rs1=T2, rs2=T1))                                               # N7 = bank (7 banks)
  a.emit(isa.divu(rd=T2, rs1=T2, rs2=T1))                                               # T2 = stripe
  a.label(l_adiv)
  a.emit(isa.sll(rd=T0, rs1=T2, rs2=T0)); a.emit(isa.add(rd=N6, rs1=T0, rs2=N6))        # N6 = stripe*page + within
  a.emit(isa.lw(rd=T0, rs1=ZERO, imm=fw.CORE_ID)); a.emit(isa.srli(rd=T0, rs1=T0, shamt=3))
  a.emit(isa.add(rd=T2, rs1=T2, rs2=T0))                                                # rotate across 3 ports by core_id//8
  a.li(T0, 3); a.emit(isa.remu(rd=T2, rs1=T2, rs2=T0))                                  # T2 = port = (stripe + core_id//8) % 3
  _emit_dram_coord(a, N7, T2, N7)                                                       # N7 = coord
  a.li(T1, 0)                                                                           # hi_out = 0
  a.j(l_send)

  # Bank-local DRAM (hi & 7 = bank, port = ((lo >> 14) + core_id // 8) % 3)
  a.label(l_bank)
  a.li(N5, fw.NOC_MAX_BURST)
  l_min2 = a.new_label("min2")
  a.branch(isa.bltu, N5, N3, l_min2); a.emit(isa.addi(rd=N5, rs1=N3, imm=0)); a.label(l_min2)
  a.emit(isa.addi(rd=N6, rs1=N0, imm=0))
  a.emit(isa.andi(rd=T0, rs1=N1, imm=7))
  a.emit(isa.srli(rd=T2, rs1=N0, shamt=14))
  a.emit(isa.lw(rd=T1, rs1=ZERO, imm=fw.CORE_ID)); a.emit(isa.srli(rd=T1, rs1=T1, shamt=3))
  a.emit(isa.add(rd=T2, rs1=T2, rs2=T1)); a.li(T1, 3); a.emit(isa.remu(rd=T2, rs1=T2, rs2=T1))
  _emit_dram_coord(a, T0, T2, N7)
  a.li(T1, 0)
  a.j(l_send)

  # Host PCIe
  a.label(l_pcie)
  a.li(N5, fw.NOC_MAX_BURST)
  l_min3 = a.new_label("min3")
  a.branch(isa.bltu, N5, N3, l_min3); a.emit(isa.addi(rd=N5, rs1=N3, imm=0)); a.label(l_min3)
  a.emit(isa.addi(rd=N6, rs1=N0, imm=0))
  a.emit(isa.addi(rd=T1, rs1=N1, imm=0))
  a.li(N7, PCIE_COORD)

  a.label(l_send)
  l_cap, l_wr, l_len = a.new_label("cap"), a.new_label("dwr"), a.new_label("dlen")
  a.label(l_cap)
  a.emit(isa.andi(rd=T0, rs1=N4, imm=15)); a.emit(isa.slli(rd=T0, rs1=T0, shamt=2))
  a.li(T2, _noc_base(niu) + fw.NOC_OUTSTANDING); a.emit(isa.add(rd=T2, rs1=T2, rs2=T0)); a.emit(isa.lw(rd=T0, rs1=T2, imm=0))
  a.emit(isa.sltiu(rd=T0, rs1=T0, imm=16))
  a.branch(isa.beq, T0, ZERO, l_cap)
  a.emit(isa.andi(rd=T2, rs1=N4, imm=-2048))
  _wait_idle(a, T2)
  a.emit(isa.andi(rd=T0, rs1=N4, imm=DMA_WR))
  a.branch(isa.bne, T0, ZERO, l_wr)
  _sw(a, T2, (N6, TARG_LO), (T1, TARG_MID), (N7, TARG_COORD), (N2, RET_LO))
  a.j(l_len)
  a.label(l_wr)
  _sw(a, T2, (N2, TARG_LO), (N6, RET_LO), (T1, RET_MID), (N7, RET_COORD))
  a.label(l_len)
  a.emit(isa.sw(rs1=T2, rs2=N5, imm=AT_LEN_BE))
  _kick(a, T2)
  # Advance pointers
  a.emit(isa.add(rd=N0, rs1=N0, rs2=N5)); a.emit(isa.sltu(rd=T0, rs1=N0, rs2=N5)); a.emit(isa.add(rd=N1, rs1=N1, rs2=T0))
  a.emit(isa.add(rd=N2, rs1=N2, rs2=N5))
  a.emit(isa.sub(rd=N3, rs1=N3, rs2=N5))
  a.j(l_loop)

  a.label(l_done)
  a.emit(isa.andi(rd=T2, rs1=N4, imm=-2048))
  _wait_idle(a, T2)
  l_ret = a.new_label("dret")
  a.emit(isa.andi(rd=T0, rs1=N4, imm=DMA_SYNC))
  a.branch(isa.beq, T0, ZERO, l_ret)
  a.emit(isa.andi(rd=T1, rs1=N4, imm=15)); a.emit(isa.slli(rd=T1, rs1=T1, shamt=2))
  for reg in (fw.NOC_OUTGOING, fw.NOC_OUTSTANDING):
    a.li(T2, _noc_base(niu) + reg); a.emit(isa.add(rd=T2, rs1=T2, rs2=T1))
    l = a.new_label("dwz"); a.label(l)
    a.emit(isa.lw(rd=T0, rs1=T2, imm=0)); a.branch(isa.bne, T0, ZERO, l)
  a.emit(isa.fence())
  a.label(l_ret)

def emit_dma(a: RvAsm, op: ir.DmaRd | ir.DmaWr, layout: Layout, niu: int):
  is_wr = isinstance(op, ir.DmaWr)
  _mov(a, N0, op.ext_off)
  a.li(N1, op.ext.offset)
  l1_ptr(a, layout, op.l1, op.l1_off, N2, ROLE[niu] if is_wr else None)
  _mov(a, N3, op.nbytes)
  flags = DMA_WR if is_wr else 0
  if op.tid is None: a.li(N4, flags | DMA_SYNC | (2 if is_wr else 1))   # synchronous: fw tids 1 (reads) / 2 (writes)
  elif isinstance(op.tid, int): a.li(N4, flags | op.tid)                # async: dma_wait(tid) completes it
  else: a.emit(isa.ori(rd=N4, rs1=a.reg(op.tid, T0), imm=flags))
  _call(a, "__dma", lambda asm: _emit_dma_helper(asm, niu))

def emit_dma_wait(a: RvAsm, op: ir.DmaWait, niu: int):
  regs = (fw.NOC_OUTGOING, fw.NOC_OUTSTANDING) if op.wait_wr else (fw.NOC_OUTSTANDING,)
  if isinstance(op.tid, int):
    for reg in regs:
      _wait_zero(a, _noc_base(niu) + reg + op.tid * 4)
  else:
    for reg in regs:
      a.li(T1, _noc_base(niu) + reg); a.emit(isa.slli(rd=T0, rs1=a.reg(op.tid, T0), shamt=2))
      a.emit(isa.add(rd=T1, rs1=T1, rs2=T0))
      l = a.new_label("nwt")
      a.label(l)
      a.emit(isa.lw(rd=T0, rs1=T1, imm=0))
      a.branch(isa.bne, T0, ZERO, l)
  a.emit(isa.fence())

# ---- Multicast, unicast puts and remote atomics (on this device, or another one through the ERISC bridge) ----

def _mcast_rects(rect: ir.Rect) -> list[ir.Rect]:
  if isinstance(rect.x0, int) and isinstance(rect.x1, int) and rect.x0 <= 6 < rect.x1:
    return [ir.Rect(rect.x0, rect.y0, 6, rect.y1), ir.Rect(7, rect.y0, rect.x1, rect.y1)]
  return [rect]

def _emit_eth_chunked_helper(a: RvAsm, niu: int, eth_stage: int):
  # N2 = ETH_LINK_COORDS[CORE_ID % ETH_LINK_COUNT]
  a.emit(isa.lw(rd=T0, rs1=ZERO, imm=fw.CORE_ID))
  a.emit(isa.lw(rd=T1, rs1=ZERO, imm=fw.ETH_LINK_COUNT))
  a.emit(isa.remu(rd=T0, rs1=T0, rs2=T1))
  a.emit(isa.slli(rd=T0, rs1=T0, shamt=1))
  a.emit(isa.lhu(rd=N2, rs1=T0, imm=fw.ETH_LINK_COORDS))
  a.li(N6, eth_stage)
  a.emit(isa.addi(rd=N7, rs1=N6, imm=64))  # 16B-aligned local scratch for INCR_GET return & TX_DONE readback

  l_chunk = a.new_label("echk")
  a.label(l_chunk)
  a.emit(isa.lw(rd=N1, rs1=N6, imm=28))    # remaining
  a.li(N0, fw.ETH_SLOT_BYTES)
  l_cmin = a.new_label("ecmin")
  a.branch(isa.bltu, N0, N1, l_cmin)
  a.emit(isa.addi(rd=N0, rs1=N1, imm=0))
  a.label(l_cmin)                          # N0 = chunk (0..2048)
  a.emit(isa.sub(rd=N1, rs1=N1, rs2=N0))   # N1 = remaining_after
  a.emit(isa.sw(rs1=N6, rs2=N1, imm=28))
  a.emit(isa.sw(rs1=N6, rs2=N0, imm=12))   # hdr.nbytes = chunk
  a.li(T0, 0)
  l_noflg = a.new_label("enoflg")
  a.branch(isa.bne, N1, ZERO, l_noflg)
  a.emit(isa.lw(rd=T0, rs1=N6, imm=24))    # final_flag_addr on last chunk
  a.label(l_noflg)
  a.emit(isa.sw(rs1=N6, rs2=T0, imm=16))   # hdr.flag_addr

  # 1. Claim monotonic TX ring ticket via non-posted NOC_AT_INS_INCR_GET (+1) on ERISC1.ETH_TX_TICKET
  a.lw_abs(N3, _noc_base(niu) + fw.NOC_ATOMIC_RESP_RECEIVED, T0)
  a.li(N4, _cbuf(niu, ATOMIC_BUF))
  _wait_idle(a, N4)
  a.li(T0, fw.ETH_TX_TICKET); a.emit(isa.sw(rs1=N4, rs2=T0, imm=TARG_LO))
  a.emit(isa.sw(rs1=N4, rs2=ZERO, imm=TARG_MID))
  a.emit(isa.sw(rs1=N4, rs2=N2, imm=TARG_COORD))
  a.emit(isa.sw(rs1=N4, rs2=N7, imm=RET_LO))
  a.li(T0, 3 << 10); a.emit(isa.sw(rs1=N4, rs2=T0, imm=PACKET_TAG))
  a.li(T0, 1 | fw.CTRL_RESP_MARKED | _static_vc(1)); a.emit(isa.sw(rs1=N4, rs2=T0, imm=CTRL))
  a.li(T0, (1 << 12) | (31 << 2)); a.emit(isa.sw(rs1=N4, rs2=T0, imm=AT_LEN_BE))
  a.li(T0, 1); a.emit(isa.sw(rs1=N4, rs2=T0, imm=AT_DATA))
  _kick(a, N4)
  l_aw = a.new_label("eaw")
  a.label(l_aw)
  a.lw_abs(T0, _noc_base(niu) + fw.NOC_ATOMIC_RESP_RECEIVED, T1)
  a.branch(isa.beq, T0, N3, l_aw)
  a.emit(isa.fence())
  _wait_idle(a, N4)
  a.li(T0, 1 | _static_vc(1)); a.emit(isa.sw(rs1=N4, rs2=T0, imm=CTRL))
  a.emit(isa.lw(rd=N3, rs1=N7, imm=0))     # N3 = ticket

  # 2. Backpressure: wait until (ticket - ETH_TX_DONE) < ETH_RING_SLOTS
  a.li(N4, _cbuf(niu, READ_BUF))
  l_bp, l_bp_ok, l_bo = a.new_label("ebp"), a.new_label("ebpok"), a.new_label("ebo")
  a.label(l_bp)
  _wait_idle(a, N4)
  a.li(T0, 1 << 10); a.emit(isa.sw(rs1=N4, rs2=T0, imm=PACKET_TAG))
  a.li(T0, fw.ETH_TX_DONE); a.emit(isa.sw(rs1=N4, rs2=T0, imm=TARG_LO))
  a.emit(isa.sw(rs1=N4, rs2=ZERO, imm=TARG_MID))
  a.emit(isa.sw(rs1=N4, rs2=N2, imm=TARG_COORD))
  a.emit(isa.sw(rs1=N4, rs2=N7, imm=RET_LO))
  a.li(T0, 4); a.emit(isa.sw(rs1=N4, rs2=T0, imm=AT_LEN_BE))
  _kick(a, N4)
  _wait_idle(a, N4)
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTSTANDING + 1 * 4)
  a.emit(isa.fence())
  a.emit(isa.lw(rd=T0, rs1=N7, imm=0))
  a.emit(isa.sub(rd=T0, rs1=N3, rs2=T0))
  a.emit(isa.sltiu(rd=T0, rs1=T0, imm=fw.ETH_RING_SLOTS))
  a.branch(isa.bne, T0, ZERO, l_bp_ok)
  a.li(T0, 64)
  a.label(l_bo)
  a.emit(isa.addi(rd=T0, rs1=T0, imm=-1))
  a.branch(isa.bne, T0, ZERO, l_bo)
  a.j(l_bp)
  a.label(l_bp_ok)

  # 3. Write payload chunk to ERISC1.ETH_TX_DATA[slot] (acked before publishing header!)
  a.emit(isa.andi(rd=N5, rs1=N3, imm=fw.ETH_RING_MASK))   # N5 = slot
  a.li(N4, _cbuf(niu, WRITE_BUF))
  l_nodata = a.new_label("enod")
  a.branch(isa.beq, N0, ZERO, l_nodata)
  _wait_idle(a, N4)
  a.li(T0, 2 << 10); a.emit(isa.sw(rs1=N4, rs2=T0, imm=PACKET_TAG))
  a.emit(isa.lw(rd=T0, rs1=N6, imm=32))                   # local_src
  a.emit(isa.sw(rs1=N4, rs2=T0, imm=TARG_LO))
  a.emit(isa.slli(rd=T1, rs1=N5, shamt=11))               # slot * 2048
  a.li(T2, fw.ETH_TX_DATA); a.emit(isa.add(rd=T1, rs1=T1, rs2=T2))
  a.emit(isa.sw(rs1=N4, rs2=T1, imm=RET_LO))
  a.emit(isa.sw(rs1=N4, rs2=ZERO, imm=RET_MID))
  a.emit(isa.sw(rs1=N4, rs2=N2, imm=RET_COORD))
  a.emit(isa.sw(rs1=N4, rs2=N0, imm=AT_LEN_BE))
  _kick(a, N4)
  _wait_idle(a, N4)
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTGOING + 2 * 4)
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTSTANDING + 2 * 4)
  a.emit(isa.fence())
  a.label(l_nodata)

  # 4. Commit 64B EthHdr (seq = ticket + 1) to ERISC1.ETH_TX_HDR[slot]
  a.emit(isa.addi(rd=T0, rs1=N3, imm=1))
  a.emit(isa.sw(rs1=N6, rs2=T0, imm=60))
  a.emit(isa.fence())
  _wait_idle(a, N4)
  a.li(T0, 2 << 10); a.emit(isa.sw(rs1=N4, rs2=T0, imm=PACKET_TAG))
  a.emit(isa.sw(rs1=N4, rs2=N6, imm=TARG_LO))
  a.emit(isa.slli(rd=T1, rs1=N5, shamt=6))                # slot * 64
  a.li(T2, fw.ETH_TX_HDR); a.emit(isa.add(rd=T1, rs1=T1, rs2=T2))
  a.emit(isa.sw(rs1=N4, rs2=T1, imm=RET_LO))
  a.emit(isa.sw(rs1=N4, rs2=ZERO, imm=RET_MID))
  a.emit(isa.sw(rs1=N4, rs2=N2, imm=RET_COORD))
  a.li(T0, fw.ETH_HDR_BYTES); a.emit(isa.sw(rs1=N4, rs2=T0, imm=AT_LEN_BE))
  _kick(a, N4)
  _wait_idle(a, N4)
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTGOING + 2 * 4)
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTSTANDING + 2 * 4)
  a.emit(isa.fence())

  # 5. Advance local_src & dst_addr if more chunks remain
  a.emit(isa.lw(rd=N1, rs1=N6, imm=28))
  l_edone = a.new_label("eedone")
  a.branch(isa.beq, N1, ZERO, l_edone)
  a.emit(isa.lw(rd=T0, rs1=N6, imm=32)); a.emit(isa.add(rd=T0, rs1=T0, rs2=N0)); a.emit(isa.sw(rs1=N6, rs2=T0, imm=32))
  a.emit(isa.lw(rd=T0, rs1=N6, imm=8)); a.emit(isa.add(rd=T0, rs1=T0, rs2=N0)); a.emit(isa.sw(rs1=N6, rs2=T0, imm=8))
  a.j(l_chunk)
  a.label(l_edone)

def _eth_stage(layout: Layout, niu: int) -> int:
  return layout.eth_stage + niu * ETH_STAGE_BYTES

def _call_eth_chunked(a: RvAsm, layout: Layout, niu: int):
  _call(a, f"__eth_chunked", lambda asm, st=_eth_stage(layout, niu): _emit_eth_chunked_helper(asm, niu, st))

def _emit_atomic_helper(a: RvAsm, niu: int):
  # N0 = flag address, N1 = worker coord, N2 = delta: flag += delta on that worker, wait until it left this core
  a.li(N4, _cbuf(niu, ATOMIC_BUF))
  _wait_idle(a, N4)
  _sw(a, N4, (N0, TARG_LO), (ZERO, TARG_MID), (N1, TARG_COORD), (N2, AT_DATA))
  a.li(T0, 3 << 10); a.emit(isa.sw(rs1=N4, rs2=T0, imm=PACKET_TAG))
  a.li(T0, (1 << 12) | (31 << 2)); a.emit(isa.sw(rs1=N4, rs2=T0, imm=AT_LEN_BE))
  _kick(a, N4)
  _wait_idle(a, N4)
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTGOING + 3 * 4)

def _emit_atomic(a: RvAsm, layout: Layout, flag: ir.SFlag, idx: ir.Scalar, remote: tuple[ir.Scalar, ir.Scalar], delta: ir.Scalar,
                 niu: int):
  _emit_worker_coord(a, *remote, N1)
  sf_addr(a, layout, flag, idx, N0, T1)
  _mov(a, N2, delta)
  _call(a, "__atomic", lambda asm: _emit_atomic_helper(asm, niu))

def _emit_mcast_helper(a: RvAsm, niu: int, stage: int):
  # N0 = packed rect, N1 = source, N2 = destination, N3 = bytes, N5 = flag value, N6 = flag address, N7 = CTRL.
  # The payload, then the flag value on the same VC and rect (so it lands after the payload). The value goes through a
  # MCAST_STAGES-slot stage ring indexed by the value, so back-to-back multicasts of changing values (s + 1, s + 2, ...)
  # never overwrite a stage word the NIU may not have read yet.
  a.li(N4, _cbuf(niu, MCAST_BUF))
  _wait_idle(a, N4)
  a.li(T0, 3 << 10)
  _sw(a, N4, (T0, PACKET_TAG), (N7, CTRL), (N1, TARG_LO), (N2, RET_LO), (N0, RET_COORD), (N3, AT_LEN_BE))
  _kick(a, N4)
  a.emit(isa.andi(rd=T1, rs1=N5, imm=MCAST_STAGES - 1)); a.emit(isa.slli(rd=T1, rs1=T1, shamt=4))
  a.li(T2, stage); a.emit(isa.add(rd=N1, rs1=T1, rs2=T2))
  a.emit(isa.sw(rs1=N1, rs2=N5, imm=0)); a.emit(isa.fence())
  _wait_idle(a, N4)
  a.li(T0, 4)
  _sw(a, N4, (N1, TARG_LO), (N6, RET_LO), (T0, AT_LEN_BE))
  _kick(a, N4)
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTGOING + 3 * 4)

def _emit_mcast_rect(a: RvAsm, op: ir.DmaMcast, rect: ir.Rect, layout: Layout, niu: int):
  # NoC1 runs the opposite direction, so its multicast starts at the far corner
  lo_c, hi_c = ((rect.x0, rect.y0), (rect.x1, rect.y1))[::(-1 if niu == 1 else 1)]
  _emit_rect(a, lo_c, hi_c, N0, N1)
  a.addr_reg(layout.l1_addr[op.l1_src.name], op.off, N1)
  a.addr_reg(layout.l1_addr[op.l1_dst.name], op.off if op.dst_off is None else op.dst_off, N2)
  _mov(a, N3, op.nbytes)
  _mov(a, N5, op.val)
  sf_addr(a, layout, op.flag, op.idx, N6, T1)
  a.li(N7, fw.CTRL_WRITE | fw.CTRL_BRCST_PACKET | _static_vc(4) | (CTRL_BRCST_SRC_INCLUDE if op.include_self else 0))
  _call(a, "__mcast", lambda asm: _emit_mcast_helper(asm, niu, layout.mcast_stage))

def _remote_device(a: RvAsm, device: ir.Scalar, l_local: str):
  a.emit(isa.lw(rd=T1, rs1=ZERO, imm=fw.DEVICE_ID))
  a.branch(isa.beq, a.reg(device, T0), T1, l_local)

def emit_mcast(a: RvAsm, op: ir.DmaMcast, layout: Layout, niu: int):
  rects = _mcast_rects(op.rect)
  if op.device is None:
    for rect in rects: _emit_mcast_rect(a, op, rect, layout, niu)
    return
  l_local, l_done = a.new_label("mcloc"), a.new_label("mcdone")
  _remote_device(a, op.device, l_local)
  # Cross-device multicast via ERISC1 packet bridge (always NoC0 rect order; ERISC1 adapts for NoC1)
  for rect in rects:
    _emit_rect(a, (rect.x0, rect.y0), (rect.x1, rect.y1), N0, N1)
    a.li(N6, _eth_stage(layout, niu))
    a.li(T0, fw.ETH_OP_MCAST); a.emit(isa.sw(rs1=N6, rs2=T0, imm=0))
    a.emit(isa.sw(rs1=N6, rs2=N0, imm=4))
    a.addr_reg(layout.l1_addr[op.l1_src.name], op.off, T0)
    a.emit(isa.sw(rs1=N6, rs2=T0, imm=32))
    a.addr_reg(layout.l1_addr[op.l1_dst.name], op.off if op.dst_off is None else op.dst_off, T0)
    a.emit(isa.sw(rs1=N6, rs2=T0, imm=8))
    a.emit(isa.sw(rs1=N6, rs2=a.reg(op.nbytes, T0), imm=28))
    sf_addr(a, layout, op.flag, op.idx, T0, T1)
    a.emit(isa.sw(rs1=N6, rs2=T0, imm=24))
    a.emit(isa.sw(rs1=N6, rs2=a.reg(op.val, T0), imm=20))
    _call_eth_chunked(a, layout, niu)
  a.j(l_done)
  a.label(l_local)
  for rect in rects: _emit_mcast_rect(a, op, rect, layout, niu)
  a.label(l_done)

def _emit_dma_put_helper(a: RvAsm, niu: int):
  # N0 = source, N1 = destination, N2 = bytes, N3 = worker coord: acked write, NOC_MAX_BURST at a time
  cbuf = _cbuf(niu, WRITE_BUF)
  a.li(N4, cbuf)
  _wait_idle(a, N4)
  a.li(T0, 2 << 10); a.emit(isa.sw(rs1=N4, rs2=T0, imm=PACKET_TAG))
  l_loop, l_min, l_done = a.new_label("putl"), a.new_label("putm"), a.new_label("putd")
  a.label(l_loop)
  a.branch(isa.beq, N2, ZERO, l_done)
  a.li(N5, fw.NOC_MAX_BURST)
  a.branch(isa.bltu, N5, N2, l_min); a.emit(isa.addi(rd=N5, rs1=N2, imm=0)); a.label(l_min)
  _wait_idle(a, N4)
  _sw(a, N4, (N0, TARG_LO), (N1, RET_LO), (ZERO, RET_MID), (N3, RET_COORD), (N5, AT_LEN_BE))
  _kick(a, N4)
  a.emit(isa.add(rd=N0, rs1=N0, rs2=N5))
  a.emit(isa.add(rd=N1, rs1=N1, rs2=N5))
  a.emit(isa.sub(rd=N2, rs1=N2, rs2=N5))
  a.j(l_loop)
  a.label(l_done)
  _wait_idle(a, N4)
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTGOING + 2 * 4)
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTSTANDING + 2 * 4)
  a.emit(isa.fence())

def emit_dma_put(a: RvAsm, op: ir.DmaPut, layout: Layout, niu: int):
  l1_ptr(a, layout, op.l1_src, op.off, N0, ROLE[niu])
  a.addr_reg(layout.l1_addr[op.l1_dst.name], op.off if op.dst_off is None else op.dst_off, N1)
  _mov(a, N2, op.nbytes)
  _emit_worker_coord(a, op.remote[0], op.remote[1], N3)
  def local():
    _call(a, "__dma_put", lambda asm: _emit_dma_put_helper(asm, niu))
    if op.flag is not None: _emit_atomic(a, layout, op.flag, op.idx, op.remote, op.delta, niu)
  if op.device is None: local(); return
  l_local, l_done = a.new_label("putloc"), a.new_label("putdone")
  _remote_device(a, op.device, l_local)
  # Cross-device unicast put (with optional fused completion atomic) via ERISC1 bridge
  a.li(N6, _eth_stage(layout, niu))
  a.li(T0, fw.ETH_OP_PUT)
  _sw(a, N6, (T0, 0), (N3, 4), (N1, 8), (N2, 28), (N0, 32))
  if op.flag is not None:
    sf_addr(a, layout, op.flag, op.idx, T0, T1)
    a.emit(isa.sw(rs1=N6, rs2=T0, imm=24))
    a.emit(isa.sw(rs1=N6, rs2=a.reg(op.delta, T0), imm=20))
  else: _sw(a, N6, (ZERO, 24), (ZERO, 20))
  _call_eth_chunked(a, layout, niu)
  a.j(l_done)
  a.label(l_local)
  local()
  a.label(l_done)

def emit_sync_add(a: RvAsm, op: ir.SyncAdd, layout: Layout, niu: int):
  if op.remote is None:
    sf_addr(a, layout, op.flag, op.idx, N0, T1)
    a.emit(isa.amoadd(rd=ZERO, rs1=N0, rs2=a.reg(op.delta, T1)))
    a.emit(isa.fence())
    return
  if op.device is None: _emit_atomic(a, layout, op.flag, op.idx, op.remote, op.delta, niu); return
  l_local, l_done = a.new_label("saloc"), a.new_label("sadone")
  _remote_device(a, op.device, l_local)
  _emit_worker_coord(a, op.remote[0], op.remote[1], N1)
  sf_addr(a, layout, op.flag, op.idx, N0, T1)
  a.li(N6, _eth_stage(layout, niu))
  a.li(T0, fw.ETH_OP_ATOMIC); a.emit(isa.sw(rs1=N6, rs2=T0, imm=0))
  _sw(a, N6, (N1, 4), (ZERO, 8), (N0, 24), (ZERO, 28), (ZERO, 32))
  a.emit(isa.sw(rs1=N6, rs2=a.reg(op.delta, T0), imm=20))
  _call_eth_chunked(a, layout, niu)
  a.j(l_done)
  a.label(l_local)
  _emit_atomic(a, layout, op.flag, op.idx, op.remote, op.delta, niu)
  a.label(l_done)

# ---- L1 -> L1 copy / zero fill ----

def _emit_l1_copy_helper(a: RvAsm, zero: bool):
  # N0 = source (unused for zero), N1 = destination, N2 = bytes per block (multiple of 4), N3 = blocks, N4 = block stride
  l_block, l_wide, l_tail, l_next = (a.new_label(p) for p in ("cpb", "cpw", "cpt", "cpn"))
  a.emit(isa.sub(rd=N4, rs1=N4, rs2=N2))   # gap from the end of one block to the start of the next
  a.label(l_block)
  a.emit(isa.addi(rd=N6, rs1=N2, imm=0))
  a.label(l_wide)                          # 16 B at a time (4 loads in flight)
  a.emit(isa.addi(rd=T0, rs1=N6, imm=-16)); a.branch(isa.blt, T0, ZERO, l_tail)
  data = (ZERO,) * 4 if zero else (T0, T1, T2, N5)
  if not zero:
    for i, r in enumerate(data): a.emit(isa.lw(rd=r, rs1=N0, imm=4 * i))
    a.emit(isa.addi(rd=N0, rs1=N0, imm=16))
  for i, r in enumerate(data): a.emit(isa.sw(rs1=N1, rs2=r, imm=4 * i))
  a.emit(isa.addi(rd=N1, rs1=N1, imm=16)); a.emit(isa.addi(rd=N6, rs1=N6, imm=-16))
  a.j(l_wide)
  a.label(l_tail)                          # the last < 16 B, a word at a time
  a.branch(isa.beq, N6, ZERO, l_next)
  if not zero: a.emit(isa.lw(rd=T0, rs1=N0, imm=0)); a.emit(isa.addi(rd=N0, rs1=N0, imm=4))
  a.emit(isa.sw(rs1=N1, rs2=ZERO if zero else T0, imm=0))
  a.emit(isa.addi(rd=N1, rs1=N1, imm=4)); a.emit(isa.addi(rd=N6, rs1=N6, imm=-4))
  a.j(l_tail)
  a.label(l_next)
  if not zero: a.emit(isa.add(rd=N0, rs1=N0, rs2=N4))
  a.emit(isa.add(rd=N1, rs1=N1, rs2=N4))
  a.emit(isa.addi(rd=N3, rs1=N3, imm=-1))
  a.branch(isa.bne, N3, ZERO, l_block)

def emit_l1_copy(a: RvAsm, op: ir.L1Copy, layout: Layout):
  if op.src is not None: l1_ptr(a, layout, op.src, op.src_off, N0, op.role)
  l1_ptr(a, layout, op.dst, op.dst_off, N1)
  a.li(N2, op.nbytes); a.li(N3, op.count); a.li(N4, op.stride)
  zero = op.src is None
  _call(a, "__l1_zero" if zero else "__l1_copy", lambda asm: _emit_l1_copy_helper(asm, zero))
