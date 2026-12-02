"""BRISC (NoC0) and NCRISC (NoC1) DMA, multicast (VC4), and remote atomic (VC1) RV32 lowering."""
from __future__ import annotations
from .. import fw
from . import ir, isa
from .rv import A0, RvAsm, T0, T1, T2, ZERO
from .split import ETH_STAGE_BYTES, Layout

# Register offsets inside a NoC command buffer (matching fw/noc.h)
TARG_LO, TARG_MID, TARG_COORD = 0x00, 0x04, 0x08
RET_LO, RET_MID, RET_COORD = 0x0C, 0x10, 0x14
PACKET_TAG, CTRL, AT_LEN_BE, AT_LEN_BE_1, AT_DATA, BRCST_EXCLUDE, CMD_CTRL = 0x18, 0x1C, 0x20, 0x24, 0x28, 0x2C, 0x40
MCAST_BUF, READ_BUF, WRITE_BUF, ATOMIC_BUF = 0, 1, 2, 3

CTRL_BRCST_SRC_INCLUDE = 1 << 17          # ttrv/hw.py:237 (bit 17, NOT bit 6!)
PCIE_COORD = (1 << 24) | (24 << 6) | 19   # fw/hw.h PCIE_COORD
def _static_vc(vc: int) -> int: return fw.CTRL_VC_STATIC | (vc << 13)
def _noc_base(niu: int) -> int: return fw.NOC0_REGS + niu * fw.NOC_INSTANCE_OFFSET
def _cbuf(niu: int, buf: int) -> int: return _noc_base(niu) + buf * fw.CMD_BUF_STRIDE

# Extra scratch regs used strictly inside NoC loops (spilled/restored on stack if needed; here x28..x31 are reserved when NoC is active)
N0, N1, N2, N3, N4, N5, N6, N7 = 24, 25, 26, 27, 28, 29, 30, 31
NOC_SCRATCH = (N0, N1, N2, N3, N4, N5, N6, N7)

def emit_noc_init(a: RvAsm, niu: int):
  """Initialize NIU command buffers once in BRISC/NCRISC prologue (matches fw/noc.c:noc_init)."""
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

def _emit_dram_coord(a: RvAsm, bank_r: int, port_r: int, dst_r: int):
  """Lookup DRAM_PORTS[bank][port] pre-loaded into L1 at fw.DRAM_PORTS (5 branchless RV32 insns)."""
  a.emit(isa.slli(rd=T0, rs1=bank_r, shamt=1))
  a.emit(isa.add(rd=T0, rs1=T0, rs2=bank_r))         # 3 * bank
  a.emit(isa.add(rd=T0, rs1=T0, rs2=port_r))         # 3 * bank + port
  a.emit(isa.slli(rd=T0, rs1=T0, shamt=1))           # u16 byte offset
  a.emit(isa.lhu(rd=dst_r, rs1=T0, imm=fw.DRAM_PORTS))

def _emit_worker_coord(a: RvAsm, x_val: ir.Scalar, y_val: ir.Scalar, dst_r: int):
  """Logical worker (x, y) -> physical translated NoC0 coord (y+2)<<6 | (x + (1 if x<7 else 3))."""
  rx = a.reg(x_val, T0)
  a.emit(isa.sltiu(rd=T2, rs1=rx, imm=7))
  a.emit(isa.addi(rd=dst_r, rs1=rx, imm=3))
  a.emit(isa.slli(rd=T2, rs1=T2, shamt=1))
  a.emit(isa.sub(rd=dst_r, rs1=dst_r, rs2=T2))
  ry = a.reg(y_val, T1)
  a.emit(isa.addi(rd=T1, rs1=ry, imm=2))
  a.emit(isa.slli(rd=T1, rs1=T1, shamt=6))
  a.emit(isa.or_(rd=dst_r, rs1=dst_r, rs2=T1))

def _emit_dma_helper(a: RvAsm, niu: int, is_wr: bool, async_op: bool):
  """Shared per-role DMA loop subroutine. Args: N0=ext_lo, N1=ext_hi, N2=l1_addr, N3=nbytes, (async_op: N4=tid)."""
  tid = 2 if is_wr else 1
  cbuf = _cbuf(niu, WRITE_BUF if is_wr else READ_BUF)
  cb = T2 if async_op else N4

  a.li(cb, cbuf)
  _wait_idle(a, cb)
  if async_op: a.emit(isa.slli(rd=T0, rs1=N4, shamt=10))
  else: a.li(T0, tid << 10)
  a.emit(isa.sw(rs1=cb, rs2=T0, imm=PACKET_TAG))

  # Chunked transfer loop (decodes interleaved DRAM / bank-local DRAM / PCIe per device.py)
  # N5 = chunk size, N6 = addr_lo_out, N7 = coord, T1 = hi_out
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

  # Issue packet (cap in-flight ops to 16 via OUTSTANDING so all 8 DRAM banks stay saturated; 1-insn lw via GP_MMIO)
  a.label(l_send)
  if not is_wr or async_op:
    l_cap = a.new_label("cap")
    a.label(l_cap)
    if async_op:
      a.li(T2, _noc_base(niu) + fw.NOC_OUTSTANDING); a.emit(isa.slli(rd=T0, rs1=N4, shamt=2))
      a.emit(isa.add(rd=T2, rs1=T2, rs2=T0)); a.emit(isa.lw(rd=T0, rs1=T2, imm=0))
    else:
      a.lw_abs(T0, _noc_base(niu) + fw.NOC_OUTSTANDING + tid * 4, T2)
    a.emit(isa.sltiu(rd=T0, rs1=T0, imm=16))
    a.branch(isa.beq, T0, ZERO, l_cap)
  if async_op: a.li(cb, cbuf)
  _wait_idle(a, cb)
  if is_wr:
    a.emit(isa.sw(rs1=cb, rs2=N2, imm=TARG_LO))
    a.emit(isa.sw(rs1=cb, rs2=N6, imm=RET_LO))
    a.emit(isa.sw(rs1=cb, rs2=T1, imm=RET_MID))
    a.emit(isa.sw(rs1=cb, rs2=N7, imm=RET_COORD))
  else:
    a.emit(isa.sw(rs1=cb, rs2=N6, imm=TARG_LO))
    a.emit(isa.sw(rs1=cb, rs2=T1, imm=TARG_MID))
    a.emit(isa.sw(rs1=cb, rs2=N7, imm=TARG_COORD))
    a.emit(isa.sw(rs1=cb, rs2=N2, imm=RET_LO))
  a.emit(isa.sw(rs1=cb, rs2=N5, imm=AT_LEN_BE))
  a.emit(isa.fence()); a.li(T0, 1); a.emit(isa.sw(rs1=cb, rs2=T0, imm=CMD_CTRL)); a.emit(isa.fence())

  # Advance pointers
  a.emit(isa.add(rd=N0, rs1=N0, rs2=N5)); a.emit(isa.sltu(rd=T0, rs1=N0, rs2=N5)); a.emit(isa.add(rd=N1, rs1=N1, rs2=T0))
  a.emit(isa.add(rd=N2, rs1=N2, rs2=N5))
  a.emit(isa.sub(rd=N3, rs1=N3, rs2=N5))
  a.j(l_loop)

  a.label(l_done)
  if async_op: a.li(cb, cbuf)
  _wait_idle(a, cb)
  if async_op: return
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTGOING + tid * 4)
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTSTANDING + tid * 4)
  a.emit(isa.fence())

def emit_dma(a: RvAsm, op: ir.DmaRd | ir.DmaWr, layout: Layout, niu: int):
  """Lower DmaRd / DmaWr via a shared per-role RV32 subroutine (keeps code compact)."""
  is_wr = isinstance(op, ir.DmaWr)
  atid = op.tid   # async op: issue only, dma_wait(tid) completes it

  # N0 = lo, N1 = hi (64-bit ext addr + ext_off), N2 = local L1 addr, N3 = bytes left
  a.emit(isa.lw(rd=N0, rs1=A0, imm=op.ext.offset))
  a.emit(isa.lw(rd=N1, rs1=A0, imm=op.ext.offset + 4))
  off_r = a.reg(op.ext_off, T0)
  if off_r != ZERO:
    a.emit(isa.add(rd=N0, rs1=N0, rs2=off_r))
    a.emit(isa.sltu(rd=T1, rs1=N0, rs2=off_r))
    a.emit(isa.add(rd=N1, rs1=N1, rs2=T1))
  a.addr_reg(layout.l1_addr[op.l1.name], op.l1_off, N2)
  # Add ring slot offset when depth > 1: (counter % depth) * align64(nbytes)
  if op.l1.depth > 1 and op.l1.name in layout.cb_addr:
    role: ir.Role = "brisc" if niu == 0 else "ncrisc"
    coff = layout.cb_cons_offset(op.l1.name, role) if is_wr else 0
    a.lw_abs(T1, layout.cb_addr[op.l1.name] + coff, T0)
    if op.l1.depth & (op.l1.depth - 1) == 0:
      a.emit(isa.andi(rd=T1, rs1=T1, imm=op.l1.depth - 1))
    else:
      a.li(T2, op.l1.depth); a.emit(isa.remu(rd=T1, rs1=T1, rs2=T2))
    stride = (op.l1.nbytes + 63) & ~63
    if stride & (stride - 1) == 0:
      a.emit(isa.slli(rd=T1, rs1=T1, shamt=stride.bit_length() - 1))
    else:
      a.li(T2, stride); a.emit(isa.mul(rd=T1, rs1=T1, rs2=T2))
    a.emit(isa.add(rd=N2, rs1=N2, rs2=T1))
  if isinstance(op.nbytes, int): a.li(N3, op.nbytes)
  else:
    r_nb = a.reg(op.nbytes, N3)
    if r_nb != N3: a.emit(isa.addi(rd=N3, rs1=r_nb, imm=0))
  if atid is not None:
    if isinstance(atid, int): a.li(N4, atid)
    else:
      r_tid = a.reg(atid, N4)
      if r_tid != N4: a.emit(isa.addi(rd=N4, rs1=r_tid, imm=0))

  hname = f"__dma_{'wr' if is_wr else 'rd'}{'_a' if atid is not None else ''}_{niu}"
  a.call(a.require_helper(hname, lambda asm, n=niu, w=is_wr, ao=(atid is not None): _emit_dma_helper(asm, n, w, ao)))

def emit_dma_wait(a: RvAsm, op: ir.DmaWait, niu: int):
  """Spin until every async read/write issued with transaction id op.tid has completed."""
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

MCAST_STAGES = 8

def _mcast_rects(rect: ir.Rect) -> list[ir.Rect]:
  """Split static worker rects crossing Blackhole's physical DRAM/ETH columns between logical x=6 and x=7."""
  if isinstance(rect.x0, int) and isinstance(rect.x1, int) and rect.x0 <= 6 < rect.x1:
    return [ir.Rect(rect.x0, rect.y0, 6, rect.y1), ir.Rect(7, rect.y0, rect.x1, rect.y1)]
  return [rect]

def _emit_eth_chunked_helper(a: RvAsm, niu: int, eth_stage: int):
  """Shared per-role cross-device packet sender over resident ERISC1 bridge.
  Caller populates eth_stage: +0 op, +4 dst_coord, +8 dst_addr, +20 flag_val, +24 final_flag_addr, +28 remaining, +32 local_src.
  Chunks remaining bytes into ETH_SLOT_BYTES (2048 B) ring slots, attaching final_flag_addr to the final chunk."""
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
  a.emit(isa.fence()); a.li(T0, 1); a.emit(isa.sw(rs1=N4, rs2=T0, imm=CMD_CTRL)); a.emit(isa.fence())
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
  a.emit(isa.fence()); a.li(T0, 1); a.emit(isa.sw(rs1=N4, rs2=T0, imm=CMD_CTRL)); a.emit(isa.fence())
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
  a.emit(isa.fence()); a.li(T1, 1); a.emit(isa.sw(rs1=N4, rs2=T1, imm=CMD_CTRL)); a.emit(isa.fence())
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
  a.emit(isa.fence()); a.li(T1, 1); a.emit(isa.sw(rs1=N4, rs2=T1, imm=CMD_CTRL)); a.emit(isa.fence())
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
  """Per-role staging area: BRISC (NoC0) and NCRISC (NoC1) can both send cross-device in the same kernel."""
  return layout.eth_stage + niu * ETH_STAGE_BYTES

def _call_eth_chunked(a: RvAsm, layout: Layout, niu: int):
  hname = f"__eth_chunked_{niu}"
  a.call(a.require_helper(hname, lambda asm, n=niu, st=_eth_stage(layout, niu): _emit_eth_chunked_helper(asm, n, st)))

def _emit_sflag_addr(a: RvAsm, flag: ir.SFlag, idx: ir.Scalar, layout: Layout, dst_r: int):
  fbase = layout.sf_addr[flag.name]
  if isinstance(idx, int): a.li(dst_r, fbase + idx * 16)
  else:
    a.emit(isa.slli(rd=dst_r, rs1=a.reg(idx, dst_r), shamt=4))
    a.li(T2, fbase)
    a.emit(isa.add(rd=dst_r, rs1=dst_r, rs2=T2))

def _emit_local_atomic_inc(a: RvAsm, faddr_r: int, coord_r: int, delta: ir.Scalar, niu: int):
  a.li(N4, _cbuf(niu, ATOMIC_BUF))
  _wait_idle(a, N4)
  a.emit(isa.sw(rs1=N4, rs2=faddr_r, imm=TARG_LO))
  a.emit(isa.sw(rs1=N4, rs2=ZERO, imm=TARG_MID))
  a.emit(isa.sw(rs1=N4, rs2=coord_r, imm=TARG_COORD))
  a.li(T0, 3 << 10); a.emit(isa.sw(rs1=N4, rs2=T0, imm=PACKET_TAG))
  a.li(T0, (1 << 12) | (31 << 2)); a.emit(isa.sw(rs1=N4, rs2=T0, imm=AT_LEN_BE))
  a.emit(isa.sw(rs1=N4, rs2=a.reg(delta, T0), imm=AT_DATA))
  a.emit(isa.fence()); a.li(T0, 1); a.emit(isa.sw(rs1=N4, rs2=T0, imm=CMD_CTRL)); a.emit(isa.fence())
  _wait_idle(a, N4)
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTGOING + 3 * 4)

def emit_mcast(a: RvAsm, op: ir.DmaMcast, layout: Layout, niu: int):
  """Two-step ordered VC4 multicast (on this device or transparently over ERISC1 when device != self).
  Automatically splits static rects spanning the physical DRAM column gap (logical x=6 -> x=7)."""
  rects = _mcast_rects(op.rect)
  if op.device is None:
    for rect in rects: _emit_mcast_rect(a, op, rect, layout, niu)
    return
  l_local, l_done = a.new_label("mcloc"), a.new_label("mcdone")
  a.emit(isa.lw(rd=T1, rs1=ZERO, imm=fw.DEVICE_ID))
  a.branch(isa.beq, a.reg(op.device, T0), T1, l_local)
  # Cross-device multicast via ERISC1 packet bridge (always NoC0 rect order; ERISC1 adapts for NoC1)
  for rect in rects:
    _emit_worker_coord(a, rect.x0, rect.y0, N0)
    _emit_worker_coord(a, rect.x1, rect.y1, N1)
    a.emit(isa.slli(rd=N0, rs1=N0, shamt=12)); a.emit(isa.or_(rd=N0, rs1=N0, rs2=N1))
    a.li(N6, _eth_stage(layout, niu))
    a.li(T0, fw.ETH_OP_MCAST); a.emit(isa.sw(rs1=N6, rs2=T0, imm=0))
    a.emit(isa.sw(rs1=N6, rs2=N0, imm=4))
    a.addr_reg(layout.l1_addr[op.l1_src.name], op.off, T0)
    a.emit(isa.sw(rs1=N6, rs2=T0, imm=32))
    a.addr_reg(layout.l1_addr[op.l1_dst.name], op.off if op.dst_off is None else op.dst_off, T0)
    a.emit(isa.sw(rs1=N6, rs2=T0, imm=8))
    a.emit(isa.sw(rs1=N6, rs2=a.reg(op.nbytes, T0), imm=28))
    _emit_sflag_addr(a, op.flag, op.idx, layout, T0)
    a.emit(isa.sw(rs1=N6, rs2=T0, imm=24))
    a.emit(isa.sw(rs1=N6, rs2=a.reg(op.val, T0), imm=20))
    _call_eth_chunked(a, layout, niu)
  a.j(l_done)
  a.label(l_local)
  for rect in rects: _emit_mcast_rect(a, op, rect, layout, niu)
  a.label(l_done)

def _emit_mcast_rect(a: RvAsm, op: ir.DmaMcast, rect: ir.Rect, layout: Layout, niu: int):
  a.li(N4, _cbuf(niu, MCAST_BUF))
  # packed rect = start<<12 | end; NoC1 runs the opposite direction, so its multicast starts at the far corner
  lo_c, hi_c = ((rect.x0, rect.y0), (rect.x1, rect.y1))[::(-1 if niu == 1 else 1)]
  _emit_worker_coord(a, *lo_c, N0)
  _emit_worker_coord(a, *hi_c, N1)
  a.emit(isa.slli(rd=N0, rs1=N0, shamt=12)); a.emit(isa.or_(rd=N0, rs1=N0, rs2=N1))
  ctrl = fw.CTRL_WRITE | fw.CTRL_BRCST_PACKET | _static_vc(4) | (CTRL_BRCST_SRC_INCLUDE if op.include_self else 0)
  _wait_idle(a, N4)
  a.li(T0, 3 << 10); a.emit(isa.sw(rs1=N4, rs2=T0, imm=PACKET_TAG))
  a.li(T0, ctrl); a.emit(isa.sw(rs1=N4, rs2=T0, imm=CTRL))
  off_r = a.reg(op.off, T1)
  a.li(T0, layout.l1_addr[op.l1_src.name])
  if off_r != ZERO: a.emit(isa.add(rd=T0, rs1=T0, rs2=off_r))
  a.emit(isa.sw(rs1=N4, rs2=T0, imm=TARG_LO))
  if op.dst_off is not None: off_r = a.reg(op.dst_off, T1)
  a.li(T0, layout.l1_addr[op.l1_dst.name])
  if off_r != ZERO: a.emit(isa.add(rd=T0, rs1=T0, rs2=off_r))
  a.emit(isa.sw(rs1=N4, rs2=T0, imm=RET_LO))
  a.emit(isa.sw(rs1=N4, rs2=N0, imm=RET_COORD))
  a.emit(isa.sw(rs1=N4, rs2=a.reg(op.nbytes, T0), imm=AT_LEN_BE))
  a.emit(isa.fence()); a.li(T0, 1); a.emit(isa.sw(rs1=N4, rs2=T0, imm=CMD_CTRL)); a.emit(isa.fence())
  # Ordered 1-word flag write on same VC4 & rect (both mcast_stage and faddr are 16B-aligned!). The value goes through a
  # MCAST_STAGES-slot stage ring indexed by the value, so back-to-back multicasts of changing values (s + 1, s + 2, ...)
  # never overwrite a stage word the NIU may not have read yet.
  faddr = layout.sf_addr[op.flag.name]
  v = a.reg(op.val, T0)
  a.emit(isa.andi(rd=T1, rs1=v, imm=MCAST_STAGES - 1)); a.emit(isa.slli(rd=T1, rs1=T1, shamt=4))
  a.li(T2, layout.mcast_stage); a.emit(isa.add(rd=N1, rs1=T1, rs2=T2))       # N1 = stage slot (rect packed in N0)
  a.emit(isa.sw(rs1=N1, rs2=v, imm=0)); a.emit(isa.fence())
  _wait_idle(a, N4)
  a.emit(isa.sw(rs1=N4, rs2=N1, imm=TARG_LO))
  if isinstance(op.idx, int): a.li(T0, faddr + op.idx * 16)
  else: a.emit(isa.slli(rd=T0, rs1=a.reg(op.idx, T0), shamt=4)); a.li(T1, faddr); a.emit(isa.add(rd=T0, rs1=T0, rs2=T1))
  a.emit(isa.sw(rs1=N4, rs2=T0, imm=RET_LO))
  a.li(T0, 4); a.emit(isa.sw(rs1=N4, rs2=T0, imm=AT_LEN_BE))
  a.emit(isa.fence()); a.li(T0, 1); a.emit(isa.sw(rs1=N4, rs2=T0, imm=CMD_CTRL)); a.emit(isa.fence())
  _wait_zero(a, _noc_base(niu) + fw.NOC_OUTGOING + 3 * 4)

def _emit_dma_put_helper(a: RvAsm, niu: int):
  """Shared per-role acked unicast L1->L1 write loop. Args: N0=local_src, N1=remote_dst, N2=nbytes, N3=remote_coord."""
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
  a.emit(isa.sw(rs1=N4, rs2=N0, imm=TARG_LO))
  a.emit(isa.sw(rs1=N4, rs2=N1, imm=RET_LO))
  a.emit(isa.sw(rs1=N4, rs2=ZERO, imm=RET_MID))
  a.emit(isa.sw(rs1=N4, rs2=N3, imm=RET_COORD))
  a.emit(isa.sw(rs1=N4, rs2=N5, imm=AT_LEN_BE))
  a.emit(isa.fence()); a.li(T0, 1); a.emit(isa.sw(rs1=N4, rs2=T0, imm=CMD_CTRL)); a.emit(isa.fence())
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
  """Lower DmaPut (acked unicast worker-to-worker L1 write, local or cross-device via ERISC1)."""
  a.addr_reg(layout.l1_addr[op.l1_src.name], op.off, N0)
  if op.l1_src.depth > 1 and op.l1_src.name in layout.cb_addr:
    role: ir.Role = "brisc" if niu == 0 else "ncrisc"
    a.lw_abs(T1, layout.cb_addr[op.l1_src.name] + layout.cb_cons_offset(op.l1_src.name, role), T0)
    if op.l1_src.depth & (op.l1_src.depth - 1) == 0:
      a.emit(isa.andi(rd=T1, rs1=T1, imm=op.l1_src.depth - 1))
    else:
      a.li(T2, op.l1_src.depth); a.emit(isa.remu(rd=T1, rs1=T1, rs2=T2))
    stride = (op.l1_src.nbytes + 63) & ~63
    if stride & (stride - 1) == 0:
      a.emit(isa.slli(rd=T1, rs1=T1, shamt=stride.bit_length() - 1))
    else:
      a.li(T2, stride); a.emit(isa.mul(rd=T1, rs1=T1, rs2=T2))
    a.emit(isa.add(rd=N0, rs1=N0, rs2=T1))
  a.addr_reg(layout.l1_addr[op.l1_dst.name], op.off if op.dst_off is None else op.dst_off, N1)
  if isinstance(op.nbytes, int): a.li(N2, op.nbytes)
  else:
    r = a.reg(op.nbytes, N2)
    if r != N2: a.emit(isa.addi(rd=N2, rs1=r, imm=0))
  _emit_worker_coord(a, op.remote[0], op.remote[1], N3)
  if op.device is None:
    a.call(a.require_helper(f"__dma_put_{niu}", lambda asm, n=niu: _emit_dma_put_helper(asm, n)))
    if op.flag is not None:
      _emit_sflag_addr(a, op.flag, op.idx, layout, N0)
      _emit_worker_coord(a, op.remote[0], op.remote[1], N1)
      _emit_local_atomic_inc(a, N0, N1, op.delta, niu)
    return
  l_local, l_done = a.new_label("putloc"), a.new_label("putdone")
  a.emit(isa.lw(rd=T1, rs1=ZERO, imm=fw.DEVICE_ID))
  a.branch(isa.beq, a.reg(op.device, T0), T1, l_local)
  # Cross-device unicast put (with optional fused completion atomic) via ERISC1 bridge
  a.li(N6, _eth_stage(layout, niu))
  a.li(T0, fw.ETH_OP_PUT); a.emit(isa.sw(rs1=N6, rs2=T0, imm=0))
  a.emit(isa.sw(rs1=N6, rs2=N3, imm=4))
  a.emit(isa.sw(rs1=N6, rs2=N1, imm=8))
  a.emit(isa.sw(rs1=N6, rs2=N2, imm=28))
  a.emit(isa.sw(rs1=N6, rs2=N0, imm=32))
  if op.flag is not None:
    _emit_sflag_addr(a, op.flag, op.idx, layout, T0)
    a.emit(isa.sw(rs1=N6, rs2=T0, imm=24))
    a.emit(isa.sw(rs1=N6, rs2=a.reg(op.delta, T0), imm=20))
  else:
    a.emit(isa.sw(rs1=N6, rs2=ZERO, imm=24))
    a.emit(isa.sw(rs1=N6, rs2=ZERO, imm=20))
  _call_eth_chunked(a, layout, niu)
  a.j(l_done)
  a.label(l_local)
  a.call(a.require_helper(f"__dma_put_{niu}", lambda asm, n=niu: _emit_dma_put_helper(asm, n)))
  if op.flag is not None:
    _emit_sflag_addr(a, op.flag, op.idx, layout, N0)
    _emit_worker_coord(a, op.remote[0], op.remote[1], N1)
    _emit_local_atomic_inc(a, N0, N1, op.delta, niu)
  a.label(l_done)

def emit_sync_add(a: RvAsm, op: ir.SyncAdd, layout: Layout, niu: int):
  """Local L1 atomic add or remote VC1 NoC atomic increment (local device or cross-device via ERISC1)."""
  _emit_sflag_addr(a, op.flag, op.idx, layout, N0)
  if op.remote is None:
    d = a.reg(op.delta, T1)
    a.emit(isa.amoadd(rd=ZERO, rs1=N0, rs2=d))
    a.emit(isa.fence())
    return
  _emit_worker_coord(a, op.remote[0], op.remote[1], N1)
  if op.device is None:
    _emit_local_atomic_inc(a, N0, N1, op.delta, niu)
    return
  l_local, l_done = a.new_label("saloc"), a.new_label("sadone")
  a.emit(isa.lw(rd=T1, rs1=ZERO, imm=fw.DEVICE_ID))
  a.branch(isa.beq, a.reg(op.device, T0), T1, l_local)
  a.li(N6, _eth_stage(layout, niu))
  a.li(T0, fw.ETH_OP_ATOMIC); a.emit(isa.sw(rs1=N6, rs2=T0, imm=0))
  a.emit(isa.sw(rs1=N6, rs2=N1, imm=4))
  a.emit(isa.sw(rs1=N6, rs2=ZERO, imm=8))
  a.emit(isa.sw(rs1=N6, rs2=a.reg(op.delta, T0), imm=20))
  a.emit(isa.sw(rs1=N6, rs2=N0, imm=24))
  a.emit(isa.sw(rs1=N6, rs2=ZERO, imm=28))
  a.emit(isa.sw(rs1=N6, rs2=ZERO, imm=32))
  _call_eth_chunked(a, layout, niu)
  a.j(l_done)
  a.label(l_local)
  _emit_local_atomic_inc(a, N0, N1, op.delta, niu)
  a.label(l_done)

def _resolve_l1_ptr(a: RvAsm, buf: ir.L1Buf, off: ir.Scalar, layout: Layout, is_prod: bool, dst_reg: int,
                    role: ir.Role | None = None):
  """Compute exact L1 byte address (including CB ring slot offset when depth > 1) into `dst_reg` (N0/N1)."""
  a.addr_reg(layout.l1_addr[buf.name], off, dst_reg)
  if buf.depth > 1 and buf.name in layout.cb_addr:
    coff = 0 if is_prod else layout.cb_cons_offset(buf.name, role)
    a.lw_abs(T1, layout.cb_addr[buf.name] + coff, T0)
    if buf.depth & (buf.depth - 1) == 0:
      a.emit(isa.andi(rd=T1, rs1=T1, imm=buf.depth - 1))
    else:
      a.li(T2, buf.depth); a.emit(isa.remu(rd=T1, rs1=T1, rs2=T2))
    stride = (buf.nbytes + 63) & ~63
    if stride & (stride - 1) == 0:
      a.emit(isa.slli(rd=T1, rs1=T1, shamt=stride.bit_length() - 1))
    else:
      a.li(T2, stride); a.emit(isa.mul(rd=T1, rs1=T1, rs2=T2))
    a.emit(isa.add(rd=dst_reg, rs1=dst_reg, rs2=T1))

def _emit_l1_copy_body(a: RvAsm, nbytes: int, stride: int, count: int):
  """4-wide pipelined lw/sw copy from N0 -> N1 (zero load-use stalls on Baby RISC-V!)."""
  regs4 = (T0, T1, T2, N2)
  for c in range(count):
    base = c * stride
    if base + nbytes - 4 >= 2048:
      a.li(N3, base)
      a.emit(isa.add(rd=N0, rs1=N0, rs2=N3))
      a.emit(isa.add(rd=N1, rs1=N1, rs2=N3))
      base = 0
    off = 0
    while off + 16 <= nbytes:
      for k in range(4): a.emit(isa.lw(rd=regs4[k], rs1=N0, imm=base + off + k * 4))
      for k in range(4): a.emit(isa.sw(rs1=N1, rs2=regs4[k], imm=base + off + k * 4))
      off += 16
    while off < nbytes:
      a.emit(isa.lw(rd=T0, rs1=N0, imm=base + off))
      a.emit(isa.sw(rs1=N1, rs2=T0, imm=base + off))
      off += 4

def emit_l1_copy(a: RvAsm, op: ir.L1Copy, layout: Layout):
  """Lower L1Copy via a compact shared 4-wide pipelined helper (resolves base+CB once!)."""
  _resolve_l1_ptr(a, op.src, op.src_off, layout, False, N0, role=op.role)
  _resolve_l1_ptr(a, op.dst, op.dst_off, layout, True, N1, role=op.role)
  hname = f"__l1cp_{op.nbytes}_{op.stride}_{op.count}"
  a.call(a.require_helper(hname, lambda asm, nb=op.nbytes, st=op.stride, cn=op.count: _emit_l1_copy_body(asm, nb, st, cn)))

def _emit_l1_zero_body(a: RvAsm, nbytes: int, stride: int, count: int):
  for c in range(count):
    base = c * stride
    if base + nbytes - 4 >= 2048:
      a.li(N3, base)
      a.emit(isa.add(rd=N1, rs1=N1, rs2=N3))
      base = 0
    for off in range(0, nbytes, 4):
      a.emit(isa.sw(rs1=N1, rs2=ZERO, imm=base + off))

def emit_l1_zero(a: RvAsm, op: ir.L1Zero, layout: Layout):
  """Lower L1Zero via a compact shared helper (resolves base+CB once!)."""
  _resolve_l1_ptr(a, op.dst, op.dst_off, layout, True, N1, role=op.role)
  hname = f"__l1zr_{op.nbytes}_{op.stride}_{op.count}"
  a.call(a.require_helper(hname, lambda asm, nb=op.nbytes, st=op.stride, cn=op.count: _emit_l1_zero_body(asm, nb, st, cn)))
