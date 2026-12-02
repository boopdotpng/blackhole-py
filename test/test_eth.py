"""Unit, RV32 emulation, and 2-card Blackhole hardware tests for transparent cross-device dma_put / dma_mcast / sync_add."""
import os, struct, time, unittest
import numpy as np
import tinybh as bh
from tinybh import DRAM, dtypes, fw
from tinybh.compiler import compile_with_layout, split_kernel
from tinybh.eth import eth_noc_coord


# ---- Minimal RV32IM + Blackhole NIU / ERISC1 behavioral emulator (catches real RV32/NoC bugs without silicon) ----

def _sext(val: int, bits: int) -> int:
  sign = 1 << (bits - 1)
  return (val & (sign - 1)) - (val & sign)


class _SimNIU:
  """Models Blackhole NoC0/NoC1 NIU command buffers + atomic/write/read execution against simulated tile L1s."""
  def __init__(self, base: int, self_coord: int, tiles: dict[int, bytearray]):
    self.base, self.self_coord, self.tiles = base, self_coord, tiles
    self.regs = bytearray(0x4000)
    struct.pack_into("<I", self.regs, fw.NOC_ID_LOGICAL, self_coord)
    self.atomic_resp = 0
    self.wr_acks = 0
    self.local_puts: list[tuple[int, int, bytes]] = []
    self.local_mcasts: list[tuple[int, int, bytes]] = []
    self.local_atomics: list[tuple[int, int, int]] = []

  def read32(self, off: int) -> int:
    if off == fw.NOC_ATOMIC_RESP_RECEIVED: return self.atomic_resp
    if off == fw.NOC_WR_ACK_RECEIVED: return self.wr_acks
    return struct.unpack_from("<I", self.regs, off)[0]

  def write32(self, off: int, val: int):
    val &= 0xFFFFFFFF
    struct.pack_into("<I", self.regs, off, val)
    if (off & 0x7FF) == 0x40 and val == 1:  # CMD_CTRL trigger
      buf = off >> 11
      self._exec_cmd(buf)
      struct.pack_into("<I", self.regs, off, 0)

  def _exec_cmd(self, buf: int):
    b = buf * 0x800
    r = lambda o: struct.unpack_from("<I", self.regs, b + o)[0]
    targ_lo, targ_coord = r(0x00), r(0x08)
    ret_lo, ret_coord = r(0x0C), r(0x14)
    ctrl, at_len, at_data = r(0x1C), r(0x20), r(0x28)
    is_at = (ctrl & 1) != 0
    is_wr = (ctrl & fw.CTRL_WRITE) != 0
    is_mcast = (ctrl & fw.CTRL_BRCST_PACKET) != 0
    is_marked = (ctrl & fw.CTRL_RESP_MARKED) != 0

    if is_at:
      ins = (at_len >> 12) & 0xF
      assert ins == 1, f"unexpected atomic ins {ins}"
      mem = self.tiles[targ_coord]
      old = struct.unpack_from("<I", mem, targ_lo)[0]
      struct.pack_into("<I", mem, targ_lo, (old + at_data) & 0xFFFFFFFF)
      if is_marked:
        rmem = self.tiles[ret_coord]
        struct.pack_into("<I", rmem, ret_lo, old)
        self.atomic_resp = (self.atomic_resp + 1) & 0xFFFFFFFF
      else:
        self.local_atomics.append((targ_coord, targ_lo, at_data))
    elif is_mcast:
      data = bytes(self.tiles[targ_coord][targ_lo:targ_lo + at_len])
      self.local_mcasts.append((ret_coord, ret_lo, data))
      # Rect (start << 12 | end); NoC1 names the far corner first, so normalize before delivering.
      ca, cb = (ret_coord >> 12) & 0xFFF, ret_coord & 0xFFF
      xs, ys = sorted((ca & 63, cb & 63)), sorted((ca >> 6, cb >> 6))
      for c, mem in self.tiles.items():
        if c != self.self_coord and xs[0] <= (c & 63) <= xs[1] and ys[0] <= (c >> 6) <= ys[1]:
          mem[ret_lo:ret_lo + at_len] = data
    elif is_wr:
      data = bytes(self.tiles[targ_coord][targ_lo:targ_lo + at_len])
      self.tiles[ret_coord][ret_lo:ret_lo + at_len] = data
      if is_marked: self.wr_acks += 1
      self.local_puts.append((ret_coord, ret_lo, data))
    else:
      data = bytes(self.tiles[targ_coord][targ_lo:targ_lo + at_len])
      self.tiles[ret_coord][ret_lo:ret_lo + at_len] = data


class _Rv32:
  """Steppable RV32IM core. `mem` maps an address to (bytearray, offset) for L1/LDM, or returns None for MMIO, which
  goes through mmio_rd / mmio_wr(addr[, value])."""
  def __init__(self, code: bytes, pc: int, regions: list[tuple[int, bytearray]], mmio_rd, mmio_wr, *,
               sp: int = 0xFFB01FF0, a0: int = 0, code_base: int = 0, end_pc: int | None = None):
    self.code, self.code_base, self.pc, self.regions = code, code_base, pc, regions
    self.mmio_rd, self.mmio_wr = mmio_rd, mmio_wr
    self.regs = [0] * 32
    self.regs[2], self.regs[10] = sp, a0
    self.end_pc = end_pc
    self.done = False

  def _find(self, a: int, n: int):
    for base, mem in self.regions:
      if base <= a and a + n <= base + len(mem): return mem, a - base
    return None, 0

  def ld(self, a: int, n: int, signed: bool = False) -> int:
    a &= 0xFFFFFFFF
    mem, off = self._find(a, n)
    if mem is None:
      assert n == 4, f"sub-word MMIO read {a:#x}"
      return self.mmio_rd(a) & 0xFFFFFFFF
    v = int.from_bytes(mem[off:off + n], "little")
    return _sext(v, 8 * n) & 0xFFFFFFFF if signed else v

  def st(self, a: int, n: int, v: int):
    a &= 0xFFFFFFFF
    mem, off = self._find(a, n)
    if mem is None:
      assert n == 4, f"sub-word MMIO write {a:#x}"
      return self.mmio_wr(a, v & 0xFFFFFFFF)
    mem[off:off + n] = (v & ((1 << (8 * n)) - 1)).to_bytes(n, "little")

  def step(self, n: int = 1):
    regs = self.regs
    for _ in range(n):
      if self.done: return
      pc = self.pc
      if pc == self.end_pc: self.done = True; return
      w = struct.unpack_from("<I", self.code, pc - self.code_base)[0]
      op, rd, f3 = w & 0x7F, (w >> 7) & 31, (w >> 12) & 7
      rs1, rs2, f7 = (w >> 15) & 31, (w >> 20) & 31, (w >> 25) & 0x7F
      nxt = pc + 4
      if op == 0x37: regs[rd] = w & 0xFFFFF000                                        # LUI
      elif op == 0x17: regs[rd] = (pc + (w & 0xFFFFF000)) & 0xFFFFFFFF                # AUIPC
      elif op == 0x6F:                                                                 # JAL
        imm = (((w >> 31) & 1) << 20) | (((w >> 12) & 0xFF) << 12) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3FF) << 1)
        regs[rd] = nxt; nxt = (pc + _sext(imm, 21)) & 0xFFFFFFFF
      elif op == 0x67:                                                                 # JALR
        t = nxt; nxt = (regs[rs1] + _sext(w >> 20, 12)) & ~1 & 0xFFFFFFFF; regs[rd] = t
      elif op == 0x63:                                                                 # BRANCH
        imm = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3F) << 5) | (((w >> 8) & 0xF) << 1)
        x, y = regs[rs1], regs[rs2]
        if {0: x == y, 1: x != y, 4: _sext(x, 32) < _sext(y, 32), 5: _sext(x, 32) >= _sext(y, 32), 6: x < y, 7: x >= y}[f3]:
          nxt = (pc + _sext(imm, 13)) & 0xFFFFFFFF
      elif op == 0x03:                                                                 # LOAD
        addr = regs[rs1] + _sext(w >> 20, 12)
        regs[rd] = {0: lambda: self.ld(addr, 1, True), 1: lambda: self.ld(addr, 2, True), 2: lambda: self.ld(addr, 4),
                    4: lambda: self.ld(addr, 1), 5: lambda: self.ld(addr, 2)}[f3]()
      elif op == 0x23:                                                                 # STORE
        addr = regs[rs1] + _sext(((w >> 25) << 5) | ((w >> 7) & 0x1F), 12)
        self.st(addr, {0: 1, 1: 2, 2: 4}[f3], regs[rs2])
      elif op == 0x13:                                                                 # OP-IMM
        imm, x, sh = _sext(w >> 20, 12), regs[rs1], rs2
        regs[rd] = {0: lambda: x + imm, 1: lambda: x << sh, 2: lambda: int(_sext(x, 32) < imm),
                    3: lambda: int(x < (imm & 0xFFFFFFFF)), 4: lambda: x ^ imm,
                    5: lambda: (x >> sh) if f7 == 0 else (_sext(x, 32) >> sh), 6: lambda: x | imm,
                    7: lambda: x & imm}[f3]() & 0xFFFFFFFF
      elif op == 0x33:                                                                 # OP / RV32M
        x, y = regs[rs1], regs[rs2]
        sx, sy = _sext(x, 32), _sext(y, 32)
        if f7 == 1:
          regs[rd] = {0: lambda: x * y, 1: lambda: (sx * sy) >> 32, 2: lambda: (sx * y) >> 32, 3: lambda: (x * y) >> 32,
                      4: lambda: (int(sx / sy) if sy else -1), 5: lambda: (x // y if y else 0xFFFFFFFF),
                      6: lambda: (sx - sy * int(sx / sy) if sy else sx), 7: lambda: (x % y if y else x)}[f3]() & 0xFFFFFFFF
        else:
          regs[rd] = {0: lambda: (x - y) if f7 == 0x20 else (x + y), 1: lambda: x << (y & 31),
                      2: lambda: int(sx < sy), 3: lambda: int(x < y), 4: lambda: x ^ y,
                      5: lambda: (sx >> (y & 31)) if f7 == 0x20 else (x >> (y & 31)), 6: lambda: x | y,
                      7: lambda: x & y}[f3]() & 0xFFFFFFFF
      elif op == 0x0F: pass                                                            # FENCE
      elif op == 0x73: pass                                                            # CSR (ignored)
      elif op == 0x2F:                                                                 # amoadd.w
        old = self.ld(regs[rs1], 4); self.st(regs[rs1], 4, old + regs[rs2]); regs[rd] = old
      else:
        raise AssertionError(f"unsupported RV32 opcode {op:#x} word {w:#010x} at pc={pc:#x}")
      regs[0] = 0
      self.pc = nxt


def _niu_mmio(niu0: "_SimNIU", niu1: "_SimNIU"):
  def rd(a: int) -> int:
    if 0xFFB20000 <= a < 0xFFB24000: return niu0.read32(a - 0xFFB20000)
    if 0xFFB30000 <= a < 0xFFB34000: return niu1.read32(a - 0xFFB30000)
    raise AssertionError(f"unmapped read32 {a:#x}")
  def wr(a: int, v: int):
    if 0xFFB20000 <= a < 0xFFB24000: return niu0.write32(a - 0xFFB20000, v)
    if 0xFFB30000 <= a < 0xFFB34000: return niu1.write32(a - 0xFFB30000, v)
    raise AssertionError(f"unmapped write32 {a:#x} = {v:#x}")
  return rd, wr


def _worker_core(code: bytes, l1: bytearray, niu0: "_SimNIU", niu1: "_SimNIU", *, args_addr: int = 0x40) -> _Rv32:
  rd, wr = _niu_mmio(niu0, niu1)
  return _Rv32(code, 0, [(0, l1), (0xFFB00000, bytearray(0x2000))], rd, wr, a0=args_addr, end_pc=len(code))


def _run_rv32_worker(code: bytes, l1: bytearray, niu0: "_SimNIU", niu1: "_SimNIU", *,
                     args_addr: int = 0x40, max_steps: int = 200000):
  """Execute compiled RV32IM worker role binary until it reaches len(code) (RET_STUB)."""
  core = _worker_core(code, l1, niu0, niu1, args_addr=args_addr)
  core.step(max_steps)
  if not core.done: raise AssertionError("RV32 worker did not terminate")


def _parse_eth_hdr(eth_l1: bytearray, slot: int) -> dict[str, int]:
  off = fw.ETH_TX_HDR + slot * fw.ETH_HDR_BYTES
  op, coord, dst, nbytes, faddr, fval = struct.unpack_from("<6I", eth_l1, off)
  seq = struct.unpack_from("<I", eth_l1, off + 60)[0]
  return dict(op=op, dst_coord=coord, dst_addr=dst, nbytes=nbytes, flag_addr=faddr, flag_val=fval, seq=seq)


class TestEthCompilerAndEmulation(unittest.TestCase):
  def test_firmware_builds_and_layout(self):
    eth_bin = fw.eth_image()
    cp_bin = fw.cp_image(8)
    wk_bin = fw.worker_image(14, 8)
    self.assertGreater(len(eth_bin), 0)
    self.assertLessEqual(len(eth_bin), fw.ETH_CODE_SIZE)
    self.assertLessEqual(len(cp_bin), fw.CP_BRISC_SIZE)
    self.assertLessEqual(len(wk_bin), fw.WORKER_FW_END - fw.WORKER_FW_BASE)
    # ERISC1 L1 map: code, stack, control, rings in order, all below the base firmware's reserved 0x70000..0x7FFFF
    self.assertLessEqual(fw.ETH_CODE_BASE + fw.ETH_CODE_SIZE, fw.ETH_STACK_TOP)
    self.assertLess(fw.ETH_STACK_TOP, fw.ETH_CTRL)
    self.assertLessEqual(fw.ETH_CTRL + fw.ETH_CTRL_BYTES, fw.ETH_TX_HDR)
    self.assertLessEqual(fw.ETH_TX_HDR + fw.ETH_RING_SLOTS * fw.ETH_HDR_BYTES, fw.ETH_RX_HDR)
    self.assertLessEqual(fw.ETH_RX_HDR + fw.ETH_RING_SLOTS * fw.ETH_HDR_BYTES, fw.ETH_TX_DATA)
    self.assertLessEqual(fw.ETH_TX_DATA + fw.ETH_RING_SLOTS * fw.ETH_SLOT_BYTES, fw.ETH_RX_DATA)
    self.assertLessEqual(fw.ETH_RX_DATA + fw.ETH_RING_SLOTS * fw.ETH_SLOT_BYTES, fw.ETH_L1_END)
    self.assertLessEqual(fw.ETH_L1_END, fw.ETH_SYSENG_RESERVED)
    # NoC atomics here never set NOC_AT_IND_32, so they hit word 0 of the 16B line: every target must be 16B-aligned
    for a in (fw.ETH_TX_TICKET, fw.ETH_BARRIER_REQ, fw.CP_ETH_BARRIER_DONE):
      self.assertEqual(a % 16, 0, hex(a))
    # TXQ2 16B packets land on 16B-aligned words
    for a in (fw.ETH_RX_WPTR, fw.ETH_PEER_RX_DONE, fw.ETH_PEER_BARRIER, fw.ETH_TX_WPTR_SRC, fw.ETH_RX_DONE_SRC,
              fw.ETH_BARRIER_SRC, fw.ETH_MCAST_STAGE, fw.ETH_TX_DONE):
      self.assertEqual(a % 16, 0, hex(a))

  def test_compiler_flags_and_static_checks(self):
    def k_local():
      a = bh.l1(2048, grid=True)
      b = bh.l1(2048, grid=True)
      sf = bh.sflag(grid=True)
      bh.dma_put(b, a, (0, 0), 2048, flag=sf)

    _, lay_local = compile_with_layout(bh.trace(k_local, grid=(2, 1)))
    self.assertFalse(lay_local.uses_remote_device)

    def k_remote():
      a = bh.l1(4096, grid=True)
      b = bh.l1(4096, grid=True)
      sf = bh.sflag(grid=True)
      bh.dma_put(b, a, (bh.core.x, bh.core.y), 4096, flag=sf, device=1 - bh.core.device)
      bh.wait(sf, 1, role="trisc0")

    imgs, lay_rem = compile_with_layout(bh.trace(k_remote, grid=(8, 9)))
    self.assertTrue(lay_rem.uses_remote_device)
    self.assertIn("brisc", imgs)
    self.assertLessEqual(lay_rem.ctrl_bytes, fw.CTRL_MAX)

    # BRISC (noc=0) and NCRISC (noc=1) sending cross-device in one kernel must not share a staging area
    def k_both():
      a = bh.l1(2048, grid=True, name="a")
      b = bh.l1(2048, grid=True, name="b")
      sf = bh.sflag(grid=True, name="sf")
      bh.dma_put(b, a, (0, 0), 2048, flag=sf, device=1, noc=0)
      bh.sync_add(sf, 1, remote=(0, 0), device=1, noc=1)
    imgs_both, lay_both = compile_with_layout(bh.trace(k_both, grid=(2, 1)))
    from tinybh.compiler.noc import _eth_stage
    self.assertNotEqual(_eth_stage(lay_both, 0), _eth_stage(lay_both, 1))
    self.assertIn("brisc", imgs_both); self.assertIn("ncrisc", imgs_both)

    # Non-grid flag with device= must fail static verification
    def k_bad():
      sf = bh.sflag()
      bh.sync_add(sf, 1, remote=(0, 0), device=1)
    with self.assertRaises(ValueError):
      split_kernel(bh.trace(k_bad, grid=(1, 1)))

  def _setup_worker(self, *, device_id: int, core_x: int, core_y: int, links: tuple[int, ...] = (11, 13)):
    phys_x = core_x + (1 if core_x < 7 else 3)
    phys_y = core_y + 2
    self_coord = (phys_y << 6) | phys_x
    l1 = bytearray(0x60000)
    eth_coords = [eth_noc_coord(ch) for ch in links]
    struct.pack_into("<3I", l1, fw.DEVICE_ID, device_id, 2, len(eth_coords))
    struct.pack_into("<I", l1, fw.CORE_X, core_x)
    struct.pack_into("<I", l1, fw.CORE_Y, core_y)
    struct.pack_into("<I", l1, fw.CORE_ID, core_x * 10 + core_y)
    struct.pack_into("<I", l1, fw.CORE_NOC, self_coord)
    struct.pack_into(f"<{len(eth_coords)}H", l1, fw.ETH_LINK_COORDS, *eth_coords)
    tiles: dict[int, bytearray] = {self_coord: l1}
    for ec in eth_coords:
      tiles[ec] = bytearray(0x80000)
    niu0 = _SimNIU(fw.NOC0_REGS, self_coord, tiles)
    niu1 = _SimNIU(fw.NOC0_REGS + fw.NOC_INSTANCE_OFFSET, self_coord, tiles)
    return l1, self_coord, eth_coords, tiles, niu0, niu1

  def test_emulate_multichunk_dma_put_and_link_striping(self):
    """4096B FP32 tile dma_put(..., flag=sf, device=1 - core.device) chunks into 2x 2048B slots with flag on last chunk."""
    def k_put():
      mine = bh.l1(4096, grid=True, name="mine")
      peer = bh.l1(4096, grid=True, name="peer")
      sf = bh.sflag(grid=True, name="sf")
      bh.dma_put(peer, mine, (bh.core.x, bh.core.y), 4096, flag=sf, delta=3, device=1 - bh.core.device)

    imgs, lay = compile_with_layout(bh.trace(k_put, grid=(8, 9)))
    payload = bytes((i * 37 + 11) & 0xFF for i in range(4096))

    # Core (0, 0): core_id=0 -> link 0 (ch 11); Core (0, 1): core_id=1 -> link 1 (ch 13)
    for core_y, expected_link_idx in ((0, 0), (1, 1)):
      l1, self_coord, eth_coords, tiles, niu0, niu1 = self._setup_worker(device_id=0, core_x=0, core_y=core_y)
      src_addr, dst_addr, sf_addr = lay.l1_addr["mine"], lay.l1_addr["peer"], lay.sf_addr["sf"]
      l1[src_addr:src_addr + 4096] = payload

      _run_rv32_worker(imgs["brisc"], l1, niu0, niu1)

      used_eth = tiles[eth_coords[expected_link_idx]]
      other_eth = tiles[eth_coords[1 - expected_link_idx]]
      self.assertEqual(struct.unpack_from("<I", used_eth, fw.ETH_TX_TICKET)[0], 2)
      self.assertEqual(struct.unpack_from("<I", other_eth, fw.ETH_TX_TICKET)[0], 0)

      h0, h1 = _parse_eth_hdr(used_eth, 0), _parse_eth_hdr(used_eth, 1)
      self.assertEqual(h0, dict(op=fw.ETH_OP_PUT, dst_coord=self_coord, dst_addr=dst_addr,
                                nbytes=2048, flag_addr=0, flag_val=3, seq=1))
      self.assertEqual(h1, dict(op=fw.ETH_OP_PUT, dst_coord=self_coord, dst_addr=dst_addr + 2048,
                                nbytes=2048, flag_addr=sf_addr, flag_val=3, seq=2))
      self.assertEqual(bytes(used_eth[fw.ETH_TX_DATA:fw.ETH_TX_DATA + 4096]), payload)

  def test_emulate_same_device_fallback_bypasses_erisc(self):
    """When runtime device == core.device, dma_put routes over local NoC and never touches ERISC."""
    def k_put(target_dev: bh.U32):
      mine = bh.l1(2048, grid=True, name="mine")
      peer = bh.l1(2048, grid=True, name="peer")
      sf = bh.sflag(grid=True, name="sf")
      bh.dma_put(peer, mine, (bh.core.x, bh.core.y), 2048, flag=sf, device=target_dev)

    imgs, lay = compile_with_layout(bh.trace(k_put, grid=(2, 2)))
    l1, self_coord, eth_coords, tiles, niu0, niu1 = self._setup_worker(device_id=1, core_x=0, core_y=0)
    struct.pack_into("<Q", l1, 0x40, 1)  # target_dev == 1 == device_id!
    payload = bytes((i * 13) & 0xFF for i in range(2048))
    l1[lay.l1_addr["mine"]:lay.l1_addr["mine"] + 2048] = payload

    _run_rv32_worker(imgs["brisc"], l1, niu0, niu1)

    for ec in eth_coords:
      self.assertEqual(struct.unpack_from("<I", tiles[ec], fw.ETH_TX_TICKET)[0], 0)
    self.assertEqual(bytes(l1[lay.l1_addr["peer"]:lay.l1_addr["peer"] + 2048]), payload)
    self.assertEqual(struct.unpack_from("<I", l1, lay.sf_addr["sf"])[0], 1)

  def test_emulate_cross_device_mcast_auto_splits_dram_gap(self):
    """dma_mcast(..., Rect(0, 0, 7, 1), device=1) splits x=0..6 and x=7..7 into two ETH_OP_MCAST packets."""
    def k_mc():
      src = bh.l1(2048, grid=True, name="src")
      dst = bh.l1(2048, grid=True, name="dst")
      sf = bh.sflag(grid=True, name="sf")
      bh.dma_mcast(dst, src, bh.Rect(0, 0, 7, 1), 2048, sf, 7, device=1)

    imgs, lay = compile_with_layout(bh.trace(k_mc, grid=(8, 2)))
    l1, _, eth_coords, tiles, niu0, niu1 = self._setup_worker(device_id=0, core_x=0, core_y=0)
    payload = bytes((i * 5 + 3) & 0xFF for i in range(2048))
    l1[lay.l1_addr["src"]:lay.l1_addr["src"] + 2048] = payload

    _run_rv32_worker(imgs["brisc"], l1, niu0, niu1)

    eth0 = tiles[eth_coords[0]]
    self.assertEqual(struct.unpack_from("<I", eth0, fw.ETH_TX_TICKET)[0], 2)
    h0, h1 = _parse_eth_hdr(eth0, 0), _parse_eth_hdr(eth0, 1)
    # Rect(0,0,6,1) -> phys (1,2)..(7,3); Rect(7,0,7,1) -> phys (10,2)..(10,3)
    want_r0 = (((2 << 6) | 1) << 12) | ((3 << 6) | 7)
    want_r1 = (((2 << 6) | 10) << 12) | ((3 << 6) | 10)
    self.assertEqual(h0, dict(op=fw.ETH_OP_MCAST, dst_coord=want_r0, dst_addr=lay.l1_addr["dst"],
                              nbytes=2048, flag_addr=lay.sf_addr["sf"], flag_val=7, seq=1))
    self.assertEqual(h1, dict(op=fw.ETH_OP_MCAST, dst_coord=want_r1, dst_addr=lay.l1_addr["dst"],
                              nbytes=2048, flag_addr=lay.sf_addr["sf"], flag_val=7, seq=2))
    self.assertEqual(bytes(eth0[fw.ETH_TX_DATA:fw.ETH_TX_DATA + 2048]), payload)
    self.assertEqual(bytes(eth0[fw.ETH_TX_DATA + 2048:fw.ETH_TX_DATA + 4096]), payload)

  def test_emulate_cross_device_sync_add(self):
    def k_sa():
      sf = bh.sflag(grid=True, name="sf")
      bh.sync_add(sf, 5, remote=(7, 3), device=1, noc=1)

    imgs, lay = compile_with_layout(bh.trace(k_sa, grid=(8, 4)))
    l1, _, eth_coords, tiles, niu0, niu1 = self._setup_worker(device_id=0, core_x=0, core_y=0)
    _run_rv32_worker(imgs["ncrisc"], l1, niu0, niu1)

    eth0 = tiles[eth_coords[0]]
    self.assertEqual(struct.unpack_from("<I", eth0, fw.ETH_TX_TICKET)[0], 1)
    want_coord = ((3 + 2) << 6) | (7 + 3)
    self.assertEqual(_parse_eth_hdr(eth0, 0),
                     dict(op=fw.ETH_OP_ATOMIC, dst_coord=want_coord, dst_addr=0,
                          nbytes=0, flag_addr=lay.sf_addr["sf"], flag_val=5, seq=1))


# ---- Two-card co-simulation: real eth.c ERISC1 images + compiled worker roles + a modelled TT-Link TXQ2 ----

_TXQ_BASE = 0xFFB92000


class _SimCard:
  def __init__(self, rank: int, grid: tuple[int, int], links: int):
    self.rank = rank
    self.tiles: dict[int, bytearray] = {}
    self.workers: dict[tuple[int, int], int] = {}
    for x in range(grid[0]):
      for y in range(grid[1]):
        c = ((y + 2) << 6) | (x + (1 if x < 7 else 3))
        self.workers[(x, y)] = c
        self.tiles[c] = bytearray(0x60000)
    # Deliberately NOT the NoC0-physical (x, 1): routing must use the coord each bridge publishes.
    self.eth_coords = [(25 << 6) | (20 + i) for i in range(links)]
    self.eth_phys = [(1 << 6) | x for x in (11, 13)[:links]]
    for ec in self.eth_coords: self.tiles[ec] = bytearray(0x80000)
    self.cp_coord = (10 << 6) | 16
    self.tiles[self.cp_coord] = bytearray(0x10000)
    for ec in self.eth_coords:
      struct.pack_into("<I", self.tiles[ec], fw.ETH_CP_COORD, self.cp_coord if ec == self.eth_coords[0] else 0)


def _eth_core(card: _SimCard, link: int, peer: _SimCard) -> _Rv32:
  coord, l1, peer_l1 = card.eth_coords[link], card.tiles[card.eth_coords[link]], peer.tiles[peer.eth_coords[link]]
  image = fw.eth_image()
  l1[fw.ETH_CODE_BASE:fw.ETH_CODE_BASE + len(image)] = image
  niu0 = _SimNIU(fw.NOC0_REGS, coord, card.tiles)
  niu1 = _SimNIU(fw.NOC0_REGS + fw.NOC_INSTANCE_OFFSET, coord, card.tiles)
  txq = {}
  def rd(a: int) -> int:
    if _TXQ_BASE <= a < _TXQ_BASE + 0x1000: return 0          # STATUS.cmd_ongoing never set: transfers are instant
    return niu_rd(a)
  def wr(a: int, v: int):
    if _TXQ_BASE <= a < _TXQ_BASE + 0x1000:
      txq[a - _TXQ_BASE] = v
      if a - _TXQ_BASE == 0x04 and v & 2:                       # CMD_DATA: copy src..src+size into the peer's L1
        src, dst, n = txq[0x14], txq[0x1C], txq[0x18]
        assert n % 16 == 0 and src % 16 == 0 and dst % 16 == 0, (src, dst, n)
        assert dst + n <= fw.ETH_SYSENG_RESERVED, f"TXQ2 write into reserved L1 {dst:#x}+{n:#x}"
        if fw.ETH_RX_HDR <= dst < fw.ETH_RX_HDR + fw.ETH_RING_SLOTS * fw.ETH_HDR_BYTES:
          # Header burst for tickets [STAT_TX_PKTS, STAT_TX_PKTS + n/64): the peer must have drained every slot it overwrites.
          last = _u32(l1, fw.ETH_STAT_TX_PKTS) + n // fw.ETH_HDR_BYTES
          assert last <= _u32(peer_l1, fw.ETH_STAT_RX_PKTS) + fw.ETH_RING_SLOTS, "RX ring overrun (credit ignored)"
        if dst == fw.ETH_PEER_BARRIER:
          # The barrier must never overtake TX slots that were claimed before the CP asked for it.
          assert _u32(l1, fw.ETH_STAT_TX_PKTS) == _u32(l1, fw.ETH_TX_TICKET), "barrier overtook queued TX slots"
        peer_l1[dst:dst + n] = l1[src:src + n]
      return
    niu_wr(a, v)
  niu_rd, niu_wr = _niu_mmio(niu0, niu1)
  return _Rv32(image, fw.ETH_CODE_BASE, [(0, l1)], rd, wr, sp=0, code_base=fw.ETH_CODE_BASE)


def _u32(mem: bytearray, a: int) -> int: return struct.unpack_from("<I", mem, a)[0]


class TestEthCoSim(unittest.TestCase):
  """Runs the real ERISC1 firmware on both ends of a modelled link, interleaved with the compiled worker roles."""
  GRID = (3, 2)
  LINKS = 2
  SMALL = 24

  def _build(self):
    small = self.SMALL
    def k_x():
      mine = bh.l1(5000, grid=True, name="mine")
      peer = bh.l1(5000, grid=True, name="peer")
      msrc = bh.l1(4096, grid=True, name="msrc")
      mdst = bh.l1(4096, grid=True, name="mdst")
      sf = bh.sflag(grid=True, name="sf")
      sf_b = bh.sflag(grid=True, name="sf_b")
      sf_n = bh.sflag(grid=True, name="sf_n")
      sf_m = bh.sflag(grid=True, name="sf_m")
      other = 1 - bh.core.device
      bh.dma_put(peer, mine, (bh.core.x, bh.core.y), 5000, flag=sf, delta=3, device=other)
      with bh.loop(0, small):
        bh.sync_add(sf_b, 1, remote=(bh.core.x, bh.core.y), device=other, noc=0)
      with bh.loop(0, small):
        bh.sync_add(sf_n, 2, remote=(bh.core.x, bh.core.y), device=other, noc=1)
      with bh.if_(bh.core.id.eq(0)):
        bh.dma_mcast(mdst, msrc, bh.Rect(0, 0, self.GRID[0] - 1, self.GRID[1] - 1), 4096, sf_m, 9, device=other)
    return compile_with_layout(bh.trace(k_x, grid=self.GRID))

  def test_two_card_exchange_ring_wrap_and_barrier(self):
    imgs, lay = self._build()
    rng = np.random.default_rng(0)
    cards = [_SimCard(r, self.GRID, self.LINKS) for r in range(2)]
    payload = {}
    cores: list[_Rv32] = []
    for card in cards:
      for (x, y), c in card.workers.items():
        l1 = card.tiles[c]
        struct.pack_into("<3I", l1, fw.DEVICE_ID, card.rank, 2, len(card.eth_coords))
        struct.pack_into("<3I", l1, fw.CORE_X, x, y, x * 10 + y)
        struct.pack_into(f"<{len(card.eth_coords)}H", l1, fw.ETH_LINK_COORDS, *card.eth_coords)
        data = rng.integers(0, 256, 5000, dtype=np.uint8).tobytes()
        payload[(card.rank, x, y)] = data
        l1[lay.l1_addr["mine"]:lay.l1_addr["mine"] + 5000] = data
        if (x, y) == (0, 0):
          m = rng.integers(0, 256, 4096, dtype=np.uint8).tobytes()
          payload[(card.rank, "m")] = m
          l1[lay.l1_addr["msrc"]:lay.l1_addr["msrc"] + 4096] = m
        niu0 = _SimNIU(fw.NOC0_REGS, c, card.tiles)
        niu1 = _SimNIU(fw.NOC0_REGS + fw.NOC_INSTANCE_OFFSET, c, card.tiles)
        cores += [_worker_core(imgs[r], l1, niu0, niu1) for r in ("brisc", "ncrisc") if r in imgs]
    eths = [_eth_core(cards[r], i, cards[1 - r]) for r in range(2) for i in range(self.LINKS)]
    everything = cores + eths

    slow = set(id(e) for e in eths[self.LINKS:])                 # card 1's bridges run ~8x slower
    def run(steps: int, group=everything):
      for _ in range(steps):
        for core in group: core.step(int(rng.integers(1, 6 if id(core) in slow else 40)))

    tickets_per_card = len(cards[0].workers) * (3 + 2 * self.SMALL) + 2
    self.assertGreater(tickets_per_card, fw.ETH_RING_SLOTS * self.LINKS)   # forces ring wrap + backpressure
    for _ in range(20000):
      run(1)
      if all(c.done for c in cores): break
    self.assertTrue(all(c.done for c in cores), "workers stuck (ring backpressure deadlock?)")
    for card in cards:
      for ec in card.eth_coords:
        self.assertEqual(_u32(card.tiles[ec], fw.ETH_MAGIC_ADDR), fw.ETH_MAGIC)
        self.assertEqual(_u32(card.tiles[ec], fw.ETH_SELF_COORD), ec)

    # Pre-launch barrier: card 0's CP asks first and must not be released until card 1's CP asks too. Requests go in
    # right away, while TX slots may still be queued; card 1 must already hold everything card 0 sent once released.
    def barrier_req(card, n): struct.pack_into("<I", card.tiles[card.eth_coords[0]], fw.ETH_BARRIER_REQ, n)
    def released(card): return _u32(card.tiles[card.cp_coord], fw.CP_ETH_BARRIER_DONE)
    pending = [_u32(c.tiles[c.eth_coords[0]], fw.ETH_TX_TICKET) - _u32(c.tiles[c.eth_coords[0]], fw.ETH_TX_DONE)
               for c in cards]
    # Round 1: both CPs ask while link 0 may still hold queued TX slots. At the instant a CP is released, everything
    # the peer queued on link 0 before its barrier must already be delivered.
    barrier_req(cards[0], 1); barrier_req(cards[1], 1)
    seen = [False, False]
    for _ in range(20000):
      for core in eths:
        core.step(int(rng.integers(1, 40)))
        for r, card in enumerate(cards):
          if released(card) and not seen[r]:
            seen[r] = True
            peer = cards[1 - r]
            self.assertEqual(_u32(card.tiles[card.eth_coords[0]], fw.ETH_STAT_RX_PKTS),
                             _u32(peer.tiles[peer.eth_coords[0]], fw.ETH_TX_TICKET), f"card {r} released early")
      if all(seen): break
    self.assertEqual((released(cards[0]), released(cards[1])), (1, 1))
    self.pending_at_barrier = pending
    # Round 2: a CP must stay blocked until the peer's CP asks too.
    barrier_req(cards[0], 2)
    run(300, eths)
    self.assertEqual((released(cards[0]), released(cards[1])), (1, 1))
    barrier_req(cards[1], 2)
    for _ in range(5000):
      run(1, eths)
      if released(cards[0]) == released(cards[1]) == 2: break
    self.assertEqual((released(cards[0]), released(cards[1])), (2, 2))

    # Only link 0 carries the barrier, so give the other links time to drain before checking everything.
    run(3000, eths)
    for card in cards:
      src = 1 - card.rank
      for (x, y), c in card.workers.items():
        l1 = card.tiles[c]
        with self.subTest(card=card.rank, core=(x, y)):
          self.assertEqual(bytes(l1[lay.l1_addr["peer"]:lay.l1_addr["peer"] + 5000]), payload[(src, x, y)])
          self.assertEqual(_u32(l1, lay.sf_addr["sf"]), 3)
          self.assertEqual(_u32(l1, lay.sf_addr["sf_b"]), self.SMALL)
          self.assertEqual(_u32(l1, lay.sf_addr["sf_n"]), 2 * self.SMALL)
          self.assertEqual(bytes(l1[lay.l1_addr["mdst"]:lay.l1_addr["mdst"] + 4096]), payload[(src, "m")])
          self.assertEqual(_u32(l1, lay.sf_addr["sf_m"]), 9)
      for ec in card.eth_coords:
        e = card.tiles[ec]
        self.assertEqual(_u32(e, fw.ETH_TX_DONE), _u32(e, fw.ETH_TX_TICKET))
    on_link0 = [_u32(cards[0].tiles[ec], fw.ETH_TX_TICKET) for ec in cards[0].eth_coords]
    self.assertTrue(all(n > 0 for n in on_link0), f"links not striped: {on_link0}")



@unittest.skipUnless(os.environ.get("BH_HW") == "1", "set BH_HW=1 to run on 2-card Blackhole silicon")
class TestEthHardware(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.devs = [bh.Device(0), bh.Device(1)]
    cls.link = bh.connect(cls.devs)

  @classmethod
  def tearDownClass(cls):
    cls.link.close()
    for d in cls.devs: d.close()

  def test_hw_2card_dma_put_and_mcast(self):
    """Verify cross-device dma_put (FP32 tile) and dma_mcast across the DRAM gap on real 2x p150a silicon."""
    def k_exchange(x: DRAM[dtypes.fp32], out: DRAM[dtypes.fp32]):
      mine = bh.l1(4096, grid=True)
      peer = bh.l1(4096, grid=True)
      sf = bh.sflag(grid=True)
      c = bh.core.x * 9 + bh.core.y
      bh.dma_read(mine, x, 4096, ext_off=c * 4096)
      bh.dma_put(peer, mine, (bh.core.x, bh.core.y), 4096, flag=sf, device=1 - bh.core.device)
      bh.wait(sf, 1, role="trisc0")
      a, b = bh.load(mine, dtypes.fp32, faces=8), bh.load(peer, dtypes.fp32, faces=8)
      lo = bh.l1(4096)
      with bh.if_(bh.core.device.eq(0)) as is0:
        bh.store(lo, a + b, dtypes.fp32)
      with bh.else_(is0):
        bh.store(lo, b + a, dtypes.fp32)
      bh.dma_write(out, lo, 4096, ext_off=c * 4096)

    rng = np.random.default_rng(0)
    xs = [rng.standard_normal((72, 1024)).astype(np.float32) for _ in range(2)]
    want = xs[0] + xs[1]
    bx = [d.array(xs[r]) for r, d in enumerate(self.devs)]
    bo = [d.zeros((72, 1024), dtypes.fp32) for d in self.devs]
    ks = [d.compile(k_exchange, grid=(8, 9)) for d in self.devs]

    evs = [k(x=bx[r], out=bo[r]) for r, k in enumerate(ks)]
    for e in evs: e.wait(5)
    for r in range(2):
      np.testing.assert_array_equal(bo[r].numpy(), want)

    # Tight loop of 50 back-to-back graph replays x 8 all-reduces = 400 all-reduces (tests zero_ctrl barrier & ring wrap!)
    graphs = []
    for r, d in enumerate(self.devs):
      with d.graph() as g:
        for _ in range(8): ks[r](x=bx[r], out=bo[r])
      graphs.append(g)
    for e in [g() for g in graphs]: e.wait(5)
    t0 = time.perf_counter()
    for _ in range(50):
      evs = [g() for g in graphs]
      for e in evs: e.wait(5)
    us = (time.perf_counter() - t0) / (50 * 8) * 1e6
    print(f"\n[2-card 72-worker FP32 AllReduce (288 KiB, {len(self.link.pairs)} links)]: {us:.1f} us/call")
    for r in range(2):
      np.testing.assert_array_equal(bo[r].numpy(), want)

  def test_hw_2card_dma_mcast_across_dram_gap(self):
    """Core (0,0) on device 0 multicasts a 2 KiB tile to all 8x9=72 cores on device 1 (crossing x=6/7 DRAM gap)."""
    def k_mcast(src_b: DRAM[dtypes.fp32], out_b: DRAM[dtypes.fp32]):
      lsrc = bh.l1(4096, grid=True)
      ldst = bh.l1(4096, grid=True)
      sf = bh.sflag(grid=True)
      with bh.if_(bh.core.device.eq(0)) as is0:
        with bh.if_(bh.core.id.eq(0)):
          bh.dma_read(lsrc, src_b, 4096)
          bh.dma_mcast(ldst, lsrc, bh.Rect(0, 0, 7, 8), 4096, sf, 1, device=1)
      with bh.else_(is0):
        bh.wait(sf, 1, role="ncrisc")
        c = bh.core.x * 9 + bh.core.y
        bh.dma_write(out_b, ldst, 4096, ext_off=c * 4096, noc=1)

    rng = np.random.default_rng(1)
    tile = rng.standard_normal((1, 1024)).astype(np.float32)
    bsrc = [d.array(tile) for d in self.devs]
    bout = [d.zeros((72, 1024), dtypes.fp32) for d in self.devs]
    ks = [d.compile(k_mcast, grid=(8, 9)) for d in self.devs]
    for e in [ks[r](src_b=bsrc[r], out_b=bout[r]) for r in range(2)]: e.wait(5)
    got = bout[1].numpy()
    for c in range(72):
      np.testing.assert_array_equal(got[c], tile[0])

  def test_hw_multigraph_hcq2_sync_and_stress(self):
    """MultiGraph HCQ2 host-pinned signal sync + 80-worker x 32KiB ring-wrap stress + profile=True."""
    def k_ring_stress(x: DRAM[dtypes.fp32], out: DRAM[dtypes.fp32]):
      mine = bh.l1(4096, grid=True)
      peer = bh.l1(4096, grid=True)
      sf = bh.sflag(grid=True)
      c = bh.core.x * 8 + bh.core.y
      bh.dma_read(mine, x, 4096, ext_off=c * 4096)
      with bh.loop(0, 8) as i:
        bh.dma_put(peer, mine, (bh.core.x, bh.core.y), 4096, flag=sf, device=1 - bh.core.device)
        bh.wait(sf, i + 1, role="ncrisc")
      a, b = bh.load(mine, dtypes.fp32, faces=8), bh.load(peer, dtypes.fp32, faces=8)
      lo = bh.l1(4096)
      with bh.if_(bh.core.device.eq(0)) as is0:
        bh.store(lo, a + b, dtypes.fp32)
      with bh.else_(is0):
        bh.store(lo, b + a, dtypes.fp32)
      bh.dma_write(out, lo, 4096, ext_off=c * 4096)

    rng = np.random.default_rng(2)
    xs = [rng.standard_normal((80, 1024)).astype(np.float32) for _ in range(2)]
    want = xs[0] + xs[1]
    bx = [d.array(xs[r]) for r, d in enumerate(self.devs)]
    bo = [d.zeros((80, 1024), dtypes.fp32) for d in self.devs]
    ks = [d.compile(k_ring_stress, grid=(10, 8)) for d in self.devs]

    with bh.MultiGraph(self.devs, profile=True) as mg:
      for r in range(2):
        with mg.rank(r):
          for _ in range(16): ks[r](x=bx[r], out=bo[r])
    try:
      self.assertEqual(mg.sync_points, 16)
      for _ in range(10): mg(timeout=10.0).wait(10.0)
      for r in range(2):
        np.testing.assert_array_equal(bo[r].numpy(), want)
      self.assertEqual(len(mg.timings(0)), 16)
    finally:
      mg.close()


if __name__ == "__main__":
  unittest.main()
