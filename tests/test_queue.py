"""Tests for the standalone zero-tinygrad Card, Cluster, SharedRing, and CommandGraph stack."""
from __future__ import annotations
import struct, unittest
from types import SimpleNamespace
import numpy as np
from tinybh.card import Card, Cluster, EthLink, SharedRing, tile
from tinybh.hw import cfg
from tinybh.hw.program import DATA_BASE, Grid, PROG_DMA_ONLY, PROG_HDR_BYTES, PROG_READ_PORTS
from tinybh.queue import CommandGraph, Param, Program
from tinybh.runtime.sys.system import visible_cards

# Minimal RV32IM instruction encoders (zero dependency on tinybh.ir or tinybh.compiler)
def _addi(rd, rs1, imm): return ((imm & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x13
def _lui(rd, imm): return (imm & 0xfffff000) | (rd << 7) | 0x37
def _jalr(rd, rs1, imm): return ((imm & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x67
def _lw(rd, rs1, imm): return ((imm & 0xfff) << 20) | (rs1 << 15) | (2 << 12) | (rd << 7) | 0x03
def _sw(rs2, rs1, imm): return (((imm >> 5) & 0x7f) << 25) | (rs2 << 20) | (rs1 << 15) | (2 << 12) | ((imm & 0x1f) << 7) | 0x23
def _ret(): return _jalr(0, 1, 0)
def _li(rd, val):
  val &= 0xffffffff
  lo = val & 0xfff
  if lo >= 0x800: lo -= 0x1000
  hi = (val - lo) & 0xffffffff
  return [_lui(rd, hi), _addi(rd, rd, lo)] if hi else [_addi(rd, 0, lo)]

def _build_dma_prog(brisc_words:list[int], ncrisc_words:list[int]|None=None, *,
                    cores:int=1, ctrl:int=64, flags:int=PROG_DMA_ONLY, l1_end:int=DATA_BASE + 4096) -> Program:
  """Pack a standalone position-independent DMA-only Blackhole Program without touching tinybh.ir."""
  ncrisc = ncrisc_words if ncrisc_words is not None else [_ret()]
  b_off = PROG_HDR_BYTES
  n_off = b_off + len(brisc_words) * 4
  stub_off = n_off + len(ncrisc) * 4
  code = b"".join(struct.pack("<I", w) for w in (*brisc_words, *ncrisc, _ret()))
  hdr = struct.pack("<11I", b_off, n_off, stub_off, stub_off, stub_off, ctrl, cores, flags, 0, 0, l1_end).ljust(PROG_HDR_BYTES, b"\0")
  return Program(hdr + code, name="raw_dma")

class TestHeterogeneousTopology(unittest.TestCase):
  def test_mixed_2x_p150_and_1x_p100a_routing(self):
    """Verify Cluster.transport routes ETH between linked P150s and PCIe SharedRing to/from an unlinked P100A."""
    class _FakeCard:
      def __init__(self, name, card, grid): self.name, self.card, self.grid = name, card, grid
    p150_0, p150_1, p100a = _FakeCard("TT", "p150a", Grid(14, 8)), _FakeCard("TT:1", "p150a", Grid(14, 8)), _FakeCard("TT:2", "p100a", Grid(12, 7))
    cl = Cluster.__new__(Cluster)
    cl.cards = [p150_0, p150_1, p100a]
    cl.links = {
      (p150_0, p150_1): [EthLink(p150_0, p150_1, 11, 11), EthLink(p150_0, p150_1, 13, 13)],
      (p150_1, p150_0): [EthLink(p150_1, p150_0, 11, 11), EthLink(p150_1, p150_0, 13, 13)],
    }
    cl.rings, cl.p2p = {}, {}
    created_rings = []
    def fake_ring(src, dst, **kw):
      tok = ("ring", src.name, dst.name)
      created_rings.append(tok)
      cl.rings[src, dst] = tok
      return tok
    cl.shared_ring = fake_ring  # type: ignore[method-assign]

    self.assertEqual(cl.transport(p150_0, p150_0), ("local", None))
    mode, links = cl.transport(p150_0, p150_1)
    self.assertEqual((mode, len(links)), ("eth", 2))
    self.assertEqual(cl.transport(p150_0, p100a), ("pcie", ("ring", "TT", "TT:2")))
    self.assertEqual(cl.transport(p100a, p150_1), ("pcie", ("ring", "TT:2", "TT:1")))
    self.assertEqual(cl.transport(p150_0, p150_1, via="pcie"), ("pcie", ("ring", "TT", "TT:1")))
    # Future PCIe P2P aperture automatically takes precedence when registered
    cl.p2p[p150_0, p100a] = 0x200000000
    self.assertEqual(cl.transport(p150_0, p100a), ("p2p", 0x200000000))

  def test_program_header_parsing(self):
    p = _build_dma_prog([_ret()], cores=118, ctrl=256, flags=PROG_DMA_ONLY | PROG_READ_PORTS, l1_end=DATA_BASE + 8192)
    self.assertEqual((p.cores, p.ctrl, p.flags, p.l1_end), (118, 256, PROG_DMA_ONLY | PROG_READ_PORTS, DATA_BASE + 8192))
    self.assertEqual(p.entries[0], PROG_HDR_BYTES)

  def test_multilink_wave_interleaving(self):
    """Transfers larger than K*MAX_COPY interleave MAX_COPY waves across links so all links stay busy in every wave."""
    from tinybh.card import LINK_ASYNC, MAX_COPY, PKT_LINK, PKT_SIZE
    from tinybh.queue import _Stream
    s = _Stream.__new__(_Stream)
    s.blob = bytearray()
    size = 4 * MAX_COPY
    s.add_link(True, 0x8000_0000_0000_0000, size, [75, 74])
    pkts = [struct.unpack_from("<IIQII", s.blob, i) for i in range(0, len(s.blob), PKT_SIZE)]
    self.assertEqual(len(pkts), 4)
    half = size // 2
    self.assertEqual([(p[0], p[1], p[2] - 0x8000_0000_0000_0000, p[3], p[4]) for p in pkts], [
      (PKT_LINK, 1 | LINK_ASYNC, 0, MAX_COPY, 75),
      (PKT_LINK, 1 | LINK_ASYNC, half, MAX_COPY, 74),
      (PKT_LINK, 1 | LINK_ASYNC, MAX_COPY, MAX_COPY, 75),
      (PKT_LINK, 1, half + MAX_COPY, MAX_COPY, 74),
    ])

@unittest.skipUnless(len(visible_cards()) >= 1, "requires a Blackhole card")
class TestStandaloneCardAndQueue(unittest.TestCase):
  def test_standalone_exec_patch_and_copy(self):
    """Run a pure RV32 copy kernel (DRAM->L1 on BRISC, L1->DRAM on NCRISC) with zero tinybh.ir imports, patched across replays."""
    # a0 = kernargs: [0]=src_dram(u64), [8]=dst_dram(u64), [16]=nbytes(u32)
    # BRISC: FW_DMA(a0+0, 0, DATA_BASE, nbytes, KERNEL_CTRL, 1); FW_WAIT(0, 0); ret
    # Registers: s1=a0(kernargs), s2=ra; calls preserve s0..s11 and t1..t6.
    a0, a1, a2, a3, a4, a5, ra, s1, s2 = 10, 11, 12, 13, 14, 15, 1, 9, 18
    brisc = [
      _addi(s2, ra, 0), _addi(s1, a0, 0),
      _addi(a0, s1, 0), _addi(a1, 0, 0), *_li(a2, DATA_BASE), _lw(a3, s1, 16), *_li(a4, 0x5000), _addi(a5, 0, 1),
      _jalr(ra, 0, cfg.FW_DMA),
      _addi(a0, 0, 0), _addi(a1, 0, 0), _jalr(ra, 0, cfg.FW_WAIT),
      _addi(ra, s2, 0), _ret(),
    ]
    ncrisc = [
      _addi(s2, ra, 0), _addi(s1, a0, 0),
      *_li(a0, 0x5000), _addi(a1, 0, 1), _jalr(ra, 0, cfg.FW_WAIT),
      _addi(a0, s1, 8), _addi(a1, 0, 0), *_li(a2, DATA_BASE), _lw(a3, s1, 16), _addi(a4, 0, 0), _addi(a5, 0, 0),
      _jalr(ra, 0, cfg.FW_DMA),
      _addi(a0, 0, 0), _addi(a1, 0, 0), _jalr(ra, 0, cfg.FW_WAIT),
      _addi(ra, s2, 0), _ret(),
    ]
    prog = _build_dma_prog(brisc, ncrisc, cores=1, ctrl=64, l1_end=DATA_BASE + 8192)
    c = Card(0)
    try:
      n = 4096
      src0, src1, dst = c.alloc_dram(n), c.alloc_dram(n), c.alloc_dram(n)
      x0 = np.arange(n // 4, dtype=np.uint32) + 100
      x1 = np.arange(n // 4, dtype=np.uint32) * 7 + 3
      out = np.zeros_like(x0)
      g_in = CommandGraph()
      g_in.copy(src0, memoryview(x0))
      g_in.copy(src1, memoryview(x1))
      g_in.compile().run(wait=True)

      # Compile one replayable graph with patched src & nbytes
      g = CommandGraph()
      g.exec(c, prog, [Param("src"), dst, Param("n", "I")], timed=True)
      cg = g.compile()
      g_out = CommandGraph()
      g_out.copy(memoryview(out), dst)
      cg_out = g_out.compile()

      for src_mem, ref in ((src0, x0), (src1, x1)):
        cg.run({"src": src_mem, "n": n}, wait=True)
        cg_out.run(wait=True)
        np.testing.assert_array_equal(out, ref)
        self.assertGreater(cg.timings_us()[0][1], 0.0)
    finally:
      c.close()

@unittest.skipUnless(len(visible_cards()) >= 2, "requires two Blackhole cards")
class TestMultiCardTransports(unittest.TestCase):
  def test_eth_striped_and_autonomous_pcie_ring(self):
    cl = Cluster()
    try:
      c0, c1 = cl.cards[0], cl.cards[1]
      n = 8 << 20
      src_np = np.random.default_rng(7).integers(0, 256, size=n, dtype=np.uint8)
      dst_np = np.empty_like(src_np)
      m0, m1 = c0.alloc_dram(n), c1.alloc_dram(n)
      g_up = CommandGraph(cl); g_up.copy(m0, memoryview(src_np)); g_up.compile().run(wait=True)

      # Test autonomous zero-CPU PCIe SharedRing (replayed twice!) + ETH (1-link and multi-link if present)
      modes = [("pcie", {})]
      if cl.links.get((c0, c1)):
        modes.append(("eth", {"max_links": 1}))
        if len(cl.links[c0, c1]) >= 2: modes.append(("eth", {}))
      for via, extra in modes:
        with self.subTest(via=via, extra=extra):
          zeros = np.zeros(n, dtype=np.uint8)
          gz = CommandGraph(cl); gz.copy(m1, memoryview(zeros)); gz.compile().run(wait=True)
          g = CommandGraph(cl); g.copy(m1, m0, via=via, timed=True, **extra)
          cg = g.compile()
          cg.run(wait=True)
          cg.run(wait=True)  # second replay verifies SharedRing / ETH sequence reset
          gd = CommandGraph(cl); gd.copy(memoryview(dst_np), m1); gd.compile().run(wait=True)
          np.testing.assert_array_equal(dst_np, src_np)
    finally:
      cl.close()
      for c in cl.cards: c.close()

if __name__ == "__main__": unittest.main()
