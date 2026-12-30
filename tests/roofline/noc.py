"""Blackhole direct NIU references. No DSL, DRAM, or firmware calls in the MMIO loops."""

from contextlib import contextmanager
from tinybh.asm import RInst, RV32Builder, ZERO, assemble_rv32
from tinybh.autogen import cfg
from tinybh.runtime import Queue, abi
from .harness import noc_flits, samples_us, steady

# fw/noc.hpp: 16-entry NIU command FIFOs; dedicated transaction ID 5 for acknowledged writes.
_NOC0, _NOC1 = 0xFFB20000, 0xFFB30000
_SRC, _FLAG = abi.DATA_BASE + 64, abi.KERNEL_CTRL
_DST = _SRC + 16384


# boop-docs/notes/noc_findings.md: measured y-only round trip = 49 + 9*12
# plus one cycle per additional flit. Credit and completion are opposite
# one-way notifications (32 + 9*hops), traversing one full ring between them.
def ring_cycles(size, mode="exchange", *, short=True):
  wire = noc_flits(size) * (1 if short else 9)
  if mode in ("stream", "fw"): return wire
  ack = 49 + 9 * 12 + noc_flits(size) - 2
  return max(wire, ack + (2 * 32 + 9 * 12 if mode == "exchange" else 0))


def fanin_cycles(cores, size=0):
  # One remote participant must see a complete release and send its next
  # arrival. Ignores contention at the root, particularly with 139 atomics.
  return 2 * 32 + 9 * (12 if cores <= 10 else 29) + noc_flits(size)


def assemble(b): return assemble_rv32(b.insts, gp_base=abi.KERNEL_CTRL + 0x800, tp_base=cfg.INSTRN_BUF)[0]


@contextmanager
def loop(b, n):
  assert n > 0
  i, lim, top, end = b.vreg(), b.li(n), b.label(), b.label()
  b.emit(RInst("li", i, imm=0)); b.br("beq", lim, ZERO, end); b.lbl(top)
  yield i
  b.emit(RInst("addi", i, i, imm=1)); b.br("blt", i, lim, top); b.lbl(end)


def port(b, noc, buf):
  """Wait for command initiation before checking completion; no services in the measured loop."""
  base = _NOC1 if noc else _NOC0
  niu, cmd = b.li(base), b.li(base + 0x800 * buf)
  def available(): return b.op("andi", b.op("srli", b.ld(niu, 0x64), imm=8 * buf), imm=255)
  def drain():
    b.fence(); top = b.label(); b.lbl(top); b.br("bne", available(), b.li(16), top)
    for reg, off in ((cmd, 64), (niu, 0x240 + 5 * 4)):
      top = b.label(); b.lbl(top); b.br("bne", b.ld(reg, off), ZERO, top); b.fence()
  return cmd, available, drain


def _program(grid, cores, noc, step, size, trips, mode):
  b = RV32Builder()
  root, one = grid.core_noc(0), b.li(1)
  cid, flag = b.ld(ZERO, abi.CORE_ID), b.li(_FLAG)
  cmd, available, drain = port(b, noc, 2)
  atom = b.li(_NOC1 + 0x1800)
  def neighbor(d):
    row = b.op("rem", b.op("addi", cid, imm=d % cores), b.li(cores))
    return b.op("addi", b.op("slli", row, imm=6), imm=root)
  def wait(reg, offset, target=ZERO):
    top = b.label(); b.lbl(top); b.fence(); b.br("bne", b.ld(reg, offset), target, top); b.fence()
  def arm(peer, dst):
    b.st(cmd, b.li(_SRC), 0); b.st(cmd, dst, 12); b.st(cmd, peer, 20)
    b.st(cmd, b.li(5 << 10), 24); b.st(cmd, b.li(0x2092), 28); b.st(cmd, b.li(size), 32)  # VC1, acknowledged
  def signal(peer, addr):
    # At most two atomic commands before a full round trip through the ring.
    b.st(atom, addr, 0); b.st(atom, peer, 8); b.st(atom, one, 64)

  if not step:
    # Same flat fan-in + broadcast release as the DSL. Root is inside the rectangle.
    mcast, peers = b.li(_NOC1), b.li(cores - 1)
    b.st(mcast, b.li((grid.core_noc(cores - 1) << 12) | root), 20)
    b.st(mcast, b.li(0xA0A2 | (1 << 17)), 28)  # VC5, posted, source included
    b.st(mcast, b.li(2 << 10), 24)
    stage = b.li(_FLAG + 32)
    if mode == "gather":
      dst = b.op("add", b.li(_DST), b.op("mul", cid, b.li(size)))
      arm(b.li(root), dst)
    with loop(b, trips) as i:
      seq, leader, join = b.op("addi", i, imm=1), b.label(), b.label()
      b.br("beq", cid, ZERO, leader)
      if mode != "gather": signal(b.li(root), b.li(_FLAG + 16))
      b.j(join); b.lbl(leader)
      if mode != "gather": wait(flag, 16, b.op("mul", seq, peers))
      # Every recipient has seen the previous release, so staging is reusable.
      if mode == "mcast":
        b.st(mcast, b.li(_SRC), 0); b.st(mcast, b.li(_DST), 12); b.st(mcast, b.li(size), 32); b.st(mcast, one, 64)
      b.st(stage, seq, 0); b.op("andi", b.ld(stage, 0), imm=0)
      b.st(mcast, stage, 0); b.st(mcast, flag, 12); b.st(mcast, b.li(4), 32); b.st(mcast, one, 64)
      b.lbl(join); wait(flag, 0, seq)
      if mode == "gather":
        b.st(cmd, one, 64); drain(); signal(b.li(root), b.li(_FLAG + 16))
        done = b.label(); b.br("bne", cid, ZERO, done)
        wait(flag, 16, b.op("mul", seq, b.li(cores))); b.lbl(done)
    b.st(b.li(_SRC), b.ld(flag, 0), -64); b.fence()
  elif mode == "fw":
    assert noc == 1
    peer = neighbor(step)
    with loop(b, trips): b.fw.send(peer, _DST, _SRC, size)
    b.fw.drain()
  else:
    peer, prev, credit = neighbor(step), neighbor(-step), b.li(_FLAG + 16)
    arm(peer, b.li(_DST))
    with loop(b, trips) as i:
      if mode == "exchange":
        seq = b.op("addi", i, imm=1)
        signal(prev, credit); wait(flag, 16, seq)
      if mode == "stream":
        b.fence(); top = b.label(); b.lbl(top); b.br("beq", available(), ZERO, top)
      b.st(cmd, one, 64)
      if mode != "stream": drain()
      if mode == "exchange": signal(peer, flag); wait(flag, 0, seq)
    if mode == "stream": drain()
  code, ret = assemble(b), assemble_rv32([])[0]
  end = _DST + size * (cores if mode == "gather" else 1)
  return abi.Program.pack((ret, code, ret, ret, ret), flags=abi.PROG_DMA_ONLY, active=cores, ctrl=48, scratch=(end,) * cores)


def reference(card, cores, noc, step, size, mode, bound):
  workers = card.workers[:cores]
  def sample(n):
    def dest(w): return (workers[0], _DST + w * size) if mode == "gather" else (workers[w], _DST)
    for w, tile in enumerate(workers):
      if not step: card.write32(tile, _SRC - 64, 0)
      if size:
        target, dst = dest(w)
        for off in (0, size - 4):
          card.write32(tile, _SRC + off, n + w + off)
          card.write32(target, dst + off, 0)
    g = Queue(); g.exec(card, _program(card.grid, cores, noc, step, size, n, mode), timed=True)
    ts = samples_us(g.compile())
    for w, tile in enumerate(workers):
      if not step: assert card.read32(tile, _SRC - 64) == n
      if size:
        target, dst = dest(w)
        src = 0 if mode == "mcast" else (w - step) % cores
        for off in (0, size - 4): assert card.read32(target, dst + off) == n + src + off
    return ts
  route = f" y{step:+}" if step else ""
  return steady(f"raw NoC{noc} {cores}c{route} {size//1024}K {mode}", card.name, sample, 512, 128, bound)
