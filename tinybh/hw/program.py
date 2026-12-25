"""Blackhole program binary layout, topology Grid, and PIC linker (matches fw/src/abi.hpp)."""
from __future__ import annotations
import struct
from dataclasses import dataclass
from tinybh.arch import GRID_COLS, GRID_ROWS
from tinybh.helpers import round_up

KERNEL_CTRL, CTRL_MAX = 0x5000, 0xC00
PROG_SLOT0, PROG_SLOT_BYTES, PROG_SLOTS = 0x6000, 0x8000, 2
DATA_BASE = PROG_SLOT0 + PROG_SLOTS * PROG_SLOT_BYTES  # 0x16000 (above static 2x32 KiB ping-pong code slots)
L1_END = 0x180000
PROG_MAX_BYTES = PROG_SLOT_BYTES
PROG_HDR_BYTES = 64
PROG_DMA_ONLY, PROG_READ_PORTS, PROG_EXCHANGE = 1, 4, 8
LINK_BASE = 0x1000000  # PIC link base (calls < 0x800 are absolute firmware entry points)

def worker_x(x:int) -> int: return x + (1 if x < 7 else 3)
def worker_y(y:int) -> int: return y + 2

@dataclass(frozen=True)
class Grid:
  """Harvested Blackhole grid: columns of GRID_ROWS Tensix tiles and DRAM banks (last 2 tiles run CP & DMA)."""
  cols: int = GRID_COLS
  banks: int = 8
  @property
  def workers(self) -> int: return self.cols * GRID_ROWS - 2

class L1Overflow(ValueError): pass

class Image:
  """One kernel's position-independent binary linker (64B header + code + rodata, max 32 KiB)."""
  def __init__(self):
    self.active = self.flags = 0
    self.exchange: tuple[int, int] = (0, 0)
    self.low, self.high = LINK_BASE + PROG_HDR_BYTES, L1_END
    self.segments: list[tuple[int, bytes]] = []
    self.bss: tuple[int, int] = (0, 0)
    self.rodata: dict[bytes, int] = {}

  def location(self, size:int=0, align:int=16) -> int: return round_up(self.low, align)

  def put(self, data:bytes, align:int=16) -> int:
    addr = self.location(len(data), align)
    self.low = addr + len(data)
    self.segments.append((addr, data))
    return addr

  def put_rodata(self, data:bytes, align:int=4) -> int:
    if (addr := self.rodata.get(data)) is None: addr = self.rodata[data] = self.put(data, align)
    return addr

  def gp_base(self) -> int|None: return self.bss[0] + 0x800 if self.bss[1] else None

  def binary(self, entries:tuple[int, int, int, int, int]) -> bytes:
    ctrl = self.bss[1] - self.bss[0] if self.bss[1] else 0
    if ctrl > CTRL_MAX: raise L1Overflow(f"TT CB control region {ctrl} bytes > {CTRL_MAX}")
    out = bytearray(struct.pack("<8I", *(e - LINK_BASE for e in entries), round_up(ctrl, 16), self.active, self.flags).ljust(PROG_HDR_BYTES, b"\0"))
    if self.flags & PROG_EXCHANGE: struct.pack_into("<II", out, 32, *self.exchange)
    for addr, data in self.segments:
      off = addr - LINK_BASE
      out += bytes(off - len(out))
      out += data
    if len(out) > PROG_MAX_BYTES:
      sizes = {addr:len(data) for addr,data in self.segments}
      code = dict(zip(("BRISC","NCRISC","TRISC0","TRISC1","TRISC2"),(sizes[addr] for addr in entries)))
      breakdown = ", ".join(f"{name} {n} B" for name,n in code.items())
      raise L1Overflow(f"TT program {len(out)} bytes exceeds 32 KiB slot ({PROG_MAX_BYTES} B). "
                       f"{breakdown}, header/data/alignment {len(out)-sum(code.values())} B")
    return bytes(out)
