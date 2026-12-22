"""A TT program (fw hw.h): PROG_HDR_BYTES of header (u32 entry[5], the offsets of BRISC's, NCRISC's and TRISC0..2's routines from the
program's start, then u32 ctrl, the bytes of the CB control region the kernel uses, then u32 active,
the number of leading workers to launch (0 means all), and u32 flags), then position independent code and rodata. The CP caches the image
in its own L1 and on the active workers. Each participating RISC gets the kernargs in a0 and the program base in a1.

The CB control region (the counters, zeroed after every launch) is at KERNEL_CTRL, the CB rings from DATA_BASE up to L1_END. A program is at
most PROG_SLOT_BYTES. Firmware caches programs in two arenas below DATA_BASE."""
from __future__ import annotations
import struct
from dataclasses import dataclass
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import round_up

KERNEL_CTRL, CTRL_MAX, PROG_SLOT0, PROG_SLOT_BYTES, L1_END = 0x5000, 0xC00, 0x6000, 0xC000, 0x180000
DATA_BASE = PROG_SLOT0 + 2 * PROG_SLOT_BYTES  # 0x1E000: CB rings, and any L1 address a kernel places itself
PROG_HDR_BYTES = 64
PROG_EXCHANGE = 8  # host reads bytes per worker and rounds at offsets 32 and 36 before CP reuses the header
PROG_DMA_ONLY = 1  # no TRISC work, leave Tensix state untouched
PROG_READ_PORTS = 4  # DRAM reads get a second endpoint per bank (about 500 GB/s, not 425) and writes one (300, not 440)
# Code is linked at LINK_BASE and only ever refers to itself PC-relative (jal, auipc), so it runs in either arena. Calls below
# 0x800 are absolute: the NoC library and firmware services.
LINK_BASE = 0x1000000

# Translated Blackhole NoC coordinates. Logical X crosses two non-worker columns after column 6.
GRID_ROWS = 10
def worker_x(x): return x + (1 if x < 7 else 3) if isinstance(x, int) else x + (x < 7).where(x.const_like(1), x.const_like(3))
def worker_y(y): return y + 2

@dataclass(frozen=True)
class Grid:
  """What harvesting left of a card, out of its ARC telemetry: columns of GRID_ROWS Tensix and DRAM banks. The defaults are all of the chip,
  a p150. A p100a has 12 columns and 7 banks, and CMFW since 19.5 may leave a p150 12 or 13 columns. The last two tiles of the last column
  run the command processor and the DMA engine, the others are workers"""
  cols: int = 14
  banks: int = 8
  @property
  def workers(self) -> int: return self.cols*GRID_ROWS - 2

def scalar_dtype(dtype:DType) -> DType:
  return dtypes.float32 if dtype is dtypes.weakfloat else dtypes.int32 if dtype in dtypes.weaks else dtype

def kernarg_offsets(params) -> dict[int, int]:
  offs, off = {}, 0
  for p in sorted(params, key=lambda p: p.arg.slot):
    sz = scalar_dtype(p.dtype).itemsize if p.addrspace is AddrSpace.ALU else 8
    offs[p.arg.slot] = off = round_up(off, sz)
    off += sz
  return offs

class L1Overflow(ValueError): pass

@dataclass(frozen=True)
class Estimates:
  ops: int|object = 0   # FLOPs (int or symbolic UOp)
  lds: int|object = 0   # bytes accessed in loads and stores
  mem: int|object = 0   # unique DRAM bytes accessed
  def __add__(self, o:Estimates): return Estimates(self.ops + o.ops, self.lds + o.lds, self.mem + o.mem)
  def simplify(self):
    s = lambda x: x.ssimplify() if hasattr(x, "ssimplify") else x
    return Estimates(s(self.ops), s(self.lds), s(self.mem))

class Image:
  """One kernel's program binary linker (position-independent code, rodata, and 64B header)."""
  def __init__(self):
    self.active = self.flags = 0
    self.l1_end = DATA_BASE
    self.exchange:tuple[int, int] = (0, 0)
    self.low, self.high = LINK_BASE + PROG_HDR_BYTES, L1_END
    self.segments: list[tuple[int, bytes]] = []
    self.bss: tuple[int, int] = (0, 0)
    self.rodata: dict[bytes, int] = {}
    # debug only (extra/tt/verify), off unless a tool sets it to {}: "routines" [(role | None, pc, loop heads)] and "layout"
    self.dbg: dict|None = None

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
    """The program: header (entries of BRISC, NCRISC, TRISC0..2, control bytes, active workers and flags), then everything placed."""
    ctrl = self.bss[1] - self.bss[0] if self.bss[1] else 0
    if ctrl > CTRL_MAX: raise L1Overflow(f"TT CB control region {ctrl} bytes > {CTRL_MAX}")
    out = bytearray(struct.pack("<8I", *(e - LINK_BASE for e in entries), round_up(ctrl, 16), self.active, self.flags).ljust(PROG_HDR_BYTES, b"\0"))
    if self.flags & PROG_EXCHANGE: struct.pack_into("<II", out, 32, *self.exchange)
    struct.pack_into("<I", out, 40, self.l1_end)
    for addr, data in self.segments:
      off = addr - LINK_BASE
      out += bytes(off - len(out))
      out += data
    if len(out) > PROG_SLOT_BYTES: raise L1Overflow(f"TT program {len(out)} bytes > the {PROG_SLOT_BYTES} byte program slot")
    return bytes(out)
