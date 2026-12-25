"""Shared host / compiler / firmware ABI contract (single source of truth mirroring fw/src/abi.hpp)."""
from __future__ import annotations
import functools, hashlib, struct
from dataclasses import dataclass, field
from pathlib import Path
from tinybh.helpers import getenv, round_up

# ---- Firmware ABI & binary loader ----

DEFAULT_LOCAL_FW = str(Path(__file__).resolve().parents[2] / "fw" / "build")
FW_ABI_VERSION = 0x42480004
WORKER_ABI_OFF = 0x20
FW_SUPPORTED_BANKS = (7, 8)

def load_fw(name:str) -> bytes: return (Path(getenv("TT_LOCAL_FW", DEFAULT_LOCAL_FW)) / name).read_bytes()

@functools.cache
def dma_images() -> tuple[bytes, bytes]: return load_fw("dma0.bin"), load_fw("dma1.bin")

@functools.cache
def cp_image() -> bytes: return load_fw("cp.bin")

@functools.cache
def erisc_image() -> bytes: return load_fw("erisc.bin")

@functools.cache
def worker_image() -> bytes:
  data = load_fw("worker.bin")
  if len(data) < WORKER_ABI_OFF + 4 or int.from_bytes(data[WORKER_ABI_OFF:WORKER_ABI_OFF + 4], "little") != FW_ABI_VERSION:
    raise RuntimeError("worker firmware ABI mismatch: run make -C fw")
  return data

# ---- Worker L1 memory map & jump table (fw/src/abi.hpp) ----

L1_END = 0x180000
CORE_X, CORE_Y, CORE_ID, CORE_NOC = 0x74, 0x14, 0x18, 0x1C
GRID_X, GRID_Y, NUM_WORKERS, CP_NOC = 0x20, 0x24, 0x28, 0x2C
NCRISC_GO, WORK_READY, STEP_EPOCH, TRISC_BOOT = 0x30, 0x34, 0x38, 0x3C
LINK_NOC, DRAM_BANKS_ADDR, LINK_RANK, LINK_LANE, LINK_LINKS = 0x60, 0x64, 0x68, 0x6C, 0x70
LINK_WORK = 0x2C100

WORKER_BASE = 0x200
FW_WAIT, FW_INC, FW_ATOMIC, FW_BCAST = 0x204, 0x208, 0x20C, 0x210
FW_SEND, FW_STREAM, FW_EXCHANGE = 0x214, 0x218, 0x21C
RECT_ALL = 1 << 25

DISPATCH_SLOT_BYTES, SLOT_ARGS = 0x200, 0x40
ARG_BYTES = DISPATCH_SLOT_BYTES - SLOT_ARGS  # 0x1C0

KERNEL_CTRL, CTRL_MAX = 0x5000, 0xC00
PROG_SLOT0, PROG_SLOT_BYTES, PROG_SLOTS = 0x6000, 0x8000, 2
DATA_BASE = PROG_SLOT0 + PROG_SLOTS * PROG_SLOT_BYTES  # 0x16000
PROG_MAX_BYTES = PROG_SLOT_BYTES
PROG_HDR_BYTES = 64
PROG_DMA_ONLY, PROG_READ_PORTS, PROG_EXCHANGE = 1, 4, 8
LINK_BASE = 0x1000000  # PIC link base (calls < 0x800 are absolute firmware entry points)

# ---- CP / DMA command queue & Ethernet ABI ----

STATE, STATE_SIZE, WPTR, READY, QUEUE_ABI = 0x80, 0x100, 0x80, 0xA0, 0xA4
QUEUE_FW_BASE, DMA_NCRISC_BASE, DMA_RING, CP_RING = 0x200, 0x4000, 0x9000, 0x5000
RING_DEPTH, RING_ENTRY = 64, 8

PKT_SIZE, PKT_EXEC, PKT_WAIT, PKT_SIGNAL, PKT_TIMESTAMP, PKT_COPY, PKT_LINK = 64, 1, 3, 4, 5, 7, 8
INLINE_BYTES, EXEC_INDIRECT = 128, 1
LINK_ASYNC = 2

ETH_X = (1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10)
ERISC_PC, ERISC_RESET, ERISC_CODE, LINK_BOX = 0xFFB14008, 1 << 12, 0x20000, 0x2C000

DRAM_BASE, DRAM_PAGE = (1 << 63) | (12 << 56), 4096
MAX_COPY = 1 << 30
ARENA_MIN = 32 << 20
STAGE_SLOTS, STAGE_CHUNK = 4, 1 << 20
WALL_CLOCK_HZ = 1350.0

# ---- Exceptions, PIC Linker, and Compiled Program ----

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

  def gp_base(self) -> int | None: return self.bss[0] + 0x800 if self.bss[1] else None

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
      sizes = {addr: len(data) for addr, data in self.segments}
      code = dict(zip(("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2"), (sizes[addr] for addr in entries)))
      breakdown = ", ".join(f"{name} {n} B" for name, n in code.items())
      raise L1Overflow(f"TT program {len(out)} bytes exceeds 32 KiB slot ({PROG_MAX_BYTES} B). "
                       f"{breakdown}, header/data/alignment {len(out) - sum(code.values())} B")
    return bytes(out)

@dataclass(frozen=True)
class Program:
  """Compiled position-independent Blackhole kernel binary (64-byte header + RV32/Tensix image, <= 32 KiB)."""
  image: bytes
  name: str = ""
  scratch: tuple[int, ...] = ()
  reserved: tuple[int, ...] = ()  # graph temporaries, including live values on idle workers
  entries: tuple[int, int, int, int, int] = field(init=False)
  ctrl: int = field(init=False)
  cores: int = field(init=False)
  flags: int = field(init=False)
  exchange: tuple[int, int] = field(init=False)  # (bytes_per_worker, rounds)
  l1_end: int = field(init=False)
  pid: int = field(init=False)

  @property
  def span(self) -> int: return round_up(len(self.image), 64)

  def __post_init__(self):
    if not PROG_HDR_BYTES <= len(self.image) <= PROG_MAX_BYTES:
      raise L1Overflow(f"{self.name or 'program'}: invalid TT program size {len(self.image)} B (limit {PROG_MAX_BYTES} B)")
    e0, e1, e2, e3, e4, ctrl, cores, flags, ex_sz, ex_r = struct.unpack_from("<10I", self.image, 0)
    l1_end = max(self.scratch, default=DATA_BASE)
    if not DATA_BASE <= l1_end <= L1_END:
      raise L1Overflow(f"{self.name}: scratch {l1_end:#x} out of worker L1 range [{DATA_BASE:#x}..{L1_END:#x}]")
    if self.scratch and cores and len(self.scratch) != cores:
      raise ValueError("worker scratch length does not match active cores")
    object.__setattr__(self, "entries", (e0, e1, e2, e3, e4))
    object.__setattr__(self, "ctrl", ctrl)
    object.__setattr__(self, "cores", cores)
    object.__setattr__(self, "flags", flags)
    object.__setattr__(self, "exchange", (ex_sz, ex_r) if (flags & PROG_EXCHANGE) else (0, 0))
    object.__setattr__(self, "l1_end", l1_end)
    object.__setattr__(self, "pid", int.from_bytes(hashlib.sha256(self.image).digest()[:8], "little"))
