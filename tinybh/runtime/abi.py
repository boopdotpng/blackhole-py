"""Shared host / compiler / firmware ABI contract (checked against fw/include/abi by make -C fw test)."""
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

# ---- Worker L1 memory map & jump table (fw/include/abi/memory.hpp) ----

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

# ---- CP / DMA command queue & Ethernet ABI ----

STATE, STATE_SIZE, WPTR, READY, QUEUE_ABI = 0x80, 0x100, 0x80, 0xA0, 0xA4
QUEUE_FAULT, QUEUE_DEBUG = 0x88, 0xA8
QUEUE_FAULT_NAMES = ("None", "InvalidOpcode", "InvalidEngine", "InvalidLength", "InvalidProgram",
                     "InvalidArguments", "InvalidFlags", "InvalidCopy")
CP_WORK_DONE, CP_PROG_COUNT, CP_CODE_GEN, CP_PMC_DONE = 0x4080, 0x4090, 0x4094, 0x40C0
DMA_COPY_GO, DMA_COPY_DONE, DMA_PIPE_PROD, DMA_PIPE_CONS = 0x20, 0x30, 0x40, 0x50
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

# ---- Exceptions and Compiled Program ----

class L1Overflow(ValueError): pass

@dataclass(frozen=True)
class Program:
  """Compiled position-independent Blackhole kernel binary (64-byte header + 5 RV32/Tensix segments, <= 32 KiB)."""
  image: bytes
  name: str = ""
  scratch: tuple[int, ...] = ()
  entries: tuple[int, int, int, int, int] = field(init=False)
  ctrl: int = field(init=False)
  cores: int = field(init=False)
  flags: int = field(init=False)
  exchange: tuple[int, int] = field(init=False)  # (bytes_per_worker, rounds)
  l1_end: int = field(init=False)
  pid: int = field(init=False)

  @property
  def span(self) -> int: return round_up(len(self.image), 64)

  @classmethod
  def pack(cls, codes:tuple[bytes, bytes, bytes, bytes, bytes], *, ctrl:int=0, active:int=0, flags:int=0,
           exchange:tuple[int, int]=(0, 0), name:str="", scratch:tuple[int, ...]=()) -> Program:
    """Pack 5 PIC role binaries (BRISC, NCRISC, TRISC0..2) into a 64B-headed Program, deduplicating identical stubs."""
    if ctrl > CTRL_MAX: raise L1Overflow(f"TT CB control region {ctrl} bytes > {CTRL_MAX}")
    out = bytearray(PROG_HDR_BYTES)
    entries, seen = [], {}
    for code in codes:
      if (off := seen.get(code)) is None:
        pad = round_up(len(out), 16) - len(out)
        if pad: out += bytes(pad)
        off = seen[code] = len(out)
        out += code
      entries.append(off)
    struct.pack_into("<8I", out, 0, *entries, round_up(ctrl, 16), active, flags)
    if flags & PROG_EXCHANGE: struct.pack_into("<II", out, 32, *exchange)
    if len(out) > PROG_MAX_BYTES:
      breakdown = ", ".join(f"{r} {len(c)} B" for r, c in zip(("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2"), codes))
      raise L1Overflow(f"TT program {len(out)} bytes exceeds {PROG_MAX_BYTES} B slot ({breakdown})")
    return cls(bytes(out), name, scratch)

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
