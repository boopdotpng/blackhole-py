from __future__ import annotations
from dataclasses import dataclass
import functools, hashlib, struct
from pathlib import Path
from tinybh.helpers import getenv, round_up

FW_ABI_VERSION, WORKER_ABI_OFF, FW_SUPPORTED_BANKS = 0x42480007, 0x1C, (7, 8)
FACE_COLS, FACE_ROWS, SRCA_MAX_FACES, SRCB_MAX_FACES, DST_F32_FACES, GRID_COLS, GRID_ROWS = 16, (1, 2, 4, 8, 16), 4, 4, 16, 14, 10

@functools.cache
def load_fw(name:str) -> bytes:
  data = (Path(getenv("TT_LOCAL_FW", str(Path(__file__).resolve().parents[2] / "fw" / "build"))) / name).read_bytes()
  if name == "worker.bin" and (len(data) < WORKER_ABI_OFF + 4 or int.from_bytes(data[WORKER_ABI_OFF:WORKER_ABI_OFF + 4], "little") != FW_ABI_VERSION):
    raise RuntimeError("worker firmware ABI mismatch: run make -C fw")
  return data

# ---- Worker L1 memory map & jump table (fw/abi.hpp) ----
L1_END, LINK_WORK, WORKER_BASE, RECT_ALL, NOC_QUEUE_DEPTH = 0x180000, 0x2C100, 0x200, 1 << 25, 8
CORE_X, CORE_Y, CORE_ID, CORE_NOC, CP_NOC = 0x74, 0x14, 0x18, 0x1C, 0x2C
NCRISC_GO, WORK_READY, STEP_EPOCH, TRISC_BOOT = 0x30, 0x34, 0x38, 0x3C
LINK_NOC, DRAM_BANKS_ADDR, LINK_RANK, LINK_LINKS = 0x60, 0x64, 0x68, 0x70
FW_WAIT, FW_ATOMIC, FW_BCAST, FW_SEND, FW_DMA, FW_EXCHANGE = 0x204, 0x208, 0x20C, 0x210, 0x214, 0x218
ARG_BYTES, KERNEL_CTRL, CTRL_MAX, DATA_BASE, PROG_MAX_BYTES, PROG_HDR_BYTES = 0x1C0, 0x5000, 0xC00, 0x16000, 0x8000, 64
PROG_DMA_ONLY, PROG_READ_PORTS, PROG_EXCHANGE = 1, 4, 8

# ---- CP / DMA command queue & Ethernet ABI ----
STATE, STATE_SIZE, WPTR, QUEUE_TL, QUEUE_SYNC, READY, QUEUE_ABI = 0x80, 0x100, 0x80, 0x88, 0x8C, 0xA0, 0xA4
CP_WORK_DONE, CP_PROG_COUNT, CP_CODE_GEN, CP_PMC_DONE = 0x4080, 0x4090, 0x4094, 0x40C0
DMA_COPY_GO, DMA_COPY_DONE, DMA_PIPE_PROD, DMA_PIPE_CONS = 0x20, 0x30, 0x40, 0x50
QUEUE_FW_BASE, DMA_NCRISC_BASE, DMA_RING, CP_RING, RING_DEPTH, RING_ENTRY = 0x200, 0x4000, 0x9000, 0x5000, 64, 4
PKT_SIZE, PKT_EXEC, PKT_WAIT, PKT_SIGNAL, PKT_TIMESTAMP, PKT_COPY, PKT_LINK, PKT_CPU_CALL = 32, 1, 3, 4, 5, 7, 8, 9
SYNC_LOCAL, LINK_ASYNC = 1, 2
CPU_OP_NOP, CPU_OP_SAMPLE, CPU_OP_CUSTOM = 0, 1, 2

# ---- X280 L2CPU 0 (8,3) CQ + DMA + Sampler ABI ----
X280_TILE = (8, 3)
X280_DDR_BASE = 0x40012E000000
X280_CTRL_OFF = 0x080000
X280_CP_STATE_OFF = X280_CTRL_OFF + 0x0000
X280_DMA_STATE_OFF = X280_CTRL_OFF + 0x0100
X280_COL_DONE_OFF = X280_CTRL_OFF + 0x0200
X280_PMC_DONE_OFF = X280_CTRL_OFF + 0x0300
X280_CP_RING_OFF = X280_CTRL_OFF + 0x1000
X280_DMA_RING_OFF = X280_CTRL_OFF + 0x1400
X280_STATS_OFF = X280_CTRL_OFF + 0x1800
X280_PROF_OFF = 0x090000
X280_PROF_CAP = 4096
X280_CP_HI_TAG = (1 << 30) | (3 << 6) | 8
X280_DMA_HI_TAG = (1 << 30) | (1 << 29) | (3 << 6) | 8
ETH_X = (1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10)
ERISC_PC, ERISC_RESET, ERISC_CODE, LINK_BOX = 0xFFB14008, 1 << 12, 0x20000, 0x2C000
DRAM_BASE, DRAM_PAGE, MAX_COPY, ARENA_MIN = (1 << 63) | (12 << 56), 4096, 1 << 30, 32 << 20
STAGE_SLOTS, STAGE_CHUNK, WALL_CLOCK_HZ = 4, 1 << 20, 1350.0

class L1Overflow(ValueError):
  """Raised when a kernel image, control block, or persistent L1 buffer exceeds worker SRAM limits."""

@dataclass(frozen=True)
class Program:
  """Packed 5-RISC worker binary image (`BRISC`, `NCRISC`, `TRISC0`, `TRISC1`, `TRISC2`) ready for dispatch."""
  image: bytes
  name: str = ""
  scratch: tuple[int, ...] = ()

  def __post_init__(self):
    if not PROG_HDR_BYTES <= len(self.image) <= PROG_MAX_BYTES:
      raise L1Overflow(f"{self.name or 'program'}: invalid TT program size {len(self.image)} B (limit {PROG_MAX_BYTES} B)")
    e0, e1, e2, e3, e4, ctrl, cores, flags, ex_sz, ex_r = struct.unpack_from("<10I", self.image, 0)
    l1_end = max(self.scratch, default=DATA_BASE)
    if not DATA_BASE <= l1_end <= L1_END:
      raise L1Overflow(f"{self.name}: scratch {l1_end:#x} out of worker L1 range [{DATA_BASE:#x}..{L1_END:#x}]")
    if self.scratch and cores and len(self.scratch) != cores:
      raise ValueError("worker scratch length does not match active cores")
    vals = {"entries": (e0, e1, e2, e3, e4), "ctrl": ctrl, "cores": cores, "flags": flags, "l1_end": l1_end,
            "exchange": (ex_sz, ex_r) if (flags & PROG_EXCHANGE) else (0, 0),
            "pid": int.from_bytes(hashlib.sha256(self.image).digest()[:8], "little")}
    for k, v in vals.items(): object.__setattr__(self, k, v)

  @classmethod
  def pack(cls, codes:tuple[bytes, bytes, bytes, bytes, bytes], *, ctrl:int=0, active:int=0, flags:int=0,
           exchange:tuple[int, int]=(0, 0), name:str="", scratch:tuple[int, ...]=()) -> Program:
    """Pack five deduplicated RV32 binary blobs `(BRISC, NCRISC, TRISC0, TRISC1, TRISC2)` with header into a `Program`."""
    if ctrl > CTRL_MAX: raise L1Overflow(f"TT CB control region {ctrl} bytes > {CTRL_MAX}")
    out, entries, seen = bytearray(PROG_HDR_BYTES), [], {}
    for code in codes:
      if (off := seen.get(code)) is None:
        out += bytes(round_up(len(out), 16) - len(out))
        off = seen[code] = len(out)
        out += code
      entries.append(off)
    struct.pack_into("<8I", out, 0, *entries, round_up(ctrl, 16), active, flags)
    if flags & PROG_EXCHANGE: struct.pack_into("<II", out, 32, *exchange)
    if len(out) > PROG_MAX_BYTES:
      bd = ", ".join(f"{r} {len(c)} B" for r, c in zip(("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2"), codes))
      raise L1Overflow(f"TT program {len(out)} bytes exceeds {PROG_MAX_BYTES} B slot ({bd})")
    return cls(bytes(out), name, scratch)
