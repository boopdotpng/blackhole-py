from __future__ import annotations
from dataclasses import dataclass, field
import functools, hashlib, struct
from pathlib import Path
from tinybh.helpers import getenv, round_up

FW_SUPPORTED_BANKS = (7, 8)
FACE_COLS, FACE_ROWS, SRCA_MAX_FACES, SRCB_MAX_FACES, DST_F32_FACES, GRID_COLS, GRID_ROWS = 16, (1, 2, 4, 8, 16), 4, 4, 16, 14, 10

@functools.cache
def load_fw(name:str) -> bytes:
  return (Path(getenv("TT_LOCAL_FW", str(Path(__file__).resolve().parents[2] / "fw" / "build"))) / name).read_bytes()

# ---- Worker L1 memory map & jump table (fw/abi.hpp) ----
L1_END, LINK_WORK, WORKER_BASE, RECT_ALL, NOC_QUEUE_DEPTH = 0x180000, 0x2C100, 0x200, 1 << 25, 8
CORE_X, CORE_Y, CORE_ID, CORE_NOC = 0x74, 0x14, 0x18, 0x1C
NCRISC_GO, WORK_READY, STEP_EPOCH, TRISC_BOOT = 0x30, 0x34, 0x38, 0x3C
LINK_NOC, DRAM_BANKS_ADDR, LINK_RANK, LINK_LINKS = 0x60, 0x64, 0x68, 0x70
FW_WAIT, FW_ATOMIC, FW_BCAST, FW_SEND, FW_DMA, FW_EXCHANGE = 0x204, 0x208, 0x20C, 0x210, 0x214, 0x218
ARG_BYTES, KERNEL_CTRL, CTRL_MAX, DATA_BASE, PROG_MAX_BYTES, PROG_HDR_BYTES = 0x1C0, 0x5000, 0xC00, 0x16000, 0x8000, 64
PROG_DMA_ONLY, PROG_READ_PORTS, PROG_EXCHANGE = 1, 4, 8

# ---- X280 command ring and packets ----
RING_DEPTH, RING_ENTRY = 64, 4
X280_INLINE_OFF = 0x0B0000
INLINE_SLOTS, INLINE_BYTES, CMD_STAGE_SIZE = 16, 16384, 0x40000
PKT_SIZE, PKT_EXEC, PKT_WAIT, PKT_SIGNAL, PKT_TIMESTAMP, PKT_COPY, PKT_LINK, PKT_CPU_CALL = 32, 1, 3, 4, 5, 7, 8, 9
LINK_ASYNC = 2
CPU_OP_NOP, CPU_OP_SAMPLE = 0, 1
SAMPLE_F32, SAMPLE_RAW_U01 = 1, 2

# ---- X280 L2CPU 0 (8,3) dispatch and sampling ABI ----
X280_TILE = (8, 3)
X280_DDR_BASE = 0x40012E000000
X280_CTRL_OFF = 0x080000
X280_COL_DONE_OFF = X280_CTRL_OFF + 0x0200
X280_RING_OFF = X280_CTRL_OFF + 0x1000
X280_STATS_OFF = X280_CTRL_OFF + 0x1800
X280_PROF_OFF = 0x090000
X280_PROF_CAP = 4096
X280_AUX_MB_OFF, X280_AUX_DONE_OFF = 0x10000, X280_CTRL_OFF + 0xC00
X280_MAX_VOCAB, SAMPLE_ARG_BYTES = 262144, 88
OOB_CTRL_OFF, OOB_TILES_OFF, OOB_SNAP_OFF, OOB_RING_OFF, OOB_RING_CAP = 0x010100, 0x010200, 0x010800, 0x100000, 16384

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
  entries: tuple[int, int, int, int, int] = field(init=False, repr=False, compare=False)
  ctrl: int = field(init=False, compare=False)
  cores: int = field(init=False, compare=False)
  flags: int = field(init=False, compare=False)
  l1_end: int = field(init=False, compare=False)
  exchange: tuple[int, int] = field(init=False, repr=False, compare=False)
  pid: int = field(init=False, repr=False, compare=False)

  def __post_init__(self):
    if not PROG_HDR_BYTES <= len(self.image) <= PROG_MAX_BYTES:
      raise L1Overflow(f"{self.name or 'program'}: invalid TT program size {len(self.image)} B (limit {PROG_MAX_BYTES} B)")
    e0, e1, e2, e3, e4, ctrl, cores, flags, ex_sz, ex_r = struct.unpack_from("<10I", self.image, 0)
    l1_end = max(self.scratch, default=DATA_BASE)
    if not DATA_BASE <= l1_end <= L1_END:
      raise L1Overflow(f"{self.name}: scratch {l1_end:#x} out of worker L1 range [{DATA_BASE:#x}..{L1_END:#x}]")
    if self.scratch and cores and len(self.scratch) != cores:
      raise ValueError("worker scratch length does not match active cores")
    for k, v in (
      ("entries", (e0, e1, e2, e3, e4)), ("ctrl", ctrl), ("cores", cores), ("flags", flags), ("l1_end", l1_end),
      ("exchange", (ex_sz, ex_r) if (flags & PROG_EXCHANGE) else (0, 0)),
      ("pid", int.from_bytes(hashlib.sha256(self.image).digest()[:8], "little")),
    ): object.__setattr__(self, k, v)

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
