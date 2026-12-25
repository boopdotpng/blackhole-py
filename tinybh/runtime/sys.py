"""Low-level Linux mmap/ioctl, MMIO views, sysfs card discovery, and coalescing arena allocator."""
from __future__ import annotations
import ctypes, fcntl, os, struct
from ctypes import c_int, c_int64, c_size_t, c_uint64, c_void_p
from dataclasses import dataclass
from tinybh.helpers import getenv, round_up, to_mv

SYSFS_ROOT = "/sys/class/tenstorrent"
_libc = ctypes.CDLL(None, use_errno=True)
_mmap = _libc.mmap; _mmap.restype = c_uint64; _mmap.argtypes = [c_void_p, c_size_t, c_int, c_int, c_int, c_int64]
_munmap = _libc.munmap; _munmap.restype = c_int; _munmap.argtypes = [c_void_p, c_size_t]

@dataclass(frozen=True, slots=True)
class SysfsCardInfo:
  node: int
  card_type: str
  asic_id: int | None
  bdf: str
  iommu_dma: bool

def _read_sysfs(path:str) -> str:
  try:
    with open(path) as f: return f.read().strip()
  except OSError: return ""

def probe_sysfs(node:int) -> SysfsCardInfo:
  base = f"{SYSFS_ROOT}/tenstorrent!{node}"
  card_type = _read_sysfs(f"{base}/tt_card_type").lower()
  raw_id = _read_sysfs(f"{base}/tt_asic_id")
  try: bdf = os.path.basename(os.path.realpath(f"{base}/device"))
  except OSError: bdf = ""
  return SysfsCardInfo(node, card_type, int(raw_id, 16) if raw_id else None, bdf,
                       _read_sysfs(f"{base}/device/iommu_group/type").startswith("DMA"))

def visible_cards() -> list[int]:
  try: cards = sorted(int(x) for x in os.listdir("/dev/tenstorrent") if x.isdigit())
  except FileNotFoundError: return []
  if not (visible := getenv("TT_DEVICES", "")): return cards
  ids = [int(x) for x in visible.split(",")]
  if len(set(ids)) != len(ids) or any(i < 0 or i >= len(cards) for i in ids):
    raise ValueError(f"invalid TT_DEVICES={visible} for {cards}")
  return [cards[i] for i in ids]

class FileIOInterface:
  def __init__(self, path:str="", flags:int=os.O_RDONLY, fd:int|None=None):
    self.path, self.fd = path, fd if fd is not None else os.open(path, flags)
  def close(self):
    if getattr(self, "fd", -1) >= 0: os.close(self.fd); self.fd = -1
  def __del__(self): self.close()
  def ioctl(self, request, arg): return fcntl.ioctl(self.fd, request, arg)
  def mmap(self, start, sz, prot, flags, offset): return FileIOInterface._mmap(start, sz, prot, flags, self.fd, offset)
  def read(self, size=None, binary=False, offset=None):
    if offset is not None: return os.pread(self.fd, size, offset)
    with open(self.fd, "rb" if binary else "r", closefd=False) as f: return f.read(size)
  def write(self, content, binary=False, offset=None):
    if offset is not None: return os.pwrite(self.fd, content, offset)
    with open(self.fd, "wb" if binary else "w", closefd=False) as f: f.write(content)
  @staticmethod
  def _mmap(start, sz, prot, flags, fd, offset):
    x = _mmap(start, sz, prot, flags, fd, offset)
    if x == 0xffffffffffffffff: raise OSError(f"Failed to mmap {sz} bytes at {hex(start)}: {os.strerror(ctypes.get_errno())}")
    return x
  @staticmethod
  def anon_mmap(start, sz, prot, flags, offset): return FileIOInterface._mmap(start, sz, prot, flags, -1, offset)
  @staticmethod
  def munmap(buf, sz): return _munmap(buf, sz)
  @staticmethod
  def exists(path): return os.path.exists(path)
  @staticmethod
  def readlink(path): return os.readlink(path)
  def listdir(self): return os.listdir(self.path)

class MMIOInterface:
  def __init__(self, addr:int, nbytes:int, fmt:str="B"):
    self.mv, self.addr, self.nbytes, self.fmt = to_mv(addr, nbytes).cast(fmt), addr, nbytes, fmt
  def __len__(self): return self.nbytes // struct.calcsize(self.fmt)
  def __getitem__(self, k): return (self.mv[k] if self.fmt == "B" else self.mv[k].tolist()) if isinstance(k, slice) else self.mv[k]
  def __setitem__(self, k, v): self.mv[k] = v
  def view(self, offset:int=0, size:int|None=None, fmt=None) -> MMIOInterface:
    return MMIOInterface(self.addr + offset, (self.nbytes - offset) if size is None else size, fmt=fmt or self.fmt)

class Allocator:
  """Coalescing free-list allocator for DRAM and pinned host arenas."""
  def __init__(self, size:int, base:int=0, block_size:int=64):
    self.size, self.base, self.block_size = size, base, block_size
    self.free_blocks: list[tuple[int, int]] = [(0, size)] if size > 0 else []
    self.used: dict[int, int] = {}

  @property
  def empty(self) -> bool: return not self.used

  def alloc(self, req_size:int, align:int=1) -> int:
    sz = round_up(max(self.block_size, req_size), self.block_size)
    for i, (lo, length) in enumerate(self.free_blocks):
      start = round_up(lo, align)
      if (end := start + sz) <= lo + length:
        repl = ([(lo, start - lo)] if start > lo else []) + ([(end, lo + length - end)] if end < lo + length else [])
        self.free_blocks[i:i + 1] = repl
        self.used[start] = sz
        return start + self.base
    raise MemoryError(f"Can't allocate {req_size} bytes")

  def free(self, addr:int):
    lo = addr - self.base
    hi = lo + self.used.pop(lo)
    i = 0
    while i < len(self.free_blocks) and self.free_blocks[i][0] < lo: i += 1
    if i > 0 and self.free_blocks[i - 1][0] + self.free_blocks[i - 1][1] == lo:
      i -= 1; lo = self.free_blocks.pop(i)[0]
    if i < len(self.free_blocks) and self.free_blocks[i][0] == hi:
      hi += self.free_blocks.pop(i)[1]
    self.free_blocks.insert(i, (lo, hi - lo))
