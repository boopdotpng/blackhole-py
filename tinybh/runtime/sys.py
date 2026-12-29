"""Low-level Linux/sysfs device discovery, ioctl/mmap wrappers (`FileIOInterface`, `MMIOInterface`), and heap `Allocator`."""
from __future__ import annotations
import ctypes, fcntl, os
from bisect import bisect_left
from ctypes import c_int, c_int64, c_size_t, c_uint64, c_void_p
from typing import Any, NamedTuple, cast
from tinybh.helpers import getenv, round_up, to_mv

SYSFS_ROOT = "/sys/class/tenstorrent"
_libc = ctypes.CDLL(None, use_errno=True)
_mmap, _munmap = _libc.mmap, _libc.munmap
_mmap.restype, _mmap.argtypes = c_uint64, [c_void_p, c_size_t, c_int, c_int, c_int, c_int64]
_munmap.restype, _munmap.argtypes = c_int, [c_void_p, c_size_t]

class SysfsCardInfo(NamedTuple):
  """Static metadata probed from `/sys/class/tenstorrent` for one device node."""
  node: int
  card_type: str
  asic_id: int | None
  bdf: str
  iommu_dma: bool

def read_sysfs(path:str, default:str|None="") -> str|None:
  """Read and strip a single sysfs attribute file, returning `default` on `OSError`."""
  try:
    with open(path) as f: return f.read().strip()
  except OSError: return default

def probe_sysfs(node:int) -> SysfsCardInfo:
  """Probe card type, ASIC ID, PCI BDF, and IOMMU DMA status for `/dev/tenstorrent/<node>`."""
  base = f"{SYSFS_ROOT}/tenstorrent!{node}"
  raw_id = read_sysfs(f"{base}/tt_asic_id")
  try: bdf = os.path.basename(os.path.realpath(f"{base}/device"))
  except OSError: bdf = ""
  return SysfsCardInfo(node, (read_sysfs(f"{base}/tt_card_type") or "").lower(), int(raw_id, 16) if raw_id else None, bdf,
                       (read_sysfs(f"{base}/device/iommu_group/type") or "").startswith("DMA"))

def visible_cards() -> list[int]:
  """Return sorted `/dev/tenstorrent/*` device node indices, filtered by `TT_DEVICES` if set."""
  try: cards = sorted(int(x) for x in os.listdir("/dev/tenstorrent") if x.isdigit())
  except FileNotFoundError: return []
  if not (visible := getenv("TT_DEVICES", "")): return cards
  ids = [int(x) for x in visible.split(",")]
  if len(set(ids)) != len(ids) or any(not 0 <= i < len(cards) for i in ids): raise ValueError(f"invalid TT_DEVICES={visible} for {cards}")
  return [cards[i] for i in ids]

class FileIOInterface:
  """Thin RAII wrapper over a Linux character-device file descriptor for `ioctl` and `mmap`."""
  def __init__(self, path:str, flags:int=os.O_RDONLY): self.fd = os.open(path, flags)
  def close(self):
    """Close the underlying file descriptor if still open."""
    if getattr(self, "fd", -1) >= 0:
      os.close(self.fd)
      self.fd = -1
  def __del__(self): self.close()
  def ioctl(self, request, arg):
    """Invoke `fcntl.ioctl` on the open file descriptor."""
    return fcntl.ioctl(self.fd, request, arg)
  def mmap(self, start, sz, prot, flags, offset):
    """Map `sz` bytes from this file descriptor starting at `offset` and return the virtual address."""
    return FileIOInterface._mmap(start, sz, prot, flags, self.fd, offset)
  @staticmethod
  def _mmap(start, sz, prot, flags, fd, offset):
    if (x := _mmap(start, sz, prot, flags, fd, offset)) == 0xffffffffffffffff:
      raise OSError(f"Failed to mmap {sz} bytes at {hex(start)}: {os.strerror(ctypes.get_errno())}")
    return x
  @staticmethod
  def anon_mmap(start, sz, prot, flags, offset):
    """Allocate an anonymous `mmap` region of `sz` bytes and return its virtual address."""
    return FileIOInterface._mmap(start, sz, prot, flags, -1, offset)
  @staticmethod
  def munmap(buf, sz):
    """Unmap `sz` bytes starting at virtual address `buf`."""
    return _munmap(buf, sz)

class MMIOInterface:
  """Typed `memoryview` wrapper over a mapped MMIO or pinned host memory region."""
  def __init__(self, addr:int, nbytes:int, fmt:str="B"):
    self.mv, self.addr, self.nbytes, self.fmt = to_mv(addr, nbytes).cast(cast(Any, fmt)), addr, nbytes, fmt
  def __getitem__(self, k): return (self.mv[k] if self.fmt == "B" else self.mv[k].tolist()) if isinstance(k, slice) else self.mv[k]
  def __setitem__(self, k, v): self.mv[k] = v
  def view(self, offset:int=0, size:int|None=None, fmt:str|None=None) -> MMIOInterface:
    """Return a sub-window view starting at byte `offset` with optional byte `size` and element format `fmt`."""
    return MMIOInterface(self.addr + offset, (self.nbytes - offset) if size is None else size, fmt=fmt or self.fmt)

class Allocator:
  """First-fit coalescing block allocator for DRAM and pinned host arenas."""
  def __init__(self, size:int, base:int=0, block_size:int=64):
    self.size, self.base, self.block_size = size, base, block_size
    self.free_blocks: list[tuple[int, int]] = [(0, size)] if size > 0 else []
    self.used: dict[int, int] = {}
  @property
  def empty(self) -> bool:
    """True when no blocks are currently allocated."""
    return not self.used
  def alloc(self, req_size:int) -> int:
    """Allocate at least `req_size` bytes rounded up to `block_size` and return its address."""
    sz = round_up(max(self.block_size, req_size), self.block_size)
    for i, (lo, length) in enumerate(self.free_blocks):
      if sz <= length:
        self.free_blocks[i:i + 1] = [(lo + sz, length - sz)] if sz < length else []
        self.used[lo] = sz
        return lo + self.base
    raise MemoryError(f"Can't allocate {req_size} bytes")
  def free(self, addr:int):
    """Return a previously allocated block at `addr` to the free list and coalesce neighbors."""
    lo = addr - self.base
    hi = lo + self.used.pop(lo)
    i = bisect_left(self.free_blocks, (lo, 0))
    if i > 0 and sum(self.free_blocks[i - 1]) == lo: lo = self.free_blocks.pop(i := i - 1)[0]
    if i < len(self.free_blocks) and self.free_blocks[i][0] == hi: hi += self.free_blocks.pop(i)[1]
    self.free_blocks.insert(i, (lo, hi - lo))
