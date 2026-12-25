"""Low-level Linux mmap/ioctl, MMIO views, sysfs card discovery, and TLSF allocator for tt-kmd."""
from __future__ import annotations
import collections, ctypes, fcntl, os, struct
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
  """Read non-intrusive card metadata from Linux sysfs without opening /dev/tenstorrent."""
  base = f"{SYSFS_ROOT}/tenstorrent!{node}"
  card_type = _read_sysfs(f"{base}/tt_card_type").lower()
  raw_id = _read_sysfs(f"{base}/tt_asic_id")
  asic_id = int(raw_id, 16) if raw_id else None
  try: bdf = os.path.basename(os.path.realpath(f"{base}/device"))
  except OSError: bdf = ""
  iommu = _read_sysfs(f"{base}/device/iommu_group/type").startswith("DMA")
  return SysfsCardInfo(node, card_type, asic_id, bdf, iommu)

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
    self.path: str = path
    self.fd: int = fd if fd is not None else os.open(path, flags)
  def close(self):
    if getattr(self, "fd", -1) >= 0:
      os.close(self.fd)
      self.fd = -1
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
    if x == 0xffffffffffffffff:
      raise OSError(f"Failed to mmap {sz} bytes at {hex(start)}: {os.strerror(ctypes.get_errno())}")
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

class TLSFAllocator:
  """Two-Level Segregated Fit allocator for DRAM, host DMA, and L1 arenas."""
  def __init__(self, size:int, base:int=0, block_size:int=16, lv2_cnt:int=16):
    self.size, self.base, self.block_size, self.l2_cnt = size, base, block_size, lv2_cnt.bit_length()
    self.storage: list = [collections.defaultdict(list) for _ in range(size.bit_length() + 1)]
    self.lv1_entries: list[int] = [0] * len(self.storage)
    self.blocks: dict[int, tuple[int, int|None, int|None, bool]] = {0: (size, None, None, True)}
    if size > 0: self._set_free(0, size, True)

  def lv(self, size:int) -> tuple[int, int]:
    l1 = size.bit_length()
    return l1, (size - (1 << (l1 - 1))) >> max(0, l1 - self.l2_cnt)

  def _set_free(self, start:int, size:int, free:bool):
    l1, l2 = self.lv(size)
    if free: self.storage[l1][l2].append(start)
    else: self.storage[l1][l2].remove(start)
    self.lv1_entries[l1] += 1 if free else -1
    self.blocks[start] = (size, start + size, self.blocks[start][2], free)
    return self

  def _split_block(self, start:int, size:int, new_size:int):
    _, nxt, prev, is_free = self.blocks[start]
    assert not is_free
    self.blocks[start] = (new_size, start + new_size, prev, False)
    self.blocks[start + new_size] = (size - new_size, nxt, start, False)
    if nxt in self.blocks: self.blocks[nxt] = (self.blocks[nxt][0], self.blocks[nxt][1], start + new_size, self.blocks[nxt][3])
    return self

  def alloc(self, req_size:int, align:int=1) -> int:
    req_size = max(self.block_size, req_size)
    size = max(self.block_size, req_size + align - 1)
    size = round_up(size, 1 << (size.bit_length() - self.l2_cnt))
    size_l1, size_l2 = self.lv(size)
    for l1 in range(size_l1, len(self.storage)):
      if self.lv1_entries[l1] == 0: continue
      for l2 in range(size_l2 if l1 == size_l1 else 0, 1 << self.l2_cnt):
        if len(self.storage[l1][l2]) > 0:
          start = self.storage[l1][l2][0]
          nsize = self.blocks[start][0]
          self._set_free(start, nsize, False)
          if (new_start := round_up(start, align)) != start:
            head_size = new_start - start
            self._split_block(start, nsize, head_size)._set_free(start, head_size, True)
            start, nsize = new_start, nsize - head_size
          if nsize > req_size: self._split_block(start, nsize, req_size)._set_free(start + req_size, nsize - req_size, True)
          return start + self.base
    raise MemoryError(f"Can't allocate {req_size} bytes")

  def free(self, start:int):
    start -= self.base
    size, nxt, prev, _ = self.blocks[start]
    if nxt in self.blocks and self.blocks[nxt][3]:
      self._set_free(nxt, nxt_size := self.blocks[nxt][0], False)
      del self.blocks[nxt]
      size, nxt = size + nxt_size, nxt + nxt_size
    if prev is not None and self.blocks[prev][3]:
      self._set_free(prev, prev_size := self.blocks[prev][0], False)
      del self.blocks[start]
      start, size = prev, size + prev_size
    if nxt in self.blocks: self.blocks[nxt] = (self.blocks[nxt][0], self.blocks[nxt][1], start, self.blocks[nxt][3])
    self._set_free(start, size, True)
