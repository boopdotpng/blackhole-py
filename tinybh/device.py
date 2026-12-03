from __future__ import annotations

import atexit, collections, concurrent.futures, copy, ctypes, math, mmap, struct, time
from collections.abc import Callable, Sequence
from typing import Any
import numpy as np
from . import fw
from .compiler import Program, ir, isa
from .dtype import DType, dtypes
from .hcq import ACTIVE_GRAPH, Profiler, pack_phys_rect
from .pci import Card, Core, CoreRect, HostMemory, Words, buffer_address, open_card

TAG_AICLK = 14
TAG_ENABLED_TENSIX_COL = 34
DRAM_BANK_SIZE, DRAM_PAGE_MAX = 0xFF000000, 4096
PROGRAM_CACHE_BYTES = 10 << 20
NOC_MAX_BURST = 0x4000
HOST_DTYPES = {dtypes.bool: "bool", dtypes.u8: "uint8", dtypes.i32: "int32", dtypes.u32: "uint32",
               dtypes.u64: "uint64", dtypes.fp16: "float16", dtypes.bf16: "uint16", dtypes.fp32: "float32",
               dtypes.bfp8: "uint8", dtypes.bfp4: "uint8", dtypes.e4m3: "uint8"}

def round_up(x: int, n: int) -> int: return -(-x // n) * n

def dram(offset: int, page: int = DRAM_PAGE_MAX, banks: int = 8) -> int:
  if not (0 <= offset < banks * DRAM_BANK_SIZE and 64 <= page <= 16384 and page % 64 == 0):
    raise ValueError(f"invalid DRAM offset {offset} or page size {page}")
  tag = (page.bit_length() - 1) << 56 if page & (page - 1) == 0 else (page // 64 - 1) << 48
  return 1 << 63 | tag | offset

def dram_bank(bank: int, offset: int, banks: int = 8) -> int:
  if not (0 <= bank < banks and 0 <= offset < DRAM_BANK_SIZE and offset % 64 == 0):
    raise ValueError(f"invalid bank {bank} or DRAM offset {offset}")
  return (3 << 62) | (bank << 32) | offset

class Signal:
  # a u64 counter in pinned host memory that the device writes over PCIe
  def __init__(self, host: HostMemory, offset: int): self.mem, self.offset, self.addr = host.mem, offset, host.noc_addr + offset
  @property
  def value(self) -> int: return struct.unpack_from("<Q", self.mem, self.offset)[0]
  def wait(self, value: int, timeout: float = 10.0):
    if self.value >= value: return
    start = time.monotonic()
    deadline, spin = start + timeout, start + 100e-6
    while (v := self.value) < value:
      now = time.monotonic()
      if now > deadline: raise TimeoutError(f"signal is {v}, waiting for {value}")
      if now > spin: time.sleep(0)  # past a short spin, let other Python threads run between polls

class Event:
  """Completion handle returned by eager kernel launches and Graph replays (a value on the compute timeline)."""
  def __init__(self, device: Device, sequence: int): self.device, self.sequence = device, sequence
  def wait(self, timeout: float = 10.0): self.device.kernel_signal.wait(self.sequence, timeout)
  @property
  def done(self) -> bool: return self.device.kernel_signal.value >= self.sequence
  synchronize = wait

class MultiEvent:
  """Completion handle across multiple devices' compute timelines."""
  def __init__(self, events: Sequence[Event], *, on_timeout: Callable[[], str] | None = None):
    self.events, self._on_timeout = tuple(events), on_timeout

  def wait(self, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    for e in self.events:
      rem = max(0.0, deadline - time.monotonic())
      try: e.wait(rem)
      except TimeoutError as ex:
        if self._on_timeout is not None:
          raise TimeoutError(f"{ex} ({self._on_timeout()})") from None
        raise

  @property
  def done(self) -> bool: return all(e.done for e in self.events)
  synchronize = wait

class CopyEvent:
  """Completion handle for copies on the DMA queue (a value on the copy timeline)."""
  def __init__(self, device: Device, value: int): self.device, self.value = device, value
  def wait(self, timeout: float = 60.0): self.device.dma.signal.wait(self.value, timeout)
  @property
  def done(self) -> bool: return self.device.dma.signal.value >= self.value
  synchronize = wait

class MultiCopyEvent:
  """Completion handle for async DMA copies across multiple devices."""
  def __init__(self, events: Sequence[CopyEvent]): self.events = tuple(events)
  def wait(self, timeout: float = 60.0):
    deadline = time.monotonic() + timeout
    for e in self.events: e.wait(max(0.0, deadline - time.monotonic()))
  @property
  def done(self) -> bool: return all(e.done for e in self.events)
  synchronize = wait

class SharedPinnedMemory:
  """Host memory pinned once into every Device in `devices` (shared HCQ2 signals and multi-card KV host cache)."""
  def __init__(self, devices: Sequence[Device], nbytes: int):
    from .pci import libc, map_memory, view_at
    if not devices: raise ValueError("SharedPinnedMemory requires at least one device")
    for d in devices:
      if not d.card.can_pin: raise RuntimeError("this backend cannot pin host memory")
    self.devices = tuple(devices)
    self.nbytes, self.closed = round_up(max(nbytes, 1), mmap.PAGESIZE), False
    self._libc = libc
    self.va = map_memory(self.nbytes, flags=mmap.MAP_PRIVATE)
    self.addrs: dict[Device, int] = {}
    try:
      self.mem = view_at(self.va, self.nbytes)
      for d in self.devices:
        self.addrs[d] = d.card.pin(self.va, self.nbytes)
    except BaseException:
      for d in list(self.addrs):
        try: d.card.unpin(self.va, self.nbytes)
        except OSError: pass
      libc.munmap(ctypes.c_void_p(self.va), ctypes.c_size_t(self.nbytes))
      raise
    for d in self.devices: d._pinned.add(self)

  def addr_for(self, device: Device) -> int: return self.addrs[device]

  def numpy(self, dtype=np.uint8, offset: int = 0, count: int = -1) -> np.ndarray:
    return np.frombuffer(self.mem, dtype, count, offset)

  def close(self):
    if self.closed: return
    self.closed = True
    try:
      for d in self.devices:
        d._pinned.discard(self)
        if not d.closed:
          try: d.card.unpin(self.va, self.nbytes)
          except OSError: pass
    finally:
      self._libc.munmap(ctypes.c_void_p(self.va), ctypes.c_size_t(self.nbytes))

  def __enter__(self): return self
  def __exit__(self, *_): self.close()

class PinnedMemory:
  """Page-aligned host memory pinned once for the device: copies to and from it are pure DMA packets (no staging,
  no per-copy pinning), so they can run on the copy queue while kernels run."""
  def __init__(self, device: Device, nbytes: int):
    from .pci import libc, map_memory, view_at
    if not device.card.can_pin: raise RuntimeError("this backend cannot pin host memory")
    self.device, self.nbytes, self.closed = device, round_up(max(nbytes, 1), mmap.PAGESIZE), False
    self._libc = libc
    self.va = map_memory(self.nbytes, flags=mmap.MAP_PRIVATE)
    try:
      self.mem = view_at(self.va, self.nbytes)
      self.addr = device.card.pin(self.va, self.nbytes)  # NoC address of byte 0
    except BaseException:
      libc.munmap(self.va, self.nbytes)
      raise
    device._pinned.add(self)

  def numpy(self, dtype=np.uint8, offset: int = 0, count: int = -1) -> np.ndarray:
    return np.frombuffer(self.mem, dtype, count, offset)

  def close(self):
    if self.closed: return
    self.closed = True
    self.device._pinned.discard(self)
    try: self.device.card.unpin(self.va, self.nbytes)
    finally: self._libc.munmap(ctypes.c_void_p(self.va), ctypes.c_size_t(self.nbytes))

  def __enter__(self): return self
  def __exit__(self, *_): self.close()

def _pkt(*words: int) -> bytes: return struct.pack("<16I", *words, *(0,) * (16 - len(words)))

class DMA:
  """The DMA core's HCQ2 copy queue: command buffers of COPY / WAIT / SIGNAL packets with their own timeline
  (`signal`), independent of the CP's. Nothing here waits for kernels unless a command buffer says so."""
  COPY_THREADS = 4
  PIN_CHUNK, PIN_DEPTH = 64 << 20, 3
  MAX_COPY = 1 << 30  # bytes per COPY packet

  window: Words  # the DMA core's L1, set by Device._boot_dma

  def __init__(self, card: Card, host: HostMemory, stage_base: int, stage_size: int, arena_off: int, arena_size: int):
    self.card, self.host, self.stage_base, self.stage_size = card, host, stage_base, stage_size
    self.signal, self.timeline, self.submitted = Signal(host, 0), 0, 0
    self.arena_off, self.arena_size, self.head = arena_off, arena_size, 0
    self.live: collections.deque[tuple[int, int]] = collections.deque()  # (arena start, timeline value) per command buffer
    self.slot, self.slot_done = 0, [0, 0]
    self.pool: concurrent.futures.ThreadPoolExecutor | None = None
    self.pending_pins = []

  def _alloc(self, n: int, timeout: float) -> int:
    if n >= self.arena_size: raise ValueError(f"copy command buffer of {n} bytes exceeds the {self.arena_size}-byte arena")
    deadline = time.monotonic() + timeout
    while True:
      done = self.signal.value
      while self.live and self.live[0][1] <= done: self.live.popleft()
      if not self.live:
        self.head = 0
        return 0
      tail = self.live[0][0]
      if self.head >= tail:
        if self.head + n <= self.arena_size: return self.head
        if n < tail: return 0
      elif self.head + n < tail: return self.head
      if time.monotonic() > deadline: raise TimeoutError("copy queue command arena is full")

  def run(self, pkts: bytes | bytearray, timeout: float = 60.0) -> int:
    """Submit packets as one command buffer followed by a SIGNAL of the next timeline value; returns that value."""
    value = self.timeline + 1
    sig = self.signal.addr
    pkts = bytes(pkts) + _pkt(fw.PKT_SIGNAL, 0, sig & 0xFFFFFFFF, sig >> 32, value & 0xFFFFFFFF, value >> 32)
    off = self._alloc(len(pkts), timeout)
    at = self.arena_off + off
    self.host.mem[at:at + len(pkts)] = pkts
    self.head = off + round_up(len(pkts), 64)
    self.live.append((off, value))
    seq = self.submitted + 1
    deadline = time.monotonic() + timeout
    while seq - self.window[fw.DMA_RPTR // 4] > fw.DMA_DEPTH - 1:
      if time.monotonic() > deadline: raise TimeoutError("DMA ring full")
    ring = (fw.DMA_RING + (seq % fw.DMA_DEPTH) * fw.CP_IB_BYTES) // 4
    addr = self.host.noc_addr + at
    self.window[ring + 0] = addr & 0xFFFFFFFF
    self.window[ring + 1] = addr >> 32
    self.window[ring + 2] = len(pkts)
    self.window[fw.DMA_WPTR // 4] = seq & 0xFFFFFFFF
    self.submitted, self.timeline = seq, value
    return value

  @classmethod
  def copy_packets(cls, copies: Sequence[tuple[int, int, int]]) -> bytearray:
    out = bytearray()
    for dst, src, size in copies:
      for at in range(0, size, cls.MAX_COPY):
        n, d, s = min(cls.MAX_COPY, size - at), dst + at, src + at
        out += _pkt(fw.PKT_COPY, 0, d & 0xFFFFFFFF, d >> 32, s & 0xFFFFFFFF, s >> 32, n)
    return out

  @staticmethod
  def wait_packet(signal_addr: int, value: int) -> bytes:
    return _pkt(fw.PKT_WAIT, 0, signal_addr & 0xFFFFFFFF, signal_addr >> 32, value & 0xFFFFFFFF, value >> 32)

  def submit(self, dst: int, src: int, size: int, timeout: float = 60.0) -> int:
    if not 0 <= size < 1 << 32: raise ValueError("invalid DMA descriptor")
    return self.run(self.copy_packets([(dst, src, size)]), timeout)

  def synchronize(self, timeout: float = 10.0):
    self.signal.wait(self.timeline, timeout)
    self.release_pins()

  def release_pins(self, reset=False):
    if not self.pending_pins: return
    completed = self.signal.value
    while self.pending_pins and (reset or self.pending_pins[0][0] <= completed):
      _, va, size, view = self.pending_pins[0]
      self.card.unpin(va, size)
      view.release()
      self.pending_pins.pop(0)

  def close(self):
    self.release_pins(reset=True)
    if self.pool: self.pool.shutdown()

  def _staged(self, size: int, timeout: float):
    for off in range(0, size, self.stage_size):
      i, self.slot = self.slot, self.slot ^ 1
      self.signal.wait(self.slot_done[i], timeout)
      yield off, min(self.stage_size, size - off), self.stage_base + i * self.stage_size, i

  def _direct(self, dev_addr: int, host: memoryview, to_device: bool, timeout: float) -> bool:
    page, n = mmap.PAGESIZE, len(host)
    if (va := buffer_address(host)) % 64: return False
    def copy_chunk(at: int, noc: int, size: int) -> int:
      d, h = dev_addr + (at - va), noc
      return self.submit(d, h, size, timeout) if to_device else self.submit(h, d, size, timeout)
    if n < self.PIN_CHUNK // 4 or not self.card.can_pin: return False
    chunks, at = [], va
    while at < va + n:
      stop, pin_va = min(va + n, at // page * page + self.PIN_CHUNK), at // page * page
      chunks.append((at, stop, pin_va, round_up(stop, page) - pin_va))
      at = stop
    pool, pin = self._pool(), lambda c: self.card.pin(c[2], c[3], read_only=to_device)
    pins = collections.deque((c, pool.submit(pin, c)) for c in chunks[:self.PIN_DEPTH])
    copying, unpins = collections.deque(), []
    def retire():
      c, val = copying[0]
      try: self.signal.wait(val, timeout)
      except BaseException:
        for chunk, value in copying:
          self.pending_pins.append((value, chunk[2], chunk[3], memoryview(host)))
        copying.clear()
        raise
      copying.popleft()
      unpins.append(pool.submit(self.card.unpin, c[2], c[3]))
    try:
      for k, c in enumerate(chunks):
        try: noc = pins.popleft()[1].result()
        except OSError:
          if k == 0: return False
          raise
        if k + self.PIN_DEPTH < len(chunks): pins.append((nxt := chunks[k + self.PIN_DEPTH], pool.submit(pin, nxt)))
        try: val = copy_chunk(c[0], noc + (c[0] - c[2]), c[1] - c[0])
        except BaseException:
          self.card.unpin(c[2], c[3])
          raise
        copying.append((c, val))
        if len(copying) > self.PIN_DEPTH: retire()
    finally:
      try:
        while copying: retire()
      finally:
        for c, f in pins:
          try: f.result()
          except OSError: continue
          unpins.append(pool.submit(self.card.unpin, c[2], c[3]))
        for f in unpins: f.result()
    return True

  def _pool(self) -> concurrent.futures.ThreadPoolExecutor:
    if self.pool is None: self.pool = concurrent.futures.ThreadPoolExecutor(self.COPY_THREADS)
    return self.pool

  def _memcpy(self, dst: int, src: int, n: int):
    part = round_up(-(-n // self.COPY_THREADS), 64)
    list(self._pool().map(lambda at: ctypes.memmove(dst + at, src + at, min(part, n - at)), range(0, n, part)))

  def copyin(self, dest: int, src, timeout: float = 60.0):
    with memoryview(src).cast("B") as host:
      if self._direct(dest, host, True, timeout): return
      va = buffer_address(host)
      for off, n, buf, slot in self._staged(len(host), timeout):
        self._memcpy(self.host.addr + buf, va + off, n)
        self.slot_done[slot] = self.submit(dest + off, self.host.noc_addr + buf, n, timeout)
    self.synchronize(timeout)

  def copyout(self, dest, src: int, timeout: float = 60.0):
    with memoryview(dest).cast("B") as host:
      if host.readonly: raise ValueError("copyout needs a writable buffer")
      if self._direct(src, host, False, timeout): return
      va = buffer_address(host)
      def drain(off, n, buf, val):
        self.signal.wait(val, timeout)
        self._memcpy(va + off, self.host.addr + buf, n)
      pending = None
      for off, n, buf, slot in self._staged(len(host), timeout):
        self.slot_done[slot] = val = self.submit(self.host.noc_addr + buf, src + off, n, timeout)
        if pending: drain(*pending)
        pending = off, n, buf, val
      if pending: drain(*pending)

TILE_DTYPES = (dtypes.bf16, dtypes.fp16, dtypes.fp32, dtypes.i32, dtypes.u32, dtypes.u8, dtypes.e4m3)

def tile_shape(shape: Sequence[int]) -> tuple[int, ...]:
  """The padded shape a tensor is stored as: (N,) is one row, the last two dims round up to multiples of 32."""
  *b, r, c = (1, *shape) if len(shape) == 1 else tuple(shape)
  return (*b, -(-r // 32) * 32, -(-c // 32) * 32)

def tilize(x: np.ndarray) -> np.ndarray:
  """[..., R, C] row-major -> 32x32 tiles of four 16x16 faces, tiles row-major: [..., R//32, C//32, 1024]."""
  *b, r, c = x.shape
  return np.ascontiguousarray(x.reshape(*b, r // 32, 2, 16, c // 32, 2, 16)
                              .transpose(*range(len(b)), -6, -3, -5, -2, -4, -1).reshape(*b, r // 32, c // 32, 1024))

def untilize(t: np.ndarray, shape: Sequence[int]) -> np.ndarray:
  """Inverse of tilize: tiles back to row-major `shape` ([..., R, C])."""
  *b, r, c = shape
  return np.ascontiguousarray(t.reshape(*b, r // 32, c // 32, 2, 2, 16, 16)
                              .transpose(*range(len(b)), -6, -4, -2, -5, -3, -1).reshape(*b, r, c))

def _to_bf16(x: np.ndarray) -> np.ndarray:
  """float -> bf16 bits (round to nearest even)."""
  u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
  return ((u + 0x7FFF + (u >> 16 & 1)) >> 16).astype(np.uint16)

class Buffer:
  """A tensor in device DRAM (interleaved across banks, or pinned to one with `bank=`), stored as 32x32 tiles of
  16x16 faces (the layout kernels load), zero-padded to whole tiles. `shape` is the logical shape. Make them with
  bh.empty / bh.zeros / bh.array. (tiled=False, host buffers and page views are raw bytes: Inkling's pre-packed
  layouts and staging tables, until those go away.)"""
  def __init__(self, device: Device, shape: Sequence[int], dtype: DType | str, host: bool = False, page: int = DRAM_PAGE_MAX,
               bank: int | None = None, tiled: bool = False):
    self.device, self.shape, self.dtype, self.host, self.bank = device, tuple(shape), dtypes.from_name(dtype), host, bank
    self.tiled = tiled
    self.base: Buffer | None = None   # the buffer a page_view aliases (graphs patch views of inputs through it)
    if self.dtype not in HOST_DTYPES: raise ValueError(f"{self.dtype} has no host representation")
    if tiled:
      if host: raise ValueError("host buffers can't be tiled")
      if self.dtype not in TILE_DTYPES: raise ValueError(f"{self.dtype} tensors aren't supported yet (block formats need packing)")
      if not self.shape: raise ValueError("a tensor needs at least one dimension")
    self.numpy_type = np.dtype(HOST_DTYPES[self.dtype])
    self.stored = tile_shape(self.shape) if tiled else self.shape   # padded shape as laid out in memory
    self.nbytes = math.prod(self.stored) * self.numpy_type.itemsize
    if not 64 <= page <= NOC_MAX_BURST or page % 64: raise ValueError("invalid DRAM page size")
    if host:
      if bank is not None: raise ValueError("host buffer cannot specify DRAM bank")
      self.offset = device.alloc_host(max(self.nbytes, 64))
      self.addr = device.host.noc_addr + self.offset
    else:
      self.addr = device.alloc_dram(self.nbytes, page, bank=bank)

  def page_view(self, byte_offset: int, shape: int | Sequence[int]) -> Buffer:
    """Alias a page-aligned sub-region of this DRAM buffer (preserves bank interleaving; zero copy)."""
    if self.host: raise ValueError("page_view requires a DRAM buffer")
    v = copy.copy(self)
    v.shape = v.stored = (shape,) if isinstance(shape, int) else tuple(shape)
    v.tiled = False   # a byte window: raw
    v.nbytes = math.prod(v.shape) * self.numpy_type.itemsize
    if self.bank is not None:
      align = 64
    else:
      shift = (self.addr >> 56) & 63
      align = (1 << shift) if shift else (((self.addr >> 48) & 255) + 1) * 64
    if byte_offset < 0 or byte_offset % align or byte_offset + v.nbytes > self.nbytes or any(n < 0 for n in v.shape):
      raise ValueError(f"invalid DRAM page_view: offset={byte_offset}, align={align}, nbytes={v.nbytes}/{self.nbytes}")
    v.addr = self.addr + byte_offset
    v.base = self.base or self
    return v

  view = page_view

  def raw(self) -> np.ndarray:
    """The stored elements in storage dtype (bf16 as uint16 bits), tiles as laid out: [..., R/32, C/32, 1024] for
    tensors. Host buffers: a live view."""
    if self.host: return np.ndarray(self.shape, self.numpy_type, self.device.host.mem, self.offset)
    self.device.synchronize()
    out = np.empty(self.stored, self.numpy_type)
    if self.nbytes: self.device.dma.copyout(out, self.addr)
    return out.reshape(*self.stored[:-2], self.stored[-2] // 32, self.stored[-1] // 32, 1024) if self.tiled else out

  def numpy(self) -> np.ndarray:
    """Logical values: untilized, unpadded, bf16 as float32. Host buffers: a live view of the raw storage."""
    x = self.raw()
    if self.host: return x
    if self.tiled:
      *b, r, c = (1, *self.shape) if len(self.shape) == 1 else self.shape
      x = untilize(x, self.stored)[..., :r, :c].reshape(self.shape)
    return (x.astype(np.uint32) << 16).view(np.float32) if self.dtype is dtypes.bf16 else x

  def copy_from(self, x) -> Buffer:
    """Upload logical values: floats round to bf16 for bf16 tensors (uint16 is taken as bf16 bits), then pad and
    tilize. Raw buffers take any array with the right number of bytes."""
    x = np.asarray(x)
    if self.dtype is dtypes.bf16 and x.dtype.kind == "f": x = _to_bf16(x)
    if self.tiled:
      if x.shape != self.shape: raise ValueError(f"shape {x.shape} into a {self.shape} tensor")
      x = x.astype(self.numpy_type, copy=False).reshape(self.stored[:-2] + (-1, self.shape[-1]))
      pad = [(0, 0)] * (x.ndim - 2) + [(0, self.stored[-2] - x.shape[-2]), (0, self.stored[-1] - x.shape[-1])]
      x = tilize(np.pad(x, pad))
    self.device.synchronize()
    if self.host:
      self.raw().reshape(-1).view(np.uint8)[:] = np.frombuffer(np.ascontiguousarray(x), np.uint8)
      return self
    data = memoryview(np.ascontiguousarray(x)).cast("B")
    if len(data) != self.nbytes: raise ValueError(f"{len(data)} bytes into a {self.nbytes}-byte buffer")
    self.device.dma.copyin(self.addr, data)
    return self

  def __repr__(self):
    return f"Buffer({self.shape}, {self.dtype}{', raw' if not self.tiled and not self.host else ''}{', host' if self.host else ''})"

class Device:
  """An open card. Device(i) opens card i once per process and returns the same object after that (buffers made with
  device=i use it too)."""
  kernel_data_base = fw.CTRL_BASE + fw.CTRL_MAX   # past the control window the firmware zeroes after each kernel
  _cp_window: Words  # the CP core's L1, set by _boot_cp
  _open: dict[int, Device] = {}

  def __new__(cls, index: int = 0):
    if (d := cls._open.get(index)) is not None and not d.closed: return d
    return super().__new__(cls)

  def __init__(self, index: int = 0):
    if Device._open.get(index) is self: return   # already open (cached by __new__)
    Device._open[index] = self
    self.index, self.rank, self.num_devices = index, 0, 1
    self.link: Any = None
    self.card, self.booted, self.closed = open_card(index), False, False
    self._launch_layouts: dict[Any, tuple[list[Core], list[CoreRect]]] = {}
    self._profiler: Profiler | None = None
    self._loaded: dict[Program, Loaded] = {}
    try:
      self.cols = (self.card.telemetry(TAG_ENABLED_TENSIX_COL) & 0x3FFF).bit_count()
      if self.cols not in (12, 14): raise RuntimeError(f"unsupported {self.card.name}: {self.cols} Tensix columns")
      self.dram_banks = 7 if self.card.name == "p100a" else 8
      right = 2 + self.cols
      self.dma_core, self.cp_core, self.grid = (right, 11), (right, 10), ((1, 2), (right, 11))
      self.worker_rects = (((1, 2), (7, 11)), ((10, 2), (right - 1, 11)), ((right, 2), (right, 9)))
      self.workers = [(x, y) for x in range(1, right + 1) if x not in (8, 9) for y in range(2, 12)
                      if (x, y) not in (self.dma_core, self.cp_core)]
      self._reset(self.grid)
      self.booted = True
      # Host memory: [signal page | heap for host buffers/cmdbufs | 2 DMA staging slots | unused 32 MiB tail].
      stage_base, stage_size = 64 << 20, 8 << 20
      self.host = self.card.alloc_host(stage_base + 2 * stage_size + (32 << 20))
      self.kernel_signal = Signal(self.host, 16)
      self.kernel_sequence = 0
      self.heap, self.heap_end, self.dram_top = mmap.PAGESIZE, stage_base, 0
      self.dram_limit = self.dram_banks * DRAM_BANK_SIZE
      self.bank_top = [DRAM_BANK_SIZE] * self.dram_banks
      self._pinned: set[PinnedMemory | SharedPinnedMemory] = set()
      arena = 2 << 20
      self.dma = DMA(self.card, self.host, stage_base, stage_size, self.alloc_host(arena, align=4096), arena)
      self._program_base = self.alloc_dram(PROGRAM_CACHE_BYTES)
      self._program_used = 0
      self._prog_cache: dict[bytes, int] = {}
      self._cp_submitted = 0
      # Each ring slot holds up to 4 packets (TS0 + EXEC + TS1 + SIGNAL = 256B) + 128B kernargs.
      self._run_slot_stride = 256 + fw.ARG_BYTES
      self._run_ring_off = self.alloc_host(fw.CP_DEPTH * self._run_slot_stride, align=64)
      self._run_ring_seq = [0] * fw.CP_DEPTH
      self._boot_dma()
      self._boot_cp()
      self._boot_workers()
      # Wait briefly for ARC to finish ramping AICLK from idle (800 MHz -> 1350 MHz) so WALL_CLOCK profiling is accurate immediately.
      ramp_deadline = time.monotonic() + 0.15
      while self.aiclk_mhz <= 800.0 and time.monotonic() < ramp_deadline:
        time.sleep(0.005)
    except BaseException:
      self.close()
      raise
    atexit.register(self.close)

  @property
  def aiclk_mhz(self) -> float:
    return float(self.card.telemetry(TAG_AICLK))

  # ---- Frontend: compile, graph, profile ----

  def load(self, program: Program) -> Loaded:
    """Upload a Program's code to this device once (Kernel calls do this on first use)."""
    if (ld := self._loaded.get(program)) is None:
      addr, nbytes, key = self.upload_program(program.images, ctrl_bytes=program.layout.ctrl_bytes)
      ld = self._loaded[program] = Loaded(program, addr, nbytes, key, self._grid_cores(program.kernel.grid))
    return ld

  def _grid_cores(self, grid: tuple[int, ...] | None) -> Sequence[Core | CoreRect] | None:
    if grid is None: return None
    if len(grid) == 1:
      n = grid[0]
      if not 1 <= n <= len(self.workers): raise ValueError(f"grid ({n},) exceeds {len(self.workers)} workers")
      return self.workers[:n]
    if len(grid) == 2:
      gx, gy = grid
      if gx == self.cols and gy == 10: return None  # full grid (138 workers on P150 / 118 on P100a)
      return self.worker_grid(gx, gy)
    raise ValueError(f"unsupported grid shape {grid!r}")

  def profile(self) -> Profiler:
    """Profile eager kernel launches using CP PKT_TIMESTAMP."""
    return Profiler(self)

  # ---- Low-level runtime ----

  def worker_grid(self, gcols: int, grows: int) -> list[Core]:
    if not (1 <= gcols <= self.cols - 1 and 1 <= grows <= 10): raise ValueError("invalid worker grid")
    return [(wx + (3 if wx >= 7 else 1), wy + 2) for wx in range(gcols) for wy in range(grows)]

  def synchronize(self, timeout: float = 10.0):
    self.dma.synchronize(timeout)
    if self.kernel_sequence: self.kernel_signal.wait(self.kernel_sequence, timeout)

  # ---- Copy queue: copies that overlap kernels ----

  def pinned(self, nbytes: int) -> PinnedMemory:
    """Host memory pinned for the life of the object, for async copies (see `copy`)."""
    return PinnedMemory(self, nbytes)

  def _noc(self, x: Buffer | PinnedMemory | SharedPinnedMemory | int, off: int) -> int:
    if isinstance(x, int): return x + off
    if isinstance(x, SharedPinnedMemory):
      if not 0 <= off <= x.nbytes: raise ValueError("offset outside pinned memory")
      return x.addr_for(self) + off
    if isinstance(x, PinnedMemory):
      if not 0 <= off <= x.nbytes: raise ValueError("offset outside pinned memory")
      return x.addr + off
    return x.addr + off

  def copies(self, copies: Sequence[tuple[Buffer | PinnedMemory | SharedPinnedMemory | int, int,
                                          Buffer | PinnedMemory | SharedPinnedMemory | int, int, int]], *,
             after: Event | CopyEvent | MultiEvent | MultiCopyEvent | Sequence[Event | CopyEvent | MultiEvent | MultiCopyEvent] = ()) -> CopyEvent:
    """Queue copies [(dst, dst_off, src, src_off, nbytes), ...] on the DMA core as one command buffer and return at once.
    dst/src: a DRAM or host Buffer, PinnedMemory, SharedPinnedMemory, or a raw NoC address. The copies start once every
    event in `after` is done (kernels on this device's compute timeline, or earlier copies), checked on the device."""
    pkts = bytearray()
    flat: list[Event | CopyEvent] = []
    for ev in (after,) if isinstance(after, (Event, CopyEvent, MultiEvent, MultiCopyEvent)) else after:
      if isinstance(ev, (MultiEvent, MultiCopyEvent)): flat.extend(ev.events)
      else: flat.append(ev)
    for ev in flat:
      if ev.device is not self: continue
      if isinstance(ev, Event):
        if ev.sequence and not ev.done: pkts += DMA.wait_packet(self.kernel_signal.addr, ev.sequence)
      elif not ev.done: pkts += DMA.wait_packet(self.dma.signal.addr, ev.value)
    pkts += DMA.copy_packets([(self._noc(d, do), self._noc(s, so), n) for d, do, s, so, n in copies if n])
    return CopyEvent(self, self.dma.run(pkts))

  def copy(self, dst: Buffer | PinnedMemory | int, src: Buffer | PinnedMemory | int, nbytes: int | None = None, *,
           dst_off: int = 0, src_off: int = 0, after: Event | CopyEvent | Sequence[Event | CopyEvent] = ()) -> CopyEvent:
    """Async copy on the DMA queue (see `copies`)."""
    if nbytes is None: nbytes = min(getattr(dst, "nbytes", 1 << 62) - dst_off, getattr(src, "nbytes", 1 << 62) - src_off)
    return self.copies([(dst, dst_off, src, src_off, nbytes)], after=after)

  def last_event(self) -> Event:
    """The compute timeline's latest submitted work."""
    return Event(self, self.kernel_sequence)

  def wait_for(self, *events: CopyEvent | Event) -> Event:
    """Make every kernel queued after this call wait (on the device) until `events` are done; the host returns at once."""
    pkts = bytearray()
    for ev in events:
      if isinstance(ev, CopyEvent):
        if not ev.done: pkts += DMA.wait_packet(self.dma.signal.addr, ev.value)
      elif not ev.done: pkts += DMA.wait_packet(self.kernel_signal.addr, ev.sequence)
    if not pkts: return self.last_event()
    slot = self.kernel_sequence % fw.CP_DEPTH
    if prev := self._run_ring_seq[slot]: self.kernel_signal.wait(prev)
    cmd_off = self._run_ring_off + slot * self._run_slot_stride
    sequence, sig = self.kernel_sequence + 1, self.kernel_signal
    pkts = pkts + _pkt(fw.PKT_SIGNAL, 0, sig.addr & 0xFFFFFFFF, sig.addr >> 32,
                                                     sequence & 0xFFFFFFFF, sequence >> 32)
    if len(pkts) > self._run_slot_stride: raise ValueError("too many events for one wait")
    self.host.mem[cmd_off:cmd_off + len(pkts)] = pkts
    self.kernel_sequence = sequence
    self._run_ring_seq[slot] = sequence
    self.submit_cp(self.host.noc_addr + cmd_off, len(pkts))
    return Event(self, sequence)

  def stop(self):
    for rect in self.worker_rects: self._reset(rect)

  def alloc_dram(self, size: int, page: int = DRAM_PAGE_MAX, *, bank: int | None = None) -> int:
    banks = self.dram_banks
    if size < 0: raise MemoryError(f"can't allocate {size} bytes of DRAM")
    if bank is not None:
      if not 0 <= bank < banks: raise ValueError(f"invalid DRAM bank {bank} (have {banks})")
      aligned = round_up(size, 64)
      offset = self.bank_top[bank] - aligned
      if offset < self.dram_top // banks:
        raise MemoryError(f"can't allocate {size} bytes on DRAM bank {bank}: collided with interleaved region")
      self.bank_top[bank] = offset
      return dram_bank(bank, offset, banks)
    offset = round_up(self.dram_top, banks * page)
    end = round_up(offset + round_up(size, banks * page), banks * DRAM_PAGE_MAX)
    if end > self.dram_limit or end // banks > min(self.bank_top):
      raise MemoryError(f"can't allocate {size} bytes of interleaved DRAM")
    self.dram_top = end
    return dram(offset, page, banks)

  def alloc_host(self, size: int, align: int = 64) -> int:
    offset = round_up(self.heap, align)
    if offset + size > self.heap_end: raise MemoryError(f"host heap is full: {size} bytes requested")
    self.heap = offset + size
    return offset

  def upload_program(self, images: dict[str, bytes], *, ctrl_bytes: int = 0) -> tuple[int, int, int]:
    """Install immutable code in the DRAM arena. Graph packets retain these addresses until close."""
    blob, key = fw.pack_kernel(images, ctrl_bytes=ctrl_bytes)
    if blob not in self._prog_cache:
      if self._program_used + len(blob) > PROGRAM_CACHE_BYTES: raise MemoryError("10 MiB device program arena is full")
      addr = self._program_base + self._program_used
      self.dma.copyin(addr, blob)
      self._prog_cache[blob] = addr
      self._program_used += len(blob)
    return self._prog_cache[blob], len(blob), key

  def submit_cp(self, cmdbuf_addr: int, cmdbuf_bytes: int, timeout: float = 10.0) -> int:
    """Enqueue one Indirect Buffer (cmdbuf_addr, cmdbuf_bytes) on the Command Processor."""
    if cmdbuf_addr % 64 or cmdbuf_bytes % fw.CP_PKT_BYTES: raise ValueError("unaligned CP command buffer")
    seq = self._cp_submitted + 1
    deadline = time.monotonic() + timeout
    while seq - self._cp_window[fw.CP_RPTR // 4] > fw.CP_DEPTH:
      if time.monotonic() > deadline: raise TimeoutError("CP ring full")
    at = (fw.CP_RING + (seq % fw.CP_DEPTH) * fw.CP_IB_BYTES) // 4
    self._cp_window[at + 0] = cmdbuf_addr & 0xFFFFFFFF
    self._cp_window[at + 1] = cmdbuf_addr >> 32
    self._cp_window[at + 2] = cmdbuf_bytes
    self._cp_window[at + 3] = 0
    self._cp_window[fw.CP_WPTR // 4] = seq & 0xFFFFFFFF
    self._cp_submitted = seq
    return seq

  def _launch_layout(self, cores: Sequence[Core | CoreRect] | None) -> tuple[list[Core], list[CoreRect]]:
    targets = self.worker_rects if cores is None else tuple(cores)
    key = tuple(tuple(t) if isinstance(t[0], int) else (tuple(t[0]), tuple(t[1])) for t in targets)
    if key in self._launch_layouts: return self._launch_layouts[key]
    def covers(target: Core | CoreRect, core: Core) -> bool:
      if isinstance(target[0], int): return tuple(target) == core
      (x0, y0), (x1, y1) = target
      return x0 <= core[0] <= x1 and y0 <= core[1] <= y1
    if all(isinstance(target[0], int) for target in targets):
      selected = {tuple(target) for target in targets}
      workers = [core for core in self.workers if core in selected]
    else:
      workers = [core for core in self.workers if any(covers(t, core) for t in targets)]
    if not workers: raise ValueError("kernel launch needs at least one worker")
    rectangles, previous = [], {}
    for x in sorted({x for x, _ in workers}):
      ys = sorted(y for cx, y in workers if cx == x)
      runs = []
      for y in ys:
        if runs and runs[-1][1] + 1 == y: runs[-1] = (runs[-1][0], y)
        else: runs.append((y, y))
      for y0, y1 in runs:
        index = previous.get((y0, y1))
        if index is not None and rectangles[index][1][0] == x - 1:
          rectangles[index] = (rectangles[index][0], (x, y1))
        else:
          previous[y0, y1] = len(rectangles)
          rectangles.append(((x, y0), (x, y1)))
    self._launch_layouts[key] = workers, rectangles
    return workers, rectangles

  def _launch_exec(self, prog_addr: int, prog_bytes: int, prog_key: int, args: bytes,
                   cores: Sequence[Core | CoreRect] | None, name: str = "kernel", *, flags: int = 0) -> Event:
    workers, targets = self._launch_layout(cores)
    slot = self.kernel_sequence % fw.CP_DEPTH
    if prev := self._run_ring_seq[slot]: self.kernel_signal.wait(prev)
    cmd_off = self._run_ring_off + slot * self._run_slot_stride
    args_off = cmd_off + 256
    if args: self.host.mem[args_off:args_off + len(args)] = args
    args_addr = self.host.noc_addr + args_off if args else 0
    rects = [pack_phys_rect(t) for t in targets]
    sequence = self.kernel_sequence + 1

    off = cmd_off
    ts1_addr = 0
    if self._profiler is not None:
      ts0_addr, ts1_addr = self._profiler._alloc_pair(name)
      struct.pack_into("<16I", self.host.mem, off, fw.PKT_TIMESTAMP, 0, ts0_addr & 0xFFFFFFFF, ts0_addr >> 32, *(0,) * 12)
      off += 64

    struct.pack_into("<16I", self.host.mem, off,
                     fw.PKT_EXEC, flags, prog_addr & 0xFFFFFFFF, prog_addr >> 32, prog_bytes, prog_key,
                     args_addr & 0xFFFFFFFF, args_addr >> 32, len(workers), (len(args) << 8) | len(rects),
                     *rects, *(0,) * (6 - len(rects)))
    off += 64

    if ts1_addr:
      struct.pack_into("<16I", self.host.mem, off, fw.PKT_TIMESTAMP, 0, ts1_addr & 0xFFFFFFFF, ts1_addr >> 32, *(0,) * 12)
      off += 64

    sig = self.kernel_signal
    struct.pack_into("<16I", self.host.mem, off,
                     fw.PKT_SIGNAL, 0, sig.addr & 0xFFFFFFFF, sig.addr >> 32,
                     sequence & 0xFFFFFFFF, sequence >> 32, *(0,) * 10)
    off += 64

    self.kernel_sequence = sequence
    self._run_ring_seq[slot] = sequence
    self.submit_cp(self.host.noc_addr + cmd_off, off - cmd_off)
    return Event(self, sequence)

  def run(self, images: dict[str, bytes], args: bytes = b"", cores: Sequence[Core | CoreRect] | None = None,
          data: dict[int, bytes] | None = None, *, ctrl_bytes: int = 0, name: str = "raw") -> int:
    """Launch raw per-role code `images` on `cores` (default: every worker) with up to 128 bytes of `args`."""
    if len(args) > fw.ARG_BYTES: raise ValueError(f"kernel args ({len(args)} B) exceed {fw.ARG_BYTES} B")
    prog_addr, prog_bytes, prog_key = self.upload_program(images, ctrl_bytes=ctrl_bytes)
    if data:
      _, targets = self._launch_layout(cores)
      self.synchronize()
      for target in targets:
        for addr, blob in data.items(): self.card.write(target, addr, blob)
    return self._launch_exec(prog_addr, prog_bytes, prog_key, args, cores, name=name).sequence

  def close(self):
    if self.closed: return
    if Device._open.get(self.index) is self: del Device._open[self.index]
    if self.link is not None:
      try: self.link.close()
      except Exception: pass
    self.closed = True
    try:
      if self.booted: self._reset(self.grid)
      for pm in list(getattr(self, "_pinned", ())): pm.close()
      if hasattr(self, "dma"): self.dma.close()
      if hasattr(self, "host"): self.host.close()
    finally: self.card.close()

  def _reset(self, rect: Core | CoreRect):
    self.card.write32(rect, fw.SOFT_RESET, fw.RESET_ALL | 0x180BF)

  def _boot_dma(self):
    core, (brisc, ncrisc) = self.dma_core, fw.dma_images(self.dram_banks)
    self.card.write(core, fw.DMA_WPTR, bytes(64))
    self.card.write(core, fw.DMA_BRISC_BASE, brisc)
    self.card.write(core, fw.DMA_NCRISC_BASE, ncrisc)
    self.card.write32(core, 0, isa.jal(imm=fw.DMA_BRISC_BASE))
    self.card.write32(core, fw.SOFT_RESET, fw.RESET_ALL & ~fw.RESET_BRISC)
    self.dma.window = self.card.window(core)
    deadline = time.monotonic() + 5.0
    while self.dma.window[fw.DMA_READY // 4] != 1:
      if time.monotonic() > deadline: raise TimeoutError("DMA core failed to boot")

  def _boot_cp(self):
    core, image = self.cp_core, fw.cp_image(self.dram_banks)
    state = bytearray(fw.CP_STATE_SIZE)
    self.card.write(core, fw.CP_STATE, state)
    self.card.write(core, fw.CP_BRISC_BASE, image)
    self.card.write32(core, 0, isa.jal(imm=fw.CP_BRISC_BASE))
    self.card.write32(core, fw.SOFT_RESET, fw.RESET_ALL & ~fw.RESET_BRISC)
    self._cp_window = self.card.window(core)
    deadline = time.monotonic() + 5.0
    while self._cp_window[fw.CP_READY // 4] != 1:
      if time.monotonic() > deadline: raise TimeoutError("CP core failed to boot")

  def _release_tensix(self):
    def code(*w): return struct.pack(f"<{len(w)}I", *w)
    def done(k): return [isa.addi(rd=6, imm=1), isa.sw(rs1=0, rs2=6, imm=0x7F0 + 4 * k)]
    sems = [w for i in range(8) for w in (isa.addi(rd=6, imm=1), isa.sw(rs1=5, rs2=6, imm=0x20 + 4 * i), isa.sw(rs1=5, rs2=6, imm=0x20 + 4 * i))]
    trisc0 = code(isa.lui(rd=5, imm=0xFFE80), *sems, *sems, *done(0), isa.jal(imm=0))
    nop = [isa.UNPACR_NOP(unpacker=u, set_dvalid=1, mode=1) for u in (0, 1)]
    brisc = code(isa.fence(), isa.lw(rd=6, imm=0x7F0), isa.beq(rs1=6, rs2=0, imm=-8), isa.lui(rd=5, imm=fw.INSTRN_BUF >> 12),
                 *[w for n in nop for w in (isa.lui(rd=6, imm=(n + 0x800) >> 12), isa.addi(rd=6, rs1=6, imm=(n & 0xFFF) - ((n & 0x800) << 1)),
                   isa.sw(rs1=5, rs2=6))], *done(1), isa.jal(imm=0))
    for rect in self.worker_rects:
      self.card.write(rect, 0, code(isa.jal(imm=0x10100)) + bytes(0x7EC) + bytes(16))
      self.card.write(rect, 0x10000, trisc0.ljust(0x100, b"\0") + brisc)
      self.card.write32(rect, fw.TRISC0_RESET_PC, 0x10000)
      self.card.write32(rect, fw.TRISC_RESET_PC_OVERRIDE, 1)
      self.card.write32(rect, fw.SOFT_RESET, fw.RESET_ALL & ~(fw.RESET_BRISC | 1 << 12))
    deadline = time.monotonic() + 0.5
    while any(self.card.read32(c, 0x7F4) != 1 for c in self.workers) and time.monotonic() < deadline: pass
    for rect in self.worker_rects: self._reset(rect)

  def _boot_workers(self):
    header = bytearray(fw.WORKER_FW_BASE)
    struct.pack_into("<I", header, 0, isa.jal(imm=fw.WORKER_FW_BASE))
    struct.pack_into(f"<{len(fw.DRAM_PORT_COORDS)}H", header, fw.DRAM_PORTS, *fw.DRAM_PORT_COORDS)
    payload = bytes(header) + fw.worker_image(self.cols, self.dram_banks)
    self._release_tensix()
    for rect in self.worker_rects:
      self.card.write(rect, 0, payload)
      # Zero hot GP_L1 control region (4 KiB of CBs + sflags) once at boot; worker firmware zeroes each kernel's ctrl_bytes on return.
      self.card.write(rect, fw.CTRL_BASE, bytes(4096))
    for rect in self.worker_rects: self.card.write32(rect, fw.SOFT_RESET, fw.RESET_ALL & ~fw.RESET_BRISC)
    deadline = time.monotonic() + 5.0
    for core in self.workers:
      while self.card.read32(core, fw.WORK_READY) != 1:
        if time.monotonic() > deadline: raise TimeoutError(f"worker {core} failed to boot")


def _dev(device: Device | int) -> Device: return device if isinstance(device, Device) else Device(device)

def empty(shape: int | Sequence[int], dtype: DType | str = dtypes.bf16, *, device: Device | int = 0,
          bank: int | None = None) -> Buffer:
  """An uninitialized tensor on `device` (a Device or card index), stored as 32x32 tiles."""
  return Buffer(_dev(device), (shape,) if isinstance(shape, int) else shape, dtype, bank=bank, tiled=True)

def zeros(shape: int | Sequence[int], dtype: DType | str = dtypes.bf16, *, device: Device | int = 0,
          bank: int | None = None) -> Buffer:
  return _zero(empty(shape, dtype, device=device, bank=bank))

_NP_DTYPES = {"bool": dtypes.bool, "uint8": dtypes.u8, "int32": dtypes.i32, "uint32": dtypes.u32, "uint64": dtypes.u64,
              "float16": dtypes.fp16, "float32": dtypes.fp32, "float64": dtypes.fp32}

def array(x, dtype: DType | str | None = None, *, device: Device | int = 0, bank: int | None = None) -> Buffer:
  """Upload a numpy array as a tensor: converted to `dtype` (default: from the array), padded and tilized.
  `.numpy()` gives the logical values back."""
  x = np.asarray(x)
  dt = dtypes.from_name(dtype) if dtype is not None else _NP_DTYPES.get(x.dtype.name)
  if dt is None: raise TypeError(f"no runtime type for {x.dtype}; pass dtype=")
  return empty(x.shape, dt, device=device, bank=bank).copy_from(x)

def _zero(b: Buffer) -> Buffer:
  if b.host:
    b.raw().fill(0)
    return b
  chunk = bytes(min(b.nbytes, 16 << 20))
  for off in range(0, b.nbytes, len(chunk) or 1):
    b.device.dma.copyin(b.addr + off, memoryview(chunk)[:min(len(chunk), b.nbytes - off)])
  return b

# Raw (untiled) buffers: only for Inkling's pre-packed layouts and host staging tables. Not part of the API; these go
# away once Inkling uploads logical tensors and host data is staged into DRAM by the graph.
def raw_empty(shape: int | Sequence[int], dtype: DType | str, *, device: Device | int = 0, host: bool = False,
              page: int = DRAM_PAGE_MAX, bank: int | None = None) -> Buffer:
  return Buffer(_dev(device), (shape,) if isinstance(shape, int) else shape, dtype, host, page, bank=bank)
def raw_zeros(shape: int | Sequence[int], dtype: DType | str, *, device: Device | int = 0, host: bool = False,
              bank: int | None = None) -> Buffer:
  return _zero(raw_empty(shape, dtype, device=device, host=host, bank=bank))
def raw_array(x, dtype: DType | str | None = None, *, device: Device | int = 0, bank: int | None = None) -> Buffer:
  x = np.asarray(x)
  dt = dtypes.from_name(dtype) if dtype is not None else _NP_DTYPES.get(x.dtype.name)
  if dt is None: raise TypeError(f"no runtime type for {x.dtype}; pass dtype=")
  return raw_empty(x.shape, dt, device=device, bank=bank).copy_from(x)

class Loaded:
  """A Program uploaded to one device: where its code lives and which cores it launches on by default."""
  __slots__ = ("program", "name", "prog_addr", "prog_bytes", "prog_key", "cores", "args_bytes", "uses_remote_device")
  def __init__(self, program: Program, prog_addr: int, prog_bytes: int, prog_key: int, cores: Sequence[Core | CoreRect] | None):
    self.program, self.name = program, program.name
    self.prog_addr, self.prog_bytes, self.prog_key, self.cores = prog_addr, prog_bytes, prog_key, cores
    self.args_bytes, self.uses_remote_device = program.args_bytes, program.uses_remote_device
  def __repr__(self) -> str: return f"<Loaded {self.name} {self.prog_bytes} B @ {self.prog_addr:#x}>"

def launch(program: Program, args: tuple, kwargs: dict, *, dev: Device | None = None,
           cores: Sequence[Core | CoreRect] | None = None, tag: str | None = None) -> Event:
  """Kernel.__call__: launch now, or record into the @graph being captured. The device is `dev=`, else the one every
  Buffer arg lives on."""
  bound = program.bind(*args, **kwargs)
  bufdevs = {v.device for v in bound.values() if isinstance(v, Buffer)}
  if (target := dev) is None:
    if len(bufdevs) != 1:
      raise ValueError(f"{program.name}(): can't tell which device to run on ({len(bufdevs)} devices in the Buffer args); pass dev=")
    target = next(iter(bufdevs))
  if bufdevs - {target}: raise ValueError(f"{program.name}(): Buffer args belong to another Device")
  ld = target.load(program)
  cores = ld.cores if cores is None else cores
  block = program.pack(bound)
  if (cap := ACTIVE_GRAPH.get()) is not None:
    cap.record(target, ld, bound, block, cores, tag)
    return Event(target, 0)
  flags = fw.EXEC_SYNC_ETH if ld.uses_remote_device else 0
  return target._launch_exec(ld.prog_addr, ld.prog_bytes, ld.prog_key, block, cores, name=tag or ld.name, flags=flags)
