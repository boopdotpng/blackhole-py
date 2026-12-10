from __future__ import annotations

import atexit, collections, concurrent.futures, ctypes, math, mmap, struct, time
from collections.abc import Sequence
import numpy as np
from . import fw
from .pci import Core, CoreRect, Words, buffer_address, libc, map_memory, open_card, view_at

TAG_ENABLED_TENSIX_COL = 34
DRAM_BANK_SIZE, DRAM_PAGE, DRAM_BANKS = 0xFF000000, 4096, 8
MAX_COPY = 1 << 30      # bytes per COPY packet
STAGE = 8 << 20         # each of the two host staging slots copies to and from pageable memory go through
COPY_THREADS = 4        # host memcpy threads filling and draining the staging slots

def round_up(x: int, n: int) -> int: return -(-x // n) * n

def dram(offset: int, page: int = DRAM_PAGE) -> int:
  """The NoC address of `offset` in DRAM interleaved over the 8 banks in `page`-byte pages (a power of two)."""
  if not (0 <= offset < DRAM_BANKS * DRAM_BANK_SIZE and 64 <= page <= 16384 and page & (page - 1) == 0):
    raise ValueError(f"invalid DRAM offset {offset} or page size {page}")
  return 1 << 63 | (page.bit_length() - 1) << 56 | offset

def dram_bank(bank: int, offset: int) -> int:
  if not (0 <= bank < DRAM_BANKS and 0 <= offset < DRAM_BANK_SIZE and offset % 64 == 0):
    raise ValueError(f"invalid bank {bank} or DRAM offset {offset}")
  return (3 << 62) | (bank << 32) | offset

# ---- Packets and kernels ----

# Which workers a launch runs on: the first n of the gx x gy block of logical worker columns x rows, column-major.
Grid = tuple[int, int, int]

def packet(*words: int) -> bytes: return struct.pack("<16I", *words, *(0,) * (16 - len(words)))

def exec_packet(kern_addr: int, kern_bytes: int, grid: Grid, args_addr: int, args_bytes: int) -> bytes:
  if kern_addr % 64 or kern_bytes % 64 or not fw.CP_KERNELS <= kern_addr <= fw.L1_SIZE - kern_bytes:
    raise ValueError(f"kernel {kern_addr:#x}+{kern_bytes:#x} is not in the CP kernel cache")
  _gx, gy, n = grid
  return packet(fw.PKT_EXEC, 0, kern_addr, kern_bytes, args_addr & 0xFFFFFFFF, args_addr >> 32, n << 8 | gy, args_bytes)

def pack_kernel(images: dict[str, bytes], ctrl_bytes: int = 0) -> bytes:
  """A kernel as the CP launches it: a PROG_HDR_BYTES header (each role's code offset, 0 = inactive, then the control
  bytes the workers zero after it) and each role's program followed by fw.RET_STUB."""
  if ctrl_bytes < 0 or ctrl_bytes % 4: raise ValueError(f"ctrl_bytes ({ctrl_bytes}) must be a non-negative multiple of 4")
  if unknown := set(images) - set(fw.ROLES): raise ValueError(f"unknown RISC roles: {unknown}")
  body, offs = bytearray(), [0] * 5
  for idx, role in enumerate(fw.ROLES):
    if not (code := images.get(role, b"")): continue
    if len(code) % 4: raise ValueError(f"{role} image size {len(code)} is not 4-byte aligned")
    body.extend(bytes(-len(body) % 16))
    offs[idx] = fw.PROG_HDR_BYTES + len(body)
    body += code + fw.RET_STUB
  body.extend(bytes(-len(body) % 64))
  if len(body) > fw.CODE_SLOT_BYTES: raise MemoryError(f"kernel code ({len(body)} B) exceeds one worker code slot")
  return struct.pack("<6I", *offs, ctrl_bytes).ljust(fw.PROG_HDR_BYTES, b"\0") + bytes(body)

# ---- Timelines and events ----

class Signal:
  """A u64 in a device's pinned host memory that one of its queues writes over PCIe (that queue's timeline)."""
  def __init__(self, device: Device, offset: int):
    self.device, self.mem, self.offset, self.addr = device, device.host.mem, offset, device.host.noc_addr + offset
  @property
  def value(self) -> int: return struct.unpack_from("<Q", self.mem, self.offset)[0]
  def wait(self, value: int, timeout: float = 10.0):
    if self.value >= value: return
    start = time.monotonic()
    deadline, spin = start + timeout, start + 100e-6
    while (v := self.value) < value:
      now = time.monotonic()
      if now > deadline: raise TimeoutError(f"device {self.device.index} signal is {v}, waiting for {value}")
      if now > spin: time.sleep(0)  # past a short spin, let other Python threads run between polls

class Event:
  """Done once each of its timelines (kernels or copies, on one device or several) reaches its value. Returned by
  kernel launches, graph replays and copies; Event.join combines them."""
  __slots__ = ("points",)
  def __init__(self, *points: tuple[Signal, int]): self.points = points

  @staticmethod
  def join(events: Sequence[Event]) -> Event: return Event(*(p for e in events for p in e.points))

  @property
  def done(self) -> bool: return all(s.value >= v for s, v in self.points)

  def wait(self, timeout: float = 60.0):
    deadline = time.monotonic() + timeout
    for s, v in self.points: s.wait(v, max(0.0, deadline - time.monotonic()))
  synchronize = wait

# ---- Command queues ----

class Queue:
  """One core's command ring: the CP runs kernels, the DMA core copies. The host writes a command buffer of 64-byte
  packets to pinned memory and rings the core's doorbell with its address; the core runs them in order. Every
  submission ends by signaling the queue's timeline with its sequence number, and that signal is what frees the
  ring entry and the host memory (arena) the submission used."""
  def __init__(self, device: Device, core: Core, ring: int, depth: int, signal_off: int, arena_size: int):
    self.device, self.host, self.ring, self.depth = device, device.host, ring, depth
    self.window: Words = device.card.window(core)
    self.signal, self.timeline = Signal(device, signal_off), 0
    self.arena_off, self.arena_size, self.head = device.alloc_host(arena_size, align=4096), arena_size, 0
    self.live: collections.deque[tuple[int, int]] = collections.deque()  # (arena offset, timeline value), oldest first

  def wait_packets(self, events: Sequence[Event]) -> bytes:
    """WAIT packets for this device's unfinished points of `events`."""
    out = b""
    for e in events:
      for s, v in e.points:
        if s.device is not self.device: raise ValueError("a queue can only wait on its own device's timelines")
        if s.value < v: out += packet(fw.PKT_WAIT, 0, s.addr & 0xFFFFFFFF, s.addr >> 32, v & 0xFFFFFFFF, v >> 32)
    return out

  def stage(self, data: bytes | bytearray, timeout: float = 60.0) -> int:
    """Copy `data` into the arena; its NoC address stays valid until the next submission is done."""
    off = self._alloc(len(data), timeout)
    self.host.mem[off:off + len(data)] = data
    return self.host.noc_addr + off

  def run(self, pkts: bytes | bytearray, timeout: float = 60.0) -> Event:
    v = self.timeline + 1
    s = self.signal.addr
    return self.kick(self.stage(pkts + packet(fw.PKT_SIGNAL, 0, s & 0xFFFFFFFF, s >> 32, v & 0xFFFFFFFF, v >> 32), timeout),
                     len(pkts) + 64, timeout)

  def kick(self, addr: int, nbytes: int, timeout: float = 60.0) -> Event:
    """Submit the command buffer at NoC address `addr`; its last packet must signal `self.timeline + 1`."""
    if addr % 64 or nbytes % fw.PKT_BYTES: raise ValueError("unaligned command buffer")
    seq = self.timeline + 1
    self.signal.wait(seq - self.depth, timeout)   # the ring entry is free once the submission that used it is done
    at = (self.ring + seq % self.depth * fw.QUEUE_ENTRY_BYTES) // 4
    self.window[at], self.window[at + 1], self.window[at + 2] = addr & 0xFFFFFFFF, addr >> 32, nbytes
    self.window[fw.QUEUE_WPTR // 4] = seq & 0xFFFFFFFF
    self.timeline = seq
    return Event((self.signal, seq))

  def _alloc(self, n: int, timeout: float) -> int:
    n = round_up(n, 64)
    if n > self.arena_size: raise ValueError(f"{n} bytes exceed the {self.arena_size}-byte command arena")
    deadline = time.monotonic() + timeout
    while True:
      if self.live:
        tail = self.live[0][0]
        if self.head >= tail:   # free: [head, end) then [0, tail)
          if self.head + n > self.arena_size and n < tail: self.head = 0
          ok = self.head + n <= self.arena_size and (self.head > 0 or n < tail)
        else: ok = self.head + n < tail
      else: self.head, ok = 0, True
      if ok: break
      done = self.signal.value
      if self.live[0][1] > done and time.monotonic() > deadline: raise TimeoutError("command arena is full")
      while self.live and self.live[0][1] <= done: self.live.popleft()
    off = self.head
    self.head += n
    self.live.append((off, self.timeline + 1))
    return self.arena_off + off

# ---- Host memory ----

class Pinned:
  """Page-aligned host memory cards can DMA to and from: pinned into a card the first time a copy there uses it (one
  buffer can serve several cards, each copying its own part), unpinned on close. Copies to and from it are pure DMA
  packets, so they run on the copy queue while kernels run."""
  def __init__(self, nbytes: int):
    self.nbytes = round_up(max(nbytes, 1), mmap.PAGESIZE)
    self.va = map_memory(self.nbytes, flags=mmap.MAP_PRIVATE)
    self.mem, self.maps, self.closed = view_at(self.va, self.nbytes), {}, False

  def addr(self, device: Device) -> int:
    if (a := self.maps.get(device)) is None:
      if self.closed: raise ValueError("pinned memory is closed")
      if not device.card.can_pin: raise RuntimeError("this backend cannot pin host memory")
      a = self.maps[device] = device.card.pin(self.va, self.nbytes)
      device._pinned.add(self)
    return a

  def numpy(self, dtype=np.uint8, offset: int = 0, count: int = -1) -> np.ndarray:
    return np.frombuffer(self.mem, dtype, count, offset)

  def unmap(self, device: Device):
    if self.maps.pop(device, None) is None: return
    device._pinned.discard(self)
    if not device.closed: device.synchronize()   # no copy still reads or writes it (Device.close unmaps after its reset)
    device.card.unpin(self.va, self.nbytes)

  def close(self):
    if self.closed: return
    self.closed = True
    try:
      for d in list(self.maps): self.unmap(d)
    finally: libc.munmap(self.va, self.nbytes)

  def __enter__(self): return self
  def __exit__(self, *_): self.close()

# ---- Buffers ----

class Buffer:
  """Raw bytes in device DRAM (interleaved across the banks, or in one with `bank=`) or pinned host memory (`host=True`),
  viewed as a numpy `shape` / `dtype` array. Make them with bh.empty / bh.zeros / bh.array."""
  def __init__(self, device: Device, shape: Sequence[int], dtype, host: bool = False, bank: int | None = None):
    self.device, self.shape, self.dtype, self.host, self.bank = device, tuple(shape), np.dtype(dtype), host, bank
    self.nbytes = math.prod(self.shape) * self.dtype.itemsize
    if host:
      if bank is not None: raise ValueError("host buffer cannot specify DRAM bank")
      self.offset = device.alloc_host(max(self.nbytes, 64))
      self.addr = device.host.noc_addr + self.offset
    else:
      self.addr = device.alloc_dram(self.nbytes, bank=bank)

  def numpy(self) -> np.ndarray:
    """The contents (host buffers: a live view)."""
    if self.host: return np.ndarray(self.shape, self.dtype, self.device.host.mem, self.offset)
    self.device.synchronize()
    out = np.empty(self.shape, self.dtype)
    if self.nbytes: self.device.copyout(out, self.addr)
    return out

  def copy_from(self, x) -> Buffer:
    """Upload any array with the right number of bytes."""
    data = memoryview(np.ascontiguousarray(x)).cast("B")
    if len(data) != self.nbytes: raise ValueError(f"{len(data)} bytes into a {self.nbytes}-byte buffer")
    self.device.synchronize()
    if self.host: self.numpy().reshape(-1).view(np.uint8)[:] = np.frombuffer(data, np.uint8)
    else: self.device.copyin(self.addr, data)
    return self

  def __repr__(self): return f"Buffer({self.shape}, {self.dtype}{', host' if self.host else ''})"

# ---- Device ----

Place = Buffer | Pinned | int   # where a copy reads or writes: a Buffer, pinned host memory, or a raw NoC address

def copy_packets(copies: Sequence[tuple[int, int, int]]) -> bytes:
  return b"".join(packet(fw.PKT_COPY, 0, (d := dst + at) & 0xFFFFFFFF, d >> 32, (s := src + at) & 0xFFFFFFFF, s >> 32,
                         min(MAX_COPY, size - at))
                  for dst, src, size in copies for at in range(0, size, MAX_COPY))

class Device:
  """An open card. Device(i) opens card i once per process and returns the same object after that (buffers made with
  device=i use it too)."""
  _open: dict[int, Device] = {}

  def __new__(cls, index: int = 0):
    if (d := cls._open.get(index)) is None or d.closed:
      d = super().__new__(cls)
      d._init(index)
      cls._open[index] = d
    return d

  def _init(self, index: int):
    self.index = index
    self.card, self.closed = open_card(index), False
    self._kernels: dict[bytes, int] = {}   # packed kernel -> its address in the CP's L1
    self._kernels_top = fw.CP_KERNELS
    self._pinned: set[Pinned] = set()
    self._pool: concurrent.futures.ThreadPoolExecutor | None = None
    try:
      self.cols = (self.card.telemetry(TAG_ENABLED_TENSIX_COL) & 0x3FFF).bit_count()
      if self.cols not in (12, 14): raise RuntimeError(f"unsupported {self.card.name}: {self.cols} Tensix columns")
      if self.card.name == "p100a": raise RuntimeError("p100a (7 DRAM banks) is not supported")
      right = 2 + self.cols
      self.dma_core, self.cp_core, self.grid = (right, 11), (right, 10), ((1, 2), (right, 11))
      self.worker_rects = (((1, 2), (right - 1, 11)), ((right, 2), (right, 9)))   # host multicasts pass over cols 8-9
      self.workers = [(x, y) for x in range(1, right + 1) if x not in (8, 9) for y in range(2, 12)
                      if (x, y) not in (self.dma_core, self.cp_core)]
      self._reset(self.grid)
      # Host memory: [timelines | heap: host buffers, graphs, command arenas | 2 staging slots | unused 32 MiB tail].
      # DMA from the last 16 MiB of a pin runs at ~33 GB/s instead of ~56 (cause unknown), so nothing lives there.
      self.stage_off = 64 << 20
      self.host = self.card.alloc_host(self.stage_off + 2 * STAGE + (32 << 20))
      self.heap, self.dram_top = mmap.PAGESIZE, 0
      self.bank_top = [DRAM_BANK_SIZE] * DRAM_BANKS
      self._staged = [Event(), Event()]                 # the last copy through each staging slot
      self.dma = self._boot(self.dma_core, fw.dma_images(DRAM_BANKS), fw.DMA_BRISC_BASE,
                            Queue(self, self.dma_core, fw.DMA_RING, fw.QUEUE_DEPTH, 0, 2 << 20))
      self.cp = self._boot(self.cp_core, (fw.cp_image(DRAM_BANKS),), fw.CP_BRISC_BASE,
                           Queue(self, self.cp_core, fw.CP_RING, fw.QUEUE_DEPTH, 16, 2 << 20))
      self._boot_workers()
    except BaseException:
      self.close()
      raise
    atexit.register(self.close)

  # ---- Kernels ----

  def load_code(self, images: dict[str, bytes], *, ctrl_bytes: int = 0) -> tuple[int, int]:
    """Pack a kernel (pack_kernel) into the CP's kernel cache, once; returns its address and size there."""
    blob = pack_kernel(images, ctrl_bytes)
    if (addr := self._kernels.get(blob)) is None:
      addr = self._kernels_top
      if addr + len(blob) > fw.L1_SIZE:
        raise MemoryError(f"CP kernel cache is full: {len(self._kernels)} kernels use {addr - fw.CP_KERNELS} of "
                          f"{fw.L1_SIZE - fw.CP_KERNELS} bytes, {len(blob)} more requested")
      self.card.write(self.cp_core, addr, blob)   # lands before any later doorbell (posted writes, same core, in order)
      self._kernels[blob], self._kernels_top = addr, addr + len(blob)
    return addr, len(blob)

  def launch_grid(self, grid: tuple[int, ...] | None) -> Grid:
    """A kernel grid as (gx, gy, n): the first n workers of the gx x gy block of logical worker columns x rows, in
    column-major order. `(n,)` is the first n workers, `(gx, gy)` a block, None every worker (138 on p150a: the CP and
    DMA cores end the last column)."""
    if grid is None: return self.cols, 10, len(self.workers)
    if len(grid) == 1:
      n = grid[0]
      if not 1 <= n <= len(self.workers): raise ValueError(f"grid ({n},) exceeds {len(self.workers)} workers")
      return self.cols, 10, n
    if len(grid) == 2:
      gx, gy = grid
      if (gx, gy) == (self.cols, 10): return self.launch_grid(None)
      if not (1 <= gx <= self.cols and 1 <= gy <= (8 if gx == self.cols else 10)): raise ValueError(f"invalid worker grid {grid}")
      return gx, gy, gx * gy
    raise ValueError(f"unsupported grid shape {grid!r}")

  def grid_workers(self, grid: Grid) -> list[Core]:
    gx, gy, n = grid
    return [(x + (3 if x >= 7 else 1), y + 2) for x in range(gx) for y in range(gy)][:n]

  def _launch_exec(self, kern_addr: int, kern_bytes: int, args: bytes, grid: Grid) -> Event:
    return self.cp.run(exec_packet(kern_addr, kern_bytes, grid, self.cp.stage(args) if args else 0, len(args)))

  # ---- Timelines ----

  def last_event(self) -> Event:
    """The compute timeline's latest submitted work."""
    return Event((self.cp.signal, self.cp.timeline))

  def wait_for(self, *events: Event) -> Event:
    """Make every kernel queued after this call wait (on the device) until `events` are done; the host returns at once."""
    return self.cp.run(pkts) if (pkts := self.cp.wait_packets(events)) else self.last_event()

  def synchronize(self, timeout: float = 10.0):
    for q in (self.dma, self.cp): q.signal.wait(q.timeline, timeout)

  # ---- Copies ----

  def _noc(self, x: Place, off: int) -> int:
    if isinstance(x, int): return x + off
    if isinstance(x, Pinned):
      if not 0 <= off <= x.nbytes: raise ValueError("offset outside pinned memory")
      return x.addr(self) + off
    if x.device is not self: raise ValueError("a Buffer of another device")
    return x.addr + off

  def copies(self, copies: Sequence[tuple[Place, int, Place, int, int]], *, after: Event | Sequence[Event] = ()) -> Event:
    """Queue copies [(dst, dst_off, src, src_off, nbytes), ...] on the DMA core as one command buffer and return at once.
    They start once every event in `after` (kernels or copies of this device) is done, checked on the device."""
    pkts = self.dma.wait_packets((after,) if isinstance(after, Event) else after)
    return self.dma.run(pkts + copy_packets([(self._noc(d, do), self._noc(s, so), n) for d, do, s, so, n in copies if n]))

  def copy(self, dst: Place, src: Place, nbytes: int | None = None, *, dst_off: int = 0, src_off: int = 0,
           after: Event | Sequence[Event] = ()) -> Event:
    """Async copy on the DMA queue (see `copies`)."""
    if nbytes is None: nbytes = min(getattr(dst, "nbytes", 1 << 62) - dst_off, getattr(src, "nbytes", 1 << 62) - src_off)
    return self.copies([(dst, dst_off, src, src_off, nbytes)], after=after)

  def _memcpy(self, dst: int, src: int, n: int):
    if self._pool is None: self._pool = concurrent.futures.ThreadPoolExecutor(COPY_THREADS)
    part = round_up(-(-n // COPY_THREADS), 64)
    list(self._pool.map(lambda at: ctypes.memmove(dst + at, src + at, min(part, n - at)), range(0, n, part)))

  def _stage_slots(self, n: int, timeout: float):
    for i, off in enumerate(range(0, n, STAGE)):
      self._staged[i % 2].wait(timeout)
      yield off, min(STAGE, n - off), self.stage_off + i % 2 * STAGE, i % 2

  def copyin(self, dest: int, src, timeout: float = 60.0):
    """Copy any host buffer to the NoC address `dest` through the staging slots, and wait."""
    with memoryview(src).cast("B") as host:
      va = buffer_address(host)
      for off, n, stage, i in self._stage_slots(len(host), timeout):
        self._memcpy(self.host.addr + stage, va + off, n)
        self._staged[i] = self.dma.run(copy_packets([(dest + off, self.host.noc_addr + stage, n)]))
    Event.join(self._staged).wait(timeout)

  def copyout(self, dest, src: int, timeout: float = 60.0):
    """Copy from the NoC address `src` into a writable host buffer through the staging slots."""
    with memoryview(dest).cast("B") as host:
      if host.readonly: raise ValueError("copyout needs a writable buffer")
      va, pending = buffer_address(host), None
      def drain(off, n, stage, i):
        self._staged[i].wait(timeout)
        self._memcpy(va + off, self.host.addr + stage, n)
      for off, n, stage, i in self._stage_slots(len(host), timeout):
        self._staged[i] = self.dma.run(copy_packets([(self.host.noc_addr + stage, src + off, n)]))
        if pending: drain(*pending)   # drain the previous slot while this one fills
        pending = off, n, stage, i
      if pending: drain(*pending)

  # ---- Memory ----

  def alloc_dram(self, size: int, page: int = DRAM_PAGE, *, bank: int | None = None) -> int:
    banks = DRAM_BANKS
    if size < 0: raise MemoryError(f"can't allocate {size} bytes of DRAM")
    if bank is not None:
      if not 0 <= bank < banks: raise ValueError(f"invalid DRAM bank {bank} (have {banks})")
      offset = self.bank_top[bank] - round_up(size, 64)
      if offset < self.dram_top // banks:
        raise MemoryError(f"can't allocate {size} bytes on DRAM bank {bank}: collided with interleaved region")
      self.bank_top[bank] = offset
      return dram_bank(bank, offset)
    offset = round_up(self.dram_top, banks * page)
    end = round_up(offset + round_up(size, banks * page), banks * DRAM_PAGE)
    if end > banks * DRAM_BANK_SIZE or end // banks > min(self.bank_top):
      raise MemoryError(f"can't allocate {size} bytes of interleaved DRAM")
    self.dram_top = end
    return dram(offset, page)

  def alloc_host(self, size: int, align: int = 64) -> int:
    offset = round_up(self.heap, align)
    if offset + size > self.stage_off: raise MemoryError(f"host heap is full: {size} bytes requested")
    self.heap = offset + size
    return offset

  # ---- Boot and shutdown ----

  def close(self):
    if self.closed: return
    if Device._open.get(self.index) is self: del Device._open[self.index]
    self.closed = True
    try:
      if hasattr(self, "grid"): self._reset(self.grid)
      for pm in list(self._pinned): pm.unmap(self)
      if self._pool: self._pool.shutdown()
      if hasattr(self, "host"): self.host.close()
    finally: self.card.close()

  def _reset(self, rect: Core | CoreRect):
    self.card.write32(rect, fw.SOFT_RESET, fw.RESET_ALL | 0x180BF)

  def _boot(self, core: Core, images: Sequence[bytes], base: int, q: Queue) -> Queue:
    # the DMA core runs BRISC and NCRISC images back to back from `base`; the CP runs one BRISC image
    self.card.write(core, fw.QUEUE_STATE, bytes(fw.QUEUE_STATE_SIZE))   # doorbell and ready flag
    self.card.write(core, base, images[0])
    if len(images) > 1: self.card.write(core, fw.DMA_NCRISC_BASE, images[1])
    self.card.write32(core, 0, jal(base))
    self.card.write32(core, fw.SOFT_RESET, fw.RESET_ALL & ~fw.RESET_BRISC)
    deadline = time.monotonic() + 5.0
    while q.window[fw.QUEUE_READY // 4] != 1:
      if time.monotonic() > deadline: raise TimeoutError(f"core {core} failed to boot")
    return q

  def _boot_workers(self):
    payload = struct.pack("<I", jal(fw.WORKER_FW_BASE)).ljust(fw.WORKER_FW_BASE, b"\0") + fw.worker_image(self.cols, DRAM_BANKS)
    for rect in self.worker_rects: self.card.write(rect, 0, payload)
    for rect in self.worker_rects: self.card.write32(rect, fw.SOFT_RESET, fw.RESET_ALL & ~fw.RESET_BRISC)
    deadline = time.monotonic() + 5.0
    for core in self.workers:
      while self.card.read32(core, fw.WORK_READY) != 1:
        if time.monotonic() > deadline: raise TimeoutError(f"worker {core} failed to boot")


def jal(target: int) -> int:
  """`jal zero, target` at address 0."""
  return (target >> 20 & 1) << 31 | (target >> 1 & 0x3FF) << 21 | (target >> 11 & 1) << 20 | (target >> 12 & 0xFF) << 12 | 0x6F

def _dev(device: Device | int) -> Device: return device if isinstance(device, Device) else Device(device)

def empty(shape: int | Sequence[int], dtype=np.uint8, *, device: Device | int = 0, host: bool = False, bank: int | None = None) -> Buffer:
  """An uninitialized buffer on `device` (a Device or card index)."""
  return Buffer(_dev(device), (shape,) if isinstance(shape, int) else shape, dtype, host, bank)

def zeros(shape: int | Sequence[int], dtype=np.uint8, *, device: Device | int = 0, host: bool = False, bank: int | None = None) -> Buffer:
  b = empty(shape, dtype, device=device, host=host, bank=bank)
  if b.host:
    b.numpy().fill(0)
    return b
  chunk = bytes(min(b.nbytes, 16 << 20))
  for off in range(0, b.nbytes, len(chunk) or 1):
    b.device.copyin(b.addr + off, memoryview(chunk)[:min(len(chunk), b.nbytes - off)])
  return b

def array(x, *, device: Device | int = 0, bank: int | None = None) -> Buffer:
  """Upload a numpy array."""
  x = np.asarray(x)
  return empty(x.shape, x.dtype, device=device, bank=bank).copy_from(x)
