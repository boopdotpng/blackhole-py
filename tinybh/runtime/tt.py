from __future__ import annotations
import decimal, statistics, os, mmap, struct, time, glob, contextlib, collections
from dataclasses import replace
from tinybh.runtime.device import ProfileDeviceEvent, ProfileGraphEvent, Device, BufferStorage, BufferSpec, Buffer, Allocator, Compiled
from tinybh.helpers import PMC, TT_LINK, perf_counter_us, round_up, getenv, pluralize, unwrap
from tinybh.compiler import rv32
from tinybh.runtime.sys.memory import MMIOInterface, TLSFAllocator
from tinybh.runtime.sys.system import FileIOInterface, visible_cards
from tinybh import hw as fw
from tinybh.hw.program import DATA_BASE, GRID_ROWS, L1_END, Grid, L1Overflow
from tinybh.hw import cfg, pmc

# tt-kmd, ioctl.h
RESET_DEVICE, PIN_PAGES, LOCK_CTL, UNPIN_PAGES, ALLOCATE_TLB, CONFIGURE_TLB, SET_POWER_STATE = 6, 7, 8, 10, 11, 13, 15
RESET_PCIE_LINK, RESET_ASIC, RESET_POST = 1, 4, 6 # RESET_DEVICE flags
TLB_SIZE = 2 << 20
CARDS, FW_BANKS = ("p100a", "p150a", "p150b", "p150c"), (7, 8) # firmware stripes over 7 (p100a) or 8 (p150) dram banks

# a core is (x, y) in translated NoC coordinates, a rect of them (x0, y0, x1, y1)
ARC, ARC_BOOT_STATUS, TELEMETRY_DATA, TELEMETRY_PTR, TAG_HEARTBEAT = (8, 0), 0x80030408, 0x80030430, 0x80030434, 32
TAG_TENSIX_COLS, TAG_GDDR_BANKS = 34, 36 # masks of what harvesting left enabled
TAG_GDDR_MRISC_NOC2AXI_PORT, MRISC_PORTS = 72, 0x2 # per GDDR instance (a nibble each), the noc2axi port MRISC runs on
SOFT_RESET, RESET_ALL, RESET_BRISC, RESET_HOLD = 0xffb121b0, 0x47800, 1 << 11, 0x180bf
# worker L1 (fw hw.h): the NoC library at LIB_BASE, the firmware from WORKER_FW_BASE behind a jump at 0, the grid the host tells it, the boot word
GRID_X, NUM_WORKERS, CP_NOC, WORK_READY, LIB_BASE, WORKER_FW_BASE, ARG_BYTES = 0x20, 0x28, 0x2c, 0x34, 0x200, 0x3a00, 0x1c0
# a queue core's L1: the state block the host zeroes (doorbell WPTR, RPTR after it, READY), the firmware, the ring. The CP runs
# the compute queue on (right, 10), the DMA core the copy queue on (right, 11)
STATE, STATE_SIZE, WPTR, READY, QUEUE_FW_BASE, DMA_NCRISC_BASE, DMA_RING, CP_RING = 0x80, 0x100, 0x80, 0xa0, 0x200, 0x4000, 0x9000, 0x5000
CP_INLINE_ARGS, CP_PMC_ABI = 0xa4, 0xa8 # inline EXEC capacity, PMC ABI version << 16 | largest PMC row, zero on older firmware
RING_DEPTH, RING_ENTRY = 64, 8 # in dwords: the address of a cmdbuf, its bytes
PKT_SIZE, PKT_EXEC, PKT_WAIT, PKT_SIGNAL, PKT_TIMESTAMP, PKT_COPY = 64, 1, 3, 4, 5, 7
PKT_LINK, DMA_LINK_ABI = 8, 0xac
# NoC0 x of Ethernet channel n, y=1. ERISC0 runs vendor firmware.
ETH_X = (1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10)
ERISC_PC, ERISC_RESET, ERISC_CODE, LINK_BOX = 0xffb14008, 1 << 12, 0x20000, 0x2c000
SET_NOC_CLEANUP = 14
MAX_COPY = 1 << 30
# logical worker (x, y) to its translated NoC coords: NoC x 8 and 9 aren't Tensix
def tile(x:int, y:int) -> tuple[int, int]: return x + (1 if x < 7 else 3), y + 2

# dram is one address space of pages striped over the banks: bit 63, log2 of the page size from bit 56, the offset
DRAM, DRAM_PAGE, DRAM_BANK_SIZE = 1 << 63 | 12 << 56, 4096, 0xff000000
ARENA = 32 << 20 # of pinned host memory
# host copies stream through a fixed pinned stage of STAGE_SLOTS chunks (TTDevice.stage), see Packets.feed
STAGE_SLOTS, STAGE_CHUNK = 4, 1 << 20

# no TT step runs for long: one that makes no progress for this long is a hang (TT_TIMEOUT_MS)
TT_TIMEOUT_MS = getenv("TT_TIMEOUT_MS", 30000)

class TTQueue:
  """One firmware ring in uncached L1. Publish the doorbell after all three descriptor words."""
  def __init__(self, dev:TTDevice, core:tuple[int,int], offset:int):
    self.dev, self.put = dev, 0
    l1 = dev.iface.window(core)[1]
    self.ring = l1.view(offset, RING_DEPTH * RING_ENTRY * 4, fmt="I").mv
    self.ptrs = l1.view(WPTR, 8, fmt="I").mv

  def submit(self, buf:Buffer):
    seq = (self.put + 1) & 0xffffffff
    if (seq - self.ptrs[1]) & 0xffffffff > RING_DEPTH:
      start = time.perf_counter()
      while (seq - self.ptrs[1]) & 0xffffffff > RING_DEPTH:
        if time.perf_counter()-start > TT_TIMEOUT_MS/1000: self.dev.on_device_hang()
    at, addr = seq % RING_DEPTH * RING_ENTRY, buf._buf
    self.ring[at], self.ring[at+1], self.ring[at+2] = addr & 0xffffffff, addr >> 32, buf.nbytes
    self.ptrs[0] = self.put = seq

class TTAllocator(Allocator['TTDevice']):

  def __init__(self, dev:TTDevice):
    super().__init__(dev)
    # a dram buffer is whole stripes of a page per bank
    banks = dev.iface.grid.banks
    self.dram = TLSFAllocator(banks * DRAM_BANK_SIZE, base=DRAM, block_size=banks * DRAM_PAGE)
    # persistent per-core L1 tensors grow downward from L1_END so kernel-local scratch can grow up from DATA_BASE
    self.l1 = TLSFAllocator(L1_END - DATA_BASE, base=0, block_size=64)
    self.l1_allocs:dict[int, tuple[int, int]] = {}
    # tt-kmd maps 16 pinned ranges of host memory at most, so the small host buffers share one
    self.arenas:dict[TLSFAllocator,BufferStorage] = {}
    self.deferred:collections.deque[tuple[int,BufferStorage]] = collections.deque()

  @property
  def l1_floor(self) -> int: return min(self.l1_allocs, default=L1_END)

  def check_l1(self, l1_end:int, name:str):
    if l1_end <= self.l1_floor: return
    self._reap()
    if l1_end > self.l1_floor and self.deferred:
      self.dev.synchronize()
      self._reap()
    if l1_end > self.l1_floor and self.dev._l1_scratch is not None and not self.dev._l1_scratch_pinned:
      self.dev.release_l1_scratch()
      self.dev.synchronize()
      self._reap()
    if l1_end > self.l1_floor:
      raise L1Overflow(f"TT L1: {name} scratch ends at {l1_end:#x}, overlapping persistent L1 tensors down to {self.l1_floor:#x} "
                       f"({(L1_END - self.l1_floor)/1024:.1f} KiB resident)")

  def _reap(self):
    while self.deferred and self.deferred[0][0] <= self.dev.timeline.host.view(fmt="Q")[0]:
      _, storage = self.deferred.popleft()
      heap = storage.meta
      if heap is self.l1:
        off, _ = self.l1_allocs.pop(storage.buf)
        heap.free(off)
      else:
        heap.free(storage.buf)
        if heap in self.arenas and len(heap.blocks) == 1: self.dev.iface.free_host(*self.arenas.pop(heap).meta)

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    self._reap()
    if options.external_ptr is not None: return BufferStorage(options.external_ptr)
    try: return self._alloc_now(size, options)
    except MemoryError:
      if options.l1 and self.dev._l1_scratch is not None and not self.dev._l1_scratch_pinned:
        self.dev.release_l1_scratch()
      if not self.deferred: raise
      # freed storage comes back once the timeline passes the launches that used it: wait for them, then retry
      self.dev.synchronize()
      self._reap()
      return self._alloc_now(size, options)

  def _alloc_now(self, size:int, options:BufferSpec) -> BufferStorage:
    if options.l1:
      aligned = round_up(size, 64)
      off = self.l1.alloc(aligned)
      addr = L1_END - off - aligned
      self.l1_allocs[addr] = (off, aligned)
      return BufferStorage(addr, self.l1)
    if not (options.host or options.cpu_access): return BufferStorage(self.dram.alloc(round_up(size, self.dram.block_size)), self.dram)
    # Grow the pinned heap geometrically, so even large sets of live transfers share a few iATU ranges.
    for heap in self.arenas:
      try:
        addr = heap.alloc(round_up(size, 64))
        break
      except MemoryError: pass
    else:
      capacity = max(ARENA, 1 << (size - 1).bit_length(), sum(h.size for h in self.arenas))
      try: arena = self.dev.iface.alloc_host(capacity)
      except OSError as e: raise MemoryError(f"can't pin {capacity} bytes of host memory for {self.dev.device}: {e}") from e
      self.arenas[heap:=TLSFAllocator(capacity, base=arena.buf, block_size=64)] = arena
      addr = heap.alloc(round_up(size, 64))
    return BufferStorage(addr, heap, unwrap(self.arenas[heap].host).view(addr - heap.base, size))

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.deferred.append((self.dev.timeline.host.view(fmt="Q")[1], storage))
    self._reap()

def until(what:str, fn, timeout:float=30.0):
  st = time.perf_counter()
  while not (ret:=fn()):
    if time.perf_counter() - st > timeout: raise RuntimeError(f"timed out waiting for {what}")
  return ret

class KMDIface:
  def __init__(self, dev, dev_id):
    cards = visible_cards()
    if dev_id >= (count:=len(cards)): raise RuntimeError(f"TT:{dev_id} does not exist ({pluralize('device', count)} available)")
    node = self.reset(cards[dev_id], dev_id) if (reset:=getenv("TT_RESET", 0) == 1) else cards[dev_id]
    self.fd = FileIOInterface(f"/dev/tenstorrent/{node}", os.O_RDWR | os.O_CLOEXEC | os.O_APPEND) # O_APPEND: we set the power state
    if not self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 0, 20, 0)[-1]: raise RuntimeError(f"TT:{dev_id} is in use by another process") # chip in use
    (self.tlb, self.win), self.target = self.window(), None
    if reset:
      until(f"TT:{dev_id}'s ARC to boot", lambda: self.read32(ARC, ARC_BOOT_STATUS) & 1)
      until(f"TT:{dev_id}'s ARC telemetry", lambda: self.telemetry(TAG_HEARTBEAT))
    sysfs = f"/sys/class/tenstorrent/tenstorrent!{node}"
    if not FileIOInterface.exists(iommu:=f"{sysfs}/device/iommu_group/type") or not FileIOInterface(iommu).read().startswith("DMA"):
      raise RuntimeError("TT pins host memory through the IOMMU, enable it")
    if (card:=FileIOInterface(f"{sysfs}/tt_card_type").read().strip()) not in CARDS: raise RuntimeError(f"unsupported TT card {card}")
    self.card = card
    self.set_power(True)
    self.grid = Grid((self.telemetry(TAG_TENSIX_COLS) & 0x3fff).bit_count(), (self.telemetry(TAG_GDDR_BANKS) & 0xff).bit_count())
    if self.grid.banks not in FW_BANKS: raise RuntimeError(f"this {card} has {self.grid.banks} DRAM banks, firmware supports {FW_BANKS}")
    # the firmware's per-NoC DRAM endpoints (noc.c, SYS-1419) assume CMFW's pre-relocation MRISC ports. Old CMFW lacks the tag
    try: mrisc = self.telemetry(TAG_GDDR_MRISC_NOC2AXI_PORT)
    except RuntimeError: mrisc = MRISC_PORTS
    if mrisc != MRISC_PORTS: raise RuntimeError(f"CMFW reports MRISC DRAM ports {mrisc:#x}, the firmware's DRAM endpoints assume {MRISC_PORTS:#x}")
    # The last two tiles are the CP and the DMA core.
    *self.workers, self.cp, self.dma = [tile(x, y) for x in range(self.grid.cols) for y in range(GRID_ROWS)]
    x0, y0 = self.workers[0]
    self.all_tiles = (x0, y0, *self.dma)
    self.rects = [(x0, y0, tile(self.grid.cols - 2, 0)[0], self.dma[1]), (self.dma[0], y0, *self.workers[-1])]
    # a window per worker rect, each written to all of its workers at once: the launch path
    self.bcast = [self.window(r)[1] for r in self.rects]
    self.boot()

  def reset(self, node:int, dev_id:int) -> int:
    """TT_RESET=1: a PCIe secondary bus reset and an ASIC reset, like tt-smi -r. The card comes back on the same PCI address, maybe as
    another node. A card left in reset can't be locked, so this only refuses a card another process holds."""
    bdf = FileIOInterface.readlink(f"/sys/class/tenstorrent/tenstorrent!{node}/device").rsplit("/", 1)[-1]
    self.fd = FileIOInterface(f"/dev/tenstorrent/{node}", os.O_RDWR | os.O_CLOEXEC)
    with contextlib.suppress(OSError):
      if self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 2, 20, 0)[-1] & 2: raise RuntimeError(f"TT:{dev_id} is in use by another process, can't reset it")
    for flag in (RESET_PCIE_LINK, RESET_ASIC): self.ioctl(RESET_DEVICE, "IIII", 8, flag, 0, 0)
    def find() -> str|None:
      nodes = [p.rsplit("!", 1)[1] for p in glob.glob(f"/sys/bus/pci/devices/{bdf}/tenstorrent/tenstorrent!*")]
      return next((n for n in nodes if FileIOInterface.exists(f"/dev/tenstorrent/{n}")), None)
    time.sleep(2)
    self.fd = FileIOInterface(f"/dev/tenstorrent/{(node:=int(until(f'TT:{dev_id} to come back after its reset', find)))}", os.O_RDWR | os.O_CLOEXEC)
    # the kmd sets bit 6 of PCI config byte 4 before the reset, the reset clears it
    until(f"TT:{dev_id}'s reset to finish", lambda: not FileIOInterface(f"/sys/bus/pci/devices/{bdf}/config").read(5, binary=True)[4] & 0x40)
    self.ioctl(RESET_DEVICE, "IIII", 8, RESET_POST, 0, 0)
    return node

  def ioctl(self, nr:int, fmt:str, *args:int) -> tuple[int, ...]:
    self.fd.ioctl(0xfa00 | nr, data:=bytearray(struct.pack("<" + fmt, *args)))
    return struct.unpack("<" + fmt, data)
  def set_power(self, on:bool): self.ioctl(SET_POWER_STATE, "IIBBH28x", 40, 0, 0, 15, 7 if on else 0)
  def pin(self, va:int, size:int) -> int: return self.ioctl(PIN_PAGES, "IIQQQQ", 16, 2, va, size, 0, 0)[-1] # as noc dma, the noc address
  def unpin(self, va:int, size:int): self.ioctl(UNPIN_PAGES, "QQQ", va, size, 0)

  def alloc_host(self, size:int) -> BufferStorage:
    va = FileIOInterface.anon_mmap(0, size:=round_up(size, mmap.PAGESIZE), mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, 0)
    return BufferStorage(self.pin(va, size), (va, size), MMIOInterface(va, size))
  def free_host(self, va:int, size:int):
    self.unpin(va, size)
    FileIOInterface.munmap(va, size)

  # a tlb window is 2MB of a core's address space, or written to every core of a rect (uncached: writes arrive in order)

  def window(self, core:tuple[int, ...]|None=None) -> tuple[int, MMIOInterface]:
    _, _, tlb, _, offset, _, _ = self.ioctl(ALLOCATE_TLB, "QQIIQQQ", TLB_SIZE, 0, 0, 0, 0, 0, 0)
    if core is not None: self.configure(tlb, core, 0)
    return tlb, MMIOInterface(self.fd.mmap(0, TLB_SIZE, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, offset), TLB_SIZE)
  def configure(self, tlb:int, core:tuple[int, ...], addr:int):
    x0, y0, x1, y1 = core * (4 // len(core))
    self.ioctl(CONFIGURE_TLB, "IIQ4HBBB21x", tlb, 0, addr, x1, y1, x0, y0, 0, len(core) == 4, 1)

  def at(self, core:tuple[int, ...], addr:int, fmt='B') -> MMIOInterface: # the scratch window, from addr
    if self.target != (target:=(core, addr & -TLB_SIZE)): self.configure(self.tlb, *target)
    self.target = target
    return self.win.view(addr % TLB_SIZE, fmt=fmt)
  def read32(self, core:tuple[int, ...], addr:int) -> int: return self.at(core, addr, 'I')[0]
  def write32(self, core:tuple[int, ...], addr:int, val:int): self.at(core, addr, 'I')[0] = val

  def telemetry(self, tag:int) -> int:
    table, data = self.read32(ARC, TELEMETRY_PTR), self.read32(ARC, TELEMETRY_DATA)
    for entry in (self.read32(ARC, table + 8 + 4 * i) for i in range(self.read32(ARC, table + 4))):
      if entry & 0xffff == tag: return self.read32(ARC, data + 4 * (entry >> 16))
    raise RuntimeError(f"the ARC has no telemetry tag {tag}")

  def boot(self):
    self.write32(self.all_tiles, SOFT_RESET, RESET_ALL | RESET_HOLD) # every risc held
    # the queue cores run their images behind a jump at 0: the DMA core's BRISC and NCRISC, the CP's BRISC
    for core, images in ((self.dma, zip((QUEUE_FW_BASE, DMA_NCRISC_BASE), fw.dma_images())), (self.cp, [(QUEUE_FW_BASE, fw.cp_image())])):
      self.at(core, STATE)[:STATE_SIZE] = bytes(STATE_SIZE)
      self.write32(core, cfg.DRAM_BANKS_ADDR, self.grid.banks)
      for base, image in images: self.at(core, base)[:len(image)] = image
      self.write32(core, 0, rv32.jal(imm=QUEUE_FW_BASE))
      self.write32(core, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
      self.wait_for(core, READY)
    self.boot_workers()

  def boot_workers(self):
    """Install resident firmware at boot or after a hang."""
    for r in self.rects: self.write32(r, SOFT_RESET, RESET_ALL | RESET_HOLD)
    low = bytearray(LIB_BASE)
    struct.pack_into("<I", low, 0, rv32.jal(imm=WORKER_FW_BASE))
    struct.pack_into("<3I", low, GRID_X, self.grid.cols, 0, len(self.workers))
    struct.pack_into("<I", low, CP_NOC, self.cp[1] << 6 | self.cp[0])
    struct.pack_into("<I", low, cfg.DRAM_BANKS_ADDR, self.grid.banks)
    blob = bytes(low) + fw.lib_image().ljust(WORKER_FW_BASE - LIB_BASE, b"\0") + fw.worker_image()
    for w in self.bcast: w.mv[:len(blob)] = blob
    for r in self.rects: self.write32(r, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
    for worker in self.workers: self.wait_for(worker, WORK_READY)

  def wait_for(self, core:tuple[int, int], addr:int): until(f"TT core {core} to boot", lambda: self.read32(core, addr) == 1, 5.0)

  erisc:tuple[tuple[int, int], int]|None = None

  def start_link(self, core:tuple[int, int]):
    held = self.read32(core, SOFT_RESET)
    if held & RESET_BRISC or not held & ERISC_RESET: raise RuntimeError(f"cannot take ownership of ERISC1 on {core} ({held:#x})")
    if self.read32(self.dma, DMA_LINK_ABI) != 1: raise RuntimeError("TT-link needs matching DMA firmware: run make")
    image = fw.load_fw("erisc.bin")
    if not 0 < len(image) <= 0x8000: raise ValueError("invalid ERISC image size")
    self.at(core, LINK_BOX)[:0x2000] = bytes(0x2000)
    self.write32(core, LINK_BOX + 8, self.grid.banks)
    self.at(core, ERISC_CODE)[:len(image)] = image
    if self.at(core, ERISC_CODE)[:len(image)] != image: raise RuntimeError("ERISC image readback mismatch")
    self.write32(core, ERISC_PC, ERISC_CODE)
    # KMD parks ERISC1 even if the process is killed.
    self.ioctl(SET_NOC_CLEANUP, "IIBBBBIQQ", 32, 0, 1, *core, 0, 0, SOFT_RESET, held)
    self.erisc = core, held
    self.write32(core, SOFT_RESET, held & ~ERISC_RESET)
    self.wait_for(core, LINK_BOX)
    if self.read32(core, LINK_BOX + 4) != 1: raise RuntimeError("TT-link needs matching ERISC firmware: run make")
    for rect in self.rects: self.write32(rect, cfg.LINK_NOC, 1 << 30 | core[1] << 6 | core[0])

  def stop_link(self):
    if self.erisc is None: return
    core, held = self.erisc
    self.write32(core, SOFT_RESET, held)
    self.ioctl(SET_NOC_CLEANUP, "IIBBBBIQQ", 32, 0, 0, 0, 0, 0, 0, 0, 0)
    self.erisc = None

  def device_fini(self):
    self.stop_link()
    self.write32(self.all_tiles, SOFT_RESET, RESET_ALL | RESET_HOLD)
    self.set_power(False)

class TTDevice(Compiled):
  peer:TTDevice|None = None
  link:int = 0
  wait_timeout_ms = float(TT_TIMEOUT_MS)
  timestamp_divider = 1350.0  # Blackhole wall-clock ticks per microsecond

  def __init__(self, device:str="TT"):
    self.iface = KMDIface(self, int(device.partition(":")[2] or 0))
    self.inline_args = self.iface.read32(self.iface.cp, CP_INLINE_ARGS)
    self.profile_slots = 0
    self.pmc_names:tuple[str, ...] = ()
    if PMC:
      if self.iface.read32(self.iface.cp, CP_PMC_ABI) != (1<<16 | pmc.MAX_BYTES):
        raise RuntimeError("PMC needs newer firmware: run make")
      self.pmc_names = pmc.configure(self.iface)
      self.profile_slots = pmc.row_bytes(self.pmc_names) * len(self.iface.workers) // 16
    super().__init__(device, TTAllocator(self))
    self.compute = TTQueue(self, self.iface.cp, CP_RING)
    self.copy = TTQueue(self, self.iface.dma, DMA_RING)
    # the host copy stage and its chunk counters, in pinned memory both the host and the DMA core reach
    self.stage, self.stagectl = (Buffer(device, n, options=BufferSpec(host=True), allocator=self.allocator, preallocate=True)
                                 for n in (STAGE_SLOTS * STAGE_CHUNK, 32))
    self._l1_scratch, self._l1_scratch_pinned = None, False
    self.reset_stage()
    if (ch:=TT_LINK.value) != -1 and device in ("TT", "TT:1"):
      if not 0 <= ch < len(ETH_X): raise ValueError(f"invalid TT_LINK channel {ch}")
      self.link = 64 + ETH_X[ch]
      if (peer:=Device._opened_devices.get("TT:1" if device == "TT" else "TT")) is not None:
        self.connect(peer, ch)
        self.peer, peer.peer = peer, self

  def connect(self, peer:TTDevice, ch:int):
    for dev in (self, peer):
      if not (dev.iface.telemetry(35) & (1 << ch)): raise RuntimeError(f"TT-link channel {ch} is harvested on {dev.device}")
    core, pair = (ETH_X[ch], 1), (self.iface, peer.iface)
    # Vendor boot_results_t: port_status, rx_link_up, local_info and remote_info.
    # Match the physical channel and board IDs in both directions.
    for a,b in (pair, pair[::-1]):
      if a.read32(core, 0x7cc04) != 1 or a.read32(core, 0x7ce04) != 1:
        raise RuntimeError(f"TT-link channel {ch} is down")
      if a.at(core, 0x7cfe0, 'I')[:3] != b.at(core, 0x7cfc0, 'I')[:3]:
        raise RuntimeError(f"TT-link channel {ch} does not connect TT and TT:1")
    try:
      for iface in pair: iface.start_link(core)
    except BaseException:
      for iface in pair: iface.stop_link()
      raise

  def finalize(self):
    # The sender can retire while ERISC is still forwarding its last slots.
    if self.peer is not None and self.peer.iface.erisc:
      with contextlib.suppress(RuntimeError): self.peer.synchronize()
    super().finalize()

  def _at_profile_finalize(self):
    # Sample the same wall clock as PKT_TIMESTAMP. No synthetic calibration kernel is needed.
    samples:list[decimal.Decimal] = []
    clock = self.iface.at(self.iface.cp, 0xffb121f0, 'I')
    while len(samples) < 9:
      hi, start = clock[1], perf_counter_us()
      low = clock[0]
      end = perf_counter_us()
      if hi == clock[1]: samples.append((start+end)/2 - decimal.Decimal(hi<<32 | low)/decimal.Decimal(self.timestamp_divider))
    Compiled.profile_events.append(ProfileDeviceEvent(self.device, statistics.median(samples), self.iface.card))

  def collect_prof(self):
    if not self.pmc_names: return super().collect_prof()
    # Only the two timestamps are clock ticks. Keep the following per-worker rows packed.
    for (buf,_),e in self.prof_ents.items():
      q = buf.host.view(fmt='Q')
      ticks = [decimal.Decimal(q[i])/decimal.Decimal(self.timestamp_divider) for i in (e.st_id, e.en_id)]
      Compiled.profile_events.append(ProfileGraphEvent([replace(e, st_id=0, en_id=1)], ticks))
      if e.profile_key is None: continue
      off, stride = (e.en_id + 1)*8, pmc.row_bytes(self.pmc_names)
      active = struct.unpack("<I", buf.host[off+stride-4:off+stride])[0]
      if not 1 <= active <= len(self.iface.workers): raise RuntimeError(f"TT PMC invalid active worker count {active}")
      rows = bytes(buf.host[off:off + active*stride])
      if any(struct.unpack_from("<I", rows, i-4)[0] != active for i in range(stride, len(rows)+1, stride)):
        raise RuntimeError(f"TT PMC incomplete counter sample for {e.name}")
      Compiled.profile_events.append(pmc.ProfileTTCounters(self.device, str(e.name), e.profile_key, self.pmc_names, rows))
    self.prof_ents.clear()

  def l1_scratch(self, size:int):
    """Shared transient L1 scratch arena reused across serialized TinyJit replays on this device."""
    from tinybh.ir.ops import UOp
    from tinybh.dtype import AddrSpace, dtypes
    if self._l1_scratch is None or self._l1_scratch.buffer.nbytes < size:
      if self._l1_scratch is not None:
        self._l1_scratch = None
        if self.allocator.deferred:
          self.synchronize()
          self.allocator._reap()
      buf = UOp.new_buffer(self.device, round_up(size, 64), dtypes.int8, addrspace=AddrSpace.LOCAL)
      buf.buffer.ensure_allocated()
      self._l1_scratch = buf
    return self._l1_scratch

  def release_l1_scratch(self):
    if not self._l1_scratch_pinned: self._l1_scratch = None

  def reset_stage(self): self.stagectl.host[0:24] = struct.pack("<3Q", *[STAGE_SLOTS] * 3)

  def on_device_hang(self):
    from tinybh.hw.debug import collect_hang_report
    msg = f"{self.device} hang detected: a queue did not finish in {self.wait_timeout_ms:.0f} ms"
    devices = (self, self.peer) if self.peer is not None else (self,)
    for dev in devices:
      try: msg += f"\n{dev.device}: {collect_hang_report(dev.iface)}"
      except Exception as e: msg += f"\n{dev.device} hang snapshot failed: {e!r}"
    try:
      # DMA and ERISC sequence numbers form one session across both cards.
      # Park both ERISCs before any outstanding DRAM allocation can be reused.
      for dev in devices: dev.iface.stop_link()
      for dev in devices:
        dev.iface.boot()
        if dev.pmc_names: pmc.configure(dev.iface)
        dev.copy.put = dev.compute.put = 0
        dev.reset_stage()
      if self.peer is not None: self.connect(self.peer, TT_LINK.value)
      for tl in (x.timeline.host.view(fmt='Q') for x in devices): tl[0] = tl[1]
    except Exception as e: msg += f"\nrecovery failed: {e!r}"
    raise RuntimeError(msg)
