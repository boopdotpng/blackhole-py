from __future__ import annotations
import decimal, statistics, os, mmap, struct, time, glob, contextlib, collections, hashlib
from dataclasses import replace
from tinybh.runtime.hcq import HWQueue, to_name, get_time_ms, ccall, ins, patch, make_program, get_call_kernel_args, layout_args, pack_args
from tinybh.ir.ops import UOp, Ops, UPat, PatternMatcher, KernelInfo, uopfunc
from tinybh.runtime.device import ProfileDeviceEvent, ProfileGraphEvent, Device, BufferStorage, BufferSpec, Buffer, Allocator, Compiled, host_of, HOST_DEVS
from tinybh.dtype import dtypes, AddrSpace
from tinybh.helpers import PMC, perf_counter_us, round_up, getenv, pluralize, unwrap, ceildiv, to_tuple
from tinybh.compiler import rv32
from tinybh.compiler import TTRenderer
from tinybh.runtime.sys import libc
from tinybh.runtime.sys.memory import MMIOInterface, TLSFAllocator
from tinybh.runtime.sys.system import FileIOInterface, filter_visible_devices
from tinybh import hw as fw
from tinybh.hw.program import GRID_ROWS, KERNEL_CTRL, PROG_HDR_BYTES, PROG_SLOT_BYTES, Grid, scalar_dtype
from tinybh.hw import cfg, pmc

# tt-kmd, ioctl.h
RESET_DEVICE, PIN_PAGES, LOCK_CTL, UNPIN_PAGES, ALLOCATE_TLB, CONFIGURE_TLB, SET_POWER_STATE = 6, 7, 8, 10, 11, 13, 15
RESET_PCIE_LINK, RESET_ASIC, RESET_POST = 1, 4, 6 # RESET_DEVICE flags
TLB_SIZE = 2 << 20
CARDS, FW_BANKS = ("p100a", "p150a", "p150b", "p150c"), 8 # the firmware stripes pages over 8 dram banks (fw hw.h DRAM_BANKS)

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
# host copies stream through a fixed pinned stage of STAGE_SLOTS chunks (TTDevice.stage), see tt_stage_copies
STAGE_SLOTS, STAGE_CHUNK = 4, 1 << 20

# no TT step runs for long: one that makes no progress for this long is a hang (TT_TIMEOUT_MS)
TT_TIMEOUT_MS = getenv("TT_TIMEOUT_MS", 30000)
@uopfunc
def tt_submit(cmdbuf:UOp, addr:UOp, ring:UOp, ptrs:UOp, put:UOp) -> UOp: # ptrs is [wptr, rptr], put the host's copy of wptr
  ring, ptrs = (b.replace(arg=replace(b.arg, volatile=True)) for b in (ring, ptrs)) # mmio: each store is a write to the device
  seq = put.index(0).load() + 1
  # wait for a free ring entry
  loop = UOp.range(UOp(Ops.NOOP).after(start:=get_time_ms(seq)), next(UOp.unique_num), dtype=dtypes.void)
  rptr = ptrs.after(seq, loop).index(1).load()
  free = rptr.backedge(loop, (seq.cast(dtypes.uint32) - rptr > RING_DEPTH) & (get_time_ms(rptr) - start < TT_TIMEOUT_MS))
  # a timeout publishes nothing (writes back what was there): the entry isn't free, so the host's wait on the timeline is what fails
  ok = seq.cast(dtypes.uint32) - ptrs.after(free).index(1).load() < RING_DEPTH + 1
  at, ring = (seq % RING_DEPTH).cast(dtypes.int) * RING_ENTRY, ring.after(cmdbuf, free)
  entry = [ring.index(at + i).store(ok.where(w, ring.index(at + i).load()))
           for i, w in enumerate((addr.cast(dtypes.uint32), (addr >> 32).cast(dtypes.uint32), UOp.const(cmdbuf.max_numel(), dtypes.uint32)))]
  seq = ok.where(seq, seq - 1)
  bell = ptrs.after(*entry).index(0).store(seq.cast(dtypes.uint32))
  return put.after(bell).index(0).store(seq).sink()

class TTQueue(HWQueue): # the CP's compute queue and the DMA core's copy queue: packets padded to 64 bytes
  def pkt(self, *words:UOp|int): self.blob += bytes(-self.q(*words) % PKT_SIZE)

  def wait(self, signal:UOp, value:UOp, eq:bool=False): self.pkt(PKT_WAIT, int(eq), signal.getaddr(self.devs), value.cast(dtypes.uint64))
  def signal(self, signal:UOp, value:UOp): self.pkt(PKT_SIGNAL, 0, signal.getaddr(self.devs), value.cast(dtypes.uint64))
  start = True  # HCQ2 brackets each call with two timestamps. Only the first carries a counter destination.
  def timestamp(self, signal:UOp):
    addr = signal.getaddr(self.devs)
    capture = self.start and self.queue.startswith("COMPUTE") and Device.target_for(self.devs[0]).get("profile_slots", 0)
    self.pkt(PKT_TIMESTAMP, 0, addr + UOp.const(8, dtypes.uint64), addr + UOp.const(32, dtypes.uint64) if capture else 0)
    self.start = not self.start

  # The CP caches each program by its content hash and tracks worker residency.
  def exec(self, call:UOp, prg:UOp):
    image, args = prg.src[3].arg, get_call_kernel_args(call, prg, self.devs)
    if not PROG_HDR_BYTES <= len(image) <= PROG_SLOT_BYTES: raise ValueError(f"invalid TT program size {len(image)}")
    if (cores:=struct.unpack_from("<I", image, 24)[0]) > (workers:=Device.target_for(self.devs[0]).get("workers", 0)):
      raise ValueError(f"{prg.src[0].arg.name} is for {cores} cores, {self.devs[0]} has {workers}: size kernels by tinybh.grid().workers")
    if Device.target_for(self.devs[0]).get("profile_slots", 0) and struct.unpack_from("<I", image, 20)[0] > pmc.TABLE - KERNEL_CTRL:
      raise ValueError("TT PMC needs the last 1024 bytes of the control region, reduce the number of handoffs or set PMC=0")
    layout = layout_args([a.ccast(scalar_dtype(a.dtype)) for a in args])
    size = round_up(layout[-1][0] + layout[-1][1].dtype.itemsize, 8) if layout else 8
    if size > ARG_BYTES: raise RuntimeError(f"TT kernargs are {ARG_BYTES} bytes at most, {prg.src[0].arg.name} needs {size}")
    lib = patch(make_program(prg, len(image), self.devs[0]), [], image)
    args_blob = pack_args(layout, size)
    pid = UOp.const(int.from_bytes(hashlib.sha256(image).digest()[:8], "little"), dtypes.uint64)
    if size <= Device.target_for(self.devs[0]).get("inline_args", 0):
      self.pkt(PKT_EXEC, size, lib.getaddr(self.devs), len(image), pid, 0, *args_blob)
    else:
      kernargs = UOp(Ops.LINEAR, src=tuple(args_blob), arg="kernargs")
      self.pkt(PKT_EXEC, 0, lib.getaddr(self.devs), len(image), pid, kernargs.getaddr(self.devs), size)

  def copy(self, dst:UOp, src:UOp, sz:int|UOp):
    for off, nb in ([(0, sz)] if isinstance(sz, UOp) else [(off, min(sz - off, MAX_COPY)) for off in range(0, sz, MAX_COPY)]):
      self.pkt(PKT_COPY, 0, *(a + UOp.const(off, dtypes.uint64) if off else a for a in (dst.getaddr(self.devs), src.getaddr(self.devs))), nb)

  q_rewrite = HWQueue.q_rewrite + PatternMatcher([
    (UPat(Ops.CALL, src=(UPat.native("tt_send"), UPat(name="buf"))), lambda ctx, buf: ctx.link(buf, True)),
    (UPat(Ops.CALL, src=(UPat.native("tt_recv"), UPat(name="buf"))), lambda ctx, buf: ctx.link(buf, False)),
  ])

  def link(self, buf:UOp, send:bool):
    coord = int(Device.target_for(self.devs[0]).get("link"))
    size = buf.max_numel() * buf.dtype.itemsize
    for off in range(0, size, MAX_COPY):
      self.pkt(PKT_LINK, int(send), buf.getaddr(self.devs) + UOp.const(off, dtypes.u64), min(MAX_COPY, size - off), coord)

  def submit(self, cmdbuf:UOp) -> UOp:
    base, off = cmdbuf.buffer_view
    bufs = [UOp.extern((n,), dt, host_of(self.devs[0]), to_name(self.devs[0], name, self.queue))
            for name, n, dt in (("ring", RING_DEPTH * RING_ENTRY, dtypes.uint32), ("ptrs", 2, dtypes.uint32), ("put", 1, dtypes.uint64))]
    return tt_submit(cmdbuf, base.getaddr(self.devs) + off, *bufs)

# **** host copies: tt-kmd maps 16 pinned host ranges at most, so the DMA core can't reach arbitrary host memory. Like a USB GPU
# (support/usb.py), a host copy streams through a fixed pinned stage of STAGE_SLOTS chunks. ctl holds three chunk counters:
# [0] chunks the host is done with (filled for a copy in, emptied for a copy out), [1] chunks the DMA core is done with, [2] the
# next free chunk number. Chunk n uses slot n % STAGE_SLOTS. The counters only grow and start at STAGE_SLOTS, so n + 1 - STAGE_SLOTS
# never underflows. The DMA core waits on [0] and signals [1]; the host feeds the stage after the submit, waiting on [1].

def is_host_buf(b:UOp) -> bool: return b.addrspace is AddrSpace.GLOBAL and all(d.split(":")[0] in HOST_DEVS for d in to_tuple(b.device))
def is_host_copy(c:UOp) -> bool: return c.op is Ops.CALL and c.body.op is Ops.STORE and is_host_buf(c.src[1]) != is_host_buf(c.src[2])

@uopfunc
def tt_stage_wait(ctl:UOp, target:UOp) -> UOp: # until the DMA core is done with chunk target - 1
  ctl = ctl.replace(arg=replace(ctl.arg, volatile=True)) # polled
  loop = UOp.range(UOp(Ops.NOOP).after(start:=get_time_ms(target)), next(UOp.unique_num), dtype=dtypes.void)
  done = ctl.after(target, loop).index(1).load()
  return done.backedge(loop, (done < target) & (get_time_ms(done) - start < TT_TIMEOUT_MS)).sink()

@uopfunc
def tt_stage_feed(stage:UOp, ctl:UOp, host_addr:UOp, nbytes:UOp, at:UOp, cnt:UOp, cin:bool) -> UOp:
  ctl = ctl.replace(arg=replace(ctl.arg, volatile=True))
  i = UOp.placeholder((1,), dtypes.int, addrspace=AddrSpace.REG)
  i = i.after(i.index(0).store(0))
  loop = UOp.range(UOp(Ops.NOOP).after(i), next(UOp.unique_num), dtype=dtypes.void)
  k = i.after(loop).index(0).load()
  n = UOp.const(STAGE_SLOTS, dtypes.u64) + (k + at).cast(dtypes.u64)
  # a copy in reuses the slot once the DMA core is done with the chunk before it, a copy out reads it once the DMA core filled it
  waited = tt_stage_wait(ctl, target:=n + 1 - STAGE_SLOTS if cin else n + 1)
  ok = ctl.after(waited).index(1).load() >= target
  slot = stage.after(ok).index((n % STAGE_SLOTS).cast(dtypes.int) * STAGE_CHUNK)
  mem = host_addr + k.cast(dtypes.u64) * STAGE_CHUNK
  nb = ok.where((nbytes - k.cast(dtypes.u64) * STAGE_CHUNK).minimum(STAGE_CHUNK), UOp.const(0, dtypes.u64))
  copied = ccall(libc.memcpy, *((slot, mem) if cin else (mem, slot)), nb)
  fed = ctl.after(copied).index(0).store(ok.where(n + 1, ctl.after(copied).index(0).load()))
  # a wait that timed out ends the feed: the device is hung, and the host's next sync reports it
  return i.after(fed).index(0).store(k + 1).backedge(loop, (k + 1 < cnt) & ok).sink()

def tt_stage_copies(s:UOp) -> UOp|None:
  call, deps, lin = s.without_after, s.src[1:], s.without_after.body
  if not any(is_host_copy(c) for c in lin.src): return None
  dev, queue = call.src[1].device, call.src[1].arg.name
  stage, ctl = (UOp.extern(shape, dt, dev, to_name(dev, name, queue)) for name, shape, dt in
                (("stage", (STAGE_SLOTS * STAGE_CHUNK,), dtypes.u8), ("stagectl", (4,), dtypes.u64)))
  # Every batch starts and ends with ctl[0:2] == [STAGE_SLOTS, STAGE_SLOTS], so DMA packet chunk numbers are static constants.

  # dma side: per chunk, wait for the host, copy, tell the host
  out:list[UOp] = []
  feeds:list[tuple[bool, UOp, int, int]] = [] # (copy in, host bytes, first chunk, chunks)
  first = 0
  for c in lin.src:
    if not is_host_copy(c):
      out.append(c)
      continue
    dst, src = c.src[1:3]
    cin, nbytes = is_host_buf(src), src.max_numel() * src.dtype.itemsize
    if not nbytes: continue # no chunks, and the feed loop below runs at least once
    host, vram = (src, dst) if cin else (dst, src)
    feeds.append((cin, host, first, cnt:=ceildiv(nbytes, STAGE_CHUNK)))
    full, tail = divmod(nbytes, STAGE_CHUNK) # the full chunks as one loop, then the tail
    runs = [(UOp.range(full, next(UOp.unique_num), dtype=dtypes.int) if full > 1 else UOp.const(0, dtypes.int), STAGE_CHUNK)] if full else []
    for r, nb in runs + ([(UOp.const(full, dtypes.int), tail)] if tail else []):
      if r.op is Ops.RANGE:
        j = r + first
        n = UOp.const(STAGE_SLOTS, dtypes.u64) + j.cast(dtypes.u64)
        slot, at = stage.getaddr(dev) + ((j % STAGE_SLOTS) * STAGE_CHUNK).cast(dtypes.u64), vram.getaddr(dev) + r.cast(dtypes.u64) * STAGE_CHUNK
        wait_v, sig_v = (n + 1 if cin else n + 1 - STAGE_SLOTS), n + 1
      else:
        j_i, n_i = r.val + first, STAGE_SLOTS + r.val + first
        slot = stage.getaddr(dev) + UOp.const((j_i % STAGE_SLOTS) * STAGE_CHUNK, dtypes.u64)
        at = vram.getaddr(dev) + UOp.const(r.val * STAGE_CHUNK, dtypes.u64)
        wait_v, sig_v = UOp.const(n_i + 1 if cin else n_i + 1 - STAGE_SLOTS, dtypes.u64), UOp.const(n_i + 1, dtypes.u64)
      cmds = [ins("wait", ctl[0:1], wait_v), ins("copy", *((at, slot) if cin else (slot, at)), nb), ins("store", ctl[1:2], sig_v)]
      out += [UOp(Ops.LINEAR, src=tuple(cmds)).end(r)] if r.op is Ops.RANGE else cmds
    first += cnt
  s = call.replace(src=(lin.replace(src=tuple(out)), call.src[1])).after(*deps)

  # host side, after the submit: feed the stage in chunk order, drain the last DMA chunks, then reset ctl[0:2]
  done:UOp = s
  for cin, host, at, cnt in feeds:
    nbytes = UOp.const(host.max_numel() * host.dtype.itemsize, dtypes.u64)
    # pass raw host pointer via getaddr so small/emulated host buffers are never scalarized into values by memcpy
    done = tt_stage_feed(stage, ctl.after(done), host.after(done).getaddr(), nbytes, UOp.const(at, dtypes.int),
                         UOp.const(cnt, dtypes.int), cin, name=f"tt_stage_feed_{'in' if cin else 'out'}")
  drained = tt_stage_wait(ctl.after(done), target:=UOp.const(STAGE_SLOTS + first, dtypes.u64))
  ok = ctl.after(drained).index(1).load() >= target
  r0 = ctl.after(ok).index(0).store(ok.where(UOp.const(STAGE_SLOTS, dtypes.u64), ctl.after(ok).index(0).load()))
  return ctl.after(r0).index(1).store(ok.where(UOp.const(STAGE_SLOTS, dtypes.u64), ctl.after(r0).index(1).load()))

Compiled.pm_encode += PatternMatcher([(UPat.sink(arg=KernelInfo("tt_copy_submit")).call(UPat()).after(allow_any_len=True, name="s"), tt_stage_copies),
                                      (UPat.sink(arg=KernelInfo("tt_copy_submit")).call(UPat()).after(allow_any_len=True, name="s"),
                                       lambda s: TTQueue(s).encode()),
                                      (UPat.sink(arg=KernelInfo("tt_compute_submit")).call(UPat()).after(allow_any_len=True, name="s"),
                                       lambda s: TTQueue(s).encode())])

class TTAllocator(Allocator['TTDevice']):

  def __init__(self, dev:TTDevice):
    super().__init__(dev)
    # a dram buffer is whole stripes of a page per bank
    banks = dev.iface.grid.banks
    self.dram = TLSFAllocator(banks * DRAM_BANK_SIZE, base=DRAM, block_size=banks * DRAM_PAGE)
    # tt-kmd maps 16 pinned ranges of host memory at most, so the small host buffers share one
    self.arenas:dict[TLSFAllocator,BufferStorage] = {}
    self.deferred:collections.deque[tuple[int,BufferStorage]] = collections.deque()

  def _reap(self):
    while self.deferred and self.deferred[0][0] <= self.dev.timeline.host.view(fmt="Q")[0]:
      _, storage = self.deferred.popleft()
      heap = storage.meta
      heap.free(storage.buf)
      if heap in self.arenas and len(heap.blocks) == 1: self.dev.iface.free_host(*self.arenas.pop(heap).meta)

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    self._reap()
    if options.external_ptr is not None: return BufferStorage(options.external_ptr)
    try: return self._alloc_now(size, options)
    except MemoryError:
      if not self.deferred: raise
      # freed storage comes back once the timeline passes the launches that used it: wait for them, then retry
      self.dev.synchronize()
      self._reap()
      return self._alloc_now(size, options)

  def _alloc_now(self, size:int, options:BufferSpec) -> BufferStorage:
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

  def _map(self, buf:Buffer) -> BufferStorage:
    if (host:=buf.get_storage().host) is None or host.addr % mmap.PAGESIZE: raise RuntimeError(f"{buf.device} memory is not page aligned host memory")
    region = (host.addr, round_up(buf.nbytes, mmap.PAGESIZE))
    return BufferStorage(self.dev.iface.pin(*region), region)
  def _unmap(self, mapping:BufferStorage): self.dev.iface.unpin(*mapping.meta)
  def _offset(self, buf:int, size:int, offset:int) -> int: return buf + offset

def until(what:str, fn, timeout:float=30.0):
  st = time.perf_counter()
  while not (ret:=fn()):
    if time.perf_counter() - st > timeout: raise RuntimeError(f"timed out waiting for {what}")
  return ret

class KMDIface:
  def __init__(self, dev, dev_id):
    cards = filter_visible_devices(sorted(int(x) for x in FileIOInterface("/dev/tenstorrent").listdir() if x.isdigit()), "TT")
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
    if self.grid.banks != FW_BANKS: raise RuntimeError(f"this {card} has {self.grid.banks} DRAM banks, the firmware only stripes over {FW_BANKS}")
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
  renderers = [TTRenderer]
  ifaces = [KMDIface]
  wait_timeout_ms = float(TT_TIMEOUT_MS)
  timestamp_divider = 1350.0  # Blackhole wall-clock ticks per microsecond

  def __init__(self, device:str=""):
    self.iface = self._select_iface(device)
    props = {"cols": (grid:=self.iface.grid).cols, "banks": grid.banks, "workers": grid.workers, "rows": GRID_ROWS}
    props["inline_args"] = self.iface.read32(self.iface.cp, CP_INLINE_ARGS)
    self.pmc_names:tuple[str, ...] = ()
    if PMC:
      if self.iface.read32(self.iface.cp, CP_PMC_ABI) != (1<<16 | pmc.MAX_BYTES):
        raise RuntimeError("PMC needs newer firmware: run make")
      self.pmc_names = pmc.configure(self.iface)
      props["profile_slots"] = pmc.row_bytes(self.pmc_names) * len(self.iface.workers) // 16
    super().__init__(device, TTAllocator(self), None, arch=self.iface.card, props=props)
    # a queue is a ring and its pointers in its core's L1, with the host's copy of the write pointer
    self.puts = []
    for queue, core, ring in (("COPY:0", self.iface.dma, DMA_RING), ("COMPUTE:0", self.iface.cp, CP_RING)):
      l1 = self.iface.window(core)[1]
      Compiled.link_bufs |= {to_name(device, name, queue): Buffer(host_of(self.device), n, options=BufferSpec(external_ptr=l1.addr + off),
                                                                  preallocate=True)
                             for name, off, n in (("ring", ring, RING_DEPTH * RING_ENTRY * 4), ("ptrs", WPTR, 8))}
      Compiled.link_bufs[to_name(device, "put", queue)] = put = Buffer(host_of(self.device), 8, initial_value=bytes(8))
      self.puts.append(put.host.view(fmt='Q'))
    # the host copy stage and its chunk counters, in pinned memory both the host and the DMA core reach
    self.stage, self.stagectl = (Buffer(device, n, options=BufferSpec(host=True), allocator=self.allocator, preallocate=True)
                                 for n in (STAGE_SLOTS * STAGE_CHUNK, 32))
    Compiled.link_bufs |= {to_name(device, "stage", "COPY:0"): self.stage, to_name(device, "stagectl", "COPY:0"): self.stagectl}
    self.reset_stage()
    if (ch:=getenv("TT_LINK", -1)) != -1 and device in ("TT", "TT:1"):
      if not 0 <= ch < len(ETH_X): raise ValueError(f"invalid TT_LINK channel {ch}")
      self.props["link"] = 64 + ETH_X[ch]
      if (peer:=Device._opened_devices.get("TT:1" if device == "TT" else "TT")) is not None:
        self.connect(peer, ch)
        self.peer, peer.peer = peer, self

  def connect(self, peer:TTDevice, ch:int):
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
    Compiled.profile_events.append(ProfileDeviceEvent(self.device, statistics.median(samples), Device.target_for(self.device)))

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

  def reset_stage(self): self.stagectl.host[0:24] = struct.pack("<3Q", *[STAGE_SLOTS] * 3)

  def on_device_hang(self):
    msg = f"{self.device} hang detected: a queue did not finish in {self.wait_timeout_ms:.0f} ms"
    try:
      # DMA and ERISC sequence numbers form one session across both cards.
      # Park both ERISCs before any outstanding DRAM allocation can be reused.
      devices = (self, self.peer) if self.peer is not None else (self,)
      for dev in devices: dev.iface.stop_link()
      for dev in devices:
        dev.iface.boot()
        if dev.pmc_names: pmc.configure(dev.iface)
        for put in dev.puts: put[0] = 0
        dev.reset_stage()
      if self.peer is not None: self.connect(self.peer, getenv("TT_LINK", -1))
      for tl in (x.timeline.host.view(fmt='Q') for x in (*devices, Device[host_of(self.device)])): tl[0] = tl[1]
    except Exception as e: msg += f"\nrecovery failed: {e!r}"
    raise RuntimeError(msg)
