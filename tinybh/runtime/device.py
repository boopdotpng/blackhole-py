from __future__ import annotations
from dataclasses import dataclass, replace
from collections import defaultdict
from typing import Any, Generic, TypeVar, TYPE_CHECKING
import functools, itertools, os, contextlib, atexit, pickle, decimal, time
from tinybh.helpers import mv_address, LRU, DEBUG, GlobalCounters, VIZ, PMC, profiling, temp
from tinybh.helpers import ALLOW_DEVICE_USAGE, MAX_BUFFER_SIZE, cpu_events, ProfileEvent, ProfilePointEvent, suppress_finalizing
from tinybh.helpers import size_to_str, unwrap, is_numpy_ndarray, canonicalize_device_name
from tinybh.dtype import dtypes
from tinybh.runtime.sys.memory import MMIOInterface
from tinybh.runtime.sys.system import visible_cards
if TYPE_CHECKING: from tinybh.runtime.tt import TTDevice

class _Device:
  DEFAULT = "TT"
  def __init__(self): self._opened_devices:dict[str, TTDevice] = {}
  def available(self) -> bool: return bool(visible_cards())
  def __getitem__(self, device:str) -> TTDevice:
    from tinybh.runtime.tt import TTDevice
    name = canonicalize_device_name(device)
    if name == "HOST": raise ValueError("HOST is storage only")
    if not ALLOW_DEVICE_USAGE: raise RuntimeError(f"usage of device {name} disallowed")
    if name not in self._opened_devices:
      self._opened_devices[name] = TTDevice(name)
      if DEBUG >= 1: print(f"opened {name} ({self._opened_devices[name].iface.card})")
    return self._opened_devices[name]
  @property
  def default(self) -> TTDevice: return self[self.DEFAULT]

Device = _Device()
atexit.register(lambda: [dev.finalize() for dev in tuple(Device._opened_devices.values())])

# **************** Profile ****************

@dataclass(frozen=True)
class ProfileDeviceEvent(ProfileEvent): device:str; tdiff:decimal.Decimal=decimal.Decimal(0); target:Any=None # noqa: E702

@dataclass(frozen=True)
class ProfileProgramEvent(ProfileEvent): device:str; name:str; lib:bytes|None; tag:int|None=None; profile_key:bytes|None=None; info:Any=None # noqa: E702

@dataclass(frozen=True)
class ProfileGraphEntry: device:str; name:str; st_id:int; en_id:int; profile_key:bytes|None=None # noqa: E702

@dataclass(frozen=True)
class ProfileGraphEvent(ProfileEvent): ents:list[ProfileGraphEntry]; sigs:list[decimal.Decimal] # noqa: E702

# **************** Buffer + Allocators ****************

@dataclass(frozen=True, eq=True)
class BufferSpec:
  uncached: bool = False
  cpu_access: bool = False
  host: bool = False
  nolru: bool = False
  l1: bool = False
  external_ptr: int|None = None

class MultiBuffer:
  def __init__(self, device:tuple[str, ...], nbytes:int, options:BufferSpec|None=None):
    self.bufs = [Buffer(d, nbytes, options=options) for d in device]
  @property
  def device(self): return tuple(x.device for x in self.bufs)
  @property
  def nbytes(self): return self.bufs[0].nbytes
  def is_allocated(self): return all(x.is_allocated() for x in self.bufs)
  def __repr__(self): return f"<multibuf real:{self.is_allocated()} device:{tuple(x.device for x in self.bufs)} nbytes:{self.nbytes}>"

@dataclass(frozen=True)
class BufferStorage: buf:Any; meta:Any=None; host:MMIOInterface|None=None # noqa: E702

class Buffer:
  profile_events:list[ProfileEvent] = []
  def __init__(self, device:str, nbytes:int, opaque:Any=None, options:BufferSpec|None=None,
               initial_value:bytes|pickle.PickleBuffer|None=None, base:Buffer|None=None, offset:int=0, preallocate=False,
               allocator:Allocator|None=None):
    self.device, self.nbytes, self.offset, self._base = canonicalize_device_name(device), nbytes, offset, base
    if allocator is not None: self.allocator = allocator
    self.options = options if options is not None else BufferSpec()
    self._storage:BufferStorage|None = None
    if base is None:
      assert offset == 0, "base buffers can't have offset"
      if opaque is not None: self.allocate(opaque)
      if initial_value is not None:
        self.allocate()
        if (host:=self.get_storage().host) is not None: host[:] = memoryview(initial_value).cast('B')
        else: self.copy_from(Buffer("HOST", self.nbytes, initial_value=initial_value))
        if isinstance(initial_value, pickle.PickleBuffer): initial_value.release()
    else:
      assert base._base is None, "base can't have a base"
      assert self.device == base.device, "base must have the same device"
    if preallocate: self.allocate()

  @suppress_finalizing
  def __del__(self): self._storage is None or self.deallocate()

  def __repr__(self):
    return f"<buf real:{self.is_allocated()} device:{self.device} nbytes:{self.nbytes}" + \
           (f" offset:{self.offset}" if self._base is not None else "") + (f" {self.options=}" if self.options != BufferSpec() else "") + ">"

  @property
  def base(self) -> Buffer: return self._base if self._base is not None else self
  @functools.cached_property
  def allocator(self) -> Allocator: return self.base.allocator if self._base is not None else Device[self.device].allocator
  @property
  def _buf(self) -> Any: return self.get_storage().buf
  @property
  def host(self) -> MMIOInterface: return unwrap(self.get_storage().host)
  @property
  def meta(self) -> Any: return self.get_storage().meta

  def get_storage(self) -> BufferStorage: return unwrap(self.ensure_allocated()._storage)

  def is_allocated(self) -> bool: return self._storage is not None and (self._base is None or self._base_storage is self.base._storage)
  def ensure_allocated(self) -> Buffer: return self.allocate() if not self.is_allocated() else self
  def allocate(self, opaque=None, external_ptr=None) -> Buffer:
    assert not self.is_allocated(), "can't allocate already allocated buffer"
    if DEBUG >= 7: print(f"buffer: allocate {self.nbytes} bytes on {self.device}")
    # MAX_BUFFER_SIZE limits raw storage bytes (not logical elements).
    if self.nbytes > MAX_BUFFER_SIZE > 0 and self.options.external_ptr is None:
      raise RuntimeError(f"buffer of size {self.nbytes/1e6:.2f}MB is too large")
    if external_ptr is not None: self.options = replace(self.options, external_ptr=external_ptr)
    if self._base is not None:
      storage = replace(self.base.get_storage(), buf=self.base._buf + self.offset)
    elif opaque is not None:
      self.options = replace(self.options, nolru=True)
      if is_numpy_ndarray(opaque):
        if not opaque.flags.c_contiguous: opaque = opaque.copy(order='C')
        opaque = BufferStorage(addr:=opaque.ctypes.data, memoryview(opaque), MMIOInterface(addr, self.nbytes))
      elif isinstance(opaque, memoryview):
        opaque = BufferStorage(addr:=mv_address(opaque) if self.nbytes else 0, opaque, MMIOInterface(addr, self.nbytes))
      storage = opaque if isinstance(opaque, BufferStorage) else BufferStorage(opaque)
    elif self.device == "HOST":
      data = bytearray(self.nbytes)
      addr = mv_address(data) if data else 0
      storage = BufferStorage(addr, data, MMIOInterface(addr, self.nbytes))
    else: storage = self.allocator.alloc(self.nbytes, self.options)
    storage = replace(storage, host=storage.host.view(self.offset, self.nbytes, fmt='B') if storage.host is not None else None)
    if self._base is None:
      if self.options.external_ptr is None:
        GlobalCounters.mem_used += self.nbytes
        GlobalCounters.mem_used_per_device[self.device] += self.nbytes
      if profiling(): Buffer.profile_events.append(ProfilePointEvent(self.device, "alloc", self.trace_num, {"nbytes":self.nbytes}))
    self._storage, self._base_storage = storage, self.base._storage if self._base else None
    return self

  def deallocate(self):
    assert self._storage is not None, "buffer must be allocated to deallocate"
    if DEBUG is not None and DEBUG >= 7: print(f"buffer: deallocate {self.nbytes} bytes on {self.device}")
    if self._base is None:
      if GlobalCounters is not None and self.options.external_ptr is None:
        GlobalCounters.mem_used -= self.nbytes
        GlobalCounters.mem_used_per_device[self.device] -= self.nbytes
      if profiling(): Buffer.profile_events.append(ProfilePointEvent(self.device, "free", self.trace_num))
      if self.device != "HOST": self.allocator.free(self._storage, self.nbytes, self.options)
    self._storage, self._base_storage = None, None

  def __reduce_ex__(self, protocol):
    buf:bytearray|pickle.PickleBuffer|None = None
    if self._base is not None:
      return self.__class__, (self.device, self.nbytes, None, None, None, self.base, self.offset, self.is_allocated())
    if self.is_allocated():
      buf = pickle.PickleBuffer(self.as_memoryview()) if protocol >= 5 else bytearray(self.as_memoryview())
    return self.__class__, (self.device, self.nbytes, None, self.options, buf)

  @property
  def trace_num(self) -> int:
    if not hasattr(self, '_trace_num'): self._trace_num = len(Buffer.profile_events)
    return self._trace_num

  def as_memoryview(self, allow_zero_copy=False) -> memoryview:
    if self.options.l1: raise RuntimeError("L1 buffers live per-core on worker SRAM; transfer via a kernel or use Tensor.read_core()")
    if (host:=self.get_storage().host) is not None:
      if self.device != "HOST": self.allocator.dev.synchronize()
      return host.mv if allow_zero_copy else memoryview(bytearray(host.mv))
    Buffer("HOST", self.nbytes, opaque=(mv:=memoryview(bytearray(self.nbytes)))).copy_from(self)
    return mv

  def copy_from(self, src:Buffer) -> Buffer:
    if self.options.l1 or src.options.l1:
      raise RuntimeError("L1 buffers live per-core on worker SRAM; transfer via a kernel or use Tensor.read_core()/write_core()")
    assert self.nbytes == src.nbytes, f"copy size mismatch, {self.nbytes} != {src.nbytes}"
    assert self.is_allocated() and src.is_allocated(), "copy requires allocated buffers"
    if self.device == src.device == "HOST":
      self.host[:] = src.host[:]
      return self
    from tinybh.runtime.realize import link_linear, run_linear
    from tinybh.runtime.compile import compile_linear
    from tinybh.ir.ops import UOp, Ops
    du, su = UOp.from_buffer(self, dtypes.uint8), UOp.from_buffer(src, dtypes.uint8)
    linear = compile_linear(UOp(Ops.LINEAR, src=(du.as_extern(0).store_call(su.as_extern(1)),)), cache=True)
    run_linear(link_linear(linear, inputs:=[du, su]), input_uops=inputs, update_stats=False)
    return self

  def view(self, nbytes:int, offset:int) -> Buffer:
    if offset < 0 or nbytes < 0 or offset+nbytes > self.nbytes: raise ValueError("view exceeds buffer")
    return Buffer(self.device, nbytes, base=self.base, offset=self.offset+offset)

DeviceType = TypeVar('DeviceType', bound='Compiled')

# TODO: size, dest, src are the same type. can we enforce this?
class Allocator(Generic[DeviceType]):
  lru = True

  def __init__(self, dev:DeviceType):
    self.dev: DeviceType = dev
    self.cache:dict[tuple[int, BufferSpec|None], list[tuple[BufferStorage, int]]] = defaultdict(list)

  def alloc(self, size:int, options:BufferSpec|None=None) -> BufferStorage:
    assert size > 0, f"alloc size must be positive, getting {size}"

    # check if old most is free
    if (c:=self.cache[(size, options)]) and self.dev.timeline.host.view(fmt='Q')[0] >= c[0][1]:
      return c.pop(0)[0]

    spec = options if options is not None else BufferSpec()
    try: return self._alloc(size, spec)
    except (RuntimeError, MemoryError): self.free_cache()
    try: return self._alloc(size, spec)
    except (RuntimeError, MemoryError) as e: raise MemoryError(f"Allocation of {size_to_str(size)} failed on {self.dev.device}. "
                                                               f"Used: {size_to_str(GlobalCounters.mem_used_per_device[self.dev.device])}") from e

  def free(self, storage:BufferStorage, size:int, options:BufferSpec|None=None):
    spec = options if options is not None else BufferSpec()
    if not LRU or not self.lru or spec.nolru or spec.external_ptr is not None: return self.do_free(storage, spec)

    # DRAM is ordered by the device timeline. The host can overwrite pinned command buffers immediately.
    freed_at = self.dev.timeline.host.view(fmt="Q")[1] if storage.host is not None else 0
    self.cache[(size, options)].append((storage, freed_at))

  def free_cache(self):
    for (_, options), storages in self.cache.items():
      for storage, _ in storages: self.do_free(storage, options if options is not None else BufferSpec())
      storages.clear()

  def do_free(self, storage:BufferStorage, options:BufferSpec):
    if options.external_ptr is None: self._free(storage, options)

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage: raise NotImplementedError("need alloc")
  def _free(self, storage:BufferStorage, options:BufferSpec): pass  # if opaque is a Python object, you don't need a free

class Compiled:
  profile_events:list[ProfileEvent] = []
  def __init__(self, device:str, allocator:Allocator):
    self.device, self.allocator = device, allocator
    self.prof_ents:dict[tuple[Buffer, int], ProfileGraphEntry] = {}

  @functools.cached_property
  def timeline(self) -> Buffer: # [the signal, the value the last submitted batch signals]
    return Buffer(self.device, 16, options=BufferSpec(host=True, uncached=True, cpu_access=True), initial_value=bytes(16))

  def wait_signal(self, sig:memoryview, value:int, index:int=0, timeout:int|None=None):
    start, done = time.perf_counter(), sig[index]
    while done < value:
      if done != (done:=sig[index]): start = time.perf_counter()
      elif time.perf_counter() - start > (timeout or self.wait_timeout_ms) / 1000: self.on_device_hang()

  def synchronize(self, timeout:int|None=None):
    tl = self.timeline.host.view(fmt="Q").mv
    self.wait_signal(tl, tl[1], timeout=timeout)
    if self.prof_ents: self.collect_prof()

  def finalize(self):
    try: self.synchronize()
    except RuntimeError as e: print(f"{self.device} synchronization failed before finalizing: {e}")
    self.iface.device_fini()

  def collect_prof(self):
    div = decimal.Decimal(self.timestamp_divider)
    for buf, g in itertools.groupby(self.prof_ents.items(), key=lambda x: x[0][0]) if profiling() else []:
      Compiled.profile_events.append(ProfileGraphEvent([e for _, e in g], [t/div for t in buf.host.view(fmt='Q')[:]]))
    self.prof_ents.clear()

if profiling():
  @atexit.register
  def finalize_profile():
    if not Device._opened_devices and not Compiled.profile_events and not cpu_events and not Buffer.profile_events: return
    devs = [Device[d] for d in Device._opened_devices]
    for dev in devs: dev.synchronize()
    for dev in devs: dev._at_profile_finalize()

    with open(temp("tinybh_profile.pkl", append_user=True), "wb") as f: pickle.dump(cpu_events+Compiled.profile_events+Buffer.profile_events, f)
    if PMC and not VIZ:
      # the rewrites of an earlier run aren't this one's
      with contextlib.suppress(FileNotFoundError): os.remove(temp("tinybh_rewrites.pkl", append_user=True))
      from tinybh.hw.pmc import summary
      print(summary(Compiled.profile_events) + "\nsaved the profile, for more: python3 -m tinybh.viz.cli --pmc [KERNEL]")
