"""Blackhole command buffers. Build the constant packet bytes once and patch only replay inputs and timelines."""
from __future__ import annotations
from typing import Any, Sequence
import itertools, struct, hashlib
from collections import Counter, defaultdict
from tinybh.helpers import dedup, to_tuple, colored, size_to_str, profiling, TT_LINK, round_up
from tinybh.runtime.device import Device, Buffer, BufferSpec, ProfileProgramEvent
from tinybh.ir.ops import Ops, UOp, UPat, PatternMatcher, sym_infer
from tinybh.dtype import AddrSpace, truncate
from tinybh.compiler.base import Estimates
from tinybh.hw.program import kernarg_offsets, scalar_dtype, PROG_EXCHANGE, PROG_HDR_BYTES, PROG_SLOT_BYTES, KERNEL_CTRL
from tinybh.hw import pmc
from tinybh.runtime.tt import (TTDevice, PKT_SIZE, PKT_EXEC, PKT_LINK, LINK_ASYNC, PKT_COPY, PKT_WAIT, PKT_SIGNAL, PKT_TIMESTAMP,
                               MAX_COPY, STAGE_CHUNK, STAGE_SLOTS, ARG_BYTES)

def get_call_arg_uops(call:UOp) -> tuple[UOp, ...]: return tuple(s for s in call.src[1:] if s.addrspace is not AddrSpace.ALU)

def is_link(c:UOp) -> bool: return c.body.op is Ops.NATIVE and c.body.arg.code in ("tt_send", "tt_recv")

def get_call_outs_ins(call:UOp) -> tuple[tuple[int, ...], tuple[int, ...]]:
  ast = call.body
  if ast.op is Ops.PROGRAM: return tuple(ast.arg.outs), tuple(ast.arg.ins)
  if ast.op is Ops.STORE: return (0,), (1,)
  if is_link(call): return ((0,), ()) if ast.arg.code == "tt_recv" else ((), (0,))
  return (), ()

def get_call_name(call:UOp, var_vals:dict[str, int]|None=None) -> str:
  def _uop_sz_to_str(uop:UOp) -> str: return size_to_str(sym_infer(uop.max_numel() * uop.dtype.itemsize, var_vals or {}))
  def _dev_str(uop:UOp) -> str: return ', '.join(d[:7] for d in to_tuple(uop.device))

  ast, args = call.body, get_call_arg_uops(call)
  if ast.op is Ops.PROGRAM: return ast.src[0].arg.name
  if is_link(call): return colored(f"{ast.arg.code} {_uop_sz_to_str(args[0])}", "yellow")
  if ast.op is Ops.STORE: return colored(f"copy {_uop_sz_to_str(args[0]):>10}, {_dev_str(args[0]):>7s} <- {_dev_str(args[1]):7s}", "yellow")
  raise NotImplementedError("get_call_name is not implemented")

def estimate_uop(call:UOp) -> Estimates:
  call = call.without_after
  if (ast:=call.body).op is Ops.PROGRAM and (est:=ast.src[0].arg.estimates): return Estimates(*map(call.bind_symbols, (est.ops, est.lds, est.mem)))
  if ast.op is Ops.STORE or is_link(call):
    return Estimates(mem=call.src[1].max_numel() * call.src[1].dtype.itemsize)
  return Estimates()

def unwrap_lane(v:UOp) -> tuple[UOp, int|None, int]: # look through views and a lane select to (base, lane, byte offset)
  sel, off = v.buffer_view
  if sel.op is not Ops.MSELECT: return sel, None, off
  return (inner:=sel.src[0].buffer_view)[0], sel.arg, off + inner[1]

def unwrap_call(call:UOp) -> UOp|None:
  if (n:=max([len(to_tuple(a.device)) for a in get_call_arg_uops(call)], default=1)) == 1: return None
  # each device gets its lane of the args, the device number is bound to it
  return UOp(Ops.LINEAR, src=tuple(call.replace(src=(call.body, *[a.bind(i) if a.is_variable and a.arg.name == "_device_num" else a.src[i]
                                                                   if a.op is Ops.MSTACK else a.mselect(i) if len(to_tuple(a.device)) > 1
                                                                   else a for a in call.src[1:]])) for i in range(n)))
pm_unwrap_multi = PatternMatcher([(UPat(Ops.CALL, name="call"), unwrap_call)])


def stage_copy(dst:UOp, src:UOp) -> UOp|None:
  if dst.max_numel()*dst.dtype.itemsize != src.max_numel()*src.dtype.itemsize: raise ValueError("TT copy size mismatch")
  if dst.device == src.device or "HOST" in (src.device, dst.device): return None
  if {dst.device, src.device} == {"TT", "TT:1"} and TT_LINK >= 0:
    return UOp(Ops.LINEAR, src=(UOp.native("tt_send").call(src), UOp.native("tt_recv").call(dst)))
  stage = UOp.alloc(src.max_shape, src.dtype, device="HOST")
  return UOp(Ops.LINEAR, src=(stage.store_call(src), dst.store_call(stage)))

pm_insert_copy_staging = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat(Ops.STORE), UPat(name="dst"), UPat(name="src"))), stage_copy),
])

class DepsTracker:
  def __init__(self, queue_of:Sequence[Any]):
    self.queue_of = queue_of
    self.ranges:dict[tuple[UOp, int|None], list[tuple[int, int, bool, int]]] = defaultdict(list) # per (base, lane): (start, end, is_write, tag)

  def access_resources(self, accesses:Sequence[tuple[UOp, bool]], tag:int) -> list[int]: # (buffer, is_write) accesses -> earlier tags to wait on
    lanes = [(*unwrap_lane(b), b, is_write) for b, is_write in accesses]
    spans = [((base, lane), off, off + b.max_numel() * b.dtype.itemsize, is_write) for base, lane, off, b, is_write in lanes]

    # a write waits for the overlapping reads and writes, a read for the overlapping writes
    waits = [t for key, start, end, is_write in spans for lo, hi, was_write, t in self.ranges[key]
             if lo < end and start < hi and (is_write or was_write)]

    # a write owns its span: the earlier accesses keep only the parts outside it.
    for key, start, end, is_write in spans:
      if is_write:
        self.ranges[key] = [(lo, hi, w, t) for a, b, w, t in self.ranges[key] for lo, hi in ((a, min(b, start)), (max(a, end), b)) if lo < hi]
      else: self.ranges[key] = [r for r in self.ranges[key] if r[:3] != (start, end, False) or self.queue_of[r[3]] != self.queue_of[tag]]
      self.ranges[key].append((start, end, is_write, tag))
    return dedup(waits)

def device_of(c:UOp) -> str:
  if c.body.op not in (Ops.PROGRAM, Ops.STORE) and not is_link(c): raise NotImplementedError(f"unsupported TT command {c.body}")
  devs = {a.device for a in get_call_arg_uops(c)}
  if c.body.op is Ops.STORE: devs.discard("HOST")
  elif "HOST" in devs: raise ValueError("host buffers require a staged TT copy")
  if not devs and c.body.op is Ops.PROGRAM: return "TT"
  if len(devs) != 1: raise ValueError(f"expected one card per TT command, got {devs}")
  return devs.pop()

def sched_batches(linear:UOp) -> list[tuple[UOp, ...]]:
  exchanges = {}
  for c in linear.src:
    if c.body.op is not Ops.PROGRAM: continue
    cores, flags, size, rounds = struct.unpack_from("<4I", c.body.src[3].arg, 24)
    if flags & PROG_EXCHANGE:
      if TT_LINK < 0 or device_of(c) not in ("TT", "TT:1"): raise ValueError("exchange requires TT_LINK connecting TT and TT:1")
      exchanges[c] = cores, size, rounds
  def group(c:UOp):
    # Publish both ends of a rendezvous before blocking on a host transfer. Exchange and LINK share ERISC rings.
    if exchanges and is_link(c): return "link"
    if c.body.op is Ops.STORE and any(b.device == "HOST" for b in c.src[1:]): return device_of(c)
    return None
  batches = [tuple(g) for _,g in itertools.groupby(linear.src, group)]
  for batch in batches:
    if exchanges:
      a,b = ([exchanges[c] for c in batch if c in exchanges and device_of(c) == d] for d in ("TT", "TT:1"))
      if a != b: raise ValueError(f"exchange requires matching TT and TT:1 kernels in one realize: {a} vs {b}")
  return batches

def pinned(dev:TTDevice, n:int) -> Buffer:
  return Buffer(dev.device, n, options=BufferSpec(host=True), preallocate=True, allocator=dev.allocator)

def buffer_at(base:UOp, lane:int|None, inputs:Sequence[UOp]) -> Buffer:
  buf = (inputs[base.arg.slot] if base.op is Ops.PARAM else base).buffer
  return (buf if lane is None else buf.bufs[lane]).ensure_allocated()

class Packets:
  def __init__(self, dev:TTDevice):
    self.dev, self.blob = dev, bytearray()
    self.addresses:dict[tuple[int,int|None],list[tuple[int,int]]] = defaultdict(list)
    self.scalars:list[tuple[int, str, UOp]] = []
    self.indirect:list[tuple[int, UOp, int]] = []
    self.feeds:list[tuple[bool, UOp, int, int]] = []
    self.max_l1_end, self.max_l1_name = 0, ""
    self.timeline = self.packet("IIQQ", PKT_WAIT, 0, dev.timeline._buf, 0)+16
    self.signal:int|None = None

  def packet(self, fmt:str, *words:int, size:int=PKT_SIZE) -> int:
    off = len(self.blob)
    self.blob += struct.pack("<"+fmt, *words).ljust(round_up(size, PKT_SIZE), b"\0")
    return off

  def address(self, at:int, arg:UOp, offset:int=0):
    base, lane, off = unwrap_lane(arg)
    if base.op is Ops.PARAM: self.addresses[base.arg.slot,lane].append((at, off+offset))
    else: struct.pack_into("<Q", self.blob, at, buffer_at(base, lane, ())._buf + off + offset)

  def launch(self, call:UOp, programs:dict):
    from tinybh.runtime.schedule import program_info
    prg, dev = call.body, self.dev
    image, name = prg.src[3].arg, prg.src[0].arg.function_name
    if not PROG_HDR_BYTES <= len(image) <= PROG_SLOT_BYTES: raise ValueError(f"invalid TT program size {len(image)}")
    ctrl, cores = struct.unpack_from("<II", image, 20)
    l1_end = struct.unpack_from("<I", image, 40)[0]
    if l1_end > self.max_l1_end: self.max_l1_end, self.max_l1_name = l1_end, name
    if l1_end: dev.allocator.check_l1(l1_end, name)
    if cores > dev.iface.grid.workers: raise ValueError(f"{name} is for {cores} cores, {dev.device} has {dev.iface.grid.workers}")
    if (key:=(dev.device, prg)) not in programs:
      lib = pinned(dev, len(image))
      lib.host[:] = image
      pid = int.from_bytes(hashlib.sha256(image).digest()[:8], "little")
      programs[key] = lib, pid
      if profiling(): dev.profile_events.append(ProfileProgramEvent(dev.device, name, image, pid, prg.key, program_info.get(prg.key)))
    lib, pid = programs[key]
    params = prg.kernel_params
    offsets = kernarg_offsets(params)
    size = round_up(max((offsets[p.arg.slot]+(scalar_dtype(p.dtype).itemsize if p.addrspace is AddrSpace.ALU else 8) for p in params), default=8), 8)
    if size > ARG_BYTES: raise ValueError(f"TT kernargs are {ARG_BYTES} bytes at most, {name} needs {size}")
    if size <= dev.inline_args:
      start = self.packet("IIQIQ", PKT_EXEC, size, lib._buf, len(image), pid, size=32+size)+32
    else:
      # Stash out-of-line arguments at the end of the same allocation, outside the firmware's packet span.
      ptr = self.packet("IIQIQQI", PKT_EXEC, 0, lib._buf, len(image), pid, 0, size)+28
      self.indirect.append((ptr, call, size))
      return
    self.arguments(call, start, offsets)

  def arguments(self, call:UOp, start:int, offsets:dict[int, int]):
    for p in call.body.kernel_params:
      at = start + offsets[p.arg.slot]
      if p.addrspace is not AddrSpace.ALU: self.address(at, call.src[1+p.arg.slot])
      else:
        a, dt = call.scalar_arg(p), scalar_dtype(p.dtype)
        fmt = "<"+dt.fmt
        if a.op is Ops.CONST: struct.pack_into(fmt, self.blob, at, truncate[dt](a.val))
        else: self.scalars.append((at, fmt, a))

  def transfer(self, call:UOp):
    dst, src = call.src[1], call.src[-1]
    size = src.max_numel()*src.dtype.itemsize
    if is_link(call):
      coords = getattr(self.dev, "links", None) or ([self.dev.link] if self.dev.link else [])
      if not coords: raise ValueError("link transfer requires TT_LINK")
      send = int(call.body.arg.code == "tt_send")
      if len(coords) == 1 or size < 65536:
        for off in range(0, size, MAX_COPY):
          at = self.packet("IIQII", PKT_LINK, send, 0, min(MAX_COPY, size-off), coords[0])
          self.address(at+8, src, off)
      else:
        chunk = round_up(size // len(coords), 4096)
        slices = [(off, min(chunk, size - off), coords[i]) for i, off in enumerate(range(0, size, chunk)) if i < len(coords)]
        if slices[-1][0] + slices[-1][1] < size: slices[-1] = (slices[-1][0], size - slices[-1][0], slices[-1][2])
        waves = max((sz + MAX_COPY - 1) // MAX_COPY for _, sz, _ in slices)
        for w in range(waves):
          wave = [(base_off + w * MAX_COPY, min(MAX_COPY, sz - w * MAX_COPY), ec)
                  for base_off, sz, ec in slices if w * MAX_COPY < sz]
          for idx, (off, nb, ec) in enumerate(wave):
            last = (w == waves - 1) and (idx == len(wave) - 1)
            at = self.packet("IIQII", PKT_LINK, send | (0 if last else LINK_ASYNC), 0, nb, ec)
            self.address(at+8, src, off)
    elif "HOST" not in (dst.device, src.device):
      for off in range(0, size, MAX_COPY):
        at = self.packet("IIQQI", PKT_COPY, 0, 0, 0, min(MAX_COPY, size-off))
        self.address(at+8, dst, off)
        self.address(at+16, src, off)
    else:
      cin = src.device == "HOST"
      host, dram = (src, dst) if cin else (dst, src)
      ctl = self.dev.stagectl._buf
      for off in range(0, size, STAGE_CHUNK):
        n, nb = STAGE_SLOTS + len(self.feeds), min(size-off, STAGE_CHUNK)
        slot = self.dev.stage._buf + n % STAGE_SLOTS * STAGE_CHUNK
        self.packet("IIQQ", PKT_WAIT, 0, ctl, n+1 if cin else n+1-STAGE_SLOTS)
        at = self.packet("IIQQI", PKT_COPY, 0, 0 if cin else slot, slot if cin else 0, nb)
        self.address(at+(8 if cin else 16), dram, off)
        self.packet("IIQQ", PKT_SIGNAL, 0, ctl+8, n+1)
        self.feeds.append((cin, host, off, nb))

  def feed(self, inputs:Sequence[UOp]):
    ctl, stage = self.dev.stagectl.host.view(fmt="Q").mv, self.dev.stage.host.mv
    for n,(cin, host, off, nb) in enumerate(self.feeds, STAGE_SLOTS):
      self.dev.wait_signal(ctl, n+1-STAGE_SLOTS if cin else n+1, 1)
      base, lane, offset = unwrap_lane(host)
      data = buffer_at(base, lane, inputs).host.mv[offset+off:offset+off+nb]
      slot = stage[(pos:=n % STAGE_SLOTS * STAGE_CHUNK):pos+nb]
      if cin: slot[:] = data
      else: data[:] = slot
      ctl[0] = n+1
    self.dev.wait_signal(ctl, STAGE_SLOTS + len(self.feeds), 1)
    self.dev.reset_stage()

  def finish(self):
    packet_size = len(self.blob)
    pointers = []
    for ptr, call, size in self.indirect:
      start = round_up(len(self.blob), 64)
      self.blob += bytes(start + size - len(self.blob))
      self.arguments(call, start, kernarg_offsets(call.body.kernel_params))
      pointers.append((ptr,start))
    storage = pinned(self.dev, len(self.blob))
    for ptr,start in pointers: struct.pack_into("<Q", self.blob, ptr, storage._buf + start)
    storage.host[:] = self.blob
    self.buf = storage.view(packet_size, 0).ensure_allocated() if self.indirect else storage
    self.mv = storage.host.mv
    self.blob.clear()

  def patch(self, inputs:Sequence[UOp], vals:dict[str, int], seq:int):
    struct.pack_into("<Q", self.mv, self.timeline, seq)
    if self.signal is not None: struct.pack_into("<Q", self.mv, self.signal, seq+1)
    for (slot,lane),words in self.addresses.items():
      buf = inputs[slot].buffer
      addr = (buf if lane is None else buf.bufs[lane])._buf
      for at,off in words: struct.pack_into("<Q", self.mv, at, addr + off)
    for at, fmt, a in self.scalars:
      try: value = vals[a.expr] if a.is_variable else sym_infer(a, vals)
      except KeyError as e: raise RuntimeError(f"unbound Variable {e}") from None
      struct.pack_into(fmt, self.mv, at, value)

class Batch:
  def __init__(self, calls:tuple[UOp,...], programs:dict, timed:bool):
    self.calls = calls
    self.estimates = tuple(map(estimate_uop, calls))
    # The usual replay path updates aggregate counters without walking the whole captured graph.
    self.ops, self.mem = (sum(x*n for x,n in Counter(xs).items()) for xs in
                          ([e.ops for e in self.estimates], [e.mem for e in self.estimates]))
    keys = [(device_of(c), c.body.op is Ops.PROGRAM) for c in calls]
    self.devices = {d:Device[d] for d,_ in keys}
    self.streams = {k:Packets(self.devices[k[0]]) for k in dedup(keys)}
    self.timelines = {d:dev.timeline.host.view(fmt="Q").mv for d,dev in self.devices.items()}
    self.last = dict.fromkeys(self.devices, 0)
    # Two 16-byte signals per device, followed by timestamp pairs and optional per-worker PMC rows.
    strides = {d:2+dev.profile_slots for d,dev in self.devices.items()}
    self.slots = {d:pinned(dev, 16*(2 + (strides[d]*len(calls) if timed else 0))) for d,dev in self.devices.items()}
    self.stamps = []
    tracker = DepsTracker(keys)
    waits = []
    for i,c in enumerate(calls):
      outs = get_call_outs_ins(c)[0]
      deps = tracker.access_resources([(b,j in outs) for j,b in enumerate(c.src[1:]) if b.addrspace is not AddrSpace.ALU], i)
      waits.append({keys[t]:t for t in sorted(deps) if keys[t] != keys[i]})
    signals = {t for w in waits for t in w.values()}
    # Compute closes a two-queue batch after DMA reaches its last command.
    ends = {k:i for i,k in enumerate(keys)}
    signals.update(ends[d,False] for d in self.devices if (d,True) in ends and (d,False) in ends)
    for i,(c,k) in enumerate(zip(calls, keys)):
      d, compute = k
      q, slots = self.streams[k], self.slots[d]
      for (peer, other), t in waits[i].items():
        assert peer == d
        q.packet("IIQQ", PKT_WAIT, 0, slots._buf + 16*other, t+1)
      if timed:
        off = 16*(2+i*strides[d])
        self.stamps.append((slots, off//8+1, off//8+3))
        q.packet("IIQQ", PKT_TIMESTAMP, 0, slots._buf+off+8, slots._buf+off+32 if compute and q.dev.profile_slots else 0)
      if compute: q.launch(c, programs)
      else: q.transfer(c)
      if timed: q.packet("IIQQ", PKT_TIMESTAMP, 0, slots._buf+off+24, 0)
      if i in signals: q.packet("IIQQ", PKT_SIGNAL, 0, slots._buf+16*compute, i+1)
    for d,dev in self.devices.items():
      q = self.streams[d,(d,True) in ends]
      if (d,True) in ends and (d,False) in ends: q.packet("IIQQ", PKT_WAIT, 0, self.slots[d]._buf, ends[d,False]+1)
      q.signal = q.packet("IIQQ", PKT_SIGNAL, 0, dev.timeline._buf, 0)+16
    for q in self.streams.values(): q.finish()

  def submit(self, inputs:Sequence[UOp], vals:dict[str, int]):
    # Never overwrite a command buffer (including out-of-line kernargs) while firmware may still read it.
    for d,dev in self.devices.items():
      dev.wait_signal(self.timelines[d], self.last[d])
      if self.stamps and dev.prof_ents and self.last[d]: dev.synchronize()
      self.slots[d].host[:32] = bytes(32)
    for (d,compute),q in self.streams.items():
      if compute and q.max_l1_end: q.dev.allocator.check_l1(q.max_l1_end, q.max_l1_name)
    for (d,_),q in self.streams.items(): q.patch(inputs, vals, self.timelines[d][1])
    for (d,compute),q in self.streams.items(): (q.dev.compute if compute else q.dev.copy).submit(q.buf)
    for d,tl in self.timelines.items(): self.last[d] = tl[1] = tl[1]+1
    for q in self.streams.values():
      if q.feeds: q.feed(inputs)
