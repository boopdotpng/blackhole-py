"""Bind scheduled TT calls to storage once, then replay their command buffers."""
from dataclasses import dataclass
import struct
from typing import Sequence
from tinybh.helpers import GlobalCounters, colored, profiling, ProfilePointEvent, cpu_events, perf_counter_us
from tinybh.hw.debug import debug_enabled, format_launch_line
from tinybh.dtype import AddrSpace
from tinybh.ir.ops import Ops, UOp, sym_infer
from tinybh.runtime.device import ProfileGraphEntry
from tinybh.runtime.hcq import Batch, sched_batches, get_call_name, get_call_outs_ins, get_call_arg_uops, device_of, unwrap_lane, buffer_at

capturing:list = []
first_run_cache:set[bytes] = set()

def bind_storage(linear:UOp, inputs:Sequence[UOp]=()) -> UOp:
  bindings = {}
  for b in linear.toposort():
    if b.op is Ops.ALLOC: bindings[b] = UOp.new_buffer(b.device, b.max_numel(), b.dtype, addrspace=b.addrspace)
    if b.op is Ops.EXTERN:
      if (i:=b.arg.slot) >= len(inputs) or (a:=inputs[i]).as_extern(i) is not b: raise RuntimeError(f"extern {i} does not match {b.dtype} {b.shape}")
      bindings[b] = UOp.const(a.arg.val, b.dtype) if a.is_bound_var else a
  return linear.substitute(bindings, walk=True, name="bind storage")

@dataclass
class Executable:
  batches:list[Batch]
  programs:dict

def link_linear(linear:UOp, input_uops:Sequence[UOp]=()) -> Executable:
  programs:dict = {}
  # Place persistent L1 before transient arenas. Otherwise the warmup arena
  # leaves a hole between parameters that a larger capture cannot reclaim.
  for u in input_uops:
    if u.op is Ops.BUFFER and u.addrspace is AddrSpace.LOCAL and isinstance(u.device, str): u.buffer.ensure_allocated()
  groups = sched_batches(bind_storage(linear, input_uops))
  return Executable([Batch(calls, programs, profiling() or debug_enabled("launch")) for calls in groups], programs)

def run_linear(linear:Executable, var_vals:dict[str, int]|None=None, input_uops:Sequence[UOp]=(), update_stats=True, jit=False, wait=False):
  vals = var_vals or {}
  log_launch = debug_enabled("launch")
  for batch in linear.batches:
    st = perf_counter_us() if profiling() else None
    batch.submit(input_uops, vals)
    if profiling():
      for c,(buf,start,end) in zip(batch.calls, batch.stamps):
        dev = batch.devices[buf.device]
        key = c.body.key if c.body.op is Ops.PROGRAM else None
        dev.prof_ents[buf,start] = ProfileGraphEntry(dev.device, get_call_name(c), start, end, key)
    if wait or log_launch:
      for dev in batch.devices.values(): dev.synchronize()
    if not (profiling() or log_launch or wait):
      if update_stats:
        GlobalCounters.kernel_count += len(batch.calls)
        GlobalCounters.global_ops += sym_infer(batch.ops, vals)
        GlobalCounters.global_mem += sym_infer(batch.mem, vals)
      continue
    if not update_stats and not profiling(): continue
    for i,c in enumerate(batch.calls):
      est = batch.estimates[i]
      ops, mem, l1 = (sym_infer(x, vals) for x in (est.ops, est.mem, est.lds))
      if update_stats:
        GlobalCounters.kernel_count += 1
        GlobalCounters.global_ops += ops
        GlobalCounters.global_mem += mem
      device, name, args = device_of(c), get_call_name(c), get_call_arg_uops(c)
      key = c.body.key if c.body.op is Ops.PROGRAM else None
      if profiling():
        outputs, inputs = get_call_outs_ins(c)
        bufs = [buffer_at(*unwrap_lane(b)[:2], input_uops).trace_num for b in args]
        cpu_events.append(ProfilePointEvent(device, "exec", len(cpu_events), {"program":key, "estimates":(ops,mem,l1),
          "bufs":bufs, "name":name, "outputs":outputs, "inputs":inputs}, ts=st))
      if not (update_stats and batch.stamps and (wait or log_launch)): continue
      buf,start,end = batch.stamps[i]
      ticks = buf.host.view(fmt="Q")
      et = (ticks[end]-ticks[start])/batch.devices[device].timestamp_divider/1e6
      GlobalCounters.time_sum_s += et
      if not debug_enabled("launch", name): continue
      cores = (struct.unpack_from("<I", c.body.src[3].arg, 24)[0] or batch.devices[device].iface.grid.workers) if c.body.op is Ops.PROGRAM else None
      color = "magenta" if jit else "green" if key not in first_run_cache else None
      line = format_launch_line(device, GlobalCounters.kernel_count, name, cores=cores, elapsed_s=et,
                                total_s=GlobalCounters.time_sum_s, ops=ops, dram_bytes=mem, l1_bytes=l1)
      print(colored(line, color) if color else line)
      if key is not None: first_run_cache.add(key)
