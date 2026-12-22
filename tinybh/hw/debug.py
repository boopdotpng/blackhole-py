"""Blackhole diagnostics. DEBUG accepts cumulative levels and individual topics, e.g. DEBUG=3,asm DEBUG_KERNEL=moe_up."""
from __future__ import annotations
import functools, os, re
from tinybh.helpers import DEBUG

_LEVELS = (("device", "jit", "mem"), ("launch",), ("place", "sync", "warn"), ("sizes", "uir"), ("passes",), ("asm",), ("alloc",))

@functools.lru_cache(maxsize=32)
def _topics(value:int|str) -> frozenset[str]:
  enabled:set[str] = set()
  for part in str(value).lower().split(","):
    part = part.strip()
    if part.isdecimal():
      for level in _LEVELS[:int(part)]: enabled.update(level)
    elif part: enabled.add(part)
  return frozenset(enabled)

def debug_enabled(topic:str, kernel:str|None=None) -> bool:
  """Use the current Context. Global messages without a kernel aren't filtered."""
  if not (value:=DEBUG.value) or topic not in _topics(value): return False
  return kernel is None or not (pattern:=os.getenv("DEBUG_KERNEL", "")) or re.search(pattern, kernel, re.IGNORECASE) is not None

def format_launch_line(device:str, index:int, name:str, *, cores:int|None=None, elapsed_s:float|None=None, total_s:float=0.,
                       ops:int=0, dram_bytes:int=0, l1_bytes:int=0) -> str:
  """index and total_s are the running launch number and device time through this kernel, including within a batch."""
  line = f"*** {device} {index:4d}  {name}" + (f"  {cores}c" if cores else "")
  if elapsed_s is None: return line
  duration = f"{elapsed_s*1e6:.2f}us" if elapsed_s < 1e-3 else f"{elapsed_s*1e3:.2f}ms"
  line += f"  {duration}  total {total_s*1e3:.2f}ms"
  if elapsed_s <= 0: return line
  rate = 1e-9 / elapsed_s
  flops = f"{ops*rate:.2f} GFLOPS" if ops*rate < 1000 else f"{ops*rate/1000:.2f} TFLOPS"
  return f"{line}  {flops}  DRAM {dram_bytes*rate:.2f} GB/s  L1 {l1_bytes*rate:.2f} GB/s"

def collect_hang_report(iface, *, max_workers:int=8) -> str:
  """Read a best-effort snapshot before reset. A failed read is '?' and never counts as evidence of an idle worker."""
  from tinybh.hw import cfg
  from tinybh.hw.program import KERNEL_CTRL
  errors = 0
  def read(core, addr:int, *, trisc:bool=False) -> int|None:
    nonlocal errors
    try: return int((iface.read_trisc32 if trisc else iface.read32)(core, addr))
    except Exception:
      errors += 1
      return None
  def fmt(v): return "?" if v is None else str(v) if v < 10 else hex(v)
  def fields(state): return " ".join(f"{k}={fmt(v)}" for k,v in state.items())

  # fw/src/hw.h, queue state on both CP and DMA. worker.c leaves WORK_READY set across launches,
  # clearing NCRISC_GO at NCRISC completion and STEP_EPOCH when BRISC has cleared the control area.
  lines = ["Blackhole pre-reset snapshot"]
  queue = {"WPTR":0x80, "RPTR":0x84, "READY":0xa0}
  for name,core in (("CP", iface.cp), ("DMA", iface.dma)):
    state = {k:read(core, a) for k,a in queue.items()}
    lines.append(f"  {name} {core} {fields(state)}")
  status = {"WORK_READY":0x34, "STEP_EPOCH":0x38, "NCRISC_GO":0x30, "TRISC_BOOT":0x3c, "SOFT_RESET":0xffb121b0}
  idle, stuck, unknown = 0, [], []
  for core in iface.workers:
    state = {k:read(core, a) for k,a in status.items()}
    if state["WORK_READY"] == 0 or state["STEP_EPOCH"] or state["NCRISC_GO"] or state["TRISC_BOOT"] == 0 or state["SOFT_RESET"]:
      stuck.append((core, state))
    elif None in state.values(): unknown.append(core)
    else: idle += 1
  lines.append(f"  workers: {idle} idle, {len(stuck)} stuck, {len(unknown)} unknown")
  if unknown: lines.append("  unreadable: " + ", ".join(map(str, unknown)))
  # Blackhole BabyRISCV memory map: SEM_ACCESS is TRISC-private, unmapped over the host NoC.
  # Only use it on interfaces providing a local TRISC reader, never via the PCIe scratch window.
  local = callable(getattr(iface, "read_trisc32", None))
  limit = max(0, max_workers)
  for core,state in stuck[:limit]:
    lines.append(f"  {core} {fields(state)}")
    before = errors
    counters = [f"{a:#x}={fmt(v)}" for a in range(KERNEL_CTRL, KERNEL_CTRL+0x100, 4) if (v:=read(core, a))]
    if errors > before: counters.append(f"{errors-before} unreadable")
    lines.append("    CB: " + (" ".join(counters) or "all zero"))
    if local: lines.append("    " + " ".join(f"sem{j}={fmt(read(core, cfg.PC_BUF_SEM+4*j, trisc=True))}" for j in range(8)))
  if len(stuck) > limit: lines.append("  other stuck: " + ", ".join(str(c) for c,_ in stuck[limit:]))
  if stuck and not local: lines.append("  semaphores unavailable over NoC")
  if errors: lines.append(f"  {errors} read errors (?)")
  return "\n".join(lines)
