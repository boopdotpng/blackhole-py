"""Blackhole crash diagnostics (pre-reset hang snapshot)."""
from __future__ import annotations

def collect_hang_report(iface, *, max_workers:int=8) -> str:
  """Read a best-effort snapshot before reset. A failed read is '?' and never counts as evidence of an idle worker."""
  from tinybh.autogen import cfg
  from tinybh.runtime.abi import KERNEL_CTRL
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
