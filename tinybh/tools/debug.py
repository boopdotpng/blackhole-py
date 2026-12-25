"""Blackhole crash diagnostics (hang snapshot read over PCIe/NoC on timeout)."""
from __future__ import annotations

def collect_hang_report(iface, *, max_workers:int=8) -> str:
  """Read a best-effort CP, DMA, and worker status snapshot after a timeout."""
  from tinybh.runtime.abi import KERNEL_CTRL
  errors = 0
  def read(core, addr:int) -> int|None:
    nonlocal errors
    try: return int(iface.read32(core, addr))
    except Exception: errors += 1; return None
  fmt = lambda v: "?" if v is None else str(v) if v < 10 else hex(v)
  fields = lambda state: " ".join(f"{k}={fmt(v)}" for k, v in state.items())

  lines = ["Blackhole hang snapshot"]
  for name, core in (("CP", iface.cp), ("DMA", iface.dma)):
    lines.append(f"  {name} {core} {fields({k: read(core, a) for k, a in (('WPTR', 0x80), ('RPTR', 0x84), ('READY', 0xa0))})}")
  status = (("WORK_READY", 0x34), ("STEP_EPOCH", 0x38), ("NCRISC_GO", 0x30), ("TRISC_BOOT", 0x3c), ("SOFT_RESET", 0xffb121b0))
  idle, stuck, unknown = 0, [], []
  for core in iface.workers:
    state = {k: read(core, a) for k, a in status}
    if state["WORK_READY"] == 0 or state["STEP_EPOCH"] or state["NCRISC_GO"] or state["TRISC_BOOT"] == 0 or state["SOFT_RESET"]:
      stuck.append((core, state))
    elif None in state.values(): unknown.append(core)
    else: idle += 1
  lines.append(f"  workers: {idle} idle, {len(stuck)} stuck, {len(unknown)} unknown")
  if unknown: lines.append("  unreadable: " + ", ".join(map(str, unknown)))
  for core, state in stuck[:max(0, max_workers)]:
    lines.append(f"  {core} {fields(state)}")
    before = errors
    counters = [f"{a:#x}={fmt(v)}" for a in range(KERNEL_CTRL, KERNEL_CTRL + 0x100, 4) if (v := read(core, a))]
    if errors > before: counters.append(f"{errors - before} unreadable")
    lines.append("    CB: " + (" ".join(counters) or "all zero"))
  if len(stuck) > max_workers: lines.append("  other stuck: " + ", ".join(str(c) for c, _ in stuck[max_workers:]))
  if errors: lines.append(f"  {errors} read errors (?)")
  return "\n".join(lines)
