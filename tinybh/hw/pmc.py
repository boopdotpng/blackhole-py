"""Blackhole hardware performance counters (matches fw/src/lib.c fw_pmc and tt-llk perf_counters/blackhole.h)."""
from __future__ import annotations
import functools, struct
from dataclasses import dataclass
from tinybh.helpers import getenv, round_up

BASE, TABLE, MAX_BYTES = 0xffb12000, 0x5c00, 448
BLOCKS = {"FPU": (0x1c, 32), "UNPACK": (0x10, 8), "PACK": (0xf4, 16), "INSTRN": (4, 0), "L1": (0x34, 24)}
L1_PORTS = (
  "UNPACKER_0 UNPACKER_1_ECC TDMA_BUNDLE_0_RISC TDMA_BUNDLE_1_TRISC "
  "NOC_RING0_OUTGOING_0 NOC_RING0_OUTGOING_1 NOC_RING0_INCOMING_0 NOC_RING0_INCOMING_1",
  "PACKER_IF_0 UNPACKER1_EXT_IF_1 UNPACKER1_EXT_IF_2 UNPACKER1_EXT_IF_3 "
  "NOC_RING1_OUTGOING_0 NOC_RING1_OUTGOING_1 NOC_RING1_INCOMING_0 NOC_RING1_INCOMING_1",
  "UNPACKER1_EXT_IF_4 UNPACKER1_EXT_IF_5 UNPACKER1_EXT_IF_6 UNPACKER1_EXT_IF_7 "
  "NOC_RING0_OUTGOING_2 NOC_RING0_OUTGOING_3 NOC_RING0_INCOMING_2 NOC_RING0_INCOMING_3",
  "NOC_RING1_OUTGOING_2 NOC_RING1_OUTGOING_3 NOC_RING1_INCOMING_2 NOC_RING1_INCOMING_3 EXT_PACKER_2 EXT_PACKER_3 EXT_PACKER_4 EXT_PACKER_5",
  "EXT_PACKER_6 EXT_PACKER_7 PACKER_IF_1_TAG_SEARCH UNPACKER0_EXT_IF_1 UNPACKER0_EXT_IF_2 UNPACKER0_EXT_IF_3 UNPACKER0_EXT_IF_4 UNPACKER0_EXT_IF_5",
  "UNPACKER0_EXT_IF_6 UNPACKER0_EXT_IF_7")

# INSTRN 29/30 count explicit waits for source validity. Implicit
# data dependencies on a MVMUL can leave both at zero.
SHORT = {"MATH_INSTRN_AVAILABLE_1": "mathQ", "FPU": "FPU", "SFPU": "SFPU", "UNPACK0_BUSY_THREAD0": "unpackA", "UNPACK1_BUSY_THREAD0": "unpackB", "PACKER_BUSY": "pack",
         "WAITING_FOR_SRCA_VALID": "waitA", "WAITING_FOR_SRCB_VALID": "waitB", "L1_0_UNPACKER_0_GRANT": "L1 unpA", "L1_0_UNPACKER_1_ECC_GRANT": "L1 unpB"}

def counters(bank:int) -> dict[str, dict[int, str]]:
  if not 0 <= bank < len(L1_PORTS): raise ValueError("TT_PMC_L1 must be 0..5")
  instr = {3*i+t: f"{unit}_INSTRN_AVAILABLE_{t}" for i, unit in enumerate("CFG SYNC THCON - MOVE MATH UNPACK PACK".split())
           if unit != "-" for t in range(3)}
  instr.update({24+t: f"THREAD_STALLS_{t}" for t in range(3)})
  instr.update(enumerate(("WAITING_FOR_SRCA_CLEAR", "WAITING_FOR_SRCB_CLEAR", "WAITING_FOR_SRCA_VALID", "WAITING_FOR_SRCB_VALID"), 27))
  reasons = "THCON_IDLE UNPACK_IDLE PACK_IDLE MATH_IDLE NONZERO_SEM NONFULL_SEM MOVE_IDLE CFG_IDLE SFPU_IDLE".split()
  instr.update({31+9*t+i: f"WAITING_FOR_{reason}_{t}" for t in range(3) for i, reason in enumerate(reasons)})
  instr.update({256+8*t: f"THREAD_INSTRUCTIONS_{t}" for t in range(3)})
  instr[283] = "ANY_THREAD_STALL"
  l1 = {i: f"L1_{bank}_{port}" for i, port in enumerate(L1_PORTS[bank].split())}
  l1.update({256+i: n.removesuffix("_RISC").removesuffix("_TRISC") + "_GRANT" for i, n in l1.items()})
  return {"FPU": {0: "FPU", 1: "SFPU", 257: "MATH"},
          "UNPACK": {0: "MATH_SRC_DATA_READY", 1: "MATH_NOT_D2S_STALLED", 3: "MATH_INSTRN_STARTED", 4: "MATH_INSTRN_AVAILABLE",
                     5: "SRCB_WRITE_REQ", 6: "SRCA_WRITE_REQ", 7: "UNPACK0_BUSY_THREAD0", 8: "UNPACK1_BUSY_THREAD0",
                     9: "UNPACK0_BUSY_THREAD1", 10: "UNPACK1_BUSY_THREAD1", 259: "SRCB_WRITE_NOT_BLOCKED_OVR",
                     260: "SRCB_WRITE_NOT_BLOCKED_PORT", 261: "SRCA_WRITE_NOT_BLOCKED_OVR", 262: "SRCA_WRITE_NOT_BLOCKED_PORT",
                     263: "SRCA_WRITE_TID_EVEN", 264: "SRCB_WRITE_TID_EVEN", 265: "SRCA_WRITE_TID_ODD", 266: "SRCB_WRITE_TID_ODD"},
          "PACK": {11: "PACKER0_DEST_READ_REQ", 18: "PACKER_BUSY", 267: "DEST_READ_GRANTED_0", 271: "MATH_NOT_STALLED_DEST_WR_PORT",
                   272: "MATH_NOT_SCOREBOARD_STALLED"}, "INSTRN": instr, "L1": l1}

def row_bytes(names:tuple[str, ...]) -> int: return round_up(4 * (len(names) + 1), 64)

def selection(bank:int, requested:str) -> tuple[tuple[str, ...], bytes]:
  events_by_block = counters(bank)
  fields, refs = {}, {}
  for block, events in events_by_block.items():
    mode, out = BLOCKS[block]
    fields[block + "_CYCLES"] = mode | out << 8
    refs.update({name: block + "_CYCLES" for name in events.values()})
    fields.update({name: mode | (out + 4) << 8 | sel << 16 for sel, name in events.items()})
  l1 = events_by_block["L1"]
  default = ("FPU", "SFPU", "UNPACK0_BUSY_THREAD0", "UNPACK1_BUSY_THREAD0", "PACKER_BUSY",
             "WAITING_FOR_SRCA_VALID", "WAITING_FOR_SRCB_VALID", "MATH_INSTRN_AVAILABLE_1", l1[0], l1[256], l1[1], l1[257])
  names = tuple(fields) if requested == "all" else tuple(n.strip() for n in requested.split(",")) if requested else default
  if missing := set(names) - fields.keys(): raise ValueError(f"unknown TT counters {sorted(missing)}, available: {', '.join(fields)}")
  names = tuple(dict.fromkeys(x for n in names for x in (refs.get(n, n), n) if requested or x != "L1_CYCLES"))
  if row_bytes(names) > MAX_BYTES: raise ValueError("PMC selection exceeds the worker row size")
  return names, struct.pack(f"<{len(names) + 1}I", len(names), *(fields[n] for n in names))

def configure(iface) -> tuple[str, ...]:
  bank = getenv("TT_PMC_L1", 0)
  names, table = selection(bank, getenv("PMC_COUNTERS", ""))
  for core in iface.workers:
    iface.at(core, TABLE)[:len(table)] = table
    regs = iface.at(core, BASE, "I")
    regs[0x68 // 4] = 0
    regs[0x218 // 4] = (regs[0x218 // 4] & ~0x70) | (bank << 4)
    for mode, _ in BLOCKS.values():
      regs[mode // 4 - 1] = 0xffffffff
      regs[mode // 4] = regs[mode // 4 + 1] = 0
  return names

@dataclass(frozen=True)
class ProfileTTCounters:
  device: str
  name: str
  profile_key: bytes
  names: tuple[str, ...]
  rows: bytes
  def columns(self) -> dict[str, tuple[int, ...]]:
    n = len(self.names)
    return dict(zip(self.names, zip(*(struct.unpack_from(f"<{n}I", self.rows, i) for i in range(0, len(self.rows), row_bytes(self.names))))))

@functools.cache
def reference(name:str) -> str:
  if name.endswith("_GRANT"):
    return next((n for i in range(len(L1_PORTS)) for n in counters(i)["L1"].values()
                 if n.removesuffix("_RISC").removesuffix("_TRISC") + "_GRANT" == name), "")
  return next((f"{b}_CYCLES" for i in range(len(L1_PORTS)) for b, events in counters(i).items() if name in events.values()), "")

def clock_column(columns:dict) -> str: return next(n for n in columns if n.endswith("_CYCLES"))
