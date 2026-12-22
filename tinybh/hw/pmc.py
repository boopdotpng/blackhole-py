"""Blackhole debug performance counters. Selects follow tt-llk tools/include/perf_counters/blackhole.h.
Each block counts all its events simultaneously. L1 sees one group of up to eight ports per run."""
from __future__ import annotations
import functools, re, struct
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable
from tinybh.helpers import ProfileEvent, ansistrip, getenv, round_up
from tinybh.hw.program import GRID_ROWS, Grid

BASE, TABLE, MAX_BYTES = 0xffb12000, 0x5c00, 448  # lib.c fw_pmc, hw.h
# REG1 offset, OUT_L offset from BASE+0x100. OUT_H (+4) is the selected event, OUT_L the reference cycles.
BLOCKS = {"FPU":(0x1c,32), "UNPACK":(0x10,8), "PACK":(0xf4,16), "INSTRN":(4,0), "L1":(0x34,24)}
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

def counters(bank:int) -> dict[str,dict[int,str]]:
  if not 0 <= bank < len(L1_PORTS): raise ValueError("TT_PMC_L1 must be 0..5")
  instr = {3*i+t:f"{unit}_INSTRN_AVAILABLE_{t}" for i,unit in enumerate("CFG SYNC THCON - MOVE MATH UNPACK PACK".split())
           if unit != "-" for t in range(3)}
  instr.update({24+t:f"THREAD_STALLS_{t}" for t in range(3)})
  instr.update(enumerate(("WAITING_FOR_SRCA_CLEAR","WAITING_FOR_SRCB_CLEAR","WAITING_FOR_SRCA_VALID","WAITING_FOR_SRCB_VALID"),27))
  reasons = "THCON_IDLE UNPACK_IDLE PACK_IDLE MATH_IDLE NONZERO_SEM NONFULL_SEM MOVE_IDLE CFG_IDLE SFPU_IDLE".split()
  instr.update({31+9*t+i:f"WAITING_FOR_{reason}_{t}" for t in range(3) for i,reason in enumerate(reasons)})
  instr.update({256+8*t:f"THREAD_INSTRUCTIONS_{t}" for t in range(3)})
  instr[283] = "ANY_THREAD_STALL"
  l1 = {i:f"L1_{bank}_{port}" for i,port in enumerate(L1_PORTS[bank].split())}
  l1.update({256+i:n.removesuffix("_RISC").removesuffix("_TRISC")+"_GRANT" for i,n in l1.items()})
  return {"FPU":{0:"FPU", 1:"SFPU", 257:"MATH"},
          "UNPACK":{0:"MATH_SRC_DATA_READY", 1:"MATH_NOT_D2S_STALLED", 3:"MATH_INSTRN_STARTED", 4:"MATH_INSTRN_AVAILABLE",
                    5:"SRCB_WRITE_REQ", 6:"SRCA_WRITE_REQ", 7:"UNPACK0_BUSY_THREAD0", 8:"UNPACK1_BUSY_THREAD0",
                    9:"UNPACK0_BUSY_THREAD1", 10:"UNPACK1_BUSY_THREAD1", 259:"SRCB_WRITE_NOT_BLOCKED_OVR",
                    260:"SRCB_WRITE_NOT_BLOCKED_PORT", 261:"SRCA_WRITE_NOT_BLOCKED_OVR", 262:"SRCA_WRITE_NOT_BLOCKED_PORT",
                    263:"SRCA_WRITE_TID_EVEN", 264:"SRCB_WRITE_TID_EVEN", 265:"SRCA_WRITE_TID_ODD", 266:"SRCB_WRITE_TID_ODD"},
          "PACK":{11:"PACKER0_DEST_READ_REQ", 18:"PACKER_BUSY", 267:"DEST_READ_GRANTED_0", 271:"MATH_NOT_STALLED_DEST_WR_PORT",
                  272:"MATH_NOT_SCOREBOARD_STALLED"}, "INSTRN":instr, "L1":l1}

def row_bytes(names:tuple[str, ...]) -> int: return round_up(4*(len(names)+1), 64)

def selection(bank:int, requested:str) -> tuple[tuple[str, ...],bytes]:
  events_by_block = counters(bank)
  fields, refs = {}, {}
  for block,events in events_by_block.items():
    mode, out = BLOCKS[block]
    fields[block+"_CYCLES"] = mode | out<<8
    refs.update({name:block+"_CYCLES" for name in events.values()})
    fields.update({name:mode | (out+4)<<8 | sel<<16 for sel,name in events.items()})
  # One cache line per worker, including reference cycles. L1 grants use requests as their denominator.
  l1 = events_by_block["L1"]
  default = ("FPU","SFPU","UNPACK0_BUSY_THREAD0","UNPACK1_BUSY_THREAD0","PACKER_BUSY",
             "WAITING_FOR_SRCA_VALID","WAITING_FOR_SRCB_VALID",l1[0],l1[256],l1[1],l1[257])
  names = tuple(fields) if requested == "all" else tuple(n.strip() for n in requested.split(",")) if requested else default
  if missing:=set(names)-fields.keys(): raise ValueError(f"unknown TT counters {sorted(missing)}, available: {', '.join(fields)}")
  names = tuple(dict.fromkeys(x for n in names for x in (refs.get(n,n), n) if requested or x != "L1_CYCLES"))
  assert row_bytes(names) <= MAX_BYTES
  return names, struct.pack(f"<{len(names)+1}I", len(names), *(fields[n] for n in names))

def configure(iface) -> tuple[str, ...]:
  bank = getenv("TT_PMC_L1", 0)
  names, table = selection(bank, getenv("PMC_COUNTERS", ""))
  for core in iface.workers:
    iface.at(core, TABLE)[:len(table)] = table
    regs = iface.at(core, BASE, 'I')
    regs[0x68//4] = 0
    regs[0x218//4] = (regs[0x218//4] & ~0x70) | (bank<<4)
    for mode,_ in BLOCKS.values():
      regs[mode//4-1] = 0xffffffff
      regs[mode//4] = regs[mode//4+1] = 0
  return names

@dataclass(frozen=True)
class ProfileTTCounters(ProfileEvent):
  device:str
  name:str
  profile_key:bytes
  names:tuple[str, ...]
  rows:bytes
  def columns(self) -> dict[str, tuple[int, ...]]:
    """A count of each worker, by counter"""
    n = len(self.names)
    return dict(zip(self.names, zip(*(struct.unpack_from(f"<{n}I", self.rows, i) for i in range(0, len(self.rows), row_bytes(self.names))))))

def unpack(e:ProfileTTCounters, compact:bool=False) -> dict:
  """Totals and expandable worker rows. Normalize busy cycles against their own block, never an event count."""
  columns = e.columns()
  rows = []
  if columns and (cycles:=columns[clock_column(columns)]):
    order = sorted(range(len(cycles)), key=cycles.__getitem__, reverse=True)
    rows.append(["Worker cycles (max)", max(cycles), {"cols":["Worker","X","Y","Cycles","Gap"],
                 "rows":[(i,*divmod(i,GRID_ROWS),cycles[i],cycles[order[0]]-cycles[i]) for i in order]}])
  def pct(v,c): return f"{100*v/c:.2f}%" if c else "n/a"
  def ratio(name, ref, label="Cycles"):
    if name not in columns or not (counts:=columns.get(ref)) or not sum(counts): return
    vals = columns[name]
    rows.append([name+" %",pct(sum(vals),sum(counts)),{"cols":["Worker","X","Y","Count",label,"Ratio"],
                 "rows":[(i,*divmod(i,GRID_ROWS),v,c,pct(v,c)) for i,(v,c) in enumerate(zip(vals,counts))]}])
  for block,names in (("FPU",("FPU","SFPU","MATH")), ("UNPACK",("UNPACK0_BUSY_THREAD0","UNPACK1_BUSY_THREAD0")),
                      ("PACK",("PACKER_BUSY",)), ("INSTRN",("WAITING_FOR_SRCA_VALID","WAITING_FOR_SRCB_VALID",
                                                           "WAITING_FOR_SRCA_CLEAR","WAITING_FOR_SRCB_CLEAR"))):
    for name in names: ratio(name, block+"_CYCLES")
  for name in columns:
    if name.startswith("L1_") and not name.endswith(("_GRANT","_CYCLES")):
      ratio(name.removesuffix("_RISC").removesuffix("_TRISC")+"_GRANT", name, "Requests")
  raw = [[name, sum(vals), {"cols":["Worker","X","Y","Value"], "rows":[(i,*divmod(i,GRID_ROWS),v) for i,v in enumerate(vals)]}]
         for name,vals in columns.items()]
  if compact and rows: rows.append(["Raw counters",len(raw),{"cols":["Name","Sum"],"rows":raw}])
  else: rows.extend(raw)
  return {"cols":["Name","Total"], "rows":rows}

# ***** all kernels in one table *****

SHORT = {"FPU":"FPU", "SFPU":"SFPU", "UNPACK0_BUSY_THREAD0":"unpackA", "UNPACK1_BUSY_THREAD0":"unpackB", "PACKER_BUSY":"pack",
         "WAITING_FOR_SRCA_VALID":"waitA", "WAITING_FOR_SRCB_VALID":"waitB", "L1_0_UNPACKER_0_GRANT":"L1 unpA", "L1_0_UNPACKER_1_ECC_GRANT":"L1 unpB"}
@functools.cache
def reference(name:str) -> str:
  """What a count is a share of: its block's cycles, for a grant the requests"""
  if name.endswith("_GRANT"):
    return next((n for i in range(len(L1_PORTS)) for n in counters(i)["L1"].values()
                 if n.removesuffix("_RISC").removesuffix("_TRISC")+"_GRANT" == name), "")
  return next((f"{b}_CYCLES" for i in range(len(L1_PORTS)) for b,events in counters(i).items() if name in events.values()), "")

def clock_column(columns:dict) -> str:
  return next(n for n in columns if n.endswith("_CYCLES"))

def grid(e:ProfileTTCounters) -> dict:
  """Metric vectors in firmware order. Worker x,y is x*height+y, missing workers are inactive."""
  cols = e.columns()
  cycles = cols[clock_column(cols)]
  slowest = max(cycles)
  metrics = {"cycles":cycles, "gap":[slowest-c for c in cycles]}
  for name,vals in cols.items():
    if name not in SHORT and not name.endswith("_GRANT"): continue
    if counts:=cols.get(reference(name)):
      metrics[SHORT.get(name, name)+" %"] = [round(100*v/c, 2) if c else None for v,c in zip(vals, counts)]
  return {"width":Grid().cols, "height":GRID_ROWS, "metrics":metrics}

def aggregate(es:list[ProfileTTCounters], short:bool=False) -> dict:
  """Time is set by the last worker. Pool counts before dividing, even across different worker counts."""
  cycles, cores, totals, refs = [], 0, defaultdict(int), defaultdict(int)
  for e in es:
    cols = e.columns()
    clock = cols[clock_column(cols)]
    cycles.append(max(clock))
    cores = max(cores, len(clock))
    for n,vals in cols.items():
      if n.endswith("_CYCLES") or (short and n not in SHORT) or n+"_GRANT" in cols: continue
      if (ref:=reference(n)) in cols:
        totals[n] += sum(vals)
        refs[n] += sum(cols[ref])
  return {"launches":len(es), "cores":cores, "cycles":sum(cycles)//len(es), "total":sum(cycles),
          **{SHORT.get(n,n)+" %":round(100*v/refs[n], 1) if refs[n] else None for n,v in totals.items()}}

def summarize(events:Iterable[ProfileEvent], kernel:str="") -> list[dict]:
  """One row per matching kernel, longest first."""
  runs:dict[str, list[ProfileTTCounters]] = defaultdict(list)
  for e in events:
    if isinstance(e, ProfileTTCounters) and (not kernel or re.search(kernel, ansistrip(e.name), re.IGNORECASE)): runs[ansistrip(e.name)].append(e)
  short = len({n for es in runs.values() for e in es for n in e.names if not n.endswith("_CYCLES")}) > 12
  return sorted(({"kernel":name, **aggregate(es, short)} for name,es in runs.items()), key=lambda r:-r["total"])

def launches(events:list[ProfileTTCounters], limit:int=50, lazy:bool=False) -> dict:
  """One kernel's launches, the longest first, each with its workers' counts"""
  short = len(events[0].names) > 17
  every = aggregate(events, short)
  rows = sorted(((aggregate([e], short), i, e) for i,e in enumerate(events)), key=lambda r: -r[0]["cycles"])
  shares = [k for k in every if k.endswith(" %")]
  def row(name:str, r:dict) -> list: return [name, r["cycles"], *("-" if r.get(k) is None else f"{r[k]}%" for k in shares)]
  return {"count":len(events), "cols":["launch", "cycles", *(k.removesuffix(" %") for k in shares)],
          "rows":[row(f"all {len(events)}", every), *([*row(f"{i+1}", r), {"launch":i} if lazy else unpack(e, compact=True)] for r,i,e in rows[:limit])]}

def wall_time(cycles:int) -> str:
  us = cycles / 1350.0
  return f"{us:.2f} us" if us < 1000 else f"{us/1000:.2f} ms"

def table(rows:list[dict], limit:int=0, timing:bool=False) -> str:
  shares = list(dict.fromkeys(k for r in rows for k in r if k.endswith(" %")))
  total, width = sum(r["total"] for r in rows), max(len(r["kernel"]) for r in rows)
  out = [f"{'kernel':{width}}  launches  cores     cycles" + ("     avg time" if timing else "") + "   time %" + "".join(f"  {k:>7}" for k in shares)]
  for r in rows[:limit or None]:
    out.append(f"{r['kernel']:{width}}  {r['launches']:8d}  {r['cores']:5d}  {r['cycles']:9d}" +
               (f"  {wall_time(r['cycles']):>11}" if timing else "") + f"  {100*r['total']/(total or 1):6.1f}%" +
               "".join(f"  {'-' if (v:=r.get(k)) is None else v:>{max(7, len(k))}}" for k in shares))
  if limit and len(rows) > limit: out.append(f"and {len(rows)-limit} more kernels")
  return "\n".join(out)
def summary(events:Iterable[ProfileEvent]) -> str:
  return table(rows, 30) if (rows:=summarize(events)) else "PMC: no kernel was launched"
