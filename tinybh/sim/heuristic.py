from collections import Counter
from dataclasses import dataclass, field
from itertools import groupby
from math import ceil, fsum

from ..compiler.lower import InstPlan, SfpuPlan
from ..compiler.ir import MATH, PACK, UNPACK, Gather, KernelProgram, Multicast, Send, load_refs
from ..runtime.abi import DATA_BASE


@dataclass
class Worker:
  read: int = 0
  write: int = 0
  unpack: int = 0
  math: int = 0
  pack: int = 0
  ops: Counter = field(default_factory=Counter)

  @property
  def compute(self):
    return max(self.unpack, self.math, self.pack)


@dataclass(frozen=True)
class Transfer:
  op: int
  kind: str
  noc: int
  calls: int
  payload: int
  delivered: int
  banks: tuple[int, ...]
  duplicate_bytes: int
  busiest_leader_line: int
  cost: float
  # Isolated probe interval, including setup. Never sum these across a kernel.
  worker_cycles: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class Estimate:
  name: str
  workers: tuple[Worker, ...]
  transfers: tuple[Transfer, ...]
  scratch: int

  @property
  def bytes_read(self):
    return sum(w.read for w in self.workers)

  @property
  def bytes_written(self):
    return sum(w.write for w in self.workers)

  @property
  def score(self):
    return max(w.compute for w in self.workers) + fsum(t.cost for t in self.transfers)


def rank(candidates: dict[str, Estimate]) -> list[tuple[str, ...]]:
  def score(name):
    return candidates[name].score
  return [tuple(group) for _, group in groupby(sorted(candidates, key=score), score)]


# Card 1, 138 workers, one dense call each. Medians of per-launch extrema and median.
# boop-docs/results/noc/2026-12-26-p150-noc-card1.jsonl.gz, rd/tight or aligned, wr/1.
_DENSE = {
  "read": ((1417, 2150, 2998), (1663, 3579, 4864), (2086, 6369, 8386), (4090, 11287, 15481),
           (5545, 19543.5, 29666), (6789, 37446.5, 58454), (9358, 70976, 117274)),
  "write": ((1218, 1709.5, 2481), (1401, 2873, 3977), (2198, 5381, 7054), (3133, 9993, 13572),
            (3668, 19109, 26587), (7701, 35852, 51547), (14396, 69621, 101058)),
}


def _dense_cycles(kind, size):
  if 4096 <= size <= 256 * 1024:
    i = min(size.bit_length() - 13, 5)
    t = size / (4096 << i) - 1
    return tuple(a + t * (b - a) for a, b in zip(_DENSE[kind][i], _DENSE[kind][i+1]))


def _indices(v):
  if v.op == "index":
    yield v.arg
  for s in v.src:
    yield from _indices(s)


def _visits(op, regions, envs, values=(), leader=None):
  # Expand only indices needed for addresses, predicates or inner trip counts.
  scope = [(regions[max(k, ~k)], k < 0) for k in op.scope]
  exprs = [r.bound for r, _ in scope] + list(values)
  if any(load_refs(v) for v in exprs):
    raise ValueError(f"op {op.id}: L1-dependent control or addressing requires runtime data")
  needed = {i for v in exprs for i in _indices(v)}

  def walk(level, count):
    if level == len(scope):
      yield count
      return
    r, otherwise = scope[level]
    n = r.bound.evaluate(env)
    if r.index is None:
      if bool(n) != otherwise:
        yield from walk(level + 1, count)
    elif r.opener in needed:
      for j in range(n):
        env["index", r.opener] = j
        yield from walk(level + 1, count)
    elif n:
      yield from walk(level + 1, count * n)

  for cid, env in enumerate(envs):
    if leader is not None and not leader.evaluate(env):
      continue
    for count in walk(0, 1):
      yield cid, env, count


def _banks(load, addr, size, count):
  # fw/include/hw/topology.hpp, TT_DRAM_SWIZZLE. Every aligned group of 8 pages
  # contains one page from each bank, even when the XOR phase changes.
  while size:
    if addr % 32768 == 0 and size >= 32768:
      groups, size = divmod(size, 32768)
      for i in range(8):
        load[i] += groups * 4096 * count
      addr += groups * 32768
    else:
      page, off = divmod(addr, 4096)
      n = min(size, 4096 - off)
      load[(page ^ (page >> 5) ^ (page >> 9)) & 7] += n * count
      addr += n
      size -= n


def _copy(o, regions, envs, workers, bases):
  src, dst = o.src[0], o.dst[0]
  read = src.space == "DRAM"
  remote = src if read else dst
  group = o.arg if isinstance(o.arg, Multicast) else None
  kind = "multicast" if group else "read" if read else "write"
  size = remote.nbytes
  rows = remote.shape[0] if remote.row_pitch else 1
  base = bases.get(remote.id, 0)
  banks, lines, calls = [0] * 8, Counter(), Counter()
  seen = set()
  duplicate = delivered = 0
  dense = len(workers) == 138 and not group and rows == 1 and base % 32768 == 0
  for cid, env, count in _visits(o, regions, envs, (remote.offset,), group.leader if group else None):
    if group:
      delivered += count * size * group.peers.evaluate(env)
      # NoC0 responses turn into the leader's column, NoC1 into its row.
      lines[env["special", "y" if group.noc else "x"]] += count * size
    calls[cid] += count
    addr = base + remote.offset.evaluate(env) * remote.stride
    dense &= count == 1 and addr == base + cid * size
    if read:
      workers[cid].read += count * size
      duplicate += (count if addr in seen else count - 1) * size
      seen.add(addr)
    else:
      workers[cid].write += count * size
    for row in range(rows):
      _banks(banks, addr + row * remote.row_pitch * remote.stride, size // rows, count)
  total, most = sum(calls.values()), max(calls.values(), default=0)
  payload, line = total * size, max(lines.values(), default=0)
  # B/cycle. Dense slopes from card 1, rounded. Bank, NIU and link ceilings
  # from boop-docs/data/noc.json. Repeated starts incur a heuristic surcharge.
  rate = 310 if read else 345
  cost = max(payload / rate, max(banks) / 47.3, most * size / 61, line / 63) + duplicate / rate
  if group:
    cost += most * size / 63
  cycles = _dense_cycles(kind, size) if dense and most == 1 and total == len(workers) else None
  return Transfer(o.id, kind, o.role, total, payload, delivered, tuple(banks), duplicate, line, cost, cycles)


def _peer(o, regions, envs):
  a, size = o.arg, o.src[0].nbytes
  sent, received = Counter(), Counter()
  group = isinstance(a, Multicast)
  if group:
    pred, dest = a.leader, a.root_xy
  elif isinstance(a, Send):
    pred, dest = a.send_pred, a.peer_xy
  else:
    pred, dest = a.pred, a.root_xy
  for cid, env, count in _visits(o, regions, envs, (pred, *dest)):
    if pred.evaluate(env):
      sent[cid] += count
      if group:
        received[cid] += count * a.peers.evaluate(env)
      else:
        received[tuple(v.evaluate(env) for v in dest)] += count
  calls = sum(sent.values())
  busiest = max(sent.values(), default=0)
  if not group:
    busiest = max(busiest, max(received.values(), default=0))
  kind = "multicast_l1" if group else type(a).__name__.lower()
  return Transfer(o.id, kind, o.role, calls, calls*size, sum(received.values())*size, (), 0, 0, busiest*size/63)


def _issue(o):
  # MVMUL bodies already include all fidelity phases. SFPU bodies describe one lane group.
  plan = o.arg
  if not isinstance(plan, SfpuPlan) or plan.repeat is None:
    return len(plan.body)
  stride, drain, lane = plan.repeat
  x = o.dst[0]
  return (len(plan.body) + int(lane is not None)) * x.faces * ceil(max(x.rows, 4) / stride) + drain


def simulate(p: KernelProgram, *, params=None, bases=None) -> Estimate:
  if p.grid.shape != (14, 10) or p.grid.banks != 8 or p.grid.workers != 138:
    raise ValueError("only the 8-bank P150 grid is calibrated")
  if p.placement is None:
    p = p.lower(to="place")
  params = params or {}
  if set(params) != {name for name, _, _ in p.params}:
    raise ValueError(f"expected scalar parameters {[name for name, _, _ in p.params]}")
  scalars = {}
  for slot, (name, lo, hi) in enumerate(p.params):
    if type(params[name]) is not int or not lo <= params[name] <= hi:
      raise ValueError(f"{name} outside [{lo}, {hi}]")
    scalars["param", (slot, name)] = params[name]
  workers = tuple(Worker() for _ in range(p.cores))
  envs = [scalars | {("special", "id"): i, ("special", "x"): i // p.grid.rows, ("special", "y"): i % p.grid.rows}
          for i in range(p.cores)]
  regions = {o.id: o.arg for o in p.ops if o.kind in ("RANGE", "IF")}
  bases = bases or {}
  dram_ids = {x.id for x in (*p.inputs, *p.outputs) if x.space == "DRAM"}
  if bases.keys() - dram_ids or any(type(addr) is not int or addr < 0 for addr in bases.values()):
    raise ValueError("bases must map DRAM input/output ids to nonnegative byte addresses")
  transfers = []
  for o in p.ops:
    if o.dma:
      transfers.append(_copy(o, regions, envs, workers, bases))
    elif o.kind == "COPY" and isinstance(o.arg, (Multicast, Send, Gather)):
      transfers.append(_peer(o, regions, envs))
    elif isinstance(o.arg, InstPlan):
      issue = _issue(o)
      for cid, _, n in _visits(o, regions, envs):
        w = workers[cid]
        w.ops[o.kind] += n
        if o.role == UNPACK:
          w.unpack += n * issue
        elif o.role == PACK:
          w.pack += n * issue
        elif o.role == MATH:
          w.math += n * issue
    elif o.kind not in ("SYNC", "RANGE", "IF", "ELSE", "END"):
      raise NotImplementedError(f"unsupported operation {o.kind} {o.arg}")
  scratch = max((s.end for s in p.placement.values() if s.at >= DATA_BASE), default=DATA_BASE) - DATA_BASE
  return Estimate(p.name, workers, tuple(transfers), scratch)
