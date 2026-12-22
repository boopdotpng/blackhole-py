import itertools
from bisect import bisect_left
from tinybh.helpers import get_single_element
from tinybh.ir.ops import UOp, Ops, PatternMatcher, UPat
from tinybh.compiler.isa import ISARenderer, vdef, register_choices, LinearContext

# ops that participate in register allocation
REGALLOC_OPS = {Ops.CALL, Ops.BUFFER, Ops.RANGE, Ops.END}

class LinearScanRegallocContext:
  def __init__(self, ctx:LinearContext, uops:list[UOp], ren:ISARenderer):
    self.uops = uops = [u for u in uops if u.op in REGALLOC_OPS]
    self.ren = ren
    self.idx = itertools.count()

    # compute live ranges
    self.live_range: dict[UOp, list[int]] = {}
    self.defs = [register_choices(u, ren) for u in uops]
    self.uses = [tuple(vdef(s, ren) for s in u.src) for u in uops]
    choices = {p:rs for defs in self.defs for p,rs in defs.items()}
    lr = self.live_range
    loops: dict[int, int] = {} # the interval of each loop, from its RANGE to the last uop that reads that RANGE
    last_reader = {s:i for i,u in enumerate(uops) for s in u.src if s.op is Ops.RANGE}
    for idx in range(len(uops)):
      for v in self.defs[idx]:
        if not (lv:=lr.setdefault(v, [])) or lv[-1] != idx: lv.append(idx)
      for v in self.uses[idx]:
        if v is not None and (not (lv:=lr.setdefault(v, [])) or lv[-1] != idx): lv.append(idx)
    if last_reader:
      neg_s: list[int] = []
      span_e: list[int] = []
      for idx in range(len(uops) - 1, -1, -1):
        if neg_s:
          for v in self.defs[idx]:
            x = lr[v][-1]
            if (j:=bisect_left(neg_s, -x)) < len(neg_s) and x < span_e[j]: lr[v].append(span_e[j])
        if uops[idx].op is Ops.RANGE:
          e = loops[idx] = last_reader[uops[idx]]
          if e > idx:
            while span_e and span_e[-1] <= e: neg_s.pop(); span_e.pop()
            neg_s.append(-idx); span_e.append(e)
    loop_ends = set(loops.values())
    choices = ren.choices_in(choices, lr, uops)

    # allocate registers
    self.spills: dict[UOp, int] = {} # mapping from virtual to stack offset
    spill_regs: dict[UOp, UOp] = {} # spilled virtual -> physical reg class
    self.reals: dict[int, dict[UOp, UOp]] = {} # mapping from virtual to real at each program point
    self.insert_before: dict[int, list[tuple[UOp, UOp]]] = {} # fills to be inserted at each program point
    live: dict[UOp, UOp] = {} # mapping from virtual to real that's currently assigned to it
    live_inv: dict[UOp, UOp] = {} # reverse mapping from real to virtual
    live_ins: list[dict[UOp, UOp]] = [] # mapping from virtual to real at loop entry

    def set_live(v:UOp, r:UOp):
      if (old:=live.get(v)) is not None: live_inv.pop(old, None)
      if (prev:=live_inv.get(r)) is not None: live.pop(prev, None)
      live[v], live_inv[r] = r, v

    def pop_live(v:UOp) -> UOp:
      r = live.pop(v)
      live_inv.pop(r, None)
      return r

    def alloc(cons:tuple[UOp, ...], i:int) -> UOp:
      # allocate the best register. Registers not in live or not used again are free and have priority,
      # otherwise pick the one with the furthest next use. Regs that appear first in cons have priority in case of a tie
      assert cons, "no register choices"
      furthest = -1
      for r in cons:
        if (v:=live_inv.get(r)) is None: return r
        if (j:=bisect_left(lr[v], i)) == len(lr[v]): return pop_live(v)
        if lr[v][j] > furthest: furthest, victim = lr[v][j], v
      return pop_live(victim)

    # assign register to spilled virtual and record load to be emitted before current uop
    def fill(v:UOp, i:int, cons:tuple[UOp, ...]|None=None) -> UOp:
      r = alloc(cons if cons is not None else choices[v], i)
      spill_regs.setdefault(v, r)
      self.insert_before.setdefault(i, []).append((v, r))
      return r

    for i,u in enumerate(uops):
      # The branch still needs its operands *after* the backedge restores the loop header.
      restore = live_ins.pop() if i in loop_ends else {}
      for v,r in restore.items():
        if live.get(v) is not r: set_live(v, fill(v, i, (r,)))

      # allocate uses
      for v in self.uses[i]:
        if v is None: continue
        if v not in live: set_live(v, fill(v, i, tuple(r for r in choices[v] if r not in restore.values()) if restore else None))
        self.reals.setdefault(i, {})[v] = live[v]

      # allocate defs
      if self.defs[i]:
        for j,v in enumerate(self.defs[i]):
          if v not in live:
            cons = choices[v]
            # two address instructions (src is reused by def) can only coalesce reused src.
            # reused src goes first to get priority in case of a tiebreak
            if ren.is_two_address(u) and j == 0:
              uses = tuple(live.get(src) if src is not None else None for src in self.uses[i][int(u.op is Ops.CALL):])
              cons = ((uses[0],) if uses[0] in cons else ()) + tuple(r for r in cons if r not in uses)
            set_live(v, alloc(cons, i+1))
          self.reals.setdefault(i, {})[v] = live[v]

      # loop prologue, avoid loading inside the loop
      if u.op is Ops.RANGE:
        # we move to registers vars used in the loop sorted by next use, vars not used in the loop will not be reloaded in the epilogue
        loop_end = loops[i]
        used_in_loop = []
        for v in live.keys() | spill_regs.keys():
          lv = lr[v]
          if (j:=bisect_left(lv, i)) < len(lv) and lv[j] < loop_end: used_in_loop.append((lv[j] - i, lv[0], v))
        used_in_loop.sort(key=lambda t: (t[0], t[1], t[2].key))
        live_in: dict[UOp, UOp] = {}
        # Leave space for the final comparison, including values defined inside the loop.
        live_in_regs: set[UOp] = set()
        for v in sorted(dict.fromkeys(v for v in self.uses[loop_end] if v is not None), key=lambda v: len(choices[v])):
          live_in_regs.add(next(r for r in reversed(choices[v]) if r not in live_in_regs))
        for _, _, v in used_in_loop:
          if v in live and live[v] in live_in_regs and len(choices[v]) > 1: pop_live(v)
          if v not in live:
            if not (avail := tuple(r for r in choices[v] if r not in live_in_regs)): continue
            set_live(v, fill(v, i, avail))
          live_in[v] = r = live[v]
          live_in_regs.add(r)
        live_ins.append(live_in)

      if i in loop_ends:
        # a spilled var that only got a register inside the loop must be forced to reload from spill slot
        for v in list(live.keys()):
          if v in spill_regs and v not in restore: pop_live(v)

    # color spill slots by live interval (grouped by spill_class) so dead spill slots are reused
    free_slots: dict[object, list[tuple[int, int]]] = {}
    for v in sorted(spill_regs, key=lambda v: lr[v][0]):
      r = spill_regs[v]
      slots = free_slots.setdefault(ctx.spill_class(r), [])
      start, end = lr[v][0], lr[v][-1]
      if (hit := next((k for k, (e, _) in enumerate(slots) if e < start), None)) is not None:
        _, slot = slots[hit]
        slots[hit] = (end, slot)
      else:
        slot = ctx.assign_spill_slot(r)
        slots.append((end, slot))
      self.spills[v] = slot

def regalloc_rewrite(ctx:LinearScanRegallocContext, x:UOp):
  i = next(ctx.idx)
  # Match the rewritten sources to their original virtual registers.
  nx = x
  if (reals:=ctx.reals.get(i)):
    nx = x.replace(src=tuple(reals[v].cast(s.dtype) if v in reals else s for v,s in zip(ctx.uses[i], x.src, strict=True)))
  if (defs:=ctx.defs[i]):
    r = tuple(ctx.reals[i][v] for v in defs)
    nx = get_single_element(r).cast(nx.dtype) if nx.op is Ops.BUFFER else UOp.ins(nx.body.arg.code, nx.src_without_body, nx.dtype, *r)

  before = [ctx.ren.fill(ctx.spills[v], ctx.uops[ctx.live_range[v][0]], r) for v,r in ctx.insert_before.get(i, [])]
  after = [ctx.ren.spill(ctx.spills[v], nx) for v in defs if v in ctx.spills]

  return nx, before + [nx] + after

pm_regalloc_rewrite = PatternMatcher([
  (UPat(REGALLOC_OPS, name="x"), regalloc_rewrite),
])
