"""Minimal Stage-4 IR safety & no-hang verifier (`check_safe`, `check_safe_program`)."""
from __future__ import annotations
from collections import deque
from typing import Any
from tinybh.compiler.ir import (
  ALU, BRISC, MATH, NCRISC, UNPACK, Barrier, Gather, KernelProgram, Multicast, Op,
  RemoteRead, Send, Store, Val, _iter_vals, has_state, load_refs, op_load_refs, opener_of,
)
from tinybh.runtime.abi import CTRL_MAX, DATA_BASE, DST_F32_FACES, KERNEL_CTRL, L1_END, RECT_ALL

_I32_MIN, _I32_MAX, _DST_ROWS, _MAX_SEMS, _MAX_SEM, _DVALID_SKEW, _NIU = -(1 << 31), (1 << 31) - 1, DST_F32_FACES * 16, 8, 15, 2, 1 << 24

def _fail(p: KernelProgram, op_id: int, rule: str, msg: str):
  origin = next((o.origin for o in p.ops if o.id == op_id and o.origin), p.name) if op_id != -1 else p.name
  raise ValueError(f"SAFETY [{rule}] {origin}: {msg}")

def _core_only(v: Val) -> bool: return v.op in ("const", "special") or (v.op not in ("param", "index", "load_l1", "state", "result") and all(map(_core_only, v.src)))
def _uniform(v: Val) -> bool: return v.op in ("const", "param", "index") or (v.op not in ("special", "load_l1", "state", "result") and all(map(_uniform, v.src)))

def _same(a: Val, b: Val) -> bool:
  if a is b: return True
  if a.op != b.op or len(a.src) != len(b.src): return False
  if a.op == "load_l1": return a.arg.id == b.arg.id and a.arg.stride == b.arg.stride and _same(a.arg.offset, b.arg.offset) and _same(a.src[0], b.src[0])
  return a.arg == b.arg and all(_same(x, y) for x, y in zip(a.src, b.src))

def _eval(v: Val, cid: int, cx: int, cy: int, env: dict[int, int] | None = None) -> int | None:
  if v.op == "const": return v.arg
  if v.op == "special": return cid if v.arg == "id" else cx if v.arg == "x" else cy if v.arg == "y" else None
  if v.op == "index": return None if env is None else env.get(v.arg)
  if v.op in ("param", "load_l1", "state", "result"): return None
  xs = [_eval(s, cid, cx, cy, env) for s in v.src]
  if any(x is None for x in xs) or (v.op in ("div", "rem") and xs[1] == 0) or (v.op in ("sll", "sra") and xs[1] < 0): return None
  return int(ALU[v.op](*xs))

def _mut_ex(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
  return next((x == ~y for x, y in zip(a, b) if x != y), False)

def _trips(scope: tuple[int, ...], by_id: dict[int, Op]) -> int:
  t = 1
  for k in scope:
    if k >= 0 and (op := by_id.get(k)) is not None and op.kind == "RANGE": t *= op.arg.bound.vmax
  return t

# **** 1. Regions & 2. DValid ****

def _check_stack(ops) -> bool:
  st: list[tuple[int, bool]] = []
  for o in ops:
    if o.kind == "RANGE":
      if not (0 <= o.arg.bound.vmin <= o.arg.bound.vmax <= _I32_MAX): return False
      st.append((o.arg.opener, True))
    elif o.kind == "IF": st.append((o.arg.opener, False))
    elif o.kind == "ELSE":
      if not st or st[-1][1] or st[-1][0] != o.arg.opener: return False
      st[-1] = (~o.arg.opener, False)
    elif o.kind == "END":
      if not st or opener_of(st[-1][0]) != o.arg.opener: return False
      st.pop()
  return not st

def _check_regions_and_dvalid(p: KernelProgram):
  if not (0 < p.cores <= p.grid.workers and p.grid.cols > 0 and p.grid.rows > 0): _fail(p, -1, "regions", f"invalid cores={p.cores}")
  if len(p.streams) != 5 or len({o.id for o in p.ops}) != len(p.ops): _fail(p, -1, "regions", "invalid streams or duplicate op ID")
  if not _check_stack(p.ops) or any(not _check_stack(st) for st in p.streams): _fail(p, -1, "regions", "unbalanced regions or invalid loop bound")
  b = {"A": None, "B": None}
  for o in p.ops:
    if o.kind == "UNPACK" and o.dst and (sp := o.dst[0].space) in b:
      if b[sp] is not None: _fail(p, o.id, "dvalid", f"double UNPACK into Src{sp}")
      b[sp] = o.dst[0].id
    elif o.kind == "FPU":
      if o.arg.kind in ("widen", "widen_b"):
        sp = "A" if o.arg.kind == "widen" else "B"
        if not o.src or b[sp] != o.src[0].id: _fail(p, o.id, "dvalid", f"{o.arg.kind} missing Src{sp} token")
        b[sp] = None
      else:
        for s in o.src:
          if s.space in b and b[s.space] != s.id: _fail(p, o.id, "dvalid", f"missing Src{s.space} token")
        rel = int(getattr(o.arg, "release", 0))
        if rel & 1: b["A"] = None
        if rel & 2: b["B"] = None
    elif o.kind in ("RANGE", "IF", "ELSE", "END") and (b["A"] is not None or b["B"] is not None):
      _fail(p, o.id, "dvalid", "SrcA/SrcB token held across region boundary")
  if b["A"] is not None or b["B"] is not None: _fail(p, -1, "dvalid", "unconsumed SrcA/SrcB DValid token at exit")

# **** 3. Interval & Memory Bounds ****

def _check_bounds(p: KernelProgram, coords: list[tuple[int, int, int]], by_id: dict[int, Op]):
  ctrl = max([KERNEL_CTRL, *(o.arg.slot + 16 for o in p.ops if o.kind == "SYNC" and o.arg.via != "sem")])
  if any(isinstance(o.arg, RemoteRead) for o in p.ops): ctrl += 16
  for o in p.ops:
    if o.kind == "COMM" and isinstance(o.arg, (Barrier, Multicast, Send, Gather)): ctrl += 32
    elif o.kind == "DMA" and isinstance(o.arg, Multicast):
      ctrl += 16 * (1 + (p.placement[o.dst[0].id].depth if o.dst and o.dst[0].id in p.placement else 1))
  if ctrl > KERNEL_CTRL + CTRL_MAX: _fail(p, -1, "bounds", "KERNEL_CTRL usage exceeds limit")

  root_sp = {m.id: m.space for o in p.ops for m in (*o.dst, *o.src)} | {m.id: m.space for m in (*p.inputs, *p.outputs, *p.scratch)}
  root_nb = {m.id: m.nbytes for m in (*p.inputs, *p.outputs, *p.scratch)}
  for o in p.ops:
    for m in o.dst: root_nb.setdefault(m.id, m.nbytes)
  for vid, s in p.placement.items():
    sp = root_sp.get(vid, "L1")
    if sp == "L1" and s.output is None and not (DATA_BASE <= s.at and s.end <= p.l1_limit <= L1_END):
      _fail(p, -1, "bounds", f"L1 slot %{vid} [{s.at:#x}..{s.end:#x}) outside [{DATA_BASE:#x}..{p.l1_limit:#x}]")
    if sp == "Dst" and s.end > _DST_ROWS: _fail(p, -1, "bounds", f"Dst slot %{vid} end {s.end} > {_DST_ROWS}")

  def eval_iv(v: Val, idxb: dict[int, tuple[int, int]], rbnds: dict[int, Val], env: list[tuple[Val, int, int]], d: int = 64) -> tuple[int, int] | None:
    if d <= 0: return None
    res: tuple[int, int] | None = None
    if _core_only(v):
      cc = [(ev, lo, hi) for ev, lo, hi in env if _core_only(ev)]
      xs_all = [x for cid, cx, cy in coords if (x := _eval(v, cid, cx, cy)) is not None]
      if len(xs_all) != len(coords): return None
      xs_cond = [x for (cid, cx, cy), x in zip(coords, xs_all) if all((e := _eval(ev, cid, cx, cy)) is None or lo <= e <= hi for ev, lo, hi in cc)]
      xs = xs_cond or xs_all
      res = (min(xs), max(xs))
    elif v.op == "param" and 0 <= v.arg[0] < len(p.params):
      lo, hi = p.params[v.arg[0]][1], p.params[v.arg[0]][2]
      if _I32_MIN <= lo <= hi <= _I32_MAX: res = (lo, hi)
    elif v.op == "index": res = idxb.get(v.arg)
    elif v.op == "load_l1":
      if eval_iv(v.arg.offset, idxb, rbnds, env, d - 1) and eval_iv(v.src[0], idxb, rbnds, env, d - 1): res = (_I32_MIN, _I32_MAX)
    elif v.op == "state": res = (_I32_MIN, _I32_MAX) if v.arg[0] in idxb else None
    elif v.op == "result": res = (_I32_MIN, _I32_MAX)
    elif v.op == "clamp":
      xs = [eval_iv(s, idxb, rbnds, env, d - 1) for s in v.src]
      if all(xs) and xs[1][1] <= xs[2][0]: res = (max(xs[1][0], min(xs[2][1], xs[0][0])), min(xs[2][1], max(xs[1][0], xs[0][1])))
    elif v.op == "select" and (c := eval_iv(v.src[0], idxb, rbnds, env, d - 1)):
      if c[0] == c[1]: res = eval_iv(v.src[1] if c[0] else v.src[2], idxb, rbnds, env, d - 1)
      else:
        et, ef = env + extract_c(v.src[0], idxb, rbnds, env, False, d - 1), env + extract_c(v.src[0], idxb, rbnds, env, True, d - 1)
        if (t := eval_iv(v.src[1], idxb, rbnds, et, d - 1)) and (f := eval_iv(v.src[2], idxb, rbnds, ef, d - 1)):
          cond, thi = v.src[0], t[1]
          while cond.op == "and": cond = cond.src[1]
          if cond.op == "slt" and _same(cond.src[0], v.src[1]) and (r := eval_iv(cond.src[1], idxb, rbnds, et, d - 1)):
            step = v.src[1].src[1].arg if v.src[1].op == "mul" and v.src[1].src[1].op == "const" and v.src[1].src[1].arg > 0 else 1
            thi = min(thi, ((r[1] - 1) // step) * step)
          res = (min(t[0], f[0]), max(thi, f[1]))
    elif len(v.src) == 2 and (a := eval_iv(v.src[0], idxb, rbnds, env, d - 1)) and (b := eval_iv(v.src[1], idxb, rbnds, env, d - 1)):
      alo, ahi, blo, bhi = *a, *b
      if v.op == "add":
        lo, hi = alo + blo, ahi + bhi
        for ce, idxv in ((v.src[0], v.src[1]), (v.src[1], v.src[0])):
          if idxv.op == "index" and _core_only(ce) and (bnd := rbnds.get(idxv.arg)) is not None and _core_only(bnd):
            xs = [(s, s + bn - 1) for cid, cx, cy in coords if (s := _eval(ce, cid, cx, cy)) is not None and (bn := _eval(bnd, cid, cx, cy)) is not None and bn > 0]
            if xs: lo, hi = max(lo, min(x[0] for x in xs)), min(hi, max(x[1] for x in xs))
        if v.src[1].op == "index" and (bnd := rbnds.get(v.src[1].arg)) is not None and bnd.op == "sub" and _same(bnd.src[1], v.src[0]):
          if (m := eval_iv(bnd.src[0], idxb, rbnds, env, d - 1)): hi = min(hi, m[1] - 1)
        res = (lo, hi)
      elif v.op == "sub": res = (alo - bhi, ahi - blo)
      elif v.op == "mul": ps = (alo * blo, alo * bhi, ahi * blo, ahi * bhi); res = (min(ps), max(ps))
      elif v.op == "div": res = (alo // bhi, ahi // blo) if alo >= 0 and blo > 0 else None
      elif v.op == "rem": res = (0, min(ahi, bhi - 1)) if alo >= 0 and blo > 0 else None
      elif v.op == "slt": res = (1, 1) if ahi < blo else (0, 0) if alo >= bhi else (0, 1)
      elif v.op in ("eq", "ne"):
        eq = (1, 1) if alo == ahi == blo == bhi else (0, 0) if ahi < blo or bhi < alo else (0, 1)
        res = eq if v.op == "eq" else (1 - eq[1], 1 - eq[0])
      elif v.op in ("and", "or", "xor"):
        res = (_I32_MIN, _I32_MAX) if min(alo, blo) < 0 else (0, min(ahi, bhi) if v.op == "and" else (1 << max(ahi, bhi).bit_length()) - 1)
      elif v.op in ("sll", "sra") and 0 <= blo <= bhi < 32:
        ps = [int(ALU[v.op](x, y)) for x in a for y in b]; res = (min(ps), max(ps))
      if res is not None and (res[0] < _I32_MIN or res[1] > _I32_MAX): res = (_I32_MIN, _I32_MAX) if has_state(v) else None
    if res is None: return None
    lo, hi = res
    for ev, elo, ehi in env:
      if _same(ev, v) and max(lo, elo) <= min(hi, ehi): lo, hi = max(lo, elo), min(hi, ehi)
    return (lo, hi)

  def extract_c(pred: Val, idxb, rbnds, env, neg: bool, d: int) -> list[tuple[Val, int, int]]:
    if d <= 0: return []
    if pred.op == "xor" and pred.src[0].op == "slt" and pred.src[1].op == "const" and pred.src[1].arg == 1:
      return extract_c(pred.src[0], idxb, rbnds, env, not neg, d - 1)
    if not neg and pred.op == "and": return extract_c(pred.src[0], idxb, rbnds, env, False, d - 1) + extract_c(pred.src[1], idxb, rbnds, env, False, d - 1)
    if len(pred.src) != 2 or not (a := eval_iv(pred.src[0], idxb, rbnds, env, d - 1)) or not (b := eval_iv(pred.src[1], idxb, rbnds, env, d - 1)): return []
    if pred.op == "slt":
      if neg: return [(pred.src[0], b[0], a[1]), (pred.src[1], b[0], a[1])]
      step = pred.src[0].src[1].arg if pred.src[0].op == "mul" and pred.src[0].src[1].op == "const" and pred.src[0].src[1].arg > 0 else 1
      return [(pred.src[0], a[0], ((b[1] - 1) // step) * step), (pred.src[1], a[0] + 1, b[1])]
    if (pred.op == "eq" and not neg) or (pred.op == "ne" and neg):
      out = [(pred.src[0], b[0], b[1]), (pred.src[1], a[0], a[1])]
      if not neg and b == (0, 0) and pred.src[0].op == "div" and (dv := eval_iv(pred.src[0].src[1], idxb, rbnds, env, d - 1)):
        out.append((pred.src[0].src[0], 0, dv[1] - 1))
      return out
    return []

  scope_ctx: dict[tuple[int, ...], tuple[dict[int, tuple[int, int]], dict[int, Val], list[tuple[Val, int, int]]]] = {}
  def ctx_for(sc: tuple[int, ...]):
    if sc in scope_ctx: return scope_ctx[sc]
    idxb, rbnds, env = {}, {}, []
    for k in sc:
      if (op := by_id.get(opener_of(k))) is None: return None
      if op.kind == "RANGE":
        if k < 0 or (b := eval_iv(op.arg.bound, idxb, rbnds, env)) is None or not (0 <= b[0] <= b[1] <= _I32_MAX): return None
        idxb[op.id], rbnds[op.id] = (0, max(0, b[1] - 1)), op.arg.bound
      elif op.kind == "IF": env = env + extract_c(op.arg.bound, idxb, rbnds, env, k < 0, 64)
      else: return None
    return scope_ctx.setdefault(sc, (idxb, rbnds, env))

  def check_val(v: Val, idxb, rbnds, env) -> bool:
    if (iv := eval_iv(v, idxb, rbnds, env)) is None or not (v.vmin <= iv[0] <= iv[1] <= v.vmax): return False
    for lv in (u for u in v.walk() if u.op == "load_l1"):
      if any((siv := eval_iv(s, idxb, rbnds, env)) is None or not (s.vmin <= siv[0] <= siv[1] <= s.vmax) for s in (lv.arg.offset, lv.src[0])): return False
      nb = root_nb.get(lv.arg.id, 0)
      if nb < 4 or lv.arg.offset.vmin < 0 or lv.src[0].vmin < 0 or lv.arg.offset.vmax * (lv.arg.stride // 4) + lv.src[0].vmax >= nb // 4: return False
    return True

  for o in p.ops:
    if (ctx := ctx_for(o.scope)) is None: _fail(p, o.id, "bounds", f"invalid scope context on op #{o.id}")
    idxb, rbnds, env = ctx
    vs = [m.offset for m in (*o.src, *o.dst)]
    if o.kind == "RANGE": vs.extend((o.arg.bound, *o.arg.scalars))
    elif o.kind not in ("ELSE", "END"): vs.extend(_iter_vals(o.arg))
    if any(not check_val(v, idxb, rbnds, env) for v in vs): _fail(p, o.id, "bounds", f"unsound scalar bounds or OOB load_l1 on op #{o.id}")
    if o.kind == "RANGE" and o.arg.test is not None:
      if (b := eval_iv(o.arg.bound, idxb, rbnds, env)) is None or not (0 <= b[0] <= b[1] <= _I32_MAX): _fail(p, o.id, "bounds", "invalid while bound")
      tv_reads = {m.id for m in load_refs(o.arg.test)}
      if any(o.id in o2.scope and any(d.id in tv_reads for d in o2.dst) for o2 in p.ops): _fail(p, o.id, "bounds", "while test reads mutated buffer")
      if not check_val(o.arg.test, {**idxb, o.id: (0, max(0, b[1] - 1))}, {**rbnds, o.id: o.arg.bound}, env): _fail(p, o.id, "bounds", "unsound while test")
    for m in (*o.src, *o.dst):
      nb = root_nb.get(m.id, 0)
      if m.faces <= 0 or m.nbytes <= 0 or m.nbytes % m.faces or m.offset.vmin < 0 or (m.offset.vmax + m.faces) * (m.nbytes // m.faces) > nb:
        _fail(p, o.id, "bounds", f"OOB MemRef {m} on op #{o.id}")
    if o.kind == "SCALAR" and isinstance(o.arg, Store):
      d = o.dst[0] if o.dst else None
      nb = root_nb.get(d.id, 0) if d else 0
      if d is None or d.space != "L1" or nb < 4 or d.offset.vmin < 0 or o.arg.index.vmin < 0 or d.offset.vmax * (d.nbytes // d.faces // 4) + o.arg.index.vmax >= nb // 4:
        _fail(p, o.id, "bounds", f"OOB scalar store on op #{o.id}")

# **** 4. SYNC & Cross-Scope KPN Deadlock Freedom (Gap A) ****

def _check_syncs(p: KernelProgram, by_id: dict[int, Op]):
  sems: set[int] = set(); counters: list[int] = []
  spos = [{(o.id, o.scope): i for i, o in enumerate(st)} for st in p.streams]
  for o in p.ops:
    if o.kind != "SYNC": continue
    s = o.arg
    if s.src == s.dst or (o.id, o.scope) not in spos[s.src] or (o.id, o.scope) not in spos[s.dst]:
      _fail(p, o.id, "sync", f"invalid or missing SYNC #{o.id}")
    if s.via == "sem":
      if s.src < UNPACK or s.dst < UNPACK or not 0 <= s.slot < _MAX_SEMS or s.slot in sems: _fail(p, o.id, "sync", f"bad semaphore {s.slot}")
      sems.add(s.slot)
      if _trips(o.scope, by_id) + s.credits > _MAX_SEM:
        redges = [(x.arg.src, x.arg.dst, x.arg.credits) for x in p.ops if x.scope == o.scope and x.kind == "SYNC"]
        if any(x.scope == o.scope and x.kind == "UNPACK" and x.dst and x.dst[0].space in ("A", "B") for x in p.ops):
          redges += [(UNPACK, MATH, 0), (MATH, UNPACK, _DVALID_SKEW)]
        dist = [999] * 5; dist[s.dst] = 0
        for _ in range(5):
          for u, v, w in redges: dist[v] = min(dist[v], dist[u] + w)
        if s.credits + dist[s.src] + 1 > _MAX_SEM: _fail(p, o.id, "sync", f"hardware semaphore {s.slot} can overflow 15")
    elif s.via == "counter":
      if not (KERNEL_CTRL <= s.slot and s.slot + 16 <= KERNEL_CTRL + CTRL_MAX) or any(abs(s.slot - c) < 16 for c in counters):
        _fail(p, o.id, "sync", f"invalid or overlapping L1 counter slot {s.slot:#x}")
      counters.append(s.slot)
    else: _fail(p, o.id, "sync", f"unknown sync transport {s.via!r}")

  # Gap A: check 0-credit deadlock cycles along every maximal IF-branch path inside each loop scope
  scopes = list(dict.fromkeys(o.scope for o in p.ops))
  lp = lambda sc: next((sc[:i + 1] for i in range(len(sc) - 1, -1, -1) if sc[i] >= 0 and by_id[sc[i]].kind == "RANGE"), ())
  maximal = [sc for sc in scopes if not any(len(s2) > len(sc) and s2[:len(sc)] == sc and lp(s2) == lp(sc) for s2 in scopes)]
  stride = len(p.ops) + 1
  for target in maximal:
    allowed = {target[:k] for k in range(len(lp(target)), len(target) + 1)}
    adj: dict[int, list[int]] = {}; indeg: dict[int, int] = {}
    def add0(u: int, v: int): adj.setdefault(u, []).append(v); indeg.setdefault(u, 0); indeg[v] = indeg.get(v, 0) + 1
    for r, st in enumerate(p.streams):
      prev = None
      for i, o in enumerate(st):
        if o.scope in allowed:
          cur = r * stride + i
          if prev is not None: add0(prev, cur)
          prev = cur
    for o in p.ops:
      if o.scope not in allowed: continue
      if o.kind == "SYNC" and o.arg.credits == 0:
        add0(o.arg.src * stride + spos[o.arg.src][o.id, o.scope], o.arg.dst * stride + spos[o.arg.dst][o.id, o.scope])
      elif o.kind == "FPU" and (dp := spos[MATH].get((o.id, o.scope))) is not None:
        for m in o.src:
          if m.space in ("A", "B") and (sp := next((i for i, x in enumerate(p.streams[UNPACK]) if x.scope in allowed and any(d.id == m.id for d in x.dst)), None)) is not None:
            add0(UNPACK * stride + sp, MATH * stride + dp)
    q = deque(u for u, d in indeg.items() if d == 0); seen = 0
    while q:
      seen += 1
      for v in adj.get(q.popleft(), ()):
        indeg[v] -= 1
        if indeg[v] == 0: q.append(v)
    if seen != len(indeg): _fail(p, -1, "deadlock", f"zero-credit deadlock cycle in scope {target}")

# **** 5. Cross-RISC Race Freedom (L1, Dst, and same-buffer DRAM — Gap B) ****

def _min_lag(edges: list[tuple[int, int, int, int]], b_idx: int, b_role: int, a_idx: int, a_role: int) -> int | None:
  cur: list[int | None] = [None] * 5; cur[b_role] = 0
  for idx, src, dst, cr in edges:
    if idx > b_idx and cur[src] is not None and (cur[dst] is None or cur[src] + cr < cur[dst]): cur[dst] = cur[src] + cr
  at_end, at_a = cur[:], None
  for _ in range(5):
    c = [None if x is None else x + 1 for x in at_end]; snapped = False
    for idx, src, dst, cr in edges:
      if not snapped and idx >= a_idx:
        if c[a_role] is not None and (at_a is None or c[a_role] < at_a): at_a = c[a_role]
        snapped = True
      if c[src] is not None and (c[dst] is None or c[src] + cr < c[dst]): c[dst] = c[src] + cr
    if not snapped and c[a_role] is not None and (at_a is None or c[a_role] < at_a): at_a = c[a_role]
    for r in range(5):
      if c[r] is not None and (at_end[r] is None or c[r] < at_end[r]): at_end[r] = c[r]
  return at_a

def _check_races(p: KernelProgram, by_id: dict[int, Op]):
  vc = [[-1] * 5 for _ in range(5)]
  stack: list[list[Any]] = []
  hist: list[tuple[int, int, Any, bool, tuple[int, ...], str, int]] = []
  syncs: list[tuple[int, tuple[int, ...], int, int, int]] = []
  reg_roles = {o.id: [r for r, st in enumerate(p.streams) if any(x.kind == o.kind and x.arg.opener == o.id for x in st)] for o in p.ops if o.kind in ("RANGE", "IF")}
  root_sp = {m.id: m.space for o in p.ops for m in (*o.dst, *o.src)} | {m.id: m.space for m in (*p.inputs, *p.outputs, *p.scratch)}

  def conflict(a_sl, a_sp, a_id, a_w, b_sl, b_sp, b_id, b_w) -> bool:
    if a_sp != b_sp: return False
    if a_sp == "DRAM": return a_id == b_id
    return (a_sp == "Dst" and a_w and b_w) or (a_sl.output == b_sl.output and a_sl.at < b_sl.end and b_sl.at < a_sl.end)

  def ok(role: int, sl, sp: str, bid: int, is_w: bool, sc: tuple[int, ...]) -> bool:
    return all(vc[role][pr] >= pi for pi, pr, psl, pw, psc, psp, pbid in hist
               if pr != role and (pw or is_w) and not _mut_ex(psc, sc) and conflict(psl, psp, pbid, pw, sl, sp, bid, is_w))

  for idx, o in enumerate(p.ops):
    lrefs = [m.id for m in op_load_refs(o)]
    if o.kind in ("RANGE", "IF"):
      is_loop = o.kind == "RANGE"
      for r in reg_roles[o.id]:
        for bid in lrefs:
          if (sl := p.placement.get(bid)) is not None and (sp := root_sp.get(bid, "L1")) in ("L1", "Dst"):
            if not ok(r, sl, sp, bid, False, o.scope): _fail(p, o.id, "race", f"unsynchronized L1 load %{bid} in region header")
            hist.append((idx, r, sl, False, o.scope, sp, bid))
      stack.append([o.id, is_loop, is_loop and o.arg.bound.vmin >= 1, o.arg.bound.vmax if is_loop else 1, idx, o.scope + (o.id,), [row[:] for row in vc], None])
    elif o.kind == "ELSE": stack[-1][7], vc = [row[:] for row in vc], [row[:] for row in stack[-1][6]]
    elif o.kind == "END":
      opener, is_loop, runs_once, vmax, start_idx, bscope, pre_vc, then_vc = stack.pop()
      if is_loop and vmax > 1:
        laccs, ledges = [h for h in hist if h[0] >= start_idx], [(si, sr, ds, cr) for si, sc, sr, ds, cr in syncs if si >= start_idx and sc == bscope]
        for a in laccs:
          for b in laccs:
            if a[1] != b[1] and (a[3] or b[3]) and conflict(a[2], a[5], a[6], a[3], b[2], b[5], b[6], b[3]):
              mut = _mut_ex(a[4], b[4])
              if a[0] < b[0] or mut:
                same_ring = a[5] == b[5] != "DRAM" and (a[2].output, a[2].at, a[2].size, a[2].depth, a[2].ring) == (b[2].output, b[2].at, b[2].size, b[2].depth, b[2].ring)
                lim = (None if a[2].ring[-1] != opener or _trips(a[2].ring, by_id) <= a[2].depth else a[2].depth) if (not mut and same_ring and opener in a[2].ring and a[2].depth > 1) else 1
                if lim is not None and ((lag := _min_lag(ledges, b[0], b[1], a[0], a[1])) is None or lag > lim):
                  _fail(p, opener, "race", f"cross-iteration race/credit overrun in loop #{opener}")
      if is_loop and runs_once:
        for r in range(5): vc[r][r] = idx
      else:
        other = pre_vc if is_loop else (then_vc or pre_vc)
        vc = [[idx if r == s else min(other[r][s], vc[r][s]) for s in range(5)] for r in range(5)]
    elif o.kind == "SYNC":
      syncs.append((idx, o.scope, o.arg.src, o.arg.dst, o.arg.credits))
      if o.arg.credits == 0: vc[o.arg.dst] = [max(vc[o.arg.dst][k], vc[o.arg.src][k]) for k in range(5)]
    elif not isinstance(o.arg, Barrier):
      if o.kind == "UNPACK" and o.dst and o.dst[0].space in ("A", "B"): syncs.append((idx, o.scope, UNPACK, MATH, 0))
      elif o.kind == "FPU" and getattr(o.arg, "release", 0): syncs.append((idx, o.scope, MATH, UNPACK, _DVALID_SKEW))
      if (role := o.role) is not None:
        accs = [(None, "DRAM", m.id, w) if m.space == "DRAM" else (p.placement[m.id], m.space, m.id, w)
                for m, w in [*((m, False) for m in o.src), *((m, True) for m in o.dst)] if m.space == "DRAM" or (m.space in ("L1", "Dst") and m.id in p.placement)]
        accs += [(p.placement[bid], sp, bid, False) for bid in lrefs if bid in p.placement and (sp := root_sp.get(bid, "L1")) in ("L1", "Dst")]
        for sl, sp, bid, is_w in accs:
          if not ok(role, sl, sp, bid, is_w, o.scope): _fail(p, o.id, "race", f"cross-RISC {sp} race on %{bid} in op #{o.id}")
        for sl, sp, bid, is_w in accs: hist.append((idx, role, sl, is_w, o.scope, sp, bid))
        vc[role][role] = idx

# **** 6. NoC Ownership, Collectives & 7. Exchange ****

def _check_collectives_and_exchange(p: KernelProgram, coords: list[tuple[int, int, int]], by_id: dict[int, Op]):
  phys = {p.grid.core_noc(cid): (cx, cy) for cid, cx, cy in coords}
  valid_xy = lambda x, y: 0 <= x < p.grid.cols and 0 <= y < p.grid.rows and x * p.grid.rows + y < p.cores
  in_box = lambda box, x, y: box is None or (box[0] <= x <= box[2] and box[1] <= y <= box[3])
  def dec_rect(noc: int, rv: int):
    if rv == RECT_ALL + noc * _NIU: return True, None
    base = rv - noc * _NIU
    if not 0 <= base < _NIU: return False, None
    lo, hi = phys.get(base & 4095), phys.get(base >> 12)
    return (True, (*lo, *hi)) if lo and hi and lo[0] <= hi[0] and lo[1] <= hi[1] else (False, None)
  def uniform_enc(o: Op) -> bool:
    return all((op := by_id.get(opener_of(k))) is not None and _uniform(op.arg.bound) and (op.kind != "RANGE" or (k >= 0 and op.arg.test is None)) for k in o.scope)
  def enum_envs(scope: tuple[int, ...], vals: list[Val]):
    if all(map(_core_only, vals)): return [{}]
    envs: list[dict[int, int]] = [{}]
    for oid in list(dict.fromkeys(u.arg for v in vals for u in v.walk() if u.op == "index")):
      if oid not in scope or (op := by_id.get(oid)) is None or op.kind != "RANGE" or op.arg.test is not None or not (0 <= op.arg.bound.vmin == op.arg.bound.vmax) or len(envs) * op.arg.bound.vmin > 1024:
        return None
      envs = [{**e, oid: i} for e in envs for i in range(op.arg.bound.vmin)]
    return envs

  ex_size: int | None = None
  for idx, o in enumerate(p.ops):
    a = o.arg
    bufs = lambda ss, ds: bool(o.src and o.dst) and all(m.space == ss and m.nbytes > 0 for m in o.src) and all(m.space == ds and m.nbytes > 0 for m in o.dst)
    if o.kind == "DMA":
      ok = (o.role == BRISC and bufs("DRAM", "L1")) if a == "read" else (o.role == NCRISC and bufs("L1", "DRAM")) if a == "write" else (
           o.role == (BRISC if a.noc == 0 else NCRISC) and bufs("DRAM", "L1")) if isinstance(a, Multicast) else False
      if a == "l1_copy" and o.role == NCRISC and bufs("L1", "L1"):
        s, d = o.src[0], o.dst[0]
        disj = lambda b1, b2: s.offset.vmin >= 0 and d.offset.vmin >= 0 and (
          b1 + (s.offset.vmax + s.faces) * (s.nbytes // s.faces) <= b2 + d.offset.vmin * (d.nbytes // d.faces) or
          b2 + (d.offset.vmax + d.faces) * (d.nbytes // d.faces) <= b1 + s.offset.vmin * (s.nbytes // s.faces))
        ok = disj(0, 0) if s.id == d.id else (True if not ((s1 := p.placement.get(s.id)) and (s2 := p.placement.get(d.id))) else
             s1.output != s2.output or s1.output is not None or s1.end <= s2.at or s2.end <= s1.at or disj(s1.at, s2.at))
      if not ok: _fail(p, o.id, "noc", f"invalid DMA/NoC op #{o.id}")
    elif o.kind == "COMM":
      ok = (o.role == (BRISC if a.noc == 0 else NCRISC) and bufs("L1", "L1")) if isinstance(a, Multicast) else (
           o.role == NCRISC) if isinstance(a, Barrier) else (o.role == BRISC and bufs("L1", "L1")) if isinstance(a, RemoteRead) else (o.role == NCRISC and bufs("L1", "L1"))
      if not ok: _fail(p, o.id, "noc", f"invalid COMM/NoC op #{o.id}")

    if isinstance(a, (Multicast, Barrier)):
      noc = a.noc if isinstance(a, Multicast) else 1
      if not uniform_enc(o) or noc not in (0, 1) or not all(map(_core_only, (a.leader, a.target, a.rect, a.peers))):
        _fail(p, o.id, "collective", "invalid multicast/barrier control flow or geometry")
      assigned: dict[int, tuple[int, int, int]] = {}; boxes: dict[tuple[int, int, int], Any] = {}
      for cid, cx, cy in coords:
        lv, tv, rv, pv = (_eval(v, cid, cx, cy) for v in (a.leader, a.target, a.rect, a.peers))
        if None in (lv, tv, rv, pv) or min(tv, rv, pv) < 0 or tv != (tv & 4095) + noc * _NIU: _fail(p, o.id, "collective", "invalid mcast coord")
        t_xy, (ok_r, box) = phys.get(tv & 4095), dec_rect(noc, rv)
        area = p.cores if box is None else (box[2] - box[0] + 1) * (box[3] - box[1] + 1)
        if not ok_r or t_xy is None or bool(lv) != ((cx, cy) == t_xy) or not in_box(box, cx, cy) or not in_box(box, *t_xy) or pv != area - 1:
          _fail(p, o.id, "collective", "invalid multicast/barrier geometry")
        assigned[cid] = (rv, tv, pv); boxes[rv, tv, pv] = box
      for key, box in boxes.items():
        members = range(p.cores) if box is None else [x * p.grid.rows + y for x in range(box[0], box[2] + 1) for y in range(box[1], box[3] + 1)]
        if any(cid >= p.cores or assigned.get(cid) != key for cid in members): _fail(p, o.id, "collective", "overlapping or incomplete multicast rectangle")
    elif isinstance(a, Send):
      if not uniform_enc(o) or (envs := enum_envs(o.scope, [*a.peer_xy, *a.from_xy, a.send_pred, a.recv_pred])) is None:
        _fail(p, o.id, "collective", "send requires uniform control flow and static bijection")
      for env in envs:
        sent: list[tuple[tuple[int, int], tuple[int, int]]] = []; recvd: set[tuple[tuple[int, int], tuple[int, int]]] = set(); dsts: set[tuple[int, int]] = set()
        for cid, cx, cy in coords:
          sp, rp = _eval(a.send_pred, cid, cx, cy, env), _eval(a.recv_pred, cid, cx, cy, env)
          if sp is None or rp is None: _fail(p, o.id, "collective", "non-static send predicate")
          if sp:
            tx, ty = _eval(a.peer_xy[0], cid, cx, cy, env), _eval(a.peer_xy[1], cid, cx, cy, env)
            if tx is None or ty is None or not valid_xy(tx, ty) or (tx, ty) in dsts: _fail(p, o.id, "collective", "send destination collision or OOB")
            dsts.add((tx, ty)); sent.append(((tx, ty), (cx, cy)))
          if rp:
            sx, sy = _eval(a.from_xy[0], cid, cx, cy, env), _eval(a.from_xy[1], cid, cx, cy, env)
            if sx is None or sy is None or not valid_xy(sx, sy): _fail(p, o.id, "collective", "send source OOB")
            recvd.add(((cx, cy), (sx, sy)))
        if len(sent) != len(recvd) or any(pair not in recvd for pair in sent): _fail(p, o.id, "collective", "send to/source not a bijection")
    elif isinstance(a, Gather):
      if (not uniform_enc(o) or a.count <= 0 or (not a.single_root and any(k >= 0 and by_id[k].kind == "RANGE" and by_id[k].arg.bound.vmax > 1 for k in o.scope))
          or (envs := enum_envs(o.scope, [*a.root_xy, a.at, a.pred, a.is_root])) is None):
        _fail(p, o.id, "collective", "gather requires uniform control flow and static routing")
      for env in envs:
        targets: dict[tuple[int, int], set[int]] = {}; roots: set[tuple[int, int]] = set()
        for cid, cx, cy in coords:
          pv, rv = _eval(a.pred, cid, cx, cy, env), _eval(a.is_root, cid, cx, cy, env)
          if pv is None or rv is None: _fail(p, o.id, "collective", "non-static gather predicate")
          if pv:
            rx, ry, sl = _eval(a.root_xy[0], cid, cx, cy, env), _eval(a.root_xy[1], cid, cx, cy, env), _eval(a.at, cid, cx, cy, env)
            if None in (rx, ry, sl) or not valid_xy(rx, ry) or not 0 <= sl < a.count or sl in targets.setdefault((rx, ry), set()):
              _fail(p, o.id, "collective", "gather slot collision or OOB")
            targets[rx, ry].add(sl)
          if rv: roots.add((cx, cy))
        if set(targets) != roots or any(len(slots) != a.count for slots in targets.values()): _fail(p, o.id, "collective", "gather slots/roots mismatch")
    elif isinstance(a, RemoteRead):
      if not _core_only(a.peer) or not o.src: _fail(p, o.id, "collective", "invalid remote_read peer")
      xid = o.src[0].id
      pub = next((j for j in range(idx) if isinstance(p.ops[j].arg, Barrier) and not p.ops[j].scope and any(m.id == xid for m in p.ops[j].src)
                  and all((pv := _eval(a.peer, cid, cx, cy)) is not None and (rv := _eval(p.ops[j].arg.rect, cid, cx, cy)) is not None
                          and (pxy := phys.get(pv)) is not None and (ok_r := dec_rect(1, rv))[0] and in_box(ok_r[1], *pxy) for cid, cx, cy in coords)), None)
      if pub is None or any(any(d.id == xid for d in later.dst) for later in p.ops[pub + 1:]):
        _fail(p, o.id, "collective", "remote_read needs immutable published shared L1 and valid peer")
    elif o.kind == "COMM" and a == "exchange":
      nb = o.src[0].nbytes
      if nb <= 0 or any(k < 0 or by_id[k].kind != "RANGE" or by_id[k].arg.test is not None or not _uniform(by_id[k].arg.bound) or by_id[k].arg.bound.vmin != by_id[k].arg.bound.vmax for k in o.scope):
        _fail(p, o.id, "exchange", "exchange requires positive bytes and static uniform loops")
      if ex_size is not None and nb != ex_size: _fail(p, o.id, "exchange", f"mismatched exchange sizes ({ex_size} vs {nb} B)")
      ex_size = nb

def check_safe_program(p: KernelProgram) -> bool:
  if p.streams is None or p.placement is None: raise ValueError(f"check_safe_program requires Stage-4 ('streams') IR, got stage={p.stage!r}")
  _check_regions_and_dvalid(p)
  coords, by_id = [(cid, cid // p.grid.rows, cid % p.grid.rows) for cid in range(p.cores)], {o.id: o for o in p.ops}
  _check_bounds(p, coords, by_id); _check_syncs(p, by_id); _check_races(p, by_id); _check_collectives_and_exchange(p, coords, by_id)
  return True

def check_safe(target) -> bool:
  if isinstance(target, KernelProgram): return check_safe_program((target.trace or target).lower("streams") if target.streams is None else target)
  from tinybh.compiler.dsl import BuiltKernel
  if isinstance(target, BuiltKernel): return check_safe_program(target.lower(to="streams"))
  from tinybh.runtime.graph import Queue
  if isinstance(target, Queue):
    seen: set[int] = set()
    for op in target.ops:
      if op.kind == "exec":
        p = op.payload[0] if isinstance(op.payload[0], KernelProgram) else target._kernels.get(op.payload[0].pid)
        if p is not None and id(p) not in seen: seen.add(id(p)); check_safe(p)
    return True
  raise TypeError(f"check_safe expected KernelProgram, BuiltKernel, or Queue, got {type(target).__name__}")
