"""Translate a `dsl.Graph` into block-scoped IR (`KernelProgram`, stage='trace')."""
from __future__ import annotations
import math, struct
from dataclasses import replace
from itertools import count
from typing import Any
from tinybh.runtime.abi import DST_F32_FACES, SRCA_MAX_FACES, SRCB_MAX_FACES
from tinygrad.dtype import dtypes
from tinybh.runtime.buffer import ROW_MAJOR, TILED
from . import dsl, sfpu
from .dsl import CoreGroup, _check_coord, _core_envs, _core_only, _physical
from .ir import (
  BRISC, MATH, NCRISC, PACK, UNPACK, Barrier, Bcast, Gather, KernelProgram, Lanes, Matrix, MemRef, Op, Pack,
  Reduce, Region, RemoteRead, Scalar, Send, ShardHint, Stack, Store, Val, has_param, load_refs, node, opener_of,
  state as register, val,
)

def _effects(body):
  for e in body:
    if isinstance(e, dsl.Branch): yield from _effects((*e.taken, *(e.other or ())))
    elif isinstance(e, dsl.Loop): yield e; yield from _effects(e.body)
    else: yield e

def _l1_ids(x):
  if isinstance(x, dsl.Tile) and x.space == "L1": yield from (x.id, *_l1_ids(x.offset))
  elif isinstance(x, Val): yield from (r.id for r in load_refs(x) if isinstance(r, dsl.Tile))
  elif isinstance(x, (tuple, list)):
    for y in x: yield from _l1_ids(y)

class _Tracer:
  def __init__(self, g: dsl.Graph, mem_outputs: tuple[dsl.Tile, ...]):
    self.g, self.mem_outputs, self.grid, self.cores, self.core = g, mem_outputs, g.grid, g.cores, g.core
    self.ops, self.scope, self.next_id, self.origin = [], (), 0, ""
    self.inputs, self.outputs, self.scratch_l1 = [], [], {}
    self.written_l1, self.unwritten, self.mutated_inputs, self.shared, self.published = set(), set(), set(), set(), {}
    self.values, self.indices, self.loads, self.held = {}, {}, {}, {}
    self.invariant_loads, self.views, self.hints = {}, {}, []
    self.nodes, self.scopes = dict(g.nodes), g.scopes
    self._liveness()
    # acc + a @ b accumulates the product into acc on the FPU, where nothing else reads a @ b.
    for n in list(self.users):
      e = self.nodes.get(n)
      if e is None or e.op != "lane" or not (isinstance(ex := e.opts["expr"], sfpu.LBinary) and ex.op == "add") or len(e.src) != 2: continue
      for m, acc in (e.src, e.src[::-1]):
        if (isinstance(m, dsl.Tile) and m.space == "Math" and (product := self.nodes.get(m.id)) is not None and product.op in ("mma", "elwmul")
            and len(product.src) == 2 and m is product.dst and self.users[m.id] == {n}
            and dsl._is_math(acc) and (acc.faces, acc.rows, dsl._dtype(acc)) == (m.faces, m.rows, dtypes.f32)):
          self.nodes[n] = dsl.Expr(product.op, (acc, *product.src), e.dst, product.opts, e.origin, e.seq)
          break
    self._liveness()

  # **** IR emission primitives ****

  def _new(self, space, shape, dtype, rows=16, **kw):
    self.next_id += 1
    return MemRef(self.next_id - 1, space, tuple(shape), dtype, rows, scope=kw.pop("scope", self.scope), **kw)

  def _like(self, x, space: str | None = None, **kw) -> MemRef:
    return self._new(space or x.space, x.tiles, kw.pop("dtype", x.dtype), x.rows, valid=kw.pop("valid", x.valid), block=kw.pop("block", x.block), **kw)

  def _use(self, x, *, write: bool = False):
    if self.scope[:len(x.scope)] != x.scope: raise ValueError(f"{x} escapes its region: use a loop carry or scalar where")
    if x.space not in ("L1", "DRAM"): return
    if write and x.id in self.published: raise ValueError("published L1 is read-only")
    is_output = any(o.id == x.id for o in self.outputs)
    if is_output and not write: raise ValueError("allocated outputs are write-only")
    if not write and x.id in self.scratch_l1 and x.id not in self.written_l1: raise ValueError("unwritten L1 scratch")
    if write and not is_output and x.id not in self.scratch_l1:
      if any(i.id == x.id for i in self.inputs): self.mutated_inputs.add(x.id)
      else: raise ValueError("cannot write to an anonymous read-only buffer")

  def _emit(self, kind: str, src=(), dst=(), arg=None, role: int | None = None) -> Any:
    for x in src: self._use(x)
    if kind in ("PACK", "DMA", "COMM", "SCALAR"): self.written_l1.update(x.id for x in dst if x.space == "L1")
    self.ops.append(Op(len(self.ops), kind, tuple(src), tuple(dst), arg, role, self.origin, self.scope))
    return dst[0] if len(dst) == 1 else tuple(dst)

  def _begin(self, kind, bound, initial=()):
    bound, i = val(bound), len(self.ops)
    if kind == "RANGE" and bound.vmin < 0: raise ValueError("negative trip count")
    r, inner = Region(i, bound, node("index", (), i, 0, max(0, bound.vmax - 1)) if kind == "RANGE" else None), self.scope + (i,)
    self._emit(kind, initial, tuple(self._like(x, scope=inner) for x in initial), r)
    self.scope = inner
    return r

  def _close(self, r, values=(), *, other=False) -> tuple[MemRef, ...]:
    for x in values: self._use(x)
    if r.test is not None and {x.id for x in load_refs(r.test)} & {x.id for o in self.ops[r.opener + 1:] for x in o.dst}:
      raise ValueError("while condition reads a buffer written by its body. Carry the updated scalar instead")
    self.scope = self.scope[:-1]
    out = () if other else tuple(self._like(x) for x in values)
    self.ops.append(Op(len(self.ops), "ELSE" if other else "END", tuple(values), out, r, None, self.origin, self.scope))
    if other: self.scope += (~r.opener,)
    return out

  def _unpack(self, x, space, T=False):
    if x.row_major and (x.pitch != 1 or x.dtype in dtypes.bfps): raise ValueError("row-major unpack requires contiguous non-BFP L1")
    if T and (space != "A" or x.rows != 16): raise ValueError("transpose requires full SrcA faces")
    if space in ("A", "B") and x.faces > (SRCA_MAX_FACES if space == "A" else SRCB_MAX_FACES): raise ValueError(f"too many faces for Src{space}")
    return self._emit("UNPACK", (x,), (self._like(x, space),), "transpose" if T else "unpack", UNPACK)

  def _lane(self, xs, expr):
    like = max(xs, key=lambda x: x.faces)
    if any((x.faces != 1 and x.tiles != like.tiles) or (x.rows, x.valid) != (like.rows, like.valid) for x in xs):
      raise TypeError("expected matching Dst shapes")
    dtype = expr.dtype if isinstance(expr, sfpu.LaneExpr) else dtypes.f32
    if dtype not in (dtypes.f32, dtypes.i32, dtypes.bool): raise TypeError("expected an FP32, int32 or predicate lane expression")
    return self._emit("SFPU", xs, (self._like(like, dtype=dtype),), Lanes(expr), MATH)

  def _move(self, kind, x, out_ref, *, depth=None, to=None, root=None, noc=None, **kw):
    if depth is not None and (type(depth) is not int or depth < 1): raise ValueError("invalid ring depth")
    if x.space == "L1" and x.pitch != 1: raise TypeError(f"{kind} requires contiguous L1")
    if kind == "send":
      (px, py), sp = (val(to[0]), val(to[1])), val(1 if (w := kw.get("when")) is None else w)
      rp, (fx, fy) = (sp if (rw := kw.get("recv_when")) is None else val(rw)), ((px, py) if (s := kw.get("source")) is None else (val(s[0]), val(s[1])))
      if s is None and not all(map(_core_only, (px, py, fx, fy, sp, rp))): raise ValueError("pass source=(fx, fy) when send routing is dynamic")
      return self._emit("COMM", (x,), (self._like(out_ref, "L1", row_major=x.row_major),),
                        Send(_physical(px, py), _physical(fx, fy), (px, py), (fx, fy), sp, rp), NCRISC)
    if kind == "gather":
      cnt = kw["count"]
      if type(cnt) is not int or cnt < 1: raise ValueError("gather count must be a positive int")
      (rx, ry), at_v, pred = (val(root[0]), val(root[1])), val(kw["at"]), val(1 if (w := kw.get("when")) is None else w)
      base_root, rw = (self.core.x == rx) & (self.core.y == ry), None if (r := kw.get("root_when")) is None else val(r)
      if rw is not None: is_root = base_root & rw
      elif all(map(_core_only, (rx, ry, pred))):
        targets = {(rx.evaluate(env), ry.evaluate(env)) for _, _, env in _core_envs(self) if pred.evaluate(env)}
        is_root = base_root if {(cx, cy) for cx, cy, env in _core_envs(self) if base_root.evaluate(env)} == targets else (base_root & pred)
      else: is_root = base_root
      return self._emit("COMM", (x,), (self._like(out_ref, "L1", row_major=x.row_major),),
                        Gather(_physical(rx, ry), (rx, ry), at_v, cnt, pred, is_root, rx.op == "const" and ry.op == "const"), NCRISC)
    if kind == "exchange": return self._emit("COMM", (x,), (self._like(x, row_major=x.row_major),), "exchange", NCRISC)
    if kind in ("l1_copy", "remote_read"):
      arg: Any = kind
      if kind == "remote_read":
        if x.id not in self.published: raise ValueError("remote_read needs shared L1 published by a barrier")
        dest, bounds = kw["peer"], self.published[x.id]
        px, py = (val(dest[0]), val(dest[1])) if isinstance(dest, tuple) else ((cid := val(dest)) // self.grid.rows, cid % self.grid.rows)
        if not (_core_only(px) and _core_only(py)): raise ValueError("remote peer must be inside the published group on every worker")
        for _, _, env in _core_envs(self):
          tx, ty = px.evaluate(env), py.evaluate(env)
          try: _check_coord(self, tx, ty, "remote peer")
          except ValueError: raise ValueError("remote peer must be inside the published group on every worker") from None
          if bounds:
            left, top, bw, bh = (v.evaluate(env) for v in bounds)
            if not (left <= tx < left + bw and top <= ty < top + bh):
              raise ValueError("remote peer must be inside the published group on every worker")
        arg = RemoteRead(_physical(px, py), (px, py))
      if to is None: to = self._like(x, depth=depth if self.scope else 1, row_major=x.row_major)
      else:
        if x.signature != to.signature or x.row_major != to.row_major or to.pitch != 1: raise TypeError("l1_copy needs matching contiguous blocks")
        if x.id == to.id and not (x.offset.vmax + x.faces <= to.offset.vmin or to.offset.vmax + to.faces <= x.offset.vmin):
          raise ValueError("l1_copy source and destination may overlap")
        self._use(to, write=True)
      return self._emit("DMA" if kind == "l1_copy" else "COMM", (x,), (to,), arg, NCRISC if kind == "l1_copy" else BRISC)
    route, role = "read", BRISC
    if kind == "multicast":
      if not isinstance(grp := self.core.all if to is None else to, CoreGroup): raise TypeError("expected a worker group")
      route = grp.with_root(grp.root if root is None else root, noc).route(self)
      role = route.noc
    return self._emit("DMA" if x.space == "DRAM" else "COMM", (x,),
                      (self._like(x, "L1", depth=depth if self.scope and x.space == "DRAM" else 1, row_major=x.row_major),), route, role)

  def _pack(self, x, out_ref, *, dtype, to, add, round, relu, mask=None, fill=0, layout=None, depth=None):
    if depth is not None and (type(depth) is not int or depth < 1): raise ValueError("invalid ring depth")
    if type(relu) is not bool:
      if not isinstance(relu, (int, float)) or not math.isfinite(relu) or relu <= 0:
        raise ValueError("pack relu must be a bool or positive finite float threshold")
      bits = struct.unpack("<I", struct.pack("<f", float(relu)))[0]
      relu = struct.unpack("<f", struct.pack("<I", ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16))[0]
      if not math.isfinite(relu) or relu <= 0: raise ValueError("pack relu threshold overflows BF16")
    if type(fill) not in (int, float) or (fill != 0 and fill != float("-inf")): raise ValueError("pack edge mask fill must be 0 or -inf")
    fill = float(fill)
    if mask is not None:
      if not (isinstance(mask, tuple) and len(mask) == 2 and all(type(v) is int for v in mask)): raise TypeError("pack mask must be a (rows, cols) tuple of ints")
      nr, nc = x.face_grid[-2:]
      if not (0 <= mask[0] <= nr * x.rows and 0 <= mask[1] <= nc * 16): raise ValueError(f"pack mask {mask} outside matrix extent {(nr * x.rows, nc * 16)}")
      if fill != 0.0 and relu: raise ValueError("cannot combine pack relu with fill=-inf")
      if x.valid is not None and (mask[0] > x.valid[0] or mask[1] > x.valid[1]): raise ValueError(f"pack mask {mask} exceeds valid region {x.valid}")
    elif fill != 0.0: raise ValueError("pack fill requires mask=(rows, cols)")
    layout = (ROW_MAJOR if to is not None and to.row_major else TILED) if layout is None else layout
    if layout not in (TILED, ROW_MAJOR): raise TypeError("expected TILED or ROW_MAJOR")
    accumulate = None
    if to is not None:
      if to.space != "L1" or to.pitch != 1 or to.row_major != (layout is ROW_MAJOR) or depth not in (None, 1):
        raise TypeError("pack destination must be a contiguous L1 output or scratch buffer with matching layout")
      self._use(to, write=True)
      if (x.faces, x.rows) != (to.faces, to.rows) or dtype not in (None, to.dtype): raise TypeError("L1 write shape or dtype mismatch")
      if to.nbytes % 64 and any(y.id == to.id and y.nbytes != to.nbytes for y in (*self.outputs, *self.inputs, *self.scratch_l1.values())):
        raise ValueError("pack short L1 rows together in 64-byte blocks")
      dtype = to.dtype
      if add is not None:
        accumulate = val(add)
        if accumulate.vmin == 1: self._use(to)
        if accumulate.vmin < 0 or accumulate.vmax > 1: raise ValueError("expected an `add` predicate")
        if dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16): raise TypeError("L1 accumulation requires FP32, BF16 or FP16")
    elif add is not None: raise ValueError("`add` requires an explicit `to=` L1 destination")
    if dtype is dtypes.bf16 and x.dtype is dtypes.f32 and (add is None if round is None else round): x = self._lane((x,), "round_bf16")
    elif dtype in (dtypes.i32, dtypes.u32) and x.dtype is dtypes.f32: x = self._lane((x,), sfpu.LParam(0).cast(dtypes.i32))
    elif x.dtype in (dtypes.i32, dtypes.u32) and dtype not in (None, dtypes.i32, dtypes.u32): raise TypeError("cast integer Dst to f32 before packing as float")
    if to is None:
      to = self._like(out_ref, "L1", dtype=dtype or x.dtype, valid=None if mask is not None else out_ref.valid,
                      depth=depth if self.scope else 1, row_major=layout is ROW_MAJOR)
    return self._emit("PACK", (x,), (to,), Pack(relu, accumulate, mask, fill), PACK)

  def _reduce(self, x, kind, over):
    if x.dtype is not dtypes.f32: raise TypeError("reduction requires FP32 Dst")
    if over is None:
      if x.rows != 1: x = self._reduce(x, kind, "rows")
      out, name = self._new("Dst", (), x.dtype, 1), kind + "_all"
    elif over == "cols": out, name = self._like(x), "row_" + kind
    elif over == "rows" and not x.valid:
      if x.rows == 1: return x
      out, name = self._new("Dst", x.tiles, x.dtype, 1, block=(1, x.shape[-1])), "col_" + kind
    else: raise ValueError("expected over=bh.cols, over=bh.rows or no axis on supported faces")
    return self._emit("SFPU", (x,), (out,), Reduce(name), MATH)

  # **** Lazy DAG analysis, scheduling, and lowering ****

  def _deps(self, n): return [x.id for x in self.nodes[n].src if isinstance(x, dsl.Tile) and x.space == "Math" and x.id in self.nodes]

  def _dfs(self, roots, skip=()):
    seen, stack = set(), list(roots)
    while stack:
      if (n := stack.pop()) not in seen and n not in skip: seen.add(n); stack.extend(self._deps(n))
    return seen

  def _liveness(self):
    roots = self._roots(*self.g.body)
    self.users = {}
    for n in self._dfs(roots):
      for d in self._deps(n): self.users.setdefault(d, set()).add(n)
    for r in roots: self.users.setdefault(r, set()).add(None)

  def _roots(self, *es):
    return [x.id for e in _effects(es)
            for x in (e.initial if isinstance(e, dsl.Loop) else (*e.src, *(v for v in e.opts.values() if isinstance(v, dsl.Tile))))
            if isinstance(x, dsl.Tile) and x.space == "Math" and x.id in self.nodes]

  def _writes(self, *es):
    out = {}
    for e in _effects(es):
      if isinstance(e, dsl.Expr) and isinstance(to := e.opts.get("to"), dsl.Tile) and to.space == "L1": out[to.id] = min(e.seq, out.get(to.id, e.seq))
    return out

  def _pending(self, roots, scope): return {n for n in self._dfs(roots, self.values) if self.scopes[n] == scope}

  def _available(self, n, writes):
    src = self.nodes[n].src
    if any(b in writes and writes[b] < self.nodes[n].seq for b in _l1_ids(src)): return False
    return all((all(r.id in self.values or r.id in self.nodes for r in load_refs(x)) if isinstance(x, Val)
                else (not isinstance(x, dsl.Tile) or x.id in self.values or x.id in self.nodes)) for x in src)

  def _companions(self, group, rest, scope):
    writes, wanted, extra = self._writes(*rest), self._pending(self._roots(*rest[1:]), scope) - group, set()
    kept = {r: self.nodes[r].dst.faces for r in self._roots(rest[0]) if r in group}
    def ops_of(ns):
      out = {}
      for n in ns:
        if self.nodes[n].op != "lane": continue
        for x in self.nodes[n].src:
          if isinstance(x, dsl.Tile) and x.space == "L1": out[self.key(x, x.transpose)] = x.faces
          elif isinstance(x, dsl.Tile) and not (x.id in ns and self.nodes[x.id].op == "lane"):
            out[x.id] = (self.nodes[x.id].dst if x.id in self.nodes else x).faces
      return out
    while True:
      start, cur_ops = len(extra), ops_of(group | extra)
      for n in sorted(wanted - extra):
        if self.nodes[n].op != "lane": continue
        need = self._pending([n], scope) - group - extra
        if not (all(self.nodes[m].op == "lane" and self._available(m, writes) for m in need)
                and any(d in group or d in extra for m in need for d in self._deps(m) if self.nodes[d].op == "lane")): continue
        after = ops_of(group | extra | need)
        outs = sum(kept.values()) + sum(self.nodes[m].dst.faces for m in (extra | need) if m in wanted)
        if not (after.keys() - cur_ops.keys() and sum(after.values()) + outs > DST_F32_FACES): extra |= need; cur_ops = after
      if len(extra) == start: return extra

  def _arms(self, s, group):
    e, out = self.nodes[s], []
    for i, x in enumerate(e.src[1:]):
      other, mine = e.src[2 - i], set()
      if isinstance(x, dsl.Tile) and x.space == "Math" and x.id in group:
        for n in sorted(self._pending([x.id], self.scopes[s]) & group, reverse=True):
          if all(u in mine or (u == s and n == x.id and not (isinstance(other, dsl.Tile) and other.space == "Math" and other.id == n)) for u in self.users.get(n, ())):
            mine.add(n)
      group -= mine; out.append(mine)
    return out

  def _emit_group(self, group):
    group, arms = set(group), {}
    for n in sorted(group, reverse=True):
      if n in group and self.nodes[n].op == "select": arms[n] = self._arms(n, group)
    def ready(n):
      inside = set().union(*arms[n]) if n in arms else set()
      return all(d in self.values or d in inside for m in (n, *inside) for d in self._deps(m))
    unpacks = lambda n: any(isinstance(x, dsl.Tile) and x.space == "L1" for x in self.nodes[n].src)
    def lanes(made):
      out = set()
      while add := {n for n in group - out if self.nodes[n].op == "lane" and all(d in self.values or d in made or d in out for d in self._deps(n))}: out |= add
      return out
    while group:
      while early := sorted(sorted(n for n in group if self.nodes[n].op != "lane" and ready(n)), key=unpacks):
        for i, n in enumerate(early):
          if unpacks(n) and not (i and unpacks(early[i - 1])):
            self._need(tuple(x for m in (*early[i:], *lanes(set(early))) for x in self.nodes[m].src))
          group.discard(n)
          self._need(self.nodes[n].src, everything=self.nodes[n].op == "select")
          self._node(n, self.nodes[early[i + 1]] if i + 1 < len(early) else None, arms.get(n))
      if not group: return
      if not (run := lanes(set())): raise ValueError("pure math depends on a value no effect provides")
      group.difference_update(run)
      lanes_sorted = sorted(run)
      for n in lanes_sorted: self._need(self.nodes[n].src)
      base, self.origin = len(self.ops), self.nodes[lanes_sorted[0]].origin
      for n in lanes_sorted:
        for x in self.nodes[n].src:
          if isinstance(x, dsl.Tile) and x.space == "L1": self._math(x)
      self.ops[base:] = [replace(o, id=i) for i, o in enumerate(sorted(self.ops[base:], key=lambda o: o.kind == "SFPU"), base)]
      for n in lanes_sorted: self._node(n)

  def _node(self, n, following=None, arms=None):
    e = self.nodes[n]
    if e.op not in ("mma", "elwmul"): self.held.clear()
    self.origin = e.origin
    self.values[n] = self._select(e, arms) if e.op == "select" else self._expr(e, following)

  def _scalar(self, v: Any) -> Any:
    if isinstance(v, tuple): return tuple(map(self._scalar, v))
    if isinstance(v, CoreGroup): return replace(v, root=self._scalar(v.root), bounds=self._scalar(v.bounds))
    if not isinstance(v, Val): return v
    if v.op in ("iter", "state", "result"):
      if v.arg not in self.indices: raise ValueError("index escapes its loop or lazy reduction")
      out = self.indices[v.arg]
      if out.op == "result" and self.scope[:len(s := self.ops[out.arg[0]].scope)] != s: raise ValueError(f"{out} escapes its region")
      return out
    if v.op == "load_l1" and isinstance(v.arg, dsl.Tile):
      x = self._value(v.arg); self._use(x)
      return node(v.op, (self._scalar(v.src[0]),), x, v.vmin, v.vmax)
    return node(v.op, tuple(map(self._scalar, v.src)), v.arg, v.vmin, v.vmax)

  def _value(self, x):
    if not isinstance(x, dsl.Tile): return self._scalar(x)
    if x.id not in self.values: raise ValueError("value escapes its region or has an unbound lazy axis")
    ref = self.values[x.id]
    if x.tiles == ref.tiles and x.shape == ref.shape and x.rows == ref.rows and x.offset is val(0) and x.pitch == 1 and not x.row_pitch: return ref
    offset = ref.offset + self._scalar(x.offset)
    if (key := (ref.id, id(offset), x.signature, x.pitch, x.row_pitch)) not in self.views:
      self.views[key] = replace(ref, tiles=x.tiles, rows=x.rows, block=x.block, offset=offset, pitch=x.pitch, row_pitch=x.row_pitch)
    return self.views[key]

  @staticmethod
  def key(x, transpose): return x.id, id(x.offset), x.pitch, x.signature, transpose

  def _widen(self, x, out, *, transpose=False, bcast=0, row=0):
    narrow = x.dtype in (dtypes.f16, dtypes.fp8e4m3)
    src = self._unpack(x, "B" if bcast else "A", transpose)
    dst = self._like(out, "Dst", dtype=dtypes.f32)
    # ELWADD rebiases 5-bit exponents in hardware; MOV[A/B]2D needs a separate SFPU pass.
    # ELWADD only broadcasts row zero and matrix ops require unmasked faces.
    if narrow and not row and not x.valid:
      zero = self._emit("UNPACK", (), (self._like(dst, "A" if bcast else "B", dtype=dtypes.f16),), "zero", UNPACK)
      return self._emit("FPU", (src, zero) if bcast else (zero, src), (dst,), Matrix("add", 1, bcast), MATH)
    move = Matrix("widen_b" if bcast else "widen", bcast=bcast, row=row)
    v = self._emit("FPU", (src,), (dst,), move, MATH)
    return self._lane((v,), sfpu.LParam(0) * (2.0 ** (127 - 15))) if narrow else v

  def _math(self, x):
    v = self._value(x)
    if x.space != "L1": return v
    if (key := self.key(v, x.transpose)) in self.invariant_loads: return self.invariant_loads[key]
    if key not in self.loads:
      if not x.transpose and v.dtype in (dtypes.f32, dtypes.i32, dtypes.u32): ld = self._unpack(v, "Dst")
      else: ld = self._widen(v, v, transpose=x.transpose)
      self.loads[key] = ld
    return self.loads[key]

  def _zero(self, x): return self._emit("SFPU", dst=(self._like(x, "Dst", dtype=x.dtype),), arg=Lanes("zero"), role=MATH)

  def _mma(self, e, following=None):
    left, right = map(self._value, e.src[-2:])
    bcast = e.opts.get("bcast", 0)
    acc = self._math(e.src[0]) if len(e.src) == 3 else self._zero(e.dst)
    if e.op == "mma" and (left.shape[-1] != 16 or right.shape[-2] != 16 or acc.faces != left.faces * right.faces or acc.rows != left.rows):
      raise ValueError("matmul shape mismatch")
    operands = (("B", left, False), ("A", right, e.opts["T"]))
    if isinstance(following, dsl.Expr) and following.op in ("mma", "elwmul") and self.key(e.src[-1], e.opts["T"]) == self.key(following.src[-1], following.opts["T"]):
      operands = operands[::-1]
    for bank, x, trans in operands:
      if (key := self.key(x, trans)) != (self.held[bank][0] if bank in self.held else None):
        self.held[bank] = key, self._unpack(x, bank, trans)
    return self._emit("FPU", (acc, self.held["B"][1], self.held["A"][1]), (self._like(acc),),
                      Matrix("mma" if e.op == "mma" else "mul", e.opts.get("fidelity"), bcast), MATH)

  @staticmethod
  def _fpu_bcast(e) -> bool:
    s0, out, row, col = e.src[0], e.dst, e.opts["row"], e.opts["col"]
    return (isinstance(s0, dsl.Tile) and s0.space == "L1" and not s0.transpose and not s0.valid and s0.faces <= 4 and col in (None, 0)
            and (out.rows == 16 or row is None) and s0.dtype in (dtypes.bf16, dtypes.f16, dtypes.fp8e4m3, dtypes.bfp8, dtypes.bfp4))

  @staticmethod
  def _fpu_reduce(e) -> bool:
    s0, kind, over = e.src[0], e.opts["kind"], e.opts["over"]
    if over not in ("rows", None) or not isinstance(s0, dsl.Tile) or s0.space != "L1" or s0.transpose or s0.valid or s0.rows != 16 or s0.faces > 4: return False
    return s0.dtype in ((dtypes.bf16, dtypes.bfp8, dtypes.bfp4) if kind == "max" else (dtypes.bf16, dtypes.bfp8, dtypes.bfp4, dtypes.fp8e4m3))

  def _hoist_loads(self, loop):
    if loop.bound.vmax <= 1: return {}
    mutated, cands, seen_nodes = set(self._writes(loop)), {}, set()
    other_faces = sum(x.faces for x in loop.initial if dsl._is_math(x))
    outer_val = lambda v: not isinstance(v, Val) or all((x.arg in self.indices if x.op in ("iter", "state", "result")
                                                         else (x.arg.id in self.values if x.op == "load_l1" and isinstance(x.arg, dsl.Tile) else True))
                                                        for x in v.walk())
    def visit_srcs(xs):
      for x in xs:
        if isinstance(x, dsl.Tile) and x.space == "L1":
          if x.id in self.values and x.id not in mutated and outer_val(x.offset):
            if (k := self.key(self._value(x), x.transpose)) not in self.invariant_loads: cands.setdefault(k, x)
        elif isinstance(x, dsl.Tile) and x.space == "Math" and x.id in self.nodes and x.id not in seen_nodes:
          seen_nodes.add(x.id)
          ne = self.nodes[x.id]
          if ne.op not in ("mma", "elwadd", "elwsub", "elwmul") and not (ne.op == "bcast" and self._fpu_bcast(ne)) and not (ne.op == "reduce" and self._fpu_reduce(ne)):
            visit_srcs(ne.src)
    def scan(body, top=True):
      nonlocal other_faces
      for e in body:
        if isinstance(e, dsl.Branch): other_faces += 1
        elif isinstance(e, dsl.Loop): other_faces += sum(x.faces for x in e.initial if dsl._is_math(x)); scan(e.body, False)
        elif e.op == "read": other_faces += 2 * e.dst.faces
        elif top and e.op in ("pack", "next"): visit_srcs(e.src)
    scan(loop.body)
    hoisted, used = {}, sum(r.faces for r in self.invariant_loads.values())
    for k, x in sorted(cands.items(), key=lambda kv: (kv[1].faces, kv[1].id)):
      if (other_faces == 0 and used + x.faces <= DST_F32_FACES) or (used + x.faces + other_faces <= DST_F32_FACES - 4):
        hoisted[k] = self._math(x); used += x.faces
    return hoisted

  def _loop(self, loop):
    self.origin, hoisted = loop.origin, self._hoist_loads(loop)
    states, taken = [], set()
    for x in loop.initial:
      if isinstance(x, Val): continue
      v = self._math(x)
      if v.id in taken and x.id in self.nodes and self.nodes[x.id].op == "zero": v = self._zero(x)
      taken.add(v.id); states.append(v)
    initial = tuple(self._scalar(x) for x in loop.initial if isinstance(x, Val))
    r = self._begin("RANGE", self._scalar(loop.bound), states)
    if loop.shard is not None: self.hints.append(ShardHint(r.opener, loop.shard, self.cores))
    self.indices[loop.index.arg] = r.index
    def bind(xs, refs, kind):
      it, slots = iter(refs), count()
      for x in xs:
        if isinstance(x, Val): self.indices[x.arg] = register(kind, (r.opener, next(slots)))
        else: self.values[x.id] = next(it)
    bind(loop.arguments, self.ops[r.opener].dst, "state")
    if initial or loop.test is not None:
      r = replace(r, scalars=initial, test=self._scalar(loop.test))
      self.ops[r.opener] = replace(self.ops[r.opener], arg=r)
    self.invariant_loads.update(hoisted)
    self._block(loop.body, loop.scope)
    updates = tuple(self._math(x) for x in loop.backedge if not isinstance(x, Val))
    for k in hoisted: self.invariant_loads.pop(k, None)
    if any(x.signature != y.signature for x, y in zip(states, updates, strict=True)):
      raise TypeError("loop carry update must match shape, dtype, face and validity")
    self.origin = loop.origin
    results = self._close(replace(r, scalars=tuple(self._scalar(x) for x in loop.backedge if isinstance(x, Val))) if initial else r, updates)
    del self.indices[loop.index.arg]
    for x in loop.arguments:
      if isinstance(x, Val): del self.indices[x.arg]
    bind(loop.results, results, "result")
    self.loads.clear(); self.held.clear()

  def _branch(self, b):
    if (pred := self._scalar(b.pred)).vmin == pred.vmax:
      if pred.vmin: self._block(b.taken, b.scopes[0])
      elif b.other is not None: self._block(b.other, b.scopes[1])
      return
    r = self._begin("IF", pred)
    self._block(b.taken, b.scopes[0])
    if b.other is not None: self._close(r, other=True); self._block(b.other, b.scopes[1])
    self._close(r); self.loads.clear(); self.held.clear()

  def _select(self, e, arms):
    pred, x, y = self._scalar(e.src[0]), e.src[1], e.src[2]
    def arm(i): self.loads.clear(); self.held.clear(); self._emit_group(arms[i]); return self._math((x, y)[i])
    if pred.vmin == pred.vmax: return arm(int(not pred.vmin))
    r = self._begin("IF", pred)
    self._close(r, (arm(0),), other=True)
    result, = self._close(r, (arm(1),))
    self.loads.clear(); self.held.clear()
    return result

  def _expr(self, e, following):
    src, out, kw = e.src, e.dst, e.opts
    match e.op:
      case "dram" | "l1":
        ref = self._like(out, row_major=out.row_major)
        if kw.get("shared"): self.shared.add(ref.id)
        if out.space == "DRAM": self.outputs.append(ref); self.unwritten.add(ref.id)
        else: self.scratch_l1[ref.id] = ref
        return ref
      case "barrier":
        grp = self.core.all if (g := self._scalar(kw["group"])) is None else g
        if not isinstance(grp, CoreGroup): raise TypeError("expected a worker group")
        m = grp.with_root(grp.root, 1).route(self)
        shared = tuple(self.scratch_l1[i] for i in sorted(self.shared & self.written_l1) if i not in self.published)
        if shared and self.scope: raise ValueError("publish shared L1 outside control flow")
        self.published.update((x.id, grp.bounds) for x in shared)
        return self._emit("COMM", shared, (), Barrier(m.leader, m.target, m.rect, m.peers), NCRISC)
      case "read" | "multicast" | "send" | "gather" | "exchange" | "remote_read" | "l1_copy":
        if isinstance(kw.get("to"), dsl.Tile) and kw["to"].space == "L1": self.loads.clear(); self.held.clear()
        return self._move(e.op, self._value(src[0]), out, **{k: self._value(v) for k, v in kw.items()})
      case "write":
        x, to = self._value(src[0]), self._value(src[1])
        self._use(to, write=True)
        if x.row_major != to.row_major or x.pitch != 1:
          raise ValueError("cannot mix row-major and tiled DRAM writes" if x.row_major != to.row_major else "expected contiguous DMA source")
        if x.space != "L1" or (x.faces, x.rows, x.dtype) != (to.faces, to.rows, to.dtype): raise TypeError("write shape or dtype mismatch")
        if to.id not in self.mutated_inputs:
          if has_param(to.offset) or any((r := self.ops[opener_of(k)].arg).test is not None or has_param(r.bound) for k in self.scope):
            raise ValueError("dynamic output write requires an input buffer")
          if not self.scope and self.cores > 1 and to.offset.op == "const": raise ValueError("duplicate output write across workers")
        self.unwritten.discard(to.id)
        self._emit("DMA", (x,), (to,), "write", NCRISC)
      case "store_l1":
        to = self._value(kw["to"]); self._use(to, write=True)
        self._emit("SCALAR", (), (to,), Store(self._scalar(src[0]), self._scalar(src[1])), BRISC)
        self.loads.clear(); self.held.clear()
      case "dst": return self._math(src[0])
      case "pack":
        result = self._pack(self._math(src[0]), out, **{k: self._value(v) for k, v in kw.items()})
        if kw["to"] is not None: self.loads.clear(); self.held.clear()
        return result
      case "stack": return self._emit("SFPU", tuple(map(self._math, src)), (self._like(out, "Dst"),), Stack(), MATH)
      case "elwadd" | "elwsub":
        b, a = self._unpack(self._value(src[0]), "B"), self._unpack(self._value(src[1]), "A", kw["T"])
        return self._emit("FPU", (b, a) if e.op == "elwadd" else (a, b), (self._like(out, "Dst"),), Matrix(e.op[3:], 1, kw.get("bcast", 0)), MATH)
      case "zero": return self._zero(out)
      case "splat": return self._emit("SFPU", (), (self._like(out, "Dst"),), Scalar(self._scalar(src[0])), MATH)
      case "mma" | "elwmul": return self._mma(e, following=following)
      case "reduce":
        if self._fpu_reduce(e):
          x = self._value(src[0])
          res = self._new("Dst", x.tiles, dtypes.f32, 1, block=(1, x.shape[-1]))
          b = self._emit("UNPACK", (), (self._new("B", (1,), dtypes.f16 if x.dtype in (dtypes.f16, dtypes.fp8e4m3) else dtypes.bf16, 16),), "ones", UNPACK)
          r = self._emit("FPU", (self._zero(res), b, self._unpack(x, "A")), (res,), Matrix("gmpool" if kw["kind"] == "max" else "sum_rows"), MATH)
          return self._reduce(r, kw["kind"], None) if kw["over"] is None else r
        return self._reduce(self._math(src[0]), **kw)
      case "bcast":
        row, col = kw["row"], kw["col"]
        if row is None and col is None: raise ValueError("bcast needs row=, col= or both")
        if self._fpu_bcast(e):
          x = self._value(src[0])
          if row is not None and (type(row) is not int or not 0 <= row < x.rows): raise IndexError("broadcast row outside face")
          return self._widen(x, out, bcast=2 * (row is not None) + (col == 0), row=row or 0)
        x = self._math(src[0])
        if x.dtype is not dtypes.f32 or x.valid: raise TypeError("broadcast requires an unpadded FP32 Dst value")
        if row is not None and (type(row) is not int or not 0 <= row < x.rows): raise IndexError("broadcast row outside face")
        if col is not None and (type(col) is not int or not 0 <= col < 16): raise IndexError("expected a static column in [0, 16)")
        if col and (row is not None or x.rows != 1 or x.faces != 1): raise TypeError("a column other than 0 requires a single unpadded row")
        return self._emit("SFPU", (x,), (self._like(out, "Dst"),), Bcast(row, col), MATH)
      case "lane":
        xs = tuple(map(self._math, src))
        if not xs: return self._emit("SFPU", (), (self._like(out, "Dst"),), Lanes(kw["expr"]), MATH)
        if kw["expr"] is not None: return self._lane(xs, kw["expr"])
        self._use(xs[0])
        if (i := next((i for i in range(len(self.ops) - 1, -1, -1) if any(y.id == xs[0].id for y in self.ops[i].dst)), None)) is not None:
          if isinstance(self.ops[i].arg, Lanes): self.ops[i] = replace(self.ops[i], arg=replace(self.ops[i].arg, pinned=True))
        return xs[0]
      case _: raise ValueError(f"unknown authored op {e.op}")

  def _need(self, xs, everything=False):
    ids = set(_l1_ids(xs))
    last = len(self.deferred) if everything else max((i + 1 for i, e in enumerate(self.deferred) if e.dst.id in ids), default=0)
    reads, self.deferred[:last] = self.deferred[:last], []
    for e in reads: self._effect(e)

  def _effect(self, e):
    self.origin = e.origin
    result = self._expr(e, None)
    if e.dst is not None and (e.op != "pack" or e.opts["to"] is None): self.values[e.dst.id] = result

  def _block(self, body, scope):
    self.loads.clear(); self.held.clear()
    outer, self.deferred = getattr(self, "deferred", []), []
    for i, e in enumerate(body):
      if isinstance(e, dsl.Expr) and e.op == "read": self.deferred.append(e); continue
      group = self._pending(self._roots(e), scope)
      for b, at in self._writes(e).items():
        group |= self._pending([n for n, s in self.scopes.items() if s == scope and n not in self.values and n in self.users
                                and self.nodes[n].seq < at and b in _l1_ids(self.nodes[n].src)], scope)
      if group: self._emit_group(group | self._companions(group, body[i:], scope))
      self._need((), everything=True)
      if isinstance(e, dsl.Loop): self._loop(e)
      elif isinstance(e, dsl.Branch): self._branch(e)
      elif e.op != "next": self.held.clear(); self._effect(e)
    self._need((), everything=True)
    self.deferred = outer

  def run(self) -> KernelProgram:
    for x in self.g.inputs:
      self.values[x.id] = ref = self._like(x, row_major=x.row_major)
      self.inputs.append(ref)
    self._block(self.g.body, 0)
    result = tuple(map(self._value, self.mem_outputs))
    in_slot, returned = {x.id: i for i, x in enumerate(self.inputs)}, {x.id: x for x in result if isinstance(x, MemRef)}
    if len(returned) != len(result) or any(returned.get(x.id) is not x for x in self.outputs):
      raise ValueError("return each fresh output once, as a whole buffer")
    if self.unwritten: raise ValueError("unwritten DRAM output")
    used = {x.id for o in self.ops for x in o.src}
    allowed = {x.id: x for x in (*self.outputs, *self.inputs)} | {
      x.id: x for o in self.ops if not o.scope for x in o.dst if x.space == "L1" and x.id not in used and x.id not in self.scratch_l1}
    for k, scratch in self.scratch_l1.items():
      if k in returned and k not in self.written_l1: raise ValueError("unwritten L1 output")
      if not scratch.scope and k in self.written_l1: allowed[k] = scratch
    if any(allowed.get(x.id) is not x or (x.id in in_slot and x.id not in self.mutated_inputs) for x in result):
      raise ValueError("return each fresh output once (expected a whole L1 or DRAM buffer)")
    outputs = result + tuple(x for x in self.inputs if x.id in self.mutated_inputs and x.id not in returned)
    if not outputs: raise ValueError("return each fresh output once or mutate an input")
    updates = tuple((i, in_slot[x.id]) for i, x in enumerate(outputs) if x.id in in_slot)
    return KernelProgram(self.g.name, self.grid, self.cores, tuple(self.inputs), outputs, tuple(self.ops),
                         params=tuple(self.g.params), updates=updates, scratch=tuple(self.scratch_l1.values()),
                         return_count=len(result), hints=tuple(self.hints))

def lower_graph(g: dsl.Graph, mem_outputs: tuple[dsl.Tile, ...]) -> KernelProgram: return _Tracer(g, mem_outputs).run()
