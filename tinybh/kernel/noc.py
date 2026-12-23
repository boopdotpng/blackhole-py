"""Emit BRISC and NCRISC programs from the verified schedule."""
from __future__ import annotations
import struct
from typing import cast
from tinybh.hw import cfg
from tinybh.kernel.asm import RInst, RV32Builder, S0, ZERO, _s32
from tinybh.kernel.ir import Atomic, Barrier, BRISC, Copy, Gather, Group, LINK, Loop, NCRISC, Node, Send, Stmt, When, iter_stmts
from tinybh.kernel.place import CompileError, node_trips
from tinybh.kernel.sym import Const, Sym, Var, sym
from tinybh.kernel.stream import STREAM_BYTES, STREAM_MAX_DIMS, STREAM_PEER, Stream, analyze_stream
from tinybh.kernel.sync import Edge
from tinybh.kernel.view import Buf
from tinybh.kernel.plan import KernelPlan, NAMES

def _noc_ptr(plan:KernelPlan, b:RV32Builder, buf:Buf):
  rd = b.vreg()
  b.emit(RInst("addi", rd=rd, rs1=S0, imm=plan.kernargs[buf.slot]))
  return rd

def _noc_wait(plan:KernelPlan, b:RV32Builder, e:Edge, t:int):
  b.call(cfg.FW_WAIT, b.li(plan.ctr[e]), b.eval_sym(plan._ctr_target(e, t, wait=True)))

def _noc_post(plan:KernelPlan, b:RV32Builder, es:list[Edge], t:int):
  if not (ctrs := list({plan.ctr[e]: e for e in es if e in plan.ctr}.values())): return
  b.call(cfg.FW_WAIT, ZERO, ZERO)
  b.emit(RInst("fence"))
  for e in ctrs: b.st(ZERO, b.eval_sym(plan._ctr_target(e, t)), plan.ctr[e])
  b.emit(RInst("fence"))

def _single_stream(plan:KernelPlan, b, s, t, post):
  spec, error = analyze_stream(plan, s, (), None, post, t, ())
  if spec is None: raise CompileError(f"invalid DMA: {error}")
  if any(v.kind == "scalar" for v in spec.rem.vars()): b.call(cfg.FW_WAIT, ZERO, ZERO)
  if not isinstance(g := s.route, Group):
    _emit_stream_multi(plan, b, [spec], t, [])
    return
  first, depth, cred = spec.first, plan.bufs[s.dst.buf].depth, plan.credits[s]
  ready = plan.prior[s] or any(node_trips(l) > 1 for l in plan.path[s])
  if ready:
    line = b.eval_sym(cred + (first % depth)*16)
    b.gate(g.me.ne(g.lead), lambda: b.call(cfg.FW_BCAST, line, ZERO, b.eval_sym(g.coord + (g.noc << 24)), ZERO, ZERO))
  def lead():
    if ready: b.call(cfg.FW_WAIT, line, b.eval_sym((first // depth + 1) * (g.n-1)))
    if spec.rows == 1:
      b.call(cfg.FW_SHARE, _noc_ptr(plan, b, spec.dram.buf), b.eval_sym(spec.rem), b.eval_sym(spec.l1_addr),
             b.li(spec.row_bytes), b.li(plan.ctr[post] if post else cred+4), b.eval_sym(first+1), b.eval_sym(g.rect))
    else: _emit_stream_multi(plan, b, [spec], t, [])
  b.gate(g.me.eq(g.lead), lead)

def _drain_credits(plan:KernelPlan, b, s, count):
  # A completed kernel clears control words. Retire the last partial wave too.
  depth, g = plan.bufs[s.dst.buf].depth, s.route
  def lead():
    b.call(cfg.FW_WAIT, ZERO, ZERO)
    for i in range(depth):
      target = ((count + depth-1-i) // depth) * (g.n-1)
      if target.vmax: b.call(cfg.FW_WAIT, b.li(plan.credits[s] + 16*i), b.eval_sym(target))
  b.gate(g.me.eq(g.lead), lead)

def _emit_stream_multi(plan:KernelPlan, b:RV32Builder, specs:list[Stream], t:int, outer_shares:list[Copy]) -> None:
  args_base, in_when_drain = plan.stream_args[t], list[tuple[Copy, Sym]]()
  for k, sp in enumerate(specs):
    s, dram, pb = sp.s, sp.dram, sp.pb
    merged, total, first, wait, post, outer_path = sp.merged, sp.total, sp.first, sp.wait, sp.post, sp.outer_path
    ndims, desc_addr = len(merged), args_base + k * STREAM_BYTES

    def fill_dma(rect:Sym=Const(0), cred:int=0, peers:Sym=Const(0), out_addr:int|None=None):
      step0 = merged[0][1]
      if ndims == 1: dims_ptr = ZERO
      elif all(isinstance(dm, Const) for dm, _ in merged):
        dims_ptr = b.rodata(struct.pack(f"<{ndims * 2}I", *(v for dm, stp in merged for v in (int(cast(Const, dm).val), stp & 0xffffffff))))
      else:
        db = b.li(plan.stream_dims[t] + k * STREAM_MAX_DIMS * 8)
        for d_i, (dm, stp) in enumerate(merged):
          b.st(db, b.eval_sym(dm), 8 * d_i); b.st(db, b.li(_s32(stp)), 8 * d_i + 4)
        dims_ptr = db
      oa = out_addr if out_addr is not None else (plan.zero + 4 if post is None else plan.ctr[post])
      fields = (sp.rem, _s32(step0), sp.l1_addr, sp.row_bytes, sp.depth_sym, total,
                plan.ctr[wait] if wait else 0, oa, first, rect, cred, peers, sp.phase,
                sp.rows if sp.rows > 1 else 0, sp.pitch, sp.l1_stride, sp.slot_step, (ndims-1) << 8)
      base = b.li(desc_addr)
      b.st(base, _noc_ptr(plan, b, dram.buf), 0)
      for i,v in enumerate(fields, 1): b.st(base, b.eval_sym(v), 4*i)
      b.st(base, dims_ptr, 76)

    if not isinstance(s.route, Group): fill_dma(); continue
    g, need_credits = s.route, wait is not None
    has_outer_loop = any(isinstance(l, Loop) for l in outer_path[1:])
    has_outer_when = any(isinstance(l, When) for l in outer_path[1:])
    out_addr = plan.ctr[post] if (post is not None and s in plan.posts_itself) else plan.credits[s] + 4
    if not outer_path:
      fill_dma(g.rect, out_addr=out_addr)
      continue
    if s in plan.ready:
      # The local alias edge protects this core. Before slot zero, prove
      # all other cores have also retired their previous consumers.
      def ready():
        line = b.li(plan.ready[s])
        b.call(cfg.FW_WAIT, ZERO, ZERO)
        b.gate(g.me.ne(g.lead), lambda: b.call(cfg.FW_BCAST, line, ZERO, b.eval_sym(g.coord + (g.noc << 24)), ZERO, ZERO))
        b.gate(g.me.eq(g.lead), lambda: b.call(cfg.FW_WAIT, line, b.eval_sym(g.n-1)))
      b.gate(first.eq(0) & (total > 0), ready)
    def fill_lead(): fill_dma(g.rect, plan.credits[s], g.n-1 if need_credits else Const(0), out_addr=out_addr)
    def fill_peer():
      ptot: Sym = (total if has_outer_loop else (total > pb.depth).where(total - pb.depth, 0)) if need_credits else Const(0)
      base = b.li(desc_addr)
      b.st(base, b.eval_sym(ptot), 4 * 6); b.st(base, ZERO if wait is None else b.li(plan.ctr[wait]), 4 * 7)
      b.st(base, b.eval_sym(first), 4 * 9); b.st(base, b.eval_sym(g.coord + (g.noc << 24)), 4 * 10)
      b.st(base, b.li(pb.depth), 4 * 5)
      b.st(base, b.li(plan.credits[s]), 4 * 11)
      b.st(base, b.li(1), 4 * 12)
      b.st(base, b.li(STREAM_PEER), 4 * 18)
    b.gate(g.me.eq(g.lead), fill_lead)
    b.gate(g.me.ne(g.lead), fill_peer)
    if has_outer_loop and need_credits:
      if has_outer_when: in_when_drain.append((s, first + total))
      elif s not in outer_shares: outer_shares.append(s)

  b.emit(RInst("fence"))
  b.call(cfg.FW_STREAM, b.li(args_base), b.li(len(specs)))
  for s, tgt in in_when_drain: _drain_credits(plan, b, s, tgt)

def _emit_send(plan:KernelPlan, b:RV32Builder, s:Copy, posts:list[Edge]):
  line, noc1 = plan.sent[s], 1 << 24
  if s in plan.sync_send:
    ep = plan.epoch(plan.path[s], NCRISC)
    arrival, target = line, ep + 1
    cred_addr, cred_val = cast(Sym, Const(line + 16)), target
    if s in plan.round_credits: cred_addr, cred_val = ep * 16 + (line + 16), Const(1)
    b.gate(s.route.frm.ne(0), lambda: b.call(cfg.FW_BCAST, b.eval_sym(cred_addr), ZERO, b.eval_sym(s.route.frm + noc1), ZERO, ZERO))
    b.gate(s.route.to.ne(0), lambda: (
      b.call(cfg.FW_WAIT, b.eval_sym(cred_addr), b.eval_sym(cred_val)),
      b.call(cfg.FW_SEND, b.eval_sym(s.route.to), b.eval_sym(plan.l1_addr(s.dst, NCRISC)),
             b.eval_sym(plan.l1_addr(s.src, NCRISC)), b.li(int(s.src.nbytes)), b.li(arrival), b.eval_sym(target), ZERO, ZERO)))
    b.call(cfg.FW_WAIT, ZERO, ZERO)
    b.gate(s.route.frm.ne(0), lambda: b.call(cfg.FW_WAIT, b.li(arrival), b.eval_sym(target)))
    _noc_post(plan, b, posts, NCRISC)
    return
  dst_b = plan.bufs[s.dst.buf]
  there, here = [e for e in posts if e.ring is dst_b], [e for e in posts if e.ring is not dst_b]
  t_e, h_e = next(iter(there), None), next(iter(here), None)
  f_a, f_v = (ZERO, ZERO) if t_e is None else (b.li(plan.ctr[t_e]), b.eval_sym(plan.epoch(t_e.path, NCRISC) + 1))
  d_a, d_v = (ZERO, ZERO) if h_e is None else (b.li(plan.ctr[h_e]), b.eval_sym(plan.epoch(h_e.path, NCRISC) + 1))
  b.gate(s.route.frm.ne(0), lambda: b.call(cfg.FW_BCAST, b.li(line), ZERO, b.eval_sym(s.route.frm + noc1), ZERO, ZERO))
  b.gate(s.route.to.ne(0), lambda: (
    b.call(cfg.FW_WAIT, b.li(line), b.eval_sym(plan.epoch(plan.path[s], NCRISC) + 1)),
    b.call(cfg.FW_SEND, b.eval_sym(s.route.to), b.eval_sym(plan.l1_addr(s.dst, NCRISC)),
           b.eval_sym(plan.l1_addr(s.src, NCRISC)), b.li(int(s.src.nbytes)), f_a, f_v, d_a, d_v)))
  if here[:1]: b.gate(s.route.to.eq(0), lambda: _noc_post(plan, b, here[:1], NCRISC))
  if here[1:]: _noc_post(plan, b, here[1:], NCRISC)
  if there: b.gate(s.route.frm.eq(0), lambda: _noc_post(plan, b, there, NCRISC))

def _emit_gather(plan:KernelPlan, b:RV32Builder, s:Copy, posts:list[Edge]):
  arrival, noc1 = plan.sent[s], 1 << 24
  b.gate(s.route.to.ne(0), lambda: (
    b.call(cfg.FW_SEND, b.eval_sym(s.route.to), b.eval_sym(plan.l1_addr(s.dst, NCRISC)),
           b.eval_sym(plan.l1_addr(s.src, NCRISC)), b.li(int(s.src.nbytes)), ZERO, ZERO, ZERO, ZERO),
    b.call(cfg.FW_WAIT, ZERO, ZERO),
    b.call(cfg.FW_BCAST, b.li(arrival), ZERO, b.eval_sym(s.route.to + noc1), ZERO, ZERO)))
  b.gate(plan.arrivals[s].ne(0), lambda: b.call(cfg.FW_WAIT, b.li(arrival), b.eval_sym(plan.arrivals[s])))
  _noc_post(plan, b, posts, NCRISC)

def _emit_bcast_l1(plan:KernelPlan, b:RV32Builder, s:Copy|Barrier, t:int):
  # Rendezvous on the local worker first, then the group's leader. Every
  # arrival and release is monotonic, including repeated barriers in loops.
  g, line, target = s.route, plan.sent[s], plan.epoch(plan.path[s], t)+1
  b.call(cfg.FW_WAIT, ZERO, ZERO)
  if isinstance(s, Barrier):
    if t == BRISC:
      b.st(ZERO, b.eval_sym(target), line+32+4*t)
      b.emit(RInst("fence"))
      b.call(cfg.FW_WAIT, b.li(line), b.eval_sym(target))
      return
    for r in range(4): b.call(cfg.FW_WAIT, b.li(line+32+4*r), b.eval_sym(target))
  def leader():
    b.gate(g.n > 1, lambda: b.call(cfg.FW_WAIT, b.li(line+16), b.eval_sym(target * (g.n-1))))
    addr, size = (ZERO, ZERO) if isinstance(s, Barrier) else (b.eval_sym(plan.l1_addr(s.dst, t)), b.li(int(s.dst.nbytes)))
    b.call(cfg.FW_BCAST, addr, size, b.eval_sym(g.rect | noc), b.li(line), b.eval_sym(target))
  noc = int(t == NCRISC) << 24
  b.gate(g.me.ne(g.lead), lambda: (
    b.call(cfg.FW_BCAST, b.li(line+16), ZERO, b.eval_sym(g.coord + noc), ZERO, ZERO),
    b.call(cfg.FW_WAIT, b.li(line), b.eval_sym(target))))
  b.gate(g.me.eq(g.lead), leader)

def _emit_exchange(plan:KernelPlan, b:RV32Builder, s:Copy):
  b.call(cfg.FW_EXCHANGE, b.eval_sym(plan.l1_addr(s.src, BRISC)), b.eval_sym(plan.l1_addr(s.dst, BRISC)),
         b.li(int(s.src.nbytes)), b.li(plan.cores), b.li(plan.exchange_ctrl))
  b.emit(RInst("fence"))

def _emit_landed(plan:KernelPlan, b:RV32Builder, t:int, x:Node, path:tuple[Loop|When, ...], waited:set[Stmt]):
  for s in (iter_stmts(x.body) if isinstance(x, (Loop, When)) else [x]):
    if s.risc != t or s not in plan.credits or s in plan.posts_itself or s in waited: continue
    waited.add(s)
    target, active = plan.epoch(path, t) + 1, Const(True)
    for l in plan.path[s][len(path):]:
      if isinstance(l, When): active = active & l.cond
      else: target = plan._count_var(l, t) if l in plan.counts else target * sym(l.n)
    b.gate(active, lambda: b.call(cfg.FW_WAIT, b.li(plan.credits[s]+4), b.eval_sym(target)))

def emit_noc(plan:KernelPlan, t:int, b:RV32Builder):
  waited_shares: set[Stmt] = set()
  outer_shares: list[Copy] = []
  def walk(l:Loop|When, path:tuple[Loop|When, ...]):
    for i, x in enumerate(l.body):
      if t not in plan.riscs[x]: continue
      waits, posts = plan._sync_at(l, i, t)
      for e in waits: _noc_wait(plan, b, e, t)
      if isinstance(x, Loop):
        if specs := plan.streams.get((x,t)):
          if any(v.kind == "scalar" for sp in specs for v in sp.rem.vars()): b.call(cfg.FW_WAIT, ZERO, ZERO)
          _emit_stream_multi(plan, b, specs, t, outer_shares)
        else: b.loop(x.var, x.n, lambda _: walk(x, (*path, x)))
        if x in plan.counts:
          caddr = plan.counts[x] + 4 * t
          b.st(ZERO, b.eval_sym(plan._count_var(x, t) + sym(x.n)), caddr)
          b.emit(RInst("fence"))
      elif isinstance(x, When):
        def gated():
          walk(x, (*path, x))
          if x in plan.counts:
            b.st(ZERO, b.eval_sym(plan._count_var(x, t)+1), plan.counts[x]+4*t)
            b.emit(RInst("fence"))
        b.gate(x.cond, gated)
      elif isinstance(x, Barrier) or isinstance(x.route, Group) and x.src.buf.l1:
        _emit_bcast_l1(plan, b, x, t)
      elif isinstance(x.route, Atomic):
        b.call(cfg.FW_WAIT, ZERO, ZERO)
        b.call(cfg.FW_ATOMIC, b.eval_sym(plan.l1_addr(x.dst,t)), b.eval_sym(x.src._scalar()), b.li(plan.atomic))
      elif x.route is LINK: _emit_exchange(plan, b, x)
      elif isinstance(x.route, Send):
        _emit_send(plan, b, x, posts); posts = []
      elif isinstance(x.route, Gather):
        _emit_gather(plan, b, x, posts); posts = []
      elif isinstance(x, Copy) and x.dma:
        own = plan.bufs[x.local.buf]
        p_e = next((e for e in posts if e.ring is own), None) if (x not in plan.credits or x in plan.posts_itself) else None
        _single_stream(plan, b, x, t, p_e)
        posts = [e for e in posts if p_e is None or plan.ctr[e] != plan.ctr[p_e]]
      else: raise CompileError(f"unsupported NoC statement {type(x).__name__} on {NAMES[t]}")
      if x in plan.credits or (x,t) in plan.streams: _emit_landed(plan, b, t, x, path, waited_shares)
      _noc_post(plan, b, posts, t)

  def run_all():
    walk(plan.root, (plan.root,))
    if b.insts: b.call(cfg.FW_WAIT, ZERO, ZERO)
    for s in outer_shares:
      n_ever = Const(1)
      for l in plan.path[s][1:]:
        if isinstance(l, Loop): n_ever = plan._count_var(l, t) if l in plan.counts else n_ever * sym(l.n)
      _drain_credits(plan, b, s, n_ever)

  if not isinstance(plan.cores_sym, Const):
    b.gate(Var("core_id", 0, max(0, plan.cores - 1), "special") < plan.cores_sym, run_all)
  else: run_all()
