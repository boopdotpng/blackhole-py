"""Emit BRISC and NCRISC programs from the verified schedule."""
from __future__ import annotations
import struct
from typing import cast
from tinybh.hw import cfg
from tinybh.kernel.asm import RInst, RV32Builder, S0, ZERO, _s32
from tinybh.kernel.ir import Atomic, Barrier, BRISC, Copy, Gather, Group, LINK, Loop, NCRISC, Send, When
from tinybh.kernel.place import CompileError
from tinybh.kernel.sym import Const, Sym, Var, sym
from tinybh.kernel.stream import STREAM_BYTES, STREAM_MAX_DIMS, STREAM_PEER, Stream
from tinybh.kernel.protocol import SendPlan
from tinybh.kernel.sync import Counter
from tinybh.kernel.view import Buf
from tinybh.kernel.plan import KernelPlan, NAMES

def _noc_ptr(plan:KernelPlan, b:RV32Builder, buf:Buf):
  rd = b.vreg()
  b.emit(RInst("addi", rd=rd, rs1=S0, imm=plan.kernargs[buf.slot]))
  return rd

def _wait(b:RV32Builder, c:Counter):
  b.call(cfg.FW_WAIT, b.li(c.addr), b.eval_sym(c.target))

def _post(b:RV32Builder, counters):
  if not counters: return
  b.call(cfg.FW_WAIT, ZERO, ZERO)
  b.emit(RInst("fence"))
  for c in counters: b.st(ZERO, b.eval_sym(c.target), c.addr)
  b.emit(RInst("fence"))

def _share(plan:KernelPlan, b:RV32Builder, spec:Stream, t:int):
  s, g, share = spec.s, spec.s.route, spec.share
  first, depth = spec.first, spec.pb.depth
  if share.rendezvous:
    line = b.eval_sym(share.credits + (first % depth)*16)
    b.gate(g.me.ne(g.lead), lambda: b.call(cfg.FW_BCAST, line, ZERO, b.eval_sym(g.coord + (g.noc << 24)), ZERO, ZERO))
  def lead():
    if share.rendezvous: b.call(cfg.FW_WAIT, line, b.eval_sym((first // depth + 1) * (g.n-1)))
    if spec.rows == 1:
      b.call(cfg.FW_SHARE, _noc_ptr(plan, b, spec.dram.buf), b.eval_sym(spec.rem), b.eval_sym(spec.l1_addr),
             b.li(spec.row_bytes), b.li(share.flag), b.eval_sym(first+1), b.eval_sym(g.rect))
    else: _emit_stream_multi(plan, b, (spec,), t)
  b.gate(g.me.eq(g.lead), lead)

def _emit_stream_multi(plan:KernelPlan, b:RV32Builder, specs:tuple[Stream,...], t:int) -> None:
  args_base = plan.stream_args[t]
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
      oa = out_addr if out_addr is not None else (plan.zero + 4 if post is None else post.addr)
      fields = (sp.rem, _s32(step0), sp.l1_addr, sp.row_bytes, sp.depth_sym, total,
                wait.addr if wait else 0, oa, first, rect, cred, peers, sp.phase,
                sp.rows if sp.rows > 1 else 0, sp.pitch, sp.l1_stride, sp.slot_step, (ndims-1) << 8)
      base = b.li(desc_addr)
      b.st(base, _noc_ptr(plan, b, dram.buf), 0)
      for i,v in enumerate(fields, 1): b.st(base, b.eval_sym(v), 4*i)
      b.st(base, dims_ptr, 76)

    if not isinstance(s.route, Group): fill_dma(); continue
    g, share = s.route, sp.share
    out_addr = share.flag
    if not outer_path:
      fill_dma(g.rect, out_addr=out_addr)
      continue
    if share.ready is not None:
      # The local alias edge protects this core. Before slot zero, prove
      # all other cores have also retired their previous consumers.
      def ready():
        line = b.li(share.ready)
        b.call(cfg.FW_WAIT, ZERO, ZERO)
        b.gate(g.me.ne(g.lead), lambda: b.call(cfg.FW_BCAST, line, ZERO, b.eval_sym(g.coord + (g.noc << 24)), ZERO, ZERO))
        b.gate(g.me.eq(g.lead), lambda: b.call(cfg.FW_WAIT, line, b.eval_sym(g.n-1)))
      b.gate(first.eq(0) & (total > 0), ready)
    def fill_lead(): fill_dma(g.rect, share.credits, g.n-1 if wait else Const(0), out_addr=out_addr)
    def fill_peer():
      ptot = sp.peer_steps
      base = b.li(desc_addr)
      b.st(base, b.eval_sym(ptot), 4 * 6); b.st(base, ZERO if wait is None else b.li(wait.addr), 4 * 7)
      b.st(base, b.eval_sym(first), 4 * 9); b.st(base, b.eval_sym(g.coord + (g.noc << 24)), 4 * 10)
      b.st(base, b.li(pb.depth), 4 * 5)
      b.st(base, b.li(share.credits), 4 * 11)
      b.st(base, b.li(1), 4 * 12)
      b.st(base, b.li(STREAM_PEER), 4 * 18)
    b.gate(g.me.eq(g.lead), fill_lead)
    b.gate(g.me.ne(g.lead), fill_peer)

  b.emit(RInst("fence"))
  b.call(cfg.FW_STREAM, b.li(args_base), b.li(len(specs)))

def _emit_send(plan:KernelPlan, b:RV32Builder, s:Copy, send:SendPlan):
  # The receiver lends a slot to the sender. The flag travels behind the
  # payload on the same virtual channel, so it can also publish the result.
  g, arrival = s.route, send.arrival
  b.gate(g.frm.ne(0), lambda: b.call(cfg.FW_BCAST, b.eval_sym(send.credit_addr), ZERO,
                                     b.eval_sym(g.frm + (1 << 24)), ZERO, ZERO))
  def transfer():
    b.call(cfg.FW_WAIT, b.eval_sym(send.credit_addr), b.eval_sym(send.credit))
    b.call(cfg.FW_SEND, b.eval_sym(g.to), b.eval_sym(plan.l1_addr(s.dst,NCRISC)), b.eval_sym(plan.l1_addr(s.src,NCRISC)),
           b.li(int(s.src.nbytes)), b.li(arrival.addr), b.eval_sym(arrival.target), ZERO, ZERO)
  b.gate(g.to.ne(0), transfer)
  if send.publish: b.gate(g.frm.eq(0), lambda: _post(b,(arrival,)))
  else:
    b.call(cfg.FW_WAIT, ZERO, ZERO)
    b.gate(g.frm.ne(0), lambda: _wait(b,arrival))

def _emit_gather(plan:KernelPlan, b:RV32Builder, s:Copy):
  arrival, noc1 = plan.sent[s], 1 << 24
  b.gate(s.route.to.ne(0), lambda: (
    b.call(cfg.FW_SEND, b.eval_sym(s.route.to), b.eval_sym(plan.l1_addr(s.dst, NCRISC)),
           b.eval_sym(plan.l1_addr(s.src, NCRISC)), b.li(int(s.src.nbytes)), ZERO, ZERO, ZERO, ZERO),
    b.call(cfg.FW_WAIT, ZERO, ZERO),
    b.call(cfg.FW_BCAST, b.li(arrival), ZERO, b.eval_sym(s.route.to + noc1), ZERO, ZERO)))
  b.gate(plan.arrivals[s].ne(0), lambda: b.call(cfg.FW_WAIT, b.li(arrival), b.eval_sym(plan.arrivals[s])))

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

def emit_noc(plan:KernelPlan, t:int, b:RV32Builder):
  program = plan.schedules[t]
  def finish(waits, drain=False):
    if waits and drain: b.call(cfg.FW_WAIT, ZERO, ZERO)
    for w in waits: b.gate(w.cond, lambda: _wait(b,w.counter))
  def advance(x, amount):
    if x in plan.counts:
      b.st(ZERO, b.eval_sym(plan._count_var(x,t)+amount), plan.counts[x]+4*t)
      b.emit(RInst("fence"))
  def walk(steps):
    for k in steps:
      x = k.node
      for c in k.waits: _wait(b,c)
      if k.streams:
        if isinstance(x,Copy) and k.streams[0].share: _share(plan,b,k.streams[0],t)
        else: _emit_stream_multi(plan,b,k.streams,t)
        finish(k.retire,drain=True)
        if isinstance(x,Loop): advance(x,sym(x.n))
      elif isinstance(x, Loop):
        b.loop(x.var, x.n, lambda _: walk(k.body))
        advance(x,sym(x.n))
      elif isinstance(x, When):
        def gated():
          walk(k.body)
          advance(x,1)
        b.gate(x.cond,gated)
      elif isinstance(x, Barrier) or isinstance(x.route, Group): _emit_bcast_l1(plan,b,x,t)
      elif isinstance(x.route, Atomic):
        b.call(cfg.FW_WAIT, ZERO, ZERO)
        b.call(cfg.FW_ATOMIC, b.eval_sym(plan.l1_addr(x.dst,t)), b.eval_sym(x.src._scalar()), b.li(plan.atomic))
      elif x.route is LINK: _emit_exchange(plan,b,x)
      elif isinstance(x.route, Send): _emit_send(plan,b,x,k.send)
      elif isinstance(x.route, Gather): _emit_gather(plan,b,x)
      else: raise CompileError(f"unsupported NoC statement {type(x).__name__} on {NAMES[t]}")
      finish(k.landed)
      _post(b,k.posts)
  def run_all():
    walk(program.body)
    finish(program.exit)
    if b.insts: b.call(cfg.FW_WAIT, ZERO, ZERO)
    finish(program.retire)
  if not isinstance(plan.cores_sym, Const):
    b.gate(Var("core_id", 0, max(0, plan.cores - 1), "special") < plan.cores_sym, run_all)
  else: run_all()
