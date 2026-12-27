from __future__ import annotations
from tinybh.asm import S0, ZERO, RInst
from tinybh.runtime import abi
from .uop import Multicast, val

def _emit_multicast(e, o, first):
  group = o.arg
  slot = e.p.placement[o.dst[0].id]
  depth = slot.depth
  fresh = (depth == 1 or slot.ring == o.scope) and all(
    s is slot or slot.end <= s.at or s.end <= slot.at for s in e.p.placement.values() if s.output is None
  )
  leader, done = e.scalar(group.leader), e.label()
  e.scalar_stack.append({})
  if not fresh or o.scope != slot.ring or (slot.index is not None and slot.index.vmax >= depth):
    root, issue = e.label(), e.label()
    if fresh: e.emit(RInst("blt", rs1=first, rs2=e.li(depth), label=issue))
    credit = e.li(e.credit_slots[o.id] + 16)
    if depth > 1:
      offset = e.op("rem", first, e.li(depth))
      credit = e.op("add", credit, e.op("slli", offset, imm=4))
    visit = e.op("div", first, e.li(depth)) if depth > 1 else first
    target = e.op("mul", visit if fresh else e.op("addi", visit, imm=1), e.scalar(group.peers))
    dest = e.scalar(group.target)
    e.emit(RInst("bne", rs1=leader, rs2=ZERO, label=root))
    e.fw.atomic(credit, dest)
    e.emit(RInst("j", label=done))
    e.emit(RInst("label", label=root))
    e.fw.wait(credit, target)
    e.emit(RInst("label", label=issue))
    e.scalar_stack[-1].clear()
  e.emit(RInst("beq", rs1=leader, rs2=ZERO, label=done))
  return done

def emit_dma(e, o, post=None):
  src, dst = o.src[0], o.dst[0]
  remote, local = (src, dst) if src.space == "DRAM" else (dst, src)
  desc = abi.KERNEL_CTRL + 80 * e.role
  group = o.arg if isinstance(o.arg, Multicast) else None
  flag = post.slot if post else e.credit_slots[o.id] if group else 0
  first = e.ld(ZERO, flag + 8) if flag else ZERO
  if flag:
    seq = e.op("addi", first, imm=1)
    e.st(ZERO, seq, flag + 8)
  if group: done = _emit_multicast(e, o, first)
  rows = remote.shape[0] if remote.row_pitch else 1
  size = local.nbytes // rows
  fields = (
    e.op("addi", S0, imm=e.args[remote.id]), e.scalar(remote.offset * remote.stride), ZERO, e.address(local),
    e.li(size), e.li(1), e.li(1), ZERO, e.li(flag), first, e.scalar(group.rect) if group else ZERO, ZERO, ZERO, ZERO,
    e.li(rows if rows > 1 else 0), e.li(remote.row_pitch * remote.stride), e.li(size if rows > 1 else 0),
  )
  for i, v in enumerate(fields): e.st(ZERO, v, desc + i * 4)
  e.emit(RInst("fence"))
  e.fw.stream(desc)
  if group:
    e.scalar_stack.pop()
    e.emit(RInst("label", label=done))
    if not post: e.fw.wait(flag, seq)
  e.dma_dirty = True

def _copy_l1_words(e, dst_reg, src_reg, nbytes: int):
  if nbytes <= 0: return
  d, s, left, top = e.vreg(), e.vreg(), e.vreg(), e.label()
  e.emit(RInst("addi", d, dst_reg, imm=0))
  e.emit(RInst("addi", s, src_reg, imm=0))
  e.emit(RInst("li", left, imm=nbytes))
  e.emit(RInst("label", label=top))
  e.st(d, e.ld(s, 0), 0)
  e.emit(RInst("addi", s, s, imm=4))
  e.emit(RInst("addi", d, d, imm=4))
  e.emit(RInst("addi", left, left, imm=-4))
  e.emit(RInst("bne", rs1=left, rs2=ZERO, label=top))
  e.emit(RInst("fence"))

def emit_collective(e, o):
  e._drain_dma()
  flag = e.credit_slots[o.id]
  credit = flag + 16
  first = e.ld(ZERO, flag + 8)
  seq = e.op("addi", first, imm=1)
  e.st(ZERO, seq, flag + 8)
  src, dst = o.src[0], o.dst[0]
  match o.kind:
    case "BCAST_L1":
      g = o.arg
      leader, root_lbl, done_lbl = e.scalar(g.leader), e.label(), e.label()
      e.emit(RInst("bne", rs1=leader, rs2=ZERO, label=root_lbl))
      with e.scoped_scalars():
        e.fw.atomic(e.li(credit), e.scalar(g.target))
        e.fw.wait(e.li(flag), seq)
      e.emit(RInst("j", label=done_lbl))
      e.emit(RInst("label", label=root_lbl))
      with e.scoped_scalars():
        e.fw.wait(e.li(credit), e.op("mul", seq, e.scalar(g.peers)))
        same_slot = (src.id in e.p.placement and dst.id in e.p.placement
                     and e.p.placement[src.id].at == e.p.placement[dst.id].at
                     and src.offset is val(0) and e.p.placement[src.id].depth == 1)
        if not same_slot: _copy_l1_words(e, e.address(dst), e.address(src), dst.nbytes)
        e.fw.bcast(e.address(dst), e.li(dst.nbytes), e.scalar(g.rect), e.li(flag), seq)
      e.emit(RInst("label", label=done_lbl))
    case "SEND":
      s = o.arg
      sp, rp = e.scalar(s.send_pred), e.scalar(s.recv_pred)
      with e.when(rp): e.fw.atomic(e.li(credit), e.scalar(s.from_peer | (1 << 24)))
      with e.when(sp):
        e.fw.wait(e.li(credit), seq)
        e.fw.send(e.scalar(s.peer), e.address(dst), e.address(src), e.li(src.nbytes), e.li(flag), seq)
      with e.when(rp): e.fw.wait(e.li(flag), seq)
      with e.when(sp): e.fw.drain()
    case "GATHER":
      g = o.arg
      loops = {op.id: op.arg.bound.vmax for op in e.p.ops if op.kind == "RANGE"}
      pred, is_root = e.scalar(g.pred), e.scalar(g.is_root)
      if any(loops.get(k, 1) > 1 for k in o.scope):
        with e.when(first):
          with e.when(is_root): e.fw.bcast(ZERO, ZERO, e.li(abi.RECT_ALL | (1 << 24)), e.li(credit), first)
          with e.when(pred): e.fw.wait(e.li(credit), first)
      with e.when(pred):
        dst_addr = e.op("add", e.address(dst), e.scalar(g.at * src.nbytes))
        e.fw.send(e.scalar(g.root), dst_addr, e.address(src), e.li(src.nbytes), ZERO, ZERO)
        e.fw.drain()
        e.fw.atomic(e.li(flag), e.scalar(g.root | (1 << 24)))
      with e.when(is_root): e.fw.wait(e.li(flag), e.op("mul", seq, e.li(g.count)))
    case "EXCHANGE":
      e.fw.exchange(e.address(src), e.address(dst), e.li(src.nbytes), e.li(e.p.cores), e.li(flag))
