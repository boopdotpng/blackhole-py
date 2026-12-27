from __future__ import annotations
from dataclasses import dataclass
from tinybh.asm import ZERO, RInst
from tinybh.autogen import cfg, tensix as tt
from .hazard import check_words

@dataclass(frozen=True, slots=True)
class ReplaySpec:
  kind: str  # "pack" | "widen" | "mma" | "sfpu"
  body: tuple
  n: int
  passes: int = 1

class ReplayCache:
  """Tracks the TRISC REPLAY buffer and MOP_CFG state to avoid redundant reprogramming."""
  __slots__ = ("replay_body", "mop_cfg")

  def __init__(self):
    self.replay_body: tuple[int, ...] | None = None
    self.mop_cfg: tuple[int, ...] | None = None

  def invalidate(self):
    self.replay_body = self.mop_cfg = None

  def prepare(self, e, spec: ReplaySpec):
    body, n, passes = spec.body, spec.n, spec.passes
    match spec.kind:
      case "pack":
        record = ()
        cfg_words = tt.mop_cfg_t1(1, n, body[0], l0_last=body[-1], l1_last=body[-1])
      case "widen":
        record = ()
        cfg_words = tt.mop_cfg_t1(n, len(body) - 1, body[0], l0_last=body[-2], l1_last=body[-2], ends=(body[-1],))
      case "mma":
        width = len(body) // passes
        record = body[:width - 1]
        loop_w = tt.replay_exec(len(record)) if record else body[0]
        cfg_words = tt.mop_cfg_t1(n, passes, loop_w, loop1=body[width - 1] if record else None, l0_last=body[-1], l1_last=body[-1])
      case _ if len(body) > tt.REPLAY_LEN + 1:
        record, cfg_words = body[:tt.REPLAY_LEN], self.mop_cfg
      case _ if len(body) == 1:
        record = ()
        last = body[0].replace(addr_mod=2)
        cfg_words = tt.mop_cfg_t1(passes, n, body[0], l0_last=last, l1_last=last)
      case _ if passes > 1:
        record = body
        cfg_words = tt.mop_cfg_t1(passes, n, tt.replay_exec(len(body)), ends=(tt.SETRWC(mask=4),))
      case _:
        record = body[:-1]
        cfg_words = tt.mop_cfg_t1(n, 1, body[-1], start=tt.replay_exec(len(record)))
    rec_key = tuple(map(int, record)) if record else self.replay_body
    if self.replay_body == rec_key and self.mop_cfg == cfg_words: return
    check_words(body)
    e.score.boundary(forget=())
    pc = e.li(cfg.PC_BUF)
    e.st(pc, ZERO, 8)
    e.op("andi", e.ld(pc, 8), imm=0)
    e.emit(RInst("fence"))
    if self.replay_body != rec_key:
      e.words(0x13)
      for w in tt.replay_record(record): e.words(tt.inline(int(w)), 0x13)
      self.replay_body = rec_key
    if self.mop_cfg != cfg_words:
      base = e.li(cfg.MOP_CFG)
      for i, w in enumerate(cfg_words): e.st(base, e.li(w), 4 * i)
      e.emit(RInst("fence"))
      self.mop_cfg = cfg_words

  def repeat(self, e, spec: ReplaySpec):
    self.prepare(e, spec)
    if e.score.busy & int(tt.Wait.MATH):
      e.score.stall(tt.Stall.THREAD, int(tt.Wait.MATH))
      e.score.busy &= ~int(tt.Wait.MATH)
    if len(spec.body) > tt.REPLAY_LEN + 1:
      count, top = e.vreg(), e.label()
      e.emit(RInst("li", count, imm=spec.n))
      e.emit(RInst("label", label=top))
      e.word(tt.replay_exec(tt.REPLAY_LEN))
      for w in spec.body[tt.REPLAY_LEN:]: e.word(w)
      e.emit(RInst("addi", count, count, imm=-1))
      e.emit(RInst("blt", rs1=ZERO, rs2=count, label=top))
    else:
      e.word(tt.MOP(template=1))
    e.score.busy |= int(tt.Wait.SFPU)
    if spec.passes == 1: e.score.tx(tt.SETRWC(mask=4))
