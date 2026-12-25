"""Local Tensix scoreboard. Control boundaries conservatively close pending work."""

from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt

W, S, O = tt.Wait, tt.Stall, tt.TensixOp
ENGINES = W.UNPACK0 | W.UNPACK1 | W.MATH | W.SFPU | W.PACK0


def validate(word):
  if not isinstance(word, tt.Tensix) or tt.decode(int(word)) is None:
    raise ValueError(f"invalid TX {word!r}")
  if error := word.check_hw():
    raise ValueError(error)
  if word.sem_mask & ~255:
    raise ValueError("semaphore index out of range")


def check_words(words):
  """Audit static instructions independently of the emitter's insertion decisions."""
  prev, busy = None, 0
  for w in words:
    validate(w)
    if w.is_sfpu:
      if prev is not None and tt.needs_sfp_nop(prev, w):
        raise ValueError(f"missing SFPNOP before {w}")
      prev = w
    if w.op == O.STALLWAIT and w.stall & S.SYNC:
      busy &= ~w.wait
    if w.op == O.SEMPOST and busy:
      raise ValueError("SEMPOST before completion")
    busy |= int(w.unit & ENGINES)


class Scoreboard:
  def __init__(self, role, write):
    self.role, self.write = role, write
    self.busy, self.prev, self.known = 0, None, {}

  def stall(self, stall, wait):
    if wait:
      self.write(tt.STALLWAIT(stall=stall, wait=wait))

  def boundary(self):
    self.stall(S.THREAD, self.busy)
    if self.prev is not None and (self.prev.sfpu_post_nop or self.prev.lreg_late_writes):
      self.write(tt.SFPNOP())
    self.busy, self.prev, self.known = 0, None, {}

  def tx(self, *words):
    for w in words:
      if w.is_sfpu:
        if self.prev is not None and tt.needs_sfp_nop(self.prev, w):
          self.write(tt.SFPNOP())
        self.prev = w
      if w.unit & W.MATH and self.busy & W.SFPU or w.unit & W.SFPU and self.busy & W.MATH:
        self.stall(S.THREAD, self.busy)
        self.busy = 0
      if w.op == O.SEMPOST:
        self.stall(S.SYNC, self.busy)
      self.write(w)
      self.busy |= int(w.unit & ENGINES)

  def configure(self, *settings):
    """Combine fields per thread word or shared byte, respecting shared ownership."""
    changes, wait = {}, 0
    for f, v in settings:
      if f.space == cfg.C and f.owner not in (-1, self.role - 2):
        raise ValueError(f"wrong owner for {f.name}")
      key = f.space, f.word
      old = self.known.get(key, 0)
      bits = v << f.shift
      if not f.volatile and key in self.known and old & f.mask == bits and f.space == cfg.T:
        continue
      if not f.volatile and self.known.get(f) == v:
        continue
      self.known[f] = v
      self.known[key] = old & ~f.mask | bits
      changes[key] = changes.get(key, 0) | f.mask
      wait |= f.reader
    self.stall(S.CFG, self.busy & wait)
    for key, mask in changes.items():
      space, word = key
      bits = self.known[key]
      if space == cfg.T:
        self.write(tt.SETC16(word=word, value=bits))
      else:
        for byte, rmw in enumerate(cfg.RMW_OPS):
          if m := mask >> (byte * 8) & 255:
            self.write(rmw(word=word, mask=m, data=(bits >> (byte * 8)) & m))
