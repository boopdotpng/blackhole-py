"""Local Tensix scoreboard. Control boundaries conservatively close pending work."""

from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt

W, S, O = tt.Wait, tt.Stall, tt.TensixOp
ENGINES = W.UNPACK0 | W.UNPACK1 | W.MATH | W.SFPU | W.PACK0
_MATH, _SFPU, _ENGINES, _SYNC = int(W.MATH), int(W.SFPU), int(ENGINES), int(S.SYNC)
_STALL_THREAD, _STALL_SYNC, _STALL_CFG = S.THREAD, S.SYNC, S.CFG
_OP_STALL, _OP_SEMPOST = O.STALLWAIT, O.SEMPOST


def validate(word):
  if not isinstance(word, tt.Tensix):
    raise ValueError(f"invalid TX {word!r}")
  w = int(word)
  cls = tt.TENSIX.get(w >> 24)
  if cls is None or (w & ~cls._valid_mask & 0xFFFFFFFF):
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
    op = w.op
    if op is _OP_STALL and (int(w.stall) & _SYNC):
      busy &= ~int(w.wait)
    if op is _OP_SEMPOST and busy:
      raise ValueError("SEMPOST before completion")
    busy |= int(w.unit) & _ENGINES


class Scoreboard:
  def __init__(self, role, write):
    self.role, self.write = role, write
    self.busy, self.prev, self.known = 0, None, {}

  def stall(self, stall, wait):
    if wait:
      self.write(tt.STALLWAIT(stall=stall, wait=wait))

  def boundary(self, forget=None):
    self.stall(_STALL_THREAD, self.busy)
    if self.prev is not None and (self.prev.sfpu_post_nop or self.prev.lreg_late_writes):
      self.write(tt.SFPNOP())
    self.busy, self.prev = 0, None
    if forget is None:
      self.known = {}
    else:
      self.forget(forget)

  def forget(self, fields):
    for f in fields:
      self.known.pop(f, None)
      self.known.pop((f.space, f.word), None)

  def tx(self, *words):
    for w in words:
      if w.is_sfpu:
        if self.prev is not None and tt.needs_sfp_nop(self.prev, w):
          self.write(tt.SFPNOP())
        self.prev = w
      u = int(w.unit)
      if ((u & _MATH) and (self.busy & _SFPU)) or ((u & _SFPU) and (self.busy & _MATH)):
        self.stall(_STALL_THREAD, self.busy)
        self.busy = 0
      elif w.op is O.SETRWC and (self.busy & _SFPU):
        self.stall(_STALL_THREAD, _SFPU)
        self.busy &= ~_SFPU
        self.prev = None
      if w.op is _OP_SEMPOST:
        self.stall(_STALL_SYNC, self.busy)
      self.write(w)
      # A CFG-only wait leaves other consumers free to run.
      if w.op is _OP_STALL and w.stall == _STALL_THREAD:
        self.busy &= ~int(w.wait)
        if int(w.wait) & _SFPU:
          self.prev = None
      self.busy |= u & _ENGINES

  def configure(self, *settings):
    """Combine fields per thread word or shared byte, respecting shared ownership."""
    changes, wait = {}, 0
    for f, v in settings:
      if f.space is cfg.C and f.owner not in (-1, self.role - 2):
        raise ValueError(f"wrong owner for {f.name}")
      key = f.space, f.word
      old = self.known.get(key, 0)
      bits = v << f.shift
      if not f.volatile and key in self.known and old & f.mask == bits and f.space is cfg.T:
        continue
      if not f.volatile and self.known.get(f) == v:
        continue
      self.known[f] = v
      self.known[key] = old & ~f.mask | bits
      changes[key] = changes.get(key, 0) | f.mask
      wait |= f.reader
    self.stall(_STALL_CFG, self.busy & wait)
    for key, mask in changes.items():
      space, word = key
      bits = self.known[key]
      if space is cfg.T:
        self.write(tt.SETC16(word=word, value=bits))
      else:
        for byte, rmw in enumerate(cfg.RMW_OPS):
          if m := mask >> (byte * 8) & 255:
            self.write(rmw(word=word, mask=m, data=(bits >> (byte * 8)) & m))
