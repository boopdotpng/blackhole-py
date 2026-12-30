"""Multi-card topology (`Cluster`), Ethernet link discovery, and PCIe shared rings (`SharedRing`)."""
from __future__ import annotations
import atexit, collections, contextlib, mmap
from tinybh.helpers import NULL, round_up
from tinybh.runtime.card import Card, NullCard
from tinybh.runtime.sys import FileIOInterface, MMIOInterface, visible_cards

class SharedRing:
  """Pinned host-memory ring buffer used for PCIe peer transfers between two cards."""
  def __init__(self, cards:tuple[Card, ...], slots:int=4, slot_bytes:int=1 << 20):
    self.cards, self.slots, self.slot_bytes, self.bus = cards, slots, slot_bytes, {}
    self.nbytes = round_up(4096 + slots * slot_bytes, mmap.PAGESIZE)
    self.va = FileIOInterface.anon_mmap(0, self.nbytes, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, 0)
    self.ctl = MMIOInterface(self.va, 32, fmt="I").mv  # [0]=prod (+0), [4]=cons (+16)
    try:
      for c in cards: self.bus[c] = c.pin(self.va, self.nbytes)
    except BaseException: self.close(); raise
    self.reset()
  def reset(self):
    if self.va is None: raise ValueError("PCIe ring is closed")
    self.ctl[0] = self.ctl[4] = 0
  def close(self):
    if self.va is None: return
    for c in list(self.bus):
      with contextlib.suppress(OSError): c.unpin(self.va, self.nbytes)
    self.bus.clear()
    FileIOInterface.munmap(self.va, self.nbytes)
    self.va = None

class Cluster:
  """Multi-card Blackhole cluster managing cards, trained Ethernet links, and PCIe shared rings."""
  def __init__(self, cards:int|list[Card|int]|tuple[Card|int, ...]|None=None, *, eth:bool=True):
    src = range(1 if NULL else len(visible_cards())) if cards is None else (range(cards) if isinstance(cards, int) else cards)
    self.cards = [get_card(c) for c in src]
    self.links: dict[tuple[Card, Card], list[tuple[int, int]]] = collections.defaultdict(list)
    self.rings: dict[tuple[Card, Card], SharedRing] = {}
    if eth and len(self.cards) > 1: self._discover_eth()
    atexit.register(self.close)
  def __len__(self) -> int: return len(self.cards)
  def __getitem__(self, i:int) -> Card: return self.cards[i]
  def __iter__(self): return iter(self.cards)

  def _discover_eth(self):
    info = {c: c.trained_eth() for c in self.cards}
    for i, a in enumerate(self.cards):
      for b in self.cards[i + 1:]:
        for ch_a, (loc_a, rem_a) in info[a].items():
          for ch_b, (loc_b, rem_b) in info[b].items():
            if rem_a == loc_b and rem_b == loc_a:
              a.start_eth(ch_a); b.start_eth(ch_b)
              self.links[a, b].append((ch_a, ch_b)); self.links[b, a].append((ch_b, ch_a))
    for (a, b), ls in self.links.items():
      if a.exchange_peer is None and ls:
        a.configure_exchange([ch for ch, _ in ls])
        a.exchange_peer = b

  def transport(self, src:Card, dst:Card, *, via:str|None=None) -> tuple[str, object]:
    """Select inter-card transport (`'eth'` if linked, else `'pcie'`) between `src` and `dst`."""
    if via not in (None, "eth", "pcie"): raise ValueError(f"unknown transport {via!r}")
    if src is dst: return ("local", None)
    if via == "eth" or (via is None and self.links.get((src, dst))):
      if not (ls := self.links.get((src, dst))): raise ValueError(f"no Ethernet link between {src.name} and {dst.name}")
      return ("eth", ls)
    if (key := (src, dst)) not in self.rings: self.rings[key] = SharedRing(key)
    return ("pcie", self.rings[key])

  def close(self) -> None:
    if self.rings:
      for c in self.cards:
        if not c._closed: c.sync()
    for r in list(self.rings.values()): r.close()
    self.rings.clear()

_cards: dict[int, Card] = {}
_null_cards: dict[int, NullCard] = {}
_clusters: dict[bool, Cluster] = {}

def get_card(idx:int|str|Card=0) -> Card:
  """Return the cached `Card` (or `NullCard` under `NULL=1` / `'NULL:i'`) for device index or string `idx`."""
  if not isinstance(idx, (int, str)): return idx
  is_str = isinstance(idx, str)
  u = idx.upper() if is_str else ""
  i = (0 if u in ("TT", "TT:0", "NULL", "NULL:0") else int(u.split(":")[1])) if is_str else idx
  is_null = bool(NULL) or u.startswith("NULL")
  pool: dict[int, Any] = _null_cards if is_null else _cards
  if i not in pool: pool[i] = (NullCard if is_null else Card)(i)
  return pool[i]

def ensure_cluster(cards:tuple[Card, ...]|list[Card]) -> Cluster:
  """Return a `Cluster` covering `cards`, reusing or expanding the default cluster when possible."""
  cs = list(cards)
  if len(cs) < 2: raise ValueError("expected at least two cards")
  null = isinstance(cs[0], NullCard)
  if (cl := _clusters.get(null)) and all(c in cl.cards for c in cs): return cl
  _clusters[null] = Cluster(list(dict.fromkeys([*(cl.cards if cl else ()), *cs])), eth=all(hasattr(c, "trained_eth") for c in cs))
  return _clusters[null]

def get_cluster(n:int|None=None) -> Cluster:
  """Return the default cluster for the current device mode, initializing at least `n` cards."""
  null = bool(NULL)
  if null not in _clusters or (n is not None and len(_clusters[null]) < n): _clusters[null] = Cluster(n)
  return _clusters[null]

def _cleanup():
  for obj in (*_clusters.values(), *_cards.values()):
    with contextlib.suppress(Exception): obj.close()
  _clusters.clear(); _cards.clear()

atexit.register(_cleanup)
