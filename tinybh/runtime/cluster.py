"""Multi-card topology (`Cluster`), Ethernet link discovery (`EthLink`), and PCIe shared rings (`SharedRing`)."""
from __future__ import annotations
import atexit, collections, contextlib, mmap
from functools import cache
from typing import NamedTuple
from tinybh.helpers import round_up
from tinybh.runtime.abi import ETH_X
from tinybh.runtime.card import Card
from tinybh.runtime.sys import FileIOInterface, MMIOInterface, visible_cards

class EthLink(NamedTuple):
  src: Card
  dst: Card
  src_ch: int
  dst_ch: int
  @property
  def src_coord(self) -> int: return 64 + ETH_X[self.src_ch]
  @property
  def dst_coord(self) -> int: return 64 + ETH_X[self.dst_ch]

class SharedRing:
  def __init__(self, cards:tuple[Card, ...], slots:int=4, slot_bytes:int=1 << 20):
    self.cards, self.slots, self.slot_bytes, self.bus = cards, slots, slot_bytes, {}
    self.nbytes = round_up(4096 + slots * slot_bytes, mmap.PAGESIZE)
    self.va = FileIOInterface.anon_mmap(0, self.nbytes, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, 0)
    self.ctl = MMIOInterface(self.va, 16, fmt="Q").mv  # [0]=prod, [1]=cons
    try:
      for c in cards: self.bus[c] = c.pin(self.va, self.nbytes)
    except BaseException:
      self.close()
      raise
    self.reset()
  def reset(self):
    if self.va is None: raise ValueError("PCIe ring is closed")
    self.ctl[0] = self.ctl[1] = 0
  def prod_addr(self, card:Card) -> int: return self.bus[card]
  def cons_addr(self, card:Card) -> int: return self.bus[card] + 8
  def slot_addr(self, card:Card, slot:int) -> int: return self.bus[card] + 4096 + (slot % self.slots) * self.slot_bytes
  def close(self):
    if self.va is None: return
    for c in list(self.bus):
      with contextlib.suppress(OSError): c.unpin(self.va, self.nbytes)
    self.bus.clear()
    FileIOInterface.munmap(self.va, self.nbytes)
    self.va = None

class Cluster:
  def __init__(self, cards:list[Card]|None=None, *, eth:bool=True):
    self.cards = [Card(i) for i in range(len(visible_cards()))] if cards is None else list(cards)
    self.links: dict[tuple[Card, Card], list[EthLink]] = collections.defaultdict(list)
    self.rings: dict[tuple[Card, Card], SharedRing] = {}
    if eth and len(self.cards) > 1: self._discover_eth()
    atexit.register(self.close)

  def _discover_eth(self):
    info = {c: c.trained_eth() for c in self.cards}
    for i, a in enumerate(self.cards):
      for b in self.cards[i + 1:]:
        for ch_a, (loc_a, rem_a) in info[a].items():
          for ch_b, (loc_b, rem_b) in info[b].items():
            if rem_a == loc_b and rem_b == loc_a:
              a.start_eth(ch_a)
              b.start_eth(ch_b)
              self.links[a, b].append(EthLink(a, b, ch_a, ch_b))
              self.links[b, a].append(EthLink(b, a, ch_b, ch_a))
    configured: set[Card] = set()
    for (a, b), ls in self.links.items():
      if a not in configured and ls:
        a.configure_exchange([l.src_ch for l in ls])
        a.exchange_peer = b
        configured.add(a)

  def transport(self, src:Card, dst:Card, *, via:str|None=None) -> tuple[str, object]:
    if via not in (None, "eth", "pcie"): raise ValueError(f"unknown transport {via!r}")
    if src is dst: return ("local", None)
    if via == "eth" or (via is None and self.links.get((src, dst))):
      if not (ls := self.links.get((src, dst))): raise ValueError(f"no Ethernet link between {src.name} and {dst.name}")
      return ("eth", ls)
    if (key := (src, dst)) not in self.rings: self.rings[key] = SharedRing(key)
    return ("pcie", self.rings[key])

  def close(self):
    if self.rings:
      for c in self.cards:
        if not c._closed: c.sync()
    for r in list(self.rings.values()): r.close()
    self.rings.clear()

_cards: dict[int, Card] = {}
_cluster: Cluster | None = None

def get_card(idx:int|str|Card=0) -> Card:
  if not isinstance(idx, (int, str)): return idx
  i = (0 if (u := idx.upper()) in ("TT", "TT:0") else int(u.split(":")[1])) if isinstance(idx, str) else idx
  if i not in _cards: _cards[i] = Card(i)
  return _cards[i]

@cache
def pcie_pair(src:Card, dst:Card) -> Cluster: return Cluster([src, dst], eth=False)

def get_cluster() -> Cluster:
  global _cluster
  if _cluster is None: _cluster = Cluster([get_card(i) for i in range(len(visible_cards()))])
  return _cluster

def _cleanup():
  global _cluster
  for obj in ([_cluster] if _cluster is not None else []) + list(_cards.values()):
    with contextlib.suppress(Exception): obj.close()
  _cluster = None
  _cards.clear()

atexit.register(_cleanup)
