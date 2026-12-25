"""Heterogeneous multi-card Cluster, Ethernet links, and autonomous PCIe SharedRings."""
from __future__ import annotations
import atexit, collections, contextlib, mmap
from dataclasses import dataclass
from functools import cache
from tinybh.helpers import round_up
from tinybh.runtime.abi import ETH_X
from tinybh.runtime.card import Card
from tinybh.runtime.sys import FileIOInterface, MMIOInterface, visible_cards

@dataclass(frozen=True)
class EthLink:
  """One directed Ethernet link between two Blackhole cards."""
  src: Card
  dst: Card
  src_ch: int
  dst_ch: int
  @property
  def src_coord(self) -> int: return 64 + ETH_X[self.src_ch]
  @property
  def dst_coord(self) -> int: return 64 + ETH_X[self.dst_ch]

class SharedRing:
  """One pinned host ring buffer mapped via IOMMU into multiple cards for autonomous card->card PCIe transfers."""
  def __init__(self, cards:tuple[Card, ...], slots:int=4, slot_bytes:int=1 << 20):
    self.cards, self.slots, self.slot_bytes, self.ctl_bytes = cards, slots, slot_bytes, 4096
    self.nbytes = round_up(self.ctl_bytes + slots * slot_bytes, mmap.PAGESIZE)
    self.va = FileIOInterface.anon_mmap(0, self.nbytes, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, 0)
    self.mv = MMIOInterface(self.va, self.nbytes)
    self.ctl = self.mv.view(0, 16, fmt="Q").mv  # [0]=prod, [1]=cons
    self.bus: dict[Card, int] = {}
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
  def slot_addr(self, card:Card, slot:int) -> int: return self.bus[card] + self.ctl_bytes + (slot % self.slots) * self.slot_bytes

  def close(self):
    if self.va is None: return
    for c in list(self.bus):
      with contextlib.suppress(OSError): c.unpin(self.va, self.nbytes)
    self.bus.clear()
    FileIOInterface.munmap(self.va, self.nbytes)
    self.va = None

class Cluster:
  """Heterogeneous multi-card cluster with auto-discovered Ethernet links and lazy PCIe SharedRings."""
  def __init__(self, cards:list[Card]|None=None, *, eth:bool=True):
    self.cards = [Card(i) for i in range(len(visible_cards()))] if cards is None else list(cards)
    self.links: dict[tuple[Card, Card], list[EthLink]] = collections.defaultdict(list)
    self.rings: dict[tuple[Card, Card], SharedRing] = {}
    if eth and len(self.cards) > 1: self._discover_eth()
    atexit.register(self.close)

  def _discover_eth(self):
    info = {c: c.trained_eth() for c in self.cards}
    seen: set[tuple[int, int, int, int]] = set()
    for i, a in enumerate(self.cards):
      for j in range(i + 1, len(self.cards)):
        b = self.cards[j]
        for ch_a, (loc_a, rem_a) in info[a].items():
          for ch_b, (loc_b, rem_b) in info[b].items():
            if rem_a == loc_b and rem_b == loc_a and (i, ch_a, j, ch_b) not in seen:
              seen.add((i, ch_a, j, ch_b))
              a.start_eth(ch_a, set_worker_link=not self.links[a, b])
              b.start_eth(ch_b, set_worker_link=not self.links[b, a])
              self.links[a, b].append(EthLink(a, b, ch_a, ch_b))
              self.links[b, a].append(EthLink(b, a, ch_b, ch_a))
    configured: set[Card] = set()
    for (a, b), ls in self.links.items():
      if a not in configured and ls:
        a.configure_exchange([l.src_ch for l in ls])
        a.exchange_peer = b
        configured.add(a)

  def shared_ring(self, src:Card, dst:Card, *, slots:int=4, slot_bytes:int=1 << 20) -> SharedRing:
    if (key := (src, dst)) not in self.rings: self.rings[key] = SharedRing((src, dst), slots=slots, slot_bytes=slot_bytes)
    return self.rings[key]

  def transport(self, src:Card, dst:Card, *, via:str|None=None) -> tuple[str, object]:
    """Select transport between two cards: 'eth' (multi-link ERISC1) or 'pcie' (pinned host ring)."""
    if via not in (None, "eth", "pcie"): raise ValueError(f"unknown transport {via!r}")
    if src is dst: return ("local", None)
    if via == "eth" or (via is None and self.links.get((src, dst))):
      if not (ls := self.links.get((src, dst))): raise ValueError(f"no Ethernet link between {src.name} and {dst.name}")
      return ("eth", ls)
    return ("pcie", self.shared_ring(src, dst))

  def sync(self):
    for c in self.cards: c.sync()

  def close(self):
    if self.rings:
      for c in self.cards:
        if not c._closed: c.sync()
    for r in list(self.rings.values()): r.close()
    self.rings.clear()

# ---- Process-wide Card / Cluster cache ----

_cards: dict[int, Card] = {}
_cluster: Cluster | None = None

def get_card(idx:int|str|Card=0) -> Card:
  if isinstance(idx, Card): return idx
  if isinstance(idx, str):
    u = idx.upper()
    i = 0 if u in ("TT", "TT:0") else int(u.split(":")[1])
  else: i = int(idx)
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
  if _cluster is not None:
    with contextlib.suppress(Exception): _cluster.close()
    _cluster = None
  for c in list(_cards.values()):
    with contextlib.suppress(Exception): c.close()
  _cards.clear()

atexit.register(_cleanup)
