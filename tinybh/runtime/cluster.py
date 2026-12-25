"""Heterogeneous multi-card Cluster, Ethernet links, autonomous PCIe SharedRings, and batched DMACopier."""
from __future__ import annotations
import atexit, collections, contextlib, mmap, struct
from dataclasses import dataclass
from typing import Sequence
from tinybh.helpers import round_up
from tinybh.runtime.abi import ETH_X, MAX_COPY, PKT_COPY, PKT_SIGNAL, PKT_SIZE, PKT_WAIT
from tinybh.runtime.card import Card, Mem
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
  """One pinned host ring buffer mapped via IOMMU into multiple cards simultaneously.
  Allows autonomous card->card PCIe transfers (PKT_WAIT + PKT_COPY + PKT_SIGNAL) with zero CPU memcpy."""
  def __init__(self, cards:tuple[Card, ...], slots:int=4, slot_bytes:int=1 << 20):
    self.cards, self.slots, self.slot_bytes = cards, slots, slot_bytes
    self.ctl_bytes = 4096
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

  def reset(self): self.ctl[0] = self.ctl[1] = 0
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
  """Heterogeneous multi-card cluster (e.g. 2x P150 over multi-link Ethernet + 1x P100A over PCIe).
  Auto-discovers direct Ethernet links via safe ARC telemetry and lazily creates shared pinned host rings for PCIe pairs."""
  def __init__(self, cards:list[Card]|None=None, *, eth:bool=True):
    if cards is None: cards = [Card(i) for i in range(len(visible_cards()))]
    self.cards = list(cards)
    self.links: dict[tuple[Card, Card], list[EthLink]] = collections.defaultdict(list)
    self.rings: dict[tuple[Card, Card], SharedRing] = {}
    self.p2p: dict[tuple[Card, Card], int] = {}
    if eth and len(self.cards) > 1: self._discover_eth()
    atexit.register(self.close)

  def _discover_eth(self):
    info = {c: c.trained_eth() for c in self.cards}
    seen_pairs: set[tuple[int, int, int, int]] = set()
    for i, a in enumerate(self.cards):
      for j in range(i + 1, len(self.cards)):
        b = self.cards[j]
        for ch_a, (loc_a, rem_a) in info[a].items():
          for ch_b, (loc_b, rem_b) in info[b].items():
            if rem_a == loc_b and rem_b == loc_a and (i, ch_a, j, ch_b) not in seen_pairs:
              seen_pairs.add((i, ch_a, j, ch_b))
              a.start_eth(ch_a, set_worker_link=not self.links[a, b])
              b.start_eth(ch_b, set_worker_link=not self.links[b, a])
              self.links[a, b].append(EthLink(a, b, ch_a, ch_b))
              self.links[b, a].append(EthLink(b, a, ch_b, ch_a))
    # Configure multi-link striped FW_EXCHANGE on every linked pair with matching worker counts.
    configured: set[Card] = set()
    for (a, b), ls in self.links.items():
      if a not in configured and ls:
        a.configure_exchange([l.src_ch for l in ls])
        a.exchange_peer = b
        configured.add(a)

  def shared_ring(self, src:Card, dst:Card, *, slots:int=4, slot_bytes:int=1 << 20) -> SharedRing:
    key = (src, dst)
    if key not in self.rings: self.rings[key] = SharedRing((src, dst), slots=slots, slot_bytes=slot_bytes)
    return self.rings[key]

  def transport(self, src:Card, dst:Card, *, via:str|None=None) -> tuple[str, object]:
    """Select transport between two cards: 'eth' (multi-link ERISC1), 'p2p' (direct PCIe BAR), or 'pcie' (pinned host ring)."""
    if src is dst: return ("local", None)
    if via == "eth" or (via is None and self.links.get((src, dst))):
      if not (ls := self.links.get((src, dst))): raise ValueError(f"no Ethernet link between {src.name} and {dst.name}")
      return ("eth", ls)
    if via == "p2p" or (via is None and (src, dst) in self.p2p):
      if (src, dst) not in self.p2p: raise ValueError(f"no PCIe P2P mapping between {src.name} and {dst.name}")
      return ("p2p", self.p2p[src, dst])
    return ("pcie", self.shared_ring(src, dst))

  def sync(self):
    for c in self.cards: c.sync()

  def close(self):
    for r in list(self.rings.values()): r.close()
    self.rings.clear()

class DMACopier:
  """Zero-recompilation reusable DMA queue channel for fast pinned-host <-> DRAM transfers."""
  def __init__(self, card:Card, *, bounce_bytes:int=64 << 20, max_pkts:int=1024):
    self.card = card
    self.max_pkts = max(16, max_pkts)
    self.cmd = card.alloc_host(self.max_pkts * PKT_SIZE)
    self.bounce = card.alloc_host(round_up(max(4096, bounce_bytes), 4096))
    self._last = 0

  def close(self):
    self.cmd.free()
    self.bounce.free()

  def submit_copies(self, transfers:Sequence[tuple[int, int, int]], *, wait:bool=True):
    ops: list[tuple[int, int, int]] = []
    for dst, src, nbytes in transfers:
      for off in range(0, nbytes, MAX_COPY):
        ops.append((dst + off, src + off, min(MAX_COPY, nbytes - off)))
    if not ops: return
    cap = self.max_pkts - 2
    mv = self.cmd.host.mv
    for start in range(0, len(ops), cap):
      batch = ops[start:start + cap]
      last_batch = (start + cap >= len(ops))
      self.card.wait_signal(self.card.tl, self._last, 0)
      seq = int(self.card.tl[1])
      n_pkts = len(batch) + 2
      mv[:n_pkts * PKT_SIZE] = bytes(n_pkts * PKT_SIZE)
      struct.pack_into("<IIQQ", mv, 0, PKT_WAIT, 0, self.card.timeline.addr, seq)
      for idx, (dst, src, nb) in enumerate(batch, 1):
        struct.pack_into("<IIQQI", mv, idx * PKT_SIZE, PKT_COPY, 0, dst, src, nb)
      struct.pack_into("<IIQQ", mv, (len(batch) + 1) * PKT_SIZE, PKT_SIGNAL, 0, self.card.timeline.addr, seq + 1)
      self.card.copy_q.submit(self.cmd.addr, n_pkts * PKT_SIZE)
      self._last = self.card.tl[1] = seq + 1
      if wait or not last_batch: self.card.sync()

  def _pack_waves(self, slices:Sequence[tuple[Mem, int, int]]):
    cap = self.bounce.nbytes
    wave: list[tuple[int, int, int, int]] = []
    boff = hoff = 0
    for mem, doff, nbytes in slices:
      mem.check()
      if doff < 0 or nbytes < 0 or doff + nbytes > mem.nbytes:
        raise ValueError(f"DMA slice [{doff}:{doff+nbytes}] out of {mem.nbytes}")
      rem, cur = nbytes, doff
      while rem > 0:
        if boff >= cap:
          yield wave
          wave, boff = [], 0
        take = min(rem, cap - boff)
        wave.append((mem.addr + cur, boff, hoff, take))
        boff = round_up(boff + take, 64)
        hoff += take
        cur += take
        rem -= take
    if wave: yield wave

  def h2d(self, dst:Mem, src:bytes|bytearray|memoryview, *, offset:int=0, wait:bool=True):
    mv = memoryview(src).cast("B")
    self.scatter_h2d([(dst, offset, mv.nbytes)], mv, wait=wait)

  def d2h(self, src:Mem, dst:bytearray|memoryview, *, offset:int=0, nbytes:int|None=None):
    mv = memoryview(dst).cast("B")
    nb = mv.nbytes if nbytes is None else nbytes
    self.gather_d2h([(src, offset, nb)], mv[:nb])

  def scatter_h2d(self, slices:Sequence[tuple[Mem, int, int]], src:bytes|bytearray|memoryview, *, wait:bool=True):
    src_mv = memoryview(src).cast("B")
    bmv = self.bounce.host.mv
    waves = list(self._pack_waves(slices))
    for i, wave in enumerate(waves):
      self.card.wait_signal(self.card.tl, self._last, 0)
      xfers = []
      for daddr, boff, hoff, nb in wave:
        bmv[boff:boff + nb] = src_mv[hoff:hoff + nb]
        xfers.append((daddr, self.bounce.addr + boff, nb))
      self.submit_copies(xfers, wait=wait or (i + 1 < len(waves)))

  def gather_d2h(self, slices:Sequence[tuple[Mem, int, int]], dst:bytearray|memoryview):
    dst_mv = memoryview(dst).cast("B")
    bmv = self.bounce.host.mv
    for wave in self._pack_waves(slices):
      xfers = [(self.bounce.addr + boff, daddr, nb) for daddr, boff, _, nb in wave]
      self.submit_copies(xfers, wait=True)
      for _, boff, hoff, nb in wave:
        dst_mv[hoff:hoff + nb] = bmv[boff:boff + nb]

  @staticmethod
  def gather_d2h_multi(copiers:Sequence[DMACopier], per_card_slices:Sequence[Sequence[tuple[Mem, int, int]]],
                       per_card_dst:Sequence[bytearray|memoryview]):
    wave_iters = [list(c._pack_waves(sl)) for c, sl in zip(copiers, per_card_slices)]
    max_w = max((len(w) for w in wave_iters), default=0)
    dst_mvs = [memoryview(d).cast("B") for d in per_card_dst]
    for wi in range(max_w):
      active = []
      for idx, (c, waves) in enumerate(zip(copiers, wave_iters)):
        if wi >= len(waves): continue
        wave = waves[wi]
        xfers = [(c.bounce.addr + boff, daddr, nb) for daddr, boff, _, nb in wave]
        c.submit_copies(xfers, wait=False)
        active.append((idx, c, wave))
      for idx, c, wave in active:
        c.card.sync()
        bmv, dmv = c.bounce.host.mv, dst_mvs[idx]
        for _, boff, hoff, nb in wave: dmv[hoff:hoff + nb] = bmv[boff:boff + nb]

  @staticmethod
  def scatter_h2d_multi(copiers:Sequence[DMACopier], per_card_slices:Sequence[Sequence[tuple[Mem, int, int]]],
                        per_card_src:Sequence[bytes|bytearray|memoryview], *, wait:bool=True):
    wave_iters = [list(c._pack_waves(sl)) for c, sl in zip(copiers, per_card_slices)]
    max_w = max((len(w) for w in wave_iters), default=0)
    src_mvs = [memoryview(s).cast("B") for s in per_card_src]
    for wi in range(max_w):
      last_w = (wi + 1 == max_w)
      active = []
      for idx, (c, waves) in enumerate(zip(copiers, wave_iters)):
        if wi >= len(waves): continue
        wave = waves[wi]
        c.card.wait_signal(c.card.tl, c._last, 0)
        bmv, smv = c.bounce.host.mv, src_mvs[idx]
        xfers = []
        for daddr, boff, hoff, nb in wave:
          bmv[boff:boff + nb] = smv[hoff:hoff + nb]
          xfers.append((daddr, c.bounce.addr + boff, nb))
        c.submit_copies(xfers, wait=False)
        active.append(c)
      if wait or not last_w:
        for c in active: c.card.sync()

# ---- Process-wide Card / Cluster cache ----

_cards: dict[int, Card] = {}
_cluster: Cluster | None = None

def get_card(idx:int|str|Card=0) -> Card:
  if isinstance(idx, Card): return idx
  if isinstance(idx, str):
    u = idx.upper()
    i = 0 if u in ("TT", "TT:0") else int(u.split(":")[1])
  else:
    i = int(idx)
  if i not in _cards: _cards[i] = Card(i)
  return _cards[i]

def get_cluster() -> Cluster:
  global _cluster
  if _cluster is None:
    _cluster = Cluster()
    for i, c in enumerate(_cluster.cards): _cards[i] = c
  return _cluster

def _cleanup():
  global _cluster
  if _cluster is not None:
    try: _cluster.close()
    except Exception: pass
    _cluster = None
  for c in list(_cards.values()):
    try: c.close()
    except Exception: pass
  _cards.clear()

atexit.register(_cleanup)
