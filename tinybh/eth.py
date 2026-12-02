"""Host-side multi-device ERISC1 packet-bridge lifecycle and automatic TT-Link discovery."""
from __future__ import annotations
import atexit, os, struct, sys, time
from pathlib import Path
from typing import TYPE_CHECKING, Sequence
from . import fw

if TYPE_CHECKING:
  from .device import Device

ETH_X = (1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10)  # Ethernet channel -> NoC0 x (y = 1)
BOOT_RESULTS = 0x7CC00
TAG_ETH_ON = 35
SET_NOC_CLEANUP = 14
MAX_LINKS = 4

def eth_core(ch: int) -> tuple[int, int]:
  if not 0 <= ch < len(ETH_X): raise ValueError(f"invalid Ethernet channel {ch}")
  return (ETH_X[ch], 1)

def eth_noc_coord(ch: int) -> int:
  x, y = eth_core(ch)
  return (y << 6) | x

def _asic_id_sysfs(index: int) -> int | None:
  p = Path(f"/sys/class/tenstorrent/tenstorrent!{index}/tt_asic_id")
  try: return int(p.read_text().strip(), 16)
  except OSError: return None

def discover_links(devs: Sequence[Device]) -> list[tuple[int, int]]:
  """Return trained (ch0, ch1) Ethernet channel pairs connecting devs[0] <-> devs[1]."""
  if len(devs) != 2: raise ValueError(f"Link currently supports 2 devices, got {len(devs)}")
  d0, d1 = devs
  id0 = _asic_id_sysfs(d0.index)
  id1 = _asic_id_sysfs(d1.index)
  on0 = d0.card.telemetry(TAG_ETH_ON)
  on1 = d1.card.telemetry(TAG_ETH_ON)
  pairs: list[tuple[int, int]] = []
  for ch in range(len(ETH_X)):
    if not (on0 >> ch & 1): continue
    c = eth_core(ch)
    if d0.card.read32(c, BOOT_RESULTS + 4) != 1: continue
    w = d0.card.read32(c, BOOT_RESULTS + 992)
    peer_ch = (w >> 16) & 0xFF
    peer_asic = (d0.card.read32(c, BOOT_RESULTS + 992 + 20) << 32) | d0.card.read32(c, BOOT_RESULTS + 992 + 24)
    if id1 is not None and peer_asic != id1: continue
    if not (on1 >> peer_ch & 1): continue
    c1 = eth_core(peer_ch)
    if d1.card.read32(c1, BOOT_RESULTS + 4) != 1: continue
    if id0 is not None:
      back_asic = (d1.card.read32(c1, BOOT_RESULTS + 992 + 20) << 32) | d1.card.read32(c1, BOOT_RESULTS + 992 + 24)
      if back_asic != id0: continue
    pairs.append((ch, peer_ch))
  return pairs

class _E1:
  """Manages resident ERISC1 packet-bridge firmware on one Ethernet tile with crash-safe KMD cleanup."""
  def __init__(self, dev: Device, ch: int):
    self.dev, self.ch, self.core = dev, ch, eth_core(ch)
    self._cleanup_fd: int | None = None
    self.coord = 0
    self._started = False
    rst = dev.card.read32(self.core, fw.SOFT_RESET)
    if rst & fw.ETH_ERISC0_RESET:
      raise RuntimeError(f"card {dev.index} ch {ch}: ERISC0 is in reset (no vendor base firmware)")
    if not (rst & fw.ETH_ERISC1_RESET):
      raise RuntimeError(f"card {dev.index} ch {ch}: ERISC1 already out of reset ({rst:#x})")
    self.held = rst

  def _register_cleanup(self):
    if sys.platform != "linux": return
    from .pci_linux import ioctl, open_dev
    # tt-kmd stores one SET_NOC_CLEANUP action per open fd, so each channel gets its own lightweight fd.
    fd = open_dev(self.dev.index)
    try:
      ioctl(fd, SET_NOC_CLEANUP, "IIBBBBIQQ", 32, 0, 1, self.core[0], self.core[1], 0, 0, fw.SOFT_RESET, self.held)
    except BaseException:
      os.close(fd)
      raise
    self._cleanup_fd = fd

  def _clear_cleanup(self):
    if self._cleanup_fd is None: return
    fd, self._cleanup_fd = self._cleanup_fd, None
    try:
      from .pci_linux import ioctl
      ioctl(fd, SET_NOC_CLEANUP, "IIBBBBIQQ", 32, 0, 0, 0, 0, 0, 0, 0, 0)
    except OSError: pass
    finally: os.close(fd)

  def start(self, image: bytes, *, cp_coord: int = 0):
    card, c = self.dev.card, self.core
    # Zero ERISC1 control block and TX/RX header rings before releasing reset.
    card.write(c, fw.ETH_CTRL, bytes(fw.ETH_CTRL_BYTES))
    card.write(c, fw.ETH_TX_HDR, bytes(fw.ETH_RING_SLOTS * fw.ETH_HDR_BYTES))
    card.write(c, fw.ETH_RX_HDR, bytes(fw.ETH_RING_SLOTS * fw.ETH_HDR_BYTES))
    if cp_coord: card.write32(c, fw.ETH_CP_COORD, cp_coord)
    card.write(c, fw.ETH_CODE_BASE, image)
    if card.read(c, fw.ETH_CODE_BASE, len(image)) != image:
      raise RuntimeError(f"card {self.dev.index} ch {self.ch}: ERISC1 image readback mismatch")
    card.write32(c, fw.ETH_ERISC1_RESET_PC, fw.ETH_CODE_BASE)
    self._register_cleanup()
    card.write32(c, fw.SOFT_RESET, self.held & ~fw.ETH_ERISC1_RESET)
    self._started = True

  def wait_ready(self, timeout: float = 1.0) -> int:
    """Wait for the bridge to boot and return the coord it publishes (its own NOC_ID_LOGICAL), which is what workers
    and the CP must address it by: the NoC0-physical (x, 1) only reaches it on NoC0."""
    deadline = time.monotonic() + timeout
    while self.dev.card.read32(self.core, fw.ETH_MAGIC_ADDR) != fw.ETH_MAGIC:
      if time.monotonic() > deadline:
        raise TimeoutError(f"card {self.dev.index} ch {self.ch}: ERISC1 packet bridge did not boot")
    self.coord = self.dev.card.read32(self.core, fw.ETH_SELF_COORD) & 0xFFF
    return self.coord

  def stop(self):
    if self._started and not self.dev.closed:
      try: self.dev.card.write32(self.core, fw.SOFT_RESET, self.held)
      except OSError: pass
    self._started = False
    self._clear_cleanup()

class Link:
  """Binds two Devices over all active TT-Link channels with resident ERISC1 packet bridges."""
  def __init__(self, devs: Sequence[Device], channels: Sequence[int | tuple[int, int]] | None = None):
    if len(devs) != 2: raise ValueError(f"Link supports 2 devices, got {len(devs)}")
    self.devs = tuple(devs)
    self.closed = False
    if channels is None:
      pairs = discover_links(self.devs)
    else:
      pairs = [(c, c) if isinstance(c, int) else tuple(c) for c in channels]
    if not pairs: raise RuntimeError("no trained TT-Link Ethernet channels found between devices")
    self.pairs = tuple(pairs[:MAX_LINKS])
    self._e1: list[tuple[_E1, _E1]] = []
    for d in self.devs: d.synchronize()
    image = fw.eth_image()
    try:
      for idx, (ch0, ch1) in enumerate(self.pairs):
        e0, e1 = _E1(self.devs[0], ch0), _E1(self.devs[1], ch1)
        self._e1.append((e0, e1))
        cp0 = ((self.devs[0].cp_core[1] << 6) | self.devs[0].cp_core[0]) if idx == 0 else 0
        cp1 = ((self.devs[1].cp_core[1] << 6) | self.devs[1].cp_core[0]) if idx == 0 else 0
        e0.start(image, cp_coord=cp0)
        e1.start(image, cp_coord=cp1)
      for e0, e1 in self._e1:
        e0.wait_ready()
        e1.wait_ready()
      self._program_routing()
    except BaseException:
      self.close()
      raise
    atexit.register(self.close)

  def _program_routing(self):
    for rank, d in enumerate(self.devs):
      coords = [pair[rank].coord for pair in self._e1]
      coord_bytes = struct.pack(f"<{MAX_LINKS}H", *(coords + [0] * (MAX_LINKS - len(coords))))
      hdr = struct.pack("<3I", rank, len(self.devs), len(coords))
      for rect in d.worker_rects:
        d.card.write(rect, fw.DEVICE_ID, hdr)
        d.card.write(rect, fw.ETH_LINK_COORDS, coord_bytes)
      d._cp_window[fw.CP_ETH_BARRIER_DONE // 4] = 0
      d._cp_window[fw.CP_ETH_COORD // 4] = coords[0]
      d.rank = rank
      d.num_devices = len(self.devs)
      d.eth_links = tuple(coords)
      d.link = self

  def status(self, rank: int, link_idx: int = 0) -> dict[str, int]:
    e = self._e1[link_idx][rank]
    rd = lambda a: e.dev.card.read32(e.core, a)
    return dict(
      ch=e.ch, magic=rd(fw.ETH_MAGIC_ADDR), heartbeat=rd(fw.ETH_HEARTBEAT),
      tx_ticket=rd(fw.ETH_TX_TICKET), tx_done=rd(fw.ETH_TX_DONE),
      rx_wptr=rd(fw.ETH_RX_WPTR), peer_rx_done=rd(fw.ETH_PEER_RX_DONE),
      tx_pkts=rd(fw.ETH_STAT_TX_PKTS), rx_pkts=rd(fw.ETH_STAT_RX_PKTS),
      barriers=rd(fw.ETH_STAT_BARRIERS),
    )

  def close(self):
    if self.closed: return
    self.closed = True
    for d in self.devs:
      if not d.closed:
        try:
          d.synchronize(2.0)
          d._cp_window[fw.CP_ETH_COORD // 4] = 0
          hdr = struct.pack("<3I", 0, 1, 0)
          for rect in d.worker_rects: d.card.write(rect, fw.DEVICE_ID, hdr)
        except (OSError, TimeoutError): pass
        d.rank, d.num_devices, d.eth_links, d.link = 0, 1, (), None
    for e0, e1 in self._e1:
      e0.stop()
      e1.stop()

  def __enter__(self) -> Link: return self
  def __exit__(self, *exc): self.close()

def connect(devs: Sequence[Device], channels: Sequence[int | tuple[int, int]] | None = None) -> Link:
  """Boot resident ERISC1 packet bridges and bind Devices into a multi-device fabric."""
  return Link(devs, channels=channels)
