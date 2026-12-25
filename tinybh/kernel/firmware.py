"""Worker jump-table intrinsics. All services share the worker register ABI."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Flag, auto
from typing import TYPE_CHECKING
from tinybh.runtime import abi

if TYPE_CHECKING:
  from tinybh.kernel.asm import RV32Builder, Reg

class Effect(Flag):
  """Conservative effects, including work performed when retiring queued transfers."""
  READ_L1 = auto()
  WRITE_L1 = auto()
  NOC = auto()
  LINK = auto()
  POST = auto()
  WAIT = auto()

@dataclass(frozen=True, slots=True)
class Service:
  name: str
  argc: int
  effects: Effect

_L1 = Effect.READ_L1 | Effect.WRITE_L1
_QUEUE = _L1 | Effect.NOC
SERVICES = {
  abi.FW_WAIT:     Service("FW_WAIT", 2, _QUEUE | Effect.WAIT),
  abi.FW_ATOMIC:   Service("FW_ATOMIC", 4, _QUEUE | Effect.POST | Effect.WAIT),
  abi.FW_BCAST:    Service("FW_BCAST", 5, _QUEUE | Effect.POST | Effect.WAIT),
  abi.FW_SEND:     Service("FW_SEND", 6, _QUEUE | Effect.POST),
  abi.FW_STREAM:   Service("FW_STREAM", 2, _QUEUE | Effect.POST | Effect.WAIT),
  abi.FW_EXCHANGE: Service("FW_EXCHANGE", 5, _QUEUE | Effect.LINK | Effect.WAIT),
}

class FirmwareCalls:
  """Emit a service call with register or immediate arguments, in wire order."""
  def __init__(self, builder:RV32Builder): self.builder = builder

  def wait(self, addr:Reg|int, target:Reg|int):
    """Wait for a local counter while retiring this RISC's queued transfers."""
    self.builder._fw_call(abi.FW_WAIT, addr, target)

  def drain(self):
    """Retire the calling RISC's transfer queue."""
    self.wait(0, 0)

  def atomic(self, addr:Reg|int, coord_niu:Reg|int, delta:Reg|int=1, response:Reg|int=0):
    """Post an add, or wait for the old value in the corresponding word of a local 16-byte response line."""
    if isinstance(coord_niu, int) and coord_niu & ~0x01000FFF: raise ValueError("expected a 12-bit coordinate and NIU bit 24")
    if isinstance(addr, int) and addr & 3: raise ValueError("atomic address must be word aligned")
    if isinstance(response, int) and response & 15: raise ValueError("atomic response must be 16-byte aligned")
    self.builder._fw_call(abi.FW_ATOMIC, addr, coord_niu, delta, response)

  def bcast(self, addr:Reg|int, size:Reg|int, rect_niu:Reg|int, sent:Reg|int=0, value:Reg|int=0):
    """Multicast an L1 range and optionally publish a flag. Size zero releases a barrier."""
    self.builder._fw_call(abi.FW_BCAST, addr, size, rect_niu, sent, value)

  def send(self, coord:Reg|int, dst:Reg|int, src:Reg|int, size:Reg|int, flag:Reg|int=0, value:Reg|int=0):
    """Queue an NCRISC write to a same-card peer with an optional ordered flag."""
    self.builder._fw_call(abi.FW_SEND, coord, dst, src, size, flag, value)

  def stream(self, descriptors:Reg|int, count:Reg|int=1):
    """Submit a local array of StreamDesc records."""
    self.builder._fw_call(abi.FW_STREAM, descriptors, count)

  def exchange(self, src:Reg|int, dst:Reg|int, size:Reg|int, workers:Reg|int, desc:Reg|int):
    """Exchange L1 data with matching workers on the peer card and wait for ERISC."""
    self.builder._fw_call(abi.FW_EXCHANGE, src, dst, size, workers, desc)
