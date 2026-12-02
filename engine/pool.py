"""Allocator for the device's full-attention KV pool: a sequence owns one contiguous run of 32-token blocks."""
from __future__ import annotations

import bisect


class BlockPool:
  """Best-fit allocator over blocks [0, n) with coalescing free runs and in-place growth."""

  def __init__(self, n: int):
    self.n = n
    self.starts: list[int] = [0]  # sorted free-run starts
    self.lens: dict[int, int] = {0: n}

  @property
  def free(self) -> int: return sum(self.lens.values())

  @property
  def largest(self) -> int: return max(self.lens.values(), default=0)

  def alloc(self, n: int) -> int | None:
    """Start of a run of n blocks (best fit, lowest address on ties), or None."""
    best = None
    for s in self.starts:
      ln = self.lens[s]
      if ln >= n and (best is None or ln < self.lens[best]): best = s
    if best is None: return None
    self._take(best, n)
    return best

  def extend(self, start: int, cap: int, extra: int) -> bool:
    """Grow the run [start, start + cap) in place by `extra` blocks if the run after it is free."""
    end = start + cap
    if self.lens.get(end, 0) < extra: return False
    self._take(end, extra)
    return True

  def release(self, start: int, n: int):
    if n <= 0: return
    i = bisect.bisect_left(self.starts, start)
    assert start not in self.lens and (i == 0 or self.starts[i - 1] + self.lens[self.starts[i - 1]] <= start), "double free"
    assert i == len(self.starts) or start + n <= self.starts[i], "double free"
    if i < len(self.starts) and self.starts[i] == start + n:  # merge with the next run
      n += self.lens.pop(self.starts.pop(i))
    if i > 0 and (p := self.starts[i - 1]) + self.lens[p] == start:  # and the previous one
      self.lens[p] += n
      return
    self.starts.insert(i, start)
    self.lens[start] = n

  def _take(self, start: int, n: int):
    ln = self.lens.pop(start)
    i = bisect.bisect_left(self.starts, start)
    self.starts.pop(i)
    if ln > n:
      self.starts.insert(i, start + n)
      self.lens[start + n] = ln - n
