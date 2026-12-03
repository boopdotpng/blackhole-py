"""Off-device sequence state: a pinned host arena (DMA at ~55 GB/s, overlapping compute) backed by a disk tier.

State is stored as content-keyed blobs, shared between snapshots:
  chunk  full-attention KV of one sequence's blocks [32i, 32i + 32) (1024 positions), keyed by a hash chained over the
         token prefix it encodes, so every conversation that starts with the same system prompt shares its chunks;
  tail   what continuing a sequence of exactly n tokens needs besides full-attention KV (sliding-window rings, conv
         histories), keyed by the n-token prefix.
A Snapshot is (tokens, chunks, tail): restoring it into a slot resumes the sequence at len(tokens).
"""
from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PAGE = 2 << 20             # host arena page (one full chunk region: 32 blocks x 64 KiB)
CHUNK_TOKENS = 1024        # positions per full-attention KV chunk
CHUNK_BLOCKS = CHUNK_TOKENS // 32


def chain_keys(tokens: np.ndarray) -> list[bytes]:
  """keys[i] identifies tokens[:1024 * (i + 1)] (only whole chunks): h_i = H(h_{i-1} || chunk i)."""
  out, h = [], b""
  for i in range(len(tokens) // CHUNK_TOKENS):
    h = hashlib.blake2b(h + tokens[i * CHUNK_TOKENS:(i + 1) * CHUNK_TOKENS].tobytes(), digest_size=16).digest()
    out.append(h)
  return out


def prefix_key(tokens: np.ndarray, n: int, chain: list[bytes] | None = None) -> bytes:
  """Key of exactly tokens[:n]."""
  chain = chain if chain is not None else chain_keys(tokens[:n])
  i = n // CHUNK_TOKENS
  h = chain[i - 1] if i else b""
  if n % CHUNK_TOKENS == 0 and i: return h
  return hashlib.blake2b(h + tokens[i * CHUNK_TOKENS:n].tobytes() + n.to_bytes(8, "little"), digest_size=16).digest()


@dataclass(eq=False)
class Blob:
  key: str
  nbytes: int
  pages: list[int] | None = None       # host arena pages holding it
  ready: Any = None                    # CopyEvent of the copy that fills `pages` (None: done)
  path: Path | None = None             # disk copy
  io: concurrent.futures.Future | None = None  # disk read/write in flight
  users: int = 0                       # restores / copies using `pages` (not evictable from host)
  snaps: set = field(default_factory=set)  # snapshot keys referencing it
  holds: int = 0                       # live owners besides snapshots (resident checkpoints)
  next: int | None = None              # tails: the greedy token after this prefix, when known (prompt ends)
  used: float = field(default_factory=time.monotonic)


@dataclass(eq=False)
class Snapshot:
  key: str
  tokens: np.ndarray
  chunks: list[Blob]
  tail: Blob
  used: float = field(default_factory=time.monotonic)
  pinned: int = 0  # a preempted request's state: never evicted

  @property
  def n(self) -> int: return len(self.tokens)

  @property
  def blobs(self) -> list[Blob]: return [*self.chunks, self.tail]


class Store:
  def __init__(self, dev, host_bytes: int, disk_dir: Path | None, disk_bytes: int, log=print):
    devs = tuple(dev) if isinstance(dev, (list, tuple)) else (dev,)
    self.dev, self.devs, self.log = devs[0], devs, log
    self.npages = max(1, host_bytes // PAGE)
    if len(devs) == 1:
      # TODO macOS: pinned() raises there (can_pin is False: only server-allocated memory can be pinned), so the host tier doesn't start
      self.arena = devs[0].pinned(self.npages * PAGE)
    else:
      import tinybh as bh
      self.arena = bh.SharedPinnedMemory(devs, self.npages * PAGE)
    self.free_pages = list(range(self.npages - 1, -1, -1))
    self.blobs: dict[str, Blob] = {}
    self.snaps: dict[str, Snapshot] = {}
    self.dir, self.disk_bytes, self.disk_used = disk_dir, disk_bytes, 0
    self.io = concurrent.futures.ThreadPoolExecutor(2, thread_name_prefix="kv-disk")
    self.writing: set[Blob] = set()
    self.stats = collections.Counter()
    if self.dir: self._load_index()

  # ---- host pages ----

  @property
  def host_used(self) -> int: return (self.npages - len(self.free_pages)) * PAGE

  def _alloc_pages(self, nbytes: int, protect: set | None = None) -> list[int] | None:
    need = -(-nbytes // PAGE)
    if need > self.npages: return None
    while len(self.free_pages) < need:
      if not self._evict_host(protect or set()): return None
    return [self.free_pages.pop() for _ in range(need)]

  def _evict_host(self, protect: set) -> bool:
    """Free the least recently used evictable blob's pages, preferring ones already on disk; one that something
    still references but isn't on disk yet is written out first."""
    best = None
    for b in self.blobs.values():
      if b.pages is None or b.users or b.io or b in protect or not (b.ready is None or b.ready.done): continue
      rank = (b.path is None and bool(b.snaps or b.holds), b.used)
      if best is None or rank < best[0]: best = rank, b
    if best is None: return False
    b = best[1]
    if (b.snaps or b.holds) and b.path is None and self.dir is not None:
      self._write(b).result()
      self.poll()
    self.free_pages.extend(b.pages)
    b.pages = None
    if b.path is None: self._drop(b)
    self.stats["host_evictions"] += 1
    return True

  def segments(self, blob: Blob):
    """(arena byte offset, bytes) runs of the blob's data, in order."""
    left = blob.nbytes
    for p in blob.pages:
      n = min(PAGE, left)
      yield p * PAGE, n
      left -= n

  def copies(self, blob: Blob, regions, to_host: bool) -> list:
    """Copy list (dst, dst_off, src, src_off, n) between device regions [(buf, off, n)] and the blob's pages."""
    out, segs = [], list(self.segments(blob))
    si, so = 0, 0
    for buf, off, n in regions:
      while n:
        at, sn = segs[si]
        k = min(n, sn - so)
        out.append((self.arena, at + so, buf, off, k) if to_host else (buf, off, self.arena, at + so, k))
        off, n, so = off + k, n - k, so + k
        if so == sn: si, so = si + 1, 0
    return out

  # ---- blobs ----

  def get(self, key: str) -> Blob | None:
    b = self.blobs.get(key)
    if b is not None and b.pages is None and b.path is None: return None
    return b

  def new_blob(self, key: str, nbytes: int, protect: set | None = None) -> Blob | None:
    pages = self._alloc_pages(nbytes, protect)
    if pages is None: return None
    b = self.blobs[key] = Blob(key, nbytes, pages)
    return b

  def ensure_host(self, blob: Blob, protect: set | None = None) -> bool | None:
    """True if the blob is in host memory; False while it loads from disk; None if it can't be loaded."""
    blob.used = time.monotonic()
    if blob.pages is not None: return blob.ready is None or blob.ready.done
    if blob.io is not None: return False
    if blob.path is None: return None
    pages = self._alloc_pages(blob.nbytes, protect)
    if pages is None: return None
    blob.pages = pages
    segs = list(self.segments(blob))
    def read(path=blob.path, segs=segs, mem=self.arena.mem):
      with open(path, "rb", buffering=0) as f:
        for at, n in segs:
          got = f.readinto(mem[at:at + n])
          if got != n: raise IOError(f"short read from {path}")
    blob.io = self.io.submit(read)
    self.stats["disk_loads"] += 1
    return False

  def _write(self, blob: Blob) -> concurrent.futures.Future:
    path = self.dir / "blobs" / f"{blob.key}.bin"
    segs, mem = list(self.segments(blob)), self.arena.mem
    def write():
      tmp = path.with_suffix(f".{os.getpid()}.{id(segs)}.tmp")
      with open(tmp, "wb", buffering=0) as f:
        for at, n in segs: f.write(mem[at:at + n])
      os.replace(tmp, path)
      return path
    blob.io = self.io.submit(write)
    self.writing.add(blob)
    return blob.io

  def poll(self):
    """Retire finished disk IO and start write-behind (call from the engine thread)."""
    for b in [b for b in self.blobs.values() if b.io is not None and b.io.done()]:
      fut, b.io = b.io, None
      wrote = b in self.writing
      self.writing.discard(b)
      try: res = fut.result()
      except Exception as ex:
        self.log(f"kv: disk {'write' if wrote else 'read'} of {b.key} failed: {ex!r}")
        if not wrote:  # the host copy never arrived: back to disk-only, or gone
          self.free_pages.extend(b.pages)
          b.pages = None
          if b.path is not None: b.path.unlink(missing_ok=True); self.disk_used -= b.nbytes; b.path = None
          self._drop(b)
        continue
      if wrote:
        b.path = res
        self.disk_used += b.nbytes
        self.stats["disk_writes"] += 1
        self._trim_disk()
    # write-behind: keep the host arena evictable without stalls once it is 70% full
    if self.dir is not None and not self.writing and self.host_used > 0.7 * self.npages * PAGE:
      cands = [b for b in self.blobs.values() if b.pages is not None and b.path is None and not b.io
               and (b.snaps or b.holds) and (b.ready is None or b.ready.done)]
      if cands: self._write(min(cands, key=lambda b: b.used))

  def _trim_disk(self):
    while self.disk_used > self.disk_bytes:
      cands = [b for b in self.blobs.values() if b.path is not None and not b.io and not b.users]
      if not cands: return
      b = min(cands, key=lambda b: b.used)
      b.path.unlink(missing_ok=True)
      b.path = None
      self.disk_used -= b.nbytes
      if b.pages is None: self._drop(b)

  def _drop(self, blob: Blob):
    """Forget a blob that is nowhere anymore, and every snapshot that needs it."""
    if blob.io is not None:  # never free pages a disk thread is using
      fut, blob.io = blob.io, None
      try: res = fut.result()
      except Exception: res = None
      if blob in self.writing and res is not None: Path(res).unlink(missing_ok=True)
      self.writing.discard(blob)
    self.blobs.pop(blob.key, None)
    for sk in list(blob.snaps): self.drop_snapshot(self.snaps.get(sk))
    if blob.pages is not None:
      self.free_pages.extend(blob.pages)
      blob.pages = None
    if blob.path is not None:
      blob.path.unlink(missing_ok=True)
      self.disk_used -= blob.nbytes
      blob.path = None

  def release(self, blob: Blob):
    """Drop a hold; a blob nobody references is freed."""
    blob.holds -= 1
    if blob.holds <= 0 and not blob.snaps and not blob.users: self._drop(blob)

  # ---- snapshots ----

  def add_snapshot(self, tokens: np.ndarray, chunks: list[Blob], tail: Blob, *, pinned=False) -> Snapshot:
    key = tail.key
    if (s := self.snaps.get(key)) is not None:
      s.used = time.monotonic()
      s.pinned += int(pinned)
      return s
    s = self.snaps[key] = Snapshot(key, tokens.copy(), chunks, tail, pinned=int(pinned))
    for b in s.blobs: b.snaps.add(key)
    if self.dir and not pinned:
      meta = {"tokens": tokens.tolist(), "chunks": [b.key for b in chunks], "tail": tail.key,
              "sizes": {b.key: b.nbytes for b in s.blobs}, "next": tail.next}
      tmp = self.dir / "snaps" / f"{key}.json.tmp"
      tmp.write_text(json.dumps(meta))
      os.replace(tmp, tmp.with_suffix(""))
    return s

  def drop_snapshot(self, s: Snapshot | None):
    if s is None or self.snaps.pop(s.key, None) is None: return
    if self.dir: (self.dir / "snaps" / f"{s.key}.json").unlink(missing_ok=True)
    for b in s.blobs:
      b.snaps.discard(s.key)
      if not b.snaps and not b.holds and not b.users: self._drop(b)

  def unpin(self, s: Snapshot):
    s.pinned = max(0, s.pinned - 1)

  def lookup(self, ids: np.ndarray, limit: int) -> tuple[Snapshot | None, int]:
    """Longest snapshot whose tokens are a prefix of ids[:limit], or all of ids if it knows the next token."""
    best, bn = None, 0
    for s in self.snaps.values():
      n = s.n
      if bn < n and (n <= limit or (n == len(ids) and s.tail.next is not None)) and np.array_equal(s.tokens, ids[:n]):
        best, bn = s, n
    return best, bn

  def _load_index(self):
    (self.dir / "blobs").mkdir(parents=True, exist_ok=True)
    (self.dir / "snaps").mkdir(parents=True, exist_ok=True)
    files = {p.stem: p for p in (self.dir / "blobs").glob("*.bin")}
    for p in (self.dir / "blobs").glob("*.tmp"): p.unlink(missing_ok=True)
    for f in sorted((self.dir / "snaps").glob("*.json"), key=lambda p: p.stat().st_mtime):
      try: meta = json.loads(f.read_text())
      except (json.JSONDecodeError, OSError): f.unlink(missing_ok=True); continue
      keys = [*meta["chunks"], meta["tail"]]
      if any(k not in files for k in keys): f.unlink(missing_ok=True); continue
      blobs = []
      for k in keys:
        b = self.blobs.get(k)
        if b is None:
          b = self.blobs[k] = Blob(k, meta["sizes"][k], path=files[k], used=files[k].stat().st_mtime)
          self.disk_used += b.nbytes
        blobs.append(b)
      s = self.snaps[f.stem] = Snapshot(f.stem, np.array(meta["tokens"], np.uint32), blobs[:-1], blobs[-1],
                                        used=f.stat().st_mtime)
      if meta.get("next") is not None: s.tail.next = meta["next"]
      for b in s.blobs: b.snaps.add(s.key)
    used = {b.path for b in self.blobs.values()}
    for p in files.values():
      if p not in used: p.unlink(missing_ok=True)
    if self.snaps: self.log(f"kv: {len(self.snaps)} snapshots on disk ({self.disk_used / 2**30:.1f} GiB)")
    self._trim_disk()

  def flush(self) -> int:
    """Write every snapshot's blobs that are only in host memory to disk (blocking). Returns bytes written."""
    if self.dir is None: return 0
    for b in list(self.writing):
      if b.io is not None: b.io.result()
    self.poll()
    todo = {b for s in self.snaps.values() if not s.pinned for b in s.blobs if b.path is None and b.pages is not None}
    for b in todo:
      if b.ready is not None: b.ready.wait()
      self._write(b)
    for b in todo: b.io.result()
    self.poll()
    return sum(b.nbytes for b in todo)

  def close(self):
    self.io.shutdown(wait=True)
    self.poll()
    if hasattr(self.arena, "close"): self.arena.close()
