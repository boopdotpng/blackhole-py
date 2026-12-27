"""3-tier prefix & session state cache (DRAM slots -> Host RAM LRU -> SSD persistent LRU).

Works natively for hybrid recurrent + KV-attention models (Qwen 3.8 GDN+Attn, Inkling sconv+Attn):
each entry stores the exact serialized `StateBlob` at a prefix length `L`, keyed by the SHA-256
of `(model_tag, token_ids[:L])`. Longest-prefix lookup checks all cached lengths `< len(prompt)`
in a single linear C-speed SHA-256 pass.
"""
from __future__ import annotations
import collections, hashlib, json, os, struct, threading, time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from infserver.backend import StateBlob


def _hash_prefix(model_tag: str, tokens: Sequence[int], lengths: Sequence[int]) -> dict[int, str]:
  """Compute hex SHA-256 keys for all sorted ascending `lengths` in one incremental pass."""
  h = hashlib.sha256()
  h.update(model_tag.encode("utf-8"))
  h.update(b"\x00")
  out: dict[int, str] = {}
  pos = 0
  for length in lengths:
    if length > pos:
      chunk = tokens[pos:length]
      h.update(struct.pack(f"<{len(chunk)}i", *chunk))
      pos = length
    out[length] = h.hexdigest()
  return out


def prefix_key(model_tag: str, tokens: Sequence[int]) -> str:
  return _hash_prefix(model_tag, tokens, (len(tokens),))[len(tokens)]


@dataclass
class _DiskMeta:
  key: str
  model_tag: str
  n_tokens: int
  rank_sizes: tuple[int, ...]
  nbytes: int
  path: Path
  atime: float


class TieredStateCache:
  """Two-tier off-card cache (Host RAM LRU + optional SSD LRU) paired with Tier-0 DRAM slots."""
  def __init__(
    self,
    model_tag: str,
    *,
    ram_bytes: int = 24 << 30,
    ssd_dir: str | Path | None = None,
    ssd_bytes: int = 64 << 30,
  ):
    self.model_tag = model_tag
    self.ram_limit = max(0, int(ram_bytes))
    self.ssd_limit = max(0, int(ssd_bytes))
    self.ssd_dir = Path(ssd_dir) if ssd_dir else None
    self._lock = threading.Lock()

    # Tier 1: Host RAM LRU: key -> StateBlob
    self._ram: collections.OrderedDict[str, StateBlob] = collections.OrderedDict()
    self._ram_used = 0

    # Tier 2: SSD LRU: key -> _DiskMeta
    self._disk: collections.OrderedDict[str, _DiskMeta] = collections.OrderedDict()
    self._disk_used = 0

    # Fast index of cached lengths -> count of entries at that length (across RAM + SSD)
    self._len_counts: dict[int, int] = collections.defaultdict(int)

    # Stats
    self.ram_hits = 0
    self.ssd_hits = 0
    self.misses = 0
    self.saves = 0
    self.evictions_to_ssd = 0
    self.evictions_dropped = 0

    if self.ssd_dir and self.ssd_limit > 0:
      self.ssd_dir.mkdir(parents=True, exist_ok=True)
      self._scan_ssd()

  def _scan_ssd(self):
    """Restore existing cache entries from SSD directory on startup."""
    assert self.ssd_dir is not None
    found: list[_DiskMeta] = []
    for meta_path in self.ssd_dir.glob("*.json"):
      try:
        info = json.loads(meta_path.read_text())
        if info.get("model_tag") != self.model_tag: continue
        bin_path = meta_path.with_suffix(".bin")
        if not bin_path.exists(): continue
        rank_sizes = tuple(int(s) for s in info["rank_sizes"])
        nbytes = sum(rank_sizes)
        if bin_path.stat().st_size != nbytes: continue
        found.append(_DiskMeta(
          key=info["key"],
          model_tag=info["model_tag"],
          n_tokens=int(info["n_tokens"]),
          rank_sizes=rank_sizes,
          nbytes=nbytes,
          path=bin_path,
          atime=meta_path.stat().st_mtime,
        ))
      except Exception:
        continue
    found.sort(key=lambda m: m.atime)
    for m in found:
      self._disk[m.key] = m
      self._disk_used += m.nbytes
      self._len_counts[m.n_tokens] += 1
    self._evict_ssd_locked()

  def _track_len(self, n_tokens: int, delta: int):
    nv = self._len_counts.get(n_tokens, 0) + delta
    if nv <= 0: self._len_counts.pop(n_tokens, None)
    else: self._len_counts[n_tokens] = nv

  def _write_disk_locked(self, key: str, blob: StateBlob) -> bool:
    if not self.ssd_dir or self.ssd_limit <= 0 or blob.nbytes > self.ssd_limit:
      return False
    if key in self._disk:
      self._disk.move_to_end(key)
      return True
    bin_path = self.ssd_dir / f"{key}.bin"
    meta_path = self.ssd_dir / f"{key}.json"
    tmp_bin = self.ssd_dir / f".{key}.{os.getpid()}.tmp"
    tmp_meta = self.ssd_dir / f".{key}.{os.getpid()}.json.tmp"
    try:
      with open(tmp_bin, "wb") as f:
        for rb in blob.rank_blobs: f.write(rb)
      meta = {
        "key": key,
        "model_tag": blob.model_tag,
        "n_tokens": blob.n_tokens,
        "rank_sizes": [len(rb) for rb in blob.rank_blobs],
      }
      tmp_meta.write_text(json.dumps(meta))
      os.replace(tmp_bin, bin_path)
      os.replace(tmp_meta, meta_path)
    except OSError:
      for p in (tmp_bin, tmp_meta):
        try: p.unlink(missing_ok=True)
        except OSError: pass
      return False
    dm = _DiskMeta(
      key=key,
      model_tag=blob.model_tag,
      n_tokens=blob.n_tokens,
      rank_sizes=tuple(len(rb) for rb in blob.rank_blobs),
      nbytes=blob.nbytes,
      path=bin_path,
      atime=time.time(),
    )
    self._disk[key] = dm
    self._disk_used += dm.nbytes
    self._track_len(dm.n_tokens, +1)
    self._evict_ssd_locked()
    return True

  def _evict_ssd_locked(self):
    while self._disk_used > self.ssd_limit and self._disk:
      old_key, dm = self._disk.popitem(last=False)
      self._disk_used -= dm.nbytes
      self._track_len(dm.n_tokens, -1)
      self.evictions_dropped += 1
      try: dm.path.unlink(missing_ok=True)
      except OSError: pass
      try: dm.path.with_suffix(".json").unlink(missing_ok=True)
      except OSError: pass

  def _evict_ram_locked(self):
    while self._ram_used > self.ram_limit and self._ram:
      old_key, old_blob = self._ram.popitem(last=False)
      self._ram_used -= old_blob.nbytes
      self._track_len(old_blob.n_tokens, -1)
      if self._write_disk_locked(old_key, old_blob):
        self.evictions_to_ssd += 1
      else:
        self.evictions_dropped += 1

  def put(self, tokens: Sequence[int], blob: StateBlob) -> str:
    """Insert `blob` for exact `tokens` prefix into Host RAM (spilling cold entries to SSD)."""
    if not tokens or blob.nbytes == 0: return ""
    key = prefix_key(self.model_tag, tokens)
    with self._lock:
      self.saves += 1
      if key in self._ram:
        self._ram.move_to_end(key)
        return key
      if self.ram_limit > 0 and blob.nbytes <= self.ram_limit:
        self._ram[key] = blob
        self._ram_used += blob.nbytes
        self._track_len(blob.n_tokens, +1)
        self._evict_ram_locked()
      else:
        self._write_disk_locked(key, blob)
    return key

  def lookup_longest(self, tokens: Sequence[int], *, max_length: int | None = None) -> tuple[str, StateBlob] | None:
    """Find the longest cached prefix strictly shorter than `len(tokens)` (or `<= max_length`).

    Returns `(tier, StateBlob)` where `tier` is `"ram"` or `"ssd"`, or `None` on miss.
    """
    limit = (len(tokens) - 1) if max_length is None else min(max_length, len(tokens) - 1)
    if limit <= 0: return None
    with self._lock:
      cand_lens = sorted(L for L in self._len_counts if 0 < L <= limit)
      if not cand_lens:
        self.misses += 1
        return None
      keys_by_len = _hash_prefix(self.model_tag, tokens, cand_lens)
      for L in reversed(cand_lens):
        k = keys_by_len[L]
        if k in self._ram:
          self._ram.move_to_end(k)
          self.ram_hits += 1
          return "ram", self._ram[k]
        if k in self._disk:
          dm = self._disk[k]
          self._disk.move_to_end(k)
          blob = self._read_disk_locked(dm)
          if blob is None: continue
          self.ssd_hits += 1
          # Promote hot SSD hit into RAM if it fits
          if self.ram_limit > 0 and blob.nbytes <= self.ram_limit and k not in self._ram:
            self._ram[k] = blob
            self._ram_used += blob.nbytes
            self._track_len(blob.n_tokens, +1)
            self._evict_ram_locked()
          return "ssd", blob
      self.misses += 1
      return None

  def _drop_disk_locked(self, dm: _DiskMeta):
    if self._disk.pop(dm.key, None) is not None:
      self._disk_used = max(0, self._disk_used - dm.nbytes)
      self._track_len(dm.n_tokens, -1)
    try: dm.path.unlink(missing_ok=True)
    except OSError: pass
    try: dm.path.with_suffix(".json").unlink(missing_ok=True)
    except OSError: pass

  def _read_disk_locked(self, dm: _DiskMeta) -> StateBlob | None:
    try:
      raw = dm.path.read_bytes()
      if len(raw) != dm.nbytes:
        self._drop_disk_locked(dm)
        return None
      ranks, off = [], 0
      for sz in dm.rank_sizes:
        ranks.append(raw[off:off + sz])
        off += sz
      return StateBlob(dm.model_tag, dm.n_tokens, tuple(ranks))
    except OSError:
      self._drop_disk_locked(dm)
      return None

  def stats(self) -> dict:
    with self._lock:
      return {
        "ram_entries": len(self._ram),
        "ram_used_mb": round(self._ram_used / (1 << 20), 2),
        "ram_limit_mb": round(self.ram_limit / (1 << 20), 2),
        "ssd_entries": len(self._disk),
        "ssd_used_mb": round(self._disk_used / (1 << 20), 2),
        "ssd_limit_mb": round(self.ssd_limit / (1 << 20), 2),
        "ram_hits": self.ram_hits,
        "ssd_hits": self.ssd_hits,
        "misses": self.misses,
        "saves": self.saves,
        "evictions_to_ssd": self.evictions_to_ssd,
        "evictions_dropped": self.evictions_dropped,
      }
