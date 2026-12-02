"""Tensor parallelism (TP=2) for Inkling 2 Mini over two TT-Link-connected Blackhole cards.

Each card holds half of every attention head group and half of every expert:
  attention  12 of 24 query heads, 4 of 8 KV heads (half the Q/K/V columns, half the KV cache), O rows of those heads
  MoE        all 128 experts, each sliced to 576 of 1152 intermediate channels (W13 columns, W2 rows)
  LM head    half of the vocabulary columns; each card's argmax winners are merged on the host
Everything on the residual stream (mixes, routers, message gates, convs, norms) is replicated and computed on both
cards. The two row-parallel matmuls per layer pass (O and MoE W2) all-reduce their FP32 partials worker-to-worker
across the cards (examples.inkling.TpSum) right before their conv epilogue, so both cards keep bit-identical residuals.

Weight images are re-sliced on the host from the single-card images: column slices keep the tile order, K-row slices
regroup tiles (W2 goes from GROUP=4 over 36 K tiles to GROUP=3 over 18), and the two tiles whose columns are indexed by
global head (the attention sink tile of Q, the dynamic-conv gate tile of K/V) get their columns permuted so local head
h sits where the single-card kernels look for head h.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import tinybh as bh

if __package__:
  from . import inkling as ink
else:
  import inkling as ink

TP = 2
W2_GROUP = 3   # 18 local K tiles per expert: GROUP=3 keeps >= 4 K-groups for the prefill W2 prefetch depth


# ---- tiled weight image surgery (images are [K/32/GROUP, pitch, GROUP, tile_bytes] with tiles of N columns) ----

def _tiles(raw: np.ndarray, lay: dict[str, Any]) -> tuple[np.ndarray, int]:
  tb = ink.TILE_BYTES[ink.FMT_FROM_LAYOUT[lay["format"]]]
  kt = lay["K"] // 32
  g = lay["GROUP"]
  img = np.asarray(raw, np.uint8).reshape(-1)[:kt // g * lay["pitch"] * g * tb]
  return img.reshape(kt // g, lay["pitch"], g, tb), tb


def _pitch(nt: int) -> int: return nt + (nt + 1) % 2


def take_cols(raw: np.ndarray, lay: dict[str, Any], cols: Sequence[int]) -> tuple[np.ndarray, dict[str, Any]]:
  """Keep output-column tiles `cols` (in that order) of a weight image."""
  t, _ = _tiles(raw, lay)
  nt = len(cols)
  out = np.zeros((t.shape[0], _pitch(nt), t.shape[2], t.shape[3]), np.uint8)
  out[:, :nt] = t[:, list(cols)]
  return out.reshape(-1), dict(lay, N=nt * 32, pitch=_pitch(nt))


def take_krows(raw: np.ndarray, lay: dict[str, Any], ktiles: Sequence[int], group: int) -> tuple[np.ndarray, dict[str, Any]]:
  """Keep input-row (K) tiles `ktiles` of a weight image and regroup them into `group`-tile K-groups."""
  t, tb = _tiles(raw, lay)
  kg, pitch, g, _ = t.shape
  rows = t.transpose(0, 2, 1, 3).reshape(kg * g, pitch, tb)[list(ktiles)]   # [kt', pitch, tb]
  kt = len(ktiles)
  assert kt % group == 0, f"{kt} K tiles do not split into groups of {group}"
  out = rows.reshape(kt // group, group, pitch, tb).transpose(0, 2, 1, 3)
  return np.ascontiguousarray(out).reshape(-1), dict(lay, K=kt * 32, GROUP=group)


def permute_tile_cols(raw: np.ndarray, lay: dict[str, Any], tile: int, perm: Sequence[int]) -> np.ndarray:
  """New column j of output tile `tile` = old column perm[j] (BF16 images only; tiles are 2x2 faces of 16x16)."""
  assert lay["format"] == "bf16" and len(perm) == 32
  t, _ = _tiles(raw, lay)
  t = t.copy()
  u = t[:, tile].view(np.uint16).reshape(-1, 2, 2, 16, 16)                    # [kg*g, row face, col face, r, c]
  m = u.transpose(0, 1, 3, 2, 4).reshape(-1, 32, 32)[:, :, list(perm)]       # [kg*g, row, col]
  t[:, tile] = m.reshape(-1, 2, 16, 2, 16).transpose(0, 1, 3, 2, 4).reshape(t[:, tile].shape[0], t.shape[2], -1).view(np.uint8)
  return t.reshape(-1)


def _front(sel: Sequence[int]) -> list[int]:
  """Column permutation that moves columns `sel` to the front and keeps the rest in order."""
  return list(sel) + [c for c in range(32) if c not in set(sel)]


# ---- per-rank shards ----

def shard_q(raw, lay, rank: int):
  """Q projection columns [q 96 | gate 96 | rv 12 | sink 1] -> this rank's 12 heads [q 48 | gate 48 | rv 6 | sink 1]."""
  nh, ht = ink.H // TP, ink.HT
  h0 = rank * nh
  q = range(h0 * ht, (h0 + nh) * ht)
  gate = range(ink.H * ht + h0 * ht, ink.H * ht + (h0 + nh) * ht)
  rv0 = 2 * ink.H * ht
  rv = range(rv0 + h0 // 2, rv0 + (h0 + nh) // 2)
  sink = rv0 + ink.H // 2
  img, out = take_cols(raw, lay, [*q, *gate, *rv, sink])
  return permute_tile_cols(img, out, out["N"] // 32 - 1, _front(range(h0, h0 + nh))), out


def shard_kv(raw, lay, rank: int):
  """K or V projection columns [32 head tiles | dyn-gate tile in the pitch pad] -> this rank's 4 heads + its dyn tile."""
  nkv, ht = ink.KV // TP, ink.HT
  h0 = rank * nkv
  img, out = take_cols(raw, lay, [*range(h0 * ht, (h0 + nkv) * ht), ink.KV * ht])
  return permute_tile_cols(img, out, nkv * ht, _front(range(h0 * 4, (h0 + nkv) * 4))), out   # 4 taps per head


def shard_o(raw, lay, rank: int):
  """O projection: this rank's heads' K rows."""
  kt = lay["K"] // 32 // TP
  return take_krows(raw, lay, range(rank * kt, (rank + 1) * kt), lay["GROUP"])


def shard_w13(raw, lay, rank: int):
  """Expert W13 columns [gate 36 | up 36] -> this rank's [gate 18 | up 18]."""
  it = ink.INTER_T // TP
  return take_cols(raw, lay, [*range(rank * it, (rank + 1) * it), *range(ink.INTER_T + rank * it, ink.INTER_T + (rank + 1) * it)])


def shard_w2(raw, lay, rank: int):
  """Expert W2 rows: this rank's 18 intermediate K tiles, regrouped to W2_GROUP."""
  it = ink.INTER_T // TP
  return take_krows(raw, lay, range(rank * it, (rank + 1) * it), W2_GROUP)


def head_cols(nt: int, rank: int) -> range:
  """LM-head vocabulary tiles held by `rank`."""
  half = (nt + TP - 1) // TP
  return range(rank * half, min(nt, (rank + 1) * half))


def shard_head(raw, lay, rank: int):
  return take_cols(raw, lay, head_cols(lay["N"] // 32, rank))


def channel_slice(rank: int, per_head: int, nheads: int) -> slice:
  """Slice of a per-channel vector holding this rank's nheads // TP heads of `per_head` channels each."""
  n = nheads // TP * per_head
  return slice(rank * n, (rank + 1) * n)


# ---- two-card runner (HCQ2 MultiGraph + engine-compatible interface) ----

class _MirrorKVBase:
  """List-like view that keeps `kv_base[slot]` identical across every TP rank."""
  def __init__(self, ranks: Sequence[ink.Inkling]): self._ranks = ranks
  def __len__(self) -> int: return len(self._ranks[0].kv_base)
  def __getitem__(self, slot: int) -> int: return self._ranks[0].kv_base[slot]
  def __setitem__(self, slot: int, base: int):
    for m in self._ranks: m.kv_base[slot] = base


class InklingTP:
  """Inkling 2 Mini over two linked cards in tensor parallel. Same decode/prefill/engine interface as ink.Inkling.

  Captures and replays every graph variant as a tinybh `MultiGraph` (copying tinygrad's HCQ2 multi-device sync):
  all ranks capture and compile before any card is submitted, cross-device kernels synchronize via shared host-pinned
  `PKT_SIGNAL` / `PKT_WAIT` slots, and every replay fences all ranks before re-arming signals and kicking both CPs.
  """

  def __init__(self, devs: Sequence[bh.Device], root: Path = ink.WEIGHTS, **kw):
    if len(devs) != TP: raise ValueError(f"InklingTP needs exactly {TP} devices")
    self.devs = tuple(devs)
    self.link = bh.connect(self.devs)
    try:
      self.ranks = [ink.Inkling(d, root, tp=(r, TP), **kw) for r, d in enumerate(self.devs)]
    except BaseException:
      self.link.close()
      raise
    m = self.ranks[0]
    self.dev = self.devs[0]
    self.vocab, self.slots, self.max_ctx, self.prefill_chunk = m.vocab, m.slots, m.max_ctx, m.prefill_chunk
    self.pool_blocks = min(rk.pool_blocks for rk in self.ranks)
    self.tau_floor, self.ring_nblk = m.tau_floor, m.ring_nblk
    self.full_keys = m.full_keys
    self.BLOCK_BYTES = m.BLOCK_BYTES * TP   # combined full-attention KV bytes per 32-token block across both ranks
    self.kv_base = _MirrorKVBase(self.ranks)
    self.t_wait = 0.0
    self.graphs: dict[tuple[bool, bool, int], bh.MultiGraph] = {}          # (prompt, tau, tile_rows) -> MultiGraph
    self.prefill_graphs: dict[tuple[bool, bool], bh.MultiGraph] = {}  # (with_head, tau) -> MultiGraph

  def close(self):
    for g in (*self.graphs.values(), *self.prefill_graphs.values()):
      try: g.close()
      except Exception: pass
    self.graphs.clear()
    self.prefill_graphs.clear()
    self.link.close()

  @property
  def profile(self) -> bool: return self.ranks[0].profile
  @profile.setter
  def profile(self, v: bool):
    for m in self.ranks: m.profile = v

  def _ensure_graph(self, prompt: bool, tau: bool, tile_rows: int) -> bh.MultiGraph:
    key = (prompt, tau, tile_rows)
    g = self.graphs.get(key)
    if g is None:
      with bh.MultiGraph(self.devs, profile=self.profile) as g:
        for r, rk in enumerate(self.ranks):
          rk.tau_on = tau
          with g.rank(r): rk.enqueue(prompt, tile_rows)
      self.graphs[key] = g
    return g

  def _ensure_prefill_graph(self, with_head: bool, tau: bool) -> bh.MultiGraph:
    g = self.prefill_graphs.get((with_head, tau))
    if g is None:
      with bh.MultiGraph(self.devs, profile=self.profile) as g:
        for r, rk in enumerate(self.ranks):
          rk.tau_on = tau
          with g.rank(r): rk.enqueue_prefill(with_head)
      self.prefill_graphs[with_head, tau] = g
    return g

  def _fence_all(self, timeout: float):
    for d in self.devs: d.last_event().wait(timeout)

  def _merge_tokens(self, rows: Sequence[int]) -> np.ndarray:
    """Greedy token per row: the larger of the two cards' winners (each card's argmax covers its vocabulary half)."""
    keys, cols = [], []
    for m in self.ranks:
      a = m.amax.numpy()[:, list(rows)]                   # [cores, rows, (key, local column)]
      keys.append(a[..., 0].view(np.int32))
      cols.append(a[..., 1].astype(np.int64) + m.vocab0)
    k, c = np.concatenate(keys), np.concatenate(cols)
    return c[k.argmax(0), np.arange(k.shape[1])]

  def _merge_logits(self, rows: Sequence[int]) -> np.ndarray:
    return np.concatenate([m.local_logits(rows) for m in self.ranks], axis=1)

  def forward(self, rows: list[tuple[int, int, int]], *, prompt: bool, logits: bool = False) -> np.ndarray:
    self._fence_all(30.0)
    tau = [rk.prepare_step(rows, prompt=prompt) for rk in self.ranks][0]
    g = self._ensure_graph(prompt, tau, ink.decode_tile_rows(prompt, len(rows)))
    t0 = time.monotonic()
    g(timeout=30.0).wait(30.0)
    self.t_wait += time.monotonic() - t0
    idx = range(len(rows))
    return self._merge_logits(idx) if logits else self._merge_tokens(idx)

  def decode(self, rows: list[tuple[int, int, int]], logits: bool = False) -> np.ndarray:
    return self.forward(rows, prompt=False, logits=logits)

  def forward_prefill(self, slot: int, start: int, tokens: list[int], *, with_head: bool, logits: bool = False):
    self._fence_all(60.0)
    tau = [rk.prepare_prefill(slot, start, tokens) for rk in self.ranks][0]
    g = self._ensure_prefill_graph(with_head, tau)
    t0 = time.monotonic()
    g(timeout=60.0).wait(60.0)
    self.t_wait += time.monotonic() - t0
    if not with_head: return None
    last_r = (len(tokens) - 1) & 31
    return self._merge_logits([last_r])[0] if logits else np.int64(self._merge_tokens([last_r])[0])

  def prefill(self, slot: int, tokens: list[int], start: int = 0, logits: bool = False) -> np.ndarray:
    return ink.Inkling.prefill(self, slot, tokens, start, logits)  # type: ignore[arg-type]  # same chunking logic

  # ---- sequence state across both cards (for engine snapshots, offload and forks) ----
  def full_regions(self, base: int, b0: int, b1: int) -> list[tuple[Any, int, int]]:
    return [reg for rk in self.ranks for reg in rk.full_regions(base, b0, b1)]

  def tail_regions(self, slot: int, n: int) -> list[tuple[Any, int, int]]:
    return [reg for rk in self.ranks for reg in rk.tail_regions(slot, n)]
