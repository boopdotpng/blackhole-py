"""Shared v4 model utilities: weight packing, eth-aware upload, zeroing, offline tracing, and state DMA."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence
import ml_dtypes
import numpy as np
from tinybh import (
  AddrSpace,
  Buffer,
  P150,
  Param,
  TILED,
  Tile,
  bf16,
  bfp8,
  dram,
  dst,
  f32,
  kernel,
  noc,
  pack,
  shard,
  unpack,
)
from tinybh.helpers import round_up

CORES = 138
REPO_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = REPO_ROOT.parent / "weights"


def faces_bf16(w_nk, n: int = 4) -> np.ndarray:
  """[N, K] torch.Tensor or ndarray -> bf16 uint16 [N/(16*n), K/16, n, 16(k), 16(n)] for x @ W."""
  if hasattr(w_nk, "to"):
    import torch
    a = w_nk.to(torch.bfloat16).view(torch.uint16).numpy()
  else:
    a = np.asarray(w_nk, dtype=ml_dtypes.bfloat16).view(np.uint16)
  a = np.pad(a, ((0, -a.shape[0] % (16 * n)), (0, 0)))
  return np.ascontiguousarray(a.reshape(-1, n, 16, a.shape[1] // 16, 16).transpose(0, 3, 1, 4, 2))


def upload_buffer(
  a,
  *,
  dtype=None,
  shape: Buffer | tuple[int, ...] | None = None,
  face: int | None = None,
  device=0,
  cluster=None,
) -> Buffer:
  """Upload a NumPy array or PyTorch tensor into a tiled device Buffer (Ethernet-aware on TP=2)."""
  if hasattr(a, "numpy"):
    import torch
    a = (a.view(torch.uint16) if a.dtype is torch.bfloat16 else a).numpy()
  arr = np.ascontiguousarray(a, np.float32 if (a.dtype.kind == "f" and dtype in (None, f32)) else a.dtype)
  spec = (
    shape if isinstance(shape, Buffer)
    else Buffer(shape, dtype or f32, face=face or 16) if shape is not None
    else None
  )
  if (
    cluster is not None
    and device is not cluster.cards[0]
    and arr.nbytes >= (4 << 20)
    and cluster.links.get((cluster.cards[0], device))
  ):
    tmp = Buffer.from_numpy(arr, dtype=dtype, shape=spec, device=cluster.cards[0], layout=TILED if spec is None else None)
    out = tmp.to(device, via="eth")
    tmp.free()
    return out
  if spec is not None:
    return Buffer.from_numpy(arr, dtype=dtype, shape=spec, device=device)
  return Buffer.from_numpy(arr, dtype=dtype, device=device, layout=TILED, face=face or 16)


@kernel(cores=CORES)
def bf16_to_bfp8(src: Tile[bf16, "n", "width"]):
  """Hardware BF16 -> BFP8 weight packer (transposed per 16x16 face for unpack.a(T=True) in GEMV)."""
  out = dram.alloc(src.tiles, bfp8)
  for i in shard(src.tiles[0]):
    out[i] = pack(unpack.dst(noc.read(src[i], stages=2), T=True), dtype=bfp8)
  return out


def quantize_bfp8(t: Buffer) -> Buffer:
  """Convert a tiled BF16 weight buffer (..., width) to BFP8 on-device and free the BF16 source."""
  width = t.shape[-1]
  out = bf16_to_bfp8(t.view(-1, width)).view(*t.shape)
  t.free()
  return out


@kernel(cores=CORES)
def zero_tiles(buf: Tile[f32 | bf16, "N"]):
  """Zero any dense 16x16 tiled f32/bf16 DRAM buffer in place on-device at full DRAM bandwidth."""
  out = dram.update(buf)
  z = pack(dst.zeros(()), dtype=buf.dtype)
  for i in shard(buf.tiles[0]):
    out[i] = z
  return out


def safe_argmax(logits: np.ndarray) -> int:
  """Return argmax index of 1D `logits`, treating NaN entries as -inf."""
  am = int(np.argmax(logits))
  if np.isnan(logits[am]):
    am = int(np.argmax(np.where(np.isnan(logits), -np.inf, logits)))
  return am


def plan_fixed_chunks(n_tokens: int, chunk_size: int) -> list[int]:
  """Split `n_tokens` into chunks of at most `chunk_size`."""
  if n_tokens <= 0: return []
  sz = max(1, int(chunk_size))
  chunks, rem = [], n_tokens
  while rem > 0:
    take = min(sz, rem)
    chunks.append(take)
    rem -= take
  return chunks


class OfflineGraph:
  """Offline graph recorder that lowers every unique v4 kernel configuration to `to='emit'`."""

  def __init__(self, l1_floor: int = 0):
    self.l1_floor = l1_floor
    self.launches: list[tuple[str, Any]] = []
    self._cache: dict[tuple, Any] = {}

  def enqueue(self, k, *args, timed: bool = False, **kw):
    del timed
    ins = [a for a in args if isinstance(a, Buffer)]
    key = (
      k,
      tuple(a.key if isinstance(a, Buffer) else ("P", a.bounds) if isinstance(a, Param) else a for a in args),
      tuple(sorted(kw.items())),
    )
    if (p := self._cache.get(key)) is None:
      p = k.lower(*args, grid=P150, to="emit", **kw)
      assert len(p.binary.image) > 0
      self._cache[key] = p
    self.launches.append((k.__name__, p))
    upd = dict(p.updates)
    out = []
    for i, x in enumerate(p.outputs):
      if i in upd:
        out.append(ins[upd[i]])
      elif x.space == "L1":
        b = Buffer(x.shape or (1,), x.dtype, AddrSpace.LOCAL, face=x.rows, cores=(1 << p.cores) - 1)
        self.l1_floor -= round_up(max(64, b.nbytes), 64)
        out.append(b)
      else:
        out.append(Buffer(x.shape or (1,), x.dtype, AddrSpace.GLOBAL, face=x.rows))
    return out[0] if len(out) == 1 else tuple(out)


def enqueue_op(graph, k, *args, **kw):
  """Enqueue a v4 kernel into either a live `CommandGraph` or an `OfflineGraph`."""
  return graph.enqueue(k, *args, **kw) if isinstance(graph, OfflineGraph) else k.enqueue(graph, *args, **kw)


def gather_d2h(card, slices: Sequence[tuple[Any, int, int]], dst_mv: memoryview) -> None:
  """Copy `(mem, byte_offset, nbytes)` slices from one card's DRAM sequentially into `dst_mv`."""
  off = 0
  for mem, byte_off, nb in slices:
    if nb <= 0: continue
    card.copy_host(False, mem.addr + byte_off, dst_mv[off : off + nb], nb)
    off += nb


def scatter_h2d(card, slices: Sequence[tuple[Any, int, int]], src_mv: memoryview) -> None:
  """Copy contiguous `src_mv` bytes back into `(mem, byte_offset, nbytes)` slices on one card's DRAM."""
  off = 0
  for mem, byte_off, nb in slices:
    if nb <= 0: continue
    card.copy_host(True, mem.addr + byte_off, src_mv[off : off + nb], nb)
    off += nb


def gather_d2h_ranks(
  cards: Sequence[Any],
  per_rank_slices: Sequence[Sequence[tuple[Any, int, int]]],
  dst_mvs: Sequence[memoryview],
) -> None:
  """Gather state slices from all TP ranks (threaded when TP > 1)."""
  if len(cards) == 1:
    gather_d2h(cards[0], per_rank_slices[0], dst_mvs[0])
    return
  with ThreadPoolExecutor(max_workers=len(cards)) as ex:
    futs = [ex.submit(gather_d2h, c, sl, mv) for c, sl, mv in zip(cards, per_rank_slices, dst_mvs)]
    for f in futs: f.result()


def scatter_h2d_ranks(
  cards: Sequence[Any],
  per_rank_slices: Sequence[Sequence[tuple[Any, int, int]]],
  src_mvs: Sequence[memoryview],
) -> None:
  """Scatter state slices back to all TP ranks (threaded when TP > 1)."""
  if len(cards) == 1:
    scatter_h2d(cards[0], per_rank_slices[0], src_mvs[0])
    return
  with ThreadPoolExecutor(max_workers=len(cards)) as ex:
    futs = [ex.submit(scatter_h2d, c, sl, mv) for c, sl, mv in zip(cards, per_rank_slices, src_mvs)]
    for f in futs: f.result()
