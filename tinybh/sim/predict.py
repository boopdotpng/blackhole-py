"""Offline GNN cycle predictor (`Predictor`, `EnsemblePredictor`, `predict_cycles`)."""
from __future__ import annotations
import struct
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any
import numpy as np
from ..compiler import _version
from .graph import EDGE_DIM, GLOBAL_DIM, NODE_DIM, NUM_COMM_KINDS, NUM_RELS, encode

MAGIC, DIR_RELS = b"BHGRAPH7", 2 * NUM_RELS
DEFAULT_WEIGHTS = Path(__file__).with_name("data") / "p150_bhgraph7.bin"
DEFAULT_ENSEMBLE = tuple(Path(__file__).with_name("data") / n for n in ("p150_bhgraph7.bin", "p150_bhgraph7_s2.bin", "p150_bhgraph7_s3.bin"))

def _silu(x): return x / (1.0 + np.exp(-x))
def _softplus(x): return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))

def _expected_params(h: int, d: int, r: int) -> int:
  dm = DIR_RELS * r
  return ((NODE_DIM + GLOBAL_DIM) * h + 2 * h + d * (h * dm + dm + DIR_RELS * EDGE_DIM + (h + dm) * h + 2 * h) +
          h * (h // 2) + (h // 2) + (h // 2) * 8 + 8 + (2 * h + GLOBAL_DIM + 8) * h + 2 * h + 1 + GLOBAL_DIM * 32 + 65)

class Predictor:
  """Single-model GNN cycle predictor for P150 Blackhole kernels."""
  def __init__(self, weights: str | Path, _library: Any = None):
    raw = Path(weights).read_bytes()
    if len(raw) < 28: raise ValueError("truncated P150 graph model")
    tag, ndim, gdim, h, d, rdim = struct.unpack_from("<8sIIIII", raw)
    size = _expected_params(h, d, rdim)
    if tag != MAGIC or ndim != NODE_DIM or gdim != GLOBAL_DIM or not 1 <= h <= 512 or not 1 <= d <= 12 or len(raw) != 28 + 4 * size:
      raise ValueError(f"invalid P150 graph model (tag={tag!r}, ndim={ndim}, gdim={gdim}, len={len(raw)} vs {28 + 4 * size})")
    self.hidden, self.depth, self.rel_dim, self.weights = h, d, rdim, np.frombuffer(raw, dtype="<f4", offset=28)
    self.model = sha256(_version() + raw + Path(__file__).with_name("graph.py").read_bytes()).hexdigest()[:16]

  def _run(self, encoded) -> float:
    x, roles, wts, edges, efeats, glob = encoded
    h_dim, r_dim, dm, n = self.hidden, self.rel_dim, DIR_RELS * self.rel_dim, len(x)
    w, off = self.weights, 0
    def take(k: int):
      nonlocal off
      out = w[off:off + k]; off += k
      return out
    def lin(inp: np.ndarray, out_d: int) -> np.ndarray:
      return inp @ take(out_d * inp.shape[1]).reshape(out_d, inp.shape[1]).T + take(out_d)
    def rms_silu(inp: np.ndarray) -> np.ndarray:
      return _silu(inp * (1.0 / np.sqrt(np.mean(inp * inp, axis=1, keepdims=True) + 1e-5)) * take(h_dim))
    h = rms_silu(lin(np.concatenate([x, np.broadcast_to(glob, (n, GLOBAL_DIM))], axis=1), h_dim))
    for _ in range(self.depth):
      ew = take(DIR_RELS * EDGE_DIM).reshape(DIR_RELS, EDGE_DIM)
      msg = lin(h, dm).reshape(n, DIR_RELS, r_dim)
      agg, deg = np.zeros((n, DIR_RELS, r_dim), np.float32), np.zeros((n, DIR_RELS), np.float32)
      if len(edges):
        dst, rel, src = edges[:, 0], edges[:, 1], edges[:, 2]
        for d, (u, v) in enumerate(((src, dst), (dst, src))):
          r = rel + d * NUM_RELS
          g = (1.0 + ew[r, 0] * efeats[:, 0] + ew[r, 1] * efeats[:, 1])[:, None]
          np.add.at(agg, (v, r), g * msg[u, r])
          np.add.at(deg, (v, r), 1.0)
      inv_d = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)[:, :, None]
      h = h + rms_silu(lin(np.concatenate([h, (agg * inv_d).reshape(n, dm)], axis=1), h_dim))
    z = lin(_silu(lin(h, h_dim // 2)), 8)
    wl, pl, p0, p1 = wts[:, 0], wts[:, 2], wts[:, 3], wts[:, 4]
    eng = np.zeros(8, np.float32)
    vr = (roles >= 0) & (roles < 5)
    np.add.at(eng, roles[vr], (pl * np.exp(3.5 * np.tanh(z[:, 0] * 0.35)) + _softplus(z[:, 4]) * np.exp(3.0 * np.tanh(z[:, 5] * 0.25)) * wl)[vr])
    cm = x[:, :NUM_COMM_KINDS].sum(axis=1) > 0.5
    an = _softplus(z[:, 6]) * wl
    eng[5] = np.sum((p0 * np.exp(3.5 * np.tanh(z[:, 1] * 0.35)) + np.where(p0 >= p1, an, 0.0))[cm])
    eng[6] = np.sum((p1 * np.exp(3.5 * np.tanh(z[:, 2] * 0.35)) + np.where(p0 >= p1, 0.0, an))[cm])
    eng[7] = np.sum(_softplus(z[:, 3]) * np.exp(4.0 * np.tanh(z[:, 7] * 0.25)) * wl)
    m_base = float(eng[:7].max() + eng[7] + 1e-3)
    g_in = np.concatenate([h.mean(0), h.max(0), glob, eng / (float(eng.sum()) + 1e-3)])[None, :]
    delta = float(lin(_silu(lin(g_in, h_dim)), 1)[0, 0])
    l_raw = float(lin(_silu(lin(glob[None, :], 32)), 1)[0, 0])
    return float(max(1.0, 2000.0 * float(_softplus(l_raw)) + m_base * float(np.exp(1.5 * np.tanh(delta)))))

  def cycles(self, p, *, params: dict[str, int] | None = None) -> float:
    """Predict P150 device cycles for a placed `KernelProgram` `p` (with optional launch `params`)."""
    return self._run(encode(p, params=params))

class EnsemblePredictor:
  """Geometric-mean ensemble of GNN cycle predictors for P150 Blackhole kernels."""
  def __init__(self, weights_list: list[str | Path] | tuple[str | Path, ...], _library: Any = None):
    self.models = [Predictor(w) for w in weights_list]
    self.model = sha256("".join(m.model for m in self.models).encode()).hexdigest()[:16]
  def cycles(self, p, *, params: dict[str, int] | None = None) -> float:
    """Predict P150 device cycles as the geometric mean across the ensemble."""
    enc = encode(p, params=params)
    return float(np.exp(np.mean(np.log(np.maximum([m._run(enc) for m in self.models], 1.0)))))

@lru_cache(maxsize=1)
def default_predictor() -> Predictor | EnsemblePredictor:
  """Return the cached default P150 GNN predictor (or ensemble if all ensemble weights are present)."""
  return EnsemblePredictor(DEFAULT_ENSEMBLE) if all(w.exists() for w in DEFAULT_ENSEMBLE) else Predictor(DEFAULT_WEIGHTS)

def predict_cycles(p: Any, *, params: dict[str, int] | None = None) -> float:
  """Predict P150 Blackhole device cycles offline for a placed `KernelProgram`."""
  return default_predictor().cycles(p, params=params)
