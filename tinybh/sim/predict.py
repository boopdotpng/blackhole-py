from __future__ import annotations

import ctypes
import struct
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..compiler import _version
from .graph import EDGE_DIM, GLOBAL_DIM, NODE_DIM, NUM_RELS, encode

MAGIC = b"BHGRAPH5"
DIR_RELS = 2 * NUM_RELS


def _expected_params(hidden: int, depth: int, rel_dim: int) -> int:
  dm = DIR_RELS * rel_dim
  total = (NODE_DIM + GLOBAL_DIM) * hidden + 2 * hidden
  total += depth * (hidden * dm + dm + DIR_RELS * EDGE_DIM + (hidden + dm) * hidden + 2 * hidden)
  total += hidden * (hidden // 2) + (hidden // 2) + (hidden // 2) * 8 + 8
  total += (2 * hidden + GLOBAL_DIM + 8) * hidden + 2 * hidden + 1
  total += GLOBAL_DIM * 32 + 32 + 32 + 1
  return total


def build_library(out: Path | None = None) -> Path:
  src = Path(__file__).with_name("predict.cpp")
  lib = Path(out) if out is not None else src.with_name("libpredict.so")
  if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
    subprocess.run(
      ["g++", "-O3", "-march=native", "-ffast-math", "-funroll-loops", "-shared", "-fPIC", str(src), "-o", str(lib)],
      check=True,
    )
  return lib


@dataclass(frozen=True)
class Trial:
  workload: str
  candidate: str
  model: str
  cycles: float
  measured_cycles: int | None = None

  def relative_to(self, baseline: Trial) -> float:
    if (self.model, self.workload) != (baseline.model, baseline.workload):
      raise ValueError("different model, compiler or workload")
    return self.cycles / baseline.cycles


class Predictor:
  def __init__(self, weights: str | Path, library: str | Path | None = None):
    raw = Path(weights).read_bytes()
    if len(raw) < 28:
      raise ValueError("truncated P150 graph model")
    tag, ndim, gdim, h, d, rdim = struct.unpack_from("<8sIIIII", raw)
    size = _expected_params(h, d, rdim)
    if tag != MAGIC or ndim != NODE_DIM or gdim != GLOBAL_DIM or not 1 <= h <= 512 or not 1 <= d <= 12 or len(raw) != 28 + 4 * size:
      raise ValueError(f"invalid P150 graph model (tag={tag!r}, ndim={ndim}, gdim={gdim}, len={len(raw)} vs {28 + 4 * size})")
    self.hidden, self.depth, self.rel_dim = h, d, rdim
    self.weights = np.frombuffer(raw, dtype="<f4", offset=28)
    self.model = sha256(_version() + raw + Path(__file__).with_name("graph.py").read_bytes()).hexdigest()[:16]
    lib_path = build_library() if library is None else Path(library).resolve()
    self._fn = ctypes.CDLL(str(lib_path)).predict
    nd = np.ctypeslib.ndpointer
    self._fn.argtypes = [
      nd(np.float32, 1, flags="C"),
      ctypes.c_int,
      ctypes.c_int,
      ctypes.c_int,
      ctypes.c_int,
      nd(np.float32, 2, flags="C"),
      nd(np.int32, 1, flags="C"),
      nd(np.float32, 2, flags="C"),
      ctypes.c_int,
      nd(np.int32, 2, flags="C"),
      nd(np.float32, 2, flags="C"),
      nd(np.float32, 1, flags="C"),
    ]
    self._fn.restype = ctypes.c_float

  def cycles(self, p, *, params: dict[str, int] | None = None) -> float:
    nodes, roles, weights, edges, efeats, glob = encode(p, params=params)
    return float(
      self._fn(
        self.weights,
        self.hidden,
        self.depth,
        self.rel_dim,
        len(nodes),
        nodes,
        roles,
        weights,
        len(edges),
        edges,
        efeats,
        glob,
      )
    )

  def trial(self, p, workload: str, candidate: str, measured_cycles: int | None = None) -> Trial:
    return Trial(workload, candidate, self.model, self.cycles(p), measured_cycles)


DEFAULT_WEIGHTS = Path(__file__).with_name("data") / "p150_bhgraph5.bin"
DEFAULT_ENSEMBLE = tuple(
  Path(__file__).with_name("data") / name
  for name in ("p150_bhgraph5.bin", "p150_bhgraph5_s2.bin", "p150_bhgraph5_s3.bin")
)


class EnsemblePredictor:
  def __init__(self, weights_list: list[str | Path] | tuple[str | Path, ...], library: str | Path | None = None):
    lib = build_library() if library is None else Path(library).resolve()
    self.models = [Predictor(w, lib) for w in weights_list]
    self.model = sha256("".join(m.model for m in self.models).encode()).hexdigest()[:16]

  def cycles(self, p, *, params: dict[str, int] | None = None) -> float:
    nodes, roles, weights, edges, efeats, glob = encode(p, params=params)
    vals = [
      float(m._fn(m.weights, m.hidden, m.depth, m.rel_dim, len(nodes), nodes, roles, weights, len(edges), edges, efeats, glob))
      for m in self.models
    ]
    return float(np.exp(np.mean(np.log(np.maximum(vals, 1.0)))))


@lru_cache(maxsize=1)
def default_predictor() -> Predictor | EnsemblePredictor:
  if all(w.exists() for w in DEFAULT_ENSEMBLE):
    return EnsemblePredictor(DEFAULT_ENSEMBLE)
  return Predictor(DEFAULT_WEIGHTS)


def predict_cycles(p, *, params: dict[str, int] | None = None) -> float:
  return default_predictor().cycles(p, params=params)

