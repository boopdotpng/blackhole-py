"""Offline GNN cycle predictor (`Predictor`, `EnsemblePredictor`, `predict_cycles`) backed by `libpredict.so`."""
from __future__ import annotations
import ctypes, struct, subprocess
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..compiler import _version
from .graph import EDGE_DIM, GLOBAL_DIM, NODE_DIM, NUM_RELS, encode

MAGIC, DIR_RELS = b"BHGRAPH6", 2 * NUM_RELS
DEFAULT_WEIGHTS = Path(__file__).with_name("data") / "p150_bhgraph6.bin"
DEFAULT_ENSEMBLE = tuple(Path(__file__).with_name("data") / n for n in ("p150_bhgraph6.bin", "p150_bhgraph6_s2.bin", "p150_bhgraph6_s3.bin"))

def _expected_params(h: int, d: int, r: int) -> int:
  dm = DIR_RELS * r
  return ((NODE_DIM + GLOBAL_DIM) * h + 2 * h + d * (h * dm + dm + DIR_RELS * EDGE_DIM + (h + dm) * h + 2 * h) +
          h * (h // 2) + (h // 2) + (h // 2) * 8 + 8 + (2 * h + GLOBAL_DIM + 8) * h + 2 * h + 1 + GLOBAL_DIM * 32 + 65)

def build_library(out: Path | None = None) -> Path:
  """Compile (or reuse) the C++ GNN inference shared library `libpredict.so`."""
  src = Path(__file__).with_name("predict.cpp")
  lib = Path(out) if out is not None else src.with_name("libpredict.so")
  if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
    subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-funroll-loops", "-shared", "-fPIC", str(src), "-o", str(lib)], check=True)
  return lib

class Predictor:
  """Single-model GNN cycle predictor for P150 Blackhole kernels."""
  def __init__(self, weights: str | Path, library: str | Path | None = None):
    raw = Path(weights).read_bytes()
    if len(raw) < 28: raise ValueError("truncated P150 graph model")
    tag, ndim, gdim, h, d, rdim = struct.unpack_from("<8sIIIII", raw)
    size = _expected_params(h, d, rdim)
    if tag != MAGIC or ndim != NODE_DIM or gdim != GLOBAL_DIM or not 1 <= h <= 512 or not 1 <= d <= 12 or len(raw) != 28 + 4 * size:
      raise ValueError(f"invalid P150 graph model (tag={tag!r}, ndim={ndim}, gdim={gdim}, len={len(raw)} vs {28 + 4 * size})")
    self.hidden, self.depth, self.rel_dim, self.weights = h, d, rdim, np.frombuffer(raw, dtype="<f4", offset=28)
    self.model = sha256(_version() + raw + Path(__file__).with_name("graph.py").read_bytes()).hexdigest()[:16]
    self._fn = ctypes.CDLL(str(build_library() if library is None else Path(library).resolve())).predict
    nd, c = np.ctypeslib.ndpointer, ctypes.c_int
    self._fn.argtypes = [nd(np.float32, 1, flags="C"), c, c, c, c, nd(np.float32, 2, flags="C"), nd(np.int32, 1, flags="C"),
                         nd(np.float32, 2, flags="C"), c, nd(np.int32, 2, flags="C"), nd(np.float32, 2, flags="C"), nd(np.float32, 1, flags="C")]
    self._fn.restype = ctypes.c_float
  def _run(self, encoded) -> float:
    nodes, roles, weights, edges, efeats, glob = encoded
    return float(self._fn(self.weights, self.hidden, self.depth, self.rel_dim, len(nodes), nodes, roles, weights, len(edges), edges, efeats, glob))
  def cycles(self, p, *, params: dict[str, int] | None = None) -> float:
    """Predict P150 device cycles for a placed `KernelProgram` `p` (with optional launch `params`)."""
    return self._run(encode(p, params=params))

class EnsemblePredictor:
  """Geometric-mean ensemble of GNN cycle predictors for P150 Blackhole kernels."""
  def __init__(self, weights_list: list[str | Path] | tuple[str | Path, ...], library: str | Path | None = None):
    lib = build_library() if library is None else Path(library).resolve()
    self.models = [Predictor(w, lib) for w in weights_list]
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
  """Predict P150 Blackhole device cycles offline for a placed `KernelProgram`.

  Uses the default GNN ensemble (typically within 1-2% average error on P150 without touching hardware).
  Most users call `kernel.cycles(*specs, params=...)` or `queue.cycles(params=...)` directly.

  Args:
    p: Placed Stage-3 (`place`) or later `KernelProgram`.
    params: Optional mapping of launch scalar `g.param(...)` names to representative integer values.

  Returns:
    Predicted device cycle count (`float`).

  ```python exec="true" source="above" result="python"
  import tinybh as bh
  from tinybh import dtypes

  @bh.kernel
  def scale(g, x):
    out = g.dram(x)
    for i in g.shard(x.shape[0]):
      out[i] = x[i].read() * 2.0
    return out

  cyc = scale.cycles(bh.Buffer((140, 16, 16), dtypes.bf16))
  print(f"predicted cycles: {cyc:.0f}")
  ```
  """
  return default_predictor().cycles(p, params=params)
