"""Small tinygrad programs through the whole path: tinygrad schedules them, then uir.from_tinygrad (the cut), tile.tile,
lower.lower. Each program is either expected to lower (and, single-kernel ones, to match tinygrad on CPU when run on
card 0) or expected to be refused with a NotImplementedError naming what's missing. A refusal that goes away, or a new
one, fails the test: update REFUSED as the backend grows.

  python -m unittest test.test_tinygrad"""
import os, sys, unittest
from types import SimpleNamespace
import numpy as np
sys.argv = sys.argv[:1]
from tinygrad import Tensor, dtypes as tdt   # noqa: E402
from tinygrad.uop.ops import Ops   # noqa: E402
from tinybh.compiler import lower, tile, uir   # noqa: E402
from tinybh.compiler.uir import Arg   # noqa: E402
from tinybh.layout import T   # noqa: E402

F32, BF16 = tdt.float32, tdt.bfloat16
# name: (program on input Tensors, input shapes and dtypes)
PROGRAMS = {
  "add":        (lambda a, b: a + b, [((20, 300), F32)] * 2),
  "mul_add":    (lambda a: a * 2.0 + 1.0, [((20, 300), F32)]),
  "relu":       (lambda a: a.relu(), [((20, 300), F32)]),
  "exp":        (lambda a: a.exp(), [((20, 300), F32)]),
  "cast_bf16":  (lambda a: a.float() + 1, [((20, 300), BF16)]),
  "to_bf16":    (lambda a: (a * 3).cast(BF16), [((20, 300), F32)]),
  "vec_add_1d": (lambda a, b: a + b, [((1000,), F32)] * 2),
  "3d_add":     (lambda a, b: a + b, [((4, 20, 300), F32)] * 2),
  "sum_all":    (lambda a: a.sum(), [((20, 300), F32)]),
  "bias_add":   (lambda a, b: a + b, [((20, 300), F32), ((300,), F32)]),
  "bias_bf16":  (lambda a, b: a + b.float(), [((20, 300), F32), ((300,), BF16)]),
  "rowscale":   (lambda a, s: a * s, [((20, 300), F32), ((20, 1), F32)]),
  "scalar_mul": (lambda a, s: a * s.reshape(1, 1), [((20, 300), F32), ((1,), F32)]),
  "sum_last":   (lambda a: a.sum(-1), [((20, 300), F32)]),
  "max_last":   (lambda a: a.max(-1), [((20, 300), F32)]),
  "max_neg":    (lambda a: a.max(-1), [((20, 300), F32)]),   # all negative (DATA): the pad columns (0) must not win
  "sum_exp":    (lambda a: a.exp().sum(-1), [((20, 300), F32)]),    # nor count (exp(0) = 1)
  "softmax_sum": (lambda a, m: (a - m).exp().sum(-1, keepdim=True), [((20, 300), F32), ((20, 1), F32)]),
  "mean_keep":  (lambda a: a.mean(-1, keepdim=True), [((20, 300), F32)]),
  "sum_first":  (lambda a: a.sum(0), [((20, 300), F32)]),
  "softmax":    (lambda a: a.softmax(-1), [((20, 300), F32)]),
  "rmsnorm":    (lambda a: a * (a.square().mean(-1, keepdim=True) + 1e-6).rsqrt(), [((20, 300), F32)]),
  "where":      (lambda a, b: (a > 0).where(b, 0.0), [((20, 300), F32)] * 2),
  "transpose":  (lambda a: a.T.contiguous(), [((20, 300), F32)]),
  "matmul":     (lambda a, b: a @ b, [((20, 64), F32), ((64, 48), F32)]),
}
# name: what refuses each of its kernels (a substring of the NotImplementedError), None for a kernel that lowers
REFUSED: dict[str, tuple[str | None, ...]] = {
  "sum_first": ("not on a tile boundary",),
  "transpose": ("a transposed operand",),
  "matmul":    ("contractions (matmul) aren't tiled yet",),
}
DATA = {"max_neg": lambda d: -np.abs(d) - 1}   # the inputs, from standard normal ones
# relative to the largest |value|; default 1e-5. A broadcast FP32 operand goes through SrcB as TF32 (10 mantissa bits).
TOL = {"to_bf16": 1e-2, "bias_add": 1e-3, "rowscale": 1e-3, "scalar_mul": 1e-3, "softmax_sum": 1e-3,
       "softmax": 2e-3, "rmsnorm": 2e-3}
NUM_CORES = 138

def inputs(name: str, seed: int = 0) -> tuple[list[np.ndarray], list[Tensor]]:
  rng = np.random.default_rng(seed)
  data = [DATA.get(name, lambda d: d)(rng.standard_normal(s)).astype(np.float32) for s, _ in PROGRAMS[name][1]]
  return data, [Tensor(d, device="CPU").cast(dt).contiguous().realize() for d, (_, dt) in zip(data, PROGRAMS[name][1])]

def args_for(k) -> list[Arg]:
  """A naive layout per argument from how this kernel sees it (tile.views): a matrix as [rows, cols], a row vector as
  [1, n] (T(1) when it's read and broadcast against a matrix), a column vector as [n, 1], a scalar as [1, 1] (T(1) when
  it's read), all else T(8)."""
  vs = tile.views(k)
  bcast = any(v.kind == "matrix" for v in vs.values())
  stored = {st.src[0].src[0].arg.slot for st in k.toposort() if st.op is Ops.STORE}
  out = []
  for p in sorted({u.arg.slot: u for u in k.toposort() if u.op is Ops.PARAM}.values(), key=lambda p: p.arg.slot):
    v, n = vs.get(p.arg.slot), p.src[0].arg if p.src and p.src[0].op is Ops.CONST else 1
    kind = v.kind if v is not None else "col"
    if kind in ("matrix", "transposed"): shape, lay = (v.rows, v.cols), T(8)
    elif kind == "row": shape, lay = (1, n), T(1) if bcast and p.arg.slot not in stored else T(8)
    elif kind == "scalar": shape, lay = (1, 1), T(1) if p.arg.slot not in stored else T(8)
    else: shape, lay = (n, 1), T(8)
    out.append(Arg(f"b{p.arg.slot}", p.arg.slot, lower.storage(p.dtype), shape, lay))
  return out

def kernels(name: str):
  fn, _ = PROGRAMS[name]
  _, ts = inputs(name)
  return uir.tinygrad_calls(fn(*ts)), ts

def lower_kernel(k):
  args = args_for(k)
  return args, lower.lower(tile.tile(k, NUM_CORES), args)

class TestCompile(unittest.TestCase):
  """Every kernel of every program lowers, or is refused for the reason REFUSED gives."""
  def test_programs(self):
    for name in PROGRAMS:
      with self.subTest(name):
        calls, _ = kernels(name)
        want = REFUSED.get(name, (None,) * len(calls))
        self.assertEqual(len(calls), len(want), f"{name}: {len(calls)} kernels")
        for i, ((k, _), why) in enumerate(zip(calls, want)):
          try:
            lower_kernel(k)
            got = None
          except NotImplementedError as e: got = str(e)
          if why is None: self.assertIsNone(got, f"{name} kernel {i} is refused")
          else: self.assertIn(why, got or "<lowers>", f"{name} kernel {i}")

@unittest.skipUnless(os.path.exists("/dev/tenstorrent/0"), "no card")
class TestCard(unittest.TestCase):
  """The programs that lower, on card 0 against tinygrad on CPU. A program of several kernels runs them in order on
  buffers shared by identity; each kernel's layout of a buffer (args_for) must agree with the one it was made with."""
  def run_program(self, name: str):
    import tinybh as bh
    from tinybh.compiler import Program
    from tinybh.device import launch
    fn, _ = PROGRAMS[name]
    data, ts = inputs(name)
    want = fn(*ts).float().numpy()
    src_of = {t.uop.buf_uop: d for t, d in zip(ts, data)}
    bufs: dict = {}   # buffer identity -> (its device array, shape, layout)
    for i, (k, call_args) in enumerate(uir.tinygrad_calls(fn(*ts))):
      args, (imgs, lay, cores, params) = lower_kernel(k)
      prog = Program(SimpleNamespace(name=f"{name}_{i}", grid=None, args=args), imgs, lay, cores, params)
      bound = {}
      for a, ca in zip(args, call_args):
        if (have := bufs.get(ca.buf_uop)) is None:
          d = src_of.get(ca.buf_uop)
          have = bufs[ca.buf_uop] = (bh.array(d.reshape(a.shape) if d is not None else np.full(a.shape, np.nan, np.float32), a.dtype,
                                              layout=a.layout), a.shape, a.layout)
        self.assertEqual(have[1:], (a.shape, a.layout), f"{name} kernel {i}: {a.name} laid out differently than before")
        bound[a.name] = have[0]
      launch(prog, bound).wait()
      out = bound[args[next(st.src[0].src[0].arg.slot for st in k.toposort() if st.op is Ops.STORE)].name]
    got = out.numpy().reshape(want.shape)
    err = np.abs(got - want).max() / max(1e-6, np.abs(want).max())
    self.assertLess(err, TOL.get(name, 1e-5), f"{name}: got {got.ravel()[:4]} want {want.ravel()[:4]}")

  def test_programs(self):
    for name in PROGRAMS:
      if any(REFUSED.get(name, ())): continue
      with self.subTest(name): self.run_program(name)

if __name__ == "__main__": unittest.main()
