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
from tinybh.compiler import lower, place, tile, uir   # noqa: E402
from tinybh.layout import T   # noqa: E402

F32, BF16, I32 = tdt.float32, tdt.bfloat16, tdt.int32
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
  "max_edge":   (lambda a: a.max(-1), [((20, 17), F32)]),   # every row's max in its one-column edge tile: exact, not via SrcB
  "softmax_sum": (lambda a, m: (a - m).exp().sum(-1, keepdim=True), [((20, 300), F32), ((20, 1), F32)]),
  "mean_keep":  (lambda a: a.mean(-1, keepdim=True), [((20, 300), F32)]),
  "sum_first":  (lambda a: a.sum(0), [((20, 300), F32)]),
  "softmax":    (lambda a: a.softmax(-1), [((20, 300), F32)]),
  "rmsnorm":    (lambda a: a * (a.square().mean(-1, keepdim=True) + 1e-6).rsqrt(), [((20, 300), F32)]),
  "where":      (lambda a, b: (a > 0).where(b, 0.0), [((20, 300), F32)] * 2),
  "cat":        (lambda a, b: (a * 2).cat(b + 1, dim=-1), [((20, 64), F32), ((20, 32), F32)]),   # a select per tile
  "rope":       (lambda x, c, s: (x[..., :32] * c - x[..., 32:] * s).cat(x[..., :32] * s + x[..., 32:] * c, dim=-1),
                 [((8, 4, 64), F32), ((8, 1, 32), F32), ((8, 1, 32), F32)]),
  "rope_bf16":  (lambda x, c, s: (x[..., :32] * c - x[..., 32:] * s).cat(x[..., :32] * s + x[..., 32:] * c, dim=-1).cast(BF16),
                 [((8, 4, 64), F32), ((8, 1, 32), F32), ((8, 1, 32), F32)]),
  "mask":       (lambda a, b: (a > 0).contiguous().where(b, -1.0), [((20, 300), F32)] * 2),   # a bool buffer between kernels
  "ones_bool":  (lambda a: Tensor.ones(*a.shape, dtype=tdt.bool, device="CPU").contiguous(), [((20, 300), F32)]),   # prefill's mask fill
  "row_write":  (lambda c, x: (c[5:6].assign(x * 2), c)[1], [((20, 64), F32), ((1, 64), F32)]),   # a KV-cache row
  "row_bf16":   (lambda c, x: (c[13:14].assign((x * 2).cast(BF16)), c)[1], [((20, 64), BF16), ((1, 64), F32)]),
  "gather":     (lambda t, i: t[i], [((100, 64), F32), ((6,), I32)]),    # an embedding lookup (llama's tok[tokens])
  "gather_bf16": (lambda t, i: t[i].float(), [((100, 64), BF16), ((6,), I32)]),
  "transpose":  (lambda a: a.T.contiguous(), [((20, 300), F32)]),
  "matmul":     (lambda a, b: a @ b, [((20, 64), F32), ((64, 48), F32)]),
  "matmul_bf16": (lambda a, b: a @ b, [((24, 128), BF16), ((128, 48), BF16)]),
  "linear":     (lambda a, w: a @ w.T, [((20, 64), BF16), ((48, 64), BF16)]),   # w [N, K]: transposed into SrcA
  "matvec":     (lambda a, b: a @ b, [((1, 128), BF16), ((128, 48), BF16)]),    # decode: one row
  "vecmat_1d":  (lambda a, b: a @ b, [((128,), BF16), ((128, 40), BF16)]),
  "ragged_k":   (lambda a, b: a @ b, [((20, 100), BF16), ((100, 40), BF16)]),   # K's last tile part pad
  "bmm":        (lambda a, b: a @ b, [((4, 8, 32), BF16), ((4, 32, 24), BF16)]),
  "gqa":        (lambda q, k: q @ k.repeat_interleave(4, dim=0), [((8, 1, 32), F32), ((2, 32, 17), BF16)]),   # decode q·Kᵀ: heads h use h // 4
  "matmul_epi": (lambda a, b, r: (a @ b).float().silu() + r, [((16, 64), BF16), ((64, 32), BF16), ((16, 32), F32)]),   # epilogue in Dst
}
# name: what refuses each of its kernels (a substring of the NotImplementedError), None for a kernel that lowers
REFUSED: dict[str, tuple[str | None, ...]] = {
  "transpose": ("a transposed operand",),
}
IDS = lambda d: np.array([3, 97, 0, -1, 50, 150], np.float32)   # noqa: E731  (-1 wraps to 99; 150 is out of range: zeros)
DATA = {"max_neg": lambda d: -np.abs(d) - 1,   # the inputs, from standard normal ones; a tuple: one function per input
        "gather": (None, IDS), "gather_bf16": (None, IDS), "max_edge": lambda d: d + 10 * (np.arange(d.shape[-1]) == d.shape[-1] - 1)}
# inputs given a layout (their own shape, in T(rows) tiles) rather than placed, as weights and caches are: the row
# writes then store into a 20-row buffer, the gathers read rows of a table in T(16) tiles like llama's tok
GIVEN = {"row_write": {0: 8}, "row_bf16": {0: 8}, "gather": {0: 16}, "gather_bf16": {0: 16}}   # input -> tile rows
# relative to the largest |value|; default 1e-5. A broadcast FP32 operand goes through SrcB as TF32 (10 mantissa bits).
# a matmul: 16-bit operands at HiFi2 (SrcB keeps 7 of bf16's 8 mantissa bits), fp32 ones at HiFi4 as TF32; each lane sums
# its products in fixed point (10 fractional bits). bf16 outputs round to ~4e-3 on their own; HiFi2's truncated activations add up to as much
# again (matvec: 1.1e-2 at HiFi2, 5.3e-3 at HiFi3 / HiFi4)
MM_TOL = {"matmul": 2e-3, "matmul_bf16": 1e-2, "linear": 1e-2, "matvec": 2e-2, "vecmat_1d": 1e-2, "ragged_k": 1e-2, "bmm": 1e-2,
          "gqa": 2e-3, "matmul_epi": 1e-2}
TOL = {**MM_TOL, "to_bf16": 1e-2, "rope_bf16": 1e-2, "row_bf16": 1e-2, "bias_add": 1e-3, "rowscale": 1e-3, "scalar_mul": 1e-3, "softmax_sum": 1e-3,
       "softmax": 2e-3, "rmsnorm": 2e-3}
NUM_CORES = 138

def inputs(name: str, seed: int = 0) -> tuple[list[np.ndarray], list[Tensor]]:
  rng = np.random.default_rng(seed)
  fns = DATA.get(name, lambda d: d)
  fns = fns if isinstance(fns, tuple) else (fns,) * len(PROGRAMS[name][1])
  data = [(f or (lambda d: d))(rng.standard_normal(s)).astype(np.float32) for f, (s, _) in zip(fns, PROGRAMS[name][1])]
  return data, [Tensor(d, device="CPU").cast(dt).contiguous().realize() for d, (_, dt) in zip(data, PROGRAMS[name][1])]

def kernels(name: str):
  fn, _ = PROGRAMS[name]
  _, ts = inputs(name)
  return uir.tinygrad_calls(fn(*ts).contiguous()), ts

def placed(name: str, calls, ts) -> place.Placement:
  return place.assign(calls, {ts[i].uop.buf_uop: place.place_of(PROGRAMS[name][1][i][0], T(r)) for i, r in GIVEN.get(name, {}).items()})

def lower_kernel(k, call_args, pl: place.Placement):
  """A kernel of a schedule placed by place.assign: its arguments in their layouts, and the lowered program."""
  args = place.kernel_args(k, call_args, pl)
  return args, lower.lower(tile.tile(k, NUM_CORES, place.out_pitch(k, call_args, pl)), args)

class TestCompile(unittest.TestCase):
  """Every kernel of every program lowers, or is refused for the reason REFUSED gives."""
  def test_programs(self):
    for name in PROGRAMS:
      with self.subTest(name):
        calls, ts = kernels(name)
        want = REFUSED.get(name, (None,) * len(calls))
        self.assertEqual(len(calls), len(want), f"{name}: {len(calls)} kernels")
        pl = placed(name, calls, ts)
        for i, ((k, ca), why) in enumerate(zip(calls, want)):
          try:
            lower_kernel(k, ca, pl)
            got = None
          except NotImplementedError as e: got = str(e)
          if why is None: self.assertIsNone(got, f"{name} kernel {i} is refused")
          else: self.assertIn(why, got or "<lowers>", f"{name} kernel {i}")

@unittest.skipUnless(os.path.exists("/dev/tenstorrent/0"), "no card")
class TestCard(unittest.TestCase):
  """The programs that lower, on card 0 against tinygrad on CPU. A program of several kernels runs them in order on
  buffers shared by identity, in the layouts place.assign chose for the whole program."""
  def run_program(self, name: str):
    import tinybh as bh
    from tinybh.compiler import Program
    from tinybh.device import launch
    fn, _ = PROGRAMS[name]
    data, ts = inputs(name)
    want = fn(*ts).float().numpy()
    src_of = {t.uop.buf_uop: d for t, d in zip(ts, data)}
    bufs: dict = {}   # buffer identity -> (its device array, shape, layout)
    calls = uir.tinygrad_calls(fn(*ts).contiguous())   # the result as its consumer would see it, not a view
    pl = placed(name, calls, ts)
    for i, (k, call_args) in enumerate(calls):
      args, (imgs, lay, cores, params) = lower_kernel(k, call_args, pl)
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

LINEAR_REFUSED = {"transpose": "a transposed operand"}

@unittest.skipUnless(os.path.exists("/dev/tenstorrent/0"), "no card")
class TestCardLinear(unittest.TestCase):
  """Every program with every buffer linear (row-major, unpadded: how tinygrad's TT device stores buffers), on card 0
  against tinygrad on CPU: the data movers tile each block row by row."""
  def run_program(self, name: str):
    from tinybh.compiler import Program
    from tinybh.device import launch, raw_array
    from tinybh.layout import LINEAR
    fn, _ = PROGRAMS[name]
    _, ts = inputs(name)
    want = fn(*ts).float().numpy()
    src_of = {t.uop.buf_uop: t.numpy() for t in ts}
    bufs: dict = {}
    for i, (k, call_args) in enumerate(uir.tinygrad_calls(fn(*ts).contiguous())):
      params = sorted({u.arg.slot: u for u in k.toposort() if u.op is Ops.PARAM}.values(), key=lambda p: p.arg.slot)
      args = [uir.Arg(f"b{p.arg.slot}", p.arg.slot, lower.storage(p.dtype), (p.src[0].arg if p.src else 1,), LINEAR) for p in params]
      imgs, lay, cores, prm = lower.lower(tile.tile(k, NUM_CORES), args)
      prog = Program(SimpleNamespace(name=f"{name}_{i}", grid=None, args=args), imgs, lay, cores, prm)
      bound = {}
      for a, ca in zip(args, call_args):
        if ca.buf_uop not in bufs:
          d = src_of.get(ca.buf_uop)
          bufs[ca.buf_uop] = raw_array(d.ravel() if d is not None else np.full(a.shape, np.nan, np.float32), a.dtype)
        bound[a.name] = bufs[ca.buf_uop]
      launch(prog, bound).wait()
      out = bound[args[next(st.src[0].src[0].arg.slot for st in k.toposort() if st.op is Ops.STORE)].name]
    got = out.numpy().astype(np.float32).reshape(want.shape)
    err = np.abs(got - want).max() / max(1e-6, np.abs(want).max())
    self.assertLess(err, TOL.get(name, 1e-5), f"{name}: got {got.ravel()[:4]} want {want.ravel()[:4]}")

  def test_programs(self):
    for name in PROGRAMS:
      with self.subTest(name):
        if name in LINEAR_REFUSED:
          with self.assertRaisesRegex(NotImplementedError, LINEAR_REFUSED[name]): self.run_program(name)
        else: self.run_program(name)

if __name__ == "__main__": unittest.main()
