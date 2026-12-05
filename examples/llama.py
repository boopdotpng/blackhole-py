"""The first target for the TT backend: one plain llama3 step in tinygrad Tensor ops (Llama-3.2-1B dims, one layer, since
layers repeat), and the kernels tinygrad schedules for it, cut where the backend takes them (uir.from_tinygrad).
No card and no weights: the tensors are empty, only the graph matters.

  python examples/llama.py            decode (1 token at position 16) and prefill (8 tokens at 0): one line per kernel
  python examples/llama.py decode -v  ... and each kernel's UIR
  python examples/llama.py --layouts   ... and the layout place.assign gives each buffer, with the row pitch each
                                       kernel's access asks for and the ones that don't fit
  python examples/llama.py --lower     ... and whether each kernel lowers (no card), or what refuses it
  python examples/llama.py --card      ... and each kernel that lowers run on card 0 against tinygrad on the CPU (--tok:
                                       also the ones reading the 525 MB token table)
  python examples/llama.py --tile      ... and each elementwise / reduction kernel tiled for TT (tile.tile), run on the
                                       CPU against the untiled kernel"""
import sys
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import Ops, UOp
from tinygrad.uop.uir import render_uir
from tinybh.compiler import place, tile, uir
from tinybh.layout import T

DIM, HIDDEN, HEADS, KV_HEADS, VOCAB, HEAD_DIM, MAX_CTX = 2048, 8192, 32, 8, 128256, 64, 1024

def empty(*shape, dt=dtypes.bfloat16) -> Tensor: return Tensor.empty(*shape, dtype=dt, device="CPU")
W = dict(tok=empty(VOCAB, DIM), attn_norm=empty(DIM), wq=empty(DIM, HEADS * HEAD_DIM), wk=empty(DIM, KV_HEADS * HEAD_DIM),
         wv=empty(DIM, KV_HEADS * HEAD_DIM), wo=empty(HEADS * HEAD_DIM, DIM), ffn_norm=empty(DIM), w1=empty(DIM, HIDDEN),
         w3=empty(DIM, HIDDEN), w2=empty(HIDDEN, DIM), norm=empty(DIM))

def rms(x: Tensor, g: Tensor) -> Tensor: return x * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * g.float()
def rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:   # x [T, heads, HEAD_DIM], half-split
  a, b = x[..., :HEAD_DIM // 2], x[..., HEAD_DIM // 2:]
  return (a * cos - b * sin).cat(a * sin + b * cos, dim=-1)

def step(tokens: Tensor, start: int, T: int, kc: Tensor, vc: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
  """Logits [T, VOCAB] for T tokens at positions start.., writing their keys and values into the caches."""
  x = W["tok"][tokens].float()                                                             # [T, DIM]
  h = rms(x, W["attn_norm"]).cast(dtypes.bfloat16)
  q = (h @ W["wq"]).float().reshape(T, HEADS, HEAD_DIM)
  k = (h @ W["wk"]).float().reshape(T, KV_HEADS, HEAD_DIM)
  v = (h @ W["wv"]).reshape(T, KV_HEADS, HEAD_DIM)
  c, s = cos[start:start + T].reshape(T, 1, HEAD_DIM // 2), sin[start:start + T].reshape(T, 1, HEAD_DIM // 2)
  q, k = rope(q, c, s), rope(k, c, s).cast(dtypes.bfloat16)
  kc[start:start + T].assign(k)
  vc[start:start + T].assign(v)
  K = kc[:start + T].repeat_interleave(HEADS // KV_HEADS, dim=1)                          # grouped-query attention
  V = vc[:start + T].repeat_interleave(HEADS // KV_HEADS, dim=1)
  att = q.permute(1, 0, 2) @ K.float().permute(1, 2, 0) / HEAD_DIM ** 0.5                 # [HEADS, T, S]
  if T > 1: att = att + Tensor.ones(T, start + T, dtype=dtypes.bool, device="CPU").tril(start).where(0, float("-inf"))
  o = att.softmax(-1) @ V.float().permute(1, 0, 2)                                         # [HEADS, T, HEAD_DIM]
  x = x + (o.permute(1, 0, 2).reshape(T, HEADS * HEAD_DIM).cast(dtypes.bfloat16) @ W["wo"]).float()
  h = rms(x, W["ffn_norm"]).cast(dtypes.bfloat16)
  x = x + ((h @ W["w1"]).float().silu() * (h @ W["w3"]).float()).cast(dtypes.bfloat16).matmul(W["w2"]).float()
  return (rms(x, W["norm"]).cast(dtypes.bfloat16) @ W["tok"].T).float()

def calls(mode: str) -> list[tuple[UOp, tuple[UOp, ...]]]:
  T, start = (1, 16) if mode == "decode" else (8, 0)
  angles = empty(MAX_CTX, HEAD_DIM // 2, dt=dtypes.float32)
  out = step(empty(T, dt=dtypes.int32), start, T, empty(MAX_CTX, KV_HEADS, HEAD_DIM), empty(MAX_CTX, KV_HEADS, HEAD_DIM), angles, angles)
  return uir.tinygrad_calls(out)

def kernels(mode: str) -> list[UOp]: return [k for k, _ in calls(mode)]

def placement(mode: str) -> tuple[list, place.Placement, dict[UOp, str]]:
  """The schedule, place.assign's layouts for it (the weights given: T(16), their own shape) and a name per buffer."""
  cs = calls(mode)
  names = {t.uop.buf_uop: w for w, t in W.items()}
  for _, args in cs:
    for a in args: names.setdefault(a.buf_uop, f"t{len(names) - len(W)}")
  given = {t.uop.buf_uop: place.place_of(t.shape, T(16)) for t in W.values()}
  return cs, place.assign(cs, given), names

def layout_report(mode: str) -> list[str]:
  """Each buffer's layout, then each kernel's accesses: the row pitch each asks for and whether its index fits the
  chosen one (every variable inside a row, or stepping whole rows)."""
  cs, pl, names = placement(mode)
  lines = ["  buffers:"]
  for b, nm in names.items():
    if b in pl.places: lines.append(f"    {nm:10s} {pl.places[b]!r:22s} {'given' if b in pl.given else ''}")
  lines.append("  accesses (P asked -> fits the chosen layout):")
  for i, (k, args) in enumerate(cs):
    parts = []
    for acc in place.accesses(k, place.out_pitch(k, args, pl)):
      b = args[acc.slot].buf_uop
      ok = "" if place.fits(acc.strides, pl.places[b].pitch) else " MISFIT"
      parts.append(f"{names[b]}{'=' if acc.store else ''}{acc.role}:{acc.pitch}{ok}")
    lines.append(f"    {i:2d} " + "  ".join(dict.fromkeys(parts)))
  return lines

def lower_report(mode: str, num_cores: int = 138) -> list[str]:
  """Each kernel placed, tiled and lowered (no card): ok, or what refuses it."""
  from tinybh.compiler import lower
  cs, pl, _ = placement(mode)
  lines = []
  for i, (k, args) in enumerate(cs):
    try:
      a = place.kernel_args(k, args, pl)
      lower.lower(tile.tile(k, num_cores, place.out_pitch(k, args, pl)), a)
      res = "lowers"
    except Exception as e: res = f"{type(e).__name__}: {str(e).splitlines()[0][:140]}"
    lines.append(f"  {i:2d} {res}")
  return lines

def describe(k: UOp) -> str:
  """Output dims (the ranges its stores index), its reductions (a matmul: an ADD whose range indexes two inputs), how
  many inputs it reads and the transcendental / select ops in it."""
  topo = k.toposort()
  def size(r: UOp): return r.src[0].arg if r.src[0].op is Ops.CONST else "sym"
  stores = [u for u in topo if u.op is Ops.STORE]
  out = sorted({r for st in stores for r in st.src[0].toposort() if r.op is Ops.RANGE}, key=lambda r: r.arg[1])
  reds = []
  for r in (u for u in topo if u.op is Ops.REDUCE):
    ins = {ld.src[0] for ld in r.src[0].toposort()
           if ld.op is Ops.INDEX and ld.src[0].op is Ops.PARAM and any(x in ld.src[1].toposort() for x in r.src[1:])}
    reds.append(f"{'matmul' if r.arg[0] is Ops.ADD and len(ins) >= 2 else r.arg[0].name.lower()}[{'x'.join(str(size(x)) for x in r.src[1:])}]")
  n_in = len({u.src[0] for u in topo if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM}) - len(stores)
  alu = sorted({u.op.name.lower() for u in topo if u.op in (Ops.EXP2, Ops.LOG2, Ops.RECIP, Ops.SQRT, Ops.WHERE)})
  return f"out[{'x'.join(str(size(r)) for r in out)}]".ljust(22) + f" {' '.join(reds) or 'elementwise':36} inputs={n_in} {' '.join(alu)}"

def run_cpu(k: UOp, inputs: list[Tensor]) -> list:
  """Run a kernel graph on tinygrad's CPU backend: its PARAM slot i is inputs[i]. The core id (SPECIAL core_id), which
  a CPU has no launch grid for, becomes an outer loop. Returns every buffer's contents after the kernel, as numpy."""
  from tinygrad.uop.ops import AxisType, KernelInfo
  def fxn(*ph):
    sub = {p: ph[p.arg.slot] for p in k.toposort() if p.op is Ops.PARAM}
    g = k.substitute(sub)
    if (cores := [u for u in g.toposort() if u.op is Ops.SPECIAL]):
      r = UOp.range(cores[0].src[0].arg, 999, AxisType.LOOP)
      g = g.substitute({cores[0]: r})
      g = UOp.sink(*[x.end(r) for x in g.src], arg=g.arg)
    return g.replace(arg=KernelInfo(name=k.arg.name, opts_to_apply=()))
  outs = Tensor.custom_kernel(*inputs, fxn=fxn)
  return [o.numpy() for o in outs]

def check_tiling(mode: str, num_cores: int = 138) -> list[str]:
  """Tile every elementwise and row-reduction kernel (tile.tile) and run it against the untiled kernel on the CPU with
  the same random inputs."""
  import numpy as np
  rng = np.random.default_rng(0)
  lines = []
  for i, k in enumerate(kernels(mode)):
    try: kb = tile.tile(k, num_cores)
    except NotImplementedError as e:
      lines.append(f"  {i:2d} skipped: {e}"); continue
    params = sorted({u.arg.slot: u for u in k.toposort() if u.op is Ops.PARAM}.items())
    def inputs():
      out = []
      for _, p in params:
        n = p.src[0].arg if p.src[0].op is Ops.CONST else 1
        a = rng.integers(0, 100, n) if dtypes.is_int(p.dtype) else rng.standard_normal(n)
        out.append(Tensor(a.astype(np.int32 if dtypes.is_int(p.dtype) else np.float32), device="CPU").cast(p.dtype).contiguous().realize())
      return out
    state = rng.bit_generator.state
    want = run_cpu(k, inputs())
    rng.bit_generator.state = state
    got = run_cpu(kb, inputs())
    err = max(float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64)), initial=0)) for a, b in zip(want, got))
    lines.append(f"  {i:2d} {'ok  ' if err < 1e-3 else 'FAIL'} max |diff| {err:.2e}  {describe(k)}")
  return lines

def check_card(mode: str, num_cores: int = 138, skip_big: bool = True) -> list[str]:
  """Every kernel that lowers, run on card 0 against tinygrad on the CPU: random contents in every buffer it touches
  (placed as place.assign lays them out), then every buffer compared. `skip_big`: leave out kernels reading the 525 MB
  token table (the gather is checked in test_tinygrad)."""
  import numpy as np
  import tinybh as bh
  from types import SimpleNamespace
  from tinybh.compiler import Program, lower
  from tinybh.device import launch
  cs, pl, names = placement(mode)
  rng = np.random.default_rng(0)
  lines = []
  for i, (k, args) in enumerate(cs):
    params = sorted({u.arg.slot: u for u in k.toposort() if u.op is Ops.PARAM}.items())
    if skip_big and any(names[args[s].buf_uop] == "tok" for s, _ in params):
      lines.append(f"  {i:2d} skipped: reads tok"); continue
    try:
      a = place.kernel_args(k, args, pl)
      imgs, lay, cores, prm = lower.lower(tile.tile(k, num_cores, place.out_pitch(k, args, pl)), a)
    except NotImplementedError as e:
      lines.append(f"  {i:2d} refused: {str(e).splitlines()[0][:100]}"); continue
    data = []
    for s, p in params:
      n = p.src[0].arg if p.src[0].op is Ops.CONST else 1
      d = rng.integers(0, 100, n) if dtypes.is_int(p.dtype) else rng.standard_normal(n) if p.dtype != dtypes.bool else rng.integers(0, 2, n)
      data.append(d.astype(np.float32))
    want = run_cpu(k, [Tensor(d.astype(np.int32) if dtypes.is_int(p.dtype) else d, device="CPU").cast(p.dtype).contiguous().realize()
                       for d, (_, p) in zip(data, params)])
    bound = {}
    for d, x in zip(data, a):
      full = np.zeros(int(np.prod(x.shape)), np.float32); full[:len(d)] = d
      bound[x.name] = bh.array(full.reshape(x.shape), x.dtype, layout=x.layout)
    launch(Program(SimpleNamespace(name=f"{mode}_{i}", grid=None, args=a), imgs, lay, cores, prm), bound).wait()
    errs = []
    for x, w in zip(a, want):
      got = bound[x.name].numpy().reshape(-1)[:w.size].astype(np.float64)
      w = w.reshape(-1).astype(np.float64)
      errs.append(np.abs(got - w).max() / max(1e-6, np.abs(w).max()))
    lines.append(f"  {i:2d} {'ok  ' if max(errs) < 2e-2 else 'FAIL'} max rel err {max(errs):.1e}  {describe(k)}")
  return lines

if __name__ == "__main__":
  for mode in [m for m in ("decode", "prefill") if m in sys.argv] or ["decode", "prefill"]:
    ks = kernels(mode)
    print(f"{mode}: {len(ks)} kernels")
    for i, k in enumerate(ks): print(f"  {i:2d} {describe(k)}")
    if "--layouts" in sys.argv: print("\n".join(layout_report(mode)))
    if "--lower" in sys.argv: print("\n".join(lower_report(mode)))
    if "--card" in sys.argv: print("\n".join(check_card(mode, skip_big="--tok" not in sys.argv)))
    if "--tile" in sys.argv: print("\n".join(check_tiling(mode)))
    if "-v" in sys.argv:
      for i, k in enumerate(ks): print(f"\n── {mode} kernel {i}\n" + render_uir(k, color=False))
