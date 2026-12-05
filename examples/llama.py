"""The first target for the TT backend: one plain llama3 step in tinygrad Tensor ops (Llama-3.2-1B dims, one layer, since
layers repeat), and the kernels tinygrad schedules for it, cut where the backend takes them (uir.from_tinygrad).
No card and no weights: the tensors are empty, only the graph matters.

  python examples/llama.py            decode (1 token at position 16) and prefill (8 tokens at 0): one line per kernel
  python examples/llama.py decode -v  ... and each kernel's UIR
  python examples/llama.py --views     ... and how each kernel sees each buffer in tiles (tile.views), with the buffers
                                       whose writer and readers see them differently
  python examples/llama.py --tile      ... and each elementwise / reduction kernel tiled for TT (tile.tile), run on the
                                       CPU against the untiled kernel"""
import sys
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import Ops, UOp
from tinygrad.uop.uir import render_uir
from tinybh.compiler import tile, uir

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

def layout_report(mode: str) -> list[str]:
  """Each kernel's view of each buffer it touches (tile.views), then the buffers seen two different ways: those need a
  layout change between kernels, or a kernel that writes the layout its readers want."""
  cs = calls(mode)
  names: dict[UOp, str] = {}
  for w, t in W.items(): names[t.uop.buf_uop] = w
  seen: dict[UOp, list[tuple[int, str, tile.View]]] = {}
  lines = []
  for i, (k, args) in enumerate(cs):
    written = {st.src[0].src[0].arg.slot for st in k.toposort() if st.op is Ops.STORE and tile.buffer_param(st.src[0]) is not None}
    parts = []
    for slot, v in sorted(tile.views(k).items()):
      b = args[slot].buf_uop
      nm = names.setdefault(b, f"t{len(names) - len(W)}")
      seen.setdefault(b, []).append((i, "w" if slot in written else "r", v))
      parts.append(f"{nm}{'=' if slot in written else ''}:{v}")
    lines.append(f"  {i:2d} " + "  ".join(parts))
  lines.append("  views that disagree:")
  for b, uses in seen.items():
    if len({repr(v) for _, _, v in uses}) > 1:
      lines.append(f"    {names[b]}: " + ", ".join(f"k{i}{rw} {v}" for i, rw, v in uses))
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

if __name__ == "__main__":
  for mode in [m for m in ("decode", "prefill") if m in sys.argv] or ["decode", "prefill"]:
    ks = kernels(mode)
    print(f"{mode}: {len(ks)} kernels")
    for i, k in enumerate(ks): print(f"  {i:2d} {describe(k)}")
    if "--views" in sys.argv: print("\n".join(layout_report(mode)))
    if "--tile" in sys.argv: print("\n".join(check_tiling(mode)))
    if "-v" in sys.argv:
      for i, k in enumerate(ks): print(f"\n── {mode} kernel {i}\n" + render_uir(k, color=False))
