"""
Ramp 3: Real DSL patterns & Blackhole hardware quirks.

  1. FPU vs SFPU & silent FP32 -> TF32 truncation
  2. Stateful `g.loop` (blocked matmul & fused online softmax)
  3. Native 16x16 faces, resident L1, & free packer hardware (ReLU + L1 Acc)
  4. 2D NoC multicast (`mcast`) & `@bh.jit` multi-kernel queues
"""
from tinybh import Buffer, dtypes
import tinybh as bh
import numpy as np


"""
1. FPU vs SFPU — Blackhole's biggest precision quirk.
- FPU  (`@`, `.elwadd()`, `.elwsub()`, `.elwmul()`): SrcA/SrcB truncate FP32 -> TF32 (10-bit mantissa).
- SFPU (`+`, `-`, `*`, `/`, `.silu()`, `.exp2()`):   true 24-bit mantissa FP32 in Dst.
Try `.precision()` offline to catch TF32 truncation before touching silicon.
"""

@bh.kernel(cores=1)
def add_sfpu_fp32(g: bh.Graph, a: bh.DRAM, b: bh.DRAM):
  return (a.read() + b.read()).dram(dtypes.f32)

@bh.kernel(cores=1)
def add_fpu_fp32(g: bh.Graph, a: bh.DRAM, b: bh.DRAM):
  return a.read().elwadd(b.read()).dram(dtypes.f32)

x_np = np.full((16, 16), 1.0, dtype=np.float32)
eps_np = np.full((16, 16), 2.0 ** -15, dtype=np.float32)
x_f32 = Buffer.from_numpy(x_np, dtypes.f32, tilize=True)
eps_f32 = Buffer.from_numpy(eps_np, dtypes.f32, tilize=True)

rep_sfpu = add_sfpu_fp32.lower(x_f32, eps_f32, to="select").precision()
rep_fpu = add_fpu_fp32.lower(x_f32, eps_f32, to="select").precision()
assert rep_sfpu.bits_off == 0.0 and not rep_sfpu.hazards
assert rep_fpu.bits_off >= 13.0 and any(q.code == "unpack_f32_to_tf32_trunc" for q in rep_fpu.quirks)

if not bh.NULL:
  assert np.allclose(add_sfpu_fp32(x_f32, eps_f32).numpy(), x_np + eps_np, rtol=0, atol=1e-7)
  assert np.allclose(add_fpu_fp32(x_f32, eps_f32).numpy(), 1.0, rtol=0, atol=1e-7)  # 2^-15 dropped!


"""
2. Stateful `g.loop`: carry tiles live in FP32 Dst across iterations (zero L1 spills).
- Pass initial carried state directly as kwargs (`g.loop(K, acc=bh.zeros(16, 16))`),
  update with `s.next(...)`, read final values on `s.<name>` after the loop.
- `fidelity=4` uses HiFi4 (try changing to `fidelity=1` and run with `DEBUG=1` to see `precision:`).
"""

@bh.kernel(cores=4)
def blocked_matmul(g: bh.Graph, a: bh.DRAM, b: bh.DRAM):
  M, K, N = a.shape[0], a.shape[1], b.shape[1]
  out = g.dram(M, N, 16, 16, dtypes.bf16)
  for m, n in g.shard(M, N):
    for k, s in g.loop(K, acc=bh.zeros(16, 16)):
      s.next(acc=s.acc + a[m, k].read().matmul(b[k, n].read(), fidelity=4))
    out[m, n].write(s.acc)
  return out

M, K, N = 2, 8, 2
ma_np = np.random.randn(M, K, 16, 16).astype(np.float32) * 0.2
mb_np = np.random.randn(K, N, 16, 16).astype(np.float32) * 0.2
mc = blocked_matmul(
  Buffer.from_numpy(ma_np, dtypes.bf16, tilize=True),
  Buffer.from_numpy(mb_np, dtypes.bf16, tilize=True),
)
if not bh.NULL:
  assert np.allclose(mc.numpy(), np.einsum("mkij,knjl->mnil", ma_np, mb_np), rtol=2e-2, atol=2e-2)


"""
2b. Fused online softmax (flash attention) carrying `(m, l, o)` in Dst.
- `keys[k].read().T` does a FREE hardware transpose inside TRISC0's Unpacker0 -> SrcA
  (`Q @ K.T` is zero-cost; Blackhole also has in-place FPU `TRNSPSRCB` in ISA, though
  the DSL's `.T` targets Unpacker0/SrcA only).
- Try changing `p.pack()` to `p.pack(dtypes.bf16)` and watch `DEBUG=1` flag the precision drop.
"""

@bh.kernel(cores=1)
def flash_attention(g: bh.Graph, q: bh.DRAM, keys: bh.DRAM, v: bh.DRAM, init_max: bh.DRAM):
  q_l1 = q[0].read()
  for k, s in g.loop(keys.shape[0], m=init_max[0].read(), l=bh.zeros(16, 16), o=bh.zeros(16, 16)):
    scores = q_l1.matmul(keys[k].read().T, fidelity=4)
    peak = s.m.maximum(scores.max(over=bh.cols))
    scale, p = (s.m - peak).exp2(), (scores - peak).exp2()
    s.next(
      m=peak,
      l=s.l * scale + p.sum(over=bh.cols),
      o=s.o * scale + p.pack().matmul(v[k].read(), fidelity=4),
    )
  return (s.o / s.l).dram(dtypes.bf16)

S = 6
q_np = np.random.randn(1, 16, 16).astype(np.float32) * 0.3
k_np = np.random.randn(S, 16, 16).astype(np.float32) * 0.3
v_np = np.random.randn(S, 16, 16).astype(np.float32) * 0.3
m0_np = np.full((1, 16, 16), -1e9, dtype=np.float32)

attn_out = flash_attention(
  Buffer.from_numpy(q_np, dtypes.bf16, tilize=True),
  Buffer.from_numpy(k_np, dtypes.bf16, tilize=True),
  Buffer.from_numpy(v_np, dtypes.bf16, tilize=True),
  Buffer.from_numpy(m0_np, dtypes.f32, tilize=True),
)
if not bh.NULL:
  all_scores = np.concatenate([q_np[0] @ k_np[i].T for i in range(S)], axis=-1)
  all_scores -= all_scores.max(axis=-1, keepdims=True)
  w = np.exp2(all_scores)
  w /= w.sum(axis=-1, keepdims=True)
  assert np.allclose(attn_out.numpy(), w @ np.concatenate([v_np[i] for i in range(S)], axis=0), rtol=3e-2, atol=3e-2)


"""
3. Native 16x16 faces, Resident L1, & Free Packer Hardware (ReLU + L1 Acc).
- Odd shapes like `(19, 25)` auto-pad to `2x2` faces and auto-unpad on `.numpy()` via `.valid`.
- `l1=True` keeps BFP8 weights resident in core L1 SRAM (zero DRAM fetch inside the kernel).
- `relu=True` runs in TRISC2's packer for free; `pack(to=acc, add=i > 0)` accumulates directly
  in L1 with TRISC1 completely idle (quirk: never use `add=` with FP16 — underflow saturates).
"""

odd_buf = Buffer.from_numpy(np.random.randn(19, 25).astype(np.float32), dtypes.bf16, tilize=True)
assert odd_buf.valid == (19, 25) and odd_buf.faces == 4

from extra.bfp import pack_bfp8
w_np = np.random.randn(16, 16).astype(np.float32) * 0.5
w_l1 = Buffer.from_numpy(pack_bfp8(w_np), dtypes.bfp8, layout=bh.TILED, l1=True, cores=1)
x_in = Buffer.from_numpy(np.random.randn(16, 16).astype(np.float32) * 0.5, dtypes.bf16, tilize=True)

@bh.kernel(cores=1)
def linear_l1_relu_rowmajor(g: bh.Graph, x: bh.DRAM, w: bh.L1):
  return (x.read() @ w).dram(dtypes.bf16, relu=True, layout=bh.ROW_MAJOR)

rm_out = linear_l1_relu_rowmajor(x_in, w_l1)
assert rm_out.layout is bh.ROW_MAJOR
if not bh.NULL:
  assert np.allclose(rm_out.numpy(), np.maximum(x_in.numpy() @ w_np, 0.0), rtol=5e-2, atol=5e-2)

@bh.kernel(cores=1)
def pack_l1_acc_sum(g: bh.Graph, x: bh.DRAM):
  acc = g.l1(16, 16, dtypes.f32)
  for i in g.loop(x.shape[0]):
    x[i].read().pack(to=acc, add=i > 0)
  out = g.dram(16, 16, dtypes.f32)
  out.write(acc)
  return out

slabs_np = np.random.randn(4, 16, 16).astype(np.float32) * 0.5
acc_out = pack_l1_acc_sum(Buffer.from_numpy(slabs_np, dtypes.f32, tilize=True))
if not bh.NULL:
  assert np.allclose(acc_out.numpy(), slabs_np.sum(axis=0), rtol=1e-4, atol=1e-4)


"""
4. 2D Multi-core NoC Multicast (`mcast`) & `@bh.jit` Multi-Kernel Queues.
- Row leaders `(0, y)` multicast `A` across `g.core.row`; col leaders `(x, 0)` multicast `B`
  down `g.core.col`. On 20 cores (`2x10`), `DEBUG=1` labels this `mcast_matmul_2x10`.
- `@bh.jit` captures multiple kernels into one device queue; `g.param` + `bh.Variable` patches
  scalars in-place on replay with zero recompilation.
"""

@bh.kernel(cores=20)
def mcast_matmul(g: bh.Graph, a: bh.DRAM, b: bh.DRAM):
  out = g.dram(10, 2, 16, 16, dtypes.bf16)
  for k, s in g.loop(a.shape[1], acc=bh.zeros(16, 16)):
    a_tile = a[g.core.y, k].mcast(to=g.core.row)
    b_tile = b[k, g.core.x].mcast(to=g.core.col)
    s.next(acc=s.acc + a_tile.matmul(b_tile, fidelity=4))
  out[g.core.y, g.core.x].write(s.acc)
  return out

ma2_np = np.random.randn(10, 4, 16, 16).astype(np.float32) * 0.2
mb2_np = np.random.randn(4, 2, 16, 16).astype(np.float32) * 0.2
mc2 = mcast_matmul(
  Buffer.from_numpy(ma2_np, dtypes.bf16, tilize=True),
  Buffer.from_numpy(mb2_np, dtypes.bf16, tilize=True),
)
if not bh.NULL:
  assert np.allclose(mc2.numpy(), np.einsum("mkij,knjl->mnil", ma2_np, mb2_np), rtol=2e-2, atol=2e-2)

@bh.kernel(cores=1)
def slice_scale(g: bh.Graph, table: bh.DRAM, scale: bh.DRAM):
  idx = g.param("idx", 0, table.shape[0])
  return (table[idx].read() * scale.read()).dram(dtypes.bf16)

@bh.kernel(cores=1)
def act_silu(g: bh.Graph, x: bh.DRAM):
  return x.read().silu().dram(dtypes.bf16)

@bh.jit
def two_stage_pipeline(table: Buffer, scale: Buffer, step):
  return act_silu(slice_scale(table, scale, idx=step))

tbl_np = np.random.randn(4, 16, 16).astype(np.float32) * 0.5
tbl_buf = Buffer.from_numpy(tbl_np, dtypes.bf16, tilize=True)
scl_buf = Buffer.from_numpy(np.full((16, 16), 2.0, dtype=np.float32), dtypes.bf16, tilize=True)
step_var = bh.Variable("step", 0, 3)

for s_i in range(4):
  y = two_stage_pipeline(tbl_buf, scl_buf, step_var.bind(s_i))
  if not bh.NULL:
    z = tbl_np[s_i] * 2.0
    assert np.allclose(y.numpy(), z / (1.0 + np.exp(-z)), rtol=3e-2, atol=3e-2)

"""
Try:
  NULL=1 DEBUG=1 python3 ramp/3-dsl-and-quirks.py
  DEBUG=1        python3 ramp/3-dsl-and-quirks.py
  VIZ=1          python3 ramp/3-dsl-and-quirks.py
Next: ramp/4-lowering-to-5-riscvs.py
"""
