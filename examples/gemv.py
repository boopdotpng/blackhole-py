"""BF16 GEMV y = relu(W @ x) written in UOps, on weights streamed from DRAM or held in L1."""
from tinybh import dtypes
from tinybh.ir.ops import UOp
from tinybh.compiler import MATH, Group, accumulate, bfp, core_id, dst, kernel, l1, mvmul, pack, put, relu, share, tiles, transpose

def gemv(cores:int, blocks:int, k:int, chunk:int=16, reps:int=0, act:str|None="pack",
         sfpu_thread:int=MATH, depth:int=2, phases:int=0, cols:int=16, fill:float=0.0, bits:int=0, x_group:Group|None=None):
  """W[cores*blocks, k, 4] tiles (each 16 k x 16 n), x[k] and y[cores*blocks, 4] tiles of one row. reps: load W once, compute reps times.
  act: the relu's unit, pack or sfpu. bits: W's tiles are 4 or 8 bit block floats of 16 n x 16 k faces instead. x_group shares the same input vector"""
  bf16, f32, n_o = dtypes.bfloat16, dtypes.float32, k//chunk
  shape, wt = ((4,), bf16) if not bits else ((), dtypes.uint8)  # of a tile of W, of `rows` rows
  rows = 16 if not bits else 4 + 8*bits
  def build(y:UOp, W:UOp, x:UOp) -> UOp:
    W, x = tiles(W, cores, blocks, n_o, chunk, *shape, rows=rows, dtype=wt), tiles(x, n_o, chunk, rows=1, dtype=bf16)
    y = tiles(y, cores, blocks, 4, rows=1)
    core, rep, b = core_id(cores), UOp.range(max(reps, 1), 1), UOp.range(blocks, 2)
    o, i = UOp.range(n_o, 3), UOp.range(chunk, 4)

    xl = put(l1(n_o, chunk, dtype=bf16, depth=1, rows=1), share(x, x_group) if x_group is not None else x)
    if reps: w = put(l1(blocks, n_o, chunk, *shape, dtype=wt, rows=rows, depth=1), W[core])[b, o, i]
    else: w = put(l1(chunk, *shape, dtype=wt, rows=rows, depth=depth), W[core, b, o])[i]
    if bits: w = transpose(bfp(w, bits))
    acc = accumulate(dst(4, rows=1), (o, i), lambda acc: mvmul(w, xl[o, i], acc, phases), outer=(rep, b))
    if act == "sfpu": acc = put(acc, relu(acc, sfpu_thread))
    out = put(l1(4, dtype=f32, depth=2, rows=1), pack(acc, relu=act == "pack", cols=cols, fill=fill))
    return y[core, b].store(out).end(b).end(rep)
  return kernel(f"gemv_{cores}x{blocks}x{k}", build, cores)
