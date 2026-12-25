"""Serveable Inkling 2 Mini engine on Blackhole (TP=1 and TP=2 over 2x400G Ethernet).

Supports:
  - Batched decode up to bs=16 (slots=1..16) packed into full 16x16 Tensix tiles
  - GQA-3 packed split-KV Flash Attention with independent per-slot sequence lengths
  - Multi-slot chunked 2D-multicast prefill with bucketed chunk sizes
  - Shared model weights with examples.inkling (zero weight duplication)
  - Clean inference-server API: prefill_slot(), decode_step(), generate()

Check:     python3 -m examples.inkling_serve --check [--tp 2] [--slots 16]
Verify:    python3 -m examples.inkling_serve --verify [--tp 2]
Benchmark: python3 -m examples.inkling_serve --bench [--tp 2] [--slots 16]"""
from __future__ import annotations
import argparse, time
from types import SimpleNamespace
import math
import numpy as np
from tinybh import (Broadcast, CommandGraph, L1, Mut, Param, Row, RowMajor, Spec, Tensor, Tile, ROW_MAJOR, all_cores,
                    bf16, bfp4, bfp8, blocks, cols, coord, core, dst, exp, f32, fpu, i32, kernel, l1, lane, loop,
                    maximum, minimum, noc, on, pack, rsqrt, scalar, sfpu, shard, sigmoid, tanh, tile_idx, unpack, where,
                    zip_tiles)
from tinybh.hw.program import L1_END
from examples.inkling import (CORES, NT, ROW_269, ROW_271, SCALAR, VECTOR, WIDTH, Inkling2Mini, clip, inv_rms,
                              load_tokenizer, mix, select, tt, zeros)
from examples.inkling_prefill import (FACE, controller_down, controller_gate, controller_inputs, controller_reduce,
                                      expert_combine, expert_dispatch, expert_down, expert_scan, expert_up,
                                      prefill_copy, prefill_embed, prefill_project, prefill_topk, prepare_rows)

PREFILL_BUCKETS = (64, 128, 256, 512)

# =============================================================================
# Batched Decode Kernels (bs=16 packed in 16x16 Tensix tiles)
# =============================================================================

@kernel(cores=16)
def embed_b16(table:Tile[bf16,"vocab",NT], tokens:Row[i32,16], gamma:VECTOR, streams:Mut[Tile[f32,9,16,NT]]):
  """Look up 16 batch tokens in parallel (1 core per slot) into per-slot stream 0."""
  b = core.id
  tok = scalar(noc.read(tokens[b]).elem[0], clamp=(0, table.tiles[0] - 1))
  v = unpack.dst(noc.read(table[tok]))
  gl = unpack.dst(noc.read(gamma))
  noc.write(pack(v * inv_rms(v) * gl), to=streams[0, b])

@kernel(cores=16)
def copy_rows_b16(streams:Mut[Tile[f32,9,16,NT]], *, moves):
  b = core.id
  for a, dst_r in moves:
    noc.write(noc.read(streams[a, b]), to=streams[dst_r, b])

@kernel(cores=CORES)
def qkv_project_b16(x:RowMajor[bf16,3,16,WIDTH], W:Tile[bf16 | bfp8,"n",144,2], y:Mut[RowMajor[f32,16,"y_cols"]],
                    *, x_map, n_src):
  """Full 16x16-tile QKV projection for up to 16 concurrent sequences (same weight reads as bs=1)."""
  n, w_t = W.tiles[0], W.dtype is bfp8
  xs = [noc.read(x[s], multicast=all_cores()).chunk(16, axis=-1) for s in range(n_src)]
  out = y.chunk(32, axis=-1)
  if n <= CORES:
    cx, cy = core.x, core.y
    fast_id = where(cy >= 8, (9 - cy) * 13 + cx, 26 + (7 - cy) * 14 + cx)
    with on(fast_id < n):
      job = fast_id.clamp(0, n - 1)
      src_id = select(job, x_map)
      acc = dst.alloc(Tile[f32, 2])
      for span in blocks(144, 8):
        ws = noc.read(W[job, span], stages=4)
        if n_src == 1:
          for k in loop(span.length):
            fpu.mvmul(acc, unpack.b(xs[0][:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
        else:
          with on(src_id == 0):
            for k in loop(span.length): fpu.mvmul(acc, unpack.b(xs[0][:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
          with on(src_id == 1):
            for k in loop(span.length): fpu.mvmul(acc, unpack.b(xs[1][:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
          with on(src_id == 2):
            for k in loop(span.length): fpu.mvmul(acc, unpack.b(xs[2][:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
      noc.write(pack(acc, layout=ROW_MAJOR), to=out[:, job])
  else:
    for job in shard(n, per_row=ROW_271 if n == 271 else ROW_269):
      src_id = select(job, x_map)
      acc = dst.alloc(Tile[f32, 2])
      for span in blocks(144, 8):
        ws = noc.read(W[job, span], stages=4)
        if n_src == 1:
          for k in loop(span.length):
            fpu.mvmul(acc, unpack.b(xs[0][:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
        else:
          with on(src_id == 0):
            for k in loop(span.length): fpu.mvmul(acc, unpack.b(xs[0][:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
          with on(src_id == 1):
            for k in loop(span.length): fpu.mvmul(acc, unpack.b(xs[1][:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
          with on(src_id == 2):
            for k in loop(span.length): fpu.mvmul(acc, unpack.b(xs[2][:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
      noc.write(pack(acc, layout=ROW_MAJOR), to=out[:, job])

@kernel(cores=CORES)
def kv_prep_b16(qkv:RowMajor[f32,16,"qkv_cols"], q_scale:Tile[f32,"hq"](rows=8), r_scale:Row[f32,"hq"],
                kv_ring:Mut[Tile[f32,"slots",2,"hkv",4](rows=8)], kv_w:Tile[f32,2,"hkv",4](rows=8),
                tau:Row[f32,"ctx"], pos:Row[i32,"slots"],
                cache:Mut[Tile[bf16,"slots","hkv","blocks",2,8]],
                q_out:Mut[Tile[bf16,"slots","hkv",8](rows=4)],
                r_out:Mut[Tile[bf16,"slots","hkv"](rows=4)],
                sink_out:Mut[Tile[f32,"slots","hkv"](rows=4)],
                *, full, k_t8, r_row, sink_row, dyn_row):
  """Per-slot KV sconv + clip/norm + cache append, plus GQA-3 packed Q/r/sink preparation."""
  slots, hkv = cache.tiles[0], cache.tiles[1]
  hq = q_scale.tiles[0]
  max_pos = tau.tiles[0] * 16 - 1
  qkv_f8 = qkv.as_faces(rows=8)
  qkv_r = qkv.as_rows()

  # K and V heads: per-slot sconv + cache write
  for b, j in shard(slots, 2 * hkv):
    i, kv = j // hkv, j % hkv
    p = scalar(noc.read(pos[b]).elem[0], clamp=(0, max_pos))
    raw = noc.read(qkv_f8[b, k_t8 + j])
    old, w = noc.read(kv_ring[b, i, kv]), noc.read(kv_w[i, kv])
    dyn = None
    if full:
      coeff = noc.read(qkv_r[b, dyn_row + 2 * i + kv // 4])
      dyn = [coeff.elem[kv % 4 * 4 + k] for k in range(4)]
    noc.write(raw, to=kv_ring[b, i, kv, p & 3])
    def tap(k):
      a = unpack.dst(w[k])
      return a if dyn is None else a + dyn[k]
    v = dst.alloc(raw.spec, unpack.dst(raw) * (tap(0) + 1.))
    for k in (1, 2, 3): v += unpack.dst(old[(p + 4 - k) & 3]) * tap(k)
    v = v * (1 / 3 if full else 1 / math.sqrt(5))
    ss = sfpu.sum(v * v, over=all)
    norm = minimum(rsqrt(ss + 1e-12) * math.sqrt(512), 1.)
    v = v * where(i == 0, norm, rsqrt(ss / 128 + 1e-6))
    noc.write(pack(v, dtype=bf16).as_rows(), to=cache[b, kv, (p // 16) % cache.tiles[2], i].row[p % 16])

  # Q, r, sink heads packed 3-per-KV-head into rows 0..2 of rows=4 faces
  for b, h in shard(slots, hq):
    p = scalar(noc.read(pos[b]).elem[0], clamp=(0, max_pos))
    scale = [noc.read(tau[p // 16]).elem[p % 16]] if full else []
    r = unpack.dst(noc.read(qkv_r[b, r_row + h])) * unpack.dst(noc.read(r_scale[h]))
    rb = pack(clip(r, 8., *scale), dtype=bf16)
    noc.write(rb, to=r_out[b, h // 3].row[h % 3])
    q = clip(unpack.dst(noc.read(qkv_f8[b, h])) * unpack.dst(noc.read(q_scale[h])), math.sqrt(512), *scale)
    qb = pack(q, dtype=bf16).as_rows()
    for d in loop(8): noc.write(qb[d], to=q_out[b, h // 3, d].row[h % 3])
    sink = noc.read(qkv_r[b, sink_row + h // 16])
    noc.write(pack(dst.alloc(SCALAR, sink.elem[h % 16])), to=sink_out[b, h // 3].row[h % 3])

@kernel(cores=CORES)
def attn_decode_b16(q_in:Tile[bf16,"slots","hkv",8](rows=4), r_in:Tile[bf16,"slots","hkv"](rows=4),
                    sink_in:Tile[f32,"slots","hkv"](rows=4), qkv:RowMajor[f32,16,"qkv_cols"],
                    rel:Tile[bf16,16,68], cache:Tile[bf16,"slots","hkv","blocks",2,8],
                    pos:Row[i32,"slots"], out:Mut[RowMajor[bf16,16,"attn_cols"]], max_pos:int,
                    *, global_attn, splits=2, extent=1024):
  """GQA-3 packed split-KV Flash Attention for 1..16 concurrent sequences (3x less KV DRAM BW)."""
  slots, hkv, max_blk = cache.tiles[0], cache.tiles[1], cache.tiles[2]
  hq = hkv * 3
  workers = core.map(split=splits, b=slots, kv=hkv)
  _, col = tile_idx()
  max_p = max_pos.clamp(0, max_blk * 16 - 1)
  n_blk = (max_p // 16 + 1) if global_attn else minimum(max_p // 16 + 1, extent // 16 + 1)
  partial = l1.alloc(Tile[f32, 10](rows=4))
  gathered = l1.alloc(Tile[f32, splits, 10](rows=4))
  qkv_f8 = qkv.as_faces(rows=8)

  with on(workers.active):
    sp, b, kv = workers.split, workers.b, workers.kv
    p = scalar(noc.read(pos[b]).elem[0], clamp=(0, max_blk * 16 - 1))
    q_l1 = noc.read(q_in[b, kv])
    r_l1 = noc.read(r_in[b, kv])
    s_l1 = noc.read(sink_in[b, kv])

    m = unpack.dst(s_l1)
    l = dst.alloc(Tile[f32](rows=4), 1. / splits)
    o = dst.alloc(Tile[f32, 8](rows=4))
    last = p // 16

    for t in loop(sp, n_blk, splits):
      blk_idx = maximum(last - t, 0) % max_blk
      pair = noc.read(cache[b, kv, blk_idx], stages=4)
      weights = noc.read(rel[p % 16, minimum(t, 65)], stages=4)

      bias = dst.alloc(Tile[f32](rows=4))
      fpu.mvmul(bias, unpack.b(r_l1), unpack.a(weights), fidelity=2)

      dot = dst.alloc(Tile[f32](rows=4))
      for k in loop(8):
        fpu.mvmul(dot, unpack.b(q_l1[k]), unpack.a(pair[0, k], T=True), fidelity=2)

      back = -col + (p % 16 + 16 * t)
      in_seq = last >= t
      valid = (in_seq & (back >= 0)) if global_attn else (in_seq & (back >= 0) & (back < extent))
      s = where(valid, dot * (128 ** -0.5) + bias, -1e30)
      peak = maximum(m, sfpu.max(s, over=cols))
      alpha = exp(m - peak)
      pr = exp(s - peak)
      l.set(l * alpha + sfpu.sum(pr, over=cols))
      m.set(peak)
      o *= alpha

      prob = pack(pr, dtype=bf16)
      pb = unpack.b(prob)
      for j in (0, 4):
        fpu.mvmul(o[j : j + 4], pb, unpack.a(pair[1, j : j + 4]), fidelity=2)

    pack(m, to=partial[0])
    pack(l, to=partial[1])
    pack(o, to=partial[2:10])

  noc.gather(partial, to=gathered[workers.split], root=workers.at(split=0), where=workers.active)

  with on(workers.active & (workers.split == 0)):
    b, kv = workers.b, workers.kv
    ms = dst.alloc(Tile[f32](rows=4), -1e30)
    for i in range(splits): ms.set(maximum(ms, unpack.dst(gathered[i, 0])))
    lt = dst.alloc(Tile[f32](rows=4))
    o_f = dst.alloc(Tile[f32, 8](rows=4))
    for i in loop(splits):
      fac = exp(unpack.dst(gathered[i, 0]) - ms)
      lt += unpack.dst(gathered[i, 1]) * fac
      o_f += unpack.dst(gathered[i, 2:10]) * fac
    inv_l = pack(1.0 / lt)
    o_l1 = pack(o_f)
    out_f8 = out.as_faces(rows=8)
    for g in loop(3):
      h = kv * 3 + g
      gate = noc.read(qkv_f8[b, hq + h]).as_rows()
      head_out = l1.alloc(Row[bf16, 8])
      inv_g = unpack.dst(inv_l.row[g])
      for d in loop(8):
        val = unpack.dst(o_l1[d].row[g]) * inv_g * sigmoid(unpack.dst(gate[d]))
        pack(val, to=head_out[d])
      noc.write(head_out.as_faces(rows=8)[0], to=out_f8[b, h])

@kernel(cores=128)
def attn_out_b16_l1(attn:RowMajor[bf16,16,"attn_cols"], W:L1[Tile[bf16,3,"k_per",3]],
                    raw:Mut[RowMajor[f32,20,WIDTH]]):
  """128-core full-tile attn_out reusing persistent L1 wo_ud weights (same L1 weights as bs=1)."""
  k_per = W.tiles[1]
  workers = core.map(k=8, output=16)
  out_g, kp = workers.output, workers.k
  x_all = noc.read(attn, multicast=all_cores()).chunk(16, axis=-1)
  xk = x_all[:, kp * k_per : (kp + 1) * k_per]
  part = l1.alloc(Tile[f32, 3, 3])
  for j in range(3):
    acc = dst.alloc(Tile[f32, 3])
    for k in loop(k_per): fpu.mvmul(acc, unpack.b(xk[:, k]), unpack.a(W[j, k]), fidelity=2)
    pack(acc, to=part[j])
  parts = l1.alloc(Tile[f32, 8, 9])
  noc.gather(part.flatten(), to=parts[kp], root=workers.at(k=0))
  with on(kp == 0):
    target = raw[4:20].chunk(144, axis=-1).chunk(16, axis=-1)
    for j in range(3):
      acc = unpack.dst(parts[0, j*3 : (j+1)*3])
      for k in loop(1, 8): acc += unpack.dst(parts[k, j*3 : (j+1)*3])
      noc.write(pack(acc, layout=ROW_MAJOR), to=raw[4:20, (out_g*9 + j*3)*16 : (out_g*9 + j*3 + 3)*16])

@kernel(cores=128)
def attn_out_b16_dram(attn:RowMajor[bf16,16,"attn_cols"], W:Tile[bf16,16,8,3,"k_per",3],
                      raw:Mut[RowMajor[f32,20,WIDTH]]):
  """128-core full-tile DRAM attn_out for non-L1 layers."""
  k_per = W.tiles[3]
  workers = core.map(k=8, output=16)
  out_g, kp = workers.output, workers.k
  x_all = noc.read(attn, multicast=all_cores()).chunk(16, axis=-1)
  xk = x_all[:, kp * k_per : (kp + 1) * k_per]
  wt = noc.read(W[out_g, kp], stages=1)
  part = l1.alloc(Tile[f32, 3, 3])
  for j in range(3):
    acc = dst.alloc(Tile[f32, 3])
    for k in loop(k_per): fpu.mvmul(acc, unpack.b(xk[:, k]), unpack.a(wt[j, k]), fidelity=2)
    pack(acc, to=part[j])
  parts = l1.alloc(Tile[f32, 8, 9])
  noc.gather(part.flatten(), to=parts[kp], root=workers.at(k=0))
  with on(kp == 0):
    for j in range(3):
      acc = unpack.dst(parts[0, j*3 : (j+1)*3])
      for k in loop(1, 8): acc += unpack.dst(parts[k, j*3 : (j+1)*3])
      noc.write(pack(acc, layout=ROW_MAJOR), to=raw[4:20, (out_g*9 + j*3)*16 : (out_g*9 + j*3 + 3)*16])

@kernel(cores=16)
def residual_b16(raw:RowMajor[f32,20,WIDTH], ring:Mut[Row[f32,"slots",16,4,9]], taps:Row[f32,16,4,9],
                 streams:Mut[Row[f32,9,16,16,9]], pos:Row[i32,"slots"], row:int, *, boundary, tp=1):
  """16-core fused 2x400G Ethernet AllReduce (144 KiB in ~4.5 us) + batched per-slot 4-tap sconv residual."""
  slots = ring.tiles[0]
  c = core.id
  local = noc.read(raw[4:20, c*144 : (c+1)*144])
  if tp > 1:
    peer = l1.alloc(RowMajor[f32, 16, 144])
    noc.send(local, to=peer, peer=core.remote())
  w_l1 = noc.read(taps[c])
  pos_l1 = noc.read(pos)
  r_clamp = row.clamp(0, 8)
  ring_l1 = l1.alloc(Row[f32, slots, 4, 9])
  for b in loop(slots): noc.read(ring[b, c], to=ring_l1[b])
  if not boundary:
    res_l1 = l1.alloc(Row[f32, slots, 9])
    for b in loop(slots): noc.read(streams[r_clamp, b, c], to=res_l1[b])
  out_l1 = l1.alloc(Row[f32, slots, 9])
  for b in loop(slots):
    p = scalar(pos_l1[b].elem[0], clamp=(0, (1 << 24) - 1))
    x = unpack.dst(local[b].as_rows())
    if tp > 1: x = x + unpack.dst(peer[b].as_rows())
    noc.write(pack(x), to=ring[b, c, p & 3])
    y = dst.alloc(Row[f32, 9], x * (unpack.dst(w_l1[0]) + 1.))
    for k in (1, 2, 3): y += unpack.dst(ring_l1[b, (p + 4 - k) & 3]) * unpack.dst(w_l1[k])
    y = y * (1. / math.sqrt(5))
    pack(y if boundary else y + unpack.dst(res_l1[b]), to=out_l1[b])
  for b in loop(slots): noc.write(out_l1[b], to=streams[r_clamp, b, c])

@kernel(cores=128)
def router_b16(x:RowMajor[bf16,3,16,WIDTH], W:Spec, logits:Mut[RowMajor[f32,16,128]], *, in_l1=True):
  """128-core full-tile router projection reusing L1 router weights (free for bs=16)."""
  workers = core.map(k=16, output=8)
  kp, out_i = workers.k, workers.output
  x_all = noc.read(x[0], multicast=all_cores()).chunk(16, axis=-1)
  xk = x_all[:, kp * 9 : (kp + 1) * 9]
  wt = W if in_l1 else noc.read(W[out_i, kp])
  acc = dst.alloc(Tile[f32])
  for k in loop(9): fpu.mvmul(acc, unpack.b(xk[:, k]), unpack.a(wt[k]), fidelity=2)
  part = pack(acc)
  parts = l1.alloc(Tile[f32, 16])
  noc.gather(part, to=parts[kp], root=workers.at(k=0))
  with on(kp == 0):
    tot = unpack.dst(parts[0])
    for k in loop(1, 16): tot += unpack.dst(parts[k])
    noc.write(pack(tot, layout=ROW_MAJOR), to=logits[:, out_i * 16 : (out_i + 1) * 16])

@kernel(cores=CORES)
def unembed_b16(x:RowMajor[bf16,3,16,WIDTH], W:Tile[bf16 | bfp8,"blocks",144,4],
                best_v:Mut[Tile[f32,CORES,4]], best_i:Mut[Tile[i32,CORES,4]], *, cap):
  """Full 16x16-tile vocab projection + per-core argmax across all 16 batch rows (same ~0.95 ms as bs=1)."""
  cx, cy, (base, more) = core.x, core.y, divmod(W.tiles[0], CORES)
  w_t = W.dtype is bfp8
  fast_id = where(cy >= 8, (9 - cy) * 13 + cx, 26 + (7 - cy) * 14 + cx)
  x_l1 = noc.read(x[0], multicast=all_cores()).chunk(16, axis=-1)
  top, at = dst.alloc(Tile[f32, 4], -1e30), dst.alloc(Tile[i32, 4], 0)
  for step in loop(where(fast_id < more, base + 1, base)):
    job = fast_id + step * CORES
    acc = dst.alloc(Tile[f32, 4])
    for span in blocks(144, 8):
      ws = noc.read(W[job, span], stages=4)
      for k in loop(span.length):
        fpu.mvmul(acc, unpack.b(x_l1[:, span.start + k]), unpack.a(ws[k], T=w_t), fidelity=2)
    v = tanh(acc / cap) * cap
    at.set(where(top < v, job, at))
    top.set(maximum(top, v))
  noc.write(pack(top), to=best_v[core.id])
  noc.write(pack(at), to=best_i[core.id])

@kernel(cores=1)
def next_token_b16(best_v:Tile[f32,CORES,4], best_i:Tile[i32,CORES,4],
                   out_i:Mut[Tile[i32,1]], vocab_offset:int, *, tp=1):
  """Reduce 138 cores x 4 tiles -> per-row winning token ID across all 16 slots (+ TP=2 eth merge)."""
  _, col = tile_idx()
  top = dst.alloc(Tile[f32, 4], -1e30)
  at = dst.alloc(Tile[i32, 4], 0)
  for c in loop(CORES):
    v = unpack.dst(noc.read(best_v[c], stages=2))
    av = unpack.dst(noc.read(best_i[c], stages=2))
    at.set(where(top < v, av, at))
    top.set(maximum(top, v))
  best_val = sfpu.max(top, over=(0, cols))
  best_idx = dst.alloc(Tile[i32], 0x7fffffff)
  for t in range(4):
    cand = (at[t] << 6) + t * 16 + col
    best_idx.set(where(top[t] < best_val, best_idx, minimum(best_idx, cand)))
  win_neg = sfpu.max(-best_idx.cast(f32), over=cols)
  local_tok = (-win_neg).cast(i32) + vocab_offset
  if tp > 1:
    lv_l1, lt_l1 = pack(best_val), pack(local_tok)
    pv_l1, pt_l1 = l1.alloc(Tile[f32]), l1.alloc(Tile[i32])
    noc.send(lv_l1, to=pv_l1, peer=core.remote())
    noc.send(lt_l1, to=pt_l1, peer=core.remote())
    lv, pv = unpack.dst(lv_l1), unpack.dst(pv_l1)
    lt, pt = unpack.dst(lt_l1), unpack.dst(pt_l1)
    tok = pack(where((lv > pv) | ((lv == pv) & (lt < pt)), lt, pt))
  else:
    tok = pack(local_tok)
  noc.write(tok, to=out_i[0])


# =============================================================================
# Multi-Slot Prefill Helpers (seed per-slot KV cache, conv rings, and stream)
# =============================================================================

@kernel(cores=CORES)
def prefill_last_slot(streams:Tile[f32,9,"length",NT], out:Mut[Tile[f32,9,16,NT]], live:int, slot:int):
  """Copy the last live prefill token's 5 active streams into decode slot `slot`."""
  workers = core.map(stream=5, tile=NT)
  with on(workers.active):
    r, t = workers.stream, workers.tile
    noc.write(noc.read(streams[r, live.clamp(1, streams.tiles[1]) - 1, t]), to=out[r, slot.clamp(0, 15), t])

def prefill_history_slot_kernel(hkv:int):
  @kernel(cores=2 * hkv)
  def prefill_history_slot(history:Tile[f32,"slots",2,"hkv",4](rows=8), qkv:Mut[RowMajor[f32,"padded","qkv_cols"]],
                           slot:int, *, k_t8):
    i, kv = core.id // hkv, core.id % hkv
    start = (k_t8 + core.id) * 128
    noc.write(noc.read(history[slot.clamp(0, history.tiles[0] - 1), i, kv]), to=qkv[:4, start : start + 128].as_faces(rows=8))
  return prefill_history_slot

@kernel(cores=CORES)
def prefill_kv_slot(qkv:RowMajor[f32,"padded","qkv_cols"], ring:Mut[Tile[f32,"slots",2,"hkv",4](rows=8)],
                    kv_w:Tile[f32,2,"hkv",4](rows=8), cache:Mut[Tile[bf16,"slots","hkv","blocks",2,8]],
                    base:int, live:int, slot:int, *, full, k_t8, dyn_row):
  slots, hkv = ring.tiles[0], ring.tiles[2]
  s_i = slot.clamp(0, slots - 1)
  for t, j in shard(qkv.shape[0] - 4, 2 * hkv):
    i, kv = j // hkv, j % hkv
    taps = noc.read(kv_w[i, kv])
    raw = noc.read(qkv.as_faces(rows=8)[t + 1 : t + 5, k_t8 + j])
    if full: coeff = noc.read(qkv.as_rows()[t + 4, dyn_row + 2 * i + kv // 4])
    def tap(k):
      a = unpack.dst(taps[k])
      return a + coeff.elem[kv % 4 * 4 + k] if full else a
    cur = unpack.dst(raw[3])
    noc.write(raw[3], to=ring[s_i, i, kv, (base + t) & 3], where=(t < live) & (t + 4 >= live))
    v = cur * (tap(0) + 1.)
    for k in (1, 2, 3): v = v + unpack.dst(raw[3 - k]) * tap(k)
    v = v * (1 / 3 if full else 1 / math.sqrt(5))
    ss = sfpu.sum(v * v, over=all)
    norm = where(i == 0, minimum(rsqrt(ss + 1e-12) * math.sqrt(512), 1.), rsqrt(ss / 128 + 1e-6))
    at = (base // 16 + t // 16) % cache.tiles[2]
    noc.write(pack(v * norm, dtype=bf16).as_rows(), to=cache[s_i, kv, at, i].row[t % 16], where=t < live)

@kernel(cores=CORES)
def prefill_attend_slot(qkv:RowMajor[f32,"padded","qkv_cols"], queries:RowMajor[bf16,"hq","length",128],
                        sinks:Row[f32,"hq","length"], biases:Row[f32,"hq","length",68],
                        cache:Tile[bf16,"slots","hkv","blocks",2,8], out:Mut[RowMajor[bf16,1,"length","attn_cols"]],
                        base:int, slot:int, *, global_attn, extent=1024):
  hq, length = queries.shape[0], queries.shape[1]
  s_i = slot.clamp(0, cache.tiles[0] - 1)
  row, col = tile_idx()
  for h, m in shard(hq, length // 16):
    start = m * 16
    query = noc.read(queries[h, start : start + 16])
    sink = noc.read(sinks[h, start : start + 16])
    mx, total = unpack.dst(sink.as_faces()), dst.alloc(FACE, 1.)
    o = dst.alloc(Tile[f32, 8])
    last = base.clamp(0, (1 << 24) - 1) // 16 + m
    for d in loop(last + 1 if global_attn else minimum(last + 1, extent // 16 + 1)):
      pair = noc.read(cache[s_i, h // 3, (last - d) % cache.tiles[2]], stages=4)
      bias = noc.read(biases[h, start : start + 16, minimum(d, 65)])
      dot = dst.alloc(FACE)
      for k in loop(8):
        fpu.mvmul(dot, unpack.b(query[:, 16 * k : 16 * k + 16]), unpack.a(pair[0, k], T=True), fidelity=2)
      distance = row - col + 16 * d
      valid = distance >= 0 if global_attn else (distance >= 0) & (distance < extent)
      scores = where(valid, dot * (128 ** -0.5) + unpack.dst(bias.as_faces()), -1e30)
      new = maximum(mx, sfpu.max(scores, over=cols))
      alpha, prob = exp(mx - new), exp(scores - new)
      total.set(total * alpha + sfpu.sum(prob, over=cols))
      mx.set(new)
      o *= alpha
      p = unpack.b(pack(prob, dtype=bf16))
      for i in (0, 4): fpu.mvmul(o[i : i + 4], p, unpack.a(pair[1, i : i + 4]), fidelity=2)
    gate = noc.read(qkv[start + 4 : start + 20, (hq + h) * 128 : (hq + h + 1) * 128])
    v = o / total * sigmoid(unpack.dst(gate))
    noc.write(pack(v, dtype=bf16, layout=ROW_MAJOR), to=out[0, start : start + 16, h * 128 : h * 128 + 128])

@kernel(cores=72)
def prefill_residual_slot(raw:RowMajor[f32,"padded",WIDTH], ring:Mut[Row[f32,"slots",16,4,9]],
                          taps:Row[f32,16,4,9], streams:Mut[Row[f32,9,"length",144]],
                          base:int, live:int, slot:int, row:int, *, boundary, pad=0, tp=1):
  """72-core multi-slot prefill residual with optional fused FP32 Ethernet AllReduce."""
  size = streams.tiles[1]
  s_i = slot.clamp(0, ring.tiles[0] - 1)
  c = core.id
  local = noc.read(raw[pad:, 32 * c : 32 * c + 32])
  if tp > 1:
    peer = l1.alloc(RowMajor[f32, size, 32])
    noc.send(local, to=peer, peer=core.remote())
  series = l1.alloc(RowMajor[f32, size + 4, 16])
  for sub in range(2):
    col = 2 * c + sub
    j, k = col // 9, col % 9
    noc.read(ring[s_i, j, :, k], to=series[:4].as_rows())
    for t in loop(0, size, 16):
      v_in = unpack.dst(local[t : t + 16, 16 * sub : 16 * sub + 16])
      if tp > 1: v_in = v_in + unpack.dst(peer[t : t + 16, 16 * sub : 16 * sub + 16])
      pack(v_in, to=series[t + 4 : t + 20])
    weights = noc.read(taps[j, :, k])
    w = [unpack.dst(weights[i : i + 1], bcast=Broadcast.ROW) for i in range(4)]
    for t in loop(0, size, 16):
      def value(i): return unpack.dst(series[t + 4 - i : t + 20 - i])
      v = value(0) * (w[0] + 1.)
      for i in (1, 2, 3): v = v + value(i) * w[i]
      target = streams[row.clamp(0, 8), t : t + 16, col]
      y = v * (1. / math.sqrt(5))
      if not boundary: y = y + unpack.dst(noc.read(target).as_faces())
      noc.write(pack(y).as_rows(), to=target)
    for i in loop(4):
      end = live.clamp(1, size) + 3
      # Align circular ring index to (base + t) & 3 so multi-chunk prefill & decode agree!
      pos_end = base + live.clamp(1, size) - 1
      back = (pos_end - i) & 3
      src_idx = (end - back).clamp(0, size + 3)
      noc.write(series[src_idx].as_rows(), to=ring[s_i, j, i, k])

@kernel(cores=CORES)
def zero_buf(out:Mut[Spec]):
  tiles = out.flatten().as_faces(rows=16).chunk(4)
  z = pack(dst.alloc(tiles[0].spec))
  for i in shard(tiles.tiles[0]): noc.write(z, to=tiles[i])


# =============================================================================
# InklingServer: Batched Decode (slots=1..16) + Bucketed Multi-Slot Prefill
# =============================================================================

class InklingServer:
  """Inference-server engine wrapping Inkling2Mini with bs=16 batched decode & multi-slot chunked prefill."""
  def __init__(self, *, tp:int=2, slots:int=16, max_ctx:int=2048,
               prefill_buckets:tuple[int, ...]=PREFILL_BUCKETS, offline:bool=False,
               model:Inkling2Mini|None=None, bfp8_dense:bool=False):
    assert tp in (1, 2), "tp must be 1 or 2"
    assert 1 <= slots <= 16, "slots must be in 1..16"
    self.tp, self.slots, self.max_ctx, self.offline = tp, slots, max_ctx, offline
    self.prefill_buckets = tuple(sorted(set(prefill_buckets)))
    self.model = model if model is not None else Inkling2Mini(max_ctx=max_ctx, tp=tp, offline=offline, bfp8_dense=bfp8_dense)
    self.cluster = self.model.cluster
    self.ql = self.model.ql
    self.hq, self.hkv = self.model.hq, self.model.hkv
    self.attn_splits = max(1, min(16, CORES // (slots * self.hkv)))
    self._hist_slot_fn = prefill_history_slot_kernel(self.hkv)

    # Normalize conv taps to (16, 4, 9, 1, 16) layout for uniform 16-core/72-core batched residuals
    if not offline:
      for r in self.model.ranks:
        for i in self.model.layer_ids:
          l = r.layers[i]
          if l.attn_conv.shape != (16, 4, 9, 1, 16):
            # Convert (groups, 4, width, 1, 16) -> (16, 4, 9, 1, 16) preserving tap axis 1!
            ac = l.attn_conv.numpy().transpose(1, 0, 2, 3, 4).reshape(4, 16, 9, 1, 16).transpose(1, 0, 2, 3, 4)
            l.attn_conv_16 = tt(ac, shape=(16, 4, 9, 1, 16), device=r.dev)
          else:
            l.attn_conv_16 = l.attn_conv
          if l.mlp_conv.shape != (16, 4, 9, 1, 16):
            mc = l.mlp_conv.numpy().transpose(1, 0, 2, 3, 4).reshape(4, 16, 9, 1, 16).transpose(1, 0, 2, 3, 4)
            l.mlp_conv_16 = tt(mc, shape=(16, 4, 9, 1, 16), device=r.dev)
          else:
            l.mlp_conv_16 = l.mlp_conv
          if not l.o_l1 and l.o.shape != (16, 8, 3, 24 // tp, 3, 16, 16):
            l.o_128 = l.o_prompt  # fallback for tp=1 non-L1 layers
          else:
            l.o_128 = l.o
    else:
      for r in self.model.ranks:
        for i in self.model.layer_ids:
          l = r.layers[i]
          l.attn_conv_16 = Tensor.abstract((16, 4, 9, 1, 16), f32, name=f"r{r.rank}.l{i}.ac16")
          l.mlp_conv_16 = Tensor.abstract((16, 4, 9, 1, 16), f32, name=f"r{r.rank}.l{i}.mc16")
          l.o_128 = l.o

    # Per-rank batched decode buffers & multi-slot caches
    qkv_cols = self.ql.buf_blocks * 32
    inter = 1152 // tp
    cap_b16 = 128 + 8  # max panels for 16 tokens * 8 experts = 128 experts + 8
    self.b_ranks = []
    for r in self.model.ranks:
      def alloc(shape, dtype=f32, **kwargs):
        if offline: return Tensor.abstract(shape, dtype, **kwargs)
        return Tensor.zeros(shape, dtype, device=r.dev, **kwargs)
      def mat(shape, dtype=f32): return alloc(shape, dtype, layout=ROW_MAJOR)
      caches = {}
      for i in self.model.layer_ids:
        for p in range(self.model.passes if i in self.model.loop else 1):
          ctx = max_ctx if r.layers[i].full else min(max_ctx, self.model.cfg["sliding_window_size"] + 512)
          caches[i, p] = SimpleNamespace(
            ctx=ctx,
            kv=alloc((slots, self.hkv, -(-ctx // 16), 2, 8, 16, 16), bf16),
            kv_ring=alloc((slots, 2, self.hkv, 4, 1, 8, 16), f32),
            attn_ring=alloc((slots, 16, 4, 9, 1, 16), f32),
            mlp_ring=alloc((slots, 16, 4, 9, 1, 16), f32),
          )
      self.b_ranks.append(SimpleNamespace(
        rank=r.rank, dev=r.dev, r=r, caches=caches,
        tokens_dec=alloc((16, 1, 16), i32),
        pos_dec=alloc((slots, 1, 16), i32),
        streams=alloc((9, 16, *VECTOR.shape), f32),
        x=mat((3, 16, WIDTH), bf16),
        qkv=mat((16, qkv_cols), f32),
        q_dec=alloc((slots, self.hkv, 8, 4, 16), bf16),
        r_dec=alloc((slots, self.hkv, 4, 16), bf16),
        sink_dec=alloc((slots, self.hkv, 4, 16), f32),
        attn=mat((16, self.hq * 128), bf16),
        raw=mat((20, WIDTH), f32),
        logits=mat((16, 128), f32),
        ids=alloc((16, *SCALAR.shape), i32),
        weights=alloc((16, *SCALAR.shape), f32),
        mask=alloc((16, 8, 16), bf16),
        ranks=alloc((16, 8, 16), i32),
        indices=alloc((16, *SCALAR.shape), i32),
        group=mat((cap_b16, 16, WIDTH), bf16),
        group_w=alloc((cap_b16, 16, *SCALAR.shape), f32),
        act=mat((cap_b16, 16, inter), bf16),
        parts=mat((cap_b16, 16, WIDTH), f32),
        mixed=mat((3, 2, 16, WIDTH), f32),
        normed=mat((3, 2, 16, WIDTH), bf16),
        ctrl_parts=alloc((3, 1, 8, 4, 16, 16), f32),
        hidden=alloc((3, 1, 4, 16, 16), bf16),
        gated=mat((3, 16, WIDTH), f32),
        best_v=alloc((CORES, 4, 16, 16), f32),
        best_i=alloc((CORES, 4, 16, 16), i32),
        out_i=alloc((1, 16, 16), i32),
      ))

    self._pre_bufs: dict[int, list[SimpleNamespace]] = {}
    self._pre_runs: dict[int, object] = {}
    self._dec_run = None
    self._head_run = None
    self.positions = [0] * slots

  def _prepare_b16(self, g, br, i, p, who, row):
    r, l = br.r, br.r.layers[i]
    attn = who == "akv"
    gamma = l.qkv_norms if attn else l.mlp_norm
    query = getattr(l, "attn_query" if attn else "mlp_query", None)
    if not p:
      g.launch(prepare_rows, br.streams, gamma, br.x, *([query] if query is not None else []),
               n_s=row + 1, rows=3 if attn and l.full else 1)
      return
    n = 3 if attn else 1
    first = 4 * (i - self.model.loop.start) + (0 if attn else 3)
    down = getattr(l, who + "_down").view(n, 8, 3, 12, 4, 16, 16)
    fg = getattr(l, who + "_fg").view(n, 36, 2, 4, 4, 16, 16)
    g.launch(controller_inputs, br.streams, query, r.message_queries, br.mixed, br.normed, first, n=n, n_s=row + 1)
    g.launch(controller_down, br.normed, down, br.ctrl_parts, n=n)
    g.launch(controller_reduce, br.ctrl_parts, br.hidden, n=n)
    g.launch(controller_gate, br.mixed, br.hidden, fg, br.gated, n=n)
    g.launch(prepare_rows, br.gated, gamma, br.x, n_s=n, rows=n)

  def build_decode(self, g:CommandGraph, max_pos:int|Param, live:int|Param):
    """Build one bs=16 batched decode step (body + head) across all TP ranks."""
    ql = self.ql
    for br in self.b_ranks:
      g.launch(embed_b16, br.r.embed, br.tokens_dec, br.r.embed_norm, br.streams)
    row = 0
    for p, i in self.model.stages():
      if i == self.model.loop.start:
        moves = ((2, 5), (3, 6), (7, 0), (8, 1)) if p else ((0, 7), (1, 8))
        for br in self.b_ranks: g.launch(copy_rows_b16, br.streams, moves=moves)
        row = 1
      # Attention
      boundary = i % self.model.cfg["n_layers_per_attn_res_block"] == 0
      for br in self.b_ranks:
        r, l, c = br.r, br.r.layers[i], br.caches[i, p]
        self._prepare_b16(g, br, i, p, "akv", row)
        n = l.qkv.shape[0]
        x_map = ql.inputs if l.full else (ql.inputs[:4] if p else ql.inputs[:1])
        n_src = len({src for _, src in x_map})
        g.launch(qkv_project_b16, br.x, l.qkv.view(n, 144, 2, 16, 16), br.qkv, n=n, x_map=x_map, n_src=n_src)
        g.launch(kv_prep_b16, br.qkv, l.q_scale, l.r_scale, c.kv_ring, l.kv_conv, r.tau, br.pos_dec, c.kv,
                 br.q_dec, br.r_dec, br.sink_dec, full=l.full, k_t8=ql.k_t8, r_row=ql.r_row,
                 sink_row=ql.sink_row, dyn_row=ql.dyn_row)
        g.launch(attn_decode_b16, br.q_dec, br.r_dec, br.sink_dec, br.qkv, l.rel, c.kv, br.pos_dec, br.attn,
                 max_pos, global_attn=l.full, splits=self.attn_splits)
        if l.o_l1:
          g.launch(attn_out_b16_l1, br.attn, l.o, br.raw)
        elif self.tp == 2:
          g.launch(attn_out_b16_dram, br.attn, l.o, br.raw)
        else:
          g.launch(prefill_project, br.attn.view(1, 16, self.hq * 128), l.o_prompt, br.raw, n=72, pad=4)
        g.launch(residual_b16, br.raw, c.attn_ring, l.attn_conv_16, br.streams.view(9, 16, 16, 9, 1, 16),
                 br.pos_dec, row + boundary, boundary=boundary, tp=self.tp)
      row += boundary
      # MoE MLP
      for br in self.b_ranks:
        r, l, c, s = br.r, br.r.layers[i], br.caches[i, p], br.r.s
        self._prepare_b16(g, br, i, p, "mlp", row)
        g.launch(router_b16, br.x, l.router, br.logits, in_l1=l.r_l1)
        g.launch(prefill_topk, br.logits, l.bias, br.ids, br.weights, br.mask, live, scale=self.model.cfg["route_scale"])
        g.launch(expert_scan, br.mask, s.triangle, br.ranks, s.ends)
        g.launch(expert_dispatch, br.x.view(3 * 16, WIDTH), br.ids, br.weights, br.ranks,
                 s.ends, s.plan, br.indices, br.group, br.group_w, live)
        g.launch(expert_up, br.group, l.w13, s.ends, s.plan, br.group_w, br.act)
        g.launch(expert_down, br.act, l.w2, s.ends, s.plan, br.parts)
        g.launch(expert_combine, br.parts, br.indices, br.raw)
        g.launch(residual_b16, br.raw, c.mlp_ring, l.mlp_conv_16, br.streams.view(9, 16, 16, 9, 1, 16),
                 br.pos_dec, row, boundary=False, tp=self.tp)
    self.build_head(g)

  def build_head(self, g:CommandGraph):
    for br in self.b_ranks:
      r = br.r
      g.launch(prepare_rows, br.streams, r.norm.view(1, NT, 1, 16, 16), br.x,
               r.output_query.view(1, NT, 1, 16, 16), n_s=5, rows=1)
      g.launch(unembed_b16, br.x, r.unembed.view(self.model.vocab_blk, 144, 4, 16, 16),
               br.best_v, br.best_i, cap=self.model.cfg["final_logit_softcapping"])
      g.launch(next_token_b16, br.best_v, br.best_i, br.out_i, r.vocab_offset, tp=self.tp)

  def _prefill_bufs(self, size:int) -> list[SimpleNamespace]:
    if size not in self._pre_bufs:
      tiles, cap = size // 16, 128 + size // 2
      qkv_cols, inter = self.ql.buf_blocks * 32, 1152 // self.tp
      bufs = []
      for br in self.b_ranks:
        def alloc(shape, dtype=f32, **kwargs):
          if self.offline: return Tensor.abstract(shape, dtype, **kwargs)
          return Tensor.empty(shape, dtype, device=br.dev, **kwargs)
        def mat(shape, dtype=f32): return alloc(shape, dtype, layout=ROW_MAJOR)
        bufs.append(SimpleNamespace(
          tokens=alloc((size, 1, 16), i32),
          streams=alloc((9, size, *VECTOR.shape), f32),
          x=mat((3, size, WIDTH), bf16),
          qkv=mat((size + 4, qkv_cols), f32),
          q=mat((self.hq, size, 128), bf16),
          sinks=alloc((self.hq, size, *SCALAR.shape), f32),
          bias=alloc((self.hq, size, 17, 4, 1, 16), f32),
          attn=mat((1, size, self.hq * 128), bf16),
          raw=mat((size + 4, WIDTH), f32),
          logits=mat((size, 128), f32),
          ids=alloc((size, *SCALAR.shape), i32),
          weights=alloc((size, *SCALAR.shape), f32),
          mask=alloc((size, 8, 16), bf16),
          ranks=alloc((size, 8, 16), i32),
          indices=alloc((size, *SCALAR.shape), i32),
          group=mat((cap, 16, WIDTH), bf16),
          group_w=alloc((cap, 16, *SCALAR.shape), f32),
          act=mat((cap, 16, inter), bf16),
          parts=mat((cap, 16, WIDTH), f32),
          mixed=mat((3, 2, size, WIDTH), f32),
          normed=mat((3, 2, size, WIDTH), bf16),
          ctrl_parts=alloc((3, tiles, 8, 4, 16, 16), f32),
          hidden=alloc((3, tiles, 4, 16, 16), bf16),
          gated=mat((3, size, WIDTH), f32),
        ))
      self._pre_bufs[size] = bufs
    return self._pre_bufs[size]

  def build_prefill_chunk(self, g:CommandGraph, size:int, base:int|Param, live:int|Param, slot:int|Param):
    """Build one bucketed chunk prefill graph writing directly into per-slot caches & decode stream."""
    from examples.inkling_prefill import prefill_queries
    ql = self.ql
    pbufs = self._prefill_bufs(size)
    for br, pb in zip(self.b_ranks, pbufs):
      g.launch(prefill_embed, br.r.embed, pb.tokens, br.r.embed_norm, pb.streams, 0)
    row = 0
    for p, i in self.model.stages():
      if i == self.model.loop.start:
        moves = ((2, 5), (3, 6), (7, 0), (8, 1)) if p else ((0, 7), (1, 8))
        for pb in pbufs: g.launch(prefill_copy, pb.streams, moves=moves)
        row = 1
      boundary = i % self.model.cfg["n_layers_per_attn_res_block"] == 0
      # Attention
      for br, pb in zip(self.b_ranks, pbufs):
        r, l, c = br.r, br.r.layers[i], br.caches[i, p]
        if not p:
          g.launch(prepare_rows, pb.streams, l.qkv_norms, pb.x, *([l.attn_query] if i else []),
                   n_s=row + 1, rows=3 if l.full else 1)
        else:
          first = 4 * (i - self.model.loop.start)
          g.launch(controller_inputs, pb.streams, l.attn_query, r.message_queries, pb.mixed, pb.normed, first, n=3, n_s=row + 1)
          g.launch(controller_down, pb.normed, l.akv_down.view(3, 8, 3, 12, 4, 16, 16), pb.ctrl_parts, n=3)
          g.launch(controller_reduce, pb.ctrl_parts, pb.hidden, n=3)
          g.launch(controller_gate, pb.mixed, pb.hidden, l.akv_fg.view(3, 36, 2, 4, 4, 16, 16), pb.gated, n=3)
          g.launch(prepare_rows, pb.gated, l.qkv_norms, pb.x, n_s=3, rows=3)
        n = l.qkv.shape[0]
        g.launch(prefill_project, pb.x, l.qkv.view(n, 144, 2, 16, 16), pb.qkv, n=n,
                 x_map=ql.inputs if l.full else (ql.inputs[:4] if p else ql.inputs[:1]), pad=4)
        g.launch(self._hist_slot_fn, c.kv_ring, pb.qkv, slot, k_t8=ql.k_t8)
        g.launch(prefill_kv_slot, pb.qkv, c.kv_ring, l.kv_conv, c.kv, base, live, slot,
                 full=l.full, k_t8=ql.k_t8, dyn_row=ql.dyn_row)
        g.launch(prefill_queries, pb.qkv, l.q_scale, l.r_scale, l.rel.view(16, 17, 4, 16, 16), r.tau,
                 pb.q, pb.sinks, pb.bias, base, full=l.full, r_row=ql.r_row, sink_row=ql.sink_row)
        g.launch(prefill_attend_slot, pb.qkv, pb.q, pb.sinks, pb.bias.view(self.hq, size, 68, 1, 16),
                 c.kv, pb.attn, base, slot, global_attn=l.full)
        g.launch(prefill_project, pb.attn, l.o_prompt, pb.raw, n=72, pad=4)
        g.launch(prefill_residual_slot, pb.raw, c.attn_ring, l.attn_conv_16,
                 pb.streams.view(9, size, 144, 1, 16), base, live, slot, row + boundary,
                 boundary=boundary, pad=4, tp=self.tp)
      row += boundary
      # MLP
      for br, pb in zip(self.b_ranks, pbufs):
        r, l, c, s = br.r, br.r.layers[i], br.caches[i, p], br.r.s
        if not p:
          g.launch(prepare_rows, pb.streams, l.mlp_norm, pb.x, l.mlp_query, n_s=row + 1, rows=1)
        else:
          first = 4 * (i - self.model.loop.start) + 3
          g.launch(controller_inputs, pb.streams, l.mlp_query, r.message_queries, pb.mixed, pb.normed, first, n=1, n_s=row + 1)
          g.launch(controller_down, pb.normed, l.mlp_down.view(1, 8, 3, 12, 4, 16, 16), pb.ctrl_parts, n=1)
          g.launch(controller_reduce, pb.ctrl_parts, pb.hidden, n=1)
          g.launch(controller_gate, pb.mixed, pb.hidden, l.mlp_fg.view(1, 36, 2, 4, 4, 16, 16), pb.gated, n=1)
          g.launch(prepare_rows, pb.gated, l.mlp_norm, pb.x, n_s=1, rows=1)
        g.launch(prefill_project, pb.x, l.router_prompt, pb.logits, n=8)
        g.launch(prefill_topk, pb.logits, l.bias, pb.ids, pb.weights, pb.mask, live, scale=self.model.cfg["route_scale"])
        g.launch(expert_scan, pb.mask, s.triangle, pb.ranks, s.ends)
        g.launch(expert_dispatch, pb.x.view(3 * size, WIDTH), pb.ids, pb.weights, pb.ranks,
                 s.ends, s.plan, pb.indices, pb.group, pb.group_w, live)
        g.launch(expert_up, pb.group, l.w13, s.ends, s.plan, pb.group_w, pb.act)
        g.launch(expert_down, pb.act, l.w2, s.ends, s.plan, pb.parts)
        g.launch(expert_combine, pb.parts, pb.indices, pb.raw)
        g.launch(prefill_residual_slot, pb.raw, c.mlp_ring, l.mlp_conv_16,
                 pb.streams.view(9, size, 144, 1, 16), base, live, slot, row,
                 boundary=False, pad=4, tp=self.tp)
    for br, pb in zip(self.b_ranks, pbufs):
      g.launch(prefill_last_slot, pb.streams, br.streams, live, slot)

  # ---- Inference Server Runtime Methods ----

  def _write_i32(self, t:Tensor, vals:list[int]):
    arr = np.zeros((t.shape[0], 1, 16), dtype=np.int32)
    for i, v in enumerate(vals): arr[i, 0, :] = v
    g = CommandGraph(self.cluster); g.copy(t.mem, memoryview(arr)); g.compile().run(wait=True)

  def reset_caches(self):
    g = CommandGraph(self.cluster)
    for br in self.b_ranks:
      for c in br.caches.values():
        g.launch(zero_buf, c.kv.view(-1, 16, 16))
        g.launch(zero_buf, c.kv_ring.view(-1, 16, 16))
        g.launch(zero_buf, c.attn_ring.view(-1, 16, 16))
        g.launch(zero_buf, c.mlp_ring.view(-1, 16, 16))
    g.compile().run(wait=True)
    self.positions = [0] * self.slots

  def _plan_chunks(self, n_tokens:int) -> list[tuple[int, int, int]]:
    chunks, base, rem = [], 0, n_tokens
    desc = sorted(self.prefill_buckets, reverse=True)
    while rem > 0:
      b = self.prefill_buckets[0]
      for cand in desc:
        if rem >= cand // 2:
          b = cand; break
      live = min(b, rem)
      chunks.append((base, b, live))
      base += live; rem -= live
    return chunks

  def _ensure_compiled(self, buckets:list[int]|tuple[int, ...]=()):
    if self._dec_run is None:
      g = CommandGraph(self.cluster)
      self.build_decode(g, Param("max_pos", "i"), Param("live", "i"))
      self._dec_run = g.compile()
    if self._head_run is None:
      g = CommandGraph(self.cluster)
      self.build_head(g)
      self._head_run = g.compile()
    for b in buckets:
      if b not in self._pre_runs:
        g = CommandGraph(self.cluster)
        self.build_prefill_chunk(g, b, Param("base", "i"), Param("live", "i"), Param("slot", "i"))
        self._pre_runs[b] = g.compile()

  def prefill_slot(self, tokens:list[int], slot:int=0) -> int:
    """Prefill one prompt into `slot` using bucketed chunks, updating `self.positions[slot]`."""
    plan = self._plan_chunks(len(tokens))
    self._ensure_compiled([b for _, b, _ in plan])
    for base, b, live in plan:
      chunk = tokens[base : base + live]
      for pb in self._pre_bufs[b]:
        self._write_i32(pb.tokens, chunk)
      self._pre_runs[b].run({"base": base, "live": live, "slot": slot}, wait=True)
    self.positions[slot] = len(tokens)
    return len(tokens)

  def sample_head(self) -> list[int]:
    """Run LM head on current decode streams and return per-slot winning token IDs."""
    self._ensure_compiled()
    self._head_run.run(wait=True)
    return [int(x) for x in self.b_ranks[0].out_i.numpy()[0, :self.slots, 0]]

  def decode_step(self, tokens:list[int], positions:list[int]|None=None, *, active:int|None=None) -> list[int]:
    """Run one batched decode step for up to `slots` sequences and return next token IDs."""
    self._ensure_compiled()
    n_act = self.slots if active is None else active
    pos = self.positions if positions is None else positions
    tok_pad = [tokens[b] if b < len(tokens) else 0 for b in range(16)]
    pos_pad = [pos[b] if b < len(pos) else 0 for b in range(self.slots)]
    for br in self.b_ranks:
      self._write_i32(br.tokens_dec, tok_pad)
      self._write_i32(br.pos_dec, pos_pad)
    self._dec_run.run({"max_pos": max(pos_pad), "live": n_act}, wait=True)
    out = [int(x) for x in self.b_ranks[0].out_i.numpy()[0, :n_act, 0]]
    if positions is None:
      for b in range(n_act): self.positions[b] += 1
    return out

  def generate(self, prompts:list[list[int]], max_new_tokens:int) -> tuple[list[list[int]], dict]:
    """Prefill 1..slots prompts and run batched decode for `max_new_tokens` steps."""
    assert 1 <= len(prompts) <= self.slots
    self.reset_caches()
    plans = [self._plan_chunks(len(p)) for p in prompts]
    self._ensure_compiled(sorted({b for pl in plans for _, b, _ in pl}))

    t_pre0 = time.perf_counter()
    tot_pre = sum(len(p) for p in prompts)
    for slot, p in enumerate(prompts):
      self.prefill_slot(p, slot=slot)
    t_pre = time.perf_counter() - t_pre0

    first = self.sample_head()
    gen = [[first[b]] for b in range(len(prompts))]
    step_ts = []
    for _ in range(max_new_tokens - 1):
      cur_toks = [gen[b][-1] for b in range(len(prompts))]
      t0 = time.perf_counter()
      nxt = self.decode_step(cur_toks, active=len(prompts))
      step_ts.append(time.perf_counter() - t0)
      for b in range(len(prompts)): gen[b].append(nxt[b])

    med_ms = float(np.median(step_ts[1:] or step_ts)) * 1e3 if step_ts else 0.0
    stats = dict(
      batch=len(prompts), prefill_tokens=tot_pre, prefill_s=t_pre, prefill_tok_s=tot_pre / max(t_pre, 1e-9),
      decode_ms=med_ms, decode_tok_s=len(prompts) * 1e3 / max(med_ms, 1e-9),
      per_user_tok_s=1e3 / max(med_ms, 1e-9),
    )
    return gen, stats


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--check", action="store_true", help="offline trace & compile check")
  ap.add_argument("--verify", action="store_true", help="verify batched decode against single-stream decode")
  ap.add_argument("--bench", action="store_true", help="benchmark batched decode across batch sizes 1, 4, 8, 16")
  ap.add_argument("--tp", type=int, default=2, choices=(1, 2))
  ap.add_argument("--slots", type=int, default=16)
  ap.add_argument("--bfp8", action="store_true", help="quantize QKV and unembed to BFP8 on-device")
  ap.add_argument("--max-ctx", type=int, default=1024)
  ap.add_argument("--tokens", type=int, default=24)
  args = ap.parse_args()

  if args.check:
    t0 = time.perf_counter()
    srv = InklingServer(tp=args.tp, slots=args.slots, max_ctx=args.max_ctx, offline=True, bfp8_dense=args.bfp8)
    g_dec = CommandGraph(l1_limit=srv.model.l1_floor)
    srv.build_decode(g_dec, Param("max_pos", "i"), Param("live", "i"))
    g_pre = CommandGraph(l1_limit=srv.model.l1_floor)
    srv.build_prefill_chunk(g_pre, 128, Param("base", "i"), Param("live", "i"), Param("slot", "i"))
    peak_d = max((l.prog.l1_end for l in g_dec.launches if l.prog), default=0)
    peak_p = max((l.prog.l1_end for l in g_pre.launches if l.prog), default=0)
    print(f"Offline serve compile OK (tp={args.tp}, slots={args.slots}, bfp8={args.bfp8}) in {time.perf_counter()-t0:.2f}s: "
          f"decode {len(g_dec.launches)} launches (peak {peak_d:#x}), prefill-128 {len(g_pre.launches)} launches (peak {peak_p:#x}), "
          f"floor {srv.model.l1_floor:#x}", flush=True)
    return

  enc = load_tokenizer()
  srv = InklingServer(tp=args.tp, slots=args.slots, max_ctx=args.max_ctx, bfp8_dense=args.bfp8)

  if args.verify:
    prompts_txt = [
      "The capital of France is",
      "In mathematics, the Pythagorean theorem states that in a right triangle,",
      "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
      "The three primary colors in additive RGB color space are",
    ]
    prompts = [enc.encode(p, allowed_special="all") for p in prompts_txt]
    gen, stats = srv.generate(prompts, 16)
    print(f"\nBatched verify (tp={args.tp}, B={len(prompts)}): prefill {stats['prefill_tok_s']:.1f} tok/s, "
          f"decode {stats['decode_ms']:.2f} ms/step ({stats['decode_tok_s']:.1f} agg tok/s, {stats['per_user_tok_s']:.1f} tok/s/user)")
    for i, (p, g_toks) in enumerate(zip(prompts_txt, gen)):
      ref = list(srv.model.generate(prompts[i], 16))
      matches = sum(a == b for a, b in zip(ref, g_toks))
      print(f"  slot {i} (match {matches}/16): {p!r} -> {enc.decode(g_toks)!r}")
    return

  if args.bench:
    distinct_prompts = [
      "The capital of France is",
      "In mathematics, the Pythagorean theorem states that",
      "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
      "The three primary colors in additive RGB color space are",
      "Photosynthesis is the biological process by which plants convert",
      "In 1969, NASA successfully landed the Apollo 11 mission on",
      "The speed of light in a vacuum is approximately",
      "A hash table provides average O(1) lookup time by mapping",
      "Shakespeare wrote the tragedy Hamlet around the year",
      "Quantum entanglement is a physical phenomenon that occurs when",
      "The Pacific Ocean is the largest and deepest of Earth",
      "To bake sourdough bread from scratch, you first need a",
      "In general relativity, gravity is described as the curvature of",
      "The Japanese art of paper folding is traditionally known as",
      "TCP ensures reliable ordered delivery of bytes over IP by",
      "Mitochondria are often referred to as the powerhouses of the",
    ]
    for b in [x for x in (1, 4, 8, 16) if x <= args.slots]:
      ps = [enc.encode(distinct_prompts[i % len(distinct_prompts)], allowed_special="all") for i in range(b)]
      gen, st = srv.generate(ps, args.tokens)
      print(f"tp={args.tp}  B={b:2d}  decode={st['decode_ms']:6.2f} ms/step  "
            f"agg={st['decode_tok_s']:6.1f} tok/s  per-user={st['per_user_tok_s']:5.1f} tok/s  "
            f"sample0={enc.decode(gen[0][:8])!r}", flush=True)

if __name__ == "__main__": main()
