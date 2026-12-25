"""Chunked Inkling prefill (TP=1 and TP=2 over 2x400G Ethernet).
2D-multicast dense GEMMs, multi-block L1-reused grouped MoE experts, and fused Ethernet AllReduce + sconv residual."""
from __future__ import annotations
import math
from types import SimpleNamespace
from tinybh import (Broadcast, L1, Mut, Row, RowMajor, Spec, Tensor, Tile, ROW_MAJOR, all_cores, bf16, bfp4, bfp8, blocks,
                    cols, coord, core, dst, exp, f32, fpu, grid_2d, i32, kernel, l1, loop, maximum, minimum, noc, on, pack,
                    rect, rows, rsqrt, scalar, sfpu, shard, sigmoid, tanh, tile_idx, unpack, where)
from examples.inkling import (CORES, NT, SCALAR, VECTOR, WIDTH, Cache, KVHistory, Queries, Streams, clip, inv_rms, mix,
                              select, topk8)

FACE = Tile[f32, 1]
Prompt = Tile[f32, 9, "length", NT]
Ends = L1[Row[i32, 8]]
Plan = L1[Row[i32, CORES]]
Indices = Row[i32, "length"]
Weights = Row[f32, "capacity", 16]
Grouped = RowMajor[bf16, "capacity", 16, WIDTH]
Activations = RowMajor[bf16, "capacity", 16, "inter"]
Parts = RowMajor[f32, "capacity", 16, WIDTH]
Raw = RowMajor[f32, "padded", WIDTH]
History = Row[f32, "groups", 4, "width"]
Mixed = RowMajor[f32, 3, 2, "length", WIDTH]
Normed = RowMajor[bf16, 3, 2, "length", WIDTH]
CtrlParts = Tile[f32, 3, "tiles", 8, 4]
Hidden = Tile[bf16, 3, "tiles", 4]
QKV = RowMajor[f32, "padded", "qkv_cols"]
QueriesByHead = RowMajor[bf16, "hq", "length", 128]
Sinks = Row[f32, "hq", "length"]

@kernel(cores=CORES)
def prefill_topk(logits:RowMajor[f32,"length",128], bias:L1[Tile[f32,1](rows=8)], ids:Mut[Indices],
                 weights:Mut[Row[f32,"length"]], mask:Mut[Tile[bf16,"length"](rows=8)], live:int, *, scale):
  for t in shard(ids.tiles[0]):
    expert, wt = l1.alloc(Row[i32]), l1.alloc(SCALAR)
    acc = unpack.dst(noc.read(logits[t]).as_faces(rows=8))
    key = topk8(acc, bias, expert, wt, scale)
    noc.write(expert, to=ids[t])
    noc.write(wt, to=weights[t])
    noc.write(pack(where((key < -1e20) & (t < live), 1., 0.), dtype=bf16), to=mask[t])

@kernel(cores=CORES)
def expert_scan(mask:Tile[bf16,"length"](rows=8), triangle:Tile[bf16,1], ranks:Mut[Tile[i32,"length"](rows=8)], ends:Mut[Ends]):
  """64-core (8x8) butterfly parallel prefix sum for exclusive panel ends and 1-based expert ranks."""
  groups, tiles = 8, mask.tiles[0] // 16
  P = 8 if tiles >= 8 and tiles % 8 == 0 else 4 if tiles >= 4 and tiles % 4 == 0 else 1
  chunk = tiles // P
  totals = l1.alloc(Row[f32, groups])
  acc_r = l1.alloc(SCALAR)
  excl_r = l1.alloc(SCALAR)
  peer_r = l1.alloc(SCALAR)
  if P > 1:
    vals = l1.alloc(Tile[f32, chunk])
    excl_f = l1.alloc(FACE)
    active = (core.x < P) & (core.y >= 2)
    with on(active):
      p, g = core.x, core.y - 2
      tri = noc.read(triangle, multicast=rect(0, 2, P, 8, root=coord(0, 2), noc=0))
      prev = dst.alloc(FACE)
      for c in loop(chunk):
        m = p * chunk + c
        flags = noc.read(mask.chunk(16)[m].row[g], stages=2).as_faces()
        v = dst.alloc(FACE, prev)
        fpu.mvmul(v, unpack.b(tri), unpack.a(flags))
        pack(v, to=vals[c])
        prev.set(v.bcast(Broadcast.ROW, row=15))
      pack(sfpu.sum(prev, over=rows) / 16, to=acc_r)
      pack(dst.alloc(SCALAR), to=excl_r)
      for step in ((1, 2, 4) if P == 8 else (1, 2)):
        noc.send(acc_r, to=peer_r, peer=coord(p ^ step, core.y))
        pack(unpack.dst(acc_r) + unpack.dst(peer_r), to=acc_r)
        with on((p & step) != 0):
          pack(unpack.dst(excl_r) + unpack.dst(peer_r), to=excl_r)
      pack(dst.alloc(FACE, unpack.dst(excl_r, bcast=Broadcast.ROW)), to=excl_f)
      for c in loop(chunk):
        m = p * chunk + c
        out_v = unpack.dst(vals[c]) + unpack.dst(excl_f)
        noc.write(pack(out_v.cast(i32)).as_rows(), to=ranks.chunk(16)[m].row[g])
    noc.gather(acc_r, to=totals[(core.y - 2).clamp(0, 7)], root=coord(0, 0), where=(core.x == 0) & (core.y >= 2))
  else:
    tri = noc.read(triangle)
    with on(core.id < groups):
      prev = dst.alloc(FACE)
      for m in loop(tiles):
        flags = noc.read(mask.chunk(16)[m].row[core.id]).as_faces()
        values = dst.alloc(FACE, prev)
        fpu.mvmul(values, unpack.b(tri), unpack.a(flags))
        noc.write(pack(values.cast(i32)).as_rows(), to=ranks.chunk(16)[m].row[core.id])
        prev.set(values.bcast(Broadcast.ROW, row=15))
      pack(sfpu.sum(prev, over=rows) / 16, to=acc_r)
    noc.gather(acc_r, to=totals[core.id.clamp(0, 7)], root=coord(0, 0), where=core.id < groups)
  with on(core.id == 0):
    tri0 = noc.read(triangle)
    prefix = dst.alloc(SCALAR)
    for i in loop(groups):
      pages = ((unpack.dst(totals[i]).cast(i32) + 15) >> 4).cast(f32)
      partial = dst.alloc(SCALAR)
      fpu.mvmul(partial, unpack.b(pack(pages, dtype=bf16)), unpack.a(tri0, T=True))
      pack((prefix + partial).cast(i32), to=ends[i])
      prefix += sfpu.sum(pages, over=all)
  noc.broadcast(ends, group=all_cores())

def _expert_batch(cap_p:int) -> int:
  return 4 if cap_p >= 384 else 2 if cap_p > 160 else 1

@kernel(cores=CORES)
def expert_dispatch(x:RowMajor[bf16,"rows",WIDTH], ids:Indices, weights:Row[f32,"length"],
                    ranks:Tile[i32,"length"](rows=8), ends:Ends, plan:Mut[Plan], indices:Mut[Indices],
                    grouped:Mut[Grouped], group_w:Mut[Weights], live:int):
  """Build B-panel super-panel schedule in plan and scatter tokens into expert bins."""
  cap_p = grouped.shape[0]
  B = _expert_batch(cap_p)
  capacity = cap_p * 16
  if B == 1:
    limits = unpack.dst(ends.as_faces(rows=8))
    panel_ids = dst.alloc(Row[i32])
    for j in range((cap_p + CORES - 1) // CORES):
      e = sfpu.sum(where(limits <= core.id + CORES * j, 1., 0.), over=all)
      panel_ids.set_lane(j, e.cast(i32))
    noc.gather(pack(panel_ids), to=plan[core.id], root=coord(0, 0))
    noc.broadcast(plan, group=all_cores())
  else:
    shift_b = 3 if B == 8 else 2 if B == 4 else 1
    row, col = tile_idx()
    tri_t = pack(dst.alloc(Tile[f32], where(row <= col, 1., 0.)), dtype=bf16)
    with on(core.id == 0):
      prefix = dst.alloc(SCALAR)
      for g in loop(8):
        prev_row = dst.alloc(Row[i32])
        prev_row.set_lane(0, where(g == 0, 0, ends[maximum(g - 1, 0)].elem[15]))
        for k in loop(1, 16): prev_row.set_lane(k, ends[g].elem[k - 1])
        cnt = unpack.dst(ends[g]) - prev_row
        chunks = ((cnt + (B - 1)) >> shift_b).cast(f32)
        partial = dst.alloc(SCALAR)
        fpu.mvmul(partial, unpack.b(pack(chunks, dtype=bf16)), unpack.a(tri_t))
        pack((prefix + partial).cast(i32), to=plan[g])
        prefix += sfpu.sum(chunks, over=all)
    noc.broadcast(plan[:8], group=all_cores())
    ch_limits = unpack.dst(plan[:8].as_faces(rows=8))
    max_sp = 128 + cap_p // B
    sp_ids = dst.alloc(Row[i32])
    with on(core.id < 128):
      for j in range((max_sp + 127) // 128):
        e = sfpu.sum(where(ch_limits <= core.id + 128 * j, 1., 0.), over=all)
        sp_ids.set_lane(j, e.cast(i32))
    noc.gather(pack(sp_ids), to=plan[8 + core.id.clamp(0, 127)], root=coord(0, 0), where=core.id < 128)
    noc.broadcast(plan[8:136], group=all_cores())
  for t in loop(core.id, live.clamp(0, ids.tiles[0]), CORES):
    r_idx = minimum(t, ids.tiles[0]-1)
    tokens = noc.read(x[r_idx], stages=2)
    rank, chosen, wt = (noc.read(a[r_idx], stages=2) for a in (ranks, ids, weights))
    slots = dst.alloc(Row[i32])
    for j in loop(8):
      e = scalar(chosen.elem[j], clamp=(0, 127))
      end = scalar(ends.elem[e], clamp=(0, cap_p))
      slot = (16 * end - scalar(rank.elem[e], clamp=(1, ids.tiles[0]))).clamp(0, capacity-1)
      noc.write(tokens, to=grouped[slot // 16, slot % 16])
      noc.write(pack(dst.alloc(SCALAR, wt.elem[j])), to=group_w[slot // 16, slot % 16])
      slots.set_lane(j, slot)
    noc.write(pack(slots), to=indices[r_idx])

_MOE_ROW_W = (12, 12, 12, 14, 16, 18, 20, 22, 24, 25)
_MOE_ROW_BASE = (0, 168, 336, 504, 700, 924, 1176, 1456, 1764, 2076)
_MOE_W_TOT = 2401

def _moe_row_range(total):
  rw = select(core.y, tuple(enumerate(_MOE_ROW_W)))
  rb = select(core.y, tuple(enumerate(_MOE_ROW_BASE)))
  w_lo = rb + core.x * rw
  return (total * w_lo) // _MOE_W_TOT, (total * (w_lo + rw)) // _MOE_W_TOT

def super_expert_jobs(ends, plan, capacity, jobs, B, *, row_weighted=False, fast_id=False):
  cid = where(core.y >= 8, (9 - core.y) * 13 + core.x, 26 + (7 - core.y) * 14 + core.x) if fast_id else core.id
  if B == 1:
    panels = scalar(ends.elem[127], clamp=(0, capacity))
    it = loop(*_moe_row_range(panels * jobs)) if row_weighted else loop(cid, panels * jobs, CORES)
    for job in it:
      p = minimum(job // jobs, capacity - 1)
      expert = scalar(plan[p % CORES].elem[p // CORES], clamp=(0, 127))
      yield p, 1, expert, job % jobs
    return
  total_sp = scalar(plan[7].elem[15], clamp=(0, capacity))
  it = loop(*_moe_row_range(total_sp * jobs)) if row_weighted else loop(cid, total_sp * jobs, CORES)
  for job in it:
    sp = minimum(job // jobs, capacity - 1)
    expert = scalar(plan[8 + (sp & 127)].elem[sp >> 7], clamp=(0, 127))
    prev_e = maximum(expert - 1, 0)
    c_start = where(expert == 0, 0, scalar(plan[:8].elem[prev_e], clamp=(0, capacity)))
    p_start = where(expert == 0, 0, scalar(ends.elem[prev_e], clamp=(0, capacity)))
    p_end = scalar(ends.elem[expert], clamp=(0, capacity))
    p0 = (p_start + (sp - c_start) * B).clamp(0, capacity - 1)
    p_cnt = (p_end - p0).clamp(1, B)
    yield p0, p_cnt, expert, job % jobs

@kernel(cores=CORES)
def expert_up(x:Grouped, W:Tile[bfp4 | bfp8,128,2,"n_blk",144,4], ends:Ends, plan:Plan, weights:Weights, act:Mut[Spec]):
  """Full-K L1-resident B-panel grouped MoE gate+up (B=1,2,4): reads X once per 9 N-blocks, zero g/u L1 accumulators."""
  cap_p, n_blk = x.shape[0], W.tiles[2]
  B = _expert_batch(cap_p)
  fid = 1 if W.dtype is bfp4 else 2
  act_tiled = act.layout is not ROW_MAJOR
  x_c4 = x.chunk(64, axis=-1)
  act_c = act.chunk(4, axis=-1) if act_tiled else act.chunk(64, axis=-1)
  dummy_p = cap_p - 1 - (core.id & 7)
  nb_grp = 9 if n_blk % 9 == 0 else 3 if n_blk % 3 == 0 else 1
  if B == 4 and n_blk > 9:
    # TP=1 has 264 KiB L1 budget (vs 330 KiB on TP=2): use slabbed 4-tile path (~215 KiB peak L1).
    nb_grp = 3 if n_blk % 3 == 0 else 1
    slab = 16 if W.dtype is bfp4 else 12
    slab4 = slab // 4
    g_buf = l1.alloc(Tile[f32, nb_grp, 4, 4])
    u_buf = l1.alloc(Tile[f32, nb_grp, 4, 4])
    xs_t = l1.alloc(Tile[bf16, 4, slab4, 4])
    xs_tv = xs_t.axes(4, slab)
    for p0, p_cnt, expert, grp in super_expert_jobs(ends, plan, cap_p, n_blk // nb_grp, 4, fast_id=True):
      p0_c = minimum(p0, cap_p - 4)
      for span4 in blocks(36, slab4):
        span = slice(span4.start * 4, span4.stop * 4)
        xs_rm = noc.read(x_c4[p0_c : p0_c + 4, :, span4], stages=2)
        for b in range(4):
          for k4 in loop(slab4): pack(unpack.dst(xs_rm[b, :, k4]), to=xs_t[b, k4])
        for j in loop(nb_grp):
          nb = grp * nb_grp + j
          wg = noc.read(W[expert, 0, nb, span], stages=2)
          wu = noc.read(W[expert, 1, nb, span], stages=2)
          ag = dst.alloc(Tile[f32, 4, 4], stages=2)
          for k in loop(slab): fpu.mvmul(ag, unpack.b(xs_tv[:, k]), unpack.a(wg[k], T=True), fidelity=fid)
          pack(ag, to=g_buf[j], add=span4.start > 0)
          au = dst.alloc(Tile[f32, 4, 4], stages=2)
          for k in loop(slab): fpu.mvmul(au, unpack.b(xs_tv[:, k]), unpack.a(wu[k], T=True), fidelity=fid)
          pack(au, to=u_buf[j], add=span4.start > 0)
      wt = noc.read(weights[p0_c : p0_c + 4]).as_faces()
      for b in loop(4):
        wt_b = unpack.dst(wt[b])
        dst_p = where(b < p_cnt, p0 + b, dummy_p).clamp(0, cap_p - 1)
        for j in loop(nb_grp):
          nb = grp * nb_grp + j
          g, u = unpack.dst(g_buf[j, b]), unpack.dst(u_buf[j, b])
          v = tanh(g / 4.) * (tanh(u / 25.) * wt_b) * sigmoid(g) * 100.
          if act_tiled: noc.write(pack(v, dtype=bf16), to=act_c[dst_p, nb])
          else: noc.write(pack(v, dtype=bf16, layout=ROW_MAJOR), to=act_c[dst_p, :, nb])
    return
  w_span = 12 if W.dtype is bfp4 else 8
  w_stages = 3 if W.dtype is bfp4 else 2
  x_blk = 9
  xs_t = l1.alloc(Tile[bf16, B, 36, 4] if B > 1 else Tile[bf16, 36, 4])
  xs_tv = xs_t.axes(B, 144) if B > 1 else xs_t.axes(144)
  g_tmp = l1.alloc(Tile[f32, B, 4] if B > 1 else Tile[f32, 4])
  for p0, p_cnt, expert, grp in super_expert_jobs(ends, plan, cap_p, n_blk // nb_grp, B, fast_id=True):
    p0_c = minimum(p0, cap_p - B)
    if B == 1:
      for sp4 in blocks(36, x_blk):
        xs_rm = noc.read(x_c4[p0, :, sp4])
        for k4 in loop(x_blk): pack(unpack.dst(xs_rm[:, k4]), to=xs_t[sp4.start + k4])
      wt_b = unpack.dst(noc.read(weights[p0]).as_faces())
    else:
      for b in loop(B):
        for sp4 in blocks(36, x_blk):
          xs_rm = noc.read(x_c4[p0_c + b, :, sp4])
          for k4 in loop(x_blk): pack(unpack.dst(xs_rm[:, k4]), to=xs_t[b, sp4.start + k4])
      wt = noc.read(weights[p0_c : p0_c + B]).as_faces()
    for j in loop(nb_grp):
      nb = grp * nb_grp + j
      ag = dst.alloc(Tile[f32, B, 4] if B > 1 else Tile[f32, 4])
      for span in blocks(144, w_span):
        wg = noc.read(W[expert, 0, nb, span], stages=w_stages)
        for k in loop(span.length):
          xb = xs_tv[span.start + k] if B == 1 else xs_tv[:, span.start + k]
          fpu.mvmul(ag, unpack.b(xb), unpack.a(wg[k], T=True), fidelity=fid)
      pack(ag, to=g_tmp)
      au = dst.alloc(Tile[f32, B, 4] if B > 1 else Tile[f32, 4])
      for span in blocks(144, w_span):
        wu = noc.read(W[expert, 1, nb, span], stages=w_stages)
        for k in loop(span.length):
          xb = xs_tv[span.start + k] if B == 1 else xs_tv[:, span.start + k]
          fpu.mvmul(au, unpack.b(xb), unpack.a(wu[k], T=True), fidelity=fid)
      if B == 1:
        g = unpack.dst(g_tmp)
        v = tanh(g / 4.) * (tanh(au / 25.) * wt_b) * sigmoid(g) * 100.
        if act_tiled: noc.write(pack(v, dtype=bf16), to=act_c[p0, nb])
        else: noc.write(pack(v, dtype=bf16, layout=ROW_MAJOR), to=act_c[p0, :, nb])
      else:
        for b in range(B):
          wt_b = unpack.dst(wt[b])
          dst_p = where(b < p_cnt, p0 + b, dummy_p).clamp(0, cap_p - 1)
          g = unpack.dst(g_tmp[b])
          v = tanh(g / 4.) * (tanh(au[b] / 25.) * wt_b) * sigmoid(g) * 100.
          if act_tiled: noc.write(pack(v, dtype=bf16), to=act_c[dst_p, nb])
          else: noc.write(pack(v, dtype=bf16, layout=ROW_MAJOR), to=act_c[dst_p, :, nb])

@kernel(cores=CORES)
def expert_down(act:Spec, W:Tile[bfp4 | bfp8,128,36,"inter_t",4], ends:Ends, plan:Plan, parts:Mut[Spec]):
  """Coalesced B-panel grouped MoE down (B=1,2,4): 18-block (2.3 KiB/row) contiguous DRAM writes + single-burst W."""
  cap_p, inter_t = act.shape[0], W.tiles[2]
  B = _expert_batch(cap_p)
  fid = 1 if W.dtype is bfp4 else 2
  act_tiled = act.layout is not ROW_MAJOR
  dummy_p = cap_p - 1 - (core.id & 7)
  if act_tiled:
    nb_grp = 18 if inter_t <= 36 else 9
    parts_cg = parts.chunk(nb_grp * 64, axis=-1)
    out_grp = l1.alloc(RowMajor[parts.dtype, B, 16, nb_grp * 64] if B > 1 else RowMajor[parts.dtype, 16, nb_grp * 64])
    out_grp_c = out_grp.chunk(64, axis=-1)
    for p0, p_cnt, expert, grp in super_expert_jobs(ends, plan, cap_p, 36 // nb_grp, B):
      p0_c = minimum(p0, cap_p - B)
      xs = noc.read(act[p0] if B == 1 else act[p0_c : p0_c + B])
      for j in loop(nb_grp):
        nb = grp * nb_grp + j
        acc = dst.alloc(Tile[f32, B, 4] if B > 1 else Tile[f32, 4], stages=2)
        if inter_t <= 36:
          w = noc.read(W[expert, nb], stages=3 if W.dtype is bfp4 else 2)
          for k in loop(inter_t):
            xb = xs[k] if B == 1 else xs[:, k]
            fpu.mvmul(acc, unpack.b(xb), unpack.a(w[k], T=True), fidelity=fid)
        else:
          for span in blocks(inter_t, 12):
            w = noc.read(W[expert, nb, span], stages=2)
            for k in loop(span.length):
              xb = xs[span.start + k] if B == 1 else xs[:, span.start + k]
              fpu.mvmul(acc, unpack.b(xb), unpack.a(w[k], T=True), fidelity=fid)
        if B == 1: pack(acc, to=out_grp_c[:, j])
        else:
          for b in range(B): pack(acc[b], to=out_grp_c[b, :, j])
      if B == 1: noc.write(out_grp, to=parts_cg[p0, :, grp])
      else:
        for b in loop(B):
          noc.write(out_grp[b], to=parts_cg[where(b < p_cnt, p0 + b, dummy_p).clamp(0, cap_p - 1), :, grp])
    return
  nb_grp = 6
  parts_c = parts.chunk(64, axis=-1)
  act_c = act.chunk(16, axis=-1)
  xs_t = l1.alloc(Tile[bf16, inter_t, B] if B > 1 else Tile[bf16, inter_t])
  for p0, p_cnt, expert, grp in super_expert_jobs(ends, plan, cap_p, 36 // nb_grp, B):
    p0_c = minimum(p0, cap_p - B)
    if B == 1:
      xs_rm = noc.read(act_c[p0])
      for k in loop(inter_t): pack(unpack.dst(xs_rm[:, k]), to=xs_t[k])
    else:
      xs_rm = noc.read(act_c[p0_c : p0_c + B])
      for b in range(B):
        for k in loop(inter_t): pack(unpack.dst(xs_rm[b, :, k]), to=xs_t[k, b])
    for j in loop(nb_grp):
      nb = grp * nb_grp + j
      acc = dst.alloc(Tile[f32, B, 4] if B > 1 else Tile[f32, 4], stages=2)
      for span in blocks(inter_t, 12):
        w = noc.read(W[expert, nb, span], stages=4)
        for k in loop(span.length):
          fpu.mvmul(acc, unpack.b(xs_t[span.start + k]), unpack.a(w[k], T=True), fidelity=fid)
      if B == 1: noc.write(pack(acc, dtype=parts.dtype, layout=ROW_MAJOR), to=parts_c[p0, :, nb])
      else:
        out_l1 = pack(acc, dtype=parts.dtype, layout=ROW_MAJOR).chunk(16)
        for b in loop(B):
          noc.write(out_l1[b], to=parts_c[where(b < p_cnt, p0 + b, dummy_p).clamp(0, cap_p - 1), :, nb])

@kernel(cores=CORES)
def expert_combine(parts:Spec, indices:Indices, raw:Mut[Raw]):
  """Coalesced full-row pipelined expert combine: reads indices once & bursts full 9-tile rows with stages=2."""
  src, target = parts.flatten(0, 1).as_faces(), raw.as_faces()
  for t in shard(indices.tiles[0]):
    slots = noc.read(indices[t])
    acc0 = dst.alloc(Tile[f32, 5])
    acc1 = dst.alloc(Tile[f32, 4])
    for j in loop(8):
      slot = scalar(slots.elem[j], clamp=(0, src.tiles[0] - 1))
      row_l1 = noc.read(src[slot], stages=2)
      acc0 += unpack.dst(row_l1[:5])
      acc1 += unpack.dst(row_l1[5:])
    noc.write(pack(acc0), to=target[t + 4, :5])
    noc.write(pack(acc1), to=target[t + 4, 5:])

@kernel(cores=CORES)
def expert_combine_t(parts:Spec, indices:Indices, raw:Mut[Tile[bf16 | f32,"mt",144]]):
  """Fast-row coalesced tiled expert combine: 4.5 KiB full-row bursts (mt>=32) or 1.5 KiB bursts -> tiled raw."""
  src = parts.flatten(0, 1).as_faces()
  mt = raw.tiles[0]
  raw_g = raw.chunk(16, axis=-1)
  fast_id = where(core.y >= 8, (9 - core.y) * 13 + core.x, 26 + (7 - core.y) * 14 + core.x)
  out_t = l1.alloc(Tile[raw.dtype, 16])
  if mt >= 32:
    rm_buf = l1.alloc(RowMajor[f32, 16, WIDTH])
    rm_c = rm_buf.chunk(16, axis=-1)
    for m in loop(fast_id, mt, CORES):
      m_c = minimum(m, mt - 1)
      slots_m = noc.read(indices[m_c * 16 : m_c * 16 + 16])
      for r in loop(16):
        acc0 = dst.alloc(Tile[f32, 5])
        acc1 = dst.alloc(Tile[f32, 4])
        for j in loop(8):
          slot = scalar(slots_m[r].elem[j], clamp=(0, src.tiles[0] - 1))
          row_l1 = noc.read(src[slot], stages=2)
          acc0 += unpack.dst(row_l1[:5])
          acc1 += unpack.dst(row_l1[5:])
        pack(acc0, to=rm_buf[r].as_faces()[:5])
        pack(acc1, to=rm_buf[r].as_faces()[5:])
      for g in loop(9):
        for k in loop(16): pack(unpack.dst(rm_c[:, g * 16 + k]), to=out_t[k])
        noc.write(out_t, to=raw_g[m_c, g])
  else:
    src3 = src.chunk(3, axis=-1)
    rm_buf = l1.alloc(RowMajor[f32, 16, 768])
    rm_c = rm_buf.chunk(16, axis=-1)
    for job in loop(fast_id, mt * 3, CORES):
      m_c = minimum(job // 3, mt - 1)
      g3 = job % 3
      slots_m = noc.read(indices[m_c * 16 : m_c * 16 + 16])
      for r in loop(16):
        acc = dst.alloc(Tile[f32, 3])
        for j in loop(8):
          slot = scalar(slots_m[r].elem[j], clamp=(0, src.tiles[0] - 1))
          acc += unpack.dst(noc.read(src3[slot, g3], stages=2))
        pack(acc, to=rm_buf[r].as_faces())
      for sg in loop(3):
        for k in loop(16): pack(unpack.dst(rm_c[:, sg * 16 + k]), to=out_t[k])
        noc.write(out_t, to=raw_g[m_c, g3 * 3 + sg])

@kernel(cores=CORES)
def prefill_embed_t(table:Tile[bf16,"vocab",NT], tokens:Row[i32,"ctx"], gamma:VECTOR,
                    streams:Mut[Tile[f32,9,"mt",144]], base:int):
  """Embed tokens into native 16x16 tiled residual stream Tile[f32, 9, mt, 144]."""
  mt, last = streams.tiles[1], tokens.tiles[0] - 1
  gl = noc.read(gamma, multicast=all_cores())
  out_l1 = l1.alloc(Tile[f32, 144])
  for m in shard(mt):
    for r in loop(16):
      idx = minimum(base.clamp(0, last) + m * 16 + r, last)
      tok = scalar(noc.read(tokens[idx]).elem[0], clamp=(0, table.tiles[0] - 1))
      v = unpack.dst(noc.read(table[tok]))
      y = pack(v * inv_rms(v) * unpack.dst(gl)).as_rows()
      for k in loop(144): pack(unpack.dst(y[k]), to=out_l1[k].row[r])
    noc.write(out_l1, to=streams[0, m])

@kernel(cores=CORES)
def prefill_copy_t(streams:Mut[Tile[f32,9,"mt",144]], *, moves):
  sv = streams.chunk(4, axis=-1)
  for m, blk in shard(streams.tiles[1], 36):
    for a, b in moves: noc.write(noc.read(sv[a, m, blk], stages=2), to=sv[b, m, blk])

@kernel(cores=CORES)
def prefill_last_t(streams:Tile[f32,9,"mt",144], out:Mut[Streams], live:int):
  idx = live.clamp(1, streams.tiles[1] * 16) - 1
  m_i, r_i = idx // 16, idx % 16
  workers = core.map(stream=5, tile=NT)
  with on(workers.active):
    r, t = workers.stream, workers.tile
    buf = l1.alloc(Row[f32, 16])
    for k in loop(16): noc.read(streams[r, m_i, t * 16 + k].row[r_i], to=buf[k])
    noc.write(buf.as_faces()[0], to=out[r, t])

def _grp32_coords():
  """Map 128 cores (y<8 all 14 cols = 28 groups; y in {8,9}, x<8 = 4 groups) into 32 groups of 4."""
  active = (core.y < 8) | (core.x < 8)
  y0 = (core.y // 4) * 4
  kp = where(core.y < 8, core.y % 4, (core.y - 8) * 2 + (core.x & 1))
  grp_id = where(core.y < 8, core.x * 2 + (core.y // 4), 28 + (core.x // 2))
  return active, y0, kp, grp_id

def _ar4_peer(step, kp, y0):
  if step == 1:
    return coord(where(core.y < 8, core.x, core.x ^ 1), where(core.y < 8, core.y ^ 1, core.y))
  return coord(core.x, where(core.y < 8, core.y ^ 2, core.y ^ 1))

def _allreduce4_1(buf, peer, kp, y0):
  for step in (1, 2):
    noc.send(buf, to=peer, peer=_ar4_peer(step, kp, y0))
    pack(unpack.dst(buf) + unpack.dst(peer), to=buf)

def _mix_ksplit_norms(s_l1, n_cur, inv_l1, buf_arr, buf_peer, kp, y0):
  """Precompute per-stream inverse RMS once (shared across all j queries)."""
  for i in loop(n_cur):
    ss = dst.alloc(Tile[f32])
    for kb in loop(9):
      x4 = unpack.dst(s_l1[i, kb])
      ss += sfpu.sum(x4 * x4, over=(0, cols))
    pack(ss, to=buf_arr[i])
  noc.send(buf_arr, to=buf_peer, peer=_ar4_peer(1, kp, y0))
  for i in loop(n_cur): pack(unpack.dst(buf_arr[i]) + unpack.dst(buf_peer[i]), to=buf_arr[i])
  noc.send(buf_arr, to=buf_peer, peer=_ar4_peer(2, kp, y0))
  for i in loop(n_cur):
    pack(rsqrt((unpack.dst(buf_arr[i]) + unpack.dst(buf_peer[i])) * (1.0 / WIDTH) + 1e-6), to=inv_l1[i])

def _mix_ksplit_query(s_l1, inv_l1, n_max, n_cur, qv_j, out_l1, buf_arr, buf_peer, kp, y0):
  """4-way K-split 1-pass query mix reusing precomputed inv_l1[i] + 2-hop butterfly AllReduce on dot only."""
  sc_l1 = l1.alloc(Tile[f32, n_max])
  w_l1 = l1.alloc(Tile[f32, n_max])
  for i in loop(n_cur):
    dot = dst.alloc(Tile[f32])
    for kb in loop(9):
      dot += sfpu.sum(unpack.dst(s_l1[i, kb]) * unpack.dst(qv_j[kb]), over=(0, cols))
    pack(dot, to=buf_arr[i])
  noc.send(buf_arr, to=buf_peer, peer=_ar4_peer(1, kp, y0))
  for i in loop(n_cur): pack(unpack.dst(buf_arr[i]) + unpack.dst(buf_peer[i]), to=buf_arr[i])
  noc.send(buf_arr, to=buf_peer, peer=_ar4_peer(2, kp, y0))
  mx = dst.alloc(Tile[f32], -1e30)
  for i in loop(n_cur):
    sc_v = (unpack.dst(buf_arr[i]) + unpack.dst(buf_peer[i])) * unpack.dst(inv_l1[i]) * (1.0 / math.sqrt(WIDTH))
    pack(sc_v, to=sc_l1[i])
    mx.set(maximum(mx, sc_v))
  mx_l1 = pack(mx)
  tot = dst.alloc(Tile[f32])
  for i in loop(n_cur):
    e = exp(unpack.dst(sc_l1[i]) - unpack.dst(mx_l1))
    pack(e, to=w_l1[i])
    tot += e
  inv_tot = pack(1.0 / tot)
  for i in loop(n_cur):
    pack(unpack.dst(w_l1[i]) * unpack.dst(inv_tot) * unpack.dst(inv_l1[i]), to=w_l1[i])
  ss_out = dst.alloc(Tile[f32])
  for kb in loop(9):
    acc = dst.alloc(Tile[f32, 4])
    for i in loop(n_cur):
      acc += unpack.dst(s_l1[i, kb]) * unpack.dst(w_l1[i])
    pack(acc, to=out_l1[kb])
    ss_out += sfpu.sum(acc * acc, over=(0, cols))
  return ss_out

@kernel(cores=CORES)
def prepare_rows_t(streams:Tile[f32,"ns_buf","mt",144], gamma:Tile[f32,"norms",NT],
                   x_t:Mut[Tile[bf16,3,"mt",144]], x_rm:Mut[RowMajor[bf16,3,"length",WIDTH]],
                   queries:Queries=None, *, n_s, rows, write_rm=False):
  """128-core (32 groups x 4) K-split 1-pass Mix + RMSNorm: 1 wave @ 512, 2 waves @ 1024, hoisted stream norms."""
  mt = streams.tiles[1]
  sv = streams.chunk(4, axis=-1)
  xv = x_t.chunk(4, axis=-1)
  if write_rm:
    xrm_v = x_rm.chunk(16, axis=1).chunk(64, axis=-1)
  active, y0, kp, grp_id = _grp32_coords()
  with on(active):
    b0 = kp * 9
    n_waves = (mt + 31) // 32
    row_mcast = rect(0, core.y, 14, 1, root=coord(core.y % 14, core.y), noc=0)
    g_src = gamma.as_rows().chunk(4, axis=-1)
    g_all = l1.alloc(Row[f32, rows, 9, 4])
    with on(core.y < 8): noc.read(g_src[:rows, b0 : b0 + 9], to=g_all, multicast=row_mcast)
    with on(core.y >= 8): noc.read(g_src[:rows, b0 : b0 + 9], to=g_all)
    if queries is not None:
      q_src = queries.as_rows().chunk(4, axis=-1)
      q_all = l1.alloc(Row[f32, rows, 9, 4])
      with on(core.y < 8): noc.read(q_src[:rows, b0 : b0 + 9], to=q_all, multicast=row_mcast)
      with on(core.y >= 8): noc.read(q_src[:rows, b0 : b0 + 9], to=q_all)
      s_l1 = l1.alloc(Tile[f32, n_s, 9, 4])
      inv_arr = l1.alloc(Tile[f32, n_s])
      buf_arr = l1.alloc(Tile[f32, n_s])
      buf_peer = l1.alloc(Tile[f32, n_s])
    src_l1 = l1.alloc(Tile[f32, 9, 4])
    ss_p = l1.alloc(Tile[f32])
    ss_peer = l1.alloc(Tile[f32])
    inv_l1 = l1.alloc(Tile[f32])
    for wv in loop(n_waves):
      m = wv * 32 + grp_id
      m_c = minimum(m, mt - 1) if mt % 32 else m
      m_ok = (m < mt) if mt % 32 else None
      if queries is not None:
        for i in loop(n_s):
          noc.read(sv[i, m_c, b0 : b0 + 9], to=s_l1[i])
        _mix_ksplit_norms(s_l1, n_s, inv_arr, buf_arr, buf_peer, kp, y0)
      for j in loop(rows):
        if queries is None:
          noc.read(sv[j, m_c, b0 : b0 + 9], to=src_l1)
          ss_out = dst.alloc(Tile[f32])
          for kb in loop(9):
            d4 = unpack.dst(src_l1[kb])
            ss_out += sfpu.sum(d4 * d4, over=(0, cols))
        else:
          ss_out = _mix_ksplit_query(s_l1, inv_arr, n_s, n_s, q_all[j], src_l1, buf_arr, buf_peer, kp, y0)
        pack(ss_out, to=ss_p)
        _allreduce4_1(ss_p, ss_peer, kp, y0)
        pack(rsqrt(unpack.dst(ss_p) * (1.0 / WIDTH) + 1e-6), to=inv_l1)
        for kb in loop(9):
          v4 = unpack.dst(src_l1[kb]) * unpack.dst(inv_l1) * unpack.dst(g_all[j, kb])
          noc.write(pack(v4, dtype=bf16), to=xv[j, m_c, b0 + kb], where=m_ok)
          if write_rm:
            noc.write(pack(v4, dtype=bf16, layout=ROW_MAJOR), to=xrm_v[j, m_c, :, b0 + kb], where=m_ok)

@kernel(cores=CORES)
def prefill_project_t(x: Tile[bf16, "sources", "mt", "kt"], w: Tile[bf16 | bfp8, "n", "kt", "width"],
                      out: Mut[Spec], *, x_map=((0, 0),), pad=0, slab=16):
  """Native 16x16 tiled 2D-multicast prefill GEMM on a regular rect: zero RowMajor unpack, 4x2 double-buffered Dst."""
  mt, kt = x.tiles[1], x.tiles[2]
  N, _, width = w.tiles
  M = mt * 16
  n_src = len({r for _, r in x_map})
  w_t = w.dtype is bfp8
  out_tiled = out.layout is not ROW_MAJOR
  mh = 4 if mt >= 32 and mt % 4 == 0 else 2 if mt >= 16 and mt % 2 == 0 else 1
  mb = mt // mh
  rows_g = 8 if mb % 8 == 0 else min(mb, 8)
  m_waves = (mb + rows_g - 1) // rows_g
  xv = x.axes(x.tiles[0], mb, mh, kt)
  target = out.axes(mb, mh, N, width) if out_tiled else out[pad : pad + M].chunk(16 * mh).chunk(width * 16, axis=-1)
  x_stages = 2 if mh * slab * 512 * 3 > 112 * 1024 else 3

  def run_slice_rn2(src_idx, n_count, map_fn):
    nb_p = (n_count + 1) // 2
    cols_g = min(14, nb_p)
    n_waves = (nb_p + cols_g - 1) // cols_g
    buf = l1.alloc(Tile[f32, 2, mh, width])
    with on((core.x < cols_g) & (core.y < rows_g)):
      share_x = rect(0, core.y, cols_g, 1, root=coord(core.y % cols_g, core.y), noc=0)
      share_w = rect(core.x, 0, 1, rows_g, root=coord(core.x, (core.x + 1) % rows_g), noc=1)
      for nw in loop(n_waves):
        jg = nw * cols_g + core.x
        idx0 = minimum(jg * 2, n_count - 1)
        idx1 = minimum(jg * 2 + 1, n_count - 1)
        jobs_r = (map_fn(idx0), map_fn(idx1))
        for mw in loop(m_waves):
          m = minimum(mw * rows_g + core.y, mb - 1)
          m_ok = (mw * rows_g + core.y) < mb
          for span in blocks(kt, slab):
            w0 = noc.read(w[jobs_r[0], span], multicast=share_w, stages=2)
            w1 = noc.read(w[jobs_r[1], span], multicast=share_w, stages=2)
            xs = noc.read(xv[src_idx, m, :, span], multicast=share_x, stages=x_stages)
            for r, wr in ((0, w0), (1, w1)):
              acc = dst.alloc(Tile[f32, mh, width], stages=2)
              for k in loop(span.length):
                fpu.mvmul(acc, unpack.b(xs[:, k]), unpack.a(wr[k], T=w_t), fidelity=2)
              pack(acc, to=buf[r], add=span.start > 0)
          for r in range(2):
            w_cond = m_ok & (jg * 2 + r < n_count)
            if out_tiled:
              if out.dtype is f32: noc.write(buf[r], to=target[m, :, jobs_r[r]], where=w_cond)
              else: noc.write(pack(unpack.dst(buf[r]), dtype=out.dtype), to=target[m, :, jobs_r[r]], where=w_cond)
            else:
              noc.write(pack(unpack.dst(buf[r]), layout=ROW_MAJOR), to=target[m, :, jobs_r[r]], where=w_cond)

  def run_slice_rn1(src_idx, n0, n_count):
    cols_g = min(14, n_count)
    n_waves = (n_count + cols_g - 1) // cols_g
    with on((core.x < cols_g) & (core.y < rows_g)):
      share_x = rect(0, core.y, cols_g, 1, root=coord(core.y % cols_g, core.y), noc=0)
      share_w = rect(core.x, 0, 1, rows_g, root=coord(core.x, (core.x + 1) % rows_g), noc=1)
      for nw in loop(n_waves):
        j = nw * cols_g + core.x
        job = minimum(n0 + j, n0 + n_count - 1)
        j_ok = j < n_count
        for mw in loop(m_waves):
          m = minimum(mw * rows_g + core.y, mb - 1)
          m_ok = (mw * rows_g + core.y) < mb
          acc = dst.alloc(Tile[f32, mh, width], stages=2)
          for span in blocks(kt, slab):
            ws = noc.read(w[job, span], multicast=share_w, stages=3)
            xs = noc.read(xv[src_idx, m, :, span], multicast=share_x, stages=x_stages)
            for k in loop(span.length):
              fpu.mvmul(acc, unpack.b(xs[:, k]), unpack.a(ws[k], T=w_t), fidelity=2)
          if out_tiled:
            noc.write(pack(acc, dtype=out.dtype), to=target[m, :, job], where=m_ok & j_ok)
          else:
            noc.write(pack(acc, layout=ROW_MAJOR), to=target[m, :, job], where=m_ok & j_ok)

  if n_src == 1:
    if N >= 28: run_slice_rn2(0, N, lambda i: i)
    else: run_slice_rn1(0, 0, N)
  else:
    b_k, b_v, b_r = x_map[1][0], x_map[2][0], x_map[3][0]
    kv_n = b_v - b_k
    r_end = x_map[4][0] if len(x_map) > 4 else N
    has_dyn = len(x_map) > 4
    run_slice_rn2(0, b_k + (r_end - b_r), lambda i: where(i < b_k, i, b_r + (i - b_k)))
    for s_i in loop(2):
      if has_dyn:
        run_slice_rn2(1 + s_i, kv_n + 1, lambda i: where(i < kv_n, b_k + s_i * kv_n + i, r_end + s_i))
      else:
        run_slice_rn2(1 + s_i, kv_n, lambda i: b_k + s_i * kv_n + i)

def _res_sconv_body(sum_l1, prev_tile, ring_l1, ring, taps, streams, live, row, boundary,
                    c_grp, m_grp, chunk_m, mt, width, *, coal_old=True):
  size = mt * 16
  col0 = c_grp * 9
  m0 = m_grp * chunk_m
  r_row = row.clamp(0, 8)
  end_m = (live.clamp(1, size) - 1) // 16
  is_last_grp = (end_m >= m0) & (end_m < m0 + chunk_m)
  end_loc = (live.clamp(1, size) - 1 - m0 * 16 + 16).clamp(16, 16 + chunk_m * 16 - 1)
  streams_c = streams.chunk(9, axis=-1)
  if (not boundary) and coal_old:
    old_s = l1.alloc(Tile[f32, chunk_m, 9])
    for mi in loop(chunk_m):
      noc.read(streams_c[r_row, m0 + mi, c_grp], to=old_s[mi])
  series = l1.alloc(RowMajor[f32, 16 + chunk_m * 16, 16])
  for k in loop(9):
    col = col0 + k
    j, kk = col // width, col % width
    with on(m_grp == 0):
      for ri in range(4): pack(unpack.dst(ring_l1[k, ri]), to=series[12 + ri].as_rows())
    with on(m_grp != 0): pack(unpack.dst(prev_tile[k]), to=series[:16])
    for mi in loop(chunk_m):
      pack(unpack.dst(sum_l1[mi, k]), to=series[16 + mi * 16 : 32 + mi * 16])
    weights = noc.read(taps[j, :, kk])
    w = [unpack.dst(weights[i : i + 1], bcast=Broadcast.ROW) for i in range(4)]
    for mi in loop(chunk_m):
      t = mi * 16
      def value(i): return unpack.dst(series[t + 16 - i : t + 32 - i])
      v = value(0) * (w[0] + 1.)
      for i in (1, 2, 3): v = v + value(i) * w[i]
      y = v * (1. / math.sqrt(5))
      if not boundary:
        if coal_old: y = y + unpack.dst(old_s[mi, k])
        else: y = y + unpack.dst(noc.read(streams[r_row, m0 + mi, col], stages=2))
      pack(y, to=sum_l1[mi, k])
    for slot in loop(4):
      last = (end_loc - (end_loc - slot) % 4).clamp(12, 16 + chunk_m * 16 - 1)
      noc.write(series[last].as_rows(), to=ring[j, slot, kk], where=is_last_grp)
  for mi in loop(chunk_m):
    noc.write(sum_l1[mi], to=streams_c[r_row, m0 + mi, c_grp])

def _make_residual_t(m_splits:int, tp:int):
  @kernel(cores=16 * m_splits)
  def _residual_t(raw:Tile[bf16 | f32,"mt",144], ring:Mut[History], taps:History,
                  streams:Mut[Tile[f32,9,"mt",144]], live:int, row:int, *, boundary):
    mt, width = streams.tiles[1], ring.tiles[2]
    chunk_m = mt // m_splits
    workers = core.map(c_grp=16, m_grp=m_splits)
    c_grp, m_grp = workers.c_grp, workers.m_grp
    next_peer = workers.at(m_grp=(m_grp + 1) & (m_splits - 1))
    m0 = m_grp * chunk_m
    col0 = c_grp * 9
    raw_c = raw.chunk(9, axis=-1)
    ring_l1 = l1.alloc(Row[f32, 9, 4])
    with on(m_grp == 0):
      for k in loop(9):
        col = col0 + k
        noc.read(ring[col // width, :, col % width], to=ring_l1[k])
    sum_l1 = l1.alloc(Tile[f32, chunk_m, 9])
    prev_tile = l1.alloc(Tile[f32, 9])
    if tp == 2:
      if raw.dtype is f32:
        peer_all = l1.alloc(Tile[f32, chunk_m, 9])
        for mi in loop(chunk_m): noc.read(raw_c[m0 + mi, c_grp], to=sum_l1[mi])
        noc.send(sum_l1, to=peer_all, peer=core.remote())
        for mi in loop(chunk_m):
          pack(unpack.dst(sum_l1[mi, 0:4]) + unpack.dst(peer_all[mi, 0:4]), to=sum_l1[mi, 0:4])
          pack(unpack.dst(sum_l1[mi, 4:8]) + unpack.dst(peer_all[mi, 4:8]), to=sum_l1[mi, 4:8])
          pack(unpack.dst(sum_l1[mi, 8]) + unpack.dst(peer_all[mi, 8]), to=sum_l1[mi, 8])
      else:
        peer = l1.alloc(Tile[raw.dtype, 9], stages=2)
        for mi in loop(chunk_m):
          loc = noc.read(raw_c[m0 + mi, c_grp], stages=2)
          noc.send(loc, to=peer, peer=core.remote())
          pack(unpack.dst(loc[0:4]) + unpack.dst(peer[0:4]), to=sum_l1[mi, 0:4])
          pack(unpack.dst(loc[4:8]) + unpack.dst(peer[4:8]), to=sum_l1[mi, 4:8])
          pack(unpack.dst(loc[8]) + unpack.dst(peer[8]), to=sum_l1[mi, 8])
    else:
      if raw.dtype is f32:
        for mi in loop(chunk_m): noc.read(raw_c[m0 + mi, c_grp], to=sum_l1[mi])
      else:
        for mi in loop(chunk_m):
          loc = noc.read(raw_c[m0 + mi, c_grp], stages=2)
          pack(unpack.dst(loc[0:4]), to=sum_l1[mi, 0:4])
          pack(unpack.dst(loc[4:8]), to=sum_l1[mi, 4:8])
          pack(unpack.dst(loc[8]), to=sum_l1[mi, 8])
    noc.send(sum_l1[chunk_m - 1], to=prev_tile, peer=next_peer)
    # Hard happens-before barrier: all 16 m_grp==0 ring reads arrive at root before any core writes ring.
    ack = l1.alloc(Row[f32, 16])
    noc.gather(ring_l1[0, 0], to=ack[c_grp], root=coord(0, 0), where=m_grp == 0)
    sync_r = l1.alloc(SCALAR)
    with on(core.id == 0): pack(unpack.dst(ack[0]), to=sync_r)
    noc.broadcast(sync_r, group=all_cores())
    _res_sconv_body(sum_l1, prev_tile, ring_l1, ring, taps, streams, live, row, boundary,
                    c_grp, m_grp, chunk_m, mt, width, coal_old=(chunk_m <= 8 or tp == 2))
  _residual_t.__name__ = f"prefill_residual_{'tp2_' if tp == 2 else ''}t_{16 * m_splits}"
  return _residual_t

_RES_T = {(ms, tp): _make_residual_t(ms, tp) for ms in (4, 8) for tp in (1, 2)}

@kernel(cores=CORES)
def controller_inputs_t(streams:Tile[f32,9,"mt",144], queries:Queries, msg_queries:Tile[f32,48,NT],
                        mixed:Mut[Tile[bf16 | f32,3,2,"mt",144]], normed:Mut[Tile[bf16,3,2,"mt",144]],
                        first:int, *, n, n_s):
  """128-core (32 groups x 4) K-split 1-pass tiled controller inputs: hoisted norms + exact n_cur loops."""
  mt = streams.tiles[1]
  sv = streams.chunk(4, axis=-1)
  mv = mixed.chunk(4, axis=-1)
  nv = normed.chunk(4, axis=-1)
  f0 = first.clamp(0, 47)
  n_max = max(n_s, 2)
  active, y0, kp, grp_id = _grp32_coords()
  with on(active):
    b0 = kp * 9
    n_waves = (mt + 31) // 32
    q_dram = queries.as_rows().chunk(4, axis=-1)
    mq_dram = msg_queries.as_rows().chunk(4, axis=-1)
    qpv = l1.alloc(Row[f32, 2, n, 9, 4])
    for j in loop(n):
      noc.read(q_dram[j % queries.tiles[0], b0 : b0 + 9], to=qpv[0, j])
      noc.read(mq_dram[minimum(f0 + j, 47), b0 : b0 + 9], to=qpv[1, j])
    s_l1 = l1.alloc(Tile[f32, n_max, 9, 4])
    inv_arr = l1.alloc(Tile[f32, n_max])
    buf_arr = l1.alloc(Tile[f32, n_max])
    buf_peer = l1.alloc(Tile[f32, n_max])
    for i in loop(n_max): pack(dst.alloc(Tile[f32]), to=buf_arr[i])
    buf_l1 = l1.alloc(Tile[f32, 9, 4])
    norm_l1 = l1.alloc(Tile[bf16, 9, 4])
    ss_p = l1.alloc(Tile[f32])
    ss_peer = l1.alloc(Tile[f32])
    inv_l1 = l1.alloc(Tile[f32])
    for wv in loop(n_waves):
      m = wv * 32 + grp_id
      m_c = minimum(m, mt - 1) if mt % 32 else m
      m_ok = (m < mt) if mt % 32 else None
      for src_i in loop(2):
        n_cur = where(src_i == 0, n_s, 2)
        for i in loop(n_cur):
          s_idx = where(src_i == 0, minimum(i, n_s - 1), 5 + minimum(i, 1))
          noc.read(sv[s_idx, m_c, b0 : b0 + 9], to=s_l1[i])
        _mix_ksplit_norms(s_l1, n_cur, inv_arr, buf_arr, buf_peer, kp, y0)
        for j in loop(n):
          ss = _mix_ksplit_query(s_l1, inv_arr, n_max, n_cur, qpv[src_i, j], buf_l1, buf_arr, buf_peer, kp, y0)
          pack(ss, to=ss_p)
          _allreduce4_1(ss_p, ss_peer, kp, y0)
          pack(rsqrt(unpack.dst(ss_p) * (1.0 / WIDTH) + 1e-6), to=inv_l1)
          if mixed.dtype is f32:
            noc.write(buf_l1, to=mv[j, src_i, m_c, b0 : b0 + 9], where=m_ok)
          else:
            for kb in loop(9): pack(unpack.dst(buf_l1[kb]), to=norm_l1[kb])
            noc.write(norm_l1, to=mv[j, src_i, m_c, b0 : b0 + 9], where=m_ok)
          for kb in loop(9):
            pack(unpack.dst(buf_l1[kb]) * unpack.dst(inv_l1), to=norm_l1[kb])
          noc.write(norm_l1, to=nv[j, src_i, m_c, b0 : b0 + 9], where=m_ok)

@kernel(cores=CORES)
def controller_down_t(normed:Tile[bf16,3,2,"mt",144], w:Tile[bf16,"n",8,3,12,4], hidden:Mut[Hidden]):
  """Fused tiled 2D-multicast controller_down + 3-hop butterfly L1 K-reduce: reads w once, zero ctrl_parts DRAM."""
  n, mt = w.tiles[0], normed.tiles[2]
  mh = 4 if mt >= 16 and mt % 4 == 0 else 1
  mb = mt // mh
  rows_g = min(mb, 8)
  nv = normed.axes(3, 2, mb, mh, 144)
  hv = hidden.axes(3, mb, mh, 4)
  with on((core.x < 8) & (core.y < rows_g)):
    kp = core.x
    src_i = kp // 4
    k0 = (kp % 4) * 36
    share_w = rect(core.x, 0, 1, rows_g, root=coord(core.x, core.x % rows_g), noc=1)
    part_l1 = l1.alloc(Tile[f32, mh, 4])
    peer_l1 = l1.alloc(Tile[f32, mh, 4])
    out_h = l1.alloc(Tile[bf16, mh, 4])
    for j in loop(n):
      for mw in loop(mb // rows_g):
        m_b = mw * rows_g + core.y
        acc = dst.alloc(Tile[f32, mh, 4], stages=2)
        for o in loop(3):
          wt = noc.read(w[j, kp, o], multicast=share_w, stages=2)
          xs = noc.read(nv[j, src_i, m_b, :, k0 + o * 12 : k0 + (o + 1) * 12], stages=2)
          for i in loop(12):
            fpu.mvmul(acc, unpack.b(xs[:, i]), unpack.a(wt[i]), fidelity=2)
        pack(acc, to=part_l1)
        for step in (1, 2, 4):
          noc.send(part_l1, to=peer_l1, peer=coord(kp ^ step, core.y))
          for r in loop(mh): pack(unpack.dst(part_l1[r]) + unpack.dst(peer_l1[r]), to=part_l1[r])
        with on(kp == 0):
          for r in loop(mh): pack(unpack.dst(part_l1[r]), to=out_h[r])
          noc.write(out_h, to=hv[j, m_b])

@kernel(cores=CORES)
def controller_gate_norm_t(mixed:Tile[bf16 | f32,3,2,"mt",144], hidden:Hidden, w:Tile[bf16,"n",36,2,4,4],
                           gamma:Tile[f32,"norms",NT], x_t:Mut[Tile[bf16,3,"mt",144]],
                           x_rm:Mut[RowMajor[bf16,3,"length",WIDTH]], *, write_rm=False):
  """128-core (32 groups x 4) fused controller_gate + RMSNorm: 1 wave @ 512, 2 waves @ 1024."""
  n, mt = w.tiles[0], mixed.tiles[2]
  mv = mixed.chunk(4, axis=-1)
  xv = x_t.chunk(4, axis=-1)
  if write_rm:
    xrm_v = x_rm.chunk(16, axis=1).chunk(64, axis=-1)
  active, y0, kp, grp_id = _grp32_coords()
  with on(active):
    b0 = kp * 9
    n_waves = (mt + 31) // 32
    share_w = rect(0, core.y, 14, 1, root=coord(core.y % 14, core.y), noc=1)
    row_mcast = rect(0, core.y, 14, 1, root=coord(core.y % 14, core.y), noc=0)
    g_src = gamma.as_rows().chunk(4, axis=-1)
    gv = l1.alloc(Row[f32, n, 9, 4])
    with on(core.y < 8): noc.read(g_src[:n, b0 : b0 + 9], to=gv, multicast=row_mcast)
    with on(core.y >= 8): noc.read(g_src[:n, b0 : b0 + 9], to=gv)
    wt = l1.alloc(Tile[bf16, 2, 4, 4])
    v_l1 = l1.alloc(Tile[f32, 9, 4])
    ss_p = l1.alloc(Tile[f32])
    ss_peer = l1.alloc(Tile[f32])
    inv_l1 = l1.alloc(Tile[f32])
    for j in loop(n):
      for wv in loop(n_waves):
        m = wv * 32 + grp_id
        m_c = minimum(m, mt - 1) if mt % 32 else m
        m_ok = (m < mt) if mt % 32 else None
        h = noc.read(hidden[j, m_c])
        ss = dst.alloc(Tile[f32])
        for kb in loop(9):
          with on(core.y < 8): noc.read(w[j, b0 + kb], to=wt, multicast=share_w)
          with on(core.y >= 8): noc.read(w[j, b0 + kb], to=wt)
          f, g = dst.alloc(Tile[f32, 4]), dst.alloc(Tile[f32, 4])
          for k in loop(4):
            b = unpack.b(h[k])
            fpu.mvmul(f, b, unpack.a(wt[0, k]), fidelity=2)
            fpu.mvmul(g, b, unpack.a(wt[1, k]), fidelity=2)
          a = unpack.dst(noc.read(mv[j, 0, m_c, b0 + kb], stages=2))
          z = unpack.dst(noc.read(mv[j, 1, m_c, b0 + kb], stages=2))
          v = (1. - tanh(f)) * a + tanh(g) * z
          pack(v, to=v_l1[kb])
          ss += sfpu.sum(v * v, over=(0, cols))
        pack(ss, to=ss_p)
        _allreduce4_1(ss_p, ss_peer, kp, y0)
        pack(rsqrt(unpack.dst(ss_p) * (1.0 / WIDTH) + 1e-6), to=inv_l1)
        for kb in loop(9):
          y4 = unpack.dst(v_l1[kb]) * unpack.dst(inv_l1) * unpack.dst(gv[j, kb])
          noc.write(pack(y4, dtype=bf16), to=xv[j, m_c, b0 + kb], where=m_ok)
          if write_rm:
            noc.write(pack(y4, dtype=bf16, layout=ROW_MAJOR), to=xrm_v[j, m_c, :, b0 + kb], where=m_ok)

@kernel(cores=CORES)
def prefill_kv_t(qkv:QKV, ring:Mut[KVHistory], kv_w:KVHistory, cache:Mut[Cache], base:int, live:int, *,
                 full, k_t8, dyn_row, m_off=0, m_len=None, update_ring=True):
  """16-token vectorized tiled KV sconv + norm: reads kv_w once, bursts 20-row qkv, writes 8-tile cache blocks."""
  hkv = ring.tiles[1]
  mt = (qkv.shape[0] - 4) // 16
  if m_len is None: m_len = mt
  max_blk = cache.tiles[1]
  base_blk = base.clamp(0, (1 << 24) - 1) // 16
  _, col = tile_idx()
  w_all = noc.read(kv_w, multicast=all_cores()).as_rows().axes(2, hkv, 4, 8)
  qkv_128 = qkv.chunk(128, axis=-1)
  qkv_16 = qkv.chunk(16, axis=-1)
  v_l1 = l1.alloc(Tile[f32, 8])
  out_bf = l1.alloc(Tile[bf16, 8])
  if full: dyn_k = l1.alloc(Tile[f32, 4])
  for j, m_loc in shard(2 * hkv, m_len):
    m = m_off + m_loc
    i, kv = j // hkv, j % hkv
    raw20 = noc.read(qkv_128[m * 16 : m * 16 + 20, k_t8 + j], stages=2).chunk(16, axis=-1)
    if full:
      dc = noc.read(qkv_16[m * 16 + 4 : m * 16 + 20, dyn_row + 2 * i + kv // 4])
      dt = unpack.dst(dc)
      for k in range(4):
        pack(sfpu.sum(where(col == ((kv % 4) * 4 + k), dt, 0.), over=cols), to=dyn_k[k])
    ss = dst.alloc(Tile[f32])
    for d in loop(8):
      w0 = unpack.dst(w_all[i, kv, 0, d], bcast=Broadcast.ROW) + 1.
      if full: w0 = w0 + unpack.dst(dyn_k[0])
      v = unpack.dst(raw20[4:20, d]) * w0
      for k in (1, 2, 3):
        wk = unpack.dst(w_all[i, kv, k, d], bcast=Broadcast.ROW)
        if full: wk = wk + unpack.dst(dyn_k[k])
        v = v + unpack.dst(raw20[4 - k : 20 - k, d]) * wk
      v = v * (1. / 3. if full else 1. / math.sqrt(5))
      pack(v, to=v_l1[d])
      ss += sfpu.sum(v * v, over=cols)
    norm_t = where(i == 0, minimum(rsqrt(ss + 1e-12) * math.sqrt(512), 1.), rsqrt(ss * (1.0 / 128.) + 1e-6))
    norm_l1 = pack(norm_t)
    for half in range(2):
      d0 = half * 4
      pack(unpack.dst(v_l1[d0 : d0 + 4]) * unpack.dst(norm_l1), to=out_bf[d0 : d0 + 4])
    at = (base_blk + m) % max_blk
    noc.write(out_bf, to=cache[kv, at, i], where=(m * 16) < live)
  if update_ring:
    with on(core.id < 2 * hkv):
      j = core.id
      i, kv = j // hkv, j % hkv
      end = live.clamp(1, mt * 16) + 3
      for slot in loop(4):
        last = (end - (end - slot) % 4).clamp(0, mt * 16 + 3)
        noc.write(noc.read(qkv.as_faces(rows=8)[last, k_t8 + j]), to=ring[i, kv, slot])

@kernel(cores=CORES)
def prefill_qr_prep_t(qkv:QKV, q_scale:Tile[f32,"hq"](rows=8), r_scale:Row[f32,"hq"],
                      tau:Row[f32,"ctx"], q_t:Mut[Tile[bf16,"hq","mt",8]],
                      sinks_t:Mut[Tile[f32,"hq","mt"]], r_t:Mut[RowMajor[bf16,"hq","length",16]],
                      base:int, *, full, r_row, sink_row):
  """16-token tiled Q/r/sink prep: writes tiled Q & sinks + contiguous 16x16 RowMajor r_t (zero row-scatter)."""
  hq, mt = q_t.tiles[0], q_t.tiles[1]
  length = mt * 16
  max_blk = tau.tiles[0] - 1
  _, col = tile_idx()
  qs_l1 = noc.read(q_scale, multicast=all_cores()).as_rows().axes(hq, 8)
  rs_l1 = noc.read(r_scale, multicast=all_cores())
  qkv_q = qkv[4 : 4 + length, : hq * 128].chunk(16, axis=0).chunk(16, axis=-1)
  qkv_r = qkv[4 : 4 + length].chunk(16, axis=0).chunk(16, axis=-1)
  r_blk = r_t.chunk(16, axis=1)
  q_f = l1.alloc(Tile[f32, 8])
  q_bf = l1.alloc(Tile[bf16, 8])
  tau_l1 = l1.alloc(Tile[f32])
  for h, m in shard(hq, mt):
    if full:
      pos_blk = (base.clamp(0, max_blk * 16) // 16 + m).clamp(0, max_blk)
      t_tile = pack(dst.alloc(Tile[f32], unpack.dst(noc.read(tau[pos_blk]), bcast=Broadcast.ROW)))
      pack(unpack.dst(t_tile, T=True), to=tau_l1)
    q_rm = noc.read(qkv_q[m, :, h * 8 : h * 8 + 8])
    for d in loop(8): pack(unpack.dst(q_rm[:, d]), to=q_f[d])
    ss_q = dst.alloc(Tile[f32])
    for half in range(2):
      d0 = half * 4
      qh = unpack.dst(q_f[d0 : d0 + 4]) * unpack.dst(qs_l1[h, d0 : d0 + 4])
      pack(qh, to=q_f[d0 : d0 + 4])
      ss_q += sfpu.sum(qh * qh, over=(0, cols))
    q_fac = minimum(rsqrt(ss_q + 1e-12) * math.sqrt(512), 1.)
    if full: q_fac = q_fac * unpack.dst(tau_l1)
    q_fac_l1 = pack(q_fac)
    for half in range(2):
      d0 = half * 4
      pack(unpack.dst(q_f[d0 : d0 + 4]) * unpack.dst(q_fac_l1), to=q_bf[d0 : d0 + 4])
    noc.write(q_bf, to=q_t[h, m])
    s_tile = unpack.dst(noc.read(qkv_r[m, :, sink_row + h // 16]))
    noc.write(pack(sfpu.sum(where(col == (h % 16), s_tile, 0.), over=cols)), to=sinks_t[h, m])
    r_v = unpack.dst(noc.read(qkv_r[m, :, r_row + h])) * unpack.dst(rs_l1[h])
    r_fac = minimum(rsqrt(sfpu.sum(r_v * r_v, over=cols) + 1e-12) * 8., 1.)
    if full: r_fac = r_fac * unpack.dst(tau_l1)
    noc.write(pack(r_v * r_fac, dtype=bf16, layout=ROW_MAJOR), to=r_blk[h, m])

@kernel(cores=CORES)
def prefill_rel_bias_t(r_t:RowMajor[bf16,"hq","length",16], rel:Tile[bf16,16,17,4],
                       biases:Mut[Tile[bf16,"hq","mt",72]], base:int):
  """112-core causal-pruned direct relative bias projection: zero transpose, L1-resident rel, paired causal balance."""
  hq, mt = biases.tiles[0], biases.tiles[1]
  base_blk = base.clamp(0, (1 << 24) - 1) // 16
  max_dblk = minimum((base_blk * 16 + mt * 16 - 1) // 64 + 1, 17)
  d_waves = (max_dblk + 7) // 8
  r_blk = r_t.chunk(16, axis=1)
  out_rm = l1.alloc(RowMajor[bf16, 16, 64])
  out_rm_c = out_rm.chunk(16, axis=-1)
  out_t = l1.alloc(Tile[bf16, 4])
  with on(core.y < 8):
    share_rel = rect(0, core.y, 14, 1, root=coord(core.y % 14, core.y), noc=1)
    for dw in loop(d_waves):
      d_blk = where((dw & 1) == 0, dw * 8 + core.y, (dw + 1) * 8 - 1 - core.y)
      d_c = minimum(d_blk, 16)
      d_ok = d_blk < max_dblk
      rel_d = noc.read(rel[:, d_c], multicast=share_rel)
      m_start = maximum(d_c * 4 - base_blk, 0)
      n_m = maximum(mt - m_start, 0)
      n_m_c = maximum(n_m, 1)
      n_hm = where(d_ok, hq * n_m, 0)
      for idx in loop(core.x, n_hm, 14):
        h = (idx // n_m_c).clamp(0, hq - 1)
        m = (m_start + (idx % n_m_c)).clamp(0, mt - 1)
        r_hm = noc.read(r_blk[h, m], stages=2)
        for q_r in loop(16):
          acc = dst.alloc(Row[f32, 4], stages=2)
          fpu.mvmul(acc, unpack.b(r_hm[q_r].as_rows()), unpack.a(rel_d[q_r]), fidelity=2)
          pack(acc, to=out_rm[q_r].as_rows())
        for di in range(4): pack(unpack.dst(out_rm_c[:, di]), to=out_t[di])
        with on(d_c == 16):
          pack(unpack.dst(out_rm_c[:, 1]), to=out_t[2])
          pack(unpack.dst(out_rm_c[:, 1]), to=out_t[3])
          noc.write(out_t[1], to=biases[h, m, 71])
        noc.write(out_t, to=biases[h, m, 3 + d_c * 4 : 7 + d_c * 4])

@kernel(cores=CORES)
def prefill_attend_t(qkv:QKV, q_t:Tile[bf16,"hq","mt",8], sinks_t:Tile[f32,"hq","mt"],
                     biases:Tile[bf16,"hq","mt",72], cache:Cache,
                     out:Mut[Tile[bf16,1,"mt","attn_t"]], base:int, *, global_attn, extent=1024, m_off=0, m_len=None):
  """64x64 (4-Q x 4-KV) causal Flash Attention with 3-way GQA KV multicast & exact paired causal load balancing."""
  hq, mt = q_t.tiles[0], q_t.tiles[1]
  if m_len is None: m_len = mt
  max_blk = cache.tiles[1]
  base_blk = base.clamp(0, (1 << 24) - 1) // 16
  row, col = tile_idx()
  qkv_g = qkv[4 : 4 + mt * 16, hq * 128 : 2 * hq * 128].chunk(16, axis=0).chunk(16, axis=-1)

  if m_len >= 16 and m_len % 4 == 0:
    mb = m_len // 4
    rows_g = min(mb, 8)
    n_hg = hq // 12
    max_blk4 = max_blk // 4
    cache_4 = cache.axes(cache.tiles[0], max_blk4, 4, 2, 8)
    o_l1 = l1.alloc(Tile[f32, 2, 4, 4])
    dot_l1 = l1.alloc(Tile[f32, 4, 4])
    mx_l1 = l1.alloc(Tile[f32, 4])
    lt_l1 = l1.alloc(Tile[f32, 4])
    alpha_l1 = l1.alloc(Tile[f32, 4])
    prob_l1 = l1.alloc(Tile[bf16, 4, 4])
    gate_f = l1.alloc(Tile[f32, 8])
    out_bf = l1.alloc(Tile[bf16, 8])
    with on((core.x < 12) & (core.y < rows_g)):
      kv_col = core.x // 3
      share_kv = rect(kv_col * 3, core.y, 3, 1, root=coord(kv_col * 3 + core.y % 3, core.y), noc=0)
      for hg in loop(n_hg):
        qh = hg * 12 + core.x
        kv = hg * 4 + kv_col
        for w in loop(mb // rows_g):
          mb_i = where((w & 1) == 0, w * rows_g + core.y, (w + 1) * rows_g - 1 - core.y)
          m0 = m_off + mb_i * 4
          q_l1 = noc.read(q_t[qh, m0 : m0 + 4])
          noc.read(sinks_t[qh, m0 : m0 + 4], to=mx_l1)
          pack(dst.alloc(Tile[f32, 4], 1.), to=lt_l1)
          for db in loop(2):
            for qi in loop(4): pack(dst.alloc(Tile[f32, 4]), to=o_l1[db, qi])
          last_k4 = (base_blk + m0 + 3) // 4
          first_k4 = 0 if global_attn else maximum(base_blk + m0 - 64, 0) // 4
          n_kv4 = last_k4 - first_k4 + 1
          for k4 in loop(n_kv4):
            blk4 = first_k4 + k4
            blk0 = blk4 * 4
            pair = noc.read(cache_4[kv, blk4 % max_blk4], multicast=share_kv, stages=2)
            dot = dst.alloc(Tile[f32, 4, 4])
            for k in loop(8):
              fpu.mvmul(dot, unpack.b(q_l1[:, k]), unpack.a(pair[:, 0, k], T=True), fidelity=2)
            pack(dot, to=dot_l1)
            for qi in loop(4):
              d0 = (base_blk + m0 + qi) - blk0
              b_idx = d0.clamp(0, 68)
              b4 = noc.read(biases[qh, m0 + qi, b_idx : b_idx + 4], stages=2)
              d4 = unpack.dst(dot_l1[qi])
              s = dst.alloc(Tile[f32, 4])
              for kj in range(4):
                dist = row - col + (d0 - kj) * 16
                valid = (dist >= 0) if global_attn else ((dist >= 0) & (dist < extent))
                s[kj].set(where(valid, d4[kj] * (128 ** -0.5) + unpack.dst(b4[3 - kj]), -1e30))
              mx_old = unpack.dst(mx_l1[qi])
              peak = maximum(mx_old, sfpu.max(s, over=(0, cols)))
              alpha = exp(mx_old - peak)
              prob = exp(s - peak)
              lt_new = unpack.dst(lt_l1[qi]) * alpha + sfpu.sum(prob, over=(0, cols))
              pack(peak, to=mx_l1[qi])
              pack(lt_new, to=lt_l1[qi])
              pack(alpha, to=alpha_l1[qi])
              for kj in range(4): pack(prob[kj], to=prob_l1[kj, qi])
            for db in loop(2):
              od = unpack.dst(o_l1[db])
              for qi in range(4): od[qi] *= unpack.dst(alpha_l1[qi])
              for kj in loop(4):
                fpu.mvmul(od, unpack.b(prob_l1[kj]), unpack.a(pair[kj, 1, db * 4 : (db + 1) * 4]), fidelity=2)
              pack(od, to=o_l1[db])
          inv_l1 = pack(1.0 / unpack.dst(lt_l1))
          for qi in loop(4):
            gate_rm = noc.read(qkv_g[m0 + qi, :, qh * 8 : qh * 8 + 8])
            for d in loop(8): pack(unpack.dst(gate_rm[:, d]), to=gate_f[d])
            inv_d = unpack.dst(inv_l1[qi])
            for db in range(2):
              gv = unpack.dst(gate_f[db * 4 : db * 4 + 4])
              pack(unpack.dst(o_l1[db, qi]) * inv_d * sigmoid(gv), to=out_bf[db * 4 : db * 4 + 4])
            noc.write(out_bf, to=out[0, m0 + qi, qh * 8 : qh * 8 + 8])
  else:
    gate_f = l1.alloc(Tile[f32, 8])
    out_bf = l1.alloc(Tile[bf16, 8])
    for h, m in shard(hq, mt):
      q_l1 = noc.read(q_t[h, m])
      mx, total = unpack.dst(noc.read(sinks_t[h, m])), dst.alloc(FACE, 1.)
      o = dst.alloc(Tile[f32, 8])
      last = base_blk + m
      for d in loop(last + 1 if global_attn else minimum(last + 1, extent // 16 + 1)):
        pair = noc.read(cache[h // 3, (last - d) % max_blk], stages=4)
        bias = noc.read(biases[h, m, 3 + minimum(d, 65)])
        dot = dst.alloc(FACE)
        for k in loop(8): fpu.mvmul(dot, unpack.b(q_l1[k]), unpack.a(pair[0, k], T=True), fidelity=2)
        dist = row - col + 16 * d
        valid = dist >= 0 if global_attn else (dist >= 0) & (dist < extent)
        scores = where(valid, dot * (128 ** -0.5) + unpack.dst(bias), -1e30)
        new = maximum(mx, sfpu.max(scores, over=cols))
        alpha, prob = exp(mx - new), exp(scores - new)
        total.set(total * alpha + sfpu.sum(prob, over=cols))
        mx.set(new)
        o *= alpha
        p = unpack.b(pack(prob, dtype=bf16))
        for i in (0, 4): fpu.mvmul(o[i : i + 4], p, unpack.a(pair[1, i : i + 4]), fidelity=2)
      gate_rm = noc.read(qkv_g[m, :, h * 8 : h * 8 + 8])
      for d in loop(8): pack(unpack.dst(gate_rm[:, d]), to=gate_f[d])
      inv_d = 1.0 / total
      for db in range(2):
        pack(o[db * 4 : db * 4 + 4] * inv_d * sigmoid(unpack.dst(gate_f[db * 4 : db * 4 + 4])), to=out_bf[db * 4 : db * 4 + 4])
      noc.write(out_bf, to=out[0, m, h * 8 : h * 8 + 8])

@kernel(cores=CORES)
def prefill_embed(table:Tile[bf16,"vocab",NT], tokens:Row[i32,"ctx"], gamma:VECTOR, streams:Mut[Prompt], base:int):
  for t in shard(streams.tiles[1]):
    last = tokens.tiles[0]-1
    ids = noc.read(tokens[minimum(base.clamp(0, last)+t, last)])
    tok = scalar(ids.elem[0], clamp=(0, table.tiles[0]-1))
    v, gl = unpack.dst(noc.read(table[tok])), unpack.dst(noc.read(gamma))
    noc.write(pack(v * inv_rms(v) * gl), to=streams[0,t])

@kernel(cores=CORES)
def prefill_copy(streams:Mut[Prompt], *, moves):
  for i in shard(streams.tiles[1]):
    for a,b in moves: noc.write(noc.read(streams[a,i]), to=streams[b,i])

@kernel(cores=CORES)
def prefill_last(streams:Prompt, out:Mut[Streams], live:int):
  workers = core.map(stream=5, tile=NT)
  with on(workers.active):
    r, t = workers.stream, workers.tile
    noc.write(noc.read(streams[r, live.clamp(1, streams.tiles[1])-1, t]), to=out[r, t])

@kernel(cores=CORES)
def prepare_rows(streams:Spec, gamma:Tile[f32,"norms",NT], x:Mut[RowMajor[bf16,3,"length",WIDTH]],
                 queries:Queries=None, *, n_s, rows):
  if streams.layout is ROW_MAJOR: streams = streams.as_faces()
  for j, t in shard(rows, streams.tiles[1]):
    src = unpack.dst(noc.read(streams[j,t])) if queries is None else mix(noc.read(streams[:n_s,t]), noc.read(queries[j]))
    v = src * inv_rms(src) * unpack.dst(noc.read(gamma[j]))
    noc.write(pack(v, dtype=bf16), to=x[j,t].as_faces())

@kernel(cores=CORES)
def prefill_project(x: RowMajor[bf16, "sources", "M", "K"], w: Tile[bf16 | bfp8, "n", "kt", "width"],
                    out: Mut[RowMajor[f32, "padded", "cols"]], *, x_map=((0, 0),), pad=0, slab=16):
  """2D-multicast prefill GEMM: rows share X on NoC0, cols share W on NoC1 (eliminates redundant DRAM reads)."""
  M, (N, kt, width) = x.shape[1], w.tiles
  if M % 16 or x.shape[-1] != kt*16: raise ValueError("expected complete 16-row prompt tiles and a matching K axis")
  mt = M // 16
  n_src = len({r for _, r in x_map})
  w_t = w.dtype is bfp8
  mh = 4 if mt >= 32 and mt % 4 == 0 else 2 if mt >= 16 and mt % 2 == 0 else 1
  mb = mt // mh
  if n_src > 1 and mh == 4: slab = min(slab, 8)
  x_stages = 2 if n_src * mh * slab * 512 > 48 * 1024 else 3
  src = x.chunk(16*mh, axis=1).chunk(16, axis=-1)
  target = out[pad:pad+M].chunk(16*mh).chunk(width*16, axis=-1)
  for m, job, share_x, share_w in grid_2d(mb, N):
    source = select(job, x_map)
    acc = dst.alloc(Tile[f32, mh, width])
    for span in blocks(kt, slab):
      a_l1 = noc.read(w[job, span], multicast=share_w, stages=3)
      if n_src == 1:
        b_l1 = noc.read(src[0, m, :, span], multicast=share_x, stages=x_stages).chunk(16)
        for k in loop(span.length):
          a = unpack.a(a_l1[k], T=w_t)
          for i in range(mh):
            fpu.mvmul(acc[i], unpack.b(b_l1[i, :, k]), a, fidelity=2)
      else:
        b0 = noc.read(src[0, m, :, span], multicast=share_x, stages=x_stages).chunk(16)
        b1 = noc.read(src[1, m, :, span], multicast=share_x, stages=x_stages).chunk(16)
        b2 = noc.read(src[2, m, :, span], multicast=share_x, stages=x_stages).chunk(16)
        with on(source == 0):
          for k in loop(span.length):
            a = unpack.a(a_l1[k], T=w_t)
            for i in range(mh): fpu.mvmul(acc[i], unpack.b(b0[i, :, k]), a, fidelity=2)
        with on(source == 1):
          for k in loop(span.length):
            a = unpack.a(a_l1[k], T=w_t)
            for i in range(mh): fpu.mvmul(acc[i], unpack.b(b1[i, :, k]), a, fidelity=2)
        with on(source == 2):
          for k in loop(span.length):
            a = unpack.a(a_l1[k], T=w_t)
            for i in range(mh): fpu.mvmul(acc[i], unpack.b(b2[i, :, k]), a, fidelity=2)
    noc.write(pack(acc, layout=ROW_MAJOR), to=target[m, :, job])

History = Row[f32, "groups", 4, "width"]

@kernel(cores=CORES)
def prefill_residual(raw:Raw, ring:Mut[History], taps:History, streams:Mut[Row[f32,9,"length",144]],
                     live:int, row:int, *, boundary, pad=0):
  """Read the previous chunk's four samples once. The last live rows seed the decode convolution ring."""
  size, width = streams.tiles[1], ring.tiles[2]
  for col in shard(144):
    j, k = col // width, col % width
    series = l1.alloc(RowMajor[f32, size+4, 16])
    noc.read(ring[j,:,k], to=series[:4].as_rows())
    noc.read(raw[pad:,16*col:16*col+16], to=series[4:])
    weights = noc.read(taps[j,:,k])
    w = [unpack.dst(weights[i:i+1], bcast=Broadcast.ROW) for i in range(4)]
    for t in loop(0, size, 16):
      def value(i): return unpack.dst(series[t+4-i:t+20-i])
      v = value(0) * (w[0] + 1.)
      for i in (1,2,3): v = v + value(i)*w[i]
      target = streams[row.clamp(0,8), t:t+16, col]
      y = v * (1./math.sqrt(5))
      if not boundary: y = y + unpack.dst(noc.read(target).as_faces())
      noc.write(pack(y).as_rows(), to=target)
    for i in loop(4):
      end = live.clamp(1, size) + 3
      last = (end - (end-i) % 4).clamp(0, size+3)
      noc.write(series[last].as_rows(), to=ring[j,i,k])

@kernel(cores=72)
def prefill_residual_tp2(raw:Raw, ring:Mut[History], taps:History, streams:Mut[Row[f32,9,"length",144]],
                         live:int, row:int, *, boundary, pad=0):
  """72-core fused FP32 2x400G Ethernet AllReduce + 4-tap sconv residual for TP=2 prefill."""
  size, width = streams.tiles[1], ring.tiles[2]
  c = core.id
  local = noc.read(raw[pad:, 32*c:32*c+32])
  peer = l1.alloc(RowMajor[f32, size, 32])
  noc.send(local, to=peer, peer=core.remote())
  series = l1.alloc(RowMajor[f32, size+4, 16])
  for sub in range(2):
    col = 2 * c + sub
    j, k = col // width, col % width
    noc.read(ring[j,:,k], to=series[:4].as_rows())
    for t in loop(0, size, 16):
      s_val = unpack.dst(local[t:t+16, 16*sub:16*sub+16]) + unpack.dst(peer[t:t+16, 16*sub:16*sub+16])
      pack(s_val, to=series[t+4:t+20])
    weights = noc.read(taps[j,:,k])
    w = [unpack.dst(weights[i:i+1], bcast=Broadcast.ROW) for i in range(4)]
    for t in loop(0, size, 16):
      def value(i): return unpack.dst(series[t+4-i:t+20-i])
      v = value(0) * (w[0] + 1.)
      for i in (1,2,3): v = v + value(i)*w[i]
      target = streams[row.clamp(0,8), t:t+16, col]
      y = v * (1./math.sqrt(5))
      if not boundary: y = y + unpack.dst(noc.read(target).as_faces())
      noc.write(pack(y).as_rows(), to=target)
    for i in loop(4):
      end = live.clamp(1, size) + 3
      last = (end - (end-i) % 4).clamp(0, size+3)
      noc.write(series[last].as_rows(), to=ring[j,i,k])

QKV = RowMajor[f32, "padded", "qkv_cols"]
QueriesByHead = RowMajor[bf16, "hq", "length", 128]
Sinks = Row[f32, "hq", "length"]

def prefill_history_kernel(hkv:int):
  @kernel(cores=2 * hkv)
  def prefill_history(history:KVHistory, qkv:Mut[QKV], *, k_t8):
    i, kv = core.id // hkv, core.id % hkv
    start = (k_t8 + core.id) * 128
    noc.write(noc.read(history[i, kv]), to=qkv[:4, start:start+128].as_faces(rows=8))
  return prefill_history

@kernel(cores=CORES)
def prefill_kv(qkv:QKV, ring:Mut[KVHistory], kv_w:KVHistory, cache:Mut[Cache], base:int, live:int, *, full, k_t8, dyn_row):
  """Four rows per tap span the current chunk and its prefix of unfiltered history."""
  hkv = ring.tiles[1]
  for t, j in shard(qkv.shape[0]-4, 2 * hkv):
    i, kv = j // hkv, j % hkv
    taps = noc.read(kv_w[i,kv])
    raw = noc.read(qkv.as_faces(rows=8)[t+1:t+5, k_t8+j])
    if full:
      coeff = noc.read(qkv.as_rows()[t+4, dyn_row + 2*i + kv // 4])
    def tap(k):
      a = unpack.dst(taps[k])
      return a + coeff.elem[kv%4*4+k] if full else a
    cur = unpack.dst(raw[3])
    noc.write(raw[3], to=ring[i,kv,t%4], where=(t < live) & (t+4 >= live))
    v = cur * (tap(0)+1.)
    for k in (1,2,3): v = v + unpack.dst(raw[3-k]) * tap(k)
    v = v * (1/3 if full else 1/math.sqrt(5))
    ss = sfpu.sum(v*v, over=all)
    norm = where(i == 0, minimum(rsqrt(ss + 1e-12) * math.sqrt(512), 1.), rsqrt(ss / 128 + 1e-6))
    at = (base // 16 + t // 16) % cache.tiles[1]
    noc.write(pack(v * norm, dtype=bf16).as_rows(), to=cache[kv,at,i].row[t%16], where=t < live)

@kernel(cores=CORES)
def prefill_queries(qkv:QKV, q_scale:Tile[f32,"hq"](rows=8), r_scale:Row[f32,"hq"], rel:Tile[bf16,16,17,4],
                    tau:Row[f32,"ctx"], queries:Mut[QueriesByHead], sinks:Mut[Sinks], biases:Mut[Row[f32,"hq","length",17,4]],
                    base:int, *, full, r_row, sink_row):
  """Project relative logits directly into aligned 16-key blocks."""
  hq = queries.shape[0]
  qkv_r = qkv.as_rows()
  for t,h in shard(queries.shape[1], hq):
    last = tau.tiles[0]*16-1
    pos = minimum(base.clamp(0,last)+t,last)
    scale = [noc.read(tau[pos//16]).elem[pos%16]] if full else []
    r = unpack.dst(noc.read(qkv_r[t+4, r_row+h])) * unpack.dst(noc.read(r_scale[h]))
    rb = pack(clip(r, 8., *scale), dtype=bf16)
    q = clip(unpack.dst(noc.read(qkv.as_faces(rows=8)[t+4,h])) * unpack.dst(noc.read(q_scale[h])), math.sqrt(512), *scale)
    noc.write(pack(q, dtype=bf16), to=queries[h,t].as_faces(rows=8))
    sink = noc.read(qkv_r[t+4, sink_row+h//16])
    noc.write(pack(dst.alloc(SCALAR, sink.elem[h%16])), to=sinks[h,t])
    b = unpack.b(rb)
    for i in loop(minimum(pos//64+1,17)):
      bias = dst.alloc(Row[f32,4])
      fpu.mvmul(bias, b, unpack.a(noc.read(rel[t%16,i], stages=4)), fidelity=2)
      noc.write(pack(bias), to=biases[h,t,i])

@kernel(cores=CORES)
def prefill_attend(qkv:QKV, queries:QueriesByHead, sinks:Sinks, biases:Row[f32,"hq","length",68], cache:Cache,
                   out:Mut[Spec], base:int, *, global_attn, extent=1024):
  """Causal 16-query by 16-key online softmax with the learned sink and gated output."""
  hq, length = queries.shape[0], queries.shape[1]
  out_tiled = out.layout is not ROW_MAJOR
  row, col = tile_idx()
  for h,m in shard(hq, length//16):
    start = m*16
    query = noc.read(queries[h,start:start+16])
    sink = noc.read(sinks[h,start:start+16])
    mx, total = unpack.dst(sink.as_faces()), dst.alloc(FACE, 1.)
    o = dst.alloc(Tile[f32,8])
    last = base.clamp(0, (1<<24)-1)//16 + m
    for d in loop(last+1 if global_attn else minimum(last+1, extent//16+1)):
      pair = noc.read(cache[h//3,(last-d)%cache.tiles[1]], stages=4)
      bias = noc.read(biases[h,start:start+16,minimum(d,65)])
      dot = dst.alloc(FACE)
      for k in loop(8):
        fpu.mvmul(dot, unpack.b(query[:,16*k:16*k+16]), unpack.a(pair[0,k], T=True), fidelity=2)
      distance = row - col + 16*d
      valid = distance >= 0 if global_attn else (distance >= 0) & (distance < extent)
      scores = where(valid, dot * (128**-0.5) + unpack.dst(bias.as_faces()), -1e30)
      new = maximum(mx, sfpu.max(scores, over=cols))
      alpha, prob = exp(mx-new), exp(scores-new)
      total.set(total*alpha + sfpu.sum(prob, over=cols))
      mx.set(new)
      o *= alpha
      p = unpack.b(pack(prob, dtype=bf16))
      for i in (0,4): fpu.mvmul(o[i:i+4], p, unpack.a(pair[1,i:i+4]), fidelity=2)
    gate = noc.read(qkv[start+4:start+20,(hq+h)*128:(hq+h+1)*128])
    v = o / total * sigmoid(unpack.dst(gate))
    if out_tiled: noc.write(pack(v, dtype=bf16), to=out[0, m, h*8:h*8+8])
    else: noc.write(pack(v, dtype=bf16, layout=ROW_MAJOR), to=out[0,start:start+16,h*128:h*128+128])

Mixed = RowMajor[f32, 3, 2, "length", WIDTH]
Normed = RowMajor[bf16, 3, 2, "length", WIDTH]
CtrlParts = Tile[f32, 3, "tiles", 8, 4]
Hidden = Tile[bf16, 3, "tiles", 4]
QKV = RowMajor[f32, "padded", "qkv_cols"]
QueriesByHead = RowMajor[bf16, "hq", "length", 128]
Sinks = Row[f32, "hq", "length"]

@kernel(cores=CORES)
def controller_inputs(streams:Prompt, queries:Queries, msg_queries:Tile[f32,48,NT], mixed:Mut[Mixed],
                      normed:Mut[Normed], first:int, *, n, n_s):
  """Messages are consumed once. Mix their two source rows on demand."""
  for j,t in shard(n,streams.tiles[1]):
    for i in (0,1):
      if not i: x = mix(noc.read(streams[:n_s,t]), noc.read(queries[j % queries.tiles[0]]))
      else: x = mix(noc.read(streams[5:7,t]), noc.read(msg_queries[minimum(first.clamp(0,47)+j,47)]))
      noc.write(pack(x), to=mixed[j,i,t].as_faces())
      noc.write(pack(x * inv_rms(x), dtype=bf16), to=normed[j,i,t].as_faces())

@kernel(cores=CORES)
def controller_down(x:Normed, w:Tile[bf16,"n",8,3,12,4], parts:Mut[CtrlParts]):
  src = x.chunk(16, axis=2).chunk(576, axis=-1)
  for j,m,kp in shard(w.tiles[0], src.shape[2], 8):
    a = noc.read(src[j, kp//4, m, :, kp%4], stages=2).chunk(16, axis=-1)
    acc = dst.alloc(Tile[f32,4])
    for o in loop(3):
      wt = noc.read(w[j,kp,o], stages=3)
      for i in loop(12):
        fpu.mvmul(acc, unpack.b(a[:,12*o+i]), unpack.a(wt[i]), fidelity=2)
    noc.write(pack(acc), to=parts[j,m,kp])

@kernel(cores=CORES)
def controller_reduce(parts:CtrlParts, hidden:Mut[Hidden], *, n):
  for j,m in shard(n,parts.tiles[1]):
    total = dst.alloc(Tile[f32,4])
    for k in loop(8): total += unpack.dst(noc.read(parts[j,m,k]))
    noc.write(pack(total, dtype=bf16), to=hidden[j,m])

@kernel(cores=CORES)
def controller_gate(mixed:Mixed, hidden:Hidden, w:Tile[bf16,"n",36,2,4,4], out:Mut[Spec]):
  out_tiled = out.layout is not ROW_MAJOR
  src = mixed.chunk(16, axis=-2).chunk(64, axis=-1)
  target = out.chunk(4, axis=-1) if out_tiled else out.chunk(16, axis=-2).chunk(64, axis=-1)
  for j,m,block in shard(w.tiles[0],hidden.tiles[1],36):
    h = noc.read(hidden[j,m])
    weights = noc.read(w[j,block], stages=2)
    f,g = dst.alloc(Tile[f32,4]), dst.alloc(Tile[f32,4])
    for k in loop(4):
      b = unpack.b(h[k])
      fpu.mvmul(f, b, unpack.a(weights[0,k]), fidelity=2)
      fpu.mvmul(g, b, unpack.a(weights[1,k]), fidelity=2)
    a,z = (unpack.dst(noc.read(src[j,i,m,:,block])) for i in (0,1))
    v = (1.-tanh(f)) * a + tanh(g)*z
    if out_tiled: noc.write(pack(v), to=target[j, m, block])
    else: noc.write(pack(v, layout=ROW_MAJOR), to=target[j,m,:,block])


class Prefill:
  """Storage and launch schedule reused for each contiguous chunk across TP=1 or TP=2 cards."""
  def __init__(self, model, size):
    self.model, self.size = model, size
    self._hist_fn = prefill_history_kernel(model.hkv)
    tiles, cap = size // 16, 128 + size // 2
    self._res_fn = _RES_T[(8 if tiles >= 8 and tiles % 8 == 0 else 4, model.tp)]
    qkv_cols = model.ql.buf_blocks * 32
    inter = 1152 // model.tp
    self.rank_bufs = []
    for r in model.ranks:
      def alloc(shape, dtype=f32, **kwargs):
        if model.offline: return Tensor.abstract(shape, dtype, **kwargs)
        return Tensor.empty(shape, dtype, device=r.dev, **kwargs)
      def alloc_zeros(shape, dtype=f32, **kwargs):
        if model.offline: return Tensor.abstract(shape, dtype, **kwargs)
        return Tensor.zeros(shape, dtype, device=r.dev, **kwargs)
      def matrix(shape, dtype=f32): return alloc(shape, dtype, layout=ROW_MAJOR)
      self.rank_bufs.append(SimpleNamespace(
        streams=alloc((9, tiles, 144, 16, 16)),
        x=matrix((3, size, WIDTH), bf16),
        x_t=alloc((3, tiles, 144, 16, 16), bf16),
        qkv=matrix((size + 4, qkv_cols)),
        q=alloc((model.hq, tiles, 8, 16, 16), bf16),
        sinks=alloc((model.hq, tiles, 16, 16)),
        r_t=matrix((model.hq, size, 16), bf16),
        bias=alloc_zeros((model.hq, tiles, 72, 16, 16), bf16),
        attn=alloc((1, tiles, model.hq * 8, 16, 16), bf16),
        raw=alloc((tiles, 144, 16, 16)),
        logits=matrix((size, 128)),
        ids=alloc((size, *SCALAR.shape), i32),
        weights=alloc((size, *SCALAR.shape)),
        mask=alloc((size, 8, 16), bf16),
        ranks=alloc((size, 8, 16), i32),
        indices=alloc((size, *SCALAR.shape), i32),
        group=matrix((cap, 16, WIDTH), bf16),
        group_w=alloc((cap, 16, *SCALAR.shape)),
        act=alloc((cap, inter // 16, 16, 16), bf16),
        parts=matrix((cap, 16, WIDTH), bf16),
        mixed=alloc((3, 2, tiles, 144, 16, 16)),
        normed=alloc((3, 2, tiles, 144, 16, 16), bf16),
        hidden=alloc((3, tiles, 4, 16, 16), bf16),
      ))
    self.__dict__.update(self.rank_bufs[0].__dict__)

  def prepare(self, graph, r, pr, i, p, who, row):
    l = r.layers[i]
    attn = who == 'akv'
    gamma = l.qkv_norms if attn else l.mlp_norm
    query = getattr(l, 'attn_query' if attn else 'mlp_query', None)
    if not p:
      graph.launch(prepare_rows_t, pr.streams, gamma, pr.x_t, pr.x, *([query] if query is not None else []),
                   n_s=row+1, rows=3 if attn and l.full else 1, write_rm=not attn)
      return
    n = 3 if attn else 1
    first = 4 * (i - self.model.loop.start) + (0 if attn else 3)
    down = getattr(l, who + '_down').view(n, 8, 3, 12, 4, 16, 16)
    fg = getattr(l, who + '_fg').view(n, 36, 2, 4, 4, 16, 16)
    graph.launch(controller_inputs_t, pr.streams, query, r.message_queries, pr.mixed, pr.normed, first, n=n, n_s=row+1)
    graph.launch(controller_down_t, pr.normed, down, pr.hidden, n=n)
    graph.launch(controller_gate_norm_t, pr.mixed, pr.hidden, fg, gamma, pr.x_t, pr.x, n=n, write_rm=not attn)

  def attention(self, graph, i, row, pos, live, p=0):
    ql = self.model.ql
    boundary = i % self.model.cfg["n_layers_per_attn_res_block"] == 0
    res_fn = self._res_fn
    for r, pr in zip(self.model.ranks, self.rank_bufs):
      l, c = r.layers[i], self.model.cache(i, p, r)
      self.prepare(graph, r, pr, i, p, 'akv', row)
      n = l.qkv.shape[0]
      graph.launch(prefill_project_t, pr.x_t, l.qkv.view(n, 144, 2, 16, 16), pr.qkv, n=n,
                   x_map=ql.inputs if l.full else ql.inputs[:4] if p else ql.inputs[:1], pad=4)
      graph.launch(self._hist_fn, c.kv_ring, pr.qkv, k_t8=ql.k_t8)
      graph.launch(prefill_qr_prep_t, pr.qkv, l.q_scale, l.r_scale, r.tau,
                   pr.q, pr.sinks, pr.r_t, pos, full=l.full, r_row=ql.r_row, sink_row=ql.sink_row)
      graph.launch(prefill_rel_bias_t, pr.r_t, l.rel.view(16, 17, 4, 16, 16), pr.bias, pos)
      if not l.full and self.size > 512:
        tiles = self.size // 16
        for m_off in range(0, tiles, 32):
          m_len = min(32, tiles - m_off)
          graph.launch(prefill_kv_t, pr.qkv, c.kv_ring, l.kv_conv, c.kv, pos, live,
                       full=l.full, k_t8=ql.k_t8, dyn_row=ql.dyn_row,
                       m_off=m_off, m_len=m_len, update_ring=(m_off + m_len == tiles))
          graph.launch(prefill_attend_t, pr.qkv, pr.q, pr.sinks, pr.bias,
                       c.kv, pr.attn, pos, global_attn=l.full, m_off=m_off, m_len=m_len)
      else:
        graph.launch(prefill_kv_t, pr.qkv, c.kv_ring, l.kv_conv, c.kv, pos, live, full=l.full, k_t8=ql.k_t8, dyn_row=ql.dyn_row)
        graph.launch(prefill_attend_t, pr.qkv, pr.q, pr.sinks, pr.bias,
                     c.kv, pr.attn, pos, global_attn=l.full)
      graph.launch(prefill_project_t, pr.attn, l.o_prompt, pr.raw, n=72)
      graph.launch(res_fn, pr.raw, c.attn_ring, l.attn_conv, pr.streams,
                   live, row + boundary, boundary=boundary)
    return row + boundary

  def mlp(self, graph, i, row, pos, live, p=0):
    res_fn = self._res_fn
    for r, pr in zip(self.model.ranks, self.rank_bufs):
      l, c, s = r.layers[i], self.model.cache(i, p, r), r.s
      self.prepare(graph, r, pr, i, p, 'mlp', row)
      graph.launch(prefill_project_t, pr.x_t, l.router_prompt, pr.logits, n=8)
      graph.launch(prefill_topk, pr.logits, l.bias, pr.ids, pr.weights, pr.mask, live, scale=self.model.cfg["route_scale"])
      graph.launch(expert_scan, pr.mask, s.triangle, pr.ranks, s.ends)
      graph.launch(expert_dispatch, pr.x.view(3 * self.size, WIDTH), pr.ids, pr.weights, pr.ranks,
                   s.ends, s.plan, pr.indices, pr.group, pr.group_w, live)
      graph.launch(expert_up, pr.group, l.w13, s.ends, s.plan, pr.group_w, pr.act)
      graph.launch(expert_down, pr.act, l.w2, s.ends, s.plan, pr.parts)
      graph.launch(expert_combine_t, pr.parts, pr.indices, pr.raw)
      graph.launch(res_fn, pr.raw, c.mlp_ring, l.mlp_conv, pr.streams,
                   live, row, boundary=False)

  def body(self, graph, pos, live):
    m, row = self.model, 0
    for r, pr in zip(m.ranks, self.rank_bufs):
      graph.launch(prefill_embed_t, r.embed, r.s.tokens, r.embed_norm, pr.streams, pos)
    for p, i in m.stages():
      if i == m.loop.start:
        for r, pr in zip(m.ranks, self.rank_bufs):
          graph.launch(prefill_copy_t, pr.streams, moves=((2, 5), (3, 6), (7, 0), (8, 1)) if p else ((0, 7), (1, 8)))
        row = 1
      row = self.attention(graph, i, row, pos, live, p)
      self.mlp(graph, i, row, pos, live, p)
    for r, pr in zip(m.ranks, self.rank_bufs):
      graph.launch(prefill_last_t, pr.streams, r.s.streams, live)
