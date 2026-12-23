"""Chunked Inkling prefill. Dispatch and combine the eight routed experts entirely on the card."""
from __future__ import annotations
import math
from tinybh import (Broadcast, Gather, Row, RowMajor, SRAM, Spec, Tensor, Tile, ROW_MAJOR, all_cores, bf16, coord,
                    copy, core, exp, f32, full, i32, kernel, lane, load, loop, maximum, minimum, mm, on, pack,
                    reg, rsqrt, scalar, shard, sigmoid, sram, src_a, tanh, tile_idx, where)
from examples.inkling import (CORES, NT, QKV_DYN_ROW, QKV_K_T8, QKV_R_ROW, QKV_SINK_ROW, SCALAR, VECTOR, Cache,
                              KVHistory, Queries, Streams, clip, inv_rms, mix, select, topk8)

FACE = Tile[f32, 1]
Prompt = Tile[f32, 9, "length", NT, 1]
Ends = SRAM[Row[i32, 8, 1]]
Plan = SRAM[Row[i32, CORES, 1]]
Indices = Row[i32, "length", 1]
Weights = Row[f32, "capacity", 16, 1]
Grouped = RowMajor[bf16, "capacity", 16, 144, 1, 16]
Activations = RowMajor[bf16, "capacity", 16, 72, 1, 16]
Parts = RowMajor[f32, "capacity", 16, 144, 1, 16]
Raw = RowMajor[f32, "padded", 144, 1, 16]

@kernel(cores=CORES)
def prefill_topk(logits:RowMajor[f32,"length",8,1,16], bias:SRAM[Tile[f32,1](rows=8)], ids:Indices,
                 weights:Row[f32,"length",1], mask:Tile[bf16,"length"](rows=8), live:int, *, scale):
  for t in shard(ids.tiles[0]):
    expert, wt = sram(Row[i32,1]), sram(SCALAR)
    acc = reg(load(logits[t]).reshape(1, 8, 16))
    key = topk8(acc, bias, expert, wt, scale)
    ids[t] = expert
    weights[t] = wt
    mask[t] = where((key < -1e20) & (t < live), 1., 0.)

@kernel(cores=CORES)
def expert_scan(mask:Tile[bf16,"length"](rows=8), triangle:Tile[bf16,1], ranks:Tile[i32,"length"](rows=8), ends:Ends):
  """Exclusive panel ends and 1-based ranks within experts. All prefix sums here are exact small integers."""
  groups, tiles = 8, mask.tiles[0] // 16
  tri = load(triangle)
  local, totals = sram(SCALAR), sram(Row[f32, groups, 1])
  with on(core.id < groups):
    prev = full(FACE, 0.)
    for m in loop(tiles):
      flags = load(mask.reshape(tiles, 16, groups, 16)[m, :, core.id])
      values = reg(prev + mm(tri, flags))
      ranks.reshape(tiles, 16, groups, 16)[m, :, core.id] = values.cast(i32)
      prev[...] = reg(values, bcast=Broadcast.ROW, row=15)
    local[...] = prev.sum(-2) / 16
  copy(local, totals[core.id], route=Gather(coord(0, 0)), where=core.id < groups)
  with on(core.id == 0):
    prefix = full(SCALAR, 0.)
    for i in loop(groups):
      pages = reg(((totals[i].cast(i32) + 15) >> 4).cast(f32))
      partial = mm(pack(pages, dtype=bf16), tri.T)
      ends[i] = (prefix + partial).cast(i32)
      prefix += pages.sum()
  copy(ends, ends, route=all_cores())

@kernel(cores=CORES)
def expert_dispatch(x:RowMajor[bf16,"rows",144,1,16], ids:Indices, weights:Row[f32,"length",1],
                    ranks:Tile[i32,"length"](rows=8), ends:Ends, plan:Plan, indices:Indices,
                    grouped:Grouped, group_w:Weights, live:int):
  """Panel p belongs to the first expert whose end exceeds p. Fill each bin backwards, leaving padding at its start."""
  capacity = grouped.shape[0] * 16
  limits = reg(ends.reshape(Tile[i32,1](rows=8)))
  panel_ids = full(Row[i32,1], 0)
  for j in range((grouped.shape[0] + CORES - 1) // CORES):
    e = where(limits <= core.id + CORES * j, 1., 0.).sum()
    panel_ids[...] = where(lane() == j, e.cast(i32), panel_ids)
  copy(pack(panel_ids), plan[core.id], route=Gather(coord(0, 0)))
  copy(plan, plan, route=all_cores())
  for t in loop(core.id, live.clamp(0, ids.tiles[0]), CORES):
    row = minimum(t, ids.tiles[0]-1)
    tokens = load(x[row])
    rank, chosen, wt = (load(a[row]).reshape(-1) for a in (ranks, ids, weights))
    slots = full(Row[i32,1], 0)
    for j in loop(8):
      e = scalar(chosen[j]).clamp(0, 127)
      end = scalar(ends.reshape(-1)[e]).clamp(0, grouped.shape[0])
      slot = (16 * end - scalar(rank[e]).clamp(1, ids.tiles[0])).clamp(0, capacity-1)
      grouped[slot // 16, slot % 16] = tokens
      group_w[slot // 16, slot % 16] = reg(wt[j])
      slots[...] = where(lane() == j, slot, slots)
    indices[row] = slots

def expert_jobs(ends, plan, capacity, blocks):
  panels = scalar(ends.reshape(-1)[127]).clamp(0, capacity)
  for job in loop(core.id, panels * blocks, CORES):
    p = minimum(job // blocks, capacity-1)
    expert = scalar(plan[p % CORES, 0, 0, p // CORES]).clamp(0, 127)
    yield p, expert, job % blocks

@kernel(cores=CORES)
def expert_up(x:Grouped, W:Spec, ends:Ends, plan:Plan, weights:Weights, act:Activations):
  """A single pair of packed weight streams feeds 16 tokens routed to the same expert."""
  W = W.reshape(Tile[W.dtype, 128, 2, 18, 12, 12, 4])
  for p, expert, nb in expert_jobs(ends, plan, x.shape[0], 18):
    xs, wt = load(x[p], stages=1), load(weights[p]).reshape(FACE)
    g, u = full(Tile[f32,4], 0.), full(Tile[f32,4], 0.)
    for o in loop(12):
      wg, wu = load(W[expert, 0, nb, o], stages=4), load(W[expert, 1, nb, o], stages=4)
      for i in loop(12):
        k = 12*o + i
        xi = xs[:, k:k+1]
        g += mm(xi, wg[i].T, phases=3)
        u += mm(xi, wu[i].T, phases=3)
    up = reg(tanh(u / 25.) * wt)
    act[p, :, nb*4:nb*4+4] = tanh(g / 4.) * up * sigmoid(g) * 100.

@kernel(cores=CORES)
def expert_down(act:Activations, W:Spec, ends:Ends, plan:Plan, parts:Parts):
  W = W.reshape(Tile[W.dtype, 128, 36, 6, 12, 4])
  for p, expert, nb in expert_jobs(ends, plan, act.shape[0], 36):
    xs = load(act[p], stages=2)
    acc = full(Tile[f32,4], 0.)
    for o in loop(6):
      w = load(W[expert, nb, o], stages=4)
      for i in loop(12):
        k = 12*o + i
        acc += mm(xs[:, k:k+1], w[i].T, phases=3)
    parts[p, :, nb*4:nb*4+4] = acc

@kernel(cores=CORES)
def expert_combine(parts:Parts, indices:Indices, raw:Raw):
  for t, block in shard(indices.tiles[0], 9):
    slots = load(indices[t]).reshape(-1)
    value = full(FACE, 0.)
    for j in loop(8):
      slot = scalar(slots[j]).clamp(0, parts.shape[0]*16-1)
      part = load(parts[slot//16, slot%16, 16*block:16*block+16])
      value += part.reshape(*FACE.shape)
    raw[t+4, block*16:block*16+16] = value


@kernel(cores=CORES)
def prefill_embed(table:Tile[bf16,"vocab",NT,1], tokens:Row[i32,"ctx"], gamma:VECTOR, streams:Prompt, base:int):
  for t in shard(streams.tiles[1]):
    last = tokens.tiles[0]-1
    ids = load(tokens[minimum(base.clamp(0, last)+t, last)])
    tok = scalar(ids[0,0]).clamp(0, table.tiles[0]-1)
    src, gl = load(table[tok]), load(gamma)
    v = full(VECTOR, 0.)
    for i in range(0, NT, 3): v[i:i+3] = src[i:i+3]
    streams[0,t] = v * inv_rms(v) * gl

@kernel(cores=CORES)
def prefill_copy(streams:Prompt, *, moves):
  for i in shard(streams.tiles[1]):
    for a,b in moves: streams[b,i] = load(streams[a,i])

@kernel(cores=CORES)
def prefill_last(streams:Prompt, out:Streams, live:int):
  with on(core.id < 5 * NT):
    r, t = core.id // NT, core.id % NT
    out[r, t] = load(streams[r, live.clamp(1, streams.tiles[1])-1, t])

@kernel(cores=CORES)
def prepare_rows(streams:Spec, gamma:Tile[f32,"norms",NT,1], x:RowMajor[bf16,3,"length",144,1,16],
                 queries:Queries=None, *, n_s, rows):
  for j, t in shard(rows, streams.shape[1]):
    src = reg(load(streams[j,t])) if queries is None else mix(load(streams[:n_s,t]), load(queries[j]))
    packed = sram(RowMajor[bf16, *VECTOR.shape])
    packed[...] = src * inv_rms(src) * load(gamma[j])
    x[j,t] = packed

@kernel(cores=CORES)
def prefill_project(x:RowMajor[bf16,"sources","length","kt",1,16], w:Tile[bf16,"n","kt","width"],
                    out:RowMajor[f32,"padded","cols",1,16], *, x_map=((0,0),), pad=0):
  """Keep a block of prompt rows in Dst across the full reduction, sharing SrcA over the batch."""
  rows = x.shape[1]
  n, kt, width = w.tiles
  batch = min(rows // 16, 4)
  slab = 16
  for m, job in shard(rows // (16*batch), n):
    first, source = 16 * batch * m, select(job, x_map)
    acc = full(Tile[f32, batch, width], 0.)
    for k0 in loop(0, kt, slab):
      a = load(w[job, k0:k0+slab], stages=3)
      b = load(x[source, first:first+16*batch, k0:k0+slab], stages=3)
      for k in loop(slab):
        weight = src_a(a[k])
        for i in range(batch): acc[i] += mm(b[16*i:16*i+16, k:k+1], weight)
    buf = sram(RowMajor[f32, batch, 16, width, 1, 16])
    for i in range(batch): buf[i] = acc[i]
    out[first+pad:first+pad+16*batch, job*width:job*width+width] = buf

History = Row[f32, "groups", 4, "width"]

@kernel(cores=CORES)
def prefill_residual(raw:Raw, ring:History, taps:History, streams:Row[f32,9,"length",144],
                     live:int, row:int, *, boundary, pad=0):
  """Read the previous chunk's four samples once. The last live rows seed the decode convolution ring."""
  size, width = streams.tiles[1], ring.tiles[2]
  for col in shard(144):
    j, k = col // width, col % width
    history = load(ring[j,:,k])
    series = sram(RowMajor[f32, size+4, 1, 16])
    series[:4].reshape(1,4,16)[...] = reg(history.reshape(1,4,16))
    series[4:] = raw[pad:,col]
    weights = load(taps[j,:,k])
    w = [reg(weights[i:i+1], bcast=Broadcast.ROW) for i in range(4)]
    for t in loop(0, size, 16):
      def value(i): return series[t+4-i:t+20-i].reshape(*FACE.shape)
      v = reg(value(0) * (w[0] + 1.))
      for i in (1,2,3): v += value(i)*w[i]
      dst = streams[row.clamp(0,8), t:t+16, col]
      y = v * (1./math.sqrt(5))
      if not boundary: y = y + load(dst).reshape(FACE)
      dst[...] = reg(y)
    for i in loop(4):
      end = live.clamp(1, size) + 3
      last = (end - (end-i) % 4).clamp(0, size+3)
      ring[j,i,k] = reg(series[last:last+1])

QKV = RowMajor[f32, "padded", 68, 1, 8, 16]
QueriesByHead = RowMajor[bf16, 24, "length", 8, 1, 16]
Sinks = Row[f32, 24, "length", 1]

@kernel(cores=16)
def prefill_history(history:KVHistory, qkv:QKV):
  i, kv = core.id // 8, core.id % 8
  buf = sram(RowMajor[f32, 4, 8, 16])
  buf[...] = reg(load(history[i, kv]).reshape(4, 8, 16))
  qkv[:4, QKV_K_T8+core.id] = buf

@kernel(cores=CORES)
def prefill_kv(qkv:QKV, ring:KVHistory, kv_w:KVHistory, cache:Cache, base:int, live:int, *, full):
  """Four rows per tap span the current chunk and its prefix of unfiltered history."""
  for t, j in shard(qkv.shape[0]-4, 16):
    i, kv = j // 8, j % 8
    taps = load(kv_w[i,kv])
    raw = load(qkv[t+1:t+5,QKV_K_T8+j])
    if full:
      coeff = load(qkv.reshape(qkv.shape[0], -1, 1, 16)[t+4,QKV_DYN_ROW + 2*i + kv // 4])
    def tap(k): return taps[k] + coeff[0,kv%4*4+k] if full else taps[k]
    cur = reg(raw[3])
    copy(pack(cur), ring[i,kv,t%4], where=(t < live) & (t+4 >= live))
    v = reg(cur * (tap(0)+1.))
    for k in (1,2,3): v += raw[3-k] * tap(k)
    v *= 1/3 if full else 1/math.sqrt(5)
    ss = (v*v).sum()
    norm = where(i == 0, minimum(rsqrt(ss + 1e-12) * math.sqrt(512), 1.), rsqrt(ss / 128 + 1e-6))
    at = (base // 16 + t // 16) % cache.tiles[1]
    copy(pack(v * norm, dtype=bf16).reshape(8,16), cache[kv,at,i,:,t%16], where=t < live)

@kernel(cores=CORES)
def prefill_queries(qkv:QKV, q_scale:Tile[f32,24,1](rows=8), r_scale:Row[f32,24,1], rel:Tile[bf16,16,17,4],
                    tau:Row[f32,"ctx"], queries:QueriesByHead, sinks:Sinks, biases:Row[f32,24,"length",17,4],
                    base:int, *, full):
  """Project relative logits directly into aligned 16-key blocks."""
  qkv_r = qkv.reshape(qkv.shape[0], -1, 1, 1, 16)
  for t,h in shard(queries.shape[1],24):
    last = tau.tiles[0]*16-1
    pos = minimum(base.clamp(0,last)+t,last)
    scale = [load(tau[pos//16])[0,pos%16]] if full else []
    r = reg(load(qkv_r[t+4,QKV_R_ROW+h]) * load(r_scale[h]))
    rb = pack(clip(r, 8., *scale), dtype=bf16)
    q = clip(reg(load(qkv[t+4,h]) * load(q_scale[h])), math.sqrt(512), *scale)
    buf = sram(RowMajor[bf16, 1, 8, 16])
    buf[...] = q
    queries[h,t] = buf
    sink = load(qkv_r[t+4,QKV_SINK_ROW+h//16])
    sinks[h,t] = reg(sink[0,0,h%16])
    for i in loop(minimum(pos//64+1,17)):
      weight = load(rel[t%16,i], stages=4)
      biases[h,t,i] = mm(rb, weight)


@kernel(cores=CORES)
def prefill_attend(qkv:QKV, queries:QueriesByHead, sinks:Sinks, biases:Row[f32,24,"length",68], cache:Cache,
                   out:RowMajor[bf16,1,"length",192,1,16], base:int, *, global_attn, extent=1024):
  """Causal 16-query by 16-key online softmax with the learned sink and gated output."""
  length = queries.shape[1]
  row, col = tile_idx()
  for h,m in shard(24, length//16):
    start = m*16
    query = load(queries[h,start:start+16])
    sink = load(sinks[h,start:start+16])
    mx, total = reg(sink.reshape(FACE)), full(FACE, 1.)
    o = full(Tile[f32,8], 0.)
    last = base.clamp(0, (1<<24)-1)//16 + m
    for d in loop(last+1 if global_attn else minimum(last+1, extent//16+1)):
      pair = load(cache[h//3,(last-d)%cache.tiles[1]], stages=4)
      bias = load(biases[h,start:start+16,minimum(d,65)])
      dot = full(FACE, 0.)
      for k in loop(8): dot += mm(query[:,k:k+1], pair[0,k].T)
      distance = row - col + 16*d
      valid = distance >= 0 if global_attn else (distance >= 0) & (distance < extent)
      scores = reg(where(valid, dot * (128**-0.5) + bias.reshape(FACE), -1e30))
      new = reg(maximum(mx, scores.max(-1)))
      alpha, prob = reg(exp(mx-new)), reg(exp(scores-new))
      total[...] = total*alpha + prob.sum(-1)
      mx[...] = new
      o *= alpha
      p = pack(prob, dtype=bf16)
      for i in (0,4): o[i:i+4] += mm(p, pair[1,i:i+4])
    gate = load(qkv[start+4:start+20,24+h]).reshape(16,8,1,16)
    out[0,start:start+16,h*8:h*8+8] = o / total * sigmoid(gate)

Mixed = RowMajor[f32, 3, 2, "length", 144, 1, 16]
Normed = RowMajor[bf16, 3, 2, "length", 144, 1, 16]
CtrlParts = Tile[f32, 3, "tiles", 8, 4]
Hidden = Tile[bf16, 3, "tiles", 4]

@kernel(cores=CORES)
def controller_inputs(streams:Prompt, queries:Queries, msg_queries:Tile[f32,48,NT,1], mixed:Mixed,
                      normed:Normed, first:int, *, n, n_s):
  """Messages are consumed once. Mix their two source rows on demand."""
  for j,t in shard(n,streams.tiles[1]):
    for i in (0,1):
      if not i: x = mix(load(streams[:n_s,t]), load(queries[j % queries.tiles[0]]))
      else: x = mix(load(streams[5:7,t]), load(msg_queries[minimum(first.clamp(0,47)+j,47)]))
      a, b = sram(RowMajor[f32,*VECTOR.shape]), sram(RowMajor[bf16,*VECTOR.shape])
      a[...] = x
      b[...] = x * inv_rms(x)
      mixed[j,i,t] = a
      normed[j,i,t] = b

@kernel(cores=CORES)
def controller_down(x:Normed, w:Tile[bf16,"n",8,3,12,4], parts:CtrlParts):
  for j,m,kp in shard(w.tiles[0], x.shape[2]//16, 8):
    k0 = kp%4*36
    a = load(x[j, kp//4, 16*m:16*m+16, k0:k0+36], stages=2)
    acc = full(Tile[f32,4], 0.)
    for o in loop(3):
      wt = load(w[j,kp,o], stages=3)
      for i in loop(12):
        k = 12*o+i
        acc += mm(a[:,k:k+1], wt[i])
    parts[j,m,kp] = acc

@kernel(cores=CORES)
def controller_reduce(parts:CtrlParts, hidden:Hidden, *, n):
  for j,m in shard(n,parts.tiles[1]):
    total = full(Tile[f32,4], 0.)
    for k in loop(8): total += load(parts[j,m,k])
    hidden[j,m] = total

@kernel(cores=CORES)
def controller_gate(mixed:Mixed, hidden:Hidden, w:Tile[bf16,"n",36,2,4,4], out:RowMajor[f32,3,"length",144,1,16]):
  for j,m,block in shard(w.tiles[0],hidden.tiles[1],36):
    h = load(hidden[j,m])
    weights = load(w[j,block], stages=2)
    f,g = full(Tile[f32,4], 0.), full(Tile[f32,4], 0.)
    for k in loop(4):
      f += mm(h[k], weights[0,k])
      g += mm(h[k], weights[1,k])
    a,z = (load(mixed[j,i,16*m:16*m+16,4*block:4*block+4]) for i in (0,1))
    out[j,16*m:16*m+16,4*block:4*block+4] = (1.-reg(tanh(f))) * a + reg(tanh(g))*z


class Prefill:
  """Storage and launch schedule reused for each contiguous chunk. Only the last chunk may be partial."""
  def __init__(self, model, size):
    self.model, self.size = model, size
    def alloc(shape, dtype=f32, **kwargs):
      return (Tensor.abstract if model.offline else Tensor.empty)(shape,dtype,**kwargs)
    def rows(shape, dtype=f32): return alloc((*shape,1,16),dtype,layout=ROW_MAJOR)
    tiles, cap = size//16, 128 + size//2
    self.streams = alloc((9,size,*VECTOR.shape))
    self.x = rows((3,size,144),bf16)
    self.qkv = rows((size+4,544))
    self.q = rows((24,size,8),bf16)
    self.sinks = alloc((24,size,*SCALAR.shape))
    self.bias = alloc((24,size,17,4,1,16))
    self.attn = rows((1,size,192),bf16)
    self.raw = rows((size+4,144))
    self.logits = rows((size,8))
    self.ids, self.weights = alloc((size,*SCALAR.shape),i32), alloc((size,*SCALAR.shape))
    self.mask = alloc((size,8,16),bf16)
    self.ranks, self.indices = alloc((size,8,16),i32), alloc((size,*SCALAR.shape),i32)
    self.group = rows((cap,16,144),bf16)
    self.group_w = alloc((cap,16,*SCALAR.shape))
    self.act = rows((cap,16,72),bf16)
    self.parts = rows((cap,16,144))
    self.mixed, self.normed = rows((3,2,size,144)), rows((3,2,size,144),bf16)
    self.ctrl_parts = alloc((3,tiles,8,4,16,16))
    self.hidden = alloc((3,tiles,4,16,16),bf16)
    self.gated = rows((3,size,144))

  def prepare(self,graph,i,p,who,row):
    l = self.model.layers[i]
    attn = who == 'akv'
    gamma = l.qkv_norms if attn else l.mlp_norm
    query = getattr(l, 'attn_query' if attn else 'mlp_query',None)
    if not p:
      graph.launch(prepare_rows,self.streams,gamma,self.x,*([query] if query is not None else []),n_s=row+1,rows=3 if attn and l.full else 1)
      return
    n = 3 if attn else 1
    first = 4*(i-self.model.loop.start) + (0 if attn else 3)
    down = getattr(l,who+'_down').view(n,8,3,12,4,16,16)
    fg = getattr(l,who+'_fg').view(n,36,2,4,4,16,16)
    graph.launch(controller_inputs,self.streams,query,self.model.message_queries,self.mixed,self.normed,first,n=n,n_s=row+1)
    graph.launch(controller_down,self.normed,down,self.ctrl_parts,n=n)
    graph.launch(controller_reduce,self.ctrl_parts,self.hidden,n=n)
    graph.launch(controller_gate,self.mixed,self.hidden,fg,self.gated,n=n)
    graph.launch(prepare_rows,self.gated.view(3,self.size,*VECTOR.shape),gamma,self.x,n_s=n,rows=n)

  def attention(self, graph, i, row, pos, live, p=0):
    l, c = self.model.layers[i], self.model.cache(i,p)
    self.prepare(graph,i,p,'akv',row)
    inputs = ((0,0),(204,1),(236,2),(268,0),(269,1),(270,2))
    n = l.qkv.shape[0]
    graph.launch(prefill_project,self.x,l.qkv.view(n,144,2,16,16),self.qkv,n=n,x_map=inputs if l.full else inputs[:4] if p else inputs[:1],pad=4)
    qkv = self.qkv.view(self.size+4,68,1,8,16)
    graph.launch(prefill_history,c.kv_ring,qkv)
    graph.launch(prefill_kv,qkv,c.kv_ring,l.kv_conv,c.kv,pos,live,full=l.full)
    graph.launch(prefill_queries,qkv,l.q_scale,l.r_scale,l.rel.view(16,17,4,16,16),self.model.tau,self.q,self.sinks,self.bias,pos,full=l.full)
    graph.launch(prefill_attend,qkv,self.q,self.sinks,self.bias.view(24,self.size,68,1,16),c.kv,self.attn,pos,global_attn=l.full)
    graph.launch(prefill_project,self.attn,l.o_prompt,self.raw,n=72,pad=4)
    boundary = i % self.model.cfg["n_layers_per_attn_res_block"] == 0
    row += boundary
    graph.launch(prefill_residual,self.raw,c.attn_ring,l.attn_conv,self.streams.view(9,self.size,144,1,16),live,row,boundary=boundary,pad=4)
    return row

  def mlp(self,graph,i,row,pos,live,p=0):
    l, c, s = self.model.layers[i], self.model.cache(i,p), self.model.s
    self.prepare(graph,i,p,'mlp',row)
    graph.launch(prefill_project,self.x,l.router_prompt,self.logits,n=8)
    graph.launch(prefill_topk,self.logits,l.bias,self.ids,self.weights,self.mask,live,scale=self.model.cfg["route_scale"])
    graph.launch(expert_scan,self.mask,s.triangle,self.ranks,s.ends)
    graph.launch(expert_dispatch,self.x.view(3*self.size,144,1,16),self.ids,self.weights,self.ranks,s.ends,s.plan,self.indices,self.group,self.group_w,live)
    graph.launch(expert_up,self.group,l.w13,s.ends,s.plan,self.group_w,self.act)
    graph.launch(expert_down,self.act,l.w2,s.ends,s.plan,self.parts)
    graph.launch(expert_combine,self.parts,self.indices,self.raw)
    graph.launch(prefill_residual,self.raw,c.mlp_ring,l.mlp_conv,self.streams.view(9,self.size,144,1,16),live,row,boundary=False,pad=4)

  def body(self,graph,pos,live):
    m,row = self.model,0
    graph.launch(prefill_embed,m.embed,m.s.tokens,m.embed_norm,self.streams,pos)
    for p,i in m.stages():
      if i == m.loop.start:
        graph.launch(prefill_copy,self.streams,moves=((2,5),(3,6),(7,0),(8,1)) if p else ((0,7),(1,8)))
        row = 1
      row = self.attention(graph,i,row,pos,live,p)
      self.mlp(graph,i,row,pos,live,p)
    graph.launch(prefill_last,self.streams,m.s.streams,live)
