import tinybh as bh


@bh.kernel(cores=4)
def activate(x: bh.Tile[bh.bf16, "n"], bias: bh.Tile[bh.f32]):  # noqa: F821
  out = bh.dram.alloc(x)
  b = bh.load(bias)
  for i in bh.shard(x.tiles[0]):
    out[i] = bh.silu(bh.load(x[i]) + b)
  return out


@bh.kernel(cores=1)
def two_products(x: bh.L1[bh.Row[bh.bf16, 8]], w: bh.Tile[bh.bf16, 2, 8, 4]):
  def step(k, a, b):
    left = bh.unpack.b(x[k])
    return (bh.fpu.mvmul(a, left, bh.unpack.a(bh.noc.read(w[0, k]))),
            bh.fpu.mvmul(b, left, bh.unpack.a(bh.noc.read(w[1, k]))))

  out = bh.dram.alloc(bh.Row[bh.f32, 2, 4])
  out[...] = bh.dst.stack(bh.fold(8, (bh.dst.zeros(bh.Row[bh.f32, 4]), bh.dst.zeros(bh.Row[bh.f32, 4])), step))
  return out


@bh.kernel(cores=1)
def attention(query: bh.Tile[bh.bf16], keys_t: bh.Tile[bh.bf16, "n"], values: bh.Tile[bh.bf16, "n"], initial_max: bh.Tile[bh.f32]):  # noqa: F821
  q = bh.noc.read(query[0])

  def step(k, m, l, o):
    s = bh.fpu.mvmul(bh.dst.zeros(()), bh.unpack.b(q), bh.unpack.a(bh.noc.read(keys_t[k])))
    peak = bh.sfpu.maximum(m, bh.sfpu.row_max(s))
    scale, p = bh.exp2(m - peak), bh.exp2(s - peak)
    return peak, l * scale + bh.sfpu.row_sum(p), bh.fpu.mvmul(o * scale, bh.unpack.b(bh.pack(p)), bh.unpack.a(bh.noc.read(values[k])))

  _, l, o = bh.fold(keys_t.tiles[0], (bh.load(initial_max[0]), bh.dst.zeros(()), bh.dst.zeros(())), step)
  return bh.noc.write(o / l)
