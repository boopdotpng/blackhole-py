"""Hardware check for the two physical Dst layouts. Run under the device lock."""
import numpy as np
from tinybh import (CommandGraph, L1, Mut, PACK, ROW_MAJOR, Row, RowMajor, Spec, Tensor, Tile, all_cores, bf16, core, dram, dst, dtypes, exp,
                    f32, fpu, i32, kernel, loop, noc, on, pack, rows, sfpu, tile_idx, unpack, where)
from tinybh.kernel.place import adj16, adj32

@kernel(cores=1)
def reinterpret(x:Spec, *, dtype):
  view = unpack.dst(noc.read(x), at=0).read(dtype)
  y = dram.alloc(view.spec)
  for i in range(0, view.tiles[0], 4): noc.write(pack(view[i:i+4]), to=y[i:i+4])
  return y

@kernel(cores=1)
def banks(x:Tile[f32,1], ones:Tile[f32,1]):
  a, b = noc.read(x), noc.read(ones)
  l, r = unpack.a(b), unpack.b(a)
  result = dram.alloc(Tile[f32,5,1])
  noc.write(pack(unpack.dst(r) + 2*unpack.dst(l)), to=result[0])
  noc.write(pack(unpack.dst(unpack.a(unpack.b(a).T))), to=result[1])
  noc.write(pack(unpack.dst(unpack.b(a))), to=result[2])
  product = dst.alloc(x.spec)
  fpu.mvmul(product, unpack.b(a).T, unpack.a(b))
  noc.write(pack(product), to=result[3])
  noc.write(pack(unpack.dst(b), mask=(1,16)), to=result[4])
  pool = dram.alloc(Row[f32,1])
  peak = dst.alloc(pool.spec, -float('inf'))
  fpu.gmpool(peak, unpack.a(b), unpack.b(b.row[0]))
  noc.write(pack(peak), to=pool)
  return result, pool

@kernel(cores=4)
def ring(x:Tile[f32,'n',1], *, depth):
  y = dram.alloc(Tile[f32,4,*x.tiles])
  bias = dst.alloc(Tile[f32,1], 2., stages=1)
  for i in loop(x.tiles[0]):
    tile = unpack.dst(noc.read(x[i], multicast=all_cores(), stages=depth), stages=2)
    z = dst.alloc(tile.spec, tile + bias, stages=2, thread=PACK)
    noc.write(pack(z), to=y[core.id, i])
  return y

@kernel(cores=1)
def codec(x:Tile[f32,4], *, dtype):
  q = pack(unpack.dst(noc.read(x)), dtype=dtype)
  y = dram.alloc(x.spec)
  noc.write(pack(unpack.dst(unpack.a(q)), dtype=f32), to=y)
  return y

@kernel(cores=1)
def transpose(x:Tile[bf16,4]):
  y = dram.alloc(x.spec)
  noc.write(pack(unpack.dst(unpack.a(noc.read(x), T=True))), to=y)
  return y

@kernel(cores=1)
def elementwise(x:Tile[f32], b:Tile[f32]):
  a, b = unpack.a(noc.read(x)), unpack.b(noc.read(b))
  y = dram.alloc(Tile[f32,4])
  for i, op in enumerate((fpu.elwadd, fpu.elwsub, fpu.elwmul)):
    result = dst.alloc(x.spec, fill=None)
    op(result, a, b)
    noc.write(pack(result), to=y[i])
  acc = dst.alloc(Tile[f32,2], 1.)
  fpu.elwsub(acc[0], a, b, acc=True)
  acc[1] *= 3.
  noc.write(pack(acc[0] + acc[1]), to=y[3])
  return y

@kernel(cores=1)
def matrix(x:RowMajor[f32,16,32], bias:Row[f32,2]):
  a = unpack.dst(noc.read(x))
  y, z = dram.alloc(x.spec), dram.alloc(Tile[f32,2])
  noc.write(pack(a), to=z)
  noc.write(pack(a + unpack.dst(noc.read(bias)), layout=ROW_MAJOR), to=y)
  return y, z

@kernel(cores=1)
def batch(x:Tile[f32,3,2], thresholds:Row[f32,2]):
  y = dram.alloc(RowMajor[f32,48,32])
  t = unpack.dst(noc.read(thresholds))
  mask = t > 0.
  tiles = noc.read(x)
  acc = dst.alloc(x.spec, fill=None)
  for i in range(3): acc[i].set(where(mask, unpack.dst(tiles[i]), 0.))
  noc.write(pack(acc, layout=ROW_MAJOR), to=y)
  return y

@kernel(cores=1)
def reductions(x:Tile[f32,2,3]):
  a = unpack.dst(noc.read(x))
  values = sfpu.sum(a,over=0), sfpu.max(a,over=-1), sfpu.sum(a,over=(1,rows)), sfpu.sum(a,over=all)
  out = [dram.alloc(value.spec) for value in values]
  for buf,value in zip(out,values): noc.write(pack(value),to=buf)
  return tuple(out)

@kernel(cores=1)
def regroup(x:Tile[f32,2]):
  d = unpack.dst(noc.read(x))
  single = dram.alloc(Row[f32,2])
  packed = dram.alloc(x.spec)
  tall = dram.alloc(Tile[f32,1])
  noc.write(pack(d.row[7]+1),to=single)
  d.row[3].set(d.row[9])
  d.as_rows()[14:18] += 1
  noc.write(pack(d),to=packed)
  r = unpack.dst(noc.read(x[0].as_rows()))
  noc.write(pack(r.as_faces()),to=tall)
  return single,packed,tall

@kernel(cores=1)
def short_update(x:Tile[f32](rows=2)):
  d = unpack.dst(noc.read(x))
  y = dram.alloc(x.spec)
  d.row[1].set(d.row[0]+1)
  noc.write(pack(d+2),to=y)
  return y

@kernel(cores=1)
def indices(x:Tile[f32,2]):
  row, col = tile_idx()
  v = unpack.dst(noc.read(x))
  index, y = dram.alloc(Tile[i32]), dram.alloc(x.spec)
  noc.write(pack(dst.alloc(index.spec, row*16 + col)), to=index)
  noc.write(pack(where(row < col, v, v[0])), to=y)
  return index, y

@kernel(cores=1)
def snapshots(x:Tile[f32], weights:Row[f32]):
  d = unpack.dst(noc.read(x))
  w = noc.read(weights)
  old = d * 2
  a = d + w.elem[0]
  pack(dst.alloc(w.spec, 0.25), to=w)
  b = d + w.elem[0]
  d.set(1.)
  z = sum(exp(old+w.elem[i]) for i in range(8))
  out = dram.alloc(Tile[f32,5])
  for i,value in enumerate((old,a,b,d,z)): noc.write(pack(value),to=out[i])
  return out

@kernel(cores=1)
def padded(x:Tile[f32](valid=(11,13))):
  y, z = dram.alloc(x.spec), dram.alloc(Row[f32])
  a = unpack.dst(noc.read(x))
  noc.write(pack(a+1.), to=y)
  noc.write(pack(sfpu.sum(a,over=all)), to=z)
  return y, z

def check_faces():
  data = np.arange(4*256,dtype=np.float32).reshape(4,16,16) % 197 - 94
  bf = (data.view(np.uint32) >> 16).astype(np.uint16)
  np.testing.assert_array_equal(transpose(Tensor.from_numpy(bf,dtype=bf16)).numpy(), bf.swapaxes(-2,-1))
  x, b = data[:2]
  y = elementwise(Tensor.from_numpy(x),Tensor.from_numpy(b))
  result = y.numpy()
  for n,ref in enumerate((x+b,x-b,x*b,x-b+4)):
    np.testing.assert_array_equal(result[n],ref)
  print('BF16 transpose, FPU arithmetic and slice updates passed')
  v = x / 128
  old, a, b, d, z = snapshots(Tensor.from_numpy(v), Tensor.from_numpy(data[0,:1])).numpy()
  np.testing.assert_array_equal(old, v*2)
  np.testing.assert_array_equal(a, v+x[0,0])
  np.testing.assert_array_equal(b, v+0.25)
  np.testing.assert_array_equal(d, 1.)
  np.testing.assert_allclose(z, 8*np.exp(2*v+0.25), rtol=5e-5)
  print("Dst and L1 snapshots across writes and a split SFPU expression passed")

  x, bias = data[:2].reshape(16,32), data[2,:2].reshape(2,1,16)
  y, z = matrix(Tensor.from_numpy(x,shape=RowMajor[f32,16,32]),Tensor.from_numpy(bias))
  np.testing.assert_array_equal(z.numpy(),x.reshape(16,2,16).transpose(1,0,2))
  np.testing.assert_array_equal(y.numpy(),x+bias.ravel())
  a = (np.arange(6*256,dtype='f') % 31 - 14).reshape(2,3,16,16)
  b = a.reshape(3,2,16,16)
  threshold = (np.arange(32,dtype='f') % 3 - 1).reshape(2,1,16)
  tiled = batch(Tensor.from_numpy(b),Tensor.from_numpy(threshold))
  np.testing.assert_array_equal(tiled.numpy(), np.where(threshold>0,b,0.).transpose(0,2,1,3).reshape(48,32))
  u,v,w,z = reductions(Tensor.from_numpy(a))
  np.testing.assert_array_equal(u.numpy(),a.sum(0))
  np.testing.assert_array_equal(v.numpy(),a.max(1))
  np.testing.assert_array_equal(w.numpy(),a.sum((1,2))[:,None])
  np.testing.assert_array_equal(z.numpy(),np.full((1,16),a.sum()))
  values = (data[:2] * np.float32(0.135791)).copy()
  single,packed,tall = regroup(Tensor.from_numpy(values))
  np.testing.assert_array_equal(single.numpy(),values[:,7:8]+1)
  np.testing.assert_array_equal(tall.numpy(),values[:1])
  values[:,3] = values[:,9]
  values.reshape(-1,16)[14:18] += 1
  np.testing.assert_array_equal(packed.numpy(),values)
  short = short_update(Tensor.from_numpy(data[0,:2]))
  np.testing.assert_array_equal(short.numpy(),np.stack([data[0,0]+2,data[0,0]+3]))
  print("Lossless Dst row reads, sliced updates and face regrouping passed")
  idx, selected = indices(Tensor.from_numpy(data[:2]))
  np.testing.assert_array_equal(idx.numpy(),np.arange(256).reshape(16,16))
  row,col = np.indices((16,16))
  np.testing.assert_array_equal(selected.numpy(),np.where(row < col,data[:2],data[0]))
  x = x[:11,:13]
  y,z = padded(Tensor.from_numpy(x,shape=Tile[f32](valid=(11,13))))
  np.testing.assert_array_equal(y.numpy(),x+1)
  np.testing.assert_array_equal(z.numpy(),np.full((1,16),x.sum()))
  print('Row-major, broadcasting, signed axes, tile coordinates and padding passed')

@kernel(cores=1)
def increment(x:Mut[Tile[f32]]):
  noc.write(pack(unpack.dst(noc.read(x))+1),to=x)

@kernel(cores=3)
def owned(a:Mut[L1[Tile[f32]]], b:Mut[L1[Tile[f32]]], *, init):
  out = dram.alloc(Tile[f32,3])
  for cond,buf in ((core.id!=1,a),(core.id==1,b)):
    with on(cond):
      if init: pack(dst.alloc(Tile[f32],2.),to=buf)
      noc.write(buf,to=out[core.id])
  return out

def check_reset():
  x = Tensor.from_numpy(np.full((16,16),2,dtype='f'))
  alias, mem = x.view(16,1,16), x.mem
  graph = CommandGraph()
  graph(increment,x)
  program = graph.compile()
  program.run(wait=True)
  np.testing.assert_array_equal(x.numpy(),3)
  assert x.zero_() is x and x.mem is mem
  np.testing.assert_array_equal(alias.numpy(),0)
  program.run(wait=True)
  np.testing.assert_array_equal(x.numpy(),1)
  for s in (Row[f32,7](valid=100),RowMajor[f32,3,16],RowMajor[i32,17]):
    t = Tensor.from_numpy(np.ones(s.logical_shape,dtype='i' if s.dtype is i32 else 'f'),shape=s)
    np.testing.assert_array_equal(t.zero_().numpy(),0)
  a,b = (Tensor.l1(Tile[f32],cores=mask) for mask in (5,2))
  np.testing.assert_array_equal(owned(a,b,init=True).numpy(),2)
  a.zero_()
  result = owned(a,b,init=False).numpy()
  np.testing.assert_array_equal(result[[0,2]],0)
  np.testing.assert_array_equal(result[1],2)
  print("In-place reset, graph replay, DRAM aliases and disjoint L1 owners passed")

def main():
  check_reset()
  check_faces()
  # Both halves encode positive normal BF16 values. Dst stores the BF16
  # exponent below the mantissa. Only the high FP32 half is encoded on write.
  i = np.arange(1024, dtype=np.uint32)
  wide = (((0x3f00+i)<<16) | ((i&127)<<8) | (120+i//128)).reshape(4,16,16).view(np.float32)
  phys = np.empty((128,16), np.uint16)
  for i,r in enumerate(wide.reshape(64,16).view(np.uint32)):
    phys[adj32(i)] = r>>16
    phys[adj32(i)+8] = ((r&255)<<7) | ((r>>8)&127)
  narrow = phys[[adj16(i) for i in range(128)]].reshape(8,16,16)
  bf, fp = dtypes.bfloat16, dtypes.float32
  for x,y,src,target in ((wide,narrow,fp,bf), (narrow,wide,bf,fp)):
    out = reinterpret(Tensor.from_numpy(x, dtype=src), dtype=target)
    np.testing.assert_array_equal(out.numpy().view(np.uint16), y.view(np.uint16))
    print(f'{src} -> {target} matched all {y.nbytes} bytes')

  x = np.arange(256, dtype=np.float32).reshape(1,16,16) - 128
  ones = np.ones_like(x)
  actual, pool = banks(Tensor.from_numpy(x), Tensor.from_numpy(ones))
  xt = x.swapaxes(-1,-2)
  np.testing.assert_array_equal(actual.numpy(), [x+2, xt, x, xt@ones, np.pad(ones[:,:1], ((0,0),(0,15),(0,0)))])
  np.testing.assert_array_equal(pool.numpy(), ones[:,:1])
  for dtype in (dtypes.bfp4, dtypes.bfp8, dtypes.fp8e4m3):
    data = np.repeat(ones, 4, axis=0) * np.array([1.,-2.,.5,4.], dtype='f')[:,None,None]
    np.testing.assert_array_equal(codec(Tensor.from_numpy(data), dtype=dtype).numpy(), data)
  a = np.arange(17*256, dtype='f').reshape(17,1,16,16)
  for d in (1,3,8):
    y = ring(Tensor.from_numpy(a), depth=d).numpy()
    np.testing.assert_array_equal(y, np.broadcast_to(a + 2, y.shape))
  print('Banks, masks, codecs, mixed-depth SFPU and multicast rings passed')

if __name__ == '__main__': main()
