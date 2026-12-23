"""Hardware check for the two physical Dst layouts. Run under the device lock."""
import numpy as np
from tinybh import (PACK, Row, RowMajor, Spec, Tensor, Tile, all_cores, bf16, core, dtypes, f32, fpu, full, gmpool,
                    i32, kernel, load, loop, mm, on, output, pack, reg, src_a, src_b, tile_idx, where)
from tinybh.kernel.place import adj16, adj32

@kernel(cores=1)
def reinterpret(x:Spec, *, dtype):
  view = reg(load(x), at=0).read(dtype)
  y = output(view.spec)
  for i in range(0, view.tiles[0], 4): y[i:i+4] = view[i:i+4]
  return y

@kernel(cores=1)
def banks(x:Tile[f32,1], ones:Tile[f32,1]):
  a, b = load(x), load(ones)
  l, r = src_a(b), src_b(a)
  result = output(Tile[f32,5,1])
  result[0] = reg(r) + 2*reg(l)
  result[1] = reg(src_a(src_b(a).T))
  result[2] = reg(src_b(a))
  result[3] = mm(a.T, b)
  result[4] = pack(reg(b), mask=(1,16))
  pool = output(Row[f32,1])
  pool[...] = gmpool(b, b[:, :1])
  return result, pool

@kernel(cores=4)
def ring(x:Tile[f32,'n',1], *, depth):
  y = output(Tile[f32,4,*x.tiles])
  bias = full(Tile[f32,1], 2., stages=1)
  for i in loop(x.tiles[0]):
    tile = reg(load(x[i], route=all_cores(), stages=depth), stages=2)
    with on(PACK): z = reg(tile + bias, stages=2)
    y[core.id, i] = z
  return y

@kernel(cores=1)
def codec(x:Tile[f32,4], *, dtype):
  q = pack(reg(load(x)), dtype=dtype)
  y = output(x.spec)
  y[...] = reg(src_a(q))
  return y

@kernel(cores=1)
def transpose(x:Tile[bf16,4]):
  y = output(x.spec)
  y[...] = load(x).T
  return y

@kernel(cores=1)
def elementwise(x:Tile[f32], b:Tile[f32]):
  a, b = load(x), load(b)
  y = output(Tile[f32,4])
  y[0], y[1], y[2] = fpu("add",a,b), fpu("sub",a,b), fpu("mul",a,b)
  acc = full(Tile[f32,2], 1.)
  acc[0] += fpu("sub", a, b)
  acc[1] *= 3.
  y[3] = acc[0] + acc[1]
  return y

@kernel(cores=1)
def matrix(x:RowMajor[f32,16,32], bias:Row[f32,2]):
  a = reg(load(x))
  y, z = output(x.spec), output(Tile[f32,2])
  z[...] = a
  y[...] = a + load(bias)
  return y, z

@kernel(cores=1)
def reductions(x:Tile[f32,2,3]):
  a = reg(load(x))
  u, v, w, z = a.sum(0), a.max(-3), a.sum((1,-2)), a.sum()
  out = [output(value.spec) for value in (u,v,w,z)]
  for dst,value in zip(out,(u,v,w,z)): dst[...] = value
  return tuple(out)

@kernel(cores=1)
def indices(x:Tile[f32,2]):
  row, col = tile_idx()
  v = reg(load(x))
  index, y = output(Tile[i32]), output(x.spec)
  index[...] = row*16 + col
  y[...] = where(row < col, v, v[0])
  return index, y

@kernel(cores=1)
def padded(x:Tile[f32](pad=(11,13))):
  y = output(x.spec)
  a = reg(load(x))
  y[...] = a+1.
  z = output(Row[f32])
  z[...] = a.sum()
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

  x, bias = data[:2].reshape(16,32), data[2,:2].reshape(2,1,16)
  y, z = matrix(Tensor.from_numpy(x,shape=RowMajor[f32,16,32]),Tensor.from_numpy(bias))
  np.testing.assert_array_equal(z.numpy(),x.reshape(16,2,16).transpose(1,0,2))
  np.testing.assert_array_equal(y.numpy(),x+bias.ravel())
  a = (np.arange(6*256,dtype='f') % 31 - 14).reshape(2,3,16,16)
  u,v,w,z = reductions(Tensor.from_numpy(a))
  np.testing.assert_array_equal(u.numpy(),a.sum(0,keepdims=True))
  np.testing.assert_array_equal(v.numpy(),a.max(1,keepdims=True))
  np.testing.assert_array_equal(w.numpy(),a.sum((1,2),keepdims=True))
  np.testing.assert_array_equal(z.numpy(),np.full((1,1,1,16),a.sum()))
  idx, selected = indices(Tensor.from_numpy(data[:2]))
  np.testing.assert_array_equal(idx.numpy(),np.arange(256).reshape(16,16))
  row,col = np.indices((16,16))
  np.testing.assert_array_equal(selected.numpy(),np.where(row < col,data[:2],data[0]))
  x = x[:11,:13]
  y,z = padded(Tensor.from_numpy(x,shape=Tile[f32](pad=(11,13))))
  np.testing.assert_array_equal(y.numpy(),x+1)
  np.testing.assert_array_equal(z.numpy(),np.full((1,16),x.sum()))
  print('Row-major, broadcasting, signed axes, tile coordinates and padding passed')

def main():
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
