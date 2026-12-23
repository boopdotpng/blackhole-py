"""Hardware check for the two physical Dst layouts. Run under the device lock."""
import numpy as np
from tinybh import A, B, D, BF16, F32, PACK, Tensor, all_cores, copy, core, dtypes, empty, gmpool, kernel, loop, mm, on, output, pack
from tinybh.kernel.place import adj16, adj32

@kernel(cores=1)
def reinterpret(x, *, dtype):
  view = D(copy(x), at=0).read(dtype)
  y = output(view.shape, dtype)
  for i in range(0, view.shape[0], 4): copy(pack(view[i:i+4]), y[i:i+4])
  return y

@kernel(cores=1)
def banks(x, ones):
  a, b = copy(x), copy(ones)
  l, r = A(b), B(a)
  result = output((5, *x.shape))
  vals = (D(D(r)+2*D(l)), D(A(B(a).T())), D(B(a)), mm(empty(x.shape), A(b), B(a).T()), D(b))
  for i, v in enumerate(vals): copy(pack(v, mask=(1,16) if i == 4 else None), result[i])
  pool = output((1,1,16))
  copy(pack(gmpool(empty(pool.shape), A(b), B(b[:, :1]))), pool)
  return result, pool

@kernel(cores=4)
def ring(x, *, depth):
  y = output((4, *x.shape))
  bias = D(2., x.shape[1:], d=1)
  for i in loop(x.shape[0]):
    tile = D(copy(x[i], route=all_cores(), d=depth), d=2)
    with on(PACK): z = D(tile + bias, d=2)
    copy(pack(z), y[core.id, i])
  return y

@kernel(cores=1)
def codec(x, *, dtype):
  q = pack(D(copy(x)), dtype=dtype)
  y = output(x.shape)
  copy(pack(D(A(q)), dtype=F32), y)
  return y

def main():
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
