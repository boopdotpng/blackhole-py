"""Exercise logical extents with nonzero physical padding. Run under the device lock."""
import numpy as np
from tinybh import Row, Spec, Tensor, Tile, cols, dram, dst, exp, f32, fpu, i32, kernel, loop, maximum, minimum, noc, pack, rows, sfpu, unpack, where

vector = Row[f32,7](valid=100)
matrix = Tile[f32,2,3](valid=(29,43))
left = Tile[f32](valid=(13,11))
right = Tile[f32](valid=(11,9))
product = Tile[f32](valid=(13,9))

@kernel(cores=1)
def stats(x:Spec):
  v = unpack.dst(noc.read(x))
  y = dram.alloc(x.spec)
  sums = dram.alloc(Row[f32,3])
  noc.write(pack(v+1),to=y)
  noc.write(pack(sfpu.sum(v+1,over=all)),to=sums[0])
  noc.write(pack(sfpu.max(v,over=all)),to=sums[1])
  noc.write(pack(sfpu.sum(exp(v),over=all)),to=sums[2])
  return y,sums

@kernel(cores=1)
def sliced(x:vector):
  out = dram.alloc(Row[f32,7])
  for i in loop(7):
    value = unpack.dst(noc.read(x[i]))
    noc.write(pack(sfpu.sum(value+1,over=all)),to=out[i])
  return out

@kernel(cores=1)
def columns(x:matrix):
  v = sfpu.max(unpack.dst(noc.read(x)),over=(0,rows))
  y = dram.alloc(v.spec)
  noc.write(pack(v),to=y)
  return y

@kernel(cores=1)
def strips(x:matrix):
  v = unpack.dst(noc.read(x))
  sums = sfpu.sum(v,over=(1,cols))
  y,z = dram.alloc(sums.spec),dram.alloc(Row[f32](valid=11))
  noc.write(pack(sums),to=y)
  noc.write(pack(v[1,2].row[12]+1),to=z)
  return y,z

@kernel(cores=1)
def mm(b:left, a:right):
  out = dram.alloc(product)
  acc = dst.alloc(product)
  fpu.mvmul(acc,unpack.b(noc.read(b)),unpack.a(noc.read(a)))
  noc.write(pack(acc),to=out)
  return out

@kernel(cores=1)
def pool(x:left, mask:Row[f32]):
  out = dram.alloc(Row[f32](valid=11))
  peak = dst.alloc(out.spec,-float('inf'))
  fpu.gmpool(peak,unpack.a(noc.read(x)),unpack.b(noc.read(mask)))
  noc.write(pack(peak),to=out)
  return out

@kernel(cores=1)
def integers(x:Row[i32,7](valid=100)):
  v = unpack.dst(noc.read(x))
  out = dram.alloc(Row[i32,2])
  noc.write(pack(sfpu.max(v,over=all)),to=out[0])
  noc.write(pack(sfpu.sum(v+1,over=all)),to=out[1])
  return out

@kernel(cores=1)
def compare(x:Tile[i32], y:Tile[i32]):
  a,b = unpack.dst(noc.read(x)),unpack.dst(noc.read(y))
  out, reduced = dram.alloc(Tile[i32,3]),dram.alloc(Row[i32])
  for i,v in enumerate((maximum(a,b),minimum(a,b),where(a<b,1,0))): noc.write(pack(v),to=out[i])
  noc.write(pack(sfpu.max(a,over=rows)),to=reduced)
  return out,reduced

def poison(data, spec):
  # Overwrite physical edge bits with non-neutral values, bypassing host zero-fill.
  x = Tensor.from_numpy(data,shape=spec)
  np.testing.assert_array_equal(x.numpy(),data)
  raw = Tensor(x.mem,x.shape,x.dtype).numpy()
  raw[raw == 0] = 3
  t = Tensor.from_numpy(raw)
  return Tensor(t.mem,t.shape,t.dtype,valid=spec.valid)

def check():
  for spec in (vector,matrix):
    data = -(np.arange(np.prod(spec.logical_shape),dtype='f')%7+1).reshape(spec.logical_shape)
    t = poison(data,spec)
    y,sums = stats(t)
    np.testing.assert_array_equal(y.numpy(),data+1)
    np.testing.assert_allclose(sums.numpy()[:,0,0],[(data+1).sum(),data.max(),np.exp(data).sum()],rtol=5e-5)
    raw = Tensor(y.mem,y.shape,y.dtype).numpy()
    expected = Tensor.from_numpy(data+1,shape=spec)
    np.testing.assert_array_equal(raw,Tensor(expected.mem,y.shape,y.dtype).numpy())
    if spec == vector:
      expected = np.add.reduceat(data+1,np.arange(0,len(data),16))
      np.testing.assert_array_equal(sliced(t).numpy()[:,0,0],expected)
    else:
      np.testing.assert_array_equal(columns(t).numpy(),data.max(0))
      y,z = strips(t)
      np.testing.assert_array_equal(y.numpy(),np.repeat(data.sum(1)[:,None],16,axis=1))
      np.testing.assert_array_equal(z.numpy(),data[-1,32:]+1)
      np.testing.assert_array_equal(Tensor.from_numpy(y.numpy(),shape=y.arg_spec()).numpy(),y.numpy())
    print(f"{spec.logical_shape} logical elements, pointwise, pack and reductions passed")
  a,b = [-(np.arange(np.prod(s.logical_shape),dtype='f')%7+1).reshape(s.logical_shape) for s in (left,right)]
  np.testing.assert_array_equal(mm(poison(a,left),poison(b,right)).numpy(),a@b)
  print("Partial M, K and N matrix multiply passed")
  ones = Tensor.from_numpy(np.ones((1,16),dtype='f'))
  np.testing.assert_array_equal(pool(poison(a,left),ones).numpy(),a.max(axis=0))
  lo,hi = np.iinfo('i').min,np.iinfo('i').max
  for data in (-np.arange(1,101,dtype='i'),np.full(100,lo,dtype='i'),np.resize(np.array([lo,-1,hi,1],dtype='i'),100)):
    sums = integers(poison(data,Row[i32,7](valid=100))).numpy()
    np.testing.assert_array_equal(sums[:,0,0],[data.max(),(data+1).sum(dtype='i')])
  edge = np.resize(np.array([lo,lo+1,-5,-1,0,1,5,hi-1,hi],dtype='i'),16)
  x,y = np.meshgrid(edge,edge)
  actual,reduced = compare(Tensor.from_numpy(x),Tensor.from_numpy(y))
  np.testing.assert_array_equal(actual.numpy(),np.stack([np.maximum(x,y),np.minimum(x,y),x<y]))
  np.testing.assert_array_equal(reduced.numpy(),x.max(0,keepdims=True))
  print("GMPOOL, signed integer comparisons and identities passed")

if __name__ == "__main__": check()
