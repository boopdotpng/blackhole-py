"""
We'll write a+b (bf16) on tenstorrent blackhole at the lowest level that the compiler supports. 5 separate binaries, one for each core, showing the difficulty of writing kernels by hand.
"""
from tinybh import compiler, dtypes
from tinybh.compiler.ir import Core, FpuOp, Kernel, Space, SrcReg

# define a kernel named "add" using 1 core.
# grid is like launchdims on cuda.
# this will run on core 0,0
k = Kernel("add", grid=(1,1))
print(k)
