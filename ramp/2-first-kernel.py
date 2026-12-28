from tinybh import dtypes, bh, Buffer
# required for raw kernel
from tinybh.autogen import cfg, tensix as ten

a = Buffer.randn((32,32), dtypes.bf16)
b = Buffer.randn((32,32), dtypes.bf16)

@bh.raw_kernel
