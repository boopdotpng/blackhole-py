from tinybh import Buffer, dtypes
from tinybh.raw import raw_kernel
# required for raw kernel
from tinybh.autogen import cfg, tensix as ten

a = Buffer.randn((32,32), dtypes.bf16)
b = Buffer.randn((32,32), dtypes.bf16)

@raw_kernel
