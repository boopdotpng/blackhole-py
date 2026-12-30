from tinybh import Buffer, dtypes
import tinybh as bh
from tinybh.raw import RawStreams, raw_kernel
# required for raw kernel
from tinybh.autogen import cfg, tensix as ten
import numpy as np # reference

"""
No Blackhole card? Set `NULL=1` (e.g. `NULL=1 DEBUG=2 python3 ramp/2-first-kernel.py` or
`NULL=1 VIZ=1 python3 ramp/2-first-kernel.py`) to run the full compiler, safety checks,
precision audit, cycle simulator, and VIZ offline.

There are two levels you can write blackhole kernels at. This is what a "raw kernel" looks like. You write all the tensix (and optionally risc-v) instructions. Note how complicated and error-prone this is.

In practice, you never need to write at this layer, because the compiler guarantees roofline; this is for teaching. This is the 2nd-to-last lowering stage in our compiler.

After this, we'll write this kernel in the DSL.
"""
a = Buffer.from_numpy(np.random.randn(8, 16).astype(np.float32), dtypes.bf16, tilize=True)
b = Buffer.from_numpy(np.random.randn(8, 16).astype(np.float32), dtypes.bf16, tilize=True)
c = Buffer.empty(8, 16, dtypes.bf16)

@raw_kernel(cores=1, name="raw_add")
def raw_add(k: RawStreams, a, b, c):
  # allocate space in the core's L1 for the 3 buffers
  buf_a, buf_b, buf_c = k.alloc_l1(a), k.alloc_l1(b), k.alloc_l1(c)

  # issue noc reads pull A and B (dram) into L1
  k.brisc.read(a, to=buf_a)
  k.brisc.read(b, to=buf_b)
  # need to wait for the noc buffers to enter, then hit the CB counter
  # trisc->brisc and trisc->ncrisc syncs cannot happen
  # through tensix sempahores (stallwait/hardware sems)
  # so you sync manually thru a control word
  k.sync(k.brisc, k.trisc0)

  # 2. TRISC0: L1 -> srcA (unpacker 0) and srcB (unpacker 1), setting DValid
  u0, u1 = cfg.UNPACK
  k.trisc0.cfg(
    u0.in_fmt(cfg.DF.FLOAT16_B), u0.out_fmt(cfg.DF.FLOAT16_B),
    u0.context_in_fmt[0](cfg.DF.FLOAT16_B), u0.context_out_fmt[0](cfg.DF.FLOAT16_B),
    u0.x_dim(a.numel), u0.y_dim(1), u0.z_dim(1), u0.w_dim(0),
    u0.row_stride(32), u0.face_stride(a.nbytes), u0.unpack_to_dst[0](0),
    u0.tile_x_dim[0](a.numel), u0.dst_addr[0](64), cfg.THREAD.srca_override_addr(1),
    u0.base_addr[0](buf_a // 16 - 1),
  )
  k.trisc0.SETADCZW(counters=ten.Adc.UNPACK0, mask=15)
  k.trisc0.SETADCXY(counters=ten.Adc.UNPACK0, mask=11)
  k.trisc0.SETADCXX(counters=ten.Adc.UNPACK0, x_end=a.numel - 1)
  k.trisc0.UNPACR(unpacker=0, per_ctx=1, set_dvalid=1, last=1)

  k.trisc0.cfg(
    u1.in_fmt(cfg.DF.FLOAT16_B), u1.out_fmt(cfg.DF.FLOAT16_B),
    u1.context_in_fmt[0](cfg.DF.FLOAT16_B), u1.context_out_fmt[0](cfg.DF.FLOAT16_B),
    u1.x_dim(b.numel), u1.y_dim(1), u1.z_dim(1), u1.w_dim(0),
    u1.row_stride(32), u1.face_stride(b.nbytes), u1.unpack_to_dst[0](0),
    u1.base_addr[0](buf_b // 16 - 1),
  )
  k.trisc0.SETADCZW(counters=ten.Adc.UNPACK1, mask=15)
  k.trisc0.SETADCXY(counters=ten.Adc.UNPACK1, mask=11)
  k.trisc0.SETADCXX(counters=ten.Adc.UNPACK1, x_end=b.numel - 1)
  k.trisc0.UNPACR(unpacker=1, per_ctx=1, set_dvalid=1, last=1)

  # 3. TRISC1: FPU ELWADD (stalls on srcA/srcB DValid automatically, clears both on release)
  #    Then wait for MATH to finish before posting sem0
  k.trisc1.ELWADD(release=ten.Release.AB)
  # Try commenting out the next line and re-running — check_words() catches it at compile time!
  k.trisc1.STALLWAIT(stall=ten.Stall.SYNC, wait=ten.Wait.MATH)
  k.trisc1.SEMPOST(sems=1)

  # 4. TRISC2: Wait on sem0, pack 8 rows (2 x 4 rows) from FP32 dst -> BF16 L1, sync to NCRISC
  k.trisc2.SEMWAIT(stall=ten.Stall.THREAD, sems=1, cond=ten.SemWait.STALL_ON_ZERO)
  k.trisc2.SEMGET(sems=1)
  pc = cfg.PACK.ctx[0]
  k.trisc2.cfg(
    pc.in_fmt(cfg.DF.FLOAT32), pc.out_fmt(cfg.DF.FLOAT16_B), cfg.PACK.read_32b(1),
    cfg.PACK.y_stride(64), cfg.PACK.z_stride(1024), cfg.PACK.w_stride(4096),
    cfg.PACK_ADDR_MOD[0].ysrc_incr(4), cfg.PACK_ADDR_MOD[0].ydst_incr(4),
    pc.l1_dest_addr(buf_c // 16 - 1),
  )
  k.trisc2.SETADCXX(counters=ten.Adc.PACK, x_end=15)
  k.trisc2.SETADCXY(counters=ten.Adc.PACK, mask=11)
  k.trisc2.SETADCZW(counters=ten.Adc.PACK, mask=5)
  k.trisc2.PACR(rows=15, addr_mod=0)          # rows 0..3
  k.trisc2.PACR(rows=15, addr_mod=1, last=1)  # rows 4..7, clear ADCs
  k.sync(k.trisc2, k.ncrisc)

  # 5. NCRISC: L1 -> DRAM
  k.ncrisc.write(buf_c, c)

# run the kernel
raw_add(a, b, c)
if not bh.NULL:
  assert np.allclose(c.numpy(), a.numpy() + b.numpy(), rtol=1e-2, atol=1e-2)

"""
Look at how complicated that kernel is! No one should write at that level. Most of the things that kernel does are fully automate-able in our compiler, without sacrificing performance or reducing the LLM's access to the hardware.

There are compile-time / Lean safety checks that run on every kernel — you cannot write a kernel that hangs the chip. Try commenting out the `STALLWAIT` line above and re-running to see `check_words()` reject it before anything touches the card!

Notice that the kernel still runs if you omit .sync(), but returns wrong results. This is handled by the DSL.

Now to write the same kernel in our DSL:
"""

@bh.kernel(cores=1)
def dsl_add(g: bh.Graph, a: bh.DRAM, b: bh.DRAM):
  # `g` is the kernel graph builder — it traces Python into our 12-op worker IR.
  # Memory spaces ARE the types in the DSL:
  #   DRAM  --(a.read())-->  L1  --(.elwadd())-->  Math (Dst, FP32)  --(.dram(bf16))-->  DRAM
  # `.dram(dtypes.bf16)` packs Dst -> L1, allocates the output DRAM buffer, and writes it out.
  # (Use `.elwadd()` for the FPU on SrcA/SrcB, or `+` for true FP32 on the SFPU — more in ramp 3.)
  a_l1, b_l1 = a.read(), b.read()
  return a_l1.elwadd(b_l1).dram(dtypes.bf16)

out = dsl_add(a, b)
if not bh.NULL:
  assert np.allclose(out.numpy(), a.numpy() + b.numpy(), rtol=1e-2, atol=1e-2)

"""
Now let's scale up to a real kernel across the whole chip.

Omit `cores=` on `@bh.kernel` to automatically run on every worker core of the active card
(140 on P150, 120 on P100, etc.) without hardcoding a core count.

Below we fuse an FPU add with an SFPU `.silu()` epilogue across 16,384 16x16 faces (~8 MB per tensor):
- `g.dram(a)` allocates an output DRAM buffer matching `a`'s shape and dtype.
- `g.shard(a.shape[0])` partitions the 16,384 faces evenly across all workers.
- Every read and `out[i].write(...)` automatically gets an L1 ring buffer (depth=8), Dst syncs
  (sem0/sem1), and hoisted config / REPLAY loops so all 5 RISCs stay overlapped at roofline.
"""

@bh.kernel
def fused_add(g: bh.Graph, a: bh.DRAM, b: bh.DRAM):
  out = g.dram(a)
  for i in g.shard(a.shape[0]):
    out[i].write(a[i].read().elwadd(b[i].read()).silu())
  return out

big_a = Buffer.from_numpy(np.random.randn(16384, 16, 16).astype(np.float32), dtypes.bf16, tilize=True)
big_b = Buffer.from_numpy(np.random.randn(16384, 16, 16).astype(np.float32), dtypes.bf16, tilize=True)
big_out = fused_add(big_a, big_b)
if not bh.NULL:
  x_ref = big_a.numpy() + big_b.numpy()
  ref = x_ref / (1.0 + np.exp(-x_ref))
  assert np.allclose(big_out.numpy(), ref, rtol=2e-2, atol=2e-2)

"""
Try inspecting this script with the built-in compiler & profiling tools:

  DEBUG=1 python3 ramp/2-first-kernel.py   # 1 line per launch: name_cores, runtime, precision
  DEBUG=2 python3 ramp/2-first-kernel.py   # lowered IR: 5 RISC owners, L1 ring depths, syncs, loop notes
  DEBUG=3 python3 ramp/2-first-kernel.py   # compact colorized 5-RISC RV32 + Tensix disassembly
  VIZ=1   python3 ramp/2-first-kernel.py   # opens http://0.0.0.0:8000 with stages, emit asm, and live X280 OOB profile
  NULL=1  DEBUG=2 python3 ...              # run compiler inspection offline with no hardware

You can also toggle flags from Python without touching env vars:
  bh.set_context(debug=2)   # or `bh.VIZ.value = 1`, or `with bh.Context(DEBUG=2): ...`

Next: ramp/3-dsl-and-quirks.py covers FPU vs SFPU precision quirks, carry loops (matmul / softmax),
resident L1 buffers, broadcasts, reductions, NoC collectives, and `@bh.jit` multi-kernel queues.
"""
