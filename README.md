# blackhole-py (`tinybh`)

A Python-native kernel DSL, 5-RISC instruction compiler, X280 runtime, Lean 4 formal verifier, offline precision auditor, GNN cycle simulator, and out-of-band profiler for **Tenstorrent Blackhole** (P150, P100, P300).

No C++ in the host compiler or runtime — just Python plus freestanding RISC-V firmware in [`fw/`](fw/).

- **Never hang or crash the device**: Lean 4 Stage-4 safety verification proves deadlock-freedom, race-freedom, and L1/Dst bounds before code emission.
- **Never break the spec**: Lean 4 formal equivalence proves kernels and multi-kernel queues match a Tinygrad `Tensor` reference (zero `sorryAx`).
- **Hillclimb offline in <250 ms**: lowering, GNN cycle simulation, precision auditing, and formal verification all run without touching a card.
- **100% of the hardware**: a 12-op IR compiles straight to all 5 worker RISCs (`BRISC`, `NCRISC`, `TRISC0`, `TRISC1`, `TRISC2`) — Dst allocation, SFPU fusion, ring buffering, semaphores, MOPs, and config emission are automatic.

---

## Peak Matmul (~95% of P150 FPU Peak)

A full 140-core, 2D-multicast GEMM (`6400 × 4096 @ 4096 × 2688`, full DRAM read & write) in 20 lines of Python — see [`examples/matmul_peak.py`](examples/matmul_peak.py):

```python
import tinybh as bh
from tinybh import dtypes

@bh.kernel
def matmul_peak(g, a, b, *, slab=10, slab_last=76, b_stages=4, a_stages=8, fidelity=3):
  rows, rm, kt = a.shape[:-2]
  cols, rn, _  = b.shape[:-2]
  c = g.core
  row_root = (c.y % c.row.size, c.y)
  col_root = (c.x, (c.x + 1) % c.col.size)
  partial = g.l1((rm, rn, 64, 64), dtypes.bf16)
  out = g.dram((c.count, rm, rn, 64, 64), dtypes.bf16)

  n_full, rem = divmod(kt - slab_last, slab)
  spans = [*( (i * slab, slab, False) for i in range(n_full) ),
           *( ((n_full * slab, rem, False),) if rem else () ),
           (kt - slab_last, slab_last, True)]
  for start, length, is_last in spans:
    sl = slice(start, start + length)
    right = b[c.x, :, sl].mcast(to=c.col, root=col_root, depth=1 if is_last else b_stages)
    for r in g.loop(rm):
      left = a[c.y, r, sl].mcast(to=c.row, root=row_root, depth=2 if is_last else a_stages)
      for j in g.loop(rn):
        for k, s in g.loop(length, carry=dict(acc=bh.zeros((64, 64)))):
          s.next(acc=s.acc + left[k].matmul(right[j, k], fidelity=fidelity))
        s.acc.pack(to=partial[r, j], add=(start > 0))
        if is_last: out[c.id, r, j] = partial[r, j]
  return out
```

Measured on P150 (140 workers, 1350 MHz, full DRAM I/O):

| Format | Median (µs) | TF/s | FPU Peak |
|---|---:|---:|---:|
| `bfp4` (LoFi) | 192.3 | 732.9 | 94.7% |
| `fp8_e4m3` (LoFi) | 204.8 | 688.1 | 88.9% |
| `bfp8` (HiFi2) | 380.2 | 370.7 | 95.8% |
| `bf16` (HiFi3) | 569.8 | 247.3 | 95.8% |
| `fp16` (HiFi4) | 747.1 | 188.6 | 97.5% |

```sh
flock /tmp/tt-device.lock python3 -m examples.matmul_peak --device 0
```

---

## `DEBUG=1..3` & `VIZ=1`

Set `DEBUG=2` for the lowered 5-RISC IR (ring depths, syncs, MOP loop notes) or `DEBUG=3` for compact 5-RISC RV32 + Tensix disassembly (`DEBUG=4` unfolds raw `RMWCIB` writes; `NULL=1` runs full queues offline):

```sh
DEBUG=2 python3 -c "import tinybh as bh; from tinybh import dtypes
@bh.kernel
def mm(g, a, b):
  out = g.dram((a.shape[0], b.shape[0], 16, 16), dtypes.bf16)
  for r, c in g.shard(a.shape[0], b.shape[0]):
    for k, s in g.loop(a.shape[1], carry=dict(acc=bh.zeros((16, 16)))):
      s.next(acc=s.acc + a[r, k].read().matmul(b[c, k].read(), fidelity=3))
    out[r, c] = s.acc
  return out
mm.lower(bh.Buffer((10, 8, 16, 16), dtypes.bf16), bh.Buffer((14, 8, 16, 16), dtypes.bf16))"
```

```text
mm_140                  precision: 12.72b off
   0  LOOP    for i0 in 1:
   1  TRISC1    %3 = SFPU() zeroacc  [Dst depth=2]
   2  LOOP      for i2 in 8:  carry (%4=%3)
   3  BRISC       %5 = DMA(%0[add(mul(div(add(id, i0), 14), 8), i2)]) read  [L1 depth=8]
   4  BRISC       %6 = DMA(%1[add(mul(rem(add(id, i0), 14), 8), i2)]) read  [L1 depth=8]
      SYNC        BRISC -> TRISC0 (L1 counter)
   5  TRISC0      %7 = UNPACK(%5) bf16->bf16 -> SrcB
   6  TRISC0      %8 = UNPACK(%6) bf16->bf16 -> SrcA
   7  TRISC1      %9 = FPU(%4, %7, %8) mma fidelity=3 release=AB  [Dst depth=2]
      END       end (%9) -> %10
   9  TRISC1    %11 = SFPU(%10) round_bf16 (6 ops)  [Dst depth=2]
      SYNC      TRISC1 -> TRISC2 (sem0)
  10  TRISC2    %12 = PACK(%11) f32->bf16
      SYNC      TRISC2 -> NCRISC (L1 counter)
  11  NCRISC    %2[add(id, i0)] = DMA(%12) write
  loop #2 (8):
    TRISC1  one MOP runs all 8 trips
```

Change `DEBUG=2` to `DEBUG=3` to inspect the emitted 5-RISC binary (`[BRISC read]`, `[NCRISC write]`, `[TRISC0 unpack]`, `[TRISC1 math]`, `[TRISC2 pack]`):

```text
[TRISC1 math]  36 RV32, 44 Tensix
  0380  tt.REPLAY length=1, record=1              # record replay[0..0]
  0388    replay[00]  tt.MVMUL addr_mod=4
  ...
  03c4  sw t2, 24(t1)                             # mop_cfg[6] = tt.MVMUL addr_mod=6
  03cc  sw t2, 28(t1)                             # mop_cfg[7] = tt.MVMUL release=AB, addr_mod=2
  03f4  tt.MOP template=1                         # outer=8 inner=3, 48 instructions
```

Use `VIZ=1 python3 my_script.py` to open the interactive browser UI with all 5 IR stages, precision reports, disassembly, and zero-perturbation X280 out-of-band hardware profiling (FPU/SFPU/UNPACK/PACK/L1%, NoC GB/s, per-RISC PC hotspots).

---

## Offline Cycle Sim, Precision Audit & Lean 4 Verification

All three run completely offline on `bh.Buffer(shape, dtype)` descriptors — no hardware needed:

```python
import tinybh as bh
from tinybh import dtypes

x = bh.Buffer((140, 16, 16), dtypes.bf16)

# 1. GNN cycle simulator (BHGRAPH8 weights at tinybh/sim/data/p150_bhgraph8.bin)
cyc = my_kernel.cycles(x)

# 2. Hardware precision & quirk auditor (UNPACK / FPU / SFPU / PACK / Pack_L1_Acc)
print(my_kernel.precision(x))

# 3. Lean 4 formal equivalence + Stage-4 deadlock/race/bounds safety (zero sorryAx)
bh.verify.check(my_kernel, lambda x: x.silu(), x)
```

For example, `matmul_peak.precision(a, b)` immediately surfaces HiFi3 partial omission and BF16 `Pack_L1_Acc` truncation hazards before touching silicon:

```text
KernelReport(matmul_peak): bits_off=20.20 avoidable_err=7.168e-02 hazards=3 ops=8
  #9   fpu    mma bf16xbf16 HiFi3                12.72b off   err=4.020e-04 [fpu_lane_10b_align, mma_hifi3_partial_omit] @ matmul_peak.py:48
  #11  l1_acc l1_acc f32->bf16 (output, 17 adds) 20.20b off   err=7.168e-02 [pack_truncates_not_rounds, l1_acc_bf16_narrow, l1_acc_bf16_nan_as_finite] @ matmul_peak.py:49
```

---

## Installation & Docs

```sh
git clone https://github.com/boopdotpng/blackhole-py.git
cd blackhole-py
python3 -m pip install -e .
```

- **Documentation**: [`docs/`](docs/) (built with `pip install -e ".[docs]" && mkdocs serve`)
- **Guided Ramp**: [`ramp/0-what-is-this-repo.md`](ramp/0-what-is-this-repo.md) — walkthrough from hardware dataflow to 5-RISC lowering and Dst spilling
- **LLM Guide**: [`AGENTS.md`](AGENTS.md) — dense DSL reference and Blackhole kernel-writing tips

## Build & Test

```sh
make -C fw all
python3 -m pytest -q tests/
flock /tmp/tt-device.lock env TT_TEST_DEVICE=1 python3 -m pytest -q tests/test_runtime.py tests/roofline/
```

Add `-s` to see the roofline measurements. The median is the regression check. For loops, `min-fit` estimates steady cycles/trip
from the fastest long and short runs; `fastest` is the measured long run including launch overhead. The model is a reference,
not a measured optimum. `test_noc.py` separates streaming, acknowledged writes, and synchronized transfers: a 4 KiB payload
uses 65 flits including its header, but a ring also pays for shared links, credits and completion. `test_dram_latency` measures
one outstanding request (write ACK, not GDDR persistence). `test_dram_stream` measures one worker with many requests in
flight: one trip is a 4 KiB page, even when one `FW_DMA` call moves 16 or 64 KiB. `test_dram_raw_ports` measures saturated
full-grid bandwidth. The paired checks cap both cycles and the ratio to a direct NIU loop against measured P150
baselines (+5% NoC, +2% DRAM latency).
These are regression tolerances, not claims that every schedule is within that percentage of peak.
