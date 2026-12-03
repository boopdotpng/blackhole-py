# runtime

## device boot

Since blackhole has no DMA engine or Command Queue (think MES, CP, and associated hardware on AMD GPUs), we have to build our own. Without these, you can't create model graphs, launch kernels, or copy tensors to and from the chip without a massive amount of host overhead. Unfortunately, this means we have to steal 2 tensix cores from the grid (14x10 on a full p150a, 12x10 on 120-core cards); we pick the core at the bottom-right and the one directly above it. The bottom-most core is the DMA engine, and the one above is the CP (Command Processor). Every other core on the grid is a "worker" core that can run kernels.

## workers + kernels

Every worker runs "firmware" that polls its L1 for a launch word and then jumps to the kernel (also in its L1). When the kernel finishes executing, it jumps back to the firmware and starts polling again for the next kernel launch. A few reasons for this: 

- you need to reset configuration state, counters, semaphores, etc between kernel runs so that one kernel's state doesn't affect the results of the next kernel. Tracking and undoing only what each kernel dirtied is really hard, and resetting everything in firmware is mostly hidden by the time it takes for the next launch command to show up.
- you also need a quick way to start a kernel on a core; the hardware way (soft-resetting brisc and having it bring up all the other cores) takes significantly more time, so we only do that on initial boot.
- this allows double-buffering of kernel uploads and megakernels later

Every worker's L1 has the same fixed layout. The first 2.25 KiB belong to the firmware and the CP, then come the two kernel code slots and a 4 KiB control region, and everything after that is free for a kernel to write to and clobber.

| address | size | what |
|---|---|---|
| `0x00000` | 4 B | `jal` into the firmware (BRISC starts at address 0 when it leaves reset) |
| `0x00004` | 44 B | core + device info, written once at boot: device id, core x/y/id, own NoC coord, grid size, # workers, # DRAM banks |
| `0x00030` | 12 B | firmware handshakes: `NCRISC_GO`, `WORK_READY`, and `STEP_EPOCH` (the launch word the firmware polls) |
| `0x00040` | 2 × 192 B | dispatch slots, written by the CP: 128 B of kernel args, the 5 entry PCs, completion mode, ctrl bytes |
| `0x001C0` | 8 B | column completion counter (only used on the column leader) |
| `0x001C8` | 48 B | DRAM port coords (8 banks × 3 ports) |
| `0x001F8` | 8 B | ethernet bridge coords (multi-card) |
| `0x00200` | 1.75 KiB | resident firmware (one image shared by all 5 RISCs) |
| `0x00900` | 64 KiB | kernel code slot 0 |
| `0x10900` | 64 KiB | kernel code slot 1 |
| `0x20900` | 4 KiB | kernel control region (multicast staging, CBs, sync flags), zeroed by the firmware after every kernel |
| `0x21900` | ~1.37 MiB | kernel data (tiles, buffers), up to the end of L1 at `0x180000` |

The dispatch slots are double-buffered too: the CP fills the next slot while the current kernel is still running, then bumps `STEP_EPOCH`, and the firmware picks the slot by the epoch's low bit. A kernel is entered with the address of its slot in `a0`, so its args are at `a0 + 0`.

> each RISC also has a small local data RAM at `0xFFB00000` (stacks, the kernel's return address).

> this repo does not implement megakernels (yet!)

## cp + dma cores

These are basically a loop and switch statement that execute NoC transactions. This is modeled closely on HCQ2, tinygrad's hardware-agnostic queue. There are two independent queues, compute and copy, which can overlap (this is needed if you run an inference engine). These two cores are the only cores that ever read or write to our pinned memory through the NoC.  

> all accesses must be 64-byte aligned. this caused me a lot of issues early on.

### submitting work (ring + doorbell)

Both queues take work the same way, and on the host they are the same class (`Queue` in `tinybh/device.py`, one for the CP and one for the DMA core). The host never sends packets to the CP directly; it writes them into a command buffer in pinned host memory, then tells the CP where that buffer is. Each queue core keeps a ring in its own L1 (64 entries, each one is just `(address, length)` of a command buffer) plus two counters, WPTR and RPTR.

To submit:
1. the host writes the next ring entry through a TLB window into the CP's L1
2. the host bumps WPTR (the doorbell). That's it on the host side: a few tiny MMIO writes, no ioctls.
3. the CP, which spins on WPTR, sees it move, reads the ring entry, and streams the command buffer out of host memory over the NoC in chunks into its own L1
4. it runs every packet in the buffer in order, then bumps RPTR

RPTR only means the CP has *read* the buffer, not that the kernels are done (EXEC doesn't wait for its kernel to finish). Completion is what SIGNAL is for.

Each queue has a **timeline**: a u64 in pinned host memory, plus the host's count of submissions. Every command buffer ends with a SIGNAL that writes its own sequence number (1, 2, 3, ...) to the timeline, so the timeline's value is "every submission up to this number is done". That one number drives everything on the host:

- **ring entries:** entry N reuses the slot of entry N - 64, so the host waits for the timeline to reach N - 64 before writing it. The host never reads RPTR; this is a read of host RAM, not an MMIO read across PCIe.
- **command memory:** short-lived command buffers (an eager launch, a copy) and eager kernel args go in a 2 MiB ring buffer per queue in pinned memory (the *arena*). Each piece is tagged with the sequence number of the submission that uses it and is reused once the timeline passes it.
- **events:** a launch or copy returns an `Event`, which is just `(timeline, value)` pairs; `wait()` polls them, `Event.join` combines events across queues and cards.

A single kernel launch and a 400-kernel model graph are both one ring entry, so they cost the host the same.

### command processor core 
Compute queue packets:

- EXEC to launch one kernel
  - reads and sets runtime args in each core's L1
  - uploads the kernel to every core it runs on
  - hits GO! and starts execution. 
- SIGNAL waits for in-flight kernels to finish (drain), then writes a u64 value to an address. The host and the other queue watch these values to know when work is done.
- WAIT polls a u64 at a NoC address until >= or == a value
- TIMESTAMP writes the CP's wall clock to an address once in-flight kernels finish; `k(..., profile=True)` puts one before and one after a single launch and also prints the Tensix/NoC counters, which the worker firmware starts and stops around launches whose EXEC has the `EXEC_PROFILE` flag

A graph is just a list of hcq2 commands! You can trace a model graph, record all the HCQ2 packets it builds, save those packets in host sysmem, and then point the CP core at it with one ring entry + doorbell. That allows you to run an entire model forward/backward pass in one command. 

There is some hidden complexity here, regarding the way kernels are uploaded to each core. A core can only execute what's in its L1 memory. Unlike a GPU, it cannot execute from dram. This means every time you have to run a kernel on a core, you have to upload the kernel (all 5 cores' code) to every worker core it runs on, which takes time. Across Inkling's 47 kernels (our inference engine in `engine/`), the median is ~12 KiB and the biggest is 36 KiB; a decode step launches 403 kernels (16-17 unique, ~186 KiB of code). This overhead across tens of thousands of launches noticeably slows execution. To solve this issue, we "double-buffer" kernel uploads. 

All unique kernels in your graph are uploaded to the CP's L1 before graph execution, and we reserve two kernel slots in every worker's L1. When kernel N is running, we can prefetch kernel N+1's code and multicast it to every core's 2nd kernel slot. Then, when kernel N jumps back to firmware, firmware can jump into kernel N+1. Kernel N+2 then goes back into the first slot, and so on. 

The CP's L1 from `0x18000` to the end (~1.4 MiB) is the kernel cache. The host writes each distinct kernel there once, the first time it is launched, and it stays for the life of the device; an EXEC names its kernel by that address. Every EXEC multicasts the kernel's code into the slot the previous kernel isn't using, so the CP doesn't track what the workers already hold, and the workers invalidate their instruction caches on every launch. Inkling uses 34 kernels, ~470 KiB.

> a NoC multicast is one core writing to many other cores, specified by a rectangle. The exact same bytes are written to each core. 

Eager launches put their runtime args in the arena next to the EXEC; a graph keeps its args in pinned memory for its whole life and the host only patches the buffer addresses that changed since the last replay. Either way the CP copies them into each core's dispatch slot before the kernel runs. Args are the same for every core and take up a small amount of L1; if you had different runtime arguments per core, you would have to unicast (one-to-one NoC write) to 138 cores serially, which would wreck ms/token. So some cores will get runtime args they never use. `EXEC` handles this.

**note:** not every kernel runs on every core. A launch runs on the first `n` workers of a block `gy` logical rows tall, assigned column-major, and the EXEC only carries `(gy, n)`. The CP turns that into one multicast rectangle (the first `ceil(n / gy)` columns, minus the rows of the last column past `n`); columns 8-9 aren't Tensix and just forward it.

### dma core
**copy queue packets:**
- COPY (address and nbytes to copy. goes in both directions)
- WAIT (same as above)
- SIGNAL (same)

BRISC and NCRISC split each copy across both NoCs, copying tensors between host sysmem and blackhole's DRAM (or DRAM to DRAM).

The card can only reach pinned memory, so where the host side of a copy lives decides how it runs:
- **`bh.Pinned` memory:** the copy is just COPY packets, queued on the DMA core and returned at once as an `Event`. The memory is pinned into a card the first time a copy there uses it; one buffer can serve several cards (the engine's KV arena does this: in TP each card copies its own half).
- **anything else** (a numpy array): `Buffer.copy_from` / `.numpy()` go through two 8 MiB staging slots in the device's pinned memory. The host memcpys one slot (4 threads) while the DMA core copies the other, ~22 GB/s in and ~17 GB/s out on a p150a.

Because both queues signal timelines in the same pinned memory, either queue can WAIT on the other's: `dev.copy(..., after=ev)` makes a copy wait for kernels, and `dev.wait_for(ev)` makes later kernels wait for a copy. Both waits happen on the card; the host returns at once.

## two cards

Cards connected by TT-Link talk to each other directly, never through host memory. Firmware on one ethernet core per link (`fw/eth.c`) bridges packets, so a kernel can write into a worker's L1 on the other card and bump a flag there (`bh.dma_put(..., device=1 - bh.core.device)`); Inkling's tensor-parallel all-reduce is built on this.

Before a kernel that does this starts, both cards' CPs barrier with each other over the link (the `EXEC_SYNC_ETH` flag on its EXEC), so a write from the other card can't land before this card's kernel is running. Eager launches and graphs use the same barrier: a graph whose kernels run on two cards is one command buffer per card (a `MultiGraph`), replayed together, and each card has to run the same number of these kernels.

## tinybh / the library

All of the tinybh code sits on top of this. This library lets you write kernels in a DSL that lowers to blackhole kernels and runs on the card (or two!). With just this library, you can write entire models, forward and backward, without sacrificing performance.
