# tenstorrent on linux

All communication with the card is done through ioctls provided by tt-kmd. At one point in blackhole-py I had completely removed tt-kmd and used VFIO to map memory manually, but this was a huge hassle and broke all tt-metal programs, so I went back to tt-kmd. I think tt-kmd is a reasonable part of their stack to keep. 

## the main ioctls
The raw control surface of blackhole is quite tiny; you get a few ioctls to write data to each core, control power state, allocate DMA memory, and reset the device. Program submission and command queue / dma queue and other functions happen higher up. 

### set power state
4 bits `0b1111` act as flags (left to right):
- l2cpu enable. there is no use for these so we always omit that bit when turning on the device. 
- tensix cores on / clock gated
- mrisc (this is DRAM)
- max aiclk (the clock of all the cores). 800 MHz or 1.35 GHz

### pin + unpin pages 
`PIN_PAGES` takes some host memory you allocated (va + size), pins it so the OS can't move it, and asks the IOMMU to map it as one contiguous range. with the `NOC_DMA` flag, tt-kmd also programs one of the card's 16 iATU regions to point at it and hands back a `noc_address`: the address cores use to read/write that memory over the NoC. `READ_ONLY` makes the IOMMU reject writes from the card. `UNPIN_PAGES` undoes all of it. this is how the command queues, DMA copies and `dev.pinned()` reach host memory. needs the IOMMU on (we refuse to open the card otherwise).

### allocate + configure TLB
TLBs are how the host reaches card memory. BAR0 has 202 2 MiB windows. each window can point at any 2 MiB-aligned range on any core.

- `ALLOCATE_TLB` gives you a free window: an id, and two mmap offsets for it, uncached and write-combined. you mmap one and that's a pointer into the card.
- `CONFIGURE_TLB` points window `id` at a core (x, y), or a rectangle of cores for multicast writes, and a base address.

to write L1 on a core: point a window at it, then plain loads and stores into the mmap. blackhole-py keeps a few windows and repoints them as it goes. bulk writes (mostly firmware uploads at boot) go through a write-combined window (with an `sfence` after), which is much faster than uncached.

You can also request 4 GiB TLBs to write directly to the card's DRAM by targeting one of the dram tiles, but this is really slow so we prefer to use sysmem (pinned host memory the card DMAs to and from). At one point blackhole-py had a "slow dispatch" mode because I figured that macOS wouldn't let you pin memory (silly!) so now that's gone and all copies into and out of the card after the initial boot go through the sysmem. Once your data is paged into RAM, copies to and from the device reach close to the max PCIe gen5 x16 speed (~55 GB/s each way). 

> macOS can pin memory too, just not memory you already have: only buffers the TTGPU server allocates. So copies there go through a staging buffer (one extra memcpy), and `dev.pinned()` doesn't work yet, which also breaks the inference engine. (i don't have a blackhole to test the eGPU dock with)

### also
- `LOCK_CTL`: one process owns the card at a time; we take this lock on open. `smi.py` only tests it.
- `NOC_READ`: a single 32-bit read without a TLB or the lock. `smi.py` uses it for telemetry while something else is running.

### reset 

> Technically you can reset the device using tt-smi, but this is a little painful to install and has a bug where power usage spikes to ~150W after you open it, so this repo has its own tiny implementation in smi.py.

`./smi.py -r` runs these in order:

1. `RESET_PCIE_LINK`: secondary bus reset. retrains the PCIe link, doesn't touch the chip. (`--no-sbr` skips it)
2. `ASIC_RESET`: tt-kmd sets a "reset marker" bit in the PCI command register, then fires the PCIe interface timer interrupt (two config writes), and the chip resets itself. `ASIC_DMC_RESET` (`--dmc`) also resets the board's management controller; slower.
3. wait for the device to come back and the marker bit to clear (that's how you know the reset actually happened).
4. `POST_RESET`: tt-kmd re-initializes the card and waits for firmware.
5. wait for ARC to boot and its telemetry heartbeat, then vote idle so the card doesn't sit at full power.
