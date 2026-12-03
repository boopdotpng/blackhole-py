# the blackhole chip

A blackhole chip is a grid of tiles connected by a network on chip (the NoC). Every tile has an (x, y) coordinate, and anything on the chip is reached by (x, y) plus an address inside that tile. There are two NoCs running in opposite directions: NoC 0 sends data right and down, NoC 1 sends it left and up. Both wrap around at the edges (the grid is a torus), so either NoC can reach every tile. Memory is 32 GiB of GDDR6, which also sits on the grid as tiles.

See the [full grid diagram](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/README.md) in tt-isa-documentation.

Through either NoC:
- you can reach any core from any core
- you can reach multiple cores at once from any core
- you can reach any core (or multiple cores) from host
- you can reach DRAM from host or any core

> by reach, i mean read, write, atomics, etc. 

## tiles

The tiles you'll see:

- **tensix**: the compute tiles, most of the grid.
- **dram**: the GDDR6 memory controllers.
- **ethernet**: links to other cards.

Tiles that technically exist that we don't care much about:

- **pcie**: where the host connects (PCIe 5.0 x16).
- **arc**: management firmware. handles power, clocks, telemetry and reset.
- **l2cpu**: weird linux-capable risc-v cores (4 tiles of 4 SiFive x280s). not sure why tenstorrent even bothered with these.

## inside a tensix tile

Each tensix tile has 1.5 MB of local SRAM (L1), 5 small RISC-V cores that run your kernels (BRISC, TRISC0, TRISC1, TRISC2, NCRISC), an unpacker, an FPU, an SFPU, a packer, and two NIUs (one per NoC). More details later. 

> all risc-v cores are RV32IM (base integer + multiply/divide). there are float instructions and misc. vector instructions on trisc but there is almost never a real reason to use these.

## dram banks

The 32 GiB of dram is split into 8 banks of 4 GiB, and three tiles on the grid point to the same dram bank. You can rotate ports while writing to dram and gain a few % bandwidth, since the traffic is a little more distributed, but ultimately every bank (set of 3 tiles) tops out around 64 GB/s, giving you ~512 GB/s total on the p150a (7 banks on the p100a).

## p100a vs p150a

The p100a is a binned down version of the p150a: it has one less dram bank (28 vs 32 GiB) and no ethernet cores.

Tensix tiles are disabled a whole column (10 tiles) at a time. The full chip has 140; the p100a has always shipped with 120. Since January 2026 the p150s ship with 120 too, and firmware 19.5 and later also cuts existing p150s down to 120, so every blackhole card looks the same to software. There is an [official tenstorrent tool](https://github.com/tenstorrent/tt-system-firmware/tree/main/scripts/tooling/tt_update_tensix_disable_count) (`pip install tt-update-tensix-disable-count`) you can use to get your 20 cores back, if you bought your p150 before January.

## ethernet cores

These exist to handle traffic to and from other cards connected using QSFP-DD cables. Each p150 has 4 QSFP-DD ports at 800 Gb/s, and every port gets 2 ethernet tiles (400 Gb/s each). This is Tenstorrent's NVLink.

## the most unique accelerator on earth 

Blackhole is not like any other accelerator on Earth; it's more low level than a GPU, more low level than a TPU, and there are really no other chips that work like it. There is no shared cache, no hardware scheduler and no unified memory: just a grid of tiles, each with its own SRAM and its own small cores, that you program individually and that talk to each other over the NoC. You decide what data lives in which tile, when it moves, and which tile works on it.

This makes the software for writing tenstorrent kernels really complicated, as you'll see. There are a lot of minute details you have to program or think about yourself when writing kernels, rather than having the hardware do it automatically for you.
