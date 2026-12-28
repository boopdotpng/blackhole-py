# extra/ttsim

Run `tinybh` kernels on Tenstorrent's bit-exact Blackhole simulator (`libttsim.so`) without modifying core `tinybh` or `fw/`.

## Build `libttsim.so`

Clone [tenstorrent/ttsim](https://github.com/tenstorrent/ttsim) (tested against `v1.20.0` / `b2bae78`), apply the small ISA patch shipped here, and build the Blackhole library:

```bash
git clone https://github.com/tenstorrent/ttsim.git
cd ttsim
git apply /path/to/blackhole-py/extra/ttsim/ttsim.patch
./make.py src/_out/release_bh/libttsim.so
```

### What `ttsim.patch` changes (2 files, ~45 lines)
1. **`tensix_cfg_rd32` / `tensix_cfg_wr32` parity (BH):** exposes readback for already-modeled config regs (`20, 21, 25, 50, 92, 93, 180..183, 209..211`) and no-op writes for `66, 67, 74, 75, 114, 115, 122, 123` (`w_dim` etc.) so `RMWCIB` works.
2. **BH `UNPACR` `ovrd_data_format`:** reads per-context `in_data_format` / `out_data_format` from `THCON_SEC{0,1}_REG7` (`cfg92/93/140/141`) and drops `"unsupported": true` on those 8 fields in `data/bh/tensix_regs.json`.
3. **BH `PACR` `Disable_pack_zero_flags`:** allows `Disable_pack_zero_flags=1` on Blackhole (required for `Pack_L1_Acc`; no-op in `ttsim` since zero compression is always off).
4. **`SFPENCC`:** implements all valid `Mod1` modes (including `mod1=2`) per the ISA spec.
5. **`SFPLOAD` / `SFPSTORE` `MOD0_FMT_INT32_ALL` (`mod0=10`):** unpredicated FP32/INT32 load/store using `rwc & 3` row addressing (used for row-0 scalar broadcasts).

## Run

Build the barebones sim worker stub once (or let `extra/ttsim` build it automatically on first import):

```bash
make -C extra/ttsim/fw
```

Then pass the `.so` path via `TTSIM`:

```bash
TTSIM=/path/to/ttsim/src/_out/release_bh/libttsim.so python3 -m unittest -v extra/ttsim/test_ttsim.py
TTSIM=/path/to/ttsim/src/_out/release_bh/libttsim.so python3 -m examples.gdn --check
```
