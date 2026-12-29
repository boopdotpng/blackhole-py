# Environment Variables & Context

Runtime and compiler flags are `ContextVar` objects backed by environment variables. You can set them in the shell (`DEBUG=2 python3 ...`), globally in Python via `bh.set_context(debug=2)`, or scoped with `with bh.Context(DEBUG=2):`.

| Variable | Default | Description |
| --- | --- | --- |
| `DEBUG` | `0` | `1`: 1-line per launch (`device`, `name_cores`, timing, precision); `2`: lowered IR with RISC owners, ring depths & syncs; `3`: compact 5-RISC disasm; `4`: unfold raw `RMWCIB` writes. |
| `VIZ` | `0` | `1`: record all 5 IR stages, precision, disasm, and hardware OOB profile, save to `VIZ_OUT`, and serve web UI on exit; `-1`: save without serving. |
| `VIZ_OUT` | `/tmp/tinybh_viz.pkl` | Output pickle path for `VIZ=1` / `VIZ=-1`. |
| `VIZ_HOST` / `HOST` | `0.0.0.0` | Bind address for the VIZ web UI server. |
| `VIZ_PORT` / `PORT` | `8000` | Bind port for the VIZ web UI server. |
| `NULL` | `0` | `1`: run on `NullCard` without Blackhole hardware (real DRAM/L1 heaps, `Queue`, `DEBUG`, `VIZ`, precision, sim, and verify). |
| `TT_GRID` | `""` | Override auto-detected SKU/grid geometry (e.g. `p150`, `p100a`, `12x10,7`, or `120`). |
| `TT_KERNEL_CACHE` | `1` | Enable (`1`) or disable (`0`) in-memory and disk kernel binary caching under `CACHE_DIR`. |
| `TT_TIMEOUT_MS` | `30000` | Device wait/sync timeout in milliseconds before dumping a hang report. |
| `LEAN_BIN` | `lean` | Optional explicit path to the `lean` executable for `bh.verify.check()`. |

## Programmatic Control

::: tinybh.helpers.set_context
::: tinybh.helpers.NULL
::: tinybh.helpers.TT_GRID
::: tinybh.helpers.VIZ
