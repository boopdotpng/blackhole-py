# VIZ, OOB Hardware Profiler & Disassembler (`bh.tools`)

## VIZ (`VIZ=1` / `tinybh.tools.viz`)

Set `VIZ=1` (interactive local web UI) or `VIZ=-1` (save `/tmp/tinybh_viz.pkl` without blocking) to capture all 5 lowering stages, precision reports, 5-RISC disassembly, and — on hardware — zero-impact X280 OOB profiles.

```bash
VIZ=1 python3 my_script.py                 # run, save /tmp/tinybh_viz.pkl, and serve http://0.0.0.0:8000
VIZ=-1 python3 my_script.py                # save trace without blocking (override path with VIZ_OUT=...)
python3 -m tinybh.tools.viz                # CLI overview table of saved trace
python3 -m tinybh.tools.viz my_kernel --stage all --precision --asm --workers --grid
python3 -m tinybh.tools.viz --serve        # re-open saved trace in web UI
```

::: tinybh.tools.viz.capture
::: tinybh.tools.viz.save
::: tinybh.tools.viz.load
::: tinybh.tools.viz.reset
::: tinybh.tools.viz.viz_path
::: tinybh.tools.viz.render_overview
::: tinybh.tools.viz.render_detail
::: tinybh.tools.viz.render_html
::: tinybh.tools.viz.build_payload
::: tinybh.tools.viz.serve
::: tinybh.tools.viz.VizKernel
::: tinybh.tools.viz.VizEvent

## Out-of-Band X280 Hardware Profiler (`tinybh.tools.oob`)

Runs continuously on idle X280 clusters (Clusters 1–3) to read live 5-RISC PCs, NoC0/NoC1 bandwidth counters, and Tensix hardware PMCs with <0.1% kernel perturbation.

::: tinybh.tools.oob.oob_profile
::: tinybh.tools.oob.OobProfiler
::: tinybh.tools.oob.OobTrace

## 5-RISC Disassembler (`tinybh.tools.disasm`)

::: tinybh.tools.disasm.disassemble
::: tinybh.tools.disasm.disassemble_folded
::: tinybh.tools.disasm.format_disasm
::: tinybh.tools.disasm.analyze_image
::: tinybh.tools.disasm.annotate_listing
::: tinybh.tools.disasm.symbolize_fw_pc
::: tinybh.tools.disasm.cfg_fields
::: tinybh.tools.disasm.addr_name
::: tinybh.tools.disasm.fmt_tensix
