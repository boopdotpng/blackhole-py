# Devices, Grids & Clusters

## Grids & SKUs

Predefined Blackhole geometries: `P150` (`14x10 = 140` workers, 8 GDDR banks), `P100` (`12x10 = 120` workers, 8 banks), `P100A` (`12x10 = 120` workers, 7 banks), and `P300` (`12x10 = 120` workers, 8 banks).

::: tinybh.runtime.grid.Grid
::: tinybh.runtime.grid.detect_grid
::: tinybh.runtime.grid.launch_config
::: tinybh.runtime.grid.worker_x
::: tinybh.runtime.grid.worker_y
::: tinybh.runtime.grid.tile

## Multi-Card Clusters & Transport

::: tinybh.runtime.cluster.Cluster
::: tinybh.runtime.cluster.get_card
::: tinybh.runtime.cluster.get_cluster
::: tinybh.runtime.cluster.ensure_cluster
::: tinybh.runtime.cluster.pcie_pair
::: tinybh.runtime.cluster.EthLink
::: tinybh.runtime.cluster.SharedRing

## Single-Card Handle (`Card`, `NullCard`, `Workers`, `Mem`)

::: tinybh.runtime.card.Card
    options:
      members:
        - all
        - attach
        - alloc_dram
        - alloc_l1
        - alloc_host
        - copy_host
        - submit
        - sync
        - wait_signal
        - x280_stats
        - x280_profile
        - telemetry
        - trained_eth
        - hang_report
        - close

::: tinybh.runtime.card.NullCard
    options:
      members:
        - alloc_host
        - submit
        - sync
        - copy_host
        - trained_eth
        - close

::: tinybh.runtime.card.Workers
::: tinybh.runtime.card.Mem
