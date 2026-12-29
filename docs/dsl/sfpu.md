# SFPU Intrinsics (`bh.sfpu`)

Low-level, allowlisted Blackhole SFPU vector instructions exposed via `bh.sfpu.*`. All intrinsics participate in the lazy SFPU DAG and fuse with ordinary `+`, `-`, `*`, and `.where()` expressions.

::: tinybh.compiler.dsl.Sfpu
    options:
      members:
        - arecip
        - divp2
        - exexp
        - exman
        - fold_rows
        - lut6
        - maximum
        - minimum
        - mul24
        - ror8
        - setexp
        - transpose4
        - where
