# Issues in the UOps and the compiler, found writing the DSL and porting Inkling to it

## Bugs

1. **A `when()` whose condition the simplifier flips is not a gate, and then miscompiles.** `when(part >= 2)` becomes `(part < 2).where(0, 1)`.
   `gate_cond` (lower.py:124) only knows `where(1, 0)`, so it is lowered as a loop of 0 or 1 trips.
2. **What a loop computes and later code reuses is garbage if the loop runs 0 times.** `_flatten_ordered` (rv32.py:317) hoists such values for gates
   only (`after_gate`), not for a RANGE whose bound can be 0. With 1, this gave `control_down` a wrong DRAM address in the cores that skip the block:
   weights from elsewhere, results of 1e38, no error. `examples/inkling.py` writes `(part // 2).eq(1)` to get around it.
3. **A sum of products ran out of LRegs.** For `chain + a*b` the SFPU selector loaded a and b before it computed the chain, so a dot product of n terms
   held 2n values (18 of 8). Fixed in lregs.py `select`: the chain goes first if a and b are plain loads.
4. **A ring's shape was found by matching `RESHAPE(ALLOC)`**, so an AFTER on the ALLOC was a KeyError. Fixed in lower.py `Lower.__init__`.

## Hacks

5. The Dst slot or pinned L1 address of a buffer is a string in its name, `at12`, parsed back with `int(name[2:])` (`_ring`, `Lower.pin`).
6. A conditional is a RANGE bounded by `cond.where(1, 0)`, found again by pattern (see 1), then a RANGE with `"if"` appended to its arg.
7. Order is only `.after()` edges, and what they leave open the linearizer settles by priority. The author can't see it: the old kernels ran in an
   order nobody wrote. The DSL avoids this by chaining every statement.
8. The FPU takes its accumulator as an operand, `mvmul(w, x, acc)`, which must be the buffer it is stored to. `elwmul` adds to it whatever `add=` says.
9. A STORE of 0 to Dst is ZEROACC, which only marks the rows: the packer and FPU read 0, an SFPU op is refused. A real fill is `sfpu(lambda: 0.0, like=d)`.
   Any other constant can't be stored. Two kinds of zero, and nothing in the graph says which one you have.
10. `sfpu()` needs `like=` when it has no tile operand, though the STORE knows the shape.
11. Ring buffers are views shrunk to slot 0, and the lowering picks the real slot. The graph says slot 0 while the machine uses another.
12. `transpose`, `bfp`, `tileize` and `first` are CALLs that act as views: they only mean something inside the right op, in the right operand.
13. Block floats are `uint8` tiles of 36 or 68 rows, since there is no dtype for them.
14. The core count is a `SPECIAL("cores")` hung on the SINK, apart from the `core_id(n)` that has to agree with it.
15. Global state: `_slots` numbers buffers and `kernel()` renumbers them with a graph walk, `assemble` resets the global `FRESH`.
16. `raw_rv32` hides its loops in the src of a NOOP in their END, so that their RANGE doesn't leave the block.

## Limits that shape how kernels are written

17. A kernel argument has to be a whole buffer. A slice of a Tensor makes the scheduler add a copy kernel, which fails with "needs a renderer".
18. An int argument is baked in (`_placeholder` gives it the range (v, v)), so each value is another program. Inkling compiles `control_down` and
    `control_gate` once per message row.
19. An SFPU op doesn't broadcast a 1 tile operand over more. Inkling packs it to L1 and reads it back with `scalar()`.
20. A Dst buffer handed between RISCs in an inner loop can't be used outside it, and one used across two `when()`s can't share slots with one inside.
    The way out is a second buffer in the same place, or a trip through L1.
21. L1 bf16 can't be unpacked to an f32 Dst. `embed` adds a tile of zeros with the FPU to convert.
22. `share` needs every core of its rectangle in the launch, so the multicast group depends on the core count (`grid(x, n)`).
23. Reads are only issued by BRISC, in program order.

## Errors that are hard to act on

24. The lowering names buffers by number ("Dst buffer 16"), after `kernel()` has renumbered them, and never the line that made them.
25. They appear at realize, from a worker process, so the traceback doesn't show the kernel or its statement.
