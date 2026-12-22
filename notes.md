# Issues in the UOps and the compiler, found writing the DSL and porting Inkling to it

The numbers are those of the first list. Each fix has a test, those marked (card) check the values that the card computes.

## Fixed

1. **A `when()` whose condition the simplifier flips miscompiled.** It's a RANGE of the axis type `IF` over the condition now, not a loop bound to be
   recognized. (card: `test_skipped_bodies`)
2. **What a loop computes and later code reuses was garbage if the loop ran 0 times.** `_flatten_ordered` (rv32.py) hoists it for any loop that may.
   (card: `test_skipped_bodies`)
3. A sum of products ran out of LRegs.
4. A ring's shape was found by matching `RESHAPE(ALLOC)`. It's in the ALLOC's `ParamArg.ring`, see 5.
5. The Dst slot or L1 address of a buffer was a string in its name. `Ring(shape, depth, at)` has it.
6. Conditionals were found by pattern, twice. See 1.
7. Order that nobody wrote: the DSL chains every statement. For kernels in `tinybh.compiler`, `DEBUG=3` prints the neighbours the linearizer ordered.
8. The FPU's accumulator: `d += mvmul(a, b)`, `d += elwmul(a, b)`, `d += elwadd(a, b)`. `elwmul` has no `add=`, as it can't not add.
9. Two kinds of zero. `d[:] = v` takes any number. A 0 is ZEROACC, or a real fill if an SFPU op reads the rows, which `check_dst` knows. (card: `test_fills`)
10. `sfpu()` without a tile operand takes its shape from the store.
11. Rings were views shrunk to slot 0. The ALLOC is one slot, whichever the loops are at.
12. `transpose`, `bfp`, `tileize` and `first` still are CALLs, but one in the wrong place is refused with what it's for.
13. Block floats: `dtypes.bfp8` and `dtypes.bfp4`. The ops read their faces by themselves. Their elements are the stored bytes, so a 64 x 16 tile has 68 or
    36 rows of them. (card: `test_block_floats`)
14. The core count: a `core_id(n)` for fewer cores than the launch has is refused.
15. Global counters. Buffers are numbered per kernel, the compiler's own loops per program.
16. `raw_rv32` hid its loops in a NOOP. Its statements are a LINEAR, in order.
17. **A slice as an argument**: its buffer is passed, and where it starts as a number, so all slices of one size are one program. It has to be in one
    piece. (card: `test_numbers_and_slices`)
18. **Numbers before the `*` are passed at run time.** Inkling went from 91 to 43 kernels. `tinybh.compiler.launch` still compiles in a plain number, and
    passes a `UOp.const`. (card: `test_numbers_and_slices`)
19. An SFPU operand of one tile is repeated over more. (card: `test_one_tile_with_many`)
20. **Dst buffers across loops and `when()`s**: one can be handed on in an inner loop and used outside it, and two can take turns at one place. What
    has been overwritten can't be read. (card: `test_passed_on_in_an_inner_loop`, `test_taking_turns`)
21. bf16 or block floats in L1 to an f32 Dst: the unpacker can't, so it goes through SrcA and MOVA2D, 4 tiles at a time. (card)
22. `share` to cores that aren't in the launch is refused, it used to hang. `mcast_rows(n)` makes groups of the first n cores.
24. Errors name the buffer's variable and line.
25. They also name the kernel and the statement, without the traceback of the worker process.

Found on the way:

- **What a skipped `when()` or loop of 0 trips leaves unset**: config registers and the MOP's template were taken for loaded after it, as if it had run.
  On the cores that skip it, the same garbage as 2, with no error. (card: `test_config_after_a_skipped_body`)
- A DRAM read in a loop into a ring that nobody reads was a FW_STREAM that waited for room for ever.
- More than 8 Dst hand-overs at a time were refused. The rarest take a counter in L1 now. (card: `test_more_hand_overs_than_semaphores`)
- Values that live between two firmware calls can be in `a0` to `a7`. (card: `test_many_values_around_calls`)

## Left as it is

- **23. Reads are only issued by BRISC, in program order.** That's the hardware: two NoCs at one DRAM endpoint corrupt it (SYS-1419), so the firmware gives
  reads to NoC0, which is BRISC's.
- **Replay slots aren't reused between phases.** 7 to 10 loops of a fused Inkling kernel have none left and run from the RISC. It costs nothing: with
  REPLAY off for all loops Inkling is as fast (16.25 ms a token both ways), as its SFPU code waits for the SFPU, not for its words.
- **`rangeify`, `decomp_*`, `cstyle` and `cpu.py` are in use.** They compile the program that submits launches from the host. What went is 440 lines that no
  test, example or VIZ ran and nothing mentions.
- L1 is only shared between buffers by the statements of the outermost loop they are in, and only if they don't all fit.
