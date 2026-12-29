# lowering to 5 RISC-V binaries
#
# Draft notes — sections moved from the old sync ramp are preserved below under
# place / split / emit while we flesh out the full compiler pass walkthrough.

# pipeline overview
#
# 1. Authoring → Trace (authored.py, trace.py, uir.py) — effect order, lazy
#    hash-consed math DAG, 10-op UIR, _fit Dst-pressure auto-spilling.
# 2. select (lower.py, sfpu.py) — channel deadlock checks, SrcA/SrcB DValid
#    ownership, InstPlans, SFPU 8-LReg pass fusion, 2-way interleaving, SFPLOADMACRO.
# 3. place (lower.py) — coalescing, Dst/L1/CB-ring allocation, dst half-sync,
#    vector-clock schedule.
# 4. split (lower.py) — projecting onto 5 RISC streams, hardware semaphores vs L1 counters.
# 5. emit (emit.py, asm.py) — Scoreboard, REPLAY/MOP loop acceleration,
#    PROG_READ_PORTS, 5-RISC binary packing & disk cache.

# place — dst half-sync and minimal sync scheduling
#
# There's no DValid handoff from math to pack. When a loop can rotate dst, we
# split it into two halves of 16 FP32 faces and use two handoffs, ready and free.
# Both TRISCs know which half to use from the loop index.
#
# Iteration   TRISC1 computes into                   TRISC2 can still be packing
# 0           Rows 0–255                             Nothing yet
# 1           Rows 256–511                           Result 0 from rows 0–255
# 2           Rows 0–255, once result 0 is free      Result 1 from rows 256–511
#
# TRISC1 posts ready when math finishes. TRISC2 waits for and consumes that signal,
# packs the result, then posts free. The key is when TRISC1 waits for free. It
# can start result 1 immediately. It only needs result 0 out of the way when it
# comes around to the same rows for result 2.
#
# In DEBUG=3 you'll see this as Dst release credits=1. We start the free semaphore
# at 1 and have math consume one credit at the end of each iteration. The first
# credit is there because the second half starts empty. After that, every credit
# comes from pack finishing a result. If we used the same rows every iteration,
# we'd start with zero credits.
#
# More generally, the compiler (../tinybh/compiler/lower.py) looks at which RISCs
# touch the same storage, adds the waits needed for reads and reuse, and runs a
# forward vector-clock + backward pass to remove redundant waits.

# split — hardware semaphores vs L1 counters
#
# For handoffs between TRISCs (TRISC0..2), split() assigns one of the eight
# hardware semaphores (0..7) when available, provided the maximum number of posts
# that can run ahead of waits (_sem_bound) is at most 15 (a Tensix semaphore is
# a 4-bit counter). If it runs out of semaphores or the bound could exceed 15,
# it falls back to an L1 counter in KERNEL_CTRL (just like BRISC/NCRISC handoffs).
#
# You'll also see a semaphore between TRISC0 and TRISC1 when unpacking directly
# to dst (as in the raw add-one example in ../tests/roofline/test_pipeline.py). Skipping
# srcA/srcB means there's no DValid bit to wait on.

# emit — who waits for the engines? (Scoreboard)
#
# A TRISC can finish issuing instructions long before its engine finishes
# executing them. Imagine TRISC1 posting ready while the SFPU is still writing
# the last few rows.
#
# The assembler's scoreboard (../tinybh/compiler/emit.py) tracks which engines
# have work in flight. Even in @raw_kernel (tinybh.raw), calling k.trisc1.SEMPOST(...)
# goes through the scoreboard, which inserts STALLWAIT before the post when
# needed. It also handles local hazards like switching between FPU and SFPU,
# inserting SFPNOPs, or stalling before changing a configuration register an
# engine is still using.

# Next up in 5-verify-precision-and-sim.py
