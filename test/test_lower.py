"""The lowering without a card: each core's instructions for the ops.py kernels, src0 against the op each instruction
implements, and the protocol between the cores (every ring and semaphore balanced within each loop).

  python -m unittest test.test_lower"""
import sys, unittest
from collections import Counter
from tinygrad.uop.ops import Ops, UOp
sys.argv = sys.argv[:1]
from examples import ops   # noqa: E402
from test import kernels   # noqa: E402
from tinybh import compiler   # noqa: E402
from tinybh.compiler.ttops import ROLES, TTOps, code, is_tt, operands, src0, value   # noqa: E402

KERNELS = ("plus_one", "add", "chain", "unary", "row_sums", "row_maxes")
IMPLEMENTS = {TTOps.SFPU_ADD: (Ops.ADD,), TTOps.SFPU_SUB: (Ops.SUB,), TTOps.SFPU_MUL: (Ops.MUL,), TTOps.SFPU_MAX: (Ops.MAX,),
              TTOps.SFPU_NEG: (Ops.NEG,), TTOps.SFPU_EXP: (Ops.EXP2,), TTOps.SFPU_RECIP: (Ops.RECIP,),
              TTOps.SFPU_SQRT: (Ops.SQRT,), TTOps.SFPU_RSQRT: (Ops.RECIP,), TTOps.DRAM_TO_L1: (Ops.INDEX,),
              TTOps.UNPACK: (Ops.INDEX,), TTOps.UNPACK_SRCA: (Ops.INDEX,), TTOps.SRCA_TO_DST: (Ops.INDEX,),
              TTOps.UNPACK_SRCB: (Ops.INDEX,), TTOps.SRCB_TO_DST: (Ops.INDEX,),
              TTOps.PACK: (Ops.STORE,), TTOps.L1_TO_DRAM: (Ops.STORE,), TTOps.SFPU_FILL: (Ops.CONST,),
              TTOps.SFPU_ACC_ADD: (Ops.REDUCE,), TTOps.SFPU_ACC_MAX: (Ops.REDUCE,), TTOps.SFPU_ROW_SUM: (Ops.REDUCE,),
              TTOps.SFPU_ROW_MAX: (Ops.REDUCE,), TTOps.SFPU_LT: (Ops.CMPLT,), TTOps.SFPU_WHERE: (Ops.WHERE,),
              TTOps.SFPU_COL_INDEX: (Ops.RANGE,)}

def program(name: str):
  return compiler.compile(ops._traced()[name] if name in ("plus_one", "add") else kernels.traced()[name])

def instructions(lin: list[UOp]) -> list[str]:
  """A core's program without its scalars: loops and instruction names."""
  out = []
  for u in lin:
    if u.op in (Ops.RANGE, Ops.END, Ops.IF, Ops.ENDIF): out.append(u.op.name.lower())
    elif is_tt(u): out.append(code(u).name.lower())
  return out

def loop_bodies(lin: list[UOp]) -> dict:
  """The ops directly in each loop (not in loops inside it), by the loop's axis (the same on every core); None: outside
  every loop."""
  out: dict = {None: []}
  stack: list = [None]
  for u in lin:
    if u.op is Ops.RANGE: stack.append(u.arg); out.setdefault(u.arg, [])
    elif u.op is Ops.END: stack.pop()
    else: out[stack[-1]].append(u)
  return out

class TestLower(unittest.TestCase):
  def test_plus_one_cores(self):
    p = program("plus_one")
    want = {
      "brisc": ["range", "ring_reserve", "dram_to_l1", "ring_push", "end"],
      "ncrisc": ["range", "ring_wait", "l1_to_dram", "ring_pop", "end"],
      "trisc0": ["range", "ring_wait", "sem_wait_zero", "sem_get", "unpack", "stall", "drain", "ring_pop", "stall", "sem_post", "end"],
      "trisc1": ["range", "stall", "sem_wait_max", "sem_post", "sem_wait_max", "sem_wait_zero", "sem_get", "stall", "sfpu_add",
                 "stall", "sem_post", "end"],
      "trisc2": ["range", "ring_reserve", "sem_wait_zero", "pack", "stall", "sem_get", "drain", "ring_push", "end"]}
    for r in ROLES: self.assertEqual(instructions(p.cores[r]), want[r], r)

  def test_image_sizes(self):
    self.assertEqual({r: len(b) for r, b in program("plus_one").images.items()},
                     {"brisc": 232, "ncrisc": 240, "trisc0": 376, "trisc1": 228, "trisc2": 580})
    self.assertEqual({r: len(b) for r, b in program("add").images.items()},
                     {"brisc": 328, "ncrisc": 240, "trisc0": 600, "trisc1": 252, "trisc2": 588})

  def test_last_reads(self):
    """Every SFPU instruction's inputs read for the last time: only inputs in Dst, and each value's last read at most once."""
    for name in ("chain", "unary", "row_sums", "row_maxes"):
      lin = program(name).cores["trisc1"]
      seen = set()
      for u in lin:
        if not (is_tt(u) and code(u).name.startswith("SFPU_") and code(u) is not TTOps.SFPU_FILL): continue
        m = int(value(operands(u)[-1]))
        for i, o in enumerate(operands(u)):
          if m >> i & 1:
            self.assertTrue(is_tt(o), f"{name}: last read of an immediate")
            self.assertNotIn(o, seen, f"{name}: {o.op} read for the last time twice"); seen.add(o)
      self.assertTrue(seen, f"{name}: no last reads")

  def test_accumulator(self):
    """A reduction's accumulator: filled before its loop, accumulated in it into its own register, read after it."""
    for name in ("row_sums", "row_maxes"):
      lin = program(name).cores["trisc1"]
      fill = next(u for u in lin if is_tt(u) and code(u) is TTOps.SFPU_FILL)
      acc = next(i for i, u in enumerate(lin) if is_tt(u) and code(u).name.startswith("SFPU_ACC_"))
      row = next(i for i, u in enumerate(lin) if is_tt(u) and code(u).name.startswith("SFPU_ROW_"))
      depth = lambda i: sum(1 if u.op is Ops.RANGE else -1 if u.op is Ops.END else 0 for u in lin[:i])   # noqa: E731
      self.assertIs(operands(lin[acc])[0], fill); self.assertIs(operands(lin[row])[0], fill)
      self.assertEqual((depth(lin.index(fill)), depth(acc), depth(row)), (1, 2, 1), name)
      self.assertFalse(int(value(operands(lin[acc])[-1])) & 1, f"{name}: the accumulator is read again")

  def test_src0(self):
    """Every instruction that implements a graph op has that op as src0; handshakes implement nothing."""
    for name in KERNELS:
      for r, lin in program(name).cores.items():
        for u in lin:
          if not is_tt(u) or code(u) is TTOps.RECV: continue
          s = src0(u)
          if code(u) in IMPLEMENTS: self.assertIn(s.op if s is not None else None, IMPLEMENTS[code(u)], f"{name} {r} {code(u)}")
          else: self.assertIsNone(s, f"{name} {r} {code(u)}")

  def test_rings_balance(self):
    """Each ring: one producer reserving and pushing, one consumer waiting and popping, as often in every loop body."""
    for name in KERNELS:
      p = program(name)
      count: Counter = Counter()
      for r, lin in p.cores.items():
        for body in loop_bodies(lin).values():
          for u in body:
            if is_tt(u) and code(u).name.startswith("RING_"): count[(operands(u)[0], code(u), r)] += 1
      rings = {k[0] for k in count}
      for ring in rings:
        mine = {(c, r): n for (g, c, r), n in count.items() if g == ring}
        prod = {r for (c, r) in mine if c in (TTOps.RING_RESERVE, TTOps.RING_PUSH)}
        cons = {r for (c, r) in mine if c in (TTOps.RING_WAIT, TTOps.RING_POP)}
        self.assertEqual(len(prod), 1, f"{name} {ring}: producers {prod}")
        self.assertEqual(len(cons), 1, f"{name} {ring}: consumers {cons}")
        (pr,), (co,) = prod, cons
        n = mine[(TTOps.RING_RESERVE, pr)]
        rest = ((TTOps.RING_PUSH, pr), (TTOps.RING_WAIT, co), (TTOps.RING_POP, co))
        self.assertEqual([mine.get(k, 0) for k in rest], [n] * 3, f"{name} {ring}")

  def test_semaphores_balance(self):
    """In every loop body, each semaphore is posted as often as it is taken (SEMGET), across the TRISCs."""
    for name in KERNELS:
      p = program(name)
      bodies = [loop_bodies(p.cores[r]) for r in ("trisc0", "trisc1", "trisc2")]
      for loop in set().union(*bodies):
        posts: Counter = Counter(); gets: Counter = Counter()
        for b in bodies:
          for u in b.get(loop, []):
            if is_tt(u) and code(u) in (TTOps.SEM_POST, TTOps.SEM_GET):
              (posts if code(u) is TTOps.SEM_POST else gets)[int(value(operands(u)[0]))] += 1
        self.assertEqual(posts, gets, f"{name} loop {loop}")

if __name__ == "__main__": unittest.main()
