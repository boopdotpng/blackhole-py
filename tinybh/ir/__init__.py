# flake8: noqa: E702
"""Blackhole Kernel & Tensor IR opcodes."""
from enum import auto, IntEnum, Enum

class FastEnum(IntEnum):
  def __str__(self): return Enum.__str__(self)
  def __repr__(x): return str(x)
  @staticmethod
  def _generate_next_value_(_, __, ___, last_values): return 1 + max([0, *last_values, *[max(c) for c in FastEnum.__subclasses__()]])

# The order of Ops controls toposort ordering.
class Ops(FastEnum):
  # 1 -- defines / specials
  SPECIAL = auto()
  BUFFER = auto(); ALLOC = auto(); EXTERN = auto()

  # 2 -- structure & calls
  NOOP = auto(); REWRITE_ERROR = auto()
  PARAM = auto(); CALL = auto()
  PROGRAM = auto(); LINEAR = auto(); SOURCE = auto(); BINARY = auto()
  SINK = auto(); AFTER = auto()
  STACK = auto()

  # 3 -- memory
  INDEX = auto(); SHRINK = auto()
  LOAD = auto(); STORE = auto()

  # 4 -- math
  CAST = auto(); BITCAST = auto(); EXP2 = auto(); LOG2 = auto(); SIN = auto()
  SQRT = auto(); RECIP = auto(); NEG = auto(); TRUNC = auto()
  ADD = auto(); MUL = auto(); SHL = auto(); SHR = auto(); TRUNCDIV = auto(); MAX = auto(); TRUNCMOD = auto()
  CMPLT = auto(); CMPNE = auto(); CMPEQ = auto()
  XOR = auto(); OR = auto(); AND = auto()
  SUB = auto(); FDIV = auto()
  DIV = auto(); MOD = auto()
  WHERE = auto(); MULACC = auto()

  # 5 -- control flow & constants
  BARRIER = auto(); RANGE = auto(); END = auto()
  BACKEDGE = auto()  # (body, unbounded RANGE, condition): repeat while condition is true
  CONST = auto()

  # 6 -- tensor-graph ops
  DETACH = auto()
  STAGE = auto(); COPY = auto(); MSELECT = auto(); MSTACK = auto(); NATIVE = auto()
  RESHAPE = auto(); PERMUTE = auto(); EXPAND = auto(); PAD = auto()
  UNSHARD = auto()
  REDUCE = auto()

class GroupOp:
  Unary = {Ops.EXP2, Ops.LOG2, Ops.SIN, Ops.SQRT, Ops.RECIP, Ops.NEG, Ops.TRUNC}
  Binary = {Ops.ADD, Ops.MUL, Ops.TRUNCDIV, Ops.MAX, Ops.TRUNCMOD, Ops.CMPLT, Ops.CMPNE, Ops.CMPEQ,
            Ops.XOR, Ops.SHL, Ops.SHR, Ops.OR, Ops.AND, Ops.SUB, Ops.FDIV, Ops.DIV, Ops.MOD}
  Ternary = {Ops.WHERE, Ops.MULACC}
  ALU = set.union(Unary, Binary, Ternary)
  Broadcastable = set.union(Binary, Ternary)

  Elementwise = set.union(ALU, {Ops.CAST, Ops.BITCAST})
  UnaryElementwise = Unary | {Ops.CAST}
  Defines = {Ops.PARAM, Ops.BUFFER, Ops.ALLOC, Ops.EXTERN, Ops.BINARY}
  Irreducible = {Ops.CONST, Ops.SPECIAL, Ops.RANGE, Ops.PARAM}
  Movement = {Ops.RESHAPE, Ops.EXPAND, Ops.PERMUTE, Ops.PAD, Ops.SHRINK}
  ShapeChanging = Movement | {Ops.UNSHARD, Ops.REDUCE}
  PassthroughDType = {Ops.LOAD, Ops.UNSHARD, Ops.REDUCE, Ops.AFTER, Ops.RANGE, Ops.COPY, Ops.STAGE, Ops.DETACH,
                      Ops.MSTACK, Ops.MSELECT, Ops.SPECIAL, Ops.END, Ops.NEG, Ops.TRUNC} | Movement
  Effect = {Ops.STORE, Ops.CALL, Ops.BARRIER}
  Commutative = {Ops.ADD, Ops.MUL, Ops.MAX, Ops.CMPNE, Ops.CMPEQ, Ops.XOR, Ops.AND, Ops.OR}
  Associative = {Ops.ADD, Ops.MUL, Ops.AND, Ops.OR, Ops.MAX, Ops.XOR}
  Idempotent = {Ops.OR, Ops.AND, Ops.MAX}
  Reduce = {Ops.ADD, Ops.MUL, Ops.MAX}
  Comparison = {Ops.CMPLT, Ops.CMPNE, Ops.CMPEQ}
  PromoteDType = Broadcastable - Comparison - {Ops.WHERE, Ops.FDIV, Ops.SHL, Ops.SHR}
  All = set(Ops)
