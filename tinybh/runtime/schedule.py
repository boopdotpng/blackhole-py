from collections import deque
from tinybh.helpers import DEFAULT_FLOAT, DEFAULT_INT, SPEC, DEBUG, VIZ, PMC, Context, panic, partition
from tinybh.ir.ops import PatternMatcher, graph_rewrite, UOp, Ops, UPat, trace_kernel, ProgramInfo, GroupOp, gate_kernel_sink, pm_drop_after
from tinybh.ir.spec import type_verify, spec_tensor
from tinybh.ir.movement import mop_cleanup
from tinybh.compiler import TTRenderer
from tinybh.compiler.linearizer import linearize  # noqa: F401
from tinybh.runtime.multi import multi_pm
from tinybh.runtime.memory import memory_plan_rewrite
from tinybh.dtype import dtypes

# inject IF/ENDIF. only needed if device doesn't support gated stores
pm_linearize_cleanups = PatternMatcher([
  # if statements are not allowed in the graph
  (UPat((Ops.IF, Ops.ENDIF)), lambda: panic(RuntimeError, "if not allowed in graph")),
  # gated STORE becomes IF-STORE-ENDIF. this is the only use of IF-ENDIF
  (UPat(Ops.STORE, name="u", src=(UPat((Ops.INDEX, Ops.SHRINK)).or_casted(), UPat(), UPat(name="gate", dtype=dtypes.bool))),
   lambda u, gate: ((st:=u.replace(src=u.src[0:2])), [mif:=UOp(Ops.IF, src=(gate, u.src[0])), st, UOp(Ops.ENDIF, src=(mif,))])),
])

# requires lst be toposorted. like graph rewrite, but for lines
def line_rewrite(lst:list[UOp], pm:PatternMatcher, ctx=None) -> list[UOp]:
  newlst = []
  replaced: dict[UOp, UOp] = {}
  for u in lst:
    nu = u
    if replaced and (src:=tuple(replaced.get(x, x) for x in u.src)) != u.src: nu = UOp(u.op, src, u.arg)
    if (ret:=pm.rewrite(nu, ctx)) is not None:
      nu, emitted = ret
      newlst.extend(emitted)
    else: newlst.append(nu)
    if nu is not u: replaced[u] = nu
    elif u in replaced: del replaced[u]
  return newlst

def linearize_cleanups(lst:list[UOp]) -> list[UOp]:
  return line_rewrite(lst, pm_linearize_cleanups)


program_info:dict[bytes, object] = {}

@Context(ALLOW_DEVICE_USAGE=0)
def do_to_program(ast:UOp, renderer:TTRenderer) -> UOp:
  sink = ast.src[0] if ast.op is Ops.PROGRAM else ast
  if not renderer.is_lowered(sink): raise NotImplementedError(f"expected a Blackhole kernel, got {sink.arg}")
  with trace_kernel(sink.arg.name) as trace:
    prg = renderer.assemble_program(UOp(Ops.PROGRAM, src=(sink,), arg=ProgramInfo.from_sink(sink)), sink)
    trace.key, trace.binary = prg.key, prg.src[3].arg
    if trace.info is not None: program_info[prg.key] = trace.info
  return prg

to_program_config = (DEFAULT_FLOAT, DEFAULT_INT, PMC, VIZ)
to_program_context = (*to_program_config, SPEC, DEBUG)
def to_program_key(ast:UOp, renderer:TTRenderer) -> tuple:
  return (ast.key, *[x.value for x in to_program_config])

to_program_cache: dict[tuple, UOp] = {}
def to_program(ast:UOp, renderer:TTRenderer) -> UOp:
  if (prg:=to_program_cache.get(key:=to_program_key(ast, renderer))) is None: to_program_cache[key] = prg = do_to_program(ast, renderer)
  return prg

# **** schedule linearizer

# unwrap VIEW/CAST/etc to find the actual data source (kernel output, buffer, or multi-device op)
def _unwrap_src(s: UOp) -> UOp:
  while len(s.src) and s.op not in GroupOp.Defines|{Ops.AFTER, Ops.MSELECT, Ops.MSTACK}: s = s.src[0]
  return s

# a buffer state is a define or an AFTER. MSELECT/MSTACK join per-device states
def _states(s: UOp) -> list[UOp]:
  s = _unwrap_src(s)
  if s.op in {Ops.MSELECT, Ops.MSTACK}: return [st for ss in s.src for st in _states(ss)]
  if s.op is Ops.CONST: return []  # a constant arg, e.g. the device number of one device, reads no buffer
  assert s.op in GroupOp.Defines|{Ops.AFTER}, f"input to kernel must resolve to a buffer state, not {s.op}"
  return [s]

def create_schedule(sched_sink:UOp) -> UOp:
  # build dependency graph: kernels and buffer-state barriers
  children: dict[UOp, list[UOp]] = {}
  in_degree: dict[UOp, int] = {}
  writes: dict[UOp, tuple[UOp, tuple[UOp, ...]]] = {}  # superseded state -> (AFTER, new kernels)
  reads: list[tuple[UOp, UOp, UOp]] = []  # (reader AFTER, reader kernel, buffer state read)
  for u in sched_sink.toposort(gate_kernel_sink):
    if u.op is not Ops.AFTER: continue
    kernels, after_deps = partition(u.src[1:], lambda s: s.op is Ops.CALL)
    assert all(s.op is Ops.AFTER for s in after_deps), f"AFTER source should be CALL or AFTER, not {[s.op for s in after_deps]}"
    read_states = {k:[st for s in k.src[1:] for st in _states(s)] for k in kernels}
    # the prior state is the first of its source and the same-buffer states its kernels read that is not superseded yet
    prior_states = [_unwrap_src(u.src[0]), *[st for k in kernels for st in read_states[k] if st.storage_base is u.storage_base]]
    prev_state = next((st for st in prior_states if st not in writes), prior_states[0])
    # writes to one buffer are a chain of states: at most one AFTER supersedes a state
    if prev_state in writes: raise RuntimeError("sibling AFTERs detected in assign graph")
    new_kernels = tuple(k for k in kernels if all(a.storage_base is not u.storage_base for a in children.get(k, [])))
    writes[prev_state] = (u, new_kernels)
    # a buffer state is a node after its prior state, its joins and its kernels, so readers inherit its history
    in_degree.setdefault(u, 0)
    for st in ([prev_state] if prev_state.op is Ops.AFTER else []) + [*after_deps, *kernels]:
      children.setdefault(st, []).append(u)
      in_degree[u] += 1
    for k in kernels:
      in_degree.setdefault(k, 0)
      reads += [(u, k, st) for st in read_states[k]]
      # RAW deps: a kernel runs after the states it reads or joins
      for st in read_states[k] + [st for s in after_deps for st in _states(s)]:
        if st.op is Ops.AFTER:
          children.setdefault(st, []).append(k)
          in_degree[k] += 1
  # WAR deps: a kernel reading buffer state S must run before another write that supersedes S. an AFTER only
  # supersedes its immediate prior state; a kernel already on an earlier state of the same buffer is an ordering dep, not a write
  for u, k, s in reads:
    a, write_kernels = writes.get(s, (u, ()))
    if a is u: continue
    for t in write_kernels:
      if t is not k:
        children.setdefault(k, []).append(t)
        in_degree[t] += 1

  queue: deque[UOp] = deque(k for k,v in in_degree.items() if v == 0)
  linearized: list[UOp] = []
  while len(queue):
    rk = queue.popleft()
    if rk.op is Ops.CALL:
      linearized.append(rk)
    for x in children.get(rk, []):
      in_degree[x] -= 1
      if in_degree[x] == 0: queue.append(x)
  if any(in_degree.values()): raise RuntimeError("cycle detected in assign graph")
  return graph_rewrite(UOp(Ops.LINEAR, src=tuple(linearized)), pm_drop_after, bottom_up=True, name="strip states")

schedule_cache: dict[tuple, UOp] = {}

def _copy(dst:UOp, src:UOp) -> UOp:
  if src.op in (Ops.COPY, Ops.STAGE): src = src.src[0]
  if src.op is Ops.MSTACK:
    src = src.replace(src=tuple(s.src[0] if s.op in (Ops.COPY, Ops.STAGE) else s for s in src.src))
  if src.device is None or dst.dtype != src.dtype or src.storage_base.op not in GroupOp.Defines|{Ops.MSTACK, Ops.MSELECT}:
    raise NotImplementedError("a tensor computation requires a Blackhole kernel")
  return dst.store_call(src)

def _materialize(x:UOp) -> UOp:
  if x.op is Ops.STAGE: return x.src[0]
  buf = UOp.alloc((x.max_numel(),), x.dtype, device=x.device).reshape(x.max_shape)
  return buf.after(_copy(buf, x.src[0]))

# Only TT kernels and contiguous transfers are executable. Keep views on the call arguments until
# after topological scheduling so a slice still depends on the last writer of its backing storage.
pm_transfers = PatternMatcher([
  (UPat(Ops.STORE, src=(UPat(name="dst"), UPat(name="src"))), _copy),
  (UPat((Ops.COPY, Ops.STAGE), name="x"), _materialize),
])

def create_linear(fn:UOp) -> UOp:
  if SPEC: type_verify(fn, spec_tensor)
  sink = graph_rewrite(fn, multi_pm+mop_cleanup, name="resolve shards")
  sink = graph_rewrite(sink, pm_transfers, bottom_up=True, name="materialize transfers")
  return memory_plan_rewrite(create_schedule(sink))
