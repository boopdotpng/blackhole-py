from dataclasses import replace
from tinybh.helpers import DEBUG, Context, profiling, SCACHE, TT_LINK, srccache_get, srccache_put, NO_MEMORY_PLANNER
from tinybh.ir.ops import Ops, UOp, graph_rewrite, ProgramInfo, KernelInfo, pm_flatten_linear
from tinybh.dtype import AddrSpace
from tinybh.compiler import TTRenderer
from tinybh.runtime.schedule import to_program, to_program_cache, to_program_key, to_program_context, to_program_config, schedule_cache, create_linear
from tinybh.runtime.hcq import pm_unwrap_multi, pm_insert_copy_staging
from tinybh.runtime.worker import get_worker_pool, terminate_worker_pool

# **** parallel lowering + compilation

def _compile_kernel(x:tuple[int, tuple[UOp, TTRenderer], dict]) -> tuple[int, UOp]:
  with Context(**x[2]): return x[0], to_program(*x[1])

def _get_call_to_compile(c:UOp) -> tuple[UOp, TTRenderer]|None:
  ast = c.body
  # a PROGRAM with a ProgramInfo and a BINARY is already compiled
  if (ast.op is Ops.SINK and isinstance(ast.arg, KernelInfo)) or \
     (ast.op is Ops.PROGRAM and not (isinstance(ast.arg, ProgramInfo) and ast.src[-1].op is Ops.BINARY)):
    return ast, TTRenderer()
  return None

def lower_and_compile(linear:UOp) -> UOp:
  # collect the kernels to lower and compile, deduped by their compile cache key
  if not len(ar:={c: a for c in linear.toposort() if c.op is Ops.CALL and (a:=_get_call_to_compile(c)) is not None}): return linear

  # lower and compile what's not cached, in parallel if there's a worker pool
  keys = {c: to_program_key(*a) for c, a in ar.items()}
  todo = list({keys[c]: a for c, a in ar.items() if keys[c] not in to_program_cache}.items())
  if len(todo):
    pool = None if len(todo) == 1 or DEBUG >= 4 or profiling() else get_worker_pool()
    ctx = {v.key: v.value for v in to_program_context}
    tasks = ((i, ast_ren, ctx) for i, (_, ast_ren) in enumerate(todo))
    try:
      for i, prg in (map if pool is None else pool.imap_unordered)(_compile_kernel, tasks): to_program_cache[todo[i][0]] = prg
    except KeyboardInterrupt:
      if pool is not None: terminate_worker_pool()
      raise
    except (NotImplementedError, ValueError) as e:
      # what the compiler refuses names the kernel and the line in it. How it got to a worker is no help
      if pool is None or DEBUG: raise
      raise e.with_traceback(None) from None

  # swap the compiled PROGRAMs into the calls
  return linear.substitute({c: c.replace(src=(to_program_cache[keys[c]], *c.src[1:])) for c in ar},
                           name="precompile kernels")

# **** compile linear

# the storage a linear allocates gets canonical slots, so the linear only depends on what made it. link binds each to fresh storage
def canonical_alloc_slots(linear:UOp) -> UOp:
  allocs = [u for u in linear.toposort() if u.op is Ops.ALLOC and u.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL) and u.device is not None]
  return linear.substitute({b:b.replace(arg=replace(b.arg, slot=-1-i)) for i,b in enumerate(allocs)}, walk=True, name="canonical alloc slots")

def compile_linear(linear:UOp, cache=False) -> UOp:
  if linear.op is Ops.LINEAR: linear = canonical_alloc_slots(linear)
  key = (linear, TT_LINK.value, NO_MEMORY_PLANNER.value, *[x.value for x in to_program_config])
  if cache and SCACHE and (hit:=schedule_cache.get(key)) is not None: return hit
  disk_key = {"key": linear.key + repr(key[1:]).encode()} if cache and SCACHE >= 2 and not profiling() else None
  if disk_key is not None and (hit:=srccache_get("linear_cache", disk_key)) is not None: return schedule_cache.setdefault(key, hit)
  ret = create_linear(linear) if linear.op is Ops.SINK else linear
  ret = graph_rewrite(ret, pm_unwrap_multi+pm_insert_copy_staging+pm_flatten_linear, name="prep calls")
  ret = canonical_alloc_slots(lower_and_compile(ret))
  if cache and SCACHE and ret is not linear: schedule_cache[key] = ret if disk_key is None else srccache_put("linear_cache", disk_key, ret)
  return ret
