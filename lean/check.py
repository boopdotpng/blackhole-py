"""Check Inkling bank transitions, inter-RISC edges, Dst mappings and projections with Lean. Offline only."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import subprocess, tempfile
from examples.inkling import Inkling2Mini
from tinybh import dtypes
from tinybh.hw.program import GRID_ROWS
from tinybh.kernel import TileEmitter, ir, sym
from tinybh.kernel.place import adj16, adj32, adj32_noswizzle, write_ports
from tinybh.kernel.sync import edge_table

def project(bindings):
  parts = []
  for b in bindings:
    s = b.op
    if isinstance(s, (ir.When, ir.Loop)):
      body = project(b.body)
      if body != '.skip': parts.append(f'(.star {body})')
      continue
    e = ir.effect(s)
    if e.fill and not e.gives: parts.append('(.op .borrowB)')
    if e.uses:
      banks = ''.join(c for c, bit in zip('AB', (ir.SRCA, ir.SRCB)) if e.uses & bit)
      flags = ' '.join(str(bool(e.release & bit)).lower() for bit in (ir.SRCA, ir.SRCB) if e.uses & bit)
      parts.append(f'(.op (.read{banks} {flags}))')
    if e.gives: parts.append({ir.SRCA:'(.op .putA)', ir.SRCB:'(.op .putB)'}[e.gives])
  if not parts: return '.skip'
  code = parts.pop()
  for x in reversed(parts): code = f'(.seq {x} {code})'
  return code

def require(cond):
  if not cond: raise ValueError('unexpected projection or routing in traced kernel')

def environments(k, loop):
  require(k.cores == 138)
  for c in range(k.cores):
    x,y = divmod(c, GRID_ROWS)
    env = dict(core_id=c, core_x=x, core_y=y)
    trips = sym(loop.n).eval(env)
    require(0 <= trips <= 272)
    for i in range(trips): yield {**env, loop.var:i}

def block(view, width, env):
  index, rem = divmod(view.offset.eval(env),width)
  require(index >= 0 and rem == 0)
  return index

def same(a,b):
  # The values differ in SSA version while the accessed region is identical.
  return replace(a,stamp=0) == replace(b,stamp=0)

def product(z, outer, inner, a, b, mac, faces):
  require(isinstance(z,ir.ZeroDst) and same(z.dst,mac.dst) and mac.dst.shape == (faces,1,16))
  require(isinstance(mac,ir.Mvmul) and not (mac.bcast or mac.pool) and mac.dst_acc == 'f32')
  require((a.unit,b.unit,mac.na,mac.nb) == (0,1,faces,1) and not b.transpose)
  require(a.dst is b.dst is None and not (a.tileize or b.tileize) and b.src.dtype is dtypes.bfloat16)
  return outer.n,inner.n,mac.phases,mac.fidelity_incr

def plain(pack):
  return not (pack.l1_acc or pack.relu or pack.untileize) and pack.cols == 16 and pack.rows >= pack.src.shape[-2]

def projection(k):
  *_, prep, jobs = k.schedule()
  z, outer, pack, store = jobs.body
  copy, inner = outer.body
  a, b, mac = inner.body
  plan = product(z,outer,inner,a,b,mac,2)
  n, rows = k.params[2].shape[0], prep.n
  require(n in (269,271) and rows in (1,3) and k.params[2].shape == (n,36,4,2,16,16))
  require(k.params[3].shape == (272,2,1,16) and store.dst.buf is k.params[3])
  require(plain(pack) and same(pack.src,z.dst) and same(pack.dst,store.src) and store.route is None)
  for v in (store.src, store.dst, pack.src):
    require(v.dtype is dtypes.float32 and v.is_contiguous() and v.numel == 32)
  require(copy.src.buf is k.params[2] and copy.dst.buf is a.src.buf and copy.route is None and not a.transpose)
  for v,size in ((a.src,512),(b.src,16),(copy.src,2048),(copy.dst,2048)):
    require(v.dtype is dtypes.bfloat16 and v.is_contiguous() and v.numel == size)
  require(copy.dst.offset == sym(0) and a.src.offset == inner.var*512)
  prepared = prep.body[-1]
  require(plain(prepared) and prepared.dst.buf is b.src.buf and prepared.dst.offset == prep.var*2304)
  require(prepared.dst.is_contiguous() and prepared.dst.numel == 2304)
  # Check both affine K strides exactly, then export the independent bases.
  w = copy.src.offset - outer.var*2048
  x = b.src.offset - outer.var*64 - inner.var*16
  events = []
  for env in environments(k,jobs):
    dst = block(store.dst,32,env)
    wb,xb = w.eval(env), x.eval(env)
    require(wb >= 0 and not wb % (2304*32) and xb >= 0 and not xb % 2304)
    events.append((dst,wb//(2304*32),xb//2304))
  return plan,rows,n,tuple(events)

def expert_plan(k):
  jobs, first, second, mcast = k.schedule()
  z0, z1, outer, up, act, pack = jobs.body
  g, u, inner = outer.body
  b, ag, mg, au, mu = inner.body
  plan = product(z0,outer,inner,ag,b,mg,4)
  require(plan == product(z1,outer,inner,au,b,mu,4) and mg.release == ir.SRCA and mu.release == ir.BOTH)
  x,W,ids,gains,y = k.params
  bits = {dtypes.bfp4:4,dtypes.bfp8:8}[W.dtype]
  size = ag.src.nbytes
  require(W.shape == (128,2,18,12,12,size//16,16) and x.shape == (144,1,16))
  require(b.src.buf is x and b.src.offset == (outer.var*12 + inner.var)*16 and b.src.numel == 16)
  require(b.src.is_contiguous() and y.shape == (8,72,1,16) and y.dtype is dtypes.bfloat16)
  index, = (v for v in g.src.offset.vars() if v.kind == 'scalar')
  require(index.ref.buf is ids and ids.dtype is dtypes.i32)
  bases = []
  for load,a in ((g,ag),(u,au)):
    require(load.src.buf is W and load.dst.buf is a.src.buf and a.transpose and load.route is None)
    require(a.src.nbytes == size and a.src.offset == inner.var*size and load.dst.offset == sym(0))
    require(load.src.nbytes == 12*size and all(v.is_contiguous() for v in (a.src,load.src,load.dst)))
    # Cancel the exact clamped symbol, independent of its runtime value.
    bases.append(load.src.offset - index.clamp(0,127)*(36*144*size) - outer.var*(12*size))
  upper, gain = ir.lane_refs(up.expr)
  gate, scaled = ir.lane_refs(act.expr)
  require(same(upper,z1.dst) and gain.ref.buf is gains and same(gate,z0.dst))
  require(same(scaled,up.dst) and same(pack.src,act.dst) and plain(pack) and pack.dst.offset == jobs.var*64)
  require(mcast.route.kind == 'all' and mcast.route.coord == sym(129) and mcast.dst.buf is y and mcast.dst.numel == y.numel)
  for i,s in enumerate((first,second)):
    require(isinstance(s.route,ir.Gather) and s.src.buf is pack.dst.buf and s.src.offset == sym(64*i))
    require(s.dst.buf is y and s.src.numel == 64)
  events = []
  for env in environments(k,jobs):
    i = env[jobs.var]
    require(i < 2 and second.route.to.eval(env) == (129 if jobs.n.eval(env) == 2 else 0))
    s = (first,second)[i]
    require(s.route.to.eval(env) == 129)
    offsets = [v.eval(env) for v in bases]
    require(all(v >= 0 and not v % (144*size) for v in offsets))
    events.append((block(s.dst,64,env), index.ref.offset.eval(env), *(v//(144*size) for v in offsets), gain.ref.offset.eval(env)))
  return plan,bits,size,tuple(events)

def lean_tuple(values): return '⟨' + ','.join(map(str,values)) + '⟩'

def schedule(launches, limit):
  kernels = {id(l.kernel):l.kernel for l in launches}
  for k in kernels.values():
    emit = TileEmitter(k,l1_limit=limit)
    emit.compile()  # Includes the retry if the image changes scratch placement.
    yield edge_table(emit.es)

def row_tables():
  # Compare every address used by placement with the independent bit-vector model.
  for start in range(0,1024,32):
    rows = range(start,start+32)
    for f,name in ((adj16,'adj16'),(adj32,'adj32'),(adj32_noswizzle,'valid32'),
                   (lambda r:write_ports(frozenset({1024+r})).bit_length()-1,'port')):
      if name in ('adj32','valid32') and start >= 512: continue
      yield (f'example : (List.range 32).map (fun i => Dst.{name} (BitVec.ofNat 10 (i + {start}))) = '
             f'{list(map(f,rows))} := by decide +kernel\n')

def main():
  body, head, _ = Inkling2Mini.trace_offline(compile_kernels=False)
  launches = body.launches + head.launches
  codes = Counter(project(l.kernel.body) for l in launches)
  source = ''.join(f'import Blackhole.Verify.{n}\n' for n in ('Banks','Qkv','Moe','Sync','Dst'))
  source += 'open Banks Qkv\nset_option maxRecDepth 4096\n' + ''.join(row_tables())
  tables = Counter(schedule(launches, body.l1_limit))
  for i,table in enumerate(tables):
    edges = ','.join(map(lean_tuple,table))
    source += f'def edges{i} : List Sync.Edge := [{edges}]\n'
    source += f'example : Sync.Safe edges{i} := Sync.certify _ (by decide +kernel)\n'
  source += 'example : Sync.Edge.ok ⟨0,1,2,2,1,0⟩ = false := by decide +kernel\n' 
  for i,code in enumerate(codes):
    source += f'def p{i} : Code := {code}\nexample : Safe p{i} := certify _ (by decide +kernel)\n'
  reuse = next(code for code in codes if 'readAB true false' in code)
  bad = reuse.replace('readAB true false', 'readAB true true', 1)
  source += f'example : check {bad} empty = none := by decide +kernel\n'
  projections = [l.kernel for l in body.launches if l.kernel.name == 'qkv_project']
  plans = {projection(k) for k in {id(k):k for k in projections}.values()}
  require({(n,r) for _,r,n,_ in plans} == {(269,1),(269,3),(271,3)})
  for i, (plan,rows,n,events) in enumerate(sorted(plans)):
    source += f'def jobs{i} : List Job := [{",".join(map(lean_tuple,events))}]\n'
    source += (f'example : Refines {lean_tuple(plan)} {rows} {n} jobs{i} := '
               'Qkv.certify _ _ _ _ rfl (by decide +kernel) (by decide +kernel)\n')
    source += f'example : ¬ (List.range {n}).Perm ((jobs{i}.set 1 jobs{i}[0]).map Job.dst) := by decide +kernel\n'
  source += 'example : Job.ok 3 ⟨269,269,0⟩ = false := by decide +kernel\n'
  experts = [l.kernel for l in body.launches if l.kernel.name == 'moe_up']
  tables_moe = {expert_plan(k) for k in {id(k):k for k in experts}.values()}
  require({bits for _,bits,_,_ in tables_moe} == {4,8})
  for i,(plan,bits,size,routes) in enumerate(sorted(tables_moe)):
    source += f'def routes{i} : List Moe.Route := [{",".join(map(lean_tuple,routes))}]\n'
    source += (f'example : Moe.Refines {lean_tuple(plan)} {bits} {size} routes{i} := '
               'Moe.certify _ _ _ _ rfl (by decide +kernel) (by decide +kernel) (by decide +kernel)\n')
  source += 'example : Moe.Route.ok ⟨0,0,0,17,0⟩ = false := by decide +kernel\n'
  with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / 'Inkling.lean'
    out.write_text(source)
    subprocess.run(['lake','env','lean',str(out)], cwd=Path(__file__).parent, check=True)
  print(f'Lean checked {len(launches)} launches ({len(codes)} bank programs, {len(tables)} sync plans, all Dst rows), {len(projections)} QKV and {len(experts)} MoE projections and negative controls.')

if __name__ == '__main__': main()
