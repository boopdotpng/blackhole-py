"""Compile a captured computation and a tinygrad spec into a closed Lean obligation.

The generated problem, not the author, fixes the operations, graph, observations
and quantifiers. The inverse schedule is existential: even our own suggestion is
just a proof hint. Every inverse and every result must be proved.
"""
from __future__ import annotations
import inspect
from math import prod
from types import SimpleNamespace
from tinygrad import Tensor, UOp
from tinybh.compiler.ir import KernelProgram
from tinybh.runtime.grid import P150
from tinybh.runtime.buffer import Buffer
from tinybh.verify.graph import _graph, _key
from tinybh.verify.proof import ProofTask, lean_available as lean_available
from tinybh.verify.stage import _id, _layout, _list, _steps, _witness
from tinybh.verify.tensor import _tensor
from tinybh.verify.tg import from_spec

_HEADER = '''open Blackhole.Equiv BHField Stage
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false
set_option maxHeartbeats 2000000
set_option maxRecDepth 4096'''


def _single(p):
  results = [(f"k0o{i}", o.shape) for i, o in enumerate(p.outputs)]
  inputs = [SimpleNamespace(shape=(p.cores, *m.shape), dtype=m.dtype) if m.space == 'L1' and p.cores > 1 else m for m in p.inputs]
  return inputs, [(p, [(i, m.shape) for i, m in enumerate(p.inputs)], results)], results


def _task(graph, refs, cards=1, layer=None) -> ProofTask:
  inputs, nodes, results = graph
  if not results: raise ValueError('verification requires a returned tensor')
  if len(refs) != len(results)*cards: raise ValueError(f'DIFFERENT: expected {len(results)*cards} outputs, got {len(refs)}')
  params = nodes[0][0].params
  if any(lo < 0 or hi < lo for _, lo, hi in params): raise NotImplementedError('non-natural parameter range')
  bind = ''.join(f' (p{i} : Nat) (lo{i} : {lo} ≤ p{i}) (hi{i} : p{i} ≤ {hi})' for i, (_, lo, hi) in enumerate(params))
  actual = ''.join(f' p{i} lo{i} hi{i}' for i in range(len(params)))
  sig = '(env : Env R) (u : Nat → Regs R)' + bind
  args = 'maps env u' + actual
  fields, guesses, defs = [], [], []
  goals, tactics, unfold, shapes = [], [], [], {}
  for j, (p, sources, dests) in enumerate(nodes):
    ops = _steps(p, cards == 2)
    envs = []
    for sid, sh in sources:
      if isinstance(sid, int):
        sel = str(sid) if cards == 1 else f'(if card then {sid+len(inputs)} else {sid})'
        envs.append(f'fun card _ => env {sel}')
      else:
        envs.append(f'fun _ _ cs => {sid} {args} false (unflatIndex {_list(sh)} (cs.getD 0 0))')
    ins = []
    for i, (m, e) in enumerate(zip(p.inputs, envs, strict=True)):
      cmd = 'workerInput' if m.space == 'L1' and p.cores > 1 else 'input'
      ins.append(f'{cmd} {_id(m)} {i} {_layout(m)} {_list(m.shape)} ({e})')
    defs.append(f'def ops{j} (maps : Maps) {sig} : List (Step R) :=\n  {_list(ins)} ++\n  {ops}')
    unfold.append(f'ops{j}')
    updates = dict(p.updates)
    for i, (m, (name, shape)) in enumerate(zip(p.outputs, dests, strict=True)):
      if m.space == 'L1' and p.cores > 1: raise NotImplementedError('multi-worker L1 output')
      shapes[name] = shape
      k = name + 'Writes'
      fields.append(f'  {name} : ' + (f'∀{bind}, ' if bind else '') + 'WriteWitness')
      guesses.append(f'  {name}{bind} := {_witness(p,m)}')
      wit = f'(maps.{name}{actual})'
      # A fresh output must cover *every* face; a write to an existing input may have holes.
      if i not in updates: wit = f'({{ {wit} with hit := fun _ => true }} : WriteWitness)'
      defs.append(f'def {k} (maps : Maps) {sig} (card : Bool) :=\n  writes (ops{j} {args}) {_id(m)} {p.cores} {p.grid.rows} card {_layout(m)} (u {j})')
      call = f'({k} {args} card) {wit}'
      goals.append(f'(∀ {{R : Type}} [BHField R] {sig} (card : Bool), ValidBijection {call})')
      tactics.append(f'bh_writes [suggested, {k}, ops{j}]')
      value = 'evalMultiOut ' + call
      if i in updates:
        src = updates[i]
        old = f'readTiledInput (({envs[src]} : TwoCardEnv R) card) {src} {_layout(m)} {_list(m.shape)}'
        value = f'evalPartialOut {call} ({old})'
      defs.append(f'def {name} (maps : Maps) {sig} (card : Bool) :=\n  {value}')
      unfold.extend((name,k))
  for i, (ref, (name, shape)) in enumerate(zip(refs, results*cards, strict=True)):
    if tuple(ref.shape) != tuple(shape): raise ValueError(f'DIFFERENT output {i}: {ref.shape} vs {shape}')
    defs.append(f'def spec{i}{bind} : RawTensor R :=\n{_tensor(ref, inputs*cards)}')
    coords = [f'c{k}' for k in range(len(shape))]
    cb = ' '.join(f'({v} : Nat) (h{v} : {v} < {d})' for v,d in zip(coords,shape))
    cs = _list(coords)
    card = str(i >= len(results)).lower()
    flat = f'flatIndex {_list(shape)} {cs}'
    if isinstance(name, int): lhs = f'env {name} [{flat}]'
    else:
      point = cs if shape == shapes[name] else f'(unflatIndex {_list(shapes[name])} ({flat}))'
      lhs = f'{name} {args} {card} {point}'
    defs.append(f'def Output{i} (maps : Maps) : Prop :=\n  ∀ {{R : Type}} [BHField R] {sig} {cb},\n    {lhs} = evalTensor env (spec{i}{actual}) {cs}')
    goals.append(f'Output{i} maps')
    tactics.append(f'unfold Output{i}; bh_equiv [spec{i}] [suggested, {", ".join(unfold)}]')
  if layer is not None:
    defs.append(_layers(layer, results[0][1]))
    goals.append('AllLayers maps')
    tactics.append('apply liftLayer\n    ' + tactics[-1])
  problem = ['import Blackhole.Equiv\n' + _HEADER, 'structure Maps where\n' + '\n'.join(fields),
             'variable {R : Type} [BHField R]', *defs, 'def Obligation : Prop := ∃ maps : Maps,\n  ' + ' ∧\n  '.join(goals)]
  starter = ['import Problem\n' + _HEADER, 'def suggested : Maps where\n' + '\n'.join(guesses),
             'theorem certificate : Obligation := by\n  refine ⟨suggested, ' + ', '.join(['?_']*len(goals)) + '⟩\n' +
             '\n'.join('  · ' + tac for tac in tactics)]
  return ProofTask("\n\n".join(problem)+"\n", "\n\n".join(starter)+"\n")


def _layers(slot, shape):
  state = " → ".join([*(f"Fin {d}" for d in shape), "R"])
  coords = [f"c{i}" for i in range(len(shape))]
  cs = _list(f"{c}.val" for c in coords)
  point = " ".join(f"⟨i / {prod(shape[j + 1:])} % {d}, Nat.mod_lt _ (by decide)⟩" for j, d in enumerate(shape))
  args = " ".join(f"{c}.val {c}.isLt" for c in coords)
  return f"""abbrev State (R : Type) := {state}
def layerEnv (w : Env R) (x : State R) : Env R := fun slot cs =>
  if slot = {slot} then
    let i := cs.getD 0 0
    x {point}
  else w slot cs
def implLayer (maps : Maps) (u : Nat → Regs R) (w : Env R) (x : State R) : State R :=
  fun {' '.join(coords)} => k0o0 maps (layerEnv w x) u false {cs}
def specLayer (w : Env R) (x : State R) : State R :=
  fun {' '.join(coords)} => evalTensor (layerEnv w x) spec0 {cs}
def AllLayers (maps : Maps) : Prop := ∀ {{R : Type}} [BHField R] (u : Nat → Regs R) (ws : List (Env R)) (x : State R),
    runLayers (implLayer maps u) ws x = runLayers specLayer ws x
theorem liftLayer {{maps : Maps}} (h : Output0 maps) : AllLayers maps := by
  intro R _ u ws x
  apply runLayers_congr
  intro w x
  funext {' '.join(coords)}
  exact h (layerEnv w x) u {args}"""


def _call_ref_with_params(ref, sym_inputs: list[Tensor], params: tuple[tuple[str, int, int], ...]):
  if not params: return ref(*sym_inputs)
  sym_p = [(nm, UOp.variable(f"p{i}", int(lo), int(hi))) for i, (nm, lo, hi) in enumerate(params)]
  sig = inspect.signature(ref)
  if any(pr.kind is inspect.Parameter.VAR_KEYWORD for pr in sig.parameters.values()) or all(nm in sig.parameters for nm, _ in sym_p):
    return ref(*sym_inputs, **dict(sym_p))
  return ref(*sym_inputs, *(u for _, u in sym_p))


def _resolve_refs(ref, in_specs, params):
  if isinstance(ref, Tensor): return (ref,)
  if isinstance(ref, tuple) and all(isinstance(t, Tensor) for t in ref): return ref
  if callable(ref):
    res = _call_ref_with_params(ref, [from_spec(b, s) for s, b in enumerate(in_specs)], params)
    return res if isinstance(res, tuple) else (res,)
  raise TypeError(f"unsupported reference type {type(ref).__name__}")


def _target(impl, args: tuple, grid, kwargs: dict):
  from tinybh.compiler.dsl import BuiltKernel, Kernel
  from tinybh.runtime.graph import CompiledQueue, Queue, jit

  if isinstance(impl, (KernelProgram, Queue, CompiledQueue)):
    if args or kwargs: raise TypeError("a lowered program or captured queue already has its arguments bound")
    return impl
  if isinstance(impl, (Kernel, BuiltKernel)):
    p = impl.lower(*args, grid=grid, to="streams", **kwargs)
    if p.updates:
      keys = [_key(x) for x in args if isinstance(x, Buffer)]
      if len(set(keys)) != len(keys): raise NotImplementedError("aliased update arguments")
    return p
  if isinstance(impl, jit) and not args and not kwargs and impl.queue is not None:
    return impl.queue
  if not callable(impl): raise TypeError(f"unsupported verification target {type(impl).__name__}")
  return Queue.capture(impl, *args, grid=grid, stage="streams", **kwargs)


def _obligation(target, ref, *, cards=1, layer=None):
  if isinstance(target, KernelProgram):
    p = (target.trace or target).lower("streams") if target.streams is None else target
    if layer is not None:
      if p.params or p.updates or any(m.space == 'L1' for m in p.inputs): raise NotImplementedError('expected a pure DRAM layer')
      if not 0 <= layer < len(p.inputs) or len(p.outputs) != 1 or p.outputs[0].shape != p.inputs[layer].shape:
        raise ValueError('layer state mismatch')
    graph, params = _single(p), p.params
  else:
    if cards != 1 or layer is not None: raise NotImplementedError('expected a single kernel')
    graph, params = _graph(target), ()
  refs = _resolve_refs(ref, graph[0]*cards, params)
  if cards == 2:
    if len(refs) == 2 and all(isinstance(t, tuple) for t in refs): refs = refs[0] + refs[1]
    elif len(refs) == len(graph[2]): refs = refs * 2
  roots = []
  for t in refs:
    if not isinstance(t, Tensor): raise TypeError("reference outputs must be Tensors")
    roots.append(t.uop)
  return _task(graph, tuple(roots), cards, layer)


def check_equiv_lean(impl, ref, *args, grid=P150, proof=None, timeout=60., **kwargs):
  """Prove equality under ideal scalar laws; use bh.verify.check to include safety."""
  return _obligation(_target(impl, args, grid, kwargs), ref).check(proof, timeout=timeout)


def check_queue_equiv_lean(q, ref, *, proof=None, timeout=60.):
  """Compare every returned tensor in return order, including mutated external state."""
  return _obligation(q, ref).check(proof, timeout=timeout)


def check_layers_equiv_lean(impl, ref, *args, state_slot=0, grid=P150, timeout=60., proof=None, **kwargs):
  """Prove equality for any list of weights by induction over a shape-preserving kernel."""
  return _obligation(_target(impl, args, grid, kwargs), ref, layer=state_slot).check(proof, timeout=timeout)


def check_2card_equiv_lean(impl, ref, *args, grid=P150, timeout=60., proof=None, **kwargs):
  """Check both cards against shared or per-card references, with arguments ordered by card."""
  return _obligation(_target(impl, args, grid, kwargs), ref, cards=2).check(proof, timeout=timeout)
