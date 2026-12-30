"""Bind queue buffers to storage versions before generating any Lean declarations."""
from tinygrad.dtype import AddrSpace, dtypes
from tinybh.compiler.ir import KernelProgram
from tinybh.runtime.buffer import Buffer, ROW_MAJOR


def _key(b: Buffer) -> int:
  """Whole allocations only. A slice must never become an independent input."""
  if b.space == AddrSpace.LOCAL and b.core_mask not in (None, 1): raise NotImplementedError("multi-worker L1 queue buffer")
  if b.mem is None: return id(b._offline_root or b)
  b.mem.check()
  root = b.mem.root
  if b.mem.addr != root.addr or b.nbytes != root.nbytes: raise NotImplementedError("partial queue storage alias")
  return id(root)


def _flat_order(b: Buffer):
  # For a tiled matrix the physical order within each slab of face-height rows
  # is (column tile, row, column). One-row or one-column-tile slabs are dense.
  if b.layout is ROW_MAJOR: return None
  assert b.face is not None
  rows, cols = b.face
  return None if rows == 1 or b.shape[-1] == cols else (rows, b.shape[-1])


def _check_view(src: Buffer, dst: Buffer):
  if src.key == dst.key: return
  if (src.dtype != dst.dtype or src.layout != dst.layout or src.space != dst.space or src.core_mask != dst.core_mask
      or src.valid or dst.valid or src.numel != dst.numel or _flat_order(src) != _flat_order(dst)
      or (src.dtype in dtypes.bfps and src.block != dst.block)):
    raise NotImplementedError("queue view changes dtype, layout or physical element order")


def _graph(q):
  """Return explicit inputs, SSA launches, and final versions in capture return order.

  A source carries its producer's shape, even when consumed through a reshape.
  An output carries its returned shape. The Lean bridge maps through flat indices.
  """
  inputs, nodes = list(getattr(q, "_inputs", ())), []
  values: dict[int, tuple[int | str, Buffer]] = {_key(b): (i, b) for i, b in enumerate(inputs)}
  if len(values) != len(inputs): raise NotImplementedError("aliased queue inputs")
  external, mutated = set(values), set()

  def lookup(b):
    if not isinstance(b, Buffer) or (key := _key(b)) not in values:
      raise ValueError("unbound queue buffer: pass every external input explicitly to capture")
    sid, producer = values[key]
    _check_view(producer, b)
    return sid, producer.shape

  for op in q.ops:
    if op.kind != "exec": raise NotImplementedError(f"unmodeled queue effect {op.kind}")
    raw = op.payload[0]
    p = raw if isinstance(raw, KernelProgram) else q._kernels.get(raw.pid)
    if p is None: raise ValueError("missing captured kernel")
    if p.params: raise NotImplementedError("queue launch parameter bindings")
    if p.streams is None: p = (p.trace or p).lower("streams")
    reads, writes = op.buf_reads, op.buf_writes
    if len(reads) != len(p.inputs) or len(writes) != len(p.outputs): raise ValueError("missing queue wiring")
    for b, m in zip((*reads, *writes), (*p.inputs, *p.outputs), strict=True):
      if b.space == AddrSpace.LOCAL and p.cores != 1: raise NotImplementedError("multi-worker L1 queue buffer")
      if b.replace(core_mask=None, mem=None).key != m.buffer().key: raise ValueError("queue buffer layout mismatch")

    # Snapshot all reads *before* publishing any updated output.
    sources, dests = [lookup(b) for b in reads], []
    updates, keys = dict(p.updates), [_key(b) for b in reads]
    if len({_key(b) for b in writes}) != len(writes): raise NotImplementedError("aliased simultaneous queue writes")
    for i, b in enumerate(writes):
      key = _key(b)
      if i in updates:
        if keys[updates[i]] != key or keys.count(key) != 1: raise NotImplementedError("ambiguous queue update alias")
        if key in external: mutated.add(key)
      elif key in values: raise NotImplementedError("undeclared aliased queue write")
      name = f"k{len(nodes)}o{i}"
      values[key] = (name, b)
      dests.append((name, b.shape))
    nodes.append((p, sources, dests))
  if not nodes: raise ValueError("empty queue")
  result = getattr(q, "_result", None)
  if result is None: raise ValueError("verification requires explicit captured queue results")
  results = []
  for b in result if isinstance(result, tuple) else (result,):
    results.append((lookup(b)[0], b.shape))
    mutated.discard(_key(b))
  if mutated: raise ValueError("return every mutated queue input to prove the state transition")
  return inputs, nodes, results
