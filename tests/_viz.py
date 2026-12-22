import contextlib, gc
from typing import Iterator
from tinybh.helpers import Context, cpu_events
from tinybh.ir.ops import RewriteTrace, traced_kernels, uop_fields
from tinybh.runtime.device import Buffer
from tinybh.viz.serve import VizData, load

@contextlib.contextmanager
def save_viz() -> Iterator[list[VizData]]:
  """What VIZ records in the block, in the list once it's over"""
  traced_kernels.clear()
  gc.collect()
  Buffer.profile_events.clear()
  cpu_events.clear()
  out:list[VizData] = []
  with Context(VIZ=-1, TRACK_MATCH_STATS=2, PARALLEL=0): yield out
  out.append(load(RewriteTrace(traced_kernels.copy(), uop_fields.copy()), []))
