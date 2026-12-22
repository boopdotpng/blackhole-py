import contextlib, gc
from typing import Generator
from tinybh.runtime.device import Buffer
from tinybh.helpers import Context, cpu_events, unwrap
from tinybh.ir.ops import RewriteTrace, _name_cnt, active_group, active_rewrites, tracked_ctxs, tracked_keys, uop_fields
from tinybh.viz.serve import VizData, get_full_rewrite, load_rewrites

class VizTrace:
  def __init__(self): self._data:VizData|None = None
  @property
  def data(self) -> VizData: return unwrap(self._data)
  def set_data(self) -> None:
    data = VizData(RewriteTrace(tracked_keys.copy(), tracked_ctxs.copy(), uop_fields.copy()))
    load_rewrites(data)
    self._data = data
  def list_items(self) -> list[dict]: return self.data.ctxs
  def get_details(self, rewrite_idx:int, step:int) -> Generator[dict, None, None]:
    return get_full_rewrite(self.data, self.data.trace.rewrites[rewrite_idx][step])

@contextlib.contextmanager
def save_viz():
  for lst in [tracked_keys, tracked_ctxs, active_rewrites, active_group, _name_cnt]: lst.clear()
  gc.collect()
  Buffer.profile_events.clear()
  cpu_events.clear()
  viz = VizTrace()
  with Context(VIZ=-1, TRACK_MATCH_STATS=2, PROFILE=1, PARALLEL=0):
    yield viz
  viz.set_data()
