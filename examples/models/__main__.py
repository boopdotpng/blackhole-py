"""Inspect reference UOps without loading weights or opening a device."""
import argparse
import time
from collections import Counter
from tinybh.verify.tg import UOp, lower_spec
from tinygrad import Ops
from examples.models import gdn, llama3
from infserver.models.inkling import spec as inkling
from infserver.models.qwen3_8_27b import spec as qwen

def main():
  models = {"inkling": inkling.reference, "gdn": gdn.reference, "qwen": qwen.reference, "llama3": llama3.reference}
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("model", choices=models)
  parser.add_argument("--dump", type=int, help="print the indexed UOps for a numbered body (0 is the outer graph)")
  args = parser.parse_args()
  start = time.perf_counter()
  outputs = models[args.model]()
  traced = time.perf_counter()
  graph = lower_spec(outputs)
  print(f"Trace {traced-start:.3f}s  Lower {time.perf_counter()-traced:.3f}s")
  print("body  nodes  calls  stages  reductions  output shapes")
  bodies = [graph, *graph.calls.values()]
  for i, body in enumerate(bodies):
    nodes = UOp.sink(*body.outputs).toposort()
    count = Counter(u.op for u in nodes)
    print(f"{i:4} {len(nodes)-1:6} {count[Ops.CALL]:6} {len(body.stages):7} {count[Ops.REDUCE]:11}  {body.shapes}")
  if args.dump is not None:
    if not 0 <= args.dump < len(bodies): parser.error("invalid body number")
    print(UOp.sink(*bodies[args.dump].outputs))

if __name__ == "__main__": main()
