"""Inspect raw symbolic reference UOps without loading weights or opening a device."""
import argparse
import time
from collections import Counter
from tinygrad import Ops, UOp
from examples.models import gdn, llama3
from infserver.models.inkling import spec as inkling
from infserver.models.qwen3_8_27b import spec as qwen


def main():
  models = {"inkling": inkling.reference, "gdn": gdn.reference, "qwen": qwen.reference, "llama3": llama3.reference}
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("model", choices=models)
  parser.add_argument("--dump", action="store_true", help="print the raw traced UOps")
  args = parser.parse_args()
  start = time.perf_counter()
  outputs = models[args.model]()
  traced = time.perf_counter()
  outs = outputs if isinstance(outputs, tuple) else (outputs,)
  sink = UOp.sink(*(t.uop for t in outs))
  nodes = sink.toposort()
  counts = Counter(u.op for u in nodes)
  print(f"Trace {traced-start:.3f}s  nodes={len(nodes)-1}  calls={counts[Ops.CALL]}  reduces={counts[Ops.REDUCE]}  shapes={tuple(t.shape for t in outs)}")
  if args.dump: print(sink)


if __name__ == "__main__": main()
