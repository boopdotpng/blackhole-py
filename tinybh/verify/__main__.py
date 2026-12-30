"""Emit or check a Lean workspace for a trusted Python task factory."""
import argparse
import importlib
from pathlib import Path
from tinybh.verify.proof import ProofTask


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument('action', choices=('emit', 'check'))
  ap.add_argument('factory', help='module:function returning bh.verify.obligation(...)')
  ap.add_argument('path', type=Path, help='workspace directory for emit, proof file for check')
  ap.add_argument('--timeout', type=float, default=60.)
  args = ap.parse_args()
  module, sep, name = args.factory.partition(':')
  if not sep: ap.error('expected module:function')
  task = getattr(importlib.import_module(module), name)()
  if not isinstance(task, ProofTask): ap.error('factory must return bh.verify.obligation(...)')
  if args.action == 'emit':
    print('Edit:', task.emit(args.path))
  else:
    task.check(args.path, timeout=args.timeout)
    print('Verified:', args.factory)


if __name__ == '__main__': main()
