"""Run alternating baseline/candidate benchmarks under a single external device lock."""
import argparse, json, os, pathlib, statistics, subprocess, sys, tempfile

def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("baseline", type=pathlib.Path, help="directory with the original five .bin files")
  ap.add_argument("candidate", type=pathlib.Path, nargs="?", default=pathlib.Path(__file__).parent / "build")
  ap.add_argument("--baseline-scripts", type=pathlib.Path, help="use this firmware source directory for the baseline host ABI")
  ap.add_argument("--pairs", type=int, default=7)
  ap.add_argument("--limit", type=float, default=3, help="maximum median slowdown in percent")
  ap.add_argument("--only", choices=("launch", "dram", "noc", "dma", "calls"))
  ap.add_argument("--save", type=pathlib.Path, help="save raw samples for both images")
  args = ap.parse_args()
  if args.pairs < 1 or args.limit < 0: ap.error("expected positive pairs and nonnegative limit")
  samples = [[], []]
  images = [args.baseline.resolve(), args.candidate.resolve()]
  if images[0] == images[1]: ap.error("use separate baseline and candidate directories")
  with tempfile.TemporaryDirectory() as tmp:
    output = pathlib.Path(tmp) / "metrics.json"
    scripts = pathlib.Path(__file__).parent
    name = "bench_calls.py" if args.only == "calls" else "bench.py"
    commands = [[sys.executable, str(root/name), "--json", str(output)] for root in (args.baseline_scripts or scripts, scripts)]
    if args.only and args.only != "calls":
      for cmd in commands: cmd.extend(["--only", args.only])
    for i in range(args.pairs):
      for j in (i % 2, 1 - i % 2):
        subprocess.run(commands[j], env=dict(os.environ, TT_LOCAL_FW=str(images[j])), stdout=subprocess.DEVNULL, check=True)
        values = json.loads(output.read_text())
        if not values or (samples[0] and values.keys() != samples[0][0].keys()):
          raise RuntimeError("benchmark cases changed between runs")
        samples[j].append(values)
  if args.save: args.save.write_text(json.dumps(samples, indent=2) + "\n")
  failed = False
  print(f'{"Metric":42} {"Baseline":>10} {"Candidate":>10} {"Slowdown":>10}')
  for key in samples[0][0]:
    a, b = (statistics.median(run[key] for run in runs) for runs in samples)
    delta = 100 * ((b/a if key.endswith("/us") else a/b) - 1)
    failed |= delta > args.limit
    print(f'{key:42} {a:10.5f} {b:10.5f} {delta:+9.2f}% {"FAIL" if delta > args.limit else ""}')
  return int(failed)

if __name__ == "__main__": sys.exit(main())
