"""CLI entrypoint for Inkling 2 Mini:
  Generate:  python3 -m infserver.models.inkling --prompt "The capital of France is" --tokens 24 [--tp 2]
  Sample:    python3 -m infserver.models.inkling --prompt "Once upon a time" --tokens 64 --temperature 0.8 --top-p 0.95 --min-p 0.05
  Golden:    python3 -m infserver.models.inkling --golden [--tp 2]
  Offline:   python3 -m infserver.models.inkling --check [--tp 2] [--bfp8]
"""
from __future__ import annotations
import argparse
import time
import numpy as np
from infserver.models.inkling.model import Inkling2Mini, check_golden, load_tokenizer


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--check", action="store_true", help="emit-lower all v4 kernels (100%% offline)")
  ap.add_argument("--golden", action="store_true", help="check layers 0, 1, 5 and pass 1 of 6 against golden activations")
  ap.add_argument("--tp", type=int, default=1, choices=(1, 2), help="tensor parallelism (1 or 2 P150 cards)")
  ap.add_argument("--bfp8", action="store_true", help="quantize BF16 QKV and unembed weights to BFP8 on-device")
  ap.add_argument("--prompt", default="The capital of France is")
  ap.add_argument("--tokens", type=int, help="to generate (default 24), or golden steps (default 31)")
  ap.add_argument("--max-ctx", type=int, default=1024)
  ap.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (0 = greedy)")
  ap.add_argument("--top-k", type=int, default=0, help="top-k filter (0 = disabled)")
  ap.add_argument("--top-p", type=float, default=1.0, help="top-p nucleus filter (1.0 = disabled)")
  ap.add_argument("--min-p", type=float, default=0.0, help="min-p filter relative to top prob (0 = disabled)")
  ap.add_argument("--repetition-penalty", type=float, default=1.0, help="repetition penalty (>1 penalizes repeats)")
  ap.add_argument("--seed", type=int, default=None, help="RNG seed for reproducible sampling")
  args = ap.parse_args()

  if args.check:
    t0 = time.perf_counter()
    body_g, head_g, m_off = Inkling2Mini.trace_offline(max_ctx=args.max_ctx, tp=args.tp, bfp8_dense=args.bfp8)
    all_l = body_g.launches + head_g.launches
    uniq = {p.binary.pid: (name, p) for name, p in all_l}
    peak = max((p.binary.l1_end for _, p in uniq.values()), default=0)
    max_img = max((len(p.binary.image) for _, p in uniq.values()), default=0)
    assert peak <= m_off.l1_floor, f"L1 overflow: peak scratch {peak:#x} > persistent floor {m_off.l1_floor:#x}"
    print(
      f"Offline emit OK (tp={args.tp}, bfp8={args.bfp8}) in {time.perf_counter() - t0:.2f}s: "
      f"{len(all_l)} launches, {len(uniq)} unique kernels, max binary {max_img} B, "
      f"peak L1 {peak:#x} <= floor {m_off.l1_floor:#x}",
      flush=True,
    )
    return

  if args.golden:
    model = Inkling2Mini(max_ctx=128, layers=[0, 1, 5, 6], head=False, tp=args.tp, bfp8_dense=args.bfp8)
    for layer, p in ((0, 0), (1, 0), (5, 0), (6, 1)):
      check_golden(model, layer, p, args.tokens or 31)
    print(f"\nALL GOLDEN LAYERS PASSED (tp={args.tp}, bfp8={args.bfp8})")
    return

  kind, enc = load_tokenizer()
  encode = (lambda s: enc.encode(s, add_special_tokens=False).ids) if kind == "hf" else (lambda s: enc.encode(s, allowed_special="all"))
  decode = (lambda ids: enc.decode(ids, skip_special_tokens=False)) if kind == "hf" else enc.decode
  model = Inkling2Mini(max_ctx=args.max_ctx, tp=args.tp, bfp8_dense=args.bfp8)
  prompt, out, times = encode(args.prompt), [], [time.perf_counter()]
  print(args.prompt, end="", flush=True)
  for tok in model.generate(
    prompt,
    args.tokens or 24,
    temperature=args.temperature,
    top_k=args.top_k,
    top_p=args.top_p,
    min_p=args.min_p,
    repetition_penalty=args.repetition_penalty,
    seed=args.seed,
  ):
    if tok == model.cfg.get("eos_token_id", 200006):
      break
    out.append(tok)
    times.append(time.perf_counter())
    print(decode([tok]), end="", flush=True)
  if len(times) > 4:
    print(f"\n\n{len(out)} tokens, {(ms := np.median(np.diff(times)[2:]) * 1e3):.2f} ms each ({1e3 / ms:.1f} tok/s)")


if __name__ == "__main__":
  main()
