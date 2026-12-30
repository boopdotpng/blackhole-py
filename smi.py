#!/usr/bin/env python3
"""Monitor or reset Linux Blackhole cards using tt-kmd. Press q to exit the live view."""
import argparse, csv, glob, os, re, select, shutil, signal, sys, termios, time, tty
from collections import deque
from contextlib import closing
from tinybh.runtime.abi import ETH_X
from tinybh.runtime.card import (ARC, ARC_BOOT_STATUS, BOOT_RESULTS, LOCK_CTL, SET_POWER_STATE,
                                 TAG_ENABLED_ETH, TAG_ETH_LIVE_STATUS, TAG_HEARTBEAT, Card, FileIOInterface,
                                 SYSFS_ROOT as SYS, read_sysfs, until)
from tinybh.runtime.grid import MAX_ROWS

RESET_DEVICE, NOC_READ = 6, 18
RESET_PCIE_LINK, RESET_ASIC, RESET_ASIC_DMC, RESET_POST = 1, 4, 5, 6

class _AttachedCard(Card):
  def __init__(self, node: int, *, allow_reset: bool = False):
    self.node, self.allow_reset = node, allow_reset
    self.fd = FileIOInterface(f"/dev/tenstorrent/{node}", (os.O_RDWR if allow_reset else os.O_RDONLY) | os.O_CLOEXEC | os.O_APPEND | os.O_NONBLOCK)
  def ioctl(self, nr: int, fmt: str, *args: int) -> tuple[int, ...]:
    if nr != NOC_READ and not (nr == LOCK_CTL and args[1] == 2):
      if not self.allow_reset or nr not in (RESET_DEVICE, SET_POWER_STATE): raise PermissionError("read-only card attachment")
    return super().ioctl(nr, fmt, *args)
  def in_use(self) -> bool: return bool(self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 2, 20, 0)[-1] & 2)
  def reset_device(self, flag: int) -> bool: return self.ioctl(RESET_DEVICE, "IIII", 8, flag, 0, 0)[-1] == 0
  def read32(self, core: tuple[int, ...], addr: int) -> int:
    x, y = core
    if 1 <= x <= 16 and 2 <= y < 2 + MAX_ROWS: raise PermissionError("worker reads require a powered Card")
    return self.ioctl(NOC_READ, "IIHHBB2xQQ", 32, 0, *core, 0, 4, addr, 0)[-1]
  def close(self) -> None: self.fd.close()

TAGS = dict(vcore_mv=6, core_w=7, asic_raw=11, aiclk=14, l2cpuclk=17, eth_live=TAG_ETH_LIVE_STATUS, hb=TAG_HEARTBEAT,
            eth_on=TAG_ENABLED_ETH, fan_rpm=41, gddr_ue=50, gddr_c=51, board_limit_w=53, board_w=54, throttle_c=56,
            trips=60, aiclk_max=63, arb_min=65, arb_max=66, ppm_info=69)
ARB_MAX = ["fmax", "TDP", "fast TDC", "TDC", "thermal", "board power", "voltage", "GDDR thermal", "avg power", "peak power", "host fmax"]
PCIE_GEN = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}
P150_QSFP = {11: 1, 9: 1, 8: 2, 10: 2, 7: 3, 5: 3, 4: 4, 6: 4}
CSV = ["time", "card", "state", "board_w", "core_w", "asic_c", "gddr_c", "fan_rpm", "aiclk", "vcore_mv",
       "pcie_gen", "pcie_width", "pcie_max_gen", "pcie_max_width", "throttle", "gddr_ue", "trips", "eth_links", "ppm_info"]
E, RST, BOLD = "\x1b[", "\x1b[0m", "\x1b[1m"
DIM, ACC, OK, WARN, BAD = (f"\x1b[38;5;{n}m" for n in (244, 81, 78, 221, 203))
SPARK, EIGHTHS, ANSI = "▁▂▃▄▅▆▇█", " ▏▎▍▌▋▊▉", re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

def rd(path): return read_sysfs(path, None)
def bdf(idx): return os.path.basename(os.path.realpath(f"{SYS}/tenstorrent!{idx}/device"))
def cards(): return sorted(int(p.rsplit("!", 1)[1]) for p in glob.glob(f"{SYS}/tenstorrent!*"))
def ports(mask): return ",".join(str(i) for i in range(16) if mask >> i & 1) or "none"
def wait_for(what, cond, timeout, step=0.05): return until(what, cond, timeout, step=step)

def telemetry(card):
  values = {k: card.telemetry(tag) if tag in card.telemetry_table else None for k, tag in TAGS.items()}
  if 0xffffffff in (values["aiclk"], values["board_w"], values["ppm_info"]): raise OSError("invalid ARC telemetry (0xffffffff)")
  return values

def clock_limit(s):
  if (info := s["ppm_info"]) is not None:
    reason, arb = info >> 16, info & 0xffff
    if reason != 1: return {0: "", 2: "floor", 3: "sweep", 4: "forced"}.get(reason, f"reason #{reason}")
  else:
    if (ceiling := s["arb_max"]) is None or not s["aiclk_max"]: return None
    if s["state"] != "awake" or (ceiling & 0xffff) >= s["aiclk_max"]: return ""
    arb = ceiling >> 16
  return ARB_MAX[arb] if arb < len(ARB_MAX) else f"#{arb}"

def eth(card, on, live):
  out = {}
  for ch, x in enumerate(ETH_X):
    if not on & (1 << ch): continue
    def r(off, x=x): return card.read32((x, 1), BOOT_RESULTS + off)
    st, peer = r(4), None
    if st == 1 and live & (1 << ch) and r(516) == 1:
      w = r(992)
      peer = (r(1012) << 32 | r(1016), w >> 16 & 0xFF, w >> 24)
    out[ch] = (st, r(960) >> 24, r(12) if peer else 0, peer)
  return out

def pcie(idx):
  def link(kind):
    try:
      dev = f"{SYS}/tenstorrent!{idx}/device/{kind}_link"
      return PCIE_GEN.get(float(rd(f"{dev}_speed").split()[0])), int(rd(f"{dev}_width"))
    except (AttributeError, TypeError, ValueError): return None, None
  return link("current"), link("max")

class Mon:
  def __init__(self, idx):
    self.idx, self.card, self.err, self.retry_at, self.prev_hb = idx, None, None, 0.0, None
    self.hist, self.eth, self.eth_live, self.eth_at = deque(maxlen=120), {}, None, 0.0

  def sample(self):
    t, ((gen, width), (max_gen, max_width)) = time.monotonic(), pcie(self.idx)
    s = dict(card=self.idx, pcie_gen=gen, pcie_width=width, pcie_max_gen=max_gen, pcie_max_width=max_width)
    if self.card is None and t >= self.retry_at:
      self.type, self.bdf = rd(f"{SYS}/tenstorrent!{self.idx}/tt_card_type") or "?", bdf(self.idx)
      try: self.card, self.err = _AttachedCard(self.idx), None
      except OSError as e: self.err, self.retry_at = str(e), t + 5
    if self.card is not None:
      try:
        values = telemetry(self.card)
        k = (values["eth_on"] or 0, (values["eth_live"] or 0) >> 16)
        if k != self.eth_live or t >= self.eth_at: self.eth, self.eth_live, self.eth_at = eth(self.card, *k), k, t + 10
        s.update(values)
      except OSError as e:
        self.close()
        self.hist.clear()
        self.err, self.retry_at, self.eth, self.eth_live, self.prev_hb = e.strerror or str(e), t + 2, {}, None, None
    s["eth_links"] = " ".join(f"{ch}>{p[0]}:{p[1]}" for ch, p in self.links())
    if self.card is None: return s
    a, request = s.pop("asic_raw"), (s["arb_min"] or 0) & 0xffff
    s["asic_c"] = None if a is None else round((a - (1 << 32) if a & 0x80000000 else a) / 65536, 1)
    awake = (s["aiclk"] or 0) > request or (request > 0 and request == s["aiclk_max"])
    s["state"] = "awake" if awake else "boot" if s["l2cpuclk"] else "idle"
    s["alive"] = None if self.prev_hb is None or s["hb"] is None else s["hb"] != self.prev_hb
    self.prev_hb, s["throttle"] = s["hb"], clock_limit(s)
    if s["board_w"] is not None: self.hist.append(s["board_w"])
    return s

  def links(self):
    ids = {int(rd(f"{SYS}/tenstorrent!{i}/tt_asic_id") or "0", 16): i for i in cards()}
    def peer(asic, ch, lg):
      i = ids.get(asic)
      p150 = i is not None and (rd(f"{SYS}/tenstorrent!{i}/tt_card_type") or "").startswith("p150")
      return (f"{asic:x}" if i is None else i, ch, P150_QSFP.get(lg) if p150 else None)
    return [(ch, peer(*e[3])) for ch, e in sorted(self.eth.items()) if e[3]]

  def close(self):
    if self.card is not None:
      self.card.close()
      self.card = None

def heat(frac): return OK if frac < 0.6 else WARN if frac < 0.85 else BAD

def bar(v, vmax, width):
  if v is None or not vmax: return DIM + "·" * width + RST
  cells = max(0.0, min(1.0, v / vmax)) * width
  s = "█" * int(cells) + (EIGHTHS[part] if int(cells) < width and (part := int((cells - int(cells)) * 8)) else "")
  return heat(v / vmax) + s + RST + DIM + "·" * (width - len(s)) + RST

def spark(vals, width):
  if not (vals := list(vals)[-width:]): return ""
  lo, hi = min(vals), max(vals)
  if hi - lo < 10: lo, hi = (hi + lo) / 2 - 5, (hi + lo) / 2 + 5
  return ACC + "".join(SPARK[max(0, min(7, int((v - lo) / (hi - lo) * 8)))] for v in vals) + RST

def temp(v, limit): return "—" if v is None else (heat(v / limit) if limit and v / limit >= 0.6 else "") + f"{v:.0f}°C" + RST

def render_eth(m):
  def glyph(ch): return (OK + "●" if (st := m.eth[ch][0] if ch in m.eth else None) == 1 else DIM + {None: "×", 2: "○"}.get(st, "·")) + RST
  q = {ch: P150_QSFP.get(e[1]) for ch, e in m.eth.items()} if m.type.startswith("p150") else {}
  pstr = ("  ".join(f"{i} " + "".join(glyph(ch) for ch in sorted(c for c in q if q[c] == i)) for i in range(1, 5))
          if q else "".join(glyph(ch) for ch in range(14)))
  groups = {}
  for ch, (card, rch, rq) in m.links(): groups.setdefault((q.get(ch), card, rq), []).append((ch, rch))
  links = [f"{f'qsfp{lq} ' if lq else ''}⇄ {BOLD}{'card ' if isinstance(card, int) else 'asic '}{card}{RST}{f' qsfp{rq}' if rq else ''}  "
           f"{DIM}{len(chs)}×{'/'.join(map(str, sorted({m.eth[ch][2] for ch, _ in chs})))}G  {' '.join(f'ch{a}↔{b}' for a, b in chs)}{RST}"
           for (lq, card, rq), chs in groups.items()]
  return f"     {DIM}eth {'qsfp' if q else 'ch'}{RST} {pstr}   " + ("   ".join(links) or DIM + "no links" + RST)

def render_card(m, s, width):
  dot = {None: DIM + "○", True: OK + "●", False: BAD + "●"}[s.get("alive")] + RST
  link = f"gen{s['pcie_gen']} x{s['pcie_width']}" if s["pcie_gen"] else "pcie ?"
  if (s["pcie_gen"], s["pcie_width"]) != (s["pcie_max_gen"], s["pcie_max_width"]):
    link = f"{WARN}{link}{RST}{DIM} of gen{s['pcie_max_gen']} x{s['pcie_max_width']}{RST}"
  state = {"idle": DIM + "idle", "awake": OK + "awake", "boot": WARN + "boot"}.get(s.get("state"), DIM + "—") + RST
  head = f" {dot} {BOLD}{m.idx}{RST} {DIM}{m.type} {m.bdf}{RST}  {link}  {state}"
  if s.get("board_w") is None: return [head, f"     {DIM}telemetry unavailable: {m.err or '?'}{RST}", ""]
  limit, bw = s["throttle"], max(12, min(30, width - 70))
  head += f"  {DIM}limit {WARN if limit else DIM}{'?' if limit is None else limit or 'none'}{RST}"
  line1 = (f"     {BOLD}{s['board_w']:3d} W{RST} {DIM}board{RST} {bar(s['board_w'], s['board_limit_w'], bw)} "
           f"{spark(m.hist, max(8, width - bw - 44))}  {DIM}core{RST} {s['core_w']} W")
  line2 = (f"     {DIM}asic{RST} {temp(s['asic_c'], s['throttle_c'])}  {DIM}gddr{RST} {temp(s['gddr_c'], 85)}  "
           f"{DIM}fan{RST} {s['fan_rpm']} rpm  {DIM}aiclk{RST} {s['aiclk']} MHz  {DIM}vcore{RST} {s['vcore_mv']} mV")
  alerts = [msg for cond, msg in ((s["state"] == "boot", "never parked: ./smi.py -r"), (s.get("alive") is False, "heartbeat stalled"),
                                  (s["trips"], f"{s['trips']} thermal trips"), (s["gddr_ue"], f"{s['gddr_ue']} uncorrected GDDR errors")) if cond]
  if alerts: line2 += "   " + WARN + " · ".join(alerts) + RST
  return [head, line1, line2] + ([render_eth(m)] if m.eth else []) + [""]

def render(mons, samples, args, live=True):
  width, hint = max(72, min(shutil.get_terminal_size((100, 30)).columns, 120)), f"  every {args.interval:g}s · q to quit" if live else ""
  out = [f" {BOLD}{ACC}smi{RST}{DIM}{hint}{RST}" + " " * max(1, width - 13 - len(hint)) + DIM + time.strftime("%H:%M:%S") + RST, ""]
  for m, s in zip(mons, samples): out += render_card(m, s, width)
  if len(mons) > 1 and (tot := [s["board_w"] for s in samples if s.get("board_w") is not None]):
    out.append(f" {DIM}total board{RST} {BOLD}{sum(tot)} W{RST}")
  return out

def reset(idxs, sbr=True, dmc=False, force=False):
  def issue(idx, flag):
    with closing(_AttachedCard(idx, allow_reset=True)) as c: return c.reset_device(flag)
  def is_busy(i):
    with closing(_AttachedCard(i)) as c: return c.in_use()
  bdfs, busy = {i: bdf(i) for i in idxs}, [i for i in idxs if is_busy(i)]
  if busy and not force: sys.exit(f"card(s) {busy} in use by another process (tt-metal / blackhole-py); stop it or pass --force")
  t0 = time.monotonic()
  if sbr:
    for i in idxs:
      if not issue(i, RESET_PCIE_LINK): print(f"card {i}: secondary bus reset failed, continuing")
  for i in idxs:
    if not issue(i, RESET_ASIC_DMC if dmc else RESET_ASIC): sys.exit(f"card {i}: {'ASIC+DMC' if dmc else 'ASIC'} reset ioctl failed")
  print(f"reset issued to {', '.join(f'{i} ({bdfs[i]})' for i in idxs)}")
  time.sleep(20 if dmc else max(2, 0.4 * len(idxs)))
  failed = []
  for i, b in bdfs.items():
    try:
      def back():
        m = glob.glob(f"/sys/bus/pci/devices/{b}/tenstorrent/tenstorrent!*")
        return n if m and os.path.exists(f"/dev/tenstorrent/{(n := int(m[0].rsplit('!', 1)[1]))}") else None
      def marker_clear():
        with open(f"/sys/bus/pci/devices/{b}/config", "rb") as f: return True if not os.pread(f.fileno(), 1, 4)[0] & 0x40 else None
      n = wait_for(f"{b} to reappear", back, 30)
      wait_for(f"{b} reset marker to clear", marker_clear, 30)
      if not issue(n, RESET_POST): raise OSError(f"POST_RESET failed for /dev/tenstorrent/{n}")
      with closing(_AttachedCard(n, allow_reset=True)) as c:
        wait_for("ARC boot", lambda: c.read32(ARC, ARC_BOOT_STATUS) & 1 or None, 15)
        def heartbeat():
          try: return c.telemetry(TAG_HEARTBEAT) or None
          except OSError: return None
        wait_for("ARC telemetry", heartbeat, 15)
        t = telemetry(c)
        c.set_power(False)
      print(f"card {i} -> /dev/tenstorrent/{n}: up in {time.monotonic() - t0:.1f}s, board {t['board_w']} W, "
            f"eth link up {ports((t['eth_live'] or 0) >> 16)} (not waited for); idle vote sent")
    except (OSError, RuntimeError) as e:
      print(f"card {i} ({b}): {e}")
      failed.append(i)
  if failed: sys.exit(1)

def watch(mons, args):
  live = sys.stdout.isatty() and not args.csv and args.count != 1
  keys, count = live and sys.stdin.isatty(), args.count if args.count is not None else (0 if live else 1)
  signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
  old_tc, w = termios.tcgetattr(sys.stdin) if keys else None, csv.writer(sys.stdout, lineterminator="\n")
  if args.csv: w.writerow(CSV)
  if live: sys.stdout.write(E + "?1049h" + E + "?25l")
  if keys: tty.setcbreak(sys.stdin)
  try:
    if not live:
      for m in mons: m.sample()
      time.sleep(0.25)
    n, nxt = 0, time.monotonic()
    while True:
      samples = [m.sample() for m in mons]
      if args.csv:
        now = f"{time.time():.3f}"
        for s in samples: w.writerow([now if k == "time" else "" if s.get(k) is None else s[k] for k in CSV])
      elif live: sys.stdout.write(E + "H" + "".join(ln + E + "K\n" for ln in render(mons, samples, args)) + E + "J")
      else: print(ANSI.sub("", "\n".join(render(mons, samples, args, live=False))))
      sys.stdout.flush()
      if count and (n := n + 1) >= count: return
      nxt += args.interval
      while (left := nxt - time.monotonic()) > 0:
        if not keys:
          time.sleep(left)
          break
        if select.select([sys.stdin], [], [], left)[0] and os.read(sys.stdin.fileno(), 64)[:1] in (b"q", b"Q"): return
  except KeyboardInterrupt: pass
  finally:
    if old_tc is not None: termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tc)
    if live:
      sys.stdout.write(E + "?25h" + E + "?1049l")
      sys.stdout.flush()
    for m in mons: m.close()

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  for flags, kw in ((("-n", "--interval"), dict(type=float, default=1.0, help="seconds between samples (default 1)")),
                    (("-d", "--device"), dict(type=int, action="append", help="physical card index (repeatable; default all, ignores TT_DEVICES)")),
                    (("--csv",), dict(action="store_true", help="CSV rows instead of the live view (default: 1 sample)")),
                    (("-c", "--count"), dict(type=int, help="number of samples, 0 = forever (default: live forever, else 1)")),
                    (("-r", "--reset"), dict(action="store_true", help="reset all cards together (cabled cards must reset together)")),
                    (("--dmc",), dict(action="store_true", help="with -r: also reset the board-management MCU (~20 s)")),
                    (("--no-sbr",), dict(action="store_true", help="with -r: skip the PCIe secondary bus reset")),
                    (("--force",), dict(action="store_true", help="with -r: reset even if another process holds the card"))):
    ap.add_argument(*flags, **kw)
  args, all_idx = ap.parse_args(), cards()
  if not all_idx: sys.exit(f"no cards under {SYS} (is tt-kmd loaded?)")
  if args.reset:
    if args.device: ap.error("-r/--reset always resets all cards; cannot combine with -d/--device")
    try: return reset(all_idx, sbr=not args.no_sbr, dmc=args.dmc, force=args.force)
    except OSError as e: sys.exit(f"reset failed: {e}")
  idxs = sorted(set(args.device or all_idx))
  if bad := [i for i in idxs if i not in all_idx]: sys.exit(f"no such card(s): {bad}")
  watch([Mon(i) for i in idxs], args)

if __name__ == "__main__": main()
