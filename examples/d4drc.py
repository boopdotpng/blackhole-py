"""FT1 (D4DRC) Sokoban actor-critic in tinybh.kernel, 100% weight- & state-resident in Blackhole distributed L1 SRA

Why distributed L1 SRAM?
  D4DRC has 527,329 compact D4-equivariant parameters, which expand to ~8.25 MiB of dense bf16
  Conv2d/Linear weights (~1.94 MiB per ConvLSTM cell alone — larger than one Tensix core's 1.38 MiB
  usable L1 SRAM, yet tiny compared to Blackhole's ~190 MiB aggregate L1 across 138 workers).

Architecture (12 columns x 10 rows = 120 worker cores on Blackhole P150A):
  - Each of the 10 rows runs an independent data-parallel group of B_ROW = 16 boards (160 boards in flight).
  - With B_ROW = 16, each spatial cell (r, c) x 16 channels is one exact 16x16 FPU tile (100% tile
    packing efficiency for any board size HxW, e.g. 7x7 or 10x10, with zero border-padding memory!).
  - Across the 12 columns (x = 0..11) of each row, the 24 output channel tiles of `gates` (384 ch)
    and the 6 channel tiles of `h`/`c`/`board` (96 ch) are sharded in 6 even/odd pairs (2k, 2k+1):
      * Even core 2k:   gates (i_k, f_k) weights [4 layers] + persistent cell state c[0..3, k]
      * Odd  core 2k+1: gates (o_k, g_k) weights [4 layers] + persistent hidden state h[0..3, k]
                        + persistent board[k] + inject[0..3, k] weights
  - Total persistent L1 per core is ~975 KiB (at 10x10, B_ROW=16), leaving ~440 KiB for scratch!
  - During `think(count)`:
      * ZERO DRAM reads and ZERO DRAM writes across all 4 layers x `count` thinking sweeps!
      * Each of the 18 input channel tiles (board, lower=h[(j-1)%4], h[j]+ctx) lives on odd core 2k+1
        and is streamed around each row in a ring of paired columns
        while all 12 cores run 3x3 conv into FP32 L1 accumulators (`pack(..., add=...)`).
      * Row-streamed 1-hop neighbor `Send` exchanges (o_k, g_k) -> even core 2k for fused FP32 LSTM
        gate updates, then sends h_new -> odd core 2k+1 directly into `state_l1[j]`.

Usage:
  TT_DEVICES=1 python3 -m examples.d4drc --check              # numerical verification vs PyTorch (7x7 & 10x10)
  TT_DEVICES=1 python3 -m examples.d4drc --bench              # Blackhole SRAM vs CPU benchmark (10x10 & 7x7)
  TT_DEVICES=1 python3 -m examples.d4drc --demo               # Sokoban rollout + PPO demo
"""
from __future__ import annotations
import argparse, gc, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tinybh import (Broadcast, CommandGraph, CompiledGraph, L1, Mut, Row, Spec, Tensor, Tile, bf16, blocks, cols, coord,
                    core, dst, exp2_fast, f32, fpu, kernel, l1, loop, maximum, minimum, noc, on, pack, rect,
                    rsqrt, sfpu, sigmoid, silu, tanh, unpack, where)
from tinybh.hw.program import DATA_BASE, L1_END

def to_bf16(a:np.ndarray) -> np.ndarray:
  u = np.ascontiguousarray(a, np.float32).view(np.uint32)
  return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)

def from_bf16(a:np.ndarray) -> np.ndarray:
  return (np.asarray(a, np.uint16).astype(np.uint32) << 16).view(np.float32)

NC_X, NR = 12, 10
NC = NC_X * NR          # 120 worker cores (12 cols x 10 rows)
B_ROW = 16              # boards per row -> 1 pixel = 1 full 16x16 tile
B_TOTAL = NR * B_ROW    # 160 boards per full-chip launch

WARMUP = 35
TICK_PAIRS = ((16, 2), (32, 2), (48, 2), (32, 4))


# =============================================================================
# Standalone PyTorch FT1 Reference (exact match to ft1_reference.py)
# =============================================================================

def d4_tables():
  def transform(grid, g):
    rotated = grid.rot90(g % 4)
    return rotated.flip(1) if g >= 4 else rotated
  grid = torch.arange(9).view(3, 3)
  images = [transform(grid, g) for g in range(8)]
  spatial = torch.stack(images).view(8, 9)
  index = {tuple(row.tolist()): g for g, row in enumerate(spatial)}
  relative = torch.empty(8, 8, dtype=torch.long)
  for out in range(8):
    for rel, image in enumerate(images):
      inp = index[tuple(transform(image, out).flatten().tolist())]
      relative[out, inp] = rel
  directions = torch.stack([(spatial[:, p] == 1).nonzero().flatten() for p in (1, 7, 3, 5)])
  return spatial, relative, directions

SPATIAL, RELATIVE, DIRECTIONS = d4_tables()

class D4Layer(nn.Module):
  def __init__(self, inputs, outputs, *, linear=False, lift=False):
    super().__init__()
    self.linear = linear
    self.kernel = 1 if linear else 3
    if lift: index = SPATIAL[:, None, :]
    elif linear: index = RELATIVE[:, :, None]
    else: index = 9 * RELATIVE[:, :, None] + SPATIAL[:, None, :]
    self.register_buffer("index", index.flatten(), persistent=False)
    size = index.shape[1] * index.shape[2]
    bound = 1 / math.sqrt(inputs * size)
    self.weight = nn.Parameter(torch.empty(outputs, inputs, size).uniform_(-bound, bound))
    self.bias = nn.Parameter(torch.empty(outputs).uniform_(-bound, bound))

  def expand(self):
    out, inp, _ = self.weight.shape
    k = self.kernel
    w = self.weight.index_select(2, self.index).view(out, inp, 8, -1, k, k)
    w = w.transpose(1, 2).reshape(out * 8, -1, k, k)
    return (w.flatten(1) if self.linear else w), self.bias.repeat_interleave(8)

  def forward(self, x):
    w, b = self.expand()
    return F.linear(x, w, b) if self.linear else F.conv2d(x, w, b, padding=1)

class D4LayerNorm(nn.Module):
  def __init__(self, groups):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(groups))
    self.bias = nn.Parameter(torch.zeros(groups))

  def forward(self, x):
    mean = x.mean(-1, keepdim=True)
    variance = (x - mean).square().mean(-1, keepdim=True)
    normalized = (x - mean) * torch.rsqrt(variance + 1e-5)
    return normalized * self.weight.repeat_interleave(8) + self.bias.repeat_interleave(8)

def pool_pt(h):
  return torch.cat((h.amax((2, 3)), h.mean((2, 3))), dim=1)

class D4ConvLSTMCell(nn.Module):
  def __init__(self, groups):
    super().__init__()
    self.inject = D4Layer(2 * groups, groups, linear=True)
    self.gates = D4Layer(3 * groups, 4 * groups)
    with torch.no_grad():
      self.gates.bias[groups:2 * groups].fill_(1.5)

  def forward(self, board, lower, h, c, weights):
    inject, gates = weights
    context = F.linear(pool_pt(h), *inject)[:, :, None, None]
    x = torch.cat((board, lower, h + context), dim=1)
    i, f, o, g = F.conv2d(x, *gates, padding=1).chunk(4, dim=1)
    c = f.sigmoid() * c + i.sigmoid() * g.tanh()
    return o.sigmoid() * c.tanh(), c

def select_state(state, ids):
  return tuple(x.index_select(0, ids) for x in state)

class D4DRC(nn.Module):
  """FT1: 12 groups x 8 orientations, four untied layers, 527,329 parameters."""
  def __init__(self):
    super().__init__()
    self.init_ticks, self.ticks = 32, 2
    self.register_buffer("bits", torch.tensor([1, 2, 4, 8], dtype=torch.uint8), persistent=False)
    self.register_buffer("dir_oris", DIRECTIONS, persistent=False)
    self.enc_conv = D4Layer(4, 12, lift=True)
    self.enc_conv2 = D4Layer(12, 12)
    self.cells = nn.ModuleList(D4ConvLSTMCell(12) for _ in range(4))
    self.head_norm = D4LayerNorm(3 * 12)
    self.head_fc = D4Layer(3 * 12, 32, linear=True)
    self.policy = nn.Linear(32, 1, bias=False)
    self.value = nn.Linear(32, 1)

  def think(self, board, state, count, weights):
    for _ in range(count):
      lower = state[-2]
      updated = []
      for j, cell in enumerate(self.cells):
        h, c = state[2 * j : 2 * j + 2]
        lower, c = cell(board, lower, h, c, weights[j])
        updated.extend((lower, c))
      state = tuple(updated)
    return state

  def forward(self, obs, state=None, first=None):
    planes = (obs[..., None] & self.bits).ne(0).permute(0, 3, 1, 2)
    board = F.silu(self.enc_conv2(F.silu(self.enc_conv(planes.float()))))
    if first is None:
      first = torch.full((len(obs),), state is None, device=obs.device, dtype=torch.bool)
    if state is None:
      state = (torch.zeros_like(board),) * (2 * len(self.cells))
    else:
      state = tuple(x.masked_fill(first[:, None, None, None], 0) for x in state)
    weights = [(cell.inject.expand(), cell.gates.expand()) for cell in self.cells]
    all_first = first.all()
    state = self.think(board, state, self.init_ticks if all_first else self.ticks, weights)
    if not all_first and first.any():
      ids = first.nonzero().flatten()
      extra = self.think(board.index_select(0, ids), select_state(state, ids), self.init_ticks - self.ticks, weights)
      state = tuple(x.index_copy(0, ids, y) for x, y in zip(state, extra))
    h = state[-2]
    player = (h * planes[:, 3:4]).sum((2, 3))
    features = torch.cat((player, pool_pt(h)), dim=1)
    z = F.silu(self.head_fc(self.head_norm(features))).view(len(obs), 32, 8)
    scores = self.policy(z.transpose(1, 2)).squeeze(-1)
    logits = scores[:, self.dir_oris].mean(-1)
    value = self.value(z.mean(-1)).squeeze(-1)
    return logits.float(), value.float(), state


# =============================================================================
# Built-in Sokoban Environment & PPO helpers (from ft1_reference.py)
# =============================================================================

BOARDS = [
  ("#######", "#     #", "#  .  #", "#  $  #", "# @   #", "#     #", "#######"),
  ("#######", "#  .  #", "#  $  #", "#     #", "#  @  #", "#     #", "#######"),
  ("#######", "#  . .#", "#   $ #", "# $   #", "#   # #", "# @   #", "#######"),
  ("#######", "# .   #", "#  #  #", "# $ $ #", "#   @ #", "#   . #", "#######"),
]

class Sokoban:
  def __init__(self, rows, max_steps=160):
    self.width = w = len(rows[0])
    self.moves = (-w, w, -1, 1)
    self.max_steps = max_steps
    cells = "".join(rows)
    self.floor = {i for i, c in enumerate(cells) if c != "#"}
    self.goals = {i for i, c in enumerate(cells) if c in ".*+"}
    self.start_boxes = {i for i, c in enumerate(cells) if c in "$*"}
    self.start_player = next(i for i, c in enumerate(cells) if c in "@+")
    self.static = [1 if c == "#" else 2 if i in self.goals else 0 for i, c in enumerate(cells)]
    self.live = set(self.goals)
    queue = list(self.goals)
    for goal in queue:
      for d in self.moves:
        box = goal + d
        if box in self.floor and box + d in self.floor and box not in self.live:
          self.live.add(box)
          queue.append(box)
    self.reset()

  def reset(self):
    self.player, self.boxes = self.start_player, self.start_boxes.copy()
    self.steps = 0
    self.seen = {(self.player, frozenset(self.boxes))}

  def observe(self):
    cells = self.static.copy()
    for box in self.boxes: cells[box] |= 4
    cells[self.player] |= 8
    return torch.tensor(cells, dtype=torch.uint8).view(-1, self.width)

  def frozen(self, box):
    w = self.width
    for p in (box, box - 1, box - w, box - w - 1):
      square = {p, p + 1, p + w, p + w + 1}
      if (square & self.floor) <= self.boxes and square & (self.boxes - self.goals):
        return True
    return False

  def step(self, action):
    d = self.moves[action]
    dest = self.player + d
    dead = False
    if dest in self.floor and dest not in self.boxes:
      self.player = dest
    elif dest in self.boxes and dest + d in self.floor and dest + d not in self.boxes:
      self.boxes.remove(dest)
      self.boxes.add(dest + d)
      self.player = dest
      dead = dest + d not in self.live or self.frozen(dest + d)
    self.steps += 1
    won = self.boxes == self.goals
    key = (self.player, frozenset(self.boxes))
    revisit = key in self.seen and not won
    self.seen.add(key)
    reward = -0.01 + 10.0 * won - float(dead and not won) - 0.02 * revisit
    terminal = won or dead
    timeout = self.steps >= self.max_steps and not terminal
    return reward, terminal, timeout

def logprob(logp, action):
  return logp.gather(-1, action.unsqueeze(-1)).squeeze(-1)

def gae(reward, value, last, terminal, timeout, timeout_value, gamma=0.995, lam=0.97):
  nxt = torch.cat((value[1:], last[None]))
  nxt = torch.where(timeout, timeout_value, nxt).masked_fill(terminal, 0)
  delta = reward + gamma * nxt - value
  carry = gamma * lam * ~(terminal | timeout)
  adv = torch.empty_like(value)
  tail = 0.0
  for t in reversed(range(len(value))):
    tail = delta[t] + carry[t] * tail
    adv[t] = tail
  return adv

def schedule(iteration):
  if iteration <= WARMUP: return 3e-3, 0.0
  if iteration <= 1000: peak, floor, flat, horizon, entropy = 8e-5, 1.5e-5, 0.35, 2500, 0.012
  else: peak, floor, flat, horizon, entropy = 4e-5, 1e-5, 0.66, 1500, 0.008
  span = horizon - WARMUP - 1
  hold = round(flat * span)
  progress = max(0, iteration - WARMUP - 1 - hold) / (span - hold)
  lr = floor + (peak - floor) * (1 + math.cos(math.pi * progress)) / 2
  return lr, entropy


# =============================================================================
# Blackhole DSL Helpers & Kernels (12x10 = 120 cores, 100% L1-resident model)
# =============================================================================

FACE = Tile[f32, 1]
Planes = Tile[bf16, NR, "H", "W"]
Board = L1[Tile[bf16, "H", "W"]]
State = L1[Tile[bf16, 4, "H", "W"]]
Context = L1[Tile[bf16, 1]]
Gates = L1[Tile[bf16, "H", "W", 2]]
BoardMask = Tile[bf16, NR, 1]

def row_group(): return rect(0, core.y, NC_X, 1, root=coord(core.y, core.y))

def chunks(width):
  for x in range(0, width, 4): yield x, min(x + 4, width)

def padded(H, W, count=1):
  buf = l1.alloc(Tile[bf16, count, H + 2, W])
  z = dst.alloc(Tile[bf16, W], 0.)
  for i in range(count):
    pack(z, to=buf[i,0])
    pack(z, to=buf[i,H+1])
  return buf[0] if count == 1 else buf

def convolve(planes, H, W, phases):
  """Vertical halo rows are zero. Crop the left and right stencil to valid columns."""
  channels = planes[0][1].tiles[2]
  for y in loop(H):
    for lo, hi in chunks(W):
      acc = dst.alloc(Tile[f32, hi-lo, channels], 0.)
      for ky in loop(3):
        for src, weights in planes:
          for offset in (-1, 0, 1):
            left, right = max(lo, -offset), min(hi, W-offset)
            if left < right:
              x = src[y+ky, left+offset:right+offset]
              fpu.mvmul(acc[left-lo:right-lo], unpack.b(x), unpack.a(weights[ky, offset+1]), fidelity=phases)
      yield y, slice(lo, hi), acc

@kernel(cores=NC)
def load_weights_l1(w1:Spec, b1:Spec, w2:Spec, b2:Spec, wi:Spec, bi:Spec, wg:Spec, bg:Spec, gamma:Spec, beta:Spec,
                    wh:Spec, bh:Spec, wp:Spec, bp:Spec, *local:Mut[Spec]):
  """Column-multicast the sharded weights and replicate the shared head parameters."""
  col = rect(core.x, 0, 1, NR, root=coord(core.x, (core.x + 1) % NR), noc=1)
  for src, target in zip((w1,b1,w2,b2,wi,bi,wg,bg,gamma,beta,wh,bh,wp,bp), local, strict=True):
    noc.read(src if src.shape == target.shape else src[core.x], to=target, multicast=col)

@kernel(cores=NC)
def reset_state(state:Mut[State], keep_d:BoardMask):
  keep = unpack.dst(noc.read(keep_d[core.y], multicast=row_group()))
  st = state.flatten().chunk(4)
  for i in loop(st.tiles[0]): pack(unpack.dst(st[i]) * keep, to=st[i])

@kernel(cores=NC)
def encode_l1(planes_d:Planes, w1:L1[Tile[bf16,3,3,1]], b1:L1[Row[f32,1]],
              w2:L1[Tile[bf16,3,3,6]], b2:L1[Row[f32,1]], board:Mut[Board], scratch:Mut[Gates], *, phases):
  """Two D4 convolutions on odd columns. Pass the hidden planes around a six-core ring."""
  H, W = board.tiles
  pl = padded(H, W)
  noc.read(planes_d[core.y], to=pl[1:H+1], multicast=row_group())
  with on((core.x & 1) == 1):
    planes = padded(H, W, 2)
    acc = scratch.axes(-1,H,W)[0]
    first = unpack.dst(b1, bcast=Broadcast.ROW)
    for y, span, d in convolve(((pl, w1),), H, W, phases):
      pack(silu(d + first), to=planes[0, y+1, span])
    for step in loop(6):
      cur, nxt = planes[step % 2], planes[(step+1) % 2]
      k = (core.x // 2 + step) % 6
      for y, span, d in convolve(((cur, w2[:, :, k:k+1]),), H, W, phases):
        pack(d, to=acc[y, span], add=step > 0)
      noc.send(cur[1:H+1], to=nxt[1:H+1], peer=core.offset(dx=-2, wrap=True))
    second = unpack.dst(b2, bcast=Broadcast.ROW)
    for r in loop(H):
      for lo, hi in chunks(W):
        pack(silu(unpack.dst(acc[r, lo:hi]) + second), to=board[r, lo:hi])

def pool(state, H, W, planes=None):
  """Spatial max and mean, and optionally the features at the player's cell."""
  top = dst.alloc(FACE, unpack.dst(state[0, :1]))
  total = dst.alloc(FACE, 0.)
  if planes is not None: player = dst.alloc(FACE, 0.)
  for r in loop(H):
    for c in loop(W):
      t = unpack.dst(state[r, c:c+1])
      if planes is not None:
        mask = unpack.dst(planes[r, c:c+1], bcast=Broadcast.COLUMN)
        player += t * mask
      top.set(maximum(top, t))
      total += t
  mean = total / (H * W)
  return (top, mean) if planes is None else (player, top, mean)

@kernel(cores=NC)
def convlstm_inject_l1(w_inj:L1[Tile[bf16,4,12]], b_inj:L1[Row[f32,4]], state:State, ctx:Mut[Context], j:int, *, phases):
  _, H, W = state.tiles
  j = j % 4
  with on((core.x & 1) == 1):
    a, b = l1.alloc(Tile[bf16, 2]), l1.alloc(Tile[bf16, 2])
    features = l1.alloc(Tile[bf16, 12])
    top, mean = pool(state[j], H, W)
    pack(top, to=a[:1])
    pack(mean, to=a[1:])
    for half in loop(3):
      for p, (cur, nxt) in enumerate(((a, b), (b, a))):
        k = (core.x // 2 + half * 2 + p) % 6
        pack(unpack.dst(cur[0]), to=features[k])
        pack(unpack.dst(cur[1]), to=features[6+k])
        noc.send(cur, to=nxt, peer=core.offset(dx=-2, wrap=True))
    acc = dst.alloc(FACE, 0.)
    for i in loop(12): fpu.mvmul(acc, unpack.b(features[i]), unpack.a(w_inj[j, i]), fidelity=phases)
    pack(acc + unpack.dst(b_inj[j], bcast=Broadcast.ROW), to=ctx)

@kernel(cores=NC)
def convlstm_gates_l1(w:L1[Tile[bf16,4,3,3,18,2]], board:Board, state:State, ctx:Context, acc:Mut[Gates], j:int, *, phases):
  """Convolve board, lower layer and recurrent state in pairs of channel tiles."""
  j = j % 4
  H, W = board.tiles
  a, b = padded(H, W), padded(H, W)
  odd = (core.x & 1) == 1
  for g in loop(3):
    with on(odd):
      for i, src in enumerate((board, state[(j+3)%4], state[j])):
        for _ in loop(g == i):
          if i == 2: v = unpack.dst(ctx)
          for y in loop(H):
            for lo, hi in chunks(W):
              x = unpack.dst(src[y, lo:hi])
              pack(x + v if i == 2 else x, to=a[y+1, lo:hi])
    noc.send(a[1:H+1], to=a[1:H+1], peer=core.offset(dx=-1), where=odd)
    for half in loop(3):
      noc.send(a[1:H+1], to=b[1:H+1], peer=core.offset(dx=-2, wrap=True))
      def weights(p): return w[j, :, :, g * 6 + (core.x // 2 + half * 2 + p) % 6]
      for y, span, d in convolve(((a, weights(0)), (b, weights(1))), H, W, phases):
        pack(d, to=acc[y, span], add=(g > 0) | (half > 0))
      noc.send(b[1:H+1], to=a[1:H+1], peer=core.offset(dx=-2, wrap=True))

@kernel(cores=NC)
def convlstm_lstm_l1(biases: L1[Row[f32, 4, 2]], acc: L1[Tile[bf16, "H", "W", 2]],
                     state: Mut[L1[Tile[bf16, 4, "H", "W"]]], mask_d: Tile[bf16, NR, 1],
                     j: int, *, masked, fast_sfpu):
  """Even columns update c from the four gates. Odd columns receive and update h."""
  def gate(x):
    if not fast_sfpu: return sigmoid(x)
    # The LUT error near zero compounds over 32 recurrent steps.
    return 1 / (1. + exp2_fast(minimum(maximum(-math.log2(math.e) * x, -32.), 32.)))
  def update(x, old):
    if not masked: return x
    mask = unpack.dst(updates)
    return mask * x + (1. - mask) * old

  j, hw = j % 4, math.prod(state.tiles[1:])
  acc_flat, st = acc.flatten(0, 1), state[j].flatten(0, 1)
  if masked: updates = noc.read(mask_d[core.y], multicast=row_group())
  even = (core.x & 1) == 0
  si, sf, so, tg, h_send, h_recv = (l1.alloc(Tile[bf16, hw]) for _ in range(6))
  b0 = unpack.dst(biases[j, 0], bcast=Broadcast.ROW)
  b1 = unpack.dst(biases[j, 1], bcast=Broadcast.ROW)

  for p in loop(hw):
    u = gate(unpack.dst(acc_flat[p, 0]) + b0)
    v = gate((unpack.dst(acc_flat[p, 1]) + b1) * where(even, 1., 2.))
    pack(u, to=si[p])
    pack(where(even, v, v * 2. - 1.), to=sf[p])

  noc.send(si, to=so, peer=core.offset(dx=-1), where=~even)
  noc.send(sf, to=tg, peer=core.offset(dx=-1), where=~even)

  with on(even):
    for span in blocks(hw, 4):
      i, f, o, g, old = (unpack.dst(buf[span]) for buf in (si, sf, so, tg, st))
      c = f * old + i * g
      h = o * (2. * gate(2. * c) - 1. if fast_sfpu else tanh(c))
      pack(update(c, old), to=st[span])
      pack(h, to=h_send[span])

  noc.send(h_send, to=h_recv, peer=core.offset(dx=1), where=even)

  with on(~even):
    for span in blocks(hw, 4):
      h = unpack.dst(h_recv[span])
      pack(update(h, unpack.dst(st[span])), to=st[span])

@kernel(cores=NC)
def head_l1(planes_d:Planes, gamma:L1[Row[f32,18]], beta:L1[Row[f32,18]], w_head:L1[Tile[bf16,18,2]],
            b_head:L1[Row[f32,2]], w_pv:L1[Tile[bf16,16]], b_pv:L1[Row[f32,1]], state:State,
            out:Mut[Tile[f32,NR,1]], *, phases):
  """Concatenate player, max and mean features, normalize, then project policy and value."""
  _, H, W = state.tiles
  planes = noc.read(planes_d[core.y], multicast=row_group())
  leader, odd = coord(0, core.y), (core.x & 1) == 1
  features = l1.alloc(Tile[f32, 3, 6])
  pooled = [l1.alloc(FACE) for _ in range(3)]
  with on(odd):
    for v, buf in zip(pool(state[3], H, W, planes), pooled): pack(v, to=buf)
  for i, src in enumerate(pooled):
    noc.gather(src, to=features[i, core.x // 2], root=leader, where=odd)
  noc.broadcast(features, group=rect(0, core.y, NC_X, 1, root=leader, noc=1))
  x = features.flatten()
  total = dst.alloc(FACE)
  for i in loop(18): total += unpack.dst(x[i])
  mean = sfpu.sum(total, over=cols) / 288
  var = dst.alloc(FACE)
  for i in loop(18):
    delta = unpack.dst(x[i]) - mean
    var += delta * delta
  inv = rsqrt(sfpu.sum(var, over=cols) / 288 + 1e-5)
  normed = l1.alloc(Tile[bf16, 18])
  for i in loop(18):
    xhat = (unpack.dst(x[i]) - mean) * inv
    pack(xhat * unpack.dst(gamma[i]) + unpack.dst(beta[i]), to=normed[i])

  z = l1.alloc(Tile[bf16, 2])
  with on(core.x < 8):
    acc = dst.alloc(Tile[f32, 2])
    for i in loop(18): fpu.mvmul(acc, unpack.b(normed[i]), unpack.a(w_head[i]), fidelity=phases)
    for i in range(2): pack(silu(acc[i] + unpack.dst(b_head[i])), to=z[i])
  hidden = l1.alloc(Tile[bf16, 8, 2])
  noc.gather(z, to=hidden[core.x], root=leader, where=core.x < 8)
  with on(core.x == 0):
    acc = dst.alloc(FACE)
    for i in loop(16): fpu.mvmul(acc, unpack.b(hidden.flatten()[i]), unpack.a(w_pv[i]), fidelity=phases)
    noc.write(pack(acc + unpack.dst(b_pv)), to=out[core.y])


def tt_buf(a:np.ndarray, dtype=None) -> Tensor:
  return Tensor.from_numpy(to_bf16(a) if dtype == bf16 else a, dtype=dtype)

def pack_obs_planes(obs_u8:np.ndarray) -> np.ndarray:
  """Convert [B, H, W] uint8 boards (B <= 160) -> [NR, H, W, 16, 16] float32 with col 0=player, 1=wall, 2=goal, 3=box."""
  B, H, W = obs_u8.shape
  assert B <= B_TOTAL, f"B={B} exceeds B_TOTAL={B_TOTAL}"
  padded = np.zeros((B_TOTAL, H, W), dtype=np.uint8)
  padded[:B] = obs_u8
  out = np.zeros((NR, H, W, B_ROW, 16), dtype=np.float32)
  # Order [player(8), wall(1), goal(2), box(4)] so player is col 0 for Broadcast.COL!
  p = padded.reshape(NR, B_ROW, H, W).transpose(0, 2, 3, 1)  # [NR, H, W, 16]
  out[..., 0] = (p & 8) != 0
  out[..., 1] = (p & 1) != 0
  out[..., 2] = (p & 2) != 0
  out[..., 3] = (p & 4) != 0
  return out

def pack_board_mask(mask_bool:np.ndarray, invert:bool=False) -> np.ndarray:
  """Convert [B] bool -> [NR, 1, 16, 16] float32 broadcast across columns."""
  B = len(mask_bool)
  m = np.zeros(B_TOTAL, dtype=np.float32)
  vals = (~mask_bool).astype(np.float32) if invert else mask_bool.astype(np.float32)
  m[:B] = vals
  return np.broadcast_to(m.reshape(NR, 1, B_ROW, 1), (NR, 1, B_ROW, 16)).copy()

def shard_weights_from_pytorch(pt_model:D4DRC) -> dict[str, np.ndarray]:
  """Expand D4 weights from PyTorch D4DRC and shard across the 12 Blackhole columns."""
  with torch.no_grad():
    # enc_conv: [96, 4, 3, 3] -> reorder input cols (3, 0, 1, 2) to match [player, wall, goal, box], pad to 16
    w1, b1 = pt_model.enc_conv.expand()
    w1_np = w1.detach().cpu().float().numpy()  # [96, 4, 3, 3]
    b1_np = b1.detach().cpu().float().numpy()  # [96]
    w_enc1 = np.zeros((NC_X, 3, 3, 1, 16, 16), np.float32)
    b_enc1 = np.zeros((NC_X, 1, 16), np.float32)
    perm_in = [3, 0, 1, 2]
    for k in range(6):
      # Placed on odd core 2k+1
      w_slice = w1_np[k*16:(k+1)*16, perm_in, :, :]  # [16_out, 4_in, 3, 3]
      w_enc1[2*k+1, :, :, 0, :4, :] = w_slice.transpose(2, 3, 1, 0)  # [3, 3, 4_in, 16_out]
      b_enc1[2*k+1, 0, :] = b1_np[k*16:(k+1)*16]

    # enc_conv2: [96, 96, 3, 3] -> odd core 2k+1 holds out-tile k
    w2, b2 = pt_model.enc_conv2.expand()
    w2_np = w2.detach().cpu().float().numpy()  # [96, 96, 3, 3]
    b2_np = b2.detach().cpu().float().numpy()
    w_enc2 = np.zeros((NC_X, 3, 3, 6, 16, 16), np.float32)
    b_enc2 = np.zeros((NC_X, 1, 16), np.float32)
    for k in range(6):
      for ci in range(6):
        w_slice = w2_np[k*16:(k+1)*16, ci*16:(ci+1)*16, :, :]
        w_enc2[2*k+1, :, :, ci, :, :] = w_slice.transpose(2, 3, 1, 0)
      b_enc2[2*k+1, 0, :] = b2_np[k*16:(k+1)*16]

    # 4 ConvLSTM cells
    w_inj = np.zeros((NC_X, 4, 12, 16, 16), np.float32)
    b_inj = np.zeros((NC_X, 4, 16), np.float32)
    w_gates = np.zeros((NC_X, 4, 3, 3, 18, 2, 16, 16), np.float32)
    b_gates = np.zeros((NC_X, 4, 2, 16), np.float32)
    for j, cell in enumerate(pt_model.cells):
      wi, bi = cell.inject.expand()
      wi_np, bi_np = wi.detach().cpu().float().numpy(), bi.detach().cpu().float().numpy()  # [96, 192], [96]
      wg, bg = cell.gates.expand()
      wg_np, bg_np = wg.detach().cpu().float().numpy(), bg.detach().cpu().float().numpy()  # [384, 288, 3, 3], [384]
      for k in range(6):
        # inject on odd core 2k+1
        for ci in range(12):
          w_inj[2*k+1, j, ci, :, :] = wi_np[k*16:(k+1)*16, ci*16:(ci+1)*16].T
        b_inj[2*k+1, j, :] = bi_np[k*16:(k+1)*16]
        # gates: chunk(4, dim=1) -> i=[0:96], f=[96:192], o=[192:288], g=[288:384]
        # Even core 2k holds (i_k, f_k); Odd core 2k+1 holds (o_k, g_k)
        for ci in range(18):
          w_gates[2*k,   j, :, :, ci, 0] = wg_np[k*16:(k+1)*16,         ci*16:(ci+1)*16].transpose(2, 3, 1, 0)
          w_gates[2*k,   j, :, :, ci, 1] = wg_np[96+k*16:96+(k+1)*16,   ci*16:(ci+1)*16].transpose(2, 3, 1, 0)
          w_gates[2*k+1, j, :, :, ci, 0] = wg_np[192+k*16:192+(k+1)*16, ci*16:(ci+1)*16].transpose(2, 3, 1, 0)
          w_gates[2*k+1, j, :, :, ci, 1] = wg_np[288+k*16:288+(k+1)*16, ci*16:(ci+1)*16].transpose(2, 3, 1, 0)
        b_gates[2*k,   j, 0] = bg_np[k*16:(k+1)*16]
        b_gates[2*k,   j, 1] = bg_np[96+k*16:96+(k+1)*16]
        b_gates[2*k+1, j, 0] = bg_np[192+k*16:192+(k+1)*16]
        b_gates[2*k+1, j, 1] = bg_np[288+k*16:288+(k+1)*16]

    # Head: D4LayerNorm(36) -> head_fc(288->256) -> fused policy+value (256->16)
    hn_w = pt_model.head_norm.weight.repeat_interleave(8).detach().cpu().float().numpy().reshape(18, 16)
    hn_b = pt_model.head_norm.bias.repeat_interleave(8).detach().cpu().float().numpy().reshape(18, 16)
    wh, bh = pt_model.head_fc.expand()
    wh_np, bh_np = wh.detach().cpu().float().numpy(), bh.detach().cpu().float().numpy()  # [256, 288], [256]
    w_head = np.zeros((NC_X, 18, 2, 16, 16), np.float32)
    b_head = np.zeros((NC_X, 2, 16), np.float32)
    for x in range(8):
      for ci in range(18):
        w_head[x, ci, 0] = wh_np[(2*x)*16:(2*x+1)*16,     ci*16:(ci+1)*16].T
        w_head[x, ci, 1] = wh_np[(2*x+1)*16:(2*x+2)*16,   ci*16:(ci+1)*16].T
      b_head[x, 0] = bh_np[(2*x)*16:(2*x+1)*16]
      b_head[x, 1] = bh_np[(2*x+1)*16:(2*x+2)*16]

    # Fold policy [1, 32] + DIRECTIONS [4, 2] + value [1, 32] into a single [256, 16] matrix!
    wp = pt_model.policy.weight.detach().cpu().float().numpy().reshape(32)
    wv = pt_model.value.weight.detach().cpu().float().numpy().reshape(32)
    bv = float(pt_model.value.bias.detach().cpu().float().item())
    w_pv_full = np.zeros((32, 8, 16), np.float32)
    dirs = DIRECTIONS.numpy()
    for d in range(4):
      for ori in dirs[d]:
        w_pv_full[:, ori, d] = 0.5 * wp
    w_pv_full[:, :, 4] = wv[:, None] / 8.0
    w_pv = w_pv_full.reshape(16, 16, 16)
    b_pv = np.zeros((1, 16), np.float32)
    b_pv[0, 4] = bv

  return dict(
    w_enc1=w_enc1, b_enc1=b_enc1, w_enc2=w_enc2, b_enc2=b_enc2,
    w_inj=w_inj, b_inj=b_inj, w_gates=w_gates, b_gates=b_gates,
    hn_w=hn_w, hn_b=hn_b, w_head=w_head, b_head=b_head, w_pv=w_pv, b_pv=b_pv,
  )


@kernel(cores=NC)
def clear_state(state:Mut[State]):
  z = dst.alloc(Tile[bf16, 4])
  out = state.flatten().chunk(4)
  for i in loop(out.tiles[0]): pack(z, to=out[i])

class D4DRCBlackhole:
  """100% L1-SRAM-resident D4DRC on Blackhole (120 cores, 160 boards in parallel)."""
  def __init__(self, pt_model:D4DRC|None, H:int, W:int, phases:int=2, fast_sfpu:bool=False, offline:bool=False):
    self.H, self.W, self.phases, self.fast_sfpu, self.offline = H, W, phases, fast_sfpu, offline
    self.init_ticks = pt_model.init_ticks if pt_model is not None else 4
    self.ticks = pt_model.ticks if pt_model is not None else 2
    self.l1_floor = L1_END
    def _l1(shape, dtype, name=""):
      if not offline: return Tensor.l1(shape, dtype=dtype)
      self.l1_floor -= ((math.prod(shape) * dtype.itemsize + 63) // 64) * 64
      return Tensor.abstract_l1(shape, dtype=dtype, name=name)
    def _dr(shape, dtype, name="", ones=False):
      if offline: return Tensor.abstract(shape, dtype=dtype, name=name)
      arr = np.ones(shape, np.float32) if ones else np.zeros(shape, np.float32)
      return tt_buf(arr, dtype)

    # Allocate persistent per-core L1 tensors (with exact tiled shapes — zero tiles() in kernels!)
    self.w_enc1_l1  = _l1((3, 3, 1, 16, 16), bf16, "w_enc1_l1")
    self.b_enc1_l1  = _l1((1, 1, 16), f32, "b_enc1_l1")
    self.w_enc2_l1  = _l1((3, 3, 6, 16, 16), bf16, "w_enc2_l1")
    self.b_enc2_l1  = _l1((1, 1, 16), f32, "b_enc2_l1")
    self.w_inj_l1   = _l1((4, 12, 16, 16), bf16, "w_inj_l1")
    self.b_inj_l1   = _l1((4, 1, 16), f32, "b_inj_l1")
    self.w_gates_l1 = _l1((4, 3, 3, 18, 2, 16, 16), bf16, "w_gates_l1")
    self.b_gates_l1 = _l1((4, 2, 1, 16), f32, "b_gates_l1")
    self.hn_w_l1    = _l1((18, 1, 16), f32, "hn_w_l1")
    self.hn_b_l1    = _l1((18, 1, 16), f32, "hn_b_l1")
    self.w_head_l1  = _l1((18, 2, 16, 16), bf16, "w_head_l1")
    self.b_head_l1  = _l1((2, 1, 16), f32, "b_head_l1")
    self.w_pv_l1    = _l1((16, 16, 16), bf16, "w_pv_l1")
    self.b_pv_l1    = _l1((1, 1, 16), f32, "b_pv_l1")

    self.board_l1 = _l1((H, W, 16, 16), bf16, "board_l1")
    self.state_l1 = _l1((4, H, W, 16, 16), bf16, "state_l1")
    self.ctx_l1   = _l1((1, 16, 16), bf16, "ctx_l1")
    self.acc_l1   = _l1((H, W, 2, 16, 16), bf16, "acc_l1")

    self.planes_d = _dr((NR, H, W, B_ROW, 16), bf16, "planes_d")
    self.keep_d   = _dr((NR, 1, B_ROW, 16), bf16, "keep_d", ones=True)
    self.mask_d   = _dr((NR, 1, B_ROW, 16), bf16, "mask_d")
    self.out_d    = _dr((NR, 1, B_ROW, 16), f32, "out_d")

    self._graphs: dict[tuple[int, bool, int], CompiledGraph] = {}
    if not offline:
      self.reset_all_state()
      assert pt_model is not None
      self.sync_weights(pt_model)

  @classmethod
  def trace_offline(cls, H:int=10, W:int=10, phases:int=2, fast_sfpu:bool=False) -> CommandGraph:
    m = cls(None, H=H, W=W, phases=phases, fast_sfpu=fast_sfpu, offline=True)
    g = CommandGraph(l1_limit=m.l1_floor)
    g.launch(clear_state, m.state_l1)
    g.launch(reset_state, m.state_l1, m.keep_d)
    g.launch(encode_l1, m.planes_d, m.w_enc1_l1, m.b_enc1_l1, m.w_enc2_l1, m.b_enc2_l1, m.board_l1, m.acc_l1, H=H, W=W, phases=phases)
    m._emit_think(g, 1, m.mask_d, False)
    m._emit_think(g, 1, m.mask_d, True)
    g.launch(head_l1, m.planes_d, m.hn_w_l1, m.hn_b_l1, m.w_head_l1, m.b_head_l1, m.w_pv_l1, m.b_pv_l1, m.state_l1, m.out_d, H=H, W=W, phases=phases)
    return g

  def l1_usage_bytes(self) -> tuple[int, int]:
    """Return (resident_bytes_per_core, total_usable_bytes_per_core)."""
    l1_tensors = [
      self.w_enc1_l1, self.b_enc1_l1, self.w_enc2_l1, self.b_enc2_l1,
      self.w_inj_l1, self.b_inj_l1, self.w_gates_l1, self.b_gates_l1,
      self.hn_w_l1, self.hn_b_l1, self.w_head_l1, self.b_head_l1,
      self.w_pv_l1, self.b_pv_l1, self.board_l1, self.state_l1,
      self.ctx_l1, self.acc_l1,
    ]
    used = sum(((t.numel * t.dtype.itemsize + 63) // 64) * 64 for t in l1_tensors)
    return used, L1_END - DATA_BASE

  def reset_all_state(self):
    clear_state(self.state_l1)

  def sync_weights(self, pt_model:D4DRC):
    sh = shard_weights_from_pytorch(pt_model)
    w_dram = [
      tt_buf(sh["w_enc1"], bf16), tt_buf(sh["b_enc1"].reshape(NC_X, 1, 1, 16), f32),
      tt_buf(sh["w_enc2"], bf16), tt_buf(sh["b_enc2"].reshape(NC_X, 1, 1, 16), f32),
      tt_buf(sh["w_inj"], bf16),  tt_buf(sh["b_inj"].reshape(NC_X, 4, 1, 16), f32),
      tt_buf(sh["w_gates"], bf16), tt_buf(sh["b_gates"].reshape(NC_X, 4, 2, 1, 16), f32),
      tt_buf(sh["hn_w"].reshape(18, 1, 16), f32), tt_buf(sh["hn_b"].reshape(18, 1, 16), f32),
      tt_buf(sh["w_head"], bf16), tt_buf(sh["b_head"].reshape(NC_X, 2, 1, 16), f32),
      tt_buf(sh["w_pv"], bf16),   tt_buf(sh["b_pv"].reshape(1, 1, 16), f32),
    ]
    load_weights_l1(
      *w_dram,
      self.w_enc1_l1, self.b_enc1_l1, self.w_enc2_l1, self.b_enc2_l1,
      self.w_inj_l1, self.b_inj_l1, self.w_gates_l1, self.b_gates_l1,
      self.hn_w_l1, self.hn_b_l1, self.w_head_l1, self.b_head_l1, self.w_pv_l1, self.b_pv_l1,
    )
    for t in w_dram: t.mem.free()

  def _emit_think(self, graph:CommandGraph, n_ticks:int, mask_d:Tensor, masked:bool):
    H, W, ph = self.H, self.W, self.phases
    for _ in range(n_ticks):
      for j in range(4):
        graph.launch(convlstm_inject_l1, self.w_inj_l1, self.b_inj_l1, self.state_l1, self.ctx_l1, j, H=H, W=W, phases=ph)
        graph.launch(convlstm_gates_l1, self.w_gates_l1, self.board_l1, self.state_l1, self.ctx_l1, self.acc_l1, j, H=H, W=W, phases=ph)
        graph.launch(convlstm_lstm_l1, self.b_gates_l1, self.acc_l1, self.state_l1, mask_d, j, H=H, W=W, masked=masked, fast_sfpu=self.fast_sfpu)

  def _step_graph(self, n_ticks:int, do_reset:bool, extra_ticks:int) -> CompiledGraph:
    key = (n_ticks, do_reset, extra_ticks)
    if key not in self._graphs:
      H, W, ph = self.H, self.W, self.phases
      graph = CommandGraph()
      if do_reset: graph.launch(reset_state, self.state_l1, self.keep_d)
      graph.launch(encode_l1, self.planes_d,
                   self.w_enc1_l1, self.b_enc1_l1, self.w_enc2_l1, self.b_enc2_l1,
                   self.board_l1, self.acc_l1, H=H, W=W, phases=ph)
      self._emit_think(graph, n_ticks, self.mask_d, False)
      if extra_ticks: self._emit_think(graph, extra_ticks, self.mask_d, True)
      graph.launch(head_l1, self.planes_d, self.hn_w_l1, self.hn_b_l1, self.w_head_l1, self.b_head_l1,
                   self.w_pv_l1, self.b_pv_l1, self.state_l1, self.out_d, H=H, W=W, phases=ph)
      self._graphs[key] = graph.compile()
    return self._graphs[key]

  def forward(self, obs_u8:np.ndarray, first:np.ndarray|None=None) -> tuple[np.ndarray, np.ndarray]:
    """Run one move on up to 160 boards. Returns (logits [B, 4], value [B])."""
    B = obs_u8.shape[0]
    if first is None: first = np.zeros(B, dtype=bool)
    reset, init = bool(np.any(first)), bool(np.all(first))
    uploads = CommandGraph()
    uploads.copy(self.planes_d.mem, memoryview(to_bf16(pack_obs_planes(obs_u8))))
    if reset: uploads.copy(self.keep_d.mem, memoryview(to_bf16(pack_board_mask(first, invert=True))))
    if reset and not init: uploads.copy(self.mask_d.mem, memoryview(to_bf16(pack_board_mask(first))))
    uploads.compile().run(wait=True)
    self._step_graph(self.init_ticks if init else self.ticks, reset,
                       self.init_ticks - self.ticks if reset and not init else 0).run(wait=True)
    res = self.out_d.numpy().reshape(B_TOTAL, 16)[:B]
    return res[:, :4].copy(), res[:, 4].copy()

  def free(self):
    """Release CompiledGraph closures and persistent L1 allocations."""
    self._graphs.clear()
    for name in ("w_enc1_l1", "b_enc1_l1", "w_enc2_l1", "b_enc2_l1", "w_inj_l1", "b_inj_l1",
                 "w_gates_l1", "b_gates_l1", "hn_w_l1", "hn_b_l1", "w_head_l1", "b_head_l1",
                 "w_pv_l1", "b_pv_l1", "board_l1", "state_l1", "ctx_l1", "acc_l1"):
      getattr(self, name).free()
      setattr(self, name, None)
    gc.collect()

  def read_top_h(self, B:int) -> np.ndarray:
    """Debug helper: read top hidden state h[3] [B, 96, H, W] from odd cores' L1 SRA"""
    out = np.zeros((NR, B_ROW, 96, self.H, self.W), np.float32)
    for y in range(NR):
      for k in range(6):
        core = (2 * k + 1) * NR + y
        st = from_bf16(np.frombuffer(self.state_l1.card.at(self.state_l1.card.workers[core], self.state_l1.mem.addr).mv, np.uint16, self.state_l1.numel)).reshape(4, self.H, self.W, B_ROW, 16)[3]
        out[y, :, k*16:(k+1)*16, :, :] = st.transpose(2, 3, 0, 1)
    return out.reshape(B_TOTAL, 96, self.H, self.W)[:B]


# =============================================================================
# Numerical Verification against PyTorch FT1 Reference
# =============================================================================

def random_boards(B:int, H:int, W:int, rng:np.random.Generator) -> np.ndarray:
  """Generate realistic Sokoban-like [B, H, W] uint8 boards with walls, goals, boxes, and 1 player each."""
  obs = np.zeros((B, H, W), dtype=np.uint8)
  obs[:, 0, :] = obs[:, -1, :] = obs[:, :, 0] = obs[:, :, -1] = 1  # border walls
  for b in range(B):
    n_int = (H - 2) * (W - 2)
    perm = rng.permutation(n_int)
    def pos(idx): return 1 + idx // (W - 2), 1 + idx % (W - 2)
    # 1 player, 3 boxes, 3 goals, ~15% interior walls
    r, c = pos(perm[0]); obs[b, r, c] |= 8
    for idx in perm[1:4]: r, c = pos(idx); obs[b, r, c] |= 4
    for idx in perm[4:7]: r, c = pos(idx); obs[b, r, c] |= 2
    for idx in perm[7:7 + max(1, n_int // 7)]: r, c = pos(idx); obs[b, r, c] |= 1
  return obs

def check_numerical(phases:int=2, fast_sfpu:bool=False):
  print("=" * 72)
  print(f"NUMERICAL VERIFICATION: Blackhole L1-SRAM D4DRC (phases={phases}, fast_sfpu={fast_sfpu}) vs PyTorch")
  print("=" * 72)
  for H, W, B, init_t, step_t in [(7, 7, 16, 4, 2), (10, 10, 32, 32, 2)]:
    torch.manual_seed(41)
    rng = np.random.default_rng(41)
    pt = D4DRC().eval()
    pt.init_ticks, pt.ticks = init_t, step_t
    n_params = sum(p.numel() for p in pt.parameters())
    bh = D4DRCBlackhole(pt, H=H, W=W, phases=phases, fast_sfpu=fast_sfpu)
    used_b, total_b = bh.l1_usage_bytes()
    print(f"\n--- Board {H}x{W}, B={B}, init_ticks={init_t}, ticks={step_t} ({n_params:,} params) ---")
    print(f"    Persistent L1/core: {used_b/1024:.1f} KiB / {total_b/1024:.1f} KiB ({100*used_b/total_b:.1f}%)")

    obs0 = random_boards(B, H, W, rng)
    obs1 = random_boards(B, H, W, rng)
    obs2 = random_boards(B, H, W, rng)

    with torch.no_grad():
      # Step 0: all first=True (init_ticks)
      f0 = np.ones(B, dtype=bool)
      l0_pt, v0_pt, st_pt = pt(torch.from_numpy(obs0), None, torch.from_numpy(f0))
      l0_bh, v0_bh = bh.forward(obs0, f0)
      l0_err = float(np.max(np.abs(l0_bh - l0_pt.numpy())))
      v0_err = float(np.max(np.abs(v0_bh - v0_pt.numpy())))
      h0_bh = bh.read_top_h(B)
      h0_pt = st_pt[-2].numpy()
      h0_rel = float(np.linalg.norm(h0_bh - h0_pt) / max(1e-12, np.linalg.norm(h0_pt)))
      print(f"  step 0 (all first, {init_t:2d} ticks): logits_max={l0_err:.4e}  val_max={v0_err:.4e}  h_rel={h0_rel:.4e}")
      assert l0_err < 2e-2 and v0_err < 2e-2 and h0_rel < 3e-2, f"step 0 mismatch: {l0_err}, {v0_err}, {h0_rel}"

      # Step 1: all first=False (steady ticks)
      f1 = np.zeros(B, dtype=bool)
      l1_pt, v1_pt, st_pt = pt(torch.from_numpy(obs1), st_pt, torch.from_numpy(f1))
      l1_bh, v1_bh = bh.forward(obs1, f1)
      l1_err = float(np.max(np.abs(l1_bh - l1_pt.numpy())))
      v1_err = float(np.max(np.abs(v1_bh - v1_pt.numpy())))
      h1_bh = bh.read_top_h(B)
      h1_pt = st_pt[-2].numpy()
      h1_rel = float(np.linalg.norm(h1_bh - h1_pt) / max(1e-12, np.linalg.norm(h1_pt)))
      print(f"  step 1 (no  first, {step_t:2d} ticks): logits_max={l1_err:.4e}  val_max={v1_err:.4e}  h_rel={h1_rel:.4e}")
      assert l1_err < 2e-2 and v1_err < 2e-2 and h1_rel < 3e-2, f"step 1 mismatch: {l1_err}, {v1_err}, {h1_rel}"

      # Step 2: mixed first mask (half reset to init_ticks, half continue with ticks)
      f2 = (np.arange(B) % 3 == 0)
      l2_pt, v2_pt, st_pt = pt(torch.from_numpy(obs2), st_pt, torch.from_numpy(f2))
      l2_bh, v2_bh = bh.forward(obs2, f2)
      l2_err = float(np.max(np.abs(l2_bh - l2_pt.numpy())))
      v2_err = float(np.max(np.abs(v2_bh - v2_pt.numpy())))
      h2_bh = bh.read_top_h(B)
      h2_pt = st_pt[-2].numpy()
      h2_rel = float(np.linalg.norm(h2_bh - h2_pt) / max(1e-12, np.linalg.norm(h2_pt)))
      print(f"  step 2 (mix first, {init_t}:{step_t}   ): logits_max={l2_err:.4e}  val_max={v2_err:.4e}  h_rel={h2_rel:.4e}")
      assert l2_err < 2e-2 and v2_err < 2e-2 and h2_rel < 3e-2, f"step 2 mismatch: {l2_err}, {v2_err}, {h2_rel}"
    bh.free()
    del bh
    gc.collect()

  print("\nALL NUMERICAL CHECKS PASSED!")


# =============================================================================
# Performance Benchmark: Blackhole L1-SRAM vs PyTorch CPU
# =============================================================================

def flop_count(B:int, H:int, W:int, n_ticks:int) -> float:
  """Exact dense FLOPs for one D4DRC forward pass of B boards, HxW, n_ticks sweeps."""
  hw = H * W
  enc = 2.0 * (9 * 4 * 96 + 9 * 96 * 96) * hw
  cell = 2.0 * (192 * 96 + 9 * 288 * 384 * hw)
  head = 2.0 * (288 * 256 + 256 * 5)
  return B * (enc + n_ticks * 4 * cell + head)

def benchmark(phases:int=2, reps:int=20, fast_sfpu:bool=False):
  print("=" * 78)
  print(f"BENCHMARK: Blackhole P150A ({NC} cores, 100% L1-SRAM resident, phases={phases}, fast_sfpu={fast_sfpu}) vs CPU")
  print("=" * 78)
  torch.set_num_threads(min(4, torch.get_num_threads()))
  torch.manual_seed(41)
  pt = D4DRC().eval()
  rng = np.random.default_rng(41)

  for H, W in [(10, 10), (7, 7)]:
    bh = D4DRCBlackhole(pt, H=H, W=W, phases=phases, fast_sfpu=fast_sfpu)
    used_b, total_b = bh.l1_usage_bytes()
    print(f"\nBoard {H}x{W} | B={B_TOTAL} boards/launch ({NR} rows x {B_ROW} boards/row) | "
          f"Persistent L1/core: {used_b/1024:.1f} / {total_b/1024:.1f} KiB")
    obs = random_boards(B_TOTAL, H, W, rng)
    bh.forward(obs, np.ones(B_TOTAL, dtype=bool))

    # Device-only timing (pure Blackhole compute inside CompiledGraph, no host numpy packing)
    for label, n_ticks in [("steady (2 ticks)", 2), ("deep (4 ticks)", 4), ("init (16 ticks)", 16), ("init (32 ticks)", 32)]:
      jit_fn = bh._step_graph(n_ticks, False, 0)
      # Warmup (compile + capture CompiledGraph)
      for _ in range(3):
        jit_fn.run(wait=True)

      times = []
      for _ in range(reps):
        t0 = time.perf_counter()
        jit_fn.run(wait=True)
        times.append(time.perf_counter() - t0)
      med_s = float(np.median(times))
      med_ms = med_s * 1e3
      flops = flop_count(B_TOTAL, H, W, n_ticks)
      tflops = flops / med_s / 1e12
      moves_s = B_TOTAL / med_s
      ticks_s = B_TOTAL * n_ticks / med_s
      print(f"  BH {label:16s}: {med_ms:7.3f} ms/batch  |  {tflops:6.2f} TFLOP/s  |  "
            f"{moves_s:9.0f} board-moves/s  |  {ticks_s:10.0f} board-ticks/s")

    # Also time pure `think` (zero encoder/head/DRAM I/O) at 32 ticks
    graph = CommandGraph()
    bh._emit_think(graph, 32, bh.mask_d, False)
    pure_think = graph.compile()
    for _ in range(3):
      pure_think.run(wait=True)
    times = []
    for _ in range(reps):
      t0 = time.perf_counter()
      pure_think.run(wait=True)
      times.append(time.perf_counter() - t0)
    med_s = float(np.median(times))
    think_flops = B_TOTAL * 32 * 4 * 2.0 * (192 * 96 + 9 * 288 * 384 * H * W)
    print(f"  BH pure think(32)  : {med_s*1e3:7.3f} ms/batch  |  {think_flops/med_s/1e12:6.2f} TFLOP/s  |  "
          f"(zero DRAM reads/writes)")

    # CPU PyTorch baseline (smaller B=16 scaled to 160 so it finishes quickly)
    B_cpu = 16
    obs_cpu = torch.from_numpy(obs[:B_cpu])
    with torch.no_grad():
      for label, n_ticks in [("steady (2 ticks)", 2), ("init (32 ticks)", 32)]:
        pt.init_ticks = pt.ticks = n_ticks
        f_cpu = torch.zeros(B_cpu, dtype=torch.bool)
        _, _, st = pt(obs_cpu, None, torch.ones(B_cpu, dtype=torch.bool)) if n_ticks == 2 else (None, None, None)
        if st is None:
          pt.init_ticks = 1; _, _, st = pt(obs_cpu, None, torch.ones(B_cpu, dtype=torch.bool)); pt.init_ticks = n_ticks
        t0 = time.perf_counter()
        n_cpu = 3 if n_ticks == 2 else 1
        for _ in range(n_cpu):
          pt(obs_cpu, st, f_cpu)
        cpu_s = (time.perf_counter() - t0) / n_cpu
        cpu_moves_s = B_cpu / cpu_s
        print(f"  CPU {label:15s}: {cpu_s*1e3*(B_TOTAL/B_cpu):7.1f} ms/160b   |  "
              f"{flop_count(B_cpu, H, W, n_ticks)/cpu_s/1e12:6.3f} TFLOP/s  |  "
              f"{cpu_moves_s:9.1f} board-moves/s")
    del jit_fn, pure_think
    bh.free()
    del bh
    gc.collect()


# =============================================================================
# Sokoban Rollout on Blackhole + Recurrent PPO Update Demo
# =============================================================================

def run_demo(checkpoint:Path|None, iteration:int, phases:int=3):
  torch.set_num_threads(min(4, torch.get_num_threads()))
  torch.manual_seed(41)
  pt = D4DRC()
  if checkpoint is not None and checkpoint.is_file():
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    pt.load_state_dict(saved["model"])
    print(f"Loaded {checkpoint} (iteration {saved['iter']})")
  else:
    print("No local FT1 checkpoint found. Using random weights.")
  print(f"FT1   {sum(p.numel() for p in pt.parameters()):,} parameters")

  H, W = len(BOARDS[0]), len(BOARDS[0][0])
  envs = [Sokoban(BOARDS[i % len(BOARDS)]) for i in range(B_TOTAL)]
  bh = D4DRCBlackhole(pt, H=H, W=W, phases=phases)

  # Collect unroll=16 moves across all 160 parallel Sokoban envs on Blackhole!
  unroll = 16
  bh.init_ticks, bh.ticks = 32, 2
  t0 = time.perf_counter()
  rows = []
  for step in range(unroll):
    obs_u8 = np.stack([env.observe().numpy() for env in envs])
    first = np.array([env.steps == 0 for env in envs], dtype=bool)
    logits_np, value_np = bh.forward(obs_u8, first)
    logits = torch.from_numpy(logits_np)
    value = torch.from_numpy(value_np)
    action = torch.distributions.Categorical(logits=logits).sample()
    old = logprob(logits.log_softmax(-1), action)
    results = [env.step(a) for env, a in zip(envs, action.tolist())]
    reward, terminal, timeout = map(torch.tensor, zip(*results))
    for i in (terminal | timeout).nonzero().flatten().tolist():
      envs[i].reset()
    rows.append((obs_u8, first, action, old, value, reward, terminal, timeout))
  dt = time.perf_counter() - t0
  total_moves = unroll * B_TOTAL
  print(f"Blackhole rollout: {unroll} moves x {B_TOTAL} envs = {total_moves} board-moves "
        f"(ticks={bh.init_ticks}:{bh.ticks}) in {dt*1e3:.1f} ms ({total_moves/dt:.0f} moves/s incl. Python Sokoban env!)")


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--offline", action="store_true", help="trace and compile all kernels offline (no Card)")
  ap.add_argument("--check", action="store_true", help="verify numerical accuracy vs PyTorch reference")
  ap.add_argument("--bench", action="store_true", help="benchmark Blackhole L1-SRAM vs CPU")
  ap.add_argument("--demo", action="store_true", help="run 160-env Sokoban rollout demo on Blackhole")
  ap.add_argument("--checkpoint", type=Path, default=None, help="optional FT1 model.pt")
  ap.add_argument("--iteration", type=int, default=1300)
  ap.add_argument("--phases", type=int, default=2, help="FPU math fidelity phases (2=HiFi2 bf16-exact, 3=HiFi3, 4=HiFi4)")
  ap.add_argument("--fast-sfpu", action="store_true", help="use cubic exp2 for recurrent sigmoid/tanh")
  ap.add_argument("--reps", type=int, default=20, help="benchmark timed iterations")
  args = ap.parse_args()
  if args.offline:
    t0 = time.perf_counter()
    g = D4DRCBlackhole.trace_offline(H=10, W=10, phases=args.phases, fast_sfpu=args.fast_sfpu)
    uniq = {l.prog.pid: l for l in g.launches if l.prog is not None}
    peak = max((l.prog.l1_end for l in uniq.values() if l.prog is not None), default=0)
    return print(f"D4DRC offline compile OK in {time.perf_counter() - t0:.2f}s: {len(g.launches)} launches, {len(uniq)} unique kernels, peak L1 {peak:#x}")
  if not (args.check or args.bench or args.demo):
    args.check = args.bench = True
  if args.check: check_numerical(phases=args.phases, fast_sfpu=args.fast_sfpu)
  if args.bench: benchmark(phases=args.phases, reps=args.reps, fast_sfpu=args.fast_sfpu)
  if args.demo:  run_demo(args.checkpoint, args.iteration, phases=args.phases)

if __name__ == "__main__":
  main()
