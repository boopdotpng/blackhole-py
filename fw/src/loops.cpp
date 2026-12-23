// FW_STREAM hot paths (compiled without -ffixed-* for full RV32 register file; worker.cpp saves/restores t1..t6).
#include "noc.hpp"

namespace {

u32 init_odometer(const StreamDesc &s, u32 *dim, u32 *idx, s32 *delta, u32 *step_or_out) {
  u32 ndims = 1 + ((s.flags >> 8) & 7u);
  if (ndims <= 1) {
    delta[0] = static_cast<s32>(s.step);
    if (step_or_out) *step_or_out = s.step;
    return 1;
  }
  const auto *dp = reinterpret_cast<const u32 *>(s.dims_ptr);
  u32 prev_dim = 0, sor = 0, phase = s.phase;
  s32 prev_step = 0;
  for (u32 d = 0; d < ndims; d++) {
    u32 dm = dp[2 * d];
    s32 stp = static_cast<s32>(dp[2 * d + 1]);
    dim[d] = dm;
    idx[d] = phase % dm;
    phase /= dm;
    delta[d] = d == 0 ? stp : stp - static_cast<s32>(prev_dim * static_cast<u32>(prev_step));
    sor |= static_cast<u32>(stp);
    prev_dim = dm;
    prev_step = stp;
  }
  if (step_or_out) *step_or_out = sor;
  return ndims;
}

__attribute__((noinline)) void push_one(u32 tid, u32 lo, u32 hi, u32 size, u32 local) {
  u32 cmd = Q->cmd, page = (lo >> 12) | (hi << 20), within = lo & 4095u, poff, bank;
  if (__builtin_expect(static_cast<s32>(hi) >= 0 || within + size > 4096, 0)) {
    noc_move_tid(Q->niu, Q->niu, tid, 0, lo, hi, size, local);
    return;
  }
  dram_page(page, Q->banks, poff, bank);
  write32(cmd + 4 * PACKET_TAG, tid << 10);
  write32(Q->remote, poff + within);
  write32(Q->remote + 8, Q->dram_coord(bank, page));
  write32(Q->local, local);
  write32(cmd + 4 * AT_LEN_BE, size);
  own_push(cmd, Q->count[0], Q->count[8]);
}

COLD void write_rows(u32 tid, u32 lo, u32 hi, u32 size, u32 rows, u32 pitch, u32 local, u32 stride) {
  u32 step = (size + 30u) & ~15u, batch = min_v(16u, WRITE_STAGE_SIZE / step);
  while (rows) {
    wait_stage();
    Q->stage_tid = tid;
    u32 n = min_v(rows, batch);
    rows -= n;
    for (u32 slot = WRITE_STAGE; n; n--, slot += step) {
      u32 at = slot + (lo & 15u);
      if (size == 4 && !((at | local) & 3u)) write32(at, read32(local));
      else copy_l1(at, local, size);
      readback((at + size - 1) & ~3u);
      fence();
      push_one(tid, lo, hi, size, at);
      lo += pitch; hi += lo < pitch; local += stride;
    }
  }
}

void dram_rows(u32 tid, u32 lo, u32 hi, u32 size, u32 rows, u32 pitch, u32 local, u32 stride) {
  const u32 cmd = Q->cmd, remote = Q->remote, loc = Q->local, page_step = pitch >> 12, within_step = pitch & 4095u;
  const u32 fits = 4096 - size, counter = outstanding_reg(Q->niu, tid), banks = Q->banks;
  u32 pushed = Q->count[0], limit = Q->count[8], page = (lo >> 12) | (hi << 20), within = lo & 4095u;
  write32(cmd + 4 * PACKET_TAG, tid << 10);
  write32(cmd + 4 * AT_LEN_BE, size);
  for (;;) {
    u32 poff, bank;
    dram_page(page, banks, poff, bank);
    write32(remote, poff + within);
    write32(remote + 8, Q->dram_coord(bank, page));
    write32(loc, local);
    if (__builtin_expect(within > fits, 0)) {
      u32 n0 = 4096 - within, poff1, bank1;
      write32(cmd + 4 * AT_LEN_BE, n0);
      own_push(cmd, pushed, limit);
      dram_page(page + 1, banks, poff1, bank1);
      write32(remote, poff1);
      write32(remote + 8, Q->dram_coord(bank1, page + 1));
      write32(loc, local + n0);
      write32(cmd + 4 * AT_LEN_BE, size - n0);
      own_push(cmd, pushed, limit);
      write32(cmd + 4 * AT_LEN_BE, size);
    } else {
      own_push(cmd, pushed, limit);
    }
    if (!--rows) break;
    page += page_step;
    if ((within += within_step) >= 4096) { within -= 4096; page++; }
    local += stride;
    if (!(rows & 63u)) while (read32(counter) > 96) {}
  }
  Q->count[0] = pushed;
  Q->count[8] = limit;
}

void issue_2d(u32 tid, u32 lo, u32 hi, u32 size, u32 rows, u32 pitch, u32 local, u32 stride) {
  u32 niu = Q->niu;
  if (!rows || !size) return;
  if (pitch == size && stride == size) q_move(niu, tid, lo, hi, rows * size, local);
  else if ((hi >> 31) && size <= 4096 && (!niu || size > 16) && !(((local ^ lo) | (pitch ^ stride)) & (niu ? 15u : 63u)))
    dram_rows(tid, lo, hi, size, rows, pitch, local, stride);
  else if ((hi >> 31) && niu && size <= WRITE_STAGE_SIZE / 2 - 16)
    write_rows(tid, lo, hi, size, rows, pitch, local, stride);
  else {
    for (; rows; rows--, local += stride) {
      q_move(niu, tid, lo, hi, size, local);
      lo += pitch; hi += lo < pitch;
    }
  }
}

void issue_1d(u32 tid, u32 lo, u32 hi, u32 local, u32 size) {
  if (__builtin_expect(static_cast<s32>(hi) >= 0 || size - 1 >= 128 * 4096 || ((local ^ lo) & Q->align), 0)) {
    q_move(Q->niu, tid, lo, hi, size, local);
    return;
  }
  if (size <= 16) readback((local + size - 1) & ~3u);
  u32 cmd = Q->cmd, remote = Q->remote, loc = Q->local, pushed = Q->count[0], limit = Q->count[8], banks = Q->banks;
  u32 page = (lo >> 12) | (hi << 20), within = lo & 4095u;
  write32(cmd + 4 * PACKET_TAG, tid << 10);
  for (;;) {
    u32 k = min_v(size, 4096u - within), poff, bank;
    dram_page(page, banks, poff, bank);
    write32(remote, poff + within);
    write32(remote + 8, Q->dram_coord(bank, page));
    write32(loc, local);
    write32(cmd + 4 * AT_LEN_BE, k);
    own_push(cmd, pushed, limit);
    if (__builtin_expect(!(size -= k), 1)) break;
    local += k; page++; within = 0;
  }
  Q->count[0] = pushed;
  Q->count[8] = limit;
}

constexpr u32 next_tag(u32 t) { return (((t + (1u << 10)) & ((QN - 1) << 10)) | (QTID << 10)); }
constexpr u32 tag_word(u32 t) { return (t >> 8) & ((QN - 1) << 2); }

COLD void hand_over(const StreamDesc &s, u32 done, u32 pushed, u32 limit, u32 initiated) {
  Q->count[0] = pushed;
  Q->count[8] = limit;
  Q->initiated = initiated;
  Q->issued = s.total;
  Q->retired = done;
  for (; done != s.total; done++) {
    Transfer &t = Q->e[done % QN];
    t.end = pushed - (s.total - 1 - done);
    t.addr = s.out;
    t.val = s.first + done + 1;
    t.rect = 0;
  }
  fence();
}

// Fast 8-bank single-page path (500 GB/s DRAM read roofline).
__attribute__((noinline)) void run_pages(const StreamDesc &s, u32 room, u32 a, u32 ndims,
                                         const u32 *dim, const s32 *delta) {
  const u32 cmd = Q->cmd, remote = Q->remote, loc = Q->local, tids = Q->outstanding, size = s.size;
  const u32 slot_step = s.slot_step ? s.slot_step : (s.depth > 1 ? size : 0);
  const u32 start = s.local, wrap = start + s.depth * slot_step;
  const u32 first = Q->count[0], last = first + s.total, port = reinterpret_cast<u32>(Q->port);
  u32 limit = Q->count[8], initiated = Q->initiated, pushed = first, done = first;
  u32 at = start + (s.depth > 1 ? (s.first % s.depth) * slot_step : 0), avail = first;
  u32 tag = QTID << 10, done_tag = QTID << 10, value = s.first, out = s.out;
  u32 idx[STREAM_MAX_DIMS], rem0 = ndims > 1 ? dim[0] : 0;
  s32 d16[STREAM_MAX_DIMS];
  for (u32 d = 0; d < ndims; d++) { idx[d] = 0; d16[d] = delta[d] >> 4; }
  const u32 step0 = static_cast<u32>(d16[0]);
  write32(cmd + 4 * AT_LEN_BE, size);
  for (;;) {
    while (done != pushed && !read32(tids + tag_word(done_tag))) {
      if (__builtin_expect(static_cast<s32>(initiated - done) <= 0, 0)) {
        u32 niu = Q->niu, buf = niu ? WRITE_BUF : READ_BUF;
        Q->count[0] = pushed;
        fence();
        u32 left = noc_left(niu, buf);
        if (noc_ctrl_busy(niu, buf) || static_cast<s32>(left - done) <= 0) break;
        initiated = left;
        fence();
        continue;
      }
      done++;
      done_tag = next_tag(done_tag);
      write32(out, ++value);
    }
    if (pushed == last) break;
    u32 stop = done + QN;
    if (static_cast<s32>(avail - pushed) <= 0) {
      if (pushed == stop) continue;
      if (!s.in) avail = last;
      else { fence(); avail = first + room + read32(s.in) - s.first; }
    }
    if (static_cast<s32>(avail - stop) < 0) stop = avail;
    if (static_cast<s32>(last - stop) < 0) stop = last;
    while (static_cast<s32>(pushed - stop) < 0) {
      write32(cmd + 4 * PACKET_TAG, tag);
      write32(remote, unit_offset(a));
      write32(remote + 8, unit_coord(port, a));
      write32(loc, at);
      own_push(cmd, pushed, limit);
      a += step0;
      if (__builtin_expect(!--rem0, 0)) {
        rem0 = dim[0];
        for (u32 d = 1; d < ndims; d++) {
          a += static_cast<u32>(d16[d]);
          if (++idx[d] < dim[d]) break;
          idx[d] = 0;
        }
      }
      tag = next_tag(tag);
      if ((at += slot_step) == wrap) at = start;
    }
  }
  hand_over(s, done - first, pushed, limit, initiated);
}

struct SState {
  StreamDesc s;
  u32 base_lo, base_hi, off, at, wrap, slot_step, bcast_bytes, room, i, avail, ndims, rem0;
  u32 dim[STREAM_MAX_DIMS], idx[STREAM_MAX_DIMS];
  s32 delta[STREAM_MAX_DIMS];
  u32 cred_at, cred_target;

  inline __attribute__((always_inline)) void advance_credit() {
    cred_at += 16;
    if (cred_at == s.cred + s.depth * 16) { cred_at = s.cred; cred_target += s.peers; }
  }
};

COLD void stream_multi(const StreamDesc *args, u32 n) {
  SState ss[STREAM_MAX_N];
  if (n > STREAM_MAX_N) n = STREAM_MAX_N;
  u32 active = 0;
  for (u32 k = 0; k < n; k++) {
    auto &st = ss[k];
    st.s = args[k];
    st.i = st.avail = 0;
    if (!st.s.total) continue;
    active++;
    if (st.s.peers) {
      st.cred_at = st.s.cred + (st.s.first % st.s.depth) * 16;
      st.cred_target = (st.s.first / st.s.depth) * st.s.peers;
    }
    if (st.s.flags & STREAM_PEER) continue;
    st.base_lo = read32(st.s.buf_ptr);
    st.base_hi = read32(st.s.buf_ptr + 4);
    st.off = st.s.off;
    u32 rows = st.s.rows > 1 ? st.s.rows : 1;
    u32 slot_bytes = rows > 1 ? rows * st.s.l1_stride : st.s.size;
    st.slot_step = st.s.slot_step ? st.s.slot_step : (st.s.depth > 1 ? slot_bytes : 0);
    st.bcast_bytes = rows > 1 ? rows * st.s.size : st.s.size;
    st.at = st.s.local + (st.s.depth > 1 ? (st.s.first % st.s.depth) * st.slot_step : 0);
    st.wrap = st.s.local + st.s.depth * st.slot_step;
    st.room = (Q->niu && !st.s.rect) ? 0u : st.s.depth;
    st.ndims = init_odometer(st.s, st.dim, st.idx, st.delta, nullptr);
    st.rem0 = st.ndims > 1 ? st.dim[0] - st.idx[0] : 0;
  }
  while (active) {
    q_retire();
    for (u32 k = 0; k < n; k++) {
      auto &st = ss[k];
      if (st.i == st.s.total) continue;
      if (st.s.flags & STREAM_PEER) {
        if (static_cast<s32>(st.avail - st.i) <= 0) {
          fence();
          st.avail = st.s.in ? read32(st.s.in) - st.s.first : st.s.total;
          if (static_cast<s32>(st.avail - st.i) <= 0) continue;
        }
        u32 stop = static_cast<s32>(st.s.total - st.avail) < 0 ? st.s.total : st.avail;
        while (st.i < stop) {
          noc_atomic_inc((st.s.rect >> 24) & 1u, st.cred_at, st.s.rect & 0xFFFu);
          st.advance_credit();
          st.i++;
        }
        if (st.i == st.s.total) active--;
        continue;
      }
      if (Q->issued - Q->retired == QN) continue;
      if (static_cast<s32>(st.avail - st.i) <= 0) {
        fence();
        st.avail = (st.s.in ? read32(st.s.in) - st.s.first : st.s.total) + st.room;
        if (static_cast<s32>(st.avail - st.i) <= 0) continue;
      }
      if (st.s.peers) {
        fence();
        if (static_cast<s32>(read32(st.cred_at) - st.cred_target) < 0) continue;
        st.advance_credit();
      }
      u32 tid = QTID + Q->issued % QN;
      u32 lo = st.base_lo + st.off, hi = st.base_hi + (lo < st.base_lo);
      if (Q->niu && st.s.rect) {
        u32 at = st.at;
        for (u32 r = 0; r < (st.s.rows ? st.s.rows : 1); r++) {
          q_move(0, tid, lo, hi, st.s.size, at);
          lo += st.s.pitch; hi += lo < st.s.pitch; at += st.s.l1_stride;
        }
      } else if (st.s.rows > 1) {
        issue_2d(tid, lo, hi, st.s.size, st.s.rows, st.s.pitch, st.at, st.s.l1_stride);
      } else {
        issue_1d(tid, lo, hi, st.at, st.s.size);
      }
      q_finish(st.s.out, st.s.first + st.i + 1, st.s.rect, st.at, st.bcast_bytes);
      st.i++;
      if ((st.at += st.slot_step) == st.wrap) st.at = st.s.local;
      st.off += static_cast<u32>(st.delta[0]);
      if (__builtin_expect(!--st.rem0, 0)) {
        st.rem0 = st.dim[0];
        for (u32 d = 1; d < st.ndims; d++) {
          st.off += static_cast<u32>(st.delta[d]);
          if (++st.idx[d] < st.dim[d]) break;
          st.idx[d] = 0;
        }
      }
      if (st.i == st.s.total) active--;
    }
  }
}

}  // namespace

extern "C" COLD void stream(const StreamDesc *arg, u32 n) {
  if (!n) return;
  if (n == 1) {
    StreamDesc s = *arg;
    if (!s.total) return;
    if (!s.in && !s.flags && !s.peers && s.total == 1 && s.rows <= 1) {
      u32 at = s.local + (s.depth > 1 ? (s.first % s.depth) * (s.slot_step ? s.slot_step : s.size) : 0);
      u32 base = read32(s.buf_ptr), lo = base + s.off, hi = read32(s.buf_ptr + 4) + (lo < base);
      q_wait_slot();
      u32 tid = QTID + Q->issued % QN;
      if (s.rect && Q->niu) q_move(0, tid, lo, hi, s.size, at);
      else issue_1d(tid, lo, hi, at, s.size);
      q_finish(s.out, s.first + 1, s.rect, at, s.size);
      return;
    }
    if (!(s.flags & STREAM_PEER) && s.rows <= 1 && !s.rect && !s.phase && Q->banks == 8) {
      u32 room = Q->niu ? 0u : s.depth;
      u32 base = read32(s.buf_ptr), lo = base + s.off, hi = read32(s.buf_ptr + 4) + (lo < base);
      u32 slot_step = s.slot_step ? s.slot_step : (s.depth > 1 ? s.size : 0);
      u32 dim[STREAM_MAX_DIMS], idx[STREAM_MAX_DIMS], step_or;
      s32 delta[STREAM_MAX_DIMS];
      u32 ndims = init_odometer(s, dim, idx, delta, &step_or);
      if (static_cast<s32>(hi) < 0 && s.size && s.size <= 4096 && !(4096 % s.size) &&
          !(((lo ^ s.local) | s.size | step_or | slot_step) & Q->align) &&
          !((lo | step_or) & (s.size - 1))) {
        drain();
        run_pages(s, room, (lo >> 4) | (hi << 28), ndims, dim, delta);
        return;
      }
    }
  }
  stream_multi(arg, n);
}
