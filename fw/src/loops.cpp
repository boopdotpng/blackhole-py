// FW_STREAM hot paths (compiled without -ffixed-* for full RV32 register file; worker.cpp saves/restores t1..t6).
#include "noc.hpp"

namespace {

// Both paths walk the same dimensions. The page loop counts 16-byte units, the general loop bytes.
struct Odometer {
  u32 ndims, remaining, dim[STREAM_MAX_DIMS], idx[STREAM_MAX_DIMS], delta[STREAM_MAX_DIMS];

  template <u32 Shift = 0> u32 init(const StreamDesc &s) {
    ndims = 1 + ((s.flags >> 8) & 7u);
    if (ndims == 1) {
      remaining = 0;  // No carry before the end of a 32-bit stream.
      delta[0] = static_cast<s32>(s.step) >> Shift;
      return s.step;
    }
    const auto *dims = reinterpret_cast<const u32 *>(s.dims_ptr);
    u32 phase = s.phase, rewind = 0, steps = 0;
    for (u32 d = 0; d < ndims; d++) {
      dim[d] = dims[2 * d];
      idx[d] = phase % dim[d];
      phase /= dim[d];
      u32 step = dims[2 * d + 1];
      delta[d] = static_cast<s32>(step - rewind) >> Shift;
      rewind = dim[d] * step;
      steps |= step;
    }
    remaining = dim[0] - idx[0];
    return steps;  // Combined byte strides for the fast path's alignment test.
  }

  void advance(u32 &offset) {
    offset += delta[0];
    if (--remaining) [[likely]] return;
    remaining = dim[0];
    for (u32 d = 1; d < ndims; d++) {
      offset += delta[d];
      if (++idx[d] < dim[d]) break;
      idx[d] = 0;
    }
  }
};

__attribute__((noinline)) void push_one(u32 tid, u32 lo, u32 hi, u32 size, u32 local) {
  auto port = Q->stream;
  u32 page = (lo >> 12) | (hi << 20), within = lo & 4095u;
  if (static_cast<s32>(hi) >= 0 || within + size > 4096) [[unlikely]] {
    noc_move_tid(Q->niu, Q->niu, tid, 0, lo, hi, size, local);
    return;
  }
  port.cmd->packet_tag = tid << 10;
  port.address(page, within, local, Q->banks);
  port.cmd->at_len_be = size;
  own_push(port.cmd, *Q->own);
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
  auto port = Q->stream;
  const u32 page_step = pitch >> 12, within_step = pitch & 4095u;
  const u32 fits = 4096 - size, counter = outstanding_reg(Q->niu, tid), banks = Q->banks;
  auto fifo = *Q->own;
  u32 page = (lo >> 12) | (hi << 20), within = lo & 4095u;
  port.cmd->packet_tag = tid << 10;
  port.cmd->at_len_be = size;
  for (;;) {
    port.address(page, within, local, banks);
    if (within > fits) [[unlikely]] {
      u32 n0 = 4096 - within;
      port.cmd->at_len_be = n0;
      own_push(port.cmd, fifo);
      port.address(page + 1, 0, local + n0, banks);
      port.cmd->at_len_be = size - n0;
      own_push(port.cmd, fifo);
      port.cmd->at_len_be = size;
    } else {
      own_push(port.cmd, fifo);
    }
    if (!--rows) break;
    page += page_step;
    if ((within += within_step) >= 4096) { within -= 4096; page++; }
    local += stride;
    if (!(rows & 63u)) while (read32(counter) > 96) {}
  }
  *Q->own = fifo;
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
  if (static_cast<s32>(hi) >= 0 || size - 1 >= 128 * 4096 || ((local ^ lo) & Q->align)) [[unlikely]] {
    q_move(Q->niu, tid, lo, hi, size, local);
    return;
  }
  if (size <= 16) readback((local + size - 1) & ~3u);
  auto port = Q->stream;
  auto fifo = *Q->own;
  u32 banks = Q->banks;
  u32 page = (lo >> 12) | (hi << 20), within = lo & 4095u;
  port.cmd->packet_tag = tid << 10;
  for (;;) {
    u32 k = min_v(size, 4096u - within);
    port.address(page, within, local, banks);
    port.cmd->at_len_be = k;
    own_push(port.cmd, fifo);
    if (!(size -= k)) [[likely]] break;
    local += k; page++; within = 0;
  }
  *Q->own = fifo;
}

constexpr u32 next_tag(u32 t) { return (((t + (1u << 10)) & ((QN - 1) << 10)) | (QTID << 10)); }
constexpr u32 tag_word(u32 t) { return (t >> 8) & ((QN - 1) << 2); }

COLD void hand_over(const StreamDesc &s, u32 done, Fifo fifo, u32 initiated) {
  *Q->own = fifo;
  Q->initiated = initiated;
  Q->issued = s.total;
  Q->retired = done;
  for (; done != s.total; done++) {
    Transfer &t = Q->e[done % QN];
    t.end = fifo.pushed - (s.total - 1 - done);
    t.addr = s.out;
    t.val = s.first + done + 1;
    t.rect = 0;
  }
  fence();
}

// Fast 8-bank single-page path (500 GB/s DRAM read roofline).
__attribute__((noinline)) void run_pages(const StreamDesc &s, u32 room, u32 a, Odometer &walk) {
  auto port = Q->stream;
  const u32 tids = Q->outstanding, size = s.size;
  const u32 slot_step = s.slot_step ? s.slot_step : (s.depth > 1 ? size : 0);
  const u32 start = s.local, wrap = start + s.depth * slot_step;
  auto fifo = *Q->own;
  auto &pushed = fifo.pushed;
  const u32 first = pushed, last = first + s.total;
  u32 initiated = Q->initiated, done = first;
  u32 at = start + (s.depth > 1 ? (s.first % s.depth) * slot_step : 0), avail = first;
  u32 tag = QTID << 10, done_tag = QTID << 10, value = s.first, out = s.out;
  port.cmd->at_len_be = size;
  for (;;) {
    while (done != pushed && !read32(tids + tag_word(done_tag))) {
      if (!before(done, initiated)) [[unlikely]] {
        fence();
        u32 left = pushed - (16u - own_free(port.cmd));
        if ((port.cmd->cmd_ctrl & 1u) || !before(done, left)) break;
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
    if (!before(pushed, avail)) {
      if (pushed == stop) continue;
      if (!s.in) avail = last;
      else { fence(); avail = first + room + read32(s.in) - s.first; }
    }
    if (before(avail, stop)) stop = avail;
    if (before(last, stop)) stop = last;
    while (before(pushed, stop)) {
      port.cmd->packet_tag = tag;
      port.remote->lo = unit_offset(a);
      port.remote->coord = unit_coord(Q->port, a);
      port.local->lo = at;
      own_push(port.cmd, fifo);
      walk.advance(a);
      tag = next_tag(tag);
      if ((at += slot_step) == wrap) at = start;
    }
  }
  hand_over(s, done - first, fifo, initiated);
}

struct StreamState {
  StreamDesc s;
  u32 base_lo, base_hi, off, at, wrap, slot_step, bcast_bytes, room, i, avail;
  Odometer walk;
  u32 cred_at, cred_target;

  void advance_credit() {
    cred_at += 16;
    if (cred_at == s.cred + s.depth * 16) { cred_at = s.cred; cred_target += s.peers; }
  }
};

COLD void stream_multi(const StreamDesc *args, u32 n) {
  StreamState ss[STREAM_MAX_N];
  if (n > STREAM_MAX_N) n = STREAM_MAX_N;
  u32 active = 0;
  for (u32 k = 0; k < n; k++) {
    auto &st = ss[k];
    st.s = args[k];
    const auto &s = st.s;
    st.i = st.avail = 0;
    if (!s.total) continue;
    active++;
    if (s.peers) {
      st.cred_at = s.cred + (s.first % s.depth) * 16;
      st.cred_target = (s.first / s.depth) * s.peers;
    }
    st.room = 0;
    if (s.flags & STREAM_PEER) continue;
    st.base_lo = read32(s.buf_ptr);
    st.base_hi = read32(s.buf_ptr + 4);
    st.off = s.off;
    u32 rows = max_v(s.rows, 1u);
    u32 slot_bytes = rows > 1 ? rows * s.l1_stride : s.size;
    st.slot_step = s.slot_step ? s.slot_step : (s.depth > 1 ? slot_bytes : 0);
    st.bcast_bytes = rows * s.size;
    st.at = s.local + (s.depth > 1 ? (s.first % s.depth) * st.slot_step : 0);
    st.wrap = s.local + s.depth * st.slot_step;
    st.room = (Q->niu && !s.rect) ? 0u : s.depth;
    st.walk.init(s);
  }
  while (active) {
    q_retire();
    for (u32 k = 0; k < n; k++) {
      auto &st = ss[k];
      const auto &s = st.s;
      if (st.i == s.total) continue;
      bool peer = s.flags & STREAM_PEER;
      if (!peer && Q->issued - Q->retired == QN) continue;
      if (!before(st.i, st.avail)) {
        fence();
        st.avail = (s.in ? read32(s.in) - s.first : s.total) + st.room;
        if (!before(st.i, st.avail)) continue;
      }
      if (peer) {
        u32 stop = before(s.total, st.avail) ? s.total : st.avail;
        while (st.i < stop) {
          noc_atomic_inc((s.rect >> 24) & 1u, st.cred_at, s.rect & 0xFFFu);
          st.advance_credit();
          st.i++;
        }
        if (st.i == s.total) active--;
        continue;
      }
      if (s.peers) {
        fence();
        if (before(read32(st.cred_at), st.cred_target)) continue;
        st.advance_credit();
      }
      u32 tid = QTID + Q->issued % QN;
      u32 lo = st.base_lo + st.off, hi = st.base_hi + (lo < st.base_lo);
      if (Q->niu && s.rect) {
        u32 at = st.at;
        for (u32 r = 0; r < (s.rows ? s.rows : 1); r++) {
          q_move(0, tid, lo, hi, s.size, at);
          lo += s.pitch; hi += lo < s.pitch; at += s.l1_stride;
        }
      } else if (s.rows > 1) {
        issue_2d(tid, lo, hi, s.size, s.rows, s.pitch, st.at, s.l1_stride);
      } else {
        issue_1d(tid, lo, hi, st.at, s.size);
      }
      q_finish(s.out, s.first + st.i + 1, s.rect, st.at, st.bcast_bytes);
      st.i++;
      if ((st.at += st.slot_step) == st.wrap) st.at = s.local;
      st.walk.advance(st.off);
      if (st.i == s.total) active--;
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
      Odometer walk;
      u32 step_or = walk.init<4>(s);
      if (static_cast<s32>(hi) < 0 && s.size && s.size <= 4096 && !(4096 % s.size) &&
          !(((lo ^ s.local) | s.size | step_or | slot_step) & Q->align) &&
          !((lo | step_or) & (s.size - 1))) {
        drain();
        run_pages(s, room, (lo >> 4) | (hi << 28), walk);
        return;
      }
    }
  }
  stream_multi(arg, n);
}
