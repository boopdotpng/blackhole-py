// The calls that loop: FW_DMA2D, FW_INDEXED and FW_STREAM (hw.h). Compiled with every register; lib.c's entries save t1..t6.
#include "lib.h"

// Slots that can be issued: what the consumer (or producer) and, for a multicast, the slowest peer allow.
INLINE u32 stream_avail(const Stream *s, u32 room) {
  fence();
  u32 n = read32(s->in) - s->first;
  for (u32 p = 0, a = s->cred; p < s->peers; p++, a += 16)
    if (p != s->self) { u32 c = read32(a); if ((int)(c - n) < 0) n = c; }
  return n + room;
}

// Anything but aligned DRAM: a call per slot.
static COLD void stream_slow(const Stream *s, u32 room) {
  for (u32 i = 0; i < s->total; i++) {
    while ((int)(stream_avail(s, room) - i) <= 0) q_retire();
    fw_share(s->buf_ptr, s->off + (s->table ? ((const u32 *)s->table)[i] : i * s->step), s->local + (s->first + i) % s->depth * s->size, s->size,
             s->out, s->first + i + 1, s->rect);
  }
}

// Put the last transfers, still in flight, in the queue.
static COLD void hand_over(const Stream *s, u32 done, u32 pushed, u32 limit, u32 initiated, const u32 *end) {
  Q->count[0] = pushed;
  Q->count[8] = limit;
  Q->initiated = initiated;
  Q->issued = s->total;
  Q->retired = done;
  for (; done != s->total; done++) {
    Transfer *t = &Q->e[done % QN];
    t->end = end ? end[done % QN] : pushed - (s->total - 1 - done);
    t->addr = s->out;
    t->val = s->first + done + 1;
    t->rect = 0;
  }
  fence();
}

// The loop for aligned DRAM slots.
#define NEXT_TAG(t) ((((t) + (1 << 10)) & (QN - 1) << 10) | QTID << 10)
#define TAG_WORD(t) ((t) >> 8 & (QN - 1) << 2)  // byte offset of the tag's word in an array of QN
static COLD void run(const Stream *s, u32 room, u32 page, u32 within) {
  const u32 cmd = Q->cmd, remote = Q->remote, loc = Q->local, tids = Q->outstanding, size = s->size, total = s->total;
  const u32 page_step = s->step >> 12, within_step = s->step & 4095, start = s->local, wrap = start + s->depth * size;
  u32 pushed = Q->count[0], limit = Q->count[8], initiated = Q->initiated, end[QN], i = 0, done = 0, at = start + s->first % s->depth * size, avail = 0, len = 0;
  u32 tag = QTID << 10, done_tag = QTID << 10, page0 = page, within0 = within;
#define END(t) (*(u32 *)((u32)end + TAG_WORD(t)))
  for (;;) {
    // publish the slots that are complete, in order
    while (done != i && !read32(tids + TAG_WORD(done_tag))) {
      if (__builtin_expect((int)(initiated - END(done_tag)) < 0, 0)) {  // the counter may have been read before the requests got there
        u32 niu = Q->niu, buf = niu ? WRITE_BUF : READ_BUF;
        Q->count[0] = pushed;
        fence();
        u32 left = noc_left(niu, buf);
        if (noc_ctrl_busy(niu, buf) || (int)(left - END(done_tag)) < 0) break;
        initiated = left;
        fence();
        continue;
      }
      done_tag = NEXT_TAG(done_tag);
      done++;
      if (s->rect) fw_bcast(start + (s->first + done - 1) % s->depth * size, size, s->rect, s->out, s->first + done);
      else write32(s->out, s->first + done);
    }
    if (i == total) {
      if (!s->rect || done == i) break;
      continue;
    }
    u32 stop = done + QN;
    if ((int)(avail - i) <= 0) {
      if (i == stop) continue;
      avail = stream_avail(s, room);
    }
    if ((int)(avail - stop) < 0) stop = avail;
    if ((int)(total - stop) < 0) stop = total;
    // issue every slot there is room for
    while ((int)(i - stop) < 0) {
      if (s->table) {
        u32 o = within0 + ((const u32 *)s->table)[i];
        page = page0 + (o >> 12);
        within = o & 4095;
      }
      write32(cmd + 4 * PACKET_TAG, tag);
      u32 p = page, w = within, left = size, dst = at;
      for (;;) {
        u32 k = MIN(left, 4096 - w);
        write32(remote, dram_offset(p) + w);
        write32(remote + 8, DRAM_COORD(p));
        write32(loc, dst);
        if (k != len) write32(cmd + 4 * AT_LEN_BE, len = k);
        own_push(cmd, &pushed, &limit);
        if (__builtin_expect(!(left -= k), 1)) break;
        dst += k;
        p++;
        w = 0;
      }
      END(tag) = pushed;
      tag = NEXT_TAG(tag);
      i++;
      page += page_step;
      if ((within += within_step) >= 4096) { within -= 4096; page++; }
      if ((at += size) == wrap) at = start;
    }
  }
  hand_over(s, done, pushed, limit, initiated, end);
}

// The same for the common case, where the RISC's own time matters most: every slot lies in one DRAM page, so it is one request, a
// slot's last push is the first push + its index, and the length never changes. `a` is the DRAM address in 16 B units (32 bits
// reach 64 GiB). About 40 instructions to issue a slot and 12 to publish it.
static __attribute__((noinline)) void run_pages(const Stream *s, u32 room, u32 a) {
  const u32 cmd = Q->cmd, remote = Q->remote, loc = Q->local, tids = Q->outstanding, size = s->size, step = s->step >> 4;
  const u32 start = s->local, wrap = start + s->depth * size, first = Q->count[0], last = first + s->total, port = (u32)Q->port;
  u32 limit = Q->count[8], initiated = Q->initiated, pushed = first, done = first, at = start + s->first % s->depth * size, avail = first;
  u32 tag = QTID << 10, done_tag = QTID << 10, value = s->first, out = s->out;
  write32(cmd + 4 * AT_LEN_BE, size);
  for (;;) {
    while (done != pushed && !read32(tids + TAG_WORD(done_tag))) {
      if (__builtin_expect((int)(initiated - done) <= 0, 0)) {  // as in run()
        u32 niu = Q->niu, buf = niu ? WRITE_BUF : READ_BUF;
        Q->count[0] = pushed;
        fence();
        u32 left = noc_left(niu, buf);
        if (noc_ctrl_busy(niu, buf) || (int)(left - done) <= 0) break;
        initiated = left;
        fence();
        continue;
      }
      done++;
      done_tag = NEXT_TAG(done_tag);
      write32(out, ++value);
    }
    if (pushed == last) break;
    u32 stop = done + QN;
    if ((int)(avail - pushed) <= 0) {
      if (pushed == stop) continue;
      fence();
      avail = first + room + read32(s->in) - s->first;
    }
    if ((int)(avail - stop) < 0) stop = avail;
    if ((int)(last - stop) < 0) stop = last;
    while ((int)(pushed - stop) < 0) {
      write32(cmd + 4 * PACKET_TAG, tag);
      write32(remote, unit_offset(a));
      write32(remote + 8, unit_coord(port, a));
      write32(loc, at);
      own_push(cmd, &pushed, &limit);
      a += step;
      tag = NEXT_TAG(tag);
      if ((at += size) == wrap) at = start;
    }
  }
  hand_over(s, done - first, pushed, limit, initiated, 0);
}

COLD void stream(const Stream *arg) {
  Stream s;  // a copy in private RAM: 2 cycles a load, and a fence doesn't cost it a refetch
  for (u32 i = 0; i < sizeof(s) / 4; i++) {
    ((u32 *)&s)[i] = ((const u32 *)arg)[i];
    __asm__ volatile("" ::: "memory");  // not a memcpy call
  }
  u32 room = Q->niu ? 0 : s.depth, base = read32(s.buf_ptr), lo = base + s.off, hi = read32(s.buf_ptr + 4) + (lo < base);
  if (!s.total) return;
  if ((int)hi >= 0 || ((lo ^ s.local) | s.size | s.step) & Q->align || s.size - 1 >= 128 * 4096) { stream_slow(&s, room); return; }
  drain();
  // no slot crosses a page: the size divides it, and every slot starts at a multiple of the size
  if (!s.table && !s.rect && !(4096 % s.size) && !((lo | s.step) & (s.size - 1))) run_pages(&s, room, lo >> 4 | hi << 28);
  else run(&s, room, (lo >> 12) | (hi << 20), lo & 4095);
}

// ---- rows, gather and scatter ----

// Push one request of the queue's kind for `size` bytes of a DRAM page (or, slowly, anything else), on the tid last tagged.
static __attribute__((noinline)) void push_one(u32 tid, u32 lo, u32 hi, u32 size, u32 local) {
  u32 cmd = Q->cmd, page = (lo >> 12) | (hi << 20), within = lo & 4095;
  if (__builtin_expect((int)hi >= 0 || within + size > 4096, 0)) { noc_move_tid(Q->niu, Q->niu, tid, 0, lo, hi, size, local); return; }
  write32(cmd + 4 * PACKET_TAG, tid << 10);
  write32(Q->remote, dram_offset(page) + within);
  write32(Q->remote + 8, DRAM_COORD(page));
  write32(Q->local, local);
  write32(cmd + 4 * AT_LEN_BE, size);
  own_push(cmd, &Q->count[0], &Q->count[8]);
}

// Stage a batch of short writes with space for each row's mod-16 shift. The FIFO captures
// the registers on each push, so only reusing the stage requires a drain.
static COLD void write_rows(u32 tid, u32 lo, u32 hi, u32 size, u32 rows, u32 pitch, u32 local, u32 stride) {
  u32 step = (size + 15 + 15) & ~15u, batch = MIN(16u, WRITE_STAGE_SIZE / step);
  while (rows) {
    wait_stage();
    Q->stage_tid = tid;
    u32 n = MIN(rows, batch);
    rows -= n;
    for (u32 slot = WRITE_STAGE; n; n--, slot += step) {
      u32 at = slot + (lo & 15);
      if (size == 4 && !((at | local) & 3)) write32(at, read32(local));
      else copy_l1(at, local, size);
      readback((at + size - 1) & ~3u);
      fence();
      push_one(tid, lo, hi, size, at);
      lo += pitch;
      hi += lo < pitch;
      local += stride;
    }
  }
}

// `rows` DRAM rows of 0 < size <= 4096 bytes, `pitch` apart in DRAM from lo/hi and `stride` apart in L1 from `local`. A row
// crossing a 4 KiB page goes as two requests. At most 96 + 2 x 64 of them are in flight on the tid: its counter has 8 bits.
static void dram_rows(u32 tid, u32 lo, u32 hi, u32 size, u32 rows, u32 pitch, u32 local, u32 stride) {
  const u32 cmd = Q->cmd, remote = Q->remote, loc = Q->local, page_step = pitch >> 12, within_step = pitch & 4095, fits = 4096 - size;
  const u32 counter = OUTSTANDING(Q->niu, tid);
  u32 pushed = Q->count[0], limit = Q->count[8], page = (lo >> 12) | (hi << 20), within = lo & 4095;
  write32(cmd + 4 * PACKET_TAG, tid << 10);
  write32(cmd + 4 * AT_LEN_BE, size);
  for (;;) {
    write32(remote, dram_offset(page) + within);
    write32(remote + 8, DRAM_COORD(page));
    write32(loc, local);
    if (__builtin_expect(within > fits, 0)) {
      u32 n0 = 4096 - within;
      write32(cmd + 4 * AT_LEN_BE, n0);
      own_push(cmd, &pushed, &limit);
      write32(remote, dram_offset(page + 1));
      write32(remote + 8, DRAM_COORD(page + 1));
      write32(loc, local + n0);
      write32(cmd + 4 * AT_LEN_BE, size - n0);
      own_push(cmd, &pushed, &limit);
      write32(cmd + 4 * AT_LEN_BE, size);
    } else own_push(cmd, &pushed, &limit);
    if (!--rows) break;
    page += page_step;
    if ((within += within_step) >= 4096) { within -= 4096; page++; }
    local += stride;
    if (!(rows & 63)) while (read32(counter) > 96) {}
  }
  Q->count[0] = pushed;
  Q->count[8] = limit;
}

// 2D async DMA: `rows` rows of `size` bytes, `pitch` apart in DRAM from off and `stride` apart in L1 from local, each row
// clipped to [0, limit) of the buffer (0xFFFFFFFF: no limit), described by `u32 desc[5] = {size, rows, pitch, stride, limit}`
// (in the kernel's .rodata). A 0 size or rows takes dyn_size / dyn_rows.
// Bit 31 of stride marks a packed, fixed-size read followed by multicast.
// In that case dyn_rows carries rect_niu, and q_retire publishes the flag.
void dma2d(u32 buf_ptr, u32 off, u32 local, const u32 *d, u32 post_addr, u32 post_val, u32 dyn_rows, u32 dyn_size) {
  u32 niu = Q->niu, size = d[0] ? d[0] : dyn_size, rows = d[1] ? d[1] : dyn_rows, pitch = d[2], stride = d[3], limit = d[4];
  u32 rect = stride >> 31 ? dyn_rows : 0, dst = local, bytes = rows * size;
  stride &= 0x7fffffffu;
  q_wait_slot();
  u32 tid = QTID + Q->issued % QN, base_lo = read32(buf_ptr), base_hi = read32(buf_ptr + 4);
  // Only batch fully in-bounds rows. The per-row loop clips any remaining tail.
  u32 fast = limit == 0xFFFFFFFFu ? rows
           : off < limit && size <= limit - off ? MIN(rows, (pitch ? (limit - off - size) / pitch : rows) + 1) : 0;
  if (fast && size) {
    u32 lo = base_lo + off, hi = base_hi + (lo < off);
    if (pitch == size && stride == size) q_move(niu, tid, lo, hi, fast * size, local);
    else if ((hi >> 31) && size <= 4096 && (!niu || size > 16) && !(((local ^ lo) | (pitch ^ stride)) & (niu ? 15 : 63)))
      dram_rows(tid, lo, hi, size, fast, pitch, local, stride);
    else if ((hi >> 31) && niu && size <= WRITE_STAGE_SIZE / 2 - 16)
      write_rows(tid, lo, hi, size, fast, pitch, local, stride);
    else fast = 0;
    local += fast * stride; off += fast * pitch; rows -= fast;
  }
  for (; rows; rows--, off += pitch, local += stride) {
    u32 n = limit == 0xFFFFFFFFu ? size : MIN(size, off < limit ? limit - off : 0);
    if (!n) continue;
    u32 lo = base_lo + off, hi = base_hi + (lo < off);
    q_move(niu, tid, lo, hi, n, local);
  }
  q_finish(post_addr, post_val, rect, dst, bytes);
}

static __attribute__((noinline)) void copy_el(u32 dst, u32 src, u32 item) {
  u32 v = !src ? 0 : item == 4 ? read32(src) : item == 2 ? *(volatile unsigned short *)src : read8(src);
  if (item == 4) write32(dst, v);
  else if (item == 2) *(volatile unsigned short *)dst = (unsigned short)v;
  else write8(dst, v);
}

// Indexed gather (BRISC): 16 64 B lines of `scratch` are a ring of 4 groups of up to 4 lines, each group on its own tid (GTID+),
// so reads stay in flight while the elements of earlier groups are copied out. Consecutive elements of one line share its read.
#define GTID 4
static void gather(u32 lo0, u32 hi0, const u32 *offs, u32 local, u32 count, u32 item, u32 limit, u32 scratch) {
  const u32 cmd = Q->cmd, port = (u32)Q->port, dram = hi0 >> 31, last = limit - item;  // offsets <= last fit
  u32 at[4][16], n[4], end[4], i = 0, issued = 0, done = 0, pushed = Q->count[0], left_cap = Q->count[8], initiated = pushed;
  if (item > limit) count = 0;
  write32(cmd + 4 * AT_LEN_BE, 64);
  while (i < count || done != issued) {
    if (i < count && issued - done < 4) {
      u32 g = issued++ & 3, *slot = at[g], *stop = slot + 16, buf = scratch + g * 256 - 64, buf_end = buf + 256, prev = 1;
      write32(cmd + 4 * PACKET_TAG, (GTID + g) << 10);
      for (; i < count && slot != stop; i++) {
        u32 off = offs[i], lo = lo0 + off, line = lo >> 6;
        if (__builtin_expect(off > last, 0)) { *slot++ = 0; continue; }
        if (line != prev) {
          if (buf == buf_end) break;
          buf += 64;
          prev = line;
          u32 hi = hi0 + (lo < off);
          if (__builtin_expect(dram, 1)) {
            u32 a = line << 2 | hi << 28;
            write32(cmd + 4 * TARG_LO, unit_offset(a));
            write32(cmd + 4 * TARG_COORD, unit_coord(port, a));
            write32(cmd + 4 * RET_LO, buf);
            own_push(cmd, &pushed, &left_cap);
          } else {
            Q->count[0] = pushed; Q->count[8] = left_cap;
            noc_move_tid(0, 0, GTID + g, 0, line << 6, hi, 64, buf);
            pushed = Q->count[0]; left_cap = Q->count[8];
          }
        }
        *slot++ = buf + (lo & 63);
      }
      n[g] = slot - at[g];
      end[g] = pushed;
    } else {
      u32 g = done++ & 3, *slot = at[g], *stop = slot + n[g];
      Q->count[0] = pushed;
      while ((int)(initiated - end[g]) < 0) {
        fence();
        u32 left = noc_left(0, READ_BUF);
        if (!noc_ctrl_busy(0, READ_BUF)) initiated = left;
      }
      wait_zero(OUTSTANDING(0, GTID + g));
      if (item == 4) for (; slot != stop; local += 4) { u32 p = *slot++; write32(local, p ? read32(p) : 0); }
      else for (; slot != stop; local += item) copy_el(local, *slot++, item);
    }
  }
  Q->count[0] = pushed;
  Q->count[8] = left_cap;
}

// Indexed scatter (NCRISC): elements are staged 16 at a time in WRITE_STAGE (16 x 32 B), at their DRAM address's offset mod 16.
static COLD void scatter(u32 lo0, u32 hi0, const u32 *offs, u32 local, u32 count, u32 item, u32 limit, u32 tid) {
  for (u32 i = 0; i < count; i++, local += item) {
    u32 off = offs[i], lo = lo0 + off, at = WRITE_STAGE + (i & 15) * 32 + (lo & 15);
    if (!(i & 15)) wait_stage();
    if (off >= limit || item > limit - off) continue;
    copy_el(at, local, item);
    readback(at & ~3u);
    fence();
    push_one(tid, lo, hi0 + (lo < off), item, at);
    Q->stage_tid = tid;
  }
}

// offs_l1 holds u32[count] DRAM byte offsets (0xFFFFFFFF = masked: gathers 0, scatters nothing); spec = count | (item << 16), the
// items being 1, 2 or 4 bytes at multiples of their size.
void indexed(u32 buf_ptr, u32 offs_l1, u32 local_l1, u32 spec, u32 limit, u32 scratch, u32 post_addr, u32 post_val) {
  u32 lo = read32(buf_ptr), hi = read32(buf_ptr + 4), count = spec & 0xFFFFu, item = spec >> 16;
  q_wait_slot();
  if (Q->niu) scatter(lo, hi, (const u32 *)offs_l1, local_l1, count, item, limit, QTID + Q->issued % QN);
  else gather(lo, hi, (const u32 *)offs_l1, local_l1, count, item, limit, scratch);
  fence();
  q_finish(post_addr, post_val, 0, 0, 0);
}
