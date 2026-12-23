// Compute queue Command Processor (CP): FIFO program cache + static 2x32 KiB worker ping-pong slots.
#include "noc.hpp"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j cp_main\n");

namespace {

inline constexpr u32 MAX_PROGS   = 256;
inline constexpr u32 BUCKET_MASK = 511;

struct CacheEntry {
  u32 id_lo, id_hi;
  u32 addr, span;
  s16 next;
  u16 pad;
};
struct CacheMeta {
  CacheEntry entries[MAX_PROGS];
  s16 buckets[BUCKET_MASK + 1];
};
static_assert(sizeof(CacheMeta) <= CP_CACHE - CP_CACHE_META);

inline CacheMeta *meta() { return reinterpret_cast<CacheMeta *>(CP_CACHE_META); }

u32 seq, target, workers, code_gen, pmc_lo, pmc_hi, pmc_active;
u32 head_idx, tail_idx, prog_count;
u32 byte_head, byte_tail, byte_used;
u64 slot_id[PROG_SLOTS];
bool slot_valid[PROG_SLOTS];
u32 running_slot;

void drain() {
  WAIT_FAST(!before(read32(CP_WORK_DONE), target));
}

void evict() {
  auto *m = meta();
  auto &old = m->entries[head_idx];
  s16 *link = &m->buckets[old.id_lo & BUCKET_MASK];
  while (*link != static_cast<s16>(head_idx)) link = &m->entries[*link].next;
  *link = old.next;
  if (old.addr < byte_head) { byte_used -= L1_SIZE - byte_head; byte_head = CP_CACHE; }
  byte_used -= old.span;
  byte_head += old.span;
  if (byte_head == L1_SIZE) byte_head = CP_CACHE;
  head_idx = (head_idx + 1) & (MAX_PROGS - 1);
  --prog_count;
}

const CacheEntry &lookup_or_fetch(const ExecPkt &ep) {
  auto *m = meta();
  s16 &head_bucket = m->buckets[ep.id_lo & BUCKET_MASK];
  for (s16 i = head_bucket; i >= 0; i = m->entries[i].next) {
    if (m->entries[i].id_lo == ep.id_lo && m->entries[i].id_hi == ep.id_hi) return m->entries[i];
  }
  u32 span = (ep.prog_bytes + 63u) & ~63u;
  u32 pad = byte_tail + span > L1_SIZE ? L1_SIZE - byte_tail : 0;
  while (prog_count == MAX_PROGS || (prog_count && byte_used + span + pad > L1_SIZE - CP_CACHE)) evict();
  if (!prog_count) { byte_head = byte_tail = CP_CACHE; pad = 0; }
  if (pad) { byte_used += pad; byte_tail = CP_CACHE; }

  u32 idx = tail_idx;
  auto &e = m->entries[idx];
  noc_read(ep.prog_lo, ep.prog_hi, 0, ep.prog_bytes, byte_tail);
  e = {ep.id_lo, ep.id_hi, byte_tail, span, head_bucket, 0};
  head_bucket = static_cast<s16>(idx);
  tail_idx = (tail_idx + 1) & (MAX_PROGS - 1);
  ++prog_count;
  byte_used += span;
  byte_tail += span;
  if (byte_tail == L1_SIZE) byte_tail = CP_CACHE;
  write32(CP_PROG_COUNT, read32(CP_PROG_COUNT) + 1);
  return e;
}

// Static 2 x 32 KiB ping-pong worker code slots: misses always load into the inactive slot with zero drains.
u32 place_code(const CacheEntry &e, u32 active, u32 &flags) {
  u64 id = (static_cast<u64>(e.id_hi) << 32) | e.id_lo;
  for (u32 s = 0; s < PROG_SLOTS; s++) {
    if (slot_valid[s] && slot_id[s] == id) {
      running_slot = s;
      return PROG_SLOT0 + s * PROG_SLOT_BYTES;
    }
  }
  u32 s = running_slot ^ 1u;
  u32 base = PROG_SLOT0 + s * PROG_SLOT_BYTES;
  for (u32 off = 0; off < e.span; off += NOC_MAX_BURST)
    broadcast_workers(base + off, e.addr + off, min_v(NOC_MAX_BURST, e.span - off), active);
  slot_id[s] = id;
  slot_valid[s] = true;
  running_slot = s;
  write32(CP_CODE_GEN, ++code_gen);
  flags |= SLOT_NEW_CODE;
  return base;
}

void exec(const u32 *packet) {
  const auto &ep = *reinterpret_cast<const ExecPkt *>(packet);
  // Inline arguments may extend past the first packet's eight payload words.
  const auto *payload = packet + offsetof(ExecPkt, payload) / sizeof(u32);
  const auto &e = lookup_or_fetch(ep);
  const auto *hdr = reinterpret_cast<const ProgramHdr *>(e.addr);
  u32 parity = ++seq & 1u;
  u32 flags = hdr->flags & (PROG_DMA_ONLY | PROG_READ_PORTS);
  u32 active = hdr->active && hdr->active < workers ? hdr->active : workers;
  u32 base = place_code(e, active, flags);

  auto *stage = reinterpret_cast<DispatchSlot *>(CP_SLOT_STAGE + parity * DISPATCH_SLOT_BYTES);
  u32 args = min_v(ep.arg_bytes, ARG_BYTES);
  if (!(ep.flags & EXEC_INDIRECT)) {
    u32 rounded = (args + 31u) & ~31u;
    for (u32 off = 0; off < rounded; off += 32) {
      #pragma clang loop unroll(full)
      for (u32 i = 0; i < 8; i++) stage->args[off / 4 + i] = payload[off / 4 + i];
    }
    args = rounded;
  } else if (args) {
    noc_read(payload[0], payload[1], 0, args, reinterpret_cast<u32>(stage->args));
  }

  #pragma clang loop unroll(full)
  for (u32 r = 0; r < 5; r++) stage->pc[r] = base + hdr->entry[r];
  stage->ctrl = min_v(hdr->ctrl, CTRL_MAX);
  stage->flags = flags;
  stage->code_gen = code_gen;
  stage->active = active;
  stage->pmc_lo = pmc_lo;
  stage->pmc_hi = pmc_hi;
  if (pmc_lo | pmc_hi) pmc_active = active;
  pmc_lo = pmc_hi = 0;

  u32 go = CP_GO_STAGE + parity * 16 + (STEP_EPOCH & 15u);
  write32(go, 0x80000000u | (seq << 1) | parity);
  readback(go);

  broadcast_workers(DISPATCH_SLOT0 + parity * DISPATCH_SLOT_BYTES, reinterpret_cast<u32>(stage), SLOT_ARGS + args, active);

  // Arm STEP_EPOCH on MCAST_BUF (RET_COORD, CTRL, BRCST_EXCLUDE, PACKET_TAG stay set from slot push).
  auto *c = cmd_buf(0, MCAST_BUF);
  c->set_range(go, STEP_EPOCH, 4);
  noc_room(0, MCAST_BUF, 1);
  drain();
  c->cmd_ctrl = 1;
  Q->fifo[0][MCAST_BUF].commit(1);
  target += (active + GRID_ROWS - 1) / GRID_ROWS;
  write32(STEP_EPOCH, read32(go));
}

void packet(const u32 *p) {
  if (pmc_active) {
    WAIT_FAST(read32(CP_PMC_DONE) == pmc_active);
    if (p[0] == PKT_TIMESTAMP) queue_packet(p, CP_SCRATCH);
    write32(CP_PMC_DONE, 0);
    fence();
    broadcast_workers(PMC_RELEASE, CP_PMC_RELEASE, 4, pmc_active);
    pmc_active = 0;
    if (p[0] == PKT_TIMESTAMP) return;
  }
  if (p[0] == PKT_EXEC) return exec(p);
  if (p[0] != PKT_WAIT) drain();
  if (p[0] == PKT_TIMESTAMP) { pmc_lo = p[4]; pmc_hi = p[5]; }
  queue_packet(p, CP_SCRATCH);
}

}  // namespace

extern "C" NORETURN cp_main() {
  configure_csr(0);
  invalidate_icache();
  dram_banks = bank_count();
  noc_init(0);
  u32 right = noc_coord(0) & 63u;
  workers = (right - 2) * GRID_ROWS - 2;
  seq = target = code_gen = pmc_lo = pmc_hi = pmc_active = 0;
  head_idx = tail_idx = prog_count = 0;
  byte_head = byte_tail = CP_CACHE;
  byte_used = 0;
  running_slot = 0;
  for (u32 s = 0; s < PROG_SLOTS; s++) { slot_valid[s] = false; slot_id[s] = 0; }
  for (u32 i = 0; i <= BUCKET_MASK; i++) meta()->buckets[i] = -1;
  write32(CP_PMC_DONE, 0);
  write32(CP_PMC_RELEASE, 1);
  write32(CP_CODE_GEN, 0);
  write32(CP_PROG_COUNT, 0);
  write32(CP_WORK_DONE, 0);
  write32(QUEUE_ABI, FW_ABI_VERSION);
  queue_run(CP_RING, CP_CMDBUF_STAGE, CP_CMDBUF_CHUNK, packet);
}
