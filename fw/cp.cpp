// Compute queue Command Processor (CP): FIFO program cache + static 2x32 KiB worker ping-pong slots.
#include "noc.hpp"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j cp_main\n");

namespace {

// CP-local FIFO. A cache hit never changes eviction order. Images must be
// contiguous, so charge any tail padding until the first wrapped entry leaves.
struct ProgramCache {
  static constexpr u32 Capacity = 256, Buckets = 512;
  struct Entry { u32 id_lo, id_hi, addr; u16 span, next; };
  static_assert(PROG_SLOT_BYTES <= UINT16_MAX && sizeof(Entry) == 16);
  Entry entries[Capacity];
  u16 buckets[Buckets];
  u32 head, tail, count, byte_head, byte_tail, used;

  void reset() {
    for (auto &b : buckets) b = Capacity;
    head = tail = count = used = 0;
    byte_head = byte_tail = CP_CACHE;
  }

  void evict() {
    const Entry &old = entries[head];
    u16 *link = &buckets[old.id_lo % Buckets];
    while (*link != static_cast<u16>(head)) link = &entries[*link].next;
    *link = old.next;
    if (old.addr < byte_head) used -= L1_SIZE - byte_head;
    used -= old.span;
    byte_head = old.addr + old.span;
    if (byte_head == L1_SIZE) byte_head = CP_CACHE;
    head = (head + 1) % Capacity;
    --count;
  }

  const Entry &lookup(const ExecPkt &p, auto fetch) {
    auto &bucket = buckets[p.id_lo % Buckets];
    for (u32 i = bucket; i < Capacity; i = entries[i].next) {
      const Entry &e = entries[i];
      if (e.id_lo == p.id_lo && e.id_hi == p.id_hi) return e;
    }
    const u32 span = (p.prog_bytes + 63u) & ~63u;
    u32 pad = byte_tail + span > L1_SIZE ? L1_SIZE - byte_tail : 0;
    while (count == Capacity || (count && used + span + pad > L1_SIZE - CP_CACHE)) evict();
    if (!count) { byte_head = byte_tail = CP_CACHE; pad = 0; }
    if (pad) { used += pad; byte_tail = CP_CACHE; }
    fetch(byte_tail);
    Entry &e = entries[tail];
    e = {p.id_lo, p.id_hi, byte_tail, static_cast<u16>(span), bucket};
    bucket = static_cast<u16>(tail);
    tail = (tail + 1) % Capacity;
    ++count;
    used += span;
    byte_tail += span;
    if (byte_tail == L1_SIZE) byte_tail = CP_CACHE;
    return e;
  }
};
static_assert(sizeof(ProgramCache) <= CP_CACHE - CP_CACHE_META);

// Code residency is independent of dispatch parity. Never overwrite the
// running slot while the preceding kernel can still be fetching instructions.
struct CodeSlots {
  static_assert(PROG_SLOTS == 2);
  u64 id[PROG_SLOTS];
  bool valid[PROG_SLOTS];
  u32 running, generation;

  u32 place(u64 program, u32 &flags, auto broadcast) {
    #pragma clang loop unroll(full)
    for (u32 s = 0; s < PROG_SLOTS; ++s) {
      if (valid[s] && id[s] == program) { running = s; return PROG_SLOT0 + s * PROG_SLOT_BYTES; }
    }
    const u32 s = running ^ 1u, base = PROG_SLOT0 + s * PROG_SLOT_BYTES;
    broadcast(base);
    id[s] = program; valid[s] = true; running = s;
    ++generation;
    flags |= SLOT_NEW_CODE;
    return base;
  }
};

constexpr u32 completion_columns(u32 active) { return (active + GRID_ROWS - 1) / GRID_ROWS; }

auto &cache = *reinterpret_cast<ProgramCache *>(CP_CACHE_META);
CodeSlots slots;
u32 seq, target, workers, pmc_active;

// CP exclusively owns NoC0 MCAST_BUF. Its route survives code, descriptor,
// GO and PMC writes. Only a change of worker count needs address translation.
u32 routed_workers;

void broadcast_workers(u32 addr, u32 local, u32 size, u32 active) {
  auto *c = cmd_buf(0, MCAST_BUF);
  if (active != routed_workers) {
    const auto r = worker_rect(active, 0, 4);
    c->packet_tag = 2u << 10;
    c->ret.coord = r.coord;
    c->ctrl = r.ctrl;
    c->brcst_exclude = r.excl;
    routed_workers = active;
  }
  c->set_range(local, addr, size);
  noc_issue(0, MCAST_BUF);
}

void drain_workers() {
  WAIT_FAST(!before(read32(CP_WORK_DONE), target));
}

void exec(PacketView packet) {
  const auto &ep = packet.as<ExecPkt>();
  const auto *payload = packet.words + offsetof(ExecPkt, payload) / sizeof(u32);
  const auto &e = cache.lookup(ep, [&](u32 addr) {
    noc_read(ep.prog_lo, ep.prog_hi, 0, ep.prog_bytes, addr);
    write32(CP_PROG_COUNT, read32(CP_PROG_COUNT) + 1);
  });
  const auto *hdr = reinterpret_cast<const ProgramHdr *>(e.addr);
  u32 parity = ++seq & 1u;
  u32 flags = hdr->flags & (PROG_DMA_ONLY | PROG_READ_PORTS);
  u32 active = hdr->active && hdr->active < workers ? hdr->active : workers;
  const u64 id = (static_cast<u64>(ep.id_hi) << 32) | ep.id_lo;
  const u32 base = slots.place(id, flags, [&](u32 dest) {
    for (u32 off = 0; off < e.span; off += NOC_MAX_BURST)
      broadcast_workers(dest + off, e.addr + off, min_v(NOC_MAX_BURST, e.span - off), active);
  });
  if (flags & SLOT_NEW_CODE) write32(CP_CODE_GEN, slots.generation);

  auto *stage = reinterpret_cast<DispatchSlot *>(CP_SLOT_STAGE + parity * DISPATCH_SLOT_BYTES);
  const u32 args = ep.arg_bytes;
  for (u32 i = 0; i < (args + 3u) / 4; i++) stage->args[i] = payload[i];

  #pragma clang loop unroll(full)
  for (u32 r = 0; r < 5; r++) stage->pc[r] = base + hdr->entry[r];
  stage->ctrl = min_v(hdr->ctrl, CTRL_MAX);
  stage->flags = flags;
  stage->code_gen = slots.generation;
  stage->active = active;
  stage->pmc_lo = ep.pmc_lo;
  stage->pmc_hi = ep.pmc_hi;
  if (ep.pmc_lo | ep.pmc_hi) pmc_active = active;

  u32 go = CP_GO_STAGE + parity * 16 + (STEP_EPOCH & 15u);
  write32(go, 0x80000000u | (seq << 1) | parity);
  readback(go);

  broadcast_workers(DISPATCH_SLOT0 + parity * DISPATCH_SLOT_BYTES, reinterpret_cast<u32>(stage), SLOT_ARGS + args, active);

  // Arm STEP_EPOCH on MCAST_BUF (RET_COORD, CTRL, BRCST_EXCLUDE, PACKET_TAG stay set from slot push).
  auto *c = cmd_buf(0, MCAST_BUF);
  c->set_range(go, STEP_EPOCH, 4);
  noc_room(0, MCAST_BUF, 1);
  drain_workers();
  c->cmd_ctrl = 1;
  NOC_FIFO[0][MCAST_BUF].commit(1);
  target += completion_columns(active);
  write32(STEP_EPOCH, read32(go));
}

void packet(PacketView p) {
  if (pmc_active) {
    WAIT_FAST(read32(CP_PMC_DONE) == pmc_active);
    if (p.opcode() == PKT_TIMESTAMP) queue_packet(p.as<SyncPkt>(), CP_SCRATCH);
    write32(CP_PMC_DONE, 0);
    fence();
    broadcast_workers(PMC_RELEASE, CP_PMC_RELEASE, 4, pmc_active);
    pmc_active = 0;
    if (p.opcode() == PKT_TIMESTAMP) return;
  }
  if (p.opcode() == PKT_EXEC) return exec(p);
  if (p.opcode() != PKT_WAIT) drain_workers();
  queue_packet(p.as<SyncPkt>(), CP_SCRATCH);
}

}  // namespace

extern "C" NORETURN cp_main() {
  configure_csr(0);
  invalidate_icache();
  dram_banks = bank_count();
  noc_init(0);
  u32 right = noc_coord(0) & 63u;
  workers = (right - 2) * GRID_ROWS - 2;
  routed_workers = 0;
  seq = target = pmc_active = 0;
  cache.reset();
  slots = {};
  write32(CP_PMC_DONE, 0);
  write32(CP_PMC_RELEASE, 1);
  write32(CP_CODE_GEN, 0);
  write32(CP_PROG_COUNT, 0);
  write32(CP_WORK_DONE, 0);
  queue_run<Engine::Compute>(packet);
}
