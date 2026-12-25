// Compute queue Command Processor (CP): FIFO program cache + static 2x32 KiB worker ping-pong slots.
#include "noc.hpp"
#include "common/queue.hpp"
#include "cache.hpp"
#include "dispatch.hpp"

__asm__(".section .entry, \"ax\", @progbits\n"
        SET_SP(STACK_TOP)
        "j cp_main\n");

namespace {

auto &cache = *reinterpret_cast<ProgramCache *>(CP_CACHE_META);
CodeSlots slots;
u32 seq, target, workers, pmc_lo, pmc_hi, pmc_active;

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
  u32 args = ep.arg_bytes;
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
  stage->code_gen = slots.generation;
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
  drain_workers();
  c->cmd_ctrl = 1;
  Q->fifo[0][MCAST_BUF].commit(1);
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
  if (p.opcode() == PKT_TIMESTAMP) { pmc_lo = p.as<SyncPkt>().value_lo; pmc_hi = p.as<SyncPkt>().value_hi; }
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
  seq = target = pmc_lo = pmc_hi = pmc_active = 0;
  cache.reset();
  slots = {};
  write32(CP_PMC_DONE, 0);
  write32(CP_PMC_RELEASE, 1);
  write32(CP_CODE_GEN, 0);
  write32(CP_PROG_COUNT, 0);
  write32(CP_WORK_DONE, 0);
  queue_run<Engine::Compute>(packet);
}
