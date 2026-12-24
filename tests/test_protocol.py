"""Offline rejection tests. Deliberately broken schedules never reach the card."""
from dataclasses import replace
import unittest
from tinybh import (SRAM, Gather, Row, Send, Tile, all_cores, barrier, bf16, coord, copy, core, f32, full, kernel,
                    load, loop, pack, reg, sram, where)
from tinybh.kernel import BRISC, NCRISC, PACK, CompileError, CounterTransport, emit_program, lower_kernel, verify_streams
from tinybh.kernel.sym import Const
from tinybh.kernel.sync import Counter, verify_sync

@kernel(cores=2)
def waves(x:Tile[bf16,2,6], *, varying=False):
  for i in loop(2):
    for j in loop(i+1 if varying else 6):
      pack(reg(load(x[i,j], route=all_cores(0), stages=2)))
    barrier(all_cores())

class Protocol(unittest.TestCase):
  def reject(self, plan, t, program):
    programs = list(plan.streams)
    programs[t] = program
    with self.assertRaises(CompileError): verify_streams(plan, tuple(programs))

  def test_firmware_must_implement_the_same_ring(self):
    e = lower_kernel(waves.trace())
    p = e.streams[BRISC]
    outer, = p.body
    inner, fence = outer.body
    sp, = inner.streams
    self.assertEqual((int(sp.total), int(sp.depth_sym), int(sp.peer_steps)), (6,2,6))
    self.assertEqual([int(w.counter.target) for w in p.retire], [6,6])
    for key,value in dict(total=sp.total+1, first=sp.first+1, depth_sym=Const(1), slot_step=0,
                          wait=None, post=None, share=None).items():
      with self.subTest(key):
        corrupt = replace(inner,streams=(replace(sp,**{key:value}),))
        self.reject(e,BRISC,replace(p,body=(replace(outer,body=(corrupt,fence)),)))
    self.reject(e,BRISC,replace(p,body=(replace(outer,body=(fence,inner)),)))
    self.reject(e,BRISC,replace(p,exit=()))
    self.reject(e,BRISC,replace(p,retire=p.retire[:-1]))
    with self.assertRaises(CompileError): verify_streams(e,e.streams[:-1])

  def test_final_partial_wave_uses_completed_visit_count(self):
    e = lower_kernel(waves.trace(varying=True))
    p = e.streams[BRISC]
    count = p.exit[0].counter.target
    self.assertGreaterEqual(count.vmax, 3)
    for n in range(4):
      self.assertEqual([w.counter.target.eval({count:n}) for w in p.retire], [(n+1)//2,n//2])
    emit_program(e)

  def test_unpublished_remote_data_must_land(self):
    @kernel(cores=2)
    def once(x:Tile[f32]): load(x,route=all_cores(0))
    e = lower_kernel(once.trace())
    p = e.streams[BRISC]
    step, = p.body
    self.assertEqual(step.landed[0].counter, Counter(step.streams[0].share.flag,Const(1)))
    self.reject(e,BRISC,replace(p,body=(replace(step,landed=()),)))

  def test_stream_identity_and_initial_credits(self):
    plan = lower_kernel(waves.trace())
    p = next(s for s in plan.streams if s.sem_inits)
    self.reject(plan,p.risc,replace(p,sem_inits=()))
    self.reject(plan,p.risc,replace(p,risc=(p.risc+1)%5))

  def test_physical_handoffs(self):
    e = lower_kernel(waves.trace())
    p = e.streams[PACK]
    outer, = p.body
    inner, fence = outer.body
    packer, = inner.body
    self.assertTrue(packer.waits and packer.posts)
    self.assertIs(inner.op.body[-1], packer.op)
    self.assertIn(e.provenance.writes[inner.op.body[-2]][0], e.provenance.reads[packer.op])
    for step in (replace(packer,waits=()), replace(packer,posts=()), replace(packer,waits=packer.waits*2)):
      self.reject(e,PACK,replace(p,body=(replace(outer,body=(replace(inner,body=(step,)),fence)),)))
    with self.assertRaisesRegex(CompileError, "initial semaphore"):
      verify_sync(e.lowered, list(e.channels), {}, cores=e.cores)
    idx = next(i for i, ch in enumerate(e.channels) if isinstance(ch.transport, CounterTransport))
    bad = [replace(ch, transport=replace(ch.transport, addr=0)) if i == idx else ch for i, ch in enumerate(e.channels)]
    with self.assertRaisesRegex(CompileError, "counter address"):
      verify_sync(e.lowered, bad, e.sem_init, cores=e.cores)

  def test_changing_peers_require_matching_history(self):
    @kernel(cores=2)
    def swap(x:SRAM[Row[f32]], y:SRAM[Row[f32]], *, skew):
      for i in loop(2):
        # On the second visit both workers name each other, but one
        # can have skipped the first round and use a different credit.
        for _ in loop(where(i == 0,core.id,1) if skew else 1):
          peer = where(i == 0,0,coord(0,1-core.id))
          copy(x,y,route=Send(peer,peer))
    with self.assertRaisesRegex(CompileError, "visit counts"): swap.compile(skew=True)
    e = lower_kernel(swap.trace(skew=False))
    send, = e.sends.values()
    self.assertTrue(send.varying)
    self.assertEqual(send.credit_addr.bounds, (send.credits,send.credits+16))
    p = e.streams[NCRISC]
    outer, = p.body
    inner, = outer.body
    step, = inner.body
    corrupt = replace(inner,body=(replace(step,send=replace(send,credits=0)),))
    self.reject(e,NCRISC,replace(p,body=(replace(outer,body=(corrupt,)),)))

  def test_peer_storage_and_predicated_gather(self):
    @kernel(cores=2)
    def peer(x:SRAM[Row[f32]], *, mode):
      other = coord(0,1-core.id)
      if mode == 'race': copy(x,x,route=Send(other,other))
      elif mode == 'alignment': copy(x[0,:2],x[0,3:5],route=Send(other,other))
      else: copy(x,sram(Row[f32]),route=Gather(coord(0,0)),where=core.id == 1)
    for mode,error in [('race','overlaps'), ('alignment','modulo 16')]:
      with self.assertRaisesRegex(CompileError,error): peer.compile(mode=mode)
    count, = lower_kernel(peer.trace(mode='gather')).arrivals.values()
    self.assertEqual([count.eval(dict(core_id=c)) for c in range(2)], [1,0])

  def test_index_escape_and_counter_overflow(self):
    @kernel(cores=2)
    def bad(*, mode):
      for i in loop(2): pack(full(Tile[f32],1.))
      if mode == 'lane': pack(full(Tile[f32],1.)+i)
      elif mode == 'route':
        x = pack(full(Tile[f32],1.))
        copy(x,sram(x.spec),route=Send(coord(0,i),coord(0,i)))
      else:
        for _ in loop(65536):
          for _ in loop(65536): pack(full(Tile[f32],1.))
    for mode in ('lane','route','overflow'):
      with self.subTest(mode), self.assertRaisesRegex(CompileError,'escaped|overflow'): bad.compile(mode=mode)

if __name__ == '__main__': unittest.main()
