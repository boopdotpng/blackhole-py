"""Offline rejection tests. Deliberately broken schedules never reach the card."""
from dataclasses import replace
import unittest
from unittest.mock import patch
from tinybh import (SRAM, Gather, Row, Send, Tile, all_cores, barrier, bf16, coord, copy, core, f32, full, kernel,
                    load, loop, pack, reg, shard, sram, where)
from tinybh.kernel import BRISC, NCRISC, PACK, CompileError, TileEmitter
from tinybh.kernel.protocol import _expand, verify_lowering
from tinybh.kernel.stream import analyze_stream
from tinybh.kernel.sym import Const, Var
from tinybh.kernel.sync import Counter, verify_sync

@kernel(cores=2)
def waves(x:Tile[bf16,2,6], *, varying=False):
  for i in loop(2):
    for j in loop(i+1 if varying else 6):
      pack(reg(load(x[i,j], route=all_cores(0), stages=2)))
    barrier(all_cores())

@kernel(cores=3)
def uneven(x:Tile[f32,8], y:Tile[f32,8], *, mode):
  # Four rows on three cores: core 0 takes two of them, the others one.
  def rows():
    for i in shard(4):
      for j in loop(2): y[i*2+j] = load(x[i*2+j])
  for e in loop(2):
    if mode == 'fixed': rows()
    elif mode == 'counted':
      for _ in loop(e+1): rows()
    elif mode == 'split':
      for _ in loop(3):
        for j in loop(2):
          for i in shard(4): y[i*2+j] = load(x[i*2+j])

class Protocol(unittest.TestCase):
  def reject(self, plan, t, program):
    programs = list(plan.schedules)
    programs[t] = program
    with self.assertRaises(CompileError): verify_lowering(plan, tuple(programs))

  def test_firmware_must_implement_the_same_ring(self):
    e = TileEmitter(waves.trace())
    p = e.schedules[BRISC]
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
    with self.assertRaises(CompileError): verify_lowering(e,e.schedules[:-1])

  def test_final_partial_wave_uses_completed_visit_count(self):
    e = TileEmitter(waves.trace(varying=True))
    p = e.schedules[BRISC]
    count = p.exit[0].counter.target
    self.assertGreaterEqual(count.vmax, 3)
    for n in range(4):
      self.assertEqual([w.counter.target.eval({count:n}) for w in p.retire], [(n+1)//2,n//2])
    e.compile()

  def test_uneven_shards_start_where_they_stopped(self):
    for mode in ('fixed','counted','split'):
      with self.subTest(mode): uneven.compile(mode=mode)
    outer, = TileEmitter(uneven.trace(mode='fixed')).schedules[NCRISC].body
    sp, = outer.body[0].streams
    starts = [[sp.first.eval({outer.node.var:e,'core_id':c}) for c in range(3)] for e in range(2)]
    self.assertEqual(starts, [[0,0,0],[4,2,2]])

  def test_single_trip_index_is_zero(self):
    @kernel(cores=3)
    def once(x:Tile[f32,4], y:Tile[f32,6]):
      for _ in loop(1):
        for i in shard(3): y[i] = load(x[i])
        y[3+core.id] = load(x[3])
    once.compile()

  def test_wrong_stream_start_is_rejected(self):
    # Corrupt the analysis itself. A corrupt descriptor alone fails an earlier check.
    # The last change is right on cores 1 and 2, and wrong only on core 0.
    for name,change in dict(zero=lambda first,e: Const(0), shifted=lambda first,e: first+1,
                            doubled=lambda first,e: first*2, even_split=lambda first,e: e*2).items():
      def corrupt(plan, s, nest, wait, post, t, path):
        sp, error = analyze_stream(plan, s, nest, wait, post, t, path)
        return (replace(sp,first=change(sp.first,path[-1].var)) if sp and nest and t == NCRISC else sp), error
      with (self.subTest(name), patch('tinybh.kernel.stream.analyze_stream',corrupt),
            patch('tinybh.kernel.protocol.analyze_stream',corrupt), self.assertRaisesRegex(CompileError,'firmware starts')):
        TileEmitter(uneven.trace(mode='fixed'))

  def test_regrouped_products(self):
    a, b, c = (Var(n,0,9,"loop") for n in 'abc')
    for x,y in (((a*b)*c,a*(b*c)), ((a+b)*c,a*c+b*c), ((a*b)*c+a*(b*c),(a*b)*(c*2)), ((a*b)*c-a*(b*c),Const(0)),
                ((a+a*b)*(b*c+c),a*c+a*(b*c)*2+(a*b)*(b*c))):
      self.assertEqual(_expand(x), _expand(y))
    for x,y in (((a//2)*b,a*b*2), (a*b,a*c), (a*b,a*b*2), (a*b,a*b+1), (a*b,a+b), ((a+b)*c,a*c+b)):
      self.assertNotEqual(_expand(x), _expand(y))

  def test_unpublished_remote_data_must_land(self):
    @kernel(cores=2)
    def once(x:Tile[f32]): load(x,route=all_cores(0))
    e = TileEmitter(once.trace())
    p = e.schedules[BRISC]
    step, = p.body
    self.assertEqual(step.landed[0].counter, Counter(step.streams[0].share.flag,Const(1)))
    self.reject(e,BRISC,replace(p,body=(replace(step,landed=()),)))

  def test_physical_handoffs(self):
    e = TileEmitter(waves.trace())
    p = e.schedules[PACK]
    outer, = p.body
    inner, fence = outer.body
    packer, = inner.body
    self.assertTrue(packer.waits and packer.posts)
    self.assertIs(inner.binding.body[-1], packer.binding)
    self.assertIn(inner.binding.body[-2].outputs[0], packer.binding.inputs)
    for step in (replace(packer,waits=()), replace(packer,posts=()), replace(packer,waits=packer.waits*2)):
      self.reject(e,PACK,replace(p,body=(replace(outer,body=(replace(inner,body=(step,)),fence)),)))
    with self.assertRaisesRegex(CompileError, "initial semaphore"):
      verify_sync(e.root,e.es,e.sem,e.ctr,e.progress,{},cores=e.cores)
    edge = next(iter(e.ctr))
    with self.assertRaisesRegex(CompileError, "counter address"):
      verify_sync(e.root,e.es,e.sem,{**e.ctr,edge:0},e.progress,e.sem_init,cores=e.cores)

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
    e = TileEmitter(swap.trace(skew=False))
    send, = e.sends.values()
    self.assertTrue(send.varying)
    self.assertEqual(send.credit_addr.bounds, (send.credits,send.credits+16))
    p = e.schedules[NCRISC]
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
    count, = TileEmitter(peer.trace(mode='gather')).arrivals.values()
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
