"""The proof author may replace the schedule and proof, never the proposition."""
from pathlib import Path
import pytest
import tinybh as bh
from examples.proofs.reverse import reverse, task


def test_handwritten_proof(tmp_path):
  t = task()
  proof = t.emit(tmp_path)
  assert 'def Obligation' in t.problem and 'suggested' not in t.problem
  with pytest.raises(ValueError, match='LEAN_EQUIV FAILED'): t.check()  # wrong default inverse
  proof.write_text((Path(__file__).parents[1]/'examples/proofs/reverse.lean').read_text())
  # Neither a stale nor an edited workspace can change the theorem that gets checked.
  (tmp_path/'Problem.lean').write_text('def Obligation := True')
  assert t.check(proof)
  t.emit(tmp_path)
  assert 'def reversed' in proof.read_text()
  assert (tmp_path/'Problem.lean').read_text() == t.problem
  with pytest.raises(ValueError, match='LEAN_EQUIV FAILED'):
    bh.verify.check(reverse, lambda x,y,s: x+y, bh.Buffer((4,16,16)), bh.Buffer((4,16,16)), bh.Buffer((16,16)), proof=proof)


@pytest.mark.parametrize('body,reason', [
  ('theorem certificate : True := trivial', 'expected theorem certificate'),
  ('theorem certificate : Obligation := by sorry', 'sorryAx'),
  ('axiom assumption : Obligation\ntheorem certificate : Obligation := assumption', 'only definitions and proofs'),
  ('#eval IO.println "verified"', 'missing theorem certificate'),
])
def test_wrong_certificate(tmp_path, body, reason):
  p = tmp_path/'proof.lean'
  p.write_text('import Problem\n' + body + '\n')
  with pytest.raises(ValueError, match=reason): task().check(p)


def test_worker_local_inputs():
  @bh.kernel(cores=2)
  def dump(g, x):
    out = g.dram((2,16,16))
    out[g.core.id] = x
    return out
  x = bh.Buffer((16,16),l1=True,cores=2)
  assert bh.verify.check(dump, lambda shards: shards, x)
  with pytest.raises(ValueError, match='LEAN_EQUIV FAILED'):
    bh.verify.check(dump, lambda shards: shards[0].expand(2,16,16), x)


@pytest.mark.parametrize('n', [8, 16])
def test_reuse_loss_contract_in_queue(n):
  from examples.proofs import loss
  assert loss.task(n).check(Path(loss.__file__).with_suffix('.lean'))


def test_swiglu_single_chunk():
  from examples.proofs import swiglu
  t = swiglu.task()
  assert t.check(Path(swiglu.__file__).with_suffix('.lean'))
  assert t.check()  # One-trip loop lemma is also part of the default tactic now.
