"""Generate an editable Lean workspace, but always check against a fresh trusted Problem."""
from __future__ import annotations
import os, shutil, subprocess, tempfile, time
from dataclasses import dataclass
from functools import cache
from pathlib import Path

_LEAN = Path(__file__).resolve().parents[2] / 'lean'
_BUILD = _LEAN / '.lake/build'
_LIB, _CERT = _BUILD / 'lib/lean', _BUILD / 'bin/bh_cert'


@cache
def _toolchain() -> Path:
  lean = os.getenv('LEAN_BIN') or shutil.which('lean') or Path.home() / '.elan/bin/lean'
  return Path(subprocess.check_output([lean, '--print-prefix'], cwd=_LEAN, text=True).strip())


def lean_available() -> bool:
  try: return (_LIB / 'Blackhole/Equiv.olean').is_file() and _CERT.is_file() and (_toolchain() / 'bin/lean').is_file()
  except (OSError, subprocess.CalledProcessError): return False


def _sandbox(root: Path, job: Path) -> list[str]:
  # Never import a submitted .olean in the trusted checker. The only output crossing
  # the boundary is a text serialization of declarations, not a claimed verdict.
  if not (bwrap := shutil.which('bwrap')): raise RuntimeError('checking a supplied proof requires bubblewrap (bwrap)')
  args = [bwrap, '--unshare-all', '--die-with-parent', '--new-session', '--clearenv', '--proc', '/proc', '--dev', '/dev',
          '--tmpfs', '/tmp', '--chdir', '/tmp', '--setenv', 'LEAN_SYSROOT', '/lean', '--setenv', 'PATH', '/lean/bin',
          '--setenv', 'LEAN_PATH', '/tmp:/job:/bh']
  for src, dst in [(root, '/lean'), (_LIB, '/bh'), (_CERT, '/cert'), (job, '/job'), ('/usr', '/usr'), ('/lib', '/lib'), ('/lib64', '/lib64')]:
    if Path(src).exists(): args.extend(['--ro-bind', str(src), dst])
  return args + ['/usr/bin/sh', '-ec', '/lean/bin/lean -R /job -o Proof.olean /job/Proof.lean >&2; /cert export']


@dataclass(frozen=True)
class ProofTask:
  problem: str
  starter: str

  def emit(self, directory: str | Path) -> Path:
    """Refresh Problem.lean. Never overwrite the author's Proof.lean."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    (d / 'Problem.lean').write_text(self.problem)
    proof = d / 'Proof.lean'
    if not proof.exists(): proof.write_text(self.starter)
    return proof

  def check(self, proof: str | Path | None = None, *, timeout: float = 60.) -> bool:
    """Check a complete `import Problem` module, or use the generated starter."""
    if not lean_available(): raise FileNotFoundError(f'build the verifier with `cd {_LEAN} && lake build`')
    root = _toolchain()
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryDirectory(prefix='bh-proof-') as tmp:
      d = Path(tmp)
      (d / 'Problem.lean').write_text(self.problem)
      (d / 'Proof.lean').write_text(self.starter if proof is None else Path(proof).read_text())
      env = {**os.environ, 'LEAN_SYSROOT':str(root), 'LEAN_PATH':os.pathsep.join([tmp, str(_LIB)])}

      def run(stage, cmd, data=None):
        proc = subprocess.run(cmd, cwd=d, capture_output=True, input=data, env=env, timeout=deadline-time.monotonic())
        if proc.returncode:
          msg = (proc.stderr + proc.stdout).decode(errors='replace')
          raise ValueError(f'LEAN_EQUIV FAILED ({stage}):\n{msg[:8000]}')
        return proc.stdout

      lean = root / 'bin/lean'
      run('problem', [lean, '-o', 'Problem.olean', 'Problem.lean'])
      if proof is None:
        # Only trusted generated code here. Handwritten submissions never take this path.
        run('starter', [lean, '-o', 'Proof.olean', 'Proof.lean'])
        data = run('export', [_CERT, 'export'])
      else: data = run('proof', _sandbox(root, d))
      if run('replay', [_CERT, 'check'], data) != b'verified\n': raise ValueError('LEAN_EQUIV FAILED: incomplete replay')
    return True
