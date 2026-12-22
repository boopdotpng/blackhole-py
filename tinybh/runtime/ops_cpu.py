from __future__ import annotations
import platform, ctypes, struct
from typing import Any
from tinybh.helpers import OSX, unwrap, cpu_profile, DEV, select_first_inited
from tinybh.device import Compiled, Program, HostAllocator, BufferSpec, renderer_name
from tinybh.renderer import TinyELF
from tinybh.runtime.support.c import DLL
from tinybh.renderer.cstyle import ClangRenderer, TCCRenderer
from tinybh.renderer.x86 import X86Renderer
from tinybh.runtime.support.elf import jit_loader
from tinybh.runtime.autogen import libc

class CPUProgram(Program['CPUDevice']):
  rt_lib, libm = DLL('rt', 'System' if OSX else 'gcc_s'), DLL('m', 'm')

  def _load(self, lib, base=0): return lib if lib[:4] != libc.ELFMAG.encode() else jit_loader(lib, base=base, link_libs=list(DLL._loaded_.values()),
                                                                                              link_syms={n:p.buf.buf for n,p in self.links.items()})

  def __init__(self, dev:CPUDevice, obj:TinyELF, links:dict[str,CPUProgram]):
    self.dev, self.name, self.signature, self.profile_key, self.links = dev, obj.name, obj.signature, obj.profile_key, links
    self.packer = struct.Struct(''.join(unwrap(dt.fmt) for _, dt in TinyELF.iter_sig(self.signature)))
    self.buf = dev.allocator.alloc(len(obj.lib), BufferSpec(nolru=True))
    loaded = self._load(obj.lib, self.buf.buf)
    unwrap(self.buf.host)[:len(loaded)] = loaded
    libc.mprotect(ctypes.c_void_p(self.buf.buf), len(obj.lib), libc.PROT_READ | libc.PROT_EXEC)
    if 'rt' in DLL._loaded_: CPUProgram.rt_lib["__clear_cache"](ctypes.c_void_p(self.buf.buf), ctypes.c_void_p(self.buf.buf + len(loaded)))
    else: libc.msync(ctypes.c_void_p(self.buf.buf), len(loaded), libc.MS_SYNC | libc.MS_INVALIDATE)
    self.fxn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(self.buf.buf)

  def __call__(self, *args:int, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1),
               wait:bool=False, timeout:int|None=None) -> float|None:
    kernargs = ctypes.create_string_buffer(len(args) * 8)
    self.packer.pack_into(kernargs, 0, *args)
    with cpu_profile(self.name, self.dev.device, profile_key=self.profile_key) as prof:
      self.fxn(kernargs)
    return float(unwrap(prof.en) - prof.st) * 1e-6 if wait else None

class CPUDevice(Compiled):
  renderers = [ClangRenderer, X86Renderer, TCCRenderer]

  def __init__(self, device:str=""):
    arch = {'amd64':'x86_64', 'aarch64':'arm64'}.get(m:=platform.machine().lower(), m)+",native"
    host = select_first_inited([TCCRenderer, ClangRenderer, X86Renderer], "no host renderer", None, DEV.target("CPU", arch=arch))
    super().__init__(device, HostAllocator(self), CPUProgram, arch=arch, props={"copy": 0, "hcq": renderer_name(type(host), "CPU")})
