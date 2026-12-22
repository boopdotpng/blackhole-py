"""Linux memory mappings for tt-kmd."""
import ctypes
from ctypes import c_int, c_int64, c_size_t, c_uint64, c_void_p

_lib = ctypes.CDLL(None, use_errno=True)

def _fn(name:str, restype, argtypes):
  f = getattr(_lib, name)
  f.restype, f.argtypes = restype, argtypes
  return f

mmap = _fn("mmap", c_uint64, [c_void_p, c_size_t, c_int, c_int, c_int, c_int64])
munmap = _fn("munmap", c_int, [c_void_p, c_size_t])
