from __future__ import annotations
import os, ctypes, fcntl
from tinybh.helpers import getenv
from tinybh.runtime.sys import libc

def visible_cards() -> list[int]:
  try: cards = sorted(int(x) for x in os.listdir("/dev/tenstorrent") if x.isdigit())
  except FileNotFoundError: return []
  if not (visible:=getenv("TT_DEVICES", "")): return cards
  ids = [int(x) for x in visible.split(",")]
  if len(set(ids)) != len(ids) or any(i < 0 or i >= len(cards) for i in ids): raise ValueError(f"invalid TT_DEVICES={visible} for {cards}")
  return [cards[i] for i in ids]

class FileIOInterface:
  def __init__(self, path:str="", flags:int=os.O_RDONLY, fd:int|None=None):
    self.path:str = path
    self.fd:int = fd or os.open(path, flags)
  def close(self):
    if getattr(self, 'fd', -1) >= 0:
      os.close(self.fd)
      self.fd = -1
  def __del__(self): self.close()
  def ioctl(self, request, arg): return fcntl.ioctl(self.fd, request, arg)
  def mmap(self, start, sz, prot, flags, offset): return FileIOInterface._mmap(start, sz, prot, flags, self.fd, offset)
  def read(self, size=None, binary=False, offset=None):
    if offset is not None: return os.pread(self.fd, size, offset)
    with open(self.fd, "rb" if binary else "r", closefd=False) as file: return file.read(size)
  def write(self, content, binary=False, offset=None):
    if offset is not None: return os.pwrite(self.fd, content, offset)
    with open(self.fd, "wb" if binary else "w", closefd=False) as file: file.write(content)
  def listdir(self): return os.listdir(self.path)
  def seek(self, offset): os.lseek(self.fd, offset, os.SEEK_SET)
  @staticmethod
  def _mmap(start, sz, prot, flags, fd, offset):
    x = libc.mmap(start, sz, prot, flags, fd, offset)
    if x == 0xffffffffffffffff: raise OSError(f"Failed to mmap {sz} bytes at {hex(start)}: {os.strerror(ctypes.get_errno())}")
    return x
  @staticmethod
  def anon_mmap(start, sz, prot, flags, offset): return FileIOInterface._mmap(start, sz, prot, flags, -1, offset)
  @staticmethod
  def munmap(buf, sz): return libc.munmap(buf, sz)
  @staticmethod
  def exists(path): return os.path.exists(path)
  @staticmethod
  def readlink(path): return os.readlink(path)
