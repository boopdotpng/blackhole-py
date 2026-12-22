"""Minimal libc + ELF ctypes definitions (replaces 4,457-line autogen/libc.py)."""
import ctypes
from ctypes import c_char, c_int, c_int32, c_int64, c_size_t, c_uint8, c_uint16, c_uint32, c_uint64, c_void_p

_lib = ctypes.CDLL(None, use_errno=True)

def _fn(name:str, restype, argtypes):
  f = getattr(_lib, name)
  f.restype, f.argtypes = restype, argtypes
  return f

mmap = _fn("mmap", c_uint64, [c_void_p, c_size_t, c_int, c_int, c_int, c_int64])
munmap = _fn("munmap", c_int, [c_void_p, c_size_t])
mprotect = _fn("mprotect", c_int, [c_void_p, c_size_t, c_int])
msync = _fn("msync", c_int, [c_void_p, c_size_t, c_int])
memcpy = _fn("memcpy", c_void_p, [c_void_p, c_void_p, c_size_t])

PROT_READ, PROT_WRITE, PROT_EXEC = 1, 2, 4
MS_INVALIDATE, MS_SYNC = 2, 4

# ELF constants & headers (used by runtime/support/elf.py)
ELFMAG = "\x7fELF"
EI_CLASS, ELFCLASS32, ELFCLASS64 = 4, 1, 2
SHT_PROGBITS, SHT_SYMTAB, SHT_RELA, SHT_REL = 1, 2, 4, 9
R_X86_64_PC32, R_X86_64_PLT32 = 2, 4
R_AARCH64_ADR_PREL_PG_HI21, R_AARCH64_ADD_ABS_LO12_NC = 275, 277
R_AARCH64_LDST16_ABS_LO12_NC, R_AARCH64_LDST32_ABS_LO12_NC, R_AARCH64_LDST64_ABS_LO12_NC, R_AARCH64_LDST128_ABS_LO12_NC = 284, 285, 286, 299
R_AARCH64_JUMP26, R_AARCH64_CALL26 = 282, 283

def ELF32_R_SYM(i:int) -> int: return i >> 8
def ELF32_R_TYPE(i:int) -> int: return i & 0xff
def ELF64_R_SYM(i:int) -> int: return i >> 32
def ELF64_R_TYPE(i:int) -> int: return i & 0xffffffff

class Elf32_Ehdr(ctypes.Structure):
  _fields_ = [("e_ident", c_char * 16), ("e_type", c_uint16), ("e_machine", c_uint16), ("e_version", c_uint32),
              ("e_entry", c_uint32), ("e_phoff", c_uint32), ("e_shoff", c_uint32), ("e_flags", c_uint32),
              ("e_ehsize", c_uint16), ("e_phentsize", c_uint16), ("e_phnum", c_uint16),
              ("e_shentsize", c_uint16), ("e_shnum", c_uint16), ("e_shstrndx", c_uint16)]

class Elf64_Ehdr(ctypes.Structure):
  _fields_ = [("e_ident", c_char * 16), ("e_type", c_uint16), ("e_machine", c_uint16), ("e_version", c_uint32),
              ("e_entry", c_uint64), ("e_phoff", c_uint64), ("e_shoff", c_uint64), ("e_flags", c_uint32),
              ("e_ehsize", c_uint16), ("e_phentsize", c_uint16), ("e_phnum", c_uint16),
              ("e_shentsize", c_uint16), ("e_shnum", c_uint16), ("e_shstrndx", c_uint16)]

class Elf32_Shdr(ctypes.Structure):
  _fields_ = [("sh_name", c_uint32), ("sh_type", c_uint32), ("sh_flags", c_uint32), ("sh_addr", c_uint32),
              ("sh_offset", c_uint32), ("sh_size", c_uint32), ("sh_link", c_uint32), ("sh_info", c_uint32),
              ("sh_addralign", c_uint32), ("sh_entsize", c_uint32)]

class Elf64_Shdr(ctypes.Structure):
  _fields_ = [("sh_name", c_uint32), ("sh_type", c_uint32), ("sh_flags", c_uint64), ("sh_addr", c_uint64),
              ("sh_offset", c_uint64), ("sh_size", c_uint64), ("sh_link", c_uint32), ("sh_info", c_uint32),
              ("sh_addralign", c_uint64), ("sh_entsize", c_uint64)]

class Elf32_Rel(ctypes.Structure):
  _fields_ = [("r_offset", c_uint32), ("r_info", c_uint32)]

class Elf64_Rel(ctypes.Structure):
  _fields_ = [("r_offset", c_uint64), ("r_info", c_uint64)]

class Elf32_Rela(ctypes.Structure):
  _fields_ = [("r_offset", c_uint32), ("r_info", c_uint32), ("r_addend", c_int32)]

class Elf64_Rela(ctypes.Structure):
  _fields_ = [("r_offset", c_uint64), ("r_info", c_uint64), ("r_addend", c_int64)]

class Elf32_Sym(ctypes.Structure):
  _fields_ = [("st_name", c_uint32), ("st_value", c_uint32), ("st_size", c_uint32),
              ("st_info", c_uint8), ("st_other", c_uint8), ("st_shndx", c_uint16)]

class Elf64_Sym(ctypes.Structure):
  _fields_ = [("st_name", c_uint32), ("st_info", c_uint8), ("st_other", c_uint8),
              ("st_shndx", c_uint16), ("st_value", c_uint64), ("st_size", c_uint64)]
