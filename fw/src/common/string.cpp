#include "mmio.hpp"

extern "C" {
COLD void *memcpy(void *dst, const void *src, size_t n) {
  auto *d = static_cast<u8 *>(dst);
  const auto *s = static_cast<const u8 *>(src);
  if (!((reinterpret_cast<uintptr_t>(d) ^ reinterpret_cast<uintptr_t>(s)) & 3u)) {
    while (n && (reinterpret_cast<uintptr_t>(d) & 3u)) { *d++ = *s++; --n; __asm__ volatile("" ::: "memory"); }
    while (n >= 4) { *reinterpret_cast<u32 *>(d) = *reinterpret_cast<const u32 *>(s); d += 4; s += 4; n -= 4; __asm__ volatile("" ::: "memory"); }
  }
  while (n--) { *d++ = *s++; __asm__ volatile("" ::: "memory"); }
  return dst;
}
COLD void *memset(void *dst, int v, size_t n) {
  auto *d = static_cast<u8 *>(dst);
  u8 b = static_cast<u8>(v);
  while (n--) { *d++ = b; __asm__ volatile("" ::: "memory"); }
  return dst;
}
}  // extern "C"
