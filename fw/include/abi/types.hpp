#pragma once
#include <stddef.h>
#include <stdint.h>

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using s16 = int16_t;
using s32 = int32_t;

#define FW_ABI_WORD 0x42480005
inline constexpr u32 FW_ABI_VERSION = FW_ABI_WORD;  // "BH" v5
