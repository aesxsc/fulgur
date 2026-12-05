#pragma once
#include "bwt_range.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace fg::fbw {
namespace {
using Byte = bwt::Byte;
using bwt::tile_size;
using Buffer = std::vector<Byte>;

#ifndef BWT_BLOCK_LOG
#define BWT_BLOCK_LOG 26
#endif
constexpr unsigned block_log = BWT_BLOCK_LOG;
static_assert(block_log >= 25 && block_log <= 27);
constexpr unsigned block_size = 1u << block_log;
constexpr unsigned tile_count = block_size / bwt::tile_size;
constexpr unsigned index_stride = 256 << 10;
constexpr unsigned index_count = block_size / index_stride;
// libcubwt stores one-based auxiliary checkpoint identifiers in eight bits.
constexpr unsigned member_stride(unsigned raw) {
    unsigned stride = index_stride;
    while ((raw + stride - 1) / stride > 255) stride *= 2;
    return stride;
}
constexpr unsigned adler_mod = 65521;
constexpr unsigned lz_member = ~0u;
constexpr unsigned periodic_member = ~1u, max_period = 64 << 10;
constexpr unsigned verbatim_member = ~2u;
constexpr Byte magic[] = {'F', 'B', 'W', 53, bwt::tile_log, block_log};

void append_word(Buffer &archive, unsigned value) {
    for (unsigned i = 0; i < 32; i += 8) archive.push_back(Byte(value >> i));
}

bool read_word(const Byte *&input, const Byte *end, unsigned &value) {
    if (end - input < 4) return false;
    value = unsigned(input[0]) | (unsigned(input[1]) << 8) |
            (unsigned(input[2]) << 16) | (unsigned(input[3]) << 24);
    input += 4;
    return true;
}

unsigned checksum(const Byte *input, unsigned size) {
    unsigned a = 1, b = 0;
    while (size) {
        const unsigned count = std::min(size, 4096u);
        for (unsigned i = 0; i < count; ++i) {
            a += *input++;
            b += a;
        }
        a %= adler_mod;
        b %= adler_mod;
        size -= count;
    }
    return a | (b << 16);
}
} // namespace
} // namespace fg::fbw
