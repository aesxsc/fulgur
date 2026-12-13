#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace fg_bench {
using Bytes = std::vector<unsigned char>;

struct Workload {
    const char *name;
    uint32_t seed;
    Bytes data;
    uint64_t fingerprint = 14695981039346656037ull;
};

// Corpus v1. Unsigned 32-bit arithmetic, explicit byte order, no libc RNG.
inline void generate(Workload &w, size_t size, unsigned kind, const std::atomic<int> &stop) {
    uint32_t state = w.seed;
    auto next = [&] {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    auto &out = w.data;
    out.reserve(size + 256);
    auto emit = [&](const char *s) { while (*s) out.push_back(*s++); };
    auto number = [&](uint32_t n) {
        char digits[10];
        unsigned i = 0;
        do { digits[i++] = char('0' + n % 10); n /= 10; } while (n);
        while (i) out.push_back(digits[--i]);
    };
    if (kind == 0) {
        // Variable-width events with hot routes, anonymous IDs and sparse errors.
        uint32_t t = 1700000000;
        const char *routes[] = {"items", "users", "images", "search", "orders", "index"};
        while (out.size() < size) {
            if (stop) throw std::runtime_error("interrupted");
            emit("{\"time\":"); number(t += next() % 31);
            emit(",\"path\":\"/v1/"); emit(routes[next() % 6]);
            emit("/"); number(next() % 50000);
            emit("\",\"node\":"); number(next() % 83);
            emit(",\"status\":"); number(next() % 20 ? 200 : 404);
            emit(",\"duration_us\":"); number(next() % 100000);
            emit(",\"trace\":"); number(next()); emit("}\n");
        }
    } else {
        out.resize(size);
        for (size_t i = 0; i < size; ) {
            if (stop) throw std::runtime_error("interrupted");
            const size_t end = std::min(i + 4096, size);
            // Interleave raw pages, small integer deltas, skewed literals and
            // mutated snapshots at two distances, with irregular match lengths.
            const unsigned mode = kind == 2 ? 0 : next() % 10;
            const size_t distance = mode < 8 ? 8192 : 1048576;
            if (mode >= 5 && i >= distance) {
                std::memcpy(out.data() + i, out.data() + i - distance, end - i);
                for (size_t j = i; j < end; j += 3 + next() % 151)
                    out[j] ^= static_cast<unsigned char>(next());
                i = end;
            } else {
                uint32_t value = next();
                while (i < end) {
                    if (mode == 2 || mode == 3) value += next() % 47;
                    else value = next();
                    for (unsigned shift = 0; shift < 32 && i < end; shift += 8)
                        out[i++] = (value >> shift) & (mode == 4 ? 31 : 255);
                }
            }
        }
    }
    out.resize(size);
    for (auto b : out) w.fingerprint = (w.fingerprint ^ b) * 1099511628211ull;
}
} // namespace fg_bench
