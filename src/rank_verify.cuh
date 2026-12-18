// Included by gpu.cu after the common ranked-match helpers.

__device__ __forceinline__ unsigned probe_gap(unsigned idx) {
    if (idx < 8) return idx + 1;
    const unsigned k = idx - 8;
    return ((k & 1u) ? 16u : 12u) << (k >> 1);
}

__device__ __forceinline__ unsigned load4_aligned(const byte *input, unsigned at, unsigned size) {
    const unsigned base_word = at >> 2;
    if ((base_word + 2) * 4 <= size) {
        const auto *words = reinterpret_cast<const unsigned *>(input);
        const unsigned shift = (at & 3u) << 3;
        const unsigned w0 = words[base_word];
        return shift ? __funnelshift_r(w0, words[base_word + 1], shift) : w0;
    }
    if (at + 4 <= size) return load4(input + at);
    unsigned value = 0;
    for (unsigned i = 0; i < 4 && at + i < size; ++i)
        value |= unsigned(input[at + i]) << (i * 8);
    return value;
}

#include "cover_verify.cuh"
