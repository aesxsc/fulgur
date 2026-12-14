// Intercept only the diagnostic's decoder call, leaving the library unchanged.
#include "fulgur.h"

static int fault;
static fg_status decode_fault(const void *src, size_t size, void *dst,
                              size_t capacity, size_t *written) {
    if (fault == 0) return FG_NO_MEMORY;
    auto status = fg_decompress(src, size, dst, capacity, written);
    if (status == FG_OK && *written) {
        if (fault == 1) --*written;
        else static_cast<unsigned char *>(dst)[*written - 1] ^= 1;
    }
    return status;
}

#define fg_decompress decode_fault
#include "../cli/benchmark.cpp"
#undef fg_decompress

int main() {
    std::atomic<int> stop{0};
    for (fault = 0; fault < 3; ++fault) {
        if (fg_bench::run({"fulgur", "bench", "--backend", "cpu", "-l", "fast",
                           "--json", "--duration", "2"}, stop) != 1) return 1;
    }
}
