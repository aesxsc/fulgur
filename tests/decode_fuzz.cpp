#include "fulgur.h"
#include <algorithm>
#include <array>
#include <cstring>

namespace {
struct Stream {
    const uint8_t *data;
    size_t size;
    size_t output = 0;
};

fg_status read(void *opaque, void *dst, size_t capacity, size_t *count) {
    auto &stream = *static_cast<Stream *>(opaque);
    *count = std::min(stream.size, capacity);
    std::memcpy(dst, stream.data, *count);
    stream.data += *count;
    stream.size -= *count;
    return FG_OK;
}

fg_status write(void *opaque, const void *, size_t size) {
    auto &stream = *static_cast<Stream *>(opaque);
    if (size > (1u << 20) - stream.output) return FG_IO_ERROR;
    stream.output += size;
    return FG_OK;
}
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    static std::array<uint8_t, 1u << 20> buffer;
    size_t output;
    fg_decompress(data, size, buffer.data(), buffer.size(), &output);
    if (size >= 6 && (std::memcmp(data, "FULG", 4) == 0 || std::memcmp(data, "FBW", 3) == 0)) {
        Stream stream{data, size};
        fg_decompress_stream(read, write, &stream);
    }
    return 0;
}
