#include "fulgur.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>

namespace {
// Leave room for the 12 MiB seed with three independent decoder ranges.
constexpr size_t output_limit = 16u << 20;

struct Stream {
    const uint8_t *data;
    size_t size;
    size_t read_chunk;
    const uint8_t *expected;
    size_t expected_size;
    size_t output = 0;
};

fg_status read(void *opaque, void *dst, size_t capacity, size_t *count) {
    auto &stream = *static_cast<Stream *>(opaque);
    *count = std::min({stream.size, capacity, stream.read_chunk});
    std::memcpy(dst, stream.data, *count);
    stream.data += *count;
    stream.size -= *count;
    return FG_OK;
}

fg_status write(void *opaque, const void *src, size_t size) {
    auto &stream = *static_cast<Stream *>(opaque);
    if (size > output_limit - stream.output) return FG_IO_ERROR;
    if (stream.expected && (size > stream.expected_size - stream.output ||
        std::memcmp(src, stream.expected + stream.output, size) != 0)) std::abort();
    stream.output += size;
    return FG_OK;
}
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    static const bool limit_init = (fg_set_thread_limit(2), true);
    (void)limit_init;
    static std::array<uint8_t, output_limit> buffer;
    size_t output;
    fg_frame_info info{};
    info.struct_size = sizeof(info);
    const auto inspected = fg_inspect(data, size, &info);
    if (inspected == FG_OK && info.format == FG_FORMAT_UNKNOWN) std::abort();

    const auto buffered = fg_decompress(data, size, buffer.data(), buffer.size(), &output);
    if (output > buffer.size() || (buffered != FG_OK && output != 0)) std::abort();
    if (buffered == FG_OK && inspected == FG_OK &&
        (info.flags & FG_FRAME_SIZE_KNOWN) && info.decoded_size != output) std::abort();

    if (size >= 4 && (std::memcmp(data, "FULG", 4) == 0 ||
                      std::memcmp(data, "FBW", 3) == 0 ||
                      std::memcmp(data, "FGIC", 4) == 0)) {
        const size_t chunk = 1u + ((size >> 3) & 1023u);
        Stream stream{data, size, chunk, buffered == FG_OK ? buffer.data() : nullptr, output};
        const auto streamed = fg_decompress_stream(read, write, &stream, 0u);
        if (buffered != FG_NO_MEMORY && streamed != FG_NO_MEMORY &&
            ((buffered == FG_OK) != (streamed == FG_OK) ||
             (streamed == FG_OK && stream.output != output))) std::abort();

        Stream piped{data, size, chunk, buffered == FG_OK ? buffer.data() : nullptr, output};
        const auto pipelined = fg_decompress_stream(read, write, &piped, FG_STREAM_PIPELINED);
        if (buffered != FG_NO_MEMORY && pipelined != FG_NO_MEMORY &&
            ((buffered == FG_OK) != (pipelined == FG_OK) ||
             (pipelined == FG_OK && piped.output != output))) std::abort();
    }
    return 0;
}
