#include "fulgur.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); std::exit(1); \
} } while (false)

using Bytes = std::vector<uint8_t>;
struct IO { Bytes input, output; size_t offset = 0; };

static fg_status read_some(void *ptr, void *dst, size_t capacity, size_t *count) {
    auto &io = *static_cast<IO *>(ptr);
    *count = std::min({capacity, size_t(3001), io.input.size() - io.offset});
    if (*count) std::memcpy(dst, io.input.data() + io.offset, *count);
    io.offset += *count;
    return FG_OK;
}
static fg_status write_some(void *ptr, const void *src, size_t size) {
    auto &out = static_cast<IO *>(ptr)->output;
    const auto *begin = static_cast<const uint8_t *>(src);
    out.insert(out.end(), begin, begin + size);
    return FG_OK;
}

static void decoder() {
    // Independent handwritten block containing literal 'a' then a length-7 copy at distance one.
    const Bytes valid = {'F','U','L','G',1,0,0,0, 8,0,0,0, 4,0,0,0,
                         9,3,0xac,0x0d, 1,'a',3,1, 0,0,0,0,0,0,0,0,0,0,0,0};
    Bytes out(8);
    size_t size = 0;
    CHECK(fg_decompress(valid.data(), valid.size(), out.data(), out.size(), &size) == FG_OK);
    CHECK(size == 8 && out == Bytes(8, 'a'));
    CHECK(fg_decompress(valid.data(), valid.size(), out.data(), 7, &size) == FG_NO_SPACE);
    for (size_t i = 0; i < valid.size(); ++i)
        CHECK(fg_decompress(valid.data(), i, out.data(), out.size(), &size) != FG_OK);
    for (size_t i : {0, 4, 8, 12, 16, 20, 21, 22, 23, 24}) {
        auto invalid = valid;
        invalid[i] ^= 128;
        CHECK(fg_decompress(invalid.data(), invalid.size(), out.data(), out.size(), &size) != FG_OK);
    }
    IO io{valid, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &io) == FG_OK);
    CHECK(io.output == Bytes(8, 'a'));
    io.input.push_back(0);
    io.offset = 0;
    CHECK(fg_decompress_stream(read_some, write_some, &io) == FG_BAD_DATA);
    CHECK(fg_compress_bound(std::numeric_limits<size_t>::max()) == 0);

    std::mt19937 random(38);
    for (int i = 0; i < 2000; ++i) {
        auto mutated = valid;
        const unsigned changes = 1 + random() % 5;
        for (unsigned j = 0; j < changes; ++j)
            mutated[8 + random() % (valid.size() - 8)] = uint8_t(random());
        const auto status = fg_decompress(mutated.data(), mutated.size(), out.data(), out.size(), &size);
        CHECK(status != FG_OK || (size == 8 && out == Bytes(8, 'a')));
    }

    // Second record is entirely a copy from the first record.
    Bytes linked = {'F','U','L','G',3,0,0,0, 4,0,0,0, 4,0,0,0,
                    0x8b,1,0xd8,3, 'a','b','c','d', 4,0,0,0, 3,0,0,64,
                    0x8b,1,0xd8,3, 0,0,4, 0,0,0,0,0,0,0,0,0,0,0,0};
    const Bytes twice = {'a','b','c','d','a','b','c','d'};
    CHECK(fg_decompress(linked.data(), linked.size(), out.data(), out.size(), &size) == FG_OK);
    CHECK(size == twice.size() && out == twice);
    IO linked_io{linked, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &linked_io) == FG_OK);
    CHECK(linked_io.output == twice);
    linked[38] = 5;
    CHECK(fg_decompress(linked.data(), linked.size(), out.data(), out.size(), &size) == FG_BAD_DATA);

    Bytes repeated = {'F','U','L','G',4,0,0,0, 12,0,0,0, 7,0,0,32,
                      0x8d,0x04,0x9a,0x1d, 1,'a',0,1,0,3,0,
                      0,0,0,0,0,0,0,0,0,0,0,0};
    out.resize(12);
    CHECK(fg_decompress(repeated.data(), repeated.size(), out.data(), out.size(), &size) == FG_OK);
    CHECK(size == 12 && out == Bytes(12, 'a'));
    repeated[23] = 0;
    CHECK(fg_decompress(repeated.data(), repeated.size(), out.data(), out.size(), &size) == FG_BAD_DATA);
}

static void gpu() {
    std::mt19937 random(778);
    for (auto preset : {FG_FAST, FG_BALANCED, FG_HIGH}) {
        fg_encoder *encoder = nullptr;
        CHECK(fg_encoder_create(&encoder, preset, -1) == FG_OK);
        const unsigned sizes[] = {0, 1, 3, 4, 127, 128, 8191, 8192, 8193, 16383, 16384,
                                  16385, 131133, (8u << 20) + 333};
        for (unsigned n : sizes) {
            for (unsigned pattern = 0; pattern < 3; ++pattern) {
                Bytes input(n), packed(fg_compress_bound(n)), decoded(n);
                for (unsigned i = 0; i < n; ++i)
                    input[i] = pattern == 0 ? uint8_t(random()) : pattern == 1 ? uint8_t(i % 29) : 0;
                size_t bytes, restored;
                CHECK(fg_compress(encoder, input.data(), n, packed.data(), packed.size(), &bytes) == FG_OK);
                CHECK(fg_decompress(packed.data(), bytes, decoded.data(), n, &restored) == FG_OK);
                CHECK(restored == n && decoded == input);
                if (n == sizes[13] && pattern == 1) {
                    IO stream{input, {}};
                    CHECK(fg_compress_stream(encoder, read_some, write_some, &stream) == FG_OK);
                    CHECK(stream.output == Bytes(packed.begin(), packed.begin() + bytes));
                    IO result{std::move(stream.output), {}};
                    CHECK(fg_decompress_stream(read_some, write_some, &result) == FG_OK);
                    CHECK(result.output == input);
                }
                if (bytes > 20)
                    CHECK(fg_compress(encoder, input.data(), n, packed.data(), bytes - 1, &restored) == FG_NO_SPACE);
            }
        }
        if (preset == FG_BALANCED) {
            Bytes input(16384);
            for (auto &b : input) b = uint8_t(random() % 16);
            Bytes packed(fg_compress_bound(input.size())), decoded(input.size());
            size_t bytes, restored;
            CHECK(fg_compress(encoder, input.data(), input.size(), packed.data(), packed.size(), &bytes) == FG_OK);
            CHECK(packed[4] == 4 && (packed[15] & 128) != 0);
            CHECK(fg_decompress(packed.data(), bytes, decoded.data(), decoded.size(), &restored) == FG_OK);
            CHECK(input == decoded && restored == input.size());
            packed[4] = 2;
            CHECK(fg_decompress(packed.data(), bytes, decoded.data(), decoded.size(), &restored) == FG_OK);
            CHECK(input == decoded && restored == input.size());
            packed[22] = 0x80;
            packed[23] = 0;
            CHECK(fg_decompress(packed.data(), bytes, decoded.data(), decoded.size(), &restored) == FG_BAD_DATA);
        }
        if (preset == FG_HIGH) {
            constexpr unsigned tile = 16384;
            Bytes low_alphabet(tile), encoded(fg_compress_bound(tile)), decoded(tile);
            for (auto &b : low_alphabet) b = uint8_t(random() % 8);
            size_t count, written;
            CHECK(fg_compress(encoder, low_alphabet.data(), tile, encoded.data(), encoded.size(), &count) == FG_OK);
            CHECK(encoded[15] & 16);
            CHECK(fg_decompress(encoded.data(), count, decoded.data(), tile, &written) == FG_OK);
            CHECK(written == tile && decoded == low_alphabet);
            encoded[22] = 0xff;
            encoded[23] = 0xff;
            CHECK(fg_decompress(encoded.data(), count, decoded.data(), tile, &written) == FG_BAD_DATA);

            Bytes input(4 * tile);
            for (auto &b : input) b = uint8_t(random());
            std::copy_n(input.begin(), tile, input.begin() + 3 * tile);
            IO stream{input, {}};
            CHECK(fg_compress_stream(encoder, read_some, write_some, &stream) == FG_OK);
            CHECK(stream.output.size() < input.size() - 10000);
            CHECK((stream.output[15] & 64) == 0);
            IO restored{stream.output, {}};
            CHECK(fg_decompress_stream(read_some, write_some, &restored) == FG_OK);
            CHECK(restored.output == input);
            stream.output[15] |= 64;
            restored = {stream.output, {}};
            CHECK(fg_decompress_stream(read_some, write_some, &restored) == FG_BAD_DATA);
        }
        fg_encoder_destroy(encoder);
    }
}

int main(int argc, char **) {
    if (argc == 1) decoder();
    else gpu();
}
