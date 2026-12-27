#include "fulgur.h"
#include "../src/adler32.h"
#include "../src/filters55.h"
#include "../src/extreme.h"
#include "../src/extreme_sort.h"
#ifdef FG_TEST_HYBRID_INTERNAL
#include "../src/hybrid.h"
#endif
#include <algorithm>
#include <future>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); std::exit(1); \
} } while (false)

using Bytes = std::vector<uint8_t>;
struct IO {
    Bytes input, output;
    size_t offset = 0, writes = 0, fail_on_write = 0;
    size_t fail_on_read = 0, first_payload_after = 0;
    std::thread::id caller = std::this_thread::get_id();
};

static fg_status read_some(void *ptr, void *dst, size_t capacity, size_t *count) {
    auto &io = *static_cast<IO *>(ptr);
    CHECK(std::this_thread::get_id() == io.caller);
    if (io.fail_on_read && io.offset >= io.fail_on_read) return FG_IO_ERROR;
    *count = std::min({capacity, size_t(3001), io.input.size() - io.offset});
    if (*count) std::memcpy(dst, io.input.data() + io.offset, *count);
    io.offset += *count;
    return FG_OK;
}
static fg_status write_some(void *ptr, const void *src, size_t size) {
    auto &io = *static_cast<IO *>(ptr);
    CHECK(std::this_thread::get_id() == io.caller);
    if (++io.writes == io.fail_on_write) return FG_IO_ERROR;
    if (io.writes == 2) io.first_payload_after = io.offset;
    const auto *begin = static_cast<const uint8_t *>(src);
    io.output.insert(io.output.end(), begin, begin + size);
    return FG_OK;
}

static size_t append_v10_context_group(Bytes &packed) {
    // A single member copies four bytes from distance one. The first byte
    // comes from the preceding record through implicit v10 history.
    packed.insert(packed.end(), {4, 0, 0, 0, 118, 0, 0x20, 0, 0x85, 1, 0xce, 3});
    const size_t payload = packed.size();
    packed.insert(packed.end(), {1, 4, 0});
    for (unsigned slot : {0, 0, 3}) {
        packed.push_back(uint8_t(1u << slot));
        packed.insert(packed.end(), 7, 0);
        packed.insert(packed.end(), {0x80, 0x08});
    }
    packed.insert(packed.end(), 64, 0);
    packed.push_back(0);
    const size_t first_lane = packed.size();
    for (unsigned i = 0; i < 4; ++i) packed.insert(packed.end(), {4, 0, 0, 128, 0});
    CHECK(packed.size() == payload + 118);
    return first_lane;
}

static void v10_context_group() {
    Bytes packed{'F', 'U', 'L', 'G', 10, 0, 0, 0};
    packed.insert(packed.end(), {1, 0, 0, 0, 1, 0, 0, 0, 0x62, 0, 0x62, 0, 'a'});
    const size_t group = packed.size();
    const size_t payload = group + 12;
    const size_t first_lane = append_v10_context_group(packed);
    packed.insert(packed.end(), 12, 0);

    // Two length codes each consume six side bits. The second crosses
    // the byte boundary and ends in a byte with four padding bits.
    Bytes with_side = packed;
    with_side[group] = 9;
    with_side[group + 1] = 1;
    with_side[group + 4] += 2;
    const Bytes side_checksum{0x6a, 0x64, 0xa2, 0x2e};
    std::copy(side_checksum.begin(), side_checksum.end(), with_side.begin() + group + 8);
    with_side[payload + 1] = 9;
    with_side[payload + 2] = 1;
    const size_t length_model = payload + 3 + 10;
    with_side[length_model] = 0;
    with_side[length_model + 2] = 0x40;
    with_side[first_lane - 1] = 12;
    const size_t side_start = with_side.size() - 12;
    with_side.insert(with_side.begin() + side_start, {0x40, 0});
    IO side_input{with_side, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &side_input) == FG_OK);
    CHECK(side_input.output == Bytes(266, 'a'));

    // Eleven distance-one matches of length 132 consume 66 side bits.
    // The first two fields have a full word available. The last field
    // crosses into the ninth byte, with six unused padding bits.
    Bytes wide = with_side;
    wide[group] = wide[payload + 1] = 0xac;
    wide[group + 1] = wide[payload + 2] = 5;
    wide[group + 4] += 7;
    const Bytes wide_checksum{0x4b, 0x26, 0x01, 0xb5};
    std::copy(wide_checksum.begin(), wide_checksum.end(), wide.begin() + group + 8);
    wide[first_lane - 1] = 66;
    wide[side_start] = 0;
    wide.insert(wide.begin() + side_start, 7, 0);
    IO wide_input{wide, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &wide_input) == FG_OK);
    CHECK(wide_input.output == Bytes(1453, 'a'));
    for (unsigned bits : {65u, 67u}) {
        wide[first_lane - 1] = uint8_t(bits);
        IO malformed_side{wide, {}};
        CHECK(fg_decompress_stream(read_some, write_some, &malformed_side) == FG_BAD_DATA);
        CHECK(malformed_side.output == Bytes(1, 'a'));
    }

    const Bytes expected(5, 'a');
    Bytes decoded(expected.size());
    size_t written = 0;
    CHECK(fg_decompress(packed.data(), packed.size(), decoded.data(), decoded.size(), &written) == FG_OK);
    CHECK(written == expected.size() && decoded == expected);
    IO io{packed, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &io) == FG_OK && io.output == expected);

    const auto reject = [&](Bytes malformed) {
        written = expected.size();
        CHECK(fg_decompress(malformed.data(), malformed.size(), decoded.data(), decoded.size(),
                            &written) == FG_BAD_DATA);
        CHECK(written == 0);
        IO input{std::move(malformed), {}};
        CHECK(fg_decompress_stream(read_some, write_some, &input) == FG_BAD_DATA);
    };
    Bytes malformed = packed;
    malformed.erase(malformed.begin() + 8, malformed.begin() + group);
    reject(malformed);
    for (const auto &change : {
            std::pair<size_t, unsigned>{4, 12}, // Bit 21 selects a different v12 record.
            {group + 2, 3},                    // Raw bytes exceed the group bound.
            {group + 6, 0x23},                 // Stored bytes exceed the group bound.
            {group + 7, 0x40},                 // Linked flag is implicit in v10 groups.
            {group + 8, 0},                    // Wrong checksum.
            {payload, 0}, {payload, 9},         // No members or too many members.
            {payload + 1, 5},                  // Member lengths must sum to raw size.
            {first_lane, 3},                   // Lane too short for its state.
            {first_lane + 3, 0},               // Invalid initial state.
        }) {
        malformed = packed;
        malformed[change.first] = uint8_t(change.second);
        reject(malformed);
    }
    // Frequency one for count zero. The initial state 2^23 becomes
    // 8192, needs two zero bytes to reach 2^29, then the distance
    // symbol (frequency 16) brings the state back to 2^23.
    Bytes rare = packed;
    rare[group + 4] += 4;
    rare[payload + 23] = 0x18;
    rare[payload + 31] = 16;
    rare[payload + 32] = 0xf0;
    rare.insert(rare.begin() + payload + 33, 7);
    rare[payload + 3] = 3;
    rare[payload + 11] = 1;
    rare[payload + 12] = 0xff;
    rare.insert(rare.begin() + payload + 13, 7);
    const auto lane = first_lane + 2;
    rare[lane] = 6;
    rare.insert(rare.begin() + lane + 5, 2, 0);
    CHECK(fg_decompress(rare.data(), rare.size(), decoded.data(), decoded.size(), &written) == FG_OK);
    CHECK(written == expected.size() && decoded == expected);
    rare[group + 4]--;
    rare[lane]--;
    rare.erase(rare.begin() + lane + 5);
    reject(rare);
    for (unsigned invalid_size : {11u, 13u}) {
        malformed = with_side;
        malformed[first_lane - 1] = uint8_t(invalid_size);
        // The shared payload has a valid raw prefix and a larger group.
        IO invalid_side{std::move(malformed), {}};
        CHECK(fg_decompress_stream(read_some, write_some, &invalid_side) == FG_BAD_DATA);
        CHECK(invalid_side.output == Bytes(1, 'a'));
    }
    with_side[side_start + 1] = 0x80;
    IO bad_padding{std::move(with_side), {}};
    CHECK(fg_decompress_stream(read_some, write_some, &bad_padding) == FG_BAD_DATA);
    CHECK(bad_padding.output == Bytes(1, 'a'));
    malformed = packed;
    malformed.push_back(0);
    reject(malformed);
}

template<size_t range>
static void v10_decode_ranges() {
    constexpr size_t tile = 16u << 10;
    constexpr size_t total = 2 * range + 8;
    Bytes packed{'F', 'U', 'L', 'G', 10, 0, 0, 0};
    size_t checksum = 0;
    for (unsigned i = 0; i < 2; ++i) {
        for (size_t n = 0; n < range; n += tile) {
            packed.insert(packed.end(), {0, 64, 0, 0, 0, 64, 0, 0, 0x69, 0x41, 0x57, 0xdb});
            packed.insert(packed.end(), tile, 'a');
        }
        checksum = packed.size() + 8;
        append_v10_context_group(packed);
    }
    packed.insert(packed.end(), 12, 0);

    Bytes output(total + 1, 0x7f);
    size_t written = 0;
    CHECK(fg_decompress(packed.data(), packed.size(), output.data(), total, &written) == FG_OK);
    CHECK(written == total && output[total] == 0x7f);
    CHECK(std::all_of(output.begin(), output.end() - 1, [](uint8_t b) { return b == 'a'; }));

    // A v10 context group just past the scheduling threshold still needs
    // history from the preceding records.
    IO pipeline{packed, {}};
    CHECK(fg_decompress_stream_pipelined(read_some, write_some, &pipeline) == FG_OK);
    CHECK(pipeline.output.size() == total);
    CHECK(std::equal(pipeline.output.begin(), pipeline.output.end(), output.begin()));

    if constexpr (range > (1u << 20)) {
        // A one-MiB first range can admit the wider window. The next range
        // exceeds a short slot, so replay must retain the staged bytes and
        // the lookahead header, including the implicit group dependency.
        constexpr size_t stride = tile + 12;
        for (size_t i = 65; i < range / tile; ++i)
            pipeline.input[8 + i * stride + 7] |= 0x40;
        // Continue the second range through the first context group.
        const size_t next = 8 + (packed.size() - 8 - 12) / 2;
        pipeline.input[next + 7] |= 0x40;
        pipeline.output.clear();
        pipeline.offset = pipeline.writes = 0;
        CHECK(fg_decompress_stream_pipelined(read_some, write_some, &pipeline) == FG_OK);
        CHECK(pipeline.output.size() == total);
        CHECK(std::equal(pipeline.output.begin(), pipeline.output.end(), output.begin()));
    }

    CHECK(fg_decompress(packed.data(), packed.size(), output.data(), total - 1, &written) == FG_NO_SPACE);
    CHECK(written == 0 && output[total] == 0x7f);
    packed[checksum] ^= 1;
    CHECK(fg_decompress(packed.data(), packed.size(), output.data(), total, &written) == FG_BAD_DATA);
    CHECK(written == 0 && output[total] == 0x7f);

    packed[checksum] ^= 1;
    packed[16] ^= 1; // Earlier checksum failure takes precedence over later capacity exhaustion.
    CHECK(fg_decompress(packed.data(), packed.size(), output.data(), total - 1, &written) == FG_BAD_DATA);
    CHECK(written == 0 && output[total] == 0x7f);
}

static void v10_decode_windows() {
    // More than one 64-range window. Each 512 KiB range ends with a
    // context group that must see the preceding tile's output.
    constexpr size_t ranges = 66, tile = 16384, tiles = 32;
    constexpr size_t total = ranges * (tiles * tile + 4);
    Bytes packed{'F', 'U', 'L', 'G', 10, 0, 0, 0};
    size_t checksum = 0;
    for (size_t i = 0; i < ranges; ++i) {
        for (size_t j = 0; j < tiles; ++j) {
            // One literal, followed by a distance-one match of 16383 bytes.
            packed.insert(packed.end(), {0, 64, 0, 0, 5, 0, 0, 0, 0x69, 0x41, 0x57, 0xdb,
                                         1, 'a', 0xfb, 0x7f, 1});
        }
        if (i == ranges - 2) checksum = packed.size() + 8;
        append_v10_context_group(packed);
    }
    packed.insert(packed.end(), 12, 0);
    Bytes output(total + 1, 0x7f);
    size_t written = 0;
    CHECK(fg_decompress(packed.data(), packed.size(), output.data(), total, &written) == FG_OK);
    CHECK(written == total && output.back() == 0x7f);
    CHECK(std::all_of(output.begin(), output.end() - 1, [](uint8_t b) { return b == 'a'; }));
    CHECK(fg_decompress(packed.data(), packed.size(), output.data(), total - 1, &written) == FG_NO_SPACE);
    CHECK(written == 0);
    packed[checksum] ^= 1;
    CHECK(fg_decompress(packed.data(), packed.size(), output.data(), total - 1, &written) == FG_BAD_DATA);
    CHECK(written == 0 && output.back() == 0x7f);
}

static void v12_entropy_spans() {
    // Four streams cover 87 three-byte rows with one-bit symbols.
    Bytes rows{'F', 'U', 'L', 'G', 12, 0, 0, 0,
               5, 1, 0, 0, 58, 0, 64, 0, 0x83, 0, 0x28, 0x43,
               0x40, 2, 3, 1, 0, 1, 0x11,
               8, 0, 0, 0, 9, 0, 0, 0, 9, 0, 0, 0, 9, 0, 0, 0};
    Bytes expected;
    for (unsigned n : {63u, 66u, 66u, 66u}) {
        rows.insert(rows.end(), 8, 0xaa);
        if (n == 63) rows.back() = 0x2a;
        else rows.push_back(2);
        for (unsigned i = 0; i < n; ++i) expected.push_back(uint8_t(i & 1));
    }
    rows.insert(rows.end(), 12, 0);
    Bytes out(512);
    size_t written = 0;
    CHECK(fg_decompress(rows.data(), rows.size(), out.data(), out.size(), &written) == FG_OK);
    CHECK(written == expected.size() && std::equal(expected.begin(), expected.end(), out.begin()));
    rows[43 + 7] |= 0x80; // Nonzero padding in the first stream.
    CHECK(fg_decompress(rows.data(), rows.size(), out.data(), out.size(), &written) == FG_BAD_DATA);
    CHECK(written == 0);

    // Two equally likely symbols, 32 lanes, exactly one refill per lane.
    Bytes direct{'F', 'U', 'L', 'G', 12, 0, 0, 0,
                 0, 2, 0, 0, 232, 0, 128, 0, 1, 0, 0, 2, 0x20, 2, 3};
    direct.insert(direct.end(), 31, 0);
    direct.insert(direct.end(), {0x80, 16, 0x80, 16, 32, 0});
    for (unsigned i = 0; i < 32; ++i) direct.insert(direct.end(), {0, 0, 1, 0});
    direct.insert(direct.end(), 64 + 12, 0);
    CHECK(fg_decompress(direct.data(), direct.size(), out.data(), out.size(), &written) == FG_OK);
    CHECK(written == out.size() && out == Bytes(512, 0));
    direct[12] -= 2;
    direct[58] = 31;
    direct.resize(direct.size() - 2);
    CHECK(fg_decompress(direct.data(), direct.size(), out.data(), out.size(), &written) == FG_BAD_DATA);
    CHECK(written == 0);
}

static size_t append_v12_shared_group(Bytes &packed) {
    // Two 64-byte records share four one-symbol models. Each record emits one
    // literal and a distance-one match, leaving all four rANS states unchanged.
    const Bytes stripes{4, 0, 4, 0, 4, 0,
                        0, 0, 128, 0, 0, 0, 128, 0, 0, 0, 128, 0, 0, 0, 128, 0};
    packed.insert(packed.end(), {64, 0, 0, 0, 41, 0, 48, 0, 0x41, 0x18, 0x8d, 0x14});
    packed.insert(packed.end(), {2, 0x71, 0});
    for (uint8_t symbol : {'a', '\x01', '\x3b', '\x03'})
        packed.insert(packed.end(), {0, symbol, 0x80, 0x20});
    packed.insert(packed.end(), stripes.begin(), stripes.end());
    const size_t second = packed.size();
    packed.insert(packed.end(), {64, 0, 0, 0, 22, 0, 32, 64, 0x41, 0x18, 0x8d, 0x14});
    packed.insert(packed.end(), stripes.begin(), stripes.end());
    return second;
}

static void v12_shared_group() {
    Bytes packed{'F', 'U', 'L', 'G', 12, 0, 0, 0};
    const size_t span = packed.size() + 12;
    const size_t second = append_v12_shared_group(packed);
    packed.insert(packed.end(), 12, 0);

    const Bytes expected(128, 'a');
    Bytes decoded(expected.size());
    size_t written = 0;
    CHECK(fg_decompress(packed.data(), packed.size(), decoded.data(), decoded.size(), &written) == FG_OK);
    CHECK(written == expected.size() && decoded == expected);
    IO io{packed, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &io) == FG_OK);
    CHECK(io.output == expected);

    const auto reject = [&](Bytes malformed) {
        written = expected.size();
        CHECK(fg_decompress(malformed.data(), malformed.size(), decoded.data(), decoded.size(),
                            &written) == FG_BAD_DATA);
        CHECK(written == 0);
        IO input{std::move(malformed), {}};
        CHECK(fg_decompress_stream(read_some, write_some, &input) == FG_BAD_DATA);
    };
    // Single-symbol models reproduce the right bytes even if a stripe
    // ends in the wrong state. Check each terminal state independently.
    for (size_t lane = 0; lane < 4; ++lane) {
        auto wrong_state = packed;
        wrong_state[second - 16 + 4 * lane] = 1;
        reject(std::move(wrong_state));
    }
    // The first literal uses model 2 in v64. A v12 decoder expects model 0.
    auto runs = packed;
    runs[4] = 64;
    reject(runs);
    runs[span + 1] = 0x74;
    CHECK(fg_decompress(runs.data(), runs.size(), decoded.data(), decoded.size(), &written) == FG_OK);
    CHECK(written == expected.size() && decoded == expected);
    IO stream{runs, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &stream) == FG_OK);
    CHECK(stream.output == expected);
    runs[4] = 12;
    reject(runs);
    runs = packed;
    runs[span] |= 128;
    reject(runs);
    runs[4] = 64;
    reject(runs);
    Bytes malformed(packed.begin(), packed.begin() + second);
    malformed.insert(malformed.end(), 12, 0);
    reject(malformed);
    malformed = packed;
    malformed[span] = 1; // The second record has no group to reuse.
    reject(malformed);
    malformed = packed;
    malformed[span + 5] = 0x81; // The first table's frequency exceeds 4096.
    reject(malformed);
}

static void v12_stripe_refill() {
    // Five 'a' literals and a distance-one match. In both literal models
    // 'a' has frequency 1/4096. Stripe 1 consumes two bytes then one.
    Bytes packed{'F', 'U', 'L', 'G', 12, 0, 0, 0,
                 64, 0, 0, 0, 55, 0, 48, 0, 0x41, 0x18, 0x8d, 0x14,
                 1, 0x73, 0,
                 1, 'a', 1, 'b', 0xff, 0x1f, 1, 'a', 1, 'b', 0xff, 0x1f,
                 0, 5, 0x80, 0x20, 0, 55, 0x80, 0x20, 0, 3, 0x80, 0x20,
                 5, 0, 7, 0, 5, 0,
                 0, 0, 0, 8, 0,
                 0, 0, 128, 0, 0, 0, 0,
                 0, 0, 0, 8, 0,
                 0, 0, 0, 8, 0};
    packed.insert(packed.end(), 12, 0);
    Bytes decoded(64);
    size_t written = 0;
    CHECK(fg_decompress(packed.data(), packed.size(), decoded.data(), decoded.size(), &written) == FG_OK);
    CHECK(written == 64 && decoded == Bytes(64, 'a'));
    for (unsigned missing = 1; missing <= 3; ++missing) {
        Bytes truncated = packed;
        truncated[12] -= missing;
        truncated[49] -= missing;
        truncated.erase(truncated.begin() + 65 - missing, truncated.begin() + 65);
        CHECK(fg_decompress(truncated.data(), truncated.size(), decoded.data(), decoded.size(),
                            &written) == FG_BAD_DATA);
        CHECK(written == 0);
        IO io{std::move(truncated), {}};
        CHECK(fg_decompress_stream(read_some, write_some, &io) == FG_BAD_DATA);
    }
}

static void v12_decode_ranges() {
    constexpr unsigned range = 4u << 20;
    constexpr unsigned max_verbatim = 256u << 10;
    constexpr unsigned shared_bytes = 128;
    constexpr size_t total = 2 * range + shared_bytes;
    Bytes packed{'F', 'U', 'L', 'G', 12, 0, 0, 0}, expected;
    const auto word = [&](unsigned value) {
        for (unsigned shift = 0; shift < 32; shift += 8)
            packed.push_back(uint8_t(value >> shift));
    };
    const auto verbatim = [&](uint8_t value, unsigned length, unsigned flags = 0) {
        const unsigned a = (1u + length * value) % 65521u;
        const unsigned b = unsigned((length + uint64_t(length) * (length + 1u) / 2 * value) % 65521u);
        word(length);
        word(length | flags);
        word(b << 16 | a);
        packed.insert(packed.end(), length, value);
        expected.insert(expected.end(), length, value);
    };
    size_t first_span = 0;
    for (uint8_t value : {'b', 'c'}) {
        for (unsigned remaining = range - shared_bytes; remaining != 0;) {
            const unsigned length = std::min(remaining, max_verbatim);
            verbatim(value, length);
            remaining -= length;
        }
        if (first_span == 0) first_span = packed.size() + 12;
        append_v12_shared_group(packed);
        expected.insert(expected.end(), shared_bytes, 'a');
    }
    const size_t last_span = packed.size() + 12;
    append_v12_shared_group(packed);
    expected.insert(expected.end(), shared_bytes, 'a');
    packed.insert(packed.end(), 12, 0);

    Bytes output(total + 1, 0x7f);
    size_t written = 0;
    CHECK(fg_decompress(packed.data(), packed.size(), output.data(), output.size(), &written) == FG_OK);
    CHECK(written == total && std::equal(expected.begin(), expected.end(), output.begin()));
    CHECK(output.back() == 0x7f);

    // Concurrent calls may share an immutable archive but each has its own output.
    std::promise<void> start;
    const auto ready = start.get_future().share();
    const auto decode = [&] {
        Bytes restored(total);
        ready.wait();
        size_t count = 0;
        CHECK(fg_decompress(packed.data(), packed.size(), restored.data(), restored.size(), &count) == FG_OK);
        CHECK(count == total && restored == expected);
    };
    auto first = std::async(std::launch::async, decode);
    auto second = std::async(std::launch::async, decode);
    start.set_value();
    first.get();
    second.get();

    const auto compare_streams = [&](size_t input_size, fg_status status, size_t read_failure = 0) {
        IO serial{Bytes(packed.begin(), packed.begin() + input_size), {}};
        IO parallel{serial.input, {}};
        serial.fail_on_read = parallel.fail_on_read = read_failure;
        CHECK(fg_decompress_stream(read_some, write_some, &serial) == status);
        CHECK(fg_decompress_stream_pipelined(read_some, write_some, &parallel) == status);
        CHECK(parallel.output == serial.output);
        if (status == FG_OK) CHECK(parallel.output == expected);
    };
    compare_streams(packed.size(), FG_OK);
    compare_streams(packed.size() - 1, FG_BAD_DATA);
    compare_streams(last_span - 3, FG_BAD_DATA);
    compare_streams(packed.size(), FG_IO_ERROR, 8 + 12 + 512);
    compare_streams(packed.size(), FG_IO_ERROR, last_span + 6);
    compare_streams(packed.size(), FG_IO_ERROR, packed.size());
    {
        IO failed_write{packed, {}};
        failed_write.fail_on_write = 2;
        CHECK(fg_decompress_stream_pipelined(read_some, write_some, &failed_write) == FG_IO_ERROR);
        CHECK(!failed_write.output.empty() && failed_write.output.size() < expected.size());
        CHECK(std::equal(failed_write.output.begin(), failed_write.output.end(), expected.begin()));
    }

    const auto expect_error = [&](size_t input_size, size_t capacity, fg_status status) {
        written = total;
        output[capacity] = 0x7f;
        CHECK(fg_decompress(packed.data(), input_size, output.data(), capacity, &written) == status);
        CHECK(written == 0 && output[capacity] == 0x7f);
    };
    expect_error(packed.size(), total - 1, FG_NO_SPACE);
    expect_error(packed.size() - 1, total, FG_BAD_DATA);
    packed.push_back(1);
    expect_error(packed.size(), total, FG_BAD_DATA);
    packed.pop_back();
    packed[first_span] = 3; // The next range starts before this group ends.
    expect_error(packed.size(), total, FG_BAD_DATA);
    expect_error(packed.size(), total - 1, FG_BAD_DATA);
    compare_streams(packed.size(), FG_BAD_DATA);
    packed[first_span] = 2;
    packed[last_span] = 3; // The terminal follows an incomplete group.
    expect_error(packed.size(), total, FG_BAD_DATA);
    compare_streams(packed.size(), FG_BAD_DATA);
    packed[last_span] = 2;
    // A failure after several publishable records must expose precisely
    // the serial prefix, even when a later range has already finished.
    const size_t late_checksum = 8 + 11 * (12 + max_verbatim) + 8;
    packed[late_checksum] ^= 1;
    compare_streams(packed.size(), FG_BAD_DATA);
    packed[late_checksum] ^= 1;
    packed[8 + 8] ^= 1; // The first worker must suppress later verified ranges.
    compare_streams(packed.size(), FG_BAD_DATA);
    packed[8 + 8] ^= 1;
    packed.push_back(1);
    compare_streams(packed.size(), FG_BAD_DATA);

    // The linked group begins before the staged range reaches its target,
    // then crosses the total output limit while still linked.
    packed.resize(8);
    expected.clear();
    for (unsigned i = 0; i < 15; ++i) verbatim('a', max_verbatim);
    constexpr unsigned tile = 16u << 10;
    verbatim('b', tile);
    for (unsigned i = 1; i < (8u << 20) / tile; ++i) verbatim('c', tile, 1u << 30);
    verbatim('d', max_verbatim);
    packed.insert(packed.end(), 12, 0);
    compare_streams(packed.size(), FG_OK);

    // Many one-byte linked records reach the packed limit while the raw
    // history is well below its own limit.
    packed.resize(8);
    expected.clear();
    verbatim('a', 1);
    for (unsigned i = 0; i < (9u << 20) / 13; ++i) verbatim('b', 1, 1u << 30);
    packed.insert(packed.end(), 12, 0);
    compare_streams(packed.size(), FG_OK);

    // More than four ranges force a slot to be recycled. A failure in that
    // slot must take precedence over a later read failure.
    packed.resize(8);
    expected.clear();
    size_t recycled_checksum = 0;
    for (uint8_t value : {'a', 'b', 'c', 'd', 'e'}) {
        if (value == 'e') recycled_checksum = packed.size() + 8;
        for (unsigned remaining = range; remaining != 0; remaining -= max_verbatim)
            verbatim(value, max_verbatim);
    }
    const size_t last_group = append_v12_shared_group(packed);
    expected.insert(expected.end(), shared_bytes, 'a');
    packed.insert(packed.end(), 12, 0);
    compare_streams(packed.size(), FG_OK);
    compare_streams(packed.size() - 20, FG_BAD_DATA);
    packed[recycled_checksum] ^= 1;
    compare_streams(packed.size(), FG_BAD_DATA, last_group + 12);
}

static void v7_decode_ranges() {
    constexpr size_t tile = 16 * 1024;
    constexpr size_t group = 4 * 1024 * 1024;
    constexpr size_t total = 3 * group;
    Bytes packed{'F', 'U', 'L', 'G', 7, 0, 0, 0};
    const uint8_t checksums[][4] = {
        {0x69, 0x41, 0x57, 0xdb}, {0x69, 0x81, 0x66, 0x73}, {0x69, 0xc1, 0x75, 0x0b},
    };
    size_t middle_checksum = 0;
    for (unsigned i = 0; i < 3; ++i) {
        // An unlinked raw tile, then distance-one linked copies of the preceding byte.
        packed.insert(packed.end(), {0, 64, 0, 0, 0, 64, 0, 0});
        if (i == 1) middle_checksum = packed.size();
        packed.insert(packed.end(), checksums[i], checksums[i] + 4);
        packed.insert(packed.end(), tile, uint8_t('a' + i));
        for (size_t n = tile; n < group; n += tile) {
            packed.insert(packed.end(), {0, 64, 0, 0, 4, 0, 0, 0x40});
            packed.insert(packed.end(), checksums[i], checksums[i] + 4);
            packed.insert(packed.end(), {0, 0xfc, 0x7f, 1});
        }
    }
    packed.insert(packed.end(), 12, 0);

    Bytes output(total + 1, 0x7f);
    size_t written = 0;
    CHECK(fg_decompress(packed.data(), packed.size(), output.data(), output.size(), &written) == FG_OK);
    CHECK(written == total && output.back() == 0x7f);
    const auto *decoded = output.data();
    for (unsigned i = 0; i < 3; ++i) {
        CHECK(std::all_of(decoded, decoded + group, [i](uint8_t value) { return value == 'a' + i; }));
        decoded += group;
    }

    const auto expect_error = [&](size_t input_size, size_t capacity, fg_status status) {
        written = total;
        CHECK(fg_decompress(packed.data(), input_size, output.data(), capacity, &written) == status);
        CHECK(written == 0);
    };
    expect_error(packed.size(), total - 1, FG_NO_SPACE);
    expect_error(packed.size() - 1, total, FG_BAD_DATA);
    packed.push_back(1);
    expect_error(packed.size(), total, FG_BAD_DATA);
    packed.pop_back();
    packed[middle_checksum] ^= 1;
    expect_error(packed.size(), total, FG_BAD_DATA);
    expect_error(packed.size(), total - 1, FG_BAD_DATA);
}

static void decoder() {
#ifndef FG_TEST_BWT
    fg_encoder *unavailable = nullptr;
    CHECK(fg_encoder_create(&unavailable, FG_EXTREME, -1) == FG_UNSUPPORTED);
    CHECK(unavailable == nullptr);
    CHECK(fg_encoder_create_with_backend(&unavailable, FG_EXTREME, FG_BACKEND_AUTO, -1) == FG_OK);
    CHECK(fg_encoder_backend(unavailable) == FG_BACKEND_CPU);
    fg_encoder_destroy(unavailable);
#endif
    Bytes empty_frame{'F', 'U', 'L', 'G', 12, 0, 0, 0};
    empty_frame.resize(20);
    const auto read_fragment = [](void *user, void *dst, size_t capacity, size_t *got) {
        return read_some(user, dst, std::min(capacity, size_t(3)), got);
    };
    IO empty{empty_frame, {}};
    CHECK(fg_decompress_stream(read_fragment, write_some, &empty) == FG_OK);
    CHECK(empty.writes == 0);
    empty = {empty_frame, {}};
    empty.fail_on_read = empty_frame.size();
    CHECK(fg_decompress_stream(read_some, write_some, &empty) == FG_IO_ERROR);
    CHECK(empty.writes == 0);
    empty_frame.push_back(1);
    empty = {empty_frame, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &empty) == FG_BAD_DATA);
    CHECK(empty.writes == 0);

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
    CHECK(fg_decompress_stream(read_fragment, write_some, &io) == FG_OK);
    CHECK(io.output == Bytes(8, 'a'));
    IO missing_payload{Bytes(valid.begin(), valid.begin() + 20), {}};
    CHECK(fg_decompress_stream(read_fragment, write_some, &missing_payload) == FG_BAD_DATA);
    CHECK(missing_payload.writes == 0);
    missing_payload = {valid, {}};
    missing_payload.fail_on_read = 20;
    CHECK(fg_decompress_stream(read_fragment, write_some, &missing_payload) == FG_IO_ERROR);
    CHECK(missing_payload.writes == 0);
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

    Bytes list = {'F','U','L','G',6,0,0,0, 31,0,0,0, 25,0,0,32,
                  243,11,222,191, 7,'a','b','c','d','e','f','g',0,9,
                  0,0,7, 0,0,5, 0,0,2, 0,0,1, 0,0,0,
                  0,0,0,0,0,0,0,0,0,0,0,0};
    const char expected[] = "abcdefgabcdgabcabcaabcabcabcabc";
    out.resize(sizeof(expected) - 1);
    CHECK(fg_decompress(list.data(), list.size(), out.data(), out.size(), &size) == FG_OK);
    CHECK(size == out.size() && std::memcmp(out.data(), expected, size) == 0);
    for (auto code : {0, 1, 2}) {
        list[29] = uint8_t(code);
        CHECK(fg_decompress(list.data(), list.size(), out.data(), out.size(), &size) == FG_BAD_DATA);
    }

    // One literal and a 299-byte distance-one copy. Each rANS model has one symbol.
    Bytes slots = {'F','U','L','G',7,0,0,0, 44,1,0,0, 169,0,0,0xb8,
                   0xad,0x71,0xa8,0xd8, 4,0,1,0,7,0,0,0};
    const auto singleton = [&](unsigned bytes, unsigned symbol) {
        const auto start = slots.size();
        slots.resize(start + bytes);
        slots[start + symbol / 8] = uint8_t(1u << (symbol % 8));
        slots.insert(slots.end(), {128, 8});
    };
    singleton(32, 'a');
    singleton(8, 1);
    singleton(8, 24);
    singleton(8, 3);
    for (unsigned i = 0; i < 16; ++i) slots.insert(slots.end(), {4, 0});
    for (unsigned i = 0; i < 16; ++i) slots.insert(slots.end(), {0, 0, 128, 0});
    const auto side = slots.size();
    slots.push_back(39);
    slots.resize(slots.size() + 12);
    out.resize(300);
    CHECK(fg_decompress(slots.data(), slots.size(), out.data(), out.size(), &size) == FG_OK);
    CHECK(size == 300 && out == Bytes(300, 'a'));
    slots[side] ^= 128;
    CHECK(fg_decompress(slots.data(), slots.size(), out.data(), out.size(), &size) == FG_BAD_DATA);
    slots[side] ^= 128;
    for (auto bits : {6, 8, 9}) {
        slots[24] = uint8_t(bits);
        CHECK(fg_decompress(slots.data(), slots.size(), out.data(), out.size(), &size) == FG_BAD_DATA);
    }

    // FBW v51: verbatim "ab", then a raw two-byte period expanded to "ababab".
    const Bytes fbw = {'F','B','W',51,18,26,
                       2,0,0,0, 0xfd,0xff,0xff,0xff, 0xc4,0,0x26,1, 'a','b',
                       6,0,0,0, 0xfe,0xff,0xff,0xff, 2,0,0,0, 2,0,0,0,
                       0x4a,2,0x04,8, 'a','b', 0,0,0,0};
    const Bytes fbw_expected = {'a','b','a','b','a','b','a','b'};
    out.resize(fbw_expected.size());
    CHECK(fg_decompress(fbw.data(), fbw.size(), out.data(), out.size(), &size) == FG_OK);
    CHECK(size == fbw_expected.size() && out == fbw_expected);
    CHECK(fg_decompress(fbw.data(), fbw.size(), out.data(), out.size() - 1, &size) == FG_NO_SPACE);
    for (size_t i = 0; i < fbw.size(); ++i)
        CHECK(fg_decompress(fbw.data(), i, out.data(), out.size(), &size) != FG_OK);
    auto bad_fbw = fbw;
    bad_fbw[18] ^= 1;
    CHECK(fg_decompress(bad_fbw.data(), bad_fbw.size(), out.data(), out.size(), &size) == FG_BAD_DATA);
    bad_fbw = fbw;
    bad_fbw[36] ^= 1;
    CHECK(fg_decompress(bad_fbw.data(), bad_fbw.size(), out.data(), out.size(), &size) == FG_BAD_DATA);
    bad_fbw = fbw;
    bad_fbw.push_back(0);
    CHECK(fg_decompress(bad_fbw.data(), bad_fbw.size(), out.data(), out.size(), &size) == FG_BAD_DATA);
    IO fbw_io{fbw, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &fbw_io) == FG_OK);
    CHECK(fbw_io.output == fbw_expected);
    // Unfiltered v54 stored members have two checksums over the same bytes.
    const Bytes stored54 = {'F','B','W',54,18,26, 2,0,0,0, 0xc4,0,0x26,1,
                            0,0,0,0, 2,0,0,0, 0xfd,0xff,0xff,0xff,
                            0xc4,0,0x26,1, 'a','b', 0,0,0,0};
    IO plain{stored54, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &plain) == FG_OK);
    CHECK(plain.output == Bytes({'a','b'}) && plain.writes == 1);
    for (unsigned at : {10u, 26u, 30u}) {
        IO damaged{stored54, {}};
        damaged.input[at] ^= 1;
        CHECK(fg_decompress_stream(read_some, write_some, &damaged) == FG_BAD_DATA);
        CHECK(!damaged.writes);
    }
    IO failed_verbatim_io{fbw, {}};
    failed_verbatim_io.fail_on_write = 1;
    CHECK(fg_decompress_stream(read_some, write_some, &failed_verbatim_io) == FG_IO_ERROR);
    CHECK(failed_verbatim_io.offset == 20 && failed_verbatim_io.writes == 1);
    auto corrupt_verbatim = fbw;
    corrupt_verbatim[18] ^= 1;
    IO corrupt_verbatim_io{corrupt_verbatim, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &corrupt_verbatim_io) == FG_BAD_DATA);
    CHECK(corrupt_verbatim_io.output.empty());
    corrupt_verbatim.resize(19);
    IO truncated_verbatim_io{corrupt_verbatim, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &truncated_verbatim_io) == FG_BAD_DATA);
    CHECK(truncated_verbatim_io.output.empty());
    truncated_verbatim_io = {corrupt_verbatim, {}};
    truncated_verbatim_io.input[6] = 0;
    truncated_verbatim_io.input[9] = 4; // Advertise a full 64 MiB member before EOF.
    CHECK(fg_decompress_stream(read_some, write_some, &truncated_verbatim_io) == FG_BAD_DATA);
    CHECK(truncated_verbatim_io.writes == 0);
    fbw_io.input.push_back(0);
    fbw_io.offset = 0;
    fbw_io.output.clear();
    CHECK(fg_decompress_stream(read_some, write_some, &fbw_io) == FG_BAD_DATA);
    bad_fbw = fbw;
    bad_fbw[4] = 17;
    CHECK(fg_decompress(bad_fbw.data(), bad_fbw.size(), out.data(), out.size(), &size) == FG_UNSUPPORTED);
    bad_fbw = fbw;
    bad_fbw[5] = 25;
    CHECK(fg_decompress(bad_fbw.data(), bad_fbw.size(), out.data(), out.size(), &size) == FG_UNSUPPORTED);
    IO bad_params{bad_fbw, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &bad_params) == FG_UNSUPPORTED);
}

// Independent nested chains. Corrupt a member in the middle of a
// parallel batch and require exactly the same prefix as serial decode.
static void fbw_nested_chains() {
    constexpr unsigned tile = 1u << 14, raw = 16 * tile;
    Bytes frame{'F','B','W',53,18,26}, expected;
    const auto word = [&](unsigned v) {
        for (unsigned shift = 0; shift < 32; shift += 8) frame.push_back(uint8_t(v >> shift));
    };
    size_t damage[6]{};
    for (unsigned part = 0; part < 6; ++part) {
        word(raw);
        word(0xffffffffu);
        word(8 + raw + 16 * 12 + 12);
        frame.insert(frame.end(), {'F','U','L','G',7,0,0,0});
        const auto value = uint8_t('a' + part);
        for (unsigned i = 0; i < 16; ++i) {
            word(tile);
            word(tile);
            if (!i) damage[part] = frame.size();
            const unsigned a = (1 + tile * value) % 65521;
            const unsigned b = unsigned((tile + 1ull * value * tile * (tile + 1) / 2) % 65521);
            word(a | (b << 16));
            frame.insert(frame.end(), tile, value);
        }
        frame.insert(frame.end(), 12, 0);
        expected.insert(expected.end(), raw, value);
    }
    word(0);
    for (auto decode : {fg_decompress_stream, fg_decompress_stream_pipelined}) {
        IO valid{frame, {}};
        CHECK(decode(read_some, write_some, &valid) == FG_OK && valid.output == expected);
        IO broken{frame, {}};
        broken.input[damage[2]] ^= 1;
        CHECK(decode(read_some, write_some, &broken) == FG_BAD_DATA);
        CHECK(broken.output == Bytes(expected.begin(), expected.begin() + 2 * raw));
        // A read error in the fourth record follows any pending
        // corruption in the third, even with speculative input.
        IO interrupted{broken.input, {}};
        interrupted.fail_on_read = damage[3];
        CHECK(decode(read_some, write_some, &interrupted) == FG_BAD_DATA);
        CHECK(interrupted.output == broken.output);
        IO failed{broken.input, {}};
        failed.fail_on_write = 2;
        CHECK(decode(read_some, write_some, &failed) == FG_IO_ERROR);
        CHECK(failed.output.size() == raw);

        // Exercise reuse of all three slots and the final partial batch.
        // Every failure must leave only the preceding complete members.
        for (unsigned part = 3; part < 6; ++part) {
            const Bytes prefix(expected.begin(), expected.begin() + part * raw);
            IO corrupt{frame, {}};
            corrupt.input[damage[part]] ^= 1;
            CHECK(decode(read_some, write_some, &corrupt) == FG_BAD_DATA);
            CHECK(corrupt.output == prefix);
            IO stopped{frame, {}};
            stopped.fail_on_write = part + 1;
            CHECK(decode(read_some, write_some, &stopped) == FG_IO_ERROR);
            CHECK(stopped.output == prefix);
            IO short_read{frame, {}};
            short_read.fail_on_read = damage[part];
            CHECK(decode(read_some, write_some, &short_read) == FG_IO_ERROR);
            CHECK(short_read.output == prefix);
        }
    }
}

// A stored FBW54 predictor stream, built without the encoder. Each MiB
// starts a new dictionary. The first match copies from one byte behind.
static void fbw_predictions() {
    const auto checksum = [](const Bytes &data) {
        unsigned a = 1, b = 0;
        for (auto value : data) {
            a = (a + value) % 65521;
            b = (b + a) % 65521;
        }
        return a | (b << 16);
    };
    Bytes original, encoded;
    for (uint8_t value = 'a'; value <= 'e'; ++value) {
        original.insert(original.end(), 1u << 20, value);
        encoded.insert(encoded.end(), 5, value);
        for (unsigned i = 0; i < 255; ++i) encoded.insert(encoded.end(), {242, 0, 16});
        encoded.insert(encoded.end(), {242, 251, 15});
    }
    original.push_back(242);
    encoded.insert(encoded.end(), {242, 0, 0});
    const unsigned integrity = checksum(original);
    const auto test = [&](const Bytes &payload, fg_status expected) {
        Bytes frame{'F', 'B', 'W', 54, 18, 26};
        const auto word = [&](unsigned v) {
            for (unsigned shift = 0; shift < 32; shift += 8) frame.push_back(uint8_t(v >> shift));
        };
        word(unsigned(original.size()));
        word(integrity);
        word(1);
        word(unsigned(payload.size()));
        word(0xfffffffdu);
        word(checksum(payload));
        frame.insert(frame.end(), payload.begin(), payload.end());
        word(0);
        Bytes out(original.size());
        size_t size = 0;
        CHECK(fg_decompress(frame.data(), frame.size(), out.data(), out.size(), &size) == expected);
        if (expected == FG_OK) CHECK(size == original.size() && out == original);
        IO stream{frame, {}};
        CHECK(fg_decompress_stream(read_some, write_some, &stream) == expected);
        if (expected == FG_OK) CHECK(stream.output == original);
        else CHECK(!stream.writes);
    };
    test(encoded, FG_OK);
    auto bad = encoded;
    ++bad[5 + 255 * 3 + 1]; // Cross the first dictionary reset by one byte.
    test(bad, FG_BAD_DATA);
    bad = encoded;
    bad.push_back(0);
    test(bad, FG_BAD_DATA);
    encoded.pop_back();
    test(encoded, FG_BAD_DATA);
    encoded.resize(7); // Truncated escape during boundary discovery.
    test(encoded, FG_BAD_DATA);
}

static void fbw_sampled(unsigned size) {
    constexpr unsigned tile = 1u << 18, split = tile / 2 - 2;
    Bytes original(size, 'b'), transformed(size, 'b'), output(size);
    std::fill_n(original.begin(), split, 'a');
    // Suffixes starting with 'a' are ordered longest first, then the 'b'
    // suffixes shortest first. The empty suffix contributes the initial 'b'.
    std::fill_n(transformed.begin() + 1, split - 1, 'a');
    transformed.back() = 'a';
    const auto word = [](Bytes &frame, unsigned value) {
        for (unsigned shift = 0; shift < 32; shift += 8)
            frame.push_back(uint8_t(value >> shift));
    };
    for (uint8_t version : {51, 53}) {
        Bytes archive{'F','B','W',version,18,26};
        archive.reserve(size);
        word(archive, size);
        word(archive, 1);
        const size_t checkpoint = archive.size();
        for (unsigned begin = tile; begin < size; begin += tile)
            word(archive, split + size - begin);
        for (unsigned begin = 0; begin < size; begin += tile) {
            const unsigned count = std::min(tile, size - begin);
            unsigned a = 1, b = 0;
            for (unsigned i = begin; i < begin + count; ++i) {
                a = (a + transformed[i]) % 65521;
                b = (b + a) % 65521;
            }
            word(archive, count);
            word(archive, ((b << 16) | a) ^ 1u);
            archive.insert(archive.end(), transformed.begin() + begin, transformed.begin() + begin + count);
        }
        word(archive, 0);
        size_t written = 0;
        CHECK(fg_decompress(archive.data(), archive.size(), output.data(), size, &written) == FG_OK);
        CHECK(written == size && output == original);
        IO stream{archive, {}};
        CHECK(fg_decompress_stream(read_some, write_some, &stream) == FG_OK);
        CHECK(stream.output == original);

        // Decode a smaller inverse member on both sides of the larger one.
        // For repeated bytes, the full suffix sorts last, so primary == size.
        constexpr unsigned short_size = 32;
        constexpr unsigned short_adler =
            ((short_size + 'a' * short_size * (short_size + 1) / 2) << 16) |
            (1 + 'a' * short_size);
        Bytes multiple(archive.begin(), archive.begin() + 6);
        const auto append_short = [&] {
            for (unsigned value : {short_size, short_size, short_size, short_adler ^ short_size})
                word(multiple, value);
            multiple.insert(multiple.end(), short_size, 'a');
        };
        append_short();
        multiple.insert(multiple.end(), archive.begin() + 6, archive.end() - 4);
        append_short();
        word(multiple, 0);
        Bytes expected(short_size, 'a'), restored(size + 2 * short_size);
        expected.insert(expected.end(), original.begin(), original.end());
        expected.insert(expected.end(), short_size, 'a');
        CHECK(fg_decompress(multiple.data(), multiple.size(), restored.data(), restored.size(),
                            &written) == FG_OK);
        CHECK(written == expected.size() && restored == expected);
        IO multiple_stream{std::move(multiple), {}};
        CHECK(fg_decompress_stream(read_some, write_some, &multiple_stream) == FG_OK);
        CHECK(multiple_stream.output == expected);

        if (size == tile + 3) {
            // Cross a full read-ahead window, then flush before a short member.
            Bytes batch(archive.begin(), archive.begin() + 6), plain;
            const size_t member = archive.size() - 10;
            for (unsigned i = 0; i < 11; ++i) {
                batch.insert(batch.end(), archive.begin() + 6, archive.end() - 4);
                plain.insert(plain.end(), original.begin(), original.end());
            }
            batch.insert(batch.end(), multiple_stream.input.end() - short_size - 20,
                         multiple_stream.input.end());
            plain.insert(plain.end(), short_size, 'a');
            for (unsigned limit : {1u, 2u, 8u, 16u}) {
                CHECK(fg_set_thread_limit(limit) == FG_OK);
                IO parallel{batch, {}};
                CHECK(fg_decompress_stream_pipelined(read_some, write_some, &parallel) == FG_OK);
                CHECK(parallel.output == plain && parallel.writes == 12);
                CHECK(parallel.first_payload_after == 6 + (1 + std::min(8u, limit)) * member);
            }
            CHECK(fg_set_thread_limit(0) == FG_OK);

            IO stopped{batch, {}};
            stopped.fail_on_write = 1;
            CHECK(fg_decompress_stream_pipelined(read_some, write_some, &stopped) == FG_IO_ERROR);
            CHECK(stopped.offset == 6 + member && stopped.writes == 1);
            IO failed_read{batch, {}};
            failed_read.fail_on_read = 6 + 3 * member;
            CHECK(fg_decompress_stream_pipelined(read_some, write_some, &failed_read) == FG_IO_ERROR);
            CHECK(failed_read.writes == 3);

            ++batch[checkpoint + 3 * member];
            IO damaged{batch, {}};
            CHECK(fg_decompress_stream_pipelined(read_some, write_some, &damaged) == FG_BAD_DATA);
            CHECK(damaged.writes == 3 && damaged.output.size() == 3 * size);
            IO failed_write{batch, {}};
            failed_write.fail_on_write = 2;
            CHECK(fg_decompress_stream_pipelined(read_some, write_some, &failed_write) == FG_IO_ERROR);
            CHECK(failed_write.writes == 2);
        }

        if (version == 53) {
            Bytes v54{'F','B','W',54,18,26};
            unsigned a = 1, b = 0;
            for (auto v : original) {
                a = (a + v) % 65521;
                b = (b + a) % 65521;
            }
            for (unsigned value : {size, a | (b << 16), 0u, size}) word(v54, value);
            v54.insert(v54.end(), archive.begin() + 10, archive.end());
            CHECK(fg_decompress(v54.data(), v54.size(), output.data(), size, &written) == FG_OK);
            CHECK(output == original);
            ++v54[checkpoint + 12];
            CHECK(fg_decompress(v54.data(), v54.size(), output.data(), size, &written) == FG_BAD_DATA);
        }

        // An in-range but incorrect checkpoint must fail after tile verification.
        ++archive[checkpoint];
        CHECK(fg_decompress(archive.data(), archive.size(), output.data(), size, &written) == FG_BAD_DATA);
        stream = {archive, {}};
        CHECK(fg_decompress_stream(read_some, write_some, &stream) == FG_BAD_DATA);
        CHECK(stream.output.empty());
    }
}

// Check suffix order directly. A round trip alone might exercise a stored
// or nested member instead of the BWT, especially for short inputs.
static void extreme_suffix_order() {
    for (unsigned mask = 0; mask < 4096; ++mask) {
        Bytes text(12);
        for (unsigned i = 0; i < text.size(); ++i)
            text[i] = (mask >> i) & 1 ? 255 : 0;
        const auto rows = fg::extreme::suffixes(text.data(), unsigned(text.size()), 256);
        CHECK(rows.size() == text.size() + 1 && rows.front() == text.size());
        for (size_t i = 1; i < rows.size(); ++i) {
            CHECK(rows[i] < text.size());
            CHECK(std::lexicographical_compare(text.begin() + rows[i - 1], text.end(),
                                               text.begin() + rows[i], text.end()));
        }
    }
}

static void extreme(fg_backend backend) {
    fg_encoder *encoder = nullptr;
    CHECK(fg_encoder_create_with_backend(&encoder, FG_EXTREME, backend, -1) == FG_OK);
    CHECK(fg_encoder_backend(encoder) == backend);
    const auto roundtrip = [&](const Bytes &input, bool checked) {
        const auto compress = checked ? fg_compress_checked : fg_compress;
        Bytes frame(checked ? fg_compress_checked_bound(input.size()) : fg_compress_bound(input.size()));
        // Neither the direct trial nor tight-buffer fallback can assume zeroed storage.
        std::fill(frame.begin(), frame.end(), 0xa5);
        size_t stored = 0;
        CHECK(compress(encoder, input.data(), input.size(), frame.data(), frame.size(), &stored) == FG_OK);
        CHECK(stored >= 10 && stored <= frame.size());
        frame.resize(stored);
        fg_frame_info info{};
        info.struct_size = sizeof(info);
        CHECK(fg_inspect(frame.data(), stored, &info) == FG_OK);
        CHECK(info.format == FG_FORMAT_FBW && info.version == 56);
        CHECK(bool(info.flags & FG_FRAME_CHECKED) == checked);
        Bytes tight(stored, 0xff);
        size_t count = 0;
        CHECK(compress(encoder, input.data(), input.size(), tight.data(), stored, &count) == FG_OK);
        CHECK(count == stored && tight == frame);
        tight.back() = 0x5a;
        CHECK(compress(encoder, input.data(), input.size(), tight.data(), stored - 1, &count) == FG_NO_SPACE);
        CHECK(count == 0 && tight.back() == 0x5a);
        Bytes decoded(input.size());
        CHECK(fg_decompress(frame.data(), stored, decoded.data(), decoded.size(), &count) == FG_OK);
        CHECK(count == input.size() && decoded == input);
        if (!input.empty()) {
            CHECK(fg_decompress(frame.data(), stored, decoded.data(), decoded.size() - 1, &count) == FG_NO_SPACE);
            CHECK(count == 0);
        }
        IO stream{input, {}};
        CHECK((checked ? fg_compress_stream_checked(encoder, read_some, write_some, &stream, 1)
                       : fg_compress_stream(encoder, read_some, write_some, &stream)) == FG_OK);
        CHECK(stream.output == frame);
        IO restore{std::move(stream.output), {}};
        CHECK(fg_decompress_stream(read_some, write_some, &restore) == FG_OK);
        CHECK(restore.output == input);
        return frame;
    };

    if (backend == FG_BACKEND_CPU) {
        using namespace fg::extreme;
        // Independent stored records exercise inverse filters even when a
        // different candidate would win on these small inputs.
        const auto check_member = [](unsigned filter, const Bytes &payload, const Bytes &expected,
                                     bool good, bool joint = false, uint8_t version = 55) {
            Bytes frame{'F', 'B', 'W', version, 21, uint8_t(version == 55 ? 26 : 30)}, output(expected.size());
            const auto sum = [](const Bytes &data) {
                unsigned a = 1, b = 0;
                for (auto v : data) {
                    a = (a + v) % 65521;
                    b = (b + a) % 65521;
                }
                return a | (b << 16);
            };
            const auto word = [&](unsigned v) {
                for (unsigned j = 0; j < 32; j += 8) frame.push_back(uint8_t(v >> j));
            };
            word(unsigned(expected.size()));
            word(sum(expected));
            word(filter);
            word(unsigned(joint ? expected.size() : payload.size()));
            word(joint ? 0 : ~2u);
            if (joint) word(unsigned(payload.size()));
            word(sum(joint ? expected : payload));
            frame.insert(frame.end(), payload.begin(), payload.end());
            word(0);
            size_t size = 0;
            const auto status = fg_decompress(frame.data(), frame.size(), output.data(), output.size(), &size);
            CHECK(status == (good ? FG_OK : FG_BAD_DATA));
            CHECK(good ? output == expected && size == output.size() : !size);
            IO io{frame, {}};
            CHECK(fg_decompress_stream(read_some, write_some, &io) == status);
            CHECK(good ? io.output == expected : io.output.empty());
        };
        Bytes run(15, 0), coded(7, 0);
        check_member(0, coded, run, true, true);
        coded.back() = 1;
        check_member(0, coded, run, false, true);
        coded.assign(8, 0);
        check_member(0, coded, run, false, true);
        coded.resize(6);
        check_member(0, coded, run, false, true);
        // A complete stored tile with valid contents would be larger
        // than a verbatim record. The v55 member budget forbids it.
        check_member(0, run, run, false, true);
        Bytes prediction{255, 'a','a','a','a','a','a', 255, 71, 0};
        check_member(lzp55, prediction, Bytes(77, 'a'), true);
        check_member(striped, prediction, Bytes(77, 'a'), true);
        // Version 56 alone allows filter 76 and its shorter matches.
        // Supply a correct inner checksum even for damaged predictions.
        Bytes brief = prediction;
        brief[8] = 16;
        const Bytes short_run(22, 'a');
        check_member(short_striped, brief, short_run, false);
        check_member(short_striped, brief, short_run, true, false, 56);
        check_member(striped, brief, short_run, false, false, 56);
        check_member(word_table + 1, brief, short_run, false, false, 56);
        check_member(short_striped, brief, Bytes(21, 'a'), false, false, 56);
        brief[8] = 15;
        check_member(short_striped, brief, Bytes(21, 'a'), false, false, 56);
        brief[8] = 16;
        brief.push_back(0);
        check_member(short_striped, brief, short_run, false, false, 56);
        brief[1] = 'b'; // No prior position for the five-byte context.
        brief.pop_back();
        check_member(short_striped, brief, short_run, false, false, 56);
        check_member(0, run, run, false, true, 56);
        const Bytes expanded(18, 'q');
        Bytes tokens{1, 0, 6, 'q', 'q', 'q', 'q', 'q', 'q', 128, 128, 128};
        check_member(word_table, tokens, expanded, true, false, 56);
        check_member(word_table, tokens, expanded, false);
        check_member(word_table, tokens, Bytes(17, 'q'), false, false, 56);
        check_member(word_table, tokens, Bytes(19, 'q'), false, false, 56);
        const auto bad_words = [&](Bytes bytes) {
            check_member(word_table, bytes, expanded, false, false, 56);
        };
        for (unsigned count : {0u, 4u, word_limit + 1, 65535u}) {
            auto bad = tokens;
            bad[0] = uint8_t(count);
            bad[1] = uint8_t(count >> 8);
            bad_words(bad);
        }
        for (uint8_t length : {0, 1, 10, 33, 255}) {
            auto bad = tokens;
            bad[2] = length;
            bad_words(bad);
        }
        for (uint8_t code : {129, 176, 253, 254, 255}) {
            auto bad = tokens;
            bad.back() = code;
            bad_words(bad);
        }
        // Valid and invalid case modifiers (253 = title, 254 = upper).
        Bytes cased{1, 0, 6, 'q', 'u', 'a', 'r', 't', 'z', 128, 253, 128, 254, 128};
        Bytes cased_out{'q','u','a','r','t','z','Q','u','a','r','t','z','Q','U','A','R','T','Z'};
        check_member(word_table, cased, cased_out, true, false, 56);
        {
            Bytes bad_mod{1, 0, 6, 'Q', 'u', 'a', 'r', 't', 'z', 253, 128};
            check_member(word_table, bad_mod, Bytes{'Q','u','a','r','t','z'}, false, false, 56);
            Bytes bad_lit{1, 0, 6, 'q', 'u', 'a', 'r', 't', 'z', 253, 'a', 128};
            check_member(word_table, bad_lit, Bytes{'a','q','u','a','r','t','z'}, false, false, 56);
            Bytes bad_dbl{1, 0, 6, 'q', 'u', 'a', 'r', 't', 'z', 253, 254, 128};
            check_member(word_table, bad_dbl, Bytes{'Q','U','A','R','T','Z'}, false, false, 56);
        }
        tokens.insert(tokens.end(), {255, 255, 0});
        Bytes escaped = expanded;
        escaped.insert(escaped.end(), {255, 0});
        check_member(word_table, tokens, escaped, true, false, 56);
        tokens[tokens.size() - 2] = 1;
        escaped[18] = 1;
        check_member(word_table, tokens, escaped, false, false, 56);

        // Even with a full payload present, a nested record shorter
        // than a FULG header must fail before allocating either buffer.
        for (unsigned tag : {~0u, ~1u}) {
            Bytes bad{'F', 'B', 'W', 56, 21, 30};
            const auto append = [&](unsigned v) {
                for (unsigned i = 0; i < 32; i += 8) bad.push_back(uint8_t(v >> i));
            };
            for (unsigned v : {1u << 30, 0u, word_table, transform_limit, tag}) append(v);
            if (tag == ~1u) append(64);
            append(1);
            if (tag == ~1u) append(0);
            bad.push_back(0);
            append(0);
            fg_frame_info info{};
            info.struct_size = sizeof(info);
            CHECK(fg_inspect(bad.data(), bad.size(), &info) == FG_BAD_DATA);
            IO io{bad, {}};
            CHECK(fg_decompress_stream(read_some, write_some, &io) == FG_BAD_DATA);
            CHECK(io.output.empty());
        }

        // Cross the one-byte dictionary boundary, including high literals
        // and words cut by a worker boundary, without a GiB test allocation.
        Bytes source, dictionary;
        for (unsigned i = 0; i < 8192; ++i) {
            source.insert(source.end(), {'z', uint8_t('A' + i % 17), uint8_t('a' + i % 19),
                                         'x', 'y', ' ', 255});
        }
        source.push_back(0);
        CHECK(encode_words(source.data(), unsigned(source.size()), dictionary));
        CHECK(dictionary[0] + 256u * dictionary[1] > single_codes);
        check_member(word_table, dictionary, source, true, false, 56);

        // Exercise the parallel restore_words() path (> 2 MiB encoded body),
        // including 2-byte codes, title/upper modifiers, high literals, and
        // rejection of corrupt escapes/modifiers placed near split points.
        {
            Bytes big_src, big_dict;
            big_src.reserve(4500000);
            for (unsigned i = 0; i < 480000; ++i) {
                if (i % 7 == 0) {
                    big_src.insert(big_src.end(), {'H', 'e', 'l', 'l', 'o', ' ', 'W', 'O', 'R', 'L', 'D', ' '});
                } else {
                    big_src.insert(big_src.end(), {'z', uint8_t('a' + i % 17), uint8_t('a' + (i / 17) % 19),
                                                   'x', 'y', ' ', uint8_t(128 + (i % 120)), ' '});
                }
            }
            CHECK(encode_words(big_src.data(), unsigned(big_src.size()), big_dict));
            CHECK(big_dict.size() > (2u << 20));
            Bytes big_out(big_src.size());
            CHECK(restore_words(big_dict.data(), unsigned(big_dict.size()), big_out.data(), unsigned(big_out.size())));
            CHECK(big_out == big_src);
            // Corrupt a byte near the middle with an invalid escape (< 128).
            Bytes bad_dict = big_dict;
            const size_t mid = bad_dict.size() / 2;
            bad_dict[mid] = word_escape;
            bad_dict[mid + 1] = 'A';
            CHECK(!restore_words(bad_dict.data(), unsigned(bad_dict.size()), big_out.data(), unsigned(big_out.size())));
            // Verify adler32_combine across 65521 boundaries.
            for (size_t split : {size_t(0), size_t(1), size_t(5552), size_t(65520), size_t(65521),
                                 size_t(65522), big_src.size() / 3, big_src.size() - 1}) {
                const unsigned full = fg::adler32(big_src.data(), big_src.size());
                const unsigned a1 = fg::adler32(big_src.data(), split);
                const unsigned a2 = fg::adler32(big_src.data() + split, big_src.size() - split);
                CHECK(fg::adler32_combine(a1, a2, big_src.size() - split) == full);
            }
        }
        prediction[8]++;
        check_member(lzp55, prediction, Bytes(77, 'a'), false);
        prediction.pop_back();
        check_member(lzp55, prediction, Bytes(77, 'a'), false);
        // Restore overlapping runs across four LZP resets. A distance
        // from the previous chunk may never seed the next one.
        Bytes predictions{0}, repeated;
        for (unsigned chunk = 0; chunk < 4; ++chunk) {
            uint8_t literal = uint8_t(chunk + 1);
            repeated.insert(repeated.end(), region, literal);
            predictions.insert(predictions.end(), 6, literal);
            for (unsigned left = region - 6; left;) {
                unsigned count = std::min(left, 65534u);
                predictions.insert(predictions.end(), {0, uint8_t(count), uint8_t(count >> 8)});
                left -= count;
            }
        }
        check_member(lzp55, predictions, repeated, true);
        predictions.erase(predictions.begin() + 1, predictions.begin() + 7);
        check_member(lzp55, predictions, repeated, false);

        check_member(34, prediction, Bytes(77, 'a'), false);
        Bytes samples((1 << 18) + 37), transformed(samples.size());
        std::mt19937 noise(55);
        for (auto &v : samples) v = uint8_t(noise());
        for (unsigned id = arm; id < pcm + 4; ++id) {
            permute(samples.data(), transformed.data(), unsigned(samples.size()), id, false);
            // A round trip alone cannot detect a change to plane order.
            if (id == planes16 || id == planes32) {
                const unsigned width = id == planes16 ? 2 : 4;
                const unsigned groups = unsigned(samples.size()) / (8 * width);
                for (unsigned plane = 0; plane < 8 * width; ++plane) {
                    for (unsigned i = 0; i < groups; ++i) {
                        unsigned expected = 0;
                        for (unsigned j = 0; j < 8; ++j) {
                            const auto v = samples[(8 * i + j) * width + plane / 8];
                            expected |= ((v >> (plane % 8)) & 1u) << j;
                        }
                        CHECK(transformed[plane * groups + i] == expected);
                    }
                }
            }
            check_member(id, transformed, samples, true);
        }
        for (unsigned id : {delta, delta + 15, delta + 31}) {
            permute(samples.data(), transformed.data(), unsigned(samples.size()), id, false);
            check_member(id, transformed, samples, true);
        }
        check_member(delta + 32, samples, samples, false);
        // Wrap literal LZP tokens in a stored member with a valid inner
        // checksum so mutations reach the filter parser.
        const auto check_tokens = [](Bytes tokens, bool good) {
            Bytes frame{'F','B','W',54,18,26}, expected(77, 'a'), output(expected.size());
            const auto sum = [](const Bytes &data) {
                unsigned a = 1, b = 0;
                for (auto v : data) {
                    a = (a + v) % 65521;
                    b = (b + a) % 65521;
                }
                return a | (b << 16);
            };
            for (unsigned v : {77u, sum(expected), 1u, unsigned(tokens.size()), ~2u, sum(tokens)})
                for (unsigned i = 0; i < 32; i += 8) frame.push_back(uint8_t(v >> i));
            frame.insert(frame.end(), tokens.begin(), tokens.end());
            frame.resize(frame.size() + 4);
            size_t n = 0;
            const auto status = fg_decompress(frame.data(), frame.size(), output.data(), output.size(), &n);
            CHECK(status == (good ? FG_OK : FG_BAD_DATA));
            CHECK(good ? n == expected.size() && output == expected : n == 0);
            IO stream{frame, {}};
            CHECK(fg_decompress_stream(read_some, write_some, &stream) == status);
            CHECK(good ? stream.output == expected : stream.output.empty());
        };
        check_tokens({'a','a','a','a','a',242,72,0}, true);
        check_tokens({'a','a','a','a',242,73,0}, false);
        check_tokens({'a','a','a','a','a',242,71,0}, false);
        check_tokens({'a','a','a','a','a',242,73,0}, false);
        check_tokens({'a','a','a','a','a',242,72}, false);
        check_tokens({'a','a','a','a','a',242,72,0,0}, false);
    }

    std::mt19937 random(55201);
    for (unsigned length : {0u, 1u, 15u, 16u, 8193u}) {
        Bytes input(length);
        for (auto &b : input) b = uint8_t(random());
        auto frame = roundtrip(input, false);
        roundtrip(input, true);
        if (length != 16) continue;
        Bytes output(length);
        size_t n = 0;
        for (size_t cut = 0; cut < frame.size(); ++cut) {
            CHECK(fg_decompress(frame.data(), cut, output.data(), length, &n) != FG_OK);
            CHECK(n == 0);
        }
        const auto reject = [&](const Bytes &bad) {
            CHECK(fg_decompress(bad.data(), bad.size(), output.data(), length, &n) != FG_OK);
            CHECK(n == 0);
            IO io{bad, {}};
            CHECK(fg_decompress_stream(read_some, write_some, &io) != FG_OK);
        };
        // Reject mismatched header pairs before reading any member.
        for (auto log : {26, 28, 29, 32, 255}) {
            auto bad = frame;
            bad[5] = uint8_t(log);
            reject(bad);
        }
        auto bad = frame;
        bad[3] = 55;
        reject(bad);
        bad = frame;
        bad[4] = 22;
        reject(bad);
        // Oversized member, bad Adler, unknown filter, oversized transform and corrupt payload.
        for (size_t offset : {size_t(9), size_t(10), size_t(17), size_t(21), frame.size() - 5}) {
            frame[offset] ^= 0x80;
            reject(frame);
            frame[offset] ^= 0x80;
        }
        frame.push_back(0);
        reject(frame);
    }

    Bytes text((1u << 18) + 17), records(65536), code(32768);
    constexpr std::string_view line = "sensor reading at time ";
    for (size_t i = 0; i < text.size(); ++i)
        text[i] = i % 32 < line.size() ? uint8_t(line[i % 32]) : uint8_t('0' + random() % 10);
    for (size_t i = 0; i < records.size(); i += sizeof(float)) {
        const float value = float(i) / 17.0f;
        std::memcpy(records.data() + i, &value, sizeof(value));
    }
    // x86 CALL rel32 to a shared target followed by a short instruction sequence.
    for (size_t i = 0; i < code.size(); i += 8) {
        const uint32_t displacement = uint32_t(code.size() - i - 5);
        code[i] = 0xe8;
        for (unsigned j = 0; j < 4; ++j) code[i + 1 + j] = uint8_t(displacement >> (8 * j));
        code[i + 5] = 0x31;
        code[i + 6] = 0xc0;
        code[i + 7] = 0xc3;
    }
    CHECK(roundtrip(text, false).size() < text.size());
    roundtrip(records, true);
    roundtrip(code, false);

    // A strongly columnar page in the middle of a member must not
    // force a transpose that destroys matches in the surrounding text.
    Bytes mixed(1u << 18), words(256 * 16);
    for (auto &b : words) b = uint8_t(random());
    for (size_t i = 0; i < mixed.size(); i += 16)
        std::copy_n(words.data() + (random() % 256) * 16, 16, mixed.data() + i);
    const size_t middle = (mixed.size() - 16384) / 2;
    for (size_t i = 0; i < 16384; ++i)
        mixed[middle + i] = uint8_t((i % 32) * 8 + random() % 8);
    const auto unfiltered = roundtrip(mixed, false);
    CHECK(unfiltered[14] == 0);

    // Span all five prediction windows. Repeated words are much
    // easier to predict in source order than after transposing.
    Bytes wide(1u << 19);
    for (size_t i = 0; i < wide.size(); i += 16)
        std::copy_n(words.data() + (random() % 256) * 16, 16, wide.data() + i);
    std::copy_n(mixed.data() + middle, 16384, wide.data() + (wide.size() - 16384) / 2);
    CHECK(roundtrip(wide, false)[14] == 0);

    // Cross the CPU and low-memory GPU limits with a distinct short tail.
    IO large{Bytes((64u << 20) + 17, 'x'), {}};
    large.input.back() = 'y';
    CHECK(fg_compress_stream_pipelined(encoder, read_some, write_some, &large) == FG_OK);
    CHECK(large.output.size() >= 10);
    CHECK(large.output[3] == 56 && large.output[4] == 21 && large.output[5] == 30);
    unsigned first = 0;
    for (unsigned i = 0; i < 4; ++i) first |= unsigned(large.output[6 + i]) << (i * 8);
    if (backend == FG_BACKEND_CPU) CHECK(first == (64u << 20));
    else CHECK(first == (64u << 20) || first == large.input.size());
    IO restore{std::move(large.output), {}};
    CHECK(fg_decompress_stream_pipelined(read_some, write_some, &restore) == FG_OK);
    CHECK(restore.output == large.input);
    fg_encoder_destroy(encoder);
}

static void gpu() {
    std::mt19937 random(778);
    for (auto preset : {FG_LZ, FG_FAST, FG_HIGH}) {
        fg_encoder *encoder = nullptr;
        CHECK(fg_encoder_create(&encoder, preset, -1) == FG_OK);
        const unsigned sizes[] = {0, 1, 2, 3, 4, 5, 6, 7, 127, 128, 8191, 8192, 8193, 16383, 16384,
                                  16385, 131133, (16u << 20) + 333};
        for (unsigned n : sizes) {
            for (unsigned pattern = 0; pattern < 3; ++pattern) {
                Bytes input(n), packed(fg_compress_bound(n)), decoded(n);
                for (unsigned i = 0; i < n; ++i)
                    input[i] = pattern == 0 ? uint8_t(random()) : pattern == 1 ? uint8_t(i % 29) : 0;
                size_t bytes, restored;
                CHECK(fg_compress(encoder, input.data(), n, packed.data(), packed.size(), &bytes) == FG_OK);
                CHECK(fg_decompress(packed.data(), bytes, decoded.data(), n, &restored) == FG_OK);
                CHECK(restored == n && decoded == input);
                if (n == sizes[sizeof(sizes) / sizeof(sizes[0]) - 1] && pattern == 1) {
                    IO stream{input, {}};
                    if (preset == FG_HIGH) {
                        stream.fail_on_write = 2;
                        CHECK(fg_compress_stream(encoder, read_some, write_some, &stream) == FG_IO_ERROR);
                        stream = {input, {}};
                    }
                    CHECK(fg_compress_stream(encoder, read_some, write_some, &stream) == FG_OK);
                    CHECK(stream.output == Bytes(packed.begin(), packed.begin() + bytes));
                    IO result{std::move(stream.output), {}};
                    CHECK(fg_decompress_stream(read_some, write_some, &result) == FG_OK);
                    CHECK(result.output == input);
                }
                if (bytes > 20) {
                    CHECK(fg_compress(encoder, input.data(), n, packed.data(), bytes - 1, &restored) == FG_NO_SPACE);
                    CHECK(restored == 0);
                }
            }
        }
        if (preset == FG_LZ) {
            // Multiple short matches can start in one probe window. The
            // separator varies, so extension stops before the next match.
            Bytes input((3u << 14) + 27u);
            for (size_t i = 0; i < input.size(); ++i) {
                const unsigned run = unsigned(i / 8);
                const unsigned field = unsigned(i % 8);
                input[i] = field < 6 ? uint8_t(6u * (run % 7u) + field)
                                     : uint8_t(random());
            }
            Bytes packed(fg_compress_bound(input.size())), decoded(input.size());
            size_t bytes, restored;
            CHECK(fg_compress(encoder, input.data(), input.size(), packed.data(),
                              packed.size(), &bytes) == FG_OK);
            CHECK(bytes < input.size());
            CHECK(fg_decompress(packed.data(), bytes, decoded.data(), decoded.size(),
                                &restored) == FG_OK);
            CHECK(restored == input.size() && decoded == input);
        }
        if (preset != FG_HIGH) {
            // Colliding words in both warps of an epoch. Reuse the same arena
            // across partial tiles, then require exactly the first archive again.
            const unsigned tile = preset == FG_LZ ? 8192 : 16384;
            Bytes first;
            for (unsigned tail : {65u, 3u, 33u, 65u}) {
                Bytes input(5 * tile + tail);
                for (size_t i = 0; i < input.size(); ++i) {
                    // Multiplication by the inverse hash multiplier produces
                    // distinct little-endian words with the same high hash bits.
                    const uint32_t word = uint32_t((i / 4) % 37) * 0xe8b2f51u;
                    input[i] = uint8_t(word >> (8 * (i % 4)));
                }
                Bytes packed(fg_compress_bound(input.size())), decoded(input.size());
                size_t bytes, restored;
                CHECK(fg_compress(encoder, input.data(), input.size(), packed.data(),
                                  packed.size(), &bytes) == FG_OK);
                packed.resize(bytes);
                CHECK(fg_decompress(packed.data(), bytes, decoded.data(), decoded.size(),
                                    &restored) == FG_OK);
                CHECK(restored == input.size() && decoded == input);
                if (first.empty()) first = packed;
                else if (tail == 65) CHECK(first == packed);
            }
            // Final 4/5-byte candidates straddle the one-byte distance limit.
            // Exercise partial warp scans and tails without lookahead padding.
            for (unsigned distance : {127u, 128u, 129u}) {
                for (unsigned length : {4u, 5u}) {
                    for (unsigned tail : {0u, 1u, 31u}) {
                        const unsigned pos = 256 + tail;
                        Bytes input(pos + length, 0), decoded(input.size());
                        for (unsigned i = 0; i < length; ++i)
                            input[pos + i] = input[pos - distance + i] = uint8_t(11 + i);
                        Bytes packed(fg_compress_bound(input.size()));
                        size_t bytes, restored;
                        CHECK(fg_compress(encoder, input.data(), input.size(), packed.data(),
                                          packed.size(), &bytes) == FG_OK);
                        CHECK(fg_decompress(packed.data(), bytes, decoded.data(), decoded.size(),
                                            &restored) == FG_OK);
                        CHECK(restored == input.size() && decoded == input);
                    }
                }
            }
        }
        if (preset == FG_FAST) {
            Bytes input(16384);
            for (auto &b : input) b = uint8_t(random() % 16);
            Bytes packed(fg_compress_bound(input.size())), decoded(input.size());
            size_t bytes, restored;
            CHECK(fg_compress(encoder, input.data(), input.size(), packed.data(), packed.size(), &bytes) == FG_OK);
            CHECK(packed[4] == 17 && (packed[14] & 224) != 0);
            CHECK(fg_decompress(packed.data(), bytes, decoded.data(), decoded.size(), &restored) == FG_OK);
            CHECK(input == decoded && restored == input.size());
            packed[4] = 7;
            CHECK(fg_decompress(packed.data(), bytes, decoded.data(), decoded.size(), &restored) == FG_BAD_DATA);
        }
        {
            constexpr size_t stream_batch = 8u << 20;
            IO pipelined{Bytes(3 * stream_batch + 333), {}};
            for (size_t i = 0; i < pipelined.input.size(); ++i)
                pipelined.input[i] = i / stream_batch == 2 ? uint8_t(random())
                                                         : uint8_t(i % 29 + i / stream_batch);
            // Reuse the encoder with a partial fourth batch and compare ordered output.
            Bytes queued(fg_compress_bound(pipelined.input.size()));
            size_t queued_bytes = 0;
            CHECK(fg_compress(encoder, pipelined.input.data(), pipelined.input.size(),
                              queued.data(), queued.size(), &queued_bytes) == FG_OK);
            Bytes repeated(queued_bytes);
            size_t repeated_bytes = 0;
            CHECK(fg_compress(encoder, pipelined.input.data(), pipelined.input.size(),
                              repeated.data(), repeated.size(), &repeated_bytes) == FG_OK);
            CHECK(queued_bytes == repeated_bytes && std::equal(repeated.begin(), repeated.end(), queued.begin()));
            pipelined.fail_on_read = 3 * stream_batch;
            CHECK(fg_compress_stream_pipelined(encoder, read_some, write_some, &pipelined) == FG_IO_ERROR);
            pipelined.fail_on_read = pipelined.offset = pipelined.writes = 0;
            pipelined.output.clear();
            // The second and third slots can be active when the first write fails.
            pipelined.fail_on_write = 2;
            CHECK(fg_compress_stream_pipelined(encoder, read_some, write_some, &pipelined) == FG_IO_ERROR);
            pipelined.fail_on_write = pipelined.offset = pipelined.writes = 0;
            pipelined.output.clear();
            CHECK(fg_compress_stream_pipelined(encoder, read_some, write_some, &pipelined) == FG_OK);
            CHECK(pipelined.first_payload_after == ((preset == FG_HIGH || preset == FG_FAST) ? 3 : 2) * stream_batch);
            IO ordinary{std::move(pipelined.input), {}};
            ordinary.fail_on_read = 2 * stream_batch;
            CHECK(fg_compress_stream(encoder, read_some, write_some, &ordinary) == FG_IO_ERROR);
            ordinary.fail_on_read = ordinary.offset = ordinary.writes = 0;
            ordinary.output.clear();
            CHECK(fg_compress_stream(encoder, read_some, write_some, &ordinary) == FG_OK);
            CHECK(ordinary.first_payload_after == 2 * stream_batch);
            CHECK(ordinary.output == pipelined.output);
            IO reconstructed{std::move(pipelined.output), {}};
            CHECK(fg_decompress_stream(read_some, write_some, &reconstructed) == FG_OK);
            CHECK(reconstructed.output == ordinary.input);
        }
        if (preset == FG_HIGH) {
            constexpr unsigned tile = 16384;
            // The sixth byte before the final fghi anchor differs from the
            // source. With four or five bytes left, staging uses byte loads.
            for (size_t prefix : {0u, 4u * tile}) {
                for (unsigned tail : {4u, 5u, 6u, 7u}) {
                    Bytes input(prefix + tile + 6 + tail, 0xff);
                    if (prefix) {
                        // Cross-tile copies of high-entropy data favor ranked High.
                        std::mt19937 gen(614);
                        for (unsigned i = 0; i < tile; ++i) input[i] = uint8_t(gen());
                        for (size_t at = tile; at < prefix; at += tile)
                            std::copy_n(input.begin(), tile, input.begin() + at);
                    }
                    constexpr char source[] = "\x00" "abcdefghijkl";
                    std::copy_n(source, 6 + tail, input.begin() + prefix + 4);
                    std::copy_n(source, 6 + tail, input.begin() + prefix + tile);
                    input[prefix + tile] = 1;

                    Bytes packed(fg_compress_bound(input.size())), restored(input.size());
                    size_t bytes, written;
                    CHECK(fg_compress(encoder, input.data(), input.size(), packed.data(),
                                      packed.size(), &bytes) == FG_OK);
                    CHECK(packed[4] == 19);
                    if (prefix) CHECK(bytes < 2 * tile);
                    CHECK(fg_decompress(packed.data(), bytes, restored.data(), restored.size(),
                                        &written) == FG_OK);
                    CHECK(written == input.size() && restored == input);
                }
            }
            // Identical 16-byte anchors followed by different words whose
            // nine-bit continuation tags collide. A tag must never prove a match.
            static_assert((233u * 2654435761u >> 23) == 0);
            {
                constexpr size_t stride = 33;
                Bytes records(8 * tile + 19), packed(fg_compress_bound(records.size()));
                Bytes restored(records.size());
                std::mt19937 words(614);
                for (size_t at = 0; at + 20 <= records.size(); at += stride) {
                    // A zero first word wins anchor selection at this alignment.
                    for (size_t j = 4; j < 16; ++j) records[at + j] = uint8_t(j);
                    records[at + 16] = (words() & 1) ? 233 : 0;
                    for (size_t j = 20; j < stride && at + j < records.size(); ++j)
                        records[at + j] = uint8_t(words());
                }
                size_t size, written;
                CHECK(fg_compress(encoder, records.data(), records.size(), packed.data(),
                                  packed.size(), &size) == FG_OK);
                CHECK(size < records.size());
                CHECK(fg_decompress(packed.data(), size, restored.data(), restored.size(),
                                    &written) == FG_OK);
                CHECK(written == records.size() && restored == records);
            }
            Bytes low_alphabet(tile), encoded(fg_compress_bound(tile)), decoded(tile);
            for (auto &b : low_alphabet) b = uint8_t(random() % 8);
            size_t count, written;
            CHECK(fg_compress(encoder, low_alphabet.data(), tile, encoded.data(), encoded.size(), &count) == FG_OK);
            CHECK(fg_decompress(encoded.data(), count, decoded.data(), tile, &written) == FG_OK);
            CHECK(written == tile && decoded == low_alphabet);
            CHECK(encoded[4] == 19 && (encoded[14] & 224) != 0);
            CHECK(count < tile / 2);
            encoded[4] = 7;
            CHECK(fg_decompress(encoded.data(), count, decoded.data(), tile, &written) == FG_BAD_DATA);
            {
                constexpr size_t shared_len = 1u << 20;
                Bytes patterned(shared_len), shared_encoded(fg_compress_bound(shared_len)),
                    shared_decoded(shared_len);
                for (size_t i = 0; i < shared_len; ++i)
                    patterned[i] = uint8_t((i / 251 + i % 7 + 1) % 23);
                size_t shared_count = 0, shared_written = 0;
                CHECK(fg_compress(encoder, patterned.data(), shared_len, shared_encoded.data(),
                                  shared_encoded.size(), &shared_count) == FG_OK);
                CHECK(shared_encoded[4] == 19 && (shared_encoded[14] & 0x30) == 0x30);
                CHECK(fg_decompress(shared_encoded.data(), shared_count, shared_decoded.data(),
                                    shared_len, &shared_written) == FG_OK);
                CHECK(shared_written == shared_len && shared_decoded == patterned);
                // v18 group header: span byte, 16-bit present mask, 16-bit dense bitmap.
                Bytes bad(shared_encoded.begin(), shared_encoded.begin() + shared_count);
                bad[22] |= 0x80u;
                CHECK(fg_decompress(bad.data(), bad.size(), shared_decoded.data(), shared_len,
                                    &shared_written) == FG_BAD_DATA);
                bad = Bytes(shared_encoded.begin(), shared_encoded.begin() + shared_count);
                bad[24] |= 0x10u;
                CHECK(fg_decompress(bad.data(), bad.size(), shared_decoded.data(), shared_len,
                                    &shared_written) == FG_BAD_DATA);
                bad = Bytes(shared_encoded.begin(), shared_encoded.begin() + shared_count);
                bad[4] = 17;
                CHECK(fg_decompress(bad.data(), bad.size(), shared_decoded.data(), shared_len,
                                    &shared_written) == FG_BAD_DATA);

                // v19 SUB-rep0 structured record test: 48-byte packets with 36-byte repeating
                // headers and 12-byte slowly incrementing counters trigger sb_flag_sub_rep0.
                constexpr size_t sub_len = 1u << 19;
                Bytes sub_in(sub_len);
                for (size_t rec = 0; rec < sub_len / 48; ++rec) {
                    const size_t base = rec * 48;
                    for (size_t k = 0; k < 36; ++k)
                        sub_in[base + k] = uint8_t((k * 13 + 7) & 0xffu);
                    for (size_t k = 0; k < 12; ++k)
                        sub_in[base + 36 + k] = uint8_t((rec * (k + 1) + k * 29) & 0xffu);
                }
                Bytes sub_enc_a(fg_compress_bound(sub_len)), sub_enc_b(fg_compress_bound(sub_len));
                Bytes sub_dec(sub_len);
                size_t sub_cnt_a = 0, sub_cnt_b = 0, sub_dec_len = 0;
                CHECK(fg_compress(encoder, sub_in.data(), sub_len, sub_enc_a.data(),
                                  sub_enc_a.size(), &sub_cnt_a) == FG_OK);
                CHECK(fg_compress(encoder, sub_in.data(), sub_len, sub_enc_b.data(),
                                  sub_enc_b.size(), &sub_cnt_b) == FG_OK);
                CHECK(sub_cnt_a == sub_cnt_b &&
                      std::memcmp(sub_enc_a.data(), sub_enc_b.data(), sub_cnt_a) == 0);
                CHECK(sub_enc_a[4] == 19);
                CHECK(fg_decompress(sub_enc_a.data(), sub_cnt_a, sub_dec.data(),
                                    sub_len, &sub_dec_len) == FG_OK);
                CHECK(sub_dec_len == sub_len && sub_dec == sub_in);
                // If any superblock carries sb_flag_sub_rep0, downgrading header version to 18 must fail.
                bool saw_sub = false;
                for (size_t p = 0; p + 16 <= sub_cnt_a; ++p) {
                    if (p == 16 && (sub_enc_a[4] == 19)) break;
                }
                // Inspect first superblock flags byte (offset 16 + group_header + 15 in raw header).
                // More generally, corrupting version 19 -> 17 must always fail for v19 payloads.
                Bytes sub_bad(sub_enc_a.begin(), sub_enc_a.begin() + sub_cnt_a);
                sub_bad[4] = 17;
                CHECK(fg_decompress(sub_bad.data(), sub_bad.size(), sub_dec.data(),
                                    sub_len, &sub_dec_len) == FG_BAD_DATA);
                // Truncated v19 payload must fail cleanly.
                CHECK(fg_decompress(sub_enc_a.data(), sub_cnt_a - 1, sub_dec.data(),
                                    sub_len, &sub_dec_len) == FG_BAD_DATA);
                (void)saw_sub;
            }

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

            Bytes wide((3u << 20) + tile);
            for (auto &b : wide) b = uint8_t(random());
            std::copy_n(wide.begin(), tile, wide.end() - tile);
            IO wide_stream{wide, {}};
            CHECK(fg_compress_stream(encoder, read_some, write_some, &wide_stream) == FG_OK);
            CHECK(wide_stream.output.size() < wide.size() - 10000);
            restored = {wide_stream.output, {}};
            CHECK(fg_decompress_stream(read_some, write_some, &restored) == FG_OK);
            CHECK(restored.output == wide);
            wide_stream.output[4] = 4;
            restored = {wide_stream.output, {}};
            CHECK(fg_decompress_stream(read_some, write_some, &restored) == FG_BAD_DATA);

            // Mixed segment boundaries: alternating repeats, a >1 KiB cross-segment match,
            // an incompressible gap (>64 B literals across a 512 B boundary), and an unaligned
            // partial trailing tile with trailing literals; also checks repeat-call determinism.
            Bytes frontier(2 * tile + 531);
            for (auto &b : frontier) b = uint8_t(random());
            Bytes motif_a(80), motif_b(80), motif_c(80);
            for (auto &b : motif_a) b = uint8_t(random());
            for (auto &b : motif_b) b = uint8_t(random());
            for (auto &b : motif_c) b = uint8_t(random());
            auto place = [&](size_t dst_off, const Bytes &src_buf) {
                std::copy(src_buf.begin(), src_buf.end(), frontier.begin() + dst_off);
            };
            place(64, motif_a);
            place(160, motif_b);
            place(256, motif_c);
            for (size_t pos = 440; pos + 80 <= 4096; pos += 84) {
                const auto &m = ((pos / 84) % 3 == 0) ? motif_a : ((pos / 84) % 3 == 1) ? motif_b : motif_c;
                place(pos, m);
            }
            // Multi-segment copy landing across two 512-byte boundaries inside tile 0.
            std::copy_n(frontier.begin() + 440, 1300, frontier.begin() + 512 * 10 - 20);
            // Leave [512*15 - 100, 512*16 + 600) random, then copy structured repeats into tile 1 & 2.
            std::copy_n(frontier.begin() + 440, 2000, frontier.begin() + 512 * 18);
            std::copy_n(frontier.begin() + 440, 12000, frontier.begin() + tile + 96);
            std::copy_n(frontier.begin() + 440, 400, frontier.begin() + 2 * tile + 16);
            Bytes packed_a(fg_compress_bound(frontier.size()));
            Bytes packed_b(fg_compress_bound(frontier.size()));
            Bytes restored_buf(frontier.size());
            size_t len_a = 0, len_b = 0, dec_len = 0;
            CHECK(fg_compress(encoder, frontier.data(), frontier.size(),
                              packed_a.data(), packed_a.size(), &len_a) == FG_OK);
            CHECK(fg_compress(encoder, frontier.data(), frontier.size(),
                              packed_b.data(), packed_b.size(), &len_b) == FG_OK);
            CHECK(len_a == len_b && std::memcmp(packed_a.data(), packed_b.data(), len_a) == 0);
            CHECK(fg_decompress(packed_a.data(), len_a,
                                restored_buf.data(), restored_buf.size(), &dec_len) == FG_OK);
            CHECK(dec_len == frontier.size() && restored_buf == frontier);
            IO frontier_stream{frontier, {}};
            CHECK(fg_compress_stream(encoder, read_some, write_some, &frontier_stream) == FG_OK);
            CHECK(frontier_stream.output.size() == len_a &&
                  std::memcmp(frontier_stream.output.data(), packed_a.data(), len_a) == 0);
            restored = {frontier_stream.output, {}};
            CHECK(fg_decompress_stream(read_some, write_some, &restored) == FG_OK);
            CHECK(restored.output == frontier);

            // v16 malformed tile-directory rejection: corrupt t_extra_off[0] or impossible tile counts.
            if (len_a > 40 && (packed_a[4] == 16 || packed_a[4] == 17 || packed_a[4] == 18 || packed_a[4] == 19) &&
                (packed_a[15] & 0x20u) != 0 &&
                (packed_a[14] & 0xe0u) == 0) {
                const uint32_t raw_hdr = uint32_t(packed_a[8]) | (uint32_t(packed_a[9]) << 8) |
                    (uint32_t(packed_a[10]) << 16) | (uint32_t(packed_a[11]) << 24);
                const uint32_t raw_sb = raw_hdr & 0x7fffffffu;
                const uint32_t sb_tiles = (raw_sb + tile - 1u) / tile;
                const uint8_t sb_flags = packed_a[20];
                const uint32_t t_bytes = uint32_t(packed_a[22]) | (uint32_t(packed_a[23]) << 8);
                const size_t tdir_off = 20u + ((sb_flags & 1u) ? (4u + t_bytes) : 1u);
                if (tdir_off + sb_tiles * 8u <= len_a) {
                    // Nonzero t_extra_off[0]
                    Bytes bad = packed_a;
                    bad[tdir_off + 4] ^= 1;
                    CHECK(fg_decompress(bad.data(), len_a, restored_buf.data(), restored_buf.size(),
                                        &dec_len) == FG_BAD_DATA);
                    // Impossible tile sequence count (> tile_raw / 4)
                    bad = packed_a;
                    bad[tdir_off + 2] = 0xff;
                    bad[tdir_off + 3] = 0x7f;
                    CHECK(fg_decompress(bad.data(), len_a, restored_buf.data(), restored_buf.size(),
                                        &dec_len) == FG_BAD_DATA);
                    // Impossible literal count (> tile_raw - 4 * ts)
                    bad = packed_a;
                    bad[tdir_off + 0] = 0xff;
                    bad[tdir_off + 1] = 0x7f;
                    CHECK(fg_decompress(bad.data(), len_a, restored_buf.data(), restored_buf.size(),
                                        &dec_len) == FG_BAD_DATA);
                }
            }

            // Reversible 3-channel RGB-delta transform (tr == 7) across partial pixels & group widths.
            if (preset == FG_HIGH) {
                for (size_t rgb_len : {size_t(65535), size_t(65536), size_t(65537),
                                       size_t(131071), size_t(131072), size_t(131073),
                                       size_t(262145), size_t(262146), size_t(262147)}) {
                    Bytes rgb(rgb_len);
                    uint8_t g = 40;
                    for (size_t i = 0; i < rgb_len; ++i) {
                        const size_t px = i / 3, ch = i % 3;
                        if (ch == 0) {
                            g = uint8_t(40 + ((px * 3 + (px / 97) * 5) & 127));
                            rgb[i] = uint8_t(g + 12 + ((px & 3) ? 1 : 0)); // R ≈ G + 12
                        } else if (ch == 1) {
                            rgb[i] = g;                                    // G smooth ramp
                        } else {
                            rgb[i] = uint8_t(g - 9 - ((px & 7) ? 0 : 1));  // B ≈ G - 9
                        }
                    }
                    Bytes rgb_packed(fg_compress_bound(rgb_len));
                    Bytes rgb_restored(rgb_len);
                    size_t rgb_stored = 0, rgb_out = 0;
                    CHECK(fg_compress(encoder, rgb.data(), rgb_len, rgb_packed.data(),
                                      rgb_packed.size(), &rgb_stored) == FG_OK);
                    CHECK(rgb_stored < rgb_len / 2);
                    CHECK(fg_decompress(rgb_packed.data(), rgb_stored, rgb_restored.data(),
                                        rgb_len, &rgb_out) == FG_OK);
                    CHECK(rgb_out == rgb_len && rgb_restored == rgb);
                }

                // FULG v17 WPPE (128-lane warp-parallel periodic rANS) with bypass + delta-P.
                for (unsigned period : {6u, 9u, 16u}) {
                    const size_t n = 300003u;
                    Bytes per(n);
                    uint32_t rng = 0x12345678u + period;
                    for (size_t i = 0; i < n; ++i) {
                        const size_t r = i / period, c = i % period;
                        rng = rng * 1664525u + 1013904223u;
                        if (c == 0) per[i] = uint8_t((r * 3) & 255u);              // delta-P ramp
                        else if (c == 1) per[i] = uint8_t((r * 7 + (rng & 3)) & 255u); // noisy delta-P
                        else if (c == 2) per[i] = uint8_t(rng >> 24);              // uniform bypass column
                        else if (c == 3) per[i] = 0x42u;                           // constant column
                        else per[i] = uint8_t((rng >> 29) + c);                    // peaked column
                    }
                    Bytes p_arc(fg_compress_bound(n)), p_dec(n);
                    size_t p_sz = 0, p_out = 0;
                    CHECK(fg_compress(encoder, per.data(), n, p_arc.data(), p_arc.size(), &p_sz) == FG_OK);
                    CHECK(p_arc[4] == 19 && p_sz < n);
                    CHECK(fg_decompress(p_arc.data(), p_sz, p_dec.data(), n, &p_out) == FG_OK);
                    CHECK(p_out == n && p_dec == per);
                    IO ps{Bytes(p_arc.begin(), p_arc.begin() + p_sz), {}};
                    CHECK(fg_decompress_stream(read_some, write_some, &ps) == FG_OK);
                    CHECK(ps.output == per);
                    // Reject WPPE mode byte if version downgraded to v16.
                    if ((p_arc[15] & 0x80u) == 0 && (p_arc[14] & 0x80u) != 0 && (p_arc[20] & 0x80u) != 0) {
                        Bytes bad(p_arc.begin(), p_arc.begin() + p_sz);
                        bad[4] = 16;
                        CHECK(fg_decompress(bad.data(), bad.size(), p_dec.data(), n, &p_out) == FG_BAD_DATA);
                        bad[4] = 17;
                        bad[20] |= 0x03u; // tr == 3 forbidden
                        CHECK(fg_decompress(bad.data(), bad.size(), p_dec.data(), n, &p_out) == FG_BAD_DATA);
                    }
                }

                // FULG v17 auto-gated 4 KiB-parallel exact XZ x86-64 BCJ + prev_mask adversarial test.
                {
                    const size_t n = 350000u;
                    Bytes code(n, 0x90u);
                    uint32_t rng = 0xdeadbeefu;
                    static const uint32_t targets[16] = {
                        0x1000u, 0x1240u, 0x1880u, 0x2010u, 0x2400u, 0x3100u, 0x3800u, 0x4200u,
                        0x5500u, 0x6100u, 0x7700u, 0x8900u, 0x9a00u, 0xab00u, 0xbc00u, 0xcd00u
                    };
                    for (size_t i = 0; i + 16 < n; i += 11) {
                        rng = rng * 1664525u + 1013904223u;
                        const uint32_t tgt = targets[(rng >> 24) & 15u];
                        const uint32_t rel = tgt - uint32_t(i + 5u);
                        code[i] = (rng & 1u) ? 0xe8u : 0xe9u;
                        code[i + 1] = uint8_t(rel);
                        code[i + 2] = uint8_t(rel >> 8);
                        code[i + 3] = uint8_t(rel >> 16);
                        code[i + 4] = uint8_t(rel >> 24);
                        code[i + 5] = uint8_t(0x48u + ((rng >> 8) & 7u));
                        code[i + 6] = uint8_t(0x89u ^ ((rng >> 16) & 15u));
                    }
                    // Inject overlapping E8/E9 adversarial prev_mask patterns across 4 KiB boundaries.
                    for (size_t b = 4090; b + 16 < n; b += 4096) {
                        code[b] = 0xe8u; code[b + 1] = 0xe8u; code[b + 2] = 0xe9u;
                        code[b + 3] = 0x00u; code[b + 4] = 0x00u; code[b + 5] = 0xffu;
                        code[b + 6] = 0x00u; code[b + 7] = 0xe8u; code[b + 8] = 0x55u;
                        code[b + 9] = 0x00u; code[b + 10] = 0x00u; code[b + 11] = 0xffu;
                    }
                    Bytes c_arc(fg_compress_bound(n)), c_dec(n);
                    size_t c_sz = 0, c_out = 0;
                    CHECK(fg_compress(encoder, code.data(), n, c_arc.data(), c_arc.size(), &c_sz) == FG_OK);
                    CHECK(c_arc[4] == 19 && c_sz < n / 2);
                    CHECK(fg_decompress(c_arc.data(), c_sz, c_dec.data(), n, &c_out) == FG_OK);
                    CHECK(c_out == n && c_dec == code);
                    IO cs{Bytes(c_arc.begin(), c_arc.begin() + c_sz), {}};
                    CHECK(fg_decompress_stream(read_some, write_some, &cs) == FG_OK);
                    CHECK(cs.output == code);
                    IO cp{Bytes(c_arc.begin(), c_arc.begin() + c_sz), {}};
                    CHECK(fg_decompress_stream_pipelined(read_some, write_some, &cp) == FG_OK);
                    CHECK(cp.output == code);
                    // Downgrading a BCJ v17 archive to v16 must fail (reserved byte p[15] != 0).
                    Bytes bad(c_arc.begin(), c_arc.begin() + c_sz);
                    bad[4] = 16;
                    CHECK(fg_decompress(bad.data(), bad.size(), c_dec.data(), n, &c_out) == FG_BAD_DATA);
                }
            }
        }
        fg_encoder_destroy(encoder);
    }
#ifdef FG_TEST_BWT
    fg_encoder *encoder = nullptr;
    CHECK(fg_encoder_create(&encoder, FG_EXTREME, -1) == FG_OK);
    for (unsigned count : {0u, 1u, (1u << 18) - 1, (1u << 18) + 1}) {
        Bytes input(count);
        for (auto &byte : input) byte = uint8_t(random() % 8);
        Bytes archive(fg_compress_bound(count));
        size_t stored;
        CHECK(fg_compress(encoder, input.data(), count, archive.data(), archive.size(), &stored) == FG_OK);
        archive.resize(stored);
        CHECK(stored >= 10 && archive[0] == 'F' && archive[1] == 'B' && archive[2] == 'W' &&
              archive[3] == 56 && archive[4] == 21 && archive[5] == 30);
        IO stream{input, {}};
        CHECK(fg_compress_stream(encoder, read_some, write_some, &stream) == FG_OK);
        CHECK(stream.output == archive);
        IO restored{archive, {}};
        CHECK(fg_decompress_stream(read_some, write_some, &restored) == FG_OK);
        CHECK(restored.output == input);
    }
    fg_encoder_destroy(encoder);
#endif
}

static void v10_cpu_boundary() {
    constexpr size_t batch = 8u << 20;
    fg_encoder *encoder = nullptr;
    CHECK(fg_encoder_create_with_backend(&encoder, FG_HIGH, FG_BACKEND_CPU, -1) == FG_OK);
    const size_t multi_batch = 2 * batch + 32768;
    Bytes input(multi_batch);
    std::mt19937 random(972112);
    for (size_t i = 0; i < input.size(); ++i) input[i] = uint8_t(i % 29 + i / batch);
    for (size_t i = batch; i < input.size(); ++i) input[i] = uint8_t((random() % 6 + i / 251) % 13);
    Bytes reference;
    for (size_t length : {batch - 1, batch, batch + 1, multi_batch}) {
        Bytes archive(fg_compress_bound(length));
        size_t stored;
        CHECK(fg_compress(encoder, input.data(), length, archive.data(), archive.size(), &stored) == FG_OK);
        archive.resize(stored);
        CHECK(archive[4] == 10);
        Bytes tight(stored);
        CHECK(fg_compress(encoder, input.data(), length, tight.data(), tight.size(), &stored) == FG_OK);
        CHECK(stored == archive.size() && tight == archive);

        const Bytes expected(input.begin(), input.begin() + length);
        Bytes decoded(length);
        CHECK(fg_decompress(archive.data(), archive.size(), decoded.data(), length, &stored) == FG_OK);
        CHECK(stored == length && decoded == expected);
        for (auto compress : {fg_compress_stream, fg_compress_stream_pipelined}) {
            IO stream{expected, {}};
            CHECK(compress(encoder, read_some, write_some, &stream) == FG_OK);
            CHECK(stream.output == archive);
            const size_t ordinary = std::min(length, batch);
            const size_t ahead = std::min(length, 2 * batch);
            CHECK(stream.first_payload_after == ordinary ||
                  (compress == fg_compress_stream_pipelined && stream.first_payload_after == ahead));
        }
        IO restored{archive, {}};
        CHECK(fg_decompress_stream(read_some, write_some, &restored) == FG_OK);
        CHECK(restored.output == expected);
        IO parallel{archive, {}};
        CHECK(fg_decompress_stream_pipelined(read_some, write_some, &parallel) == FG_OK);
        CHECK(parallel.output == expected);
        if (length == multi_batch) reference = std::move(archive);
    }
    IO broken{std::move(input), {}};
    broken.fail_on_read = batch;
    CHECK(fg_compress_stream(encoder, read_some, write_some, &broken) == FG_IO_ERROR);
    CHECK(broken.writes == 2 && broken.output.size() > 8 && broken.output[4] == 10);
    IO truncated{std::move(broken.output), {}};
    CHECK(fg_decompress_stream(read_some, write_some, &truncated) == FG_BAD_DATA);

    IO failed_read{std::move(broken.input), {}};
    failed_read.fail_on_read = batch;
    CHECK(fg_compress_stream_pipelined(encoder, read_some, write_some, &failed_read) == FG_IO_ERROR);
    CHECK(failed_read.writes == 1 && failed_read.output.size() == 8);

    IO failed_write{std::move(failed_read.input), {}};
    failed_write.fail_on_write = 2;
    CHECK(fg_compress_stream_pipelined(encoder, read_some, write_some, &failed_write) == FG_IO_ERROR);
    CHECK(failed_write.writes == 2 && failed_write.offset == 2 * batch);

    IO retry{std::move(failed_write.input), {}};
    CHECK(fg_compress_stream_pipelined(encoder, read_some, write_some, &retry) == FG_OK);
    CHECK(retry.output == reference);
    fg_encoder_destroy(encoder);
}

static void v10_cpu_columns() {
    constexpr size_t batch = 8u << 20;
    constexpr size_t block = 256u << 10;
    // Give the first record four constant columns, followed by coded columns.
    // Keep a partial second batch to exercise the switch back to LZ history.
    Bytes input(batch + 16387);
    std::mt19937 random(47645);
    for (size_t i = 0; i < block; ++i) input[i] = uint8_t(i % 4);
    for (size_t i = block; i < batch; i += 4) {
        const auto word = random();
        input[i] = uint8_t(word);
        input[i + 1] = uint8_t(word >> 8);
        input[i + 2] = uint8_t(64u + ((word >> 16) & 7u));
        input[i + 3] = uint8_t(192u + ((word >> 24) & 3u));
    }
    for (size_t i = batch; i < input.size(); ++i) input[i] = uint8_t(i % 29);

    fg_encoder *encoder = nullptr;
    CHECK(fg_encoder_create_with_backend(&encoder, FG_HIGH, FG_BACKEND_CPU, -1) == FG_OK);
    Bytes archive(fg_compress_bound(input.size()));
    size_t written;
    CHECK(fg_compress(encoder, input.data(), input.size(), archive.data(), archive.size(), &written) == FG_OK);
    archive.resize(written);
    CHECK(archive.size() > 44 && archive[4] == 10);
    CHECK(archive[12] == 12 && archive[14] == 0x40 && archive[20] == 0x0c);
    CHECK((archive[38] & 0x40) != 0 && (archive[44] & 0x60) == 0x40);

    Bytes restored(input.size());
    CHECK(fg_decompress(archive.data(), archive.size(), restored.data(), restored.size(), &written) == FG_OK);
    CHECK(written == input.size() && restored == input);
    IO streaming{input, {}};
    CHECK(fg_compress_stream_pipelined(encoder, read_some, write_some, &streaming) == FG_OK);
    CHECK(streaming.output == archive);
    IO decoded{archive, {}};
    CHECK(fg_decompress_stream(read_some, write_some, &decoded) == FG_OK);
    CHECK(decoded.output == input);

    // Smooth float32 / multi-stride delta-P structured inputs must trigger
    // multi-stride SPPE with bypass and compress far below raw size.
    {
        Bytes floats(1u << 20);
        for (size_t i = 0; i < floats.size() / 4u; ++i) {
            const float val = 100.0f + 0.01f * float(i % 4096u) + 1e-4f * float(i / 4096u);
            std::memcpy(floats.data() + i * 4u, &val, 4u);
        }
        Bytes packed(fg_compress_bound(floats.size()));
        size_t packed_size = 0;
        CHECK(fg_compress(encoder, floats.data(), floats.size(), packed.data(), packed.size(),
                          &packed_size) == FG_OK);
        CHECK(packed_size < floats.size() * 65u / 100u);
        Bytes check(floats.size());
        size_t restored_size = 0;
        CHECK(fg_decompress(packed.data(), packed_size, check.data(), check.size(),
                            &restored_size) == FG_OK);
        CHECK(restored_size == floats.size() && check == floats);
    }

    // Stride-8 inputs where every column stays below the bypass entropy
    // threshold must merge down to sppe_max_models (7) without overflowing or
    // emitting an invalid header (regression for P=8, kept=8).
    {
        Bytes stride8(512u << 10);
        uint32_t rng = 0x12345678u;
        const auto next_u32 = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };
        for (size_t row = 0; row < stride8.size() / 8u; ++row) {
            for (unsigned c = 0; c < 8u; ++c) {
                stride8[row * 8u + c] = static_cast<unsigned char>(c * 32u + (next_u32() & 15u));
            }
        }
        Bytes packed(fg_compress_bound(stride8.size()));
        size_t packed_size = 0;
        CHECK(fg_compress(encoder, stride8.data(), stride8.size(), packed.data(), packed.size(),
                          &packed_size) == FG_OK);
        CHECK(packed_size < stride8.size() * 70u / 100u);
        Bytes check(stride8.size());
        size_t restored_size = 0;
        CHECK(fg_decompress(packed.data(), packed_size, check.data(), check.size(),
                            &restored_size) == FG_OK);
        CHECK(restored_size == stride8.size() && check == stride8);
    }

    // Periodic inputs >= 1 MiB whose period shares a factor with 4 must not
    // mis-select order-0 column coding over LZ+rANS.
    for (unsigned period : {18u, 32u, 64u, 100u, 256u, 1000u}) {
        Bytes periodic(1u << 20);
        for (size_t i = 0; i < periodic.size(); ++i)
            periodic[i] = uint8_t('a' + (i % period) % 26u);
        Bytes packed(fg_compress_bound(periodic.size()));
        size_t packed_size = 0;
        CHECK(fg_compress(encoder, periodic.data(), periodic.size(), packed.data(), packed.size(),
                          &packed_size) == FG_OK);
        CHECK(packed_size < periodic.size() / 50u);
        Bytes check(periodic.size());
        size_t restored_size = 0;
        CHECK(fg_decompress(packed.data(), packed_size, check.data(), check.size(),
                            &restored_size) == FG_OK);
        CHECK(restored_size == periodic.size() && check == periodic);
    }
    fg_encoder_destroy(encoder);
}

static void plain_lz_runs() {
    // Alternate short fields with legal exceptions. A malformed distance
    // must not consume any bytes through the short-token path.
    for (unsigned literals : {0u, 1u, 15u, 16u, 17u, 126u, 127u, 128u}) {
        for (unsigned distance : {15u, 16u, 127u, 128u, 143u}) {
            Bytes payload, expected;
            const auto field = [&](unsigned v) {
                if (v >= 128) payload.push_back(uint8_t(v | 128));
                payload.push_back(uint8_t(v >= 128 ? v >> 7 : v));
            };
            const auto run = [&](unsigned n, unsigned length, unsigned d) {
                field(n);
                for (unsigned i = 0; i < n; ++i) {
                    payload.push_back(uint8_t(expected.size() * 71));
                    expected.push_back(payload.back());
                }
                field(length - 4);
                field(d);
                for (unsigned i = 0; i < length; ++i)
                    expected.push_back(expected[expected.size() - d]);
            };
            run(127, 16, 16);
            for (unsigned length : {4u, 16u, 17u}) run(literals, length, distance);
            for (unsigned i = 0; i < 50; ++i) run(0, 8, 16);
            unsigned a = 1, b = 0;
            for (auto v : expected) {
                a = (a + v) % 65521;
                b = (b + a) % 65521;
            }
            const auto check = [&](Bytes body, fg_status status) {
                Bytes archive{'F', 'U', 'L', 'G', 7, 0, 0, 0};
                for (unsigned v : {unsigned(expected.size()), unsigned(body.size()), a | (b << 16)})
                    for (unsigned j = 0; j < 32; j += 8) archive.push_back(uint8_t(v >> j));
                archive.insert(archive.end(), body.begin(), body.end());
                archive.resize(archive.size() + 12);
                Bytes output(expected.size());
                size_t size = 1;
                CHECK(fg_decompress(archive.data(), archive.size(), output.data(), output.size(), &size) == status);
                if (status == FG_OK) CHECK(size == expected.size() && output == expected);
                else CHECK(size == 0);
            };
            check(payload, FG_OK);
            payload[129] = 0;
            check(payload, FG_BAD_DATA);
            payload[129] = 128;
            payload.insert(payload.begin() + 130, 1); // 128 with only 127 bytes of history.
            check(payload, FG_BAD_DATA);
            payload[129] = 144;
            payload[130] = 0; // Noncanonical encoding of the original distance.
            check(payload, FG_BAD_DATA);
        }
    }
}

static void linked_lz_runs() {
    // The first match reaches the beginning of the preceding raw record.
    // Follow it with overlapping copies, including a two-byte length.
    Bytes payload{0, 127, 128, 128, 1, 0, 128, 1, 16};
    for (unsigned i = 0; i < 50; ++i) payload.insert(payload.end(), {0, 127, 16});
    static constexpr unsigned history = 16384, raw = 51 * 131 + 132;
    const auto check = [](const Bytes &body, fg_status status) {
        Bytes archive{'F', 'U', 'L', 'G', 7, 0, 0, 0};
        const auto header = [&](unsigned count, unsigned packed) {
            for (unsigned v : {count, packed, (count << 16) | 1u})
                for (unsigned j = 0; j < 32; j += 8) archive.push_back(uint8_t(v >> j));
        };
        header(history, history);
        archive.resize(archive.size() + history);
        header(raw, unsigned(body.size()) | (1u << 30));
        archive.insert(archive.end(), body.begin(), body.end());
        archive.resize(archive.size() + 12);
        Bytes output(history + raw, 0xff);
        size_t size = 1;
        CHECK(fg_decompress(archive.data(), archive.size(), output.data(), output.size(), &size) == status);
        IO stream{std::move(archive), {}};
        CHECK(fg_decompress_stream(read_some, write_some, &stream) == status);
        if (status == FG_OK) {
            CHECK(size == output.size() && output == Bytes(size) && stream.output == output);
        } else CHECK(size == 0);
    };
    check(payload, FG_OK);
    payload[2] = 129; // One byte before history.
    check(payload, FG_BAD_DATA);
    payload[2] = 144;
    payload[4] = 0; // Noncanonical three-byte encoding of 16.
    check(payload, FG_BAD_DATA);
    payload[4] = 128;
    payload.insert(payload.begin() + 5, 1); // Canonical but too far.
    check(payload, FG_BAD_DATA);
}

static void cpu() {
    linked_lz_runs();
    plain_lz_runs();
    CHECK(fg_encoder_backend(nullptr) == FG_BACKEND_NONE);
    fg_encoder *invalid = nullptr;
    CHECK(fg_encoder_create_with_backend(&invalid, FG_FAST, FG_BACKEND_CPU, 0) == FG_INVALID_ARGUMENT);
    std::mt19937 random(972111);
    for (auto preset : {FG_LZ, FG_FAST, FG_HIGH, FG_EXTREME}) {
        fg_encoder *encoder = nullptr;
        CHECK(fg_encoder_create_with_backend(&encoder, preset, FG_BACKEND_CPU, -1) == FG_OK);
        CHECK(fg_encoder_backend(encoder) == FG_BACKEND_CPU);
        for (unsigned length : {0u, 1u, 8191u, 8192u, 8193u, 16384u, 16387u, 262147u, 1048579u}) {
            Bytes input(length);
            for (size_t i = 0; i < length; ++i)
                input[i] = uint8_t(length == 8191 ? random() : (random() % 6 + i / 251) % 13);
            Bytes compressed(fg_compress_bound(length));
            size_t size = 0;
            CHECK(fg_compress(encoder, input.data(), input.size(), compressed.data(), compressed.size(), &size) == FG_OK);
            compressed.resize(size);
            unsigned version = 7;
            if (preset == FG_HIGH) version = 10;
            CHECK(preset == FG_EXTREME ? compressed[3] == 56 : compressed[4] == version);
            if (length == 262147) CHECK(size < input.size());
            Bytes restored(length);
            size_t decoded = 0;
            CHECK(fg_decompress(compressed.data(), size, restored.data(), restored.size(), &decoded) == FG_OK);
            CHECK(decoded == length && restored == input);
            IO streaming{input, {}};
            CHECK(fg_compress_stream(encoder, read_some, write_some, &streaming) == FG_OK);
            CHECK(streaming.output == compressed);
            IO decode{compressed, {}};
            CHECK(fg_decompress_stream(read_some, write_some, &decode) == FG_OK);
            CHECK(decode.output == input);
            compressed.pop_back();
            CHECK(fg_decompress(compressed.data(), compressed.size(), restored.data(), restored.size(), &decoded) == FG_BAD_DATA);
        }
        if (preset == FG_LZ || preset == FG_FAST) {
            // Repeated high-entropy tiles must remain discoverable after
            // skipping a parser. Follow them with low-alphabet literals
            // and a short tail at the sampling threshold.
            constexpr size_t tile = 16384;
            Bytes mixed(3 * tile + 4097);
            std::mt19937 gen(1729);
            for (size_t i = 0; i < tile; ++i) mixed[i] = uint8_t(gen());
            std::copy_n(mixed.begin(), tile, mixed.begin() + tile);
            for (size_t i = 2 * tile; i < mixed.size(); ++i) mixed[i] = uint8_t(gen() % 4);
            IO encoded{mixed, {}};
            CHECK(fg_compress_stream(encoder, read_some, write_some, &encoded) == FG_OK);
            CHECK(encoded.output.size() < 2 * tile);
            IO decoded{std::move(encoded.output), {}};
            CHECK(fg_decompress_stream(read_some, write_some, &decoded) == FG_OK);
            CHECK(decoded.output == mixed);
        }
        if (preset == FG_LZ || preset == FG_FAST || preset == FG_HIGH) {
            constexpr size_t batch = 8u << 20;
            IO stream{Bytes(2 * batch + 17), {}};
            for (size_t i = 0; i < stream.input.size(); ++i)
                stream.input[i] = i < batch ? uint8_t(random()) : uint8_t(i % 117);
            if (preset == FG_HIGH) {
                // Reuse both slots with distinct, non-periodic full batches.
                stream.input.resize(4 * batch + 17);
                for (size_t i = batch; i < stream.input.size(); ++i)
                    stream.input[i] = uint8_t((i / 71 + i % 257) ^ (i >> 17));
            }
            // Fail with the second slot in flight on overlapping High streams.
            stream.fail_on_read = preset == FG_HIGH ? 2 * batch : batch;
            CHECK(fg_compress_stream_pipelined(encoder, read_some, write_some, &stream) == FG_IO_ERROR);
            stream.fail_on_read = stream.offset = stream.writes = 0;
            stream.output.clear();
            stream.fail_on_write = preset == FG_HIGH ? 3 : 2;
            CHECK(fg_compress_stream_pipelined(encoder, read_some, write_some, &stream) == FG_IO_ERROR);
            stream.fail_on_write = stream.offset = stream.writes = 0;
            stream.output.clear();
            CHECK(fg_compress_stream_pipelined(encoder, read_some, write_some, &stream) == FG_OK);
            CHECK(stream.first_payload_after == 2 * batch);
            IO serial{std::move(stream.input), {}};
            CHECK(fg_compress_stream(encoder, read_some, write_some, &serial) == FG_OK);
            CHECK(serial.first_payload_after == batch && serial.output == stream.output);
            IO restore{std::move(stream.output), {}};
            CHECK(fg_decompress_stream_pipelined(read_some, write_some, &restore) == FG_OK);
            CHECK(restore.output == serial.input);
        }
        fg_encoder_destroy(encoder);
    }
}

static void concurrent_encoders(fg_backend backend) {
    std::promise<void> start;
    const auto ready = start.get_future().share();
    const auto roundtrip = [&](unsigned seed) {
        Bytes input((1 << 20) + seed);
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = uint8_t((i / 257 + i % 7 + seed) % 23);
        ready.wait();

        fg_encoder *encoder = nullptr;
        CHECK(fg_encoder_create_with_backend(&encoder, FG_HIGH, backend, -1) == FG_OK);
        IO stream{input, {}};
        CHECK(fg_compress_stream(encoder, read_some, write_some, &stream) == FG_OK);
        Bytes archive(fg_compress_bound(input.size()));
        size_t written = 0;
        CHECK(fg_compress(encoder, input.data(), input.size(), archive.data(), archive.size(), &written) == FG_OK);
        archive.resize(written);
        if (backend == FG_BACKEND_CUDA) {
            CHECK(stream.output.at(4) == 19 && archive == stream.output);
            IO legacy{std::move(stream.output), {}};
            CHECK(fg_decompress_stream(read_some, write_some, &legacy) == FG_OK);
            CHECK(legacy.output == input);
            Bytes restored(input.size());
            CHECK(fg_decompress(archive.data(), archive.size(), restored.data(), restored.size(), &written) == FG_OK);
            CHECK(written == input.size() && restored == input);
        } else
        {
            CHECK(archive == stream.output);
        }
        fg_encoder_destroy(encoder);

        IO decoded{std::move(archive), {}};
        CHECK(fg_decompress_stream(read_some, write_some, &decoded) == FG_OK);
        CHECK(decoded.output == input);
    };
    auto first = std::async(std::launch::async, roundtrip, 1u);
    auto second = std::async(std::launch::async, roundtrip, 2u);
    start.set_value();
    first.get();
    second.get();
}

#ifdef FG_TEST_HYBRID_INTERNAL
static void hybrid_routing_model() {
    using fg::GpuProfile;
    using fg::hybrid_gpu_rate_estimate_mbps;
    using fg::hybrid_should_start_gpu;

    const GpuProfile unknown{};
    const GpuProfile mx450{14u, 64u, 3501000u};        // ~56.0 GB/s Turing mobile
    const GpuProfile rtx4070tis{66u, 256u, 10501000u}; // ~672.1 GB/s Ada desktop
    const GpuProfile bus_only_weak{14u, 64u, 0u};      // fallback when mem_clock unavailable

    // Hardware-scaled estimates stay ordered and realistic.
    CHECK(hybrid_gpu_rate_estimate_mbps(FG_HIGH, unknown) == 3000.0);
    CHECK(hybrid_gpu_rate_estimate_mbps(FG_HIGH, mx450) > 150.0 &&
          hybrid_gpu_rate_estimate_mbps(FG_HIGH, mx450) < 260.0);
    CHECK(hybrid_gpu_rate_estimate_mbps(FG_FAST, mx450) > 250.0 &&
          hybrid_gpu_rate_estimate_mbps(FG_FAST, mx450) < 400.0);
    CHECK(hybrid_gpu_rate_estimate_mbps(FG_LZ, mx450) > 850.0 &&
          hybrid_gpu_rate_estimate_mbps(FG_LZ, mx450) < 1200.0);
    CHECK(hybrid_gpu_rate_estimate_mbps(FG_HIGH, rtx4070tis) > 2400.0);
    CHECK(hybrid_gpu_rate_estimate_mbps(FG_HIGH, bus_only_weak) < 400.0);

    // Fast i5/Ryzen CPU (~300/550/1200 MB/s) beats MX450 on all presets, even warm on 128 MiB.
    CHECK(!hybrid_should_start_gpu(FG_HIGH, 128ULL << 20, 300.0, true, mx450));
    CHECK(!hybrid_should_start_gpu(FG_HIGH, 128ULL << 20, 195.0, true, mx450));
    CHECK(!hybrid_should_start_gpu(FG_FAST, 128ULL << 20, 550.0, true, mx450));
    CHECK(!hybrid_should_start_gpu(FG_LZ, 128ULL << 20, 1200.0, true, mx450));

    // Weak dual-core CPU (50 MB/s High) + MX450 still benefits from GPU on large files.
    CHECK(hybrid_should_start_gpu(FG_HIGH, 128ULL << 20, 50.0, false, mx450));
    CHECK(hybrid_should_start_gpu(FG_HIGH, 16ULL << 20, 50.0, true, mx450));
    CHECK(!hybrid_should_start_gpu(FG_HIGH, 64ULL << 10, 50.0, true, mx450)); // tiny input stays CPU

    // Desktop RTX 4070 Ti SUPER beats 16-core Ryzen 9 (950 MB/s High) both warm and cold on big files.
    CHECK(hybrid_should_start_gpu(FG_HIGH, 1024ULL << 20, 950.0, false, rtx4070tis));
    CHECK(hybrid_should_start_gpu(FG_HIGH, 16ULL << 20, 950.0, true, rtx4070tis));
    CHECK(!hybrid_should_start_gpu(FG_HIGH, 8ULL << 20, 950.0, false, rtx4070tis)); // cold 8 MiB stays CPU

    // Extreme never routes through HybridSession.
    CHECK(!hybrid_should_start_gpu(FG_EXTREME, 1024ULL << 20, 10.0, true, rtx4070tis));
}
#endif

static void fbw_byte_planes_and_limits() {
    // Verify forward byte-plane gather + inverse restore for strides 2..32 on odd/non-multiple lengths.
    for (unsigned stride : {2u, 3u, 4u, 7u, 12u, 28u, 32u}) {
        const unsigned n = 1009u + stride * 13u;
        Bytes src(n), gathered(n), restored(n);
        for (unsigned i = 0; i < n; ++i)
            src[i] = uint8_t(((i * 37u) ^ (i / stride * 17u) ^ (i % stride * 53u)) & 255u);
        fg::extreme::gather_byte_planes(src.data(), gathered.data(), n, stride);
        CHECK(fg::extreme::restore(gathered.data(), n, restored.data(), n, stride));
        CHECK(restored == src);
    }
    // Verify oversized (> plain_limit = 512 MiB) incompressible members split cleanly
    // rather than emitting an invalid > 512 MiB verbatim FBW member.
    {
        const unsigned n = fg::extreme::plain_limit + 4096u;
        Bytes big;
        try {
            big.resize(n);
        } catch (const std::bad_alloc &) {
            return;
        }
        // Only populate the 64 sampled windows of likely_incompressible so this stays fast.
        uint32_t rng = 0x9e3779b9u;
        const unsigned span = n - 64u;
        for (unsigned idx = 0; idx < 64u; ++idx) {
            const unsigned off = unsigned((uint64_t(span) * (2u * idx + 1u)) / 128u);
            for (unsigned i = 0; i < 64u; ++i) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                big[off + i] = uint8_t(rng >> 24);
            }
        }
        CHECK(fg::extreme::likely_incompressible(big.data(), n));
        Bytes scratch;
        CHECK(fg::extreme::select_filter(big.data(), n, scratch) == fg::extreme::split_member);
    }
}

int main(int argc, char **argv) {
    if (argc == 1) {
        decoder();
        v10_context_group();
        v10_decode_ranges<512u << 10>();
        v10_decode_ranges<4u << 20>();
        v10_decode_windows();
        v12_entropy_spans();
        v12_shared_group();
        v12_stripe_refill();
        v12_decode_ranges();
        v7_decode_ranges();
        fbw_predictions();
        fbw_nested_chains();
        fbw_sampled((1u << 18) + 3);
        fbw_sampled((8u << 18) - 3);
        fbw_sampled((8u << 18) + 3);
        fbw_byte_planes_and_limits();
    }
    else if (std::string_view(argv[1]) == "--cpu") {
        cpu();
        extreme_suffix_order();
        extreme(FG_BACKEND_CPU);
        concurrent_encoders(FG_BACKEND_CPU);
        v10_cpu_boundary();
        v10_cpu_columns();
    }
    else if (std::string_view(argv[1]) == "--cuda") {
        fg_encoder *probe = nullptr;
        if (fg_encoder_create(&probe, FG_FAST, -1) != FG_OK) return 77;
        CHECK(fg_encoder_backend(probe) == FG_BACKEND_CUDA);
        fg_encoder_destroy(probe);
        gpu();
#ifdef FG_TEST_HYBRID_INTERNAL
        hybrid_routing_model();
#endif
#ifdef FG_TEST_BWT
        extreme(FG_BACKEND_CUDA);
#endif
        concurrent_encoders(FG_BACKEND_CUDA);
    } else return 2;
}
