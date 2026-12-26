#include "cpu_encoder.h"
#include "parallelism.h"
#include "adler32.h"
#include "cpu_entropy.h"

#define BWT_TILE_LOG 18
#include "fbw_format.h"
#include "extreme.h"
#include "extreme_sort.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <memory>
#include <new>
#include <system_error>
#include <thread>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace fg {
namespace {
using namespace cpu_entropy;

constexpr unsigned hash_bits = 16;
constexpr unsigned hash_slots = 1u << hash_bits;
constexpr unsigned history = 1u << 18u;
constexpr unsigned member_bits = 20;
constexpr unsigned member_size = 1u << member_bits;
constexpr uint32_t hash_multiplier = 2654435761u;

unsigned hash_word(uint32_t word) {
    return (word * hash_multiplier) >> (32u - hash_bits);
}

struct MatchIndex {
    unsigned heads[hash_slots]{};
    unsigned links[history];

    // Balanced inspects just two candidates. Keep both together in the
    // otherwise idle chain storage, avoiding a dependent history lookup.
    static_assert(2 * hash_slots <= history);
    template<fg_preset preset>
    uint64_t add(uint32_t word, unsigned position) {
        const uint32_t mixed = word * hash_multiplier;
        const unsigned hash = mixed >> (32u - hash_bits);
        if constexpr (preset == FG_HIGH) {
            const unsigned previous = heads[hash];
            links[position & (history - 1u)] = previous;
            heads[hash] = position + 1u;
            return previous;
        } else {
            // Hashable positions leave at least four bytes in the member.
            // XOR cancels matching tags and leaves misses outside the member.
            const unsigned tag = mixed << member_bits;
            const unsigned entry = tag | (position + 1u);
            if constexpr (preset == FG_FAST) {
                auto *bucket = links + 2 * hash;
                const unsigned second = bucket[1];
                const unsigned first = bucket[0];
                bucket[1] = first;
                bucket[0] = entry;
                return (uint64_t(second ^ tag) << 32) | (first ^ tag);
            } else {
                const unsigned previous = heads[hash];
                heads[hash] = entry;
                return previous ^ tag;
            }
        }
    }
};

unsigned match_length(const byte *a, const byte *b, unsigned limit) {
    unsigned length = 4;
    while (limit - length >= 8 && load<uint64_t>(a + length) == load<uint64_t>(b + length))
        length += 8;
    while (length < limit && a[length] == b[length]) ++length;
    return length;
}

template<fg_preset preset>
unsigned encode_lz(const byte *input, unsigned start, unsigned raw, unsigned size,
                   MatchIndex &index, byte *scratch) {
    const unsigned end = start + raw;
    unsigned cursor = start, anchor = start;
    recent_distances recent;
    byte *out = scratch;
    while (cursor + 4u <= end) {
        const uint32_t word = load<uint32_t>(input + cursor);
        auto previous = index.add<preset>(word, cursor);
        unsigned chosen_distance = 0, chosen_length = 0, gain = 0;
        const auto consider = [&](unsigned candidate) {
            if (load<uint32_t>(input + candidate) != word) return;
            const unsigned distance = cursor - candidate;
            const unsigned length = match_length(input + cursor, input + candidate, end - cursor);
            const unsigned cost = 1u + varsize(length - 4u) + varsize(recent.code(distance));
            if (length <= cost + gain) return;
            gain = length - cost;
            chosen_distance = distance;
            chosen_length = length;
        };
        if constexpr (preset == FG_HIGH) {
            for (unsigned depth = 0; previous && depth < 8 && chosen_length < 64u; ++depth) {
                const unsigned candidate = unsigned(previous) - 1u;
                if (cursor - candidate >= history) break;
                consider(candidate);
                previous = index.links[candidate & (history - 1u)];
            }
        } else {
            const auto probe = [&](unsigned entry) {
                if (entry && uint64_t(cursor) + 1u - entry < history) consider(entry - 1u);
            };
            probe(unsigned(previous));
            if constexpr (preset == FG_FAST)
                if (chosen_length < 64u) probe(unsigned(previous >> 32));
        }
        if constexpr (preset != FG_LZ) {
            for (unsigned distance : {recent.first, recent.second, recent.third})
                if (distance && chosen_length < 64u) consider(cursor - distance);
        }
        if (!chosen_distance) {
            ++cursor;
            continue;
        }
        if (preset == FG_HIGH && chosen_length <= 16u && cursor + 5u <= end) {
            const unsigned next = cursor + 1u;
            const uint32_t next_word = load<uint32_t>(input + next);
            const unsigned head = index.heads[hash_word(next_word)];
            if (head && next - (head - 1u) < history &&
                load<uint32_t>(input + head - 1u) == next_word) {
                const unsigned length = match_length(input + next, input + head - 1u, end - next);
                const unsigned distance = next - (head - 1u);
                const unsigned cost = 2u + varsize(length - 4u) + varsize(recent.code(distance));
                if (length > cost + gain) {
                    cursor = next;
                    continue;
                }
            }
        }
        const unsigned next = cursor + chosen_length;
        while (cursor > anchor && cursor > chosen_distance &&
               input[cursor - 1u] == input[cursor - chosen_distance - 1u]) {
            --cursor;
            ++chosen_length;
        }
        const unsigned literals = cursor - anchor;
        const unsigned command = varsize(literals) + literals +
            varsize(chosen_length - 4u) + varsize(chosen_distance);
        if (command >= raw - unsigned(out - scratch)) return raw;
        putvar(out, literals);
        std::memcpy(out, input + anchor, literals);
        out += literals;
        putvar(out, chosen_length - 4u);
        putvar(out, chosen_distance);
        recent.use(chosen_distance);
        cursor = next;
        anchor = next;
        for (unsigned near = next - 3u; near < next && near + 4u <= size; ++near)
            index.add<preset>(load<uint32_t>(input + near), near);
    }
    if (anchor != end) {
        const unsigned literals = end - anchor;
        if (varsize(literals) + literals >= raw - unsigned(out - scratch)) return raw;
        putvar(out, literals);
        std::memcpy(out, input + anchor, literals);
        out += literals;
    }
    return unsigned(out - scratch);
}

bool partition_lz(const byte *input, unsigned packed, unsigned raw, SplitLz &split) {
    // Each field uses a single slot and at most seven side bits per original
    // varint byte, even when an explicit recent-distance code adds two.
    const byte *const input_end = input + packed;
    byte *const control_end = split.symbols + packed;
    byte *control = control_end, *literal = split.symbols;
    ControlBits sides{split.side};
    recent_distances recent;
    unsigned produced = 0;
    while (produced < raw) {
        const unsigned count = read_var(input, input_end);
        if (count > raw - produced || count > unsigned(input_end - input)) return false;
        *--control = byte(sides.slot(count));
        std::memcpy(literal, input, count);
        literal += count;
        input += count;
        produced += count;
        if (produced == raw) break;
        const unsigned length = read_var(input, input_end);
        const unsigned distance = read_var(input, input_end);
        if (raw - produced < 4u || length > raw - produced - 4u ||
            distance == 0u || distance > group_size) return false;
        *--control = byte(sides.slot(length));
        *--control = byte(sides.slot(recent.code(distance)));
        recent.use(distance);
        produced += length + 4u;
    }
    if (input != input_end || control_end - control < 3) return false;
    sides.finish();
    split.literals = unsigned(literal - split.symbols);
    split.count = split.literals + unsigned(control_end - control);
    split.bits = sides.bits;
    std::memmove(literal, control, size_t(control_end - control));
    return true;
}

constexpr unsigned max_workers = 16;

// Sample four-byte repeats at several offsets throughout a tile. Low
// collision rates suggest little local LZ structure. A small byte alphabet
// can still be profitable for entropy coding without parsing.
enum class TileMode { parse, literals, raw };
TileMode sample_tile(const byte *src, unsigned size) {
    if (size < 4096) return TileMode::parse;
    uint32_t tags[512]{};
    unsigned histogram[256]{};
    unsigned hits = 0, pairs = 0, distinct = 0, top = 0;
    for (unsigned region = 0; region != 16; ++region) {
        const byte *p = src + (region * size >> 4);
        for (unsigned i = 0; i != 32; ++i) {
            const unsigned word = load<uint32_t>(p + i);
            auto &tag = tags[hash_word(word) >> 7];
            hits += tag == word;
            tag = word;
            auto &count = histogram[p[i]];
            distinct += count == 0;
            pairs += count++;
            top = std::max(top, count);
        }
        if (hits > 2 && (distinct > 16 || top > (region + 1) * 20)) return TileMode::parse;
    }
    // 512 uniform random bytes give about 511 equal pairs. A small
    // alphabet with many short collisions can cost less as direct rANS
    // literals than as a stream of short matches and distances.
    if (hits > 2)
        return distinct <= 16 && hits < 350 && pairs > 12000 ? TileMode::literals : TileMode::parse;
    return pairs > 565 ? TileMode::parse : TileMode::raw;
}

// A repeated tile of incompressible data looks just like noise in
// isolation. Check the previous index before deciding to skip the parser.
// Sparse anchors also let later tiles find copies of a skipped tile.
TileMode select_tile(const byte *input, unsigned start, unsigned size,
                     MatchIndex &index, fg_preset preset) {
    if (preset == FG_HIGH) return TileMode::parse;
    const auto mode = sample_tile(input + start, size);
    if (mode == TileMode::parse) return mode;
    const auto end = start + size;
    for (unsigned pos = start; pos + 32 <= end; pos += 32) {
        const auto word = load<uint32_t>(input + pos);
        const auto hash = hash_word(word);
        const auto last = preset == FG_LZ ? index.heads[hash] : index.links[2 * hash];
        const auto previous = last ^ ((word * hash_multiplier) << member_bits);
        if (previous && pos + 1u - previous < history &&
            !std::memcmp(input + pos, input + previous - 1u, 32))
            return TileMode::parse;
        if (word == load<uint32_t>(input + pos + 4) &&
            !std::memcmp(input + pos, input + pos + 8, 16))
            return TileMode::parse;
    }
    for (unsigned pos = start; pos + 4 <= end; pos += 32) {
        const auto word = load<uint32_t>(input + pos);
        if (preset == FG_LZ) index.add<FG_LZ>(word, pos);
        else index.add<FG_FAST>(word, pos);
    }
    return mode;
}

struct Workspace {
    MatchIndex index;
    byte lz[max_tile], rans[max_tile], split_rans[max_tile];
    SplitLz split;
    std::vector<byte> nested, transformed, bw_frame, ranks;
    std::vector<unsigned> order, shifted, classes, next_classes, counts;

    fg_status fulg(const byte *input, unsigned size, byte *output, size_t capacity,
                   unsigned &written, fg_preset preset) {
        if (preset == FG_FAST) std::fill_n(index.links, 2 * hash_slots, 0u);
        else std::fill(std::begin(index.heads), std::end(index.heads), 0u);
        constexpr unsigned tile = max_tile;
        written = 0;
        for (unsigned start = 0; start < size;) {
            const unsigned raw = std::min(tile, size - start);
            const byte *const body = input + start;
            const auto mode = select_tile(input, start, raw, index, preset);
            unsigned packed = mode != TileMode::parse ? raw : preset == FG_LZ
                ? encode_lz<FG_LZ>(input, start, raw, size, index, lz)
                : preset == FG_FAST
                ? encode_lz<FG_FAST>(input, start, raw, size, index, lz)
                : encode_lz<FG_HIGH>(input, start, raw, size, index, lz);
            const byte *payload = packed < raw ? lz : body;
            unsigned flags = start ? linked_flag : 0;
            if (mode == TileMode::literals || (preset != FG_LZ && mode == TileMode::parse)) {
                unsigned slotted = packed;
                if (preset == FG_HIGH && packed < raw && packed > min_split_header &&
                    partition_lz(lz, packed, raw, split))
                    slotted = encode_rans<true>(split.symbols, split.count, split_rans, packed, &split);
                const unsigned limit = slotted < packed ? slotted + 1 : packed;
                const unsigned coded = encode_rans<false>(payload, packed, rans, limit);
                if (coded < limit) {
                    packed = coded;
                    flags |= entropy_flag;
                    payload = rans;
                } else if (slotted < packed) {
                    packed = slotted;
                    flags |= entropy_flag | split_flag | slot_flag | repeat_flag;
                    payload = split_rans;
                }
            }
            if (record + packed > capacity - written) return FG_NO_SPACE;
            byte *header = output + written;
            put32(header, raw);
            put32(header + 4, packed | flags);
            put32(header + 8, adler32(body, raw));
            std::memcpy(header + record, payload, packed);
            written += record + packed;
            start += raw;
        }
        return FG_OK;
    }

    // Sort cyclic rotations of input plus a virtual low sentinel using
    // stable integer sorts over doubling prefixes. The sentinel makes their
    // order equivalent to conventional suffix order.
    void transform(const byte *input, unsigned size) {
        const unsigned count = size + 1;
        order.resize(count);
        shifted.resize(count);
        classes.resize(count);
        next_classes.resize(count);
        counts.resize(std::max(count, 257u));
        transformed.resize(size);

        std::fill_n(counts.data(), 257, 0u);
        counts[0] = 1;
        for (unsigned i = 0; i < size; ++i) ++counts[1u + input[i]];
        unsigned offset = 0;
        for (unsigned i = 0; i < 257; ++i) {
            const unsigned total = counts[i];
            counts[i] = offset;
            offset += total;
        }
        order[0] = size;
        for (unsigned i = 0; i < size; ++i) order[counts[1u + input[i]]++] = i;
        unsigned classes_used = 1;
        classes[size] = 0;
        for (unsigned row = 1; row < count; ++row) {
            if (row == 1 || input[order[row - 1]] != input[order[row]]) ++classes_used;
            classes[order[row]] = classes_used - 1;
        }
        for (unsigned length = 1; length < count && classes_used < count; length *= 2) {
            std::fill_n(counts.data(), classes_used, 0u);
            for (unsigned i = 0; i < count; ++i) {
                const unsigned pos = order[i];
                shifted[i] = pos >= length ? pos - length : count + pos - length;
                ++counts[classes[shifted[i]]];
            }
            offset = 0;
            for (unsigned i = 0; i < classes_used; ++i) {
                const unsigned total = counts[i];
                counts[i] = offset;
                offset += total;
            }
            for (unsigned pos : shifted) order[counts[classes[pos]]++] = pos;
            classes_used = 1;
            next_classes[order[0]] = 0;
            for (unsigned i = 1; i < count; ++i) {
                const unsigned before = order[i - 1], pos = order[i];
                unsigned a = before + length, b = pos + length;
                if (a >= count) a -= count;
                if (b >= count) b -= count;
                if (classes[before] != classes[pos] || classes[a] != classes[b]) ++classes_used;
                next_classes[pos] = classes_used - 1;
            }
            classes.swap(next_classes);
        }

        unsigned at = 0;
        for (unsigned pos : order)
            if (pos) transformed[at++] = input[pos - 1];
    }

    template<bool Extreme>
    void bwt_tiles(const byte *input, unsigned size) {
        if constexpr (Extreme) {
            // Keep entropy buffers out of the recursive sort's peak.
            std::vector<byte>().swap(transformed);
            std::vector<byte>().swap(ranks);
            const auto rows = extreme::suffixes(input, size, 256);
            transformed.resize(size);
            classes.resize(1 + (size - 1) / fbw::member_stride(size));
            const unsigned step = fbw::member_stride(size);
            const unsigned mask = step - 1u;
            unsigned zero_row = 0u;
            for (unsigned row = 0; row <= size; ++row) {
                if (rows[row] == 0u) { zero_row = row; break; }
            }
            classes[0] = zero_row;
            const unsigned workers = std::min(available_threads(), 16u);
            if (size >= (1u << 20) && workers > 1u) {
                bwt::parallel_ranges<16>(workers, workers, [&](unsigned first, unsigned last) {
                    const unsigned *rp = rows.data();
                    byte *tp = transformed.data();
                    const unsigned r0 = unsigned((uint64_t(first) * (size + 1u)) / workers);
                    const unsigned r1 = unsigned((uint64_t(last) * (size + 1u)) / workers);
                    for (unsigned row = r0; row < r1; ++row) {
                        const unsigned pos = rp[row];
                        if (pos && pos < size && !(pos & mask)) classes[pos / step] = row;
                        if (pos) tp[row < zero_row ? row : row - 1u] = input[pos - 1u];
                    }
                    return true;
                });
            } else {
                unsigned at = 0;
                for (unsigned row = 0; row <= size; ++row) {
                    const unsigned pos = rows[row];
                    if (pos < size && !(pos & mask)) classes[pos / step] = row;
                    if (pos) transformed[at++] = input[pos - 1u];
                }
            }
        } else {
            transform(input, size);
        }
        // Once ranks are unique, each suffix class is its row number. The
        // omitted sentinel occupies row classes[0] in the suffix order.
        const unsigned primary = classes[0], stride = fbw::member_stride(size);
        bw_frame.clear();
        fbw::append_word(bw_frame, size);
        fbw::append_word(bw_frame, primary);
        for (unsigned start = stride; start < size; start += stride)
            fbw::append_word(bw_frame, classes[Extreme ? start / stride : start]);

        if constexpr (Extreme) {
            const unsigned tiles = 1 + (size - 1) / bwt::joint_tile;
            std::vector<std::vector<byte>> parts(tiles);
            ranks.resize(size);
            for (unsigned i = 0; i < tiles; ++i)
                parts[i].resize(8 + std::min(bwt::joint_tile, size - i * bwt::joint_tile));
            if (!bwt::parallel_ranges<64>(tiles, available_threads(),
                [&](unsigned first, unsigned last) {
                    try {
                        auto model = std::make_unique<bwt::Joint>();
                        for (unsigned i = first; i < last; ++i) {
                            const unsigned start = i * bwt::joint_tile;
                            const auto *data = transformed.data() + start;
                            auto &part = parts[i];
                            const unsigned raw = unsigned(part.size()) - 8;
                            const unsigned packed = bwt::encode_joint(data, raw, part.data() + 8,
                                                                      ranks.data() + start, *model);
                            if (packed == raw) std::memcpy(part.data() + 8, data, raw);
                            put32(part.data(), packed);
                            put32(part.data() + 4, fbw::checksum(data, raw) ^ primary);
                            part.resize(8 + packed);
                        }
                        return true;
                    } catch (const std::bad_alloc &) { return false; }
                })) throw std::bad_alloc();
            for (const auto &part : parts) bw_frame.insert(bw_frame.end(), part.begin(), part.end());
            return;
        }
        for (unsigned start = 0; start < size; start += bwt::tile_size) {
            const byte *const data = transformed.data() + start;
            const unsigned raw = std::min(bwt::tile_size, size - start);
            const size_t header = bw_frame.size();
            bw_frame.resize(header + 8 + raw);
            auto *payload = bw_frame.data() + header + 8;
            unsigned packed = raw;
            if (raw > 14) {
                byte initial[256];
                ranks.resize(raw);
                const unsigned symbols = bwt::reverse_runs(data, raw, ranks.data(), initial);
                bwt::Model<Extreme> model;
                model.init();
                const unsigned rank_size = bwt::encode_field<true, false, Extreme>(data, raw, payload + 4, raw - 4,
                                                                          ranks.data(), model, initial, symbols);
                const unsigned available = raw - 4 - rank_size;
                if (available > 5) {
                    const unsigned run_size = bwt::encode_field<false, false, Extreme>(
                        data, raw, payload + 4 + rank_size, available, ranks.data(), model, initial, symbols);
                    if (run_size < available) {
                        packed = 4 + rank_size + run_size;
                        put32(payload, rank_size);
                    }
                }
            }
            if (packed == raw) std::memcpy(payload, data, raw);
            put32(bw_frame.data() + header, packed);
            put32(bw_frame.data() + header + 4, fbw::checksum(data, raw) ^ primary);
            bw_frame.resize(header + 8 + packed);
        }
    }

    static unsigned period(const byte *input, unsigned size) {
        if (size < 16) return 0;
        const auto prefix = load<uint64_t>(input);
        const unsigned limit = std::min(size / 2, fbw::max_period);
        // Limit whole-block tests when many starts share a common prefix.
        for (unsigned step = 1, attempts = 0; step <= limit && attempts < 8; ++step) {
            if (load<uint64_t>(input + step) != prefix) continue;
            ++attempts;
            if (std::memcmp(input, input + step, size - step) == 0) return step;
        }
        return 0;
    }

    template<bool Extreme>
    fg_status fbw_member(const byte *input, unsigned size, byte *output, size_t capacity,
                         unsigned &written) {
        constexpr unsigned info_size = 12;
        constexpr unsigned period_info_size = 20;
        const unsigned step = period(input, size);
        const auto emit_period = [&] {
            if (period_info_size + step > capacity) return FG_NO_SPACE;
            put32(output, size);
            put32(output + 4, fbw::periodic_member);
            put32(output + 8, step);
            put32(output + 12, step);
            put32(output + 16, fbw::checksum(input, size));
            std::memcpy(output + period_info_size, input, step);
            written = period_info_size + step;
            return FG_OK;
        };
        const unsigned periodic = step ? period_info_size + step : ~0u;
        if (step && periodic < info_size + size && (!Extreme || periodic <= 22))
            return emit_period();

        // Fast bypass for provably high-entropy incompressible blocks so CPU
        // Extreme does not spend seconds sorting and range-coding pure noise.
        if constexpr (Extreme) {
            if (size >= 8192 && extreme::likely_incompressible(input, size)) {
                if (info_size + size > capacity) return FG_NO_SPACE;
                put32(output, size);
                put32(output + 4, fbw::verbatim_member);
                put32(output + 8, fbw::checksum(input, size));
                std::memcpy(output + info_size, input, size);
                written = info_size + size;
                return FG_OK;
            }
        }

        const auto run_nested_lz = [&](unsigned &nested_size_out) -> fg_status {
            const size_t limit = fg_compress_bound(size);
            nested.resize(limit);
            std::memcpy(nested.data(), magic, sizeof(magic));
            const unsigned n_members = 1u + (size - 1u) / member_size;
            const unsigned lz_workers = std::min({n_members, std::max(1u, fg::available_threads()), max_workers});
            if (lz_workers > 1u && n_members >= 2u) {
                std::vector<std::vector<byte>> chunks_out(n_members);
                std::atomic<unsigned> cursor{0u};
                std::array<fg_status, max_workers> st_arr{};
                const auto worker = [&](unsigned wid) {
                    try {
                        auto local = std::make_unique<Workspace>();
                        for (;;) {
                            const unsigned idx = cursor.fetch_add(1u, std::memory_order_relaxed);
                            if (idx >= n_members) return;
                            const unsigned start = idx * member_size;
                            const unsigned raw_m = std::min(size - start, member_size);
                            const size_t cap_m = fg_compress_bound(raw_m);
                            chunks_out[idx].resize(cap_m);
                            unsigned used = 0;
                            const auto st = local->fulg(input + start, raw_m, chunks_out[idx].data(),
                                                        cap_m, used, FG_HIGH);
                            if (st != FG_OK) { st_arr[wid] = st; return; }
                            chunks_out[idx].resize(used);
                        }
                    } catch (const std::bad_alloc &) {
                        st_arr[wid] = FG_NO_MEMORY;
                    }
                };
                std::array<std::thread, max_workers - 1> threads;
                unsigned started = 1u;
                try {
                    for (; started < lz_workers; ++started)
                        threads[started - 1u] = std::thread(worker, started);
                } catch (...) {}
                worker(0u);
                for (unsigned i = 1u; i < started; ++i) threads[i - 1u].join();
                for (unsigned i = 0u; i < started; ++i)
                    if (st_arr[i] != FG_OK) return st_arr[i];
                unsigned payload = 0;
                for (unsigned i = 0u; i < n_members; ++i) {
                    if (chunks_out[i].size() > limit - sizeof(magic) - record - payload)
                        return FG_NO_SPACE;
                    std::memcpy(nested.data() + sizeof(magic) + payload,
                                chunks_out[i].data(), chunks_out[i].size());
                    payload += unsigned(chunks_out[i].size());
                }
                std::memcpy(nested.data() + sizeof(magic) + payload, end, record);
                nested_size_out = unsigned(sizeof(magic)) + payload + record;
                return FG_OK;
            }
            unsigned payload = 0;
            for (unsigned start = 0; start < size; start += member_size) {
                unsigned used = 0;
                const auto status = fulg(input + start, std::min(size - start, member_size),
                                         nested.data() + sizeof(magic) + payload,
                                         limit - sizeof(magic) - record - payload, used, FG_HIGH);
                if (status != FG_OK) return status;
                payload += used;
            }
            std::memcpy(nested.data() + sizeof(magic) + payload, end, record);
            nested_size_out = unsigned(sizeof(magic)) + payload + record;
            return FG_OK;
        };

        if constexpr (Extreme) {
            // Run BWT first; skip the nested LZ trial when BWT clearly dominates
            // on sparse printable input (same criterion as CUDA Extreme).
            if (size >= 16) {
                bwt_tiles<true>(input, size);
                bool skip_lz = false;
                if (size >= 65536u && bw_frame.size() < size / 2u) {
                    unsigned changes = 0u, printable = 0u;
                    const unsigned step_s = std::max(1u, (size - 1u) / 4096u);
                    for (unsigned k = 0u; k < 4096u; ++k) {
                        const unsigned idx = 1u + (k * step_s) % (size - 1u);
                        changes += transformed[idx] != transformed[idx - 1u];
                        printable += transformed[idx] >= 32u && transformed[idx] < 127u;
                    }
                    skip_lz = (changes < 1024u && printable > 3584u);
                }
                unsigned nested_size = size + 1u;
                if (!skip_lz) {
                    const auto st = run_nested_lz(nested_size);
                    if (st != FG_OK) return st;
                }
                const unsigned smaller = std::min(size, nested_size);
                if (periodic <= std::min<size_t>(bw_frame.size(), info_size + smaller))
                    return emit_period();
                if (bw_frame.size() < info_size + smaller) {
                    if (bw_frame.size() > capacity) return FG_NO_SPACE;
                    std::memcpy(output, bw_frame.data(), bw_frame.size());
                    written = unsigned(bw_frame.size());
                    return FG_OK;
                }
                if (info_size + smaller > capacity) return FG_NO_SPACE;
                const bool stored = size <= nested_size;
                put32(output, size);
                put32(output + 4, stored ? fbw::verbatim_member : fbw::lz_member);
                put32(output + 8, stored ? fbw::checksum(input, size) : nested_size);
                std::memcpy(output + info_size, stored ? input : nested.data(), smaller);
                written = info_size + smaller;
                return FG_OK;
            }
        }

        unsigned nested_size = 0;
        const auto lz_status = run_nested_lz(nested_size);
        if (lz_status != FG_OK) return lz_status;
        const unsigned smaller = std::min(size, nested_size);
        // Below 22 bytes a BWT member with even one entropy-coded tile
        // cannot beat the alternatives.
        if (size >= 16 && info_size + smaller > 22) {
            bwt_tiles<Extreme>(input, size);
            if (periodic <= std::min<size_t>(bw_frame.size(), info_size + smaller))
                return emit_period();
            if (bw_frame.size() < info_size + smaller) {
                if (bw_frame.size() > capacity) return FG_NO_SPACE;
                std::memcpy(output, bw_frame.data(), bw_frame.size());
                written = unsigned(bw_frame.size());
                return FG_OK;
            }
        }
        if (info_size + smaller > capacity) return FG_NO_SPACE;
        const bool stored = size <= nested_size;
        put32(output, size);
        put32(output + 4, stored ? fbw::verbatim_member : fbw::lz_member);
        put32(output + 8, stored ? fbw::checksum(input, size) : nested_size);
        std::memcpy(output + info_size, stored ? input : nested.data(), smaller);
        written = info_size + smaller;
        return FG_OK;
    }
};

struct Chunk {
    unsigned raw, start, room, packed = 0;
    size_t offset;
};
}

struct CpuEncoder {
    fg_preset preset;
    std::array<std::unique_ptr<Workspace>, max_workers> workspace;
};

fg_status cpu_create(CpuEncoder **encoder, fg_preset preset) {
    *encoder = new (std::nothrow) CpuEncoder{preset, {}};
    return *encoder ? FG_OK : FG_NO_MEMORY;
}

void cpu_destroy(CpuEncoder *encoder) {
    delete encoder;
}

fg_status cpu_compress(CpuEncoder *encoder, const byte *src, unsigned size, byte *dst,
                       size_t capacity, unsigned *written, bool reset_history,
                       unsigned max_threads) {
    if (encoder->preset == FG_HIGH)
        return cpu_compress_v10(src, size, dst, capacity, written, reset_history, max_threads);
    *written = 0;
    if (!size) return FG_OK;
    const auto preset = encoder->preset;
    if (size > (is_fbw(preset) ? fbw_block_size : batch)) return FG_INVALID_ARGUMENT;
    if (!capacity) return FG_NO_SPACE;
    // Fast benefits from more parallel parsers. Preserve the wider
    // dictionary for LZ and the original FBW member boundaries.
    const unsigned block = preset == FG_EXTREME ? fbw_block_size : preset == FG_FAST ? member_size / 2 : member_size;
    const unsigned count = 1 + (size - 1) / block;
    // Each parallel member owns an independent slice. These slices are
    // compacted in input order after all workers have finished.
    static_assert(fbw_block_size >= 2 * batch);
    std::array<Chunk, fbw_block_size / member_size> chunks{};
    size_t needed = 0;
    for (unsigned i = 0; i < count; ++i) {
        auto &chunk = chunks[i];
        chunk.start = i * block;
        chunk.raw = std::min(block, size - chunk.start);
        constexpr unsigned tile = max_tile;
        chunk.room = chunk.raw + (preset == FG_EXTREME ? extreme::overhead :
                                  record * (1 + (chunk.raw - 1) / tile));
        chunk.offset = needed;
        needed += chunk.room;
    }
    const unsigned avail = std::max(1u, fg::available_threads());
    const unsigned concurrent = max_threads ? std::min(max_threads, avail) : avail;
    const unsigned workers = std::min({count, concurrent, preset == FG_EXTREME ? 1u : max_workers});
    std::vector<byte> staging;
    auto *out = dst;
    try {
        if (count > 1 && capacity < needed) {
            staging.resize(needed);
            out = staging.data();
        }
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    }
    std::array<fg_status, max_workers> results{};
    const auto work = [&](unsigned worker) {
        try {
            auto &slot = encoder->workspace[worker];
            if (!slot) slot.reset(new Workspace);
            for (unsigned i = worker; i < count; i += workers) {
                auto &chunk = chunks[i];
                const auto room = count > 1 ? chunk.room : std::min<size_t>(capacity, chunk.room);
                const auto status = preset == FG_EXTREME
                    ? extreme::member(src + chunk.start, chunk.raw, out + chunk.offset, room, chunk.packed,
                        [&](const byte *p, unsigned n, byte *target, size_t space, unsigned &used) {
                            return slot->fbw_member<true>(p, n, target, space, used);
                        })
                    : slot->fulg(src + chunk.start, chunk.raw, out + chunk.offset, room, chunk.packed, preset);
                if (status != FG_OK) {
                    results[worker] = status;
                    return;
                }
            }
        } catch (const std::bad_alloc &) {
            results[worker] = FG_NO_MEMORY;
        }
    };

    std::array<std::thread, max_workers - 1> threads;
    unsigned next = 1;
    try {
        for (; next < workers; ++next) threads[next - 1] = std::thread(work, next);
    } catch (const std::bad_alloc &) {
        // A worker's launch allocation can fail after other workers have started.
    } catch (const std::system_error &) {
        // Unstarted workers are processed by the caller.
    }
    work(0);
    for (unsigned i = next; i < workers; ++i) work(i);
    for (unsigned i = 1; i < next; ++i) threads[i - 1].join();
    for (unsigned i = 0; i < workers; ++i)
        if (results[i] != FG_OK) return results[i];

    size_t at = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto &chunk = chunks[i];
        if (chunk.packed > capacity - at) return FG_NO_SPACE;
        std::memmove(dst + at, out + chunk.offset, chunk.packed);
        at += chunk.packed;
    }
    *written = unsigned(at);
    return FG_OK;
}
}
