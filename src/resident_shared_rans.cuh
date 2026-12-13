namespace resident_rans {
// The ranked emitter writes a parallel sequence of 16-bit symbol/model pairs.
constexpr unsigned alphabet = 256;
constexpr unsigned entries = shared_rans_models * alphabet;
constexpr unsigned grouped_tiles = shared_rans_group_records;
constexpr unsigned histogram_parts = 4;
static_assert(grouped_tiles % histogram_parts == 0u);
constexpr unsigned shared_mode = 8u;
constexpr unsigned install_mode = 16u;
constexpr unsigned stripes = shared_rans_stripes;
constexpr unsigned stripe_header = shared_rans_stripe_header;

struct alignas(8) Tile {
    uint16_t stripe_bytes[stripes];
    __device__ unsigned stream_bytes() const {
        unsigned result = stripe_header;
        for (unsigned length : stripe_bytes) {
            if (!length) return 0;
            result += length;
        }
        return result;
    }
};

struct Group {
    uint2 codes[entries];
    byte header[shared_rans_max_tables];
    unsigned header_bytes;
};

struct Workspace {
    uint16_t *symbols;
    Tile *tiles;
    Group *groups;
    byte *streams;

    static size_t metadata_bytes(unsigned count) {
        const unsigned group_count = (count + grouped_tiles - 1u) / grouped_tiles;
        return size_t(count) * sizeof(Tile) + size_t(group_count) * sizeof(Group);
    }

    static Workspace from(unsigned *positions, unsigned *keys0, unsigned *keys1, unsigned count) {
        constexpr unsigned tile_bytes = max_tile * sizeof(unsigned);
        static_assert(tile_bytes >= sizeof(Tile) + sizeof(Group));
        static_assert((sizeof(Tile) % alignof(Group)) == 0);
        static_assert(stripes == sizeof(unsigned));
        static_assert(max_tile <= 0xffffu);
        static_assert(tile_bytes >= histogram_parts * entries * sizeof(unsigned));
        // After pricing, only the leading split descriptors are still live in
        // positions. After emission, keys0 holds metadata and keys1 holds the
        // four disjoint byte streams for each tile.
        // The local predecessor array also starts after the descriptors. Pricing
        // consumes it before the emitter writes the symbols.
        auto *const symbols = reinterpret_cast<uint16_t *>(reinterpret_cast<SplitInfo *>(positions) + count);
        auto *const tiles = reinterpret_cast<Tile *>(keys0);
        return {symbols, tiles, reinterpret_cast<Group *>(tiles + count), reinterpret_cast<byte *>(keys1)};
    }
};

__device__ unsigned symbol_count(const unsigned *lengths, unsigned size, unsigned tile) {
    const unsigned start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    const unsigned payload = lengths[tile] - record;
    return payload < raw ? payload : 0u;
}

__global__ void histogram_partials(unsigned size, unsigned count, const unsigned *lengths, Workspace work) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned symbol = threadIdx.x;
    constexpr unsigned tiles_per_part = grouped_tiles / histogram_parts;
    const unsigned first = blockIdx.x * tiles_per_part;
    const unsigned stop = min(first + tiles_per_part, count);
    __shared__ unsigned histogram[entries];

    for (unsigned index = symbol; index < entries; index += alphabet) histogram[index] = 0;
    __syncthreads();
    for (unsigned tile = first; tile < stop; ++tile) {
        const auto *const symbols = work.symbols + tile * max_tile;
        const unsigned total = symbol_count(lengths, size, tile);
        for (unsigned base = 0; base < total; base += alphabet) {
            const unsigned index = base + symbol;
            const unsigned active = __ballot_sync(0xffffffffu, index < total);
            if (index < total) {
                const unsigned code = symbols[index];
                const unsigned peers = __match_any_sync(active, code);
                if (lane == unsigned(__ffs(peers) - 1)) atomicAdd(histogram + code, __popc(peers));
            }
        }
    }
    __syncthreads();
    // The encoder reuses this buffer only after the table reduction finishes.
    auto *const partial = reinterpret_cast<unsigned *>(work.streams) + blockIdx.x * entries;
    for (unsigned index = symbol; index < entries; index += alphabet) partial[index] = histogram[index];
}

__global__ void normalize(Workspace work) {
    const unsigned lane = threadIdx.x & 31u;
    // Keep each model's normalization and prefix sums within a warp.
    static_assert(shared_rans_models <= alphabet / 32u);
    constexpr unsigned rows = alphabet / 32u;
    const unsigned model = threadIdx.x / 32u;
    if (model >= shared_rans_models) return;
    const unsigned model_base = model * alphabet;
    const auto *const partial = reinterpret_cast<const unsigned *>(work.streams) +
                                blockIdx.x * histogram_parts * entries + model_base;
    unsigned frequencies[rows];
    unsigned local_hits = 0, local_used = 0, local_peak = 0;
#pragma unroll
    for (unsigned row = 0; row < rows; ++row) {
        const unsigned value = row * 32u + lane;
        unsigned hits = 0;
#pragma unroll
        for (unsigned part = 0; part < histogram_parts; ++part)
            hits += partial[part * entries + value];
        frequencies[row] = hits;
        local_hits += hits;
        local_used += hits != 0u;
        local_peak = max(local_peak, hits * alphabet + 255u - value);
    }
    const unsigned total = model_sum(local_hits);
    const unsigned used = model_sum(local_used);
    const unsigned dominant = 255u - (model_max(local_peak) & 255u);
    unsigned local_frequency = 0;
#pragma unroll
    for (unsigned row = 0; row < rows; ++row) {
        const unsigned hits = frequencies[row];
        const unsigned frequency = hits ? 1u + hits * (ans12_scale - used) / total : 0u;
        frequencies[row] = frequency;
        local_frequency += frequency;
    }
    const unsigned sum = model_sum(local_frequency);
    unsigned before_row = 0;
#pragma unroll
    for (unsigned row = 0; row < rows; ++row) {
        const unsigned value = row * 32u + lane;
        const unsigned frequency = frequencies[row] + (total && value == dominant ? ans12_scale - sum : 0u);
        unsigned row_total;
        const unsigned start = before_row + warp_exclusive_sum(frequency, row_total);
        const unsigned reciprocal = frequency > 1 ? unsigned((1ull << 32) / frequency) : 0u;
        work.groups[blockIdx.x].codes[model_base + value] = make_uint2(frequency | (start << 16), reciprocal);
        before_row += row_total;
    }
}

__device__ __forceinline__ bool encode_symbol(uint2 code, unsigned &state,
                                               byte *&out, const byte *first) {
    const unsigned frequency = code.x & 0xffffu;
    if (!frequency) return false;
    const unsigned limit = (ans12_lower >> (ans12_bits - 8u)) * frequency;
    while (state >= limit) {
        if (out - first <= 4) return false;
        *--out = byte(state);
        state >>= 8;
    }
    unsigned quotient = frequency == 1u ? state : __umulhi(state, code.y);
    unsigned remainder = state - quotient * frequency;
    if (remainder >= frequency) {
        ++quotient;
        remainder -= frequency;
    }
    state = (quotient << ans12_bits) + remainder + (code.x >> 16);
    return true;
}

__global__ void encode(unsigned size, unsigned count, const unsigned *lengths, Workspace work) {
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned tile = thread / stripes;
    const unsigned stripe = thread % stripes;
    if (tile >= count) return;
    work.tiles[tile].stripe_bytes[stripe] = 0;
    const unsigned total = symbol_count(lengths, size, tile);
    if (!total) return;
    const unsigned start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    const uint2 *const table = work.groups[tile / grouped_tiles].codes;
    const uint16_t *const symbols = work.symbols + start;
    byte *const first = work.streams + start * stripes + raw * stripe;
    byte *const end = first + raw;
    byte *out = end;
    unsigned state = ans12_lower;
    unsigned remaining = (total + stripes - 1u - stripe) / stripes;
    constexpr unsigned lookahead = 4;
    while (remaining >= lookahead) {
        unsigned indices[lookahead];
        uint2 codes[lookahead];
        #pragma unroll
        for (unsigned i = 0; i < lookahead; ++i)
            indices[i] = symbols[stripes * (remaining - i - 1) + stripe];
        #pragma unroll
        for (unsigned i = 0; i < lookahead; ++i)
            codes[i] = table[indices[i]];
        #pragma unroll
        for (unsigned i = 0; i < lookahead; ++i)
            if (!encode_symbol(codes[i], state, out, first)) return;
        remaining -= lookahead;
    }
    while (remaining)
        if (!encode_symbol(table[symbols[stripes * --remaining + stripe]], state, out, first)) return;
    if (out - first < 4) return;
    out -= 4;
    put32(out, state);
    work.tiles[tile].stripe_bytes[stripe] = uint16_t(end - out);
}

__global__ void reserve(unsigned count, Workspace work, const unsigned *lengths, unsigned *reserved) {
    static_assert(grouped_tiles == 32u);
    const unsigned lane = threadIdx.x;
    const unsigned tile = blockIdx.x * grouped_tiles + lane;
    unsigned saving = 0;
    if (tile < count) {
        const unsigned stream = work.tiles[tile].stream_bytes();
        const unsigned tokens = lengths[tile] - record;
        if (stream && stream < tokens && tokens - stream >= (tokens + 3u) / 4u)
            saving = tokens - stream;
    }
    unsigned group_saving;
    warp_exclusive_sum(saving, group_saving);
    // Reserved tiles keep their token lengths through fallback. Their savings
    // alone cover any group header so final selection can always use them.
    const bool skip = saving && group_saving > shared_rans_max_tables;
    if (tile < count) reserved[tile] = skip;
}

__global__ void select(unsigned count, Workspace work, unsigned *lengths, byte *flags) {
    constexpr unsigned warp = 32u;
    constexpr unsigned active = 0xffffffffu;
    constexpr unsigned rows = alphabet / warp;
    static_assert(grouped_tiles == warp && alphabet % warp == 0u);
    static_assert(ans12_scale < (1u << 14));
    const unsigned lane = threadIdx.x;
    const unsigned lower_lanes = (1u << lane) - 1u;
    const unsigned tile = blockIdx.x * grouped_tiles + lane;
    unsigned stream = 0, saving = 0;
    if (tile < count) {
        stream = work.tiles[tile].stream_bytes();
        const unsigned legacy = lengths[tile] - record;
        if (stream && stream < legacy) saving = legacy - stream;
    }
    const unsigned selected = __ballot_sync(active, saving != 0);
    if (!selected) return;
    const unsigned group_saving = model_sum(saving);

    auto &group = work.groups[blockIdx.x];
    byte *out = group.header + shared_rans_group_header;
    unsigned present = 0, bitmaps = 0;
    for (unsigned model = 0; model < shared_rans_models; ++model) {
        const uint2 *const table = group.codes + model * alphabet;
        unsigned frequencies[rows], occupied[rows];
        unsigned used = 0;
        #pragma unroll
        for (unsigned row = 0; row < rows; ++row) {
            frequencies[row] = table[row * warp + lane].x & 0xffffu;
            occupied[row] = __ballot_sync(active, frequencies[row] != 0);
            used += __popc(occupied[row]);
        }
        if (!used) continue;
        present |= 1u << model;
        const bool bitmap = used > 31u;
        byte *const mask = out;
        if (bitmap) {
            bitmaps |= 1u << model;
            out += alphabet / 8u;
        } else {
            if (!lane) *out = byte(used - 1u);
            ++out;
        }
        // Prefix byte counts preserve the ascending symbol order of the wire format.
        const unsigned short_bytes = bitmap ? 1u : 2u;
        #pragma unroll
        for (unsigned row = 0; row < rows; ++row) {
            const unsigned frequency = frequencies[row];
            const unsigned long_values = __ballot_sync(active, frequency >= 128u);
            if (bitmap && !lane) put32(mask + row * 4u, occupied[row]);
            if (frequency) {
                const unsigned prefix = short_bytes * __popc(occupied[row] & lower_lanes) +
                                        __popc(long_values & lower_lanes);
                byte *value = out + prefix;
                if (!bitmap) *value++ = byte(row * warp + lane);
                putvar(value, frequency);
            }
            out += short_bytes * __popc(occupied[row]) + __popc(long_values);
        }
    }
    const unsigned header_bytes = unsigned(out - group.header);
    if (header_bytes >= group_saving) return;
    const unsigned begin = unsigned(__ffs(selected) - 1);
    if (!lane) {
        group.header[0] = byte(warp - unsigned(__clz(selected)) - begin);
        group.header[1] = byte(present);
        group.header[2] = byte(bitmaps);
        group.header_bytes = header_bytes;
    }
    if (saving) {
        flags[tile] = byte(shared_mode | (lane == begin ? install_mode : 0u));
        lengths[tile] = record + stream + (lane == begin ? header_bytes : 0u);
    }
}
} // namespace resident_rans
