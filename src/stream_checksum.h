#pragma once

#include "fulgur.h"

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>

namespace fg_checksum {

inline constexpr unsigned char header[] = {'F', 'G', 'I', 'C', 3, 0, 0, 0};
inline constexpr size_t magic_size = 4;
using Footer = XXH128_canonical_t;
inline constexpr size_t footer_size = sizeof(Footer::digest);

inline bool has_magic(const void *data, size_t size) {
    return size >= magic_size && std::memcmp(data, header, magic_size) == 0;
}

inline Footer canonical(XXH128_hash_t hash) {
    Footer footer;
    XXH128_canonicalFromHash(&footer, hash);
    return footer;
}

class Digest {
public:
    fg_status start() {
        state_.reset(XXH3_createState());
        if (!state_) return FG_NO_MEMORY;
        if (XXH3_128bits_reset(state_.get()) != XXH_OK) return FG_IO_ERROR;
        return add(header, sizeof header);
    }

    fg_status add(const void *data, size_t size) {
        return XXH3_128bits_update(state_.get(), data, size) == XXH_OK ? FG_OK : FG_IO_ERROR;
    }

    Footer finish() const { return canonical(XXH3_128bits_digest(state_.get())); }

private:
    std::unique_ptr<XXH3_state_t, decltype(&XXH3_freeState)> state_{nullptr, XXH3_freeState};
};

class Reader {
public:
    Reader(fg_read_fn read, fg_write_fn write, void *user)
        : read_(read), write_(write), user_(user) {}

    fg_status start() { return digest_.start(); }

    static fg_status read(void *user, void *data, size_t capacity, size_t *count) {
        return static_cast<Reader *>(user)->pull(data, capacity, *count);
    }

    static fg_status write(void *user, const void *data, size_t size) {
        auto &self = *static_cast<Reader *>(user);
        return self.write_(self.user_, data, size);
    }

    bool verified() const { return verified_; }

private:
    fg_status pull(void *data, size_t capacity, size_t &count) {
        count = 0;
        if (!capacity || verified_) return FG_OK;
        while (buffered_ < footer_size) {
            const size_t available = footer_size - buffered_;
            size_t got = 0;
            const auto status = read_(user_, tail_.data() + buffered_, available, &got);
            if (status != FG_OK) return status;
            if (got > available) return FG_IO_ERROR;
            if (!got) return FG_BAD_DATA;
            buffered_ += got;
        }

        // Place the retained prefix and new bytes contiguously. For normal
        // payload reads this is already the decoder's final input buffer.
        constexpr size_t direct_threshold = 2 * footer_size;
        std::array<unsigned char, direct_threshold - 1 + footer_size> short_read;
        const bool direct = capacity >= direct_threshold;
        auto *buffer = direct ? static_cast<unsigned char *>(data) : short_read.data();
        const size_t available = direct ? std::min(capacity - footer_size, chunk_size)
                                        : capacity;
        std::memcpy(buffer, tail_.data(), footer_size);
        size_t got = 0;
        const auto status = read_(user_, buffer + footer_size, available, &got);
        if (status != FG_OK) return status;
        if (got > available) return FG_IO_ERROR;
        if (!got) {
            const auto footer = digest_.finish();
            if (std::memcmp(tail_.data(), footer.digest, footer_size)) return FG_BAD_DATA;
            verified_ = true;
            return FG_OK;
        }
        const auto hashed = digest_.add(buffer, got);
        if (hashed != FG_OK) return hashed;
        std::memcpy(tail_.data(), buffer + got, footer_size);
        if (!direct) std::memcpy(data, buffer, got);
        count = got;
        return FG_OK;
    }

    static constexpr size_t chunk_size = 64 * 1024;
    fg_read_fn read_;
    fg_write_fn write_;
    void *user_;
    Digest digest_;
    std::array<unsigned char, footer_size> tail_;
    size_t buffered_ = 0;
    bool verified_ = false;
};

} // namespace fg_checksum
