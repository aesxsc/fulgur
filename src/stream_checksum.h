#pragma once

#include "fulgur.h"

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <new>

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

    fg_status start() {
        const auto status = digest_.start();
        if (status != FG_OK) return status;
        buf_.reset(new (std::nothrow) unsigned char[buf_cap]);
        if (!buf_) return FG_NO_MEMORY;
        pos_ = avail_ = end_ = 0;
        verified_ = false;
        return FG_OK;
    }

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
        if (pos_ < avail_) {
            const size_t take = std::min(capacity, avail_ - pos_);
            std::memcpy(data, buf_.get() + pos_, take);
            pos_ += take;
            count = take;
            return FG_OK;
        }
        const size_t rem = end_ - avail_;
        if (rem && avail_) std::memmove(buf_.get(), buf_.get() + avail_, rem);
        pos_ = 0;
        avail_ = 0;
        end_ = rem;
        // Direct zero-copy path for large payload reads once the 16-byte tail is primed,
        // avoiding a second memcpy of compressed stream bytes on the main decode thread.
        constexpr size_t direct_min = 32 * 1024;
        if (rem == footer_size && capacity >= direct_min + footer_size) {
            auto *out = static_cast<unsigned char *>(data);
            std::memcpy(out, buf_.get(), footer_size);
            const size_t want = std::min(capacity - footer_size, chunk_size);
            size_t got = 0;
            const auto status = read_(user_, out + footer_size, want, &got);
            if (status != FG_OK) return status;
            if (got > want) return FG_IO_ERROR;
            if (!got) {
                const auto footer = digest_.finish();
                if (std::memcmp(out, footer.digest, footer_size)) return FG_BAD_DATA;
                verified_ = true;
                return FG_OK;
            }
            const auto hashed = digest_.add(out, got);
            if (hashed != FG_OK) return hashed;
            std::memcpy(buf_.get(), out + got, footer_size);
            count = got;
            return FG_OK;
        }
        while (end_ <= footer_size) {
            const size_t space = buf_cap - end_;
            size_t got = 0;
            const auto status = read_(user_, buf_.get() + end_, space, &got);
            if (status != FG_OK) return status;
            if (got > space) return FG_IO_ERROR;
            if (!got) {
                if (end_ < footer_size) return FG_BAD_DATA;
                const auto footer = digest_.finish();
                if (std::memcmp(buf_.get(), footer.digest, footer_size)) return FG_BAD_DATA;
                verified_ = true;
                return FG_OK;
            }
            end_ += got;
        }
        avail_ = end_ - footer_size;
        const auto hashed = digest_.add(buf_.get(), avail_);
        if (hashed != FG_OK) return hashed;
        const size_t take = std::min(capacity, avail_);
        std::memcpy(data, buf_.get(), take);
        pos_ = take;
        count = take;
        return FG_OK;
    }

    // Stay strictly below glibc's default 128 KiB mmap threshold so cold calls
    // avoid mmap/munmap TLB shootdowns while keeping hashed bytes hot in L2.
    static constexpr size_t chunk_size = 120 * 1024;
    static constexpr size_t buf_cap = chunk_size + footer_size;
    fg_read_fn read_;
    fg_write_fn write_;
    void *user_;
    Digest digest_;
    std::unique_ptr<unsigned char[]> buf_;
    size_t pos_ = 0;
    size_t avail_ = 0;
    size_t end_ = 0;
    bool verified_ = false;
};

} // namespace fg_checksum
