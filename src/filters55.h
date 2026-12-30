#pragma once
#include "internal.h"
#include "bwt_inverse.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fg::extreme {
using Bytes = std::vector<byte>;
constexpr unsigned arm = 36, planes16 = 37, planes32 = 38, pcm = 39, striped = 43, delta = 44;
constexpr unsigned short_striped = 76;
constexpr unsigned pcm_dlms = 78; // 78 = 1-ch 16-bit LE 8-tap differential LMS + zigzag + byte-plane, 79 = 2-ch
constexpr unsigned stripe = 8 << 20, slots = 1 << 17;

inline unsigned context5(const byte *p) {
    unsigned h = p[-5];
    for (int i = -4; i < 0; ++i) h = h * 257 + p[i];
    return (h * 2654435761u) >> 15;
}

// All bit positions are independent, including the sign and exponent.
// BF16 and FP16 therefore use exactly the same permutation.
inline void permute(const byte *src, byte *dst, unsigned n, unsigned kind, bool inverse) {
    if (kind >= pcm_dlms && kind < pcm_dlms + 2u) {
        const unsigned channels = 1u << (kind - pcm_dlms);
        const unsigned samples = n / 2u;
        constexpr unsigned taps = 8u;
        int prev[2]{};
        int w[2][taps]{};
        int dh[2][taps]{};
        for (unsigned i = 0u; i < samples; ++i) {
            const unsigned ch = i & (channels - 1u);
            if ((i & ((1u << 17) - 1u)) < channels) {
                prev[ch] = 0;
                for (unsigned k = 0u; k < taps; ++k) { w[ch][k] = 0; dh[ch][k] = 0; }
            }
            std::int64_t acc = 0;
            for (unsigned k = 0u; k < taps; ++k) acc += std::int64_t(w[ch][k]) * dh[ch][k];
            int pred = prev[ch] + int(acc >> 10);
            if (pred > 32767) pred = 32767;
            else if (pred < -32768) pred = -32768;
            int s_i = 0, e16 = 0;
            if (inverse) {
                const unsigned zz = unsigned(src[i]) | (unsigned(src[samples + i]) << 8);
                e16 = int(std::int16_t((zz >> 1) ^ (0u - (zz & 1u))));
                s_i = int(std::int16_t(std::uint16_t(pred) + std::uint16_t(e16)));
                dst[2u * i] = byte(s_i);
                dst[2u * i + 1u] = byte(unsigned(s_i) >> 8);
            } else {
                s_i = int(std::int16_t(unsigned(src[2u * i]) | (unsigned(src[2u * i + 1u]) << 8)));
                e16 = int(std::int16_t(std::uint16_t(s_i) - std::uint16_t(pred)));
                const unsigned zz = unsigned(std::uint16_t((std::uint16_t(e16) << 1) ^ std::uint16_t(e16 >> 15)));
                dst[i] = byte(zz);
                dst[samples + i] = byte(zz >> 8);
            }
            const int sg = e16 > 0 ? 12 : (e16 < 0 ? -12 : 0);
            if (sg) {
                for (unsigned k = 0u; k < taps; ++k) {
                    if (dh[ch][k] > 0) w[ch][k] = std::min(4096, w[ch][k] + sg);
                    else if (dh[ch][k] < 0) w[ch][k] = std::max(-4096, w[ch][k] - sg);
                }
            }
            const int d_cur = s_i - prev[ch];
            for (unsigned k = taps - 1u; k > 0u; --k) dh[ch][k] = dh[ch][k - 1u];
            dh[ch][0] = d_cur;
            prev[ch] = s_i;
        }
        if (n & 1u) dst[n - 1u] = src[n - 1u];
    } else if (kind >= delta) {
        const unsigned step = kind - delta + 1;
        for (unsigned i = 0; i < n; ++i) {
            const byte prev = i < step ? 0 : (inverse ? dst : src)[i - step];
            dst[i] = byte(src[i] + (inverse ? prev : -prev));
        }
    } else if (kind == arm) {
        for (unsigned i = 0; i + 4 <= n; i += 4) {
            unsigned w = 0;
            for (unsigned j = 0; j < 4; ++j) w |= unsigned(src[i + j]) << (8 * j);
            if ((w & 0x7c000000u) == 0x14000000u)
                w = (w & 0xfc000000u) | ((w + (inverse ? 0u - i / 4 : i / 4)) & 0x03ffffffu);
            for (unsigned j = 0; j < 4; ++j) dst[i + j] = byte(w >> (8 * j));
        }
        std::memcpy(dst + n / 4 * 4, src + n / 4 * 4, n % 4);
    } else if (kind >= pcm) {
        unsigned channels = 1u << (kind - pcm);
        unsigned prev[8]{};
        for (unsigned i = 0; i < n / 2; ++i) {
            auto &last = prev[i & (channels - 1)];
            if (i % (1 << 17) < channels) last = 0;
            if (inverse) {
                last += src[i] + 256u * src[n / 2 + i];
                dst[2 * i] = byte(last);
                dst[2 * i + 1] = byte(last >> 8);
            } else {
                unsigned v = src[2 * i] + 256u * src[2 * i + 1], d = v - last;
                last = v;
                dst[i] = byte(d);
                dst[n / 2 + i] = byte(d >> 8);
            }
        }
        if (n & 1) dst[n - 1] = src[n - 1];
    } else {
        unsigned width = kind == planes16 ? 2 : 4;
        unsigned groups = n / (8 * width);
        for (unsigned lane = 0; lane < width; ++lane)
            for (unsigned i = 0; i < groups; ++i) {
                const unsigned a = i * 8 * width + lane, b = lane * 8 * groups + i;
                std::uint64_t bits = 0;
                for (unsigned j = 0; j < 8; ++j)
                    bits |= std::uint64_t(src[inverse ? b + j * groups : a + j * width]) << (8 * j);
                // Transpose an 8x8 bit matrix by exchanging 1-, 2- and 4-bit
                // fields across its diagonal. Explicit packing is endian independent.
                const auto exchange = [&](unsigned shift, std::uint64_t mask) {
                    const auto t = (bits ^ (bits >> shift)) & mask;
                    bits ^= t ^ (t << shift);
                };
                exchange(7, 0x00aa00aa00aa00aaULL);
                exchange(14, 0x0000cccc0000ccccULL);
                exchange(28, 0x00000000f0f0f0f0ULL);
                for (unsigned j = 0; j < 8; ++j)
                    dst[inverse ? a + j * width : b + j * groups] = byte(bits >> (8 * j));
            }
        unsigned tail = groups * 8 * width;
        std::memcpy(dst + tail, src + tail, n - tail);
    }
}

constexpr unsigned word_table = 77, single_codes = 48, two_byte_prefixes = 77;
constexpr unsigned word_limit = single_codes + two_byte_prefixes * 256;
constexpr unsigned plain_limit = 512u << 20, transform_limit = 640u << 20;
constexpr byte word_title = 253, word_upper = 254, word_escape = 255;

// Entries point into the verified transform. Keep only the length prefix
// and bytes on the wire, with no per-entry allocation or nested expansion.
// Codes 128..175 are single-byte words; 176..252 precede a 0..255 low byte;
// 253 title-cases the next dictionary word, 254 upper-cases it, and 255
// quotes one literal byte >= 128.
inline bool restore_words(const byte *src, unsigned size, byte *dst, unsigned n) {
    if (size < 2) return false;
    const byte *end = src + size;
    const unsigned count = src[0] | unsigned(src[1]) << 8;
    src += 2;
    if (!count || count > word_limit || count > (size - 2) / 3) return false;
    std::vector<const byte *> table(count);
    std::vector<byte> lengths(count);
    for (unsigned i = 0; i < count; ++i) {
        if (src == end || *src < 2 || *src > 32 || end - src <= *src) return false;
        table[i] = src;
        lengths[i] = *src;
        src += 1 + *src;
    }
    const auto restore_range = [&](const byte *p, const byte *pend, byte *out, unsigned out_n) -> bool {
        while (p < pend) {
            if (!out_n) return false;
            unsigned c = *p++;
            if (c < 128 || c == word_escape) {
                if (c == word_escape && (p == pend || *p < 128)) return false;
                *out++ = c == word_escape ? *p++ : byte(c);
                --out_n;
                continue;
            }
            unsigned mod = 0;
            if (c == word_title || c == word_upper) {
                mod = c;
                if (p == pend) return false;
                c = *p++;
                if (c < 128 || c >= word_title) return false;
            }
            unsigned id = c - 128;
            if (id >= single_codes) {
                if (p == pend) return false;
                id = single_codes + (id - single_codes) * 256 + *p++;
            }
            if (id >= count) return false;
            const byte *entry = table[id];
            const unsigned len = *entry++;
            if (len > out_n) return false;
            if (!mod) {
                if (out_n >= 32u && size_t(end - entry) >= 32u) {
                    if (len <= 8u) std::memcpy(out, entry, 8);
                    else if (len <= 16u) std::memcpy(out, entry, 16);
                    else std::memcpy(out, entry, 32);
                } else {
                    std::memcpy(out, entry, len);
                }
            } else if (mod == word_title) {
                if (entry[0] < 'a' || entry[0] > 'z') return false;
                if (out_n >= 32u && size_t(end - entry) >= 32u) {
                    if (len <= 8u) std::memcpy(out, entry, 8);
                    else if (len <= 16u) std::memcpy(out, entry, 16);
                    else std::memcpy(out, entry, 32);
                    out[0] = byte(entry[0] - 32);
                } else {
                    out[0] = byte(entry[0] - 32);
                    std::memcpy(out + 1, entry + 1, len - 1);
                }
            } else {
                for (unsigned t = 0; t < len; ++t) {
                    const byte v = entry[t];
                    out[t] = (v >= 'a' && v <= 'z') ? byte(v - 32) : v;
                }
            }
            out += len;
            out_n -= len;
        }
        return out_n == 0;
    };

    const size_t body_len = size_t(end - src);
    const unsigned threads = std::clamp(available_threads(), 1u, 32u);
    if (body_len < (2u << 20) || threads <= 1u)
        return restore_range(src, end, dst, n);

    // Every byte < 128 in a valid word_table stream ends its token (either a
    // standalone literal or the low byte of a 2-byte word code; no multi-byte
    // prefix is < 128). Snapping split points immediately after any byte < 128
    // guarantees exact token boundaries even for arbitrary/corrupt inputs.
    const unsigned target = std::min<unsigned>(threads, unsigned(body_len / (512u << 10)));
    std::array<const byte *, 33> splits{};
    unsigned parts = 0;
    splits[parts++] = src;
    for (unsigned k = 1; k < target; ++k) {
        const byte *p = src + (body_len * k) / target;
        if (p <= splits[parts - 1]) p = splits[parts - 1] + 1;
        while (p < end && p[-1] >= 128) ++p;
        if (p < end) splits[parts++] = p;
    }
    splits[parts] = end;
    if (parts <= 1) return restore_range(src, end, dst, n);

    std::array<uint64_t, 32> out_lens{};
    const bool scanned = bwt::parallel_ranges<32>(parts, parts, [&](unsigned first, unsigned last) {
        for (unsigned k = first; k < last; ++k) {
            const byte *p = splits[k], *pend = splits[k + 1];
            uint64_t len = 0;
            while (p < pend) {
                unsigned c = *p++;
                if (c < 128) { ++len; continue; }
                if (c == word_escape) {
                    if (p == pend || *p < 128) return false;
                    ++p;
                    ++len;
                    continue;
                }
                unsigned mod = 0;
                if (c == word_title || c == word_upper) {
                    mod = c;
                    if (p == pend) return false;
                    c = *p++;
                    if (c < 128 || c >= word_title) return false;
                }
                unsigned id = c - 128;
                if (id >= single_codes) {
                    if (p == pend) return false;
                    id = single_codes + (id - single_codes) * 256 + *p++;
                }
                if (id >= count) return false;
                if (mod == word_title) {
                    const byte ch0 = table[id][1];
                    if (ch0 < 'a' || ch0 > 'z') return false;
                }
                len += lengths[id];
            }
            out_lens[k] = len;
        }
        return true;
    });
    if (!scanned) return false;

    std::array<uint64_t, 33> dst_off{};
    for (unsigned k = 0; k < parts; ++k) dst_off[k + 1] = dst_off[k] + out_lens[k];
    if (dst_off[parts] != n) return false;

    return bwt::parallel_ranges<32>(parts, parts, [&](unsigned first, unsigned last) {
        for (unsigned k = first; k < last; ++k) {
            if (!restore_range(splits[k], splits[k + 1], dst + dst_off[k], unsigned(out_lens[k])))
                return false;
        }
        return true;
    });
}

// Encoder helpers
// Learn case-folded alphabetic words (leaving spaces separate so BWT
// preserves word-boundary contexts). Rank tier-1 (1-byte) and tier-2 (2-byte)
// words by estimated net byte savings, then order each tier by reversed
// spelling so morphologically related suffixes cluster in BWT.
inline bool encode_words(const byte *src, unsigned n, Bytes &data,
                         Bytes *sample_raw = nullptr, Bytes *sample_enc = nullptr) {
    using Word = std::string_view;
    constexpr unsigned stripes = 64, sample_bytes = 256u << 10;
    const auto is_upper = [](byte c) { return c >= 'A' && c <= 'Z'; };
    const auto is_alpha = [](byte c) { return (c | 32) >= 'a' && (c | 32) <= 'z'; };

    unsigned bounds[stripes + 1];
    bounds[0] = 0;
    bounds[stripes] = n;
    for (unsigned k = 1; k < stripes; ++k) {
        unsigned p = unsigned(uint64_t(n) * k / stripes);
        while (p < n && is_alpha(src[p])) ++p;
        bounds[k] = p;
    }

    std::array<std::unordered_map<std::string, unsigned>, stripes> local_counts;
    if (!bwt::parallel_ranges<32>(stripes, available_threads(), [&](unsigned first, unsigned last) {
            try {
                std::string tmp;
                tmp.reserve(36);
                for (unsigned k = first; k < last; ++k) {
                    auto &mp = local_counts[k];
                    const unsigned st = bounds[k];
                    const unsigned en = std::min(bounds[k + 1], st + sample_bytes);
                    for (unsigned i = st; i < en;) {
                        if (!is_alpha(src[i])) { ++i; continue; }
                        const unsigned j = i;
                        while (i < en && is_alpha(src[i])) ++i;
                        const unsigned wl = i - j;
                        if (wl < 2 || wl > 32) continue;
                        const bool fu = is_upper(src[j]);
                        bool au = fu && wl >= 2, rl = true;
                        for (unsigned t = 1; t < wl; ++t) {
                            if (is_upper(src[j + t])) rl = false;
                            else au = false;
                        }
                        tmp.clear();
                        if ((fu && rl) || au) {
                            for (unsigned t = 0; t < wl; ++t) tmp.push_back(char(src[j + t] | 32));
                        } else {
                            tmp.assign(reinterpret_cast<const char *>(src + j), wl);
                        }
                        ++mp[tmp];
                    }
                }
                return true;
            } catch (const std::bad_alloc &) {
                return false;
            }
        })) throw std::bad_alloc();

    std::unordered_map<std::string, unsigned> merged;
    uint64_t sampled = 0;
    for (unsigned k = 0; k < stripes; ++k) {
        sampled += std::min<unsigned>(bounds[k + 1] - bounds[k], sample_bytes);
        for (const auto &item : local_counts[k]) merged[item.first] += item.second;
        local_counts[k].clear();
    }
    if (merged.empty() || !sampled) return false;
    const double scale = double(n) / double(sampled);

    std::vector<std::pair<uint64_t, std::string>> tier1, tier2;
    for (const auto &item : merged) {
        if (item.second < 2) continue;
        const uint64_t est = uint64_t(item.second * scale);
        const size_t wl = item.first.size();
        // Marginal gain of a 1-byte tier1 slot over a 2-byte tier2 slot (or
        // 2-byte literal for wl==2) is 1 byte per occurrence (pure frequency).
        if (wl >= 2 && est > wl + 4)
            tier1.emplace_back(est, item.first);
    }
    const size_t k1 = std::min<size_t>(tier1.size(), single_codes);
    std::partial_sort(tier1.begin(), tier1.begin() + k1, tier1.end(),
                      [](const auto &a, const auto &b) {
                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });
    std::vector<std::string> words;
    words.reserve(word_limit);
    std::unordered_map<Word, unsigned> chosen1;
    chosen1.reserve(k1 * 2 + 16);
    for (size_t i = 0; i < k1; ++i) {
        words.push_back(std::move(tier1[i].second));
        chosen1.emplace(Word(words.back()), unsigned(i));
    }
    for (const auto &item : merged) {
        if (item.second < 2 || item.first.size() < 3 || chosen1.count(Word(item.first))) continue;
        const uint64_t est = uint64_t(item.second * scale);
        const size_t wl = item.first.size();
        if (est * (wl - 2) > (wl + 8) * 2)
            tier2.emplace_back(est * (wl - 2), item.first);
    }
    const size_t k2 = std::min<size_t>(tier2.size(), word_limit - single_codes);
    std::partial_sort(tier2.begin(), tier2.begin() + k2, tier2.end(),
                      [](const auto &a, const auto &b) {
                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });
    for (size_t i = 0; i < k2; ++i) words.push_back(std::move(tier2[i].second));
    if (words.empty()) return false;

    const auto rev_cmp = [](const std::string &a, const std::string &b) {
        size_t ia = a.size(), ib = b.size();
        while (ia && ib)
            if (a[--ia] != b[--ib]) return a[ia] < b[ib];
        return a.size() < b.size();
    };
    const size_t keep = words.size();
    const size_t cut1 = std::min<size_t>(keep, single_codes);
    std::sort(words.begin(), words.begin() + cut1, rev_cmp);
    std::sort(words.begin() + cut1, words.end(), rev_cmp);

    constexpr unsigned dict_slots = 65536u;
    constexpr unsigned dict_mask = dict_slots - 1u;
    struct DictSlot {
        uint64_t hash = 0;
        unsigned id = ~0u;
    };
    const auto hash_word = [](const char *p, size_t len) noexcept -> uint64_t {
        uint64_t h = 0xcbf29ce484222325ULL ^ (uint64_t(len) * 0x9e3779b97f4a7c15ULL);
        for (size_t i = 0; i < len; ++i) {
            h ^= uint8_t(p[i]);
            h *= 0x100000001b3ULL;
        }
        return h ? h : 1ULL;
    };
    std::vector<DictSlot> dict_table(dict_slots);
    data = {byte(keep), byte(keep >> 8)};
    for (unsigned id = 0; id < keep; ++id) {
        const auto &w = words[id];
        const uint64_t h = hash_word(w.data(), w.size());
        unsigned slot = unsigned(h ^ (h >> 32)) & dict_mask;
        while (dict_table[slot].id != ~0u) slot = (slot + 1u) & dict_mask;
        dict_table[slot] = {h, id};
        data.push_back(byte(w.size()));
        data.insert(data.end(), w.begin(), w.end());
    }

    std::array<Bytes, stripes> parts;
    std::array<unsigned, 5> probe_raw_len{};
    std::array<unsigned, 5> probe_enc_len{};
    constexpr unsigned probe_stripes[5] = {6u, 19u, 32u, 45u, 58u};
    if (!bwt::parallel_ranges<32>(stripes, available_threads(), [&](unsigned first, unsigned last) {
            try {
                char lowbuf[36];
                for (unsigned k = first; k < last; ++k) {
                    auto &part = parts[k];
                    const unsigned st = bounds[k], en = bounds[k + 1];
                    int probe_idx = -1;
                    if (sample_raw && sample_enc) {
                        for (int pi = 0; pi < 5; ++pi)
                            if (probe_stripes[pi] == k) probe_idx = pi;
                    }
                    const unsigned probe_stop = (probe_idx >= 0) ? std::min(en, st + 32768u) : 0u;
                    bool probe_done = (probe_idx < 0);
                    part.reserve((en - st) * 3 / 4);
                    const auto emit_lit = [&](byte c) {
                        if (c >= 128) part.push_back(word_escape);
                        part.push_back(c);
                    };
                    for (unsigned i = st; i < en;) {
                        if (!probe_done && i >= probe_stop) {
                            probe_raw_len[probe_idx] = i - st;
                            probe_enc_len[probe_idx] = unsigned(part.size());
                            probe_done = true;
                        }
                        if (!is_alpha(src[i])) { emit_lit(src[i++]); continue; }
                        const unsigned j = i;
                        while (i < en && is_alpha(src[i])) ++i;
                        const unsigned wl = i - j;
                        if (wl >= 2 && wl <= 32) {
                            const bool fu = is_upper(src[j]);
                            bool au = fu && wl >= 2, rl = true;
                            for (unsigned t = 1; t < wl; ++t) {
                                if (is_upper(src[j + t])) rl = false;
                                else au = false;
                            }
                            unsigned mod = 0;
                            const char *kp = nullptr;
                            if (au) {
                                mod = word_upper;
                                for (unsigned t = 0; t < wl; ++t) lowbuf[t] = char(src[j + t] | 32);
                                kp = lowbuf;
                            } else if (fu && rl) {
                                mod = word_title;
                                lowbuf[0] = char(src[j] | 32);
                                std::memcpy(lowbuf + 1, src + j + 1, wl - 1);
                                kp = lowbuf;
                            } else {
                                kp = reinterpret_cast<const char *>(src + j);
                            }
                            const uint64_t h = hash_word(kp, wl);
                            unsigned slot = unsigned(h ^ (h >> 32)) & dict_mask;
                            unsigned found_id = ~0u;
                            for (;;) {
                                const auto &e = dict_table[slot];
                                if (e.id == ~0u) break;
                                if (e.hash == h && words[e.id].size() == wl &&
                                    std::memcmp(words[e.id].data(), kp, wl) == 0) {
                                    found_id = e.id;
                                    break;
                                }
                                slot = (slot + 1u) & dict_mask;
                            }
                            if (found_id != ~0u) {
                                if (mod) part.push_back(byte(mod));
                                if (found_id < single_codes) {
                                    part.push_back(byte(128 + found_id));
                                } else {
                                    const unsigned suffix = found_id - single_codes;
                                    part.push_back(byte(128 + single_codes + (suffix >> 8)));
                                    part.push_back(byte(suffix));
                                }
                                continue;
                            }
                        }
                        for (unsigned t = j; t < i; ++t) emit_lit(src[t]);
                    }
                    if (!probe_done) {
                        probe_raw_len[probe_idx] = en - st;
                        probe_enc_len[probe_idx] = unsigned(part.size());
                    }
                }
                return true;
            } catch (const std::bad_alloc &) {
                return false;
            }
        })) throw std::bad_alloc();
    size_t total = data.size();
    for (const auto &part : parts) total += part.size();
    if (total > transform_limit || total > uint64_t(n) * 4 / 5) return false;
    if (sample_raw && sample_enc) {
        sample_raw->clear();
        sample_enc->clear();
        for (int pi = 0; pi < 5; ++pi) {
            const unsigned k = probe_stripes[pi];
            if (probe_raw_len[pi] && probe_enc_len[pi]) {
                sample_raw->insert(sample_raw->end(), src + bounds[k], src + bounds[k] + probe_raw_len[pi]);
                sample_enc->insert(sample_enc->end(), parts[k].begin(), parts[k].begin() + probe_enc_len[pi]);
            }
        }
    }
    data.reserve(total);
    for (const auto &part : parts) data.insert(data.end(), part.begin(), part.end());
    return true;
}

// Internal result. No filter ID is written until a whole member fits.
constexpr unsigned split_member = ~0u;

inline void pack_lzp_window(const byte *p, unsigned size, byte esc, Bytes &out, unsigned min_length) {
    out.clear();
    out.reserve(size);
    std::vector<unsigned> table(slots);
    for (unsigned i = 0; i < size;) {
        unsigned len = 0;
        if (i >= 5) {
            unsigned j = table[context5(p + i)];
            if (j && size - i >= min_length && !std::memcmp(p + i, p + j, min_length)) {
                len = min_length;
                const unsigned max_len = std::min(65535u, size - i);
                while (len < max_len && p[i + len] == p[j + len]) ++len;
            }
        }
        out.push_back(len ? esc : p[i]);
        if (len || p[i] == esc) {
            out.push_back(byte(len));
            out.push_back(byte(len >> 8));
        }
        unsigned stop = i + (len ? len : 1);
        do {
            if (i >= 5) table[context5(p + i)] = i;
        } while (++i < stop);
    }
}

inline unsigned run_predict_stripes(const byte *src, unsigned n, byte esc, Bytes &data, bool dense) {
    if (n > plain_limit) return split_member;
    const unsigned count = 1 + (n - 1) / stripe;
    std::vector<Bytes> parts(count);
    const unsigned min_length = dense ? 16u : 32u;
    if (!bwt::parallel_ranges<32>(count, available_threads(), [&](unsigned first, unsigned last) {
            try {
                for (unsigned i = first; i < last; ++i)
                    pack_lzp_window(src + i * stripe, std::min(n - i * stripe, stripe), esc,
                                    parts[i], min_length);
                return true;
            } catch (const std::bad_alloc &) {
                return false;
            }
        }))
        throw std::bad_alloc();
    size_t total = 1;
    for (const auto &part : parts) total += part.size();
    if (total >= n) return 0;
    data.reserve(total);
    data.assign(1, esc);
    for (auto &part : parts) data.insert(data.end(), part.begin(), part.end());
    return dense ? short_striped : striped;
}
}
