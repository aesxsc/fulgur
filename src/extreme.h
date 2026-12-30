#pragma once

#include "adler32.h"
#include "filters55.h"
#include "bwt_inverse.h"
#include "extreme_sort.h"
#include "joint.h"
#include "parallelism.h"
#include "v16_format.h"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <vector>
#include <memory>

namespace fg::extreme {
// FBW v56 member: original length, Adler32, filter, transformed length,
// then the FBW record starting at its primary index or special tag.
// Active filters: 0 (identity), 2..32 (byte-plane gather), 33 (4 KiB x86 BCJ),
// 36 (ARM), 37 (planes16), 38 (planes32), 39..42 (PCM), 43 (striped LZP),
// 44..75 (delta 1..32), 76 (short striped LZP), 77 (word table).
constexpr unsigned bcj = 33;
constexpr unsigned overhead = 24;

inline bool valid(unsigned n, unsigned filter, unsigned size) {
    if (filter == word_table)
        return size >= 6 && size < n && size <= transform_limit && n <= 32ull * (size - 5);
    if (n > plain_limit) return false;
    if (filter == striped || filter == short_striped) return size >= 10 && size < n;
    if (filter >= pcm_dlms && filter < pcm_dlms + 2u) return size == n;
    if (filter >= delta && filter < delta + 32) return size == n && n > filter - delta + 1;
    if (filter >= arm && filter < pcm + 4) return size == n;
    return size == n && (filter == 0 || filter == bcj || (filter >= 2 && filter <= 32 && filter <= n));
}

// Striped order-5 LZP predictor. Includes positions inside matches; escape byte is explicit.
// A zero length quotes a literal escape byte.
inline bool restore_predictions(const byte *src, unsigned size, byte *dst, unsigned n, unsigned *table,
                                unsigned marker, unsigned min_length) {
    constexpr unsigned order = 5;
    const byte *end = src + size;
    for (unsigned base = 0; base < n; base += stripe) {
        std::fill_n(table, slots, 0u);
        const unsigned count = std::min(stripe, n - base);
        auto *p = dst + base;
        for (unsigned i = 0; i < count;) {
            if (src == end) return false;
            const byte value = *src++;
            unsigned length = 0;
            if (value == marker) {
                if (end - src < 2) return false;
                length = src[0] | unsigned(src[1]) << 8;
                src += 2;
            }
            if (length && (i < order || length < min_length || length > 65535u || length > count - i))
                return false;
            unsigned j = 0;
            if (i >= order) j = table[context5(p + i)];
            if (length && !j) return false;
            const unsigned stop = i + (length ? length : 1);
            do {
                if (i >= order) table[context5(p + i)] = i;
                p[i++] = length ? p[j++] : value;
            } while (i < stop);
        }
    }
    return src == end;
}

// Predictor state resets at stripe boundaries. Locate those implicit boundaries without
// reconstructing any bytes. Skip literal runs, including a final all-literal
// tail, and consume the two length bytes only after a complete escape.
inline bool restore_chunks(const byte *src, unsigned size, byte *dst, unsigned n,
                           unsigned min_length = 32u) {
    constexpr unsigned limit = 32;
    if (!size) return false;
    const unsigned marker = *src++;
    --size;
    const unsigned chunks = 1 + (n - 1) / stripe;
    const unsigned workers = n < 4 * stripe ? 1u :
        std::clamp(available_threads(), 1u, std::min(chunks, limit));
    // Allocate on the calling thread so allocation failures retain FG_NO_MEMORY.
    std::unique_ptr<unsigned[]> tables(new unsigned[slots * workers]);
    if (workers == 1) return restore_predictions(src, size, dst, n, tables.get(), marker, min_length);
    std::array<unsigned, limit + 1> offsets{};
    unsigned cursor = 0;
    const auto boundary = [=](unsigned i) { return std::min(n, (i * chunks / workers) * stripe); };
    for (unsigned c = 0; c + 1 < workers; ++c) {
        unsigned left = boundary(c + 1) - boundary(c);
        while (left) {
            const unsigned span = std::min(size - cursor, left);
            if (!span) return false;
            const byte *start = src + cursor;
            const auto *hit = static_cast<const byte *>(std::memchr(start, marker, span));
            if (!hit) {
                cursor += span;
                left -= span;
                continue;
            }
            left -= unsigned(hit - start);
            cursor += unsigned(hit - start);
            if (size - cursor < 3) return false;
            const unsigned length = hit[1] | unsigned(hit[2]) << 8;
            if (length > left) return false;
            left -= length ? length : 1;
            cursor += 3;
        }
        offsets[c + 1] = cursor;
    }
    offsets[workers] = size;
    return bwt::parallel_ranges<limit>(workers, workers, [&](unsigned first, unsigned last) {
        return restore_predictions(src + offsets[first], offsets[last] - offsets[first],
                                   dst + boundary(first), boundary(last) - boundary(first),
                                   tables.get() + slots * first, marker, min_length);
    });
}

inline bool restore(const byte *src, unsigned size, byte *dst, unsigned n, unsigned filter) {
    if (filter == word_table) return restore_words(src, size, dst, n);
    if (filter == short_striped) return restore_chunks(src, size, dst, n, 16);
    if (filter == striped) return restore_chunks(src, size, dst, n, 32);
    if (filter >= arm) {
        permute(src, dst, n, filter, true);
        return true;
    }
    if (filter == bcj) {
        std::memcpy(dst, src, n);
        v16::bcj_x86_range(dst, n, 0, false);
        return true;
    }
    for (unsigned lane = 0; lane < filter; ++lane)
        for (unsigned i = lane; i < n; i += filter) dst[i] = *src++;
    return true;
}

// Estimate the entropy reduction from conditioning the next byte on
// column number, and evaluate finalist transforms directly with SA-IS BWT +
// production Joint range coding on stratified contiguous windows.
inline void gather_byte_planes(const byte *src, byte *dst, unsigned n, unsigned stride) {
    if (stride <= 1u || n < stride) {
        std::memcpy(dst, src, n);
        return;
    }
    const auto worker = [&](unsigned first, unsigned last) {
        for (unsigned lane = first; lane < last; ++lane) {
            const unsigned full = n / stride;
            const unsigned rem = n % stride;
            const size_t out_off = size_t(lane) * full + std::min(lane, rem);
            byte *out = dst + out_off;
            for (unsigned i = lane; i < n; i += stride) *out++ = src[i];
        }
        return true;
    };
    if (n >= (4u << 20))
        bwt::parallel_ranges<32>(stride, std::min(stride, available_threads()), worker);
    else
        worker(0u, stride);
}

// Measure exact production BWT + bwt::encode_joint compressed bytes on a sample.
inline unsigned probe_bwt_joint_bytes(const byte *src, unsigned n) {
    if (n < 16u) return n;
    const auto sa = suffixes(src, n, 256u);
    std::vector<byte> bwt_out(n), ranks(n), packed(n);
    unsigned out_i = 0;
    for (unsigned r = 0; r <= n; ++r) {
        const unsigned pos = sa[r];
        if (pos == 0u) continue;
        bwt_out[out_i++] = src[pos - 1u];
    }
    auto joint = std::make_unique<bwt::Joint>();
    return bwt::encode_joint(bwt_out.data(), n, packed.data(), ranks.data(), *joint);
}

// Rank candidate record strides in {2..32} by column-conditioned entropy gain,
// preserving true absolute file phase (win_off[k] + i) % d across all strata.
inline std::vector<unsigned> shortlist_strides(const byte *sample, unsigned width, unsigned strata,
                                               const unsigned *win_off, unsigned max_n) {
    const unsigned count = width * strata;
    std::vector<unsigned> hist_storage(32u * 256u, 0u);
    double base_gain = 0.0;
    std::vector<std::pair<double, unsigned>> scored;
    for (unsigned d : {1u, 2u, 3u, 4u, 6u, 8u, 10u, 12u, 16u, 20u, 24u, 28u, 32u}) {
        if (d > max_n || d > count) break;
        std::fill_n(hist_storage.data(), size_t(d) * 256u, 0u);
        for (unsigned k = 0; k < strata; ++k) {
            const byte *w = sample + k * width;
            unsigned lane = win_off[k] % d;
            for (unsigned i = 0; i < width; ++i) {
                ++hist_storage[lane * 256u + w[i]];
                if (++lane == d) lane = 0;
            }
        }
        double gain = count * std::log2(double(d));
        for (unsigned j = 0; j < d; ++j)
            for (unsigned s = 0; s < 256u; ++s)
                if (const unsigned freq = hist_storage[j * 256u + s])
                    gain += freq * std::log2(double(freq)) - 1.0;
        if (d == 1u) {
            base_gain = gain + count * 0.15;
        } else if (gain > base_gain) {
            scored.emplace_back(gain - base_gain, d);
        }
    }
    std::sort(scored.begin(), scored.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<unsigned> out;
    for (size_t i = 0; i < std::min<size_t>(scored.size(), 3u); ++i) out.push_back(scored[i].second);
    for (unsigned def : {2u, 4u}) {
        if (def <= max_n && std::find(out.begin(), out.end(), def) == out.end())
            out.push_back(def);
    }
    return out;
}

// Phase-invariant lag-d delta entropy scan across d in 1..32.
// Catches interleaved pixels (stride 3 RGB inside .tar archives) and
// fixed-width sorted binary record tables (e.g. 28-byte sao records) whose
// phase shifts or whose marginal column histograms look uniform.
// Also sets strong_wide_delta when a wide record lag (d >= 8) cuts zero-order
// entropy by > 0.40 bpb and beats all short lags (d < 8) by > 0.40 bpb.
inline std::vector<unsigned> shortlist_delta_strides(const byte *sample, unsigned width,
                                                     unsigned strata, unsigned max_n,
                                                     unsigned &strong_wide_delta) {
    strong_wide_delta = 0u;
    if (width <= 32u || !strata) return {};
    // Use stride-1 over up to 4 KiB per stratum (64 KiB total, <0.4 ms) so we
    // never alias with even record strides (e.g. 28-byte sao records).
    const unsigned scan_end = std::min(width, 4096u);
    unsigned hist[256];
    double raw_score = 0.0;
    unsigned total = 0u;
    {
        std::fill_n(hist, 256u, 0u);
        for (unsigned k = 0; k < strata; ++k) {
            const byte *w = sample + k * width;
            for (unsigned i = 32u; i < scan_end; ++i) {
                ++hist[w[i]];
                ++total;
            }
        }
        for (unsigned f : hist)
            if (f) raw_score += f * std::log2(double(f));
    }
    if (!total) return {};
    const double min_thresh = raw_score - double(total) * 0.05;
    std::vector<std::pair<double, unsigned>> scored;
    double best_short_bpb = -1e9, best_wide_bpb = -1e9;
    unsigned best_wide_d = 0u;
    const unsigned max_d = std::min(32u, std::min(max_n, scan_end - 1u));
    for (unsigned d = 1u; d <= max_d; ++d) {
        std::fill_n(hist, 256u, 0u);
        for (unsigned k = 0; k < strata; ++k) {
            const byte *w = sample + k * width;
            for (unsigned i = 32u; i < scan_end; ++i)
                ++hist[byte(w[i] - w[i - d])];
        }
        double score = 0.0;
        for (unsigned f : hist)
            if (f) score += f * std::log2(double(f));
        const double gain_bpb = (score - raw_score) / double(total);
        if (d < 8u) {
            if (gain_bpb > best_short_bpb) best_short_bpb = gain_bpb;
        } else {
            if (gain_bpb > best_wide_bpb) { best_wide_bpb = gain_bpb; best_wide_d = d; }
        }
        if (score > min_thresh) scored.emplace_back(score - raw_score, d);
    }
    if (best_wide_d >= 8u && best_wide_bpb > 0.40 && best_wide_bpb > best_short_bpb + 0.40)
        strong_wide_delta = best_wide_d;
    std::sort(scored.begin(), scored.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<unsigned> out;
    for (size_t i = 0; i < std::min<size_t>(scored.size(), 2u); ++i) out.push_back(scored[i].second);
    return out;
}

// Conservative stratified pre-screen for provably high-entropy incompressible
// blocks. Checks 4 quarters x 16 windows x 64 bytes (4,096 B total, ~4 us)
// for 4-byte repeats, distinct byte count, per-quarter byte uniformity, and
// order-1 / stride-4 delta uniformity. Never triggers on text, structured
// telemetry, binaries, audio, or partially compressible mixed blocks.
inline bool likely_incompressible(const byte *src, unsigned n) {
    if (n < 8192u) return false;
    uint32_t tags[1024]{};
    unsigned total_hist[256]{};
    unsigned d1_hist[256]{};
    unsigned d4_hist[256]{};
    unsigned hits = 0u;
    constexpr unsigned quarters = 4u;
    constexpr unsigned wins_per_q = 16u;
    constexpr unsigned win_bytes = 64u;
    constexpr unsigned total_wins = quarters * wins_per_q;
    const unsigned span = n - win_bytes;
    for (unsigned q = 0u; q < quarters; ++q) {
        unsigned q_hist[256]{};
        for (unsigned w = 0u; w < wins_per_q; ++w) {
            const unsigned idx = q * wins_per_q + w;
            const unsigned off = unsigned((uint64_t(span) * (2u * idx + 1u)) / (2u * total_wins));
            const byte *p = src + off;
            for (unsigned i = 0u; i < win_bytes; ++i) {
                const byte v = p[i];
                ++q_hist[v];
                ++total_hist[v];
                if (i >= 1u) ++d1_hist[byte(v - p[i - 1u])];
                if (i >= 4u) ++d4_hist[byte(v - p[i - 4u])];
                if (i + 4u <= win_bytes) {
                    const uint32_t word = uint32_t(p[i]) | (uint32_t(p[i + 1u]) << 8) |
                                          (uint32_t(p[i + 2u]) << 16) | (uint32_t(p[i + 3u]) << 24);
                    const unsigned h = (word * 2654435761u) >> 22;
                    if (tags[h] == word && word != 0u) ++hits;
                    tags[h] = word;
                }
            }
        }
        if (hits > 2u) return false;
        // Uniform N=1024 has E[sum(f^2)] = 5116, sigma ~ 90. Cap at 5700 (+6.5 sigma).
        unsigned q_sum2 = 0u;
        for (unsigned f : q_hist) q_sum2 += f * f;
        if (q_sum2 >= 5700u) return false;
    }
    unsigned distinct = 0u, tot_sum2 = 0u, d1_sum2 = 0u, d4_sum2 = 0u;
    for (unsigned i = 0u; i < 256u; ++i) {
        distinct += total_hist[i] != 0u;
        tot_sum2 += total_hist[i] * total_hist[i];
        d1_sum2 += d1_hist[i] * d1_hist[i];
        d4_sum2 += d4_hist[i] * d4_hist[i];
    }
    return distinct >= 252u && tot_sum2 < 75000u && d1_sum2 < 74000u && d4_sum2 < 68000u;
}

// Sample stratified contiguous windows, preserving alignment and absolute
// offsets, and evaluate candidate transforms in parallel using the exact
// production SA-IS BWT + Joint range coder.
inline unsigned select_filter(const byte *src, unsigned n, Bytes &data) {
    if (n < 4096) return 0;
    if (likely_incompressible(src, n)) return n > plain_limit ? split_member : 0u;

    // 1. Cheap 16-stratum scan (up to 256 KiB, < 0.2 ms) for content type,
    //    executable branch signatures, escape byte, and candidate record strides.
    constexpr unsigned scan_strata = 16u;
    const unsigned scan_w = std::min(16384u, n / scan_strata) & ~31u;
    if (scan_w < 64u) return 0;
    const unsigned scan_bytes = scan_w * scan_strata;
    std::array<unsigned, scan_strata> scan_off{};
    Bytes scan_buf(scan_bytes);
    unsigned hist[256]{}, printable = 0, x86_calls = 0, branches[4]{};
    for (unsigned k = 0; k < scan_strata; ++k) {
        const unsigned off = unsigned((uint64_t(n - scan_w) * (2u * k + 1u) / (2u * scan_strata)) & ~31ull);
        scan_off[k] = off;
        byte *w = scan_buf.data() + k * scan_w;
        std::memcpy(w, src + off, scan_w);
        for (unsigned i = 0; i < scan_w; ++i) {
            const byte v = w[i];
            ++hist[v];
            printable += (v >= 32 && v < 127) || v == 10 || v == 9 || v == 13;
            if (i + 4 < scan_w && (v & 254u) == 232u && (w[i + 4] == 0 || w[i + 4] == 255))
                ++x86_calls;
            branches[i % 4] += i && (v & 0x7cu) == 0x14u && (w[i - 1] == 0 || w[i - 1] == 255);
        }
    }
    const byte marker = byte(std::min_element(hist, hist + 256) - hist);

    if (printable > scan_bytes * 3 / 4) {
        // Use the proven 5-stratum raw LZP screen (matching predict_stripes) and
        // verify any triggered LZP mode with exact SA-IS BWT + Joint scoring so
        // short-match LZP never regresses BWT context (e.g. nci).
        constexpr unsigned pstrata = 5u;
        const unsigned pw = std::min(32768u, n / pstrata);
        bool ok32 = pw >= 64u, dense = pw >= 64u;
        Bytes raw_cat, lzp32_cat, lzp16_cat, probe;
        if (ok32) {
            raw_cat.reserve(pw * pstrata);
            lzp32_cat.reserve(pw * pstrata);
            lzp16_cat.reserve(pw * pstrata);
            for (unsigned k = 0; k < pstrata; ++k) {
                const byte *p = src + uint64_t(n - pw) * (2u * k + 1u) / (2u * pstrata);
                raw_cat.insert(raw_cat.end(), p, p + pw);
                if (ok32) {
                    pack_lzp_window(p, pw, marker, probe, 32u);
                    if (probe.size() * 100u > 93u * pw) ok32 = false;
                    else lzp32_cat.insert(lzp32_cat.end(), probe.begin(), probe.end());
                }
                if (dense) {
                    pack_lzp_window(p, pw, marker, probe, 16u);
                    dense = ok32 ? (probe.size() * 2u < pw)
                                 : (probe.size() * 100u <= 65u * pw);
                    if (dense) lzp16_cat.insert(lzp16_cat.end(), probe.begin(), probe.end());
                }
            }
        }
        double base_bytes = -1.0;
        if (ok32 || dense) {
            struct LzpJob {
                const Bytes *buf;
                double score = 1e30;
            };
            std::vector<LzpJob> jobs;
            jobs.push_back({&raw_cat, 1e30});
            const int idx32 = ok32 ? int(jobs.size()) : -1;
            if (ok32) jobs.push_back({&lzp32_cat, 1e30});
            const int idx16 = dense ? int(jobs.size()) : -1;
            if (dense) jobs.push_back({&lzp16_cat, 1e30});
            const unsigned nj = unsigned(jobs.size());
            if (!bwt::parallel_ranges<8>(nj, std::min(nj, available_threads()),
                    [&](unsigned first, unsigned last) {
                        try {
                            for (unsigned j = first; j < last; ++j)
                                jobs[j].score = double(probe_bwt_joint_bytes(
                                    jobs[j].buf->data(), unsigned(jobs[j].buf->size())));
                            return true;
                        } catch (const std::bad_alloc &) {
                            return false;
                        }
                    }))
                throw std::bad_alloc();
            base_bytes = jobs[0].score;
            const bool accept16 = (idx16 >= 0) && (jobs[idx16].score < base_bytes * 0.980) &&
                                  (idx32 < 0 || jobs[idx16].score < jobs[idx32].score * 0.985);
            const bool accept32 = (idx32 >= 0) && (jobs[idx32].score <= base_bytes * 1.035);
            if (accept16 || accept32) {
                const unsigned r = run_predict_stripes(src, n, marker, data, accept16);
                if (r) return r;
            }
        }
        if (n >= (2u << 20)) {
            Bytes wdata, wraw_cat, wcat;
            if (encode_words(src, n, wdata, &wraw_cat, &wcat) && wdata.size() >= 64u) {
                const unsigned wcnt = wdata[0] | (unsigned(wdata[1]) << 8);
                size_t body_off = 2;
                for (unsigned wi = 0; wi < wcnt && body_off < wdata.size(); ++wi)
                    body_off += 1u + wdata[body_off];
                if (wraw_cat.size() >= 64u && wcat.size() >= 64u) {
                    double wbytes = 1e30, wbase = 1e30;
                    if (!bwt::parallel_ranges<4>(2u, std::min(2u, available_threads()),
                            [&](unsigned first, unsigned last) {
                                try {
                                    for (unsigned j = first; j < last; ++j) {
                                        if (j == 0u) wbytes = double(probe_bwt_joint_bytes(wcat.data(), unsigned(wcat.size())));
                                        else wbase = double(probe_bwt_joint_bytes(wraw_cat.data(), unsigned(wraw_cat.size())));
                                    }
                                    return true;
                                } catch (const std::bad_alloc &) {
                                    return false;
                                }
                            }))
                        throw std::bad_alloc();
                    const double dict_bytes = double(body_off) * 0.55 * (double(wraw_cat.size()) / double(n));
                    const double w_thresh = (n > plain_limit) ? 1.03 : 0.992;
                    if (wbytes + dict_bytes < wbase * w_thresh) {
                        data = std::move(wdata);
                        return word_table;
                    }
                }
            }
        }
        return n <= plain_limit ? 0u : split_member;
    }

    if (n > plain_limit) return split_member;

    // Strong x86 executable density across the 16-stratum scan wins directly
    // (critical for mixed toolchains/archives whose binaries span a subset of strata).
    if (x86_calls > scan_bytes / 512u) return bcj;
    // Avoid expensive multi-candidate BWT+Joint probing on tiny binary members (< 64 KiB).
    if (n < 65536u) {
        if (branches[3] > scan_bytes / 256u &&
            branches[3] > 2u * std::max({branches[0], branches[1], branches[2]}))
            return arm;
        return 0u;
    }

    // 2. Build 4 contiguous 48 KiB probe windows (192 KiB total) for exact BWT+Joint scoring.
    constexpr unsigned strata = 4u;
    const unsigned width = std::min(49152u, n / strata) & ~31u;
    if (width < 256u) return 0;
    const unsigned count = width * strata;
    std::array<unsigned, strata> win_off{};
    Bytes sample(count);
    for (unsigned k = 0; k < strata; ++k) {
        const unsigned off = unsigned((uint64_t(n - width) * (2u * k + 1u) / (2u * strata)) & ~31ull);
        win_off[k] = off;
        std::memcpy(sample.data() + k * width, src + off, width);
    }

    // Build binary candidate shortlist and evaluate all in parallel with exact BWT + Joint.
    std::vector<unsigned> cand_ids;
    cand_ids.push_back(0u);
    if (x86_calls > scan_bytes / 2048u) cand_ids.push_back(bcj);
    if (branches[3] > scan_bytes / 256u &&
        branches[3] > 2u * std::max({branches[0], branches[1], branches[2]}))
        cand_ids.push_back(arm);

    const auto strides = shortlist_strides(scan_buf.data(), scan_w, scan_strata, scan_off.data(), n);
    unsigned strong_wide_delta = 0u;
    const auto delta_strides = shortlist_delta_strides(scan_buf.data(), scan_w, scan_strata, n, strong_wide_delta);
    // On large sorted fixed-width binary tables (e.g. 28-byte sao records), a wide
    // record delta drops H0 by >0.40 bpb and outperforms raw on multi-MiB blocks even
    // though tiny 192 KiB BWT samples under-sample the sparse zero-run regions.
    if (strong_wide_delta >= 8u && n >= (4u << 20))
        return delta + strong_wide_delta - 1u;
    auto add_unique = [&](unsigned id) {
        if (std::find(cand_ids.begin(), cand_ids.end(), id) == cand_ids.end())
            cand_ids.push_back(id);
    };
    for (unsigned s : strides) {
        add_unique(s);                // byte-plane gather (filter 2..32)
        add_unique(delta + s - 1u);   // byte delta at stride s
    }
    for (unsigned d : delta_strides) {
        add_unique(delta + d - 1u);
    }
    add_unique(delta); // delta-1
    bool has_even = false, has_4 = false;
    for (unsigned s : strides) {
        if (s % 2 == 0) has_even = true;
        if (s % 4 == 0) has_4 = true;
    }
    if (has_even) {
        add_unique(planes16);
        for (unsigned id = pcm; id < pcm + 4; ++id) add_unique(id);
        add_unique(pcm_dlms);
        add_unique(pcm_dlms + 1u);
    }
    if (has_4) add_unique(planes32);

    std::vector<double> scores(cand_ids.size(), 1e30);
    const unsigned nc = unsigned(cand_ids.size());
    if (!bwt::parallel_ranges<16>(nc, std::min(nc, available_threads()), [&](unsigned first, unsigned last) {
        try {
            Bytes scratch;
            for (unsigned idx = first; idx < last; ++idx) {
                const unsigned id = cand_ids[idx];
                if (id == 0u) {
                    scores[idx] = double(probe_bwt_joint_bytes(sample.data(), count));
                } else if (id == bcj) {
                    scratch.assign(sample.begin(), sample.end());
                    for (unsigned k = 0; k < strata; ++k)
                        v16::bcj_x86_range(scratch.data() + k * width, width, win_off[k], true);
                    scores[idx] = double(probe_bwt_joint_bytes(scratch.data(), count));
                } else if (id >= 2u && id <= 32u) {
                    const unsigned w_al = (width / id) * id;
                    if (w_al < id * 4u) continue;
                    scratch.resize(w_al * strata);
                    byte *out = scratch.data();
                    for (unsigned lane = 0; lane < id; ++lane) {
                        for (unsigned k = 0; k < strata; ++k) {
                            const unsigned phase = (id - (win_off[k] % id)) % id;
                            const byte *w = sample.data() + k * width + phase;
                            const unsigned lim = (width - phase) / id * id;
                            for (unsigned i = lane; i < lim; i += id) *out++ = w[i];
                        }
                    }
                    const unsigned used = unsigned(out - scratch.data());
                    if (used >= 64u)
                        scores[idx] = double(probe_bwt_joint_bytes(scratch.data(), used)) *
                                      (double(count) / double(used));
                } else {
                    scratch.resize(count);
                    for (unsigned k = 0; k < strata; ++k)
                        permute(sample.data() + k * width, scratch.data() + k * width, width, id, false);
                    scores[idx] = double(probe_bwt_joint_bytes(scratch.data(), count));
                }
            }
            return true;
        } catch (const std::bad_alloc &) {
            return false;
        }
    })) throw std::bad_alloc();

    const double base_bytes = scores[0];
    double best_bytes = base_bytes;
    unsigned chosen = 0;
    for (unsigned idx = 1; idx < nc; ++idx) {
        const unsigned id = cand_ids[idx];
        // Short-stride delta/bit-plane/PCM/ARM transforms show ~1-2% small-sample
        // inflation on 192 KiB windows where full-block BWT learns local correlation
        // natively; wide record deltas (stride >= 8) cannot be learned by local BWT.
        const bool is_wide_delta = (id >= delta + 7u && id < delta + 32u);
        const double threshold = (id == bcj || (id >= 2u && id <= 32u) || is_wide_delta)
            ? (base_bytes * 0.995)
            : (base_bytes * 0.970);
        if (scores[idx] < threshold && scores[idx] < best_bytes) {
            best_bytes = scores[idx];
            chosen = id;
        }
    }
    if (!chosen && n > plain_limit / 2) return split_member;
    return chosen;
}

template<class Encode>
fg_status member(const byte *src, unsigned n, byte *dst, size_t capacity, unsigned &written,
                 Encode encode) {
    try {
        Bytes data;
        const unsigned filter = select_filter(src, n, data);
        if (filter == split_member) return FG_UNSUPPORTED;
        if (filter == bcj) {
            data.assign(src, src + n);
            v16::bcj_x86_range(data.data(), n, 0, true);
        } else if (filter >= 2u && filter <= 32u) {
            data.resize(n);
            gather_byte_planes(src, data.data(), n, filter);
        } else if (filter && data.empty()) {
            data.resize(n);
            permute(src, data.data(), n, filter, false);
        }
        if (capacity < overhead) return FG_NO_SPACE;
        const unsigned size = filter ? unsigned(data.size()) : n;
        unsigned used = 0;
        const auto status = encode(filter ? data.data() : src, size, dst + 12, capacity - 12, used);
        if (status != FG_OK) return status;
        const unsigned words[] = {n, adler32(src, n), filter, size};
        for (auto word : words)
            for (unsigned shift = 0; shift < 32; shift += 8) *dst++ = byte(word >> shift);
        written = used + 12;
        return FG_OK;
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    }
}
}
