#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace fg_bench {
using Bytes = std::vector<unsigned char>;

struct Workload {
    const char *name;
    uint32_t seed;
    Bytes data;
    uint64_t fingerprint = 14695981039346656037ull;
};

// Corpus v1. Unsigned 32-bit arithmetic, explicit byte order, no libc RNG.
inline void generate(Workload &w, size_t size, unsigned kind, const std::atomic<int> &stop) {
    uint32_t state = w.seed;
    auto next = [&] {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    auto &out = w.data;
    out.clear();
    out.reserve(size + 256);
    auto emit = [&](const char *s) { while (*s) out.push_back(static_cast<unsigned char>(*s++)); };
    auto number = [&](uint32_t n) {
        char digits[10];
        unsigned i = 0;
        do { digits[i++] = char('0' + n % 10); n /= 10; } while (n);
        while (i) out.push_back(static_cast<unsigned char>(digits[--i]));
    };
    if (kind == 0) {
        // Variable-width events with hot routes, anonymous IDs and sparse errors.
        uint32_t t = 1700000000;
        const char *routes[] = {"items", "users", "images", "search", "orders", "index"};
        while (out.size() < size) {
            if (stop) throw std::runtime_error("interrupted");
            emit("{\"time\":"); number(t += next() % 31);
            emit(",\"path\":\"/v1/"); emit(routes[next() % 6]);
            emit("/"); number(next() % 50000);
            emit("\",\"node\":"); number(next() % 83);
            emit(",\"status\":"); number(next() % 20 ? 200 : 404);
            emit(",\"duration_us\":"); number(next() % 100000);
            emit(",\"trace\":"); number(next()); emit("}\n");
        }
    } else {
        out.resize(size);
        for (size_t i = 0; i < size; ) {
            if (stop) throw std::runtime_error("interrupted");
            const size_t end = std::min(i + 4096, size);
            // Interleave raw pages, small integer deltas, skewed literals and
            // mutated snapshots at two distances, with irregular match lengths.
            const unsigned mode = kind == 2 ? 0 : next() % 10;
            const size_t distance = mode < 8 ? 8192 : 1048576;
            if (mode >= 5 && i >= distance) {
                std::memcpy(out.data() + i, out.data() + i - distance, end - i);
                for (size_t j = i; j < end; j += 3 + next() % 151)
                    out[j] ^= static_cast<unsigned char>(next());
                i = end;
            } else {
                uint32_t value = next();
                while (i < end) {
                    if (mode == 2 || mode == 3) value += next() % 47;
                    else value = next();
                    for (unsigned shift = 0; shift < 32 && i < end; shift += 8)
                        out[i++] = (value >> shift) & (mode == 4 ? 31 : 255);
                }
            }
        }
    }
    out.resize(size);
    w.fingerprint = 14695981039346656037ull;
    for (auto b : out) w.fingerprint = (w.fingerprint ^ b) * 1099511628211ull;
}

// Corpus v2 (--full). Six representative real-world archetypes:
//   0: prose   (natural-language documentation & long-range repeated passages)
//   1: logs    (structured JSON/HTTP observability events)
//   2: tabular (wide CSV numeric telemetry exercising columnar & delta coding)
//   3: source  (C/C++-style source trees with indented blocks & identifiers)
//   4: binary  (mixed pages: counters, clustered-exponent floats, snapshots)
//   5: random  (full-width incompressible data exercising verbatim bypass)
// Pure unsigned 32-bit xorshift, explicit little-endian byte order, zero libc RNG.
inline void generate_v2(Workload &w, size_t size, unsigned kind, const std::atomic<int> &stop) {
    uint32_t state = w.seed;
    auto next = [&] {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    auto &out = w.data;
    out.clear();
    out.reserve(size + 512);
    auto emit = [&](const char *s) { while (*s) out.push_back(static_cast<unsigned char>(*s++)); };
    auto emit_ch = [&](char c) { out.push_back(static_cast<unsigned char>(c)); };
    auto emit_u32 = [&](uint32_t n) {
        char digits[10];
        unsigned i = 0;
        do { digits[i++] = char('0' + n % 10); n /= 10; } while (n);
        while (i) out.push_back(static_cast<unsigned char>(digits[--i]));
    };
    auto emit_pad = [&](uint32_t n, unsigned width) {
        char digits[12];
        for (unsigned i = width; i > 0; --i) {
            digits[i - 1] = char('0' + n % 10);
            n /= 10;
        }
        for (unsigned i = 0; i < width; ++i) out.push_back(static_cast<unsigned char>(digits[i]));
    };
    auto emit_hex = [&](uint32_t n, unsigned width) {
        static constexpr char hex[] = "0123456789abcdef";
        for (unsigned i = width; i > 0; --i)
            out.push_back(static_cast<unsigned char>(hex[(n >> ((i - 1) * 4)) & 15u]));
    };

    if (kind == 0) {
        // Technical prose / Wikipedia-like articles with Zipfian vocabulary,
        // section headings, citations and occasional recurring paragraphs.
        static constexpr const char *vocab[] = {
            "the", "of", "and", "to", "in", "a", "is", "for", "that", "with",
            "on", "as", "by", "from", "an", "be", "this", "are", "which", "or",
            "system", "memory", "stream", "block", "archive", "kernel", "thread",
            "buffer", "frame", "table", "index", "cache", "format", "header",
            "decoder", "encoder", "packet", "storage", "channel", "queue",
            "parallel", "portable", "compact", "latency", "throughput", "verified",
            "checksum", "sequence", "partition", "entropy", "symbol", "offset",
            "match", "literal", "context", "window", "slice", "stripe", "column",
            "record", "pipeline", "worker", "session", "device", "host", "driver",
            "compute", "bandwidth", "register", "vector", "aligned", "bounded",
            "reproducible", "snapshot", "checkpoint", "recovery", "integrity",
            "reads", "writes", "splits", "merges", "sorts", "tracks", "packs",
            "restores", "checks", "streams", "allocates", "schedules", "balances",
            "maintains", "preserves", "reduces", "improves", "measures", "reports",
            "across", "between", "without", "within", "through", "before", "after",
            "while", "when", "where", "under", "during", "using", "each", "every",
            "single", "multiple", "large", "small", "fast", "dense", "clean",
            "direct", "shared", "local", "remote", "static", "dynamic", "native",
            "binary", "textual", "numeric", "structured", "compressed", "original",
            "payload", "metadata", "manifest", "version", "release", "benchmark",
            "workload", "corpus", "sample", "median", "variance", "hardware",
            "architecture", "execution", "boundary", "transfer", "synchronization",
            "fallback", "fallback", "diagnostic", "reference", "implementation",
            "specification", "compatibility", "durability", "throughput", "scaling"
        };
        static constexpr unsigned nvocab = static_cast<unsigned>(sizeof(vocab) / sizeof(vocab[0]));
        auto pick_word = [&]() -> const char * {
            // Zipf-like skew: quadratic index favors frequent English function words.
            const uint32_t u = next() & 1023u;
            const unsigned idx = static_cast<unsigned>((uint64_t(u) * u * nvocab) >> 20);
            return vocab[idx < nvocab ? idx : nvocab - 1];
        };
        uint32_t article = 1;
        while (out.size() < size) {
            if (stop) throw std::runtime_error("interrupted");
            // 18% chance to echo an earlier passage with slight edits (long-range LZ/BWT).
            if (out.size() > 65536 && (next() % 100) < 18) {
                const size_t back = 4096 + (next() % std::min<size_t>(out.size() - 4096, 1048576));
                const size_t len = std::min<size_t>(384 + (next() % 768), size - out.size());
                const size_t src = out.size() - back;
                const size_t dst = out.size();
                out.resize(dst + len);
                std::memcpy(out.data() + dst, out.data() + src, len);
                for (size_t j = 0; j < len; j += 47 + (next() % 97)) {
                    if (out[dst + j] >= 'a' && out[dst + j] <= 'z')
                        out[dst + j] = static_cast<unsigned char>('a' + (next() % 26));
                }
                emit("\n\n");
                continue;
            }
            emit("## Section "); emit_u32(article++); emit(": ");
            emit(vocab[20 + (next() % 40)]); emit_ch(' ');
            emit(vocab[40 + (next() % 40)]); emit("\n\n");
            const unsigned sentences = 4 + (next() % 5);
            for (unsigned s = 0; s < sentences && out.size() < size; ++s) {
                const unsigned words = 10 + (next() % 16);
                for (unsigned k = 0; k < words; ++k) {
                    if (k) emit_ch(' ');
                    const char *word = pick_word();
                    if (k == 0 && word[0] >= 'a' && word[0] <= 'z') {
                        emit_ch(char(word[0] - 'a' + 'A'));
                        emit(word + 1);
                    } else {
                        emit(word);
                    }
                    if (k > 3 && k + 2 < words && (next() % 9) == 0) emit_ch(',');
                }
                if ((next() % 5) == 0) {
                    emit(" ("); emit_u32(1995 + (next() % 32)); emit(")");
                }
                emit(". ");
            }
            emit("\n\n");
        }
    } else if (kind == 1) {
        // Structured JSON/HTTP event logs.
        static constexpr const char *routes[] = {
            "items", "users", "images", "search", "orders", "index", "metrics", "events"
        };
        static constexpr const char *methods[] = {"GET", "POST", "PUT", "DELETE"};
        static constexpr const char *regions[] = {"us-east-1", "eu-central-1", "ap-northeast-1", "us-west-2"};
        uint32_t t = 1735200000;
        while (out.size() < size) {
            if (stop) throw std::runtime_error("interrupted");
            emit("{\"ts\":"); emit_u32(t += next() % 17);
            emit(",\"method\":\""); emit(methods[(next() % 10) < 7 ? 0 : (next() % 4)]);
            emit("\",\"path\":\"/v2/"); emit(routes[next() % 8]);
            emit("/"); emit_u32(next() % 60000);
            emit("\",\"region\":\""); emit(regions[next() % 4]);
            emit("\",\"node\":"); emit_u32(next() % 96);
            emit(",\"status\":"); emit_u32((next() % 25) ? 200 : ((next() % 3) ? 404 : 503));
            emit(",\"us\":"); emit_u32(120 + (next() % 85000));
            emit(",\"bytes\":"); emit_u32(256 + (next() % 65536));
            emit(",\"trace\":\""); emit_hex(next(), 8); emit_hex(next(), 8);
            emit("\"}\n");
        }
    } else if (kind == 2) {
        // Wide CSV numeric telemetry (drifting sensor floats, repeating stations, monotonic seq).
        static constexpr const char *stations[] = {
            "USW00094728", "USW00023234", "GME00111445", "FR000007156",
            "JA000047662", "ASN00066062", "CA006158355", "UK000056225"
        };
        static constexpr const char *flags[] = {"OK", "OK", "OK", "OK", "CAL", "WARN"};
        emit("timestamp,station,seq,temp_c,pressure_hpa,humidity_pct,wind_ms,status\n");
        uint32_t seq = 100000;
        int32_t temp_x100[8] = {1840, 1420, 960, 1210, 1650, 2240, 680, 1130};
        int32_t pres_x10[8] = {10132, 10185, 10094, 10110, 10148, 10162, 10078, 10124};
        uint32_t sec = 0;
        while (out.size() < size) {
            if (stop) throw std::runtime_error("interrupted");
            const unsigned st = seq & 7u;
            temp_x100[st] += int32_t(next() % 11) - 5;
            if (temp_x100[st] < -2500) temp_x100[st] = -2500;
            if (temp_x100[st] > 4500) temp_x100[st] = 4500;
            pres_x10[st] += int32_t(next() % 7) - 3;
            if (pres_x10[st] < 9600) pres_x10[st] = 9600;
            if (pres_x10[st] > 10500) pres_x10[st] = 10500;
            const uint32_t day = 1 + (sec / 86400u) % 28u;
            const uint32_t month = 1 + ((sec / 86400u) / 28u) % 12u;
            const uint32_t tod = sec % 86400u;
            emit("2026-"); emit_pad(month, 2); emit_ch('-'); emit_pad(day, 2);
            emit_ch('T'); emit_pad(tod / 3600u, 2); emit_ch(':');
            emit_pad((tod / 60u) % 60u, 2); emit_ch(':'); emit_pad(tod % 60u, 2);
            emit("Z,"); emit(stations[st]); emit_ch(','); emit_u32(seq++); emit_ch(',');
            int32_t tv = temp_x100[st];
            if (tv < 0) { emit_ch('-'); tv = -tv; }
            emit_u32(static_cast<uint32_t>(tv / 100)); emit_ch('.');
            emit_pad(static_cast<uint32_t>(tv % 100), 2); emit_ch(',');
            emit_u32(static_cast<uint32_t>(pres_x10[st] / 10)); emit_ch('.');
            emit_u32(static_cast<uint32_t>(pres_x10[st] % 10)); emit_ch(',');
            emit_pad(35 + (next() % 55), 2); emit_ch('.'); emit_u32(next() % 10); emit_ch(',');
            emit_u32(next() % 18); emit_ch('.'); emit_pad(next() % 100, 2); emit_ch(',');
            emit(flags[next() % 6]); emit_ch('\n');
            sec += 15 + (next() % 5);
        }
    } else if (kind == 3) {
        // C/C++-style source code with varied modules, structs, expressions & comments.
        static constexpr const char *types[] = {
            "uint32_t", "uint64_t", "size_t", "int32_t", "double", "uint16_t", "int64_t", "bool"
        };
        static constexpr const char *verbs[] = {
            "decode", "encode", "verify", "update", "merge", "flush", "scan", "pack",
            "parse", "emit", "hash", "split", "probe", "route", "drain", "reset"
        };
        static constexpr const char *nouns[] = {
            "block", "frame", "table", "slice", "stream", "header", "index", "chunk",
            "window", "token", "stripe", "symbol", "bucket", "record", "cursor", "queue"
        };
        static constexpr const char *ops[] = {"^", "+", "|", "-", "&"};
        uint32_t fn = 0;
        while (out.size() < size) {
            if (stop) throw std::runtime_error("interrupted");
            if ((fn & 15u) == 0) {
                emit("#include <cstdint>\n#include <cstddef>\n#include \"");
                emit(nouns[next() % 16]); emit("_codec.h\"\n\n");
            }
            const char *ret = types[next() % 8];
            const char *verb = verbs[next() % 16];
            const char *noun = nouns[next() % 16];
            const char *noun2 = nouns[next() % 16];
            emit("// "); emit(verb); emit_ch(' '); emit(noun);
            emit(" using "); emit(noun2); emit(" state #"); emit_u32(next() % 4096); emit(".\n");
            emit("static "); emit(ret); emit_ch(' '); emit(verb); emit_ch('_'); emit(noun);
            emit_ch('_'); emit_u32(fn++);
            emit("(const uint8_t *"); emit(noun); emit("_in, size_t len, uint8_t *");
            emit(noun2); emit("_out, size_t cap) {\n");
            emit("    if (!"); emit(noun); emit("_in || !"); emit(noun2);
            emit("_out || len < "); emit_u32(4 + (next() % 29));
            emit(" || cap < len) return 0;\n");
            emit("    uint64_t acc = 0x"); emit_hex(next(), 8); emit_hex(next(), 8); emit("ull;\n");
            const unsigned stmts = 3 + (next() % 6);
            for (unsigned j = 0; j < stmts; ++j) {
                const uint32_t stride = 1u + (next() % 7);
                const uint32_t bias = next() % 65521;
                emit("    for (size_t i = "); emit_u32(next() % 16);
                emit("; i + "); emit_u32(stride + 3);
                emit(" <= len; i += "); emit_u32(stride); emit(") {\n");
                emit("        const uint32_t v = (uint32_t("); emit(noun);
                emit("_in[i]) << "); emit_u32((next() % 4) * 8);
                emit(") "); emit(ops[next() % 5]); emit(" uint32_t((acc >> ");
                emit_u32(next() % 33); emit(") & 0x"); emit_hex(next() & 0xffffu, 4); emit("u);\n");
                emit("        acc = (acc * 0x"); emit_hex(0x1000193u ^ (next() & 0xfffu), 8);
                emit("u) "); emit(ops[next() % 5]); emit(" (v + "); emit_u32(bias); emit("u);\n");
                emit("        "); emit(noun2); emit("_out[i] = static_cast<uint8_t>((v ");
                emit(ops[next() % 5]); emit_ch(' '); emit_u32(next() % 255); emit(") & 0xffu);\n");
                emit("    }\n");
            }
            emit("    return static_cast<"); emit(ret); emit(">(acc);\n}\n\n");
        }
    } else if (kind == 4) {
        // Mixed binary pages: counters, bf16/fp32-like clustered exponent floats,
        // skewed lookup tables, and mutated copies at 8 KiB & 1 MiB distances.
        out.resize(size);
        for (size_t i = 0; i < size; ) {
            if (stop) throw std::runtime_error("interrupted");
            const size_t end = std::min(i + 4096, size);
            const unsigned mode = next() % 12;
            const size_t distance = mode < 10 ? 8192 : 1048576;
            if (mode >= 7 && i >= distance) {
                std::memcpy(out.data() + i, out.data() + i - distance, end - i);
                for (size_t j = i; j < end; j += 5 + (next() % 131))
                    out[j] ^= static_cast<unsigned char>(next());
                i = end;
            } else if (mode == 5 || mode == 6) {
                // BF16-like tensor weight page: clustered exponent high byte, noisy mantissa low byte.
                static constexpr unsigned char exps[] = {0x3d, 0x3e, 0x3e, 0x3f, 0xbd, 0xbe, 0xbe, 0xbf};
                while (i + 1 < end) {
                    const uint32_t r = next();
                    out[i++] = static_cast<unsigned char>(r & 0xffu);
                    out[i++] = exps[(r >> 8) & 7u];
                }
                if (i < end) out[i++] = 0x3e;
            } else {
                uint32_t value = next();
                while (i < end) {
                    if (mode == 2 || mode == 3) value += next() % 47;
                    else value = next();
                    for (unsigned shift = 0; shift < 32 && i < end; shift += 8)
                        out[i++] = static_cast<unsigned char>((value >> shift) & (mode == 4 ? 31u : 255u));
                }
            }
        }
    } else {
        // Full-width incompressible bytes.
        out.resize(size);
        for (size_t i = 0; i < size; ) {
            if (stop) throw std::runtime_error("interrupted");
            const size_t end = std::min(i + 4096, size);
            while (i < end) {
                const uint32_t value = next();
                for (unsigned shift = 0; shift < 32 && i < end; shift += 8)
                    out[i++] = static_cast<unsigned char>((value >> shift) & 255u);
            }
        }
    }
    out.resize(size);
    w.fingerprint = 14695981039346656037ull;
    for (auto b : out) w.fingerprint = (w.fingerprint ^ b) * 1099511628211ull;
}
} // namespace fg_bench
