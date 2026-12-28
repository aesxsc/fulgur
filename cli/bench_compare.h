#pragma once

// Lightweight zero-dependency reader and side-by-side comparator for saved
// `fulgur bench --full --save FILE` JSON reports (cross-machine & historical).
// Included inside `namespace fg_bench { namespace { ... } }` of cli/benchmark.cpp.

struct SavedRow {
    std::string backend, preset, path;
    double encode_mb_s = 0, decode_mb_s = 0, stored_pct = 0;
    double device_encode_mb_s = 0, device_decode_mb_s = 0, sdk_decode_mb_s = 0;
    uint64_t pass_input_bytes = 0;
};

struct SavedBatch {
    size_t chunk_bytes = 0;
    double encode_gb_s = 0, decode_gb_s = 0, stored_pct = 0;
};

struct SavedReport {
    int schema = 0, corpus_version = 0;
    std::string version, timestamp, os, arch, isa, cpu, gpu_model;
    unsigned cores = 0, logical = 0;
    double ram_gib = 0;
    double scale_e1 = 0, scale_d1 = 0, scale_ea = 0, scale_da = 0;
    unsigned scale_threads = 0;
    std::vector<SavedRow> rows;
    std::vector<SavedBatch> batches;
};

// Minimal RFC 8259 JSON parser tailored for Fulgur's saved reports.
struct MiniJson {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool bval = false;
    double nval = 0;
    std::string sval;
    std::vector<MiniJson> arr;
    std::map<std::string, MiniJson> obj;

    const MiniJson *get(const std::string &k) const {
        if (type != Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::string str(const std::string &k, const std::string &def = {}) const {
        auto *v = get(k);
        return (v && v->type == String) ? v->sval : def;
    }
    double num(const std::string &k, double def = 0.0) const {
        auto *v = get(k);
        return (v && v->type == Number && std::isfinite(v->nval)) ? v->nval : def;
    }
    int num_int(const std::string &k, int def = 0) const {
        const double d = num(k, double(def));
        if (d < -2147483648.0 || d > 2147483647.0) return def;
        return int(d);
    }
    unsigned num_u32(const std::string &k, unsigned def = 0u) const {
        const double d = num(k, double(def));
        if (d < 0.0 || d > 4294967295.0) return def;
        return unsigned(d);
    }
    uint64_t num_u64(const std::string &k, uint64_t def = 0u) const {
        const double d = num(k, double(def));
        if (d < 0.0 || d >= 18446744073709551616.0) return def;
        return uint64_t(d);
    }
};

struct MiniJsonParser {
    const std::string &s;
    size_t p = 0;

    void ws() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    }
    char peek() { ws(); return p < s.size() ? s[p] : '\0'; }
    void expect(char c) {
        if (peek() != c) throw std::runtime_error(std::string("malformed JSON report (expected '") + c + "')");
        ++p;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return out;
            if (c == '\\') {
                if (p >= s.size()) throw std::runtime_error("unterminated JSON string escape");
                char e = s[p++];
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (p + 4 > s.size()) throw std::runtime_error("truncated JSON unicode escape");
                        p += 4;
                        out.push_back('?');
                        break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated JSON string");
    }
    MiniJson parse_value(int depth = 0) {
        if (depth > 64) throw std::runtime_error("JSON report nesting too deep");
        char c = peek();
        MiniJson v;
        if (c == '{') {
            v.type = MiniJson::Object;
            ++p;
            if (peek() == '}') { ++p; return v; }
            for (;;) {
                std::string key = parse_string();
                expect(':');
                v.obj[std::move(key)] = parse_value(depth + 1);
                if (peek() == ',') { ++p; continue; }
                expect('}');
                return v;
            }
        } else if (c == '[') {
            v.type = MiniJson::Array;
            ++p;
            if (peek() == ']') { ++p; return v; }
            for (;;) {
                v.arr.push_back(parse_value(depth + 1));
                if (peek() == ',') { ++p; continue; }
                expect(']');
                return v;
            }
        } else if (c == '"') {
            v.type = MiniJson::String;
            v.sval = parse_string();
            return v;
        } else if (c == 't' && s.compare(p, 4, "true") == 0) {
            v.type = MiniJson::Bool; v.bval = true; p += 4; return v;
        } else if (c == 'f' && s.compare(p, 5, "false") == 0) {
            v.type = MiniJson::Bool; v.bval = false; p += 5; return v;
        } else if (c == 'n' && s.compare(p, 4, "null") == 0) {
            v.type = MiniJson::Null; p += 4; return v;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            const char *start = s.c_str() + p;
            char *end = nullptr;
            errno = 0;
            v.type = MiniJson::Number;
            v.nval = std::strtod(start, &end);
            if (end == start || errno == ERANGE || !std::isfinite(v.nval))
                throw std::runtime_error("invalid or out-of-range JSON number");
            p = size_t(end - s.c_str());
            return v;
        }
        throw std::runtime_error("unexpected character in JSON report");
    }
};

inline SavedReport load_saved_report(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open report '" + path + "'");
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    MiniJsonParser parser{text, 0};
    const MiniJson root = parser.parse_value();
    if (root.type != MiniJson::Object)
        throw std::runtime_error("'" + path + "' is not a Fulgur JSON benchmark report");
    SavedReport r;
    r.schema = root.num_int("schema");
    r.corpus_version = root.num_int("corpus_version");
    if (r.schema < 1 || r.corpus_version < 1)
        throw std::runtime_error("'" + path + "' is missing Fulgur benchmark schema metadata");
    r.version = root.str("version");
    r.timestamp = root.str("timestamp_utc");
    if (auto *sys = root.get("system")) {
        r.os = sys->str("os");
        r.arch = sys->str("arch");
        r.isa = sys->str("isa");
        r.cpu = clean_spaces(sys->str("cpu"));
        r.cores = sys->num_u32("cores");
        r.logical = sys->num_u32("logical");
        r.ram_gib = sys->num("ram_bytes") / (1024.0 * 1024.0 * 1024.0);
    }
    if (auto *cu = root.get("cuda")) r.gpu_model = cu->str("model");
    if (auto *rows = root.get("rows"); rows && rows->type == MiniJson::Array) {
        for (const auto &item : rows->arr) {
            SavedRow row;
            row.backend = item.str("backend");
            row.preset = item.str("preset");
            row.path = item.str("path");
            row.encode_mb_s = item.num("encode_mb_s");
            row.decode_mb_s = item.num("decode_mb_s");
            row.stored_pct = item.num("stored_pct");
            row.device_encode_mb_s = item.num("device_encode_event_mb_s", item.num("encode_mb_s"));
            row.device_decode_mb_s = item.num("device_decode_mb_s");
            row.sdk_decode_mb_s = item.num("cuda_sdk_decode_mb_s");
            row.pass_input_bytes = item.num_u64("pass_input_bytes", item.num_u64("input_bytes"));
            if (!row.backend.empty() && !row.preset.empty()) r.rows.push_back(std::move(row));
        }
    }
    if (auto *batches = root.get("cuda_batch"); batches && batches->type == MiniJson::Array) {
        for (const auto &item : batches->arr) {
            SavedBatch b;
            b.chunk_bytes = size_t(item.num_u64("chunk_bytes"));
            b.encode_gb_s = item.num("encode_gb_s");
            b.decode_gb_s = item.num("decode_gb_s");
            b.stored_pct = item.num("stored_pct");
            if (b.chunk_bytes) r.batches.push_back(b);
        }
    }
    if (auto *sc = root.get("cpu_scaling"); sc && sc->type == MiniJson::Object) {
        r.scale_threads = sc->num_u32("auto_threads");
        r.scale_e1 = sc->num("threads_1_encode_mb_s");
        r.scale_d1 = sc->num("threads_1_decode_mb_s");
        r.scale_ea = sc->num("threads_auto_encode_mb_s");
        r.scale_da = sc->num("threads_auto_decode_mb_s");
    }
    return r;
}

inline int run_compare_reports(const std::string &base_path, const std::string &cand_path,
                               bool json_out) {
    const auto a = load_saved_report(base_path);
    const auto b = load_saved_report(cand_path);
    if (a.corpus_version != b.corpus_version) {
        throw std::runtime_error("cannot compare reports with different corpus versions (v" +
                                 std::to_string(a.corpus_version) + " vs v" +
                                 std::to_string(b.corpus_version) + ")");
    }
    const auto &s = bench_out_style;
    const auto &g = bench_out_glyphs;
    const std::string times = unicode_glyphs(g) ? "\xc3\x97" : "x";
    const std::string dot = std::string(" ") + g.dot + " ";

    auto find_row = [](const SavedReport &r, const std::string &be, const std::string &pr,
                       const std::string &pa) -> const SavedRow * {
        for (const auto &row : r.rows)
            if (row.backend == be && row.preset == pr && row.path == pa) return &row;
        return nullptr;
    };

    if (json_out) {
        std::ostringstream out;
        out << std::setprecision(6) << "{\"schema\":1,\"corpus_version\":" << a.corpus_version
            << ",\"baseline\":{\"file\":" << quote(base_path) << ",\"version\":" << quote(a.version)
            << ",\"cpu\":" << quote(a.cpu) << ",\"gpu\":" << quote(a.gpu_model) << "}"
            << ",\"candidate\":{\"file\":" << quote(cand_path) << ",\"version\":" << quote(b.version)
            << ",\"cpu\":" << quote(b.cpu) << ",\"gpu\":" << quote(b.gpu_model) << "}"
            << ",\"rows\":[";
        bool first = true;
        for (const auto &rb : b.rows) {
            const auto *ra = find_row(a, rb.backend, rb.preset, rb.path);
            if (!ra) continue;
            if (!first) out << ',';
            first = false;
            const bool same_input = (ra->pass_input_bytes == rb.pass_input_bytes) ||
                                    ra->pass_input_bytes == 0 || rb.pass_input_bytes == 0;
            const double dec_a = rb.path == "device" ? ra->device_decode_mb_s : ra->decode_mb_s;
            const double dec_b = rb.path == "device" ? rb.device_decode_mb_s : rb.decode_mb_s;
            out << "{\"backend\":" << quote(rb.backend) << ",\"preset\":" << quote(rb.preset)
                << ",\"path\":" << quote(rb.path)
                << ",\"comparable\":" << (same_input ? "true" : "false")
                << ",\"encode_base_mb_s\":" << ra->encode_mb_s
                << ",\"encode_cand_mb_s\":" << rb.encode_mb_s
                << ",\"encode_ratio\":" << (same_input && ra->encode_mb_s > 0 ? rb.encode_mb_s / ra->encode_mb_s : 0.0)
                << ",\"decode_base_mb_s\":" << dec_a
                << ",\"decode_cand_mb_s\":" << dec_b
                << ",\"decode_ratio\":" << (same_input && dec_a > 0 ? dec_b / dec_a : 0.0)
                << ",\"stored_base_pct\":" << ra->stored_pct
                << ",\"stored_cand_pct\":" << rb.stored_pct << "}";
        }
        out << "]}\n";
        std::cout << out.str();
        return 0;
    }

    auto fmt_speed = [](double mb_s) {
        char buf[32];
        if (mb_s >= 1000.0) std::snprintf(buf, sizeof buf, "%.2f GB/s", mb_s / 1000.0);
        else std::snprintf(buf, sizeof buf, "%.0f MB/s", mb_s);
        return std::string(buf);
    };
    auto fmt_delta = [&](double base, double cand, size_t width = 10) {
        std::string plain = "-";
        const char *col = s.dim;
        if (base > 0 && cand > 0) {
            const double ratio = cand / base;
            char buf[32];
            if (ratio >= 1.995) std::snprintf(buf, sizeof buf, "%.2f%s", ratio, times.c_str());
            else std::snprintf(buf, sizeof buf, "%+.1f%%", (ratio - 1.0) * 100.0);
            plain = buf;
            col = ratio >= 1.05 ? s.ok : (ratio <= 0.95 ? s.warn : s.dim);
        }
        // Pad on visible display width (UTF-8 multiplication sign is 2 bytes, 1 column).
        size_t vis = plain.size();
        if (unicode_glyphs(g) && plain.find("\xc3\x97") != std::string::npos) --vis;
        std::string pad(vis < width ? width - vis : 0, ' ');
        return std::string(col) + plain + s.reset + pad;
    };
    auto hw_line = [&](const char *tag, const std::string &path, const SavedReport &r) {
        std::printf("%s%-10s%s %s%s%s", s.bold, tag, s.reset, path.c_str(), dot.c_str(), r.version.c_str());
        if (!r.cpu.empty()) {
            std::printf("\n           %s (%uC/%uT", r.cpu.c_str(), r.cores, r.logical);
            if (!r.gpu_model.empty()) std::printf(" + %s", r.gpu_model.c_str());
            std::printf(")");
        }
        std::putchar('\n');
    };

    std::printf("%sfulgur bench --compare-reports%s%scorpus v%d\n", s.bold, s.reset, dot.c_str(), a.corpus_version);
    hw_line("Baseline", base_path, a);
    hw_line("Target", cand_path, b);

    auto print_group = [&](const std::string &title, const std::string &be, bool device_only) {
        bool any = false;
        for (const auto &rb : b.rows) {
            if (rb.backend == be && (rb.path == "device") == device_only &&
                find_row(a, rb.backend, rb.preset, rb.path)) {
                any = true;
                break;
            }
        }
        if (!any) return;
        std::printf("\n%s%s%s\n", s.bold, title.c_str(), s.reset);
        std::printf("%s%-9s%-8s  %10s -> %-10s %-10s  %10s -> %-10s %-10s  %s%s\n", s.accent,
                    "preset", "path", "pack A", "pack B", "delta", "dec A", "dec B", "delta", "size", s.reset);
        for (const auto &rb : b.rows) {
            if (rb.backend != be || (rb.path == "device") != device_only) continue;
            const auto *ra = find_row(a, rb.backend, rb.preset, rb.path);
            if (!ra) continue;
            const bool same_input = (ra->pass_input_bytes == rb.pass_input_bytes) ||
                                    ra->pass_input_bytes == 0 || rb.pass_input_bytes == 0;
            const double dec_a = device_only ? ra->device_decode_mb_s : ra->decode_mb_s;
            const double dec_b = device_only ? rb.device_decode_mb_s : rb.decode_mb_s;
            char sz_buf[32];
            if (!same_input) {
                std::snprintf(sz_buf, sizeof sz_buf, "%.1f%% (diff size)", rb.stored_pct);
            } else {
                const double dpp = rb.stored_pct - ra->stored_pct;
                if (std::abs(dpp) < 0.05) std::snprintf(sz_buf, sizeof sz_buf, "%.1f%%", rb.stored_pct);
                else std::snprintf(sz_buf, sizeof sz_buf, "%.1f%% (%+.1f)", rb.stored_pct, dpp);
            }
            const std::string ed = same_input ? fmt_delta(ra->encode_mb_s, rb.encode_mb_s, 10)
                                              : (std::string(s.dim) + "n/a       " + s.reset);
            const std::string dd = same_input ? fmt_delta(dec_a, dec_b, 10)
                                              : (std::string(s.dim) + "n/a       " + s.reset);
            std::printf("%-9s%-8s  %10s -> %-10s %s  %10s -> %-10s %s  %s\n",
                        rb.preset.c_str(), rb.path.c_str(),
                        fmt_speed(ra->encode_mb_s).c_str(), fmt_speed(rb.encode_mb_s).c_str(), ed.c_str(),
                        fmt_speed(dec_a).c_str(), fmt_speed(dec_b).c_str(), dd.c_str(), sz_buf);
        }
    };

    print_group("CPU Host & Streaming", "CPU", false);
    print_group("CUDA Host & Streaming", "CUDA", false);
    print_group("CUDA Resident VRAM", "CUDA", true);

    if (!a.batches.empty() && !b.batches.empty()) {
        std::printf("\n%sCUDA Batched VRAM (FG_LZ)%s\n", s.bold, s.reset);
        std::printf("%s%-9s  %10s -> %-10s %-10s  %10s -> %-10s %-10s%s\n", s.accent,
                    "chunk", "pack A", "pack B", "delta", "dec A", "dec B", "delta", s.reset);
        for (const auto &bb : b.batches) {
            const SavedBatch *ba = nullptr;
            for (const auto &item : a.batches)
                if (item.chunk_bytes == bb.chunk_bytes) { ba = &item; break; }
            if (!ba) continue;
            char ch[32];
            std::snprintf(ch, sizeof ch, "%zu KiB", bb.chunk_bytes / 1024);
            std::printf("%-9s  %10s -> %-10s %s  %10s -> %-10s %s\n",
                        ch,
                        fmt_speed(ba->encode_gb_s * 1000.0).c_str(),
                        fmt_speed(bb.encode_gb_s * 1000.0).c_str(),
                        fmt_delta(ba->encode_gb_s, bb.encode_gb_s, 10).c_str(),
                        fmt_speed(ba->decode_gb_s * 1000.0).c_str(),
                        fmt_speed(bb.decode_gb_s * 1000.0).c_str(),
                        fmt_delta(ba->decode_gb_s, bb.decode_gb_s, 10).c_str());
        }
    }
    return 0;
}
