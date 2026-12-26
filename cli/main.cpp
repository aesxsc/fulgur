#include "benchmark.h"
#include "gpu_worker.h"
#include "json_text.h"
#include "path_glob.h"
#include "term.h"
#include "../src/hybrid.h"
#include "../src/internal.h"
#include "../src/parallelism.h"
#include "fulgur.h"
#ifdef FG_CUDA_DEVICE_API
#include "fulgur_cuda.h"
#include <cuda_runtime_api.h>
#endif
#ifdef FG_ARCHIVE
#include "tar_archive.h"
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#define XXH_INLINE_ALL
#include "../third_party/xxhash/xxhash.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <unistd.h>
#ifdef __linux__
#if __has_include(<linux/fs.h>)
#include <linux/fs.h>
#endif
#include <sys/syscall.h>
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1 << 0)
#endif
#endif
#endif

#include "source_file.h"

namespace fs = std::filesystem;
namespace {
static_assert(std::atomic<int>::is_always_lock_free);
std::atomic<int> interrupted{0};
#ifdef _WIN32
HANDLE stdin_pipe = nullptr, stdout_pipe = nullptr;
std::atomic<HANDLE> active_stdin_pipe{nullptr}, active_stdout_pipe{nullptr};

void cancel_pipe(const std::atomic<HANDLE> &active) {
    // An operation may submit a request after the first cancellation attempt.
    while (const HANDLE pipe = active.load()) {
        if (!CancelIoEx(pipe, nullptr) && GetLastError() != ERROR_NOT_FOUND) break;
        Sleep(1);
    }
}

BOOL WINAPI on_console_interrupt(DWORD event) {
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) return FALSE;
    interrupted.store(SIGINT);
    cancel_pipe(active_stdin_pipe);
    cancel_pipe(active_stdout_pipe);
    return TRUE;
}

HANDLE pipe_handle(int fd) {
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    return GetFileType(handle) == FILE_TYPE_PIPE ? handle : nullptr;
}

size_t write_stdout_pipe(const void *data, size_t size, std::error_code &error) {
    // Write codec buffers directly so no pending CRT flush can block after cancellation.
    active_stdout_pipe.store(stdout_pipe);
    const auto *bytes = static_cast<const unsigned char *>(data);
    size_t written = 0;
    while (written < size && !interrupted) {
        const auto batch = static_cast<DWORD>(std::min<size_t>(size - written, MAXDWORD));
        DWORD count = 0;
        if (!WriteFile(stdout_pipe, bytes + written, batch, &count, nullptr)) {
            error.assign(static_cast<int>(GetLastError()), std::system_category());
            break;
        }
        if (!count) {
            error = std::make_error_code(std::errc::io_error);
            break;
        }
        written += count;
    }
    active_stdout_pipe.store(nullptr);
    return written;
}
#else
bool stdout_pipe = false;

// A signal can arrive on another thread or just before the blocking
// write enters the kernel. In either case there may never be an EINTR.
// Binary stdout has no staged file and excludes source removal. Pair
// these sequentially consistent operations with the writer's entry check.
std::atomic<int> writing_pipe{0};
void on_interrupt(int signum) {
    interrupted.store(signum);
    if (writing_pipe.load()) {
        constexpr char message[] = "fulgur: interrupted\n";
        pollfd err{STDERR_FILENO, POLLOUT, 0};
        if (poll(&err, 1, 0) > 0 && (err.revents & POLLOUT)) {
            const auto ignored = write(STDERR_FILENO, message, sizeof(message) - 1);
            (void)ignored;
        }
        _exit(128 + signum);
    }
}
void on_listing_interrupt(int signum) {
    // A listing owns no staged output. Exiting here releases a blocked stdout
    // writer even if the signal arrived in a different thread.
    _exit(128 + signum);
}

size_t write_stdout_pipe(const void *data, size_t size, std::error_code &error) {
    writing_pipe.store(1);
    const auto *bytes = static_cast<const unsigned char *>(data);
    size_t written = 0;
    while (written < size && !interrupted) {
        const auto count = write(STDOUT_FILENO, bytes + written, size - written);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            error = count < 0 ? std::error_code(errno, std::generic_category())
                              : std::make_error_code(std::errc::io_error);
            break;
        }
        written += static_cast<size_t>(count);
    }
    writing_pipe.store(0);
    return written;
}
#endif

struct Options {
    bool decode = false, stdout_output = false, force = false, verbose = false, quiet = false;
    std::string color = "auto";
    bool sfx = false;
    std::string stub;
#ifndef _WIN32
    mode_t sfx_mode = 0700;
#endif
    bool archive = false, extract = false, list = false, test = false, info = false;
    std::optional<bool> stream_checksum;
    std::optional<bool> daemon;
    bool verify = false, sync_output = false, json = false, jsonl = false, remove_source = false, keep_source = false;
    std::string progress = "auto";
    bool recursive = false, to_stdout = false, symlinks = false, dereference = false;
    unsigned strip_components = 0;
    unsigned threads = 0;
    uint64_t memlimit = 0, vram_limit = 0;
    bool explicit_memlimit = false, explicit_vram_limit = false;
    int device = -1;
    fg_backend backend = FG_BACKEND_AUTO;
    fg_preset preset = FG_HIGH;
    std::string output, output_dir_flat;
    std::vector<std::string> inputs;
    std::vector<std::string> includes, excludes;

    bool filtered() const { return !includes.empty() || !excludes.empty(); }
};

fg_term::Style out_style, err_style;
fg_term::Glyphs out_glyphs, err_glyphs;
fg_term::Caps out_caps, err_caps;
bool live_progress = false;

bool terminal(FILE *stream) { return fg_term::stream_tty(stream); }

bool glyph_unicode(const fg_term::Glyphs &g) {
    return static_cast<unsigned char>(g.arrow[0]) >= 0x80;
}

std::string comma_uint(uint64_t value) {
    std::string digits = std::to_string(value), out;
    out.reserve(digits.size() + digits.size() / 3);
    const size_t first = digits.size() % 3 ? digits.size() % 3 : 3;
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i >= first && (i - first) % 3 == 0) out.push_back(',');
        out.push_back(digits[i]);
    }
    return out;
}

std::string si_bytes(uint64_t value) {
    if (value < 1000) return std::to_string(value) + " B";
    static constexpr const char *units[] = {"kB", "MB", "GB", "TB", "PB", "EB"};
    double scaled = double(value);
    int unit = -1;
    while (scaled >= 1000.0 && unit + 1 < 6) {
        scaled /= 1000.0;
        ++unit;
    }
    const int decimals = scaled < 10.0 ? 2 : scaled < 100.0 ? 1 : 0;
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.*f %s", decimals, scaled, units[unit]);
    return buf;
}

std::string si_rate(double mbps) {
    if (!(mbps > 0)) return "0 MB/s";
    char buf[48];
    if (mbps >= 1000.0)
        std::snprintf(buf, sizeof buf, "%.2f GB/s", mbps / 1000.0);
    else
        std::snprintf(buf, sizeof buf, "%.0f MB/s", mbps);
    return buf;
}

size_t display_width(std::string_view text) {
    size_t count = 0;
    for (unsigned char c : text)
        if ((c & 0xc0) != 0x80) ++count;
    return count;
}

std::string truncate_middle(const std::string &text, size_t max_width, const char *ellipsis) {
    const size_t width = display_width(text);
    if (width <= max_width) return text;
    const size_t ell_width = display_width(ellipsis);
    if (max_width <= ell_width + 1) {
        std::string out;
        size_t seen = 0;
        for (unsigned char c : text) {
            if ((c & 0xc0) == 0x80) continue;
            if (seen >= max_width) break;
            ++seen;
        }
        size_t bytes = 0, seen2 = 0;
        for (char c : text) {
            if ((static_cast<unsigned char>(c) & 0xc0) == 0x80) {
                ++bytes;
                continue;
            }
            if (seen2 >= max_width) break;
            ++seen2;
            ++bytes;
        }
        return text.substr(0, bytes);
    }
    const size_t left = (max_width - ell_width) / 2;
    const size_t right = max_width - ell_width - left;
    // Extract by code point offsets for both ends.
    std::string head, tail;
    size_t cp = 0;
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t len = 1;
        if ((c & 0xe0) == 0xc0) len = 2;
        else if ((c & 0xf0) == 0xe0) len = 3;
        else if ((c & 0xf8) == 0xf0) len = 4;
        if (len > text.size() - i) len = 1;
        if (cp < left) head.append(text, i, len);
        ++cp;
        i += len;
    }
    const size_t total = cp;
    cp = 0;
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t len = 1;
        if ((c & 0xe0) == 0xc0) len = 2;
        else if ((c & 0xf0) == 0xe0) len = 3;
        else if ((c & 0xf8) == 0xf0) len = 4;
        if (len > text.size() - i) len = 1;
        if (cp >= total - right) tail.append(text, i, len);
        ++cp;
        i += len;
    }
    return head + ellipsis + tail;
}

int edit_distance(std::string_view a, std::string_view b) {
    const size_t n = a.size(), m = b.size();
    std::vector<std::vector<int>> d(n + 1, std::vector<int>(m + 1, 0));
    for (size_t i = 0; i <= n; ++i) d[i][0] = int(i);
    for (size_t j = 0; j <= m; ++j) d[0][j] = int(j);
    for (size_t i = 1; i <= n; ++i)
        for (size_t j = 1; j <= m; ++j) {
            const int cost = a[i - 1] == b[j - 1] ? 0 : 1;
            d[i][j] = std::min({d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost});
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1])
                d[i][j] = std::min(d[i][j], d[i - 2][j - 2] + cost);
        }
    return d[n][m];
}

template<size_t N>
std::string closest_match(std::string_view value, const std::array<const char *, N> &table,
                          size_t offset = 0) {
    int best = 3;
    std::string match;
    for (const char *candidate : table) {
        const std::string_view name(candidate + offset);
        const int distance = edit_distance(value, name);
        if (distance < best) {
            best = distance;
            match = std::string(name);
        }
    }
    return best <= 2 ? match : std::string();
}

struct Digest {
    XXH3_state_t state{};
    Digest() { reset(); }
    void reset() { XXH3_128bits_reset(&state); }
    void add(const void *data, size_t size) { XXH3_128bits_update(&state, data, size); }
    XXH128_hash_t value() const { return XXH3_128bits_digest(&state); }
};

struct FileIO {
    uint64_t limit = UINT64_MAX;
    Digest *digest = nullptr;
    FILE *input = nullptr, *output = nullptr;
    size_t input_bytes = 0, output_bytes = 0;
    uint64_t total_input_bytes = 0;
    // Optional checksum envelope followed by stream header and first raw length.
    std::array<unsigned char, 8 + 8 + 4> prefix{};
    size_t prefix_offset = 0, prefix_size = 0;
    const unsigned char *prefetch = nullptr;
    size_t prefetch_offset = 0, prefetch_size = 0;
    const char *progress_label = nullptr;
    std::string progress_name;
    std::array<unsigned char, 5> sniff{};
    size_t sniff_size = 0;
    double last_rate = 0;
    bool rate_stable = true;
    bool progress_shown = false;
    std::chrono::steady_clock::time_point start_time{};
    std::chrono::steady_clock::time_point next_progress{};
    std::error_code read_error, write_error;
};

void clear_progress(FileIO &io) {
    if (io.progress_shown) {
        std::fputs("\r\033[K", stderr);
        std::fflush(stderr);
        io.progress_shown = false;
    }
}

void emit_progress(FileIO &io, bool archive_mode) {
    if (!err_caps.progress) return;
    const auto now = std::chrono::steady_clock::now();
    if (now < io.next_progress) return;
    const double secs = std::chrono::duration<double>(now - io.start_time).count();
    const double bytes = double(archive_mode ? io.output_bytes : io.input_bytes);
    const double mbps = secs > 0 ? bytes / secs / 1e6 : 0;
    if (io.last_rate > 0)
        io.rate_stable = std::abs(mbps - io.last_rate) <= 0.25 * std::max(mbps, io.last_rate);
    io.last_rate = mbps;
    const bool known = io.total_input_bytes > 0;
    const bool unicode = glyph_unicode(err_glyphs);
    const unsigned columns = std::max(20u, err_caps.columns);
    const std::string verb = io.progress_label ? io.progress_label : "working";
    std::string name = io.progress_name.empty() ? std::string("-") : io.progress_name;
    name = truncate_middle(name, 24, err_glyphs.ellipsis);

    const double fraction = known ? std::clamp(bytes / double(io.total_input_bytes), 0.0, 1.0)
                                  : 0.0;
    const unsigned pct = static_cast<unsigned>(fraction * 100.0 + 0.5);
    std::string pct_text = std::to_string(pct) + "%";
    std::string size_text = si_bytes(static_cast<uint64_t>(bytes)) + " / " +
                            si_bytes(io.total_input_bytes);
    std::string rate_text = si_rate(mbps);
    std::string eta_text;
    if (known && secs >= 2.0 && io.rate_stable && mbps > 0) {
        const double remaining = std::max(0.0, double(io.total_input_bytes) - bytes) / (mbps * 1e6);
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.1f s left", remaining);
        eta_text = buf;
    }
    std::string indeterminate_text = si_bytes(static_cast<uint64_t>(bytes)) +
                                     (archive_mode ? " written" : " read");
    std::string elapsed_text;
    if (!known) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.1f s", secs);
        elapsed_text = buf;
    }
    const char *spin;
    if (unicode) {
        static constexpr const char *frames[] = {
            "\xe2\xa0\x8b", "\xe2\xa0\x99", "\xe2\xa0\xb9", "\xe2\xa0\xb8",
            "\xe2\xa0\xbc", "\xe2\xa0\xb4", "\xe2\xa0\xa6", "\xe2\xa0\xa7",
            "\xe2\xa0\x87", "\xe2\xa0\x8f"};
        spin = frames[static_cast<unsigned>(secs * 10) % 10];
    } else {
        static constexpr const char *ascii_frames[] = {"|", "/", "-", "\\"};
        spin = ascii_frames[static_cast<unsigned>(secs * 10) % 4];
    }

    bool show_bar = known && columns >= 60;
    bool show_eta = known && !eta_text.empty() && columns >= 60;
    bool show_rate = true;
    bool show_size = true;
    bool show_pct = known;
    unsigned bar_width = show_bar ? 20u : 0u;
    const size_t prefix_width = 11;
    const std::string dot = err_glyphs.dot;

    auto bar_total = [&]() -> size_t {
        if (!show_bar) return 0;
        return unicode ? bar_width : bar_width + 2;
    };
    auto visible_length = [&]() -> size_t {
        size_t total = prefix_width + display_width(name) + 2;
        bool first = true;
        auto add = [&](size_t len) {
            if (!len) return;
            if (!first) total += 2;
            total += len;
            first = false;
        };
        if (show_bar) add(bar_total());
        if (known) {
            if (show_pct) add(display_width(pct_text));
            if (show_size) add(display_width(size_text));
        } else {
            add(display_width(indeterminate_text) + 2);
        }
        if (show_rate) add(display_width(rate_text));
        if (!known) add(display_width(elapsed_text));
        if (show_eta) add(display_width(eta_text));
        return total;
    };

    if (columns < 60) {
        show_bar = false;
        show_eta = false;
    }
    while (visible_length() > columns) {
        if (show_eta) { show_eta = false; continue; }
        if (show_rate) { show_rate = false; continue; }
        if (known && show_size) { show_size = false; continue; }
        if (show_bar) {
            if (bar_width > 6) { bar_width = std::max(6u, bar_width - 4); continue; }
            show_bar = false;
            continue;
        }
        if (known && show_pct) { show_pct = false; continue; }
        if (!known && !elapsed_text.empty()) { elapsed_text.clear(); continue; }
        if (display_width(name) > 4) {
            name = truncate_middle(name, std::max<size_t>(1, display_width(name) - 1),
                                   err_glyphs.ellipsis);
            continue;
        }
        break;
    }

    std::string out;
    out.reserve(256);
    out += '\r';
    out += ' ';
    out += err_style.accent;
    out += verb;
    if (verb.size() < 8) out.append(8 - verb.size(), ' ');
    out += err_style.reset;
    out += "  ";
    out += name;
    out += "  ";
    bool first = true;
    auto sep = [&] {
        if (!first) out += "  ";
        first = false;
    };
    if (show_bar) {
        sep();
        const unsigned filled = static_cast<unsigned>(fraction * bar_width + 0.5);
        if (unicode) {
            out += err_style.accent;
            for (unsigned i = 0; i < filled; ++i) out += err_glyphs.bar_full;
            out += err_style.dim;
            for (unsigned i = filled; i < bar_width; ++i) out += err_glyphs.bar_empty;
            out += err_style.reset;
        } else {
            out += '[';
            out += err_style.accent;
            for (unsigned i = 0; i < filled; ++i) out += '#';
            out += err_style.dim;
            for (unsigned i = filled; i < bar_width; ++i) out += '.';
            out += err_style.reset;
            out += ']';
        }
    }
    if (known) {
        if (show_pct) { sep(); out += pct_text; }
        if (show_size) { sep(); out += size_text; }
    } else {
        sep();
        out += spin;
        out += ' ';
        out += indeterminate_text;
    }
    if (show_rate) { sep(); out += rate_text; }
    if (!known && !elapsed_text.empty()) { sep(); out += elapsed_text; }
    if (show_eta) { sep(); out += eta_text; }
    out += "\033[K";
    std::fwrite(out.data(), 1, out.size(), stderr);
    std::fflush(stderr);
    io.progress_shown = true;
    io.next_progress = now + std::chrono::milliseconds(100);
}

std::error_code stdio_error() {
    return errno ? std::error_code(errno, std::generic_category())
                 : std::make_error_code(std::errc::io_error);
}

bool interactive_stderr() { return terminal(stderr); }

bool redirected_stdin() {
#ifdef _WIN32
    const int fd = _fileno(stdin);
    if (fd < 0) return false;
    const DWORD type = GetFileType(reinterpret_cast<HANDLE>(_get_osfhandle(fd)));
    return type == FILE_TYPE_PIPE || type == FILE_TYPE_DISK;
#else
    struct stat info{};
    return fstat(STDIN_FILENO, &info) == 0 && (S_ISFIFO(info.st_mode) || S_ISREG(info.st_mode));
#endif
}

#ifdef _WIN32
const HANDLE invalid_input_handle = INVALID_HANDLE_VALUE;

HANDLE input_handle(FILE *input) {
    if (!input) return invalid_input_handle;
    const int fd = _fileno(input);
    if (fd < 0) return invalid_input_handle;
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    return GetFileType(handle) == FILE_TYPE_DISK ? handle : invalid_input_handle;
}

int64_t stdin_position() { return _ftelli64(stdin); }
#else
constexpr int invalid_input_handle = -1;

int input_handle(FILE *input) { return input ? fileno(input) : invalid_input_handle; }
int64_t stdin_position() { return ftello(stdin); }
#endif

uint64_t remaining_file_size(const fg_cli::SourceFileInfo &info, int64_t position) {
    return info.size() - std::min(info.size(), static_cast<uint64_t>(position));
}

fg_status read_input(FileIO &io, void *dst, size_t capacity, size_t *count) {
#ifdef _WIN32
    const bool pipe = stdin_pipe && io.input == stdin;
    // The handler must see the pipe if interruption races with starting the read.
    if (pipe) active_stdin_pipe.store(stdin_pipe);
#endif
    capacity = std::min<uint64_t>(capacity, io.limit - io.input_bytes);
    const uint64_t before = io.input_bytes;
    *count = interrupted ? 0 : std::fread(dst, 1, capacity, io.input);
    if (std::ferror(io.input)) io.read_error = stdio_error();
    if (before < io.sniff.size() && *count) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(
            io.sniff.size() - before, *count));
        std::memcpy(io.sniff.data() + before, dst, take);
        io.sniff_size = std::max(io.sniff_size, static_cast<size_t>(before) + take);
    }
#ifdef _WIN32
    if (pipe) active_stdin_pipe.store(nullptr);
#endif
    io.input_bytes += *count;
    if (io.progress_label) {
        emit_progress(io, false);
    }
    return interrupted || io.read_error ? FG_IO_ERROR : FG_OK;
}

fg_status read_file(void *user, void *dst, size_t capacity, size_t *count) {
    auto &io = *static_cast<FileIO *>(user);
    if (io.read_error) return FG_IO_ERROR;
    if (io.prefix_offset < io.prefix_size && !interrupted) {
        *count = std::min(capacity, io.prefix_size - io.prefix_offset);
        std::memcpy(dst, io.prefix.data() + io.prefix_offset, *count);
        io.prefix_offset += *count;
        return FG_OK;
    }
    if (io.prefetch_offset < io.prefetch_size && !interrupted) {
        const size_t avail = static_cast<size_t>(std::min<uint64_t>(
            std::min(capacity, io.prefetch_size - io.prefetch_offset), io.limit - io.input_bytes));
        const uint64_t before = io.input_bytes;
        std::memcpy(dst, io.prefetch + io.prefetch_offset, avail);
        io.prefetch_offset += avail;
        if (before < io.sniff.size() && avail) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(
                io.sniff.size() - before, avail));
            std::memcpy(io.sniff.data() + before, dst, take);
            io.sniff_size = std::max(io.sniff_size, static_cast<size_t>(before) + take);
        }
        io.input_bytes += avail;
        *count = avail;
        if (io.progress_label) emit_progress(io, false);
        return interrupted ? FG_IO_ERROR : FG_OK;
    }
    return read_input(io, dst, capacity, count);
}

auto stream_decoder(FileIO &io) {
    if (io.total_input_bytes == 0 || io.total_input_bytes >= (2u << 20))
        return fg_decompress_stream_pipelined;
    if (io.total_input_bytes < (256u << 10)) return fg_decompress_stream;

    // Only v10 has sufficiently short restart ranges to justify early
    // worker allocation. Extend any archive probe without seeking. The
    // decoder still validates the entire header through read_file.
    size_t got;
    if (read_input(io, io.prefix.data() + io.prefix_size,
                   io.prefix.size() - io.prefix_size, &got) != FG_OK)
        return fg_decompress_stream;
    io.prefix_size += got;
    const auto *p = io.prefix.data();
    const size_t offset = io.prefix_size >= 4 && !std::memcmp(p, "FGIC", 4) ? 8 : 0;
    if (io.prefix_size < offset + 12 || std::memcmp(p + offset, "FULG", 4) ||
        p[offset + 4] != 10) return fg_decompress_stream;

    // A large first record signals grouped coding. Small literal tiles
    // usually cost less to restore serially than to stage for workers.
    const auto *raw = p + offset + 8;
    const bool grouped = raw[2] || raw[3]; // little-endian length >= 64 KiB
    return grouped ? fg_decompress_stream_pipelined : fg_decompress_stream;
}

fg_status write_file(void *user, const void *src, size_t size) {
    if (interrupted) return FG_IO_ERROR;
    auto &io = *static_cast<FileIO *>(user);
    size_t count;
    if (stdout_pipe && io.output == stdout) {
        count = write_stdout_pipe(src, size, io.write_error);
    } else {
        count = std::fwrite(src, 1, size, io.output);
        if (count != size) io.write_error = stdio_error();
    }
    if (io.digest) io.digest->add(src, count);
    io.output_bytes += count;
    if (io.progress_label) {
        emit_progress(io, !io.input);
    }
    return count == size ? FG_OK : FG_IO_ERROR;
}

fs::path argument_path(const std::string &name) {
#ifdef _WIN32
    return fs::u8path(name);
#else
    return fs::path(name);
#endif
}

#ifdef FG_CUDA
std::optional<uintmax_t> regular_input_size(const std::string &name) {
    if (name != "-") {
        std::error_code error;
        const auto path = argument_path(name);
        if (!fs::is_regular_file(path, error)) return std::nullopt;
        const auto size = fs::file_size(path, error);
        if (error) return std::nullopt;
        return size;
    }

    fg_cli::SourceFileInfo info;
    const auto handle = input_handle(stdin);
    if (handle == invalid_input_handle || info.query(handle) || !info.regular())
        return std::nullopt;
    const auto offset = stdin_position();
    if (offset < 0) return std::nullopt;
    return remaining_file_size(info, offset);
}

void prefer_short_cuda_queue() {
    // Use two connections for CLI streaming to reduce cold
    // driver queue setup unless the user already chose a queue count.
#ifdef _WIN32
    if (GetEnvironmentVariableW(L"CUDA_DEVICE_MAX_CONNECTIONS", nullptr, 0) == 0 &&
        GetLastError() == ERROR_ENVVAR_NOT_FOUND)
        _putenv_s("CUDA_DEVICE_MAX_CONNECTIONS", "2");
#else
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "2", 0);
#endif
}
#endif

fs::path executable_path();

bool env_truthy(const char *name) {
    const char *v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
}

bool parse_byte_limit(std::string_view text, uint64_t &out) {
    if (text.empty()) return false;
    size_t digits = 0;
    while (digits < text.size() && text[digits] >= '0' && text[digits] <= '9') ++digits;
    if (digits == 0) return false;
    uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + digits, value);
    if (parsed.ec != std::errc() || parsed.ptr != text.data() + digits) return false;
    std::string suffix(text.substr(digits));
    for (char &c : suffix)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    uint64_t mult = 1;
    if (suffix.empty() || suffix == "b") mult = 1;
    else if (suffix == "k" || suffix == "kb" || suffix == "kib") mult = 1ULL << 10;
    else if (suffix == "m" || suffix == "mb" || suffix == "mib") mult = 1ULL << 20;
    else if (suffix == "g" || suffix == "gb" || suffix == "gib") mult = 1ULL << 30;
    else if (suffix == "t" || suffix == "tb" || suffix == "tib") mult = 1ULL << 40;
    else return false;
    if (value > UINT64_MAX / mult) return false;
    out = value * mult;
    return true;
}

fg_worker::DaemonPolicy worker_policy(const Options &opt) {
#if defined(FG_CLI_RETRY_TEST) || !defined(__linux__) || !defined(FG_CUDA)
    (void)opt;
    return fg_worker::DaemonPolicy::Disabled;
#else
    // The session key includes FULGUR_THREADS, but a per-invocation -T
    // only changes this process. Keep explicit limits local across exec.
    if (opt.threads || opt.explicit_memlimit || opt.explicit_vram_limit)
        return fg_worker::DaemonPolicy::Disabled;
    if (opt.daemon.has_value())
        return *opt.daemon ? fg_worker::DaemonPolicy::Auto
                           : fg_worker::DaemonPolicy::Disabled;
    const char *env = std::getenv("FULGUR_GPU_SESSION");
    if (!env || !*env) env = std::getenv("FULGUR_DAEMON");
    if (env && *env) {
        if (!std::strcmp(env, "0") || !std::strcmp(env, "false") || !std::strcmp(env, "off"))
            return fg_worker::DaemonPolicy::Disabled;
        if (!std::strcmp(env, "1") || !std::strcmp(env, "true") || !std::strcmp(env, "on"))
            return fg_worker::DaemonPolicy::Auto;
    }
    // Avoid leaving a lingering background GPU session holding VRAM on shared
    // CI, Kubernetes, or Slurm compute nodes unless explicitly opted in.
    if (env_truthy("CI") || env_truthy("KUBERNETES_SERVICE_HOST") || env_truthy("SLURM_JOB_ID"))
        return fg_worker::DaemonPolicy::Disabled;
    return fg_worker::DaemonPolicy::Auto;
#endif
}

std::optional<uintmax_t> explicit_auto_limit_bytes() {
    const char *override = std::getenv("FULGUR_AUTO_LIMIT_MIB");
    if (!override || !*override) return std::nullopt;
    uintmax_t mib = 0;
    for (const char *p = override; *p; ++p) {
        if (*p < '0' || *p > '9') return std::nullopt;
        mib = mib * 10u + uintmax_t(*p - '0');
        if (mib > (1u << 20)) return std::nullopt;
    }
    return mib << 20;
}

uint64_t quick_dir_size_hint(const std::vector<fs::path> &inputs) {
    constexpr size_t max_entries = 32768;
    constexpr uint64_t cap_bytes = 512ULL << 20;
    uint64_t total = 0;
    size_t entries = 0;
    std::error_code ec;
    for (const auto &root : inputs) {
        const auto st = fs::symlink_status(root, ec);
        if (ec) continue;
        if (fs::is_regular_file(st)) {
            const auto sz = fs::file_size(root, ec);
            if (!ec) total += sz;
            if (total >= cap_bytes) return cap_bytes;
            continue;
        }
        if (!fs::is_directory(st)) continue;
        fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
        fs::recursive_directory_iterator end;
        for (; !ec && it != end && entries < max_entries && total < cap_bytes; it.increment(ec)) {
            ++entries;
            std::error_code fec;
            if (it->is_regular_file(fec)) {
                const auto sz = it->file_size(fec);
                if (!fec) total += sz;
            }
        }
        if (total >= cap_bytes || entries >= max_entries) break;
    }
    return std::min(total, cap_bytes);
}

fg_backend compression_backend(const Options &opt) {
#ifdef FG_CUDA
    if (opt.backend == FG_BACKEND_AUTO && !opt.archive && opt.preset != FG_EXTREME) {
        // Cold CUDA startup takes more input to amortize at LZ on wide CPUs.
        // When a compatible resident GPU worker is already warm, the startup cost
        // drops to a few milliseconds and GPU wins much earlier.
        const bool wide = fg::available_threads() >= 16;
        const bool warm_worker = worker_policy(opt) != fg_worker::DaemonPolicy::Disabled &&
                                 fg_worker::is_running(executable_path(), opt.device);
        uintmax_t remaining;
        if (warm_worker) {
            remaining = (wide ? 32u : 8u) << 20;
            if (opt.preset == FG_LZ) remaining = (wide ? 128u : 32u) << 20;
            if (opt.preset == FG_HIGH) remaining = (wide ? 16u : 4u) << 20;
        } else {
            remaining = (wide ? 256u : 32u) << 20;
            if (opt.preset == FG_LZ) remaining = (wide ? 1024u : 64u) << 20;
            if (opt.preset == FG_HIGH && !wide) remaining = 4u << 20;
        }
        if (const auto limit = explicit_auto_limit_bytes()) remaining = *limit;
        for (const auto &input : opt.inputs) {
            const auto size = regular_input_size(input);
            if (!size || *size > remaining) return FG_BACKEND_AUTO;
            remaining -= *size;
        }
        return FG_BACKEND_CPU;
    }
#endif
    return opt.backend;
}

FILE *open_input(const fs::path &path) {
#ifdef _WIN32
    return _wfopen(path.c_str(), L"rb");
#else
    return std::fopen(path.c_str(), "rb");
#endif
}

FILE *open_new_output(const fs::path &path) {
#ifdef _WIN32
    return _wfopen(path.c_str(), L"wbx");
#else
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (fd < 0) return nullptr;
    FILE *stream = ::fdopen(fd, "wb");
    if (!stream) {
        const int error = errno;
        ::close(fd);
        ::unlink(path.c_str());
        errno = error;
    }
    return stream;
#endif
}

#ifdef _WIN32
struct FileIdentity {
    uint64_t volume = 0;
    std::array<unsigned char, 16> index{};
    bool extended = false;

    bool operator<(const FileIdentity &other) const {
        if (volume != other.volume) return volume < other.volume;
        if (extended != other.extended) return extended < other.extended;
        return index < other.index;
    }
    bool operator==(const FileIdentity &other) const {
        return volume == other.volume && extended == other.extended && index == other.index;
    }
};

HANDLE open_attributes(const fs::path &path) {
    return CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                       FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                       nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
}

bool extended_identity(HANDLE handle, FileIdentity &identity) {
    FILE_ID_INFO info{};
    const FILE_ID_128 empty_id{};
    if (!GetFileInformationByHandleEx(handle, FileIdInfo, &info, sizeof(info)) ||
        std::memcmp(info.FileId.Identifier, empty_id.Identifier, sizeof(info.FileId.Identifier)) == 0)
        return false;
    identity.volume = info.VolumeSerialNumber;
    std::memcpy(identity.index.data(), info.FileId.Identifier, identity.index.size());
    identity.extended = true;
    return true;
}

bool legacy_identity(HANDLE handle, FileIdentity &identity) {
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(handle, &info) || (!info.nFileIndexHigh && !info.nFileIndexLow))
        return false;
    identity = {};
    identity.volume = info.dwVolumeSerialNumber;
    std::memcpy(identity.index.data(), &info.nFileIndexHigh, sizeof(info.nFileIndexHigh));
    std::memcpy(identity.index.data() + sizeof(info.nFileIndexHigh), &info.nFileIndexLow,
                sizeof(info.nFileIndexLow));
    return true;
}

std::optional<FileIdentity> file_identity(const fs::path &path) {
    const HANDLE handle = open_attributes(path);
    if (handle == INVALID_HANDLE_VALUE) return std::nullopt;
    FileIdentity result;
    const bool found = extended_identity(handle, result) || legacy_identity(handle, result);
    CloseHandle(handle);
    if (found) return result;
    return std::nullopt;
}
std::optional<FileIdentity> file_identity_fd(FILE *stream) {
    if (!stream) return std::nullopt;
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stream)));
    if (handle == INVALID_HANDLE_VALUE) return std::nullopt;
    FileIdentity result;
    if (extended_identity(handle, result) || legacy_identity(handle, result)) return result;
    return std::nullopt;
}
std::optional<FileIdentity> file_identity_nofollow(const fs::path &path) {
    const DWORD attrs = GetFileAttributesW(path.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT))
        return std::nullopt;
    return file_identity(path);
}
#else
using FileIdentity = std::pair<dev_t, ino_t>;

std::optional<FileIdentity> file_identity(const fs::path &path) {
    struct stat info;
    if (::stat(path.c_str(), &info) == 0)
        return FileIdentity{info.st_dev, info.st_ino};
    return std::nullopt;
}
std::optional<FileIdentity> file_identity_fd(FILE *stream) {
    if (!stream) return std::nullopt;
    struct stat info;
    if (::fstat(fileno(stream), &info) == 0)
        return FileIdentity{info.st_dev, info.st_ino};
    return std::nullopt;
}
std::optional<FileIdentity> file_identity_nofollow(const fs::path &path) {
    struct stat info;
    if (::lstat(path.c_str(), &info) == 0 && !S_ISLNK(info.st_mode))
        return FileIdentity{info.st_dev, info.st_ino};
    return std::nullopt;
}
#endif

bool input_matches_file(FILE *stream, const fs::path &path) {
#ifdef _WIN32
    const auto input = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stream)));
    if (GetFileType(input) != FILE_TYPE_DISK) return false;
    const HANDLE target = open_attributes(path);
    if (target == INVALID_HANDLE_VALUE) return false;
    FileIdentity a, b;
    const bool equal = extended_identity(input, a) && extended_identity(target, b)
                           ? a == b
                           : legacy_identity(input, a) && legacy_identity(target, b) && a == b;
    CloseHandle(target);
    return equal;
#else
    struct stat input;
    return ::fstat(fileno(stream), &input) == 0 && S_ISREG(input.st_mode) &&
           file_identity(path) == FileIdentity{input.st_dev, input.st_ino};
#endif
}

struct CloseFile {
#ifndef _WIN32
    // A caller-supplied stdio buffer must live through fclose, even when
    // archive detection transfers ownership to the extraction path.
    std::unique_ptr<char[]> buffer;
#endif
    void operator()(FILE *file) const noexcept { std::fclose(file); }
};
using OpenFile = std::unique_ptr<FILE, CloseFile>;

OpenFile open_decode_input(const fs::path &path) {
    OpenFile input(open_input(path));
#ifndef _WIN32
    // Coalesce short record reads before any prefix probing. Keep default
    // buffering for pipes, small files and allocation failures.
    fg_cli::SourceFileInfo info;
    if (input && !info.query(fileno(input.get())) && info.regular() && info.size() >= (2u << 20)) {
        constexpr size_t size = 128u << 10;
        auto &buffer = input.get_deleter().buffer;
        buffer.reset(new (std::nothrow) char[size]);
        if (buffer) std::setvbuf(input.get(), buffer.get(), _IOFBF, size);
    }
#endif
    return input;
}

class Staging {
    const bool directory;

public:
    explicit Staging(bool directory) : directory(directory) {}
    Staging(const Staging &) = delete;
    Staging &operator=(const Staging &) = delete;

    fs::path path;
    bool owned = false;

    ~Staging() {
        if (!owned) return;
        std::error_code ignored;
        if (!directory) {
            fs::remove(path, ignored);
            return;
        }
        try {
            fs::remove_all(path, ignored);
        } catch (...) {
            // Directory traversal can throw even during cleanup of another error.
        }
    }
};

FILE *create_staged_output(const fs::path &target, fs::path &temp) {
    static std::atomic<unsigned long long> next{0};
#ifdef _WIN32
    const auto pid = GetCurrentProcessId();
#else
    const auto pid = getpid();
#endif
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto parent = target.parent_path();
    const auto prefix = ".fulgur-" + std::to_string(pid) + "-" + std::to_string(stamp) + "-";
    for (unsigned attempt = 0; attempt < 16; ++attempt) {
        const auto sequence = next.fetch_add(1, std::memory_order_relaxed);
        temp = parent / (prefix + std::to_string(sequence) + ".tmp");
        if (auto *file = open_new_output(temp)) return file;
        if (errno != EEXIST) break;
    }
    return nullptr;
}

std::string last_error_message;

void path_error(const fs::path &path, const char *message, std::error_code error = {},
                const char *hint = nullptr) {
    last_error_message = message;
    if (error) {
        last_error_message += ": ";
        last_error_message += error.message();
    }
    const auto utf8 = path.u8string();
    std::fprintf(stderr, "fulgur: %serror:%s %s: %s%s%s\n", err_style.error, err_style.reset,
                 reinterpret_cast<const char *>(utf8.c_str()),
                 message, error ? ": " : "", error ? error.message().c_str() : "");
    if (hint && *hint) std::fprintf(stderr, "  hint: %s\n", hint);
}

std::string json_failure(const std::string &path, const std::string &error) {
    std::string out = "{\"path\":\"" + fg_cli::json_escape(path) + "\",\"ok\":false";
    if (!error.empty()) out += ",\"error\":\"" + fg_cli::json_escape(error) + "\"";
    out += "}";
    return out;
}

bool finish_stdout_report() {
    std::error_code error;
    if (std::ferror(stdout)) error = std::make_error_code(std::errc::io_error);
    else if (std::fflush(stdout) != 0) error = stdio_error();
    if (error) path_error("stdout", "cannot write standard output", error);
    return !error;
}

bool seek_input(FileIO &io, int64_t position) {
#ifdef _WIN32
    const int result = _fseeki64(io.input, position, SEEK_SET);
#else
    const int result = fseeko(io.input, position, SEEK_SET);
#endif
    if (result == 0) return true;
    io.read_error = stdio_error();
    return false;
}

#ifdef _WIN32
constexpr auto sfx_suffix = ".exe";
#else
constexpr auto sfx_suffix = ".run";
#endif

fs::path executable_path() {
#ifdef _WIN32
    std::wstring path(32768, 0);
    const auto n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
    if (!n || n >= path.size()) return {};
    path.resize(n);
    return path;
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> path(size);
    if (_NSGetExecutablePath(path.data(), &size)) return {};
    return path.data();
#elif defined(__linux__)
    return "/proc/self/exe";
#else
    return {};
#endif
}

bool safe_sfx_name(const std::string &name) {
    if (name.empty() || name.size() > 255 || name.back() == '.' || name.back() == ' ' ||
        name.find_first_of("/\\:") != std::string::npos) return false;
    for (unsigned char c : name)
        if (c < 32 || c == 127) return false;
#ifdef _WIN32
    auto stem = name.substr(0, name.find('.'));
    for (auto &c : stem) if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
    if (stem == "CON" || stem == "NUL" || stem == "AUX" || stem == "PRN" ||
        (stem.size() == 4 && stem[3] >= '0' && stem[3] <= '9' &&
         (stem.substr(0, 3) == "COM" || stem.substr(0, 3) == "LPT"))) return false;
#endif
    return true;
}

struct Sfx {
    static constexpr char magic[] = "FGSFX01";
    static constexpr char end[] = "XFSGF01";
    static constexpr size_t chunk = 256u << 10;
    unsigned char trailer[64]{};
    uint64_t offset = 0, size = 0;
    bool archive = false;
    std::string name;
    Digest digest;

    uint64_t get(unsigned pos) const {
        uint64_t n = 0;
        for (unsigned i = 0; i < 8; ++i) n |= uint64_t(trailer[pos+i]) << (8*i);
        return n;
    }
    void put(unsigned pos, uint64_t n) {
        for (unsigned i = 0; i < 8; ++i) trailer[pos+i] = static_cast<unsigned char>(n >> (8*i));
    }

    enum class Kind { plain, embedded, invalid };

    Kind probe(FILE *file, uint64_t &length) {
        fg_cli::SourceFileInfo info;
        if (info.query(input_handle(file)) || !info.regular()) return Kind::invalid;
        length = info.size();
        if (length < 4096) return Kind::invalid;
        FileIO io;
        io.input = file;
        if (!seek_input(io, length - sizeof trailer) ||
            std::fread(trailer, 1, sizeof trailer, file) != sizeof trailer) return Kind::invalid;
        if (std::memcmp(trailer, magic, 8)) {
            // A truncated trailer shifts the leading magic towards EOF.
            if (!std::memcmp(trailer + 56, end, 8) ||
                std::search(trailer + 1, trailer + 64, magic, magic + 8) != trailer + 64)
                return Kind::invalid;
            return Kind::plain;
        }
        offset = get(8);
        size = get(16);
        archive = get(24) == 1;
        const auto namesize = get(32);
        if (std::memcmp(trailer + 56, end, 8) || offset < 4096 || size < 4 ||
            get(24) > 1 || namesize > 255 || archive != (namesize == 0) ||
            offset > length - 64 - namesize || size != length - 64 - namesize - offset)
            return Kind::invalid;
        name.resize(namesize);
        return Kind::embedded;
    }

    XXH128_hash_t checksum() {
        digest.add(name.data(), name.size());
        digest.add(trailer, 40);
        return digest.value();
    }

    bool validate(FileIO &io) {
        if (!seek_input(io, offset)) return false;
        auto buf = std::make_unique<unsigned char[]>(chunk);
        for (auto left = size; left;) {
            const auto n = std::min<uint64_t>(left, chunk);
            if (interrupted || std::fread(buf.get(), 1, n, io.input) != n) return false;
            if (left == size && std::memcmp(buf.get(), archive ? "FGAR" : "FGIC", 4))
                return false;
            digest.add(buf.get(), n);
            left -= n;
        }
        if (!archive && (std::fread(name.data(), 1, name.size(), io.input) != name.size() ||
                         !safe_sfx_name(name))) return false;
        const auto hash = checksum();
        io.limit = io.total_input_bytes = size;
        return get(40) == hash.low64 && get(48) == hash.high64 && seek_input(io, offset);
    }

    bool begin(FileIO &io, const Options &opt, const fs::path &source, bool directory) {
        archive = directory;
        if (!archive) {
            const auto bytes = source.filename().u8string();
            name.assign(reinterpret_cast<const char *>(bytes.data()), bytes.size());
            if (!safe_sfx_name(name)) {
                path_error(source, "unsafe SFX output name");
                return false;
            }
        }
        const auto path = opt.stub.empty() ? executable_path() : argument_path(opt.stub);
        OpenFile stub(open_input(path));
        FileIO input;
        input.input = stub.get();
        if (!stub || probe(stub.get(), offset) != Kind::plain || !seek_input(input, 0)) {
            path_error(path, "expected a readable, non-SFX Fulgur stub");
            return false;
        }
        auto buf = std::make_unique<unsigned char[]>(chunk);
        io.digest = nullptr;
        for (auto left = offset; left;) {
            const auto n = std::min<uint64_t>(left, chunk);
            if (std::fread(buf.get(), 1, n, stub.get()) != n ||
                write_file(&io, buf.get(), n) != FG_OK) return false;
            left -= n;
        }
        digest.reset();
        io.digest = &digest;
        return true;
    }

    bool finish(FileIO &io, [[maybe_unused]] const Options &opt) {
        size = io.output_bytes - offset;
        std::memcpy(trailer, magic, 8);
        std::memcpy(trailer + 56, end, 8);
        put(8, offset);
        put(16, size);
        put(24, archive);
        put(32, name.size());
        const auto hash = checksum();
        put(40, hash.low64);
        put(48, hash.high64);
        io.digest = nullptr;
        if ((!name.empty() && write_file(&io, name.data(), name.size()) != FG_OK) ||
            write_file(&io, trailer, sizeof trailer) != FG_OK) return false;
#ifndef _WIN32
        if (fchmod(fileno(io.output), opt.sfx_mode)) {
            io.write_error = stdio_error();
            return false;
        }
#endif
        return true;
    }
};

#ifdef FG_CUDA
void reset_attempt(FileIO &io) {
    io.prefix_offset = io.prefix_size = 0;
    io.prefetch_offset = io.prefetch_size = 0;
    io.prefetch = nullptr;
    io.input_bytes = io.output_bytes = 0;
    io.read_error.clear();
    io.write_error.clear();
    io.next_progress = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
}

void announce_cpu_retry(const Options &opt, const std::string &name, FileIO &io, fg_status status) {
    clear_progress(io);
    if (!opt.quiet && !opt.json)
        std::fprintf(stderr, "fulgur: %s: CUDA failed (%s). Retrying on CPU.\n",
                     name.c_str(), fg_status_string(status));
}

bool recoverable_cuda_failure(fg_status status) {
    return status == FG_GPU_ERROR || status == FG_NO_MEMORY;
}

bool rewind_staged_output(FILE *output) {
    if (std::fflush(output) || std::fseek(output, 0, SEEK_SET)) return false;
#ifdef _WIN32
    return _chsize_s(_fileno(output), 0) == 0;
#else
    return ftruncate(fileno(output), 0) == 0;
#endif
}
#endif

// Best-effort preservation of single-file permissions (stripping setuid/setgid/sticky)
// and access/modification timestamps on an open staged output descriptor before flush/publish.
// Returns any stdio flush error so callers never silently lose a buffered write failure.
std::error_code apply_source_metadata(FILE *output, const fg_cli::SourceFileInfo &source,
                                      [[maybe_unused]] bool keep_owner_read) {
    if (!output) return {};
    if (std::fflush(output) != 0) return stdio_error();
#ifdef _WIN32
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(output)));
    if (handle == INVALID_HANDLE_VALUE) return {};
    auto to_ft = [](const LARGE_INTEGER &li) {
        FILETIME ft{};
        ft.dwLowDateTime = li.LowPart;
        ft.dwHighDateTime = static_cast<DWORD>(li.HighPart);
        return ft;
    };
    const FILETIME ctime = to_ft(source.basic.CreationTime);
    const FILETIME atime = to_ft(source.basic.LastAccessTime);
    const FILETIME mtime = to_ft(source.basic.LastWriteTime);
    SetFileTime(handle, &ctime, &atime, &mtime);
#else
    const int fd = fileno(output);
    if (fd < 0) return {};
    mode_t mode = static_cast<mode_t>(source.basic.st_mode & 0777);
    if (keep_owner_read) mode |= S_IRUSR;
    (void)::fchmod(fd, mode);
    const struct timespec times[2] = {source.atime(), source.mtime()};
    (void)::futimens(fd, times);
#endif
    return {};
}

// Apply single-file permissions (stripping setuid/setgid/sticky) and timestamps
// to a closed staged output path right before publication so verification reads
// never disturb atime and non-owner-readable modes are synced before rename.
// Ordinary copies tolerate unsupported metadata. With --rm or --sync,
// keep the original and the previous destination on any finalization error.
std::error_code apply_staged_path_metadata(const fs::path &staged, const fg_cli::SourceFileInfo &source,
                                           bool sync_after,
                                           const std::optional<FileIdentity> &expected_id) {
#ifdef _WIN32
    (void)sync_after;
    (void)expected_id;
    const HANDLE handle = CreateFileW(staged.c_str(), FILE_WRITE_ATTRIBUTES,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return {int(GetLastError()), std::system_category()};
    auto to_ft = [](const LARGE_INTEGER &li) {
        FILETIME ft{};
        ft.dwLowDateTime = li.LowPart;
        ft.dwHighDateTime = static_cast<DWORD>(li.HighPart);
        return ft;
    };
    const FILETIME ctime = to_ft(source.basic.CreationTime);
    const FILETIME atime = to_ft(source.basic.LastAccessTime);
    const FILETIME mtime = to_ft(source.basic.LastWriteTime);
    std::error_code ec;
    if (!SetFileTime(handle, &ctime, &atime, &mtime))
        ec = {int(GetLastError()), std::system_category()};
    if (!CloseHandle(handle) && !ec) ec = {int(GetLastError()), std::system_category()};
    return ec;
#else
    int flags = O_RDONLY | O_CLOEXEC;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    const int fd = ::open(staged.c_str(), flags);
    if (fd < 0) return {errno, std::generic_category()};
    struct stat st{};
    if (expected_id && (::fstat(fd, &st) != 0 ||
                        FileIdentity{st.st_dev, st.st_ino} != *expected_id)) {
        ::close(fd);
        return std::make_error_code(std::errc::io_error);
    }
    const mode_t mode = static_cast<mode_t>(source.basic.st_mode & 0777);
    if (::fchmod(fd, mode) != 0 && sync_after) {
        const std::error_code ec(errno, std::generic_category());
        ::close(fd);
        return ec;
    }
    const struct timespec times[2] = {source.atime(), source.mtime()};
    if (::futimens(fd, times) != 0 && sync_after) {
        const std::error_code ec(errno, std::generic_category());
        ::close(fd);
        return ec;
    }
    std::error_code sync_ec;
    if (sync_after && ::fsync(fd) != 0) sync_ec = {errno, std::generic_category()};
    if (::close(fd) != 0 && !sync_ec) sync_ec = {errno, std::generic_category()};
    return sync_ec;
#endif
}

std::error_code sync_staged_output(FILE *output) {
    if (std::fflush(output)) return stdio_error();
#ifdef _WIN32
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(output)));
    if (!FlushFileBuffers(handle)) return {int(GetLastError()), std::system_category()};
#else
    if (fsync(fileno(output)) != 0) return stdio_error();
#endif
    return {};
}

#ifndef _WIN32
std::error_code sync_output_directory(const fs::path &target) {
    const auto parent = target.parent_path();
    const int fd = open(parent.empty() ? "." : parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return stdio_error();
    const auto error = fsync(fd) != 0 ? stdio_error() : std::error_code{};
    close(fd);
    return error;
}
#endif

std::error_code rename_output(const fs::path &from, const fs::path &to, bool force,
                              [[maybe_unused]] bool write_through = false) {
#ifdef _WIN32
    DWORD flags = force ? MOVEFILE_REPLACE_EXISTING : 0;
    if (write_through) flags |= MOVEFILE_WRITE_THROUGH;
    if (MoveFileExW(from.c_str(), to.c_str(), flags)) return {};
    return {int(GetLastError()), std::system_category()};
#else
    if (force) {
        std::error_code error;
        fs::rename(from, to, error);
        return error;
    }
#if defined(__linux__) && defined(SYS_renameat2)
    if (::syscall(SYS_renameat2, AT_FDCWD, from.c_str(), AT_FDCWD, to.c_str(), RENAME_NOREPLACE) == 0)
        return {};
    return {errno, std::generic_category()};
#elif defined(__APPLE__)
    if (::renamex_np(from.c_str(), to.c_str(), RENAME_EXCL) == 0) return {};
    return {errno, std::generic_category()};
#else
    return std::make_error_code(std::errc::operation_not_supported);
#endif
#endif
}

std::error_code publish_file(Staging &from, const fs::path &to, bool force, bool write_through) {
    auto error = rename_output(from.path, to, force, write_through);
    if (!error) from.owned = false;
#ifndef _WIN32
    // Older kernels and some filesystems lack exclusive rename support.
    if (!force && (error == std::errc::function_not_supported ||
                   error == std::errc::invalid_argument ||
                   error == std::errc::operation_not_supported))
        fs::create_hard_link(from.path, to, error);
#endif
    return error;
}

void print_help() {
    const auto &s = out_style;
    const auto &g = out_glyphs;
    const std::string dot = std::string(" ") + g.dot + " ";
    const std::string arrow = std::string(" ") + g.arrow + " ";
    auto title = std::string("fulgur ") + fg_version_string() + " " + g.dot + " ";
#ifdef FG_CUDA
    title += std::string("GPU-native lossless compression") + dot + "restore on any CPU";
#else
    title += std::string("lossless compression") + dot + "CPU build";
#endif
    std::printf("%s%s%s\n\n", s.accent, title.c_str(), s.reset);
    std::puts("Usage");
    std::puts("  fulgur [options] FILE...          Compress FILE to FILE.fg (keeps FILE)");
    std::puts("  fulgur -d [options] FILE.fg...    Restore");
#ifdef FG_ARCHIVE
    std::puts("  fulgur -a -o OUT.tar.fg PATH...   Pack files and directories");
    std::puts("  fulgur -x [-o DIR] OUT.tar.fg     Extract into a new directory");
#endif
    std::puts("  cmd | fulgur | cmd                Stream stdin to stdout (-d to restore)");
    std::puts("  fulgur bench [PATH...]            Verified benchmark (fulgur bench --help)");
#if defined(__linux__) && defined(FG_CUDA)
    std::puts("  fulgur gpu status|stop|warm       Inspect, stop or warm the GPU session");
#endif
    std::printf("\n%sPresets (-l, --level)%s\n", s.accent, s.reset);
    auto preset = [&](const char *name, const char *description) {
        std::printf("  %s%s%s", s.accent, name, s.reset);
        for (size_t i = std::strlen(name); i < 10; ++i) std::putchar(' ');
        std::printf("  %s\n", description);
    };
    preset("fast", "High throughput with strong compression");
    preset("high", "Default. Best everyday size and speed");
    preset("extreme", "Smallest archives. Slower encode, CPU restore");
    preset("lz", "Ultra-fast raw LZ (low VRAM, fastest GPU decode; larger files)");
#if defined(FG_CUDA) && !defined(FG_BWT)
    std::puts("              (CPU encode in this build)");
#endif
    std::printf("\n%sExamples%s\n", s.accent, s.reset);
    std::puts(("  fulgur report.bin                   report.bin" + arrow + "report.bin.fg").c_str());
    std::puts("  fulgur -l extreme --verify db.tar   Smallest archive, read back first");
    std::puts(("  fulgur -d report.bin.fg             report.bin.fg" + arrow + "report.bin").c_str());
    std::puts("  fulgur --info report.bin.fg         Format, sizes, checksum; no restore");
#ifdef FG_ARCHIVE
    std::puts("  fulgur -a -o logs.tar.fg logs/      Pack a directory");
#endif
    std::puts("  tar c src | fulgur > src.tar.fg     Compress a pipe");
    std::printf("\n%sRestore and inspect%s\n", s.accent, s.reset);
    std::puts("  -d, --decompress           Restore compressed input");
    std::puts("  -t, --test                 Decode and verify without writing output");
    std::puts("      --info                 Show framing, version, sizes; check FGIC");
#ifdef FG_ARCHIVE
    std::printf("\n%sArchives%s\n", s.accent, s.reset);
    std::puts("  -a, --archive              Pack inputs into one .tar.fg");
    std::puts("  -x, --extract              Extract into a new directory");
    std::puts("      --list                 List members and verify the stream");
    std::puts("      --strip-components N   Drop N leading path components");
    std::puts("  -O, --to-stdout            Extract selected regular members to stdout");
    std::puts("      --symlinks             Keep safe relative symlinks");
    std::puts("  -L, --dereference          Follow symlinks when packing");
#endif
    std::printf("\n%sOutput and files%s\n", s.accent, s.reset);
    std::puts("  -o, --output PATH          Output path (- for stdout)");
    std::puts("  -c, --stdout               Write to stdout");
    std::puts("      --output-dir-flat DIR  Put individual outputs in DIR");
    std::puts("  -r, --recursive            Process files in directories individually");
    std::puts("      --include GLOB         Select paths (repeatable)");
    std::puts("      --exclude GLOB         Skip paths (repeatable)");
    std::puts("  -f, --force                Replace existing outputs");
    std::puts("  -k, --keep                 Keep sources (default)");
    std::puts("      --rm                   Remove sources after verified compress or checked decode");
    std::printf("\n%sIntegrity%s\n", s.accent, s.reset);
    std::puts("      --verify               Read back before publishing");
    std::puts("      --sync                 Flush output file and parent directory to disk");
    std::puts("      --no-stream-checksum   Omit FGIC (for very old readers)");
    std::puts("      --sfx                  Self-extracting executable");
    std::puts("      --sfx-stub PATH        Use a trusted standalone stub");
    std::printf("\n%sBackend and resources%s\n", s.accent, s.reset);
#ifdef FG_CUDA
    std::puts("      --backend NAME         auto (default), cpu or cuda");
    std::puts("      --device N             Require CUDA device N");
    std::puts("      --vram-limit SIZE      Cap CUDA workspace budget (e.g. 2G, 512M)");
#ifdef __linux__
    std::puts("      --no-gpu-session       Run CUDA in-process without the GPU session");
#endif
#else
    std::puts("      --backend NAME         auto (default) or cpu");
#endif
    std::puts("  -T, --threads N            Cap CPU worker threads (0 = auto)");
    std::puts("      --memlimit SIZE        Cap decode RAM budget (e.g. 512M, 2G)");
    std::printf("\n%sReporting%s\n", s.accent, s.reset);
    std::puts("  -v, --verbose              Backend, exact bytes, timing, selection");
    std::puts("  -q, --quiet                No progress, no summary");
    std::puts("      --json                 Machine-readable records on stdout");
    std::puts("      --jsonl                One JSON object per line on stdout");
    std::puts("      --progress WHEN        auto (default), always or never");
    std::puts("      --color WHEN           auto (default), always or never");
    std::puts(("  -h, --help  " + std::string(g.dot) + "  -V, --version").c_str());
    std::puts("");
    std::puts("Syntax: group flags (-dc), attach values (-lhigh, -oOUT), use -- before");
    std::puts("paths starting with -. Environment: NO_COLOR, FULGUR_ASCII, FULGUR_THREADS,");
    std::puts("FULGUR_MEMLIMIT, FULGUR_MAX_VRAM_MIB, FULGUR_GPU_SESSION,");
    std::puts("FULGUR_AUTO_LIMIT_MIB. Full reference: man fulgur");
}

void print_version(const Options &opt) {
    if (opt.json) {
        std::printf("{\"version\":\"%s\",\"features\":{"
                    "\"cpu\":true,"
#ifdef FG_CUDA
                    "\"cuda\":true,"
#else
                    "\"cuda\":false,"
#endif
#ifdef FG_CUDA_DEVICE_API
                    "\"cuda_device_api\":true,"
#else
                    "\"cuda_device_api\":false,"
#endif
#ifdef FG_BWT
                    "\"cuda_extreme\":true,"
#else
                    "\"cuda_extreme\":false,"
#endif
#ifdef FG_ARCHIVE
                    "\"archives\":true,"
#else
                    "\"archives\":false,"
#endif
#if defined(__linux__) && defined(FG_CUDA)
                    "\"gpu_session\":true"
#else
                    "\"gpu_session\":false"
#endif
                    "}}\n", fg_version_string());
        return;
    }
    std::printf("fulgur %s\n", fg_version_string());
    if (opt.verbose) {
        std::puts("  cpu              yes");
#ifdef FG_CUDA
        std::puts("  cuda             yes");
#else
        std::puts("  cuda             no");
#endif
#ifdef FG_CUDA_DEVICE_API
        std::puts("  cuda device API  yes");
#else
        std::puts("  cuda device API  no");
#endif
#ifdef FG_BWT
        std::puts("  cuda extreme     yes");
#else
        std::puts("  cuda extreme     no");
#endif
#ifdef FG_ARCHIVE
        std::puts("  archives         yes");
#else
        std::puts("  archives         no");
#endif
#if defined(__linux__) && defined(FG_CUDA)
        std::puts("  gpu session      yes");
#else
        std::puts("  gpu session      no");
#endif
    }
}

void error_label_line(const std::string &message) {
    std::fprintf(stderr, "fulgur: %serror:%s %s\n", err_style.error, err_style.reset,
                 message.c_str());
}

void hint_label_line(const std::string &hint) {
    if (!hint.empty()) std::fprintf(stderr, "  hint: %s\n", hint.c_str());
}

int usage_error(const char *msg, const char *argument = nullptr) {
    std::string message = msg;
    if (argument) {
        message += ": ";
        message += argument;
    }
    error_label_line(message);
    std::fputs("See fulgur --help\n", stderr);
    return 2;
}

int usage_error_hint(const std::string &message, const std::string &hint) {
    error_label_line(message);
    hint_label_line(hint);
    std::fputs("See fulgur --help\n", stderr);
    return 2;
}

#ifdef FG_ARCHIVE
constexpr std::array<const char *, 44> cli_long_options = {
    "decompress", "test", "info",
    "archive", "extract", "list", "strip-components",
    "to-stdout", "symlinks", "dereference",
    "stdout", "output", "output-dir-flat",
    "force", "keep", "recursive", "include", "exclude", "sfx", "sfx-stub", "verify", "sync",
    "stream-checksum", "no-stream-checksum", "rm", "json", "jsonl", "progress", "level",
    "preset", "backend", "device", "threads", "memlimit", "vram-limit",
    "gpu-session", "no-gpu-session", "daemon", "no-daemon",
    "color", "quiet", "verbose", "help", "version"};
#else
constexpr std::array<const char *, 37> cli_long_options = {
    "decompress", "test", "info",
    "stdout", "output", "output-dir-flat",
    "force", "keep", "recursive", "include", "exclude", "sfx", "sfx-stub", "verify", "sync",
    "stream-checksum", "no-stream-checksum", "rm", "json", "jsonl", "progress", "level",
    "preset", "backend", "device", "threads", "memlimit", "vram-limit",
    "gpu-session", "no-gpu-session", "daemon", "no-daemon",
    "color", "quiet", "verbose", "help", "version"};
#endif
constexpr std::array<const char *, 4> cli_presets = {"lz", "fast", "high", "extreme"};

int unknown_option_error(const std::string &argument) {
    std::string hint;
    if (argument.rfind("--", 0) == 0) {
        const std::string match = closest_match(argument.substr(2), cli_long_options);
        if (!match.empty()) hint = "did you mean --" + match + "?";
    }
    return usage_error_hint("unknown option " + argument, hint);
}

int unknown_preset_error(const std::string &value) {
    if (value == "balanced")
        return usage_error_hint(
            "unknown preset 'balanced'",
            "balanced was promoted to fast; use -l fast (or -l lz for raw LZ)");
    if (value == "max-ratio")
        return usage_error_hint(
            "unknown preset 'max-ratio'",
            "max-ratio was retired; use -l extreme");
    const std::string match = closest_match(value, cli_presets);
    std::string hint;
    if (!match.empty())
        hint = "did you mean " + match + "? Presets: fast, high (default), extreme, lz";
    else
        hint = "preset must be fast, high, extreme or lz";
    return usage_error_hint("unknown preset '" + value + "'", hint);
}

#ifdef FG_CUDA_DEVICE_API
using CudaDecoder = std::unique_ptr<fg_cuda_decoder, decltype(&fg_cuda_decoder_destroy)>;
#ifndef FG_CLI_AUTO_DECODE_MIN_BYTES
#define FG_CLI_AUTO_DECODE_MIN_BYTES (1280ULL << 20)
#endif
#endif

struct DecodeContext {
    const Options &opt;
    FileIO &io;
#ifdef FG_CUDA_DEVICE_API
    CudaDecoder &cuda_decoder;
    fg_status cuda_status = FG_OK;
    bool use_cuda = false;

    bool can_retry() const {
        return use_cuda && opt.backend == FG_BACKEND_AUTO && opt.device < 0 &&
               recoverable_cuda_failure(cuda_status);
    }

    void select_cpu() {
        cuda_decoder.reset();
        use_cuda = false;
    }
#endif
    fg_backend used_backend = FG_BACKEND_CPU;
    fg_status init_status = FG_OK;
    decltype(&fg_decompress_stream) cpu_fn = fg_decompress_stream;

    void prepare() {
        cpu_fn = stream_decoder(io);
#ifdef FG_CUDA_DEVICE_API
        const bool want_cuda = (opt.backend == FG_BACKEND_CUDA || opt.device >= 0);
        // Cold restores pay CUDA startup and host transfers. The portable
        // path was faster through 1.1 GiB of checked input on the development
        // system, including streams with sustained coded ranges.
        const bool auto_cuda = (opt.backend == FG_BACKEND_AUTO &&
                                io.total_input_bytes >= FG_CLI_AUTO_DECODE_MIN_BYTES);
        if (want_cuda || auto_cuda) {
            if (!cuda_decoder) {
#ifdef FG_CUDA
                prefer_short_cuda_queue();
#endif
                if (opt.device >= 0) {
                    if (cudaSetDevice(opt.device) != cudaSuccess) {
                        init_status = FG_GPU_ERROR;
                        return;
                    }
                }
                fg_cuda_decoder *raw = nullptr;
                const auto st = fg_cuda_decoder_create(&raw);
                if (st != FG_OK) {
                    if (want_cuda) init_status = st;
                    return;
                }
                cuda_decoder.reset(raw);
            }
            use_cuda = true;
        }
#endif
    }

    fg_status run(fg_read_fn reader, fg_write_fn writer, void *user) {
        if (init_status != FG_OK) return init_status;
#ifdef FG_CUDA_DEVICE_API
        if (use_cuda && cuda_decoder) {
            fg_backend b = FG_BACKEND_NONE;
            cuda_status = fg_cuda_decompress_stream(cuda_decoder.get(), reader, writer, user, &b);
            if (cuda_status == FG_OK && b != FG_BACKEND_NONE) used_backend = b;
            return cuda_status;
        }
#endif
        used_backend = FG_BACKEND_CPU;
        return cpu_fn(reader, writer, user);
    }
};

std::string stored_percent(uint64_t compressed, uint64_t decoded) {
    if (!decoded) return "null";
    char value[32];
    std::snprintf(value, sizeof value, "%.2f", 100.0 * double(compressed) / double(decoded));
    return value;
}

const char *format_name(uint32_t format) {
    switch (format) {
        case FG_FORMAT_FULG: return "FULG";
        case FG_FORMAT_FBW: return "FBW";
        case FG_FORMAT_FGAR: return "FGAR";
        default: return "UNKNOWN";
    }
}

bool inspect_stream_info(const Options &opt, const std::string &name, std::string &json_out) {
    const bool from_stdin = name == "-";
    const auto source = argument_path(name);
    OpenFile file;
    if (!from_stdin) {
        file = open_decode_input(source);
        if (!file) {
            path_error(source, "cannot open input", stdio_error());
            return false;
        }
    }
    FileIO io;
    io.input = from_stdin ? stdin : file.get();
    fg_frame_info info{}, inner{};
    info.struct_size = sizeof(info);
    inner.struct_size = sizeof(inner);
    const auto st = fg_inspect_stream(read_file, &io, &info, &inner);
    if (st != FG_OK || interrupted) {
        if (interrupted) path_error(source, "interrupted");
        else if (io.read_error) path_error(source, "cannot read input", io.read_error);
        else path_error(source, fg_status_string(st));
        return false;
    }
    const auto comp_bytes = io.input_bytes;
    const bool archive = info.format == FG_FORMAT_FGAR;
    const bool checked = (info.flags & FG_FRAME_CHECKED) != 0;
    const bool size_known = (info.flags & FG_FRAME_SIZE_KNOWN) != 0;
    const auto stored = stored_percent(comp_bytes, info.decoded_size);

    if (opt.json) {
        json_out = "{\"path\":\"" + fg_cli::json_escape(name) + "\",\"format\":\"" +
            format_name(info.format) + "\",\"version\":" + std::to_string(info.version);
        if (archive) {
            json_out += std::string(",\"inner_format\":\"") + format_name(inner.format) +
                "\",\"inner_version\":" + std::to_string(inner.version);
        }
        json_out += std::string(",\"checked\":") + (checked ? "true" : "false") +
            ",\"compressed_bytes\":" + std::to_string(comp_bytes) +
            ",\"decoded_bytes\":" + (size_known ? std::to_string(info.decoded_size) : "null") +
            ",\"ratio_pct\":" + stored + ",\"stored_pct\":" + stored +
            ",\"records\":" + std::to_string(info.record_count) + "}";
    } else if (out_caps.tty || *out_style.bold) {
        const auto &s = out_style;
        const auto &g = out_glyphs;
        const std::string dot = std::string(" ") + g.dot + " ";
        std::string description;
        if (info.format == FG_FORMAT_FBW) {
            description = "FBW v" + std::to_string(info.version) + dot + "block-sorting archival";
        } else if (info.format == FG_FORMAT_FGAR) {
            description = "FGAR v" + std::to_string(info.version) + dot + "tar archive";
            if (inner.format)
                description += " (" + std::string(format_name(inner.format)) + " v" +
                               std::to_string(inner.version) + ")";
        } else if (info.format == FG_FORMAT_FULG) {
            description = "FULG v" + std::to_string(info.version) + dot + "framed stream";
        } else {
            description = std::string(format_name(info.format)) + " v" +
                          std::to_string(info.version);
        }
        auto key = [&](const char *label) {
            std::printf("  %s%s%s", s.dim, label, s.reset);
            for (size_t i = std::strlen(label); i < 9; ++i) std::putchar(' ');
            std::printf("  ");
        };
        std::printf("%s%s%s\n", s.bold, name.c_str(), s.reset);
        key("format");
        std::printf("%s\n", description.c_str());
        key("stored");
        std::printf("%s bytes   %s%s%s\n", comma_uint(comp_bytes).c_str(),
                    s.dim, si_bytes(comp_bytes).c_str(), s.reset);
        key("decoded");
        if (!size_known) {
            std::printf("unknown (streamed; use --test to decode)\n");
        } else {
            std::printf("%s bytes   %s%s%s", comma_uint(info.decoded_size).c_str(),
                        s.dim, si_bytes(info.decoded_size).c_str(), s.reset);
            if (info.decoded_size) {
                const double pct = 100.0 * double(comp_bytes) / double(info.decoded_size);
                const double ratio = double(info.decoded_size) / double(comp_bytes);
                const char *times = glyph_unicode(g) ? "\xc3\x97" : "x";
                std::printf("   %.2f%%%s%.2f%s", pct, dot.c_str(), ratio, times);
            }
            std::putchar('\n');
        }
        key("records");
        std::printf("%llu\n", static_cast<unsigned long long>(info.record_count));
        key("integrity");
        if (checked) {
            std::printf("%s%s%s FGIC stream checksum valid\n", s.ok, g.ok, s.reset);
        } else {
            std::printf("%sper-record checksums only (no FGIC)%s\n", s.dim, s.reset);
        }
        key("payload");
        std::printf("%snot decoded (use --test to verify)%s\n", s.dim, s.reset);
        return true;
    } else {
        std::printf("%s%s%s: %s%s v%u%s", out_style.bold, name.c_str(), out_style.reset,
                    out_style.accent, format_name(info.format), info.version, out_style.reset);
        if (archive) std::printf(" (%s v%u)", format_name(inner.format), inner.version);
        if (checked) std::printf(" (checked)");
        std::printf(", %llu compressed bytes", static_cast<unsigned long long>(comp_bytes));
        if (size_known) {
            std::printf(" -> %llu decoded bytes (", static_cast<unsigned long long>(info.decoded_size));
            if (info.decoded_size) std::printf("%s%%, ", stored.c_str());
            std::printf("%llu record%s)", static_cast<unsigned long long>(info.record_count),
                        info.record_count == 1 ? "" : "s");
        }
        std::putchar('\n');
    }
    return true;
}

#ifdef FG_ARCHIVE
// An existing directory cannot be replaced as a unit. Check all conflicts
// before publishing, then move complete new subtrees or individual files.
std::error_code merge_sfx(const fs::path &from, const fs::path &to, bool force, bool publish) {
    std::error_code ec;
    if (!fg_archive::safe_ancestors(to, ec))
        return ec ? ec : std::make_error_code(std::errc::not_a_directory);
    for (const auto &entry : fs::directory_iterator(from)) {
        if (interrupted) return std::make_error_code(std::errc::interrupted);
        const auto target = to / entry.path().filename();
        const auto status = fs::symlink_status(target, ec);
        if (ec && ec != std::errc::no_such_file_or_directory) return ec;
        if (fs::is_directory(status) && entry.is_directory()) {
            ec = merge_sfx(entry.path(), target, force, publish);
            if (ec) return ec;
            continue;
        }
        const bool replace = force && fs::is_regular_file(status) && entry.is_regular_file();
        if (replace && fs::equivalent(target, executable_path()))
            return std::make_error_code(std::errc::text_file_busy);
        if (fs::exists(status) && !replace) return std::make_error_code(std::errc::file_exists);
        if (publish) {
            ec = rename_output(entry.path(), target, replace);
            if (ec) return ec;
        }
    }
    return {};
}

fg_archive::Options make_archive_options(const Options &opt) {
    fg_archive::Options ao;
    if (!opt.recursive) {
        ao.includes = opt.includes;
        ao.excludes = opt.excludes;
    }
    ao.strip_components = opt.strip_components;
    ao.to_stdout = opt.to_stdout;
    ao.symlinks = opt.symlinks;
    ao.dereference = opt.dereference;
    ao.verbose_list = opt.verbose;
    ao.json = opt.json;
    ao.color = opt.color;
    ao.quiet = opt.quiet;
    return ao;
}
#endif

bool inspect_or_extract(const Options &opt, const std::string &name,
#ifdef FG_CUDA_DEVICE_API
                        CudaDecoder &cuda_decoder,
#endif
                        std::string &json_out,
                        OpenFile input = {}, FileIO io = {}) {
    const bool from_stdin = name == "-";
    const auto source = argument_path(name);
    const auto start = std::chrono::steady_clock::now();
    io.start_time = start;
#ifdef FG_ARCHIVE
    const auto action = opt.list ? fg_archive::Action::list :
                        opt.test ? fg_archive::Action::test : fg_archive::Action::extract;
    std::error_code ec;
    fs::path destination;
    Staging staging(true);
    bool merge = false;
    const bool extract_to_disk = (action == fg_archive::Action::extract && !opt.to_stdout);
    if (extract_to_disk) {
        if (!opt.output.empty()) destination = argument_path(opt.output);
        else if (!from_stdin && source.extension() == ".fg" && source.stem().extension() == ".tar") {
            destination = source;
            destination.replace_extension().replace_extension();
        }
        if (destination.empty()) {
            error_label_line("specify an extraction directory with -o");
            hint_label_line("pass -o DIRECTORY to choose the extraction destination");
            return false;
        }
        const auto absolute = fs::absolute(destination, ec);
        if (ec) {
            path_error(destination, "cannot resolve extraction destination", ec);
            return false;
        }
        destination = absolute.lexically_normal();
        if (destination.filename().empty()) destination = destination.parent_path();
        const auto parent = destination.parent_path();
        if (!fg_archive::safe_ancestors(parent, ec)) {
            path_error(parent, "extraction requires an existing, link-free parent directory", ec);
            return false;
        }
        const auto destination_status = fs::symlink_status(destination, ec);
        if (ec && ec != std::errc::no_such_file_or_directory) {
            path_error(destination, "cannot inspect extraction destination", ec);
            return false;
        }
        if (opt.sfx && fs::is_directory(destination_status) && fg_archive::safe_ancestors(destination, ec)) {
            merge = true;
        } else if (fs::exists(destination_status)) {
            path_error(destination, "extraction destination exists (choose a new directory)");
            return false;
        }
    }
#endif
    if (live_progress) {
        io.progress_label = opt.test ? "test" : opt.list ? "list" : "extract";
        io.progress_name = from_stdin ? std::string("stdin") : std::string(
            reinterpret_cast<const char *>(source.filename().u8string().c_str()));
        io.next_progress = start + std::chrono::milliseconds(500);
    }
    if (!from_stdin && !input) input = open_decode_input(source);
    io.input = from_stdin ? stdin : input.get();
    if (!io.input) {
        path_error(source, opt.test ? "cannot open input" : "cannot open archive", stdio_error());
        return false;
    }
    fg_cli::SourceFileInfo info;
    const auto handle = input_handle(io.input);
    int64_t input_position = -1;
    if (handle != invalid_input_handle && !info.query(handle) && info.regular()) {
        input_position = opt.sfx ? -1 : from_stdin ? stdin_position() : 0;
        if (input_position >= 0) io.total_input_bytes = remaining_file_size(info, input_position);
    }
    DecodeContext decoder{opt, io
#ifdef FG_CUDA_DEVICE_API
        , cuda_decoder
#endif
    };
    bool handled_by_worker = false;
    fg_status worker_test_status = FG_OK;
#if defined(__linux__) && defined(FG_CUDA) && defined(FG_CUDA_DEVICE_API) && !defined(FG_CLI_RETRY_TEST)
    if (opt.test && !opt.list && !opt.extract && !opt.sfx && !from_stdin && input_position >= 0) {
        const auto policy = worker_policy(opt);
        const bool warm_session = policy != fg_worker::DaemonPolicy::Disabled &&
            fg_worker::is_running(executable_path(), opt.device);
        const bool want_cuda = (opt.backend == FG_BACKEND_CUDA || opt.device >= 0 ||
            (opt.backend == FG_BACKEND_AUTO && io.total_input_bytes >= FG_CLI_AUTO_DECODE_MIN_BYTES) ||
            (opt.backend == FG_BACKEND_AUTO && warm_session && io.total_input_bytes >= (32ULL << 20)));
        if (policy != fg_worker::DaemonPolicy::Disabled && want_cuda) {
            unsigned char magic4[4]{};
            const ssize_t got4 = ::pread(fileno(io.input), magic4, 4, static_cast<off_t>(input_position));
            const bool is_fgar = got4 == 4 && !std::memcmp(magic4, "FGAR", 4);
            if (!is_fgar) {
                fg_worker::JobRequest jreq{};
                jreq.decode = true;
                jreq.test_only = true;
                jreq.device = opt.device;
                jreq.in_fd = fileno(io.input);
                jreq.out_fd = -1;
                jreq.input_offset = static_cast<uint64_t>(input_position);
                jreq.input_size = io.total_input_bytes;
                const bool allow_spawn = (opt.backend == FG_BACKEND_CUDA || opt.device >= 0 ||
                    io.total_input_bytes >= FG_CLI_AUTO_DECODE_MIN_BYTES);
                const auto jres = fg_worker::run_job(executable_path(), policy, jreq, interrupted, allow_spawn);
                if (jres.outcome == fg_worker::Outcome::Completed) {
                    handled_by_worker = true;
                    io.input_bytes = static_cast<size_t>(jres.input_bytes);
                    io.output_bytes = static_cast<size_t>(jres.output_bytes);
                    if (jres.read_error) io.read_error = jres.io_error;
                    decoder.used_backend = jres.backend;
                    decoder.cuda_status = jres.status;
                    decoder.use_cuda = (jres.backend == FG_BACKEND_CUDA ||
                                        recoverable_cuda_failure(jres.status));
                    worker_test_status = jres.status;
                }
            }
        }
    }
#endif
    if (!handled_by_worker) decoder.prepare();
    const fg_write_fn discard = [](void *, const void *, size_t) {
        return interrupted ? FG_IO_ERROR : FG_OK;
    };
#ifdef FG_ARCHIVE
    const auto create_staging = [&] {
        if (!extract_to_disk) return true;
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        staging.path = (merge ? destination : destination.parent_path()) / (".fulgur-extract-" + std::to_string(nonce) + ".tmp");
        if (!fg_archive::create_staging(staging.path, ec)) {
            path_error(destination, "cannot create extraction staging directory", ec);
            return false;
        }
        staging.owned = true;
        return true;
    };
    if (!create_staging()) return false;
    FileIO listing;
    listing.output = stdout;
    std::string json_members;
    auto collect_json = [](void *opaque, const void *src, size_t sz) -> fg_status {
        if (interrupted) return FG_IO_ERROR;
        static_cast<std::string *>(opaque)->append(static_cast<const char *>(src), sz);
        return FG_OK;
    };
    std::string detail;
    fg_archive::Stats stats{};
    const auto arch_opt = make_archive_options(opt);
    const fg_archive::Decompressor decomp{
        [](void *ctx, fg_read_fn r, fg_write_fn w, void *u) {
            return static_cast<DecodeContext *>(ctx)->run(r, w, u);
        }, &decoder
    };
    fg_write_fn out_fn = discard;
    void *out_ptr = &listing;
    if (opt.list && opt.json) {
        out_fn = collect_json;
        out_ptr = &json_members;
    } else if (opt.list || opt.to_stdout) {
        out_fn = write_file;
        out_ptr = &listing;
    }
    const auto restore = [&]() -> fg_status {
        try {
            return fg_archive::read(decomp, read_file, &io, action, staging.path, detail,
                                    out_fn, out_ptr, arch_opt, &stats);
        } catch (const std::bad_alloc &) {
            return FG_NO_MEMORY;
        } catch (const std::exception &e) {
            detail = e.what();
            return FG_IO_ERROR;
        }
    };
#else
    const auto restore = [&] { return decoder.run(read_file, discard, &io); };
#endif
    auto status = handled_by_worker ? worker_test_status : restore();
#ifdef FG_CUDA_DEVICE_API
#ifdef FG_ARCHIVE
    // An incomplete TAR stream is a consequence of the failed CUDA decode.
    if (status == decoder.cuda_status && recoverable_cuda_failure(status))
        detail.clear();
#endif
    if (status != FG_OK && !interrupted && decoder.can_retry() && input_position >= 0 &&
        !opt.to_stdout && (!opt.list || opt.json)) {
        announce_cpu_retry(opt, name, io, decoder.cuda_status);
        decoder.select_cpu();
        if (!seek_input(io, input_position)) {
            status = FG_IO_ERROR;
        } else {
            reset_attempt(io);
#ifdef FG_ARCHIVE
            if (staging.owned) {
                // The first TAR worker has joined. Start over with an empty tree.
                fs::remove_all(staging.path, ec);
                if (ec) {
                    path_error(destination, "cannot discard partial extraction", ec);
                    return false;
                }
                staging.owned = false;
                if (!create_staging()) return false;
            }
            json_members.clear();
            detail.clear();
            stats = {};
#endif
            if (!interrupted) status = restore();
        }
    }
#endif
    clear_progress(io);
#ifdef FG_ARCHIVE
    input.reset();
    std::error_code flush_error, publish_error;
    if ((opt.list && !opt.json) || opt.to_stdout) {
        if (status == FG_OK && std::fflush(stdout)) flush_error = stdio_error();
    }
    if (interrupted || flush_error) status = FG_IO_ERROR;
    if (staging.owned && status == FG_OK) {
        if (merge) {
            publish_error = merge_sfx(staging.path, destination, opt.force, false);
            if (!publish_error) publish_error = merge_sfx(staging.path, destination, opt.force, true);
        } else {
            publish_error = rename_output(staging.path, destination, false);
            if (!publish_error) staging.owned = false;
        }
        if (publish_error) status = FG_IO_ERROR;
    }
#else
    if (interrupted) status = FG_IO_ERROR;
#endif
    if (status != FG_OK) {
        if (interrupted) path_error(source, "interrupted");
        else if (status == FG_IO_ERROR && io.read_error)
            path_error(source, opt.test ? "cannot read input" : "cannot read archive", io.read_error);
#ifdef FG_ARCHIVE
        else if (status == FG_IO_ERROR && listing.write_error)
            path_error(argument_path("-"),
                       opt.to_stdout ? "cannot write output" : "cannot write archive listing",
                       listing.write_error);
        else if (publish_error) path_error(destination, "cannot publish extraction destination", publish_error);
        else if (flush_error)
            path_error(argument_path("-"),
                       opt.to_stdout ? "cannot flush output" : "cannot flush archive listing",
                       flush_error);
        else if (status == FG_IO_ERROR && staging.owned && !detail.empty())
            path_error(destination, detail.c_str());
        else path_error(source, detail.empty() ? fg_status_string(status) : detail.c_str());
#else
        else path_error(source, fg_status_string(status));
#endif
    } else {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const char *backend = decoder.used_backend == FG_BACKEND_CUDA ? "cuda" : "cpu";
        if (opt.json) {
            char sec_buf[32];
            std::snprintf(sec_buf, sizeof(sec_buf), "%.6f", seconds);
#ifdef FG_ARCHIVE
            if (opt.list) {
                json_out = "{\"action\":\"list\",\"archive\":\"" + fg_cli::json_escape(name) +
                    "\",\"backend\":\"" + backend + "\",\"members\":[" +
                    (json_members.empty() ? "" : "\n" + json_members + "\n  ") +
                    "],\"total_members\":" + std::to_string(static_cast<unsigned long long>(stats.members)) +
                    ",\"total_bytes\":" + std::to_string(static_cast<unsigned long long>(stats.total_bytes)) +
                    ",\"skipped\":" + std::to_string(static_cast<unsigned long long>(stats.skipped)) +
                    ",\"seconds\":" + sec_buf + "}";
            } else if (action == fg_archive::Action::extract) {
                json_out = "{\"action\":\"extract\",\"archive\":\"" + fg_cli::json_escape(name) +
                    "\",\"destination\":\"" + fg_cli::json_escape(reinterpret_cast<const char *>(destination.u8string().c_str())) +
                    "\",\"backend\":\"" + backend +
                    "\",\"members\":" + std::to_string(static_cast<unsigned long long>(stats.members)) +
                    ",\"total_bytes\":" + std::to_string(static_cast<unsigned long long>(stats.total_bytes)) +
                    ",\"skipped\":" + std::to_string(static_cast<unsigned long long>(stats.skipped)) +
                    ",\"seconds\":" + sec_buf + "}";
            } else {
                json_out = "{\"action\":\"test\",\"path\":\"" + fg_cli::json_escape(name) +
                    "\",\"backend\":\"" + backend + "\",\"ok\":true,\"compressed_bytes\":" +
                    std::to_string(io.input_bytes) + ",\"seconds\":" + sec_buf + "}";
            }
#else
            json_out = "{\"action\":\"test\",\"path\":\"" + fg_cli::json_escape(name) +
                "\",\"backend\":\"" + backend + "\",\"ok\":true,\"compressed_bytes\":" +
                std::to_string(io.input_bytes) + ",\"seconds\":" + sec_buf + "}";
#endif
        } else if (!opt.quiet && (opt.verbose || interactive_stderr())) {
#ifdef FG_ARCHIVE
            if (opt.list) {
                if (interactive_stderr()) {
                    const std::string dot = std::string(" ") + err_glyphs.dot + " ";
                    const std::string footer =
                        comma_uint(stats.members) +
                        (stats.members == 1 ? " member" : " members") +
                        err_style.dim + dot + err_style.reset +
                        si_bytes(stats.total_bytes) +
                        err_style.dim + dot + err_style.reset +
                        err_style.ok + err_glyphs.ok + err_style.reset + " stream verified";
                    std::fprintf(stderr, "%s\n", footer.c_str());
                } else {
                    std::fprintf(stderr, "%s [%s]: %llu members, %llu bytes (%zu compressed bytes in %.3f s)\n",
                                 name.c_str(), backend,
                                 static_cast<unsigned long long>(stats.members),
                                 static_cast<unsigned long long>(stats.total_bytes),
                                 io.input_bytes, seconds);
                }
            } else if (action == fg_archive::Action::extract) {
                std::fprintf(stderr, "%s [%s]: extracted %llu members (%llu bytes) in %.3f s\n",
                             name.c_str(), backend,
                             static_cast<unsigned long long>(stats.members),
                             static_cast<unsigned long long>(stats.total_bytes), seconds);
            } else
#endif
            {
                std::fprintf(stderr, "%s [%s]: %zu compressed bytes verified in %.3f s (%.2f MB/s)\n",
                             name.c_str(), backend, io.input_bytes, seconds,
                             seconds > 0 ? double(io.input_bytes) / seconds / 1e6 : 0);
            }
        }
    }
    return status == FG_OK;
}

using Encoder = std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)>;

struct HybridRuntime {
#ifdef FG_CUDA
#if !defined(FG_CLI_RETRY_TEST)
    std::unique_ptr<fg_worker::RemoteHybridClient> remote_client;
#endif
    std::unique_ptr<fg::HybridSession, decltype(&fg::hybrid_session_destroy)> session{
        nullptr, fg::hybrid_session_destroy};
    Encoder cpu_encoder{nullptr, fg_encoder_destroy};
    uint64_t total_remaining_bytes = 0;
    double live_cpu_mbps = 0.0;
    bool reported_verbose = false;

    bool active() const { return bool(session); }
    void note_processed(uint64_t bytes) {
        total_remaining_bytes = bytes >= total_remaining_bytes ? 0 : total_remaining_bytes - bytes;
    }
    void report_verbose_once(const Options &opt, bool gpu_used, bool gpu_failed,
                             bool session_warm = false) {
        if (reported_verbose || opt.backend != FG_BACKEND_AUTO || opt.quiet || opt.json) return;
        const bool fallback = gpu_failed && !gpu_used;
        if (!opt.verbose && !(fallback && interactive_stderr())) return;
        reported_verbose = true;
        const char *reason = gpu_used
            ? (session_warm ? "warm GPU session" : "adaptive hybrid")
            : (gpu_failed ? "CUDA unavailable, using the software encoder"
                          : "completed on CPU before GPU crossover");
        std::fprintf(stderr, "fulgur: auto backend: %s (%s)\n", gpu_used ? "cuda" : "cpu", reason);
    }
#else
    bool active() const { return false; }
#endif
};

fg_status initialize_encoder(const Options &opt, Encoder &encoder, bool small_archive = false) {
    const auto backend = small_archive ? FG_BACKEND_CPU : compression_backend(opt);
#ifdef FG_CUDA
    if (backend != FG_BACKEND_CPU) prefer_short_cuda_queue();
#endif
    fg_encoder *raw = nullptr;
    const auto status = fg_encoder_create_with_backend(&raw, opt.preset, backend, opt.device);
    if (status != FG_OK) return status;
    encoder.reset(raw);
#ifdef FG_CUDA
    if (opt.backend == FG_BACKEND_AUTO && !opt.quiet && !opt.json) {
        const bool cpu = fg_encoder_backend(raw) == FG_BACKEND_CPU;
        const bool fallback = backend != FG_BACKEND_CPU && cpu;
        if (opt.verbose || (fallback && interactive_stderr())) {
            const char *reason = "CUDA available";
            if (small_archive) reason = "small directory archive";
            else if (backend == FG_BACKEND_CPU) reason = "within the regular-file size threshold";
#ifndef FG_BWT
            else if (opt.preset == FG_EXTREME) reason = "extreme uses CPU encoding in this build";
#endif
            else if (cpu) reason = "CUDA unavailable, using the software encoder";
            std::fprintf(stderr, "fulgur: auto backend: %s (%s)\n", cpu ? "cpu" : "cuda", reason);
        }
    }
#else
    if (opt.backend == FG_BACKEND_AUTO && !opt.quiet && !opt.json && interactive_stderr())
        std::fputs("fulgur: using the software encoder\n", stderr);
#endif
    return FG_OK;
}

#ifdef FG_ARCHIVE
#ifdef FG_CUDA
size_t archive_software_probe_limit(const Options &opt, const std::vector<fs::path> &inputs) {
    constexpr size_t limit = 8u << 20;
    if (opt.backend != FG_BACKEND_AUTO || (!opt.archive && opt.inputs.size() != 1) ||
        opt.preset == FG_EXTREME) return 0;

    // Named regular inputs can exceed the limit before any TAR headers are added.
    uintmax_t remaining = limit;
    for (const auto &input : inputs) {
        std::error_code error;
        if (!fs::is_regular_file(fs::symlink_status(input, error))) continue;
        const auto size = fs::file_size(input, error);
        if (error) continue;
        if (size > remaining) return 0;
        remaining -= size;
    }
    return limit;
}
#endif

struct ArchiveSelection {
    const Options &opt;
    Encoder &encoder;
    bool &failed;
};

fg_status select_archive_encoder(void *opaque, bool small, fg_encoder *&encoder) {
    auto &selection = *static_cast<ArchiveSelection *>(opaque);
    if (interrupted) return FG_IO_ERROR;
    if (!selection.encoder) {
        const auto status = initialize_encoder(selection.opt, selection.encoder, small);
        selection.failed = status != FG_OK;
        if (status != FG_OK) return status;
    }
    encoder = selection.encoder.get();
    return FG_OK;
}
#endif

bool overlaps_batch(const fs::path &target, const std::set<FileIdentity> &batch_inputs,
                    const std::set<FileIdentity> &flat_outputs, bool report) {
    if (batch_inputs.empty() && flat_outputs.empty()) return false;
    const auto id = file_identity(target);
    if (!id) return false;
    if (batch_inputs.count(*id)) {
        if (report) path_error(target, "destination is another input in this batch");
        return true;
    }
    if (flat_outputs.count(*id)) {
        if (report) path_error(target, "destination is another output in this batch");
        return true;
    }
    return false;
}

bool check_target(const Options &opt, const fs::path &source, const std::string &name,
                  const fs::path &flat_target, bool is_archive, fs::path &target,
                  const std::set<FileIdentity> &batch_inputs,
                  const std::set<FileIdentity> &flat_outputs, bool report) {
    std::error_code error;
    const bool from_stdin = name == "-";
    if (!flat_target.empty()) target = flat_target;
    else if (!opt.output.empty()) target = argument_path(opt.output);
    else if (opt.sfx) { target = source; target += sfx_suffix; }
    else if (!opt.decode) { target = source; target += is_archive ? ".tar.fg" : ".fg"; }
    else if (source.extension() == ".fg") { target = source; target.replace_extension(); }
    else {
        if (report) {
            error_label_line(name + ": specify an output path with -o");
            hint_label_line("pass -o PATH, or -c to restore to stdout");
        }
        return false;
    }
    if (from_stdin ? opt.force && input_matches_file(stdin, target) : fs::equivalent(source, target, error)) {
        if (report) path_error(target, "destination is the input");
        return false;
    }
    const auto target_status = fs::symlink_status(target, error);
    if (error && error != std::errc::no_such_file_or_directory) {
        if (report) path_error(target, "cannot inspect destination", error);
        return false;
    }
    if (fs::exists(target_status) && !fs::is_regular_file(target_status) &&
        !fs::is_symlink(target_status)) {
        if (report) path_error(target, "destination must be a regular file or symbolic link");
        return false;
    }
    if (fs::exists(target_status) && !opt.force) {
        if (report) {
            const auto target_name = target.filename().u8string();
            const std::string message = "output " +
                std::string(reinterpret_cast<const char *>(target_name.c_str())) + " exists";
            path_error(source, message.c_str(), {},
                       "pass -f to replace it, or -o to choose another path");
        }
        return false;
    }
    if (fs::exists(target_status) && overlaps_batch(target, batch_inputs, flat_outputs, report)) return false;
    return true;
}

struct BatchTotals {
    uint64_t count = 0, input = 0, output = 0, raw = 0, failed = 0;
    double seconds = 0;
};
BatchTotals batch_totals;

const char *preset_name(fg_preset preset) {
    switch (preset) {
        case FG_LZ: return "lz";
        case FG_FAST: return "fast";
        case FG_HIGH: return "high";
        case FG_EXTREME: return "extreme";
        default: return "unknown";
    }
}

void report_success(const Options &opt, const std::string &name, const fs::path &target,
                    const char *backend, uint64_t input_bytes, size_t output_bytes,
                    double seconds, std::string &json_out, bool to_stdout = false,
                    bool is_archive = false, [[maybe_unused]] uint64_t members = 0,
                    [[maybe_unused]] uint64_t skipped = 0, bool fg_input = false) {
    const auto raw_bytes = opt.decode ? output_bytes : input_bytes;
    const double mbps = seconds > 0 ? double(raw_bytes) / seconds / 1e6 : 0.0;
    const double ratio = input_bytes ? 100.0 * double(output_bytes) / double(input_bytes) : 0.0;
    if (opt.json) {
        char sec_buf[32], mbps_buf[32], ratio_buf[32];
        std::snprintf(sec_buf, sizeof(sec_buf), "%.6f", seconds);
        std::snprintf(mbps_buf, sizeof(mbps_buf), "%.2f", mbps);
        std::snprintf(ratio_buf, sizeof(ratio_buf), "%.2f", ratio);
        const char *act = opt.decode ? "decompress" : (is_archive ? "archive" : "compress");
        const auto dst_str = to_stdout ? std::string("-")
            : std::string(reinterpret_cast<const char *>(target.u8string().c_str()));
        json_out = "{\"action\":\"" + std::string(act) + "\",\"source\":\"" + fg_cli::json_escape(name) +
            "\",\"destination\":\"" + fg_cli::json_escape(dst_str) + "\",\"backend\":\"" + backend +
            "\",\"input_bytes\":" + std::to_string(static_cast<unsigned long long>(input_bytes)) +
            ",\"output_bytes\":" + std::to_string(output_bytes) +
            ",\"stored_pct\":" + stored_percent(opt.decode ? input_bytes : output_bytes, raw_bytes) +
            ",\"ratio_pct\":" + ratio_buf + ",\"mb_per_s\":" + mbps_buf +
            ",\"seconds\":" + sec_buf;
#ifdef FG_ARCHIVE
        if (is_archive) {
            json_out += ",\"members\":" + std::to_string(static_cast<unsigned long long>(members)) +
                ",\"skipped\":" + std::to_string(static_cast<unsigned long long>(skipped));
        }
#endif
        if (opt.verify) json_out += ",\"verified\":true";
        if (opt.remove_source) {
            json_out += ",\"source_removed\":true";
        }
        json_out += "}";
    } else if (!opt.quiet && interactive_stderr() && !opt.verbose) {
        const auto destination = target.u8string();
        const std::string dest = to_stdout ? std::string("-")
            : std::string(reinterpret_cast<const char *>(destination.c_str()));
        const std::string arrow = std::string(" ") + err_glyphs.arrow + " ";
        const std::string dot = std::string(" ") + err_glyphs.dot + " ";
        const bool uni = glyph_unicode(err_glyphs);
        const char *times = uni ? "\xc3\x97" : "x";
        const std::string col1 = name + arrow + dest;
        std::string col2 = si_bytes(input_bytes) + arrow + si_bytes(output_bytes);
        std::string col3;
        if (!opt.decode && input_bytes) {
            char buf[64];
            std::snprintf(buf, sizeof buf, "%.1f%%%s%.2f%s",
                          100.0 * double(output_bytes) / double(input_bytes),
                          dot.c_str(), double(input_bytes) / double(std::max<size_t>(output_bytes, 1)),
                          times);
            col3 = buf;
        }
        std::string col4 = si_rate(mbps);
        std::string info;
        if (opt.decode) {
            info = backend;
        } else {
            const char *disp_backend = backend;
            std::string backend_label = backend;
            if (opt.backend == FG_BACKEND_AUTO && !std::strcmp(backend, "cpu"))
                backend_label = "auto(cpu)";
            else if (opt.backend == FG_BACKEND_AUTO)
                backend_label = "cuda";
            (void)disp_backend;
            info = std::string(preset_name(opt.preset)) + dot + backend_label;
        }
#ifdef FG_ARCHIVE
        if (is_archive) {
            info += dot + comma_uint(members) + (members == 1 ? " file" : " files");
            if (skipped) info += dot + comma_uint(skipped) + " skipped";
        }
#endif
        if (opt.verify) info += dot + "verified";
        std::string line;
        line += err_style.ok;
        line += err_glyphs.ok;
        line += err_style.reset;
        line += ' ';
        line += col1;
        const size_t col1_width = display_width(col1) + 2;
        for (size_t i = col1_width; i < 24; ++i) line += ' ';
        if (col1_width >= 24) line += ' ';
        line += col2;
        line += "   ";
        line += col3;
        for (size_t i = display_width(col3); i < 13; ++i) line += ' ';
        line += "   ";
        line += col4;
        line += "   ";
        line += err_style.dim;
        line += info;
        line += err_style.reset;
        std::fprintf(stderr, "%s\n", line.c_str());
        batch_totals.count += 1;
        batch_totals.input += input_bytes;
        batch_totals.output += output_bytes;
        batch_totals.raw += raw_bytes;
        batch_totals.seconds += seconds;
    } else if (opt.verbose && !opt.quiet && opt.decode) {
        const std::string arrow = std::string(" ") + err_glyphs.arrow + " ";
        std::fprintf(stderr, "%s [%s]: %s%s%s bytes restored in %.3f s (%.2f MB/s)%s%s%s\n",
                     name.c_str(), backend, comma_uint(input_bytes).c_str(), arrow.c_str(),
                     comma_uint(output_bytes).c_str(), seconds, mbps,
                     err_style.ok, opt.verify ? " verified" : "", err_style.reset);
    } else if (opt.verbose && !opt.quiet) {
        const std::string arrow = std::string(" ") + err_glyphs.arrow + " ";
        const std::string dot = std::string(" ") + err_glyphs.dot + " ";
        std::fprintf(stderr, "%s [%s%s%s]: %s%s%s bytes in %.3f s (%.2f MB/s, %.2f%%)%s%s%s\n",
                     name.c_str(), backend, dot.c_str(), preset_name(opt.preset),
                     comma_uint(input_bytes).c_str(), arrow.c_str(),
                     comma_uint(output_bytes).c_str(), seconds, mbps, ratio,
                     err_style.ok, opt.verify ? " verified" : "", err_style.reset);
    }
    if (fg_input && !opt.decode && !opt.quiet && interactive_stderr())
        std::fputs("  hint: already a Fulgur archive; restore with fulgur -d\n", stderr);
}

// Each slot owns its buffers and handles. The caller participates so thread
// creation failure simply reduces concurrency.
template<class Task>
void chunk_io(size_t count, Task task) {
    const unsigned workers = count < 8 ? 1 : std::min(8u, fg::available_threads());
    std::atomic<size_t> next{0};
    std::array<std::thread, 7> threads;
    std::array<std::exception_ptr, 8> failures{};
    auto run = [&](unsigned worker) {
        while (!interrupted) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            try {
                task(i);
            } catch (...) {
                failures[worker] = std::current_exception();
                break;
            }
        }
    };
    for (unsigned i = 1; i < workers; ++i) {
        try {
            threads[i - 1] = std::thread(run, i);
        } catch (const std::system_error &) {
            break;
        } catch (const std::bad_alloc &) {
            break;
        }
    }
    run(0);
    for (auto &thread : threads) if (thread.joinable()) thread.join();
    for (const auto &failure : failures) if (failure) std::rethrow_exception(failure);
}

struct PreparedFile {
    OpenFile input;
    fs::path source, target;
    fg_cli::SourceFileInfo initial;
    size_t written = 0;
    const unsigned char *data = nullptr;
};

struct SmallBatch {
    static constexpr size_t limit = 256;
    std::array<PreparedFile, limit> files;
    std::vector<unsigned char> raw, output;
    size_t first = 0, count = 0;
    fg_backend backend = FG_BACKEND_NONE;
    std::chrono::steady_clock::duration per_file{};

    // Stop at the first ineligible input. The ordinary stream path handles
    // errors, archive recognition, unknown sizes and explicit CUDA restores.
    void prepare(const Options &opt, size_t begin, Encoder &encoder,
                 HybridRuntime *hybrid,
                 const std::set<FileIdentity> &batch_inputs,
                 const std::vector<fs::path> &flat_targets,
                 const std::set<FileIdentity> &flat_outputs) {
        const auto start = std::chrono::steady_clock::now();
        first = begin;
        count = 0;
        raw.clear();
        size_t total = 0;
        const bool checked = opt.stream_checksum.value_or(true);
        size_t offsets[limit], sizes[limit], capacities[limit], written[limit];
        const void *srcs[limit];
        void *dsts[limit];
        fg_status statuses[limit];
        for (; count < limit && begin + count < opt.inputs.size() && !interrupted; ++count) {
            const auto i = begin + count;
            const auto &name = opt.inputs[i];
            if (name == "-") break;
            const auto source = argument_path(name);
            std::error_code error;
            fs::path target;
            if (!fs::is_regular_file(source, error) ||
                !check_target(opt, source, name, flat_targets.empty() ? fs::path{} : flat_targets[i],
                              false, target, batch_inputs, flat_outputs, false)) break;
            OpenFile input(open_input(source));
            auto &file = files[count];
            if (!input) {
                // Leave a descriptor available for the staged output.
                if (count) files[--count].input.reset();
                break;
            }
            if (file.initial.query(input_handle(input.get())) || !file.initial.regular() ||
                file.initial.size() > (2u << 20)) break;
            const size_t size = static_cast<size_t>(file.initial.size());
            if (total + size > (32u << 20)) break;
            offsets[count] = total + count; // private growth probe byte per slot
            total += size;
            sizes[count] = size;
            file.input = std::move(input);
            file.source = source;
            file.target = std::move(target);
            file.data = nullptr;
        }
        if (!count || interrupted) return;
        raw.resize(total + count);
        bool ready[limit]{};
        chunk_io(count, [&](size_t i) {
            auto *input = files[i].input.get();
            ready[i] = std::fread(raw.data() + offsets[i], 1, sizes[i] + 1, input) == sizes[i] &&
                       !std::ferror(input);
        });
        const size_t opened = count;
        total = 0;
        for (count = 0; count < opened && ready[count]; ++count) {
            const size_t size = sizes[count], offset = offsets[count];
            size_t capacity;
            if (opt.decode) {
                fg_frame_info info{};
                info.struct_size = sizeof(info);
                if (!size || fg_inspect(raw.data() + offset, size, &info) != FG_OK ||
                    info.format == FG_FORMAT_FGAR || !(info.flags & FG_FRAME_SIZE_KNOWN) ||
                    info.decoded_size > (16u << 20)) break;
                capacity = static_cast<size_t>(info.decoded_size);
            } else {
                capacity = checked ? fg_compress_checked_bound(size) : fg_compress_bound(size);
                if (!capacity) break;
            }
            const auto span = std::max<size_t>(1, capacity);
            if (span > (64u << 20) - total) break;
            total += span;
            capacities[count] = capacity;
        }
        for (size_t i = count; i < opened; ++i) files[i].input.reset();
        if (!count || interrupted) return;
        output.resize(total);
        size_t out = 0;
        for (size_t i = 0; i < count; ++i) {
            srcs[i] = raw.data() + offsets[i];
            dsts[i] = output.data() + out;
            out += std::max<size_t>(1, capacities[i]);
        }
        if (opt.decode) {
            fg_decompress_batch(srcs, sizes, dsts, capacities, written, statuses, count);
        } else {
            fg_encoder *active_enc = nullptr;
#ifdef FG_CUDA
            if (hybrid && hybrid->active()) {
                uint64_t chunk_raw = 0;
                uint64_t eligible_raw = 0;
                for (size_t i = 0; i < count; ++i) {
                    chunk_raw += sizes[i];
                    if (sizes[i] >= (128ULL << 10)) eligible_raw += sizes[i];
                }
                // Very small standalone files (< 128 KiB avg) compress faster and denser
                // on multi-core CPU v10 than per-file GPU v19 kernel launches.
                const bool chunk_gpu_worthy = count > 0 && (chunk_raw / count) >= (128ULL << 10);
                active_enc = chunk_gpu_worthy
                    ? fg::hybrid_session_gpu_encoder(hybrid->session.get())
                    : nullptr;
                if (active_enc) {
                    backend = FG_BACKEND_CUDA;
                    fg_compress_batch(active_enc, srcs, sizes, dsts, capacities, written, statuses,
                                      count, checked);
                    hybrid->note_processed(eligible_raw);
                    hybrid->report_verbose_once(opt, true, false);
                } else {
                    if (!hybrid->cpu_encoder) {
                        fg_encoder *raw_cpu = nullptr;
                        if (fg_encoder_create_with_backend(&raw_cpu, opt.preset, FG_BACKEND_CPU, -1) != FG_OK)
                            return;
                        hybrid->cpu_encoder.reset(raw_cpu);
                    }
                    active_enc = hybrid->cpu_encoder.get();
                    backend = FG_BACKEND_CPU;
                    const auto t_cpu0 = std::chrono::steady_clock::now();
                    fg_compress_batch(active_enc, srcs, sizes, dsts, capacities, written, statuses,
                                      count, checked);
                    const double cpu_sec = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_cpu0).count();
                    if (cpu_sec > 0.0005 && chunk_raw > 0) {
                        const double inst = (double(chunk_raw) / 1e6) / cpu_sec;
                        hybrid->live_cpu_mbps = hybrid->live_cpu_mbps > 0.0
                            ? (0.5 * hybrid->live_cpu_mbps + 0.5 * inst) : inst;
                    }
                    hybrid->note_processed(eligible_raw);
                    if (chunk_gpu_worthy &&
                        !fg::hybrid_session_gpu_attempted(hybrid->session.get()) &&
                        hybrid->total_remaining_bytes > 0 &&
                        fg::hybrid_should_start_gpu(opt.preset, hybrid->total_remaining_bytes,
                                                    hybrid->live_cpu_mbps)) {
                        prefer_short_cuda_queue();
                        fg::hybrid_session_start_gpu(hybrid->session.get());
                    }
                }
            }
#else
            (void)hybrid;
#endif
            if (!active_enc) {
                if (!encoder && initialize_encoder(opt, encoder) != FG_OK) return;
                backend = fg_encoder_backend(encoder.get());
                fg_compress_batch(encoder.get(), srcs, sizes, dsts, capacities, written, statuses,
                                  count, checked);
            }
        }
        per_file = (std::chrono::steady_clock::now() - start) / static_cast<int>(count);
        for (size_t i = 0; i < count; ++i) {
            if (statuses[i] != FG_OK) continue;
            files[i].written = written[i];
            files[i].data = static_cast<const unsigned char *>(dsts[i]);
        }
    }
};

struct ChunkOutput {
    Staging staging{false};
    std::optional<FileIdentity> verified_id;
    const char *message = nullptr;
    std::error_code error;
    bool source_error = false;
    bool published = false, removed = false;

    void fail(const char *what, std::error_code ec = {}, bool source = false) {
        message = what;
        error = ec;
        source_error = source;
    }
};

// Return false only before publication starts. Mixed codec failures and aliased
// inputs need the ordinary ordered retry and backend selection path.
bool publish_chunk(SmallBatch &batch, const Options &opt,
                   const std::set<FileIdentity> &batch_inputs,
                   std::set<FileIdentity> &flat_outputs, bool flat,
                   std::vector<std::string> &json_records, bool &success) {
    // Keep batched encoding, but route --verify, --rm, and --sync through the
    // single-output publication path for uniform symlink, identity, and durability checks.
    if (opt.verify || opt.remove_source || opt.sync_output || batch.count < 8) return false;
    std::set<FileIdentity> seen;
    for (size_t i = 0; i < batch.count; ++i) {
        auto &file = batch.files[i];
        if (!file.data || !input_matches_file(file.input.get(), file.source)) return false;
        const auto id = file_identity(file.source);
        if (!id || !seen.insert(*id).second) return false;
    }
    const auto start = std::chrono::steady_clock::now();
    std::vector<ChunkOutput> results(batch.count);
    chunk_io(batch.count, [&](size_t i) {
        auto &file = batch.files[i];
        auto &r = results[i];
        try {
            OpenFile out(create_staged_output(file.target, r.staging.path));
            if (!out) return r.fail("cannot open destination", stdio_error());
            r.staging.owned = true;
            if (interrupted) return r.fail("interrupted", {}, true);
            if (std::fwrite(file.data, 1, file.written, out.get()) != file.written)
                return r.fail("cannot write output", stdio_error());
            fg_cli::SourceFileInfo current;
            if (auto ec = current.query(input_handle(file.input.get())))
                return r.fail("cannot recheck input", ec, true);
            if (!current.matches(file.initial) || !input_matches_file(file.input.get(), file.source))
                return r.fail(opt.decode ? "input changed during decompression" :
                                           "input changed during compression", {}, true);
            if (auto ec = apply_source_metadata(out.get(), file.initial, false))
                return r.fail("cannot flush output", ec);
            if (opt.remove_source && !interrupted) {
                if (auto ec = sync_staged_output(out.get()))
                    return r.fail("cannot sync output (source kept)", ec);
            }
            if (std::fclose(out.release())) return r.fail("cannot flush output", stdio_error());
            if (opt.remove_source) {
                r.verified_id = file_identity(r.staging.path);
                if (!r.verified_id) return r.fail("cannot identify staged output (source kept)");
            }
        } catch (const std::bad_alloc &) {
            r.fail("cannot stage output", std::make_error_code(std::errc::not_enough_memory));
        }
    });
    // Under descriptor pressure retry through the single-output path.
    for (const auto &r : results)
        if (r.error == std::errc::too_many_files_open ||
            r.error == std::errc::too_many_files_open_in_system) return false;
    auto publish = [&](size_t i) {
        auto &file = batch.files[i];
        auto &r = results[i];
        if (r.message || interrupted) return;
        if (auto ec = publish_file(r.staging, file.target, opt.force, opt.remove_source))
            return r.fail("cannot publish destination", ec);
        r.published = true;
    };
    // Forced flat names can alias on case-insensitive filesystems. Commit
    // those renames in order so each identity is visible to the next check.
    const bool ordered = flat && opt.force;
    for (size_t i = 0; i < batch.count && !interrupted; ++i) {
        auto &file = batch.files[i];
        auto &r = results[i];
        if (r.message) continue;
        if (opt.force) {
            const auto id = file_identity(file.target);
            if (input_matches_file(file.input.get(), file.target))
                r.fail("destination is the input");
            else if (id && batch_inputs.count(*id))
                r.fail("destination is another input in this batch");
            else if (id && flat_outputs.count(*id))
                r.fail("destination is another output in this batch");
        }
        if (ordered) {
            publish(i);
            if (r.published) {
                if (auto id = file_identity(file.target)) flat_outputs.insert(*id);
            }
        }
    }
    chunk_io(batch.count, [&](size_t i) {
        auto &file = batch.files[i];
        auto &r = results[i];
        if (!ordered) publish(i);
        if (!r.published || !opt.remove_source) return;
#ifndef _WIN32
        if (auto ec = sync_output_directory(file.target))
            return r.fail("cannot sync destination directory (source kept)", ec);
#endif
        if (interrupted) return r.fail("interrupted (source kept)", {}, true);
        if (r.verified_id && !(file_identity(file.target) == r.verified_id))
            return r.fail("verified output changed (source kept)");
        fg_cli::SourceFileInfo current;
        if (auto ec = current.query(input_handle(file.input.get())))
            return r.fail("cannot recheck input (source kept)", ec, true);
        if (!current.matches(file.initial) || !input_matches_file(file.input.get(), file.source))
            return r.fail("input changed (source kept)", {}, true);
        file.input.reset();
        if (interrupted) return r.fail("interrupted (source kept)", {}, true);
        std::error_code ec;
        fs::remove(file.source, ec);
        if (ec) r.fail("cannot remove source file", ec, true);
        else r.removed = true;
    });
    const auto elapsed = batch.per_file +
        (std::chrono::steady_clock::now() - start) / static_cast<int>(batch.count);
    const auto backend = !opt.decode && batch.backend == FG_BACKEND_CUDA ? "cuda" : "cpu";
    for (size_t i = 0; i < batch.count; ++i) {
        auto &file = batch.files[i];
        file.input.reset();
        const auto &name = opt.inputs[batch.first + i];
        auto &r = results[i];
        std::string json;
        if (!r.message && !r.published) r.fail("interrupted", {}, true);
        if (!r.message && opt.remove_source && !r.removed)
            r.fail("interrupted (source kept)", {}, true);
        if (r.message) {
            last_error_message.clear();
            path_error(r.source_error ? file.source : file.target, r.message, r.error);
            success = false;
            batch_totals.failed += 1;
            if (opt.json) json = json_failure(name, last_error_message);
        } else {
            report_success(opt, name, file.target, backend, file.initial.size(), file.written,
                           std::chrono::duration<double>(elapsed).count(), json);
        }
        if (opt.json) {
            if (opt.jsonl) {
                std::printf("%s\n", json.c_str());
                std::fflush(stdout);
            } else {
                json_records.push_back(std::move(json));
            }
        }
    }
    return true;
}

#ifdef FG_ARCHIVE
struct TarStream {
    fg_read_fn read;
    fg_write_fn write;
    void *user;
    Digest &digest;

    static fg_status pull(void *opaque, void *data, size_t size, size_t *count) {
        auto &stream = *static_cast<TarStream *>(opaque);
        auto status = stream.read(stream.user, data, size, count);
        if (status == FG_OK && *count) stream.digest.add(data, *count);
        return status;
    }
    static fg_status push(void *opaque, const void *data, size_t size) {
        auto &stream = *static_cast<TarStream *>(opaque);
        return stream.write(stream.user, data, size);
    }
};
#endif

struct Verification {
    FileIO encoded;
    FILE *source = nullptr;
    uint64_t offset = 0;
    const char *failure = nullptr;
    std::unique_ptr<unsigned char[]> buffer;
    static constexpr size_t capacity = 256u << 10;
#ifdef FG_ARCHIVE
    Digest decoded;
#endif

    static fg_status compare(void *opaque, const void *data, size_t size) {
        auto &v = *static_cast<Verification *>(opaque);
        if (interrupted) return FG_IO_ERROR;
#ifdef FG_ARCHIVE
        if (!v.source) {
            v.decoded.add(data, size);
            v.offset += size;
            return FG_OK;
        }
#endif
        auto bytes = static_cast<const unsigned char *>(data);
        while (size && !interrupted) {
            const size_t wanted = std::min(size, capacity);
            const size_t got = std::fread(v.buffer.get(), 1, wanted, v.source);
            if (std::memcmp(bytes, v.buffer.get(), got)) {
                v.offset += std::mismatch(bytes, bytes + got, v.buffer.get()).first - bytes;
                v.failure = "byte mismatch";
                return FG_IO_ERROR;
            }
            v.offset += got;
            if (got != wanted) {
                v.failure = std::ferror(v.source) ? "source read error" : "decoded data exceeds source length";
                return FG_IO_ERROR;
            }
            bytes += got;
            size -= got;
        }
        return interrupted ? FG_IO_ERROR : FG_OK;
    }
};

bool verify_output(const fs::path &path, const fs::path &source, FileIO &io,
                   uint64_t expected, const fg_cli::SourceFileInfo &initial, const Sfx *sfx
#ifdef FG_ARCHIVE
                   , const Digest &tar
#endif
                   ) {
    if (io.input && !input_matches_file(io.input, source)) {
        path_error(source, "verification failed: source replaced");
        return false;
    }
    OpenFile staged(open_input(path));
    if (!staged) {
        path_error(path, "verification failed opening staged output", stdio_error());
        return false;
    }
    fg_cli::SourceFileInfo written;
    if (written.query(input_handle(staged.get())) || !written.regular() ||
        written.size() != io.output_bytes) {
        path_error(source, "verification failed: staged output size changed");
        return false;
    }
    Verification v;
    v.encoded.input = staged.get();
    v.encoded.total_input_bytes = io.output_bytes;
    if (sfx) {
        Sfx check;
        uint64_t length;
        if (check.probe(staged.get(), length) != Sfx::Kind::embedded ||
            std::memcmp(check.trailer, sfx->trailer, sizeof check.trailer) ||
            !check.validate(v.encoded)) {
            path_error(path, "verification failed: corrupt SFX");
            return false;
        }
    }
    v.source = io.input;
    if (v.source) {
        if (!seek_input(io, 0)) {
            path_error(source, "verification failed rewinding source", io.read_error);
            return false;
        }
        v.buffer.reset(new unsigned char[Verification::capacity]);
    }
#ifdef FG_ARCHIVE
    else {
        // FGAR v1 precedes the codec stream. Check the version and reserved bytes too.
        constexpr unsigned char signature[] = {'F', 'G', 'A', 'R', 1, 0, 0, 0};
        unsigned char header[sizeof signature];
        if (std::fread(header, 1, sizeof header, staged.get()) != sizeof header ||
            std::memcmp(header, signature, sizeof header)) {
            path_error(source, "verification failed: invalid archive signature");
            return false;
        }
        v.encoded.input_bytes = sizeof header;
    }
#endif
    if (io.progress_label) {
        v.encoded.progress_label = "verify";
        v.encoded.progress_name = source.filename().empty() ? std::string("-")
            : std::string(reinterpret_cast<const char *>(source.filename().u8string().c_str()));
        v.encoded.start_time = std::chrono::steady_clock::now();
        emit_progress(v.encoded, false);
    }
    const auto status = fg_decompress_stream(
        [](void *ctx, void *dst, size_t size, size_t *count) {
            return read_file(&static_cast<Verification *>(ctx)->encoded, dst, size, count);
        }, Verification::compare, &v);
    clear_progress(v.encoded);
    if (interrupted) v.failure = "interrupted";
    else if (!v.failure && status != FG_OK) v.failure = fg_status_string(status);
    else if (!v.failure && (v.offset != expected || v.encoded.input_bytes != v.encoded.total_input_bytes))
        v.failure = "length mismatch";
    if (!v.failure && v.source) {
        fg_cli::SourceFileInfo current;
        if (std::fgetc(v.source) != EOF || std::ferror(v.source) ||
            current.query(input_handle(v.source)) || !current.matches(initial) ||
            !input_matches_file(v.source, source))
            v.failure = "source changed or unreadable";
    }
#ifdef FG_ARCHIVE
    if (!v.failure && !v.source && !XXH128_isEqual(tar.value(), v.decoded.value()))
        v.failure = "tar digest mismatch";
#endif
    fg_cli::SourceFileInfo after;
    if (!v.failure && (after.query(input_handle(staged.get())) || !after.matches(written) ||
                       !input_matches_file(staged.get(), path)))
        v.failure = "staged output changed";
    if (v.failure) {
        path_error(source, ("verification failed: " + std::string(v.failure) +
                            " at decoded offset " + std::to_string(v.offset)).c_str());
        return false;
    }
    return true;
}

bool process(const Options &opt, const std::string &name, Encoder &encoder,
#ifdef FG_CUDA_DEVICE_API
             CudaDecoder &cuda_decoder,
#endif
             HybridRuntime *hybrid,
             bool &backend_failed, const std::set<FileIdentity> &batch_inputs,
             const fs::path &flat_target, std::set<FileIdentity> &flat_outputs,
             std::string &json_out, PreparedFile *prepared, fg_backend prepared_backend,
             std::chrono::steady_clock::duration batch_time, bool is_last_input) {
    if (opt.info) return inspect_stream_info(opt, name, json_out);
    if (opt.test) {
        return inspect_or_extract(opt, name,
#ifdef FG_CUDA_DEVICE_API
                                  cuda_decoder,
#endif
                                  json_out);
    }
    const bool from_stdin = name == "-";
    const bool to_stdout = opt.stdout_output || opt.output == "-";
    const auto start = std::chrono::steady_clock::now();
    auto source = argument_path(name);
    fs::path target;
    std::error_code error;
    if (opt.remove_source) {
        std::error_code sym_error;
        const auto st = fs::symlink_status(source, sym_error);
        if (!sym_error && fs::is_symlink(st)) {
            path_error(source, "--rm does not remove symbolic links");
            return false;
        }
        if (!fs::is_regular_file(source, error)) {
            path_error(source, "--rm requires a regular file", error);
            return false;
        }
    }
    OpenFile input;
    if (prepared) input = std::move(prepared->input);
    FileIO io;
    io.start_time = start;
#ifdef FG_ARCHIVE
    if (opt.extract || opt.list) {
        return inspect_or_extract(opt, name,
#ifdef FG_CUDA_DEVICE_API
                                  cuda_decoder,
#endif
                                  json_out);
    }
    // Keep automatic extraction limited to regular files and replay the
    // bytes from this open stream to whichever decoder handles the input.
    if (!prepared && opt.decode && !from_stdin && fs::is_regular_file(source, error)) {
        input = open_decode_input(source);
        if (!input) {
            path_error(source, "cannot open input", stdio_error());
            return false;
        }
        io.input = input.get();
        size_t count;
        if (read_file(&io, io.prefix.data(), fg_archive::magic_size, &count) != FG_OK) {
            if (interrupted) path_error(source, "interrupted");
            else path_error(source, "cannot read input", io.read_error);
            return false;
        }
        io.prefix_size = count;
        if (fg_archive::has_magic(io.prefix.data(), count)) {
            if (to_stdout) {
                path_error(source, "is a directory archive; use --extract -o DIRECTORY (or --extract -O to write members to stdout)");
                return false;
            }
            if (!flat_target.empty()) {
                path_error(source, "use --extract -o DIRECTORY for directory archives");
                return false;
            }
            if (opt.remove_source) {
                path_error(source, "--rm does not apply to directory archives. Omit --rm to extract");
                return false;
            }
            return inspect_or_extract(opt, name,
#ifdef FG_CUDA_DEVICE_API
                                      cuda_decoder,
#endif
                                      json_out, std::move(input), io);
        }
    }
    const bool is_archive = opt.archive || (!opt.decode && !from_stdin && fs::is_directory(source, error));
    std::vector<fs::path> archive_inputs;
    if (is_archive) {
        if (!flat_target.empty()) {
            path_error(source, "--output-dir-flat requires regular files");
            return false;
        }
        source = fs::absolute(source, error).lexically_normal();
        if (source.filename().empty()) source = source.parent_path();
        if (opt.archive) {
            for (const auto &in : opt.inputs) archive_inputs.push_back(argument_path(in));
        } else archive_inputs.push_back(source);
        for (auto &in : archive_inputs) {
            in = fs::absolute(in, error).lexically_normal();
            if (in.filename().empty()) in = in.parent_path();
            if (error || in.filename().empty() || !fg_archive::safe_ancestors(in.parent_path(), error)) {
                error_label_line("archive source must have a link-free parent");
                return false;
            }
        }
        for (size_t i = 0; i < archive_inputs.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                if (fg_archive::contains(archive_inputs[i].filename(), archive_inputs[j].filename()) &&
                    fg_archive::contains(archive_inputs[j].filename(), archive_inputs[i].filename())) {
                    error_label_line("duplicate archive root names");
                    return false;
                }
    }
#else
    constexpr bool is_archive = false;
#endif
    if (opt.verify && !is_archive && !fs::is_regular_file(source, error)) {
        path_error(source, "--verify requires a regular input file", error);
        return false;
    }
    if (!is_archive && !opt.recursive && opt.filtered()) {
        path_error(source, "--include/--exclude require a directory archive or --recursive");
        return false;
    }
    if (!to_stdout) {
        if (!check_target(opt, source, name, flat_target, is_archive, target,
                          batch_inputs, flat_outputs, true)) return false;
#ifdef FG_ARCHIVE
        if (is_archive) {
            // Publication replaces the final directory entry, even if it is
            // a symlink. Resolve the parent to find where staging takes place.
            const auto parent = target.has_parent_path() ? target.parent_path() : fs::path(".");
            const auto absolute_parent = fs::weakly_canonical(parent, error);
            if (error) {
                path_error(target, "cannot resolve archive destination", error);
                return false;
            }
            const auto absolute_target = (absolute_parent / target.filename()).lexically_normal();
            for (const auto &in : archive_inputs) {
                const auto absolute_input = fs::weakly_canonical(in, error);
                if (error || fg_archive::contains(absolute_input, absolute_target)) {
                    path_error(target, "archive output is inside an input path");
                    return false;
                }
            }
        }
#endif
    }

    if (live_progress) {
        io.progress_label = opt.decode ? "restore" : is_archive ? "archive" : "compress";
        std::string progress_name = from_stdin ? std::string("stdin")
            : std::string(reinterpret_cast<const char *>(source.filename().u8string().c_str()));
        if (progress_name.empty()) progress_name = name == "-" ? "stdin" : name;
        if (is_archive) progress_name += "/";
        io.progress_name = progress_name;
        io.next_progress = start + std::chrono::milliseconds(500);
    }
    Staging staging(false);
    if (!input && !is_archive && !from_stdin)
        input = opt.decode ? open_decode_input(source) : OpenFile(open_input(source));
    if (!is_archive) io.input = from_stdin ? stdin : input.get();
    if (!is_archive && !io.input) {
        path_error(source, "cannot open input", stdio_error());
        return false;
    }
    fg_cli::SourceFileInfo initial;
    bool regular_input = false;
    // A regular stdin may already be positioned inside a file by the caller.
    int64_t input_position = 0;
    const auto source_handle = input_handle(io.input);
    if (source_handle != invalid_input_handle) {
        const auto inspect_error = initial.query(source_handle);
        if (inspect_error) {
            if (!opt.decode && !from_stdin) {
                path_error(source, "cannot inspect input", inspect_error);
                return false;
            }
        } else if (initial.regular()) {
            if (from_stdin) input_position = stdin_position();
            regular_input = input_position >= 0;
            if (regular_input) io.total_input_bytes = remaining_file_size(initial, input_position);
        }
    }
    if (opt.verify && !is_archive && !regular_input) {
        path_error(source, "--verify requires a regular input file");
        return false;
    }
    if (opt.remove_source && !regular_input) {
        path_error(source, "--rm requires a regular file");
        return false;
    }
    OpenFile output(to_stdout ? nullptr : create_staged_output(target, staging.path));
    staging.owned = bool(output);
    io.output = to_stdout ? stdout : output.get();
    if (!io.output) {
        const auto open_error = stdio_error();
        path_error(target, "cannot open destination", open_error);
        return false;
    }

    const bool pipelined = opt.preset == FG_HIGH && (regular_input || is_archive);
#ifdef FG_ARCHIVE
    Digest tar;
#endif
    auto compress_stream = [&](fg_encoder *input_encoder, fg_read_fn reader,
                               fg_write_fn writer, void *user) {
        bool read_ahead = pipelined || (regular_input && io.total_input_bytes >= (16ULL << 20) &&
            opt.preset != FG_EXTREME);
#ifdef FG_CUDA
        // A one-shot file needs two full batches to use the extra slot.
        constexpr uint64_t min_shared_input = 16ULL << 20;
        if (regular_input && opt.inputs.size() == 1 && io.total_input_bytes < min_shared_input &&
            fg_encoder_backend(input_encoder) == FG_BACKEND_CUDA)
            read_ahead = false;
#endif
#ifdef FG_ARCHIVE
        TarStream stream{reader, writer, user, tar};
        if (opt.verify && is_archive) {
            tar.reset(); // Discard bytes from a failed GPU attempt.
            reader = TarStream::pull;
            writer = TarStream::push;
            user = &stream;
        }
#endif
        if (opt.stream_checksum.value_or(true))
            return fg_compress_stream_checked(input_encoder, reader, writer, user, read_ahead);
        auto encode = read_ahead ? fg_compress_stream_pipelined : fg_compress_stream;
        return encode(input_encoder, reader, writer, user);
    };
    std::string detail;
    fg_status status = interrupted ? FG_IO_ERROR : FG_OK;
    bool handled_by_worker = false;
    fg_backend worker_backend = FG_BACKEND_NONE;
    DecodeContext decoder{opt, io
#ifdef FG_CUDA_DEVICE_API
        , cuda_decoder
#endif
    };
#if defined(__linux__) && defined(FG_CUDA) && !defined(FG_CLI_RETRY_TEST)
    if (status == FG_OK && !interrupted && !is_archive && !opt.sfx && !prepared &&
        regular_input && !from_stdin && !encoder && io.input && !(to_stdout && stdout_pipe)) {
        const auto policy = worker_policy(opt);
        if (policy != fg_worker::DaemonPolicy::Disabled) {
            // AUTO Fast/Balanced/High compression uses HybridSession for cold starts,
            // pipes, archives, --sfx, and large live-TTY progress jobs. When the GPU
            // session is already warm on a regular file (and live TTY progress won't
            // fire), direct FD passing eliminates memfd page faults and extra copies
            // while keeping exact FGIC checksums, staging, --verify, --rm, SIGINT,
            // and transactional CPU fallback.
            const bool hybrid_owns_encode = !opt.decode && hybrid && hybrid->active();
            const bool warm_session = hybrid_owns_encode
                ? fg::hybrid_session_gpu_ready(hybrid->session.get())
                : fg_worker::is_running(executable_path(), opt.device);
            const bool warm_auto_direct = hybrid_owns_encode && warm_session &&
                (!live_progress || io.total_input_bytes < (256ULL << 20)) &&
                fg::hybrid_should_start_gpu(opt.preset, io.total_input_bytes, 0.0, true);
            const bool want_encode = !opt.decode &&
                ((!hybrid_owns_encode && compression_backend(opt) != FG_BACKEND_CPU) ||
                 warm_auto_direct);
            const bool want_decode = opt.decode && (opt.backend == FG_BACKEND_CUDA || opt.device >= 0 ||
                (opt.backend == FG_BACKEND_AUTO && io.total_input_bytes >= FG_CLI_AUTO_DECODE_MIN_BYTES) ||
                (opt.backend == FG_BACKEND_AUTO && warm_session && io.total_input_bytes >= (32ULL << 20)));
            if (want_encode || want_decode) {
                fg_worker::JobRequest jreq{};
                jreq.decode = opt.decode;
                jreq.test_only = false;
                jreq.checked = opt.stream_checksum.value_or(true);
                jreq.pipelined = pipelined || (io.total_input_bytes >= (16ULL << 20) &&
                                               opt.preset != FG_EXTREME);
                if (opt.inputs.size() == 1 && io.total_input_bytes < (16ULL << 20))
                    jreq.pipelined = false;
                jreq.preset = opt.preset;
                jreq.device = opt.device;
                jreq.in_fd = fileno(io.input);
                if (io.output && std::fflush(io.output) != 0) {
                    io.write_error = stdio_error();
                    status = FG_IO_ERROR;
                }
                jreq.out_fd = io.output ? fileno(io.output) : -1;
                jreq.input_offset = static_cast<uint64_t>(input_position);
                jreq.input_size = io.total_input_bytes;
                if (!opt.decode) {
                    const ssize_t sn = ::pread(jreq.in_fd, io.sniff.data(), io.sniff.size(),
                                               static_cast<off_t>(jreq.input_offset));
                    if (sn > 0) io.sniff_size = static_cast<size_t>(sn);
                }
                const bool allow_spawn = warm_auto_direct
                    ? false
                    : (!opt.decode || opt.backend == FG_BACKEND_CUDA ||
                       opt.device >= 0 || io.total_input_bytes >= FG_CLI_AUTO_DECODE_MIN_BYTES);
                const auto jres = status == FG_OK
                    ? fg_worker::run_job(executable_path(), policy, jreq, interrupted, allow_spawn)
                    : fg_worker::JobResult{};
                if (jres.outcome == fg_worker::Outcome::Completed) {
                    handled_by_worker = true;
                    status = jres.status;
                    worker_backend = jres.backend;
                    io.prefix_offset = io.prefix_size = 0;
                    io.input_bytes = static_cast<size_t>(jres.input_bytes);
                    io.output_bytes = static_cast<size_t>(jres.output_bytes);
                    if (jres.read_error) io.read_error = jres.io_error;
                    if (jres.write_error) io.write_error = jres.io_error;
                    if (status == FG_OK && hybrid && hybrid->active())
                        hybrid->note_processed(uint64_t(io.input_bytes));
#ifdef FG_CUDA_DEVICE_API
                    if (opt.decode) {
                        decoder.used_backend = jres.backend;
                        decoder.cuda_status = jres.status;
                        decoder.use_cuda = (jres.backend == FG_BACKEND_CUDA ||
                                            recoverable_cuda_failure(jres.status));
                    }
#endif
                } else if (jres.outcome == fg_worker::Outcome::Indeterminate) {
                    // The worker may have partially written to the staged file before dying.
                    // Discard the tainted staging file and open a fresh staged output so a
                    // surviving/dying worker can never corrupt our direct retry.
                    if (!to_stdout && regular_input && seek_input(io, input_position)) {
                        output.reset();
                        std::error_code rm_ec;
                        if (staging.owned) fs::remove(staging.path, rm_ec);
                        staging.owned = false;
                        staging.path.clear();
                        output.reset(create_staged_output(target, staging.path));
                        staging.owned = bool(output);
                        io.output = output.get();
                        reset_attempt(io);
                        if (!io.output) {
                            io.write_error = stdio_error();
                            status = FG_IO_ERROR;
                        }
                    } else {
                        detail = "GPU session disconnected before completion";
                        status = FG_IO_ERROR;
                    }
                }
            }
        }
    }
#endif
    const bool use_hybrid =
#if defined(FG_CUDA) && !defined(FG_CLI_RETRY_TEST)
        status == FG_OK && !handled_by_worker && !opt.decode && !prepared &&
        !encoder && hybrid && hybrid->active();
#else
        false;
#endif
    bool hybrid_used = false;
#ifdef FG_CUDA
    fg::HybridReport hybrid_report{};
#endif
    size_t archive_software_limit = 0;
#if defined(FG_ARCHIVE) && defined(FG_CUDA)
    if (is_archive && !encoder && !use_hybrid)
        archive_software_limit = archive_software_probe_limit(opt, archive_inputs);
#endif
    std::unique_ptr<unsigned char[]> prefetch_storage;
    if (status == FG_OK && !handled_by_worker && !use_hybrid && !opt.decode && !encoder &&
        !archive_software_limit) {
#ifdef FG_CUDA
        const auto target_backend = compression_backend(opt);
        const bool overlap_init = target_backend != FG_BACKEND_CPU && !is_archive &&
                                  regular_input && !from_stdin && io.input &&
                                  io.total_input_bytes >= (1ULL << 20);
        if (overlap_init) {
            prefer_short_cuda_queue();
            fg_status init_status = FG_OK;
            std::thread init_thread([&]() {
                init_status = initialize_encoder(opt, encoder);
            });
            const size_t want = static_cast<size_t>(std::min<uint64_t>(io.total_input_bytes, 8ULL << 20));
            prefetch_storage.reset(new (std::nothrow) unsigned char[want]);
            if (prefetch_storage) {
                io.prefetch = prefetch_storage.get();
                while (io.prefetch_size < want && !interrupted) {
                    const size_t got = std::fread(prefetch_storage.get() + io.prefetch_size, 1,
                                                  want - io.prefetch_size, io.input);
                    io.prefetch_size += got;
                    if (got == 0) {
                        if (std::ferror(io.input)) io.read_error = stdio_error();
                        break;
                    }
                }
            }
            init_thread.join();
            status = init_status;
            if (status == FG_OK && io.read_error) status = FG_IO_ERROR;
            backend_failed = init_status != FG_OK;
        } else
#endif
        {
            status = initialize_encoder(opt, encoder);
            backend_failed = status != FG_OK;
        }
    }
    uint64_t archive_input_bytes = 0;
    [[maybe_unused]] bool archive_codec_failed = false;
#ifdef FG_ARCHIVE
    fg_archive::Stats archive_stats{};
#endif
    Sfx sfx;
    auto compress = [&]() -> fg_status {
        if (opt.sfx && !sfx.begin(io, opt, source, is_archive)) return FG_IO_ERROR;
#if defined(FG_CUDA) && !defined(FG_CLI_RETRY_TEST)
        if (use_hybrid && !encoder) {
            hybrid_used = true;
            prefer_short_cuda_queue();
            auto hybrid_stream_fn = [&](fg_read_fn reader, fg_write_fn writer, void *user,
                                        uint64_t known_size, uint64_t rem_hint) -> fg_status {
#ifdef FG_ARCHIVE
                TarStream stream{reader, writer, user, tar};
                if (opt.verify && is_archive) {
                    tar.reset();
                    reader = TarStream::pull;
                    writer = TarStream::push;
                    user = &stream;
                }
#endif
                fg::HybridOptions hopt{};
                hopt.preset = opt.preset;
                hopt.device = opt.device;
                hopt.checked = opt.stream_checksum.value_or(true);
                hopt.known_size = known_size;
                hopt.remaining_hint = rem_hint;
                hopt.force_no_gpu = false;
                return fg::hybrid_compress_stream(hybrid->session.get(), hopt, reader, writer,
                                                  user, &hybrid_report);
            };
#ifdef FG_ARCHIVE
            if (is_archive) {
                try {
                    const uint64_t dir_hint = quick_dir_size_hint(archive_inputs);
                    struct HybridArchiveCtx {
                        decltype(hybrid_stream_fn) &fn;
                        uint64_t hint;
                    } hctx{hybrid_stream_fn, dir_hint};
                    const fg_archive::Compression compression{
                        [](void *, bool, fg_encoder *&enc) -> fg_status {
                            if (interrupted) return FG_IO_ERROR;
                            enc = nullptr;
                            return FG_OK;
                        },
                        nullptr,
                        0,
                        [](void *context, fg_encoder *, fg_read_fn reader,
                           fg_write_fn writer, void *user) -> fg_status {
                            auto &c = *static_cast<HybridArchiveCtx *>(context);
                            return c.fn(reader, writer, user, 0, c.hint);
                        },
                        &hctx};
                    const auto arch_opt = make_archive_options(opt);
                    return fg_archive::create(archive_inputs, compression, write_file, &io,
                                              archive_input_bytes, detail, archive_codec_failed,
                                              arch_opt, &archive_stats);
                } catch (const std::bad_alloc &) {
                    return FG_NO_MEMORY;
                } catch (const std::exception &e) {
                    detail = e.what();
                    return FG_IO_ERROR;
                }
            }
#endif
            // Fast path for known-size CPU-only standalone files: delegate straight to
            // the full multi-worker pipelined CPU stream encoder (2x16 concurrent workers
            // on 32-thread hosts, zero hybrid framing overhead).
            const bool session_warm = fg::hybrid_session_gpu_ready(hybrid->session.get());
            if (regular_input && !is_archive &&
                !fg::hybrid_session_gpu_attempted(hybrid->session.get()) &&
                !fg::hybrid_should_start_gpu(opt.preset,
                                             std::max(io.total_input_bytes, hybrid->total_remaining_bytes),
                                             0.0, session_warm)) {
                if (!hybrid->cpu_encoder) {
                    fg_encoder *raw_cpu = nullptr;
                    const auto cs = fg_encoder_create_with_backend(&raw_cpu, opt.preset, FG_BACKEND_CPU, -1);
                    if (cs != FG_OK) return cs;
                    hybrid->cpu_encoder.reset(raw_cpu);
                }
                hybrid_report = {};
                return compress_stream(hybrid->cpu_encoder.get(), read_file, write_file, &io);
            }
            return hybrid_stream_fn(read_file, write_file, &io,
                                    regular_input ? io.total_input_bytes : 0,
                                    hybrid->total_remaining_bytes);
        }
#endif
#ifdef FG_ARCHIVE
        if (is_archive) {
            try {
                using CompressStream = decltype(compress_stream);
                ArchiveSelection selection{opt, encoder, backend_failed};
                const fg_archive::Compression compression{select_archive_encoder, &selection,
                    archive_software_limit,
                    [](void *context, fg_encoder *archive_encoder, fg_read_fn reader,
                       fg_write_fn writer, void *user) {
                        return (*static_cast<CompressStream *>(context))(
                            archive_encoder, reader, writer, user);
                    }, &compress_stream};
                const auto arch_opt = make_archive_options(opt);
                return fg_archive::create(archive_inputs, compression, write_file, &io,
                                          archive_input_bytes, detail, archive_codec_failed,
                                          arch_opt, &archive_stats);
            } catch (const std::bad_alloc &) {
                return FG_NO_MEMORY;
            } catch (const std::exception &e) {
                detail = e.what();
                return FG_IO_ERROR;
            }
        }
#endif
        return compress_stream(encoder.get(), read_file, write_file, &io);
    };
    if (status == FG_OK && !handled_by_worker && !interrupted) {
        if (prepared) {
            io.input_bytes = prepared->initial.size();
            status = write_file(&io, prepared->data, prepared->written);
        } else if (opt.decode) {
            decoder.prepare();
            status = decoder.run(read_file, write_file, &io);
        } else {
            status = compress();
        }
    }
#ifdef FG_CUDA
    const auto restart_io = [&](bool rewind_input) {
        if (rewind_input && !seek_input(io, input_position)) return FG_IO_ERROR;
        if (!rewind_staged_output(io.output)) {
            io.write_error = stdio_error();
            return FG_IO_ERROR;
        }
        reset_attempt(io);
        return FG_OK;
    };
#ifdef FG_CUDA_DEVICE_API
    if (!interrupted && opt.decode && decoder.can_retry() && regular_input && !to_stdout) {
        announce_cpu_retry(opt, name, io, status);
        handled_by_worker = false;
        decoder.select_cpu();
        status = restart_io(true);
        if (status == FG_OK && !interrupted)
            status = decoder.run(read_file, write_file, &io);
    }
#endif
    if (recoverable_cuda_failure(status) && !interrupted && !opt.decode &&
        (regular_input || archive_codec_failed) && !to_stdout &&
        opt.backend == FG_BACKEND_AUTO &&
        ((handled_by_worker && worker_backend == FG_BACKEND_CUDA) ||
         hybrid_used ||
         fg_encoder_backend(encoder.get()) == FG_BACKEND_CUDA)) {
        announce_cpu_retry(opt, name, io, status);
        status = restart_io(regular_input);
        if (status == FG_OK && !interrupted) {
            handled_by_worker = false;
            hybrid_used = false;
            encoder.reset();
            fg_encoder *cpu = nullptr;
            status = fg_encoder_create_with_backend(&cpu, opt.preset, FG_BACKEND_CPU, -1);
            if (status == FG_OK) {
                encoder.reset(cpu);
                archive_software_limit = 0;
                detail.clear();
                status = compress();
            }
        }
    }
#endif
    if (status == FG_OK && (!opt.decode || prepared) && regular_input && !interrupted) {
        fg_cli::SourceFileInfo current;
        if (const auto inspect_error = current.query(source_handle)) {
            clear_progress(io);
            path_error(source, "cannot recheck input", inspect_error);
            return false;
        }
        if (!current.matches(prepared ? prepared->initial : initial) ||
            (prepared && opt.remove_source && !input_matches_file(io.input, source))) {
            detail = opt.decode ? "input changed during decompression" : "input changed during compression";
            status = FG_IO_ERROR;
        }
    }
    if (status == FG_OK && opt.sfx && !sfx.finish(io, opt)) status = FG_IO_ERROR;
    fg_backend teardown_backend = FG_BACKEND_NONE;
    struct TeardownGuard {
        std::thread thread;
        ~TeardownGuard() { if (thread.joinable()) thread.join(); }
    } gpu_teardown;
#ifdef FG_CUDA
    if (status == FG_OK && handled_by_worker && !opt.decode &&
        opt.backend == FG_BACKEND_AUTO && opt.verbose && !opt.quiet && !opt.json) {
        if (!hybrid || !hybrid->reported_verbose) {
            if (hybrid) hybrid->reported_verbose = true;
            std::fprintf(stderr, "fulgur: auto backend: %s (GPU session)\n",
                         worker_backend == FG_BACKEND_CUDA ? "cuda" : "cpu");
        }
    }
    if (hybrid_used && hybrid && hybrid->active()) {
        hybrid->note_processed(is_archive ? archive_input_bytes : uint64_t(io.input_bytes));
        hybrid->report_verbose_once(opt, hybrid_report.gpu_used, hybrid_report.gpu_init_failed,
                                    hybrid_report.gpu_session_warm);
        if (is_last_input && fg::hybrid_session_gpu_attempted(hybrid->session.get())) {
            fg::hybrid_session_begin_teardown(hybrid->session.get(),
                                              /*device_reset=*/opt.verify || opt.remove_source);
        }
    } else if (status == FG_OK && !interrupted && !opt.decode && !handled_by_worker &&
               is_last_input && (opt.verify || opt.remove_source) &&
               encoder && fg_encoder_backend(encoder.get()) == FG_BACKEND_CUDA) {
        teardown_backend = FG_BACKEND_CUDA;
        fg_encoder *raw_enc = encoder.release();
        const int reset_dev = opt.device;
        try {
            gpu_teardown.thread = std::thread([raw_enc, reset_dev]() {
                fg_encoder_destroy(raw_enc);
                fg::gpu_device_reset(reset_dev);
            });
        } catch (...) {
            fg_encoder_destroy(raw_enc);
            fg::gpu_device_reset(reset_dev);
        }
    }
#endif
    const bool remove_source = opt.remove_source;
    const bool durable_sync = remove_source || opt.sync_output;
    const bool preserve_single_meta =
        status == FG_OK && !interrupted && !to_stdout && !is_archive && !opt.sfx && regular_input;
    const auto &meta_source = prepared ? prepared->initial : initial;
    std::optional<FileIdentity> verified_id;
    if (status == FG_OK && !interrupted && !to_stdout && output) {
        if (remove_source || preserve_single_meta) verified_id = file_identity_fd(output.get());
    }
    const auto sync_error = durable_sync && status == FG_OK && !interrupted && !to_stdout
        ? sync_staged_output(output.get()) : std::error_code{};
    const int close_res = to_stdout ? std::fflush(io.output) : std::fclose(output.release());
    const int flush = close_res;
    const auto flush_error = close_res ? stdio_error() : std::error_code{};
    std::error_code publish_error;
    clear_progress(io);
    if (interrupted && status == FG_OK) status = FG_IO_ERROR;
    if (!flush && !sync_error && status == FG_OK && !to_stdout) {
        if (remove_source && !verified_id) {
            path_error(target, "cannot identify staged output (source kept)");
            return false;
        }
        if (opt.verify && !verify_output(staging.path, source, io,
                is_archive ? archive_input_bytes : initial.size(), initial, opt.sfx ? &sfx : nullptr
#ifdef FG_ARCHIVE
                , tar
#endif
                )) return false;
        if (preserve_single_meta) {
            const auto meta_error = apply_staged_path_metadata(staging.path, meta_source, durable_sync, verified_id);
            if (meta_error && durable_sync) {
                path_error(target, "cannot finalize output metadata (source kept)", meta_error);
                return false;
            }
        }
        if (interrupted) {
            path_error(source, "interrupted before publication");
            return false;
        }
        // Compare with the open input even if its original name has moved.
        if (opt.force && io.input && input_matches_file(io.input, target)) {
            path_error(target, "destination is the input");
            return false;
        }
        if (overlaps_batch(target, batch_inputs, flat_outputs, true)) return false;
        publish_error = publish_file(staging, target, opt.force, durable_sync);
    }
    if (status != FG_OK) {
        if (interrupted) path_error(source, "interrupted");
        else if (status == FG_IO_ERROR && io.read_error)
            path_error(source, "cannot read input", io.read_error);
        else if (status == FG_IO_ERROR && io.write_error) {
            const char *hint = io.write_error == std::errc::no_space_on_device
                ? "free disk space or choose another destination" : nullptr;
            path_error(to_stdout ? argument_path("-") : target, "cannot write output", io.write_error,
                       hint);
        }
#ifndef FG_CUDA
        else if (status == FG_UNSUPPORTED && !opt.decode && opt.backend == FG_BACKEND_CUDA)
            path_error(source, "this build has no CUDA encoder", {},
                       "use --backend cpu without --device, or install the CUDA build");
#elif !defined(FG_BWT)
        else if (status == FG_UNSUPPORTED && !opt.decode && opt.preset == FG_EXTREME &&
                 opt.backend == FG_BACKEND_CUDA)
            path_error(source, "CUDA extreme is unavailable in this build", {},
                       "use --backend cpu, or rebuild with -DFULGUR_BWT=ON");
#endif
        else {
            const char *last = fg_last_error();
            if (!detail.empty()) path_error(argument_path(name), detail.c_str());
            else if (last && *last) path_error(argument_path(name), last);
            else path_error(argument_path(name), fg_status_string(status));
        }
        return false;
    }
    if (sync_error) {
        path_error(target, "cannot sync output (source kept)", sync_error);
        return false;
    }
    if (flush) {
        path_error(to_stdout ? argument_path("-") : target, "cannot flush output", flush_error);
        return false;
    }
    if (publish_error) {
        path_error(target, "cannot publish destination", publish_error);
        return false;
    }
    if (opt.force && !flat_target.empty()) {
        if (const auto id = file_identity(target)) flat_outputs.insert(*id);
    }
    if (durable_sync && !to_stdout) {
#ifndef _WIN32
        // The staged file sync does not persist its new directory entry.
        if (const auto error = sync_output_directory(target)) {
            path_error(target, remove_source ? "cannot sync destination directory (source kept)"
                                             : "cannot sync destination directory", error);
            return false;
        }
#endif
    }
    if (remove_source) {
        if (interrupted) {
            path_error(source, "interrupted (source kept)");
            return false;
        }
        if (verified_id && !(file_identity_nofollow(target) == verified_id)) {
            path_error(target, "verified output changed (source kept)");
            return false;
        }
        fg_cli::SourceFileInfo current;
        if (current.query(source_handle) || !current.matches(initial) ||
            !input_matches_file(io.input, source)) {
            path_error(source, "input changed before removal (source kept)");
            return false;
        }
        input.reset(); // Close handle before unlink (required on Windows).
        std::error_code rm_error;
        fs::remove(source, rm_error);
        if (rm_error) {
            path_error(source, "cannot remove source file", rm_error);
            return false;
        }
    }
    // Attribute the shared read and codec interval evenly across the batch.
    const auto elapsed = std::chrono::steady_clock::now() - start + batch_time;
    const double seconds = std::chrono::duration<double>(elapsed).count();
    const auto input_bytes = is_archive ? archive_input_bytes : uint64_t(io.input_bytes);
    const char *backend = handled_by_worker
        ? (worker_backend == FG_BACKEND_CUDA ? "cuda" : "cpu")
        : prepared
        ? (prepared_backend == FG_BACKEND_CUDA ? "cuda" : "cpu")
#ifdef FG_CUDA
        : hybrid_used
        ? (hybrid_report.gpu_used ? "cuda" : "cpu")
#endif
        : teardown_backend != FG_BACKEND_NONE
        ? (teardown_backend == FG_BACKEND_CUDA ? "cuda" : "cpu")
        : opt.decode
        ? (decoder.used_backend == FG_BACKEND_CUDA ? "cuda" : "cpu")
        : (fg_encoder_backend(encoder.get()) == FG_BACKEND_CUDA ? "cuda" : "cpu");
    bool fg_input = false;
    if (!opt.decode && !is_archive && !prepared && !opt.sfx && io.sniff_size >= 4) {
        const std::string_view sig(reinterpret_cast<const char *>(io.sniff.data()), 4);
        fg_input = sig == "FGIC" || sig == "FULG" || sig == "FGAR" ||
                   sig == "FBW3" || sig == "FBW5" || sig == "FBW6" || sig == "FBW7" || sig == "FBW8";
    }
#ifdef FG_ARCHIVE
    report_success(opt, name, target, backend, input_bytes, io.output_bytes, seconds,
                   json_out, to_stdout, is_archive, archive_stats.members,
                   archive_stats.skipped, fg_input);
#else
    report_success(opt, name, target, backend, input_bytes, io.output_bytes, seconds,
                   json_out, to_stdout, is_archive, 0, 0, fg_input);
#endif
    return true;
}

bool expand_recursive_inputs(const Options &opt, std::vector<std::string> &expanded) {
    expanded.clear();
    const bool reading_archive = opt.decode || opt.info;
    for (const auto &raw : opt.inputs) {
        const auto path = argument_path(raw);
        std::error_code ec;
        const auto st = fs::symlink_status(path, ec);
        if (ec) {
            path_error(path, "cannot inspect input", ec);
            return false;
        }
        if (fs::is_symlink(st)) continue;
        if (fs::is_regular_file(st)) {
            if (!opt.filtered()) {
                expanded.push_back(raw);
                continue;
            }
            const auto name = path.filename().generic_u8string();
            const std::string_view basename(reinterpret_cast<const char *>(name.data()), name.size());
            if (!fg_cli::match_any(opt.excludes, basename) &&
                (opt.includes.empty() || fg_cli::match_any(opt.includes, basename))) {
                expanded.push_back(raw);
            }
            continue;
        }
        if (!fs::is_directory(st)) continue;
        std::vector<fs::path> found;
        auto it = fs::recursive_directory_iterator(path, ec);
        if (ec) {
            path_error(path, "cannot traverse directory", ec);
            return false;
        }
        const fs::recursive_directory_iterator end;
        while (it != end) {
            const auto entry = it->path();
            const auto cst = it->symlink_status(ec);
            if (ec) {
                path_error(entry, "cannot inspect input", ec);
                return false;
            }
            const bool candidate = fs::is_regular_file(cst) && (entry.extension() == ".fg") == reading_archive;
            if (opt.filtered() && (candidate || fs::is_directory(cst))) {
                const auto relative = entry.lexically_relative(path).generic_u8string();
                const std::string_view name(reinterpret_cast<const char *>(relative.data()), relative.size());
                if (fg_cli::match_any(opt.excludes, name)) {
                    it.disable_recursion_pending();
                } else if (candidate && (opt.includes.empty() || fg_cli::match_any(opt.includes, name))) {
                    found.push_back(entry);
                }
            } else if (candidate) {
                found.push_back(entry);
            }
            it.increment(ec);
            if (ec) {
                path_error(entry, "directory traversal failed near this entry", ec);
                return false;
            }
        }
        std::sort(found.begin(), found.end());
        for (const auto &f : found) {
            const auto u8 = f.u8string();
            expanded.emplace_back(reinterpret_cast<const char *>(u8.data()), u8.size());
        }
    }
    return true;
}

bool plan_flat_outputs(const Options &opt, const fs::path &directory,
                       std::vector<fs::path> &targets) {
    std::error_code error;
    std::set<fs::path> names;
    targets.reserve(opt.inputs.size());
    for (const auto &in : opt.inputs) {
        const auto source = argument_path(in);
        if (!fs::is_regular_file(source, error)) {
            path_error(source, "--output-dir-flat requires regular files", error);
            return false;
        }
        auto name = source.filename();
        if (!opt.decode) name += ".fg";
        else if (name.extension() == ".fg") name.replace_extension();
        else {
            path_error(source, "--output-dir-flat requires a .fg suffix for restoration (use -o PATH)");
            return false;
        }
        if (name.empty() || name == "." || name == ".." || name.has_root_path()) {
            path_error(source, "cannot derive an output filename (use -o PATH)");
            return false;
        }
        auto target = directory / name;
        if (!names.insert(std::move(name)).second) {
            path_error(target, "multiple inputs have the same output filename");
            return false;
        }
        targets.push_back(std::move(target));
    }
    return true;
}

int install_handlers(const Options &opt) {
#ifdef _WIN32
    if (!SetConsoleCtrlHandler(on_console_interrupt, TRUE)) {
        std::fprintf(stderr, "fulgur: cannot install console handler (Windows error %lu)\n", GetLastError());
        return 1;
    }
#else
    // Report a closed stdout pipe through the same write or flush path as other I/O failures.
    if ((opt.stdout_output || opt.output == "-" || opt.list || opt.to_stdout || opt.info || opt.json) &&
        std::signal(SIGPIPE, SIG_IGN) == SIG_ERR) {
        std::perror("fulgur: cannot configure broken pipe handling");
        return 1;
    }
    // Leave blocking stdio interruptible so staging can be cleaned up while a pipe stays open.
    struct sigaction action{};
    action.sa_handler = opt.list ? on_listing_interrupt : on_interrupt;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, nullptr) || sigaction(SIGTERM, &action, nullptr)) {
        std::perror("fulgur: cannot install signal handlers");
        return 1;
    }
#endif
    return 0;
}

// Walk from the root so creating a missing directory cannot follow an
// existing symlink. Windows junctions are reparse points, too.
bool prepare_sfx_directory(const fs::path &dir, bool create) {
    const auto path = fs::absolute(dir);
    auto current = path.root_path();
    for (const auto &part : path.relative_path()) {
        current /= part;
        std::error_code ec;
        auto status = fs::symlink_status(current, ec);
        if (create && status.type() == fs::file_type::not_found) {
            fs::create_directory(current, ec);
            if (!ec) status = fs::symlink_status(current, ec);
        }
        if (ec || !fs::is_directory(status)
#ifdef _WIN32
            || (GetFileAttributesW(current.c_str()) & FILE_ATTRIBUTE_REPARSE_POINT)
#endif
        ) {
            path_error(current, "expected a link-free output directory", ec);
            return false;
        }
    }
    return true;
}

int run_sfx(const std::vector<std::string> &args, OpenFile input, Sfx &sfx) {
    Options opt;
    opt.sfx = opt.decode = true;
    opt.backend = FG_BACKEND_CPU;
    std::string dir;
    for (size_t i = 1; i < args.size(); ++i) {
        const auto &a = args[i];
        if (a == "-h" || a == "--help") {
            std::puts("Fulgur self-extracting archive\n"
                      "  -C, --output-dir DIR   Extract here (default current directory)\n"
                      "  -o FILE                Choose a single-file output\n"
                      "  -t, --test             Verify without extracting\n"
                      "      --info             Inspect the embedded stream\n"
#ifdef FG_ARCHIVE
                      "  -l, --list             List archive members\n"
#endif
                      "  -f, --force            Replace existing files\n"
                      "  -q, --quiet            Suppress status\n"
                      "  -h, --help             Show this help");
            return 0;
        }
        if (a == "-t" || a == "--test") opt.test = true;
        else if (a == "--info") opt.info = true;
        else if (a == "-l" || a == "--list") opt.list = true;
        else if (a == "-q" || a == "--quiet") opt.quiet = true;
        else if (a == "-f" || a == "--force") opt.force = true;
        else if (a == "-C" || a == "--output-dir" || a == "-o") {
            if (++i == args.size() || args[i].empty()) return usage_error("missing SFX output path");
            (a == "-o" ? opt.output : dir) = args[i];
        } else return usage_error("unknown SFX option", a.c_str());
    }
    const int actions = int(opt.info) + int(opt.test) + int(opt.list);
    if (actions > 1 || (actions && (!dir.empty() || !opt.output.empty())) ||
        (!opt.output.empty() && (sfx.archive || !dir.empty())) || (opt.list && !sfx.archive))
        return usage_error("incompatible SFX options");
    if (install_handlers(opt)) return 1;
    FileIO io;
    io.input = input.get();
    if (!sfx.validate(io)) {
        error_label_line("corrupt SFX checksum or unsafe filename");
        return 1;
    }
    if (opt.info) {
        fg_frame_info info{}, inner{};
        info.struct_size = sizeof(info);
        inner.struct_size = sizeof(inner);
        if (fg_inspect_stream(read_file, &io, &info, &inner) != FG_OK ||
            (info.format == FG_FORMAT_FGAR) != sfx.archive) {
            error_label_line("invalid SFX stream");
            return 1;
        }
        const auto decoded = info.flags & FG_FRAME_SIZE_KNOWN ?
            std::to_string(info.decoded_size) : "unknown";
        std::printf("Fulgur SFX v1 (%s)\nName: %s\nStub bytes: %llu\nPayload bytes: %llu\n"
                    "Decoded bytes: %s\nSFX checksum: OK\n", sfx.archive ? "archive" : "single file",
                    sfx.archive ? "-" : sfx.name.c_str(), (unsigned long long)sfx.offset,
                    (unsigned long long)sfx.size, decoded.c_str());
        return finish_stdout_report() ? 0 : 1;
    }
    if (dir.empty()) dir = ".";
    if (sfx.archive) {
#ifdef FG_ARCHIVE
        opt.output = dir;
        std::string json;
#ifdef FG_CUDA_DEVICE_API
        CudaDecoder cuda(nullptr, fg_cuda_decoder_destroy);
#endif
        return inspect_or_extract(opt, "SFX",
#ifdef FG_CUDA_DEVICE_API
                                  cuda,
#endif
                                  json, std::move(input), io) ? 0 : 1;
#else
        return usage_error("SFX stub lacks archive support");
#endif
    }
    const auto target = opt.output.empty() ? argument_path(dir) / argument_path(sfx.name)
                                           : argument_path(opt.output);
    Staging staging(false);
    OpenFile out;
    if (!opt.test) {
        if (target.has_parent_path() &&
            !prepare_sfx_directory(target.parent_path(), opt.output.empty())) return 1;
        if (input_matches_file(input.get(), target)) {
            path_error(target, "cannot overwrite the running SFX");
            return 1;
        }
        out.reset(create_staged_output(target, staging.path));
        if (!out) {
            path_error(target, "cannot create staged output", stdio_error());
            return 1;
        }
        staging.owned = true;
        io.output = out.get();
    }
    const fg_write_fn discard = [](void *, const void *, size_t) {
        return interrupted ? FG_IO_ERROR : FG_OK;
    };
    const auto status = fg_decompress_stream(read_file, opt.test ? discard : write_file, &io);
    const bool failed = out && std::fclose(out.release());
    if (status != FG_OK || failed || interrupted || io.input_bytes != sfx.size) {
        path_error(target, status == FG_OK ? "incomplete SFX extraction" : fg_status_string(status));
        return 1;
    }
    if (!opt.test) {
        if (const auto ec = publish_file(staging, target, opt.force, false)) {
            path_error(target, "cannot publish SFX output (use -f to replace a file)", ec);
            return 1;
        }
    }
    if (!opt.quiet) std::fputs("Fulgur SFX: OK\n", stderr);
    return 0;
}

int run(const std::vector<std::string> &args) {
    if (args.size() > 1 && args[1] == "--internal-gpu-worker") {
        return fg_worker::run_worker_main(args);
    }
    if (OpenFile self{open_input(executable_path())}) {
        Sfx sfx;
        uint64_t length;
        const auto kind = sfx.probe(self.get(), length);
        if (kind == Sfx::Kind::invalid) {
            error_label_line("unreadable executable or corrupt SFX trailer");
            return 1;
        }
        if (kind == Sfx::Kind::embedded) return run_sfx(args, std::move(self), sfx);
    }
    if (args.size() > 1 && args[1] == "gpu") {
        return fg_worker::run_daemon_command(executable_path(), args, true);
    }
    if (args.size() > 1 && args[1] == "daemon") {
        return fg_worker::run_daemon_command(executable_path(), args, false);
    }
    if (args.size() > 1 && (args[1] == "bench" || args[1] == "-b" || args[1] == "--benchmark")) {
        Options signals;
        signals.stdout_output = true;
        if (install_handlers(signals)) return 1;
        return fg_bench::run(args, interrupted);
    }
    struct Flag {
        char letter;
        std::string_view name;
        bool Options::*member;
    };
    static constexpr Flag flags[] = {
        {'d', "--decompress", &Options::decode},
        {'t', "--test", &Options::test},
#ifdef FG_ARCHIVE
        {'a', "--archive", &Options::archive},
        {'x', "--extract", &Options::extract},
        {'O', "--to-stdout", &Options::to_stdout},
        {'L', "--dereference", &Options::dereference},
#endif
        {'c', "--stdout", &Options::stdout_output},
        {'f', "--force", &Options::force},
        {'k', "--keep", &Options::keep_source},
        {'r', "--recursive", &Options::recursive},
        {'q', "--quiet", &Options::quiet},
        {'v', "--verbose", &Options::verbose},
    };
    Options opt;
    bool show_usage = false;
    bool show_version_flag = false;
    std::string_view color = "auto";
    bool positional = false;
    {
        std::string_view pre_color = "auto";
        bool pre_quiet = false, pre_json = false;
        for (size_t k = 1; k < args.size(); ++k) {
            const std::string_view arg = args[k];
            if (arg == "--json" || arg == "--jsonl") { pre_json = true; continue; }
            if (arg == "--quiet") { pre_quiet = true; continue; }
            if (arg == "--color" && k + 1 < args.size()) {
                pre_color = args[++k];
                continue;
            }
            if (arg.rfind("--color=", 0) == 0) { pre_color = arg.substr(8); continue; }
            if (arg.size() > 1 && arg[0] == '-' && arg[1] != '-') {
                for (size_t j = 1; j < arg.size(); ++j) {
                    const char letter = arg[j];
                    if (letter == 'l' || letter == 'o' || letter == 'T') break;
                    if (letter == 'q') pre_quiet = true;
                }
            }
        }
        out_caps = fg_term::detect(stdout, pre_color, pre_quiet, pre_json, false);
        out_style = fg_term::style(out_caps);
        out_glyphs = fg_term::glyphs(out_caps);
        err_caps = fg_term::detect(stderr, pre_color, pre_quiet, pre_json, false);
        err_style = fg_term::style(err_caps);
        err_glyphs = fg_term::glyphs(err_caps);
    }
    for (size_t i = 1; i < args.size(); ++i) {
        std::string_view a = args[i];
        if (positional || a.empty() || a.front() != '-' || a == "-") {
            opt.inputs.push_back(args[i]);
            continue;
        }
        if (a == "--") { positional = true; continue; }
        std::string_view value;
        if (a[1] != '-') {
            if (a.find_first_not_of("0123456789", 1) == std::string_view::npos)
                return usage_error("numeric levels are not supported. Use -l or --level with fast, high, extreme or lz");
            bool show_help = false, show_version = false;
            size_t j = 1;
            for (; j < a.size(); ++j) {
                const char letter = a[j];
                if (letter == 'h') { show_help = true; continue; }
                if (letter == 'V') { show_version = true; continue; }
                if (letter == 'l' || letter == 'o' || letter == 'T') break;
                const auto flag = std::find_if(std::begin(flags), std::end(flags),
                                               [letter](const Flag &f) { return f.letter == letter; });
                if (flag == std::end(flags)) {
#ifndef FG_ARCHIVE
                    if (letter == 'a' || letter == 'x' || letter == 'O' || letter == 'L')
                        return usage_error("archive support is disabled in this build (rebuild with -DFULGUR_ARCHIVE=ON)");
#endif
                    return unknown_option_error(args[i]);
                }
                opt.*(flag->member) = true;
            }
            if (show_help) a = "--help";
            else if (show_version) a = "--version";
            else if (j == a.size()) continue;
            else {
                value = a.substr(j + 1);
                a = a[j] == 'l' ? "--level" : a[j] == 'T' ? "--threads" : "--output";
            }
        }
        // Only value-taking options match the part before '='. Boolean
        // switches must match the entire argument, including any suffix.
        const auto eq = a.find('=');
        const auto option = a.substr(0, eq);
        auto read_value = [&]() {
            if (eq != std::string_view::npos) value = a.substr(eq + 1);
            else if (value.empty() && i + 1 < args.size()) value = args[++i];
            return !value.empty();
        };
        if (a == "--help") { show_usage = true; continue; }
        if (option == "--color") {
            if (!read_value() || (value != "auto" && value != "always" && value != "never"))
                return usage_error("--color requires auto, always or never");
            color = value;
            continue;
        }
        if (a == "--version") { show_version_flag = true; continue; }
        if (option == "--progress") {
            if (!read_value() || (value != "auto" && value != "always" && value != "never"))
                return usage_error("--progress requires auto, always or never");
            opt.progress = std::string(value);
            continue;
        }
        if (const auto flag = std::find_if(std::begin(flags), std::end(flags),
                                          [a](const Flag &f) { return f.name == a; });
            flag != std::end(flags)) opt.*(flag->member) = true;
        else if (a == "--sfx") opt.sfx = true;
        else if (option == "--sfx-stub") {
            if (!read_value()) return usage_error("missing --sfx-stub path");
            opt.stub = value;
        }
        else if (a == "--verify") opt.verify = true;
        else if (a == "--sync") opt.sync_output = true;
        else if (a == "--info") opt.info = true;
        else if (a == "--stream-checksum" || a == "--no-stream-checksum") {
            const bool enabled = a == "--stream-checksum";
            if (opt.stream_checksum && *opt.stream_checksum != enabled)
                return usage_error("--stream-checksum conflicts with --no-stream-checksum");
            opt.stream_checksum = enabled;
        } else if (a == "--daemon" || a == "--no-daemon" ||
                   a == "--gpu-session" || a == "--no-gpu-session") {
            const bool enabled = (a == "--daemon" || a == "--gpu-session");
            if (opt.daemon && *opt.daemon != enabled)
                return usage_error("conflicting GPU session options");
            opt.daemon = enabled;
        }
#ifdef FG_ARCHIVE
        else if (a == "--list") opt.list = true;
        else if (a == "--symlinks") opt.symlinks = true;
        else if (option == "--strip-components") {
            if (!read_value()) return usage_error("missing --strip-components count");
            const char *last = value.data() + value.size();
            unsigned val = 0;
            const auto parsed = std::from_chars(value.data(), last, val);
            if (parsed.ec != std::errc() || parsed.ptr != last)
                return usage_error("invalid --strip-components count");
            opt.strip_components = val;
        }
#else
        else if (a == "-a" || a == "--archive" || a == "-x" || a == "--extract" ||
                 a == "--list" || a == "-O" || a == "--to-stdout" || a == "--symlinks" ||
                 a == "-L" || a == "--dereference" || option == "--strip-components")
            return usage_error("archive support is disabled in this build (rebuild with -DFULGUR_ARCHIVE=ON)");
#endif
        else if (option == "--include") {
            if (!read_value()) return usage_error("missing --include pattern");
            opt.includes.emplace_back(value);
        } else if (option == "--exclude") {
            if (!read_value()) return usage_error("missing --exclude pattern");
            opt.excludes.emplace_back(value);
        } else if (a == "--rm") opt.remove_source = true;
        else if (a == "--json") opt.json = true;
        else if (a == "--jsonl") { opt.json = true; opt.jsonl = true; }
        else if (option == "--output") {
            if (!read_value()) return usage_error("missing output path");
            opt.output = value;
        } else if (option == "--output-dir-flat") {
            if (!read_value()) return usage_error("missing output directory");
            opt.output_dir_flat = value;
        } else if (option == "--level" || option == "--preset") {
            if (!read_value()) return usage_error("missing preset");
            if (value == "lz") opt.preset = FG_LZ;
            else if (value == "fast") opt.preset = FG_FAST;
            else if (value == "high") opt.preset = FG_HIGH;
            else if (value == "extreme") opt.preset = FG_EXTREME;
            else return unknown_preset_error(std::string(value));
        } else if (option == "--backend") {
            if (!read_value()) return usage_error("missing backend");
            if (value == "auto") opt.backend = FG_BACKEND_AUTO;
            else if (value == "cpu") opt.backend = FG_BACKEND_CPU;
            else if (value == "cuda") opt.backend = FG_BACKEND_CUDA;
#ifdef FG_CUDA
            else return usage_error("backend must be auto, cpu, or cuda");
#else
            else return usage_error("backend must be auto or cpu");
#endif
        } else if (option == "--device") {
            if (!read_value()) return usage_error("missing device index");
            const char *last = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), last, opt.device);
            if (parsed.ec != std::errc() || parsed.ptr != last || opt.device < 0)
                return usage_error("invalid device index");
        } else if (option == "--threads") {
            if (!read_value()) return usage_error("missing thread count");
            const char *last = value.data() + value.size();
            unsigned val = 0;
            const auto parsed = std::from_chars(value.data(), last, val);
            if (parsed.ec != std::errc() || parsed.ptr != last || val > 256u)
                return usage_error("invalid thread count (expected 0..256)");
            opt.threads = val;
        } else if (option == "--memlimit") {
            if (!read_value() || !parse_byte_limit(value, opt.memlimit))
                return usage_error("invalid --memlimit size (e.g. 512M, 2G, or 0 for unlimited)");
            opt.explicit_memlimit = true;
        } else if (option == "--vram-limit") {
            if (!read_value() || !parse_byte_limit(value, opt.vram_limit))
                return usage_error("invalid --vram-limit size (e.g. 2G, 512M, or 0 for default)");
            opt.explicit_vram_limit = true;
        } else return unknown_option_error(args[i]);
    }
    opt.color = std::string(color);
    const bool style_binary_stdout = opt.stdout_output || opt.to_stdout || opt.output == "-";
    out_caps = fg_term::detect(stdout, color, opt.quiet, opt.json, style_binary_stdout);
    out_style = fg_term::style(out_caps);
    out_glyphs = fg_term::glyphs(out_caps);
    err_caps = fg_term::detect(stderr, color, opt.quiet, opt.json, false);
    if (opt.progress == "never") err_caps.progress = false;
    else if (opt.progress == "always") err_caps.progress = !opt.quiet;
    err_style = fg_term::style(err_caps);
    err_glyphs = fg_term::glyphs(err_caps);
    live_progress = err_caps.progress;
    if (show_usage) {
        print_help();
        return 0;
    }
    if (show_version_flag) {
        print_version(opt);
        return finish_stdout_report() ? 0 : 1;
    }
    if (opt.threads > 0u) (void)fg_set_thread_limit(opt.threads);
    if (!opt.explicit_memlimit) {
        if (const char *env_mem = std::getenv("FULGUR_MEMLIMIT"); env_mem && *env_mem) {
            if (!parse_byte_limit(env_mem, opt.memlimit))
                return usage_error("invalid FULGUR_MEMLIMIT (expected e.g. 512M, 2G, or 0 for unlimited)");
            opt.explicit_memlimit = opt.memlimit > 0;
        }
    }
    if (opt.explicit_memlimit) (void)fg_set_decode_memory_limit(opt.memlimit);
    if (opt.explicit_vram_limit) (void)fg_set_vram_limit(opt.vram_limit);
    opt.decode = opt.decode || opt.test || opt.extract || opt.list;
    if (opt.inputs.empty()) {
        if (!redirected_stdin()) {
            if (args.size() == 1) {
                const std::string arrow = std::string(" ") + err_glyphs.arrow + " ";
                error_label_line("missing input");
                std::fputs("Usage:\n", stderr);
                std::fprintf(stderr, "  fulgur FILE                      Compress FILE%sFILE.fg\n",
                             arrow.c_str());
                std::fprintf(stderr, "  fulgur -d FILE.fg                Restore FILE.fg%sFILE\n",
                             arrow.c_str());
#ifdef FG_ARCHIVE
                std::fputs("  fulgur -a -o OUT.tar.fg DIR/     Pack a directory archive\n", stderr);
#endif
                std::fputs("See fulgur --help\n", stderr);
                return 2;
            }
            return usage_error("missing input");
        }
        opt.inputs.emplace_back("-");
    }
    if (!opt.output_dir_flat.empty() && (!opt.output.empty() || opt.stdout_output || opt.archive ||
                                        opt.extract || opt.list || opt.test || opt.info))
        return usage_error("--output-dir-flat applies only to individual files and conflicts with -o and -c");
    if (opt.inputs.size() == 1 && opt.inputs.front() == "-" && opt.output.empty() &&
        !opt.archive && !opt.extract && !opt.recursive && !opt.remove_source &&
        !opt.info && !opt.list && !opt.test && !opt.to_stdout)
        opt.stdout_output = true;
#ifndef _WIN32
    if (opt.sfx) {
        // Read and restore umask before creating any encoder workers.
        const auto mask = umask(077);
        umask(mask);
        opt.sfx_mode = (0755 & ~mask) | 0100;
    }
#endif
    if (!opt.stub.empty() && !opt.sfx) return usage_error("--sfx-stub requires --sfx");
    if (opt.sfx && (opt.decode || opt.info || opt.recursive || opt.stdout_output ||
                    opt.output == "-" || opt.to_stdout || !opt.output_dir_flat.empty() ||
                    !opt.stream_checksum.value_or(true) || opt.symlinks ||
                    std::find(opt.inputs.begin(), opt.inputs.end(), "-") != opt.inputs.end()))
#ifdef FG_ARCHIVE
        return usage_error("--sfx requires checked file compression to a named file. Use -a --sfx for directories without symlinks");
#else
        return usage_error("--sfx requires checked single-file compression to a named file");
#endif
    if (opt.verify && (opt.decode || opt.info))
        return usage_error("--verify requires compression. Use --test to check existing files");
    if (opt.remove_source && !opt.decode && !opt.info) opt.verify = true;
    if (opt.verify && std::find(opt.inputs.begin(), opt.inputs.end(), "-") != opt.inputs.end())
        return usage_error("--verify cannot reread stdin. Save the input to a file first");
    if (opt.verify && (opt.stdout_output || opt.output == "-"))
        return usage_error("--verify cannot reopen stdout. Use -o FILE or omit --verify and --rm");
    if ((opt.decode || opt.info) && opt.stream_checksum.has_value())
        return usage_error("--stream-checksum and --no-stream-checksum require compression");
    if (opt.info && (opt.decode || opt.archive || opt.stdout_output || !opt.output.empty()))
        return usage_error("--info cannot be combined with compression, decompression, or output flags");
    if (opt.device >= 0 && opt.backend == FG_BACKEND_CPU)
        return usage_error("--device requires CUDA");
    if (opt.device >= 0) opt.backend = FG_BACKEND_CUDA;
#ifndef FG_CUDA_DEVICE_API
    if (opt.decode && (opt.backend == FG_BACKEND_CUDA || opt.device >= 0))
        return usage_error("this build has no CUDA decoder (use --backend cpu without --device)");
#endif
    if (opt.archive && opt.decode) return usage_error("--archive requires compression");
    if (opt.archive && opt.inputs.size() > 1 && opt.output.empty() && !opt.stdout_output)
        return usage_error("archiving multiple inputs requires -o PATH or -c");
    if (int(opt.extract) + int(opt.list) + int(opt.test) > 1)
        return usage_error("choose one of --test, --list, or --extract");
    if (opt.test && (opt.stdout_output || !opt.output.empty()))
        return usage_error("--test does not write output");
    if (opt.list && (opt.stdout_output || !opt.output.empty()))
        return usage_error("--list writes to stdout directly. Omit -c and -o");
    if (opt.to_stdout && !opt.extract)
        return usage_error("-O/--to-stdout requires --extract");
    if (opt.to_stdout && !opt.output.empty())
        return usage_error("-O/--to-stdout conflicts with -o");
    if (opt.extract && (opt.stdout_output || opt.output == "-"))
        return usage_error("--extract needs a directory. Use -o DIRECTORY to choose one");
    if (opt.strip_components > 0 && !opt.extract && !opt.list)
        return usage_error("--strip-components requires --extract or --list");
    if (opt.symlinks && opt.dereference)
        return usage_error("--symlinks and --dereference cannot be combined");
    if (opt.dereference && opt.decode)
        return usage_error("--dereference applies only to archive creation");
    if (opt.remove_source && opt.keep_source)
        return usage_error("--rm and --keep cannot be combined");
    if (opt.remove_source && (opt.test || opt.list || opt.info || opt.archive || opt.extract ||
                              opt.stdout_output || opt.output == "-" || opt.to_stdout))
        return usage_error("--rm applies only to regular file compression or decompression");
    if (opt.recursive && (opt.archive || opt.extract || opt.list || !opt.output.empty() || opt.stdout_output))
        return usage_error("-r/--recursive cannot be combined with archive modes or single-output flags");
    if (!opt.recursive && !opt.archive && !opt.list && !opt.extract && opt.filtered()) {
#ifdef FG_ARCHIVE
        if (opt.info || opt.test || (opt.decode && (opt.stdout_output || opt.output == "-"))) {
            return usage_error("--include/--exclude require a directory archive or --recursive");
        }
        for (const auto &in : opt.inputs) {
            std::error_code ec;
            if (in != "-" && (opt.decode || fs::is_directory(argument_path(in), ec))) continue;
            return usage_error("--include/--exclude require a directory archive or --recursive");
        }
#else
        return usage_error("--include/--exclude require --recursive in this build");
#endif
    }
    if (opt.json && (opt.stdout_output || opt.output == "-" || opt.to_stdout))
        return usage_error("--json conflicts with binary stdout output");
    if (opt.stdout_output && !opt.output.empty() && opt.output != "-")
        return usage_error("-c conflicts with a named output");
    const bool stream_output = opt.stdout_output || opt.output == "-";
    if (!opt.archive && (stream_output || !opt.output.empty()) && opt.inputs.size() != 1 &&
        !(opt.decode && stream_output))
        return usage_error("output options require a single input");
    bool reads_stdin = false;
    for (const auto &in : opt.inputs) {
        if (in != "-") continue;
        if (!opt.output_dir_flat.empty()) return usage_error("--output-dir-flat requires file paths");
        if (reads_stdin) return usage_error("standard input may be specified only once");
        reads_stdin = true;
        if (opt.archive) return usage_error("--archive requires file or directory paths");
        if (opt.recursive) return usage_error("-r/--recursive requires file or directory paths");
        if (opt.remove_source) return usage_error("--rm requires file paths");
        if (opt.extract && !opt.to_stdout && opt.output.empty())
            return usage_error("extracting from standard input requires -o DIRECTORY");
        if (!opt.info && !opt.list && !opt.test && !opt.to_stdout && !opt.stdout_output && opt.output.empty())
            return usage_error("standard input requires -c or -o");
    }
    fs::path flat_directory;
    if (!opt.output_dir_flat.empty()) {
        flat_directory = argument_path(opt.output_dir_flat);
        std::error_code error;
        if (!fs::is_directory(flat_directory, error)) {
            path_error(flat_directory, "output directory must exist", error);
            return 1;
        }
    }
    if (opt.recursive) {
        std::vector<std::string> expanded;
        if (!expand_recursive_inputs(opt, expanded)) return 1;
        if (expanded.empty()) {
            if (!opt.json) {
                if (!opt.quiet) std::fputs("fulgur: no matching regular files found\n", stderr);
                return 0;
            }
            if (install_handlers(opt)) return 1;
            if (!opt.jsonl) std::puts("[]");
            return finish_stdout_report() ? 0 : 1;
        }
        opt.inputs = std::move(expanded);
    }
    std::vector<fs::path> flat_targets;
    if (!flat_directory.empty() && !plan_flat_outputs(opt, flat_directory, flat_targets)) return 1;
    const bool binary_stdout = stream_output || opt.to_stdout;
#ifdef _WIN32
    if (binary_stdout) {
        const int fd = _fileno(stdout);
        if (_isatty(fd))
            return usage_error_hint("refusing binary output to a terminal",
                                    "pass -o FILE to write the output to a file");
        if (_setmode(fd, _O_BINARY) == -1) return usage_error("cannot set binary stdout");
    }
    if (binary_stdout || opt.list) stdout_pipe = pipe_handle(_fileno(stdout));
    if (reads_stdin) {
        const int fd = _fileno(stdin);
        if (_setmode(fd, _O_BINARY) == -1) return usage_error("cannot set binary stdin");
        stdin_pipe = pipe_handle(fd);
    }
#else
    if (binary_stdout) {
        if (isatty(STDOUT_FILENO))
            return usage_error_hint("refusing binary output to a terminal",
                                    "pass -o FILE to write the output to a file");
        struct stat info{};
        stdout_pipe = fstat(STDOUT_FILENO, &info) == 0 && S_ISFIFO(info.st_mode);
    }
#endif
    if (install_handlers(opt)) return 1;
    Encoder encoder(nullptr, fg_encoder_destroy);
#ifdef FG_CUDA_DEVICE_API
    CudaDecoder cuda_decoder(nullptr, fg_cuda_decoder_destroy);
#endif
    HybridRuntime hybrid;
#if defined(FG_CUDA) && !defined(FG_CLI_RETRY_TEST)
    {
        const bool explicit_limit = explicit_auto_limit_bytes().has_value();
        const auto policy = worker_policy(opt);
        const bool is_compress_auto = !opt.decode && !opt.info && !opt.test &&
            !opt.list && !opt.extract &&
            opt.backend == FG_BACKEND_AUTO && opt.preset != FG_EXTREME && !explicit_limit;
        std::error_code dir_ec;
        const bool single_dir_archive = opt.archive ||
            (opt.inputs.size() == 1 && opt.inputs[0] != "-" &&
             fs::is_directory(argument_path(opt.inputs[0]), dir_ec));
        if (is_compress_auto) {
            hybrid.session.reset(fg::hybrid_session_create(opt.preset, opt.device));
            if (hybrid.active()) {
                bool warm_session = false;
                if (policy == fg_worker::DaemonPolicy::Auto) {
                    hybrid.remote_client = std::make_unique<fg_worker::RemoteHybridClient>(
                        executable_path(), opt.device, interrupted);
                    if (hybrid.remote_client->valid()) {
                        warm_session = hybrid.remote_client->warm_at_start();
                        const auto provider = hybrid.remote_client->provider();
                        fg::hybrid_session_set_remote(hybrid.session.get(), &provider);
                    } else {
                        hybrid.remote_client.reset();
                    }
                }
                uint64_t total_known = 0;
                if (!single_dir_archive) {
                    const bool multi = opt.inputs.size() > 1;
                    for (const auto &in : opt.inputs) {
                        if (const auto sz = regular_input_size(in)) {
                            if (!multi || *sz >= (128ULL << 10)) total_known += *sz;
                        }
                    }
                }
                hybrid.total_remaining_bytes = total_known;
                if (!warm_session && opt.inputs.size() > 1 &&
                    fg::hybrid_should_start_gpu(opt.preset, total_known, 0.0, false)) {
                    prefer_short_cuda_queue();
                    fg::hybrid_session_start_gpu(hybrid.session.get());
                }
            }
        }
    }
#endif
    std::set<FileIdentity> batch_inputs;
    if (opt.force && opt.inputs.size() > 1 && !binary_stdout &&
        !opt.archive && !opt.test && !opt.list && !opt.extract && !opt.info) {
        for (const auto &in : opt.inputs) {
            if (interrupted) break;
            if (const auto id = file_identity(argument_path(in))) batch_inputs.insert(*id);
        }
    }
    bool backend_failed = false;
    bool success = true;
    batch_totals = {};
    const auto batch_start = std::chrono::steady_clock::now();
    const fs::path no_flat_target;
    std::set<FileIdentity> flat_outputs;
    std::vector<std::string> json_records;
    const bool use_batch = !opt.sfx && opt.inputs.size() >= 4 && !opt.archive && !binary_stdout &&
        !opt.test && !opt.list && !opt.extract && !opt.info &&
        (opt.recursive || !opt.filtered()) && !(opt.decode && opt.backend == FG_BACKEND_CUDA);
    SmallBatch batch;
    for (size_t i = 0; i < opt.inputs.size(); ++i) {
        if (interrupted) break;
        const auto &in = opt.inputs[i];
        const auto &flat_target = flat_targets.empty() ? no_flat_target : flat_targets[i];
        std::string json_item;
        PreparedFile *prepared = nullptr;
        if (use_batch) {
            if (i >= batch.first + batch.count) {
                try {
                    batch.prepare(opt, i, encoder, &hybrid, batch_inputs, flat_targets, flat_outputs);
                } catch (const std::bad_alloc &) {
                    batch = SmallBatch{};
                }
#ifdef FG_CUDA
                if (!interrupted && hybrid.active() && batch.count > 0 &&
                    i + batch.count == opt.inputs.size() &&
                    fg::hybrid_session_gpu_attempted(hybrid.session.get())) {
                    fg::hybrid_session_begin_teardown(hybrid.session.get(), /*device_reset=*/true);
                }
#endif
                if (!interrupted && publish_chunk(batch, opt, batch_inputs, flat_outputs,
                                                   !flat_targets.empty(), json_records, success)) {
                    i += batch.count - 1;
                    continue;
                }
            }
            if (interrupted) break;
            if (i < batch.first + batch.count) {
                auto &file = batch.files[i - batch.first];
                fg_cli::SourceFileInfo current;
                if (file.data && (opt.decode || hybrid.active() ||
                                  batch.backend == fg_encoder_backend(encoder.get())) &&
                    input_matches_file(file.input.get(), argument_path(in)) &&
                    !current.query(input_handle(file.input.get())) && current.matches(file.initial))
                    prepared = &file;
                else
                    file.input.reset();
            }
        }
        const bool is_last_input = opt.archive || i + 1 == opt.inputs.size();
        last_error_message.clear();
        if (!process(opt, in, encoder,
#ifdef FG_CUDA_DEVICE_API
                     cuda_decoder,
#endif
                     &hybrid,
                     backend_failed, batch_inputs, flat_target, flat_outputs, json_item, prepared,
                     prepared ? batch.backend : FG_BACKEND_NONE,
                     prepared ? batch.per_file : std::chrono::steady_clock::duration{},
                     is_last_input)) {
            success = false;
            batch_totals.failed += 1;
            if (stream_output) break;
            if (opt.json) json_item = json_failure(in, last_error_message);
        }
        if (opt.json && !json_item.empty()) {
            if (opt.jsonl) {
                std::printf("%s\n", json_item.c_str());
                std::fflush(stdout);
            } else {
                json_records.push_back(std::move(json_item));
            }
        }
        if (opt.archive || backend_failed) break;
    }
    if (!opt.json && !opt.quiet && !opt.verbose && interactive_stderr() && !opt.archive &&
        !opt.sfx && !opt.info && !opt.test && !opt.list && !opt.extract &&
        batch_totals.count + batch_totals.failed >= 2) {
        const std::string arrow = std::string(" ") + err_glyphs.arrow + " ";
        const std::string dot = std::string(" ") + err_glyphs.dot + " ";
        const char *times = glyph_unicode(err_glyphs) ? "\xc3\x97" : "x";
        const uint64_t files = batch_totals.count + batch_totals.failed;
        const double pct = !opt.decode
            ? (batch_totals.input ? 100.0 * double(batch_totals.output) / double(batch_totals.input) : 0.0)
            : (batch_totals.output ? 100.0 * double(batch_totals.input) / double(batch_totals.output) : 0.0);
        const double ratio = !opt.decode
            ? (batch_totals.output ? double(batch_totals.input) / double(batch_totals.output) : 0.0)
            : (batch_totals.input ? double(batch_totals.output) / double(batch_totals.input) : 0.0);
        const double wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - batch_start).count();
        const double speed = wall_seconds > 0
            ? double(batch_totals.raw) / wall_seconds / 1e6 : 0.0;
        char pct_buf[32], ratio_buf[32];
        std::snprintf(pct_buf, sizeof pct_buf, "%.1f%%", pct);
        std::snprintf(ratio_buf, sizeof ratio_buf, "%.2f", ratio);
        const std::string total = "  " + comma_uint(files) + " files   " +
            si_bytes(batch_totals.input) + arrow + si_bytes(batch_totals.output) + "   " +
            pct_buf + dot + ratio_buf + times + "   " + si_rate(speed) + "   " +
            comma_uint(batch_totals.failed) + " failed";
        std::fprintf(stderr, "%s\n", total.c_str());
    }
    if (opt.json && !opt.jsonl) {
        if (json_records.size() == 1 && (opt.inputs.size() == 1 || opt.archive)) {
            std::printf("%s\n", json_records[0].c_str());
        } else {
            std::fputs("[\n", stdout);
            for (size_t i = 0; i < json_records.size(); ++i) {
                std::printf("  %s%s\n", json_records[i].c_str(), i + 1 < json_records.size() ? "," : "");
            }
            std::fputs("]\n", stdout);
        }
    }
    if ((opt.info || opt.json) && !finish_stdout_report()) success = false;
    const int signal = interrupted.load(std::memory_order_relaxed);
    return signal ? (signal == SIGTERM ? 143 : 130) : success ? 0 : 1;
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) try {
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i) {
        const int needed = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1,
                                               nullptr, 0, nullptr, nullptr);
        if (!needed) return usage_error("invalid UTF-16 argument");
        std::string arg(needed, '\0');
        if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1,
                                 arg.data(), needed, nullptr, nullptr))
            return usage_error("invalid UTF-16 argument");
        arg.pop_back();
        args.push_back(std::move(arg));
    }
    return run(args);
}
#else
int main(int argc, char **argv) try { return run({argv, argv + argc}); }
#endif
catch (const std::bad_alloc &) {
    error_label_line("out of memory");
    return 1;
} catch (const std::exception &error) {
    error_label_line(error.what());
    return 1;
}
