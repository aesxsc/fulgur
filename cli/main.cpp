#include "benchmark.h"
#include "../src/parallelism.h"
#include "fulgur.h"
#ifdef FG_CUDA_DEVICE_API
#include "fulgur_cuda.h"
#include <cuda_runtime_api.h>
#endif
#ifdef FG_ARCHIVE
#include "tar_archive.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <string_view>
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
#include <signal.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/fs.h>
#include <sys/syscall.h>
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

void on_interrupt(int signum) { interrupted.store(signum, std::memory_order_relaxed); }
void on_listing_interrupt(int signum) {
    // A listing owns no staged output. Exiting here releases a blocked stdout
    // writer even if the signal arrived in a different thread.
    _exit(128 + signum);
}

size_t write_stdout_pipe(const void *data, size_t size, std::error_code &error) {
    // A blocking write can return a partial count when interrupted. Check
    // cancellation before writing again and leave no pending stdio buffer.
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
    return written;
}
#endif

struct Options {
    bool decode = false, stdout_output = false, force = false, verbose = false, quiet = false;
    bool archive = false, extract = false, list = false, test = false, info = false;
    bool stream_checksum = false, json = false, remove_source = false, keep_source = false;
    bool recursive = false, to_stdout = false, symlinks = false, dereference = false;
    unsigned strip_components = 0;
    int device = -1;
    fg_backend backend = FG_BACKEND_AUTO;
    fg_preset preset = FG_FAST;
    std::string output;
    std::vector<std::string> inputs;
    std::vector<std::string> includes, excludes;
};

struct FileIO {
    FILE *input = nullptr, *output = nullptr;
    size_t input_bytes = 0, output_bytes = 0;
    uint64_t total_input_bytes = 0;
    // Optional checksum envelope followed by stream header and first raw length.
    std::array<unsigned char, 8 + 8 + 4> prefix{};
    size_t prefix_offset = 0, prefix_size = 0;
    const char *progress_label = nullptr;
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
    const auto now = std::chrono::steady_clock::now();
    if (now < io.next_progress) return;
    const double secs = std::chrono::duration<double>(now - io.start_time).count();
    const double done_mib = double(archive_mode ? io.output_bytes : io.input_bytes) / double(1u << 20);
    const double mbps = secs > 0.0 ? double(archive_mode ? io.output_bytes : io.input_bytes) / secs / 1e6 : 0.0;
    if (!archive_mode && io.total_input_bytes > 0) {
        const double total_mib = double(io.total_input_bytes) / double(1u << 20);
        const double pct = std::min(100.0, 100.0 * double(io.input_bytes) / double(io.total_input_bytes));
        std::fprintf(stderr, "\r%s: %.1f / %.1f MiB (%.0f%%, %.0f MB/s)\033[K",
                     io.progress_label, done_mib, total_mib, pct, mbps);
    } else if (!archive_mode && io.output) {
        const double out_mib = double(io.output_bytes) / double(1u << 20);
        std::fprintf(stderr, "\r%s: %.1f MiB -> %.1f MiB (%.0f MB/s)\033[K",
                     io.progress_label, done_mib, out_mib, mbps);
    } else {
        std::fprintf(stderr, "\r%s: %.1f MiB %s (%.0f MB/s)\033[K",
                     io.progress_label, done_mib, archive_mode ? "archived" : "read", mbps);
    }
    std::fflush(stderr);
    io.progress_shown = true;
    io.next_progress = now + std::chrono::milliseconds(250);
}

std::string json_escape_str(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::error_code stdio_error() {
    return errno ? std::error_code(errno, std::generic_category())
                 : std::make_error_code(std::errc::io_error);
}

bool interactive_stderr() {
#ifdef _WIN32
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(fileno(stderr)) != 0;
#endif
}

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

fg_status read_input(FileIO &io, void *dst, size_t capacity, size_t *count) {
#ifdef _WIN32
    const bool pipe = stdin_pipe && io.input == stdin;
    // The handler must see the pipe if interruption races with starting the read.
    if (pipe) active_stdin_pipe.store(stdin_pipe);
#endif
    *count = interrupted ? 0 : std::fread(dst, 1, capacity, io.input);
    if (std::ferror(io.input)) io.read_error = stdio_error();
#ifdef _WIN32
    if (pipe) active_stdin_pipe.store(nullptr);
#endif
    io.input_bytes += *count;
    if (io.progress_label && io.input_bytes >= (4u << 20)) {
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
    return read_input(io, dst, capacity, count);
}

auto stream_decoder(FileIO &io) {
    FILE *input = io.input;
    if (!input || input == stdin) return fg_decompress_stream;
#ifdef _WIN32
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(input)));
    if (handle == INVALID_HANDLE_VALUE || GetFileType(handle) != FILE_TYPE_DISK)
        return fg_decompress_stream;
#else
    const auto handle = fileno(input);
#endif
    fg_cli::SourceFileInfo info;
    if (info.query(handle) || !info.regular() || info.size() < (256u << 10))
        return fg_decompress_stream;
    if (info.size() >= (2u << 20)) return fg_decompress_stream_pipelined;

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
    io.output_bytes += count;
    if (!io.input && io.progress_label && io.output_bytes >= (4u << 20)) {
        emit_progress(io, true);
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
#ifdef _WIN32
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stdin)));
    if (GetFileType(handle) != FILE_TYPE_DISK || info.query(handle) || !info.regular())
        return std::nullopt;
    const auto offset = _ftelli64(stdin);
#else
    if (info.query(STDIN_FILENO) || !info.regular()) return std::nullopt;
    const auto offset = ftello(stdin);
#endif
    if (offset < 0) return std::nullopt;
    const auto position = static_cast<uintmax_t>(offset);
    return info.size() - std::min<uintmax_t>(info.size(), position);
}
#endif

fg_backend compression_backend(const Options &opt) {
#ifdef FG_CUDA
    if (opt.backend == FG_BACKEND_AUTO && !opt.archive && opt.preset != FG_MAX_RATIO) {
        // Regular-file jobs pay for a fresh CUDA context. On hosts with at
        // least 16 available threads, software wins cold CLI jobs up to
        // 768 MiB across presets; CUDA amortizes startup above that.
        const bool wide = fg::available_threads() >= 16;
        uintmax_t remaining = wide ? 768u << 20 : 32u << 20;
        if (opt.preset == FG_FAST && !wide) remaining = 64u << 20;
        if (opt.preset == FG_HIGH && !wide) remaining = 4u << 20;
        if (const char *override = std::getenv("FULGUR_AUTO_LIMIT_MIB");
            override && *override) {
            uintmax_t mib = 0;
            bool valid = true;
            for (const char *p = override; *p; ++p) {
                if (*p < '0' || *p > '9') { valid = false; break; }
                mib = mib * 10u + uintmax_t(*p - '0');
                if (mib > (1u << 20)) { valid = false; break; }
            }
            if (valid) remaining = mib << 20;
        }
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
#else
using FileIdentity = std::pair<dev_t, ino_t>;

std::optional<FileIdentity> file_identity(const fs::path &path) {
    struct stat info;
    if (::stat(path.c_str(), &info) == 0)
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

void path_error(const fs::path &path, const char *message, std::error_code error = {}) {
    const auto utf8 = path.u8string();
    std::fprintf(stderr, "fulgur: %s: %s%s%s\n", reinterpret_cast<const char *>(utf8.c_str()),
                 message, error ? ": " : "", error ? error.message().c_str() : "");
}

#ifdef FG_CUDA
bool rewind_staged_output(FILE *output) {
    if (std::fflush(output) || std::fseek(output, 0, SEEK_SET)) return false;
#ifdef _WIN32
    return _chsize_s(_fileno(output), 0) == 0;
#else
    return ftruncate(fileno(output), 0) == 0;
#endif
}
#endif

std::error_code rename_output(const fs::path &from, const fs::path &to, bool force) {
#ifdef _WIN32
    if (MoveFileExW(from.c_str(), to.c_str(), force ? MOVEFILE_REPLACE_EXISTING : 0)) return {};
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

std::error_code publish_file(Staging &from, const fs::path &to, bool force) {
    auto error = rename_output(from.path, to, force);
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

const char help[] =
#ifdef FG_CUDA
    "fulgur  /  GPU-native lossless compression\n"
#else
    "fulgur  /  lossless compression (CPU build)\n"
#endif
    "\n"
    "Usage: fulgur [options] [--] FILE...\n"
    "       fulgur [options] [-]          Read redirected stdin\n"
    "       fulgur bench [options]        Run verified benchmarks (-b, --benchmark)\n"
    "       fulgur bench --help           Benchmark options. Use -- bench for a file.\n"
    "\n"
    "Compress to .fg and keep the original (use --rm to remove after success).\n"
#ifdef FG_CUDA_DEVICE_API
    "Restore on the CPU or GPU (--backend cuda). Use - once to read stdin.\n"
#else
    "Restore on the CPU. Use - once to read stdin.\n"
#endif
    "Use -- before dash-prefixed paths or ./- for a file named -.\n"
#ifdef FG_ARCHIVE
    "Directories become .tar.fg archives (or use -r to compress files individually).\n"
#endif
    "\n"
    "Examples:\n"
    "  fulgur -l high report.bin                 Write report.bin.fg\n"
    "  fulgur --info report.bin.fg               Inspect archive metadata\n"
    "  fulgur --test report.bin.fg               Check the archive\n"
    "  fulgur -d -o report.copy report.bin.fg    Restore to a new file\n"
#ifdef FG_ARCHIVE
    "  fulgur --archive -o logs.tar.fg logs/     Pack a directory\n"
    "  fulgur --list -v logs.tar.fg              List archive members in detail\n"
    "  fulgur --extract -o restored logs.tar.fg  Extract into restored/\n"
#endif
    "  fulgur -d < report.bin.fg > report.copy   Restore stdin to stdout\n"
    "\n"
    "Restore, verify, and inspect\n"
    "  -d, --decompress         Restore compressed input\n"
    "  -t, --test               Verify compressed input without writing output\n"
    "      --info               Inspect archive format, version, and size metadata\n"
#ifdef FG_ARCHIVE
    "\nDirectory archives\n"
    "  -a, --archive            Pack files and directories into one archive\n"
    "  -x, --extract            Extract an archive into a new directory\n"
    "      --list               List archive members and verify the stream\n"
    "      --include GLOB       Include only matching archive members (repeatable)\n"
    "      --exclude GLOB       Exclude matching archive members (repeatable)\n"
    "      --strip-components N Strip N leading path components on extract/list\n"
    "  -O, --to-stdout          Extract selected regular members to stdout\n"
    "      --symlinks           Store/restore safe relative intra-archive symlinks\n"
    "  -L, --dereference        Follow symlinks when creating an archive\n"
#endif
    "\nOutput and files\n"
    "  -c, --stdout             Write binary output to stdout\n"
    "  -o PATH                  Set the output path. Use - for binary stdout\n"
    "  -f, --force              Replace an existing output file\n"
    "  -k, --keep               Keep source files (default)\n"
    "      --rm                 Remove source file after publishing the output\n"
    "  -r, --recursive          Process regular files inside directories individually\n"
    "\nCompression and backends\n"
    "  -l, --level PRESET       fast (default), balanced, high, or max-ratio\n"
#ifdef FG_CUDA
#ifndef FG_BWT
    "                           max-ratio requires the CPU in this build\n"
#endif
    "      --backend NAME       auto (default), cpu, or cuda\n"
    "      --device INDEX       Require CUDA on the selected device\n"
#else
    "      --backend NAME       auto (default) or cpu\n"
#endif
    "      --stream-checksum    Add a checksum covering the whole stream\n"
    "\nReporting\n"
    "      --json               Emit machine-readable JSON summary to stdout\n"
    "  -q, --quiet              Suppress verbose and progress reporting\n"
    "  -v, --verbose            Show backend, size, ratio, speed, and time\n"
    "  -h, --help               Show this help\n"
    "      --version            Show the build version\n";

int usage_error(const char *msg, const char *argument = nullptr) {
    std::fprintf(stderr, "fulgur: %s%s%s. See --help.\n", msg, argument ? ": " : "",
                 argument ? argument : "");
    return 2;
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
#endif
    fg_backend used_backend = FG_BACKEND_CPU;
    bool cuda_explicit_error = false;
    fg_status init_status = FG_OK;
    decltype(&fg_decompress_stream) cpu_fn = fg_decompress_stream;
    bool use_cuda = false;

    void prepare(uint64_t regular_size) {
        cpu_fn = stream_decoder(io);
        used_backend = FG_BACKEND_CPU;
        use_cuda = false;
#ifdef FG_CUDA_DEVICE_API
        const bool want_cuda = (opt.backend == FG_BACKEND_CUDA || opt.device >= 0);
        // Cold restores pay CUDA startup and host transfers. The portable
        // path was faster through 1.1 GiB of checked input on the development
        // system, including streams with sustained coded ranges.
        const bool auto_cuda = (opt.backend == FG_BACKEND_AUTO &&
                                regular_size >= FG_CLI_AUTO_DECODE_MIN_BYTES);
        if (want_cuda || auto_cuda) {
            if (!cuda_decoder) {
                if (opt.device >= 0) {
                    if (cudaSetDevice(opt.device) != cudaSuccess) {
                        if (want_cuda) {
                            init_status = FG_GPU_ERROR;
                            cuda_explicit_error = true;
                        }
                        return;
                    }
                }
                fg_cuda_decoder *raw = nullptr;
                const auto st = fg_cuda_decoder_create(&raw);
                if (st != FG_OK) {
                    if (want_cuda) {
                        init_status = st;
                        cuda_explicit_error = true;
                    }
                    return;
                }
                cuda_decoder.reset(raw);
            }
            use_cuda = true;
        }
#else
        (void)regular_size;
#endif
    }

    fg_status run(fg_read_fn reader, fg_write_fn writer, void *user) {
        if (init_status != FG_OK) return init_status;
#ifdef FG_CUDA_DEVICE_API
        if (use_cuda && cuda_decoder) {
            fg_backend b = FG_BACKEND_NONE;
            const auto st = fg_cuda_decompress_stream(cuda_decoder.get(), reader, writer, user, &b);
            if (st == FG_OK && b != FG_BACKEND_NONE) used_backend = b;
            return st;
        }
#endif
        used_backend = FG_BACKEND_CPU;
        return cpu_fn(reader, writer, user);
    }
};

uint32_t rd_le32(const unsigned char *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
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
    FILE *fp = from_stdin ? stdin : file.get();
    uint64_t comp_bytes = 0;
    bool regular = false;
#ifdef _WIN32
    if (!from_stdin) {
        const auto h = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(fp)));
        fg_cli::SourceFileInfo fi;
        if (h != INVALID_HANDLE_VALUE && GetFileType(h) == FILE_TYPE_DISK && !fi.query(h) && fi.regular()) {
            regular = true;
            comp_bytes = fi.size();
        }
    }
#else
    if (!from_stdin) {
        fg_cli::SourceFileInfo fi;
        if (!fi.query(fileno(fp)) && fi.regular()) {
            regular = true;
            comp_bytes = fi.size();
        }
    }
#endif
    constexpr size_t full_inspect_limit = 16u << 20;
    fg_frame_info info{};
    info.struct_size = sizeof(info);
    fg_status st = FG_BAD_DATA;

    if (from_stdin || (regular && comp_bytes <= full_inspect_limit)) {
        std::vector<unsigned char> buf;
        if (regular) buf.reserve(static_cast<size_t>(comp_bytes));
        std::array<unsigned char, 65536> chunk{};
        for (;;) {
            if (interrupted) {
                path_error(source, "interrupted");
                return false;
            }
            const size_t n = std::fread(chunk.data(), 1, chunk.size(), fp);
            if (n > 0) {
                if (buf.size() + n > full_inspect_limit) {
                    path_error(source, "stream exceeds 16 MiB in-memory --info limit (pass a regular file path)");
                    return false;
                }
                buf.insert(buf.end(), chunk.begin(), chunk.begin() + n);
            }
            if (std::ferror(fp)) {
                path_error(source, "cannot read input", stdio_error());
                return false;
            }
            if (n < chunk.size()) break;
        }
        comp_bytes = buf.size();
        st = fg_inspect(buf.data(), buf.size(), &info);
    } else {
        // Bounded-memory O(records) scan for large regular files (> 16 MiB).
        uint64_t off = 0;
        uint64_t end = comp_bytes;
        auto read_at = [&](uint64_t pos, void *dst, size_t n) -> bool {
            if (pos > end || n > end - pos) return false;
#ifdef _WIN32
            if (_fseeki64(fp, static_cast<long long>(pos), SEEK_SET) != 0) return false;
#else
            if (fseeko(fp, static_cast<off_t>(pos), SEEK_SET) != 0) return false;
#endif
            return std::fread(dst, 1, n, fp) == n;
        };
        unsigned char hdr[8]{};
        bool is_fgar = false;
        uint32_t fgar_ver = 0;
        uint32_t flags = 0;
        if (read_at(off, hdr, 8) && std::memcmp(hdr, "FGAR", 4) == 0 && rd_le32(hdr + 4) == 1u) {
            is_fgar = true;
            fgar_ver = 1u;
            off += 8;
        }
        if (read_at(off, hdr, 8) && std::memcmp(hdr, "FGIC", 4) == 0) {
            if (hdr[4] != 3 || hdr[5] != 0 || hdr[6] != 0 || hdr[7] != 0 || end - off < 24) {
                st = FG_BAD_DATA;
            } else {
                flags |= FG_FRAME_CHECKED;
                off += 8;
                end -= 16;
            }
        }
        if (read_at(off, hdr, 6) && std::memcmp(hdr, "FBW", 3) == 0) {
            info.format = is_fgar ? FG_FORMAT_FGAR : FG_FORMAT_FBW;
            info.version = is_fgar ? fgar_ver : hdr[3];
            info.flags = flags;
            st = FG_OK;
        } else if (read_at(off, hdr, 8) && std::memcmp(hdr, "FULG", 4) == 0) {
            const uint32_t ver = rd_le32(hdr + 4);
            off += 8;
            uint64_t total_raw = 0, recs = 0;
            bool ended = false;
            unsigned char rec[12]{};
            while (off + 12 <= end) {
                if (interrupted) { path_error(source, "interrupted"); return false; }
                if (!read_at(off, rec, 12)) break;
                off += 12;
                const uint32_t raw = rd_le32(rec);
                const uint32_t field = rd_le32(rec + 4);
                const uint32_t csum = rd_le32(rec + 8);
                if (raw == 0) {
                    if (field == 0 && csum == 0 && off == end) ended = true;
                    break;
                }
                const uint32_t packed = field & 0x000fffffu;
                if (packed > end - off) break;
                off += packed;
                total_raw += raw;
                ++recs;
            }
            if (ended) {
                info.format = is_fgar ? FG_FORMAT_FGAR : FG_FORMAT_FULG;
                info.version = is_fgar ? fgar_ver : ver;
                info.flags = flags | FG_FRAME_SIZE_KNOWN;
                info.decoded_size = total_raw;
                info.record_count = recs;
                st = FG_OK;
            }
        }
    }

    if (st != FG_OK) {
        path_error(source, fg_status_string(st));
        return false;
    }

    const bool checked = (info.flags & FG_FRAME_CHECKED) != 0;
    const bool size_known = (info.flags & FG_FRAME_SIZE_KNOWN) != 0;
    const double ratio = (size_known && info.decoded_size > 0)
        ? 100.0 * double(comp_bytes) / double(info.decoded_size) : 0.0;

    if (opt.json) {
        char ratio_buf[32];
        std::snprintf(ratio_buf, sizeof(ratio_buf), "%.2f", ratio);
        json_out = "{\"path\":\"" + json_escape_str(name) + "\",\"format\":\"" +
            format_name(info.format) + "\",\"version\":" + std::to_string(info.version) +
            ",\"checked\":" + (checked ? "true" : "false") +
            ",\"compressed_bytes\":" + std::to_string(static_cast<unsigned long long>(comp_bytes)) +
            ",\"decoded_bytes\":" +
            (size_known ? std::to_string(static_cast<unsigned long long>(info.decoded_size)) : "null") +
            ",\"ratio_pct\":" + (size_known && info.decoded_size > 0 ? std::string(ratio_buf) : "null") +
            ",\"records\":" + std::to_string(static_cast<unsigned long long>(info.record_count)) + "}";
    } else {
        std::printf("%s: %s v%u%s, %llu compressed bytes",
                    name.c_str(), format_name(info.format), info.version,
                    checked ? " (checked)" : "",
                    static_cast<unsigned long long>(comp_bytes));
        if (size_known) {
            std::printf(" -> %llu decoded bytes (%.2f%%, %llu records)",
                        static_cast<unsigned long long>(info.decoded_size), ratio,
                        static_cast<unsigned long long>(info.record_count));
        }
        std::putchar('\n');
    }
    return true;
}

#ifdef FG_ARCHIVE
fg_archive::Options make_archive_options(const Options &opt) {
    fg_archive::Options ao;
    ao.includes = opt.includes;
    ao.excludes = opt.excludes;
    ao.strip_components = opt.strip_components;
    ao.to_stdout = opt.to_stdout;
    ao.symlinks = opt.symlinks;
    ao.dereference = opt.dereference;
    ao.verbose_list = opt.verbose;
    ao.json = opt.json;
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
    const bool extract_to_disk = (action == fg_archive::Action::extract && !opt.to_stdout);
    if (extract_to_disk) {
        if (!opt.output.empty()) destination = argument_path(opt.output);
        else if (!from_stdin && source.extension() == ".fg" && source.stem().extension() == ".tar") {
            destination = source;
            destination.replace_extension().replace_extension();
        }
        if (destination.empty()) {
            std::fprintf(stderr, "fulgur: specify an extraction directory with -o\n");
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
        if (fs::exists(destination_status)) {
            path_error(destination, "extraction destination exists (choose a new directory)");
            return false;
        }
    }
#endif
    if (!opt.quiet && !opt.json && interactive_stderr()) {
        io.progress_label = name.c_str();
        io.next_progress = start + std::chrono::milliseconds(500);
    }
    if (!from_stdin && !input) input = open_decode_input(source);
    io.input = from_stdin ? stdin : input.get();
    if (!io.input) {
        path_error(source, opt.test ? "cannot open input" : "cannot open archive", stdio_error());
        return false;
    }
    uint64_t regular_size = 0;
    if (!from_stdin) {
        fg_cli::SourceFileInfo fi;
#ifdef _WIN32
        const auto h = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(io.input)));
        if (h != INVALID_HANDLE_VALUE && GetFileType(h) == FILE_TYPE_DISK && !fi.query(h) && fi.regular())
            regular_size = fi.size();
#else
        if (!fi.query(fileno(io.input)) && fi.regular()) regular_size = fi.size();
#endif
        io.total_input_bytes = regular_size;
    }
    DecodeContext decoder{opt, io
#ifdef FG_CUDA_DEVICE_API
        , cuda_decoder
#endif
    };
    decoder.prepare(regular_size);
    const fg_write_fn discard = [](void *, const void *, size_t) {
        return interrupted ? FG_IO_ERROR : FG_OK;
    };
#ifdef FG_ARCHIVE
    if (extract_to_disk) {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        staging.path = destination.parent_path() / (".fulgur-extract-" + std::to_string(nonce) + ".tmp");
        if (!fg_archive::create_staging(staging.path, ec)) {
            path_error(destination, "cannot create extraction staging directory", ec);
            return false;
        }
        staging.owned = true;
    }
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
    fg_status status;
    try {
        fg_write_fn out_fn = discard;
        void *out_ptr = &listing;
        if (opt.list && opt.json) {
            out_fn = collect_json;
            out_ptr = &json_members;
        } else if (opt.list || opt.to_stdout) {
            out_fn = write_file;
            out_ptr = &listing;
        }
        status = fg_archive::read(decomp, read_file, &io, action, staging.path, detail,
                                  out_fn, out_ptr, arch_opt, &stats);
    } catch (const std::bad_alloc &) {
        status = FG_NO_MEMORY;
    } catch (const std::exception &e) {
        detail = e.what();
        status = FG_IO_ERROR;
    }
    input.reset();
    clear_progress(io);
    std::error_code flush_error, publish_error;
    if ((opt.list && !opt.json) || opt.to_stdout) {
        if (status == FG_OK && std::fflush(stdout)) flush_error = stdio_error();
    }
    if (interrupted || flush_error) status = FG_IO_ERROR;
    if (staging.owned && status == FG_OK) {
        publish_error = rename_output(staging.path, destination, false);
        if (publish_error) status = FG_IO_ERROR;
        else staging.owned = false;
    }
#else
    auto status = decoder.run(read_file, discard, &io);
    clear_progress(io);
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
                json_out = "{\"action\":\"list\",\"archive\":\"" + json_escape_str(name) +
                    "\",\"backend\":\"" + backend + "\",\"members\":[" +
                    (json_members.empty() ? "" : "\n" + json_members + "\n  ") +
                    "],\"total_members\":" + std::to_string(static_cast<unsigned long long>(stats.members)) +
                    ",\"total_bytes\":" + std::to_string(static_cast<unsigned long long>(stats.total_bytes)) +
                    ",\"skipped\":" + std::to_string(static_cast<unsigned long long>(stats.skipped)) +
                    ",\"seconds\":" + sec_buf + "}";
            } else if (action == fg_archive::Action::extract) {
                json_out = "{\"action\":\"extract\",\"archive\":\"" + json_escape_str(name) +
                    "\",\"destination\":\"" + json_escape_str(reinterpret_cast<const char *>(destination.u8string().c_str())) +
                    "\",\"backend\":\"" + backend +
                    "\",\"members\":" + std::to_string(static_cast<unsigned long long>(stats.members)) +
                    ",\"total_bytes\":" + std::to_string(static_cast<unsigned long long>(stats.total_bytes)) +
                    ",\"skipped\":" + std::to_string(static_cast<unsigned long long>(stats.skipped)) +
                    ",\"seconds\":" + sec_buf + "}";
            } else {
                json_out = "{\"action\":\"test\",\"path\":\"" + json_escape_str(name) +
                    "\",\"backend\":\"" + backend + "\",\"ok\":true,\"compressed_bytes\":" +
                    std::to_string(io.input_bytes) + ",\"seconds\":" + sec_buf + "}";
            }
#else
            json_out = "{\"action\":\"test\",\"path\":\"" + json_escape_str(name) +
                "\",\"backend\":\"" + backend + "\",\"ok\":true,\"compressed_bytes\":" +
                std::to_string(io.input_bytes) + ",\"seconds\":" + sec_buf + "}";
#endif
        } else if (opt.verbose && !opt.quiet) {
#ifdef FG_ARCHIVE
            if (opt.list) {
                std::fprintf(stderr, "%s [%s]: %llu members, %llu bytes (%zu compressed bytes in %.3f s)\n",
                             name.c_str(), backend,
                             static_cast<unsigned long long>(stats.members),
                             static_cast<unsigned long long>(stats.total_bytes),
                             io.input_bytes, seconds);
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

fg_status initialize_encoder(const Options &opt, Encoder &encoder, bool small_archive = false) {
    const auto backend = small_archive ? FG_BACKEND_CPU : compression_backend(opt);
#if defined(FG_CUDA)
    // Two driver work queues reduce cold High latency. Honor explicit overrides.
    if (opt.preset == FG_HIGH && backend != FG_BACKEND_CPU) {
#ifdef _WIN32
        if (GetEnvironmentVariableW(L"CUDA_DEVICE_MAX_CONNECTIONS", nullptr, 0) == 0 &&
            GetLastError() == ERROR_ENVVAR_NOT_FOUND)
            _putenv_s("CUDA_DEVICE_MAX_CONNECTIONS", "2");
#else
        setenv("CUDA_DEVICE_MAX_CONNECTIONS", "2", 0);
#endif
    }
#endif
    fg_encoder *raw = nullptr;
    const auto status = fg_encoder_create_with_backend(&raw, opt.preset, backend, opt.device);
    if (status != FG_OK) return status;
    encoder.reset(raw);
    if (opt.backend == FG_BACKEND_AUTO && !opt.quiet && interactive_stderr() &&
        fg_encoder_backend(raw) == FG_BACKEND_CPU)
        std::fputs("fulgur: using the software encoder\n", stderr);
    return FG_OK;
}

#ifdef FG_ARCHIVE
#ifdef FG_CUDA
size_t archive_software_probe_limit(const Options &opt, const std::vector<fs::path> &inputs) {
    constexpr size_t limit = 8u << 20;
    if (opt.backend != FG_BACKEND_AUTO || (!opt.archive && opt.inputs.size() != 1) ||
        (opt.preset != FG_FAST && opt.preset != FG_BALANCED)) return 0;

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

bool process(const Options &opt, const std::string &name, Encoder &encoder,
#ifdef FG_CUDA_DEVICE_API
             CudaDecoder &cuda_decoder,
#endif
             bool &backend_failed, const std::set<FileIdentity> &batch_inputs,
             std::string &json_out) {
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
    OpenFile input;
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
    if (opt.decode && !from_stdin && !to_stdout && fs::is_regular_file(source, error)) {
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
        if (fg_archive::has_magic(io.prefix.data(), count))
            return inspect_or_extract(opt, name,
#ifdef FG_CUDA_DEVICE_API
                                      cuda_decoder,
#endif
                                      json_out, std::move(input), io);
    }
    const bool is_archive = opt.archive || (!opt.decode && !from_stdin && fs::is_directory(source, error));
    std::vector<fs::path> archive_inputs;
    if (is_archive) {
        source = fs::absolute(source, error).lexically_normal();
        if (source.filename().empty()) source = source.parent_path();
        if (opt.archive) {
            for (const auto &in : opt.inputs) archive_inputs.push_back(argument_path(in));
        } else archive_inputs.push_back(source);
        for (auto &in : archive_inputs) {
            in = fs::absolute(in, error).lexically_normal();
            if (in.filename().empty()) in = in.parent_path();
            if (error || in.filename().empty() || !fg_archive::safe_ancestors(in.parent_path(), error)) {
                std::fprintf(stderr, "fulgur: archive source must have a link-free parent\n");
                return false;
            }
        }
        for (size_t i = 0; i < archive_inputs.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                if (fg_archive::contains(archive_inputs[i].filename(), archive_inputs[j].filename()) &&
                    fg_archive::contains(archive_inputs[j].filename(), archive_inputs[i].filename())) {
                    std::fprintf(stderr, "fulgur: duplicate archive root names\n");
                    return false;
                }
    }
#else
    constexpr bool is_archive = false;
#endif
    const auto destination_is_batch_input = [&] {
        if (batch_inputs.empty()) return false;
        const auto id = file_identity(target);
        return id && batch_inputs.count(*id) != 0;
    };
    if (!to_stdout) {
        if (!opt.output.empty()) target = argument_path(opt.output);
        else if (!opt.decode) { target = source; target += is_archive ? ".tar.fg" : ".fg"; }
        else if (source.extension() == ".fg") { target = source; target.replace_extension(); }
        else {
            std::fprintf(stderr, "fulgur: %s: specify an output path with -o\n", name.c_str());
            return false;
        }
        if (from_stdin ? opt.force && input_matches_file(stdin, target) : fs::equivalent(source, target, error)) {
            path_error(target, "destination is the input");
            return false;
        }
        const auto target_status = fs::symlink_status(target, error);
        if (error && error != std::errc::no_such_file_or_directory) {
            path_error(target, "cannot inspect destination", error);
            return false;
        }
        if (fs::exists(target_status) && !fs::is_regular_file(target_status) &&
            !fs::is_symlink(target_status)) {
            path_error(target, "destination must be a regular file or symbolic link");
            return false;
        }
        if (fs::exists(target_status) && !opt.force) {
            path_error(target, "destination exists (use --force to replace a file)");
            return false;
        }
        if (fs::exists(target_status) && destination_is_batch_input()) {
            path_error(target, "destination is another input in this batch");
            return false;
        }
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
                    std::fprintf(stderr, "fulgur: archive output is inside an input path\n");
                    return false;
                }
            }
        }
#endif
    }

    if (!opt.quiet && !opt.json && interactive_stderr()) {
        io.progress_label = name.c_str();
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
    uint64_t regular_decode_size = 0;
#ifdef _WIN32
    const auto source_handle = input
        ? reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(input.get()))) : INVALID_HANDLE_VALUE;
    if (source_handle != INVALID_HANDLE_VALUE && GetFileType(source_handle) == FILE_TYPE_DISK) {
#else
    const int source_handle = input ? fileno(input.get()) : -1;
    if (source_handle >= 0) {
#endif
        if (!opt.decode) {
            if (const auto inspect_error = initial.query(source_handle)) {
                path_error(source, "cannot inspect input", inspect_error);
                return false;
            }
            regular_input = initial.regular();
            if (regular_input) io.total_input_bytes = initial.size();
        } else {
            fg_cli::SourceFileInfo dfi;
            if (!dfi.query(source_handle) && dfi.regular()) {
                regular_decode_size = dfi.size();
                io.total_input_bytes = regular_decode_size;
            }
        }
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
    auto compress_stream = [&](fg_encoder *input_encoder, fg_read_fn reader,
                               fg_write_fn writer, void *user) {
        bool read_ahead = pipelined || (regular_input && initial.size() >= (16ULL << 20) &&
            opt.preset != FG_MAX_RATIO);
#ifdef FG_CUDA
        // A one-shot file needs two full batches to use the extra slot.
        constexpr uint64_t min_shared_input = 16ULL << 20;
        if (regular_input && opt.inputs.size() == 1 && initial.size() < min_shared_input &&
            fg_encoder_backend(input_encoder) == FG_BACKEND_CUDA)
            read_ahead = false;
#endif
        if (opt.stream_checksum)
            return fg_compress_stream_checked(input_encoder, reader, writer, user, read_ahead);
        auto encode = read_ahead ? fg_compress_stream_pipelined : fg_compress_stream;
        return encode(input_encoder, reader, writer, user);
    };
    std::string detail;
    fg_status status = interrupted ? FG_IO_ERROR : FG_OK;
    size_t archive_software_limit = 0;
#if defined(FG_ARCHIVE) && defined(FG_CUDA)
    if (is_archive && !encoder) archive_software_limit = archive_software_probe_limit(opt, archive_inputs);
#endif
    if (status == FG_OK && !opt.decode && !encoder && !archive_software_limit) {
        status = initialize_encoder(opt, encoder);
        backend_failed = status != FG_OK;
    }
    uint64_t archive_input_bytes = 0;
    bool archive_codec_failed = false;
#ifdef FG_ARCHIVE
    fg_archive::Stats archive_stats{};
#endif
    auto compress = [&]() -> fg_status {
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
    DecodeContext decoder{opt, io
#ifdef FG_CUDA_DEVICE_API
        , cuda_decoder
#endif
    };
    if (status == FG_OK && !interrupted) {
        if (opt.decode) {
            decoder.prepare(regular_decode_size);
            status = decoder.run(read_file, write_file, &io);
        } else {
            status = compress();
        }
    }
#ifdef FG_CUDA
    const bool cuda_failed = status == FG_GPU_ERROR || status == FG_NO_MEMORY;
    const auto announce_retry = [&] {
        clear_progress(io);
        if (!opt.quiet && !opt.json)
            std::fprintf(stderr, "fulgur: %s: CUDA failed (%s). Retrying on CPU.\n",
                         name.c_str(), fg_status_string(status));
    };
    const auto restart_io = [&](bool seek_input) {
        if (seek_input && std::fseek(io.input, 0, SEEK_SET)) {
            io.read_error = stdio_error();
            return FG_IO_ERROR;
        }
        if (!rewind_staged_output(io.output)) {
            io.write_error = stdio_error();
            return FG_IO_ERROR;
        }
        io.prefix_offset = io.prefix_size = 0;
        io.input_bytes = io.output_bytes = 0;
        io.read_error.clear();
        io.write_error.clear();
        io.next_progress = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        return FG_OK;
    };
#ifdef FG_CUDA_DEVICE_API
    if (cuda_failed && !interrupted && opt.decode && decoder.use_cuda &&
        regular_decode_size && !to_stdout && opt.backend == FG_BACKEND_AUTO) {
        announce_retry();
        cuda_decoder.reset();
        decoder.use_cuda = false;
        status = restart_io(true);
        if (status == FG_OK && !interrupted)
            status = decoder.run(read_file, write_file, &io);
    }
#endif
    if (cuda_failed && !interrupted && !opt.decode && (regular_input || archive_codec_failed) && !to_stdout &&
        opt.backend == FG_BACKEND_AUTO && fg_encoder_backend(encoder.get()) == FG_BACKEND_CUDA) {
        announce_retry();
        status = restart_io(regular_input);
        if (status == FG_OK && !interrupted) {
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
    if (status == FG_OK && !opt.decode && regular_input && !interrupted) {
        fg_cli::SourceFileInfo current;
        if (const auto inspect_error = current.query(source_handle)) {
            clear_progress(io);
            path_error(source, "cannot recheck input", inspect_error);
            return false;
        }
        if (!current.matches(initial)) {
            detail = "input changed during compression";
            status = FG_IO_ERROR;
        }
    }
    const int flush = to_stdout ? std::fflush(io.output) : std::fclose(output.release());
    const auto flush_error = flush ? stdio_error() : std::error_code{};
    std::error_code publish_error;
    clear_progress(io);
    if (interrupted && status == FG_OK) status = FG_IO_ERROR;
    if (!flush && status == FG_OK && !to_stdout) {
        // Compare with the open input even if its original name has moved.
        if (opt.force && io.input && input_matches_file(io.input, target)) {
            path_error(target, "destination is the input");
            return false;
        }
        if (destination_is_batch_input()) {
            path_error(target, "destination is another input in this batch");
            return false;
        }
        publish_error = publish_file(staging, target, opt.force);
    }
    if (status != FG_OK) {
        if (interrupted) path_error(source, "interrupted");
        else if (status == FG_IO_ERROR && io.read_error)
            path_error(source, "cannot read input", io.read_error);
        else if (status == FG_IO_ERROR && io.write_error)
            path_error(to_stdout ? argument_path("-") : target, "cannot write output", io.write_error);
#ifndef FG_CUDA
        else if (status == FG_UNSUPPORTED && !opt.decode && opt.backend == FG_BACKEND_CUDA)
            path_error(source, "this build has no CUDA encoder (use --backend cpu without --device, or install the CUDA build)");
#endif
        else std::fprintf(stderr, "fulgur: %s: %s%s%s\n", name.c_str(), fg_status_string(status),
                          detail.empty() ? "" : ": ", detail.c_str());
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
    // Remove the source only after publishing the destination.
    if (opt.remove_source && !from_stdin && !to_stdout && !is_archive) {
        input.reset(); // Close handle before unlink (required on Windows).
        std::error_code rm_error;
        fs::remove(source, rm_error);
        if (rm_error) {
            path_error(source, "cannot remove source file", rm_error);
            return false;
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto input_bytes = is_archive ? archive_input_bytes : uint64_t(io.input_bytes);
    const char *backend = opt.decode
        ? (decoder.used_backend == FG_BACKEND_CUDA ? "cuda" : "cpu")
        : (fg_encoder_backend(encoder.get()) == FG_BACKEND_CUDA ? "cuda" : "cpu");
    const auto raw_bytes = opt.decode ? io.output_bytes : input_bytes;
    const double mbps = seconds > 0 ? double(raw_bytes) / seconds / 1e6 : 0.0;
    const double ratio = input_bytes ? 100.0 * double(io.output_bytes) / double(input_bytes) : 0.0;
    if (opt.json) {
        char sec_buf[32], mbps_buf[32], ratio_buf[32];
        std::snprintf(sec_buf, sizeof(sec_buf), "%.6f", seconds);
        std::snprintf(mbps_buf, sizeof(mbps_buf), "%.2f", mbps);
        std::snprintf(ratio_buf, sizeof(ratio_buf), "%.2f", ratio);
        const char *act = opt.decode ? "decompress" : (is_archive ? "archive" : "compress");
        const auto dst_str = to_stdout ? std::string("-")
            : std::string(reinterpret_cast<const char *>(target.u8string().c_str()));
        json_out = "{\"action\":\"" + std::string(act) + "\",\"source\":\"" + json_escape_str(name) +
            "\",\"destination\":\"" + json_escape_str(dst_str) + "\",\"backend\":\"" + backend +
            "\",\"input_bytes\":" + std::to_string(static_cast<unsigned long long>(input_bytes)) +
            ",\"output_bytes\":" + std::to_string(io.output_bytes) +
            ",\"ratio_pct\":" + ratio_buf + ",\"mb_per_s\":" + mbps_buf +
            ",\"seconds\":" + sec_buf;
#ifdef FG_ARCHIVE
        if (is_archive) {
            json_out += ",\"members\":" + std::to_string(static_cast<unsigned long long>(archive_stats.members)) +
                ",\"skipped\":" + std::to_string(static_cast<unsigned long long>(archive_stats.skipped));
        }
#endif
        if (opt.remove_source && !from_stdin && !to_stdout && !is_archive) {
            json_out += ",\"source_removed\":true";
        }
        json_out += "}";
    } else if (opt.verbose && !opt.quiet) {
        std::fprintf(stderr, "%s [%s]: %llu%s -> %zu bytes in %.3f s (%.2f MB/s, %.2f%% of input)\n",
                     name.c_str(), backend, static_cast<unsigned long long>(input_bytes),
                     is_archive ? " tar bytes" : " bytes", io.output_bytes, seconds,
                     mbps, ratio);
    }
    return true;
}

bool expand_recursive_inputs(const Options &opt, std::vector<std::string> &expanded) {
    expanded.clear();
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
            expanded.push_back(raw);
            continue;
        }
        if (!fs::is_directory(st)) continue;
        std::vector<fs::path> found;
        auto it = fs::recursive_directory_iterator(path, fs::directory_options::skip_permission_denied, ec);
        if (ec) {
            path_error(path, "cannot traverse directory", ec);
            return false;
        }
        for (; it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (ec) { ec.clear(); continue; }
            const auto cst = fs::symlink_status(it->path(), ec);
            if (ec || fs::is_symlink(cst) || !fs::is_regular_file(cst)) continue;
            const bool is_fg = it->path().extension() == ".fg";
            if (!opt.decode && !opt.info && is_fg) continue;
            if ((opt.decode || opt.info) && !is_fg) continue;
            found.push_back(it->path());
        }
        std::sort(found.begin(), found.end());
        for (const auto &f : found) {
            const auto u8 = f.u8string();
            expanded.emplace_back(reinterpret_cast<const char *>(u8.data()), u8.size());
        }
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
    if ((opt.stdout_output || opt.output == "-" || opt.list || opt.to_stdout) &&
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

int run(const std::vector<std::string> &args) {
    if (args.size() > 1 && (args[1] == "bench" || args[1] == "-b" || args[1] == "--benchmark")) {
        Options signals;
        signals.stdout_output = true;
        if (install_handlers(signals)) return 1;
        return fg_bench::run(args, interrupted);
    }
    Options opt;
    bool positional = false;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (positional) { opt.inputs.push_back(args[i]); continue; }
        if (a == "--") { positional = true; continue; }
        if (a == "--help" || a == "-h") { std::fputs(help, stdout); return 0; }
        if (a == "--version") { std::puts("fulgur " FULGUR_VERSION_STRING); return 0; }
        if (a == "-d" || a == "--decompress") opt.decode = true;
        else if (a == "-t" || a == "--test") opt.test = opt.decode = true;
        else if (a == "--info") opt.info = true;
        else if (a == "--stream-checksum") opt.stream_checksum = true;
#ifdef FG_ARCHIVE
        else if (a == "-a" || a == "--archive") opt.archive = true;
        else if (a == "-x" || a == "--extract") opt.extract = opt.decode = true;
        else if (a == "--list") opt.list = opt.decode = true;
        else if (a == "-O" || a == "--to-stdout") opt.to_stdout = true;
        else if (a == "--symlinks") opt.symlinks = true;
        else if (a == "-L" || a == "--dereference") opt.dereference = true;
        else if (a == "--include") {
            if (++i == args.size() || args[i].empty()) return usage_error("missing --include pattern");
            opt.includes.push_back(args[i]);
        } else if (a == "--exclude") {
            if (++i == args.size() || args[i].empty()) return usage_error("missing --exclude pattern");
            opt.excludes.push_back(args[i]);
        } else if (a == "--strip-components") {
            if (++i == args.size()) return usage_error("missing --strip-components count");
            const char *last = args[i].data() + args[i].size();
            unsigned val = 0;
            const auto parsed = std::from_chars(args[i].data(), last, val);
            if (parsed.ec != std::errc() || parsed.ptr != last)
                return usage_error("invalid --strip-components count");
            opt.strip_components = val;
        }
#endif
        else if (a == "-c" || a == "--stdout") opt.stdout_output = true;
        else if (a == "-f" || a == "--force") opt.force = true;
        else if (a == "-k" || a == "--keep") opt.keep_source = true;
        else if (a == "--rm") opt.remove_source = true;
        else if (a == "-r" || a == "--recursive") opt.recursive = true;
        else if (a == "--json") opt.json = true;
        else if (a == "-q" || a == "--quiet") opt.quiet = true;
        else if (a == "-v" || a == "--verbose") opt.verbose = true;
        else if (a == "-o") {
            if (++i == args.size() || args[i].empty()) return usage_error("missing output path");
            opt.output = args[i];
        } else if (a == "-l" || a == "--level") {
            if (++i == args.size()) return usage_error("missing preset");
            if (args[i] == "fast") opt.preset = FG_FAST;
            else if (args[i] == "balanced") opt.preset = FG_BALANCED;
            else if (args[i] == "high") opt.preset = FG_HIGH;
            else if (args[i] == "max-ratio") opt.preset = FG_MAX_RATIO;
            else return usage_error("preset must be fast, balanced, high, or max-ratio");
        } else if (a == "--backend") {
            if (++i == args.size()) return usage_error("missing backend");
            if (args[i] == "auto") opt.backend = FG_BACKEND_AUTO;
            else if (args[i] == "cpu") opt.backend = FG_BACKEND_CPU;
            else if (args[i] == "cuda") opt.backend = FG_BACKEND_CUDA;
            else return usage_error("backend must be auto, cpu, or cuda");
        } else if (a == "--device") {
            if (++i == args.size()) return usage_error("missing device index");
            const char *last = args[i].data() + args[i].size();
            const auto parsed = std::from_chars(args[i].data(), last, opt.device);
            if (parsed.ec != std::errc() || parsed.ptr != last || opt.device < 0)
                return usage_error("invalid device index");
        } else if (a != "-" && !a.empty() && a[0] == '-') return usage_error("unknown option", args[i].c_str());
        else opt.inputs.push_back(args[i]);
    }
    if (opt.inputs.empty()) {
        if (!redirected_stdin()) return usage_error("missing input");
        opt.inputs.emplace_back("-");
        if (!opt.archive && !opt.extract && !opt.recursive && !opt.remove_source &&
            !opt.info && !opt.list && !opt.test && opt.output.empty())
            opt.stdout_output = true;
    }
    if (opt.info && (opt.decode || opt.archive || opt.stdout_output || !opt.output.empty() || opt.stream_checksum))
        return usage_error("--info cannot be combined with compression, decompression, or output flags");
    if (opt.decode && opt.stream_checksum) return usage_error("--stream-checksum requires compression");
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
    if (opt.json && (opt.stdout_output || opt.output == "-" || opt.to_stdout))
        return usage_error("--json conflicts with binary stdout output");
    if (opt.stdout_output && !opt.output.empty() && opt.output != "-")
        return usage_error("-c conflicts with a named output");
    if (!opt.archive && (opt.stdout_output || !opt.output.empty()) && opt.inputs.size() != 1)
        return usage_error("output options require a single input");
    bool reads_stdin = false;
    for (const auto &in : opt.inputs) {
        if (in != "-") continue;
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
    if (opt.recursive) {
        std::vector<std::string> expanded;
        if (!expand_recursive_inputs(opt, expanded)) return 1;
        if (expanded.empty()) {
            if (!opt.quiet && !opt.json) std::fputs("fulgur: no matching regular files found\n", stderr);
            if (opt.json) std::puts("[]");
            return 0;
        }
        opt.inputs = std::move(expanded);
    }
    const bool binary_stdout = opt.stdout_output || opt.output == "-" || opt.to_stdout;
#ifdef _WIN32
    if (binary_stdout) {
        const int fd = _fileno(stdout);
        if (_isatty(fd)) return usage_error("refusing binary output to a terminal");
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
        if (isatty(STDOUT_FILENO)) return usage_error("refusing binary output to a terminal");
        struct stat info{};
        stdout_pipe = fstat(STDOUT_FILENO, &info) == 0 && S_ISFIFO(info.st_mode);
    }
#endif
    if (install_handlers(opt)) return 1;
    Encoder encoder(nullptr, fg_encoder_destroy);
#ifdef FG_CUDA_DEVICE_API
    CudaDecoder cuda_decoder(nullptr, fg_cuda_decoder_destroy);
#endif
    std::set<FileIdentity> batch_inputs;
    if (opt.force && opt.inputs.size() > 1 && !opt.archive && !opt.test && !opt.list && !opt.extract && !opt.info) {
        for (const auto &in : opt.inputs) {
            if (interrupted) break;
            if (const auto id = file_identity(argument_path(in))) batch_inputs.insert(*id);
        }
    }
    bool backend_failed = false;
    bool success = true;
    std::vector<std::string> json_records;
    for (const auto &in : opt.inputs) {
        if (interrupted) break;
        std::string json_item;
        if (!process(opt, in, encoder,
#ifdef FG_CUDA_DEVICE_API
                     cuda_decoder,
#endif
                     backend_failed, batch_inputs, json_item)) {
            success = false;
        } else if (opt.json && !json_item.empty()) {
            json_records.push_back(std::move(json_item));
        }
        if (opt.archive || backend_failed) break;
    }
    if (opt.json && !json_records.empty()) {
        if (json_records.size() == 1 && (opt.inputs.size() == 1 || opt.archive)) {
            std::printf("%s\n", json_records[0].c_str());
        } else {
            std::fputs("[\n", stdout);
            for (size_t i = 0; i < json_records.size(); ++i) {
                std::printf("  %s%s\n", json_records[i].c_str(), i + 1 < json_records.size() ? "," : "");
            }
            std::fputs("]\n", stdout);
        }
        if (std::fflush(stdout)) success = false;
    }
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
    std::fputs("fulgur: out of memory\n", stderr);
    return 1;
} catch (const std::exception &error) {
    std::fprintf(stderr, "fulgur: %s\n", error.what());
    return 1;
}
