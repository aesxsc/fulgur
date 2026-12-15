#include "benchmark.h"
#include "fulgur.h"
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
    bool archive = false, extract = false, list = false, test = false;
    bool stream_checksum = false;
    int device = -1;
    fg_backend backend = FG_BACKEND_AUTO;
    fg_preset preset = FG_FAST;
    std::string output;
    std::vector<std::string> inputs;
};

struct FileIO {
    FILE *input = nullptr, *output = nullptr;
    size_t input_bytes = 0, output_bytes = 0;
    // Optional checksum envelope followed by stream header and first raw length.
    std::array<unsigned char, 8 + 8 + 4> prefix{};
    size_t prefix_offset = 0, prefix_size = 0;
    const char *progress_label = nullptr;
    std::chrono::steady_clock::time_point next_progress;
    std::error_code read_error, write_error;
};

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
    if (io.progress_label && io.input_bytes >= (32u << 20)) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= io.next_progress) {
            if (io.output)
                std::fprintf(stderr, "%s: %zu MiB read, %zu MiB written\n",
                             io.progress_label, io.input_bytes >> 20, io.output_bytes >> 20);
            else
                std::fprintf(stderr, "%s: %zu MiB read\n", io.progress_label, io.input_bytes >> 20);
            io.next_progress = now + std::chrono::seconds(5);
        }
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
    if (!io.input && io.progress_label && io.output_bytes >= (16u << 20)) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= io.next_progress) {
            std::fprintf(stderr, "%s: %zu MiB archived\n", io.progress_label, io.output_bytes >> 20);
            io.next_progress = now + std::chrono::seconds(5);
        }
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

fg_backend compression_backend(const Options &opt) {
#ifdef FG_CUDA
    if (opt.backend == FG_BACKEND_AUTO && !opt.archive && opt.preset != FG_MAX_RATIO) {
        // Regular-file jobs pay for a fresh CUDA context. On hosts with
        // enough CPU workers to fill a batch, Fast and Balanced stay
        // competitive much longer. High amortizes startup sooner.
        const bool wide = std::thread::hardware_concurrency() >= 16;
        uintmax_t remaining = wide ? 1024u << 20 : 32u << 20;
        if (opt.preset == FG_FAST && !wide) remaining = 64u << 20;
        if (opt.preset == FG_HIGH) remaining = wide ? 96u << 20 : 4u << 20;
        for (const auto &input : opt.inputs) {
            if (input == "-") return FG_BACKEND_AUTO;
            std::error_code error;
            const auto path = argument_path(input);
            if (!fs::is_regular_file(path, error)) return FG_BACKEND_AUTO;
            const auto size = fs::file_size(path, error);
            if (error || size > remaining) return FG_BACKEND_AUTO;
            remaining -= size;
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
    "fulgur  /  lossless compression\n"
    "\n"
    "Usage: fulgur [options] [--] FILE...\n"
    "       fulgur [options] -\n"
    "       fulgur bench [options]        Run verified benchmarks (-b, --benchmark)\n"
    "       fulgur bench --help           Benchmark options. Use -- bench for a file.\n"
    "\n"
    "Compress to .fg and keep the original. Restore on the CPU.\n"
    "Use - once to read stdin. Use -- before dash-prefixed paths or ./- for\n"
    "a file named -.\n"
#ifdef FG_ARCHIVE
    "Directories become .tar.fg archives. Extract into a new directory.\n"
#endif
    "\n"
    "Examples:\n"
    "  fulgur -l high report.bin                 Write report.bin.fg\n"
    "  fulgur --test report.bin.fg               Check the archive\n"
    "  fulgur -d -o report.copy report.bin.fg    Restore to a new file\n"
#ifdef FG_ARCHIVE
    "  fulgur --archive -o logs.tar.fg logs/     Pack a directory\n"
    "  fulgur --extract -o restored logs.tar.fg  Extract into restored/\n"
#endif
    "  fulgur -d -c - < report.bin.fg            Restore stdin to stdout\n"
    "\n"
    "Restore and verify\n"
    "  -d, --decompress         Restore compressed input\n"
    "  -t, --test               Verify compressed input without writing output\n"
#ifdef FG_ARCHIVE
    "\nDirectory archives\n"
    "  -a, --archive            Pack files and directories into one archive\n"
    "  -x, --extract            Extract an archive into a new directory\n"
    "      --list               List archive members and verify the stream\n"
#endif
    "\nOutput\n"
    "  -c, --stdout             Write binary output to stdout\n"
    "  -o PATH                  Set the output path. Use - for binary stdout\n"
    "  -f, --force              Replace an existing output file\n"
    "\nCompression\n"
    "  -l, --level PRESET       fast (default), balanced, high, or max-ratio\n"
    "      --backend NAME       auto (default), cpu, or cuda\n"
    "      --device INDEX       Require CUDA on the selected device\n"
    "      --stream-checksum    Add a checksum covering the whole stream\n"
    "\nReporting\n"
    "  -q, --quiet              Suppress verbose reporting\n"
    "  -v, --verbose            Show backend, size, ratio, speed, and time\n"
    "  -h, --help               Show this help\n"
    "      --version            Show the build version\n";

int usage_error(const char *msg, const char *argument = nullptr) {
    std::fprintf(stderr, "fulgur: %s%s%s. See --help.\n", msg, argument ? ": " : "",
                 argument ? argument : "");
    return 2;
}

bool inspect_or_extract(const Options &opt, const std::string &name,
                        OpenFile input = {}, FileIO io = {}) {
    const bool from_stdin = name == "-";
    const auto source = argument_path(name);
    const auto start = std::chrono::steady_clock::now();
#ifdef FG_ARCHIVE
    const auto action = opt.list ? fg_archive::Action::list :
                        opt.test ? fg_archive::Action::test : fg_archive::Action::extract;
    std::error_code ec;
    fs::path destination;
    Staging staging(true);
    if (action == fg_archive::Action::extract) {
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
    if (!opt.quiet && interactive_stderr()) {
        io.progress_label = name.c_str();
        io.next_progress = start + std::chrono::seconds(5);
    }
    if (!from_stdin && !input) input = open_decode_input(source);
    io.input = from_stdin ? stdin : input.get();
    if (!io.input) {
        path_error(source, opt.test ? "cannot open input" : "cannot open archive", stdio_error());
        return false;
    }
    const auto decompress = stream_decoder(io);
    const fg_write_fn discard = [](void *, const void *, size_t) {
        return interrupted ? FG_IO_ERROR : FG_OK;
    };
#ifdef FG_ARCHIVE
    if (action == fg_archive::Action::extract) {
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
    std::string detail;
    fg_status status;
    try {
        status = fg_archive::read(decompress, read_file, &io, action, staging.path, detail,
                                  opt.list ? write_file : discard, &listing);
    } catch (const std::bad_alloc &) {
        status = FG_NO_MEMORY;
    } catch (const std::exception &e) {
        detail = e.what();
        status = FG_IO_ERROR;
    }
    input.reset();
    std::error_code flush_error, publish_error;
    if (opt.list && status == FG_OK && std::fflush(stdout)) flush_error = stdio_error();
    if (interrupted || flush_error) status = FG_IO_ERROR;
    if (staging.owned && status == FG_OK) {
        publish_error = rename_output(staging.path, destination, false);
        if (publish_error) status = FG_IO_ERROR;
        else staging.owned = false;
    }
#else
    auto status = decompress(read_file, discard, &io);
    if (interrupted) status = FG_IO_ERROR;
#endif
    if (status != FG_OK) {
        if (interrupted) path_error(source, "interrupted");
        else if (status == FG_IO_ERROR && io.read_error)
            path_error(source, opt.test ? "cannot read input" : "cannot read archive", io.read_error);
#ifdef FG_ARCHIVE
        else if (status == FG_IO_ERROR && listing.write_error)
            path_error(argument_path("-"), "cannot write archive listing", listing.write_error);
        else if (publish_error) path_error(destination, "cannot publish extraction destination", publish_error);
        else if (flush_error) path_error(argument_path("-"), "cannot flush archive listing", flush_error);
        else if (status == FG_IO_ERROR && staging.owned && !detail.empty())
            path_error(destination, detail.c_str());
        else path_error(source, detail.empty() ? fg_status_string(status) : detail.c_str());
#else
        else path_error(source, fg_status_string(status));
#endif
    } else if (opt.verbose && !opt.quiet) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "%s: %zu compressed bytes verified in %.3f s (%.2f MB/s)\n",
                     name.c_str(), io.input_bytes, seconds,
                     seconds > 0 ? double(io.input_bytes) / seconds / 1e6 : 0);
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

bool process(const Options &opt, const std::string &name, Encoder &encoder, bool &backend_failed,
             const std::set<FileIdentity> &batch_inputs) {
    if (opt.test) return inspect_or_extract(opt, name);
    const bool from_stdin = name == "-";
    const bool to_stdout = opt.stdout_output || opt.output == "-";
    const auto start = std::chrono::steady_clock::now();
    auto source = argument_path(name);
    fs::path target;
    std::error_code error;
    OpenFile input;
    FileIO io;
#ifdef FG_ARCHIVE
    if (opt.extract || opt.list) return inspect_or_extract(opt, name);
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
            return inspect_or_extract(opt, name, std::move(input), io);
    }
    const bool is_archive = opt.archive || (!opt.decode && !from_stdin && fs::is_directory(source, error));
    std::vector<fs::path> archive_inputs;
    if (is_archive) {
        source = fs::absolute(source, error).lexically_normal();
        if (source.filename().empty()) source = source.parent_path();
        if (opt.archive) {
            for (const auto &input : opt.inputs) archive_inputs.push_back(argument_path(input));
        } else archive_inputs.push_back(source);
        for (auto &input : archive_inputs) {
            input = fs::absolute(input, error).lexically_normal();
            if (input.filename().empty()) input = input.parent_path();
            if (error || input.filename().empty() || !fg_archive::safe_ancestors(input.parent_path(), error)) {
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
            for (const auto &input : archive_inputs) {
                const auto absolute_input = fs::weakly_canonical(input, error);
                if (error || fg_archive::contains(absolute_input, absolute_target)) {
                    std::fprintf(stderr, "fulgur: archive output is inside an input path\n");
                    return false;
                }
            }
        }
#endif
    }

    if (!opt.quiet && interactive_stderr()) {
        io.progress_label = name.c_str();
        io.next_progress = start + std::chrono::seconds(5);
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
#ifdef _WIN32
    const auto source_handle = !opt.decode && input
        ? reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(input.get()))) : INVALID_HANDLE_VALUE;
    if (source_handle != INVALID_HANDLE_VALUE && GetFileType(source_handle) == FILE_TYPE_DISK) {
#else
    const int source_handle = !opt.decode && input ? fileno(input.get()) : -1;
    if (source_handle >= 0) {
#endif
        if (const auto inspect_error = initial.query(source_handle)) {
            path_error(source, "cannot inspect input", inspect_error);
            return false;
        }
        regular_input = initial.regular();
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
                return fg_archive::create(archive_inputs, compression, write_file, &io,
                                          archive_input_bytes, detail, archive_codec_failed);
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
    if (status == FG_OK && !interrupted) {
        status = opt.decode ? stream_decoder(io)(read_file, write_file, &io) : compress();
    }
#ifdef FG_CUDA
    const bool cuda_failed = status == FG_GPU_ERROR || status == FG_NO_MEMORY;
    if (cuda_failed && !interrupted && (regular_input || archive_codec_failed) && !to_stdout &&
        opt.backend == FG_BACKEND_AUTO && fg_encoder_backend(encoder.get()) == FG_BACKEND_CUDA) {
        if (!opt.quiet) std::fprintf(stderr, "fulgur: %s: CUDA failed (%s). Retrying on CPU.\n",
                                     name.c_str(), fg_status_string(status));
        if (regular_input && std::fseek(io.input, 0, SEEK_SET)) {
            io.read_error = stdio_error();
            status = FG_IO_ERROR;
        } else if (!rewind_staged_output(io.output)) {
            io.write_error = stdio_error();
            status = FG_IO_ERROR;
        } else if (!interrupted) {
            encoder.reset();
            fg_encoder *cpu = nullptr;
            status = fg_encoder_create_with_backend(&cpu, opt.preset, FG_BACKEND_CPU, -1);
            if (status == FG_OK) {
                encoder.reset(cpu);
                io.input_bytes = io.output_bytes = 0;
                io.read_error.clear();
                io.write_error.clear();
                io.next_progress = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                archive_software_limit = 0;
                detail.clear();
                status = compress();
            }
        }
    }
#endif
    if (status == FG_OK && regular_input && !interrupted) {
        fg_cli::SourceFileInfo current;
        if (const auto inspect_error = current.query(source_handle)) {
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
    if (opt.verbose && !opt.quiet) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const auto input_bytes = is_archive ? archive_input_bytes : uint64_t(io.input_bytes);
        const char *backend = fg_encoder_backend(encoder.get()) == FG_BACKEND_CUDA ? "cuda" : "cpu";
        std::fprintf(stderr, "%s [%s]: %llu%s -> %zu bytes in %.3f s (%.2f MB/s, %.2f%% of input)\n",
                     name.c_str(), backend, static_cast<unsigned long long>(input_bytes),
                     is_archive ? " tar bytes" : " bytes", io.output_bytes, seconds,
                     seconds > 0 ? double(input_bytes) / seconds / 1e6 : 0,
                     input_bytes ? 100.0 * double(io.output_bytes) / double(input_bytes) : 0);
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
    if ((opt.stdout_output || opt.output == "-" || opt.list) && std::signal(SIGPIPE, SIG_IGN) == SIG_ERR) {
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
        else if (a == "--stream-checksum") opt.stream_checksum = true;
#ifdef FG_ARCHIVE
        else if (a == "-a" || a == "--archive") opt.archive = true;
        else if (a == "-x" || a == "--extract") opt.extract = opt.decode = true;
        else if (a == "--list") opt.list = opt.decode = true;
#endif
        else if (a == "-c" || a == "--stdout") opt.stdout_output = true;
        else if (a == "-f" || a == "--force") opt.force = true;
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
    if (opt.inputs.empty()) return usage_error("missing input");
    if (opt.decode && opt.stream_checksum) return usage_error("--stream-checksum requires compression");
    if (opt.device >= 0 && opt.backend == FG_BACKEND_CPU)
        return usage_error("--device requires CUDA");
    if (opt.device >= 0) opt.backend = FG_BACKEND_CUDA;
    if (opt.decode && (opt.backend == FG_BACKEND_CUDA || opt.device >= 0))
        return usage_error("decoding uses the CPU");
    if (opt.archive && opt.decode) return usage_error("--archive requires compression");
    if (opt.archive && opt.inputs.size() > 1 && opt.output.empty() && !opt.stdout_output)
        return usage_error("archiving multiple inputs requires -o PATH or -c");
    if (int(opt.extract) + int(opt.list) + int(opt.test) > 1)
        return usage_error("choose one of --test, --list, or --extract");
    if (opt.test && (opt.stdout_output || !opt.output.empty()))
        return usage_error("--test does not write output");
    if (opt.list && (opt.stdout_output || !opt.output.empty()))
        return usage_error("--list writes to stdout directly. Omit -c and -o");
    if (opt.extract && (opt.stdout_output || opt.output == "-"))
        return usage_error("--extract needs a directory. Use -o DIRECTORY to choose one");
    if (opt.stdout_output && !opt.output.empty() && opt.output != "-")
        return usage_error("-c conflicts with a named output");
    if (!opt.archive && (opt.stdout_output || !opt.output.empty()) && opt.inputs.size() != 1)
        return usage_error("output options require a single input");
    bool reads_stdin = false;
    for (const auto &input : opt.inputs) {
        if (input != "-") continue;
        if (reads_stdin) return usage_error("standard input may be specified only once");
        reads_stdin = true;
        if (opt.archive) return usage_error("--archive requires file or directory paths");
        if (opt.extract && opt.output.empty())
            return usage_error("extracting from standard input requires -o DIRECTORY");
        if (!opt.list && !opt.test && !opt.stdout_output && opt.output.empty())
            return usage_error("standard input requires -c or -o");
    }
#ifdef _WIN32
    if (opt.stdout_output || opt.output == "-") {
        const int fd = _fileno(stdout);
        if (_isatty(fd)) return usage_error("refusing binary output to a terminal");
        if (_setmode(fd, _O_BINARY) == -1) return usage_error("cannot set binary stdout");
    }
    if (opt.stdout_output || opt.output == "-" || opt.list) stdout_pipe = pipe_handle(_fileno(stdout));
    if (reads_stdin) {
        const int fd = _fileno(stdin);
        if (_setmode(fd, _O_BINARY) == -1) return usage_error("cannot set binary stdin");
        stdin_pipe = pipe_handle(fd);
    }
#else
    if (opt.stdout_output || opt.output == "-") {
        if (isatty(STDOUT_FILENO)) return usage_error("refusing binary output to a terminal");
        struct stat info{};
        stdout_pipe = fstat(STDOUT_FILENO, &info) == 0 && S_ISFIFO(info.st_mode);
    }
#endif
    if (install_handlers(opt)) return 1;
    Encoder encoder(nullptr, fg_encoder_destroy);
    std::set<FileIdentity> batch_inputs;
    if (opt.force && opt.inputs.size() > 1 && !opt.archive && !opt.test && !opt.list && !opt.extract) {
        for (const auto &input : opt.inputs) {
            if (interrupted) break;
            if (const auto id = file_identity(argument_path(input))) batch_inputs.insert(*id);
        }
    }
    bool backend_failed = false;
    bool success = true;
    for (const auto &input : opt.inputs) {
        if (interrupted) break;
        if (!process(opt, input, encoder, backend_failed, batch_inputs)) success = false;
        if (opt.archive || backend_failed) break;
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
