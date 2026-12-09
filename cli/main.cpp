#include "fulgur.h"
#ifdef FG_ARCHIVE
#include "tar_archive.h"
#endif

#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;
namespace {
volatile std::sig_atomic_t interrupted = 0;
void on_interrupt(int) { interrupted = 1; }

struct Options {
    bool decode = false, stdout_output = false, force = false, verbose = false, quiet = false;
    bool archive = false, extract = false, list = false, test = false;
    int device = -1;
    fg_backend backend = FG_BACKEND_AUTO;
    fg_preset preset = FG_FAST;
    std::string output;
    std::vector<std::string> inputs;
};

struct FileIO {
    FILE *input = nullptr, *output = nullptr;
    size_t input_bytes = 0, output_bytes = 0;
    const char *progress_label = nullptr;
    std::chrono::steady_clock::time_point next_progress;
};

bool interactive_stderr() {
#ifdef _WIN32
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(fileno(stderr)) != 0;
#endif
}

fg_status read_file(void *user, void *dst, size_t capacity, size_t *count) {
    if (interrupted) return FG_IO_ERROR;
    auto &io = *static_cast<FileIO *>(user);
    *count = std::fread(dst, 1, capacity, io.input);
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
    return std::ferror(io.input) ? FG_IO_ERROR : FG_OK;
}

fg_status write_file(void *user, const void *src, size_t size) {
    if (interrupted) return FG_IO_ERROR;
    auto &io = *static_cast<FileIO *>(user);
    const size_t count = std::fwrite(src, 1, size, io.output);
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

FILE *open_file(const fs::path &path, bool write) {
#ifdef _WIN32
    return _wfopen(path.c_str(), write ? L"wbx" : L"rb");
#else
    return std::fopen(path.c_str(), write ? "wbx" : "rb");
#endif
}

bool publish_file(const fs::path &from, const fs::path &to, bool force, std::error_code &error) {
#ifdef _WIN32
    if (MoveFileExW(from.c_str(), to.c_str(), force ? MOVEFILE_REPLACE_EXISTING : 0)) return true;
    error.assign(int(GetLastError()), std::system_category());
#else
    if (force) fs::rename(from, to, error);
    else fs::create_hard_link(from, to, error);
    if (!error) return true;
#endif
    return false;
}

const char help[] =
    "Usage: fulgur [options] <file ... | ->\n"
    "  -d, --decompress  Decode to a file or stdout\n"
#ifdef FG_ARCHIVE
    "  -a, --archive     Archive paths together as tar/PAX with Fulgur compression\n"
    "  -x, --extract     Extract an archive into a new directory selected by -o\n"
    "  -t, --test        Verify an archive without extracting\n"
    "  --list            List archive members and verify the compressed stream\n"
    "                   Passing a directory automatically creates an archive\n"
#endif
    "  -c, --stdout      Write binary output to stdout (one input)\n"
    "  -o PATH           Write to PATH (one input). Use - for stdout\n"
    "  -l fast|balanced|high|max-ratio\n"
    "                   Select compression preset (default: fast)\n"
    "  --backend auto|cpu|cuda\n"
    "                   Choose a compression backend (default: auto)\n"
    "  --device INDEX    Require CUDA on the selected device\n"
    "  -f, --force       Replace an existing output file\n"
    "  -q, --quiet       Suppress verbose reporting\n"
    "  -v, --verbose     Report bytes, ratio, throughput, and elapsed time\n"
    "  --help            Show this help\n"
    "  --version         Show the build version\n";

int usage_error(const char *msg) {
    std::fprintf(stderr, "fulgur: %s. See --help.\n", msg);
    return 2;
}

#ifdef FG_ARCHIVE
bool read_archive(const Options &opt, const std::string &name) {
    const bool from_stdin = name == "-";
    const auto source = argument_path(name);
    const auto start = std::chrono::steady_clock::now();
    const auto action = opt.list ? fg_archive::Action::list :
                        opt.test ? fg_archive::Action::test : fg_archive::Action::extract;
    std::error_code ec;
    fs::path destination, staging;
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
        destination = fs::absolute(destination, ec).lexically_normal();
        if (destination.filename().empty()) destination = destination.parent_path();
        if (ec || !fg_archive::safe_ancestors(destination.parent_path(), ec) ||
            fs::exists(fs::symlink_status(destination, ec))) {
            std::fprintf(stderr, "fulgur: extraction needs a new directory under an existing, link-free parent\n");
            return false;
        }
    }
    FileIO io;
    if (!opt.quiet && interactive_stderr()) {
        io.progress_label = name.c_str();
        io.next_progress = start + std::chrono::seconds(5);
    }
    io.input = from_stdin ? stdin : open_file(source, false);
    if (!io.input) {
        std::fprintf(stderr, "fulgur: %s: cannot open archive\n", name.c_str());
        return false;
    }
    if (action == fg_archive::Action::extract) {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        staging = destination.parent_path() / (".fulgur-extract-" + std::to_string(nonce) + ".tmp");
        if (!fg_archive::create_staging(staging, ec)) {
            if (!from_stdin) std::fclose(io.input);
            std::fprintf(stderr, "fulgur: cannot create extraction staging directory\n");
            return false;
        }
    }
    std::string detail;
    fg_status status;
    try {
        status = fg_archive::read(read_file, &io, action, staging, detail);
    } catch (const std::exception &e) {
        detail = e.what();
        status = FG_IO_ERROR;
    }
    if (!from_stdin) std::fclose(io.input);
    if (interrupted || (opt.list && std::fflush(stdout))) status = FG_IO_ERROR;
    if (!staging.empty()) {
        if (status == FG_OK && !fg_archive::publish_staging(staging, destination, ec)) status = FG_IO_ERROR;
        if (status != FG_OK) {
            if (detail.empty() && ec) detail = ec.message();
            fs::remove_all(staging, ec);
        }
    }
    if (status != FG_OK)
        std::fprintf(stderr, "fulgur: %s: %s\n", name.c_str(),
                     detail.empty() ? fg_status_string(status) : detail.c_str());
    else if (opt.verbose && !opt.quiet) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "%s: %zu archive bytes verified in %.3f s (%.2f MB/s)\n",
                     name.c_str(), io.input_bytes, seconds,
                     seconds > 0 ? double(io.input_bytes) / seconds / 1e6 : 0);
    }
    return status == FG_OK;
}
#endif

bool process(const Options &opt, const std::string &name, fg_encoder *encoder) {
    const bool from_stdin = name == "-";
    const bool to_stdout = opt.stdout_output || opt.output == "-";
    const auto start = std::chrono::steady_clock::now();
    auto source = argument_path(name);
    fs::path target;
    std::error_code error;
#ifdef FG_ARCHIVE
    if (opt.extract || opt.list || opt.test ||
        (opt.decode && !from_stdin && !to_stdout && fg_archive::has_signature(source)))
        return read_archive(opt, name);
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
    if (!to_stdout) {
        if (!opt.output.empty()) target = argument_path(opt.output);
        else if (!opt.decode) { target = source; target += is_archive ? ".tar.fg" : ".fg"; }
        else if (source.extension() == ".fg") { target = source; target.replace_extension(); }
        else {
            std::fprintf(stderr, "fulgur: %s: specify an output path with -o\n", name.c_str());
            return false;
        }
        if ((!from_stdin && fs::equivalent(source, target, error)) ||
            (!opt.force && fs::exists(target, error))) {
            std::fprintf(stderr, "fulgur: %s: destination exists or is the input\n", name.c_str());
            return false;
        }
#ifdef FG_ARCHIVE
        if (is_archive) {
            const auto absolute_target = fs::weakly_canonical(target, error);
            if (error) return false;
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

    FileIO io;
    if (!opt.quiet && interactive_stderr()) {
        io.progress_label = name.c_str();
        io.next_progress = start + std::chrono::seconds(5);
    }
    if (!is_archive) io.input = from_stdin ? stdin : open_file(source, false);
    if (!is_archive && !io.input) {
        std::fprintf(stderr, "fulgur: %s: cannot open input\n", name.c_str());
        return false;
    }
    fs::path temp;
    if (to_stdout) {
        io.output = stdout;
    } else {
        const auto nonce = start.time_since_epoch().count();
        temp = target.parent_path() / (".fulgur-" + std::to_string(nonce) + ".tmp");
        io.output = open_file(temp, true);
    }
    if (!io.output) {
        if (io.input && !from_stdin) std::fclose(io.input);
        std::fprintf(stderr, "fulgur: %s: cannot open destination\n", name.c_str());
        return false;
    }

    std::error_code input_status_error;
    const bool regular_input = opt.preset == FG_HIGH && !from_stdin &&
                               fs::is_regular_file(source, input_status_error);
    auto compress = regular_input ? fg_compress_stream_pipelined : fg_compress_stream;
    std::string detail;
    fg_status status;
    uint64_t archive_input_bytes = 0;
#ifdef FG_ARCHIVE
    if (is_archive) {
        try {
            status = fg_archive::create(encoder, archive_inputs, write_file, &io, opt.preset == FG_HIGH,
                                        archive_input_bytes, detail);
        } catch (const std::exception &e) {
            detail = e.what();
            status = FG_IO_ERROR;
        }
    } else
#endif
        status = opt.decode ? fg_decompress_stream(read_file, write_file, &io)
                            : compress(encoder, read_file, write_file, &io);
    if (io.input && !from_stdin) std::fclose(io.input);
    const int flush = to_stdout ? std::fflush(io.output) : std::fclose(io.output);
    if (flush || interrupted) status = FG_IO_ERROR;
    if (status == FG_OK && !to_stdout && !publish_file(temp, target, opt.force, error))
        status = FG_IO_ERROR;
    if (!to_stdout) {
        std::error_code ignored;
        fs::remove(temp, ignored);
    }
    if (status != FG_OK) {
        std::fprintf(stderr, "fulgur: %s: %s%s%s\n", name.c_str(), fg_status_string(status),
                     error || !detail.empty() ? ": " : "",
                     detail.empty() ? (error ? error.message().c_str() : "") : detail.c_str());
        return false;
    }
    if (opt.verbose && !opt.quiet) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const auto input_bytes = is_archive ? archive_input_bytes : uint64_t(io.input_bytes);
        const char *backend = fg_encoder_backend(encoder) == FG_BACKEND_CUDA ? "cuda" : "cpu";
        std::fprintf(stderr, "%s [%s]: %llu%s -> %zu bytes in %.3f s (%.2f MB/s, %.2f%% of input)\n",
                     name.c_str(), backend, static_cast<unsigned long long>(input_bytes),
                     is_archive ? " tar bytes" : " bytes", io.output_bytes, seconds,
                     seconds > 0 ? double(input_bytes) / seconds / 1e6 : 0,
                     input_bytes ? 100.0 * double(io.output_bytes) / double(input_bytes) : 0);
    }
    return true;
}

int run(const std::vector<std::string> &args) {
    Options opt;
    bool positional = false;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (positional) { opt.inputs.push_back(args[i]); continue; }
        if (a == "--") { positional = true; continue; }
        if (a == "--help" || a == "-h") { std::fputs(help, stdout); return 0; }
        if (a == "--version") { std::puts("fulgur " FULGUR_VERSION_STRING); return 0; }
        if (a == "-d" || a == "--decompress") opt.decode = true;
#ifdef FG_ARCHIVE
        else if (a == "-a" || a == "--archive") opt.archive = true;
        else if (a == "-x" || a == "--extract") opt.extract = opt.decode = true;
        else if (a == "-t" || a == "--test") opt.test = opt.decode = true;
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
        } else if (a != "-" && !a.empty() && a[0] == '-') return usage_error("unknown option");
        else opt.inputs.push_back(args[i]);
    }
    if (opt.inputs.empty()) return usage_error("missing input");
    if (opt.device >= 0 && opt.backend == FG_BACKEND_CPU)
        return usage_error("--device requires CUDA");
    if (opt.device >= 0) opt.backend = FG_BACKEND_CUDA;
    if (opt.decode && (opt.backend == FG_BACKEND_CUDA || opt.device >= 0))
        return usage_error("decoding uses the CPU");
    if (opt.archive && (opt.decode || (opt.inputs.size() > 1 && opt.output.empty() && !opt.stdout_output)))
        return usage_error("multi-input archiving needs an explicit output");
    if (int(opt.extract) + int(opt.list) + int(opt.test) > 1)
        return usage_error("choose one archive operation");
    if ((opt.extract || opt.list || opt.test) && (opt.stdout_output || opt.output == "-" ||
        ((opt.list || opt.test) && !opt.output.empty())))
        return usage_error("archive inspection or extraction cannot write a raw stream");
    if (opt.stdout_output && !opt.output.empty() && opt.output != "-")
        return usage_error("-c conflicts with a named output");
    if (!opt.archive && (opt.stdout_output || !opt.output.empty()) && opt.inputs.size() != 1)
        return usage_error("output options require a single input");
    for (const auto &input : opt.inputs)
        if (input == "-" && (opt.archive ||
            (!opt.list && !opt.test && !opt.stdout_output && opt.output.empty())))
            return usage_error("standard input requires -c or -o");
#ifdef _WIN32
    if (opt.stdout_output || opt.output == "-") {
        if (_isatty(_fileno(stdout))) return usage_error("refusing binary output to a terminal");
        if (_setmode(_fileno(stdout), _O_BINARY) == -1) return usage_error("cannot set binary stdout");
    }
    for (const auto &input : opt.inputs)
        if (input == "-" && _setmode(_fileno(stdin), _O_BINARY) == -1)
            return usage_error("cannot set binary stdin");
#else
    if ((opt.stdout_output || opt.output == "-") && isatty(fileno(stdout)))
        return usage_error("refusing binary output to a terminal");
#endif
    std::signal(SIGINT, on_interrupt);
#ifdef _WIN32
    std::signal(SIGBREAK, on_interrupt);
#endif
    fg_encoder *raw = nullptr;
    if (!opt.decode) {
#if defined(__linux__) && defined(FG_CUDA)
        // Two CUDA work queues reduce startup and encoding time for High.
        if (opt.preset == FG_HIGH && opt.backend != FG_BACKEND_CPU)
            setenv("CUDA_DEVICE_MAX_CONNECTIONS", "2", 0);
#endif
        const auto status = fg_encoder_create_with_backend(&raw, opt.preset, opt.backend, opt.device);
        if (status != FG_OK) {
            std::fprintf(stderr, "fulgur: %s\n", fg_status_string(status));
            return 1;
        }
        if (opt.backend == FG_BACKEND_AUTO && !opt.quiet && interactive_stderr() &&
            fg_encoder_backend(raw) == FG_BACKEND_CPU)
            std::fputs("fulgur: using the software encoder\n", stderr);
    }
    std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)> encoder(raw, fg_encoder_destroy);
    bool success = true;
    for (const auto &input : opt.inputs) {
        if (interrupted) break;
        if (!process(opt, input, encoder.get())) success = false;
        if (opt.archive) break;
    }
    return interrupted ? 130 : success ? 0 : 1;
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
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
int main(int argc, char **argv) { return run({argv, argv + argc}); }
#endif
