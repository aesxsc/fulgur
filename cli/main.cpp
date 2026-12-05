#include "fulgur.h"

#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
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
    int device = -1;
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
            std::fprintf(stderr, "%s: %zu MiB read, %zu MiB written\n",
                         io.progress_label, io.input_bytes >> 20, io.output_bytes >> 20);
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
    return count == size ? FG_OK : FG_IO_ERROR;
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
    "  -c, --stdout      Write binary output to stdout (one input)\n"
    "  -o PATH           Write to PATH (one input). Use - for stdout\n"
    "  -l fast|balanced|high|max-ratio\n"
    "                   Select GPU preset (max-ratio requires an optional build)\n"
    "  --device INDEX    Select CUDA device (default: 0)\n"
    "  -f, --force       Replace an existing output file\n"
    "  -q, --quiet       Suppress verbose reporting\n"
    "  -v, --verbose     Report bytes and elapsed time per file\n"
    "  --help            Show this help\n"
    "  --version         Show the build version\n";

int usage_error(const char *msg) {
    std::fprintf(stderr, "fulgur: %s. See --help.\n", msg);
    return 2;
}

bool process(const Options &opt, const std::string &name, fg_encoder *encoder) {
    const bool from_stdin = name == "-";
    const bool to_stdout = opt.stdout_output || opt.output == "-";
    const auto start = std::chrono::steady_clock::now();
    const auto source = fs::u8path(name);
    fs::path target;
    std::error_code error;
    if (!to_stdout) {
        if (!opt.output.empty()) target = fs::u8path(opt.output);
        else if (!opt.decode) { target = source; target += ".fg"; }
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
    }

    FileIO io;
    if (!opt.quiet && interactive_stderr()) {
        io.progress_label = name.c_str();
        io.next_progress = start + std::chrono::seconds(5);
    }
    io.input = from_stdin ? stdin : open_file(source, false);
    if (!io.input) {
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
        if (!from_stdin) std::fclose(io.input);
        std::fprintf(stderr, "fulgur: %s: cannot open destination\n", name.c_str());
        return false;
    }

    auto status = opt.decode ? fg_decompress_stream(read_file, write_file, &io)
                             : fg_compress_stream(encoder, read_file, write_file, &io);
    if (!from_stdin) std::fclose(io.input);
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
                     error ? ": " : "", error ? error.message().c_str() : "");
        return false;
    }
    if (opt.verbose && !opt.quiet) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "%s: %zu -> %zu bytes in %.3f s\n",
                     name.c_str(), io.input_bytes, io.output_bytes, seconds);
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
        if (a == "--version") { std::puts("fulgur 0.1.0"); return 0; }
        if (a == "-d" || a == "--decompress") opt.decode = true;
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
    if (opt.stdout_output && !opt.output.empty() && opt.output != "-")
        return usage_error("-c conflicts with a named output");
    if ((opt.stdout_output || !opt.output.empty()) && opt.inputs.size() != 1)
        return usage_error("output options require a single input");
    for (const auto &input : opt.inputs)
        if (input == "-" && !opt.stdout_output && opt.output.empty())
            return usage_error("standard input requires -c or -o");
#ifdef _WIN32
    if (opt.stdout_output || opt.output == "-") {
        if (_isatty(_fileno(stdout))) return usage_error("refusing binary output to a terminal");
        if (_setmode(_fileno(stdout), _O_BINARY) == -1) return usage_error("cannot set binary stdout");
    }
    for (const auto &input : opt.inputs)
        if (input == "-" && _setmode(_fileno(stdin), _O_BINARY) == -1)
            return usage_error("cannot set binary stdin");
#endif
    std::signal(SIGINT, on_interrupt);
    fg_encoder *raw = nullptr;
    if (!opt.decode) {
        const auto status = fg_encoder_create(&raw, opt.preset, opt.device);
        if (status != FG_OK) {
            std::fprintf(stderr, "fulgur: %s\n", fg_status_string(status));
            return 1;
        }
    }
    std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)> encoder(raw, fg_encoder_destroy);
    bool success = true;
    for (const auto &input : opt.inputs) {
        if (interrupted) break;
        if (!process(opt, input, encoder.get())) success = false;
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
