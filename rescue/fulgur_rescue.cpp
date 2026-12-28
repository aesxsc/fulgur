// Build with c++ -std=c++20 -O2 -pthread fulgur_rescue.cpp -o fulgur-rescue
#include "decoder.h"
#include <cstdio>
#include <cstring>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#endif

namespace {
struct IO {
    FILE *in, *out;
    unsigned char prefix[8]{};
    size_t pending = 0;
};

fg_status read_bytes(void *opaque, void *dst, size_t capacity, size_t *got) {
    auto &io = *static_cast<IO *>(opaque);
    if (io.pending) {
        *got = std::min(capacity, io.pending);
        std::memcpy(dst, io.prefix + sizeof io.prefix - io.pending, *got);
        io.pending -= *got;
        return FG_OK;
    }
    *got = std::fread(dst, 1, capacity, io.in);
    return std::ferror(io.in) ? FG_IO_ERROR : FG_OK;
}

fg_status write_bytes(void *opaque, const void *data, size_t size) {
    FILE *out = static_cast<IO *>(opaque)->out;
    return !out || std::fwrite(data, 1, size, out) == size ? FG_OK : FG_IO_ERROR;
}

fg_status inspect(IO &io) {
    fg_frame_info outer{}, inner{};
    outer.struct_size = inner.struct_size = sizeof outer;
    auto status = fg_inspect_stream(read_bytes, &io, &outer, &inner);
    if (status != FG_OK) return status;
    const bool tar = outer.format == FG_FORMAT_FGAR;
    const auto &frame = tar ? inner : outer;
    std::printf("magic=%s version=%u streaming=yes checked=%s archive=%s decoded_size=",
                frame.format == FG_FORMAT_FULG ? "FULG" : "FBW", unsigned(frame.version),
                frame.flags & FG_FRAME_CHECKED ? "FGIC3" : "no", tar ? "FGAR1/tar" : "no");
    if (frame.flags & FG_FRAME_SIZE_KNOWN)
        std::printf("%llu\n", static_cast<unsigned long long>(frame.decoded_size));
    else std::puts("unknown");
    return std::fflush(stdout) || std::ferror(stdout) ? FG_IO_ERROR : FG_OK;
}

fg_status recover(IO &io) {
    size_t got;
    auto status = fg::fill(read_bytes, &io, io.prefix, sizeof io.prefix, got);
    if (status != FG_OK) return status;
    if (got != sizeof io.prefix) return FG_BAD_DATA;
    const bool tar = !std::memcmp(io.prefix, "FGAR", 4);
    if (!tar) io.pending = got;
    else if (fg::get32(io.prefix + 4) != 1) return FG_UNSUPPORTED;
    status = fg_decompress_stream(read_bytes, write_bytes, &io, 0);
    if (io.out && (std::fflush(io.out) || std::ferror(io.out))) return FG_IO_ERROR;
    if (status == FG_OK && tar)
        std::fputs("FGAR payload is a standard .tar stream. Inspect with tar -tf FILE.tar before using tar -xf FILE.tar\n", stderr);
    return status;
}
}

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fputs("Usage: fulgur-rescue INPUT OUTPUT | --info INPUT | --test INPUT\n"
                   "Use - for standard input or output. Output files must be new.\n", stderr);
        return 2;
    }
    const bool info = !std::strcmp(argv[1], "--info");
    const bool test = !std::strcmp(argv[1], "--test");
    const char *input = argv[info || test ? 2 : 1];
    const char *output = info || test ? nullptr : argv[2];
    IO io{!std::strcmp(input, "-") ? stdin : std::fopen(input, "rb"), nullptr};
    if (!io.in) {
        std::perror(input);
        return 1;
    }
#ifdef _WIN32
    if ((io.in == stdin && _setmode(_fileno(stdin), _O_BINARY) == -1) ||
        (output && !std::strcmp(output, "-") && _setmode(_fileno(stdout), _O_BINARY) == -1)) {
        std::perror("binary mode");
        return 1;
    }
#endif
    if (output) {
        if (!std::strcmp(output, "-")) {
            io.out = stdout;
        } else {
#ifdef _WIN32
            int fd = _open(output, _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
            if (fd >= 0) {
                io.out = _fdopen(fd, "wb");
                if (!io.out) {
                    _close(fd);
                    std::remove(output);
                }
            }
#else
            io.out = std::fopen(output, "wbx");
#endif
        }
        if (!io.out) {
            std::perror(output);
            if (io.in != stdin) std::fclose(io.in);
            return 1;
        }
    }
    auto status = info ? inspect(io) : recover(io);
    if (io.in != stdin && std::fclose(io.in)) status = FG_IO_ERROR;
    if (io.out && io.out != stdout) {
        if (std::fclose(io.out)) status = FG_IO_ERROR;
        if (status != FG_OK && std::remove(output)) std::perror("Cannot remove partial output");
    }
    if (status == FG_OK) return 0;
    std::fprintf(stderr, "fulgur-rescue: %s%s\n", fg_status_string(status),
                 status == FG_BAD_DATA ? " (framing, payload or checksum failure)" : "");
    return 1;
}
