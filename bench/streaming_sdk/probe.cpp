#include "fulgur.h"
#include <cuda_runtime_api.h>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

#include <chrono>
#include <cstdio>
#include <memory>
#include <string_view>

using Clock = std::chrono::steady_clock;
struct Stream {
    FILE *input;
    FILE *archive;
    Clock::time_point start;
    double first_payload_ms = 0;
    size_t bytes = 0;
    unsigned header_callbacks = 2; // Integrity envelope and inner stream header.
    size_t device_used = 0;
    bool sample = false;
};

static fg_status read_input(void *user, void *dst, size_t capacity, size_t *bytes) {
    auto &stream = *static_cast<Stream *>(user);
    *bytes = std::fread(dst, 1, capacity, stream.input);
    return std::ferror(stream.input) ? FG_IO_ERROR : FG_OK;
}

static fg_status write_archive(void *user, const void *data, size_t bytes) {
    auto &stream = *static_cast<Stream *>(user);
    const bool payload = stream.header_callbacks == 0;
    if (!payload) --stream.header_callbacks;
    if (payload && !stream.first_payload_ms)
        stream.first_payload_ms = std::chrono::duration<double, std::milli>(Clock::now() - stream.start).count();
    if (stream.sample && payload) {
        size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess) return FG_IO_ERROR;
        if (total - free > stream.device_used) stream.device_used = total - free;
    }
    constexpr size_t limit = 1280u * 1024u * 1024u;
    if (bytes > limit - stream.bytes) return FG_NO_MEMORY;
    stream.bytes += bytes;
    return std::fwrite(data, 1, bytes, stream.archive) == bytes ? FG_OK : FG_IO_ERROR;
}

static bool peak_host_bytes(size_t &bytes) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS stats{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &stats, DWORD(sizeof(stats)))) return false;
    bytes = stats.PeakWorkingSetSize;
#else
    struct rusage stats{};
    if (getrusage(RUSAGE_SELF, &stats)) return false;
    bytes = size_t(stats.ru_maxrss) * 1024;
#endif
    return true;
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
    const bool sample = argc > 1 && std::wstring_view(argv[1]) == L"sample";
    const auto open_input = [](const wchar_t *path) { return _wfopen(path, L"rb"); };
    const auto open_archive = [](const wchar_t *path) { return _wfopen(path, L"wb"); };
#else
int main(int argc, char **argv) {
    const bool sample = argc > 1 && std::string_view(argv[1]) == "sample";
    const auto open_input = [](const char *path) { return std::fopen(path, "rb"); };
    const auto open_archive = [](const char *path) { return std::fopen(path, "wb"); };
#endif
    if (argc < 4) return 2;
    const auto start = Clock::now();
    fg_encoder *raw = nullptr;
    if (fg_encoder_create(&raw, FG_HIGH, FG_BACKEND_CUDA, 0) != FG_OK) return 1;
    const std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)> encoder(raw, fg_encoder_destroy);
    std::printf("%.3f\n", std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    std::fflush(stdout);
    const auto close_file = [](FILE *file) { std::fclose(file); };
    for (int arg = 3; arg < argc; ++arg) {
        const std::unique_ptr<FILE, decltype(close_file)> input(open_input(argv[arg]), close_file);
        std::unique_ptr<FILE, decltype(close_file)> archive(open_archive(argv[2]), close_file);
        if (!input || !archive) return 1;
        Stream stream{input.get(), archive.get(), Clock::now()};
        size_t free = 0, total = 0;
        if (sample && cudaMemGetInfo(&free, &total) != cudaSuccess) return 1;
        stream.sample = sample;
        const auto status = fg_compress_stream(encoder.get(), read_input, write_archive, &stream,
                                               FG_STREAM_CHECKED | FG_STREAM_PIPELINED);
        if (std::fclose(archive.release()) || status != FG_OK) return 1;
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - stream.start).count();
        size_t host_bytes = 0;
        if (sample && !peak_host_bytes(host_bytes)) return 1;
        const size_t idle_used = total - free;
        const size_t delta = stream.device_used > idle_used ? stream.device_used - idle_used : 0;
        std::printf("%.3f %.3f %zu %zu %zu\n", elapsed, stream.first_payload_ms,
                    stream.bytes, host_bytes, delta);
        std::fflush(stdout);
        if (std::getchar() != '\n') return 1;
    }
    return 0;
}
