// Benchmark-only framing of complete checksummed nvCOMP buffers.
#include <cuda_runtime_api.h>
#include <nvcomp/gdeflate.hpp>
#include <nvcomp/lz4.hpp>
#include <nvcomp/zstd.hpp>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/resource.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t batch_bytes = 8u << 20;
constexpr size_t archive_limit = 1280u << 20;
constexpr std::array<unsigned char, 8> signature{'N', 'V', 'B', 'S', 1, 0, 0, 0};

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct CudaStream {
    cudaStream_t value{};
    CudaStream() { cuda_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~CudaStream() { cudaStreamDestroy(value); }
};

struct Buffers {
    uint8_t *raw = nullptr;
    uint8_t *packed = nullptr;
    uint8_t *host_raw = nullptr;
    uint8_t *host_packed = nullptr;

    void allocate(size_t packed_capacity) {
        cuda_check(cudaMalloc(reinterpret_cast<void **>(&raw), batch_bytes));
        cuda_check(cudaMalloc(reinterpret_cast<void **>(&packed), packed_capacity));
        cuda_check(cudaMallocHost(reinterpret_cast<void **>(&host_raw), batch_bytes));
        cuda_check(cudaMallocHost(reinterpret_cast<void **>(&host_packed), packed_capacity));
    }

    ~Buffers() {
        if (host_packed) cudaFreeHost(host_packed);
        if (host_raw) cudaFreeHost(host_raw);
        if (packed) cudaFree(packed);
        if (raw) cudaFree(raw);
    }
};

std::unique_ptr<nvcomp::nvcompManagerBase> make_manager(std::string_view codec, cudaStream_t stream) {
    constexpr auto policy = nvcomp::ChecksumPolicy::ComputeAndVerify;
    if (codec == "lz4")
        return std::make_unique<nvcomp::LZ4Manager>(64u << 10, nvcompBatchedLZ4CompressDefaultOpts,
            nvcompBatchedLZ4DecompressDefaultOpts, stream, policy);
    if (codec == "zstd")
        return std::make_unique<nvcomp::ZstdManager>(256u << 10, nvcompBatchedZstdCompressDefaultOpts,
            nvcompBatchedZstdDecompressDefaultOpts, stream, policy);
    require(codec == "gdeflate", "Unknown codec");
    auto options = nvcompBatchedGdeflateCompressDefaultOpts;
    options.algorithm = 1;
    return std::make_unique<nvcomp::GdeflateManager>(64u << 10, options,
        nvcompBatchedGdeflateDecompressDefaultOpts, stream, policy);
}

void write(FILE *output, const void *data, size_t size) {
    require(std::fwrite(data, 1, size, output) == size, "Short write");
}

void read(FILE *input, void *data, size_t size) {
    require(std::fread(data, 1, size, input) == size, "Short archive read");
}

std::array<uint8_t, 8> frame_header(size_t raw, size_t packed) {
    std::array<uint8_t, 8> header{};
    for (size_t i = 0; i < 4; ++i) {
        header[i] = uint8_t(raw >> (8 * i));
        header[4 + i] = uint8_t(packed >> (8 * i));
    }
    return header;
}

size_t frame_size(const uint8_t *data) {
    size_t value = 0;
    for (size_t i = 0; i < 4; ++i) value |= size_t(data[i]) << (8 * i);
    return value;
}

struct Slot {
    CudaStream stream;
    Buffers buffers;
    std::unique_ptr<nvcomp::nvcompManagerBase> manager;
    nvcomp::CompressionConfig full;
    std::optional<nvcomp::CompressionConfig> tail;
    size_t tail_bytes = 0;
    size_t raw_bytes = 0;
    size_t packed_capacity = 0;

    explicit Slot(std::string_view codec)
        : manager(make_manager(codec, stream.value)), full(manager->configure_compression(batch_bytes)) {}

    ~Slot() { cudaStreamSynchronize(stream.value); }

    void allocate() {
        if (packed_capacity) return;
        const size_t capacity = full.max_compressed_buffer_size;
        buffers.allocate(capacity);
        packed_capacity = capacity;
    }

    const nvcomp::CompressionConfig &config() const {
        return raw_bytes == batch_bytes ? full : *tail;
    }

    bool submit(FILE *input) {
        allocate();
        raw_bytes = std::fread(buffers.host_raw, 1, batch_bytes, input);
        require(!std::ferror(input), "Input read failed");
        if (!raw_bytes) return false;
        if (raw_bytes != batch_bytes && (!tail || tail_bytes != raw_bytes)) {
            tail = manager->configure_compression(raw_bytes);
            tail_bytes = raw_bytes;
        }
        require(config().max_compressed_buffer_size <= packed_capacity, "Frame exceeds workspace");
        cuda_check(cudaMemcpyAsync(buffers.raw, buffers.host_raw, raw_bytes,
                                   cudaMemcpyHostToDevice, stream.value));
        manager->compress(buffers.raw, buffers.packed, config());
        return true;
    }

    size_t drain(FILE *output, size_t remaining, Clock::time_point start, double &first_payload) {
        const size_t size = manager->get_compressed_output_size(buffers.packed);
        require(*config().get_status() == nvcompSuccess && size && size <= packed_capacity,
                "nvCOMP compression failed");
        const auto header = frame_header(raw_bytes, size);
        require(size + header.size() <= remaining, "Archive exceeds benchmark cap");
        cuda_check(cudaMemcpyAsync(buffers.host_packed, buffers.packed, size,
                                   cudaMemcpyDeviceToHost, stream.value));
        cuda_check(cudaStreamSynchronize(stream.value));
        if (!first_payload) first_payload = elapsed(start);
        write(output, header.data(), header.size());
        write(output, buffers.host_packed, size);
        return header.size() + size;
    }
};

void restore(std::string_view codec, FILE *input) {
    Slot slot(codec);
    slot.allocate();
    std::array<uint8_t, 8> header{};
    read(input, header.data(), header.size());
    require(header == signature, "Expected benchmark archive");
    for (;;) {
        read(input, header.data(), header.size());
        const size_t raw = frame_size(header.data());
        const size_t packed = frame_size(header.data() + 4);
        if (!raw && !packed) break;
        require(raw && raw <= batch_bytes && packed && packed <= slot.packed_capacity,
                "Invalid frame dimensions");
        auto &buf = slot.buffers;
        auto stream = slot.stream.value;
        read(input, buf.host_packed, packed);
        cuda_check(cudaMemcpyAsync(buf.packed, buf.host_packed, packed, cudaMemcpyHostToDevice, stream));
        auto config = slot.manager->configure_decompression(buf.packed, &packed);
        require(config.decomp_data_size == raw, "Unexpected decoded frame length");
        slot.manager->decompress(buf.raw, buf.packed, config);
        cuda_check(cudaMemcpyAsync(buf.host_raw, buf.raw, raw, cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        require(*config.get_status() == nvcompSuccess, "nvCOMP decompression failed");
        write(stdout, buf.host_raw, raw);
    }
    require(std::fgetc(input) == EOF && !std::ferror(input), "Archive has trailing bytes");
    require(std::fflush(stdout) == 0, "Decoded output flush failed");
}

size_t peak_host_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS stats{};
    require(GetProcessMemoryInfo(GetCurrentProcess(), &stats, DWORD(sizeof(stats))), "Reading peak RSS failed");
    return stats.PeakWorkingSetSize;
#else
    struct rusage stats{};
    require(getrusage(RUSAGE_SELF, &stats) == 0, "Reading peak RSS failed");
    return size_t(stats.ru_maxrss) * 1024;
#endif
}

size_t device_used() {
    size_t free = 0, total = 0;
    cuda_check(cudaMemGetInfo(&free, &total));
    return total - free;
}

#ifdef _WIN32
using Char = wchar_t;
FILE *open_input(const Char *path) { return _wfopen(path, L"rb"); }
FILE *open_archive(const Char *path) { return _wfopen(path, L"wb"); }
#else
using Char = char;
FILE *open_input(const Char *path) { return std::fopen(path, "rb"); }
FILE *open_archive(const Char *path) { return std::fopen(path, "wb"); }
#endif
struct FileCloser {
    void operator()(FILE *file) const { std::fclose(file); }
};
using File = std::unique_ptr<FILE, FileCloser>;

void compress(std::string_view mode, std::string_view codec, int argc, Char **argv) {
    const bool sample = mode == "sample";
    require((sample || mode == "time") && argc >= 5, "Expected time/sample CODEC ARCHIVE INPUT...");
    const auto init = Clock::now();
    cuda_check(cudaSetDevice(0));
    const size_t idle = sample ? device_used() : 0;
    Slot slots[]{Slot(codec), Slot(codec)};
    std::printf("%.3f\n", elapsed(init));
    std::fflush(stdout);
    for (int arg = 4; arg < argc; ++arg) {
        File input(open_input(argv[arg]));
        File archive(open_archive(argv[3]));
        require(input && archive, "Unable to open input or archive");
        const auto start = Clock::now();
        double first_payload = 0;
        size_t peak = 0;
        size_t bytes = signature.size();
        write(archive.get(), signature.data(), signature.size());
        bool ready[]{slots[0].submit(input.get()), slots[1].submit(input.get())};
        for (size_t index = 0; ready[index]; index ^= 1) {
            if (sample) peak = std::max(peak, device_used());
            bytes += slots[index].drain(archive.get(), archive_limit - bytes - signature.size(),
                                        start, first_payload);
            ready[index] = slots[index].submit(input.get());
        }
        const auto end = frame_header(0, 0);
        write(archive.get(), end.data(), end.size());
        require(std::fclose(archive.release()) == 0, "Archive close failed");
        const auto wall = elapsed(start);
        std::printf("%.3f %.3f %zu %zu %zu\n", wall, first_payload, bytes + end.size(),
                    sample ? peak_host_bytes() : 0, peak > idle ? peak - idle : 0);
        std::fflush(stdout);
        require(std::getchar() == '\n', "Missing trial acknowledgement");
    }
}

std::string_view option(const Char *arg) {
#ifdef _WIN32
    const std::wstring_view value(arg);
    if (value == L"lz4") return "lz4";
    if (value == L"zstd") return "zstd";
    if (value == L"gdeflate") return "gdeflate";
    if (value == L"time") return "time";
    if (value == L"sample") return "sample";
    if (value == L"decode") return "decode";
    return {};
#else
    return arg;
#endif
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    try {
        require(argc >= 4, "Expected MODE CODEC ARCHIVE [INPUT...]");
        const auto mode = option(argv[1]);
        const auto codec = option(argv[2]);
        if (mode == "decode") {
#ifdef _WIN32
            require(_setmode(_fileno(stdout), _O_BINARY) != -1, "Setting binary output failed");
#endif
            cuda_check(cudaSetDevice(0));
            File input(open_input(argv[3]));
            require(bool(input), "Unable to open archive");
            restore(codec, input.get());
        } else {
            compress(mode, codec, argc, argv);
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
