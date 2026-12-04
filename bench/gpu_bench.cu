#include "internal.h"
#include <cuda_runtime.h>
#ifdef FG_NVCOMP
#include <nvcomp/lz4.hpp>
#include <nvcomp/zstd.hpp>
#endif
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <memory>
#include <vector>

using Bytes = std::vector<fg::byte>;
using Clock = std::chrono::steady_clock;

static void check(const char *message, bool ok) {
    if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}
static void cuda_check(cudaError_t err) { check(cudaGetErrorString(err), err == cudaSuccess); }
static void fg_check(fg_status status) { check(fg_status_string(status), status == FG_OK); }
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static size_t peak_working_set() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        return counters.PeakWorkingSetSize;
#endif
    return 0;
}

static void test_fulgur(const char *name, const Bytes &input, fg_preset preset) {
    auto start = Clock::now();
    fg_encoder *ctx;
    fg_check(fg_encoder_create(&ctx, preset, 0));
    const double init_ms = elapsed(start);
    const std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)> encoder(ctx, fg_encoder_destroy);
    Bytes compressed(fg_compress_bound(input.size())), restored(input.size());
    size_t size = 0, decoded = 0;
    for (int iteration = 0; iteration <= 5; ++iteration) {
        fg::gpu_metrics metrics;
        const bool instrumented = iteration == 5;
        if (instrumented) fg_check(fg::gpu_measure(ctx, &metrics));
        start = Clock::now();
        fg_check(fg_compress(ctx, input.data(), input.size(), compressed.data(), compressed.size(), &size));
        const double encode_ms = elapsed(start);
        start = Clock::now();
        fg_check(fg_decompress(compressed.data(), size, restored.data(), restored.size(), &decoded));
        const double decode_ms = elapsed(start);
        check("Fulgur round trip failed", decoded == input.size() && restored == input);
        if (instrumented) fg_check(fg::gpu_measure(ctx, nullptr));
        const char *codec = preset == FG_FAST ? "fulgur-fast" :
                            preset == FG_BALANCED ? "fulgur-balanced" : "fulgur-high";
        std::printf("%s,%s,%d,%zu,%zu,%.6f,%.6f,%.6f,%.6f,%.6f,%zu,%zu,%zu\n",
                    name, codec, iteration,
                    input.size(), size, init_ms, encode_ms, decode_ms, metrics.encode_ms,
                    metrics.compact_ms, metrics.device_bytes, metrics.pinned_bytes, peak_working_set());
    }
}

#ifdef FG_NVCOMP
struct DeviceBuffer {
    fg::byte *data = nullptr;
    explicit DeviceBuffer(size_t size) { cuda_check(cudaMalloc(&data, size)); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

template<typename Manager, typename Compress, typename Decompress>
void test_nvcomp(const char *name, const Bytes &input, const char *codec,
                 Compress compress_options, Decompress decompress_options) {
    const auto begin = Clock::now();
    cudaStream_t stream;
    cudaEvent_t encode_begin, encode_end;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cuda_check(cudaEventCreate(&encode_begin));
    cuda_check(cudaEventCreate(&encode_end));
    {
        Manager manager(65536, compress_options, decompress_options, stream,
                        nvcomp::ChecksumPolicy::ComputeAndVerify);
        const auto config = manager.configure_compression(input.size());
        DeviceBuffer source(input.size()), output(config.max_compressed_buffer_size), decoded(input.size());
        Bytes packed(config.max_compressed_buffer_size), restored(input.size());
        const double init_ms = elapsed(begin);
        for (int iteration = 0; iteration <= 5; ++iteration) {
            auto start = Clock::now();
            cuda_check(cudaMemcpyAsync(source.data, input.data(), input.size(), cudaMemcpyHostToDevice, stream));
            if (iteration == 5) cuda_check(cudaEventRecord(encode_begin, stream));
            manager.compress(source.data, output.data, config);
            if (iteration == 5) cuda_check(cudaEventRecord(encode_end, stream));
            cuda_check(cudaStreamSynchronize(stream));
            check("nvCOMP encode failed", *config.get_status() == nvcompSuccess);
            const size_t size = manager.get_compressed_output_size(output.data);
            cuda_check(cudaMemcpyAsync(packed.data(), output.data, size, cudaMemcpyDeviceToHost, stream));
            cuda_check(cudaStreamSynchronize(stream));
            const double encode_ms = elapsed(start);
            float device_ms = 0;
            if (iteration == 5) cuda_check(cudaEventElapsedTime(&device_ms, encode_begin, encode_end));
            start = Clock::now();
            cuda_check(cudaMemcpyAsync(output.data, packed.data(), size, cudaMemcpyHostToDevice, stream));
            const auto decompress = manager.configure_decompression(output.data);
            manager.decompress(decoded.data, output.data, decompress);
            cuda_check(cudaMemcpyAsync(restored.data(), decoded.data, input.size(), cudaMemcpyDeviceToHost, stream));
            cuda_check(cudaStreamSynchronize(stream));
            const double decode_ms = elapsed(start);
            check("nvCOMP round trip failed", *decompress.get_status() == nvcompSuccess && restored == input);
            std::printf("%s,%s,%d,%zu,%zu,%.6f,%.6f,%.6f,%.6f,0,0,0,%zu\n",
                        name, codec, iteration, input.size(), size, init_ms, encode_ms, decode_ms,
                        device_ms, peak_working_set());
        }
    }
    cuda_check(cudaEventDestroy(encode_begin));
    cuda_check(cudaEventDestroy(encode_end));
    cuda_check(cudaStreamDestroy(stream));
}
#endif

int main(int argc, char **argv) {
    check("usage: fg_bench FILE [FILE ...]", argc > 1);
    std::puts("file,codec,iteration,bytes,packed,init_ms,host_encode_ms,host_decode_ms,"
              "device_encode_ms,device_compact_ms,device_allocated,pinned_allocated,process_peak_working_set");
    for (int i = 1; i < argc; ++i) {
        const std::filesystem::path path(argv[i]);
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto size = file.tellg();
        check("cannot read input or file is empty", file && size > 0);
        Bytes input(static_cast<size_t>(size));
        file.seekg(0);
        check("failed to read input", bool(file.read(reinterpret_cast<char *>(input.data()), size)));
        const auto name = path.filename().string();
        test_fulgur(name.c_str(), input, FG_FAST);
        test_fulgur(name.c_str(), input, FG_BALANCED);
        test_fulgur(name.c_str(), input, FG_HIGH);
#ifdef FG_NVCOMP
        test_nvcomp<nvcomp::LZ4Manager>(name.c_str(), input, "nvcomp-lz4",
            nvcompBatchedLZ4CompressDefaultOpts, nvcompBatchedLZ4DecompressDefaultOpts);
        test_nvcomp<nvcomp::ZstdManager>(name.c_str(), input, "nvcomp-zstd",
            nvcompBatchedZstdCompressDefaultOpts, nvcompBatchedZstdDecompressDefaultOpts);
#endif
        if (i == 1) {
            cudaDeviceProp prop{};
            int runtime = 0;
            cuda_check(cudaGetDeviceProperties(&prop, 0));
            cuda_check(cudaRuntimeGetVersion(&runtime));
            std::fprintf(stderr, "%s, SM %d.%d, %d SMs, %zu VRAM bytes, %d L2 bytes, %d-bit bus, CUDA runtime %d\n",
                         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                         prop.totalGlobalMem, prop.l2CacheSize, prop.memoryBusWidth, runtime);
        }
    }
}
