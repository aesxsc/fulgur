#include "internal.h"
#include <cuda_runtime.h>
#ifdef FG_CUDA_DEVICE_API
#include "fulgur_cuda.h"
#endif
#ifdef FG_NVCOMP
#include <nvcomp/ans.hpp>
#include <nvcomp/bitcomp.hpp>
#include <nvcomp/gdeflate.hpp>
#include <nvcomp/lz4.hpp>
#include <nvcomp/snappy.hpp>
#include <nvcomp/zstd.hpp>
#endif
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <sys/resource.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

using Bytes = std::vector<fg::byte>;
using Clock = std::chrono::steady_clock;

bool probe_literal_models(const char *name, const Bytes &input);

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
#elif defined(__linux__)
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        return size_t(usage.ru_maxrss) * 1024;
#endif
    return 0;
}

static size_t free_device_memory() {
    size_t free = 0, total = 0;
    cuda_check(cudaMemGetInfo(&free, &total));
    return free;
}

struct DeviceMemorySamples {
    size_t initial_free, lowest_free;
    bool enabled;

    explicit DeviceMemorySamples(bool measure)
        : initial_free(measure ? free_device_memory() : 0), lowest_free(initial_free),
          enabled(measure) {}

    void sample() {
        if (enabled) lowest_free = std::min(lowest_free, free_device_memory());
    }

    void report(const char *codec) const {
        if (enabled) std::fprintf(stderr, "%s sampled_device_delta_bytes=%zu\n",
                                 codec, initial_free - lowest_free);
    }
};

static void test_fulgur(const char *name, const Bytes &input, const char *codec,
                        fg_preset preset, bool measure_memory, [[maybe_unused]] bool sdk_decode) {
    DeviceMemorySamples memory(measure_memory);
    const auto begin = Clock::now();
    auto start = begin;
    fg_encoder *ctx;
    fg_check(fg_encoder_create(&ctx, preset, 0));
    const std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)> encoder(ctx, fg_encoder_destroy);
#ifdef FG_CUDA_DEVICE_API
    fg_cuda_decoder *decoder = nullptr;
    if (sdk_decode) fg_check(fg_cuda_decoder_create(&decoder));
    const std::unique_ptr<fg_cuda_decoder, decltype(&fg_cuda_decoder_destroy)>
        decoder_owner(decoder, fg_cuda_decoder_destroy);
#endif
    const double init_ms = elapsed(start);
    Bytes compressed(fg_compress_bound(input.size())), restored(input.size());
    size_t size = 0, decoded = 0;
    double first_archive_ms = 0;
    for (int iteration = 0; iteration <= 5; ++iteration) {
        fg::gpu_metrics metrics;
        const bool instrumented = iteration == 5;
        if (instrumented) fg_check(fg::gpu_measure(ctx, nullptr));
        start = Clock::now();
        fg_check(fg_compress(ctx, input.data(), input.size(), compressed.data(), compressed.size(), &size));
        const double encode_ms = elapsed(start);
        if (iteration == 0) first_archive_ms = elapsed(begin);
        memory.sample();
        std::fill(restored.begin(), restored.end(), fg::byte{0xa5});
        fg_backend backend = FG_BACKEND_CPU;
        start = Clock::now();
#ifdef FG_CUDA_DEVICE_API
        if (sdk_decode) {
            fg_check(fg_cuda_decompress_host(decoder, compressed.data(), size, restored.data(),
                                             restored.size(), &decoded, &backend));
        } else
#endif
        {
            fg_check(fg_decompress(compressed.data(), size, restored.data(), restored.size(), &decoded));
        }
        const double decode_ms = elapsed(start);
        check("Fulgur round trip failed", decoded == input.size() && restored == input &&
              (backend == FG_BACKEND_CPU || backend == FG_BACKEND_CUDA));
        if (instrumented) {
            fg_check(fg::gpu_measure(ctx, &metrics));
            if (preset != FG_MAX_RATIO && !input.empty())
                check("incomplete CUDA batch profile", metrics.batches == 1 + (input.size() - 1) / fg::batch);
        }
        std::printf("%s,%s,%d,%zu,%zu,%.6f,%.6f,%.6f,%.6f,%.6f,%zu,%zu,%zu,"
                    "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%zu,%zu,%s\n",
                    name, codec, iteration,
                    input.size(), size, init_ms, encode_ms, decode_ms, metrics.encode_ms,
                    metrics.compact_ms, metrics.device_bytes, metrics.pinned_bytes, peak_working_set(),
                    metrics.upload_ms, metrics.directory_ms, metrics.lz_ms, metrics.entropy_ms,
                    metrics.download_ms, metrics.keys_ms, metrics.sort_ms, metrics.verify_ms,
                    metrics.prep_ms, metrics.price_ms, metrics.emit_ms, first_archive_ms,
                    metrics.queues, metrics.batches, backend == FG_BACKEND_CUDA ? "cuda" : "cpu");
    }
    memory.report(codec);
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
                 Compress compress_options, Decompress decompress_options, bool measure_memory,
                 bool resident, size_t chunk_size = 64 * 1024) {
    DeviceMemorySamples memory(measure_memory);
    const auto begin = Clock::now();
    cudaStream_t stream;
    cudaEvent_t encode_begin, encode_end;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cuda_check(cudaEventCreate(&encode_begin));
    cuda_check(cudaEventCreate(&encode_end));
    {
        Manager manager(chunk_size, compress_options, decompress_options, stream,
                        nvcomp::ChecksumPolicy::ComputeAndVerify);
        const auto config = manager.configure_compression(input.size());
        // The archive and restored bytes cannot alias. The original device
        // copy can be reused as the decode destination after the encode.
        DeviceBuffer data(input.size()), output(config.max_compressed_buffer_size);
        if (resident) {
            DeviceBuffer decoded(input.size());
            Bytes restored(input.size());
            cuda_check(cudaMemcpyAsync(data.data, input.data(), input.size(),
                                       cudaMemcpyHostToDevice, stream));
            cuda_check(cudaStreamSynchronize(stream));
            for (int iteration = 0; iteration < 5; ++iteration) {
                auto start = Clock::now();
                manager.compress(data.data, output.data, config);
                cuda_check(cudaStreamSynchronize(stream));
                const double encode_ms = elapsed(start);
                const size_t size = manager.get_compressed_output_size(output.data);
                check("nvCOMP device encode failed", *config.get_status() == nvcompSuccess &&
                      size != 0 && size <= config.max_compressed_buffer_size);
                cuda_check(cudaMemsetAsync(decoded.data, 0xa5, input.size(), stream));
                cuda_check(cudaStreamSynchronize(stream));
                start = Clock::now();
                const auto decompress = manager.configure_decompression(output.data);
                manager.decompress(decoded.data, output.data, decompress);
                cuda_check(cudaStreamSynchronize(stream));
                const double decode_ms = elapsed(start);
                cuda_check(cudaMemcpy(restored.data(), decoded.data, input.size(),
                                      cudaMemcpyDeviceToHost));
                check("nvCOMP device round trip failed", *decompress.get_status() == nvcompSuccess &&
                      decompress.decomp_data_size == input.size() && restored == input);
                std::printf("%s,%s,%d,%zu,%zu,%.6f,%.6f\n", name, codec, iteration,
                            input.size(), size, encode_ms, decode_ms);
            }
        } else {
            Bytes packed(config.max_compressed_buffer_size), restored(input.size());
            const double init_ms = elapsed(begin);
            double first_archive_ms = 0;
            for (int iteration = 0; iteration <= 5; ++iteration) {
                auto start = Clock::now();
                cuda_check(cudaMemcpyAsync(data.data, input.data(), input.size(), cudaMemcpyHostToDevice, stream));
                if (iteration == 5) cuda_check(cudaEventRecord(encode_begin, stream));
                manager.compress(data.data, output.data, config);
                if (iteration == 5) cuda_check(cudaEventRecord(encode_end, stream));
                const size_t size = manager.get_compressed_output_size(output.data);
                check("nvCOMP encode failed", *config.get_status() == nvcompSuccess &&
                      size != 0 && size <= packed.size());
                cuda_check(cudaMemcpyAsync(packed.data(), output.data, size, cudaMemcpyDeviceToHost, stream));
                cuda_check(cudaStreamSynchronize(stream));
                const double encode_ms = elapsed(start);
                if (iteration == 0) first_archive_ms = elapsed(begin);
                memory.sample();
                float device_ms = 0;
                if (iteration == 5) cuda_check(cudaEventElapsedTime(&device_ms, encode_begin, encode_end));
                cuda_check(cudaMemsetAsync(data.data, 0xa5, input.size(), stream));
                cuda_check(cudaStreamSynchronize(stream));
                std::fill(restored.begin(), restored.end(), fg::byte{0xa5});
                start = Clock::now();
                cuda_check(cudaMemcpyAsync(output.data, packed.data(), size, cudaMemcpyHostToDevice, stream));
                const auto decompress = manager.configure_decompression(output.data);
                manager.decompress(data.data, output.data, decompress);
                cuda_check(cudaMemcpyAsync(restored.data(), data.data, input.size(), cudaMemcpyDeviceToHost, stream));
                cuda_check(cudaStreamSynchronize(stream));
                const double decode_ms = elapsed(start);
                memory.sample();
                check("nvCOMP round trip failed", *decompress.get_status() == nvcompSuccess &&
                      decompress.decomp_data_size == input.size() && restored == input);
                std::printf("%s,%s,%d,%zu,%zu,%.6f,%.6f,%.6f,%.6f,0,0,0,%zu,,,,,,,,,,,,%.6f,,,cuda\n",
                            name, codec, iteration, input.size(), size, init_ms, encode_ms, decode_ms,
                            device_ms, peak_working_set(), first_archive_ms);
            }
        }
    }
    memory.report(codec);
    cuda_check(cudaEventDestroy(encode_begin));
    cuda_check(cudaEventDestroy(encode_end));
    cuda_check(cudaStreamDestroy(stream));
}
#endif

int main(int argc, char **argv) {
    const auto usage = "usage: fg_bench [--literal-model | --codec NAME [--memory | --resident | --sdk-decode]] FILE [FILE ...]";
    check(usage, argc > 1);
#ifdef _WIN32
    wchar_t lease[128]{};
    const auto length = GetEnvironmentVariableW(L"FULGUR_BENCHMARK_TIMED", lease, 128);
    constexpr std::wstring_view prefix = L"Global\\Fulgur.Benchmark.";
    check("run fg_bench through py -3 bench/exclusive.py --", length > prefix.size() &&
          length < 128 && std::wstring_view(lease, prefix.size()) == prefix);
    const auto gate = OpenEventW(SYNCHRONIZE, FALSE, lease);
    check("benchmark lease expired", gate != nullptr);
    CloseHandle(gate);
#endif
    const bool probe = std::string_view(argv[1]) == "--literal-model";
    const bool select = std::string_view(argv[1]) == "--codec";
    check(usage, !select || argc > 3);
    const std::string_view codec = select ? argv[2] : "";
    const bool measure_memory = select && std::string_view(argv[3]) == "--memory";
    const bool resident = select && std::string_view(argv[3]) == "--resident";
    const bool sdk_decode = select && std::string_view(argv[3]) == "--sdk-decode";
#ifndef FG_CUDA_DEVICE_API
    check("--sdk-decode requires FULGUR_CUDA_DEVICE_API", !sdk_decode);
#endif
    check("--sdk-decode requires a Fulgur codec", !sdk_decode || codec.substr(0, 7) == "fulgur-");
    check(usage, !resident || codec.substr(0, 7) == "nvcomp-");
    const int first_file = select ? 3 + int(measure_memory || resident || sdk_decode) : 1 + int(probe);
    check(usage, first_file < argc);
    constexpr std::pair<const char *, fg_preset> presets[] = {
        {"fulgur-fast", FG_FAST}, {"fulgur-balanced", FG_BALANCED},
        {"fulgur-high", FG_HIGH}, {"fulgur-max-ratio", FG_MAX_RATIO},
    };
    bool known = !select;
    for (const auto &preset : presets) known |= codec == preset.first;
#ifdef FG_NVCOMP
    constexpr std::string_view gdeflate_prefix = "nvcomp-gdeflate-";
    int gdeflate = -1;
    if (codec.size() == gdeflate_prefix.size() + 1 &&
        codec.substr(0, gdeflate_prefix.size()) == gdeflate_prefix &&
        codec.back() >= '0' && codec.back() <= '5')
        gdeflate = codec.back() - '0';
    known |= codec == "nvcomp-lz4" || codec == "nvcomp-snappy" || codec == "nvcomp-ans" ||
             codec == "nvcomp-bitcomp" || codec == "nvcomp-zstd" || codec == "nvcomp-zstd-128k" ||
             codec == "nvcomp-zstd-256k" || gdeflate >= 0;
#endif
    check("unknown or unavailable benchmark codec", known);
    if (probe)
        std::puts("file,input_bytes,archive_bytes,literals,baseline_literal_estimate,tile_ctx8_gain,"
                  "group_o0_gain,group_ctx8_gain,baseline_control_estimate,split_varint_gain,"
                  "slot_gain,slot_adaptive_gain,matched_literal_adaptive_gain");
    else if (resident)
        std::puts("file,codec,iteration,bytes,packed,device_encode_wall_ms,device_decode_wall_ms");
    else
        std::puts("file,codec,iteration,bytes,packed,init_ms,host_encode_ms,host_decode_ms,"
              "device_encode_ms,device_compact_ms,device_allocated,pinned_allocated,process_peak_working_set,"
              "device_upload_ms,device_directory_ms,device_lz_ms,device_entropy_ms,device_download_ms,"
              "device_keys_ms,device_sort_ms,device_verify_ms,device_prep_ms,device_price_ms,device_emit_ms,"
              "first_archive_ms,profile_queues,profile_batches,decode_backend");
    for (int i = first_file; i < argc; ++i) {
        const std::filesystem::path path(argv[i]);
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto size = file.tellg();
        check("cannot read input or file is empty", file && size > 0);
        Bytes input(static_cast<size_t>(size));
        file.seekg(0);
        check("failed to read input", bool(file.read(reinterpret_cast<char *>(input.data()), size)));
        const auto name = path.filename().string();
        if (probe) {
            check("literal analysis or byte verification failed", probe_literal_models(name.c_str(), input));
            continue;
        }
        for (const auto &preset : presets)
            if (codec == preset.first || (!select && preset.second != FG_MAX_RATIO))
                test_fulgur(name.c_str(), input, preset.first, preset.second, measure_memory, sdk_decode);
#ifdef FG_NVCOMP
        if (!select || codec == "nvcomp-lz4")
            test_nvcomp<nvcomp::LZ4Manager>(name.c_str(), input, "nvcomp-lz4",
                nvcompBatchedLZ4CompressDefaultOpts, nvcompBatchedLZ4DecompressDefaultOpts, measure_memory, resident);
        if (!select || codec == "nvcomp-zstd" || codec == "nvcomp-zstd-128k" ||
            codec == "nvcomp-zstd-256k") {
            const size_t chunk_kib = codec == "nvcomp-zstd-128k" ? 128 :
                                     codec == "nvcomp-zstd-256k" ? 256 : 64;
            test_nvcomp<nvcomp::ZstdManager>(name.c_str(), input, select ? argv[2] : "nvcomp-zstd",
                nvcompBatchedZstdCompressDefaultOpts, nvcompBatchedZstdDecompressDefaultOpts,
                measure_memory, resident, chunk_kib * 1024);
        }
        if (codec == "nvcomp-ans")
            test_nvcomp<nvcomp::ANSManager>(name.c_str(), input, argv[2],
                nvcompBatchedANSCompressDefaultOpts, nvcompBatchedANSDecompressDefaultOpts,
                measure_memory, resident);
        if (codec == "nvcomp-bitcomp")
            test_nvcomp<nvcomp::BitcompManager>(name.c_str(), input, argv[2],
                nvcompBatchedBitcompCompressDefaultOpts, nvcompBatchedBitcompDecompressDefaultOpts,
                measure_memory, resident);
        if (codec == "nvcomp-snappy")
            test_nvcomp<nvcomp::SnappyManager>(name.c_str(), input, "nvcomp-snappy",
                nvcompBatchedSnappyCompressDefaultOpts, nvcompBatchedSnappyDecompressDefaultOpts,
                measure_memory, resident);
        if (gdeflate >= 0) {
            auto options = nvcompBatchedGdeflateCompressDefaultOpts;
            options.algorithm = gdeflate;
            test_nvcomp<nvcomp::GdeflateManager>(name.c_str(), input, argv[2], options,
                nvcompBatchedGdeflateDecompressDefaultOpts, measure_memory, resident);
        }
#endif
        if (i == first_file) {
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
