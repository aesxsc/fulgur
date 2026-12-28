#include "benchmark.h"
#include "json_text.h"
#include "bench_corpus.h"
#include "bench_system.h"
#include "term.h"
#include "fulgur.h"
#ifdef FG_CUDA
#include <cuda_runtime_api.h>
#ifdef FG_CUDA_DEVICE_API
#include "fulgur_cuda.h"
#endif
#endif
#ifdef _WIN32
#include <io.h>
#include <filesystem>
#include <fstream>
#else
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <cerrno>
#include <spawn.h>
#ifdef __APPLE__
#include <crt_externs.h>
#else
extern char **environ;
#endif
#endif
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>

namespace fg_bench {
namespace {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
double since(Time t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
constexpr size_t MiB = 1u << 20;
constexpr const char *levels[] = {"", "lz", "fast", "high", "", "extreme"};
fg_term::Caps bench_out_caps, bench_err_caps;
fg_term::Style bench_out_style, bench_err_style;
fg_term::Glyphs bench_out_glyphs, bench_err_glyphs;
using fg_term::comma_uint;
using fg_term::unicode_glyphs;
enum Path { Buffer, Checked, Device };
constexpr const char *paths[] = {"buffer", "checked", "device"};
struct Options {
    fg_backend backend = FG_BACKEND_AUTO;
    std::vector<std::string> inputs, peers;
    int runs = 0;
    int level = 0, device = -1, duration = 0;
    bool help = false, extended = false, full = false, json = false, verbose = false, quiet = false;
    bool cold = false, warm = false, no_compare = false;
    std::string color = "auto";
    std::string save_path;
    std::string compare_base, compare_cand;
};

const char usage[] =
    "Usage: fulgur bench [options] [PATH...]   (also -b or --benchmark)\n"
#ifdef FG_CUDA
    "  --backend auto|cpu|cuda   Run all available encoders or just one\n"
    "  --device N                Select CUDA device N (requires CUDA)\n"
#else
    "  --backend auto|cpu        Run the CPU encoder\n"
#endif
    "  -l, --level PRESET        fast, high, extreme or lz\n"
    "      --preset PRESET       Alias for --level\n"
#if defined(FG_CUDA) && !defined(FG_BWT)
    "                            extreme requires the CPU in this build\n"
#endif
    "  --full                    Extensive shareable suite across 6 workloads (~1-2 min)\n"
    "  --no-compare              Skip auto-detected peer tool checks in --full\n"
    "  --duration SECONDS        Total target, 1..600 (22 s, full 90 s, extreme 90 s)\n"
    "  --extended                Larger workload including Extreme (180 s)\n"
    "  --save FILE               Save machine-readable JSON report to FILE\n"
    "  --compare-reports A B     Compare two saved JSON reports side-by-side (alias --diff)\n"
    "  -v, --verbose             Per-workload sizes and rates for every row\n"
    "  -q, --quiet               Suppress progress and non-error notes\n"
    "  --color MODE              auto (default), always or never\n"
    "  --json                    Write only versioned JSON to stdout\n"
    "  PATH...                   Benchmark files and directories recursively\n"
    "  --compare LIST            CLI comparison with zstd,lz4,xz,gzip or all\n"
    "  --cold                    Force fresh CUDA init per CLI run\n"
    "  --warm                    Pre-warm the GPU session before CLI runs\n"
    "  --quick                   Run one CLI pass\n"
    "  --runs N                  Run 1..100 CLI passes (default adaptive)\n"
    "Use -lfast or -l fast. Long options also accept --name=value.\n"
    "Use fulgur -- bench to compress a file named bench.\n";

Options parse(const std::vector<std::string> &args) {
    Options opt;
    for (size_t i = 2; i < args.size(); ++i) {
        const auto &arg = args[i];
        if (arg == "--") {
            opt.inputs.insert(opt.inputs.end(), args.begin() + i + 1, args.end());
            break;
        }
        if (arg.size() > 1 && arg[0] == '-' && arg.find_first_not_of("0123456789", 1) == std::string::npos)
            throw std::invalid_argument("numeric levels are not supported. Use -l or --level with fast, high, extreme or lz");
        const bool short_level = arg.compare(0, 2, "-l") == 0;
        const auto eq = arg.find('=');
        const auto option = arg.substr(0, eq);
        auto value = [&]() -> std::string {
            if (short_level && arg.size() > 2) return arg.substr(2);
            if (eq != std::string::npos) {
                if (eq + 1 < arg.size()) return arg.substr(eq + 1);
            } else if (++i < args.size() && !args[i].empty()) return args[i];
            throw std::invalid_argument("missing value for " + option);
        };
        auto number = [&]() {
            const auto s = value();
            int n;
            auto last = s.data() + s.size();
            auto parsed = std::from_chars(s.data(), last, n);
            if (parsed.ec != std::errc{} || parsed.ptr != last || n < 0)
                throw std::invalid_argument("invalid number for " + arg);
            return n;
        };
        if (arg == "-h" || arg == "--help") opt.help = true;
        else if (option == "--compare") {
            auto list = value();
            for (auto &c : list) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
            for (;;) {
                auto comma = list.find(',');
                auto name = list.substr(0, comma);
                if (name != "zstd" && name != "xz" && name != "lz4" && name != "gzip" && name != "all")
                    throw std::invalid_argument("unknown comparison tool '" + name + "'. Use zstd,lz4,xz,gzip or all");
                for (auto peer : {"zstd", "lz4", "xz", "gzip"})
                    if ((name == peer || name == "all") &&
                        std::find(opt.peers.begin(), opt.peers.end(), peer) == opt.peers.end())
                        opt.peers.emplace_back(peer);
                if (comma == std::string::npos) break;
                list.erase(0, comma + 1);
            }
        } else if (arg == "--no-compare") opt.no_compare = true; else if (arg == "--quick" || option == "--runs") {
            if (opt.runs) throw std::invalid_argument("use --quick or --runs once");
            opt.runs = arg == "--quick" ? 1 : number();
            if (!opt.runs || opt.runs > 100) throw std::invalid_argument("--runs requires 1..100");
        } else if (option == "--device") opt.device = number();
        else if (option == "--duration") {
            opt.duration = number();
            if (!opt.duration || opt.duration > 600)
                throw std::invalid_argument("duration must be between 1 and 600 seconds");
        } else if (option == "--backend") {
            const auto name = value();
            if (name == "cpu") opt.backend = FG_BACKEND_CPU;
            else if (name == "cuda") opt.backend = FG_BACKEND_CUDA;
            else if (name == "auto") opt.backend = FG_BACKEND_AUTO;
            else throw std::invalid_argument("backend must be auto, cpu or cuda");
        } else if (option == "--color") {
            const auto name = value();
            if (name != "auto" && name != "always" && name != "never")
                throw std::invalid_argument("--color requires auto, always or never");
            opt.color = name;
        } else if (short_level || option == "--level" || option == "--preset") {
            const auto name = value();
            if (name == "lz") opt.level = FG_LZ;
            else if (name == "fast") opt.level = FG_FAST;
            else if (name == "high") opt.level = FG_HIGH;
            else if (name == "extreme") opt.level = FG_EXTREME;
            else if (name == "balanced")
                throw std::invalid_argument("unknown preset 'balanced' (balanced was promoted to fast; use -l fast or -l lz)");
            else if (name == "max-ratio")
                throw std::invalid_argument("unknown preset 'max-ratio' (max-ratio was retired; use -l extreme)");
            else
                throw std::invalid_argument("unknown preset '" + name +
                                            "'. Presets: fast, high (default), extreme, lz");
        } else if (arg == "--extended") opt.extended = true;
        else if (arg == "--full") opt.full = true;
        else if (option == "--save") opt.save_path = value();
        else if (arg == "--compare-reports" || arg == "--diff") {
            if (i + 2 >= args.size() || args[i + 1].empty() || args[i + 2].empty())
                throw std::invalid_argument(arg + " requires two report file paths: BASE TARGET");
            opt.compare_base = args[++i];
            opt.compare_cand = args[++i];
        }
        else if (arg == "--json") opt.json = true;
        else if (arg == "--verbose" || arg == "-v") opt.verbose = true;
        else if (arg == "--quiet" || arg == "-q") opt.quiet = true;
        else if (arg == "--cold") opt.cold = true;
        else if (arg == "--warm") opt.warm = true;
        else if (!arg.empty() && arg.front() != '-') opt.inputs.push_back(arg);
        else throw std::invalid_argument("unexpected argument: " + arg);
    }
    if (!opt.compare_base.empty()) {
        if (opt.full || opt.extended || opt.duration || opt.runs || opt.level ||
            !opt.inputs.empty() || !opt.peers.empty() || opt.cold || opt.warm || opt.no_compare)
            throw std::invalid_argument("--compare-reports cannot be combined with benchmark run options");
        return opt;
    }
    if (opt.no_compare && !opt.peers.empty())
        throw std::invalid_argument("--no-compare cannot be combined with --compare");
    if (opt.no_compare && !opt.full)
        throw std::invalid_argument("--no-compare can only be used with --full");
    if (opt.full && opt.extended)
        throw std::invalid_argument("--full conflicts with --extended");
    if (opt.cold && opt.warm)
        throw std::invalid_argument("--cold conflicts with --warm");
    if (opt.warm && opt.backend == FG_BACKEND_CPU)
        throw std::invalid_argument("--warm requires auto or cuda backend");
    if (opt.device >= 0 && opt.backend == FG_BACKEND_CPU)
        throw std::invalid_argument("--device cannot be used with --backend cpu");
    if (opt.full) {
        if (opt.runs || !opt.inputs.empty() || opt.cold || opt.warm)
            throw std::invalid_argument("--full cannot be combined with file, --runs, --cold, or --warm CLI runs");
        if (!opt.duration) opt.duration = 90;
        return opt;
    }
    if (opt.runs || !opt.inputs.empty() || !opt.peers.empty() || opt.cold || opt.warm) {
        if (opt.duration) throw std::invalid_argument("use --runs instead of --duration for CLI benchmarks");
        return opt;
    }
    if (!opt.duration) opt.duration = opt.full ? 90 :
        opt.extended ? 180 :
        opt.level == FG_EXTREME ? 90 : 22;
    return opt;
}

void check(fg_status status) {
    if (status == FG_OK) return;
    fg_error_info info{};
    info.struct_size = sizeof(info);
    if (fg_get_last_error(&info) == FG_OK && info.message[0] &&
        (info.status == status || info.gpu_error != 0)) {
        throw std::runtime_error(std::string(fg_status_string(status)) + ": " + info.message);
    }
    throw std::runtime_error(fg_status_string(status));
}
void poll(const std::atomic<int> &stop) {
    if (stop) throw std::runtime_error("interrupted");
}

struct Stream {
    const unsigned char *input;
    size_t remaining;
    Bytes &output;
    const std::atomic<int> &stop;
    size_t written = 0;

    static fg_status read(void *opaque, void *dst, size_t capacity, size_t *count) {
        auto &s = *static_cast<Stream *>(opaque);
        if (s.stop) return FG_IO_ERROR;
        *count = std::min(capacity, s.remaining);
        if (*count) std::memcpy(dst, s.input, *count);
        s.input += *count;
        s.remaining -= *count;
        return FG_OK;
    }
    static fg_status write(void *opaque, const void *src, size_t count) {
        auto &s = *static_cast<Stream *>(opaque);
        if (s.stop) return FG_IO_ERROR;
        if (count > s.output.size() - s.written) return FG_NO_SPACE;
        if (count) std::memcpy(s.output.data() + s.written, src, count);
        s.written += count;
        return FG_OK;
    }
};

struct GPU {
    std::string model;
    int device = 0, major = 0, minor = 0, driver = 0, runtime = 0;
    int sm_count = 0, bus_width = 0, l2_bytes = 0;
    size_t total = 0, initial_free = 0, largest_drop = 0, buffers = 0;
    double init = 0;
#ifdef FG_CUDA
    void memory() {
        size_t free, capacity;
        auto err = cudaMemGetInfo(&free, &capacity);
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
        if (!initial_free) initial_free = free;
        if (initial_free > free) largest_drop = std::max(largest_drop, initial_free - free);
    }
    std::string discover(int index) {
        int count = 0;
        auto err = cudaGetDeviceCount(&count);
        if (err != cudaSuccess) return cudaGetErrorString(err);
        cudaDriverGetVersion(&driver);
        cudaRuntimeGetVersion(&runtime);
        for (device = index < 0 ? 0 : index; device < count; ++device) {
            cudaDeviceProp prop{};
            err = cudaGetDeviceProperties(&prop, device);
            if (err != cudaSuccess) return cudaGetErrorString(err);
            if (prop.major * 10 + prop.minor < 75) {
                if (index >= 0) break;
                continue;
            }
            err = cudaSetDevice(device);
            if (err == cudaSuccess) err = cudaFree(nullptr);
            if (err != cudaSuccess) return cudaGetErrorString(err);
            model = prop.name;
            total = prop.totalGlobalMem;
            major = prop.major;
            minor = prop.minor;
            sm_count = prop.multiProcessorCount;
            bus_width = prop.memoryBusWidth;
            l2_bytes = prop.l2CacheSize;
            memory();
            return {};
        }
        return "no visible device with compute capability 7.5 or newer";
    }
#endif
};

struct Job {
    fg_backend backend;
    fg_preset level;
    Path path;
    const char *name() const { return backend == FG_BACKEND_CPU ? "CPU" : "CUDA"; }
};

#ifdef FG_CUDA_DEVICE_API
void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "CUDA error %d (%s): %s",
                      int(status), cudaGetErrorName(status), cudaGetErrorString(status));
        throw std::runtime_error(buf);
    }
}
struct Resident {
    fg_cuda_encoder *encoder = nullptr;
    fg_cuda_decoder *decoder = nullptr;
    fg_cuda_decode_result *result = nullptr;
    void *input = nullptr, *output = nullptr;
    size_t *length = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, finish = nullptr;
    ~Resident() {
        if (stream) cudaStreamSynchronize(stream);
        fg_cuda_decoder_destroy(decoder);
        fg_cuda_encoder_destroy(encoder);
        if (result) cudaFree(result);
        if (start) cudaEventDestroy(start);
        if (finish) cudaEventDestroy(finish);
        if (stream) cudaStreamDestroy(stream);
        if (length) cudaFree(length);
        if (output) cudaFree(output);
        if (input) cudaFree(input);
    }
    void allocate(size_t size, size_t capacity, GPU &gpu) {
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cuda_check(cudaEventCreate(&start));
        cuda_check(cudaEventCreate(&finish));
        cuda_check(cudaMalloc(&input, size));
        cuda_check(cudaMalloc(&output, capacity));
        cuda_check(cudaMalloc(reinterpret_cast<void **>(&length), sizeof(size_t)));
        cuda_check(cudaMalloc(reinterpret_cast<void **>(&result), sizeof(*result)));
        gpu.buffers = size + capacity + sizeof(*length) + sizeof(*result);
    }
    size_t compress(const Bytes &data, Bytes &archive, double &elapsed, double &event) {
        cuda_check(cudaMemcpy(input, data.data(), data.size(), cudaMemcpyHostToDevice));
        cuda_check(cudaDeviceSynchronize());
        auto t = Clock::now();
        cuda_check(cudaEventRecord(start, stream));
        check(fg_cuda_compress(encoder, input, data.size(), output, archive.size(), length, stream));
        cuda_check(cudaEventRecord(finish, stream));
        cuda_check(cudaStreamSynchronize(stream));
        elapsed = since(t);
        float ms;
        cuda_check(cudaEventElapsedTime(&ms, start, finish));
        event = ms / 1000.;
        size_t bytes;
        cuda_check(cudaMemcpy(&bytes, length, sizeof(bytes), cudaMemcpyDeviceToHost));
        if (!bytes || bytes > archive.size()) throw std::runtime_error("invalid device output length");
        cuda_check(cudaMemcpy(archive.data(), output, bytes, cudaMemcpyDeviceToHost));
        return bytes;
    }
    double restore(size_t bytes, Bytes &restored, double &event) {
        // Reuse the upload allocation, clearing the reference and stale status
        // before timing so a missing write cannot pass as a successful decode.
        cuda_check(cudaMemsetAsync(input, 0, restored.size(), stream));
        cuda_check(cudaMemsetAsync(result, 0xff, sizeof(*result), stream));
        cuda_check(cudaStreamSynchronize(stream));
        auto t = Clock::now();
        cuda_check(cudaEventRecord(start, stream));
        check(fg_cuda_decompress(decoder, output, bytes, input, restored.size(), result, stream));
        cuda_check(cudaEventRecord(finish, stream));
        cuda_check(cudaStreamSynchronize(stream));
        const double elapsed = since(t);
        float ms;
        cuda_check(cudaEventElapsedTime(&ms, start, finish));
        event = ms / 1000.;
        fg_cuda_decode_result decoded{};
        cuda_check(cudaMemcpy(&decoded, result, sizeof(decoded), cudaMemcpyDeviceToHost));
        if (decoded.status < FG_OK || decoded.status > FG_IO_ERROR)
            throw std::runtime_error("invalid CUDA restore status");
        check(static_cast<fg_status>(decoded.status));
        if (decoded.written != restored.size()) throw std::runtime_error("invalid CUDA restore length");
        cuda_check(cudaMemcpy(restored.data(), input, restored.size(), cudaMemcpyDeviceToHost));
        return elapsed;
    }
};
#endif

struct Sample {
    size_t bytes = 0;
    double encode = 0, decode = 0, event = 0, device_decode = 0, decode_event = 0;
    double sdk_decode = 0;
    fg_backend sdk_backend = FG_BACKEND_NONE;
};
using Pass = std::array<Sample, 3>;
struct Result {
    Job job;
    double creation = 0, decoder_creation = 0;
    Pass warmup{};
    std::vector<Pass> samples;
};
struct Report {
    Options opt;
    System sys;
    GPU gpu;
    std::array<Workload, 3> corpus{{{"events", 0xabbacafe, {}}, {"pages", 0xc001d00d, {}},
                                   {"random", 0x97531bdf, {}}}};
    std::vector<Result> results;
    std::vector<std::string> skipped;
    double generation = 0, elapsed = 0;
    uint64_t rss = 0;
};

struct Runner {
    const std::atomic<int> &stop;
    Bytes archive, restored;
    std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)> encoder{nullptr, fg_encoder_destroy};
#ifdef FG_CUDA_DEVICE_API
    Resident resident;
    std::unique_ptr<fg_cuda_decoder, decltype(&fg_cuda_decoder_destroy)> sdk_decoder{
        nullptr, fg_cuda_decoder_destroy};

    double open_decoder(Job job) {
        if (job.backend != FG_BACKEND_CUDA || job.level == FG_EXTREME) return 0;
        fg_cuda_decoder *ptr = nullptr;
        auto t = Clock::now();
        check(fg_cuda_decoder_create(&ptr));
        const double elapsed = since(t);
        if (job.path == Device) resident.decoder = ptr;
        else sdk_decoder.reset(ptr);
        return elapsed;
    }
#endif
    double open(Job job, GPU &gpu) {
#ifdef FG_CUDA_DEVICE_API
        if (job.path == Device) {
            resident.allocate(restored.size(), archive.size(), gpu);
            auto t = Clock::now();
            check(fg_cuda_encoder_create(&resident.encoder, job.level, gpu.device, 2));
            return since(t);
        }
#endif
        fg_encoder *ptr = nullptr;
        auto t = Clock::now();
        check(fg_encoder_create_with_backend(&ptr, job.level, job.backend,
                                             job.backend == FG_BACKEND_CPU ? -1 : gpu.device));
        double elapsed = since(t);
        encoder.reset(ptr);
        if (fg_encoder_backend(ptr) != job.backend) throw std::runtime_error("incorrect backend");
        return elapsed;
    }

    Sample measure(const Bytes &input, Path path) {
        poll(stop);
        Sample s;
        auto t = Clock::now();
        if (path == Checked) {
            Stream io{input.data(), input.size(), archive, stop};
            check(fg_compress_stream_checked(encoder.get(), Stream::read, Stream::write, &io, 1));
            if (io.remaining) throw std::runtime_error("short stream read");
            s.bytes = io.written;
#ifdef FG_CUDA_DEVICE_API
        } else if (path == Device) {
            s.bytes = resident.compress(input, archive, s.encode, s.event);
#endif
        } else {
            check(fg_compress(encoder.get(), input.data(), input.size(), archive.data(),
                              archive.size(), &s.bytes));
        }
        if (path != Device) s.encode = since(t);
        if (!s.bytes || s.bytes > archive.size()) throw std::runtime_error("invalid archive length");
#ifdef FG_CUDA_DEVICE_API
        if (path == Device) {
            // Run resident GPU decode immediately after resident GPU encode so
            // the GPU stays in its active performance state without a CPU-only gap,
            // then invalidate the buffer before independent CPU verification.
            poll(stop);
            s.device_decode = resident.restore(s.bytes, restored, s.decode_event);
            if (!(s.device_decode > 0)) throw std::runtime_error("timer resolution too low");
            if (std::memcmp(input.data(), restored.data(), input.size()))
                throw std::runtime_error("CUDA restored bytes do not match");
            std::transform(input.begin(), input.end(), restored.begin(),
                           [](unsigned char v) { return static_cast<unsigned char>(~v); });
        }
#endif
        size_t written = 0;
        t = Clock::now();
        if (path == Checked) {
            Stream io{archive.data(), s.bytes, restored, stop};
            check(fg_decompress_stream_pipelined(Stream::read, Stream::write, &io));
            if (io.remaining) throw std::runtime_error("trailing stream input");
            written = io.written;
        } else {
            check(fg_decompress(archive.data(), s.bytes, restored.data(), restored.size(), &written));
        }
        s.decode = since(t);
        if (written != input.size() || std::memcmp(input.data(), restored.data(), input.size()))
            throw std::runtime_error("restored bytes do not match");
        if (!(s.encode > 0 && s.decode > 0)) throw std::runtime_error("timer resolution too low");
#ifdef FG_CUDA_DEVICE_API
        if (path != Device && sdk_decoder) {
            poll(stop);
            // Invalidate the CPU result before independently verifying the SDK output.
            std::transform(input.begin(), input.end(), restored.begin(),
                           [](unsigned char v) { return static_cast<unsigned char>(~v); });
            written = 0;
            t = Clock::now();
            if (path == Checked) {
                Stream io{archive.data(), s.bytes, restored, stop};
                check(fg_cuda_decompress_stream(sdk_decoder.get(), Stream::read, Stream::write,
                                                 &io, &s.sdk_backend));
                if (io.remaining) throw std::runtime_error("trailing stream input");
                written = io.written;
            } else {
                check(fg_cuda_decompress_host(sdk_decoder.get(), archive.data(), s.bytes,
                                              restored.data(), restored.size(), &written, &s.sdk_backend));
            }
            s.sdk_decode = since(t);
            if (!(s.sdk_decode > 0)) throw std::runtime_error("timer resolution too low");
            if (s.sdk_backend != FG_BACKEND_CPU && s.sdk_backend != FG_BACKEND_CUDA)
                throw std::runtime_error("CUDA SDK returned an unknown decode backend");
            if (written != input.size() || std::memcmp(input.data(), restored.data(), input.size()))
                throw std::runtime_error("CUDA SDK restored bytes do not match");
        }
#endif
        return s;
    }
};

std::string describe(Job j) {
    return std::string(j.name()) + " " + levels[j.level] + " " + paths[j.path];
}

#ifndef FG_CUDA_ARCHS_STR
#define FG_CUDA_ARCHS_STR "unknown"
#endif

void log_bench_gpu_verbose(const Options &o, const GPU &gpu, bool cuda, const std::string &error) {
    if (!o.verbose || o.quiet || o.json) return;
#ifdef FG_CUDA
    if (cuda) {
        std::fprintf(stderr,
                     "fulgur bench: GPU %d: %s (sm_%d%d, %d SMs, %.0f / %.0f MiB VRAM free, "
                     "L2 %.1f MiB, %d-bit bus, CUDA driver %s, runtime %s, init %.1f ms, built archs: %s)\n",
                     gpu.device, gpu.model.c_str(), gpu.major, gpu.minor, gpu.sm_count,
                     double(gpu.initial_free) / MiB, double(gpu.total) / MiB,
                     double(gpu.l2_bytes) / MiB, gpu.bus_width,
                     format_cuda_version(gpu.driver).c_str(),
                     format_cuda_version(gpu.runtime).c_str(),
                     gpu.init * 1000.0, FG_CUDA_ARCHS_STR);
    } else if (!error.empty()) {
        std::fprintf(stderr, "fulgur bench: CUDA skipped: %s (built archs: %s)\n",
                     error.c_str(), FG_CUDA_ARCHS_STR);
    }
#else
    (void)gpu;
    (void)cuda;
    if (!error.empty()) std::fprintf(stderr, "fulgur bench: CUDA skipped: %s\n", error.c_str());
#endif
}

void log_bench_cuda_stage_verbose(const Options &o, const char *stage) {
    if (!o.verbose || o.quiet || o.json) return;
#ifdef FG_CUDA
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        std::fprintf(stderr, "fulgur bench: [gpu] %s (VRAM free: %.0f / %.0f MiB)\n",
                     stage, double(free_b) / MiB, double(total_b) / MiB);
    } else {
        cudaGetLastError();
        std::fprintf(stderr, "fulgur bench: [gpu] %s\n", stage);
    }
#else
    (void)stage;
#endif
}

void execute(Report &r, const std::atomic<int> &stop, Time start) {
    const auto &o = r.opt;
    r.sys = system_info();
    bool cuda = false;
    if (o.backend != FG_BACKEND_CPU) {
#ifdef FG_CUDA
        auto t = Clock::now();
        auto error = r.gpu.discover(o.device);
        r.gpu.init = since(t);
#else
        std::string error = "this build has no CUDA encoder";
#endif
        if (!error.empty()) {
            log_bench_gpu_verbose(o, r.gpu, false, error);
            if (o.backend == FG_BACKEND_CUDA || o.device >= 0)
                throw std::runtime_error("CUDA unavailable: " + error);
            r.skipped.push_back("CUDA: " + error);
        } else {
            cuda = true;
            log_bench_gpu_verbose(o, r.gpu, true, {});
        }
    }
    std::vector<Job> jobs;
    for (int l = 1; l <= FG_EXTREME; ++l) {
        if (!levels[l][0]) continue;
        auto level = static_cast<fg_preset>(l);
        if (o.level ? l != o.level : (!o.extended && l == FG_EXTREME)) continue;
        for (auto backend : {FG_BACKEND_CPU, FG_BACKEND_CUDA}) {
            if (backend == FG_BACKEND_CPU && o.backend == FG_BACKEND_CUDA) continue;
            if (backend == FG_BACKEND_CUDA) {
                if (!cuda) continue;
#ifndef FG_BWT
                if (level == FG_EXTREME) {
                    if (o.backend == FG_BACKEND_CUDA && o.level)
                        throw std::runtime_error("use --backend cpu or rebuild with -DFULGUR_BWT=ON");
                    r.skipped.emplace_back(std::string("CUDA ") + levels[l] + ": not built");
                    continue;
                }
#endif
            }
            jobs.push_back({backend, level, Buffer});
            jobs.push_back({backend, level, Checked});
#ifdef FG_CUDA_DEVICE_API
            if (backend == FG_BACKEND_CUDA && level != FG_EXTREME)
                jobs.push_back({backend, level, Device});
#endif
        }
    }
#ifndef FG_CUDA_DEVICE_API
    if (cuda) r.skipped.emplace_back("CUDA device API: not built");
#endif
    if (jobs.empty()) throw std::runtime_error("requested preset unavailable on this backend");
    const size_t size = (o.extended ? 32 : 24) * MiB + 317;
    const bool progress = bench_err_caps.progress;
    if (progress) std::fprintf(stderr, "\rGenerating corpus v1 ...");
    auto gen = Clock::now();
    for (unsigned k = 0; k < r.corpus.size(); ++k) generate(r.corpus[k], size, k, stop);
    r.generation = since(gen);
    Bytes archive(fg_compress_bound(size) + 64), restored(size);
    const double target = o.duration * 0.965;
    // Reserve most of the extended budget for the slower block-sort presets.
    const bool mixed = o.extended && !o.level;
    double buffer_cost[2][FG_EXTREME + 1]{};
    for (size_t i = 0; i < jobs.size(); ++i) {
        auto job = jobs[i];
        poll(stop);
        // A checked run needs at least a warm-up and one measured pass.
        // Use the matching buffer run as a lower-cost proxy before starting.
        auto &cost = buffer_cost[job.backend == FG_BACKEND_CUDA][job.level];
        const double reserve = job.path == Checked ? 2 * cost : 0;
        if (since(start) + reserve >= target && !r.results.empty()) {
            r.skipped.push_back(describe(job) + ": time budget");
            continue;
        }
        if (progress) std::fprintf(stderr, "\r%2zu/%zu  %-32s", i + 1, jobs.size(), describe(job).c_str());
        if (job.backend == FG_BACKEND_CUDA) log_bench_cuda_stage_verbose(o, describe(job).c_str());
        try {
            Runner runner{stop, std::move(archive), std::move(restored)};
            Result result{job};
            result.creation = runner.open(job, r.gpu);
#ifdef FG_CUDA_DEVICE_API
            result.decoder_creation = runner.open_decoder(job);
#endif
            auto pass = [&] {
                Pass p;
                for (size_t k = 0; k < p.size(); ++k)
                    p[k] = runner.measure(r.corpus[k].data, job.path);
                return p;
            };
            const double begin = since(start);
            result.warmup = pass();
            double estimate = since(start) - begin;
            if (job.path == Buffer) cost = estimate;
            const auto remaining = jobs.size() - i;
            const bool slow = job.level == FG_EXTREME;
            const auto ordinary = std::count_if(jobs.begin() + i, jobs.end(),
                [](Job j) { return j.level != FG_EXTREME; });
            const double end = mixed && !slow
                ? begin + (target * 0.25 - begin) / ordinary
                : begin + (target - begin) / remaining;
            // Charge verification, copies and callbacks against the same deadline.
            while (result.samples.size() < 1000) {
                const double now = since(start);
                if (now + 1.05 * estimate > target) break;
                if (now + estimate > end && result.samples.size() >= (slow ? 1u : 3u)) break;
                result.samples.push_back(pass());
                estimate = 0.5 * (estimate + since(start) - now);
            }
#ifdef FG_CUDA
            if (job.backend == FG_BACKEND_CUDA) r.gpu.memory();
#endif
            if (result.samples.empty()) r.skipped.push_back(describe(job) + ": calibration only");
            else r.results.push_back(std::move(result));
            archive = std::move(runner.archive);
            restored = std::move(runner.restored);
        } catch (const std::runtime_error &e) {
            throw std::runtime_error(describe(job) + ": " + e.what());
        }
    }
    poll(stop);
    if (progress) std::fprintf(stderr, "\r%48s\r", "");
    if (r.results.empty()) throw std::runtime_error("budget too short, increase --duration");
}

struct Totals {
    uint64_t raw = 0, stored = 0;
    double enc = 0, dec = 0, enc_mad = 0, dec_mad = 0;
    double gpu_dec = 0, gpu_mad = 0;
    double sdk_dec = 0, sdk_mad = 0;
    size_t sdk_calls = 0, sdk_gpu_calls = 0;
    double gpu_decode() const { return raw / gpu_dec / 1e6; }
    double sdk_decode() const { return raw / sdk_dec / 1e6; }
    double encode() const { return raw / enc / 1e6; }
    double decode() const { return raw / dec / 1e6; }
};

double median_value(std::vector<double> &values) {
    std::sort(values.begin(), values.end());
    return (values[(values.size() - 1) / 2] + values[values.size() / 2]) * 0.5;
}

double relative_mad(std::vector<double> &values) {
    const double center = median_value(values);
    for (double &v : values) v = std::abs(v - center);
    return median_value(values) / center * 100;
}

Totals totals(const Report &r, const Result &row, int workload = -1) {
    Totals t;
    std::vector<double> enc, dec, gpu, sdk;
    for (auto &pass : row.samples) {
        double a = 0, b = 0, c = 0, d = 0;
        for (int i = 0; i < int(pass.size()); ++i) {
            if (workload >= 0 && i != workload) continue;
            t.raw += r.corpus[i].data.size();
            t.stored += pass[i].bytes;
            a += pass[i].encode;
            b += pass[i].decode;
            c += pass[i].device_decode;
            d += pass[i].sdk_decode;
            t.sdk_calls += pass[i].sdk_backend != FG_BACKEND_NONE;
            t.sdk_gpu_calls += pass[i].sdk_backend == FG_BACKEND_CUDA;
        }
        enc.push_back(a);
        dec.push_back(b);
        if (c) gpu.push_back(c);
        if (d) sdk.push_back(d);
        t.gpu_dec += c;
        t.sdk_dec += d;
        t.enc += a;
        t.dec += b;
    }
    t.enc_mad = relative_mad(enc);
    t.dec_mad = relative_mad(dec);
    if (!gpu.empty()) t.gpu_mad = relative_mad(gpu);
    if (!sdk.empty()) t.sdk_mad = relative_mad(sdk);
    return t;
}

double speedup(const Report &r, const Result &row, const Totals &t) {
    if (row.job.backend == FG_BACKEND_CUDA && row.job.path != Device)
        for (const auto &cpu : r.results)
            if (cpu.job.backend == FG_BACKEND_CPU && row.job.level == cpu.job.level &&
                row.job.path == cpu.job.path)
                return t.encode() / totals(r, cpu).encode();
    return 0;
}
namespace fs = std::filesystem;
using Args = std::vector<std::string>;
std::string quote(const std::string &);

fs::path bench_path(const std::string &s) {
#ifdef _WIN32
    return fs::u8path(s);
#else
    return fs::path(s);
#endif
}

std::string path_utf8(const fs::path &p) {
#ifdef _WIN32
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char *>(u8.data()), u8.size());
#else
    return p.string();
#endif
}

fs::path null_device_path() {
#ifdef _WIN32
    return fs::path(L"NUL");
#else
    return fs::path("/dev/null");
#endif
}

std::string resolve_self_exe(const std::string &fallback) {
#ifdef _WIN32
    std::wstring buf(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n > 0 && n < buf.size()) {
        buf.resize(n);
        return path_utf8(fs::path(buf));
    }
    return fallback;
#elif defined(__linux__)
    if (!access("/proc/self/exe", X_OK)) return "/proc/self/exe";
    return fallback;
#else
    return fallback;
#endif
}

struct Scratch {
    fs::path dir;
    explicit Scratch(const char *prefix = "fulgur-bench-") {
#ifdef _WIN32
        static std::atomic<unsigned long long> seq{0};
        const auto pid = GetCurrentProcessId();
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path base = fs::temp_directory_path();
        for (unsigned attempt = 0; attempt < 64; ++attempt) {
            const auto id = seq.fetch_add(1, std::memory_order_relaxed);
            const fs::path candidate = base / (std::string(prefix) + std::to_string(pid) + "-" +
                                               std::to_string(tick) + "-" + std::to_string(id));
            std::error_code ec;
            if (fs::create_directory(candidate, ec) && !ec) {
                dir = candidate;
                return;
            }
        }
        throw std::runtime_error("cannot create temporary directory");
#else
        std::string tmpl = (fs::temp_directory_path() / (std::string(prefix) + "XXXXXX")).string();
        if (!mkdtemp(tmpl.data())) throw std::runtime_error("cannot create temporary directory: " + tmpl);
        dir = fs::path(tmpl);
#endif
    }
    ~Scratch() {
        if (dir.empty()) return;
        std::error_code ec;
        fs::remove_all(dir, ec);
        if (ec) std::cerr << "Cannot remove " << path_utf8(dir) << '\n';
    }
};

struct Input {
    fs::path path;
    uint64_t size;
};

std::vector<Input> collect(const Args &roots, bool quiet, const std::atomic<int> &stop) {
    std::vector<Input> files;
    std::vector<fs::path> pending;
    for (auto &root : roots) {
        auto path = bench_path(root);
        while (!path.has_filename() && path != path.root_path()) path = path.parent_path();
        std::error_code ec;
        if (path.empty() || !fs::exists(fs::symlink_status(path, ec)) || ec)
            throw std::invalid_argument("dataset path not found: " + root);
        pending.push_back(path);
    }
    while (!pending.empty()) {
        poll(stop);
        auto path = std::move(pending.back());
        pending.pop_back();
        std::error_code ec;
        auto status = fs::symlink_status(path, ec);
        if (!ec && fs::is_directory(status)
#ifdef _WIN32
            && !(GetFileAttributesW(path.c_str()) & FILE_ATTRIBUTE_REPARSE_POINT)
#endif
        ) {
            for (fs::directory_iterator i(path, ec), end; !ec && i != end; i.increment(ec)) {
                poll(stop);
                pending.push_back(i->path());
            }
            if (!ec) continue;
        } else if (!ec && fs::is_regular_file(status)) {
            auto size = fs::file_size(path, ec);
#ifdef _WIN32
            const HANDLE h = CreateFileW(path.c_str(), FILE_READ_DATA,
                                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                         nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            bool readable = false;
            if (h != INVALID_HANDLE_VALUE) {
                FILE_BASIC_INFO binfo{};
                readable = GetFileType(h) == FILE_TYPE_DISK &&
                           GetFileInformationByHandleEx(h, FileBasicInfo, &binfo, sizeof(binfo)) &&
                           !(binfo.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT);
                CloseHandle(h);
            }
            if (!ec && readable) {
                files.push_back({path, size});
                continue;
            }
#else
            int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
            if (fd >= 0) close(fd);
            if (!ec && fd >= 0) {
                files.push_back({path, size});
                continue;
            }
#endif
        }
        if (!quiet) std::cerr << "Skipping unreadable or special entry " << path_utf8(path) << '\n';
    }
    std::sort(files.begin(), files.end(), [](auto &a, auto &b) { return a.path < b.path; });
    return files;
}

std::string command_path(const std::string &name) {
#ifdef _WIN32
    auto to_wide = [](const std::string &s) -> std::wstring {
        if (s.empty()) return {};
        const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
        std::wstring out(n, L'\0');
        if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), out.data(), n);
        return out;
    };
    const std::wstring wname = to_wide(name);
    for (const wchar_t *ext : {L".exe", L".cmd", L".bat"}) {
        std::wstring buf(32768, L'\0');
        const DWORD n = SearchPathW(nullptr, wname.c_str(), ext, static_cast<DWORD>(buf.size()), buf.data(), nullptr);
        if (n > 0 && n < buf.size()) {
            buf.resize(n);
            return path_utf8(fs::path(buf));
        }
    }
    return {};
#else
    const char *path = std::getenv("PATH");
    if (!path) return {};
    std::istringstream dirs(std::string(path) + ":");
    std::string dir;
    while (std::getline(dirs, dir, ':')) {
        auto file = fs::path(dir.empty() ? "." : dir) / name;
        std::error_code ec;
        if (fs::is_regular_file(file, ec) && !access(file.c_str(), X_OK)) return file.string();
    }
    return {};
#endif
}

std::string flags(const Args &args) {
    std::string result;
    for (size_t i = 1; i < args.size(); ++i) {
        if (i > 1) result += ' ';
        result += args[i];
    }
    return result;
}

struct Process {
    double seconds, rss;
    std::string message;
};

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string &s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), int(s.size()), nullptr, 0);
    if (n <= 0) throw std::runtime_error("invalid UTF-8 argument");
    std::wstring out(n, L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), int(s.size()), out.data(), n) != n)
        throw std::runtime_error("invalid UTF-8 argument");
    return out;
}

void append_win32_arg(std::wstring &cmd, const std::wstring &arg) {
    if (!cmd.empty()) cmd.push_back(L' ');
    const bool need_quotes = arg.empty() || arg.find_first_of(L" \t\n\v\"") != std::wstring::npos;
    if (!need_quotes) {
        cmd += arg;
        return;
    }
    cmd.push_back(L'"');
    size_t backslashes = 0;
    for (wchar_t ch : arg) {
        if (ch == L'\\') {
            ++backslashes;
        } else if (ch == L'"') {
            cmd.append(backslashes * 2 + 1, L'\\');
            cmd.push_back(L'"');
            backslashes = 0;
        } else {
            if (backslashes) cmd.append(backslashes, L'\\');
            backslashes = 0;
            cmd.push_back(ch);
        }
    }
    if (backslashes) cmd.append(backslashes * 2, L'\\');
    cmd.push_back(L'"');
}

Process launch(const Args &cmd, const fs::path &input, const fs::path &output,
               const fs::path &log, const std::atomic<int> &stop,
               const std::vector<std::pair<std::string, std::string>> *extra_env = nullptr) {
    poll(stop);
    if (cmd.empty()) throw std::runtime_error("empty command");
    std::wstring app = utf8_to_wide(cmd.front());
    std::wstring cmdline;
    const bool is_batch = app.size() >= 4 &&
        (CompareStringOrdinal(app.c_str() + app.size() - 4, 4, L".cmd", 4, TRUE) == CSTR_EQUAL ||
         CompareStringOrdinal(app.c_str() + app.size() - 4, 4, L".bat", 4, TRUE) == CSTR_EQUAL);
    if (is_batch) {
        wchar_t comspec[MAX_PATH]{};
        const DWORD n = GetEnvironmentVariableW(L"ComSpec", comspec, MAX_PATH);
        app = (n > 0 && n < MAX_PATH) ? std::wstring(comspec, n) : std::wstring(L"C:\\Windows\\System32\\cmd.exe");
        std::wstring inner;
        for (const auto &a : cmd) append_win32_arg(inner, utf8_to_wide(a));
        append_win32_arg(cmdline, app);
        cmdline += L" /d /c \"";
        cmdline += inner;
        cmdline += L"\"";
    } else {
        for (const auto &a : cmd) append_win32_arg(cmdline, utf8_to_wide(a));
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    struct HandleGuard {
        HANDLE h = INVALID_HANDLE_VALUE;
        ~HandleGuard() { if (h != INVALID_HANDLE_VALUE && h != nullptr) CloseHandle(h); }
    };
    auto win_err = [](DWORD code) { return std::error_code(int(code), std::system_category()).message(); };

    HandleGuard h_in{CreateFileW(input.c_str(), GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                 &sa, OPEN_EXISTING,
                                 FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr)};
    if (h_in.h == INVALID_HANDLE_VALUE)
        throw std::runtime_error("cannot open input " + path_utf8(input) + ": " + win_err(GetLastError()));

    HandleGuard h_log{CreateFileW(log.c_str(), GENERIC_WRITE,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr)};
    if (h_log.h == INVALID_HANDLE_VALUE)
        throw std::runtime_error("cannot open log " + path_utf8(log) + ": " + win_err(GetLastError()));

    HandleGuard h_out;
    HANDLE out_handle = h_log.h;
    if (!output.empty()) {
        h_out.h = CreateFileW(output.c_str(), GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              &sa, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_out.h == INVALID_HANDLE_VALUE)
            throw std::runtime_error("cannot open output " + path_utf8(output) + ": " + win_err(GetLastError()));
        out_handle = h_out.h;
    }

    std::wstring env_block;
    void *env_ptr = nullptr;
    if (extra_env && !extra_env->empty()) {
        std::vector<std::pair<std::wstring, std::wstring>> overrides;
        overrides.reserve(extra_env->size());
        for (const auto &kv : *extra_env)
            overrides.emplace_back(utf8_to_wide(kv.first), utf8_to_wide(kv.second));
        auto matches_override = [&](const wchar_t *entry) {
            const wchar_t *eq = std::wcschr(entry, L'=');
            if (!eq || eq == entry) return false;
            const int klen = int(eq - entry);
            for (const auto &ov : overrides) {
                if (int(ov.first.size()) == klen &&
                    CompareStringOrdinal(entry, klen, ov.first.c_str(), klen, TRUE) == CSTR_EQUAL)
                    return true;
            }
            return false;
        };
        if (LPWCH raw_env = GetEnvironmentStringsW()) {
            for (const wchar_t *p = raw_env; *p; p += std::wcslen(p) + 1) {
                if (!matches_override(p)) {
                    env_block.append(p);
                    env_block.push_back(L'\0');
                }
            }
            FreeEnvironmentStringsW(raw_env);
        }
        for (const auto &ov : overrides) {
            if (!ov.second.empty()) {
                env_block.append(ov.first);
                env_block.push_back(L'=');
                env_block.append(ov.second);
                env_block.push_back(L'\0');
            }
        }
        env_block.push_back(L'\0');
        env_ptr = env_block.data();
    }

    HANDLE inherit_list[3];
    DWORD inherit_count = 0;
    inherit_list[inherit_count++] = h_in.h;
    inherit_list[inherit_count++] = h_log.h;
    if (out_handle != h_log.h) inherit_list[inherit_count++] = out_handle;

    SIZE_T attr_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    std::vector<unsigned char> attr_buf(attr_size);
    auto *attr_list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
    if (!InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size))
        throw std::runtime_error("cannot initialize process attributes: " + win_err(GetLastError()));
    struct AttrGuard {
        LPPROC_THREAD_ATTRIBUTE_LIST list;
        ~AttrGuard() { DeleteProcThreadAttributeList(list); }
    } attr_guard{attr_list};
    if (!UpdateProcThreadAttribute(attr_list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   inherit_list, inherit_count * sizeof(HANDLE), nullptr, nullptr))
        throw std::runtime_error("cannot set handle list: " + win_err(GetLastError()));

    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = h_in.h;
    si.StartupInfo.hStdOutput = out_handle;
    si.StartupInfo.hStdError = h_log.h;
    si.lpAttributeList = attr_list;

    PROCESS_INFORMATION pi{};
    // Do not set CREATE_NO_WINDOW here: stdout/stderr are already redirected
    // via STARTF_USESTDHANDLES, and CREATE_NO_WINDOW spawns a headless conhost
    // per child process (+7 ms per timed CLI invocation on Windows).
    const DWORD flags_create = EXTENDED_STARTUPINFO_PRESENT |
                               (env_ptr ? CREATE_UNICODE_ENVIRONMENT : 0u);
    auto start = Clock::now();
    if (!CreateProcessW(app.c_str(), cmdline.data(), nullptr, nullptr, TRUE,
                        flags_create, env_ptr, nullptr, &si.StartupInfo, &pi)) {
        const DWORD err = GetLastError();
        throw std::runtime_error(cmd.front() + " " + flags(cmd) + " (spawn failed) " + win_err(err));
    }
    CloseHandle(pi.hThread);
    HandleGuard h_proc{pi.hProcess};
    // Close parent copies of stdio handles before reading log after exit.
    h_in.~HandleGuard(); h_in.h = INVALID_HANDLE_VALUE;
    h_out.~HandleGuard(); h_out.h = INVALID_HANDLE_VALUE;
    h_log.~HandleGuard(); h_log.h = INVALID_HANDLE_VALUE;

    for (;;) {
        if (stop) TerminateProcess(h_proc.h, 130);
        const DWORD wr = WaitForSingleObject(h_proc.h, 25);
        if (wr == WAIT_OBJECT_0) break;
        if (wr != WAIT_TIMEOUT)
            throw std::runtime_error("wait failed: " + win_err(GetLastError()));
    }
    const double elapsed = since(start);
    DWORD exit_code = 0;
    GetExitCodeProcess(h_proc.h, &exit_code);
    PROCESS_MEMORY_COUNTERS pmc{};
    double rss = 0.0;
    if (GetProcessMemoryInfo(h_proc.h, &pmc, sizeof(pmc)))
        rss = double(pmc.PeakWorkingSetSize) / double(MiB);
    poll(stop);

    std::ifstream stream(log, std::ios::binary);
    char buf[1024];
    stream.read(buf, sizeof buf);
    std::string message(buf, size_t(stream.gcount()));
    if (exit_code != 0) {
        throw std::runtime_error(cmd.front() + " " + flags(cmd) + " (exit " +
                                 std::to_string(exit_code) + ") " + message);
    }
    message.resize(std::min(message.size(), message.find_first_of("\r\n")));
    return {elapsed, rss, message};
}
#else
// Regular-file descriptors on both sides. Uses posix_spawn so large parent
// RSS or an active CUDA context never incur fork() page-table copy overhead.
Process launch(const Args &cmd, const fs::path &input, const fs::path &output,
               const fs::path &log, const std::atomic<int> &stop,
               const std::vector<std::pair<std::string, std::string>> *extra_env = nullptr) {
    std::vector<char *> argv;
    for (auto &arg : cmd) argv.push_back(const_cast<char *>(arg.c_str()));
    argv.push_back(nullptr);
    poll(stop);
    posix_spawn_file_actions_t actions;
    if (int rc = posix_spawn_file_actions_init(&actions))
        throw std::runtime_error(std::strerror(rc));
    struct ActionsGuard {
        posix_spawn_file_actions_t *a;
        ~ActionsGuard() { posix_spawn_file_actions_destroy(a); }
    } actions_guard{&actions};
    auto add_check = [&](int rc) {
        if (rc) throw std::runtime_error(std::strerror(rc));
    };
    add_check(posix_spawn_file_actions_addopen(&actions, 2, log.c_str(),
                                               O_WRONLY | O_CREAT | O_TRUNC, 0600));
    add_check(posix_spawn_file_actions_addopen(&actions, 0, input.c_str(),
                                               O_RDONLY | O_NOFOLLOW | O_NONBLOCK, 0));
    if (output.empty()) {
        add_check(posix_spawn_file_actions_adddup2(&actions, 2, 1));
    } else {
        add_check(posix_spawn_file_actions_addopen(&actions, 1, output.c_str(),
                                                   O_WRONLY | O_CREAT | O_EXCL, 0600));
    }
#ifdef __APPLE__
    char **base_envp = *_NSGetEnviron();
#else
    char **base_envp = environ;
#endif
    std::vector<std::string> owned_env;
    std::vector<char *> custom_envp;
    char **envp = base_envp;
    if (extra_env && !extra_env->empty()) {
        auto matches_override = [&](const char *entry) {
            const char *eq = std::strchr(entry, '=');
            const size_t klen = eq ? size_t(eq - entry) : std::strlen(entry);
            for (const auto &kv : *extra_env)
                if (kv.first.size() == klen && std::memcmp(entry, kv.first.data(), klen) == 0)
                    return true;
            return false;
        };
        if (base_envp) {
            for (char **p = base_envp; *p; ++p)
                if (!matches_override(*p)) owned_env.emplace_back(*p);
        }
        for (const auto &kv : *extra_env)
            if (!kv.second.empty()) owned_env.push_back(kv.first + "=" + kv.second);
        custom_envp.reserve(owned_env.size() + 1);
        for (auto &s : owned_env) custom_envp.push_back(s.data());
        custom_envp.push_back(nullptr);
        envp = custom_envp.data();
    }
    auto start = Clock::now();
    pid_t child = 0;
    if (int rc = posix_spawnp(&child, argv[0], &actions, nullptr, argv.data(), envp)) {
        std::string msg = (rc == ENOENT || rc == EACCES)
            ? std::string("cannot execute tool (") + std::strerror(rc) + ")"
            : std::string(std::strerror(rc));
        throw std::runtime_error(cmd.front() + " " + flags(cmd) + " (spawn failed) " + msg);
    }
    int status;
    rusage usage{};
    for (;;) {
        if (stop) kill(child, SIGKILL);
        if (wait4(child, &status, 0, &usage) == child) break;
        if (errno != EINTR) throw std::runtime_error(std::strerror(errno));
    }
    double elapsed = since(start);
    poll(stop);
    std::ifstream stream(log);
    char buf[1024];
    stream.read(buf, sizeof buf);
    std::string message(buf, stream.gcount());
    if (!WIFEXITED(status) || WEXITSTATUS(status)) {
        std::string reason = WIFSIGNALED(status) ? "signal " + std::to_string(WTERMSIG(status))
                                               : "exit " + std::to_string(WEXITSTATUS(status));
        if (message.empty() && WIFEXITED(status)) {
            if (WEXITSTATUS(status) == 126) message = "cannot redirect files, check permissions and TMPDIR";
            if (WEXITSTATUS(status) == 127) message = "cannot execute tool";
        }
        throw std::runtime_error(cmd.front() + " " + flags(cmd) + " (" + reason + ") " + message);
    }
    message.resize(std::min(message.size(), message.find_first_of("\r\n")));
#ifdef __APPLE__
    return {elapsed, double(usage.ru_maxrss) / MiB, message};
#else
    return {elapsed, usage.ru_maxrss / 1024., message};
#endif
}
#endif

void verify(const Input &file, const fs::path &restored, const std::atomic<int> &stop) {
    std::ifstream a(file.path, std::ios::binary), b(restored, std::ios::binary);
    char x[65536], y[65536];
    uint64_t count = 0;
    do {
        poll(stop);
        a.read(x, sizeof x);
        b.read(y, sizeof y);
        if (a.gcount() != b.gcount() || std::memcmp(x, y, a.gcount()))
            throw std::runtime_error("restored bytes differ");
        count += a.gcount();
    } while (a && b);
    if (!a.eof() || !b.eof() || a.bad() || b.bad() || count != file.size)
        throw std::runtime_error("read failure or changed input size");
}

struct Tool {
    std::string name, command, version;
};
struct Trial {
    uint64_t bytes = 0;
    double enc = 0, dec = 0, enc_peak = 0, dec_peak = 0;
    void add(const Trial &t) {
        bytes += t.bytes;
        enc += t.enc;
        dec += t.dec;
        enc_peak = std::max(enc_peak, t.enc_peak);
        dec_peak = std::max(dec_peak, t.dec_peak);
    }
};
struct Entry {
    std::string codec;
    Args encode, decode;
    std::vector<Trial> passes;
    std::array<std::vector<Trial>, 3> details;
    std::string label() const {
        return codec + " " + (codec == "fulgur" ? encode[3] : encode[1]);
    }
};

Trial summary(const std::vector<Trial> &passes) {
    Trial result;
    auto median = [&](auto field) {
        std::vector<double> v;
        v.reserve(passes.size());
        for (auto &p : passes) v.push_back(p.*field);
        return median_value(v);
    };
    for (auto &p : passes) {
        result.enc_peak = std::max(result.enc_peak, p.enc_peak);
        result.dec_peak = std::max(result.dec_peak, p.dec_peak);
    }
    result.bytes = passes.front().bytes;
    result.enc = median(&Trial::enc);
    result.dec = median(&Trial::dec);
    return result;
}

Trial run_cli_roundtrip(const Args &enc_cmd, const Args &dec_cmd, const Input &file,
                        const fs::path &archive, const fs::path &restored, const fs::path &log,
                        const std::atomic<int> &stop,
                        const std::vector<std::pair<std::string, std::string>> *env_override = nullptr) {
    std::error_code ec;
    fs::remove(archive, ec);
    fs::remove(restored, ec);
    const auto enc = launch(enc_cmd, file.path, archive, log, stop, env_override);
    const uint64_t bytes = fs::file_size(archive);
    const auto dec = launch(dec_cmd, archive, restored, log, stop, env_override);
    verify(file, restored, stop);
    fs::remove(archive, ec);
    fs::remove(restored, ec);
    if (!bytes || enc.seconds <= 0 || dec.seconds <= 0)
        throw std::runtime_error("invalid timing or empty output");
    return Trial{bytes, enc.seconds, dec.seconds, enc.rss, dec.rss};
}

void measure(std::vector<Entry> &rows, const std::vector<Input> &files, const Options &opt,
             const fs::path &dir, const std::atomic<int> &stop) {
    const auto archive = dir / "compressed", restored = dir / "restored", log = dir / "log";
    int runs = opt.runs ? opt.runs : 3;
    for (int n = 0; n < runs; ++n) {
        for (auto &row : rows) row.passes.emplace_back();
        for (size_t i = 0; i < files.size(); ++i) {
            const auto &file = files[i];
            for (auto &row : rows) {
                try {
                    const Trial t = run_cli_roundtrip(row.encode, row.decode, file,
                                                      archive, restored, log, stop);
                    row.passes.back().add(t);
                    if (opt.inputs.empty()) row.details[i].push_back(t);
                } catch (const std::exception &e) {
                    throw std::runtime_error("FAIL " + row.label() + " on " + path_utf8(file.path) + ": " + e.what());
                }
            }
        }
        for (auto &row : rows) {
            auto &p = row.passes.back();
            if (!n && !opt.runs && p.enc + p.dec > 5) runs = 1;
        }
    }
}

const char *cli_boundary(const Options &opt, bool warmed) {
    if (opt.cold)
        return "Cold CLI per file and direction (--no-gpu-session), regular-file stdin/stdout, "
               "temp I/O, no warm-up, decimal MB/s, byte-verified restore";
    if (warmed)
        return "Warm GPU-session CLI per file and direction (pre-warmed), regular-file stdin/stdout, "
               "temp I/O, decimal MB/s, byte-verified restore";
    return "Fresh CLI per file and direction, regular-file stdin/stdout, temp I/O, "
           "no warm-up, decimal MB/s, byte-verified restore";
}

void show_cli(const Report &r, const std::vector<Tool> &tools, const std::vector<Entry> &rows,
              size_t files, uint64_t raw, bool warmed, std::ostream &out, bool json_mode) {
    auto &roots = r.opt.inputs;
    auto dataset = roots.empty() ? std::string("corpus v1") : roots.front();
    const char *boundary = cli_boundary(r.opt, warmed);
    if (json_mode) {
        out << std::setprecision(12) << std::boolalpha
            << R"({"schema":1,"boundary":)" << quote(boundary)
            << R"(,"dataset":{"path":)" << quote(dataset) << R"(,"paths":[)";
        for (auto &path : roots) out << (&path == &roots.front() ? "" : ",") << quote(path);
        out << R"(],"files":)" << files << R"(,"total_bytes":)" << raw << R"(},"tools":[)";
        for (auto &tool : tools) {
            if (&tool != &tools.front()) out << ',';
            out << R"({"name":)" << quote(tool.name) << R"(,"version":)" << quote(tool.version)
                << R"(,"found":)" << !tool.command.empty() << R"(,"command":)" << quote(tool.command) << '}';
        }
        out << R"(],"skipped_tools":[)";
        for (auto &name : r.skipped) out << (&name == &r.skipped.front() ? "" : ",") << quote(name);
        out << R"(],"results":[)";
    } else {
        out << boundary << "\n" << files << (files == 1 ? " file, " : " files, ") << raw << " bytes, "
            << rows.front().passes.size() << " measured pass(es), median wall times\n";
        for (auto &tool : tools)
            if (!tool.command.empty()) out << tool.name << "  " << tool.version << '\n';
        for (auto &row : rows) out << row.codec << " " << flags(row.encode) << "  / restore " << flags(row.decode) << '\n';
    }
    auto table = [&](int k, uint64_t size) {
        std::vector<Trial> data;
        size_t width = 12;
        for (auto &row : rows) {
            data.push_back(summary(k < 0 ? row.passes : row.details[k]));
            width = std::max(width, row.label().size());
        }
        if (!json_mode)
            out << '\n' << std::left << std::setw(width) << (k < 0 ? "Total" : r.corpus[k].name)
                << std::right << "        Bytes  Stored   Ratio   Enc MB/s   Dec MB/s     Enc s     Dec s  Peak MiB E/D\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            auto &row = rows[i];
            auto &t = data[i];
            double pct = 100. * t.bytes / size, ratio = double(size) / t.bytes;
            double enc = size / t.enc / 1e6, dec = size / t.dec / 1e6;
            if (json_mode) {
                if (i) out << ',';
                out << R"({"codec":)" << quote(row.codec) << R"(,"flags":)" << quote(flags(row.encode))
                    << R"(,"decode_flags":)" << quote(flags(row.decode))
                    << R"(,"compressed_bytes":)" << t.bytes << R"(,"stored_pct":)" << pct
                    << R"(,"ratio":)" << ratio << R"(,"encode_s":)" << t.enc
                    << R"(,"encode_mb_s":)" << enc << R"(,"decode_s":)" << t.dec
                    << R"(,"decode_mb_s":)" << dec << R"(,"encode_peak_rss_mib":)" << t.enc_peak
                    << R"(,"decode_peak_rss_mib":)" << t.dec_peak << R"(,"verified":true,"runs":)"
                    << row.passes.size() << '}';
            } else {
                std::ostringstream row_out;
                row_out << std::left << std::setw(width) << row.label() << std::right
                    << std::setw(13) << t.bytes << std::fixed << std::setprecision(1)
                    << std::setw(7) << pct << '%' << std::setprecision(2) << std::setw(7) << ratio << 'x'
                    << std::setw(11) << enc << std::setw(11) << dec << std::setprecision(5)
                    << std::setw(10) << t.enc << std::setw(10) << t.dec << std::setprecision(1)
                    << std::setw(7) << t.enc_peak << '/' << std::setw(6) << t.dec_peak << "  OK";
                const std::string plain = row_out.str();
                const auto &s = bench_out_style;
                if (bench_out_caps.color != fg_term::Tier::plain && row.codec == "fulgur") {
                    out << s.bold << s.accent << row.label() << s.reset << s.bold
                        << plain.substr(row.label().size()) << s.reset << '\n';
                } else {
                    out << plain << '\n';
                }
            }
        }
        if (!json_mode && k < 0 && rows.size() > 1) {
            auto stored_pct = [&](size_t i) { return 100.0 * double(data[i].bytes) / double(size); };
            auto speed_mb = [&](size_t i, bool encode) {
                const double seconds = encode ? data[i].enc : data[i].dec;
                return seconds > 0 ? double(size) / seconds / 1e6 : 0.0;
            };
            auto best_other = [&](size_t own, auto better) -> std::optional<size_t> {
                std::optional<size_t> best;
                for (size_t i = 0; i < rows.size(); ++i) {
                    if (i == own || rows[i].codec == rows[own].codec) continue;
                    if (!best || better(i, *best)) best = i;
                }
                return best;
            };
            size_t best_store = 0, best_encode = 0, best_restore = 0;
            for (size_t i = 1; i < rows.size(); ++i) {
                if (stored_pct(i) < stored_pct(best_store)) best_store = i;
                if (speed_mb(i, true) > speed_mb(best_encode, true)) best_encode = i;
                if (speed_mb(i, false) > speed_mb(best_restore, false)) best_restore = i;
            }
            const std::string times = unicode_glyphs(bench_out_glyphs) ? "\xc3\x97" : "x";
            out << "\n" << std::left << std::setw(16) << "smallest" << " "
                << std::setw(15) << rows[best_store].label()
                << std::right << std::fixed << std::setprecision(1) << stored_pct(best_store) << '%';
            if (const auto other = best_other(best_store, [&](size_t a, size_t b) {
                    return data[a].bytes < data[b].bytes; })) {
                out << "   (" << rows[*other].label() << " +"
                    << (stored_pct(*other) - stored_pct(best_store)) << " pts)";
            }
            out << "\n" << std::left << std::setw(16) << "fastest encode" << " "
                << std::setw(15) << rows[best_encode].label()
                << "  " << comma_uint(static_cast<uint64_t>(
                       std::llround(speed_mb(best_encode, true)))) << " MB/s"
                << "\n" << std::setw(16) << "fastest restore" << " "
                << std::setw(15) << rows[best_restore].label()
                << "  " << comma_uint(static_cast<uint64_t>(
                       std::llround(speed_mb(best_restore, false)))) << " MB/s";
            if (const auto other = best_other(best_restore, [&](size_t a, size_t b) {
                    return speed_mb(a, false) > speed_mb(b, false); })) {
                const double other_speed = speed_mb(*other, false);
                if (other_speed > 0)
                    out << "   (" << std::fixed << std::setprecision(2)
                        << speed_mb(best_restore, false) / other_speed << times << " "
                        << rows[*other].label() << ")";
            }
            out << '\n';
        }
    };
    table(-1, raw);
    if (json_mode) out << R"(],"workloads":[)";
    if (roots.empty()) {
        for (int k = 0; k < 3; ++k) {
            if (json_mode) out << (k ? "," : "") << R"({"name":)" << quote(r.corpus[k].name) << R"(,"results":[)";
            table(k, raw / 3);
            if (json_mode) out << "]}";
        }
    }
    if (json_mode) out << "],\"verified\":true}\n";
}

std::string probe_tool_version(const std::string &cmd, const std::filesystem::path &log,
                               const std::atomic<int> &stop,
                               const std::vector<std::pair<std::string, std::string>> *env = nullptr) {
    try {
        return launch({cmd, "--version"}, null_device_path(), {}, log, stop, env).message;
    } catch (const std::exception &e) {
        if (stop) throw;
        const std::string msg = e.what();
        const auto bb = msg.find("BusyBox ");
        if (bb != std::string::npos) {
            const auto nl = msg.find('\n', bb);
            return msg.substr(bb, nl == std::string::npos ? std::string::npos : nl - bb);
        }
    }
    try {
        return launch({cmd, "-V"}, null_device_path(), {}, log, stop, env).message;
    } catch (...) {
        if (stop) throw;
    }
    return "unknown";
}

void compare(Report &r, std::string self, const std::atomic<int> &stop) {
    const auto &o = r.opt;
    auto files = collect(o.inputs, o.quiet, stop);
    // Keep environment-supplied peer defaults out of the displayed commands.
    for (auto key : {"XZ_OPT", "XZ_DEFAULTS", "ZSTD_CLEVEL", "ZSTD_NBTHREADS", "LZ4_CLEVEL", "GZIP"}) {
#ifdef _WIN32
        _putenv_s(key, "");
#else
        unsetenv(key);
#endif
    }
    Scratch scratch;
    fs::path dir(scratch.dir);
    if (o.inputs.empty()) {
        size_t size = (o.extended ? 32 : 24) * MiB + 317;
        for (unsigned k = 0; k < r.corpus.size(); ++k) {
            auto &w = r.corpus[k];
            generate(w, size, k, stop);
            files.push_back({dir / w.name, size});
            std::ofstream f(files.back().path, std::ios::binary);
            f.write(reinterpret_cast<const char *>(w.data.data()), size);
            f.close();
            if (!f) throw std::runtime_error("cannot write corpus in " + path_utf8(scratch.dir));
            Bytes{}.swap(w.data);
        }
    }
    uint64_t raw = 0;
    for (auto &file : files) {
        if (file.size > UINT64_MAX - raw) throw std::invalid_argument("dataset too large");
        raw += file.size;
    }
    if (!raw) throw std::invalid_argument("empty dataset: supply readable files with data");
    self = resolve_self_exe(self);
    std::vector<Tool> tools{{"fulgur", self, fg_version_string()}};
    std::vector<Entry> rows;
    for (int level = 1; level <= FG_EXTREME; ++level) {
        if (!levels[level][0]) continue;
        if (o.level ? level != o.level : !o.extended && level > FG_HIGH) continue;
        Args enc{self, "-c", "--level", levels[level], "--backend",
                 o.backend == FG_BACKEND_AUTO ? "auto" : o.backend == FG_BACKEND_CPU ? "cpu" : "cuda"};
        if (o.device >= 0) enc.insert(enc.end(), {"--device", std::to_string(o.device)});
        if (o.cold) enc.emplace_back("--no-gpu-session");
        else if (o.warm) enc.emplace_back("--gpu-session");
        rows.push_back({"fulgur", enc, {self, "-d", "-c", "--backend", "cpu"}, {}, {}});
    }
    for (auto &name : o.peers) {
        auto cmd = command_path(name);
        tools.push_back({name, cmd, {}});
        if (cmd.empty()) {
            if (!o.quiet) std::cerr << name << " not found (skipped)\n";
            r.skipped.push_back(name);
            continue;
        }
        tools.back().version = probe_tool_version(cmd, dir / "log", stop);
        Args dec{cmd, "-d", "-c"};
        if (name == "lz4") rows.push_back({name, {cmd, "-1", "-c"}, dec, {}, {}});
        else if (name == "gzip") rows.push_back({name, {cmd, "-6", "-c"}, dec, {}, {}});
        else {
            rows.push_back({name, {cmd, name == "xz" ? "-6" : "-3", "-T0", "-c"}, dec, {}, {}});
            if (name == "zstd" && (o.level == FG_EXTREME || (!o.level && o.extended)))
                rows.push_back({name, {cmd, "-19", "-T0", "-c"}, dec, {}, {}});
        }
    }
    if (!o.peers.empty() && r.skipped.size() == o.peers.size())
        throw std::runtime_error("install a requested comparison tool in PATH");
    bool warmed = false;
#if (defined(__linux__) || defined(_WIN32)) && defined(FG_CUDA)
    if (o.warm && o.backend != FG_BACKEND_CPU) {
        Args warm_cmd{self, "gpu", "warm"};
        if (o.device >= 0) warm_cmd.insert(warm_cmd.end(), {"--device", std::to_string(o.device)});
        try {
            launch(warm_cmd, null_device_path(), {}, dir / "log", stop);
            warmed = true;
        } catch (const std::exception &) {
            if (o.backend == FG_BACKEND_CUDA || o.device >= 0) throw;
        }
    }
#endif
    measure(rows, files, o, dir, stop);
    poll(stop);
    if (!o.save_path.empty()) {
        std::ofstream sf(bench_path(o.save_path), std::ios::binary | std::ios::trunc);
        if (!sf) throw std::runtime_error("cannot write " + o.save_path);
        show_cli(r, tools, rows, files.size(), raw, warmed, sf, true);
        sf.flush();
        if (!sf) throw std::runtime_error("cannot write " + o.save_path);
    }
    show_cli(r, tools, rows, files.size(), raw, warmed, std::cout, o.json);
}
std::string quote(const std::string &text);
std::string metric(uint64_t n);
void write_build_features_json(std::ostream &out);
void present(const Report &r);
void write_json(const Report &r, std::ostream &out);
#include "bench_full.h"
#include "bench_compare.h"
} // namespace

int run(const std::vector<std::string> &args, const std::atomic<int> &stop) {
    auto start = Clock::now();
    try {
        Options opt = parse(args);
        bench_out_caps = fg_term::detect(stdout, opt.color, false, opt.json, false);
        bench_out_style = fg_term::style(bench_out_caps);
        bench_out_glyphs = fg_term::glyphs(bench_out_caps);
        bench_err_caps = fg_term::detect(stderr, opt.color, opt.quiet, opt.json, false);
        bench_err_style = fg_term::style(bench_err_caps);
        bench_err_glyphs = fg_term::glyphs(bench_err_caps);
        if (opt.help) {
            const auto &s = bench_out_style;
            if (*s.accent) {
                const char *end = std::strchr(usage, '\n');
                std::printf("%s%.*s%s%s\n", s.accent, int(end - usage), usage, s.reset,
                            end + 1);
            } else {
                std::fputs(usage, stdout);
            }
            return 0;
        }
        if (!opt.compare_base.empty()) {
            const int rc = run_compare_reports(opt.compare_base, opt.compare_cand, opt.json);
            std::cout.flush();
            if (!std::cout || std::fflush(stdout)) throw std::runtime_error("cannot write results");
            return rc;
        }
        if (opt.full) {
            FullReport fr;
            fr.opt = std::move(opt);
            execute_full(fr, args.empty() ? std::string() : args.front(), stop, start);
            fr.rss = peak_rss();
            fr.elapsed = since(start);
            if (!fr.opt.save_path.empty()) {
                std::ofstream sf(bench_path(fr.opt.save_path), std::ios::binary | std::ios::trunc);
                if (!sf) throw std::runtime_error("cannot write " + fr.opt.save_path);
                write_json_full(fr, sf);
                sf.flush();
                if (!sf) throw std::runtime_error("cannot write " + fr.opt.save_path);
            }
            if (fr.opt.json) write_json_full(fr, std::cout);
            else present_full(fr);
        } else if (!opt.duration) {
            Report r;
            r.opt = std::move(opt);
            compare(r, args.front(), stop);
        } else {
            Report r;
            r.opt = std::move(opt);
            execute(r, stop, start);
            r.rss = peak_rss();
            r.elapsed = since(start);
            if (!r.opt.save_path.empty()) {
                std::ofstream sf(bench_path(r.opt.save_path), std::ios::binary | std::ios::trunc);
                if (!sf) throw std::runtime_error("cannot write " + r.opt.save_path);
                write_json(r, sf);
                sf.flush();
                if (!sf) throw std::runtime_error("cannot write " + r.opt.save_path);
            }
            if (r.opt.json) write_json(r, std::cout);
            else present(r);
        }
        std::cout.flush();
        if (!std::cout || std::fflush(stdout)) throw std::runtime_error("cannot write results");
        return 0;
    } catch (const std::invalid_argument &e) {
        std::fprintf(stderr, "fulgur bench: %serror:%s %s. See fulgur bench --help.\n",
                     bench_err_style.error, bench_err_style.reset, e.what());
        return 2;
    } catch (const std::exception &e) {
        if (stop) {
            std::fputs("\nfulgur bench: interrupted\n", stderr);
            return stop == SIGTERM ? 143 : 130;
        }
        std::fprintf(stderr, "fulgur bench: %serror:%s %s\n",
                     bench_err_style.error, bench_err_style.reset, e.what());
        return 1;
    }
}
namespace {
std::string quote(const std::string &text) {
    return "\"" + fg_cli::json_escape(text) + "\"";
}
std::string metric(uint64_t n) { return n ? std::to_string(n) : "null"; }
void write_build_features_json(std::ostream &out) {
    out << R"({"cpu":true)"
#ifdef FG_CUDA
        << ",\"cuda\":true"
#else
        << ",\"cuda\":false"
#endif
#ifdef FG_CUDA_DEVICE_API
        << ",\"device_api\":true"
#else
        << ",\"device_api\":false"
#endif
#ifdef FG_BWT
        << ",\"cuda_extreme\":true"
#else
        << ",\"cuda_extreme\":false"
#endif
        << ",\"cpu_v10\":true"
#ifdef FG_CUDA
        << ",\"cuda_v12\":true,\"cuda_v19\":true}"
#else
        << ",\"cuda_v12\":false,\"cuda_v19\":false}"
#endif
        ;
}
void write_json(const Report &r, std::ostream &out) {
    const auto &s = r.sys;
    const auto &g = r.gpu;
    out << std::setprecision(12) << std::boolalpha
        << R"({"schema":1,"version":)" << quote(fg_version_string()) << R"(,"build":)";
    write_build_features_json(out);
    out << R"(,"corpus_version":1,"profile":)" << quote(r.opt.extended ? "extended" : "standard")
        << ",\"target_s\":" << r.opt.duration << ",\"generation_s\":" << r.generation
        << ",\"system\":{\"os\":" << quote(s.os) << ",\"arch\":" << quote(s.arch)
        << ",\"cpu\":" << quote(s.cpu) << ",\"cores\":" << metric(s.cores)
        << ",\"logical\":" << metric(s.logical) << ",\"affinity\":" << metric(s.available)
        << ",\"ram_bytes\":" << metric(s.ram) << ",\"available_bytes\":" << metric(s.free_ram)
        << ",\"peak_rss_bytes\":" << metric(r.rss) << "},\"cuda\":{\"driver\":" << metric(g.driver)
        << ",\"runtime\":" << metric(g.runtime) << ",\"discovery_init_s\":" << g.init;
    if (!g.model.empty())
        out << ",\"device\":" << g.device << ",\"model\":" << quote(g.model)
            << ",\"compute\":\"" << g.major << "." << g.minor << "\",\"vram_bytes\":" << g.total
            << ",\"device_buffers_bytes\":" << g.buffers << ",\"initial_free_bytes\":" << g.initial_free
            << ",\"max_observed_free_drop_bytes\":" << g.largest_drop;
    out << "},\"workloads\":[";
    for (auto &w : r.corpus) {
        if (&w != &r.corpus.front()) out << ',';
        out << "{\"name\":" << quote(w.name) << ",\"input_bytes\":" << w.data.size()
            << ",\"seed\":" << w.seed << ",\"fnv1a64\":\"" << std::hex << w.fingerprint << std::dec << "\"}";
    }
    out << "],\"rows\":[";
    auto pass = [&](const Pass &p) {
        out << '[';
        for (auto &v : p) {
            if (&v != &p.front()) out << ',';
            out << "{\"stored_bytes\":" << v.bytes << ",\"encode_s\":" << v.encode
                << ",\"decode_s\":" << v.decode;
            if (v.device_decode)
                out << ",\"device_decode_s\":" << v.device_decode
                    << ",\"device_decode_event_s\":" << v.decode_event;
            if (v.sdk_decode)
                out << ",\"cuda_sdk_decode_s\":" << v.sdk_decode << ",\"cuda_sdk_decode_backend\":"
                    << quote(v.sdk_backend == FG_BACKEND_CUDA ? "CUDA" : "CPU");
            if (v.event) out << ",\"cuda_event_s\":" << v.event;
            out << ",\"verified\":true}";
        }
        out << ']';
    };
    for (auto &row : r.results) {
        if (&row != &r.results.front()) out << ',';
        const auto t = totals(r, row);
        const auto j = row.job;
        out << "{\"backend\":" << quote(j.name()) << ",\"preset\":" << quote(levels[j.level])
            << ",\"path\":" << quote(paths[j.path]) << ",\"checked\":" << (j.path == Checked)
            << ",\"decoder\":\"CPU\",\"create_s\":" << row.creation
            << ",\"count\":" << row.samples.size() << ",\"input_bytes\":" << t.raw
            << ",\"stored_bytes\":" << t.stored << ",\"ratio\":" << double(t.raw) / t.stored
            << ",\"stored_pct\":" << 100. * t.stored / t.raw << ",\"encode_mb_s\":" << t.encode()
            << ",\"decode_mb_s\":" << t.decode();
        if (j.path == Device) {
            out << ",\"queues\":2,\"device_decoder_create_s\":" << row.decoder_creation
                << ",\"device_decode_mb_s\":" << t.gpu_decode();
            if (row.samples.size() >= 3) out << ",\"device_decode_mad_pct\":" << t.gpu_mad;
        }
        if (t.sdk_calls) {
            out << ",\"cuda_sdk_decoder_create_s\":" << row.decoder_creation
                << ",\"cuda_sdk_decode_mb_s\":" << t.sdk_decode()
                << ",\"cuda_sdk_gpu_calls\":" << t.sdk_gpu_calls;
            if (row.samples.size() >= 3) out << ",\"cuda_sdk_decode_mad_pct\":" << t.sdk_mad;
        }
        if (row.samples.size() >= 3)
            out << ",\"encode_mad_pct\":" << t.enc_mad << ",\"decode_mad_pct\":" << t.dec_mad;
        if (auto x = speedup(r, row, t)) out << ",\"encode_vs_cpu\":" << x;
        out << ",\"warmup\":";
        pass(row.warmup);
        out << ",\"samples\":[";
        for (auto &p : row.samples) {
            if (&p != &row.samples.front()) out << ',';
            pass(p);
        }
        out << "]}";
    }
    out << "],\"skipped\":[";
    for (auto &item : r.skipped) {
        if (&item != &r.skipped.front()) out << ',';
        out << quote(item);
    }
    out << "],\"verified\":true,\"elapsed_s\":" << r.elapsed << "}\n";
}

void present(const Report &r) {
    const auto &sys = r.sys;
    const auto &gpu = r.gpu;
    const auto &s = bench_out_style;
    const auto &g = bench_out_glyphs;
    const std::string dot = std::string(" ") + g.dot + " ";
    const std::string times = unicode_glyphs(g) ? "\xc3\x97" : "x";
    const size_t size = r.corpus.front().data.size();
    char size_buf[32];
    std::snprintf(size_buf, sizeof size_buf, "%.1f MiB", double(size) / MiB);
    const std::string title = std::string("fulgur bench") + dot + fg_version_string() + dot +
        "corpus v1 " + (r.opt.extended ? "extended" : "standard") + dot +
        std::to_string(r.corpus.size()) + " " + times + " " + size_buf;
    std::printf("%s%s%s\n", s.bold, title.c_str(), s.reset);
    std::string cpu_line = "cpu  " + (sys.cpu.empty() ? std::string("unknown") : sys.cpu);
    if (sys.cores || sys.logical) {
        cpu_line += dot;
        if (sys.cores) cpu_line += std::to_string(sys.cores) + " cores";
        if (sys.cores && sys.logical) cpu_line += " / ";
        if (sys.logical) cpu_line += std::to_string(sys.logical) + " threads";
    }
    if (sys.ram) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.1f GiB", double(sys.ram) / 1024.0 / MiB);
        cpu_line += dot + buf;
        if (sys.free_ram) {
            std::snprintf(buf, sizeof buf, "(%.1f free)", double(sys.free_ram) / 1024.0 / MiB);
            cpu_line += " " + std::string(buf);
        }
    }
    std::printf("%s\n", cpu_line.c_str());
    if (!gpu.model.empty()) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "gpu  %s%s%.1f GiB%ssm_%d%d%sCUDA %s%sinit %.1f ms",
                      gpu.model.c_str(), dot.c_str(), double(gpu.total) / 1024.0 / MiB,
                      dot.c_str(), gpu.major, gpu.minor, dot.c_str(),
                      format_cuda_version(gpu.driver).c_str(),
                      dot.c_str(), gpu.init * 1000.0);
        std::printf("%s\n", buf);
    }
    const std::string cuda_header = std::string("cuda") + times;
    auto host_rate = [&](double mbps) {
        char buf[48];
        std::snprintf(buf, sizeof buf, "%s MB/s",
                      comma_uint(static_cast<uint64_t>(std::llround(mbps))).c_str());
        return std::string(buf);
    };
    auto device_rate = [&](double mbps) {
        char buf[48];
        if (mbps >= 1000.0)
            std::snprintf(buf, sizeof buf, "%.1f GB/s", mbps / 1000.0);
        else
            std::snprintf(buf, sizeof buf, "%s MB/s",
                          comma_uint(static_cast<uint64_t>(std::llround(mbps))).c_str());
        return std::string(buf);
    };
    const bool has_cpu = std::any_of(r.results.begin(), r.results.end(),
        [](const Result &row) { return row.job.backend == FG_BACKEND_CPU; });
    const bool has_cuda = std::any_of(r.results.begin(), r.results.end(),
        [](const Result &row) { return row.job.backend == FG_BACKEND_CUDA; });
    auto print_backend = [&](fg_backend backend) {
        if (has_cpu && has_cuda)
            std::printf("\n%s%s%s\n", s.bold, backend == FG_BACKEND_CPU ? "CPU" : "CUDA", s.reset);
        else
            std::putchar('\n');
        std::printf("%s%-10s%-11s%13s%13s%9s%8s%4s   %-16s%s%s\n", s.accent, "preset", "path",
                    "encode", "restore", "stored", "ratio", "n", "spread",
                    backend == FG_BACKEND_CUDA ? cuda_header.c_str() : "", s.reset);
        for (int l = 1; l <= FG_EXTREME; ++l) {
            if (!levels[l][0]) continue;
            bool first = true;
            for (int p = Buffer; p <= Device; ++p) {
                const Result *chosen = nullptr;
                for (const auto &row : r.results) {
                    if (row.job.backend == backend && int(row.job.level) == l && int(row.job.path) == p) {
                        chosen = &row;
                        break;
                    }
                }
                if (!chosen) continue;
                const auto t = totals(r, *chosen);
                char stored_buf[32], ratio_buf[32], spread_buf[48];
                std::snprintf(stored_buf, sizeof stored_buf, "%.1f%%", 100.0 * t.stored / t.raw);
                std::snprintf(ratio_buf, sizeof ratio_buf, "%.2f%s", double(t.raw) / t.stored,
                              times.c_str());
                if (chosen->samples.size() >= 3)
                    std::snprintf(spread_buf, sizeof spread_buf, "%.1f / %.1f%%",
                                  t.enc_mad, t.dec_mad);
                else
                    std::snprintf(spread_buf, sizeof spread_buf, "low count");
                const double encode = t.encode();
                const double restore = p == Device ? t.gpu_decode() : t.decode();
                const std::string encode_text = p == Device ? device_rate(encode) : host_rate(encode);
                const std::string restore_text = p == Device ? device_rate(restore) : host_rate(restore);
                std::string preset_padded = first ? levels[l] : "";
                while (preset_padded.size() < 10) preset_padded += ' ';
                const std::string preset_text = (first && *s.accent)
                    ? std::string(s.accent) + preset_padded + s.reset : preset_padded;
                std::string cuda_text;
                if (auto x = speedup(r, *chosen, t)) {
                    char buf[32];
                    std::snprintf(buf, sizeof buf, "%.2f%s", x, times.c_str());
                    cuda_text = buf;
                }
                std::printf("%s%-11s%13s%13s%9s%8s%4zu   %-16s%s\n", preset_text.c_str(),
                            paths[p], encode_text.c_str(), restore_text.c_str(), stored_buf,
                            ratio_buf, chosen->samples.size(), spread_buf, cuda_text.c_str());
                first = false;
            }
        }
    };
    if (has_cpu) print_backend(FG_BACKEND_CPU);
    if (has_cuda) print_backend(FG_BACKEND_CUDA);
    if (r.opt.verbose) {
        for (const auto &row : r.results) {
            const auto t = totals(r, row);
            const auto j = row.job;
            std::printf("\n  %s %s %s: create %.3f ms   first encode %.2f ms   decode %.2f ms\n",
                        j.name(), levels[j.level], paths[j.path], row.creation * 1000,
                        row.warmup[0].encode * 1000, row.warmup[0].decode * 1000);
            if (j.path == Device)
                std::printf("    GPU decode %.0f MB/s   first %.2f ms   decoder create %.3f ms\n",
                            t.gpu_decode(), row.warmup[0].device_decode * 1000,
                            row.decoder_creation * 1000);
            if (t.sdk_calls)
                std::printf("    CUDA SDK decode %.0f MB/s   GPU on %zu/%zu calls   create %.3f ms\n",
                            t.sdk_decode(), t.sdk_gpu_calls, t.sdk_calls,
                            row.decoder_creation * 1000);
            for (int k = 0; k < 3; ++k) {
                const auto a = totals(r, row, k);
                std::printf("    %-8s %s / %s MB/s   %.1f%% stored", r.corpus[k].name,
                            comma_uint(static_cast<uint64_t>(std::llround(a.encode()))).c_str(),
                            comma_uint(static_cast<uint64_t>(std::llround(a.decode()))).c_str(),
                            100.0 * a.stored / a.raw);
                if (j.path == Device) std::printf("   GPU decode %s MB/s",
                            comma_uint(static_cast<uint64_t>(std::llround(a.gpu_decode()))).c_str());
                if (a.sdk_calls) std::printf("   SDK %zu/%zu GPU",
                            a.sdk_gpu_calls, a.sdk_calls);
                std::putchar('\n');
            }
        }
    }
    for (const auto &reason : r.skipped) std::printf("Skipped  %s\n", reason.c_str());
    uint64_t roundtrips = 0;
    for (const auto &row : r.results) roundtrips += row.samples.size() * r.corpus.size();
    std::string footer;
    footer += s.ok;
    footer += g.ok;
    footer += s.reset;
    footer += ' ';
    footer += comma_uint(roundtrips) +
        (roundtrips == 1 ? " round trip verified" : " round trips verified");
    char sec_buf[32];
    std::snprintf(sec_buf, sizeof sec_buf, "%.1f s", r.elapsed);
    footer += s.dim + dot + s.reset + sec_buf;
    if (r.rss) {
        char rss_buf[48];
        std::snprintf(rss_buf, sizeof rss_buf, "peak RSS %.0f MiB", double(r.rss) / MiB);
        footer += s.dim + dot + s.reset + rss_buf;
    }
    if (gpu.buffers) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "device buffers %.0f MiB", double(gpu.buffers) / MiB);
        footer += s.dim + dot + s.reset + buf;
    }
    std::printf("\n%s\n", footer.c_str());
}
} // namespace
} // namespace fg_bench
