#include "benchmark.h"
#include "json_text.h"
#include "bench_corpus.h"
#include "bench_system.h"
#include "fulgur.h"
#ifdef FG_CUDA
#include <cuda_runtime_api.h>
#ifdef FG_CUDA_DEVICE_API
#include "fulgur_cuda.h"
#endif
#endif
#ifdef _WIN32
#include <io.h>
#else
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <cerrno>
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
#include <memory>
#include <numeric>
#include <sstream>

namespace fg_bench {
namespace {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
double since(Time t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
constexpr size_t MiB = 1u << 20;
constexpr const char *levels[] = {"", "fast", "balanced", "high", "max-ratio", "extreme"};
enum Path { Buffer, Checked, Device };
constexpr const char *paths[] = {"buffer", "checked", "device"};
struct Options {
    fg_backend backend = FG_BACKEND_AUTO;
    std::vector<std::string> inputs, peers;
    int runs = 0;
    int level = 0, device = -1, duration = 0;
    bool help = false, extended = false, json = false, verbose = false;
};

const char usage[] =
    "Usage: fulgur bench [options] [PATH...]   (also -b or --benchmark)\n"
#ifdef FG_CUDA
    "  --backend auto|cpu|cuda   Run all available encoders or just one\n"
    "  --device N                Select CUDA device N (requires CUDA)\n"
#else
    "  --backend auto|cpu        Run the CPU encoder\n"
#endif
    "  -l, --level PRESET        fast, balanced, high, max-ratio, or extreme\n"
    "                            For archives, try extreme for size or max-ratio\n"
    "                            for a quicker CPU restore.\n"
    "      --preset PRESET       Alias for --level\n"
#if defined(FG_CUDA) && !defined(FG_BWT)
    "                            max-ratio and extreme require the CPU in this build\n"
#endif
    "  --duration SECONDS        Total target, 1..600 (22 s, max-ratio or extreme 90 s)\n"
    "  --extended                Larger workload including Max Ratio and Extreme (180 s)\n"
    "  -v, --verbose             Per-workload sizes and rates for every row\n"
    "  --json                    Write only versioned JSON to stdout\n"
    "  PATH...                   Benchmark files and directories recursively (POSIX)\n"
    "  --compare LIST            Fresh CLI runs with zstd,lz4,xz or all (POSIX)\n"
    "  --quick                   Run one CLI pass (POSIX)\n"
    "  --runs N                  Run 1..100 CLI passes (default adaptive, POSIX)\n"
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
            throw std::invalid_argument("numeric levels are not supported. Use -l or --level with fast, balanced, high, max-ratio, or extreme");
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
                if (name != "zstd" && name != "xz" && name != "lz4" && name != "all")
                    throw std::invalid_argument("unknown comparison tool '" + name + "'. Use zstd,lz4,xz or all");
                for (auto peer : {"zstd", "lz4", "xz"})
                    if ((name == peer || name == "all") &&
                        std::find(opt.peers.begin(), opt.peers.end(), peer) == opt.peers.end())
                        opt.peers.emplace_back(peer);
                if (comma == std::string::npos) break;
                list.erase(0, comma + 1);
            }
        } else if (arg == "--quick" || option == "--runs") {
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
        } else if (short_level || option == "--level" || option == "--preset") {
            const auto name = value();
            for (opt.level = 1; opt.level <= FG_EXTREME && name != levels[opt.level]; ++opt.level) {}
            if (opt.level > FG_EXTREME) throw std::invalid_argument("unknown preset: " + name);
        } else if (arg == "--extended") opt.extended = true;
        else if (arg == "--json") opt.json = true;
        else if (arg == "--verbose" || arg == "-v") opt.verbose = true;
        else if (!arg.empty() && arg.front() != '-') opt.inputs.push_back(arg);
        else throw std::invalid_argument("unexpected argument: " + arg);
    }
    if (opt.device >= 0 && opt.backend == FG_BACKEND_CPU)
        throw std::invalid_argument("--device cannot be used with --backend cpu");
    if (opt.runs || !opt.inputs.empty() || !opt.peers.empty()) {
        if (opt.duration) throw std::invalid_argument("use --runs instead of --duration for CLI benchmarks");
        return opt;
    }
    if (!opt.duration) opt.duration = opt.extended ? 180 : opt.level >= FG_MAX_RATIO ? 90 : 22;
    return opt;
}

void check(fg_status status) {
    if (status != FG_OK) throw std::runtime_error(fg_status_string(status));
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
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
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
        if (job.backend != FG_BACKEND_CUDA || job.level >= FG_MAX_RATIO) return 0;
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
        if (path == Device) {
            poll(stop);
            s.device_decode = resident.restore(s.bytes, restored, s.decode_event);
            if (!(s.device_decode > 0)) throw std::runtime_error("timer resolution too low");
            if (std::memcmp(input.data(), restored.data(), input.size()))
                throw std::runtime_error("CUDA restored bytes do not match");
        } else if (sdk_decoder) {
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

bool terminal(int fd) {
#ifdef _WIN32
    return _isatty(fd) != 0;
#else
    return isatty(fd) != 0;
#endif
}
std::string describe(Job j) {
    return std::string(j.name()) + " " + levels[j.level] + " " + paths[j.path];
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
            if (o.backend == FG_BACKEND_CUDA || o.device >= 0)
                throw std::runtime_error("CUDA unavailable: " + error);
            r.skipped.push_back("CUDA: " + error);
        } else cuda = true;
    }
    std::vector<Job> jobs;
    for (int l = 1; l <= FG_EXTREME; ++l) {
        auto level = static_cast<fg_preset>(l);
        if (o.level ? l != o.level : (!o.extended && l >= FG_MAX_RATIO)) continue;
        for (auto backend : {FG_BACKEND_CPU, FG_BACKEND_CUDA}) {
            if (backend == FG_BACKEND_CPU && o.backend == FG_BACKEND_CUDA) continue;
            if (backend == FG_BACKEND_CUDA) {
                if (!cuda) continue;
#ifndef FG_BWT
                if (level >= FG_MAX_RATIO) {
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
            if (backend == FG_BACKEND_CUDA && level < FG_MAX_RATIO)
                jobs.push_back({backend, level, Device});
#endif
        }
    }
#ifndef FG_CUDA_DEVICE_API
    if (cuda) r.skipped.emplace_back("CUDA device API: not built");
#endif
    if (jobs.empty()) throw std::runtime_error("requested preset unavailable on this backend");
    const size_t size = (o.extended ? 32 : 24) * MiB + 317;
    const bool progress = !o.json && terminal(2);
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
            const bool slow = job.level >= FG_MAX_RATIO;
            const auto ordinary = std::count_if(jobs.begin() + i, jobs.end(),
                [](Job j) { return j.level < FG_MAX_RATIO; });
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

double relative_mad(std::vector<double> &values) {
    auto median = [&] {
        std::sort(values.begin(), values.end());
        return (values[(values.size() - 1) / 2] + values[values.size() / 2]) * 0.5;
    };
    const double center = median();
    for (double &v : values) v = std::abs(v - center);
    return median() / center * 100;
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
#ifndef _WIN32
namespace fs = std::filesystem;
using Args = std::vector<std::string>;
std::string quote(const std::string &);

struct Scratch {
    std::string dir = (fs::temp_directory_path() / "fulgur-bench-XXXXXX").string();
    Scratch() {
        if (!mkdtemp(dir.data())) throw std::runtime_error("cannot create temporary directory: " + dir);
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(dir, ec);
        if (ec) std::cerr << "Cannot remove " << dir << '\n';
    }
};

struct Input {
    fs::path path;
    uint64_t size;
};

std::vector<Input> collect(const Args &roots, const std::atomic<int> &stop) {
    std::vector<Input> files;
    std::vector<fs::path> pending;
    for (auto &root : roots) {
        auto path = fs::path(root);
        while (!path.has_filename() && path != path.root_path()) path = path.parent_path();
        if (path.empty() || !fs::exists(fs::symlink_status(path)))
            throw std::invalid_argument("dataset path not found: " + root);
        pending.push_back(path);
    }
    while (!pending.empty()) {
        poll(stop);
        auto path = std::move(pending.back());
        pending.pop_back();
        std::error_code ec;
        auto status = fs::symlink_status(path, ec);
        if (fs::is_directory(status)) {
            for (fs::directory_iterator i(path, ec), end; !ec && i != end; i.increment(ec)) {
                poll(stop);
                pending.push_back(i->path());
            }
            if (!ec) continue;
        } else if (fs::is_regular_file(status)) {
            auto size = fs::file_size(path, ec);
            int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
            if (fd >= 0) close(fd);
            if (!ec && fd >= 0) {
                files.push_back({path, size});
                continue;
            }
        }
        std::cerr << "Skipping unreadable or special entry " << path << '\n';
    }
    std::sort(files.begin(), files.end(), [](auto &a, auto &b) { return a.path < b.path; });
    return files;
}

std::string command_path(const std::string &name) {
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

// Regular-file descriptors on both sides. Only fixed options reach the parser.
Process launch(const Args &cmd, const fs::path &input, const fs::path &output,
               const fs::path &log, const std::atomic<int> &stop) {
    std::vector<char *> argv;
    for (auto &arg : cmd) argv.push_back(const_cast<char *>(arg.c_str()));
    argv.push_back(nullptr);
    poll(stop);
    auto start = Clock::now();
    pid_t child = fork();
    if (child < 0) throw std::runtime_error(std::strerror(errno));
    if (!child) {
        auto redirect = [](const char *path, int mode, int dst) {
            int fd = open(path, mode, 0600);
            if (fd < 0 || dup2(fd, dst) < 0) _exit(126);
            if (fd != dst) close(fd);
        };
        redirect(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 2);
        redirect(input.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK, 0);
        if (output.empty()) {
            if (dup2(2, 1) < 0) _exit(126);
        } else redirect(output.c_str(), O_WRONLY | O_CREAT | O_EXCL, 1);
        execvp(argv[0], argv.data());
        _exit(127);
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
        for (auto &p : passes) v.push_back(p.*field);
        std::sort(v.begin(), v.end());
        return (v[(v.size()-1)/2] + v[v.size()/2]) / 2;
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
                    auto enc = launch(row.encode, file.path, archive, log, stop);
                    auto dec = launch(row.decode, archive, restored, log, stop);
                    verify(file, restored, stop);
                    Trial t{fs::file_size(archive), enc.seconds, dec.seconds, enc.rss, dec.rss};
                    fs::remove(archive);
                    fs::remove(restored);
                    if (!t.bytes || t.enc <= 0 || t.dec <= 0) throw std::runtime_error("invalid sample");
                    row.passes.back().add(t);
                    if (opt.inputs.empty()) row.details[i].push_back(t);
                } catch (const std::exception &e) {
                    throw std::runtime_error("FAIL " + row.label() + " on " + file.path.string() + ": " + e.what());
                }
            }
        }
        for (auto &row : rows) {
            auto &p = row.passes.back();
            if (!n && !opt.runs && p.enc + p.dec > 5) runs = 1;
        }
    }
}

const char boundary[] = "Fresh CLI per file and direction, regular-file stdin/stdout, temp I/O, "
                        "no warm-up, decimal MB/s, byte-verified restore";

void show_cli(const Report &r, const std::vector<Tool> &tools, const std::vector<Entry> &rows,
              size_t files, uint64_t raw) {
    auto &out = std::cout;
    auto &roots = r.opt.inputs;
    auto dataset = roots.empty() ? std::string("corpus v1") : roots.front();
    bool json_mode = r.opt.json;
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
                out << std::left << std::setw(width) << row.label() << std::right
                    << std::setw(13) << t.bytes << std::fixed << std::setprecision(1)
                    << std::setw(7) << pct << '%' << std::setprecision(2) << std::setw(7) << ratio << 'x'
                    << std::setw(11) << enc << std::setw(11) << dec << std::setprecision(5)
                    << std::setw(10) << t.enc << std::setw(10) << t.dec << std::setprecision(1)
                    << std::setw(7) << t.enc_peak << '/' << std::setw(6) << t.dec_peak << "  OK\n";
            }
        }
        if (!json_mode && k < 0 && rows.size() > 1) {
            auto leaders = [&](auto field) {
                auto best = std::min_element(data.begin(), data.end(), [&](auto &a, auto &b) {
                    return a.*field < b.*field;
                });
                std::string names;
                for (size_t i = 0; i < rows.size(); ++i)
                    if (data[i].*field == (*best).*field) {
                        if (!names.empty()) names += ", ";
                        names += rows[i].label();
                    }
                return names;
            };
            auto term = std::getenv("TERM");
            bool color = terminal(1) && !std::getenv("NO_COLOR") && term && std::strcmp(term, "dumb");
            out << (color ? "\033[1;36m" : "") << "\nSmallest  " << leaders(&Trial::bytes)
                << "\nFastest encode  " << leaders(&Trial::enc)
                << "\nFastest restore  " << leaders(&Trial::dec) << (color ? "\033[0m" : "") << '\n';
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

void compare(Report &r, std::string self, const std::atomic<int> &stop) {
    const auto &o = r.opt;
    auto files = collect(o.inputs, stop);
    // Keep environment-supplied peer defaults out of the displayed commands.
    for (auto key : {"XZ_OPT", "XZ_DEFAULTS", "ZSTD_CLEVEL", "ZSTD_NBTHREADS", "LZ4_CLEVEL"})
        unsetenv(key);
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
            if (!f) throw std::runtime_error("cannot write corpus in " + scratch.dir);
            Bytes{}.swap(w.data);
        }
    }
    uint64_t raw = 0;
    for (auto &file : files) {
        if (file.size > UINT64_MAX - raw) throw std::invalid_argument("dataset too large");
        raw += file.size;
    }
    if (!raw) throw std::invalid_argument("empty dataset: supply readable files with data");
#ifdef __linux__
    if (!access("/proc/self/exe", X_OK)) self = "/proc/self/exe";
#endif
    std::vector<Tool> tools{{"fulgur", self, fg_version_string()}};
    std::vector<Entry> rows;
    for (int level = 1; level <= FG_EXTREME; ++level) {
        if (o.level ? level != o.level : !o.extended && level > FG_HIGH) continue;
        Args enc{self, "-c", "--level", levels[level], "--backend",
                 o.backend == FG_BACKEND_AUTO ? "auto" : o.backend == FG_BACKEND_CPU ? "cpu" : "cuda"};
        if (o.device >= 0) enc.insert(enc.end(), {"--device", std::to_string(o.device)});
        rows.push_back({"fulgur", enc, {self, "-d", "-c", "--backend", "cpu"}, {}, {}});
    }
    for (auto &name : o.peers) {
        auto cmd = command_path(name);
        tools.push_back({name, cmd, {}});
        if (cmd.empty()) {
            std::cerr << name << " not found (skipped)\n";
            r.skipped.push_back(name);
            continue;
        }
        tools.back().version = launch({cmd, "--version"}, "/dev/null", {}, dir / "log", stop).message;
        Args dec{cmd, "-d", "-c"};
        if (name == "lz4") rows.push_back({name, {cmd, "-1", "-c"}, dec, {}, {}});
        else {
            rows.push_back({name, {cmd, name == "xz" ? "-6" : "-3", "-T0", "-c"}, dec, {}, {}});
            if (name == "zstd" && (o.level == FG_EXTREME || (!o.level && o.extended)))
                rows.push_back({name, {cmd, "-19", "-T0", "-c"}, dec, {}, {}});
        }
    }
    if (!o.peers.empty() && r.skipped.size() == o.peers.size())
        throw std::runtime_error("install a requested comparison tool in PATH");
    measure(rows, files, o, dir, stop);
    poll(stop);
    show_cli(r, tools, rows, files.size(), raw);
}
#endif
void present(const Report &r);
void json(const Report &r);
} // namespace

int run(const std::vector<std::string> &args, const std::atomic<int> &stop) {
    auto start = Clock::now();
    try {
        Report r;
        r.opt = parse(args);
        if (r.opt.help) {
            std::puts(usage);
            return 0;
        }
        if (!r.opt.duration) {
#ifdef _WIN32
            throw std::invalid_argument("file and comparison benchmarks require POSIX");
#else
            compare(r, args.front(), stop);
#endif
        } else {
            execute(r, stop, start);
            r.rss = peak_rss();
            r.elapsed = since(start);
            if (r.opt.json) json(r);
            else present(r);
        }
        std::cout.flush();
        if (!std::cout || std::fflush(stdout)) throw std::runtime_error("cannot write results");
        return 0;
    } catch (const std::invalid_argument &e) {
        std::fprintf(stderr, "fulgur bench: %s. See fulgur bench --help.\n", e.what());
        return 2;
    } catch (const std::exception &e) {
        if (stop) {
            std::fputs("\nfulgur bench: interrupted\n", stderr);
            return stop == SIGTERM ? 143 : 130;
        }
        std::fprintf(stderr, "fulgur bench: %s\n", e.what());
        return 1;
    }
}
namespace {
std::string quote(const std::string &text) {
    return "\"" + fg_cli::json_escape(text) + "\"";
}
std::string metric(uint64_t n) { return n ? std::to_string(n) : "null"; }
void json(const Report &r) {
    const auto &s = r.sys;
    const auto &g = r.gpu;
    auto &out = std::cout;
    out << std::setprecision(12) << std::boolalpha
        << R"({"schema":1,"version":)" << quote(fg_version_string()) << R"(,"build":{"cpu":true)"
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
        << ",\"cuda_max_ratio\":true"
#else
        << ",\"cuda_max_ratio\":false"
#endif
        << ",\"cpu_v10\":true"
#ifdef FG_CUDA
        << ",\"cuda_v12\":true"
#else
        << ",\"cuda_v12\":false"
#endif
        << "},\"corpus_version\":1,\"profile\":" << quote(r.opt.extended ? "extended" : "standard")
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
    const auto &s = r.sys;
    const auto &g = r.gpu;
    bool color = terminal(1) && !std::getenv("NO_COLOR");
    unsigned width = 80;
#ifdef _WIN32
    DWORD mode;
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    color = color && GetConsoleMode(h, &mode) && (mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    CONSOLE_SCREEN_BUFFER_INFO info;
    if (GetConsoleScreenBufferInfo(h, &info)) width = info.srWindow.Right - info.srWindow.Left + 1;
#else
    winsize ws{};
    if (!ioctl(1, TIOCGWINSZ, &ws) && ws.ws_col) width = ws.ws_col;
    const auto term = std::getenv("TERM");
    color = color && term && std::strcmp(term, "dumb");
#endif
    const char *accent = color ? "\033[1;36m" : "";
    const char *reset = color ? "\033[0m" : "";
    const bool narrow = width < 77;
    std::printf("%sFulgur %s%s   %s v1   %s %s\n", accent, fg_version_string(), reset,
                r.opt.extended ? "extended" : "standard", s.os.c_str(), s.arch.c_str());
    std::printf("CPU   %s\n", s.cpu.empty() ? "unknown" : s.cpu.c_str());
    if (s.cores) std::printf("      %u cores", s.cores);
    if (s.logical) std::printf("  %u logical", s.logical);
    if (s.available) std::printf("  %u available", s.available);
    if (s.ram) std::printf("  %.1f GiB RAM", s.ram / 1024. / MiB);
    if (s.free_ram) std::printf("  %.1f GiB available", s.free_ram / 1024. / MiB);
    std::puts("");
    if (!g.model.empty())
        std::printf("GPU %d %s  %.1f GiB  CC %d.%d\n      CUDA driver %d  runtime %d  init %.1f ms\n",
                    g.device, g.model.c_str(), g.total / 1024. / MiB, g.major, g.minor,
                    g.driver, g.runtime, g.init * 1000);
    std::printf("\n%zu bytes/pass   MB/s   CPU decode   MAD %% encode/decode\n",
                r.corpus.size() * r.corpus[0].data.size());
    for (auto backend : {FG_BACKEND_CPU, FG_BACKEND_CUDA}) {
        bool first = true;
        for (auto &row : r.results) {
            auto j = row.job;
            if (j.backend != backend) continue;
            if (first) {
                std::printf("\n%s%-10s%s Path      Encode  Decode   Ratio  Stored", accent, j.name(), reset);
                std::puts(narrow ? "" : "    N    MAD %      vs CPU");
                first = false;
            }
            auto t = totals(r, row);
            std::printf("%-10s %-8s %7.0f %7.0f %6.2fx %5.1f%%",
                        levels[j.level], paths[j.path], t.encode(), t.decode(),
                        double(t.raw) / t.stored, 100. * t.stored / t.raw);
            if (narrow) std::printf("\n  passes");
            std::printf(" %4zu", row.samples.size());
            if (row.samples.size() >= 3) std::printf(" %4.1f/%4.1f", t.enc_mad, t.dec_mad);
            else std::printf("  low count");
            if (auto x = speedup(r, row, t)) std::printf("  %6.2fx", x);
            std::puts("");
            if (j.path == Device) {
                std::printf("  GPU decode   %.0f MB/s", t.gpu_decode());
                if (row.samples.size() >= 3) std::printf("   MAD %.1f%%", t.gpu_mad);
                std::puts("");
                if (r.opt.verbose)
                    std::printf("  decoder create %.3f ms   first GPU decode %.2f ms\n",
                                row.decoder_creation * 1000, row.warmup[0].device_decode * 1000);
            }
            if (t.sdk_calls) {
                std::printf("  CUDA SDK decode %.0f MB/s   GPU on %zu/%zu calls",
                            t.sdk_decode(), t.sdk_gpu_calls, t.sdk_calls);
                if (row.samples.size() >= 3) std::printf("   MAD %.1f%%", t.sdk_mad);
                std::puts("");
                if (r.opt.verbose)
                    std::printf("  decoder create %.3f ms   first SDK decode %.2f ms\n",
                                row.decoder_creation * 1000, row.warmup[0].sdk_decode * 1000);
            }
            if (r.opt.verbose) {
                std::printf("  create %.3f ms   first encode %.2f ms   decode %.2f ms\n",
                            row.creation * 1000, row.warmup[0].encode * 1000, row.warmup[0].decode * 1000);
                for (int k = 0; k < 3; ++k) {
                    auto a = totals(r, row, k);
                    std::printf("  %-8s %zu -> %zu bytes   %.0f / %.0f MB/s", r.corpus[k].name,
                                r.corpus[k].data.size(), row.samples[0][k].bytes, a.encode(), a.decode());
                    if (j.path == Device) std::printf("   GPU decode %.0f MB/s", a.gpu_decode());
                    if (a.sdk_calls) std::printf("   SDK %.0f MB/s, GPU %zu/%zu",
                                                 a.sdk_decode(), a.sdk_gpu_calls, a.sdk_calls);
                    std::puts("");
                }
            }
        }
    }
    for (auto backend : {FG_BACKEND_CPU, FG_BACKEND_CUDA}) {
        const Result *best = nullptr;
        for (auto &row : r.results)
            if (row.job.backend == backend && row.job.path == Buffer) best = &row;
        if (!best) continue;
        std::printf("\n%s %s buffer   create %.3f ms   first encode %.2f ms\n",
                    best->job.name(), levels[best->job.level], best->creation * 1000,
                    best->warmup[0].encode * 1000);
        if (!r.opt.verbose)
            for (int k = 0; k < 3; ++k) {
                const auto t = totals(r, *best, k);
                std::printf("  %-8s %7.0f / %7.0f MB/s   %5.1f%% stored",
                            r.corpus[k].name, t.encode(), t.decode(), 100. * t.stored / t.raw);
                if (t.sdk_calls) std::printf("   SDK %.0f MB/s, GPU %zu/%zu",
                                             t.sdk_decode(), t.sdk_gpu_calls, t.sdk_calls);
                std::puts("");
            }
    }
    for (auto &reason : r.skipped) std::printf("Skipped  %s\n", reason.c_str());
    if (g.buffers) std::printf("\nDevice buffers %.1f MiB   ", double(g.buffers) / MiB);
    if (g.initial_free) std::printf("Observed free VRAM drop %.1f MiB\n", double(g.largest_drop) / MiB);
    std::printf("%sVerified%s   %.2f s", accent, reset, r.elapsed);
    if (r.rss) std::printf("   peak RSS %.1f MiB", double(r.rss) / MiB);
    std::puts("");
}
} // namespace
} // namespace fg_bench
