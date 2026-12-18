#include "benchmark.h"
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
    int level = 0, device = -1, duration = 0;
    bool help = false, extended = false, json = false, verbose = false;
};

const char usage[] =
    "Usage: fulgur bench [options]   (also -b or --benchmark)\n"
#ifdef FG_CUDA
    "  --backend auto|cpu|cuda   Run all available encoders or just one\n"
    "  --device N                Select CUDA device N (requires CUDA)\n"
#else
    "  --backend auto|cpu        Run the CPU encoder\n"
#endif
    "  -l, --level PRESET        fast, balanced, high, max-ratio, or extreme\n"
    "      --preset PRESET       Alias for --level\n"
#if defined(FG_CUDA) && !defined(FG_BWT)
    "                            max-ratio and extreme require the CPU in this build\n"
#endif
    "  --duration SECONDS        Total target, 1..600 (22 s, max-ratio or extreme 90 s)\n"
    "  --extended                Larger workload including Max Ratio and Extreme (180 s)\n"
    "  -v, --verbose             Per-workload sizes and rates for every row\n"
    "  --json                    Write only versioned JSON to stdout\n"
    "Use -lfast or -l fast. Long options also accept --name=value.\n"
    "Use fulgur -- bench to compress a file named bench.\n";

Options parse(const std::vector<std::string> &args) {
    Options opt;
    for (size_t i = 2; i < args.size(); ++i) {
        const auto &arg = args[i];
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
        else if (option == "--device") opt.device = number();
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
        else throw std::invalid_argument("unexpected argument: " + arg);
    }
    if (opt.device >= 0 && opt.backend == FG_BACKEND_CPU)
        throw std::invalid_argument("--device cannot be used with --backend cpu");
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
        execute(r, stop, start);
        r.rss = peak_rss();
        r.elapsed = since(start);
        if (r.opt.json) json(r);
        else present(r);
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
    std::string out = "\"";
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        out += (c < 32 || c > 126) ? '?' : char(c);
    }
    return out + '"';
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
