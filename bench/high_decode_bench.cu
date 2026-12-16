// Benchmark and untrusted-input validator for the production High GPU decoder.
#include "cuda_high_decoder.cuh"
#include "fulgur_cuda.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static bool run_fault_tests(fg::high_decode::HighDecoder &dec, const std::vector<fg::byte> &archive,
                            size_t raw_size) {
    std::vector<fg::byte> out(raw_size, 0xa5);
    size_t written = 12345;
    bool used = false;

    // 1. Short capacity -> FG_NO_SPACE, output untouched
    if (raw_size > 0) {
        auto st = dec.decode_host(archive.data(), archive.size(), out.data(), raw_size - 1, &written, used, true);
        if (st != FG_NO_SPACE || out[0] != 0xa5) {
            std::fprintf(stderr, "FAULT FAIL: short capacity returned %d\n", int(st));
            return false;
        }
    }
    // 2. Truncated archive -> FG_BAD_DATA
    if (archive.size() > 16) {
        auto st = dec.decode_host(archive.data(), archive.size() - 1, out.data(), raw_size, &written, used, true);
        if (st != FG_BAD_DATA) {
            std::fprintf(stderr, "FAULT FAIL: truncated archive returned %d\n", int(st));
            return false;
        }
    }
    // 3. Trailing byte -> FG_BAD_DATA
    {
        auto bad = archive;
        bad.push_back(0);
        auto st = dec.decode_host(bad.data(), bad.size(), out.data(), raw_size, &written, used, true);
        if (st != FG_BAD_DATA) {
            std::fprintf(stderr, "FAULT FAIL: trailing byte returned %d\n", int(st));
            return false;
        }
    }
    // 4. Corrupted record checksum -> FG_BAD_DATA, output sentinel untouched
    if (archive.size() > 20) {
        auto bad = archive;
        bad[16] ^= 1;
        std::fill(out.begin(), out.end(), 0xa5);
        auto st = dec.decode_host(bad.data(), bad.size(), out.data(), raw_size, &written, used, true);
        if (st != FG_BAD_DATA || (raw_size > 0 && out[0] != 0xa5)) {
            std::fprintf(stderr, "FAULT FAIL: corrupted checksum returned %d\n", int(st));
            return false;
        }
    }
    // 5. Corrupted payload byte -> FG_BAD_DATA, written == 0
    if (archive.size() > 40) {
        auto bad = archive;
        bad[archive.size() / 2] ^= 0x55;
        std::fill(out.begin(), out.end(), 0xa5);
        written = 12345;
        auto st = dec.decode_host(bad.data(), bad.size(), out.data(), raw_size, &written, used, true);
        if (st != FG_BAD_DATA || written != 0) {
            std::fprintf(stderr, "FAULT FAIL: corrupted payload returned %d written=%zu\n", int(st), written);
            return false;
        }
    }
    return true;
}

int main(int argc, char **argv) {
    unsigned width = 4u;
    unsigned trials = 5u;
    fg_preset preset = FG_HIGH;
    bool faults = false;
    bool allow_v12 = true;
    std::vector<const char *> files;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--width" && i + 1 < argc) width = unsigned(std::atoi(argv[++i]));
        else if (arg == "--trials" && i + 1 < argc) trials = unsigned(std::atoi(argv[++i]));
        else if (arg == "--preset" && i + 1 < argc) {
            std::string p = argv[++i];
            if (p == "fast") preset = FG_FAST;
            else if (p == "balanced") preset = FG_BALANCED;
            else if (p == "high") preset = FG_HIGH;
            else return 2;
        } else if (arg == "--faults") faults = true;
        else files.push_back(argv[i]);
    }
    if (files.empty() || width < 1 || width > 16) {
        std::fprintf(stderr, "Usage: fg_high_decode_bench [--width 1..16] [--trials N] [--preset fast|balanced|high] [--faults] FILE...\n");
        return 2;
    }

    fg_encoder *enc = nullptr;
    if (fg_encoder_create_with_backend(&enc, preset, FG_BACKEND_CUDA, 0) != FG_OK) {
        std::fprintf(stderr, "Failed to create CUDA encoder\n");
        return 1;
    }
    std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)> encoder(enc, fg_encoder_destroy);

    fg::high_decode::HighDecoder dec;
    if (dec.ensure_init(width) != FG_OK) {
        std::fprintf(stderr, "Failed to init HighDecoder width=%u\n", width);
        return 1;
    }
    std::fprintf(stderr, "HighDecoder width=%u tracked_vram=%.1f MiB\n",
                 width, double(dec.tracked_device_bytes()) / (1024.0 * 1024.0));

    cudaEvent_t ev_begin, ev_end;
    if (cudaEventCreate(&ev_begin) != cudaSuccess || cudaEventCreate(&ev_end) != cudaSuccess)
        return 5;

    std::puts("file,input,archive,version,batches,indep_batches,width,trial,res_ms,host_ms,cpu_ms,host_backend");
    for (const char *path : files) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in || in.tellg() <= 0) {
            std::fprintf(stderr, "Cannot open %s\n", path);
            return 2;
        }
        const size_t n = size_t(in.tellg());
        std::vector<fg::byte> raw(n), archive(fg_compress_bound(n)), decoded(n);
        if (!in.seekg(0).read(reinterpret_cast<char *>(raw.data()), std::streamsize(n))) return 3;

        size_t packed = 0;
        if (fg_compress(enc, raw.data(), n, archive.data(), archive.size(), &packed) != FG_OK) {
            std::fprintf(stderr, "Encode failed on %s\n", path);
            return 4;
        }
        archive.resize(packed);

        // Allocate device copies for resident decode timing.
        fg::byte *d_arch = nullptr, *d_out = nullptr;
        if (cudaMalloc(&d_arch, packed) != cudaSuccess || cudaMalloc(&d_out, n) != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc failed for %s\n", path);
            return 5;
        }
        if (cudaMemcpy(d_arch, archive.data(), packed, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) return 5;

        fg::high_decode::IndexedArchive idx;
        auto ires = fg::high_decode::index_archive(archive.data(), packed, n, idx, allow_v12);
        if (ires != fg::high_decode::IndexResult::Ok) {
            std::fprintf(stderr, "index_archive failed (%d) on %s (ver=%u)\n", int(ires), path, unsigned(archive[4]));
            cudaFree(d_arch);
            cudaFree(d_out);
            return 6;
        }
        unsigned indep_batches = 0;
        for (const auto &b : idx.batches) if (b.independent_only) ++indep_batches;

        if (faults && !run_fault_tests(dec, archive, n)) {
            cudaFree(d_arch);
            cudaFree(d_out);
            return 7;
        }

        // Extract basename for clean CSV output.
        std::string fname = path;
        if (auto slash = fname.find_last_of("/\\"); slash != std::string::npos)
            fname = fname.substr(slash + 1);

        // Exclude lazy staging allocation from the warm host measurement.
        size_t warm_written = 0;
        bool warm_gpu = false;
        if (dec.decode_host(archive.data(), packed, decoded.data(), n, &warm_written,
                            warm_gpu, allow_v12) != FG_OK || warm_written != n || decoded != raw) {
            std::fprintf(stderr, "Host warm-up failed on %s\n", path);
            return 10;
        }

        for (unsigned t = 0; t < trials; ++t) {
            // 1. Checked GPU-resident decode
            if (cudaMemset(d_out, 0xa5, n) != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess) return 8;
            auto st = dec.decode_device_indexed(idx, d_arch, archive.data(), d_out, &ev_begin, &ev_end);
            if (st != FG_OK) {
                std::fprintf(stderr, "Resident decode failed (%d) on %s\n", int(st), path);
                return 8;
            }
            float res_ms = 0;
            if (cudaEventElapsedTime(&res_ms, ev_begin, ev_end) != cudaSuccess ||
                cudaMemcpy(decoded.data(), d_out, n, cudaMemcpyDeviceToHost) != cudaSuccess ||
                decoded != raw) {
                std::fprintf(stderr, "Resident mismatch on %s\n", path);
                return 9;
            }

            // 2. Checked warm host decode (NO portable precheck!)
            std::fill(decoded.begin(), decoded.end(), 0xa5);
            size_t written = 0;
            bool used_gpu = false;
            auto t0 = Clock::now();
            st = dec.decode_host(archive.data(), packed, decoded.data(), n, &written, used_gpu, allow_v12);
            const double host_ms = ms_since(t0);
            if (st != FG_OK || (!used_gpu && indep_batches != idx.batches.size()) || written != n || decoded != raw) {
                std::fprintf(stderr, "Host decode failed (st=%d used=%d) on %s\n", int(st), int(used_gpu), path);
                return 10;
            }

            // 3. Portable CPU decode reference
            std::fill(decoded.begin(), decoded.end(), 0xa5);
            t0 = Clock::now();
            st = fg_decompress(archive.data(), packed, decoded.data(), n, &written);
            const double cpu_ms = ms_since(t0);
            if (st != FG_OK || written != n || decoded != raw) {
                std::fprintf(stderr, "CPU decode failed on %s\n", path);
                return 11;
            }

            std::printf("%s,%zu,%zu,%u,%zu,%u,%u,%u,%.6f,%.6f,%.6f,%s\n",
                        fname.c_str(), n, packed, unsigned(archive[4]),
                        idx.batches.size(), indep_batches, width, t,
                        double(res_ms), host_ms, cpu_ms, used_gpu ? "cuda" : "cpu");
            std::fflush(stdout);
        }
        cudaFree(d_arch);
        cudaFree(d_out);
    }

    cudaEventDestroy(ev_begin);
    cudaEventDestroy(ev_end);
    return 0;
}
