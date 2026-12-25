#include "fulgur_cuda.h"
#include <cuda_runtime.h>
#ifdef FG_NVCOMP
#include <nvcomp/lz4.h>
#include <nvcomp/snappy.h>
#include <nvcomp/zstd.h>
#endif
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
void check_cuda(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_fg(fg_status st, const char *what) {
    if (st != FG_OK) {
        std::fprintf(stderr, "Fulgur error at %s: %s (%s)\n", what, fg_status_string(st), fg_last_error());
        std::exit(1);
    }
}

#ifdef FG_NVCOMP
void check_nvcomp(nvcompStatus_t st, const char *what) {
    if (st != nvcompSuccess) {
        std::fprintf(stderr, "nvCOMP error at %s: %d\n", what, int(st));
        std::exit(1);
    }
}
#endif

struct BenchResult {
    const char *codec;
    size_t raw_bytes;
    size_t comp_bytes;
    double enc_ms;
    double dec_ms;
};

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: fg_cuda_batch_bench INPUT CHUNK_BYTES [MAX_BYTES=67108864] [TRIALS=5]\n");
        return 2;
    }
    const std::string path = argv[1];
    const size_t chunk_bytes = std::strtoull(argv[2], nullptr, 10);
    const size_t max_bytes = argc >= 4 ? std::strtoull(argv[3], nullptr, 10) : (64u << 20);
    const int trials = argc >= 5 ? std::atoi(argv[4]) : 5;
    if (!chunk_bytes || !max_bytes || trials < 1) return 2;

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "Cannot open %s\n", path.c_str());
        return 1;
    }
    std::vector<uint8_t> host_in(max_bytes);
    in.read(reinterpret_cast<char *>(host_in.data()), std::streamsize(max_bytes));
    const size_t total_bytes = size_t(in.gcount());
    if (total_bytes == 0) {
        std::fprintf(stderr, "Empty input %s\n", path.c_str());
        return 1;
    }
    host_in.resize(total_bytes);

    const size_t num_chunks = (total_bytes + chunk_bytes - 1u) / chunk_bytes;
    const size_t max_out_chunk = std::max(fg_compress_bound(chunk_bytes), chunk_bytes + (chunk_bytes >> 3) + 1024u);
    const size_t out_stride = (max_out_chunk + 31u) & ~size_t(15u);

    uint8_t *d_in = nullptr, *d_comp = nullptr, *d_out = nullptr;
    check_cuda(cudaMalloc(&d_in, total_bytes), "malloc d_in");
    check_cuda(cudaMalloc(&d_comp, num_chunks * out_stride), "malloc d_comp");
    check_cuda(cudaMalloc(&d_out, total_bytes), "malloc d_out");
    check_cuda(cudaMemcpy(d_in, host_in.data(), total_bytes, cudaMemcpyHostToDevice), "H2D input");

    std::vector<const void *> h_srcs(num_chunks);
    std::vector<void *> h_comps(num_chunks), h_outs(num_chunks);
    std::vector<size_t> h_sizes(num_chunks), h_acaps(num_chunks), h_ocaps(num_chunks);
    for (size_t i = 0; i < num_chunks; ++i) {
        const size_t off = i * chunk_bytes;
        const size_t sz = std::min(chunk_bytes, total_bytes - off);
        h_srcs[i] = d_in + off;
        h_comps[i] = d_comp + i * out_stride;
        h_outs[i] = d_out + off;
        h_sizes[i] = sz;
        h_acaps[i] = out_stride;
        h_ocaps[i] = sz;
    }

    const void **d_srcs = nullptr;
    void **d_comps = nullptr, **d_outs = nullptr;
    size_t *d_sizes = nullptr, *d_acaps = nullptr, *d_ocaps = nullptr, *d_written = nullptr, *d_dec_written = nullptr;
    int32_t *d_statuses = nullptr;
    check_cuda(cudaMalloc(&d_srcs, num_chunks * sizeof(void *)), "d_srcs");
    check_cuda(cudaMalloc(&d_comps, num_chunks * sizeof(void *)), "d_comps");
    check_cuda(cudaMalloc(&d_outs, num_chunks * sizeof(void *)), "d_outs");
    check_cuda(cudaMalloc(&d_sizes, num_chunks * sizeof(size_t)), "d_sizes");
    check_cuda(cudaMalloc(&d_acaps, num_chunks * sizeof(size_t)), "d_acaps");
    check_cuda(cudaMalloc(&d_ocaps, num_chunks * sizeof(size_t)), "d_ocaps");
    check_cuda(cudaMalloc(&d_written, num_chunks * sizeof(size_t)), "d_written");
    check_cuda(cudaMalloc(&d_dec_written, num_chunks * sizeof(size_t)), "d_dec_written");
    check_cuda(cudaMalloc(&d_statuses, num_chunks * sizeof(int32_t)), "d_statuses");

    check_cuda(cudaMemcpy(d_srcs, h_srcs.data(), num_chunks * sizeof(void *), cudaMemcpyHostToDevice), "copy d_srcs");
    check_cuda(cudaMemcpy(d_comps, h_comps.data(), num_chunks * sizeof(void *), cudaMemcpyHostToDevice), "copy d_comps");
    check_cuda(cudaMemcpy(d_outs, h_outs.data(), num_chunks * sizeof(void *), cudaMemcpyHostToDevice), "copy d_outs");
    check_cuda(cudaMemcpy(d_sizes, h_sizes.data(), num_chunks * sizeof(size_t), cudaMemcpyHostToDevice), "copy d_sizes");
    check_cuda(cudaMemcpy(d_acaps, h_acaps.data(), num_chunks * sizeof(size_t), cudaMemcpyHostToDevice), "copy d_acaps");
    check_cuda(cudaMemcpy(d_ocaps, h_ocaps.data(), num_chunks * sizeof(size_t), cudaMemcpyHostToDevice), "copy d_ocaps");

    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    check_cuda(cudaEventCreate(&ev0), "ev0");
    check_cuda(cudaEventCreate(&ev1), "ev1");

    std::vector<uint8_t> host_out(total_bytes);
    std::vector<size_t> h_written(num_chunks);
    std::vector<BenchResult> results;

    auto verify_output = [&](const char *label) {
        check_cuda(cudaMemcpy(host_out.data(), d_out, total_bytes, cudaMemcpyDeviceToHost), "D2H verify");
        if (std::memcmp(host_in.data(), host_out.data(), total_bytes) != 0) {
            std::fprintf(stderr, "VERIFICATION FAILED for %s!\n", label);
            std::exit(1);
        }
    };

    // 1. Fulgur Fast batched (GPU-native, zero workspace, zero sync)
    {
        fg_cuda_encoder *enc = nullptr;
        fg_cuda_decoder *dec = nullptr;
        check_fg(fg_cuda_encoder_create(&enc, FG_FAST, -1, 2), "enc create");
        check_fg(fg_cuda_decoder_create(&dec), "dec create");
        fg_cuda_batch_options eopts{uint32_t(sizeof(fg_cuda_batch_options)), 0u, chunk_bytes};
        fg_cuda_batch_options dopts{uint32_t(sizeof(fg_cuda_batch_options)), FG_CUDA_BATCH_FAST_ONLY, chunk_bytes};

        std::vector<double> et, dt;
        size_t comp_total = 0;
        for (int t = 0; t <= trials; ++t) {
            check_cuda(cudaMemsetAsync(d_out, 0, total_bytes, stream), "zero out");
            check_cuda(cudaEventRecord(ev0, stream), "ev0");
            check_fg(fg_cuda_compress_batch(enc, d_srcs, d_sizes, d_comps, d_acaps,
                                            d_written, d_statuses, num_chunks, &eopts, stream), "fg batch enc");
            check_cuda(cudaEventRecord(ev1, stream), "ev1");
            check_cuda(cudaEventSynchronize(ev1), "sync enc");
            float ems = 0;
            check_cuda(cudaEventElapsedTime(&ems, ev0, ev1), "elapsed enc");

            check_cuda(cudaEventRecord(ev0, stream), "ev0 dec");
            check_fg(fg_cuda_decompress_batch(dec, reinterpret_cast<const void *const *>(d_comps),
                                              d_written, d_outs, d_ocaps, d_dec_written, d_statuses,
                                              num_chunks, &dopts, stream), "fg batch dec");
            check_cuda(cudaEventRecord(ev1, stream), "ev1 dec");
            check_cuda(cudaEventSynchronize(ev1), "sync dec");
            float dms = 0;
            check_cuda(cudaEventElapsedTime(&dms, ev0, ev1), "elapsed dec");
            if (t == 0) {
                verify_output("fulgur-fast-batch");
                check_cuda(cudaMemcpy(h_written.data(), d_written, num_chunks * sizeof(size_t), cudaMemcpyDeviceToHost), "written");
                for (size_t w : h_written) comp_total += w;
            } else {
                et.push_back(ems);
                dt.push_back(dms);
            }
        }
        results.push_back({"fulgur-fast-batch", total_bytes, comp_total, median_of(et), median_of(dt)});
        fg_cuda_decoder_destroy(dec);
        fg_cuda_encoder_destroy(enc);
    }

#ifdef FG_NVCOMP
    // 2. nvCOMP Batched LZ4
    {
        auto copts = nvcompBatchedLZ4CompressDefaultOpts;
        auto dopts = nvcompBatchedLZ4DecompressDefaultOpts;
        size_t ctemp = 0, dtemp = 0;
        check_nvcomp(nvcompBatchedLZ4CompressGetTempSize(num_chunks, chunk_bytes, copts, &ctemp, total_bytes, stream), "lz4 ctemp");
        check_nvcomp(nvcompBatchedLZ4DecompressGetTempSize(num_chunks, chunk_bytes, dopts, &dtemp, total_bytes, stream), "lz4 dtemp");
        void *d_temp = nullptr;
        nvcompStatus_t *d_nvst = nullptr;
        check_cuda(cudaMalloc(&d_temp, std::max({ctemp, dtemp, size_t(16)})), "lz4 temp");
        check_cuda(cudaMalloc(&d_nvst, num_chunks * sizeof(nvcompStatus_t)), "lz4 nvst");

        std::vector<double> et, dt;
        size_t comp_total = 0;
        for (int t = 0; t <= trials; ++t) {
            check_cuda(cudaMemsetAsync(d_out, 0, total_bytes, stream), "zero out");
            check_cuda(cudaEventRecord(ev0, stream), "ev0");
            check_nvcomp(nvcompBatchedLZ4CompressAsync(
                d_srcs, d_sizes, chunk_bytes, num_chunks, d_temp, ctemp,
                d_comps, d_written, copts, d_nvst, stream), "lz4 enc");
            check_cuda(cudaEventRecord(ev1, stream), "ev1");
            check_cuda(cudaEventSynchronize(ev1), "sync");
            float ems = 0;
            check_cuda(cudaEventElapsedTime(&ems, ev0, ev1), "ems");

            check_cuda(cudaEventRecord(ev0, stream), "ev0");
            check_nvcomp(nvcompBatchedLZ4DecompressAsync(
                reinterpret_cast<const void *const *>(d_comps), d_written, d_ocaps,
                d_dec_written, num_chunks, d_temp, dtemp, d_outs, dopts, d_nvst, stream), "lz4 dec");
            check_cuda(cudaEventRecord(ev1, stream), "ev1");
            check_cuda(cudaEventSynchronize(ev1), "sync");
            float dms = 0;
            check_cuda(cudaEventElapsedTime(&dms, ev0, ev1), "dms");
            if (t == 0) {
                verify_output("nvcomp-lz4-batch");
                check_cuda(cudaMemcpy(h_written.data(), d_written, num_chunks * sizeof(size_t), cudaMemcpyDeviceToHost), "written");
                for (size_t w : h_written) comp_total += w;
            } else {
                et.push_back(ems);
                dt.push_back(dms);
            }
        }
        results.push_back({"nvcomp-lz4-batch", total_bytes, comp_total, median_of(et), median_of(dt)});
        cudaFree(d_nvst);
        cudaFree(d_temp);
    }

    // 3. nvCOMP Batched Snappy
    {
        auto copts = nvcompBatchedSnappyCompressDefaultOpts;
        auto dopts = nvcompBatchedSnappyDecompressDefaultOpts;
        size_t ctemp = 0, dtemp = 0;
        check_nvcomp(nvcompBatchedSnappyCompressGetTempSize(num_chunks, chunk_bytes, copts, &ctemp, total_bytes, stream), "snappy ctemp");
        check_nvcomp(nvcompBatchedSnappyDecompressGetTempSize(num_chunks, chunk_bytes, dopts, &dtemp, total_bytes, stream), "snappy dtemp");
        void *d_temp = nullptr;
        nvcompStatus_t *d_nvst = nullptr;
        check_cuda(cudaMalloc(&d_temp, std::max({ctemp, dtemp, size_t(16)})), "snappy temp");
        check_cuda(cudaMalloc(&d_nvst, num_chunks * sizeof(nvcompStatus_t)), "snappy nvst");

        std::vector<double> et, dt;
        size_t comp_total = 0;
        for (int t = 0; t <= trials; ++t) {
            check_cuda(cudaMemsetAsync(d_out, 0, total_bytes, stream), "zero out");
            check_cuda(cudaEventRecord(ev0, stream), "ev0");
            check_nvcomp(nvcompBatchedSnappyCompressAsync(
                d_srcs, d_sizes, chunk_bytes, num_chunks, d_temp, ctemp,
                d_comps, d_written, copts, d_nvst, stream), "snappy enc");
            check_cuda(cudaEventRecord(ev1, stream), "ev1");
            check_cuda(cudaEventSynchronize(ev1), "sync");
            float ems = 0;
            check_cuda(cudaEventElapsedTime(&ems, ev0, ev1), "ems");

            check_cuda(cudaEventRecord(ev0, stream), "ev0");
            check_nvcomp(nvcompBatchedSnappyDecompressAsync(
                reinterpret_cast<const void *const *>(d_comps), d_written, d_ocaps,
                d_dec_written, num_chunks, d_temp, dtemp, d_outs, dopts, d_nvst, stream), "snappy dec");
            check_cuda(cudaEventRecord(ev1, stream), "ev1");
            check_cuda(cudaEventSynchronize(ev1), "sync");
            float dms = 0;
            check_cuda(cudaEventElapsedTime(&dms, ev0, ev1), "dms");
            if (t == 0) {
                verify_output("nvcomp-snappy-batch");
                check_cuda(cudaMemcpy(h_written.data(), d_written, num_chunks * sizeof(size_t), cudaMemcpyDeviceToHost), "written");
                for (size_t w : h_written) comp_total += w;
            } else {
                et.push_back(ems);
                dt.push_back(dms);
            }
        }
        results.push_back({"nvcomp-snappy-batch", total_bytes, comp_total, median_of(et), median_of(dt)});
        cudaFree(d_nvst);
        cudaFree(d_temp);
    }

    // 4. nvCOMP Batched Zstd (supported up to 16 MiB chunks, optimal at 64 KiB+)
    if (chunk_bytes <= (16u << 20)) {
        auto copts = nvcompBatchedZstdCompressDefaultOpts;
        auto dopts = nvcompBatchedZstdDecompressDefaultOpts;
        size_t ctemp = 0, dtemp = 0;
        check_nvcomp(nvcompBatchedZstdCompressGetTempSize(num_chunks, chunk_bytes, copts, &ctemp, total_bytes, stream), "zstd ctemp");
        check_nvcomp(nvcompBatchedZstdDecompressGetTempSize(num_chunks, chunk_bytes, dopts, &dtemp, total_bytes, stream), "zstd dtemp");
        void *d_temp = nullptr;
        nvcompStatus_t *d_nvst = nullptr;
        check_cuda(cudaMalloc(&d_temp, std::max({ctemp, dtemp, size_t(16)})), "zstd temp");
        check_cuda(cudaMalloc(&d_nvst, num_chunks * sizeof(nvcompStatus_t)), "zstd nvst");

        std::vector<double> et, dt;
        size_t comp_total = 0;
        for (int t = 0; t <= trials; ++t) {
            check_cuda(cudaMemsetAsync(d_out, 0, total_bytes, stream), "zero out");
            check_cuda(cudaEventRecord(ev0, stream), "ev0");
            check_nvcomp(nvcompBatchedZstdCompressAsync(
                d_srcs, d_sizes, chunk_bytes, num_chunks, d_temp, ctemp,
                d_comps, d_written, copts, d_nvst, stream), "zstd enc");
            check_cuda(cudaEventRecord(ev1, stream), "ev1");
            check_cuda(cudaEventSynchronize(ev1), "sync");
            float ems = 0;
            check_cuda(cudaEventElapsedTime(&ems, ev0, ev1), "ems");

            check_cuda(cudaEventRecord(ev0, stream), "ev0");
            check_nvcomp(nvcompBatchedZstdDecompressAsync(
                reinterpret_cast<const void *const *>(d_comps), d_written, d_ocaps,
                d_dec_written, num_chunks, d_temp, dtemp, d_outs, dopts, d_nvst, stream), "zstd dec");
            check_cuda(cudaEventRecord(ev1, stream), "ev1");
            check_cuda(cudaEventSynchronize(ev1), "sync");
            float dms = 0;
            check_cuda(cudaEventElapsedTime(&dms, ev0, ev1), "dms");
            if (t == 0) {
                verify_output("nvcomp-zstd-batch");
                check_cuda(cudaMemcpy(h_written.data(), d_written, num_chunks * sizeof(size_t), cudaMemcpyDeviceToHost), "written");
                for (size_t w : h_written) comp_total += w;
            } else {
                et.push_back(ems);
                dt.push_back(dms);
            }
        }
        results.push_back({"nvcomp-zstd-batch", total_bytes, comp_total, median_of(et), median_of(dt)});
        cudaFree(d_nvst);
        cudaFree(d_temp);
    }
#endif

    std::printf("file=%s chunk=%zu chunks=%zu bytes=%zu\n", path.c_str(), chunk_bytes, num_chunks, total_bytes);
    for (const auto &r : results) {
        const double pct = 100.0 * double(r.comp_bytes) / double(r.raw_bytes);
        const double enc_gbs = double(r.raw_bytes) / (r.enc_ms * 1e6);
        const double dec_gbs = double(r.raw_bytes) / (r.dec_ms * 1e6);
        std::printf("  %-22s ratio=%6.2f%%  enc=%6.2f GB/s (%5.2f ms)  dec=%6.2f GB/s (%5.2f ms)\n",
                    r.codec, pct, enc_gbs, r.enc_ms, dec_gbs, r.dec_ms);
    }

    cudaEventDestroy(ev1);
    cudaEventDestroy(ev0);
    cudaStreamDestroy(stream);
    cudaFree(d_statuses);
    cudaFree(d_dec_written);
    cudaFree(d_written);
    cudaFree(d_ocaps);
    cudaFree(d_acaps);
    cudaFree(d_sizes);
    cudaFree(d_outs);
    cudaFree(d_comps);
    cudaFree(d_srcs);
    cudaFree(d_out);
    cudaFree(d_comp);
    cudaFree(d_in);
    return 0;
}
