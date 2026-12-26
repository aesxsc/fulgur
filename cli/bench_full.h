#pragma once

// Comprehensive cross-platform `--full` benchmark suite (~1-2 minutes).
// Included inside `namespace fg_bench { namespace { ... } }` of cli/benchmark.cpp.

struct ThreadLimitGuard {
    unsigned saved = 0;
    explicit ThreadLimitGuard(unsigned limit) : saved(fg_get_thread_limit()) {
        fg_set_thread_limit(limit);
    }
    ~ThreadLimitGuard() { fg_set_thread_limit(saved); }
};

struct TimeStats {
    double median = 0, mean = 0, min = 0, max = 0, mad_pct = 0;
    size_t count = 0;
};

inline TimeStats summarize_times(std::vector<double> v) {
    TimeStats s;
    s.count = v.size();
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.min = v.front();
    s.max = v.back();
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
    s.median = (v[(v.size() - 1) / 2] + v[v.size() / 2]) * 0.5;
    if (v.size() >= 3 && s.median > 0) {
        std::vector<double> dev(v.size());
        for (size_t i = 0; i < v.size(); ++i) dev[i] = std::abs(v[i] - s.median);
        std::sort(dev.begin(), dev.end());
        const double med_dev = (dev[(dev.size() - 1) / 2] + dev[dev.size() / 2]) * 0.5;
        s.mad_pct = med_dev / s.median * 100.0;
    }
    return s;
}

using FullPass = std::vector<Sample>;

struct FullRow {
    Job job;
    size_t workload_bytes = 0;
    double creation = 0, decoder_creation = 0;
    FullPass warmup;
    std::vector<FullPass> samples;
};

struct FullRowSummary {
    uint64_t pass_raw = 0, pass_stored = 0;
    TimeStats enc, dec, gpu_dec, gpu_enc_event, gpu_dec_event, sdk_dec;
    size_t sdk_calls = 0, sdk_gpu_calls = 0;
    double enc_mb_s() const { return enc.median > 0 ? pass_raw / enc.median / 1e6 : 0; }
    double dec_mb_s() const { return dec.median > 0 ? pass_raw / dec.median / 1e6 : 0; }
    double gpu_dec_mb_s() const { return gpu_dec.median > 0 ? pass_raw / gpu_dec.median / 1e6 : 0; }
    double gpu_enc_event_mb_s() const { return gpu_enc_event.median > 0 ? pass_raw / gpu_enc_event.median / 1e6 : 0; }
    double gpu_dec_event_mb_s() const { return gpu_dec_event.median > 0 ? pass_raw / gpu_dec_event.median / 1e6 : 0; }
    double sdk_dec_mb_s() const { return sdk_dec.median > 0 ? pass_raw / sdk_dec.median / 1e6 : 0; }
};

inline FullRowSummary summarize_full_row(const FullRow &row, int workload = -1) {
    FullRowSummary out;
    if (row.samples.empty()) return out;
    const size_t nw = row.samples.front().size();
    out.pass_raw = workload >= 0 ? uint64_t(row.workload_bytes) : uint64_t(row.workload_bytes) * nw;
    for (size_t i = 0; i < nw; ++i) {
        if (workload >= 0 && int(i) != workload) continue;
        out.pass_stored += row.samples.front()[i].bytes;
    }
    std::vector<double> enc, dec, gdec, gev, gdev, sdec;
    for (const auto &p : row.samples) {
        double a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
        for (size_t i = 0; i < p.size(); ++i) {
            if (workload >= 0 && int(i) != workload) continue;
            a += p[i].encode;
            b += p[i].decode;
            c += p[i].device_decode;
            d += p[i].event;
            e += p[i].decode_event;
            f += p[i].sdk_decode;
            out.sdk_calls += p[i].sdk_backend != FG_BACKEND_NONE;
            out.sdk_gpu_calls += p[i].sdk_backend == FG_BACKEND_CUDA;
        }
        enc.push_back(a);
        dec.push_back(b);
        if (c > 0) gdec.push_back(c);
        if (d > 0) gev.push_back(d);
        if (e > 0) gdev.push_back(e);
        if (f > 0) sdec.push_back(f);
    }
    out.enc = summarize_times(std::move(enc));
    out.dec = summarize_times(std::move(dec));
    if (!gdec.empty()) out.gpu_dec = summarize_times(std::move(gdec));
    if (!gev.empty()) out.gpu_enc_event = summarize_times(std::move(gev));
    if (!gdev.empty()) out.gpu_dec_event = summarize_times(std::move(gdev));
    if (!sdec.empty()) out.sdk_dec = summarize_times(std::move(sdec));
    return out;
}

struct BatchRow {
    size_t chunk_bytes = 0, chunk_count = 0;
    uint64_t input_bytes = 0, stored_bytes = 0;
    double create_s = 0, decoder_create_s = 0;
    std::vector<double> enc_wall_s, enc_event_s, dec_wall_s, dec_event_s;
    bool cpu_sample_verified = false;
};

struct CpuScaling {
    bool measured = false;
    size_t input_bytes = 0, stored_bytes = 0;
    unsigned auto_threads = 0;
    TimeStats t1_enc, t1_dec, auto_enc, auto_dec;
};

struct ColdProbe {
    std::string backend;
    size_t input_bytes = 0, stored_bytes = 0;
    double create_s = 0, first_encode_s = 0, first_decode_s = 0;
};

struct FullReport {
    Options opt;
    System sys;
    GPU gpu;
    std::vector<Workload> corpus;
    std::vector<FullRow> rows;
    std::vector<BatchRow> batch_rows;
    CpuScaling scaling;
    std::vector<ColdProbe> cold_probes;
    std::vector<std::string> skipped;
    double generation = 0, elapsed = 0;
    uint64_t rss = 0;
};

#ifdef FG_CUDA_DEVICE_API
struct BatchRunner {
    fg_cuda_encoder *enc = nullptr;
    fg_cuda_decoder *dec = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr, ev_end = nullptr;
    unsigned char *d_in = nullptr, *d_out = nullptr, *d_rec = nullptr;
    void **d_srcs = nullptr, **d_dsts = nullptr, **d_recs = nullptr;
    size_t *d_src_sizes = nullptr, *d_dst_caps = nullptr, *d_written = nullptr, *d_rec_written = nullptr;
    int32_t *d_statuses = nullptr;

    ~BatchRunner() {
        if (stream) cudaStreamSynchronize(stream);
        fg_cuda_decoder_destroy(dec);
        fg_cuda_encoder_destroy(enc);
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_end) cudaEventDestroy(ev_end);
        if (stream) cudaStreamDestroy(stream);
        if (d_statuses) cudaFree(d_statuses);
        if (d_rec_written) cudaFree(d_rec_written);
        if (d_written) cudaFree(d_written);
        if (d_dst_caps) cudaFree(d_dst_caps);
        if (d_src_sizes) cudaFree(d_src_sizes);
        if (d_recs) cudaFree(d_recs);
        if (d_dsts) cudaFree(d_dsts);
        if (d_srcs) cudaFree(d_srcs);
        if (d_rec) cudaFree(d_rec);
        if (d_out) cudaFree(d_out);
        if (d_in) cudaFree(d_in);
    }

    BatchRow run_chunk_size(const Bytes &host_in, size_t chunk_bytes, int device,
                            double deadline, Time start, const std::atomic<int> &stop) {
        BatchRow row;
        row.chunk_bytes = chunk_bytes;
        row.chunk_count = host_in.size() / chunk_bytes;
        row.input_bytes = uint64_t(row.chunk_count) * chunk_bytes;
        const size_t bound = ((fg_compress_bound(chunk_bytes) + 63u) / 64u) * 64u;
        const size_t total_out = row.chunk_count * bound;

        auto dev_alloc = [](auto **ptr, size_t bytes) {
            cuda_check(cudaMalloc(reinterpret_cast<void **>(ptr), bytes));
        };
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cuda_check(cudaEventCreate(&ev_start));
        cuda_check(cudaEventCreate(&ev_end));
        dev_alloc(&d_in, row.input_bytes);
        dev_alloc(&d_out, total_out);
        dev_alloc(&d_rec, row.input_bytes);
        dev_alloc(&d_srcs, row.chunk_count * sizeof(void *));
        dev_alloc(&d_dsts, row.chunk_count * sizeof(void *));
        dev_alloc(&d_recs, row.chunk_count * sizeof(void *));
        dev_alloc(&d_src_sizes, row.chunk_count * sizeof(size_t));
        dev_alloc(&d_dst_caps, row.chunk_count * sizeof(size_t));
        dev_alloc(&d_written, row.chunk_count * sizeof(size_t));
        dev_alloc(&d_rec_written, row.chunk_count * sizeof(size_t));
        dev_alloc(&d_statuses, row.chunk_count * sizeof(int32_t));

        std::vector<void *> h_srcs(row.chunk_count), h_dsts(row.chunk_count), h_recs(row.chunk_count);
        std::vector<size_t> h_sizes(row.chunk_count, chunk_bytes), h_caps(row.chunk_count, bound);
        for (size_t i = 0; i < row.chunk_count; ++i) {
            h_srcs[i] = d_in + i * chunk_bytes;
            h_dsts[i] = d_out + i * bound;
            h_recs[i] = d_rec + i * chunk_bytes;
        }
        cuda_check(cudaMemcpy(d_in, host_in.data(), row.input_bytes, cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(d_srcs, h_srcs.data(), row.chunk_count * sizeof(void *), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(d_dsts, h_dsts.data(), row.chunk_count * sizeof(void *), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(d_recs, h_recs.data(), row.chunk_count * sizeof(void *), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(d_src_sizes, h_sizes.data(), row.chunk_count * sizeof(size_t), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(d_dst_caps, h_caps.data(), row.chunk_count * sizeof(size_t), cudaMemcpyHostToDevice));

        auto t0 = Clock::now();
        check(fg_cuda_encoder_create(&enc, FG_LZ, device, 1));
        row.create_s = since(t0);
        t0 = Clock::now();
        check(fg_cuda_decoder_create(&dec));
        row.decoder_create_s = since(t0);

        fg_cuda_batch_options enc_opt{sizeof(fg_cuda_batch_options), 0, chunk_bytes};
        fg_cuda_batch_options dec_opt{sizeof(fg_cuda_batch_options), FG_CUDA_BATCH_LZ_ONLY, chunk_bytes};
        std::vector<size_t> h_written(row.chunk_count), h_rec_written(row.chunk_count);
        std::vector<int32_t> h_statuses(row.chunk_count);
        Bytes host_rec(row.input_bytes);

        auto one_pass = [&](bool record) {
            poll(stop);
            cuda_check(cudaMemsetAsync(d_written, 0, row.chunk_count * sizeof(size_t), stream));
            cuda_check(cudaMemsetAsync(d_statuses, 0xff, row.chunk_count * sizeof(int32_t), stream));
            cuda_check(cudaStreamSynchronize(stream));

            auto ts = Clock::now();
            cuda_check(cudaEventRecord(ev_start, stream));
            check(fg_cuda_compress_batch(enc, reinterpret_cast<const void *const *>(d_srcs),
                                         d_src_sizes, d_dsts, d_dst_caps, d_written, d_statuses,
                                         row.chunk_count, &enc_opt, stream));
            cuda_check(cudaEventRecord(ev_end, stream));
            cuda_check(cudaStreamSynchronize(stream));
            const double enc_wall = since(ts);
            float enc_ms = 0;
            cuda_check(cudaEventElapsedTime(&enc_ms, ev_start, ev_end));

            cuda_check(cudaMemcpy(h_written.data(), d_written, row.chunk_count * sizeof(size_t), cudaMemcpyDeviceToHost));
            cuda_check(cudaMemcpy(h_statuses.data(), d_statuses, row.chunk_count * sizeof(int32_t), cudaMemcpyDeviceToHost));
            uint64_t stored = 0;
            for (size_t i = 0; i < row.chunk_count; ++i) {
                if (h_statuses[i] != FG_OK || !h_written[i] || h_written[i] > bound)
                    throw std::runtime_error("batched CUDA encode chunk failed");
                stored += h_written[i];
            }

            cuda_check(cudaMemsetAsync(d_rec, 0, row.input_bytes, stream));
            cuda_check(cudaMemsetAsync(d_rec_written, 0, row.chunk_count * sizeof(size_t), stream));
            cuda_check(cudaMemsetAsync(d_statuses, 0xff, row.chunk_count * sizeof(int32_t), stream));
            cuda_check(cudaStreamSynchronize(stream));

            ts = Clock::now();
            cuda_check(cudaEventRecord(ev_start, stream));
            check(fg_cuda_decompress_batch(dec, reinterpret_cast<const void *const *>(d_dsts),
                                           d_written, d_recs, d_src_sizes, d_rec_written, d_statuses,
                                           row.chunk_count, &dec_opt, stream));
            cuda_check(cudaEventRecord(ev_end, stream));
            cuda_check(cudaStreamSynchronize(stream));
            const double dec_wall = since(ts);
            float dec_ms = 0;
            cuda_check(cudaEventElapsedTime(&dec_ms, ev_start, ev_end));

            cuda_check(cudaMemcpy(h_rec_written.data(), d_rec_written, row.chunk_count * sizeof(size_t), cudaMemcpyDeviceToHost));
            cuda_check(cudaMemcpy(h_statuses.data(), d_statuses, row.chunk_count * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < row.chunk_count; ++i) {
                if (h_statuses[i] != FG_OK || h_rec_written[i] != chunk_bytes)
                    throw std::runtime_error("batched CUDA decode chunk failed");
            }
            cuda_check(cudaMemcpy(host_rec.data(), d_rec, row.input_bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(host_in.data(), host_rec.data(), row.input_bytes) != 0)
                throw std::runtime_error("batched CUDA restored bytes do not match");

            if (record) {
                if (!row.stored_bytes) row.stored_bytes = stored;
                row.enc_wall_s.push_back(enc_wall);
                row.enc_event_s.push_back(double(enc_ms) / 1000.0);
                row.dec_wall_s.push_back(dec_wall);
                row.dec_event_s.push_back(double(dec_ms) / 1000.0);
            }
        };

        // Warmup + portable CPU decode spot-check on first, middle, and last chunks.
        one_pass(false);
        {
            Bytes chunk_arc(bound), chunk_dec(chunk_bytes);
            for (size_t idx : {size_t(0), row.chunk_count / 2, row.chunk_count - 1}) {
                const size_t clen = h_written[idx];
                cuda_check(cudaMemcpy(chunk_arc.data(), d_out + idx * bound, clen, cudaMemcpyDeviceToHost));
                size_t dec_n = 0;
                check(fg_decompress(chunk_arc.data(), clen, chunk_dec.data(), chunk_bytes, &dec_n));
                if (dec_n != chunk_bytes ||
                    std::memcmp(host_in.data() + idx * chunk_bytes, chunk_dec.data(), chunk_bytes) != 0)
                    throw std::runtime_error("batched CUDA chunk failed portable CPU verification");
            }
            row.cpu_sample_verified = true;
        }
        for (int iter = 0; iter < 9; ++iter) {
            if (iter >= 3 && since(start) >= deadline) break;
            one_pass(true);
        }
        return row;
    }
};
#endif

inline double full_cuda_speedup(const FullReport &r, const FullRow &row, const FullRowSummary &s) {
    if (row.job.backend != FG_BACKEND_CUDA || row.job.path == Device) return 0;
    for (const auto &other : r.rows) {
        if (other.job.backend == FG_BACKEND_CPU && other.job.level == row.job.level &&
            other.job.path == row.job.path) {
            const auto cs = summarize_full_row(other);
            if (cs.enc_mb_s() > 0) return s.enc_mb_s() / cs.enc_mb_s();
        }
    }
    return 0;
}

inline void execute_full(FullReport &r, const std::atomic<int> &stop, Time start) {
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
        } else {
            cuda = true;
        }
    }

    const size_t full_size = 16 * MiB + 317;
    const size_t cpu_extreme_size = 4 * MiB + 317;
    r.corpus = {
        {"prose", 0x464c4731u, {}},
        {"logs", 0xabbacafeu, {}},
        {"tabular", 0x7ab01a52u, {}},
        {"source", 0x50c0de77u, {}},
        {"binary", 0xc001d00du, {}},
        {"random", 0x97531bdfu, {}},
    };
    const bool progress = bench_err_caps.progress;
    if (progress) std::fprintf(stderr, "\rGenerating corpus v2 (6 x 16 MiB) ...");
    auto gen = Clock::now();
    for (unsigned k = 0; k < r.corpus.size(); ++k) generate_v2(r.corpus[k], full_size, k, stop);
    r.generation = since(gen);

    // Build ordered job list: CPU first, then CUDA (so both run on GPU systems).
    std::vector<Job> jobs;
    auto push_preset_jobs = [&](fg_backend backend) {
        for (int l = 1; l <= FG_EXTREME; ++l) {
            if (!levels[l][0]) continue;
            auto level = static_cast<fg_preset>(l);
            if (o.level && l != o.level) continue;
            if (backend == FG_BACKEND_CUDA) {
#ifndef FG_BWT
                if (level == FG_EXTREME) {
                    if (o.backend == FG_BACKEND_CUDA && o.level)
                        throw std::runtime_error("use --backend cpu or rebuild with -DFULGUR_BWT=ON");
                    r.skipped.emplace_back("CUDA extreme: not built");
                    continue;
                }
#endif
            }
            jobs.push_back({backend, level, Buffer});
            if (!(backend == FG_BACKEND_CPU && level == FG_EXTREME))
                jobs.push_back({backend, level, Checked});
#ifdef FG_CUDA_DEVICE_API
            if (backend == FG_BACKEND_CUDA && level != FG_EXTREME)
                jobs.push_back({backend, level, Device});
#endif
        }
    };
    if (o.backend != FG_BACKEND_CUDA) push_preset_jobs(FG_BACKEND_CPU);
    if (cuda) push_preset_jobs(FG_BACKEND_CUDA);
#ifndef FG_CUDA_DEVICE_API
    if (cuda) r.skipped.emplace_back("CUDA device API: not built");
#endif
    if (jobs.empty()) throw std::runtime_error("requested preset unavailable on this backend");

    const double total_target = o.duration * 0.965;
    // Reserve ~14% of target for batched VRAM (on CUDA) + ~8% for scaling & cold probes.
    const double batch_reserve = (cuda && (!o.level || o.level == FG_LZ)) ? std::min(12.0, total_target * 0.14) : 0.0;
    const double diag_reserve = std::min(6.0, total_target * 0.08);
    const double rows_deadline = std::max(total_target - batch_reserve - diag_reserve, total_target * 0.65);

    Bytes archive(fg_compress_bound(full_size) + 64);
    Bytes restored(full_size);
    // Prepare compact 4 MiB slices for CPU extreme (bounded runtime on all CPUs).
    std::vector<Bytes> cpu_ext_slices;
    for (const auto &w : r.corpus)
        cpu_ext_slices.emplace_back(w.data.begin(), w.data.begin() + cpu_extreme_size);

    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto job = jobs[i];
        poll(stop);
        const bool is_cpu_ext = (job.backend == FG_BACKEND_CPU && job.level == FG_EXTREME);
        const bool is_ext = (job.level == FG_EXTREME);
        const size_t wbytes = is_cpu_ext ? cpu_extreme_size : full_size;
        if (since(start) >= rows_deadline && !r.rows.empty()) {
            r.skipped.push_back(describe(job) + ": time budget");
            continue;
        }
        if (progress)
            std::fprintf(stderr, "\r[%2zu/%zu] %-34s", i + 1, jobs.size(), describe(job).c_str());

        restored.resize(wbytes);
        try {
            Runner runner{stop, std::move(archive), std::move(restored)};
            FullRow row;
            row.job = job;
            row.workload_bytes = wbytes;
            row.creation = runner.open(job, r.gpu);
#ifdef FG_CUDA_DEVICE_API
            row.decoder_creation = runner.open_decoder(job);
#endif
            auto one_pass = [&]() {
                FullPass p;
                p.reserve(r.corpus.size());
                for (size_t k = 0; k < r.corpus.size(); ++k) {
                    const Bytes &src = is_cpu_ext ? cpu_ext_slices[k] : r.corpus[k].data;
                    p.push_back(runner.measure(src, job.path));
                }
                return p;
            };
            const double begin = since(start);
            row.warmup = one_pass();
            double est = since(start) - begin;
            const size_t rem = jobs.size() - i;
            const double job_end = begin + std::max(0.2, (rows_deadline - begin) / double(rem));
            const size_t max_passes = is_ext ? 3u : (job.path == Device ? 7u : 5u);
            const size_t min_passes = is_ext ? 3u : 5u;

            while (row.samples.size() < max_passes) {
                const double now = since(start);
                if (!row.samples.empty() && now + 1.05 * est > rows_deadline) break;
                if (row.samples.size() >= min_passes && now + est > job_end) break;
                row.samples.push_back(one_pass());
                est = 0.5 * (est + (since(start) - now));
            }
#ifdef FG_CUDA
            if (job.backend == FG_BACKEND_CUDA) r.gpu.memory();
#endif
            if (row.samples.empty()) r.skipped.push_back(describe(job) + ": calibration only");
            else r.rows.push_back(std::move(row));
            archive = std::move(runner.archive);
            restored = std::move(runner.restored);
        } catch (const std::runtime_error &e) {
            throw std::runtime_error(describe(job) + ": " + e.what());
        }
    }

#ifdef FG_CUDA_DEVICE_API
    // Batched CUDA Device Memory (16 KiB, 64 KiB, 256 KiB on FG_LZ, 0 B temp VRAM).
    if (cuda && (!o.level || o.level == FG_LZ)) {
        const size_t batch_total = 64 * MiB;
        Bytes composite;
        composite.reserve(batch_total);
        const size_t band = batch_total / r.corpus.size();
        for (size_t k = 0; k < r.corpus.size(); ++k) {
            const size_t take = (k + 1 == r.corpus.size()) ? (batch_total - composite.size()) : band;
            composite.insert(composite.end(), r.corpus[k].data.begin(), r.corpus[k].data.begin() + take);
        }
        const double batch_end = total_target - diag_reserve;
        const size_t chunk_sizes[] = {16384u, 65536u, 262144u};
        for (size_t idx = 0; idx < 3; ++idx) {
            poll(stop);
            const size_t cs = chunk_sizes[idx];
            if (progress)
                std::fprintf(stderr, "\r[batch %zu/3] CUDA lz %zu KiB chunks       ", idx + 1, cs / 1024);
            const double slice_end = since(start) + std::max(0.5, (batch_end - since(start)) / double(3 - idx));
            BatchRunner br;
            r.batch_rows.push_back(br.run_chunk_size(composite, cs, r.gpu.device, slice_end, start, stop));
            r.gpu.memory();
        }
    }
#endif

    // CPU thread scaling diagnostic (high on 16 MiB prose: 1 thread vs auto threads).
    if (o.backend != FG_BACKEND_CUDA) {
        poll(stop);
        if (progress) std::fprintf(stderr, "\r[diag] CPU thread scaling (1 vs auto)   ");
        const Bytes &prose = r.corpus[0].data;
        Bytes sc_arc(fg_compress_bound(prose.size()) + 64), sc_dec(prose.size());
        auto measure_threads = [&](unsigned limit, TimeStats &enc_s, TimeStats &dec_s) -> size_t {
            ThreadLimitGuard guard(limit);
            fg_encoder *ptr = nullptr;
            check(fg_encoder_create_with_backend(&ptr, FG_HIGH, FG_BACKEND_CPU, -1));
            std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)> enc(ptr, fg_encoder_destroy);
            std::vector<double> et, dt;
            size_t out_n = 0;
            const int passes = (since(start) + 2.0 < total_target) ? 3 : 1;
            for (int p = -1; p < passes; ++p) {
                poll(stop);
                auto t0 = Clock::now();
                check(fg_compress(enc.get(), prose.data(), prose.size(), sc_arc.data(), sc_arc.size(), &out_n));
                const double e = since(t0);
                size_t dn = 0;
                t0 = Clock::now();
                check(fg_decompress(sc_arc.data(), out_n, sc_dec.data(), sc_dec.size(), &dn));
                const double d = since(t0);
                if (dn != prose.size() || std::memcmp(prose.data(), sc_dec.data(), prose.size()) != 0)
                    throw std::runtime_error("scaling verification failed");
                if (p >= 0) {
                    et.push_back(e);
                    dt.push_back(d);
                }
            }
            enc_s = summarize_times(std::move(et));
            dec_s = summarize_times(std::move(dt));
            return out_n;
        };
        r.scaling.input_bytes = prose.size();
        r.scaling.auto_threads = r.sys.available ? r.sys.available : r.sys.logical;
        r.scaling.stored_bytes = measure_threads(1, r.scaling.t1_enc, r.scaling.t1_dec);
        measure_threads(0, r.scaling.auto_enc, r.scaling.auto_dec);
        r.scaling.measured = true;
    }

    // Fresh-encoder cold-start latency probe on 1 MiB and 8 MiB logs.
    {
        poll(stop);
        if (progress) std::fprintf(stderr, "\r[diag] Cold-start latency probes        ");
        const Bytes &logs = r.corpus[1].data;
        for (size_t sz : {1 * MiB, 8 * MiB}) {
            Bytes probe_arc(fg_compress_bound(sz) + 64), probe_dec(sz);
            for (auto backend : {FG_BACKEND_CPU, FG_BACKEND_CUDA}) {
                if (backend == FG_BACKEND_CPU && o.backend == FG_BACKEND_CUDA) continue;
                if (backend == FG_BACKEND_CUDA && !cuda) continue;
                poll(stop);
                fg_encoder *ptr = nullptr;
                auto t0 = Clock::now();
                check(fg_encoder_create_with_backend(&ptr, FG_HIGH, backend,
                                                     backend == FG_BACKEND_CPU ? -1 : r.gpu.device));
                const double c_s = since(t0);
                std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)> enc(ptr, fg_encoder_destroy);
                size_t out_n = 0;
                t0 = Clock::now();
                check(fg_compress(enc.get(), logs.data(), sz, probe_arc.data(), probe_arc.size(), &out_n));
                const double e_s = since(t0);
                size_t dn = 0;
                t0 = Clock::now();
                check(fg_decompress(probe_arc.data(), out_n, probe_dec.data(), sz, &dn));
                const double d_s = since(t0);
                if (dn != sz || std::memcmp(logs.data(), probe_dec.data(), sz) != 0)
                    throw std::runtime_error("cold-start probe verification failed");
                r.cold_probes.push_back({backend == FG_BACKEND_CPU ? "CPU" : "CUDA", sz, out_n, c_s, e_s, d_s});
            }
        }
    }

    poll(stop);
    if (progress) std::fprintf(stderr, "\r%52s\r", "");
    if (r.rows.empty()) throw std::runtime_error("budget too short, increase --duration");
}

inline void write_json_full(const FullReport &r, std::ostream &out) {
    const auto &s = r.sys;
    const auto &g = r.gpu;
    out << std::setprecision(12) << std::boolalpha
        << R"({"schema":2,"version":)" << quote(fg_version_string())
        << R"(,"timestamp_utc":)" << quote(s.timestamp_utc)
        << R"(,"compiler":)" << quote(s.compiler)
        << R"(,"build":{"cpu":true)"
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
        << ",\"cuda_v12\":true,\"cuda_v19\":true"
#else
        << ",\"cuda_v12\":false,\"cuda_v19\":false"
#endif
        << "},\"corpus_version\":2,\"profile\":\"full\",\"target_s\":" << r.opt.duration
        << ",\"generation_s\":" << r.generation
        << ",\"system\":{\"os\":" << quote(s.os) << ",\"os_version\":" << quote(s.os_version)
        << ",\"arch\":" << quote(s.arch) << ",\"isa\":" << quote(s.isa)
        << ",\"cpu\":" << quote(s.cpu) << ",\"cores\":" << metric(s.cores)
        << ",\"logical\":" << metric(s.logical) << ",\"affinity\":" << metric(s.available)
        << ",\"ram_bytes\":" << metric(s.ram) << ",\"available_bytes\":" << metric(s.free_ram)
        << ",\"peak_rss_bytes\":" << metric(r.rss) << "},\"cuda\":{\"driver\":" << metric(g.driver)
        << ",\"runtime\":" << metric(g.runtime) << ",\"discovery_init_s\":" << g.init;
    if (!g.model.empty())
        out << ",\"device\":" << g.device << ",\"model\":" << quote(g.model)
            << ",\"compute\":\"" << g.major << "." << g.minor << "\",\"sm_count\":" << g.sm_count
            << ",\"bus_width_bits\":" << g.bus_width << ",\"l2_cache_bytes\":" << g.l2_bytes
            << ",\"vram_bytes\":" << g.total << ",\"device_buffers_bytes\":" << g.buffers
            << ",\"initial_free_bytes\":" << g.initial_free
            << ",\"max_observed_free_drop_bytes\":" << g.largest_drop;
    out << "},\"workloads\":[";
    for (size_t i = 0; i < r.corpus.size(); ++i) {
        const auto &w = r.corpus[i];
        if (i) out << ',';
        out << "{\"name\":" << quote(w.name) << ",\"input_bytes\":" << w.data.size()
            << ",\"seed\":" << w.seed << ",\"fnv1a64\":\"" << std::hex << w.fingerprint << std::dec << "\"}";
    }
    out << "],\"rows\":[";
    for (size_t ri = 0; ri < r.rows.size(); ++ri) {
        const auto &row = r.rows[ri];
        const auto sum = summarize_full_row(row);
        const auto j = row.job;
        if (ri) out << ',';
        out << "{\"backend\":" << quote(j.name()) << ",\"preset\":" << quote(levels[j.level])
            << ",\"path\":" << quote(paths[j.path]) << ",\"checked\":" << (j.path == Checked)
            << ",\"decoder\":\"CPU\",\"workload_bytes\":" << row.workload_bytes
            << ",\"create_s\":" << row.creation << ",\"count\":" << row.samples.size()
            << ",\"pass_input_bytes\":" << sum.pass_raw << ",\"pass_stored_bytes\":" << sum.pass_stored
            << ",\"ratio\":" << double(sum.pass_raw) / sum.pass_stored
            << ",\"stored_pct\":" << 100.0 * sum.pass_stored / sum.pass_raw
            << ",\"encode_mb_s\":" << sum.enc_mb_s()
            << ",\"encode_median_s\":" << sum.enc.median
            << ",\"encode_min_s\":" << sum.enc.min << ",\"encode_max_s\":" << sum.enc.max
            << ",\"decode_mb_s\":" << sum.dec_mb_s()
            << ",\"decode_median_s\":" << sum.dec.median
            << ",\"decode_min_s\":" << sum.dec.min << ",\"decode_max_s\":" << sum.dec.max;
        if (row.samples.size() >= 3)
            out << ",\"encode_mad_pct\":" << sum.enc.mad_pct << ",\"decode_mad_pct\":" << sum.dec.mad_pct;
        if (j.path == Device) {
            out << ",\"queues\":2,\"device_decoder_create_s\":" << row.decoder_creation
                << ",\"device_encode_event_mb_s\":" << sum.gpu_enc_event_mb_s()
                << ",\"device_decode_mb_s\":" << sum.gpu_dec_mb_s()
                << ",\"device_decode_event_mb_s\":" << sum.gpu_dec_event_mb_s();
            if (row.samples.size() >= 3) out << ",\"device_decode_mad_pct\":" << sum.gpu_dec.mad_pct;
        }
        if (sum.sdk_calls) {
            out << ",\"cuda_sdk_decoder_create_s\":" << row.decoder_creation
                << ",\"cuda_sdk_decode_mb_s\":" << sum.sdk_dec_mb_s()
                << ",\"cuda_sdk_gpu_calls\":" << sum.sdk_gpu_calls
                << ",\"cuda_sdk_total_calls\":" << sum.sdk_calls;
            if (row.samples.size() >= 3) out << ",\"cuda_sdk_decode_mad_pct\":" << sum.sdk_dec.mad_pct;
        }
        if (auto x = full_cuda_speedup(r, row, sum)) out << ",\"encode_vs_cpu\":" << x;
        out << ",\"per_workload\":[";
        for (size_t k = 0; k < r.corpus.size(); ++k) {
            const auto ws = summarize_full_row(row, int(k));
            if (k) out << ',';
            out << "{\"name\":" << quote(r.corpus[k].name)
                << ",\"input_bytes\":" << ws.pass_raw << ",\"stored_bytes\":" << ws.pass_stored
                << ",\"stored_pct\":" << 100.0 * ws.pass_stored / ws.pass_raw
                << ",\"encode_mb_s\":" << ws.enc_mb_s() << ",\"decode_mb_s\":" << ws.dec_mb_s();
            if (j.path == Device) out << ",\"device_decode_mb_s\":" << ws.gpu_dec_mb_s();
            if (ws.sdk_calls) out << ",\"cuda_sdk_decode_mb_s\":" << ws.sdk_dec_mb_s();
            out << '}';
        }
        out << "]}";
    }
    out << "],\"cuda_batch\":[";
    for (size_t i = 0; i < r.batch_rows.size(); ++i) {
        const auto &b = r.batch_rows[i];
        const auto ew = summarize_times(b.enc_wall_s), ee = summarize_times(b.enc_event_s);
        const auto dw = summarize_times(b.dec_wall_s), de = summarize_times(b.dec_event_s);
        if (i) out << ',';
        out << "{\"preset\":\"lz\",\"chunk_bytes\":" << b.chunk_bytes
            << ",\"chunks\":" << b.chunk_count << ",\"input_bytes\":" << b.input_bytes
            << ",\"stored_bytes\":" << b.stored_bytes
            << ",\"stored_pct\":" << 100.0 * b.stored_bytes / b.input_bytes
            << ",\"count\":" << ew.count << ",\"temp_vram_bytes\":0"
            << ",\"encode_gb_s\":" << (ew.median > 0 ? b.input_bytes / ew.median / 1e9 : 0.0)
            << ",\"encode_event_gb_s\":" << (ee.median > 0 ? b.input_bytes / ee.median / 1e9 : 0.0)
            << ",\"decode_gb_s\":" << (dw.median > 0 ? b.input_bytes / dw.median / 1e9 : 0.0)
            << ",\"decode_event_gb_s\":" << (de.median > 0 ? b.input_bytes / de.median / 1e9 : 0.0)
            << ",\"encode_mad_pct\":" << ew.mad_pct << ",\"decode_mad_pct\":" << dw.mad_pct
            << ",\"cpu_sample_verified\":" << b.cpu_sample_verified << '}';
    }
    out << "],\"cpu_scaling\":";
    if (r.scaling.measured) {
        const auto &sc = r.scaling;
        const double e1 = sc.input_bytes / sc.t1_enc.median / 1e6;
        const double d1 = sc.input_bytes / sc.t1_dec.median / 1e6;
        const double ea = sc.input_bytes / sc.auto_enc.median / 1e6;
        const double da = sc.input_bytes / sc.auto_dec.median / 1e6;
        out << "{\"preset\":\"high\",\"workload\":\"prose\",\"input_bytes\":" << sc.input_bytes
            << ",\"stored_bytes\":" << sc.stored_bytes << ",\"auto_threads\":" << sc.auto_threads
            << ",\"threads_1_encode_mb_s\":" << e1 << ",\"threads_1_decode_mb_s\":" << d1
            << ",\"threads_auto_encode_mb_s\":" << ea << ",\"threads_auto_decode_mb_s\":" << da
            << ",\"encode_scaling\":" << (e1 > 0 ? ea / e1 : 0.0)
            << ",\"decode_scaling\":" << (d1 > 0 ? da / d1 : 0.0) << '}';
    } else {
        out << "null";
    }
    out << ",\"cold_probes\":[";
    for (size_t i = 0; i < r.cold_probes.size(); ++i) {
        const auto &cp = r.cold_probes[i];
        if (i) out << ',';
        out << "{\"backend\":" << quote(cp.backend) << ",\"preset\":\"high\",\"workload\":\"logs\""
            << ",\"input_bytes\":" << cp.input_bytes << ",\"stored_bytes\":" << cp.stored_bytes
            << ",\"create_ms\":" << cp.create_s * 1000.0
            << ",\"first_encode_ms\":" << cp.first_encode_s * 1000.0
            << ",\"first_decode_ms\":" << cp.first_decode_s * 1000.0 << '}';
    }
    out << "],\"skipped\":[";
    for (size_t i = 0; i < r.skipped.size(); ++i) {
        if (i) out << ',';
        out << quote(r.skipped[i]);
    }
    out << "],\"verified\":true,\"elapsed_s\":" << r.elapsed << "}\n";
}

inline void present_full(const FullReport &r) {
    const auto &sys = r.sys;
    const auto &gpu = r.gpu;
    const auto &s = bench_out_style;
    const auto &g = bench_out_glyphs;
    const std::string dot = std::string(" ") + g.dot + " ";
    const std::string times = bench_unicode_glyphs(g) ? "\xc3\x97" : "x";

    auto fmt_mb = [&](double mbps) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%s MB/s",
                      bench_commas(static_cast<uint64_t>(std::llround(mbps))).c_str());
        return std::string(buf);
    };
    auto fmt_gb = [&](double gbps) {
        char buf[32];
        if (gbps >= 1.0) std::snprintf(buf, sizeof buf, "%.2f GB/s", gbps);
        else std::snprintf(buf, sizeof buf, "%.0f MB/s", gbps * 1000.0);
        return std::string(buf);
    };
    auto fmt_mad = [&](size_t n, double m1, double m2) {
        char buf[32];
        if (n >= 3) std::snprintf(buf, sizeof buf, "%.1f / %.1f%%", m1, m2);
        else std::snprintf(buf, sizeof buf, "n=%zu", n);
        return std::string(buf);
    };

    std::printf("%sfulgur bench --full%s%s%s%s%scorpus v2 (6 %s 16 MiB)%s\n",
                s.bold, s.reset, dot.c_str(), fg_version_string(),
                sys.timestamp_utc.empty() ? "" : (dot + sys.timestamp_utc).c_str(),
                dot.c_str(), times.c_str(),
                sys.compiler.empty() ? "" : (dot + sys.compiler).c_str());
    std::printf("os   %s %s (%s, %s)\n", sys.os.c_str(), sys.os_version.c_str(),
                sys.arch.c_str(), sys.isa.c_str());
    std::string cpu_line = "cpu  " + (sys.cpu.empty() ? std::string("unknown") : sys.cpu);
    if (sys.cores || sys.logical) {
        cpu_line += dot;
        if (sys.cores) cpu_line += std::to_string(sys.cores) + "C/";
        if (sys.logical) cpu_line += std::to_string(sys.logical) + "T";
        if (sys.available && sys.available != sys.logical)
            cpu_line += " (" + std::to_string(sys.available) + " avail)";
    }
    if (sys.ram) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.1f GiB RAM", double(sys.ram) / 1024.0 / MiB);
        cpu_line += dot + buf;
    }
    std::printf("%s\n", cpu_line.c_str());
    if (!gpu.model.empty()) {
        std::printf("gpu  %s%s%.1f GiB%ssm_%d%d (%d SMs)%sdriver %d%sinit %.1f ms\n",
                    gpu.model.c_str(), dot.c_str(), double(gpu.total) / 1024.0 / MiB,
                    dot.c_str(), gpu.major, gpu.minor, gpu.sm_count,
                    dot.c_str(), gpu.driver, dot.c_str(), gpu.init * 1000.0);
    }

    auto has_section = [&](fg_backend b, bool device_only) {
        for (const auto &row : r.rows)
            if (row.job.backend == b && (row.job.path == Device) == device_only) return true;
        return false;
    };

    if (has_section(FG_BACKEND_CPU, false)) {
        std::printf("\n%sHost & Streaming — CPU%s  (median wall rates, byte-verified)\n", s.bold, s.reset);
        std::printf("%s%-10s%-9s%13s%13s%8s%8s%4s   %-13s%s%s\n", s.accent,
                    "preset", "path", "encode", "restore", "stored", "ratio", "n", "mad (e/d)", "notes", s.reset);
        for (const auto &row : r.rows) {
            if (row.job.backend != FG_BACKEND_CPU) continue;
            const auto sum = summarize_full_row(row);
            char st[16], rt[16];
            std::snprintf(st, sizeof st, "%.1f%%", 100.0 * sum.pass_stored / sum.pass_raw);
            std::snprintf(rt, sizeof rt, "%.2f%s", double(sum.pass_raw) / sum.pass_stored, times.c_str());
            const char *note = (row.workload_bytes < 16 * MiB) ? "24 MiB slice" : "";
            std::printf("%-10s%-9s%13s%13s%8s%8s%4zu   %-13s%s\n",
                        levels[row.job.level], paths[row.job.path],
                        fmt_mb(sum.enc_mb_s()).c_str(), fmt_mb(sum.dec_mb_s()).c_str(),
                        st, rt, row.samples.size(),
                        fmt_mad(row.samples.size(), sum.enc.mad_pct, sum.dec.mad_pct).c_str(), note);
        }
    }

    if (has_section(FG_BACKEND_CUDA, false)) {
        std::printf("\n%sHost & Streaming — CUDA%s  (PCIe included, CPU + SDK restore)\n", s.bold, s.reset);
        std::printf("%s%-10s%-9s%13s%13s%13s%8s%4s   %-12s%s%s\n", s.accent,
                    "preset", "path", "encode", "cpu dec", "sdk dec", "stored", "n", "mad (e/d)", "vs cpu", s.reset);
        for (const auto &row : r.rows) {
            if (row.job.backend != FG_BACKEND_CUDA || row.job.path == Device) continue;
            const auto sum = summarize_full_row(row);
            char st[16], spd[24]{};
            std::snprintf(st, sizeof st, "%.1f%%", 100.0 * sum.pass_stored / sum.pass_raw);
            if (auto x = full_cuda_speedup(r, row, sum))
                std::snprintf(spd, sizeof spd, "%.2f%s", x, times.c_str());
            const std::string sdk_str = sum.sdk_calls ? fmt_mb(sum.sdk_dec_mb_s()) : std::string("-");
            std::printf("%-10s%-9s%13s%13s%13s%8s%4zu   %-12s%s\n",
                        levels[row.job.level], paths[row.job.path],
                        fmt_mb(sum.enc_mb_s()).c_str(), fmt_mb(sum.dec_mb_s()).c_str(),
                        sdk_str.c_str(), st, row.samples.size(),
                        fmt_mad(row.samples.size(), sum.enc.mad_pct, sum.dec.mad_pct).c_str(), spd);
        }
    }

    if (has_section(FG_BACKEND_CUDA, true)) {
        std::printf("\n%sResident VRAM — CUDA Device API%s  (PCIe excluded, GPU decode verified)\n", s.bold, s.reset);
        std::printf("%s%-10s%13s%13s%13s%13s%8s%4s   %s%s\n", s.accent,
                    "preset", "enc (wall)", "enc (gpu)", "dec (wall)", "dec (gpu)", "stored", "n", "mad (e/d)", s.reset);
        for (const auto &row : r.rows) {
            if (row.job.path != Device) continue;
            const auto sum = summarize_full_row(row);
            char st[16];
            std::snprintf(st, sizeof st, "%.1f%%", 100.0 * sum.pass_stored / sum.pass_raw);
            std::printf("%-10s%13s%13s%13s%13s%8s%4zu   %s\n",
                        levels[row.job.level],
                        fmt_gb(sum.enc_mb_s() / 1000.0).c_str(),
                        fmt_gb(sum.gpu_enc_event_mb_s() / 1000.0).c_str(),
                        fmt_gb(sum.gpu_dec_mb_s() / 1000.0).c_str(),
                        fmt_gb(sum.gpu_dec_event_mb_s() / 1000.0).c_str(),
                        st, row.samples.size(),
                        fmt_mad(row.samples.size(), sum.enc.mad_pct, sum.gpu_dec.mad_pct).c_str());
        }
    }

    if (!r.batch_rows.empty()) {
        std::printf("\n%sBatched VRAM — CUDA FG_LZ%s  (64 MiB mixed corpus, 0 B temp workspace)\n", s.bold, s.reset);
        std::printf("%s%-10s%8s%13s%13s%13s%8s%4s   %s%s\n", s.accent,
                    "chunk", "chunks", "enc (wall)", "dec (wall)", "dec (gpu)", "stored", "n", "mad (e/d)", s.reset);
        for (const auto &b : r.batch_rows) {
            const auto ew = summarize_times(b.enc_wall_s);
            const auto dw = summarize_times(b.dec_wall_s), de = summarize_times(b.dec_event_s);
            char ch[16], st[16];
            std::snprintf(ch, sizeof ch, "%zu KiB", b.chunk_bytes / 1024);
            std::snprintf(st, sizeof st, "%.1f%%", 100.0 * b.stored_bytes / b.input_bytes);
            std::printf("%-10s%8zu%13s%13s%13s%8s%4zu   %s\n",
                        ch, b.chunk_count,
                        fmt_gb(b.input_bytes / ew.median / 1e9).c_str(),
                        fmt_gb(b.input_bytes / dw.median / 1e9).c_str(),
                        fmt_gb(b.input_bytes / de.median / 1e9).c_str(),
                        st, ew.count, fmt_mad(ew.count, ew.mad_pct, dw.mad_pct).c_str());
        }
    }

    // Per-workload breakdown for headline buffer rows (High & Extreme on each tested backend).
    {
        std::vector<const FullRow *> focus;
        for (const auto &row : r.rows) {
            if (row.job.path != Buffer) continue;
            if (r.opt.level || row.job.level == FG_HIGH || row.job.level == FG_EXTREME)
                focus.push_back(&row);
        }
        if (!focus.empty()) {
            auto short_rate = [](double mb) -> std::string {
                char b[16];
                if (mb >= 10000.0) std::snprintf(b, sizeof b, "%.1fk", mb / 1000.0);
                else std::snprintf(b, sizeof b, "%.0f", mb);
                return b;
            };
            std::printf("\n%sPer-Workload Breakdown%s  (stored%% @ enc / cpu-dec MB/s)\n", s.bold, s.reset);
            std::printf("%s%-14s", s.accent, "mode");
            for (const auto &w : r.corpus) std::printf("%-16s", w.name);
            std::printf("%s\n", s.reset);
            for (const FullRow *row : focus) {
                std::string lbl = std::string(row->job.name()) + " " + levels[row->job.level];
                std::printf("%-14s", lbl.c_str());
                for (size_t k = 0; k < r.corpus.size(); ++k) {
                    const auto ws = summarize_full_row(*row, int(k));
                    char cell[32];
                    std::snprintf(cell, sizeof cell, "%.0f%% %s/%s",
                                  100.0 * ws.pass_stored / ws.pass_raw,
                                  short_rate(ws.enc_mb_s()).c_str(),
                                  short_rate(ws.dec_mb_s()).c_str());
                    std::printf("%-16s", cell);
                }
                std::putchar('\n');
            }
        }
    }

    if (r.scaling.measured || !r.cold_probes.empty()) {
        std::printf("\n%sDiagnostics%s\n", s.bold, s.reset);
        if (r.scaling.measured) {
            const auto &sc = r.scaling;
            const double e1 = sc.input_bytes / sc.t1_enc.median / 1e6;
            const double d1 = sc.input_bytes / sc.t1_dec.median / 1e6;
            const double ea = sc.input_bytes / sc.auto_enc.median / 1e6;
            const double da = sc.input_bytes / sc.auto_dec.median / 1e6;
            std::printf("  CPU scaling (high, 16 MiB prose):  1T %.0f / %.0f MB/s  ->  auto (%uT) %.0f / %.0f MB/s  (%.2f%s enc, %.2f%s dec)\n",
                        e1, d1, sc.auto_threads, ea, da,
                        e1 > 0 ? ea / e1 : 0.0, times.c_str(),
                        d1 > 0 ? da / d1 : 0.0, times.c_str());
        }
        for (const auto &cp : r.cold_probes) {
            std::printf("  Fresh %-4s high (%zu MiB logs):  create %.2f ms  first enc %.2f ms  dec %.2f ms\n",
                        cp.backend.c_str(), cp.input_bytes / MiB,
                        cp.create_s * 1000.0, cp.first_encode_s * 1000.0, cp.first_decode_s * 1000.0);
        }
    }

    if (r.opt.verbose) {
        std::printf("\n%sCorpus v2 Fingerprints (FNV-1a 64-bit)%s\n", s.bold, s.reset);
        for (const auto &w : r.corpus)
            std::printf("  %-8s %zu bytes  %016llx\n", w.name, w.data.size(),
                        static_cast<unsigned long long>(w.fingerprint));
    }
    for (const auto &reason : r.skipped) std::printf("Skipped  %s\n", reason.c_str());

    uint64_t roundtrips = 0;
    for (const auto &row : r.rows) roundtrips += row.samples.size() * r.corpus.size();
    for (const auto &b : r.batch_rows) roundtrips += b.enc_wall_s.size() * b.chunk_count;
    std::string footer;
    footer += s.ok;
    footer += g.ok;
    footer += s.reset;
    footer += ' ';
    footer += bench_commas(roundtrips) + " verified round trips";
    char sec_buf[32];
    std::snprintf(sec_buf, sizeof sec_buf, "%.1f s", r.elapsed);
    footer += s.dim + dot + s.reset + sec_buf;
    if (r.rss) {
        char rss_buf[48];
        std::snprintf(rss_buf, sizeof rss_buf, "peak RSS %.0f MiB", double(r.rss) / MiB);
        footer += s.dim + dot + s.reset + rss_buf;
    }
    if (gpu.largest_drop) {
        char vbuf[48];
        std::snprintf(vbuf, sizeof vbuf, "VRAM drop %.0f MiB", double(gpu.largest_drop) / MiB);
        footer += s.dim + dot + s.reset + vbuf;
    }
    std::printf("\n%s\n", footer.c_str());
    if (!r.opt.save_path.empty())
        std::printf("Saved JSON report to %s\n", r.opt.save_path.c_str());
    else if (!r.opt.quiet)
        std::printf("%sTip: pass --save fulgur-bench.json to save a shareable machine-readable report.%s\n",
                    s.dim, s.reset);
}
