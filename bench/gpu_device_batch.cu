#include "internal.h"
#ifdef FG_CUDA_DEVICE_API
#include "fulgur_cuda.h"
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<fg::byte>;

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

void check(cudaError_t error) {
    require(error == cudaSuccess, cudaGetErrorString(error));
}

void check(fg_status result) {
    require(result == FG_OK, fg_status_string(result));
}

template<class T>
auto device_buffer(size_t bytes) {
    T *pointer = nullptr;
    if (bytes) check(cudaMalloc(&pointer, bytes));
    return std::unique_ptr<T, decltype(&cudaFree)>(pointer, cudaFree);
}

struct HostInput {
    size_t size;
    Bytes pageable;
    std::unique_ptr<fg::byte, decltype(&cudaFreeHost)> page_locked{nullptr, cudaFreeHost};

    fg::byte *data() {
        return page_locked ? page_locked.get() : pageable.data();
    }
};

HostInput read_input(const char *path, uint64_t start, bool whole, bool page_locked) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(file.good() && file.tellg() >= 0, "Unable to read input size");
    const auto size = static_cast<uint64_t>(file.tellg());
    require(start <= size, "Batch offset lies beyond end of input");
    const auto bytes_to_read = whole ? size - start : std::min<uint64_t>(size - start, fg::batch);
    require(bytes_to_read <= 512u * 1024 * 1024, "Benchmark input exceeds 512 MiB");
    HostInput input{static_cast<size_t>(bytes_to_read), {}};
    if (input.size == 0) return input;
    if (page_locked) {
        fg::byte *buffer = nullptr;
        check(cudaMallocHost(&buffer, input.size));
        input.page_locked.reset(buffer);
    } else {
        input.pageable.resize(input.size);
    }
    file.seekg(static_cast<std::streamoff>(start));
    require(bool(file.read(reinterpret_cast<char *>(input.data()), input.size)),
            "Unable to read requested input");
    return input;
}
}

int main(int argc, char **argv) try {
    require(argc >= 4 && argc <= 10,
            "Usage: fg_device_bench fast|balanced|high INPUT OFFSET [--whole] [--reverse] "
            "[--queues=1..8] [--check-caller-stream] [--page-locked-input] [--decode]");
    bool whole = false, reverse = false, check_caller_stream = false;
    bool page_locked = false;
#ifdef FG_CUDA_DEVICE_API
    bool decode = false;
#endif
    unsigned queue_count = 0;
    for (int i = 4; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option == "--whole" && !whole) whole = true;
        else if (option == "--reverse" && !reverse) reverse = true;
        else if (option == "--check-caller-stream" && !check_caller_stream) check_caller_stream = true;
        else if (option == "--page-locked-input" && !page_locked) page_locked = true;
#ifdef FG_CUDA_DEVICE_API
        else if (option == "--decode" && !decode) decode = true;
#else
        else if (option == "--decode") require(false, "--decode requires FULGUR_CUDA_DEVICE_API=ON");
#endif
        else if (!queue_count && option.size() == 10 && option.substr(0, 9) == "--queues=" &&
                 option.back() >= '1' && option.back() <= '8')
            queue_count = unsigned(option.back() - '0');
        else require(false, "Unknown or repeated option");
    }
    if (!queue_count) queue_count = 1;
    const std::string_view mode = argv[1];
    require(mode == "fast" || mode == "balanced" || mode == "high", "Unknown CUDA preset");
    const fg_preset preset = mode == "fast" ? FG_FAST : mode == "balanced" ? FG_BALANCED : FG_HIGH;
    char *end = nullptr;
    const auto offset = std::strtoull(argv[3], &end, 10);
    require(*argv[3] && !*end && *argv[3] != '-', "Invalid input offset");
    auto input = read_input(argv[2], offset, whole, page_locked);
    const size_t size = input.size;
    const auto *source = input.data();
    const size_t bound = fg_compress_bound(size);
    auto device_input = device_buffer<fg::byte>(std::max<size_t>(size, 1));
    auto device_archive = device_buffer<fg::byte>(bound);
    auto device_written = device_buffer<size_t>(sizeof(size_t));
    if (size) check(cudaMemcpy(device_input.get(), source, size, cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());

    std::vector<std::unique_ptr<GpuEncoder, decltype(&fg::gpu_destroy)>> device_encoders;
    std::vector<GpuEncoder *> queues(queue_count);
    for (unsigned i = 0; i < queue_count; ++i) {
        check(fg::gpu_create_device_encoder(&queues[i], preset, 0));
        device_encoders.emplace_back(queues[i], fg::gpu_destroy);
    }
    fg_encoder *host = nullptr;
    check(fg_encoder_create_with_backend(&host, preset, FG_BACKEND_CUDA, 0));
    const std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)> host_encoder(host, fg_encoder_destroy);
    const auto submit = [&](size_t capacity) {
        return fg::gpu_compress_device(queues.data(), queue_count, size ? device_input.get() : nullptr, size,
                                       device_archive.get(), capacity, device_written.get());
    };
    require(submit(bound - 1) == FG_NO_SPACE, "Device encoder accepted a short destination");

    Bytes chunk(std::min<size_t>(bound, 1u << 20)), expected(bound), restored(size);
#ifdef FG_CUDA_DEVICE_API
    fg_cuda_decoder *handle = nullptr;
    if (decode) check(fg_cuda_decoder_create(&handle));
    std::unique_ptr<fg_cuda_decoder, decltype(&fg_cuda_decoder_destroy)>
        decoder(handle, fg_cuda_decoder_destroy);
    auto device_restored = device_buffer<fg::byte>(decode ? std::max<size_t>(size, 1) : 0);
    auto device_result = device_buffer<fg_cuda_decode_result>(decode ? sizeof(fg_cuda_decode_result) : 0);
#endif
    size_t expected_size = 0;
    for (int iteration = 0; iteration <= 4; ++iteration) {
        const auto encode_host = [&] {
            const auto start = Clock::now();
            check(fg_compress(host, source, size, expected.data(), expected.size(), &expected_size));
            return Clock::now() - start;
        };
        const auto encode_device = [&] {
            const auto start = Clock::now();
            check(submit(bound));
            for (unsigned i = 0; i < queue_count; ++i) check(fg::gpu_synchronize(queues[i]));
            return Clock::now() - start;
        };
        Clock::duration host_time{}, device_time{};
        if ((iteration % 2 == 0) != reverse) {
            host_time = encode_host();
            device_time = encode_device();
        } else {
            device_time = encode_device();
            host_time = encode_host();
        }
        size_t actual_size = 0;
        check(cudaMemcpy(&actual_size, device_written.get(), sizeof(actual_size), cudaMemcpyDeviceToHost));
        require(actual_size <= bound, "Device archive exceeds destination capacity");
#ifdef FG_CUDA_DEVICE_API
        Clock::duration decode_time{};
        if (decode) {
            const auto start = Clock::now();
            check(fg_cuda_decompress(decoder.get(), device_archive.get(), actual_size,
                                     size ? device_restored.get() : nullptr, size, device_result.get(), nullptr));
            decode_time = Clock::now() - start;
            fg_cuda_decode_result result{};
            check(cudaMemcpy(&result, device_result.get(), sizeof(result), cudaMemcpyDeviceToHost));
            require(result.status == FG_OK && result.written == size, "Invalid device decode result");
            if (size) check(cudaMemcpy(restored.data(), device_restored.get(), size, cudaMemcpyDeviceToHost));
            require(!size || std::equal(restored.begin(), restored.end(), source),
                    "Device archive failed GPU reconstruction");
        }
#endif
        require(actual_size == expected_size, "Host and device archive sizes differ");
        for (size_t start = 0; start < actual_size; start += chunk.size()) {
            const size_t bytes = std::min(chunk.size(), actual_size - start);
            check(cudaMemcpy(chunk.data(), device_archive.get() + start, bytes, cudaMemcpyDeviceToHost));
            require(std::equal(chunk.data(), chunk.data() + bytes, expected.data() + start),
                    "Complete device and host archives differ");
        }
        size_t decoded = 0;
        check(fg_decompress(expected.data(), expected_size, restored.data(), restored.size(), &decoded));
        require(decoded == size && (!size || std::equal(restored.begin(), restored.end(), source)),
                "Device archive failed CPU reconstruction");
        using Milliseconds = std::chrono::duration<double, std::milli>;
        std::printf("%s,%llu,%d,%zu,%zu,%.6f,%.6f", argv[1], offset, iteration, size, actual_size,
                    Milliseconds(host_time).count(), Milliseconds(device_time).count());
#ifdef FG_CUDA_DEVICE_API
        if (decode) std::printf(",%.6f", Milliseconds(decode_time).count());
#endif
        std::putchar('\n');
    }
    if (check_caller_stream) {
        cudaStream_t stream = nullptr;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto produced_input = device_buffer<fg::byte>(std::max<size_t>(size, 1));
        size_t *actual_size = nullptr;
        check(cudaMallocHost(&actual_size, sizeof(*actual_size)));
        check(cudaMemsetAsync(device_written.get(), 0, sizeof(*actual_size), stream));
        check(cudaMemsetAsync(device_archive.get(), 0, bound, stream));
        if (size) {
            check(cudaMemsetAsync(produced_input.get(), 0, size, stream));
            // Give unordered encoder work a chance to observe the poisoned input.
            check(cudaLaunchHostFunc(stream, [](void *) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }, nullptr));
            check(cudaMemcpyAsync(produced_input.get(), device_input.get(), size,
                                  cudaMemcpyDeviceToDevice, stream));
        }
        check(fg::gpu_compress_device(queues.data(), queue_count, size ? produced_input.get() : nullptr,
                                      size, device_archive.get(), bound, device_written.get(), stream));
        check(cudaMemcpyAsync(actual_size, device_written.get(), sizeof(*actual_size),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        require(*actual_size == expected_size, "Caller stream observed an incorrect archive size");
        for (size_t start = 0; start < expected_size; start += chunk.size()) {
            const size_t bytes = std::min(chunk.size(), expected_size - start);
            check(cudaMemcpy(chunk.data(), device_archive.get() + start, bytes, cudaMemcpyDeviceToHost));
            require(std::equal(chunk.data(), chunk.data() + bytes, expected.data() + start),
                    "Caller stream archive differs from the verified host archive");
        }
        check(cudaFreeHost(actual_size));
        check(cudaStreamDestroy(stream));
    }
} catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
