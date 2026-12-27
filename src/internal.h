#pragma once
#include "fulgur.h"

struct GpuEncoder;
#if defined(FG_BENCHMARK) || defined(FG_CUDA_DEVICE_API)
struct CUstream_st;
#endif

namespace fg {
using byte = uint8_t;
void clear_last_error() noexcept;
void set_last_error(const char *message) noexcept;
void set_last_error_detail(fg_status status, int os_error, int gpu_error,
                           const char *fmt, ...) noexcept;
void *alloc_page_aligned(size_t bytes) noexcept;
void free_page_aligned(void *ptr) noexcept;
// Optional two-slot accelerator, owned by the thread driving stream I/O.
struct StreamAccelerator {
    virtual void set_version(unsigned) {}
    // After successful finish, the same slot can lend its upload buffer
    // for subsequent ranges, including CPU fallback and serial replay.
    virtual byte *finished_input(unsigned) { return nullptr; }
    virtual fg_status submit(unsigned index, const byte *src, size_t size, byte *dst,
                             size_t raw, bool &accepted) = 0;
    // On successful direct publication finish may replace *view, initially
    // pointing to dst. The writer consumes the view before slot reuse.
    virtual fg_status finish(unsigned index, byte *dst, const byte **view = nullptr) = 0;
    // Optional GPU inverse BWT acceleration for large FBW members.
    // Return FG_OK if handled, FG_BAD_DATA if checkpoint validation failed,
    // or FG_UNSUPPORTED to fall back cleanly to portable CPU inverse BWT.
    virtual fg_status fbw_inverse_bwt(const byte *, byte *, unsigned,
                                      const unsigned *, unsigned) {
        return FG_UNSUPPORTED;
    }
};
fg_status accelerated_stream(fg_read_fn, fg_write_fn, void *, StreamAccelerator &);
constexpr unsigned min_tile = 8192;
constexpr unsigned max_tile = 16384;
constexpr unsigned batch = 8 << 20;
constexpr unsigned record = 12;
constexpr unsigned legacy_group_size = 1 << 20;
constexpr unsigned largest_record = 1u << 18;
constexpr unsigned adaptive_history_size = 64 << 20;
constexpr unsigned group_size = batch;
constexpr byte magic[] = {'F', 'U', 'L', 'G', 7, 0, 0, 0};
constexpr byte fbw_magic[] = {'F', 'B', 'W', 53, 18, 26};
constexpr byte extreme_magic[] = {'F', 'B', 'W', 56, 21, 30};
constexpr bool is_fbw(fg_preset preset) { return preset == FG_EXTREME; }
constexpr unsigned fbw_block_size = 1u << fbw_magic[5];
constexpr byte end[record] = {};

// Consume through the FBW terminator. The enclosing frame owns the EOF check.
fg_status fbw_inspect(const byte *header, fg_read_fn reader, void *user);
fg_status fbw_decompress(const void *src, size_t size, void *dst, size_t capacity,
                         size_t *written, StreamAccelerator *gpu = nullptr);
fg_status fbw_decompress_stream(const byte *header, fg_read_fn reader, fg_write_fn writer,
                              void *user, bool pipeline, StreamAccelerator *gpu = nullptr);
constexpr unsigned entropy_flag = 1u << 31;
constexpr unsigned linked_flag = 1u << 30;
constexpr unsigned repeat_flag = 1u << 29;
constexpr unsigned split_flag = 1u << 28;
constexpr unsigned slot_flag = 1u << 27;
constexpr unsigned short_repeat_flag = 1u << 26;
constexpr unsigned adaptive_flag = 1u << 25;
constexpr unsigned rep0_literal_flag = 1u << 24;
constexpr unsigned contextual_group_version = 10;
constexpr byte magic_v10[] = {'F', 'U', 'L', 'G', contextual_group_version, 0, 0, 0};
constexpr unsigned striped_rans_version = 12;
constexpr unsigned run_version = 64;
constexpr unsigned superblock_tiles = largest_record / max_tile;
constexpr unsigned superblock_size = superblock_tiles * max_tile;
constexpr unsigned direct_rans_flag = 1u << 23;
constexpr unsigned structured_entropy_flag = 1u << 22;
constexpr unsigned shared_rans_flag = 1u << 21;
constexpr unsigned shared_rans_install_flag = 1u << 20;
constexpr unsigned shared_rans_models = 7;
constexpr unsigned shared_rans_stripes = 4;
constexpr unsigned shared_rans_group_records = 32;
constexpr unsigned shared_rans_group_header = 3;
constexpr unsigned shared_rans_max_tables = shared_rans_group_header +
                                           shared_rans_models * (1u + 3u * 256u);
constexpr unsigned sppe_max_period = 256;
constexpr unsigned sppe_max_models = 7;
constexpr unsigned sppe_max_code_bits = 11;
constexpr unsigned sppe_lut_size = 1u << sppe_max_code_bits;

inline unsigned reverse_code_bits(unsigned code, unsigned length) {
    unsigned reversed = 0;
    for (unsigned i = 0; i < length; ++i) {
        reversed = (reversed << 1) | (code & 1u);
        code >>= 1;
    }
    return reversed;
}
constexpr unsigned sppe_max_streams = 8;
constexpr unsigned ans12_bits = 12;
constexpr unsigned ans12_scale = 1u << ans12_bits;
constexpr unsigned ans12_lower = 1u << 23;
constexpr unsigned ans16_lower = 1u << 16;
constexpr unsigned direct_rans_max_lanes = 32;
constexpr unsigned direct_rans_interleaved_flag = 1u << 5;
constexpr unsigned direct_rans_warp_lanes = 32;
constexpr unsigned direct_rans_max_groups = 8;
constexpr unsigned ans_lanes = 16;
constexpr unsigned ans_bits = 10;
constexpr unsigned ans_scale = 1u << ans_bits;
constexpr unsigned ans_lower = 1u << 23;
constexpr unsigned tile_size(fg_preset preset) {
    return preset == FG_LZ ? min_tile : max_tile;
}

#ifdef __CUDACC__
#define FG_HOST_DEVICE __host__ __device__
#else
#define FG_HOST_DEVICE
#endif
struct recent_distances {
    unsigned first = 0, second = 0, third = 0;

    FG_HOST_DEVICE unsigned code(unsigned distance) const {
        if (distance == first) return 0;
        if (distance == second) return 1;
        if (distance == third) return 2;
        return distance + 2;
    }
    FG_HOST_DEVICE unsigned resolve(unsigned code) const {
        if (code == 0) return first;
        if (code == 1) return second;
        if (code == 2) return third;
        return code - 2;
    }
    FG_HOST_DEVICE void use(unsigned distance) {
        if (distance == first) return;
        if (distance != second) third = second;
        second = first;
        first = distance;
    }
};
#undef FG_HOST_DEVICE

#ifdef FG_CUDA
fg_status gpu_create(GpuEncoder **encoder, fg_preset preset, int device);
struct FastBatchTile { uint32_t src_off, raw_len, dst_off; };
fg_status gpu_fast_batch(GpuEncoder &enc, const FastBatchTile *tiles, unsigned count,
                         const void *const *sources, const byte *&result);
fg_status gpu_create_lazy_peer(GpuEncoder **peer, const GpuEncoder &encoder);
fg_status gpu_create_peer(GpuEncoder **peer, const GpuEncoder &encoder, bool shared_staging = false);
GpuEncoder *gpu_create_buffer_peer(GpuEncoder &encoder);
unsigned gpu_extreme_limit(const GpuEncoder &encoder);
void gpu_device_profile(const GpuEncoder &encoder, unsigned &sm_count,
                        unsigned &bus_bits, unsigned &mem_clock_khz) noexcept;
byte *gpu_allocate_upload_slab(const GpuEncoder &encoder, size_t bytes, bool &registered);
void gpu_free_upload_slab(const GpuEncoder &encoder, byte *buffer, bool registered);
fg_status gpu_trim(GpuEncoder *encoder);
void gpu_device_reset(int device);
fg_status encoder_trim(fg_encoder *encoder);
fg_status encoder_compress_batch_records(fg_encoder *encoder, unsigned lane,
                                         const byte *src, unsigned size,
                                         byte *dst, size_t capacity, unsigned *written,
                                         bool pinned_io = false);
fg_status encoder_prepare_lane(fg_encoder *encoder, unsigned lane);
void gpu_destroy(GpuEncoder *encoder);
fg_status gpu_compress(GpuEncoder *encoder, const byte *src, unsigned size,
                       byte *dst, size_t capacity, unsigned *written, const byte **borrowed = nullptr,
                       byte *shared_staging = nullptr, bool compact_raw = false);
#ifdef FG_BWT
// Optional FBW v56 Extreme GPU driver, defined in fbw.cu.
namespace fbw {
struct Encoder;
fg_status create_encoder(Encoder **encoder, int device);
fg_status trim_encoder(Encoder *encoder);
void destroy_encoder(Encoder *encoder);
fg_status encode_member(Encoder *encoder, const byte *src, unsigned size, byte *dst,
                        size_t capacity, unsigned *written);
}
#endif
#ifdef FG_BENCHMARK
struct gpu_metrics {
    double encode_ms = 0, compact_ms = 0;
    double upload_ms = 0, directory_ms = 0, lz_ms = 0, entropy_ms = 0, download_ms = 0;
    double keys_ms = 0, sort_ms = 0, verify_ms = 0;
    double prep_ms = 0, price_ms = 0, emit_ms = 0;
    size_t device_bytes = 0, pinned_bytes = 0;
    size_t batches = 0, queues = 0;
};
// A null result starts a fresh interval. Finish only after all workers join.
fg_status gpu_measure_context(GpuEncoder *encoder, gpu_metrics *result);
fg_status gpu_measure(fg_encoder *encoder, gpu_metrics *metrics);
#endif
#if defined(FG_BENCHMARK) || defined(FG_CUDA_DEVICE_API)
fg_status gpu_create_device_encoder(GpuEncoder **encoder, fg_preset preset, int device);
// Enqueue one complete archive across matching device contexts. Input (16-byte aligned),
// archive (4-byte aligned) and written (size_t aligned) are disjoint device allocations.
// With a caller stream on the same device, input is ready after its preceding work
// and the archive and size are available to subsequent work on that stream.
// Without a caller stream, input must be ready before calling and the caller must
// synchronize all queues for completion. Use the queues exclusively until completion.
// High may read route metadata back during submission. Capacity must cover
// fg_compress_bound(size).
fg_status gpu_compress_device(GpuEncoder *const *queues, unsigned count,
                              const byte *input, size_t size,
                              byte *archive, size_t capacity, size_t *written,
                              CUstream_st *caller_stream = nullptr);
fg_status gpu_synchronize(GpuEncoder *encoder);
#endif
#ifdef FG_BENCHMARK
struct literal_observer {
    void *user;
    void (*observe)(void *, const byte *, unsigned, unsigned, unsigned);
    void (*finish)(void *, bool, bool);
    void (*field)(void *, unsigned, unsigned) = nullptr;
    void (*match)(void *, unsigned) = nullptr;

    void literals(const byte *tile, unsigned offset, unsigned size, unsigned history) const {
        observe(user, tile, offset, size, history);
    }
    void record_end(bool entropy, bool split) const { finish(user, entropy, split); }
    void control(unsigned kind, unsigned value) const {
        if (field) field(user, kind, value);
    }
    void matched(unsigned distance) const {
        if (match) match(user, distance);
    }
};
fg_status decompress_observed(const void *src, size_t size, void *dst, size_t capacity,
                              size_t *written, literal_observer observer);
#endif
#endif
}
