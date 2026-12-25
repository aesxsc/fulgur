#ifndef FULGUR_H
#define FULGUR_H
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32) && defined(FG_SHARED)
#  ifdef FG_BUILDING
#    define FG_API __declspec(dllexport)
#  else
#    define FG_API __declspec(dllimport)
#  endif
#elif defined(FG_SHARED) && (defined(__GNUC__) || defined(__clang__))
#  define FG_API __attribute__((visibility("default")))
#else
#  define FG_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fg_encoder fg_encoder;
typedef struct fg_decoder fg_decoder;
typedef enum fg_status {
    FG_OK, FG_INVALID_ARGUMENT, FG_NO_SPACE, FG_BAD_DATA, FG_UNSUPPORTED,
    FG_NO_MEMORY, FG_GPU_ERROR, FG_IO_ERROR
} fg_status;
typedef enum fg_preset {
    FG_FAST = 1, FG_BALANCED = 2, FG_HIGH = 3,
    FG_MAX_RATIO = 4 /* deprecated: use FG_EXTREME */,
    FG_EXTREME = 5
} fg_preset;
typedef enum fg_backend {
    FG_BACKEND_NONE = 0, FG_BACKEND_AUTO, FG_BACKEND_CPU, FG_BACKEND_CUDA
} fg_backend;
enum {
    FG_FEATURE_CUDA = 1u << 0,             /* CUDA host encoding */
    FG_FEATURE_CUDA_DEVICE_API = 1u << 1,  /* device buffers and CUDA decoding */
    FG_FEATURE_CUDA_MAX_RATIO = 1u << 2    /* CUDA Max Ratio and Extreme host encoding */
};
/* Version of the linked library, including any prerelease suffix. The string
   remains valid while the library is loaded and must not be freed. */
FG_API const char *fg_version_string(void);
/* Compiled features, independent of the driver or available GPUs. Software
   compression and restoration are always included. Ignore unknown bits. */
FG_API uint32_t fg_build_features(void);

typedef enum fg_format {
    FG_FORMAT_UNKNOWN = 0, FG_FORMAT_FULG = 1, FG_FORMAT_FBW = 2, FG_FORMAT_FGAR = 3
} fg_format;
enum {
    FG_FRAME_CHECKED = 1u << 0,     /* wrapped in FGIC XXH3-128 envelope */
    FG_FRAME_SIZE_KNOWN = 1u << 1   /* decoded_size is exact (complete FULG frame) */
};
typedef struct fg_frame_info {
    uint32_t struct_size;           /* caller sets sizeof(fg_frame_info) before call */
    uint32_t format;                /* fg_format value */
    uint32_t version;               /* format version byte/number */
    uint32_t flags;                 /* bitmask of FG_FRAME_* */
    uint64_t decoded_size;          /* uncompressed bytes if FG_FRAME_SIZE_KNOWN, else 0 */
    uint64_t record_count;          /* number of data records scanned (FULG) */
} fg_frame_info;

/* Legacy CUDA-only constructor. Device -1 selects the default device. */
FG_API fg_status fg_encoder_create(fg_encoder **encoder, fg_preset preset, int device);
/* Use each context from one operation at a time. Independent encoder contexts
   can be used concurrently. CPU and AUTO require device -1. AUTO chooses CUDA
   when initialization succeeds, otherwise CPU. The backend remains fixed for
   the context. CUDA encoding uses the selected device's primary context and
   preserves the caller's current CUDA context, including across stream callbacks.
   A failed create sets *encoder to NULL. */
FG_API fg_status fg_encoder_create_with_backend(fg_encoder **encoder, fg_preset preset,
                                               fg_backend backend, int device);
/* Returns FG_BACKEND_NONE for NULL. */
FG_API fg_backend fg_encoder_backend(const fg_encoder *encoder);
/* Release idle host and GPU staging/scratch workspaces without destroying the
   encoder or its CUDA context. Safe to call repeatedly between operations. */
FG_API fg_status fg_encoder_trim(fg_encoder *encoder);
FG_API void fg_encoder_destroy(fg_encoder *encoder);

/* Reusable portable host decoder context. Keeps a lazily created worker pool
   across repeated batch decodes and releases idle workers on trim.
   Use each context from one operation at a time; independent contexts are
   thread-safe. */
FG_API fg_status fg_decoder_create(fg_decoder **decoder);
FG_API fg_status fg_decoder_decompress(fg_decoder *decoder, const void *src, size_t size,
                                       void *dst, size_t capacity, size_t *written);
FG_API fg_status fg_decoder_decompress_batch(fg_decoder *decoder, const void *const *srcs,
                                             const size_t *src_sizes, void *const *dsts,
                                             const size_t *dst_capacities, size_t *written,
                                             fg_status *statuses, size_t count);
FG_API fg_status fg_decoder_trim(fg_decoder *decoder);
FG_API void fg_decoder_destroy(fg_decoder *decoder);
/* Capacity bounds for fg_compress and fg_compress_checked, respectively.
   A bound returns zero if the capacity cannot be represented as size_t. */
FG_API size_t fg_compress_bound(size_t size);
FG_API size_t fg_compress_checked_bound(size_t size);

/* Each item is an independent frame. The arrays have count entries, except
   that statuses may be NULL. Outputs must be disjoint from all inputs and
   other outputs. An item's own input/output overlap is rejected. Failed
   items have zero written bytes. Returns the first failure in index order.
   Zero count needs no arguments. Nonzero checked selects FGIC framing. */
FG_API fg_status fg_compress_batch(fg_encoder *encoder, const void *const *srcs,
                                   const size_t *src_sizes, void *const *dsts,
                                   const size_t *dst_capacities, size_t *written,
                                   fg_status *statuses, size_t count, int checked);
FG_API fg_status fg_decompress_batch(const void *const *srcs, const size_t *src_sizes,
                                     void *const *dsts, const size_t *dst_capacities,
                                     size_t *written, fg_status *statuses, size_t count);

/* Buffers must not overlap. Size outputs are zero on failure. A NULL buffer
   is accepted for zero capacity/size. Output may be partially written on error. */
FG_API fg_status fg_compress(fg_encoder *encoder, const void *src, size_t size,
                            void *dst, size_t capacity, size_t *written);
/* Adds a checksum covering the framing and encoded data. The result can be
   restored by fg_decompress or the streaming decoder. */
FG_API fg_status fg_compress_checked(fg_encoder *encoder, const void *src, size_t size,
                                    void *dst, size_t capacity, size_t *written);
FG_API fg_status fg_decompress(const void *src, size_t size, void *dst,
                              size_t capacity, size_t *written);
/* Allocation-free structural inspection of a Fulgur buffer (FULG, FBW, FGAR,
   and optional FGIC checked envelope). Validates framing and FGIC digest if
   present, without verifying inner payload checksums. Caller must initialize
   info->struct_size = sizeof(fg_frame_info). On failure, info is zeroed
   (preserving struct_size). */
FG_API fg_status fg_inspect(const void *src, size_t size, fg_frame_info *info);

/* Read must report <= capacity bytes or return an error. Zero means EOF.
   Write must consume the entire span or return an error. Returning an error
   aborts the operation. Callbacks execute synchronously on the caller's thread.
   Buffer pointers are valid only until the callback returns.
   Compression may read ahead by one batch before writing the previous batch. */
typedef fg_status (*fg_read_fn)(void *user, void *dst, size_t capacity, size_t *read);
typedef fg_status (*fg_write_fn)(void *user, const void *src, size_t size);
/* Same structural checks as fg_inspect, reading through EOF with bounded
   storage. Optional inner receives the compressed frame metadata for FGAR
   and remains zero for other formats. Initialize struct_size on both outputs
   and use distinct objects. Read errors propagate unchanged. */
FG_API fg_status fg_inspect_stream(fg_read_fn read, void *user, fg_frame_info *info,
                                   fg_frame_info *inner);
FG_API fg_status fg_compress_stream(fg_encoder *encoder, fg_read_fn read,
                                   fg_write_fn write, void *user);
/* Allows up to two batches of read-ahead for ranked CUDA Balanced and High,
   or one for CUDA Fast and CPU Fast, Balanced and High. The encoder can use
   less read-ahead if optional buffers, CUDA contexts or workers are unavailable.
   CUDA encoders may keep pinned staging until fg_encoder_destroy. This
   uses up to 24 MiB plus 36 KiB for ranked Balanced and High or
   16 MiB plus 24 KiB for Fast, in addition to any separate buffer API allocations.
   The callback threading, error behavior and output format are the same. */
FG_API fg_status fg_compress_stream_pipelined(fg_encoder *encoder, fg_read_fn read,
                                             fg_write_fn write, void *user);
/* Writes a stream with a checksum covering the framing and encoded data.
   A nonzero pipelined value enables the same read-ahead as the pipelined API. */
FG_API fg_status fg_compress_stream_checked(fg_encoder *encoder, fg_read_fn read,
                                           fg_write_fn write, void *user, int pipelined);
/* Accepts both ordinary and checksummed streams. Until the call succeeds,
   output callbacks may receive unverified data. */
FG_API fg_status fg_decompress_stream(fg_read_fn read, fg_write_fn write, void *user);
/* Enable bounded read-ahead and parallel decoding for regular-file sources.
   Writes stay ordered, and both callbacks run on the caller's thread. */
FG_API fg_status fg_decompress_stream_pipelined(fg_read_fn read, fg_write_fn write, void *user);
/* Streaming decompression using a reusable decoder context. Nonzero pipelined
   enables bounded read-ahead and parallel decoding. */
FG_API fg_status fg_decoder_decompress_stream(fg_decoder *decoder, fg_read_fn read,
                                              fg_write_fn write, void *user, int pipelined);
FG_API const char *fg_status_string(fg_status status);
/* Structured diagnostic detail from the most recent Fulgur failure on the
   calling thread. Caller must initialize info->struct_size = sizeof(fg_error_info).
   If no failure detail has been recorded (or after fg_clear_last_error),
   info->status is FG_OK and info->message is empty. */
typedef struct fg_error_info {
    uint32_t struct_size;    /* caller sets sizeof(fg_error_info) before call */
    int32_t status;          /* fg_status of the last recorded error (FG_OK if none) */
    int32_t os_error;        /* errno / GetLastError if applicable, else 0 */
    int32_t gpu_error;       /* CUDA error code if applicable, else 0 */
    char message[256];       /* NUL-terminated human-readable detail */
} fg_error_info;
FG_API fg_status fg_get_last_error(fg_error_info *info);
FG_API void fg_clear_last_error(void);
/* Thread-local diagnostic detail from the most recent Fulgur failure on the
   calling thread, or an empty string if no additional detail was recorded.
   The returned pointer remains valid until the next Fulgur call on the same
   thread and must not be freed. */
FG_API const char *fg_last_error(void);
/* Configure process-wide resource limits (0 restores automatic defaults).
   Thread limit caps internal CPU worker pools (1..256; 0 respects
   FULGUR_THREADS, Linux cgroup v2/v1 CPU quotas, and CPU affinity).
   Decode memory limit bounds host RAM used by large FBW/Extreme blocks and
   pipelined stream decoders. VRAM limit caps GPU workspace budgets
   (0 respects FULGUR_MAX_VRAM_MIB or available device memory). */
FG_API fg_status fg_set_thread_limit(unsigned threads);
FG_API unsigned fg_get_thread_limit(void);
FG_API fg_status fg_set_decode_memory_limit(uint64_t bytes);
FG_API uint64_t fg_get_decode_memory_limit(void);
FG_API fg_status fg_set_vram_limit(uint64_t bytes);
FG_API uint64_t fg_get_vram_limit(void);

#ifdef __cplusplus
}
#endif
#endif
