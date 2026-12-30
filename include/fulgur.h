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

/* -------------------------------------------------------------------------
 * Core types, status codes, presets, and build features
 * ------------------------------------------------------------------------- */

typedef struct fg_encoder fg_encoder;
typedef struct fg_decoder fg_decoder;

typedef enum fg_status {
    FG_OK = 0,
    FG_INVALID_ARGUMENT,
    FG_NO_SPACE,
    FG_BAD_DATA,
    FG_UNSUPPORTED,
    FG_NO_MEMORY,
    FG_GPU_ERROR,
    FG_IO_ERROR
} fg_status;

typedef enum fg_preset {
    FG_LZ      = 1,
    FG_FAST    = 2,
    FG_HIGH    = 3,
    FG_EXTREME = 4
} fg_preset;

#define FG_DEFAULT FG_HIGH

typedef enum fg_backend {
    FG_BACKEND_NONE = 0,
    FG_BACKEND_AUTO,
    FG_BACKEND_CPU,
    FG_BACKEND_CUDA
} fg_backend;

enum {
    FG_FEATURE_CUDA            = 1u << 0,  /* CUDA host encoding */
    FG_FEATURE_CUDA_DEVICE_API = 1u << 1,  /* CUDA device buffers and GPU decoding */
    FG_FEATURE_CUDA_EXTREME    = 1u << 2   /* CUDA Extreme (BWT) host encoding */
};

/* Return the version string of the linked library (static lifetime). */
FG_API const char *fg_version_string(void);

/* Return a bitmask of compiled FG_FEATURE_* flags without probing GPUs.
   Software encoding and decoding are always available. Ignore unknown bits. */
FG_API uint32_t fg_build_features(void);

/* Return a short static description for a status code. */
FG_API const char *fg_status_string(fg_status status);

/* -------------------------------------------------------------------------
 * Frame inspection
 * ------------------------------------------------------------------------- */

typedef enum fg_format {
    FG_FORMAT_UNKNOWN = 0,
    FG_FORMAT_FULG    = 1,
    FG_FORMAT_FBW     = 2,
    FG_FORMAT_FGAR    = 3
} fg_format;

enum {
    FG_FRAME_CHECKED    = 1u << 0,  /* wrapped in an FGIC XXH3-128 envelope */
    FG_FRAME_SIZE_KNOWN = 1u << 1   /* decoded_size is exact (complete FULG frame) */
};

typedef struct fg_frame_info {
    uint32_t struct_size;   /* caller sets sizeof(fg_frame_info) before call */
    uint32_t format;        /* fg_format value */
    uint32_t version;       /* format version number */
    uint32_t flags;         /* bitmask of FG_FRAME_* */
    uint64_t decoded_size;  /* uncompressed bytes when FG_FRAME_SIZE_KNOWN, else 0 */
    uint64_t record_count;  /* number of data records scanned (FULG) */
} fg_frame_info;

/* Allocation-free structural inspection of a buffer (FULG, FBW, FGAR, and
   optional FGIC envelope). Validates framing and any FGIC digest without
   decoding payloads. Caller must set info->struct_size = sizeof(*info).
   On failure, info is zeroed while preserving struct_size. */
FG_API fg_status fg_inspect(const void *src, size_t size, fg_frame_info *info);

/* -------------------------------------------------------------------------
 * Host encoder lifecycle
 * ------------------------------------------------------------------------- */

/* Create a reusable host encoder. Use each context from one call at a time;
   independent contexts are thread-safe.

   CPU and AUTO require device == -1. AUTO selects CUDA when initialization
   succeeds and falls back to CPU otherwise. CUDA accepts device == -1 for
   device 0 or a non-negative CUDA device ordinal. The chosen backend remains
   fixed for the lifetime of the context. CUDA encoding uses the device's
   primary context and preserves the caller's current CUDA context, including
   across stream callbacks. On failure, *encoder is set to NULL. */
FG_API fg_status fg_encoder_create(fg_encoder **encoder, fg_preset preset,
                                   fg_backend backend, int device);

/* Return the encoder's active backend, or FG_BACKEND_NONE for NULL. */
FG_API fg_backend fg_encoder_backend(const fg_encoder *encoder);

/* Release idle host and GPU staging workspaces without destroying the encoder
   or its CUDA context. Safe to call repeatedly between operations. */
FG_API fg_status fg_encoder_trim(fg_encoder *encoder);

/* Destroy an encoder context. Accepts NULL. */
FG_API void fg_encoder_destroy(fg_encoder *encoder);

/* -------------------------------------------------------------------------
 * Reusable host decoder lifecycle
 * ------------------------------------------------------------------------- */

/* Create a reusable portable host decoder that retains a lazy worker pool
   across repeated batch and streaming restores. Use each context from one
   call at a time; independent contexts are thread-safe. */
FG_API fg_status fg_decoder_create(fg_decoder **decoder);

FG_API fg_status fg_decoder_decompress(fg_decoder *decoder,
                                       const void *src, size_t size,
                                       void *dst, size_t capacity,
                                       size_t *written);

FG_API fg_status fg_decoder_decompress_batch(fg_decoder *decoder,
                                             const void *const *srcs,
                                             const size_t *src_sizes,
                                             void *const *dsts,
                                             const size_t *dst_capacities,
                                             size_t *written,
                                             fg_status *statuses,
                                             size_t count);

/* Release idle worker threads and buffers without destroying the decoder. */
FG_API fg_status fg_decoder_trim(fg_decoder *decoder);

/* Destroy a decoder context. Accepts NULL. */
FG_API void fg_decoder_destroy(fg_decoder *decoder);

/* -------------------------------------------------------------------------
 * Single-buffer and batched host compression / decompression
 * ------------------------------------------------------------------------- */

/* Worst-case output capacities for fg_compress and fg_compress_checked.
   Return 0 if the required capacity overflows size_t. */
FG_API size_t fg_compress_bound(size_t size);
FG_API size_t fg_compress_checked_bound(size_t size);

/* Compress or decompress a single buffer. Input and output must not overlap.
   *written is set to 0 on failure and dst contents are undefined. NULL
   pointers are accepted when the corresponding size or capacity is 0. */
FG_API fg_status fg_compress(fg_encoder *encoder,
                             const void *src, size_t size,
                             void *dst, size_t capacity,
                             size_t *written);

/* Compress with an FGIC whole-stream XXH3-128 checksum envelope. Accepted
   automatically by fg_decompress and the streaming decoders. */
FG_API fg_status fg_compress_checked(fg_encoder *encoder,
                                     const void *src, size_t size,
                                     void *dst, size_t capacity,
                                     size_t *written);

FG_API fg_status fg_decompress(const void *src, size_t size,
                               void *dst, size_t capacity,
                               size_t *written);

/* Compress or decompress count independent frames. All array parameters have
   count entries, except statuses which may be NULL. Output buffers must be
   pairwise disjoint and disjoint from all input buffers. Failed items write
   0 to written[i]; the call returns the first failure in index order. A count
   of 0 succeeds without dereferencing arrays. Nonzero checked writes FGIC. */
FG_API fg_status fg_compress_batch(fg_encoder *encoder,
                                   const void *const *srcs,
                                   const size_t *src_sizes,
                                   void *const *dsts,
                                   const size_t *dst_capacities,
                                   size_t *written,
                                   fg_status *statuses,
                                   size_t count,
                                   int checked);

FG_API fg_status fg_decompress_batch(const void *const *srcs,
                                     const size_t *src_sizes,
                                     void *const *dsts,
                                     const size_t *dst_capacities,
                                     size_t *written,
                                     fg_status *statuses,
                                     size_t count);

/* -------------------------------------------------------------------------
 * Callback streaming
 * ------------------------------------------------------------------------- */

/* Read must report <= capacity bytes in *read (0 signals EOF) or return an
   error. Write must consume all size bytes or return an error. Returning a
   non-FG_OK status aborts the stream. Callbacks run synchronously on the
   calling thread and buffer pointers remain valid only until return. */
typedef fg_status (*fg_read_fn)(void *user, void *dst, size_t capacity, size_t *read);
typedef fg_status (*fg_write_fn)(void *user, const void *src, size_t size);

/* Stream-based structural inspection through EOF with bounded memory.
   Optional inner receives the inner frame metadata for FGAR archives and is
   zeroed otherwise. Initialize struct_size on every non-NULL output and pass
   distinct structs. Read errors propagate unchanged. */
FG_API fg_status fg_inspect_stream(fg_read_fn read, void *user,
                                   fg_frame_info *info,
                                   fg_frame_info *inner);

enum {
    /* Overlap I/O and encoding (up to 2 batches read-ahead on CUDA Fast/High,
       1 batch on CUDA LZ and CPU) or decode independent ranges concurrently
       while delivering writes in order on the caller's thread. */
    FG_STREAM_PIPELINED = 1u << 0,

    /* Wrap compressed output in an FGIC XXH3-128 integrity envelope.
       Valid for fg_compress_stream only; decoders detect FGIC automatically. */
    FG_STREAM_CHECKED   = 1u << 1
};

FG_API fg_status fg_compress_stream(fg_encoder *encoder,
                                    fg_read_fn read,
                                    fg_write_fn write,
                                    void *user,
                                    uint32_t flags);

/* Decompress bare or FGIC-checked streams. Output delivered to write is
   provisional until the call returns FG_OK. Valid flags: 0 or
   FG_STREAM_PIPELINED. */
FG_API fg_status fg_decompress_stream(fg_read_fn read,
                                      fg_write_fn write,
                                      void *user,
                                      uint32_t flags);

/* Streaming decompression using a reusable host decoder context. Valid flags:
   0 or FG_STREAM_PIPELINED. */
FG_API fg_status fg_decoder_decompress_stream(fg_decoder *decoder,
                                              fg_read_fn read,
                                              fg_write_fn write,
                                              void *user,
                                              uint32_t flags);

/* -------------------------------------------------------------------------
 * Thread-local error diagnostics
 * ------------------------------------------------------------------------- */

typedef struct fg_error_info {
    uint32_t struct_size;  /* caller sets sizeof(fg_error_info) before call */
    int32_t  status;       /* fg_status of last recorded error, or FG_OK */
    int32_t  os_error;     /* errno / GetLastError when applicable, else 0 */
    int32_t  gpu_error;    /* CUDA error code when applicable, else 0 */
    char     message[256]; /* NUL-terminated detail message */
} fg_error_info;

/* Copy structured detail from the most recent Fulgur error on this thread.
   Caller must set info->struct_size = sizeof(*info). */
FG_API fg_status fg_get_last_error(fg_error_info *info);

/* Clear the calling thread's recorded error state. */
FG_API void fg_clear_last_error(void);

/* Return the calling thread's last error detail message, or "" if none.
   Valid until the next Fulgur call on the same thread; must not be freed. */
FG_API const char *fg_last_error(void);

/* -------------------------------------------------------------------------
 * Process-wide resource limits
 * ------------------------------------------------------------------------- */

/* Configure global resource ceilings (0 restores automatic defaults):
   - Thread limit: caps internal CPU worker pools (1..256; 0 respects
     FULGUR_THREADS, Linux cgroup v2/v1 quotas, and CPU affinity).
     fg_get_thread_limit() returns the effective resolved count (>= 1), not 0;
     pass 0 to fg_set_thread_limit() to restore automatic sizing.
   - Decode memory limit: bounds host RAM for large FBW/Extreme blocks and
     pipelined stream decoders (0 = library default; FULGUR_MEMLIMIT is
     handled by the CLI).
   - VRAM limit: caps GPU workspace budgets (0 respects FULGUR_MAX_VRAM_MIB
     or free device memory). */
FG_API fg_status fg_set_thread_limit(unsigned threads);
FG_API unsigned  fg_get_thread_limit(void);

FG_API fg_status fg_set_decode_memory_limit(uint64_t bytes);
FG_API uint64_t  fg_get_decode_memory_limit(void);

FG_API fg_status fg_set_vram_limit(uint64_t bytes);
FG_API uint64_t  fg_get_vram_limit(void);

#ifdef __cplusplus
}
#endif

#endif /* FULGUR_H */
