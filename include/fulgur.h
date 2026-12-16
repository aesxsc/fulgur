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
#else
#  define FG_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fg_encoder fg_encoder;
typedef enum fg_status {
    FG_OK, FG_INVALID_ARGUMENT, FG_NO_SPACE, FG_BAD_DATA, FG_UNSUPPORTED,
    FG_NO_MEMORY, FG_GPU_ERROR, FG_IO_ERROR
} fg_status;
typedef enum fg_preset { FG_FAST = 1, FG_BALANCED = 2, FG_HIGH = 3, FG_MAX_RATIO = 4 } fg_preset;
typedef enum fg_backend {
    FG_BACKEND_NONE = 0, FG_BACKEND_AUTO, FG_BACKEND_CPU, FG_BACKEND_CUDA
} fg_backend;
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
FG_API void fg_encoder_destroy(fg_encoder *encoder);
/* Returns zero if the capacity cannot be represented as size_t. */
FG_API size_t fg_compress_bound(size_t size);

/* Buffers must not overlap. Size outputs are zero on failure. A NULL buffer
   is accepted for zero capacity/size. Output may be partially written on error. */
FG_API fg_status fg_compress(fg_encoder *encoder, const void *src, size_t size,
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
FG_API fg_status fg_compress_stream(fg_encoder *encoder, fg_read_fn read,
                                   fg_write_fn write, void *user);
/* Allows up to two batches of read-ahead for CUDA FG_HIGH or one for
   CPU Fast, Balanced and High and CUDA Fast and Balanced. The encoder can use
   less read-ahead if optional buffers, CUDA contexts or workers are unavailable.
   CUDA encoders may keep pinned staging until fg_encoder_destroy. This
   uses up to 24 MiB plus 36 KiB for High or 16 MiB plus 24 KiB for Fast
   and Balanced, in addition to any separate buffer API allocations.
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
FG_API const char *fg_status_string(fg_status status);

#ifdef __cplusplus
}
#endif
#endif
