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

/* Contexts own their GPU allocations. Use each context from one operation at a
   time. Device -1 selects the default device. FG_MAX_RATIO requires the opt-in
   FULGUR_BWT build and otherwise returns FG_UNSUPPORTED. A failed create sets
   *encoder to NULL. */
FG_API fg_status fg_encoder_create(fg_encoder **encoder, fg_preset preset, int device);
FG_API void fg_encoder_destroy(fg_encoder *encoder);
FG_API size_t fg_compress_bound(size_t size);

/* Buffers must not overlap. Size outputs are zero on failure. A NULL buffer
   is accepted for zero capacity/size. Output may be partially written on error. */
FG_API fg_status fg_compress(fg_encoder *encoder, const void *src, size_t size,
                            void *dst, size_t capacity, size_t *written);
FG_API fg_status fg_decompress(const void *src, size_t size, void *dst,
                              size_t capacity, size_t *written);

/* Read must report <= capacity bytes or return an error. Zero means EOF.
   Write must consume the entire span or return an error. Returning an error
   aborts the operation. Callbacks execute synchronously on the caller's thread.
   Compression may read ahead by one batch before writing the previous batch. */
typedef fg_status (*fg_read_fn)(void *user, void *dst, size_t capacity, size_t *read);
typedef fg_status (*fg_write_fn)(void *user, const void *src, size_t size);
FG_API fg_status fg_compress_stream(fg_encoder *encoder, fg_read_fn read,
                                   fg_write_fn write, void *user);
/* Allows two batches of read-ahead for FG_HIGH. Allocation failure for the
   optional extra buffers or CUDA context uses the ordinary stream depth. The
   callback threading, error behavior and output format are the same. */
FG_API fg_status fg_compress_stream_pipelined(fg_encoder *encoder, fg_read_fn read,
                                             fg_write_fn write, void *user);
FG_API fg_status fg_decompress_stream(fg_read_fn read, fg_write_fn write, void *user);
FG_API const char *fg_status_string(fg_status status);

#ifdef __cplusplus
}
#endif
#endif
