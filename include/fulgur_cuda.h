#ifndef FULGUR_CUDA_H
#define FULGUR_CUDA_H

#include "fulgur.h"

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * CUDA device-buffer and GPU-decoder SDK (requires FULGUR_CUDA_DEVICE_API)
 * ------------------------------------------------------------------------- */

struct CUstream_st;

typedef struct fg_cuda_encoder fg_cuda_encoder;
typedef struct fg_cuda_decoder fg_cuda_decoder;

/* -------------------------------------------------------------------------
 * CUDA decoder: host, streaming, and device-resident decompression
 * ------------------------------------------------------------------------- */

/* Create a reusable CUDA decoder bound to the calling thread's current CUDA
   device (unlike fg_cuda_encoder_create, which takes an explicit device
   parameter). Create, call, and destroy on the same device, one operation at
   a time per context.
   Workspaces allocate lazily and remain resident until trim or destroy:
     - Independent v7 host restores:  ~48 MiB VRAM + ~32 MiB pinned host
     - Resident super-block restores: ~65 MiB initial, up to ~454 MiB linked
     - Checked streams:               ~132 MiB VRAM + ~35 MiB pinned host
     - Host-buffer input staging:     up to ~138 MiB pinned host
   On failure, *decoder is set to NULL. */
FG_API fg_status fg_cuda_decoder_create(fg_cuda_decoder **decoder);

/* Release retained workspaces on an idle context without destroying it. */
FG_API fg_status fg_cuda_decoder_trim(fg_cuda_decoder *decoder);

/* Destroy a CUDA decoder context. Accepts NULL. */
FG_API void fg_cuda_decoder_destroy(fg_cuda_decoder *decoder);

/* Host-buffer decompression with GPU acceleration for eligible FULG v7/v17/v19
   and large (>= 8 MiB) FBW v56 inverse BWT members, falling back to CPU for
   other frames. Optional backend reports CUDA, CPU, or NONE on failure.
   Recreate the decoder after FG_GPU_ERROR or FG_NO_MEMORY. */
FG_API fg_status fg_cuda_decompress_host(fg_cuda_decoder *decoder,
                                         const void *src, size_t size,
                                         void *dst, size_t capacity,
                                         size_t *written,
                                         fg_backend *backend);

/* Callback streaming decompression with bounded GPU workspaces and automatic
   CPU fallback. Keep the decoder's CUDA device current during callbacks.
   Verbatim ranges are verified on CPU. Optional backend reports CUDA when at
   least one range or FBW member used the GPU. Discard all output on error. */
FG_API fg_status fg_cuda_decompress_stream(fg_cuda_decoder *decoder,
                                           fg_read_fn reader,
                                           fg_write_fn writer,
                                           void *user,
                                           fg_backend *backend);

typedef struct fg_cuda_decode_result {
    size_t   written;   /* restored byte count on FG_OK, 0 on failure */
    int32_t  status;    /* fg_status written in stream order */
    uint32_t reserved;  /* always 0 */
} fg_cuda_decode_result;

/* Decompress a complete bare FULG (v7, v17, or v19) frame directly between
   device allocations with zero host payload transfer. Input, output, and
   result must be disjoint allocations on the decoder's current CUDA device
   (output 4-byte aligned, result naturally aligned).

   With a non-NULL stream, the call returns submission status; synchronize the
   stream before inspecting result->status and result->written. Stale workspace
   bytes are never copied to dst on error. With a NULL stream, the call
   synchronizes and returns the final codec status directly. */
FG_API fg_status fg_cuda_decompress(fg_cuda_decoder *decoder,
                                    const void *src, size_t size,
                                    void *dst, size_t capacity,
                                    fg_cuda_decode_result *result,
                                    struct CUstream_st *stream);

/* -------------------------------------------------------------------------
 * CUDA encoder: device-resident compression
 * ------------------------------------------------------------------------- */

/* Create a device-resident encoder for FG_LZ, FG_FAST, or FG_HIGH with 1..8
   reusable work queues (allocated lazily). Device -1 selects device 0.
   Preserves the caller's current CUDA context. Sets *encoder to NULL on error. */
FG_API fg_status fg_cuda_encoder_create(fg_cuda_encoder **encoder,
                                        fg_preset preset,
                                        int device,
                                        unsigned queues);

/* Release retained workspaces on an idle context without destroying it. */
FG_API fg_status fg_cuda_encoder_trim(fg_cuda_encoder *encoder);

/* Destroy after all queued operations complete. Preserves the caller's current
   CUDA context. Accepts NULL. */
FG_API void fg_cuda_encoder_destroy(fg_cuda_encoder *encoder);

/* Compress a device buffer into a bare FULG frame. Input, output, and written
   must be disjoint allocations in the encoder device's primary context, which
   must be current (a NULL-stream call on device 0 also accepts no current
   context). Alignment: input 16 B, output 4 B, written natural size_t.
   Capacity must be >= fg_compress_bound(size).

   With a non-NULL stream, keep the encoder and buffers alive and exclusive
   until stream completion and check the stream for CUDA execution errors.
   With a NULL stream, compression completes synchronously before return. */
FG_API fg_status fg_cuda_compress(fg_cuda_encoder *encoder,
                                  const void *src, size_t size,
                                  void *dst, size_t capacity,
                                  size_t *written,
                                  struct CUstream_st *stream);

/* -------------------------------------------------------------------------
 * Batched CUDA device-pointer-array compression and decompression
 * ------------------------------------------------------------------------- */

enum {
    /* For fg_cuda_decompress_batch: stay on the single-kernel FULG v7 (FG_LZ)
       GPU path with zero host synchronization on non-NULL streams. Non-v7
       chunks report FG_UNSUPPORTED in d_statuses[i] instead of triggering the
       multi-stage High GPU fallback. */
    FG_CUDA_BATCH_LZ_ONLY = 1u << 0
};

typedef struct fg_cuda_batch_options {
    uint32_t struct_size;     /* caller sets sizeof(fg_cuda_batch_options) */
    uint32_t flags;           /* bitmask of FG_CUDA_BATCH_* (0 for defaults) */
    size_t   max_chunk_bytes; /* optional dispatch hint: when nonzero, promises
                                 every uncompressed chunk <= this bound; FG_LZ
                                 selects its 1-warp kernel for <= 16 KiB
                                 (rejecting larger chunks with
                                 FG_INVALID_ARGUMENT); 0 auto-selects */
} fg_cuda_batch_options;

/* Compress count independent device buffers into count standalone FULG frames.
   All pointer, size, and status arrays live in device memory on the encoder's
   current CUDA device. d_statuses and options may be NULL. Destination ranges
   must be pairwise disjoint and disjoint from all sources, with capacity >=
   fg_compress_bound(src_sizes[i]).

   For FG_LZ, executes in a single GPU launch with zero temporary workspace
   VRAM and zero host synchronization on non-NULL streams. The call returns
   submission/launch status and can return FG_OK while individual chunks fail
   on device (setting d_written[i] = 0 and d_statuses[i] = status). Pass
   non-NULL d_statuses, synchronize the stream, and verify d_statuses[i] ==
   FG_OK before accepting d_written[i]. */
FG_API fg_status fg_cuda_compress_batch(fg_cuda_encoder *encoder,
                                        const void *const *d_srcs,
                                        const size_t *d_src_sizes,
                                        void *const *d_dsts,
                                        const size_t *d_dst_capacities,
                                        size_t *d_written,
                                        int32_t *d_statuses,
                                        size_t count,
                                        const fg_cuda_batch_options *options,
                                        struct CUstream_st *stream);

/* Decompress count independent device-resident FULG frames into count device
   output buffers. All descriptor arrays live in device memory on the decoder's
   current CUDA device. d_statuses and options may be NULL. Destination ranges
   must be pairwise disjoint and disjoint from all sources.

   FULGUR v7 (FG_LZ) batches decode in parallel with per-chunk Adler-32 checks.
   With FG_CUDA_BATCH_LZ_ONLY on a non-NULL stream, execution uses zero
   temporary workspace VRAM and zero host synchronization. Without
   FG_CUDA_BATCH_LZ_ONLY, mixed Fast/High (v17/v19) chunks fall back to the
   GPU High decoder, which may allocate internal device state and synchronize
   the stream.

   The call returns submission/launch status and can return FG_OK while
   individual chunks fail on device (setting d_written[i] = 0 and
   d_statuses[i] = status). Pass non-NULL d_statuses, synchronize the stream,
   and check d_statuses[i] == FG_OK before using d_written[i] (both empty
   outputs and failed chunks write d_written[i] = 0). */
FG_API fg_status fg_cuda_decompress_batch(fg_cuda_decoder *decoder,
                                          const void *const *d_srcs,
                                          const size_t *d_src_sizes,
                                          void *const *d_dsts,
                                          const size_t *d_dst_capacities,
                                          size_t *d_written,
                                          int32_t *d_statuses,
                                          size_t count,
                                          const fg_cuda_batch_options *options,
                                          struct CUstream_st *stream);

#ifdef __cplusplus
}
#endif

#endif /* FULGUR_CUDA_H */
