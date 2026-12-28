#ifndef FULGUR_CUDA_H
#define FULGUR_CUDA_H

#include "fulgur.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Device-buffer SDK, available with FULGUR_CUDA_DEVICE_API. */
struct CUstream_st;
typedef struct fg_cuda_decoder fg_cuda_decoder;

/* Reusable CUDA decoder context. Create, call and destroy on the same current
   CUDA device, one operation at a time per context. Workspaces are lazy and
   retained until trimming or destruction. Independent v7 uses about 48 MiB device and
   32 MiB pinned host memory on the host-buffer path. Resident restores
   start with about 65 MiB of device workspace and under 2 MiB pinned.
   Fully populated linked super-block restores can grow to about 454 MiB.
   Checked streams can request about 132 MiB device and 35 MiB pinned.
   Host buffers also need input staging and can pin 138 MiB. Mixed calls
   can retain multiple workspaces.
   Failed creation sets *decoder to NULL. Destroy accepts NULL. */
FG_API fg_status fg_cuda_decoder_create(fg_cuda_decoder **decoder);
FG_API void fg_cuda_decoder_destroy(fg_cuda_decoder *decoder);
/* Release retained workspace on an idle context. The handle remains reusable. */
FG_API fg_status fg_cuda_decoder_trim(fg_cuda_decoder *decoder);

/* Same nonoverlapping host buffers and failure semantics as fg_decompress.
   Accelerates eligible FULG v7, v16, v17, v18, v19, v64 and FBW (inverse BWT
   on members >= 8 MiB) archives on GPU. Other archives use portable CPU
   decoding. Optional backend reports CUDA when GPU work contributed, CPU for
   portable execution and NONE on failure. Recreate after FG_GPU_ERROR or
   FG_NO_MEMORY. */
FG_API fg_status fg_cuda_decompress_host(fg_cuda_decoder *decoder, const void *src,
                                         size_t size, void *dst, size_t capacity,
                                         size_t *written, fg_backend *backend);

/* Same callback contract and checked-stream validation as
   fg_decompress_stream_pipelined. Accelerates FULG v7, v16, v17, v18, v19, v64
   ranges and FBW inverse BWT (members >= 8 MiB) on GPU with bounded memory.
   Keep the decoder device current during callbacks. Verbatim ranges are copied
   and checked on the CPU. CUDA indicates at least one range or FBW member used
   the GPU. On failure, discard all output, including bytes already delivered
   to the writer. */
FG_API fg_status fg_cuda_decompress_stream(fg_cuda_decoder *decoder, fg_read_fn reader,
                                           fg_write_fn writer, void *user, fg_backend *backend);

typedef struct fg_cuda_decode_result {
    size_t written;     /* restored byte count on FG_OK, 0 on failure */
    int32_t status;     /* fg_status written in stream order */
    uint32_t reserved;  /* always 0 */
} fg_cuda_decode_result;

/* Decompress a complete FULG (v7, v16, v17, v18, v19 or v64) archive directly between device
   allocations with zero host payload transfer. Input, output and result must
   be disjoint allocations on the decoder's CUDA device, which must be current.
   Output must be 4-byte aligned and result naturally aligned. Input and output
   may be NULL when their respective sizes are zero.

   With a non-NULL stream, input follows preceding work on that stream, output
   and *result become visible to subsequent work on that stream, and the call
   returns submission status (inspect result->status after completion for
   asynchronous data-validation errors; stale workspace bytes are never copied
   to dst on error). With a NULL stream, input must already be ready and the
   call synchronizes before returning the final codec status. */
FG_API fg_status fg_cuda_decompress(fg_cuda_decoder *decoder, const void *src, size_t size,
                                    void *dst, size_t capacity,
                                    fg_cuda_decode_result *result,
                                    struct CUstream_st *stream);

typedef struct fg_cuda_encoder fg_cuda_encoder;

/* Select one to eight reusable work queues and the LZ, Fast, or High
   preset. Workspaces are allocated as needed, one per active queue. Device -1
   selects device 0. Creation preserves the caller's current CUDA context.
   A failed create sets *encoder to NULL. */
FG_API fg_status fg_cuda_encoder_create(fg_cuda_encoder **encoder, fg_preset preset,
                                       int device, unsigned queues);

/* Destroy after any operation using the encoder has completed. Destruction
   preserves the caller's current CUDA context. */
FG_API void fg_cuda_encoder_destroy(fg_cuda_encoder *encoder);
/* Release retained workspace on an idle context. The handle remains reusable. */
FG_API fg_status fg_cuda_encoder_trim(fg_cuda_encoder *encoder);

/* Compress into a complete FULG archive. Input, output and length must be
   disjoint allocations in the encoder device's primary CUDA context.
   That context must be current. A synchronous call on the default device
   also accepts a thread with no current CUDA context.
   Input needs 16-byte alignment, output 4-byte alignment, and the length
   natural size_t alignment. Input can be NULL when size is zero. Capacity
   must cover fg_compress_bound(size).

   With a stream, input follows its preceding work and output is available
   to its subsequent work after successful submission. Keep the encoder and
   buffers alive and exclusive until completion. Check the stream for CUDA
   execution errors. Submission can wait for workspace allocation or High
   routing metadata. With a NULL stream, input must already be ready and
   compression completes before the call returns. A failure may modify the
   output buffers. */
FG_API fg_status fg_cuda_compress(fg_cuda_encoder *encoder, const void *src, size_t size,
                                  void *dst, size_t capacity, size_t *written,
                                  struct CUstream_st *stream);

enum {
    /* For fg_cuda_decompress_batch: stay on the single-kernel FULG v7 (FG_LZ)
       GPU path with zero host synchronization on non-NULL streams. Any non-v7
       chunk reports FG_UNSUPPORTED in d_statuses[i] instead of triggering the
       multi-stage High GPU fallback. */
    FG_CUDA_BATCH_LZ_ONLY = 1u << 0
};

typedef struct fg_cuda_batch_options {
    uint32_t struct_size;      /* caller sets sizeof(fg_cuda_batch_options) */
    uint32_t flags;            /* bitmask of FG_CUDA_BATCH_* (0 for defaults) */
    size_t max_chunk_bytes;    /* optional caller-supplied dispatch hint: when nonzero,
                                  promises every uncompressed chunk size is <= this limit;
                                  FG_LZ selects its low-SMEM 1-warp kernel for <= 16 KiB
                                  (rejecting chunks > 16 KiB with FG_INVALID_ARGUMENT),
                                  and 0 auto-selects the general kernel */
} fg_cuda_batch_options;

/* Compress count independent device buffers into count independent standard
   FULG archives. All pointer/size/status arrays live in device memory on the
   encoder's CUDA device, which must be current. d_statuses may be NULL.
   options may be NULL (defaults: flags=0, max_chunk_bytes=0).
   All destination ranges d_dsts[i] must be pairwise disjoint and disjoint from
   every source range d_srcs[j], and all buffers and descriptor arrays must
   remain valid until work on stream completes.
   Each dst[i] must have capacity >= fg_compress_bound(src_sizes[i]).
   For FG_LZ, runs entirely on GPU with zero host payload transfer and zero
   host synchronization when stream != NULL. Per-chunk errors (e.g. FG_NO_SPACE)
   isolate to that chunk (d_written[i] = 0, d_statuses[i] = status). */
FG_API fg_status fg_cuda_compress_batch(
    fg_cuda_encoder *encoder,
    const void *const *d_srcs,
    const size_t *d_src_sizes,
    void *const *d_dsts,
    const size_t *d_dst_capacities,
    size_t *d_written,
    int32_t *d_statuses,
    size_t count,
    const fg_cuda_batch_options *options,
    struct CUstream_st *stream);

/* Decompress count independent device-resident FULG archives into count
   independent device output buffers. All pointer/size/status arrays live in
   device memory on the decoder's CUDA device, which must be current.
   d_statuses and options may be NULL.
   All destination ranges d_dsts[i] must be pairwise disjoint and disjoint from
   every source range d_srcs[j], and all buffers and descriptor arrays must
   remain valid until work on stream completes.
   For FULG v7 (FG_LZ) batches, decodes all chunks in parallel directly into
   d_dsts[i] with per-chunk Adler-32 verification and zero host payload transfer.
   With FG_CUDA_BATCH_LZ_ONLY and a non-NULL stream, executes with zero host
   synchronization. Without FG_CUDA_BATCH_LZ_ONLY, any Fast/High (v16-v19
   or v64) chunks fall back seamlessly to the GPU High decoder. */
FG_API fg_status fg_cuda_decompress_batch(
    fg_cuda_decoder *decoder,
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
#endif
