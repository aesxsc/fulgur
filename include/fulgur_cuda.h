#ifndef FULGUR_CUDA_H
#define FULGUR_CUDA_H

#include "fulgur.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Experimental device-buffer SDK, available with FULGUR_CUDA_DEVICE_API. */
typedef struct fg_cuda_decoder fg_cuda_decoder;

/* Reusable synchronous host-buffer decoder. Create, call and destroy on
   the same current CUDA device, one operation at a time per context.
   Reserves about 48 MiB device and 32 MiB pinned host memory. Failed
   creation sets *decoder to NULL. Destroy accepts NULL. */
FG_API fg_status fg_cuda_decoder_create(fg_cuda_decoder **decoder);
FG_API void fg_cuda_decoder_destroy(fg_cuda_decoder *decoder);

/* Same nonoverlapping host buffers and failure semantics as fg_decompress.
   Accelerates eligible independent v7 entropy records. Other archives
   use portable decoding. Optional backend reports CUDA when GPU work
   contributed, CPU for portable execution and NONE on failure. Recreate
   after FG_GPU_ERROR or FG_NO_MEMORY. */
FG_API fg_status fg_cuda_decompress_host(fg_cuda_decoder *decoder, const void *src,
                                         size_t size, void *dst, size_t capacity,
                                         size_t *written, fg_backend *backend);

/* Same callback contract and checked-stream validation as
   fg_decompress_stream_pipelined. Keep the decoder device current during
   callbacks. CUDA indicates at least one range used the GPU. On failure,
   discard all output, including bytes already delivered to the writer. */
FG_API fg_status fg_cuda_decompress_stream(fg_cuda_decoder *decoder, fg_read_fn reader,
                                           fg_write_fn writer, void *user, fg_backend *backend);

typedef struct fg_cuda_encoder fg_cuda_encoder;
struct CUstream_st;

/* Select one to eight reusable work queues and the Fast, Balanced or High
   preset. Workspaces are allocated as needed, one per active queue. Device -1
   selects device 0. A failed create sets *encoder to NULL. */
FG_API fg_status fg_cuda_encoder_create(fg_cuda_encoder **encoder, fg_preset preset,
                                       int device, unsigned queues);

/* Destroy after any operation using the encoder has completed. */
FG_API void fg_cuda_encoder_destroy(fg_cuda_encoder *encoder);

/* Compress into a complete FULG archive. Input, output and length must be
   disjoint allocations on the encoder's CUDA device, which must be current.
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

#ifdef __cplusplus
}
#endif
#endif
