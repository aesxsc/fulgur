// Compile the production CLI with its stream entry point routed through the
// fault injector in cli_retry_fault.cpp.
#define fg_compress_stream injected_stream
#ifdef FG_TEST_CUDA_DECODE
#define FG_CUDA_DEVICE_API
#define FG_CLI_AUTO_DECODE_MIN_BYTES 1
#define fg_cuda_decompress_stream injected_cuda_decompress_stream
#endif
#include "../cli/main.cpp"
#undef fg_compress_stream
