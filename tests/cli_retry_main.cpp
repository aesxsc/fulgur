// Compile the production CLI with its stream entry points routed through the
// fault injector in cli_retry_fault.cpp.
#define fg_compress_stream injected_stream
#define fg_compress_stream_pipelined injected_pipelined
#define fg_compress_stream_checked injected_checked
#include "../cli/main.cpp"
#undef fg_compress_stream
#undef fg_compress_stream_pipelined
#undef fg_compress_stream_checked
