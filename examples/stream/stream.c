#include <fulgur.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

struct stream_io {
    FILE *input;
    FILE *output;
};

static fg_status read_input(void *user, void *dst, size_t capacity, size_t *read) {
    struct stream_io *io = user;
    *read = fread(dst, 1, capacity, io->input);
    return ferror(io->input) ? FG_IO_ERROR : FG_OK;
}

static fg_status write_output(void *user, const void *src, size_t size) {
    struct stream_io *io = user;
    return fwrite(src, 1, size, io->output) == size ? FG_OK : FG_IO_ERROR;
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "encode") && strcmp(argv[1], "decode"))) {
        fprintf(stderr, "Usage: %s encode|decode INPUT > OUTPUT\n", argv[0]);
        return EXIT_FAILURE;
    }
#ifdef _WIN32
    if (_setmode(_fileno(stdout), _O_BINARY) == -1) {
        perror("stdout");
        return EXIT_FAILURE;
    }
#endif
    struct stream_io io = {fopen(argv[2], "rb"), stdout};
    if (!io.input) {
        perror(argv[2]);
        return EXIT_FAILURE;
    }

    fg_status status;
    if (strcmp(argv[1], "encode") == 0) {
        fg_encoder *encoder = NULL;
        status = fg_encoder_create_with_backend(&encoder, FG_BALANCED, FG_BACKEND_CPU, -1);
        if (status == FG_OK) {
            status = fg_compress_stream_checked(encoder, read_input, write_output, &io, 1);
            fg_encoder_destroy(encoder);
        }
    } else {
        /* Output is provisional until the decoder accepts the complete stream. */
        status = fg_decompress_stream_pipelined(read_input, write_output, &io);
    }
    fclose(io.input);
    if (status == FG_OK && fflush(io.output) == EOF) {
        perror("stdout");
        return EXIT_FAILURE;
    }
    if (status != FG_OK) {
        fprintf(stderr, "%s: %s\n", argv[1], fg_status_string(status));
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
