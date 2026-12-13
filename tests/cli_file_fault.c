#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int has_descriptor_path(int fd, char path[PATH_MAX]) {
    char link[64];
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    const ssize_t count = readlink(link, path, PATH_MAX - 1);
    if (count < 0) return 0;
    path[count] = '\0';
    return 1;
}

int close(int fd) {
    int (*next_close)(int) = dlsym(RTLD_NEXT, "close");
    int inject = 0;
    if (getenv("FG_FAULT_MEMBER_CLOSE")) {
        const int flags = fcntl(fd, F_GETFL);
        char path[PATH_MAX];
        if (flags >= 0 && (flags & O_ACCMODE) == O_WRONLY && has_descriptor_path(fd, path)) {
            static const char suffix[] = "/extra.txt";
            const size_t length = strlen(path);
            inject = strstr(path, "/.fulgur-extract-") &&
                     length >= sizeof suffix - 1 &&
                     strcmp(path + length - (sizeof suffix - 1), suffix) == 0;
        }
    }
    const int result = next_close(fd);
    if (!result && inject) {
        errno = EIO;
        return -1;
    }
    return result;
}

int fclose(FILE *stream) {
    int (*next_fclose)(FILE *) = dlsym(RTLD_NEXT, "fclose");
    const char *from = getenv("FG_FAULT_LINK_FROM");
    const char *to = getenv("FG_FAULT_LINK_TO");
    char path[PATH_MAX];
    if (!from || !to || !has_descriptor_path(fileno(stream), path)) return next_fclose(stream);
    const char *name = strrchr(path, '/');
    if (name && strncmp(name + 1, ".fulgur-", 8) == 0) {
        const int result = getenv("FG_FAULT_USE_HARDLINK") ? link(from, to) : rename(from, to);
        if (result != 0) abort();
    }
    return next_fclose(stream);
}
