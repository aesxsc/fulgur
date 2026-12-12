#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int close(int fd) {
    int (*next_close)(int) = dlsym(RTLD_NEXT, "close");
    const int flags = fcntl(fd, F_GETFL);
    int inject = 0;
    if (flags >= 0 && (flags & O_ACCMODE) == O_WRONLY) {
        char link[64], path[PATH_MAX];
        snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
        const ssize_t count = readlink(link, path, sizeof path - 1);
        if (count >= 0) {
            static const char suffix[] = "/extra.txt";
            path[count] = '\0';
            inject = strstr(path, "/.fulgur-extract-") &&
                     count >= (ssize_t)(sizeof suffix - 1) &&
                     strcmp(path + count - (sizeof suffix - 1), suffix) == 0;
        }
    }
    const int result = next_close(fd);
    if (!result && inject) {
        errno = EIO;
        return -1;
    }
    return result;
}
