#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int has_descriptor_path(int fd, char path[PATH_MAX]) {
    char link[64];
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    const ssize_t count = readlink(link, path, PATH_MAX - 1);
    if (count < 0) return 0;
    path[count] = '\0';
    return 1;
}

static int fail_staged_metadata(int fd, const char *op) {
    const char *fault = getenv("FG_FAULT_SYNC");
    char path[PATH_MAX];
    return fault && strcmp(fault, op) == 0 && has_descriptor_path(fd, path) &&
           strstr(path, "/.fulgur-") != NULL;
}

int fchmod(int fd, mode_t mode) {
    if (fail_staged_metadata(fd, "mode")) {
        errno = EPERM;
        return -1;
    }
    int (*real)(int, mode_t) = dlsym(RTLD_NEXT, "fchmod");
    return real(fd, mode);
}

int futimens(int fd, const struct timespec times[2]) {
    if (fail_staged_metadata(fd, "times")) {
        errno = EOPNOTSUPP;
        return -1;
    }
    int (*real)(int, const struct timespec *) = dlsym(RTLD_NEXT, "futimens");
    return real(fd, times);
}

int fsync(int fd) {
    int (*next_fsync)(int) = dlsym(RTLD_NEXT, "fsync");
    const char *fault = getenv("FG_FAULT_SYNC");
    struct stat info;
    if (fault && fstat(fd, &info) == 0) {
        if (strcmp(fault, "metadata-sync") == 0 && S_ISREG(info.st_mode) &&
            (fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY) {
            errno = EIO;
            return -1;
        }
        if (S_ISDIR(info.st_mode) && strcmp(fault, "interrupt") == 0) {
            const int result = next_fsync(fd);
            if (!result) raise(SIGINT);
            return result;
        }
        char path[PATH_MAX];
        if ((S_ISDIR(info.st_mode) && strcmp(fault, "directory") == 0) ||
            (strcmp(fault, "file") == 0 && has_descriptor_path(fd, path) &&
             strstr(path, "/.fulgur-") != NULL)) {
            errno = EIO;
            return -1;
        }
    }
    return next_fsync(fd);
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

// Deliver the signal after the cancellation check and before write(2).
ssize_t write(int fd, const void *buf, size_t count) {
    ssize_t (*next_write)(int, const void *, size_t) = dlsym(RTLD_NEXT, "write");
    if (fd == STDOUT_FILENO && getenv("FG_FAULT_PIPE_ENTRY")) raise(SIGTERM);
    return next_write(fd, buf, count);
}
