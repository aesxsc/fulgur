#include "gpu_worker_transport.h"

#if defined(__linux__) && defined(FG_CUDA)

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>

namespace fg_worker::detail {
namespace {

bool wait_readable(int fd, int &timeout_ms, const std::atomic<int> *interrupted,
                   const std::atomic<bool> *cancel = nullptr) {
    for (;;) {
        if (interrupted && interrupted->load(std::memory_order_relaxed)) return false;
        if (cancel && cancel->load(std::memory_order_relaxed)) return false;
        if (timeout_ms < 0 && !interrupted && !cancel) return true;
        pollfd pfd{fd, POLLIN, 0};
        const int wait_ms = timeout_ms >= 0 ? std::min(timeout_ms, 50) : 50;
        const int pr = ::poll(&pfd, 1, wait_ms);
        if (pr > 0) return true;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (timeout_ms >= 0) {
            timeout_ms -= wait_ms;
            if (timeout_ms <= 0) return false;
        }
    }
}

} // namespace

bool is_private_dir(const std::string &path) {
    struct stat st{};
    return ::lstat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode) &&
           st.st_uid == ::geteuid() && (st.st_mode & 0077) == 0;
}

bool ensure_secure_dir(const std::string &path) {
    struct stat st{};
    if (::lstat(path.c_str(), &st) != 0) {
        if (errno != ENOENT) return false;
        if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) return false;
        if (::lstat(path.c_str(), &st) != 0) return false;
    }
    if (!S_ISDIR(st.st_mode)) return false;
    if (st.st_uid != ::geteuid()) return false;
    if ((st.st_mode & 0777) != 0700) {
        if (::chmod(path.c_str(), 0700) != 0) return false;
        if (::lstat(path.c_str(), &st) != 0 || (st.st_mode & 0777) != 0700) return false;
    }
    return true;
}

std::string resolve_runtime_dir() {
    const uid_t uid = ::geteuid();
    if (const char *xdg = std::getenv("XDG_RUNTIME_DIR"); xdg && xdg[0] == '/') {
        const std::string base(xdg);
        if (is_private_dir(base)) return base + "/fulgur";
    }
    const std::string run_user = "/run/user/" + std::to_string(uid);
    if (is_private_dir(run_user)) return run_user + "/fulgur";
    const std::string tmp_dir = "/tmp/fulgur-" + std::to_string(uid);
    if (ensure_secure_dir(tmp_dir)) return tmp_dir;
    return {};
}

bool verify_peer_uid(int sock_fd) {
    ucred cred{};
    socklen_t len = sizeof(cred);
    if (::getsockopt(sock_fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) != 0) return false;
    return cred.uid == ::geteuid();
}

int connect_socket(const std::string &sock_path) {
    UniqueFd fd(::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0));
    if (!fd) return -1;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) return -1;
    std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::connect(fd.fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) != 0)
        return -1;
    if (!verify_peer_uid(fd.fd)) return -1;
    return fd.release();
}

bool send_all_with_fds(int sock_fd, const void *buf, size_t len, const int *fds, size_t fd_count) {
    const auto *p = static_cast<const uint8_t *>(buf);
    size_t sent = 0;
    bool sent_fds = (fd_count == 0);
    while (sent < len) {
        msghdr msg{};
        iovec iov{const_cast<uint8_t *>(p + sent), len - sent};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 2)]{};
        if (!sent_fds) {
            msg.msg_control = cbuf;
            msg.msg_controllen = CMSG_SPACE(sizeof(int) * fd_count);
            cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
            cmsg->cmsg_level = SOL_SOCKET;
            cmsg->cmsg_type = SCM_RIGHTS;
            cmsg->cmsg_len = CMSG_LEN(sizeof(int) * fd_count);
            std::memcpy(CMSG_DATA(cmsg), fds, sizeof(int) * fd_count);
        }
        const ssize_t n = ::sendmsg(sock_fd, &msg, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
        sent_fds = true;
    }
    return true;
}

bool recv_all_with_fds(int sock_fd, void *buf, size_t len, std::vector<int> &out_fds,
                       int timeout_ms, const std::atomic<int> *interrupted) {
    auto *p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < len) {
        if (!wait_readable(sock_fd, timeout_ms, interrupted)) return false;
        msghdr msg{};
        iovec iov{p + got, len - got};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 4)]{};
        msg.msg_control = cbuf;
        msg.msg_controllen = sizeof(cbuf);
        const ssize_t n = ::recvmsg(sock_fd, &msg, MSG_CMSG_CLOEXEC);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        if (msg.msg_flags & MSG_CTRUNC) {
            for (cmsghdr *cmsg = CMSG_FIRSTHDR(&msg); cmsg; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
                if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
                    const size_t count = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                    int received[4];
                    const size_t take = std::min<size_t>(count, 4);
                    std::memcpy(received, CMSG_DATA(cmsg), take * sizeof(int));
                    for (size_t i = 0; i < take; ++i) ::close(received[i]);
                }
            }
            return false;
        }
        for (cmsghdr *cmsg = CMSG_FIRSTHDR(&msg); cmsg; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
            if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
                const size_t count = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                const auto *fds = reinterpret_cast<const int *>(CMSG_DATA(cmsg));
                for (size_t i = 0; i < count; ++i) {
                    int fd_val = -1;
                    std::memcpy(&fd_val, fds + i, sizeof(int));
                    out_fds.push_back(fd_val);
                }
            }
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

bool send_raw(int fd, const void *buf, size_t len) {
    const auto *p = static_cast<const uint8_t *>(buf);
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool recv_raw(int fd, void *buf, size_t len, const std::atomic<int> *interrupted,
              const std::atomic<bool> *cancel, int timeout_ms) {
    auto *p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < len) {
        if (!wait_readable(fd, timeout_ms, interrupted, cancel)) return false;
        const ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

void close_fds(std::vector<int> &fds) {
    for (int fd : fds)
        if (fd >= 0) ::close(fd);
    fds.clear();
}

void close_extra_fds_after_fork(int keep_fd) {
    const int devnull = ::open("/dev/null", O_RDWR);
    if (devnull >= 0) {
        ::dup2(devnull, STDIN_FILENO);
        ::dup2(devnull, STDOUT_FILENO);
        ::dup2(devnull, STDERR_FILENO);
        if (devnull > STDERR_FILENO && devnull != keep_fd) ::close(devnull);
    }
    DIR *dir = ::opendir("/proc/self/fd");
    if (dir) {
        const int dir_fd = ::dirfd(dir);
        while (const dirent *ent = ::readdir(dir)) {
            if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
            const int fd = std::atoi(ent->d_name);
            if (fd > STDERR_FILENO && fd != dir_fd && fd != keep_fd) ::close(fd);
        }
        ::closedir(dir);
    } else {
        long max_fd = ::sysconf(_SC_OPEN_MAX);
        if (max_fd < 0 || max_fd > 65536) max_fd = 65536;
        for (int fd = 3; fd < static_cast<int>(max_fd); ++fd)
            if (fd != keep_fd) ::close(fd);
    }
    if (keep_fd >= 0) {
        const int flags = ::fcntl(keep_fd, F_GETFD);
        if (flags >= 0) ::fcntl(keep_fd, F_SETFD, flags & ~FD_CLOEXEC);
    }
}

} // namespace fg_worker::detail

#endif
