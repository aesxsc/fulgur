#pragma once

#if defined(__linux__) && defined(FG_CUDA)

#include <atomic>
#include <cstddef>
#include <string>
#include <unistd.h>
#include <vector>

namespace fg_worker::detail {

struct UniqueFd {
    int fd = -1;
    UniqueFd() = default;
    explicit UniqueFd(int f) : fd(f) {}
    ~UniqueFd() { reset(); }
    UniqueFd(const UniqueFd &) = delete;
    UniqueFd &operator=(const UniqueFd &) = delete;
    UniqueFd(UniqueFd &&other) noexcept : fd(other.fd) { other.fd = -1; }
    UniqueFd &operator=(UniqueFd &&other) noexcept {
        if (this != &other) {
            reset();
            fd = other.fd;
            other.fd = -1;
        }
        return *this;
    }
    void reset(int next = -1) noexcept {
        if (fd >= 0) ::close(fd);
        fd = next;
    }
    int release() noexcept {
        const int out = fd;
        fd = -1;
        return out;
    }
    explicit operator bool() const noexcept { return fd >= 0; }
};

bool is_private_dir(const std::string &path);
bool ensure_secure_dir(const std::string &path);
std::string resolve_runtime_dir();
bool verify_peer_uid(int sock_fd);
int connect_socket(const std::string &sock_path);
bool send_all_with_fds(int sock_fd, const void *buf, size_t len, const int *fds, size_t fd_count);
bool recv_all_with_fds(int sock_fd, void *buf, size_t len, std::vector<int> &out_fds,
                       int timeout_ms = -1, const std::atomic<int> *interrupted = nullptr);
bool send_raw(int fd, const void *buf, size_t len);
bool recv_raw(int fd, void *buf, size_t len, const std::atomic<int> *interrupted = nullptr,
              const std::atomic<bool> *cancel = nullptr, int timeout_ms = -1);
void close_fds(std::vector<int> &fds);
void close_extra_fds_after_fork(int keep_fd = -1);

} // namespace fg_worker::detail

#endif
