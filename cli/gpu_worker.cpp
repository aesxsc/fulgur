#include "gpu_worker.h"
#include "json_text.h"
#include "../src/internal.h"
#include "../src/parallelism.h"

#if defined(__linux__) && defined(FG_CUDA)

#ifdef FG_CUDA_DEVICE_API
#include "fulgur_cuda.h"
#endif
#include <cuda_runtime_api.h>

#define XXH_INLINE_ALL
#include "../third_party/xxhash/xxhash.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <mutex>
#include <new>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;

namespace fg_worker {
namespace {

constexpr uint32_t kReqMagic = 0x31574746u;  // "FGW1"
constexpr uint32_t kRespMagic = 0x31524746u; // "FGR1"
constexpr uint16_t kProtoVersion = 2u;

constexpr uint16_t kOpStatus = 1u;
constexpr uint16_t kOpStop = 2u;
constexpr uint16_t kOpEncode = 3u;
constexpr uint16_t kOpDecode = 4u;
constexpr uint16_t kOpTest = 5u;
constexpr uint16_t kOpShmEncode = 6u;

constexpr uint16_t kRespOk = 0u;
constexpr uint16_t kRespBusy = 1u;
constexpr uint16_t kRespRejected = 2u;
constexpr uint16_t kRespError = 3u;

constexpr uint32_t kFlagChecked = 1u << 0;
constexpr uint32_t kFlagPipelined = 1u << 1;
constexpr uint32_t kFlagTestOnly = 1u << 2;

constexpr uint32_t kIoReadErr = 1u << 0;
constexpr uint32_t kIoWriteErr = 1u << 1;

constexpr size_t kReqWireSize = 64u;
constexpr size_t kRespWireSize = 48u;
constexpr size_t kMaxStatusPayload = 2048u;

constexpr uint64_t kDefaultAutoIdleSec = 60u;
constexpr uint64_t kDefaultManualIdleSec = 300u;
constexpr uint64_t kDefaultTrimSec = 5u;

constexpr unsigned kShmSlots = 3u;
constexpr size_t kShmInBytes = fg::batch; // 8 MiB
// Worst-case single 8 MiB batch records + header headroom, 4 KiB aligned.
constexpr size_t kShmOutCap = ((fg::batch + (fg::batch / fg::min_tile + 8u) * fg::record + 4095u) & ~size_t(4095u));
constexpr size_t kShmSlotStride = kShmInBytes + kShmOutCap;
constexpr size_t kShmTotalBytes = kShmSlots * kShmSlotStride;

struct ShmBatchMsg {
    uint32_t slot = 0;
    uint32_t bytes = 0;
    uint32_t status = 0;
    uint32_t seq = 0;
};
static_assert(sizeof(ShmBatchMsg) == 16u);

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

void put_u16(uint8_t *p, uint16_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
}
void put_u32(uint8_t *p, uint32_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
    p[2] = uint8_t(v >> 16);
    p[3] = uint8_t(v >> 24);
}
void put_u64(uint8_t *p, uint64_t v) {
    put_u32(p, uint32_t(v));
    put_u32(p + 4, uint32_t(v >> 32));
}
uint16_t get_u16(const uint8_t *p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}
uint32_t get_u32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
uint64_t get_u64(const uint8_t *p) {
    return uint64_t(get_u32(p)) | (uint64_t(get_u32(p + 4)) << 32);
}

struct WireRequest {
    uint16_t op = 0;
    uint32_t preset = 0;
    uint32_t flags = 0;
    int32_t device = 0;
    uint64_t input_offset = 0;
    uint64_t input_size = 0;
    std::array<uint8_t, 16> digest{};
};

struct WireResponse {
    uint16_t code = kRespError;
    uint32_t fg_st = FG_GPU_ERROR;
    uint32_t backend = FG_BACKEND_NONE;
    int32_t sys_errno = 0;
    uint32_t io_flags = 0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    uint32_t payload_len = 0;
};

void encode_req(const WireRequest &r, uint8_t out[kReqWireSize]) {
    std::memset(out, 0, kReqWireSize);
    put_u32(out + 0, kReqMagic);
    put_u16(out + 4, kProtoVersion);
    put_u16(out + 6, r.op);
    put_u32(out + 8, r.preset);
    put_u32(out + 12, r.flags);
    put_u32(out + 16, static_cast<uint32_t>(r.device));
    put_u64(out + 24, r.input_offset);
    put_u64(out + 32, r.input_size);
    std::memcpy(out + 40, r.digest.data(), 16);
}

bool decode_req(const uint8_t in[kReqWireSize], WireRequest &r) {
    if (get_u32(in + 0) != kReqMagic || get_u16(in + 4) != kProtoVersion) return false;
    r.op = get_u16(in + 6);
    r.preset = get_u32(in + 8);
    r.flags = get_u32(in + 12);
    r.device = static_cast<int32_t>(get_u32(in + 16));
    r.input_offset = get_u64(in + 24);
    r.input_size = get_u64(in + 32);
    std::memcpy(r.digest.data(), in + 40, 16);
    return true;
}

void encode_resp(const WireResponse &r, uint8_t out[kRespWireSize]) {
    std::memset(out, 0, kRespWireSize);
    put_u32(out + 0, kRespMagic);
    put_u16(out + 4, kProtoVersion);
    put_u16(out + 6, r.code);
    put_u32(out + 8, r.fg_st);
    put_u32(out + 12, r.backend);
    put_u32(out + 16, static_cast<uint32_t>(r.sys_errno));
    put_u32(out + 20, r.io_flags);
    put_u64(out + 24, r.input_bytes);
    put_u64(out + 32, r.output_bytes);
    put_u32(out + 40, r.payload_len);
}

bool decode_resp(const uint8_t in[kRespWireSize], WireResponse &r) {
    if (get_u32(in + 0) != kRespMagic || get_u16(in + 4) != kProtoVersion) return false;
    r.code = get_u16(in + 6);
    r.fg_st = get_u32(in + 8);
    r.backend = get_u32(in + 12);
    r.sys_errno = static_cast<int32_t>(get_u32(in + 16));
    r.io_flags = get_u32(in + 20);
    r.input_bytes = get_u64(in + 24);
    r.output_bytes = get_u64(in + 32);
    r.payload_len = get_u32(in + 40);
    return r.payload_len <= kMaxStatusPayload;
}

uint64_t env_u64_pair(const char *primary, const char *legacy, uint64_t fallback) {
    const char *v = std::getenv(primary);
    if (!v || !*v) v = std::getenv(legacy);
    if (!v || !*v) return fallback;
    uint64_t out = 0;
    const auto res = std::from_chars(v, v + std::strlen(v), out);
    return (res.ec == std::errc() && *res.ptr == '\0') ? out : fallback;
}

std::string hex16(const std::array<uint8_t, 16> &digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (size_t i = 0; i < 8; ++i) {
        out[2 * i] = kHex[digest[i] >> 4];
        out[2 * i + 1] = kHex[digest[i] & 0xf];
    }
    return out;
}

bool parse_hex32(std::string_view text, std::array<uint8_t, 16> &digest) {
    if (text.size() != 32) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 16; ++i) {
        const int hi = nib(text[2 * i]);
        const int lo = nib(text[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        digest[i] = uint8_t((hi << 4) | lo);
    }
    return true;
}

std::string hex32(const std::array<uint8_t, 16> &digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (size_t i = 0; i < 16; ++i) {
        out[2 * i] = kHex[digest[i] >> 4];
        out[2 * i + 1] = kHex[digest[i] & 0xf];
    }
    return out;
}

struct WorkerConfig {
    int device = 0;
    std::array<uint8_t, 16> digest{};
    std::string dir_path;
    std::string sock_path;
    std::string lock_path;
    bool valid = false;
};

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

WorkerConfig resolve_config(const fs::path &exe_path, int device_arg) {
    WorkerConfig cfg;
    if (::geteuid() != ::getuid()) return cfg; // Refuse setuid operation.
    if (const char *cvd = std::getenv("CUDA_VISIBLE_DEVICES"); cvd && cvd[0] == '\0')
        return cfg; // Explicit empty CUDA_VISIBLE_DEVICES hides all GPUs.
    cfg.dir_path = resolve_runtime_dir();
    if (cfg.dir_path.empty()) return cfg;
    cfg.device = device_arg < 0 ? 0 : device_arg;

    XXH3_state_t h;
    XXH3_128bits_reset(&h);
    auto add_str = [&](std::string_view s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        XXH3_128bits_update(&h, &len, sizeof(len));
        if (len) XXH3_128bits_update(&h, s.data(), len);
    };
    auto add_env = [&](const char *name) {
        add_str(name);
        const char *v = std::getenv(name);
        const uint8_t present = v ? 1u : 0u;
        XXH3_128bits_update(&h, &present, sizeof(present));
        if (v) add_str(std::string_view(v));
    };
    add_str("FGW2");
    add_str(fg_version_string());
    const uint32_t features = fg_build_features();
    XXH3_128bits_update(&h, &features, sizeof(features));
    XXH3_128bits_update(&h, &cfg.device, sizeof(cfg.device));
    struct stat exe_st{};
    if (::stat(exe_path.c_str(), &exe_st) == 0) {
        const uint64_t meta[5] = {
            static_cast<uint64_t>(exe_st.st_dev),
            static_cast<uint64_t>(exe_st.st_ino),
            static_cast<uint64_t>(exe_st.st_size),
            static_cast<uint64_t>(exe_st.st_mtim.tv_sec),
            static_cast<uint64_t>(exe_st.st_mtim.tv_nsec),
        };
        XXH3_128bits_update(&h, meta, sizeof(meta));
    } else {
        add_str(exe_path.native());
    }
    add_env("CUDA_VISIBLE_DEVICES");
    add_env("CUDA_DEVICE_ORDER");
    add_env("CUDA_MODULE_LOADING");
    add_env("FULGUR_MAX_VRAM_MIB");
    add_env("FULGUR_THREADS");
    // Scope automatic sessions to the caller's cgroup so same-UID jobs in
    // different containers or scheduler allocations do not share a worker.
    if (FILE *cg = std::fopen("/proc/self/cgroup", "r")) {
        char buf[512];
        while (std::fgets(buf, sizeof(buf), cg)) {
            if (std::strncmp(buf, "0::", 3) == 0) {
                add_str("cgroup");
                add_str(std::string_view(buf));
                break;
            }
        }
        std::fclose(cg);
    }
    add_str("CUDA_DEVICE_MAX_CONNECTIONS");
    const char *mc = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
    add_str(mc && *mc ? std::string_view(mc) : std::string_view("2"));
    const XXH128_hash_t hash = XXH3_128bits_digest(&h);
    put_u64(cfg.digest.data(), hash.low64);
    put_u64(cfg.digest.data() + 8, hash.high64);

    const std::string tag = hex16(cfg.digest);
    cfg.sock_path = cfg.dir_path + "/w-" + tag + ".sock";
    cfg.lock_path = cfg.dir_path + "/w-" + tag + ".lock";
    if (cfg.sock_path.size() >= sizeof(sockaddr_un::sun_path)) return cfg;
    cfg.valid = true;
    return cfg;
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
                       int timeout_ms = -1, const std::atomic<int> *interrupted = nullptr) {
    auto *p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < len) {
        if (interrupted && interrupted->load(std::memory_order_relaxed)) return false;
        if (timeout_ms >= 0 || interrupted) {
            pollfd pfd{sock_fd, POLLIN, 0};
            const int wait_ms = timeout_ms >= 0 ? std::min(timeout_ms, 50) : 50;
            const int pr = ::poll(&pfd, 1, wait_ms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) {
                if (timeout_ms >= 0) {
                    timeout_ms -= wait_ms;
                    if (timeout_ms <= 0) return false;
                }
                continue;
            }
        }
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

bool recv_raw(int fd, void *buf, size_t len, const std::atomic<int> *interrupted = nullptr,
              const std::atomic<bool> *cancel = nullptr, int timeout_ms = -1) {
    auto *p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < len) {
        if (interrupted && interrupted->load(std::memory_order_relaxed)) return false;
        if (cancel && cancel->load(std::memory_order_relaxed)) return false;
        if (timeout_ms >= 0 || interrupted || cancel) {
            pollfd pfd{fd, POLLIN, 0};
            const int wait_ms = timeout_ms >= 0 ? std::min(timeout_ms, 50) : 50;
            const int pr = ::poll(&pfd, 1, wait_ms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) {
                if (timeout_ms >= 0) {
                    timeout_ms -= wait_ms;
                    if (timeout_ms <= 0) return false;
                }
                continue;
            }
        }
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

void close_extra_fds_after_fork(int keep_fd = -1) {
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

struct SpawnHandle {
    UniqueFd ready_fd;
    UniqueFd lock_fd;
    bool already_running = false;
    bool contested = false;
    bool started = false;
};

SpawnHandle start_worker_async(const fs::path &exe_path, const WorkerConfig &cfg,
                               uint64_t idle_sec, uint64_t trim_sec, bool blocking_lock) {
    SpawnHandle handle;
    if (!ensure_secure_dir(cfg.dir_path)) return handle;
    handle.lock_fd.reset(::open(cfg.lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600));
    if (!handle.lock_fd) return handle;
    const int lock_flags = blocking_lock ? LOCK_EX : (LOCK_EX | LOCK_NB);
    if (::flock(handle.lock_fd.fd, lock_flags) != 0) {
        if (!blocking_lock && errno == EWOULDBLOCK) {
            handle.contested = true;
            handle.started = true;
        }
        handle.lock_fd.reset();
        return handle;
    }

    // Another client may have finished starting the worker while we waited for flock.
    {
        UniqueFd probe(connect_socket(cfg.sock_path));
        if (probe) {
            handle.already_running = true;
            handle.started = true;
            handle.lock_fd.reset();
            return handle;
        }
    }
    ::unlink(cfg.sock_path.c_str());

    int rpipe[2] = {-1, -1};
    if (::pipe2(rpipe, O_CLOEXEC) != 0) return handle;
    UniqueFd read_end(rpipe[0]);
    UniqueFd write_end(rpipe[1]);
    ::fcntl(read_end.fd, F_SETFL, ::fcntl(read_end.fd, F_GETFL) | O_NONBLOCK);

    const std::string exe_str = exe_path.native();
    const std::string dev_str = std::to_string(cfg.device);
    const std::string idle_str = std::to_string(idle_sec);
    const std::string trim_str = std::to_string(trim_sec);
    const std::string digest_str = hex32(cfg.digest);
    const std::string ready_str = std::to_string(write_end.fd);

    const pid_t mid = ::fork();
    if (mid < 0) return handle;
    if (mid == 0) {
        // Intermediate child forks grandchild and exits immediately to avoid zombies.
        if (::setsid() < 0) _exit(126);
        const pid_t grand = ::fork();
        if (grand < 0) _exit(126);
        if (grand > 0) _exit(0);
        const int keep = write_end.fd;
        close_extra_fds_after_fork(keep);
        char *const argv[] = {
            const_cast<char *>(exe_str.c_str()),
            const_cast<char *>("--internal-gpu-worker"),
            const_cast<char *>(cfg.sock_path.c_str()),
            const_cast<char *>(dev_str.c_str()),
            const_cast<char *>(idle_str.c_str()),
            const_cast<char *>(trim_str.c_str()),
            const_cast<char *>(digest_str.c_str()),
            const_cast<char *>("--ready-fd"),
            const_cast<char *>(ready_str.c_str()),
            nullptr
        };
        ::execv(exe_str.c_str(), argv);
        const char fail = '0';
        (void)::write(keep, &fail, 1);
        _exit(127);
    }
    write_end.reset();
    int status = 0;
    while (::waitpid(mid, &status, 0) < 0 && errno == EINTR) {}

    handle.ready_fd = std::move(read_end);
    handle.started = true;
    return handle;
}

bool spawn_worker(const fs::path &exe_path, const WorkerConfig &cfg,
                  uint64_t idle_sec, uint64_t trim_sec) {
    SpawnHandle h = start_worker_async(exe_path, cfg, idle_sec, trim_sec, true);
    if (!h.started) return false;
    if (h.already_running) return true;
    if (!h.ready_fd) return false;

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        const int rem_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        pollfd pfd{h.ready_fd.fd, POLLIN | POLLHUP | POLLERR, 0};
        const int pr = ::poll(&pfd, 1, std::max(1, rem_ms));
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) return false;
        char ch = 0;
        const ssize_t n = ::read(h.ready_fd.fd, &ch, 1);
        if (n == 1 && ch == '1') {
            UniqueFd probe(connect_socket(cfg.sock_path));
            return bool(probe);
        }
        return false;
    }
}

bool query_status(const WorkerConfig &cfg, StatusInfo &info) {
    info = {};
    info.device_ordinal = cfg.device;
    info.socket_path = cfg.sock_path;
    UniqueFd fd(connect_socket(cfg.sock_path));
    if (!fd) return false;
    WireRequest req{};
    req.op = kOpStatus;
    req.device = cfg.device;
    req.digest = cfg.digest;
    uint8_t raw_req[kReqWireSize];
    encode_req(req, raw_req);
    if (!send_all_with_fds(fd.fd, raw_req, sizeof(raw_req), nullptr, 0)) return false;

    uint8_t raw_resp[kRespWireSize];
    std::vector<int> fds;
    if (!recv_all_with_fds(fd.fd, raw_resp, sizeof(raw_resp), fds, 1000)) {
        close_fds(fds);
        return false;
    }
    close_fds(fds);
    WireResponse resp{};
    if (!decode_resp(raw_resp, resp) || resp.code != kRespOk) return false;
    std::string payload(resp.payload_len, '\0');
    if (resp.payload_len) {
        if (!recv_all_with_fds(fd.fd, payload.data(), payload.size(), fds, 1000)) {
            close_fds(fds);
            return false;
        }
        close_fds(fds);
    }
    info.running = true;
    info.busy = (resp.io_flags & 1u) != 0;
    info.trimmed = (resp.io_flags & 2u) != 0;
    info.context_ready = (resp.io_flags & 4u) != 0;
    info.pid = resp.fg_st;
    info.jobs_completed = resp.input_bytes;
    size_t pos = 0;
    auto next_line = [&]() -> std::string {
        if (pos >= payload.size()) return {};
        const size_t nl = payload.find('\n', pos);
        std::string line = nl == std::string::npos ? payload.substr(pos)
                                                   : payload.substr(pos, nl - pos);
        pos = nl == std::string::npos ? payload.size() : nl + 1;
        return line;
    };
    auto parse_u64 = [](const std::string &s) -> uint64_t {
        uint64_t v = 0;
        std::from_chars(s.data(), s.data() + s.size(), v);
        return v;
    };
    info.idle_elapsed_sec = parse_u64(next_line());
    info.trim_sec = parse_u64(next_line());
    info.idle_limit_sec = parse_u64(next_line());
    info.device_name = next_line();
    return true;
}

bool send_stop(const WorkerConfig &cfg) {
    UniqueFd fd(connect_socket(cfg.sock_path));
    if (!fd) return false;
    WireRequest req{};
    req.op = kOpStop;
    req.device = cfg.device;
    req.digest = cfg.digest;
    uint8_t raw_req[kReqWireSize];
    encode_req(req, raw_req);
    if (!send_all_with_fds(fd.fd, raw_req, sizeof(raw_req), nullptr, 0)) return false;
    uint8_t raw_resp[kRespWireSize];
    std::vector<int> fds;
    recv_all_with_fds(fd.fd, raw_resp, sizeof(raw_resp), fds, 5000);
    close_fds(fds);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
    while (std::chrono::steady_clock::now() < deadline) {
        UniqueFd probe(connect_socket(cfg.sock_path));
        if (!probe) return true;
        ::usleep(5000);
    }
    return true;
}

// Raw FD stream adapter inside worker with buffered output & cooperative cancel.
struct WorkerStreamIO {
    int in_fd = -1;
    int out_fd = -1;
    bool test_only = false;
    uint64_t read_offset = 0;
    uint64_t read_limit = 0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    int sys_errno = 0;
    bool read_error = false;
    bool write_error = false;
    std::atomic<bool> *cancel = nullptr;
    std::vector<uint8_t> out_buf;
    size_t out_used = 0;

    bool flush_output() {
        if (test_only || out_used == 0) return true;
        size_t off = 0;
        while (off < out_used) {
            if (cancel && cancel->load(std::memory_order_relaxed)) return false;
            const ssize_t n = ::write(out_fd, out_buf.data() + off, out_used - off);
            if (n < 0) {
                if (errno == EINTR) continue;
                sys_errno = errno;
                write_error = true;
                return false;
            }
            if (n == 0) {
                sys_errno = EIO;
                write_error = true;
                return false;
            }
            off += static_cast<size_t>(n);
        }
        out_used = 0;
        return true;
    }

    static fg_status read_cb(void *user, void *dst, size_t capacity, size_t *got) {
        auto &io = *static_cast<WorkerStreamIO *>(user);
        *got = 0;
        if (io.cancel && io.cancel->load(std::memory_order_relaxed)) return FG_IO_ERROR;
        if (io.input_bytes >= io.read_limit) return FG_OK;
        const size_t want = static_cast<size_t>(
            std::min<uint64_t>(capacity, io.read_limit - io.input_bytes));
        while (true) {
            const ssize_t n = ::pread(io.in_fd, dst, want,
                                      static_cast<off_t>(io.read_offset + io.input_bytes));
            if (n < 0) {
                if (errno == EINTR) {
                    if (io.cancel && io.cancel->load(std::memory_order_relaxed)) return FG_IO_ERROR;
                    continue;
                }
                io.sys_errno = errno;
                io.read_error = true;
                return FG_IO_ERROR;
            }
            io.input_bytes += static_cast<uint64_t>(n);
            *got = static_cast<size_t>(n);
            return FG_OK;
        }
    }

    static fg_status write_cb(void *user, const void *src, size_t size) {
        auto &io = *static_cast<WorkerStreamIO *>(user);
        if (io.cancel && io.cancel->load(std::memory_order_relaxed)) return FG_IO_ERROR;
        io.output_bytes += size;
        if (io.test_only || size == 0) return FG_OK;
        const auto *bytes = static_cast<const uint8_t *>(src);
        if (size >= io.out_buf.size()) {
            if (!io.flush_output()) return FG_IO_ERROR;
            size_t off = 0;
            while (off < size) {
                if (io.cancel && io.cancel->load(std::memory_order_relaxed)) return FG_IO_ERROR;
                const ssize_t n = ::write(io.out_fd, bytes + off, size - off);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    io.sys_errno = errno;
                    io.write_error = true;
                    return FG_IO_ERROR;
                }
                if (n == 0) {
                    io.sys_errno = EIO;
                    io.write_error = true;
                    return FG_IO_ERROR;
                }
                off += static_cast<size_t>(n);
            }
            return FG_OK;
        }
        if (io.out_used + size > io.out_buf.size()) {
            if (!io.flush_output()) return FG_IO_ERROR;
        }
        std::memcpy(io.out_buf.data() + io.out_used, bytes, size);
        io.out_used += size;
        return FG_OK;
    }
};

std::atomic<int> g_worker_signal{0};
void on_worker_signal(int sig) { g_worker_signal.store(sig, std::memory_order_relaxed); }

struct WorkerRuntime {
    int device = 0;
    std::string device_name;
    bool context_ready = false;
    // Cached encoders per standard preset (0=FAST, 1=BALANCED, 2=HIGH) so switching
    // presets across invocations never destroys and recreates CUDA encoders.
    fg_encoder *encoders[3]{};
#ifdef FG_CUDA_DEVICE_API
    fg_cuda_decoder *decoder = nullptr;
#endif
    UniqueFd shm_fd;
    fg::byte *shm_base = nullptr;
    bool shm_pinned = false;
    std::atomic<bool> trimmed{false};
    bool fatal_gpu_error = false;

    void release_shm() noexcept {
        if (shm_base && shm_base != MAP_FAILED) {
            if (shm_pinned) {
                cudaHostUnregister(shm_base);
                cudaGetLastError();
                shm_pinned = false;
            }
            ::munmap(shm_base, kShmTotalBytes);
            shm_base = nullptr;
        }
        shm_fd.reset();
    }

    bool ensure_shm() {
        if (shm_fd && shm_base) return true;
        UniqueFd fd(::memfd_create("fulgur-shm", MFD_CLOEXEC));
        if (!fd) return false;
        if (::ftruncate(fd.fd, static_cast<off_t>(kShmTotalBytes)) != 0) return false;
        void *p = ::mmap(nullptr, kShmTotalBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd.fd, 0);
        if (p == MAP_FAILED) return false;
        shm_fd = std::move(fd);
        shm_base = static_cast<fg::byte *>(p);
        if (cudaHostRegister(shm_base, kShmTotalBytes, cudaHostRegisterDefault) == cudaSuccess) {
            shm_pinned = true;
        } else {
            cudaGetLastError();
            shm_pinned = false;
        }
        return true;
    }

    void shutdown() noexcept {
        release_shm();
#ifdef FG_CUDA_DEVICE_API
        if (decoder) {
            fg_cuda_decoder_destroy(decoder);
            decoder = nullptr;
        }
#endif
        for (auto &enc : encoders) {
            if (enc) {
                fg_encoder_destroy(enc);
                enc = nullptr;
            }
        }
        if (context_ready) {
            cudaDeviceReset();
            cudaGetLastError();
            context_ready = false;
        }
    }

    ~WorkerRuntime() { shutdown(); }

    static int preset_slot(fg_preset p) {
        if (p == FG_FAST) return 0;
        if (p == FG_BALANCED) return 1;
        if (p == FG_HIGH) return 2;
        return -1;
    }

    bool init_cuda(int dev) {
        device = dev;
        setenv("CUDA_DEVICE_MAX_CONNECTIONS", "2", 0);
        if (cudaSetDevice(device) != cudaSuccess) return false;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            device_name = prop.name;
        } else {
            cudaGetLastError();
            device_name = "CUDA device " + std::to_string(device);
        }
        // Pre-warm the primary context and default High encoder handle (no buffers yet).
        fg_encoder *enc = nullptr;
        if (fg_encoder_create_with_backend(&enc, FG_HIGH, FG_BACKEND_CUDA, device) != FG_OK)
            return false;
        encoders[2] = enc;
        context_ready = true;
        return true;
    }

    fg_status acquire_encoder(fg_preset preset, fg_encoder *&out, bool &temporary) {
        out = nullptr;
        temporary = false;
        const int slot = preset_slot(preset);
        if (slot >= 0) {
            if (!encoders[slot]) {
                const auto st = fg_encoder_create_with_backend(&encoders[slot], preset,
                                                               FG_BACKEND_CUDA, device);
                if (st != FG_OK) {
                    if (st == FG_GPU_ERROR) fatal_gpu_error = true;
                    return st;
                }
            }
            out = encoders[slot];
            return FG_OK;
        }
        // Extreme / Max-Ratio: allocate on demand and destroy immediately after job.
        const auto st = fg_encoder_create_with_backend(&out, preset, FG_BACKEND_CUDA, device);
        if (st != FG_OK) {
            if (st == FG_GPU_ERROR) fatal_gpu_error = true;
            return st;
        }
        temporary = true;
        return FG_OK;
    }

    void trim() {
        release_shm();
        bool all_ok = true;
        for (auto &enc : encoders) {
            if (!enc) continue;
            const auto st = fg_encoder_trim(enc);
            if (st != FG_OK) {
                all_ok = false;
                fg_encoder_destroy(enc);
                enc = nullptr;
                if (st == FG_GPU_ERROR) fatal_gpu_error = true;
            }
        }
#ifdef FG_CUDA_DEVICE_API
        if (decoder) {
            const auto st = fg_cuda_decoder_trim(decoder);
            if (st != FG_OK) {
                all_ok = false;
                fg_cuda_decoder_destroy(decoder);
                decoder = nullptr;
                if (st == FG_GPU_ERROR) fatal_gpu_error = true;
            }
        }
#endif
        trimmed.store(all_ok, std::memory_order_release);
    }

    void execute_shm_encode(int client_fd, const WireRequest &req,
                            std::atomic<bool> &cancel) noexcept try {
        auto send_reject = [&](uint16_t code, fg_status st) {
            WireResponse resp{};
            resp.code = code;
            resp.fg_st = static_cast<uint32_t>(st);
            uint8_t raw_resp[kRespWireSize];
            encode_resp(resp, raw_resp);
            send_all_with_fds(client_fd, raw_resp, sizeof(raw_resp), nullptr, 0);
        };

        const auto preset = static_cast<fg_preset>(req.preset);
        if (preset_slot(preset) < 0 || req.input_size != kShmTotalBytes) {
            send_reject(kRespRejected, FG_INVALID_ARGUMENT);
            return;
        }
        if (cudaSetDevice(device) != cudaSuccess) {
            fatal_gpu_error = true;
            send_reject(kRespError, FG_GPU_ERROR);
            return;
        }
        trimmed.store(false, std::memory_order_release);

        fg_encoder *enc = nullptr;
        bool temporary = false;
        const auto est = acquire_encoder(preset, enc, temporary);
        if (est != FG_OK || !enc) {
            send_reject(kRespError, est);
            return;
        }
        if (!ensure_shm()) {
            send_reject(kRespError, FG_NO_MEMORY);
            return;
        }
        const bool two_lanes = (fg::encoder_prepare_lane(enc, 1u) == FG_OK);

        WireResponse ok{};
        ok.code = kRespOk;
        ok.fg_st = FG_OK;
        ok.backend = FG_BACKEND_CUDA;
        uint8_t raw_ok[kRespWireSize];
        encode_resp(ok, raw_ok);
        const int send_shm = shm_fd.fd;
        if (!send_all_with_fds(client_fd, raw_ok, sizeof(raw_ok), &send_shm, 1)) {
            return;
        }

        // Two concurrent GPU lanes (encoder->gpu + buffer_peers[0]) feed from
        // the 3-slot worker-owned memfd for full H2D/kernel/D2H + host I/O overlap.
        UniqueFd done_efd(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC));
        const int done_fd = done_efd.fd;
        const bool pinned_shm = shm_pinned;
        struct LaneJob {
            fg_encoder *enc = nullptr;
            unsigned lane = 0;
            const fg::byte *in = nullptr;
            unsigned raw = 0;
            fg::byte *out = nullptr;
            unsigned packed = 0;
            fg_status status = FG_OK;
            uint32_t slot = 0;
            uint32_t seq = 0;
            bool pinned = false;
            int notify_fd = -1;
            std::atomic<bool> finished{false};
        };
        auto run_lane = [](LaneJob &j) {
            j.status = fg::encoder_compress_batch_records(
                j.enc, j.lane, j.in, j.raw, j.out, kShmOutCap, &j.packed, j.pinned);
            j.finished.store(true, std::memory_order_release);
            if (j.notify_fd >= 0) {
                const uint64_t one = 1u;
                (void)::write(j.notify_fd, &one, sizeof(one));
            }
        };
        using LaneWorker = fg::StreamJobWorker<LaneJob, decltype(run_lane)>;
        std::optional<LaneWorker> workers[2];
        LaneJob jobs[2];
        bool lane_busy[2]{false, false};
        unsigned active_lanes = 1u;
        fg::start_stream_worker(workers[0], run_lane);
        if (two_lanes && workers[0] && fg::start_stream_worker(workers[1], run_lane))
            active_lanes = 2u;

        unsigned order[2]{};
        unsigned q_head = 0, q_count = 0;
        bool eof = false;
        ShmBatchMsg eof_msg{};

        auto drain_oldest = [&]() -> bool {
            const unsigned l = order[q_head];
            q_head = (q_head + 1u) & 1u;
            --q_count;
            if (workers[l]) workers[l]->wait();
            lane_busy[l] = false;
            const auto &j = jobs[l];
            if (j.status == FG_GPU_ERROR) fatal_gpu_error = true;
            if (j.status != FG_OK) {
                // Drain any peer lane BEFORE replying so the worker never writes
                // into shared memory after reporting failure to the client.
                for (unsigned i = 0; i < 2; ++i) {
                    if (lane_busy[i]) {
                        if (workers[i]) workers[i]->wait();
                        lane_busy[i] = false;
                    }
                }
                q_count = 0;
            }
            ShmBatchMsg reply{j.slot, j.packed, static_cast<uint32_t>(j.status), j.seq};
            if (!send_raw(client_fd, &reply, sizeof(reply))) return false;
            return j.status == FG_OK;
        };

        bool ok_loop = true;
        while (ok_loop && !cancel.load(std::memory_order_relaxed)) {
            // Drain any already-completed head job immediately so the client writes ASAP.
            while (q_count > 0 && jobs[order[q_head]].finished.load(std::memory_order_acquire)) {
                if (!drain_oldest()) { ok_loop = false; break; }
            }
            if (!ok_loop) break;
            if (eof) {
                if (q_count > 0) {
                    if (!drain_oldest()) break;
                    continue;
                }
                ShmBatchMsg ack{eof_msg.slot, 0u, FG_OK, eof_msg.seq};
                send_raw(client_fd, &ack, sizeof(ack));
                break;
            }
            if (q_count == active_lanes) {
                if (!drain_oldest()) break;
                continue;
            }
            // If one lane is already running, wait on BOTH client_fd and done_efd
            // so either a new batch or lane completion wakes us immediately (~5 us).
            if (q_count > 0) {
                pollfd pfds[2] = {
                    {client_fd, POLLIN, 0},
                    {done_fd, POLLIN, 0}
                };
                const nfds_t nfds = (done_fd >= 0) ? 2u : 1u;
                const int pr = ::poll(pfds, nfds, 0);
                if (pr == 0) {
                    if (jobs[order[q_head]].finished.load(std::memory_order_acquire)) {
                        if (!drain_oldest()) break;
                        continue;
                    }
                    ::poll(pfds, nfds, done_fd >= 0 ? 50 : 1);
                }
                if (nfds == 2u && (pfds[1].revents & POLLIN)) {
                    uint64_t drained = 0;
                    while (::read(done_fd, &drained, sizeof(drained)) > 0) {}
                }
                if (jobs[order[q_head]].finished.load(std::memory_order_acquire)) {
                    if (!drain_oldest()) break;
                }
                if (!(pfds[0].revents & POLLIN)) continue;
            }

            ShmBatchMsg msg{};
            if (!recv_raw(client_fd, &msg, sizeof(msg), nullptr, &cancel)) break;
            if (msg.bytes == 0u) {
                eof = true;
                eof_msg = msg;
                continue;
            }
            if (msg.slot >= kShmSlots || msg.bytes > kShmInBytes) {
                ShmBatchMsg err{msg.slot, 0u, FG_INVALID_ARGUMENT, msg.seq};
                send_raw(client_fd, &err, sizeof(err));
                break;
            }
            const unsigned l = lane_busy[0] ? 1u : 0u;
            auto &j = jobs[l];
            j.enc = enc;
            j.lane = l;
            j.in = shm_base + size_t(msg.slot) * kShmSlotStride;
            j.raw = msg.bytes;
            j.out = shm_base + size_t(msg.slot) * kShmSlotStride + kShmInBytes;
            j.packed = 0;
            j.status = FG_OK;
            j.slot = msg.slot;
            j.seq = msg.seq;
            j.pinned = pinned_shm;
            j.notify_fd = done_fd;
            j.finished.store(false, std::memory_order_relaxed);
            lane_busy[l] = true;
            order[(q_head + q_count) & 1u] = l;
            ++q_count;
            if (workers[l]) {
                workers[l]->submit(j);
            } else {
                run_lane(j);
            }
        }
        // Always drain active lane workers before locals unwind.
        for (unsigned i = 0; i < 2; ++i)
            if (workers[i]) workers[i]->wait();
    } catch (...) {
        fatal_gpu_error = true;
    }

    WireResponse execute(const WireRequest &req, int in_fd, int out_fd, std::atomic<bool> &cancel) noexcept try {
        WireResponse resp{};
        resp.code = kRespOk;
        WorkerStreamIO io;
        io.in_fd = in_fd;
        io.out_fd = out_fd;
        io.test_only = (req.op == kOpTest) || ((req.flags & kFlagTestOnly) != 0);
        io.read_offset = req.input_offset;
        io.read_limit = req.input_size;
        io.cancel = &cancel;
        if (!io.test_only) io.out_buf.resize(256u << 10);

        if (cudaSetDevice(device) != cudaSuccess) {
            resp.fg_st = FG_GPU_ERROR;
            fatal_gpu_error = true;
            return resp;
        }
        trimmed.store(false, std::memory_order_release);

        if (req.op == kOpEncode) {
            const auto preset = static_cast<fg_preset>(req.preset);
            fg_encoder *enc = nullptr;
            bool temporary = false;
            const auto est = acquire_encoder(preset, enc, temporary);
            if (est != FG_OK) {
                resp.fg_st = static_cast<uint32_t>(est);
                return resp;
            }
            const bool checked = (req.flags & kFlagChecked) != 0;
            const bool pipelined = (req.flags & kFlagPipelined) != 0;
            fg_status st = FG_OK;
            if (checked) {
                st = fg_compress_stream_checked(enc, WorkerStreamIO::read_cb,
                                                WorkerStreamIO::write_cb, &io, pipelined ? 1 : 0);
            } else if (pipelined) {
                st = fg_compress_stream_pipelined(enc, WorkerStreamIO::read_cb,
                                                  WorkerStreamIO::write_cb, &io);
            } else {
                st = fg_compress_stream(enc, WorkerStreamIO::read_cb,
                                        WorkerStreamIO::write_cb, &io);
            }
            if (st == FG_OK && !io.flush_output()) st = FG_IO_ERROR;
            // Never retain multi-GiB Extreme workspaces across idle intervals.
            if (temporary && enc) {
                fg_encoder_destroy(enc);
            }
            if (st == FG_GPU_ERROR) fatal_gpu_error = true;
            resp.fg_st = static_cast<uint32_t>(st);
            resp.backend = static_cast<uint32_t>(FG_BACKEND_CUDA);
            resp.input_bytes = io.input_bytes;
            resp.output_bytes = io.output_bytes;
            resp.sys_errno = io.sys_errno;
            resp.io_flags = (io.read_error ? kIoReadErr : 0u) | (io.write_error ? kIoWriteErr : 0u);
            return resp;
        }

        if (req.op == kOpDecode || req.op == kOpTest) {
#ifdef FG_CUDA_DEVICE_API
            if (!decoder) {
                const auto st = fg_cuda_decoder_create(&decoder);
                if (st != FG_OK) {
                    resp.fg_st = static_cast<uint32_t>(st);
                    if (st == FG_GPU_ERROR) fatal_gpu_error = true;
                    return resp;
                }
            }
            fg_backend used = FG_BACKEND_NONE;
            fg_status st = fg_cuda_decompress_stream(decoder, WorkerStreamIO::read_cb,
                                                     WorkerStreamIO::write_cb, &io, &used);
            if (st == FG_OK && !io.flush_output()) st = FG_IO_ERROR;
            // Honor fulgur_cuda.h contract: retire decoder on FG_GPU_ERROR or FG_NO_MEMORY.
            if (st == FG_GPU_ERROR || st == FG_NO_MEMORY) {
                fg_cuda_decoder_destroy(decoder);
                decoder = nullptr;
            }
            if (st == FG_GPU_ERROR) fatal_gpu_error = true;
            resp.fg_st = static_cast<uint32_t>(st);
            resp.backend = static_cast<uint32_t>(used == FG_BACKEND_NONE ? FG_BACKEND_CPU : used);
            resp.input_bytes = io.input_bytes;
            resp.output_bytes = io.output_bytes;
            resp.sys_errno = io.sys_errno;
            resp.io_flags = (io.read_error ? kIoReadErr : 0u) | (io.write_error ? kIoWriteErr : 0u);
            return resp;
#else
            resp.code = kRespRejected;
            resp.fg_st = FG_UNSUPPORTED;
            return resp;
#endif
        }

        resp.code = kRespRejected;
        resp.fg_st = FG_INVALID_ARGUMENT;
        return resp;
    } catch (const std::bad_alloc &) {
        WireResponse resp{};
        resp.code = kRespOk;
        resp.fg_st = FG_NO_MEMORY;
        return resp;
    } catch (...) {
        WireResponse resp{};
        resp.code = kRespOk;
        resp.fg_st = FG_GPU_ERROR;
        fatal_gpu_error = true;
        return resp;
    }
};

fg_status fill_from_reader(fg_read_fn reader, void *user, fg::byte *dst, size_t cap, size_t &total) {
    total = 0;
    while (total < cap) {
        size_t got = 0;
        const auto st = reader(user, dst + total, cap - total, &got);
        if (st != FG_OK) return st;
        if (got == 0) break;
        total += got;
    }
    return FG_OK;
}

} // namespace

bool is_running(const fs::path &exe_path, int device) {
    const auto cfg = resolve_config(exe_path, device);
    if (!cfg.valid) return false;
    UniqueFd fd(connect_socket(cfg.sock_path));
    return bool(fd);
}

JobResult run_job(const fs::path &exe_path, DaemonPolicy policy,
                  const JobRequest &req, const std::atomic<int> &interrupted,
                  bool allow_spawn) {
    JobResult res{};
    if (policy == DaemonPolicy::Disabled) return res;
    if (req.in_fd < 0 || (!req.test_only && req.out_fd < 0)) return res;

    const auto cfg = resolve_config(exe_path, req.device);
    if (!cfg.valid) return res;

    UniqueFd sock(connect_socket(cfg.sock_path));
    if (!sock && allow_spawn) {
        const uint64_t idle_sec = env_u64_pair("FULGUR_GPU_IDLE_SECONDS", "FULGUR_DAEMON_IDLE_SECONDS",
                                               kDefaultAutoIdleSec);
        const uint64_t trim_sec = env_u64_pair("FULGUR_GPU_TRIM_SECONDS", "FULGUR_DAEMON_TRIM_SECONDS",
                                               kDefaultTrimSec);
        if (spawn_worker(exe_path, cfg, idle_sec, trim_sec)) {
            sock.reset(connect_socket(cfg.sock_path));
        }
    }
    if (!sock) return res;

    WireRequest wreq{};
    wreq.op = req.decode ? (req.test_only ? kOpTest : kOpDecode) : kOpEncode;
    wreq.preset = static_cast<uint32_t>(req.preset);
    wreq.flags = (req.checked ? kFlagChecked : 0u) |
                 (req.pipelined ? kFlagPipelined : 0u) |
                 (req.test_only ? kFlagTestOnly : 0u);
    wreq.device = cfg.device;
    wreq.input_offset = req.input_offset;
    wreq.input_size = req.input_size;
    wreq.digest = cfg.digest;

    uint8_t raw_req[kReqWireSize];
    encode_req(wreq, raw_req);
    int send_fds[2] = {req.in_fd, req.out_fd};
    const size_t fd_count = req.test_only ? 1u : 2u;
    if (!send_all_with_fds(sock.fd, raw_req, sizeof(raw_req), send_fds, fd_count)) {
        return res;
    }

    uint8_t raw_resp[kRespWireSize];
    std::vector<int> dummy_fds;
    if (!recv_all_with_fds(sock.fd, raw_resp, sizeof(raw_resp), dummy_fds, -1, &interrupted)) {
        close_fds(dummy_fds);
        if (interrupted.load(std::memory_order_relaxed)) {
            res.outcome = Outcome::Completed;
            res.status = FG_IO_ERROR;
            return res;
        }
        res.outcome = Outcome::Indeterminate;
        return res;
    }
    close_fds(dummy_fds);
    WireResponse wresp{};
    if (!decode_resp(raw_resp, wresp)) {
        res.outcome = Outcome::Indeterminate;
        return res;
    }
    if (wresp.code == kRespBusy || wresp.code == kRespRejected) {
        return res;
    }
    res.outcome = Outcome::Completed;
    res.status = static_cast<fg_status>(wresp.fg_st);
    res.backend = static_cast<fg_backend>(wresp.backend);
    res.input_bytes = wresp.input_bytes;
    res.output_bytes = wresp.output_bytes;
    res.read_error = (wresp.io_flags & kIoReadErr) != 0;
    res.write_error = (wresp.io_flags & kIoWriteErr) != 0;
    if (wresp.sys_errno) res.io_error = std::error_code(wresp.sys_errno, std::generic_category());
    return res;
}

struct RemoteHybridClient::Impl {
    fs::path exe_path;
    WorkerConfig cfg;
    const std::atomic<int> &interrupted;
    bool warm_initial = false;
    bool ready = false;
    bool failed = false;
    bool spawn_attempted = false;
    SpawnHandle spawn;
    std::chrono::steady_clock::time_point spawn_deadline{};
    UniqueFd shm_fd;
    fg::byte *shm_base = nullptr;
    ino_t shm_ino = 0;

    Impl(const fs::path &exe, int device, const std::atomic<int> &intr)
        : exe_path(exe), cfg(resolve_config(exe, device)), interrupted(intr) {
        if (cfg.valid) {
            UniqueFd probe(connect_socket(cfg.sock_path));
            if (probe) {
                warm_initial = true;
                ready = true;
            }
        }
    }

    ~Impl() {
        if (shm_base && shm_base != MAP_FAILED) {
            ::munmap(shm_base, kShmTotalBytes);
            shm_base = nullptr;
        }
    }

    bool attach_worker_shm(int fd) {
        struct stat st{};
        if (::fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) != kShmTotalBytes) {
            ::close(fd);
            return false;
        }
        if (shm_base && shm_ino == st.st_ino) {
            ::close(fd);
            return true;
        }
        void *p = ::mmap(nullptr, kShmTotalBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            return false;
        }
        if (shm_base && shm_base != MAP_FAILED) ::munmap(shm_base, kShmTotalBytes);
        shm_fd.reset(fd);
        shm_base = static_cast<fg::byte *>(p);
        shm_ino = st.st_ino;
        return true;
    }

    void start_async() {
        if (ready || failed || spawn_attempted || !cfg.valid) return;
        spawn_attempted = true;
        UniqueFd probe(connect_socket(cfg.sock_path));
        if (probe) {
            ready = true;
            return;
        }
        const uint64_t idle_sec = env_u64_pair("FULGUR_GPU_IDLE_SECONDS", "FULGUR_DAEMON_IDLE_SECONDS",
                                               kDefaultAutoIdleSec);
        const uint64_t trim_sec = env_u64_pair("FULGUR_GPU_TRIM_SECONDS", "FULGUR_DAEMON_TRIM_SECONDS",
                                               kDefaultTrimSec);
        spawn = start_worker_async(exe_path, cfg, idle_sec, trim_sec, false);
        spawn_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
        if (!spawn.started) {
            failed = true;
        } else if (spawn.already_running) {
            ready = true;
        }
    }

    bool poll_ready() {
        if (ready) return true;
        if (failed || !cfg.valid) return false;
        if (!spawn_attempted) {
            // Fast check if an existing session appeared.
            UniqueFd probe(connect_socket(cfg.sock_path));
            if (probe) {
                ready = true;
                return true;
            }
            return false;
        }
        if (spawn.ready_fd) {
            pollfd pfd{spawn.ready_fd.fd, POLLIN | POLLHUP | POLLERR, 0};
            const int pr = ::poll(&pfd, 1, 0);
            if (pr > 0) {
                char ch = 0;
                const ssize_t n = ::read(spawn.ready_fd.fd, &ch, 1);
                spawn.ready_fd.reset();
                spawn.lock_fd.reset();
                if (n == 1 && ch == '1') {
                    ready = true;
                    return true;
                }
                failed = true;
                return false;
            }
            if (std::chrono::steady_clock::now() >= spawn_deadline) {
                spawn.ready_fd.reset();
                spawn.lock_fd.reset();
                failed = true;
            }
            return false;
        }
        if (spawn.contested) {
            UniqueFd probe(connect_socket(cfg.sock_path));
            if (probe) {
                ready = true;
                return true;
            }
            if (std::chrono::steady_clock::now() >= spawn_deadline) failed = true;
            return false;
        }
        return false;
    }

    bool wait_ready() {
        if (!spawn_attempted && !ready) start_async();
        while (!ready && !failed) {
            if (interrupted.load(std::memory_order_relaxed)) {
                failed = true;
                return false;
            }
            if (poll_ready()) return true;
            if (failed) return false;
            if (spawn.ready_fd) {
                pollfd pfd{spawn.ready_fd.fd, POLLIN | POLLHUP | POLLERR, 0};
                ::poll(&pfd, 1, 50);
            } else {
                ::usleep(5000);
            }
        }
        return ready;
    }

    fg_status stream_remainder(fg_preset preset, const fg::byte *first_buf, size_t first_size,
                               fg_read_fn reader, fg_write_fn writer, void *io_user,
                               fg::HybridCpuBatchFn cpu_batch, void *cpu_ctx,
                               uint64_t *gpu_bytes, uint64_t *cpu_fallback_bytes) {
        if (gpu_bytes) *gpu_bytes = 0;
        if (cpu_fallback_bytes) *cpu_fallback_bytes = 0;
        if (!cfg.valid) return FG_UNSUPPORTED;

        UniqueFd sock(connect_socket(cfg.sock_path));
        if (!sock) {
            ready = false;
            return FG_UNSUPPORTED;
        }

        WireRequest wreq{};
        wreq.op = kOpShmEncode;
        wreq.preset = static_cast<uint32_t>(preset);
        wreq.device = cfg.device;
        wreq.input_size = kShmTotalBytes;
        wreq.digest = cfg.digest;
        uint8_t raw_req[kReqWireSize];
        encode_req(wreq, raw_req);
        if (!send_all_with_fds(sock.fd, raw_req, sizeof(raw_req), nullptr, 0)) {
            ready = false;
            return FG_UNSUPPORTED;
        }

        uint8_t raw_resp[kRespWireSize];
        std::vector<int> recv_fds;
        if (!recv_all_with_fds(sock.fd, raw_resp, sizeof(raw_resp), recv_fds, 2000, &interrupted)) {
            close_fds(recv_fds);
            if (interrupted.load(std::memory_order_relaxed)) return FG_IO_ERROR;
            ready = false;
            return FG_UNSUPPORTED;
        }
        WireResponse wresp{};
        if (!decode_resp(raw_resp, wresp) || wresp.code != kRespOk || recv_fds.size() != 1u) {
            close_fds(recv_fds);
            return FG_UNSUPPORTED; // Pre-I/O rejection (e.g. BUSY): safe fallback.
        }
        const int worker_shm_fd = recv_fds[0];
        recv_fds.clear();
        if (!attach_worker_shm(worker_shm_fd)) {
            return FG_UNSUPPORTED;
        }

        struct Pending {
            uint32_t slot = 0;
            uint32_t raw = 0;
            uint32_t seq = 0;
        };
        Pending queue[kShmSlots];
        unsigned q_head = 0, q_count = 0;
        uint32_t next_seq = 0;
        bool eof = (first_size < kShmInBytes);
        uint64_t batches_written = 0;

        auto slot_in = [&](uint32_t s) -> fg::byte * { return shm_base + size_t(s) * kShmSlotStride; };
        auto slot_out = [&](uint32_t s) -> fg::byte * { return shm_base + size_t(s) * kShmSlotStride + kShmInBytes; };

        auto submit_slot = [&](uint32_t slot, uint32_t raw) -> bool {
            const uint32_t seq = next_seq++;
            ShmBatchMsg msg{slot, raw, 0u, seq};
            if (!send_raw(sock.fd, &msg, sizeof(msg))) return false;
            queue[(q_head + q_count) % kShmSlots] = {slot, raw, seq};
            ++q_count;
            return true;
        };

        auto finish_on_cpu = [&]() -> fg_status {
            if (!cpu_batch) return FG_GPU_ERROR;
            // Use private client-only buffers for CPU fallback output (and new
            // reads) so even an unclean worker disconnect can never race with
            // writes to shared-memory output slots.
            std::unique_ptr<fg::byte[]> cpu_out(new (std::nothrow) fg::byte[kShmOutCap]);
            if (!cpu_out) return FG_NO_MEMORY;
            while (q_count > 0) {
                const Pending p = queue[q_head];
                q_head = (q_head + 1u) % kShmSlots;
                --q_count;
                unsigned packed = 0;
                const auto cs = cpu_batch(cpu_ctx, slot_in(p.slot), p.raw,
                                          cpu_out.get(), kShmOutCap, &packed);
                if (cs != FG_OK) return cs;
                const auto ws = writer(io_user, cpu_out.get(), packed);
                if (ws != FG_OK) return ws;
                if (cpu_fallback_bytes) *cpu_fallback_bytes += p.raw;
            }
            if (!eof) {
                std::unique_ptr<fg::byte[]> cpu_in(new (std::nothrow) fg::byte[kShmInBytes]);
                if (!cpu_in) return FG_NO_MEMORY;
                while (!eof) {
                    size_t got = 0;
                    const auto rs = fill_from_reader(reader, io_user, cpu_in.get(), kShmInBytes, got);
                    if (rs != FG_OK) return rs;
                    if (got < kShmInBytes) eof = true;
                    if (got == 0) break;
                    unsigned packed = 0;
                    const auto cs = cpu_batch(cpu_ctx, cpu_in.get(), unsigned(got),
                                              cpu_out.get(), kShmOutCap, &packed);
                    if (cs != FG_OK) return cs;
                    const auto ws = writer(io_user, cpu_out.get(), packed);
                    if (ws != FG_OK) return ws;
                    if (cpu_fallback_bytes) *cpu_fallback_bytes += got;
                }
            }
            return FG_OK;
        };

        // Seed Slot 0 with first_buf.
        uint32_t next_slot = 0u;
        if (first_size > 0) {
            std::memcpy(slot_in(0), first_buf, first_size);
            if (!submit_slot(0, static_cast<uint32_t>(first_size))) {
                ready = false;
                return batches_written == 0 ? FG_UNSUPPORTED : finish_on_cpu();
            }
            next_slot = 1u;
        }

        while (q_count > 0 || !eof) {
            // Keep up to 3 slots filled so both GPU lanes stay 100% saturated
            // while foreground overlaps disk reads and output writes + XXH3.
            while (!eof && q_count < kShmSlots) {
                // Before reading a 3rd slot, check if the oldest completed slot is ready
                // to be written immediately without blocking!
                if (q_count >= 2u) {
                    pollfd pfd{sock.fd, POLLIN, 0};
                    if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) break;
                }
                size_t got = 0;
                const auto rs = fill_from_reader(reader, io_user, slot_in(next_slot), kShmInBytes, got);
                if (rs != FG_OK) return rs;
                if (got < kShmInBytes) eof = true;
                if (got > 0) {
                    if (!submit_slot(next_slot, static_cast<uint32_t>(got))) {
                        ready = false;
                        queue[(q_head + q_count) % kShmSlots] = {next_slot, static_cast<uint32_t>(got), next_seq++};
                        ++q_count;
                        return finish_on_cpu();
                    }
                    next_slot = (next_slot + 1u) % kShmSlots;
                }
            }
            if (q_count == 0) break;

            const Pending oldest = queue[q_head];
            ShmBatchMsg reply{};
            if (!recv_raw(sock.fd, &reply, sizeof(reply), &interrupted)) {
                if (interrupted.load(std::memory_order_relaxed)) return FG_IO_ERROR;
                ready = false;
                return (batches_written == 0 && !cpu_batch) ? FG_UNSUPPORTED : finish_on_cpu();
            }
            if (reply.slot != oldest.slot || reply.seq != oldest.seq ||
                reply.status != FG_OK || reply.bytes > kShmOutCap) {
                ready = false;
                return (batches_written == 0 && !cpu_batch) ? FG_UNSUPPORTED : finish_on_cpu();
            }
            q_head = (q_head + 1u) % kShmSlots;
            --q_count;
            const auto ws = writer(io_user, slot_out(oldest.slot), reply.bytes);
            if (ws != FG_OK) return ws;
            ++batches_written;
            if (gpu_bytes) *gpu_bytes += oldest.raw;
        }

        ShmBatchMsg fin{0u, 0u, 0u, next_seq++};
        if (send_raw(sock.fd, &fin, sizeof(fin))) {
            ShmBatchMsg ack{};
            (void)recv_raw(sock.fd, &ack, sizeof(ack), nullptr, nullptr, 500);
        }
        return FG_OK;
    }
};

RemoteHybridClient::RemoteHybridClient(const fs::path &exe_path, int device,
                                       const std::atomic<int> &interrupted)
    : impl_(std::make_unique<Impl>(exe_path, device, interrupted)) {}

RemoteHybridClient::~RemoteHybridClient() = default;

bool RemoteHybridClient::valid() const noexcept { return impl_ && impl_->cfg.valid; }
bool RemoteHybridClient::warm_at_start() const noexcept { return impl_ && impl_->warm_initial; }

fg::HybridRemoteProvider RemoteHybridClient::provider() noexcept {
    fg::HybridRemoteProvider p{};
    p.user = impl_.get();
    p.start_async = [](void *u) { static_cast<Impl *>(u)->start_async(); };
    p.is_ready = [](void *u) { return static_cast<Impl *>(u)->poll_ready(); };
    p.has_failed = [](void *u) { return static_cast<Impl *>(u)->failed; };
    p.wait_ready = [](void *u) { return static_cast<Impl *>(u)->wait_ready(); };
    p.stream_remainder = [](void *u, fg_preset preset, const unsigned char *first_buf,
                            size_t first_size, fg_read_fn reader, fg_write_fn writer,
                            void *io_user, fg::HybridCpuBatchFn cpu_batch, void *cpu_ctx,
                            uint64_t *gpu_bytes, uint64_t *cpu_fallback_bytes) {
        return static_cast<Impl *>(u)->stream_remainder(
            preset, first_buf, first_size, reader, writer, io_user,
            cpu_batch, cpu_ctx, gpu_bytes, cpu_fallback_bytes);
    };
    return p;
}

int run_daemon_command(const fs::path &exe_path, const std::vector<std::string> &args, bool gpu_noun) {
    const char *prog = gpu_noun ? "fulgur gpu" : "fulgur daemon";
    if (args.size() < 3 || args[2] == "-h" || args[2] == "--help") {
        if (gpu_noun) {
            std::puts("Usage: fulgur gpu <status|stop|warm> [options]\n\n"
                      "Inspect or control Fulgur's automatic per-user GPU session.\n"
                      "Fulgur manages this session transparently on demand, trims idle\n"
                      "workspaces after 5 s, and exits automatically after 60 s idle.\n\n"
                      "Commands:\n"
                      "  status               Show active GPU session state, device, and timeouts\n"
                      "  stop                 Stop the active GPU session and release VRAM\n"
                      "  warm                 Pre-initialize the GPU session for immediate reuse\n\n"
                      "Options:\n"
                      "  --device INDEX       CUDA device ordinal (default 0)\n"
                      "  --idle SECONDS       Idle exit timeout for warm (default 300; 0 disables)\n"
                      "  --trim SECONDS       Idle workspace trim delay for warm (default 5)\n"
                      "  --json               Emit machine-readable status\n"
                      "  -h, --help           Show this help");
        } else {
            std::puts("Usage: fulgur daemon <start|status|stop> [options]\n\n"
                      "Alias for 'fulgur gpu <warm|status|stop>'. Manage the per-user\n"
                      "CUDA session (managed automatically by default).\n\n"
                      "Commands:\n"
                      "  start                Start/warm the per-user CUDA session\n"
                      "  status               Show session state, device, and idle timeouts\n"
                      "  stop                 Stop the running CUDA session\n\n"
                      "Options:\n"
                      "  --device INDEX       CUDA device ordinal (default 0)\n"
                      "  --idle SECONDS       Idle exit timeout for start (default 300; 0 disables)\n"
                      "  --trim SECONDS       Idle workspace trim delay for start (default 5)\n"
                      "  --json               Emit machine-readable status\n"
                      "  -h, --help           Show this help");
        }
        return 0;
    }
    const std::string &cmd = args[2];
    const bool is_start = (cmd == "start" || cmd == "warm");
    const bool is_status = (cmd == "status");
    const bool is_stop = (cmd == "stop");
    if (!is_start && !is_status && !is_stop) {
        std::fprintf(stderr, "%s: unknown command '%s' (expected %s)\n",
                     prog, cmd.c_str(), gpu_noun ? "status, stop, or warm" : "start, status, or stop");
        return 2;
    }
    int device = 0;
    uint64_t idle_sec = env_u64_pair("FULGUR_GPU_IDLE_SECONDS", "FULGUR_DAEMON_IDLE_SECONDS",
                                     kDefaultManualIdleSec);
    uint64_t trim_sec = env_u64_pair("FULGUR_GPU_TRIM_SECONDS", "FULGUR_DAEMON_TRIM_SECONDS",
                                     kDefaultTrimSec);
    bool json = false;
    bool set_idle = false, set_trim = false;
    for (size_t i = 3; i < args.size(); ++i) {
        const std::string_view a = args[i];
        auto read_val = [&](std::string_view &val) {
            const auto eq = a.find('=');
            if (eq != std::string_view::npos) { val = a.substr(eq + 1); return !val.empty(); }
            if (i + 1 < args.size()) { val = args[++i]; return !val.empty(); }
            return false;
        };
        std::string_view val;
        if (a == "--json") json = true;
        else if (a == "--device" || a.rfind("--device=", 0) == 0) {
            if (!read_val(val) || std::from_chars(val.data(), val.data() + val.size(), device).ec != std::errc() || device < 0) {
                std::fprintf(stderr, "%s: invalid --device index\n", prog);
                return 2;
            }
        } else if (a == "--idle" || a.rfind("--idle=", 0) == 0) {
            if (!read_val(val) || std::from_chars(val.data(), val.data() + val.size(), idle_sec).ec != std::errc()) {
                std::fprintf(stderr, "%s: invalid --idle seconds\n", prog);
                return 2;
            }
            set_idle = true;
        } else if (a == "--trim" || a.rfind("--trim=", 0) == 0) {
            if (!read_val(val) || std::from_chars(val.data(), val.data() + val.size(), trim_sec).ec != std::errc()) {
                std::fprintf(stderr, "%s: invalid --trim seconds\n", prog);
                return 2;
            }
            set_trim = true;
        } else {
            std::fprintf(stderr, "%s: unknown option: %s\n", prog, args[i].c_str());
            return 2;
        }
    }
    if (!is_start && (set_idle || set_trim)) {
        std::fprintf(stderr, "%s %s: --idle and --trim apply only to %s\n",
                     prog, cmd.c_str(), gpu_noun ? "warm" : "start");
        return 2;
    }

    const auto cfg = resolve_config(exe_path, device);
    if (!cfg.valid) {
        std::fprintf(stderr, "%s: no private runtime directory available\n", prog);
        return 1;
    }

    if (is_start) {
        StatusInfo st{};
        if (!query_status(cfg, st)) {
            if (!spawn_worker(exe_path, cfg, idle_sec, trim_sec) || !query_status(cfg, st)) {
                std::fprintf(stderr, "%s: failed to initialize CUDA session\n", prog);
                return 1;
            }
        }
        if (json) {
            const std::string esc_name = fg_cli::json_escape(st.device_name);
            std::printf("{\"running\":true,\"pid\":%u,\"device\":%d,\"device_name\":\"%s\","
                        "\"idle_limit_sec\":%llu,\"trim_sec\":%llu}\n",
                        st.pid, st.device_ordinal, esc_name.c_str(),
                        static_cast<unsigned long long>(st.idle_limit_sec),
                        static_cast<unsigned long long>(st.trim_sec));
        } else {
            std::printf("Fulgur GPU session ready (pid %u, %s, trim %llus, idle exit %llus)\n",
                        st.pid, st.device_name.c_str(),
                        static_cast<unsigned long long>(st.trim_sec),
                        static_cast<unsigned long long>(st.idle_limit_sec));
        }
        return 0;
    }
    if (is_status) {
        StatusInfo st{};
        const bool ok = query_status(cfg, st);
        if (json) {
            if (!ok) {
                std::printf("{\"running\":false,\"device\":%d}\n", cfg.device);
                return 1;
            }
            const std::string esc_name = fg_cli::json_escape(st.device_name);
            std::printf("{\"running\":true,\"pid\":%u,\"device\":%d,\"device_name\":\"%s\","
                        "\"state\":\"%s\",\"trimmed\":%s,\"context_ready\":%s,"
                        "\"jobs_completed\":%llu,\"idle_elapsed_sec\":%llu,"
                        "\"trim_sec\":%llu,\"idle_limit_sec\":%llu}\n",
                        st.pid, st.device_ordinal, esc_name.c_str(),
                        st.busy ? "busy" : "idle",
                        st.trimmed ? "true" : "false",
                        st.context_ready ? "true" : "false",
                        static_cast<unsigned long long>(st.jobs_completed),
                        static_cast<unsigned long long>(st.idle_elapsed_sec),
                        static_cast<unsigned long long>(st.trim_sec),
                        static_cast<unsigned long long>(st.idle_limit_sec));
            return 0;
        }
        if (!ok) {
            std::puts("Fulgur GPU session: not running");
            return 1;
        }
        std::printf("Fulgur GPU session\n"
                    "  PID            %u\n"
                    "  Device         %s (ordinal %d)\n"
                    "  State          %s%s\n"
                    "  CUDA context   %s\n"
                    "  Jobs completed %llu\n"
                    "  Idle elapsed   %llu s (trim %llu s, exit %llu s)\n",
                    st.pid, st.device_name.c_str(), st.device_ordinal,
                    st.busy ? "busy" : "idle", st.trimmed ? " (trimmed)" : "",
                    st.context_ready ? "initialized" : "not initialized",
                    static_cast<unsigned long long>(st.jobs_completed),
                    static_cast<unsigned long long>(st.idle_elapsed_sec),
                    static_cast<unsigned long long>(st.trim_sec),
                    static_cast<unsigned long long>(st.idle_limit_sec));
        return 0;
    }
    if (send_stop(cfg)) {
        if (!json) std::puts("Fulgur GPU session stopped");
        else std::puts("{\"stopped\":true}");
    } else {
        if (!json) std::puts("Fulgur GPU session was not running");
        else std::puts("{\"stopped\":false}");
    }
    return 0;
}

int run_worker_main(const std::vector<std::string> &args) {
    // Expected: fulgur --internal-gpu-worker <sock_path> <device> <idle_sec> <trim_sec> <digest_hex> [--ready-fd <fd>]
    if (args.size() != 7 && args.size() != 9) return 2;
    const std::string &sock_path = args[2];
    int device = 0;
    uint64_t idle_sec = kDefaultAutoIdleSec;
    uint64_t trim_sec = kDefaultTrimSec;
    std::array<uint8_t, 16> expected_digest{};
    int ready_fd = -1;
    if (std::from_chars(args[3].data(), args[3].data() + args[3].size(), device).ec != std::errc() ||
        std::from_chars(args[4].data(), args[4].data() + args[4].size(), idle_sec).ec != std::errc() ||
        std::from_chars(args[5].data(), args[5].data() + args[5].size(), trim_sec).ec != std::errc() ||
        !parse_hex32(args[6], expected_digest) ||
        sock_path.size() >= sizeof(sockaddr_un::sun_path)) {
        return 2;
    }
    if (args.size() == 9) {
        if (args[7] != "--ready-fd" ||
            std::from_chars(args[8].data(), args[8].data() + args[8].size(), ready_fd).ec != std::errc() ||
            ready_fd < 0)
            return 2;
    }

    auto signal_ready = [&](char ch) {
        if (ready_fd >= 0) {
            (void)::write(ready_fd, &ch, 1);
            ::close(ready_fd);
            ready_fd = -1;
        }
    };

    std::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = on_worker_signal;
    sigemptyset(&sa.sa_mask);
    ::sigaction(SIGTERM, &sa, nullptr);
    ::sigaction(SIGINT, &sa, nullptr);

    WorkerRuntime rt;
    if (!rt.init_cuda(device)) {
        signal_ready('0');
        return 1;
    }

    UniqueFd listen_fd(::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
    if (!listen_fd) {
        signal_ready('0');
        return 1;
    }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    ::unlink(sock_path.c_str());
    const mode_t old_umask = ::umask(0177);
    const int bound = ::bind(listen_fd.fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr));
    ::umask(old_umask);
    if (bound != 0) {
        signal_ready('0');
        return 1;
    }
    ::chmod(sock_path.c_str(), 0600);
    if (::listen(listen_fd.fd, 16) != 0) {
        ::unlink(sock_path.c_str());
        signal_ready('0');
        return 1;
    }
    signal_ready('1');

    struct stat bound_st{};
    const bool have_bound_st = (::lstat(sock_path.c_str(), &bound_st) == 0);
    auto cleanup_socket = [&]() {
        if (!have_bound_st) return;
        struct stat cur{};
        if (::lstat(sock_path.c_str(), &cur) == 0 &&
            cur.st_dev == bound_st.st_dev && cur.st_ino == bound_st.st_ino) {
            ::unlink(sock_path.c_str());
        }
    };

    auto last_active = std::chrono::steady_clock::now();
    uint64_t jobs_completed = 0;
    bool stop_requested = false;
    UniqueFd stop_reply_fd;

    std::atomic<bool> job_running{false};
    std::atomic<bool> job_cancel{false};
    std::atomic<bool> job_done{false};
    bool job_is_shm = false;
    int active_client_fd = -1;
    std::thread job_thread;

    auto join_finished_job = [&]() {
        if (job_thread.joinable()) {
            job_thread.join();
            job_running.store(false, std::memory_order_relaxed);
            job_done.store(false, std::memory_order_relaxed);
            job_is_shm = false;
            if (active_client_fd >= 0) {
                ::close(active_client_fd);
                active_client_fd = -1;
            }
            last_active = std::chrono::steady_clock::now();
            ++jobs_completed;
            if (rt.fatal_gpu_error) stop_requested = true;
        }
    };

    while (!stop_requested && !g_worker_signal.load(std::memory_order_relaxed)) {
        if (job_done.load(std::memory_order_acquire)) join_finished_job();

        pollfd pfds[2]{};
        nfds_t nfds = 1;
        pfds[0] = {listen_fd.fd, POLLIN, 0};
        // Only monitor client disconnect for FD jobs; SHM jobs actively read from active_client_fd.
        if (job_running.load(std::memory_order_relaxed) && !job_is_shm && active_client_fd >= 0) {
            pfds[1] = {active_client_fd, POLLIN | POLLHUP | POLLERR, 0};
            nfds = 2;
        }
        const int pr = ::poll(pfds, nfds, 250);
        if (pr < 0 && errno != EINTR) break;

        if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            char drain[16];
            const ssize_t r = ::recv(active_client_fd, drain, sizeof(drain), MSG_DONTWAIT);
            if (r >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                job_cancel.store(true, std::memory_order_relaxed);
            }
        }

        if (job_done.load(std::memory_order_acquire)) join_finished_job();

        if (pr > 0 && (pfds[0].revents & POLLIN)) {
            while (true) {
                UniqueFd cfd(::accept4(listen_fd.fd, nullptr, nullptr, SOCK_CLOEXEC));
                if (!cfd) break;
                if (!verify_peer_uid(cfd.fd)) continue;

                uint8_t raw_req[kReqWireSize];
                std::vector<int> fds;
                if (!recv_all_with_fds(cfd.fd, raw_req, sizeof(raw_req), fds, 1000)) {
                    close_fds(fds);
                    continue;
                }
                WireRequest req{};
                if (!decode_req(raw_req, req) || req.digest != expected_digest) {
                    close_fds(fds);
                    WireResponse rej{};
                    rej.code = kRespRejected;
                    uint8_t raw_resp[kRespWireSize];
                    encode_resp(rej, raw_resp);
                    send_all_with_fds(cfd.fd, raw_resp, sizeof(raw_resp), nullptr, 0);
                    continue;
                }

                if (req.op == kOpStatus) {
                    close_fds(fds);
                    const bool busy = job_running.load(std::memory_order_relaxed);
                    const uint64_t elapsed = busy ? 0u : static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now() - last_active).count());
                    const std::string payload =
                        std::to_string(elapsed) + "\n" +
                        std::to_string(trim_sec) + "\n" +
                        std::to_string(idle_sec) + "\n" +
                        rt.device_name;
                    WireResponse resp{};
                    resp.code = kRespOk;
                    resp.fg_st = static_cast<uint32_t>(::getpid());
                    resp.io_flags = (busy ? 1u : 0u) |
                                    (rt.trimmed.load(std::memory_order_acquire) ? 2u : 0u) |
                                    (rt.context_ready ? 4u : 0u);
                    resp.input_bytes = jobs_completed;
                    resp.payload_len = static_cast<uint32_t>(std::min(payload.size(), kMaxStatusPayload));
                    uint8_t raw_resp[kRespWireSize];
                    encode_resp(resp, raw_resp);
                    send_all_with_fds(cfd.fd, raw_resp, sizeof(raw_resp), nullptr, 0);
                    if (resp.payload_len)
                        send_all_with_fds(cfd.fd, payload.data(), resp.payload_len, nullptr, 0);
                    continue;
                }

                if (req.op == kOpStop) {
                    close_fds(fds);
                    stop_requested = true;
                    job_cancel.store(true, std::memory_order_relaxed);
                    stop_reply_fd = std::move(cfd);
                    break;
                }

                const size_t expected_fds = (req.op == kOpShmEncode) ? 0u : ((req.op == kOpTest) ? 1u : 2u);
                if ((req.op != kOpEncode && req.op != kOpDecode && req.op != kOpTest &&
                     req.op != kOpShmEncode) ||
                    fds.size() != expected_fds) {
                    close_fds(fds);
                    WireResponse rej{};
                    rej.code = kRespRejected;
                    uint8_t raw_resp[kRespWireSize];
                    encode_resp(rej, raw_resp);
                    send_all_with_fds(cfd.fd, raw_resp, sizeof(raw_resp), nullptr, 0);
                    continue;
                }

                if (job_done.load(std::memory_order_acquire)) join_finished_job();

                if (job_running.load(std::memory_order_relaxed)) {
                    close_fds(fds);
                    WireResponse busy_resp{};
                    busy_resp.code = kRespBusy;
                    uint8_t raw_resp[kRespWireSize];
                    encode_resp(busy_resp, raw_resp);
                    send_all_with_fds(cfd.fd, raw_resp, sizeof(raw_resp), nullptr, 0);
                    continue;
                }

                const int fd0 = expected_fds >= 1u ? fds[0] : -1;
                const int fd1 = expected_fds == 2u ? fds[1] : -1;
                active_client_fd = cfd.release();
                job_cancel.store(false, std::memory_order_relaxed);
                job_done.store(false, std::memory_order_relaxed);
                job_is_shm = (req.op == kOpShmEncode);
                job_running.store(true, std::memory_order_relaxed);
                try {
                    if (req.op == kOpShmEncode) {
                        job_thread = std::thread([&rt, req, active_client_fd,
                                                  &job_cancel, &job_done]() {
                            rt.execute_shm_encode(active_client_fd, req, job_cancel);
                            job_done.store(true, std::memory_order_release);
                        });
                    } else {
                        job_thread = std::thread([&rt, req, fd0, fd1, active_client_fd,
                                                  &job_cancel, &job_done]() {
                            const WireResponse resp = rt.execute(req, fd0, fd1, job_cancel);
                            if (fd0 >= 0) ::close(fd0);
                            if (fd1 >= 0) ::close(fd1);
                            uint8_t raw_resp[kRespWireSize];
                            encode_resp(resp, raw_resp);
                            send_all_with_fds(active_client_fd, raw_resp, sizeof(raw_resp), nullptr, 0);
                            job_done.store(true, std::memory_order_release);
                        });
                    }
                } catch (...) {
                    job_running.store(false, std::memory_order_relaxed);
                    job_is_shm = false;
                    if (fd0 >= 0) ::close(fd0);
                    if (fd1 >= 0) ::close(fd1);
                    WireResponse err_resp{};
                    err_resp.code = kRespRejected;
                    uint8_t raw_resp[kRespWireSize];
                    encode_resp(err_resp, raw_resp);
                    send_all_with_fds(active_client_fd, raw_resp, sizeof(raw_resp), nullptr, 0);
                    ::close(active_client_fd);
                    active_client_fd = -1;
                }
            }
        }

        if (!job_running.load(std::memory_order_relaxed)) {
            const uint64_t idle_elapsed = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - last_active).count());
            if (trim_sec > 0 && !rt.trimmed.load(std::memory_order_acquire) &&
                idle_elapsed >= trim_sec) {
                rt.trim();
                if (rt.fatal_gpu_error) break;
            }
            if (idle_sec > 0 && idle_elapsed >= idle_sec) {
                break;
            }
        }
    }

    job_cancel.store(true, std::memory_order_relaxed);
    if (job_thread.joinable()) join_finished_job();
    listen_fd.reset();
    cleanup_socket();
    rt.shutdown();
    if (stop_reply_fd) {
        WireResponse resp{};
        resp.code = kRespOk;
        uint8_t raw_resp[kRespWireSize];
        encode_resp(resp, raw_resp);
        send_all_with_fds(stop_reply_fd.fd, raw_resp, sizeof(raw_resp), nullptr, 0);
        stop_reply_fd.reset();
    }
    return 0;
}

} // namespace fg_worker

#else

#include <cstdio>

namespace fg_worker {
bool is_running(const std::filesystem::path &, int) { return false; }
JobResult run_job(const std::filesystem::path &, DaemonPolicy, const JobRequest &,
                  const std::atomic<int> &, bool) { return {}; }
#if defined(FG_CUDA)
struct RemoteHybridClient::Impl {};
RemoteHybridClient::RemoteHybridClient(const std::filesystem::path &, int, const std::atomic<int> &) {}
RemoteHybridClient::~RemoteHybridClient() = default;
bool RemoteHybridClient::valid() const noexcept { return false; }
bool RemoteHybridClient::warm_at_start() const noexcept { return false; }
fg::HybridRemoteProvider RemoteHybridClient::provider() noexcept { return {}; }
#endif
int run_daemon_command(const std::filesystem::path &, const std::vector<std::string> &, bool gpu_noun) {
    std::fprintf(stderr, "%s: persistent GPU sessions are only supported on Linux CUDA builds\n",
                 gpu_noun ? "fulgur gpu" : "fulgur daemon");
    return 1;
}
int run_worker_main(const std::vector<std::string> &) { return 1; }
} // namespace fg_worker

#endif
