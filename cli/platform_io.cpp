#include "platform_io.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#if __has_include(<linux/fs.h>)
#include <linux/fs.h>
#endif
#include <sys/syscall.h>
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1 << 0)
#endif
#endif
#endif

namespace fs = std::filesystem;

namespace fg_cli {

std::error_code stdio_error() {
    return errno ? std::error_code(errno, std::generic_category())
                 : std::make_error_code(std::errc::io_error);
}

FILE *open_input(const fs::path &path) {
#ifdef _WIN32
    return _wfopen(path.c_str(), L"rb");
#else
    return std::fopen(path.c_str(), "rb");
#endif
}

FILE *open_new_output(const fs::path &path) {
#ifdef _WIN32
    const HANDLE handle = CreateFileW(path.c_str(), GENERIC_WRITE,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        const DWORD err = GetLastError();
        errno = (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS) ? EEXIST
              : (err == ERROR_ACCESS_DENIED) ? EACCES
              : (err == ERROR_PATH_NOT_FOUND || err == ERROR_FILE_NOT_FOUND) ? ENOENT
              : EIO;
        return nullptr;
    }
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(handle), _O_WRONLY | _O_BINARY);
    if (fd < 0) {
        CloseHandle(handle);
        DeleteFileW(path.c_str());
        return nullptr;
    }
    FILE *stream = _fdopen(fd, "wb");
    if (!stream) {
        const int err = errno;
        _close(fd);
        DeleteFileW(path.c_str());
        errno = err;
    }
    return stream;
#else
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (fd < 0) return nullptr;
    FILE *stream = ::fdopen(fd, "wb");
    if (!stream) {
        const int error = errno;
        ::close(fd);
        ::unlink(path.c_str());
        errno = error;
    }
    return stream;
#endif
}

#ifdef _WIN32
namespace {
HANDLE open_attributes(const fs::path &path) {
    return CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                       FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                       nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
}

bool extended_identity(HANDLE handle, FileIdentity &identity) {
    FILE_ID_INFO info{};
    const FILE_ID_128 empty_id{};
    if (!GetFileInformationByHandleEx(handle, FileIdInfo, &info, sizeof(info)) ||
        std::memcmp(info.FileId.Identifier, empty_id.Identifier, sizeof(info.FileId.Identifier)) == 0)
        return false;
    identity.volume = info.VolumeSerialNumber;
    std::memcpy(identity.index.data(), info.FileId.Identifier, identity.index.size());
    identity.extended = true;
    return true;
}

bool legacy_identity(HANDLE handle, FileIdentity &identity) {
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(handle, &info) || (!info.nFileIndexHigh && !info.nFileIndexLow))
        return false;
    identity = {};
    identity.volume = info.dwVolumeSerialNumber;
    std::memcpy(identity.index.data(), &info.nFileIndexHigh, sizeof(info.nFileIndexHigh));
    std::memcpy(identity.index.data() + sizeof(info.nFileIndexHigh), &info.nFileIndexLow,
                sizeof(info.nFileIndexLow));
    return true;
}

FILETIME to_filetime(const LARGE_INTEGER &li) {
    FILETIME ft{};
    ft.dwLowDateTime = li.LowPart;
    ft.dwHighDateTime = static_cast<DWORD>(li.HighPart);
    return ft;
}
} // namespace

std::optional<FileIdentity> file_identity(const fs::path &path) {
    const HANDLE handle = open_attributes(path);
    if (handle == INVALID_HANDLE_VALUE) return std::nullopt;
    FileIdentity result;
    const bool found = extended_identity(handle, result) || legacy_identity(handle, result);
    CloseHandle(handle);
    if (found) return result;
    return std::nullopt;
}

std::optional<FileIdentity> file_identity_fd(FILE *stream) {
    if (!stream) return std::nullopt;
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stream)));
    if (handle == INVALID_HANDLE_VALUE) return std::nullopt;
    FileIdentity result;
    if (extended_identity(handle, result) || legacy_identity(handle, result)) return result;
    return std::nullopt;
}

std::optional<FileIdentity> file_identity_nofollow(const fs::path &path) {
    const HANDLE handle = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, OPEN_EXISTING,
                                      FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                                      nullptr);
    if (handle == INVALID_HANDLE_VALUE) return std::nullopt;
    FILE_BASIC_INFO basic{};
    FileIdentity result;
    const bool ok = GetFileInformationByHandleEx(handle, FileBasicInfo, &basic, sizeof(basic)) &&
                    !(basic.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) &&
                    (extended_identity(handle, result) || legacy_identity(handle, result));
    CloseHandle(handle);
    if (ok) return result;
    return std::nullopt;
}
#else
std::optional<FileIdentity> file_identity(const fs::path &path) {
    struct stat info;
    if (::stat(path.c_str(), &info) == 0)
        return FileIdentity{info.st_dev, info.st_ino};
    return std::nullopt;
}

std::optional<FileIdentity> file_identity_fd(FILE *stream) {
    if (!stream) return std::nullopt;
    struct stat info;
    if (::fstat(fileno(stream), &info) == 0)
        return FileIdentity{info.st_dev, info.st_ino};
    return std::nullopt;
}

std::optional<FileIdentity> file_identity_nofollow(const fs::path &path) {
    struct stat info;
    if (::lstat(path.c_str(), &info) == 0 && !S_ISLNK(info.st_mode))
        return FileIdentity{info.st_dev, info.st_ino};
    return std::nullopt;
}
#endif

bool input_matches_file(FILE *stream, const fs::path &path) {
#ifdef _WIN32
    const auto input = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stream)));
    if (GetFileType(input) != FILE_TYPE_DISK) return false;
    const HANDLE target = open_attributes(path);
    if (target == INVALID_HANDLE_VALUE) return false;
    FileIdentity a, b;
    const bool equal = extended_identity(input, a) && extended_identity(target, b)
                           ? a == b
                           : legacy_identity(input, a) && legacy_identity(target, b) && a == b;
    CloseHandle(target);
    return equal;
#else
    struct stat input;
    return ::fstat(fileno(stream), &input) == 0 && S_ISREG(input.st_mode) &&
           file_identity(path) == FileIdentity{input.st_dev, input.st_ino};
#endif
}

OpenFile open_decode_input(const fs::path &path) {
    OpenFile input(open_input(path));
    // Coalesce short record reads before any prefix probing. Keep default
    // buffering for pipes, small files and allocation failures.
    SourceFileInfo info;
#ifdef _WIN32
    const auto handle = input ? reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(input.get())))
                              : INVALID_HANDLE_VALUE;
    if (handle != INVALID_HANDLE_VALUE && GetFileType(handle) == FILE_TYPE_DISK &&
        !info.query(handle) && info.regular() && info.size() >= (2u << 20)) {
#else
    if (input && !info.query(fileno(input.get())) && info.regular() && info.size() >= (2u << 20)) {
#endif
        constexpr size_t size = 128u << 10;
        auto &buffer = input.get_deleter().buffer;
        buffer.reset(new (std::nothrow) char[size]);
        if (buffer) std::setvbuf(input.get(), buffer.get(), _IOFBF, size);
    }
    return input;
}

Staging::~Staging() {
    if (!owned) return;
    std::error_code ignored;
    if (!directory) {
        fs::remove(path, ignored);
        return;
    }
    try {
        fs::remove_all(path, ignored);
    } catch (...) {
        // Directory traversal can throw even during cleanup of another error.
    }
}

FILE *create_staged_output(const fs::path &target, fs::path &temp) {
    static std::atomic<unsigned long long> next{0};
#ifdef _WIN32
    const auto pid = GetCurrentProcessId();
#else
    const auto pid = getpid();
#endif
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto parent = target.parent_path();
    const auto prefix = ".fulgur-" + std::to_string(pid) + "-" + std::to_string(stamp) + "-";
    for (unsigned attempt = 0; attempt < 16; ++attempt) {
        const auto sequence = next.fetch_add(1, std::memory_order_relaxed);
        temp = parent / (prefix + std::to_string(sequence) + ".tmp");
        if (auto *file = open_new_output(temp)) return file;
        if (errno != EEXIST) break;
    }
    return nullptr;
}

fs::path executable_path() {
#ifdef _WIN32
    std::wstring path(32768, 0);
    const auto n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
    if (!n || n >= path.size()) return {};
    path.resize(n);
    return path;
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> path(size);
    if (_NSGetExecutablePath(path.data(), &size)) return {};
    return path.data();
#elif defined(__linux__)
    return "/proc/self/exe";
#else
    return {};
#endif
}

std::error_code apply_source_metadata(FILE *output, const SourceFileInfo &source) {
    if (!output) return {};
    if (std::fflush(output) != 0) return stdio_error();
#ifdef _WIN32
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(output)));
    if (handle == INVALID_HANDLE_VALUE) return {};
    const FILETIME ctime = to_filetime(source.basic.CreationTime);
    const FILETIME atime = to_filetime(source.basic.LastAccessTime);
    const FILETIME mtime = to_filetime(source.basic.LastWriteTime);
    SetFileTime(handle, &ctime, &atime, &mtime);
#else
    const int fd = fileno(output);
    if (fd < 0) return {};
    (void)::fchmod(fd, static_cast<mode_t>(source.basic.st_mode & 0777));
    const struct timespec times[2] = {source.atime(), source.mtime()};
    (void)::futimens(fd, times);
#endif
    return {};
}

std::error_code apply_staged_path_metadata(const fs::path &staged, const SourceFileInfo &source,
                                           bool sync_after,
                                           const std::optional<FileIdentity> &expected_id) {
#ifdef _WIN32
    const DWORD access = FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES |
                         (sync_after ? FILE_WRITE_DATA : 0u);
    const HANDLE handle = CreateFileW(staged.c_str(), access,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, OPEN_EXISTING,
                                      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
                                      nullptr);
    if (handle == INVALID_HANDLE_VALUE) return {int(GetLastError()), std::system_category()};
    FILE_BASIC_INFO basic{};
    if (!GetFileInformationByHandleEx(handle, FileBasicInfo, &basic, sizeof(basic)) ||
        (basic.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
        CloseHandle(handle);
        return std::make_error_code(std::errc::io_error);
    }
    if (expected_id) {
        FileIdentity actual;
        if (!(extended_identity(handle, actual) || legacy_identity(handle, actual)) ||
            !(actual == *expected_id)) {
            CloseHandle(handle);
            return std::make_error_code(std::errc::io_error);
        }
    }
    const FILETIME ctime = to_filetime(source.basic.CreationTime);
    const FILETIME atime = to_filetime(source.basic.LastAccessTime);
    const FILETIME mtime = to_filetime(source.basic.LastWriteTime);
    std::error_code ec;
    if (!SetFileTime(handle, &ctime, &atime, &mtime))
        ec = {int(GetLastError()), std::system_category()};
    if (!ec && sync_after && !FlushFileBuffers(handle))
        ec = {int(GetLastError()), std::system_category()};
    if (!CloseHandle(handle) && !ec) ec = {int(GetLastError()), std::system_category()};
    return ec;
#else
    int flags = O_RDONLY | O_CLOEXEC;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    const int fd = ::open(staged.c_str(), flags);
    if (fd < 0) return {errno, std::generic_category()};
    struct stat st{};
    if (expected_id && (::fstat(fd, &st) != 0 ||
                        FileIdentity{st.st_dev, st.st_ino} != *expected_id)) {
        ::close(fd);
        return std::make_error_code(std::errc::io_error);
    }
    const mode_t mode = static_cast<mode_t>(source.basic.st_mode & 0777);
    if (::fchmod(fd, mode) != 0 && sync_after) {
        const std::error_code ec(errno, std::generic_category());
        ::close(fd);
        return ec;
    }
    const struct timespec times[2] = {source.atime(), source.mtime()};
    if (::futimens(fd, times) != 0 && sync_after) {
        const std::error_code ec(errno, std::generic_category());
        ::close(fd);
        return ec;
    }
    std::error_code sync_ec;
    if (sync_after && ::fsync(fd) != 0) sync_ec = {errno, std::generic_category()};
    if (::close(fd) != 0 && !sync_ec) sync_ec = {errno, std::generic_category()};
    return sync_ec;
#endif
}

std::error_code sync_staged_output(FILE *output) {
    if (std::fflush(output)) return stdio_error();
#ifdef _WIN32
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(output)));
    if (!FlushFileBuffers(handle)) return {int(GetLastError()), std::system_category()};
#else
    if (::fsync(fileno(output)) != 0) return stdio_error();
#endif
    return {};
}

#ifndef _WIN32
std::error_code sync_output_directory(const fs::path &target) {
    const auto parent = target.parent_path();
    const int fd = ::open(parent.empty() ? "." : parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return stdio_error();
    const auto error = ::fsync(fd) != 0 ? stdio_error() : std::error_code{};
    ::close(fd);
    return error;
}
#endif

std::error_code rename_output(const fs::path &from, const fs::path &to, bool force,
                              [[maybe_unused]] bool write_through) {
#ifdef _WIN32
    DWORD flags = force ? MOVEFILE_REPLACE_EXISTING : 0;
    if (write_through) flags |= MOVEFILE_WRITE_THROUGH;
    if (MoveFileExW(from.c_str(), to.c_str(), flags)) return {};
    const DWORD first_err = GetLastError();
    if (force && first_err == ERROR_ACCESS_DENIED) {
        const DWORD attrs = GetFileAttributesW(to.c_str());
        if (attrs != INVALID_FILE_ATTRIBUTES &&
            (attrs & FILE_ATTRIBUTE_READONLY) &&
            !(attrs & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
            if (SetFileAttributesW(to.c_str(), attrs & ~FILE_ATTRIBUTE_READONLY)) {
                if (MoveFileExW(from.c_str(), to.c_str(), flags)) return {};
                const DWORD retry_err = GetLastError();
                SetFileAttributesW(to.c_str(), attrs);
                return {int(retry_err), std::system_category()};
            }
        }
    }
    return {int(first_err), std::system_category()};
#else
    if (force) {
        std::error_code error;
        fs::rename(from, to, error);
        return error;
    }
#if defined(__linux__) && defined(SYS_renameat2)
    if (::syscall(SYS_renameat2, AT_FDCWD, from.c_str(), AT_FDCWD, to.c_str(), RENAME_NOREPLACE) == 0)
        return {};
    return {errno, std::generic_category()};
#elif defined(__APPLE__)
    if (::renamex_np(from.c_str(), to.c_str(), RENAME_EXCL) == 0) return {};
    return {errno, std::generic_category()};
#else
    return std::make_error_code(std::errc::operation_not_supported);
#endif
#endif
}

std::error_code publish_file(Staging &from, const fs::path &to, bool force, bool write_through) {
    auto error = rename_output(from.path, to, force, write_through);
    if (!error) from.owned = false;
#ifndef _WIN32
    // Older kernels and some filesystems lack exclusive rename support.
    if (!force && (error == std::errc::function_not_supported ||
                   error == std::errc::invalid_argument ||
                   error == std::errc::operation_not_supported))
        fs::create_hard_link(from.path, to, error);
#endif
    return error;
}

bool rewind_staged_output(FILE *output) {
    if (std::fflush(output) || std::fseek(output, 0, SEEK_SET)) return false;
#ifdef _WIN32
    return _chsize_s(_fileno(output), 0) == 0;
#else
    return ::ftruncate(fileno(output), 0) == 0;
#endif
}

} // namespace fg_cli
