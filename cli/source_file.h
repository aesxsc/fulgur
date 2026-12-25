#pragma once

#include <cerrno>
#include <cstdint>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace fg_cli {

// Compare the same open file before and after reading it. Access time can
// change as a result of our own reads.
struct SourceFileInfo {
#ifdef _WIN32
    FILE_BASIC_INFO basic{};
    LARGE_INTEGER length{};

    std::error_code query(HANDLE file) {
        if (!GetFileInformationByHandleEx(file, FileBasicInfo, &basic, sizeof(basic)) ||
            (regular() && !GetFileSizeEx(file, &length)))
            return {static_cast<int>(GetLastError()), std::system_category()};
        return {};
    }

    bool regular() const { return !(basic.FileAttributes & FILE_ATTRIBUTE_DIRECTORY); }
    uint64_t size() const { return static_cast<uint64_t>(length.QuadPart); }

    bool matches(const SourceFileInfo &other) const {
        return size() == other.size() && basic.LastWriteTime.QuadPart == other.basic.LastWriteTime.QuadPart &&
               basic.ChangeTime.QuadPart == other.basic.ChangeTime.QuadPart;
    }
#else
    struct stat basic{};

    std::error_code query(int file) {
        if (::fstat(file, &basic) != 0) return {errno, std::generic_category()};
        return {};
    }

    bool regular() const { return S_ISREG(basic.st_mode); }
    uint64_t size() const { return static_cast<uint64_t>(basic.st_size); }
#ifdef __APPLE__
    const timespec &atime() const { return basic.st_atimespec; }
    const timespec &mtime() const { return basic.st_mtimespec; }
    const timespec &ctime() const { return basic.st_ctimespec; }
#else
    const timespec &atime() const { return basic.st_atim; }
    const timespec &mtime() const { return basic.st_mtim; }
    const timespec &ctime() const { return basic.st_ctim; }
#endif

    bool matches(const SourceFileInfo &other) const {
        const auto equal = [](const timespec &a, const timespec &b) {
            return a.tv_sec == b.tv_sec && a.tv_nsec == b.tv_nsec;
        };
        return size() == other.size() && equal(mtime(), other.mtime()) && equal(ctime(), other.ctime());
    }
#endif
};

}  // namespace fg_cli
