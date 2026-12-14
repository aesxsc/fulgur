#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "tar_archive.h"
#include "source_file.h"

#include <archive.h>
#include <archive_entry.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <new>
#include <string_view>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <locale.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fg_archive {
namespace fs = std::filesystem;
namespace {
constexpr unsigned char signature[] = {'F', 'G', 'A', 'R', 1, 0, 0, 0};
constexpr size_t block_size = 128u << 10;
constexpr la_int64_t tar_end_size = 2 * 512;
#ifdef _WIN32
constexpr int64_t ticks_per_second = 10000000;
constexpr int64_t unix_epoch = 116444736000000000LL;
#endif

std::string archive_name(const fs::path &path) {
    const auto utf8 = path.generic_u8string();
    return std::string(reinterpret_cast<const char *>(utf8.data()), utf8.size());
}

#ifdef __linux__
// libarchive converts between PAX UTF-8 names and the current C locale.
class ArchiveLocale {
    locale_t utf8 = newlocale(LC_CTYPE_MASK, "C.UTF-8", nullptr);
    locale_t previous = utf8 ? uselocale(utf8) : nullptr;

public:
    ArchiveLocale() {
        if (!previous) {
            if (utf8) freelocale(utf8);
            throw std::runtime_error("cannot initialize UTF-8 archive locale");
        }
    }
    ~ArchiveLocale() {
        uselocale(previous);
        freelocale(utf8);
    }
    ArchiveLocale(const ArchiveLocale &) = delete;
    ArchiveLocale &operator=(const ArchiveLocale &) = delete;
};
#endif

class Pipe {
    std::array<unsigned char, block_size> data;
    std::mutex mutex;
    std::condition_variable change;
    size_t begin = 0, end = 0;
    uint64_t total = 0;
    fg_status result = FG_OK;
    bool finished = false;

public:
    void finish(fg_status status) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!finished) {
            result = status;
            finished = true;
        }
        change.notify_all();
    }
    static fg_status push(void *opaque, const void *source, size_t size) {
        auto &pipe = *static_cast<Pipe *>(opaque);
        auto *src = static_cast<const unsigned char *>(source);
        std::unique_lock<std::mutex> lock(pipe.mutex);
        while (size) {
            pipe.change.wait(lock, [&] { return pipe.begin == pipe.end || pipe.finished; });
            if (pipe.finished) return pipe.result == FG_OK ? FG_IO_ERROR : pipe.result;
            const size_t count = std::min(size, pipe.data.size());
            std::memcpy(pipe.data.data(), src, count);
            pipe.begin = 0;
            pipe.end = count;
            pipe.total += count;
            src += count;
            size -= count;
            pipe.change.notify_all();
        }
        return FG_OK;
    }
    static fg_status pull(void *opaque, void *destination, size_t capacity, size_t *count) {
        auto &pipe = *static_cast<Pipe *>(opaque);
        std::unique_lock<std::mutex> lock(pipe.mutex);
        pipe.change.wait(lock, [&] { return pipe.begin != pipe.end || pipe.finished; });
        *count = std::min(capacity, pipe.end - pipe.begin);
        if (*count) {
            std::memcpy(destination, pipe.data.data() + pipe.begin, *count);
            pipe.begin += *count;
            pipe.change.notify_all();
            return FG_OK;
        }
        return pipe.result;
    }
    uint64_t transferred() const { return total; } // Called after the worker joins.
};

// The serial codec reader lends its destination span to the TAR producer.
// This avoids a second bounded buffer and a copy for every TAR callback.
class TarInput {
    std::mutex mutex;
    std::condition_variable change;
    unsigned char *destination = nullptr;
    size_t remaining = 0;
    uint64_t total = 0;
    fg_status result = FG_OK;
    bool finished = false;

public:
    void finish(fg_status status) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!finished) {
            result = status;
            finished = true;
        }
        change.notify_all();
    }

    fg_status push(const void *source, size_t size) {
        auto *src = static_cast<const unsigned char *>(source);
        std::unique_lock<std::mutex> lock(mutex);
        while (size) {
            change.wait(lock, [&] { return remaining || finished; });
            if (finished) return result == FG_OK ? FG_IO_ERROR : result;
            const size_t count = std::min(size, remaining);
            std::memcpy(destination, src, count);
            destination += count;
            remaining -= count;
            total += count;
            src += count;
            size -= count;
            if (!remaining) change.notify_one();
        }
        return FG_OK;
    }

    fg_status pull(void *buffer, size_t capacity, size_t *count) {
        std::unique_lock<std::mutex> lock(mutex);
        *count = 0;
        if (finished || !capacity) return result;
        destination = static_cast<unsigned char *>(buffer);
        remaining = capacity;
        change.notify_one();
        change.wait(lock, [&] { return !remaining || finished; });
        *count = result == FG_OK ? capacity - remaining : 0;
        destination = nullptr;
        remaining = 0;
        return result;
    }

    uint64_t transferred() const { return total; } // Called after the worker joins.
};

struct ArchiveWriteError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template<class PipeType>
class PipeWorker {
    PipeType &pipe;
    std::exception_ptr failure;
    fg_status failed_status = FG_OK;
    std::thread worker;

    void record_failure(fg_status status) {
        failure = std::current_exception();
        failed_status = status;
        pipe.finish(status);
    }

public:
    template <typename Work>
    PipeWorker(PipeType &p, fg_status status, Work work)
        : pipe(p), worker([this, status, work] {
            try {
                work();
            } catch (const std::bad_alloc &) {
                record_failure(FG_NO_MEMORY);
            } catch (const ArchiveWriteError &) {
                record_failure(FG_IO_ERROR);
            } catch (...) {
                record_failure(status);
            }
        }) {}

    ~PipeWorker() {
        if (worker.joinable()) {
            pipe.finish(FG_IO_ERROR);
            worker.join();
        }
    }

    fg_status failure_status(fg_status fallback) const {
        return failed_status == FG_OK ? fallback : failed_status;
    }

    bool join(fg_status status, std::string &error) {
        pipe.finish(status);
        worker.join();
        if (!failure) return false;
        try {
            std::rethrow_exception(failure);
        } catch (const std::bad_alloc &) {
            error.clear();
        } catch (const std::exception &e) {
            error = e.what();
        } catch (...) {
            error = "tar worker failed";
        }
        return true;
    }
};

struct Source {
    Pipe *pipe;
    std::array<unsigned char, block_size> storage;
    uint64_t delivered = 0;
    size_t last_count = 0;
};
la_ssize_t tar_read(archive *tar, void *opaque, const void **data) {
    auto &source = *static_cast<Source *>(opaque);
    size_t count = 0;
    *data = source.storage.data();
    if (Pipe::pull(source.pipe, source.storage.data(), source.storage.size(), &count) != FG_OK) {
        archive_set_error(tar, EIO, "incomplete Fulgur stream");
        return -1;
    }
    if (count > uint64_t(INT64_MAX) - source.delivered) {
        archive_set_error(tar, EOVERFLOW, "tar archive exceeds supported size");
        return -1;
    }
    if (count) {
        source.delivered += count;
        source.last_count = count;
    }
    return static_cast<la_ssize_t>(count);
}
la_ssize_t tar_write(archive *, void *opaque, const void *data, size_t size) {
    return static_cast<TarInput *>(opaque)->push(data, size) == FG_OK ? static_cast<la_ssize_t>(size) : -1;
}

void require(archive *file, int status) {
    if (status == ARCHIVE_OK) return;
    const char *description = archive_error_string(file);
    throw std::runtime_error(description ? description : "tar processing failed");
}

void require_disk(archive *disk, int status) {
    if (status == ARCHIVE_OK) return;
    const char *description = archive_error_string(disk);
    std::string message = description ? description : "cannot write archive member";
    const int error = archive_errno(disk);
    if (error > 0) {
        message += ": ";
        message += std::error_code(error, std::generic_category()).message();
    }
    throw ArchiveWriteError(message);
}

bool ordinary(const fs::path &path, const fs::file_status status) {
    if (!fs::is_directory(status) && !fs::is_regular_file(status)) return false;
#ifdef _WIN32
    const DWORD bits = GetFileAttributesW(path.c_str());
    if (bits == INVALID_FILE_ATTRIBUTES || (bits & FILE_ATTRIBUTE_REPARSE_POINT)) return false;
#endif
    return true;
}

bool portable_component(std::string_view name) {
    if (name.empty() || name == "." || name == ".." || name.back() == ' ' || name.back() == '.')
        return false;
    if (name.find_first_of("\\:*?\"<>|") != name.npos) return false;
    for (const unsigned char c : name)
        if (c < 32 || c == 127) return false;
    std::string stem(name.substr(0, name.find('.')));
    while (!stem.empty() && stem.back() == ' ') stem.pop_back();
    for (char &c : stem) if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
    if (stem == "CON" || stem == "PRN" || stem == "AUX" || stem == "NUL" ||
        stem == "CONIN$" || stem == "CONOUT$" || stem == "CLOCK$") return false;
    if (stem.compare(0, 3, "COM") == 0 || stem.compare(0, 3, "LPT") == 0) {
        const auto number = std::string_view(stem).substr(3);
        if ((number.size() == 1 && number.front() >= '0' && number.front() <= '9') ||
            number == "\xc2\xb9" || number == "\xc2\xb2" || number == "\xc2\xb3") return false;
    }
    return true;
}

fs::path pathname(std::string_view name, bool directory) {
    if (directory && !name.empty() && name.back() == '/') name.remove_suffix(1);
    if (name.empty() || name.size() > 4096 || name.back() == '/')
        throw std::runtime_error("invalid archive pathname");
    fs::path result;
    for (;;) {
        const size_t slash = name.find('/');
        const auto part = name.substr(0, slash);
        if (!portable_component(part)) throw std::runtime_error("unsafe archive pathname");
#ifdef _WIN32
        const auto component = fs::u8path(part.begin(), part.end());
#else
        const fs::path component(part);
#endif
        if (component.has_root_path() || component.has_parent_path())
            throw std::runtime_error("unsafe archive pathname");
        result /= component;
        if (slash == name.npos) return result;
        name.remove_prefix(slash + 1);
    }
}

class ArchiveSource {
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
#else
    int file = -1;
#endif
    fg_cli::SourceFileInfo initial;

public:
    ArchiveSource() = default;
    ArchiveSource(const ArchiveSource &) = delete;
    ArchiveSource &operator=(const ArchiveSource &) = delete;

    ~ArchiveSource() {
#ifdef _WIN32
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
#else
        if (file >= 0) ::close(file);
#endif
    }

    uint64_t metadata(const fs::path &path, bool directory, archive_entry *entry) {
#ifdef _WIN32
        // Inspect the opened object so a replaced final component cannot be followed.
        file = CreateFileW(path.c_str(), directory ? FILE_READ_ATTRIBUTES : GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (file == INVALID_HANDLE_VALUE || GetFileType(file) != FILE_TYPE_DISK ||
            initial.query(file) || (initial.basic.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
            directory == initial.regular())
            throw std::runtime_error("cannot open ordinary archive source");
        const int64_t modified = initial.basic.LastWriteTime.QuadPart;
        if (modified < 0) throw std::runtime_error("invalid source modification time");
        const auto ticks = modified - unix_epoch;
        const int64_t subseconds = (ticks % ticks_per_second + ticks_per_second) % ticks_per_second;
        archive_entry_set_mtime(entry, (ticks - subseconds) / ticks_per_second, long(subseconds * 100));
        const unsigned mode = initial.basic.FileAttributes & FILE_ATTRIBUTE_READONLY ? 0555 : 0777;
        archive_entry_set_perm(entry, mode);
#else
        file = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
        if (file < 0 || initial.query(file) || initial.basic.st_size < 0 ||
            (directory ? !S_ISDIR(initial.basic.st_mode) : !initial.regular()))
            throw std::runtime_error("cannot open ordinary archive source");
        archive_entry_set_mtime(entry, initial.mtime().tv_sec, initial.mtime().tv_nsec);
        archive_entry_set_perm(entry, initial.basic.st_mode & 0777);
#endif
        return directory ? 0 : initial.size();
    }

    bool unchanged(const std::string &name) const {
        fg_cli::SourceFileInfo current;
        if (current.query(file))
            throw std::runtime_error("cannot recheck archive source: " + name);
        return current.matches(initial);
    }

    size_t read(char *buffer, size_t bytes, const std::string &name) {
#ifdef _WIN32
        DWORD count = 0;
        if (!ReadFile(file, buffer, static_cast<DWORD>(bytes), &count, nullptr))
            throw std::runtime_error("cannot read archive source: " + name);
#else
        ssize_t count;
        do count = ::read(file, buffer, bytes); while (count < 0 && errno == EINTR);
        if (count < 0) throw std::runtime_error("cannot read archive source: " + name);
#endif
        return static_cast<size_t>(count);
    }
};

bool archive_path(archive *tar, const fs::path &source, const fs::path &relative,
                  std::array<char, block_size> &buffer) {
    const auto status = fs::symlink_status(source);
    const bool directory = fs::is_directory(status);
    const auto name = archive_name(relative);
    if (!ordinary(source, status))
        throw std::runtime_error("archive member is a symbolic link or special file: " + name);
    pathname(name, directory);
    const std::unique_ptr<archive_entry, decltype(&archive_entry_free)> item(archive_entry_new(), archive_entry_free);
    if (!item) throw std::bad_alloc();
    archive_entry_set_pathname_utf8(item.get(), name.c_str());
    archive_entry_set_filetype(item.get(), directory ? AE_IFDIR : AE_IFREG);
    ArchiveSource input;
    const uint64_t size = input.metadata(source, directory, item.get());
    if (size > uint64_t(INT64_MAX)) throw std::runtime_error("source file too large for tar");
    archive_entry_set_size(item.get(), static_cast<la_int64_t>(size));
    require(tar, archive_write_header(tar, item.get()));

    if (!directory) {
        for (uint64_t left = size; left;) {
            const auto count = static_cast<size_t>(std::min<uint64_t>(buffer.size(), left));
            const auto n = input.read(buffer.data(), count, name);
            if (!n) throw std::runtime_error("archive source changed during compression: " + name);
            if (archive_write_data(tar, buffer.data(), n) != static_cast<la_ssize_t>(n))
                throw std::runtime_error("cannot write complete archive member: " + name);
            left -= n;
        }
        if (input.read(buffer.data(), 1, name) || !input.unchanged(name))
            throw std::runtime_error("archive source changed during compression: " + name);
    }
    require(tar, archive_write_finish_entry(tar));
    return directory;
}

void encode_tar(TarInput &pipe, const std::vector<fs::path> &inputs) {
#ifdef __linux__
    const ArchiveLocale locale;
#endif
    const std::unique_ptr<archive, decltype(&archive_write_free)> tar(archive_write_new(), archive_write_free);
    if (!tar) throw std::bad_alloc();
    require(tar.get(), archive_write_set_format_pax_restricted(tar.get()));
    require(tar.get(), archive_write_set_bytes_per_block(tar.get(), 0));
    require(tar.get(), archive_write_open(tar.get(), &pipe, nullptr, tar_write, nullptr));
    std::array<char, block_size> buffer;
    std::set<fs::path> names;
    for (const auto &input : inputs) {
        const fs::path source = fs::absolute(input).lexically_normal();
        const fs::path filename = source.filename().empty() ? source.parent_path().filename() : source.filename();
        if (!names.insert(filename).second)
            throw std::runtime_error("archive inputs must have distinct base names");
        if (archive_path(tar.get(), source, filename, buffer)) {
            for (const auto &child : fs::recursive_directory_iterator(source))
                archive_path(tar.get(), child.path(), filename / child.path().lexically_relative(source), buffer);
        }
    }
    require(tar.get(), archive_write_close(tar.get()));
}

// Keep the regular member handle so an error on close prevents publication.
class RestoredFile {
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;

    FILETIME time_value(int64_t seconds, long nanos) const {
        constexpr auto epoch_seconds = unix_epoch / ticks_per_second;
        if (seconds < -epoch_seconds ||
            seconds > (INT64_MAX - unix_epoch - nanos / 100) / ticks_per_second)
            throw ArchiveWriteError("timestamp is outside the Windows file time range for archive member " + name);
        const uint64_t ticks = uint64_t(seconds * ticks_per_second + unix_epoch + nanos / 100);
        return {DWORD(ticks), DWORD(ticks >> 32)};
    }
#else
    int file = -1;
#endif
    const std::string &name;

    [[noreturn]] void fail(const char *operation) const {
#ifdef _WIN32
        const std::error_code error(int(GetLastError()), std::system_category());
#else
        const std::error_code error(errno, std::generic_category());
#endif
        throw ArchiveWriteError(std::string(operation) + " archive member " + name + ": " + error.message());
    }

public:
    explicit RestoredFile(const std::string &name) : name(name) {}
    RestoredFile(const RestoredFile &) = delete;
    RestoredFile &operator=(const RestoredFile &) = delete;
    ~RestoredFile() {
#ifdef _WIN32
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
#else
        if (file >= 0) ::close(file);
#endif
    }

    void open(const fs::path &target) {
        std::error_code error;
        const auto parent = target.parent_path();
        auto existing = parent;
        while (existing != existing.root_path() &&
               fs::symlink_status(existing, error).type() == fs::file_type::not_found)
            existing = existing.parent_path();
        const bool safe_parent = !error && safe_ancestors(existing, error);
        if (safe_parent && existing != parent) fs::create_directories(parent, error);
        if (!safe_parent || error)
            throw ArchiveWriteError("cannot prepare parent of archive member " + name +
                                    (error ? ": " + error.message() : ""));
#ifdef _WIN32
        file = CreateFileW(target.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (file == INVALID_HANDLE_VALUE) fail("cannot create");
#else
        file = ::open(target.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (file < 0) fail("cannot create");
#endif
    }

    void write(const void *data, size_t size) const {
        auto *bytes = static_cast<const unsigned char *>(data);
        while (size) {
#ifdef _WIN32
            DWORD count = 0;
            if (!WriteFile(file, bytes, static_cast<DWORD>(std::min<size_t>(size, MAXDWORD)), &count, nullptr))
                fail("cannot write");
#else
            ssize_t count;
            do count = ::write(file, bytes, size); while (count < 0 && errno == EINTR);
            if (count < 0) fail("cannot write");
#endif
            if (!count) throw ArchiveWriteError("incomplete write of archive member " + name);
            bytes += count;
            size -= count;
        }
    }

    void finish(archive_entry *entry) {
        const bool atime = archive_entry_atime_is_set(entry);
        const bool mtime = archive_entry_mtime_is_set(entry);
#ifdef _WIN32
        const bool birthtime = archive_entry_birthtime_is_set(entry);
        const auto accessed = atime ? time_value(archive_entry_atime(entry), archive_entry_atime_nsec(entry)) : FILETIME{};
        const auto modified = mtime ? time_value(archive_entry_mtime(entry), archive_entry_mtime_nsec(entry)) : FILETIME{};
        const auto created = birthtime ? time_value(archive_entry_birthtime(entry), archive_entry_birthtime_nsec(entry)) : FILETIME{};
        if ((atime || mtime || birthtime) &&
            !SetFileTime(file, birthtime ? &created : nullptr, atime ? &accessed : nullptr, mtime ? &modified : nullptr))
            fail("cannot restore timestamps of");
        const auto handle = file;
        file = INVALID_HANDLE_VALUE;
        if (!CloseHandle(handle)) fail("cannot close");
#else
        if (fchmod(file, archive_entry_perm(entry) & 0777) != 0) fail("cannot set permissions on");
        const timespec times[] = {
            {archive_entry_atime(entry), atime ? archive_entry_atime_nsec(entry) : UTIME_OMIT},
            {archive_entry_mtime(entry), mtime ? archive_entry_mtime_nsec(entry) : UTIME_OMIT},
        };
        if ((atime || mtime) && futimens(file, times) != 0) fail("cannot restore timestamps of");
        const int fd = file;
        file = -1;
        if (::close(fd) != 0) fail("cannot close");
#endif
    }
};

void decode_tar(Pipe &pipe, Action action, const fs::path &staging,
                fg_write_fn list_writer, void *list_output) {
#ifdef __linux__
    const ArchiveLocale locale;
#endif
    Source source{&pipe, {}};
    const std::unique_ptr<archive, decltype(&archive_read_free)> tar(archive_read_new(), archive_read_free);
    if (!tar) throw std::bad_alloc();
    require(tar.get(), archive_read_support_format_tar(tar.get()));
    require(tar.get(), archive_read_open(tar.get(), &source, nullptr, tar_read, nullptr));
    const std::unique_ptr<archive, decltype(&archive_write_free)> disk(
        action == Action::extract ? archive_write_disk_new() : nullptr, archive_write_free);
    if (action == Action::extract && !disk) throw std::bad_alloc();
    constexpr int directory_options = ARCHIVE_EXTRACT_TIME | ARCHIVE_EXTRACT_PERM |
                                      ARCHIVE_EXTRACT_SECURE_NODOTDOT | ARCHIVE_EXTRACT_SECURE_SYMLINKS;
    for (;;) {
        archive_entry *entry = nullptr;
        const int next = archive_read_next_header(tar.get(), &entry);
        if (next == ARCHIVE_EOF) break;
        require(tar.get(), next);
        const auto type = archive_entry_filetype(entry);
        const bool directory = type == AE_IFDIR;
        const auto size = archive_entry_size(entry);
        if ((!directory && type != AE_IFREG) || archive_entry_symlink(entry) ||
            archive_entry_hardlink(entry) || archive_entry_sparse_count(entry) ||
            size < 0 || (directory && size != 0))
            throw std::runtime_error("unsupported tar member type");
        const char *name = archive_entry_pathname_utf8(entry);
        if (!name) throw std::runtime_error("invalid UTF-8 tar pathname");
        const auto relative = pathname(name, directory);
        const auto member = archive_name(relative);
        RestoredFile output(member);
        if (action == Action::list) {
            char field[32];
            std::snprintf(field, sizeof field, "%12lld ", static_cast<long long>(size));
            auto line = field + member;
            line += directory ? "/\n" : "\n";
            if (list_writer(list_output, line.data(), line.size()) != FG_OK)
                throw ArchiveWriteError("cannot write archive listing");
        }
        if (disk) {
            const auto target = staging / relative;
            std::error_code error;
            const auto existing = fs::symlink_status(target, error);
            if (error && error != std::errc::no_such_file_or_directory)
                throw ArchiveWriteError("cannot inspect archive member " + member + ": " + error.message());
            const bool existing_directory = directory && fs::is_directory(existing) && ordinary(target, existing);
            if (fs::exists(existing) && !existing_directory)
                throw std::runtime_error("archive member conflicts with a previous path: " + member);
            if (!directory) output.open(target);
            else {
                // Earlier members may have created this directory implicitly.
                // The disk writer skips metadata on existing paths with NO_OVERWRITE.
                const int options = directory_options | (existing_directory ? ARCHIVE_EXTRACT_NO_AUTODIR
                                                                            : ARCHIVE_EXTRACT_NO_OVERWRITE);
                require_disk(disk.get(), archive_write_disk_set_options(disk.get(), options));
                // Keep staged directories traversable and removable even if publication fails.
                archive_entry_set_perm(entry, (archive_entry_perm(entry) & 0777) | 0700);
#ifdef _WIN32
                archive_entry_copy_pathname_w(entry, target.c_str());
#else
                archive_entry_copy_pathname(entry, target.c_str());
#endif
                require_disk(disk.get(), archive_write_header(disk.get(), entry));
            }
        }
        la_int64_t consumed = 0;
        for (;;) {
            const void *chunk = nullptr;
            size_t length = 0;
            la_int64_t offset = 0;
            const int status = archive_read_data_block(tar.get(), &chunk, &length, &offset);
            if (status == ARCHIVE_EOF) break;
            require(tar.get(), status);
            if (offset != consumed || offset > size || length > uintmax_t(size - offset))
                throw std::runtime_error("tar member data exceeds its size");
            if (disk && !directory) output.write(chunk, length);
            consumed += static_cast<la_int64_t>(length);
        }
        if (consumed != size) throw std::runtime_error("incomplete tar member");
        if (disk) {
            if (directory) require_disk(disk.get(), archive_write_finish_entry(disk.get()));
            else output.finish(entry);
        }
    }
    // libarchive accepts absent end markers and may read past them into this buffer.
    const auto marker = archive_read_header_position(tar.get());
    const auto end = archive_filter_bytes(tar.get(), 0);
    if (marker < 0 || end < marker || end - marker != tar_end_size || uint64_t(end) > source.delivered)
        throw std::runtime_error("missing tar end markers");
    const auto buffered = source.delivered - uint64_t(end);
    if (buffered > source.last_count ||
        std::any_of(source.storage.begin() + (source.last_count - size_t(buffered)),
                    source.storage.begin() + source.last_count,
                    [](unsigned char c) { return c != 0; }))
        throw std::runtime_error("trailing tar data");
    require(tar.get(), archive_read_close(tar.get()));

    // Do not stop the Fulgur decoder until it has verified the final record.
    size_t n = 0;
    do {
        if (Pipe::pull(&pipe, source.storage.data(), source.storage.size(), &n) != FG_OK)
            throw std::runtime_error("incomplete Fulgur stream");
        if (std::any_of(source.storage.begin(), source.storage.begin() + n,
                        [](unsigned char c) { return c != 0; }))
            throw std::runtime_error("trailing tar data");
    } while (n);
    if (disk) require_disk(disk.get(), archive_write_close(disk.get()));
}
}

bool has_magic(const unsigned char *header, size_t size) {
    return size == magic_size && std::memcmp(header, signature, magic_size) == 0;
}

bool safe_ancestors(const fs::path &path, std::error_code &error) {
    auto current = fs::absolute(path, error);
    if (error) return false;
    for (;;) {
        const auto status = fs::symlink_status(current, error);
        if (error || !fs::is_directory(status) || !ordinary(current, status)) return false;
        if (current == current.root_path()) return true;
        current = current.parent_path();
    }
}

bool create_staging(const fs::path &path, std::error_code &error) {
#ifdef _WIN32
    return fs::create_directory(path, error);
#else
    if (::mkdir(path.c_str(), 0700) != 0) {
        error.assign(errno, std::generic_category());
        return false;
    }
    error.clear();
    return true;
#endif
}

bool contains(const fs::path &root, const fs::path &path) {
    auto ancestor = root.begin(), part = path.begin();
    while (ancestor != root.end()) {
        if (part == path.end()) return false;
#ifdef _WIN32
        if (CompareStringOrdinal(ancestor->c_str(), -1, part->c_str(), -1, TRUE) != CSTR_EQUAL)
            return false;
#else
        if (*ancestor != *part) return false;
#endif
        ++ancestor;
        ++part;
    }
    return true;
}

fg_status create(const std::vector<fs::path> &inputs, const Compression &compression,
                 fg_write_fn writer, void *user, uint64_t &tar_bytes, std::string &error,
                 bool &codec_failed) {
    codec_failed = false;
    auto result = writer(user, signature, sizeof signature);
    if (result != FG_OK) return result;
    TarInput pipe;
    PipeWorker worker(pipe, FG_IO_ERROR, [&] {
        encode_tar(pipe, inputs);
        pipe.finish(FG_OK);
    });
    struct Context {
        TarInput *pipe;
        fg_write_fn write;
        void *user;
        std::unique_ptr<unsigned char[]> prefix;
        size_t first = 0, available = 0;
    } state{&pipe, writer, user, nullptr};
    bool small = false;
    if (compression.software_limit) {
        const size_t capacity = compression.software_limit + 1;
        state.prefix.reset(new (std::nothrow) unsigned char[capacity]);
        while (state.prefix && state.available < capacity) {
            size_t count;
            result = pipe.pull(state.prefix.get() + state.available,
                               capacity - state.available, &count);
            if (result != FG_OK) break;
            if (!count) { small = true; break; }
            state.available += count;
        }
    }
    auto source = [](void *opaque, void *dst, size_t capacity, size_t *count) {
        auto &state = *static_cast<Context *>(opaque);
        if (state.first == state.available) return state.pipe->pull(dst, capacity, count);
        *count = std::min(capacity, state.available - state.first);
        std::memcpy(dst, state.prefix.get() + state.first, *count);
        state.first += *count;
        if (state.first == state.available) state.prefix.reset();
        return FG_OK;
    };
    auto target = [](void *opaque, const void *data, size_t size) {
        auto &ctx = *static_cast<Context *>(opaque);
        return ctx.write(ctx.user, data, size);
    };
    fg_encoder *encoder = nullptr;
    if (result == FG_OK) result = compression.select(compression.user, small, encoder);
    if (result == FG_OK) {
        result = compression.encode(compression.encode_context, encoder, source, target, &state);
        codec_failed = result == FG_GPU_ERROR || result == FG_NO_MEMORY;
    }
    if (worker.join(result, error) &&
        (result == FG_OK || worker.failure_status(FG_IO_ERROR) == FG_NO_MEMORY)) {
        result = worker.failure_status(FG_IO_ERROR);
        codec_failed = false;
    }
    tar_bytes = pipe.transferred();
    return result;
}

fg_status read(decltype(&fg_decompress_stream) decompress, fg_read_fn reader, void *user,
               Action action,
               const fs::path &staging, std::string &error,
               fg_write_fn writer, void *output) {
    unsigned char header[sizeof signature];
    size_t received = 0;
    while (received < sizeof header) {
        size_t got = 0;
        const auto status = reader(user, header + received, sizeof header - received, &got);
        if (status != FG_OK) return status;
        if (!got || got > sizeof header - received) return FG_BAD_DATA;
        received += got;
    }
    if (std::memcmp(header, signature, sizeof header)) {
        if (action != Action::test) {
            if (std::memcmp(header, signature, magic_size))
                error = "expected a Fulgur directory archive (use --test or --decompress for compressed files)";
            return FG_BAD_DATA;
        }
        // Replay the probe through the same open input, including pipes.
        struct Prefix {
            const unsigned char *next;
            size_t remaining;
            fg_read_fn read;
            void *input;
            fg_write_fn write;
            void *output;
        } state{header, sizeof header, reader, user, writer, output};
        auto replay = [](void *opaque, void *dst, size_t cap, size_t *count) {
            auto &prefix = *static_cast<Prefix *>(opaque);
            if (!prefix.remaining) return prefix.read(prefix.input, dst, cap, count);
            *count = std::min(cap, prefix.remaining);
            std::memcpy(dst, prefix.next, *count);
            prefix.next += *count;
            prefix.remaining -= *count;
            return FG_OK;
        };
        auto discard = [](void *opaque, const void *data, size_t size) {
            auto &prefix = *static_cast<Prefix *>(opaque);
            return prefix.write(prefix.output, data, size);
        };
        return decompress(replay, discard, &state);
    }
    Pipe pipe;
    PipeWorker worker(pipe, FG_BAD_DATA, [&] { decode_tar(pipe, action, staging, writer, output); });
    struct Context { Pipe *pipe; fg_read_fn read; void *user; } state{&pipe, reader, user};
    auto source = [](void *opaque, void *dst, size_t cap, size_t *count) {
        auto &ctx = *static_cast<Context *>(opaque);
        return ctx.read(ctx.user, dst, cap, count);
    };
    auto target = [](void *opaque, const void *data, size_t size) {
        return Pipe::push(static_cast<Context *>(opaque)->pipe, data, size);
    };
    auto result = decompress(source, target, &state);
    const bool failed = worker.join(result, error);
    return failed && (result == FG_OK || worker.failure_status(FG_BAD_DATA) == FG_NO_MEMORY)
        ? worker.failure_status(FG_BAD_DATA)
        : result;
}
}
