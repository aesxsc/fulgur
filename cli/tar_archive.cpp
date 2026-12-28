#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "tar_archive.h"
#include "json_text.h"
#include "path_glob.h"
#include "source_file.h"
#include "term.h"

#include <archive.h>
#include <archive_entry.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <new>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <locale.h>
#ifdef __APPLE__
#include <xlocale.h>
#endif
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fg_archive {
namespace fs = std::filesystem;
namespace {
constexpr unsigned char signature[] = {'F', 'G', 'A', 'R', 1, 0, 0, 0};
constexpr size_t block_size = 1u << 20;
constexpr la_int64_t tar_end_size = 2 * 512;
#ifdef _WIN32
constexpr int64_t ticks_per_second = 10000000;
constexpr int64_t unix_epoch = 116444736000000000LL;
#endif

std::string archive_name(const fs::path &path) {
    const auto utf8 = path.generic_u8string();
    return std::string(reinterpret_cast<const char *>(utf8.data()), utf8.size());
}

#if (defined(__linux__) || defined(__APPLE__)) && !defined(FG_STATIC_UTF8_LOCALE)
// libarchive converts between PAX UTF-8 names and the current C locale.
class ArchiveLocale {
    static locale_t create_utf8_locale() noexcept {
        for (const char *name : {"C.UTF-8", "UTF-8", "en_US.UTF-8"}) {
            if (locale_t loc = newlocale(LC_CTYPE_MASK, name, nullptr))
                return loc;
        }
        return nullptr;
    }
    locale_t utf8 = create_utf8_locale();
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
    std::vector<unsigned char> data = std::vector<unsigned char>(block_size);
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
    std::vector<unsigned char> storage = std::vector<unsigned char>(block_size);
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

bool is_excluded(const Options &opt, std::string_view path) {
    if (opt.excludes.empty()) return false;
    if (fg_cli::match_any(opt.excludes, path)) return true;
    // Also exclude descendants of any excluded directory (e.g. --exclude build excludes build/a.o).
    size_t pos = 0;
    while ((pos = path.find('/', pos)) != std::string_view::npos) {
        if (fg_cli::match_any(opt.excludes, path.substr(0, pos))) return true;
        ++pos;
    }
    return false;
}

bool is_included(const Options &opt, std::string_view path) {
    return opt.includes.empty() || fg_cli::match_any(opt.includes, path);
}

bool safe_symlink_target(const fs::path &relative_link, std::string_view target, size_t min_depth = 0) {
    if (target.empty() || target.size() > 4096) return false;
    if (target.front() == '/' || target.front() == '\\') return false;
    if (target.size() >= 2 &&
        ((target[0] >= 'A' && target[0] <= 'Z') || (target[0] >= 'a' && target[0] <= 'z')) &&
        target[1] == ':')
        return false;
    for (const unsigned char c : target) {
        if (c < 32 || c == 127 || c == '\\') return false;
    }
    // Depth of the directory containing the symlink inside the archive root.
    size_t depth = 0;
    const auto parent = relative_link.parent_path();
    for (const auto &part : parent) {
        if (!part.empty() && part != ".") ++depth;
    }
    if (depth < min_depth) return false;
    std::string_view rest = target;
    while (!rest.empty()) {
        const size_t slash = rest.find('/');
        const auto part = rest.substr(0, slash);
        if (part.empty()) return false;
        if (part == ".") {
            // stay at current depth
        } else if (part == "..") {
            if (depth <= min_depth) return false; // Escapes allowed root!
            --depth;
        } else {
            if (!portable_component(part)) return false;
            ++depth;
        }
        if (slash == rest.npos) break;
        rest.remove_prefix(slash + 1);
        if (rest.empty()) break; // Trailing slash on symlink to directory is fine.
    }
    return true;
}

std::string ascii_lower(std::string_view s) {
    std::string out(s);
    for (char &c : out)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return out;
}

void verify_symlink_chains(const std::unordered_map<std::string, std::string> &links,
                           const std::unordered_map<std::string, size_t> *min_depths = nullptr) {
    if (links.empty()) return;
    constexpr unsigned max_hops = 40u;
    const auto split = [](std::string_view s) {
        std::vector<std::string> out;
        while (!s.empty()) {
            const size_t slash = s.find('/');
            const auto part = s.substr(0, slash);
            if (!part.empty()) out.emplace_back(part);
            if (slash == std::string_view::npos) break;
            s.remove_prefix(slash + 1u);
        }
        return out;
    };
    const auto join = [](const std::vector<std::string> &parts) {
        std::string out;
        for (size_t i = 0; i < parts.size(); ++i) {
            if (i) out.push_back('/');
            out += parts[i];
        }
        return out;
    };

    std::unordered_map<std::string, std::string> folded_links;
    folded_links.reserve(links.size());
    for (const auto &[path, target] : links) {
        const std::string key = ascii_lower(path);
        folded_links.try_emplace(key, target);
    }

    const auto check_table = [&](const std::unordered_map<std::string, std::string> &table,
                                 bool fold) {
        for (const auto &[link_path, target] : links) {
            const size_t min_depth = min_depths ? min_depths->at(link_path) : 0u;
            std::vector<std::string> cur = split(link_path);
            if (!cur.empty()) cur.pop_back();
            if (cur.size() < min_depth)
                throw std::runtime_error("unsafe symbolic link target in archive: " + link_path);
            std::deque<std::string> pending;
            for (auto &p : split(target)) pending.push_back(std::move(p));
            unsigned hops = 0u;
            while (!pending.empty()) {
                std::string comp = std::move(pending.front());
                pending.pop_front();
                if (comp == ".") continue;
                if (comp == "..") {
                    if (cur.size() <= min_depth)
                        throw std::runtime_error(
                            "unsafe symbolic link chain escapes archive root: " + link_path);
                    cur.pop_back();
                    continue;
                }
                cur.push_back(std::move(comp));
                const std::string key = fold ? ascii_lower(join(cur)) : join(cur);
                const auto it = table.find(key);
                if (it != table.end()) {
                    if (++hops > max_hops)
                        throw std::runtime_error(
                            "symbolic link cycle or excessive chain depth in archive: " + link_path);
                    cur.pop_back();
                    auto replacement = split(it->second);
                    for (auto rit = replacement.rbegin(); rit != replacement.rend(); ++rit)
                        pending.push_front(std::move(*rit));
                }
            }
        }
    };

    check_table(links, false);
    check_table(folded_links, true);
}

bool strip_path(const fs::path &relative, unsigned strip, fs::path &out) {
    if (strip == 0) {
        out = relative;
        return true;
    }
    out.clear();
    unsigned skipped = 0;
    for (const auto &part : relative) {
        if (skipped < strip) {
            ++skipped;
        } else {
            out /= part;
        }
    }
    return !out.empty();
}

std::string format_mode(unsigned type, unsigned perm) {
    std::string s(10, '-');
    if (type == AE_IFDIR) s[0] = 'd';
    else if (type == AE_IFLNK) s[0] = 'l';
    static constexpr unsigned bits[9] = {0400, 0200, 0100, 0040, 0020, 0010, 0004, 0002, 0001};
    static constexpr char ch[9] = {'r', 'w', 'x', 'r', 'w', 'x', 'r', 'w', 'x'};
    for (int i = 0; i < 9; ++i) {
        if (perm & bits[i]) s[i + 1] = ch[i];
    }
    return s;
}

std::string format_utc_time(int64_t seconds) {
    const time_t t = static_cast<time_t>(seconds);
    std::tm tm{};
#ifdef _WIN32
    if (gmtime_s(&tm, &t) != 0) return "1970-01-01 00:00:00";
#else
    if (!gmtime_r(&t, &tm)) return "1970-01-01 00:00:00";
#endif
    char buf[80];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d",
                  tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec);
    return buf;
}

#ifndef _WIN32
using DirKey = std::pair<dev_t, ino_t>;
bool dir_key(const fs::path &path, DirKey &out) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    out = {st.st_dev, st.st_ino};
    return true;
}
#else
struct DirKey {
    uint64_t vol = 0, idx_hi = 0, idx_lo = 0;
    bool operator<(const DirKey &o) const {
        return std::tie(vol, idx_hi, idx_lo) < std::tie(o.vol, o.idx_hi, o.idx_lo);
    }
    bool operator==(const DirKey &o) const {
        return vol == o.vol && idx_hi == o.idx_hi && idx_lo == o.idx_lo;
    }
};
bool dir_key(const fs::path &path, DirKey &out) {
    HANDLE h = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    BY_HANDLE_FILE_INFORMATION info{};
    const bool ok = GetFileInformationByHandle(h, &info) != 0 &&
                    (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
    CloseHandle(h);
    if (!ok) return false;
    out = {info.dwVolumeSerialNumber, info.nFileIndexHigh, info.nFileIndexLow};
    return true;
}
#endif

fs::path pathname(std::string_view name, bool directory) {
    if (directory && !name.empty() && name.back() == '/') name.remove_suffix(1);
    if (name.empty() || name.size() > 4096 || name.back() == '/')
        throw std::runtime_error("invalid archive pathname");
    fs::path result;
    for (;;) {
        const size_t slash = name.find('/');
        const auto part = name.substr(0, slash);
        if (part.empty() || part == "." || part == "..")
            throw std::runtime_error("unsafe archive pathname");
        if (!portable_component(part))
            throw std::runtime_error(
                "unsafe archive pathname (portable archives forbid control characters, "
                "\\:*?\"<>|, trailing spaces/dots, and reserved Windows device names)");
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

    uint64_t metadata(const fs::path &path, bool directory, bool dereference, archive_entry *entry) {
#ifdef _WIN32
        // Inspect the opened object so a replaced final component cannot be followed unless dereference is enabled.
        const DWORD flags = FILE_FLAG_BACKUP_SEMANTICS | (dereference ? 0u : FILE_FLAG_OPEN_REPARSE_POINT);
        file = CreateFileW(path.c_str(), directory ? FILE_READ_ATTRIBUTES : GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, flags, nullptr);
        if (file == INVALID_HANDLE_VALUE || GetFileType(file) != FILE_TYPE_DISK ||
            initial.query(file) ||
            (!dereference && (initial.basic.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) ||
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
        const int flags = O_RDONLY | O_NONBLOCK | O_CLOEXEC | (dereference ? 0 : O_NOFOLLOW);
        file = ::open(path.c_str(), flags);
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

struct CreatedSymlinks {
    std::unordered_map<std::string, std::string> targets;
    std::unordered_map<std::string, size_t> min_depths;
};

void emit_symlink_entry(archive *tar, const fs::path &source, const fs::path &relative,
                        CreatedSymlinks &symlinks, Stats &stats) {
    const auto name = archive_name(relative);
    pathname(name, false);
    std::error_code ec;
    const auto target_path = fs::read_symlink(source, ec);
    if (ec) throw std::runtime_error("cannot read symbolic link: " + name);
    const auto target = archive_name(target_path);
    const size_t min_depth = relative.has_parent_path() ? 1u : 0u;
    if (!safe_symlink_target(relative, target, min_depth))
        throw std::runtime_error("unsafe symbolic link target (must stay within archive root): " + name + " -> " + target);
    symlinks.targets[name] = target;
    symlinks.min_depths[name] = min_depth;
    const std::unique_ptr<archive_entry, decltype(&archive_entry_free)> item(archive_entry_new(), archive_entry_free);
    if (!item) throw std::bad_alloc();
    archive_entry_set_pathname_utf8(item.get(), name.c_str());
    archive_entry_set_filetype(item.get(), AE_IFLNK);
    archive_entry_set_symlink_utf8(item.get(), target.c_str());
    archive_entry_set_size(item.get(), 0);
    archive_entry_set_perm(item.get(), 0777);
#ifndef _WIN32
    struct stat st{};
    if (::lstat(source.c_str(), &st) == 0) {
#if defined(__APPLE__)
        archive_entry_set_mtime(item.get(), st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec);
#else
        archive_entry_set_mtime(item.get(), st.st_mtim.tv_sec, st.st_mtim.tv_nsec);
#endif
    }
#endif
    require(tar, archive_write_header(tar, item.get()));
    require(tar, archive_write_finish_entry(tar));
    ++stats.members;
}

void emit_ordinary_entry(archive *tar, const fs::path &source, const fs::path &relative,
                         bool directory, bool dereference,
                         std::vector<char> &buffer, Stats &stats) {
    const auto name = archive_name(relative);
    pathname(name, directory);
    const std::unique_ptr<archive_entry, decltype(&archive_entry_free)> item(archive_entry_new(), archive_entry_free);
    if (!item) throw std::bad_alloc();
    archive_entry_set_pathname_utf8(item.get(), name.c_str());
    archive_entry_set_filetype(item.get(), directory ? AE_IFDIR : AE_IFREG);
    ArchiveSource input;
    const uint64_t size = input.metadata(source, directory, dereference, item.get());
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
        stats.total_bytes += size;
    }
    require(tar, archive_write_finish_entry(tar));
    ++stats.members;
}

void archive_tree(archive *tar, const fs::path &source, const fs::path &relative,
                  const Options &opt, std::vector<char> &buffer,
                  std::vector<DirKey> &ancestors, CreatedSymlinks &symlinks, Stats &stats) {
    const auto name = archive_name(relative);
    if (is_excluded(opt, name)) {
        ++stats.skipped;
        return;
    }
    const auto lstatus = fs::symlink_status(source);
    const bool is_link = fs::is_symlink(lstatus);
    if (is_link) {
        if (opt.symlinks) {
            if (!is_included(opt, name)) {
                ++stats.skipped;
                return;
            }
            emit_symlink_entry(tar, source, relative, symlinks, stats);
            return;
        }
        if (!opt.dereference) {
            throw std::runtime_error(
                "archive member is a symbolic link: " + name +
                " (use --symlinks to store relative symlinks or -L to follow them)");
        }
    }
    const auto status = opt.dereference ? fs::status(source) : lstatus;
    const bool directory = fs::is_directory(status);
    const bool regular = fs::is_regular_file(status);
    if (!directory && !regular)
        throw std::runtime_error("archive member is a special file (not a regular file or directory): " + name);
    if (!opt.dereference && !ordinary(source, lstatus))
        throw std::runtime_error("archive member is a special file (not a regular file or directory): " + name);

    if (!directory) {
        if (!is_included(opt, name)) {
            ++stats.skipped;
            return;
        }
        emit_ordinary_entry(tar, source, relative, false, opt.dereference, buffer, stats);
        return;
    }

    // Directory: check cycle when dereferencing.
    DirKey key{};
    bool pushed_key = false;
    if (opt.dereference) {
        if (!dir_key(source, key))
            throw std::runtime_error("cannot inspect archive directory: " + name);
        if (std::find(ancestors.begin(), ancestors.end(), key) != ancestors.end())
            throw std::runtime_error("symbolic link cycle detected: " + name);
        ancestors.push_back(key);
        pushed_key = true;
    }
    struct PopGuard {
        std::vector<DirKey> &a;
        bool active;
        ~PopGuard() { if (active) a.pop_back(); }
    } pop_guard{ancestors, pushed_key};

    if (opt.includes.empty() || is_included(opt, name)) {
        emit_ordinary_entry(tar, source, relative, true, opt.dereference, buffer, stats);
    }

    std::vector<fs::directory_entry> entries;
    for (const auto &entry : fs::directory_iterator(source)) entries.push_back(entry);
    std::sort(entries.begin(), entries.end(), [](const fs::directory_entry &a, const fs::directory_entry &b) {
        return a.path().filename() < b.path().filename();
    });
    for (const auto &child : entries) {
        archive_tree(tar, child.path(), relative / child.path().filename(), opt, buffer, ancestors, symlinks, stats);
    }
}

void encode_tar(TarInput &pipe, const std::vector<fs::path> &inputs, const Options &opt, Stats &stats) {
#if (defined(__linux__) || defined(__APPLE__)) && !defined(FG_STATIC_UTF8_LOCALE)
    const ArchiveLocale locale;
#endif
    const std::unique_ptr<archive, decltype(&archive_write_free)> tar(archive_write_new(), archive_write_free);
    if (!tar) throw std::bad_alloc();
    require(tar.get(), archive_write_set_format_pax_restricted(tar.get()));
    require(tar.get(), archive_write_set_bytes_per_block(tar.get(), 0));
    require(tar.get(), archive_write_open(tar.get(), &pipe, nullptr, tar_write, nullptr));
    std::vector<char> buffer(block_size);
    std::set<fs::path> names;
    std::vector<DirKey> ancestors;
    CreatedSymlinks symlinks;
    for (const auto &input : inputs) {
        std::error_code ec;
        if (!safe_raw_ancestors(input, ec))
            throw std::runtime_error("archive source must have a link-free parent");
        const fs::path source = fs::absolute(input).lexically_normal();
        const fs::path filename = source.filename().empty() ? source.parent_path().filename() : source.filename();
        if (!names.insert(filename).second)
            throw std::runtime_error("archive inputs must have distinct base names");
        archive_tree(tar.get(), source, filename, opt, buffer, ancestors, symlinks, stats);
    }
    verify_symlink_chains(symlinks.targets, &symlinks.min_depths);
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

    void finish(archive_entry *entry, bool sync_output) {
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
        if (sync_output && !FlushFileBuffers(file)) fail("cannot sync");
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
        if (sync_output && ::fsync(file) != 0) fail("cannot sync");
        const int fd = file;
        file = -1;
        if (::close(fd) != 0) fail("cannot close");
#endif
    }
};

#ifndef _WIN32
void sync_directory_fd(const fs::path &dir) {
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0)
        throw ArchiveWriteError("cannot open directory for sync: " +
                                std::error_code(errno, std::generic_category()).message());
    const int rc = ::fsync(fd);
    const int err = errno;
    ::close(fd);
    if (rc != 0)
        throw ArchiveWriteError("cannot sync extracted directory: " +
                                std::error_code(err, std::generic_category()).message());
}

void sync_extracted_tree(const fs::path &root) {
    std::vector<fs::path> dirs;
    dirs.push_back(root);
    std::error_code ec;
    for (fs::recursive_directory_iterator it(root, fs::directory_options::none, ec), end;
         !ec && it != end; it.increment(ec)) {
        const auto st = it->symlink_status(ec);
        if (ec) break;
        if (fs::is_directory(st)) dirs.push_back(it->path());
    }
    if (ec)
        throw ArchiveWriteError("cannot walk extracted tree for sync: " + ec.message());
    for (auto it = dirs.rbegin(); it != dirs.rend(); ++it) sync_directory_fd(*it);
}
#endif

void decode_tar(Pipe &pipe, Action action, const fs::path &staging,
                fg_write_fn list_writer, void *list_output, const Options &opt, Stats &stats) {
#if (defined(__linux__) || defined(__APPLE__)) && !defined(FG_STATIC_UTF8_LOCALE)
    const ArchiveLocale locale;
#endif
    Source source{&pipe};
    const std::unique_ptr<archive, decltype(&archive_read_free)> tar(archive_read_new(), archive_read_free);
    if (!tar) throw std::bad_alloc();
    require(tar.get(), archive_read_support_format_tar(tar.get()));
    require(tar.get(), archive_read_open(tar.get(), &source, nullptr, tar_read, nullptr));
    const bool write_disk = (action == Action::extract && !opt.to_stdout);
    const std::unique_ptr<archive, decltype(&archive_write_free)> disk(
        write_disk ? archive_write_disk_new() : nullptr, archive_write_free);
    if (write_disk && !disk) throw std::bad_alloc();
    constexpr int directory_options = ARCHIVE_EXTRACT_TIME | ARCHIVE_EXTRACT_PERM |
                                      ARCHIVE_EXTRACT_SECURE_NODOTDOT | ARCHIVE_EXTRACT_SECURE_SYMLINKS;
    bool json_first = true;
    fg_term::Caps list_caps{};
    fg_term::Style list_style{};
    fg_term::Glyphs list_glyphs{};
    if (action == Action::list && !opt.json) {
        list_caps = fg_term::detect(stdout, opt.color, opt.quiet, opt.json, false);
        list_style = fg_term::style(list_caps);
        list_glyphs = fg_term::glyphs(list_caps);
    }
    std::unordered_map<std::string, std::string> raw_symlinks;
    std::unordered_map<std::string, std::string> selected_symlinks;
#ifdef _WIN32
    struct DeferredSymlink {
        fs::path target;
        std::string link_target;
        std::string member;
    };
    std::vector<DeferredSymlink> deferred_win_symlinks;
#endif
    for (;;) {
        archive_entry *entry = nullptr;
        const int next = archive_read_next_header(tar.get(), &entry);
        if (next == ARCHIVE_EOF) break;
        require(tar.get(), next);
        const auto type = archive_entry_filetype(entry);
        const bool directory = type == AE_IFDIR;
        const bool symlink = type == AE_IFLNK;
        const auto size = archive_entry_size(entry);
        const bool allow_symlink = symlink && (action != Action::extract || opt.symlinks);
        if (symlink && !allow_symlink)
            throw std::runtime_error(
                "unsupported tar member type: symbolic link (pass --symlinks to restore safe relative symlinks)");
        if ((!directory && type != AE_IFREG && !allow_symlink) ||
            (!symlink && archive_entry_symlink(entry)) ||
            archive_entry_hardlink(entry) || archive_entry_sparse_count(entry) ||
            size < 0 || ((directory || symlink) && size != 0))
            throw std::runtime_error("unsupported tar member type");
        const char *name = archive_entry_pathname_utf8(entry);
        if (!name) throw std::runtime_error("invalid UTF-8 tar pathname");
        const auto raw_relative = pathname(name, directory);
        const auto raw_member = archive_name(raw_relative);

        std::string link_target;
        if (symlink) {
            const char *lt = archive_entry_symlink_utf8(entry);
            if (!lt) lt = archive_entry_symlink(entry);
            if (!lt || !safe_symlink_target(raw_relative, lt))
                throw std::runtime_error("unsafe symbolic link target in archive: " + raw_member);
            link_target = lt;
            if (!raw_symlinks.emplace(raw_member, link_target).second)
                throw std::runtime_error("duplicate symbolic link path in archive: " + raw_member);
        }

        // Apply --strip-components and --include / --exclude filters.
        fs::path relative;
        bool selected = true;
        if (action != Action::test) {
            if (is_excluded(opt, raw_member) ||
                (!opt.includes.empty() && !directory && !is_included(opt, raw_member)) ||
                (!opt.includes.empty() && directory && !is_included(opt, raw_member))) {
                selected = false;
            }
            if (selected && !strip_path(raw_relative, opt.strip_components, relative)) {
                selected = false;
            }
            if (selected && symlink && !safe_symlink_target(relative, link_target)) {
                throw std::runtime_error("unsafe symbolic link target after --strip-components: " + raw_member);
            }
        } else {
            relative = raw_relative;
        }

        const auto member = selected ? archive_name(relative) : raw_member;
        if (selected && symlink) {
            if (!selected_symlinks.emplace(member, link_target).second)
                throw std::runtime_error("duplicate symbolic link path in archive: " + member);
        }
        RestoredFile output(member);
        if (selected && action == Action::list) {
            std::string line;
            if (opt.json) {
                if (!json_first) line += ",\n";
                json_first = false;
                const char *tstr = directory ? "dir" : (symlink ? "symlink" : "file");
                char mode_buf[16];
                std::snprintf(mode_buf, sizeof(mode_buf), "%04o",
                              unsigned(archive_entry_perm(entry) & 0777));
                line += "    {\"path\":\"" + fg_cli::json_escape(member) + "\",\"type\":\"" + tstr +
                        "\",\"size\":" + std::to_string(static_cast<long long>(size)) +
                        ",\"mode\":\"" + mode_buf + "\",\"mtime\":" +
                        std::to_string(static_cast<long long>(archive_entry_mtime(entry)));
                if (symlink) line += ",\"target\":\"" + fg_cli::json_escape(link_target) + "\"";
                line += "}";
            } else if (opt.verbose_list) {
                char buf[64];
                const auto mstr = format_mode(unsigned(type), unsigned(archive_entry_perm(entry) & 0777));
                const auto tstr = format_utc_time(static_cast<int64_t>(archive_entry_mtime(entry)));
                std::snprintf(buf, sizeof(buf), "%s %12lld %s ", mstr.c_str(),
                              static_cast<long long>(size), tstr.c_str());
                line = std::string(buf);
                if (directory) {
                    line += list_style.accent + member + "/" + list_style.reset;
                } else {
                    line += member;
                    if (symlink)
                        line += " " + std::string(list_style.dim) + list_glyphs.arrow + " " +
                                link_target + list_style.reset;
                }
                line += "\n";
            } else {
                char field[32];
                std::snprintf(field, sizeof field, "%12lld ", static_cast<long long>(size));
                line = field;
                if (directory) {
                    line += list_style.accent + member + "/" + list_style.reset;
                } else {
                    line += member;
                    if (symlink)
                        line += " " + std::string(list_style.dim) + list_glyphs.arrow + " " +
                                link_target + list_style.reset;
                }
                line += "\n";
            }
            if (list_writer(list_output, line.data(), line.size()) != FG_OK)
                throw ArchiveWriteError("cannot write archive listing");
        }
        if (selected && disk) {
            const auto target = staging / relative;
            std::error_code error;
            const auto existing = fs::symlink_status(target, error);
            if (error && error != std::errc::no_such_file_or_directory)
                throw ArchiveWriteError("cannot inspect archive member " + member + ": " + error.message());
            const bool existing_directory = directory && fs::is_directory(existing) && ordinary(target, existing);
            if (fs::exists(existing) && !existing_directory)
                throw std::runtime_error("archive member conflicts with a previous path: " + member);
            if (symlink) {
                const auto parent = target.parent_path();
                auto existing_p = parent;
                while (existing_p != existing_p.root_path() &&
                       fs::symlink_status(existing_p, error).type() == fs::file_type::not_found)
                    existing_p = existing_p.parent_path();
                const bool safe_parent = !error && safe_ancestors(existing_p, error);
                if (safe_parent && existing_p != parent) fs::create_directories(parent, error);
                if (!safe_parent || error)
                    throw ArchiveWriteError("cannot prepare parent of symbolic link " + member +
                                            (error ? ": " + error.message() : ""));
#ifdef _WIN32
                // Defer Windows symlink creation until all directories exist so
                // directory targets get proper directory symlinks (CreateSymbolicLinkW).
                deferred_win_symlinks.push_back({target, link_target, member});
#else
                if (::symlink(link_target.c_str(), target.c_str()) != 0)
                    throw ArchiveWriteError("cannot create symbolic link " + member + ": " +
                                            std::error_code(errno, std::generic_category()).message());
#endif
            } else if (!directory) {
                output.open(target);
            } else {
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
            if (selected && !directory && !symlink) {
                if (disk) output.write(chunk, length);
                else if (action == Action::extract && opt.to_stdout) {
                    if (list_writer(list_output, chunk, length) != FG_OK)
                        throw ArchiveWriteError("cannot write extracted member to stdout");
                }
            }
            consumed += static_cast<la_int64_t>(length);
        }
        if (consumed != size) throw std::runtime_error("incomplete tar member");
        if (selected && disk && !symlink) {
            if (directory) require_disk(disk.get(), archive_write_finish_entry(disk.get()));
            else output.finish(entry, opt.sync_output);
        }
        if (selected) {
            ++stats.members;
            stats.total_bytes += static_cast<uint64_t>(size);
        } else {
            ++stats.skipped;
        }
    }
    if (action == Action::test || opt.strip_components == 0)
        verify_symlink_chains(raw_symlinks);
    if (action != Action::test)
        verify_symlink_chains(selected_symlinks);
#ifdef _WIN32
    if (disk) {
        for (const auto &s : deferred_win_symlinks) {
            std::error_code error;
            const auto existing = fs::symlink_status(s.target, error);
            if (error && error != std::errc::no_such_file_or_directory)
                throw ArchiveWriteError("cannot inspect archive member " + s.member + ": " + error.message());
            if (fs::exists(existing))
                throw std::runtime_error("archive member conflicts with a previous path: " + s.member);
            // Follow any forward-referenced intra-archive symlink chain so
            // link1 -> link2 -> dir gets created as a directory symlink too.
            fs::path cur = s.target.lexically_relative(staging);
            fs::path resolved = (s.target.parent_path() / fs::u8path(s.link_target)).lexically_normal();
            for (unsigned hop = 0; hop < 32; ++hop) {
                const auto rel_target = resolved.lexically_relative(staging).lexically_normal();
                if (rel_target.empty()) break;
                const auto key = archive_name(rel_target);
                const auto it = selected_symlinks.find(key);
                if (it == selected_symlinks.end()) break;
                resolved = (resolved.parent_path() / fs::u8path(it->second)).lexically_normal();
            }
            (void)cur;
            const auto target_st = fs::status(resolved, error);
            const bool is_dir_target = !error && fs::is_directory(target_st);
            error.clear();
            if (is_dir_target)
                fs::create_directory_symlink(fs::u8path(s.link_target), s.target, error);
            else
                fs::create_symlink(fs::u8path(s.link_target), s.target, error);
            if (error)
                throw ArchiveWriteError("cannot create symbolic link " + s.member + ": " + error.message());
        }
    }
#endif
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
    if (disk) {
        require_disk(disk.get(), archive_write_close(disk.get()));
#ifndef _WIN32
        if (opt.sync_output) sync_extracted_tree(staging);
#endif
    }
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

bool safe_raw_ancestors(const fs::path &path, std::error_code &error) {
    auto raw = fs::absolute(path, error);
    if (error) return false;
    while (raw.has_relative_path() && raw.filename().empty())
        raw = raw.parent_path();
    const auto final_name = raw.filename();
    const bool check_self = final_name.empty() || final_name == "." || final_name == "..";
    const fs::path cur = check_self ? raw : raw.parent_path();
    const fs::path root_name = cur.root_name();
    fs::path prefix;
    bool first = true;
    for (const auto &part : cur) {
        prefix = first ? part : (prefix / part);
        first = false;
        if (!root_name.empty() && prefix == root_name) continue;
        const auto status = fs::symlink_status(prefix, error);
        if (error || !fs::is_directory(status) || !ordinary(prefix, status)) return false;
    }
    return !first;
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
                 bool &codec_failed, const Options &options, Stats *stats_out) {
    codec_failed = false;
    auto result = writer(user, signature, sizeof signature);
    if (result != FG_OK) return result;
    TarInput pipe;
    Stats local_stats{};
    PipeWorker worker(pipe, FG_IO_ERROR, [&] {
        encode_tar(pipe, inputs, options, local_stats);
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
    if (stats_out) *stats_out = local_stats;
    return result;
}

fg_status read(const Decompressor &decompressor, fg_read_fn reader, void *user,
               Action action,
               const fs::path &staging, std::string &error,
               fg_write_fn writer, void *output, const Options &options, Stats *stats_out) {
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
        return decompressor.run(decompressor.ctx, replay, discard, &state);
    }
    Pipe pipe;
    Stats local_stats{};
    PipeWorker worker(pipe, FG_BAD_DATA, [&] {
        decode_tar(pipe, action, staging, writer, output, options, local_stats);
    });
    struct Context { Pipe *pipe; fg_read_fn read; void *user; } state{&pipe, reader, user};
    auto source = [](void *opaque, void *dst, size_t cap, size_t *count) {
        auto &ctx = *static_cast<Context *>(opaque);
        return ctx.read(ctx.user, dst, cap, count);
    };
    auto target = [](void *opaque, const void *data, size_t size) {
        return Pipe::push(static_cast<Context *>(opaque)->pipe, data, size);
    };
    auto result = decompressor.run(decompressor.ctx, source, target, &state);
    const bool failed = worker.join(result, error);
    if (stats_out) *stats_out = local_stats;
    return failed && (result == FG_OK || worker.failure_status(FG_BAD_DATA) == FG_NO_MEMORY)
        ? worker.failure_status(FG_BAD_DATA)
        : result;
}
}
