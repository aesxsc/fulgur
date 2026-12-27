#pragma once

#include "source_file.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <system_error>
#include <utility>

#ifndef _WIN32
#include <sys/types.h>
#endif

namespace fg_cli {

std::error_code stdio_error();

FILE *open_input(const std::filesystem::path &path);
FILE *open_new_output(const std::filesystem::path &path);

#ifdef _WIN32
struct FileIdentity {
    uint64_t volume = 0;
    std::array<unsigned char, 16> index{};
    bool extended = false;

    bool operator<(const FileIdentity &other) const {
        if (volume != other.volume) return volume < other.volume;
        if (extended != other.extended) return extended < other.extended;
        return index < other.index;
    }
    bool operator==(const FileIdentity &other) const {
        return volume == other.volume && extended == other.extended && index == other.index;
    }
};
#else
using FileIdentity = std::pair<dev_t, ino_t>;
#endif

std::optional<FileIdentity> file_identity(const std::filesystem::path &path);
std::optional<FileIdentity> file_identity_fd(FILE *stream);
std::optional<FileIdentity> file_identity_nofollow(const std::filesystem::path &path);
bool input_matches_file(FILE *stream, const std::filesystem::path &path);

struct CloseFile {
#ifndef _WIN32
    // A caller-supplied stdio buffer must live through fclose, even when
    // archive detection transfers ownership to the extraction path.
    std::unique_ptr<char[]> buffer;
#endif
    void operator()(FILE *file) const noexcept { std::fclose(file); }
};
using OpenFile = std::unique_ptr<FILE, CloseFile>;

OpenFile open_decode_input(const std::filesystem::path &path);

class Staging {
    const bool directory;

public:
    explicit Staging(bool directory) : directory(directory) {}
    Staging(const Staging &) = delete;
    Staging &operator=(const Staging &) = delete;

    std::filesystem::path path;
    bool owned = false;

    ~Staging();
};

FILE *create_staged_output(const std::filesystem::path &target, std::filesystem::path &temp);
std::filesystem::path executable_path();

// Best-effort preservation of single-file permissions (stripping setuid/setgid/sticky)
// and access/modification timestamps on an open staged output descriptor before flush/publish.
std::error_code apply_source_metadata(FILE *output, const SourceFileInfo &source);

// Apply single-file permissions and timestamps to a closed staged output path right
// before publication so verification reads never disturb atime. With sync_after,
// propagate metadata/fsync failures so --rm and --sync keep the original intact.
std::error_code apply_staged_path_metadata(const std::filesystem::path &staged,
                                           const SourceFileInfo &source,
                                           bool sync_after,
                                           const std::optional<FileIdentity> &expected_id);

std::error_code sync_staged_output(FILE *output);
#ifndef _WIN32
std::error_code sync_output_directory(const std::filesystem::path &target);
#endif
std::error_code rename_output(const std::filesystem::path &from, const std::filesystem::path &to,
                              bool force, bool write_through = false);
std::error_code publish_file(Staging &from, const std::filesystem::path &to,
                             bool force, bool write_through);
bool rewind_staged_output(FILE *output);

} // namespace fg_cli
