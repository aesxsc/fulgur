#pragma once

#include "fulgur.h"
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace fg_archive {

enum class Action { extract, list, test };

struct Compression {
    fg_status (*select)(void *user, bool small, fg_encoder *&encoder);
    void *user;
    size_t software_limit;
    fg_status (*encode)(void *user, fg_encoder *encoder, fg_read_fn reader,
                        fg_write_fn writer, void *io);
    void *encode_context;
};

struct Decompressor {
    fg_status (*run)(void *ctx, fg_read_fn reader, fg_write_fn writer, void *io);
    void *ctx;
};

struct Options {
    std::vector<std::string> includes;
    std::vector<std::string> excludes;
    unsigned strip_components = 0;
    bool to_stdout = false;
    bool symlinks = false;
    bool dereference = false;
    bool verbose_list = false;
    bool json = false;
    bool quiet = false;
    bool sync_output = false;
    std::string color = "auto";
};

struct Stats {
    uint64_t members = 0;
    uint64_t total_bytes = 0;
    uint64_t skipped = 0;
};

constexpr size_t magic_size = 4;
bool has_magic(const unsigned char *header, size_t size);
fg_status create(const std::vector<std::filesystem::path> &inputs, const Compression &compression,
                 fg_write_fn writer, void *user, uint64_t &tar_bytes, std::string &error,
                 bool &codec_failed, const Options &options = {}, Stats *stats = nullptr);
fg_status read(const Decompressor &decompressor, fg_read_fn reader, void *user,
               Action action, const std::filesystem::path &staging, std::string &error,
               fg_write_fn writer, void *output, const Options &options = {},
               Stats *stats = nullptr);
bool safe_ancestors(const std::filesystem::path &path, std::error_code &error);
bool safe_raw_ancestors(const std::filesystem::path &path, std::error_code &error);
bool create_staging(const std::filesystem::path &path, std::error_code &error);
bool contains(const std::filesystem::path &root, const std::filesystem::path &path);

}
