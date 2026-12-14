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

constexpr size_t magic_size = 4;
bool has_magic(const unsigned char *header, size_t size);
fg_status create(const std::vector<std::filesystem::path> &inputs, const Compression &compression,
                 fg_write_fn writer, void *user, uint64_t &tar_bytes, std::string &error,
                 bool &codec_failed);
fg_status read(decltype(&fg_decompress_stream) decompress, fg_read_fn reader, void *user,
               Action action,
               const std::filesystem::path &staging, std::string &error,
               fg_write_fn writer, void *output);
bool safe_ancestors(const std::filesystem::path &path, std::error_code &error);
bool create_staging(const std::filesystem::path &path, std::error_code &error);
bool contains(const std::filesystem::path &root, const std::filesystem::path &path);

}
