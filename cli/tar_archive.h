#pragma once

#include "fulgur.h"
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace fg_archive {

enum class Action { extract, list, test };

bool has_signature(const std::filesystem::path &source);
fg_status create(fg_encoder *encoder, const std::vector<std::filesystem::path> &inputs,
                 fg_write_fn writer, void *user, bool pipelined, uint64_t &tar_bytes, std::string &error);
fg_status read(fg_read_fn reader, void *user, Action action,
               const std::filesystem::path &staging, std::string &error);
bool safe_ancestors(const std::filesystem::path &path, std::error_code &error);
bool create_staging(const std::filesystem::path &path, std::error_code &error);
bool publish_staging(const std::filesystem::path &staging, const std::filesystem::path &destination,
                     std::error_code &error);
bool contains(const std::filesystem::path &root, const std::filesystem::path &path);

}
