#pragma once
#include <atomic>
#include <string>
#include <vector>

namespace fg_bench {
int run(const std::vector<std::string> &args, const std::atomic<int> &stop);
}
