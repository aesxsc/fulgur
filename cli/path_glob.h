#pragma once

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

namespace fg_cli {

inline bool match_glob_exact(std::string_view pat, std::string_view str) {
    const size_t m = pat.size(), n = str.size();
    std::vector<unsigned char> prev(n + 1, 0), curr(n + 1, 0);
    prev[0] = 1;
    size_t i = 0;
    while (i < m) {
        std::fill(curr.begin(), curr.end(), 0);
        if (pat[i] == '*' && i + 1 < m && pat[i + 1] == '*') {
            // '**' matches zero or more of any character (including '/').
            // Collapse consecutive '*' and optional trailing '/' if preceded by start or '/'.
            const bool can_skip_slash = (i == 0 || pat[i - 1] == '/');
            while (i < m && pat[i] == '*') ++i;
            bool run = false;
            for (size_t j = 0; j <= n; ++j) {
                if (prev[j]) run = true;
                if (run) curr[j] = 1;
            }
            if (can_skip_slash && i < m && pat[i] == '/') {
                // Consume a slash after one or more components, or skip zero directories.
                bool seen = false;
                for (size_t j = 0; j <= n; ++j) {
                    if (prev[j]) {
                        curr[j] = 1;
                        seen = true;
                    } else if (seen && j > 0 && str[j - 1] == '/') {
                        curr[j] = 1;
                    }
                }
                ++i;
            }
        } else if (pat[i] == '*') {
            // '*' matches zero or more non-'/' characters.
            bool run = false;
            for (size_t j = 0; j <= n; ++j) {
                if (j > 0 && str[j - 1] == '/') run = false;
                if (prev[j]) run = true;
                if (run) curr[j] = 1;
            }
            ++i;
        } else if (pat[i] == '?') {
            for (size_t j = 1; j <= n; ++j) {
                if (prev[j - 1] && str[j - 1] != '/') curr[j] = 1;
            }
            ++i;
        } else {
            const char c = pat[i];
            for (size_t j = 1; j <= n; ++j) {
                if (prev[j - 1] && str[j - 1] == c) curr[j] = 1;
            }
            ++i;
        }
        prev.swap(curr);
    }
    return prev[n] != 0;
}

inline bool glob_match(std::string_view pattern, std::string_view path) {
    if (match_glob_exact(pattern, path)) return true;
    // If pattern contains no '/', also match against basename (like tar --exclude='*.o').
    if (pattern.find('/') == std::string_view::npos) {
        const size_t slash = path.rfind('/');
        if (slash != std::string_view::npos) {
            return match_glob_exact(pattern, path.substr(slash + 1));
        }
    }
    return false;
}

inline bool match_any(const std::vector<std::string> &patterns, std::string_view path) {
    for (const auto &pat : patterns) {
        if (glob_match(pat, path)) return true;
    }
    return false;
}

}
