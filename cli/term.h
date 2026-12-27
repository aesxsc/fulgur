#pragma once

#include <algorithm>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <langinfo.h>
#include <sys/ioctl.h>
#include <unistd.h>
#ifdef __linux__
#include <termios.h>
#endif
#endif

namespace fg_term {

enum class Tier { plain, ansi16, truecolor };

struct Caps {
    Tier color = Tier::plain;
    bool tty = false;
    bool utf8 = false;
    bool progress = false;
    unsigned columns = 80;
};

struct Style {
    const char *accent = "";
    const char *bold = "";
    const char *dim = "";
    const char *ok = "";
    const char *warn = "";
    const char *error = "";
    const char *reset = "";
};

struct Glyphs {
    const char *ok = "ok";
    const char *fail = "FAIL";
    const char *arrow = "->";
    const char *dot = "-";
    const char *bar_full = "#";
    const char *bar_empty = ".";
    const char *ellipsis = "...";
};

inline bool fd_tty(int fd) {
#ifdef _WIN32
    return _isatty(fd) != 0;
#else
    return isatty(fd) != 0;
#endif
}

inline bool stream_tty(FILE *stream) {
    if (!stream) return false;
#ifdef _WIN32
    const int fd = _fileno(stream);
#else
    const int fd = fileno(stream);
#endif
    return fd >= 0 && fd_tty(fd);
}

inline bool nonempty_env(const char *name) {
    const char *value = std::getenv(name);
    return value && *value;
}

inline bool enable_vt(FILE *stream) {
#ifdef _WIN32
    if (!stream_tty(stream)) return false;
    const HANDLE handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stream)));
    DWORD mode = 0;
    if (!GetConsoleMode(handle, &mode)) return false;
    if (mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) return true;
    return SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
#else
    (void)stream;
    return true;
#endif
}

inline unsigned detect_columns(FILE *stream) {
    unsigned raw = 0;
#ifdef _WIN32
    if (stream) {
        const HANDLE handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stream)));
        CONSOLE_SCREEN_BUFFER_INFO info{};
        if (GetConsoleScreenBufferInfo(handle, &info))
            raw = static_cast<unsigned>(info.srWindow.Right - info.srWindow.Left + 1);
    }
#else
    if (stream) {
        const int fd = fileno(stream);
        winsize ws{};
        if (fd >= 0 && ioctl(fd, TIOCGWINSZ, &ws) == 0 && ws.ws_col) raw = ws.ws_col;
    }
#endif
    if (!raw) {
        if (const char *columns = std::getenv("COLUMNS")) {
            char *end = nullptr;
            const long value = std::strtol(columns, &end, 10);
            if (end != columns && value > 0) raw = static_cast<unsigned>(std::min(value, 100000L));
        }
    }
    if (!raw) raw = 80;
    return std::clamp(raw, 20u, 160u);
}

inline bool detect_utf8() {
    if (nonempty_env("FULGUR_ASCII")) return false;
#ifdef _WIN32
    return GetConsoleOutputCP() == 65001;
#else
    std::setlocale(LC_CTYPE, "");
    const char *codeset = nl_langinfo(CODESET);
    if (!codeset) return false;
    if (std::strcmp(codeset, "UTF-8") && std::strcmp(codeset, "utf-8") &&
        std::strcmp(codeset, "UTF8") && std::strcmp(codeset, "utf8"))
        return false;
    const char *term = std::getenv("TERM");
    return !(term && !std::strcmp(term, "linux"));
#endif
}

inline Caps detect(FILE *stream, std::string_view color_flag, bool quiet, bool json,
                   bool binary_stdout = false) {
    Caps caps;
    caps.tty = stream_tty(stream);
    caps.utf8 = !(quiet || json) && detect_utf8();
    caps.columns = detect_columns(stream);

    const char *term = std::getenv("TERM");
    const bool dumb = term && !std::strcmp(term, "dumb");
    const char *no_color = std::getenv("NO_COLOR");
    const bool color_allowed = !quiet && !json && !binary_stdout;

    bool enabled = false;
    if (color_allowed && color_flag != "never") {
        if (color_flag == "always") {
            enabled = true;
        } else if (nonempty_env("CLICOLOR_FORCE") || nonempty_env("FORCE_COLOR")) {
            enabled = true;
        } else if (caps.tty && !(no_color && *no_color) && !dumb) {
            enabled = enable_vt(stream);
        }
    }
    if (enabled) {
        if (color_flag == "always" || nonempty_env("CLICOLOR_FORCE") ||
            nonempty_env("FORCE_COLOR")) {
            if (caps.tty) enable_vt(stream);
        }
        const char *colorterm = std::getenv("COLORTERM");
        if ((colorterm && (!std::strcmp(colorterm, "truecolor") ||
                           !std::strcmp(colorterm, "24bit")))
#ifdef _WIN32
            || nonempty_env("WT_SESSION")
#endif
        )
            caps.color = Tier::truecolor;
        else
            caps.color = Tier::ansi16;
    } else {
        caps.color = Tier::plain;
    }

    caps.progress = caps.tty && !dumb && !quiet && !json;
    return caps;
}

inline Style style(const Caps &caps) {
    if (caps.color == Tier::ansi16)
        return {"\033[95m", "\033[1m", "\033[2m", "\033[32m", "\033[33m",
                "\033[1;31m", "\033[0m"};
    if (caps.color == Tier::truecolor)
        return {"\033[38;2;157;133;255m", "\033[1m", "\033[2m",
                "\033[38;2;74;222;128m", "\033[38;2;242;169;59m",
                "\033[1;38;2;248;113;113m", "\033[0m"};
    return {};
}

inline Glyphs glyphs(const Caps &caps) {
    if (caps.utf8 && caps.tty)
        return {"\xe2\x9c\x93", "\xe2\x9c\x97", "\xe2\x86\x92", "\xc2\xb7",
                "\xe2\x94\x81", "\xe2\x94\x80", "\xe2\x80\xa6"};
    return {};
}

inline bool unicode_glyphs(const Glyphs &g) {
    return static_cast<unsigned char>(g.arrow[0]) >= 0x80;
}

inline std::string comma_uint(uint64_t value) {
    const std::string digits = std::to_string(value);
    std::string out;
    out.reserve(digits.size() + digits.size() / 3);
    const size_t first = digits.size() % 3 ? digits.size() % 3 : 3;
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i >= first && (i - first) % 3 == 0) out.push_back(',');
        out.push_back(digits[i]);
    }
    return out;
}

} // namespace fg_term
