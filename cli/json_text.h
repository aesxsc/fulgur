#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace fg_cli {

inline std::string json_escape(std::string_view text) {
    constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(text.size());
    for (std::size_t pos = 0; pos < text.size();) {
        const auto lead = static_cast<unsigned char>(text[pos]);
        if (lead < 0x80) {
            switch (lead) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (lead < 0x20) {
                        out += "\\u00";
                        out += hex[lead >> 4];
                        out += hex[lead & 0xf];
                    } else {
                        out += text[pos];
                    }
            }
            ++pos;
            continue;
        }

        // POSIX filenames can contain arbitrary bytes. Replace ill-formed
        // UTF-8 only in the JSON representation, leaving the actual paths alone.
        std::size_t width = 0;
        if (lead >= 0xc2 && lead <= 0xdf) width = 2;
        else if (lead >= 0xe0 && lead <= 0xef) width = 3;
        else if (lead >= 0xf0 && lead <= 0xf4) width = 4;
        bool valid = width && width <= text.size() - pos;
        if (valid) {
            const auto second = static_cast<unsigned char>(text[pos + 1]);
            const unsigned lower = lead == 0xe0 ? 0xa0 : lead == 0xf0 ? 0x90 : 0x80;
            const unsigned upper = lead == 0xed ? 0x9f : lead == 0xf4 ? 0x8f : 0xbf;
            valid = second >= lower && second <= upper;
            for (std::size_t i = 2; i < width && valid; ++i) {
                const auto next = static_cast<unsigned char>(text[pos + i]);
                valid = next >= 0x80 && next <= 0xbf;
            }
        }
        if (valid) {
            out.append(text.substr(pos, width));
            pos += width;
        } else {
            out += "\\ufffd";
            ++pos;
        }
    }
    return out;
}

}
