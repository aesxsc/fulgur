#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace {

constexpr wchar_t environment_key[] = L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment";
constexpr wchar_t ownership_key[] = L"SOFTWARE\\Fulgur Installer PATH";
constexpr DWORD max_path_chars = 32767; // Includes the terminating NUL.

struct RegistryKey {
    HKEY handle = nullptr;
    ~RegistryKey() { if (handle) RegCloseKey(handle); }
};

struct PathValue {
    DWORD type = REG_NONE;
    std::wstring text;
};

bool read_path(HKEY key, PathValue& path) {
    DWORD type = 0;
    DWORD bytes = 0;
    LSTATUS status = RegQueryValueExW(key, L"Path", nullptr, &type, nullptr, &bytes);
    if (status == ERROR_FILE_NOT_FOUND) {
        path = {};
        return true;
    }
    if (status != ERROR_SUCCESS || (type != REG_SZ && type != REG_EXPAND_SZ) ||
        bytes < sizeof(wchar_t) || bytes % sizeof(wchar_t) || bytes > max_path_chars * sizeof(wchar_t)) {
        return false;
    }

    std::wstring text(bytes / sizeof(wchar_t), L'\0');
    status = RegQueryValueExW(key, L"Path", nullptr, &type,
                              reinterpret_cast<BYTE*>(text.data()), &bytes);
    if (status != ERROR_SUCCESS || (type != REG_SZ && type != REG_EXPAND_SZ) ||
        bytes < sizeof(wchar_t) || bytes % sizeof(wchar_t)) {
        return false;
    }
    text.resize(bytes / sizeof(wchar_t));
    if (text.find(L'\0') != text.size() - 1) return false;
    text.pop_back();
    path = {type, std::move(text)};
    return true;
}

bool replace_path(HKEY key, const PathValue& before, const PathValue& after) {
    PathValue current;
    if (!read_path(key, current) || current.type != before.type || current.text != before.text) {
        return false;
    }
    if (after.type == REG_NONE) return RegDeleteValueW(key, L"Path") == ERROR_SUCCESS;
    return RegSetValueExW(key, L"Path", 0, after.type,
                         reinterpret_cast<const BYTE*>(after.text.c_str()),
                         static_cast<DWORD>((after.text.size() + 1) * sizeof(wchar_t))) == ERROR_SUCCESS;
}

std::wstring comparable_path(std::wstring_view entry) {
    const size_t first = entry.find_first_not_of(L" \t");
    if (first == std::wstring_view::npos) return {};
    entry = entry.substr(first, entry.find_last_not_of(L" \t") - first + 1);
    if (entry.size() >= 2 && entry.front() == L'"' && entry.back() == L'"') {
        entry = entry.substr(1, entry.size() - 2);
    }
    while (!entry.empty() && (entry.back() == L'\\' || entry.back() == L'/')) entry.remove_suffix(1);
    std::wstring result(entry);
    std::replace(result.begin(), result.end(), L'/', L'\\');
    return result;
}

template <typename Match>
size_t find_entry(std::wstring_view path, size_t start, Match matches) {
    while (start < path.size()) {
        const size_t end = path.find(L';', start);
        if (matches(path.substr(start, end == path.npos ? end : end - start))) return start;
        if (end == path.npos) break;
        start = end + 1;
    }
    return path.npos;
}

bool contains_destination(std::wstring_view path, const std::wstring& destination) {
    const std::wstring target = comparable_path(destination);
    const auto matches = [&](std::wstring_view entry) {
        const std::wstring candidate = comparable_path(entry);
        return candidate.size() == target.size() &&
               CompareStringOrdinal(candidate.c_str(), -1, target.c_str(), -1, TRUE) == CSTR_EQUAL;
    };
    return find_entry(path, 0, matches) != path.npos;
}

std::optional<std::wstring> expand_path(const std::wstring& path) {
    const DWORD chars = ExpandEnvironmentStringsW(path.c_str(), nullptr, 0);
    if (!chars || chars > max_path_chars) return std::nullopt;
    std::wstring expanded(chars, L'\0');
    const DWORD written = ExpandEnvironmentStringsW(path.c_str(), expanded.data(), chars);
    if (!written || written > chars) return std::nullopt;
    expanded.resize(written - 1);
    return expanded;
}

DWORD WINAPI broadcast_environment_change(void*) {
    SendMessageTimeoutW(HWND_BROADCAST, WM_SETTINGCHANGE, 0, reinterpret_cast<LPARAM>(L"Environment"),
                        SMTO_ABORTIFHUNG, 100, nullptr);
    return 0;
}

void notify_shell() {
    // A broadcast timeout applies to each top-level window. Bound the whole wait here.
    HANDLE thread = CreateThread(nullptr, 0, broadcast_environment_change, nullptr, 0, nullptr);
    if (thread) {
        WaitForSingleObject(thread, 750);
        CloseHandle(thread);
    }
}

bool add_destination(HKEY environment, const PathValue& before, const std::wstring& destination) {
    if (contains_destination(before.text, destination)) return true;
    PathValue after = before;
    if (after.type == REG_NONE) after.type = REG_EXPAND_SZ;
    if (!after.text.empty()) after.text.push_back(L';');
    after.text.append(destination);
    if (after.text.size() >= max_path_chars) return false;
    if (before.type == REG_EXPAND_SZ && before.text.find(L'%') != before.text.npos) {
        const auto expanded = expand_path(before.text);
        if (!expanded) return false;
        if (contains_destination(*expanded, destination)) return true;
        if (expanded->size() + (after.text.size() - before.text.size()) >= max_path_chars) return false;
    }

    RegistryKey ownership;
    if (RegCreateKeyExW(HKEY_LOCAL_MACHINE, ownership_key, 0, nullptr, 0,
                        KEY_SET_VALUE | KEY_WOW64_64KEY, nullptr, &ownership.handle, nullptr) != ERROR_SUCCESS ||
        !replace_path(environment, before, after)) {
        return false;
    }
    const DWORD path_was_missing = before.type == REG_NONE;
    if (RegSetValueExW(ownership.handle, destination.c_str(), 0, REG_DWORD,
                       reinterpret_cast<const BYTE*>(&path_was_missing), sizeof(path_was_missing)) != ERROR_SUCCESS) {
        replace_path(environment, after, before);
        return false;
    }
    notify_shell();
    return true;
}

bool remove_destination(HKEY environment, const PathValue& before, const std::wstring& destination) {
    RegistryKey ownership;
    LSTATUS status = RegOpenKeyExW(HKEY_LOCAL_MACHINE, ownership_key, 0,
                                   KEY_QUERY_VALUE | KEY_SET_VALUE | KEY_WOW64_64KEY, &ownership.handle);
    if (status == ERROR_FILE_NOT_FOUND) return true;
    if (status != ERROR_SUCCESS) return false;
    DWORD path_was_missing = 0;
    DWORD bytes = sizeof(path_was_missing);
    DWORD type = 0;
    status = RegQueryValueExW(ownership.handle, destination.c_str(), nullptr, &type,
                              reinterpret_cast<BYTE*>(&path_was_missing), &bytes);
    if (status == ERROR_FILE_NOT_FOUND) return true;
    if (status != ERROR_SUCCESS || type != REG_DWORD || bytes != sizeof(path_was_missing)) return false;

    const auto matches = [&](std::wstring_view entry) { return entry == destination; };
    const size_t start = find_entry(before.text, 0, matches);
    if (start != before.text.npos) {
        const size_t end = start + destination.size();
        // An identical second entry makes ownership ambiguous.
        if (end < before.text.size() && find_entry(before.text, end + 1, matches) != before.text.npos) {
            return false;
        }
        PathValue after = before;
        if (end < before.text.size()) {
            after.text.erase(start, destination.size() + 1);
        } else {
            after.text.erase(start == 0 ? 0 : start - 1);
        }
        if (after.text.empty() && path_was_missing && before.type == REG_EXPAND_SZ &&
            before.text == destination) {
            after.type = REG_NONE;
        }
        if (!replace_path(environment, before, after)) return false;
        notify_shell();
    }
    return RegDeleteValueW(ownership.handle, destination.c_str()) == ERROR_SUCCESS;
}

bool update_path(const std::wstring& destination, bool install) {
    if (destination.empty() || destination.find_first_of(L";%\"") != destination.npos) return false;
    RegistryKey environment;
    PathValue before;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, environment_key, 0, KEY_QUERY_VALUE | KEY_SET_VALUE,
                      &environment.handle) != ERROR_SUCCESS || !read_path(environment.handle, before)) {
        return false;
    }
    return install ? add_destination(environment.handle, before, destination)
                   : remove_destination(environment.handle, before, destination);
}

} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    int argc = 0;
    LPWSTR* args = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!args) return 1;
    const std::wstring_view action = argc == 3 ? args[1] : L"";
    bool success = false;
    if (action == L"add" || action == L"remove") {
        HANDLE mutex = CreateMutexW(nullptr, FALSE, L"Global\\FulgurInstallerPath");
        if (mutex) {
            const DWORD wait = WaitForSingleObject(mutex, 1000);
            if (wait == WAIT_OBJECT_0 || wait == WAIT_ABANDONED) {
                success = update_path(args[2], action == L"add");
                ReleaseMutex(mutex);
            }
            CloseHandle(mutex);
        }
    }
    LocalFree(args);
    return success ? 0 : 1;
}
