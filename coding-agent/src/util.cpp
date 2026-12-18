#include <pi/coding/util.hpp>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>

#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace pi {
namespace coding {

namespace {

std::string envOrEmpty(const char* name) {
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string();
}

}  // namespace

std::string expandTilde(const std::string& path) {
    if (path.empty()) return path;
    if (path == "~") return homeDir();
    if (path.size() >= 2 && path[0] == '~' && path[1] == '/') {
        return homeDir() + path.substr(1);
    }
    return path;
}

std::string homeDir() {
    const std::string home = envOrEmpty("HOME");
    return home.empty() ? std::string("/") : home;
}

std::string agentDir() {
    const std::string envDir = envOrEmpty("PI_CODING_AGENT_DIR");
    if (!envDir.empty()) return expandTilde(envDir);
    return homeDir() + "/.pi/agent";
}

std::string sessionsDir() { return agentDir() + "/sessions"; }

std::string defaultSessionDir(const std::string& cwd) {
    std::string resolved = resolvePath(cwd, currentDir());
    std::string safe;
    size_t start = 0;
    if (!resolved.empty() && (resolved[0] == '/' || resolved[0] == '\\')) start = 1;
    for (size_t i = start; i < resolved.size(); ++i) {
        const char c = resolved[i];
        safe += (c == '/' || c == '\\' || c == ':') ? '-' : c;
    }
    return sessionsDir() + "/--" + safe + "--";
}

std::string currentDir() {
    char buffer[4096];
    if (::getcwd(buffer, sizeof(buffer))) return std::string(buffer);
    return ".";
}

std::string joinPath(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    if (b[0] == '/') return b;
    if (a[a.size() - 1] == '/') return a + b;
    return a + "/" + b;
}

std::string dirname(const std::string& path) {
    size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

std::string basename(const std::string& path) {
    size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return path;
    return path.substr(slash + 1);
}

static std::string normalizePathText(const std::string& path) {
    std::vector<std::string> parts;
    size_t i = 0;
    bool absolute = !path.empty() && path[0] == '/';
    while (i < path.size()) {
        while (i < path.size() && path[i] == '/') ++i;
        if (i >= path.size()) break;
        size_t start = i;
        while (i < path.size() && path[i] != '/') ++i;
        std::string part = path.substr(start, i - start);
        if (part == ".") continue;
        if (part == "..") {
            if (!parts.empty() && parts.back() != "..") {
                parts.pop_back();
            } else if (!absolute) {
                parts.push_back("..");
            }
            continue;
        }
        parts.push_back(part);
    }
    std::string out = absolute ? "/" : "";
    for (size_t p = 0; p < parts.size(); ++p) {
        if (p > 0) out += "/";
        out += parts[p];
    }
    if (out.empty()) out = absolute ? "/" : ".";
    return out;
}

std::string resolvePath(const std::string& path, const std::string& cwd) {
    std::string expanded = expandTilde(path);
    if (expanded.empty()) return normalizePathText(cwd);
    if (expanded[0] == '/') return normalizePathText(expanded);
    return normalizePathText(joinPath(cwd, expanded));
}

bool pathExists(const std::string& path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0;
}

bool isDirectory(const std::string& path) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return false;
    return S_ISDIR(st.st_mode);
}

bool isRegularFile(const std::string& path) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return false;
    return S_ISREG(st.st_mode);
}

bool ensureDir(const std::string& path) {
    if (path.empty() || path == "." || path == "/") return true;
    if (isDirectory(path)) return true;
    std::string parent = dirname(path);
    if (parent != path && !ensureDir(parent)) return false;
    if (::mkdir(path.c_str(), 0755) == 0) return true;
    return errno == EEXIST && isDirectory(path);
}

bool readFileText(const std::string& path, std::string& out, std::string& error) {
    std::ifstream in(path.c_str(), std::ios::in | std::ios::binary);
    if (!in) {
        error = "Cannot read file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool writeFileText(const std::string& path, const std::string& content, std::string& error) {
    const std::string dir = dirname(path);
    if (!dir.empty() && dir != "." && !ensureDir(dir)) {
        error = "Cannot create directory: " + dir;
        return false;
    }
    std::ofstream out(path.c_str(), std::ios::out | std::ios::binary | std::ios::trunc);
    if (!out) {
        error = "Cannot write file: " + path;
        return false;
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!out) {
        error = "Failed writing file: " + path;
        return false;
    }
    return true;
}

bool appendFileText(const std::string& path, const std::string& content, std::string& error) {
    const std::string dir = dirname(path);
    if (!dir.empty() && dir != "." && !ensureDir(dir)) {
        error = "Cannot create directory: " + dir;
        return false;
    }
    std::ofstream out(path.c_str(), std::ios::out | std::ios::binary | std::ios::app);
    if (!out) {
        error = "Cannot append to file: " + path;
        return false;
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!out) {
        error = "Failed appending to file: " + path;
        return false;
    }
    return true;
}

std::vector<std::string> listDir(const std::string& path, std::string* error) {
    std::vector<std::string> out;
    DIR* dir = ::opendir(path.c_str());
    if (!dir) {
        if (error) *error = "Cannot read directory: " + path;
        return out;
    }
    struct dirent* entry;
    while ((entry = ::readdir(dir)) != NULL) {
        const std::string name = entry->d_name;
        if (name == "." || name == "..") continue;
        out.push_back(name);
    }
    ::closedir(dir);
    std::sort(out.begin(), out.end());
    return out;
}

std::string isoNow() {
    using namespace std::chrono;
    const system_clock::time_point now = system_clock::now();
    const time_t seconds = system_clock::to_time_t(now);
    const long long ms = duration_cast<milliseconds>(now.time_since_epoch()).count() % 1000;
    struct tm utc;
    gmtime_r(&seconds, &utc);
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                  utc.tm_year + 1900, utc.tm_mon + 1, utc.tm_mday, utc.tm_hour, utc.tm_min,
                  utc.tm_sec, static_cast<int>(ms < 0 ? ms + 1000 : ms));
    return std::string(buffer);
}

int64_t parseIsoMillis(const std::string& iso) {
    struct tm tm;
    std::memset(&tm, 0, sizeof(tm));
    int year = 0, month = 0, day = 0, hour = 0, minute = 0, second = 0;
    if (std::sscanf(iso.c_str(), "%d-%d-%dT%d:%d:%d", &year, &month, &day, &hour, &minute, &second) <
        6) {
        return 0;
    }
    tm.tm_year = year - 1900;
    tm.tm_mon = month - 1;
    tm.tm_mday = day;
    tm.tm_hour = hour;
    tm.tm_min = minute;
    tm.tm_sec = second;
    const time_t seconds = ::timegm(&tm);
    int64_t ms = 0;
    size_t dot = iso.find('.');
    if (dot != std::string::npos) {
        int value = 0;
        for (size_t i = dot + 1; i < iso.size() && iso[i] >= '0' && iso[i] <= '9'; ++i) {
            value = value * 10 + (iso[i] - '0');
            if (i == dot + 3) break;
        }
        while (value > 999) value /= 10;
        if (dot + 3 >= iso.size() || iso[dot + 3] < '0' || iso[dot + 3] > '9') {
            if (value < 10) value *= 100;
            else if (value < 100) value *= 10;
        }
        ms = value;
    }
    return static_cast<int64_t>(seconds) * 1000 + ms;
}

std::string sanitizeFileTimestamp(const std::string& iso) {
    std::string out = iso;
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] == ':' || out[i] == '.') out[i] = '-';
    }
    return out;
}

namespace {

std::string randomHex(size_t count) {
    static std::mutex mutex;
    static std::mt19937_64 rng(static_cast<uint64_t>(::time(NULL)) ^
                               static_cast<uint64_t>(::getpid()) ^
                               std::random_device()());
    std::lock_guard<std::mutex> lock(mutex);
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) out += digits[rng() % 16];
    return out;
}

}  // namespace

std::string randomUuid() {
    std::string hex = randomHex(32);
    return hex.substr(0, 8) + "-" + hex.substr(8, 4) + "-4" + hex.substr(13, 3) + "-" +
           hex.substr(16, 4) + "-" + hex.substr(20, 12);
}

std::string uuidV7() {
    const uint64_t ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    std::string random = randomHex(20);
    char timePart[16];
    std::snprintf(timePart, sizeof(timePart), "%012llx",
                  static_cast<unsigned long long>(ms & 0xFFFFFFFFFFFFULL));
    // 12 hex time bits + version 7 + 3 hex + variant 8..b + 3 hex + 16 hex
    std::string a = std::string(timePart, 8);
    std::string b = std::string(timePart + 8, 4);
    std::string c = "7" + random.substr(0, 3);
    std::string d = "8" + random.substr(3, 3);
    std::string e = random.substr(6, 16);
    return a + "-" + b + "-" + c + "-" + d + "-" + e;
}

std::string shortEntryId() { return randomHex(8); }

bool isValidSessionId(const std::string& id) {
    if (id.empty()) return false;
    auto isAlnum = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    };
    if (!isAlnum(id[0]) || !isAlnum(id[id.size() - 1])) return false;
    for (size_t i = 0; i < id.size(); ++i) {
        const char c = id[i];
        if (!isAlnum(c) && c != '-' && c != '_' && c != '.') return false;
    }
    return true;
}

std::string trimText(const std::string& value) {
    size_t start = 0;
    while (start < value.size() &&
           (value[start] == ' ' || value[start] == '\t' || value[start] == '\n' ||
            value[start] == '\r')) {
        ++start;
    }
    size_t end = value.size();
    while (end > start &&
           (value[end - 1] == ' ' || value[end - 1] == '\t' || value[end - 1] == '\n' ||
            value[end - 1] == '\r')) {
        --end;
    }
    return value.substr(start, end - start);
}

std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (true) {
        size_t newline = text.find('\n', start);
        if (newline == std::string::npos) {
            lines.push_back(text.substr(start));
            break;
        }
        lines.push_back(text.substr(start, newline - start));
        start = newline + 1;
    }
    return lines;
}

std::string toLowerText(const std::string& value) {
    std::string out = value;
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] >= 'A' && out[i] <= 'Z') out[i] = static_cast<char>(out[i] - 'A' + 'a');
    }
    return out;
}

std::string formatSizeBytes(size_t bytes) {
    if (bytes < 1024) return std::to_string(bytes) + "B";
    if (bytes < 1024 * 1024) {
        std::ostringstream os;
        os.precision(1);
        os << std::fixed << (static_cast<double>(bytes) / 1024.0) << "KB";
        return os.str();
    }
    std::ostringstream os;
    os.precision(1);
    os << std::fixed << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << "MB";
    return os.str();
}

}  // namespace coding
}  // namespace pi
