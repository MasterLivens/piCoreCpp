#ifndef PI_CODING_UTIL_HPP
#define PI_CODING_UTIL_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace pi {
namespace coding {

// Agent config directory: $PI_CODING_AGENT_DIR or ~/.pi/agent.
std::string agentDir();
// Session base directory: <agentDir>/sessions.
std::string sessionsDir();
// Per-cwd session directory: <sessionsDir>/--<encoded cwd>--.
std::string defaultSessionDir(const std::string& cwd);
std::string resolvePath(const std::string& path, const std::string& cwd);
std::string currentDir();
std::string homeDir();
std::string expandTilde(const std::string& path);
std::string basename(const std::string& path);
std::string dirname(const std::string& path);
std::string joinPath(const std::string& a, const std::string& b);

bool pathExists(const std::string& path);
bool isDirectory(const std::string& path);
bool isRegularFile(const std::string& path);
bool ensureDir(const std::string& path);
bool readFileText(const std::string& path, std::string& out, std::string& error);
bool writeFileText(const std::string& path, const std::string& content, std::string& error);
bool appendFileText(const std::string& path, const std::string& content, std::string& error);
std::vector<std::string> listDir(const std::string& path, std::string* error = NULL);

// ISO 8601 UTC timestamp with milliseconds, e.g. 2024-12-03T14:00:00.000Z.
std::string isoNow();
int64_t parseIsoMillis(const std::string& iso);
std::string sanitizeFileTimestamp(const std::string& iso);

// UUID v7 / v4 style strings and short entry ids (8 lowercase hex).
std::string randomUuid();
std::string uuidV7();
std::string shortEntryId();
bool isValidSessionId(const std::string& id);

std::string trimText(const std::string& value);
std::vector<std::string> splitLines(const std::string& text);
std::string toLowerText(const std::string& value);
std::string formatSizeBytes(size_t bytes);

}  // namespace coding
}  // namespace pi

#endif
