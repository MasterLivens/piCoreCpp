#include <pi/coding/tools.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <pi/ai/types.hpp>
#include <pi/ai/validation.hpp>
#include <pi/coding/util.hpp>

namespace pi {
namespace coding {

using namespace pi::agent;
using namespace pi::ai;

namespace {

const int kDefaultMaxLines = 2000;
const size_t kDefaultMaxBytes = 50 * 1024;
const int kReadLineMaxChars = 500;
const int kGrepMaxLineChars = 500;
const int kGrepDefaultLimit = 100;
const int kFindDefaultLimit = 1000;
const int kLsDefaultLimit = 500;

Json schemaObject() {
    Json s = Json::object();
    s["type"] = "object";
    s["properties"] = Json::object();
    return s;
}

Json propString(const std::string& description) {
    Json p = Json::object();
    p["type"] = "string";
    if (!description.empty()) p["description"] = description;
    return p;
}

Json propNumber(const std::string& description) {
    Json p = Json::object();
    p["type"] = "number";
    if (!description.empty()) p["description"] = description;
    return p;
}

Json propBoolean(const std::string& description) {
    Json p = Json::object();
    p["type"] = "boolean";
    if (!description.empty()) p["description"] = description;
    return p;
}

void addProp(Json& schema, const std::string& name, const Json& prop, bool required) {
    schema["properties"][name] = prop;
    if (!required) return;
    if (schema.find("required") == schema.end()) schema["required"] = Json::array();
    schema["required"].push_back(name);
}

Json textContentJson(const std::string& text) {
    Json block = Json::object();
    block["type"] = "text";
    block["text"] = text;
    return block;
}

AgentToolResult textResult(const std::string& text) {
    AgentToolResult result;
    result.content.push_back(ContentBlock::makeText(text));
    return result;
}

AgentToolResult textResultWithDetails(const std::string& text, const Json& details) {
    AgentToolResult result = textResult(text);
    result.hasDetails = true;
    result.details = details;
    return result;
}

void throwIfAborted(const AbortSignalPtr& signal) {
    if (signal && signal->aborted()) throw std::runtime_error("Operation aborted");
}

struct Truncation {
    std::string content;
    bool truncated;
    bool truncatedByLines;
    bool firstLineExceedsLimit;
    int totalLines;
    int outputLines;
    size_t totalBytes;
    size_t outputBytes;

    Truncation()
        : truncated(false),
          truncatedByLines(false),
          firstLineExceedsLimit(false),
          totalLines(0),
          outputLines(0),
          totalBytes(0),
          outputBytes(0) {}
};

std::vector<std::string> splitKeepNoNewline(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (true) {
        size_t nl = text.find('\n', start);
        if (nl == std::string::npos) {
            lines.push_back(text.substr(start));
            break;
        }
        lines.push_back(text.substr(start, nl - start));
        start = nl + 1;
    }
    return lines;
}

Truncation truncateHead(const std::string& text, int maxLines = kDefaultMaxLines,
                        size_t maxBytes = kDefaultMaxBytes) {
    Truncation out;
    std::vector<std::string> lines = splitKeepNoNewline(text);
    out.totalLines = static_cast<int>(lines.size());
    out.totalBytes = text.size();
    if (lines.size() == 1 && lines[0].empty()) {
        out.totalLines = 0;
        out.totalBytes = 0;
    }
    if (out.totalLines == 0) return out;

    std::string kept;
    size_t bytes = 0;
    int count = 0;
    for (int i = 0; i < out.totalLines && i < maxLines; ++i) {
        const size_t lineBytes = lines[static_cast<size_t>(i)].size() + (i + 1 < out.totalLines ? 1 : 0);
        if (i == 0 && lines[0].size() > maxBytes) {
            out.firstLineExceedsLimit = true;
            out.truncated = true;
            out.content = "";
            out.outputLines = 0;
            out.outputBytes = 0;
            return out;
        }
        if (bytes + lineBytes > maxBytes) {
            out.truncated = true;
            out.truncatedByLines = false;
            break;
        }
        if (count > 0) kept += "\n";
        kept += lines[static_cast<size_t>(i)];
        bytes += lineBytes;
        count++;
    }
    if (count < out.totalLines && !out.truncated) {
        out.truncated = true;
        out.truncatedByLines = count >= maxLines;
    }
    if (out.truncated && count == 0) {
        out.truncatedByLines = false;
    }
    if (count >= maxLines && out.totalLines > maxLines) {
        out.truncated = true;
        out.truncatedByLines = true;
    }
    out.content = kept;
    out.outputLines = count;
    out.outputBytes = kept.size();
    return out;
}

std::string truncateLongLine(const std::string& line, int maxChars, bool& truncated) {
    if (static_cast<int>(line.size()) <= maxChars) return line;
    truncated = true;
    if (maxChars <= 3) return line.substr(0, static_cast<size_t>(maxChars));
    return line.substr(0, static_cast<size_t>(maxChars)) + "...";
}

std::string base64Encode(const std::string& data) {
    static const char* alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    int value = 0;
    int bits = -6;
    for (size_t i = 0; i < data.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(data[i]);
        value = (value << 8) + c;
        bits += 8;
        while (bits >= 0) {
            out += alphabet[(value >> bits) & 0x3F];
            bits -= 6;
        }
    }
    if (bits > -6) out += alphabet[((value << 8) >> (bits + 8)) & 0x3F];
    while (out.size() % 4) out += '=';
    return out;
}

std::string detectImageMime(const std::string& path) {
    const std::string lower = toLowerText(path);
    if (lower.size() >= 4 && lower.compare(lower.size() - 4, 4, ".png") == 0) return "image/png";
    if (lower.size() >= 4 && (lower.compare(lower.size() - 4, 4, ".jpg") == 0 ||
                              lower.compare(lower.size() - 5, 5, ".jpeg") == 0))
        return "image/jpeg";
    if (lower.size() >= 4 && lower.compare(lower.size() - 4, 4, ".gif") == 0) return "image/gif";
    if (lower.size() >= 5 && lower.compare(lower.size() - 5, 5, ".webp") == 0) return "image/webp";
    if (lower.size() >= 4 && lower.compare(lower.size() - 4, 4, ".bmp") == 0) return "image/bmp";
    return "";
}

bool isIgnoredName(const std::vector<std::string>& patterns, const std::string& name) {
    for (size_t i = 0; i < patterns.size(); ++i) {
        const std::string& p = patterns[i];
        if (p.empty() || p[0] == '#') continue;
        std::string pattern = p;
        while (!pattern.empty() && pattern[pattern.size() - 1] == '/')
            pattern.erase(pattern.size() - 1);
        if (pattern.empty()) continue;
        if (pattern == name) return true;
        // Simple wildcard matching: leading/trailing '*'.
        if (pattern[0] == '*' && pattern.size() > 1) {
            const std::string suffix = pattern.substr(1);
            if (name.size() >= suffix.size() &&
                name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
                return true;
            }
        }
        if (pattern[pattern.size() - 1] == '*' && pattern.size() > 1) {
            const std::string prefix = pattern.substr(0, pattern.size() - 1);
            if (name.compare(0, prefix.size(), prefix) == 0) return true;
        }
    }
    return false;
}

bool globMatchSegments(const std::vector<std::string>& pat, size_t pi,
                       const std::vector<std::string>& path, size_t si);

bool globMatchSegment(const std::string& pattern, const std::string& text, size_t p = 0,
                      size_t t = 0) {
    while (p < pattern.size()) {
        const char c = pattern[p];
        if (c == '*') {
            while (p < pattern.size() && pattern[p] == '*') ++p;
            if (p == pattern.size()) return true;
            for (size_t k = t; k <= text.size(); ++k) {
                if (globMatchSegment(pattern, text, p, k)) return true;
            }
            return false;
        }
        if (c == '?') {
            if (t >= text.size()) return false;
            ++p;
            ++t;
            continue;
        }
        if (c == '[') {
            size_t end = pattern.find(']', p + 1);
            if (end != std::string::npos && t < text.size()) {
                bool match = false;
                for (size_t k = p + 1; k < end; ++k) {
                    if (pattern[k] == text[t]) match = true;
                }
                if (!match) return false;
                p = end + 1;
                ++t;
                continue;
            }
        }
        if (t >= text.size() || text[t] != c) return false;
        ++p;
        ++t;
    }
    return t == text.size();
}

bool globMatchSegments(const std::vector<std::string>& pat, size_t pi,
                       const std::vector<std::string>& path, size_t si) {
    while (pi < pat.size()) {
        if (pat[pi] == "**") {
            ++pi;
            if (pi == pat.size()) return true;
            for (size_t k = si; k <= path.size(); ++k) {
                if (globMatchSegments(pat, pi, path, k)) return true;
            }
            return false;
        }
        if (si >= path.size()) return false;
        if (!globMatchSegment(pat[pi], path[si])) return false;
        ++pi;
        ++si;
    }
    return si == path.size();
}

std::vector<std::string> splitSlash(const std::string& text) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= text.size()) {
        size_t slash = text.find('/', start);
        std::string part = slash == std::string::npos ? text.substr(start)
                                                       : text.substr(start, slash - start);
        if (!part.empty()) out.push_back(part);
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
    return out;
}

bool globMatchesPath(const std::string& pattern, const std::string& relativePath) {
    std::string pat = pattern;
    if (pat.compare(0, 2, "./") == 0) pat = pat.substr(2);
    std::vector<std::string> pathSegments = splitSlash(relativePath);
    if (pat.find('/') == std::string::npos) {
        if (pathSegments.empty()) return false;
        return globMatchSegment(pat, pathSegments.back());
    }
    return globMatchSegments(splitSlash(pat), 0, pathSegments, 0);
}

std::vector<std::string> readGitignore(const std::string& dir) {
    std::vector<std::string> patterns;
    std::string content;
    std::string error;
    if (!readFileText(joinPath(dir, ".gitignore"), content, error)) return patterns;
    std::vector<std::string> lines = splitLines(content);
    for (size_t i = 0; i < lines.size(); ++i) {
        std::string line = lines[i];
        if (!line.empty() && line[line.size() - 1] == '\r') line.erase(line.size() - 1);
        line = trimText(line);
        if (!line.empty() && line[0] == '!') continue;
        patterns.push_back(line);
    }
    return patterns;
}

struct WalkEntry {
    std::string absolutePath;
    std::string relativePath;
    bool isDirectory;
};

void walkFiles(const std::string& root,
               const std::vector<std::string>& ignorePatterns,
               std::vector<WalkEntry>& out) {
    std::vector<std::string> names = listDir(root, NULL);
    for (size_t i = 0; i < names.size(); ++i) {
        const std::string& name = names[i];
        if (name == ".git") continue;
        if (isIgnoredName(ignorePatterns, name)) continue;
        const std::string full = joinPath(root, name);
        struct stat st;
        if (::lstat(full.c_str(), &st) != 0) continue;
        if (S_ISLNK(st.st_mode)) continue;
        WalkEntry entry;
        entry.absolutePath = full;
        entry.relativePath = name;
        entry.isDirectory = S_ISDIR(st.st_mode);
        out.push_back(entry);
        if (entry.isDirectory) {
            std::vector<std::string> childIgnore = ignorePatterns;
            std::vector<std::string> local = readGitignore(full);
            childIgnore.insert(childIgnore.end(), local.begin(), local.end());
            // Walk children appending to the same list; relative paths built by caller.
            std::vector<WalkEntry> children;
            walkFiles(full, childIgnore, children);
            for (size_t c = 0; c < children.size(); ++c) {
                children[c].relativePath = name + "/" + children[c].relativePath;
                out.push_back(children[c]);
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// read
// ---------------------------------------------------------------------------

AgentTool createReadTool(const std::string& cwd) {
    AgentTool tool;
    tool.name = "read";
    tool.label = "read";
    tool.description =
        "Read the contents of a file. Supports text files and images (jpg, png, gif, webp, bmp). "
        "Images are sent as attachments. For text files, output is truncated to 2000 lines or "
        "50KB (whichever is hit first). Use offset/limit for large files. When you need the full "
        "file, continue with offset until complete.";
    tool.parameters = schemaObject();
    addProp(tool.parameters, "path", propString("Path to the file to read (relative or absolute)"), true);
    addProp(tool.parameters, "offset", propNumber("Line number to start reading from (1-indexed)"), false);
    addProp(tool.parameters, "limit", propNumber("Maximum number of lines to read"), false);
    tool.outputSchema = Json::object();
    tool.hasOutputSchema = false;

    tool.execute = [cwd](const std::string&, const Json& params, AbortSignalPtr signal,
                         ToolUpdateFn) -> AgentToolResult {
        throwIfAborted(signal);
        const std::string path = params.value("path", std::string());
        const std::string absolute = resolvePath(path, cwd);
        if (!pathExists(absolute)) throw std::runtime_error("Path not found: " + absolute);
        if (isDirectory(absolute)) throw std::runtime_error("Path is a directory: " + absolute);
        const std::string mime = detectImageMime(absolute);
        std::string raw;
        std::string error;
        if (!readFileText(absolute, raw, error)) throw std::runtime_error(error);
        if (!mime.empty()) {
            AgentToolResult result;
            Json note = textContentJson("Read image file " + path + " [" + mime + "]");
            result.content.push_back(ContentBlock::makeText("Read image file " + path + " [" + mime + "]"));
            result.content.push_back(ContentBlock::makeImage(base64Encode(raw), mime));
            result.hasDetails = true;
            result.details = Json::object();
            result.details["imageNote"] = note;
            return result;
        }
        bool hasOffset = params.find("offset") != params.end() && params["offset"].is_number();
        bool hasLimit = params.find("limit") != params.end() && params["limit"].is_number();
        int startLine = hasOffset ? static_cast<int>(params["offset"].get<double>()) - 1 : 0;
        if (startLine < 0) startLine = 0;
        int limit = hasLimit ? static_cast<int>(params["limit"].get<double>()) : -1;
        std::vector<std::string> lines = splitLines(raw);
        int totalFileLines = static_cast<int>(lines.size());
        if (startLine >= totalFileLines) {
            throw std::runtime_error("Offset " + std::to_string(startLine + 1) +
                                     " is beyond end of file (" + std::to_string(totalFileLines) +
                                     " lines total)");
        }
        int endLine = (limit >= 0) ? std::min(startLine + limit, totalFileLines) : totalFileLines;
        std::string selected;
        for (int i = startLine; i < endLine; ++i) {
            if (i > startLine) selected += "\n";
            selected += lines[static_cast<size_t>(i)];
        }
        Truncation trunc = truncateHead(selected, kDefaultMaxLines, kDefaultMaxBytes);
        std::string output;
        bool hasDetails = false;
        Json details = Json::object();
        if (trunc.firstLineExceedsLimit) {
            const size_t firstLineBytes = lines[static_cast<size_t>(startLine)].size();
            output = "[Line " + std::to_string(startLine + 1) + " is " +
                     formatSizeBytes(firstLineBytes) + ", exceeds " + formatSizeBytes(kDefaultMaxBytes) +
                     " limit. Use bash: sed -n '" + std::to_string(startLine + 1) + "p' " + path +
                     " | head -c " + std::to_string(kDefaultMaxBytes) + "]";
            hasDetails = true;
            details["truncation"] = Json::object();
            details["truncation"]["truncated"] = true;
            details["truncation"]["firstLineExceedsLimit"] = true;
        } else if (trunc.truncated) {
            const int endDisplay = startLine + 1 + trunc.outputLines - 1;
            const int nextOffset = endDisplay + 1;
            output = trunc.content;
            if (trunc.truncatedByLines) {
                output += "\n\n[Showing lines " + std::to_string(startLine + 1) + "-" +
                          std::to_string(endDisplay) + " of " + std::to_string(totalFileLines) +
                          ". Use offset=" + std::to_string(nextOffset) + " to continue.]";
            } else {
                output += "\n\n[Showing lines " + std::to_string(startLine + 1) + "-" +
                          std::to_string(endDisplay) + " of " + std::to_string(totalFileLines) + " (" +
                          formatSizeBytes(kDefaultMaxBytes) +
                          " limit). Use offset=" + std::to_string(nextOffset) + " to continue.]";
            }
            hasDetails = true;
            details["truncation"] = Json::object();
            details["truncation"]["truncated"] = true;
            details["truncation"]["truncatedBy"] = trunc.truncatedByLines ? "lines" : "bytes";
            details["truncation"]["totalLines"] = totalFileLines;
            details["truncation"]["outputLines"] = trunc.outputLines;
        } else if (limit >= 0 && startLine + (endLine - startLine) < totalFileLines) {
            const int remaining = totalFileLines - endLine;
            output = trunc.content + "\n\n[" + std::to_string(remaining) +
                     " more lines in file. Use offset=" + std::to_string(endLine + 1) + " to continue.]";
        } else {
            output = trunc.content;
        }
        AgentToolResult result = textResult(output);
        if (hasDetails) {
            result.hasDetails = true;
            result.details = details;
        }
        return result;
    };
    return tool;
}

// ---------------------------------------------------------------------------
// write
// ---------------------------------------------------------------------------

AgentTool createWriteTool(const std::string& cwd) {
    AgentTool tool;
    tool.name = "write";
    tool.label = "write";
    tool.description =
        "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. "
        "Automatically creates parent directories.";
    tool.parameters = schemaObject();
    addProp(tool.parameters, "path", propString("Path to the file to write (relative or absolute)"), true);
    addProp(tool.parameters, "content", propString("Content to write to the file"), true);
    tool.execute = [cwd](const std::string&, const Json& params, AbortSignalPtr signal,
                         ToolUpdateFn) -> AgentToolResult {
        throwIfAborted(signal);
        const std::string path = params.value("path", std::string());
        const Json& contentJson = params["content"];
        const std::string content = contentJson.is_string() ? contentJson.get<std::string>() : contentJson.dump();
        const std::string absolute = resolvePath(path, cwd);
        std::string error;
        if (!writeFileText(absolute, content, error)) throw std::runtime_error(error);
        throwIfAborted(signal);
        return textResult("Successfully wrote to " + path);
    };
    return tool;
}

// ---------------------------------------------------------------------------
// edit
// ---------------------------------------------------------------------------

AgentTool createEditTool(const std::string& cwd) {
    AgentTool tool;
    tool.name = "edit";
    tool.label = "edit";
    tool.description =
        "Edit a single file using exact text replacement. Every edits[].oldText must match a "
        "unique, non-overlapping region of the original file. If two changes affect the same block "
        "or nearby lines, merge them into one edit instead of emitting overlapping edits. Do not "
        "include large unchanged regions just to connect distant changes.";
    tool.parameters = schemaObject();
    addProp(tool.parameters, "path", propString("Path to the file to edit (relative or absolute)"), true);
    Json editsSchema = Json::object();
    editsSchema["type"] = "array";
    editsSchema["description"] =
        "One or more targeted replacements. Each edit is matched against the original file, not "
        "incrementally. Do not include overlapping or nested edits. If two changes touch the same "
        "block or nearby lines, merge them into one edit instead.";
    Json replaceSchema = Json::object();
    replaceSchema["type"] = "object";
    Json replaceProps = Json::object();
    replaceProps["oldText"] =
        propString("Exact text for one targeted replacement. It must be unique in the original file "
                   "and must not overlap with any other edits[].oldText in the same call.");
    replaceProps["newText"] = propString("Replacement text for this targeted edit.");
    replaceSchema["properties"] = replaceProps;
    Json replaceRequired = Json::array();
    replaceRequired.push_back("oldText");
    replaceRequired.push_back("newText");
    replaceSchema["required"] = replaceRequired;
    editsSchema["items"] = replaceSchema;
    addProp(tool.parameters, "edits", editsSchema, true);

    tool.prepareArguments = [](const Json& args) -> Json {
        if (!args.is_object()) return args;
        Json out = args;
        if (out.find("edits") != out.end()) {
            if (out["edits"].is_string()) {
                Json parsed = Json::parse(out["edits"].get<std::string>(), nullptr, false);
                if (!parsed.is_discarded()) {
                    if (parsed.is_array()) {
                        out["edits"] = parsed;
                    } else if (parsed.is_object() && parsed.find("oldText") != parsed.end() &&
                               parsed.find("newText") != parsed.end()) {
                        Json arr = Json::array();
                        arr.push_back(parsed);
                        out["edits"] = arr;
                    }
                }
            } else if (out["edits"].is_object() && out["edits"].find("oldText") != out["edits"].end() &&
                       out["edits"].find("newText") != out["edits"].end()) {
                Json arr = Json::array();
                arr.push_back(out["edits"]);
                out["edits"] = arr;
            }
        }
        if (out.find("oldText") != out.end() && out.find("newText") != out.end() &&
            out["oldText"].is_string() && out["newText"].is_string()) {
            Json arr = Json::array();
            if (out.find("edits") != out.end() && out["edits"].is_array()) arr = out["edits"];
            Json single = Json::object();
            single["oldText"] = out["oldText"];
            single["newText"] = out["newText"];
            arr.push_back(single);
            out["edits"] = arr;
            out.erase("oldText");
            out.erase("newText");
        }
        return out;
    };

    tool.execute = [cwd](const std::string&, const Json& params, AbortSignalPtr signal,
                         ToolUpdateFn) -> AgentToolResult {
        throwIfAborted(signal);
        const std::string path = params.value("path", std::string());
        if (params.find("edits") == params.end() || !params["edits"].is_array() ||
            params["edits"].empty()) {
            throw std::runtime_error(
                "Edit tool input is invalid. edits must contain at least one replacement.");
        }
        const Json& edits = params["edits"];
        const std::string absolute = resolvePath(path, cwd);
        if (!pathExists(absolute)) throw std::runtime_error("Could not edit file: " + path + ". File not found.");
        std::string raw;
        std::string error;
        if (!readFileText(absolute, raw, error)) throw std::runtime_error(error);
        std::string bom;
        std::string content = raw;
        if (content.size() >= 3 && static_cast<unsigned char>(content[0]) == 0xEF &&
            static_cast<unsigned char>(content[1]) == 0xBB &&
            static_cast<unsigned char>(content[2]) == 0xBF) {
            bom = content.substr(0, 3);
            content = content.substr(3);
        }
        std::string normalized = content;
        for (size_t i = 0; i + 1 < normalized.size(); ++i) {
            if (normalized[i] == '\r' && normalized[i + 1] == '\n') {
                normalized.erase(i, 1);
                --i;
            }
        }
        struct Replacement {
            size_t start;
            size_t end;
            std::string newText;
        };
        std::vector<Replacement> replacements;
        for (size_t e = 0; e < edits.size(); ++e) {
            if (!edits[e].is_object()) throw std::runtime_error("Invalid edit entry");
            const std::string oldText = edits[e].value("oldText", std::string());
            const std::string newText = edits[e].value("newText", std::string());
            if (oldText.empty()) throw std::runtime_error("oldText must not be empty");
            std::vector<size_t> matches;
            size_t pos = 0;
            while ((pos = normalized.find(oldText, pos)) != std::string::npos) {
                matches.push_back(pos);
                pos += 1;
            }
            if (matches.empty()) {
                throw std::runtime_error("Could not find exact text to replace in " + path + ": " + oldText);
            }
            if (matches.size() > 1) {
                throw std::runtime_error("Found " + std::to_string(matches.size()) + " matches for text in " +
                                         path + "; oldText must be unique: " + oldText);
            }
            Replacement r;
            r.start = matches[0];
            r.end = matches[0] + oldText.size();
            r.newText = newText;
            replacements.push_back(r);
        }
        std::sort(replacements.begin(), replacements.end(),
                  [](const Replacement& a, const Replacement& b) { return a.start < b.start; });
        for (size_t i = 1; i < replacements.size(); ++i) {
            if (replacements[i].start < replacements[i - 1].end) {
                throw std::runtime_error("Edits overlap or are nested in " + path);
            }
        }
        std::string newContent;
        size_t cursor = 0;
        for (size_t i = 0; i < replacements.size(); ++i) {
            newContent += normalized.substr(cursor, replacements[i].start - cursor);
            newContent += replacements[i].newText;
            cursor = replacements[i].end;
        }
        newContent += normalized.substr(cursor);

        int firstChangedLine = 1;
        for (size_t i = 0; i < replacements.size() && i == 0; ++i) {
            firstChangedLine = 1;
            for (size_t p = 0; p < replacements[i].start && p < normalized.size(); ++p) {
                if (normalized[p] == '\n') firstChangedLine++;
            }
        }
        std::string finalContent = newContent;
        if (content.find("\r\n") != std::string::npos) {
            std::string crlf;
            for (size_t i = 0; i < finalContent.size(); ++i) {
                if (finalContent[i] == '\n') crlf += "\r\n";
                else crlf += finalContent[i];
            }
            finalContent = crlf;
        }
        finalContent = bom + finalContent;
        if (!writeFileText(absolute, finalContent, error)) throw std::runtime_error(error);
        throwIfAborted(signal);
        Json details = Json::object();
        details["firstChangedLine"] = firstChangedLine;
        details["diff"] = "";
        details["patch"] = "";
        return textResultWithDetails(
            "Successfully replaced " + std::to_string(edits.size()) + " block(s) in " + path + ".",
            details);
    };
    return tool;
}

// ---------------------------------------------------------------------------
// bash
// ---------------------------------------------------------------------------

BashRunResult::BashRunResult()
    : hasExitCode(false), exitCode(0), cancelled(false), timedOut(false), truncated(false),
      wallTimeSeconds(0) {}

BashRunResult runShellCommand(const std::string& command, const std::string& cwd,
                              bool hasTimeout, double timeoutSeconds, AbortSignalPtr signal,
                              const std::function<void(const std::string&)>& onOutput) {
    BashRunResult result;
    using namespace std::chrono;
    const steady_clock::time_point startedAt = steady_clock::now();

    if (signal && signal->aborted()) {
        result.cancelled = true;
        return result;
    }
    int pipefd[2];
    if (::pipe(pipefd) != 0) throw std::runtime_error("Failed to create pipe");
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        throw std::runtime_error("Failed to fork shell");
    }
    if (pid == 0) {
        ::setpgid(0, 0);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        if (!cwd.empty() && ::chdir(cwd.c_str()) != 0) _exit(126);
        const char* shell = "/bin/sh";
        if (pathExists("/bin/bash")) shell = "/bin/bash";
        ::execl(shell, shell, "-c", command.c_str(), static_cast<char*>(NULL));
        _exit(127);
    }
    ::close(pipefd[1]);
    ::setpgid(pid, pid);

    std::string output;
    const int timeoutMs = hasTimeout ? static_cast<int>(timeoutSeconds * 1000.0) : -1;
    const steady_clock::time_point deadline = startedAt + milliseconds(timeoutMs > 0 ? timeoutMs : 0);
    bool pipeOpen = true;
    bool killed = false;
    while (pipeOpen) {
        if (signal && signal->aborted()) {
            if (!killed) {
                ::kill(-pid, SIGKILL);
                killed = true;
            }
            result.cancelled = true;
        }
        if (hasTimeout && timeoutMs > 0 && steady_clock::now() >= deadline) {
            if (!killed) {
                ::kill(-pid, SIGKILL);
                killed = true;
            }
            result.timedOut = true;
        }
        struct pollfd pfd;
        pfd.fd = pipefd[0];
        pfd.events = POLLIN;
        pfd.revents = 0;
        const int ready = ::poll(&pfd, 1, 50);
        if (ready > 0 && (pfd.revents & (POLLIN | POLLHUP))) {
            char buffer[4096];
            const ssize_t n = ::read(pipefd[0], buffer, sizeof(buffer));
            if (n > 0) {
                output.append(buffer, static_cast<size_t>(n));
                if (onOutput) onOutput(output);
            } else if (n == 0) {
                pipeOpen = false;
            } else if (errno != EINTR && errno != EAGAIN) {
                pipeOpen = false;
            }
        }
        if (result.cancelled || result.timedOut) {
            // Drain whatever is available, then stop.
            char buffer[4096];
            while (true) {
                const ssize_t n = ::read(pipefd[0], buffer, sizeof(buffer));
                if (n <= 0) break;
                output.append(buffer, static_cast<size_t>(n));
            }
            break;
        }
    }
    ::close(pipefd[0]);
    if (result.cancelled || result.timedOut) {
        if (!killed) ::kill(-pid, SIGKILL);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(status)) {
        result.hasExitCode = true;
        result.exitCode = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        result.hasExitCode = true;
        result.exitCode = 128 + WTERMSIG(status);
    }
    result.wallTimeSeconds =
        duration_cast<duration<double> >(steady_clock::now() - startedAt).count();
    result.output = output;
    if (output.size() > kDefaultMaxBytes) result.truncated = true;
    return result;
}

AgentTool createBashTool(const std::string& cwd) {
    AgentTool tool;
    tool.name = "bash";
    tool.label = "bash";
    tool.description = "Execute bash commands (ls, grep, find, etc.)";
    tool.parameters = schemaObject();
    addProp(tool.parameters, "command", propString("Shell command to execute"), true);
    addProp(tool.parameters, "timeout", propNumber("Timeout in seconds (optional, no default timeout)"), false);
    tool.execute = [cwd](const std::string&, const Json& params, AbortSignalPtr signal,
                         ToolUpdateFn onUpdate) -> AgentToolResult {
        const std::string command = params.value("command", std::string());
        bool hasTimeout = params.find("timeout") != params.end() && params["timeout"].is_number();
        double timeoutSeconds = hasTimeout ? params["timeout"].get<double>() : 0;
        if (hasTimeout && (!std::isfinite(timeoutSeconds) || timeoutSeconds <= 0)) {
            throw std::runtime_error("Invalid timeout: must be a finite number of seconds");
        }
        auto emitUpdate = [onUpdate](const std::string& partial) {
            if (!onUpdate) return;
            AgentToolResult update = textResult(partial);
            onUpdate(update);
        };
        BashRunResult run = runShellCommand(command, cwd, hasTimeout, timeoutSeconds, signal, emitUpdate);
        Truncation trunc = truncateHead(run.output, kDefaultMaxLines, kDefaultMaxBytes);
        std::string text = trunc.content.empty() ? "(no output)" : trunc.content;
        if (trunc.truncated) {
            text += "\n\n[Output truncated]";
        }
        if (run.cancelled) {
            text += "\n\nCommand aborted";
            AgentToolResult errorResult = textResult(text);
            errorResult.isError = true;
            return errorResult;
        }
        if (run.timedOut) {
            text += "\n\nCommand timed out after " + std::to_string(static_cast<int>(timeoutSeconds)) + " seconds";
            AgentToolResult errorResult = textResult(text);
            errorResult.isError = true;
            return errorResult;
        }
        if (run.hasExitCode && run.exitCode != 0) {
            text += "\n\nCommand exited with code " + std::to_string(run.exitCode);
            AgentToolResult errorResult = textResult(text);
            errorResult.isError = true;
            if (trunc.truncated) {
                errorResult.hasDetails = true;
                errorResult.details = Json::object();
                errorResult.details["truncation"] = Json::object();
                errorResult.details["truncation"]["truncated"] = true;
            }
            return errorResult;
        }
        AgentToolResult result = textResult(text);
        if (trunc.truncated) {
            result.hasDetails = true;
            result.details = Json::object();
            result.details["truncation"] = Json::object();
            result.details["truncation"]["truncated"] = true;
        }
        return result;
    };
    return tool;
}

// ---------------------------------------------------------------------------
// grep
// ---------------------------------------------------------------------------

AgentTool createGrepTool(const std::string& cwd) {
    AgentTool tool;
    tool.name = "grep";
    tool.label = "grep";
    tool.description =
        "Search file contents for a pattern. Returns matching lines with file paths and line "
        "numbers. Respects .gitignore. Output is truncated to 100 matches or 50KB (whichever is hit "
        "first). Long lines are truncated to 500 chars.";
    tool.parameters = schemaObject();
    addProp(tool.parameters, "pattern", propString("Search pattern (regex or literal string)"), true);
    addProp(tool.parameters, "path", propString("Directory or file to search (default: current directory)"), false);
    addProp(tool.parameters, "glob",
            propString("Filter files by glob pattern relative to path, e.g. 'src/**/*.ts'. Without '/', "
                       "e.g. '*.ts', it matches file names at any depth"),
            false);
    addProp(tool.parameters, "ignoreCase", propBoolean("Case-insensitive search (default: false)"), false);
    addProp(tool.parameters, "literal",
            propBoolean("Treat pattern as literal string instead of regex (default: false)"), false);
    addProp(tool.parameters, "context",
            propNumber("Number of lines to show before and after each match (default: 0)"), false);
    addProp(tool.parameters, "limit", propNumber("Maximum number of matches to return (default: 100)"), false);

    tool.execute = [cwd](const std::string&, const Json& params, AbortSignalPtr signal,
                         ToolUpdateFn) -> AgentToolResult {
        throwIfAborted(signal);
        const std::string patternText = params.value("pattern", std::string());
        const std::string path = params.find("path") != params.end() && params["path"].is_string()
                                     ? params["path"].get<std::string>()
                                     : std::string();
        const std::string glob = params.find("glob") != params.end() && params["glob"].is_string()
                                     ? params["glob"].get<std::string>()
                                     : std::string();
        const bool ignoreCase = params.value("ignoreCase", false);
        const bool literal = params.value("literal", false);
        const int context = params.find("context") != params.end() && params["context"].is_number()
                                ? static_cast<int>(params["context"].get<double>())
                                : 0;
        const int effectiveLimit =
            params.find("limit") != params.end() && params["limit"].is_number()
                ? std::max(1, static_cast<int>(params["limit"].get<double>()))
                : kGrepDefaultLimit;
        const std::string searchPath = resolvePath(path.empty() ? "." : path, cwd);
        if (!pathExists(searchPath)) throw std::runtime_error("Path not found: " + searchPath);
        const bool searchIsDir = isDirectory(searchPath);

        std::string regexText = literal ? std::regex_replace(patternText, std::regex("([\\\\.^$|?*+()\\[\\]{}])"), "\\$1")
                                        : patternText;
        std::regex::flag_type flags = std::regex::ECMAScript;
        if (ignoreCase) flags |= std::regex::icase;
        std::regex regex;
        try {
            regex = std::regex(regexText, flags);
        } catch (const std::regex_error& e) {
            throw std::runtime_error(std::string("Invalid regex: ") + e.what());
        }

        std::vector<std::string> files;
        if (searchIsDir) {
            std::vector<WalkEntry> walked;
            std::vector<std::string> ignore = readGitignore(searchPath);
            walkFiles(searchPath, ignore, walked);
            for (size_t i = 0; i < walked.size(); ++i) {
                if (walked[i].isDirectory) continue;
                if (!glob.empty() && !globMatchesPath(glob, walked[i].relativePath)) continue;
                files.push_back(walked[i].relativePath);
            }
        } else {
            files.push_back("");
        }

        std::vector<std::string> outputLines;
        int matchCount = 0;
        bool matchLimitReached = false;
        bool linesTruncated = false;
        for (size_t f = 0; f < files.size() && !matchLimitReached; ++f) {
            throwIfAborted(signal);
            const std::string full = searchIsDir ? joinPath(searchPath, files[f]) : searchPath;
            std::string content;
            std::string error;
            if (!readFileText(full, content, error)) continue;
            if (content.find('\0') != std::string::npos) continue;  // skip binary files
            std::vector<std::string> lines = splitLines(content);
            const std::string displayPath =
                searchIsDir ? (files[f].empty() ? basename(full) : files[f]) : basename(full);
            std::vector<bool> matched(lines.size(), false);
            for (size_t i = 0; i < lines.size(); ++i) {
                if (std::regex_search(lines[i], regex)) matched[i] = true;
            }
            for (size_t i = 0; i < lines.size() && !matchLimitReached; ++i) {
                if (!matched[i]) continue;
                const int start = std::max(0, static_cast<int>(i) - context);
                const int end = std::min(static_cast<int>(lines.size()) - 1,
                                         static_cast<int>(i) + context);
                for (int l = start; l <= end; ++l) {
                    bool wasTruncated = false;
                    std::string text = lines[static_cast<size_t>(l)];
                    if (!text.empty() && text[text.size() - 1] == '\r') text.erase(text.size() - 1);
                    text = truncateLongLine(text, kGrepMaxLineChars, wasTruncated);
                    if (wasTruncated) linesTruncated = true;
                    std::string lineOut;
                    if (l == static_cast<int>(i)) {
                        lineOut = displayPath + ":" + std::to_string(l + 1) + ": " + text;
                    } else {
                        lineOut = displayPath + "-" + std::to_string(l + 1) + "- " + text;
                    }
                    outputLines.push_back(lineOut);
                }
                matchCount++;
                if (matchCount >= effectiveLimit) {
                    // Peek if there is another match to know whether to report the limit.
                    matchLimitReached = true;
                }
            }
        }
        if (matchCount == 0) return textResult("No matches found");
        std::string rawOutput;
        for (size_t i = 0; i < outputLines.size(); ++i) {
            if (i > 0) rawOutput += "\n";
            rawOutput += outputLines[i];
        }
        Truncation trunc = truncateHead(rawOutput, std::numeric_limits<int>::max(), kDefaultMaxBytes);
        std::string output = trunc.content;
        std::vector<std::string> notices;
        if (matchLimitReached) {
            notices.push_back(std::to_string(effectiveLimit) +
                              " matches limit reached. Use limit=" +
                              std::to_string(effectiveLimit * 2) + " for more, or refine pattern");
        }
        if (trunc.truncated) notices.push_back(formatSizeBytes(kDefaultMaxBytes) + " limit reached");
        if (linesTruncated) {
            notices.push_back("Some lines truncated to 500 chars. Use read tool to see full lines");
        }
        if (!notices.empty()) {
            output += "\n\n[";
            for (size_t i = 0; i < notices.size(); ++i) {
                if (i > 0) output += ". ";
                output += notices[i];
            }
            output += "]";
        }
        AgentToolResult result = textResult(output);
        if (!notices.empty()) {
            result.hasDetails = true;
            result.details = Json::object();
            if (matchLimitReached) result.details["matchLimitReached"] = effectiveLimit;
            if (linesTruncated) result.details["linesTruncated"] = true;
        }
        return result;
    };
    return tool;
}

// ---------------------------------------------------------------------------
// find
// ---------------------------------------------------------------------------

AgentTool createFindTool(const std::string& cwd) {
    AgentTool tool;
    tool.name = "find";
    tool.label = "find";
    tool.description =
        "Search for files by glob pattern. Returns matching file paths relative to the search "
        "directory. Respects .gitignore. Output is truncated to 1000 results or 50KB (whichever is "
        "hit first).";
    tool.parameters = schemaObject();
    addProp(tool.parameters, "pattern",
            propString("Glob pattern relative to the search directory, e.g. 'src/**/*.ts'. Without "
                       "'/', e.g. '*.ts', it matches file names at any depth"),
            true);
    addProp(tool.parameters, "path", propString("Directory to search in (default: current directory)"), false);
    addProp(tool.parameters, "limit", propNumber("Maximum number of results (default: 1000)"), false);
    tool.execute = [cwd](const std::string&, const Json& params, AbortSignalPtr signal,
                         ToolUpdateFn) -> AgentToolResult {
        throwIfAborted(signal);
        const std::string pattern = params.value("pattern", std::string());
        const std::string path = params.find("path") != params.end() && params["path"].is_string()
                                     ? params["path"].get<std::string>()
                                     : std::string();
        const int effectiveLimit =
            params.find("limit") != params.end() && params["limit"].is_number()
                ? std::max(1, static_cast<int>(params["limit"].get<double>()))
                : kFindDefaultLimit;
        const std::string searchPath = resolvePath(path.empty() ? "." : path, cwd);
        if (!pathExists(searchPath)) throw std::runtime_error("Path not found: " + searchPath);
        if (!isDirectory(searchPath)) throw std::runtime_error("Not a directory: " + searchPath);
        std::vector<WalkEntry> walked;
        std::vector<std::string> ignore = readGitignore(searchPath);
        walkFiles(searchPath, ignore, walked);
        std::vector<std::string> results;
        bool limitReached = false;
        for (size_t i = 0; i < walked.size(); ++i) {
            throwIfAborted(signal);
            if (!globMatchesPath(pattern, walked[i].relativePath)) continue;
            if (walked[i].isDirectory) continue;
            if (static_cast<int>(results.size()) >= effectiveLimit) {
                limitReached = true;
                break;
            }
            results.push_back(walked[i].relativePath);
        }
        if (results.empty()) return textResult("No files found matching pattern");
        std::string rawOutput;
        for (size_t i = 0; i < results.size(); ++i) {
            if (i > 0) rawOutput += "\n";
            rawOutput += results[i];
        }
        Truncation trunc = truncateHead(rawOutput, std::numeric_limits<int>::max(), kDefaultMaxBytes);
        std::string output = trunc.content;
        std::vector<std::string> notices;
        if (limitReached) {
            notices.push_back(std::to_string(effectiveLimit) + " results limit reached. Use limit=" +
                              std::to_string(effectiveLimit * 2) + " for more, or refine pattern");
        }
        if (trunc.truncated) notices.push_back(formatSizeBytes(kDefaultMaxBytes) + " limit reached");
        if (!notices.empty()) {
            output += "\n\n[";
            for (size_t i = 0; i < notices.size(); ++i) {
                if (i > 0) output += ". ";
                output += notices[i];
            }
            output += "]";
        }
        AgentToolResult result = textResult(output);
        if (!notices.empty()) {
            result.hasDetails = true;
            result.details = Json::object();
            if (limitReached) result.details["resultLimitReached"] = effectiveLimit;
        }
        return result;
    };
    return tool;
}

// ---------------------------------------------------------------------------
// ls
// ---------------------------------------------------------------------------

AgentTool createLsTool(const std::string& cwd) {
    AgentTool tool;
    tool.name = "ls";
    tool.label = "ls";
    tool.description =
        "List directory contents. Returns entries sorted alphabetically, with '/' suffix for "
        "directories. Includes dotfiles. Output is truncated to 500 entries or 50KB (whichever is "
        "hit first).";
    tool.parameters = schemaObject();
    addProp(tool.parameters, "path", propString("Directory to list (default: current directory)"), false);
    addProp(tool.parameters, "limit", propNumber("Maximum number of entries to return (default: 500)"), false);
    tool.execute = [cwd](const std::string&, const Json& params, AbortSignalPtr signal,
                         ToolUpdateFn) -> AgentToolResult {
        throwIfAborted(signal);
        const std::string path = params.find("path") != params.end() && params["path"].is_string()
                                     ? params["path"].get<std::string>()
                                     : std::string();
        const int effectiveLimit =
            params.find("limit") != params.end() && params["limit"].is_number()
                ? std::max(1, static_cast<int>(params["limit"].get<double>()))
                : kLsDefaultLimit;
        const std::string dirPath = resolvePath(path.empty() ? "." : path, cwd);
        if (!pathExists(dirPath)) throw std::runtime_error("Path not found: " + dirPath);
        if (!isDirectory(dirPath)) throw std::runtime_error("Not a directory: " + dirPath);
        std::string error;
        std::vector<std::string> names = listDir(dirPath, &error);
        if (!error.empty()) throw std::runtime_error(error);
        std::sort(names.begin(), names.end(), [](const std::string& a, const std::string& b) {
            return toLowerText(a) < toLowerText(b);
        });
        std::vector<std::string> results;
        bool limitReached = false;
        for (size_t i = 0; i < names.size(); ++i) {
            if (static_cast<int>(results.size()) >= effectiveLimit) {
                limitReached = true;
                break;
            }
            const std::string full = joinPath(dirPath, names[i]);
            if (isDirectory(full)) results.push_back(names[i] + "/");
            else results.push_back(names[i]);
        }
        if (results.empty()) return textResult("(empty directory)");
        std::string rawOutput;
        for (size_t i = 0; i < results.size(); ++i) {
            if (i > 0) rawOutput += "\n";
            rawOutput += results[i];
        }
        Truncation trunc = truncateHead(rawOutput, std::numeric_limits<int>::max(), kDefaultMaxBytes);
        std::string output = trunc.content;
        std::vector<std::string> notices;
        if (limitReached) {
            notices.push_back(std::to_string(effectiveLimit) +
                              " entries limit reached. Use limit=" +
                              std::to_string(effectiveLimit * 2) + " for more");
        }
        if (trunc.truncated) notices.push_back(formatSizeBytes(kDefaultMaxBytes) + " limit reached");
        if (!notices.empty()) {
            output += "\n\n[";
            for (size_t i = 0; i < notices.size(); ++i) {
                if (i > 0) output += ". ";
                output += notices[i];
            }
            output += "]";
        }
        AgentToolResult result = textResult(output);
        if (!notices.empty()) {
            result.hasDetails = true;
            result.details = Json::object();
            if (limitReached) result.details["entryLimitReached"] = effectiveLimit;
        }
        return result;
    };
    return tool;
}

std::vector<AgentTool> createBuiltinTools(const std::string& cwd) {
    std::vector<AgentTool> tools;
    tools.push_back(createReadTool(cwd));
    tools.push_back(createBashTool(cwd));
    tools.push_back(createEditTool(cwd));
    tools.push_back(createWriteTool(cwd));
    tools.push_back(createGrepTool(cwd));
    tools.push_back(createFindTool(cwd));
    tools.push_back(createLsTool(cwd));
    return tools;
}

}  // namespace coding
}  // namespace pi
