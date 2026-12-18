#include <pi/coding/session.hpp>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <pi/ai/transcript.hpp>
#include <pi/coding/messages.hpp>
#include <pi/coding/util.hpp>

namespace pi {
namespace coding {

using ai::Json;
using ai::MessagePtr;

namespace {

inline bool has(const Json& j, const char* key) {
    return j.is_object() && j.find(key) != j.end();
}

std::string getString(const Json& j, const char* key, const std::string& fallback = "") {
    if (!has(j, key) || !j.at(key).is_string()) return fallback;
    return j.at(key).get<std::string>();
}

Json parseLine(const std::string& line, bool& ok) {
    ok = false;
    const std::string trimmed = trimText(line);
    if (trimmed.empty()) return Json();
    Json parsed = Json::parse(trimmed, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) return Json();
    ok = true;
    return parsed;
}

Json userContentAsArray(const Json& content) {
    if (content.is_string()) {
        Json blocks = Json::array();
        Json block = Json::object();
        block["type"] = "text";
        block["text"] = content.get<std::string>();
        blocks.push_back(block);
        return blocks;
    }
    return content;
}

Json normalizeMessageJson(Json message) {
    if (!message.is_object()) return message;
    const std::string role = getString(message, "role");
    if (role == "system") {
        if (!has(message, "content") || message.at("content").is_null()) message["content"] = "";
    } else if (role == "user" || role == "assistant" || role == "toolResult") {
        if (!has(message, "content") || message.at("content").is_null()) message["content"] = Json::array();
    }
    return message;
}

}  // namespace

SessionManager::SessionManager() : persist_(false), flushed_(false) {}

SessionManager::~SessionManager() {}

std::unique_ptr<SessionManager> SessionManager::create(const std::string& cwd, bool persist,
                                                       const std::string& customSessionDir,
                                                       const std::string& sessionFile,
                                                       const std::string& sessionId,
                                                       const std::string& parentSession) {
    std::unique_ptr<SessionManager> manager(new SessionManager());
    manager->cwd_ = resolvePath(cwd, currentDir());
    const std::string defaultDir = defaultSessionDir(manager->cwd_);
    manager->persist_ = persist;
    if (!customSessionDir.empty()) {
        const std::string normalized = resolvePath(customSessionDir, currentDir());
        manager->customSessionDir_ = normalized == defaultDir ? std::string() : normalized;
    }
    manager->sessionDir_ = manager->customSessionDir_.empty() ? defaultDir : manager->customSessionDir_;
    if (!sessionFile.empty()) {
        manager->switchSessionFile(sessionFile);
    } else {
        manager->newSession(sessionId, parentSession);
    }
    return manager;
}

std::string SessionManager::cwd() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cwd_;
}

std::string SessionManager::sessionId() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sessionId_;
}

std::string SessionManager::sessionFile() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sessionFile_;
}

bool SessionManager::isPersisted() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return persist_;
}

std::string SessionManager::sessionDir() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sessionDir_;
}

void SessionManager::newSession(const std::string& id, const std::string& parentSession) {
    std::lock_guard<std::mutex> lock(mutex_);
    initNewLocked(id, parentSession);
}

void SessionManager::initNewLocked(const std::string& id, const std::string& parentSession) {
    if (!id.empty() && !isValidSessionId(id)) {
        throw std::runtime_error(
            "Session id must be non-empty, contain only alphanumeric characters, '-', '_', and '.', "
            "and start and end with an alphanumeric character");
    }
    sessionId_ = id.empty() ? uuidV7() : id;
    const std::string timestamp = isoNow();
    Json header = Json::object();
    header["type"] = "session";
    header["version"] = kCurrentSessionVersion;
    header["id"] = sessionId_;
    header["timestamp"] = timestamp;
    header["cwd"] = cwd_;
    if (!parentSession.empty()) header["parentSession"] = parentSession;
    fileEntries_.clear();
    fileEntries_.push_back(header);
    byId_.clear();
    labels_.clear();
    labelTimestamps_.clear();
    leafId_.clear();
    flushed_ = false;
    if (persist_) {
        sessionFile_ = joinPath(sessionDir_,
                                sanitizeFileTimestamp(timestamp) + "_" + sessionId_ + ".jsonl");
    }
}

void SessionManager::switchSessionFile(const std::string& path) {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string resolved = resolvePath(path, currentDir());
    sessionFile_ = resolved;
    if (!pathExists(resolved)) {
        initNewLocked("", "");
        sessionFile_ = resolved;  // preserve explicit path
        return;
    }
    std::string content;
    std::string error;
    if (!readFileText(resolved, content, error)) throw std::runtime_error(error);
    std::vector<Json> entries;
    std::vector<std::string> lines = splitLines(content);
    for (size_t i = 0; i < lines.size(); ++i) {
        bool ok = false;
        Json entry = parseLine(lines[i], ok);
        if (ok) entries.push_back(entry);
    }
    if (entries.empty()) {
        if (!content.empty()) {
            throw std::runtime_error("Session file is not a valid pi session: " + resolved);
        }
        initNewLocked("", "");
        sessionFile_ = resolved;
        rewriteFileLocked();
        flushed_ = true;
        return;
    }
    loadEntriesLocked(entries);
    flushed_ = true;
}

void SessionManager::loadFileLocked(const std::string& path) {
    switchSessionFile(path);
}

void SessionManager::loadEntriesLocked(const std::vector<Json>& entries) {
    Json header;
    std::vector<Json> body;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].is_object() && getString(entries[i], "type") == "session" && !header.is_object()) {
            header = entries[i];
        } else {
            body.push_back(entries[i]);
        }
    }
    if (!header.is_object()) {
        initNewLocked("", "");
        for (size_t i = 0; i < entries.size(); ++i) fileEntries_.push_back(entries[i]);
        buildIndexLocked();
        return;
    }

    // Migration to the current version (tree ids and the v3 custom role rename).
    bool migrated = false;
    int version = has(header, "version") && header.at("version").is_number()
                      ? static_cast<int>(header.at("version").get<double>())
                      : 1;
    if (version < kCurrentSessionVersion) {
        migrated = true;
        header["version"] = kCurrentSessionVersion;
    }
    sessionId_ = getString(header, "id");

    std::vector<Json> normalizedBody;
    std::string previousId;
    for (size_t i = 0; i < body.size(); ++i) {
        Json entry = body[i];
        if (version < 2) {
            std::string id = getString(entry, "id");
            if (id.empty()) {
                id = shortEntryId();
                entry["id"] = id;
            }
            if (!has(entry, "parentId")) {
                entry["parentId"] = previousId.empty() ? Json() : Json(previousId);
            }
            previousId = id;
        }
        if (has(entry, "type") && getString(entry, "type") == "message" &&
            has(entry, "message") && entry.at("message").is_object() &&
            getString(entry.at("message"), "role") == "hookMessage") {
            entry["message"]["role"] = "custom";
            migrated = true;
        }
        normalizedBody.push_back(entry);
    }

    fileEntries_.clear();
    fileEntries_.push_back(header);
    fileEntries_.insert(fileEntries_.end(), normalizedBody.begin(), normalizedBody.end());
    buildIndexLocked();
    if (migrated && persist_ && !sessionFile_.empty()) {
        rewriteFileLocked();
    }
}

void SessionManager::buildIndexLocked() {
    byId_.clear();
    labels_.clear();
    labelTimestamps_.clear();
    leafId_.clear();
    for (size_t i = 1; i < fileEntries_.size(); ++i) {
        const Json& entry = fileEntries_[i];
        const std::string id = getString(entry, "id");
        if (id.empty()) continue;
        byId_[id] = i;
        leafId_ = id;
        if (getString(entry, "type") == "label") {
            const std::string target = getString(entry, "targetId");
            if (has(entry, "label") && entry.at("label").is_string() &&
                !entry.at("label").get<std::string>().empty()) {
                labels_[target] = entry.at("label").get<std::string>();
                labelTimestamps_[target] = getString(entry, "timestamp");
            } else {
                labels_.erase(target);
                labelTimestamps_.erase(target);
            }
        }
    }
}

bool SessionManager::hasConversationLocked() const {
    for (size_t i = 1; i < fileEntries_.size(); ++i) {
        const Json& entry = fileEntries_[i];
        if (getString(entry, "type") != "message") continue;
        if (!has(entry, "message") || !entry.at("message").is_object()) continue;
        const std::string role = getString(entry.at("message"), "role");
        if (role == "user" || role == "assistant") return true;
    }
    return false;
}

void SessionManager::rewriteFileLocked() {
    if (!persist_ || sessionFile_.empty()) return;
    if (!ensureDir(dirname(sessionFile_))) {
        throw std::runtime_error("Cannot create session directory: " + dirname(sessionFile_));
    }
    std::string content;
    for (size_t i = 0; i < fileEntries_.size(); ++i) {
        content += fileEntries_[i].dump();
        content += "\n";
    }
    std::string error;
    if (!writeFileText(sessionFile_, content, error)) throw std::runtime_error(error);
}

void SessionManager::persistEntryLocked(const Json& entry) {
    if (!persist_ || sessionFile_.empty()) return;
    if (!flushed_) {
        if (!hasConversationLocked()) return;
        rewriteFileLocked();
        flushed_ = true;
        return;
    }
    std::string error;
    if (!appendFileText(sessionFile_, entry.dump() + "\n", error)) {
        throw std::runtime_error(error);
    }
}

std::string SessionManager::generateIdLocked() const {
    for (int attempt = 0; attempt < 100; ++attempt) {
        const std::string id = shortEntryId();
        if (byId_.find(id) == byId_.end()) return id;
    }
    return randomUuid();
}

std::string SessionManager::appendEntryLocked(Json entry) {
    const std::string id = generateIdLocked();
    const std::string timestamp = isoNow();
    entry["id"] = id;
    entry["parentId"] = leafId_.empty() ? Json() : Json(leafId_);
    entry["timestamp"] = timestamp;

    const std::string previousLeaf = leafId_;
    fileEntries_.push_back(entry);
    byId_[id] = fileEntries_.size() - 1;
    leafId_ = id;
    if (getString(entry, "type") == "label") {
        const std::string target = getString(entry, "targetId");
        if (has(entry, "label") && entry.at("label").is_string() &&
            !entry.at("label").get<std::string>().empty()) {
            labels_[target] = entry.at("label").get<std::string>();
            labelTimestamps_[target] = timestamp;
        } else {
            labels_.erase(target);
            labelTimestamps_.erase(target);
        }
    }
    try {
        persistEntryLocked(entry);
    } catch (...) {
        fileEntries_.pop_back();
        byId_.erase(id);
        leafId_ = previousLeaf;
        throw;
    }
    return id;
}

std::string SessionManager::appendMessage(const MessagePtr& message) {
    std::lock_guard<std::mutex> lock(mutex_);
    Json entry = Json::object();
    entry["type"] = "message";
    entry["message"] = message ? message->toJson() : Json::object();
    return appendEntryLocked(entry);
}

std::string SessionManager::appendThinkingLevelChange(const std::string& level) {
    std::lock_guard<std::mutex> lock(mutex_);
    Json entry = Json::object();
    entry["type"] = "thinking_level_change";
    entry["thinkingLevel"] = level;
    return appendEntryLocked(entry);
}

std::string SessionManager::appendModelChange(const std::string& provider,
                                              const std::string& modelId) {
    std::lock_guard<std::mutex> lock(mutex_);
    Json entry = Json::object();
    entry["type"] = "model_change";
    entry["provider"] = provider;
    entry["modelId"] = modelId;
    return appendEntryLocked(entry);
}

std::string SessionManager::appendUsage(const std::string& kind, const std::string& provider,
                                        const std::string& model, const ai::Usage& usage,
                                        const std::string& note) {
    std::lock_guard<std::mutex> lock(mutex_);
    Json entry = Json::object();
    entry["type"] = "usage";
    entry["kind"] = kind;
    entry["provider"] = provider;
    entry["model"] = model;
    entry["usage"] = usage.toJson();
    if (!note.empty()) entry["note"] = note;
    return appendEntryLocked(entry);
}

std::string SessionManager::appendCompaction(const std::string& summary,
                                             const std::string& firstKeptEntryId,
                                             double tokensBefore, bool hasSystemMessage,
                                             const Json& systemMessage, bool hasDetails,
                                             const Json& details, bool hasUsage,
                                             const ai::Usage& usage, bool fromHook) {
    std::lock_guard<std::mutex> lock(mutex_);
    Json entry = Json::object();
    entry["type"] = "compaction";
    entry["summary"] = summary;
    entry["firstKeptEntryId"] = firstKeptEntryId;
    entry["tokensBefore"] = tokensBefore;
    if (hasSystemMessage) entry["systemMessage"] = systemMessage;
    if (hasDetails) entry["details"] = details;
    if (hasUsage) entry["usage"] = usage.toJson();
    if (fromHook) entry["fromHook"] = true;
    const std::string id = appendEntryLocked(entry);
    if (firstKeptEntryId.empty()) {
        // Retain-none compaction stores its own id: patch the entry in memory and on disk.
        for (size_t i = 1; i < fileEntries_.size(); ++i) {
            if (getString(fileEntries_[i], "id") == id) {
                fileEntries_[i]["firstKeptEntryId"] = id;
            }
        }
        if (persist_ && flushed_ && !sessionFile_.empty()) rewriteFileLocked();
    }
    return id;
}

std::string SessionManager::appendBranchSummary(const std::string& fromId,
                                                const std::string& summary, bool hasDetails,
                                                const Json& details, bool hasUsage,
                                                const ai::Usage& usage, bool fromHook) {
    std::lock_guard<std::mutex> lock(mutex_);
    Json entry = Json::object();
    entry["type"] = "branch_summary";
    entry["fromId"] = fromId;
    entry["summary"] = summary;
    if (hasDetails) entry["details"] = details;
    if (hasUsage) entry["usage"] = usage.toJson();
    if (fromHook) entry["fromHook"] = true;
    return appendEntryLocked(entry);
}

std::string SessionManager::appendCustomEntry(const std::string& customType, bool hasData,
                                              const Json& data) {
    std::lock_guard<std::mutex> lock(mutex_);
    Json entry = Json::object();
    entry["type"] = "custom";
    entry["customType"] = customType;
    if (hasData) entry["data"] = data;
    return appendEntryLocked(entry);
}

std::string SessionManager::appendCustomMessageEntry(const std::string& customType,
                                                     const Json& content, bool display,
                                                     bool hasDetails, const Json& details) {
    std::lock_guard<std::mutex> lock(mutex_);
    Json entry = Json::object();
    entry["type"] = "custom_message";
    entry["customType"] = customType;
    entry["content"] = content;
    entry["display"] = display;
    if (hasDetails) entry["details"] = details;
    return appendEntryLocked(entry);
}

std::string SessionManager::appendLabel(const std::string& targetId, bool hasLabel,
                                        const std::string& label) {
    std::lock_guard<std::mutex> lock(mutex_);
    Json entry = Json::object();
    entry["type"] = "label";
    entry["targetId"] = targetId;
    if (hasLabel) entry["label"] = label;
    return appendEntryLocked(entry);
}

std::string SessionManager::appendSessionInfo(const std::string& name) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::string sanitized;
    for (size_t i = 0; i < name.size(); ++i) {
        if (name[i] == '\r' || name[i] == '\n') {
            if (!sanitized.empty() && sanitized[sanitized.size() - 1] != ' ') sanitized += ' ';
        } else {
            sanitized += name[i];
        }
    }
    sanitized = trimText(sanitized);
    Json entry = Json::object();
    entry["type"] = "session_info";
    entry["name"] = sanitized;
    return appendEntryLocked(entry);
}

std::string SessionManager::appendContextEdit(const std::string& targetId, const Json& replacement) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (byId_.find(targetId) == byId_.end()) {
        throw std::runtime_error("Entry " + targetId + " not found");
    }
    if (!replacement.is_null()) {
        if (!replacement.is_object() || !has(replacement, "content") ||
            (!replacement.at("content").is_string() && !replacement.at("content").is_array())) {
            throw std::runtime_error("Context edit replacement must be null or contain string/array content");
        }
    }
    Json entry = Json::object();
    entry["type"] = "context_edit";
    entry["targetId"] = targetId;
    entry["replacement"] = replacement;
    return appendEntryLocked(entry);
}

Json SessionManager::header() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (fileEntries_.empty()) return Json::object();
    return fileEntries_[0];
}

std::vector<Json> SessionManager::entries() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<Json> out;
    for (size_t i = 1; i < fileEntries_.size(); ++i) out.push_back(fileEntries_[i]);
    return out;
}

std::string SessionManager::leafId() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return leafId_;
}

bool SessionManager::setLeaf(const std::string& entryId) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (entryId.empty()) {
        leafId_.clear();
        return true;
    }
    if (byId_.find(entryId) == byId_.end()) return false;
    leafId_ = entryId;
    return true;
}

std::string SessionManager::sessionNameLocked() const {
    for (size_t i = fileEntries_.size(); i > 1; --i) {
        const Json& entry = fileEntries_[i - 1];
        if (getString(entry, "type") == "session_info") {
            const std::string name = trimText(getString(entry, "name"));
            if (name.empty()) return "";
            return name;
        }
    }
    return "";
}

bool SessionManager::hasSessionName() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !sessionNameLocked().empty();
}

std::string SessionManager::sessionName() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sessionNameLocked();
}

std::vector<Json> SessionManager::buildPathLocked(const std::string& leafId) const {
    std::vector<Json> path;
    if (fileEntries_.size() <= 1) return path;
    std::string current = leafId;
    if (current.empty()) {
        // The leaf is the last entry; empty leafId means explicitly null.
        if (leafId_.empty()) return path;
    }
    std::string walk = leafId.empty() ? leafId_ : leafId;
    int guard = 0;
    while (!walk.empty() && guard++ < 100000) {
        std::map<std::string, size_t>::const_iterator it = byId_.find(walk);
        if (it == byId_.end()) break;
        const Json& entry = fileEntries_[it->second];
        path.push_back(entry);
        walk = getString(entry, "parentId");
    }
    std::reverse(path.begin(), path.end());
    return path;
}

std::vector<Json> SessionManager::buildContextEntriesLocked(const std::string& leafId) const {
    const std::vector<Json> path = buildPathLocked(leafId);
    int compactionIdx = -1;
    for (size_t i = 0; i < path.size(); ++i) {
        if (getString(path[i], "type") == "compaction") compactionIdx = static_cast<int>(i);
    }
    if (compactionIdx < 0) return path;
    const Json& compaction = path[static_cast<size_t>(compactionIdx)];
    const std::string firstKept = getString(compaction, "firstKeptEntryId");
    std::vector<Json> out;
    out.push_back(compaction);
    bool foundFirstKept = false;
    for (int i = 0; i < compactionIdx; ++i) {
        const Json& entry = path[static_cast<size_t>(i)];
        if (getString(entry, "id") == firstKept) foundFirstKept = true;
        if (!foundFirstKept) continue;
        if (getString(entry, "type") == "message" && has(entry, "message") &&
            getString(entry.at("message"), "role") == "system") {
            continue;
        }
        out.push_back(entry);
    }
    for (size_t i = static_cast<size_t>(compactionIdx) + 1; i < path.size(); ++i) {
        out.push_back(path[i]);
    }
    return out;
}

std::vector<Json> SessionManager::buildContextEntries() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return buildContextEntriesLocked(leafId_);
}

SessionContext SessionManager::buildSessionContextLocked(const std::string& leafId) const {
    SessionContext context;
    const std::vector<Json> path = buildPathLocked(leafId);
    for (size_t i = 0; i < path.size(); ++i) {
        const Json& entry = path[i];
        const std::string type = getString(entry, "type");
        if (type == "thinking_level_change") {
            context.thinkingLevel = getString(entry, "thinkingLevel", "off");
        } else if (type == "model_change") {
            context.hasModel = true;
            context.modelProvider = getString(entry, "provider");
            context.modelId = getString(entry, "modelId");
        } else if (type == "message" && has(entry, "message") &&
                   getString(entry.at("message"), "role") == "assistant") {
            context.hasModel = true;
            context.modelProvider = getString(entry.at("message"), "provider");
            context.modelId = getString(entry.at("message"), "model");
        }
    }

    const std::vector<Json> contextEntries = buildContextEntriesLocked(leafId);
    std::map<std::string, Json> edits;
    for (size_t i = 0; i < contextEntries.size(); ++i) {
        if (getString(contextEntries[i], "type") == "context_edit") {
            edits[getString(contextEntries[i], "targetId")] = contextEntries[i];
        }
    }

    for (size_t index = 0; index < contextEntries.size(); ++index) {
        const Json& entry = contextEntries[index];
        const std::string type = getString(entry, "type");
        if (type == "compaction" && index > 0) continue;

        std::vector<MessagePtr> produced;
        if (type == "message") {
            if (has(entry, "message")) {
                produced.push_back(ai::messageFromJson(normalizeMessageJson(entry.at("message"))));
            }
        } else if (type == "custom_message") {
            const Json content = has(entry, "content") ? entry.at("content") : Json::array();
            produced.push_back(createCustomMessage(getString(entry, "customType"), content,
                                                   entry.value("display", false),
                                                   has(entry, "details"),
                                                   has(entry, "details") ? entry.at("details") : Json(),
                                                   parseIsoMillis(getString(entry, "timestamp"))));
        } else if (type == "branch_summary" && !getString(entry, "summary").empty()) {
            produced.push_back(createBranchSummaryMessage(getString(entry, "summary"),
                                                          getString(entry, "fromId"),
                                                          parseIsoMillis(getString(entry, "timestamp"))));
        } else if (type == "compaction") {
            if (has(entry, "systemMessage") && entry.at("systemMessage").is_object()) {
                produced.push_back(ai::messageFromJson(normalizeMessageJson(entry.at("systemMessage"))));
            }
            produced.push_back(createCompactionSummaryMessage(
                getString(entry, "summary"), entry.value("tokensBefore", 0.0),
                parseIsoMillis(getString(entry, "timestamp"))));
        }

        const std::string entryId = getString(entry, "id");
        std::map<std::string, Json>::const_iterator editIt = edits.find(entryId);
        if (editIt != edits.end()) {
            const Json& replacement = editIt->second.at("replacement");
            if (replacement.is_null()) {
                produced.clear();
            } else {
                const Json& newContent = replacement.at("content");
                for (size_t m = 0; m < produced.size(); ++m) {
                    Json payload = produced[m]->toJson();
                    const std::string role = getString(payload, "role");
                    if (role != "user" && role != "assistant" && role != "toolResult" && role != "custom") {
                        continue;
                    }
                    Json content = newContent;
                    if ((role == "assistant" || role == "toolResult") && newContent.is_string()) {
                        Json blocks = Json::array();
                        Json block = Json::object();
                        block["type"] = "text";
                        block["text"] = newContent.get<std::string>();
                        blocks.push_back(block);
                        content = blocks;
                    }
                    if (role == "assistant") {
                        const Json oldContent = payload["content"];
                        payload["content"] = content;
                        // Keep assistant content blocks with valid roles; parse from JSON.
                        std::shared_ptr<ai::AssistantMessage> assistant =
                            ai::AssistantMessage::fromJson(payload);
                        produced[m] = assistant;
                    } else if (role == "toolResult") {
                        std::shared_ptr<ai::ToolResultMessage> result =
                            ai::ToolResultMessage::fromJson(payload);
                        result->content = ai::contentBlocksFromJson(content);
                        produced[m] = result;
                    } else {
                        payload["content"] = content;
                        produced[m] = ai::messageFromJson(payload);
                    }
                }
            }
        }

        for (size_t m = 0; m < produced.size(); ++m) context.messages.push_back(produced[m]);
    }
    return context;
}

SessionContext SessionManager::buildSessionContext() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return buildSessionContextLocked(leafId_);
}

Json SessionManager::treeLocked() const {
    struct Node {
        Json entry;
    };
    std::map<std::string, size_t> nodeIndex;
    std::vector<Node> nodes;
    for (size_t i = 1; i < fileEntries_.size(); ++i) {
        Node node;
        node.entry = fileEntries_[i];
        nodeIndex[getString(fileEntries_[i], "id")] = nodes.size();
        nodes.push_back(node);
    }
    std::map<std::string, std::vector<size_t> > childrenByParent;
    std::vector<size_t> roots;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const std::string parentId = getString(nodes[i].entry, "parentId");
        std::map<std::string, size_t>::const_iterator parent = nodeIndex.find(parentId);
        if (parentId.empty() || parent == nodeIndex.end() || parent->second == i) {
            roots.push_back(i);
        } else {
            childrenByParent[parentId].push_back(i);
        }
    }
    struct Builder {
        const std::vector<Node>& nodes;
        const std::map<std::string, std::vector<size_t> >& children;
        const std::map<std::string, std::string>& labels;
        const std::map<std::string, std::string>& labelTimestamps;

        Json build(size_t i) const {
            const Node& node = nodes[i];
            Json out = Json::object();
            out["entry"] = node.entry;
            Json kids = Json::array();
            const std::string id = getString(node.entry, "id");
            std::map<std::string, std::vector<size_t> >::const_iterator it = children.find(id);
            if (it != children.end()) {
                for (size_t k = 0; k < it->second.size(); ++k) kids.push_back(build(it->second[k]));
            }
            out["children"] = kids;
            std::map<std::string, std::string>::const_iterator label = labels.find(id);
            if (label != labels.end()) out["label"] = label->second;
            std::map<std::string, std::string>::const_iterator ts = labelTimestamps.find(id);
            if (ts != labelTimestamps.end()) out["labelTimestamp"] = ts->second;
            return out;
        }
    };
    Builder builder = {nodes, childrenByParent, labels_, labelTimestamps_};
    Json result = Json::array();
    for (size_t r = 0; r < roots.size(); ++r) result.push_back(builder.build(roots[r]));
    return result;
}

Json SessionManager::tree() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return treeLocked();
}

}  // namespace coding
}  // namespace pi
