#ifndef PI_CODING_SESSION_HPP
#define PI_CODING_SESSION_HPP

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <pi/ai/types.hpp>

namespace pi {
namespace coding {

const int kCurrentSessionVersion = 3;

struct SessionContext {
    std::vector<ai::MessagePtr> messages;
    std::string thinkingLevel;
    bool hasModel;
    std::string modelProvider;
    std::string modelId;

    SessionContext() : thinkingLevel("off"), hasModel(false) {}
};

// Append-only JSONL session store compatible with Pi's session file format
// (version 3): header line plus tree entries linked by id/parentId.
class SessionManager {
public:
    // Creates or loads a session.
    //  - sessionFile non-empty: load that file (or initialize an empty/missing one).
    //  - otherwise a new session is created; persist=false keeps it in memory.
    static std::unique_ptr<SessionManager> create(const std::string& cwd,
                                                  bool persist,
                                                  const std::string& customSessionDir,
                                                  const std::string& sessionFile,
                                                  const std::string& sessionId,
                                                  const std::string& parentSession);

    ~SessionManager();

    std::string cwd() const;
    std::string sessionId() const;
    std::string sessionFile() const;
    bool isPersisted() const;
    std::string sessionDir() const;

    void newSession(const std::string& id = "", const std::string& parentSession = "");
    void switchSessionFile(const std::string& path);

    std::string appendMessage(const ai::MessagePtr& message);
    std::string appendThinkingLevelChange(const std::string& level);
    std::string appendModelChange(const std::string& provider, const std::string& modelId);
    std::string appendUsage(const std::string& kind, const std::string& provider,
                            const std::string& model, const ai::Usage& usage, const std::string& note = "");
    std::string appendCompaction(const std::string& summary, const std::string& firstKeptEntryId,
                                 double tokensBefore, bool hasSystemMessage,
                                 const ai::Json& systemMessage, bool hasDetails,
                                 const ai::Json& details, bool hasUsage, const ai::Usage& usage,
                                 bool fromHook);
    std::string appendBranchSummary(const std::string& fromId, const std::string& summary,
                                    bool hasDetails, const ai::Json& details, bool hasUsage,
                                    const ai::Usage& usage, bool fromHook);
    std::string appendCustomEntry(const std::string& customType, bool hasData, const ai::Json& data);
    std::string appendCustomMessageEntry(const std::string& customType, const ai::Json& content,
                                         bool display, bool hasDetails, const ai::Json& details);
    std::string appendLabel(const std::string& targetId, bool hasLabel, const std::string& label);
    std::string appendSessionInfo(const std::string& name);
    std::string appendContextEdit(const std::string& targetId, const ai::Json& replacement);

    // Header and entries (excluding the session header). The returned values are copies.
    ai::Json header() const;
    std::vector<ai::Json> entries() const;
    std::string leafId() const;  // empty string when no leaf (JSON null)
    bool setLeaf(const std::string& entryId);

    bool hasSessionName() const;
    std::string sessionName() const;

    // Tree of entries: [{entry, children, label?, labelTimestamp?}, ...].
    ai::Json tree() const;

    // Compaction-aware entry path and finalized model context.
    std::vector<ai::Json> buildContextEntries() const;
    SessionContext buildSessionContext() const;

private:
    SessionManager();

    void initNewLocked(const std::string& id, const std::string& parentSession);
    void loadFileLocked(const std::string& path);
    void loadEntriesLocked(const std::vector<ai::Json>& fileEntries);
    void buildIndexLocked();
    void rewriteFileLocked();
    void persistEntryLocked(const ai::Json& entry);
    bool hasConversationLocked() const;
    std::string appendEntryLocked(ai::Json entry);
    std::string generateIdLocked() const;
    std::vector<ai::Json> buildPathLocked(const std::string& leafId) const;
    std::vector<ai::Json> buildContextEntriesLocked(const std::string& leafId) const;
    SessionContext buildSessionContextLocked(const std::string& leafId) const;
    ai::Json treeLocked() const;
    std::string sessionNameLocked() const;

    mutable std::mutex mutex_;
    std::string cwd_;
    std::string sessionDir_;
    std::string customSessionDir_;
    std::string sessionFile_;
    bool persist_;
    bool flushed_;
    std::string sessionId_;
    std::vector<ai::Json> fileEntries_;  // header first, then entries
    std::map<std::string, size_t> byId_; // entry id -> index in fileEntries_
    std::map<std::string, std::string> labels_;
    std::map<std::string, std::string> labelTimestamps_;
    std::string leafId_;                 // empty string means null
};

}  // namespace coding
}  // namespace pi

#endif
