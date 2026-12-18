#ifndef PI_CODING_AGENT_SESSION_HPP
#define PI_CODING_AGENT_SESSION_HPP

#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <pi/agent/agent.hpp>
#include <pi/coding/session.hpp>
#include <pi/coding/tools.hpp>

namespace pi {
namespace coding {

struct AgentSessionOptions {
    std::string cwd;
    bool persist;
    std::string customSessionDir;
    std::string sessionFile;
    std::string sessionId;
    std::string parentSession;
    bool hasModelOverride;
    ai::Model model;
    std::string thinkingLevel;  // empty: use session/default
    std::string appendSystemPrompt;
    std::string apiKey;
    std::vector<std::string> selectedTools;

    AgentSessionOptions();
};

struct PromptOutcome {
    std::string disposition;  // "started" | "queued" | "handled"
    std::shared_future<void> future;
};

struct BashOutcome {
    std::string output;
    bool hasExitCode;
    int exitCode;
    bool cancelled;
    bool truncated;

    BashOutcome() : hasExitCode(false), exitCode(0), cancelled(false), truncated(false) {}
};

// High-level coding-agent session: an Agent wired to built-in tools, a
// JSONL session store, system prompt management, model/thinking settings and
// JSON event emission compatible with the print/json/RPC protocols.
class AgentSession {
public:
    typedef std::function<void(const ai::Json&)> EventSink;

    static std::unique_ptr<AgentSession> create(const AgentSessionOptions& options);
    ~AgentSession();

    void setEventSink(const EventSink& sink);

    PromptOutcome prompt(const std::string& message, const ai::Json& images,
                         const std::string& streamingBehavior);
    std::string steerMessage(const std::string& message, const ai::Json& images);
    std::string followUpMessage(const std::string& message, const ai::Json& images);
    void abort();
    std::shared_future<void> waitForIdle();
    void waitForSettle();
    ai::Json clearQueue();

    const ai::Model& model() const;
    std::string thinkingLevel() const;
    bool isStreaming() const;
    bool isCompacting() const { return false; }
    std::string steeringModeName() const;
    std::string followUpModeName() const;
    void setSteeringModeName(const std::string& mode);
    void setFollowUpModeName(const std::string& mode);
    std::string sessionFile() const;
    std::string sessionId() const;
    bool hasSessionName() const;
    std::string sessionName() const;
    std::vector<ai::MessagePtr> messages() const;
    std::size_t pendingMessageCount() const;

    SessionManager& sessions();
    const SessionManager& sessions() const;

    bool setModel(const std::string& provider, const std::string& modelId);
    std::vector<ai::Model> availableModels() const;
    void setThinkingLevel(const std::string& level);
    std::vector<std::string> availableThinkingLevels() const;
    std::string cycleThinkingLevel();

    void newSession(const std::string& parentSession = "");
    void switchSession(const std::string& path);
    void setSessionName(const std::string& name);
    std::string lastAssistantText() const;
    ai::Json sessionStats() const;
    ai::Json forkMessages() const;
    ai::Json sessionState() const;

    BashOutcome executeBash(const std::string& command, bool excludeFromContext,
                            const std::string& eventId);
    void abortBash();

    void appendCustomEntryForTest(const std::string& customType, const ai::Json& data);

private:
    AgentSession();

    void initialize(const AgentSessionOptions& options);
    void subscribeAgent();
    void handleAgentEvent(const agent::AgentEvent& event);
    void emit(const ai::Json& event);
    void emitQueueUpdate();
    void syncSystemPromptIfNeeded();
    void bindTranscriptFromSession(bool appendSystemIfMissing);
    ai::MessagePtr buildUserMessage(const std::string& text, const ai::Json& images) const;
    ai::Json agentEventToJson(const agent::AgentEvent& event) const;
    static ai::Json toolResultToJson(const agent::AgentToolResult& result);
    static ai::Json messageToJson(const ai::MessagePtr& message);
    bool hasSystemMessageEntryLocked() const;

    std::unique_ptr<SessionManager> sessions_;
    std::unique_ptr<agent::Agent> agent_;
    std::vector<agent::AgentTool> tools_;
    std::vector<ai::Model> models_;
    std::string cwd_;
    std::string appendSystemPrompt_;
    bool systemPersisted_;
    std::string apiKey_;
    std::string lastThinkingLevel_;
    bool hasEventSink_;
    EventSink eventSink_;
    mutable std::mutex mutex_;
    ai::AbortSignalPtr bashSignal_;
    std::thread settleThread_;
    bool destroyed_;
};

}  // namespace coding
}  // namespace pi

#endif
