#ifndef PI_AGENT_AGENT_HPP
#define PI_AGENT_AGENT_HPP

#include <atomic>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <pi/agent/types.hpp>

namespace pi {
namespace agent {

struct AgentState {
    std::string systemPrompt;
    Model model;
    std::string thinkingLevel;
    std::vector<AgentTool> tools;
    std::vector<MessagePtr> messages;
    std::atomic<bool> isStreaming;
    MessagePtr streamingMessage;  // null when none
    std::set<std::string> pendingToolCalls;
    bool hasErrorMessage;
    std::string errorMessage;

    AgentState();
};

struct AgentInitialState {
    bool hasSystemPrompt;
    std::string systemPrompt;
    bool hasModel;
    Model model;
    bool hasThinkingLevel;
    std::string thinkingLevel;
    std::vector<AgentTool> tools;
    std::vector<MessagePtr> messages;

    AgentInitialState();
};

struct AgentOptions {
    AgentInitialState initialState;
    ConvertToLlmFn convertToLlm;
    TransformContextFn transformContext;
    bool hasStreamFn;
    StreamFn streamFn;
    GetApiKeyFn getApiKey;
    BeforeToolCallFn beforeToolCall;
    AfterToolCallFn afterToolCall;
    MissingToolErrorFn missingToolError;
    FinishTurnFn finishTurn;
    PrepareRequestFn prepareRequest;
    std::function<AgentLoopTurnUpdate(const AgentTurnContext&, AbortSignalPtr)> prepareNextTurnWithContext;
    // Legacy prepareNextTurn only receives the active signal.
    std::function<AgentLoopTurnUpdate(AbortSignalPtr)> prepareNextTurn;
    QueueMode steeringMode;
    QueueMode followUpMode;
    bool hasSessionId;
    std::string sessionId;
    bool hasTransport;
    std::string transport;
    bool hasMaxRetryDelayMs;
    double maxRetryDelayMs;
    bool hasThinkingBudgets;
    Json thinkingBudgets;
    ToolExecutionMode toolExecution;
    bool hasIdentity;
    ClientIdentity identity;
    // Shared stream callbacks/options (onPayload, onResponse,
    // onProviderStreamEvent, temperature, headers, metadata, ...).
    StreamOptions streamOptions;

    AgentOptions();
};

typedef std::function<void(const AgentEvent&, AbortSignalPtr)> AgentListenerFn;

// Stateful wrapper around the low-level agent loop. One run executes at a time
// on a worker thread; steer/followUp/abort are safe from other threads. Events
// are delivered synchronously in subscription order on the run thread.
class Agent {
public:
    explicit Agent(const AgentOptions& options = AgentOptions());
    ~Agent();

    Agent(const Agent&) = delete;
    Agent& operator=(const Agent&) = delete;

    // Returns an unsubscribe id. Listener promises map to blocking callbacks;
    // a listener throwing fails the run.
    int subscribe(const AgentListenerFn& listener);
    void unsubscribe(int id);

    const AgentState& state() const;

    void setTools(const std::vector<AgentTool>& tools);
    void setMessages(const std::vector<MessagePtr>& messages);
    void setModel(const Model& model);
    void setThinkingLevel(const std::string& level);

    // Public mutable configuration (mirrors Agent's public fields).
    ConvertToLlmFn convertToLlm;
    TransformContextFn transformContext;
    StreamFn streamFunction;
    GetApiKeyFn getApiKey;
    BeforeToolCallFn beforeToolCall;
    AfterToolCallFn afterToolCall;
    MissingToolErrorFn missingToolError;
    FinishTurnFn finishTurn;
    PrepareRequestFn prepareRequest;
    std::function<AgentLoopTurnUpdate(const AgentTurnContext&, AbortSignalPtr)> prepareNextTurnWithContext;
    std::function<AgentLoopTurnUpdate(AbortSignalPtr)> prepareNextTurn;
    bool hasSessionId;
    std::string sessionId;
    bool hasThinkingBudgets;
    Json thinkingBudgets;
    bool hasTransport;
    std::string transport;
    bool hasMaxRetryDelayMs;
    double maxRetryDelayMs;
    ToolExecutionMode toolExecution;
    bool hasIdentity;
    ClientIdentity identity;
    StreamOptions streamOptions;

    QueueMode steeringMode() const;
    void setSteeringMode(QueueMode mode);
    QueueMode followUpMode() const;
    void setFollowUpMode(QueueMode mode);

    // Queue a message to inject after the current assistant turn finishes.
    void steer(const MessagePtr& message);
    // Queue a message to run only after the agent would otherwise stop.
    void followUp(const MessagePtr& message);
    void clearSteeringQueue();
    void clearFollowUpQueue();
    void clearAllQueues();
    bool hasQueuedMessages() const;
    // Preview messages selected for the next turn without consuming them.
    std::vector<MessagePtr> peekQueuedMessages() const;
    // Full queue contents (for queue_update events and clear_queue).
    std::vector<MessagePtr> peekSteeringQueue() const;
    std::vector<MessagePtr> peekFollowUpQueue() const;

    AbortSignalPtr signal() const;
    void abort();

    // Waits for the active run and its listeners. Returns a ready future when idle.
    std::shared_future<void> waitForIdle() const;

    // The error text of a call naming a tool the agent does not have.
    // (Stored in missingToolError on AgentLoopConfig.)

    // Clear conversation state and queues while retaining the replayed
    // prompt/tool baseline. Throws when a run is active.
    void reset();

    std::shared_future<void> prompt(const MessagePtr& message);
    std::shared_future<void> prompt(const std::vector<MessagePtr>& messages);
    std::shared_future<void> prompt(const std::string& text);
    std::shared_future<void> prompt(const std::string& text, const std::vector<ContentBlock>& images);
    std::shared_future<void> continueRun();

private:
    struct ActiveRun;
    struct PendingQueue;

    std::weak_ptr<AbortSignal> activeSignal() const;

    std::shared_future<void> rejected(const std::string& message) const;
    std::shared_future<void> runPromptMessages(const std::vector<MessagePtr>& messages,
                                               bool skipInitialSteeringPoll);
    std::shared_future<void> runContinuation();
    std::shared_future<void> runWithLifecycle(
        const std::function<void(AbortSignalPtr)>& executor);
    std::shared_future<void> startRun(const std::function<void(AbortSignalPtr)>& executor);
    void joinPreviousWorker();
    void handleRunFailure(const std::string& message, bool aborted);
    void finishRun();
    void processEvents(const AgentEvent& event);
    AgentContext createContextSnapshot() const;
    AgentLoopConfig createLoopConfig(bool skipInitialSteeringPoll) const;
    std::vector<MessagePtr> normalizePromptInput(const std::vector<MessagePtr>& messages) const;
    void syncSystemPrompt();
    void emitFailureEvent(const AgentEvent& event);

    AgentState state_;
    std::vector<std::pair<int, AgentListenerFn> > listeners_;
    mutable std::mutex listenerMutex_;
    int nextListenerId_;

    std::unique_ptr<PendingQueue> steeringQueue_;
    std::unique_ptr<PendingQueue> followUpQueue_;

    mutable std::mutex runMutex_;
    std::shared_ptr<ActiveRun> activeRun_;
    AbortSignalPtr currentSignal_;
    std::thread worker_;
    bool workerDone_;
};

}  // namespace agent
}  // namespace pi

#endif
