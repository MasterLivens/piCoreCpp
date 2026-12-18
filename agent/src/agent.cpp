#include <pi/agent/agent.hpp>

#include <chrono>
#include <stdexcept>

#include <pi/agent/agent_loop.hpp>
#include <pi/agent/stream_fn.hpp>

namespace pi {
namespace agent {

namespace {

Model defaultModel() {
    Model m;
    m.id = "unknown";
    m.name = "unknown";
    m.api = "unknown";
    m.provider = "unknown";
    m.baseUrl = "";
    m.reasoning = false;
    m.contextWindow = 0;
    m.maxTokens = 0;
    Json cost = Json::object();
    cost["input"] = 0;
    cost["output"] = 0;
    cost["cacheRead"] = 0;
    cost["cacheWrite"] = 0;
    m.cost = cost;
    return m;
}

std::vector<MessagePtr> defaultConvertToLlm(const std::vector<MessagePtr>& messages) {
    std::vector<MessagePtr> out;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (!messages[i]) continue;
        const std::string role = messages[i]->role();
        if (role == "system" || role == "user" || role == "assistant" || role == "toolResult") {
            out.push_back(messages[i]);
        }
    }
    return out;
}

MessagePtr makeUserMessage(const std::string& text, const std::vector<ContentBlock>& images) {
    std::shared_ptr<ai::UserMessage> message(new ai::UserMessage());
    Json blocks = Json::array();
    Json textBlock = Json::object();
    textBlock["type"] = "text";
    textBlock["text"] = text;
    blocks.push_back(textBlock);
    for (size_t i = 0; i < images.size(); ++i) {
        if (images[i].kind == ContentBlock::Kind::Image) {
            blocks.push_back(ContentBlock::makeImage(images[i].data, images[i].mimeType).toJson());
        } else {
            blocks.push_back(images[i].toJson());
        }
    }
    message->content = blocks;
    message->timestamp = ai::nowMillis();
    return message;
}

bool allSystem(const std::vector<MessagePtr>& messages) {
    for (size_t i = 0; i < messages.size(); ++i) {
        if (!messages[i] || messages[i]->role() != "system") return false;
    }
    return true;
}

std::shared_future<void> readyFuture() {
    std::shared_ptr<std::promise<void> > promise(new std::promise<void>());
    promise->set_value();
    return promise->get_future().share();
}

std::shared_future<void> failedFuture(const std::string& message) {
    std::shared_ptr<std::promise<void> > promise(new std::promise<void>());
    promise->set_exception(std::make_exception_ptr(std::runtime_error(message)));
    return promise->get_future().share();
}

}  // namespace

// ---------------------------------------------------------------------------
// State and options
// ---------------------------------------------------------------------------

AgentState::AgentState() : thinkingLevel("off"), isStreaming(false), hasErrorMessage(false) {}

AgentInitialState::AgentInitialState()
    : hasSystemPrompt(false), hasModel(false), hasThinkingLevel(false) {}

AgentOptions::AgentOptions()
    : hasStreamFn(false),
      steeringMode(QueueMode::OneAtATime),
      followUpMode(QueueMode::OneAtATime),
      hasSessionId(false),
      hasTransport(false),
      hasMaxRetryDelayMs(false),
      hasThinkingBudgets(false),
      toolExecution(ToolExecutionMode::Parallel),
      hasIdentity(false) {}

struct Agent::ActiveRun {
    AbortSignalPtr signal;
    std::shared_future<void> future;
};

struct Agent::PendingQueue {
    mutable std::mutex mutex;
    std::vector<MessagePtr> messages;
    QueueMode mode;

    explicit PendingQueue(QueueMode initialMode) : mode(initialMode) {}

    void enqueue(const MessagePtr& message) {
        std::lock_guard<std::mutex> lock(mutex);
        messages.push_back(message);
    }

    bool hasItems() const {
        std::lock_guard<std::mutex> lock(mutex);
        return !messages.empty();
    }

    std::vector<MessagePtr> peekLocked() const {
        if (mode == QueueMode::All) return messages;
        if (messages.empty()) return std::vector<MessagePtr>();
        std::vector<MessagePtr> out;
        out.push_back(messages[0]);
        return out;
    }

    std::vector<MessagePtr> peek() const {
        std::lock_guard<std::mutex> lock(mutex);
        return peekLocked();
    }

    std::vector<MessagePtr> drain() {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<MessagePtr> out;
        if (mode == QueueMode::All) {
            out.swap(messages);
        } else if (!messages.empty()) {
            out.push_back(messages[0]);
            messages.erase(messages.begin());
        }
        return out;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        messages.clear();
    }
};

// ---------------------------------------------------------------------------
// Agent
// ---------------------------------------------------------------------------

Agent::Agent(const AgentOptions& options)
    : convertToLlm(options.convertToLlm),
      transformContext(options.transformContext),
      streamFunction(options.streamFn),
      getApiKey(options.getApiKey),
      beforeToolCall(options.beforeToolCall),
      afterToolCall(options.afterToolCall),
      missingToolError(options.missingToolError),
      finishTurn(options.finishTurn),
      prepareRequest(options.prepareRequest),
      prepareNextTurnWithContext(options.prepareNextTurnWithContext),
      prepareNextTurn(options.prepareNextTurn),
      hasSessionId(options.hasSessionId),
      sessionId(options.sessionId),
      hasThinkingBudgets(options.hasThinkingBudgets),
      thinkingBudgets(options.thinkingBudgets),
      hasTransport(options.hasTransport),
      transport(options.transport),
      hasMaxRetryDelayMs(options.hasMaxRetryDelayMs),
      maxRetryDelayMs(options.maxRetryDelayMs),
      toolExecution(options.toolExecution),
      hasIdentity(options.hasIdentity),
      identity(options.identity),
      streamOptions(options.streamOptions),
      nextListenerId_(1),
      workerDone_(true) {
    if (!convertToLlm) convertToLlm = defaultConvertToLlm;

    const AgentInitialState& initial = options.initialState;
    std::vector<AgentTool> tools = initial.tools;
    std::vector<MessagePtr> messages = initial.messages;
    std::vector<ToolDef> declarations;
    for (size_t i = 0; i < tools.size(); ++i) declarations.push_back(tools[i].declaration());
    std::shared_ptr<SystemMessage> initialMessage =
        ai::createInitialSystemMessage(initial.hasSystemPrompt, initial.systemPrompt, declarations);
    if (initialMessage && (messages.empty() || messages[0]->role() != "system")) {
        messages.insert(messages.begin(), initialMessage);
    }
    state_.tools = tools;
    state_.messages = messages;
    state_.model = initial.hasModel ? initial.model : defaultModel();
    state_.thinkingLevel = initial.hasThinkingLevel ? initial.thinkingLevel : "off";
    syncSystemPrompt();

    steeringQueue_.reset(new PendingQueue(options.steeringMode));
    followUpQueue_.reset(new PendingQueue(options.followUpMode));

    if (options.streamOptions.hasTransport) {
        hasTransport = true;
        transport = options.streamOptions.transport;
    }
    if (options.streamOptions.hasMaxRetryDelayMs) {
        hasMaxRetryDelayMs = true;
        maxRetryDelayMs = options.streamOptions.maxRetryDelayMs;
    }
}

Agent::~Agent() {
    AbortSignalPtr sig = signal();
    if (sig) sig->abort();
    if (worker_.joinable()) {
        worker_.join();
    }
}

int Agent::subscribe(const AgentListenerFn& listener) {
    std::lock_guard<std::mutex> lock(listenerMutex_);
    const int id = nextListenerId_++;
    listeners_.push_back(std::make_pair(id, listener));
    return id;
}

void Agent::unsubscribe(int id) {
    std::lock_guard<std::mutex> lock(listenerMutex_);
    for (size_t i = 0; i < listeners_.size(); ++i) {
        if (listeners_[i].first == id) {
            listeners_.erase(listeners_.begin() + static_cast<std::ptrdiff_t>(i));
            return;
        }
    }
}

const AgentState& Agent::state() const { return state_; }

void Agent::setTools(const std::vector<AgentTool>& tools) { state_.tools = tools; }

void Agent::setMessages(const std::vector<MessagePtr>& messages) {
    state_.messages = messages;
    syncSystemPrompt();
}

void Agent::setModel(const Model& model) { state_.model = model; }

void Agent::setThinkingLevel(const std::string& level) { state_.thinkingLevel = level; }

QueueMode Agent::steeringMode() const { return steeringQueue_->mode; }

void Agent::setSteeringMode(QueueMode mode) {
    std::lock_guard<std::mutex> lock(steeringQueue_->mutex);
    steeringQueue_->mode = mode;
}

QueueMode Agent::followUpMode() const { return followUpQueue_->mode; }

void Agent::setFollowUpMode(QueueMode mode) {
    std::lock_guard<std::mutex> lock(followUpQueue_->mutex);
    followUpQueue_->mode = mode;
}

void Agent::steer(const MessagePtr& message) { steeringQueue_->enqueue(message); }
void Agent::followUp(const MessagePtr& message) { followUpQueue_->enqueue(message); }
void Agent::clearSteeringQueue() { steeringQueue_->clear(); }
void Agent::clearFollowUpQueue() { followUpQueue_->clear(); }

void Agent::clearAllQueues() {
    clearSteeringQueue();
    clearFollowUpQueue();
}

bool Agent::hasQueuedMessages() const {
    return steeringQueue_->hasItems() || followUpQueue_->hasItems();
}

std::vector<MessagePtr> Agent::peekQueuedMessages() const {
    std::vector<MessagePtr> steering = steeringQueue_->peek();
    if (!steering.empty()) return steering;
    return followUpQueue_->peek();
}

std::vector<MessagePtr> Agent::peekSteeringQueue() const { return steeringQueue_->peek(); }

std::vector<MessagePtr> Agent::peekFollowUpQueue() const { return followUpQueue_->peek(); }

AbortSignalPtr Agent::signal() const {
    std::lock_guard<std::mutex> lock(runMutex_);
    return activeRun_ ? activeRun_->signal : AbortSignalPtr();
}

void Agent::abort() {
    AbortSignalPtr sig = signal();
    if (sig) sig->abort();
}

std::shared_future<void> Agent::waitForIdle() const {
    std::lock_guard<std::mutex> lock(runMutex_);
    if (activeRun_) return activeRun_->future;
    return readyFuture();
}

void Agent::syncSystemPrompt() { state_.systemPrompt = ai::getCurrentSystemPrompt(state_.messages); }

void Agent::reset() {
    {
        std::lock_guard<std::mutex> lock(runMutex_);
        if (activeRun_) {
            throw std::runtime_error("Agent is already processing. Wait for completion before resetting.");
        }
    }
    std::shared_ptr<SystemMessage> baseline = ai::getCurrentSystemMessage(state_.messages);
    std::vector<MessagePtr> next;
    if (baseline) next.push_back(baseline);
    state_.messages = next;
    state_.isStreaming.store(false);
    state_.streamingMessage.reset();
    state_.pendingToolCalls.clear();
    state_.hasErrorMessage = false;
    state_.errorMessage.clear();
    clearFollowUpQueue();
    clearSteeringQueue();
    syncSystemPrompt();
}

std::shared_future<void> Agent::rejected(const std::string& message) const {
    return failedFuture(message);
}

std::vector<MessagePtr> Agent::normalizePromptInput(const std::vector<MessagePtr>& messages) const {
    return messages;
}

std::shared_future<void> Agent::prompt(const MessagePtr& message) {
    std::vector<MessagePtr> messages;
    messages.push_back(message);
    return prompt(messages);
}

std::shared_future<void> Agent::prompt(const std::vector<MessagePtr>& messages) {
    {
        std::lock_guard<std::mutex> lock(runMutex_);
        if (activeRun_) {
            return rejected(
                "Agent is already processing a prompt. Use steer() or followUp() to queue messages, or "
                "wait for completion.");
        }
    }
    return runPromptMessages(messages, false);
}

std::shared_future<void> Agent::prompt(const std::string& text) {
    return prompt(text, std::vector<ContentBlock>());
}

std::shared_future<void> Agent::prompt(const std::string& text,
                                       const std::vector<ContentBlock>& images) {
    MessagePtr message = makeUserMessage(text, images);
    return prompt(message);
}

std::shared_future<void> Agent::continueRun() {
    {
        std::lock_guard<std::mutex> lock(runMutex_);
        if (activeRun_) {
            return rejected("Agent is already processing. Wait for completion before continuing.");
        }
    }
    if (state_.messages.empty() || allSystem(state_.messages)) {
        return rejected("No messages to continue from");
    }
    const std::string lastRole = state_.messages.back()->role();
    if (lastRole == "assistant") {
        std::vector<MessagePtr> queuedSteering = steeringQueue_->drain();
        if (!queuedSteering.empty()) {
            return runPromptMessages(queuedSteering, true);
        }
        std::vector<MessagePtr> queuedFollowUps = followUpQueue_->drain();
        if (!queuedFollowUps.empty()) {
            return runPromptMessages(queuedFollowUps, false);
        }
        return rejected("Cannot continue from message role: assistant");
    }
    return runContinuation();
}

AgentContext Agent::createContextSnapshot() const {
    AgentContext context;
    context.messages = state_.messages;
    context.tools = state_.tools;
    return context;
}

AgentLoopConfig Agent::createLoopConfig(bool skipInitialSteeringPoll) const {
    AgentLoopConfig config;
    config.model = state_.model;
    config.hasReasoning = !state_.thinkingLevel.empty() && state_.thinkingLevel != "off";
    config.reasoning = config.hasReasoning ? state_.thinkingLevel : "";
    config.hasSessionId = hasSessionId;
    config.sessionId = sessionId;
    config.hasTransport = hasTransport;
    config.transport = transport;
    config.hasIdentity = hasIdentity;
    config.identity = identity;
    config.toolExecution = toolExecution;
    config.streamOptions = streamOptions;
    if (hasMaxRetryDelayMs) {
        config.streamOptions.hasMaxRetryDelayMs = true;
        config.streamOptions.maxRetryDelayMs = maxRetryDelayMs;
    }
    if (hasThinkingBudgets) {
        config.streamOptions.hasThinkingBudgets = true;
        config.streamOptions.thinkingBudgets = thinkingBudgets;
    }
    if (hasTransport) {
        config.streamOptions.hasTransport = true;
        config.streamOptions.transport = transport;
    }
    config.convertToLlm = convertToLlm;
    config.transformContext = transformContext;
    config.getApiKey = getApiKey;
    config.finishTurn = finishTurn;
    config.prepareRequest = prepareRequest;
    if (prepareNextTurnWithContext) {
        std::function<AgentLoopTurnUpdate(const AgentTurnContext&, AbortSignalPtr)> fn =
            prepareNextTurnWithContext;
        config.prepareNextTurn = [this, fn](const AgentTurnContext& ctx) {
            return fn(ctx, this->signal());
        };
    } else if (prepareNextTurn) {
        std::function<AgentLoopTurnUpdate(AbortSignalPtr)> fn = prepareNextTurn;
        config.prepareNextTurn = [this, fn](const AgentTurnContext&) { return fn(this->signal()); };
    }
    config.beforeToolCall = beforeToolCall;
    config.afterToolCall = afterToolCall;
    config.missingToolError = missingToolError;

    std::shared_ptr<bool> skipFlag(new bool(skipInitialSteeringPoll));
    PendingQueue* steering = steeringQueue_.get();
    PendingQueue* followUp = followUpQueue_.get();
    config.getSteeringMessages = [steering, skipFlag]() {
        if (*skipFlag) {
            *skipFlag = false;
            return std::vector<MessagePtr>();
        }
        return steering->drain();
    };
    config.getFollowUpMessages = [followUp]() { return followUp->drain(); };
    return config;
}

std::shared_future<void> Agent::runPromptMessages(const std::vector<MessagePtr>& messages,
                                                  bool skipInitialSteeringPoll) {
    return runWithLifecycle([this, messages, skipInitialSteeringPoll](AbortSignalPtr signal) {
        runAgentLoop(messages,
                     createContextSnapshot(),
                     createLoopConfig(skipInitialSteeringPoll),
                     [this](const AgentEvent& event) { processEvents(event); },
                     signal,
                     streamFunction);
    });
}

std::shared_future<void> Agent::runContinuation() {
    return runWithLifecycle([this](AbortSignalPtr signal) {
        runAgentLoopContinue(createContextSnapshot(),
                             createLoopConfig(false),
                             [this](const AgentEvent& event) { processEvents(event); },
                             signal,
                             streamFunction);
    });
}

void Agent::joinPreviousWorker() {
    if (worker_.joinable()) {
        worker_.join();
    }
}

std::shared_future<void> Agent::runWithLifecycle(
    const std::function<void(AbortSignalPtr)>& executor) {
    std::lock_guard<std::mutex> lock(runMutex_);
    if (activeRun_) {
        return rejected("Agent is already processing.");
    }
    joinPreviousWorker();
    return startRun(executor);
}

std::shared_future<void> Agent::startRun(const std::function<void(AbortSignalPtr)>& executor) {
    std::shared_ptr<ActiveRun> run(new ActiveRun());
    run->signal = AbortSignal::create();
    std::shared_ptr<std::promise<void> > promise(new std::promise<void>());
    run->future = promise->get_future().share();
    activeRun_ = run;
    currentSignal_ = run->signal;

    state_.isStreaming.store(true);
    state_.streamingMessage.reset();
    state_.hasErrorMessage = false;
    state_.errorMessage.clear();

    AbortSignalPtr signal = run->signal;
    worker_ = std::thread([this, promise, signal, executor]() {
        try {
            executor(signal);
        } catch (const std::exception& e) {
            handleRunFailure(std::string(e.what()), signal->aborted());
        } catch (...) {
            handleRunFailure(std::string("Unknown error"), signal->aborted());
        }
        finishRun();
        promise->set_value();
    });
    return run->future;
}

void Agent::handleRunFailure(const std::string& message, bool aborted) {
    std::shared_ptr<AssistantMessage> failure(new AssistantMessage());
    failure->content.push_back(ContentBlock::makeText(""));
    failure->api = state_.model.api;
    failure->provider = state_.model.provider;
    failure->model = state_.model.id;
    failure->usage = Usage::empty();
    failure->stopReason = aborted ? "aborted" : "error";
    failure->hasErrorMessage = true;
    failure->errorMessage = message;
    failure->timestamp = ai::nowMillis();

    try {
        AgentEvent start;
        start.type = AgentEvent::Type::MessageStart;
        start.message = failure;
        processEvents(start);

        AgentEvent end;
        end.type = AgentEvent::Type::MessageEnd;
        end.message = failure;
        processEvents(end);

        AgentEvent turnEnd;
        turnEnd.type = AgentEvent::Type::TurnEnd;
        turnEnd.message = failure;
        processEvents(turnEnd);

        AgentEvent agentEnd;
        agentEnd.type = AgentEvent::Type::AgentEnd;
        agentEnd.messages.push_back(failure);
        processEvents(agentEnd);
    } catch (...) {
        // A throwing listener during failure reporting must not escape the worker thread.
    }
}

void Agent::finishRun() {
    std::lock_guard<std::mutex> lock(runMutex_);
    state_.isStreaming.store(false);
    state_.streamingMessage.reset();
    state_.pendingToolCalls.clear();
    activeRun_.reset();
    currentSignal_.reset();
    workerDone_ = true;
}

void Agent::processEvents(const AgentEvent& event) {
    switch (event.type) {
        case AgentEvent::Type::MessageStart:
            state_.streamingMessage = event.message;
            break;
        case AgentEvent::Type::MessageUpdate:
            state_.streamingMessage = event.message;
            break;
        case AgentEvent::Type::MessageEnd:
            state_.streamingMessage.reset();
            if (event.message) state_.messages.push_back(event.message);
            syncSystemPrompt();
            break;
        case AgentEvent::Type::ToolExecutionStart:
            state_.pendingToolCalls.insert(event.toolCallId);
            break;
        case AgentEvent::Type::ToolExecutionEnd:
            state_.pendingToolCalls.erase(event.toolCallId);
            break;
        case AgentEvent::Type::TurnEnd: {
            std::shared_ptr<AssistantMessage> assistant =
                event.message ? std::dynamic_pointer_cast<AssistantMessage>(event.message)
                              : std::shared_ptr<AssistantMessage>();
            if (assistant && assistant->hasErrorMessage && !assistant->errorMessage.empty()) {
                state_.hasErrorMessage = true;
                state_.errorMessage = assistant->errorMessage;
            }
            break;
        }
        case AgentEvent::Type::AgentEnd:
            state_.streamingMessage.reset();
            break;
        default:
            break;
    }

    AbortSignalPtr sig = currentSignal_;
    if (!sig) {
        throw std::runtime_error("Agent listener invoked outside active run");
    }
    std::vector<std::pair<int, AgentListenerFn> > snapshot;
    {
        std::lock_guard<std::mutex> lock(listenerMutex_);
        snapshot = listeners_;
    }
    for (size_t i = 0; i < snapshot.size(); ++i) {
        snapshot[i].second(event, sig);
    }
}

}  // namespace agent
}  // namespace pi
