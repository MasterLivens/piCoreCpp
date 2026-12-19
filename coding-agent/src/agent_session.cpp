#include <pi/coding/agent_session.hpp>

#include <algorithm>
#include <chrono>
#include <sstream>
#include <stdexcept>

#include <pi/ai/transcript.hpp>
#include <pi/coding/messages.hpp>
#include <pi/coding/models.hpp>
#include <pi/coding/providers.hpp>
#include <pi/coding/system_prompt.hpp>
#include <pi/coding/util.hpp>

namespace pi {
namespace coding {

using namespace pi::ai;

namespace {

Json stringArray(const std::vector<std::string>& values) {
    Json arr = Json::array();
    for (size_t i = 0; i < values.size(); ++i) arr.push_back(values[i]);
    return arr;
}

Json emptyImages() { return Json::array(); }

std::vector<ToolDef> toolDeclarations(const std::vector<agent::AgentTool>& tools) {
    std::vector<ToolDef> declarations;
    for (size_t i = 0; i < tools.size(); ++i) declarations.push_back(tools[i].declaration());
    return declarations;
}

std::string messageTextForQueue(const MessagePtr& message) {
    if (!message) return "";
    Json j = message->toJson();
    if (j.value("role", std::string()) == "user") return messageText(j.value("content", Json("")));
    return messageText(j.value("content", Json("")));
}

bool messageHasText(const Json& message) {
    if (message.find("content") == message.end()) return false;
    const Json& content = message.at("content");
    if (content.is_string()) return !trimText(content.get<std::string>()).empty();
    if (content.is_array()) {
        for (size_t i = 0; i < content.size(); ++i) {
            const Json& block = content[i];
            if (block.is_object() && block.value("type", std::string()) == "text" &&
                !trimText(block.value("text", std::string())).empty()) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace

AgentSessionOptions::AgentSessionOptions()
    : persist(true), hasModelOverride(false) {}

AgentSession::AgentSession()
    : systemPersisted_(false), hasEventSink_(false), destroyed_(false) {}

AgentSession::~AgentSession() {
    destroyed_ = true;
    if (agent_) agent_->abort();
    if (settleThread_.joinable()) settleThread_.join();
    if (agent_) agent_.reset();
}

std::unique_ptr<AgentSession> AgentSession::create(const AgentSessionOptions& options) {
    std::unique_ptr<AgentSession> session(new AgentSession());
    session->initialize(options);
    return session;
}

void AgentSession::initialize(const AgentSessionOptions& options) {
    cwd_ = resolvePath(options.cwd.empty() ? currentDir() : options.cwd, currentDir());
    appendSystemPrompt_ = options.appendSystemPrompt;
    apiKey_ = options.apiKey;
    sessions_ = SessionManager::create(cwd_, options.persist, options.customSessionDir,
                                       options.sessionFile, options.sessionId,
                                       options.parentSession);

    SessionContext loaded = sessions_->buildSessionContext();
    Model model;
    if (options.hasModelOverride) {
        model = options.model;
    } else if (loaded.hasModel) {
        model = makeModel(loaded.modelProvider, loaded.modelId);
    } else {
        model = makeModel("openai", "gpt-4o");
    }
    models_.clear();
    models_.push_back(model);
    // Keep the persisted model available too when the CLI selected a different one.
    if (loaded.hasModel && (loaded.modelProvider != model.provider || loaded.modelId != model.id)) {
        models_.push_back(makeModel(loaded.modelProvider, loaded.modelId));
    }

    std::string thinking = options.thinkingLevel;
    if (thinking.empty()) thinking = loaded.thinkingLevel;
    if (thinking.empty()) thinking = "off";
    thinking = clampThinkingLevel(model, thinking);
    lastThinkingLevel_ = thinking;

    tools_ = createBuiltinTools(cwd_);

    bool hasLeadingSystem = false;
    for (size_t i = 0; i < loaded.messages.size(); ++i) {
        if (loaded.messages[i] && loaded.messages[i]->role() == "system") {
            hasLeadingSystem = true;
            break;
        }
    }
    std::vector<MessagePtr> initialMessages = loaded.messages;
    if (!hasLeadingSystem) {
        SystemPromptState promptState =
            buildSystemPromptState(cwd_, model, toolDeclarations(tools_), appendSystemPrompt_);
        std::shared_ptr<SystemMessage> initial(new SystemMessage());
        initial->content = "";
        initial->hasSections = true;
        initial->sections = promptState.sections;
        initial->hasToolsAdded = true;
        initial->toolsAdded = toolDeclarations(tools_);
        initial->timestamp = nowMillis();
        initialMessages.insert(initialMessages.begin(), initial);
    }

    agent::AgentOptions agentOptions;
    agentOptions.hasStreamFn = true;
    agentOptions.streamFn = makeProviderStreamFn();
    agentOptions.initialState.hasModel = true;
    agentOptions.initialState.model = model;
    agentOptions.initialState.hasThinkingLevel = true;
    agentOptions.initialState.thinkingLevel = thinking;
    agentOptions.initialState.tools = tools_;
    agentOptions.initialState.messages = initialMessages;
    agentOptions.convertToLlm = coding::convertToLlm;
    if (!apiKey_.empty()) {
        agentOptions.streamOptions.hasApiKey = true;
        agentOptions.streamOptions.apiKey = apiKey_;
    }
    agent_.reset(new agent::Agent(agentOptions));

    systemPersisted_ = hasLeadingSystem;
    subscribeAgent();
}

void AgentSession::setEventSink(const EventSink& sink) {
    std::lock_guard<std::mutex> lock(mutex_);
    eventSink_ = sink;
    hasEventSink_ = static_cast<bool>(sink);
}

void AgentSession::emit(const Json& event) {
    EventSink sink;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!hasEventSink_ || destroyed_) return;
        sink = eventSink_;
    }
    sink(event);
}

ai::Json AgentSession::toolResultToJson(const agent::AgentToolResult& result) {
    Json j = Json::object();
    Json content = Json::array();
    for (size_t i = 0; i < result.content.size(); ++i) content.push_back(result.content[i].toJson());
    j["content"] = content;
    if (result.hasDetails) j["details"] = result.details;
    if (result.hasStructuredContent) j["structuredContent"] = result.structuredContent;
    if (result.hasUsage) j["usage"] = result.usage.toJson();
    return j;
}

ai::Json AgentSession::messageToJson(const ai::MessagePtr& message) {
    return message ? message->toJson() : Json();
}

ai::Json AgentSession::agentEventToJson(const agent::AgentEvent& event) const {
    switch (event.type) {
        case agent::AgentEvent::Type::AgentStart: {
            Json j = Json::object();
            j["type"] = "agent_start";
            return j;
        }
        case agent::AgentEvent::Type::TurnStart: {
            Json j = Json::object();
            j["type"] = "turn_start";
            return j;
        }
        case agent::AgentEvent::Type::MessageStart: {
            Json j = Json::object();
            j["type"] = "message_start";
            j["message"] = messageToJson(event.message);
            return j;
        }
        case agent::AgentEvent::Type::MessageUpdate: {
            Json j = Json::object();
            j["type"] = "message_update";
            std::shared_ptr<AssistantMessage> assistant =
                event.message ? std::dynamic_pointer_cast<AssistantMessage>(event.message)
                              : std::shared_ptr<AssistantMessage>();
            j["usage"] = assistant ? assistant->usage.toJson() : Usage::empty().toJson();
            // Build the wire delta directly: never serialize the cumulative partial
            // message here (it grows with every delta and would make this quadratic).
            const AssistantMessageEvent& assistantEvent = event.assistantMessageEvent;
            Json delta = Json::object();
            delta["type"] = assistantEvent.typeName();
            switch (assistantEvent.type) {
                case AssistantMessageEvent::Type::TextStart:
                case AssistantMessageEvent::Type::ThinkingStart:
                case AssistantMessageEvent::Type::ToolCallStart:
                    delta["contentIndex"] = assistantEvent.contentIndex;
                    if (assistantEvent.type == AssistantMessageEvent::Type::ToolCallStart) {
                        const int index = assistantEvent.contentIndex;
                        if (assistantEvent.partial && index >= 0 &&
                            static_cast<size_t>(index) < assistantEvent.partial->content.size()) {
                            const ContentBlock& block =
                                assistantEvent.partial->content[static_cast<size_t>(index)];
                            if (block.kind == ContentBlock::Kind::ToolCall) {
                                delta["id"] = block.toolCall.id;
                                delta["toolName"] = block.toolCall.name;
                            }
                        }
                    }
                    break;
                case AssistantMessageEvent::Type::TextDelta:
                case AssistantMessageEvent::Type::ThinkingDelta:
                case AssistantMessageEvent::Type::ToolCallDelta:
                    delta["contentIndex"] = assistantEvent.contentIndex;
                    delta["delta"] = assistantEvent.delta;
                    break;
                case AssistantMessageEvent::Type::TextEnd:
                case AssistantMessageEvent::Type::ThinkingEnd:
                    delta["contentIndex"] = assistantEvent.contentIndex;
                    delta["content"] = assistantEvent.content;
                    break;
                case AssistantMessageEvent::Type::ToolCallEnd:
                    delta["contentIndex"] = assistantEvent.contentIndex;
                    delta["toolCall"] = assistantEvent.toolCall.toJson();
                    break;
                case AssistantMessageEvent::Type::Done:
                    delta["reason"] = assistantEvent.reason;
                    delta["message"] =
                        assistantEvent.message ? assistantEvent.message->toJson() : Json();
                    break;
                case AssistantMessageEvent::Type::Error:
                    delta["reason"] = assistantEvent.reason;
                    delta["error"] = assistantEvent.error ? assistantEvent.error->toJson() : Json();
                    break;
            }
            if (assistantEvent.type == AssistantMessageEvent::Type::Start) {
                // `start` carries no fields on the wire.
            }
            j["assistantMessageEvent"] = delta;
            return j;
        }
        case agent::AgentEvent::Type::MessageEnd: {
            Json j = Json::object();
            j["type"] = "message_end";
            j["message"] = messageToJson(event.message);
            return j;
        }
        case agent::AgentEvent::Type::ToolExecutionStart: {
            Json j = Json::object();
            j["type"] = "tool_execution_start";
            j["toolCallId"] = event.toolCallId;
            j["toolName"] = event.toolName;
            j["args"] = event.args;
            return j;
        }
        case agent::AgentEvent::Type::ToolExecutionUpdate: {
            Json j = Json::object();
            j["type"] = "tool_execution_update";
            j["toolCallId"] = event.toolCallId;
            j["toolName"] = event.toolName;
            j["args"] = event.args;
            j["partialResult"] = toolResultToJson(event.result);
            return j;
        }
        case agent::AgentEvent::Type::ToolExecutionEnd: {
            Json j = Json::object();
            j["type"] = "tool_execution_end";
            j["toolCallId"] = event.toolCallId;
            j["toolName"] = event.toolName;
            j["result"] = toolResultToJson(event.result);
            j["isError"] = event.isError;
            if (event.hasDurationMs) j["durationMs"] = event.durationMs;
            return j;
        }
        case agent::AgentEvent::Type::TurnEnd: {
            Json j = Json::object();
            j["type"] = "turn_end";
            j["message"] = messageToJson(event.message);
            Json results = Json::array();
            for (size_t i = 0; i < event.toolResults.size(); ++i) {
                results.push_back(messageToJson(event.toolResults[i]));
            }
            j["toolResults"] = results;
            return j;
        }
        case agent::AgentEvent::Type::AgentEnd: {
            Json j = Json::object();
            j["type"] = "agent_end";
            Json messagesJson = Json::array();
            for (size_t i = 0; i < event.messages.size(); ++i) {
                messagesJson.push_back(messageToJson(event.messages[i]));
            }
            j["messages"] = messagesJson;
            j["willRetry"] = false;
            return j;
        }
    }
    Json j = Json::object();
    j["type"] = "unknown";
    return j;
}

void AgentSession::handleAgentEvent(const agent::AgentEvent& event) {
    if (event.type == agent::AgentEvent::Type::MessageEnd && event.message) {
        if (event.message->role() == "assistant") {
            std::shared_ptr<AssistantMessage> assistant =
                std::dynamic_pointer_cast<AssistantMessage>(event.message);
            if (!assistant || assistant->stopReason == "pending") {
                // Pending assistant messages are not persisted.
            } else {
                sessions_->appendMessage(event.message);
            }
        } else {
            sessions_->appendMessage(event.message);
        }
    }
    Json jsonEvent = agentEventToJson(event);
    emit(jsonEvent);
}

void AgentSession::subscribeAgent() {
    agent_->subscribe([this](const agent::AgentEvent& event, AbortSignalPtr) {
        handleAgentEvent(event);
    });
}

bool AgentSession::hasSystemMessageEntryLocked() const {
    std::vector<Json> contextEntries = sessions_->buildContextEntries();
    for (size_t i = 0; i < contextEntries.size(); ++i) {
        if (contextEntries[i].value("type", std::string()) == "message" &&
            contextEntries[i].find("message") != contextEntries[i].end() &&
            contextEntries[i].at("message").is_object() &&
            contextEntries[i].at("message").value("role", std::string()) == "system") {
            return true;
        }
    }
    return false;
}

void AgentSession::syncSystemPromptIfNeeded() {
    const ai::Model model = agent_->state().model;
    SystemPromptState desired =
        buildSystemPromptState(cwd_, model, toolDeclarations(tools_), appendSystemPrompt_);
    std::vector<MessagePtr> messages = agent_->state().messages;
    std::shared_ptr<SystemMessage> current = getCurrentSystemMessage(messages);
    if (!current) {
        std::shared_ptr<SystemMessage> initial(new SystemMessage());
        initial->content = "";
        initial->hasSections = true;
        initial->sections = desired.sections;
        initial->hasToolsAdded = true;
        initial->toolsAdded = toolDeclarations(tools_);
        initial->timestamp = nowMillis();
        messages.insert(messages.begin(), initial);
        agent_->setMessages(messages);
        if (!systemPersisted_) {
            sessions_->appendMessage(initial);
            systemPersisted_ = true;
        }
        return;
    }
    Json previous = current->hasSections ? current->sections : Json::object();
    bool hasChanges = false;
    Json patch = diffSystemPromptSections(previous, desired.sections, hasChanges);
    if (!hasChanges) {
        if (!systemPersisted_ && hasSystemMessageEntryLocked()) systemPersisted_ = true;
        if (!systemPersisted_) {
            sessions_->appendMessage(current);
            systemPersisted_ = true;
        }
        return;
    }
    std::shared_ptr<SystemMessage> update(new SystemMessage());
    update->content = "";
    update->hasSections = true;
    update->sections = patch;
    update->timestamp = nowMillis();
    messages.push_back(update);
    agent_->setMessages(messages);
    sessions_->appendMessage(update);
    systemPersisted_ = true;
}

ai::MessagePtr AgentSession::buildUserMessage(const std::string& text, const Json& images) const {
    std::shared_ptr<UserMessage> message(new UserMessage());
    bool hasImages = images.is_array() && !images.empty();
    if (!hasImages) {
        message->content = text;
    } else {
        Json blocks = Json::array();
        Json textBlock = Json::object();
        textBlock["type"] = "text";
        textBlock["text"] = text;
        blocks.push_back(textBlock);
        for (size_t i = 0; i < images.size(); ++i) {
            const Json& img = images[i];
            if (!img.is_object()) continue;
            Json block = Json::object();
            block["type"] = "image";
            block["data"] = img.value("data", std::string());
            block["mimeType"] = img.value("mimeType", std::string("image/png"));
            blocks.push_back(block);
        }
        message->content = blocks;
    }
    message->timestamp = nowMillis();
    return message;
}

void AgentSession::emitQueueUpdate() {
    std::vector<MessagePtr> steering = agent_->peekSteeringQueue();
    std::vector<MessagePtr> followUp = agent_->peekFollowUpQueue();
    Json j = Json::object();
    j["type"] = "queue_update";
    Json steeringTexts = Json::array();
    for (size_t i = 0; i < steering.size(); ++i) steeringTexts.push_back(messageTextForQueue(steering[i]));
    Json followUpTexts = Json::array();
    for (size_t i = 0; i < followUp.size(); ++i) followUpTexts.push_back(messageTextForQueue(followUp[i]));
    j["steering"] = steeringTexts;
    j["followUp"] = followUpTexts;
    emit(j);
}

PromptOutcome AgentSession::prompt(const std::string& message, const Json& images,
                                  const std::string& streamingBehavior) {
    PromptOutcome outcome;
    if (agent_->state().isStreaming.load()) {
        if (streamingBehavior == "steer") {
            agent_->steer(buildUserMessage(message, images));
            outcome.disposition = "queued";
            outcome.future = agent_->waitForIdle();
            emitQueueUpdate();
            return outcome;
        }
        if (streamingBehavior == "followUp") {
            agent_->followUp(buildUserMessage(message, images));
            outcome.disposition = "queued";
            outcome.future = agent_->waitForIdle();
            emitQueueUpdate();
            return outcome;
        }
        throw std::runtime_error(
            "Agent is streaming. Specify streamingBehavior ('steer' or 'followUp') to queue the "
            "message.");
    }
    if (settleThread_.joinable()) settleThread_.join();
    syncSystemPromptIfNeeded();
    MessagePtr userMessage = buildUserMessage(message, images);
    std::shared_future<void> future = agent_->prompt(userMessage);
    outcome.disposition = "started";
    outcome.future = future;
    if (future.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
        // A synchronously rejected prompt must not report success; propagate its exception.
        future.get();
    }
    settleThread_ = std::thread([this, future]() {
        try {
            future.wait();
        } catch (...) {
        }
        bool aborted = false;
        const std::vector<MessagePtr>& msgs = agent_->state().messages;
        for (size_t i = msgs.size(); i > 0; --i) {
            if (msgs[i - 1] && msgs[i - 1]->role() == "assistant") {
                std::shared_ptr<AssistantMessage> assistant =
                    std::dynamic_pointer_cast<AssistantMessage>(msgs[i - 1]);
                if (assistant && assistant->stopReason == "aborted") aborted = true;
                break;
            }
        }
        Json settled = Json::object();
        settled["type"] = "agent_settled";
        settled["aborted"] = aborted;
        emit(settled);
    });
    return outcome;
}

std::string AgentSession::steerMessage(const std::string& message, const Json& images) {
    agent_->steer(buildUserMessage(message, images));
    emitQueueUpdate();
    return "queued";
}

std::string AgentSession::followUpMessage(const std::string& message, const Json& images) {
    agent_->followUp(buildUserMessage(message, images));
    emitQueueUpdate();
    return "queued";
}

void AgentSession::abort() {
    agent_->abort();
    agent_->waitForIdle().wait();
    if (bashSignal_) bashSignal_->abort();
}

std::shared_future<void> AgentSession::waitForIdle() { return agent_->waitForIdle(); }

void AgentSession::waitForSettle() {
    if (settleThread_.joinable()) settleThread_.join();
}

ai::Json AgentSession::clearQueue() {
    std::vector<MessagePtr> steering = agent_->peekSteeringQueue();
    std::vector<MessagePtr> followUp = agent_->peekFollowUpQueue();
    Json data = Json::object();
    Json steeringTexts = Json::array();
    for (size_t i = 0; i < steering.size(); ++i) steeringTexts.push_back(messageTextForQueue(steering[i]));
    Json followUpTexts = Json::array();
    for (size_t i = 0; i < followUp.size(); ++i) followUpTexts.push_back(messageTextForQueue(followUp[i]));
    agent_->clearAllQueues();
    data["steering"] = steeringTexts;
    data["followUp"] = followUpTexts;
    emitQueueUpdate();
    return data;
}

const ai::Model& AgentSession::model() const { return agent_->state().model; }
std::string AgentSession::thinkingLevel() const { return agent_->state().thinkingLevel; }
bool AgentSession::isStreaming() const { return agent_->state().isStreaming.load(); }

std::string AgentSession::steeringModeName() const {
    return agent_->steeringMode() == agent::QueueMode::All ? "all" : "one-at-a-time";
}

std::string AgentSession::followUpModeName() const {
    return agent_->followUpMode() == agent::QueueMode::All ? "all" : "one-at-a-time";
}

void AgentSession::setSteeringModeName(const std::string& mode) {
    if (mode != "all" && mode != "one-at-a-time") throw std::runtime_error("Invalid steering mode: " + mode);
    agent_->setSteeringMode(mode == "all" ? agent::QueueMode::All : agent::QueueMode::OneAtATime);
}

void AgentSession::setFollowUpModeName(const std::string& mode) {
    if (mode != "all" && mode != "one-at-a-time") throw std::runtime_error("Invalid follow-up mode: " + mode);
    agent_->setFollowUpMode(mode == "all" ? agent::QueueMode::All : agent::QueueMode::OneAtATime);
}

std::string AgentSession::sessionFile() const { return sessions_->sessionFile(); }
std::string AgentSession::sessionId() const { return sessions_->sessionId(); }
bool AgentSession::hasSessionName() const { return sessions_->hasSessionName(); }
std::string AgentSession::sessionName() const { return sessions_->sessionName(); }

std::vector<MessagePtr> AgentSession::messages() const { return agent_->state().messages; }

std::size_t AgentSession::pendingMessageCount() const {
    return agent_->peekSteeringQueue().size() + agent_->peekFollowUpQueue().size();
}

SessionManager& AgentSession::sessions() { return *sessions_; }
const SessionManager& AgentSession::sessions() const { return *sessions_; }

std::vector<ai::Model> AgentSession::availableModels() const { return models_; }

bool AgentSession::setModel(const std::string& provider, const std::string& modelId) {
    for (size_t i = 0; i < models_.size(); ++i) {
        if (models_[i].provider == provider && models_[i].id == modelId) {
            agent_->setModel(models_[i]);
            sessions_->appendModelChange(provider, modelId);
            const std::string clamped = clampThinkingLevel(models_[i], agent_->state().thinkingLevel);
            if (clamped != agent_->state().thinkingLevel) {
                agent_->setThinkingLevel(clamped);
                sessions_->appendThinkingLevelChange(clamped);
                Json ev = Json::object();
                ev["type"] = "thinking_level_changed";
                ev["level"] = clamped;
                emit(ev);
            }
            return true;
        }
    }
    return false;
}

void AgentSession::setThinkingLevel(const std::string& level) {
    const std::vector<std::string> levels = availableThinkingLevels();
    if (std::find(levels.begin(), levels.end(), level) == levels.end()) {
        throw std::runtime_error("Invalid thinking level for current model: " + level);
    }
    agent_->setThinkingLevel(level);
    lastThinkingLevel_ = level;
    sessions_->appendThinkingLevelChange(level);
    Json ev = Json::object();
    ev["type"] = "thinking_level_changed";
    ev["level"] = level;
    emit(ev);
}

std::vector<std::string> AgentSession::availableThinkingLevels() const {
    return ::pi::coding::availableThinkingLevels(agent_->state().model);
}

std::string AgentSession::cycleThinkingLevel() {
    const std::vector<std::string> levels = availableThinkingLevels();
    if (levels.size() <= 1) return "";
    const std::string current = agent_->state().thinkingLevel;
    size_t index = 0;
    for (size_t i = 0; i < levels.size(); ++i) {
        if (levels[i] == current) {
            index = i;
            break;
        }
    }
    const std::string next = levels[(index + 1) % levels.size()];
    setThinkingLevel(next);
    return next;
}

void AgentSession::newSession(const std::string& parentSession) {
    agent_->abort();
    agent_->waitForIdle().wait();
    agent_->clearAllQueues();
    sessions_->newSession("", parentSession);
    agent_->setMessages(std::vector<MessagePtr>());
    systemPersisted_ = false;
}

void AgentSession::switchSession(const std::string& path) {
    agent_->abort();
    agent_->waitForIdle().wait();
    agent_->clearAllQueues();
    sessions_->switchSessionFile(path);
    SessionContext context = sessions_->buildSessionContext();
    if (context.hasModel) {
        bool found = false;
        for (size_t i = 0; i < models_.size(); ++i) {
            if (models_[i].provider == context.modelProvider && models_[i].id == context.modelId) {
                agent_->setModel(models_[i]);
                found = true;
                break;
            }
        }
        if (!found) {
            Model model = makeModel(context.modelProvider, context.modelId);
            models_.push_back(model);
            agent_->setModel(model);
        }
    }
    const std::string level = clampThinkingLevel(agent_->state().model,
                                                 context.thinkingLevel.empty() ? "off"
                                                                               : context.thinkingLevel);
    agent_->setThinkingLevel(level);
    systemPersisted_ = false;
    for (size_t i = 0; i < context.messages.size(); ++i) {
        if (context.messages[i] && context.messages[i]->role() == "system") {
            systemPersisted_ = true;
            break;
        }
    }
    agent_->setMessages(context.messages);
}

void AgentSession::setSessionName(const std::string& name) {
    const std::string trimmed = trimText(name);
    if (trimmed.empty()) throw std::runtime_error("Session name cannot be empty");
    sessions_->appendSessionInfo(trimmed);
    Json ev = Json::object();
    ev["type"] = "session_info_changed";
    ev["name"] = trimmed;
    emit(ev);
}

std::string AgentSession::lastAssistantText() const {
    const std::vector<MessagePtr> msgs = messages();
    for (size_t i = msgs.size(); i > 0; --i) {
        if (!msgs[i - 1] || msgs[i - 1]->role() != "assistant") continue;
        Json j = msgs[i - 1]->toJson();
        const std::string stop = j.value("stopReason", std::string());
        if (stop != "stop" && !messageHasText(j)) continue;
        return messageText(j.value("content", Json("")));
    }
    return "";
}

Json AgentSession::sessionStats() const {
    Json data = Json::object();
    data["sessionFile"] = sessionFile().empty() ? Json() : Json(sessionFile());
    data["sessionId"] = sessionId();
    int userMessages = 0, assistantMessages = 0, toolCalls = 0, toolResults = 0, totalMessages = 0;
    double input = 0, output = 0, cacheRead = 0, cacheWrite = 0, totalTokens = 0;
    double cost = 0;
    auto addUsage = [&](const Usage& usage) {
        input += usage.input;
        output += usage.output;
        cacheRead += usage.cacheRead;
        cacheWrite += usage.cacheWrite;
        totalTokens += usage.totalTokens;
        cost += usage.costTotal;
    };
    const std::vector<Json> entries = sessions_->entries();
    for (size_t i = 0; i < entries.size(); ++i) {
        const Json& entry = entries[i];
        const std::string type = entry.value("type", std::string());
        if (type == "usage" && entry.find("usage") != entry.end()) {
            addUsage(Usage::fromJson(entry.at("usage")));
        } else if ((type == "compaction" || type == "branch_summary") &&
                   entry.find("usage") != entry.end()) {
            addUsage(Usage::fromJson(entry.at("usage")));
        } else if (type == "message" && entry.find("message") != entry.end() &&
                   entry.at("message").is_object()) {
            const Json& message = entry.at("message");
            const std::string role = message.value("role", std::string());
            if (role == "user" || role == "assistant" || role == "toolResult") {
                totalMessages++;
            }
            if (role == "user") userMessages++;
            if (role == "assistant") {
                assistantMessages++;
                addUsage(Usage::fromJson(message.value("usage", Json::object())));
                if (message.find("content") != message.end() && message.at("content").is_array()) {
                    for (size_t b = 0; b < message.at("content").size(); ++b) {
                        if (message.at("content")[b].is_object() &&
                            message.at("content")[b].value("type", std::string()) == "toolCall") {
                            toolCalls++;
                        }
                    }
                }
            }
            if (role == "toolResult") {
                toolResults++;
                if (message.find("usage") != message.end()) {
                    addUsage(Usage::fromJson(message.at("usage")));
                }
            }
        }
    }
    data["userMessages"] = userMessages;
    data["assistantMessages"] = assistantMessages;
    data["toolCalls"] = toolCalls;
    data["toolResults"] = toolResults;
    data["totalMessages"] = totalMessages;
    Json tokens = Json::object();
    tokens["input"] = input;
    tokens["output"] = output;
    tokens["cacheRead"] = cacheRead;
    tokens["cacheWrite"] = cacheWrite;
    tokens["total"] = totalTokens;
    data["tokens"] = tokens;
    data["cost"] = cost;
    if (model().contextWindow > 0) {
        Json contextUsage = Json::object();
        // Latest assistant usage provides the current context-window estimate.
        double latest = 0;
        for (size_t i = entries.size(); i > 0; --i) {
            const Json& entry = entries[i - 1];
            if (entry.value("type", std::string()) == "message" &&
                entry.find("message") != entry.end() &&
                entry.at("message").value("role", std::string()) == "assistant") {
                Usage usage = Usage::fromJson(entry.at("message").value("usage", Json::object()));
                latest = usage.input + usage.output + usage.cacheRead + usage.cacheWrite;
                break;
            }
        }
        contextUsage["tokens"] = latest;
        contextUsage["contextWindow"] = model().contextWindow;
        contextUsage["percent"] = static_cast<double>(model().contextWindow) > 0
                                      ? latest / model().contextWindow * 100.0
                                      : 0;
        data["contextUsage"] = contextUsage;
    }
    return data;
}

Json AgentSession::forkMessages() const {
    Json messagesJson = Json::array();
    const std::vector<Json> entries = sessions_->buildContextEntries();
    for (size_t i = 0; i < entries.size(); ++i) {
        const Json& entry = entries[i];
        if (entry.value("type", std::string()) != "message" ||
            entry.find("message") == entry.end() || !entry.at("message").is_object()) {
            continue;
        }
        if (entry.at("message").value("role", std::string()) != "user") continue;
        Json item = Json::object();
        item["entryId"] = entry.value("id", std::string());
        item["text"] = messageText(entry.at("message").value("content", Json("")));
        messagesJson.push_back(item);
    }
    Json data = Json::object();
    data["messages"] = messagesJson;
    return data;
}

Json AgentSession::sessionState() const {
    Json data = Json::object();
    data["model"] = const_cast<ai::Model&>(model()).toJson();
    data["thinkingLevel"] = thinkingLevel();
    data["isStreaming"] = isStreaming();
    data["isCompacting"] = isCompacting();
    data["steeringMode"] = steeringModeName();
    data["followUpMode"] = followUpModeName();
    data["sessionFile"] = sessionFile().empty() ? Json() : Json(sessionFile());
    data["sessionId"] = sessionId();
    if (hasSessionName()) data["sessionName"] = sessionName();
    data["autoCompactionEnabled"] = false;
    data["messageCount"] = messages().size();
    data["pendingMessageCount"] = pendingMessageCount();
    return data;
}

BashOutcome AgentSession::executeBash(const std::string& command, bool excludeFromContext,
                                      const std::string& eventId) {
    AbortSignalPtr signal = AbortSignal::create();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        bashSignal_ = signal;
    }
    size_t lastLength = 0;
    std::string commandId = eventId;
    std::function<void(const std::string&)> onOutput = [&](const std::string& accumulated) {
        if (accumulated.size() <= lastLength) return;
        const std::string delta = accumulated.substr(lastLength);
        lastLength = accumulated.size();
        Json ev = Json::object();
        ev["type"] = "bash_execution_update";
        if (!commandId.empty()) ev["id"] = commandId;
        ev["delta"] = delta;
        emit(ev);
    };
    BashRunResult run = runShellCommand(command, cwd_, false, 0, signal, onOutput);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (bashSignal_ == signal) bashSignal_.reset();
    }
    std::string output = run.output;
    bool truncated = false;
    // Keep the model-facing output bounded to 50KB.
    if (output.size() > 50 * 1024) {
        output = output.substr(0, 50 * 1024);
        truncated = true;
    }
    BashOutcome outcome;
    outcome.output = output;
    outcome.hasExitCode = run.hasExitCode;
    outcome.exitCode = run.exitCode;
    outcome.cancelled = run.cancelled;
    outcome.truncated = truncated || run.timedOut;
    if (!isStreaming()) {
        MessagePtr bashMessage = createBashExecutionMessage(
            command, output, run.hasExitCode, run.exitCode, run.cancelled, outcome.truncated, false,
            "", false, "", excludeFromContext, nowMillis());
        sessions_->appendMessage(bashMessage);
        std::vector<MessagePtr> msgs = agent_->state().messages;
        msgs.push_back(bashMessage);
        agent_->setMessages(msgs);
    }
    return outcome;
}

void AgentSession::abortBash() {
    AbortSignalPtr signal;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        signal = bashSignal_;
    }
    if (signal) signal->abort();
}

void AgentSession::appendCustomEntryForTest(const std::string& customType, const Json& data) {
    sessions_->appendCustomEntry(customType, true, data);
}

}  // namespace coding
}  // namespace pi
