#include <pi/agent/agent_loop.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <thread>

#include <pi/agent/stream_fn.hpp>
#include <pi/ai/validation.hpp>

namespace pi {
namespace agent {

namespace {

struct ToolHooks {
    BeforeToolCallFn before;
    AfterToolCallFn after;
    MissingToolErrorFn missing;
};

struct PreparedToolCall {
    bool immediate;
    ToolCall toolCall;
    AgentTool tool;
    Json args;
    AgentToolResult immediateResult;
    bool immediateIsError;

    PreparedToolCall() : immediate(false), immediateIsError(false) {}
};

struct ExecutedToolCall {
    AgentToolResult result;
    bool isError;
    double durationMs;

    ExecutedToolCall() : isError(false), durationMs(0) {}
};

struct ExecutedToolCallBatch {
    std::vector<std::shared_ptr<ai::ToolResultMessage> > messages;
    bool terminate;

    ExecutedToolCallBatch() : terminate(false) {}
};

std::string errorMessage(const std::exception& e) { return e.what(); }

double monoNowMs() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli> >(steady_clock::now().time_since_epoch()).count();
}

int roundMs(double value) { return static_cast<int>(std::round(value)); }

AgentToolResult createErrorToolResult(const std::string& message) {
    AgentToolResult result;
    result.content.push_back(ContentBlock::makeText(message));
    result.hasDetails = true;
    result.details = Json::object();
    return result;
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

ClientIdentity defaultAgentIdentity() {
    ClientIdentity id = ai::piAttribution();
    id.hasClient = true;
    id.client = "pi-agent-core";
    return id;
}

// ---------------------------------------------------------------------------
// Tool-change declarations
// ---------------------------------------------------------------------------

std::vector<MessagePtr> declareToolChanges(const AgentContext& context,
                                           const std::vector<MessagePtr>& pendingMessages) {
    int systemIndex = -1;
    for (int i = static_cast<int>(pendingMessages.size()) - 1; i >= 0; --i) {
        if (pendingMessages[static_cast<size_t>(i)] &&
            pendingMessages[static_cast<size_t>(i)]->role() == "system") {
            systemIndex = i;
            break;
        }
    }
    std::shared_ptr<SystemMessage> pending;
    if (systemIndex >= 0) {
        pending = std::dynamic_pointer_cast<SystemMessage>(
            pendingMessages[static_cast<size_t>(systemIndex)]);
    }
    std::vector<MessagePtr> baseline = pendingMessages;
    if (pending) {
        std::shared_ptr<SystemMessage> cleared(new SystemMessage(*pending));
        cleared->hasToolsAdded = false;
        cleared->toolsAdded.clear();
        cleared->hasToolsRemoved = false;
        cleared->toolsRemoved.clear();
        baseline[static_cast<size_t>(systemIndex)] = cleared;
    }

    std::vector<MessagePtr> combined = context.messages;
    combined.insert(combined.end(), baseline.begin(), baseline.end());
    std::vector<ToolDef> previous = ai::getCurrentTools(combined);
    std::vector<ToolDef> current;
    for (size_t i = 0; i < context.tools.size(); ++i) {
        current.push_back(context.tools[i].declaration());
    }
    ai::ToolStateChanges changes = ai::getToolStateChanges(previous, current);
    const bool unchanged = changes.toolsAdded.empty() && changes.toolsRemoved.empty();

    if (pending) {
        const bool pendingHasTools = (pending->hasToolsAdded && !pending->toolsAdded.empty()) ||
                                     (pending->hasToolsRemoved && !pending->toolsRemoved.empty());
        if (unchanged && !pendingHasTools) return pendingMessages;
        std::vector<MessagePtr> out = baseline;
        std::shared_ptr<SystemMessage> updated(new SystemMessage(*pending));
        updated->hasToolsAdded = !changes.toolsAdded.empty();
        updated->toolsAdded = changes.toolsAdded;
        updated->hasToolsRemoved = !changes.toolsRemoved.empty();
        updated->toolsRemoved = changes.toolsRemoved;
        out[static_cast<size_t>(systemIndex)] = updated;
        return out;
    }
    if (unchanged) return pendingMessages;

    std::shared_ptr<SystemMessage> update(new SystemMessage());
    update->content = "";
    update->hasToolsAdded = !changes.toolsAdded.empty();
    update->toolsAdded = changes.toolsAdded;
    update->hasToolsRemoved = !changes.toolsRemoved.empty();
    update->toolsRemoved = changes.toolsRemoved;
    update->timestamp = ai::nowMillis();

    size_t insertIndex = pendingMessages.size();
    for (size_t i = 0; i < pendingMessages.size(); ++i) {
        if (pendingMessages[i] && pendingMessages[i]->role() != "system") {
            insertIndex = i;
            break;
        }
    }
    std::vector<MessagePtr> out;
    out.insert(out.end(), pendingMessages.begin(),
               pendingMessages.begin() + static_cast<std::ptrdiff_t>(insertIndex));
    out.push_back(update);
    out.insert(out.end(), pendingMessages.begin() + static_cast<std::ptrdiff_t>(insertIndex),
               pendingMessages.end());
    return out;
}

// ---------------------------------------------------------------------------
// Event factories
// ---------------------------------------------------------------------------

AgentEvent makeAgentStart() {
    AgentEvent e;
    e.type = AgentEvent::Type::AgentStart;
    return e;
}

AgentEvent makeAgentEnd(const std::vector<MessagePtr>& messages) {
    AgentEvent e;
    e.type = AgentEvent::Type::AgentEnd;
    e.messages = messages;
    return e;
}

AgentEvent makeTurnStart() {
    AgentEvent e;
    e.type = AgentEvent::Type::TurnStart;
    return e;
}

AgentEvent makeTurnEnd(const std::shared_ptr<AssistantMessage>& message,
                       const std::vector<std::shared_ptr<ai::ToolResultMessage> >& toolResults) {
    AgentEvent e;
    e.type = AgentEvent::Type::TurnEnd;
    if (message) e.message = message;
    for (size_t i = 0; i < toolResults.size(); ++i) {
        if (toolResults[i]) e.toolResults.push_back(toolResults[i]);
    }
    return e;
}

AgentEvent makeMessageStart(const MessagePtr& message) {
    AgentEvent e;
    e.type = AgentEvent::Type::MessageStart;
    e.message = message;
    return e;
}

AgentEvent makeMessageUpdate(const AssistantMessageEvent& assistantEvent, const MessagePtr& message) {
    AgentEvent e;
    e.type = AgentEvent::Type::MessageUpdate;
    e.assistantMessageEvent = assistantEvent;
    e.message = message;
    return e;
}

AgentEvent makeMessageEnd(const MessagePtr& message) {
    AgentEvent e;
    e.type = AgentEvent::Type::MessageEnd;
    e.message = message;
    return e;
}

AgentEvent makeToolExecutionStart(const ToolCall& toolCall) {
    AgentEvent e;
    e.type = AgentEvent::Type::ToolExecutionStart;
    e.toolCallId = toolCall.id;
    e.toolName = toolCall.name;
    e.args = toolCall.arguments;
    return e;
}

AgentEvent makeToolExecutionUpdate(const ToolCall& toolCall, const AgentToolResult& partial) {
    AgentEvent e;
    e.type = AgentEvent::Type::ToolExecutionUpdate;
    e.toolCallId = toolCall.id;
    e.toolName = toolCall.name;
    e.args = toolCall.arguments;
    e.result = partial;
    return e;
}

AgentEvent makeToolExecutionEnd(const AgentToolCallOutcome& finalized) {
    AgentEvent e;
    e.type = AgentEvent::Type::ToolExecutionEnd;
    e.toolCallId = finalized.toolCall.id;
    e.toolName = finalized.toolCall.name;
    e.result = finalized.result;
    e.isError = finalized.isError;
    e.hasDurationMs = finalized.hasDurationMs;
    e.durationMs = finalized.durationMs;
    return e;
}

// ---------------------------------------------------------------------------
// Tool execution
// ---------------------------------------------------------------------------

ToolCall prepareToolCallArguments(const AgentTool& tool, const ToolCall& toolCall) {
    if (!tool.prepareArguments) return toolCall;
    Json prepared;
    try {
        prepared = tool.prepareArguments(toolCall.arguments);
    } catch (...) {
        throw;
    }
    if (prepared == toolCall.arguments) return toolCall;
    ToolCall out = toolCall;
    out.arguments = prepared.is_object() ? prepared : Json::object();
    return out;
}

PreparedToolCall prepareToolCall(const AgentContext& currentContext,
                                 const AssistantMessage& assistantMessage,
                                 const ToolCall& toolCall,
                                 const ToolHooks& hooks,
                                 AbortSignalPtr signal,
                                 const std::vector<AgentTool>& tools) {
    PreparedToolCall result;
    if (signal && signal->aborted()) {
        result.immediate = true;
        result.immediateResult = createErrorToolResult("Operation aborted");
        result.immediateIsError = true;
        return result;
    }
    const AgentTool* found = 0;
    for (size_t i = 0; i < tools.size(); ++i) {
        if (tools[i].name == toolCall.name) {
            found = &tools[i];
            break;
        }
    }
    if (!found) {
        result.immediate = true;
        std::string text;
        if (hooks.missing) text = hooks.missing(toolCall);
        if (text.empty()) text = "Tool " + toolCall.name + " not found";
        result.immediateResult = createErrorToolResult(text);
        result.immediateIsError = true;
        return result;
    }
    try {
        ToolCall preparedCall = prepareToolCallArguments(*found, toolCall);
        Json validatedArgs = ai::validateToolArguments(*found, preparedCall);
        if (hooks.before) {
            BeforeToolCallContext ctx;
            ctx.assistantMessage = assistantMessage;
            ctx.toolCall = toolCall;
            ctx.args = validatedArgs;
            ctx.context = currentContext;
            BeforeToolCallResult beforeResult = hooks.before(ctx, signal);
            validatedArgs = ctx.args;
            if (signal && signal->aborted()) {
                result.immediate = true;
                result.immediateResult = createErrorToolResult("Operation aborted");
                result.immediateIsError = true;
                return result;
            }
            if (beforeResult.block) {
                AgentToolResult blocked =
                    createErrorToolResult(beforeResult.hasReason && !beforeResult.reason.empty()
                                              ? beforeResult.reason
                                              : "Tool execution was blocked");
                if (beforeResult.terminate) blocked.terminate = true;
                result.immediate = true;
                result.immediateResult = blocked;
                result.immediateIsError = true;
                return result;
            }
        }
        result.immediate = false;
        result.toolCall = preparedCall;
        result.tool = *found;
        result.args = validatedArgs;
        return result;
    } catch (const std::exception& e) {
        result.immediate = true;
        result.immediateResult = createErrorToolResult(errorMessage(e));
        result.immediateIsError = true;
        return result;
    } catch (...) {
        result.immediate = true;
        result.immediateResult = createErrorToolResult("Unknown error");
        result.immediateIsError = true;
        return result;
    }
}

ExecutedToolCall executePreparedToolCall(const PreparedToolCall& prepared,
                                         AbortSignalPtr signal,
                                         const std::function<void(const AgentToolResult&)>& onUpdate) {
    ExecutedToolCall out;
    const double startedAt = monoNowMs();
    std::shared_ptr<std::atomic<bool> > accepting(new std::atomic<bool>(true));
    struct Guard {
        std::shared_ptr<std::atomic<bool> > accepting;
        ~Guard() { accepting->store(false); }
    } guard;
    guard.accepting = accepting;

    struct Updater {
        std::shared_ptr<std::atomic<bool> > accepting;
        std::function<void(const AgentToolResult&)> onUpdate;
        void operator()(const AgentToolResult& partial) const {
            if (!accepting->load()) return;
            if (onUpdate) onUpdate(partial);
        }
    } updater;
    updater.accepting = accepting;
    updater.onUpdate = onUpdate;

    ToolUpdateFn callback = updater;
    try {
        AgentToolResult result = prepared.tool.execute(prepared.toolCall.id, prepared.args, signal, callback);
        const double elapsed = monoNowMs() - startedAt;
        accepting->store(false);
        out.result = result;
        out.isError = result.isError;
        out.durationMs = roundMs(elapsed);
        return out;
    } catch (const std::exception& e) {
        const double elapsed = monoNowMs() - startedAt;
        accepting->store(false);
        out.result = createErrorToolResult(errorMessage(e));
        out.isError = true;
        out.durationMs = roundMs(elapsed);
        return out;
    } catch (...) {
        const double elapsed = monoNowMs() - startedAt;
        accepting->store(false);
        out.result = createErrorToolResult("Unknown error");
        out.isError = true;
        out.durationMs = roundMs(elapsed);
        return out;
    }
}

AgentToolCallOutcome finalizeExecutedToolCall(const AgentContext& currentContext,
                                              const AssistantMessage& assistantMessage,
                                              const PreparedToolCall& prepared,
                                              const ExecutedToolCall& executed,
                                              const ToolHooks& hooks,
                                              AbortSignalPtr signal) {
    AgentToolCallOutcome outcome;
    outcome.toolCall = prepared.toolCall;
    outcome.result = executed.result;
    outcome.isError = executed.isError;
    outcome.hasDurationMs = true;
    outcome.durationMs = executed.durationMs;

    if (hooks.after) {
        try {
            AfterToolCallContext ctx;
            ctx.assistantMessage = assistantMessage;
            ctx.toolCall = prepared.toolCall;
            ctx.args = prepared.args;
            ctx.result = outcome.result;
            ctx.isError = outcome.isError;
            ctx.context = currentContext;
            AfterToolCallResult afterResult = hooks.after(ctx, signal);
            AgentToolResult updated = outcome.result;
            if (afterResult.hasContent) updated.content = afterResult.content;
            if (afterResult.hasDetails) {
                updated.hasDetails = true;
                updated.details = afterResult.details;
            }
            if (afterResult.hasStructuredContent) {
                updated.hasStructuredContent = true;
                updated.structuredContent = afterResult.structuredContent;
            } else if (afterResult.hasContent) {
                updated.hasStructuredContent = false;
                updated.structuredContent = Json();
            }
            if (afterResult.hasUsage) {
                updated.hasUsage = true;
                updated.usage = afterResult.usage;
            }
            if (afterResult.hasTerminate) updated.terminate = afterResult.terminate;
            outcome.result = updated;
            if (afterResult.hasIsError) outcome.isError = afterResult.isError;
        } catch (const std::exception& e) {
            outcome.result = createErrorToolResult(errorMessage(e));
            outcome.isError = true;
        } catch (...) {
            outcome.result = createErrorToolResult("Unknown error");
            outcome.isError = true;
        }
    }
    return outcome;
}

std::shared_ptr<ai::ToolResultMessage> createToolResultMessage(const AgentToolCallOutcome& finalized) {
    std::shared_ptr<ai::ToolResultMessage> message(new ai::ToolResultMessage());
    message->toolCallId = finalized.toolCall.id;
    message->toolName = finalized.toolCall.name;
    message->content = finalized.result.content;
    message->hasDetails = finalized.result.hasDetails;
    if (finalized.result.hasDetails) message->details = finalized.result.details;
    if (finalized.result.hasUsage) {
        message->hasUsage = true;
        message->usage = finalized.result.usage;
    }
    message->isError = finalized.isError;
    if (finalized.hasDurationMs) {
        message->hasDurationMs = true;
        message->durationMs = finalized.durationMs;
    }
    message->timestamp = ai::nowMillis();
    return message;
}

void emitToolExecutionEnd(const AgentToolCallOutcome& finalized, const AgentEventSink& emit) {
    emit(makeToolExecutionEnd(finalized));
}

void emitToolResultMessage(const std::shared_ptr<ai::ToolResultMessage>& message,
                           const AgentEventSink& emit) {
    MessagePtr asMessage = message;
    emit(makeMessageStart(asMessage));
    emit(makeMessageEnd(asMessage));
}

bool shouldTerminateToolBatch(const std::vector<AgentToolCallOutcome>& finalizedCalls) {
    if (finalizedCalls.empty()) return false;
    for (size_t i = 0; i < finalizedCalls.size(); ++i) {
        if (!finalizedCalls[i].result.terminate) return false;
    }
    return true;
}

ExecutedToolCallBatch failToolCallsFromTruncatedMessage(const std::vector<ToolCall>& toolCalls,
                                                        const AgentEventSink& emit) {
    ExecutedToolCallBatch batch;
    batch.terminate = false;
    for (size_t i = 0; i < toolCalls.size(); ++i) {
        const ToolCall& toolCall = toolCalls[i];
        emit(makeToolExecutionStart(toolCall));
        AgentToolCallOutcome finalized;
        finalized.toolCall = toolCall;
        finalized.result = createErrorToolResult(
            "Tool call \"" + toolCall.name +
            "\" was not executed: the response hit the output token limit, so its arguments may be "
            "truncated. Re-issue the tool call with complete arguments.");
        finalized.isError = true;
        finalized.hasDurationMs = false;
        emitToolExecutionEnd(finalized, emit);
        std::shared_ptr<ai::ToolResultMessage> toolResult = createToolResultMessage(finalized);
        emitToolResultMessage(toolResult, emit);
        batch.messages.push_back(toolResult);
    }
    return batch;
}

ExecutedToolCallBatch executeToolCallsSequential(const AgentContext& currentContext,
                                                 const AssistantMessage& assistantMessage,
                                                 const std::vector<ToolCall>& toolCalls,
                                                 const ToolHooks& hooks,
                                                 AbortSignalPtr signal,
                                                 const AgentEventSink& emit) {
    ExecutedToolCallBatch batch;
    std::vector<AgentToolCallOutcome> finalizedCalls;
    for (size_t i = 0; i < toolCalls.size(); ++i) {
        const ToolCall& toolCall = toolCalls[i];
        emit(makeToolExecutionStart(toolCall));
        PreparedToolCall preparation =
            prepareToolCall(currentContext, assistantMessage, toolCall, hooks, signal, currentContext.tools);
        AgentToolCallOutcome finalized;
        if (preparation.immediate) {
            finalized.toolCall = toolCall;
            finalized.result = preparation.immediateResult;
            finalized.isError = preparation.immediateIsError;
            finalized.hasDurationMs = false;
        } else {
            ToolCall original = toolCall;
            std::function<void(const AgentToolResult&)> onUpdate =
                [&original, &emit](const AgentToolResult& partial) {
                    emit(makeToolExecutionUpdate(original, partial));
                };
            ExecutedToolCall executed = executePreparedToolCall(preparation, signal, onUpdate);
            finalized = finalizeExecutedToolCall(currentContext, assistantMessage, preparation, executed,
                                                 hooks, signal);
        }
        emitToolExecutionEnd(finalized, emit);
        std::shared_ptr<ai::ToolResultMessage> toolResult = createToolResultMessage(finalized);
        emitToolResultMessage(toolResult, emit);
        finalizedCalls.push_back(finalized);
        batch.messages.push_back(toolResult);
    }
    batch.terminate = shouldTerminateToolBatch(finalizedCalls);
    return batch;
}

ExecutedToolCallBatch executeToolCallsParallel(const AgentContext& currentContext,
                                               const AssistantMessage& assistantMessage,
                                               const std::vector<ToolCall>& toolCalls,
                                               const ToolHooks& hooks,
                                               AbortSignalPtr signal,
                                               const AgentEventSink& emit) {
    ExecutedToolCallBatch batch;
    std::mutex emitMutex;
    AgentEventSink lockedEmit = [&emitMutex, &emit](const AgentEvent& event) {
        std::lock_guard<std::mutex> lock(emitMutex);
        emit(event);
    };

    struct Slot {
        bool immediate;
        AgentToolCallOutcome outcome;
        PreparedToolCall prepared;
        ToolCall rawCall;
        bool hasPrepared;

        Slot() : immediate(false), hasPrepared(false) {}
    };
    std::vector<Slot> slots(toolCalls.size());
    std::vector<size_t> preparedIndices;

    for (size_t i = 0; i < toolCalls.size(); ++i) {
        const ToolCall& toolCall = toolCalls[i];
        lockedEmit(makeToolExecutionStart(toolCall));
        PreparedToolCall preparation =
            prepareToolCall(currentContext, assistantMessage, toolCall, hooks, signal, currentContext.tools);
        if (preparation.immediate) {
            AgentToolCallOutcome finalized;
            finalized.toolCall = toolCall;
            finalized.result = preparation.immediateResult;
            finalized.isError = preparation.immediateIsError;
            finalized.hasDurationMs = false;
            lockedEmit(makeToolExecutionEnd(finalized));
            slots[i].immediate = true;
            slots[i].outcome = finalized;
            continue;
        }
        slots[i].hasPrepared = true;
        slots[i].prepared = preparation;
        slots[i].rawCall = toolCall;
        preparedIndices.push_back(i);
    }

    std::vector<std::thread> threads;
    threads.reserve(preparedIndices.size());
    // Use shared_ptr for cancellation of lambda captures safe across thread join.
    for (size_t k = 0; k < preparedIndices.size(); ++k) {
        const size_t index = preparedIndices[k];
        threads.push_back(std::thread([&slots, index, currentContext, assistantMessage, hooks, signal,
                                       &lockedEmit]() {
            Slot& slot = slots[index];
            AgentToolCallOutcome finalized;
            if (signal && signal->aborted()) {
                finalized.toolCall = slot.prepared.toolCall;
                finalized.result = createErrorToolResult("Operation aborted");
                finalized.isError = true;
                finalized.hasDurationMs = false;
                lockedEmit(makeToolExecutionEnd(finalized));
                slot.outcome = finalized;
                return;
            }
            ToolCall original = slot.rawCall;
            std::function<void(const AgentToolResult&)> onUpdate =
                [&original, &lockedEmit](const AgentToolResult& partial) {
                    lockedEmit(makeToolExecutionUpdate(original, partial));
                };
            ExecutedToolCall executed = executePreparedToolCall(slot.prepared, signal, onUpdate);
            finalized = finalizeExecutedToolCall(currentContext, assistantMessage, slot.prepared,
                                                 executed, hooks, signal);
            lockedEmit(makeToolExecutionEnd(finalized));
            slot.outcome = finalized;
        }));
    }
    for (size_t i = 0; i < threads.size(); ++i) threads[i].join();

    std::vector<AgentToolCallOutcome> ordered;
    ordered.reserve(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        if (slots[i].hasPrepared || slots[i].immediate) {
            ordered.push_back(slots[i].outcome);
        }
    }
    for (size_t i = 0; i < ordered.size(); ++i) {
        std::shared_ptr<ai::ToolResultMessage> toolResult = createToolResultMessage(ordered[i]);
        emitToolResultMessage(toolResult, lockedEmit);
        batch.messages.push_back(toolResult);
    }
    batch.terminate = shouldTerminateToolBatch(ordered);
    return batch;
}

ExecutedToolCallBatch executeToolCalls(const AgentContext& currentContext,
                                       const AssistantMessage& assistantMessage,
                                       const AgentLoopConfig& config,
                                       const ToolHooks& hooks,
                                       AbortSignalPtr signal,
                                       const AgentEventSink& emit) {
    const std::vector<ToolCall> toolCalls = assistantMessage.toolCalls();
    bool hasSequentialToolCall = false;
    for (size_t i = 0; i < toolCalls.size(); ++i) {
        for (size_t t = 0; t < currentContext.tools.size(); ++t) {
            if (currentContext.tools[t].name == toolCalls[i].name) {
                if (currentContext.tools[t].hasExecutionMode &&
                    currentContext.tools[t].executionMode == "sequential") {
                    hasSequentialToolCall = true;
                }
                break;
            }
        }
    }
    if (config.toolExecution == ToolExecutionMode::Sequential || hasSequentialToolCall) {
        return executeToolCallsSequential(currentContext, assistantMessage, toolCalls, hooks, signal, emit);
    }
    return executeToolCallsParallel(currentContext, assistantMessage, toolCalls, hooks, signal, emit);
}

// ---------------------------------------------------------------------------
// Streaming assistant response
// ---------------------------------------------------------------------------

std::shared_ptr<AssistantMessage> streamAssistantResponse(AgentContext& context,
                                                          const AgentLoopConfig& config,
                                                          AbortSignalPtr signal,
                                                          const AgentEventSink& emit,
                                                          const StreamFn& streamFn) {
    std::vector<MessagePtr> messages = context.messages;
    if (config.transformContext) {
        messages = config.transformContext(messages, signal);
    }
    std::vector<MessagePtr> llmMessages =
        config.convertToLlm ? config.convertToLlm(messages) : defaultConvertToLlm(messages);

    ai::Context normalized;
    normalized.messages = llmMessages;
    ai::TranscriptContext llmContext = ai::normalizeContext(normalized);

    std::string resolvedApiKey;
    if (config.getApiKey) {
        resolvedApiKey = config.getApiKey(config.model.provider);
    }
    if (resolvedApiKey.empty() && config.hasApiKey) resolvedApiKey = config.apiKey;

    StreamOptions options = config.streamOptions;
    options.hasReasoning = config.hasReasoning;
    options.reasoning = config.reasoning;
    if (config.hasSessionId) {
        options.hasSessionId = true;
        options.sessionId = config.sessionId;
    }
    if (config.hasTransport) {
        options.hasTransport = true;
        options.transport = config.transport;
    }
    if (!resolvedApiKey.empty()) {
        options.hasApiKey = true;
        options.apiKey = resolvedApiKey;
    }
    std::vector<ClientIdentity> identities;
    identities.push_back(defaultAgentIdentity());
    if (config.hasIdentity) identities.push_back(config.identity);
    options.hasIdentity = true;
    options.identity = ai::mergeClientIdentity(identities);
    options.signal = signal;

    StreamFn fn = streamFn;
    if (!fn) fn = getDefaultStreamFn();
    ai::AssistantMessageEventStream response = fn(config.model, llmContext, options);

    std::shared_ptr<AssistantMessage> partialMessage;
    bool addedPartial = false;

    std::shared_ptr<AssistantMessage> finalMessage;
    bool sawTerminal = false;

    AssistantMessageEvent event;
    while (response.next(event)) {
        switch (event.type) {
            case AssistantMessageEvent::Type::Start: {
                partialMessage = event.partial;
                if (partialMessage) {
                    context.messages.push_back(partialMessage);
                    addedPartial = true;
                    MessagePtr snapshot = partialMessage;
                    emit(makeMessageStart(snapshot));
                }
                break;
            }
            case AssistantMessageEvent::Type::TextStart:
            case AssistantMessageEvent::Type::TextDelta:
            case AssistantMessageEvent::Type::TextEnd:
            case AssistantMessageEvent::Type::ThinkingStart:
            case AssistantMessageEvent::Type::ThinkingDelta:
            case AssistantMessageEvent::Type::ThinkingEnd:
            case AssistantMessageEvent::Type::ToolCallStart:
            case AssistantMessageEvent::Type::ToolCallDelta:
            case AssistantMessageEvent::Type::ToolCallEnd: {
                if (partialMessage) {
                    partialMessage = event.partial;
                    if (!context.messages.empty()) {
                        context.messages[context.messages.size() - 1] = partialMessage;
                    }
                    MessagePtr snapshot = partialMessage;
                    emit(makeMessageUpdate(event, snapshot));
                }
                break;
            }
            case AssistantMessageEvent::Type::Done:
            case AssistantMessageEvent::Type::Error: {
                AssistantMessage result = response.result();
                result.hasThinkingLevel = true;
                result.thinkingLevel = config.hasReasoning ? config.reasoning : "off";
                finalMessage.reset(new AssistantMessage(result));
                if (addedPartial) {
                    context.messages[context.messages.size() - 1] = finalMessage;
                } else {
                    context.messages.push_back(finalMessage);
                    MessagePtr snapshot = finalMessage;
                    emit(makeMessageStart(snapshot));
                }
                MessagePtr endMessage = finalMessage;
                emit(makeMessageEnd(endMessage));
                sawTerminal = true;
                break;
            }
        }
        if (sawTerminal) break;
    }

    if (!sawTerminal) {
        AssistantMessage result = response.result();
        result.hasThinkingLevel = true;
        result.thinkingLevel = config.hasReasoning ? config.reasoning : "off";
        finalMessage.reset(new AssistantMessage(result));
        if (addedPartial) {
            context.messages[context.messages.size() - 1] = finalMessage;
        } else {
            context.messages.push_back(finalMessage);
            MessagePtr snapshot = finalMessage;
            emit(makeMessageStart(snapshot));
        }
        MessagePtr endMessage = finalMessage;
        emit(makeMessageEnd(endMessage));
    }
    return finalMessage;
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------

void applyThinkingLevelFromUpdate(const AgentLoopTurnUpdate& update, AgentLoopConfig& config) {
    if (!update.hasThinkingLevel) return;
    if (update.thinkingLevel == "off") {
        config.hasReasoning = false;
        config.reasoning.clear();
    } else {
        config.hasReasoning = true;
        config.reasoning = update.thinkingLevel;
    }
}

std::vector<MessagePtr> runLoop(AgentContext initialContext,
                                std::vector<MessagePtr> newMessages,
                                AgentLoopConfig config,
                                AbortSignalPtr signal,
                                const AgentEventSink& emit,
                                const StreamFn& streamFn) {
    AgentContext currentContext = initialContext;
    std::shared_ptr<AgentTurnContext> lastCompletedTurn;
    bool explicitContinuation = false;
    std::vector<MessagePtr> pendingMessages =
        config.getSteeringMessages ? config.getSteeringMessages() : std::vector<MessagePtr>();

    ToolHooks hooks;
    hooks.before = config.beforeToolCall;
    hooks.after = config.afterToolCall;
    hooks.missing = config.missingToolError;

    while (true) {
        bool hasMoreToolCalls = true;

        while (hasMoreToolCalls || !pendingMessages.empty()) {
            std::vector<MessagePtr> preparedMessages;
            if (lastCompletedTurn) {
                if (config.prepareNextTurn) {
                    AgentLoopTurnUpdate update = config.prepareNextTurn(*lastCompletedTurn);
                    if (update.hasContext) currentContext = update.context;
                    if (update.hasMessages) preparedMessages = update.messages;
                    if (update.hasModel) config.model = update.model;
                    applyThinkingLevelFromUpdate(update, config);
                }
                if (pendingMessages.empty()) {
                    pendingMessages = config.getSteeringMessages ? config.getSteeringMessages()
                                                                  : std::vector<MessagePtr>();
                }
                emit(makeTurnStart());
            }

            std::vector<MessagePtr> combined = preparedMessages;
            combined.insert(combined.end(), pendingMessages.begin(), pendingMessages.end());
            std::vector<MessagePtr> declared = declareToolChanges(currentContext, combined);
            for (size_t i = 0; i < declared.size(); ++i) {
                emit(makeMessageStart(declared[i]));
                emit(makeMessageEnd(declared[i]));
                currentContext.messages.push_back(declared[i]);
                newMessages.push_back(declared[i]);
            }
            pendingMessages.clear();

            if (config.prepareRequest) {
                PrepareRequestContext reqCtx;
                reqCtx.context = currentContext;
                reqCtx.model = config.model;
                reqCtx.thinkingLevel = config.hasReasoning ? config.reasoning : "off";
                AgentLoopTurnUpdate update = config.prepareRequest(reqCtx, signal);
                if (update.hasContext) currentContext = update.context;
                if (update.hasModel) config.model = update.model;
                applyThinkingLevelFromUpdate(update, config);
            }

            std::shared_ptr<AssistantMessage> message =
                streamAssistantResponse(currentContext, config, signal, emit, streamFn);
            newMessages.push_back(message);

            if (message->stopReason == "error" || message->stopReason == "aborted") {
                std::shared_ptr<AgentTurnContext> turn(new AgentTurnContext());
                turn->message = message;
                turn->context = currentContext;
                turn->newMessages = newMessages;
                lastCompletedTurn = turn;
                if (config.finishTurn) config.finishTurn(*turn, signal);
                emit(makeTurnEnd(message, std::vector<std::shared_ptr<ai::ToolResultMessage> >()));
                emit(makeAgentEnd(newMessages));
                return newMessages;
            }

            const std::vector<ToolCall> toolCalls = message->toolCalls();
            std::vector<std::shared_ptr<ai::ToolResultMessage> > toolResults;
            hasMoreToolCalls = false;
            if (!toolCalls.empty()) {
                ExecutedToolCallBatch executedBatch;
                if (message->stopReason == "length") {
                    executedBatch = failToolCallsFromTruncatedMessage(toolCalls, emit);
                } else {
                    executedBatch =
                        executeToolCalls(currentContext, *message, config, hooks, signal, emit);
                }
                for (size_t i = 0; i < executedBatch.messages.size(); ++i) {
                    toolResults.push_back(executedBatch.messages[i]);
                    MessagePtr asMessage = executedBatch.messages[i];
                    currentContext.messages.push_back(asMessage);
                    newMessages.push_back(asMessage);
                }
                hasMoreToolCalls = !executedBatch.terminate;
            }

            std::shared_ptr<AgentTurnContext> turn(new AgentTurnContext());
            turn->message = message;
            turn->toolResults = toolResults;
            turn->context = currentContext;
            turn->newMessages = newMessages;
            lastCompletedTurn = turn;

            TurnDecision decision = TurnDecision::None;
            if (config.finishTurn) decision = config.finishTurn(*turn, signal);
            emit(makeTurnEnd(message, toolResults));

            if (decision == TurnDecision::End) {
                emit(makeAgentEnd(newMessages));
                return newMessages;
            }
            explicitContinuation = decision == TurnDecision::Continue;
            pendingMessages =
                config.getSteeringMessages ? config.getSteeringMessages() : std::vector<MessagePtr>();
            if (hasMoreToolCalls || !pendingMessages.empty()) {
                explicitContinuation = false;
            }
        }

        std::vector<MessagePtr> followUpMessages =
            config.getFollowUpMessages ? config.getFollowUpMessages() : std::vector<MessagePtr>();
        if (!followUpMessages.empty()) {
            explicitContinuation = false;
            pendingMessages = followUpMessages;
            continue;
        }
        if (explicitContinuation) {
            explicitContinuation = false;
            continue;
        }
        break;
    }

    emit(makeAgentEnd(newMessages));
    return newMessages;
}

}  // namespace

std::vector<MessagePtr> runAgentLoop(const std::vector<MessagePtr>& prompts,
                                     const AgentContext& context,
                                     const AgentLoopConfig& config,
                                     const AgentEventSink& emit,
                                     AbortSignalPtr signal,
                                     const StreamFn& streamFn) {
    std::vector<MessagePtr> initialMessages = declareToolChanges(context, prompts);
    std::vector<MessagePtr> newMessages = initialMessages;
    AgentContext currentContext = context;
    currentContext.messages.insert(currentContext.messages.end(), initialMessages.begin(),
                                   initialMessages.end());

    emit(makeAgentStart());
    emit(makeTurnStart());
    for (size_t i = 0; i < initialMessages.size(); ++i) {
        emit(makeMessageStart(initialMessages[i]));
        emit(makeMessageEnd(initialMessages[i]));
    }

    return runLoop(currentContext, newMessages, config, signal, emit, streamFn);
}

std::vector<MessagePtr> runAgentLoopContinue(const AgentContext& context,
                                             const AgentLoopConfig& config,
                                             const AgentEventSink& emit,
                                             AbortSignalPtr signal,
                                             const StreamFn& streamFn) {
    if (context.messages.empty()) {
        throw std::runtime_error("Cannot continue: no messages in context");
    }
    const std::string lastRole = context.messages.back()->role();
    if (lastRole == "assistant") {
        throw std::runtime_error("Cannot continue from message role: assistant");
    }
    std::vector<MessagePtr> newMessages;
    AgentContext currentContext = context;
    emit(makeAgentStart());
    emit(makeTurnStart());
    return runLoop(currentContext, newMessages, config, signal, emit, streamFn);
}

RunToolCallOptions::RunToolCallOptions() {}

AgentToolCallOutcome runToolCall(const ToolCall& toolCall, const RunToolCallOptions& options) {
    ToolHooks hooks;
    hooks.before = options.beforeToolCall;
    hooks.after = options.afterToolCall;
    hooks.missing = options.missingToolError;
    AssistantMessage assistant = options.assistantMessage ? *options.assistantMessage : AssistantMessage();
    PreparedToolCall preparation =
        prepareToolCall(options.context, assistant, toolCall, hooks, options.signal, options.tools);
    if (preparation.immediate) {
        AgentToolCallOutcome outcome;
        outcome.toolCall = toolCall;
        outcome.result = preparation.immediateResult;
        outcome.isError = preparation.immediateIsError;
        outcome.hasDurationMs = false;
        return outcome;
    }
    std::function<void(const AgentToolResult&)> onUpdate = options.onUpdate;
    ExecutedToolCall executed = executePreparedToolCall(preparation, options.signal, onUpdate);
    return finalizeExecutedToolCall(options.context, assistant, preparation, executed, hooks,
                                    options.signal);
}

}  // namespace agent
}  // namespace pi
