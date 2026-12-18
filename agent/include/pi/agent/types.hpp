#ifndef PI_AGENT_TYPES_HPP
#define PI_AGENT_TYPES_HPP

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <pi/ai/abort.hpp>
#include <pi/ai/event_stream.hpp>
#include <pi/ai/transcript.hpp>
#include <pi/ai/types.hpp>

namespace pi {
namespace agent {

using ai::AbortSignal;
using ai::AbortSignalPtr;
using ai::AssistantMessage;
using ai::AssistantMessageEventStream;
using ai::AssistantMessageEvent;
using ai::ClientIdentity;
using ai::ContentBlock;
using ai::Json;
using ai::Message;
using ai::MessagePtr;
using ai::Model;
using ai::StreamOptions;
using ai::SystemMessage;
using ai::ToolCall;
using ai::ToolDef;
using ai::Usage;

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

struct AgentToolResult {
    std::vector<ContentBlock> content;
    bool hasDetails;
    Json details;
    bool hasStructuredContent;
    Json structuredContent;
    bool hasUsage;
    Usage usage;
    bool isError;
    bool terminate;

    AgentToolResult();
};

struct AfterToolCallResult {
    bool hasContent;
    std::vector<ContentBlock> content;
    bool hasDetails;
    Json details;
    bool hasStructuredContent;
    Json structuredContent;
    bool hasIsError;
    bool isError;
    bool hasUsage;
    Usage usage;
    bool hasTerminate;
    bool terminate;

    AfterToolCallResult();
};

struct BeforeToolCallResult {
    bool block;
    bool hasReason;
    std::string reason;
    bool terminate;

    BeforeToolCallResult();
};

typedef std::function<void(const AgentToolResult&)> ToolUpdateFn;
typedef std::function<AgentToolResult(const std::string& toolCallId, const Json& params,
                                      AbortSignalPtr signal, ToolUpdateFn onUpdate)>
    ToolExecuteFn;

struct AgentTool : public ToolDef {
    std::string label;
    // Optional compatibility shim applied before schema validation.
    std::function<Json(const Json&)> prepareArguments;
    bool hasOutputSchema;
    Json outputSchema;
    ToolExecuteFn execute;
    bool hasReplay;
    std::string replay;
    bool hasExecutionMode;
    std::string executionMode;  // "sequential" | "parallel"

    AgentTool();

    // The declaration sent to the model: no label, execute or other runtime fields.
    ToolDef declaration() const;
};

struct AgentContext {
    std::vector<MessagePtr> messages;
    std::vector<AgentTool> tools;
};

struct BeforeToolCallContext {
    AssistantMessage assistantMessage;
    ToolCall toolCall;
    Json args;
    AgentContext context;
};

struct AfterToolCallContext {
    AssistantMessage assistantMessage;
    ToolCall toolCall;
    Json args;
    AgentToolResult result;
    bool isError;
    AgentContext context;

    AfterToolCallContext();
};

struct AgentToolCallOutcome {
    ToolCall toolCall;
    AgentToolResult result;
    bool isError;
    bool hasDurationMs;
    double durationMs;

    AgentToolCallOutcome();
};

// ---------------------------------------------------------------------------
// Loop configuration and updates
// ---------------------------------------------------------------------------

struct AgentTurnContext {
    std::shared_ptr<AssistantMessage> message;
    std::vector<std::shared_ptr<ai::ToolResultMessage> > toolResults;
    AgentContext context;
    std::vector<MessagePtr> newMessages;

    AgentTurnContext();
};

enum class TurnDecision { None, Continue, End };

enum class ToolExecutionMode { Sequential, Parallel };
enum class QueueMode { All, OneAtATime };

// Replacement state for a turn or request. All fields are optional; a default
// value changes nothing (the C++ counterpart of `undefined`).
struct AgentLoopTurnUpdate {
    bool hasContext;
    AgentContext context;
    bool hasMessages;
    std::vector<MessagePtr> messages;
    bool hasModel;
    Model model;
    bool hasThinkingLevel;
    std::string thinkingLevel;

    AgentLoopTurnUpdate();
};

struct PrepareRequestContext {
    AgentContext context;
    Model model;
    std::string thinkingLevel;
};

typedef std::vector<MessagePtr> MessageList;

typedef std::function<std::vector<MessagePtr>(const std::vector<MessagePtr>&)> ConvertToLlmFn;
typedef std::function<std::vector<MessagePtr>(const std::vector<MessagePtr>&, AbortSignalPtr)>
    TransformContextFn;
typedef std::function<std::string(const std::string&)> GetApiKeyFn;
typedef std::function<TurnDecision(const AgentTurnContext&, AbortSignalPtr)> FinishTurnFn;
typedef std::function<AgentLoopTurnUpdate(const PrepareRequestContext&, AbortSignalPtr)> PrepareRequestFn;
typedef std::function<AgentLoopTurnUpdate(const AgentTurnContext&)> PrepareNextTurnFn;
typedef std::function<std::vector<MessagePtr>()> GetMessagesFn;
typedef std::function<BeforeToolCallResult(BeforeToolCallContext&, AbortSignalPtr)>
    BeforeToolCallFn;
typedef std::function<AfterToolCallResult(AfterToolCallContext&, AbortSignalPtr)>
    AfterToolCallFn;
typedef std::function<std::string(const ToolCall&)> MissingToolErrorFn;

struct AgentLoopConfig {
    Model model;
    bool hasReasoning;
    std::string reasoning;  // empty when off
    std::string sessionId;
    bool hasSessionId;
    std::string apiKey;
    bool hasApiKey;
    std::string transport;
    bool hasTransport;
    ClientIdentity identity;
    bool hasIdentity;
    ToolExecutionMode toolExecution;
    StreamOptions streamOptions;

    ConvertToLlmFn convertToLlm;
    TransformContextFn transformContext;
    GetApiKeyFn getApiKey;
    FinishTurnFn finishTurn;
    PrepareRequestFn prepareRequest;
    PrepareNextTurnFn prepareNextTurn;
    GetMessagesFn getSteeringMessages;
    GetMessagesFn getFollowUpMessages;
    BeforeToolCallFn beforeToolCall;
    AfterToolCallFn afterToolCall;
    MissingToolErrorFn missingToolError;

    AgentLoopConfig();
};

typedef std::function<ai::AssistantMessageEventStream(const Model&,
                                                      const ai::TranscriptContext&,
                                                      const StreamOptions&)>
    StreamFn;

struct AgentEvent;
typedef std::function<void(const AgentEvent&)> AgentEventSink;

// ---------------------------------------------------------------------------
// Agent events
// ---------------------------------------------------------------------------

struct AgentEvent {
    enum class Type {
        AgentStart,
        AgentEnd,
        TurnStart,
        TurnEnd,
        MessageStart,
        MessageUpdate,
        MessageEnd,
        ToolExecutionStart,
        ToolExecutionUpdate,
        ToolExecutionEnd
    };

    Type type;
    // agent_end: all messages produced by the run.
    std::vector<MessagePtr> messages;
    // turn_end / message_*: the message.
    MessagePtr message;
    // turn_end: tool result messages of the turn.
    std::vector<MessagePtr> toolResults;
    // message_update: the provider stream event.
    AssistantMessageEvent assistantMessageEvent;
    // tool execution events.
    std::string toolCallId;
    std::string toolName;
    Json args;
    // tool_execution_update (partialResult) and tool_execution_end (result).
    AgentToolResult result;
    bool isError;
    bool hasDurationMs;
    double durationMs;

    AgentEvent();
};

}  // namespace agent
}  // namespace pi

#endif
