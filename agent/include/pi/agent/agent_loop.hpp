#ifndef PI_AGENT_AGENT_LOOP_HPP
#define PI_AGENT_AGENT_LOOP_HPP

#include <functional>
#include <vector>

#include <pi/agent/types.hpp>

namespace pi {
namespace agent {

// Start an agent loop with a new prompt message (or batch). The prompt messages
// are added to the context and events are emitted for them. Runs synchronously
// on the calling thread and returns the run's new messages.
std::vector<MessagePtr> runAgentLoop(const std::vector<MessagePtr>& prompts,
                                     const AgentContext& context,
                                     const AgentLoopConfig& config,
                                     const AgentEventSink& emit,
                                     AbortSignalPtr signal,
                                     const StreamFn& streamFn);

// Continue from the current context without adding a new message. The last
// message must not be an assistant message.
std::vector<MessagePtr> runAgentLoopContinue(const AgentContext& context,
                                             const AgentLoopConfig& config,
                                             const AgentEventSink& emit,
                                             AbortSignalPtr signal,
                                             const StreamFn& streamFn);

// Options for runToolCall. Mirrors ToolCallHooks plus what the model-issued
// tool call path receives.
struct RunToolCallOptions {
    std::vector<AgentTool> tools;
    std::shared_ptr<AssistantMessage> assistantMessage;
    AgentContext context;
    AbortSignalPtr signal;
    std::function<void(const AgentToolResult&)> onUpdate;
    BeforeToolCallFn beforeToolCall;
    AfterToolCallFn afterToolCall;
    MissingToolErrorFn missingToolError;

    RunToolCallOptions();
};

// Run one tool call through argument preparation, schema validation,
// beforeToolCall, execution, and afterToolCall. Emits no events and adds no
// messages. Never throws for tool failures; they come back as isError=true.
AgentToolCallOutcome runToolCall(const ToolCall& toolCall, const RunToolCallOptions& options);

}  // namespace agent
}  // namespace pi

#endif
