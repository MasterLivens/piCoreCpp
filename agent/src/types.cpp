#include <pi/agent/types.hpp>

namespace pi {
namespace agent {

AgentToolResult::AgentToolResult()
    : hasDetails(false),
      details(Json::object()),
      hasStructuredContent(false),
      hasUsage(false),
      isError(false),
      terminate(false) {}

AfterToolCallResult::AfterToolCallResult()
    : hasContent(false),
      hasDetails(false),
      hasStructuredContent(false),
      hasIsError(false),
      isError(false),
      hasUsage(false),
      hasTerminate(false),
      terminate(false) {}

BeforeToolCallResult::BeforeToolCallResult() : block(false), hasReason(false), terminate(false) {}

AgentTool::AgentTool()
    : hasOutputSchema(false),
      hasReplay(false),
      hasExecutionMode(false) {}

ToolDef AgentTool::declaration() const {
    return ai::toToolDeclaration(*this);
}

AfterToolCallContext::AfterToolCallContext() : isError(false) {}

AgentToolCallOutcome::AgentToolCallOutcome() : isError(false), hasDurationMs(false), durationMs(0) {}

AgentTurnContext::AgentTurnContext() {}

AgentLoopTurnUpdate::AgentLoopTurnUpdate()
    : hasContext(false),
      hasMessages(false),
      hasModel(false),
      hasThinkingLevel(false) {}

AgentLoopConfig::AgentLoopConfig()
    : hasReasoning(false),
      hasSessionId(false),
      hasApiKey(false),
      hasTransport(false),
      hasIdentity(false),
      toolExecution(ToolExecutionMode::Parallel) {}

AgentEvent::AgentEvent()
    : type(Type::AgentStart),
      isError(false),
      hasDurationMs(false),
      durationMs(0) {}


}  // namespace agent
}  // namespace pi
