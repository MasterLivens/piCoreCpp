#ifndef PI_AI_TRANSCRIPT_HPP
#define PI_AI_TRANSCRIPT_HPP

#include <memory>
#include <string>
#include <vector>

#include <pi/ai/types.hpp>

namespace pi {
namespace ai {

struct ToolStateChanges {
    std::vector<ToolDef> toolsAdded;
    std::vector<std::string> toolsRemoved;
};

// Leading system message for a prompt and tool set; nullptr when both are empty.
std::shared_ptr<SystemMessage> createInitialSystemMessage(bool hasSystemPrompt,
                                                          const std::string& systemPrompt,
                                                          const std::vector<ToolDef>& tools);

// Folds Context.systemPrompt and Context.tools into a leading system message.
TranscriptContext normalizeContext(const Context& context);

std::shared_ptr<SystemMessage> getInitialSystemMessage(const std::vector<MessagePtr>& messages);
std::vector<MessagePtr> withoutInitialSystemMessage(const std::vector<MessagePtr>& messages);

// Resolve the tools available after applying every transcript delta in order.
std::vector<ToolDef> getCurrentTools(const std::vector<MessagePtr>& messages);

// Replay every system message into one leading system message holding the
// current prompt, named sections and tools.
std::shared_ptr<SystemMessage> getCurrentSystemMessage(const std::vector<MessagePtr>& messages);
std::string getCurrentSystemPrompt(const std::vector<MessagePtr>& messages);

// Render a system message as a complete prompt: content followed by sections.
std::string getSystemMessageText(const SystemMessage& message);
std::string renderSystemMessageUpdate(const SystemMessage& message);

// Rebuild the transcript so the replayed system state leads and all system
// messages after it are dropped.
TranscriptContext collapseSystemMessages(const TranscriptContext& context);

// Strip executable and display-only fields from a tool declaration.
ToolDef toToolDeclaration(const ToolDef& tool);
bool declarationsEqual(const ToolDef& left, const ToolDef& right);

// Compare two complete tool states. A changed definition is a removal followed
// by an addition.
ToolStateChanges getToolStateChanges(const std::vector<ToolDef>& previous,
                                     const std::vector<ToolDef>& current);

}  // namespace ai
}  // namespace pi

#endif
