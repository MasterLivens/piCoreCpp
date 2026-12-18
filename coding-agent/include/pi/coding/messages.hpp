#ifndef PI_CODING_MESSAGES_HPP
#define PI_CODING_MESSAGES_HPP

#include <memory>
#include <string>
#include <vector>

#include <pi/ai/types.hpp>

namespace pi {
namespace coding {

using ai::ContentBlock;
using ai::Json;
using ai::Message;
using ai::MessagePtr;
using ai::UserMessage;

// Convert coding-agent AgentMessages (custom roles included) to LLM messages.
// Mirrors packages/coding-agent/src/core/messages.ts convertToLlm.
std::vector<MessagePtr> convertToLlm(const std::vector<MessagePtr>& messages);

// Build a "custom" role message (extension-injected; participates in context).
MessagePtr createCustomMessage(const std::string& customType,
                               const Json& content,
                               bool display,
                               bool hasDetails,
                               const Json& details,
                               int64_t timestampMs);

// Build a "bashExecution" role message.
MessagePtr createBashExecutionMessage(const std::string& command,
                                      const std::string& output,
                                      bool hasExitCode,
                                      int exitCode,
                                      bool cancelled,
                                      bool truncated,
                                      bool hasFullOutputPath,
                                      const std::string& fullOutputPath,
                                      bool hasFullOutputError,
                                      const std::string& fullOutputError,
                                      bool excludeFromContext,
                                      int64_t timestampMs);

MessagePtr createBranchSummaryMessage(const std::string& summary, const std::string& fromId,
                                      int64_t timestampMs);
MessagePtr createCompactionSummaryMessage(const std::string& summary, double tokensBefore,
                                          int64_t timestampMs);

std::string bashExecutionToText(const Json& message);
std::string messageText(const Json& content);
std::string messageText(const Message& message);

}  // namespace coding
}  // namespace pi

#endif
