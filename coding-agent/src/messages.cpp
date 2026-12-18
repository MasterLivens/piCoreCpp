#include <pi/coding/messages.hpp>

#include <pi/ai/types.hpp>

namespace pi {
namespace coding {

namespace {

const char* kCompactionSummaryPrefix =
    "The conversation history before this point was compacted into the following summary:\n\n"
    "<summary>\n";
const char* kCompactionSummarySuffix = "\n</summary>";
const char* kBranchSummaryPrefix =
    "The following is a summary of a branch that this conversation came back from:\n\n<summary>\n";
const char* kBranchSummarySuffix = "</summary>";

Json makeUserContent(const std::string& text) {
    Json blocks = Json::array();
    Json block = Json::object();
    block["type"] = "text";
    block["text"] = text;
    blocks.push_back(block);
    return blocks;
}

MessagePtr makeUserMessageFromJson(const Json& content, int64_t timestampMs) {
    std::shared_ptr<UserMessage> message(new UserMessage());
    message->content = content;
    message->timestamp = timestampMs;
    return message;
}

std::string joinTextBlocks(const Json& content, const std::string& separator) {
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) return "";
    std::string out;
    bool first = true;
    for (size_t i = 0; i < content.size(); ++i) {
        const Json& block = content[i];
        if (!block.is_object() || block.value("type", std::string()) != "text") continue;
        if (!first) out += separator;
        first = false;
        out += block.value("text", std::string());
    }
    return out;
}

}  // namespace

std::string bashExecutionToText(const Json& m) {
    std::string text = "Ran `" + m.value("command", std::string()) + "`\n";
    const std::string output = m.value("output", std::string());
    if (!output.empty()) {
        text += "```\n" + output + "\n```";
    } else {
        text += "(no output)";
    }
    if (m.value("cancelled", false)) {
        text += "\n\n(command cancelled)";
    } else if (m.find("exitCode") != m.end() && !m.at("exitCode").is_null() &&
               m.at("exitCode").is_number() && m.at("exitCode").get<double>() != 0) {
        text += "\n\nCommand exited with code " + m.at("exitCode").dump();
    }
    if (m.value("truncated", false)) {
        if (m.find("fullOutputPath") != m.end() && m.at("fullOutputPath").is_string()) {
            text += "\n\n[Output truncated. Full output: " +
                    m.at("fullOutputPath").get<std::string>() + "]";
        } else if (m.find("fullOutputError") != m.end() && m.at("fullOutputError").is_string()) {
            text += "\n\n[Output truncated. Could not save the full output: " +
                    m.at("fullOutputError").get<std::string>() + "]";
        } else {
            text += "\n\n[Output truncated]";
        }
    }
    return text;
}

std::vector<MessagePtr> convertToLlm(const std::vector<MessagePtr>& messages) {
    std::vector<MessagePtr> out;
    for (size_t i = 0; i < messages.size(); ++i) {
        const MessagePtr& m = messages[i];
        if (!m) continue;
        const std::string role = m->role();
        if (role == "system" || role == "user" || role == "assistant" || role == "toolResult") {
            out.push_back(m);
        } else if (role == "bashExecution") {
            const Json j = m->toJson();
            if (j.value("excludeFromContext", false)) continue;
            out.push_back(makeUserMessageFromJson(makeUserContent(bashExecutionToText(j)),
                                                  j.value("timestamp", static_cast<int64_t>(0))));
        } else if (role == "custom") {
            const Json j = m->toJson();
            Json content;
            if (j.find("content") != j.end() && j.at("content").is_string()) {
                content = makeUserContent(j.at("content").get<std::string>());
            } else if (j.find("content") != j.end()) {
                content = j.at("content");
            } else {
                content = Json::array();
            }
            out.push_back(makeUserMessageFromJson(content, j.value("timestamp", static_cast<int64_t>(0))));
        } else if (role == "branchSummary") {
            const Json j = m->toJson();
            out.push_back(makeUserMessageFromJson(
                makeUserContent(kBranchSummaryPrefix + j.value("summary", std::string()) +
                                kBranchSummarySuffix),
                j.value("timestamp", static_cast<int64_t>(0))));
        } else if (role == "compactionSummary") {
            const Json j = m->toJson();
            out.push_back(makeUserMessageFromJson(
                makeUserContent(kCompactionSummaryPrefix + j.value("summary", std::string()) +
                                kCompactionSummarySuffix),
                j.value("timestamp", static_cast<int64_t>(0))));
        }
    }
    return out;
}

MessagePtr createCustomMessage(const std::string& customType, const Json& content, bool display,
                               bool hasDetails, const Json& details, int64_t timestampMs) {
    Json payload = Json::object();
    payload["role"] = "custom";
    payload["customType"] = customType;
    payload["content"] = content;
    payload["display"] = display;
    if (hasDetails) payload["details"] = details;
    payload["timestamp"] = timestampMs;
    std::shared_ptr<ai::CustomMessage> message(new ai::CustomMessage(payload));
    return message;
}

MessagePtr createBashExecutionMessage(const std::string& command, const std::string& output,
                                      bool hasExitCode, int exitCode, bool cancelled,
                                      bool truncated, bool hasFullOutputPath,
                                      const std::string& fullOutputPath, bool hasFullOutputError,
                                      const std::string& fullOutputError,
                                      bool excludeFromContext, int64_t timestampMs) {
    Json payload = Json::object();
    payload["role"] = "bashExecution";
    payload["command"] = command;
    payload["output"] = output;
    if (hasExitCode) payload["exitCode"] = exitCode;
    payload["cancelled"] = cancelled;
    payload["truncated"] = truncated;
    if (hasFullOutputPath) payload["fullOutputPath"] = fullOutputPath;
    if (hasFullOutputError) payload["fullOutputError"] = fullOutputError;
    payload["timestamp"] = timestampMs;
    if (excludeFromContext) payload["excludeFromContext"] = true;
    std::shared_ptr<ai::CustomMessage> message(new ai::CustomMessage(payload));
    return message;
}

MessagePtr createBranchSummaryMessage(const std::string& summary, const std::string& fromId,
                                      int64_t timestampMs) {
    Json payload = Json::object();
    payload["role"] = "branchSummary";
    payload["summary"] = summary;
    payload["fromId"] = fromId;
    payload["timestamp"] = timestampMs;
    std::shared_ptr<ai::CustomMessage> message(new ai::CustomMessage(payload));
    return message;
}

MessagePtr createCompactionSummaryMessage(const std::string& summary, double tokensBefore,
                                          int64_t timestampMs) {
    Json payload = Json::object();
    payload["role"] = "compactionSummary";
    payload["summary"] = summary;
    payload["tokensBefore"] = tokensBefore;
    payload["timestamp"] = timestampMs;
    std::shared_ptr<ai::CustomMessage> message(new ai::CustomMessage(payload));
    return message;
}

std::string messageText(const Json& content) { return joinTextBlocks(content, " "); }

std::string messageText(const Message& message) {
    const std::string role = message.role();
    if (role == "user" || role == "system" || role == "assistant" || role == "toolResult" ||
        role == "custom") {
        return messageText(message.toJson().value("content", Json("")));
    }
    return "";
}

}  // namespace coding
}  // namespace pi
