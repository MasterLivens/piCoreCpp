#ifndef PI_AGENT_TEST_HELPERS_HPP
#define PI_AGENT_TEST_HELPERS_HPP

#include <atomic>
#include <future>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <pi/agent/agent.hpp>
#include <pi/agent/agent_loop.hpp>
#include <pi/agent/types.hpp>

namespace pi_test_helpers {

using namespace pi::agent;
using namespace pi::ai;

inline Usage createUsage() { return Usage::empty(); }

inline Model createModel() {
    Model m;
    m.id = "mock";
    m.name = "mock";
    m.api = "openai-responses";
    m.provider = "openai";
    m.baseUrl = "https://example.invalid";
    m.reasoning = false;
    m.input.push_back("text");
    Json cost = Json::object();
    cost["input"] = 0;
    cost["output"] = 0;
    cost["cacheRead"] = 0;
    cost["cacheWrite"] = 0;
    m.cost = cost;
    m.contextWindow = 8192;
    m.maxTokens = 2048;
    return m;
}

inline std::shared_ptr<AssistantMessage> createAssistantMessage(
    const std::vector<ContentBlock>& content, const std::string& stopReason = "stop") {
    std::shared_ptr<AssistantMessage> m(new AssistantMessage());
    m->content = content;
    m->api = "openai-responses";
    m->provider = "openai";
    m->model = "mock";
    m->usage = createUsage();
    m->stopReason = stopReason;
    m->timestamp = nowMillis();
    return m;
}

inline std::shared_ptr<AssistantMessage> createAssistantText(const std::string& text,
                                                             const std::string& stopReason = "stop") {
    std::vector<ContentBlock> content;
    content.push_back(ContentBlock::makeText(text));
    return createAssistantMessage(content, stopReason);
}

inline std::shared_ptr<UserMessage> createUserMessage(const std::string& text) {
    std::shared_ptr<UserMessage> m(new UserMessage());
    m->content = text;
    m->timestamp = nowMillis();
    return m;
}

inline std::vector<MessagePtr> identityConverter(const std::vector<MessagePtr>& messages) {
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

inline Json objectSchema() {
    Json s = Json::object();
    s["type"] = "object";
    s["properties"] = Json::object();
    s["additionalProperties"] = false;
    return s;
}

inline Json stringPropertySchema(const std::string& name) {
    Json s = Json::object();
    s["type"] = "object";
    Json props = Json::object();
    Json prop = Json::object();
    prop["type"] = "string";
    props[name] = prop;
    s["properties"] = props;
    Json required = Json::array();
    required.push_back(name);
    s["required"] = required;
    s["additionalProperties"] = false;
    return s;
}

inline Json openStringPropertySchema(const std::string& name) {
    Json s = stringPropertySchema(name);
    s.erase("additionalProperties");
    return s;
}

inline std::string toolResultText(const std::shared_ptr<ToolResultMessage>& message) {
    return contentBlocksText(message->content, "");
}

inline std::chrono::milliseconds ms(int value) { return std::chrono::milliseconds(value); }

// Simple latch for synchronizing parallel tool tests.
class Latch {
public:
    explicit Latch(int count) : count_(count), open_(false) {}

    void countDown() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (count_ > 0) count_--;
        if (count_ == 0) {
            open_ = true;
            cv_.notify_all();
        }
    }

    bool waitFor(int timeoutMs) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, ms(timeoutMs), [this]() { return open_; });
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this]() { return open_; });
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    int count_;
    bool open_;
};

struct TestSimpleStream {
    std::vector<std::shared_ptr<AssistantMessage> > messages;
    size_t index;

    TestSimpleStream() : index(0) {}

    StreamFn makeFn() {
        return [this](const Model&, const TranscriptContext&, const StreamOptions&) {
            AssistantMessageEventStream stream;
            std::shared_ptr<AssistantMessage> message;
            if (index < messages.size()) {
                message = messages[index];
            } else {
                message = createAssistantText("done");
            }
            index++;
            if (message->stopReason == "error" || message->stopReason == "aborted") {
                stream.push(AssistantMessageEvent::makeError(message->stopReason, message));
            } else {
                stream.push(AssistantMessageEvent::makeDone(message->stopReason, message));
            }
            return stream;
        };
    }
};

}  // namespace pi_test_helpers

#endif
