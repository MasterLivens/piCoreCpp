#include "test_harness.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include <pi/agent/proxy.hpp>
#include <pi/ai/event_stream.hpp>
#include <pi/ai/streaming_json.hpp>
#include <pi/ai/transcript.hpp>
#include <pi/ai/validation.hpp>

using namespace pi::ai;
using namespace pi::agent;

namespace {

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

Json objectOf(const std::vector<std::pair<std::string, Json> >& fields) {
    Json j = Json::object();
    for (size_t i = 0; i < fields.size(); ++i) j[fields[i].first] = fields[i].second;
    return j;
}

struct OneShotServer {
    int listenFd;
    int port;
    std::atomic<bool> done;

    OneShotServer() : done(false) {
        listenFd = ::socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(listenFd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr;
        std::memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        ::bind(listenFd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
        ::listen(listenFd, 4);
        socklen_t len = sizeof(addr);
        getsockname(listenFd, reinterpret_cast<struct sockaddr*>(&addr), &len);
        port = ntohs(addr.sin_port);
    }

    ~OneShotServer() { ::close(listenFd); }

    std::string url() const { return "http://127.0.0.1:" + std::to_string(port); }

    void serve(int statusCode, const std::string& statusText, const std::string& body,
               std::string* requestOut = NULL) {
        int fd = listenFd;
        std::thread worker([fd, statusCode, statusText, body, requestOut, this]() {
            int client = ::accept(fd, NULL, NULL);
            if (client < 0) return;
            std::string request;
            char buffer[4096];
            size_t headerEnd = std::string::npos;
            while (true) {
                ssize_t n = ::recv(client, buffer, sizeof(buffer), 0);
                if (n <= 0) break;
                request.append(buffer, static_cast<size_t>(n));
                headerEnd = request.find("\r\n\r\n");
                if (headerEnd != std::string::npos) break;
            }
            size_t contentLength = 0;
            if (headerEnd != std::string::npos) {
                size_t pos = request.find("Content-Length:");
                if (pos == std::string::npos)
                    pos = request.find("content-length:");
                if (pos != std::string::npos) {
                    size_t lineEnd = request.find("\r\n", pos);
                    if (lineEnd != std::string::npos) {
                        std::string value =
                            request.substr(pos + std::string("Content-Length:").size(),
                                           lineEnd - pos - std::string("Content-Length:").size());
                        contentLength = static_cast<size_t>(std::strtoul(value.c_str(), NULL, 10));
                    }
                }
                while (request.size() < headerEnd + 4 + contentLength) {
                    ssize_t n = ::recv(client, buffer, sizeof(buffer), 0);
                    if (n <= 0) break;
                    request.append(buffer, static_cast<size_t>(n));
                }
            }
            if (requestOut) *requestOut = request;
            std::string response = "HTTP/1.1 " + std::to_string(statusCode) + " " + statusText +
                                   "\r\nContent-Type: text/event-stream\r\nContent-Length: " +
                                   std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            size_t sent = 0;
            while (sent < response.size()) {
                ssize_t n = ::send(client, response.data() + sent, response.size() - sent, 0);
                if (n <= 0) break;
                sent += static_cast<size_t>(n);
            }
            ::close(client);
            done.store(true);
        });
        worker.detach();
    }
};

Model proxyModel() {
    Model m;
    m.id = "gpt-5.4";
    m.name = "GPT-5.4";
    m.api = "openai-responses";
    m.provider = "openai";
    m.baseUrl = "https://api.openai.com/v1";
    m.reasoning = true;
    m.input.push_back("text");
    m.contextWindow = 400000;
    m.maxTokens = 128000;
    return m;
}

Json usageJson() {
    Usage usage;
    return usage.toJson();
}

std::string sse(const std::vector<Json>& events) {
    std::string out;
    for (size_t i = 0; i < events.size(); ++i) out += "data: " + events[i].dump() + "\n\n";
    return out;
}

Json startEvent() {
    Json e = Json::object();
    e["type"] = "start";
    return e;
}

}  // namespace

TEST(streaming_json_arguments) {
    ToolCallArgumentsStream stream;
    Json a = stream.append("{\"path\":\"a.ts\",\"content\":\"line \\\"quoted\\\" ");
    CHECK(a.is_object());
    CHECK_EQ(a["path"], Json("a.ts"));
    CHECK_EQ(a["content"], Json("line \"quoted\" "));
    Json b = stream.append("end\\n\"}");
    CHECK_EQ(b["content"], Json("line \"quoted\" end\n"));
    ToolCall out;
    stream.finish(out);
    CHECK(!out.hasArgumentsError);
    CHECK_EQ(out.arguments["path"], Json("a.ts"));
    CHECK_EQ(out.arguments["content"], Json("line \"quoted\" end\n"));
}

TEST(streaming_json_malformed_reports_error) {
    ToolCallArgumentsStream stream;
    stream.append("{\"path\":\"a.ts\",\"content\":");
    ToolCall out;
    stream.finish(out);
    CHECK(out.hasArgumentsError);
    CHECK(contains(out.argumentsError, "Received arguments:"));
    CHECK(out.arguments.is_object() && out.arguments.empty());

    ToolCallArgumentsStream other;
    other.append("[1,2]");
    ToolCall out2;
    other.finish(out2);
    CHECK(out2.hasArgumentsError);
    CHECK(contains(out2.argumentsError, "JSON object"));
}

TEST(streaming_json_replaces_and_handles_escapes) {
    ToolCallArgumentsStream stream;
    stream.append("{\"value\":\"abc");
    ToolCallArgumentsStream::ReplaceResult same = stream.replace("{\"value\":\"abcdef\"}");
    CHECK(same.hasDelta);
    CHECK_EQ(same.delta, "def\"}");
    CHECK_EQ(same.arguments["value"], Json("abcdef"));

    ToolCallArgumentsStream::ReplaceResult restarted = stream.replace("{\"value\":\"\\u0041\\n\"}");
    CHECK(!restarted.hasDelta);
    CHECK_EQ(restarted.arguments["value"], Json("A\n"));

    ToolCallArgumentsStream nested;
    Json partial = nested.append("{\"items\":[{\"a\":1},{\"a\":");
    CHECK(partial["items"].is_array());
    CHECK_EQ(partial["items"].size(), 2u);
    CHECK(partial["items"][1].is_object());
}

TEST(validation_coerces_like_pi_schema) {
    ToolDef tool;
    tool.name = "echo";
    tool.description = "echo";
    tool.parameters = Json::object();
    tool.parameters["type"] = "object";
    Json props = Json::object();
    Json valueProp = Json::object();
    valueProp["type"] = "string";
    props["value"] = valueProp;
    Json listProp = Json::object();
    listProp["type"] = "array";
    Json item = Json::object();
    item["type"] = "string";
    listProp["items"] = item;
    props["list"] = listProp;
    Json optProp = Json::object();
    optProp["type"] = "string";
    props["optional"] = optProp;
    tool.parameters["properties"] = props;
    Json required = Json::array();
    required.push_back("value");
    tool.parameters["required"] = required;
    tool.parameters["additionalProperties"] = false;

    ToolCall call;
    call.name = "echo";
    call.id = "1";
    call.arguments = Json::object();
    call.arguments["value"] = 42;
    call.arguments["list"] = "single";
    call.arguments["optional"] = Json();
    Json validated = validateToolArguments(tool, call);
    CHECK_EQ(validated["value"], Json("42"));
    CHECK(validated["list"].is_array() && validated["list"].size() == 1u);
    CHECK_EQ(validated["list"][0], Json("single"));
    CHECK(validated.find("optional") == validated.end());

    ToolCall bad;
    bad.name = "echo";
    bad.id = "2";
    bad.arguments = Json::object();
    Json nested = Json::object();
    nested["x"] = true;
    bad.arguments["value"] = nested;
    CHECK_THROWS(validateToolArguments(tool, bad));

    ToolCall badError = bad;
    badError.hasArgumentsError = true;
    badError.argumentsError = "broken";
    CHECK_THROWS(validateToolArguments(tool, badError));
}

TEST(transcript_helpers) {
    Context context;
    context.hasSystemPrompt = true;
    context.systemPrompt = "base prompt";
    ToolDef tool;
    tool.name = "echo";
    tool.description = "echo";
    tool.parameters = objectOf(std::vector<std::pair<std::string, Json> >(1, std::make_pair("type", Json("object"))));
    context.tools.push_back(tool);
    TranscriptContext normalized = normalizeContext(context);
    CHECK_EQ(normalized.messages.size(), 1u);
    std::shared_ptr<SystemMessage> head = getInitialSystemMessage(normalized.messages);
    CHECK(head != nullptr);
    CHECK_EQ(getCurrentSystemPrompt(normalized.messages), "base prompt");
    std::vector<ToolDef> tools = getCurrentTools(normalized.messages);
    CHECK_EQ(tools.size(), 1u);

    // Sections replay and updates.
    std::vector<MessagePtr> messages = normalized.messages;
    std::shared_ptr<SystemMessage> update(new SystemMessage());
    update->content = "";
    update->hasSections = true;
    update->sections = Json::object();
    update->sections["skills"] = "<skills>x</skills>";
    update->hasToolsRemoved = true;
    update->toolsRemoved.push_back("echo");
    update->timestamp = 2;
    messages.push_back(update);
    CHECK_EQ(getCurrentTools(messages).size(), 0u);
    std::shared_ptr<SystemMessage> current = getCurrentSystemMessage(messages);
    std::string promptText = getCurrentSystemPrompt(messages);
    CHECK(contains(promptText, "base prompt"));
    CHECK(contains(promptText, "<skills>x</skills>"));

    // Tool state changes: changed definition is a remove + add.
    std::vector<ToolDef> previous;
    previous.push_back(tool);
    std::vector<ToolDef> currentTools;
    tool.description = "changed";
    currentTools.push_back(tool);
    ToolStateChanges changes = getToolStateChanges(previous, currentTools);
    CHECK_EQ(changes.toolsAdded.size(), 1u);
    CHECK_EQ(changes.toolsRemoved.size(), 1u);
    CHECK_EQ(changes.toolsRemoved[0], "echo");
}

TEST(event_stream_queue_and_result) {
    AssistantMessageEventStream stream;
    std::shared_ptr<AssistantMessage> partial(new AssistantMessage());
    partial->timestamp = nowMillis();
    stream.push(AssistantMessageEvent::makeStart(partial));
    stream.push(AssistantMessageEvent::makeTextDelta(0, "hi", partial));
    std::shared_ptr<AssistantMessage> finalMessage(new AssistantMessage());
    finalMessage->timestamp = nowMillis();
    finalMessage->content.push_back(ContentBlock::makeText("hi"));
    finalMessage->stopReason = "stop";
    stream.push(AssistantMessageEvent::makeDone("stop", finalMessage));

    AssistantMessageEvent event;
    std::vector<std::string> types;
    while (stream.next(event)) types.push_back(event.typeName());
    CHECK_EQ(types.size(), 3u);
    CHECK_EQ(types[0], "start");
    CHECK_EQ(types[1], "text_delta");
    CHECK_EQ(types[2], "done");
    AssistantMessage result = stream.result();
    CHECK_EQ(result.stopReason, "stop");
    CHECK(result.hasDurationMs);
    CHECK(stream.done());
}

TEST(proxy_stream_basic_and_request_payload) {
    std::vector<Json> events;
    events.push_back(startEvent());
    Json textStart = Json::object();
    textStart["type"] = "text_start";
    textStart["contentIndex"] = 0;
    events.push_back(textStart);
    Json textDelta = Json::object();
    textDelta["type"] = "text_delta";
    textDelta["contentIndex"] = 0;
    textDelta["delta"] = "hello";
    events.push_back(textDelta);
    Json textEnd = Json::object();
    textEnd["type"] = "text_end";
    textEnd["contentIndex"] = 0;
    events.push_back(textEnd);
    Json done = Json::object();
    done["type"] = "done";
    done["reason"] = "stop";
    done["usage"] = usageJson();
    done["providerThinkingLevel"] = "high";
    events.push_back(done);

    OneShotServer server;
    std::string captured;
    server.serve(200, "OK", sse(events), &captured);

    Model model = proxyModel();
    TranscriptContext context;
    std::shared_ptr<UserMessage> user(new UserMessage());
    user->content = "hi";
    user->timestamp = 3;
    context.messages.push_back(user);

    ProxyStreamOptions options;
    options.authToken = "test-token";
    options.proxyUrl = server.url();
    options.hasSessionId = true;
    options.sessionId = "session-1";
    options.hasReasoning = true;
    options.reasoning = "high";

    AssistantMessageEventStream stream = streamProxy(model, context, options);
    std::vector<std::string> types;
    AssistantMessageEvent event;
    while (stream.next(event)) types.push_back(event.typeName());
    AssistantMessage result = stream.result();
    CHECK_EQ(types.size(), 5u);
    CHECK_EQ(types[0], "start");
    CHECK_EQ(types[1], "text_start");
    CHECK_EQ(types[2], "text_delta");
    CHECK_EQ(types[3], "text_end");
    CHECK_EQ(types[4], "done");
    CHECK_EQ(result.stopReason, "stop");
    CHECK_EQ(result.providerThinkingLevel, "high");
    CHECK_EQ(result.content.size(), 1u);
    if (!result.content.empty()) CHECK_EQ(result.content[0].text, "hello");

    CHECK(contains(captured, "Authorization: Bearer test-token"));
    CHECK(contains(captured, "Content-Type: application/json"));
    size_t bodyStart = captured.find("\r\n\r\n");
    CHECK(bodyStart != std::string::npos);
    if (bodyStart != std::string::npos) {
        Json body = Json::parse(captured.substr(bodyStart + 4), nullptr, false);
        CHECK(!body.is_discarded());
        if (!body.is_discarded()) {
            CHECK_EQ(body["model"]["id"], Json("gpt-5.4"));
            CHECK_EQ(body["context"]["messages"].size(), 1u);
            CHECK_EQ(body["options"]["sessionId"], Json("session-1"));
            CHECK_EQ(body["options"]["reasoning"], Json("high"));
        }
    }
}

TEST(proxy_stream_preserves_toolcall_end_metadata) {
    std::vector<Json> events;
    events.push_back(startEvent());
    Json toolStart = Json::object();
    toolStart["type"] = "toolcall_start";
    toolStart["contentIndex"] = 0;
    toolStart["id"] = "call_test|fc_test";
    toolStart["toolName"] = "lookup";
    events.push_back(toolStart);
    Json toolDelta = Json::object();
    toolDelta["type"] = "toolcall_delta";
    toolDelta["contentIndex"] = 0;
    toolDelta["delta"] = "{\"value\":\"hello\"}";
    events.push_back(toolDelta);
    Json toolEnd = Json::object();
    toolEnd["type"] = "toolcall_end";
    toolEnd["contentIndex"] = 0;
    Json toolCall = Json::object();
    toolCall["type"] = "toolCall";
    toolCall["id"] = "call_test|fc_test";
    toolCall["name"] = "lookup";
    toolCall["arguments"] = Json::object();
    toolCall["arguments"]["value"] = "hello";
    toolCall["namespace"] = "dynamic_tools";
    toolEnd["toolCall"] = toolCall;
    events.push_back(toolEnd);
    Json done = Json::object();
    done["type"] = "done";
    done["reason"] = "toolUse";
    done["usage"] = usageJson();
    events.push_back(done);

    OneShotServer server;
    server.serve(200, "OK", sse(events));

    ProxyStreamOptions options;
    options.authToken = "t";
    options.proxyUrl = server.url();
    Model model = proxyModel();
    TranscriptContext context;
    AssistantMessageEventStream stream = streamProxy(model, context, options);
    AssistantMessageEvent event;
    bool sawEnd = false;
    while (stream.next(event)) {
        if (event.type == AssistantMessageEvent::Type::ToolCallEnd) {
            sawEnd = true;
            CHECK(event.hasToolCall);
            CHECK(event.toolCall.hasNamespace && event.toolCall.namespace_ == "dynamic_tools");
        }
    }
    CHECK(sawEnd);
    AssistantMessage result = stream.result();
    CHECK_EQ(result.stopReason, "toolUse");
    CHECK_EQ(result.content.size(), 1u);
    if (!result.content.empty()) {
        CHECK(result.content[0].kind == ContentBlock::Kind::ToolCall);
        CHECK(result.content[0].toolCall.hasNamespace);
        CHECK_EQ(result.content[0].toolCall.namespace_, "dynamic_tools");
        CHECK_EQ(result.content[0].toolCall.arguments["value"], Json("hello"));
    }
}

TEST(proxy_stream_unterminated_done_event) {
    std::string body = "data: " + startEvent().dump() + "\n\n";
    Json done = Json::object();
    done["type"] = "done";
    done["reason"] = "stop";
    done["usage"] = usageJson();
    done["providerThinkingLevel"] = "high";
    body += "data: " + done.dump();  // no trailing newline

    OneShotServer server;
    server.serve(200, "OK", body);

    ProxyStreamOptions options;
    options.authToken = "t";
    options.proxyUrl = server.url();
    Model model = proxyModel();
    TranscriptContext context;
    AssistantMessageEventStream stream = streamProxy(model, context, options);
    std::vector<std::string> types;
    AssistantMessageEvent event;
    while (stream.next(event)) types.push_back(event.typeName());
    AssistantMessage result = stream.result();
    CHECK_EQ(types.size(), 2u);
    CHECK_EQ(types[0], "start");
    CHECK_EQ(types[1], "done");
    CHECK_EQ(result.stopReason, "stop");
    CHECK_EQ(result.providerThinkingLevel, "high");
}

TEST(proxy_stream_reports_closed_stream_without_terminal_event) {
    std::string body = "data: " + startEvent().dump() + "\n\n";
    OneShotServer server;
    server.serve(200, "OK", body);
    ProxyStreamOptions options;
    options.authToken = "t";
    options.proxyUrl = server.url();
    Model model = proxyModel();
    TranscriptContext context;
    AssistantMessageEventStream stream = streamProxy(model, context, options);
    std::vector<std::string> types;
    AssistantMessageEvent event;
    while (stream.next(event)) types.push_back(event.typeName());
    AssistantMessage result = stream.result();
    CHECK_EQ(types.size(), 2u);
    CHECK_EQ(types[0], "start");
    CHECK_EQ(types[1], "error");
    CHECK_EQ(result.stopReason, "error");
    CHECK(result.hasErrorMessage &&
          contains(result.errorMessage, "Connection closed by proxy server"));
}

TEST(proxy_stream_http_error) {
    OneShotServer server;
    Json errorBody = Json::object();
    errorBody["error"] = "bad token";
    server.serve(401, "Unauthorized", errorBody.dump());
    ProxyStreamOptions options;
    options.authToken = "bad";
    options.proxyUrl = server.url();
    Model model = proxyModel();
    TranscriptContext context;
    AssistantMessageEventStream stream = streamProxy(model, context, options);
    AssistantMessageEvent event;
    bool sawError = false;
    while (stream.next(event)) {
        if (event.type == AssistantMessageEvent::Type::Error) {
            sawError = true;
            CHECK(event.error && event.error->hasErrorMessage &&
                  event.error->errorMessage == "Proxy error: bad token");
        }
    }
    CHECK(sawError);
    AssistantMessage result = stream.result();
    CHECK_EQ(result.stopReason, "error");
}
