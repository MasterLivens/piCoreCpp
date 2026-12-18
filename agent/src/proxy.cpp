#include <pi/agent/proxy.hpp>

#include <map>
#include <stdexcept>
#include <thread>

#include <pi/ai/http.hpp>
#include <pi/ai/streaming_json.hpp>

namespace pi {
namespace agent {

namespace {

std::string trimWhitespace(const std::string& value) {
    size_t start = 0;
    while (start < value.size() &&
           (value[start] == ' ' || value[start] == '\t' || value[start] == '\n' ||
            value[start] == '\r' || value[start] == '\f' || value[start] == '\v')) {
        ++start;
    }
    size_t end = value.size();
    while (end > start &&
           (value[end - 1] == ' ' || value[end - 1] == '\t' || value[end - 1] == '\n' ||
            value[end - 1] == '\r' || value[end - 1] == '\f' || value[end - 1] == '\v')) {
        --end;
    }
    return value.substr(start, end - start);
}

Json buildSerializableOptions(const StreamOptions& options) {
    Json out = Json::object();
    if (options.hasTemperature) out["temperature"] = options.temperature;
    if (options.hasSamplingParams) out["samplingParams"] = options.samplingParams;
    if (options.hasMaxTokens) out["maxTokens"] = options.maxTokens;
    if (options.hasReasoning) out["reasoning"] = options.reasoning;
    if (options.hasCacheRetention) out["cacheRetention"] = options.cacheRetention;
    if (options.hasSessionId) out["sessionId"] = options.sessionId;
    if (options.hasDisableContinuation) out["disableContinuation"] = options.disableContinuation;
    if (options.hasHeaders) out["headers"] = options.headers;
    if (options.hasMetadata) out["metadata"] = options.metadata;
    if (options.hasTransport) out["transport"] = options.transport;
    if (options.hasThinkingBudgets) out["thinkingBudgets"] = options.thinkingBudgets;
    if (options.hasMaxRetryDelayMs) out["maxRetryDelayMs"] = options.maxRetryDelayMs;
    return out;
}

void applyProxyEvent(const Json& ev,
                     const std::shared_ptr<AssistantMessage>& partial,
                     std::map<int, ai::ToolCallArgumentsStream>& toolArguments,
                     ai::AssistantMessageEventStream& stream,
                     bool& sawTerminal) {
    const std::string type = ev.is_object() && ev.find("type") != ev.end() && ev.at("type").is_string()
                                 ? ev.at("type").get<std::string>()
                                 : "";
    const int contentIndex =
        ev.is_object() && ev.find("contentIndex") != ev.end() && ev.at("contentIndex").is_number()
            ? static_cast<int>(ev.at("contentIndex").get<double>())
            : -1;

    if (type == "start") {
        stream.push(AssistantMessageEvent::makeStart(partial));
    } else if (type == "text_start") {
        if (contentIndex >= 0) {
            if (static_cast<size_t>(contentIndex) >= partial->content.size()) {
                partial->content.resize(static_cast<size_t>(contentIndex) + 1);
            }
            partial->content[static_cast<size_t>(contentIndex)] = ContentBlock::makeText("");
        }
        stream.push(AssistantMessageEvent::makeTextStart(contentIndex, partial));
    } else if (type == "text_delta") {
        const std::string delta = ev.value("delta", std::string());
        if (contentIndex >= 0 && static_cast<size_t>(contentIndex) < partial->content.size() &&
            partial->content[static_cast<size_t>(contentIndex)].kind == ContentBlock::Kind::Text) {
            partial->content[static_cast<size_t>(contentIndex)].text += delta;
            stream.push(AssistantMessageEvent::makeTextDelta(contentIndex, delta, partial));
        } else {
            throw std::runtime_error("Received text_delta for non-text content");
        }
    } else if (type == "text_end") {
        if (contentIndex >= 0 && static_cast<size_t>(contentIndex) < partial->content.size() &&
            partial->content[static_cast<size_t>(contentIndex)].kind == ContentBlock::Kind::Text) {
            ContentBlock& block = partial->content[static_cast<size_t>(contentIndex)];
            if (ev.find("contentSignature") != ev.end() && ev.at("contentSignature").is_string()) {
                block.hasTextSignature = true;
                block.textSignature = ev.at("contentSignature").get<std::string>();
            }
            stream.push(AssistantMessageEvent::makeTextEnd(contentIndex, block.text, partial));
        } else {
            throw std::runtime_error("Received text_end for non-text content");
        }
    } else if (type == "thinking_start") {
        if (contentIndex >= 0) {
            if (static_cast<size_t>(contentIndex) >= partial->content.size()) {
                partial->content.resize(static_cast<size_t>(contentIndex) + 1);
            }
            partial->content[static_cast<size_t>(contentIndex)] = ContentBlock::makeThinking("");
        }
        stream.push(AssistantMessageEvent::makeThinkingStart(contentIndex, partial));
    } else if (type == "thinking_delta") {
        const std::string delta = ev.value("delta", std::string());
        if (contentIndex >= 0 && static_cast<size_t>(contentIndex) < partial->content.size() &&
            partial->content[static_cast<size_t>(contentIndex)].kind == ContentBlock::Kind::Thinking) {
            partial->content[static_cast<size_t>(contentIndex)].thinking += delta;
            stream.push(AssistantMessageEvent::makeThinkingDelta(contentIndex, delta, partial));
        } else {
            throw std::runtime_error("Received thinking_delta for non-thinking content");
        }
    } else if (type == "thinking_end") {
        if (contentIndex >= 0 && static_cast<size_t>(contentIndex) < partial->content.size() &&
            partial->content[static_cast<size_t>(contentIndex)].kind == ContentBlock::Kind::Thinking) {
            ContentBlock& block = partial->content[static_cast<size_t>(contentIndex)];
            if (ev.find("contentSignature") != ev.end() && ev.at("contentSignature").is_string()) {
                block.hasThinkingSignature = true;
                block.thinkingSignature = ev.at("contentSignature").get<std::string>();
            }
            stream.push(AssistantMessageEvent::makeThinkingEnd(contentIndex, block.thinking, partial));
        } else {
            throw std::runtime_error("Received thinking_end for non-thinking content");
        }
    } else if (type == "toolcall_start") {
        ToolCall call;
        call.id = ev.value("id", std::string());
        call.name = ev.value("toolName", std::string());
        call.arguments = Json::object();
        if (contentIndex >= 0) {
            if (static_cast<size_t>(contentIndex) >= partial->content.size()) {
                partial->content.resize(static_cast<size_t>(contentIndex) + 1);
            }
            partial->content[static_cast<size_t>(contentIndex)] = ContentBlock::makeToolCall(call);
            toolArguments[contentIndex] = ai::ToolCallArgumentsStream();
        }
        stream.push(AssistantMessageEvent::makeToolCallStart(contentIndex, partial));
    } else if (type == "toolcall_delta") {
        const std::string delta = ev.value("delta", std::string());
        std::map<int, ai::ToolCallArgumentsStream>::iterator it = toolArguments.find(contentIndex);
        if (contentIndex >= 0 && static_cast<size_t>(contentIndex) < partial->content.size() &&
            partial->content[static_cast<size_t>(contentIndex)].kind == ContentBlock::Kind::ToolCall &&
            it != toolArguments.end()) {
            Json args = it->second.append(delta);
            partial->content[static_cast<size_t>(contentIndex)].toolCall.arguments = args;
            stream.push(AssistantMessageEvent::makeToolCallDelta(contentIndex, delta, partial));
        } else {
            throw std::runtime_error("Received toolcall_delta for non-toolCall content");
        }
    } else if (type == "toolcall_end") {
        if (contentIndex >= 0 && static_cast<size_t>(contentIndex) < partial->content.size() &&
            partial->content[static_cast<size_t>(contentIndex)].kind == ContentBlock::Kind::ToolCall) {
            ToolCall merged =
                partial->content[static_cast<size_t>(contentIndex)].toolCall;
            Json callJson = ev.value("toolCall", Json::object());
            if (callJson.is_object()) {
                ToolCall incoming = ToolCall::fromJson(callJson);
                if (!incoming.id.empty()) merged.id = incoming.id;
                if (!incoming.name.empty()) merged.name = incoming.name;
                if (callJson.find("arguments") != callJson.end() && callJson.at("arguments").is_object()) {
                    merged.arguments = incoming.arguments;
                }
                if (incoming.hasThoughtSignature) {
                    merged.hasThoughtSignature = true;
                    merged.thoughtSignature = incoming.thoughtSignature;
                }
                if (incoming.hasNamespace) {
                    merged.hasNamespace = true;
                    merged.namespace_ = incoming.namespace_;
                }
                if (incoming.hasArgumentsError) {
                    merged.hasArgumentsError = true;
                    merged.argumentsError = incoming.argumentsError;
                }
            }
            partial->content[static_cast<size_t>(contentIndex)] = ContentBlock::makeToolCall(merged);
            toolArguments.erase(contentIndex);
            stream.push(AssistantMessageEvent::makeToolCallEnd(contentIndex, merged, partial));
        }
    } else if (type == "done") {
        const std::string reason = ev.value("reason", std::string("stop"));
        partial->stopReason = reason;
        if (ev.find("usage") != ev.end()) partial->usage = Usage::fromJson(ev.at("usage"));
        if (ev.find("providerThinkingLevel") != ev.end() &&
            ev.at("providerThinkingLevel").is_string()) {
            partial->hasProviderThinkingLevel = true;
            partial->providerThinkingLevel = ev.at("providerThinkingLevel").get<std::string>();
        }
        sawTerminal = true;
        stream.push(AssistantMessageEvent::makeDone(reason, partial));
    } else if (type == "error") {
        const std::string reason = ev.value("reason", std::string("error"));
        partial->stopReason = reason;
        if (ev.find("errorMessage") != ev.end() && ev.at("errorMessage").is_string()) {
            partial->hasErrorMessage = true;
            partial->errorMessage = ev.at("errorMessage").get<std::string>();
        }
        if (ev.find("usage") != ev.end()) partial->usage = Usage::fromJson(ev.at("usage"));
        if (ev.find("providerThinkingLevel") != ev.end() &&
            ev.at("providerThinkingLevel").is_string()) {
            partial->hasProviderThinkingLevel = true;
            partial->providerThinkingLevel = ev.at("providerThinkingLevel").get<std::string>();
        }
        sawTerminal = true;
        stream.push(AssistantMessageEvent::makeError(reason, partial));
    }
}

}  // namespace

ProxyStreamOptions::ProxyStreamOptions() {}

AssistantMessageEventStream streamProxy(const Model& model,
                                        const ai::TranscriptContext& context,
                                        const ProxyStreamOptions& options) {
    ai::AssistantMessageEventStream stream;
    std::shared_ptr<AssistantMessage> partial(new AssistantMessage());
    partial->stopReason = "pending";
    partial->api = model.api;
    partial->provider = model.provider;
    partial->model = model.id;
    partial->usage = Usage::empty();
    partial->timestamp = ai::nowMillis();

    std::thread worker([model, context, options, stream, partial]() mutable {
        try {
            Json body = Json::object();
            body["model"] = model.toJson();
            Json contextJson = Json::object();
            contextJson["messages"] = ai::messagesToJson(context.messages);
            body["context"] = contextJson;
            body["options"] = buildSerializableOptions(options);

            ai::HttpRequest request;
            request.method = "POST";
            std::string base = options.proxyUrl;
            if (!base.empty() && base[base.size() - 1] == '/') base.erase(base.size() - 1);
            request.url = base + "/api/stream";
            request.headers.push_back(std::make_pair("Authorization", "Bearer " + options.authToken));
            request.headers.push_back(std::make_pair("Content-Type", "application/json"));
            request.hasBody = true;
            request.body = body.dump();
            request.signal = options.signal;

            bool sawTerminal = false;
            std::string buffer;
            std::string errorBody;
            std::map<int, ai::ToolCallArgumentsStream> toolArguments;

            auto processLine = [&](const std::string& rawLine) {
                std::string line = rawLine;
                if (!line.empty() && line[line.size() - 1] == '\r') line.erase(line.size() - 1);
                if (line.compare(0, 6, "data: ") != 0) return;
                const std::string data = trimWhitespace(line.substr(6));
                if (data.empty()) return;
                Json proxyEvent = Json::parse(data, nullptr, false);
                if (proxyEvent.is_discarded()) return;
                applyProxyEvent(proxyEvent, partial, toolArguments, stream, sawTerminal);
            };

            long status = 0;
            ai::HttpResponse response;
            request.onResponse = [&status, &response](
                                     const std::vector<std::pair<std::string, std::string> >&) {
                status = response.status;
                return true;
            };
            std::string parseError;
            request.onData = [&](const char* data, size_t len) {
                if (status >= 200 && status < 300) {
                    buffer.append(data, len);
                    size_t start = 0;
                    try {
                        while (true) {
                            size_t newline = buffer.find('\n', start);
                            if (newline == std::string::npos) break;
                            processLine(buffer.substr(start, newline - start));
                            start = newline + 1;
                        }
                    } catch (const std::exception& e) {
                        parseError = e.what();
                        return false;
                    }
                    if (start > 0) buffer.erase(0, start);
                } else {
                    errorBody.append(data, len);
                }
                return true;
            };

            std::string httpError;
            const bool transportOk = ai::httpPerform(request, response, httpError);
            status = response.status;
            if (!parseError.empty()) throw std::runtime_error(parseError);
            if (!transportOk) {
                throw std::runtime_error(httpError);
            }
            if (status < 200 || status >= 300) {
                std::string message = "Proxy error: " + std::to_string(status);
                if (!response.statusText.empty()) message += " " + response.statusText;
                if (!errorBody.empty()) {
                    Json errorJson = Json::parse(errorBody, nullptr, false);
                    if (!errorJson.is_discarded() && errorJson.is_object() &&
                        errorJson.find("error") != errorJson.end() &&
                        errorJson.at("error").is_string()) {
                        message = "Proxy error: " + errorJson.at("error").get<std::string>();
                    }
                }
                throw std::runtime_error(message);
            }

            // The final event may not be newline-terminated; process what is left.
            if (!buffer.empty()) {
                processLine(buffer);
                buffer.clear();
            }

            if (!sawTerminal) {
                partial->stopReason = "error";
                partial->hasErrorMessage = true;
                partial->errorMessage =
                    "Connection closed by proxy server before the response completed";
                stream.push(AssistantMessageEvent::makeError("error", partial));
            }
            stream.end();
        } catch (const std::exception& e) {
            const bool aborted = options.signal && options.signal->aborted();
            const std::string reason = aborted ? "aborted" : "error";
            partial->stopReason = reason;
            partial->hasErrorMessage = true;
            partial->errorMessage = e.what();
            stream.push(AssistantMessageEvent::makeError(reason, partial));
            stream.end();
        } catch (...) {
            const bool aborted = options.signal && options.signal->aborted();
            const std::string reason = aborted ? "aborted" : "error";
            partial->stopReason = reason;
            partial->hasErrorMessage = true;
            partial->errorMessage = "Unknown error";
            stream.push(AssistantMessageEvent::makeError(reason, partial));
            stream.end();
        }
    });
    worker.detach();
    return stream;
}

}  // namespace agent
}  // namespace pi
