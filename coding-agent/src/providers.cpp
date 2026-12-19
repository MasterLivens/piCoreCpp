#include <pi/coding/providers.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <thread>

#include <pi/ai/http.hpp>
#include <pi/ai/streaming_json.hpp>
#include <pi/ai/transcript.hpp>
#include <pi/coding/models.hpp>
#include <pi/coding/util.hpp>

namespace pi {
namespace coding {

using namespace pi::agent;
using namespace pi::ai;

namespace {

std::string trimWhitespace(const std::string& value) { return trimText(value); }

void addIdentityHeaders(std::vector<std::pair<std::string, std::string> >& headers, const Model& model,
                        const StreamOptions& options) {
    if (options.hasIdentity) {
        headers.push_back(std::make_pair("User-Agent", formatUserAgent(options.identity)));
        std::vector<std::string> attr =
            getAttributionHeaderLines(model.provider, model.baseUrl, options.identity);
        for (size_t i = 0; i < attr.size(); ++i) {
            size_t colon = attr[i].find(':');
            if (colon == std::string::npos) continue;
            headers.push_back(std::make_pair(trimWhitespace(attr[i].substr(0, colon)),
                                             trimWhitespace(attr[i].substr(colon + 1))));
        }
    }
    if (options.hasHeaders && options.headers.is_object()) {
        for (Json::const_iterator it = options.headers.begin(); it != options.headers.end(); ++it) {
            if (it.value().is_string()) {
                headers.push_back(std::make_pair(it.key(), it.value().get<std::string>()));
            }
        }
    }
}

std::string resolveRequestKey(const Model& model, const StreamOptions& options) {
    if (options.hasApiKey && !options.apiKey.empty()) return options.apiKey;
    return resolveApiKey(model.provider);
}

std::shared_ptr<AssistantMessage> newPartialMessage(const Model& model) {
    std::shared_ptr<AssistantMessage> partial(new AssistantMessage());
    partial->stopReason = "pending";
    partial->api = model.api;
    partial->provider = model.provider;
    partial->model = model.id;
    partial->usage = Usage::empty();
    partial->timestamp = nowMillis();
    return partial;
}

void finishError(AssistantMessageEventStream& stream, const Model& model,
                 const std::shared_ptr<AssistantMessage>& partial, const std::string& message,
                 bool aborted) {
    const std::string reason = aborted ? "aborted" : "error";
    partial->stopReason = reason;
    partial->hasErrorMessage = true;
    partial->errorMessage = message;
    stream.push(AssistantMessageEvent::makeError(reason, partial));
    stream.end();
}

void computeUsageCost(Usage& usage, const Model& model) { applyModelCost(usage, model); }

std::string normalizeBaseUrl(const std::string& baseUrl) {
    std::string base = baseUrl;
    while (!base.empty() && base[base.size() - 1] == '/') base.erase(base.size() - 1);
    return base;
}

Json userContentForOpenAI(const Json& content) {
    if (content.is_string()) return content;
    Json parts = Json::array();
    if (content.is_array()) {
        for (size_t i = 0; i < content.size(); ++i) {
            const Json& block = content[i];
            if (!block.is_object()) continue;
            const std::string type = block.value("type", std::string());
            if (type == "text") {
                Json part = Json::object();
                part["type"] = "text";
                part["text"] = block.value("text", std::string());
                parts.push_back(part);
            } else if (type == "image") {
                Json part = Json::object();
                part["type"] = "image_url";
                Json imageUrl = Json::object();
                imageUrl["url"] = "data:" + block.value("mimeType", std::string("image/png")) +
                                  ";base64," + block.value("data", std::string());
                part["image_url"] = imageUrl;
                parts.push_back(part);
            }
        }
    }
    return parts;
}

Json userContentForAnthropic(const Json& content) {
    Json parts = Json::array();
    if (content.is_string()) {
        Json block = Json::object();
        block["type"] = "text";
        block["text"] = content.get<std::string>();
        parts.push_back(block);
        return parts;
    }
    if (content.is_array()) {
        for (size_t i = 0; i < content.size(); ++i) {
            const Json& block = content[i];
            if (!block.is_object()) continue;
            const std::string type = block.value("type", std::string());
            if (type == "text") {
                Json part = Json::object();
                part["type"] = "text";
                part["text"] = block.value("text", std::string());
                parts.push_back(part);
            } else if (type == "image") {
                Json part = Json::object();
                part["type"] = "image";
                Json source = Json::object();
                source["type"] = "base64";
                source["media_type"] = block.value("mimeType", std::string("image/png"));
                source["data"] = block.value("data", std::string());
                part["source"] = source;
                parts.push_back(part);
            }
        }
    }
    return parts;
}

std::string joinTextBlocks(const Json& content) {
    if (content.is_string()) return content.get<std::string>();
    std::string out;
    if (content.is_array()) {
        for (size_t i = 0; i < content.size(); ++i) {
            const Json& block = content[i];
            if (block.is_object() && block.value("type", std::string()) == "text") {
                if (!out.empty()) out += "\n";
                out += block.value("text", std::string());
            }
        }
    }
    return out;
}

std::vector<ToolDef> currentTools(const TranscriptContext& context) {
    return getCurrentTools(context.messages);
}

Json buildOpenAIMessages(const TranscriptContext& context) {
    Json messages = Json::array();
    std::shared_ptr<SystemMessage> sys = getCurrentSystemMessage(context.messages);
    if (sys) {
        const std::string text = getSystemMessageText(*sys);
        if (!text.empty()) {
            Json m = Json::object();
            m["role"] = "system";
            m["content"] = text;
            messages.push_back(m);
        }
    }
    for (size_t i = 0; i < context.messages.size(); ++i) {
        const MessagePtr& message = context.messages[i];
        if (!message) continue;
        const std::string role = message->role();
        if (role == "system") continue;
        const Json j = message->toJson();
        if (role == "user") {
            Json m = Json::object();
            m["role"] = "user";
            const Json content = j.value("content", Json(""));
            m["content"] = content.is_string() ? content : userContentForOpenAI(content);
            messages.push_back(m);
        } else if (role == "assistant") {
            Json m = Json::object();
            m["role"] = "assistant";
            std::string text;
            std::string reasoning;
            Json toolCalls = Json::array();
            if (j.find("content") != j.end() && j.at("content").is_array()) {
                for (size_t b = 0; b < j.at("content").size(); ++b) {
                    const Json& block = j.at("content")[b];
                    if (!block.is_object()) continue;
                    const std::string type = block.value("type", std::string());
                    if (type == "text") {
                        if (!text.empty()) text += "\n";
                        text += block.value("text", std::string());
                    } else if (type == "thinking") {
                        reasoning += block.value("thinking", std::string());
                    } else if (type == "toolCall") {
                        Json tc = Json::object();
                        tc["id"] = block.value("id", std::string());
                        tc["type"] = "function";
                        Json fn = Json::object();
                        fn["name"] = block.value("name", std::string());
                        Json args = block.find("arguments") != block.end() ? block.at("arguments") : Json::object();
                        fn["arguments"] = args.is_string() ? args.get<std::string>() : args.dump();
                        tc["function"] = fn;
                        toolCalls.push_back(tc);
                    }
                }
            }
            if (!text.empty()) m["content"] = text;
            else if (toolCalls.empty()) m["content"] = "";
            if (!reasoning.empty()) m["reasoning_content"] = reasoning;
            if (!toolCalls.empty()) m["tool_calls"] = toolCalls;
            messages.push_back(m);
        } else if (role == "toolResult") {
            Json m = Json::object();
            m["role"] = "tool";
            m["tool_call_id"] = j.value("toolCallId", std::string());
            const Json content = j.value("content", Json(""));
            std::string text = joinTextBlocks(content);
            m["content"] = text.empty() ? "(no output)" : text;
            messages.push_back(m);
        }
    }
    return messages;
}

Json buildAnthropicMessages(const TranscriptContext& context) {
    Json messages = Json::array();
    // Consecutive same-role messages are merged; Anthropic expects alternating roles.
    std::string lastRole;
    Json* lastMessage = NULL;
    for (size_t i = 0; i < context.messages.size(); ++i) {
        const MessagePtr& message = context.messages[i];
        if (!message) continue;
        const std::string role = message->role();
        if (role == "system") continue;
        const Json j = message->toJson();
        std::string outRole;
        Json content = Json::array();
        if (role == "user") {
            outRole = "user";
            content = userContentForAnthropic(j.value("content", Json("")));
        } else if (role == "assistant") {
            outRole = "assistant";
            if (j.find("content") != j.end() && j.at("content").is_array()) {
                for (size_t b = 0; b < j.at("content").size(); ++b) {
                    const Json& block = j.at("content")[b];
                    if (!block.is_object()) continue;
                    const std::string type = block.value("type", std::string());
                    if (type == "text") {
                        Json part = Json::object();
                        part["type"] = "text";
                        part["text"] = block.value("text", std::string());
                        content.push_back(part);
                    } else if (type == "thinking") {
                        if (block.find("thinkingSignature") != block.end() &&
                            block.at("thinkingSignature").is_string() &&
                            !block.at("thinkingSignature").get<std::string>().empty()) {
                            Json part = Json::object();
                            part["type"] = "thinking";
                            part["thinking"] = block.value("thinking", std::string());
                            part["signature"] = block.at("thinkingSignature").get<std::string>();
                            content.push_back(part);
                        }
                    } else if (type == "toolCall") {
                        Json part = Json::object();
                        part["type"] = "tool_use";
                        part["id"] = block.value("id", std::string());
                        part["name"] = block.value("name", std::string());
                        part["input"] = block.find("arguments") != block.end() ? block.at("arguments") : Json::object();
                        content.push_back(part);
                    }
                }
            }
        } else if (role == "toolResult") {
            outRole = "user";
            Json part = Json::object();
            part["type"] = "tool_result";
            part["tool_use_id"] = j.value("toolCallId", std::string());
            const Json toolContent = j.value("content", Json(""));
            Json blocks = Json::array();
            if (toolContent.is_array()) {
                for (size_t b = 0; b < toolContent.size(); ++b) {
                    if (toolContent[b].is_object() &&
                        toolContent[b].value("type", std::string()) == "text") {
                        Json tb = Json::object();
                        tb["type"] = "text";
                        tb["text"] = toolContent[b].value("text", std::string());
                        blocks.push_back(tb);
                    }
                }
            } else if (toolContent.is_string()) {
                Json tb = Json::object();
                tb["type"] = "text";
                tb["text"] = toolContent.get<std::string>();
                blocks.push_back(tb);
            }
            part["content"] = blocks;
            if (j.value("isError", false)) part["is_error"] = true;
            content.push_back(part);
        } else {
            continue;
        }
        if (lastMessage != NULL && lastRole == outRole) {
            for (size_t c = 0; c < content.size(); ++c) (*lastMessage)["content"].push_back(content[c]);
        } else {
            Json m = Json::object();
            m["role"] = outRole;
            m["content"] = content;
            messages.push_back(m);
            lastRole = outRole;
            lastMessage = &messages[messages.size() - 1];
        }
    }
    return messages;
}

// ---------------------------------------------------------------------------
// OpenAI Chat Completions adapter
// ---------------------------------------------------------------------------

AssistantMessageEventStream streamOpenAI(const Model& model, const TranscriptContext& context,
                                         const StreamOptions& options) {
    AssistantMessageEventStream stream;
    std::shared_ptr<AssistantMessage> partial = newPartialMessage(model);
    const std::string apiKey = resolveRequestKey(model, options);
    const std::string baseUrl = normalizeBaseUrl(model.baseUrl);

    std::thread worker([model, context, options, stream, partial, apiKey, baseUrl]() mutable {
        try {
            Json body = Json::object();
            body["model"] = model.id;
            body["messages"] = buildOpenAIMessages(context);
            body["stream"] = true;
            Json streamOptions = Json::object();
            streamOptions["include_usage"] = true;
            body["stream_options"] = streamOptions;
            std::vector<ToolDef> tools = currentTools(context);
            if (!tools.empty()) {
                Json toolDefs = Json::array();
                for (size_t i = 0; i < tools.size(); ++i) {
                    Json t = Json::object();
                    t["type"] = "function";
                    Json fn = Json::object();
                    fn["name"] = tools[i].name;
                    fn["description"] = tools[i].description;
                    fn["parameters"] = tools[i].parameters;
                    t["function"] = fn;
                    toolDefs.push_back(t);
                }
                body["tools"] = toolDefs;
            }
            if (options.hasTemperature) body["temperature"] = options.temperature;
            const bool reasoningEnabled = options.hasReasoning && model.reasoning &&
                                         !options.reasoning.empty() && options.reasoning != "off";
            const int maxTokens = options.hasMaxTokens ? options.maxTokens : model.maxTokens;
            if (maxTokens > 0) body["max_tokens"] = maxTokens;
            if (model.reasoning && (model.provider == "deepseek" ||
                                    model.baseUrl.find("deepseek.com") != std::string::npos)) {
                Json thinking = Json::object();
                thinking["type"] = reasoningEnabled ? "enabled" : "disabled";
                body["thinking"] = thinking;
                if (reasoningEnabled) body["reasoning_effort"] = options.reasoning;
            } else if (reasoningEnabled) {
                body["reasoning_effort"] = options.reasoning;
            }
            if (options.hasMetadata) body["metadata"] = options.metadata;

            if (options.onPayload) {
                Json replacement = options.onPayload(body, model);
                if (!replacement.is_null()) body = replacement;
            }

            HttpRequest request;
            request.method = "POST";
            request.url = baseUrl + "/chat/completions";
            request.headers.push_back(std::make_pair("Content-Type", "application/json"));
            request.headers.push_back(std::make_pair("Accept", "text/event-stream"));
            if (!apiKey.empty()) request.headers.push_back(std::make_pair("Authorization", "Bearer " + apiKey));
            addIdentityHeaders(request.headers, model, options);
            request.hasBody = true;
            request.body = body.dump();
            request.signal = options.signal;

            std::string errorBody;
            std::string parseError;
            std::string buffer;
            bool started = false;
            bool finalized = false;
            long status = 0;
            std::string statusText;
            HttpResponse response;

            int activeText = -1;
            int activeThinking = -1;
            std::map<int, int> toolIndexToContent;
            std::map<int, ToolCallArgumentsStream> toolArgs;
            std::map<int, ToolCall> toolCalls;
            std::vector<int> toolOrder;
            std::string finishReason;

            auto closeText = [&]() {
                if (activeText < 0) return;
                if (static_cast<size_t>(activeText) < partial->content.size()) {
                    stream.push(AssistantMessageEvent::makeTextEnd(
                        activeText, partial->content[static_cast<size_t>(activeText)].text, partial));
                }
                activeText = -1;
            };
            auto closeThinking = [&]() {
                if (activeThinking < 0) return;
                if (static_cast<size_t>(activeThinking) < partial->content.size()) {
                    stream.push(AssistantMessageEvent::makeThinkingEnd(
                        activeThinking, partial->content[static_cast<size_t>(activeThinking)].thinking,
                        partial));
                }
                activeThinking = -1;
            };
            auto ensureText = [&]() {
                if (activeText >= 0) return;
                closeThinking();
                partial->content.push_back(ContentBlock::makeText(""));
                activeText = static_cast<int>(partial->content.size()) - 1;
                stream.push(AssistantMessageEvent::makeTextStart(activeText, partial));
            };
            auto ensureThinking = [&]() {
                if (activeThinking >= 0) return;
                closeText();
                partial->content.push_back(ContentBlock::makeThinking(""));
                activeThinking = static_cast<int>(partial->content.size()) - 1;
                stream.push(AssistantMessageEvent::makeThinkingStart(activeThinking, partial));
            };

            auto finalize = [&]() {
                if (finalized) return;
                finalized = true;
                closeText();
                closeThinking();
                for (size_t i = 0; i < toolOrder.size(); ++i) {
                    const int toolIndex = toolOrder[i];
                    std::map<int, ToolCall>::iterator callIt = toolCalls.find(toolIndex);
                    if (callIt == toolCalls.end()) continue;
                    ToolCall finished = callIt->second;
                    std::map<int, ToolCallArgumentsStream>::iterator argsIt = toolArgs.find(toolIndex);
                    if (argsIt != toolArgs.end()) argsIt->second.finish(finished);
                    const int contentIndex = toolIndexToContent[toolIndex];
                    if (contentIndex >= 0 &&
                        static_cast<size_t>(contentIndex) < partial->content.size()) {
                        partial->content[static_cast<size_t>(contentIndex)] =
                            ContentBlock::makeToolCall(finished);
                    }
                    stream.push(AssistantMessageEvent::makeToolCallEnd(contentIndex, finished, partial));
                }
                std::string stop = "stop";
                if (finishReason == "tool_calls" || finishReason == "function_call") stop = "toolUse";
                else if (finishReason == "length") stop = "length";
                else if (finishReason == "content_filter") stop = "stop";
                partial->stopReason = stop;
                computeUsageCost(partial->usage, model);
                stream.push(AssistantMessageEvent::makeDone(stop, partial));
                stream.end();
            };

            auto processLine = [&](const std::string& rawLine) {
                std::string line = rawLine;
                if (!line.empty() && line[line.size() - 1] == '\r') line.erase(line.size() - 1);
                if (line.compare(0, 6, "data: ") != 0) return;
                const std::string data = trimWhitespace(line.substr(6));
                if (data.empty()) return;
                if (data == "[DONE]") {
                    finalize();
                    return;
                }
                Json chunk = Json::parse(data, nullptr, false);
                if (chunk.is_discarded() || !chunk.is_object()) return;
                if (chunk.find("error") != chunk.end() && chunk.at("error").is_object()) {
                    const Json& err = chunk.at("error");
                    throw std::runtime_error(err.value("message", std::string("Provider error")));
                }
                if (chunk.find("usage") != chunk.end() && chunk.at("usage").is_object()) {
                    const Json& u = chunk.at("usage");
                    Usage usage;
                    usage.input = u.value("prompt_tokens", 0.0);
                    usage.output = u.value("completion_tokens", 0.0);
                    usage.totalTokens = u.value("total_tokens", usage.input + usage.output);
                    if (u.find("prompt_tokens_details") != u.end() &&
                        u.at("prompt_tokens_details").is_object()) {
                        const Json& details = u.at("prompt_tokens_details");
                        usage.cacheRead = details.value("cached_tokens", 0.0);
                    }
                    if (u.find("completion_tokens_details") != u.end() &&
                        u.at("completion_tokens_details").is_object()) {
                        const Json& details = u.at("completion_tokens_details");
                        if (details.find("reasoning_tokens") != details.end() &&
                            details.at("reasoning_tokens").is_number()) {
                            usage.hasReasoning = true;
                            usage.reasoning = details.at("reasoning_tokens").get<double>();
                        }
                    }
                    partial->usage = usage;
                }
                if (chunk.find("choices") == chunk.end() || !chunk.at("choices").is_array() ||
                    chunk.at("choices").empty()) {
                    return;
                }
                const Json& choice = chunk.at("choices")[0];
                if (choice.find("finish_reason") != choice.end() &&
                    choice.at("finish_reason").is_string()) {
                    finishReason = choice.at("finish_reason").get<std::string>();
                }
                if (choice.find("delta") != choice.end() && choice.at("delta").is_object()) {
                    const Json& delta = choice.at("delta");
                    if (delta.find("content") != delta.end() && delta.at("content").is_string()) {
                        const std::string text = delta.at("content").get<std::string>();
                        if (!text.empty()) {
                            ensureText();
                            partial->content[static_cast<size_t>(activeText)].text += text;
                            stream.push(AssistantMessageEvent::makeTextDelta(activeText, text, partial));
                        }
                    }
                    std::string reasoning;
                    if (delta.find("reasoning_content") != delta.end() &&
                        delta.at("reasoning_content").is_string()) {
                        reasoning = delta.at("reasoning_content").get<std::string>();
                    } else if (delta.find("reasoning") != delta.end() &&
                               delta.at("reasoning").is_string()) {
                        reasoning = delta.at("reasoning").get<std::string>();
                    }
                    if (!reasoning.empty()) {
                        ensureThinking();
                        partial->content[static_cast<size_t>(activeThinking)].thinking += reasoning;
                        stream.push(
                            AssistantMessageEvent::makeThinkingDelta(activeThinking, reasoning, partial));
                    }
                    if (delta.find("tool_calls") != delta.end() &&
                        delta.at("tool_calls").is_array()) {
                        const Json& calls = delta.at("tool_calls");
                        for (size_t c = 0; c < calls.size(); ++c) {
                            const Json& tc = calls[c];
                            if (!tc.is_object()) continue;
                            const int index = tc.find("index") != tc.end() && tc.at("index").is_number()
                                                  ? static_cast<int>(tc.at("index").get<double>())
                                                  : static_cast<int>(c);
                            std::map<int, int>::iterator mapIt = toolIndexToContent.find(index);
                            if (mapIt == toolIndexToContent.end()) {
                                closeText();
                                closeThinking();
                                ToolCall call;
                                call.id = tc.value("id", std::string());
                                call.arguments = Json::object();
                                if (tc.find("function") != tc.end() && tc.at("function").is_object()) {
                                    call.name = tc.at("function").value("name", std::string());
                                }
                                const int contentIndex = static_cast<int>(partial->content.size());
                                partial->content.push_back(ContentBlock::makeToolCall(call));
                                toolIndexToContent[index] = contentIndex;
                                toolArgs[index] = ToolCallArgumentsStream();
                                toolCalls[index] = call;
                                toolOrder.push_back(index);
                                stream.push(
                                    AssistantMessageEvent::makeToolCallStart(contentIndex, partial));
                                mapIt = toolIndexToContent.find(index);
                            }
                            ToolCall& state = toolCalls[index];
                            if (tc.find("id") != tc.end() && tc.at("id").is_string() &&
                                !tc.at("id").get<std::string>().empty()) {
                                state.id = tc.at("id").get<std::string>();
                            }
                            if (tc.find("function") != tc.end() && tc.at("function").is_object()) {
                                const Json& fn = tc.at("function");
                                if (fn.find("name") != fn.end() && fn.at("name").is_string() &&
                                    !fn.at("name").get<std::string>().empty()) {
                                    state.name = fn.at("name").get<std::string>();
                                }
                                if (fn.find("arguments") != fn.end() &&
                                    fn.at("arguments").is_string()) {
                                    const std::string deltaArgs = fn.at("arguments").get<std::string>();
                                    if (!deltaArgs.empty()) {
                                        Json args = toolArgs[index].append(deltaArgs);
                                        state.arguments = args;
                                        ContentBlock& block =
                                            partial->content[static_cast<size_t>(mapIt->second)];
                                        block.toolCall = state;
                                        stream.push(AssistantMessageEvent::makeToolCallDelta(
                                            mapIt->second, deltaArgs, partial));
                                    }
                                }
                            }
                            // Keep id/name visible on the partial block.
                            ContentBlock& block = partial->content[static_cast<size_t>(mapIt->second)];
                            block.toolCall.id = state.id;
                            block.toolCall.name = state.name;
                        }
                    }
                }
            };

            request.onResponse = [&](const std::vector<std::pair<std::string, std::string> >&) {
                status = response.status;
                statusText = response.statusText;
                if (status >= 200 && status < 300) {
                    started = true;
                    stream.push(AssistantMessageEvent::makeStart(partial));
                }
                return true;
            };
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
            const bool transportOk = httpPerform(request, response, httpError);
            status = response.status;
            statusText = response.statusText;
            if (!parseError.empty()) throw std::runtime_error(parseError);
            if (!transportOk) throw std::runtime_error(httpError);
            if (status < 200 || status >= 300) {
                std::string message = "HTTP " + std::to_string(status);
                if (!statusText.empty()) message += " " + statusText;
                if (!errorBody.empty()) {
                    Json errJson = Json::parse(errorBody, nullptr, false);
                    if (!errJson.is_discarded() && errJson.is_object()) {
                        if (errJson.find("error") != errJson.end()) {
                            if (errJson.at("error").is_object() &&
                                errJson.at("error").find("message") != errJson.at("error").end()) {
                                message = errJson.at("error").at("message").get<std::string>();
                            } else if (errJson.at("error").is_string()) {
                                message = errJson.at("error").get<std::string>();
                            }
                        } else if (errJson.find("message") != errJson.end() &&
                                   errJson.at("message").is_string()) {
                            message = errJson.at("message").get<std::string>();
                        }
                    }
                }
                throw std::runtime_error(message);
            }
            if (!buffer.empty()) {
                try {
                    processLine(buffer);
                } catch (const std::exception& e) {
                    throw std::runtime_error(e.what());
                }
                buffer.clear();
            }
            if (!finalized) {
                finalize();
            }
            if (!started) {
                // Stream completed without headers being reported: still emit a valid start.
                // (Normally onResponse always runs.)
            }
        } catch (const std::exception& e) {
            finishError(stream, model, partial, e.what(), options.signal && options.signal->aborted());
        } catch (...) {
            finishError(stream, model, partial, "Unknown error",
                        options.signal && options.signal->aborted());
        }
    });
    worker.detach();
    return stream;
}

// ---------------------------------------------------------------------------
// Anthropic Messages adapter
// ---------------------------------------------------------------------------

AssistantMessageEventStream streamAnthropic(const Model& model, const TranscriptContext& context,
                                             const StreamOptions& options) {
    AssistantMessageEventStream stream;
    std::shared_ptr<AssistantMessage> partial = newPartialMessage(model);
    const std::string apiKey = resolveRequestKey(model, options);
    const std::string baseUrl = normalizeBaseUrl(model.baseUrl);

    std::thread worker([model, context, options, stream, partial, apiKey, baseUrl]() mutable {
        try {
            Json body = Json::object();
            body["model"] = model.id;
            int maxTokens = options.hasMaxTokens ? options.maxTokens
                                                 : (model.maxTokens > 0 ? model.maxTokens : 4096);
            body["max_tokens"] = maxTokens;
            body["stream"] = true;
            std::shared_ptr<SystemMessage> sys = getCurrentSystemMessage(context.messages);
            if (sys) {
                const std::string systemText = getSystemMessageText(*sys);
                if (!systemText.empty()) body["system"] = systemText;
            }
            body["messages"] = buildAnthropicMessages(context);
            std::vector<ToolDef> tools = currentTools(context);
            if (!tools.empty()) {
                Json toolDefs = Json::array();
                for (size_t i = 0; i < tools.size(); ++i) {
                    Json t = Json::object();
                    t["name"] = tools[i].name;
                    t["description"] = tools[i].description;
                    t["input_schema"] = tools[i].parameters;
                    toolDefs.push_back(t);
                }
                body["tools"] = toolDefs;
            }
            if (options.hasTemperature) body["temperature"] = options.temperature;
            if (options.hasMetadata) body["metadata"] = options.metadata;
            if (options.hasReasoning && model.reasoning && !options.reasoning.empty() &&
                options.reasoning != "off") {
                body["thinking"] = Json::object();
                static const std::map<std::string, int> budgets = {
                    {"minimal", 1024}, {"low", 2048}, {"medium", 8192}, {"high", 16384}};
                int budget = budgets.count(options.reasoning) ? budgets.at(options.reasoning) : 4096;
                body["thinking"]["type"] = "enabled";
                body["thinking"]["budget_tokens"] = budget;
            }
            if (options.onPayload) {
                Json replacement = options.onPayload(body, model);
                if (!replacement.is_null()) body = replacement;
            }

            HttpRequest request;
            request.method = "POST";
            request.url = baseUrl;
            if (baseUrl.size() >= 3 && baseUrl.compare(baseUrl.size() - 3, 3, "/v1") == 0) {
                request.url += "/messages";
            } else {
                request.url += "/v1/messages";
            }
            request.headers.push_back(std::make_pair("Content-Type", "application/json"));
            request.headers.push_back(std::make_pair("Accept", "text/event-stream"));
            request.headers.push_back(std::make_pair("anthropic-version", "2023-06-01"));
            if (!apiKey.empty()) request.headers.push_back(std::make_pair("x-api-key", apiKey));
            addIdentityHeaders(request.headers, model, options);
            request.hasBody = true;
            request.body = body.dump();
            request.signal = options.signal;

            std::string errorBody;
            std::string parseError;
            std::string buffer;
            bool finalized = false;
            long status = 0;
            std::string statusText;
            HttpResponse response;
            std::string stopReasonRaw;
            Usage usage;
            std::map<int, ToolCallArgumentsStream> toolArgs;
            std::map<int, ToolCall> toolCalls;
            std::map<int, std::string> toolBlockTypes;
            int activeIndex = -1;

            auto mapStopReason = [](const std::string& reason) -> std::string {
                if (reason == "end_turn" || reason == "stop_sequence") return "stop";
                if (reason == "tool_use") return "toolUse";
                if (reason == "max_tokens") return "length";
                if (reason == "refusal") return "stop";
                return reason.empty() ? "stop" : reason;
            };

            auto finalize = [&]() {
                if (finalized) return;
                finalized = true;
                partial->usage = usage;
                computeUsageCost(partial->usage, model);
                const std::string stop = mapStopReason(stopReasonRaw);
                partial->stopReason = stop;
                stream.push(AssistantMessageEvent::makeDone(stop, partial));
                stream.end();
            };

            auto processEvent = [&](const Json& ev) {
                const std::string type = ev.value("type", std::string());
                if (type == "message_start") {
                    if (ev.find("message") != ev.end() && ev.at("message").is_object()) {
                        const Json& msg = ev.at("message");
                        if (msg.find("usage") != msg.end() && msg.at("usage").is_object()) {
                            const Json& u = msg.at("usage");
                            usage.input = u.value("input_tokens", 0.0);
                            usage.output = u.value("output_tokens", 0.0);
                            usage.cacheRead = u.value("cache_read_input_tokens", 0.0);
                            usage.cacheWrite = u.value("cache_creation_input_tokens", 0.0);
                            usage.totalTokens = usage.input + usage.output + usage.cacheRead + usage.cacheWrite;
                            partial->usage = usage;
                        }
                        if (msg.find("id") != msg.end() && msg.at("id").is_string()) {
                            partial->hasResponseId = true;
                            partial->responseId = msg.at("id").get<std::string>();
                        }
                    }
                } else if (type == "content_block_start") {
                    const int index = static_cast<int>(ev.value("index", 0));
                    const Json& block = ev.at("content_block");
                    const std::string blockType = block.value("type", std::string());
                    while (static_cast<int>(partial->content.size()) <= index) {
                        partial->content.push_back(ContentBlock::makeText(""));
                    }
                    activeIndex = index;
                    if (blockType == "text") {
                        partial->content[static_cast<size_t>(index)] = ContentBlock::makeText("");
                        stream.push(AssistantMessageEvent::makeTextStart(index, partial));
                    } else if (blockType == "thinking") {
                        partial->content[static_cast<size_t>(index)] =
                            ContentBlock::makeThinking(block.value("thinking", std::string()));
                        stream.push(AssistantMessageEvent::makeThinkingStart(index, partial));
                    } else if (blockType == "tool_use") {
                        ToolCall call;
                        call.id = block.value("id", std::string());
                        call.name = block.value("name", std::string());
                        call.arguments = Json::object();
                        partial->content[static_cast<size_t>(index)] = ContentBlock::makeToolCall(call);
                        toolArgs[index] = ToolCallArgumentsStream();
                        toolCalls[index] = call;
                        toolBlockTypes[index] = blockType;
                        stream.push(AssistantMessageEvent::makeToolCallStart(index, partial));
                    }
                } else if (type == "content_block_delta") {
                    const int index = static_cast<int>(ev.value("index", -1));
                    const Json& delta = ev.at("delta");
                    const std::string deltaType = delta.value("type", std::string());
                    if (index < 0 || static_cast<size_t>(index) >= partial->content.size()) return;
                    ContentBlock& block = partial->content[static_cast<size_t>(index)];
                    if (deltaType == "text_delta") {
                        const std::string text = delta.value("text", std::string());
                        block.text += text;
                        stream.push(AssistantMessageEvent::makeTextDelta(index, text, partial));
                    } else if (deltaType == "thinking_delta") {
                        const std::string text = delta.value("thinking", std::string());
                        block.thinking += text;
                        stream.push(AssistantMessageEvent::makeThinkingDelta(index, text, partial));
                    } else if (deltaType == "signature_delta") {
                        block.hasThinkingSignature = true;
                        block.thinkingSignature += delta.value("signature", std::string());
                    } else if (deltaType == "input_json_delta") {
                        const std::string partialJson = delta.value("partial_json", std::string());
                        if (!partialJson.empty() && toolArgs.count(index)) {
                            Json args = toolArgs[index].append(partialJson);
                            block.toolCall.arguments = args;
                            stream.push(
                                AssistantMessageEvent::makeToolCallDelta(index, partialJson, partial));
                        }
                    }
                } else if (type == "content_block_stop") {
                    const int index = static_cast<int>(ev.value("index", -1));
                    if (index < 0 || static_cast<size_t>(index) >= partial->content.size()) return;
                    ContentBlock& block = partial->content[static_cast<size_t>(index)];
                    if (block.kind == ContentBlock::Kind::Text) {
                        stream.push(AssistantMessageEvent::makeTextEnd(index, block.text, partial));
                    } else if (block.kind == ContentBlock::Kind::Thinking) {
                        stream.push(
                            AssistantMessageEvent::makeThinkingEnd(index, block.thinking, partial));
                    } else if (block.kind == ContentBlock::Kind::ToolCall && toolArgs.count(index)) {
                        ToolCall finished = toolCalls[index];
                        toolArgs[index].finish(finished);
                        finished.id = block.toolCall.id;
                        finished.name = block.toolCall.name;
                        block = ContentBlock::makeToolCall(finished);
                        stream.push(AssistantMessageEvent::makeToolCallEnd(index, finished, partial));
                    }
                    if (index == activeIndex) activeIndex = -1;
                } else if (type == "message_delta") {
                    if (ev.find("delta") != ev.end() && ev.at("delta").is_object() &&
                        ev.at("delta").find("stop_reason") != ev.at("delta").end() &&
                        ev.at("delta").at("stop_reason").is_string()) {
                        stopReasonRaw = ev.at("delta").at("stop_reason").get<std::string>();
                    }
                    if (ev.find("usage") != ev.end() && ev.at("usage").is_object()) {
                        const Json& u = ev.at("usage");
                        if (u.find("output_tokens") != u.end() && u.at("output_tokens").is_number()) {
                            usage.output = u.at("output_tokens").get<double>();
                        }
                        if (u.find("input_tokens") != u.end() && u.at("input_tokens").is_number()) {
                            usage.input = u.at("input_tokens").get<double>();
                        }
                        if (u.find("cache_read_input_tokens") != u.end()) {
                            usage.cacheRead = u.at("cache_read_input_tokens").get<double>();
                        }
                        if (u.find("cache_creation_input_tokens") != u.end()) {
                            usage.cacheWrite = u.at("cache_creation_input_tokens").get<double>();
                        }
                        usage.totalTokens = usage.input + usage.output + usage.cacheRead + usage.cacheWrite;
                        partial->usage = usage;
                    }
                } else if (type == "message_stop") {
                    finalize();
                } else if (type == "error") {
                    std::string message = "Provider error";
                    if (ev.find("error") != ev.end() && ev.at("error").is_object()) {
                        if (ev.at("error").find("message") != ev.at("error").end() &&
                            ev.at("error").at("message").is_string()) {
                            message = ev.at("error").at("message").get<std::string>();
                        }
                    }
                    throw std::runtime_error(message);
                }
            };

            auto processLine = [&](const std::string& rawLine) {
                std::string line = rawLine;
                if (!line.empty() && line[line.size() - 1] == '\r') line.erase(line.size() - 1);
                if (line.compare(0, 6, "data: ") != 0) return;
                const std::string data = trimWhitespace(line.substr(6));
                if (data.empty()) return;
                Json ev = Json::parse(data, nullptr, false);
                if (ev.is_discarded() || !ev.is_object()) return;
                processEvent(ev);
            };

            request.onResponse = [&](const std::vector<std::pair<std::string, std::string> >&) {
                status = response.status;
                statusText = response.statusText;
                if (status >= 200 && status < 300) {
                    stream.push(AssistantMessageEvent::makeStart(partial));
                }
                return true;
            };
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
            const bool transportOk = httpPerform(request, response, httpError);
            status = response.status;
            statusText = response.statusText;
            if (!parseError.empty()) throw std::runtime_error(parseError);
            if (!transportOk) throw std::runtime_error(httpError);
            if (status < 200 || status >= 300) {
                std::string message = "HTTP " + std::to_string(status);
                if (!statusText.empty()) message += " " + statusText;
                if (!errorBody.empty()) {
                    Json errJson = Json::parse(errorBody, nullptr, false);
                    if (!errJson.is_discarded() && errJson.is_object()) {
                        if (errJson.find("error") != errJson.end() && errJson.at("error").is_object() &&
                            errJson.at("error").find("message") != errJson.at("error").end()) {
                            message = errJson.at("error").at("message").get<std::string>();
                        } else if (errJson.find("message") != errJson.end() &&
                                   errJson.at("message").is_string()) {
                            message = errJson.at("message").get<std::string>();
                        }
                    }
                }
                throw std::runtime_error(message);
            }
            if (!buffer.empty()) {
                try {
                    processLine(buffer);
                } catch (const std::exception& e) {
                    throw std::runtime_error(e.what());
                }
                buffer.clear();
            }
            if (!finalized) {
                if (stopReasonRaw.empty() && partial->content.empty()) {
                    throw std::runtime_error("Connection closed before response completed");
                }
                finalize();
            }
        } catch (const std::exception& e) {
            finishError(stream, model, partial, e.what(), options.signal && options.signal->aborted());
        } catch (...) {
            finishError(stream, model, partial, "Unknown error",
                        options.signal && options.signal->aborted());
        }
    });
    worker.detach();
    return stream;
}

}  // namespace

StreamFn makeOpenAICompletionsStreamFn() { return streamOpenAI; }
StreamFn makeAnthropicMessagesStreamFn() { return streamAnthropic; }

StreamFn makeProviderStreamFn() {
    return [](const Model& model, const TranscriptContext& context,
              const StreamOptions& options) -> AssistantMessageEventStream {
        if (model.api == "anthropic-messages") {
            return streamAnthropic(model, context, options);
        }
        return streamOpenAI(model, context, options);
    };
}

}  // namespace coding
}  // namespace pi
