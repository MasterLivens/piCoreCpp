#include <pi/ai/types.hpp>

#include <chrono>
#include <cmath>
#include <sstream>

namespace pi {
namespace ai {

namespace {

bool hasKey(const Json& j, const char* key) {
    return j.is_object() && j.find(key) != j.end();
}

std::string strOr(const Json& j, const char* key, const std::string& fallback = "") {
    if (!hasKey(j, key)) return fallback;
    const Json& v = j.at(key);
    if (v.is_string()) return v.get<std::string>();
    return fallback;
}

double numOr(const Json& j, const char* key, double fallback = 0) {
    if (!hasKey(j, key)) return fallback;
    const Json& v = j.at(key);
    if (v.is_number()) return v.get<double>();
    return fallback;
}

bool boolOr(const Json& j, const char* key, bool fallback = false) {
    if (!hasKey(j, key)) return fallback;
    const Json& v = j.at(key);
    if (v.is_boolean()) return v.get<bool>();
    return fallback;
}

int64_t intOr(const Json& j, const char* key, int64_t fallback = 0) {
    if (!hasKey(j, key)) return fallback;
    const Json& v = j.at(key);
    if (v.is_number_integer()) return v.get<int64_t>();
    if (v.is_number_unsigned()) return static_cast<int64_t>(v.get<uint64_t>());
    if (v.is_number_float()) return static_cast<int64_t>(v.get<double>());
    return fallback;
}

Json copyExtra(const Json& j, const std::vector<std::string>& known) {
    if (!j.is_object()) return Json::object();
    Json extra = Json::object();
    for (Json::const_iterator it = j.begin(); it != j.end(); ++it) {
        bool isKnown = false;
        for (size_t i = 0; i < known.size(); ++i) {
            if (known[i] == it.key()) {
                isKnown = true;
                break;
            }
        }
        if (!isKnown) extra[it.key()] = it.value();
    }
    return extra;
}

void mergeExtra(Json& out, const Json& extra) {
    if (!extra.is_object()) return;
    for (Json::const_iterator it = extra.begin(); it != extra.end(); ++it) {
        out[it.key()] = it.value();
    }
}

}  // namespace

int64_t nowMillis() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// Usage
// ---------------------------------------------------------------------------

Usage::Usage()
    : input(0),
      output(0),
      cacheRead(0),
      cacheWrite(0),
      hasCacheWrite1h(false),
      cacheWrite1h(0),
      hasReasoning(false),
      reasoning(0),
      hasImageOutput(false),
      imageOutput(0),
      totalTokens(0),
      costInput(0),
      costOutput(0),
      costCacheRead(0),
      costCacheWrite(0),
      costTotal(0),
      hasCostTotalFromProvider(false),
      costTotalFromProvider(false) {}

Usage Usage::empty() { return Usage(); }

Json Usage::toJson() const {
    Json j = Json::object();
    j["input"] = input;
    j["output"] = output;
    j["cacheRead"] = cacheRead;
    j["cacheWrite"] = cacheWrite;
    if (hasCacheWrite1h) j["cacheWrite1h"] = cacheWrite1h;
    if (hasReasoning) j["reasoning"] = reasoning;
    if (hasImageOutput) j["imageOutput"] = imageOutput;
    j["totalTokens"] = totalTokens;
    Json cost = Json::object();
    cost["input"] = costInput;
    cost["output"] = costOutput;
    cost["cacheRead"] = costCacheRead;
    cost["cacheWrite"] = costCacheWrite;
    cost["total"] = costTotal;
    if (hasCostTotalFromProvider) cost["totalFromProvider"] = costTotalFromProvider;
    j["cost"] = cost;
    return j;
}

Usage Usage::fromJson(const Json& j) {
    Usage u;
    if (!j.is_object()) return u;
    u.input = numOr(j, "input");
    u.output = numOr(j, "output");
    u.cacheRead = numOr(j, "cacheRead");
    u.cacheWrite = numOr(j, "cacheWrite");
    if (hasKey(j, "cacheWrite1h")) {
        u.hasCacheWrite1h = true;
        u.cacheWrite1h = numOr(j, "cacheWrite1h");
    }
    if (hasKey(j, "reasoning")) {
        u.hasReasoning = true;
        u.reasoning = numOr(j, "reasoning");
    }
    if (hasKey(j, "imageOutput")) {
        u.hasImageOutput = true;
        u.imageOutput = numOr(j, "imageOutput");
    }
    u.totalTokens = numOr(j, "totalTokens");
    if (hasKey(j, "cost") && j.at("cost").is_object()) {
        const Json& c = j.at("cost");
        u.costInput = numOr(c, "input");
        u.costOutput = numOr(c, "output");
        u.costCacheRead = numOr(c, "cacheRead");
        u.costCacheWrite = numOr(c, "cacheWrite");
        u.costTotal = numOr(c, "total");
        if (hasKey(c, "totalFromProvider")) {
            u.hasCostTotalFromProvider = true;
            u.costTotalFromProvider = boolOr(c, "totalFromProvider");
        }
    }
    return u;
}

// ---------------------------------------------------------------------------
// ToolCall
// ---------------------------------------------------------------------------

ToolCall::ToolCall()
    : arguments(Json::object()),
      hasThoughtSignature(false),
      hasNamespace(false),
      hasArgumentsError(false) {}

Json ToolCall::toJson() const {
    Json j = Json::object();
    j["type"] = "toolCall";
    j["id"] = id;
    j["name"] = name;
    j["arguments"] = arguments.is_object() ? arguments : Json::object();
    if (hasThoughtSignature) j["thoughtSignature"] = thoughtSignature;
    if (hasNamespace) j["namespace"] = namespace_;
    if (hasArgumentsError) j["argumentsError"] = argumentsError;
    return j;
}

ToolCall ToolCall::fromJson(const Json& j) {
    ToolCall c;
    if (!j.is_object()) return c;
    c.id = strOr(j, "id");
    c.name = strOr(j, "name");
    if (hasKey(j, "arguments")) {
        c.arguments = j.at("arguments");
        if (!c.arguments.is_object()) c.arguments = Json::object();
    }
    if (hasKey(j, "thoughtSignature") && j.at("thoughtSignature").is_string()) {
        c.hasThoughtSignature = true;
        c.thoughtSignature = j.at("thoughtSignature").get<std::string>();
    }
    if (hasKey(j, "namespace") && j.at("namespace").is_string()) {
        c.hasNamespace = true;
        c.namespace_ = j.at("namespace").get<std::string>();
    }
    if (hasKey(j, "argumentsError") && j.at("argumentsError").is_string()) {
        c.hasArgumentsError = true;
        c.argumentsError = j.at("argumentsError").get<std::string>();
    }
    return c;
}

// ---------------------------------------------------------------------------
// ContentBlock
// ---------------------------------------------------------------------------

ContentBlock::ContentBlock()
    : kind(Kind::Unknown),
      hasTextSignature(false),
      hasThinkingSignature(false),
      hasRedacted(false),
      redacted(false),
      raw(Json()) {}

ContentBlock ContentBlock::makeText(const std::string& value) {
    ContentBlock b;
    b.kind = Kind::Text;
    b.text = value;
    return b;
}

ContentBlock ContentBlock::makeThinking(const std::string& value) {
    ContentBlock b;
    b.kind = Kind::Thinking;
    b.thinking = value;
    return b;
}

ContentBlock ContentBlock::makeImage(const std::string& value, const std::string& mime) {
    ContentBlock b;
    b.kind = Kind::Image;
    b.data = value;
    b.mimeType = mime;
    return b;
}

ContentBlock ContentBlock::makeToolCall(const ToolCall& call) {
    ContentBlock b;
    b.kind = Kind::ToolCall;
    b.toolCall = call;
    return b;
}

Json ContentBlock::toJson() const {
    switch (kind) {
        case Kind::Text: {
            Json j = Json::object();
            j["type"] = "text";
            j["text"] = text;
            if (hasTextSignature) j["textSignature"] = textSignature;
            return j;
        }
        case Kind::Thinking: {
            Json j = Json::object();
            j["type"] = "thinking";
            j["thinking"] = thinking;
            if (hasThinkingSignature) j["thinkingSignature"] = thinkingSignature;
            if (hasRedacted) j["redacted"] = redacted;
            return j;
        }
        case Kind::Image: {
            Json j = Json::object();
            j["type"] = "image";
            j["data"] = data;
            j["mimeType"] = mimeType;
            return j;
        }
        case Kind::ToolCall:
            return toolCall.toJson();
        case Kind::Unknown:
            return raw;
    }
    return Json();
}

ContentBlock ContentBlock::fromJson(const Json& j) {
    ContentBlock b;
    if (!j.is_object()) {
        b.kind = Kind::Unknown;
        b.raw = j;
        return b;
    }
    const std::string type = strOr(j, "type");
    if (type == "text") {
        b.kind = Kind::Text;
        b.text = strOr(j, "text");
        if (hasKey(j, "textSignature") && j.at("textSignature").is_string()) {
            b.hasTextSignature = true;
            b.textSignature = j.at("textSignature").get<std::string>();
        }
    } else if (type == "thinking") {
        b.kind = Kind::Thinking;
        b.thinking = strOr(j, "thinking");
        if (hasKey(j, "thinkingSignature") && j.at("thinkingSignature").is_string()) {
            b.hasThinkingSignature = true;
            b.thinkingSignature = j.at("thinkingSignature").get<std::string>();
        }
        if (hasKey(j, "redacted")) {
            b.hasRedacted = true;
            b.redacted = boolOr(j, "redacted");
        }
    } else if (type == "image") {
        b.kind = Kind::Image;
        b.data = strOr(j, "data");
        b.mimeType = strOr(j, "mimeType");
    } else if (type == "toolCall") {
        b.kind = Kind::ToolCall;
        b.toolCall = ToolCall::fromJson(j);
    } else {
        b.kind = Kind::Unknown;
        b.raw = j;
    }
    return b;
}

// ---------------------------------------------------------------------------
// ToolDef
// ---------------------------------------------------------------------------

ToolDef::ToolDef() : parameters(Json::object()), hasConstrainedSampling(false) {}

Json ToolDef::toJson() const {
    Json j = Json::object();
    j["name"] = name;
    j["description"] = description;
    j["parameters"] = parameters;
    if (hasConstrainedSampling) j["constrainedSampling"] = constrainedSampling;
    mergeExtra(j, extra);
    return j;
}

ToolDef ToolDef::fromJson(const Json& j) {
    ToolDef t;
    if (!j.is_object()) return t;
    t.name = strOr(j, "name");
    t.description = strOr(j, "description");
    if (hasKey(j, "parameters")) t.parameters = j.at("parameters");
    if (hasKey(j, "constrainedSampling")) {
        t.hasConstrainedSampling = true;
        t.constrainedSampling = j.at("constrainedSampling");
    }
    t.extra = copyExtra(j, {"name", "description", "parameters", "constrainedSampling"});
    return t;
}

bool ToolDef::declarationsEqual(const ToolDef& other) const {
    return toJson() == other.toJson();
}

// ---------------------------------------------------------------------------
// SystemMessage
// ---------------------------------------------------------------------------

SystemMessage::SystemMessage()
    : content(""),
      hasSections(false),
      sections(Json::object()),
      hasToolsAdded(false),
      hasToolsRemoved(false),
      timestamp(0) {}

std::string SystemMessage::role() const { return "system"; }

Json SystemMessage::toJson() const {
    Json j = Json::object();
    j["role"] = "system";
    j["content"] = content;
    if (hasSections) j["sections"] = sections;
    if (hasToolsAdded) {
        Json arr = Json::array();
        for (size_t i = 0; i < toolsAdded.size(); ++i) arr.push_back(toolsAdded[i].toJson());
        j["toolsAdded"] = arr;
    }
    if (hasToolsRemoved) {
        Json arr = Json::array();
        for (size_t i = 0; i < toolsRemoved.size(); ++i) {
            Json ref = Json::object();
            ref["name"] = toolsRemoved[i];
            arr.push_back(ref);
        }
        j["toolsRemoved"] = arr;
    }
    j["timestamp"] = timestamp;
    mergeExtra(j, extra);
    return j;
}

std::shared_ptr<Message> SystemMessage::clone() const {
    return std::shared_ptr<Message>(new SystemMessage(*this));
}

std::shared_ptr<SystemMessage> SystemMessage::fromJson(const Json& j) {
    std::shared_ptr<SystemMessage> m(new SystemMessage());
    if (!j.is_object()) return m;
    if (hasKey(j, "content")) m->content = j.at("content");
    if (hasKey(j, "sections")) {
        m->hasSections = true;
        m->sections = j.at("sections");
        if (!m->sections.is_object()) m->sections = Json::object();
    }
    if (hasKey(j, "toolsAdded")) {
        m->hasToolsAdded = true;
        const Json& arr = j.at("toolsAdded");
        if (arr.is_array()) {
            for (size_t i = 0; i < arr.size(); ++i) m->toolsAdded.push_back(ToolDef::fromJson(arr[i]));
        }
    }
    if (hasKey(j, "toolsRemoved")) {
        m->hasToolsRemoved = true;
        const Json& arr = j.at("toolsRemoved");
        if (arr.is_array()) {
            for (size_t i = 0; i < arr.size(); ++i) {
                const Json& ref = arr[i];
                if (ref.is_string()) {
                    m->toolsRemoved.push_back(ref.get<std::string>());
                } else if (ref.is_object()) {
                    m->toolsRemoved.push_back(strOr(ref, "name"));
                }
            }
        }
    }
    m->timestamp = intOr(j, "timestamp");
    m->extra = copyExtra(j, {"role", "content", "sections", "toolsAdded", "toolsRemoved", "timestamp"});
    return m;
}

// ---------------------------------------------------------------------------
// UserMessage
// ---------------------------------------------------------------------------

UserMessage::UserMessage() : content(""), timestamp(0) {}

std::string UserMessage::role() const { return "user"; }

Json UserMessage::toJson() const {
    Json j = Json::object();
    j["role"] = "user";
    j["content"] = content;
    j["timestamp"] = timestamp;
    mergeExtra(j, extra);
    return j;
}

std::shared_ptr<Message> UserMessage::clone() const {
    return std::shared_ptr<Message>(new UserMessage(*this));
}

std::shared_ptr<UserMessage> UserMessage::fromJson(const Json& j) {
    std::shared_ptr<UserMessage> m(new UserMessage());
    if (!j.is_object()) return m;
    if (hasKey(j, "content")) m->content = j.at("content");
    m->timestamp = intOr(j, "timestamp");
    m->extra = copyExtra(j, {"role", "content", "timestamp"});
    return m;
}

// ---------------------------------------------------------------------------
// AssistantMessage
// ---------------------------------------------------------------------------

AssistantMessage::AssistantMessage()
    : hasResponseModel(false),
      hasResponseId(false),
      hasProviderThinkingLevel(false),
      hasThinkingLevel(false),
      hasDiagnostics(false),
      stopReason("pending"),
      hasDeferred(false),
      hasErrorMessage(false),
      hasRawStopReason(false),
      hasEndTurn(false),
      endTurn(false),
      timestamp(0),
      hasDurationMs(false),
      durationMs(0) {}

std::string AssistantMessage::role() const { return "assistant"; }

Json AssistantMessage::toJson() const {
    Json j = Json::object();
    j["role"] = "assistant";
    Json arr = Json::array();
    for (size_t i = 0; i < content.size(); ++i) arr.push_back(content[i].toJson());
    j["content"] = arr;
    j["api"] = api;
    j["provider"] = provider;
    j["model"] = model;
    if (hasResponseModel) j["responseModel"] = responseModel;
    if (hasResponseId) j["responseId"] = responseId;
    if (hasProviderThinkingLevel) j["providerThinkingLevel"] = providerThinkingLevel;
    if (hasThinkingLevel) j["thinkingLevel"] = thinkingLevel;
    if (hasDiagnostics) j["diagnostics"] = diagnostics;
    j["usage"] = usage.toJson();
    j["stopReason"] = stopReason;
    if (hasDeferred) j["deferred"] = deferred;
    if (hasErrorMessage) j["errorMessage"] = errorMessage;
    if (hasRawStopReason) j["rawStopReason"] = rawStopReason;
    if (hasEndTurn) j["endTurn"] = endTurn;
    j["timestamp"] = timestamp;
    if (hasDurationMs) j["durationMs"] = durationMs;
    mergeExtra(j, extra);
    return j;
}

std::shared_ptr<Message> AssistantMessage::clone() const {
    return std::shared_ptr<Message>(new AssistantMessage(*this));
}

std::vector<ToolCall> AssistantMessage::toolCalls() const {
    std::vector<ToolCall> calls;
    for (size_t i = 0; i < content.size(); ++i) {
        if (content[i].kind == ContentBlock::Kind::ToolCall) {
            calls.push_back(content[i].toolCall);
        }
    }
    return calls;
}

std::shared_ptr<AssistantMessage> AssistantMessage::fromJson(const Json& j) {
    std::shared_ptr<AssistantMessage> m(new AssistantMessage());
    if (!j.is_object()) return m;
    if (hasKey(j, "content") && j.at("content").is_array()) {
        const Json& arr = j.at("content");
        for (size_t i = 0; i < arr.size(); ++i) m->content.push_back(ContentBlock::fromJson(arr[i]));
    }
    m->api = strOr(j, "api");
    m->provider = strOr(j, "provider");
    m->model = strOr(j, "model");
    if (hasKey(j, "responseModel") && j.at("responseModel").is_string()) {
        m->hasResponseModel = true;
        m->responseModel = j.at("responseModel").get<std::string>();
    }
    if (hasKey(j, "responseId") && j.at("responseId").is_string()) {
        m->hasResponseId = true;
        m->responseId = j.at("responseId").get<std::string>();
    }
    if (hasKey(j, "providerThinkingLevel") && j.at("providerThinkingLevel").is_string()) {
        m->hasProviderThinkingLevel = true;
        m->providerThinkingLevel = j.at("providerThinkingLevel").get<std::string>();
    }
    if (hasKey(j, "thinkingLevel") && j.at("thinkingLevel").is_string()) {
        m->hasThinkingLevel = true;
        m->thinkingLevel = j.at("thinkingLevel").get<std::string>();
    }
    if (hasKey(j, "diagnostics")) {
        m->hasDiagnostics = true;
        m->diagnostics = j.at("diagnostics");
    }
    if (hasKey(j, "usage")) m->usage = Usage::fromJson(j.at("usage"));
    m->stopReason = strOr(j, "stopReason", "pending");
    if (hasKey(j, "deferred")) {
        m->hasDeferred = true;
        m->deferred = j.at("deferred");
    }
    if (hasKey(j, "errorMessage") && j.at("errorMessage").is_string()) {
        m->hasErrorMessage = true;
        m->errorMessage = j.at("errorMessage").get<std::string>();
    }
    if (hasKey(j, "rawStopReason") && j.at("rawStopReason").is_string()) {
        m->hasRawStopReason = true;
        m->rawStopReason = j.at("rawStopReason").get<std::string>();
    }
    if (hasKey(j, "endTurn")) {
        m->hasEndTurn = true;
        m->endTurn = boolOr(j, "endTurn");
    }
    m->timestamp = intOr(j, "timestamp");
    if (hasKey(j, "durationMs") && j.at("durationMs").is_number()) {
        m->hasDurationMs = true;
        m->durationMs = j.at("durationMs").get<double>();
    }
    m->extra = copyExtra(j,
                         {"role", "content", "api", "provider", "model", "responseModel",
                          "responseId", "providerThinkingLevel", "thinkingLevel", "diagnostics",
                          "usage", "stopReason", "deferred", "errorMessage", "rawStopReason",
                          "endTurn", "timestamp", "durationMs"});
    return m;
}

// ---------------------------------------------------------------------------
// ToolResultMessage
// ---------------------------------------------------------------------------

ToolResultMessage::ToolResultMessage()
    : hasDetails(false),
      details(Json::object()),
      hasUsage(false),
      hasNestedCalls(false),
      isError(false),
      timestamp(0),
      hasDurationMs(false),
      durationMs(0) {}

std::string ToolResultMessage::role() const { return "toolResult"; }

Json ToolResultMessage::toJson() const {
    Json j = Json::object();
    j["role"] = "toolResult";
    j["toolCallId"] = toolCallId;
    j["toolName"] = toolName;
    Json arr = Json::array();
    for (size_t i = 0; i < content.size(); ++i) arr.push_back(content[i].toJson());
    j["content"] = arr;
    if (hasDetails) j["details"] = details;
    if (hasUsage) j["usage"] = usage.toJson();
    if (hasNestedCalls) j["nestedCalls"] = nestedCalls;
    j["isError"] = isError;
    j["timestamp"] = timestamp;
    if (hasDurationMs) j["durationMs"] = durationMs;
    mergeExtra(j, extra);
    return j;
}

std::shared_ptr<Message> ToolResultMessage::clone() const {
    return std::shared_ptr<Message>(new ToolResultMessage(*this));
}

std::shared_ptr<ToolResultMessage> ToolResultMessage::fromJson(const Json& j) {
    std::shared_ptr<ToolResultMessage> m(new ToolResultMessage());
    if (!j.is_object()) return m;
    m->toolCallId = strOr(j, "toolCallId");
    m->toolName = strOr(j, "toolName");
    if (hasKey(j, "content") && j.at("content").is_array()) {
        const Json& arr = j.at("content");
        for (size_t i = 0; i < arr.size(); ++i) m->content.push_back(ContentBlock::fromJson(arr[i]));
    }
    if (hasKey(j, "details")) {
        m->hasDetails = true;
        m->details = j.at("details");
    }
    if (hasKey(j, "usage")) {
        m->hasUsage = true;
        m->usage = Usage::fromJson(j.at("usage"));
    }
    if (hasKey(j, "nestedCalls")) {
        m->hasNestedCalls = true;
        m->nestedCalls = j.at("nestedCalls");
    }
    m->isError = boolOr(j, "isError");
    m->timestamp = intOr(j, "timestamp");
    if (hasKey(j, "durationMs") && j.at("durationMs").is_number()) {
        m->hasDurationMs = true;
        m->durationMs = j.at("durationMs").get<double>();
    }
    m->extra = copyExtra(j, {"role", "toolCallId", "toolName", "content", "details", "usage",
                             "nestedCalls", "isError", "timestamp", "durationMs"});
    return m;
}

// ---------------------------------------------------------------------------
// CustomMessage
// ---------------------------------------------------------------------------

CustomMessage::CustomMessage() : roleName("custom"), payload(Json::object()) {}

CustomMessage::CustomMessage(const Json& j) : payload(j) {
    roleName = (j.is_object() && hasKey(j, "role") && j.at("role").is_string())
                   ? j.at("role").get<std::string>()
                   : "custom";
}

std::string CustomMessage::role() const { return roleName; }

Json CustomMessage::toJson() const { return payload; }

std::shared_ptr<Message> CustomMessage::clone() const {
    return std::shared_ptr<Message>(new CustomMessage(*this));
}

MessagePtr messageFromJson(const Json& j) {
    const std::string role = (j.is_object() ? strOr(j, "role") : "");
    if (role == "system") return SystemMessage::fromJson(j);
    if (role == "user") return UserMessage::fromJson(j);
    if (role == "assistant") return AssistantMessage::fromJson(j);
    if (role == "toolResult") return ToolResultMessage::fromJson(j);
    return MessagePtr(new CustomMessage(j));
}

std::vector<MessagePtr> messagesFromJson(const Json& arr) {
    std::vector<MessagePtr> out;
    if (!arr.is_array()) return out;
    for (size_t i = 0; i < arr.size(); ++i) out.push_back(messageFromJson(arr[i]));
    return out;
}

Json messagesToJson(const std::vector<MessagePtr>& messages) {
    Json arr = Json::array();
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i]) arr.push_back(messages[i]->toJson());
    }
    return arr;
}

// ---------------------------------------------------------------------------
// Content text helpers
// ---------------------------------------------------------------------------

std::string contentText(const Json& content, const std::string& separator) {
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) return "";
    std::string out;
    bool first = true;
    for (size_t i = 0; i < content.size(); ++i) {
        const Json& block = content[i];
        if (!block.is_object()) continue;
        if (strOr(block, "type") != "text") continue;
        if (!first) out += separator;
        first = false;
        out += strOr(block, "text");
    }
    return out;
}

std::string contentBlocksText(const std::vector<ContentBlock>& blocks, const std::string& separator) {
    std::string out;
    bool first = true;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (blocks[i].kind != ContentBlock::Kind::Text) continue;
        if (!first) out += separator;
        first = false;
        out += blocks[i].text;
    }
    return out;
}

Json contentBlocksToJson(const std::vector<ContentBlock>& blocks) {
    Json arr = Json::array();
    for (size_t i = 0; i < blocks.size(); ++i) arr.push_back(blocks[i].toJson());
    return arr;
}

std::vector<ContentBlock> contentBlocksFromJson(const Json& content) {
    std::vector<ContentBlock> out;
    if (!content.is_array()) return out;
    for (size_t i = 0; i < content.size(); ++i) out.push_back(ContentBlock::fromJson(content[i]));
    return out;
}

Json messageContentOrText(const std::string& text) {
    Json j = text;
    return j;
}

Json imageContentJson(const std::string& data, const std::string& mimeType) {
    Json j = Json::object();
    j["type"] = "image";
    j["data"] = data;
    j["mimeType"] = mimeType;
    return j;
}

// ---------------------------------------------------------------------------
// AssistantMessageEvent
// ---------------------------------------------------------------------------

AssistantMessageEvent::AssistantMessageEvent()
    : type(Type::Start), contentIndex(-1), hasToolCall(false) {}

std::string AssistantMessageEvent::typeName() const {
    switch (type) {
        case Type::Start: return "start";
        case Type::TextStart: return "text_start";
        case Type::TextDelta: return "text_delta";
        case Type::TextEnd: return "text_end";
        case Type::ThinkingStart: return "thinking_start";
        case Type::ThinkingDelta: return "thinking_delta";
        case Type::ThinkingEnd: return "thinking_end";
        case Type::ToolCallStart: return "toolcall_start";
        case Type::ToolCallDelta: return "toolcall_delta";
        case Type::ToolCallEnd: return "toolcall_end";
        case Type::Done: return "done";
        case Type::Error: return "error";
    }
    return "unknown";
}

Json AssistantMessageEvent::toJson() const {
    Json j = Json::object();
    j["type"] = typeName();
    switch (type) {
        case Type::Start:
            j["partial"] = partial ? partial->toJson() : Json();
            break;
        case Type::TextStart:
        case Type::ThinkingStart:
        case Type::ToolCallStart:
            j["contentIndex"] = contentIndex;
            j["partial"] = partial ? partial->toJson() : Json();
            break;
        case Type::TextDelta:
        case Type::ThinkingDelta:
        case Type::ToolCallDelta:
            j["contentIndex"] = contentIndex;
            j["delta"] = delta;
            j["partial"] = partial ? partial->toJson() : Json();
            break;
        case Type::TextEnd:
        case Type::ThinkingEnd:
            j["contentIndex"] = contentIndex;
            j["content"] = content;
            j["partial"] = partial ? partial->toJson() : Json();
            break;
        case Type::ToolCallEnd:
            j["contentIndex"] = contentIndex;
            j["toolCall"] = toolCall.toJson();
            j["partial"] = partial ? partial->toJson() : Json();
            break;
        case Type::Done:
            j["reason"] = reason;
            j["message"] = message ? message->toJson() : Json();
            break;
        case Type::Error:
            j["reason"] = reason;
            j["error"] = error ? error->toJson() : Json();
            break;
    }
    return j;
}

AssistantMessageEvent AssistantMessageEvent::makeStart(const std::shared_ptr<AssistantMessage>& partial) {
    AssistantMessageEvent e;
    e.type = Type::Start;
    e.partial = partial;
    return e;
}

AssistantMessageEvent AssistantMessageEvent::makeTextStart(int index,
                                                           const std::shared_ptr<AssistantMessage>& partial) {
    AssistantMessageEvent e;
    e.type = Type::TextStart;
    e.contentIndex = index;
    e.partial = partial;
    return e;
}

AssistantMessageEvent AssistantMessageEvent::makeTextDelta(int index, const std::string& delta,
                                                           const std::shared_ptr<AssistantMessage>& partial) {
    AssistantMessageEvent e;
    e.type = Type::TextDelta;
    e.contentIndex = index;
    e.delta = delta;
    e.partial = partial;
    return e;
}

AssistantMessageEvent AssistantMessageEvent::makeTextEnd(int index, const std::string& content,
                                                         const std::shared_ptr<AssistantMessage>& partial) {
    AssistantMessageEvent e;
    e.type = Type::TextEnd;
    e.contentIndex = index;
    e.content = content;
    e.partial = partial;
    return e;
}

AssistantMessageEvent AssistantMessageEvent::makeThinkingStart(int index,
                                                               const std::shared_ptr<AssistantMessage>& partial) {
    AssistantMessageEvent e;
    e.type = Type::ThinkingStart;
    e.contentIndex = index;
    e.partial = partial;
    return e;
}

AssistantMessageEvent AssistantMessageEvent::makeThinkingDelta(int index, const std::string& delta,
                                                               const std::shared_ptr<AssistantMessage>& partial) {
    AssistantMessageEvent e;
    e.type = Type::ThinkingDelta;
    e.contentIndex = index;
    e.delta = delta;
    e.partial = partial;
    return e;
}

AssistantMessageEvent AssistantMessageEvent::makeThinkingEnd(int index, const std::string& content,
                                                             const std::shared_ptr<AssistantMessage>& partial) {
    AssistantMessageEvent e;
    e.type = Type::ThinkingEnd;
    e.contentIndex = index;
    e.content = content;
    e.partial = partial;
    return e;
}

AssistantMessageEvent AssistantMessageEvent::makeToolCallStart(int index,
                                                               const std::shared_ptr<AssistantMessage>& partial) {
    AssistantMessageEvent e;
    e.type = Type::ToolCallStart;
    e.contentIndex = index;
    e.partial = partial;
    return e;
}

AssistantMessageEvent AssistantMessageEvent::makeToolCallDelta(int index, const std::string& delta,
                                                               const std::shared_ptr<AssistantMessage>& partial) {
    AssistantMessageEvent e;
    e.type = Type::ToolCallDelta;
    e.contentIndex = index;
    e.delta = delta;
    e.partial = partial;
    return e;
}

AssistantMessageEvent AssistantMessageEvent::makeToolCallEnd(int index, const ToolCall& toolCall,
                                                             const std::shared_ptr<AssistantMessage>& partial) {
    AssistantMessageEvent e;
    e.type = Type::ToolCallEnd;
    e.contentIndex = index;
    e.toolCall = toolCall;
    e.hasToolCall = true;
    e.partial = partial;
    return e;
}

AssistantMessageEvent AssistantMessageEvent::makeDone(const std::string& reason,
                                                      const std::shared_ptr<AssistantMessage>& message) {
    AssistantMessageEvent e;
    e.type = Type::Done;
    e.reason = reason;
    e.message = message;
    return e;
}

AssistantMessageEvent AssistantMessageEvent::makeError(const std::string& reason,
                                                       const std::shared_ptr<AssistantMessage>& error) {
    AssistantMessageEvent e;
    e.type = Type::Error;
    e.reason = reason;
    e.error = error;
    return e;
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

Model::Model()
    : reasoning(false),
      contextWindow(0),
      maxTokens(0),
      cost(Json::object()),
      headers(Json::object()),
      hasHeaders(false),
      inputLimits(Json::object()),
      hasInputLimits(false),
      hasRank(false),
      rank(0),
      hasLabel(false),
      hasThinkingLevelMap(false),
      thinkingLevelMap(Json::object()),
      hasPromptCache(false),
      promptCache(Json::object()),
      hasSamplingParams(false),
      samplingParams(Json::object()),
      hasSamplingParamsByThinkingLevel(false),
      samplingParamsByThinkingLevel(Json::object()),
      hasCompat(false),
      compat(Json::object()),
      hasType(false),
      extra(Json::object()) {}

Json Model::toJson() const {
    Json j = Json::object();
    j["id"] = id;
    j["name"] = name;
    j["api"] = api;
    j["provider"] = provider;
    j["baseUrl"] = baseUrl;
    Json in = Json::array();
    for (size_t i = 0; i < input.size(); ++i) in.push_back(input[i]);
    j["input"] = in;
    if (hasInputLimits) j["inputLimits"] = inputLimits;
    j["cost"] = cost;
    if (hasHeaders) j["headers"] = headers;
    if (hasRank) j["rank"] = rank;
    if (hasLabel) j["label"] = label;
    j["reasoning"] = reasoning;
    if (hasThinkingLevelMap) j["thinkingLevelMap"] = thinkingLevelMap;
    if (hasPromptCache) j["promptCache"] = promptCache;
    j["contextWindow"] = contextWindow;
    j["maxTokens"] = maxTokens;
    if (hasSamplingParams) j["samplingParams"] = samplingParams;
    if (hasSamplingParamsByThinkingLevel) j["samplingParamsByThinkingLevel"] = samplingParamsByThinkingLevel;
    if (hasCompat) j["compat"] = compat;
    if (hasType) j["type"] = type;
    mergeExtra(j, extra);
    return j;
}

Model Model::fromJson(const Json& j) {
    Model m;
    if (!j.is_object()) return m;
    m.id = strOr(j, "id");
    m.name = strOr(j, "name");
    m.api = strOr(j, "api");
    m.provider = strOr(j, "provider");
    m.baseUrl = strOr(j, "baseUrl");
    if (hasKey(j, "input") && j.at("input").is_array()) {
        const Json& arr = j.at("input");
        for (size_t i = 0; i < arr.size(); ++i) {
            if (arr[i].is_string()) m.input.push_back(arr[i].get<std::string>());
        }
    }
    if (hasKey(j, "inputLimits")) {
        m.hasInputLimits = true;
        m.inputLimits = j.at("inputLimits");
    }
    if (hasKey(j, "cost")) m.cost = j.at("cost");
    if (hasKey(j, "headers")) {
        m.hasHeaders = true;
        m.headers = j.at("headers");
    }
    if (hasKey(j, "rank") && j.at("rank").is_number()) {
        m.hasRank = true;
        m.rank = static_cast<int>(j.at("rank").get<double>());
    }
    if (hasKey(j, "label") && j.at("label").is_string()) {
        m.hasLabel = true;
        m.label = j.at("label").get<std::string>();
    }
    m.reasoning = boolOr(j, "reasoning");
    if (hasKey(j, "thinkingLevelMap")) {
        m.hasThinkingLevelMap = true;
        m.thinkingLevelMap = j.at("thinkingLevelMap");
    }
    if (hasKey(j, "promptCache")) {
        m.hasPromptCache = true;
        m.promptCache = j.at("promptCache");
    }
    m.contextWindow = static_cast<int>(intOr(j, "contextWindow"));
    m.maxTokens = static_cast<int>(intOr(j, "maxTokens"));
    if (hasKey(j, "samplingParams")) {
        m.hasSamplingParams = true;
        m.samplingParams = j.at("samplingParams");
    }
    if (hasKey(j, "samplingParamsByThinkingLevel")) {
        m.hasSamplingParamsByThinkingLevel = true;
        m.samplingParamsByThinkingLevel = j.at("samplingParamsByThinkingLevel");
    }
    if (hasKey(j, "compat")) {
        m.hasCompat = true;
        m.compat = j.at("compat");
    }
    if (hasKey(j, "type") && j.at("type").is_string()) {
        m.hasType = true;
        m.type = j.at("type").get<std::string>();
    }
    m.extra = copyExtra(j, {"id", "name", "api", "provider", "baseUrl", "input", "inputLimits",
                            "cost", "headers", "rank", "label", "reasoning", "thinkingLevelMap",
                            "promptCache", "contextWindow", "maxTokens", "samplingParams",
                            "samplingParamsByThinkingLevel", "compat", "type"});
    return m;
}

Context::Context() : hasSystemPrompt(false) {}

// ---------------------------------------------------------------------------
// Client identity
// ---------------------------------------------------------------------------

ClientAttribution::ClientAttribution() : hasCategories(false) {}

Json ClientAttribution::toJson() const {
    Json j = Json::object();
    j["name"] = name;
    j["url"] = url;
    if (hasCategories) {
        Json arr = Json::array();
        for (size_t i = 0; i < categories.size(); ++i) arr.push_back(categories[i]);
        j["categories"] = arr;
    }
    return j;
}

ClientAttribution ClientAttribution::fromJson(const Json& j) {
    ClientAttribution a;
    if (!j.is_object()) return a;
    a.name = strOr(j, "name");
    a.url = strOr(j, "url");
    if (hasKey(j, "categories") && j.at("categories").is_array()) {
        a.hasCategories = true;
        const Json& arr = j.at("categories");
        for (size_t i = 0; i < arr.size(); ++i) {
            if (arr[i].is_string()) a.categories.push_back(arr[i].get<std::string>());
        }
    }
    return a;
}

UserAgentMode::UserAgentMode() : kind(Kind::Detailed) {}

Json UserAgentMode::toJson() const {
    if (kind == Kind::Detailed) return Json("detailed");
    if (kind == Kind::Short) return Json("short");
    Json j = Json::object();
    j["custom"] = custom;
    return j;
}

UserAgentMode UserAgentMode::fromJson(const Json& j) {
    UserAgentMode m;
    if (j.is_string()) {
        const std::string value = j.get<std::string>();
        if (value == "short") m.kind = Kind::Short;
        else if (value == "detailed") m.kind = Kind::Detailed;
    } else if (j.is_object() && hasKey(j, "custom") && j.at("custom").is_string()) {
        m.kind = Kind::Custom;
        m.custom = j.at("custom").get<std::string>();
    }
    return m;
}

ClientIdentity::ClientIdentity()
    : hasUserAgent(false),
      hasAttribution(false),
      attributionNull(false),
      hasVersion(false),
      hasClient(false) {}

Json ClientIdentity::toJson() const {
    Json j = Json::object();
    if (hasUserAgent) j["userAgent"] = userAgent.toJson();
    if (hasAttribution) j["attribution"] = attributionNull ? Json() : attribution.toJson();
    if (hasVersion) j["version"] = version;
    if (hasClient) j["client"] = client;
    return j;
}

ClientIdentity ClientIdentity::fromJson(const Json& j) {
    ClientIdentity id;
    if (!j.is_object()) return id;
    if (hasKey(j, "userAgent")) {
        id.hasUserAgent = true;
        id.userAgent = UserAgentMode::fromJson(j.at("userAgent"));
    }
    if (hasKey(j, "attribution")) {
        id.hasAttribution = true;
        if (j.at("attribution").is_null()) {
            id.attributionNull = true;
        } else {
            id.attributionNull = false;
            id.attribution = ClientAttribution::fromJson(j.at("attribution"));
        }
    }
    if (hasKey(j, "version") && j.at("version").is_string()) {
        id.hasVersion = true;
        id.version = j.at("version").get<std::string>();
    }
    if (hasKey(j, "client") && j.at("client").is_string()) {
        id.hasClient = true;
        id.client = j.at("client").get<std::string>();
    }
    return id;
}

ClientIdentity piAttribution() {
    ClientIdentity id;
    id.hasAttribution = true;
    id.attribution.name = "pi";
    id.attribution.url = "https://pi.dev";
    id.attribution.hasCategories = true;
    id.attribution.categories.push_back("cli-agent");
    return id;
}

ClientIdentity mergeClientIdentity(const std::vector<ClientIdentity>& sources) {
    ClientIdentity merged;
    for (size_t i = 0; i < sources.size(); ++i) {
        const ClientIdentity& s = sources[i];
        if (s.hasUserAgent) {
            merged.hasUserAgent = true;
            merged.userAgent = s.userAgent;
        }
        if (s.hasAttribution) {
            merged.hasAttribution = true;
            merged.attributionNull = s.attributionNull;
            if (!s.attributionNull) merged.attribution = s.attribution;
        }
        if (s.hasVersion) {
            merged.hasVersion = true;
            merged.version = s.version;
        }
        if (s.hasClient) {
            merged.hasClient = true;
            merged.client = s.client;
        }
    }
    return merged;
}

bool mergeClientIdentity2(const ClientIdentity& a, const ClientIdentity& b, ClientIdentity& out) {
    std::vector<ClientIdentity> sources;
    sources.push_back(a);
    sources.push_back(b);
    out = mergeClientIdentity(sources);
    return out.hasAttribution || out.attributionNull || out.hasUserAgent || out.hasVersion || out.hasClient;
}

std::string formatUserAgent(const ClientIdentity& identity) {
    static const char* kVersion = "1.10.0";
    const std::string client = identity.hasClient ? identity.client : std::string("pi-ai");
    const std::string suffix = client.empty() ? "" : (" " + client);
    UserAgentMode mode;
    if (identity.hasUserAgent) mode = identity.userAgent;
    if (mode.kind == UserAgentMode::Kind::Custom) return mode.custom;
    const std::string version = identity.hasVersion ? identity.version : std::string(kVersion);
    if (mode.kind == UserAgentMode::Kind::Short) return "pi" + suffix;
    return "pi/" + version + " (linux; c++; x86_64)" + suffix;
}

namespace {

bool matchesHost(const std::string& baseUrl, const std::string& expectedHost) {
    size_t pos = baseUrl.find("://");
    std::string rest = pos == std::string::npos ? baseUrl : baseUrl.substr(pos + 3);
    size_t slash = rest.find('/');
    if (slash != std::string::npos) rest = rest.substr(0, slash);
    size_t colon = rest.find(':');
    if (colon != std::string::npos) rest = rest.substr(0, colon);
    return rest == expectedHost;
}

bool isOpenRouter(const std::string& provider, const std::string& baseUrl) {
    return provider == "openrouter" || baseUrl.find("openrouter.ai") != std::string::npos;
}

bool isNvidiaNim(const std::string& provider, const std::string& baseUrl) {
    return provider == "nvidia" || matchesHost(baseUrl, "integrate.api.nvidia.com");
}

bool isOpenCode(const std::string& provider, const std::string& baseUrl) {
    return provider == "opencode" || provider == "opencode-go" ||
           matchesHost(baseUrl, "opencode.ai");
}

}  // namespace

std::vector<std::string> getAttributionHeaderLines(const std::string& provider,
                                                   const std::string& baseUrl,
                                                   const ClientIdentity& identity) {
    std::vector<std::string> lines;
    if (!identity.hasAttribution || identity.attributionNull) return lines;
    const ClientAttribution& a = identity.attribution;
    if (isOpenRouter(provider, baseUrl)) {
        lines.push_back("HTTP-Referer: " + a.url);
        lines.push_back("X-OpenRouter-Title: " + a.name);
        if (a.hasCategories && !a.categories.empty()) {
            std::string joined;
            for (size_t i = 0; i < a.categories.size(); ++i) {
                if (i > 0) joined += ",";
                joined += a.categories[i];
            }
            lines.push_back("X-OpenRouter-Categories: " + joined);
        }
    } else if (isNvidiaNim(provider, baseUrl)) {
        std::string name = a.name;
        if (!name.empty()) {
            char first = name[0];
            if (first >= 'a' && first <= 'z') first = static_cast<char>(first - 'a' + 'A');
            name[0] = first;
        }
        lines.push_back("X-BILLING-INVOKE-ORIGIN: " + name);
    } else if (isOpenCode(provider, baseUrl)) {
        lines.push_back("x-opencode-client: " + a.name);
    }
    return lines;
}

StreamOptions::StreamOptions()
    : hasTemperature(false),
      temperature(0),
      hasMaxTokens(false),
      maxTokens(0),
      hasReasoning(false),
      hasSessionId(false),
      hasApiKey(false),
      hasToolChoice(false),
      hasCacheRetention(false),
      hasTransport(false),
      hasDisableContinuation(false),
      disableContinuation(false),
      hasMaxRetryDelayMs(false),
      maxRetryDelayMs(0),
      hasSamplingParams(false),
      hasHeaders(false),
      hasMetadata(false),
      hasThinkingBudgets(false),
      hasIdentity(false) {}

}  // namespace ai
}  // namespace pi
