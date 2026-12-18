#ifndef PI_AI_TYPES_HPP
#define PI_AI_TYPES_HPP

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <pi/ai/abort.hpp>

namespace pi {
namespace ai {

// JSON value used for tool arguments, details, schemas and wire payloads.
typedef nlohmann::json Json;

int64_t nowMillis();

// ---------------------------------------------------------------------------
// Usage
// ---------------------------------------------------------------------------

struct Usage {
    double input;
    double output;
    double cacheRead;
    double cacheWrite;
    bool hasCacheWrite1h;
    double cacheWrite1h;
    bool hasReasoning;
    double reasoning;
    bool hasImageOutput;
    double imageOutput;
    double totalTokens;
    double costInput;
    double costOutput;
    double costCacheRead;
    double costCacheWrite;
    double costTotal;
    bool hasCostTotalFromProvider;
    bool costTotalFromProvider;

    Usage();
    static Usage empty();
    Json toJson() const;
    static Usage fromJson(const Json& j);
};

// ---------------------------------------------------------------------------
// Content blocks
// ---------------------------------------------------------------------------

struct ToolCall {
    std::string id;
    std::string name;
    Json arguments;
    bool hasThoughtSignature;
    std::string thoughtSignature;
    bool hasNamespace;
    std::string namespace_;
    bool hasArgumentsError;
    std::string argumentsError;

    ToolCall();
    Json toJson() const;
    static ToolCall fromJson(const Json& j);
};

struct ContentBlock {
    enum class Kind { Text, Thinking, Image, ToolCall, Unknown };

    Kind kind;
    // text
    std::string text;
    bool hasTextSignature;
    std::string textSignature;
    // thinking
    std::string thinking;
    bool hasThinkingSignature;
    std::string thinkingSignature;
    bool hasRedacted;
    bool redacted;
    // image
    std::string data;
    std::string mimeType;
    // tool call
    ToolCall toolCall;
    // unknown block, kept verbatim
    Json raw;

    ContentBlock();

    static ContentBlock makeText(const std::string& text);
    static ContentBlock makeThinking(const std::string& thinking);
    static ContentBlock makeImage(const std::string& data, const std::string& mimeType);
    static ContentBlock makeToolCall(const ToolCall& call);

    Json toJson() const;
    static ContentBlock fromJson(const Json& j);
};

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

// Tool declaration carried by the transcript. This is the model-facing shape:
// name, description, JSON Schema parameters and optional constrained sampling.
struct ToolDef {
    std::string name;
    std::string description;
    Json parameters;
    bool hasConstrainedSampling;
    Json constrainedSampling;
    Json extra;

    ToolDef();
    Json toJson() const;
    static ToolDef fromJson(const Json& j);
    bool declarationsEqual(const ToolDef& other) const;
};

typedef ToolDef Tool;

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

class Message {
public:
    virtual ~Message() {}
    // "system", "user", "assistant", "toolResult" or a custom role name.
    virtual std::string role() const = 0;
    virtual Json toJson() const = 0;
    virtual std::shared_ptr<Message> clone() const = 0;
};

typedef std::shared_ptr<Message> MessagePtr;

struct SystemMessage : public Message {
    // string or array of text blocks, kept as JSON for wire fidelity.
    Json content;
    bool hasSections;
    Json sections;
    bool hasToolsAdded;
    std::vector<ToolDef> toolsAdded;
    bool hasToolsRemoved;
    std::vector<std::string> toolsRemoved;
    int64_t timestamp;
    Json extra;

    SystemMessage();
    std::string role() const;
    Json toJson() const;
    std::shared_ptr<Message> clone() const;
    static std::shared_ptr<SystemMessage> fromJson(const Json& j);
};

struct UserMessage : public Message {
    // string or array of text/image blocks.
    Json content;
    int64_t timestamp;
    Json extra;

    UserMessage();
    std::string role() const;
    Json toJson() const;
    std::shared_ptr<Message> clone() const;
    static std::shared_ptr<UserMessage> fromJson(const Json& j);
};

struct AssistantMessage : public Message {
    std::vector<ContentBlock> content;
    std::string api;
    std::string provider;
    std::string model;
    bool hasResponseModel;
    std::string responseModel;
    bool hasResponseId;
    std::string responseId;
    bool hasProviderThinkingLevel;
    std::string providerThinkingLevel;
    bool hasThinkingLevel;
    std::string thinkingLevel;
    bool hasDiagnostics;
    Json diagnostics;
    Usage usage;
    std::string stopReason;
    bool hasDeferred;
    Json deferred;
    bool hasErrorMessage;
    std::string errorMessage;
    bool hasRawStopReason;
    std::string rawStopReason;
    bool hasEndTurn;
    bool endTurn;
    int64_t timestamp;
    bool hasDurationMs;
    double durationMs;
    Json extra;

    AssistantMessage();
    std::string role() const;
    Json toJson() const;
    std::shared_ptr<Message> clone() const;
    std::vector<ToolCall> toolCalls() const;
    static std::shared_ptr<AssistantMessage> fromJson(const Json& j);
};

struct ToolResultMessage : public Message {
    std::string toolCallId;
    std::string toolName;
    std::vector<ContentBlock> content;
    bool hasDetails;
    Json details;
    bool hasUsage;
    Usage usage;
    bool hasNestedCalls;
    Json nestedCalls;
    bool isError;
    int64_t timestamp;
    bool hasDurationMs;
    double durationMs;
    Json extra;

    ToolResultMessage();
    std::string role() const;
    Json toJson() const;
    std::shared_ptr<Message> clone() const;
    static std::shared_ptr<ToolResultMessage> fromJson(const Json& j);
};

// Any message role outside the four standard roles (compaction summaries,
// custom extension messages, ...), kept as its full JSON object.
struct CustomMessage : public Message {
    std::string roleName;
    Json payload;

    CustomMessage();
    explicit CustomMessage(const Json& j);
    std::string role() const;
    Json toJson() const;
    std::shared_ptr<Message> clone() const;
};

MessagePtr messageFromJson(const Json& j);
std::vector<MessagePtr> messagesFromJson(const Json& arr);
Json messagesToJson(const std::vector<MessagePtr>& messages);

// Extract and join text from message content (string or content block array).
std::string contentText(const Json& content, const std::string& separator = "\n");
std::string contentBlocksText(const std::vector<ContentBlock>& blocks,
                              const std::string& separator = "\n");

Json contentBlocksToJson(const std::vector<ContentBlock>& blocks);
std::vector<ContentBlock> contentBlocksFromJson(const Json& content);

// ---------------------------------------------------------------------------
// Assistant stream events
// ---------------------------------------------------------------------------

struct AssistantMessageEvent {
    enum class Type {
        Start,
        TextStart,
        TextDelta,
        TextEnd,
        ThinkingStart,
        ThinkingDelta,
        ThinkingEnd,
        ToolCallStart,
        ToolCallDelta,
        ToolCallEnd,
        Done,
        Error
    };

    Type type;
    int contentIndex;
    std::string delta;
    std::string content;
    std::shared_ptr<AssistantMessage> partial;
    std::shared_ptr<AssistantMessage> message;
    std::string reason;
    std::shared_ptr<AssistantMessage> error;
    bool hasToolCall;
    ToolCall toolCall;

    AssistantMessageEvent();
    std::string typeName() const;
    Json toJson() const;

    static AssistantMessageEvent makeStart(const std::shared_ptr<AssistantMessage>& partial);
    static AssistantMessageEvent makeTextStart(int index, const std::shared_ptr<AssistantMessage>& partial);
    static AssistantMessageEvent makeTextDelta(int index, const std::string& delta,
                                               const std::shared_ptr<AssistantMessage>& partial);
    static AssistantMessageEvent makeTextEnd(int index, const std::string& content,
                                            const std::shared_ptr<AssistantMessage>& partial);
    static AssistantMessageEvent makeThinkingStart(int index, const std::shared_ptr<AssistantMessage>& partial);
    static AssistantMessageEvent makeThinkingDelta(int index, const std::string& delta,
                                                   const std::shared_ptr<AssistantMessage>& partial);
    static AssistantMessageEvent makeThinkingEnd(int index, const std::string& content,
                                                 const std::shared_ptr<AssistantMessage>& partial);
    static AssistantMessageEvent makeToolCallStart(int index, const std::shared_ptr<AssistantMessage>& partial);
    static AssistantMessageEvent makeToolCallDelta(int index, const std::string& delta,
                                                   const std::shared_ptr<AssistantMessage>& partial);
    static AssistantMessageEvent makeToolCallEnd(int index, const ToolCall& toolCall,
                                                 const std::shared_ptr<AssistantMessage>& partial);
    static AssistantMessageEvent makeDone(const std::string& reason,
                                          const std::shared_ptr<AssistantMessage>& message);
    static AssistantMessageEvent makeError(const std::string& reason,
                                           const std::shared_ptr<AssistantMessage>& error);
};

// ---------------------------------------------------------------------------
// Model and transcript
// ---------------------------------------------------------------------------

struct Model {
    std::string id;
    std::string name;
    std::string api;
    std::string provider;
    std::string baseUrl;
    std::vector<std::string> input;
    bool reasoning;
    int contextWindow;
    int maxTokens;
    Json cost;
    Json headers;
    bool hasHeaders;
    Json inputLimits;
    bool hasInputLimits;
    bool hasRank;
    int rank;
    bool hasLabel;
    std::string label;
    bool hasThinkingLevelMap;
    Json thinkingLevelMap;
    bool hasPromptCache;
    Json promptCache;
    bool hasSamplingParams;
    Json samplingParams;
    bool hasSamplingParamsByThinkingLevel;
    Json samplingParamsByThinkingLevel;
    bool hasCompat;
    Json compat;
    bool hasType;
    std::string type;
    Json extra;

    Model();
    Json toJson() const;
    static Model fromJson(const Json& j);
};

struct TranscriptContext {
    std::vector<MessagePtr> messages;
};

// Request input accepted by public stream entry points; systemPrompt and tools
// are shorthand for a leading system message folded in by normalizeContext.
struct Context {
    bool hasSystemPrompt;
    std::string systemPrompt;
    std::vector<MessagePtr> messages;
    std::vector<ToolDef> tools;

    Context();
};

// ---------------------------------------------------------------------------
// Client identity
// ---------------------------------------------------------------------------

struct ClientAttribution {
    std::string name;
    std::string url;
    bool hasCategories;
    std::vector<std::string> categories;

    ClientAttribution();
    Json toJson() const;
    static ClientAttribution fromJson(const Json& j);
};

struct UserAgentMode {
    enum class Kind { Detailed, Short, Custom };
    Kind kind;
    std::string custom;

    UserAgentMode();
    Json toJson() const;
    static UserAgentMode fromJson(const Json& j);
};

struct ClientIdentity {
    bool hasUserAgent;
    UserAgentMode userAgent;
    bool hasAttribution;
    bool attributionNull;
    ClientAttribution attribution;
    bool hasVersion;
    std::string version;
    bool hasClient;
    std::string client;

    ClientIdentity();
    Json toJson() const;
    static ClientIdentity fromJson(const Json& j);
};

ClientIdentity piAttribution();
ClientIdentity mergeClientIdentity(const std::vector<ClientIdentity>& sources);
bool mergeClientIdentity2(const ClientIdentity& a, const ClientIdentity& b, ClientIdentity& out);
std::string formatUserAgent(const ClientIdentity& identity);
std::vector<std::string> getAttributionHeaderLines(const std::string& provider,
                                                   const std::string& baseUrl,
                                                   const ClientIdentity& identity);

// ---------------------------------------------------------------------------
// Stream options
// ---------------------------------------------------------------------------

struct StreamOptions {
    bool hasTemperature;
    double temperature;
    bool hasMaxTokens;
    int maxTokens;
    bool hasReasoning;
    std::string reasoning;
    bool hasSessionId;
    std::string sessionId;
    bool hasApiKey;
    std::string apiKey;
    bool hasToolChoice;
    std::string toolChoice;
    bool hasCacheRetention;
    std::string cacheRetention;
    bool hasTransport;
    std::string transport;
    bool hasDisableContinuation;
    bool disableContinuation;
    bool hasMaxRetryDelayMs;
    double maxRetryDelayMs;
    bool hasSamplingParams;
    Json samplingParams;
    bool hasHeaders;
    Json headers;
    bool hasMetadata;
    Json metadata;
    bool hasThinkingBudgets;
    Json thinkingBudgets;
    bool hasIdentity;
    ClientIdentity identity;
    AbortSignalPtr signal;
    // Returning Json() (a null/empty value) means "keep the payload unchanged".
    std::function<Json(const Json&, const Model&)> onPayload;
    std::function<void(const Json&, const Model&)> onResponse;
    std::function<void(const Json&, const Model&)> onProviderStreamEvent;

    StreamOptions();
};

Json messageContentOrText(const std::string& text);
Json imageContentJson(const std::string& data, const std::string& mimeType);

}  // namespace ai
}  // namespace pi

#endif
