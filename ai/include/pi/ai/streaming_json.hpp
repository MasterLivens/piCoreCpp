#ifndef PI_AI_STREAMING_JSON_HPP
#define PI_AI_STREAMING_JSON_HPP

#include <memory>
#include <string>

#include <pi/ai/types.hpp>

namespace pi {
namespace ai {

// Incremental parsing of the JSON text a model streams as tool-call arguments.
// The parser accepts an incomplete document at any point and snapshot()
// returns the best partial value built so far. finish() reports malformed
// complete text the way parseToolCallArguments() does: arguments stay {} and
// argumentsError describes the problem.
class StreamingJsonParser {
public:
    StreamingJsonParser();
    StreamingJsonParser(const StreamingJsonParser& other);
    StreamingJsonParser& operator=(const StreamingJsonParser& other);
    ~StreamingJsonParser();

    // Appends text to the input.
    void append(const std::string& delta);

    // The partial value built from the text so far.
    Json snapshot() const;

    // The complete raw text received.
    const std::string& text() const { return text_; }

    // Full parse of the complete text into a ToolCall's arguments/argumentsError.
    void finish(ToolCall& out) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string text_;
};

// Arguments of one streaming tool call: raw text for the final parse, and the
// partial snapshot in between. Mirrors ToolCallArgumentsStream.
class ToolCallArgumentsStream {
public:
    ToolCallArgumentsStream();

    const std::string& text() const { return parser_.text(); }

    // Appends a delta and returns the partial arguments object.
    Json append(const std::string& delta);

    struct ReplaceResult {
        bool hasDelta;
        std::string delta;
        Json arguments;
    };

    // Takes the provider's complete argument text. When it continues the text
    // so far the missing piece is returned as `delta`; otherwise parsing starts
    // over with `text`.
    ReplaceResult replace(const std::string& text);

    // Final arguments and optional error.
    void finish(ToolCall& out) const;

private:
    Json partialArguments() const;

    StreamingJsonParser parser_;
    Json arguments_;
};

}  // namespace ai
}  // namespace pi

#endif
