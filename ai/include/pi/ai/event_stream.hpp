#ifndef PI_AI_EVENT_STREAM_HPP
#define PI_AI_EVENT_STREAM_HPP

#include <memory>

#include <pi/ai/types.hpp>

namespace pi {
namespace ai {

// One assistant response as a blocking event queue. A producer (provider
// adapter or proxy reader) pushes events; the consumer calls next() until it
// returns false. Thread-safe and copyable (handles to one shared stream),
// analogous to AssistantMessageEventStream.
class AssistantMessageEventStream {
public:
    AssistantMessageEventStream();
    AssistantMessageEventStream(const AssistantMessageEventStream& other);
    AssistantMessageEventStream& operator=(const AssistantMessageEventStream& other);

    // Ignored after the stream is done. Done/error events also resolve result().
    void push(const AssistantMessageEvent& event);
    void end();
    void end(const AssistantMessage& result);

    // Blocks for the next event. Returns false when the stream is done and drained.
    bool next(AssistantMessageEvent& out);

    // Blocks until the terminal event (or end(result)) and returns the final message.
    AssistantMessage result() const;

    bool done() const;

private:
    struct State;
    std::shared_ptr<State> state_;
};

}  // namespace ai
}  // namespace pi

#endif
