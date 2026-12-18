#include <pi/ai/event_stream.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>

namespace pi {
namespace ai {

struct AssistantMessageEventStream::State {
    mutable std::mutex mutex;
    mutable std::condition_variable cv;
    std::deque<AssistantMessageEvent> queue;
    bool done;
    bool hasResult;
    AssistantMessage resultValue;
    int64_t startedAtMs;
    std::chrono::steady_clock::time_point startedAtMonotonic;

    State()
        : done(false),
          hasResult(false),
          resultValue(),
          startedAtMs(nowMillis()),
          startedAtMonotonic(std::chrono::steady_clock::now()) {}

    void timeMessage(AssistantMessage& message, bool wasDone) {
        if (wasDone || message.hasDurationMs || message.timestamp < startedAtMs) return;
        const std::chrono::steady_clock::duration elapsed =
            std::chrono::steady_clock::now() - startedAtMonotonic;
        const double ms =
            std::chrono::duration_cast<std::chrono::duration<double, std::milli> >(elapsed).count();
        message.hasDurationMs = true;
        message.durationMs = std::max(0.0, std::round(ms));
    }
};

AssistantMessageEventStream::AssistantMessageEventStream() : state_(new State()) {}

AssistantMessageEventStream::AssistantMessageEventStream(const AssistantMessageEventStream& other)
    : state_(other.state_) {}

AssistantMessageEventStream& AssistantMessageEventStream::operator=(
    const AssistantMessageEventStream& other) {
    state_ = other.state_;
    return *this;
}

void AssistantMessageEventStream::push(const AssistantMessageEvent& event) {
    State& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.done) return;
    if (event.type == AssistantMessageEvent::Type::Done && event.message) {
        s.timeMessage(*event.message, false);
        s.resultValue = *event.message;
        s.hasResult = true;
        s.done = true;
    } else if (event.type == AssistantMessageEvent::Type::Error && event.error) {
        s.timeMessage(*event.error, false);
        s.resultValue = *event.error;
        s.hasResult = true;
        s.done = true;
    } else if (event.type == AssistantMessageEvent::Type::Done ||
               event.type == AssistantMessageEvent::Type::Error) {
        s.done = true;
    }
    s.queue.push_back(event);
    s.cv.notify_all();
}

void AssistantMessageEventStream::end() {
    State& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    s.done = true;
    s.cv.notify_all();
}

void AssistantMessageEventStream::end(const AssistantMessage& result) {
    State& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    AssistantMessage copy = result;
    s.timeMessage(copy, s.done);
    s.resultValue = copy;
    s.hasResult = true;
    s.done = true;
    s.cv.notify_all();
}

bool AssistantMessageEventStream::next(AssistantMessageEvent& out) {
    State& s = *state_;
    std::unique_lock<std::mutex> lock(s.mutex);
    while (s.queue.empty() && !s.done) {
        s.cv.wait(lock);
    }
    if (s.queue.empty()) return false;
    out = s.queue.front();
    s.queue.pop_front();
    return true;
}

AssistantMessage AssistantMessageEventStream::result() const {
    State& s = *state_;
    std::unique_lock<std::mutex> lock(s.mutex);
    while (!s.hasResult && !s.done) {
        s.cv.wait(lock);
    }
    return s.resultValue;
}

bool AssistantMessageEventStream::done() const {
    State& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.done;
}

}  // namespace ai
}  // namespace pi
