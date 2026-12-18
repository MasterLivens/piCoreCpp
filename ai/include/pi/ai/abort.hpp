#ifndef PI_AI_ABORT_HPP
#define PI_AI_ABORT_HPP

#include <chrono>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace pi {
namespace ai {

// Thread-safe equivalent of AbortController/AbortSignal. Callbacks run on the
// thread that calls abort(), never while the internal lock is held.
class AbortSignal {
public:
    typedef std::function<void()> Listener;

    static std::shared_ptr<AbortSignal> create() {
        return std::shared_ptr<AbortSignal>(new AbortSignal());
    }

    bool aborted() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return aborted_;
    }

    void abort() {
        std::vector<std::pair<uint64_t, Listener> > listeners;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (aborted_) return;
            aborted_ = true;
            listeners.swap(listeners_);
        }
        cv_.notify_all();
        for (size_t i = 0; i < listeners.size(); ++i) {
            listeners[i].second();
        }
    }

    // Registers a callback for the abort transition. If already aborted the
    // callback is invoked immediately (outside the lock).
    uint64_t addEventListener(const Listener& listener) {
        uint64_t id = 0;
        bool runNow = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (aborted_) {
                runNow = true;
            } else {
                id = nextId_++;
                listeners_.push_back(std::make_pair(id, listener));
            }
        }
        if (runNow) listener();
        return id;
    }

    void removeEventListener(uint64_t id) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t i = 0; i < listeners_.size(); ++i) {
            if (listeners_[i].first == id) {
                listeners_.erase(listeners_.begin() + static_cast<std::ptrdiff_t>(i));
                return;
            }
        }
    }

    // Blocks until aborted or the timeout elapses. Returns aborted().
    bool waitFor(int timeoutMs) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!aborted_) {
            cv_.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                         [this]() { return aborted_; });
        }
        return aborted_;
    }

private:
    AbortSignal() : aborted_(false), nextId_(1) {}

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool aborted_;
    uint64_t nextId_;
    std::vector<std::pair<uint64_t, Listener> > listeners_;
};

typedef std::shared_ptr<AbortSignal> AbortSignalPtr;

}  // namespace ai
}  // namespace pi

#endif
