#include <pi/agent/stream_fn.hpp>

#include <mutex>
#include <stdexcept>

namespace pi {
namespace agent {

namespace {

std::mutex gDefaultStreamFnMutex;
StreamFn gDefaultStreamFn;
bool gHasDefaultStreamFn = false;

}  // namespace

void setDefaultStreamFn(const StreamFn& streamFn) {
    std::lock_guard<std::mutex> lock(gDefaultStreamFnMutex);
    gDefaultStreamFn = streamFn;
    gHasDefaultStreamFn = true;
}

void clearDefaultStreamFn() {
    std::lock_guard<std::mutex> lock(gDefaultStreamFnMutex);
    gDefaultStreamFn = StreamFn();
    gHasDefaultStreamFn = false;
}

StreamFn getDefaultStreamFn() {
    std::lock_guard<std::mutex> lock(gDefaultStreamFnMutex);
    if (!gHasDefaultStreamFn) {
        throw std::runtime_error(
            "No default stream function configured. Pass streamFn explicitly or call "
            "setDefaultStreamFn().");
    }
    return gDefaultStreamFn;
}

}  // namespace agent
}  // namespace pi
