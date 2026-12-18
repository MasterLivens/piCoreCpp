#ifndef PI_AGENT_STREAM_FN_HPP
#define PI_AGENT_STREAM_FN_HPP

#include <pi/agent/types.hpp>

namespace pi {
namespace agent {

// Configure the fallback used by Agent and low-level loops when callers omit
// streamFn. Hosts that provide a default model runtime install it here.
void setDefaultStreamFn(const StreamFn& streamFn);
void clearDefaultStreamFn();

// Throws when no default is configured.
StreamFn getDefaultStreamFn();

}  // namespace agent
}  // namespace pi

#endif
