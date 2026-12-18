#ifndef PI_AGENT_PROXY_HPP
#define PI_AGENT_PROXY_HPP

#include <string>

#include <pi/agent/types.hpp>

namespace pi {
namespace agent {

// Proxy stream function options: serializable stream options plus the proxy
// endpoint and auth token.
struct ProxyStreamOptions : public StreamOptions {
    std::string authToken;
    std::string proxyUrl;

    ProxyStreamOptions();
};

// Stream function that proxies through a server that manages provider auth.
// The server strips the `partial` field from delta events to reduce bandwidth;
// the partial message is reconstructed client-side. Returns immediately; a
// worker thread reads the SSE response and pushes into the returned stream.
AssistantMessageEventStream streamProxy(const Model& model,
                                        const ai::TranscriptContext& context,
                                        const ProxyStreamOptions& options);

}  // namespace agent
}  // namespace pi

#endif
