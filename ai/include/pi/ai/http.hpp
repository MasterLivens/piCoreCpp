#ifndef PI_AI_HTTP_HPP
#define PI_AI_HTTP_HPP

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <pi/ai/abort.hpp>

namespace pi {
namespace ai {

// Minimal blocking HTTP client over libcurl. Provider adapters and the proxy
// stream function use it on their own worker thread; onData streams the body
// incrementally (used for SSE).
struct HttpRequest {
    std::string method;
    std::string url;
    std::vector<std::pair<std::string, std::string> > headers;
    bool hasBody;
    std::string body;
    AbortSignalPtr signal;
    // Called once the response headers have been received. Return false to abort.
    std::function<bool(const std::vector<std::pair<std::string, std::string> >&)> onResponse;
    // Called for each body chunk. Return false to abort. When unset, the body
    // is accumulated into HttpResponse::body.
    std::function<bool(const char*, size_t)> onData;

    HttpRequest() : method("GET"), hasBody(false) {}
};

struct HttpResponse {
    long status;
    std::string statusText;
    std::vector<std::pair<std::string, std::string> > headers;
    std::string body;

    HttpResponse() : status(0) {}

    std::string header(const std::string& name) const;
};

// Performs the request. Returns false and sets errorMessage on transport
// failure (including abort); an HTTP error status still returns true so the
// caller can read the status and body.
bool httpPerform(const HttpRequest& request, HttpResponse& response, std::string& errorMessage);

}  // namespace ai
}  // namespace pi

#endif
