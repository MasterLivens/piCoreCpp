#include <pi/ai/http.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <curl/curl.h>

namespace pi {
namespace ai {

namespace {

struct CurlInit {
    CurlInit() { curl_global_init(CURL_GLOBAL_DEFAULT); }
};

void ensureCurlInit() {
    static CurlInit init;
    (void)init;
}

std::string toLower(const std::string& value) {
    std::string out = value;
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] >= 'A' && out[i] <= 'Z') out[i] = static_cast<char>(out[i] - 'A' + 'a');
    }
    return out;
}

struct CurlContext {
    const HttpRequest* request;
    HttpResponse* response;
    std::string errorBuffer;
    bool dataAborted;
    bool headersReported;
    bool onResponseAborted;
};

void parseHeaderLine(const std::string& line, HttpResponse& response) {
    if (line.size() >= 5 && line.compare(0, 5, "HTTP/") == 0) {
        // New status line: reset headers (for redirects / 100-continue).
        response.headers.clear();
        size_t firstSpace = line.find(' ');
        if (firstSpace != std::string::npos) {
            size_t secondSpace = line.find(' ', firstSpace + 1);
            std::string statusStr =
                secondSpace == std::string::npos ? line.substr(firstSpace + 1)
                                                 : line.substr(firstSpace + 1, secondSpace - firstSpace - 1);
            response.status = std::strtol(statusStr.c_str(), NULL, 10);
            if (secondSpace != std::string::npos) {
                response.statusText = line.substr(secondSpace + 1);
            } else {
                response.statusText = "";
            }
        }
        return;
    }
    size_t colon = line.find(':');
    if (colon == std::string::npos) return;
    std::string name = line.substr(0, colon);
    std::string value = line.substr(colon + 1);
    size_t start = 0;
    while (start < value.size() && (value[start] == ' ' || value[start] == '\t')) ++start;
    value = value.substr(start);
    response.headers.push_back(std::make_pair(name, value));
}

size_t writeCallback(char* ptr, size_t size, size_t nmemb, void* userdata) {
    CurlContext* ctx = static_cast<CurlContext*>(userdata);
    const size_t total = size * nmemb;
    if (ctx->request->onData) {
        if (!ctx->request->onData(ptr, total)) {
            ctx->dataAborted = true;
            return 0;
        }
    } else {
        ctx->response->body.append(ptr, total);
    }
    return total;
}

size_t headerCallback(char* buffer, size_t size, size_t nitems, void* userdata) {
    CurlContext* ctx = static_cast<CurlContext*>(userdata);
    const size_t total = size * nitems;
    std::string line(buffer, total);
    while (!line.empty() && (line[line.size() - 1] == '\n' || line[line.size() - 1] == '\r')) {
        line.erase(line.size() - 1);
    }
    if (line.empty()) {
        if (!ctx->headersReported) {
            ctx->headersReported = true;
            if (ctx->request->onResponse) {
                if (!ctx->request->onResponse(ctx->response->headers)) {
                    ctx->onResponseAborted = true;
                    return 0;
                }
            }
        }
        return total;
    }
    parseHeaderLine(line, *ctx->response);
    return total;
}

int progressCallback(void* userdata, curl_off_t dltotal, curl_off_t dlnow, curl_off_t ultotal,
                     curl_off_t ulnow) {
    (void)dltotal;
    (void)dlnow;
    (void)ultotal;
    (void)ulnow;
    CurlContext* ctx = static_cast<CurlContext*>(userdata);
    if (ctx->request->signal && ctx->request->signal->aborted()) return 1;
    return 0;
}

}  // namespace

std::string HttpResponse::header(const std::string& name) const {
    const std::string wanted = toLower(name);
    for (size_t i = 0; i < headers.size(); ++i) {
        if (toLower(headers[i].first) == wanted) return headers[i].second;
    }
    return "";
}

bool httpPerform(const HttpRequest& request, HttpResponse& response, std::string& errorMessage) {
    ensureCurlInit();
    errorMessage.clear();
    response = HttpResponse();
    if (request.signal && request.signal->aborted()) {
        errorMessage = "Request aborted by user";
        return false;
    }

    CURL* curl = curl_easy_init();
    if (!curl) {
        errorMessage = "Failed to initialize HTTP client";
        return false;
    }

    CurlContext ctx;
    ctx.request = &request;
    ctx.response = &response;
    ctx.dataAborted = false;
    ctx.headersReported = false;
    ctx.onResponseAborted = false;
    ctx.errorBuffer.resize(CURL_ERROR_SIZE + 1, '\0');

    struct curl_slist* headerList = NULL;
    for (size_t i = 0; i < request.headers.size(); ++i) {
        const std::string line = request.headers[i].first + ": " + request.headers[i].second;
        headerList = curl_slist_append(headerList, line.c_str());
    }
    if (headerList) curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headerList);

    curl_easy_setopt(curl, CURLOPT_URL, request.url.c_str());
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");  // let libcurl decode gzip etc.
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, &ctx.errorBuffer[0]);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, writeCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &ctx);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, headerCallback);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &ctx);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, progressCallback);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &ctx);

    if (request.method == "POST") {
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        if (request.hasBody) {
            curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request.body.c_str());
            curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(request.body.size()));
        }
    } else if (request.method == "PUT") {
        curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, "PUT");
        if (request.hasBody) {
            curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request.body.c_str());
            curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(request.body.size()));
        }
    } else if (request.method != "GET") {
        curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, request.method.c_str());
        if (request.hasBody) {
            curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request.body.c_str());
            curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(request.body.size()));
        }
    }

    const CURLcode code = curl_easy_perform(curl);
    if (code == CURLE_OK) {
        long status = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
        response.status = status;
    } else if (request.signal && request.signal->aborted()) {
        errorMessage = "Request aborted by user";
    } else if (ctx.dataAborted) {
        errorMessage = "Response body handling aborted";
    } else if (ctx.onResponseAborted) {
        errorMessage = "Response handling aborted";
    } else {
        errorMessage = ctx.errorBuffer.empty() ? curl_easy_strerror(code) : &ctx.errorBuffer[0];
    }

    if (headerList) curl_slist_free_all(headerList);
    curl_easy_cleanup(curl);
    return code == CURLE_OK;
}

}  // namespace ai
}  // namespace pi
