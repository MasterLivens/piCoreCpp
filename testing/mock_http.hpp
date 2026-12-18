#ifndef PI_TESTING_MOCK_HTTP_HPP
#define PI_TESTING_MOCK_HTTP_HPP

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace pi_testing {

struct MockResponse {
    int status;
    std::string statusText;
    std::string contentType;
    std::string body;

    MockResponse() : status(200), statusText("OK"), contentType("text/event-stream") {}
};

// Small HTTP server for provider/proxy tests. Accepts connections until stopped,
// calls the handler with the full request text (headers + body), and writes the
// returned response.
class MockHttpServer {
public:
    typedef std::function<MockResponse(const std::string&)> Handler;

    MockHttpServer() : listenFd_(-1), port_(0), stop_(false) {}

    ~MockHttpServer() { stop(); }

    void start(const Handler& handler) {
        handler_ = handler;
        listenFd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(listenFd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr;
        std::memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        ::bind(listenFd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
        ::listen(listenFd_, 16);
        socklen_t len = sizeof(addr);
        getsockname(listenFd_, reinterpret_cast<struct sockaddr*>(&addr), &len);
        port_ = ntohs(addr.sin_port);
        thread_ = std::thread([this]() { loop(); });
    }

    void stop() {
        if (stop_.exchange(true)) return;
        if (thread_.joinable()) thread_.join();
        if (listenFd_ >= 0) {
            ::close(listenFd_);
            listenFd_ = -1;
        }
    }

    std::string baseUrl() const { return "http://127.0.0.1:" + std::to_string(port_); }

    std::string lastRequest() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return lastRequest_;
    }

    std::vector<std::string> requests() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return requests_;
    }

private:
    void loop() {
        while (!stop_.load()) {
            struct pollfd pfd;
            pfd.fd = listenFd_;
            pfd.events = POLLIN;
            pfd.revents = 0;
            const int ready = ::poll(&pfd, 1, 50);
            if (ready <= 0) continue;
            int client = ::accept(listenFd_, NULL, NULL);
            if (client < 0) continue;
            handleClient(client);
            ::close(client);
        }
    }

    void handleClient(int client) {
        std::string request;
        char buffer[4096];
        size_t headerEnd = std::string::npos;
        while (true) {
            ssize_t n = ::recv(client, buffer, sizeof(buffer), 0);
            if (n <= 0) break;
            request.append(buffer, static_cast<size_t>(n));
            headerEnd = request.find("\r\n\r\n");
            if (headerEnd != std::string::npos) break;
        }
        size_t contentLength = 0;
        if (headerEnd != std::string::npos) {
            const std::string lower = request.substr(0, headerEnd);
            size_t pos = lower.find("Content-Length:");
            if (pos == std::string::npos) pos = lower.find("content-length:");
            if (pos != std::string::npos) {
                size_t lineEnd = lower.find("\r\n", pos);
                std::string value = lineEnd == std::string::npos
                                        ? lower.substr(pos + 15)
                                        : lower.substr(pos + 15, lineEnd - pos - 15);
                contentLength = static_cast<size_t>(std::strtoul(value.c_str(), NULL, 10));
            }
            while (request.size() < headerEnd + 4 + contentLength) {
                ssize_t n = ::recv(client, buffer, sizeof(buffer), 0);
                if (n <= 0) break;
                request.append(buffer, static_cast<size_t>(n));
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            lastRequest_ = request;
            requests_.push_back(request);
        }
        MockResponse response = handler_ ? handler_(request) : MockResponse();
        std::string header = "HTTP/1.1 " + std::to_string(response.status) + " " +
                             response.statusText + "\r\nContent-Type: " + response.contentType +
                             "\r\nContent-Length: " + std::to_string(response.body.size()) +
                             "\r\nConnection: close\r\n\r\n";
        std::string payload = header + response.body;
        size_t sent = 0;
        while (sent < payload.size()) {
            ssize_t n = ::send(client, payload.data() + sent, payload.size() - sent, 0);
            if (n <= 0) break;
            sent += static_cast<size_t>(n);
        }
    }

    int listenFd_;
    int port_;
    std::atomic<bool> stop_;
    Handler handler_;
    std::thread thread_;
    mutable std::mutex mutex_;
    std::string lastRequest_;
    std::vector<std::string> requests_;
};

inline std::string requestBody(const std::string& request) {
    size_t pos = request.find("\r\n\r\n");
    return pos == std::string::npos ? std::string() : request.substr(pos + 4);
}

}  // namespace pi_testing

#endif
