#include "test_harness.hpp"
#include "mock_http.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <pi/ai/types.hpp>
#include <pi/coding/util.hpp>

using namespace pi::ai;
using namespace pi::coding;
using namespace pi_testing;

namespace {

std::string makeTempDir() {
    char tmpl[] = "/tmp/pi_cpp_cli_test_XXXXXX";
    char* dir = ::mkdtemp(tmpl);
    return dir ? std::string(dir) : std::string();
}

void removeAll(const std::string& path) {
    if (!pathExists(path)) return;
    if (isDirectory(path)) {
        std::vector<std::string> names = listDir(path, NULL);
        for (size_t i = 0; i < names.size(); ++i) removeAll(joinPath(path, names[i]));
        ::rmdir(path.c_str());
    } else {
        ::unlink(path.c_str());
    }
}

class ChildProcess {
public:
    ChildProcess() : pid_(-1), inFd_(-1), outFd_(-1), errFd_(-1), exited_(false), exitCode_(-1) {}
    ~ChildProcess() {
        if (inFd_ >= 0) ::close(inFd_);
        if (outFd_ >= 0) ::close(outFd_);
        if (errFd_ >= 0) ::close(errFd_);
        if (!exited_ && pid_ > 0) {
            ::kill(pid_, SIGKILL);
            int status = 0;
            ::waitpid(pid_, &status, 0);
        }
        if (errThread_.joinable()) errThread_.join();
    }

    bool start(const std::vector<std::string>& args, const std::string& cwd) {
        int inPipe[2], outPipe[2], errPipe[2];
        if (::pipe(inPipe) != 0) return false;
        if (::pipe(outPipe) != 0) return false;
        if (::pipe(errPipe) != 0) return false;
        pid_ = ::fork();
        if (pid_ < 0) return false;
        if (pid_ == 0) {
            ::dup2(inPipe[0], 0);
            ::dup2(outPipe[1], 1);
            ::dup2(errPipe[1], 2);
            ::close(inPipe[0]);
            ::close(inPipe[1]);
            ::close(outPipe[0]);
            ::close(outPipe[1]);
            ::close(errPipe[0]);
            ::close(errPipe[1]);
            if (!cwd.empty()) {
                if (::chdir(cwd.c_str()) != 0) _exit(126);
            }
            std::vector<char*> argv;
            for (size_t i = 0; i < args.size(); ++i) {
                argv.push_back(const_cast<char*>(args[i].c_str()));
            }
            argv.push_back(NULL);
            ::execv(argv[0], &argv[0]);
            _exit(127);
        }
        ::close(inPipe[0]);
        ::close(outPipe[1]);
        ::close(errPipe[1]);
        inFd_ = inPipe[1];
        outFd_ = outPipe[0];
        errFd_ = errPipe[0];
        int flags = ::fcntl(outFd_, F_GETFL, 0);
        ::fcntl(outFd_, F_SETFL, flags | O_NONBLOCK);
        errThread_ = std::thread([this]() {
            char buffer[1024];
            while (true) {
                ssize_t n = ::read(errFd_, buffer, sizeof(buffer));
                if (n <= 0) break;
                stderr_.append(buffer, static_cast<size_t>(n));
            }
        });
        return true;
    }

    void writeLine(const std::string& line) {
        std::string data = line + "\n";
        size_t sent = 0;
        while (sent < data.size()) {
            ssize_t n = ::write(inFd_, data.data() + sent, data.size() - sent);
            if (n <= 0) break;
            sent += static_cast<size_t>(n);
        }
    }

    void closeStdin() {
        if (inFd_ >= 0) {
            ::close(inFd_);
            inFd_ = -1;
        }
    }

    bool readLine(std::string& line, int timeoutMs) {
        using namespace std::chrono;
        const steady_clock::time_point deadline =
            steady_clock::now() + milliseconds(timeoutMs);
        while (true) {
            size_t newline = buffer_.find('\n');
            if (newline != std::string::npos) {
                line = buffer_.substr(0, newline);
                buffer_.erase(0, newline + 1);
                if (!line.empty() && line[line.size() - 1] == '\r') line.erase(line.size() - 1);
                return true;
            }
            const long long remaining =
                duration_cast<milliseconds>(deadline - steady_clock::now()).count();
            if (remaining <= 0) return false;
            struct pollfd pfd;
            pfd.fd = outFd_;
            pfd.events = POLLIN;
            pfd.revents = 0;
            const int ready = ::poll(&pfd, 1, static_cast<int>(remaining));
            if (ready <= 0) continue;
            char chunk[4096];
            const ssize_t n = ::read(outFd_, chunk, sizeof(chunk));
            if (n > 0) {
                buffer_.append(chunk, static_cast<size_t>(n));
            } else if (n == 0) {
                return false;
            } else {
                if (errno != EAGAIN && errno != EINTR) return false;
            }
        }
    }

    int waitForExit(int timeoutMs) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        while (std::chrono::steady_clock::now() < deadline) {
            int status = 0;
            pid_t result = ::waitpid(pid_, &status, WNOHANG);
            if (result == pid_) {
                exited_ = true;
                exitCode_ = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
                return exitCode_;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return -1;
    }

    std::string stderrText() const { return stderr_; }

private:
    pid_t pid_;
    int inFd_;
    int outFd_;
    int errFd_;
    bool exited_;
    int exitCode_;
    std::string buffer_;
    std::string stderr_;
    std::thread errThread_;
};

std::string sseLine(const Json& event) { return "data: " + event.dump() + "\n\n"; }

std::string openAiTextSse(const std::string& text) {
    std::string body;
    Json chunk = Json::object();
    Json choice = Json::object();
    choice["index"] = 0;
    Json delta = Json::object();
    delta["role"] = "assistant";
    delta["content"] = text;
    choice["delta"] = delta;
    choice["finish_reason"] = nullptr;
    Json choices = Json::array();
    choices.push_back(choice);
    chunk["choices"] = choices;
    body += sseLine(chunk);

    Json finish = Json::object();
    Json finishChoice = Json::object();
    finishChoice["index"] = 0;
    finishChoice["delta"] = Json::object();
    finishChoice["finish_reason"] = "stop";
    Json finishChoices = Json::array();
    finishChoices.push_back(finishChoice);
    finish["choices"] = finishChoices;
    Json usage = Json::object();
    usage["prompt_tokens"] = 10;
    usage["completion_tokens"] = 2;
    usage["total_tokens"] = 12;
    finish["usage"] = usage;
    body += sseLine(finish);
    body += "data: [DONE]\n\n";
    return body;
}

std::vector<std::string> baseArgs(const MockHttpServer& server) {
    std::vector<std::string> args;
    args.push_back(PI_CPP_BIN);
    args.push_back("--no-session");
    args.push_back("--provider");
    args.push_back("openai");
    args.push_back("--model");
    args.push_back("mock");
    args.push_back("--api");
    args.push_back("openai-completions");
    args.push_back("--base-url");
    args.push_back(server.baseUrl());
    args.push_back("--api-key");
    args.push_back("test-key");
    return args;
}

Json parseLine(const std::string& line) {
    Json parsed = Json::parse(line, nullptr, false);
    if (parsed.is_discarded()) return Json();
    return parsed;
}

}  // namespace

TEST(cli_print_text_mode) {
    ::signal(SIGPIPE, SIG_IGN);
    const std::string temp = makeTempDir();
    MockHttpServer server;
    std::string body = openAiTextSse("Hello from server");
    server.start([body](const std::string&) {
        MockResponse r;
        r.body = body;
        return r;
    });

    std::vector<std::string> args = baseArgs(server);
    args.push_back("-p");
    args.push_back("hi");
    ChildProcess child;
    CHECK(child.start(args, temp));
    int code = child.waitForExit(10000);
    CHECK_EQ(code, 0);
    std::string out;
    std::string line;
    while (child.readLine(line, 50)) out += line + "\n";
    CHECK(out.find("Hello from server") != std::string::npos);
    CHECK(server.lastRequest().find("Authorization: Bearer test-key") != std::string::npos);
    removeAll(temp);
    server.stop();
}

TEST(cli_json_mode_header_and_events) {
    ::signal(SIGPIPE, SIG_IGN);
    const std::string temp = makeTempDir();
    MockHttpServer server;
    std::string body = openAiTextSse("JSON reply");
    server.start([body](const std::string&) {
        MockResponse r;
        r.body = body;
        return r;
    });

    std::vector<std::string> args = baseArgs(server);
    args.push_back("--mode");
    args.push_back("json");
    args.push_back("hi");
    ChildProcess child;
    CHECK(child.start(args, temp));
    int code = child.waitForExit(10000);
    CHECK_EQ(code, 0);
    std::string line;
    std::vector<Json> records;
    while (child.readLine(line, 50)) {
        Json parsed = parseLine(line);
        if (!parsed.is_null()) records.push_back(parsed);
    }
    CHECK(records.size() >= 6u);
    if (!records.empty()) {
        CHECK_EQ(records[0].value("type", std::string()), "session");
        CHECK_EQ(records[0].value("version", 0), 3);
        CHECK(records[0].find("id") != records[0].end());
        CHECK(records[0].find("cwd") != records[0].end());
    }
    bool sawMessageUpdate = false;
    bool sawMessageEnd = false;
    bool sawAgentSettled = false;
    for (size_t i = 0; i < records.size(); ++i) {
        const std::string type = records[i].value("type", std::string());
        if (type == "message_update") {
            sawMessageUpdate = true;
            Json delta = records[i]["assistantMessageEvent"];
            CHECK(delta.find("partial") == delta.end());
        }
        if (type == "message_end") {
            Json message = records[i]["message"];
            if (message.value("role", std::string()) == "assistant") {
                sawMessageEnd = true;
                CHECK_EQ(message["content"][0]["text"], Json("JSON reply"));
            }
        }
        if (type == "agent_settled") {
            sawAgentSettled = true;
            CHECK_EQ(records[i]["aborted"], Json(false));
        }
    }
    CHECK(sawMessageUpdate);
    CHECK(sawMessageEnd);
    CHECK(sawAgentSettled);
    CHECK_EQ(records.back().value("type", std::string()), "agent_settled");
    removeAll(temp);
    server.stop();
}

TEST(cli_rpc_protocol) {
    ::signal(SIGPIPE, SIG_IGN);
    const std::string temp = makeTempDir();
    MockHttpServer server;
    std::string body = openAiTextSse("RPC reply");
    server.start([body](const std::string&) {
        MockResponse r;
        r.body = body;
        return r;
    });

    std::vector<std::string> args = baseArgs(server);
    args.push_back("--mode");
    args.push_back("rpc");
    ChildProcess child;
    CHECK(child.start(args, temp));

    // Helper: send a command and read until its response arrives, collecting events.
    auto readUntilResponse = [&child](const std::string& id, Json& response,
                                      std::vector<Json>& events) -> bool {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(10000);
        while (std::chrono::steady_clock::now() < deadline) {
            std::string line;
            if (!child.readLine(line, 100)) continue;
            Json record = parseLine(line);
            if (record.is_null() || !record.is_object()) continue;
            if (record.value("type", std::string()) == "response" &&
                record.find("id") != record.end() && record.at("id").is_string() &&
                record.at("id").get<std::string>() == id) {
                response = record;
                return true;
            }
            events.push_back(record);
        }
        return false;
    };

    // get_state
    child.writeLine("{\"id\":\"r1\",\"type\":\"get_state\"}");
    Json response = Json();
    std::vector<Json> events;
    CHECK(readUntilResponse("r1", response, events));
    CHECK_EQ(response["success"], Json(true));
    CHECK_EQ(response["command"], Json("get_state"));
    CHECK_EQ(response["data"]["model"]["id"], Json("mock"));
    CHECK_EQ(response["data"]["isStreaming"], Json(false));
    CHECK_EQ(response["data"]["steeringMode"], Json("one-at-a-time"));
    CHECK_EQ(response["data"]["messageCount"], Json(1));

    // get_available_models
    child.writeLine("{\"id\":\"r2\",\"type\":\"get_available_models\"}");
    CHECK(readUntilResponse("r2", response, events));
    CHECK_EQ(response["success"], Json(true));
    CHECK(response["data"]["models"].is_array() && response["data"]["models"].size() >= 1u);
    CHECK_EQ(response["data"]["models"][0]["provider"], Json("openai"));

    // get_available_thinking_levels + invalid set
    child.writeLine("{\"id\":\"r3\",\"type\":\"get_available_thinking_levels\"}");
    CHECK(readUntilResponse("r3", response, events));
    CHECK_EQ(response["data"]["levels"].size(), 1u);
    CHECK_EQ(response["data"]["levels"][0], Json("off"));
    child.writeLine("{\"id\":\"r4\",\"type\":\"set_thinking_level\",\"level\":\"high\"}");
    CHECK(readUntilResponse("r4", response, events));
    CHECK_EQ(response["success"], Json(false));
    CHECK(response["error"].is_string());

    // queue mode
    child.writeLine("{\"id\":\"r5\",\"type\":\"set_steering_mode\",\"mode\":\"all\"}");
    CHECK(readUntilResponse("r5", response, events));
    CHECK_EQ(response["success"], Json(true));
    child.writeLine("{\"id\":\"r6\",\"type\":\"get_state\"}");
    CHECK(readUntilResponse("r6", response, events));
    CHECK_EQ(response["data"]["steeringMode"], Json("all"));

    // prompt: response first, then events until agent_settled
    child.writeLine("{\"id\":\"r7\",\"type\":\"prompt\",\"message\":\"hello rpc\"}");
    events.clear();
    CHECK(readUntilResponse("r7", response, events));
    CHECK_EQ(response["success"], Json(true));
    CHECK_EQ(response["data"]["disposition"], Json("started"));
    bool sawSettled = false;
    bool sawUpdate = false;
    bool sawAssistantEnd = false;
    const auto promptDeadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(10000);
    while (!sawSettled && std::chrono::steady_clock::now() < promptDeadline) {
        std::string line;
        if (!child.readLine(line, 100)) continue;
        Json record = parseLine(line);
        if (record.is_null() || !record.is_object()) continue;
        const std::string type = record.value("type", std::string());
        if (type == "message_update") {
            sawUpdate = true;
            CHECK(record.find("usage") != record.end());
            Json delta = record["assistantMessageEvent"];
            CHECK(delta.find("partial") == delta.end());
        }
        if (type == "message_end" && record["message"].value("role", std::string()) == "assistant") {
            sawAssistantEnd = true;
            CHECK_EQ(record["message"]["content"][0]["text"], Json("RPC reply"));
        }
        if (type == "agent_settled") {
            sawSettled = true;
            CHECK_EQ(record["aborted"], Json(false));
        }
    }
    CHECK(sawUpdate);
    CHECK(sawAssistantEnd);
    CHECK(sawSettled);

    // get_messages
    child.writeLine("{\"id\":\"r8\",\"type\":\"get_messages\"}");
    CHECK(readUntilResponse("r8", response, events));
    CHECK_EQ(response["success"], Json(true));
    CHECK(response["data"]["messages"].is_array());
    CHECK(response["data"]["messages"].size() == 3u);
    if (response["data"]["messages"].size() == 3u) {
        CHECK_EQ(response["data"]["messages"][0]["role"], Json("system"));
        CHECK_EQ(response["data"]["messages"][1]["role"], Json("user"));
        CHECK_EQ(response["data"]["messages"][2]["role"], Json("assistant"));
    }

    // get_last_assistant_text
    child.writeLine("{\"id\":\"r9\",\"type\":\"get_last_assistant_text\"}");
    CHECK(readUntilResponse("r9", response, events));
    CHECK_EQ(response["data"]["text"], Json("RPC reply"));

    // bash command (streams update event then response)
    child.writeLine("{\"id\":\"r10\",\"type\":\"bash\",\"command\":\"echo rpc-bash\"}");
    bool sawBashResponse = false;
    bool sawBashUpdate = false;
    const auto bashDeadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(10000);
    while (!sawBashResponse && std::chrono::steady_clock::now() < bashDeadline) {
        std::string line;
        if (!child.readLine(line, 100)) continue;
        Json record = parseLine(line);
        if (record.is_null() || !record.is_object()) continue;
        if (record.value("type", std::string()) == "bash_execution_update" &&
            record.find("id") != record.end() && record.at("id") == Json("r10") &&
            record.value("delta", std::string()).find("rpc-bash") != std::string::npos) {
            sawBashUpdate = true;
        }
        if (record.value("type", std::string()) == "response" &&
            record.value("command", std::string()) == "bash") {
            sawBashResponse = true;
            CHECK_EQ(record["success"], Json(true));
            CHECK(record["data"]["output"].get<std::string>().find("rpc-bash") != std::string::npos);
            CHECK_EQ(record["data"]["exitCode"], Json(0));
        }
    }
    CHECK(sawBashUpdate);
    CHECK(sawBashResponse);

    // session name + set_model error + get_entries
    child.writeLine("{\"id\":\"r11\",\"type\":\"set_session_name\",\"name\":\"named\"}");
    CHECK(readUntilResponse("r11", response, events));
    CHECK_EQ(response["success"], Json(true));
    child.writeLine("{\"id\":\"r12\",\"type\":\"get_state\"}");
    CHECK(readUntilResponse("r12", response, events));
    CHECK_EQ(response["data"]["sessionName"], Json("named"));
    child.writeLine("{\"id\":\"r13\",\"type\":\"set_model\",\"provider\":\"openai\",\"modelId\":\"missing\"}");
    CHECK(readUntilResponse("r13", response, events));
    CHECK_EQ(response["success"], Json(false));
    CHECK(response["error"].get<std::string>().find("Model not found") != std::string::npos);
    child.writeLine("{\"id\":\"r14\",\"type\":\"get_entries\"}");
    CHECK(readUntilResponse("r14", response, events));
    CHECK_EQ(response["success"], Json(true));
    CHECK(response["data"]["entries"].is_array());
    CHECK(response["data"]["entries"].size() >= 3u);
    CHECK(response["data"]["leafId"].is_string());

    // malformed command line
    child.writeLine("not json");
    bool sawParseError = false;
    const auto parseDeadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
    while (!sawParseError && std::chrono::steady_clock::now() < parseDeadline) {
        std::string line;
        if (!child.readLine(line, 100)) continue;
        Json record = parseLine(line);
        if (record.is_null() || !record.is_object()) continue;
        if (record.value("type", std::string()) == "response" &&
            record.value("command", std::string()) == "parse" && record["success"] == Json(false)) {
            sawParseError = true;
        }
    }
    CHECK(sawParseError);

    child.closeStdin();
    int code = child.waitForExit(10000);
    CHECK_EQ(code, 0);
    removeAll(temp);
    server.stop();
}
