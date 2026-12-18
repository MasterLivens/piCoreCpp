#include <pi/coding/cli.hpp>

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <pi/ai/transcript.hpp>
#include <pi/coding/agent_session.hpp>
#include <pi/coding/models.hpp>
#include <pi/coding/util.hpp>

namespace pi {
namespace coding {

using ai::AssistantMessage;
using ai::Json;
using ai::MessagePtr;
using ai::Model;
using ai::messagesToJson;

namespace {

std::mutex gOutputMutex;

void writeJsonLine(const Json& value) {
    std::lock_guard<std::mutex> lock(gOutputMutex);
    std::cout << value.dump() << "\n";
    std::cout.flush();
}

void writeTextLine(const std::string& text) {
    std::lock_guard<std::mutex> lock(gOutputMutex);
    std::cout << text;
    if (text.empty() || text[text.size() - 1] != '\n') std::cout << "\n";
    std::cout.flush();
}

std::string readAllStdin() {
    std::string out;
    char buffer[4096];
    while (true) {
        const ssize_t n = ::read(0, buffer, sizeof(buffer));
        if (n <= 0) break;
        out.append(buffer, static_cast<size_t>(n));
    }
    return out;
}

struct CliArgs {
    std::string mode;
    bool forcePrint;
    bool noSession;
    std::string provider;
    std::string model;
    std::string api;
    std::string baseUrl;
    std::string apiKey;
    std::string thinking;
    std::string sessionFile;
    std::string sessionDir;
    std::string sessionId;
    std::string sessionName;
    std::string parentSession;
    std::string appendSystemPrompt;
    std::vector<std::string> prompts;
    bool help;
    bool version;

    CliArgs()
        : forcePrint(false),
          noSession(false),
          help(false),
          version(false) {}
};

void printUsage() {
    std::cout <<
        "Usage: pi_cpp [options] [prompt ...]\n"
        "\n"
        "Modes:\n"
        "  -p, --print             Print the final assistant response (text mode)\n"
        "  --mode <text|json|rpc>  Output mode (json emits session events, rpc is JSONL on stdin/stdout)\n"
        "\n"
        "Model:\n"
        "  --provider <name>       Provider name (anthropic, openai, deepseek, ...)\n"
        "  --model <id>            Model id (or provider/model)\n"
        "  --api <api>             API implementation (openai-completions, anthropic-messages)\n"
        "  --base-url <url>        Override the provider base URL\n"
        "  --api-key <key>         API key (else <PROVIDER>_API_KEY)\n"
        "  --thinking <level>      off|minimal|low|medium|high\n"
        "\n"
        "Session:\n"
        "  --no-session            Do not persist the session to disk\n"
        "  --session <file>        Load a specific session JSONL file\n"
        "  --session-dir <dir>     Session directory for new sessions\n"
        "  --session-id <id>       Explicit session id\n"
        "  --parent-session <file> Parent session path recorded in the header\n"
        "  -n, --name <name>       Session display name\n"
        "  --append-system-prompt <text>\n"
        "\n"
        "  -h, --help              Show this help\n"
        "  -v, --version           Show version\n";
}

bool parseArgs(int argc, char** argv, CliArgs& args, std::string& error) {
    bool afterDoubleDash = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (afterDoubleDash) {
            args.prompts.push_back(arg);
            continue;
        }
        if (arg == "--") {
            afterDoubleDash = true;
            continue;
        }
        auto requireValue = [&](const std::string& name, std::string& out) -> bool {
            if (i + 1 >= argc) {
                error = "Missing value for " + name;
                return false;
            }
            out = argv[++i];
            return true;
        };
        if (arg == "-p" || arg == "--print") {
            args.forcePrint = true;
        } else if (arg == "-h" || arg == "--help") {
            args.help = true;
        } else if (arg == "-v" || arg == "--version") {
            args.version = true;
        } else if (arg == "--mode") {
            if (!requireValue(arg, args.mode)) return false;
        } else if (arg == "--provider") {
            if (!requireValue(arg, args.provider)) return false;
        } else if (arg == "--model") {
            if (!requireValue(arg, args.model)) return false;
        } else if (arg == "--api") {
            if (!requireValue(arg, args.api)) return false;
        } else if (arg == "--base-url") {
            if (!requireValue(arg, args.baseUrl)) return false;
        } else if (arg == "--api-key") {
            if (!requireValue(arg, args.apiKey)) return false;
        } else if (arg == "--thinking") {
            if (!requireValue(arg, args.thinking)) return false;
        } else if (arg == "--session") {
            if (!requireValue(arg, args.sessionFile)) return false;
        } else if (arg == "--session-dir") {
            if (!requireValue(arg, args.sessionDir)) return false;
        } else if (arg == "--session-id") {
            if (!requireValue(arg, args.sessionId)) return false;
        } else if (arg == "--parent-session") {
            if (!requireValue(arg, args.parentSession)) return false;
        } else if (arg == "-n" || arg == "--name") {
            if (!requireValue(arg, args.sessionName)) return false;
        } else if (arg == "--append-system-prompt" || arg == "--system-prompt") {
            if (!requireValue(arg, args.appendSystemPrompt)) return false;
        } else if (arg == "--no-session") {
            args.noSession = true;
        } else if (!arg.empty() && arg[0] == '-') {
            error = "Unknown option: " + arg;
            return false;
        } else {
            args.prompts.push_back(arg);
        }
    }
    if (args.mode.empty()) {
        if (args.forcePrint) args.mode = "text";
        else if (!args.prompts.empty()) args.mode = "text";
        else args.mode = "";
    }
    if (!args.mode.empty() && args.mode != "text" && args.mode != "json" &&
        args.mode != "print" && args.mode != "rpc") {
        error = "Invalid mode: " + args.mode;
        return false;
    }
    if (args.mode == "print") args.mode = "text";
    return true;
}

std::string inferProvider(const std::string& model) {
    if (model.compare(0, 7, "claude-") == 0) return "anthropic";
    if (model.compare(0, 9, "deepseek-") == 0) return "deepseek";
    if (model.compare(0, 5, "grok-") == 0) return "xai";
    if (model.compare(0, 7, "mistral") == 0) return "mistral";
    return "openai";
}

std::string defaultModelForProvider(const std::string& provider) {
    if (provider == "anthropic") return "claude-sonnet-4-20250514";
    if (provider == "deepseek") return "deepseek-chat";
    if (provider == "openai") return "gpt-4o";
    return "default";
}

Model resolveCliModel(const CliArgs& args) {
    std::string provider = args.provider;
    std::string modelId = args.model;
    if (!modelId.empty() && modelId.find('/') != std::string::npos && provider.empty()) {
        const size_t slash = modelId.find('/');
        provider = modelId.substr(0, slash);
        modelId = modelId.substr(slash + 1);
    }
    if (provider.empty() && !modelId.empty()) provider = inferProvider(modelId);
    if (provider.empty()) provider = "openai";
    if (modelId.empty()) modelId = defaultModelForProvider(provider);
    return makeModel(provider, modelId, args.api, args.baseUrl);
}

int lastAssistantExitCode(const AgentSession& session) {
    const std::vector<MessagePtr> msgs = session.messages();
    for (size_t i = msgs.size(); i > 0; --i) {
        if (!msgs[i - 1] || msgs[i - 1]->role() != "assistant") continue;
        std::shared_ptr<AssistantMessage> assistant =
            std::dynamic_pointer_cast<AssistantMessage>(msgs[i - 1]);
        if (!assistant) return 0;
        if (assistant->stopReason == "error" || assistant->stopReason == "aborted") return 1;
        return 0;
    }
    return 0;
}

Json responseOk(const Json& id, const std::string& command, bool hasData, const Json& data) {
    Json r = Json::object();
    if (!id.is_null()) r["id"] = id;
    r["type"] = "response";
    r["command"] = command;
    r["success"] = true;
    if (hasData) r["data"] = data;
    return r;
}

Json responseError(const Json& id, const std::string& command, const std::string& message) {
    Json r = Json::object();
    if (!id.is_null()) r["id"] = id;
    r["type"] = "response";
    r["command"] = command;
    r["success"] = false;
    r["error"] = message;
    return r;
}

Json stringField(const Json& obj, const char* key, const std::string& fallback = "") {
    if (!obj.is_object() || obj.find(key) == obj.end() || !obj.at(key).is_string()) return fallback;
    return obj.at(key).get<std::string>();
}

bool hasStringField(const Json& obj, const char* key) {
    return obj.is_object() && obj.find(key) != obj.end() && obj.at(key).is_string();
}

std::string requireString(const Json& obj, const char* key, const std::string& command) {
    if (!hasStringField(obj, key)) throw std::runtime_error(command + ": missing string field '" + key + "'");
    return obj.at(key).get<std::string>();
}

Json runRpcCommand(AgentSession& session, const Json& command,
                   std::vector<std::thread>& workers, bool& stop) {
    const std::string type = stringField(command, "type");
    Json id = nullptr;
    if (command.is_object() && command.find("id") != command.end()) id = command.at("id");
    const std::string cmdName = type.empty() ? std::string("parse") : type;

    try {
        if (type == "prompt") {
            const std::string message =
                command.find("message") != command.end() && command.at("message").is_string()
                    ? command.at("message").get<std::string>()
                    : "";
            Json images = command.find("images") != command.end() && command.at("images").is_array()
                              ? command.at("images")
                              : Json::array();
            const std::string behavior = stringField(command, "streamingBehavior");
            PromptOutcome outcome = session.prompt(message, images, behavior);
            Json data = Json::object();
            data["disposition"] = outcome.disposition;
            return responseOk(id, "prompt", true, data);
        }
        if (type == "steer" || type == "follow_up") {
            const std::string message = requireString(command, "message", type);
            Json images = command.find("images") != command.end() && command.at("images").is_array()
                              ? command.at("images")
                              : Json::array();
            if (type == "steer") session.steerMessage(message, images);
            else session.followUpMessage(message, images);
            Json data = Json::object();
            data["disposition"] = "queued";
            return responseOk(id, type, true, data);
        }
        if (type == "abort") {
            session.abort();
            return responseOk(id, "abort", false, Json());
        }
        if (type == "clear_queue") {
            return responseOk(id, "clear_queue", true, session.clearQueue());
        }
        if (type == "new_session") {
            const std::string parent = stringField(command, "parentSession");
            session.newSession(parent);
            Json data = Json::object();
            data["cancelled"] = false;
            return responseOk(id, "new_session", true, data);
        }
        if (type == "get_state") {
            return responseOk(id, "get_state", true, session.sessionState());
        }
        if (type == "get_messages") {
            Json data = Json::object();
            data["messages"] = messagesToJson(session.messages());
            return responseOk(id, "get_messages", true, data);
        }
        if (type == "set_model") {
            const std::string provider = requireString(command, "provider", type);
            const std::string modelId = requireString(command, "modelId", type);
            if (!session.setModel(provider, modelId)) {
                return responseError(id, "set_model", "Model not found: " + provider + "/" + modelId);
            }
            return responseOk(id, "set_model", true, session.model().toJson());
        }
        if (type == "cycle_model") {
            const std::vector<Model> models = session.availableModels();
            if (models.size() <= 1) return responseOk(id, "cycle_model", true, Json(nullptr));
            size_t current = 0;
            for (size_t i = 0; i < models.size(); ++i) {
                if (models[i].provider == session.model().provider && models[i].id == session.model().id) {
                    current = i;
                    break;
                }
            }
            const Model& next = models[(current + 1) % models.size()];
            session.setModel(next.provider, next.id);
            Json data = Json::object();
            data["model"] = session.model().toJson();
            data["thinkingLevel"] = session.thinkingLevel();
            data["isScoped"] = false;
            return responseOk(id, "cycle_model", true, data);
        }
        if (type == "get_available_models") {
            Json arr = Json::array();
            const std::vector<Model> models = session.availableModels();
            for (size_t i = 0; i < models.size(); ++i) arr.push_back(models[i].toJson());
            Json data = Json::object();
            data["models"] = arr;
            return responseOk(id, "get_available_models", true, data);
        }
        if (type == "set_thinking_level") {
            const std::string level = requireString(command, "level", type);
            session.setThinkingLevel(level);
            return responseOk(id, "set_thinking_level", false, Json());
        }
        if (type == "cycle_thinking_level") {
            const std::string level = session.cycleThinkingLevel();
            if (level.empty()) return responseOk(id, "cycle_thinking_level", true, Json(nullptr));
            Json data = Json::object();
            data["level"] = level;
            return responseOk(id, "cycle_thinking_level", true, data);
        }
        if (type == "get_available_thinking_levels") {
            const std::vector<std::string> levels = session.availableThinkingLevels();
            Json arr = Json::array();
            for (size_t i = 0; i < levels.size(); ++i) arr.push_back(levels[i]);
            Json data = Json::object();
            data["levels"] = arr;
            return responseOk(id, "get_available_thinking_levels", true, data);
        }
        if (type == "set_steering_mode" || type == "set_follow_up_mode") {
            const std::string mode = requireString(command, "mode", type);
            if (type == "set_steering_mode") session.setSteeringModeName(mode);
            else session.setFollowUpModeName(mode);
            return responseOk(id, type, false, Json());
        }
        if (type == "bash") {
            const std::string shellCommand = requireString(command, "command", type);
            const bool exclude = command.is_object() &&
                                 command.value("excludeFromContext", false);
            const std::string commandId = hasStringField(command, "id") ? id.get<std::string>() : std::string();
            workers.push_back(std::thread([&session, shellCommand, exclude, id, commandId]() {
                try {
                    BashOutcome outcome = session.executeBash(shellCommand, exclude, commandId);
                    Json data = Json::object();
                    data["output"] = outcome.output;
                    data["exitCode"] = outcome.hasExitCode ? Json(outcome.exitCode) : Json(nullptr);
                    data["cancelled"] = outcome.cancelled;
                    data["truncated"] = outcome.truncated;
                    writeJsonLine(responseOk(id, "bash", true, data));
                } catch (const std::exception& e) {
                    writeJsonLine(responseError(id, "bash", e.what()));
                }
            }));
            return Json();
        }
        if (type == "abort_bash") {
            session.abortBash();
            return responseOk(id, "abort_bash", false, Json());
        }
        if (type == "get_session_stats") {
            return responseOk(id, "get_session_stats", true, session.sessionStats());
        }
        if (type == "switch_session") {
            const std::string path = requireString(command, "sessionPath", type);
            session.switchSession(path);
            Json data = Json::object();
            data["cancelled"] = false;
            return responseOk(id, "switch_session", true, data);
        }
        if (type == "get_entries") {
            std::vector<Json> entries = session.sessions().entries();
            if (hasStringField(command, "since")) {
                const std::string since = command.at("since").get<std::string>();
                size_t index = entries.size();
                for (size_t i = 0; i < entries.size(); ++i) {
                    if (entries[i].value("id", std::string()) == since) {
                        index = i;
                        break;
                    }
                }
                if (index == entries.size()) {
                    return responseError(id, "get_entries", "Entry not found: " + since);
                }
                entries.erase(entries.begin(), entries.begin() + static_cast<std::ptrdiff_t>(index + 1));
            }
            Json arr = Json::array();
            for (size_t i = 0; i < entries.size(); ++i) arr.push_back(entries[i]);
            Json data = Json::object();
            data["entries"] = arr;
            const std::string leaf = session.sessions().leafId();
            data["leafId"] = leaf.empty() ? Json(nullptr) : Json(leaf);
            return responseOk(id, "get_entries", true, data);
        }
        if (type == "get_tree") {
            Json data = Json::object();
            data["tree"] = session.sessions().tree();
            const std::string leaf = session.sessions().leafId();
            data["leafId"] = leaf.empty() ? Json(nullptr) : Json(leaf);
            return responseOk(id, "get_tree", true, data);
        }
        if (type == "get_last_assistant_text") {
            const std::string text = session.lastAssistantText();
            Json data = Json::object();
            data["text"] = text.empty() ? Json(nullptr) : Json(text);
            return responseOk(id, "get_last_assistant_text", true, data);
        }
        if (type == "set_session_name") {
            const std::string name = trimText(requireString(command, "name", type));
            if (name.empty()) return responseError(id, "set_session_name", "Session name cannot be empty");
            session.setSessionName(name);
            return responseOk(id, "set_session_name", false, Json());
        }
        if (type == "get_fork_messages") {
            return responseOk(id, "get_fork_messages", true, session.forkMessages());
        }
        if (type == "get_commands") {
            Json data = Json::object();
            data["commands"] = Json::array();
            return responseOk(id, "get_commands", true, data);
        }
        if (type == "set_auto_compaction" || type == "set_auto_retry" || type == "abort_retry") {
            return responseOk(id, type, false, Json());
        }
        if (type == "compact") {
            return responseError(id, "compact", "Compaction is not implemented in the C++ port");
        }
        if (type == "export_html") {
            return responseError(id, "export_html", "export_html is not implemented in the C++ port");
        }
        if (type == "fork" || type == "clone") {
            return responseError(id, type, type + " is not implemented in the C++ port");
        }
        return responseError(id, cmdName, "Unknown command: " + type);
    } catch (const std::exception& e) {
        return responseError(id, cmdName, e.what());
    }
}

int runRpc(AgentSession& session) {
    session.setEventSink([](const Json& event) { writeJsonLine(event); });
    std::vector<std::thread> workers;
    bool stop = false;
    std::string buffer;
    char chunk[4096];
    while (!stop) {
        const ssize_t n = ::read(0, chunk, sizeof(chunk));
        if (n <= 0) break;
        buffer.append(chunk, static_cast<size_t>(n));
        while (true) {
            size_t newline = buffer.find('\n');
            if (newline == std::string::npos) break;
            std::string line = buffer.substr(0, newline);
            buffer.erase(0, newline + 1);
            if (!line.empty() && line[line.size() - 1] == '\r') line.erase(line.size() - 1);
            if (trimText(line).empty()) continue;
            Json command = Json::parse(line, nullptr, false);
            if (command.is_discarded() || !command.is_object()) {
                writeJsonLine(responseError(Json(nullptr), "parse",
                                            "Failed to parse command: invalid JSON"));
                continue;
            }
            Json response = runRpcCommand(session, command, workers, stop);
            if (!response.is_null()) writeJsonLine(response);
        }
    }
    // Drain and wait for any in-flight bash commands before exiting.
    session.waitForIdle().wait();
    session.waitForSettle();
    for (size_t i = 0; i < workers.size(); ++i) {
        if (workers[i].joinable()) workers[i].join();
    }
    return 0;
}

int runSingleShot(AgentSession& session, const CliArgs& args, const std::string& mode,
                  const std::vector<std::string>& prompts) {
    if (mode == "json") {
        writeJsonLine(session.sessions().header());
        session.setEventSink([](const Json& event) { writeJsonLine(event); });
    }
    for (size_t i = 0; i < prompts.size(); ++i) {
        PromptOutcome outcome = session.prompt(prompts[i], Json::array(), "");
        outcome.future.get();
        session.waitForSettle();
    }
    if (mode == "text") {
        const std::string text = session.lastAssistantText();
        if (!text.empty()) writeTextLine(text);
    }
    return lastAssistantExitCode(session);
}

int runRpcWithSession(AgentSession& session) { return runRpc(session); }

}  // namespace

int runCli(int argc, char** argv) {
    CliArgs args;
    std::string parseError;
    if (!parseArgs(argc, argv, args, parseError)) {
        std::cerr << parseError << "\n";
        return 2;
    }
    if (args.help) {
        printUsage();
        return 0;
    }
    if (args.version) {
        std::cout << "pi-cpp 1.10.0\n";
        return 0;
    }
    if (args.mode.empty()) {
        std::cerr << "Interactive mode is not implemented in the C++ port. Use -p, --mode json, or "
                     "--mode rpc.\n";
        return 2;
    }
    const std::string mode = args.mode;
    std::vector<std::string> prompts = args.prompts;
    if (mode != "rpc" && prompts.empty()) {
        if (!::isatty(0)) {
            std::string stdinText = readAllStdin();
            if (!stdinText.empty()) prompts.push_back(stdinText);
        }
    }
    if (mode != "rpc" && prompts.empty()) {
        std::cerr << "No prompt given. Pass a prompt argument or use -p.\n";
        return 2;
    }

    AgentSessionOptions options;
    options.cwd = currentDir();
    options.persist = !args.noSession;
    options.customSessionDir = args.sessionDir;
    options.sessionFile = args.sessionFile;
    options.sessionId = args.sessionId;
    options.parentSession = args.parentSession;
    options.thinkingLevel = args.thinking;
    options.appendSystemPrompt = args.appendSystemPrompt;
    options.apiKey = args.apiKey;
    const bool hasModelSelection = !args.provider.empty() || !args.model.empty() ||
                                   !args.api.empty() || !args.baseUrl.empty();
    if (hasModelSelection) {
        options.hasModelOverride = true;
        options.model = resolveCliModel(args);
    }

    try {
        std::unique_ptr<AgentSession> session = AgentSession::create(options);
        if (!args.sessionName.empty()) session->setSessionName(args.sessionName);
        if (mode == "rpc") return runRpc(*session);
        return runSingleShot(*session, args, mode, prompts);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

}  // namespace coding
}  // namespace pi
