#include "helpers.hpp"
#include "test_harness.hpp"

#include <pi/agent/stream_fn.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

using namespace pi::agent;
using namespace pi::ai;
using namespace pi_test_helpers;

namespace {

AgentTool createTool(const std::string& name) {
    AgentTool tool;
    tool.name = name;
    tool.label = name;
    tool.description = name + " tool";
    tool.parameters = objectSchema();
    tool.execute = [name](const std::string&, const Json&, AbortSignalPtr, ToolUpdateFn) {
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText("ran " + name));
        result.hasDetails = true;
        result.details = Json::object();
        return result;
    };
    return tool;
}

bool waitOk(const std::shared_future<void>& future) {
    try {
        future.get();
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool waitThrows(const std::shared_future<void>& future) {
    try {
        future.wait();
        future.get();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

StreamFn doneStream(const std::string& text = "ok") {
    return [text](const Model&, const TranscriptContext&, const StreamOptions&) {
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText(text)));
        return stream;
    };
}

AgentOptions baseOptions() {
    AgentOptions options;
    options.hasStreamFn = true;
    options.streamFn = doneStream();
    return options;
}

class Gate {
public:
    Gate() : open_(false) {}
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this]() { return open_; });
    }
    void release() {
        std::lock_guard<std::mutex> lock(mutex_);
        open_ = true;
        cv_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool open_;
};

}  // namespace

TEST(agent_default_and_custom_initial_state) {
    Agent agent(baseOptions());
    CHECK_EQ(agent.state().model.id, "unknown");
    CHECK_EQ(agent.state().thinkingLevel, "off");
    CHECK(agent.state().tools.empty());
    CHECK(agent.state().messages.empty());
    CHECK(!agent.state().isStreaming.load());
    CHECK(!agent.state().streamingMessage);
    CHECK(agent.state().pendingToolCalls.empty());
    CHECK(!agent.state().hasErrorMessage);

    AgentOptions options = baseOptions();
    options.initialState.hasSystemPrompt = true;
    options.initialState.systemPrompt = "You are a helpful assistant.";
    options.initialState.hasModel = true;
    options.initialState.model = createModel();
    options.initialState.hasThinkingLevel = true;
    options.initialState.thinkingLevel = "low";
    Agent custom(options);
    CHECK_EQ(custom.state().messages.size(), 1u);
    if (!custom.state().messages.empty()) {
        CHECK_EQ(custom.state().messages[0]->role(), "system");
        Json j = custom.state().messages[0]->toJson();
        CHECK_EQ(j["content"], Json("You are a helpful assistant."));
    }
    CHECK_EQ(custom.state().model.id, "mock");
    CHECK_EQ(custom.state().thinkingLevel, "low");
}

TEST(agent_initial_prompt_and_tools_become_transcript_state) {
    AgentOptions options = baseOptions();
    options.initialState.hasSystemPrompt = true;
    options.initialState.systemPrompt = "You are helpful.";
    options.initialState.tools.push_back(createTool("echo"));
    Agent agent(options);

    CHECK_EQ(agent.state().messages.size(), 1u);
    if (!agent.state().messages.empty()) {
        Json j = agent.state().messages[0]->toJson();
        CHECK_EQ(j["role"], Json("system"));
        CHECK_EQ(j["content"], Json("You are helpful."));
        CHECK_EQ(j["toolsAdded"].size(), 1u);
        CHECK_EQ(j["toolsAdded"][0]["name"], Json("echo"));
        CHECK(j["toolsAdded"][0].find("execute") == j["toolsAdded"][0].end());
    }
}

TEST(agent_declares_tool_loadout_changes) {
    AgentTool first = createTool("first");
    AgentTool second = createTool("second");
    std::vector<std::vector<std::string> > requests;

    AgentOptions options;
    options.hasStreamFn = true;
    options.initialState.hasSystemPrompt = true;
    options.initialState.systemPrompt = "You are helpful.";
    options.initialState.tools.push_back(first);
    options.streamFn = [&requests](const Model& model, const TranscriptContext& context,
                                   const StreamOptions& streamOptions) {
        std::vector<std::string> lines;
        for (size_t i = 0; i < context.messages.size(); ++i) {
            if (context.messages[i]->role() != "system") continue;
            std::shared_ptr<SystemMessage> sys =
                std::dynamic_pointer_cast<SystemMessage>(context.messages[i]);
            std::string added = "+";
            std::string removed = "-";
            if (sys->hasToolsAdded) {
                for (size_t a = 0; a < sys->toolsAdded.size(); ++a) {
                    if (a > 0) added += ",";
                    added += sys->toolsAdded[a].name;
                }
            }
            if (sys->hasToolsRemoved) {
                for (size_t r = 0; r < sys->toolsRemoved.size(); ++r) {
                    if (r > 0) removed += ",";
                    removed += sys->toolsRemoved[r];
                }
            }
            lines.push_back(added);
            lines.push_back(removed);
        }
        requests.push_back(lines);
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("done")));
        return stream;
    };
    Agent agent(options);

    CHECK(waitOk(agent.prompt("one")));
    std::vector<AgentTool> tools;
    tools.push_back(second);
    agent.setTools(tools);
    CHECK(waitOk(agent.prompt("two")));
    CHECK(waitOk(agent.prompt("three")));

    CHECK_EQ(requests.size(), 3u);
    if (requests.size() == 3u) {
        CHECK_EQ(requests[0].size(), 2u);
        CHECK_EQ(requests[0][0], "+first");
        CHECK_EQ(requests[0][1], "-");
        CHECK_EQ(requests[1].size(), 4u);
        CHECK_EQ(requests[1][0], "+first");
        CHECK_EQ(requests[1][1], "-");
        CHECK_EQ(requests[1][2], "+second");
        CHECK_EQ(requests[1][3], "-first");
        CHECK_EQ(requests[2].size(), 4u);
        CHECK_EQ(requests[2][2], "+second");
        CHECK_EQ(requests[2][3], "-first");
    }

    std::shared_ptr<SystemMessage> update;
    for (size_t i = 0; i < agent.state().messages.size(); ++i) {
        if (agent.state().messages[i]->role() == "system") {
            std::shared_ptr<SystemMessage> sys =
                std::dynamic_pointer_cast<SystemMessage>(agent.state().messages[i]);
            if (sys && sys->hasToolsRemoved) update = sys;
        }
    }
    CHECK(update != nullptr);
    if (update) {
        Json j = update->toJson();
        CHECK_EQ(j["content"], Json(""));
        CHECK_EQ(j["toolsAdded"].size(), 1u);
        CHECK_EQ(j["toolsAdded"][0]["name"], Json("second"));
        CHECK_EQ(j["toolsAdded"][0]["description"], Json("second tool"));
        CHECK(j["toolsAdded"][0].find("label") == j["toolsAdded"][0].end());
        CHECK(j["toolsAdded"][0].find("execute") == j["toolsAdded"][0].end());
        CHECK_EQ(j["toolsRemoved"][0]["name"], Json("first"));
        CHECK(j.find("timestamp") != j.end());
    }
}

TEST(agent_merges_tool_changes_into_pending_system_message) {
    AgentOptions options;
    options.hasStreamFn = true;
    options.initialState.hasSystemPrompt = true;
    options.initialState.systemPrompt = "You are helpful.";
    int systemCount = -1;
    options.streamFn = [&systemCount](const Model&, const TranscriptContext& context,
                                      const StreamOptions&) {
        systemCount = 0;
        for (size_t i = 0; i < context.messages.size(); ++i) {
            if (context.messages[i]->role() == "system") systemCount++;
        }
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("done")));
        return stream;
    };
    Agent agent(options);
    std::vector<AgentTool> tools;
    tools.push_back(createTool("echo"));
    agent.setTools(tools);

    std::vector<MessagePtr> messages;
    std::shared_ptr<SystemMessage> pending(new SystemMessage());
    pending->content = "";
    pending->hasSections = true;
    pending->sections = Json::object();
    pending->sections["skills"] = "<skills>x</skills>";
    pending->timestamp = 1;
    messages.push_back(pending);
    messages.push_back(createUserMessage("hi"));
    CHECK(waitOk(agent.prompt(messages)));

    CHECK_EQ(systemCount, 2);
    CHECK_EQ(agent.state().messages.size(), 4u);
    if (agent.state().messages.size() >= 2u) {
        Json j = agent.state().messages[1]->toJson();
        CHECK_EQ(j["role"], Json("system"));
        CHECK_EQ(j["content"], Json(""));
        CHECK_EQ(j["sections"]["skills"], Json("<skills>x</skills>"));
        CHECK_EQ(j["toolsAdded"].size(), 1u);
        CHECK_EQ(j["toolsAdded"][0]["name"], Json("echo"));
        CHECK_EQ(j["timestamp"], Json(1));
        CHECK(j.find("toolsRemoved") == j.end());
    }
}

TEST(agent_rewrites_pending_tool_declarations_to_executable_set) {
    AgentOptions options = baseOptions();
    options.initialState.hasSystemPrompt = true;
    options.initialState.systemPrompt = "You are helpful.";
    options.initialState.tools.push_back(createTool("first"));
    Agent agent(options);

    std::vector<MessagePtr> messages;
    std::shared_ptr<SystemMessage> pending(new SystemMessage());
    pending->content = "";
    pending->hasSections = true;
    pending->sections = Json::object();
    pending->sections["note"] = "<note>x</note>";
    pending->hasToolsAdded = true;
    pending->toolsAdded.push_back(createTool("second").declaration());
    pending->hasToolsRemoved = true;
    pending->toolsRemoved.push_back("first");
    pending->timestamp = 1;
    messages.push_back(pending);
    messages.push_back(createUserMessage("hi"));
    CHECK(waitOk(agent.prompt(messages)));

    CHECK_EQ(agent.state().messages.size(), 4u);
    if (agent.state().messages.size() >= 2u) {
        Json j = agent.state().messages[1]->toJson();
        CHECK_EQ(j["role"], Json("system"));
        CHECK_EQ(j["content"], Json(""));
        CHECK_EQ(j["sections"]["note"], Json("<note>x</note>"));
        CHECK_EQ(j["timestamp"], Json(1));
        CHECK(j.find("toolsAdded") == j.end());
        CHECK(j.find("toolsRemoved") == j.end());
    }
    std::vector<ToolDef> tools = getCurrentTools(agent.state().messages);
    CHECK_EQ(tools.size(), 1u);
    if (!tools.empty()) CHECK_EQ(tools[0].name, "first");
}

TEST(agent_reset_restores_transcript_baseline) {
    AgentOptions options = baseOptions();
    options.initialState.hasSystemPrompt = true;
    options.initialState.systemPrompt = "You are helpful.";
    options.initialState.tools.push_back(createTool("echo"));
    std::shared_ptr<UserMessage> old = createUserMessage("old");
    options.initialState.messages.push_back(old);
    Agent agent(options);

    agent.reset();
    CHECK_EQ(agent.state().messages.size(), 1u);
    if (!agent.state().messages.empty()) {
        Json j = agent.state().messages[0]->toJson();
        CHECK_EQ(j["role"], Json("system"));
        CHECK_EQ(j["content"], Json("You are helpful."));
        CHECK_EQ(j["toolsAdded"].size(), 1u);
        CHECK_EQ(j["toolsAdded"][0]["name"], Json("echo"));
    }
}

TEST(agent_subscribe_and_unsubscribe) {
    Agent agent(baseOptions());
    int eventCount = 0;
    int id = agent.subscribe([&eventCount](const AgentEvent&, AbortSignalPtr) { eventCount++; });
    CHECK(waitOk(agent.prompt("hello")));
    CHECK(eventCount > 0);
    const int before = eventCount;
    agent.unsubscribe(id);
    CHECK(waitOk(agent.prompt("again")));
    CHECK_EQ(eventCount, before);
}

TEST(agent_emits_full_lifecycle_for_thrown_run_failures) {
    AgentOptions options;
    options.hasStreamFn = true;
    options.streamFn = [](const Model&, const TranscriptContext&, const StreamOptions&)
        -> AssistantMessageEventStream {
        throw std::runtime_error("provider exploded");
    };
    Agent agent(options);
    std::vector<std::string> events;
    agent.subscribe([&events](const AgentEvent& event, AbortSignalPtr) {
        switch (event.type) {
            case AgentEvent::Type::AgentStart: events.push_back("agent_start"); break;
            case AgentEvent::Type::AgentEnd: events.push_back("agent_end"); break;
            case AgentEvent::Type::TurnStart: events.push_back("turn_start"); break;
            case AgentEvent::Type::TurnEnd: events.push_back("turn_end"); break;
            case AgentEvent::Type::MessageStart: events.push_back("message_start"); break;
            case AgentEvent::Type::MessageUpdate: events.push_back("message_update"); break;
            case AgentEvent::Type::MessageEnd: events.push_back("message_end"); break;
            case AgentEvent::Type::ToolExecutionStart: events.push_back("tool_execution_start"); break;
            case AgentEvent::Type::ToolExecutionUpdate: events.push_back("tool_execution_update"); break;
            case AgentEvent::Type::ToolExecutionEnd: events.push_back("tool_execution_end"); break;
        }
    });

    CHECK(waitOk(agent.prompt("hello")));
    std::vector<std::string> expected;
    expected.push_back("agent_start");
    expected.push_back("turn_start");
    expected.push_back("message_start");
    expected.push_back("message_end");
    expected.push_back("message_start");
    expected.push_back("message_end");
    expected.push_back("turn_end");
    expected.push_back("agent_end");
    CHECK_EQ(events.size(), expected.size());
    for (size_t i = 0; i < expected.size() && i < events.size(); ++i) {
        CHECK_EQ(events[i], expected[i]);
    }
    CHECK(!agent.state().messages.empty());
    if (!agent.state().messages.empty()) {
        std::shared_ptr<AssistantMessage> last =
            std::dynamic_pointer_cast<AssistantMessage>(agent.state().messages.back());
        CHECK(last != nullptr);
        if (last) {
            CHECK_EQ(last->stopReason, "error");
            CHECK(last->hasErrorMessage && last->errorMessage == "provider exploded");
        }
    }
    CHECK(agent.state().hasErrorMessage);
    CHECK_EQ(agent.state().errorMessage, "provider exploded");
}

TEST(agent_listener_blocks_prompt_resolution_and_wait_for_idle) {
    Agent agent(baseOptions());
    Gate gate;
    std::atomic<bool> listenerFinished(false);
    agent.subscribe([&gate, &listenerFinished](const AgentEvent& event, AbortSignalPtr) {
        if (event.type == AgentEvent::Type::AgentEnd) {
            gate.wait();
            listenerFinished.store(true);
        }
    });
    std::shared_future<void> promptFuture = agent.prompt("hello");
    std::shared_future<void> idle = agent.waitForIdle();
    CHECK(promptFuture.wait_for(std::chrono::milliseconds(30)) == std::future_status::timeout);
    CHECK(agent.state().isStreaming.load());
    CHECK(!listenerFinished.load());
    gate.release();
    CHECK(waitOk(promptFuture));
    CHECK(waitOk(idle));
    CHECK(listenerFinished.load());
    CHECK(!agent.state().isStreaming.load());
}

TEST(agent_abort_signal_passed_and_aborts) {
    AgentOptions options;
    options.hasStreamFn = true;
    options.streamFn = [](const Model&, const TranscriptContext&, const StreamOptions& streamOptions) {
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeStart(createAssistantText("")));
        AbortSignalPtr signal = streamOptions.signal;
        std::thread reporter([stream, signal]() mutable {
            while (signal && !signal->aborted()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            std::shared_ptr<AssistantMessage> message = createAssistantText("Aborted", "aborted");
            message->hasErrorMessage = true;
            message->errorMessage = "aborted";
            stream.push(AssistantMessageEvent::makeError("aborted", message));
        });
        reporter.detach();
        return stream;
    };
    Agent running(options);
    AbortSignalPtr runningSignal;
    running.subscribe([&runningSignal](const AgentEvent& event, AbortSignalPtr signal) {
        if (event.type == AgentEvent::Type::AgentStart) runningSignal = signal;
    });
    std::shared_future<void> future = running.prompt("hello");
    for (int i = 0; i < 100 && !runningSignal; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(runningSignal != nullptr);
    if (runningSignal) {
        CHECK(!runningSignal->aborted());
        running.abort();
        CHECK(runningSignal->aborted());
    }
    CHECK(waitOk(future));
    CHECK(!running.state().isStreaming.load());
}

TEST(agent_queues_steer_followup_peek_clear) {
    Agent agent(baseOptions());
    MessagePtr first = createUserMessage("first steering");
    MessagePtr second = createUserMessage("second steering");
    MessagePtr follow = createUserMessage("follow-up");
    agent.steer(first);
    agent.steer(second);
    agent.followUp(follow);
    CHECK(agent.hasQueuedMessages());
    std::vector<MessagePtr> peeked = agent.peekQueuedMessages();
    CHECK_EQ(peeked.size(), 1u);
    if (!peeked.empty()) CHECK(peeked[0] == first);
    peeked = agent.peekQueuedMessages();
    CHECK_EQ(peeked.size(), 1u);
    agent.clearSteeringQueue();
    peeked = agent.peekQueuedMessages();
    CHECK_EQ(peeked.size(), 1u);
    if (!peeked.empty()) CHECK(peeked[0] == follow);
    agent.clearAllQueues();
    CHECK(!agent.hasQueuedMessages());

    // Queue modes
    agent.steer(first);
    agent.steer(second);
    CHECK_EQ(agent.steeringMode(), QueueMode::OneAtATime);
    agent.setSteeringMode(QueueMode::All);
    CHECK_EQ(agent.steeringMode(), QueueMode::All);
    peeked = agent.peekQueuedMessages();
    CHECK_EQ(peeked.size(), 2u);
    agent.clearAllQueues();
}

TEST(agent_rejects_prompt_continue_reset_while_streaming) {
    std::shared_ptr<Gate> gate(new Gate());
    AgentOptions options;
    options.hasStreamFn = true;
    options.streamFn = [gate](const Model&, const TranscriptContext&, const StreamOptions&) {
        AssistantMessageEventStream stream;
        std::thread worker([gate, stream]() mutable {
            gate->wait();
            stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("ok")));
        });
        worker.detach();
        return stream;
    };
    Agent agent(options);
    std::shared_future<void> first = agent.prompt("one");
    std::shared_future<void> second = agent.prompt("two");
    CHECK(waitThrows(second));
    std::shared_future<void> cont = agent.continueRun();
    CHECK(waitThrows(cont));
    CHECK_THROWS(agent.reset());
    gate->release();
    CHECK(waitOk(first));
}

TEST(agent_continue_processes_queued_follow_up_messages) {
    int calls = 0;
    AgentOptions options;
    options.hasStreamFn = true;
    options.streamFn = [&calls](const Model&, const TranscriptContext&, const StreamOptions&) {
        calls++;
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone(
            "stop", createAssistantText("reply " + std::to_string(calls))));
        return stream;
    };
    Agent agent(options);
    CHECK(waitOk(agent.prompt("hello")));
    CHECK_EQ(calls, 1);
    agent.followUp(createUserMessage("follow up"));
    CHECK(waitOk(agent.continueRun()));
    CHECK_EQ(calls, 2);
    CHECK_EQ(agent.state().messages.size(), 4u); // user, assistant, user, assistant
}

TEST(agent_continue_without_messages_or_from_assistant_error) {
    Agent agent(baseOptions());
    CHECK(waitThrows(agent.continueRun()));

    AgentOptions options = baseOptions();
    Agent assistantAgent(options);
    std::vector<MessagePtr> messages;
    std::shared_ptr<AssistantMessage> assistant = createAssistantText("hi");
    CHECK_EQ(assistant->role(), "assistant");
    // Use a prompt-less state: setting messages directly.
    assistantAgent.setMessages(std::vector<MessagePtr>(1, assistant));
    CHECK(waitThrows(assistantAgent.continueRun()));
}

TEST(agent_forwards_session_id_and_identity) {
    std::string receivedSessionId;
    bool hasSessionId = false;
    std::vector<ClientIdentity> receivedIdentities;
    AgentOptions options;
    options.hasStreamFn = true;
    options.hasSessionId = true;
    options.sessionId = "session-abc";
    options.streamFn = [&](const Model&, const TranscriptContext&, const StreamOptions& streamOptions) {
        hasSessionId = streamOptions.hasSessionId;
        receivedSessionId = streamOptions.sessionId;
        ClientIdentity id;
        if (streamOptions.hasIdentity) id = streamOptions.identity;
        receivedIdentities.push_back(id);
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("ok")));
        return stream;
    };
    Agent agent(options);
    CHECK(waitOk(agent.prompt("hello")));
    CHECK(hasSessionId);
    CHECK_EQ(receivedSessionId, "session-abc");

    agent.sessionId = "session-def";
    CHECK_EQ(agent.sessionId, "session-def");
    CHECK(waitOk(agent.prompt("hello again")));
    CHECK_EQ(receivedSessionId, "session-def");

    agent.hasIdentity = true;
    agent.identity = ClientIdentity();
    agent.identity.hasUserAgent = true;
    agent.identity.userAgent.kind = UserAgentMode::Kind::Short;
    ClientAttribution acme;
    acme.name = "acme";
    acme.url = "https://acme.example";
    agent.identity.hasAttribution = true;
    agent.identity.attribution = acme;
    CHECK(waitOk(agent.prompt("again")));
    agent.identity = ClientIdentity();
    agent.identity.hasUserAgent = true;
    agent.identity.userAgent.kind = UserAgentMode::Kind::Short;
    CHECK(waitOk(agent.prompt("and again")));

    CHECK_EQ(receivedIdentities.size(), 4u);
    if (receivedIdentities.size() == 4u) {
        Json first = receivedIdentities[0].toJson();
        CHECK_EQ(first["client"], Json("pi-agent-core"));
        CHECK_EQ(first["attribution"]["name"], Json("pi"));
        Json second = receivedIdentities[1].toJson();
        CHECK_EQ(second["client"], Json("pi-agent-core"));
        CHECK_EQ(second["attribution"]["name"], Json("pi"));
        Json third = receivedIdentities[2].toJson();
        CHECK_EQ(third["userAgent"], Json("short"));
        CHECK_EQ(third["attribution"]["name"], Json("acme"));
        CHECK_EQ(third["client"], Json("pi-agent-core"));
        Json fourth = receivedIdentities[3].toJson();
        CHECK_EQ(fourth["userAgent"], Json("short"));
        CHECK_EQ(fourth["attribution"]["name"], Json("pi"));
        CHECK_EQ(fourth["client"], Json("pi-agent-core"));
    }
}

TEST(agent_forwards_provider_stream_event_observer) {
    std::vector<Json> providerEvents;
    AgentOptions options;
    options.hasStreamFn = true;
    options.streamOptions.onProviderStreamEvent = [&providerEvents](const Json& data, const Model&) {
        providerEvents.push_back(data);
    };
    options.streamFn = [](const Model& model, const TranscriptContext&, const StreamOptions& streamOptions) {
        if (streamOptions.onProviderStreamEvent) {
            Json data = Json::object();
            data["request_cost"] = 0.01;
            streamOptions.onProviderStreamEvent(data, model);
        }
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("ok")));
        return stream;
    };
    Agent agent(options);
    CHECK(waitOk(agent.prompt("hello")));
    CHECK_EQ(providerEvents.size(), 1u);
    if (!providerEvents.empty()) CHECK_EQ(providerEvents[0]["request_cost"], Json(0.01));
}

TEST(agent_default_stream_fn_used_when_omitted) {
    int calls = 0;
    setDefaultStreamFn([&calls](const Model&, const TranscriptContext&, const StreamOptions&) {
        calls++;
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("fallback")));
        return stream;
    });
    AgentOptions options;
    options.streamFn = StreamFn();
    Agent agent(options);
    CHECK(waitOk(agent.prompt("Hello")));
    CHECK_EQ(calls, 1);
    clearDefaultStreamFn();
}

TEST(agent_peek_queued_messages_steering_before_followup) {
    Agent agent(baseOptions());
    MessagePtr steer = createUserMessage("steer");
    MessagePtr follow = createUserMessage("follow");
    agent.followUp(follow);
    std::vector<MessagePtr> peeked = agent.peekQueuedMessages();
    CHECK_EQ(peeked.size(), 1u);
    if (!peeked.empty()) CHECK(peeked[0] == follow);
    agent.steer(steer);
    peeked = agent.peekQueuedMessages();
    CHECK_EQ(peeked.size(), 1u);
    if (!peeked.empty()) CHECK(peeked[0] == steer);
    agent.clearAllQueues();
}
