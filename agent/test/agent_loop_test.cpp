#include "helpers.hpp"
#include "test_harness.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

using namespace pi::agent;
using namespace pi::ai;
using namespace pi_test_helpers;

namespace {

struct EventLog {
    std::vector<std::string> types;
    std::vector<AgentEvent> events;

    AgentEventSink sink() {
        return [this](const AgentEvent& event) {
            events.push_back(event);
            switch (event.type) {
                case AgentEvent::Type::AgentStart: types.push_back("agent_start"); break;
                case AgentEvent::Type::AgentEnd: types.push_back("agent_end"); break;
                case AgentEvent::Type::TurnStart: types.push_back("turn_start"); break;
                case AgentEvent::Type::TurnEnd: types.push_back("turn_end"); break;
                case AgentEvent::Type::MessageStart: types.push_back("message_start"); break;
                case AgentEvent::Type::MessageUpdate: types.push_back("message_update"); break;
                case AgentEvent::Type::MessageEnd: types.push_back("message_end"); break;
                case AgentEvent::Type::ToolExecutionStart: types.push_back("tool_execution_start"); break;
                case AgentEvent::Type::ToolExecutionUpdate: types.push_back("tool_execution_update"); break;
                case AgentEvent::Type::ToolExecutionEnd: types.push_back("tool_execution_end"); break;
            }
        };
    }
};

AgentTool makeEchoTool(const std::string& name, std::function<void(const Json&)> onExec) {
    AgentTool tool;
    tool.name = name;
    tool.label = "Echo";
    tool.description = "Echo tool";
    tool.parameters = stringPropertySchema("value");
    tool.execute = [onExec](const std::string&, const Json& params, AbortSignalPtr, ToolUpdateFn onUpdate) {
        AgentToolResult partial;
        partial.content.push_back(ContentBlock::makeText("partial"));
        partial.hasDetails = true;
        partial.details = Json::object();
        if (onUpdate) onUpdate(partial);
        if (onExec) onExec(params);
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText("echoed: " + params.value("value", std::string())));
        result.hasDetails = true;
        result.details = Json::object();
        result.details["value"] = params.value("value", std::string());
        return result;
    };
    return tool;
}

}  // namespace

TEST(agent_loop_events_and_messages) {
    AgentContext context;
    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("Hello"));

    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;

    StreamFn streamFn = [](const Model&, const TranscriptContext&, const StreamOptions&) {
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("Hi there!")));
        return stream;
    };

    EventLog log;
    std::vector<MessagePtr> messages =
        runAgentLoop(prompts, context, config, log.sink(), AbortSignalPtr(), streamFn);

    CHECK_EQ(messages.size(), 2u);
    CHECK_EQ(messages[0]->role(), "user");
    CHECK_EQ(messages[1]->role(), "assistant");
    CHECK_EQ(log.types.front(), "agent_start");
    CHECK_EQ(log.types.back(), "agent_end");
    CHECK_EQ(log.events.size(), 8u);
    CHECK_EQ(log.types[0], "agent_start");
    CHECK_EQ(log.types[1], "turn_start");
    CHECK_EQ(log.types[2], "message_start");
    CHECK_EQ(log.types[3], "message_end");
    CHECK_EQ(log.types[4], "message_start");
    CHECK_EQ(log.types[5], "message_end");
    CHECK_EQ(log.types[6], "turn_end");
    CHECK_EQ(log.types[7], "agent_end");
}

TEST(agent_loop_builds_provider_context_from_transcript) {
    AgentContext context;
    std::shared_ptr<SystemMessage> system(new SystemMessage());
    system->content = "Transcript prompt";
    system->hasToolsAdded = true;
    system->timestamp = 1;
    context.messages.push_back(system);
    context.messages.push_back(createUserMessage("earlier"));

    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("new"));

    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;

    std::vector<MessagePtr> received;
    StreamFn streamFn = [&received](const Model&, const TranscriptContext& llmContext,
                                    const StreamOptions&) {
        received = llmContext.messages;
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("ok")));
        return stream;
    };

    runAgentLoop(prompts, context, config, [](const AgentEvent&) {}, AbortSignalPtr(), streamFn);

    CHECK_EQ(received.size(), 3u);
    if (received.size() == 3u) {
        CHECK_EQ(received[0]->role(), "system");
        CHECK_EQ(received[1]->role(), "user");
        CHECK_EQ(received[2]->role(), "user");
        std::shared_ptr<SystemMessage> first = std::dynamic_pointer_cast<SystemMessage>(received[0]);
        CHECK(first && contentText(first->content) == "Transcript prompt");
    }
}

TEST(agent_loop_custom_messages_convert_and_transform_order) {
    AgentContext context;
    context.messages.push_back(createUserMessage("old"));

    Json custom = Json::object();
    custom["role"] = "notification";
    custom["text"] = "ignored";
    std::shared_ptr<CustomMessage> notification(new CustomMessage(custom));
    context.messages.push_back(notification);

    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("new"));

    std::vector<std::string> calls;
    AgentLoopConfig config;
    config.model = createModel();
    config.transformContext = [&calls](const std::vector<MessagePtr>& messages, AbortSignalPtr) {
        calls.push_back("transform");
        return messages;
    };
    config.convertToLlm = [&calls](const std::vector<MessagePtr>& messages) {
        calls.push_back("convert");
        std::vector<MessagePtr> out;
        for (size_t i = 0; i < messages.size(); ++i) {
            if (messages[i]->role() == "notification") {
                out.push_back(createUserMessage("converted notification"));
            } else {
                out.push_back(messages[i]);
            }
        }
        return out;
    };

    StreamFn streamFn = [](const Model&, const TranscriptContext& llmContext, const StreamOptions&) {
        CHECK_EQ(llmContext.messages.size(), 3u);
        if (llmContext.messages.size() == 3u) {
            CHECK_EQ(llmContext.messages[2]->role(), "user");
            CHECK_EQ(llmContext.messages[1]->role(), "user");
            std::shared_ptr<UserMessage> converted =
                std::dynamic_pointer_cast<UserMessage>(llmContext.messages[1]);
            CHECK(converted && contentText(converted->content) == "converted notification");
        }
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("ok")));
        return stream;
    };

    runAgentLoop(prompts, context, config, [](const AgentEvent&) {}, AbortSignalPtr(), streamFn);

    CHECK_EQ(calls.size(), 2u);
    CHECK_EQ(calls[0], "transform");
    CHECK_EQ(calls[1], "convert");
}

TEST(agent_loop_tool_calls_and_results) {
    int toolCalls = 0;
    std::vector<std::string> executedValues;
    AgentTool tool = makeEchoTool("echo", [&](const Json& params) {
        toolCalls++;
        executedValues.push_back(params.value("value", std::string()));
    });
    AgentContext context;
    context.tools.push_back(tool);

    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("echo"));

    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;

    int callIndex = 0;
    StreamFn streamFn = [&callIndex](const Model&, const TranscriptContext&, const StreamOptions&) {
        AssistantMessageEventStream stream;
        if (callIndex == 0) {
            ToolCall call;
            call.id = "tool-1";
            call.name = "echo";
            call.arguments = Json::object();
            call.arguments["value"] = "hello";
            std::vector<ContentBlock> content;
            content.push_back(ContentBlock::makeToolCall(call));
            stream.push(AssistantMessageEvent::makeDone("toolUse", createAssistantMessage(content, "toolUse")));
        } else {
            stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("finished")));
        }
        callIndex++;
        return stream;
    };

    EventLog log;
    std::vector<MessagePtr> messages =
        runAgentLoop(prompts, context, config, log.sink(), AbortSignalPtr(), streamFn);

    CHECK_EQ(toolCalls, 1);
    CHECK_EQ(executedValues.size(), 1u);
    CHECK_EQ(executedValues[0], "hello");
    CHECK_EQ(messages.size(), 5u);
    CHECK_EQ(messages[0]->role(), "system");
    std::shared_ptr<ToolResultMessage> result;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i]->role() == "toolResult") {
            result = std::dynamic_pointer_cast<ToolResultMessage>(messages[i]);
            break;
        }
    }
    CHECK(result && result->toolCallId == "tool-1");
    CHECK(result && result->toolName == "echo");
    CHECK(result && !result->isError);
    CHECK(result && result->hasDurationMs);
    CHECK(result && toolResultText(result) == "echoed: hello");
    CHECK(result && result->hasDetails && result->details["value"] == "hello");

    bool sawUpdate = false;
    int endCount = 0;
    for (size_t i = 0; i < log.events.size(); ++i) {
        if (log.events[i].type == AgentEvent::Type::ToolExecutionUpdate) sawUpdate = true;
        if (log.events[i].type == AgentEvent::Type::ToolExecutionEnd) endCount++;
    }
    CHECK(sawUpdate);
    CHECK_EQ(endCount, 1);
}

TEST(agent_loop_length_truncated_message_fails_tool_calls) {
    int executions = 0;
    AgentTool tool = makeEchoTool("echo", [&](const Json&) { executions++; });
    AgentContext context;
    context.tools.push_back(tool);

    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("do"));

    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;

    int callIndex = 0;
    StreamFn streamFn = [&callIndex](const Model&, const TranscriptContext&, const StreamOptions&) {
        AssistantMessageEventStream stream;
        if (callIndex == 0) {
            ToolCall call;
            call.id = "tool-1";
            call.name = "echo";
            call.arguments = Json::object();
            call.arguments["value"] = "x";
            std::vector<ContentBlock> content;
            content.push_back(ContentBlock::makeToolCall(call));
            stream.push(AssistantMessageEvent::makeDone(
                "length", createAssistantMessage(content, "length")));
        } else {
            stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("done")));
        }
        callIndex++;
        return stream;
    };

    std::vector<MessagePtr> messages =
        runAgentLoop(prompts, context, config, [](const AgentEvent&) {}, AbortSignalPtr(), streamFn);

    CHECK_EQ(executions, 0);
    CHECK_EQ(messages.size(), 5u);
    std::shared_ptr<ToolResultMessage> result;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i]->role() == "toolResult") {
            result = std::dynamic_pointer_cast<ToolResultMessage>(messages[i]);
            break;
        }
    }
    CHECK(result && result->isError);
    CHECK(result && toolResultText(result).find("output token limit") != std::string::npos);
}

TEST(agent_loop_before_tool_call_can_mutate_args_without_revalidation) {
    std::vector<Json> executed;
    AgentTool tool = makeEchoTool("echo", [&](const Json& params) { executed.push_back(params); });
    AgentContext context;
    context.tools.push_back(tool);

    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("echo"));

    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;
    config.beforeToolCall = [](BeforeToolCallContext& ctx, AbortSignalPtr) {
        ctx.args["value"] = 123;
        BeforeToolCallResult r;
        return r;
    };

    int callIndex = 0;
    StreamFn streamFn = [&callIndex](const Model&, const TranscriptContext&, const StreamOptions&) {
        AssistantMessageEventStream stream;
        if (callIndex == 0) {
            ToolCall call;
            call.id = "tool-1";
            call.name = "echo";
            call.arguments = Json::object();
            call.arguments["value"] = "hello";
            std::vector<ContentBlock> content;
            content.push_back(ContentBlock::makeToolCall(call));
            stream.push(AssistantMessageEvent::makeDone("toolUse", createAssistantMessage(content, "toolUse")));
        } else {
            stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("done")));
        }
        callIndex++;
        return stream;
    };

    runAgentLoop(prompts, context, config, [](const AgentEvent&) {}, AbortSignalPtr(), streamFn);

    CHECK_EQ(executed.size(), 1u);
    CHECK_EQ(executed[0]["value"], Json(123));
}

TEST(agent_loop_prepares_tool_arguments_before_validation) {
    AgentTool tool;
    tool.name = "edit";
    tool.label = "Edit";
    tool.description = "Edit";
    tool.parameters = Json::object();
    tool.parameters["type"] = "object";
    Json props = Json::object();
    Json edits = Json::object();
    edits["type"] = "array";
    edits["items"] = stringPropertySchema("oldText");
    props["edits"] = edits;
    tool.parameters["properties"] = props;
    Json required = Json::array();
    required.push_back("edits");
    tool.parameters["required"] = required;
    tool.prepareArguments = [](const Json& args) {
        Json prepared = args;
        if (args.is_object() && args.find("oldText") != args.end() &&
            args.find("newText") != args.end()) {
            Json edit = Json::object();
            edit["oldText"] = args["oldText"];
            Json arr = Json::array();
            if (args.find("edits") != args.end() && args["edits"].is_array()) {
                arr = args["edits"];
            }
            arr.push_back(edit);
            Json out = Json::object();
            out["edits"] = arr;
            return out;
        }
        return prepared;
    };
    std::vector<Json> executed;
    tool.execute = [&executed](const std::string&, const Json& params, AbortSignalPtr, ToolUpdateFn) {
        executed.push_back(params);
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText("edited"));
        result.hasDetails = true;
        result.details = Json::object();
        return result;
    };
    AgentContext context;
    context.tools.push_back(tool);

    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("edit"));

    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;

    int callIndex = 0;
    StreamFn streamFn = [&callIndex](const Model&, const TranscriptContext&, const StreamOptions&) {
        AssistantMessageEventStream stream;
        if (callIndex == 0) {
            ToolCall call;
            call.id = "tool-1";
            call.name = "edit";
            call.arguments = Json::object();
            call.arguments["oldText"] = "before";
            call.arguments["newText"] = "after";
            std::vector<ContentBlock> content;
            content.push_back(ContentBlock::makeToolCall(call));
            stream.push(AssistantMessageEvent::makeDone("toolUse", createAssistantMessage(content, "toolUse")));
        } else {
            stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("done")));
        }
        callIndex++;
        return stream;
    };

    runAgentLoop(prompts, context, config, [](const AgentEvent&) {}, AbortSignalPtr(), streamFn);

    CHECK_EQ(executed.size(), 1u);
    CHECK_EQ(executed[0]["edits"].size(), 1u);
    CHECK_EQ(executed[0]["edits"][0]["oldText"], Json("before"));
}

TEST(agent_loop_parallel_end_completion_order_and_source_order_results) {
    // The slow tool returns only after the fast tool's execution-end event was
    // dispatched, so the completion order is deterministic.
    Latch fastEnded(1);
    AgentTool slow;
    slow.name = "slow";
    slow.label = "Slow";
    slow.description = "Slow";
    slow.parameters = stringPropertySchema("value");
    slow.execute = [&fastEnded](const std::string&, const Json& params, AbortSignalPtr, ToolUpdateFn) {
        fastEnded.waitFor(5000);
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText("slow:" + params.value("value", std::string())));
        result.hasDetails = true;
        result.details = Json::object();
        return result;
    };
    AgentTool fast = makeEchoTool("fast", std::function<void(const Json&)>());
    fast.parameters = stringPropertySchema("value");
    fast.execute = [](const std::string&, const Json& params, AbortSignalPtr, ToolUpdateFn) {
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText("fast:" + params.value("value", std::string())));
        result.hasDetails = true;
        result.details = Json::object();
        return result;
    };

    AgentContext context;
    context.tools.push_back(slow);
    context.tools.push_back(fast);

    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("run"));

    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;

    int callIndex = 0;
    StreamFn streamFn = [&callIndex](const Model&, const TranscriptContext&, const StreamOptions&) {
        AssistantMessageEventStream stream;
        if (callIndex == 0) {
            ToolCall call1;
            call1.id = "tool-1";
            call1.name = "slow";
            call1.arguments = Json::object();
            call1.arguments["value"] = "a";
            ToolCall call2;
            call2.id = "tool-2";
            call2.name = "fast";
            call2.arguments = Json::object();
            call2.arguments["value"] = "b";
            std::vector<ContentBlock> content;
            content.push_back(ContentBlock::makeToolCall(call1));
            content.push_back(ContentBlock::makeToolCall(call2));
            stream.push(AssistantMessageEvent::makeDone("toolUse", createAssistantMessage(content, "toolUse")));
        } else {
            stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("done")));
        }
        callIndex++;
        return stream;
    };

    std::vector<std::string> endOrder;
    std::vector<std::string> resultOrder;
    AgentEventSink sink = [&endOrder, &resultOrder, &fastEnded](const AgentEvent& event) {
        if (event.type == AgentEvent::Type::ToolExecutionEnd) {
            endOrder.push_back(event.toolCallId);
            if (event.toolCallId == "tool-2") fastEnded.countDown();
        }
        if (event.type == AgentEvent::Type::MessageEnd && event.message &&
            event.message->role() == "toolResult") {
            resultOrder.push_back(event.message->toJson().value("toolCallId", std::string()));
        }
    };

    std::vector<MessagePtr> messages =
        runAgentLoop(prompts, context, config, sink, AbortSignalPtr(), streamFn);

    CHECK_EQ(endOrder.size(), 2u);
    CHECK_EQ(endOrder[0], "tool-2");
    CHECK_EQ(endOrder[1], "tool-1");
    CHECK_EQ(resultOrder.size(), 2u);
    CHECK_EQ(resultOrder[0], "tool-1");
    CHECK_EQ(resultOrder[1], "tool-2");
    CHECK_EQ(messages.size(), 6u);
}

TEST(agent_loop_sequential_override_prevents_concurrency) {
    std::mutex mutex;
    int active = 0;
    int maxActive = 0;
    std::vector<std::string> order;

    AgentTool slow;
    slow.name = "slow";
    slow.label = "Slow";
    slow.description = "Slow";
    slow.parameters = stringPropertySchema("value");
    slow.hasExecutionMode = true;
    slow.executionMode = "sequential";
    slow.execute = [&](const std::string&, const Json& params, AbortSignalPtr, ToolUpdateFn) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            active++;
            if (active > maxActive) maxActive = active;
            order.push_back("slow:" + params.value("value", std::string()));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        {
            std::lock_guard<std::mutex> lock(mutex);
            active--;
        }
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText("slow"));
        result.hasDetails = true;
        result.details = Json::object();
        return result;
    };
    AgentTool fast = makeEchoTool("fast", std::function<void(const Json&)>());
    fast.execute = [&](const std::string&, const Json& params, AbortSignalPtr, ToolUpdateFn) {
        std::lock_guard<std::mutex> lock(mutex);
        order.push_back("fast:" + params.value("value", std::string()));
        active++;
        if (active > maxActive) maxActive = active;
        active--;
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText("fast"));
        result.hasDetails = true;
        result.details = Json::object();
        return result;
    };
    AgentContext context;
    context.tools.push_back(slow);
    context.tools.push_back(fast);
    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("run"));
    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;

    int callIndex = 0;
    StreamFn streamFn = [&callIndex](const Model&, const TranscriptContext&, const StreamOptions&) {
        AssistantMessageEventStream stream;
        if (callIndex == 0) {
            ToolCall call1;
            call1.id = "tool-1";
            call1.name = "slow";
            call1.arguments = Json::object();
            call1.arguments["value"] = "a";
            ToolCall call2;
            call2.id = "tool-2";
            call2.name = "fast";
            call2.arguments = Json::object();
            call2.arguments["value"] = "b";
            std::vector<ContentBlock> content;
            content.push_back(ContentBlock::makeToolCall(call1));
            content.push_back(ContentBlock::makeToolCall(call2));
            stream.push(AssistantMessageEvent::makeDone("toolUse", createAssistantMessage(content, "toolUse")));
        } else {
            stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("done")));
        }
        callIndex++;
        return stream;
    };

    runAgentLoop(prompts, context, config, [](const AgentEvent&) {}, AbortSignalPtr(), streamFn);

    CHECK_EQ(maxActive, 1);
    CHECK_EQ(order.size(), 2u);
    CHECK_EQ(order[0], "slow:a");
}

TEST(agent_loop_aborted_sequential_batch_answers_every_call) {
    AbortSignalPtr signal = AbortSignal::create();
    std::vector<std::string> executed;
    AgentTool tool;
    tool.name = "slow";
    tool.label = "Slow";
    tool.description = "Slow tool";
    tool.parameters = stringPropertySchema("value");
    tool.hasExecutionMode = true;
    tool.executionMode = "sequential";
    tool.execute = [&](const std::string&, const Json& params, AbortSignalPtr,
                       ToolUpdateFn) -> AgentToolResult {
        executed.push_back(params.value("value", std::string()));
        signal->abort();
        throw std::runtime_error("interrupted");
    };
    AgentContext context;
    context.tools.push_back(tool);
    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("run three"));
    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;

    int callIndex = 0;
    StreamFn streamFn = [&callIndex](const Model&, const TranscriptContext&, const StreamOptions&) {
        AssistantMessageEventStream stream;
        if (callIndex == 0) {
            std::vector<ContentBlock> content;
            for (int i = 0; i < 3; ++i) {
                ToolCall call;
                call.id = "tool-" + std::to_string(i + 1);
                call.name = "slow";
                call.arguments = Json::object();
                call.arguments["value"] = i == 0 ? "first" : (i == 1 ? "second" : "third");
                content.push_back(ContentBlock::makeToolCall(call));
            }
            stream.push(AssistantMessageEvent::makeDone("toolUse", createAssistantMessage(content, "toolUse")));
        } else {
            stream.push(AssistantMessageEvent::makeError("aborted", createAssistantText("", "aborted")));
        }
        callIndex++;
        return stream;
    };

    std::vector<AgentEvent> events;
    std::vector<MessagePtr> messages = runAgentLoop(
        prompts, context, config, [&events](const AgentEvent& e) { events.push_back(e); }, signal,
        streamFn);

    CHECK_EQ(executed.size(), 1u);
    CHECK_EQ(executed[0], "first");
    std::vector<std::string> resultTexts;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i]->role() == "toolResult") {
            resultTexts.push_back(
                toolResultText(std::dynamic_pointer_cast<ToolResultMessage>(messages[i])));
        }
    }
    CHECK_EQ(resultTexts.size(), 3u);
    if (resultTexts.size() == 3u) {
        CHECK_EQ(resultTexts[0], "interrupted");
        CHECK_EQ(resultTexts[1], "Operation aborted");
        CHECK_EQ(resultTexts[2], "Operation aborted");
    }
}

TEST(agent_loop_finish_turn_order_and_end_action) {
    AgentTool tool = makeEchoTool("echo", NULL);
    tool.execute = [](const std::string&, const Json& params, AbortSignalPtr, ToolUpdateFn) {
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText(params.value("value", std::string())));
        result.hasDetails = true;
        result.details = Json::object();
        result.terminate = true;
        return result;
    };
    AgentContext context;
    context.tools.push_back(tool);
    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("echo"));
    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;
    std::vector<std::string> ordering;
    config.finishTurn = [&ordering](const AgentTurnContext& turn, AbortSignalPtr) {
        ordering.push_back("finishTurn");
        CHECK_EQ(turn.toolResults.size(), 1u);
        CHECK(!turn.context.messages.empty());
        CHECK_EQ(turn.context.messages.back()->role(), "toolResult");
        TurnDecision d = TurnDecision::End;
        return d;
    };
    int providerCalls = 0;
    StreamFn streamFn = [&providerCalls](const Model&, const TranscriptContext&, const StreamOptions&) {
        providerCalls++;
        AssistantMessageEventStream stream;
        ToolCall call;
        call.id = "tool-1";
        call.name = "echo";
        call.arguments = Json::object();
        call.arguments["value"] = "hello";
        std::vector<ContentBlock> content;
        content.push_back(ContentBlock::makeToolCall(call));
        stream.push(AssistantMessageEvent::makeDone("toolUse", createAssistantMessage(content, "toolUse")));
        return stream;
    };
    AgentEventSink sink = [&ordering](const AgentEvent& event) {
        if (event.type == AgentEvent::Type::MessageEnd && event.message)
            ordering.push_back("message_end:" + event.message->role());
        if (event.type == AgentEvent::Type::TurnEnd) ordering.push_back("turn_end");
    };
    runAgentLoop(prompts, context, config, sink, AbortSignalPtr(), streamFn);
    CHECK_EQ(providerCalls, 1);
    CHECK_EQ(ordering.size() >= 3u, true);
    CHECK_EQ(ordering[ordering.size() - 3], "message_end:toolResult");
    CHECK_EQ(ordering[ordering.size() - 2], "finishTurn");
    CHECK_EQ(ordering[ordering.size() - 1], "turn_end");
}

TEST(agent_loop_continuation_makes_one_context_only_request) {
    int providerCalls = 0;
    int finishCalls = 0;
    AgentContext context;
    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("run"));
    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;
    config.finishTurn = [&finishCalls](const AgentTurnContext&, AbortSignalPtr) {
        finishCalls++;
        return finishCalls == 1 ? TurnDecision::Continue : TurnDecision::None;
    };
    StreamFn streamFn = [&providerCalls](const Model&, const TranscriptContext&, const StreamOptions&) {
        providerCalls++;
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone(
            "stop", createAssistantText("response " + std::to_string(providerCalls))));
        return stream;
    };
    runAgentLoop(prompts, context, config, [](const AgentEvent&) {}, AbortSignalPtr(), streamFn);
    CHECK_EQ(providerCalls, 2);
    CHECK_EQ(finishCalls, 2);
}

TEST(agent_loop_error_response_runs_finish_turn_and_hard_exits) {
    std::vector<std::string> ordering;
    int providerCalls = 0;
    int steeringPolls = 0;
    int followUpPolls = 0;
    AgentContext context;
    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("run"));
    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;
    config.finishTurn = [&ordering](const AgentTurnContext& turn, AbortSignalPtr) {
        CHECK_EQ(turn.message->stopReason, "error");
        ordering.push_back("finishTurn");
        return TurnDecision::Continue;
    };
    config.getSteeringMessages = [&steeringPolls]() {
        steeringPolls++;
        return std::vector<MessagePtr>();
    };
    config.getFollowUpMessages = [&followUpPolls]() {
        followUpPolls++;
        std::vector<MessagePtr> out;
        out.push_back(createUserMessage("queued"));
        return out;
    };
    StreamFn streamFn = [&providerCalls](const Model&, const TranscriptContext&, const StreamOptions&) {
        providerCalls++;
        AssistantMessageEventStream stream;
        std::shared_ptr<AssistantMessage> message = createAssistantText("", "error");
        message->hasErrorMessage = true;
        message->errorMessage = "error";
        stream.push(AssistantMessageEvent::makeError("error", message));
        return stream;
    };
    AgentEventSink sink = [&ordering](const AgentEvent& event) {
        if (event.type == AgentEvent::Type::TurnEnd) ordering.push_back("turn_end");
    };
    runAgentLoop(prompts, context, config, sink, AbortSignalPtr(), streamFn);
    CHECK_EQ(ordering.size(), 2u);
    CHECK_EQ(ordering[0], "finishTurn");
    CHECK_EQ(ordering[1], "turn_end");
    CHECK_EQ(providerCalls, 1);
    CHECK_EQ(steeringPolls, 1);
    CHECK_EQ(followUpPolls, 0);
}

TEST(agent_loop_prepare_request_and_next_turn) {
    int providerCalls = 0;
    AgentContext context;
    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("start"));
    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;

    int prepareNextTurnCalls = 0;
    config.prepareNextTurn = [&prepareNextTurnCalls](const AgentTurnContext&) {
        prepareNextTurnCalls++;
        AgentLoopTurnUpdate update;
        return update;
    };
    int prepareRequestCalls = 0;
    config.prepareRequest = [&prepareRequestCalls](const PrepareRequestContext& req, AbortSignalPtr) {
        prepareRequestCalls++;
        CHECK(!req.context.messages.empty());
        return AgentLoopTurnUpdate();
    };
    int steeringPolls = 0;
    config.getSteeringMessages = [&steeringPolls]() {
        steeringPolls++;
        std::vector<MessagePtr> out;
        if (steeringPolls == 1) out.push_back(createUserMessage("steered"));
        return out;
    };

    StreamFn streamFn = [&providerCalls](const Model&, const TranscriptContext& llmContext,
                                         const StreamOptions&) {
        providerCalls++;
        AssistantMessageEventStream stream;
        if (providerCalls == 1) {
            ToolCall call;
            call.id = "t1";
            call.name = "missing";
            call.arguments = Json::object();
            std::vector<ContentBlock> content;
            content.push_back(ContentBlock::makeToolCall(call));
            stream.push(AssistantMessageEvent::makeDone("toolUse", createAssistantMessage(content, "toolUse")));
        } else {
            (void)llmContext;
            stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("ok")));
        }
        return stream;
    };

    std::vector<MessagePtr> messages =
        runAgentLoop(prompts, context, config, [](const AgentEvent&) {}, AbortSignalPtr(), streamFn);

    CHECK_EQ(providerCalls, 2);
    CHECK_EQ(prepareRequestCalls, 2);
    CHECK_EQ(prepareNextTurnCalls, 1);
    CHECK_EQ(steeringPolls, 4);
    bool sawSteered = false;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i]->role() == "user") {
            std::shared_ptr<UserMessage> user = std::dynamic_pointer_cast<UserMessage>(messages[i]);
            if (user && contentText(user->content) == "steered") sawSteered = true;
        }
    }
    CHECK(sawSteered);
}

TEST(agent_loop_stops_when_every_result_terminates) {
    AgentTool tool = makeEchoTool("echo", NULL);
    tool.execute = [](const std::string&, const Json&, AbortSignalPtr, ToolUpdateFn) {
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText("done"));
        result.hasDetails = true;
        result.details = Json::object();
        result.terminate = true;
        return result;
    };
    AgentContext context;
    context.tools.push_back(tool);
    std::vector<MessagePtr> prompts;
    prompts.push_back(createUserMessage("run"));
    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;
    int providerCalls = 0;
    StreamFn streamFn = [&providerCalls](const Model&, const TranscriptContext&, const StreamOptions&) {
        providerCalls++;
        AssistantMessageEventStream stream;
        ToolCall call;
        call.id = "tool-1";
        call.name = "echo";
        call.arguments = Json::object();
        call.arguments["value"] = "x";
        std::vector<ContentBlock> content;
        content.push_back(ContentBlock::makeToolCall(call));
        stream.push(AssistantMessageEvent::makeDone("toolUse", createAssistantMessage(content, "toolUse")));
        return stream;
    };
    runAgentLoop(prompts, context, config, [](const AgentEvent&) {}, AbortSignalPtr(), streamFn);
    CHECK_EQ(providerCalls, 1);
}

TEST(agent_loop_run_tool_call_validation_hooks_missing) {
    AgentTool echo = makeEchoTool("echo", NULL);
    echo.hasOutputSchema = true;
    echo.outputSchema = stringPropertySchema("value");
    echo.execute = [](const std::string&, const Json& params, AbortSignalPtr, ToolUpdateFn onUpdate) {
        AgentToolResult partial;
        partial.content.push_back(ContentBlock::makeText("partial"));
        partial.hasDetails = true;
        partial.details = Json::object();
        if (onUpdate) onUpdate(partial);
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText(params.value("value", std::string())));
        result.hasDetails = true;
        result.details = Json::object();
        result.hasStructuredContent = true;
        result.structuredContent = Json::object();
        result.structuredContent["value"] = params.value("value", std::string());
        return result;
    };
    AgentTool failing;
    failing.name = "failing";
    failing.label = "Failing";
    failing.description = "Returns an error result";
    failing.parameters = objectSchema();
    failing.execute = [](const std::string&, const Json&, AbortSignalPtr, ToolUpdateFn) {
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText("bad"));
        result.hasDetails = true;
        result.details = Json::object();
        result.details["partial"] = true;
        result.isError = true;
        return result;
    };

    std::vector<std::string> hookCalls;
    std::vector<AgentToolResult> updates;
    RunToolCallOptions options;
    options.tools.push_back(echo);
    options.tools.push_back(failing);
    options.assistantMessage = createAssistantMessage(std::vector<ContentBlock>());
    options.onUpdate = [&updates](const AgentToolResult& partial) { updates.push_back(partial); };
    options.beforeToolCall = [&hookCalls](BeforeToolCallContext& ctx, AbortSignalPtr) {
        hookCalls.push_back("before " + ctx.toolCall.id);
        BeforeToolCallResult r;
        if (ctx.args.find("value") != ctx.args.end() && ctx.args["value"] == Json("blocked")) {
            r.block = true;
            r.hasReason = true;
            r.reason = "nope";
        }
        return r;
    };
    options.afterToolCall = [&hookCalls](AfterToolCallContext& ctx, AbortSignalPtr) {
        hookCalls.push_back("after " + ctx.toolCall.id);
        return AfterToolCallResult();
    };

    ToolCall callA;
    callA.id = "a";
    callA.name = "echo";
    callA.arguments = Json::object();
    callA.arguments["value"] = "a";
    AgentToolCallOutcome a = runToolCall(callA, options);
    CHECK(!a.isError);
    CHECK_EQ(a.result.content[0].text, "a");
    CHECK(a.result.hasStructuredContent);
    CHECK_EQ(a.result.structuredContent["value"], Json("a"));

    ToolCall callB;
    callB.id = "b";
    callB.name = "echo";
    callB.arguments = Json::object();
    Json nested = Json::object();
    nested["nested"] = true;
    callB.arguments["value"] = nested;
    AgentToolCallOutcome b = runToolCall(callB, options);
    CHECK(b.isError);

    ToolCall callC;
    callC.id = "c";
    callC.name = "echo";
    callC.arguments = Json::object();
    callC.arguments["value"] = "blocked";
    AgentToolCallOutcome c = runToolCall(callC, options);
    CHECK(c.isError);
    CHECK_EQ(c.result.content[0].text, "nope");

    ToolCall callD;
    callD.id = "d";
    callD.name = "missing";
    callD.arguments = Json::object();
    AgentToolCallOutcome d = runToolCall(callD, options);
    CHECK(d.isError);
    CHECK_EQ(d.result.content[0].text, "Tool missing not found");

    ToolCall callE;
    callE.id = "e";
    callE.name = "failing";
    callE.arguments = Json::object();
    AgentToolCallOutcome e = runToolCall(callE, options);
    CHECK(e.isError);
    CHECK(e.result.hasDetails && e.result.details["partial"] == Json(true));

    CHECK_EQ(updates.size(), 1u);
    CHECK_EQ(updates[0].content[0].text, "partial");
    CHECK_EQ(hookCalls.size(), 5u);
    CHECK_EQ(hookCalls[0], "before a");
    CHECK_EQ(hookCalls[1], "after a");
    CHECK_EQ(hookCalls[2], "before c");
    CHECK_EQ(hookCalls[3], "before e");
    CHECK_EQ(hookCalls[4], "after e");
}

TEST(agent_loop_run_tool_call_missing_tool_error_and_after_overrides) {
    AgentTool echo = makeEchoTool("echo", NULL);
    echo.execute = [](const std::string&, const Json& params, AbortSignalPtr, ToolUpdateFn) {
        AgentToolResult result;
        result.content.push_back(ContentBlock::makeText("original"));
        result.hasDetails = true;
        result.details = Json::object();
        result.hasStructuredContent = true;
        result.structuredContent = Json::object();
        result.structuredContent["value"] = params.value("value", std::string());
        return result;
    };
    RunToolCallOptions options;
    options.tools.push_back(echo);
    options.assistantMessage = createAssistantMessage(std::vector<ContentBlock>());
    options.missingToolError = [](const ToolCall& call) -> std::string {
        return call.name == "hidden" ? "Call hidden from a script" : std::string();
    };
    ToolCall hiddenCall;
    hiddenCall.id = "a";
    hiddenCall.name = "hidden";
    hiddenCall.arguments = Json::object();
    AgentToolCallOutcome hidden = runToolCall(hiddenCall, options);
    CHECK(hidden.isError);
    CHECK_EQ(hidden.result.content[0].text, "Call hidden from a script");

    // afterToolCall replacements
    struct Case {
        int mode;
        bool expectsStructured;
        std::string expectsValue;
    };
    std::vector<int> modes;
    modes.push_back(0);  // content only -> drops structuredContent
    modes.push_back(1);  // structuredContent only
    modes.push_back(2);  // both
    modes.push_back(3);  // details only
    for (size_t i = 0; i < modes.size(); ++i) {
        options.afterToolCall = [&modes, i](AfterToolCallContext&, AbortSignalPtr) {
            AfterToolCallResult r;
            if (modes[i] == 0) {
                r.hasContent = true;
                r.content.push_back(ContentBlock::makeText("redacted"));
            } else if (modes[i] == 1) {
                r.hasStructuredContent = true;
                r.structuredContent = Json::object();
                r.structuredContent["value"] = "replaced";
            } else if (modes[i] == 2) {
                r.hasContent = true;
                r.content.push_back(ContentBlock::makeText("redacted"));
                r.hasStructuredContent = true;
                r.structuredContent = Json::object();
                r.structuredContent["value"] = "both";
            } else {
                r.hasDetails = true;
                r.details = Json::object();
                r.details["note"] = "kept";
            }
            return r;
        };
        ToolCall call;
        call.id = "x";
        call.name = "echo";
        call.arguments = Json::object();
        call.arguments["value"] = "original";
        AgentToolCallOutcome outcome = runToolCall(call, options);
        if (modes[i] == 0) {
            CHECK(!outcome.result.hasStructuredContent);
        } else if (modes[i] == 1) {
            CHECK_EQ(outcome.result.structuredContent["value"], Json("replaced"));
        } else if (modes[i] == 2) {
            CHECK_EQ(outcome.result.structuredContent["value"], Json("both"));
        } else {
            CHECK_EQ(outcome.result.structuredContent["value"], Json("original"));
        }
    }
}

TEST(agent_loop_continue_errors) {
    AgentContext empty;
    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;
    CHECK_THROWS(runAgentLoopContinue(empty, config, [](const AgentEvent&) {}, AbortSignalPtr(),
                                      StreamFn()));

    AgentContext assistantContext;
    assistantContext.messages.push_back(createAssistantText("hi"));
    CHECK_THROWS(runAgentLoopContinue(assistantContext, config, [](const AgentEvent&) {},
                                      AbortSignalPtr(), StreamFn()));
}

TEST(agent_loop_continue_from_user_without_prompt_events) {
    AgentContext context;
    context.messages.push_back(createUserMessage("hello"));
    AgentLoopConfig config;
    config.model = createModel();
    config.convertToLlm = identityConverter;
    std::vector<std::string> types;
    StreamFn streamFn = [](const Model&, const TranscriptContext&, const StreamOptions&) {
        AssistantMessageEventStream stream;
        stream.push(AssistantMessageEvent::makeDone("stop", createAssistantText("ok")));
        return stream;
    };
    std::vector<MessagePtr> messages = runAgentLoopContinue(
        context, config,
        [&types](const AgentEvent& e) {
            if (e.type == AgentEvent::Type::AgentStart) types.push_back("agent_start");
            if (e.type == AgentEvent::Type::TurnStart) types.push_back("turn_start");
            if (e.type == AgentEvent::Type::MessageStart) types.push_back("message_start");
        },
        AbortSignalPtr(), streamFn);
    CHECK_EQ(types.size(), 3u);
    CHECK_EQ(types[0], "agent_start");
    CHECK_EQ(types[1], "turn_start");
    CHECK_EQ(types[2], "message_start");
    CHECK_EQ(messages.size(), 1u);
}
