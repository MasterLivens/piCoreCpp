#include "test_harness.hpp"
#include "mock_http.hpp"

#include <algorithm>
#include <chrono>
#include <set>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include <pi/agent/agent_loop.hpp>
#include <pi/ai/event_stream.hpp>
#include <pi/ai/transcript.hpp>
#include <pi/coding/agent_session.hpp>
#include <pi/coding/messages.hpp>
#include <pi/coding/models.hpp>
#include <pi/coding/providers.hpp>
#include <pi/coding/session.hpp>
#include <pi/coding/system_prompt.hpp>
#include <pi/coding/tools.hpp>
#include <pi/coding/util.hpp>

using namespace pi::ai;
using namespace pi::agent;
using namespace pi::coding;
using namespace pi_testing;

namespace {

std::string makeTempDir() {
    char tmpl[] = "/tmp/pi_cpp_test_XXXXXX";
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

std::string readAll(const std::string& path) {
    std::string content;
    std::string error;
    readFileText(path, content, error);
    return content;
}

std::vector<Json> readLines(const std::string& path) {
    std::vector<Json> out;
    std::string content = readAll(path);
    std::vector<std::string> lines = splitLines(content);
    for (size_t i = 0; i < lines.size(); ++i) {
        if (trimText(lines[i]).empty()) continue;
        Json parsed = Json::parse(lines[i], nullptr, false);
        if (!parsed.is_discarded()) out.push_back(parsed);
    }
    return out;
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

AgentTool findToolByName(const std::vector<AgentTool>& tools, const std::string& name) {
    for (size_t i = 0; i < tools.size(); ++i) {
        if (tools[i].name == name) return tools[i];
    }
    return AgentTool();
}

Json toolResultJson(const AgentToolResult& result) {
    Json j = Json::object();
    Json content = Json::array();
    for (size_t i = 0; i < result.content.size(); ++i) content.push_back(result.content[i].toJson());
    j["content"] = content;
    if (result.hasDetails) j["details"] = result.details;
    return j;
}

Json runTool(const AgentTool& tool, const Json& args, bool* isError = NULL) {
    RunToolCallOptions options;
    options.tools.push_back(tool);
    ToolCall call;
    call.id = "call-1";
    call.name = tool.name;
    call.arguments = args;
    AgentToolCallOutcome outcome = runToolCall(call, options);
    if (isError) *isError = outcome.isError;
    return toolResultJson(outcome.result);
}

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

std::string openAiToolCallSse(const std::string& id, const std::string& name,
                              const std::string& arguments, const std::string& finishReason) {
    std::string body;
    Json chunk = Json::object();
    Json choice = Json::object();
    choice["index"] = 0;
    Json delta = Json::object();
    Json toolCall = Json::object();
    toolCall["index"] = 0;
    toolCall["id"] = id;
    toolCall["type"] = "function";
    Json fn = Json::object();
    fn["name"] = name;
    fn["arguments"] = arguments;
    toolCall["function"] = fn;
    Json toolCalls = Json::array();
    toolCalls.push_back(toolCall);
    delta["tool_calls"] = toolCalls;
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
    finishChoice["finish_reason"] = finishReason;
    Json finishChoices = Json::array();
    finishChoices.push_back(finishChoice);
    finish["choices"] = finishChoices;
    body += sseLine(finish);
    body += "data: [DONE]\n\n";
    return body;
}

}  // namespace

TEST(session_file_format_and_reload) {
    const std::string temp = makeTempDir();
    CHECK(!temp.empty());
    std::unique_ptr<SessionManager> sessions =
        SessionManager::create(temp, true, temp, "", "", "");
    const std::string sessionId = sessions->sessionId();
    CHECK(!sessionId.empty());
    sessions->appendModelChange("openai", "gpt-4o");
    sessions->appendThinkingLevelChange("high");

    std::shared_ptr<SystemMessage> system(new SystemMessage());
    system->content = "";
    system->hasSections = true;
    system->sections = Json::object();
    system->sections["preamble"] = "prompt";
    system->hasToolsAdded = true;
    ToolDef tool;
    tool.name = "read";
    tool.description = "Read";
    tool.parameters = Json::object();
    tool.parameters["type"] = "object";
    system->toolsAdded.push_back(tool);
    system->timestamp = 1;
    sessions->appendMessage(system);

    std::shared_ptr<UserMessage> user(new UserMessage());
    user->content = "Hello";
    user->timestamp = 2;
    const std::string userId = sessions->appendMessage(user);

    std::shared_ptr<AssistantMessage> assistant(new AssistantMessage());
    assistant->content.push_back(ContentBlock::makeText("Hi!"));
    assistant->api = "openai-completions";
    assistant->provider = "openai";
    assistant->model = "gpt-4o";
    assistant->usage = Usage::empty();
    assistant->stopReason = "stop";
    assistant->timestamp = 3;
    const std::string assistantId = sessions->appendMessage(assistant);

    sessions->appendSessionInfo("my session");
    sessions->appendCustomMessageEntry("ext", "Injected context", true, false, Json());
    const std::string file = sessions->sessionFile();
    CHECK(!file.empty());
    CHECK(pathExists(file));
    CHECK_EQ(sessions->sessionName(), "my session");

    std::vector<Json> lines = readLines(file);
    CHECK(lines.size() >= 4u);
    if (!lines.empty()) {
        CHECK_EQ(lines[0].value("type", std::string()), "session");
        CHECK_EQ(lines[0].value("version", 0), 3);
        CHECK_EQ(lines[0].value("id", std::string()), sessionId);
        CHECK_EQ(lines[0].value("cwd", std::string()), temp);
        CHECK_EQ(lines[0].value("timestamp", std::string()).size() > 0, true);
    }
    // Parent chain: each entry points at the previous entry id.
    for (size_t i = 2; i < lines.size(); ++i) {
        CHECK_EQ(lines[i].value("parentId", std::string()),
                 lines[i - 1].value("id", std::string()));
    }
    CHECK_EQ(lines[lines.size() - 1].value("type", std::string()), "custom_message");

    std::unique_ptr<SessionManager> reloaded =
        SessionManager::create(temp, true, temp, file, "", "");
    CHECK_EQ(reloaded->sessionId(), sessionId);
    CHECK_EQ(reloaded->sessionName(), "my session");
    SessionContext context = reloaded->buildSessionContext();
    CHECK_EQ(context.thinkingLevel, "high");
    CHECK(context.hasModel);
    CHECK_EQ(context.modelProvider, "openai");
    CHECK_EQ(context.modelId, "gpt-4o");
    CHECK_EQ(context.messages.size(), 4u);  // system, user, assistant, custom_message
    if (context.messages.size() == 4u) {
        CHECK_EQ(context.messages[0]->role(), "system");
        CHECK_EQ(context.messages[1]->role(), "user");
        CHECK_EQ(context.messages[2]->role(), "assistant");
        CHECK_EQ(context.messages[3]->role(), "custom");
        Json custom = context.messages[3]->toJson();
        CHECK_EQ(custom["customType"], Json("ext"));
        CHECK_EQ(custom["content"], Json("Injected context"));
        CHECK_EQ(custom["display"], Json(true));
    }
    // Tree has a single root chain.
    Json tree = reloaded->tree();
    CHECK(tree.is_array() && tree.size() == 1u);
    if (tree.is_array() && tree.size() == 1u) {
        Json node = tree[0];
        int depth = 0;
        while (node["children"].is_array() && !node["children"].empty()) {
            node = node["children"][0];
            depth++;
        }
        CHECK(depth >= 4);
    }
    removeAll(temp);
}

TEST(session_compaction_and_context_projection) {
    const std::string temp = makeTempDir();
    std::unique_ptr<SessionManager> sessions =
        SessionManager::create(temp, false, temp, "", "", "");
    std::shared_ptr<UserMessage> u1(new UserMessage());
    u1->content = "one";
    sessions->appendMessage(u1);
    std::shared_ptr<AssistantMessage> a1(new AssistantMessage());
    a1->content.push_back(ContentBlock::makeText("reply1"));
    a1->stopReason = "stop";
    sessions->appendMessage(a1);
    std::shared_ptr<UserMessage> u2(new UserMessage());
    u2->content = "two";
    const std::string keptId = sessions->appendMessage(u2);
    std::shared_ptr<AssistantMessage> a2(new AssistantMessage());
    a2->content.push_back(ContentBlock::makeText("reply2"));
    a2->stopReason = "stop";
    sessions->appendMessage(a2);

    Json checkpoint = Json::object();
    checkpoint["role"] = "system";
    checkpoint["content"] = "checkpoint prompt";
    checkpoint["timestamp"] = 1;
    const std::string compactionId =
        sessions->appendCompaction("summary text", keptId, 10000, true, checkpoint, false, Json(),
                                   false, Usage::empty(), false);
    CHECK(!compactionId.empty());
    std::vector<Json> contextEntries = sessions->buildContextEntries();
    CHECK_EQ(contextEntries.size(), 3u);  // compaction, u2, a2
    SessionContext context = sessions->buildSessionContext();
    CHECK_EQ(context.messages.size(), 4u);  // checkpoint system, compactionSummary, u2, a2
    if (context.messages.size() == 4u) {
        Json sys = context.messages[0]->toJson();
        CHECK_EQ(sys["role"], Json("system"));
        CHECK_EQ(sys["content"], Json("checkpoint prompt"));
        Json summary = context.messages[1]->toJson();
        CHECK_EQ(summary["role"], Json("compactionSummary"));
        CHECK_EQ(summary["summary"], Json("summary text"));
        Json u2m = context.messages[2]->toJson();
        CHECK_EQ(u2m["role"], Json("user"));
        CHECK_EQ(u2m["content"], Json("two"));
    }
    // convertToLlm maps the custom summary into a user message with the prefix.
    std::vector<MessagePtr> llm = convertToLlm(context.messages);
    CHECK_EQ(llm.size(), 4u);
    if (llm.size() == 4u) {
        Json m = llm[1]->toJson();
        CHECK_EQ(m["role"], Json("user"));
        CHECK(contains(m["content"][0]["text"].get<std::string>(), "compacted"));
    }
    removeAll(temp);
}

TEST(session_context_edits) {
    const std::string temp = makeTempDir();
    std::unique_ptr<SessionManager> sessions =
        SessionManager::create(temp, false, temp, "", "", "");
    std::shared_ptr<UserMessage> u(new UserMessage());
    u->content = "original user";
    const std::string userId = sessions->appendMessage(u);
    std::shared_ptr<AssistantMessage> a(new AssistantMessage());
    a->content.push_back(ContentBlock::makeText("original reply"));
    a->stopReason = "stop";
    const std::string assistantId = sessions->appendMessage(a);

    sessions->appendContextEdit(userId, Json(nullptr));
    SessionContext context = sessions->buildSessionContext();
    CHECK_EQ(context.messages.size(), 1u);
    if (!context.messages.empty()) CHECK_EQ(context.messages[0]->role(), "assistant");

    Json replacement = Json::object();
    replacement["content"] = "edited reply";
    sessions->appendContextEdit(assistantId, replacement);
    context = sessions->buildSessionContext();
    CHECK_EQ(context.messages.size(), 1u);
    if (!context.messages.empty()) {
        Json j = context.messages[0]->toJson();
        CHECK_EQ(j["role"], Json("assistant"));
        CHECK_EQ(j["content"][0]["type"], Json("text"));
        CHECK_EQ(j["content"][0]["text"], Json("edited reply"));
    }
    // Branch-relative: a new edit replacing the user again with content brings it back.
    Json userReplacement = Json::object();
    userReplacement["content"] = "edited user";
    sessions->appendContextEdit(userId, userReplacement);
    context = sessions->buildSessionContext();
    CHECK_EQ(context.messages.size(), 2u);
    if (context.messages.size() == 2u) {
        CHECK_EQ(context.messages[0]->toJson()["content"], Json("edited user"));
        CHECK_EQ(context.messages[1]->toJson()["content"][0]["text"], Json("edited reply"));
    }
    CHECK_THROWS(sessions->appendContextEdit("missing", Json(nullptr)));
    removeAll(temp);
}

TEST(session_v1_migration) {
    const std::string temp = makeTempDir();
    const std::string file = joinPath(temp, "old.jsonl");
    std::string content;
    content += "{\"type\":\"session\",\"id\":\"legacy\",\"timestamp\":\"2024-01-01T00:00:00.000Z\",\"cwd\":\"/tmp\"}\n";
    content += "{\"type\":\"message\",\"timestamp\":\"2024-01-01T00:00:01.000Z\",\"message\":{\"role\":\"user\",\"content\":\"hi\",\"timestamp\":1}}\n";
    content += "{\"type\":\"message\",\"timestamp\":\"2024-01-01T00:00:02.000Z\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"hello\"}],\"api\":\"x\",\"provider\":\"y\",\"model\":\"z\",\"usage\":{\"input\":0,\"output\":0,\"cacheRead\":0,\"cacheWrite\":0,\"totalTokens\":0,\"cost\":{\"input\":0,\"output\":0,\"cacheRead\":0,\"cacheWrite\":0,\"total\":0}},\"stopReason\":\"stop\",\"timestamp\":2}}\n";
    std::string error;
    CHECK(writeFileText(file, content, error));
    std::unique_ptr<SessionManager> sessions =
        SessionManager::create(temp, true, temp, file, "", "");
    Json header = sessions->header();
    CHECK_EQ(header.value("version", 0), 3);
    std::vector<Json> entries = sessions->entries();
    CHECK_EQ(entries.size(), 2u);
    if (entries.size() == 2u) {
        CHECK(entries[0].find("id") != entries[0].end());
        CHECK(entries[1].value("parentId", std::string()) ==
              entries[0].value("id", std::string()));
    }
    SessionContext context = sessions->buildSessionContext();
    CHECK_EQ(context.messages.size(), 2u);
    removeAll(temp);
}

TEST(tools_write_read_edit_ls_find_grep_bash) {
    const std::string temp = makeTempDir();
    std::vector<AgentTool> tools = createBuiltinTools(temp);
    CHECK_EQ(tools.size(), 7u);
    CHECK_EQ(tools[0].name, "read");
    std::set<std::string> names;
    for (size_t i = 0; i < tools.size(); ++i) names.insert(tools[i].name);
    CHECK(names.count("read") && names.count("write") && names.count("edit") &&
          names.count("bash") && names.count("grep") && names.count("find") &&
          names.count("ls"));

    AgentTool writeTool = findToolByName(tools, "write");
    AgentTool readTool = findToolByName(tools, "read");
    AgentTool editTool = findToolByName(tools, "edit");
    AgentTool bashTool = findToolByName(tools, "bash");
    AgentTool lsTool = findToolByName(tools, "ls");
    AgentTool findTool = findToolByName(tools, "find");
    AgentTool grepTool = findToolByName(tools, "grep");

    bool isError = false;
    Json writeArgs = Json::object();
    writeArgs["path"] = "sub/a.txt";
    writeArgs["content"] = "line1\nline2\nline3\n";
    Json written = runTool(writeTool, writeArgs, &isError);
    CHECK(!isError);
    CHECK_EQ(written["content"][0]["text"], Json("Successfully wrote to sub/a.txt"));
    CHECK(pathExists(joinPath(temp, "sub/a.txt")));
    CHECK_EQ(readAll(joinPath(temp, "sub/a.txt")), "line1\nline2\nline3\n");

    Json readArgs = Json::object();
    readArgs["path"] = "sub/a.txt";
    Json readResult = runTool(readTool, readArgs, &isError);
    CHECK(!isError);
    CHECK_EQ(readResult["content"][0]["text"], Json("line1\nline2\nline3\n"));

    Json readRange = Json::object();
    readRange["path"] = "sub/a.txt";
    readRange["offset"] = 2;
    readRange["limit"] = 1;
    readResult = runTool(readTool, readRange, &isError);
    CHECK(!isError);
    CHECK(contains(readResult["content"][0]["text"].get<std::string>(), "line2"));
    CHECK(contains(readResult["content"][0]["text"].get<std::string>(), "Use offset=3"));

    Json missing = Json::object();
    missing["path"] = "nope.txt";
    runTool(readTool, missing, &isError);
    CHECK(isError);

    // Edit via prepareArguments (legacy oldText/newText converted to edits[]).
    Json editArgs = Json::object();
    editArgs["path"] = "sub/a.txt";
    editArgs["oldText"] = "line2";
    editArgs["newText"] = "LINE2";
    Json editResult = runTool(editTool, editArgs, &isError);
    CHECK(!isError);
    CHECK(contains(editResult["content"][0]["text"].get<std::string>(), "Successfully replaced 1 block"));
    CHECK(contains(readAll(joinPath(temp, "sub/a.txt")), "LINE2"));
    CHECK(!contains(readAll(joinPath(temp, "sub/a.txt")), "line2"));

    // Non-unique match fails.
    Json dupArgs = Json::object();
    dupArgs["path"] = "sub/dup.txt";
    dupArgs["content"] = "aa aa";
    runTool(writeTool, dupArgs, &isError);
    CHECK(!isError);
    Json badEdit = Json::object();
    badEdit["path"] = "sub/dup.txt";
    badEdit["edits"] = Json::array();
    Json oneEdit = Json::object();
    oneEdit["oldText"] = "aa";
    oneEdit["newText"] = "b";
    badEdit["edits"].push_back(oneEdit);
    runTool(editTool, badEdit, &isError);
    CHECK(isError);

    // Bash success and failure.
    Json bashArgs = Json::object();
    bashArgs["command"] = "echo hello";
    Json bashResult = runTool(bashTool, bashArgs, &isError);
    CHECK(!isError);
    CHECK(contains(bashResult["content"][0]["text"].get<std::string>(), "hello"));

    Json bashFail = Json::object();
    bashFail["command"] = "exit 3";
    bashResult = runTool(bashTool, bashFail, &isError);
    CHECK(isError);
    CHECK(contains(bashResult["content"][0]["text"].get<std::string>(), "Command exited with code 3"));

    // ls / find / grep.
    Json lsArgs = Json::object();
    lsArgs["path"] = "sub";
    Json lsResult = runTool(lsTool, lsArgs, &isError);
    CHECK(!isError);
    CHECK_EQ(lsResult["content"][0]["text"], Json("a.txt\ndup.txt"));

    Json mkdirArgs = Json::object();
    mkdirArgs["path"] = "dir2/file.md";
    mkdirArgs["content"] = "markdown";
    runTool(writeTool, mkdirArgs, &isError);
    Json findArgs = Json::object();
    findArgs["pattern"] = "*.txt";
    Json findResult = runTool(findTool, findArgs, &isError);
    CHECK(!isError);
    std::string found = findResult["content"][0]["text"].get<std::string>();
    CHECK(contains(found, "sub/a.txt"));
    CHECK(contains(found, "sub/dup.txt"));
    CHECK(!contains(found, "file.md"));

    Json grepArgs = Json::object();
    grepArgs["pattern"] = "LINE2";
    grepArgs["path"] = "sub";
    Json grepResult = runTool(grepTool, grepArgs, &isError);
    CHECK(!isError);
    CHECK_EQ(grepResult["content"][0]["text"], Json("a.txt:2: LINE2"));

    Json grepEmpty = Json::object();
    grepEmpty["pattern"] = "zzz-no-match";
    grepResult = runTool(grepTool, grepEmpty, &isError);
    CHECK(!isError);
    CHECK_EQ(grepResult["content"][0]["text"], Json("No matches found"));
    removeAll(temp);
}

TEST(system_prompt_and_messages_helpers) {
    Model model = makeModel("openai", "gpt-4o");
    std::vector<ToolDef> tools;
    for (size_t i = 0; i < 2; ++i) {
        ToolDef t;
        t.name = i == 0 ? "read" : "bash";
        t.description = "tool";
        t.parameters = Json::object();
        tools.push_back(t);
    }
    SystemPromptState state = buildSystemPromptState("/tmp/project", model, tools, "extra");
    CHECK(state.hasSections);
    CHECK(state.sections.is_object());
    CHECK(contains(state.sections["preamble"].get<std::string>(), "coding assistant"));
    CHECK(contains(state.sections["tools"].get<std::string>(), "- read:"));
    CHECK(contains(state.sections["model"].get<std::string>(), "gpt-4o"));
    CHECK_EQ(state.sections["cwd"], Json("<cwd>\n/tmp/project\n</cwd>"));
    CHECK(state.sections.find("addendum") != state.sections.end());

    Json previous = Json::object();
    previous["preamble"] = "a";
    previous["old"] = "x";
    Json current = Json::object();
    current["preamble"] = "b";
    bool hasChanges = false;
    Json patch = diffSystemPromptSections(previous, current, hasChanges);
    CHECK(hasChanges);
    CHECK_EQ(patch["preamble"], Json("b"));
    CHECK(patch["old"].is_null());

    // convertToLlm custom roles
    std::vector<MessagePtr> messages;
    Json bashPayload = Json::object();
    bashPayload["role"] = "bashExecution";
    bashPayload["command"] = "ls";
    bashPayload["output"] = "file.txt";
    bashPayload["exitCode"] = 0;
    bashPayload["cancelled"] = false;
    bashPayload["truncated"] = false;
    bashPayload["timestamp"] = 1;
    messages.push_back(MessagePtr(new CustomMessage(bashPayload)));
    Json excluded = bashPayload;
    excluded["excludeFromContext"] = true;
    messages.push_back(MessagePtr(new CustomMessage(excluded)));
    Json branch = Json::object();
    branch["role"] = "branchSummary";
    branch["summary"] = "branch";
    branch["fromId"] = "x";
    branch["timestamp"] = 2;
    messages.push_back(MessagePtr(new CustomMessage(branch)));
    std::vector<MessagePtr> llm = convertToLlm(messages);
    CHECK_EQ(llm.size(), 2u);
    if (llm.size() == 2u) {
        Json first = llm[0]->toJson();
        CHECK_EQ(first["role"], Json("user"));
        CHECK(contains(first["content"][0]["text"].get<std::string>(), "Ran `ls`"));
        CHECK(contains(first["content"][0]["text"].get<std::string>(), "file.txt"));
        CHECK(contains(llm[1]->toJson()["content"][0]["text"].get<std::string>(), "<summary>"));
    }
}

TEST(provider_openai_stream_text_and_tool_call) {
    MockHttpServer server;
    std::string body = openAiTextSse("Hello world");
    server.start([body](const std::string&) {
        MockResponse r;
        r.body = body;
        return r;
    });

    Model model = makeModel("openai", "mock", "openai-completions", server.baseUrl());
    Context ctx;
    ctx.hasSystemPrompt = true;
    ctx.systemPrompt = "sys";
    std::shared_ptr<UserMessage> user(new UserMessage());
    user->content = "hi";
    ctx.messages.push_back(user);
    TranscriptContext transcript = normalizeContext(ctx);

    StreamOptions options;
    options.hasApiKey = true;
    options.apiKey = "test-key";
    StreamFn fn = makeOpenAICompletionsStreamFn();
    AssistantMessageEventStream stream = fn(model, transcript, options);
    std::vector<std::string> types;
    AssistantMessageEvent e;
    while (stream.next(e)) types.push_back(e.typeName());
    AssistantMessage result = stream.result();
    CHECK_EQ(result.stopReason, "stop");
    CHECK_EQ(result.content.size(), 1u);
    if (!result.content.empty()) CHECK_EQ(result.content[0].text, "Hello world");
    CHECK_EQ(result.usage.input, 10.0);
    CHECK_EQ(result.usage.output, 2.0);
    CHECK_EQ(result.usage.totalTokens, 12.0);
    CHECK(types.size() >= 4u);
    std::string request = server.lastRequest();
    CHECK(contains(request, "Authorization: Bearer test-key"));
    Json reqBody = Json::parse(requestBody(request), nullptr, false);
    CHECK(!reqBody.is_discarded());
    if (!reqBody.is_discarded()) {
        CHECK_EQ(reqBody["model"], Json("mock"));
        CHECK_EQ(reqBody["stream"], Json(true));
        CHECK(reqBody["messages"].is_array() && reqBody["messages"].size() == 2u);
        CHECK_EQ(reqBody["messages"][0]["role"], Json("system"));
        CHECK_EQ(reqBody["messages"][0]["content"], Json("sys"));
        CHECK_EQ(reqBody["messages"][1]["role"], Json("user"));
        CHECK_EQ(reqBody["messages"][1]["content"], Json("hi"));
    }

    server.stop();
    MockHttpServer toolServer;
    body = openAiToolCallSse("call_1", "echo", "{\"value\":\"x\"}", "tool_calls");
    toolServer.start([body](const std::string&) {
        MockResponse r;
        r.body = body;
        return r;
    });
    Model toolModel = makeModel("openai", "mock", "openai-completions", toolServer.baseUrl());
    stream = fn(toolModel, transcript, options);
    types.clear();
    bool sawToolCallEnd = false;
    ToolCall endedCall;
    while (stream.next(e)) {
        types.push_back(e.typeName());
        if (e.type == AssistantMessageEvent::Type::ToolCallEnd) {
            sawToolCallEnd = true;
            endedCall = e.toolCall;
        }
    }
    result = stream.result();
    CHECK(sawToolCallEnd);
    CHECK_EQ(endedCall.name, "echo");
    CHECK_EQ(endedCall.arguments["value"], Json("x"));
    CHECK_EQ(result.stopReason, "toolUse");
    CHECK_EQ(result.content.size(), 1u);
    if (!result.content.empty()) {
        CHECK(result.content[0].kind == ContentBlock::Kind::ToolCall);
        CHECK_EQ(result.content[0].toolCall.id, "call_1");
    }
}

TEST(provider_anthropic_stream_text_tool_usage) {
    MockHttpServer server;
    std::string body;
    Json start = Json::object();
    start["type"] = "message_start";
    Json message = Json::object();
    message["id"] = "msg_1";
    Json usage = Json::object();
    usage["input_tokens"] = 10;
    usage["output_tokens"] = 0;
    message["usage"] = usage;
    start["message"] = message;
    body += "event: message_start\ndata: " + start.dump() + "\n\n";

    Json blockStart = Json::object();
    blockStart["type"] = "content_block_start";
    blockStart["index"] = 0;
    Json textBlock = Json::object();
    textBlock["type"] = "text";
    textBlock["text"] = "";
    blockStart["content_block"] = textBlock;
    body += "data: " + blockStart.dump() + "\n\n";

    Json delta = Json::object();
    delta["type"] = "content_block_delta";
    delta["index"] = 0;
    Json textDelta = Json::object();
    textDelta["type"] = "text_delta";
    textDelta["text"] = "Hello";
    delta["delta"] = textDelta;
    body += "data: " + delta.dump() + "\n\n";

    Json stopBlock = Json::object();
    stopBlock["type"] = "content_block_stop";
    stopBlock["index"] = 0;
    body += "data: " + stopBlock.dump() + "\n\n";

    Json toolStart = Json::object();
    toolStart["type"] = "content_block_start";
    toolStart["index"] = 1;
    Json toolBlock = Json::object();
    toolBlock["type"] = "tool_use";
    toolBlock["id"] = "toolu_1";
    toolBlock["name"] = "echo";
    toolBlock["input"] = Json::object();
    toolStart["content_block"] = toolBlock;
    body += "data: " + toolStart.dump() + "\n\n";

    Json toolDelta = Json::object();
    toolDelta["type"] = "content_block_delta";
    toolDelta["index"] = 1;
    Json jsonDelta = Json::object();
    jsonDelta["type"] = "input_json_delta";
    jsonDelta["partial_json"] = "{\"value\":\"x\"}";
    toolDelta["delta"] = jsonDelta;
    body += "data: " + toolDelta.dump() + "\n\n";

    Json toolStop = Json::object();
    toolStop["type"] = "content_block_stop";
    toolStop["index"] = 1;
    body += "data: " + toolStop.dump() + "\n\n";

    Json messageDelta = Json::object();
    messageDelta["type"] = "message_delta";
    Json mdDelta = Json::object();
    mdDelta["stop_reason"] = "tool_use";
    messageDelta["delta"] = mdDelta;
    Json mdUsage = Json::object();
    mdUsage["output_tokens"] = 5;
    messageDelta["usage"] = mdUsage;
    body += "data: " + messageDelta.dump() + "\n\n";

    Json messageStop = Json::object();
    messageStop["type"] = "message_stop";
    body += "data: " + messageStop.dump() + "\n\n";

    server.start([body](const std::string&) {
        MockResponse r;
        r.body = body;
        return r;
    });

    Model model = makeModel("anthropic", "claude-test", "anthropic-messages", server.baseUrl());
    Context ctx;
    ctx.hasSystemPrompt = true;
    ctx.systemPrompt = "sys";
    ToolDef tool;
    tool.name = "echo";
    tool.description = "Echo";
    tool.parameters = Json::object();
    tool.parameters["type"] = "object";
    ctx.tools.push_back(tool);
    std::shared_ptr<UserMessage> user(new UserMessage());
    user->content = "hi";
    ctx.messages.push_back(user);
    TranscriptContext transcript = normalizeContext(ctx);

    StreamOptions options;
    options.hasApiKey = true;
    options.apiKey = "anthropic-key";
    StreamFn fn = makeAnthropicMessagesStreamFn();
    AssistantMessageEventStream stream = fn(model, transcript, options);
    std::vector<std::string> types;
    AssistantMessageEvent e;
    while (stream.next(e)) types.push_back(e.typeName());
    AssistantMessage result = stream.result();
    CHECK_EQ(result.stopReason, "toolUse");
    CHECK_EQ(result.content.size(), 2u);
    if (result.content.size() == 2u) {
        CHECK_EQ(result.content[0].kind, ContentBlock::Kind::Text);
        CHECK_EQ(result.content[0].text, "Hello");
        CHECK_EQ(result.content[1].kind, ContentBlock::Kind::ToolCall);
        CHECK_EQ(result.content[1].toolCall.id, "toolu_1");
        CHECK_EQ(result.content[1].toolCall.name, "echo");
        CHECK_EQ(result.content[1].toolCall.arguments["value"], Json("x"));
    }
    CHECK_EQ(result.usage.input, 10.0);
    CHECK_EQ(result.usage.output, 5.0);
    CHECK(result.hasResponseId && result.responseId == "msg_1");
    std::string request = server.lastRequest();
    CHECK(contains(request, "x-api-key: anthropic-key"));
    Json reqBody = Json::parse(requestBody(request), nullptr, false);
    CHECK(!reqBody.is_discarded());
    if (!reqBody.is_discarded()) {
        CHECK_EQ(reqBody["model"], Json("claude-test"));
        CHECK_EQ(reqBody["system"], Json("sys"));
        CHECK_EQ(reqBody["stream"], Json(true));
        CHECK(reqBody["tools"].is_array() && reqBody["tools"].size() == 1u);
        CHECK_EQ(reqBody["tools"][0]["name"], Json("echo"));
        CHECK(reqBody["messages"].is_array() && reqBody["messages"].size() == 1u);
    }
}

TEST(agent_session_openai_end_tool_and_session_persistence) {
    const std::string temp = makeTempDir();
    MockHttpServer server;
    std::shared_ptr<int> count(new int(0));
    server.start([count](const std::string& request) {
        (void)request;
        (*count)++;
        MockResponse r;
        if (*count == 1) {
            r.body = openAiToolCallSse("call_1", "write", "{\"path\":\"hello.txt\",\"content\":\"hi\"}",
                                       "tool_calls");
        } else {
            r.body = openAiTextSse("Done");
        }
        return r;
    });

    AgentSessionOptions options;
    options.cwd = temp;
    options.persist = true;
    options.customSessionDir = joinPath(temp, "sessions");
    options.hasModelOverride = true;
    options.model = makeModel("openai", "mock", "openai-completions", server.baseUrl());
    options.apiKey = "test-key";
    options.thinkingLevel = "off";
    std::unique_ptr<AgentSession> session = AgentSession::create(options);
    std::mutex eventsMutex;
    std::vector<Json> events;
    session->setEventSink([&events, &eventsMutex](const Json& event) {
        std::lock_guard<std::mutex> lock(eventsMutex);
        events.push_back(event);
    });

    PromptOutcome outcome = session->prompt("please write a file", Json::array(), "");
    CHECK_EQ(outcome.disposition, "started");
    outcome.future.get();
    session->waitForSettle();

    CHECK_EQ(session->lastAssistantText(), "Done");
    CHECK(pathExists(joinPath(temp, "hello.txt")));
    CHECK_EQ(readAll(joinPath(temp, "hello.txt")), "hi");

    std::vector<std::string> eventTypes;
    for (size_t i = 0; i < events.size(); ++i) eventTypes.push_back(events[i].value("type", std::string()));
    auto hasType = [&](const std::string& type) {
        return std::find(eventTypes.begin(), eventTypes.end(), type) != eventTypes.end();
    };
    CHECK(hasType("agent_start"));
    CHECK(hasType("turn_start"));
    CHECK(hasType("message_start"));
    CHECK(hasType("message_update"));
    CHECK(hasType("message_end"));
    CHECK(hasType("tool_execution_start"));
    CHECK(hasType("tool_execution_end"));
    CHECK(hasType("turn_end"));
    CHECK(hasType("agent_end"));
    CHECK(hasType("agent_settled"));
    CHECK_EQ(eventTypes.back(), "agent_settled");
    // message_update is delta-only: no cumulative partial field.
    for (size_t i = 0; i < events.size(); ++i) {
        if (events[i].value("type", std::string()) == "message_update") {
            Json delta = events[i]["assistantMessageEvent"];
            CHECK(delta.find("partial") == delta.end());
            CHECK(events[i].find("usage") != events[i].end());
            break;
        }
    }
    // agent_end includes willRetry false.
    for (size_t i = 0; i < events.size(); ++i) {
        if (events[i].value("type", std::string()) == "agent_end") {
            CHECK_EQ(events[i]["willRetry"], Json(false));
        }
    }

    // Session JSONL persisted: header + system + user + assistant(toolCall) + toolResult + assistant(final).
    const std::string file = session->sessionFile();
    CHECK(!file.empty());
    CHECK(pathExists(file));
    std::vector<Json> lines = readLines(file);
    CHECK(lines.size() >= 6u);
    if (lines.size() >= 6u) {
        CHECK_EQ(lines[0].value("version", 0), 3);
        CHECK_EQ(lines[1].value("type", std::string()), "message");
        CHECK_EQ(lines[1]["message"].value("role", std::string()), "system");
        CHECK(lines[1]["message"].find("sections") != lines[1]["message"].end());
        CHECK_EQ(lines[2]["message"].value("role", std::string()), "user");
        CHECK_EQ(lines[2]["message"]["content"], Json("please write a file"));
        CHECK_EQ(lines[3]["message"].value("role", std::string()), "assistant");
        CHECK_EQ(lines[3]["message"].value("stopReason", std::string()), "toolUse");
        CHECK_EQ(lines[4]["message"].value("role", std::string()), "toolResult");
        CHECK_EQ(lines[4]["message"].value("toolName", std::string()), "write");
        CHECK_EQ(lines[5]["message"].value("role", std::string()), "assistant");
        CHECK_EQ(lines[5]["message"].value("stopReason", std::string()), "stop");
    }

    // Provider request carried tools and auth header.
    std::vector<std::string> requests = server.requests();
    CHECK(requests.size() == 2u);
    if (requests.size() >= 2u) {
        CHECK(contains(requests[0], "Authorization: Bearer test-key"));
        Json firstBody = Json::parse(requestBody(requests[0]), nullptr, false);
        CHECK(!firstBody.is_discarded());
        if (!firstBody.is_discarded()) {
            CHECK(firstBody["tools"].is_array() && firstBody["tools"].size() == 7u);
        }
        Json secondBody = Json::parse(requestBody(requests[1]), nullptr, false);
        if (!secondBody.is_discarded()) {
            bool sawToolRole = false;
            bool sawToolCalls = false;
            for (size_t i = 0; i < secondBody["messages"].size(); ++i) {
                if (secondBody["messages"][i].value("role", std::string()) == "tool") sawToolRole = true;
                if (secondBody["messages"][i].find("tool_calls") != secondBody["messages"][i].end())
                    sawToolCalls = true;
            }
            CHECK(sawToolRole);
            CHECK(sawToolCalls);
        }
    }

    // A second turn reuses the same system prompt (no duplicate system message entries).
    std::vector<Json> beforeEntries = readLines(file);
    PromptOutcome second = session->prompt("again", Json::array(), "");
    second.future.get();
    session->waitForSettle();
    std::vector<Json> afterEntries = readLines(file);
    int systemEntries = 0;
    for (size_t i = 1; i < afterEntries.size(); ++i) {
        if (afterEntries[i].value("type", std::string()) == "message" &&
            afterEntries[i]["message"].value("role", std::string()) == "system") {
            systemEntries++;
        }
    }
    CHECK_EQ(systemEntries, 1);
    CHECK(afterEntries.size() > beforeEntries.size());

    // RPC-style state/stats helpers.
    Json state = session->sessionState();
    CHECK_EQ(state["sessionId"].get<std::string>(), session->sessionId());
    CHECK_EQ(state["isStreaming"], Json(false));
    Json stats = session->sessionStats();
    CHECK_EQ(stats["userMessages"], Json(2));
    CHECK_EQ(stats["assistantMessages"], Json(3));
    removeAll(temp);
    server.stop();
}

TEST(agent_session_anthropic_end_to_end) {
    const std::string temp = makeTempDir();
    MockHttpServer server;
    server.start([](const std::string& request) {
        (void)request;
        MockResponse r;
        std::string body;
        Json start = Json::object();
        start["type"] = "message_start";
        Json message = Json::object();
        message["usage"] = Json::object();
        message["usage"]["input_tokens"] = 4;
        start["message"] = message;
        body += "data: " + start.dump() + "\n\n";
        Json bs = Json::object();
        bs["type"] = "content_block_start";
        bs["index"] = 0;
        Json tb = Json::object();
        tb["type"] = "text";
        tb["text"] = "";
        bs["content_block"] = tb;
        body += "data: " + bs.dump() + "\n\n";
        Json bd = Json::object();
        bd["type"] = "content_block_delta";
        bd["index"] = 0;
        Json td = Json::object();
        td["type"] = "text_delta";
        td["text"] = "Claude reply";
        bd["delta"] = td;
        body += "data: " + bd.dump() + "\n\n";
        Json stop = Json::object();
        stop["type"] = "content_block_stop";
        stop["index"] = 0;
        body += "data: " + stop.dump() + "\n\n";
        Json md = Json::object();
        md["type"] = "message_delta";
        Json mdDelta = Json::object();
        mdDelta["stop_reason"] = "end_turn";
        md["delta"] = mdDelta;
        Json mdUsage = Json::object();
        mdUsage["output_tokens"] = 3;
        md["usage"] = mdUsage;
        body += "data: " + md.dump() + "\n\n";
        Json ms = Json::object();
        ms["type"] = "message_stop";
        body += "data: " + ms.dump() + "\n\n";
        r.body = body;
        return r;
    });

    AgentSessionOptions options;
    options.cwd = temp;
    options.persist = false;
    options.hasModelOverride = true;
    options.model = makeModel("anthropic", "claude-test", "anthropic-messages", server.baseUrl());
    options.apiKey = "test";
    std::unique_ptr<AgentSession> session = AgentSession::create(options);
    PromptOutcome outcome = session->prompt("hello", Json::array(), "");
    outcome.future.get();
    session->waitForSettle();
    CHECK_EQ(session->lastAssistantText(), "Claude reply");
    CHECK(contains(server.lastRequest(), "x-api-key: test"));
    removeAll(temp);
    server.stop();
}
