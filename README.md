# Pi C++11 Port

A C++11 rewrite of the Pi core:

- **Phase A**: `packages/agent` (the agent loop, `Agent` state machine, hooks, queues, abort, proxy stream function) in full.
- **Phase B**: a runnable subset of `packages/coding-agent`: session file format, built-in tools, OpenAI-compatible and Anthropic streaming providers, print/text mode, JSON event mode, and RPC mode.

## Purpose and attribution

This project is an independent C++11 rewrite of the core of Pi, provided as a
learning resource. It gives C++ programmers a concrete way to study Pi's
internal mechanisms (agent loop, agent state machine, event protocol, session
file format, tool runtime, and streaming provider adapters) in a language they
work with.

It is derived from https://github.com/earendil-works/pi (MIT License,
Copyright (c) 2026 Earendil Inc.; see `LICENSE` and `NOTICE`). It is not an
official Pi release and is not affiliated with or endorsed by the Pi project
or Earendil Inc.

## Build

Requires a C++11 compiler and libcurl (`libcurl.so.4` at runtime; headers are vendored in `third_party/curl`).

```bash
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

Binaries:

- `build/coding-agent/pi_cpp` — the CLI (`-p`, `--mode json`, `--mode rpc`).
- Tests: `agent_loop_test`, `agent_test`, `ai_test`, `coding_test`, `cli_test`.

## Layout

```
.
  third_party/nlohmann/json.hpp   JSON (nlohmann/json 3.11.3)
  third_party/curl/include/       libcurl 8.20.0 headers
  ai/                             pi-ai subset: messages, transcript helpers,
                                  event stream, streaming JSON parser, schema
                                  coercion/validation, HTTP client
  agent/                          pi-agent-core port + streamProxy
  coding-agent/                   session store, tools, providers, AgentSession, CLI/RPC
  testing/                        test harness and mock HTTP server
```

## Design

- **Messages** are polymorphic (`Message` / `SystemMessage` / `UserMessage` /
  `AssistantMessage` / `ToolResultMessage` / `CustomMessage`) and serialize to
  the same JSON shapes as `packages/ai/src/types.ts`. Content blocks use a tagged
  struct (`ContentBlock::Kind`) because C++11 has no `std::variant`.
- **Optional fields** use explicit `hasX` flags instead of `std::optional`
  (C++17).
- **Concurrency (model 2)**: `Agent::prompt()` / `continueRun()` return a
  `std::shared_future<void>` and run on a worker thread. Event listeners are
  called synchronously in subscription order on that thread. `steer()`,
  `followUp()` and `abort()` are safe from any thread via mutex-protected queues
  and a shared `AbortSignal`.
- **Streaming**: `AssistantMessageEventStream` is a thread-safe blocking queue
  that is copyable (shared handle), so `StreamFn` can return it by value while a
  provider thread or detached proxy thread pushes events.
- **SSE providers** use a blocking libcurl client on a worker thread. The
  OpenAI adapter (`openai-completions`) and Anthropic adapter
  (`anthropic-messages`) reconstruct the same event protocol
  (`start`/`text_*`/`thinking_*`/`toolcall_*`/`done`/`error`) as `pi-ai`.
  Request payloads and response parsing cover the common cases (text, thinking,
  tool calls, usage, errors); provider-specific extras (prompt caching hints,
  websockets, deferred responses, OpenRouter quirks, etc.) are not ported.
- **Streaming tool arguments** use an incremental JSON parser
  (`StreamingJsonParser` / `ToolCallArgumentsStream`) with the same partial
  snapshot behavior; the final parse repairs control characters/invalid escapes
  and reports malformed input as `argumentsError`.
- **Schema validation** implements a JSON Schema subset with pi-schema-style
  coercion: string/number/boolean/null conversion, single value to array,
  optional null removal, `$ref`/`$defs`, `anyOf`/`oneOf`/`allOf`, `enum`/`const`,
  object/array/string/number bounds and `pattern`.
- **Tools** return the same text results as the TypeScript implementations:
  `read` (2000 lines / 50KB truncation with offset notices, images as base64),
  `write`, `edit` (unique non-overlapping replacements, legacy
  `oldText`/`newText` via `prepareArguments`), `bash` (process-group kill on
  abort/timeout, combined stdout/stderr), `grep`, `find`, `ls`.

## Usage

### CLI

Build once, then run `build/coding-agent/pi_cpp`:

```bash
# Text print mode: print the final assistant reply and exit
./build/coding-agent/pi_cpp --no-session \
  --provider openai --model gpt-4o --base-url https://api.openai.com/v1 \
  -p "Hello"

# DeepSeek example (key from the environment)
export DEEPSEEK_API_KEY=your-key
./build/coding-agent/pi_cpp --no-session -p \
  --provider deepseek --model deepseek-flash \
  "Create a single self-contained HTML file named hello.html in this directory."

# JSON event stream: first line is the session header, then session events
./build/coding-agent/pi_cpp --mode json "List files"

# Persist the session under the default sessions directory
./build/coding-agent/pi_cpp --provider deepseek --model deepseek-flash \
  "Read README.md and summarize it"

# Resume a specific session file
./build/coding-agent/pi_cpp --session ~/.pi/agent/sessions/--path--/<timestamp>_<id>.jsonl -p "Continue"
```

Options: `--mode text|json|rpc`, `-p/--print`, `--provider`, `--model` (also
`provider/model`), `--api`, `--base-url`, `--api-key`, `--thinking`,
`--no-session`, `--session`, `--session-dir`, `--session-id`,
`--parent-session`, `-n/--name`, `--append-system-prompt`, `--help`,
`--version`.

Supported APIs: `openai-completions` (default for OpenAI-compatible endpoints,
including DeepSeek/Groq/xAI/etc.) and `anthropic-messages`. Built-in provider
defaults exist for `openai`, `anthropic`, `deepseek`, `openrouter`, `groq`,
`xai`, `moonshotai`, `zai`, `mistral`; any other provider name works with
`--base-url` and `--api`.

API keys resolve from `--api-key`, else `<PROVIDER>_API_KEY` (with
`ANTHROPIC_API_KEY` / `OPENAI_API_KEY` fallbacks). Unlike the TypeScript
version, the C++ port does not load `~/.pi/agent/auth.json` or `models.json`;
pass keys via `--api-key` or the environment. Session files follow
`~/.pi/agent/sessions/--<encoded cwd>--/<timestamp>_<session-id>.jsonl`
(overridable with `PI_CODING_AGENT_DIR` or `--session-dir`).

Thinking levels are `off|minimal|low|medium|high`; `off` is the default. For
DeepSeek reasoning models the adapter sends `thinking: {type: "disabled"}` when
thinking is off and `{type: "enabled"}` with `reasoning_effort` otherwise.

### RPC mode

`--mode rpc` is a long-lived JSONL process: write one JSON command per line on
stdin and read one JSON record per line from stdout (responses and session
events; diagnostics go to stderr).

```bash
./build/coding-agent/pi_cpp --mode rpc --no-session \
  --provider deepseek --model deepseek-flash --api-key "$DEEPSEEK_API_KEY"
```

```json
{"id":"r1","type":"prompt","message":"Hello"}
{"id":"r2","type":"get_state"}
{"id":"r3","type":"get_last_assistant_text"}
{"id":"r4","type":"abort"}
```

Example response:

```json
{"id":"r1","type":"response","command":"prompt","success":true,"data":{"disposition":"started"}}
```

Events stream after the `prompt` response until `{"type":"agent_settled","aborted":false}`.
Supported commands are listed in the Compatibility section below; unsupported
commands return a normal `success: false` response.

### C++ library API

The project builds three static libraries: `pi_ai`, `pi_agent`, and `pi_coding`.
From another CMake project:

```cmake
add_subdirectory(piCoreCpp)
target_link_libraries(my_app PRIVATE pi_coding)
```

High-level session API (`AgentSession` wires the agent, built-in tools,
providers, session persistence, system prompt, and JSON events):

```cpp
#include <iostream>
#include <memory>
#include <string>

#include <pi/ai/types.hpp>
#include <pi/coding/agent_session.hpp>
#include <pi/coding/models.hpp>
#include <pi/coding/util.hpp>

using namespace pi::coding;

int main() {
    AgentSessionOptions options;
    options.cwd = currentDir();
    options.persist = false;
    options.hasModelOverride = true;
    options.model = makeModel("deepseek", "deepseek-flash");
    options.thinkingLevel = "off";
    // Key may also be passed as options.apiKey; otherwise DEEPSEEK_API_KEY is used.

    std::unique_ptr<AgentSession> session = AgentSession::create(options);
    session->setEventSink([](const ai::Json& event) {
        if (event.value("type", std::string()) == "message_update") {
            const ai::Json& delta = event.at("assistantMessageEvent");
            if (delta.value("type", std::string()) == "text_delta") {
                std::cout << delta.value("delta", std::string()) << std::flush;
            }
        }
    });

    PromptOutcome outcome = session->prompt("Write hello.txt containing hello", ai::Json::array(), "");
    outcome.future.get();
    session->waitForSettle();
    std::cout << "\n" << session->lastAssistantText() << "\n";
    return 0;
}
```

Lower-level entry points:

- `pi/agent/agent.hpp` — stateful `Agent` with queues, hooks, abort, and
  `prompt()` / `continueRun()` returning `std::shared_future<void>`.
- `pi/agent/agent_loop.hpp` — synchronous `runAgentLoop`,
  `runAgentLoopContinue`, and `runToolCall`.
- `pi/agent/types.hpp` — `AgentTool`, `AgentLoopConfig`, events, and hooks.
- `pi/agent/proxy.hpp` — `streamProxy` for a server-side proxy endpoint.
- `pi/coding/providers.hpp` — `makeProviderStreamFn()` and the OpenAI/Anthropic
  streaming adapters.
- `pi/coding/session.hpp` — `SessionManager` (v3 JSONL load/append/context
  building).
- `pi/coding/tools.hpp` — `createBuiltinTools(cwd)` and the individual tool
  factories.

A minimal custom `StreamFn` for tests or embedding looks like:

```cpp
#include <pi/agent/agent.hpp>
#include <pi/agent/stream_fn.hpp>

using namespace pi::agent;

// StreamFn: return an AssistantMessageEventStream; push events from a worker
// thread or synchronously before returning.
StreamFn fake = [](const ai::Model& model, const ai::TranscriptContext&,
                   const ai::StreamOptions&) {
    ai::AssistantMessageEventStream stream;
    auto message = std::make_shared<ai::AssistantMessage>();
    message->api = model.api;
    message->provider = model.provider;
    message->model = model.id;
    message->stopReason = "stop";
    message->timestamp = ai::nowMillis();
    message->content.push_back(ai::ContentBlock::makeText("ok"));
    stream.push(ai::AssistantMessageEvent::makeDone("stop", message));
    return stream;
};

AgentOptions options;
options.hasStreamFn = true;
options.streamFn = fake;
Agent agent(options);
agent.subscribe([](const AgentEvent& event, ai::AbortSignalPtr) {
    // handle lifecycle events
});
agent.prompt("hi").get();
```

See `agent/test/` and `coding-agent/test/` for worked examples of hook order,
parallel tool execution, abort, session compaction, RPC client interaction and
mock HTTP provider tests.

## Compatibility

Compatible with the TypeScript version:

- **Session JSONL (v3)**: header + append-only tree entries with 8-hex ids,
  `parentId` chains, ISO 8601 UTC timestamps, and all entry types
  (`message`, `model_change`, `thinking_level_change`, `usage`, `compaction`,
  `branch_summary`, `custom`, `custom_message`, `label`, `session_info`,
  `context_edit`). Version 1/2 files are migrated on load (ids/parent links,
  `hookMessage` → `custom`, header version → 3). Compaction-aware context
  building, context edits, session names, labels and tree projection match the
  documented rules. Sessions are lazily flushed on the first user/assistant
  message, like the TS implementation.
- **Messages and events**: message JSON shapes and the JSON/RPC event shapes
  from `docs/json.md` (`agent_start`, `turn_*`, `message_*`,
  `tool_execution_*`, `queue_update`, `agent_end` with `willRetry`,
  `agent_settled`; `message_update` is delta-only).
- **RPC protocol**: strict LF JSONL framing, `id` correlation, `response`
  envelopes with `success`/`data`/`error`. Implemented commands: `prompt`,
  `steer`, `follow_up`, `abort`, `clear_queue`, `new_session`, `get_state`,
  `get_messages`, `set_model`, `cycle_model`, `get_available_models`,
  `set_thinking_level`, `cycle_thinking_level`,
  `get_available_thinking_levels`, `set_steering_mode`, `set_follow_up_mode`,
  `set_auto_compaction`, `set_auto_retry`, `abort_retry`, `bash`, `abort_bash`,
  `get_session_stats`, `switch_session`, `get_entries`, `get_tree`,
  `get_last_assistant_text`, `set_session_name`, `get_fork_messages`,
  `get_commands`. Unsupported commands (`compact`, `export_html`, `fork`,
  `clone`) return a protocol-valid `success: false` response.

## Not ported (carry-over)

- Interactive TUI (`packages/tui`, interactive mode)
- Extensions, skills, prompt templates, package management, `AGENTS.md` project
  context loading
- MCP, codemode sandbox, telemetry
- Full provider catalog (`models.generated.ts`, models.json, auth.json OAuth)
  and provider-specific features beyond basic streaming
- Auto-compaction, retries, branch summaries generation, HTML export,
  fork/clone session commands
- Exact read/edit truncation diff payloads (`details.truncation`/`details.diff`
  are simplified)
