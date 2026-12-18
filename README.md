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

## CLI

```bash
# Text print mode
pi_cpp --no-session --provider openai --model gpt-4o --base-url https://api.openai.com/v1 -p "Hello"

# JSON event stream (first line is the session header)
pi_cpp --mode json "List files"

# RPC mode (JSONL on stdin/stdout)
pi_cpp --mode rpc --no-session --provider anthropic --model claude-sonnet-4-20250514
```

Options: `--mode text|json|rpc`, `-p/--print`, `--provider`, `--model` (also
`provider/model`), `--api`, `--base-url`, `--api-key`, `--thinking`,
`--no-session`, `--session`, `--session-dir`, `--session-id`,
`--parent-session`, `-n/--name`, `--append-system-prompt`, `--help`,
`--version`.

API keys resolve from `--api-key`, else `<PROVIDER>_API_KEY` (with
`ANTHROPIC_API_KEY` / `OPENAI_API_KEY` fallbacks). Session files follow
`~/.pi/agent/sessions/--<encoded cwd>--/<timestamp>_<session-id>.jsonl`
(overridable with `PI_CODING_AGENT_DIR` or `--session-dir`).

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
