#ifndef PI_CODING_PROVIDERS_HPP
#define PI_CODING_PROVIDERS_HPP

#include <string>

#include <pi/agent/types.hpp>

namespace pi {
namespace coding {

// Default stream function for coding-agent requests. Dispatches on Model::api:
// "anthropic-messages" -> Anthropic Messages SSE, everything else
// ("openai-completions", custom compatible endpoints) -> OpenAI Chat
// Completions SSE. API key comes from StreamOptions::apiKey, else the
// model/provider environment variable.
agent::StreamFn makeProviderStreamFn();

// Exposed for tests: individual adapters.
agent::StreamFn makeOpenAICompletionsStreamFn();
agent::StreamFn makeAnthropicMessagesStreamFn();

}  // namespace coding
}  // namespace pi

#endif
