#ifndef PI_AI_VALIDATION_HPP
#define PI_AI_VALIDATION_HPP

#include <string>
#include <vector>

#include <pi/ai/types.hpp>

namespace pi {
namespace ai {

struct ValidationError {
    std::string path;  // JSON Pointer ("", "/edits/0/oldText")
    std::string message;
};

// Coerce and validate a value against a JSON Schema. Exposed for tool calls
// and session/extension code that needs the same loose parsing rules.
bool validateAgainstSchema(const Json& schema,
                           const Json& value,
                           std::vector<ValidationError>& errors);

Json coerceAgainstSchema(const Json& schema, const Json& value);

// Validates tool call arguments against the tool's JSON Schema, coercing the
// way pi-schema does (string numbers, single value to array, optional nulls).
// Throws std::runtime_error with the formatted validation message.
Json validateToolArguments(const ToolDef& tool, const ToolCall& toolCall);

}  // namespace ai
}  // namespace pi

#endif
