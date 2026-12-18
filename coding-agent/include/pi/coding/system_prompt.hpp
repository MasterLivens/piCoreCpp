#ifndef PI_CODING_SYSTEM_PROMPT_HPP
#define PI_CODING_SYSTEM_PROMPT_HPP

#include <string>
#include <vector>

#include <pi/ai/types.hpp>

namespace pi {
namespace coding {

struct SystemPromptState {
    std::string content;
    ai::Json sections;  // object<string,string> when hasSections
    bool hasSections;
    bool hasToolsAdded;
    std::vector<ai::ToolDef> toolsAdded;

    SystemPromptState() : hasSections(false), hasToolsAdded(false) {}
};

// Build structured prompt sections for the given tools/model/cwd.
SystemPromptState buildSystemPromptState(const std::string& cwd,
                                         const ai::Model& model,
                                         const std::vector<ai::ToolDef>& tools,
                                         const std::string& appendSystemPrompt = "");

// Diff the replayed sections against the desired ones. Returns a patch object
// whose values are strings (set/replace) or null (remove); null when unchanged.
ai::Json diffSystemPromptSections(const ai::Json& previous, const ai::Json& current,
                                  bool& hasChanges);

}  // namespace coding
}  // namespace pi

#endif
