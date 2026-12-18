#include <pi/coding/system_prompt.hpp>

#include <map>

#include <pi/ai/transcript.hpp>
#include <pi/coding/util.hpp>

namespace pi {
namespace coding {

namespace {

std::string renderModelSection(const ai::Model& model) {
    const std::string details = model.name == model.id
                                    ? "provider: " + model.provider
                                    : "id: " + model.id + ", provider: " + model.provider;
    return "You are powered by the model " + model.name + " (" + details + ").";
}

std::string toolSnippetFor(const std::string& name) {
    if (name == "read") return "Read file contents";
    if (name == "bash") return "Execute bash commands (ls, grep, find, etc.)";
    if (name == "edit") {
        return "Make precise file edits with exact text replacement, including multiple disjoint edits in one call";
    }
    if (name == "write") return "Create or overwrite files";
    if (name == "grep") return "Search file contents for patterns (respects .gitignore)";
    if (name == "find") return "Find files by glob pattern (respects .gitignore)";
    if (name == "ls") return "List directory contents";
    return "";
}

std::string toolGuidelineFor(const std::string& name) {
    if (name == "read") return "Use read to examine files instead of cat or sed.";
    if (name == "bash") {
        return "You can inspect PI_* environment variables for current model and session details.";
    }
    if (name == "edit") {
        return "Use edit for targeted changes. Batch changes to one file in a single call.\n"
               "- Each edits[].oldText must exactly and uniquely match the original file. Keep "
               "matches short and non-overlapping; merge nearby changes without including large "
               "unchanged regions.";
    }
    if (name == "write") return "Use write only for new files or complete rewrites.";
    return "";
}

}  // namespace

SystemPromptState buildSystemPromptState(const std::string& cwd, const ai::Model& model,
                                         const std::vector<ai::ToolDef>& tools,
                                         const std::string& appendSystemPrompt) {
    SystemPromptState state;
    state.hasSections = true;
    state.sections = ai::Json::object();

    std::map<std::string, ai::ToolDef> byName;
    for (size_t i = 0; i < tools.size(); ++i) byName[tools[i].name] = tools[i];

    const std::string preamble =
        "You are a coding assistant running inside pi, a coding agent harness. Help users inspect "
        "files, run commands, and modify code.";
    state.sections["preamble"] = preamble;

    std::string toolLines;
    for (size_t i = 0; i < tools.size(); ++i) {
        const std::string snippet = toolSnippetFor(tools[i].name);
        if (snippet.empty()) continue;
        if (!toolLines.empty()) toolLines += "\n";
        toolLines += "- " + tools[i].name + ": " + snippet;
    }
    if (toolLines.empty()) toolLines = "(none)";
    state.sections["tools"] = "<tools>\n" + toolLines + "\n\nAdditional tools may be available.\n</tools>";

    std::vector<std::string> rules;
    for (size_t i = 0; i < tools.size(); ++i) {
        const std::string guideline = toolGuidelineFor(tools[i].name);
        if (guideline.empty()) continue;
        // Guidelines may contain multiple bullets already prefixed with "- ".
        if (guideline.compare(0, 2, "- ") == 0) rules.push_back(guideline);
        else rules.push_back("- " + guideline);
    }
    rules.push_back("- Be concise in your responses");
    rules.push_back("- Show file paths clearly when working with files");
    std::string rulesText = "<rules>\n";
    for (size_t i = 0; i < rules.size(); ++i) {
        if (i > 0) rulesText += "\n";
        rulesText += rules[i];
    }
    rulesText += "\n</rules>";
    state.sections["rules"] = rulesText;

    if (!appendSystemPrompt.empty()) {
        state.sections["addendum"] = "<addendum>\n" + appendSystemPrompt + "\n</addendum>";
    }
    state.sections["model"] = "<model>\n" + renderModelSection(model) + "\n</model>";
    std::string normalizedCwd = cwd;
    for (size_t i = 0; i < normalizedCwd.size(); ++i) {
        if (normalizedCwd[i] == '\\') normalizedCwd[i] = '/';
    }
    state.sections["cwd"] = "<cwd>\n" + normalizedCwd + "\n</cwd>";
    return state;
}

ai::Json diffSystemPromptSections(const ai::Json& previous, const ai::Json& current,
                                  bool& hasChanges) {
    ai::Json patch = ai::Json::object();
    hasChanges = false;
    if (current.is_object()) {
        for (ai::Json::const_iterator it = current.begin(); it != current.end(); ++it) {
            bool same = previous.is_object() && previous.find(it.key()) != previous.end() &&
                        previous.at(it.key()) == it.value();
            if (!same) {
                patch[it.key()] = it.value();
                hasChanges = true;
            }
        }
    }
    if (previous.is_object()) {
        for (ai::Json::const_iterator it = previous.begin(); it != previous.end(); ++it) {
            if (!current.is_object() || current.find(it.key()) == current.end()) {
                patch[it.key()] = nullptr;
                hasChanges = true;
            }
        }
    }
    return hasChanges ? patch : ai::Json();
}

}  // namespace coding
}  // namespace pi
