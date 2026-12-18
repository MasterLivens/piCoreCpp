#include <pi/ai/transcript.hpp>

#include <map>

namespace pi {
namespace ai {

namespace {

bool isSystem(const MessagePtr& message) {
    return message && message->role() == "system";
}

std::shared_ptr<SystemMessage> asSystem(const MessagePtr& message) {
    if (!isSystem(message)) return std::shared_ptr<SystemMessage>();
    return std::dynamic_pointer_cast<SystemMessage>(message);
}

Json canonicalDeclaration(const ToolDef& tool) {
    Json j = Json::object();
    j["name"] = tool.name;
    j["description"] = tool.description;
    // JSON round trip drops non-JSON metadata and normalizes stored values.
    Json params = tool.parameters;
    j["parameters"] = Json::parse(params.dump());
    if (tool.hasConstrainedSampling) j["constrainedSampling"] = tool.constrainedSampling;
    return j;
}

}  // namespace

std::shared_ptr<SystemMessage> createInitialSystemMessage(bool hasSystemPrompt,
                                                          const std::string& systemPrompt,
                                                          const std::vector<ToolDef>& tools) {
    const bool hasPrompt = hasSystemPrompt && !systemPrompt.empty();
    const bool hasTools = !tools.empty();
    if (!hasPrompt && !hasTools) return std::shared_ptr<SystemMessage>();
    std::shared_ptr<SystemMessage> m(new SystemMessage());
    m->content = hasSystemPrompt ? Json(systemPrompt) : Json("");
    if (hasTools) {
        m->hasToolsAdded = true;
        m->toolsAdded = tools;
    }
    m->timestamp = 0;
    return m;
}

TranscriptContext normalizeContext(const Context& context) {
    TranscriptContext out;
    std::shared_ptr<SystemMessage> initial =
        createInitialSystemMessage(context.hasSystemPrompt, context.systemPrompt, context.tools);
    if (initial) out.messages.push_back(initial);
    out.messages.insert(out.messages.end(), context.messages.begin(), context.messages.end());
    return out;
}

std::shared_ptr<SystemMessage> getInitialSystemMessage(const std::vector<MessagePtr>& messages) {
    if (messages.empty()) return std::shared_ptr<SystemMessage>();
    return asSystem(messages[0]);
}

std::vector<MessagePtr> withoutInitialSystemMessage(const std::vector<MessagePtr>& messages) {
    if (getInitialSystemMessage(messages)) {
        return std::vector<MessagePtr>(messages.begin() + 1, messages.end());
    }
    return messages;
}

std::vector<ToolDef> getCurrentTools(const std::vector<MessagePtr>& messages) {
    std::vector<ToolDef> order;
    std::map<std::string, size_t> index;
    for (size_t i = 0; i < messages.size(); ++i) {
        std::shared_ptr<SystemMessage> sys = asSystem(messages[i]);
        if (!sys) continue;
        if (sys->hasToolsRemoved) {
            for (size_t r = 0; r < sys->toolsRemoved.size(); ++r) {
                const std::string& name = sys->toolsRemoved[r];
                std::map<std::string, size_t>::iterator it = index.find(name);
                if (it == index.end()) continue;
                const size_t pos = it->second;
                order.erase(order.begin() + static_cast<std::ptrdiff_t>(pos));
                index.erase(it);
                for (std::map<std::string, size_t>::iterator jt = index.begin(); jt != index.end(); ++jt) {
                    if (jt->second > pos) jt->second -= 1;
                }
            }
        }
        if (sys->hasToolsAdded) {
            for (size_t a = 0; a < sys->toolsAdded.size(); ++a) {
                const ToolDef& tool = sys->toolsAdded[a];
                std::map<std::string, size_t>::iterator it = index.find(tool.name);
                if (it == index.end()) {
                    index[tool.name] = order.size();
                    order.push_back(tool);
                } else {
                    order[it->second] = tool;
                }
            }
        }
    }
    return order;
}

std::string contentTextOf(const Json& content, const std::string& separator) {
    return contentText(content, separator);
}

std::string getSystemMessageText(const SystemMessage& message) {
    std::vector<std::string> parts;
    const std::string base = contentText(message.content);
    if (!base.empty()) parts.push_back(base);
    if (message.hasSections && message.sections.is_object()) {
        for (Json::const_iterator it = message.sections.begin(); it != message.sections.end(); ++it) {
            if (it.value().is_string()) {
                const std::string section = it.value().get<std::string>();
                if (!section.empty()) parts.push_back(section);
            }
        }
    }
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) out += "\n\n";
        out += parts[i];
    }
    return out;
}

std::string renderSystemMessageUpdate(const SystemMessage& message) {
    std::vector<std::string> parts;
    const std::string base = contentText(message.content);
    if (!base.empty()) parts.push_back(base);
    if (message.hasSections && message.sections.is_object()) {
        for (Json::const_iterator it = message.sections.begin(); it != message.sections.end(); ++it) {
            if (it.value().is_null()) {
                parts.push_back("Removed system prompt section \"" + it.key() + "\".");
            } else if (it.value().is_string()) {
                parts.push_back("Updated system prompt section \"" + it.key() + "\":\n\n" +
                                it.value().get<std::string>());
            }
        }
    }
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) out += "\n\n";
        out += parts[i];
    }
    return out;
}

std::shared_ptr<SystemMessage> getCurrentSystemMessage(const std::vector<MessagePtr>& messages) {
    std::vector<std::string> content;
    // Sections keep insertion order; updating a section keeps its position.
    std::vector<std::pair<std::string, std::string> > sections;
    bool hasTimestamp = false;
    int64_t timestamp = 0;
    for (size_t i = 0; i < messages.size(); ++i) {
        std::shared_ptr<SystemMessage> sys = asSystem(messages[i]);
        if (!sys) continue;
        if (!hasTimestamp) {
            hasTimestamp = true;
            timestamp = sys->timestamp;
        }
        const std::string text = contentText(sys->content);
        if (!text.empty()) content.push_back(text);
        if (sys->hasSections && sys->sections.is_object()) {
            for (Json::const_iterator it = sys->sections.begin(); it != sys->sections.end(); ++it) {
                const std::string& name = it.key();
                if (it.value().is_null()) {
                    for (size_t s = 0; s < sections.size(); ++s) {
                        if (sections[s].first == name) {
                            sections.erase(sections.begin() + static_cast<std::ptrdiff_t>(s));
                            break;
                        }
                    }
                } else if (it.value().is_string()) {
                    bool found = false;
                    for (size_t s = 0; s < sections.size(); ++s) {
                        if (sections[s].first == name) {
                            sections[s].second = it.value().get<std::string>();
                            found = true;
                            break;
                        }
                    }
                    if (!found) sections.push_back(std::make_pair(name, it.value().get<std::string>()));
                }
            }
        }
    }
    std::vector<ToolDef> tools = getCurrentTools(messages);
    if (!hasTimestamp && tools.empty()) return std::shared_ptr<SystemMessage>();

    std::shared_ptr<SystemMessage> m(new SystemMessage());
    std::string joined;
    for (size_t i = 0; i < content.size(); ++i) {
        if (i > 0) joined += "\n\n";
        joined += content[i];
    }
    m->content = joined;
    if (!sections.empty()) {
        m->hasSections = true;
        Json obj = Json::object();
        for (size_t s = 0; s < sections.size(); ++s) obj[sections[s].first] = sections[s].second;
        m->sections = obj;
    }
    if (!tools.empty()) {
        m->hasToolsAdded = true;
        m->toolsAdded = tools;
    }
    m->timestamp = hasTimestamp ? timestamp : 0;
    return m;
}

std::string getCurrentSystemPrompt(const std::vector<MessagePtr>& messages) {
    std::shared_ptr<SystemMessage> message = getCurrentSystemMessage(messages);
    return message ? getSystemMessageText(*message) : "";
}

TranscriptContext collapseSystemMessages(const TranscriptContext& context) {
    std::shared_ptr<SystemMessage> head = getCurrentSystemMessage(context.messages);
    TranscriptContext out;
    if (head) out.messages.push_back(head);
    for (size_t i = 0; i < context.messages.size(); ++i) {
        if (isSystem(context.messages[i])) continue;
        out.messages.push_back(context.messages[i]);
    }
    return out;
}

ToolDef toToolDeclaration(const ToolDef& tool) {
    ToolDef out;
    out.name = tool.name;
    out.description = tool.description;
    out.parameters = Json::parse(tool.parameters.dump());
    if (tool.hasConstrainedSampling) {
        out.hasConstrainedSampling = true;
        out.constrainedSampling = tool.constrainedSampling;
    }
    return out;
}

bool declarationsEqual(const ToolDef& left, const ToolDef& right) {
    return canonicalDeclaration(left) == canonicalDeclaration(right);
}

ToolStateChanges getToolStateChanges(const std::vector<ToolDef>& previous,
                                     const std::vector<ToolDef>& current) {
    ToolStateChanges changes;
    for (size_t c = 0; c < current.size(); ++c) {
        bool found = false;
        for (size_t p = 0; p < previous.size(); ++p) {
            if (previous[p].name == current[c].name) {
                found = true;
                if (!declarationsEqual(previous[p], current[c])) {
                    changes.toolsAdded.push_back(toToolDeclaration(current[c]));
                }
                break;
            }
        }
        if (!found) changes.toolsAdded.push_back(toToolDeclaration(current[c]));
    }
    for (size_t p = 0; p < previous.size(); ++p) {
        bool found = false;
        bool equal = false;
        for (size_t c = 0; c < current.size(); ++c) {
            if (current[c].name == previous[p].name) {
                found = true;
                equal = declarationsEqual(previous[p], current[c]);
                break;
            }
        }
        if (!found || !equal) changes.toolsRemoved.push_back(previous[p].name);
    }
    return changes;
}

}  // namespace ai
}  // namespace pi
