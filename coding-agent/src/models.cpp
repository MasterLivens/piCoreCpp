#include <pi/coding/models.hpp>

#include <algorithm>
#include <cstdlib>

#include <pi/coding/util.hpp>

namespace pi {
namespace coding {

using ai::Json;

namespace {

Json zeroCost() {
    Json cost = Json::object();
    cost["input"] = 0;
    cost["output"] = 0;
    cost["cacheRead"] = 0;
    cost["cacheWrite"] = 0;
    return cost;
}

bool startsWith(const std::string& value, const std::string& prefix) {
    return value.size() >= prefix.size() && value.compare(0, prefix.size(), prefix) == 0;
}

Json costWith(double input, double output, double cacheRead, double cacheWrite) {
    Json cost = Json::object();
    cost["input"] = input;
    cost["output"] = output;
    cost["cacheRead"] = cacheRead;
    cost["cacheWrite"] = cacheWrite;
    return cost;
}

}  // namespace

ai::Model makeModel(const std::string& providerIn, const std::string& modelIdIn,
                    const std::string& apiOverride, const std::string& baseUrlOverride,
                    const std::string& nameOverride) {
    const std::string provider = providerIn.empty() ? std::string("openai") : providerIn;
    const std::string modelId = modelIdIn.empty() ? std::string("gpt-4o") : modelIdIn;
    ai::Model model;
    model.id = modelId;
    model.provider = provider;
    model.name = nameOverride.empty() ? modelId : nameOverride;
    model.input.push_back("text");
    model.reasoning = false;
    model.contextWindow = 128000;
    model.maxTokens = 8192;
    model.cost = zeroCost();
    model.baseUrl = baseUrlOverride;
    model.api = apiOverride;

    if (provider == "anthropic") {
        if (model.api.empty()) model.api = "anthropic-messages";
        if (model.baseUrl.empty()) model.baseUrl = "https://api.anthropic.com";
        model.reasoning = true;
        model.input.push_back("image");
        model.contextWindow = 200000;
        model.maxTokens = 16384;
        model.cost = costWith(3.0, 15.0, 0.3, 3.75);
    } else if (provider == "openai") {
        if (model.api.empty()) model.api = "openai-completions";
        if (model.baseUrl.empty()) model.baseUrl = "https://api.openai.com/v1";
        model.input.push_back("image");
        model.contextWindow = startsWith(modelId, "gpt-4.1") ? 1000000 : 128000;
        model.maxTokens = 16384;
    } else if (provider == "deepseek") {
        if (model.api.empty()) model.api = "openai-completions";
        if (model.baseUrl.empty()) model.baseUrl = "https://api.deepseek.com";
        const bool isOldChat = modelId == "deepseek-chat";
        model.reasoning = !isOldChat;
        if (modelId == "deepseek-flash" || modelId == "deepseek-v4-pro") {
            model.contextWindow = 1000000;
            model.maxTokens = 32768;
            model.input.push_back("image");
        } else {
            model.contextWindow = 64000;
            model.maxTokens = 8192;
        }
    } else if (provider == "openrouter") {
        if (model.api.empty()) model.api = "openai-completions";
        if (model.baseUrl.empty()) model.baseUrl = "https://openrouter.ai/api/v1";
        model.input.push_back("image");
    } else if (provider == "groq") {
        if (model.api.empty()) model.api = "openai-completions";
        if (model.baseUrl.empty()) model.baseUrl = "https://api.groq.com/openai/v1";
    } else if (provider == "xai") {
        if (model.api.empty()) model.api = "openai-completions";
        if (model.baseUrl.empty()) model.baseUrl = "https://api.x.ai/v1";
    } else if (provider == "moonshotai" || provider == "moonshotai-cn") {
        if (model.api.empty()) model.api = "openai-completions";
        if (model.baseUrl.empty()) model.baseUrl = "https://api.moonshot.ai/v1";
    } else if (provider == "zai") {
        if (model.api.empty()) model.api = "openai-completions";
        if (model.baseUrl.empty()) model.baseUrl = "https://api.z.ai/api/paas/v4";
    } else if (provider == "mistral") {
        if (model.api.empty()) model.api = "openai-completions";
        if (model.baseUrl.empty()) model.baseUrl = "https://api.mistral.ai/v1";
    } else {
        if (model.api.empty()) model.api = "openai-completions";
    }
    return model;
}

std::string resolveApiKey(const std::string& provider, const std::string& explicitKey) {
    if (!explicitKey.empty()) return explicitKey;
    std::string envName = provider;
    for (size_t i = 0; i < envName.size(); ++i) {
        if (envName[i] >= 'a' && envName[i] <= 'z') envName[i] = static_cast<char>(envName[i] - 'a' + 'A');
        else if (envName[i] == '-') envName[i] = '_';
    }
    envName += "_API_KEY";
    const char* value = std::getenv(envName.c_str());
    if (value && *value) return std::string(value);
    if (provider == "anthropic") {
        value = std::getenv("ANTHROPIC_API_KEY");
        if (value && *value) return std::string(value);
    } else if (provider == "openai") {
        value = std::getenv("OPENAI_API_KEY");
        if (value && *value) return std::string(value);
    }
    return "";
}

std::vector<std::string> availableThinkingLevels(const ai::Model& model) {
    std::vector<std::string> levels;
    levels.push_back("off");
    if (!model.reasoning) return levels;
    levels.push_back("minimal");
    levels.push_back("low");
    levels.push_back("medium");
    levels.push_back("high");
    return levels;
}

std::string clampThinkingLevel(const ai::Model& model, const std::string& level) {
    const std::vector<std::string> levels = availableThinkingLevels(model);
    for (size_t i = 0; i < levels.size(); ++i) {
        if (levels[i] == level) return level;
    }
    if (levels.size() == 1) return "off";
    return "medium";
}

void applyModelCost(ai::Usage& usage, const ai::Model& model) {
    double rateInput = 0, rateOutput = 0, rateCacheRead = 0, rateCacheWrite = 0;
    if (model.cost.is_object()) {
        if (model.cost.find("input") != model.cost.end() && model.cost.at("input").is_number())
            rateInput = model.cost.at("input").get<double>();
        if (model.cost.find("output") != model.cost.end() && model.cost.at("output").is_number())
            rateOutput = model.cost.at("output").get<double>();
        if (model.cost.find("cacheRead") != model.cost.end() && model.cost.at("cacheRead").is_number())
            rateCacheRead = model.cost.at("cacheRead").get<double>();
        if (model.cost.find("cacheWrite") != model.cost.end() && model.cost.at("cacheWrite").is_number())
            rateCacheWrite = model.cost.at("cacheWrite").get<double>();
    }
    if (usage.costTotal == 0 && (rateInput != 0 || rateOutput != 0 || rateCacheRead != 0 || rateCacheWrite != 0)) {
        usage.costInput = usage.input / 1000000.0 * rateInput;
        usage.costOutput = usage.output / 1000000.0 * rateOutput;
        usage.costCacheRead = usage.cacheRead / 1000000.0 * rateCacheRead;
        usage.costCacheWrite = usage.cacheWrite / 1000000.0 * rateCacheWrite;
        usage.costTotal = usage.costInput + usage.costOutput + usage.costCacheRead + usage.costCacheWrite;
    }
}

}  // namespace coding
}  // namespace pi
