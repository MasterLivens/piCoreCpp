#ifndef PI_CODING_MODELS_HPP
#define PI_CODING_MODELS_HPP

#include <string>
#include <vector>

#include <pi/ai/types.hpp>

namespace pi {
namespace coding {

// Build a Model for a provider/model pair. Applies built-in defaults for known
// providers and honors explicit api/baseUrl overrides.
ai::Model makeModel(const std::string& provider,
                    const std::string& modelId,
                    const std::string& apiOverride = "",
                    const std::string& baseUrlOverride = "",
                    const std::string& nameOverride = "");

// Provider API key: explicit value, else <PROVIDER>_API_KEY from the environment.
std::string resolveApiKey(const std::string& provider, const std::string& explicitKey = "");

// Available thinking levels for a model ("off" for non-reasoning models).
std::vector<std::string> availableThinkingLevels(const ai::Model& model);

// Clamp a requested thinking level to one the model supports.
std::string clampThinkingLevel(const ai::Model& model, const std::string& level);

// Fill Usage::cost from the model's per-million-token rates when costs are zero.
void applyModelCost(ai::Usage& usage, const ai::Model& model);

}  // namespace coding
}  // namespace pi

#endif
