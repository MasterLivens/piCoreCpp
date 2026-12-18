#include <pi/ai/validation.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace pi {
namespace ai {

namespace {

bool schemaIsObject(const Json& s) { return s.is_object(); }

std::string pointerEscape(const std::string& segment) {
    std::string out;
    for (size_t i = 0; i < segment.size(); ++i) {
        char c = segment[i];
        if (c == '~') out += "~0";
        else if (c == '/') out += "~1";
        else out += c;
    }
    return out;
}

std::string pointerUnescape(const std::string& segment) {
    std::string out;
    for (size_t i = 0; i < segment.size(); ++i) {
        if (segment[i] == '~' && i + 1 < segment.size()) {
            if (segment[i + 1] == '1') {
                out += '/';
                ++i;
                continue;
            }
            if (segment[i + 1] == '0') {
                out += '~';
                ++i;
                continue;
            }
        }
        out += segment[i];
    }
    return out;
}

bool resolvePointer(const Json& root, const std::string& ref, Json& out) {
    if (ref.size() < 2 || ref[0] != '#' || ref[1] != '/') return false;
    const Json* cur = &root;
    size_t start = 2;
    while (start <= ref.size()) {
        size_t slash = ref.find('/', start);
        std::string raw = slash == std::string::npos ? ref.substr(start) : ref.substr(start, slash - start);
        std::string segment = pointerUnescape(raw);
        if (cur->is_object()) {
            Json::const_iterator it = cur->find(segment);
            if (it == cur->end()) return false;
            cur = &it.value();
        } else if (cur->is_array()) {
            char* end = 0;
            unsigned long index = std::strtoul(segment.c_str(), &end, 10);
            if (!end || *end != '\0' || index >= cur->size()) return false;
            cur = &(*cur)[index];
        } else {
            return false;
        }
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
    out = *cur;
    return true;
}

// Resolve $ref chains into a local value; returns true and fills `out`.
bool deref(const Json& root, const Json& schema, Json& out) {
    Json current = schema;
    for (int depth = 0; depth < 32; ++depth) {
        if (!current.is_object()) return false;
        Json::const_iterator it = current.find("$ref");
        if (it == current.end() || !it->is_string()) return false;
        Json target;
        if (!resolvePointer(root, it->get<std::string>(), target)) return false;
        current = target;
    }
    out = current;
    return true;
}

bool isIntegerNumber(const Json& v) {
    if (v.is_number_integer() || v.is_number_unsigned()) return true;
    if (v.is_number_float()) {
        const double d = v.get<double>();
        return std::isfinite(d) && std::floor(d) == d;
    }
    return false;
}

bool matchesType(const std::string& type, const Json& value) {
    if (type == "number") return value.is_number() && std::isfinite(value.get<double>());
    if (type == "integer") return value.is_number() && isIntegerNumber(value);
    if (type == "boolean") return value.is_boolean();
    if (type == "string") return value.is_string();
    if (type == "null") return value.is_null();
    if (type == "array") return value.is_array();
    if (type == "object") return value.is_object();
    return false;
}

std::string typeName(const Json& v) {
    if (v.is_null()) return "null";
    if (v.is_boolean()) return "boolean";
    if (v.is_number()) return isIntegerNumber(v) ? "integer" : "number";
    if (v.is_string()) return "string";
    if (v.is_array()) return "array";
    if (v.is_object()) return "object";
    return "unknown";
}

std::vector<std::string> typesOf(const Json& schema) {
    std::vector<std::string> types;
    Json::const_iterator it = schema.find("type");
    if (it == schema.end()) return types;
    if (it->is_string()) {
        types.push_back(it->get<std::string>());
    } else if (it->is_array()) {
        for (size_t i = 0; i < it->size(); ++i) {
            if ((*it)[i].is_string()) types.push_back((*it)[i].get<std::string>());
        }
    }
    return types;
}

bool jsonNumberFromString(const std::string& raw, double& out, bool integerOnly) {
    if (raw.empty()) return false;
    const char* start = raw.c_str();
    while (*start == ' ' || *start == '\t' || *start == '\n' || *start == '\r') ++start;
    if (*start == '\0') return false;
    char* end = 0;
    double value = std::strtod(start, &end);
    if (!end || end == start) {
        // TypeBox also accepts bigint-like strings such as "12n".
        if (raw.size() > 1 && raw[raw.size() - 1] == 'n') {
            std::string trimmed = raw.substr(0, raw.size() - 1);
            char* nend = 0;
            value = std::strtod(trimmed.c_str(), &nend);
            if (!nend || *nend != '\0') return false;
            out = value;
            return std::isfinite(value);
        }
        return false;
    }
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') ++end;
    if (*end != '\0') return false;
    if (!std::isfinite(value)) return false;
    if (integerOnly && std::floor(value) != value) return false;
    out = value;
    return true;
}

std::string numberToString(double value) {
    if (std::floor(value) == value && std::fabs(value) < 1e15) {
        std::ostringstream os;
        os.precision(15);
        os << static_cast<long long>(value);
        return os.str();
    }
    std::ostringstream os;
    os.precision(17);
    os << value;
    return os.str();
}

// Pass 1: drop a null in an optional property when the property schema rejects null.
void dropOptionalNulls(const Json& root, const Json& schema, Json& value);

void dropOptionalNullsObject(const Json& root, const Json& schema, Json& value) {
    // Only apply optional-null dropping when members are declared.
    Json resolved;
    const Json* effective = &schema;
    if (schema.is_object() && schema.find("$ref") != schema.end()) {
        if (deref(root, schema, resolved)) effective = &resolved;
    }
    if (!effective->is_object()) return;

    Json::const_iterator propsIt = effective->find("properties");
    if (propsIt == effective->end() || !propsIt->is_object()) return;
    Json::const_iterator reqIt = effective->find("required");
    auto isRequired = [&](const std::string& key) {
        if (reqIt == effective->end() || !reqIt->is_array()) return false;
        for (size_t i = 0; i < reqIt->size(); ++i) {
            if ((*reqIt)[i].is_string() && (*reqIt)[i].get<std::string>() == key) return true;
        }
        return false;
    };

    for (Json::const_iterator it = propsIt->begin(); it != propsIt->end(); ++it) {
        const std::string key = it.key();
        if (!value.is_object() || value.find(key) == value.end()) continue;
        const Json& propSchema = it.value();
        const bool isRef = propSchema.is_object() && propSchema.find("$ref") != propSchema.end();
        if (!isRequired(key) && !isRef && value[key].is_null()) {
            std::vector<ValidationError> errors;
            if (!validateAgainstSchema(propSchema, Json(), errors)) {
                value.erase(key);
                continue;
            }
        }
        if (value.find(key) != value.end()) {
            Json child = value[key];
            dropOptionalNulls(root, propSchema, child);
            if (child != value[key]) value[key] = child;
        }
    }
    // Nested objects inside arrays of objects.
    // (items handled by dropOptionalNulls on arrays)
}

void dropOptionalNulls(const Json& root, const Json& schema, Json& value) {
    Json resolved;
    const Json* effective = &schema;
    if (schema.is_object() && schema.find("$ref") != schema.end()) {
        if (deref(root, schema, resolved)) effective = &resolved;
    }
    if (!effective->is_object()) return;
    if (value.is_object()) {
        dropOptionalNullsObject(root, *effective, value);
    } else if (value.is_array()) {
        Json::const_iterator itemsIt = effective->find("items");
        Json::const_iterator prefixIt = effective->find("prefixItems");
        for (size_t i = 0; i < value.size(); ++i) {
            const Json* itemSchema = 0;
            if (prefixIt != effective->end() && prefixIt->is_array() && i < prefixIt->size()) {
                itemSchema = &(*prefixIt)[i];
            } else if (itemsIt != effective->end() && itemsIt->is_object()) {
                itemSchema = &(*itemsIt);
            }
            if (!itemSchema) continue;
            Json child = value[i];
            dropOptionalNulls(root, *itemSchema, child);
            if (child != value[i]) value[i] = child;
        }
    }
}

// Pass 2/3: conversion by schema type.
Json convertValue(const Json& root, const Json& schema, const Json& value);

bool valuePasses(const Json& root, const Json& schema, const Json& value) {
    std::vector<ValidationError> errors;
    return validateAgainstSchema(schema, value, errors);
}

Json convertLiteral(const Json& literal, const Json& value) {
    if (literal.is_string()) {
        if (value.is_string()) return value;
        if (value.is_boolean()) return Json(value.get<bool>() ? "true" : "false");
        if (value.is_number()) return Json(value.is_number_integer()
                                                ? std::to_string(value.get<long long>())
                                                : numberToString(value.get<double>()));
        if (value.is_null()) return Json("null");
        return value;
    }
    if (literal.is_number()) {
        if (value.is_number()) return value;
        if (value.is_boolean()) return Json(value.get<bool>() ? 1 : 0);
        if (value.is_null()) return Json(0);
        if (value.is_string()) {
            double parsed = 0;
            if (jsonNumberFromString(value.get<std::string>(), parsed, false)) return Json(parsed);
        }
        return value;
    }
    if (literal.is_boolean()) {
        if (value.is_boolean()) return value;
        if (value.is_number()) {
            const double d = value.get<double>();
            if (d == 0) return Json(false);
            if (d == 1) return Json(true);
            return value;
        }
        if (value.is_null()) return Json(false);
        if (value.is_string()) {
            const std::string s = value.get<std::string>();
            if (s == "false" || s == "0") return Json(false);
            if (s == "true" || s == "1") return Json(true);
        }
        return value;
    }
    if (literal.is_null()) {
        if (value.is_null()) return value;
        if (value.is_boolean() && !value.get<bool>()) return value;
        if (value.is_number() && value.get<double>() == 0) return value;
        if (value.is_string()) {
            const std::string s = value.get<std::string>();
            if (s == "" || s == "0" || s == "null" || s == "undefined") return Json();
        }
        return value;
    }
    return value;
}

Json convertUnion(const Json& root, const Json& schema, const Json& branches, const Json& value) {
    for (size_t i = 0; i < branches.size(); ++i) {
        if (valuePasses(root, branches[i], value)) return value;
    }
    for (size_t i = 0; i < branches.size(); ++i) {
        Json candidate = convertValue(root, branches[i], value);
        if (valuePasses(root, branches[i], candidate)) return candidate;
    }
    return value;
}

Json convertObject(const Json& root, const Json& schema, const Json& value) {
    if (!value.is_object()) return value;
    Json out = value;
    bool changed = false;
    Json::const_iterator propsIt = schema.find("properties");
    if (propsIt != schema.end() && propsIt->is_object()) {
        for (Json::const_iterator it = propsIt->begin(); it != propsIt->end(); ++it) {
            if (out.find(it.key()) == out.end()) continue;
            Json next = convertValue(root, it.value(), out[it.key()]);
            if (next != out[it.key()]) {
                out[it.key()] = next;
                changed = true;
            }
        }
    }
    Json::const_iterator addIt = schema.find("additionalProperties");
    if (addIt != schema.end() && addIt->is_object()) {
        for (Json::iterator it = out.begin(); it != out.end(); ++it) {
            bool matched = propsIt != schema.end() && propsIt->is_object() && propsIt->find(it.key()) != propsIt->end();
            if (matched) continue;
            Json next = convertValue(root, *addIt, it.value());
            if (next != it.value()) {
                it.value() = next;
                changed = true;
            }
        }
    }
    (void)changed;
    return out;
}

Json convertArray(const Json& root, const Json& schema, const Json& value) {
    Json::const_iterator prefixIt = schema.find("prefixItems");
    if (prefixIt == schema.end() || !prefixIt->is_array()) {
        Json::const_iterator itemsIt = schema.find("items");
        if (itemsIt != schema.end() && itemsIt->is_array()) prefixIt = itemsIt;
    }
    if (prefixIt != schema.end() && prefixIt->is_array()) {
        if (!value.is_array()) return value;
        Json out = Json::array();
        for (size_t i = 0; i < value.size(); ++i) {
            const Json* itemSchema = 0;
            if (i < prefixIt->size()) itemSchema = &(*prefixIt)[i];
            else {
                Json::const_iterator itemsIt = schema.find("items");
                if (itemsIt != schema.end() && itemsIt->is_object()) itemSchema = &(*itemsIt);
            }
            if (!itemSchema) out.push_back(value[i]);
            else out.push_back(convertValue(root, *itemSchema, value[i]));
        }
        return out;
    }
    Json::const_iterator itemsIt = schema.find("items");
    if (value.is_array()) {
        if (itemsIt == schema.end() || !itemsIt->is_object()) return value;
        Json out = Json::array();
        for (size_t i = 0; i < value.size(); ++i) {
            out.push_back(convertValue(root, *itemsIt, value[i]));
        }
        return out;
    }
    if (itemsIt != schema.end() && itemsIt->is_object()) {
        Json one = Json::array();
        one.push_back(convertValue(root, *itemsIt, value));
        return one;
    }
    Json one = Json::array();
    one.push_back(value);
    return one;
}

Json convertByType(const Json& root, const Json& schema, const std::string& type, const Json& value) {
    if (type == "string") {
        if (value.is_string()) return value;
        if (value.is_boolean()) return Json(value.get<bool>() ? "true" : "false");
        if (value.is_number()) {
            return Json(value.is_number_integer() ? std::to_string(value.get<long long>())
                                                  : numberToString(value.get<double>()));
        }
        if (value.is_null()) return Json("null");
        return value;
    }
    if (type == "number") {
        if (value.is_number()) return value;
        if (value.is_boolean()) return Json(value.get<bool>() ? 1 : 0);
        if (value.is_null()) return Json(0);
        if (value.is_string()) {
            const std::string s = value.get<std::string>();
            double parsed = 0;
            if (jsonNumberFromString(s, parsed, false)) return Json(parsed);
            std::string lower = s;
            for (size_t i = 0; i < lower.size(); ++i) {
                if (lower[i] >= 'A' && lower[i] <= 'Z') lower[i] = static_cast<char>(lower[i] - 'A' + 'a');
            }
            if (lower == "false") return Json(0);
            if (lower == "true") return Json(1);
        }
        return value;
    }
    if (type == "integer") {
        if (value.is_number()) {
            if (isIntegerNumber(value)) return value;
            return Json(std::trunc(value.get<double>()));
        }
        if (value.is_boolean()) return Json(value.get<bool>() ? 1 : 0);
        if (value.is_null()) return Json(0);
        if (value.is_string()) {
            const std::string s = value.get<std::string>();
            double parsed = 0;
            if (jsonNumberFromString(s, parsed, false)) return Json(std::trunc(parsed));
            std::string lower = s;
            for (size_t i = 0; i < lower.size(); ++i) {
                if (lower[i] >= 'A' && lower[i] <= 'Z') lower[i] = static_cast<char>(lower[i] - 'A' + 'a');
            }
            if (lower == "false") return Json(0);
            if (lower == "true") return Json(1);
        }
        return value;
    }
    if (type == "boolean") {
        if (value.is_boolean()) return value;
        if (value.is_number()) {
            const double d = value.get<double>();
            if (d == 0) return Json(false);
            if (d == 1) return Json(true);
            return value;
        }
        if (value.is_null()) return Json(false);
        if (value.is_string()) {
            const std::string s = value.get<std::string>();
            if (s == "false" || s == "0") return Json(false);
            if (s == "true" || s == "1") return Json(true);
        }
        return value;
    }
    if (type == "null") {
        if (value.is_null()) return value;
        if (value.is_boolean() && !value.get<bool>()) return Json();
        if (value.is_number() && value.get<double>() == 0) return Json();
        if (value.is_string()) {
            const std::string s = value.get<std::string>();
            if (s == "" || s == "0" || s == "null" || s == "undefined") return Json();
        }
        return value;
    }
    if (type == "array") return convertArray(root, schema, value);
    if (type == "object") return convertObject(root, schema, value);
    return value;
}

Json convertValue(const Json& root, const Json& schema, const Json& value) {
    Json resolved;
    const Json* node = &schema;
    if (schema.is_object() && schema.find("$ref") != schema.end()) {
        if (deref(root, schema, resolved)) node = &resolved;
    }
    if (!node->is_object()) return value;
    const Json& s = *node;
    if (s.find("const") != s.end()) {
        return convertLiteral(s.at("const"), value);
    }
    if (s.find("enum") != s.end() && s.at("enum").is_array()) {
        const Json& values = s.at("enum");
        for (size_t i = 0; i < values.size(); ++i) {
            if (values[i] == value) return value;
        }
        for (size_t i = 0; i < values.size(); ++i) {
            Json candidate = convertLiteral(values[i], value);
            if (candidate != value && valuePasses(root, s, candidate)) return candidate;
        }
        return value;
    }
    if (s.find("anyOf") != s.end() && s.at("anyOf").is_array()) {
        return convertUnion(root, s, s.at("anyOf"), value);
    }
    if (s.find("oneOf") != s.end() && s.at("oneOf").is_array()) {
        return convertUnion(root, s, s.at("oneOf"), value);
    }
    if (s.find("allOf") != s.end() && s.at("allOf").is_array()) {
        Json next = value;
        for (size_t i = 0; i < s.at("allOf").size(); ++i) {
            next = convertValue(root, s.at("allOf")[i], next);
        }
        return next;
    }
    Json::const_iterator typeIt = s.find("type");
    if (typeIt != s.end()) {
        if (typeIt->is_string()) {
            Json converted = convertByType(root, s, typeIt->get<std::string>(), value);
            // Primitive coercion pass (Ajv-style) handled by convertByType.
            return converted;
        }
        if (typeIt->is_array()) {
            const std::vector<std::string> types = typesOf(s);
            for (size_t i = 0; i < types.size(); ++i) {
                if (matchesType(types[i], value)) return value;
            }
            if (value.is_null()) {
                for (size_t i = 0; i < types.size(); ++i) {
                    if (types[i] == "string") return Json("");
                    if (types[i] == "number" || types[i] == "integer") return Json(0);
                    if (types[i] == "boolean") return Json(false);
                    if (types[i] == "null") return value;
                    if (types[i] == "array") return Json::array();
                    if (types[i] == "object") return Json::object();
                }
            }
            for (size_t i = 0; i < types.size(); ++i) {
                Json candidate = convertByType(root, s, types[i], value);
                if (candidate != value && valuePasses(root, s, candidate)) return candidate;
            }
            return value;
        }
    }
    if (s.find("properties") != s.end() || s.find("additionalProperties") != s.end()) {
        return convertObject(root, s, value);
    }
    if (s.find("items") != s.end() || s.find("prefixItems") != s.end()) {
        return convertArray(root, s, value);
    }
    return value;
}

void addError(std::vector<ValidationError>& errors, const std::string& path, const std::string& message) {
    ValidationError e;
    e.path = path;
    e.message = message;
    errors.push_back(e);
}

std::string childPath(const std::string& path, const std::string& key) {
    return path + "/" + pointerEscape(key);
}

std::string childPath(const std::string& path, size_t index) {
    return path + "/" + std::to_string(index);
}

void validateNode(const Json& root, const Json& schema, const Json& value, const std::string& path,
                  std::vector<ValidationError>& errors) {
    if (schema.is_boolean()) {
        if (!schema.get<bool>()) addError(errors, path, "no value is allowed here");
        return;
    }
    if (!schema.is_object()) return;

    Json resolved;
    const Json* node = &schema;
    if (schema.find("$ref") != schema.end()) {
        if (deref(root, schema, resolved)) {
            node = &resolved;
        } else {
            addError(errors, path, "unresolved reference");
            return;
        }
    }
    const Json& s = *node;

    if (s.find("allOf") != s.end() && s.at("allOf").is_array()) {
        for (size_t i = 0; i < s.at("allOf").size(); ++i) {
            validateNode(root, s.at("allOf")[i], value, path, errors);
        }
    }
    if (s.find("anyOf") != s.end() && s.at("anyOf").is_array()) {
        bool ok = false;
        for (size_t i = 0; i < s.at("anyOf").size(); ++i) {
            std::vector<ValidationError> branchErrors;
            validateNode(root, s.at("anyOf")[i], value, path, branchErrors);
            if (branchErrors.empty()) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            addError(errors, path, "does not match any allowed schema");
            return;
        }
    }
    if (s.find("oneOf") != s.end() && s.at("oneOf").is_array()) {
        int matches = 0;
        for (size_t i = 0; i < s.at("oneOf").size(); ++i) {
            std::vector<ValidationError> branchErrors;
            validateNode(root, s.at("oneOf")[i], value, path, branchErrors);
            if (branchErrors.empty()) ++matches;
        }
        if (matches != 1) {
            addError(errors, path, "must match exactly one allowed schema");
            return;
        }
    }
    if (s.find("not") != s.end()) {
        std::vector<ValidationError> notErrors;
        validateNode(root, s.at("not"), value, path, notErrors);
        if (notErrors.empty()) addError(errors, path, "must not match the disallowed schema");
    }

    if (s.find("type") != s.end()) {
        const std::vector<std::string> types = typesOf(s);
        bool matched = false;
        for (size_t i = 0; i < types.size(); ++i) {
            if (matchesType(types[i], value)) {
                matched = true;
                break;
            }
        }
        if (!matched) {
            std::string expected;
            for (size_t i = 0; i < types.size(); ++i) {
                if (i > 0) expected += " or ";
                expected += types[i];
            }
            addError(errors, path, "expected " + expected + ", got " + typeName(value));
            return;
        }
    }
    if (s.find("const") != s.end() && value != s.at("const")) {
        addError(errors, path, "must equal the constant value");
    }
    if (s.find("enum") != s.end() && s.at("enum").is_array()) {
        bool found = false;
        for (size_t i = 0; i < s.at("enum").size(); ++i) {
            if (s.at("enum")[i] == value) {
                found = true;
                break;
            }
        }
        if (!found) addError(errors, path, "must be one of the allowed values");
    }

    if (value.is_string()) {
        const std::string str = value.get<std::string>();
        if (s.find("minLength") != s.end() && s.at("minLength").is_number()) {
            if (static_cast<double>(str.size()) < s.at("minLength").get<double>()) {
                addError(errors, path, "must be at least " + s.at("minLength").dump() + " characters");
            }
        }
        if (s.find("maxLength") != s.end() && s.at("maxLength").is_number()) {
            if (static_cast<double>(str.size()) > s.at("maxLength").get<double>()) {
                addError(errors, path, "must be at most " + s.at("maxLength").dump() + " characters");
            }
        }
        if (s.find("pattern") != s.end() && s.at("pattern").is_string()) {
            try {
                std::regex re(s.at("pattern").get<std::string>());
                if (!std::regex_search(str, re)) addError(errors, path, "must match the pattern");
            } catch (const std::regex_error&) {
                // An invalid pattern in a schema does not reject the value.
            }
        }
    }

    if (value.is_number()) {
        const double d = value.get<double>();
        if (s.find("minimum") != s.end() && s.at("minimum").is_number() &&
            d < s.at("minimum").get<double>()) {
            addError(errors, path, "must be >= " + s.at("minimum").dump());
        }
        if (s.find("maximum") != s.end() && s.at("maximum").is_number() &&
            d > s.at("maximum").get<double>()) {
            addError(errors, path, "must be <= " + s.at("maximum").dump());
        }
        if (s.find("exclusiveMinimum") != s.end() && s.at("exclusiveMinimum").is_number() &&
            d <= s.at("exclusiveMinimum").get<double>()) {
            addError(errors, path, "must be > " + s.at("exclusiveMinimum").dump());
        }
        if (s.find("exclusiveMaximum") != s.end() && s.at("exclusiveMaximum").is_number() &&
            d >= s.at("exclusiveMaximum").get<double>()) {
            addError(errors, path, "must be < " + s.at("exclusiveMaximum").dump());
        }
        if (s.find("multipleOf") != s.end() && s.at("multipleOf").is_number()) {
            const double m = s.at("multipleOf").get<double>();
            if (m != 0) {
                const double quotient = d / m;
                if (std::fabs(quotient - std::round(quotient)) > 1e-9) {
                    addError(errors, path, "must be a multiple of " + s.at("multipleOf").dump());
                }
            }
        }
    }

    if (value.is_array()) {
        if (s.find("minItems") != s.end() && s.at("minItems").is_number() &&
            static_cast<double>(value.size()) < s.at("minItems").get<double>()) {
            addError(errors, path, "must have at least " + s.at("minItems").dump() + " items");
        }
        if (s.find("maxItems") != s.end() && s.at("maxItems").is_number() &&
            static_cast<double>(value.size()) > s.at("maxItems").get<double>()) {
            addError(errors, path, "must have at most " + s.at("maxItems").dump() + " items");
        }
        Json::const_iterator prefixIt = s.find("prefixItems");
        if (prefixIt == s.end() || !prefixIt->is_array()) {
            Json::const_iterator itemsIt = s.find("items");
            if (itemsIt != s.end() && itemsIt->is_array()) prefixIt = itemsIt;
        }
        Json::const_iterator itemsIt = s.find("items");
        for (size_t i = 0; i < value.size(); ++i) {
            const Json* itemSchema = 0;
            if (prefixIt != s.end() && prefixIt->is_array() && i < prefixIt->size()) {
                itemSchema = &(*prefixIt)[i];
            } else if (itemsIt != s.end() && itemsIt->is_object()) {
                itemSchema = &(*itemsIt);
            }
            if (itemSchema) validateNode(root, *itemSchema, value[i], childPath(path, i), errors);
        }
        if (s.find("uniqueItems") != s.end() && s.at("uniqueItems").is_boolean() &&
            s.at("uniqueItems").get<bool>()) {
            for (size_t i = 0; i < value.size(); ++i) {
                for (size_t j = i + 1; j < value.size(); ++j) {
                    if (value[i] == value[j]) {
                        addError(errors, childPath(path, j), "duplicate item");
                        break;
                    }
                }
            }
        }
    }

    if (value.is_object()) {
        Json::const_iterator reqIt = s.find("required");
        if (reqIt != s.end() && reqIt->is_array()) {
            for (size_t i = 0; i < reqIt->size(); ++i) {
                if (!(*reqIt)[i].is_string()) continue;
                const std::string key = (*reqIt)[i].get<std::string>();
                if (value.find(key) == value.end()) {
                    addError(errors, childPath(path, key), "is required");
                }
            }
        }
        Json::const_iterator propsIt = s.find("properties");
        Json::const_iterator addIt = s.find("additionalProperties");
        for (Json::const_iterator it = value.begin(); it != value.end(); ++it) {
            const std::string key = it.key();
            bool matched = false;
            if (propsIt != s.end() && propsIt->is_object()) {
                Json::const_iterator prop = propsIt->find(key);
                if (prop != propsIt->end()) {
                    matched = true;
                    validateNode(root, *prop, it.value(), childPath(path, key), errors);
                }
            }
            if (!matched) {
                if (addIt != s.end()) {
                    if (addIt->is_boolean() && !addIt->get<bool>()) {
                        addError(errors, childPath(path, key), "is not an allowed property");
                    } else if (addIt->is_object() || addIt->is_boolean()) {
                        validateNode(root, *addIt, it.value(), childPath(path, key), errors);
                    }
                }
            }
        }
    }
}

std::string formatPath(const std::string& pointer) {
    if (pointer.empty()) return "root";
    std::string out;
    size_t start = 1;
    bool first = true;
    while (start <= pointer.size()) {
        size_t slash = pointer.find('/', start);
        std::string raw = slash == std::string::npos ? pointer.substr(start) : pointer.substr(start, slash - start);
        std::string seg = pointerUnescape(raw);
        if (!first) out += ".";
        first = false;
        out += seg;
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
    return out;
}

}  // namespace

bool validateAgainstSchema(const Json& schema, const Json& value, std::vector<ValidationError>& errors) {
    const size_t before = errors.size();
    validateNode(schema, schema, value, "", errors);
    return errors.size() == before;
}

Json coerceAgainstSchema(const Json& schema, const Json& value) {
    Json current = value;
    dropOptionalNulls(schema, schema, current);
    current = convertValue(schema, schema, current);
    return current;
}

Json validateToolArguments(const ToolDef& tool, const ToolCall& toolCall) {
    if (toolCall.hasArgumentsError) {
        throw std::runtime_error("Invalid arguments for tool \"" + tool.name + "\": " + toolCall.argumentsError);
    }
    Json copy = toolCall.arguments;
    Json coerced = coerceAgainstSchema(tool.parameters, copy);
    std::vector<ValidationError> errors;
    if (validateAgainstSchema(tool.parameters, coerced, errors)) {
        return coerced;
    }
    std::string message = "Validation failed for tool \"" + tool.name + "\":\n";
    for (size_t i = 0; i < errors.size(); ++i) {
        message += "  - " + formatPath(errors[i].path) + ": " + errors[i].message + "\n";
    }
    message += "\nReceived arguments:\n" + toolCall.arguments.dump(2);
    throw std::runtime_error(message);
}

}  // namespace ai
}  // namespace pi
