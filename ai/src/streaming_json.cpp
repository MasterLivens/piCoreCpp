#include <pi/ai/streaming_json.hpp>

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace pi {
namespace ai {

namespace {

bool isWhitespace(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool isDelimiter(char c) {
    return isWhitespace(c) || c == ',' || c == ']' || c == '}' || c == ':';
}

bool isHex(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

unsigned hexValue(char c) {
    if (c >= '0' && c <= '9') return static_cast<unsigned>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<unsigned>(c - 'a' + 10);
    return static_cast<unsigned>(c - 'A' + 10);
}

void appendUtf8(std::string& out, unsigned codepoint) {
    if (codepoint <= 0x7F) {
        out += static_cast<char>(codepoint);
    } else if (codepoint <= 0x7FF) {
        out += static_cast<char>(0xC0 | (codepoint >> 6));
        out += static_cast<char>(0x80 | (codepoint & 0x3F));
    } else if (codepoint <= 0xFFFF) {
        out += static_cast<char>(0xE0 | (codepoint >> 12));
        out += static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (codepoint & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (codepoint >> 18));
        out += static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (codepoint & 0x3F));
    }
}

bool parseNumberToken(const std::string& token, double& out) {
    if (token.empty()) return false;
    // Partial numbers such as "12." or "-" do not parse.
    const char* start = token.c_str();
    char* end = 0;
    double value = std::strtod(start, &end);
    if (!end || end == start) return false;
    if (*end != '\0') {
        // A trailing exponent marker or dot is a valid in-progress number.
        for (const char* p = end; *p; ++p) {
            if (*p != 'e' && *p != 'E' && *p != '+' && *p != '-' && *p != '.') return false;
        }
    }
    if (!std::isfinite(value)) return false;
    out = value;
    return true;
}

bool parsePendingScalar(const std::string& token, Json& out) {
    if (token.empty()) return false;
    if (token == "true" || (token.size() < 4 && std::string("true").compare(0, token.size(), token) == 0 &&
                            token.size() > 0)) {
        out = true;
        return true;
    }
    if (token == "false" || (token.size() < 5 && std::string("false").compare(0, token.size(), token) == 0)) {
        out = false;
        return true;
    }
    if (token == "null" || (token.size() < 4 && std::string("null").compare(0, token.size(), token) == 0)) {
        out = Json();
        return true;
    }
    double value = 0;
    if (parseNumberToken(token, value)) {
        out = value;
        return true;
    }
    return false;
}

std::string trim(const std::string& value) {
    size_t start = 0;
    while (start < value.size() && isWhitespace(value[start])) ++start;
    size_t end = value.size();
    while (end > start && isWhitespace(value[end - 1])) --end;
    return value.substr(start, end - start);
}

bool isValidEscape(const std::string& json, size_t index) {
    const char c = json[index];
    return c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't';
}

std::string repairJson(const std::string& json) {
    std::string repaired;
    repaired.reserve(json.size());
    bool inString = false;
    for (size_t index = 0; index < json.size(); ++index) {
        const char c = json[index];
        if (!inString) {
            repaired += c;
            if (c == '"') inString = true;
            continue;
        }
        if (c == '"') {
            repaired += c;
            inString = false;
            continue;
        }
        if (c == '\\') {
            if (index + 1 >= json.size()) {
                repaired += "\\\\";
                continue;
            }
            const char next = json[index + 1];
            if (next == 'u') {
                bool validUnicode = index + 5 < json.size();
                if (validUnicode) {
                    for (size_t k = index + 2; k < index + 6; ++k) {
                        if (!isHex(json[k])) {
                            validUnicode = false;
                            break;
                        }
                    }
                }
                if (validUnicode) {
                    repaired += "\\u";
                    repaired.append(json, index + 2, 4);
                    index += 5;
                    continue;
                }
            }
            if (isValidEscape(json, index + 1)) {
                repaired += '\\';
                repaired += next;
                index += 1;
                continue;
            }
            repaired += "\\\\";
            continue;
        }
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc >= 0x00 && uc <= 0x1F) {
            switch (c) {
                case '\b': repaired += "\\b"; break;
                case '\f': repaired += "\\f"; break;
                case '\n': repaired += "\\n"; break;
                case '\r': repaired += "\\r"; break;
                case '\t': repaired += "\\t"; break;
                default: {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", uc);
                    repaired += buf;
                    break;
                }
            }
        } else {
            repaired += c;
        }
    }
    return repaired;
}

}  // namespace

enum class ParserPhase {
    RootValue,
    RootDone,
    ArrayValueOrClose,
    ArrayValue,
    ArrayCommaOrClose,
    ObjectKeyOrClose,
    ObjectKey,
    ObjectColon,
    ObjectValue,
    ObjectCommaOrClose
};

enum class ParserMode { Normal, String, Token };

struct ParserFrame {
    bool isObject;
    Json container;
    ParserPhase phase;
    std::string key;

    ParserFrame(bool object) : isObject(object), container(object ? Json::object() : Json::array()), phase(object ? ParserPhase::ObjectKeyOrClose : ParserPhase::ArrayValueOrClose) {}
};

struct StreamingJsonParser::Impl {
    ParserMode mode;
    ParserPhase rootPhase;
    std::vector<ParserFrame> stack;
    Json rootValue;
    bool hasRootValue;
    std::string stringBuf;
    bool stringIsKey;
    bool escapePending;
    int unicodeRemaining;
    unsigned unicodeValue;
    unsigned pendingHighSurrogate;
    std::string token;
    size_t pos;
    bool dirty;

    Impl()
        : mode(ParserMode::Normal),
          rootPhase(ParserPhase::RootValue),
          rootValue(),
          hasRootValue(false),
          stringIsKey(false),
          escapePending(false),
          unicodeRemaining(0),
          unicodeValue(0),
          pendingHighSurrogate(0),
          pos(0),
          dirty(false) {}

    ParserPhase currentPhase() const {
        if (stack.empty()) return rootPhase;
        return stack.back().phase;
    }

    void setPhase(ParserPhase phase) {
        if (stack.empty()) rootPhase = phase;
        else stack.back().phase = phase;
    }

    void deliver(const Json& value) {
        if (stack.empty()) {
            rootValue = value;
            hasRootValue = true;
            rootPhase = ParserPhase::RootDone;
            return;
        }
        ParserFrame& frame = stack.back();
        if (!frame.isObject) {
            frame.container.push_back(value);
            frame.phase = ParserPhase::ArrayCommaOrClose;
        } else {
            frame.container[frame.key] = value;
            frame.key.clear();
            frame.phase = ParserPhase::ObjectCommaOrClose;
        }
    }

    void closeContainer() {
        ParserFrame frame = stack.back();
        stack.pop_back();
        deliver(frame.container);
    }

    void flushHighSurrogate() {
        if (pendingHighSurrogate != 0) {
            appendUtf8(stringBuf, pendingHighSurrogate);
            pendingHighSurrogate = 0;
        }
    }

    void appendCodeUnit(unsigned unit) {
        if (unit >= 0xD800 && unit <= 0xDBFF) {
            flushHighSurrogate();
            pendingHighSurrogate = unit;
            return;
        }
        if (unit >= 0xDC00 && unit <= 0xDFFF) {
            if (pendingHighSurrogate != 0) {
                const unsigned codepoint =
                    0x10000 + ((pendingHighSurrogate - 0xD800) << 10) + (unit - 0xDC00);
                appendUtf8(stringBuf, codepoint);
                pendingHighSurrogate = 0;
            } else {
                appendUtf8(stringBuf, unit);
            }
            return;
        }
        flushHighSurrogate();
        appendUtf8(stringBuf, unit);
    }

    void endString() {
        flushHighSurrogate();
        if (stringIsKey) {
            if (!stack.empty() && stack.back().isObject) {
                stack.back().key = stringBuf;
                stack.back().phase = ParserPhase::ObjectColon;
            }
        } else {
            deliver(Json(stringBuf));
        }
        stringBuf.clear();
        mode = ParserMode::Normal;
        dirty = true;
    }

    void finalizeToken() {
        std::string raw = token;
        token.clear();
        mode = ParserMode::Normal;
        if (raw.empty()) return;
        Json parsed = Json::parse(raw, nullptr, false);
        if (!parsed.is_discarded()) {
            deliver(parsed);
            dirty = true;
        }
    }

    void beginValue() {
        ParserPhase phase = currentPhase();
        if (phase == ParserPhase::ArrayValueOrClose) {
            setPhase(ParserPhase::ArrayValue);
        }
    }

    void advance(const std::string& text) {
        while (pos < text.size()) {
            const char c = text[pos];

            if (mode == ParserMode::String) {
                pos++;
                if (unicodeRemaining > 0) {
                    if (isHex(c)) {
                        unicodeValue = unicodeValue * 16 + hexValue(c);
                        unicodeRemaining--;
                        if (unicodeRemaining == 0) {
                            appendCodeUnit(unicodeValue);
                            unicodeValue = 0;
                        }
                    } else {
                        // Malformed \u escape: show the collected digits and reprocess char.
                        unicodeRemaining = 0;
                        unicodeValue = 0;
                        pos--;
                    }
                    continue;
                }
                if (escapePending) {
                    escapePending = false;
                    switch (c) {
                        case '"': stringBuf += '"'; break;
                        case '\\': stringBuf += '\\'; break;
                        case '/': stringBuf += '/'; break;
                        case 'b': stringBuf += '\b'; break;
                        case 'f': stringBuf += '\f'; break;
                        case 'n': stringBuf += '\n'; break;
                        case 'r': stringBuf += '\r'; break;
                        case 't': stringBuf += '\t'; break;
                        case 'u':
                            unicodeRemaining = 4;
                            unicodeValue = 0;
                            break;
                        default:
                            stringBuf += c;
                            break;
                    }
                    continue;
                }
                if (c == '\\') {
                    escapePending = true;
                    continue;
                }
                if (c == '"') {
                    endString();
                    continue;
                }
                stringBuf += c;
                continue;
            }

            if (mode == ParserMode::Token) {
                if (isDelimiter(c)) {
                    finalizeToken();
                    continue;
                }
                token += c;
                pos++;
                continue;
            }

            // Normal mode: structure and value starts.
            if (isWhitespace(c)) {
                pos++;
                continue;
            }

            const ParserPhase phase = currentPhase();
            if (phase == ParserPhase::RootDone) {
                pos = text.size();
                break;
            }
            if (phase == ParserPhase::ArrayValueOrClose) {
                if (c == ']') {
                    pos++;
                    closeContainer();
                    continue;
                }
            } else if (phase == ParserPhase::ArrayCommaOrClose) {
                if (c == ',') {
                    pos++;
                    setPhase(ParserPhase::ArrayValue);
                    continue;
                }
                if (c == ']') {
                    pos++;
                    closeContainer();
                    continue;
                }
                pos++;
                continue;
            } else if (phase == ParserPhase::ObjectKeyOrClose) {
                if (c == '}') {
                    pos++;
                    closeContainer();
                    continue;
                }
            } else if (phase == ParserPhase::ObjectCommaOrClose) {
                if (c == ',') {
                    pos++;
                    setPhase(ParserPhase::ObjectKey);
                    continue;
                }
                if (c == '}') {
                    pos++;
                    closeContainer();
                    continue;
                }
                pos++;
                continue;
            } else if (phase == ParserPhase::ObjectColon) {
                if (c == ':') {
                    pos++;
                    setPhase(ParserPhase::ObjectValue);
                    continue;
                }
                pos++;
                continue;
            }

            const bool keyExpected =
                phase == ParserPhase::ObjectKeyOrClose || phase == ParserPhase::ObjectKey;
            if (keyExpected) {
                if (c == '"') {
                    if (phase == ParserPhase::ObjectKeyOrClose) setPhase(ParserPhase::ObjectKey);
                    mode = ParserMode::String;
                    stringBuf.clear();
                    stringIsKey = true;
                    escapePending = false;
                    unicodeRemaining = 0;
                    pos++;
                    continue;
                }
                pos++;
                continue;
            }

            // Value position.
            beginValue();
            if (c == '"') {
                mode = ParserMode::String;
                stringBuf.clear();
                stringIsKey = false;
                escapePending = false;
                unicodeRemaining = 0;
                pos++;
                continue;
            }
            if (c == '{') {
                stack.push_back(ParserFrame(true));
                pos++;
                continue;
            }
            if (c == '[') {
                stack.push_back(ParserFrame(false));
                pos++;
                continue;
            }
            mode = ParserMode::Token;
            token.clear();
            token += c;
            pos++;
        }
    }

    bool pendingValue(Json& out) const {
        if (mode == ParserMode::String && !stringIsKey) {
            out = stringBuf;
            return true;
        }
        if (mode == ParserMode::Token) {
            return parsePendingScalar(token, out);
        }
        return false;
    }

    Json snapshot() const {
        Json pending;
        const bool hasPending = pendingValue(pending);
        if (stack.empty()) {
            if (rootPhase == ParserPhase::RootDone && hasRootValue) return rootValue;
            if (hasPending) return pending;
            return Json();
        }
        Json cur = stack.back().container;
        if (hasPending) {
            const ParserFrame& top = stack.back();
            if (!top.isObject && top.phase == ParserPhase::ArrayValue) {
                cur.push_back(pending);
            } else if (top.isObject && top.phase == ParserPhase::ObjectValue) {
                cur[top.key] = pending;
            }
        }
        for (size_t i = stack.size(); i > 1; --i) {
            const ParserFrame& parent = stack[i - 2];
            Json parentValue = parent.container;
            if (!parent.isObject) {
                if (parent.phase == ParserPhase::ArrayValue ||
                    parent.phase == ParserPhase::ArrayValueOrClose) {
                    parentValue.push_back(cur);
                }
            } else {
                if (parent.phase == ParserPhase::ObjectValue) {
                    parentValue[parent.key] = cur;
                }
            }
            cur = parentValue;
        }
        return cur;
    }
};

StreamingJsonParser::StreamingJsonParser() : impl_(new Impl()), text_() {}

StreamingJsonParser::StreamingJsonParser(const StreamingJsonParser& other)
    : impl_(new Impl(*other.impl_)), text_(other.text_) {}

StreamingJsonParser& StreamingJsonParser::operator=(const StreamingJsonParser& other) {
    if (this != &other) {
        impl_.reset(new Impl(*other.impl_));
        text_ = other.text_;
    }
    return *this;
}

StreamingJsonParser::~StreamingJsonParser() {}

void StreamingJsonParser::append(const std::string& delta) {
    if (delta.empty()) return;
    text_ += delta;
    impl_->dirty = true;
    impl_->advance(text_);
}

Json StreamingJsonParser::snapshot() const {
    Json value = impl_->snapshot();
    return value;
}

void StreamingJsonParser::finish(ToolCall& out) const {
    const std::string trimmed = trim(text_);
    if (trimmed.empty()) {
        out.arguments = Json::object();
        out.hasArgumentsError = false;
        return;
    }
    Json parsed = Json::parse(trimmed, nullptr, false);
    std::string error;
    if (parsed.is_discarded()) {
        const std::string repaired = repairJson(trimmed);
        if (repaired != trimmed) {
            parsed = Json::parse(repaired, nullptr, false);
        }
        if (parsed.is_discarded()) {
            error = "Invalid JSON";
        }
    }
    if (error.empty() && (!parsed.is_object())) {
        error = "Tool arguments must be a JSON object";
    }
    if (!error.empty()) {
        out.arguments = Json::object();
        out.hasArgumentsError = true;
        out.argumentsError = error + "\n\nReceived arguments:\n" + text_;
        return;
    }
    out.arguments = parsed;
    out.hasArgumentsError = false;
}

ToolCallArgumentsStream::ToolCallArgumentsStream()
    : parser_(), arguments_(Json::object()) {}

Json ToolCallArgumentsStream::partialArguments() const {
    Json snapshot = parser_.snapshot();
    if (!snapshot.is_object()) return Json::object();
    return snapshot;
}

Json ToolCallArgumentsStream::append(const std::string& delta) {
    parser_.append(delta);
    arguments_ = partialArguments();
    return arguments_;
}

ToolCallArgumentsStream::ReplaceResult ToolCallArgumentsStream::replace(const std::string& text) {
    ReplaceResult result;
    if (text.compare(0, parser_.text().size(), parser_.text()) == 0) {
        const std::string delta = text.substr(parser_.text().size());
        result.hasDelta = true;
        result.delta = delta;
        if (delta.empty()) {
            result.arguments = arguments_;
        } else {
            result.arguments = append(delta);
        }
        return result;
    }
    parser_ = StreamingJsonParser();
    arguments_ = Json::object();
    result.hasDelta = false;
    result.arguments = append(text);
    return result;
}

void ToolCallArgumentsStream::finish(ToolCall& out) const {
    parser_.finish(out);
}

}  // namespace ai
}  // namespace pi
