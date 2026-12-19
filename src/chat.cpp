#include "chat.h"

#include "tokenizer.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <ctime>
#include <initializer_list>
#include <random>

#include <nlohmann/json.hpp>

namespace mg {

// ---------------------------------------------------------------------------------------------
// Python-compatible formatting
// ---------------------------------------------------------------------------------------------

std::string py_float_repr(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
    if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";

    // shortest round-trip digits, as "[-]d[.ddd]e[+-]XX"
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
    std::string_view s(buf, (size_t) (res.ptr - buf));
    std::string out;
    if (s[0] == '-') {
        out += '-';
        s.remove_prefix(1);
    }
    size_t epos = s.find('e');
    std::string digits;
    for (char c : s.substr(0, epos)) {
        if (c != '.') digits += c;
    }
    int exp10 = 0;
    {
        std::string_view e = s.substr(epos + 1);
        if (!e.empty() && e[0] == '+') e.remove_prefix(1);
        std::from_chars(e.data(), e.data() + e.size(), exp10);
    }
    int nd = (int) digits.size();
    int decpt = exp10 + 1;   // value = 0.DIGITS * 10^decpt
    if (decpt > -4 && decpt <= 16) {
        if (decpt <= 0) {
            out += "0.";
            out.append((size_t) -decpt, '0');
            out += digits;
        } else if (decpt >= nd) {
            out += digits;
            out.append((size_t) (decpt - nd), '0');
            out += ".0";
        } else {
            out.append(digits, 0, (size_t) decpt);
            out += '.';
            out.append(digits, (size_t) decpt, std::string::npos);
        }
    } else {
        out += digits[0];
        if (nd > 1) {
            out += '.';
            out.append(digits, 1, std::string::npos);
        }
        out += 'e';
        out += exp10 < 0 ? '-' : '+';
        int a = std::abs(exp10);
        if (a < 10) out += '0';
        out += std::to_string(a);
    }
    return out;
}

namespace {

void py_json_string(const std::string & s, std::string & out) {
    static const char * hex = "0123456789abcdef";
    out += '"';
    size_t run = 0;
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char) s[i];
        const char * esc = nullptr;
        char ubuf[7];
        switch (c) {
            case '"': esc = "\\\""; break;
            case '\\': esc = "\\\\"; break;
            case '\n': esc = "\\n"; break;
            case '\r': esc = "\\r"; break;
            case '\t': esc = "\\t"; break;
            case '\b': esc = "\\b"; break;
            case '\f': esc = "\\f"; break;
            default:
                if (c < 0x20) {
                    ubuf[0] = '\\'; ubuf[1] = 'u'; ubuf[2] = '0'; ubuf[3] = '0';
                    ubuf[4] = hex[c >> 4]; ubuf[5] = hex[c & 15]; ubuf[6] = 0;
                    esc = ubuf;
                }
        }
        if (esc) {
            out.append(s, run, i - run);
            out += esc;
            run = i + 1;
        }
    }
    out.append(s, run, std::string::npos);
    out += '"';
}

void py_json_number(const ojson & v, std::string & out) {
    if (v.is_number_unsigned()) out += std::to_string(v.get<uint64_t>());
    else if (v.is_number_integer()) out += std::to_string(v.get<int64_t>());
    else out += py_float_repr(v.get<double>());
}

void py_json_write(const ojson & v, bool sort_keys, const char * item_sep, const char * key_sep, std::string & out) {
    switch (v.type()) {
        case ojson::value_t::null: out += "null"; break;
        case ojson::value_t::boolean: out += v.get<bool>() ? "true" : "false"; break;
        case ojson::value_t::string: py_json_string(v.get_ref<const std::string &>(), out); break;
        case ojson::value_t::number_integer:
        case ojson::value_t::number_unsigned:
        case ojson::value_t::number_float: py_json_number(v, out); break;
        case ojson::value_t::array: {
            out += '[';
            bool first = true;
            for (const auto & e : v) {
                if (!first) out += item_sep;
                first = false;
                py_json_write(e, sort_keys, item_sep, key_sep, out);
            }
            out += ']';
            break;
        }
        case ojson::value_t::object: {
            out += '{';
            bool first = true;
            auto put = [&](const std::string & k, const ojson & val) {
                if (!first) out += item_sep;
                first = false;
                py_json_string(k, out);
                out += key_sep;
                py_json_write(val, sort_keys, item_sep, key_sep, out);
            };
            if (sort_keys) {
                // Python compares str by code point, which is byte order in UTF-8.
                std::vector<std::pair<const std::string *, const ojson *>> items;
                items.reserve(v.size());
                for (auto it = v.begin(); it != v.end(); ++it) items.emplace_back(&it.key(), &it.value());
                std::stable_sort(items.begin(), items.end(), [](const auto & a, const auto & b) { return *a.first < *b.first; });
                for (const auto & kv : items) put(*kv.first, *kv.second);
            } else {
                for (auto it = v.begin(); it != v.end(); ++it) put(it.key(), it.value());
            }
            out += '}';
            break;
        }
        default: throw ChatError("value is not JSON serializable", false);
    }
}

// --- Jinja value model: a `const ojson *` where nullptr means Undefined --------------------------

using Val = const ojson *;

const ojson kNone = nullptr;   // Python None, e.g. what dict.get() returns for a missing key
const ojson kEmptyStr = "";

[[noreturn]] void fail(const std::string & msg) { throw ChatError(msg, false); }
[[noreturn]] void unsupported(const std::string & what) { throw ChatError("unsupported: " + what, false); }

// obj.key / obj['key']: a missing key and any non-dict give Undefined; on Undefined itself it is an error.
Val attr(Val v, const char * key) {
    if (!v) fail(std::string("'") + key + "' of an undefined value");
    if (!v->is_object()) return nullptr;
    auto it = v->find(key);
    return it == v->end() ? nullptr : &*it;
}

// obj.get('key', default): only dicts have the method.
Val dict_get(Val v, const char * key, Val def = &kNone) {
    if (!v || !v->is_object()) fail("value has no method 'get'");
    auto it = v->find(key);
    return it == v->end() ? def : &*it;
}

bool truthy(Val v) {
    if (!v) return false;
    switch (v->type()) {
        case ojson::value_t::null: return false;
        case ojson::value_t::boolean: return v->get<bool>();
        case ojson::value_t::number_integer: return v->get<int64_t>() != 0;
        case ojson::value_t::number_unsigned: return v->get<uint64_t>() != 0;
        case ojson::value_t::number_float: return v->get<double>() != 0.0;
        case ojson::value_t::string: return !v->get_ref<const std::string &>().empty();
        case ojson::value_t::array:
        case ojson::value_t::object: return !v->empty();
        default: return false;
    }
}

bool is_str(Val v) { return v && v->is_string(); }
bool str_eq(Val v, std::string_view s) { return is_str(v) && v->get_ref<const std::string &>() == s; }
bool is_false(Val v) { return v && v->is_boolean() && !v->get<bool>(); }   // Jinja `is sameas false`

// str(x) as used by the `~` operator and the `string` filter; Undefined renders as "".
std::string py_str(Val v) {
    if (!v) return "";
    switch (v->type()) {
        case ojson::value_t::null: return "None";
        case ojson::value_t::boolean: return v->get<bool>() ? "True" : "False";
        case ojson::value_t::string: return v->get<std::string>();
        case ojson::value_t::number_integer:
        case ojson::value_t::number_unsigned:
        case ojson::value_t::number_float: {
            std::string s;
            py_json_number(*v, s);
            return s;
        }
        default: unsupported("a list or object where a string is expected");
    }
}

// Python ==, for JSON-derived values (True == 1, 1 == 1.0).
bool py_eq(const ojson & a, const ojson & b) {
    auto is_int = [](const ojson & v) { return v.is_number_integer(); };
    auto num = [](const ojson & v, double & d) {
        if (v.is_boolean()) d = v.get<bool>() ? 1 : 0;
        else if (v.is_number()) d = v.get<double>();
        else return false;
        return true;
    };
    double x, y;
    if (is_int(a) && is_int(b)) return a == b;
    if (num(a, x) && num(b, y)) return x == y;
    if (a.is_string() && b.is_string()) return a.get_ref<const std::string &>() == b.get_ref<const std::string &>();
    if (a.is_null() && b.is_null()) return true;
    if (a.is_array() && b.is_array()) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); i++) {
            if (!py_eq(a[i], b[i])) return false;
        }
        return true;
    }
    if (a.is_object() && b.is_object()) {
        if (a.size() != b.size()) return false;
        for (auto it = a.begin(); it != a.end(); ++it) {
            auto o = b.find(it.key());
            if (o == b.end() || !py_eq(it.value(), *o)) return false;
        }
        return true;
    }
    return false;
}

// Iterate like Jinja's `for x in v`: lists yield items, dicts yield keys, strings yield characters.
template <typename F> void for_each_item(Val v, F && f) {
    if (!v) return;   // iterating Undefined yields nothing
    if (v->is_array()) {
        for (const auto & e : *v) f(e);
    } else if (v->is_object()) {
        for (auto it = v->begin(); it != v->end(); ++it) {
            ojson k = it.key();
            f(k);
        }
    } else if (v->is_string()) {
        const std::string & s = v->get_ref<const std::string &>();
        for (size_t i = 0; i < s.size();) {
            size_t n = 1;
            while (i + n < s.size() && ((unsigned char) s[i + n] & 0xC0) == 0x80) n++;
            ojson ch = s.substr(i, n);
            f(ch);
            i += n;
        }
    } else {
        fail("value is not iterable");
    }
}

// str.replace(from, to)
std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    size_t pos = s.find(from);
    if (pos == std::string::npos) return s;
    std::string out;
    out.reserve(s.size() + 16);
    size_t cur = 0;
    for (; pos != std::string::npos; pos = s.find(from, cur)) {
        out.append(s, cur, pos - cur);
        out.append(to);
        cur = pos + from.size();
    }
    out.append(s, cur, std::string::npos);
    return out;
}

// {%- macro esc(value) -%}: breaks "<|" (every special token starts with it) and the bare media placeholders
std::string esc(std::string s) {
    s = replace_all(std::move(s), "<|", "< |");
    s = replace_all(std::move(s), "<image>", "< image>");
    return replace_all(std::move(s), "<video>", "< video>");
}

// {%- macro esc_header(value) -%}
std::string esc_header(std::string s) {
    s = esc(std::move(s));
    for (char & c : s) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return s;
}

// {%- macro esc_attr(value) -%}
std::string esc_attr(std::string s) {
    s = esc_header(std::move(s));
    s = replace_all(std::move(s), "&", "&amp;");
    s = replace_all(std::move(s), "\"", "&quot;");
    s = replace_all(std::move(s), "'", "&#39;");
    s = replace_all(std::move(s), "<", "&lt;");
    return replace_all(std::move(s), ">", "&gt;");
}

std::string tojson(const ojson & v) {
    std::string out;
    py_json_write(v, /*sort_keys=*/false, ", ", ": ", out);
    return out;
}

struct Out {
    std::vector<PromptPart> parts;
    void add(std::string_view s, bool is_input) {
        if (s.empty()) return;
        if (!parts.empty() && !parts.back().image && parts.back().is_input == is_input) parts.back().text.append(s);
        else parts.push_back({std::string(s), is_input, nullptr});
    }
    void image(const ojson * item) { parts.push_back({"<|patch|>", false, item}); }
    void lit(std::string_view s) { add(s, false); }
    void in(std::string_view s) { add(s, true); }
    void append(const Out & o) {
        for (const auto & p : o.parts) {
            if (p.image) parts.push_back(p);
            else add(p.text, p.is_input);
        }
    }
    bool empty() const { return parts.empty(); }
};

struct RenderCtx {
    bool has_video = false;
    bool name_only = false;   // deferred_render_mode == 'tool_name_only'
};

bool one_of(Val v, std::initializer_list<std::string_view> names) {
    if (!is_str(v)) return false;
    const std::string & s = v->get_ref<const std::string &>();
    return std::find(names.begin(), names.end(), s) != names.end();
}

// {%- macro render_content(content) -%}
Out render_content(Val content, RenderCtx & rc) {
    Out out;
    if (!content || content->is_null()) return out;   // Undefined is "not none" but iterates as empty
    if (content->is_string()) {
        out.in(esc(content->get_ref<const std::string &>()));
        return out;
    }
    for_each_item(content, [&](const ojson & part) {
        Val type = dict_get(&part, "type", &kEmptyStr);
        if (one_of(type, {"image", "input_image", "image_url"})) {
            out.image(&part);
        } else if (one_of(type, {"video", "input_video", "video_url"})) {
            out.lit("<|video|>");
            rc.has_video = true;
        } else if (one_of(type, {"text", "input_text", "output_text"})) {
            out.in(esc(py_str(dict_get(&part, "text", &kEmptyStr))));
        }
    });
    return out;
}

// {%- macro fn_line(name, fn, deferred) -%}; `name` is the value printed as the function's name
void fn_line(Out & out, Val name, Val fn, bool deferred, const RenderCtx & rc) {
    Val d = attr(fn, "description");
    Val desc = truthy(d) ? d : &kEmptyStr;
    Val p = attr(fn, "parameters");
    if (deferred) {
        const std::string text = (rc.name_only ? std::string() : py_str(desc) + " ") + "[deferred: use tool_search to load full schema]";
        if (!name) fail("an undefined function name is not JSON serializable");
        out.lit("\n{\"name\": ");
        out.in(esc(tojson(*name)));
        out.lit(", \"description\": ");
        out.in(esc(tojson(ojson(text))));
        out.lit(", \"defer_loading\": true}");
        return;
    }
    std::string params;
    if (!truthy(p)) {
        params = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (p->is_object() && !p->contains("additionalProperties")) {
        params = tojson(*p);
        params.pop_back();
        params += ", \"additionalProperties\": false}";
    } else {
        params = tojson(*p);
    }
    if (!name) fail("an undefined function name is not JSON serializable");
    out.lit("\n{\"name\": ");
    out.in(esc(tojson(*name)));
    out.lit(", \"description\": ");
    out.in(esc(tojson(*desc)));
    out.lit(", \"parameters\": ");
    out.in(esc(params));
    out.lit("}");
}

const char * const kToolsHead =
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
    "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
    "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE"
    "</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that "
    "spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular "
    "expressions.\n"
    "Here are the functions available in JSONSchema format:\n";
const char * const kToolsTail =
    "\n\n"
    "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own "
    "message (one tool call per message) in consecutive messages, as shown below:\n"
    "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than "
    "`example_tool_name_1.example_function_name_1`)\n\n"
    "to=example_tool_name_1.example_function_name_1\n\n"
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
    "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "to=example_tool_name_2.example_function_name_2\n\n"
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
    "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" "
    "lines\n</atem:parameter>\n"
    "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "Tool Use Constraints:\n"
    "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across "
    "separate messages in the same assistant turn, one per message.";

// `x.function if x.function is defined else x`
Val function_of(Val x) {
    Val fn = attr(x, "function");
    return fn ? fn : x;
}

// {%- macro render_tool_defs(tools) -%}
Out render_tool_defs(Val tools, const RenderCtx & rc) {
    Out meta, fns;
    bool loose = false;
    const ojson no_members = ojson::array();
    for_each_item(tools, [&](const ojson & tool) {
        if (!str_eq(attr(&tool, "type"), "namespace")) {
            Val fn = function_of(&tool);
            if (!loose) meta.lit("\n{\"name\": \"\", \"description\": \"\"}");
            loose = true;
            fn_line(fns, attr(fn, "name"), fn, truthy(attr(fn, "defer_loading")), rc);
            return;
        }
        const bool ns_deferred = truthy(attr(&tool, "defer_loading"));
        Val nd = attr(&tool, "description");
        Val ns_desc = truthy(nd) ? nd : &kEmptyStr;
        Val mem = attr(&tool, "tools");
        Val members = truthy(mem) ? mem : &no_members;
        // In a deferred namespace only functions that are explicitly not deferred, next to ones that are not
        // explicitly so, keep their full schema.
        bool any_not_false = false, any_false = false;
        for_each_item(members, [&](const ojson & m) {
            Val dl = attr(function_of(&m), "defer_loading");
            any_not_false = any_not_false || !is_false(dl);
            any_false = any_false || is_false(dl);
        });
        ojson desc_text;
        if (ns_deferred) {
            desc_text = rc.name_only ? std::string("[deferred: use tool_search to load descriptions and schemas]")
                                     : (truthy(ns_desc) ? py_str(ns_desc) + " " : std::string()) + "[deferred: use tool_search to discover functions]";
            ns_desc = &desc_text;
        }
        Val ns_name = attr(&tool, "name");
        if (!ns_name) fail("an undefined namespace name is not JSON serializable");
        meta.lit("\n{\"name\": ");
        meta.in(esc(tojson(*ns_name)));
        meta.lit(", \"description\": ");
        meta.in(esc(tojson(*ns_desc)));
        meta.lit(ns_deferred ? ", \"has_deferred_functions\": true}" : "}");
        for_each_item(members, [&](const ojson & m) {
            Val mfn = function_of(&m);
            Val dl = attr(mfn, "defer_loading");
            const bool eager = any_not_false && any_false && is_false(dl);
            if (ns_deferred && !eager && !rc.name_only) return;
            const ojson full_name = py_str(ns_name) + "." + py_str(attr(mfn, "name"));
            fn_line(fns, &full_name, mfn, ns_deferred ? !eager : truthy(dl), rc);
        });
    });
    Out out;
    out.lit(kToolsHead);
    out.lit("// Tool metadata");
    out.append(meta);
    out.lit("\n// Function schemas");
    out.append(fns);
    out.lit(kToolsTail);
    return out;
}

// {%- macro render_valid_recipients(tools) -%}
Out render_valid_recipients(Val tools) {
    Out out;
    out.lit("Use the appropriate recipient for each message:\n\n"
            "- \"self\": private reasoning and tool planning.\n"
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
            "messages sent to the user before or between tool calls.\n");
    std::vector<std::string> names;
    if (truthy(tools)) {
        bool first_is_none = true;
        for_each_item(tools, [&](const ojson & tool) {
            if (str_eq(attr(&tool, "type"), "namespace")) {
                names.push_back(py_str(attr(&tool, "name")) + ".*");
            } else if (first_is_none) {
                Val first = attr(function_of(&tool), "name");
                first_is_none = first && first->is_null();
                names.push_back("[func_name] (e.g., " + py_str(first) + ")");
            }
        });
        // | unique(case_sensitive=true) | sort(case_sensitive=true): by code point, which is byte order in UTF-8
        std::vector<std::string> uniq;
        for (auto & n : names) {
            if (std::find(uniq.begin(), uniq.end(), n) == uniq.end()) uniq.push_back(std::move(n));
        }
        std::stable_sort(uniq.begin(), uniq.end());
        names = std::move(uniq);
        out.lit("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    out.lit("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that "
            "waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
            "\n# Valid recipients: \"self\", \"commentary\", ");
    for (const auto & n : names) {
        out.lit("\"");
        out.in(esc_header(n));
        out.lit("\", ");
    }
    out.lit("\"user\".");
    return out;
}

// case-insensitive (ASCII) search; `needle` is lower case
bool contains_lower(const std::string & hay, std::string_view needle) {
    auto it = std::search(hay.begin(), hay.end(), needle.begin(), needle.end(), [](char a, char b) {
        return (a >= 'A' && a <= 'Z' ? (char) (a + 32) : a) == b;
    });
    return it != hay.end();
}

const char * const kArgsNotDict =
    "This chat template requires tool_call.function.arguments to be a dict (mapping). The jinja sandbox has no JSON parser, "
    "so deserialize the arguments string before calling apply_chat_template.";

std::string g_test_date;

std::string today() {
    if (!g_test_date.empty()) return g_test_date;
    const time_t now = time(nullptr);
    struct tm tmv;
    localtime_r(&now, &tmv);
    char buf[32];
    strftime(buf, sizeof(buf), "%Y-%m-%d", &tmv);
    return buf;
}

}  // namespace

void set_date_for_testing(const std::string & yyyy_mm_dd) { g_test_date = yyyy_mm_dd; }

std::string py_json_dumps(const ojson & v, bool sort_keys, bool compact) {
    std::string out;
    py_json_write(v, sort_keys, compact ? "," : ", ", compact ? ":" : ": ", out);
    return out;
}

// ---------------------------------------------------------------------------------------------
// Template port.  Comments quote the corresponding template lines.
// ---------------------------------------------------------------------------------------------

std::vector<PromptPart> render_chat_parts(const ojson & request, RenderInfo * info) {
    if (!request.is_object()) throw ChatError("request must be a JSON object", false);
    auto var = [&](const char * key) -> Val {
        auto it = request.find(key);
        return it == request.end() ? nullptr : &*it;
    };
    Val messages = var("messages");
    Val tools = var("tools");
    Val reasoning_effort = var("reasoning_effort");
    Val cutoff_date = var("cutoff_date");
    Val current_date = var("current_date");
    Val response_format = var("response_format");

    RenderCtx rc;
    rc.name_only = str_eq(var("deferred_render_mode"), "tool_name_only");
    Out out;

    // {%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
    // {%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
    int strength = 512;
    if (truthy(reasoning_effort)) {
        if (str_eq(reasoning_effort, "low")) strength = 8;
        else if (str_eq(reasoning_effort, "medium")) strength = 32;
        else if (str_eq(reasoning_effort, "high")) strength = 256;
        else if (!str_eq(reasoning_effort, "xhigh"))
            throw ChatError("Unsupported reasoning_effort: " + py_str(reasoning_effort) + ". Expected one of: low, medium, high, xhigh.");
    }

    // `messages` is a list in every request the server lets through; of the other shapes only the ones that
    // are simple under Jinja are handled
    if (messages && !messages->is_array()) {
        if (messages->is_string() && !messages->get_ref<const std::string &>().empty()) unsupported("'messages' given as a string");
        if (!(messages->is_string() || (messages->is_object() && messages->empty()))) fail("'messages' must be an array");
        messages = nullptr;
    }
    const size_t n = messages ? messages->size() : 0;
    auto msg = [&](size_t i) -> Val { return &(*messages)[i]; };

    out.lit("<|begin_of_text|>");   // {{- bos_token -}}

    // {%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
    size_t first = 0;
    Out instructions;
    if (n > 0 && one_of(attr(msg(0), "role"), {"system", "developer"})) {
        instructions = render_content(attr(msg(0), "content"), rc);
        for (auto & p : instructions.parts) {
            if (!p.is_input) continue;
            p.text = replace_all(std::move(p.text), "Reasoning effort", "Reasoning strength");
            p.text = replace_all(std::move(p.text), "Reasoning Effort", "Reasoning Strength");
            p.text = replace_all(std::move(p.text), "reasoning effort", "reasoning strength");
            p.text = replace_all(std::move(p.text), "REASONING EFFORT", "REASONING STRENGTH");
        }
        first = 1;
    }

    // {%- set sys = namespace(parts=[...]) -%} ... {{- '<|start|>system<|message|>' ~ sys.parts | join('\n\n') ~ '<|eot|>' -}}
    out.lit("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs"
            "\n\nKnowledge cutoff: ");
    if (cutoff_date) out.in(py_str(cutoff_date));
    else out.lit("2026-02-28");
    out.lit(".");
    if (!current_date) {
        out.lit("\n\nCurrent date: " + today() + ".");
    } else if (truthy(current_date)) {
        out.lit("\n\nCurrent date: ");
        out.in(py_str(current_date));
        out.lit(".");
    }
    if (!instructions.empty()) {
        out.lit("\n\n");
        out.append(instructions);
    }
    if (truthy(tools)) {
        out.lit("\n\n");
        out.append(render_tool_defs(tools, rc));
    }
    // {%- if response_format is defined and response_format is mapping and response_format.get('type') == 'json_schema' and ... -%}
    if (response_format && response_format->is_object() && str_eq(attr(response_format, "type"), "json_schema")) {
        Val js = attr(response_format, "json_schema");
        Val schema = js && js->is_object() ? attr(js, "schema") : nullptr;
        if (schema && schema->is_object()) {
            out.lit("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
            out.in(esc(tojson(*schema)));
        }
    }
    // {%- if 'reasoning strength:' not in ((ns.instructions if ns.instructions else '') | lower) -%}
    bool has_strength = false;
    for (const auto & p : instructions.parts) has_strength = has_strength || (p.is_input && contains_lower(p.text, "reasoning strength:"));
    if (!has_strength) out.lit("\n\nReasoning strength: " + std::to_string(strength) + ".");
    out.lit("\n\n");
    out.append(render_valid_recipients(tools));
    out.lit("<|eot|>");

    for (size_t i = first; i < n; i++) {
        Val message = msg(i);
        Val role = attr(message, "role");
        if (one_of(role, {"system", "developer"})) {
            out.lit("<|start|>" + role->get<std::string>() + "<|message|>");
            out.append(render_content(attr(message, "content"), rc));
            out.lit("<|eot|>");
        } else if (str_eq(role, "user")) {
            out.lit("<|start|>user<|message|>");
            // {%- if message.get('render_timestamp') and message.get('timestamp') -%}
            if (truthy(dict_get(message, "render_timestamp"))) {
                Val ts = dict_get(message, "timestamp");
                if (is_str(ts) && truthy(ts)) {
                    out.lit("[");
                    out.in(esc_header(ts->get_ref<const std::string &>()));
                    out.lit("] ");
                }
            }
            out.append(render_content(attr(message, "content"), rc));
            out.lit("<|eot|>");
        } else if (str_eq(role, "tool")) {
            Val tname = dict_get(message, "name");
            if (!truthy(tname)) {
                // the name of the call this result answers: the last tool call anywhere with the same id
                Val tcid = dict_get(message, "tool_call_id");
                tname = truthy(tcid) ? tcid : &kEmptyStr;
                for (size_t k = 0; k < n; k++) {
                    Val tcs = dict_get(msg(k), "tool_calls");
                    if (!truthy(tcs)) continue;
                    for_each_item(tcs, [&](const ojson & tc) {
                        if (tcid->is_null()) return;
                        Val id = attr(&tc, "id");
                        if (id && py_eq(*id, *tcid)) tname = attr(attr(&tc, "function"), "name");
                    });
                }
            }
            if (!truthy(tname)) throw ChatError("tool message has no name and no matching tool_call_id");
            const std::string name = py_str(tname);
            out.lit("<|start|>tool ");
            out.in(esc_header(name));
            out.lit("<|message|><tool_output name=\"");
            out.in(esc_attr(name));
            out.lit("\">\n");
            out.append(render_content(attr(message, "content"), rc));
            out.lit("\n</tool_output><|eot|>");
        } else if (str_eq(role, "assistant")) {
            // {%- set end_token = '<|eom|>' if (not loop.last and ns.rest[loop.index0 + 1]['role'] == role) else '<|eot|>' -%}
            const char * end_token = i + 1 < n && str_eq(attr(msg(i + 1), "role"), "assistant") ? "<|eom|>" : "<|eot|>";
            // {%- set reasoning = message.get('reasoning_content') or message.get('reasoning') -%}
            Val reasoning = dict_get(message, "reasoning_content");
            if (!truthy(reasoning)) reasoning = dict_get(message, "reasoning");
            if (truthy(reasoning)) {
                out.lit("<|start|>assistant to=self<|message|>");
                out.in(esc(py_str(reasoning)));
                out.lit("<|eom|>");
            }
            const Out body = render_content(dict_get(message, "content"), rc);
            Val tool_calls = dict_get(message, "tool_calls");
            if (truthy(tool_calls)) {
                if (!body.empty()) {
                    out.lit("<|start|>assistant to=commentary<|message|>");
                    out.append(body);
                    out.lit("<|eom|>");
                }
                size_t k = 0;
                const size_t count = tool_calls->size();
                for_each_item(tool_calls, [&](const ojson & tc) {
                    Val fn = attr(&tc, "function");
                    const std::string name = py_str(attr(fn, "name"));
                    out.lit("<|start|>assistant to=");
                    out.in(esc_header(name));
                    out.lit("<|message|>");
                    // {%- macro render_atem(tc) -%}
                    Val args = attr(fn, "arguments");
                    if (!args || !args->is_object()) throw ChatError(kArgsNotDict);
                    out.lit("<atem:function_calls>\n<atem:invoke name=\"");
                    out.in(esc_attr(name));
                    out.lit("\">\n");
                    for (auto it = args->begin(); it != args->end(); ++it) {
                        const ojson & v = it.value();
                        out.lit("<atem:parameter name=\"");
                        out.in(esc_attr(it.key()));
                        out.lit("\">");
                        // strings and numbers verbatim, lists and objects as JSON
                        if (v.is_boolean()) out.in(v.get<bool>() ? "true" : "false");
                        else if (v.is_null()) out.in("null");
                        else if (v.is_structured()) out.in(esc(tojson(v)));
                        else out.in(esc(py_str(&v)));
                        out.lit("</atem:parameter>\n");
                    }
                    out.lit("</atem:invoke>\n</atem:function_calls>");
                    out.lit(++k == count ? end_token : "<|eom|>");
                });
            } else if (!body.empty() || !truthy(reasoning)) {
                // {%- set recipient = message.get('recipient') or 'user' -%}
                Val recipient = dict_get(message, "recipient");
                bool end_turn = false;
                out.lit("<|start|>assistant to=");
                if (!truthy(recipient) || str_eq(recipient, "user")) {
                    out.lit("user");
                    end_turn = true;
                } else {
                    if (!one_of(recipient, {"self", "commentary"})) end_turn = truthy(dict_get(message, "end_turn"));
                    out.in(esc_header(py_str(recipient)));
                }
                out.lit("<|message|>");
                out.append(body);
                out.lit(end_turn ? "<|eot|>" : "<|eom|>");
            }
        }
        // any other role renders nothing
    }

    if (truthy(var("add_generation_prompt"))) out.lit("<|start|>assistant");
    if (info) info->has_video = rc.has_video;
    return std::move(out.parts);
}

std::string render_chat(const ojson & request) {
    std::string s;
    for (const auto & p : render_chat_parts(request)) s += p.text;
    return s;
}

bool canonicalize_chat_request(ojson & request) {
    if (!request.is_object()) throw ChatError("request body must be a JSON object", false);

    auto msgs = request.find("messages");
    if (msgs != request.end() && msgs->is_array()) {
        for (auto & m : *msgs) {
            if (!m.is_object()) continue;
            auto tcs = m.find("tool_calls");
            if (tcs == m.end() || !tcs->is_array()) continue;
            for (auto & tc : *tcs) {
                if (!tc.is_object()) continue;
                auto f = tc.find("function");
                if (f == tc.end() || !f->is_object()) continue;
                auto args = f->find("arguments");
                if (args == f->end() || !args->is_string()) continue;
                const std::string & text = args->get_ref<const std::string &>();
                if (text.find_first_not_of(" \t\r\n") == std::string::npos) {
                    *args = ojson::object();
                    continue;
                }
                ojson parsed = ojson::parse(text, nullptr, /*allow_exceptions=*/false);
                if (parsed.is_discarded()) {
                    auto nm = f->find("name");
                    std::string name = nm != f->end() && nm->is_string() ? nm->get<std::string>() : std::string();
                    throw ChatError("tool call arguments for '" + name + "' are not valid JSON", false);
                }
                if (!parsed.is_object()) throw ChatError("tool call arguments must be an object", false);
                *args = std::move(parsed);
            }
        }
    }

    // template variables may also arrive in chat_template_kwargs (llama.cpp / vLLM convention)
    auto kw = request.find("chat_template_kwargs");
    if (kw != request.end() && kw->is_object()) {
        const ojson kwargs = *kw;   // a copy: inserting into `request` invalidates iterators into it
        for (const char * key : {"enable_thinking", "reasoning_effort", "current_date", "cutoff_date", "deferred_render_mode"}) {
            auto v = kwargs.find(key);
            if (v != kwargs.end() && !request.contains(key)) request[key] = *v;
        }
    }

    // null means "not given"
    for (const char * key : {"enable_thinking", "add_generation_prompt"}) {
        auto v = request.find(key);
        if (v == request.end()) continue;
        if (v->is_null()) request.erase(key);
        else if (!v->is_boolean()) throw ChatError(std::string("'") + key + "' must be a boolean", false);
    }
    if (!request.contains("add_generation_prompt")) request["add_generation_prompt"] = true;
    for (const char * key : {"current_date", "cutoff_date", "deferred_render_mode"}) {
        auto v = request.find(key);
        if (v == request.end()) continue;
        if (v->is_null()) request.erase(key);
        else if (!v->is_string()) throw ChatError(std::string("'") + key + "' must be a string", false);
    }

    // Anthropic-style switch
    if (!request.contains("enable_thinking")) {
        auto th = request.find("thinking");
        if (th != request.end() && th->is_object()) {
            auto type = th->find("type");
            if (type != th->end() && type->is_string()) {
                const std::string t = type->get<std::string>();
                if (t == "disabled") request["enable_thinking"] = false;
                else if (t == "enabled") request["enable_thinking"] = true;
            }
        }
    }

    auto eff = request.find("reasoning_effort");
    if (eff != request.end()) {
        if (eff->is_null()) {
            request.erase("reasoning_effort");
        } else if (!eff->is_string()) {
            throw ChatError("'reasoning_effort' must be a string", false);
        } else {
            const std::string e = eff->get<std::string>();
            if (e == "none") {
                request.erase("reasoning_effort");
                if (!request.contains("enable_thinking")) request["enable_thinking"] = false;
            } else if (e == "minimal") {
                *eff = "low";
            } else if (e == "max") {
                *eff = "xhigh";
            }
        }
    }
    // no off switch in this template: the lowest reasoning strength is the closest thing
    auto et = request.find("enable_thinking");
    if (et != request.end() && !et->get<bool>()) request["reasoning_effort"] = "low";

    auto tc = request.find("tool_choice");
    if (tc != request.end() && tc->is_string() && tc->get_ref<const std::string &>() == "none") request.erase("tools");

    auto tools = request.find("tools");
    if (tools == request.end()) return false;
    if (tools->is_null()) return false;
    if (!tools->is_array()) throw ChatError("'tools' must be an array", false);
    return !tools->empty();
}

namespace {

// Whether a JSON schema admits a string value, the way the reference decides it (its may_be_string): by
// type, const, enum, anyOf/oneOf, allOf and $ref into the same document.  `root` is the tool's parameter schema.
bool may_be_string(const ojson & s, const ojson & root, int depth) {
    if (depth > 32 || !s.is_object()) return false;
    if (auto ref = s.find("$ref"); ref != s.end()) {
        if (!ref->is_string()) return false;
        const std::string & r = ref->get_ref<const std::string &>();
        if (r.compare(0, 2, "#/") != 0) return false;
        const ojson * target = &root;
        for (size_t pos = 2; pos <= r.size();) {
            size_t end = r.find('/', pos);
            if (end == std::string::npos) end = r.size();
            const std::string sel = r.substr(pos, end - pos);
            if (!target->is_object() || !target->contains(sel)) return false;
            target = &(*target)[sel];
            pos = end + 1;
        }
        return may_be_string(*target, root, depth + 1);
    }
    auto any_of = [&](const ojson & alts) {
        if (!alts.is_array()) return false;
        for (const auto & a : alts) {
            if (may_be_string(a, root, depth + 1)) return true;
        }
        return false;
    };
    auto all_of = [&](const ojson & alts) {   // every constrained child must admit a string
        if (!alts.is_array()) return false;
        bool any = false;
        for (const auto & a : alts) {
            if (a.is_boolean() || (a.is_object() && a.empty())) continue;
            if (!may_be_string(a, root, depth + 1)) return false;
            any = true;
        }
        return any;
    };
    const bool has_props = s.contains("properties");
    if (!has_props && s.contains("oneOf")) return any_of(s["oneOf"]);
    if (!has_props && s.contains("anyOf")) return any_of(s["anyOf"]);
    auto type = s.find("type");
    if (type != s.end() && type->is_array()) {   // {"type": ["a", "b"], ...} is an anyOf over the types
        for (const auto & t : *type) {
            ojson alt = s;
            alt["type"] = t;
            if (may_be_string(alt, root, depth + 1)) return true;
        }
        return false;
    }
    if (auto c = s.find("const"); c != s.end()) return c->is_string();
    if (auto e = s.find("enum"); e != s.end()) {
        if (!e->is_array()) return false;
        return std::any_of(e->begin(), e->end(), [](const ojson & v) { return v.is_string(); });
    }
    const std::string type_name = type != s.end() && type->is_string() ? type->get<std::string>() : std::string();
    if (type_name == "string") return s.contains("allOf") ? all_of(s["allOf"]) : true;
    if (!type_name.empty()) return false;
    if (has_props || (s.contains("additionalProperties") && s["additionalProperties"] != true)) return false;
    if (s.contains("allOf")) return all_of(s["allOf"]);
    if (s.contains("items") || s.contains("prefixItems")) return false;
    if (s.contains("pattern") || s.contains("minLength") || s.contains("maxLength")) return true;
    if (auto f = s.find("format"); f != s.end() && f->is_string()) {
        const std::string & fmt = f->get_ref<const std::string &>();
        return fmt == "date" || fmt == "time" || fmt == "date-time" || fmt.compare(0, 4, "uuid") == 0;
    }
    return false;
}

void add_param_kinds(ToolParamKinds & kinds, const std::string & name, const ojson & fn) {
    auto & params = kinds[name];
    auto ps = fn.find("parameters");
    if (ps == fn.end() || !ps->is_object()) return;
    auto props = ps->find("properties");
    if (props == ps->end() || !props->is_object()) return;
    for (auto it = props->begin(); it != props->end(); ++it)
        params[it.key()] = may_be_string(it.value(), *ps, 0) ? ParamKind::String : ParamKind::NonString;
}

}  // namespace

ToolParamKinds tool_param_kinds(const ojson & request) {
    ToolParamKinds kinds;
    auto tools = request.find("tools");
    if (tools == request.end() || !tools->is_array()) return kinds;
    auto function_of = [](const ojson & t) -> const ojson & {
        auto f = t.find("function");
        return f != t.end() && f->is_object() ? *f : t;
    };
    auto name_of = [](const ojson & o) {
        auto n = o.find("name");
        return n != o.end() && n->is_string() ? n->get<std::string>() : std::string();
    };
    for (const auto & tool : *tools) {
        if (!tool.is_object()) continue;
        auto type = tool.find("type");
        if (type != tool.end() && type->is_string() && type->get_ref<const std::string &>() == "namespace") {
            auto members = tool.find("tools");
            if (members == tool.end() || !members->is_array()) continue;
            for (const auto & m : *members) {
                if (!m.is_object()) continue;
                const ojson & fn = function_of(m);
                add_param_kinds(kinds, name_of(tool) + "." + name_of(fn), fn);
            }
        } else {
            const ojson & fn = function_of(tool);
            add_param_kinds(kinds, name_of(fn), fn);
        }
    }
    return kinds;
}

// ---------------------------------------------------------------------------------------------
// Output parser
// ---------------------------------------------------------------------------------------------

size_t utf8_complete_len(std::string_view s) {
    size_t n = s.size();
    // look at up to the last 3 bytes for the lead byte of an unfinished sequence
    for (size_t back = 1; back <= 3 && back <= n; back++) {
        unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) continue;   // continuation byte, keep looking for the lead
        size_t need = (c & 0x80) == 0 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        return need > back ? n - back : n;
    }
    return n;
}

namespace {

std::string random_call_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static const char alphabet[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string id = "call_";
    for (int i = 0; i < 24; i++) id += alphabet[rng() % 62];
    return id;
}

inline bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

std::string_view strip_ws(std::string_view s) {
    while (!s.empty() && is_ws(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_ws(s.back())) s.remove_suffix(1);
    return s;
}

struct ParsedCall {
    std::string name;
    ojson args;
};

ojson arg_value(std::string_view raw, ParamKind kind) {
    if (kind == ParamKind::String) return std::string(raw);
    const std::string_view t = strip_ws(raw);
    ojson parsed = ojson::parse(t.begin(), t.end(), nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded()) return std::string(raw);
    if (parsed.is_string() && kind != ParamKind::NonString) return std::string(raw);   // a string is written verbatim: keep the quotes
    return parsed;
}

// undoes the template's esc_attr() on names
std::string unescape_attr(std::string_view s) {
    std::string out(s);
    out = replace_all(std::move(out), "&quot;", "\"");
    out = replace_all(std::move(out), "&#39;", "'");
    out = replace_all(std::move(out), "&lt;", "<");
    out = replace_all(std::move(out), "&gt;", ">");
    return replace_all(std::move(out), "&amp;", "&");
}

// At `pos`, just after "<atem:invoke" or "<atem:parameter": reads ` name="..."> `.  Returns the offset after
// the '>' or npos.
size_t read_name_attr(std::string_view buf, size_t pos, std::string & name) {
    static const std::string_view ATTR = "name=\"";
    const size_t gt = buf.find('>', pos);
    const size_t a = buf.find(ATTR, pos);
    if (a == std::string_view::npos || gt == std::string_view::npos) return std::string_view::npos;
    if (!strip_ws(buf.substr(pos, a - pos)).empty()) return std::string_view::npos;
    const size_t close = buf.find("\">", a + ATTR.size());
    if (close == std::string_view::npos) return std::string_view::npos;
    name = unescape_attr(buf.substr(a + ATTR.size(), close - a - ATTR.size()));
    return close + 2;
}

// Parses the body of a tool-call message.  `terminated` is false when the output ended inside the message; then
// only calls closed by </atem:invoke> are accepted.  `recipient` names the tool when the markup does not.
bool parse_tool_body(std::string_view buf, bool terminated, const std::string & recipient, const ToolParamKinds & kinds,
                     std::vector<ParsedCall> & calls) {
    static const std::string_view I_OPEN = "<atem:invoke", I_CLOSE = "</atem:invoke>", P_OPEN = "<atem:parameter", P_CLOSE = "</atem:parameter>";
    size_t pos = 0;
    while (true) {
        const size_t inv = buf.find(I_OPEN, pos);
        if (inv == std::string_view::npos) break;
        std::string name;
        const size_t start = read_name_attr(buf, inv + I_OPEN.size(), name);
        if (start == std::string_view::npos) return false;
        if (name.empty()) name = recipient;
        if (name.empty()) return false;
        const size_t iend = buf.find(I_CLOSE, start);
        if (iend == std::string_view::npos && !terminated) return false;
        const std::string_view body = buf.substr(start, iend == std::string_view::npos ? std::string_view::npos : iend - start);
        pos = iend == std::string_view::npos ? buf.size() : iend + I_CLOSE.size();

        const std::map<std::string, ParamKind> * pk = nullptr;
        auto kit = kinds.find(name);
        if (kit != kinds.end()) pk = &kit->second;

        ojson args = ojson::object();
        size_t p = 0;
        while (true) {
            const size_t ps = body.find(P_OPEN, p);
            if (ps == std::string_view::npos) break;
            std::string key;
            const size_t vstart = read_name_attr(body, ps + P_OPEN.size(), key);
            if (vstart == std::string_view::npos) return false;
            size_t vend = body.find(P_CLOSE, vstart);
            if (vend != std::string_view::npos) {
                p = vend + P_CLOSE.size();
            } else {   // unclosed value: runs to the next parameter or the end of the call
                vend = body.find(P_OPEN, vstart);
                if (vend == std::string_view::npos) vend = body.size();
                p = vend;
            }
            ParamKind kind = ParamKind::Unknown;
            if (pk) {
                auto it = pk->find(key);
                if (it != pk->end()) kind = it->second;
            }
            args[key] = arg_value(body.substr(vstart, vend - vstart), kind);
        }
        calls.push_back({std::move(name), std::move(args)});
    }
    return !calls.empty();
}

constexpr size_t kMaxHeader = 512;   // a recipient header is a few tokens; anything longer is not one

}  // namespace

ChatOutputParser::ChatOutputParser(const Tokenizer & tok, bool parse_tool_calls, ToolParamKinds kinds)
    : tok_(tok), parse_tools_(parse_tool_calls), kinds_(std::move(kinds)) {
    id_start_ = tok.token_id("<|start|>");
    id_message_ = tok.token_id("<|message|>");
    id_eom_ = tok.token_id("<|eom|>");
    id_eot_ = tok.token_id("<|eot|>");
    id_bos_ = tok.token_id("<|begin_of_text|>");
    id_eos_ = tok.eos_id();
}

void ChatOutputParser::emit(State channel, std::string_view bytes, ChatDelta & out) {
    Channel & c = channel == State::Reasoning ? think_ : content_;
    std::string & dst = channel == State::Reasoning ? out.reasoning : out.content;
    c.hold.append(bytes);
    const size_t n = utf8_complete_len(c.hold);
    if (n == 0) return;
    if (c.separator && c.any) dst += "\n\n";
    c.separator = false;
    c.any = true;
    dst.append(c.hold, 0, n);
    c.hold.erase(0, n);
}

// The header is complete (<|message|> arrived).  Returns false if it is not an assistant message.
bool ChatOutputParser::open_message() {
    std::string_view h = strip_ws(header_);
    if (header_has_role_) {
        static const std::string_view ROLE = "assistant";
        if (h.substr(0, ROLE.size()) != ROLE || (h.size() > ROLE.size() && !is_ws(h[ROLE.size()]))) return false;
        h = strip_ws(h.substr(ROLE.size()));
    }
    recipient_.clear();
    const size_t to = h.find("to=");
    if (to != std::string_view::npos) {
        h = h.substr(to + 3);
        size_t end = 0;
        while (end < h.size() && !is_ws(h[end])) end++;
        recipient_ = std::string(h.substr(0, end));
    }
    header_.clear();
    if (recipient_ == "self") {
        state_ = State::Reasoning;
    } else if (recipient_.empty() || recipient_ == "user" || recipient_ == "commentary" || !parse_tools_) {
        state_ = State::Content;
    } else {
        state_ = State::Tool;
        tool_buf_.clear();
        return true;
    }
    (state_ == State::Reasoning ? think_ : content_).separator = true;
    return true;
}

void ChatOutputParser::close_message(ChatDelta & out, bool terminated) {
    if (state_ == State::Tool) {
        std::vector<ParsedCall> calls;
        if (parse_tool_body(tool_buf_, terminated, recipient_, kinds_, calls)) {
            for (auto & call : calls) {
                ToolCallDelta tc;
                tc.index = n_tool_calls_++;
                tc.id = random_call_id();
                tc.name = std::move(call.name);
                tc.arguments = call.args.dump(-1, ' ', false, ojson::error_handler_t::replace);
                out.tool_calls.push_back(std::move(tc));
            }
        } else if (!tool_buf_.empty()) {
            // malformed or truncated call: surface it as text rather than lose it
            content_.separator = true;
            emit(State::Content, tool_buf_, out);
        }
        tool_buf_.clear();
    } else if (terminated && state_ == State::Header && !header_has_role_ && !header_.empty() && header_.find("to=") == std::string::npos) {
        // the turn ended before any <|message|> and this does not look like a header: plain text after all
        emit(State::Content, header_, out);
    }
    // an unfinished code point cannot be completed by the next message
    for (Channel * c : {&think_, &content_}) {
        if (c->hold.empty()) continue;
        (c == &think_ ? out.reasoning : out.content) += "\xEF\xBF\xBD";
        c->hold.clear();
    }
    header_.clear();
    state_ = State::Between;
}

bool ChatOutputParser::feed(int32_t id, ChatDelta & out) {
    if (id == id_eot_ || id == id_eos_ || id == id_bos_) {
        close_message(out, true);
        return false;
    }
    if (id == id_start_) {
        close_message(out, true);
        state_ = State::Header;
        header_has_role_ = true;
        return true;
    }
    if (id == id_eom_) {
        close_message(out, true);
        return true;
    }
    if (id == id_message_) {
        if (state_ == State::Header && !open_message()) {
            state_ = State::Between;
            header_.clear();
            return false;
        }
        return true;   // elsewhere: stray, dropped
    }
    if (tok_.is_control(id)) return true;   // stray control token: drop

    const std::string & piece = tok_.piece(id);
    switch (state_) {
        case State::Header:
            header_ += piece;
            if (header_.size() > kMaxHeader) {   // no header after all: treat it as the text of an answer
                state_ = State::Content;
                content_.separator = true;
                emit(State::Content, header_, out);
                header_.clear();
            }
            break;
        case State::Between:   // text straight after <|eom|>, without a header: more of the answer
            state_ = State::Content;
            content_.separator = true;
            emit(State::Content, piece, out);
            break;
        case State::Tool:
            tool_buf_ += piece;
            break;
        default:
            emit(state_, piece, out);
    }
    return true;
}

void ChatOutputParser::finish(ChatDelta & out) {
    if (state_ != State::Between) close_message(out, false);
}

}  // namespace mg
