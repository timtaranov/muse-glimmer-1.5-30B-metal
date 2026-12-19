// Chat formatting for Muse-Glimmer 1.5: a hand-written port of the model's Jinja chat template (prompt
// rendering) and a streaming parser for the model's output (a sequence of messages, each addressed to
// a recipient: reasoning, text for the user, tool calls).
#pragma once
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json_fwd.hpp>

namespace mg {

class Tokenizer;

// Insertion-ordered JSON: the template serializes tools and tool-call arguments in the caller's key order.
using ojson = nlohmann::ordered_json;

// Any failure to render the request.  `raised` is true when the template itself would have called
// raise_exception(message); false for errors Jinja/Python would raise implicitly (bad types, ...)
// and for the few shapes this port deliberately does not support (message starts with
// "unsupported: "; Jinja would print a Python repr of a list or dict there).  All map to HTTP 400.
struct ChatError : std::runtime_error {
    bool raised;
    explicit ChatError(const std::string & msg, bool raised_ = true) : std::runtime_error(msg), raised(raised_) {}
};

// One span of the rendered prompt.  `is_input` marks text that came from the request (message
// content, names, tool JSON, dates) as opposed to template literals.  The spans are tokenized as one
// text (Tokenizer::encode_spans), but special tokens are only recognised inside template literals, so
// request text cannot forge <|start|> / <|eot|> even where the template's own escaping of "<|" does
// not reach (text split over several content parts, the date variables).
struct PromptPart {
    std::string text;
    bool is_input = false;
    // an image placeholder: `text` is the template's "<|patch|>" and `image` the content part of the request
    // it stands for (valid while the request is)
    const ojson * image = nullptr;
};

struct RenderInfo {
    bool has_video = false;       // a video placeholder was rendered (video input is not supported)
};

// Renders the request exactly like the GGUF's tokenizer.chat_template under Hugging Face
// transformers, with bos_token = "<|begin_of_text|>".  `request` is an object; the template
// variables are its keys `messages`, `tools`, `add_generation_prompt`, `reasoning_effort`,
// `response_format`, `current_date`, `cutoff_date` and `deferred_render_mode`; missing keys are
// "undefined" in the template (current_date then is today's local date, like strftime_now).
// Tool-call arguments must already be objects (see canonicalize_chat_request).  Throws ChatError.
std::vector<PromptPart> render_chat_parts(const ojson & request, RenderInfo * info = nullptr);
std::string render_chat(const ojson & request);

// Tests: the date used when the request has no `current_date` ("" = the real one).
void set_date_for_testing(const std::string & yyyy_mm_dd);

// Request preprocessing applied before rendering (OpenAI wire format -> template variables):
//  - assistant tool_calls[].function.arguments given as a JSON string are parsed into objects
//    (invalid JSON -> ChatError);
//  - reasoning_effort / enable_thinking / current_date / cutoff_date / deferred_render_mode are taken
//    from chat_template_kwargs when not given at the top level; `thinking: {"type": "enabled"|"disabled"}`
//    sets enable_thinking when that is not given;
//  - reasoning_effort: "minimal" -> "low", "max" -> "xhigh", null -> template default (xhigh); other
//    values are left to the template ("low", "medium", "high", "xhigh"; anything else is rejected by it);
//  - the template has no way to switch reasoning off, so "off" (enable_thinking false, or
//    reasoning_effort "none" without enable_thinking true) becomes the lowest strength,
//    reasoning_effort "low", whatever effort was asked for;
//  - add_generation_prompt defaults to true;
//  - `tools` is dropped when tool_choice is "none".
// Returns true if tools will be rendered (i.e. tool calls should be parsed from the output).
bool canonicalize_chat_request(ojson & request);

// Python-compatible helpers (exposed for tests).
std::string py_float_repr(double v);                                        // repr(float)
std::string py_json_dumps(const ojson & v, bool sort_keys, bool compact);   // json.dumps(ensure_ascii=False)

// Length of the longest prefix of `s` that does not end inside a UTF-8 sequence.
size_t utf8_complete_len(std::string_view s);

// How a tool parameter's value text is turned back into JSON.  The template writes string values
// verbatim and everything else as JSON, so the declared schema decides, by the reference's rule:
// a parameter whose schema admits a string is taken verbatim, any other one is parsed as JSON.
enum class ParamKind : uint8_t {
    Unknown,     // not declared: JSON if it parses to a non-string, else the text itself
    String,      // the schema admits a string: always the text itself
    NonString,   // the schema admits no string (or anything): JSON if it parses, else the text itself
};
using ToolParamKinds = std::map<std::string, std::map<std::string, ParamKind>>;   // tool name -> parameter -> kind
ToolParamKinds tool_param_kinds(const ojson & request);

struct ToolCallDelta {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments;   // JSON text of the arguments object
};

struct ChatDelta {
    std::string reasoning;
    std::string content;
    std::vector<ToolCallDelta> tool_calls;
    bool empty() const { return reasoning.empty() && content.empty() && tool_calls.empty(); }
    void clear() { reasoning.clear(); content.clear(); tool_calls.clear(); }
};

// Incremental parser for the model's output.  The generation prompt ends with "<|start|>assistant";
// the model continues with one or more messages
//
//   [<|start|>assistant] to=RECIPIENT <|message|> BODY (<|eom|> | <|eot|>)
//
// <|eom|> ends a message and the model goes on with the next one, <|eot|> ends the turn.  By recipient:
//   self         reasoning (reasoning_content)
//   user, none   the answer (content)
//   commentary   text for the user sent before or between tool calls: content as well (the template
//                renders the content of an assistant message with tool calls back as to=commentary)
//   other        a tool call when the request has tools: BODY is
//                  <atem:function_calls> <atem:invoke name="NAME">
//                  (<atem:parameter name="KEY">VALUE</atem:parameter>)* </atem:invoke> </atem:function_calls>
//                (plain text, not special tokens); without tools it is content.
// Bodies are passed on verbatim, as the template renders them back; several messages on one channel are
// joined by a blank line.  Deltas never end inside a UTF-8 code point.  A tool call is emitted as one
// delta when its message is complete; a malformed or truncated one is surfaced as content.
class ChatOutputParser {
public:
    ChatOutputParser(const Tokenizer & tok, bool parse_tool_calls, ToolParamKinds kinds = {});

    // Feed one generated token; appends to `out`.  Returns false when generation must stop (<|eot|>,
    // <|end_of_text|>, or the model started a message of another role); that token produces no output.
    bool feed(int32_t id, ChatDelta & out);

    // Flush whatever is buffered (held-back text, incomplete tool call).  Call once at the end.
    void finish(ChatDelta & out);

    int n_tool_calls() const { return n_tool_calls_; }

private:
    enum class State { Header, Reasoning, Content, Tool, Between };
    struct Channel {
        std::string hold;           // held back: an incomplete UTF-8 sequence
        bool any = false;           // something has been emitted on this channel
        bool separator = false;     // a new message began: a blank line goes before its first byte
    };

    bool open_message();
    void emit(State channel, std::string_view bytes, ChatDelta & out);
    void close_message(ChatDelta & out, bool terminated);

    const Tokenizer & tok_;
    bool parse_tools_;
    ToolParamKinds kinds_;
    int32_t id_start_, id_message_, id_eom_, id_eot_, id_eos_, id_bos_;
    State state_ = State::Header;
    bool header_has_role_ = false;   // the header began at <|start|>, so it starts with the role
    std::string header_;
    std::string recipient_;
    Channel think_, content_;
    std::string tool_buf_;
    int n_tool_calls_ = 0;
};

}  // namespace mg
