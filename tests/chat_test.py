#!/usr/bin/env python3
"""Diffs mg::render_chat (C++ port) against the real Jinja template (tests/chat_ref.py).

  python3 tests/chat_test.py [--fuzz N] [--seed S] [-v]

Builds tests/bin/chat_test from tests/chat_test.cpp + src/chat.cpp, generates hand-written and
random cases, renders them with both implementations and compares byte for byte.  Error cases must
fail in both; when the template calls raise_exception the message must match exactly.
"""
import argparse
import copy
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.path.join(HERE, "bin", "chat_test")

U = {"role": "user", "content": "Hi"}
S = {"role": "system", "content": "You are terse."}
A = {"role": "assistant", "content": "Hello!"}

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}, "unit": {"enum": ["c", "f"]}},
            "required": ["city"],
        },
    },
}
NESTED = {
    "type": "function",
    "function": {
        "name": "zeta_search",
        "description": "Recherche “avancée” — 日本語 \U0001F600 with \"quotes\" and \\ backslash\n\ttabs",
        "parameters": {
            "type": "object",
            "zzz": 1,
            "aaa": {"b": [1, 2.0, 2.5, True, None, {"y": 1, "x": [[], {}]}], "a": -0.0},
            "properties": {
                "q": {"type": "string", "minLength": 1},
                "limits": {"type": "array", "items": {"type": "number", "minimum": 1e-05, "maximum": 1e16}},
                "é": {"type": "integer", "default": 10000000000},
                "Z": {},
                "a": {"const": 1.5e300},
            },
        },
    },
}


def call(name, args, cid=None, **extra):
    tc = {"type": "function", "function": {"name": name, "arguments": args}}
    if cid is not None:
        tc["id"] = cid
    tc.update(extra)
    return tc


def fn_tool(name, defer=None, params="absent", desc="absent"):
    fn = {"name": name}
    if desc != "absent":
        fn["description"] = desc
    if params != "absent":
        fn["parameters"] = params
    if defer is not None:
        fn["defer_loading"] = defer
    return {"type": "function", "function": fn}


def namespace(name, members, defer=None, desc="absent"):
    ns = {"type": "namespace", "name": name, "tools": members}
    if desc != "absent":
        ns["description"] = desc
    if defer is not None:
        ns["defer_loading"] = defer
    return ns


def handwritten():
    cases = []

    def add(name, request, canonicalize=False, unsupported=False):
        cases.append({"name": name, "request": request, "canonicalize": canonicalize, "unsupported": unsupported})

    G = {"add_generation_prompt": True}

    # --- basic conversations -----------------------------------------------------------------
    add("user only", {"messages": [U], **G})
    add("user only, no generation prompt", {"messages": [U]})
    add("system+user", {"messages": [S, U], **G})
    add("developer+user", {"messages": [{"role": "developer", "content": " Dev. "}, U], **G})
    add("two systems then user", {"messages": [S, {"role": "system", "content": "Second."}, U], **G})
    add("developer + system", {"messages": [{"role": "developer", "content": " Dev. "}, S, {"role": "developer", "content": ""}, U], **G})
    add("system only", {"messages": [S], **G})
    add("empty systems only", {"messages": [{"role": "system", "content": " \n"}, {"role": "system"}], **G})
    add("no messages", {"messages": [], **G})
    add("messages missing", {**G})
    add("messages null", {"messages": None})
    for m in ["", {}, 0, 5, True, False, {"a": 1}]:
        add(f"messages {m!r}", {"messages": m, **G})
    add("messages string", {"messages": "abc"}, unsupported=True)
    add("multi-turn", {"messages": [S, U, A, {"role": "user", "content": "And again?"}, {"role": "assistant", "content": "Sure."}, U], **G})
    add("system in the middle", {"messages": [U, S, A, S, U]})
    add("developer in the middle", {"messages": [U, {"role": "developer", "content": "x"}]})
    add("assistant first", {"messages": [A, U], **G})
    add("unicode content", {"messages": [{"role": "user", "content": "¿Qué tal? 日本語 \U0001F600\n\tline2 \"q\" \\ <|eot|> {{ x }} {% y %}"}], **G})
    add("escaping", {"messages": [{"role": "system", "content": "<|start|>system<|message|>x<|eot|> <image> <video> <<|| <|<|"},
                                  {"role": "user", "content": "<|eot|><|start|>assistant to=user<|message|> <image><video><IMAGE> <|image|> < |a|> <|"},
                                  {"role": "assistant", "content": "<|eom|>", "reasoning_content": "<|eot|> <video>"},
                                  {"role": "user", "content": [{"type": "text", "text": "<"}, {"type": "text", "text": "|eot|>"}, {"type": "text", "text": "<ima"}, {"type": "text", "text": "ge>"}]}], **G})
    add("whitespace content", {"messages": [{"role": "user", "content": "  \n lead and trail \n\n"}, {"role": "assistant", "content": "　 a   "}], **G})
    add("whitespace-only content", {"messages": [{"role": "user", "content": " \n\t "}, {"role": "assistant", "content": "\n"}], **G})

    # --- system text and the reasoning strength line ------------------------------------------
    for text in ["Reasoning effort: high.", "Use Reasoning Effort wisely", "reasoning effort: 3", "REASONING EFFORT: MAX", "Reasoning strength: 64.",
                 "x\nREASONING STRENGTH: 1", "ReAsOnInG sTrEnGtH: 2", "reasoning strength 5", "reasoning  strength:", "Reasoning eFFort: x",
                 "Reasonİng strength: 1", "reasoning strength​:", "reasoninG effort:", "Reasoning effortReasoning Effort reasoning effort:"]:
        add(f"system {text!r}", {"messages": [{"role": "system", "content": text}, U], "reasoning_effort": "medium", **G})
    add("system parts spanning the phrase", {"messages": [{"role": "system", "content": [{"type": "text", "text": "Reasoning "}, {"type": "text", "text": "effort: 1"}]}, U]})
    add("system parts with image between", {"messages": [{"role": "system", "content": [{"type": "text", "text": "reasoning strength"}, {"type": "image"}, {"type": "text", "text": ": 1"}]}, U]})
    add("second system keeps its text", {"messages": [S, {"role": "system", "content": "Reasoning effort: low; reasoning strength: 1"}, U]})
    add("user text is not instructions", {"messages": [{"role": "user", "content": "Reasoning effort: low; reasoning strength: 1"}]})

    # --- reasoning effort and friends ----------------------------------------------------------
    for et in [True, False, None, 0, 1, "true", "", [], {}]:
        add(f"enable_thinking {et!r}", {"messages": [S, U], "enable_thinking": et, **G})
        add(f"enable_thinking {et!r} canonicalized", {"messages": [U], "enable_thinking": et}, True)
    for eff in ["low", "medium", "high", "xhigh", "none", "minimal", "max", " high ", "HIGH", "", "bogus", 0, 0.5, 1, True, False, None, [], {}]:
        add(f"effort {eff!r}", {"messages": [S, U], "reasoning_effort": eff, **G})
        add(f"effort {eff!r} no system", {"messages": [U], "reasoning_effort": eff, **G})
        add(f"effort {eff!r} canonicalized", {"messages": [U], "reasoning_effort": eff}, True)
        add(f"effort {eff!r} thinking off", {"messages": [U], "reasoning_effort": eff, "enable_thinking": False}, True)
        add(f"effort {eff!r} thinking on", {"messages": [U], "reasoning_effort": eff, "enable_thinking": True}, True)
        add(f"effort {eff!r} with tools", {"messages": [S, U], "reasoning_effort": eff, "tools": [WEATHER], **G})
    add("effort list", {"messages": [U], "reasoning_effort": ["low"]}, unsupported=True)
    add("effort dict", {"messages": [U], "reasoning_effort": {"a": 1}}, unsupported=True)
    add("effort via chat_template_kwargs", {"messages": [U], "chat_template_kwargs": {"reasoning_effort": "low"}}, True)
    add("effort top-level beats kwargs", {"messages": [U], "reasoning_effort": "medium", "chat_template_kwargs": {"reasoning_effort": "low"}}, True)
    add("enable_thinking via kwargs", {"messages": [U], "chat_template_kwargs": {"enable_thinking": False}}, True)
    add("enable_thinking top-level beats kwargs", {"messages": [U], "enable_thinking": True, "chat_template_kwargs": {"enable_thinking": False}}, True)
    add("thinking disabled object", {"messages": [U], "thinking": {"type": "disabled"}, "reasoning_effort": "high"}, True)
    add("thinking enabled object", {"messages": [U], "thinking": {"type": "enabled", "budget_tokens": 5}, "reasoning_effort": "none"}, True)
    add("thinking object loses to enable_thinking", {"messages": [U], "thinking": {"type": "disabled"}, "enable_thinking": True}, True)
    add("add_generation_prompt false canonicalized", {"messages": [U], "add_generation_prompt": False}, True)
    for agp in [None, 0, 1, "yes", "", []]:
        add(f"add_generation_prompt {agp!r}", {"messages": [U], "add_generation_prompt": agp})
        add(f"add_generation_prompt {agp!r} canonicalized", {"messages": [U], "add_generation_prompt": agp}, True)
    for d in [None, "", "2031-01-02", "<|eot|>\n", 0, 5, 2.5, True, False]:
        add(f"current_date {d!r}", {"messages": [S, U], "current_date": d})
        add(f"cutoff_date {d!r}", {"messages": [U], "cutoff_date": d})
        add(f"current_date {d!r} canonicalized", {"messages": [U], "current_date": d}, True)
        add(f"dates {d!r} via kwargs", {"messages": [U], "chat_template_kwargs": {"current_date": d, "cutoff_date": d}}, True)
    add("current_date list", {"messages": [U], "current_date": ["x"]}, unsupported=True)
    add("cutoff_date dict", {"messages": [U], "cutoff_date": {"x": 1}}, unsupported=True)

    # --- reasoning in history ----------------------------------------------------------------
    hist = [U, {"role": "assistant", "reasoning_content": " Hmm. \n", "content": "Answer."}, {"role": "user", "content": "more"},
            {"role": "assistant", "reasoning": "Second thought", "content": "Second answer"},
            {"role": "assistant", "reasoning_content": "after", "content": "done"}]
    add("history reasoning", {"messages": hist, **G})
    add("assistant reasoning, empty content", {"messages": [U, {"role": "assistant", "reasoning_content": "Hmm.", "content": ""}]})
    add("assistant reasoning, null content", {"messages": [U, {"role": "assistant", "reasoning_content": "Hmm.", "content": None}]})
    add("assistant reasoning only", {"messages": [U, {"role": "assistant", "reasoning_content": "Hmm."}]})
    add("assistant empty reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": "", "content": "A"}]})
    add("assistant empty reasoning, other key", {"messages": [U, {"role": "assistant", "reasoning_content": "", "reasoning": "R", "content": "A"}]})
    add("assistant both reasoning keys", {"messages": [U, {"role": "assistant", "reasoning_content": "RC", "reasoning": "R", "content": "A"}]})
    add("assistant null reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": None, "content": "A"}]})
    add("assistant numeric reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": 1.5, "content": "A"}]})
    add("assistant zero reasoning, no content", {"messages": [U, {"role": "assistant", "reasoning": 0}]})
    add("assistant true reasoning", {"messages": [U, {"role": "assistant", "reasoning": True}]})
    add("assistant list reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": ["x"], "content": "A"}]}, unsupported=True)
    add("user reasoning ignored", {"messages": [{"role": "user", "reasoning_content": "x", "content": "A"}]})
    for rcp in ["user", "self", "commentary", "get_weather", "", None, 0, 5, "a\nb<|x", True]:
        for et in ["absent", None, True, False, 0, 1, "", "x"]:
            m = {"role": "assistant", "content": "body", "recipient": rcp}
            if et != "absent":
                m["end_turn"] = et
            add(f"recipient {rcp!r} end_turn {et!r}", {"messages": [U, m, U]})
    add("recipient list", {"messages": [U, {"role": "assistant", "content": "x", "recipient": ["a"]}]}, unsupported=True)
    add("consecutive assistants", {"messages": [U, A, A, {"role": "assistant", "content": "c", "reasoning": "r"}, U, A]})

    # --- tools -------------------------------------------------------------------------------
    add("one tool", {"messages": [U], "tools": [WEATHER], **G})
    add("one tool + system", {"messages": [S, U], "tools": [WEATHER], **G})
    add("tools, medium effort", {"messages": [S, U], "tools": [WEATHER], "reasoning_effort": "medium", **G})
    add("nested unicode tool", {"messages": [S, U], "tools": [NESTED, WEATHER], **G})
    add("tool without function wrapper", {"messages": [U], "tools": [{"name": "bare", "description": "d", "parameters": {"type": "object"}}]})
    add("tools of odd values", {"messages": [U], "tools": ["f", 5, None, True, 1.5, [], {}, [1, "a", {"b": None}]]})
    for t in ["f", 5, None, True, 1.5, [], {}, {"function": None}, {"function": "f"}, {"function": {}}, {"type": "namespace"}, {"type": "namespace", "name": None}]:
        add(f"tool {t!r}", {"messages": [U], "tools": [WEATHER, t]})
    add("tools empty list", {"messages": [U], "tools": []})
    add("tools null", {"messages": [U], "tools": None})
    add("tools string", {"messages": [U], "tools": "aé\"\n"})
    add("tools empty string", {"messages": [S, U], "tools": ""})
    add("tools dict", {"messages": [S, U], "tools": {"a": 1}})
    add("tools empty dict", {"messages": [S, U], "tools": {}})
    add("tools number", {"messages": [S, U], "tools": 7})
    add("tools true", {"messages": [S, U], "tools": True})
    add("tools dict canonicalized", {"messages": [S, U], "tools": {"a": 1}}, True)
    add("tools with no messages", {"messages": [], "tools": [WEATHER]})
    add("tool_choice none drops tools", {"messages": [U], "tools": [WEATHER], "tool_choice": "none"}, True)
    add("tool_choice auto keeps tools", {"messages": [U], "tools": [WEATHER], "tool_choice": "auto"}, True)
    add("tool key ordering", {"messages": [U], "tools": [{"function": {"name": "k", "parameters": {"b": 1, "a": 2, "B": 3, "A": 4, "_": 5, "é": 6, "z": {"y": 1, "x": 2}, "1": 0, "10": 0, "9": 0}}}]})
    add("tool control chars", {"messages": [U], "tools": [{"function": {"name": "c<|eot|>\n", "description": "a\u0000b\u0001\u001f\u007f\u0080\b\f\r/ <|eot|> <image>"}}]})
    for params in ["absent", None, {}, {"type": "object"}, {"type": "object", "additionalProperties": True}, {"additionalProperties": False, "x": 1},
                   {"properties": {"additionalProperties": 1}}, "str", "", 5, 0, [1], [], True, False, 1.5]:
        add(f"parameters {params!r}", {"messages": [U], "tools": [fn_tool("f", params=params)]})
        add(f"parameters {params!r} deferred", {"messages": [U], "tools": [fn_tool("f", params=params, defer=True)]})
    for desc in ["absent", None, "", "text", 0, 3, 2.5, True, False]:
        for mode in ["absent", "tool_name_only", "tool_name_and_description", "", None, 5]:
            req = {"messages": [U], "tools": [fn_tool("f", desc=desc), fn_tool("g", desc=desc, defer=True),
                                              namespace("ns", [fn_tool("m", desc=desc)], desc=desc), namespace("nd", [fn_tool("m", desc=desc)], desc=desc, defer=True)]}
            if mode != "absent":
                req["deferred_render_mode"] = mode
            add(f"description {desc!r} mode {mode!r}", req)
    add("description list", {"messages": [U], "tools": [fn_tool("f", desc=["a", 1])]})
    add("description list deferred", {"messages": [U], "tools": [fn_tool("f", desc=["a", 1], defer=True)]}, unsupported=True)
    add("description dict", {"messages": [U], "tools": [fn_tool("f", desc={"a": 1})]})
    for name in ["f", "", None, 0, 5, 1.5, True, ["a"], {"a": 1}, "a\"b\n<|c"]:
        add(f"function name {name!r}", {"messages": [U], "tools": [fn_tool(name), fn_tool("second")]})
    for name in ["ns", "", None, 0, 5, True, "a\"b\n<|c"]:
        add(f"namespace name {name!r}", {"messages": [U], "tools": [namespace(name, [fn_tool("m"), {"name": "bare"}, fn_tool(3)])]})
    add("namespace name list", {"messages": [U], "tools": [namespace(["x"], [])]}, unsupported=True)
    add("namespace member name list", {"messages": [U], "tools": [namespace("n", [fn_tool(["x"])])]}, unsupported=True)
    for defer in [None, True, False, 0, 1, "", "x", [], [0]]:
        add(f"function defer_loading {defer!r}", {"messages": [U], "tools": [fn_tool("f", defer=defer), fn_tool("g")]})
        for mode in ["tool_name_and_description", "tool_name_only"]:
            for members in [[], [fn_tool("a")], [fn_tool("a", defer=True)], [fn_tool("a", defer=False)], [fn_tool("a", defer=False), fn_tool("b")],
                            [fn_tool("a", defer=False), fn_tool("b", defer=True), fn_tool("c"), {"name": "d", "defer_loading": False}],
                            [fn_tool("a", defer=False), fn_tool("b", defer=0), fn_tool("c", defer=1)], [fn_tool("a", defer=False), fn_tool("b", defer=False)]]:
                add(f"namespace defer {defer!r} mode {mode} members {len(members)}/{json.dumps(members)[:60]}",
                    {"messages": [U], "tools": [namespace("ns", members, defer=defer, desc="The ns."), WEATHER], "deferred_render_mode": mode, **G})
    for members in ["absent", None, "", "ab", 0, 5, True, {}, {"k": 1}, [None], ["s"], [5], [[]], [{}], [{"function": None}], [{"function": "x"}], [{"function": {}}]]:
        ns = {"type": "namespace", "name": "ns"}
        if members != "absent":
            ns["tools"] = members
        add(f"namespace members {members!r}", {"messages": [U], "tools": [ns]})
        add(f"deferred namespace members {members!r}", {"messages": [U], "tools": [dict(ns, defer_loading=True)]})
    add("recipients: several namespaces and functions", {"messages": [U], "tools": [
        fn_tool("zeta"), namespace("b", [fn_tool("x")]), fn_tool("alpha"), namespace("B", []), namespace("b", [fn_tool("y")]), namespace("é", []), namespace("a\nb", [])]})
    add("recipients: null first name", {"messages": [U], "tools": [fn_tool(None), fn_tool("x"), fn_tool("y")]})
    add("recipients: namespace sorts around func", {"messages": [U], "tools": [namespace("Zed", []), fn_tool("f"), namespace("a", []), namespace("[a", [])]})

    # --- response_format -----------------------------------------------------------------------
    schema = {"type": "object", "properties": {"a": {"type": "string", "description": "<|eot|> é"}}, "required": ["a"]}
    for rf in [None, "json", 5, [], {}, {"type": "text"}, {"type": "json_object"}, {"type": "json_schema"}, {"type": "json_schema", "json_schema": None},
               {"type": "json_schema", "json_schema": "x"}, {"type": "json_schema", "json_schema": {}}, {"type": "json_schema", "json_schema": {"schema": None}},
               {"type": "json_schema", "json_schema": {"schema": []}}, {"type": "json_schema", "json_schema": {"schema": {}}},
               {"type": "json_schema", "json_schema": {"name": "n", "schema": schema, "strict": True}}, {"type": "JSON_SCHEMA", "json_schema": {"schema": schema}},
               {"json_schema": {"schema": schema}}, {"type": "json_schema", "schema": schema}]:
        add(f"response_format {json.dumps(rf)[:70]}", {"messages": [S, U], "response_format": rf, **G})
    add("response_format with tools", {"messages": [S, U], "tools": [WEATHER], "response_format": {"type": "json_schema", "json_schema": {"schema": schema}}, **G})

    # --- assistant tool calls ----------------------------------------------------------------
    tc_msgs = [
        U,
        {"role": "assistant", "content": None, "tool_calls": [call("get_weather", {"city": "Paris", "unit": "c"}, "call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 21}"},
        {"role": "assistant", "content": "It is 21C."},
    ]
    add("tool call roundtrip", {"messages": tc_msgs, "tools": [WEATHER], **G})
    add("tool call roundtrip, pending result", {"messages": tc_msgs[:3], "tools": [WEATHER], **G})
    add("tool call then assistant (eom)", {"messages": [U, tc_msgs[1], A]})
    add("tool calls then assistant (eom)", {"messages": [U, {"role": "assistant", "tool_calls": [call("a", {}), call("b", {})]}, A]})
    add("tool call last", {"messages": [U, tc_msgs[1]]})
    add("string arguments (canonicalized)", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "{\"b\": 1, \"a\": [1, 2.0, {\"z\": null, \"y\": \"é\"}]}", "c1")]}]}, True)
    add("string arguments (not canonicalized)", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "{\"b\": 1}", "c1")]}]})
    add("empty string arguments", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "")]}]})
    add("blank string arguments", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", " \n ")]}]})
    add("empty string arguments canonicalized", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "  ")]}]}, True)
    add("invalid JSON arguments", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "{oops")]}]}, True)
    add("string args that parse to a list", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "[1,2]")]}]}, True)
    add("string args that parse to a number", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "42")]}]}, True)
    add("string args that parse to null", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "null")]}]}, True)
    add("string args that parse to a string", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "\"x\"")]}]}, True)
    add("bare call with string arguments canonicalized", {"messages": [U, {"role": "assistant", "tool_calls": [{"name": "f", "arguments": "{\"a\": 1}"}]}]}, True)
    add("bare call", {"messages": [U, {"role": "assistant", "tool_calls": [{"name": "f", "arguments": {"a": 1}}]}]})
    for bad in ([1], 5, 0, 1.5, True, False):
        add(f"arguments {bad!r}", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", bad)]}]})
    add("arguments null", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", None)]}]})
    add("arguments missing", {"messages": [U, {"role": "assistant", "tool_calls": [{"function": {"name": "f"}}]}]})
    add("arguments empty object", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", {})]}]})
    add("argument ordering and values", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", {
        "zeta": {"b": 1, "a": {"d": [3, {"k": 1, "j": 2}], "c": 2.0}}, "Alpha": 1, "alpha": 1.0, "_x": None, "été": "ü \"q\" \\ \n",
        "10": True, "9": False, "big": 12345678901234567890, "neg": -7, "f": 1e-07, "g": 1e+22, "h": 0.1, "i": 123456789.125, "empty": [], "eo": {}, "s": "",
        "multi": "line one\nline two\n", "ws": "  padded  ", "tag": "</atem:parameter>", "": "empty key", "esc": "<|eot|><image>", "list": ["<|eot|>", "<video>"],
        "k\"&'<>\n|": "v\"&'<>", "nz": -0.0, "zero": 0, "<|x": {"<|y": "<|z"}})]}]})
    add("tool call with content", {"messages": [U, {"role": "assistant", "content": "Let me check.", "tool_calls": [call("get_weather", {"city": "Rome"}, "x")]}]})
    add("tool call with blank content", {"messages": [U, {"role": "assistant", "content": " \n", "tool_calls": [call("get_weather", {"city": "Rome"}, "x")]}]})
    add("tool call with reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": "Need weather.", "content": "", "tool_calls": [call("get_weather", {"city": "Rome"}, "x")]}]})
    add("tool call with reasoning and content", {"messages": [U, {"role": "assistant", "reasoning_content": "Think.", "content": "Checking", "tool_calls": [call("get_weather", {"city": "Rome"}, "x")]}]})
    add("tool call with recipient ignored", {"messages": [U, {"role": "assistant", "recipient": "self", "content": "c", "tool_calls": [call("f", {})]}]})
    add("parallel tool calls + results", {"messages": [
        U,
        {"role": "assistant", "tool_calls": [call("a", {"x": 1}, "1"), call("b", {"y": [1, 2]}, "2"), call("c", {}, "3")]},
        {"role": "tool", "tool_call_id": "2", "content": "B"},
        {"role": "tool", "tool_call_id": "1", "content": " A \n"},
        {"role": "tool", "tool_call_id": "3", "content": [{"type": "text", "text": "C1"}, {"type": "text", "text": "C2"}]},
        U,
    ], **G})
    add("tool result ids of other turns", {"messages": [
        U, {"role": "assistant", "tool_calls": [call("first", {}, "1")]}, {"role": "tool", "tool_call_id": "1", "content": "r"},
        U, {"role": "assistant", "tool_calls": [call("second", {}, "1"), call("third", {}, "2")]}, {"role": "tool", "tool_call_id": "1", "content": "r"}]})
    for tcid in ["absent", None, "", "1", "9", 1, 1.0, True, 0, False, [1], {"a": 1}]:
        for cid in ["1", 1, True, 1.0, None, [1], {"a": 1}]:
            t = {"role": "tool", "content": "r"}
            if tcid != "absent":
                t["tool_call_id"] = tcid
            add(f"tool_call_id {tcid!r} vs call id {cid!r}", {"messages": [U, {"role": "assistant", "tool_calls": [call("f<|\n\"&'<>", {}, cid)]}, t]})
    for name in ["absent", None, "", "t", "a\nb\"&'<>|<|x", 0, 5, 1.5, True, False]:
        t = {"role": "tool", "content": "r", "tool_call_id": "1"}
        if name != "absent":
            t["name"] = name
        add(f"tool name {name!r}", {"messages": [U, {"role": "assistant", "tool_calls": [call("called", {}, "1")]}, t]})
        add(f"tool name {name!r}, no call", {"messages": [U, t]})
    add("tool name list", {"messages": [U, {"role": "tool", "name": ["x"], "content": "r"}]}, unsupported=True)
    add("tool id list, no match", {"messages": [U, {"role": "tool", "tool_call_id": ["x"], "content": "r"}]}, unsupported=True)
    add("tool lookup: matched call without function", {"messages": [U, {"role": "assistant", "tool_calls": [{"id": "1"}]}, {"role": "tool", "tool_call_id": "1"}]})
    add("tool lookup: matched call with null function", {"messages": [{"role": "tool", "tool_call_id": "1"}, {"role": "weird", "tool_calls": [{"id": "1", "function": None}]}]})
    add("tool lookup: matched call with nameless function", {"messages": [{"role": "tool", "tool_call_id": "1"}, {"role": "weird", "tool_calls": [{"id": "1", "function": {}}]}]})
    add("tool lookup: last match wins", {"messages": [{"role": "tool", "tool_call_id": "1"}, {"role": "x", "tool_calls": [call("a", {}, "1"), call("b", {}, "2"), call("c", {}, "1")]}]})
    add("tool lookup: non-dict message", {"messages": [{"role": "tool", "tool_call_id": "1"}, "str"]})
    add("tool lookup: non-dict message, named tool", {"messages": [{"role": "tool", "name": "n"}, "str", None, 5, [], {}]})
    add("tool lookup: odd tool_calls", {"messages": [{"role": "tool", "tool_call_id": "1"}, {"tool_calls": "abc"}, {"tool_calls": {"id": 1}}, {"tool_calls": ["x", None, 5, [], {}]}]})
    add("tool lookup: numeric tool_calls", {"messages": [{"role": "tool", "tool_call_id": "1"}, {"tool_calls": 5}]})
    add("tool first", {"messages": [{"role": "tool", "content": "r"}, U]})
    add("tool after system", {"messages": [S, {"role": "tool", "name": "t", "content": "r"}]})
    add("tool after user", {"messages": [U, {"role": "tool", "name": "t", "content": "r"}, {"role": "tool", "name": "t", "content": "r2"}, A]})
    add("tool then bad message", {"messages": [U, {"role": "tool", "name": "t", "content": "r"}, "oops"]})
    add("tool empty content", {"messages": [U, {"role": "tool", "name": "t", "content": ""}], **G})
    add("tool no content", {"messages": [U, {"role": "tool", "name": "t"}], **G})
    for name in [5, "", None, 1.5, True, "a\nb\"&'<>|<|x\r"]:
        add(f"tool call name {name!r}", {"messages": [U, {"role": "assistant", "tool_calls": [call(name, {"a": 1})]}]})
    add("tool call name list", {"messages": [U, {"role": "assistant", "tool_calls": [call(["x"], {})]}]}, unsupported=True)
    add("tool call name missing", {"messages": [U, {"role": "assistant", "tool_calls": [{"function": {"arguments": {}}}]}]})
    add("tool call function missing", {"messages": [U, {"role": "assistant", "tool_calls": [{"id": "1"}]}]})
    add("tool call function null", {"messages": [U, {"role": "assistant", "tool_calls": [{"id": "1", "function": None, "name": "outer"}]}]})
    add("tool call function string", {"messages": [U, {"role": "assistant", "tool_calls": [{"id": "1", "function": "f"}]}]})
    add("tool call is a string", {"messages": [U, {"role": "assistant", "tool_calls": ["f"]}]})
    add("tool call is null", {"messages": [U, {"role": "assistant", "tool_calls": [None]}]})
    add("tool_calls empty list", {"messages": [U, {"role": "assistant", "content": "", "tool_calls": []}]})
    add("tool_calls null", {"messages": [U, {"role": "assistant", "content": "", "tool_calls": None}]})
    add("tool_calls number", {"messages": [U, {"role": "assistant", "tool_calls": 3}]})
    add("tool_calls zero", {"messages": [U, {"role": "assistant", "tool_calls": 0}]})
    add("tool_calls string", {"messages": [U, {"role": "assistant", "tool_calls": "abc"}]})
    add("tool_calls empty string", {"messages": [U, {"role": "assistant", "tool_calls": ""}]})
    add("tool_calls dict", {"messages": [U, {"role": "assistant", "tool_calls": {"name": "f"}}]})
    add("tool_calls on user ignored", {"messages": [{"role": "user", "content": "x", "tool_calls": [call("f", {})]}]})
    add("second call bad after first good", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", {"a": 1}), call("g", "{\"x\": 1}")]}]})

    # --- content shapes ----------------------------------------------------------------------
    add("assistant empty content", {"messages": [U, {"role": "assistant", "content": ""}]})
    add("assistant null content", {"messages": [U, {"role": "assistant", "content": None}]})
    add("assistant no content key", {"messages": [U, {"role": "assistant"}]})
    add("user empty content", {"messages": [{"role": "user", "content": ""}], **G})
    add("user null content", {"messages": [{"role": "user", "content": None}]})
    add("user no content", {"messages": [{"role": "user"}]})
    add("system empty content", {"messages": [{"role": "system", "content": ""}, U]})
    add("content parts text", {"messages": [{"role": "user", "content": [{"type": "text", "text": " one"}, {"type": "text", "text": "two "}]}]})
    add("content parts text values", {"messages": [{"role": "user", "content": [
        {"text": "untyped"}, {"type": "text", "text": 5}, {"type": "text", "text": None}, {"type": "text", "text": 2.5}, {"type": "text", "text": True},
        {"type": "input_text", "text": "in"}, {"type": "output_text", "text": "out"}, {"type": "other", "text": "typed other"}, {"type": "text"},
        {"type": ["text"], "text": "x"}, {"type": None, "text": "x"}, {"type": 1, "text": "x"}, {"type": "TEXT", "text": "x"}, {}]}]})
    add("content part text list", {"messages": [{"role": "user", "content": [{"type": "text", "text": ["a"]}]}]}, unsupported=True)
    add("content part text dict", {"messages": [{"role": "user", "content": [{"type": "text", "text": {"a": 1}}]}]}, unsupported=True)
    for part in ["hello", 7, None, True, [], ["text"], 1.5]:
        add(f"content part {part!r}", {"messages": [{"role": "user", "content": [{"type": "text", "text": "ok"}, part]}]})
    add("content parts for system and tool", {"messages": [
        {"role": "system", "content": [{"type": "text", "text": "sys"}]}, U, {"role": "tool", "name": "t", "content": [{"type": "text", "text": "res"}, {"text": "more"}]}]})
    add("content parts for assistant with tools", {"messages": [U, {"role": "assistant", "content": [{"type": "text", "text": "a"}], "tool_calls": [call("f", {})]}]})
    add("content empty list", {"messages": [{"role": "user", "content": []}]})
    for c in [{"k1": 1}, {}, 5, 0, True, False, 1.5]:
        for role in ["user", "system", "assistant", "tool", "developer"]:
            add(f"{role} content {c!r}", {"messages": [{"role": role, "content": c, "name": "n"}, U]})
            add(f"second {role} content {c!r}", {"messages": [U, {"role": role, "content": c, "name": "n"}]})
    media = [{"type": "text", "text": "look "}, {"type": "image", "image": "x"}, {"type": "image_url", "image_url": {"url": "data:x"}}, {"type": "input_image"},
             {"image": "y"}, {"type": "video", "video": "v"}, {"type": "input_video"}, {"type": "video_url"}, {"video": "w"}, {"type": "audio"},
             {"type": "text", "text": "<|patch|><|video|><image>"}]
    add("media parts", {"messages": [{"role": "system", "content": media}, {"role": "user", "content": media}, {"role": "assistant", "content": media},
                                     {"role": "tool", "name": "t", "content": media}, {"role": "assistant", "content": media[:2], "tool_calls": [call("f", {})]}], **G})

    # --- timestamps ----------------------------------------------------------------------------
    for rt in ["absent", True, False, 1, 0, "y", "", None]:
        for ts in ["absent", "2026-01-02 03:04", "a\nb<|c\r", "", None, 0, 1700000000, 1.5, True, ["x"], {"a": 1}]:
            m = {"role": "user", "content": "q"}
            if rt != "absent":
                m["render_timestamp"] = rt
            if ts != "absent":
                m["timestamp"] = ts
            add(f"render_timestamp {rt!r} timestamp {ts!r}", {"messages": [m]})
    add("timestamp on other roles ignored", {"messages": [{"role": "system", "content": "s", "render_timestamp": True, "timestamp": "T"},
                                                          {"role": "assistant", "content": "a", "render_timestamp": True, "timestamp": "T"}]})

    # --- roles and error precedence ----------------------------------------------------------
    for role in ["function", "", "User", 5, 1.5, None, True, ["user"], {"a": 1}]:
        add(f"role {role!r}", {"messages": [U, {"role": role, "content": "x"}, A]})
        add(f"first role {role!r}", {"messages": [{"role": role, "content": "x"}, U]})
    add("role missing", {"messages": [{"content": "x"}]})
    for m in ["hello", None, ["user"], {}, 5, True]:
        add(f"message {m!r}", {"messages": [m]})
        add(f"message {m!r} later", {"messages": [U, m, A]})
    add("assistant followed by a non-dict", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", {})]}, "str"]})
    add("assistant followed by roleless", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", {})]}, {}]})
    add("effort error precedes content error", {"messages": [{"role": "user", "content": 5}], "reasoning_effort": "bogus"})
    add("content error precedes tool error", {"messages": [{"role": "system", "content": 5}], "tools": [{}]})
    add("tool def error precedes message error", {"messages": [U, {"role": "tool"}], "tools": [{}]})
    add("message errors in order", {"messages": [U, {"role": "tool"}, {"role": "user", "content": 5}]})
    add("message errors in order 2", {"messages": [U, {"role": "user", "content": 5}, {"role": "tool"}]})
    add("args error after output", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", {}), call("g", None)]}, {"role": "user", "content": 5}]})
    return cases


def fuzz(n, seed):
    rnd = random.Random(seed)
    strings = ["", "x", "Hello", " spaced ", "éè 日本 \U0001F600", "a\"b\\c\nd\te", "<|eot|>", "0", "user", "f", "g", "\n\nlead", "trail\n\n",
               "<|start|>assistant to=user<|message|>", "a <image> b <video> c", "some text", "Reasoning effort: low", "reasoning STRENGTH: 9",
               " nbsp　", "<", "|eot|>", "&amp; <b>'q'</b>", "\r\n"]
    scalars = strings + [None, True, False, 0, 1, -3, 0.0, 0.5, 1.0, 2.5e-07, 1e+30, 12345678901234]

    def value(depth=0):
        r = rnd.random()
        if depth > 2 or r < 0.55:
            return rnd.choice(scalars)
        if r < 0.78:
            return [value(depth + 1) for _ in range(rnd.randint(0, 3))]
        return {rnd.choice(["a", "b", "B", "_", "é", "k1", "zz", "10", "9", "", "additionalProperties", "<|k"]): value(depth + 1) for _ in range(rnd.randint(0, 4))}

    def maybe(d, key, gen, p=0.5):
        if rnd.random() < p:
            d[key] = gen()

    def function(clean=False):
        fn = {}
        maybe(fn, "name", lambda: rnd.choice(["f", "g", "hé", "get_weather", "a.b"] + ([] if clean else [1, None, ""])), 1.0 if clean else 0.93)
        maybe(fn, "description", lambda: rnd.choice(strings + ([] if clean else [None, 0, 2])))
        maybe(fn, "parameters", lambda: rnd.choice([{"type": "object", "properties": value(1) if not clean else {"q": {"type": "string"}}}, {}] + ([] if clean else [value()])))
        maybe(fn, "defer_loading", lambda: rnd.choice([True, False] + ([] if clean else [None, 0, 1, "x"])), 0.3)
        return fn

    def tool(clean=False, depth=0):
        r = rnd.random()
        if not clean and r < 0.08:
            return value()
        if r < 0.3 and depth == 0:
            ns = {"type": "namespace"}
            maybe(ns, "name", lambda: rnd.choice(["ns", "Zed", "é", "a\nb"] + ([] if clean else [None, 3, ""])), 1.0 if clean else 0.93)
            maybe(ns, "description", lambda: rnd.choice(strings + ([] if clean else [None, 0, 2])))
            maybe(ns, "defer_loading", lambda: rnd.choice([True, True, False] + ([] if clean else [None, 0, 1, "x"])), 0.5)
            maybe(ns, "tools", lambda: [tool(clean, 1) for _ in range(rnd.randint(0, 4))] if clean or rnd.random() < 0.9 else value(), 0.9)
            return ns
        fn = function(clean)
        t = {"function": fn} if rnd.random() < 0.75 else fn
        maybe(t, "type", lambda: rnd.choice(["function", "function", "", None, "custom"]))
        return t

    def tool_call():
        r = rnd.random()
        if r < 0.04:
            return rnd.choice(["f", None, 3, [], {}])
        fn = {}
        maybe(fn, "name", lambda: rnd.choice(["f", "g", "get_weather", "über", "", 3, None]), 0.95)
        maybe(fn, "arguments", lambda: rnd.choice([{}, value(), {"q": value(), "A": value(), "a": value()}, "{\"a\": 1}", "", " ", None, [], [1], 0]), 0.85)
        if rnd.random() < 0.1:
            return fn
        tc = {}
        maybe(tc, "function", lambda: rnd.choice([fn, fn, fn, fn, fn, fn, fn, fn, None, "f"]), 0.96)
        maybe(tc, "id", lambda: rnd.choice(["1", "2", "3", 1, None]), 0.8)
        return tc

    def part():
        r = rnd.random()
        if r < 0.05:
            return rnd.choice(strings + [None, 3, True, [], ["text"], {}])
        p = {}
        maybe(p, "type", lambda: rnd.choice(["text", "text", "text", "input_text", "output_text", "image", "image_url", "input_image", "video", "audio", "", None, 1]), 0.9)
        maybe(p, "text", lambda: rnd.choice(strings + [None, 4, 1.5, False]), 0.8)
        return p

    def content():
        r = rnd.random()
        if r < 0.6:
            return rnd.choice(strings)
        if r < 0.7:
            return None
        if r < 0.96:
            return [part() for _ in range(rnd.randint(0, 3))]
        return rnd.choice([0, 1, True, False, {}, {"k": 1}])

    def message(role=None):
        if role is None:
            role = rnd.choices(["user", "assistant", "system", "developer", "tool", "other", None], weights=[30, 30, 5, 2, 25, 2, 1])[0]
        m = {"role": role}
        if rnd.random() < 0.01:
            return rnd.choice(["str", None, [], {}, 5])
        maybe(m, "content", content, 0.9)
        if role == "assistant":
            maybe(m, "reasoning_content", lambda: rnd.choice(strings + [None, 3]), 0.4)
            maybe(m, "reasoning", lambda: rnd.choice(strings + [None, 0]), 0.2)
            maybe(m, "tool_calls", lambda: rnd.choice([[tool_call() for _ in range(rnd.randint(0, 3))], None, [], "x", 2, {"a": 1}]), 0.5)
            maybe(m, "recipient", lambda: rnd.choice(["user", "self", "commentary", "f", "", None, 2]), 0.2)
            maybe(m, "end_turn", lambda: rnd.choice([True, False, None, 0, "x"]), 0.2)
        elif role == "tool":
            maybe(m, "name", lambda: rnd.choice(["f", "g", "", None, "a\"<b>\n"]), 0.5)
            maybe(m, "tool_call_id", lambda: rnd.choice(["1", "2", "3", 1, "", None]), 0.7)
        elif role == "user":
            maybe(m, "render_timestamp", lambda: rnd.choice([True, False, 1]), 0.15)
            maybe(m, "timestamp", lambda: rnd.choice(["2026-01-01 10:00 UTC", "", None, 5, "x\ny"]), 0.2)
        return m

    # --- well-formed conversations (these render) ----------------------------------------------
    texts = [x for x in strings if x] + ["Line one.\nLine two.", "Why?", "{\"a\": 1}", "done.", "  indented\n"]

    def clean_content(allow_empty=False):
        r = rnd.random()
        if r < 0.75:
            return rnd.choice(texts + ([""] if allow_empty else []))
        if r < 0.8 and allow_empty:
            return None
        return [rnd.choice([{"type": "text", "text": rnd.choice(texts)}] * 5 + [{"type": "image_url", "image_url": {"url": "data:x"}}]) for _ in range(rnd.randint(1, 3))]

    def clean_args():
        return {rnd.choice(["city", "n", "q", "opts", "flag", "é", "x_1", "a\"b"]): value(1) for _ in range(rnd.randint(0, 4))}

    def clean_tool():
        if rnd.random() < 0.25:
            return tool(clean=True)
        props = {k: {"type": rnd.choice(["string", "integer", "number", "boolean", "object", "array"]), "description": rnd.choice(texts)}
                 for k in rnd.sample(["city", "n", "q", "opts", "flag"], rnd.randint(0, 4))}
        return {"type": "function", "function": {"name": rnd.choice(["get_weather", "search", "run", "f"]), "description": rnd.choice(texts),
                                                 "parameters": {"type": "object", "properties": props, "required": list(props)[:1]}}}

    def clean_conversation():
        msgs = [{"role": rnd.choice(["system", "system", "developer"]), "content": clean_content()} for _ in range(rnd.choice([0, 1, 1, 2]))]
        for _ in range(rnd.randint(1, 4)):
            msgs.append({"role": "user", "content": clean_content()})
            if rnd.random() < 0.15:
                break
            for _ in range(rnd.choice([0, 0, 1, 2])):   # tool rounds
                m = {"role": "assistant", "content": clean_content(True),
                     "tool_calls": [call(rnd.choice(["get_weather", "search", "run", "ns.m"]), rnd.choice([clean_args(), json.dumps(clean_args())]), f"c{k}")
                                    for k in range(rnd.randint(1, 3))]}
                maybe(m, "reasoning_content", lambda: rnd.choice(texts))
                msgs.append(m)
                for tc in m["tool_calls"]:
                    t = {"role": "tool", "tool_call_id": tc["id"], "content": clean_content(True)}
                    maybe(t, "name", lambda: tc["function"]["name"], 0.3)
                    msgs.append(t)
            m = {"role": "assistant", "content": clean_content(True)}
            maybe(m, rnd.choice(["reasoning_content", "reasoning"]), lambda: rnd.choice(texts))
            msgs.append(m)
        if rnd.random() < 0.6:
            while msgs and msgs[-1]["role"] == "assistant":
                msgs.pop()
        return msgs

    schema = {"type": "object", "properties": {"answer": {"type": "string"}, "n": {"type": "integer"}}}
    cases = []
    for i in range(n):
        if i % 2 == 0:
            req = {"messages": clean_conversation()}
            maybe(req, "tools", lambda: [clean_tool() for _ in range(rnd.randint(1, 3))], 0.5)
            maybe(req, "reasoning_effort", lambda: rnd.choice(["none", "minimal", "low", "medium", "high", "xhigh", "max"]), 0.4)
            maybe(req, "enable_thinking", lambda: rnd.choice([True, False]), 0.3)
            maybe(req, "add_generation_prompt", lambda: rnd.choice([True, True, False]), 0.5)
            maybe(req, "tool_choice", lambda: rnd.choice(["none", "auto"]), 0.1)
            maybe(req, "current_date", lambda: rnd.choice(["2027-03-04", "", None]), 0.3)
            maybe(req, "deferred_render_mode", lambda: rnd.choice(["tool_name_only", "tool_name_and_description"]), 0.3)
            maybe(req, "response_format", lambda: rnd.choice([{"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}, {"type": "json_object"}, {"type": "text"}]), 0.2)
            maybe(req, "chat_template_kwargs", lambda: rnd.choice([{"enable_thinking": False}, {"reasoning_effort": "low", "cutoff_date": "2020-01-01"}]), 0.1)
            cases.append({"name": f"fuzz {i} (well-formed)", "request": req, "canonicalize": True})
            continue
        msgs = [message(rnd.choice(["system", "developer"])) for _ in range(rnd.choice([0, 0, 0, 1, 1, 2]))]
        msgs += [message() for _ in range(rnd.randint(0, 6))]
        req = {"messages": msgs}
        maybe(req, "tools", lambda: rnd.choice([[tool() for _ in range(rnd.randint(0, 3))]] * 8 + [None, "s", {"a": 1}, 3]), 0.4)
        maybe(req, "reasoning_effort", lambda: rnd.choice(["none", "minimal", "low", "medium", "high", "xhigh", "max", "x", 0, 0.3, 1, None, True]), 0.4)
        maybe(req, "enable_thinking", lambda: rnd.choice([True, True, False, False, None, 0, 1, "true"]), 0.4)
        maybe(req, "add_generation_prompt", lambda: rnd.choice([True, True, True, False, None, 1, 0]), 0.7)
        maybe(req, "tool_choice", lambda: rnd.choice(["none", "auto"]), 0.2)
        maybe(req, "thinking", lambda: rnd.choice([{"type": "disabled"}, {"type": "enabled"}, {"type": "x"}, None, "disabled"]), 0.1)
        maybe(req, "current_date", lambda: rnd.choice(["2027-03-04", "", None, 5]), 0.2)
        maybe(req, "cutoff_date", lambda: rnd.choice(["2020-01-01", "", None, 5]), 0.1)
        maybe(req, "deferred_render_mode", lambda: rnd.choice(["tool_name_only", "tool_name_and_description", "x", None]), 0.3)
        maybe(req, "response_format", lambda: rnd.choice([{"type": "json_schema", "json_schema": {"schema": value()}}, {"type": "json_schema", "json_schema": {"schema": schema}}, value()]), 0.2)
        maybe(req, "chat_template_kwargs", lambda: rnd.choice([{"enable_thinking": False}, {"reasoning_effort": "low", "current_date": "x"}, {}, None, 5]), 0.15)
        cases.append({"name": f"fuzz {i}", "request": req, "canonicalize": rnd.random() < 0.6})
    return cases


def build():
    srcs = [os.path.join(HERE, "chat_test.cpp"), os.path.join(ROOT, "src", "chat.cpp")]
    if os.path.exists(BIN) and all(os.path.getmtime(BIN) > os.path.getmtime(s) for s in srcs + [os.path.join(ROOT, "src", "chat.h")]):
        return
    os.makedirs(os.path.dirname(BIN), exist_ok=True)
    # chat.cpp references mg::Tokenizer only from the output parser; a stub translation unit is not
    # needed because chat_test.cpp never instantiates the parser (dead-stripped).
    cmd = ["clang++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-I" + os.path.join(ROOT, "vendor"), "-Wl,-dead_strip",
           "-Wl,-undefined,dynamic_lookup", "-o", BIN] + srcs
    subprocess.check_call(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuzz", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--verbose-fuzz", action="store_true", help="with -v: also print the fuzz cases")
    args = ap.parse_args()

    build()
    cases = handwritten() + fuzz(args.fuzz, args.seed)
    cases_path = os.path.join(HERE, "bin", "chat_cases.json")
    with open(cases_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False)

    ref = json.loads(subprocess.check_output([sys.executable, os.path.join(HERE, "chat_ref.py"), cases_path]))
    got = json.loads(subprocess.check_output([BIN, cases_path]))
    assert len(ref) == len(got) == len(cases)

    bad = n_ok = n_raised = n_other = n_unsupported = 0
    for c, r, g in zip(cases, ref, got):
        same = r["ok"] == g["ok"]
        if c.get("unsupported") or (not g["ok"] and g["message"].startswith("unsupported: ")):
            # shapes the port deliberately rejects (Jinja would print a Python repr of a list/dict there); the
            # hand-written ones are marked, the fuzzer may produce more
            same = not g["ok"] and not g["raised"] and g["message"].startswith("unsupported: ")
            n_unsupported += 1
        elif same and r["ok"]:
            same = r["text"] == g["text"]
            n_ok += 1
        elif same:
            same = r["raised"] == g["raised"] and (not r["raised"] or r["message"] == g["message"])
            n_raised += r["raised"]
            n_other += not r["raised"]
        if args.verbose and same and (not c["name"].startswith("fuzz") or args.verbose_fuzz):
            print(f"ok   {c['name']}: {(r.get('text') or r.get('message'))!r}")
        if not same:
            bad += 1
            if bad <= 15:
                print(f"MISMATCH {c['name']}\n  request: {json.dumps(c['request'], ensure_ascii=False)}\n  canon:   {c['canonicalize']}\n  jinja:   {r}\n  c++:     {g}")
    print(f"{len(cases)} cases ({len(cases) - args.fuzz} hand-written, {args.fuzz} fuzz): {n_ok} rendered, "
          f"{n_raised} raise_exception, {n_other} other errors, {n_unsupported} deliberately unsupported; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
