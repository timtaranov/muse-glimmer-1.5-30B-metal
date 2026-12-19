#!/usr/bin/env python3
"""Reference renderer for the Muse-Glimmer 1.5 chat template, using real jinja2 with the same environment
Hugging Face transformers builds in `_compile_jinja_template`:

  ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[generation tag, loopcontrols])
  tojson = json.dumps(x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)
  raise_exception(message) -> TemplateError
  strftime_now(format)     -> datetime.now().strftime(format); pinned here to TEST_DATE
  bos_token                = "<|begin_of_text|>"

Usage:
  chat_ref.py CASES.json > RESULTS.json     render every case ({"name", "request", "canonicalize"})
  chat_ref.py --check-gguf MODEL.gguf       verify tests/chat_template.jinja equals the GGUF's template
"""
import json
import os
import sys

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.join(HERE, "chat_template.jinja")
TEST_DATE = datetime.date(2026, 12, 19)   # chat_test.cpp pins the same day (mg::set_date_for_testing)


class RaisedByTemplate(jinja2.exceptions.TemplateError):
    pass


class GenerationExtension(jinja2.ext.Extension):
    """`{% generation %}...{% endgeneration %}`: renders its body (transformers only tracks offsets)."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_generation_support"), [], [], body).set_lineno(lineno)

    @jinja2.pass_eval_context
    def _generation_support(self, context, caller):
        return caller()


def make_env():
    def raise_exception(message):
        raise RaisedByTemplate(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[GenerationExtension, jinja2.ext.loopcontrols]
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: TEST_DATE.strftime(fmt)
    return env


TEMPLATE_VARS = ("messages", "tools", "add_generation_prompt", "reasoning_effort", "response_format", "current_date",
                 "cutoff_date", "deferred_render_mode")


def canonicalize(request):
    """Mirror of mg::canonicalize_chat_request."""
    msgs = request.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict) or not isinstance(m.get("tool_calls"), list):
                continue
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                    continue
                fn = tc["function"]
                if not isinstance(fn.get("arguments"), str):
                    continue
                text = fn["arguments"]
                if text.strip(" \t\r\n") == "":
                    fn["arguments"] = {}
                    continue
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise ValueError("tool call arguments must be an object")
                fn["arguments"] = parsed
    kw = request.get("chat_template_kwargs")
    if isinstance(kw, dict):
        for key in ("enable_thinking", "reasoning_effort", "current_date", "cutoff_date", "deferred_render_mode"):
            if key in kw and key not in request:
                request[key] = kw[key]
    for key in ("enable_thinking", "add_generation_prompt"):
        if key in request:
            if request[key] is None:
                del request[key]
            elif not isinstance(request[key], bool):
                raise ValueError(f"'{key}' must be a boolean")
    request.setdefault("add_generation_prompt", True)
    for key in ("current_date", "cutoff_date", "deferred_render_mode"):
        if key in request:
            if request[key] is None:
                del request[key]
            elif not isinstance(request[key], str):
                raise ValueError(f"'{key}' must be a string")
    if "enable_thinking" not in request:
        th = request.get("thinking")
        if isinstance(th, dict) and isinstance(th.get("type"), str):
            if th["type"] == "disabled":
                request["enable_thinking"] = False
            elif th["type"] == "enabled":
                request["enable_thinking"] = True
    if "reasoning_effort" in request:
        eff = request["reasoning_effort"]
        if eff is None:
            del request["reasoning_effort"]
        elif not isinstance(eff, str):
            raise ValueError("'reasoning_effort' must be a string")
        elif eff == "none":
            del request["reasoning_effort"]
            request.setdefault("enable_thinking", False)
        elif eff == "minimal":
            request["reasoning_effort"] = "low"
        elif eff == "max":
            request["reasoning_effort"] = "xhigh"
    if request.get("enable_thinking") is False:
        request["reasoning_effort"] = "low"
    if request.get("tool_choice") == "none":
        request.pop("tools", None)
    if "tools" in request and request["tools"] is not None and not isinstance(request["tools"], list):
        raise ValueError("'tools' must be an array")


def render_case(template, case):
    request = case["request"]
    try:
        if case.get("canonicalize"):
            canonicalize(request)
        kwargs = {key: request[key] for key in TEMPLATE_VARS if key in request}
        return {"ok": True, "text": template.render(bos_token="<|begin_of_text|>", **kwargs)}
    except RaisedByTemplate as e:
        return {"ok": False, "raised": True, "message": str(e)}
    except Exception as e:  # noqa: BLE001 - any implicit Jinja/Python error
        return {"ok": False, "raised": False, "message": f"{type(e).__name__}: {e}"}


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--check-gguf":
        from gguf import GGUFReader  # needs PYTHONPATH=<llama.cpp>/gguf-py

        tmpl = GGUFReader(sys.argv[2]).fields["tokenizer.chat_template"].contents()
        same = tmpl == open(TEMPLATE_PATH, encoding="utf-8").read()
        print("template matches GGUF" if same else "TEMPLATE DIFFERS FROM GGUF")
        sys.exit(0 if same else 1)

    template = make_env().from_string(open(TEMPLATE_PATH, encoding="utf-8").read())
    cases = json.load(open(sys.argv[1], encoding="utf-8"))
    results = [dict(render_case(template, c), name=c["name"]) for c in cases]
    json.dump(results, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
