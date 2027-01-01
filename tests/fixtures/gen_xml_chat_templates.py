"""Render the chat-template fixtures of tests/chat_templates_xml.rs with HF transformers.

Usage: python gen_xml_chat_templates.py TEMPLATE_DIR > chat_templates_xml.jsonl

TEMPLATE_DIR holds the chat templates of the models as Jinja files: qwen35.jinja
(Qwen/Qwen3.5-4B), bonsai27.jinja (prism-ml/Ternary-Bonsai-27B-unpacked),
bonsai2.jinja (prism-ml/Ternary-Bonsai-2-2B-mlx-2bit), bonsai25.jinja
(prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit), falcon3.jinja
(tiiuae/Falcon3-1B-Instruct-1.58bit) and bitnet.jinja (microsoft/bitnet-b1.58-2B-4T),
these two from the `chat_template` of tokenizer_config.json, and
glm53.jinja (zai-org/GLM-5.3-Flash) and qwen4.jinja (the `tokenizer.chat_template` of a
Qwen4-35B-A3B GGUF file).
Every line holds a template name, an OpenAI chat request (as raw JSON text, whose
key order matters) and the prompt transformers renders for it.
"""

import json
import pathlib
import sys

from transformers.utils.chat_template_utils import render_jinja_template

from gen_chat_templates import NO_PARAMS, READ_FILE, WEATHER, call

XML = ["qwen35", "bonsai27", "bonsai2", "bonsai25"]
MARKED = ["falcon3", "bitnet"]
GLM = ["glm53"]
QWEN4 = ["qwen4"]
EOS = {"falcon3": "<|endoftext|>", "bitnet": "<|eot_id|>"}

EDIT_ARGS = {
    "path": " a.py ",
    "text": "if x:\n    print(\"é\\n\")\n",
    "empty": "",
    "all": True,
    "dry": False,
    "count": 3,
    "ratio": 2.50,
    "limit": None,
    "tags": ["a", True, None, {"b": 1.0}],
    "map": {"k": "ü", "n": False},
}
SYSTEM = {"role": "system", "content": "  You are a coding agent.\n"}
PARALLEL = [
    {"role": "user", "content": " Weather in Paris and Rome?\n"},
    {
        "role": "assistant",
        "content": None,
        "reasoning_content": "Two calls.\n",
        "tool_calls": [
            call("call_1", "get_weather", '{"city": "Paris"}'),
            call("call_2", "get_weather", '{"city":"Rome","unit":"celsius","days":2}'),
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "18°C, sunny\n"},
    {"role": "tool", "tool_call_id": "call_2", "content": "21°C"},
]
ANSWERED = PARALLEL + [
    {"role": "assistant", "content": "\nParis: 18°C, Rome: 21°C.", "reasoning_content": "Both known."},
    {"role": "user", "content": "And tomorrow?"},
]
EDITING = [
    {"role": "user", "content": "Fix a.py"},
    {"role": "assistant", "content": "Reading it. ", "tool_calls": [call("a", "read_file", '{"path": "a.py"}'), call("b", "now", "{}")]},
    {"role": "tool", "content": "x"},
    {"role": "tool", "content": "12:00"},
    {"role": "assistant", "content": "<think>\nIt needs an edit.\n</think>\n\nEditing.", "tool_calls": [call("c", "edit", EDIT_ARGS)]},
    {"role": "tool", "content": "<tool_response>ok</tool_response>"},
    {"role": "user", "content": "<tool_response>\nmore\n</tool_response>"},
]
PLAIN = [
    {"role": "user", "content": "hi "},
    {"role": "assistant", "content": "Hello!", "reasoning_content": "Greet."},
    {"role": "user", "content": "more"},
    {"role": "assistant", "content": "<think>x</think>Sure."},
    {"role": "user", "content": "end"},
]
ON, OFF = {"chat_template_kwargs": {"enable_thinking": True}}, {"chat_template_kwargs": {"enable_thinking": False}}
LOW, MEDIUM, HIGH = ({"reasoning_effort": effort} for effort in ("low", "medium", "high"))

CASES = [
    # (templates, request)
    (XML, {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": [WEATHER]}),
    (XML, {"messages": [SYSTEM, {"role": "user", "content": "Show main.rs"}], "tools": [WEATHER, READ_FILE, NO_PARAMS], **OFF}),
    (XML, {"messages": PARALLEL, "tools": [WEATHER], **ON}),
    (XML, {"messages": [{"role": "system", "content": ""}] + ANSWERED, "tools": [WEATHER]}),
    (XML, {"messages": [SYSTEM] + EDITING, "tools": [READ_FILE, NO_PARAMS]}),
    (XML, {"messages": [SYSTEM] + EDITING, "tools": [READ_FILE, NO_PARAMS], **OFF}),
    (XML, {"messages": PLAIN}),
    (XML, {"messages": [SYSTEM] + PLAIN, **ON}),
    (XML, {"messages": [SYSTEM] + PLAIN, **OFF}),
    (XML, {"messages": [{"role": "system", "content": " "}] + PLAIN[:1]}),
    (["bonsai25"], {"messages": [SYSTEM] + PLAIN, **LOW}),
    (["bonsai25"], {"messages": PLAIN, "tools": [WEATHER], **LOW}),
    (["bonsai25"], {"messages": PLAIN, "tools": [WEATHER], **MEDIUM}),
    (["bonsai25"], {"messages": PLAIN[:1], **MEDIUM}),
    (MARKED, {"messages": PLAIN[:1]}),
    (MARKED, {"messages": [{"role": "system", "content": "Be brief."}, PLAIN[0], {"role": "assistant", "content": "Hello! "}, PLAIN[2]]}),
    (GLM, {"messages": PLAIN[:1]}),
    (GLM, {"messages": [SYSTEM] + PLAIN}),
    (GLM, {"messages": PLAIN, **LOW}),
    (GLM, {"messages": PLAIN[:3], **MEDIUM}),
    (GLM, {"messages": PLAIN[:1], **HIGH}),
    (GLM, {"messages": [PLAIN[0], {"role": "assistant", "content": " Calling. "}, {"role": "tool", "content": "18°C\n"}, {"role": "tool", "content": "x"}]}),
    (QWEN4, {"messages": PLAIN}),
    (QWEN4, {"messages": [SYSTEM] + PLAIN[:1], **LOW}),
    (QWEN4, {"messages": [{"role": "system", "content": ""}] + PLAIN[:1], **HIGH}),
    (QWEN4, {"messages": ANSWERED, "tools": [WEATHER]}),
    (QWEN4, {"messages": [SYSTEM] + EDITING, "tools": [READ_FILE, NO_PARAMS]}),
    (QWEN4, {"messages": [SYSTEM] + EDITING[:4], "tools": [READ_FILE, NO_PARAMS], **OFF}),
]


def with_objects(messages):
    """The messages with the arguments of calls as the templates take them."""
    for m in messages:
        for c in m.get("tool_calls") or []:
            if isinstance(c["function"]["arguments"], str):
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
    return messages


def main():
    templates = {name: (pathlib.Path(sys.argv[1]) / f"{name}.jinja").read_text() for name in XML + MARKED + GLM + QWEN4}
    for i, (names, request) in enumerate(CASES):
        raw = json.dumps(request, ensure_ascii=i % 3 == 1, separators=(",", ":") if i % 2 else None)
        for name in names:
            parsed = json.loads(raw)
            thinking = dict(parsed.get("chat_template_kwargs", {}))
            if "reasoning_effort" in parsed:
                thinking["reasoning_effort"] = parsed["reasoning_effort"]
            text = render_jinja_template(
                conversations=[with_objects(parsed["messages"])],
                tools=parsed.get("tools"),
                chat_template=templates[name],
                add_generation_prompt=True,
                eos_token=EOS.get(name, "<|im_end|>"),
                **thinking,
            )
            # Newer versions of transformers return the generation indices too.
            text = text[0][0] if isinstance(text, tuple) else text[0]
            print(json.dumps({"template": name, "request": raw, "expected": text}, ensure_ascii=False))


main()
