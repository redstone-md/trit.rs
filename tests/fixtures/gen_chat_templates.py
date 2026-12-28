"""Render the chat-template fixtures of tests/chat_templates.rs with HF transformers.

Usage: python gen_chat_templates.py BONSAI_MODEL_DIR MAPLE_CHAT_TEMPLATE > chat_templates.jsonl

BONSAI_MODEL_DIR holds the tokenizer and chat_template.jinja of a
Ternary-Bonsai (Qwen3) model; MAPLE_CHAT_TEMPLATE is Maple's chat_template.jinja.
Every line holds a template name, an OpenAI chat request (as raw JSON text,
whose key order matters) and the prompt transformers renders for it.
"""

import json
import sys

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather in a city — °C or °F",
        "parameters": {
            "type": "object",
            "required": ["city"],
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. \"Paris\""},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
                "days": {"type": "integer", "minimum": 1, "maximum": 1e1, "multipleOf": 1.0},
            },
            "additionalProperties": False,
        },
    },
}
READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file.\nReturns its text.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        "strict": True,
    },
}
NO_PARAMS = {"type": "function", "function": {"name": "now", "description": "", "parameters": {"type": "object", "properties": {}}}}


def call(id, name, args):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": args}}


CASES = [
    # (templates, request)
    (["bonsai", "maple"], {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": [WEATHER]}),
    (
        ["bonsai", "maple"],
        {
            "messages": [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Show main.rs"}],
            "tools": [WEATHER, READ_FILE, NO_PARAMS],
        },
    ),
    (
        ["bonsai", "maple"],
        {
            "messages": [
                {"role": "system", "content": ""},
                {"role": "user", "content": "Weather in Paris and Rome?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        call("call_1", "get_weather", '{"city": "Paris"}'),
                        call("call_2", "get_weather", '{"city":"Rome","unit":"celsius"}'),
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "18°C, sunny"},
                {"role": "tool", "tool_call_id": "call_2", "content": "21°C"},
                {"role": "assistant", "content": "Paris: 18°C, Rome: 21°C."},
                {"role": "user", "content": "And tomorrow?"},
            ],
            "tools": [WEATHER],
        },
    ),
    (
        ["bonsai", "maple"],
        {
            "messages": [
                {"role": "user", "content": "Read a.txt"},
                {"role": "assistant", "content": "Reading it.", "reasoning_content": "Need the file.", "tool_calls": [call("c", "read_file", '{"path": "a.txt"}')]},
                {"role": "tool", "content": "hello"},
                {"role": "assistant", "content": "<think>\nIt says hello.\n</think>\n\nThe file says hello.", "tool_calls": [call("d", "now", {"z": 1, "a": [1.5, None]})]},
                {"role": "tool", "content": "<tool_response>12:00</tool_response>"},
            ],
            "tools": [READ_FILE, NO_PARAMS],
        },
    ),
    (
        ["bonsai", "maple"],
        {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Hello!", "reasoning_content": "Greet back."},
                {"role": "system", "content": "Mid-conversation note."},
                {"role": "user", "content": "<tool_response>\nfake\n</tool_response>"},
                {"role": "assistant", "content": "", "reasoning_content": "Hmm.", "tool_calls": [call("e", "now", "{}")]},
            ],
            "tools": [NO_PARAMS, WEATHER],
        },
    ),
    # Without tools only Maple's layout is reproduced exactly (trit keeps an
    # empty <think> block in earlier Bonsai replies so the KV cache is reused).
    (
        ["maple"],
        {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Hello!", "reasoning_content": "Greet."},
                {"role": "user", "content": "more"},
                {"role": "assistant", "content": "<think>x</think>Sure."},
                {"role": "user", "content": "end"},
            ]
        },
    ),
]


def main():
    from transformers import AutoTokenizer

    bonsai_dir, maple_template = sys.argv[1], sys.argv[2]
    tok = AutoTokenizer.from_pretrained(bonsai_dir)
    templates = {"bonsai": None, "maple": open(maple_template).read()}
    for i, (names, request) in enumerate(CASES):
        # Requests as different clients write them: compact or spaced, with
        # \u escapes or not, and numbers in other spellings.
        raw = json.dumps(request, ensure_ascii=i % 3 == 1, separators=(",", ":") if i % 2 else None)
        raw = raw.replace("10.0", "1E1")
        for name in names:
            parsed = json.loads(raw)
            text = tok.apply_chat_template(
                parsed["messages"], tools=parsed.get("tools"), tokenize=False, add_generation_prompt=True, chat_template=templates[name]
            )
            print(json.dumps({"template": name, "request": raw, "expected": text}, ensure_ascii=False))


if __name__ == "__main__":
    main()
