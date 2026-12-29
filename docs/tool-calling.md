# Tool calling and structured output

*[Русская версия](ru/tool-calling.md) · [README](../README.md) · [Server](server.md)*

Tools reach the model the way it was trained: the prompt is byte-identical to the output of
the model's own Jinja template in `transformers` (Qwen3/Bonsai and Maple; checked by
`tests/chat_templates.rs`). Function descriptions go into the system prompt in the Hermes
format (`<tools>…</tools>`), and the model answers with blocks

```text
<tool_call>
{"name": "get_weather", "arguments": {"city": "Paris"}}
</tool_call>
```

which the server returns as OpenAI `message.tool_calls` (an `id` like `call_…`, `type:
"function"`, `function.arguments` as a JSON string) with `finish_reason: "tool_calls"`; text
outside the calls goes to `content` (`null` if there is none). Tool results (`role: "tool"`)
go back to the model as `<tool_response>` blocks, consecutive ones in one turn. A
`<tool_call>` that the model opens inside its reasoning ends the reasoning and is returned
as a call; a call cut off before its `arguments` object starts, or within its opening tag,
is dropped rather than shown as text. A `</tool_call>` in a string of the arguments does not
end the call. The legacy `functions`/`function_call` fields work too: the reply makes at
most one call, returned as `message.function_call` (`delta.function_call` when streaming)
with `finish_reason: "function_call"`, and `role: "function"` messages are taken as tool
results.

**Constrained decoding.** Small models often get JSON wrong, so every sampled token is
checked by an automaton: once the model has opened `<tool_call>`, only an object `{"name":
<one of the functions>, "arguments": <an object matching its parameters schema>}` and the
closing tag are admitted. Supported: `type` (including arrays of types), `properties`,
`required`, `additionalProperties`, `items`, `enum`, `const`, `anyOf`/`oneOf` (both as "any
of these"), `allOf`, `nullable`, local `$ref`s (`#/$defs/…`), recursive ones included,
`minItems`/`maxItems`, `minLength`/`maxLength` (in characters) and, for integers,
`minimum`/`maximum` and their exclusive forms; other keywords are ignored. Keywords side by
side hold together, also next to `$ref` and `anyOf`: types and enums intersect, `properties`
and `required` add up, and `additionalProperties: false` anywhere forbids other keys (as
JSON Schema has it, it also forbids optional properties that only another part declares;
required ones are kept). A schema that cannot be followed answers 400: one no value of at
most 64 KiB satisfies (such as an object that requires itself, or a `$ref` or `allOf` that
leads back to itself; an optional part of this kind is just left out), more than 128
alternatives for one value, or parts used and combined in too many ways to compile (all
tools of a request together). Their number has no other limit. Usually the model picks an
admissible token anyway (on Bonsai-1.7B decoding runs at the same ~14 tok/s with and without
the constraint); if not, the token is masked and sampled again, and then the most likely
candidates are tried in turn. The reply can end only once the JSON is complete; if few
tokens remain before `max_tokens` or the end of the context, the server appends the shortest
valid completion itself, so a call always parses, unless `logit_bias` bans a text that it
needs (see below). Such a reply is cut short all the same, and its `finish_reason` is
`"length"`, not `"tool_calls"` or `"stop"`: a string in it may end early and the values
after it are the shortest the schema allows, so do not act on it. (A reply that the model
ends itself with its last token is complete.) When the reply must be a call (`tool_choice`
`"required"` or a function) or JSON (`response_format`) and even the shortest one cannot fit
`max_tokens` or the context, the request fails at once with 400: `max_tokens N is too small:
the reply must be a tool call or JSON value of at least M tokens`, or, when the context is
the limit, the error of a prompt that is too long (`context_length_exceeded`), whose message
tells how much room is left and needed.

**Banned tokens.** Tokens that `logit_bias` bans (−100) are never used, not even to close a
reply: the server spells the same text with other tokens (a character byte by byte, if need
be), and counts those for the least `max_tokens`. A token that holds the banned text
together with what is next to it may come too: without `{`, a call is written with `{"`.
Strings that `minLength` makes longer are filled with `_`, or with another character if that
one is banned. The exception to "a call always parses" is a text that no other token can
write. If the shortest completion needs one, the reply may end unfinished, with JSON that
does not parse and `finish_reason` `"length"`: at the token limit, or where every token that
could come next is banned. What is optional and whose shortest value needs such a text is
not started at all: without `0`, for example, the model cannot write an optional integer,
not even `7`.

**Stop strings.** Inside a call or a JSON value, text that would complete a string of `stop`
is not written. After the JSON of a call a stop string ends the reply, and the call is whole:
with `</tool_call>` as a stop string there is one call at most. Unlike a ban, a stop string
does not rule out what may come before or instead of it: with `0` as one, the model can still
write `7`. If the reply needs its text (a required `const` that contains it), the reply stays
unfinished, with `finish_reason` `"length"`.

| `tool_choice` | Behaviour |
|---|---|
| `"auto"` (default) | the model decides: text and/or calls |
| `"none"` | the tools are visible to the model but `<tool_call>` is forbidden |
| `"required"` | the reply must start with a call (`<tool_call>` is pre-filled in the prompt, or forced after reasoning) |
| `{"type": "function", "function": {"name": "f"}}` | a call of exactly `f` (the name is pre-filled too) |

`parallel_tool_calls: false` allows at most one call per reply (by default any number,
separated by newlines as in the Qwen template). When streaming, a call arrives in
`delta.tool_calls`: first `{index, id, type, function: {name, arguments: ""}}` as soon as the
name is known, then pieces of `function.arguments` as they are generated. Without `tools` in
the request the reply text is not parsed.

**Structured output.** `response_format: {"type": "json_object"}` makes the whole reply a
JSON object, `{"type": "json_schema", "json_schema": {"schema": …}}` an object matching the
schema (after the reasoning, if it is on). A short instruction "Respond with a JSON object
only…" with the schema is added to the system prompt. The schema is shown without spaces and
with the key order of the request, and objects with `additionalProperties: false` are also
written in that order (nested ones too): put a `reasoning` property before `answer` and the
model reasons first. Tool arguments may have their keys in any order.

Tested on Ternary-Bonsai-8B and 1.7B (`--no-think`) with the `openai` SDK, the OpenAI Agents
SDK and LangChain (`bind_tools`, streaming included): the model calls
`get_weather`/`read_file`, gets the result and answers in text; streamed calls and
`json_schema` work too. Limitations: models of other families (Llama 3, Mistral) with their
own call formats are not supported — only the Hermes/Qwen format is used; `pattern`,
`format`, `multipleOf`, `uniqueItems` and the bounds of numbers that are not integers are
not enforced.
