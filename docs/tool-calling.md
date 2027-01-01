# Tool calling and structured output

*[Русская версия](ru/tool-calling.md) · [README](../README.md) · [Server](server.md)*

Tools reach the model the way it was trained: the prompt is byte-identical to the output of
the model's own Jinja template in `transformers` (Qwen3/Bonsai, Maple, Qwen3.5, Qwen4 and
Ternary-Bonsai 27B, 2 and 2.5; checked by `tests/chat_templates.rs` and
`tests/chat_templates_xml.rs`). Function descriptions go into the system prompt
(`<tools>…</tools>`), and the model answers with blocks in the Hermes format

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

**Calls as XML.** Qwen3.5, Qwen4, Ternary-Bonsai-27B, Ternary-Bonsai-2 and 2.5 are trained to write
calls differently, and trit follows when the chat template kept in the model file asks for
it (it holds `<function=`); files converted without a template, and all other models, use
Hermes:

```text
<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
<parameter=days>
3
</parameter>
</function>
</tool_call>
```

The client sees no difference: the same `tool_calls`, with `arguments` as JSON, streamed as
they are written. A string stands as it is, without quotes or escapes (which suits code);
anything else is JSON. Where the schema admits both, text that is valid JSON of another type
is taken as that, the rest as a string. After a call only whitespace, another call or the end
of the reply is admitted, as the templates ask of the model; in the Hermes format text may
follow. Calls that the model repeats are all returned.

*Where a string ends.* A line that starts with `</parameter>` ends the value if, after at most
8 bytes of whitespace, `<parameter=…>` of a parameter that may come next or, once all required
parameters are given, `</function>` follows. If text follows that does not start with `<`, all of
it belongs to the string. Any other tag there is a mistake of the model and cannot be written: a
parameter that was given already or that the schema does not allow, or `</function>` while a
required parameter is missing. If the string itself opened what the line closes, with
`<parameter=…>` or `<parameter …>`, more belongs to it: then only `</function>` and the tag of a
declared parameter end the value, so a file with such elements arrives whole. When streaming, the
text from the line on is held back until its meaning is known.

Three limits remain. A string that holds an element of this kind is cut after it if `</function>`
or the tag of a declared parameter that may come next follows there, as in an example of a call.
A string cannot hold a line that starts with `</parameter>`, was not opened in it and is followed
by a tag or by the end of the string, as a fragment of such a file may. And if the model leaves
out `</parameter>`, what it writes next becomes part of the string; if it does not find its way
back, the reply ends at the token limit with `finish_reason: "length"`.

*Which parameters.* The constraint below holds here too: a function of the request, its
parameters, each at most once and all required ones, with values that match their schemas. As in
JSON Schema and in the Hermes format, parameters that the schema does not declare are taken too,
by any name and with any value, unless it says `"additionalProperties": false` (or gives a schema
for them). Write that for a tool without arguments, and wherever your function cannot take others.

*What is refused.* A request whose tools this format cannot spell answers 400: a name with `<`,
`>` or a line break, or an `enum` or `const` string that would be cut or could not be written,
as described above, because the part of it before `</parameter>` is an allowed value too. So
does one with a stop string that is part of the format or of the tools' names in it, such as
`"\n"`, `"</"` or `"</function>\n</tool_call>"`: calls could not be written then. One that
starts after the call, such as `"</tool_call>"`, is fine. (With `tool_choice: "none"` any stop
string goes.)

**Constrained decoding.** Small models often get JSON wrong, so every sampled token is
checked by an automaton: once the model has opened `<tool_call>`, only (in the Hermes
format) an object `{"name": <one of the functions>, "arguments": <an object matching its
parameters schema>}` and the closing tag are admitted. Supported: `type` (including arrays of types), `properties`,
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
tools of a request together; for calls in XML also long strings that each of many
alternatives would have to read). Their number has no other limit. Usually the model picks an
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
not even `7`. All this holds for calls in XML too: without `<` their tags are written with
`<f`, `<p` and `</`. But that format needs its line breaks: with a ban on `"\n"`, choice
`"auto"` gives no calls, and a required one can only have blank lines, which leave line breaks
in its strings. Bans also spell the tags in ways the model does not know, which small ones
may answer with worse calls.

**Stop strings.** Inside a call or a JSON value, text that would complete a string of `stop` is
not written. One that starts after a call ends the reply, and the call is whole: with
`</tool_call>` as a stop string there is one call at most. So it is with `<tool_call>` where a
call is required; with `"auto"`, that one ends the reply before the first call. (If the model
reasons before a required call, a stop string that is part of `<tool_call>` or `</think>`
answers 400.) Unlike a ban, a stop string does not rule out what may come before or instead of
it: with `0` as one, the model can still write `7`. If the reply needs its text (a required
`const` that contains it), the reply stays unfinished, with `finish_reason` `"length"`. In XML
calls strings hold real line breaks, not `\n` as in JSON: the stop string `"\n\n"` removes the
blank lines from string arguments, so leave it out for tools that write files or code.

| `tool_choice` | Behaviour |
|---|---|
| `"auto"` (default) | the model decides: text and/or calls |
| `"none"` | the tools are visible to the model but `<tool_call>` is forbidden |
| `"required"` | the reply must start with a call (`<tool_call>` is pre-filled in the prompt, or forced after reasoning) |
| `{"type": "function", "function": {"name": "f"}}` | a call of exactly `f` (the name is pre-filled too) |
| `{"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "f"}}, …]}}` | as `"auto"`, or `"required"` with that `mode`, but only the tools listed can be called; 400 for an empty list, a tool that is not in `tools` or another `mode` |

With `allowed_tools` the model is still shown all of `tools`: the prompt does not change, so
an agent can narrow the choice from turn to turn and keep its cached prompt. For the same reason
the model may still want a tool that is not listed. In mode `"auto"` it may then call a listed
one that does not fit, with made-up arguments: asked for the weather with only a timer and
an email tool allowed, Ternary-Bonsai-2-2B set ten timers. If none of the tools allowed can serve the request, use
`"none"`, or leave the other tools out of `tools` (which changes the prompt).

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
`json_schema` work too.

**Hermes or XML, measured.** Ternary-Bonsai-2-2B, which is trained on the XML form, answered 25
short tasks in both forms (reasoning off; not streamed; Hermes with the build before XML was
added), once greedily and with 10 seeds at `temperature` 0.6, `top_k` 20 and `top_p` 0.95. A reply counts if it makes exactly the expected
calls with the expected arguments or, in the 3 tasks without a call, gives the answer as text:

| | Hermes | XML |
|---|---|---|
| greedy | 20/25 | 24/25 |
| `temperature` 0.6 | 195/250 | 229/250 |

XML is better at (of 10 sampled replies each) writing a Python file (10 against 2) and a JSON
file (10 against 0) without changing them, leaving out an optional argument (9 against 0) and
answering two simple questions without a call (10 against 0 each). It is worse at two calls of
one tool (5 against 10) and at a single call (8 against 10), where it repeats calls or adds
some that nobody asked for, at replacing a piece of code (6 against 9) and at the mean of six
numbers (1 against 4; greedy 0 against 1), which it mostly works out itself instead of calling the
tool. This is one small model and few tasks: take the figures as a sign, not as a rate to
expect. The calls of the 27B models were not measured.

Other prompts, 6 replies each (one greedy), tried what those tasks leave out. Asked in 3 ways for
a parameter that the schema does not declare, the model gave it in all 18 replies, beside the
declared one; with `"additionalProperties": false` it was left out and the call made once, in
all 18. Told to leave out a required string, it gave an empty one (12 of 12). It is weak at files
that themselves hold parameter elements: with two `<parameter=…>` it left out the last
`</parameter>` of the call in all 6 replies, and with one `<parameter name="a">` in 2 of 6, so that
the string ran on up to the token limit. The Hermes calls held these files (12 of 12, at most
with a line break added at the end).

Limitations: models of other families (Llama 3, Mistral, Falcon3) with their own call formats
are not supported — they get the Hermes format; `pattern`, `format`, `multipleOf`,
`uniqueItems` and the bounds of numbers that are not integers are not enforced.
