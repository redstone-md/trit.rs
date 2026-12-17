# Fine-tuning and evaluation

`trit finetune` trains LoRA adapters on frozen weights (mixture-of-experts models are
inference only). `-d data.bin` learns every token of a token stream; `--sft data.jsonl`
learns only the completions of supervised examples, one JSON object per line:

```json
{"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]}
{"prompt": "Q: 2+2?\nA:", "completion": " 4\n"}
{"prompt_ids": [101, 102, 103], "completion_ids": [104, 2]}
```

`messages` (with optional `tools`) is an OpenAI chat laid out with the chat template —
`--template`, `--no-think`, `--user-prefix`, `--assistant-prefix`, which apply only with
`--sft` — whose last message is the assistant reply to learn, up to its end-of-turn marker.
Where the template pre-fills an open `<think>` (ChatML models whose tokenizer knows it,
unless `--no-think` is given or the model's own chat template pre-fills an empty block),
the reply must carry its reasoning (`reasoning_content` or `reasoning`, or a
`<think>…</think>` block in its content); for replies without reasoning, pass `--no-think`.
`prompt`/`completion` text is encoded as it is, with nothing added (an empty prompt starts
from the end-of-text token); token ids are taken as they are. Examples longer than
`--seq-len` + 1 tokens are skipped, the last `--val-fraction` of them is held out, and each
is used once per epoch.

```bash
trit finetune -m model.trit --sft train.jsonl --targets all --lora-layers 14.. --steps 500 -o runs/lora
trit finetune -m model.trit --sft train.jsonl --resume runs/lora/checkpoint.safetensors --steps 1000 -o runs/lora
```

`--targets` names the projections to adapt (default `q_proj,k_proj,v_proj,o_proj`, `all`
for every one; an unknown name is an error listing the model's projections).
`--lora-layers` adapts a range of decoder layers (`14..`, the upper half of a 28-layer
model such as Bonsai-1.7B; `..8`, `4..12`, `3`; the end is exclusive, and a range that
selects no layer of the model is an error), and back-propagation stops below it, so upper
ranges train faster in less memory. `checkpoint.safetensors` is written every
`--save-every` steps and at the end, `model.trit` (base and adapters) at the end. With a
packed base (anything but a training checkpoint) the checkpoint holds only the adapters,
the optimizer state, the step and the data position; `--resume` continues such a run on the
same base and data, with the rank, alpha, targets and layer range of the checkpoint
(`--rank`, `--alpha`, `--targets` and `--lora-layers` cannot be given with it).

`trit eval-tasks` measures accuracy on generated, machine-checked tasks. `arith` asks for
the product of two integers at levels `2x1`, `2x2`, `3x2`, `3x3`, `4x3`, `4x4`, `5x4` and
`5x5` (digits per factor), selected as `arith` (all), `arith:4x3`, `arith:2x2-4x3` or
`arith:2x2+4x3`. Each task (`--n`, 100 per level) is answered greedily and with `--samples`
seeded samples (4, at `--temp 0.7`); the tasks and the samples' seeds derive from `--seed`,
so the same command gives the same replies, verdicts and metrics (only the timings differ).
A reply passes only if its last line is `Answer: <integer>` (thousands may be grouped:
`1,601,250`) with nothing after it and the marker appears nowhere else; replies cut at
`--max-new` (384 tokens) fail. Per level the table shows greedy pass@1, the per-sample pass
rate, the shares of well-formed, leniently right (last integer) and cut replies, mean reply
tokens, pass@k (the unbiased estimate) and maj@k (the share of tasks whose majority answer
among the first k samples is right), for k = 2, 4, 8, … below `--samples` and `--samples`
itself (no such columns with fewer than 2 samples). With the ChatML layout, models whose
tokenizer knows `<think>` answer after a pre-filled empty reasoning block; `--think`
pre-fills an open one so they reason first, except for models whose own chat template
always pre-fills an empty block (Ternary-Bonsai). `--json` saves every reply with its
tokens and verdict.
