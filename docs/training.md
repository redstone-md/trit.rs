# Fine-tuning and evaluation

*[Русская версия](ru/training.md) · [README](../README.md)*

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
(`--rank`, `--alpha`, `--targets` and `--lora-layers` cannot be given with it). It builds
the adapters from the checkpoint's own tensors, in place of any adapters the base stores,
so a run started with [`--adapter`](#adapter-files) on such a base resumes on it too; on
another base the checkpoint is refused (`... was fine-tuned on another base model (its
weights or configuration differ from this one); resume it on the model it was trained on`).
`--alpha` takes a finite number (negative ones too); a model, checkpoint or adapter file
whose stored alpha is not finite is refused, with an error that names the file.

Shuffled data is ordered anew in every epoch, by a seed derived from `--seed` and the epoch
(in `trit train` too), so a resumed run takes the batches of the uninterrupted one in any
epoch. Development versions of trit shuffled the epochs after the first in another order: a
checkpoint they saved past its first epoch resumes with a warning that its data restarts
from the beginning.

`--steps` is the total of a run, a resumed one included: the second command above trains
steps 501 to 1000. A checkpoint already at `--steps` trains nothing (a note says so, and the
run saves and exports again), one beyond it is refused. Before the first step a run checks
that the optimizer state, activations and gradients fit in the memory available once the
model is loaded, together with the weights mapped from a `.trit` or GGUF file, whose pages
the system counts as available; the frozen embedding table of a packed base gets no
gradient. The schedule and its defaults: [Training from
scratch](cli.md#training-from-scratch).

`trit eval-tasks` measures accuracy on generated, machine-checked tasks. `arith` asks for
the product of two integers at levels `2x1`, `2x2`, `3x2`, `3x3`, `4x3`, `4x4`, `5x4` and
`5x5` (digits per factor), selected as `arith` (all), `arith:4x3`, `arith:2x2-4x3` or
`arith:2x2+4x3`; `repeat` asks to write back a string of random digits, which must be the
whole reply, a level per length from `repeat:1` to `repeat:12` (a toy family that small
models learn in seconds, on which the tests of [`trit improve`](improve.md) run);
`countdown` asks for an expression that makes a target from 2 to 4 given numbers, each used
once (`countdown:2` to `countdown:4`); `extract` asks for the fields of a short note as a
JSON object (`extract:json2` to `json6`) or as a call of an offered tool (`extract:call2` to
`call6`); `python` asks for a function, which is run in a container (`python:1` to
`python:4` steps), and `manual` for a program in a made-up language with a page of its
manual, all of it or none ([both](improve.md#task-families-and-levels)). Each task (`--n`, 100 per level) is answered greedily and with `--samples` seeded
samples (4, at `--temp 0.7`), its replies decoded together (`TRIT_ROWS=off`: one after
another, the same replies, more slowly); the tasks and the samples' seeds derive from
`--seed`, so the same command gives the same replies, verdicts and metrics (only the timings
differ). An `arith` reply passes only if its last line is `Answer: <integer>` (thousands may
be grouped: `1,601,250`) with nothing after it and the marker appears nowhere else, a
`countdown` reply's last line is `Answer:` and the expression, and an `extract` reply is the
object or the call alone; replies cut at `--max-new` (384 tokens) fail. Per level the table
shows greedy pass@1, the per-sample pass rate, the shares of well-formed, leniently right (a
looser reading: the last integer of an `arith` reply, the last expression of a `countdown`
one, the last JSON object of an `extract` one) and cut replies, mean reply tokens, pass@k
(the unbiased estimate) and maj@k (the share of tasks whose majority answer among the first
k samples is right), for k = 2, 4, 8, … below `--samples` and `--samples` itself (no such
columns with fewer than 2 samples). With the ChatML layout, models whose tokenizer knows
`<think>` answer after a pre-filled empty reasoning block; `--think` pre-fills an open one
so they reason first, except for models whose own chat template always pre-fills an empty
block (Ternary-Bonsai). `--json` saves every reply with its tokens and verdict.

`trit make-tasks` writes such tasks with right replies (the families' reference replies) as
supervised examples, for a skill the model lacks: where it hardly ever answers right,
[`trit improve`](improve.md) has nothing to learn from. Take another `--seed` than the
evaluation's. The replies are bare (an `arith` one is only its `Answer:` line, without the
work), so they suit families whose replies need no reasoning, such as `manual`, `python` and
`extract`:

```bash
trit make-tasks --family manual:page1-page3 --n 200 --seed 1 -o manual.jsonl
trit finetune -m model.trit --sft manual.jsonl --seq-len 2048 -b 1 --grad-accum 8 --steps 75 --lr 3e-4 --targets all --rank 16 --adapter-out manual.safetensors
trit eval-tasks -m model.trit --adapter manual.safetensors --family manual --seed 0
```

## Adapter files

`--adapter-out FILE` saves the trained adapter alone, every `--save-every` steps and at the
end, instead of the checkpoint and `model.trit` of `-o` (the two cannot be combined). An
adapter file is a safetensors file of the `lora_a`/`lora_b` tensors, stored as f16, with
metadata holding its format (`trit-lora`, version 2), the LoRA settings and the base
fingerprint of the model it was trained on. It takes megabytes where the model takes
hundreds: rank 16 on every projection of Ternary-Bonsai-1.7B is 17.4 M values, 33 MiB. Its
directory is created and the path checked before the first step, so a path that cannot be
written (a directory, for one) fails at once rather than after the training.

```bash
trit finetune -m model.trit --sft train.jsonl --targets all --rank 16 --steps 500 --adapter-out lora/chat.safetensors
trit chat -m model.trit --adapter lora/chat.safetensors
trit finetune -m model.trit --sft more.jsonl --adapter lora/chat.safetensors --steps 200 --adapter-out lora/chat2.safetensors
```

`--adapter FILE` applies an adapter as the model loads, in `generate`, `chat`, `serve`,
`perplexity`, `eval-tasks` and `bench` (which reports the speed with it), and `trit convert`
stores it in its output (see [LoRA adapters on converted
models](models.md#lora-adapters-on-converted-models)). It replaces the adapters the model
stores, if any. The base fingerprint hashes the configuration and samples of the values
every weight computes with, leaving out the LoRA tensors, the vision tower and the
multi-token prediction head (`trit finetune` loads a model without its vision tower, and the
adapters it trains apply to the whole model). So an adapter applies to the model it was
trained on and to lossless conversions of it; any other model refuses it and names the way
out:

```
error: configuration error: adapter lora/chat.safetensors was trained on another base model, or on a conversion of this one that changes its weights (base fingerprint b020eedd803a384a, this model a56249e8d403cba4): apply it to the model it was trained on or a lossless conversion of it, or bake it into that model with `trit convert <that model> out.trit --adapter lora/chat.safetensors`
```

Adapter files of development versions of trit, which have no format version, are refused
with a request to train them again.

With `trit finetune`, `--adapter FILE` trains the adapter further, in its own settings
(`--rank`, `--alpha`, `--targets` and `--lora-layers` cannot be given with it, nor
`--resume`, whose checkpoint holds the adapters to train): a new run, with a fresh
optimizer, learning-rate schedule and data position, that saves to `--adapter-out` or, as
a checkpoint and a model, to `-o`. A run resumed from its checkpoint can also save its
adapter alone with `--adapter-out`.

An adapter is not merged into the ternary weights: its update `scale · (x Aᵀ) Bᵀ` is added
to the output of the projection by a kernel that spreads both small products over the
threads (the matrix kernels would leave them to one core in one-token decoding), the updates
of the projections that share an input (q/k/v, gate/up) in the same two parallel loops.
Applied at load time to a `.trit` model, an adapter computes bit for bit what the model with
the adapter baked in by `trit convert --adapter` computes, when the conversion keeps the
values of the base and of the adapter at the width of the base's dense values:
`--dense-dtype` f16 (the default) for a base with f16 or bf16 dense values, f32 for one with
f32 values. `--dense-dtype bf16` rounds the adapter's f16 values, and f32 storage keeps
16-bit values but computes with other kernels, which can change the last bits.

## Self-improvement on machine-checked tasks

`trit improve` trains adapters on the model's own replies to these tasks, those a verifier
accepts, and keeps an adapter only when a statistical gate on held-out tasks says the model
got better; the loop, the task sets, the gate, the run directory and a real run are in
[Self-improvement](improve.md):

```bash
trit improve init -m model.trit --family arith:3x2-4x3 -o runs/arith --guard-text general.txt
trit improve run runs/arith --rounds 3
trit improve eval runs/arith --set final
trit chat -m model.trit --adapter runs/arith/best/adapter.safetensors
```
