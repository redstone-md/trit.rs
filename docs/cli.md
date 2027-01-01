# Command line

*[Русская версия](ru/cli.md) · [README](../README.md)*

The `trit` binary covers the whole workflow: train a tokenizer and a ternary model from
scratch, fine-tune with LoRA, convert models, and run them in the terminal, in chat or
behind an HTTP server. This page walks through the commands in the order a project uses
them; `trit <command> --help` lists every flag.

| Command | What it does | More |
|---|---|---|
| `tokenizer`, `tokenize` | train a tokenizer on text files; encode text into a token stream | [Data](#data) |
| `train` | train a ternary transformer from scratch, or resume a checkpoint | [Training from scratch](#training-from-scratch) |
| `plan` | find the largest model that can be trained in a memory budget | [How much can be trained](how-it-works.md#how-much-can-be-trained) |
| `finetune` | train LoRA adapters on frozen ternary weights | [Fine-tuning and evaluation](training.md) |
| `eval-tasks` | measure accuracy on machine-checked tasks (pass@1, pass@k, maj@k) | [Fine-tuning and evaluation](training.md) |
| `make-tasks` | write machine-checked tasks with right replies, to fine-tune on | [Fine-tuning and evaluation](training.md) |
| `improve` | improve a model on machine-checked tasks: rounds of verified samples, a fresh LoRA adapter and a statistical gate | [Self-improvement](improve.md) |
| `convert` | GGUF, HuggingFace directories and checkpoints to `.trit` (the last two also to a training checkpoint), `.trit` to `.trit` | [Converting models](conversion.md) |
| `generate` (alias `run`), `chat` | generate text from a prompt (and images); interactive chat | [Generation](#generation-chat-and-perplexity), [Images](vision.md) |
| `serve` | serve completions over HTTP (OpenAI-compatible subset) | [Server](server.md) |
| `agent` | let a model work on a project with tools, step by step | [The agent](agent.md) |
| `perplexity` | measure perplexity on a token file or a text file | [Generation](#generation-chat-and-perplexity) |
| `info`, `bench` | inspect a model file; benchmark kernels and generation | [Inspecting and benchmarking](#inspecting-and-benchmarking) |

## Data

Train a tokenizer and prepare data:

```bash
trit tokenizer -i corpus/ -o tok.json --vocab-size 4096
trit tokenize -i corpus/ -o data.bin --tokenizer tok.json
```

Files named with `-i` are always read; directories are searched for `.txt`, `.md`, `.text`,
`.csv`, `.json` and `.jsonl` files (hidden entries are skipped). `--tokenizer` also takes a
model (`.trit`, GGUF, checkpoint, HuggingFace directory) whose tokenizer to use.
`--vocab-size` is at most 2^24 (16777216); a tokenizer file with an empty special token is
refused.

## Training from scratch

Train a ternary model from scratch (the checkpoint and `model.trit` appear in `runs/tiny`),
then continue training from the saved step and the next unseen batch:

```bash
trit train -d data.bin --tokenizer tok.json --preset tiny --seq-len 256 -b 16 --steps 2000 -o runs/tiny
trit train -d data.bin --resume runs/tiny/checkpoint.safetensors --steps 4000 -o runs/tiny
```

`--steps` is the total of the run: the second command trains steps 2001 to 4000. A
checkpoint already at `--steps` trains nothing (a note says so, and the checkpoint and
`model.trit` are saved again), one beyond it is refused. A resumed run keeps the model of its
checkpoint, so `--preset`, `--config`, `--tokenizer`, `--ctx`, `--dense`, `--no-act-quant` and
`--dropout` cannot be given with `--resume`. With dropout, the masks of every step are drawn
from `--seed` and the step, so a resumed run trains exactly as an uninterrupted one.

The learning rate warms up over `--warmup` steps (default 100, at most a quarter of
`--steps`; an explicit value that is not below `--steps` gets a warning), then decays along a
cosine from `--lr` to `--min-lr` (default a tenth of `--lr`; an explicit one above `--lr` is
refused). `--grad-accum` takes 1 to 4096 micro-batches per step.

`--config cfg.json` takes the model configuration from a file instead of `--preset` (such as
the `config` that `trit info` prints). `--ctx` (1 to 1048576 positions) and `--dropout` (at
least 0, below 1) are checked as they are parsed, and an invalid configuration, in a
`--config` file or stored in a model, checkpoint, GGUF file or HuggingFace `config.json`, is
reported with the name of the file.

Find the largest model that can be trained in a memory budget (the peak-memory formula of a
training step is checked against allocator measurements to within 1–2%; the formula and
typical budgets: [How much can be trained](how-it-works.md#how-much-can-be-trained)):

```bash
trit plan --memory 11GiB -b 1 --seq-len 1024
```

`train` and `finetune` check the same formula before the first step: the optimizer state,
activations and gradients must fit in the memory available once the model is loaded, together
with weights mapped from a file, whose pages the system counts as available. A packed base
counts as it is resident, its frozen embedding table gets no gradient, and every adapted
projection keeps three more outputs (LoRA rank 8 on q/k/v/o_proj of Bonsai 1.7B, batch 1×128:
1.38 GiB estimated beyond the weights, 1.15 GiB allocated at the peak of a step). With a
`--rank` above 64 `finetune` first checks that such adapters fit at all, before it allocates
them, for which it loads the model twice.

A step whose gradient norm is not finite is skipped, and a run fails after 20 of them in a
row: see [Trainer gradient skips](operations.md#trainer-gradient-skips). To train from Rust
instead of the command line, see [Library](library.md).

## Generation, chat and perplexity

```bash
trit generate -m runs/tiny/model.trit -p "Once upon a time" -n 200 --temp 0.8 --top-k 40 --top-p 0.95
trit chat -m runs/tiny/model.trit --system "You are a helpful assistant."
trit perplexity -m runs/tiny/model.trit -d data.bin
trit perplexity -m runs/tiny/model.trit --text valid.txt
```

`generate` continues the prompt as text, which it prints first. The prompt is one of: `-p TEXT`,
the same text as a plain argument, `-f FILE` (`-f -` is standard input), or, with none of them,
whatever is piped in, less its last line end. An empty file or input, or no prompt at a
terminal, is an error; `-p ""` asks for text from nothing.

To ask a question instead, use `--chat` (or `--system TEXT`, which implies it): the prompt
becomes the one message of a chat, laid out by the chat template flags (`--template`,
`--no-think`, …). Only the answer goes to standard output: the prompt is not repeated, and
the reasoning of models that reason goes to standard error without its markers. With
`--ignore-eos` the model goes on after the end of its answer.

```bash
trit generate -m bonsai.trit --chat --no-think "What is the capital of France?"
git diff | trit generate -m bonsai.trit --system "Summarise the diff." -n 200
```

`--temp` (or `--temperature`), `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`,
`--presence-penalty` and `--frequency-penalty` set the sampling. The three penalties look at the
last `--repeat-last-n` tokens (64), the prompt's included; see [Server](server.md) for what
each does.

`chat` reads one message per line, so **pasted text of several lines is sent line by line**;
to send it as one message, type `"""` on a line of its own, paste, and close it with another
such line. Quotes that are indented or follow text, as in the docstrings of Python code, do not
close it; an unindented line of `"""` alone does. A block that starts with text right after the
quotes (`"""first line`) ends at the first line that ends with `"""`. A line that is a single
word after a slash is a command: `/help`, `/reset`, `/image <path>`, `/exit` (or `/quit`). An
unknown one is reported and not sent; `//` sends a line starting with `/`, and paths such as
`/etc/hosts` are ordinary messages. The `> ` markers appear only when both input and output are
a terminal; piped, the output is the replies, each ended by a line end.

Ctrl-C during a reply stops it, and the conversation goes on from what was written; while the
prompt is still being processed it counts at the first piece of the reply. A second Ctrl-C, or
one while no reply is written, ends the chat. On Windows every Ctrl-C ends the chat.

The KV cache is stored in f16 by default (where the 16-bit kernels are vectorised: x86-64
with AVX2, FMA and F16C, or AArch64); `--cache-type f32|bf16|f16` changes it for
`generate`, `chat`, `serve`, `bench` and `eval-tasks`. Speculative decoding (`--draft`,
`--mtp`, `--lookup`) is described in [Speculative decoding](speculative.md), images
(`--image`) in [Images](vision.md).

## Serving

Serve over HTTP (OpenAI-compatible subset, see [Server](server.md)):

```bash
trit serve -m runs/tiny/model.trit --port 8080
```

Before exposing it beyond localhost, read [Server exposure](operations.md#server-exposure).

## Fine-tuning with LoRA

LoRA on top of frozen ternary weights (the base can be a `.trit` file, a GGUF file, a
checkpoint or a HuggingFace directory; supervised examples, layer ranges, resuming and
evaluation: [Fine-tuning and evaluation](training.md)); `--adapter-out`
saves the adapter alone, which `--adapter` applies to the model it was trained on:

```bash
trit finetune -m model.trit -d data.bin --rank 8 --alpha 16 --targets q_proj,v_proj --steps 500 -o runs/lora
trit eval-tasks -m runs/lora/model.trit --family arith:2x2-4x3 --n 50
trit finetune -m model.trit -d data.bin --targets all --steps 500 --adapter-out lora.safetensors
trit generate -m model.trit --adapter lora.safetensors -p "Once upon a time"
```

`trit improve` trains such adapters on the model's own verified replies to machine-checked
tasks and keeps one only when a statistical gate accepts it
([Self-improvement](improve.md)):

```bash
trit improve init -m model.trit --family arith:3x2-4x3 -o runs/arith
trit improve run runs/arith --rounds 3
trit improve eval runs/arith --set final
```

## Inspecting and benchmarking

Model information and a kernel/generation benchmark; the global `-t N` flag sets the
number of threads:

```bash
trit info model.trit --tensors
trit bench --preset small
trit bench -m model.trit --no-kernels --repeat 5 --json
```

One generation varies with the load of the machine: `--repeat N` generates N times and prints
the median, smallest and largest speed, and `--json` prints them as one JSON object on
standard output (the rest of the report goes to standard error). `--dim` (the size of the
kernel matrices) must be at least 1 and fit in the available memory; `--prompt-tokens` is at
most 1048576.

Speed against llama.cpp is measured with a script rather than quoted: see
[BENCHMARKS.md](../BENCHMARKS.md).

Every command but `trit serve` ends quietly when the reader of its output goes away
(`trit generate ... | head`): see [Closed pipes](operations.md#closed-pipes).
