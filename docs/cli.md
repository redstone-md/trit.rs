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
| `improve` | improve a model on machine-checked tasks: rounds of verified samples, a fresh LoRA adapter and a statistical gate | [Self-improvement](training.md#self-improvement-on-machine-checked-tasks) |
| `convert` | GGUF, HuggingFace directories and checkpoints to `.trit` (the last two also to a training checkpoint), `.trit` to `.trit` | [Converting models](conversion.md) |
| `generate` (alias `run`), `chat` | generate text from a prompt (and images); interactive chat | [Generation](#generation-chat-and-perplexity), [Images](vision.md) |
| `serve` | serve completions over HTTP (OpenAI-compatible subset) | [Server](server.md) |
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

## Training from scratch

Train a ternary model from scratch (the checkpoint and `model.trit` appear in `runs/tiny`),
then continue training from the saved step and the next unseen batch:

```bash
trit train -d data.bin --tokenizer tok.json --preset tiny --seq-len 256 -b 16 --steps 2000 -o runs/tiny
trit train -d data.bin --resume runs/tiny/checkpoint.safetensors --steps 4000 -o runs/tiny
```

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
([Self-improvement](training.md#self-improvement-on-machine-checked-tasks)):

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
```

Speed against llama.cpp is measured with a script rather than quoted: see
[BENCHMARKS.md](../BENCHMARKS.md).

Every command but `trit serve` ends quietly when the reader of its output goes away
(`trit generate ... | head`): see [Closed pipes](operations.md#closed-pipes).
