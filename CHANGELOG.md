# Changelog

All notable changes to this project are documented here: the headlines of each
release, each linked to its detailed notes in [docs/changelog](docs/changelog); 0.2.0
and older are in [docs/changelog/0.2.md](docs/changelog/0.2.md). The format follows
[Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added

- **[`trit agent`](docs/agent.md)** lets a model work on a project step by step: it reads and edits files and
  runs commands in containers without network, until a given check passes. In the library: `trit::agent`.
- **[`/v1/responses`](docs/server.md#responses-api)**: `trit serve` also speaks OpenAI's Responses API, streamed or
  not, with functions, JSON replies and references to earlier responses.
- **Programming tasks** for `trit eval-tasks` and `trit improve`: `python` runs the function a model
  writes in a container of its own, and `manual` asks for programs in a made-up language with a page of
  its manual, all of it or none, which measures whether a model works from documentation.
- **`trit make-tasks`** writes such tasks with right replies as supervised examples, to teach a skill that
  a model lacks.
- **GGUF files in `iq2_xxs`, `iq2_s`, `iq3_xxs` and `iq4_xs`** run directly, computing with the 2- to 4-bit
  weights as they are stored instead of refusing them.
- **[GLM-5.3-Flash](docs/architectures.md)**: hyper-connected residual streams, bounded KDA and a DSA
  indexer over groups of tokens, from GGUF (`glm5-next`) and HuggingFace checkpoints, with its
  tokenizer and its chat layout.
- **[Qwen4 MoE](docs/architectures.md)**: gated residual streams, attention over indexed groups of tokens
  and hashed n-gram embeddings read from the file, from GGUF (`qwen4exp`), with its multi-token
  prediction head (`--mtp`).
- **Split GGUF files** (`…-00001-of-00004.gguf`) open as one model from the first.
- **`--light-attention`** keeps the attention weights of a GGUF model in 3 bits, for models that memory
  slows down.
- **Library**: `TaskFamily::check` and `TaskFamily::ready` for families that need something outside of trit.

### Changed

- GGUF and HuggingFace models run with contexts beyond 32768 tokens, up to what the model allows, when
  `--ctx` asks for it; the defaults are as before. `.trit` files converted earlier keep the old limit.
- Mixture-of-experts models larger than the available memory decode 1.8 to 2.5 times faster from an NVMe
  SSD: the chosen experts are read ahead instead of by page faults (Linux, macOS).
- Experts in the codebook types are read past the page cache on Linux, while others are computed with,
  and those in the most demand stay in memory.
- **Codebook weights** (`iq2_xxs`, `iq2_s`, `iq3_xxs`, `iq4_xs`) stay in registers between unpacking and
  the product with AVX2: a decoded token computes 1.3 to 1.5 times as fast, with `iq4_xs` 6 times.
- Models larger than the available memory keep `q4_K`, `q5_K` and `q6_K` matrices as they are stored
  instead of as 8-bit copies, which leaves more memory for experts; experts in these types are read
  from the SSD when they are chosen.
- Experts that are in memory, and the shared one, are computed while others are read from the SSD.
- A decoded token of models with latent attention (MLA), delta attention (KDA) or hyper-connections
  spreads its small steps over all threads, and `iq2_xxs`, `iq2_s` and `iq3_xxs` weights are
  computed 10 to 20 % faster with AVX2, `iq2_xxs` and `iq3_xxs` 35 to 70 %.
- `q3_K` matrices are computed with as they are stored, like `q4_K`, `q5_K` and `q6_K`.
- Chosen experts and the shared one are computed together, and quantised latent attention (MLA) keeps
  its key and value map in 8 bits: GLM-5.3-Flash decodes 1.1 times as fast from an SSD.
- The experts a token is likely to choose are read while its attention is computed, and dropped experts
  leave their memory to new ones: GLM-5.3-Flash waits half as long for the SSD.
- Passes over two to four tokens, which check guesses, multiply `iq2_s`, `iq4_xs`, `q4_K` and `q5_K`
  matrices 1.2 to 1.9 times as fast with AVX2.
- Longer passes multiply `iq2`, `iq3`, `iq4_xs`, `q4_K` and `q5_K` matrices up to 1.5 times as fast
  with AVX2.
- Models a little larger than the memory no longer compute every layer's routing twice to foresee which
  experts to read, nor wake idle threads for it.
- The prediction head (`--mtp`) guesses only what it is sure of, and finds its guesses with a ternary
  sketch of the vocabulary matrix instead of all of it.
- Activations are rounded to 8 bits, and the states of linear attention updated, in AVX2 vectors.
- `f32` matrices of GGUF models that only hold bf16 values take half the memory.
- `q3_K` and `q6_K` weights are computed 1.4 times as fast by a thread with AVX2, where memory keeps up.
- The experts of a token are computed in larger pieces, `iq4_xs` factors unpacked at once, activations
  rounded by all threads, and experts chosen and looked up in memory with less work in between.

### Fixed

- The server ends its side of a connection before closing it: a client on Windows that had shut down its
  sending side could meet a reset instead of the end of the reply.
- Qwen4 conversations are laid out as its own chat template does: tool results, tool lists and reasoning
  blocks followed the one of Ternary-Bonsai 2.5.
- Guesses could change greedy replies of models with `iq2`, `iq3`, `iq4_xs` or K-quant matrices: their
  products with several tokens were rounded differently from those with one.
- Parameter counts of models with linear-attention layers (Qwen3.5, Kimi Linear) took these for full
  attention.
- A prompt cache restored for a model with a DSA indexer (GLM-5.x, DeepSeek-V3.2) lost the indexer's
  keys, so that long prompts attended to the wrong positions. Saved caches of such models are not reused.

## [0.4.0] — 2026-12-29

Convert again `.trit` files made from GGUF files of `llama` models, from BitNet b1.58 models, from
GLM-4.5 checkpoints and from Falcon3 GGUF files: older versions converted them wrongly (see Fixed and
Added). Other files keep working.

### Added

- **[Long prompts in `trit serve`][u-disconnects]**: streams carry `: prefill 1280/3686` comments
  and other replies start within a minute, so waiting clients do not time out.
- **[Error codes][u-disconnects]**: `context_length_exceeded` with a message LangChain and agents
  recognise, `invalid_api_key`, `Retry-After` with 503.
- **Library**: `Generator::set_prefill_hook` watches and cancels the processing of a prompt.
- **`trit generate --chat`** and `--system TEXT` ask the prompt as one chat message and print only the
  answer, with the reasoning on stderr (also with `--image`); the prompt may be a plain argument.
- **`trit chat`**: `/help`, messages of several lines between `"""`, `//` to send a line starting with `/`.
- **`--temperature`** is accepted for `--temp`; `inference::ChatSession::reply_while` can end a reply early.
- **`trit bench --repeat N`** prints the median, smallest and largest generation speed of N
  runs, and `--json` the same numbers as one JSON object for scripts.
- **PrismML's GGUF tensor types**: `Q2_0` in blocks of 64 and of 128, `PQ2_0`, `PTQ1_0` and the
  1-bit `Q1_0`, so the official Ternary-Bonsai and Bonsai files load. The layouts were checked
  against the published safetensors weights of the same models.
- **bitnet.cpp's `I2_S` GGUF tensors**, the only type of the official BitNet and Falcon-E GGUF files.
- **Qwen3.5 GGUF files** (`qwen35`), folded Hadamard rotations included: Ternary-Bonsai-2-2B `PQ2_0`
  runs, and tensors of the 9B and 2.5-27B files were compared with their MLX packs. The matrices
  that newer llama.cpp converters merge into one tensor are split. Text only.
- **Packed 1.58-bit HuggingFace checkpoints**: the official safetensors files of BitNet b1.58 2B4T,
  Falcon-E, Falcon3-1.58bit and Llama3-8B-1.58 convert ([details](docs/conversion.md#packed-158-bit-checkpoints)).
- **Tokenizers of Falcon3 and Falcon-E**, from `tokenizer.json` and GGUF files. For the GGUF name
  `falcon3` trit follows the model's `tokenizer.json` on purpose, not the Llama 3 pattern that
  llama.cpp uses and trit used before; convert such files again.
- **Sizes and bounds in JSON schemas**: `minItems`/`maxItems`, `minLength`/`maxLength` and the
  `minimum`/`maximum` of integers hold in tool arguments and `response_format` replies.
- **[Tool calls as XML](docs/tool-calling.md)** for Qwen3.5 and Ternary-Bonsai 27B, 2 and 2.5: prompts
  match their chat templates, and calls are held to the schema and returned as JSON arguments.
  Stop strings that are part of the format, such as `"\n"` or `"<"`, answer 400 where tools may be called.
  Following the templates has a cost, with or without tools: the replies since the previous user
  message [are computed again](docs/server.md#thinking-per-request) on the next turn (not for 2.5).
- **[Thinking per request](docs/server.md#thinking-per-request)**: `chat_template_kwargs.enable_thinking`
  and `reasoning_effort` switch the reasoning of one reply; most models keep the cached prompt.
- **`tool_choice: allowed_tools`** limits the tools that can be called without changing the prompt.
- **Chat layouts of Falcon3 and BitNet 2B4T**; `trit chat` and `trit serve` print a note when a model
  carries a chat template they do not know.

### Performance

- **Sampling with min-p and no top-k** (the rollouts of `trit improve` and `trit eval-tasks`) sorts only
  the tokens min-p can keep: 4.25 → 0.8 ms per draw from 151,669 logits. In rare cases of ties or a
  cut at the very edge, a seed draws another token than before.
- **Long prompts** on x86-64: attention over an f16/bf16 KV cache takes the queries of a prompt in
  tiles of up to 16 that widen every key and value once (AVX2, AVX-512), with bit-identical results.
  Prefill of 4096 tokens takes 1.6× less CPU time (Bonsai-1.7B with AVX-512, 1 thread, shared 4-vCPU
  Xeon VM). Models with many query heads per KV head gain less and keep the old path where tiles
  would be slower: on AVX2 from 3 heads of 64, 5 of 128 or 6 of 256 elements on.
- **AVX-512 VNNI** ternary kernels take two weight rows per register, also on CPUs without AVX-VNNI
  (Ice Lake, Zen 4), which had only the AVX2 kernels: prefill of 512 tokens takes 1.2× less CPU
  time than with AVX-VNNI and 1.3× less than with AVX2 (same setup). Results are bit-identical;
  `TRIT_ISA=avx512vnni` names them.

### Fixed

- **[Gone clients][u-disconnects]**: `trit serve` drops a request whose client left while it was
  queued or its prompt was processed; it no longer pushes other conversations out of the cache.
- **Early refusals** (401, 413) of `trit serve` reach a client that is still sending its body
  instead of a connection reset.
- **HTTP/1.0 clients** of `trit serve` get streamed replies without chunked encoding, which
  they do not know.
- **`trit convert` onto its own input**: an output that is the source (or `--tokenizer`,
  `--adapter`, `--mtp`), also through `./` or a symbolic link, rewrote it in place, so that a
  checkpoint lost its optimizer state for good; it is refused before anything is written. A
  `.trit` converted again keeps its original `source` metadata.
- **Training memory check**: LoRA on a packed model counted its weights as `f32` and a
  gradient of the frozen embedding table (Bonsai 1.7B at 1×128: 3.78 GiB estimated, 1.68 GiB
  peak resident), so small machines refused runs that fit; `train`, `finetune` and `improve`
  count the weights as they are resident, the adapters' own activations too (1.82 GiB), and
  leave out only the weights already in memory of their own (not those mapped from a file,
  whose pages count as available).
- **Resumed runs**: `--steps` is the total of the run; a checkpoint at it trains nothing with a
  note, one beyond it is an error (both exited silently). `train --resume` refuses `--preset`,
  `--config`, `--dense`, `--no-act-quant`, `--dropout`, `--ctx` and `--tokenizer`, which it
  ignored, and a run with dropout resumes bit for bit (its masks come from the seed and step).
- **Learning-rate schedule**: `--min-lr` defaults to a tenth of `--lr` (a fixed 2e-4 made the
  rate rise below it) and the default warm-up is at most a quarter of `--steps`.
- **`improve --set train.targets=q_proj,v_proj`** sets the list (it failed with a raw parse
  error); `all` adapts every projection. Names the model has no projection of are refused by
  `init` and `run` at once, not after a round's sampling.
- **Bounds**: `--vocab-size`, `--grad-accum`, `--prompt-tokens`, `--dim` and the LoRA rank are
  bounded when read, instead of panicking or exhausting memory; `finetune` refuses a `--rank`
  whose adapters do not fit in memory before it allocates them.
- **Empty special tokens**: a tokenizer file with `"specials": [""]` made encoding loop until
  memory ran out; such a file is refused when it is read.
- **BitNet b1.58 models** computed nonsense: their sub-norms were dropped without a word and the
  squared ReLU of 2B4T was replaced by SiLU. Both are computed now, from HuggingFace and GGUF files
  (`bitnet-b1.58`), and [checked on the real checkpoints](docs/models.md#bitnet-b158). Convert
  again any `.trit` file made from such a model.
  The new files have format version 6, which trit 0.3.0 and older refuse; other models keep version 5.
- **`I2_S` GGUF files of `llama` models** (Falcon-E, Falcon3-1.58bit, Llama3-8B-1.58) scale their
  activations per token, as the HuggingFace checkpoints do, and not per 128 inputs.
- **Weights that nothing reads** are reported: left-over normalisation layers, biases and RoPE
  factors are an error, other tensors a warning ([details](docs/conversion.md#weights-that-nothing-reads)).
- **Unknown activation functions** in `config.json` are an error instead of being taken for SiLU.
- **GLM-4.5** (`glm4_moe`) from HuggingFace directories weighted its experts by softmax instead of
  sigmoid scores. Convert again any `.trit` file made from one.
- **GGUF files of `llama` models** came out scrambled: llama.cpp stores the q and k rows of that
  architecture in another order, which the import now undoes. Convert again any `.trit` file made
  from such a GGUF file before this change ([details](docs/conversion.md#gguf--trit)). The official
  GGUF file of Falcon-E-1B-Instruct now has the loss of its HuggingFace checkpoint: 3.807 and 3.806
  over 1,536 tokens of trit's own docs.
- **Crafted GGUF headers**: a layer count of 2^40 no longer hangs every command, and an overflowing
  shared-expert size is an error.
- **NaN or infinite weights** are refused when they are packed to ternary, from
  HuggingFace directories, GGUF files and latent models alike, instead of wrecking the scale of their matrix.
- **Structured output**: a small schema of self-references could exhaust the server's memory;
  recursive schemas with the `$ref` first gave truncated JSON. The work per schema and per
  token is bounded now, every reply that was started can be completed, and a schema without a
  finite value answers 400.
- **Combined schemas**: keywords beside `$ref`, `anyOf` and `allOf`, and `allOf` with several
  members, were ignored; they hold together now.
- **Key order of `response_format` schemas**: the schema was shown to the model with sorted
  keys, so that `answer` came before `reasoning`; the prompt and the closed objects of the
  reply keep the order of the request now.
- **`finish_reason` of replies closed for the token limit**: a tool call or JSON reply that
  the server had to close early was reported as `tool_calls` or `stop`; it is `length` now
  (`StopReason::MaxTokens` or `ContextFull` in the library, so that `trit improve` would count
  such a constrained reply as truncated), and also when bans leave no token to go on with
  (`StopReason::Unfinished`).
- **`logit_bias` bans under a constraint**: a ban on the newline no longer keeps tool calls from
  being closed, the least `max_tokens` counts the bans, and a ban does not make every token of a
  long reply cost a new look at all that is left to write.
- **`</tool_call>` as a stop string** ends the reply after a whole call; its arguments used to end
  in `</tool_call`. One within `<tool_call>` no longer breaks required and named calls; if the model
  reasons before them, it answers 400, as does one within `</think>`.
- **`</tool_call>` in a string argument** no longer ends the call, which came back cut with the rest of it
  in `content`, streamed or not.
- **More than 128 tools** in a request: all of them can be called. Some could not, and another one was
  called without a word.
- **Bans on `_` or `{`**: strings with a `minLength` can be written without `_`, and calls and JSON with the
  merged tokens that hold a banned character (`{"`). The reply was cut short, lacked optional members or
  ended in an unfinished `<tool_call`, which is never shown now.
- **Schemas of `response_format`** are shown to the model without spaces again: 20-35% fewer prompt tokens
  than with them.
- **Closed pipes on macOS**: a print that met the closed pipe could still report a
  "Broken pipe" panic when the process was already ending from the signal; it no longer does.
- **Streaming with stop strings**: only text that a stop string really starts with is held back, not
  the length of the longest one, so replies are no longer shown (or sent) 10 bytes late.
- **`presence_penalty`, `frequency_penalty` and `logit_bias`** are applied by `trit serve`, and refused
  (400) when malformed, instead of being ignored; `--presence-penalty` and `--frequency-penalty` set the
  first two in `generate`, `chat` and `serve`.
- **Behaviour change in `trit serve`**: constraints that are not enforced (`grammar`, `json_schema`,
  `guided_*`, `structured_outputs`, and `response_format` on the text endpoints) are answered with a
  400 naming them; the reply used to ignore them with status 200.
- **Prompt of `trit generate`**: piped input is read, `-f -` too; `-p` next to `-f` and a missing or empty
  prompt are errors instead of being dropped or continued from nothing.
- **Ctrl-C in `trit chat`** stops the reply and keeps the conversation instead of ending the process
  (not on Windows); a second one ends it.
- **Input of `trit chat`**: unknown commands are reported, not sent to the model, and piped chats no
  longer print `> ` markers.

## [0.3.0] — 2026-12-20

### Added

- **[GGUF import][a-formats]** with the embedded tokenizer; a GGUF file also runs directly.
- **[Gemma 4][a-formats]**, E2B/E4B included (shared KV cache, per-layer token embeddings).
- **[DeepSeek/GLM-style MoE and latent attention (MLA)][a-formats]**, with the DSA indexer.
- **[Kimi Linear][a-formats]** (Kimi Delta Attention), from HF checkpoints and GGUF files.
- **[FP8 safetensors import][a-formats]** and the DeepSeek tokenizer chain.
- **[Optional GPU backend][a-gpu]** (`--features gpu`, wgpu) for the W2A8 projections.
- **[`trit eval-tasks`][a-eval]**: accuracy on checked arithmetic, countdown, field extraction and tool calls.
- **[`trit improve`][a-improve]**: self-improvement on machine-checked tasks behind a statistical gate and guards against drifting from the base.
- **[`trit finetune`][a-finetune]**: `--sft`, `--lora-layers`, `--targets all` and `--resume`.
- **[LoRA adapter files][a-adapters]**: `finetune --adapter-out` writes one, `--adapter` applies it.
- **[Several choices and log-probabilities in `trit serve`][a-server]**; `TRIT_CORS_ORIGIN`.
- **[Command line][a-cli]**: a model as `--tokenizer`, `trit bench --train` and `--samples`.
- **[Library][a-library]**: `inference::ChatSession`, `Generator::sample_n` and more.
- **[`scripts/bench`][a-tooling]** against llama.cpp, license texts, CI on Linux, macOS and Windows.
- **[Free compute][a-free]**: an installer, release binaries, a Kaggle/Colab notebook, a Codespaces dev container.

### Performance

The figures against llama.cpp are medians of 10 runs on a shared 4-vCPU Xeon VM ([BENCHMARKS.md](BENCHMARKS.md)).

- **[Decode][p-decode]** of Bonsai-1.7B TQ2_0: 13.76 vs 8.01 tok/s on 1 thread (1.72×), 38.77 vs 23.69 on 4 (1.64×).
- **[Prefill][p-decode]** ahead in every pair of runs: 43.84 vs 30.51 tok/s on 1 thread (1.44×), 1.33× on 2, 1.22× on 4.
- **[Prefill on several threads][p-decode]** up to 1.20× as fast: buffers reused across layers, whole-cache-line matmul tasks.
- **[Attention over an f16/bf16 KV cache][p-kernels]** widens each row once per query-head group.
- **[Samples of one prompt][p-kernels]** decode as the rows of one batch.
- **[A task's replies in `trit improve` and `trit eval-tasks`][p-improve]** decode as rows, 1.7× as fast.
- **[Block-scaled ternary products][p-kernels]** run the register-resident kernel once per tile.
- **[LoRA adapters at inference][p-kernels]** run in a parallel low-rank kernel.
- **[Streaming `.trit` export][p-conversion]**: conversion no longer holds the whole output file.
- **[LoRA input gradients][p-finetune]** on the tiled GEMM from the 2-bit codes, AVX-512 included.
- **[`--lora-layers`][p-finetune]** trains faster in less memory.

### Fixed

- **[Crafted model and tokenizer files][f-untrusted]**: wrapping sizes, absurd configs, bad merges.
- **[Training][f-training]**: diverged runs stop, failed saves are reported, LoRA targets checked.
- **[`trit train --resume`][f-training]** continues at its step and data position.
- **[LoRA alphas must be finite][f-training]**, given with `--alpha` or stored in a file.
- **[`trit finetune --resume`][f-training]** builds the adapters from the checkpoint's own tensors.
- **[Ternary-Bonsai answers outside the reasoning][f-reasoning]** by default; tool calls work.
- **[Tool calls][f-reasoning]** in the reasoning; forced calls or JSON with a small `max_tokens`.
- **[Generation][f-reasoning]** after an invalid byte, with huge `-n` values or tiny temperatures.
- **[`chat`, `perplexity`, `tokenizer`, `tokenize`, `info`, `convert`][f-cli]**; closed pipes.
- **[Checkpoints export to `.trit` as they compute][f-cli]**, with or without a baked adapter.
- **[Server][f-server]**: startup checks, idle and half-closing clients, legacy `functions`.
- **[GPU products from several threads][f-gpu]** on one device.
- **[Library bounds checks][f-library]** and `Tokenizer::token_id`.
- **[Windows and macOS][f-platforms]**: the real RAM in memory checks, Windows paths, macOS pipes.
- **[Memory checks in containers][f-containers]** keep within the cgroup's memory limit.

### Changed

- **[The package is named `tritlm`][c-packaging]** (binary and library: `trit`); Rust 1.91 or newer.
- **[CLI flags are checked before loading][c-cli]**; `generate`'s template flags need `--image`.
- **[`trit train --ctx` and `--dropout` are checked as they are parsed][c-cli]**.
- **[Each epoch is shuffled with a seed of its own][c-training]**: epochs after the first change.
- **[Server requests with wrongly typed or out-of-range fields get 400][c-server]**.
- **[The repetition penalty applies once per distinct token][c-server]**.
- **[Errors name the file at fault][c-errors]**.
- **[Configuration errors name their file][c-errors]**, and `trit info` stops at them.
- **[Library API][c-library]**: `Trainer::fit` returns `Result<()>`, a new `Optimizer::set_steps`.

[u-disconnects]: docs/server.md#disconnects-and-long-prompts
[a-formats]: docs/changelog/0.3-added.md#model-formats-and-architectures
[a-gpu]: docs/changelog/0.3-added.md#gpu-backend
[a-eval]: docs/changelog/0.3-added.md#evaluation
[a-improve]: docs/changelog/0.3-added.md#self-improvement
[a-finetune]: docs/changelog/0.3-added.md#fine-tuning
[a-adapters]: docs/changelog/0.3-added.md#lora-adapter-files
[a-server]: docs/changelog/0.3-added.md#server
[a-cli]: docs/changelog/0.3-added.md#command-line
[a-library]: docs/changelog/0.3-added.md#library
[a-tooling]: docs/changelog/0.3-added.md#benchmarks-licenses-and-ci
[a-free]: docs/changelog/0.3-added.md#free-compute-and-releases
[p-decode]: docs/changelog/0.3-performance.md#decode-and-prefill
[p-kernels]: docs/changelog/0.3-performance.md#inference-kernels
[p-improve]: docs/changelog/0.3-performance.md#self-improvement
[p-conversion]: docs/changelog/0.3-performance.md#conversion
[p-finetune]: docs/changelog/0.3-performance.md#fine-tuning
[f-untrusted]: docs/changelog/0.3-fixed.md#untrusted-files
[f-training]: docs/changelog/0.3-fixed.md#training
[f-reasoning]: docs/changelog/0.3-fixed.md#reasoning-tool-calls-and-generation
[f-cli]: docs/changelog/0.3-fixed.md#command-line
[f-server]: docs/changelog/0.3-fixed.md#server
[f-gpu]: docs/changelog/0.3-fixed.md#gpu
[f-library]: docs/changelog/0.3-fixed.md#library
[f-platforms]: docs/changelog/0.3-fixed.md#windows-and-macos
[f-containers]: docs/changelog/0.3-fixed.md#containers
[c-packaging]: docs/changelog/0.3-changed.md#packaging-and-source
[c-cli]: docs/changelog/0.3-changed.md#command-line
[c-training]: docs/changelog/0.3-changed.md#training
[c-server]: docs/changelog/0.3-changed.md#server-and-sampling
[c-errors]: docs/changelog/0.3-changed.md#errors
[c-library]: docs/changelog/0.3-changed.md#library-api

[Unreleased]: https://github.com/redstone-md/trit.rs/compare/v0.4.0...main
[0.4.0]: https://github.com/redstone-md/trit.rs/releases/tag/v0.4.0
[0.3.0]: https://github.com/redstone-md/trit.rs/releases/tag/v0.3.0
