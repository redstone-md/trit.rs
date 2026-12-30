# Self-improvement

*[Русская версия](ru/improve.md) · [README](../README.md)*

`trit improve` makes a model better at tasks whose answers a program can check, using
nothing but the model itself: it lets the model answer such tasks, keeps the replies a
verifier accepts, trains a LoRA adapter on them and keeps the adapter only if a statistical
test on tasks it never saw says the model got better. This is verified expert iteration
(rejection-sampling fine-tuning): the model learns from its own right answers, and every
step is checked by machine.

It helps where a model is right *sometimes*: a level whose greedy answer is often wrong but
which a few samples often solve (pass@4 well above greedy pass@1) holds right replies to
learn from, and training on them can make the greedy answer right more often. It cannot
teach what the model never gets right, it brings no new knowledge, and it only works on
tasks a verifier checks: the built-in families are listed
[below](#task-families-and-levels).

## The loop

A run lives in a directory. `init` evaluates the base model once; each round of `run` then
goes through these steps, each of which leaves a file behind:

```
init      base model ── gate set, greedy + 4 samples ──► base_eval.json (go / no-go per family)
          base model ── anchor prompts, sampled ──► anchors.jsonl

round r   incumbent ── samples tasks the curriculum picks ──► rollouts.jsonl
          verifier ── keeps right replies, + replay, + base replies to anchors ──► train.jsonl
          frozen base + a fresh LoRA adapter ── trained on them ──► adapter.safetensors
          candidate vs incumbent on the gate set: McNemar test + guards ──► gate.json
          candidate vs incumbent on a fresh confirm set ──► confirm.json
          accepted (the candidate becomes the incumbent, `best` points to it) or rejected
          ──► a line of rounds.jsonl
```

1. **Sample.** The incumbent (the base model, or the last accepted adapter) answers
   `sampling.tasks` (192) training tasks with `sampling.samples` (4) samples each, at
   temperature 0.7 (top-p 0.95, min-p 0.05), at most `sampling.max_new_tokens` (384) tokens
   per reply.
2. **Verify and select.** The verifier checks every sample. Up to `select.per_task` (2)
   distinct right replies per task are kept, chosen at random, as the token ids that were
   generated; a task every sample solved gives one, a task no sample solved none. Examples
   of earlier accepted rounds are mixed in, at most `replay.fraction` (30%) of the mix,
   those of levels the incumbent now does worse on first, then base replies to anchor
   prompts, at most `replay.distil` (10%) of it ([Anchors](improve-anchors.md)).
3. **Train.** A fresh adapter (rank 16, alpha 32, on the attention and MLP projections of
   every layer) is trained on the frozen base model, learning only the replies: AdamW at
   3·10⁻⁴ falling to 3·10⁻⁵ on a cosine, 8 examples per step, 1 pass over the examples (2
   below 150 examples). Every round starts from the base model; what earlier rounds learnt
   carries over through their replayed examples and the incumbent's samples, not through
   their weights.
4. **Gate.** The candidate answers the gate set greedily, and is compared with the
   incumbent's answers to the same tasks ([The gate](#the-gate)).
5. **Confirm.** A candidate that passes the gate answers the round's fresh confirm set, as
   does the incumbent; it must solve more of it.
6. **Record.** The round becomes a line of `rounds.jsonl`. An accepted adapter becomes the
   incumbent and `best` points to its round.

The **curriculum** picks the levels a round samples: it estimates each level's per-sample
accuracy from the base evaluation's samples and every round's, older rounds counting half as
much at each round, and trains on the levels from 20% to 80% (`curriculum.low`,
`curriculum.high`), or on the closest one when none is within. The tasks of a round are
split evenly over the families, then over their levels. Only families that qualify take part
(judged on the base evaluation, by the go criteria the run has now).

The run stops after `schedule.rounds` rounds (3; `--rounds`), or after `schedule.patience`
(2) rejected rounds in a row. A round whose samples hold no right reply, or whose training
diverged (a loss or adapter weight that is not finite, during training or on a few of its
examples after the last step), is rejected without a gate.

## Task families and levels

Tasks are generated from a seed and checked by a deterministic verifier. The families are
those of [`trit eval-tasks`](training.md):

| Family | Levels | The task | Passes when |
|---|---|---|---|
| `arith` | `2x1`, `2x2`, `3x2`, `3x3`, `4x3`, `4x4`, `5x4`, `5x5` (digits of the two factors) | `What is 618 * 72? Think step by step briefly, then give the final answer on the last line as 'Answer: <number>'.` | the last line is `Answer:` and the product (thousands may be grouped: `1,601,250`), with nothing after it, and the marker appears nowhere else |
| `repeat` | `1` to `12` (digits) | `Repeat exactly: 30418` | the reply is the digits alone (surrounding whitespace aside) |
| `countdown` | `2` to `4` (how many numbers: 2 from 1–100 with a target from 10 to 200, 3 or 4 from 1–25 with a target from 10 to 100) | `Write an expression that equals 43 using each of the numbers 6, 15, 22 exactly once, with +, -, *, / and parentheses. Think step by step briefly. The last line of your reply must be 'Answer: ' followed by the expression alone, in plain text: no bold, no result, no period.` | the last line is `Answer:` and an expression that uses every given number exactly once, with `+ - * /` (also `−`, `×`, `÷`) and parentheses, and equals the target exactly (fractions along the way are fine); it may be followed by `= <number>`, which must then be the target; the marker appears nowhere else |
| `extract` | `json2`, `json3`, `json4`, `json6` (a JSON object of 2 to 6 fields), `call2`, `call3`, `call4`, `call6` (a tool call with as many arguments), with more distractors and freer wording at each level | `Extract these fields from the note below and reply with only a JSON object:` then the fields with their types and descriptions, then the note (at `call` levels the tool is offered instead) | the reply is that object alone (a fence around it is fine), or one `<tool_call>` of the offered tool alone; it has exactly the asked keys, of the asked types; every value equals the note's (text ignoring case and spacing, codes ignoring case, numbers by value, dates as `YYYY-MM-DD`, times as `HH:MM`, `null` for what the note does not give); a call after reasoning comes after `</think>` |
| `python` | `1` to `4` (steps) | `Write a Python function `solve(xs)` that takes a list of integers and does this, in order:` then the steps, one per line (`keep only the even numbers`, `square every number`, maybe at last `return the sum of the numbers`), then an example | the reply holds one Markdown code block, whose `solve` gives the right result for each of 8 lists, whatever it looks like |
| `manual` | `page1` to `page3`, `book1` to `book3`, `bare2` (steps) | the same steps, to be written in a language made up for the task: its manual stands before the question, a page of it (`page`), all of it (`book`) or none (`bare`) | the reply holds one Markdown code block, a program of that language that gives the right result for each of 8 lists |

`--family` names one or more families, separated by commas, each with its levels: `arith`
(all of them), `arith:4x3` (levels by name or number), `arith:2x2-4x3` (a range),
`arith:2x2+4x3` (a union), `repeat:3`; for example `--family arith:3x2-4x3,repeat:6+8`. A
family is named once (join its levels with `+`); `extract` levels go by name only, the JSON
ones first, so `extract:json2-json6` and `extract:call2-call6` each select one form. `repeat`
is a toy that small models learn in seconds: the end-to-end tests improve a tiny model on
it. Every `countdown` task has a solution, which the generator builds before it picks the
target. On Bonsai 1.7B its greedy pass@1 is at most 10% at every level, yet each level meets
the go criteria of `init` (below): 4 samples solve far more, pass@4 being 15 to 60 points
higher. `extract` notes mix the asked values with distractors that the field descriptions
rule out, and `call` levels offer the tool as `trit serve` offers a request's `tools`, so
what they teach carries over. Replies that search take more tokens: for `countdown`, give
`init` `--set sampling.max_new_tokens=768`. Replies cut at the reply budget fail, and a reply
is well-formed when it has the expected shape, right or not (a last line `Answer:` with an
integer, or with an expression and any `= <number>` after it, digits alone, one JSON object
or tool call with the asked keys and types): the gate watches that share too.

`python` replies are run, each in a new container without network, writable files or
privileges, with at most 256 MB, 32 processes and 5 seconds of processor time; the expected
results stay outside. This needs `docker` and its image (`docker pull python:3-alpine`), or
another engine with the same command line: `TRIT_SANDBOX=podman`, `TRIT_SANDBOX_IMAGE` for
the image. Where no container starts, the commands stop before they load the model. A
container is as strong as the kernel it shares: give models you do not trust a machine of
their own.

`manual` measures whether a model works from documentation. The words and the syntax of the
language are drawn anew for every task, so nothing can be known beforehand, and an
interpreter built into trit runs the programs. `page2`, `book2` and `bare2` ask for the same
programs (as `page1` and `book1` do), so their results compare what a page, the whole manual
and guessing are worth. Its levels go by name only.

A level holds a finite number of distinct prompts (`repeat:1` has 10, `repeat:2` 100,
`countdown:2` about 9,700), and the sets below need distinct ones. A level with too few for
its share of the gate, test and fresh sets is refused at `init`, with the numbers it lacks
and the advice to lower the set sizes or leave the level out. One that holds them but not
the confirm sets of every round is refused with the number of rounds that fit: ask for at
most that many, at `init` with `--set schedule.rounds=N` (3 by default), at `run` with
`--rounds`.

## The task sets

Every task set is drawn from the run's seed, and no two share a prompt:

| Set | Size per family | Used by |
|---|---|---|
| training prompts | one prompt in four of every level, chosen by a hash of the prompt | the samples of every round |
| gate set | `--gate-n` (300) | `init` (the base model) and every round's gate |
| sealed test set | `--test-n` (500) | `trit improve eval --set final` only |
| fresh set | `--confirm-n` (200) | `trit improve eval --set confirm` only |
| confirm set of round r | `--confirm-n` (200), new in every round | that round's confirmation |

The evaluation prompts of a level are one stream of distinct prompts cut into consecutive
blocks (the gate set, the test set, the fresh set, then the confirm set of round 1, 2, …),
so the sets stay apart however many rounds run, and no round trains on a prompt any set
evaluates on. A set's tasks are spread evenly over the family's levels.

Why several sets: the gate set is reused by every round, so the adapters that pass it are
selected for doing well on it, and their score there is biased upwards; the confirm set, new
in every round, checks that a gain carries over to tasks no gate has seen; the test set is
read only when you ask for the number to report, so nothing was tuned on it.

## The gate

A candidate replaces the incumbent only if every check passes. The checks compare the two on
the same gate tasks, greedily, task by task:

- **Gain.** Only the tasks on which the two disagree say anything: `n01` tasks the candidate
  solves and the incumbent does not, `n10` the reverse. Were the candidate no better, each
  of these tasks would fall either way like a coin toss; the p-value is the chance of at
  least `n01` heads in `n01 + n10` tosses (the exact one-sided McNemar test, an exact
  binomial tail, which holds for the handful of disagreements a small set gives). The gain
  passes when the p-value is at most `gate.alpha` (0.05) and greedy pass@1 rises by
  `gate.min_delta` (2 points) or more, counted in whole tasks (`n01 − n10` at least 2% of
  the set: 6 tasks of 300). 6 tasks gained and none lost give p = 1/64 ≈ 0.016 and pass; 8
  gained and 4 lost give p ≈ 0.19 and fail.
- **Well-formed.** The share of well-formed replies must not drop significantly below the
  incumbent's (the same test the other way: `p(worse)` above `gate.well_formed_alpha`,
  0.05).
- **Truncated.** The share of replies cut at the budget may rise by at most
  `gate.truncation_tolerance` (2 points) over the incumbent's.
- **Length.** The mean reply length must stay within `gate.length_ratio` (1.5) times the
  base model's.
- **Perplexity.** With `--guard-text`, the perplexity of that general text must stay within
  `gate.perplexity_tolerance` (3%) of the base model's: a guard against forgetting what the
  tasks do not exercise. Without it there is no such guard.
- **KL and entropy.** On the base's replies to held-out anchor prompts, the candidate may drift
  from it by at most `gate.kl_limit` (0.1 nats per token) and lose at most half its entropy or
  `gate.entropy_slack` (0.05 nats), whichever is more ([Anchors](improve-anchors.md)).
- **Families.** With several families, none may lose more than 2 points
  (`gate.family_min_delta`, in whole tasks) or drop significantly (`p(worse)` at most
  `gate.family_alpha`, 0.10).

A candidate that passes must then gain on the round's confirm set (`gate.confirm`, on by
default): any gain will do there, as the gate set has already judged its size. Every check,
with the numbers behind it, is in the round's `gate.json`, and the failed ones are the
reasons a rejected round gives.

## Commands

### `trit improve init`

```bash
trit improve init -m model.trit --family arith:3x2-4x3 -o runs/arith --guard-text general.txt
```

Creates the run directory (new or empty), writes `config.json`, evaluates the base model on
the gate set, greedily and with `sampling.samples` (4) samples per task, into
`base_eval.json`, and prints a table per level and a verdict per family. A family qualifies
when one of its levels has greedy pass@1 of at most 85% and pass@4 at least 10 points higher
(`go.max_greedy`, `go.min_gap`; with more samples, pass@4 is estimated from all of them):
the headroom the loop can turn into greedy gains. Without such a family, `run` refuses to
start, unless `--set go.enforce=false`. Before the gate set, `init` samples the base model's
replies to the anchor prompts and prints how many it holds out (`Anchors:`).

| Option | Default | |
|---|---|---|
| `-m`, `--model` | | the base model: `.trit`, GGUF, training checkpoint or HuggingFace directory, storing no LoRA adapters; it is never changed |
| `--family` | | families and levels to improve |
| `-o`, `--out` | | the run directory |
| `--gate-n`, `--test-n`, `--confirm-n` | 300, 500, 200 | sizes of the sets, per family |
| `--guard-text FILE` | none | general text for the perplexity guard (its first `guard.tokens`, 16384, in windows of `guard.seq_len`, 512) |
| `--anchors FILE` | the built-in 160 | anchor prompts, one per line, in place of the built-in ones; `none` for none ([Anchors](improve-anchors.md)) |
| `--seed` | 0 | every task set, sample and adapter derives from it |
| `--tokenizer` | the model's | a tokenizer JSON, or a model whose tokenizer to use |
| `--template` | `auto` | the prompt layout, as in `trit eval-tasks` |
| `--user-prefix`, `--assistant-prefix` | `"User: "`, `"Assistant:"` | the prefixes of the `plain` template |
| `--think` | off | let models that reason (`<think>`) do so before answering; by default an empty reasoning block is pre-filled |
| `--set KEY=VALUE` | | any other setting (see [Settings](#settings)) |

A base model that stores LoRA adapters is refused, since every round's adapter would replace
them: improve the model they were trained on (`trit convert --adapter` does not help: its
output stores the adapter too and is refused the same way).

### `trit improve run`

```bash
trit improve run runs/arith --rounds 3 --set samples=8,lr=2e-4
```

Runs rounds until `--rounds` rounds are done (counting finished ones: `--rounds 5` on a run
that finished 3 runs two more) or the patience runs out, printing progress on stderr and a
table of every round of the run at the end. `--set` changes settings; both are checked
before the model loads and saved in `config.json` once the run starts. `--resume` continues
a round an earlier run left unfinished ([Interruptions](#interruptions-and-the-lock)). A run
that stopped after `schedule.patience` rejections in a row stops again at once: raise the
patience with `--set schedule.patience=3` to try more rounds.

### `trit improve status`

```bash
trit improve status runs/arith --samples 3
```

Prints the run, the base model's greedy pass@1 on the gate set, the table of rounds, whether
a round is in progress or was interrupted, the best round, and `--samples` (3) of the
replies each round trained on. It reads the files only, and works while another process runs
the run.

### `trit improve eval`

```bash
trit improve eval runs/arith --set final
trit improve eval runs/arith --set confirm --adapter round-002 --json eval.json
```

Compares an adapter of the run (`--adapter`: `best`, the default, which exists once a round
is accepted, or a round, `round-002` or `2`) with the base model, both greedily, on a task
set: `gate` (biased upwards, as every round was judged on it), `confirm` (the fresh set,
which no round trained or was judged on) or `final` (the sealed test set, the default, with
`sampling.samples` (4) samples per task as well, so it also reports pass@k and maj@k, and
the adapter's KL from the base model on the anchors). It prints both models' metrics, the
difference of greedy pass@1 with a 95% bootstrap interval, the tasks gained and lost and
both one-sided McNemar p-values. `final` is saved in the run as `final.json` (for `best`)
or `final-round-00k.json`; `--json` writes any of them elsewhere too.

### Settings

`config.json` holds every setting, by section; `--set` takes `section.key=value` or, for a
key only one section has, `key=value` (`samples`, `lr`), several separated by commas. Values
are JSON, or text (`--set train.layers=14..`); a list also takes its items separated by commas
(`--set train.targets=q_proj,v_proj`, or `all` for every projection; a name that is no
projection of the model is refused before anything is evaluated or sampled).

| Section | Settings (defaults) |
|---|---|
| `sampling` | `tasks` 192, `samples` 4, `temperature` 0.7, `top_k` 0, `top_p` 0.95, `min_p` 0.05, `max_new_tokens` 384 |
| `select` | `per_task` 2, `prefer_short` false, `reward` `verified` |
| `replay` | `fraction` 0.3, `limit` 20000 examples, `distil` 0.1 |
| `train` | `rank` 16, `alpha` 32, `targets` q/k/v/o and gate/up/down projections, `layers` all, `lr` 3e-4, `min_lr` 3e-5, `warmup` 10 steps (at most a quarter of them), `weight_decay` 0, `grad_clip` 1, `grad_accum` 8, `epochs` 1, `small_epochs` 2 below `small_examples` 150, `max_len` 2048 |
| `gate` | `min_delta` 0.02, `alpha` 0.05, `perplexity_tolerance` 0.03, `well_formed_alpha` 0.05, `well_formed_tolerance` 0, `truncation_tolerance` 0.02, `length_ratio` 1.5, `family_min_delta` -0.02, `family_alpha` 0.10, `confirm` true, `kl_limit` 0.1, `entropy_ratio` 0.5, `entropy_slack` 0.05 |
| `curriculum` | `low` 0.2, `high` 0.8, `decay` 0.5 |
| `schedule` | `rounds` 3, `patience` 2 |
| `go` | `enforce` true, `max_greedy` 0.85, `min_gap` 0.10 |
| `sets`, `guard` | the set sizes; the guard text's `path`, `tokens` 16384, `seq_len` 512 |
| `anchors` | `builtin` true, `path` none, `reply_tokens` 128, `guard_share` 0.4 |

Shares are fractions (`gate.min_delta=0.05` is 5 points), and values out of range are
refused with the setting's name. `select.reward` also takes `shuffled` and `inverted`,
controls that train on shuffled or on wrong replies and that the gate is expected to reject.
More samples per task (`sampling.samples`) give more examples from hard tasks, at more
sampling and training time; go still reads pass@4.

**Fixed at `init`**: the settings that define the task sets and the base evaluation, against
which every round is judged: the model, the tokenizer, the families, the seed, the layout,
the set sizes, the guard text (the `guard` section), the anchor prompts (`anchors`) and the
reply budget (`sampling.max_new_tokens`: a longer budget would be a gain the adapter did not
make). `--set` refuses to change them, a `config.json` edited by hand to change them is
refused, naming the setting, and so is a run whose model, tokenizer (with its chat template),
guard text or anchor replies changed on disk since `init` (their fingerprints are kept in
`base_eval.json`), or whose task families generate or verify differently since then (each
family's version is kept there too). To change any of them, start a new run.

## Files of a run

```
runs/arith/
  config.json          the settings
  base_eval.json       the base model on the gate set: calibration, fingerprints
  anchors.jsonl        the base model's replies to the anchor prompts
  rounds.jsonl         one line per finished round: samples, training, gate, verdict
  best                 the last accepted round: a link on Unix, elsewhere a copy of its adapter
  final.json           `eval --set final` of the best adapter
  run.lock             locked by the process that writes the run
  run.holder           that process's id and what it does
  round-001/
    round.json         the round's tasks and the settings it runs with
    rollouts.jsonl     the samples, one task per line
    train.jsonl        the examples trained on (prompt and reply token ids)
    train.log          the training log
    train.json         the training summary: steps, first and last loss
    adapter.safetensors  the candidate adapter
    gate.json          the candidate on the gate set and every check
    confirm.json       both models on the confirm set
```

`train.jsonl` holds `prompt_ids`/`completion_ids` lines, which `trit finetune --sft` reads
too. Rejected rounds keep their files: their samples and adapter can be looked at, but no
later round replays them.

## Interruptions and the lock

Every phase's file is written whole (to a temporary file, then renamed), so the phase is
done exactly when its file exists; `rollouts.jsonl` grows a task at a time, and a line torn
by a kill is dropped. A run killed at any point (Ctrl-C, `kill -9`) continues where it
stopped:

```bash
trit improve run runs/arith --resume
```

Sampling continues after the last task written, training starts over, and the other phases
are taken from their files. The round continues with the settings it started with (its
`round.json`): settings changed since apply from the next round, or to this one once its
directory is removed (`run` then starts it over). Without `--resume`, `run` refuses an
interrupted round and says both ways out; `status` names it too.

One process at a time writes a run: `init`, `run` and `eval` lock `run.lock` and write
their process id and what they do to `run.holder`, and another one is refused:

```
error: configuration error: runs/arith is in use by process 7074, which runs `trit improve run`: wait for it to finish
```

The operating system releases the lock when the process ends, however it ends, so a killed
run leaves no stale lock. `status` only looks: it tells which process holds the run and what
it does.

## Using the adapter

The adapter of the best round, once a round is accepted, is an ordinary
[adapter file](training.md#adapter-files), trained on the base model of the run:

```bash
trit chat -m model.trit --adapter runs/arith/best/adapter.safetensors
trit serve -m model.trit --adapter runs/arith/best/adapter.safetensors
trit eval-tasks -m model.trit --adapter runs/arith/best/adapter.safetensors --family arith:3x2
trit convert model.trit improved.trit --adapter runs/arith/best/adapter.safetensors
```

`chat` and `serve` lay out prompts with the chat template, as the run did; give them the
run's `--template` settings for the layout the adapter was trained on. Without `--think`, a
run lets a model that reasons answer after an empty reasoning block; `chat` and `serve` do
the same by default only when the model keeps a chat template that does (Ternary-Bonsai
converted by this version). Give them `--no-think` for other models that reason and for
`.trit` files converted by earlier versions, which keep no template, such as the model of
the [real run](improve-run.md). `trit generate -p` takes its prompt as it is, so lay it
out as the template does.
`runs/arith/round-002/adapter.safetensors` is the adapter of any other round.

## A real run

[A real run](improve-run.md) on Ternary-Bonsai-1.7B shows `trit improve` at work: the
anchors and the base evaluation, one round from sampling to the gate, `status` and an
evaluation on the confirm set, with their output, speeds and times.

## Limits

- **Headroom, not knowledge.** The loop sharpens what the model can already do sometimes; a
  level it never solves gives no example to learn from, and a level it always solves has
  nothing left to gain. The go criteria check this before any round runs.
- **Verifiers only.** The built-in families are `arith`, `countdown`, `extract`, `manual`,
  `python` and `repeat`; other skills need a verifier of their own, written in Rust as a `TaskFamily`. A
  run of such a family is started with `SelfTrainer::init_with` and reopened with
  `SelfTrainer::open_with`, as the `trit improve` commands know only the built-in families
  ([Library](library.md)).
- **Dense models only.** Mixture-of-experts models cannot be improved: their LoRA training is
  not implemented, so `init` evaluates them but `run` stops at the first round's training.
- **Statistical power.** A small gate set cannot tell a small gain from luck: with 40 gate
  tasks a candidate must gain 5 tasks and lose none, or gain 7 and lose 1 (12.5 points or
  more). The defaults (300 gate tasks per family) see gains of a few points; a real gain
  that is too small to tell from luck is rejected, which is the gate doing its job.
- **Many rounds, many chances.** Each round is a test at `gate.alpha`; a run of many rounds
  gives a useless adapter more chances to pass the gate by luck, which the confirm set and,
  in the end, the sealed test set check. Report `eval --set final`, not the gate's numbers.
- **The gate set's bias.** The gate set's numbers of an accepted adapter are biased upwards;
  the confirm and test sets are not.
- **Narrow guards.** The perplexity guard watches one text, the KL and entropy guards a few
  dozen [anchor prompts](improve-anchors.md), and the other guards the task families of the
  run: an adapter can still lose skills that none of them measures.
- **Cost.** A round samples, trains and evaluates the model several times over: the small
  round of the [real run](improve-run.md) took 10½ minutes on a 1.7B model and 4 vCPUs, and
  the default sizes several times as long. The replies to a task (its samples, and its
  greedy reply where there is one) share one prefill and decode together, as the rows of one
  batch; the gate and confirm answer greedily, a reply per task. On that machine rows decoded
  a task's greedy reply and 4 samples 1.69 times as fast as the same build did one after
  another (`arith:3x2`); against the first real run, made one after another by an earlier
  build, sampling took 226.8 s instead of 426.9 s and the base evaluation 367.6 s instead of
  669.9 s ([measured](changelog/0.3-performance.md#self-improvement)). The cost
  follows the length of the replies. Those of `countdown` are long: with the same model at
  levels 2 to 4 and `sampling.max_new_tokens=768`, greedy replies averaged 330 tokens and
  samples 430 (almost a third of them cut), so a task with its 4 samples generates about
  2,050 tokens, three times as many as one of `arith`. One after another, on the 4 threads
  of that machine (38 tokens/s), such a task took about a minute; rows made `countdown:4`
  1.69 times as fast, so a base evaluation of the default 300 gate tasks takes about 2 hours
  40 minutes, against three quarters of an hour for `arith`, and on 2 threads of a shared
  machine two and a half times as long. `extract` replies are short (25 to 75 tokens) but
  its prompts long (80 to 250 tokens, 230 to 440 at `call` levels with the tool): one after
  another a task took about 8 seconds on the 4 threads, a fifth of it prefill (20 seconds on
  the 2 shared ones), and rows made `extract:call3` 1.43 times as fast: about 5½ and 14
  seconds. While exploring, a smaller gate set (`--gate-n 100`) cuts the base evaluation and
  the gate by two thirds, and `--confirm-n` and `sampling.tasks` the rest.
- **Reproducibility.** Tasks, samples and the choices of training derive from `--seed`, so a
  rerun asks the same questions and samples with the same seeds. The end-to-end tests train
  on one thread, where a round resumed after an interruption writes the same files as one
  that was not interrupted, bit for bit; on several threads that is not checked. Whether a
  task's replies decode together or one after another changes none of them; `TRIT_ROWS=off`
  decodes them one after another, as earlier versions did, and leaves every file of a run
  the same.
