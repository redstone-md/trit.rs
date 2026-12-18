# Anchors and the drift guards

*[Русская версия](ru/improve-anchors.md) · [Self-improvement](improve.md) · [README](../README.md)*

A round of [`trit improve`](improve.md) trains on replies to its task families, and the gate
checks that the candidate gains there without harming its replies to them. What the families
do not exercise can still change, and the perplexity guard watches one text only. Anchors
watch the rest: general prompts that have nothing to do with the tasks, which the base model
answers once, at `init`. Some are held out: at every gate the candidate is compared with the
base model on the base's replies to them (the **KL** and **entropy** guards). The others are
distilled: every round trains on some of the base's replies to them, which pulls the adapter
back towards the base on what the tasks do not cover.

## The prompts

By default a run uses the 160 built-in prompts of
[`src/improve/anchors/builtin.txt`](../src/improve/anchors/builtin.txt), written for trit
under these rules:

- **Ours.** Every prompt, and every passage one quotes to rewrite or summarise, was written
  for trit: nothing is copied from datasets, web pages, books or another model's output. It
  is licensed as the repository.
- **Short answers.** Each asks for one to three sentences, a list of at most five items or a
  few lines of code, so that most replies end within 128 tokens.
- **Varied.** Everyday science and nature 22, how-to and advice 18, short writing 18,
  rewriting a given sentence 14, summarising or extracting from a given passage 14,
  classification and sentiment 12, definitions and word use 12, small coding tasks 14,
  verbal reasoning and planning 12, conversational replies 10, other languages 14 (Russian,
  Spanish, French, German, Chinese).
- **Off task.** No arithmetic, no copying of digits, no `Answer:` line and no tool call: the
  anchors watch what the families do not exercise, and must not teach their skills.
- **Timeless and neutral.** No current events, real people, brands, advice on health, law or
  money, nor anything unsafe, political, religious or personal.
- **Distinct.** The list is edited by adding or removing lines, not rewording them; a change
  affects new runs only, as a run keeps its replies.

`--anchors FILE` at `init` replaces them with the prompts of a file, `--set anchors.path=FILE`
adds those to them (the full key: `path` alone would also name `guard.path`), and `--anchors
none` gives a run without anchors: no KL or entropy guard and no distillation. A file holds one
prompt per line, in UTF-8 (with or without a byte-order mark): surrounding whitespace is
trimmed, empty lines and lines that start with `#` are skipped, `\n` stands for a line break
and `\\` for a backslash. `init` refuses a file without a prompt, a prompt repeated in it or
repeating a built-in one (naming the lines), more than 1024 prompts in all, a prompt that is
also a task of the run's gate, test, fresh or confirm sets (distilling it would train on an
evaluation task), and one that with its reply budget does not fit the model's context. The
confirm sets compared are those of the rounds scheduled at `init`: rounds added later with
`--rounds` are not, so a file should not hold the families' prompts.

An anchor is asked as one user message, laid out by the run's chat template without
reasoning: a model that reasons answers after an empty reasoning block, even in a run with
`--think`, so that its replies stay short.

## The split

Each anchor's role follows from a hash of its text: the anchors are ordered by it, and the
first `anchors.guard_share` (40%) are **guard** anchors, held out for the guards, the others
**distil** anchors. The order of the file does not matter. With the built-in list, 64 are
guard anchors and 96 distil anchors.

## The base model's replies

`init` asks the base model every anchor once, before the gate set, and keeps its replies in
`anchors.jsonl` (the prompt, its token ids, the seed, the reply's text and token ids, and
whether it was cut at `anchors.reply_tokens`, 128). Each reply is **sampled** at temperature 1
over the whole vocabulary, with a seed derived from the run's seed and the prompt: the base
model's own distribution, reproducibly. `base_eval.json` keeps a fingerprint of the replies,
and a run whose `anchors.jsonl` changed is refused. When more than a fifth of the replies were
cut, `init` warns: cut replies still count for the guards but are not distilled.

The replies are sampled rather than greedy, unlike the plan this follows. Training on the base's
greedy tokens rewards the candidate for making them certain: it lowers its entropy and raises
its KL from the base on exactly the prompts the guards watch, without bound. Training on replies
sampled from the base minimises the cross-entropy `H(base) + KL(base ‖ candidate)`, whose
minimum is the base itself. The guards gain too: along a sampled reply, the summed per-token
KL estimates the KL of whole replies without bias, while the greedy path is where the base is
most confident and understates it.

## The KL guard

For every guard anchor, the base's reply is fed after its prompt twice, through the candidate
with its adapter switched off (the base model, bit for bit) and on, and each position that
predicts a reply token compares the two next-token distributions, at temperature 1 over the
whole vocabulary:

```
KL_t = Σ_v p_base(v) · (log p_base(v) − log p_cand(v))      H_t(m) = −Σ_v p_m(v) · log p_m(v)
KL   = Σ_t KL_t / N                                          H(m)   = Σ_t H_t(m) / N
```

over the `N` reply tokens of all guard anchors. The check passes when `KL` is at most
`gate.kl_limit` (0.1 nats per token); its detail in `gate.json` names the worst anchor too. The
sums are taken in f64 in a fixed order, so they do not depend on the number of threads beyond
the forward passes, and a candidate equal to the base gives a KL of exactly 0. The rounds table
shows each round's KL, and `trit improve eval --set final` measures the adapter the same way.

## The entropy guard

On the same positions, the candidate's mean entropy must stay at least
`gate.entropy_ratio` (0.5) of the base's, or at most `gate.entropy_slack` (0.05 nats per token)
below it, whichever asks less:

```
H(cand) ≥ min(entropy_ratio · H(base), H(base) − entropy_slack)
```

The slack decides when the base's entropy is small (below 0.1 nats per token), where half of
it is noise: a base under 0.05 nats has no diversity left to lose, and the check cannot fail.

This deviates from the plan, which asked for the entropy of samples. The candidate is never
sampled at the gate (it answers greedily, and sampling it on the gate set would take longer
than the round's own sampling); the log-probabilities of tempered, filtered samples estimate a
cross-entropy below the entropy; and on the tasks a lower entropy is the goal of a round, not a
harm. The guard watches collapse on general prompts instead, where the two policies are
compared on the same positions, with no sampling noise and at no extra cost. Two blind spots
remain: a collapse on the tasks, which pass@k and maj@k of `eval --set final` report, and a
candidate that keeps its entropy on the base's replies but loops on its own, which the length
and truncation guards watch.

## Distillation

Every round's training mix ends with replies of the base model to distil anchors, drawn afresh
with the round's seed: at most `replay.distil` (10%) of the mix, counted in whole examples, and
only replies that were not cut, as a cut one would not teach the base's way of ending. They are
never replayed, do not count as the round's own examples (a round without a right sample still
trains nothing) and do not decide how many passes training makes over the mix, which the
round's own and replayed examples decide as before. `train.jsonl` holds them marked `anchor`,
and the rounds table writes a round's examples as new + replayed + anchor replies (`72+0+8`).

## Measured on Ternary-Bonsai-1.7B

On 4 vCPUs, `init` with the built-in list sampled the 160 replies in 3¾ minutes (43 tokens/s):
52 tokens long on average, 10 of them (6%) cut at 128. Measuring a candidate on the 64 guard
anchors (3,323 reply tokens) takes 75 seconds, at every gate and in `eval --set final`.

The adapter of the first [real run](improve-run.md), which passed every guard of its round and
was rejected for its gain alone, drifted 0.00076 nats per token from the base (0.011 on its
worst anchor), and kept an entropy of 0.815 nats per token against the base's 0.828 (0.98 of
it): far within both limits, which therefore stay at 0.1 and 0.5. (That adapter was trained
before distillation existed; the re-made run's, with 4 anchor replies distilled, drifted
0.00057 nats per token, 0.0078 on its worst anchor, with an entropy of 0.820.) In the
end-to-end tests, the first round of a tiny model improving 3-digit copies, distilling 8 anchor
replies beside 72 examples of its own, drifts 0.041 nats per token from its base on its 1- and
2-digit anchors.

## Costs

- `init`: one reply per anchor, about 4 minutes for the built-in list on that machine.
- Every gate: two passes over the guard anchors' replies, about 75 seconds.
- Training: about 10% more examples, short ones.
- `eval --set final`: one more measurement.

At the bound of 1024 anchors, `init` would take about 25 minutes and every gate about 8.

## Runs from before anchors

A run initialised by an earlier version has no anchors: its rounds have no KL or entropy guard
(the checks pass with `no anchors`) and distil nothing. Anchors cannot be added to it later, as
they are fixed at `init` like the task sets.
