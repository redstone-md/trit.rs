# A real run of `trit improve`

*[Русская версия](ru/improve-run.md) · [Self-improvement](improve.md) · [README](../README.md)*

One run, made for this page, on Ternary-Bonsai-1.7B (`bonsai-1.7b.trit`, converted with
`trit convert` from the TQ2_0 GGUF `bonsai-1.7b-tq2_0.gguf` by an earlier version, which
kept no chat template) with settings small enough for half an hour on a CPU: one level
(`arith:3x2`), a gate set of 40 tasks, test and confirm sets of 20, and one round of 32
tasks whose adapter adapts the upper half of the layers (`train.layers=14..`) in one pass.
The guard text is this repository's `LICENSE-APACHE`, copied to `guard.txt`; the anchors
are the 160 built-in ones. Machine: a shared VM with 4 vCPUs (Intel Xeon @ 2.30GHz under
KVM) and 15 GiB of RAM, the release build of this version on all 4 threads, a task's
replies decoded together as rows; the times are the commands' own progress stamps and
`time`.

```
$ trit improve init -m bonsai-1.7b.trit --family arith:3x2 -o runs/arith \
    --gate-n 40 --test-n 20 --confirm-n 20 --guard-text guard.txt
[    1.3s] sampling the base model's replies to 160 anchor prompts
[   89.7s]   anchors: 50/160 prompts (43.0 tok/s, one reply at a time)
[  143.8s]   anchors: 100/160 prompts (43.1 tok/s, one reply at a time)
[  209.9s]   anchors: 150/160 prompts (42.9 tok/s, one reply at a time)
[  228.1s]   anchors: 160/160 prompts (42.6 tok/s, one reply at a time)
[  228.1s] evaluating the base model on 40 gate tasks
[  595.7s]   base: 40/40 tasks (75.4 tok/s, 3.8 tokens per pass, up to 5 replies together)
level        tasks  greedy  sample  pass@4  format  tokens     cut
arith:3x2       40    70.0    61.9    97.5    77.5   139.2     2.5
Shares in %, greedy tokens per reply; 4 samples per task.
arith: go (arith:3x2)
Guard text perplexity: 9.280
Anchors: 64 held out for the KL and entropy guards, 96 to distil; base replies of 52.0 tokens on average, 10 cut at 128
Run initialised in runs/arith; continue with `trit improve run runs/arith`.
```

`init` first samples the base model's replies to the [anchor prompts](improve-anchors.md), one
per prompt: 64 of them will measure how far every candidate drifts from the base model, and
the other 96 supply the few distilled into every round (at most a tenth of its training mix).
The base evaluation then answers each gate task greedily and with 4 samples, the 5 replies
decoded together: 75 tokens/s, 3.8 of them per forward pass, against 43 for one reply at a
time. The base model answers 70% of the gate tasks right greedily but 97.5% within 4 samples:
the headroom the loop needs, so the family qualifies.

```
$ trit improve run runs/arith --rounds 1 --set sampling.tasks=32,train.layers=14..,train.small_epochs=1
[    0.0s] settings saved in config.json: sampling.tasks, train.layers, train.small_epochs, schedule.rounds
[    0.0s] round 1: sampling arith:3x2 x32 with the base model
[  174.9s]   samples: 25/32 tasks (74.5 tok/s, 3.1 tokens per pass, up to 4 replies together)
[  226.8s]   samples: 32/32 tasks (74.8 tok/s, 3.2 tokens per pass, up to 4 replies together)
[  226.8s] round 1: training on 48 examples (0 replayed, 4 anchor replies)
[  387.7s]   6 steps, loss 0.0983 -> 0.0881 in 160 s
[  387.7s] round 1: gate
[  634.6s]   anchors: KL 0.0006 nats per token, entropy 0.820 against the base's 0.828
[  634.6s] round 1 rejected: gain: pass@1 70.0% -> 75.0% (+5.0 pp, need +2.0), 7 gained / 5 lost, p = 0.3872 (need <= 0.05)
round policy    levels           sampled    examples          loss  gate Δ gain/loss         p   ppl Δ      KL  conf Δ  verdict
1     base      arith:3x2           53.1      44+0+4   0.098→0.088    +5.0       7/5     0.387    +0.1   0.001       -  rejected: gain: …
Sampled: verified share of the samples in %; examples: new + replayed (+ anchor replies); … KL: the candidate's divergence from the base model on the anchors' replies, in nats per token.
Stopped: 1 round done. Best: base.
```

53.1% of the 128 samples were right; 44 of them, at most two per task, became the training
set, beside 4 of the base model's replies to anchor prompts. The adapter solved 7 gate tasks
the base model failed and failed 5 it solved: 5 points up, more than the 2 asked, but with 12
disagreements, 7 or more go the candidate's way by chance 39% of the time (p = 0.387), so
the round is rejected and the base model stays the incumbent. Every guard passed
(`round-001/gate.json`): the perplexity of the guard text 9.294 against 9.280 (+0.14%, limit
3%), 85.0% well-formed replies against 77.5%, 2.5% cut against 2.5%, 144.3 tokens per reply
against a limit of 208.8, and on the 64 guard anchors a divergence from the base model of
0.0006 nats per token (limit 0.1) and an entropy of 0.820 nats per token against the base
model's 0.828 (it may fall to half). `status` shows the round and what it trained on:

```
$ trit improve status runs/arith --samples 2
runs/arith: …/bonsai-1.7b.trit on arith:3x2 (seed 0); base greedy pass@1 70.0% on 40 gate tasks
Anchors: 64 held out for the KL and entropy guards, 96 to distil; base replies of 52.0 tokens on average, 10 cut at 128
round policy    levels           sampled    examples          loss  gate Δ gain/loss         p   ppl Δ      KL  conf Δ  verdict
1     base      arith:3x2           53.1      44+0+4   0.098→0.088    +5.0       7/5     0.387    +0.1   0.001       -  rejected: gain: …
…
Best: base.

round-001 (rejected: gain: pass@1 70.0% -> 75.0% (+5.0 pp, need +2.0), 7 gained / 5 lost, p = 0.3872 (need <= 0.05)) was trained on replies such as:
  Q: What is 718 * 71? Think step by step briefly, then give the final answer on the last line as 'Answer: <number>'.
  A: Step 1: Multiply 718 by 71. Step 2: Break down the multiplication into parts: 718 × 71 = 718 × (70 + 1) = (718 × 70) + (…
  Q: What is 710 * 19? Think step by step briefly, then give the final answer on the last line as 'Answer: <number>'.
  A: Step 1: Multiply 710 by 19. Step 2: Break down 19 as 10 + 9. Step 3: Multiply 710 by 10: 7100 Step 4: Multiply 710 by 9:…
```

On the fresh set, which no round trained or was judged on, the rejected adapter does not
keep its gain:

```
$ trit improve eval runs/arith --set confirm --adapter round-001
evaluating round-001 and the base model on the confirm set
confirm set, 20 tasks: base model against round-001
                  base adapted
greedy pass@1     60.0    50.0
well-formed       70.0    70.0
truncated         10.0     0.0
Greedy pass@1 Δ -10.0 pp (95% CI -30.0 to +10.0); 1 gained, 3 lost; p(better) 0.937, p(worse) 0.312.
```

On these 20 tasks it did worse (1 gained, 3 lost, p(worse) 0.312), but neither this drop nor
its gain on the gate set (p = 0.387) is significant: both are within what chance gives on
so few tasks. The whole run took 23 minutes: 10 for `init` (4 for the anchors, 6 for the
base evaluation of 40 tasks, a greedy reply and 4 samples each), 4 for sampling, 3 for
training, 4 for the gate and 2½ for the evaluation. Scaled by these times, the default sizes
(300 gate tasks, 192 tasks per round, every layer adapted) would take about 50 minutes for
`init` and around an hour and 40 minutes per round on this machine: an estimate, not a
measurement.

## Against the first run

This page first showed the same commands run on the same machine by an earlier build, which
had no anchors and decoded a task's replies one after another. Both runs wrote the same
`round-001/rollouts.jsonl`, byte for byte, the same base evaluation and the same 44 examples
of the round: decoding replies together changes none of them. The times, from the progress
stamps and `time`:

| | first run | this run |
|---|---|---|
| `init` | 11 m 34 s | 10 m 17 s |
| anchors | — | 226.8 s, one reply at a time (43 tokens/s) |
| base evaluation | 669.9 s | 367.6 s as rows (75.4 tokens/s): 1.82× as fast |
| `run` | 12 m 53 s | 10 m 35 s |
| sampling | 426.9 s | 226.8 s as rows (74.8 tokens/s): 1.88× as fast |
| training | 173.0 s (44 examples, 6 steps) | 160.9 s (44 + 4 anchor replies, 6 steps) |
| gate | 172.3 s | 246.9 s, with the KL and entropy passes over the guard anchors |
| `eval --set confirm` | 2 m 47 s | 2 m 31 s |

Rows took more off the base evaluation (302 s) than the anchors added to `init` (227 s), and
more off sampling (200 s) than the KL and entropy passes added to the gate (75 s). The gate
and the confirm set are answered greedily, a reply per task, so rows leave them as they
were. The adapter differs, as distillation now joins its training set: in the first run it
gained 6 gate tasks and lost 4 (p = 0.377), raised the guard text's perplexity by 0.34%, and
went from 60.0 to 45.0 on the confirm set (2 gained, 5 lost, p(worse) 0.227).
