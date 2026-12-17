# A real run of `trit improve`

*[Русская версия](ru/improve-run.md) · [Self-improvement](improve.md) · [README](../README.md)*

One run, made for this page, on Ternary-Bonsai-1.7B (`bonsai-1.7b.trit`, converted with
`trit convert` from the TQ2_0 GGUF `bonsai-1.7b-tq2_0.gguf` by an earlier version, which
kept no chat template) with settings small enough for half an hour on a CPU: one level
(`arith:3x2`), a gate set of 40 tasks, test and confirm sets of 20, and one round of 32
tasks whose adapter adapts the upper half of the layers (`train.layers=14..`) in one pass.
The guard text is this repository's `LICENSE-APACHE`, copied to `guard.txt`. Machine: a
shared VM with 4 vCPUs (Intel Xeon @ 2.30GHz under KVM) and 15 GiB of RAM, the release build
on all 4 threads; the times are the commands' own progress stamps and `time`.

```
$ trit improve init -m bonsai-1.7b.trit --family arith:3x2 -o runs/arith \
    --gate-n 40 --test-n 20 --confirm-n 20 --guard-text guard.txt
[    0.7s] evaluating the base model on 40 gate tasks
[  670.6s]   base: 40/40 tasks
level        tasks  greedy  sample  pass@4  format  tokens     cut
arith:3x2       40    70.0    61.9    97.5    77.5   139.2     2.5
Shares in %, greedy tokens per reply; 4 samples per task.
arith: go (arith:3x2)
Guard text perplexity: 9.280
Run initialised in runs/arith; continue with `trit improve run runs/arith`.
```

The base model answers 70% of the gate tasks right greedily but 97.5% within 4 samples: the
headroom the loop needs, so the family qualifies.

```
$ trit improve run runs/arith --rounds 1 --set sampling.tasks=32,train.layers=14..,train.small_epochs=1
[    0.0s] settings saved in config.json: sampling.tasks, train.layers, train.small_epochs, schedule.rounds
[    0.0s] round 1: sampling arith:3x2 x32 with the base model
[  328.5s]   samples: 25/32 tasks
[  426.9s]   samples: 32/32 tasks
[  426.9s] round 1: training on 44 examples (0 replayed)
[  599.9s]   6 steps, loss 0.1030 -> 0.0831 in 172 s
[  600.0s] round 1: gate
[  772.3s] round 1 rejected: gain: pass@1 70.0% -> 75.0% (+5.0 pp, need +2.0), 6 gained / 4 lost, p = 0.3770 (need <= 0.05)
round policy    levels           sampled examples          loss  gate Δ gain/loss         p   ppl Δ  conf Δ  verdict
1     base      arith:3x2           53.1     44+0   0.103→0.083    +5.0       6/4     0.377    +0.3       -  rejected: gain: …
Sampled: verified share of the samples in %; examples: new + replayed; gate and confirm Δ in percentage points; …
Stopped: 1 round done. Best: base.
```

53.1% of the 128 samples were right; 44 of them, at most two per task, became the training
set. The adapter solved 6 gate tasks the base model failed and failed 4 it solved: 5 points
up, more than the 2 asked, but with 10 disagreements, 6 or more go the candidate's way by
chance 38% of the time (p = 0.377), so the round is rejected and the base model stays the
incumbent. Every guard passed (`round-001/gate.json`): the perplexity of the guard text
9.312 against 9.280 (+0.34%, limit 3%), 82.5% well-formed replies against 77.5%, 2.5% cut
against 2.5%, 136.9 tokens per reply against a limit of 208.8. `status` shows the round and
what it trained on:

```
$ trit improve status runs/arith --samples 2
runs/arith: …/bonsai-1.7b.trit on arith:3x2 (seed 0); base greedy pass@1 70.0% on 40 gate tasks
round policy    levels           sampled examples          loss  gate Δ gain/loss         p   ppl Δ  conf Δ  verdict
1     base      arith:3x2           53.1     44+0   0.103→0.083    +5.0       6/4     0.377    +0.3       -  rejected: gain: …
…
Best: base.

round-001 (rejected: gain: pass@1 70.0% -> 75.0% (+5.0 pp, need +2.0), 6 gained / 4 lost, p = 0.3770 (need <= 0.05)) was trained on replies such as:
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
greedy pass@1     60.0    45.0
well-formed       70.0    60.0
truncated         10.0    20.0
Greedy pass@1 Δ -15.0 pp (95% CI -40.0 to +10.0); 2 gained, 5 lost; p(better) 0.937, p(worse) 0.227.
```

On these 20 tasks it did worse (2 gained, 5 lost, p(worse) 0.227), but neither this drop nor
its gain on the gate set (p = 0.377) is significant: both are within what chance gives on
so few tasks. The whole run took 27 minutes: 11 for the base evaluation (40 tasks, a greedy
reply and 4 samples each), 7 for sampling, 3 for training, 3 for the gate and 3 for the
evaluation. Scaled by these times, the default sizes (300 gate tasks, 192 tasks per round,
every layer adapted) would take about an hour and a half for the base evaluation and around
two hours per round on this machine: an estimate, not a measurement.
