# Настоящий запуск `trit improve`

*[English version](../improve-run.md) · [Самоулучшение](improve.md) · [README](../../README.ru.md)*

Один запуск, сделанный для этой страницы, на Ternary-Bonsai-1.7B (`bonsai-1.7b.trit`,
сконвертированной командой `trit convert` из GGUF TQ2_0 `bonsai-1.7b-tq2_0.gguf` более
ранней версией, которая не сохраняла чат-шаблон) с настройками, которые укладываются в
полчаса на CPU: один уровень (`arith:3x2`), гейт-набор из 40 задач, тестовый и
подтверждающий наборы по 20 и один раунд из 32 задач, адаптер которого за один проход
обучается на верхней половине слоёв (`train.layers=14..`). Текст защиты — `LICENSE-APACHE`
из этого репозитория, скопированный в `guard.txt`. Машина: общая виртуальная машина с 4 vCPU
(Intel Xeon @ 2.30GHz под KVM) и 15 GiB памяти, release-сборка на всех 4 потоках; время — по
отметкам самих команд и `time`.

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

Базовая модель жадно решает 70% задач гейт-набора, а в пределах 4 сэмплов — 97.5%: это и
есть запас, который нужен циклу, так что семейство проходит.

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

Верны 53.1% из 128 сэмплов; 44 из них, не больше двух на задачу, стали обучающим набором.
Адаптер решил 6 задач гейт-набора, которые база не решила, и не решил 4, которые она решила:
плюс 5 пунктов, больше требуемых 2, но из 10 расхождений 6 или больше уходят в пользу
кандидата случайно в 38% случаев (p = 0.377), поэтому раунд отвергнут, и действующей моделью
остаётся база. Все защиты пройдены (`round-001/gate.json`): перплексия текста защиты 9.312
против 9.280 (+0.34% при пределе 3%), 82.5% правильно оформленных ответов против 77.5%, 2.5%
обрезанных против 2.5%, 136.9 токена на ответ при пределе 208.8. `status` показывает раунд и
то, на чём он учился:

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

На свежем наборе, на котором ни один раунд не учился и не оценивался, отвергнутый адаптер
свой выигрыш не сохраняет:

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

На этих 20 задачах он справился хуже (выиграно 2 задачи, проиграно 5, p(worse) 0.227), но ни
это падение, ни выигрыш на гейт-наборе (p = 0.377) не значимы: обе разницы в пределах того,
что даёт случай на столь малом числе задач. Весь запуск занял 27 минут: 11 — оценка базы
(40 задач, по жадному ответу и 4 сэмпла на каждую), 7 — сэмплы, 3 — обучение, 3 — гейт и 3
— оценка. Если пересчитать по этим временам, размеры по умолчанию (300 задач гейт-набора,
192 задачи на раунд, адаптер на всех слоях) заняли бы на этой машине около полутора часов
на оценку базы и около двух часов на раунд: это оценка, а не измерение.
