# Настоящий запуск `trit improve`

*[English version](../improve-run.md) · [Самоулучшение](improve.md) · [README](../../README.ru.md)*

Один запуск, сделанный для этой страницы, на Ternary-Bonsai-1.7B (`bonsai-1.7b.trit`,
сконвертированной командой `trit convert` из GGUF TQ2_0 `bonsai-1.7b-tq2_0.gguf` более
ранней версией, которая не сохраняла чат-шаблон) с настройками, которые укладываются в
полчаса на CPU: один уровень (`arith:3x2`), гейт-набор из 40 задач, тестовый и
подтверждающий наборы по 20 и один раунд из 32 задач, адаптер которого за один проход
обучается на верхней половине слоёв (`train.layers=14..`). Текст защиты — `LICENSE-APACHE`
из этого репозитория, скопированный в `guard.txt`; якоря — 160 встроенных. Машина: общая
виртуальная машина с 4 vCPU (Intel Xeon @ 2.30GHz под KVM) и 15 GiB памяти, release-сборка
этой версии на всех 4 потоках, ответы на задачу декодируются вместе, как строки; время — по
отметкам самих команд и `time`.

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

Сначала `init` сэмплирует ответы базовой модели на [якорные промпты](improve-anchors.md), по
одному на промпт: 64 из них будут измерять, насколько каждый кандидат уходит от базы, а
остальные 96 дают те немногие, что дистиллируются в каждый раунд (не больше десятой части его
обучающего набора). Затем оценка базы отвечает на каждую задачу гейт-набора жадно и 4 сэмплами,
и 5 ответов декодируются вместе: 75 токенов/с, 3.8 из них за прямой проход, против 43 по одному
ответу за раз. Базовая модель жадно решает 70% задач гейт-набора, а в пределах 4 сэмплов —
97.5%: это и есть запас, который нужен циклу, так что семейство проходит.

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

Верны 53.1% из 128 сэмплов; 44 из них, не больше двух на задачу, стали обучающим набором
вместе с 4 ответами базовой модели на якорные промпты. Адаптер решил 7 задач гейт-набора,
которые база не решила, и не решил 5, которые она решила: плюс 5 пунктов, больше требуемых
2, но из 12 расхождений 7 или больше уходят в пользу кандидата случайно в 39% случаев
(p = 0.387), поэтому раунд отвергнут, и действующей моделью остаётся база. Все защиты
пройдены (`round-001/gate.json`): перплексия текста защиты 9.294 против 9.280 (+0.14% при
пределе 3%), 85.0% правильно оформленных ответов против 77.5%, 2.5% обрезанных против 2.5%,
144.3 токена на ответ при пределе 208.8, а на 64 защитных якорях — расхождение с базовой
моделью 0.0006 ната на токен (предел 0.1) и энтропия 0.820 ната на токен против 0.828 у базы
(она может упасть вдвое). `status` показывает раунд и то, на чём он учился:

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

На свежем наборе, на котором ни один раунд не учился и не оценивался, отвергнутый адаптер
свой выигрыш не сохраняет:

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

На этих 20 задачах он справился хуже (выиграна 1 задача, проиграны 3, p(worse) 0.312), но
ни это падение, ни выигрыш на гейт-наборе (p = 0.387) не значимы: обе разницы в пределах
того, что даёт случай на столь малом числе задач. Весь запуск занял 23 минуты: 10 — `init`
(4 — якоря, 6 — оценка базы на 40 задачах, по жадному ответу и 4 сэмпла на каждую), 4 —
сэмплы, 3 — обучение, 4 — гейт и 2½ — оценка. Если пересчитать по этим временам, размеры по
умолчанию (300 задач гейт-набора, 192 задачи на раунд, адаптер на всех слоях) заняли бы на
этой машине около 50 минут на `init` и около часа 40 минут на раунд: это оценка, а не
измерение.

## В сравнении с первым запуском

Сначала эта страница показывала те же команды, выполненные на той же машине более ранней
сборкой, в которой не было якорей, а ответы на задачу декодировались один за другим. Оба
запуска записали один и тот же `round-001/rollouts.jsonl`, байт в байт, одну и ту же оценку
базы и те же 44 примера раунда: совместное декодирование ответов ни один из них не меняет.
Время по отметкам команд и `time`:

| | первый запуск | этот запуск |
|---|---|---|
| `init` | 11 мин 34 с | 10 мин 17 с |
| якоря | — | 226.8 с, по одному ответу (43 токена/с) |
| оценка базы | 669.9 с | 367.6 с строками (75.4 токена/с): в 1.82 раза быстрее |
| `run` | 12 мин 53 с | 10 мин 35 с |
| сэмплы | 426.9 с | 226.8 с строками (74.8 токена/с): в 1.88 раза быстрее |
| обучение | 173.0 с (44 примера, 6 шагов) | 160.9 с (44 + 4 якорных ответа, 6 шагов) |
| гейт | 172.3 с | 246.9 с, с проходами KL и энтропии по защитным якорям |
| `eval --set confirm` | 2 мин 47 с | 2 мин 31 с |

Строки сократили оценку базы (на 302 с) сильнее, чем якоря удлинили `init` (на 227 с), а
сэмплы (на 200 с) — сильнее, чем проходы KL и энтропии удлинили гейт (на 75 с). На гейт- и
подтверждающем наборах модель отвечает жадно, по ответу на задачу, так что строки их не
меняют. Адаптер другой, потому что в его обучающий набор теперь входит дистилляция: в первом
запуске он выиграл 6 задач гейт-набора и проиграл 4 (p = 0.377), поднял перплексию текста
защиты на 0.34% и на подтверждающем наборе опустился с 60.0 до 45.0 (выиграно 2, проиграно
5, p(worse) 0.227).
