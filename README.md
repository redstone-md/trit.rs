# trit

**trit** — тернарный аналог PyTorch и движок LLM в духе llama.cpp, написанный на Rust.
Модели с весами `{-1, 0, +1}` (BitNet b1.58) можно обучать с нуля, дообучать LoRA,
конвертировать из HuggingFace, запускать в терминале, в чате и через HTTP-сервер —
на обычном CPU, без внешних BLAS и GPU.

* **Tensor + autograd** — N-мерные тензоры с обратным распространением, broadcasting,
  `matmul`, `softmax`, `permute`, `narrow`, `cat`, операторы `+ - * /`, `no_grad`,
  `gradcheck`.
* **nn** — `Module`/`Forward`, `Linear`, `BitLinear` (STE-квантизация весов и int8-активаций),
  `PackedBitLinear`, `Embedding`, `RMSNorm`, `Dropout`, `Sequential`, `ModuleList`, `LoRA`,
  `RotaryEmbedding`; `state_dict` / `load_state_dict`, `train()` / `eval()`, заморозка.
* **functional** — слитые операции с собственным backward: linear, attention (GQA, causal),
  RoPE, RMSNorm, embedding, cross-entropy, dropout, BCE/MSE.
* **optim** — AdamW (decoupled weight decay), SGD (momentum/Nesterov), группы параметров,
  cosine/linear warmup, `clip_grad_norm`, сохранение состояния.
* **data / tokenizer** — mmap-датасеты токенов, `DataLoader` с перемешиванием и эпохами,
  обучаемый byte-level BPE, символьный токенизатор и HuggingFace `tokenizer.json` (byte-level BPE:
  GPT-2, Qwen2/Qwen3, Llama 3) с id, совпадающими с библиотекой `tokenizers` (post-processor
  не применяется: BOS, который добавляет Llama 3, нужно ставить в промпт самому).
* **models** — Llama-подобный трансформер (GQA, RoPE, SwiGLU, RMSNorm) с тернарными
  проекциями и KV-кэшем; имена параметров совпадают с HuggingFace.
* **kernels** — f32 GEMM, fused 2-битные тернарные ядра (AVX2 `maddubs` по int8-активациям и
  FMA по f32-активациям), f16/bf16 ядро (F16C), attention с KV-кэшем в f16/bf16/f32;
  короткие циклы декодирования идут на собственном spin-пуле потоков, остальное — на rayon.
* **io** — safetensors, чекпоинты обучения, упакованный `.trit` (mmap, zero-copy для `ternary2`
  и f16/bf16, CRC32 на тензор), импорт HuggingFace (включая шардированные модели и bf16).

## Сборка

```bash
cargo build --release
```

Бинарник: `target/release/trit`. Тесты: `cargo test`.

SIMD-ядра выбираются во время работы: AVX2+FMA(+F16C) на x86-64, NEON на AArch64
(Raspberry Pi 4/5, Apple silicon, Graviton), а при наличии ARMv8.2 `sdot` (Cortex-A76 в Pi 5)
тернарное ядро использует его. `trit bench` печатает выбранный ISA.

Кросс-сборка для Raspberry Pi (64-битная ОС) с x86-машины:

```bash
rustup target add aarch64-unknown-linux-gnu
```

```bash
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc cargo build --release --target aarch64-unknown-linux-gnu
```

Бинарник: `target/aarch64-unknown-linux-gnu/release/trit`. На самой Pi достаточно
`cargo build --release`.

## Быстрый старт (CLI)

Обучить токенизатор и подготовить данные:

```bash
trit tokenizer -i corpus/ -o tok.json --vocab-size 4096
```

```bash
trit tokenize -i corpus/ -o data.bin --tokenizer tok.json
```

Обучить тернарную модель с нуля (чекпоинт и `model.trit` появятся в `runs/tiny`):

```bash
trit train -d data.bin --tokenizer tok.json --preset tiny --seq-len 256 -b 16 --steps 2000 -o runs/tiny
```

Продолжить обучение:

```bash
trit train -d data.bin --resume runs/tiny/checkpoint.safetensors --steps 4000 -o runs/tiny
```

Генерация, чат, perplexity:

```bash
trit generate -m runs/tiny/model.trit -p "Once upon a time" -n 200 --temp 0.8 --top-k 40 --top-p 0.95
```

```bash
trit chat -m runs/tiny/model.trit --system "You are a helpful assistant."
```

KV-кэш по умолчанию хранится в f16 (на CPU с F16C), `--cache-type f32|bf16|f16` меняет тип
у `generate`, `chat`, `serve` и `bench`.

```bash
trit perplexity -m runs/tiny/model.trit --text valid.txt
```

OpenAI-совместимый HTTP-сервер (подробнее — в разделе
[«Сервер для coding-инструментов»](#сервер-для-coding-инструментов)):

```bash
trit serve -m runs/tiny/model.trit --port 8080
```

Импорт модели HuggingFace (Llama/Mistral/BitNet b1.58-совместимая архитектура) с упаковкой
в `.trit`, либо в чекпоинт с латентными весами для дообучения:

```bash
trit convert path/to/hf-model model.trit --tokenizer tok.json
```

Везде, где принимается `--tokenizer`, можно передать и `tokenizer.json` модели HuggingFace
(byte-level BPE: GPT-2, Qwen2/Qwen3, Llama 3); в `.trit` он встраивается в компактном виде.
Токенизаторы других видов (SentencePiece-style с `byte_fallback`, как у Llama 2 и Mistral) не
поддерживаются: веса такой модели загрузятся, токенизатор будет пропущен с предупреждением.

```bash
trit convert path/to/hf-model latent.safetensors
```

LoRA поверх замороженных тернарных весов (база может быть `.trit`, чекпоинтом или HF-папкой):

```bash
trit finetune -m model.trit -d data.bin --rank 8 --alpha 16 --targets q_proj,v_proj --steps 500 -o runs/lora
```

Подобрать самую большую модель, которую можно обучить в заданном объёме памяти
(формула пиковой памяти шага обучения сверена с замерами аллокатора, точность ±1–2%):

```bash
trit plan --memory 11GiB -b 1 --seq-len 1024
```

Информация о модели и бенчмарк ядер/генерации:

```bash
trit info model.trit --tensors
```

```bash
trit bench --preset small
```

Общий флаг `-t N` задаёт число потоков.

## Тернарные модели Qwen3 (PrismML Bonsai)

trit напрямую импортирует HuggingFace-чекпоинты Qwen3, тернаризованные группами по 128
весов (`prism-ml/Ternary-Bonsai-{1.7B,4B,8B}-unpacked`): тернарные значения и f16-масштабы
групп переносятся без потерь, эмбеддинги и `lm_head` тоже упаковываются в 2 бита.
`tokenizer.json`, `<|im_end|>` и шаблон ChatML подхватываются автоматически.

```bash
trit convert path/to/Ternary-Bonsai-8B-unpacked bonsai-8b.trit
```

```bash
trit chat -m bonsai-8b.trit --no-think
```

| Модель | `.trit` | Память при работе | x86, 4 потока (замер) | Raspberry Pi 5 (оценка) |
|---|---|---|---|---|
| Ternary-Bonsai-1.7B | 440 МБ | ~0.5 ГБ | 17 tok/s | ~15–20 tok/s |
| Ternary-Bonsai-8B | 2.03 ГиБ | ~2.3 ГБ | 6 tok/s | ~4–5 tok/s |

Оценка для Pi — пропускная способность памяти (~11.8 ГБ/с в декодировании) делённая на
байты весов, читаемые на токен. Активации квантуются в int8 с масштабом на каждые 128
элементов (как Q8 в llama.cpp); точное f32-вычисление совпадает с `transformers`
до 0.002 по логитам.

### Гибридные модели Qwen3.5/3.6 (Gated DeltaNet) и Bonsai 27B

Поддерживается архитектура Qwen3.5: три слоя линейного внимания Gated DeltaNet (рекуррентное
состояние фиксированного размера вместо KV-кэша) на каждый слой полного внимания с выходным
гейтом, частичный RoPE и нормы вида `x·(1+w)`. Qwen3.5-0.8B совпадает с `transformers` до 10⁻⁴
по логитам (370 токенов, с кэшем и без). Импортируются и обычные HF-чекпоинты, и MLX-паки
(`*-mlx-2bit`): тернарные MLX-матрицы (коды 0..2, `bias = −scale`, группы по 128) переносятся
без потерь. Самая сильная тернарная модель для кода — Ternary-Bonsai-27B (из Qwen3.6-27B):

```bash
trit convert path/to/Ternary-Bonsai-27B-mlx-2bit bonsai-27b.trit
```

| Модель | `.trit` | x86, 4 потока (замер) | Raspberry Pi 5 (оценка) |
|---|---|---|---|
| Ternary-Bonsai-27B | 6.66 ГиБ | 1.25 tok/s, промпт 3.9 tok/s | ~1.2–1.5 tok/s (нужна Pi на 8–16 ГБ) |

Рекуррентное состояние нельзя «откатить» на произвольную позицию, поэтому генератор сохраняет
его снимок в конце каждого промпта: повторный запрос с той же перепиской (как делают агенты)
продолжает с этого места. Bonsai 2/2.5 в MLX-паке использует поворот Адамара и пока не
импортируется.

### Mixture-of-experts (Maple-Preview, Qwen3-MoE)

Слои с экспертами (роутер + top-k SwiGLU-экспертов), скользящее окно внимания, слои без
позиционного кодирования (NoPE) и частичный RoPE поддерживаются для инференса. Все выбранные
эксперты слоя считаются за два параллельных прохода (gate/up и down), так что на токен читаются
только активные эксперты. Пример — тернарная MoE `deepgrove/maple-preview` (20B параметров,
~1.5B активных на токен, 256 экспертов, 8 активных):

```bash
trit convert path/to/maple-preview maple.trit
```

```bash
trit serve -m maple.trit --host 0.0.0.0
```

| | `.trit` | Память при работе | Raspberry Pi 5 (оценка) |
|---|---|---|---|
| Maple-Preview 20B-A1.5B | ~6.5 ГБ (~5.9 ГБ с `--head-dtype q8`) | ~7 ГБ (8 ГБ Pi впритык, 16 ГБ — с запасом) | ~13 tok/s, ~20 tok/s с q8-головой |

Читается на токен ~0.86 ГБ, из них 0.62 ГБ — плотная bf16-голова `lm_head`. С
`--head-dtype q8` эмбеддинги и голова хранятся 8-битными (int8 + f16-масштаб на 32 значения,
как `Q8_0` в llama.cpp): голова читается за 0.31 ГБ, оценка для Pi 5 — ~20 tok/s, а на 4-слойной
проверке x86 декодирование ускоряется на 25% при KL 0.002 к эталону:

```bash
trit convert path/to/maple-preview maple.trit --head-dtype q8
```

 Первые четыре
слоя Maple совпадают с независимой torch-реализацией её `modeling_maple.py` до 3·10⁻⁵ по
логитам (f32-активации, 645 токенов). Qwen3-MoE (`Qwen3MoeForCausalLM`) импортируется так
же, но имеет смысл только для тернарных чекпоинтов: тернаризация обычной bf16-модели без
дообучения разрушает её качество. Общие (shared) эксперты и обучение MoE не поддерживаются.

## Сервер для coding-инструментов

`trit serve` — OpenAI-совместимый сервер без внешних зависимостей: чат-режим Continue.dev,
aider, Cline (его XML-инструменты идут обычным текстом), SDK `openai` для Python/JS и curl,
в том числе когда модель работает на Raspberry Pi. Нативный function calling (`tools` /
`tool_calls`) не реализован, поэтому агентные режимы, которым он обязателен (opencode,
агент Continue), не заработают.

```bash
trit serve -m bonsai-1.7b.trit --host 0.0.0.0 --port 8080 --ctx 8192 --no-think
```

| Эндпоинт | Что делает |
|---|---|
| `POST /v1/chat/completions` | чат: `messages` (`system`/`user`/`assistant`/`tool`, строка или массив `{type: "text", text}`), `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `stream`, `stream_options.include_usage` |
| `POST /v1/completions` | продолжение текста (`prompt` — строка или id токенов), те же параметры |
| `POST /completion` | llama.cpp-стиль (`prompt`, `n_predict`, `stream`) |
| `GET /v1/models`, `GET /v1/models/{id}` | id модели — имя файла без расширения; поле `model` в запросах может быть любым |
| `GET /health` | проверка живости (без ключа) |

Префикс `/v1` можно опускать. Незнакомые поля (`tools`, `presence_penalty`, …) игнорируются;
ошибки возвращаются в формате OpenAI `{"error": {"message", "type"}}`. Запросы обслуживаются
по одному; весь запрос должен прийти за 60 с, а генерация без стриминга прерывается, если
клиент отключился. Чат без `max_tokens` генерирует до конца ответа (в пределах контекста).

* **Шаблон чата** — `--template auto|plain|chatml`: `auto` выбирает ChatML, если в токенизаторе
  есть `<|im_start|>`/`<|im_end|>` (Qwen), иначе префиксы `--user-prefix`/`--assistant-prefix`.
  У Qwen3 рассуждение `<think>…</think>` отдаётся отдельно в `message.reasoning_content`
  (как в DeepSeek/vLLM), ответ — в `content`; `--no-think` отключает рассуждение совсем.
* **Кэш префикса** — coding-ассистенты каждый ход присылают весь диалог заново. Сервер держит
  один KV-кэш на `--ctx` токенов (по умолчанию максимум модели, не больше 8192), находит
  самый длинный общий префикс с прошлым запросом и считает только новый хвост. Сколько
  токенов взято из кэша, видно в `usage.prompt_tokens_details.cached_tokens` и
  `timings.cache_n`; результат совпадает с вычислением с нуля.
* **Стриминг** — `"stream": true` даёт Server-Sent Events (`data: {chunk}` … `data: [DONE]`);
  куски текста не режут UTF-8-символы и никогда не содержат стоп-строк. Если клиент
  отключился, генерация останавливается.
* **Ключ** — заголовок `Authorization: Bearer …` принимается с любым ключом; с `--api-key KEY`
  сервер требует именно его (кроме `/health`).
* **Сеть** — по умолчанию сервер слушает только `127.0.0.1`; `--host 0.0.0.0` открывает его
  в локальной сети. Запросы обслуживаются по одному (на 4 ядрах Pi параллельное
  декодирование только замедлило бы оба), у сокетов есть таймауты чтения и записи, CORS
  разрешён.
* `-n` задаёт длину ответа по умолчанию для `/v1/completions` и `/completion`; чат без
  `max_tokens` генерирует до конца реплики (в пределах контекста).

```bash
curl -s http://raspberrypi.local:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "bonsai", "messages": [{"role": "user", "content": "Write a Rust hello world"}]}'
```

```bash
curl -sN http://raspberrypi.local:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Explain borrowing"}], "stream": true, "max_tokens": 200}'
```

Любой OpenAI-совместимый клиент настраивается на базовый URL `http://<pi>:8080/v1` с
произвольным ключом:

```python
from openai import OpenAI

client = OpenAI(base_url="http://raspberrypi.local:8080/v1", api_key="anything")
reply = client.chat.completions.create(model="bonsai", messages=[{"role": "user", "content": "Hi"}])
print(reply.choices[0].message.content)
```

```bash
OPENAI_API_BASE=http://raspberrypi.local:8080/v1 OPENAI_API_KEY=anything aider --model openai/bonsai
```

В Continue.dev (чат) и Cline выберите провайдера «OpenAI compatible» с тем же базовым URL,
любым ключом и любым именем модели.

## Библиотека: API в стиле PyTorch

```rust
use trit::prelude::*;

let net = Sequential::new()
    .push(BitLinear::new(2, 16, false))   // тернарные веса, STE
    .push(Activation::Gelu)
    .push(Linear::new(16, 1, true))
    .push(Activation::Sigmoid);
let mut opt = AdamW::from_params(net.named_parameters(), AdamWConfig { lr: 0.05, ..Default::default() });

let x = Tensor::from_vec(vec![0., 0., 0., 1., 1., 0., 1., 1.], [4, 2]);
let y = Tensor::from_vec(vec![0., 1., 1., 0.], [4, 1]);
for _ in 0..500 {
    opt.zero_grad();
    let loss = F::binary_cross_entropy(&net.forward(&x), &y);
    loss.backward();
    opt.step();
}
```

Языковая модель целиком (см. `examples/tiny_lm.rs`):

```rust
let model = Transformer::new(TransformerConfig::preset("tiny", tokenizer.vocab_size())?)?;
let mut trainer = Trainer::new(&model, Box::new(optimizer), Box::new(schedule), TrainerConfig::default());
trainer.fit(&mut train_loader, Some(&mut val_loader), |event| { /* логирование, сохранение */ });

export_trit("model.trit", &model, Some(&tokenizer), &ExportOptions::default())?;
let packed = load_model("model.trit", &LoadOptions::default())?.model;
let mut generator = Generator::new(&packed, 512)?;
let out = generator.generate(&tokenizer.encode("The "), &GenerationConfig::default(), |_| true)?;
```

Примеры: `cargo run --release --example xor`, `cargo run --release --example tiny_lm -- text.txt`.

## Как это устроено

* **Квантизация.** Веса тернаризуются по absmean (`RoundClip(W / mean|W|, -1, 1)`),
  активации — по absmax в int8 на токен. При обучении это fake-quant с
  straight-through estimator поверх латентных f32-весов, при инференсе — упакованные
  веса и целочисленные ядра. Обе ветки используют одни и те же функции квантизации,
  поэтому упакованная модель воспроизводит обученную численно.
* **Упаковка.** Два формата, выбираются флагом `--ternary-dtype`:
  * `ternary2` (по умолчанию, вычислительный) — 2 бита на вес (`w+1`), блоки по 128 весов,
    байт `j` блока хранит веса `j, j+32, j+64, j+96`. Ядро AVX2 распаковывает их сдвигом
    и маской прямо в регистрах и умножает на int8-активации через `maddubs`, без
    промежуточного буфера: на матрице 8192² это в 14–18× быстрее f32 GEMV при 16× меньшем трафике.
  * `ternary3` (архивный) — 2 веса на байт, one-hot 3-битный код (`001=-1`, `010=0`, `100=+1`);
    любой одиночный flip бита ловится popcount-проверкой. При загрузке переупаковывается в `ternary2`.
* **Целостность.** Каждый тензор `.trit` несёт CRC32 (slicing-by-8), проверяемый при открытии
  параллельно с валидацией тернарных кодов.
* **16-битные плотные веса.** Замороженные плотные матрицы (эмбеддинги, tied `lm_head`,
  плотные проекции импортированных чекпоинтов) остаются в f16/bf16 прямо из mmap и
  умножаются ядром AVX2+F16C — вдвое меньше трафика, чем f32.
* **Пул потоков для декодирования.** Шаг генерации одного токена — это ~100 коротких
  параллельных циклов (группы проекций, attention). Rayon усыпляет потоки между ними, и
  пробуждение стоит столько же, сколько сама работа. Свой пул (как в llama.cpp) держит
  потоки активными между циклами: задачи разбираются атомарным счётчиком, вызывающий поток
  работает наравне с остальными. Проекции с общим входом (q/k/v, gate/up) квантуют его один
  раз и считаются за один проход; attention делится по (токен, kv-голова).
* **KV-кэш в f16.** На длинном контексте кэш читается целиком на каждый токен и весит больше
  тернарных весов; 16-битное хранение вдвое сокращает и память, и трафик.
* **Один граф модели.** Архитектура описана один раз и собирается через `ParamBuilder`:
  случайная инициализация, чекпоинт, `.trit` или HuggingFace — это лишь разные источники
  тензоров. LoRA задаётся в конфиге и прозрачно оборачивает нужные проекции.
* **`.trit` v4.** `TRIT` + версия + JSON-заголовок (конфиг, токенизатор, таблица тензоров)
  + выровненные по 64 байтам данные; у тернаризованных группами тензоров есть f16-масштабы блоков. Файл отображается в память; `ternary2` и 16-битные
  веса не копируются, архивный `ternary3` переупаковывается при загрузке.

Подробности — в [ARCHITECTURE.md](ARCHITECTURE.md).

## Сколько можно обучить

Пик памяти шага обучения в trit (CPU, f32): ≈ 20 байт на параметр (веса, градиенты,
два момента AdamW и fake-quant копия тернарных весов) плюс активации
`L·B·T·(11h + 4q + 3kv + 5f + Hq·T)` и логиты `B·T·V` (во float). `trit plan` считает это точно.

| Бюджет | micro-batch | Максимум (trit, CPU) |
|---|---|---|
| 11 ГиБ RAM | 1×1024 | ~387M (13 слоёв, hidden 1536) |
| 11 ГиБ RAM | 4×1024 | ~149M (10 слоёв, hidden 1024) |
| 6 ГиБ RAM | 1×512 | ~242M |

GPU-бэкенда в trit пока нет. Для ориентира: на RTX 5070 (12 ГБ, 61.7 TFLOPS BF16 с FP32-накоплением)
та же архитектура в PyTorch помещается до ~300M (bf16 AMP), ~390M (8-bit AdamW),
~0.6–1.0B (gradient checkpointing), а LoRA на упакованной тернарной базе — до ~12B.
Практичный диапазон для обучения с нуля за дни–недели — 125–400M.

## Лицензия

MIT OR Apache-2.0
