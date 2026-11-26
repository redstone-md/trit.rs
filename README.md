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
  проекциями и KV-кэшем; имена параметров совпадают с HuggingFace; vision-башня Qwen3.5
  (Ternary-Bonsai 2/2.5) с M-RoPE для картинок в промпте.
* **kernels** — f32 GEMM, fused 2-битные тернарные ядра (AVX2 `maddubs` / AVX-VNNI `vpdpbusd`,
  NEON `sdot` по int8-активациям и FMA по f32-активациям; несколько токенов — проверка
  спекулятивных черновиков, префилл — делят каждый распакованный блок весов, тайлы до 4 токенов),
  f16/bf16 ядро (F16C), attention с KV-кэшем в f16/bf16/f32;
  короткие циклы декодирования идут на собственном spin-пуле потоков, остальное — на rayon.
* **io** — safetensors, чекпоинты обучения, упакованный `.trit` (mmap, zero-copy для `ternary2`
  и f16/bf16, CRC32 на тензор), импорт HuggingFace (включая шардированные модели и bf16).

## Сборка

```bash
cargo build --release
```

Бинарник: `target/release/trit`. Тесты: `cargo test`.

SIMD-ядра выбираются во время работы: AVX2+FMA(+F16C) на x86-64 (тернарное int8-ядро — с AVX-VNNI
`vpdpbusd`, если он есть: Alder Lake, Sapphire Rapids, Zen 5), NEON на AArch64 (Raspberry Pi 4/5,
Apple silicon, Graviton), а при наличии ARMv8.2 `sdot` (Cortex-A76 в Pi 5) тернарное ядро использует
его. `trit bench` печатает выбранный ISA; переменная окружения `TRIT_ISA` (`scalar`, `avx2`,
`avxvnni`, `neon`, `neondot`) выбирает более простой из доступных — например, чтобы сравнить ядра.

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
trit convert path/to/Ternary-Bonsai-2.5-27B-mlx-2bit bonsai-25-27b.trit
trit serve -m bonsai-25-27b.trit --no-think
```

| Модель | `.trit` | x86, 4 потока (замер) | Raspberry Pi 5 (оценка) |
|---|---|---|---|
| Ternary-Bonsai-27B | 6.66 ГиБ | 1.25 tok/s, промпт 3.9 tok/s | ~1.2–1.5 tok/s (нужна Pi на 8–16 ГБ) |
| Ternary-Bonsai-2.5-27B | 6.71 ГиБ | 1.56 tok/s, промпт 4.1 tok/s | ~1.2–1.5 tok/s (нужна Pi на 8–16 ГБ) |

Рекуррентное состояние нельзя «откатить» на произвольную позицию, поэтому генератор сохраняет
его снимок перед заголовком последнего хода (`<|im_start|>assistant`; для `/v1/completions` —
перед последним токеном промпта): повторный запрос с той же перепиской (как делают агенты)
продолжает с этого места, даже если шаблон перерисовал заголовок ответа. В агентном цикле на
Bonsai-2.5-27B второй шаг берёт из кэша 258 из 326 токенов промпта (29 с вместо 103 с на x86).
Снимок занимает столько же, сколько само состояние (~150 МБ у 27B), и учитывается в оценке памяти.

Bonsai 2/2.5 обучены с поворотом Адамара, вшитым в веса: перед проекцией вход умножается на
знаки и проходит нормированное преобразование Уолша–Адамара блоками по 1024 (`hadamard.json`,
тензоры `*.signs`). trit читает это при импорте и выполняет поворот один раз на группу
проекций с общим входом (q/k/v, gate/up); для таблицы эмбеддингов применяется обратный
поворот.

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

## Изображения (vision-language модели Qwen3.5)

Модели семейства Qwen3.5 с vision-башней понимают картинки: Qwen3.5 (HF-чекпоинты
`Qwen3_5ForConditionalGeneration`, веса `model.visual.*`), Ternary-Bonsai-2 2B/4B/9B и
Ternary-Bonsai-2.5-27B (MLX-паки `*-mlx-2bit` с FP16 `vision_tower.*`). Башня реализована как в
`transformers`: эмбеддинг патчей 16×16 (Conv3d по двум одинаковым кадрам — одно матричное
умножение), обученные позиционные эмбеддинги с билинейной интерполяцией к сетке картинки,
2D-RoPE во внимании, блоки LayerNorm → внимание по всем патчам картинки → GELU-MLP, и merger,
который склеивает каждые 2×2 патча в один токен языковой модели. Выходы башни подставляются
вместо токенов `<|image_pad|>`, а позиции считаются настоящим чередующимся 3D M-RoPE
(`mrope_section`, `mrope_interleaved`): у текста `(p, p, p)`, у картинки — строка и столбец на
её сетке, текст после картинки продолжает с `p + max(строк, столбцов)`.

Конвертация — как обычно; башня попадает в `.trit`, если она есть в чекпоинте (по умолчанию в
f16). `--vision-dtype q8` хранит её матрицы 8-битными (вдвое меньше памяти, точность ответа
та же), `--no-vision` отбрасывает её. `trit info` показывает строку `vision: …`. Старые `.trit`
и текстовые модели работают как раньше.

```bash
trit convert path/to/Ternary-Bonsai-2-2B-mlx-2bit bonsai2-2b.trit --vision-dtype q8
```

```bash
trit run -m bonsai2-2b.trit --image photo.jpg -p "Что на картинке?" --no-think
```

`trit run` — то же, что `trit generate`: с `--image` (можно несколько раз) промпт оформляется
как одна реплика чата, картинки перед текстом (или там, где в промпте стоит
`<|vision_start|><|image_pad|><|vision_end|>`). В `trit chat` картинки из `--image`
прикладываются к первому сообщению, команда `/image <путь>` — к следующему.

Картинки — PNG и JPEG (оттенки серого, палитра, прозрачность накладывается на белый фон, как
в `transformers`; ориентация из EXIF у JPEG учитывается). Предобработка повторяет
`Qwen2VLImageProcessor`: `smart_resize` до кратных 32 сторон в пределах `min/max_pixels` из
`preprocessor_config.json`, бикубический ресайз побайтно как у Pillow, нормализация. Каждые
32×32 пикселя — один токен префилла, поэтому `--image-max-pixels` (по умолчанию 512×512, не
больше 256 токенов на картинку) ограничивает размер дополнительно; меньше 256×256 (64 токена)
модель не опускается.

### Картинки через сервер

`trit serve` принимает части сообщений OpenAI `{"type": "image_url", "image_url": {"url":
"data:image/png;base64,…"}}` (и `input_image`) вперемешку с `{"type": "text"}`, несколько
картинок в сообщении и в прошлых репликах. Сообщение раскладывается как в шаблоне Qwen3.5:
части склеиваются, картинка — `<|vision_start|><|image_pad|><|vision_end|>`. URL `http(s)`
сервер не скачивает (ошибка 400 с подсказкой прислать data URL); пути к локальным файлам
(`file://…` или абсолютный путь) принимаются только с `--allow-image-files`. Ограничения:
`--max-images` (8 на запрос), `--max-image-bytes` (10 МБ), `--image-max-pixels`; модель без
башни отвечает 400. В `GET /v1/models` поле `meta.vision` говорит, есть ли башня.

Кэш префикса различает картинки: у разных картинок одинаковые токены `<|image_pad|>`, поэтому
генератор помнит хэш содержимого каждой картинки в контексте. Та же переписка с той же
картинкой берётся из кэша целиком (башня не пересчитывается), другая картинка пересчитывается
начиная с неё.

```bash
IMG=$(base64 -w0 photo.png)
curl -s http://raspberrypi.local:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMG"'"}},
    {"type": "text", "text": "Что написано на картинке?"}]}]
}'
```

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://raspberrypi.local:8080/v1", api_key="anything")
image = base64.b64encode(open("photo.png", "rb").read()).decode()
reply = client.chat.completions.create(model="bonsai", messages=[{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
    {"type": "text", "text": "Опиши картинку."}]}])
print(reply.choices[0].message.content)
```

### Точность, память и скорость

Сверка с `transformers` на Qwen3.5-0.8B (f32): выходы merger для пиксельных значений из
HF-процессора — max |Δ| 4·10⁻⁴ при значениях до 6.1; логиты всего промпта с картинкой 640×480
(300 токенов картинки) на всех текстовых позициях после неё — max |Δlogit| 2·10⁻⁴, совпадение
top-1 100% (и через KV-кэш с поштучным декодированием). Предобработка trit на PNG (градиент,
текст, «фото», узкая 700×90, RGBA) совпадает с PIL-вариантом процессора бит в бит (сетки
одинаковые), с torchvision-вариантом — до 1–2 уровней яркости на 0.1–0.6% значений (у
torchvision свой бикубический ресайз). JPEG декодируется своим декодером (`zune-jpeg`):
98–99% значений совпадают с Pillow/libjpeg, остальные отличаются на 1–4 уровня.

| Модель | Башня | Память башни (f16 / q8) | Картинка 640×480 → 576×416 (936 патчей → 234 токена), x86, 4 потока | Raspberry Pi 5 / Pi 4 (оценка) |
|---|---|---|---|---|
| Ternary-Bonsai-2-2B | 24 блока, 1024, 331 M | 640 / 343 МиБ | башня 6–8 с, весь промпт 262 токена 13–16 с, ответ ~10 tok/s | башня ~10 с / ~30 с, промпт ~25 с / ~60 с |
| Ternary-Bonsai-2.5-27B | 27 блоков, 1152, 461 M | 888 / ~470 МиБ | 130 токенов картинки: башня 5–7 с, промпт 157 токенов ~100 с | башня ~8 с / ~25 с; промпт — минуты |

Башня упирается в вычисления (~0.7 TFLOP на 936 патчей у 2B), а не в память: её матрицы
читаются один раз на картинку блочным ядром (панели весов разворачиваются в f32 и
умножаются регистровыми блоками 6×16, AVX2+FMA на x86, NEON на AArch64; ~110 GFLOPS на
x86-хосте), внимание считается блоками запросов, так что память растёт линейно с числом
патчей. q8 экономит память, но не время. Оценка для Pi — ~60 GFLOPS у Pi 5 и ~20 у Pi 4 в
таком ядре; на Pi 4 стоит уменьшить картинки (`--image-max-pixels 147456` — 384×384, до 144
токенов, или минимум 65536 — 64 токена, башня ~3 с на Pi 5). Ответы на синтетической картинке
с надписью «HELLO 42», красным прямоугольником и синим кругом: 2B — «The text in the image
reads "HELLO 42". The shapes visible are a red rectangle on the left and a blue circle on the
right.»; 27B — «The image displays the text "HELLO 42" above a red square and a blue circle.»

Не поддерживаются: видео, deepstack-мерджеры (Qwen3-VL), GIF/WebP, загрузка картинок по
http(s).

## Спекулятивное декодирование

Декодирование по одному токену упирается в память: на каждый токен читаются все веса
(у Bonsai-2.5-27B — 6.7 ГБ, на Pi 5 это ~0.56 с). Проход по нескольким токенам читает веса
один раз, поэтому trit угадывает несколько следующих токенов дёшево и проверяет их одним
проходом большой модели: каждая угаданная позиция, с которой модель согласна, — почти
бесплатный токен. Источники догадок:

* `--lookup` — prompt lookup: последний n-грамм контекста (от 8 токенов, или от
  `--lookup-ngram`, если он больше, до `--lookup-ngram`; по умолчанию 2 токена) ищется в
  более раннем тексте, и догадкой становится его продолжение. Не нужна вторая модель; очень
  эффективно для правки кода, цитат и JSON, где модель переписывает куски промпта.
* `--draft малая.trit` — черновая модель с **тем же токенизатором** (проверяется при
  загрузке: общие токены и `<|im_end|>` должны совпадать, иначе отказ; токены, добавленные в
  конец словаря одной из моделей, — например, аудио-токены Bonsai 2.5, которых нет у
  Bonsai 2, — не мешают). Она идёт на несколько токенов впереди (жадно, а при сэмплинге без
  ограничений — сэмплируя) и держит свой кэш в синхроне с основной моделью. Если её контекст
  короче, она угадывает, пока разговор в него помещается, дальше — только lookup (или
  обычное декодирование).

Вместе: догадка из prompt lookup, если она нашлась, иначе — черновая модель. С `--draft`
lookup по умолчанию ищет только n-граммы из 8 токенов: после короткого совпадения («of
the», скобки в коде) черновая модель угадывает лучше (Bonsai-8B + 1.7B, 160 токенов:
с `--lookup-ngram 2` на 2–20% больше проходов, чем с одной черновой моделью), а длинное
совпадение — кусок переписываемого промпта — угадывает не хуже и бесплатно. `--draft-max N`
— сколько токенов угадывать за проход (по умолчанию 5, не больше 255); длина подстраивается
под принятие (после полностью принятого прохода +1, после отказа — принятые + 1),
`--draft-fixed` отключает подстройку. Флаги есть у `generate`, `chat`, `serve` и `bench`.

**Результат не меняется.** В каждой угаданной позиции токен выбирается ровно так же, как без
догадок (тот же сэмплер, штраф за повтор по истории до этой позиции, ограничения
function calling / `response_format`), и догадка принимается, только если совпала с ним:
жадная генерация (`--temp 0`) совпадает с обычной токен в токен, а сэмплинг сохраняет
распределение модели. Для детерминированных догадок это и есть спекулятивный сэмплинг с
`q` = one-hot (принять `x` с вероятностью `p(x)`, иначе взять токен из `p` без `x`);
догадки, просэмплированные черновой моделью из `q`, принимаются с вероятностью
`min(1, p(x)/q(x))`, а при отказе токен берётся из `normalize(max(0, p − q))`. Под
ограничением (вызов инструментов, JSON) черновая модель и lookup предлагают только токены,
которые ограничение допускает. EOS, стоп-токены и стоп-строки, `max_tokens`, конец
контекста и отключение клиента обрезают вывод внутри принятой серии там же, где и без
спекуляции. Статистика — в выводе `generate`/`chat`/`bench`
(`draft: 127 tokens, 78 accepted (61.4%); 50 passes for 128 tokens`) и в `timings`
сервера (`draft_n`, `draft_n_accepted`).

**Откат рекуррентного состояния.** Слои внимания просто укорачивают KV-кэш, а состояние
Gated DeltaNet назад не отматывается. Поэтому у каждой головы два слота состояния: первый
спекулятивный проход пишет результат в запасной слот вместо записи на место (первый шаг
рекуррентности читает исходный слот и пишет затухшее состояние в запасной — без
отдельного копирования), а сохранённое исходное состояние и записанные входы каждой
позиции (`q`, `k`, `v` после свёртки, гейты затухания и `β`, входы свёртки) позволяют при
отказе вернуться точно: из исходного слота заново проигрывается рекуррентность только
принятых позиций, без единой проекции. Цена для Bonsai-2.5-27B (48 слоёв × 48 голов ×
128×128 f32 ≈ 150 МБ состояния): запись в запасной слот добавляет ~150 МБ трафика к
6.7 ГБ весов (~2%), при отказе проигрывание читает и пишет состояние ещё раз (~4.5%);
входы позиций — ~4 МБ на угаданный токен. Запасные слоты занимают память, только когда
спекуляция включена (+150 МБ у 27B). Черновая гибридная модель откатывается так же;
снимок промпта (`<|im_start|>assistant`) продолжает работать.

Bonsai-2.5-27B с черновой Ternary-Bonsai-2-2B (тот же словарь на 248320 токенов) на Pi 5:

```bash
trit convert path/to/Ternary-Bonsai-2-2B-mlx-2bit bonsai-2-2b.trit
```

```bash
trit serve -m bonsai-25-27b.trit --draft bonsai-2-2b.trit --lookup --no-think --host 0.0.0.0 --ctx 8192
```

```bash
trit chat -m bonsai-25-27b.trit --draft bonsai-2-2b.trit --lookup --no-think
```

На Pi на 16 ГБ места хватает обеим моделям (6.7 + ~0.6 ГиБ весов, кэши — сотни МБ).

Замеры на x86 (4 потока AVX2, `--temp 0`, вывод во всех случаях побайтно совпадает с
обычной генерацией; хост делили с другими задачами, разброс между повторами ±20%):

| Модель | Задача | Без спекуляции | Со спекуляцией | Принято догадок | Токенов на проход |
|---|---|---|---|---|---|
| Bonsai-8B + `--draft` Bonsai-1.7B | написать функцию, 128 токенов | 3.9–5.4 tok/s | 4.2–5.2 tok/s | 61–72% | 2.6 |
| Bonsai-8B, `--lookup` | переименовать переменную в функции на 40 строк | 5.0 tok/s | 8.4 tok/s | 78% | 3.1 |
| Bonsai-2.5-27B + `--draft` Bonsai-2-2B | написать функцию, 96 токенов | 1.47–1.48 tok/s | 1.60–1.90 tok/s | 66% | 2.9 |
| Bonsai-2.5-27B + `--draft` Bonsai-2-2B `--lookup` | то же | 1.47–1.48 tok/s | 1.89–1.98 tok/s | 66% | 2.9 |
| Bonsai-2.5-27B + `--draft` Bonsai-2-2B | переименовать переменную в функции на 23 строки | 1.38–1.51 tok/s | 1.85–1.94 tok/s | 64% | 2.8 |
| Bonsai-2.5-27B, `--lookup` | то же | 1.38–1.51 tok/s | 1.72–1.84 tok/s | 57% | 1.7 |

(строки 27B — два прогона каждого варианта подряд, вперемешку; load average 4–5 на 4 ядрах.)

**Чего ждать на Pi.** Проход по `k + 1` токенам сейчас стоит заметно больше одного: ядра
trit распаковывают тернарные веса заново для каждого токена (в `trit bench --dim 5120` ядро
Planar2 int8 на 32 токенах стоит ~34 одного токена), так что каждый лишний токен в проходе
добавляет почти целый токен вычислений. Поэтому даже при 2.9 токена на проход 27B с
черновой 2B на x86 быстрее лишь в ~1.3 раза, а у 8B проход по 6 токенам — ~2.5 обычных.
На Pi 5 одиночный токен упирается в чтение весов (~1.75 tok/s у Bonsai-2.5-27B), и выигрыш
от спекуляции с нынешними ядрами на Pi не измерен; ожидать стоит того же порядка, что на
x86 (~1.2–1.4×), или меньше, если вычисления одного токена на Cortex-A76 близки по времени
к чтению весов. Формула «токенов на проход × 1.75 tok/s» (~3 tok/s с черновой 2B, 5–8 tok/s
для правки кода с `--lookup`) — это потолок для ядер, которые распаковывают веса один раз на
несколько токенов; в этой версии их нет.

## Сервер для coding-инструментов и агентов

`trit serve` — OpenAI-совместимый сервер без внешних зависимостей, в том числе когда модель
работает на Raspberry Pi. Он поддерживает нативный function calling (`tools` / `tool_calls`)
и структурированный вывод (`response_format`), поэтому работают и агентные клиенты:
opencode, агентный режим Continue, Cline (нативные и XML-инструменты), aider, OpenAI
Agents SDK, LangChain, SDK `openai` для Python/JS и curl.

```bash
trit serve -m bonsai-8b.trit --host 0.0.0.0 --port 8080 --ctx 8192 --no-think
```

| Эндпоинт | Что делает |
|---|---|
| `POST /v1/chat/completions` | чат: `messages` (`system`/`developer`/`user`/`assistant`/`tool`, строка или массив частей `{type: "text", text}` и `{type: "image_url", image_url: {url: "data:image/…;base64,…"}}` — см. [«Изображения»](#изображения-vision-language-модели-qwen35); у `assistant` — `tool_calls` и `reasoning_content`), `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, устаревшие `functions`/`function_call`, `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `stream`, `stream_options.include_usage` |
| `POST /v1/completions` | продолжение текста (`prompt` — строка или id токенов), те же параметры сэмплинга |
| `POST /completion` | llama.cpp-стиль (`prompt`, `n_predict`, `stream`) |
| `GET /v1/models`, `GET /v1/models/{id}` | id модели — имя файла без расширения; поле `model` в запросах может быть любым |
| `GET /health` | проверка живости (без ключа) |

Префикс `/v1` можно опускать. Незнакомые поля (`presence_penalty`, `store`, …) игнорируются;
ошибки возвращаются в формате OpenAI `{"error": {"message", "type"}}` (400 — например, для
`tool_choice` с неизвестной функцией или некорректной JSON-схемы). Запросы обслуживаются
по одному; весь запрос должен прийти за 60 с, а генерация без стриминга прерывается, если
клиент отключился. Чат без `max_tokens` генерирует до конца ответа (в пределах контекста).

* **Шаблон чата** — `--template auto|plain|chatml`: `auto` выбирает ChatML, если в токенизаторе
  есть `<|im_start|>`/`<|im_end|>` (Qwen), иначе префиксы `--user-prefix`/`--assistant-prefix`.
  У моделей с токеном `<think>` ответ по умолчанию начинается с рассуждения (`<think>\n`
  в конце промпта — раскладка шаблона Maple); рассуждение отдаётся отдельно в
  `message.reasoning_content` (как в DeepSeek/vLLM), ответ — в `content`. `--no-think`
  подставляет пустой блок `<think>\n\n</think>\n\n` — раскладка шаблона Ternary-Bonsai,
  которая обучена без рассуждений, поэтому **Bonsai запускайте с `--no-think`**. Шаблон из
  `.trit` не читается, семейство выбирается этим флагом.
* **Кэш префикса** — coding-ассистенты каждый ход присылают весь диалог заново. Сервер держит
  один KV-кэш на `--ctx` токенов (по умолчанию максимум модели, не больше 8192), находит
  самый длинный общий префикс с прошлым запросом и считает только новый хвост. Сколько
  токенов взято из кэша, видно в `usage.prompt_tokens_details.cached_tokens` и
  `timings.cache_n`; результат совпадает с вычислением с нуля. Описание инструментов стоит
  в начале системного промпта и зависит только от `tools`, так что длинный список
  инструментов агента считается один раз.
* **Стриминг** — `"stream": true` даёт Server-Sent Events (`data: {chunk}` … `data: [DONE]`);
  куски текста не режут UTF-8-символы и никогда не содержат стоп-строк и разметки вызовов.
  Если клиент отключился, генерация останавливается.
* **Ключ** — заголовок `Authorization: Bearer …` принимается с любым ключом; с `--api-key KEY`
  сервер требует именно его (кроме `/health`).
* **Сеть** — по умолчанию сервер слушает только `127.0.0.1`; `--host 0.0.0.0` открывает его
  в локальной сети. Запросы обслуживаются по одному (на 4 ядрах Pi параллельное
  декодирование только замедлило бы оба), у сокетов есть таймауты чтения и записи, CORS
  разрешён.
* **Спекулятивное декодирование** — `--draft малая.trit` и/или `--lookup` (см.
  [раздел выше](#спекулятивное-декодирование)): ответы те же, включая вызовы инструментов и
  JSON под ограничениями; принятие видно в `timings.draft_n` / `timings.draft_n_accepted`.
* `-n` задаёт длину ответа по умолчанию для `/v1/completions` и `/completion`; чат без
  `max_tokens` генерирует до конца реплики (в пределах контекста).

### Вызов инструментов (function calling)

Инструменты передаются модели так, как её учили: промпт побайтно совпадает с выводом её
собственного Jinja-шаблона в `transformers` (Qwen3/Bonsai и Maple; сверка —
`tests/chat_templates.rs`). Описания функций идут в системный промпт в формате Hermes
(`<tools>…</tools>`), модель отвечает блоками

```text
<tool_call>
{"name": "get_weather", "arguments": {"city": "Paris"}}
</tool_call>
```

а сервер возвращает их как OpenAI `message.tool_calls` (`id` вида `call_…`, `type: "function"`,
`function.arguments` — JSON-строка) с `finish_reason: "tool_calls"`; текст вне вызовов идёт в
`content` (`null`, если его нет). Результаты инструментов (`role: "tool"`) возвращаются
модели блоками `<tool_response>`, несколько подряд — в одном ходе.

**Ограниченное декодирование.** Маленькие модели часто ошибаются в JSON, поэтому каждый
сэмплированный токен проверяется автоматом: как только модель открыла `<tool_call>`,
допускается только объект `{"name": <одна из функций>, "arguments": <объект по её схеме
parameters>}` и закрывающий тег. Поддерживаются `type` (в том числе массивы типов),
`properties`, `required`, `additionalProperties`, `items`, `enum`, `const`, `anyOf`/`oneOf`,
`nullable` и локальные `$ref` (`#/$defs/…`); прочие ключевые слова игнорируются. Обычно
модель и так выбирает допустимый токен (на Bonsai-1.7B скорость декодирования с ограничением
и без одинакова, ~14 tok/s); если нет, токен маскируется и сэмплируется заново, а затем
перебираются самые вероятные кандидаты.
Конец ответа возможен, только когда JSON завершён; если до `max_tokens` или конца
контекста остаётся мало токенов, сервер сам дописывает кратчайшее корректное завершение,
так что вызов всегда разбирается.

| `tool_choice` | Поведение |
|---|---|
| `"auto"` (по умолчанию) | модель решает сама: текст и/или вызовы |
| `"none"` | инструменты видны модели, но `<tool_call>` запрещён |
| `"required"` | ответ обязан начаться с вызова (`<tool_call>` подставляется в промпт, после рассуждения — навязывается) |
| `{"type": "function", "function": {"name": "f"}}` | вызов именно `f` (имя тоже подставляется) |

`parallel_tool_calls: false` разрешает не больше одного вызова за ответ (по умолчанию —
сколько угодно, через перевод строки, как в шаблоне Qwen). При стриминге вызов приходит
в `delta.tool_calls`: сначала `{index, id, type, function: {name, arguments: ""}}`, как только
известно имя, затем куски `function.arguments` по мере генерации. Без `tools` в запросе
текст ответа не разбирается.

**Структурированный вывод.** `response_format: {"type": "json_object"}` делает весь ответ
JSON-объектом, `{"type": "json_schema", "json_schema": {"schema": …}}` — объектом по схеме
(после рассуждения, если оно включено). В системный промпт добавляется короткая инструкция
«Respond with a JSON object only…» со схемой.

Проверено на Ternary-Bonsai-8B и 1.7B (`--no-think`) с SDK `openai`, OpenAI Agents SDK и
LangChain (`bind_tools`, в том числе стриминг): модель вызывает `get_weather`/`read_file`,
получает результат и отвечает текстом; стриминг вызова и `json_schema` тоже работают. Ограничения: модели других семейств (Llama 3, Mistral) со
своим форматом вызовов не поддерживаются — используется только формат Hermes/Qwen; схема
задаёт структуру, но не `pattern`, `format`, `minLength`, `minimum` и подобные ограничения.

### Клиенты

Любой OpenAI-совместимый клиент настраивается на базовый URL `http://<pi>:8080/v1` с
произвольным ключом:

```bash
curl -s http://raspberrypi.local:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Weather in Paris?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://raspberrypi.local:8080/v1", api_key="anything")
reply = client.chat.completions.create(model="bonsai", messages=[{"role": "user", "content": "Hi"}])
print(reply.choices[0].message.content)
```

**opencode** (`opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "trit": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "trit",
      "options": { "baseURL": "http://raspberrypi.local:8080/v1", "apiKey": "anything" },
      "models": { "bonsai-8b": { "name": "Bonsai 8B (trit)", "limit": { "context": 8192, "output": 2048 } } }
    }
  }
}
```

**Continue** (агентный режим, `config.yaml`):

```yaml
models:
  - name: Bonsai 8B (trit)
    provider: openai
    model: bonsai-8b
    apiBase: http://raspberrypi.local:8080/v1
    apiKey: anything
    roles: [chat, edit, apply]
    capabilities: [tool_use]
```

**Cline** — провайдер «OpenAI Compatible», тот же базовый URL, любой ключ и имя модели;
работают и нативные вызовы инструментов, и XML-инструменты Cline (они идут обычным текстом).

**aider** (правки идут текстом, function calling не нужен):

```bash
OPENAI_API_BASE=http://raspberrypi.local:8080/v1 OPENAI_API_KEY=anything aider --model openai/bonsai
```

**OpenAI Agents SDK**:

```python
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool, set_tracing_disabled
from openai import AsyncOpenAI

set_tracing_disabled(True)
client = AsyncOpenAI(base_url="http://raspberrypi.local:8080/v1", api_key="anything")

@function_tool
def get_weather(city: str) -> str:
    return f"18°C and sunny in {city}"

agent = Agent(name="assistant", tools=[get_weather], model=OpenAIChatCompletionsModel(model="bonsai", openai_client=client))
print(Runner.run_sync(agent, "What's the weather in Paris?").final_output)
```

**LangChain**:

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def get_weather(city: str) -> str:
    """Get the current weather in a city."""
    return f"18°C in {city}"

llm = ChatOpenAI(base_url="http://raspberrypi.local:8080/v1", api_key="anything", model="bonsai")
print(llm.bind_tools([get_weather]).invoke("Weather in Paris?").tool_calls)
```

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
