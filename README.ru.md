<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
  <img alt="trit и три значения веса: −1, 0 и +1" src="docs/assets/banner-light.svg">
</picture>

**Тернарный фреймворк глубокого обучения и движок LLM в духе llama.cpp, написанный на Rust.**<br>
Модели с весами `{-1, 0, +1}` (BitNet b1.58): обучайте их с нуля, дообучайте LoRA,
конвертируйте из HuggingFace или GGUF и запускайте на обычном CPU: без BLAS, GPU не нужен.

[![CI](https://github.com/redstone-md/trit.rs/actions/workflows/ci.yml/badge.svg)](https://github.com/redstone-md/trit.rs/actions/workflows/ci.yml)
[![Лицензия: MIT или Apache-2.0](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-59636e)](#лицензия)
[![Rust 1.91+](https://img.shields.io/badge/rust-1.91%2B-c2410c?logo=rust)](docs/ru/building.md)
[![Linux, macOS, Windows](https://img.shields.io/badge/os-Linux%20%7C%20macOS%20%7C%20Windows-0f766e)](.github/workflows/ci.yml)

[Быстрый старт](#быстрый-старт) · [Что умеет](#что-умеет) · [Модели](#модели) ·
[Библиотека](#использовать-как-библиотеку) · [Документация](#документация)

[English](README.md) · **Русский**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/demo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/demo-light.svg">
  <img alt="Терминал, в котором запущен trit generate -m bonsai.trit -p &quot;The capital of France is&quot; -n 32. Он печатает: The capital of France is Paris, which is known for its rich history and cultural significance. Paris has been a major city for centuries, and it is home to many famous landmarks, including. Затем время: 5 токенов промпта со скоростью 74,64 токена в секунду, 32 сгенерированных токена со скоростью 44,85." src="docs/assets/demo-light.svg">
</picture>

<sub>Замер на 4 потоках ВМ Xeon с 4 vCPU на 2,3 ГГц, общей с другими задачами.</sub>

</div>

## Зачем trit

- **Обучает тернарные модели, а не только запускает их.** Обучение с нуля, дообучение LoRA в
  файлы адаптеров в мегабайты и оценка — в том же бинарнике, что и чат, и OpenAI-совместимый
  сервер.
- **2-битные веса, целочисленная арифметика.** Каждый вес проекций — это −1, 0 или +1 с
  масштабом, так что модель на 1.7B — это файл в 439 MiB, а умножение матриц сводится к
  целочисленным скалярным произведениям с int8-активациями
  ([как это работает](#как-это-работает)).
- **Хватает обычного CPU.** Тернарные ядра для AVX2, VNNI и NEON выбираются во время
  выполнения; сборка по умолчанию — без BLAS и без кода на C, GPU не нужен.
- **Один файл, без копирования.** Файл `.trit` хранит веса в той раскладке, которую читают
  ядра, и отображается в память, так что веса никогда не копируются.
- **Честно о качестве.** Тернаризация обычной bf16-модели её ухудшает; trit лучше всего
  работает с моделями, обученными тернарными, а его конвейер обучения и LoRA существует,
  чтобы таких моделей стало больше ([почему](docs/ru/conversion.md#качество-честное-предупреждение)).

## Коротко в цифрах

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ru/size-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/ru/size-light.svg">
  <img alt="Ternary-Bonsai-1.7B на диске: 3281 MiB в f16 (посчитано по 1,72 млрд параметров), 596 MiB в опубликованном GGUF TQ2_0, 439 MiB в файле .trit — в 7,5 раза меньше, чем f16, — и 33 MiB у LoRA-адаптера ранга 16 на всех проекциях." src="docs/assets/ru/size-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ru/speed-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/ru/speed-light.svg">
  <img alt="trit против llama.cpp на одном и том же GGUF Ternary-Bonsai-1.7B TQ2_0 на общей ВМ с 4 vCPU Xeon, медиана 10 прогонов в токенах в секунду: декодирование 128 токенов — 13,76 против 8,01 в 1 поток (в 1,72 раза, по самым быстрым прогонам в 1,71) и 38,77 против 23,69 в 4 потока (в 1,64 раза, по самым быстрым в 1,63); prefill 128 токенов — 43,84 против 30,51 в 1 поток (в 1,44 раза, по самым быстрым в 1,60) и 138,29 против 113,56 в 4 потока (в 1,22 раза, по самым быстрым в 1,09); перплексия 33,475 против 33,471 на 5100 токенах WikiText-2." src="docs/assets/ru/speed-light.svg">
</picture>

<sub>Замер на общей облачной ВМ: 4 vCPU Intel Xeon @ 2,10 ГГц под KVM, кроме бенчмарка на ней
ничего не работало. trit ÷ llama.cpp, медиана 10 чередующихся прогонов (по самым быстрым
прогонам — в скобках): декодирование 1,72× (1,71×) в 1 поток, 1,61× (1,58×) в 2 и 1,64× (1,63×)
в 4; prefill, заново измеренный после работы над prefill в `d3f5a53`, — 1,44× (1,60×),
1,33× (1,31×) и 1,22× (1,09×). Соседи по хосту дают разброс отдельных прогонов 8–56%,
и всё же все пары прогонов достались trit, и в prefill, и в декодировании — в последнем
отчасти потому, что trit упаковывает в 2 бита и выходную голову.
Методика, все прогоны и как воспроизвести: [BENCHMARKS.md](BENCHMARKS.md) (на английском).</sub>

## Быстрый старт

Соберите бинарник `trit` и скачайте тернарную модель (со сверкой sha256, в `models/`):

```bash
git clone https://github.com/redstone-md/trit.rs && cd trit.rs
cargo install --path .   # Rust 1.91 или новее
scripts/bench/fetch.sh   # Ternary-Bonsai-1.7B, 596 MiB
```

Нет bash? Скачайте
[Ternary-Bonsai-1.7B-TQ2_0.gguf](https://huggingface.co/ewchampion/Ternary-Bonsai-1.7B-TQ2_0-GGUF)
в `models/`. Сконвертируйте модель один раз (2-битные веса, 439 MiB), а потом разговаривайте с
ней или поднимите сервер:

```bash
trit convert models/Ternary-Bonsai-1.7B-TQ2_0.gguf bonsai.trit
trit generate -m bonsai.trit -p "The capital of France is" -n 32
trit chat -m bonsai.trit
trit serve -m bonsai.trit --port 8080   # OpenAI-совместимый API
```

```bash
curl localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user",
       "content": "Say hello in one word."}]}'
```

GGUF-файл запускается и как есть (`trit chat -m model.gguf` конвертирует его при загрузке). Все
команды: [Командная строка](docs/ru/cli.md); модели крупнее, до 27B: [Тернарные модели](docs/ru/models.md).

Без клонирования: `curl -fsSL https://raw.githubusercontent.com/redstone-md/trit.rs/main/scripts/install.sh | sh`
ставит готовый бинарник (или собирает его), а модель (596 MiB) скачивается так:

```bash
curl -L --create-dirs -o models/Ternary-Bonsai-1.7B-TQ2_0.gguf https://huggingface.co/ewchampion/Ternary-Bonsai-1.7B-TQ2_0-GGUF/resolve/666db9813c38d60775c36ebe99c977b3bd9dbf0b/Ternary-Bonsai-1.7B-TQ2_0.gguf
```

Нет своей машины? [Ноутбук быстрого
старта](notebooks/quickstart.ipynb) работает на бесплатном CPU Kaggle или Colab
([Бесплатные вычисления](docs/ru/free-compute.md)): [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/redstone-md/trit.rs/blob/main/notebooks/quickstart.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/redstone-md/trit.rs/blob/main/notebooks/quickstart.ipynb)

<details>
<summary><b>Или обучите модель с нуля</b></summary>

```bash
trit tokenizer -i corpus/ -o tok.json --vocab-size 4096
trit tokenize -i corpus/ -o data.bin --tokenizer tok.json
trit train -d data.bin --tokenizer tok.json --preset tiny \
  --seq-len 256 -b 16 --steps 2000 -o runs/tiny
trit generate -m runs/tiny/model.trit -p "Once upon a time"
```

`trit plan --memory 11GiB -b 1 --seq-len 1024` находит самую большую модель, которую можно
обучить в бюджете памяти. Подробнее: [Обучение с нуля](docs/ru/cli.md#обучение-с-нуля).

</details>

## Что умеет

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ru/pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/ru/pipeline-light.svg">
  <img alt="Конвейер: модели HuggingFace (safetensors или MLX) и GGUF проходят через trit convert, корпус текста — через trit tokenize и trit train, и получается один отображаемый в память model.trit с 2-битными весами. Его запускают generate, chat, serve, bench, perplexity и eval-tasks; trit finetune делает из него LoRA-адаптер в мегабайты, который подключает --adapter." src="docs/assets/ru/pipeline-light.svg">
</picture>

| | Что это даёт |
|---|---|
| **Запуск** | `generate` и `chat`; спекулятивное декодирование с черновой моделью, MTP-головой или поиском по промпту; изображения для vision-моделей Qwen3.5 → [CLI](docs/ru/cli.md#генерация-чат-и-перплексия) · [Спекуляция](docs/ru/speculative.md) · [Изображения](docs/ru/vision.md) |
| **Сервер** | OpenAI-совместимый API: стриминг, вызов инструментов, JSON-вывод, кэш промптов; с ним работают opencode, Continue, Cline, aider → [Сервер](docs/ru/server.md), [Вызов инструментов](docs/ru/tool-calling.md) |
| **Обучение** | тернарные трансформеры с нуля на CPU; `trit plan` подбирает модель под бюджет памяти → [CLI](docs/ru/cli.md#обучение-с-нуля) · [Бюджеты](docs/ru/how-it-works.md#сколько-можно-обучить) |
| **Дообучение** | LoRA на замороженных тернарных весах, на потоке токенов или размеченных примерах; файлы адаптеров в мегабайты; pass@k в&nbsp;`eval-tasks` → [Дообучение](docs/ru/training.md) |
| **Самоулучшение** | `improve`: LoRA-адаптеры, обученные на собственных проверенных ответах модели на задачи с машинной проверкой; каждый остаётся, только если его принимает статистический тест на отложенных задачах → [Самоулучшение](docs/ru/improve.md) |
| **Конвертация** | HuggingFace (bf16, FP8, MLX) и GGUF в `.trit`, потоково, никогда не держа всю модель в RAM → [Конвертация](docs/ru/conversion.md) |
| **GPU** | опциональный бэкенд на wgpu (Vulkan, Metal, DX12) для тернарных проекций, с откатом на CPU → [GPU](docs/ru/gpu.md) |
| **Raspberry&nbsp;Pi** | ядра NEON; локальный ассистент для кода на Pi 4 или 5 → [Raspberry Pi](docs/ru/raspberry-pi.md) |
| **Библиотека** | крейт в стиле PyTorch: тензоры с autograd, `nn`, `optim`, загрузчики данных, токенизаторы → [Библиотека](docs/ru/library.md) |

## Модели

Лучше всего trit работает с моделями, обученными тернарными; их веса переносятся без потерь:

- **Ternary-Bonsai 1.7B, 4B и 8B** (Qwen3): файлы `.trit` от 439 MiB до 2,03 GiB, которым
  нужно от ~0,5 GB (1.7B) до ~2,3 GB (8B) памяти.
- **Ternary-Bonsai 27B и 2.5-27B** (гибриды Qwen3.5/3.6): 6,66 и 6,71 GiB, самые сильные
  тернарные модели для кода.
- **Maple-Preview 20B-A1.5B**, смесь экспертов: ~6,5 GB, на токен активны ~1,5 млрд из 20 млрд
  параметров.

Обычные чекпоинты тоже конвертируются — из HuggingFace (bf16, FP8, MLX) или GGUF:
Llama-подобные плотные модели, семейства ниже и архитектуры GGUF из
[Конвертации моделей](docs/ru/conversion.md#gguf--trit). Тернаризация ухудшает их качество
([почему](docs/ru/conversion.md#качество-честное-предупреждение)).

| Семейства | Статус |
|---|---|
| Gemma 4 · GLM-4.x MoE · MLA: GLM-4.7-Flash, GLM-5.x, DeepSeek-V2/V3, Kimi K2/K3 · DSA: DeepSeek-V3.2 · Kimi Linear · GLM-5.3-Flash · Qwen4 MoE | сверка с эталоном: логиты совпадают с эталонными реализациями |
| Qwen3, Qwen3-MoE, Maple · гибриды Qwen3.5/3.6 (Gated DeltaNet) | базовая поддержка: тесты само&shy;согласованности |

Команды, память и скорости: [Тернарные модели](docs/ru/models.md); механизмы, FP8 и
ограничения: [Поддерживаемые архитектуры](docs/ru/architectures.md).

## Как это работает

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ru/ternary-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/ru/ternary-light.svg">
  <img alt="Четыре шага. 1: чекпоинт хранит каждый вес в 16 битах. 2: каждый вес делится на средний модуль весов и округляется до −1, 0 или +1. 3: каждый тернарный вес занимает 2 бита, по четыре в байте, — в 8 раз меньше бит, чем в f16. 4: на int8-активациях +1 прибавляет, 0 пропускает, −1 вычитает — целочисленными скалярными произведениями AVX2, AVX-VNNI и NEON." src="docs/assets/ru/ternary-light.svg">
</picture>

Квантизация, 2-битная упаковка, ядра и формат `.trit` подробно:
[Как это работает](docs/ru/how-it-works.md) · [Архитектура](ARCHITECTURE.ru.md).

## Использовать как библиотеку

```bash
cargo add tritlm --git https://github.com/redstone-md/trit.rs
```

Пакет называется `tritlm`, крейт импортируется как `trit`. Сеть со скрытым тернарным слоем
учит XOR, в стиле PyTorch:

```rust
use trit::prelude::*;

fn main() {
    let net = Sequential::new()
        .push(BitLinear::new(2, 16, false)) // тернарные веса
        .push(Activation::Gelu)
        .push(Linear::new(16, 1, true))
        .push(Activation::Sigmoid);
    let mut opt = AdamW::from_params(
        net.named_parameters(),
        AdamWConfig { lr: 0.05, ..Default::default() },
    );

    let x = Tensor::from_vec(
        vec![0., 0., 0., 1., 1., 0., 1., 1.], [4, 2]);
    let y = Tensor::from_vec(vec![0., 1., 1., 0.], [4, 1]);
    for _ in 0..500 {
        opt.zero_grad();
        let pred = net.forward(&x);
        let loss = F::binary_cross_entropy(&pred, &y);
        loss.backward();
        opt.step();
    }
    // близко к [0, 1, 1, 0]
    println!("{:?}", no_grad(|| net.forward(&x)).to_vec());
}
```

Целая языковая модель — обучение, экспорт в `.trit` и генерация — в
[`examples/tiny_lm.rs`](examples/tiny_lm.rs); все модули: [Библиотека](docs/ru/library.md).

## Документация

| Страница | Содержание |
|---|---|
| [Командная строка](docs/ru/cli.md) | все команды — от данных до запущенного сервера |
| [Бесплатные вычисления](docs/ru/free-compute.md) | Kaggle, Colab, Codespaces, Oracle Cloud: установщик, что помещается, долгие запуски |
| [Сборка](docs/ru/building.md) | релизная сборка, SIMD-ядра и `TRIT_ISA`, GPU, кросс-сборка для Raspberry Pi, NEON под QEMU |
| [Конвертация моделей](docs/ru/conversion.md) | HuggingFace и GGUF в `.trit`, параметры хранения, токенизаторы |
| [Поддерживаемые архитектуры](docs/ru/architectures.md) | Gemma 4, GLM, DeepSeek MLA/DSA, Qwen3/3.5, Kimi Linear; MoE, FP8, ограничения |
| [Тернарные модели](docs/ru/models.md) | Bonsai (Qwen3, гибриды Qwen3.5/3.6, 27B), MoE Maple-Preview, BitNet b1.58: конвертация, память, скорости |
| [Дообучение и оценка](docs/ru/training.md) | LoRA на потоке токенов и на размеченных примерах, файлы адаптеров, `eval-tasks` |
| [Самоулучшение](docs/ru/improve.md) | `trit improve`: проверенные сэмплы, свежий адаптер в каждом раунде, гейт Макнемара, возобновляемые запуски |
| [Сервер](docs/ru/server.md) | OpenAI-совместимый API, кэш промптов, вызов инструментов, рецепты для клиентов |
| [Агент](docs/ru/agent.md) | `trit agent`: модель правит проект и запускает его тесты в контейнерах |
| [Спекулятивное декодирование](docs/ru/speculative.md) | поиск по промпту, черновые модели, MTP-голова, замеры |
| [Изображения](docs/ru/vision.md) | визуальная башня Qwen3.5: CLI, сервер, точность и скорость |
| [GPU](docs/ru/gpu.md) | опциональный бэкенд на wgpu |
| [Raspberry Pi](docs/ru/raspberry-pi.md) | локальный ассистент для кода на Pi 4/5, ядро для Cortex-A72 |
| [Библиотека](docs/ru/library.md) | модули крейта и API в стиле PyTorch |
| [Как это работает](docs/ru/how-it-works.md) | квантизация, 2-битная упаковка, ядра, форматы, сколько можно обучить |
| [Эксплуатационные заметки](docs/ru/operations.md) | файлы в mmap, доступ к серверу, пропуски шагов, закрытый канал вывода |
| [Архитектура](ARCHITECTURE.ru.md) | как устроен движок, формат файла `.trit` |
| [Бенчмарки](BENCHMARKS.md) | trit против llama.cpp: методика и результаты (на английском) |
| [Изменения](CHANGELOG.md) | история версий (на английском) |

## Участие

Правила репозитория (коммиты, ветки, размер файлов, документация) — в
[CONTRIBUTING.md](CONTRIBUTING.md) (на английском); тесты запускает `cargo test`.

## Лицензия

Лицензия на выбор: [MIT](LICENSE-MIT) или [Apache-2.0](LICENSE-APACHE).
