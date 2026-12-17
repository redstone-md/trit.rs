# Библиотека: API в стиле PyTorch

*[English version](../library.md) · [README](../../README.ru.md)*

Команда `trit` построена на библиотечном крейте (`use trit::prelude::*`), которым можно
пользоваться и самостоятельно: N-мерные тензоры с autograd, модули `nn` с тернарными слоями,
оптимизаторы, загрузчики данных и токенизаторы и тот же движок инференса, что у команды.
Здесь перечислено, что даёт каждый модуль, и как устроено обучение; rustdoc
(`cargo doc --open`) описывает весь API, а [ARCHITECTURE.ru.md](../../ARCHITECTURE.ru.md#слои) —
основные типы.

## Модули

* **Tensor + autograd** — N-мерные тензоры с обратным распространением, broadcasting,
  `matmul`, `softmax`, `permute`, `narrow`, `cat`, операторы `+ - * /`, `no_grad`,
  `gradcheck`.
* **nn** — `Module`/`Forward`, `Linear`, `BitLinear` (STE-квантизация весов и int8-активации),
  `PackedBitLinear`, `Embedding`, `RMSNorm`, `Dropout`, `Sequential`, `ModuleList`, `LoRA`,
  `RotaryEmbedding`; `state_dict` / `load_state_dict`, `train()` / `eval()`, заморозка.
* **functional** — слитые операции с собственным backward: linear, attention (GQA, causal),
  RoPE, RMSNorm, embedding, cross-entropy, dropout, BCE/MSE.
* **optim** — AdamW (decoupled weight decay), SGD (momentum/Nesterov), группы параметров,
  cosine/linear warmup, `clip_grad_norm`, сохранение состояния.
* **data / tokenizer** — mmap-датасеты токенов, примеры для обучения с учителем (JSON Lines,
  промпты не входят в loss), `DataLoader` с перемешиванием, эпохами и возобновляемой
  позицией, обучаемый byte-level BPE, символьный токенизатор и HuggingFace `tokenizer.json`
  (только byte-level BPE, см. [Токенизаторы](conversion.md#токенизаторы)).
* **models** — инференс трансформеров с тернарными проекциями и KV-кэшем; имена параметров
  совпадают с HuggingFace-чекпоинтами; визуальная башня Qwen3.5 (Ternary-Bonsai 2/2.5) с
  M-RoPE для изображений в промпте. Семейства моделей: [Поддерживаемые
  архитектуры](architectures.md).
* **kernels** — f32 GEMM, слитые 2-битные тернарные ядра (AVX2 `maddubs` / AVX-VNNI
  `vpdpbusd`, NEON `sdot` по int8-активациям и FMA по f32; тайлы до 4 токенов — проверка
  спекуляции, prefill — делят каждый распакованный блок весов), блочный тайловый f32 GEMM
  (визуальные энкодеры, градиенты по входу в LoRA, декодируемые прямо из 2-битных кодов),
  f16/bf16-ядра (F16C на x86-64, NEON на AArch64), внимание с KV-кэшем в f16/bf16/f32;
  короткие циклы декодирования идут на собственном spin-пуле потоков, остальное — на rayon.
* **io** — safetensors, чекпоинты обучения, упакованный `.trit` (mmap, zero-copy для
  `ternary2` и f16/bf16-тензоров, CRC-32 на тензор), потоковый импорт GGUF, потоковая
  конвертация HuggingFace (шардированные, bf16 и FP8-чекпоинты), которая никогда не держит
  всю модель в RAM, файлы LoRA-адаптеров, хранящиеся отдельно от базовой модели.
* **inference** — жадная генерация и сэмплирование с temperature, top-k/top-p/min-p,
  штрафом за повторы, спекулятивное декодирование (черновая модель, MTP-голова, поиск по
  промпту), кэш промптов, переживающий перезапуск сервера.
* **improve** — семейства задач с машинной проверкой, воспроизводимые по seed прогоны и
  метрики pass@1/pass@k/maj@k (`trit eval-tasks`); раунды самоулучшения, которые обучают
  LoRA-адаптеры на проверенных ответах и оставляют те, что принял статистический гейт
  (`SelfTrainer`, `trit improve`). См. [Самоулучшение](improve.md).
* **gpu** (опционально, `--features gpu`) — переносимый бэкенд на wgpu (Vulkan/Metal/DX12) для
  W2A8-проекций одного токена или пакета (prefill, спекулятивная проверка, эксперты MoE): те
  же упакованные 2-битные веса, загруженные один раз, декодируются в регистрах шейдера и
  переиспользуются для тайла токенов. Прозрачный откат на CPU. См. [GPU](gpu.md).

## Цикл обучения

[Пример](../../README.ru.md#использовать-как-библиотеку) из README учит тернарный скрытый слой
XOR; `examples/xor.rs` — та же сеть с фиксированным seed и без weight decay, которая ещё
печатает loss и предсказания.

Тензоры записывают операции на локальную ленту; `backward()` проходит её в обратном порядке.
Параметры модулей общие и изменяемые, поэтому оптимизаторы обновляют их на месте.

## Целая языковая модель

Обучить, экспортировать в `.trit`, загрузить упакованную модель и генерировать (программа
целиком, с токенизатором, загрузчиками данных, оптимизатором и расписанием, —
`examples/tiny_lm.rs`):

```rust
let model = Transformer::new(TransformerConfig::preset("tiny", tokenizer.vocab_size())?)?;
let mut trainer = Trainer::new(&model, Box::new(optimizer), Box::new(schedule), TrainerConfig::default());
trainer.fit(&mut train_loader, Some(&mut val_loader), |event| { /* журнал, сохранение */ })?;

export_trit("model.trit", &model, Some(&tokenizer), &ExportOptions::default())?;
let packed = load_model("model.trit", &LoadOptions::default())?.model;
let mut generator = Generator::new(&packed, 512)?;
let out = generator.generate(&tokenizer.encode("The "), &GenerationConfig::default(), |_| true)?;
```

## Запуск примеров

```bash
cargo run --release --example xor
cargo run --release --example tiny_lm -- text.txt
```
