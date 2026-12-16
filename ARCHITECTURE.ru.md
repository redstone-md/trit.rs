# TRIT — Architecture Specification (v4)

**Проект**: Trit — тернарный аналог PyTorch (тензоры, autograd, nn, optim) и движок уровня llama.cpp для тернарных (1.58-bit) ИИ-моделей
**Статус**: Реализовано (см. раздел «Реализация» в конце документа)
**Язык**: Rust
**Целевое железо**: i5-14400f, 8GB RAM (x86-64, AVX2)
**Приоритет**: Inference-first, LoRA fine-tuning second, full training — niche

---

## ФАЗА 1: Распаковка и Анализ

### Главное назначение системы

**Trit** — это standalone движок для **инференса** (primary) и **обучения** (secondary) ИИ-моделей с **тернарными весами** (`{-1, 0, 1}`), спроектированный для **максимальной производительности на commodity CPU** за счёт:

- **2-bit packing** (вычисления) и **3-bit one-hot** (архив): 2–3 бита на вес вместо 16/32 → **5x–16x экономия RAM и трафика**
- **Error detection**: CRC32 на каждый тензор + popcnt-валидация 3-битных кодов
- **Кастомные SIMD GEMM ядра**: AVX2/AVX-512/NEON для XNOR-popcount матричных умножений
- **Memory-mapped weights**: zero-copy loading, модель не загружается в RAM целиком

### Жёсткие ограничения (Hard Constraints)

| Ограничение | Значение | Комментарий |
|---|---|---|
| **Целевая архитектура** | CPU-first (x86-64, ARM64) | GPU — отдельная ветка, не primary |
| **Плотность весов** | **2 бита/вес** (`ternary2`), 3 бита в архиве (`ternary3`) | `w+1` в 2 битах; one-hot `001/010/100` в архиве |
| **Error detection** | CRC32 + popcnt при открытии файла | Проверка один раз при загрузке, не в горячем цикле |
| **SIMD** | AVX2, AVX-512, SSE4.2, NEON | Runtime-диспетчеризация по CPU features |
| **Язык** | Rust (std::arch для SIMD) | Zero-cost abstractions, memory safety |
| **Внешние зависимости** | Минимум (memmap2, rayon) | Полная автономность |
| **Формат моделей** | Свой бинарный формат (`.trit`) | Тернарные `ternary2`/`ternary3`, плотные f32/f16/bf16 |
| **Precision (обучение)** | **fp16** (hardware native через F16C) | Нет software emulation overhead |
| **RAM** | 8GB | Жёсткое ограничение |

### Архитектурные контексты (из BitNet b1.58)

- **Абсолютные значения весов**: `|W| ∈ {0, 1}` → три состояния через sign + zero
- **Absmean квантизация**: веса делятся на `mean(|W|)` перед бинаризацией
- **Энергоэффективность**: XNOR + popcount вместо FP умножений → **71.4x снижение энергии**
- **Latent weights — необходимость**: при обучении нужен непрерывный аккумулятор для микро-градиентов (см. ФАЗА 3, Проблема staircase)

### Ответы на критические вопросы

1. **Масштаб**: 3B параметров для инференса, 3B для LoRA fine-tuning, 0.5B для full training — всё на 8GB RAM
2. **Архитектура**: Decoder-only (Gemma 4-style): GQA, RoPE, SwiGLU, RMSNorm
3. **Совместимость**: Конвертер из HuggingFace/safetensors → .trit
4. **Баланс**: **Inference-first**, LoRA second, full training — niche
5. **GPU**: Архитектура extensible; опциональный GPU-бэкенд (`--features gpu`) считает только тернарные проекции инференса (декодирование и батчи), основной путь — CPU

---

## ФАЗА 2: Архитектурный черновик

### High-Level Design

```
┌─────────────────────────────────────────────────────────────────────┐
│                          TRIT ENGINE                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │   MODEL      │    │   INFERENCE  │    │   TRAINING           │  │
│  │   LOADER     │───▶│   ENGINE     │    │   ENGINE             │  │
│  │   (.trit)    │    │   (forward)  │    │   (forward+backward) │  │
│  └──────────────┘    └──────┬───────┘    └──────────┬───────────┘  │
│                             │                       │               │
│                             ▼                       ▼               │
│                    ┌────────────────────────────────────────┐      │
│                    │         COMPUTE ABSTRACTION            │      │
│                    │     (Backend Interface: CPU/GPU)       │      │
│                    └────────────────┬───────────────────────┘      │
│                                    │                               │
│              ┌─────────────────────┼─────────────────────┐         │
│              ▼                     ▼                     ▼         │
│  ┌───────────────────┐  ┌───────────────────┐  ┌──────────────┐  │
│  │   QUANTIZATION    │  │   GEMM KERNELS    │  │   MEMORY     │  │
│  │   MANAGER         │  │   (ternary XNOR)  │  │   MANAGER    │  │
│  │   (3-bit pack)    │  │   AVX2/NEON       │  │   (mmap)     │  │
│  └───────────────────┘  └───────────────────┘  └──────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Три режима работы

| Режим | Подход | Память (3B) | Память (1B) | Целевое железо |
|---|---|---|---|---|
| **Inference** | 3-bit packed + fp16 scale | **1.5GB** | **553MB** | 8GB RAM |
| **LoRA Fine-tuning** | Frozen 3-bit + fp32 LoRA adapters | **~4GB** | **~1.5GB** | 8GB RAM |
| **Full Training** | Latent fp16 + fp32 optimizer | **6.5GB** (0.5B max) | **~2GB** | 8GB RAM (tight) |

### Компоненты и Data Flow

| Компонент | Ответственность | Interface |
|---|---|---|
| **Model Loader** | Парсинг `.trit` формата, mmap | `trit_model_load(path) → Model` |
| **Inference Engine** | Forward pass, KV-cache, decode | `trit_generate(model, prompt, params) → tokens` |
| **LoRA Engine** | Frozen weights + trainable adapters | `trit_lora_train(model, data, config) → loss` |
| **Training Engine** | Latent weights, STE, AdamW | `trit_train(model, data, config) → loss` |
| **Quantization Manager** | Float→ternary, 3-bit packing, popcnt validation | `quantize(w: &[f32]) -> TernaryMatrix` |
| **GEMM Kernels** | XNOR + popcount matrix multiply | `gemm_ternary(A, B, C, M, N, K)` |
| **Memory Manager** | mmap, arena allocation, memory budgets | `MemoryBudget::new(total_ram)` |

---

### Low-Level Детали

#### 1. Тернарная упаковка весов (3-bit encoding)

> Исходный проект. В реализации вычисления идут по 2-битному `ternary2` (см. Trade-off 1 и формат `.trit`), а описанная здесь схема — архивный `ternary3`.

**Схема кодирования** (3 бита на вес):

| Значение | Биты | Описание |
|---|---|---|
| `-1` | `001` | Negative |
| `0`  | `010` | Zero (sparsity) |
| `+1` | `100` | Positive |
| `invalid` | `011, 101, 110, 111` | Ошибка декодирования |

**Упаковка**: 2 веса в 1 байт (8 бит), 6 бит — padding/error bits:

```
Биты:   [b7 b6 b5] [b4 b3 b2] [b1 b0]
Веса:      W1         W0        reserved

Пример: 100 001 00 → +1, -1, valid
Пример: 101 010 00 → invalid, valid, valid → ERROR
```

**Почему 3 бита — правильный выбор**:

1. **Popcnt validation**: `_mm_popcnt_u8(byte) == 2` (2 weights × 1 bit each = 2 ones) — одна инструкция
2. **Bit rot защита**: Случайный flip бита `100` → `101` или `000` — оба невалидны
3. **Память**: 3B × 3 бита = **1.125GB** — приемлемо для 8GB RAM
4. **Простота**: Нет сложных lookup tables, чистая битовая арифметика

**Валидация при загрузке**:
```rust
fn validate_packed_weights(data: &[u8]) -> Result<(), IndexError> {
    for (i, &byte) in data.iter().enumerate() {
        // Каждый байт содержит 2 тернарных веса
        // Каждый 3-bit group должен содержать ровно одну единицу
        let w1 = (byte >> 5) & 0x07;
        let w0 = (byte >> 2) & 0x07;
        if w1.count_ones() != 1 || w0.count_ones() != 1 {
            return Err(IndexError::InvalidPackedWeight { byte_index: i });
        }
    }
    Ok(())
}
```

#### 2. Управление памятьью

**Memory Budget** (8GB RAM):

```
┌────────────────────────────────────────────────┐
│              MEMORY BUDGET (8GB)                │
├────────────────────────────────────────────────┤
│  OS Reserved:                    ~1GB          │
│  ┌──────────────────────────────────────────┐  │
│  │  INFERENCE MODE                          │  │
│  │  Weights (mmap, page-fault):  ~1.1GB    │  │
│  │  KV-cache (seq=2048):         ~256MB    │  │
│  │  Activations (scratch):       ~100MB    │  │
│  │  Total:                       ~1.5GB ✓  │  │
│  └──────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────┐  │
│  │  LORA FINE-TUNING MODE                   │  │
│  │  Weights (frozen, mmap):      ~1.1GB    │  │
│  │  LoRA adapters A+B (fp32):    ~384MB    │  │
│  │  AdamW state (fp32):          ~768MB    │  │
│  │  Activations:                 ~200MB    │  │
│  │  Total:                       ~2.5GB ✓  │  │
│  └──────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────┐  │
│  │  FULL TRAINING MODE (0.5B max)           │  │
│  │  Latent weights (fp16):       ~1.0GB    │  │
│  │  Gradients (fp16):            ~1.0GB    │  │
│  │  AdamW momentum (fp32):       ~2.0GB    │  │
│  │  AdamW variance (fp32):       ~2.0GB    │  │
│  │  Activations:                 ~0.5GB    │  │
│  │  Total:                       ~6.5GB ✓  │  │
│  └──────────────────────────────────────────┘  │
└────────────────────────────────────────────────┘
```

**Стратегия**: Memory-mapped weights через `mmap`, page-fault driven loading. Аллокации только для activations, KV-cache, optimizer state.

#### 3. GEMM Kernels — Тернарное умножение

**Алгоритм**: XNOR-GEMM с popcount

```
Для матриц A (M×K) и B (K×N):
  Для каждого tile (BLOCK_M × BLOCK_N):
    acc = zeros (int32 accumulators)
    Для k от 0 до K, шагом 32 (32 веса = 16 байт при 3-bit):
      a_chunk = load_32_ternary_weights(A)   // 32 sign-значения
      b_chunk = load_32_ternary_weights(B)
      xnor_result = XNOR(a_chunk, b_chunk)   // SIMD XOR
      popcount = POPCNT(xnor_result)         // Подсчёт совпадений
      acc += popcount * 2 - 32              // Конвертация в int32
    Store(acc / (scale_A * scale_B))
```

**SIMD тайлинг** (для i5-14400f, AVX2):

| Размер tile | Регистры | L1 Cache | Примечание |
|---|---|---|---|
| 32×32 | 8 × 256-bit | ~8KB | Register-light |
| **64×64** | **16 × 256-bit** | **~32KB** | **Optimal for L1** |

**Выбор**: `BLOCK_M=64, BLOCK_N=64, BLOCK_K=32` — баланс между register pressure и cache reuse.

**Striped parallelism** (против data races):
```rust
// Каждый поток обрабатывает целые строки — нет пересечений
let n_threads = rayon::current_num_threads();
let rows_per_thread = (M + n_threads - 1) / n_threads;
// Thread t пишет только в C[t * rows_per_thread .. (t+1) * rows_per_thread]
```

#### 4. Latent Quantization (для обучения — STEP 5 и далее)

**Ключевой инсайт**: Latent weights — это не "vestige of FP-мира", а фундаментальная необходимость для градиентного спуска.

**Проблема staircase** (почему нельзя обновлять тернарные веса напрямую):

```
Формула: W_{t+1} = sign(W_t - lr * grad)

Допустим: W_t = +1, lr = 1e-4, grad = 0.5
W_{t+1} = sign(1 - 0.00005) = sign(0.99995) = +1

Вес НИКОГДА не изменится. Градиент отбрасывается на каждом шаге.
```

**Решение**: Latent weights (fp16) хранят непрерывное состояние:

```
W_latent: 1.0 → 0.99995 → 0.99990 → ... → 0.4999 → -0.0001 → ternarize() → 0
```

**Forward pass**:
```rust
let latent_w = model.latent_weights[idx];        // fp16
let scale = absmean(latent_w);                    // fp16
let ternary_w = ternarize(latent_w / scale);      // {-1, 0, 1}
let output = XNOR_GEMM(input, ternary_w) * scale;
```

**Backward pass (STE)**:
```
d(loss)/d(latent_w) ≈ d(loss)/d(ternary_w) * 1/scale
```

**Почему fp16, а не bf16**:
- i5-14400f поддерживает F16C — hardware conversion (`_mm_cvtph_ps`)
- bf16 требует software emulation → 10x overhead → убивает производительность
- fp16 dynamic range (±65504) достаточен для ternary scale (обычно 0.01–10.0)
- Gradient underflow решается через **loss scaling** (умножаем loss на 1024)

#### 5. Архитектура моделей (Gemma 4-style)

```
Input Tokens
     │
     ▼
┌─────────────┐
│  Embedding   │  ← Тернарные веса (3-bit packed)
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────────────┐
│            TRANSFORMER BLOCK × N        │
│  ┌───────────────────────────────────┐  │
│  │  RMSNorm                         │  │
│  │  ↓                               │  │
│  │  Multi-Head Attention (GQA)      │  │
│  │    Q, K, V projections (ternary) │  │
│  │    RoPE positional encoding      │  │
│  │    Scaled dot-product attention  │  │
│  │    Output projection (ternary)   │  │
│  │  + Residual                      │  │
│  └───────────────────────────────────┘  │
│  ┌───────────────────────────────────┐  │
│  │  RMSNorm                         │  │
│  │  ↓                               │  │
│  │  SwiGLU FFN                      │  │
│  │    Gate projection (ternary)     │  │
│  │    Up projection (ternary)       │  │
│  │    SwiGLU activation             │  │
│  │    Down projection (ternary)     │  │
│  │  + Residual                      │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
       │
       ▼
┌─────────────┐
│  RMSNorm    │
│  ↓          │
│  LM Head    │  ← Тернарные веса (3-bit packed)
└─────────────┘
       │
       ▼
   Logits → Sample → Token
```

---

### Trade-offs (Компромиссы)

#### Trade-off 1: 3-bit encoding vs 2-bit + CRC

| Вариант | Плюсы | Минусы |
|---|---|---|
| 3-bit one-hot | Error detection за 1 инструкцию (popcnt) | +50% размер и трафик; распаковка мешает fused-ядру |
| **2-bit + CRC (выбор для вычислений)** | Минимальный трафик, распаковка сдвигом/маской в регистрах | Повреждение ловится только CRC при загрузке |

**Итоговое решение**: batch-1 декодирование упирается в пропускную способность памяти, поэтому
вычисления идут по `ternary2`, а целостность обеспечивает CRC32 каждого тензора, проверяемый при
открытии файла. `ternary3` остался архивным форматом с побитовой проверкой; при загрузке он
переупаковывается в `ternary2`. Замер (`trit bench --dim 8192`, один токен, 4 потока): f32 10.7 ms,
`ternary3` через декодирование 3.8 ms (2.8×), `ternary2` fused 0.6–0.75 ms (14–18×).

#### Trade-off 2: Memory-Mapped Weights vs Pre-loaded

| Вариант | Плюсы | Минусы |
|---|---|---|
| **mmap (выбор)** | Zero-copy, OS manages paging, работает > RAM | Page fault overhead |
| Pre-load | Предсказуемые latency | Ограничение RAM → макс. размер модели |

**Наш выбор**: **mmap** — позволяет запускать модели крупнее RAM за счёт OS paging.

#### Trade-off 3: fp16 (наш выбор) vs bf16

| Вариант | Плюсы | Минусы |
|---|---|---|
| fp16 | Hardware conversion (F16C `vcvtph2ps`) | Меньший dynamic range |
| bf16 | Больший dynamic range, родной формат HF-чекпоинтов | — |

**Итоговое решение**: поддерживаются оба. Расширение bf16→f32 — это сдвиг на 16 бит
(`vpslld`), так же дёшево, как F16C, поэтому замороженные плотные веса хранятся в том 16-битном
формате, в котором пришли, и умножаются напрямую без копии в f32. Обучение идёт в f32.

#### Trade-off 4: Inference-first vs Training-first

| Вариант | Плюсы | Минусы |
|---|---|---|
| **Inference-first (выбор)** | Быстрая валидация, уникальное ценностное предложение | Нет обученных моделей |
| Training-first | Полный pipeline сразу | Сложнее валидация, дольше MVP |

**Наш выбор**: **Inference-first** — создаём движок, потом обучаем модели.

---

## ФАЗА 3: Краш-тест (Red Teaming)

### Сценарий 1: OOM при инференсе длинной последовательности

**Триггер**: `max_tokens=8192` на модели 3B, batch_size > 1.

**Что ломается**:
- KV-cache для 3B (24 слоя, 8 KV-хедов, head_dim=128): `2 × 24 × 8 × 128 × 8192 × 2 = ~8GB`
- Весь RAM только на KV-cache → OOM

**Fail-safe**:
- **Hard limit**: `max_seq_len = (available_ram - model_weights) / kv_per_token`
- **Paged KV-cache**: страницы по 4KB, аллокация по мере необходимости
- **Pre-flight check**: `required_memory <= available_memory`, иначе обрезка `max_tokens`

### Сценарий 2: Denormal floats в GEMM ядре → 100x slowdown

**Триггер**: Веса с `|w| < FLT_MIN`, scale ≈ 0.0001.

**Что ломается**:
- `ternary_w * scale` → denormal floats
- Denormals в AVX2 → **100-1000x медленнее**

**Fail-safe**:
- **FTZ/DAZ флаги** при старте движка
- **Clamp scale**: `if scale < 1e-6 { scale = 1e-6 }`
- **Validation при загрузке**: сканирование на denormals

### Сценарий 3: Data race в multi-threaded GEMM

**Триггер**: 16 потоков пишут в одну строку output матрицы.

**Что ломается**:
- Race condition → мусор в output → NaN в логитах

**Fail-safe**:
- **Striped parallelism**: каждый поток обрабатывает целые строки
- **Atomic operations** для partial reduction
- **TSAN** в dev builds

### Сценарий 4: Staircase Problem (обучение)

**Триггер**: Попытка обучить тернарные веса напрямую без latent weights.

**Что ломается**:
- `sign(W - lr * grad)` не меняет вес при малых градиентах
- Вес "застревает" на текущем значении навсегда

**Fail-safe**:
- **Latent weights (fp16)** для непрерывного аккумулирования
- **STE (Straight-Through Estimator)** для backward pass
- **fp32 optimizer state** для предотвращения underflow

### Сценарий 5: Silent corruption через invalid packed weights

**Триггер**: Bit rot или баг при аллокации → паттерн `011, 101, 110, 111` в packed данных.

**Что ломается**:
- XNOR+popcount работают слепо → мусор в output без ошибки

**Fail-safe**:
- **3-bit encoding**: invalid паттерны отлавливаются через `popcnt(byte) != 2`
- **Validation при загрузке**: проверка каждого packed байта
- **Runtime check**: в debug builds — проверка каждого unpack

### Сводная таблица Fail-Safes

| Сценарий | Критичность | Механизм защиты | Где реализовать |
|---|---|---|---|
| OOM на KV-cache | **Critical** | Hard limit + paged cache + pre-flight check | Memory manager |
| Denormal floats | **High** | FTZ/DAZ + scale clamping | Init code |
| Data race в GEMM | **Critical** | Striped parallelism + atomics | GEMM kernel |
| Staircase Problem | **Critical** | Latent weights + STE + fp32 optimizer | Training engine |
| Silent corruption | **High** | 3-bit encoding + popcnt validation | Quantization manager |

---

## ФАЗА 4: Пошаговый Roadmap

### Стратегия: Inference-first

```
Этап 0-6: INFERENCE ENGINE (v1.0)     ← 17 дней
    │
    ▼
    ═══════════════════════════════════════
    v1.0: INFERENCE RELEASE (8GB RAM, 3B)
    ═══════════════════════════════════════
    │
    ▼
Этап 7-8: LORA + CONVERTER (v2.0)    ← 7 дней
    │
    ▼
    ═══════════════════════════════════════
    v2.0: LORA + INFERENCE (8GB RAM)
    ═══════════════════════════════════════
```

### Этап 0: Scaffold и базовые структуры данных
**Цель**: Рабочий скелет проекта с компиляцией и тестами.

**Инкремент**:
- `cargo init trit`
- Модули: `quant`, `gemm`, `model`, `inference`, `training`, `memory`
- Структуры данных: `TernaryMatrix`, `ModelConfig`, `MemoryBudget`
- Unit tests для 3-bit packing/unpacking

**Верификация**: `cargo test` — все тесты зелёные.

### Этап 1: Quantization Manager (3-bit)
**Цель**: Конвертация float весов в 3-bit тернарные и обратно.

**Инкремент**:
- `ternarize(latent: &[f32]) -> TernaryMatrix` — absmean квантизация
- 3-bit packing: 2 тернарных значения → 1 байт
- Unpacking: байт → 2 sign-значения (`{-1, 0, +1}`)
- Popcnt validation: проверка отсутствия invalid паттернов

**Верификация**: Roundtrip test — float → ternary → unpack → compare sign pattern.

### Этап 2: GEMM Kernels (CPU, AVX2)
**Цель**: XNOR + popcount матричное умножение для тернарных весов.

**Инкремент**:
- Scalar fallback (без SIMD) — для всех платформ
- AVX2 kernel: `gemm_ternary_avx2(A, B, C)`
- Тайлинг: 64×64 tiles с register blocking
- Parallelization через `rayon::par_iter` по строкам output

**Верификация**: Сравнение scalar vs AVX2 — correctness + benchmark.

### Этап 3: Model File Format (.trit)
**Цель**: Бинарный формат для сохранения/загрузки моделей.

**Инкремент**:
- Структура файла: magic, version, config, tensor table, tensor data
- `save_model(path, config, weights)` → файл
- `load_model(path) -> Model` — memory-mapped loading через `memmap2`
- Валидация при загрузке (magic, version, tensor shapes, popcnt check)

**Верификация**: Save → Load → Compare weights.

### Этап 4: Transformer Forward Pass
**Цель**: Полный forward pass для inference (Gemma-style).

**Инкремент**:
- RMSNorm
- RoPE (Rotary Position Embeddings)
- GQA Attention (ternary Q/K/V projections)
- SwiGLU FFN (ternary gate/up/down projections)
- LM Head → logits

**Верификация**: Forward pass на синтетических данных → проверка что output не NaN.

### Этап 5: KV-Cache и Inference Engine
**Цель**: Авторегрессивная генерация токенов.

**Инкремент**:
- Paged KV-cache с динамическим аллоцированием
- Pre-flight memory check
- Greedy decode и sampling (temperature, top-k, top-p)
- Токенизатор (BPE)

**Верификация**: Загрузка модели → генерация текста → проверка coherence.

### Этап 6: CLI и Benchmarks
**Цель**: Пользовательский интерфейс и производительность.

**Инкремент**:
- `trit inference model.trit "prompt"` — интерактивный inference
- `trit benchmark model.trit` — throughput (tokens/sec), latency, memory
- Benchmark suite: сравнение с llama.cpp (FP16) на том же железе

**Верификация**: i5-14400f, 8GB RAM → 3B модель → >10 tokens/sec.

### Этап 7: LoRA Fine-tuning Engine
**Цель**: Обучение LoRA адаптеров на замороженных тернарных весах.

**Инкремент**:
- Frozen ternary weights (3-bit, no gradients)
- LoRA adapters A+B (fp32, trainable)
- AdamW optimizer (только для LoRA параметров)
- Gradient accumulation
- Checkpointing (save/load LoRA state)

**Верификация**: Обучение LoRA на tiny dataset → loss убывает → модель генерирует текст.

### Этап 8: Конвертер моделей (HuggingFace → .trit)
**Цель**: Импорт существующих BitNet-подобных моделей.

**Инкремент**:
- Парсинг safetensors (через `safetensors` crate)
- Конфиг mapping: HF config → Trit config
- Weight extraction: fp32/fp16 → ternary quantization → .trit

**Верификация**: Конвертация тестовой модели → inference → сравнение output.

### Дорожная карта (визуализация)

```
Этап 0 ──▶ Этап 1 ──▶ Этап 2 ──▶ Этап 3 ──▶ Этап 4 ──▶ Этап 5 ──▶ Этап 6
Scaffold    Quant     GEMM      Format    Forward   Inference   CLI/Bench
   │           │         │          │          │          │          │
   ▼           ▼         ▼          ▼          ▼          ▼          ▼
 tests      roundtrip  SIMD perf  save/load  forward    generate   tokens/sec
 pass       correct    >scalar     works      works      text       benchmark
                                                                    │
                                                                    ▼
                                                            ══════════════
                                                            v1.0 RELEASE
                                                            ══════════════
                                                                    │
                                                                    ▼
Этап 7 ─────────────────────────────────────────────────────────▶ Этап 8
LoRA FT                                                   HF Converter
   │                                                              │
   ▼                                                              ▼
 loss↓                                                     import HF→trit
                                                                    │
                                                                    ▼
                                                            ══════════════
                                                            v2.0 RELEASE
                                                            ══════════════
```

### Критические зависимости

```
Этап 0 ──────────────────────┐
Этап 1 (quant) ──────────────┤
Этап 2 (GEMM) ───────────────┼──▶ Этап 4 (forward)
Этап 3 (format) ─────────────┤         │
                              │         ▼
                              │    Этап 5 (inference)
                              │         │
                              │         ▼
                              │    Этап 6 (CLI/bench)
                              │         │
                              │         ▼
                              │    ══════════════
                              │    v1.0 RELEASE
                              │    ══════════════
                              │         │
                              │         ▼
                              │    Этап 7 (LoRA)
                              │         │
                              │         ▼
                              │    Этап 8 (converter)
                              │         │
                              │         ▼
                              │    ══════════════
                              │    v2.0 RELEASE
                              │    ══════════════
```

---

## Файл .trit — Спецификация формата (v4; читаются также v2 и v3)

```
Offset  Size    Field
─────────────────────────────────────────────
0x00    4       Magic: "TRIT"
0x04    4       Version: 4 (u32 LE)
0x08    8       Header length N (u64 LE)
0x10    N       JSON header
...             zero padding до границы 64 байт
data    var     payload тензоров, каждый выровнен по 64 байтам
```

**JSON header**:

```json
{
  "config":    { "vocab_size": 4096, "hidden_size": 512, "num_layers": 8, "...": "..." },
  "tokenizer": { "type": "bpe", "merges": [[101, 32], "..."], "specials": ["<|endoftext|>"] },
  "tensors": {
    "layers.0.self_attn.q_proj.weight": { "dtype": "ternary2", "shape": [512, 512], "offset": 0, "nbytes": 65536, "scale": 0.0213, "crc32": 2914373184 },
    "embed_tokens.weight":              { "dtype": "f16",      "shape": [4096, 512], "offset": 65536, "nbytes": 4194304, "crc32": 401928372 }
  },
  "metadata": { "source": "..." }
}
```

* `ternary2` — вычислительный формат по умолчанию: 2 бита на вес (код `w+1`), строки
  дополняются до блока из 128 весов (32 байта); байт `j` блока хранит веса `j, j+32, j+64, j+96`
  в битах `0-1, 2-3, 4-5, 6-7`. Используется прямо из mmap fused-ядром.
* `ternary3` — архивная 3-битная one-hot упаковка (2 веса на байт, строки дополняются до
  целого байта нулевым весом). Каждый байт проверяется popcount-валидацией при открытии.
* У тернарных тензоров один absmean-scale на тензор.
* `f32` / `f16` / `bf16` — плотные тензоры. Замороженные f16/bf16 матрицы не расширяются в f32.
* `crc32` — контрольная сумма payload каждого тензора; несовпадение отклоняет файл.
* `<name>.block_scales` (с v4) — f16-масштабы `[rows, ceil(cols/128)]` тернарного тензора,
  тернаризованного группами по 128 столбцов (например, Bonsai): вес = код · `scale` · масштаб блока.
  Так же хранятся упакованные эмбеддинги и `lm_head`.
* Конфиг полностью описывает архитектуру, включая LoRA, поэтому файл самодостаточен.

**Чекпоинт обучения** — safetensors: тензоры `model.*` (латентные f32-веса), `optim.*`
(моменты AdamW и номер шага), метаданные `format=trit-checkpoint`, `config`, `step`, `tokenizer`.

---

## Зависимости (Rust crates)

| Crate | Назначение |
|---|---|
| `memmap2` | Memory-mapped файлы (`.trit`, safetensors, датасеты) |
| `rayon` | Параллелизм (GEMM, attention, поэлементные операции, оптимизаторы) |
| `rand` | Инициализация, сэмплирование, перемешивание |
| `serde`, `serde_json` | Конфиги, заголовки форматов, токенизаторы |
| `clap` | CLI |

safetensors-ридер/райтер, BPE-токенизатор и HTTP-сервер реализованы внутри проекта.

---

## Итоговая сводка памяти

| Режим | Модель | Weights | Optimizer | KV-cache | Activations | **ИТОГО** |
|---|---|---|---|---|---|---|
| **Inference** | 3B | 1.5GB (4 бит/вес) | 0 | 256MB | 100MB | **~1.9GB** |
| **Inference** | 1B | 500MB | 0 | 128MB | 50MB | **~0.7GB** |
| **LoRA FT** | 3B | 1.5GB (frozen, mmap) | ~100MB | 0 | 200MB | **~1.8GB** |
| **Full Train** | 0.5B | 2GB (latent f32) | 4GB (fp32) | 0 | 500MB | **~6.5GB** |

---

## Реализация

### Слои системы

```
            CLI (trit train | finetune | convert | generate | chat | serve | perplexity | info | bench)
                                          │
      ┌───────────────────┬───────────────┼────────────────┬──────────────────┐
      ▼                   ▼               ▼                ▼                  ▼
   train::Trainer   inference::Generator  io (formats)   tokenizer        memory
      │                   │               │  TensorSource → SourceBuilder
      ▼                   ▼               ▼
            models::Transformer (одно описание архитектуры, сборка через ParamBuilder)
                                          │
                     nn (Module, BitLinear, PackedBitLinear, LoRA, RMSNorm, ...)
                                          │
                 nn::functional (слитые операции с autograd) │ optim (AdamW, SGD)
                                          │
                         tensor (Tensor, autograd, broadcasting)
                                          │
                kernels (gemm, ternary: LUT + AVX2 vpsignb, attention) │ quant (absmean, packing)
```

### Модули

| Модуль | Содержимое |
|---|---|
| `tensor` | `Tensor` (Arc-хэндл, contiguous row-major), autograd-движок (топологическая сортировка, `Backward`), `no_grad`, broadcasting, `gradcheck` |
| `kernels` | `gemm` (nn/nt/tn, rayon), `ternary` (f32 и int8 ядра, транспонированное ядро для backward, AVX2), `attention` (GQA, causal, KV-stride) |
| `quant` | `Ternary`, absmean/absmax-квантизация (единый источник для обучения и инференса), `PackedTernary` |
| `nn` | `Module` (параметры, буферы, дети; `state_dict`, заморозка, режимы), `Forward`, `Projection`, слои, `ParamBuilder`, `functional` |
| `models` | `TransformerConfig` (пресеты nano…large), `Transformer` (с `fingerprint()` для кэша на диске), `Attention`, `Mlp`, `Block`, `KvCache` (контрольные точки на границах сообщений, `save`/`restore` префикса в `CacheState`) |
| `optim` | `Optimizer`, `GradientOptimizer<R: UpdateRule>` (общая бухгалтерия), правила `AdamWConfig` / `SgdConfig`, `ParamGroup`, `LrScheduler`, `clip_grad_norm` |
| `data` | `Dataset`, `DataLoader`, `Batch`, `Tokens`, `TokenDataset` (mmap) |
| `tokenizer` | `Tokenizer`, `BpeTokenizer` (byte-level, обучаемый), `CharTokenizer`, `HfBpeTokenizer` (HuggingFace `tokenizer.json`), `StreamDecoder` |
| `io` | `safetensors`, `Checkpoint`, `TritFile` / `export_trit`, `HfModel`, `load_model` |
| `inference` | `Generator` (персистентный KV-кэш, чанковый prefill, `save_context`/`load_context`), `PromptCache` (контексты в памяти по LRU и файлы `.ctx` на диске для `trit serve`), `Sampler` (temperature, top-k, top-p, min-p, repetition penalty) |
| `train` | `Trainer` (gradient accumulation, clipping, расписание LR, eval, события сохранения) |
| `memory` | `MemoryBudget` (определение RAM, pre-flight проверки), `TrainingFootprint` (пиковая память шага обучения по графу autograd, сверена с замерами) |
| `storage` | `ByteStorage` (owned / mmap), `MappedFile` (mmap + заголовки с длиной), `write_atomic`, `crc32`, `Fnv64` (стабильный хэш имён файлов) |
| `stats`, `testing` | общие хелперы метрик и тестов |

### Принцип единого источника (DRY)

* Квантизация (absmean, absmax int8) — одна реализация для обучения (STE) и инференса.
* Softmax / log-sum-exp, dot / axpy (обобщённые по типу весов), параллельные map/sum —
  в `kernels::{softmax, vector, par}`; ими пользуются тензоры, attention, loss и сэмплер.
* Архитектура описана один раз и собирается через `ParamBuilder`; имена параметров —
  константы `nn::names` и `models::names`, общие для сборки, `children()` и импорта HF.
* Дефолты: `TransformerConfig::DEFAULTS`, `SamplingConfig::DEFAULT`, `AdamWConfig::DEFAULT`,
  `TrainerConfig::DEFAULT`, `PRESETS` — CLI и serde берут значения из них.
* Оптимизаторы различаются только `UpdateRule`; генерация текста со стоп-строками —
  `Generator::generate_text` для CLI, чата и сервера; оценка памяти — `TrainingFootprint`
  для проверки перед обучением и `trit plan`.

### Отличия от первоначального плана

* KV-кэш непрерывный (а не paged), с pre-flight проверкой памяти и ограничением контекста.
* RoPE в варианте «rotate half» — совместим с весами Llama-семейства из HuggingFace.
* Эмбеддинги и LM-head по умолчанию плотные (как в BitNet b1.58); тернарными являются
  все проекции attention и MLP. Тип LM-head настраивается в конфиге.
* Латентные веса при обучении хранятся в f32 (в `.trit` плотные тензоры — f16 по умолчанию).
