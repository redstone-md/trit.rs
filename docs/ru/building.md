# Сборка

*[English version](../building.md) · [README](../../README.ru.md)*

trit — один крейт на Rust, сборка которого по умолчанию зависит только от крейтов на Rust:
без BLAS, без исходников на C, без GPU SDK. Здесь описаны релизная сборка, опциональная
поддержка GPU, выбор SIMD-ядер во время выполнения, кросс-сборка для Raspberry Pi и проверка
ARM-ядер на x86-машине.

## Релизная сборка

```bash
cargo build --release
```

Бинарник: `target/release/trit` (пакет называется `tritlm`; бинарник и библиотека —
`trit`). Тесты: `cargo test`. Нужен Rust 1.91 или новее.

## Готовые бинарники

`scripts/install.sh` ставит бинарник последнего релиза на GitHub или собирает его из исходников,
если для системы релизного нет ([Бесплатные вычисления](free-compute.md#установка)). Релизы
собирает [`.github/workflows/release.yml`](../../.github/workflows/release.yml): тег `vX.Y.Z`,
равный версии в `Cargo.toml`, собирает архивы для Linux x86-64 и AArch64, macOS x86-64 и
Apple silicon и Windows x86-64 и публикует их вместе с файлом `SHA256SUMS`; при ручном запуске
workflow только собирает их, если не задан вход `publish`, и никогда не добавляет бинарники
в релиз, тег которого стоит на другом коммите.

Линуксовые бинарники слинкованы с glibc 2.28 через
[cargo-zigbuild](https://github.com/rust-cross/cargo-zigbuild) и работают на Debian 10,
Ubuntu 18.10, RHEL 8 и новее. На ВМ с 4 vCPU из бенчмарков такая сборка обрабатывала промпт
и генерировала Ternary-Bonsai-1.7B так же быстро, как сборка с glibc самой машины, и с тем же
жадным выводом; статическая сборка с musl генерировала вдвое медленнее, поэтому её не
публикуют. Та же сборка вручную:

```bash
pip install ziglang cargo-zigbuild
cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28   # или aarch64-unknown-linux-gnu.2.28
```

## SIMD-ядра

SIMD-ядра выбираются во время выполнения: AVX2+FMA(+F16C) на x86-64 (тернарное int8-ядро
использует AVX-VNNI `vpdpbusd`, если он есть: Alder Lake, Sapphire Rapids, Zen 5; и AVX-512
VNNI, по две строки весов на регистр: Cascade Lake, Ice Lake, Sapphire Rapids, Zen 4 и
новее; тайловый f32 GEMM и внимание по промпту используют AVX-512F, если он есть), NEON на
AArch64 (Raspberry Pi 4/5, Apple silicon, Graviton) с ARMv8.2 `sdot`, где он есть
(Cortex-A76 в Pi 5). `trit bench` печатает выбранный ISA; `TRIT_ISA` (`scalar`, `avx2`,
`avxvnni`, `avx512vnni`, `neon`, `neondot`) принудительно выбирает более простой из
доступных для ядер тернарных и q8-весов — например, чтобы сравнить их. Это касается
целочисленных ядер обоих и тернарного ядра с f32-активациями (со `scalar` или на ARM оно
сначала декодирует каждую строку в f32). Все ISA для x86, кроме `scalar`, дают одинаковые
результаты бит в бит. Градиент по входу через тернарные веса при обучении LoRA следует ему
только для `scalar` (переносимое микроядро и декодирование панелей). Все остальные ядра
(f16/bf16, плотные и тайловые f32, внимания, q8-скалярное произведение с f32-активациями)
его не учитывают.

Как устроены ядра: [Как это работает](how-it-works.md) и
[ARCHITECTURE.ru.md](../../ARCHITECTURE.ru.md#упакованная-тернарная-раскладка-planar2).

## GPU (опционально)

Опциональная поддержка GPU (Vulkan/Metal/DX12 через wgpu), см. [GPU](gpu.md):

```bash
cargo build --release --features gpu
```

`gpu` — единственная feature крейта; без неё в сборке нет ни кода для GPU, ни
GPU-зависимостей.

## Raspberry Pi и другие платы AArch64

Кросс-сборка для Raspberry Pi (64-битная ОС) на x86-машине:

```bash
rustup target add aarch64-unknown-linux-gnu
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc cargo build --release --target aarch64-unknown-linux-gnu
```

Бинарник: `target/aarch64-unknown-linux-gnu/release/trit`. На самой Pi достаточно
`cargo build --release`; для Pi 4 собирайте с `RUSTFLAGS="-C target-cpu=native"` (или
`cortex-a72` при кросс-сборке), чтобы ядро промпта не выгружало аккумуляторы на стек, см.
[ядро на Cortex-A72](raspberry-pi.md#ядро-на-cortex-a72).

## Проверка NEON-ядер на x86

NEON-ядра можно проверить на x86-машине под эмуляцией QEMU в пользовательском режиме
(`apt install gcc-aarch64-linux-gnu qemu-user`): у `QEMU_CPU=max` есть `sdot`, у
`QEMU_CPU=cortex-a72` (Pi 4) — только базовый NEON. CI запускает все тесты на настоящей
ARM-машине с `sdot`, причём с отладочными проверками (debug assertions) и контролем
целочисленного переполнения, а под QEMU, как Cortex-A72, — только тесты ядер (`--lib kernels`).

```bash
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER=qemu-aarch64
export QEMU_LD_PREFIX=/usr/aarch64-linux-gnu  # и для процессов, которые запускают тесты
QEMU_CPU=max cargo test --target aarch64-unknown-linux-gnu --lib --tests
```
