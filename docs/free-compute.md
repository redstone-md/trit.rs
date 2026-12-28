# Free compute: Kaggle, Colab and others

*[Русская версия](ru/free-compute.md) · [README](../README.md)*

trit runs on the CPU, so the free tiers of notebook and cloud services are enough to run
ternary models, up to 27B parameters on the larger ones, and to fine-tune them with LoRA.
No GPU, no paid plan. This page covers the one-line install, what each service gives and
what fits in it, and how to work within each service's limits.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/redstone-md/trit.rs/blob/main/notebooks/quickstart.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/redstone-md/trit.rs/blob/main/notebooks/quickstart.ipynb)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/redstone-md/trit.rs)

The [quickstart notebook](../notebooks/quickstart.ipynb) does it all on Kaggle or Colab:
install, download Ternary-Bonsai-1.7B, convert, generate, measure the speed and serve the
OpenAI-compatible API. On the 4-vCPU VM of [BENCHMARKS.md](../BENCHMARKS.md) it ran in 15 s,
the 596 MiB download included, and measured 202 tok/s prefill and 55 tok/s decode.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/redstone-md/trit.rs/main/scripts/install.sh | sh
```

[`scripts/install.sh`](../scripts/install.sh) puts `trit` into `~/.local/bin`:

- the prebuilt binary of the latest GitHub release when there is one for the system (64-bit
  Linux on x86-64 or AArch64 with glibc 2.28 or newer, macOS), checked against the release's
  `SHA256SUMS` (nothing is installed if the checksum differs) and run once before it is
  installed;
- otherwise a build from source of the same release (of `main` while there is no release)
  with `cargo install --locked`. Rust is installed with rustup if it is missing; one older
  than 1.91 stays the default and the build takes rustup's stable toolchain. From nothing,
  this took 2 min 20 s on 4 vCPUs.

Options: `--version v0.3.0` (or `TRIT_VERSION`) for a given release, `--dir DIR` (or
`TRIT_INSTALL_DIR`) for another folder, `--source` (or `TRIT_FROM_SOURCE=1`) to build
anyway. In a notebook, add the folder to `PATH` from Python, as the quickstart does:
`os.environ["PATH"] = os.path.expanduser("~/.local/bin") + ":" + os.environ["PATH"]`.

The release binaries are built by [`.github/workflows/release.yml`](../.github/workflows/release.yml)
for each version tag; the Linux ones are linked against glibc 2.28 and are as fast as a
local `cargo build --release` (same kernels, picked at runtime for the CPU).

## The services

As published or measured in December 2026; the free tiers change, and the quickstart's first
cell prints the CPUs and memory a session actually got.

| Service | CPU | Memory | Limits | Files that last |
|---|---|---|---|---|
| [Kaggle](#kaggle) notebooks | 4 vCPUs | about 30 GB | 12 h a session; internet needs a verified phone number | `/kaggle/working`, saved with each version (20 GB) |
| [Google Colab](#google-colab) (free) | 2 vCPUs | about 12 GB | the runtime stops when idle and after at most 12 h | none: mount Google Drive |
| [GitHub Codespaces](#github-codespaces) | 2 or 4 cores | 8 or 16 GB | 120 core-hours and 15 GB a month (60 h on 2 cores) | the codespace |
| [Oracle Cloud Always Free](#oracle-cloud-always-free-arm) | Ampere A1, 2 OCPUs (Arm) | 12 GB | always on; idle instances may be reclaimed | the VM's disk |
| [Other Jupyter services](#other-notebook-services) | varies | varies | varies | varies |

GPU sessions (Kaggle's T4 and P100, Colab's T4) bring nothing to trit: its optional GPU
backend uses wgpu (Vulkan, Metal, DX12), not CUDA. Pick a CPU session; on Kaggle a GPU
session has the same 4 vCPUs and counts against the weekly GPU quota.

Hosting the server on Hugging Face Spaces is no longer free: creating a Docker Space needs
a PRO plan.

### What fits

trit maps the 2-bit weights of a `.trit` file and adds the KV cache (112 KiB per token for
the 1.7B model in f16, `trit serve` takes 8192 tokens by default):

| Model | `.trit` | Kaggle | Colab | Codespaces 2-core | Oracle A1 |
|---|---|---|---|---|---|
| Ternary-Bonsai-1.7B | 440 MB | yes | yes | yes | yes |
| Ternary-Bonsai-8B | 2.03 GiB | yes | yes | yes | yes |
| Ternary-Bonsai-27B, 2.5-27B | 6.7 GiB | yes | yes | no: take 4 cores (16 GB) | yes |

Speeds on 4 threads, how to convert the bigger models and where they come from:
[Ternary models](models.md). With fewer cores trit is slower: `trit bench -m model.trit
--no-kernels` measures it on the session at hand.

trit's memory checks (KV cache, fine-tuning, `trit plan`) keep within the memory limit of
the container the session runs in (its cgroup), not the machine's RAM that `/proc/meminfo`
reports, so a KV cache or a fine-tuning run too large for the session is refused with a
message instead of the process being killed.

## Kaggle

1. *Create → New Notebook*, or open the quickstart with the badge above.
2. In the session options, keep *Accelerator: None* and turn *Internet* on (Kaggle asks to
   verify a phone number once).
3. Run the cells. Files written to `/kaggle/working` become the notebook's output when you
   *Save Version*; everything else, the home folder included, goes with the session.

Inputs attached with *Add Input* (datasets, models, other notebooks' outputs) are mounted
read-only under `/kaggle/input`; the input panel shows each path. Keep a converted model
that way to skip the download and the conversion next time: save the version that wrote
`bonsai-1.7b.trit` into `/kaggle/working`, attach its output to the next notebook and pass
`-m /kaggle/input/.../bonsai-1.7b.trit`. A `.trit` file uploaded as a Kaggle dataset or
model works the same.

**Long runs.** *Save Version → Save & Run All* runs the whole notebook in the background,
browser closed, for up to a session's length, and keeps `/kaggle/working`. Fine-tuning and
self-improvement continue where they stopped: keep the model and their output in
`/kaggle/working`, and in the next session attach the previous output, copy it back (inputs
are read-only, and a `trit improve` run expects its model at the path it started with) and
resume:

```bash
cp -r /kaggle/input/<previous output>/. /kaggle/working/
cd /kaggle/working
# LoRA fine-tuning: from its last checkpoint (adapters, optimizer, step, data position) up to
# 2000 steps in all; run again once there, it only saves and exports
trit finetune -m model.trit --sft train.jsonl --resume runs/lora/checkpoint.safetensors --steps 2000 -o runs/lora
# Self-improvement: the run directory holds every finished round
trit improve run runs/arith --resume
```

More on both: [Fine-tuning](training.md), [Self-improvement](improve.md#interruptions-and-the-lock).

## Google Colab

Open the quickstart with the badge above and run it on the default CPU runtime. With its
2 vCPUs it is slower than a 4-vCPU Kaggle session; the notebook's `trit bench` cell shows
the speed it gets.

`/content` is erased when the runtime stops. To keep a converted model, mount Google Drive
and convert into it, then copy it back to local disk before use (models must not be served
from a network mount: [Operational notes](operations.md#memory-mapped-weight-files)):

```python
from google.colab import drive
drive.mount("/content/drive")
!trit convert {gguf} /content/drive/MyDrive/bonsai-1.7b.trit
# next session:
!cp /content/drive/MyDrive/bonsai-1.7b.trit /content/
```

The runtime stops after a while without interaction, so Colab suits interactive work;
long fine-tuning runs fit Kaggle's background runs better.

## GitHub Codespaces

Open the repository with the Codespaces badge above. The [dev container](../.devcontainer/devcontainer.json)
builds trit when the codespace is created (a few minutes), puts `target/release` on `PATH`
and forwards port 8080, so `trit serve -m model.trit` is reachable from the browser through
the forwarded port (private to you unless you change its visibility). The free quota is in
core-hours: a 2-core codespace lasts 60 hours a month, a 4-core one 30. Stop the codespace
when done: an idle one still counts until it times out.

## Oracle Cloud Always Free (Arm)

An Ampere A1 VM of the Always Free tier (2 OCPUs and 12 GB, Ubuntu) runs trit all the
time: the installer takes the AArch64 binary, and the NEON kernels with `sdot` are used
(the Neoverse N1 cores have it; `trit bench` prints the ISA). To serve beyond the VM, listen
on all interfaces with a key, open the port in the VM's firewall and the subnet's security
list, and read [Server exposure](operations.md#server-exposure) first:

```bash
key=$(openssl rand -hex 16); echo "API key: $key"   # clients send Authorization: Bearer <key>
trit serve -m bonsai-8b.trit --host 0.0.0.0 --port 8080 --api-key "$key"
```

## Other notebook services

Any Jupyter service with internet access and Linux (glibc 2.28 or newer, or a compiler for
the source build) runs the quickstart unchanged: Amazon SageMaker Studio Lab, Lightning AI
Studios, Paperspace Gradient and the like. Where outbound internet is blocked, download
the release archive and the model elsewhere and upload them as files.
