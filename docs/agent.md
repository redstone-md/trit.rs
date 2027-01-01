# The agent

*[Русская версия](ru/agent.md) · [README](../README.md) · [Tool calling](tool-calling.md)*

`trit agent` lets a model work on a project: it reads and edits files and runs commands, step
by step, until the task is done.

```bash
docker build -t my-tests - <<'EOF'
FROM python:3-slim
RUN pip install pytest
EOF
trit agent -m model.gguf --dir my-project --image my-tests --check "pytest -q" \
  "parse_date fails on dates without a year. Fix it."
```

The model needs to know tool calls ([which ones do](tool-calling.md)). The work is shown on
stderr; the model's last answer alone goes to stdout. The command fails if the task was not
finished.

## What the model can do

| Tool | What it does |
|---|---|
| `list_files` | lists a directory (at most 200 entries; `.git`, `target`, `node_modules` and the like are named only) |
| `read_file` | shows a file or some of its lines (at most 200 lines or 10 KB at once) |
| `edit_file` | replaces a text that occurs in the file exactly once |
| `write_file` | writes a whole file |
| `run` | runs a shell command in the project, such as its tests; of long output the start and the end are shown |

Calls are [held to the tools' parameters](tool-calling.md) while they are written, so they can
always be made. What goes wrong is told to the model as the result of the call.

## When it ends

A reply without a call ends the work. With `--check COMMAND`, which the model is told of with
the task, the command then runs, and as long as it fails its output is the next message and
the model goes on. The work also ends, as a failure, after `--max-steps` replies (60; the
model is told halfway and near the end how many are left), when the model makes the same call
with the same result four times in a row, and when the task does not fit the context. What was changed in the project stays: run it in a clean Git checkout, and
look at `git diff`.

## What it cannot do

- **Files outside the project** are out of reach: paths that lead out of `--dir`, links
  included, are refused.
- **Commands run in containers** (`docker`, or what `TRIT_SANDBOX` names, e.g. `podman`), a new
  one each time: without network or capabilities, with a read-only system, at most 2 GB of
  memory, 4 CPUs and `--command-time` seconds (120). They see the project at `/work`, and
  only it and `/tmp`, which all commands of a task share and which is then removed, can be
  written to. The image is never downloaded, and
  since there is no network it must hold all that the tests need.

The project itself is the model's to change, `.git` and its hooks included. Look at what it
did before you run it outside of the container.

## Speed

The context (`-c`, 32768 tokens unless the model has less) holds the whole conversation and
every step reads only what is new: results of calls are kept short for this. When it is full,
the results, reasoning and then the calls of old steps are cut or left out, never the task or
the latest steps, and the model reads what remains again, which takes a while. Reasoning is most of what a model writes; `--effort low` asks
for less of it from models that know levels (Qwen4, Ternary-Bonsai 2.5), and `--no-think`
skips it. `--mtp`, `--lookup` and `--draft` [speed up](speculative.md) the replies, calls included.

**Measured.** Qwen4-35B-A3B (`IQ4_XS`) on a Ryzen 5 3600X with 32 GB, `--mtp --effort low`, 6
threads: six small Python projects (fix bugs, add an option, rename across files, write a
class from its specification), two runs of each with different seeds. All 12 passed their
tests and further ones that the agent was not shown, in 5 to 12 steps and 85 to 301 seconds
each (median 112), reading 27 and writing 13 to 16 tokens per second. The tasks are small;
this says nothing about large projects.

The library has the same parts: [`trit::agent`](../src/agent/mod.rs).
