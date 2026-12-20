# Contributing to trit

These rules are enforced by `scripts/check-rules.sh`, by the git hooks in `.githooks/`
and by the `rules` job in CI. A change that breaks any of them is not merged.

Enable the hooks once per clone:

```bash
git config core.hooksPath .githooks
```

## 1. Authorship

Every commit is authored and committed by the maintainer identity
(`Rxflex <39628283+Rxflex@users.noreply.github.com>`), rebases included. Commit messages, code and
documentation carry no tool attribution of any kind: no `Co-Authored-By`, no
"Generated with/by" lines, no mention of code assistants.

## 2. Branches

| Branch | Purpose |
|---|---|
| `main` | always releasable; every commit passes CI |
| `release/vX.Y` | release stabilisation, merged back into `main` |
| `<type>/<topic>` | short-lived work branch, `<type>` as in commit types below, `<topic>` in `kebab-case` |

Examples: `feat/vulkan-prefill`, `fix/gguf-overflow`, `perf/avx512-tiles`.
Any other name is rejected. Work branches are deleted after merge.

Tags are releases only: `vX.Y.Z`, equal to the version in `Cargo.toml`, on a commit of `main`
or `release/vX.Y`. Pushing one builds and publishes the release binaries
([Building](docs/building.md#prebuilt-binaries)).

## 3. Commits

[Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<optional scope>): <imperative summary, at most 100 characters>

<body: what changed and why>
```

Types: `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `ci`, `chore`, `build`,
`style`, `revert`. Common scopes: `kernels`, `models`, `inference`, `serve`, `io`,
`tokenizer`, `nn`, `tensor`, `gpu`, `bench`, `readme`.

`perf` commits state the measured before/after numbers (`trit bench`, same machine,
same model) in the body.

## 4. Code

* **500 lines per source file at most**, tests included. A file that outgrows the limit
  becomes a directory module (`foo.rs` → `foo/mod.rs` + submodules) with the public paths
  kept through re-exports.
* **DRY**: one implementation per concept; shared logic lives in one place and is reused.
* **OOP structure**: state and the operations on it live together (types with `impl`
  blocks and traits such as `Module`/`Forward`); modules are cohesive and small.
* `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test --release`
  pass before a merge.

## 5. Documentation

* `README.md`, `ARCHITECTURE.md` and `docs/<topic>.md` are the source of truth; their Russian
  versions (`README.ru.md`, `ARCHITECTURE.ru.md`, `docs/ru/<topic>.md`) keep the same
  sections and are updated in the same change.
* A Markdown page stays within 500 lines too, like every tracked text file but the
  generated `Cargo.lock` (`check-rules.sh files` counts them all); a topic that outgrows the
  README moves to `docs/<topic>.md` and is linked from the documentation table of both
  READMEs.
* Facts are checked against the code; speeds name the machine and whether they were
  measured or estimated.
