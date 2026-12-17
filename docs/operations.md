# Operational notes

*[Русская версия](ru/operations.md) · [README](../README.md)*

What to keep in mind when trit runs for real rather than in a quick test: how model files
must be treated while they are mapped, how far the server can be trusted on a network, what
the trainer does with a gradient that is not a number, and how commands behave in a
pipeline.

## Memory-mapped weight files

Model files (`.trit`, GGUF, safetensors) are mapped read-only and must not be modified,
replaced or truncated while in use: like every mmap-based engine, external mutation can
corrupt state or crash the process. Copy models onto local storage before serving; do not
serve directly off a network mount or a sync folder.

## Server exposure

By default `trit serve` listens on `127.0.0.1`, needs no key and allows any origin (as
ollama does; the details and the connection limits: [Server](server.md)), so any web page
open in a browser on the same machine can call it and read its replies. Set
`TRIT_CORS_ORIGIN` to a specific origin and use `--api-key` when that matters or when
binding beyond localhost (`--host 0.0.0.0`), and put it behind your own auth proxy in
multi-user environments.

## Trainer gradient skips

When a non-finite gradient norm is detected, the optimizer step is skipped for that batch
(and gradients are zeroed) rather than poisoning the latent weights; the step still counts
toward `--steps`. After 20 such steps in a row the run fails with `training diverged: no
finite gradient norm in 20 consecutive steps (up to step N); lower the learning rate`,
without the final save.

## Closed pipes

Every command but `trit serve` ends at once and silently when the reader of its standard
output goes away (`trit generate ... | head`), as other command-line tools do, on Linux and
macOS alike.
